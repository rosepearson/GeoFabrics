# -*- coding: utf-8 -*-
"""
This module contains classes associated with characterising channel geometry
information.
"""

import geopandas
import pandas
import pathlib
import shapely
import numpy
import xarray
import scipy
import scipy.signal
import scipy.interpolate
import matplotlib.pyplot
import logging


def _segment_slope(x_array, y_array, index):
    """Return the slope and length characteristics of a line segment.

    Parameters
    ----------

    x_array
        The x values of all polyline nodes.
    y_array
        The y values of all polyline nodes.
    index
        The segment index (the index of the starting node in the segment)
    """
    length = numpy.sqrt(
        (x_array[index + 1] - x_array[index]) ** 2
        + (y_array[index + 1] - y_array[index]) ** 2
    )
    dx = (x_array[index + 1] - x_array[index]) / length
    dy = (y_array[index + 1] - y_array[index]) / length
    return dx, dy, length


def node_centred_reach_cross_section(
    sampled_channel: geopandas.GeoDataFrame, transect_radius: float
):
    """Calculate cross_sections along a channel at the midpoint of each
    segment.

    Parameters
    ----------

    sampled_channel
        The sampled channel defined as a single polyline. Any branches described
        separately.
    """

    cross_sections_dict = {
        "geometry": [],
        "nx": [],
        "ny": [],
        "length": [],
        "mid_x": [],
        "mid_y": [],
    }

    assert len(sampled_channel) == 1, (
        "Expect only one polyline "
        f"geometry per channel. Instead got {len(sampled_channel)}"
    )

    x_array, y_array = sampled_channel.iloc[0].geometry.xy
    for i in range(len(x_array)):
        # calculate slope along segment
        if i == 0:
            # first segment - slope of next segment
            dx, dy, length = _segment_slope(x_array, y_array, i)
        elif i == len(x_array) - 1:
            # last segment - slope of previous segment
            dx, dy, length = _segment_slope(x_array, y_array, i - 1)
        else:
            # slope of the length weighted mean of both segments
            dx_prev, dy_prev, l_prev = _segment_slope(x_array, y_array, i)
            dx_next, dy_next, l_next = _segment_slope(x_array, y_array, i - 1)
            dx = (dx_prev * l_prev + dx_next * l_next) / (l_prev + l_next)
            dy = (dy_prev * l_prev + dy_next * l_next) / (l_prev + l_next)
            length = (l_prev + l_next) / 2
        normal_x = -dy
        normal_y = dx

        # record normal to a segment nx and ny
        cross_sections_dict["nx"].append(normal_x)
        cross_sections_dict["ny"].append(normal_y)

        # calculate transect - using effectively nx and ny
        cross_sections_dict["geometry"].append(
            shapely.geometry.LineString(
                [
                    [
                        x_array[i] - transect_radius * normal_x,
                        y_array[i] - transect_radius * normal_y,
                    ],
                    [x_array[i], y_array[i]],
                    [
                        x_array[i] + transect_radius * normal_x,
                        y_array[i] + transect_radius * normal_y,
                    ],
                ]
            )
        )
        cross_sections_dict["mid_x"].append(x_array[i])
        cross_sections_dict["mid_y"].append(y_array[i])

        # record the length of the line segment
        cross_sections_dict["length"].append(length)
    cross_sections = geopandas.GeoDataFrame(
        cross_sections_dict, crs=sampled_channel.crs
    )
    return cross_sections


class Channel:
    """Define a channel centreline from a digital network."""

    def __init__(
        self,
        channel: geopandas.GeoDataFrame,
        resolution: float,
        sampling_direction: int = 1,
    ):
        """A channel centreline and functions to support sampling or smoothing
        the centreline.

        Parameters
        ----------

        channel
            The channel to estimate bathymetry along defined as a polyline.
        resolution
            The resolution to sample at.
        sampling_direction
            The ordering of the points in the polylines.
        """

        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        self.channel = channel
        self.resolution = resolution
        self.sampling_direction = sampling_direction

    @classmethod
    def from_network(
        cls,
        network_file: pathlib.Path,
        crs: int,
        starting_id: int,
        resolution: float,
        area_threshold: float,
        name_dict: dict,
        sampling_direction: int = -1,
    ):
        """Create a channel object from a REC file.

        Parameters
        ----------

        network
            Contains geometry and relational information between upstream and downstream
            reaches.
        starting_id
            The ID of the reach to trace upstream from.
        name_dict
            The column names of the network.
        area_threshold
            The minimum upstream area for upstream reaches to be included.
        resolution
            The resolution of the upstream polyline trace to create from the network.
        sampling_direction
            The direction to sample each reach polyline. 1 if each reach is defined
            downstream to upstream, -1 otherwise.
        """

        # Load in network and remove unneeded columns
        network = geopandas.read_file(network_file).to_crs(crs)
        # Drop any non-required columns
        network = network[
            [
                name_dict["id"],
                name_dict["to_node"],
                name_dict["from_node"],
                name_dict["flow"],
                name_dict["mannings_n"],
                name_dict["area"],
                "geometry",
            ]
        ]
        network = network.rename(
            columns={value: key for key, value in name_dict.items()}
        )
        assert len(network["id"]) == len(network["id"].unique()), (
            "The reach IDs much be unique in for the network to be valid, but there are"
            "duplicates"
        )
        reaches = cls._get_up_stream_reaches(
            network=network,
            starting_id=starting_id,
            area_threshold=area_threshold,
        )
        channel = cls(
            channel=reaches,
            resolution=resolution,
            sampling_direction=sampling_direction,
        )
        return channel

    @classmethod
    def _get_up_stream_reaches(
        cls,
        network: geopandas.GeoDataFrame,
        starting_id: int,
        area_threshold: float = None,
    ):
        """A function to trace the largest network branch upstream from a starting id.

        There must only be one reference to each ID, and no circular relationships in
        the to_node and from_node's.'

        Parameters
        ----------

        network
            Contains geometry and relational information between upstream and downstream
            reaches.
        starting_id
            The ID of the reach to trace upstream from.
        name_dict
            The column names of the network.
        area_threshold
            The minimum upstream area for upstream reaches to be included.
        """
        reaches_index = network[network["id"] == starting_id].index.tolist()

        # While loop with several break statements and asserts to avoid run-away code
        while True:
            upstream_reaches = network[
                network["to_node"] == network.loc[reaches_index[-1]]["from_node"]
            ][["area", "id"]]
            if len(upstream_reaches) == 0:
                # No more upstream reached
                break
            # Select the reach with the largest upstream area
            max_index = upstream_reaches["area"].idxmax()
            if (
                area_threshold is not None
                and upstream_reaches.loc[max_index]["area"] < area_threshold
            ):
                # The minimum upstream area threshold has been reached
                break
            next_index = upstream_reaches.loc[max_index]["id"]
            assert next_index not in numpy.array(reaches_index), (
                "The same reach ID is referenced twice indicating circular network "
                "connections"
            )
            reaches_index.append(network[network["id"] == next_index].index[0])
        reaches = network.loc[reaches_index]
        return reaches

    def get_parametric_spline_fit_points(self, k: int = 3, spacing: float = None):
        """Return the spline smoothed polyline points created from two splines defining
        a parametric curve fit to points along the channel. The curve is resampled at
        even spacing once the splines are fit.
        If no spacing is provided the channel corner points are used, if a spacing is
        provided the channel corner points with sampling at the spacing are used.

        Parameters
        ----------

        k
            The polynomial degree. Should be off. 1 <= k <= 5.
        spacing
            The spacing between sampled points along straight segments
        """

        # Get points along channel
        if spacing is None:
            xy = self._get_corner_points(
                channel=self.channel, sampling_direction=self.sampling_direction
            )
        else:
            xy = self.get_spaced_points_with_corners(
                channel=self.channel,
                sampling_direction=self.sampling_direction,
                spacing=spacing,
            )
        if len(xy[0]) > 3:  # default k= 3, must be greater to fit with knots
            xy = self._fit_spline_between_xy(xy, k)
        spline_channel = shapely.geometry.LineString(xy.T)
        # resample at even spacing
        xy = []
        for distance in numpy.arange(
            0, spline_channel.length + self.resolution / 2, self.resolution
        ):
            xy.append(spline_channel.interpolate(distance))
        spline_channel = shapely.geometry.LineString(xy)
        return numpy.array(spline_channel.xy)

    def get_parametric_spline_fit(self, k: int = 3, spacing: float = None):
        """Return the spline smoothed polyline created from two splines defining a
        parametric curve fit to points along the channel. The curve is resampled at even
        spacing once the splines are fit.
        If no spacing is provided the channel corner points are used, if a spacing is
        provided the channel corner points with sampling at the spacing are used.

        Parameters
        ----------

        k
            The polynomial degree. Should be off. 1 <= k <= 5.
        spacing
            The spacing between sampled points along straight segments
        """

        # Get spline points
        xy = self.get_parametric_spline_fit_points(k=k, spacing=spacing)
        # create dataframe
        spline_channel = shapely.geometry.LineString(xy.T)
        spline_channel = geopandas.GeoDataFrame(
            geometry=[spline_channel], crs=self.channel.crs
        )
        return spline_channel

    def get_b_spline_fit(
        self, smoothing_multiplier: float = 50, spacing: float = None
    ) -> numpy.ndarray:
        """Return the spline smoothed polyline created using a B-spline fit to corner
        points.
        If no spacing is provided the channel corner points are used, if a spacing is
        provided the channel corner points with sampling at the spacing are used.

        Parameters
        ----------

        smoothing_multiplier
            The polynomial degree. Should be off. 1 <= k <= 5.
        spacing
            The spacing between sampled points along straight segments
        """
        xy = self.get_b_spline_fit_points(
            smoothing_multiplier=smoothing_multiplier, spacing=spacing
        )
        spline_channel = shapely.geometry.LineString(xy)
        spline_channel = geopandas.GeoDataFrame(
            geometry=[spline_channel], crs=self.channel.crs
        )
        return spline_channel

    def get_b_spline_fit_points(
        self, smoothing_multiplier: float = 50, spacing: float = None
    ) -> numpy.ndarray:
        """Return the spline smoothed polyline points created using a B-spline fit to
        corner points.
        If no spacing is provided the channel corner points are used, if a spacing is
        provided the channel corner points with sampling at the spacing are used.

        Parameters
        ----------

        smoothing_multiplier
            The polynomial degree. Should be off. 1 <= k <= 5.
        spacing
            The spacing between sampled points along straight segments
        """
        if spacing is None:
            xy = self._get_corner_points(
                channel=self.channel, sampling_direction=self.sampling_direction
            )
        else:
            xy = self.get_spaced_points_with_corners(
                channel=self.channel,
                sampling_direction=self.sampling_direction,
                spacing=spacing,
            )
        if len(xy[0]) > 3:  # There must be more than three points to fit a spline
            xy = self._fit_spline_through_xy(xy, smoothing_multiplier)
        return xy.T

    def get_channel_catchment(self, corridor_radius: float) -> geopandas.GeoDataFrame:
        """Create a catchment from the smooth channel and the specified
        radius.

        Parameters
        ----------

        corridor_radius
            The radius of the channel corridor. This will determine the width of
            the channel catchment.
        """

        smooth_channel = self.get_parametric_spline_fit()
        channel_catchment = geopandas.GeoDataFrame(
            geometry=smooth_channel.buffer(corridor_radius)
        )
        return channel_catchment

    def _remove_duplicate_points(cls, xy: numpy.ndarray) -> numpy.ndarray:
        """Remove duplicate xy pairs in a list of xy points.

        Parameters
        ----------

        xy
            A paired n x 2 array of x, y points.
        """
        xy_unique, indices = numpy.unique(xy, axis=1, return_index=True)
        indices.sort()
        xy = xy[:, indices]
        return xy

    def _get_corner_points(cls, channel, sampling_direction: int) -> numpy.ndarray:
        """Extract the corner points from the provided polyline.

        Parameters
        ----------

        channel
            A GeoDataFrame containing the channel centreline geometry.
        sample_direction
            Are the reaches sampled in the same direction they are ordered.
            1 if in the same direction, -1 if in the opposite direction.
        """

        x = []
        y = []
        for line_string in channel.geometry:
            xy = line_string.xy
            x.extend(xy[0][::sampling_direction])
            y.extend(xy[1][::sampling_direction])
        xy = numpy.array([x, y])
        xy = cls._remove_duplicate_points(xy)
        return xy

    def get_spaced_points(
        self, channel, spacing: float, sampling_direction: int
    ) -> numpy.ndarray:
        """Sample at the specified spacing along the entire line.

        Parameters
        ----------

        channel
            A GeoDataFrame containing the channel centreline geometry.
        spacing
            The spacing between sampled points along straight segments
        sample_direction
            Are the reaches sampled in the same direction they are ordered.
            1 if in the same direction, -1 if in the opposite direction.
        """

        # Combine the channel centreline into a single geometry
        xy_corner_points = self._get_corner_points(channel, sampling_direction)
        line_string = shapely.geometry.LineString(xy_corner_points.T)

        # Calculate the number of segments to break the line into.
        number_segment_samples = max(numpy.round(line_string.length / spacing), 2)
        segment_resolution = line_string.length / (number_segment_samples - 1)

        # Space points evenly along the entire line string.
        xy_spaced = [
            line_string.interpolate(i * segment_resolution)
            for i in numpy.arange(0, number_segment_samples, 1)
        ]

        # Check for and remove duplicate points
        xy = numpy.array(shapely.geometry.LineString(xy_spaced).xy)
        xy = self._remove_duplicate_points(xy)

        return xy

    def get_spaced_points_with_corners(
        self, channel, spacing: float, sampling_direction: int
    ) -> numpy.ndarray:
        """Sample at the specified spacing along each straight segment.

        Parameters
        ----------

        channel
            A GeoDataFrame containing the channel centreline geometry.
        spacing
            The spacing between sampled points along straight segments
        sample_direction
            Are the reaches sampled in the same direction they are ordered.
            1 if in the same direction, -1 if in the opposite direction.
        """

        # Combine the channel centreline into a single geometry
        xy_corner_points = self._get_corner_points(channel, sampling_direction)
        line_string = shapely.geometry.LineString(xy_corner_points.T)

        xy_segment = line_string.xy
        x = xy_segment[0]
        y = xy_segment[1]
        xy_spaced = []

        # Cycle through each segment sampling along it
        for i in numpy.arange(0, len(x) - 1, 1):
            line_segment = shapely.geometry.LineString(
                [[x[i], y[i]], [x[i + 1], y[i + 1]]]
            )

            number_segment_samples = max(numpy.round(line_segment.length / spacing), 2)
            segment_resolution = line_segment.length / (number_segment_samples - 1)

            xy_spaced.extend(
                [
                    line_segment.interpolate(i * segment_resolution)
                    for i in numpy.arange(0, number_segment_samples)
                ]
            )
        # Check for and remove duplicate points
        xy = numpy.array(shapely.geometry.LineString(xy_spaced).xy)
        xy = self._remove_duplicate_points(xy)

        return xy

    def _fit_spline_through_xy(
        self, xy: numpy.ndarray, smoothing_multiplier: float
    ) -> numpy.ndarray:
        """Fits a B-spline representation of the curve represented by xy. This is
        sampled at the channel resolution.

        Parameters
        ----------

        xy
            A paired n x 2 array of x, y points.
        smoothing_multiplier
            This is multiplied by the number of aligned_centreline points and
            passed into the scipy.interpolate.splprep.
        """

        smoothing_factor = smoothing_multiplier * len(xy[0])

        tck_tuple, u_input = scipy.interpolate.splprep(xy, s=smoothing_factor)

        # Sample every roughly res along the spine with rough line length estimate
        line_length = shapely.geometry.LineString(xy.T).length
        sample_step_u = 1 / round(line_length / self.resolution)
        # Increase sample range 1 past in each direction to avoid shrtinage of the line
        u_sampled = numpy.arange(-sample_step_u, 1 + 2 * sample_step_u, sample_step_u)
        xy_sampled = scipy.interpolate.splev(u_sampled, tck_tuple)
        xy_sampled = numpy.array(xy_sampled)

        return xy_sampled

    def _fit_spline_between_xy(self, xy: numpy.ndarray, k: int) -> numpy.ndarray:
        """Fits two splines using knots to define a parametric curve made of x(t) and
        y(t) curves.
        Note that the xy points must be evenly spaced if the output points are to be
        evenly spaced.

        Parameters
        ----------

        xy
            A paired n x 2 array of x, y points.
        k
            The polynomial degree. Should be off. 1 <= k <= 5.
        """

        num_points = len(xy[0])

        assert num_points > k, (
            "scipy.interpolate require num_points > k." + "Select a larger k."
        )

        knotspace = range(num_points)
        knots = scipy.interpolate.InterpolatedUnivariateSpline(
            knotspace, knotspace, k=k
        ).get_knots()
        knots_full = numpy.concatenate(([knots[0]] * k, knots, [knots[-1]] * k))

        tckX = knots_full, xy[0], k
        tckY = knots_full, xy[1], k

        splineX = scipy.interpolate.UnivariateSpline._from_tck(tckX)
        splineY = scipy.interpolate.UnivariateSpline._from_tck(tckY)

        # get number of points to sample spline at
        line_length = shapely.geometry.LineString(xy.T).length
        number_of_samples = round(line_length / self.resolution)

        u_sampled = numpy.linspace(0, len(xy[0]) - 1, number_of_samples)
        x_sampled = splineX(u_sampled)
        y_sampled = splineY(u_sampled)

        return numpy.array([x_sampled, y_sampled])


class InterpolateMeasuredElevations:
    """Interpolate measured river-bed elevations.

    Requires LineStrings of river-bed elevations and LineStrings defining the
    left and right riverbanks.
    """

    def __init__(
        self,
        riverbank_file: pathlib.Path,
        measured_sections_file: pathlib.Path,
        thalweg_file: pathlib.Path,
        cross_section_spacing: int,
        crs: int,
    ):
        """Set up interpolation of measured river-bed elevations along
        equally spaced cross sections."""
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        self.riverbanks = geopandas.read_file(riverbank_file).explode(ignore_index=True)
        self.measured_sections = geopandas.read_file(measured_sections_file).explode(
            ignore_index=True
        )
        self.cross_section_spacing = cross_section_spacing
        self.crs = crs

        if thalweg_file is None:
            self.thalweg = None
        else:
            self.thalweg = geopandas.read_file(thalweg_file).explode(ignore_index=True)

        self.check_valid_inputs()

    def check_valid_inputs(self):
        """Check expected entries in the input data"""

        # Check expected riverbank information
        if self.riverbanks.crs is None:
            raise Exception("CRS required for self.measured_sections. Is None.")
        if (
            len(self.riverbanks.columns) != 2
            and "Name" not in self.riverbanks.columns
            and "geometry" not in self.riverbanks.columns
        ):
            raise Exception(
                "Unexpected columns for self.riverbanks. Expecting"
                " ['Name', 'geometry'], but got"
                f" {self.riverbanks.columns}"
            )

        if (
            len(self.riverbanks) != 2
            and not (self.riverbanks["Name"] == "Right").any()
            and not (self.riverbanks["Name"] == "Left").any()
        ):
            raise Exception(
                "Unexpected row for self.riverbanks. Expecting two"
                " rows with names ['Right', 'Left'], but got"
                f" {self.riverbanks['Name']}"
            )

        # Check the riverbank lines are both in the same direction
        if self.riverbanks.iloc[0].geometry.interpolate(0, normalized=True).distance(
            self.riverbanks.loc[1].geometry.interpolate(0, normalized=True)
        ) > self.riverbanks.iloc[0].geometry.interpolate(0, normalized=True).distance(
            self.riverbanks.loc[1].geometry.interpolate(1, normalized=True)
        ) or (
            self.riverbanks.iloc[0]
            .geometry.interpolate(1, normalized=True)
            .distance(self.riverbanks.loc[1].geometry.interpolate(1, normalized=True))
            > self.riverbanks.iloc[0]
            .geometry.interpolate(1, normalized=True)
            .distance(self.riverbanks.loc[1].geometry.interpolate(0, normalized=True))
        ):
            self.logger.Warning(
                "It appears that the `right` and `left` banks are"
                "defined in different directions based on the "
                "relative distance between the endpoints. Please "
                "define both as either upstream or downstream."
            )

        if self.riverbanks.crs is None:
            raise Exception(
                "self.riverbanks must have a valid crs. Instead"
                f"has {self.riverbanks.crs}"
            )

        # Check valid measured cross section information
        if self.measured_sections.crs is None:
            raise Exception("CRS required for self.measured_sections. Is None.")
        if not (self.measured_sections.geometry.type == "LineString").all():
            raise Exception(
                "The individual sections of the self.measured_sections must "
                "all be of geometry type `LineString`. These are of type"
                f"{self.measured_sections.geometry.type}"
            )

        # Set the CRS to be that defined for the output
        self.riverbanks.to_crs(self.crs, inplace=True)
        self.measured_sections.to_crs(self.crs, inplace=True)

        # Check thalweg is valid if specified
        if self.thalweg is not None:
            if self.thalweg.crs is None:
                raise Exception("CRS required for self.measured_sections. Is None.")
            if not (self.thalweg.geometry.type == "LineString").all():
                raise Exception(
                    "The self.thalweg must be of geometry type `LineString`."
                    f" It is of type{self.thalweg.geometry.type}"
                )
            if len(self.thalweg) != 1:
                raise Exception(
                    "Unexpected number of rows for self.thalweg. Expecting one"
                    f" row got {self.thalweg}"
                )
            self.thalweg.to_crs(self.crs, inplace=True)

    def interpolate(self, samples_per_section: int, thalweg_centre: bool = True):
        """Interpolate with equally spaced points along each cross section

        Parameters
        ----------

        number_samples
            The number of samples along each cross section."""

        # Create the river polygon
        polygon = geopandas.GeoDataFrame(
            geometry=[
                shapely.geometry.Polygon(
                    numpy.append(
                        self.riverbanks[self.riverbanks["Name"] == "Right"]
                        .iloc[0]
                        .geometry.coords,
                        self.riverbanks[self.riverbanks["Name"] == "Left"]
                        .iloc[0]
                        .geometry.coords[::-1],
                        axis=0,
                    )
                )
            ],
            crs=self.riverbanks.crs,
        )
        # Clip measured sections
        self.measured_sections = self.measured_sections.clip(polygon).sort_index()
        if not (self.measured_sections.geometry.type == "LineString").all():
            raise Exception(
                "The individual sections of the self.measured_sections must "
                "all be of geometry type `LineString` after clipping. Instead"
                f"{self.measured_sections.geometry.type}"
            )
        measured_sections_exploded = self.measured_sections.apply(
            lambda row: shapely.geometry.MultiPoint(row["geometry"].coords), axis=1
        ).explode(index_parts=True)

        # create cross sections
        if self.thalweg is None:
            cross_sections = self.create_cross_sections_from_banks()
            self.uniform_spacing(
                samples_per_section=samples_per_section, cross_sections=cross_sections
            )
        else:
            cross_sections = self.create_cross_sections_from_thalweg(
                river_polygon=polygon
            )
            self.thalweg_centred_spacing(
                samples_per_section=samples_per_section, cross_sections=cross_sections
            )

        # Map values to cross sections
        cross_sections_exploded = (
            cross_sections[["Sections"]]
            .set_geometry("Sections", crs=self.riverbanks.crs)
            .explode(index_parts=True)
        )

        # Map measured section values then interpolated down/up river
        nearest_cross_section_point_indices = measured_sections_exploded.apply(
            lambda row: row.distance(
                cross_sections["Sections"].explode(index_parts=True)
            ).idxmin()
        ).unique()
        cross_sections_exploded["z"] = numpy.nan
        cross_sections_exploded.loc[
            nearest_cross_section_point_indices, "z"
        ] = cross_sections_exploded.loc[
            nearest_cross_section_point_indices, "Sections"
        ].apply(
            lambda point: measured_sections_exploded.loc[
                point.distance(measured_sections_exploded).idxmin()
            ].z
        )
        cross_sections_exploded["z"] = (
            cross_sections_exploded["z"]
            .groupby(level=1, group_keys=False)
            .apply(lambda group: group.interpolate(limit_direction="both"))
        )

        # Return river polygon and sampled cross sections
        return polygon, cross_sections_exploded

    def uniform_spacing(self, samples_per_section: int, cross_sections):
        """Interpolate with equally spaced points along each cross section

        Parameters
        ----------

        number_samples
            The number of samples along each cross section."""

        normalised_node_locations = numpy.arange(
            0, 1 + 1.0 / samples_per_section, 1.0 / samples_per_section
        )
        cross_sections["Sections"] = cross_sections["Sections"].apply(
            lambda line: shapely.geometry.MultiPoint(
                line.interpolate(normalised_node_locations, normalized=True)
            )
        )

    def thalweg_centred_spacing(
        self,
        samples_per_section: int,
        cross_sections: geopandas.GeoDataFrame,
    ):
        """Interpolate with equal number of equally spaced points on each side
        of the Thalweg.

        Parameters
        ----------

        number_samples
            The number of samples along each cross section."""

        intersection_points = cross_sections.intersection(self.thalweg.iloc[0].geometry)

        # Calculate the normalised thalweg location at each measured section
        def calculate_normalised_thalweg_location(thalweg_point, geometry):
            """Tuple of the section index, and the point index along the section"""
            left_bank_distance = thalweg_point.distance(
                shapely.geometry.Point(geometry.coords[0])
            )
            right_bank_distance = thalweg_point.distance(
                shapely.geometry.Point(geometry.coords[-1])
            )
            normalised_thalweg_location = left_bank_distance / (
                left_bank_distance + right_bank_distance
            )

            return normalised_thalweg_location

        cross_sections["Thalweg ratio"] = cross_sections.apply(
            lambda row: calculate_normalised_thalweg_location(
                intersection_points.loc[row.name],
                row.geometry,
            ),
            axis=1,
        )

        # Define equal sample locations on each side of the Thalweg
        def split_line_to_nodes(line, thalweg_ratio, samples_per_section):
            """Split line into n_nodes points half equally spaced on each side of the Thalweg"""
            normalised_node_locations = numpy.concatenate(
                [
                    numpy.arange(samples_per_section)
                    * thalweg_ratio
                    / samples_per_section,
                    numpy.arange(samples_per_section + 1)
                    * (1 - thalweg_ratio)
                    / samples_per_section
                    + thalweg_ratio,
                ]
            )
            return shapely.geometry.MultiPoint(
                line.interpolate(normalised_node_locations, normalized=True)
            )

        # Apply the function for sampling along each cross section
        cross_sections["Sections"] = cross_sections[
            ["geometry", "Thalweg ratio"]
        ].apply(
            lambda row: split_line_to_nodes(
                row["geometry"],
                row["Thalweg ratio"],
                samples_per_section=samples_per_section,
            ),
            axis=1,
        )

    def thalweg_from_measured_centred_spacing(
        self,
        samples_per_section: int,
        cross_sections: geopandas.GeoDataFrame,
        measured_sections_exploded: geopandas.GeoDataFrame,
    ):
        """Interpolate with equal number of equally spaced points on each side
        of the Thalweg.

        Parameters
        ----------

        number_samples
            The number of samples along each cross section."""

        # Calculate the normalised thalweg location at each measured section
        def calculate_normalised_thalweg_location(indices: tuple, sections_exploded):
            """Tuple of the section index, and the point index along the section"""
            thalweg_point = sections_exploded[indices]
            left_bank_distance = thalweg_point.distance(
                sections_exploded.loc[indices[0]][0]
            )
            right_bank_distance = thalweg_point.distance(
                sections_exploded.loc[indices[0]][
                    len(sections_exploded.loc[indices[0]]) - 1
                ]
            )
            normalised_thalweg_location = left_bank_distance / (
                left_bank_distance + right_bank_distance
            )

            return normalised_thalweg_location

        thalweg_indices = (
            measured_sections_exploded.apply(lambda row: row.z)
            .groupby(level=0)
            .idxmin()
        )
        thalweg_points = measured_sections_exploded[thalweg_indices]

        # Linearly interpolate the normalised Thalewg location along the cross sections
        cross_sections["Thalweg ratio"] = numpy.nan
        cross_sections.loc[
            thalweg_indices.apply(
                lambda row: cross_sections["Sections"]
                .distance(thalweg_points[row])
                .idxmin()
            ),
            "Thalweg ratio",
        ] = thalweg_indices.apply(
            lambda row: calculate_normalised_thalweg_location(
                row, measured_sections_exploded
            )
        ).array
        cross_sections["Thalweg ratio"].interpolate(
            limit_direction="both", inplace=True
        )

        # Define equal sample locations on each side of the Thalweg
        def split_line_to_nodes(line, thalweg_ratio, samples_per_section):
            """Split line into n_nodes points half equally spaced on each side of the Thalweg"""
            normalised_node_locations = numpy.concatenate(
                [
                    numpy.arange(samples_per_section)
                    * thalweg_ratio
                    / samples_per_section,
                    numpy.arange(samples_per_section + 1)
                    * (1 - thalweg_ratio)
                    / samples_per_section
                    + thalweg_ratio,
                ]
            )
            return shapely.geometry.MultiPoint(
                line.interpolate(normalised_node_locations, normalized=True)
            )

        # Apply the function for sampling along each cross section
        cross_sections["Sections"] = cross_sections[
            ["Sections", "Thalweg ratio"]
        ].apply(
            lambda row: split_line_to_nodes(
                row["Sections"],
                row["Thalweg ratio"],
                samples_per_section=samples_per_section,
            ),
            axis=1,
        )

    def create_cross_sections_from_banks(self):
        # work out number of cross sections
        n_cross_sections = round(
            self.riverbanks.length.max() / self.cross_section_spacing
        )

        # Split riverbank polylines
        normalised_sample_locations = (
            numpy.arange(n_cross_sections + 1) * 1 / n_cross_sections
        )
        self.riverbanks["geometry"] = self.riverbanks["geometry"].apply(
            lambda row: shapely.geometry.MultiPoint(
                row.interpolate(normalised_sample_locations, normalized=True)
            )
        )

        # Reshape to separate right and left column - split lines to points
        cross_sections = self.riverbanks.explode(index_parts=True)
        cross_sections = pandas.concat(
            [
                cross_sections[cross_sections["Name"] == "Right"]
                .droplevel(0)
                .geometry.rename("Right"),
                cross_sections[cross_sections["Name"] == "Left"]
                .droplevel(0)
                .geometry.rename("Left"),
            ],
            axis=1,
        )

        # Create cross sections
        cross_sections["Sections"] = cross_sections.apply(
            lambda row: shapely.geometry.LineString([row["Right"], row["Left"]]), axis=1
        )
        return cross_sections

    def create_cross_sections_from_thalweg(
        self,
        river_polygon: geopandas.GeoDataFrame,
        max_bank_width_multiplier: float = 3,
    ):
        # work out number of cross sections
        n_cross_sections = round(self.thalweg.length.max() / self.cross_section_spacing)

        # Resample thalweg at speified long section interval
        normalised_sample_locations = (
            numpy.arange(n_cross_sections + 1) * 1 / n_cross_sections
        )
        self.thalweg["geometry"] = self.thalweg["geometry"].apply(
            lambda row: shapely.geometry.LineString(
                row.interpolate(normalised_sample_locations, normalized=True)
            )
        )

        # Calculate the maximum required cross section with
        max_bank_width = max_bank_width_multiplier * numpy.max(
            [
                self.riverbanks.distance(shapely.geometry.Point(point)).max()
                for point in self.thalweg.iloc[0].geometry.coords
            ]
        )

        # Reshape to separate right and left column - split lines to points
        cross_sections = node_centred_reach_cross_section(
            sampled_channel=self.thalweg, transect_radius=max_bank_width
        )
        # Clip to river polygon - take the zero index which should be the one most in the centre
        cross_sections = cross_sections.clip(river_polygon).sort_index()
        cross_sections = cross_sections.explode(index_parts=True)[
            cross_sections.explode(index_parts=True).index.get_level_values(1) == 0
        ].reset_index(drop=True)
        # Check all intersect with the thalweg
        if not cross_sections.explode().intersects(self.thalweg.iloc[0].geometry).all():
            self.logger.warning(
                "Not all cross section segments intersect the Thalweg. Dropping "
                "those not intersecting the thalweg. Could be due to concavities "
                "in the riverbank delinations. Consider revising if results aren't "
                "satisfactory."
            )
            cross_sections = cross_sections.explode(index_parts=False)[
                cross_sections.explode(index_parts=False).intersects(
                    self.thalweg.iloc[0].geometry
                )
            ].reset_index(drop=True)
        return cross_sections


class ChannelCharacteristics:
    """A class to estimate the width, slope and other characteristics of a
    channel from a detailed DEM and a river network."""

    def __init__(
        self,
        gnd_dem: xarray.Dataset,
        veg_dem: xarray.Dataset,
        cross_section_spacing: float,
        resolution: float,
        debug: bool = False,
    ):
        """Setup for estimating river characteristics from DEM cross sections.

        gnd_dem
            The ground DEM along the channel
        veg_dem
            The vegetation DEM along the channel
        cross_section_spacing
            The spacing down channel of the cross sections.
        resolution
            The resolution to sample at.
        """

        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        self.gnd_dem = gnd_dem
        self.veg_dem = veg_dem
        self.cross_section_spacing = cross_section_spacing
        self.resolution = resolution
        self.transect_radius = None
        self.debug = debug

    @property
    def number_of_samples(self) -> int:
        """Return the number of samples to take along cross_sections. This should
        be an odd number. Subtract 1 instead of adding to ensure within the
        generated DEM."""

        assert (
            self.transect_radius is not None
        ), "Transect radius must be set before this is called"
        return int(self.transect_radius / self.resolution) * 2 - 1

    def calculate_min_z_start_i(self, min_z_search_radius) -> int:
        """Return the starting index of samples along each transect to begin
        looking for the minimum z.

        Parameters
        ----------

        min_z_search_radius
            The distance to search from the centre.
        """

        number_min_z_samples = int(min_z_search_radius / self.resolution) * 2 - 1

        return int((self.number_of_samples - number_min_z_samples) / 2)

    def calculate_min_z_stop_i(self, min_z_search_radius) -> int:
        """Return the stopping index of samples along each transect to begin
        looking for the minimum z.

        Parameters
        ----------

        min_z_search_radius
            The distance to search from the centre.
        """

        return int(
            self.number_of_samples - self.calculate_min_z_start_i(min_z_search_radius)
        )

    @property
    def centre_index(self) -> int:
        """Return the centre index for samples taken along a transect."""
        return int(numpy.floor(self.number_of_samples / 2))

    def _segment_slope(self, x_array, y_array, index):
        """Return the slope and length characteristics of a line segment.

        Parameters
        ----------

        x_array
            The x values of all polyline nodes.
        y_array
            The y values of all polyline nodes.
        index
            The segment index (the index of the starting node in the segment)
        """
        length = numpy.sqrt(
            (x_array[index + 1] - x_array[index]) ** 2
            + (y_array[index + 1] - y_array[index]) ** 2
        )
        dx = (x_array[index + 1] - x_array[index]) / length
        dy = (y_array[index + 1] - y_array[index]) / length
        return dx, dy, length

    def _estimate_water_level_and_slope(self, cross_sections: geopandas.GeoDataFrame):
        """Estimate the water level and slope from the minimum z heights along
        the sampled cross_sections after applying appropriate smoothing and
        constraints to ensure it is monotonically increasing. Values are stored
        in the cross_sections.

        Parameters
        ----------

        cross_sections
            The cross_sections with geometry defined as polylines.
        """

        # Min z values as the water surface. Ensure no NaN
        cross_sections["min_z_centre"] = cross_sections["min_z_centre"].interpolate(
            "index", limit_direction="both"
        )
        # Unimodal enforaces monotonically increasing
        cross_sections["min_z_centre_unimodal"] = self._unimodal_smoothing(
            cross_sections["min_z_centre"]
        )

        # Slope from the water surface - interpolate to fill any Nan
        cross_sections["slope"] = (
            cross_sections["min_z_centre_unimodal"].diff() / self.cross_section_spacing
        )
        cross_sections["slope"] = cross_sections["slope"].interpolate(
            "index", limit_direction="both"
        )

    def _smooth_widths_and_thresholds(self, cross_sections: geopandas.GeoDataFrame):
        """Record valid widths and thresholds and calculate their rolling means.

        Parameters
        ----------

        cross_sections
            The elevations and calculated widths and thresholds for each sampled cross
            section
        """

        invalid_mask = numpy.logical_not(cross_sections["valid"])

        # Tidy up widths - pull out the valid widths
        cross_sections["valid_widths"] = cross_sections["widths"]
        cross_sections.loc[invalid_mask, "valid_widths"] = numpy.nan

        # Flat widths
        cross_sections["valid_flat_widths"] = cross_sections["flat_widths"]
        cross_sections.loc[invalid_mask, "valid_flat_widths"] = numpy.nan

        # Tidy up thresholds - pull out the valid thresholds
        cross_sections["valid_threhold"] = cross_sections["threshold"]
        cross_sections.loc[invalid_mask, "valid_threhold"] = numpy.nan

    def sample_cross_sections(
        self, cross_sections: geopandas.GeoDataFrame, min_z_search_radius: float
    ):
        """Sample ground and vegetation elevations along channel cross sections.

        For each cross section, sample both DEMs at intervals of
        ``self.resolution`` along a transect centered on its midpoint. The
        nearest DEM cell is used for each sample, with no maximum search
        distance. The minimum ground elevation within the central search
        radius is added to ``cross_sections`` as ``min_z_centre``.

        Parameters
        ----------
        cross_sections
            GeoDataFrame of cross sections. Each row must provide ``mid_x``,
            ``mid_y``, ``nx``, and ``ny`` fields used to locate and orient its
            transect. Coordinates must use the same horizontal CRS as the
            ground and vegetation DEMs.
        min_z_search_radius
            Distance from the transect midpoint over which to find the
            minimum ground elevation. Must use the same units as
            ``self.resolution``.

        Returns
        -------
        dict
            Mapping with ``gnd_elevations`` and ``veg_elevations`` keys. Each
            value is a list containing one NumPy array of sampled elevations
            per cross section. The input ``cross_sections`` is also modified
            in place by adding ``min_z_centre``.

        Notes
        -----
        Missing DEM elevations are returned as NaN. If the central search
        window contains no valid ground elevations, ``min_z_centre`` is NaN.
        Flattened DEM arrays are reused for all transects within this call.
        Elevations in metres.
        """

        # The number of transect samples - ensure odd - defined from the first
        sample_index_array = numpy.arange(
            -numpy.floor(self.number_of_samples / 2),
            numpy.floor(self.number_of_samples / 2) + 1,
            1,
        )

        min_z_start_i = self.calculate_min_z_start_i(min_z_search_radius)
        min_z_stop_i = self.calculate_min_z_stop_i(min_z_search_radius)

        cross_section_elevations = {"gnd_elevations": [], "veg_elevations": []}
        min_z_centre = []

        # create tree of ground values to sample from
        grid_x, grid_y = numpy.meshgrid(self.gnd_dem.x, self.gnd_dem.y)
        xy_in = numpy.concatenate(
            [[grid_x.flatten()], [grid_y.flatten()]], axis=0
        ).transpose()
        gnd_tree = scipy.spatial.KDTree(xy_in)

        # create tree of vegetation values to sample from
        grid_x, grid_y = numpy.meshgrid(self.veg_dem.x, self.veg_dem.y)
        xy_in = numpy.concatenate(
            [[grid_x.flatten()], [grid_y.flatten()]], axis=0
        ).transpose()
        veg_tree = scipy.spatial.KDTree(xy_in)

        if not cross_sections.empty:
            gnd_values = self.gnd_dem.z.data.flatten()
            veg_values = self.veg_dem.z.data.flatten()

        # cycle through each transect - calculate sample points then look up
        for index, row in cross_sections.iterrows():
            # Calculate xx, and yy points to sample at
            xx = row["mid_x"] + sample_index_array * self.resolution * row["nx"]
            yy = row["mid_y"] + sample_index_array * self.resolution * row["ny"]
            xy_points = numpy.concatenate([[xx], [yy]], axis=0).transpose()

            # Sample the vegetation elevations at along the transect
            distances, indices = veg_tree.query(xy_points)
            elevations = veg_values[indices]
            cross_section_elevations["veg_elevations"].append(elevations)

            # Sample the ground elevations at along the transect
            distances, indices = gnd_tree.query(xy_points)
            elevations = gnd_values[indices]
            cross_section_elevations["gnd_elevations"].append(elevations)

            # Find the min elevation along the middle of each cross section
            if (
                len(elevations[min_z_start_i:min_z_stop_i])
                - numpy.sum(numpy.isnan(elevations[min_z_start_i:min_z_stop_i]))
                > 0
            ):
                min_index = numpy.nanargmin(elevations[min_z_start_i:min_z_stop_i])
                min_z_centre.append(elevations[min_z_start_i + min_index])
            else:
                min_z_centre.append(numpy.nan)
        # Set min_z in the cross sections
        cross_sections["min_z_centre"] = min_z_centre

        return cross_section_elevations

    def fixed_thresholded_widths_from_centre_within_radius(
        self,
        cross_sections: geopandas.GeoDataFrame,
        cross_section_elevations: dict,
        threshold: float,
        resolution: float,
        search_radius: float,
        min_channel_width: float,
    ):
        """Estimate width using a bank-height threshold above the water level.

        Search outward from the centre, detecting a bank after encountering a
        value below the threshold. Select the widest channel within the radius.

        Parameters
        ----------

        cross_sections
            The cross_sections with geometry defined as polylines.
        cross_section_elevations
            The sampled elevations along the cross_sections.
        threshold
            The height above the water level to detect as a bank.
        resolution
            The resolution to sample at.
        search_radius
            The distance to search side to side from the centre index.
        min_channel_width
            The minimum width of a 'valid' channel.
        """

        search_radius_index = int(search_radius / self.resolution)
        widths = {
            "widths": [],
            "first_bank_i": [],
            "last_bank_i": [],
            "channel_count": [],
        }

        for j in range(len(cross_section_elevations["gnd_elevations"])):
            assert (
                len(cross_section_elevations["gnd_elevations"][j])
                == self.number_of_samples
            ), "Expect fixed length"

            gnd_samples = cross_section_elevations["gnd_elevations"][j]
            veg_samples = cross_section_elevations["veg_elevations"][j]
            start_index = self.centre_index
            z_water = cross_sections.iloc[j]["min_z_centre_unimodal"]

            start_i, stop_i, channel_count = self.fixed_threshold_width(
                gnd_samples=gnd_samples,
                veg_samples=veg_samples,
                start_index=start_index,
                z_water=z_water,
                threshold=threshold,
                search_radius_index=search_radius_index,
                min_channel_width=min_channel_width,
            )

            # assign the longest width
            widths["first_bank_i"].append(start_i)
            widths["last_bank_i"].append(stop_i)
            widths["widths"].append((stop_i - start_i) * resolution)
            widths["channel_count"].append(channel_count)
        for key in widths.keys():
            cross_sections[key] = widths[key]
        # Record if the width is valid - only one possible channel that starts and ends
        # within the samples
        valid_mask = cross_sections["channel_count"] == 1
        valid_mask &= cross_sections["first_bank_i"] > 0
        valid_mask &= cross_sections["last_bank_i"] < self.number_of_samples - 1
        cross_sections["valid"] = valid_mask

    def variable_thresholded_widths_from_centre_within_radius(
        self,
        cross_sections: geopandas.GeoDataFrame,
        cross_section_elevations: dict,
        threshold: float,
        resolution: float,
        search_radius: float,
        maximum_threshold: float,
        min_channel_width=float,
    ):
        """Estimate width using a bank-height threshold above the water level.

        Search outward from the centre, detecting a bank after encountering a
        value below the threshold. Select the widest channel within the radius.

        Parameters
        ----------

        cross_sections
            The cross_sections with geometry defined as polylines.
        cross_section_elevations
            The sampled elevations along the cross_sections.
        threshold
            The height above the water level to detect as a bank.
        resolution
            The resolution to sample at.
        search_radius
            The distance to search side to side from the centre index.
        maximum_threshold
            The maximum amount to increase the bank height before stopping.
        min_channel_width
            The minimum width of a 'valid' channel.
        """

        search_radius_index = int(search_radius / self.resolution)

        widths = {
            "widths": [],
            "first_bank_i": [],
            "last_bank_i": [],
            "threshold": [],
            "channel_count": [],
            "flat_widths": [],
            "first_flat_bank_i": [],
            "last_flat_bank_i": [],
        }

        for j in range(len(cross_section_elevations["gnd_elevations"])):
            self.logger.info(
                f"Variable thresholding cross section {j} out of "
                f"{len(cross_section_elevations['gnd_elevations'])}"
            )
            assert (
                len(cross_section_elevations["gnd_elevations"][j])
                == self.number_of_samples
            ), "Expect fixed length"

            gnd_samples = cross_section_elevations["gnd_elevations"][j]
            veg_samples = cross_section_elevations["veg_elevations"][j]
            start_index = self.centre_index
            z_water = cross_sections.iloc[j]["min_z_centre_unimodal"]

            # Get width based on fixed threshold
            start_i, stop_i, channel_count = self.fixed_threshold_width(
                gnd_samples=gnd_samples,
                veg_samples=veg_samples,
                start_index=start_index,
                z_water=z_water,
                threshold=threshold,
                search_radius_index=search_radius_index,
                min_channel_width=min_channel_width,
            )

            widths["first_flat_bank_i"].append(start_i)
            widths["last_flat_bank_i"].append(stop_i)
            widths["flat_widths"].append((stop_i - start_i) * resolution)

            # Iterate out from the fixed threshold width until the banks go
            # down, or the max threshold is reached
            if (
                numpy.isnan(start_i)
                or numpy.isnan(stop_i)
                or numpy.isnan([gnd_samples[start_i], veg_samples[start_i]]).all()
                or numpy.isnan([gnd_samples[stop_i], veg_samples[stop_i]]).all()
            ):
                # No valid width or elevations to begin with
                dz_bankfull = numpy.nan
            else:
                # Calculate the threshold elevation (z)
                maximum_z = z_water + maximum_threshold
                # The bankfull indices - updated if moving out each iteration
                start_i_bf = start_i
                stop_i_bf = stop_i
                dwidth = 1  # Change in width this iteration
                # Calculate the initial end elevations - checked above not NaN
                prev_start_elevation = numpy.nanmin(
                    [gnd_samples[start_i], veg_samples[start_i]]
                )
                prev_stop_elevation = numpy.nanmin(
                    [gnd_samples[stop_i], veg_samples[stop_i]]
                )

                while (  # Stop when no move out or at end of section
                    start_i_bf > 0
                    and stop_i_bf < self.number_of_samples - 1
                    and dwidth > 0
                ):
                    dwidth = 0
                    # Get the current start elevation
                    elevations = [
                        gnd_samples[start_i_bf - 1],
                        veg_samples[start_i_bf - 1],
                    ]
                    if numpy.isnan(elevations).all():
                        start_elevation = numpy.nan
                    else:
                        start_elevation = numpy.nanmin(elevations)
                    # Get the current end elevation
                    elevations = [
                        gnd_samples[stop_i_bf + 1],
                        veg_samples[stop_i_bf + 1],
                    ]
                    if numpy.isnan(elevations).all():
                        stop_elevation = numpy.nan
                    else:
                        stop_elevation = numpy.nanmin(elevations)

                    # Move outwards if all Nan, or lowest is going up
                    if numpy.isnan(start_elevation):
                        # start is all NaN - move out
                        start_i_bf -= 1
                        dwidth += 1
                    elif numpy.isnan(stop_elevation):
                        # stop is all NaN - move out
                        stop_i_bf += 1
                        dwidth += 1
                    elif (
                        start_elevation <= stop_elevation
                        and start_elevation > prev_start_elevation
                        and start_elevation > z_water + threshold
                    ):
                        # Start is lowest and going up and above min threshold
                        start_i_bf -= 1
                        dwidth += 1
                        # update prev elevation
                        prev_start_elevation = start_elevation
                    elif (
                        stop_elevation <= start_elevation
                        and stop_elevation > prev_stop_elevation
                        and stop_elevation > z_water + threshold
                    ):
                        # stop is lowest and going up  and above min threshold
                        stop_i_bf += 1
                        dwidth += 1
                        # update prev elevation
                        prev_stop_elevation = stop_elevation
                    # Break if threshold is reached
                    if (
                        not numpy.isnan([start_elevation, stop_elevation]).all()
                        and numpy.nanmin([start_elevation, stop_elevation]).all()
                        > maximum_z
                    ):
                        break

                # Update with the final bankfull values
                start_i = start_i_bf
                stop_i = stop_i_bf
                z_bankfull = min(
                    max(prev_start_elevation, prev_stop_elevation), maximum_z
                )
                dz_bankfull = z_bankfull - z_water

            # Add section info to the list for all sections
            widths["first_bank_i"].append(start_i)
            widths["last_bank_i"].append(stop_i)
            widths["widths"].append((stop_i - start_i) * resolution)
            widths["threshold"].append(dz_bankfull)
            widths["channel_count"].append(channel_count)
        # Add threshold and width information as new columns to the GeoDataFrame.
        for key in widths.keys():
            cross_sections[key] = widths[key]
        # Check valid - one channel, start & end within section, non-NaN thres
        valid_mask = cross_sections["channel_count"] == 1
        valid_mask &= cross_sections["first_bank_i"] > 0
        valid_mask &= cross_sections["last_bank_i"] < self.number_of_samples - 1
        valid_mask &= numpy.logical_not(numpy.isnan(cross_sections["threshold"]))
        # valid_mask &= cross_sections["threshold"] < maximum_threshold
        cross_sections["valid"] = valid_mask

    def fixed_threshold_width(
        self,
        gnd_samples: numpy.ndarray,
        veg_samples: numpy.ndarray,
        start_index: int,
        z_water: float,
        threshold: float,
        search_radius_index: int,
        min_channel_width: float,
    ):
        """Calculate the maximum width for a cross section given a fixed
        threshold - checking outwards, forwards and backwards within the
        search radius.

        Parameters
        ----------

        gnd_samples
            The ground elevations for a single cross section.
        veg_samples
            The vegrtation elevations for the same cross section.
        start_index
            The index to start the outward search from.
        z_water
            The elevation of the water.
        threshold
            The height above the water level to detect as a bank.
        search_radius_index
            The distance in indices to search for the start of a channel away
            from the start_index
        min_channel_width
            The minimum width of a 'valid' channel.
        """

        start_i_list = []
        stop_i_list = []

        forwards_index = start_index
        backwards_index = start_index

        # check outwards
        start_i, stop_i = self.fixed_threshold_width_outwards(
            gnd_samples=gnd_samples,
            veg_samples=veg_samples,
            start_index=start_index,
            z_water=z_water,
            threshold=threshold,
        )
        if not numpy.isnan(start_i) and not numpy.isnan(stop_i):
            start_i_list.append(start_i)
            stop_i_list.append(stop_i)
            forwards_index = stop_i + 1
            backwards_index = start_i - 1
        # check forwards
        while forwards_index - start_index < search_radius_index:
            start_i, stop_i = self.fixed_threshold_width_forwards(
                gnd_samples=gnd_samples,
                veg_samples=veg_samples,
                start_index=forwards_index,
                z_water=z_water,
                threshold=threshold,
                stop_index=start_index + search_radius_index,
            )
            if not numpy.isnan(start_i) and not numpy.isnan(stop_i):
                start_i_list.append(start_i)
                stop_i_list.append(stop_i)
                forwards_index = stop_i + 1
            else:
                break
        # check backwards
        while start_index - backwards_index < search_radius_index:
            start_i, stop_i = self.fixed_threshold_width_backwards(
                gnd_samples=gnd_samples,
                veg_samples=veg_samples,
                start_index=backwards_index,
                z_water=z_water,
                threshold=threshold,
                stop_index=start_index - search_radius_index,
            )
            if not numpy.isnan(start_i) and not numpy.isnan(stop_i):
                start_i_list.append(start_i)
                stop_i_list.append(stop_i)
                backwards_index = start_i - 1
            else:
                break
        # cycle through getting the longest width
        start_i = numpy.nan
        stop_i = numpy.nan
        longest_width = 0
        channel_count = 0
        for i in range(len(start_i_list)):
            channel_width = stop_i_list[i] - start_i_list[i]
            if channel_width > longest_width:
                longest_width = stop_i_list[i] - start_i_list[i]
                start_i = start_i_list[i]
                stop_i = stop_i_list[i]
            if channel_width >= min_channel_width:
                channel_count += 1
        return start_i, stop_i, channel_count

    def fixed_threshold_width_outwards(
        self,
        gnd_samples: numpy.ndarray,
        veg_samples: numpy.ndarray,
        start_index: int,
        z_water: float,
        threshold: float,
    ):
        """If the start_index is nan or less than the threshold, then cycle
        outwards until each side has gone above the threshold.

        Parameters
        ----------

        gnd_samples
            The ground elevations for a single cross section.
        veg_samples
            The vegrtation elevations for the same cross section.
        start_index
            The index to start the outward search from.
        z_water
            The elevation of the water.
        threshold
            The height above the water level to detect as a bank.

        """

        start_i = numpy.nan
        stop_i = numpy.nan

        if veg_samples[start_index] - z_water < threshold or (
            numpy.isnan(veg_samples[start_index])
        ):
            for i in numpy.arange(0, self.number_of_samples + 1, 1):
                # work forward checking height
                if start_index + i < self.number_of_samples and numpy.isnan(stop_i):
                    gnd_elevation_over_minimum = veg_samples[start_index + i] - z_water

                    # Detect banks - either ground above threshold, or no ground with
                    # vegetation over threshold
                    if gnd_elevation_over_minimum > threshold:
                        # Leaving the channel
                        stop_i = start_index + i
                # work backward checking height
                if start_index - i >= 0 and numpy.isnan(start_i):
                    gnd_elevation_over_minimum = veg_samples[start_index - i] - z_water

                    # Detect bank
                    if gnd_elevation_over_minimum > threshold:
                        # Leaving the channel
                        start_i = start_index - i
                # break if both edges detected
                if not numpy.isnan(start_i) and not numpy.isnan(stop_i):
                    break
                # break if both ends of the sampled cross section reached
                if (  # Set to max range
                    start_index + i >= self.number_of_samples - 1
                    and start_index - i <= 0
                ):
                    start_i = 0
                    stop_i = self.number_of_samples - 1
                    break
        return start_i, stop_i

    def fixed_threshold_width_forwards(
        self,
        gnd_samples: numpy.ndarray,
        veg_samples: numpy.ndarray,
        start_index: int,
        z_water: float,
        threshold: float,
        stop_index: int,
    ):
        """Check for channels approaching forward.

        Parameters
        ----------

        gnd_samples
            The ground elevations for a single cross section.
        veg_samples
            The vegrtation elevations for the same cross section.
        start_index
            The index to start the outward search from.
        z_water
            The elevation of the water.
        threshold
            The height above the water level to detect as a bank.
        stop_index
            The maximum index to search through
        """

        for i in numpy.arange(start_index, stop_index + 1, 1):
            # check if in channel
            start_i, stop_i = self.fixed_threshold_width_outwards(
                gnd_samples=gnd_samples,
                veg_samples=veg_samples,
                start_index=i,
                z_water=z_water,
                threshold=threshold,
            )

            # break if both edges detected
            if not numpy.isnan(start_i) and not numpy.isnan(stop_i):
                break
        return start_i, stop_i

    def fixed_threshold_width_backwards(
        self,
        gnd_samples: numpy.ndarray,
        veg_samples: numpy.ndarray,
        start_index: int,
        z_water: float,
        threshold: float,
        stop_index: int,
    ):
        """Check for channels approaching backwards.

        Parameters
        ----------

        gnd_samples
            The ground elevations for a single cross section.
        veg_samples
            The vegrtation elevations for the same cross section.
        start_index
            The index to start the outward search from.
        z_water
            The elevation of the water.
        threshold
            The height above the water level to detect as a bank.
        stop_index
            The minimum index to search through
        """

        start_i = numpy.nan
        stop_i = numpy.nan

        for i in numpy.arange(start_index, stop_index - 1, -1):
            # Check if in channel
            start_i, stop_i = self.fixed_threshold_width_outwards(
                gnd_samples=gnd_samples,
                veg_samples=veg_samples,
                start_index=i,
                z_water=z_water,
                threshold=threshold,
            )

            # break if both edges detected
            if not numpy.isnan(start_i) and not numpy.isnan(stop_i):
                break
        return start_i, stop_i

    def _plot_results(
        self,
        cross_sections: geopandas.GeoDataFrame,
        threshold: float,
        aligned_channel: geopandas.GeoDataFrame = None,
        initial_spline: geopandas.GeoDataFrame = None,
        plot_cross_sections: bool = True,
    ):
        """Function used for debugging or interactively to visualised the
        samples and widths

        Parameters
        ----------

        cross_sections
            The cross_sections with geometry defined as polylines with width
            estimates.
        threshold
            The bank detection threshold.
        aligned_channel
            The aligned channel generated from the cross_sections
        initial_spline
            Channel centre spline at the start of the current operation.
        plot_cross_sections
            Plot the cross_sections or not.
        """

        # Plot cross_sections, widths, and centrelines on the DEM
        f, ax = matplotlib.pyplot.subplots(figsize=(40, 20))
        self.gnd_dem.z.plot(ax=ax, label="DEM")
        if plot_cross_sections:
            cross_sections.plot(
                ax=ax, color="aqua", linewidth=1, label="cross_sections"
            )
        cross_sections[cross_sections["valid"]].set_geometry("width_line").plot(
            ax=ax, color="red", linewidth=1.5, label="Valid widths"
        )
        cross_sections[numpy.logical_not(cross_sections["valid"])].set_geometry(
            "width_line"
        ).plot(ax=ax, color="salmon", linewidth=1.5, label="Invalid widths")
        if aligned_channel is not None:
            aligned_channel.plot(
                ax=ax, linewidth=2, color="green", zorder=4, label="Aligned channel"
            )
        if initial_spline is not None:
            initial_spline.plot(
                ax=ax, linewidth=2, color="blue", zorder=3, label="REC smooth splne"
            )
        if "perturbed_midpoints" in cross_sections.columns:
            cross_sections.set_geometry("perturbed_midpoints").plot(
                ax=ax, color="aqua", zorder=5, markersize=5, label="Perturbed midpoints"
            )
        ax.set(title=f"Raster Layer with Vector Overlay. Thresh {threshold}")
        ax.axis("off")
        matplotlib.pyplot.legend()
        matplotlib.pyplot.show()

        # Plot the various min_z values if they have been added to the cross_sections
        f, ax = matplotlib.pyplot.subplots(figsize=(40, 20))
        min_z_columns = [
            column_name
            for column_name in cross_sections.columns
            if "min_z" in column_name
        ]
        if len(min_z_columns) > 0:
            cross_sections[min_z_columns].plot(ax=ax)
        # Plot the widths
        f, ax = matplotlib.pyplot.subplots(figsize=(20, 10))
        width_columns = [
            column_name
            for column_name in cross_sections.columns
            if "widths" in column_name
        ]
        if len(width_columns) > 0:
            cross_sections[width_columns].plot(ax=ax)
        # Plot the slopes
        f, ax = matplotlib.pyplot.subplots(figsize=(20, 10))
        slope_columns = [
            column_name
            for column_name in cross_sections.columns
            if "slope" in column_name
        ]
        if len(slope_columns) > 0:
            cross_sections[slope_columns].plot(ax=ax)
        matplotlib.pyplot.ylim((0, None))

    def _create_flat_water_polygon(self, cross_sections: geopandas.GeoDataFrame):
        """Create a polygon of the flat water from spline's of each bank.

        Parameters
        ----------

        cross_sections
            The cross_sections with geometry defined as polylines with width
            estimates.
        """

        # Only use the valid widths
        channel_mask = cross_sections["valid"]

        # Get the 'flat water' first bank - +1 to move just inwards
        bank_offset = self.resolution * (
            cross_sections.loc[channel_mask, "first_flat_bank_i"]
            + 1
            - self.centre_index
        )
        start_xy = numpy.vstack(
            [
                (
                    cross_sections.loc[channel_mask, "mid_x"]
                    + cross_sections.loc[channel_mask, "nx"] * bank_offset
                ).array,
                (
                    cross_sections.loc[channel_mask, "mid_y"]
                    + cross_sections.loc[channel_mask, "ny"] * bank_offset
                ).array,
            ]
        ).T
        start_xy = start_xy[numpy.logical_not(numpy.isnan(start_xy).any(axis=1))]
        start_xy = geopandas.GeoDataFrame(
            geometry=[shapely.geometry.LineString(start_xy)], crs=cross_sections.crs
        )

        start_xy = Channel(start_xy, resolution=self.cross_section_spacing)
        start_xy_spline = start_xy.get_parametric_spline_fit_points()

        # Get the 'flat water' last bank - -1 to move just inwards
        bank_offset = self.resolution * (
            cross_sections.loc[channel_mask, "last_flat_bank_i"] - 1 - self.centre_index
        )
        stop_xy = numpy.vstack(
            [
                (
                    cross_sections.loc[channel_mask, "mid_x"]
                    + bank_offset * cross_sections.loc[channel_mask, "nx"]
                ).array,
                (
                    cross_sections.loc[channel_mask, "mid_y"]
                    + bank_offset * cross_sections.loc[channel_mask, "ny"]
                ).array,
            ]
        ).T
        stop_xy = stop_xy[numpy.logical_not(numpy.isnan(stop_xy).any(axis=1))]
        stop_xy = geopandas.GeoDataFrame(
            geometry=[shapely.geometry.LineString(stop_xy)], crs=cross_sections.crs
        )
        stop_xy = Channel(stop_xy, resolution=self.cross_section_spacing)
        stop_xy_spline = stop_xy.get_parametric_spline_fit_points()

        # messy code to offset out lines by half the cross section spacing
        normal_x, normal_y, length = self._segment_slope(
            start_xy_spline[0], start_xy_spline[1], 0
        )
        start_xy_spline = numpy.insert(
            start_xy_spline,
            0,
            start_xy_spline[:, 0]
            - self.cross_section_spacing / 2 * numpy.array([normal_x, normal_y]),
            axis=1,
        )

        normal_x, normal_y, length = self._segment_slope(
            start_xy_spline[0], start_xy_spline[1], -2
        )
        start_xy_spline = numpy.append(
            start_xy_spline,
            numpy.vstack(
                start_xy_spline[:, -1]
                + self.cross_section_spacing / 2 * numpy.array([normal_x, normal_y])
            ),
            axis=1,
        )

        normal_x, normal_y, length = self._segment_slope(
            stop_xy_spline[0], stop_xy_spline[1], 0
        )
        stop_xy_spline = numpy.insert(
            stop_xy_spline,
            0,
            stop_xy_spline[:, 0]
            - self.cross_section_spacing / 2 * numpy.array([normal_x, normal_y]),
            axis=1,
        )

        normal_x, normal_y, length = self._segment_slope(
            stop_xy_spline[0], stop_xy_spline[1], -2
        )
        stop_xy_spline = numpy.append(
            stop_xy_spline,
            numpy.vstack(
                stop_xy_spline[:, -1]
                + self.cross_section_spacing / 2 * numpy.array([normal_x, normal_y])
            ),
            axis=1,
        )

        flat_water_polygon = shapely.geometry.Polygon(
            numpy.concatenate((start_xy_spline, stop_xy_spline[:, ::-1]), axis=1).T
        )
        flat_water_polygon = geopandas.GeoDataFrame(
            geometry=[flat_water_polygon], crs=cross_sections.crs
        )

        # Ensure no holes and is a valid geometry
        flat_water_polygon = flat_water_polygon.make_valid().explode()
        if flat_water_polygon.interiors.explode().notnull().any():
            logging.info("Filling holes in the flat water polygon")
            polygons = []
            for index, linering in flat_water_polygon.exterior.items():
                polygons.append(shapely.geometry.Polygon(linering))
            flat_water_polygon = geopandas.GeoDataFrame(
                geometry=polygons, crs=flat_water_polygon.crs
            ).make_valid()
        # Only keep polygon areas greater than 1% of total area
        flat_water_polygon = flat_water_polygon[
            flat_water_polygon.area / flat_water_polygon.area.sum() > 0.01
        ]
        flat_water_polygon = geopandas.GeoDataFrame(
            geometry=flat_water_polygon
        ).dissolve()
        return flat_water_polygon

    def _centreline_from_width_spline(
        self, cross_sections: geopandas.GeoDataFrame, smoothing_multiplier
    ):
        """Fit a spline through the width centres with a healthy dose of
        smoothing.

        Parameters
        ----------

        cross_sections
            The cross_sections with geometry defined as polylines with width
            estimates.
        smoothing_multiplier
            The smoothing multiplier to apply to the spline fit.
        """

        # Only use the valid widths
        channel_mask = cross_sections["valid"]

        # Calculate the offset distance between the transect and width centres
        widths_centre_offset = self.resolution * (
            (
                cross_sections.loc[channel_mask, "first_bank_i"]
                + cross_sections.loc[channel_mask, "last_bank_i"]
            )
            / 2
            - self.centre_index
        )

        # Calculate the location of the centre point between the banks
        widths_centre_xy = numpy.vstack(
            [
                (
                    cross_sections.loc[channel_mask, "mid_x"]
                    + widths_centre_offset * cross_sections.loc[channel_mask, "nx"]
                ).array,
                (
                    cross_sections.loc[channel_mask, "mid_y"]
                    + widths_centre_offset * cross_sections.loc[channel_mask, "ny"]
                ).array,
            ]
        ).T
        widths_centre_xy = widths_centre_xy[
            numpy.logical_not(numpy.isnan(widths_centre_xy).any(axis=1))
        ]

        # Fit a spline to the centre points
        widths_centre_line = geopandas.GeoDataFrame(
            geometry=[shapely.geometry.LineString(widths_centre_xy)],
            crs=cross_sections.crs,
        )
        widths_centre_line = Channel(
            widths_centre_line, resolution=self.cross_section_spacing
        )

        aligned_spline = widths_centre_line.get_b_spline_fit(smoothing_multiplier)
        return aligned_spline

    def _unimodal_smoothing(self, y: numpy.ndarray):
        """Fit a monotonically increasing cubic spline to the data.

        Monotonically increasing cubic splines
        - https://stats.stackexchange.com/questions/467126/monotonic-splines-in-python
        - https://analyticalsciencejournals.onlinelibrary.wiley.com/doi/epdf/10.1002/cem.935

        Parameters
        ----------

        y
            A 1D array of data to fit a monotonically increasing polynomial fit to.
        """

        x = numpy.arange(len(y))

        # Prepare bases (Imat) and penalty
        dd = 3
        la = 100
        kp = 10000000
        E = numpy.eye(len(x))
        D3 = numpy.diff(E, n=dd, axis=0)
        D1 = numpy.diff(E, n=1, axis=0)

        # Monotone smoothing
        ws = numpy.zeros(len(x) - 1)
        # Iterative process to improve the monotonic fit
        max_iterations = 30
        for it in range(max_iterations):
            Ws = numpy.diag(ws * kp)

            # Polynomial fit, monotonically constrained
            mon_cof = numpy.linalg.solve(E + la * D3.T @ D3 + D1.T @ Ws @ D1, y)
            ws_new = (D1 @ mon_cof < 0.0) * 1

            # Break criteria for the monotonic fit - break if no change
            if numpy.sum(ws != ws_new) == 0:
                break
            ws = ws_new
        return mon_cof

    def _apply_bank_width(
        self,
        mid_x: float,
        mid_y: float,
        nx: float,
        ny: float,
        first_bank_i: int,
        last_bank_i: int,
    ):
        """Generate a line for each width for visualisation.

        Parameters
        ----------

        mid_x
            The x centre of the transect.
        mid_x
            The y centre of the transect.
        nx
            Transect normal x-component.
        ny
            Transect normal y-component.
        first_bank_i
            The index of the first bank along the transect.
        last_bank_i
            The index of the last bank along the transect.
        """
        return shapely.geometry.LineString(
            [
                [
                    mid_x + (first_bank_i - self.centre_index) * nx * self.resolution,
                    mid_y + (first_bank_i - self.centre_index) * ny * self.resolution,
                ],
                [
                    mid_x + (last_bank_i - self.centre_index) * nx * self.resolution,
                    mid_y + (last_bank_i - self.centre_index) * ny * self.resolution,
                ],
            ]
        )

    def _apply_midpoint(
        self,
        mid_x: float,
        mid_y: float,
        nx: float,
        ny: float,
        first_bank_i: int,
        last_bank_i: int,
    ):
        """Generate a line for each width for visualisation.

        Parameters
        ----------

        mid_x
            The x centre of the transect.
        mid_x
            The y centre of the transect.
        nx
            Transect normal x-component.
        ny
            Transect normal y-component.
        first_bank_i
            The index of the first bank along the transect.
        last_bank_i
            The index of the last bank along the transect.
        """
        mid_i = (first_bank_i + last_bank_i) / 2
        return shapely.geometry.Point(
            [
                mid_x + (mid_i - self.centre_index) * nx * self.resolution,
                mid_y + (mid_i - self.centre_index) * ny * self.resolution,
            ]
        )

    def _apply_river_polygon_midpoint(
        self,
        row: pandas.core.series.Series,
        river_polygon: geopandas.geodataframe.GeoDataFrame,
    ):
        """Generate a line for each width for visualisation.

        Parameters
        ----------

        mid_x
            The x centre of the transect.
        mid_x
            The y centre of the transect.
        nx
            Transect normal x-component.
        ny
            Transect normal y-component.
        first_bank_i
            The index of the first bank along the transect.
        last_bank_i
            The index of the last bank along the transect.
        """
        intersections = row.geometry.intersection(
            river_polygon.buffer(self.resolution / 10).iloc[0]
        )
        if isinstance(intersections, shapely.geometry.multilinestring.MultiLineString):
            intersections = list(
                row.geometry.intersection(
                    river_polygon.buffer(self.resolution / 10).iloc[0]
                ).geoms
            )
            min_distance_index = -1
            min_distance = row.geometry.length
            for index, intersection in enumerate(intersections):
                if intersection.distance(row.midpoint) < min_distance:
                    min_distance = intersection.distance(row.midpoint)
                    min_distance_index = index
            return intersections[min_distance_index].centroid
        else:
            if intersections.distance(row.midpoint) > self.cross_section_spacing:
                return shapely.empty(1, geom_type=shapely.GeometryType.POINT)[0]
            else:
                return intersections.centroid

    def align_channel(
        self,
        threshold: float,
        search_radius: float,
        min_channel_width: float,
        initial_channel: Channel,
        width_centre_smoothing_multiplier: float,
        cross_section_radius: float,
    ):
        """Estimate the channel centre from transect samples

        Parameters
        ----------

        threshold
            The height above the water level to detect as a bank.
        search_radius
            The distance to search side to side from the centre index.
        min_channel_width
            The minimum width of a 'valid' channel.
        initial_channel
            The initial channel centreline to align.
        width_centre_smoothing_multiplier
            The number of cross_sections to include in the downstream spline
            smoothing.
        cross_section_radius
            The radius (or 1/2 length) of the cross sections along which to
            sample.
        """

        assert (
            cross_section_radius >= search_radius
        ), "The transect radius must be >= the min_z_radius"
        self.transect_radius = cross_section_radius

        # Sample channel
        sampled_channel = initial_channel.get_parametric_spline_fit()

        # Create cross_sections
        cross_sections = node_centred_reach_cross_section(
            sampled_channel=sampled_channel, transect_radius=self.transect_radius
        )

        # Sample along cross_sections
        cross_section_elevations = self.sample_cross_sections(
            cross_sections=cross_sections, min_z_search_radius=search_radius
        )

        # Estimate water surface level and slope - Smooth slope upstream over 1km
        self._estimate_water_level_and_slope(cross_sections=cross_sections)

        # Bank estimates - outside in
        self.fixed_thresholded_widths_from_centre_within_radius(
            cross_sections=cross_sections,
            cross_section_elevations=cross_section_elevations,
            threshold=threshold,
            search_radius=search_radius,
            min_channel_width=min_channel_width,
            resolution=self.resolution,
        )

        # Separate out valid and invalid widths
        cross_sections["valid_widths"] = cross_sections["widths"]
        cross_sections.loc[
            numpy.logical_not(cross_sections["valid"]), "valid_widths"
        ] = numpy.nan

        # Create channel polygon with erosion and dilation to reduce sensitivity to poor
        # width measurements
        aligned_channel = self._centreline_from_width_spline(
            cross_sections=cross_sections,
            smoothing_multiplier=width_centre_smoothing_multiplier,
        )

        # Optoinal outputs
        if self.debug:
            # Add width linestring to the cross_sections
            cross_sections["width_line"] = cross_sections.apply(
                lambda x: self._apply_bank_width(
                    x["mid_x"],
                    x["mid_y"],
                    x["nx"],
                    x["ny"],
                    x["first_bank_i"],
                    x["last_bank_i"],
                ),
                axis=1,
            )
            # Plot results
            self._plot_results(
                cross_sections=cross_sections,
                threshold=threshold,
                plot_cross_sections=False,
                aligned_channel=aligned_channel,
                initial_spline=sampled_channel,
            )
        return aligned_channel, cross_sections

    def estimate_width_and_slope(
        self,
        aligned_channel: geopandas.GeoDataFrame,
        threshold: float,
        max_threshold: float,
        cross_section_radius: float,
        search_radius: float,
        min_channel_width: float,
    ):
        """Estimate the channel centre from transect samples

        Parameters
        ----------

        aligned_channel
            The channel centreline, positioned in the channel bed.
        threshold
            The height height above the water level to detect as a bank.
        max_threshold
            The maximum height above water level to detect as a bank (i.e. not
            a cliff)
        cross_section_radius
            The radius (or 1/2 length) of the cross sections along which to
            sample.
        search_radius
            The distance to search side to side from the centre index.
        min_channel_width
            The minimum width of a 'valid' channel.

        """

        assert (
            cross_section_radius >= search_radius
        ), "The transect radius must be >= the min_z_radius"
        assert (
            max_threshold > threshold
        ), "The max threshold must be greater than the threshold"
        self.transect_radius = cross_section_radius

        # Create cross_sections
        cross_sections = node_centred_reach_cross_section(
            sampled_channel=aligned_channel, transect_radius=self.transect_radius
        )

        # Sample along cross_sections
        cross_section_elevations = self.sample_cross_sections(
            cross_sections=cross_sections, min_z_search_radius=search_radius
        )

        # Estimate water surface level and slope
        self._estimate_water_level_and_slope(cross_sections=cross_sections)

        # Estimate widths
        self.variable_thresholded_widths_from_centre_within_radius(
            cross_sections=cross_sections,
            cross_section_elevations=cross_section_elevations,
            threshold=threshold,
            resolution=self.resolution,
            search_radius=min_channel_width,
            maximum_threshold=max_threshold,
            min_channel_width=min_channel_width,
        )
        # generate a flat water polygon
        river_polygon = self._create_flat_water_polygon(
            cross_sections=cross_sections,
        )

        # Width and threshod smoothing - rolling mean
        self._smooth_widths_and_thresholds(cross_sections=cross_sections)

        cross_sections["midpoint"] = cross_sections.apply(
            lambda row: self._apply_midpoint(
                row["mid_x"],
                row["mid_y"],
                row["nx"],
                row["ny"],
                row["first_bank_i"],
                row["last_bank_i"],
            ),
            axis=1,
        )

        # Midpoints of the river polygon - buffer slightly to ensure intersection at the
        # start and end
        cross_sections["river_polygon_midpoint"] = cross_sections.apply(
            lambda row: self._apply_river_polygon_midpoint(row, river_polygon),
            axis=1,
        )
        # Optional outputs
        if self.debug:
            # A line defining the extents of the bankfull width at that cross section
            cross_sections["width_line"] = cross_sections.apply(
                lambda row: self._apply_bank_width(
                    row["mid_x"],
                    row["mid_y"],
                    row["nx"],
                    row["ny"],
                    row["first_bank_i"],
                    row["last_bank_i"],
                ),
                axis=1,
            )

            # The 'flat water' midpoint
            cross_sections["flat_midpoint"] = cross_sections.apply(
                lambda row: self._apply_midpoint(
                    row["mid_x"],
                    row["mid_y"],
                    row["nx"],
                    row["ny"],
                    row["first_flat_bank_i"],
                    row["last_flat_bank_i"],
                ),
                axis=1,
            )
            # Plot results
            self._plot_results(
                cross_sections=cross_sections,
                threshold=threshold,
                aligned_channel=aligned_channel,
                plot_cross_sections=False,
            )
        # Return results
        return cross_sections, river_polygon
