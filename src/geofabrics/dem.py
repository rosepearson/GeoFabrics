# -*- coding: utf-8 -*-
"""
This module contains classes associated with loading, generating, and combining
DEMs.

Function-level logging uses a shared logger configured once per process at
module import, rather than during per-cell calculations.
"""

# IMPORTANT: Import pdal FIRST on Windows to avoid DLL loading conflicts
# with GDAL-dependent libraries (rasterio, geopandas, etc.).
# This is a known issue: https://github.com/PDAL/PDAL/issues/4408
import pdal  # noqa: F401

import rioxarray
import rioxarray.merge
import rasterio
import xarray
import numpy
import math
import typing
import pathlib
import geopandas
import pandas
import shapely
import dask
import dask.array
from dask.sizeof import sizeof
import json
import abc
import gc
import logging
import scipy.interpolate
import scipy.spatial
from dataclasses import dataclass
from . import geometry

RBF_CACHE_SIZE = 1000
NEIGHBOUR_QUERY_BATCH_SIZE = 10_000

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


def chunk_mask(mask, chunk_size):
    """Split a two-dimensional mask into Dask array chunks.

    Parameters
    ----------
    mask
        Two-dimensional NumPy array to chunk.
    chunk_size
        Maximum chunk width and height, in array cells. Must be positive.

    Returns
    -------
    dask.array.Array
        Chunked snapshot with the same shape and values as ``mask``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return dask.array.from_array(mask.copy(), chunks=(chunk_size, chunk_size))


def clip_mask(arr, geometry, chunk_size, invert=False):
    """Create a boolean mask for a geometry on an xarray raster grid.

    Parameters
    ----------
    arr
        Raster DataArray whose coordinates define the output grid.
    geometry
        Geometry or collection of geometries to rasterize. Its CRS must match
        the raster CRS; this function does not reproject it.
    chunk_size
        Optional maximum chunk width and height, in raster cells.
    invert
        If true, select cells outside the geometry instead of inside it.

    Returns
    -------
    xarray.DataArray
        Boolean mask with the same grid as ``arr``. The mask reflects the
        geometry, not missing values in ``arr``.

    Notes
    -----
    The constant raster passed to clipping is a broadcast view, avoiding a
    full floating-point fill array. Clipping and NoData handling are unchanged.
    """
    constant = xarray.DataArray(
        numpy.broadcast_to(numpy.float16(1), arr.shape),
        dims=arr.dims,
        coords=arr.coords,
        attrs=arr.attrs,
        name=arr.name,
    )
    mask = constant.rio.clip(geometry, drop=False, invert=invert).notnull()
    if chunk_size is not None:
        mask.data = chunk_mask(mask.data, chunk_size)
    return mask


def _masked_grid_coordinates(x, y, mask):
    """Return coordinates of selected raster cells in row-major order."""
    rows, columns = numpy.nonzero(mask)
    return numpy.asarray(x)[columns], numpy.asarray(y)[rows]


def _grid_query_coordinates(dim_x, dim_y, output_mask):
    """Build row-major query coordinates, optionally only for selected cells."""
    if output_mask is None:
        grid_x, grid_y = numpy.meshgrid(dim_x, dim_y)
        return numpy.concatenate(
            [[grid_x.flatten()], [grid_y.flatten()]], axis=0
        ).transpose()
    if output_mask.shape != (len(dim_y), len(dim_x)):
        raise ValueError("output_mask must match the raster grid shape")
    if output_mask.dtype != numpy.dtype(bool):
        raise ValueError("output_mask must be boolean")
    x, y = _masked_grid_coordinates(dim_x, dim_y, output_mask)
    return numpy.column_stack((x, y))


def _scatter_grid_results(values, dim_x, dim_y, output_mask):
    """Restore selected results to their raster positions."""
    shape = (len(dim_y), len(dim_x))
    if output_mask is None:
        return values.reshape(shape)
    result = numpy.full(shape, numpy.nan, dtype=values.dtype)
    result[output_mask] = values
    return result


class CoarseDem:
    """A class to manage coarse or background DEMs in the catchment context

    Specifically, clip within the catchment land and foreshore. There is the option to
    clip outside any LiDAR using the
    optional 'exclusion_extent' input.

    If set_foreshore is True all positive DEM values in the foreshore are set to zero.
    """

    def __init__(
        self,
        dem_file,
        extents: dict,
        set_foreshore: bool = True,
    ):
        """Load in the coarse DEM, clip and extract points"""

        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.set_foreshore = set_foreshore
        # Drop the band coordinate added by rasterio.open()
        self._dem = rioxarray.rioxarray.open_rasterio(dem_file, masked=True).squeeze(
            "band", drop=True
        )

        self._extents = extents
        self._points = []

        self._set_up()

    def __del__(self):
        """Ensure the memory associated with netCDF files is properly freed."""

        # The overall DEM
        if self._dem is not None:
            self._dem.close()
            del self._dem

    @property
    def dem(self) -> xarray.Dataset:
        """Return the DEM over the catchment region"""
        return self._dem

    @property
    def resolution(self) -> float:
        """Return the largest dimension of the coarse DEM resolution"""

        resolution = self._dem.rio.resolution()
        resolution = max(abs(resolution[0]), abs(resolution[1]))
        return resolution

    @property
    def points(self) -> numpy.ndarray:
        """The coarse DEM points after any extent or foreshore value
        filtering."""

        return self._points

    @property
    def extents(self) -> geopandas.GeoDataFrame:
        """The extents for the coarse DEM"""

        return self._extents

    @property
    def empty(self) -> bool:
        """True if the DEM is empty"""

        return len(self._points) == 0 or self._dem is None

    def calculate_dem_bounds(self, dem):
        """Return the bounds for a DEM."""
        dem_bounds = geopandas.GeoDataFrame(
            geometry=[shapely.geometry.box(*dem.rio.bounds())],
            crs=dem.rio.crs,
        )
        return dem_bounds

    def _set_up(self):
        """Set DEM CRS and trim the DEM to size"""

        self._dem.rio.write_crs(self._extents["total"].crs, inplace=True)

        # Calculate DEM bounds and check for overlap before clip
        dem_bounds = self.calculate_dem_bounds(self._dem)
        self._extents["total"] = dem_bounds.overlay(
            self._extents["total"], how="intersection"
        )

        if self._extents["total"].area.sum() > self.resolution * self.resolution:
            # Try clip - catch if no DEM in clipping bounds
            try:
                self._dem = self._dem.rio.clip(
                    self._extents["total"]
                    .buffer(self.resolution * numpy.sqrt(2))
                    .geometry.values,
                    drop=True,
                    from_disk=True,
                )
                self._dem.load()

                # Update foreshore extents - buffer by resolution and clip to extents
                foreshore = self._extents["foreshore"].overlay(
                    self._extents["total"],
                    how="intersection",
                    keep_geom_type=True,
                )
                foreshore = geopandas.GeoDataFrame(
                    geometry=foreshore.buffer(self.resolution * numpy.sqrt(2))
                )
                if foreshore.is_empty.all():
                    self._extents["foreshore"] = foreshore
                else:
                    self._extents["foreshore"] = foreshore.overlay(
                        self._extents["land"],
                        how="difference",
                        keep_geom_type=True,
                    )
                # Update the land extents - buffer by resolution and clip to extents
                land = self._extents["land"].overlay(
                    self._extents["total"],
                    how="intersection",
                    keep_geom_type=True,
                )
                land = geopandas.GeoDataFrame(
                    geometry=land.buffer(self.resolution * numpy.sqrt(2))
                )
                if land.is_empty.all():
                    self._extents["land"] = land
                else:
                    self._extents["land"] = land.overlay(
                        self._extents["land"],
                        how="intersection",
                        keep_geom_type=True,
                    )
                # Calculate the points within the DEM
                self._points = self._extract_points(self._dem)

            except (
                rioxarray.exceptions.NoDataInBounds,
                ValueError,
                rioxarray.exceptions.OneDimensionalRaster,
            ) as caught_exception:
                self.logger.warning(
                    f"{caught_exception} in CoarseDEM. Will set to empty."
                )
                self._dem = None
                self._points = []
        else:
            self._dem = None
            self._points = []

    def _extract_points(self, dem):
        """Create a points list from the DEM. Treat the onland and foreshore
        poins separately"""

        # Take the values on land only - separately consider the buffered foreshore area
        if self._extents["land"].area.sum() > self.resolution * self.resolution:
            # Clip DEM to buffered land
            land_dem = dem.rio.clip(self._extents["land"].geometry.values, drop=True)
            # get coarse DEM points on land
            mask = land_dem.notnull().values
            land_x, land_y = _masked_grid_coordinates(land_dem.x, land_dem.y, mask)
            land_z = land_dem.values[mask]
        else:  # If there is no DEM outside LiDAR/exclusion_extent and on land
            land_x = []
            land_y = []
            land_z = []
        # Take the values on foreshore only - separately consider the buffered land area
        if self._extents["foreshore"].area.sum() > self.resolution * self.resolution:
            # Clip DEM to buffered foreshore
            foreshore_dem = dem.rio.clip(
                self._extents["foreshore"].geometry.values, drop=True
            )

            # get coarse DEM points on the foreshore - with any positive set to zero
            if self.set_foreshore:
                foreshore_dem = foreshore_dem.where(foreshore_dem <= 0, 0)
            mask = foreshore_dem.notnull().values
            foreshore_x, foreshore_y = _masked_grid_coordinates(
                foreshore_dem.x, foreshore_dem.y, mask
            )
            foreshore_z = foreshore_dem.values[mask]
        else:  # If there is no DEM outside LiDAR/exclusion_extent and on foreshore
            foreshore_x = []
            foreshore_y = []
            foreshore_z = []
        if len(land_x) + len(foreshore_x) == 0:
            # If no points - give a warning and then return an empty array
            self.logger.warning("The coarse DEM has no values on the land or foreshore")
            return []

        # combine in an single array
        points = numpy.empty(
            [len(land_x) + len(foreshore_x)],
            dtype=[
                ("X", geometry.RASTER_TYPE),
                ("Y", geometry.RASTER_TYPE),
                ("Z", geometry.RASTER_TYPE),
            ],
        )
        points["X"][: len(land_x)] = land_x
        points["Y"][: len(land_x)] = land_y
        points["Z"][: len(land_x)] = land_z

        points["X"][len(land_x) :] = foreshore_x
        points["Y"][len(land_x) :] = foreshore_y
        points["Z"][len(land_x) :] = foreshore_z

        return points


class DemBase(abc.ABC):
    """An abstract class for managing GeoFabrics data layers in a
    catchment context. The geofabruc has a z, and data_source layer and may
    sometimes also have a zo (roughness length) and lidar_source layer.

    It is represented by an XArray dataset and is expected to be saved as a
    netCDF file.

    Standard data catcegories are specified in the SOURCE_CLASSIFICATION
    variable.

    Parameters
    ----------

    catchment_geometry
        Defines the spatial extents of the catchment, land, foreshore, and offshore
        regions
    extents
        Defines the extents of any dense (LiDAR or refernence DEM) values already added.
    """

    SOURCE_CLASSIFICATION = {
        "LiDAR": 1,
        "ocean bathymetry": 2,
        "rivers and fans": 3,
        "waterways": 4,
        "coarse DEM": 5,
        "patch": 6,
        "stopbanks": 7,
        "masked feature": 8,
        "lakes": 9,
        "LiDAR DEM": 10,
        "interpolated": 0,
        "no data": -1,
    }

    def __init__(self, catchment_geometry: geometry.CatchmentGeometry, chunk_size: int):
        """Setup base DEM to add future tiles too"""

        self.catchment_geometry = catchment_geometry
        self.chunk_size = chunk_size

    @property
    def dem(self) -> xarray.Dataset:
        """Return the DEM over the catchment region"""
        raise NotImplementedError("dem must be instantiated in the child class")

    def _check_resolution(self, dem: xarray.Dataset):
        """Check the DEM resolution matches the specified resolution."""
        dem_resolution = dem.rio.resolution()
        dem_resolution = max(abs(dem_resolution[0]), abs(dem_resolution[1]))

        return self.catchment_geometry.resolution == dem_resolution

    def _load_dem(self, filename: pathlib.Path) -> xarray.Dataset:
        """Load in and replace the DEM with a previously cached version."""
        dem = rioxarray.rioxarray.open_rasterio(
            filename,
            masked=True,
            parse_coordinates=True,
            chunks={"x": self.chunk_size, "y": self.chunk_size},
        ).squeeze(
            "band", drop=True
        )  # remove band coordinate added by rasterio.open()
        self._write_netcdf_conventions_in_place(dem, self.catchment_geometry.crs)

        if "data_source" in dem.keys():
            dem["data_source"] = dem.data_source.astype(geometry.RASTER_TYPE)
        if "lidar_source" in dem.keys():
            dem["lidar_source"] = dem.lidar_source.astype(geometry.RASTER_TYPE)
        if "z" in dem.keys():
            dem["z"] = dem.z.astype(geometry.RASTER_TYPE)
        if "zo" in dem.keys():
            dem["zo"] = dem.zo.astype(geometry.RASTER_TYPE)

        if not self._check_resolution(dem):
            raise ValueError(
                "The specified resolution does not match the " f"{filename} resolution."
            )
        return dem

    def save_dem(
        self, filename: pathlib.Path, dem: xarray.Dataset, compression: dict = None
    ):
        """Save the DEM to a netCDF file.

        :param filename: .nc or .tif file to save the DEM.
        :param dem: the DEM to save.
        :param compression: the compression instructions if compressing.
        """

        assert not any(
            array.rio.crs is None for array in dem.data_vars.values()
        ), "all DataArray variables of a xarray.Dataset must have a CRS"

        try:
            for key in dem.data_vars:
                dem[key] = dem[key].astype(geometry.RASTER_TYPE)
            self._write_netcdf_conventions_in_place(dem, self.catchment_geometry.crs)
            if filename.suffix.lower() == ".nc":
                if compression is not None:
                    encoding_keys = (
                        "_FillValue",
                        "dtype",
                        "scale_factor",
                        "add_offset",
                        "grid_mapping",
                    )
                    encoding = {}
                    for key in dem.data_vars:
                        encoding[key] = {
                            encoding_key: value
                            for encoding_key, value in dem[key].encoding.items()
                            if encoding_key in encoding_keys
                        }
                        if "dtype" not in encoding[key]:
                            encoding[key]["dtype"] = dem[key].dtype
                        encoding[key] = {**encoding[key], **compression}
                    dem.to_netcdf(
                        filename, format="NETCDF4", engine="netcdf4", encoding=encoding
                    )
                else:
                    dem.to_netcdf(filename, format="NETCDF4", engine="netcdf4")
            elif filename.suffix.lower() == ".tif":
                for key, array in dem.data_vars.items():
                    filename_layer = (
                        filename.parent / f"{filename.stem}_{key}{filename.suffix}"
                    )
                    array.encoding = {
                        "dtype": array.dtype,
                        "grid_mapping": array.encoding["grid_mapping"],
                        "rasterio_dtype": array.dtype,
                    }
                    if compression:
                        array.rio.to_raster(filename_layer, compress="deflate")
                    else:
                        array.rio.to_raster(filename_layer)
            dem.close()

        except (Exception, KeyboardInterrupt) as caught_exception:
            pathlib.Path(filename).unlink()
            self.logger.info(
                f"Caught error {caught_exception} and deleting"
                "partially created netCDF output "
                f"{filename} before re-raising error."
            )
            raise caught_exception

    def save_and_load_dem(
        self,
        filename: pathlib.Path,
    ):
        """Update the saved file cache for the DEM (self._dem) as a netCDF file."""

        self.logger.info(
            "In LidarBase.save_and_load_dem saving _dem as NetCDF file to "
            f"{filename}"
        )
        self.save_dem(filename=filename, dem=self._dem)
        del self._dem
        gc.collect()
        self._dem = self._load_dem(filename=filename)

    @staticmethod
    def _ensure_positive_indexing(
        dem: xarray.core.dataarray.DataArray,
    ) -> xarray.core.dataarray.DataArray:
        """A routine to check an xarray has positive dimension indexing and to reindex
        if needed. This is required for some programs (e.g. TauDEM) that require positive
        indexing. Currently not used. Will either remove or make optional in the future.
        """

        x = dem.x
        y = dem.y
        if dem.x[0] > dem.x[-1]:
            dem = dem.sel(x=slice(None, None, -1))
        if dem.y[0] > dem.y[-1]:
            dem = dem.sel(y=slice(None, None, -1))
        dem.rio.write_transform(inplace=True)
        return dem

    @staticmethod
    def _write_netcdf_conventions_in_place(
        dem: xarray.core.dataarray.DataArray, crs_dict: dict
    ):
        """Write the CRS and transform associated with a netCDF file such that it is CF
        complient and meets the GDAL
        expectations for transform information.

        Parameters
        ----------

        dem
            The dataset to have its spatial data written in place.
        crs_dict
            A dict with horizontal and vertical CRS information.
        """

        dem.rio.write_crs(crs_dict["horizontal"], inplace=True)
        dem.rio.write_transform(inplace=True)
        for layer in ["z", "data_source", "lidar_source", "zo"]:
            if layer in dem:
                dem[layer] = dem[layer].rio.write_crs(crs_dict["horizontal"])
                dem[layer] = dem[layer].rio.write_nodata(numpy.nan, encoded=True)

    def _extents_from_mask(self, mask: numpy.ndarray, transform: dict):
        """Define the spatial extents of the pixels in the DEM as defined by the mask
        (i.e. what are the spatial extents of pixels in the DEM that are marked True in
         the mask).

        transform -> data_array.rio.transform()

        Remove all holes as these can cause self intersection warnings.
        """

        dense_extents = [
            shapely.geometry.shape(polygon[0])
            for polygon in rasterio.features.shapes(numpy.uint8(mask))
            if polygon[1] == 1.0
        ]
        dense_extents = shapely.ops.unary_union(dense_extents)

        # Remove internal holes for select types as these may cause self-intersections
        if type(dense_extents) is shapely.geometry.Polygon:
            dense_extents = shapely.geometry.Polygon(dense_extents.exterior)
        elif type(dense_extents) is shapely.geometry.MultiPolygon:
            dense_extents = shapely.geometry.MultiPolygon(
                [
                    shapely.geometry.Polygon(polygon.exterior)
                    for polygon in dense_extents.geoms
                ]
            )
        # Convert into a Geopandas dataframe
        dense_extents = geopandas.GeoDataFrame(
            {"geometry": [dense_extents]},
            crs=self.catchment_geometry.crs["horizontal"],
        )

        # Move from image to the dem space & buffer(0) to reduce self-intersections
        dense_extents = dense_extents.affine_transform(
            [
                transform.a,
                transform.b,
                transform.d,
                transform.e,
                transform.xoff,
                transform.yoff,
            ]
        ).buffer(0)

        # And make our GeoSeries into a GeoDataFrame
        dense_extents = geopandas.GeoDataFrame(geometry=dense_extents)

        return dense_extents

    def _chunks_from_dem(self, chunk_size, dem: xarray.Dataset) -> tuple[list, list]:
        """Define the chunks to break the catchment into when reading in and
        downsampling LiDAR.

        Parameters
        ----------

        chunk_size
            The size in pixels of each chunk.
        """

        dim_x_all = dem.x.data
        dim_y_all = dem.y.data

        # Determine the number of chunks
        n_chunks_x = int(numpy.ceil(len(dim_x_all) / chunk_size))
        n_chunks_y = int(numpy.ceil(len(dim_y_all) / chunk_size))

        # Determine x coordinates rounded up to the nearest chunk
        dim_x = []
        for i in range(n_chunks_x):
            if i + 1 < n_chunks_x:
                # Add full sized chunk
                dim_x.append(dim_x_all[i * chunk_size : (i + 1) * chunk_size])
            else:
                # Add rest of array
                dim_x.append(dim_x_all[i * chunk_size :])

        # Determine y coordinates rounded up to the nearest chunk
        dim_y = []
        for i in range(n_chunks_y):
            if i + 1 < n_chunks_y:
                # Add full sized chunk
                dim_y.append(dim_y_all[i * chunk_size : (i + 1) * chunk_size])
            else:
                # Add rest of array
                dim_y.append(dim_y_all[i * chunk_size :])

        return dim_x, dim_y

    def _define_chunk_region(
        self,
        region_to_rasterise: geopandas.GeoDataFrame,
        dim_x: numpy.ndarray,
        dim_y: numpy.ndarray,
        radius: float,
    ):
        """Define a chunk crop with a conservative rectangular radius halo.

        Rounded buffer corners can exclude neighbours inside the search radius.
        The final circular distance check remains in the interpolation query.
        """
        radius = float(radius)
        chunk_geometry = geopandas.GeoDataFrame(
            {
                "geometry": [
                    shapely.geometry.box(
                        float(dim_x.min()) - radius,
                        float(dim_y.min()) - radius,
                        float(dim_x.max()) + radius,
                        float(dim_y.max()) + radius,
                    )
                ]
            },
            crs=self.catchment_geometry.crs["horizontal"],
        )

        # Define region to rasterise inside the chunk area
        if region_to_rasterise.area.sum() > 0:
            chunk_region_to_tile = geopandas.GeoDataFrame(
                geometry=region_to_rasterise.buffer(radius).clip(
                    chunk_geometry, keep_geom_type=True
                )
            )
        else:
            chunk_region_to_tile = region_to_rasterise
        return chunk_region_to_tile


class HydrologicallyConditionedDem(DemBase):
    """A class to manage loading in an already created and saved dense DEM that has yet
    to have an offshore DEM associated with it.

    Parameters
    ----------

    Logic controlling behaviour
        interpolation_method
            If not None, interpolate using that method. Valid options are 'linear',
            'nearest', and 'cubic'
    """

    def __init__(
        self,
        catchment_geometry: geometry.CatchmentGeometry,
        raw_dem_path: str | pathlib.Path,
        interpolation_method: str,
        chunk_size,
    ):
        """Load in the extents and dense DEM. Ensure the dense DEM is clipped within the
        extents"""
        super(HydrologicallyConditionedDem, self).__init__(
            catchment_geometry=catchment_geometry,
            chunk_size=chunk_size,
        )
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        # Read in the dense DEM raster - and free up file by performing a deep copy.
        raw_dem = rioxarray.rioxarray.open_rasterio(
            pathlib.Path(raw_dem_path), masked=True, parse_coordinates=True, chunks=True
        ).squeeze(
            "band", drop=True
        )  # remove band coordinate added by rasterio.open()
        self._write_netcdf_conventions_in_place(raw_dem, catchment_geometry.crs)

        # Clip to catchment and set the data_source layer to NaN where there is no data
        raw_dem = raw_dem.rio.clip_box(
            *tuple(catchment_geometry.catchment.total_bounds)
        )
        raw_dem = raw_dem.where(
            clip_mask(raw_dem.z, catchment_geometry.catchment.geometry, self.chunk_size)
        )
        raw_dem["data_source"] = raw_dem.data_source.where(
            raw_dem.data_source != self.SOURCE_CLASSIFICATION["no data"],
            numpy.nan,
        )
        # Rerun as otherwise the no data as NaN seems to be lost for the data_source layer
        self._write_netcdf_conventions_in_place(raw_dem, catchment_geometry.crs)

        if not self._check_resolution(raw_dem):
            raise ValueError(
                "The specified resolution does not match the "
                f"{raw_dem_path} resolution."
            )

        # Set attributes
        self._raw_dem = raw_dem
        self.interpolation_method = interpolation_method

        # The not yet created hydrologically conditioned DEM.
        self._dem = self._raw_dem

    def __del__(self):
        """Ensure the memory associated with netCDF files is properly freed."""

        # The dense DEM - may be opened from memory
        if self._raw_dem is not None:
            self._raw_dem.close()
            del self._raw_dem
        # The overall DEM
        if self._dem is not None:
            self._dem.close()
            del self._dem

    def offshore_area_with_no_data(self) -> float:
        """Calculate the area of the offshore region with no dense data."""

        if self.catchment_geometry.offshore.area.sum() == 0:
            return 0

        area = self.calculate_offshore_no_data().area.sum()
        return area

    def calculate_offshore_no_data(self) -> geopandas.GeoDataFrame:
        """Calculate the offshore region with no dense data."""

        # Check if any offshore region
        if self.catchment_geometry.offshore.area.sum() == 0:
            return geopandas.GeoDataFrame(
                geometry=[],
                crs=self.catchment_geometry.crs["horizontal"],
            )

        # Clip to offshore and True where no data
        mask = self._dem.z.rio.clip(
            self.catchment_geometry.offshore.geometry,
            drop=True,
        ).isnull()  # need this order as clip doesn't like bool

        offshore_no_data = self._extents_from_mask(
            mask=mask.values,
            transform=mask.rio.transform(),
        )
        offshore_no_data = offshore_no_data.clip(
            self.catchment_geometry.offshore.geometry
        )  # Clip to remove on land true areas

        return offshore_no_data

    @property
    def dem(self):
        """Return the combined DEM from tiles and any interpolated offshore values"""
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)
        # Ensure valid name and increasing dimension indexing for the dem
        if (
            self.interpolation_method is not None
        ):  # methods are 'nearest', 'linear' and 'cubic'
            interpolation_mask = self._dem.z.isnull()
            self._dem["z"] = self._dem.z.rio.interpolate_na(
                method=self.interpolation_method
            )
            # If any NaN remain apply nearest neighbour interpolation
            if self._dem.z.isnull().any():
                self._dem["z"] = self._dem.z.rio.interpolate_na(method="nearest")
            # Only set areas with successful interpolation as interpolated
            interpolation_mask &= (
                self._dem.z.notnull()
            )  # Mask of values set in line above
            self._dem["data_source"] = self._dem.data_source.where(
                ~(interpolation_mask),
                self.SOURCE_CLASSIFICATION["interpolated"],
            )
            self._dem["lidar_source"] = self._dem.lidar_source.where(
                ~(interpolation_mask),
                self.SOURCE_CLASSIFICATION["no data"],
            )
        # Ensure all area's with NaN values are marked as no-data
        no_data_mask = self._dem.z.notnull()
        self._dem["data_source"] = self._dem.data_source.where(
            no_data_mask,
            self.SOURCE_CLASSIFICATION["no data"],
        )
        self._dem["lidar_source"] = self._dem.lidar_source.where(
            no_data_mask,
            self.SOURCE_CLASSIFICATION["no data"],
        )
        self._dem = self._dem.rio.clip(
            self.catchment_geometry.catchment.geometry, drop=True
        )
        # Some programs require positively increasing indices
        # Last as otherwise errors when merging (clipping resets defaults)
        return self._dem

    def _foreshore_offshore_edge_mask(self) -> xarray.DataArray:
        """Find valid offshore-edge cells, reusing in-memory boolean buffers."""
        mask = clip_mask(
            self._raw_dem.z,
            self.catchment_geometry.foreshore_and_offshore.geometry,
            chunk_size=None,
        ).load()
        values = mask.values
        numpy.logical_and(values, self._raw_dem.z.notnull().values, out=values)
        eroded = scipy.ndimage.binary_erosion(
            values, structure=numpy.ones((3, 3), dtype=bool)
        )
        numpy.logical_not(eroded, out=eroded)
        numpy.logical_and(values, eroded, out=values)
        return mask

    def _resample_foreshore_offshore_edge(self, resolution) -> numpy.ndarray:
        """Return offshore-edge samples, downsampling only when requested."""

        assert resolution >= self.catchment_geometry.resolution, (
            "_resample_foreshore_offshore_edge only supports downsampling"
            f" and not  up-samping. The requested sampling resolution of {resolution} "
            "must be equal to or larger than the catchment resolution of "
            f" {self.catchment_geometry.resolution}"
        )
        if resolution == self.catchment_geometry.resolution:
            return self._sample_foreshore_offshore_edge()

        mask = self._foreshore_offshore_edge_mask()
        if not mask.any():
            # No offshore edge. Return an empty array.
            edge_points = numpy.empty(
                [0],
                dtype=[
                    ("X", geometry.RASTER_TYPE),
                    ("Y", geometry.RASTER_TYPE),
                    ("Z", geometry.RASTER_TYPE),
                ],
            )
            return edge_points

        # Otherwise clip to mask and extract non-nan values
        edge_dem = self._raw_dem.z.where(mask)

        # Align to the resolution, not the bounding box.
        x = numpy.arange(
            numpy.ceil(edge_dem.x.min() / resolution) * resolution,
            numpy.ceil(edge_dem.x.max() / resolution) * resolution,
            resolution,
        )
        y = numpy.arange(
            numpy.ceil(edge_dem.y.max() / resolution) * resolution,
            numpy.ceil(edge_dem.y.min() / resolution) * resolution,
            -resolution,
        )
        edge_dem = edge_dem.interp(x=x, y=y, method="nearest")
        edge_geometry = self._extents_from_mask(
            mask=mask.values,
            transform=mask.rio.transform(),
        )
        edge_dem = edge_dem.rio.clip(edge_geometry.geometry)  # Reclip to inbounds
        mask = edge_dem.notnull().values
        edge_x, edge_y = _masked_grid_coordinates(edge_dem.x, edge_dem.y, mask)

        edge_points = numpy.empty(
            [mask.sum().sum()],
            dtype=[
                ("X", geometry.RASTER_TYPE),
                ("Y", geometry.RASTER_TYPE),
                ("Z", geometry.RASTER_TYPE),
            ],
        )

        edge_points["X"] = edge_x
        edge_points["Y"] = edge_y
        edge_points["Z"] = edge_dem.values[mask]

        return edge_points

    def _sample_foreshore_offshore_edge(self) -> numpy.ndarray:
        """Return the pixel values of the offshore edge to be used for offshore
        interpolation without constructing a masked elevation raster."""
        mask = self._foreshore_offshore_edge_mask().values
        if not mask.any():
            # No offshore edge. Return an empty array.
            edge_points = numpy.empty(
                [0],
                dtype=[
                    ("X", geometry.RASTER_TYPE),
                    ("Y", geometry.RASTER_TYPE),
                    ("Z", geometry.RASTER_TYPE),
                ],
            )
            return edge_points
        edge_x, edge_y = _masked_grid_coordinates(
            self._raw_dem.x, self._raw_dem.y, mask
        )

        edge_points = numpy.empty(
            [mask.sum().sum()],
            dtype=[
                ("X", geometry.RASTER_TYPE),
                ("Y", geometry.RASTER_TYPE),
                ("Z", geometry.RASTER_TYPE),
            ],
        )

        edge_points["X"] = edge_x
        edge_points["Y"] = edge_y
        edge_points["Z"] = self._raw_dem.z.data[mask]

        return edge_points

    def interpolate_ocean_chunked(
        self,
        ocean_points,
        cache_path: pathlib.Path,
        k_nearest_neighbours: int,
        use_edge: bool,
        buffer: int,
        method: str,
    ) -> None:
        """Interpolate offshore elevations into the current DEM in chunks.

        Point data are rasterized over areas without dense DEM data. When
        ``use_edge`` is true, samples from the foreshore/offshore boundary are
        included to constrain the interpolation. The DEM is updated in place.
        The point data should have the same vertical datum and units as the DEM.
        Typically if the point data is in MSL (mean sea level), it will be close
        enough.

        Temporary LAZ decoding and KD-tree construction are shared by all
        active chunks in the stage's Dask graph. Worker processes may hold
        separate copies; the temporary LAZ rounding is retained.

        Parameters
        ----------
        ocean_points
            Ocean bathymetry point collection to interpolate.
        cache_path
            Directory for temporary point-cloud files.
        k_nearest_neighbours
            Number of nearest samples used by the selected interpolation
            method. Offshore interpolation is skipped when there are too few
            ocean or edge points.
        use_edge
            Whether to include samples from the foreshore/offshore boundary.
        buffer
            Width of the exclusion buffer around land and foreshore, in units
            of catchment grid cells.
        method
            Method passed to :func:`point_elevation`, such as ``mean``,
            ``median``, ``idw``, ``linear``, ``cubic``, ``nearest``, or ``rbf``.

        Returns
        -------
        None
            Updates the DEM in place.
        """

        crs = self.catchment_geometry.crs
        raster_options = {
            "raster_type": geometry.RASTER_TYPE,
            "elevation_range": None,
            "k_nearest_neighbours": k_nearest_neighbours,
            "method": method,
            "crs": crs,
            "use_edge": use_edge,
            "strict": True,
        }
        if method == "rbf":
            raster_options["kernel"] = "thin_plate_spline"
        if use_edge:
            # Save point cloud as LAZ file
            offshore_edge_points = self._sample_foreshore_offshore_edge()
            # Remove any ocean points on land and within the buffered distance
            # of the foreshore to avoid any sharp changes that may cause jumps
            offshore_region = ocean_points.boundary
            buffer_radius = self.catchment_geometry.resolution * buffer
            offshore_region = offshore_region.overlay(
                self.catchment_geometry.land_and_foreshore.buffer(
                    buffer_radius
                ).to_frame("geometry"),
                how="difference",
                keep_geom_type=True,
            )
            ocean_points._points = ocean_points._points.clip(
                offshore_region, keep_geom_type=True
            )
        offshore_points = ocean_points.sample()
        if len(offshore_points) < k_nearest_neighbours:
            self.logger.warning(
                f"Fewer ocean points ({len(offshore_points)}) than k_nearest_neighbours "
                f"{k_nearest_neighbours}. Skip offshore interpolation."
            )
            return
        if use_edge and len(offshore_edge_points) < k_nearest_neighbours:
            self.logger.warning(
                f"Fewer edge points ({len(offshore_edge_points)}) than "
                f"k_nearest_neighbours {k_nearest_neighbours}. Skip offshore interpolation."
            )
            return

        # Save offshore points in a temporary laz file
        offshore_file = cache_path / "offshore_points.laz"
        pdal_pipeline_instructions = [
            {
                "type": "writers.las",
                "a_srs": f"EPSG:" f"{crs['horizontal']}+" f"{crs['vertical']}",
                "filename": str(offshore_file),
                "compression": "laszip",
            }
        ]
        pdal_pipeline = pdal.Pipeline(
            json.dumps(pdal_pipeline_instructions), [offshore_points]
        )
        pdal_pipeline.execute()
        if use_edge:
            # Save edge points in a temporary laz file
            coast_edge_file = cache_path / "coast_edge_points.laz"
            pdal_pipeline_instructions = [
                {
                    "type": "writers.las",
                    "a_srs": f"EPSG:" f"{crs['horizontal']}+" f"{crs['vertical']}",
                    "filename": str(coast_edge_file),
                    "compression": "laszip",
                }
            ]
            pdal_pipeline = pdal.Pipeline(
                json.dumps(pdal_pipeline_instructions), [offshore_edge_points]
            )
            pdal_pipeline.execute()

        assert self.chunk_size is not None, "chunk_size must be defined"

        # get chunking information
        chunked_dim_x, chunked_dim_y = self._chunks_from_dem(self.chunk_size, self._dem)
        elevations = {}

        self.logger.info(f"Preparing {[len(chunked_dim_x), len(chunked_dim_y)]} chunks")

        # Define the region to rasterise
        region_to_rasterise = self.calculate_offshore_no_data()
        no_values_mask = self._dem.z.isnull() & clip_mask(
            self._dem.z, region_to_rasterise.geometry, self.chunk_size
        )
        no_values_mask.load()

        offshore_points = delayed_prepare_feature_points(
            delayed_load_tiles_in_chunk(
                lidar_files=[offshore_file],
                source_crs=crs,
                chunk_region_to_tile=None,
                crs=crs,
            )
        )
        coast_edge_points = (
            delayed_prepare_feature_points(
                delayed_load_tiles_in_chunk(
                    lidar_files=[coast_edge_file],
                    source_crs=crs,
                    chunk_region_to_tile=None,
                    crs=crs,
                )
            )
            if use_edge
            else None
        )

        # cycle through index chunks - and collect in a delayed array
        self.logger.info("Running over ocean chunked")
        delayed_chunked_matrix = []
        for i, dim_y in enumerate(chunked_dim_y):
            delayed_chunked_x = []
            for j, dim_x in enumerate(chunked_dim_x):
                self.logger.debug(f"\tLiDAR chunk {[i, j]}")
                output_mask = no_values_mask.sel(x=dim_x, y=dim_y).values
                if not output_mask.any():
                    self.logger.debug("\t\tReturning empty tile as out of RIO")
                    delayed_chunked_x.append(
                        dask.array.full(
                            shape=(len(dim_y), len(dim_x)),
                            fill_value=numpy.nan,
                            dtype=raster_options["raster_type"],
                        )
                    )
                    continue
                # Rasterise tiles
                delayed_chunked_x.append(
                    dask.array.from_delayed(
                        delayed_feature_elevation_over_chunk(
                            dim_x=dim_x,
                            dim_y=dim_y,
                            prepared_points=offshore_points,
                            prepared_edge_points=coast_edge_points,
                            options=raster_options,
                            output_mask=output_mask,
                        ),
                        shape=(len(dim_y), len(dim_x)),
                        dtype=raster_options["raster_type"],
                    )
                )
            delayed_chunked_matrix.append(delayed_chunked_x)

        # Combine chunks into a dataset
        elevations = dask.array.block(delayed_chunked_matrix)

        # Update DEM layers - copy only where no offshore data
        self._dem["z"] = self._dem.z.where(~no_values_mask, elevations)
        mask = ~(no_values_mask & self._dem.z.notnull())
        self._dem["data_source"] = self._dem.data_source.where(
            mask,
            self.SOURCE_CLASSIFICATION["ocean bathymetry"],
        )
        self._dem["lidar_source"] = self._dem.lidar_source.where(
            mask, self.SOURCE_CLASSIFICATION["no data"]
        )
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)

    def _interpolate_elevation_points(
        self,
        point_cloud: numpy.ndarray,
        flat_x_array: numpy.ndarray,
        flat_y_array: numpy.ndarray,
        method: str,
    ) -> numpy.ndarray:
        """Interpolate point elevations at a set of x/y locations.

        Parameters
        ----------
        point_cloud
            Structured array with ``X``, ``Y``, and ``Z`` fields.
        flat_x_array, flat_y_array
            One-dimensional arrays of x / y coordinates. They must have equal
            lengths and use the same vertical and horizontal coordinate system
            as ``point_cloud``.
        method
            ``rbf``, ``linear``, ``cubic``, or ``nearest``.

        Returns
        -------
        numpy.ndarray
            Interpolated Z values, in the same vertical units as the input
            ``point_cloud``.
        """

        if method == "rbf":
            # Ensure the number of points is not too great for RBF interpolation
            if len(point_cloud) < RBF_CACHE_SIZE:
                self.logger.warning(
                    "The number of points to fit and RBF interpolant to is"
                    f" {len(point_cloud)}. We recommend using fewer "
                    f" than {RBF_CACHE_SIZE} for best performance and to. "
                    "avoid errors in the `scipy.interpolate.Rbf` function"
                )
            # Create RBF function
            self.logger.info("Creating RBF interpolant")
            rbf_function = scipy.interpolate.Rbf(
                point_cloud["X"],
                point_cloud["Y"],
                point_cloud["Z"],
                function="linear",
            )
            # Tile area - this limits the maximum memory required at any one time
            flat_z_array = numpy.ones_like(flat_x_array) * numpy.nan
            number_offshore_tiles = math.ceil(len(flat_x_array) / RBF_CACHE_SIZE)
            for i in range(number_offshore_tiles):
                self.logger.info(
                    f"Offshore intepolant tile {i + 1} of {number_offshore_tiles}"
                )
                start_index = int(i * RBF_CACHE_SIZE)
                end_index = (
                    int((i + 1) * RBF_CACHE_SIZE)
                    if i + 1 != number_offshore_tiles
                    else len(flat_x_array)
                )

                flat_z_array[start_index:end_index] = rbf_function(
                    flat_x_array[start_index:end_index],
                    flat_y_array[start_index:end_index],
                )
        elif method == "linear" or method == "cubic" or method == "nearest":
            # Interpolate river area - use cubic or linear interpolation
            flat_z_array = scipy.interpolate.griddata(
                points=(point_cloud["X"], point_cloud["Y"]),
                values=point_cloud["Z"],
                xi=(flat_x_array, flat_y_array),
                method=method,  # linear or cubic
            )
        else:
            raise ValueError("method must be rbf, nearest, linear or cubic")
        return flat_z_array

    def interpolate_ocean_bathymetry(
        self, bathy_contours, method: str = "linear"
    ) -> None:
        """Interpolate ocean bathymetry where dense DEM data are unavailable.

        Contours are sampled at the catchment resolution and combined with
        samples along the foreshore/offshore boundary. If no contour samples
        are available, boundary samples alone are used. The current DEM is
        updated in place. Assumes the DEM and bathymetry contours use the same
        horizontal and vertical datum, sign convention, and units.

        Parameters
        ----------
        bathy_contours
            Bathymetry contour collection with a ``sample_contours`` method.
        method
            Interpolation method: ``rbf``, ``linear``, ``cubic``, or
            ``nearest``.

        Returns
        -------
        None
            Updates the current DEM in place.
        """

        # Reset the offshore DEM

        offshore_edge_points = self._sample_foreshore_offshore_edge()
        bathy_points = bathy_contours.sample_contours(
            self.catchment_geometry.resolution
        )
        if len(bathy_points) == 0:
            offshore_points = offshore_edge_points
        else:
            offshore_points = numpy.concatenate([offshore_edge_points, bathy_points])

        # Resample at a lower resolution if too many offshore points
        if method == "rbf" and len(offshore_points) > RBF_CACHE_SIZE * 10:
            reduced_resolution = (
                self.catchment_geometry.resolution
                * len(offshore_points)
                / RBF_CACHE_SIZE
                * 10
            )
            self.logger.info(
                "Reducing the number of 'offshore_points' used to create the RBF "
                "function by increasing the resolution from "
                f" {self.catchment_geometry.resolution} to {reduced_resolution}"
            )
            offshore_edge_points = self._resample_foreshore_offshore_edge(
                reduced_resolution
            )
            bathy_points = bathy_contours.sample_contours(reduced_resolution)
            if len(bathy_points) == 0:
                offshore_points = offshore_edge_points
            else:
                offshore_points = numpy.concatenate(
                    [offshore_edge_points, bathy_points]
                )
        # Setup the empty offshore area ready for interpolation
        offshore_no_dense_data = self.calculate_offshore_no_data()
        offshore_dem = self._raw_dem.rio.clip(self.catchment_geometry.offshore.geometry)

        # set all zero (or to ocean bathy classification) then clip out dense region
        # where we don't need to interpolate
        offshore_dem.z.data[:] = 0
        offshore_dem.data_source.data[:] = self.SOURCE_CLASSIFICATION[
            "ocean bathymetry"
        ]
        offshore_dem.lidar_source.data[:] = self.SOURCE_CLASSIFICATION["no data"]
        offshore_dem = offshore_dem.rio.clip(offshore_no_dense_data.geometry)

        mask = offshore_dem.z.notnull().values
        offshore_x, offshore_y = _masked_grid_coordinates(
            offshore_dem.x, offshore_dem.y, mask
        )

        # Set up the interpolation function
        self.logger.info("Offshore interpolation")
        flat_z_masked = self._interpolate_elevation_points(
            point_cloud=offshore_points,
            flat_x_array=offshore_x,
            flat_y_array=offshore_y,
            method=method,
        )
        flat_z = offshore_dem.z.values.flatten()
        flat_z[mask.flatten()] = flat_z_masked
        offshore_dem.z.data = flat_z.reshape(offshore_dem.z.shape)

        self._dem = rioxarray.merge.merge_datasets(
            [self._raw_dem, offshore_dem],
            method="first",
        )

    def clip_within_polygon(self, polygon_paths: list, label: str):
        """Set DEM elevations to missing within the supplied polygons.

        Polygon files are reprojected to the catchment's horizontal CRS, clipped
        to the DEM extent, and combined before masking. The DEM and its source
        classification layers are updated in place. If the combined polygon
        area does not exceed one raster-cell area, no clipping is performed.

        Parameters
        ----------
        polygon_paths
            One or more paths to polygon files.
        label
            Key in ``SOURCE_CLASSIFICATION`` used to label masked cells.

        Returns
        -------
        None
            Updates the DEM in place.
        """
        crs = self.catchment_geometry.crs
        dem_bounds = geopandas.GeoDataFrame(
            geometry=[shapely.geometry.box(*self._dem.rio.bounds())],
            crs=crs["horizontal"],
        )
        clip_polygon = []
        for path in polygon_paths:
            clip_polygon.append(geopandas.read_file(path).to_crs(crs["horizontal"]))
        clip_polygon = pandas.concat(clip_polygon).dissolve()
        clip_polygon = clip_polygon.clip(dem_bounds)
        if clip_polygon.area.sum() > self.catchment_geometry.resolution**2:
            self.logger.info(
                f"Clipping to remove all features in polygons {polygon_paths}"
            )
            mask = clip_mask(
                arr=self._dem.z,
                geometry=clip_polygon.geometry,
                chunk_size=self.chunk_size,
            )
            self._dem["z"] = self._dem.z.where(
                ~mask,
                numpy.nan,
            )
            self._dem["data_source"] = self._dem.data_source.where(
                ~mask,
                self.SOURCE_CLASSIFICATION[label],
            )
            self._dem["lidar_source"] = self._dem.lidar_source.where(
                ~mask, self.SOURCE_CLASSIFICATION["no data"]
            )
            self._write_netcdf_conventions_in_place(
                self._dem, self.catchment_geometry.crs
            )
        else:
            self.logger.warning(
                f"No clipping. Polygons {polygon_paths} do not overlap DEM."
            )

    def add_points_within_polygon_chunked(
        self,
        elevations: geometry.ElevationPoints,
        method: str,
        cache_path: pathlib.Path,
        label: str,
        include_edges: bool = True,
    ) -> None:
        """Interpolate elevation points within polygons and update the DEM in place.
        DEM and elevation point should be the same CRS.

        When ``include_edges`` is true, existing DEM samples just outside the
        polygons are added to the interpolation input to constrain the edges.

        The complete temporary LAZ point cloud and its KD-tree are prepared
        once as shared dependencies of the stage's active chunks. Separate
        workers may hold copies. Temporary LAZ rounding is retained.

        Parameters
        ----------
        elevations
            Point and polygon data to interpolate, in the catchment CRS.
        method
            Method passed to :func:`point_elevation`, such as ``mean``,
            ``median``, ``idw``, ``linear``, ``cubic``, ``nearest``, or ``rbf``.
        cache_path
            Directory for temporary point-cloud files.
        label
            Source-classification key for the interpolated values.
        include_edges
            Whether to include nearby DEM samples outside the polygons.

        Returns
        -------
        None
            Updates the DEM and its source-classification layers in place.

        Notes
        -----
        TO DEFINE: Confirm how non-finite point values should be handled.
        """

        crs = self.catchment_geometry.crs
        raster_options = {
            "raster_type": geometry.RASTER_TYPE,
            "elevation_range": None,
            "method": method,
            "crs": crs,
            "radius": elevations.points["width"].max()
            + 2 * self.catchment_geometry.resolution,
            "strict": False,
        }
        if method == "rbf":
            raster_options["kernel"] = "linear"

        # Define the region to rasterise
        region_to_rasterise = elevations.polygons

        # Extract river elevations
        point_cloud = elevations.points_array

        if include_edges:
            # Get edge points - from DEM
            dissolved_region = region_to_rasterise.dissolve()
            edge_roi = dissolved_region.buffer(self.catchment_geometry.resolution)
            edge_dem = self._dem.rio.clip_box(*tuple(edge_roi.total_bounds))
            edge_dem = edge_dem.rio.clip(edge_roi)
            edge_dem = edge_dem.rio.clip(
                dissolved_region.geometry,
                invert=True,
            )
            # Define the edge points
            mask = edge_dem.z.notnull().values
            edge_x, edge_y = _masked_grid_coordinates(edge_dem.x, edge_dem.y, mask)
            # Define edge points and heights
            edge_points = numpy.empty(
                [mask.sum().sum()],
                dtype=[
                    ("X", geometry.RASTER_TYPE),
                    ("Y", geometry.RASTER_TYPE),
                    ("Z", geometry.RASTER_TYPE),
                ],
            )
            edge_points["X"] = edge_x
            edge_points["Y"] = edge_y
            edge_points["Z"] = edge_dem.z.values[mask]

            # Combine the estimated and edge points
            point_cloud = numpy.concatenate([edge_points, point_cloud])

        # Save river points in a temporary laz file
        lidar_file = cache_path / f"{label}_points.laz"
        pdal_pipeline_instructions = [
            {
                "type": "writers.las",
                "a_srs": f"EPSG:" f"{crs['horizontal']}+" f"{crs['vertical']}",
                "filename": str(lidar_file),
                "compression": "laszip",
            }
        ]
        pdal_pipeline = pdal.Pipeline(
            json.dumps(pdal_pipeline_instructions), [point_cloud]
        )
        pdal_pipeline.execute()

        if self.chunk_size is None:
            logging.warning("Chunksize of none. set to DEM shape.")
            self.chunk_size = max(len(self._dem.x), len(self._dem.y))

        # get chunking information
        chunked_dim_x, chunked_dim_y = self._chunks_from_dem(self.chunk_size, self._dem)
        elevations = {}

        self.logger.info(f"Preparing {[len(chunked_dim_x), len(chunked_dim_y)]} chunks")

        region_mask = clip_mask(
            self._dem.z, region_to_rasterise.geometry, self.chunk_size
        )
        region_mask.load()

        river_points = delayed_prepare_feature_points(
            delayed_load_tiles_in_chunk(
                lidar_files=[lidar_file],
                source_crs=crs,
                chunk_region_to_tile=None,
                crs=crs,
            )
        )

        # cycle through index chunks - and collect in a delayed array
        self.logger.info(f"Running over {label} chunked")
        delayed_chunked_matrix = []
        for i, dim_y in enumerate(chunked_dim_y):
            delayed_chunked_x = []
            for j, dim_x in enumerate(chunked_dim_x):
                self.logger.debug(f"\tLiDAR chunk {[i, j]}")
                output_mask = region_mask.sel(x=dim_x, y=dim_y).values
                if not output_mask.any():
                    self.logger.debug("\t\tReturning empty tile as out of RIO")
                    delayed_chunked_x.append(
                        dask.array.full(
                            shape=(len(dim_y), len(dim_x)),
                            fill_value=numpy.nan,
                            dtype=raster_options["raster_type"],
                        )
                    )
                    continue

                # Rasterise tiles
                delayed_chunked_x.append(
                    dask.array.from_delayed(
                        delayed_feature_elevation_over_chunk(
                            dim_x=dim_x,
                            dim_y=dim_y,
                            prepared_points=river_points,
                            options=raster_options,
                            output_mask=output_mask,
                        ),
                        shape=(len(dim_y), len(dim_x)),
                        dtype=raster_options["raster_type"],
                    )
                )
            delayed_chunked_matrix.append(delayed_chunked_x)

        # Combine chunks into a dataset
        elevations = dask.array.block(delayed_chunked_matrix)

        # Update DEM layers - copy everyhere within the region to rasterise
        self._dem["z"] = self._dem.z.where(~region_mask, elevations)
        mask = ~(region_mask & self._dem.z.notnull())
        self._dem["data_source"] = self._dem.data_source.where(
            mask,
            self.SOURCE_CLASSIFICATION[label],
        )
        self._dem["lidar_source"] = self._dem.lidar_source.where(
            mask, self.SOURCE_CLASSIFICATION["no data"]
        )
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)

    def add_points_within_polygon_nearest_chunked(
        self,
        elevations: geometry.ElevationPoints,
        method: str,
        cache_path: pathlib.Path,
        label: str,
        k_nearest_neighbours: int,
        include_edges: bool = True,
    ) -> None:
        """Interpolate polygon elevations from nearby points and update the DEM.

        The requested number of nearest points is selected separately from the
        supplied elevations and, when enabled, from edge samples in the current
        DEM. The current DEM is updated in place. All CRS should be the same.

        Complete feature and edge point clouds are decoded from temporary LAZ
        files and indexed once as shared dependencies of the stage's active
        chunks. Separate workers may hold copies. Temporary LAZ rounding and
        global nearest-neighbour searches are retained.

        Parameters
        ----------
        elevations
            Point and polygon data to interpolate, in the catchment CRS.
        method
            Method passed to :func:`point_elevation`.
        cache_path
            Directory for temporary point-cloud files.
        label
            Source-classification key for the interpolated values.
        k_nearest_neighbours
            Number of neighbours to query from each point set. If either
            enabled point set has fewer than this number, the rasterizer
            returns NaN values.
        include_edges
            Whether to include nearby DEM samples outside the polygons.

        Returns
        -------
        None
            Updates the DEM and its source-classification layers in place.
        """

        crs = self.catchment_geometry.crs
        raster_options = {
            "raster_type": geometry.RASTER_TYPE,
            "elevation_range": None,
            "method": method,
            "crs": crs,
            "k_nearest_neighbours": k_nearest_neighbours,
            "use_edge": include_edges,
            "strict": False,
        }
        if method == "rbf":
            raster_options["kernel"] = "linear"
        # Define the region to rasterise
        region_to_rasterise = elevations.polygons

        # Tempoarily save the points to add
        points = elevations.points_array
        points_file = cache_path / f"{label}_points.laz"
        pdal_pipeline_instructions = [
            {
                "type": "writers.las",
                "a_srs": f"EPSG:" f"{crs['horizontal']}+" f"{crs['vertical']}",
                "filename": str(points_file),
                "compression": "laszip",
            }
        ]
        pdal_pipeline = pdal.Pipeline(json.dumps(pdal_pipeline_instructions), [points])
        pdal_pipeline.execute()

        # Tempoarily save the adjacent points from the DEM - ensure no NaN through NN interpolation
        if include_edges:
            dissolved_region = region_to_rasterise.dissolve()
            edge_roi = dissolved_region.buffer(self.catchment_geometry.resolution)
            edge_dem = self._dem.rio.clip_box(*tuple(edge_roi.total_bounds))
            # edge_dem = edge_dem.rio.clip(edge_roi)
            self._write_netcdf_conventions_in_place(
                edge_dem, self.catchment_geometry.crs
            )
            edge_dem["z"] = edge_dem.z.rio.interpolate_na(method="nearest")
            edge_dem = edge_dem.rio.clip(
                edge_roi,
                drop=True,
            )
            edge_dem = edge_dem.rio.clip(
                dissolved_region.geometry,
                invert=True,
                drop=True,
            )

            # Select edge samples without allocating full coordinate grids.
            edge_z = edge_dem.z.values
            mask_z = ~numpy.isnan(edge_z)
            edge_x, edge_y = _masked_grid_coordinates(edge_dem.x, edge_dem.y, mask_z)
            edge_z = edge_z[mask_z]

            # Interpolate the estimated bank heights around the polygon if they exist
            if elevations.bank_heights_exist():
                # Get the estimated  bank heights and define a mask where nan
                bank_points = elevations.bank_height_points()
                bank_nan_mask = numpy.logical_not(numpy.isnan(bank_points["Z"]))
                # Interpolate from the estimated bank heights
                xy_out = numpy.concatenate([[edge_x], [edge_y]], axis=0).transpose()
                options = {
                    "radius": elevations.points["width"].max(),
                    "raster_type": geometry.RASTER_TYPE,
                    "method": "linear",
                    "strict": False,
                }
                estimated_edge_z = elevation_from_points(
                    point_cloud=bank_points[bank_nan_mask],
                    xy_out=xy_out,
                    options=options,
                )

                # Use the estimated bank heights where lower than the DEM edge values
                mask_z_edge = edge_z > estimated_edge_z
                edge_z[mask_z_edge] = estimated_edge_z[mask_z_edge]

            # Define edge points and heights
            edge_points = numpy.empty(
                [len(edge_z)],
                dtype=[
                    ("X", geometry.RASTER_TYPE),
                    ("Y", geometry.RASTER_TYPE),
                    ("Z", geometry.RASTER_TYPE),
                ],
            )
            edge_points["X"] = edge_x
            edge_points["Y"] = edge_y
            edge_points["Z"] = edge_z

            edge_file = cache_path / f"{label}_edge_points.laz"
            pdal_pipeline_instructions = [
                {
                    "type": "writers.las",
                    "a_srs": f"EPSG:" f"{crs['horizontal']}+" f"{crs['vertical']}",
                    "filename": str(edge_file),
                    "compression": "laszip",
                }
            ]
            pdal_pipeline = pdal.Pipeline(
                json.dumps(pdal_pipeline_instructions), [edge_points]
            )
            pdal_pipeline.execute()

        if len(points) < raster_options["k_nearest_neighbours"] or (
            include_edges and len(edge_points) < raster_options["k_nearest_neighbours"]
        ):
            k_nearest_neighbours = (
                min(len(points), len(edge_points)) if include_edges else len(points)
            )
            logging.info(
                f"Fewer points or edge points than the default expected {raster_options['k_nearest_neighbours']}. "
                f"Updating k_nearest_neighbours to {k_nearest_neighbours}."
            )
            raster_options["k_nearest_neighbours"] = k_nearest_neighbours
        if raster_options["k_nearest_neighbours"] < 3:
            logging.warning(
                f"Not enough points or edge points to meaningfully include {raster_options['k_nearest_neighbours']}. "
                f"Exiting without including the points and edge points."
            )
            return

        if self.chunk_size is None:
            logging.warning("Chunksize of none. set to DEM shape.")
            self.chunk_size = max(len(self._dem.x), len(self._dem.y))

        # get chunking information
        chunked_dim_x, chunked_dim_y = self._chunks_from_dem(self.chunk_size, self._dem)
        elevations = {}

        self.logger.info(f"Preparing {[len(chunked_dim_x), len(chunked_dim_y)]} chunks")

        polygon_mask = clip_mask(
            self._dem.z, region_to_rasterise.geometry, self.chunk_size
        )
        polygon_mask.load()

        prepared_points = delayed_prepare_feature_points(
            delayed_load_tiles_in_chunk(
                lidar_files=[points_file],
                source_crs=crs,
                chunk_region_to_tile=None,
                crs=crs,
            )
        )
        prepared_edge_points = (
            delayed_prepare_feature_points(
                delayed_load_tiles_in_chunk(
                    lidar_files=[edge_file],
                    source_crs=crs,
                    chunk_region_to_tile=None,
                    crs=crs,
                )
            )
            if include_edges
            else None
        )

        # cycle through index chunks - and collect in a delayed array
        self.logger.info(
            "Running over points chunked - nearest of points & edge points"
        )
        delayed_chunked_matrix = []
        for i, dim_y in enumerate(chunked_dim_y):
            delayed_chunked_x = []
            for j, dim_x in enumerate(chunked_dim_x):
                self.logger.debug(f"\tLiDAR chunk {[i, j]}")
                output_mask = polygon_mask.sel(x=dim_x, y=dim_y).values
                if not output_mask.any():
                    self.logger.debug("\t\tReturning empty tile as out of RIO")
                    delayed_chunked_x.append(
                        dask.array.full(
                            shape=(len(dim_y), len(dim_x)),
                            fill_value=numpy.nan,
                            dtype=raster_options["raster_type"],
                        )
                    )
                    continue

                # Rasterise tiles
                delayed_chunked_x.append(
                    dask.array.from_delayed(
                        delayed_feature_elevation_over_chunk(
                            dim_x=dim_x,
                            dim_y=dim_y,
                            prepared_points=prepared_points,
                            prepared_edge_points=prepared_edge_points,
                            options=raster_options,
                            output_mask=output_mask,
                        ),
                        shape=(len(dim_y), len(dim_x)),
                        dtype=raster_options["raster_type"],
                    )
                )
            delayed_chunked_matrix.append(delayed_chunked_x)

        # Combine chunks into a dataset
        elevations = dask.array.block(delayed_chunked_matrix)

        # Update DEM layers - copy everyhere within the region to rasterise
        self._dem["z"] = self._dem.z.where(~polygon_mask, elevations)
        mask = ~(polygon_mask & self._dem.z.notnull())
        self._dem["data_source"] = self._dem.data_source.where(
            mask,
            self.SOURCE_CLASSIFICATION[label],
        )
        self._dem["lidar_source"] = self._dem.lidar_source.where(
            mask, self.SOURCE_CLASSIFICATION["no data"]
        )
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)


class LidarBase(DemBase):
    """A class with some base methods for reading in LiDAR data.

    Parameters
    ----------

    catchment_geometry
        Defines the geometry of the catchment
    elevation_range
        The range of valid LiDAR elevations. i.e. define elevation filtering to apply.
    """

    def __init__(
        self,
        catchment_geometry: geometry.CatchmentGeometry,
        chunk_size: int,
        elevation_range: list = None,
    ):
        """Setup base DEM to add future tiles too"""

        super(LidarBase, self).__init__(
            catchment_geometry=catchment_geometry,
            chunk_size=chunk_size,
        )
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        self.elevation_range = elevation_range
        assert elevation_range is None or (
            type(elevation_range) is list and len(elevation_range) == 2
        ), "Error the 'elevation_range' must either be none, or a two entry list"

        self._dem = None

    def __del__(self):
        """Ensure the memory associated with netCDF files is properly freed."""

        # The dense DEM - may be opened from memory
        if self._dem is not None:
            self._dem.close()
            del self._dem

    @property
    def dem(self):
        """Return the DEM."""

        return self._dem

    def _resample_raster_to_grid(
        self,
        raster_path: pathlib.Path,
        raster: xarray.DataArray,
        source_geometry: geopandas.GeoSeries,
        eligible_mask: xarray.DataArray | None = None,
    ) -> xarray.DataArray:
        """Resample a clipped raster, using bounded reads for eligible chunks."""
        resolution = max(map(abs, raster.rio.resolution()))
        aligned = (
            all(raster.x.isin(self._dem.x))
            and all(raster.y.isin(self._dem.y))
            and resolution == self.catchment_geometry.resolution
        )
        chunked = (
            self.chunk_size is not None
            and max(len(self._dem.x), len(self._dem.y)) > self.chunk_size
        )
        if aligned:
            self.logger.info("\t\t\tGrid aligned so do a straight reindex")
            raster = raster.where(clip_mask(raster, source_geometry, self.chunk_size))
            raster = raster.reindex_like(self._dem, fill_value=numpy.nan)
        elif chunked:
            self.logger.info(
                "\t\t\tInterpolate with dask parallelisation at chunk size"
            )
            if eligible_mask is None:
                raster = raster.where(
                    clip_mask(raster, source_geometry, self.chunk_size)
                )
                interpolator = scipy.interpolate.RegularGridInterpolator(
                    (raster.y.values, raster.x.values),
                    raster.values,
                    bounds_error=False,
                    fill_value=numpy.nan,
                    method="linear",
                )

                def dask_interpolation(y, x):
                    yx_array = numpy.stack(numpy.meshgrid(y, x, indexing="ij"), axis=-1)
                    return interpolator(yx_array)

                x = dask.array.from_array(self._dem.x.values, chunks=self.chunk_size)
                y = dask.array.from_array(self._dem.y.values, chunks=self.chunk_size)
                values = dask.array.blockwise(dask_interpolation, "ij", y, "i", x, "j")
            else:
                values = _interpolate_patch_gaps(
                    pathlib.Path(raster_path).resolve(),
                    raster,
                    self._dem,
                    eligible_mask,
                    source_geometry,
                    self.catchment_geometry.crs["horizontal"],
                    self.chunk_size,
                )
            raster = xarray.DataArray(
                values,
                dims=("y", "x"),
                coords={"x": self._dem.x, "y": self._dem.y},
            )
            raster.rio.write_transform(inplace=True)
        else:
            self.logger.info("\t\t\tInterpolate using built-in method")
            raster = raster.where(clip_mask(raster, source_geometry, self.chunk_size))
            # Support rasters only one cell wide along either dimension.
            coordinates = {
                dim: self._dem[dim] for dim in ("x", "y") if raster.sizes[dim] > 1
            }
            if coordinates:
                raster = raster.interp(coordinates, method="linear")
            if len(coordinates) < 2:
                raster = raster.reindex_like(self._dem, fill_value=numpy.nan)
        raster.rio.write_crs(self.catchment_geometry.crs["horizontal"], inplace=True)
        raster.rio.write_nodata(numpy.nan, encoded=True, inplace=True)
        return raster

    def _tile_index_column_name(
        self,
        tile_index_file: str | pathlib.Path,
        region_to_rasterise: geopandas.GeoDataFrame,
    ):
        """Read in LiDAR tile index file and determine the column name of the
        tile geometries"""
        # Check to see if a extents file was added
        tile_index_extents = geopandas.read_file(tile_index_file)

        # Remove tiles outside the catchment & get the 'file name' column
        tile_index_extents = tile_index_extents.to_crs(
            self.catchment_geometry.crs["horizontal"]
        )
        # ensure there is no overlap in the name columns
        region_to_rasterise = region_to_rasterise.copy(deep=True)
        if "filename" in region_to_rasterise.columns:
            region_to_rasterise = region_to_rasterise.drop(columns=["filename"])
        elif "file_name" in region_to_rasterise.columns:
            region_to_rasterise = region_to_rasterise.drop(columns=["file_name"])
        elif "name" in region_to_rasterise.columns:
            region_to_rasterise = region_to_rasterise.drop(columns=["name"])
        tile_index_extents = geopandas.sjoin(tile_index_extents, region_to_rasterise)
        tile_index_extents = tile_index_extents.reset_index(drop=True)

        column_names = tile_index_extents.columns
        tile_index_name_column = column_names[
            [
                "filename" == name.lower()
                or "file_name" == name.lower()
                or "name" == name.lower()
                for name in column_names
            ]
        ][0]
        return tile_index_extents, tile_index_name_column

    def _check_valid_inputs(self, lidar_dataset_info):
        """Check the combination of inputs for adding LiDAR is valid.

        Parameters
        ----------

        lidar_datasets_info
            A dictionary of dictionaties of LiDAR dataset information. The CRS, list of
            LAS files, and tile index file are included for each dataset.
        """
        dataset_name = lidar_dataset_info["name"]
        # Check the source_crs is valid
        source_crs = lidar_dataset_info["crs"]
        if source_crs is not None:
            assert "horizontal" in source_crs, (
                "The horizontal component of the source CRS is not specified. Both "
                "horizontal and vertical CRS need to be defined. The source_crs "
                f"specified is: {source_crs} for {dataset_name}"
            )
            assert "vertical" in source_crs, (
                "The vertical component of the source CRS is not specified. Both "
                "horizontal and vertical CRS need to be defined. The source_crs "
                f"specified is: {self.source_crs} for {dataset_name}"
            )
        # Check some LiDAR files are specified
        lidar_files = lidar_dataset_info["file_paths"]
        if len(lidar_files) == 0:
            self.logger.warning(
                f"Ignoring LiDAR dataset {dataset_name} as there are no LiDAR files within the ROI."
            )
            return
        # Check for valid combination of chunk_size, lidar_files and tile_index_file
        if self.chunk_size is None:
            assert len(lidar_files) == 1, (
                "If there is no chunking there must be only one LiDAR file. This "
                f"isn't the case in dataset {dataset_name}"
            )
        else:
            assert (
                self.chunk_size > 0 and type(self.chunk_size) is int
            ), "chunk_size must be a positive integer"
            tile_index_file = lidar_dataset_info["tile_index_file"]
            assert tile_index_file is not None, (
                "A tile index file must be provided if chunking is "
                f"defined for {dataset_name}"
            )

    @staticmethod
    def _check_lidar_classifications(classifications):
        """Validate the classifications used when adding LiDAR."""
        if classifications is None:
            raise ValueError("LiDAR classifications must be provided.")
        for value in classifications:
            if (
                isinstance(value, (bool, numpy.bool_))
                or not isinstance(value, (int, numpy.integer))
                or not 0 <= value <= 255
            ):
                raise ValueError(
                    "LiDAR classifications must be integers between 0 and 255; "
                    f"got {value!r}."
                )

    def add_lidar(
        self,
        lidar_dataset_info: dict,
        lidar_classifications_to_keep: list,
    ) -> bool:
        """Read in all LiDAR files and use to create a 'raw' DEM.

        Parameters
        ----------

        lidar_datasets_info
            A dictionary of information for each specified LIDAR dataset - For
            each this includes: a list of LAS files, CRS, and tile index file.
        chunk_size
            The chunk size in pixels for parallel/staged processing
        lidar_classifications_to_keep
            LiDAR classifications to keep, as integers from 0 to 255. An empty
            list keeps no points. '2' is ground and '9' is water.
            See https://www.asprs.org/wp-content/uploads/2010/12/LAS_1_4_r13.pdf for
            standard list
        meta_data
            Information to include in the created DEM - must include
            `dataset_mapping` key if datasets (not a single LAZ file) included.
        """
        raise NotImplementedError("add_lidar must be instantiated in the child class")

    def _add_tiled_lidar_chunked(
        self,
        lidar_files: typing.List[typing.Union[str, pathlib.Path]],
        tile_index_file: str | pathlib.Path,
        source_crs: dict,
        region_to_rasterise: geopandas.GeoDataFrame,
        metadata: dict,
        raster_options: dict,
    ) -> xarray.Dataset:
        """Create/Update dataset from a set of tiled LiDAR files. Read these in over
        non-overlapping chunks and then combine"""

        raise NotImplementedError(
            "_add_tiled_lidar_chunked must be instantiated in the" " child class"
        )

    def _add_lidar_no_chunking(
        self,
        lidar_datasets_info: dict,
        region_to_rasterise: geopandas.GeoDataFrame,
        options: dict,
        metadata: dict,
    ) -> xarray.Dataset:
        """Create/Update dataset from a single LiDAR file."""

        raise NotImplementedError(
            "_add_lidar_no_chunking must be instantiated in the " "child class"
        )


class RawDem(LidarBase):
    """A class to manage the creation of a 'raw' DEM from LiDAR tiles, and/or a
    LiDAR-derived raster DEMs, and/or a coarse DEM.

    Parameters
    ----------

    drop_offshore_lidar
        If True only keep LiDAR values within the foreshore and land regions defined by
        the catchment_geometry. If False keep all LiDAR values.
    elevation_range
        Optitionally specify a range of valid elevations. Any LiDAR points with
        elevations outside this range will be filtered out.
    lidar_interpolation_method
        The interpolation method to apply to LiDAR during downsampling/averaging.
        Options are: mean, median, IDW, max, min, STD.
    buffer_cells - the number of empty cells to keep around LiDAR cells for
        interpolation after the coarse DEM added to ensure a smooth boundary.
    chunk_size
        The chunk size in pixels for parallel/staged processing
    """

    def __init__(
        self,
        catchment_geometry: geometry.CatchmentGeometry,
        lidar_interpolation_method: str,
        drop_offshore_lidar: dict,
        zero_positive_foreshore: bool,
        buffer_cells: int,
        metadata: dict,
        elevation_range: list | None = None,
        chunk_size: int | None = None,
    ):
        """Setup base DEM to add future tiles too"""

        super(RawDem, self).__init__(
            catchment_geometry=catchment_geometry,
            chunk_size=chunk_size,
            elevation_range=elevation_range,
        )
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        self.drop_offshore_lidar = drop_offshore_lidar
        self.zero_positive_foreshore = zero_positive_foreshore
        self.lidar_interpolation_method = lidar_interpolation_method
        self.buffer_cells = buffer_cells
        self.metadata = metadata

        # Initialise an empty dataset with no LiDAR
        self.logger.info("Initialising an empty raw DEM dataset.")
        bounds = self.catchment_geometry.catchment.geometry.bounds
        resolution = self.catchment_geometry.resolution
        round_precision = int(2 - numpy.floor(numpy.log10(resolution)))
        x = numpy.arange(
            round(bounds.minx.min() / resolution, round_precision) * resolution
            + 0.5 * resolution,
            round(bounds.maxx.max() / resolution, round_precision) * resolution
            + 0.5 * resolution,
            resolution,
            dtype=geometry.RASTER_TYPE,
        )
        y = numpy.arange(
            round(bounds.maxy.max() / resolution, round_precision) * resolution
            - 0.5 * resolution,
            round(bounds.miny.min() / resolution, round_precision) * resolution
            - 0.5 * resolution,
            -resolution,
            dtype=geometry.RASTER_TYPE,
        )
        self._dem = self._create_empty_data_set(
            x=x,
            y=y,
            raster_type=geometry.RASTER_TYPE,
            metadata=self.metadata,
        )

    def _set_up_chunks(self) -> tuple[list, list]:
        """Define the chunks to break the catchment into when reading in and
        downsampling LiDAR.
        """

        bounds = self.catchment_geometry.catchment.geometry.bounds
        resolution = self.catchment_geometry.resolution

        # Determine the number of chunks
        minx = bounds.minx.min()
        maxx = bounds.maxx.max()
        miny = bounds.miny.min()
        maxy = bounds.maxy.max()
        n_chunks_x = int(numpy.ceil((maxx - minx) / (self.chunk_size * resolution)))
        n_chunks_y = int(numpy.ceil((maxy - miny) / (self.chunk_size * resolution)))
        round_precision = int(2 - numpy.floor(numpy.log10(resolution)))

        # x coordinates rounded up to the nearest chunk - resolution aligned
        dim_x = []
        aligned_min_x = (
            round(minx / resolution, round_precision) * resolution + 0.5 * resolution
        )
        for i in range(n_chunks_x):
            chunk_min_x = aligned_min_x + i * self.chunk_size * resolution
            if i + 1 < n_chunks_x:
                chunk_max_x = aligned_min_x + (i + 1) * self.chunk_size * resolution
            else:
                chunk_max_x = (
                    round(maxx / resolution, round_precision) * resolution
                    + 0.5 * resolution
                )
            dim_x.append(
                numpy.arange(
                    chunk_min_x,
                    chunk_max_x,
                    resolution,
                    dtype=geometry.RASTER_TYPE,
                )
            )
        # y coordinates rounded up to the nearest chunk - resolution aligned
        dim_y = []
        aligned_max_y = (
            round(maxy / resolution, round_precision) * resolution - 0.5 * resolution
        )
        for i in range(n_chunks_y):
            chunk_max_y = aligned_max_y - i * self.chunk_size * resolution
            if i + 1 < n_chunks_y:
                chunk_min_y = aligned_max_y - (i + 1) * self.chunk_size * resolution
            else:
                chunk_min_y = (
                    round(miny / resolution, round_precision) * resolution
                    - 0.5 * resolution
                )
            dim_y.append(
                numpy.arange(
                    chunk_max_y,
                    chunk_min_y,
                    -resolution,
                    dtype=geometry.RASTER_TYPE,
                )
            )
        return dim_x, dim_y

    def add_lidar(
        self,
        lidar_dataset_info: dict,
        lidar_classifications_to_keep: list,
    ) -> bool:
        """Read in all LiDAR files and use to create a 'raw' DEM.

        Parameters
        ----------

        lidar_datasets_info
            A dictionary of information for each specified LIDAR dataset - For
            each this includes: a list of LAS files, CRS, and tile index file.
        lidar_classifications_to_keep
            LiDAR classifications to keep, as integers from 0 to 255. An empty
            list keeps no points. '2' is ground and '9' is water.
            See https://www.asprs.org/wp-content/uploads/2010/12/LAS_1_4_r13.pdf for
            standard list
        meta_data
            Information to include in the created DEM - must include
            `dataset_mapping` key if datasets (not a single LAZ file) included.
        """

        # Check valid inputs
        self._check_lidar_classifications(lidar_classifications_to_keep)
        self._check_valid_inputs(lidar_dataset_info=lidar_dataset_info)

        if len(lidar_dataset_info["file_paths"]) == 0:
            self.logger.warning(
                f"Ignoring LiDAR dataset {lidar_dataset_info['name']} as there are no LiDAR files within the ROI."
            )
            return

        # create dictionary defining raster options
        raster_options = {
            "lidar_classifications_to_keep": lidar_classifications_to_keep,
            "raster_type": geometry.RASTER_TYPE,
            "elevation_range": self.elevation_range,
            "radius": self.catchment_geometry.resolution / numpy.sqrt(2),
            "method": self.lidar_interpolation_method,
            "crs": self.catchment_geometry.crs,
            "strict": True,
        }
        if self.lidar_interpolation_method == "rbf":
            raster_options["kernel"] = "linear"

        if self.chunk_size is None:
            status = self._add_lidar_no_chunking(
                lidar_dataset_info=lidar_dataset_info,
                options=raster_options,
            )
        else:
            status = self._add_tiled_lidar_chunked(
                lidar_dataset_info=lidar_dataset_info,
                raster_options=raster_options,
            )
        return status  # True is data added, False if skipped

    def add_lidar_dem(self, lidar_dataset_info: dict) -> bool:
        """Fill missing elevations from a named LiDAR-derived raster dataset."""
        name = lidar_dataset_info["name"]
        source_crs = lidar_dataset_info["crs"]
        if source_crs != self.catchment_geometry.crs:
            raise ValueError(
                f"LiDAR DEM {name} CRS {source_crs} must match the output "
                f"CRS {self.catchment_geometry.crs}; reprojection is not supported."
            )
        roi = (
            self.catchment_geometry.land_and_foreshore
            if self.drop_offshore_lidar[name]
            else self.catchment_geometry.catchment
        )
        if roi.area.sum() == 0:
            self.logger.info(f"No area to rasterise for LiDAR DEM {name}.")
            return False

        mapping = self.metadata["instructions"]["dataset_mapping"]["lidar"]
        expected_crs = rasterio.crs.CRS.from_epsg(source_crs["horizontal"])
        added = False
        for path in lidar_dataset_info["file_paths"]:
            with rioxarray.open_rasterio(path, masked=True, chunks=True) as source:
                if source.sizes["band"] != 1:
                    raise ValueError(f"LiDAR DEM {path} must have exactly one band.")
                transform = source.rio.transform()
                if transform.b != 0 or transform.d != 0:
                    raise ValueError(
                        f"LiDAR DEM {path} must have an axis-aligned grid."
                    )
                if source.rio.crs is not None and source.rio.crs != expected_crs:
                    raise ValueError(
                        f"LiDAR DEM {path} has CRS {source.rio.crs}, "
                        f"not the declared {expected_crs}."
                    )
                raster = source.squeeze("band", drop=True).rio.write_crs(expected_crs)
                buffered_roi = roi.buffer(max(map(abs, raster.rio.resolution())))
                left, bottom, right, top = raster.rio.bounds()
                roi_left, roi_bottom, roi_right, roi_top = buffered_roi.total_bounds
                if (
                    right <= roi_left
                    or left >= roi_right
                    or top <= roi_bottom
                    or bottom >= roi_top
                ):
                    self.logger.info(f"LiDAR DEM {path} is outside the catchment.")
                    continue
                raster = raster.rio.clip_box(
                    *tuple(buffered_roi.total_bounds),
                    allow_one_dimensional_raster=True,
                )
                left, bottom, right, top = raster.rio.bounds()
                bounds = geopandas.GeoSeries(
                    [shapely.geometry.box(left, bottom, right, top)],
                    crs=expected_crs,
                )
                x = numpy.flatnonzero(
                    (self._dem.x.values >= left) & (self._dem.x.values <= right)
                )
                y = numpy.flatnonzero(
                    (self._dem.y.values >= bottom) & (self._dem.y.values <= top)
                )
                if not x.size or not y.size:
                    self.logger.info(f"No target cells for LiDAR DEM {path}.")
                    continue
                elevation_window = self._dem.z.isel(
                    x=slice(x[0], x[-1] + 1), y=slice(y[0], y[-1] + 1)
                )
                eligible_window_mask = (
                    elevation_window.isnull()
                    & clip_mask(elevation_window, roi.geometry, self.chunk_size)
                    & clip_mask(elevation_window, bounds, self.chunk_size)
                ).load()
                if not eligible_window_mask.any():
                    self.logger.info(f"No missing elevations for LiDAR DEM {path}.")
                    continue
                eligible_mask = eligible_window_mask.reindex_like(
                    self._dem, fill_value=False
                )
                self.logger.info(f"Add LiDAR DEM {name}: {path}")
                raster = self._resample_raster_to_grid(
                    path, raster, buffered_roi.geometry, eligible_mask
                )
                # Lazy xarray interpolation can report float32 but return float64 blocks.
                raster.data = dask.array.map_blocks(
                    lambda values: values.astype(geometry.RASTER_TYPE),
                    raster.data,
                    dtype=geometry.RASTER_TYPE,
                )
                selected = eligible_mask & raster.notnull()
                self._dem["z"] = self._dem.z.where(~selected, raster)
                self._dem["data_source"] = self._dem.data_source.where(
                    ~selected, self.SOURCE_CLASSIFICATION["LiDAR DEM"]
                )
                self._dem["lidar_source"] = self._dem.lidar_source.where(
                    ~selected, mapping[name]
                )
                added = True
        self._dem.lidar_source.attrs["mapping"] = str(mapping)
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)
        return added

    def clip_lidar(
        self,
    ):
        """Clip the  a 'raw' DEM. Should be called immediately after the add_lidar function."""

        # Clip DEM to Catchment and ensure NaN outside region to rasterise
        catchment = self.catchment_geometry.catchment
        self._dem = self._dem.rio.clip_box(*tuple(catchment.total_bounds))
        self._dem = self._dem.where(
            clip_mask(self._dem.z, catchment.geometry, self.chunk_size)
        )

        # Check if the ocean is clipped or not (must be in all datasets)
        drop_offshore_lidar = all(self.drop_offshore_lidar.values())
        land_and_foreshore = self.catchment_geometry.land_and_foreshore
        if drop_offshore_lidar and land_and_foreshore.area.sum() > 0:
            # If area of 0 size, all will be NaN anyway
            mask = clip_mask(self._dem.z, land_and_foreshore.geometry, self.chunk_size)
            self._dem = self._dem.where(mask)

        # If drop offshore LiDAR ensure the foreshore values are 0 or negative
        foreshore = self.catchment_geometry.foreshore
        if (
            self.drop_offshore_lidar
            and foreshore.area.sum() > 0
            and self.zero_positive_foreshore
        ):
            buffer_radius = self.catchment_geometry.resolution * numpy.sqrt(2)
            buffered_foreshore = (
                foreshore.buffer(buffer_radius)
                .to_frame("geometry")
                .overlay(
                    self.catchment_geometry.full_land,
                    how="difference",
                    keep_geom_type=True,
                )
            )

            # Mask to delineate DEM outside of buffered foreshore or below 0
            mask = ~(
                (self._dem.z > 0)
                & clip_mask(self._dem.z, buffered_foreshore.geometry, self.chunk_size)
            )

            # Set any positive LiDAR foreshore points to zero
            self._dem["z"] = self._dem.z.where(mask, 0)

            self._dem["data_source"] = self._dem.data_source.where(
                mask, self.SOURCE_CLASSIFICATION["ocean bathymetry"]
            )
            self._dem["lidar_source"] = self._dem.lidar_source.where(
                mask, self.SOURCE_CLASSIFICATION["no data"]
            )

    def _add_tiled_lidar_chunked(
        self,
        lidar_dataset_info: dict,
        raster_options: dict,
    ) -> xarray.Dataset:
        """Create a 'raw'' DEM from a set of tiled LiDAR files. Read these in over
        non-overlapping chunks and then combine"""

        assert self.chunk_size is not None, "chunk_size must be defined"

        # get chunking information
        chunked_dim_x, chunked_dim_y = self._set_up_chunks()

        self.logger.info(f"Preparing {[len(chunked_dim_x), len(chunked_dim_y)]} chunks")
        # Pull out the dataset information
        lidar_name = lidar_dataset_info["name"]
        lidar_files = lidar_dataset_info["file_paths"]
        tile_index_file = lidar_dataset_info["tile_index_file"]
        source_crs = lidar_dataset_info["crs"]

        # Define the region to rasterise
        region_to_rasterise = (
            self.catchment_geometry.land_and_foreshore
            if self.drop_offshore_lidar[lidar_name]
            else self.catchment_geometry.catchment
        )

        if region_to_rasterise.area.sum() == 0:
            self.logger.info(
                f"No area to the region to rasterise, so do not try add {lidar_name}"
            )
            return False
        roi_mask = clip_mask(
            self._dem.z, region_to_rasterise.geometry, chunk_size=self.chunk_size
        )
        no_values_mask = self._dem.z.isnull()
        output_mask = (no_values_mask & roi_mask).load()
        if not output_mask.any():
            self.logger.info(
                f"No missing values within the region to rasterise, so skip {lidar_name}"
            )
            return False

        # create a map from tile name to tile file name
        lidar_files_map = {lidar_file.name: lidar_file for lidar_file in lidar_files}

        # remove all tiles entirely outside the region to raserise
        (
            tile_index_extents,
            tile_index_name_column,
        ) = self._tile_index_column_name(
            tile_index_file=tile_index_file,
            region_to_rasterise=self.catchment_geometry.catchment,
        )

        # cycle through index chunks - and collect in a delayed array
        self.logger.info(f"Running over dataset {lidar_name}")
        delayed_chunked_matrix = []
        for i, dim_y in enumerate(chunked_dim_y):
            delayed_chunked_x = []
            for j, dim_x in enumerate(chunked_dim_x):
                self.logger.debug(f"\tLiDAR chunk {[i, j]}")

                # Define the region to tile
                chunk_region_to_tile = self._define_chunk_region(
                    region_to_rasterise=region_to_rasterise,
                    dim_x=dim_x,
                    dim_y=dim_y,
                    radius=raster_options["radius"],
                )

                # Load in files into tiles
                chunk_lidar_files = select_lidar_files(
                    tile_index_extents=tile_index_extents,
                    tile_index_name_column=tile_index_name_column,
                    chunk_region_to_tile=chunk_region_to_tile,
                    lidar_files_map=lidar_files_map,
                )

                # Return empty if no files
                chunk_output_mask = output_mask.sel(x=dim_x, y=dim_y).values
                if len(chunk_lidar_files) == 0 or not chunk_output_mask.any():
                    self.logger.debug(
                        "\t\tReturning empty tile as no LiDAR or out of ROI"
                    )
                    delayed_chunked_x.append(
                        dask.array.full(
                            shape=(len(dim_y), len(dim_x)),
                            fill_value=numpy.nan,
                            dtype=raster_options["raster_type"],
                        )
                    )
                    continue

                # Get point cloud
                chunk_points = delayed_load_tiles_in_chunk(
                    lidar_files=chunk_lidar_files,
                    source_crs=source_crs,
                    chunk_region_to_tile=chunk_region_to_tile,
                    crs=raster_options["crs"],
                    lidar_classifications_to_keep=raster_options[
                        "lidar_classifications_to_keep"
                    ],
                )
                # Rasterise tiles
                delayed_chunked_x.append(
                    dask.array.from_delayed(
                        delayed_elevation_over_chunk(
                            dim_x=dim_x,
                            dim_y=dim_y,
                            tile_points=chunk_points,
                            options=raster_options,
                            output_mask=chunk_output_mask,
                        ),
                        shape=(len(dim_y), len(dim_x)),
                        dtype=raster_options["raster_type"],
                    )
                )
            delayed_chunked_matrix.append(delayed_chunked_x)

        # Combine chunks into a dataset
        elevation = dask.array.block(delayed_chunked_matrix)
        mask = ~output_mask
        self._dem["z"] = self._dem.z.where(mask, elevation)

        dataset_mapping = self.metadata["instructions"]["dataset_mapping"]["lidar"]
        mask = ~(output_mask & self._dem.z.notnull())
        self._dem["lidar_source"] = self._dem.lidar_source.where(
            mask, dataset_mapping[lidar_name]
        )
        self._dem["data_source"] = self._dem.data_source.where(
            mask,
            self.SOURCE_CLASSIFICATION["LiDAR"],
        )
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)
        return True

    def _add_lidar_no_chunking(
        self,
        lidar_dataset_info: dict,
        options: dict,
    ) -> xarray.Dataset:
        """Create a 'raw' DEM from a single LiDAR file with no chunking."""

        assert self.chunk_size is None, "chunk_size should not be defined"

        # Note only support for a single LiDAR file without tile information
        lidar_name = lidar_dataset_info["name"]
        lidar_file = lidar_dataset_info["file_paths"][0]
        source_crs = lidar_dataset_info["crs"]
        self.logger.info(f"On LiDAR tile 1 of 1: {lidar_file}")

        # Define the region to rasterise
        region_to_rasterise = (
            self.catchment_geometry.land_and_foreshore
            if self.drop_offshore_lidar[lidar_name]
            else self.catchment_geometry.catchment
        )

        if region_to_rasterise.area.sum() == 0:
            self.logger.info(
                f"No area to the region to rasterise, so do not try add {lidar_name}"
            )
            return False
        roi_mask = clip_mask(self._dem.z, region_to_rasterise.geometry, chunk_size=None)
        no_values_mask = self._dem.z.isnull()
        output_mask = (no_values_mask & roi_mask).load()
        if not output_mask.any():
            self.logger.info(
                f"No missing values within the region to rasterise, so skip {lidar_name}"
            )
            return False

        region_points = load_tiles_in_chunk(
            lidar_files=[lidar_file],
            source_crs=source_crs,
            chunk_region_to_tile=region_to_rasterise,
            crs=options["crs"],
            lidar_classifications_to_keep=options["lidar_classifications_to_keep"],
        )
        if len(region_points) == 0:
            self.logger.info(
                f"No LiDAR points remain after filtering {lidar_file}; skipping dataset."
            )
            return False

        # Create elevation raster
        raster_values = self._elevation_over_tile(
            dim_x=self._dem.x,
            dim_y=self._dem.y,
            tile_points=region_points,
            options=options,
            output_mask=output_mask.values,
        )
        elevation = raster_values.reshape((len(self._dem.y), len(self._dem.x)))

        # Add data to existing DEM
        mask = ~output_mask
        self._dem["z"] = self._dem.z.where(mask, elevation)

        dataset_mapping = self.metadata["instructions"]["dataset_mapping"]["lidar"]
        mask = ~(output_mask & self._dem.z.notnull())
        self._dem["lidar_source"] = self._dem.lidar_source.where(
            mask, dataset_mapping[lidar_name]
        )
        self._dem["data_source"] = self._dem.data_source.where(
            mask,
            self.SOURCE_CLASSIFICATION["LiDAR"],
        )
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)
        return True

    def _elevation_over_tile(
        self,
        dim_x: numpy.ndarray,
        dim_y: numpy.ndarray,
        tile_points: numpy.ndarray,
        options: dict,
        output_mask: numpy.ndarray | None = None,
    ):
        """Rasterise all points within a tile to give elevation. Does not require a tile
        index file. Points must already be filtered to the desired classifications."""

        if len(tile_points) == 0:
            self.logger.warning(
                "In RawDem._elevation_over_tile the tile has no data and is being "
                "ignored."
            )
            return
        xy_out = _grid_query_coordinates(dim_x, dim_y, output_mask)

        # Perform the specified rasterisation over the grid locations
        z_flat = elevation_from_points(
            point_cloud=tile_points,
            xy_out=xy_out,
            options=options,
        )
        grid_z = _scatter_grid_results(z_flat, dim_x, dim_y, output_mask)

        return grid_z

    def _create_data_set(
        self,
        x: numpy.ndarray,
        y: numpy.ndarray,
        elevations: dict,
        metadata: dict,
    ) -> xarray.Dataset:
        """A function to create a new dataset from x, y and z arrays.

        Parameters
        ----------

            x
                X coordinates of the dataset.
            y
                Y coordinates of the dataset.
            elevations
                A dictionary of elevations over the x, and y coordiantes.Keyed
                by the dataset name.
            metadata
                Used to pull out the dataset mapping for creating the
                lidar_source layer
        """

        # Cycle over each elevation dataset populating a DEM - merge after
        dems = []
        dataset_mapping = metadata["instructions"]["dataset_mapping"]["lidar"]
        for dataset_name, z in elevations.items():
            # Set NaN where not z values so merging occurs correctly
            z_values_mask = dask.array.notnull(z)

            # Create source variable - assume all values are defined from LiDAR
            data_source = dask.array.where(
                z_values_mask,
                self.SOURCE_CLASSIFICATION["LiDAR"],
                numpy.nan,
            )

            # Create LiDAR id variable - name and value info in the metadata
            lidar_source = dask.array.where(
                z_values_mask,
                dataset_mapping[dataset_name],
                numpy.nan,
            )

            dem = xarray.Dataset(
                data_vars=dict(
                    z=(
                        ["y", "x"],
                        z,
                        {
                            "units": "m",
                            "long_name": "ground elevation",
                            "vertical_datum": "EPSG:"
                            f"{self.catchment_geometry.crs['vertical']}",
                        },
                    ),
                    data_source=(
                        ["y", "x"],
                        data_source,
                        {
                            "units": "",
                            "long_name": "source data classification",
                            "mapping": f"{self.SOURCE_CLASSIFICATION}",
                        },
                    ),
                    lidar_source=(
                        ["y", "x"],
                        lidar_source,
                        {
                            "units": "",
                            "long_name": "source lidar ID",
                            "mapping": f"{dataset_mapping}",
                        },
                    ),
                ),
                coords=dict(x=(["x"], x), y=(["y"], y)),
                attrs={
                    "title": "Geofabric representing elevation and roughness",
                    "source": f"{metadata['library_name']} version "
                    f"{metadata['library_version']}",
                    "description": f"{metadata['library_name']}:"
                    f"{metadata['class_name']} resolution "
                    f"{self.catchment_geometry.resolution}",
                    "history": f"{metadata['utc_time']}:"
                    f"{metadata['library_name']}:{metadata['class_name']} "
                    f"version {metadata['library_version']} "
                    f"resolution {self.catchment_geometry.resolution};",
                    "geofabrics_instructions": f"{metadata['instructions']}",
                },
            )
            # ensure the expected CF conventions are followed
            self._write_netcdf_conventions_in_place(dem, self.catchment_geometry.crs)
            dems.append(dem)

        if len(dems) == 1:
            dem = dems[0]
        else:
            dem = rioxarray.merge.merge_datasets(dems, method="first")

        # After merging LiDAR datasets set remaining NaN to no data/LiDAR
        # data_source: set areas with no values to No Data
        dem["data_source"] = dem.data_source.where(
            dem.data_source.notnull(),
            self.SOURCE_CLASSIFICATION["no data"],
        )

        # lidar_source: Set areas with no LiDAR to "No LiDAR"
        dem["lidar_source"] = dem.lidar_source.where(
            dem.lidar_source.notnull(),
            dataset_mapping["no LiDAR"],
        )

        return dem

    def _create_empty_data_set(
        self,
        x: numpy.ndarray,
        y: numpy.ndarray,
        raster_type: str,
        metadata: dict,
    ) -> xarray.Dataset:
        """A function to create a new but empty dataset from x, y arrays.

        Parameters
        ----------

            x
                X coordinates of the dataset.
            y
                Y coordinates of the dataset.
            elevations
                A dictionary of elevations over the x, and y coordiantes.Keyed
                by the dataset name.
            metadata
                Used to pull out the dataset mapping for creating the
                lidar_source layer
        """

        # Create the empty layers - z, data_source, lidar_source
        # Set NaN where not z values so merging occurs correctly
        z = dask.array.full(
            fill_value=numpy.nan,
            shape=(len(y), len(x)),
            dtype=raster_type,
            chunks={"x": self.chunk_size, "y": self.chunk_size},
        )

        # Create source variable - assume all values are defined from LiDAR
        data_source = dask.array.full(
            fill_value=self.SOURCE_CLASSIFICATION["no data"],
            shape=(len(y), len(x)),
            dtype=raster_type,
            chunks={"x": self.chunk_size, "y": self.chunk_size},
        )

        # Create LiDAR id variable - name and value info in the metadata
        lidar_source = dask.array.full(
            fill_value=self.SOURCE_CLASSIFICATION["no data"],
            shape=(len(y), len(x)),
            dtype=raster_type,
            chunks={"x": self.chunk_size, "y": self.chunk_size},
        )
        lidar_mapping_dict = {"no LiDAR": self.SOURCE_CLASSIFICATION["no data"]}
        dem = xarray.Dataset(
            data_vars=dict(
                z=(
                    ["y", "x"],
                    z,
                    {
                        "units": "m",
                        "long_name": "ground elevation",
                        "vertical_datum": "EPSG:"
                        f"{self.catchment_geometry.crs['vertical']}",
                    },
                ),
                data_source=(
                    ["y", "x"],
                    data_source,
                    {
                        "units": "",
                        "long_name": "source data classification",
                        "mapping": f"{self.SOURCE_CLASSIFICATION}",
                    },
                ),
                lidar_source=(
                    ["y", "x"],
                    lidar_source,
                    {
                        "units": "",
                        "long_name": "source lidar ID",
                        "mapping": f"{lidar_mapping_dict}",
                    },
                ),
            ),
            coords=dict(x=(["x"], x), y=(["y"], y)),
            attrs={
                "title": "Geofabric representing elevation and roughness",
                "source": f"{metadata['library_name']} version "
                f"{metadata['library_version']}",
                "description": f"{metadata['library_name']}:"
                f"{metadata['class_name']} resolution "
                f"{self.catchment_geometry.resolution}",
                "history": f"{metadata['utc_time']}:"
                f"{metadata['library_name']}:{metadata['class_name']} "
                f"version {metadata['library_version']} "
                f"resolution {self.catchment_geometry.resolution};",
                "geofabrics_instructions": f"{metadata['instructions']}",
            },
        )
        # ensure the expected CF conventions are followed
        self._write_netcdf_conventions_in_place(dem, self.catchment_geometry.crs)
        dem = dem.chunk(chunks={"x": self.chunk_size, "y": self.chunk_size})

        return dem


def _patch_axis_window(axis, query):
    """Include the original linear interpolation neighbours around a query range."""
    ascending = axis[0] < axis[-1]
    ordered = axis if ascending else axis[::-1]
    start = max(0, numpy.searchsorted(ordered, query.min(), side="left") - 1)
    stop = min(len(axis), numpy.searchsorted(ordered, query.max(), side="right") + 1)
    return (
        slice(start, stop) if ascending else slice(len(axis) - stop, len(axis) - start)
    )


def _interpolate_patch_window(
    patch_path, crs, geometry, source_x, source_y, target_x, target_y, selected
):
    """Read, clip and interpolate only the source window needed by selected cells."""
    result = numpy.full(selected.shape, numpy.nan, dtype=numpy.float64)
    rows, columns = numpy.nonzero(selected)
    query_x = target_x[columns]
    query_y = target_y[rows]
    with rioxarray.rioxarray.open_rasterio(
        patch_path, masked=True, chunks=None
    ) as source:
        window = source.squeeze("band", drop=True).rio.write_crs(crs)
        window = window.sel(
            x=slice(source_x[0], source_x[-1]),
            y=slice(source_y[0], source_y[-1]),
        )
        values = window.where(clip_mask(window, geometry, None)).values
    interpolator = scipy.interpolate.RegularGridInterpolator(
        (source_y, source_x),
        values,
        bounds_error=False,
        fill_value=numpy.nan,
        method="linear",
    )
    result[rows, columns] = interpolator(numpy.column_stack((query_y, query_x)))
    return result


def _interpolate_patch_gaps(
    patch_path, patch, target, eligible_mask, geometry, crs, chunk_size
):
    """Build bounded source-read tasks for target chunks containing eligible gaps."""
    source_x = patch.x.values
    source_y = patch.y.values
    target_x = target.x.values
    target_y = target.y.values
    mask = eligible_mask.values
    min_x, max_x = source_x.min(), source_x.max()
    min_y, max_y = source_y.min(), source_y.max()
    delayed_geometry = dask.delayed(geometry)
    blocks = []
    for y_start in range(0, len(target_y), chunk_size):
        y = target_y[y_start : y_start + chunk_size]
        row = []
        for x_start in range(0, len(target_x), chunk_size):
            x = target_x[x_start : x_start + chunk_size]
            selected = mask[
                y_start : y_start + len(y), x_start : x_start + len(x)
            ].copy()
            selected &= (
                (y[:, None] >= min_y)
                & (y[:, None] <= max_y)
                & (x[None, :] >= min_x)
                & (x[None, :] <= max_x)
            )
            if selected.any():
                indices_y, indices_x = numpy.nonzero(selected)
                source_x_slice = _patch_axis_window(source_x, x[indices_x])
                source_y_slice = _patch_axis_window(source_y, y[indices_y])
                task = dask.delayed(_interpolate_patch_window)(
                    patch_path,
                    crs,
                    delayed_geometry,
                    source_x[source_x_slice],
                    source_y[source_y_slice],
                    x,
                    y,
                    selected,
                )
                block = dask.array.from_delayed(task, shape=selected.shape, dtype=float)
            else:
                block = dask.array.full(selected.shape, numpy.nan, dtype=float)
            row.append(block)
        blocks.append(row)
    return dask.array.block(blocks)


class PatchDem(LidarBase):
    """A class to manage the addition of a DEM to the foreground or background
    of a preexisting DEM.

    Parameters
    ----------

    patch_on_top
        If True only patch the DEM values on top of the initial DEM. If False
        patch only where values are NaN.
    drop_patch_offshore
        If True only keep patch values on land and the foreshore.
    elevation_range
        Optitionally specify a range of valid elevations. Any LiDAR points with
        elevations outside this range will be filtered out.
    initial_dem_path
        The DEM to patch the other DEM on top / only where values are NaN.
    buffer_cells - the number of empty cells to keep around LiDAR cells for
        interpolation after the coarse DEM added to ensure a smooth boundary.
    chunk_size
        The chunk size in pixels for parallel/staged processing
    """

    def __init__(
        self,
        catchment_geometry: geometry.CatchmentGeometry,
        patch_on_top: bool,
        drop_patch_offshore: bool,
        zero_positive_foreshore: bool,
        buffer_cells: int,
        initial_dem_path: str | pathlib.Path,
        elevation_range: list | None = None,
        chunk_size: int | None = None,
    ):
        """Setup base DEM to add future tiles too"""

        super(PatchDem, self).__init__(
            catchment_geometry=catchment_geometry,
            chunk_size=chunk_size,
            elevation_range=elevation_range,
        )
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        self.drop_patch_offshore = drop_patch_offshore
        self.zero_positive_foreshore = zero_positive_foreshore
        self.patch_on_top = patch_on_top
        self.buffer_cells = buffer_cells
        # Read in the DEM raster
        initial_dem = rioxarray.rioxarray.open_rasterio(
            pathlib.Path(initial_dem_path),
            masked=True,
            parse_coordinates=True,
            chunks=True,
        ).squeeze(
            "band", drop=True
        )  # remove band coordinate added by rasterio.open()
        self._write_netcdf_conventions_in_place(initial_dem, catchment_geometry.crs)
        if not self._check_resolution(initial_dem):
            raise ValueError(
                "The specified resolution does not match the "
                f"{initial_dem_path} resolution."
            )
        self._dem = initial_dem

    def add_patch(self, patch_path: pathlib.Path, label: str, layer: str):
        """Check if gaps in DEM on land, if so iterate through coarse DEMs
        adding missing detail.

        Note the Coarse DEM values are only applied on land and not
        in the ocean.

        Parameters
        ----------

            patch_path - patch file path to try add
            label - either "coarse DEM" or "patch". Defines the data_source
            layer - either 'z' or 'zo' and the layer to set the patch on
        """

        if layer not in self._dem.keys():
            self.logger.error(
                f"Invalid 'layer' option {layer}. Valid layers include "
                f"{self._dem.keys()} excluding the 'data_source' and "
                "lidar_source' layers."
            )
            raise ValueError

        # Check for overlap with the Coarse DEM
        patch = rioxarray.rioxarray.open_rasterio(
            patch_path,
            masked=True,
            chunks=True,
        ).squeeze("band", drop=True)
        patch.rio.write_crs(self.catchment_geometry.crs["horizontal"], inplace=True)
        patch_resolution = patch.rio.resolution()
        patch_resolution = max(abs(patch_resolution[0]), abs(patch_resolution[1]))

        # Define region to patch within
        if self.drop_patch_offshore:
            roi = self.catchment_geometry.land_and_foreshore
        else:
            roi = self.catchment_geometry.catchment
        buffered_roi = roi.buffer(patch_resolution)
        try:  # Use try catch as otherwise crash if patch does not overlap roi
            patch = patch.rio.clip_box(*tuple(buffered_roi.total_bounds))
        except (
            rioxarray.exceptions.NoDataInBounds,
            rioxarray.exceptions.OneDimensionalRaster,
        ) as caught_exception:
            self.logger.warning(
                f"Unable to clip patch. Will skip {patch_path}. "
                f"Exception: {caught_exception}."
            )
            return False
        no_values_mask = None
        if not self.patch_on_top:
            patch_bounds = geopandas.GeoDataFrame(
                geometry=[shapely.geometry.box(*patch.rio.bounds())],
                crs=self.catchment_geometry.crs["horizontal"],
            )
            # patch DEM data where there's no LiDAR updating the extents
            no_values_mask = self.no_values_mask & clip_mask(
                self._dem.z, patch_bounds.geometry, self.chunk_size
            )
            no_values_mask.load()
            # Early return if there is nowhere to add patch DEM data
            if not no_values_mask.any():
                return False

        self.logger.info(f"\t\tAdd data from coarse DEM: {patch_path.name}")

        patch = self._resample_raster_to_grid(
            patch_path, patch, buffered_roi.geometry, no_values_mask
        )

        # Ensure clipped in region of interest (catchment, or land & foreshore)
        mask = clip_mask(patch, roi.geometry, self.chunk_size)
        patch = patch.where(mask)
        if self.patch_on_top:
            self._dem[layer] = self._dem.z.where(patch.isnull(), patch)
            mask = patch.isnull()
            self._dem["lidar_source"] = self._dem.lidar_source.where(
                mask,
                self.SOURCE_CLASSIFICATION["no data"],
            )
        else:  # patch on bottom (where NaN)
            self._dem[layer] = self._dem.z.where(~no_values_mask, patch)
            mask = ~(no_values_mask & self._dem.z.notnull())

        # Update the data source layer
        self._dem["data_source"] = self._dem.data_source.where(
            mask,
            self.SOURCE_CLASSIFICATION[label],
        )

        if label == "coarse DEM" and self.zero_positive_foreshore:
            # Ensure Coarse DEM values along the foreshore are less than zero
            foreshore = self.catchment_geometry.foreshore
            if foreshore.area.sum() > 0:
                buffer_radius = self.catchment_geometry.resolution * numpy.sqrt(2)
                buffered_foreshore = (
                    foreshore.buffer(buffer_radius)
                    .to_frame("geometry")
                    .overlay(
                        self.catchment_geometry.full_land,
                        how="difference",
                        keep_geom_type=True,
                    )
                )

                # Clip coarse DEM patch to buffered foreshore
                patch_mask = (
                    self._dem.data_source == self.SOURCE_CLASSIFICATION["coarse DEM"]
                )
                foreshore_mask = clip_mask(
                    self._dem.z, buffered_foreshore.geometry, self.chunk_size
                )
                mask = ~((self._dem.z > 0) & foreshore_mask & patch_mask)

                # Set any positive Coarse DEM foreshore points to zero
                self._dem["data_source"] = self._dem.data_source.where(
                    mask, self.SOURCE_CLASSIFICATION["ocean bathymetry"]
                )
                self._dem["lidar_source"] = self._dem.lidar_source.where(
                    mask,
                    self.SOURCE_CLASSIFICATION["no data"],
                )
                self._dem["z"] = self._dem.z.where(mask, 0)
        return True

    @property
    def no_values_mask(self):
        """No values mask from DEM within land and foreshore region"""
        if self.drop_patch_offshore:
            roi = self.catchment_geometry.land_and_foreshore
        else:
            roi = self.catchment_geometry.catchment

        if roi.area.sum() > 0:
            no_values_mask = (
                self._dem.z.rolling(
                    dim={
                        "x": self.buffer_cells * 2 + 1,
                        "y": self.buffer_cells * 2 + 1,
                    },
                    min_periods=1,
                    center=True,
                )
                .count()
                .isnull()
            )
            no_values_mask &= clip_mask(
                self._dem.z,
                roi.geometry,
                self.chunk_size,
            )
        else:
            no_values_mask = xarray.zeros_like(self._dem.z, dtype=bool)

        return no_values_mask


class RoughnessDem(LidarBase):
    """A class to add a roughness (zo) layer to a hydrologically conditioned DEM.

    The standard deviation and mean height of classified ground-cover points
    are calculated from the LiDAR data and the DEM elevation layer, then used
    to estimate roughness empirically.

    RoughnessDem logic can be controlled by the constructor inputs.

    Parameters
    ----------

    catchment_geometry
        Defines the geometry of the catchment
    hydrological_dem_path
        The path to the hydrologically conditioned DEM.
    interpolation_method
        If not None, interpolate using that method. Valid options are 'linear',
        'nearest', and 'cubic'.
    lidar_interpolation_method
        The interpolation method to apply to LiDAR. Options are: mean, median, IDW.
    """

    def __init__(
        self,
        catchment_geometry: geometry.CatchmentGeometry,
        hydrological_dem_path: str | pathlib.Path,
        temp_folder: pathlib.Path,
        interpolation_method: str,
        default_values: dict,
        drop_offshore_lidar: dict,
        metadata: dict,
        chunk_size: int | None = None,
        elevation_range: list = None,
    ):
        """Setup base DEM to add future tiles too"""

        super(RoughnessDem, self).__init__(
            catchment_geometry=catchment_geometry,
            elevation_range=elevation_range,
            chunk_size=chunk_size,
        )
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        # Load hyrdological DEM.
        hydrological_dem = rioxarray.rioxarray.open_rasterio(
            pathlib.Path(hydrological_dem_path),
            masked=True,
            parse_coordinates=True,
            chunks=True,
        ).squeeze(
            "band", drop=True
        )  # remove band coordinate added by rasterio.open()
        self._write_netcdf_conventions_in_place(
            hydrological_dem, catchment_geometry.crs
        )
        if not self._check_resolution(hydrological_dem):
            raise ValueError(
                "The specified resolution does not match the "
                f"{hydrological_dem_path} resolution."
            )
        # Ensure the resolution of the hydrological DEM matches the input DEM
        assert (
            abs(float(hydrological_dem.x[1] - hydrological_dem.x[0]))
            == self.catchment_geometry.resolution
        ), (
            "The input DEM resolution doesn't match the input resolution. These must "
            "match"
        )

        # Clip to the catchment extents to ensure performance
        catchment = self.catchment_geometry.catchment
        hydrological_dem = hydrological_dem.rio.clip_box(*tuple(catchment.total_bounds))
        mask = clip_mask(hydrological_dem.z, catchment.geometry, self.chunk_size)
        hydrological_dem = hydrological_dem.where(mask)
        # Rerun as otherwise the no data as NaN seems to be lost for the data_source layer
        self._write_netcdf_conventions_in_place(
            hydrological_dem, catchment_geometry.crs
        )

        self.temp_folder = temp_folder
        self.interpolation_method = interpolation_method
        self.default_values = default_values
        self.drop_offshore_lidar = drop_offshore_lidar
        self.metadata = metadata
        self._dem = hydrological_dem

        self.logger.warning("Iniatialising an empty roughness layer.")
        zo = xarray.ones_like(self._dem.z)
        zo = zo.where(False, numpy.nan)
        zo = zo.assign_attrs(long_name="Roughness length")
        zo.rio.write_transform(inplace=True)
        zo.rio.write_nodata(numpy.nan, encoded=True, inplace=True)
        self._dem["zo"] = zo
        # ensure the expected CF conventions are followed
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)
        # update DEM metadata
        history = self._dem.attrs["history"]
        self._dem.attrs["history"] = (
            f"{metadata['utc_time']}:{metadata['library_name']}"
            f":{metadata['class_name']} version {metadata['library_version']} "
            f" resolution {self.catchment_geometry.resolution}; {history}"
        )
        self._dem.attrs["source"] = (
            f"{metadata['library_name']} version {metadata['library_version']}"
        )
        self._dem.attrs["description"] = (
            f"{metadata['library_name']}:{metadata['class_name']} resolution "
            f"{self.catchment_geometry.resolution}"
        )
        self._dem.attrs["geofabrics_instructions"] = f"{metadata['instructions']}"

        # ensure the expected CF conventions are followed
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)

    @property
    def dem(self):
        """Return the interpolated roughness layer with minimum and maximum bounds."""

        # Set roughness where water
        if self.default_values["ocean"] is not None:
            self._dem["zo"] = self._dem.zo.where(
                self._dem.data_source != self.SOURCE_CLASSIFICATION["ocean bathymetry"],
                self.default_values["ocean"],
            )
        if self.default_values["rivers"] is not None:
            self._dem["zo"] = self._dem.zo.where(
                self._dem.data_source != self.SOURCE_CLASSIFICATION["rivers and fans"],
                self.default_values["rivers"],
            )
        if self.default_values["waterways"] is not None:
            self._dem["zo"] = self._dem.zo.where(
                self._dem.data_source != self.SOURCE_CLASSIFICATION["waterways"],
                self.default_values["waterways"],
            )
        if self.default_values["lakes"] is not None:
            self._dem["zo"] = self._dem.zo.where(
                self._dem.data_source != self.SOURCE_CLASSIFICATION["lakes"],
                self.default_values["lakes"],
            )
        # Set roughness where land and no LiDAR or landuse data
        if self.default_values["land"] is not None:
            roi_mask = clip_mask(
                self._dem.zo,
                self.catchment_geometry.land_and_foreshore.geometry,
                self.chunk_size,
            )
            notnull_mask = self._dem.zo.isnull()
            self._dem["zo"] = self._dem.zo.where(
                ~(roi_mask & notnull_mask),
                self.default_values["land"],
            )

        # Ensure the defaults are re-added
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)

        # Interpolate any missing roughness values
        if self.interpolation_method is not None:
            self._dem["zo"] = self._dem.zo.rio.interpolate_na(
                method=self.interpolation_method
            )
            # If any NaN remain apply nearest neighbour interpolation
            if numpy.isnan(self._dem.zo.data).any():
                self._dem["zo"] = self._dem.zo.rio.interpolate_na(method="nearest")

        # Ensure roughness values are bounded by the defaults
        if self.default_values["minimum"] is not None:
            self._dem["zo"] = self._dem.zo.where(
                self._dem.zo > self.default_values["minimum"],
                self.default_values["minimum"],
            )
        if self.default_values["maximum"] is not None:
            self._dem["zo"] = self._dem.zo.where(
                self._dem.zo < self.default_values["maximum"],
                self.default_values["maximum"],
            )

        mask = clip_mask(
            self._dem.z, self.catchment_geometry.catchment.geometry, self.chunk_size
        )
        self._dem = self._dem.where(mask)
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)

        return self._dem

    def add_lidar(
        self,
        lidar_dataset_info: dict,
        lidar_classifications_to_keep: list,
        parameters: dict,
    ) -> bool:
        """Read in all LiDAR files and use the point cloud distribution,
        data_source layer, and hydrologically conditioned elevations to
        estimate the roughness across the DEM.

        Parameters
        ----------

        lidar_dataset_info
            Information for the specified LiDAR input, including its files,
            CRS, and optional tile index.
        lidar_classifications_to_keep
            LiDAR classifications to keep, as integers from 0 to 255. An empty
            list keeps no points. '2' is ground and '9' is water.
            See https://www.asprs.org/wp-content/uploads/2010/12/LAS_1_4_r13.pdf for
            standard list
        parameters
            The roughness equation parameters.

        Returns
        -------
        bool
            Whether the LiDAR data was added successfully.
        """

        # Check valid inputs
        self._check_lidar_classifications(lidar_classifications_to_keep)
        self._check_valid_inputs(lidar_dataset_info=lidar_dataset_info)

        # create dictionary defining raster options
        raster_options = {
            "lidar_classifications_to_keep": lidar_classifications_to_keep,
            "raster_type": geometry.RASTER_TYPE,
            "elevation_range": self.elevation_range,
            "radius": self.catchment_geometry.resolution / numpy.sqrt(2),
            "crs": self.catchment_geometry.crs,
            "parameters": parameters,
        }

        # Calculate roughness from LiDAR
        if self.chunk_size is None:  # If one file it's ok if there is no tile_index
            status = self._add_lidar_no_chunking(
                lidar_dataset_info=lidar_dataset_info,
                options=raster_options,
            )
        else:
            status = self._add_tiled_lidar_chunked(
                lidar_dataset_info=lidar_dataset_info,
                raster_options=raster_options,
            )
        return status

    def add_landuse(self, landuse_polygon: geopandas.GeoDataFrame):
        """Set landuse to roughness values.

        Parameters
        ----------

        landuse_polygon
            GeoDataFrame containing polygons and their roughness values.
        """

        # Set unpaved roads
        for land_category in landuse_polygon["landcover"].unique():
            mask = clip_mask(
                self._dem.z,
                landuse_polygon[landuse_polygon["landcover"] == land_category].geometry,
                self.chunk_size,
            )
            mask &= self._dem.zo.isnull()  # Only set roughness where not set by LiDAR
            roughness_value = landuse_polygon[
                landuse_polygon["landcover"] == land_category
            ]["roughness"].values[0]
            self._dem["zo"] = self._dem.zo.where(~mask, roughness_value)
            self._write_netcdf_conventions_in_place(
                self._dem, self.catchment_geometry.crs
            )

    def add_roads(self, roads_polygon: geopandas.GeoDataFrame):
        """Set roads to paved and unpaved roughness values.

        Parameters
        ----------

        roads_polygon
            GeoDataFrame containing road polygons and their roughness values.
        """

        # Set unpaved roads
        mask = clip_mask(
            self._dem.z,
            roads_polygon[roads_polygon["surface"] == "unpaved"].geometry,
            self.chunk_size,
        )
        self._dem["zo"] = self._dem.zo.where(~mask, self.default_values["unpaved"])
        # Then set paved roads
        mask = clip_mask(
            self._dem.z,
            roads_polygon[roads_polygon["surface"] == "paved"].geometry,
            self.chunk_size,
        )
        self._dem["zo"] = self._dem.zo.where(~mask, self.default_values["paved"])
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)

    def _add_tiled_lidar_chunked(
        self,
        lidar_dataset_info: dict,
        raster_options: dict,
    ) -> bool:
        """Create a roughness layer with estimates where there is LiDAR from a set of
        tiled LiDAR files. Read these in over non-overlapping chunks and then combine.
        """
        # get chunks to tile over
        chunked_dim_x, chunked_dim_y = self._chunks_from_dem(self.chunk_size, self._dem)

        self.logger.info(f"Preparing {[len(chunked_dim_x), len(chunked_dim_y)]} chunks")
        # Pull out the dataset information
        dataset_name = lidar_dataset_info["name"]
        lidar_files = lidar_dataset_info["file_paths"]
        tile_index_file = lidar_dataset_info["tile_index_file"]
        source_crs = lidar_dataset_info["crs"]

        # create a map from tile name to tile file name
        lidar_files_map = {lidar_file.name: lidar_file for lidar_file in lidar_files}

        # Define the region to rasterise
        region_to_rasterise = (
            self.catchment_geometry.land_and_foreshore
            if self.drop_offshore_lidar[dataset_name]
            else self.catchment_geometry.catchment
        )
        if region_to_rasterise.area.sum() == 0:
            self.logger.info(
                f"No area to the region to rasterise, so do not try add {dataset_name}"
            )
            return False

        roi_mask = clip_mask(
            self._dem.z, region_to_rasterise.geometry, chunk_size=self.chunk_size
        )
        no_values_mask = self._dem.zo.isnull()
        output_mask = (no_values_mask & roi_mask).load()
        if not output_mask.any():
            self.logger.info(
                f"No missing values within the region to rasterise, so skip {dataset_name}"
            )
            return False

        # Remove all tiles entirely outside the region to raserise
        (
            tile_index_extents,
            tile_index_name_column,
        ) = self._tile_index_column_name(
            tile_index_file=tile_index_file,
            region_to_rasterise=region_to_rasterise,
        )

        # cycle through chunks - and collect in a delayed array
        self.logger.info(f"Running over dataset {dataset_name}")
        delayed_chunked_matrix = []
        for i, dim_y in enumerate(chunked_dim_y):
            delayed_chunked_x = []
            for j, dim_x in enumerate(chunked_dim_x):
                self.logger.debug(f"\tChunk {[i, j]}")

                # Define the region to tile
                chunk_region_to_tile = self._define_chunk_region(
                    region_to_rasterise=region_to_rasterise,
                    dim_x=dim_x,
                    dim_y=dim_y,
                    radius=raster_options["radius"],
                )

                # Load in files into tiles
                chunk_lidar_files = select_lidar_files(
                    tile_index_extents=tile_index_extents,
                    tile_index_name_column=tile_index_name_column,
                    chunk_region_to_tile=chunk_region_to_tile,
                    lidar_files_map=lidar_files_map,
                )

                # Return empty if no files
                chunk_output_mask = output_mask.sel(x=dim_x, y=dim_y).values
                if len(chunk_lidar_files) == 0 or not chunk_output_mask.any():
                    self.logger.debug(
                        "\t\tReturning empty tile as no LiDAR or out of ROI"
                    )
                    delayed_chunked_x.append(
                        dask.array.full(
                            shape=(len(dim_y), len(dim_x)),
                            fill_value=numpy.nan,
                            dtype=raster_options["raster_type"],
                        )
                    )
                    continue

                chunk_points = delayed_load_tiles_in_chunk(
                    lidar_files=chunk_lidar_files,
                    source_crs=source_crs,
                    chunk_region_to_tile=chunk_region_to_tile,
                    crs=raster_options["crs"],
                    lidar_classifications_to_keep=raster_options[
                        "lidar_classifications_to_keep"
                    ],
                )
                # Rasterise tiles
                xy_ground = self._dem.z.sel(
                    x=dim_x, y=dim_y, method="nearest"
                ).data.flatten()
                delayed_chunked_x.append(
                    dask.array.from_delayed(
                        delayed_roughness_over_chunk(
                            dim_x=dim_x,
                            dim_y=dim_y,
                            tile_points=chunk_points,
                            xy_ground=xy_ground,
                            options=raster_options,
                            output_mask=chunk_output_mask,
                        ),
                        shape=(len(dim_y), len(dim_x)),
                        dtype=geometry.RASTER_TYPE,
                    )
                )
            delayed_chunked_matrix.append(delayed_chunked_x)
        # Combine chunks and add to dataset
        roughness = dask.array.block(delayed_chunked_matrix)
        mask = ~output_mask
        self._dem["zo"] = self._dem.zo.where(mask, roughness)
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)
        return True

    def _add_lidar_no_chunking(
        self,
        lidar_dataset_info: dict,
        options: dict,
    ) -> bool:
        """Create a roughness layer with estimates where there is LiDAR from a single
        LiDAR file with no chunking."""

        # Note only support for a single LiDAR file without tile information
        lidar_name = lidar_dataset_info["name"]
        lidar_file = lidar_dataset_info["file_paths"][0]
        source_crs = lidar_dataset_info["crs"]
        self.logger.info(f"On LiDAR tile 1 of 1: {lidar_file}")

        # Define the region to rasterise
        region_to_rasterise = (
            self.catchment_geometry.land_and_foreshore
            if self.drop_offshore_lidar[lidar_name]
            else self.catchment_geometry.catchment
        )
        # Check if no more data requried
        roi_mask = clip_mask(self._dem.z, region_to_rasterise.geometry, chunk_size=None)
        no_values_mask = self._dem.zo.isnull()
        if region_to_rasterise.area.sum() == 0:
            self.logger.info(
                f"No area to the region to rasterise, so do not try add {lidar_name}"
            )
            return False
        output_mask = (no_values_mask & roi_mask).load()
        if not output_mask.any():
            self.logger.info(
                f"No missing values within the region to rasterise, so skip {lidar_name}"
            )
            return False

        region_points = load_tiles_in_chunk(
            lidar_files=[lidar_file],
            source_crs=source_crs,
            chunk_region_to_tile=region_to_rasterise,
            crs=options["crs"],
            lidar_classifications_to_keep=options["lidar_classifications_to_keep"],
        )
        if len(region_points) == 0:
            self.logger.info(
                f"No LiDAR points remain after filtering {lidar_file}; skipping dataset."
            )
            return False

        # Estimate roughness over the region
        raster_values = self._roughness_over_tile(
            dim_x=self._dem.x.data,
            dim_y=self._dem.y.data,
            tile_points=region_points,
            xy_ground=self._dem.z.data.flatten(),
            options=options,
            output_mask=output_mask.values,
        )
        roughness = raster_values.reshape(
            (len(self._dem.y.data), len(self._dem.x.data))
        )

        # Add to dataset
        mask = ~output_mask
        self._dem["zo"] = self._dem.zo.where(mask, roughness)
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)
        return True

    def _roughness_over_tile(
        self,
        dim_x: numpy.ndarray,
        dim_y: numpy.ndarray,
        xy_ground: numpy.ndarray,
        tile_points: numpy.ndarray,
        options: dict,
        output_mask: numpy.ndarray | None = None,
    ):
        """Rasterise all points within a tile to give roughness. Does not require a tile
        index file. Points must already be filtered to the desired classifications."""

        if len(tile_points) == 0:
            self.logger.warning(
                "In RoughnessDem._roughness_over_tile the tile has no data and is being"
                " ignored."
            )
            return
        xy_out = _grid_query_coordinates(dim_x, dim_y, output_mask)
        if output_mask is not None:
            xy_ground = xy_ground[output_mask.flatten()]

        # Perform roughness estimation within the extents of the tile
        z_flat = roughness_from_points(
            point_cloud=tile_points,
            xy_out=xy_out,
            xy_ground=xy_ground,
            options=options,
        )
        grid_z = _scatter_grid_results(z_flat, dim_x, dim_y, output_mask)

        return grid_z

    def _add_roughness_to_data_set(
        self,
        x: numpy.ndarray,
        y: numpy.ndarray,
        roughnesses: list,
        metadata: dict,
    ) -> xarray.Dataset:
        """A function to add zo to the existing DEM as a new variable.

        Parameters
        ----------

            x
                X coordinates of the dataset.
            y
                Y coordinates of the dataset.
            roughnesses
                A list of roughnesses over the x, and y coordiantes for each dataset.
        """

        self.logger.info(
            "In RoughnessDem._add_roughness_to_data_set creating and "
            "adding the Zo layer to the dataset."
        )

        # Create a DataArray of zo
        zos = []
        for zo_array in roughnesses:
            zo = xarray.DataArray(
                data=zo_array,
                dims=["y", "x"],
                coords=dict(x=(["x"], x), y=(["y"], y)),
                attrs=dict(
                    long_name="ground roughness",
                    units="",
                ),
            )
            zo.rio.write_crs(self.catchment_geometry.crs["horizontal"], inplace=True)
            zo.rio.write_transform(inplace=True)
            zo.rio.write_nodata(numpy.nan, encoded=True, inplace=True)
            zos.append(zo)
        if len(zos) == 1:
            zo = zos[0]
        else:
            zo = rioxarray.merge.merge_arrays(zos, method="first")
        # Resize zo to share the same dimensions at the DEM
        self._dem["zo"] = zo.sel(x=self._dem.x, y=self._dem.y, method="nearest")

        # update metadata
        history = self._dem.attrs["history"]
        self._dem.attrs["history"] = (
            f"{metadata['utc_time']}:{metadata['library_name']}"
            f":{metadata['class_name']} version {metadata['library_version']} "
            f" resolution {self.catchment_geometry.resolution}; {history}"
        )
        self._dem.attrs["source"] = (
            f"{metadata['library_name']} version {metadata['library_version']}"
        )
        self._dem.attrs["description"] = (
            f"{metadata['library_name']}:{metadata['class_name']} resolution "
            f"{self.catchment_geometry.resolution}"
        )
        self._dem.attrs["geofabrics_instructions"] = f"{metadata['instructions']}"

        # ensure the expected CF conventions are followed
        self._write_netcdf_conventions_in_place(self._dem, self.catchment_geometry.crs)


def read_file_with_pdal(
    lidar_file: str | pathlib.Path,
    region_to_tile: geopandas.GeoDataFrame | None,
    crs: dict,
    source_crs: dict | None = None,
    lidar_classifications_to_keep: list[int] | None = None,
):
    """Read a LAS/LAZ tile, reproject it, and optionally crop it with PDAL.

    Parameters
    ----------
    lidar_file
        Path to the LAS/LAZ file.
    region_to_tile
        Optional GeoDataFrame containing the crop geometry. When provided, its
        first row (index ``0``) is used and its CRS must match ``crs``.
    crs
        Target CRS dictionary with ``horizontal`` and ``vertical`` EPSG codes.
    source_crs
        Optional source CRS dictionary with the same keys. If omitted, PDAL
        uses the CRS recorded in the file.
    lidar_classifications_to_keep
        Optional LAS classifications to retain after reprojection and cropping,
        as integers between 0 and 255. An empty list keeps no points; if omitted
        or None, all points are returned. The caller must validate these values.

    Returns
    -------
    pdal.Pipeline
        Executed PDAL pipeline. Point arrays are available on its ``arrays``
        attribute, which may be an empty list when no points survive filtering.
        All point dimensions are retained. DEM and roughness loading instead
        use :func:`load_tiles_in_chunk` for dimension-restricted streaming.

    Notes
    -----
    This eager helper is not called elsewhere within this module. It remains
    available for external callers and as an eager reference in tests.
    """

    pdal_pipeline = _build_lidar_pipeline(
        lidar_file=lidar_file,
        region_to_tile=region_to_tile,
        crs=crs,
        source_crs=source_crs,
        lidar_classifications_to_keep=lidar_classifications_to_keep,
    )
    pdal_pipeline.execute()
    return pdal_pipeline


def _build_lidar_pipeline(
    lidar_file: str | pathlib.Path,
    region_to_tile: geopandas.GeoDataFrame | None,
    crs: dict,
    source_crs: dict | None = None,
    lidar_classifications_to_keep: list[int] | None = None,
) -> pdal.Pipeline:
    """Build an unexecuted LAS/LAZ read, reprojection, crop, and filter pipeline.

    Arguments follow :func:`read_file_with_pdal`; callers choose eager or
    streaming execution and must validate classification values.
    """

    # Define instructions for loading in LiDAR
    pdal_pipeline_instructions = [{"type": "readers.las", "filename": str(lidar_file)}]

    # Specify reprojection - if a source_crs is specified use this to define the
    # 'in_srs'
    if source_crs is None:
        pdal_pipeline_instructions.append(
            {
                "type": "filters.reprojection",
                "out_srs": f"EPSG:{crs['horizontal']}+" f"{crs['vertical']}",
            }
        )
    else:
        pdal_pipeline_instructions.append(
            {
                "type": "filters.reprojection",
                "in_srs": f"EPSG:{source_crs['horizontal']}+"
                f"{source_crs['vertical']}",
                "out_srs": f"EPSG:{crs['horizontal']}+" f"{crs['vertical']}",
            }
        )
    # Add instructions for clip within either the catchment, or the land and foreshore
    if region_to_tile is not None:
        pdal_pipeline_instructions.append(
            {
                "type": "filters.crop",
                "polygon": str(region_to_tile.loc[0].geometry),
            }
        )

    if lidar_classifications_to_keep is not None:
        expression = " || ".join(
            f"Classification == {int(value)}" for value in lidar_classifications_to_keep
        )
        pdal_pipeline_instructions.append(
            {
                "type": "filters.expression",
                "expression": expression or "Classification < 0",
            }
        )

    return pdal.Pipeline(json.dumps(pdal_pipeline_instructions))


def _validate_query_shape(xy_out):
    """Require one pair of coordinates per query."""
    if numpy.shape(xy_out) != (len(xy_out), 2):
        raise ValueError("xy_out must have shape (n, 2)")


def roughness_from_points(
    point_cloud: numpy.ndarray,
    xy_out: numpy.ndarray,
    xy_ground: numpy.ndarray,
    options: dict,
    eps: float = 0,
    leaf_size: int = 10,
) -> numpy.ndarray:
    """Estimate roughness values at query locations from nearby point heights.

    For each query, calculate the mean height above ground and the point-height
    standard deviation within ``options["radius"]``. Return the greater of
    ``std * options["parameters"]["std"]`` and
    ``height * options["parameters"]["mean"]``.

    Parameters
    ----------
    point_cloud
        Structured point array with ``X``, ``Y``, and ``Z`` fields.
    xy_out
        Query coordinates with shape ``(n, 2)``.
    xy_ground
        Ground elevations corresponding to ``xy_out``; must have length ``n``.
    options
        Must contain ``radius``, ``raster_type``, and ``parameters`` with
        ``std`` and ``mean`` scale factors.
    eps
        Approximation tolerance passed to the KD-tree radius query.
    leaf_size
        KD-tree leaf size; affects query performance, not results.

    Returns
    -------
    numpy.ndarray
        Roughness estimates with one value per query. Queries with no nearby
        points are set to NaN. An empty query returns an empty array of
        ``options["raster_type"]``.

    Raises
    ------
    ValueError
        If ``xy_out`` does not have shape ``(n, 2)`` or ``xy_ground`` has a
        different length.

    Notes
    -----
    X/Y coordinates and ``options["radius"]`` must use the same planar
    coordinate units. Z and ground values must use the same vertical units.
    Non-finite point values are not filtered and may propagate to the result.
    Neighbours are queried in batches of up to 10,000 locations to limit
    temporary memory use. For an empty query, the tree is not built and
    ``radius`` and ``eps`` are not validated.
    """

    _validate_query_shape(xy_out)
    if len(xy_out) != len(xy_ground):
        raise ValueError(
            f"xy_out and xy_ground arrays differ in length: {len(xy_out)} vs "
            f"{len(xy_ground)}"
        )
    if len(xy_out) == 0:
        return numpy.empty(0, dtype=options["raster_type"])

    radius = options["radius"]
    xy_in = numpy.empty((len(point_cloud), 2))
    xy_in[:, 0] = point_cloud["X"]
    xy_in[:, 1] = point_cloud["Y"]

    tree = scipy.spatial.KDTree(xy_in, leafsize=leaf_size)  # build the tree
    z_out = numpy.zeros(len(xy_out), dtype=options["raster_type"])

    for start in range(0, len(xy_out), NEIGHBOUR_QUERY_BATCH_SIZE):
        stop = start + NEIGHBOUR_QUERY_BATCH_SIZE
        tree_index_list = tree.query_ball_point(xy_out[start:stop], r=radius, eps=eps)
        for i, (near_indicies, ground) in enumerate(
            zip(tree_index_list, xy_ground[start:stop]), start=start
        ):
            if len(near_indicies) == 0:  # Set NaN if no values in search region
                z_out[i] = numpy.nan
            else:
                height = numpy.mean(point_cloud["Z"][near_indicies]) - ground
                std = numpy.std(point_cloud["Z"][near_indicies])
                parameters = options["parameters"]

                # if building/plantation - set value based on classification
                # Empirical relationship between mean and standard deviation above ground.
                z_out[i] = max(std * parameters["std"], height * parameters["mean"])
        del tree_index_list
    return z_out


def elevation_from_points(
    point_cloud: numpy.ndarray,
    xy_out,
    options: dict,
    eps: float = 0,
    leaf_size: int = 10,
    tree: scipy.spatial.KDTree | None = None,
) -> numpy.ndarray:
    """Estimate elevations from all points within a search radius.

    Parameters
    ----------
    point_cloud
        Structured point array with ``X``, ``Y``, and ``Z`` fields.
    xy_out
        Query coordinates with shape ``(n, 2)``.
    options
        Interpolation options. Must include ``radius``, ``raster_type``, and
        the keys required by the method selected in ``options["method"]``.
    eps
        Approximation tolerance passed to the KD-tree radius query.
    leaf_size
        KD-tree leaf size when building a tree; affects query performance, not results.
    tree
        Optional reusable KD-tree built from the same point coordinates in the
        same order as ``point_cloud``. Neither input may be modified during reuse.

    Returns
    -------
    numpy.ndarray
        One interpolated elevation per query. A query with no points in its
        radius returns NaN. An empty query returns an empty array of
        ``options["raster_type"]``.

    Raises
    ------
    ValueError
        If ``xy_out`` does not have shape ``(n, 2)``.

    Notes
    -----
    X/Y coordinates and ``options["radius"]`` must use the same planar
    coordinate units. Z values are returned in their input vertical units.
    Non-finite point values are not filtered and may propagate.
    Neighbours are queried in batches of up to 10,000 locations to limit
    temporary memory use. For an empty query, the tree is not built and
    ``radius`` and ``eps`` are not validated.
    """

    _validate_query_shape(xy_out)
    if len(xy_out) == 0:
        return numpy.empty(0, dtype=options["raster_type"])

    radius = options["radius"]
    if tree is None:
        xy_in = numpy.empty((len(point_cloud), 2))
        xy_in[:, 0] = point_cloud["X"]
        xy_in[:, 1] = point_cloud["Y"]
        tree = scipy.spatial.KDTree(xy_in, leafsize=leaf_size)
    z_out = numpy.zeros(len(xy_out), dtype=options["raster_type"])

    for start in range(0, len(xy_out), NEIGHBOUR_QUERY_BATCH_SIZE):
        stop = start + NEIGHBOUR_QUERY_BATCH_SIZE
        tree_index_list = tree.query_ball_point(xy_out[start:stop], r=radius, eps=eps)
        for i, (near_indices, point) in enumerate(
            zip(tree_index_list, xy_out[start:stop]), start=start
        ):
            near_points = tree.data[near_indices]
            near_z = point_cloud["Z"][near_indices]

            z_out[i] = point_elevation(
                near_z=near_z,
                near_points=near_points,
                point=point,
                options=options,
            )
        del tree_index_list
    return z_out


def elevation_from_nearest_points(
    point_cloud: numpy.ndarray,
    edge_point_cloud: numpy.ndarray,
    xy_out,
    options: dict,
    eps: float = 0,
    leaf_size: int = 10,
    tree: scipy.spatial.KDTree | None = None,
    edge_tree: scipy.spatial.KDTree | None = None,
) -> numpy.ndarray:
    """Estimate elevations from the nearest points, optionally including edge points.

    Parameters
    ----------
    point_cloud
        Structured array of interpolation points with ``X``, ``Y``, and ``Z``
        fields.
    edge_point_cloud
        Structured array of nearby edge samples with the same fields.
    xy_out
        Query coordinates with shape ``(n, 2)``.
    options
        Must include ``k_nearest_neighbours``, ``use_edge``, ``raster_type``,
        and the keys required by ``options["method"]``.
    eps
        Approximation tolerance passed to each KD-tree query.
    leaf_size
        KD-tree leaf size when building trees; affects query performance, not results.
    tree, edge_tree
        Optional reusable KD-trees built from their corresponding point clouds,
        with identical coordinates and point ordering. The inputs must not be
        modified during reuse.

    Returns
    -------
    numpy.ndarray
        One elevation per query. Returns all NaNs when ``point_cloud`` has
        fewer than ``k_nearest_neighbours`` points, or when ``use_edge`` is
        true and ``edge_point_cloud`` has fewer than that number.

    Notes
    -----
    X/Y coordinates in both point sets and ``xy_out`` must use the same planar
    coordinate units. Z values are returned in their input vertical units.
    The primary ``point_cloud`` is always required; edge points supplement it
    only when ``use_edge`` is true. Thus, for positive
    ``k_nearest_neighbours``, an empty ``point_cloud`` returns all NaNs even
    when edge points are available. Non-finite point values are not filtered.
    """

    if len(point_cloud) == 0 and (options["use_edge"] and len(edge_point_cloud) == 0):
        logger.warning("No points provided. Returning NaN array.")
        z_out = numpy.ones(len(xy_out), dtype=options["raster_type"]) * numpy.nan
        return z_out
    k = options["k_nearest_neighbours"]
    if k > len(point_cloud) or (options["use_edge"] and k > len(edge_point_cloud)):
        logger.warning(
            f"Fewer points than the nearest k to search for provided: k = {k} "
            f"> points {len(point_cloud)} or edge points "
            f"{len(edge_point_cloud)}. Returning NaN array."
        )
        z_out = numpy.ones(len(xy_out), dtype=options["raster_type"]) * numpy.nan
        return z_out
    if tree is None:
        xy_in = numpy.empty((len(point_cloud), 2))
        xy_in[:, 0] = point_cloud["X"]
        xy_in[:, 1] = point_cloud["Y"]
        tree = scipy.spatial.KDTree(xy_in, leafsize=leaf_size)
    tree_distance_list, tree_index_list = tree.query(xy_out, k=k, eps=eps)

    if options["use_edge"]:
        if edge_tree is None:
            xy_in = numpy.empty((len(edge_point_cloud), 2))
            xy_in[:, 0] = edge_point_cloud["X"]
            xy_in[:, 1] = edge_point_cloud["Y"]
            edge_tree = scipy.spatial.KDTree(xy_in, leafsize=leaf_size)
        edge_tree_distance_list, edge_tree_index_list = edge_tree.query(
            xy_out, k=k, eps=eps
        )

    z_out = numpy.zeros(len(xy_out), dtype=options["raster_type"])

    for i, point in enumerate(xy_out):
        near_indices = tree_index_list[i]
        near_z = point_cloud["Z"][near_indices]
        near_points = tree.data[near_indices]
        if options["use_edge"]:
            # Add in the edge values as they are nearby
            edge_near_indices = edge_tree_index_list[i]
            near_z = numpy.concatenate(
                (near_z, edge_point_cloud["Z"][edge_near_indices])
            )
            near_points = numpy.concatenate(
                (near_points, edge_tree.data[edge_near_indices])
            )

        z_out[i] = point_elevation(
            near_z=near_z,
            near_points=near_points,
            point=point,
            options=options,
        )

    return z_out


def point_elevation(
    near_z: numpy.ndarray,
    near_points: numpy.ndarray,
    point: numpy.ndarray,
    options: dict,
) -> float:
    """Estimate one value from a query point's neighbouring samples.

    ``options["method"]`` selects mean, median, IDW, linear, cubic, nearest,
    RBF, minimum, maximum, standard deviation, or count. Interpolation methods
    require matching ``near_points`` and ``near_z`` entries.

    Parameters
    ----------
    near_z
        Z values of the neighbouring samples.
    near_points
        Neighbour coordinates with shape ``(n, 2)``.
    point
        Query coordinate with shape ``(2,)``.
    options
        Method configuration. IDW uses the coordinates and values; griddata
        methods also use ``strict``; RBF uses ``kernel``.

    Returns
    -------
    float
        Scalar estimated value, or NaN when there are no neighbours.

    Notes
    -----
    X/Y coordinates must use the same planar units. Most methods return Z
    values in the input vertical units; ``std`` returns a Z spread and
    ``count`` is intended to return the number of neighbours.
    ROSE TO DEFINE: Confirm handling of non-finite Z values, and whether
    ``count`` is a supported method.
    """

    if len(near_z) == 0:  # Set NaN if no values in search region
        z_out = numpy.nan
    else:
        if options["method"] == "mean":
            z_out = numpy.mean(near_z)
        elif options["method"] == "median":
            z_out = numpy.median(near_z)
        elif options["method"] == "idw":
            z_out = calculate_idw(
                near_points=near_points,
                near_z=near_z,
                point=point,
            )
        elif options["method"] in ["cubic", "nearest", "linear"]:
            z_out = calculate_interpolate_griddata(
                near_points=near_points,
                near_z=near_z,
                point=point,
                strict=options["strict"],
                method=options["method"],
            )
        elif options["method"] == "rbf":
            z_out = calculate_rbf(
                near_points=near_points,
                near_z=near_z,
                point=point,
                kernel=options["kernel"],
            )
        elif options["method"] == "min":
            z_out = numpy.min(near_z)
        elif options["method"] == "max":
            z_out = numpy.max(near_z)
        elif options["method"] == "std":
            z_out = numpy.std(near_z)
        elif options["method"] == "count":
            z_out = len(near_z)
        else:
            assert (
                False
            ), f"An invalid lidar_interpolation_method of '{options['method']}' was"
            " provided"
    return z_out


def calculate_idw(
    near_points: numpy.ndarray,
    near_z: numpy.ndarray,
    point: numpy.ndarray,
    smoothing: float = 0,
    power: int = 2,
):
    """Estimate a value using inverse-distance weighting.

    An exact coordinate match returns that sample's value. Otherwise, each
    value is weighted by the inverse of its smoothed distance raised to
    ``power``.

    Parameters
    ----------
    near_points
        Neighbour coordinates with shape ``(n, 2)``.
    near_z
        Values at ``near_points``; must have length ``n``.
    point
        Query coordinate with shape ``(2,)``.
    smoothing
        Non-negative distance added in quadrature before weighting.
    power
        Exponent applied to the distance weights.

    Returns
    -------
    float
        Weighted estimate in the same units as ``near_z``.

    Notes
    -----
    Coordinates, ``smoothing``, and distances must use the same units.
    TO DEFINE: Confirm the intended units and allowed range for
    ``smoothing`` and ``power``. This function expects at least one finite
    sample; it does not filter non-finite inputs.
    """

    # Near points will be ordered by proximinty. Close to far.
    distance_vectors = point - near_points
    smoothed_distances = numpy.sqrt(((distance_vectors**2).sum(axis=1) + smoothing**2))
    if smoothed_distances.min() == 0:  # in the case of an exact match
        idw = near_z[smoothed_distances.argmin()]
    else:
        idw = (near_z / (smoothed_distances**power)).sum(axis=0) / (
            1 / (smoothed_distances**power)
        ).sum(axis=0)
    return idw


def calculate_interpolate_griddata(
    near_points: numpy.ndarray,
    near_z: numpy.ndarray,
    point: numpy.ndarray,
    strict: bool,
    method: str,
):
    """Interpolate a query value from nearby points using SciPy ``griddata``.

    With one sample, return its value. With two samples, use inverse-distance
    weighting. With three or more, use the requested ``method``. If the
    interpolation produces NaN, ``strict=False`` falls back to
    inverse-distance weighting.

    Parameters
    ----------
    near_points
        Neighbour coordinates with shape ``(n, 2)``.
    near_z
        Values at ``near_points``; must have length ``n``.
    point
        Query coordinate with shape ``(2,)``.
    strict
        If true, preserve a NaN result; otherwise use the distance-weighted
        fallback when possible.
    method
        SciPy griddata method, typically ``linear``, ``nearest``, or ``cubic``.

    Returns
    -------
    float
        Interpolated value, or NaN if there are no samples or the strict
        interpolation fails.

    Notes
    -----
    All coordinates must use the same planar units. NaN input values are not
    explicitly filtered.
    TO DEFINE: Confirm behavior for non-finite coordinates/values and
    whether the two-point fallback should handle a query exactly on a sample.
    """
    if len(near_z) >= 3:  # There are enough points for a linear interpolation
        try:
            value = scipy.interpolate.griddata(
                points=near_points,
                values=near_z,
                xi=point,
                method=method,
            )[0]
        except (scipy.spatial.QhullError, Exception) as caught_exception:
            logger.warning(
                f"Exception {caught_exception} during "
                "linear interpolation. Set to NaN."
            )
            value = numpy.nan

    elif len(near_z) == 1:
        value = near_z[0]
    elif len(near_z) == 2:
        # take the distance weighted average
        distance_vectors = point - near_points
        distances = numpy.sqrt((distance_vectors**2).sum(axis=1))
        value = (near_z / distances).sum(axis=0) / (1 / distances).sum(axis=0)
    else:
        value = numpy.nan
    if numpy.isnan(value) and len(near_z) > 0 and strict:
        logger.warning(
            "NaN - this will occur if colinear points or outside convex hull"
        )
    elif numpy.isnan(value) and len(near_z) > 0 and not strict:
        logger.warning("Was NaN - will estimate as distance weighted mean")
        distance_vectors = point - near_points
        distances = numpy.sqrt((distance_vectors**2).sum(axis=1))
        value = (near_z / distances).sum(axis=0) / (1 / distances).sum(axis=0)
    return value


def calculate_rbf(
    near_points: numpy.ndarray, near_z: numpy.ndarray, point: numpy.ndarray, kernel: str
):
    """Estimate a query value using SciPy's radial-basis-function interpolator.

    For three or more samples, fit an RBF interpolator using ``kernel``. If
    fitting fails or there are fewer samples, fall back to cubic
    ``griddata`` interpolation (which uses the one- or two-sample behavior
    documented by :func:`calculate_interpolate_griddata`).

    Parameters
    ----------
    near_points
        Neighbour coordinates with shape ``(n, 2)``.
    near_z
        Values at ``near_points``; must have length ``n``.
    point
        Query coordinate with shape ``(2,)``.
    kernel
        Kernel name accepted by SciPy's ``RBFInterpolator``.

    Returns
    -------
    float
        Scalar estimated value in the units of ``near_z``.

    Notes
    -----
    Coordinates must use consistent planar units. Non-finite input values are
    not filtered.
    """
    if len(near_z) >= 3:
        try:
            rbf_function = scipy.interpolate.RBFInterpolator(
                y=near_points,
                d=near_z,
                kernel=kernel,
                smoothing=0,
                neighbors=RBF_CACHE_SIZE,
            )
            value = rbf_function([point]).item()
        except (ValueError, Exception) as caught_exception:
            logger.warning(
                f"Exception {caught_exception} during "
                "RBF interpolation. Apply cubic."
            )
            value = calculate_interpolate_griddata(
                near_points=near_points,
                near_z=near_z,
                point=point,
                strict=True,
                method="cubic",
            )
    else:
        logger.warning(
            "Too many or few points for RBF "
            f"interpolation: {len(near_z)}. "
            "Instead applying cubic interpolation."
        )
        value = calculate_interpolate_griddata(
            near_points=near_points,
            near_z=near_z,
            point=point,
            strict=True,
            method="cubic",
        )
    return value


def select_lidar_files(
    tile_index_extents: geopandas.GeoDataFrame,
    tile_index_name_column: str,
    chunk_region_to_tile: geopandas.GeoDataFrame,
    lidar_files_map: typing.Dict[str, pathlib.Path],
) -> typing.List[pathlib.Path]:
    """Select LiDAR files whose indexed extents intersect a chunk.

    Parameters
    ----------
    tile_index_extents
        GeoDataFrame of tile footprints, including the tile-name column.
    tile_index_name_column
        Column in ``tile_index_extents`` containing each tile's lookup key.
    chunk_region_to_tile
        GeoDataFrame describing the chunk region.
    lidar_files_map
        Mapping from tile-name keys to file paths.

    Returns
    -------
    typing.List[pathlib.Path]
        Paths for intersecting tiles, or an empty list when the chunk region
        is empty.

    Notes
    -----
    Both GeoDataFrames must use the same CRS. This function does not reproject
    either geometry set.
    """
    if chunk_region_to_tile.empty:
        return []
    # clip the tile indices to only include those within the chunk region
    chunk_tile_index_extents = geopandas.sjoin(
        chunk_region_to_tile, tile_index_extents.drop(columns=["index_right"])
    )

    # get the LiDAR file with the tile_index_name
    filtered_lidar_files = [
        lidar_files_map[tile_index_name]
        for tile_index_name in chunk_tile_index_extents[tile_index_name_column]
    ]

    return filtered_lidar_files


def load_tiles_in_chunk(
    lidar_files: typing.List[pathlib.Path],
    source_crs: dict | None,
    chunk_region_to_tile: geopandas.GeoDataFrame | None,
    crs: dict,
    lidar_classifications_to_keep: list[int] | None = None,
):
    """Stream, reproject, and optionally crop LiDAR tiles for a raster chunk.

    Also used for single-file DEM and roughness loading without raster chunking.

    Parameters
    ----------
    lidar_files
        LAS/LAZ paths to read.
    source_crs
        Optional source CRS dictionary with ``horizontal`` and ``vertical``
        EPSG codes. If omitted, each file's embedded CRS is used.
    chunk_region_to_tile
        Optional crop polygon in the target horizontal CRS. When supplied, it
        must contain a row with index ``0``. An empty region reads no files.
    crs
        Target CRS dictionary with ``horizontal`` and ``vertical`` EPSG codes.
    lidar_classifications_to_keep
        Optional LAS classifications to retain before concatenating files, as
        integers between 0 and 255. The caller must validate these values.
        None keeps all points with only ``X``, ``Y``, and ``Z`` dimensions.
        When classifications are supplied, ``Classification`` is also retained
        for PDAL's filter. An empty list keeps no points.

    Returns
    -------
    numpy.ndarray or list
        Structured point array in input-file and streamed-point order, or an
        empty list if no file was read or no points survived filtering.
        A single nonempty batch is returned without copying; multiple batches
        are concatenated once after all PDAL readers have been released.

    Notes
    -----
    PDAL processes at most 100,000 input points per streaming batch, with no
    prefetch. Retained batches are still accumulated for interpolation. This
    bounds PDAL's point-table memory, not the complete output array, and does
    not avoid decoding ordinary LAZ files in full.
    """

    logger.debug(f"Reading all {len(lidar_files)} files in chunk.")

    lidar_points = []
    allowed_dims = ["X", "Y", "Z"]
    if lidar_classifications_to_keep is not None:
        allowed_dims.append("Classification")

    if (
        chunk_region_to_tile is None
        or len(chunk_region_to_tile) > 0
        and chunk_region_to_tile.area.sum() > 0
    ):
        for lidar_file in lidar_files:
            logger.debug(f"Loading in file {lidar_file}")

            pdal_pipeline = _build_lidar_pipeline(
                lidar_file=lidar_file,
                region_to_tile=chunk_region_to_tile,
                source_crs=source_crs,
                crs=crs,
                lidar_classifications_to_keep=lidar_classifications_to_keep,
            )
            batch_count = len(lidar_points)
            try:
                for points in pdal_pipeline.iterator(
                    chunk_size=100_000, prefetch=0, allowed_dims=allowed_dims
                ):
                    if len(points) > 0:
                        lidar_points.append(points)
            finally:
                del pdal_pipeline
            if len(lidar_points) == batch_count:
                logger.debug(f"No LiDAR points remain after filtering {lidar_file}.")
    if len(lidar_points) == 1:
        return lidar_points[0]
    if len(lidar_points) > 1:
        return numpy.concatenate(lidar_points)
    return lidar_points


@dataclass(frozen=True)
class _PreparedFeaturePoints:
    points: numpy.ndarray
    tree: scipy.spatial.KDTree | None


@sizeof.register(_PreparedFeaturePoints)
def _sizeof_prepared_feature_points(prepared: _PreparedFeaturePoints) -> int:
    """Include retained arrays in Dask's estimate, excluding native tree nodes."""
    size = object.__sizeof__(prepared) + sizeof(prepared.points)
    if prepared.tree is not None:
        size += sizeof(prepared.tree)
        size += sum(
            sizeof(array)
            for array in (
                prepared.tree.data,
                prepared.tree.indices,
                prepared.tree.mins,
                prepared.tree.maxes,
            )
        )
    return size


def _prepare_feature_points(points: numpy.ndarray) -> _PreparedFeaturePoints:
    """Build one tree from decoded feature points without changing their order."""
    if len(points) == 0:
        return _PreparedFeaturePoints(points, None)
    xy = numpy.empty((len(points), 2))
    xy[:, 0] = points["X"]
    xy[:, 1] = points["Y"]
    return _PreparedFeaturePoints(points, scipy.spatial.KDTree(xy, leafsize=10))


def _feature_elevation_over_chunk(
    dim_x: numpy.ndarray,
    dim_y: numpy.ndarray,
    prepared_points: _PreparedFeaturePoints,
    options: dict,
    output_mask: numpy.ndarray | None = None,
    prepared_edge_points: _PreparedFeaturePoints | None = None,
) -> numpy.ndarray:
    """Query shared feature trees, retaining the existing radius/nearest semantics.

    The point clouds have already passed through the temporary LAZ round-trip.
    These shared Dask dependencies are scoped to this feature-stage graph, not a
    persistent worker cache. Workers may receive separate copies of the inputs.
    """
    xy_out = _grid_query_coordinates(dim_x, dim_y, output_mask)
    grid_z = numpy.full((len(dim_y), len(dim_x)), numpy.nan)
    if len(xy_out) == 0:
        return grid_z
    points = prepared_points.points
    if "k_nearest_neighbours" in options:
        if options["use_edge"] and prepared_edge_points is None:
            raise ValueError("Edge points are required when use_edge is true")
        edge_points = (
            prepared_edge_points.points if prepared_edge_points is not None else None
        )
        if len(points) == 0 and (edge_points is None or len(edge_points) == 0):
            logger.debug("The latest feature chunk has no data and is being ignored.")
            return grid_z
        z_flat = elevation_from_nearest_points(
            point_cloud=points,
            edge_point_cloud=edge_points,
            xy_out=xy_out,
            options=options,
            tree=prepared_points.tree,
            edge_tree=(
                prepared_edge_points.tree if prepared_edge_points is not None else None
            ),
        )
    else:
        if len(points) == 0:
            logger.debug("The latest feature chunk has no data and is being ignored.")
            return grid_z
        z_flat = elevation_from_points(
            point_cloud=points,
            xy_out=xy_out,
            options=options,
            tree=prepared_points.tree,
        )
    return _scatter_grid_results(z_flat, dim_x, dim_y, output_mask)


def roughness_over_chunk(
    dim_x: numpy.ndarray,
    dim_y: numpy.ndarray,
    tile_points: numpy.ndarray,
    xy_ground: numpy.ndarray,
    options: dict,
    output_mask: numpy.ndarray | None = None,
) -> numpy.ndarray:
    """Calculate a roughness raster for one chunk of LiDAR points.

    Parameters
    ----------
    dim_x, dim_y
        One-dimensional raster coordinate arrays; output rows follow
        ``dim_y`` and columns follow ``dim_x``.
    tile_points
        Structured LiDAR points with ``X``, ``Y``, and ``Z`` fields. The
        caller must filter points to the desired classifications.
    xy_ground
        Ground elevation for each output grid cell, flattened in the same
        order as the meshgrid of ``dim_x`` and ``dim_y``.
    options
        Roughness options, including optional ``elevation_range`` and the
        options required by :func:`roughness_from_points`.
    output_mask
        Optional boolean grid selecting cells to calculate. Unselected cells
        are returned as NaN. The complete point cloud remains available.
    Returns
    -------
    numpy.ndarray
        Roughness grid with shape ``(len(dim_y), len(dim_x))``. Returns an
        all-NaN grid when no points remain after filtering.

    Notes
    -----
    Classification filtering was previously performed by this function; callers
    must now supply prefiltered points. Elevation-range filtering remains here.
    Coordinate values and search radii use the units of the horizontal CRS;
    output roughness uses the input elevation units.
    """

    xy_out = _grid_query_coordinates(dim_x, dim_y, output_mask)
    grid_z = numpy.full((len(dim_y), len(dim_x)), numpy.nan)
    if len(xy_out) == 0:
        return grid_z

    # If no points return an array of NaN
    if len(tile_points) == 0:
        logger.debug("The latest chunk has no data and is being ignored.")
        return grid_z
    # optionally filter to within the specified elevation range
    elevation_range = options["elevation_range"]
    if elevation_range is not None:
        tile_points = tile_points[tile_points["Z"] >= elevation_range[0]]
        tile_points = tile_points[tile_points["Z"] <= elevation_range[1]]
    # Check again - if no points return an array of NaN
    if len(tile_points) == 0:
        return grid_z
    if output_mask is not None:
        xy_ground = xy_ground[output_mask.flatten()]
    # Perform the point cloud roughness estimation method over chunk
    z_flat = roughness_from_points(
        point_cloud=tile_points,
        xy_out=xy_out,
        xy_ground=xy_ground,
        options=options,
    )
    grid_z = _scatter_grid_results(z_flat, dim_x, dim_y, output_mask)

    return grid_z


def elevation_over_chunk(
    dim_x: numpy.ndarray,
    dim_y: numpy.ndarray,
    tile_points: numpy.ndarray,
    options: dict,
    output_mask: numpy.ndarray | None = None,
) -> numpy.ndarray:
    """Interpolate LiDAR elevations onto one chunk's raster grid.

    Parameters
    ----------
    dim_x, dim_y
        One-dimensional raster coordinate arrays; output rows follow
        ``dim_y`` and columns follow ``dim_x``.
    tile_points
        Structured point array with ``X``, ``Y``, and ``Z`` fields. The
        caller must filter LiDAR points to the desired classifications.
    options
        Interpolation options, including ``radius`` and ``raster_type``;
        an optional elevation-range filter is also applied.
    output_mask
        Optional boolean grid selecting cells to interpolate. Unselected cells
        are returned as NaN. The complete point cloud remains available.
    Returns
    -------
    numpy.ndarray
        Elevation grid with shape ``(len(dim_y), len(dim_x))``. Cells with no
        in-radius samples, or no samples after filtering, are NaN.

    Notes
    -----
    Classification filtering was previously performed by this function; callers
    must now supply prefiltered LiDAR points. Elevation-range filtering remains here.
    Query coordinates and ``options["radius"]`` use the horizontal CRS units;
    returned elevations use the input Z units. Non-finite points are not
    explicitly filtered.
    """

    xy_out = _grid_query_coordinates(dim_x, dim_y, output_mask)
    grid_z = numpy.full((len(dim_y), len(dim_x)), numpy.nan)
    if len(xy_out) == 0:
        return grid_z

    # If no points return an array of NaN
    if len(tile_points) == 0:
        logger.debug(" The latest chunk has no data and is being ignored.")
        return grid_z
    # optionally filter to within the specified elevation range
    elevation_range = options["elevation_range"]
    if elevation_range is not None:
        tile_points = tile_points[tile_points["Z"] >= elevation_range[0]]
        tile_points = tile_points[tile_points["Z"] <= elevation_range[1]]
    # Check again - if no points return an array of NaN
    if len(tile_points) == 0:
        return grid_z
    # Perform the specified averaging method over the dense DEM within the extents of
    # this point cloud tile
    z_flat = elevation_from_points(
        point_cloud=tile_points, xy_out=xy_out, options=options
    )
    grid_z = _scatter_grid_results(z_flat, dim_x, dim_y, output_mask)

    return grid_z


def elevation_over_chunk_from_nearest(
    dim_x: numpy.ndarray,
    dim_y: numpy.ndarray,
    points: numpy.ndarray,
    edge_points: numpy.ndarray,
    options: dict,
    output_mask: numpy.ndarray | None = None,
) -> numpy.ndarray:
    """Interpolate nearest-point elevations onto one chunk's raster grid.

    Parameters
    ----------
    dim_x, dim_y
        One-dimensional raster coordinate arrays; output rows follow
        ``dim_y`` and columns follow ``dim_x``.
    points
        Structured interpolation points with ``X``, ``Y``, and ``Z`` fields.
    edge_points
        Structured edge samples with the same fields; used when
        ``options["use_edge"]`` is true.
    options
        Nearest-point interpolation options, including
        ``k_nearest_neighbours``, ``use_edge``, and ``raster_type``.
    output_mask
        Optional boolean grid selecting cells to interpolate. Unselected cells
        are returned as NaN. Both complete point sets remain available.

    Returns
    -------
    numpy.ndarray
        Elevation grid with shape ``(len(dim_y), len(dim_x))``. Returns an
        all-NaN grid when both point sets are empty arrays.

    Notes
    -----
    Coordinates in both point sets and the output grid must use the same
    horizontal CRS and units. Z values retain their input vertical units.
    Pass an empty structured array for ``edge_points`` when there are no edge
    samples; ``None`` is not supported when ``points`` is also empty.
    """

    xy_out = _grid_query_coordinates(dim_x, dim_y, output_mask)
    grid_z = numpy.full((len(dim_y), len(dim_x)), numpy.nan)
    if len(xy_out) == 0:
        return grid_z

    # If no points return an array of NaN
    if len(points) == 0 and len(edge_points) == 0:
        logger.debug(" The latest chunk has no data and is being ignored.")
        return grid_z

    # Perform the specified averaging method over the dense DEM within the extents of
    # this point cloud tile
    z_flat = elevation_from_nearest_points(
        point_cloud=points, edge_point_cloud=edge_points, xy_out=xy_out, options=options
    )
    grid_z = _scatter_grid_results(z_flat, dim_x, dim_y, output_mask)

    return grid_z


""" Wrap the `roughness_over_chunk` routine in dask.delayed """
delayed_roughness_over_chunk = dask.delayed(roughness_over_chunk)

""" Wrap the `elevation_over_chunk` routine in dask.delayed """
delayed_elevation_over_chunk = dask.delayed(elevation_over_chunk)

""" Wrap the `elevation_over_chunk` routine in dask.delayed """
delayed_elevation_over_chunk_from_nearest = dask.delayed(
    elevation_over_chunk_from_nearest
)

""" Wrap the `load_tiles_in_chunk` routine in dask.delayed """
delayed_load_tiles_in_chunk = dask.delayed(load_tiles_in_chunk)

delayed_prepare_feature_points = dask.delayed(_prepare_feature_points)
delayed_feature_elevation_over_chunk = dask.delayed(_feature_elevation_over_chunk)
