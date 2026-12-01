from types import SimpleNamespace

import dask.array
import geopandas
import numpy
import pytest
import xarray
from shapely.geometry import LineString, MultiPolygon, Point, box

from geofabrics import bathymetry_estimation
from geofabrics.bathymetry_estimation import (
    ChannelCharacteristics,
    InterpolateMeasuredElevations,
    node_centred_reach_cross_section,
)


def test_node_centred_cross_sections_use_single_channel_geometry():
    channel = geopandas.GeoDataFrame(
        geometry=[LineString([(0, 0), (2, 0)])], index=[42], crs=2193
    )

    sections = node_centred_reach_cross_section(channel, transect_radius=1)

    assert [list(line.coords) for line in sections.geometry] == [
        [(0, -1), (0, 0), (0, 1)],
        [(2, -1), (2, 0), (2, 1)],
    ]
    assert sections.crs == channel.crs


@pytest.mark.parametrize("count", [0, 2])
def test_node_centred_cross_sections_require_one_geometry(count):
    channel = geopandas.GeoDataFrame(
        geometry=[LineString([(0, 0), (2, 0)])] * count, crs=2193
    )

    with pytest.raises(ValueError):
        node_centred_reach_cross_section(channel, transect_radius=1)


def test_thalweg_centred_spacing_uses_single_thalweg():
    interpolator = object.__new__(InterpolateMeasuredElevations)
    interpolator.thalweg = geopandas.GeoDataFrame(
        geometry=[LineString([(0, 0), (0, 2)])], index=[42], crs=2193
    )
    sections = geopandas.GeoDataFrame(
        geometry=[LineString([(-2, 1), (2, 1)])], crs=2193
    )

    interpolator.thalweg_centred_spacing(2, sections)

    assert sections["Thalweg ratio"].item() == 0.5
    assert [point.x for point in sections["Sections"].item().geoms] == [
        -2,
        -1,
        0,
        1,
        2,
    ]


def test_create_cross_sections_from_single_thalweg():
    interpolator = object.__new__(InterpolateMeasuredElevations)
    interpolator.thalweg = geopandas.GeoDataFrame(
        geometry=[LineString([(0, 0), (0, 4)])], index=[42], crs=2193
    )
    interpolator.riverbanks = geopandas.GeoDataFrame(
        geometry=[
            LineString([(-1, 0), (-1, 4)]),
            LineString([(1, 0), (1, 4)]),
        ],
        crs=2193,
    )
    interpolator.cross_section_spacing = 2
    river_polygon = geopandas.GeoDataFrame(geometry=[box(-1, -1, 1, 5)], crs=2193)

    sections = interpolator.create_cross_sections_from_thalweg(river_polygon)

    assert len(sections) == 3
    assert [list(line.coords) for line in sections.geometry] == [
        [(1, 0), (0, 0), (-1, 0)],
        [(1, 2), (0, 2), (-1, 2)],
        [(1, 4), (0, 4), (-1, 4)],
    ]


@pytest.mark.parametrize("lazy", [False, True])
def test_cross_section_sampling_preserves_values_and_missing_data(lazy):
    ground = numpy.array(
        [[3, 2, 1, 0], [8, numpy.nan, 6, 5], [numpy.nan] * 4], dtype=float
    )
    vegetation = numpy.arange(12, dtype=float).reshape(3, 4) + 10
    if lazy:
        ground = dask.array.from_array(ground, chunks=(2, 2))
        vegetation = dask.array.from_array(vegetation, chunks=(2, 2))
    ground_dem = xarray.Dataset(
        {"z": (("y", "x"), ground)}, coords={"x": [0, 1, 2, 3], "y": [0, 1, 2]}
    )
    vegetation_dem = xarray.Dataset(
        {"z": (("y", "x"), vegetation)},
        coords={"x": [0.2, 1.2, 2.2, 3.2], "y": [0, 1, 2]},
    )
    cross_sections = geopandas.GeoDataFrame(
        {"mid_x": [1, 1, 1], "mid_y": [0, 1, 2], "nx": [1, 1, 1], "ny": [0, 0, 0]}
    )
    sampler = ChannelCharacteristics(ground_dem, vegetation_dem, 1, 1)
    sampler.transect_radius = 2

    result = sampler.sample_cross_sections(cross_sections, min_z_search_radius=1)

    numpy.testing.assert_array_equal(
        numpy.asarray(result["gnd_elevations"]),
        [[3, 2, 1], [8, numpy.nan, 6], [numpy.nan] * 3],
    )
    numpy.testing.assert_array_equal(
        numpy.asarray(result["veg_elevations"]),
        [[10, 11, 12], [14, 15, 16], [18, 19, 20]],
    )
    numpy.testing.assert_array_equal(
        numpy.array([float(value) for value in cross_sections["min_z_centre"]]),
        [2, numpy.nan, numpy.nan],
    )


@pytest.mark.parametrize("section_count", [0, 1, 2])
def test_cross_section_sampling_flattens_each_dem_once(section_count):
    class CountingArray(numpy.ndarray):
        def flatten(self, *args, **kwargs):
            self.flatten_calls += 1
            return super().flatten(*args, **kwargs)

    def make_dem(values):
        data = numpy.asarray(values).view(CountingArray)
        data.flatten_calls = 0
        return SimpleNamespace(
            x=numpy.arange(3),
            y=numpy.arange(2),
            z=SimpleNamespace(data=data),
        )

    ground = make_dem([[1, 2, 3], [4, 5, 6]])
    vegetation = make_dem([[7, 8, 9], [10, 11, 12]])
    sampler = ChannelCharacteristics(ground, vegetation, 1, 1)
    sampler.transect_radius = 2
    sections = (
        geopandas.GeoDataFrame(
            {"mid_x": [1, 1], "mid_y": [0, 1], "nx": [1, 1], "ny": [0, 0]}
        )
        .iloc[:section_count]
        .copy()
    )

    sampler.sample_cross_sections(sections, min_z_search_radius=1)

    assert ground.z.data.flatten_calls == min(section_count, 1)
    assert vegetation.z.data.flatten_calls == min(section_count, 1)


def test_river_polygon_is_buffered_once_for_all_cross_sections(monkeypatch):
    sampler = ChannelCharacteristics(None, None, 2, 1)
    sections = geopandas.GeoDataFrame(
        {
            "mid_x": [0, 0, 0, 0],
            "mid_y": [0, 1, 5, 0.5],
            "nx": [1, 1, 1, 1],
            "ny": [0, 0, 0, 0],
            "first_bank_i": [0, 0, 0, 0],
            "last_bank_i": [2, 2, 2, 2],
        },
        geometry=[
            LineString([(-5, 0), (5, 0)]),
            LineString([(-5, 1), (5, 1)]),
            LineString([(-5, 5), (5, 5)]),
            LineString([(-5, 0.5), (0, 0.5)]),
        ],
        crs=2193,
    )
    polygon = geopandas.GeoDataFrame(
        geometry=[MultiPolygon([box(-3, -1, -1, 2), box(1, -1, 3, 2)])],
        crs=2193,
    )
    monkeypatch.setattr(
        bathymetry_estimation,
        "node_centred_reach_cross_section",
        lambda **kwargs: sections,
    )
    monkeypatch.setattr(sampler, "sample_cross_sections", lambda **kwargs: None)
    monkeypatch.setattr(
        sampler, "_estimate_water_level_and_slope", lambda **kwargs: None
    )
    monkeypatch.setattr(
        sampler,
        "variable_thresholded_widths_from_centre_within_radius",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(sampler, "_create_flat_water_polygon", lambda **kwargs: polygon)
    monkeypatch.setattr(sampler, "_smooth_widths_and_thresholds", lambda **kwargs: None)
    original_buffer = geopandas.GeoDataFrame.buffer
    buffer_calls = []

    def record_buffer(frame, *args, **kwargs):
        if frame is polygon:
            buffer_calls.append(args[0])
        return original_buffer(frame, *args, **kwargs)

    monkeypatch.setattr(geopandas.GeoDataFrame, "buffer", record_buffer)
    result, _ = sampler.estimate_width_and_slope(
        aligned_channel=None,
        threshold=1,
        max_threshold=2,
        cross_section_radius=2,
        search_radius=1,
        min_channel_width=1,
    )

    assert buffer_calls == [0.1]
    assert result["river_polygon_midpoint"].iloc[0].equals_exact(Point(-2, 0), 1e-12)
    assert result["river_polygon_midpoint"].iloc[1].equals_exact(Point(-2, 1), 1e-12)
    assert result["river_polygon_midpoint"].iloc[2].is_empty
    assert result["river_polygon_midpoint"].iloc[3].equals_exact(Point(-2, 0.5), 1e-12)
