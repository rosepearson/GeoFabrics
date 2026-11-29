from types import SimpleNamespace

import dask.array
import geopandas
import numpy
import pytest
import xarray

from geofabrics.bathymetry_estimation import ChannelCharacteristics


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
