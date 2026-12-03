from types import SimpleNamespace
import logging

import dask.array
import geopandas
import numpy
import pytest
import scipy.ndimage
import xarray
from shapely.geometry import box

from geofabrics import dem


@pytest.mark.parametrize(
    "mask",
    [
        [[False, False, False], [False, False, False]],
        [[True, True, True], [True, True, True]],
        [[False, True, True], [True, False, True]],
    ],
)
def test_masked_coordinates_match_meshgrid_order(mask):
    x = xarray.DataArray([12.5, 10.5, 8.5], dims="x")
    y = xarray.DataArray([100.5, 97.5], dims="y")
    mask = numpy.asarray(mask)
    grid_x, grid_y = numpy.meshgrid(x, y)

    result_x, result_y = dem._masked_grid_coordinates(x, y, mask)

    numpy.testing.assert_array_equal(result_x, grid_x[mask])
    numpy.testing.assert_array_equal(result_y, grid_y[mask])


@pytest.mark.parametrize("set_foreshore", [False, True])
def test_coarse_dem_points_match_meshgrid(set_foreshore):
    values = numpy.array(
        [[1, 2, numpy.nan, -1], [4, -2, 6, 7], [8, 9, 10, 11]], dtype=float
    )
    raster = xarray.DataArray(
        values,
        dims=("y", "x"),
        coords={"x": [0, 1, 2, 3], "y": [2, 1, 0]},
    ).rio.write_crs(2193)
    instance = object.__new__(dem.CoarseDem)
    instance._dem = raster
    instance.logger = logging.getLogger(__name__)
    instance.set_foreshore = set_foreshore
    instance._extents = {
        "land": geopandas.GeoDataFrame(geometry=[box(-0.5, -0.5, 1.5, 2.5)], crs=2193),
        "foreshore": geopandas.GeoDataFrame(
            geometry=[box(1.5, -0.5, 3.5, 2.5)], crs=2193
        ),
    }

    expected = []
    for name in ("land", "foreshore"):
        clipped = raster.rio.clip(instance._extents[name].geometry.values, drop=True)
        if name == "foreshore" and set_foreshore:
            clipped = clipped.where(clipped <= 0, 0)
        mask = clipped.notnull().values
        grid_x, grid_y = numpy.meshgrid(clipped.x, clipped.y)
        expected.extend(zip(grid_x[mask], grid_y[mask], clipped.values[mask]))

    points = instance._extract_points(raster)

    numpy.testing.assert_array_equal(
        numpy.column_stack((points["X"], points["Y"], points["Z"])), expected
    )


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("resolution", [1, 2])
def test_offshore_edge_points_match_meshgrid(monkeypatch, lazy, resolution):
    values = numpy.arange(36, dtype=float).reshape(6, 6)
    values[2, 2] = numpy.nan
    data = dask.array.from_array(values, chunks=(3, 3)) if lazy else values
    raw = xarray.Dataset(
        {"z": (("y", "x"), data)},
        coords={"x": numpy.arange(6), "y": numpy.arange(5, -1, -1)},
    ).rio.write_crs(2193)
    geometry = SimpleNamespace(
        resolution=1,
        crs={"horizontal": 2193},
        foreshore_and_offshore=geopandas.GeoDataFrame(
            geometry=[box(-1, -1, 6, 6)], crs=2193
        ),
    )
    instance = object.__new__(dem.HydrologicallyConditionedDem)
    instance.catchment_geometry = geometry
    instance.chunk_size = None
    instance._raw_dem = raw
    instance._dem = None
    monkeypatch.setattr(
        dem,
        "clip_mask",
        lambda arr, geometry, chunk_size: xarray.ones_like(arr, dtype=bool),
    )

    mask = raw.z.notnull()
    eroded = scipy.ndimage.binary_erosion(
        mask.data, structure=numpy.ones((3, 3), dtype=bool)
    )
    edge_mask = mask & ~eroded
    edge_dem = raw.z.where(edge_mask)
    if resolution > 1:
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
        edge_geometry = instance._extents_from_mask(
            mask=edge_mask.values, transform=edge_mask.rio.transform()
        )
        edge_dem = edge_dem.rio.clip(edge_geometry.geometry)
    valid = edge_dem.notnull().values
    grid_x, grid_y = numpy.meshgrid(edge_dem.x, edge_dem.y)

    points = instance._resample_foreshore_offshore_edge(resolution)
    numpy.testing.assert_array_equal(points["X"], grid_x[valid])
    numpy.testing.assert_array_equal(points["Y"], grid_y[valid])
    numpy.testing.assert_array_equal(points["Z"], edge_dem.values[valid])
    if resolution == 1:
        numpy.testing.assert_array_equal(
            instance._sample_foreshore_offshore_edge(), points
        )
