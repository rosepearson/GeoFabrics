import json
from types import SimpleNamespace
import logging

import dask.array
import geopandas
import numpy
import pytest
import scipy.ndimage
import xarray
from shapely.geometry import Point, box

from geofabrics import dem, geometry


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize(
    "lazy,chunk_size,nodata",
    [
        (False, None, None),
        (True, 3, None),
        (False, 3, "finite"),
        (True, None, "encoded"),
        (True, 3, "nan"),
    ],
)
def test_clip_mask_preserves_clipping_and_metadata(lazy, chunk_size, nodata, invert):
    values = numpy.arange(56, dtype=numpy.float32).reshape(7, 8)
    values[2, 2] = numpy.nan
    data = dask.array.from_array(values, chunks=(3, 3)) if lazy else values
    raster = xarray.DataArray(
        data,
        dims=("y", "x"),
        coords={"x": numpy.arange(8) * 2.5, "y": numpy.arange(6, -1, -1) * 2.5},
        attrs={"long_name": "elevation"},
        name="z",
    ).rio.write_crs(2193)
    if nodata == "finite":
        raster = raster.rio.write_nodata(-9999)
    elif nodata == "encoded":
        raster = raster.rio.write_nodata(-9999, encoded=True)
    elif nodata == "nan":
        raster = raster.rio.write_nodata(numpy.nan)
    if lazy:
        raster = raster.isel(x=slice(None, None, -1), y=slice(None, None, -1))
    raster.x.attrs["custom"] = "retained coordinate metadata"
    original = raster.copy(deep=True)
    region = [box(1.25, 1.25, 16.25, 13.75).difference(box(4, 4, 9, 9))]
    expected = (
        xarray.ones_like(raster, dtype=numpy.float16)
        .compute()
        .rio.clip(region, drop=False, invert=invert)
        .notnull()
    )

    actual = dem.clip_mask(raster, region, chunk_size, invert=invert)

    xarray.testing.assert_identical(actual.compute(), expected)
    xarray.testing.assert_identical(raster, original)
    assert actual.encoding == expected.encoding
    assert actual.rio.crs == expected.rio.crs
    assert actual.rio.transform() == expected.rio.transform()
    assert actual.chunks == (
        None if chunk_size is None else expected.chunk(chunk_size).chunks
    )


@pytest.mark.parametrize("noncontiguous", [False, True])
def test_chunk_mask_snapshots_input(noncontiguous):
    source = numpy.arange(80).reshape(8, 10) % 3 == 0
    view = source[::-1, ::2] if noncontiguous else source
    expected = view.copy()

    actual = dem.chunk_mask(view, 3)
    source[:] = ~source

    numpy.testing.assert_array_equal(actual.compute(), expected)
    assert actual.chunks == ((3, 3, 2), (3, 2) if noncontiguous else (3, 3, 3, 1))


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
@pytest.mark.parametrize("all_missing", [False, True])
@pytest.mark.parametrize("dtype", [numpy.float32, numpy.float64])
@pytest.mark.parametrize("region", [box(-1, -1, 6, 6), box(0.5, 0.5, 4.5, 4.5)])
def test_offshore_edge_points_match_meshgrid(
    lazy, resolution, all_missing, dtype, region
):
    values = (numpy.arange(36, dtype=dtype).reshape(6, 6) / 3) + 0.123456
    values[2, 2] = numpy.nan
    if all_missing:
        values[:] = numpy.nan
    data = dask.array.from_array(values, chunks=(3, 3)) if lazy else values
    raw = xarray.Dataset(
        {"z": (("y", "x"), data)},
        coords={"x": numpy.arange(6), "y": numpy.arange(5, -1, -1)},
    ).rio.write_crs(2193)
    geometry = SimpleNamespace(
        resolution=1,
        crs={"horizontal": 2193},
        foreshore_and_offshore=geopandas.GeoDataFrame(geometry=[region], crs=2193),
    )
    instance = object.__new__(dem.HydrologicallyConditionedDem)
    instance.catchment_geometry = geometry
    instance.chunk_size = 3
    instance._raw_dem = raw
    instance._dem = None
    region = geometry.foreshore_and_offshore.geometry
    mask = (
        xarray.ones_like(raw.z, dtype=numpy.float16)
        .compute()
        .rio.clip(region, drop=False)
        .notnull()
        .where(raw.z.notnull().values, False)
    )
    eroded = scipy.ndimage.binary_erosion(
        mask.data, structure=numpy.ones((3, 3), dtype=bool)
    )
    edge_mask = mask & ~eroded
    edge_dem = raw.z.where(edge_mask)
    if resolution > 1 and not all_missing:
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

    original = raw.copy(deep=True)
    points = instance._resample_foreshore_offshore_edge(resolution)
    numpy.testing.assert_array_equal(points["X"], grid_x[valid])
    numpy.testing.assert_array_equal(points["Y"], grid_y[valid])
    numpy.testing.assert_array_equal(
        points["Z"], edge_dem.values[valid].astype(dem.geometry.RASTER_TYPE)
    )
    if resolution == 1:
        numpy.testing.assert_array_equal(
            instance._sample_foreshore_offshore_edge(), points
        )
    xarray.testing.assert_identical(raw, original)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("dtype", [numpy.float32, numpy.float64])
@pytest.mark.parametrize("bank_heights", ["absent", "mixed", "no_neighbours"])
def test_nearest_polygon_edge_extraction_matches_original(
    tmp_path, monkeypatch, lazy, dtype, bank_heights
):
    values = (numpy.arange(81).reshape(9, 9) / 3 + 0.123456789).astype(dtype)
    values[2, 2] = numpy.nan
    data = dask.array.from_array(values, chunks=(3, 3)) if lazy else values
    raster = xarray.Dataset(
        {
            "z": (("y", "x"), data),
            "data_source": (("y", "x"), numpy.zeros((9, 9), dtype=dtype)),
            "lidar_source": (("y", "x"), numpy.zeros((9, 9), dtype=dtype)),
        },
        coords={"x": numpy.arange(9), "y": numpy.arange(8, -1, -1)},
    ).rio.write_crs(2193)
    catchment = SimpleNamespace(
        resolution=1, crs={"horizontal": 2193, "vertical": 7839}
    )
    elevations = object.__new__(geometry.ElevationPoints)
    elevations.z_label = True
    elevations._polygon = geopandas.GeoDataFrame(geometry=[box(2, 2, 6, 6)], crs=2193)
    elevations._points = geopandas.GeoDataFrame(
        {
            "z": [1.1, 2.2, 3.3, 4.4],
            "width": [0.1 if bank_heights == "no_neighbours" else 20] * 4,
            "geometry": [Point(3, 3), Point(5, 3), Point(3, 5), Point(5, 5)],
        },
        crs=2193,
    )
    if bank_heights != "absent":
        elevations._points["bank_height"] = [5.2, 15.3, numpy.nan, 12.4]

    region = elevations.polygons.dissolve()
    edge_roi = region.buffer(catchment.resolution)
    edge_dem = raster.rio.clip_box(*tuple(edge_roi.total_bounds))
    dem.DemBase._write_netcdf_conventions_in_place(edge_dem, catchment.crs)
    edge_dem["z"] = edge_dem.z.rio.interpolate_na(method="nearest")
    edge_dem = edge_dem.rio.clip(edge_roi, drop=True)
    edge_dem = edge_dem.rio.clip(region.geometry, invert=True, drop=True)
    grid_x, grid_y = numpy.meshgrid(edge_dem.x, edge_dem.y)
    flat_x, flat_y, flat_z = (
        grid_x.flatten(),
        grid_y.flatten(),
        edge_dem.z.values.flatten(),
    )
    valid = ~numpy.isnan(flat_z)
    original_z = flat_z[valid].copy()
    if elevations.bank_heights_exist():
        bank_points = elevations.bank_height_points()
        bank_points = bank_points[~numpy.isnan(bank_points["Z"])]
        estimated = dem.elevation_from_points(
            bank_points,
            numpy.concatenate([[flat_x[valid]], [flat_y[valid]]], axis=0).transpose(),
            {
                "radius": elevations.points["width"].max(),
                "raster_type": geometry.RASTER_TYPE,
                "method": "linear",
                "strict": False,
            },
        )
        lower = flat_z[valid] > estimated
        update_mask = valid.copy()
        update_mask[:] = False
        update_mask[valid] = lower
        flat_z[update_mask] = estimated[lower]
        if bank_heights == "mixed":
            assert lower.any() and (~lower).any()
        else:
            assert numpy.isnan(estimated).all()
    expected = numpy.empty(
        valid.sum(),
        dtype=[
            ("X", geometry.RASTER_TYPE),
            ("Y", geometry.RASTER_TYPE),
            ("Z", geometry.RASTER_TYPE),
        ],
    )
    expected["X"], expected["Y"], expected["Z"] = (
        flat_x[valid],
        flat_y[valid],
        flat_z[valid],
    )
    assert len(expected) > 3
    if bank_heights != "mixed":
        numpy.testing.assert_array_equal(
            expected["Z"], original_z.astype(geometry.RASTER_TYPE)
        )

    original_pipeline = dem.pdal.Pipeline
    observed_edges = []
    use_reference = False

    def capture_pipeline(instructions, *args, **kwargs):
        steps = json.loads(instructions)
        if (
            args
            and isinstance(steps, list)
            and steps[0].get("type") == "writers.las"
            and steps[0]["filename"].endswith("_edge_points.laz")
        ):
            observed_edges.append(args[0][0].copy())
            if use_reference:
                args = ([expected],) + args[1:]
        return original_pipeline(instructions, *args, **kwargs)

    monkeypatch.setattr(dem.pdal, "Pipeline", capture_pipeline)
    results = []
    for label in ("actual", "reference"):
        use_reference = label == "reference"
        cache = tmp_path / label
        cache.mkdir()
        instance = object.__new__(dem.HydrologicallyConditionedDem)
        instance.catchment_geometry = catchment
        instance._raw_dem = None
        instance._dem = raster.copy(deep=True)
        instance.chunk_size = 4
        instance.logger = logging.getLogger(__name__)
        instance.add_points_within_polygon_nearest_chunked(
            elevations=elevations,
            method="idw",
            cache_path=cache,
            label="lakes",
            k_nearest_neighbours=3,
        )
        results.append(instance._dem.compute(scheduler="synchronous"))

    assert observed_edges[0].tobytes() == expected.tobytes()
    xarray.testing.assert_identical(results[0], results[1])
    assert (results[0].data_source == instance.SOURCE_CLASSIFICATION["lakes"]).any()
