import logging
import pathlib
from types import SimpleNamespace

import dask
import geopandas
import numpy
import pytest
import rasterio
import rioxarray
import scipy.interpolate
import xarray
from rasterio.transform import Affine
from shapely.geometry import box

from geofabrics import dem


def make_patch_case(
    tmp_path,
    *,
    reverse_x=False,
    reverse_y=False,
    buffer_cells=0,
    exact_grid=False,
    scaled=False,
    small_cell=False,
):
    source = numpy.arange(48 * 48, dtype=numpy.float32).reshape(48, 48) / 7
    source[15:17, 15:17] = numpy.nan
    source[13, 15] = numpy.nan
    nodata = -9999 if scaled else numpy.nan
    if scaled:
        source[numpy.isnan(source)] = nodata
    x_origin, x_step = (48, -1) if reverse_x else (0, 1)
    y_origin, y_step = (0, 1) if reverse_y else (48, -1)
    if exact_grid:
        x_origin -= 0.5 * x_step
        y_origin -= 0.5 * y_step
    scale = 0.1 if small_cell else 1
    x_offset, y_offset = (1600000.25, 5200000.15) if small_cell else (0, 0)
    x_origin, x_step = x_origin * scale + x_offset, x_step * scale
    y_origin, y_step = y_origin * scale + y_offset, y_step * scale
    path = tmp_path / "patch.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=48,
        height=48,
        count=1,
        dtype="float32",
        crs="EPSG:2193",
        nodata=nodata,
        transform=Affine(x_step, 0, x_origin, 0, y_step, y_origin),
    ) as output:
        output.write(source, 1)
        if scaled:
            output.scales = (0.25,)
            output.offsets = (11,)

    region = geopandas.GeoDataFrame(
        geometry=[
            box(
                x_offset, y_offset, x_offset + 48 * scale, y_offset + 48 * scale
            ).difference(
                box(
                    x_offset + 20 * scale,
                    y_offset + 20 * scale,
                    x_offset + 28 * scale,
                    y_offset + 28 * scale,
                )
            )
        ],
        crs=2193,
    )
    initial = numpy.full((14, 14), 123, dtype=numpy.float32)
    initial[2:6, 2:6] = numpy.nan
    initial[8:11, 9:12] = numpy.nan
    initial[0, 0] = numpy.nan
    raster = xarray.Dataset(
        {
            "z": (("y", "x"), initial),
            "data_source": (("y", "x"), numpy.ones_like(initial)),
            "lidar_source": (("y", "x"), numpy.ones_like(initial) * 7),
        },
        coords={
            "x": (numpy.arange(14) * 4 - 2) * scale + x_offset,
            "y": (50 - numpy.arange(14) * 4) * scale + y_offset,
        },
    ).rio.write_crs(2193)
    instance = object.__new__(dem.PatchDem)
    instance._dem = raster.chunk({"x": 4, "y": 4})
    instance.catchment_geometry = SimpleNamespace(
        crs={"horizontal": 2193},
        resolution=4 * scale,
        land_and_foreshore=region,
        catchment=region,
    )
    instance.logger = logging.getLogger(__name__)
    instance.chunk_size = 4
    instance.drop_patch_offshore = True
    instance.zero_positive_foreshore = False
    instance.patch_on_top = False
    instance.buffer_cells = buffer_cells
    return instance, path, region


def full_grid_reference(instance, path, region):
    patch = rioxarray.open_rasterio(path, masked=True, chunks=True).squeeze(
        "band", drop=True
    )
    patch.rio.write_crs(2193, inplace=True)
    buffered = region.buffer(max(map(abs, patch.rio.resolution())))
    patch = patch.rio.clip_box(*buffered.total_bounds)
    patch = patch.where(dem.clip_mask(patch, buffered.geometry, instance.chunk_size))
    if instance.chunk_size is None:
        result = patch.interp(x=instance._dem.x, y=instance._dem.y, method="linear")
    else:
        interpolator = scipy.interpolate.RegularGridInterpolator(
            (patch.y.values, patch.x.values),
            patch.values,
            bounds_error=False,
            fill_value=numpy.nan,
            method="linear",
        )
        grid_y, grid_x = numpy.meshgrid(
            instance._dem.y.values, instance._dem.x.values, indexing="ij"
        )
        values = interpolator(numpy.stack((grid_y, grid_x), axis=-1))
        result = xarray.DataArray(
            values,
            dims=("y", "x"),
            coords={"x": instance._dem.x, "y": instance._dem.y},
        )
    result.rio.write_crs(2193, inplace=True)
    result.rio.write_transform(inplace=True)
    result.rio.write_nodata(numpy.nan, encoded=True, inplace=True)
    result = result.where(dem.clip_mask(result, region.geometry, instance.chunk_size))
    original = instance._dem.compute()
    if instance.patch_on_top:
        z = original.z.where(result.isnull(), result)
        mask = result.isnull()
        lidar = original.lidar_source.where(mask, -1)
    else:
        bounds = geopandas.GeoSeries([box(*patch.rio.bounds())], crs=2193)
        eligible = instance.no_values_mask & dem.clip_mask(
            original.z, bounds, instance.chunk_size
        )
        z = original.z.where(~eligible, result)
        mask = ~(eligible & z.notnull())
        lidar = original.lidar_source
    source = original.data_source.where(
        mask, dem.DemBase.SOURCE_CLASSIFICATION["patch"]
    )
    return z.compute(), source.compute(), lidar.compute()


@pytest.mark.parametrize(
    "reverse_x,reverse_y,buffer_cells,patch_on_top,exact_grid,scaled,small_cell",
    [
        (False, False, 0, False, False, False, False),
        (True, False, 0, False, False, False, False),
        (False, True, 1, False, False, False, False),
        (True, True, 0, False, False, False, False),
        (False, False, 0, True, False, False, False),
        (False, False, 0, False, True, False, False),
        (True, True, 0, False, True, False, False),
        (False, False, 0, False, False, True, False),
        (False, False, 0, False, False, False, True),
    ],
)
@pytest.mark.parametrize("chunk_size", [4, None])
def test_patch_gridding_matches_full_grid(
    tmp_path,
    reverse_x,
    reverse_y,
    buffer_cells,
    patch_on_top,
    exact_grid,
    scaled,
    small_cell,
    chunk_size,
):
    instance, path, region = make_patch_case(
        tmp_path,
        reverse_x=reverse_x,
        reverse_y=reverse_y,
        buffer_cells=buffer_cells,
        exact_grid=exact_grid,
        scaled=scaled,
        small_cell=small_cell,
    )
    instance.patch_on_top = patch_on_top
    instance.chunk_size = chunk_size
    expected = full_grid_reference(instance, path, region)
    if exact_grid and not reverse_x and not reverse_y and chunk_size is not None:
        assert numpy.isnan(expected[0].values[4, 4])

    with dask.config.set(scheduler="synchronous"):
        assert instance.add_patch(path, label="patch", layer="z")
        actual = instance._dem.compute()

    for name, reference in zip(("z", "data_source", "lidar_source"), expected):
        numpy.testing.assert_array_equal(actual[name].values, reference.values)


def test_aligned_patch_fills_eligible_gap(tmp_path):
    instance, path, _ = make_patch_case(tmp_path)
    with rioxarray.open_rasterio(path, masked=True) as source:
        instance._dem = instance._dem.reindex(x=source.x, y=source.y)
        expected = source.values[0, 5, 5]
    instance.catchment_geometry.resolution = 1
    values = numpy.full((48, 48), 123, dtype=numpy.float32)
    values[5, 5] = numpy.nan
    instance._dem["z"] = xarray.DataArray(
        values, dims=("y", "x"), coords={"y": instance._dem.y, "x": instance._dem.x}
    ).chunk(4)

    with dask.config.set(scheduler="synchronous"):
        assert instance.add_patch(path, label="patch", layer="z")
        actual = instance._dem.z.compute().values

    values[5, 5] = expected
    numpy.testing.assert_array_equal(actual, values)


def test_gap_gridding_interpolates_only_needed_window(tmp_path, monkeypatch):
    instance, path, region = make_patch_case(tmp_path)
    values = numpy.full((14, 14), 123, dtype=numpy.float32)
    values[3, 3] = numpy.nan
    instance._dem["z"] = xarray.DataArray(values, dims=("y", "x")).chunk(4)
    expected = full_grid_reference(instance, path, region)
    real_interpolator = scipy.interpolate.RegularGridInterpolator
    source_shapes = []
    query_counts = []
    read_windows = []
    mask_shapes = []
    backend = rioxarray._io.RasterioArrayWrapper
    real_getitem = backend._getitem
    real_clip_mask = dem.clip_mask

    def record_read(self, key):
        _, window, _, _ = self._get_indexer(key)
        read_windows.append(window)
        return real_getitem(self, key)

    def record_interpolator(points, values, **kwargs):
        source_shapes.append(values.shape)
        interpolator = real_interpolator(points, values, **kwargs)

        def interpolate(points):
            query_counts.append(numpy.asarray(points).reshape(-1, 2).shape[0])
            return interpolator(points)

        return interpolate

    def record_clip_mask(raster, *args, **kwargs):
        mask_shapes.append(raster.shape)
        return real_clip_mask(raster, *args, **kwargs)

    monkeypatch.setattr(
        scipy.interpolate, "RegularGridInterpolator", record_interpolator
    )
    monkeypatch.setattr(backend, "_getitem", record_read)
    monkeypatch.setattr(dem, "clip_mask", record_clip_mask)
    with dask.config.set(scheduler="synchronous"):
        assert instance.add_patch(path, label="patch", layer="z")
        actual = instance._dem.compute()

    for name, reference in zip(("z", "data_source", "lidar_source"), expected):
        numpy.testing.assert_array_equal(actual[name].values, reference.values)
    assert sum(query_counts) == 1
    assert len(source_shapes) == 1
    assert max(source_shapes[0]) < 48
    assert len(read_windows) == 1
    assert all(stop - start < 48 for start, stop in read_windows[0])
    assert all(max(shape) < 48 for shape in mask_shapes)


@pytest.mark.parametrize("branch", ["windowed", "unchunked", "aligned"])
def test_no_eligible_gaps_skips_source_values(tmp_path, monkeypatch, branch):
    instance, path, _ = make_patch_case(tmp_path)
    if branch == "unchunked":
        instance.chunk_size = None
    elif branch == "aligned":
        with rioxarray.open_rasterio(path) as source:
            instance._dem = instance._dem.reindex(x=source.x, y=source.y)
        instance.catchment_geometry.resolution = 1
    instance._dem["z"] = xarray.full_like(instance._dem.z, 123)
    backend = rioxarray._io.RasterioArrayWrapper
    real_clip_mask = dem.clip_mask

    def fail_read(self, key):
        raise AssertionError("Unexpected source raster read")

    def check_mask(arr, *args, **kwargs):
        assert arr.name == "z", "Unexpected source patch mask"
        return real_clip_mask(arr, *args, **kwargs)

    monkeypatch.setattr(backend, "_getitem", fail_read)
    monkeypatch.setattr(dem, "clip_mask", check_mask)
    with dask.config.set(scheduler="synchronous"):
        assert not instance.add_patch(path, label="patch", layer="z")


def test_nonoverlapping_patch_is_skipped(tmp_path, caplog):
    instance, path, _ = make_patch_case(tmp_path)
    instance.catchment_geometry.land_and_foreshore = geopandas.GeoDataFrame(
        geometry=[box(100, 100, 110, 110)], crs=2193
    )
    assert not instance.add_patch(path, label="patch", layer="z")
    assert "Will skip" in caplog.text


@pytest.mark.parametrize(
    "exception",
    [rioxarray.exceptions.NoDataInBounds, rioxarray.exceptions.OneDimensionalRaster],
)
def test_clip_box_expected_errors_skip_patch(tmp_path, monkeypatch, exception, caplog):
    instance, path, _ = make_patch_case(tmp_path)

    def fail_clip(*args, **kwargs):
        raise exception("expected clip failure")

    monkeypatch.setattr(rioxarray.raster_array.RasterArray, "clip_box", fail_clip)
    assert not instance.add_patch(path, label="patch", layer="z")
    assert "expected clip failure" in caplog.text


def test_clip_box_value_error_propagates(tmp_path, monkeypatch):
    instance, path, _ = make_patch_case(tmp_path)

    def fail_clip(*args, **kwargs):
        raise ValueError("invalid bounding box")

    monkeypatch.setattr(rioxarray.raster_array.RasterArray, "clip_box", fail_clip)
    with pytest.raises(ValueError, match="invalid bounding box"):
        instance.add_patch(path, label="patch", layer="z")


def test_full_patch_mask_value_error_propagates(tmp_path, monkeypatch):
    instance, path, _ = make_patch_case(tmp_path)
    instance.patch_on_top = True

    def fail_mask(*args, **kwargs):
        raise ValueError("invalid geometry mask")

    monkeypatch.setattr(dem, "clip_mask", fail_mask)
    with pytest.raises(ValueError, match="invalid geometry mask"):
        instance.add_patch(path, label="patch", layer="z")


def test_windowed_patch_matches_full_grid_for_dense_gaps(tmp_path):
    instance, path, region = make_patch_case(tmp_path)
    instance._dem["z"] = xarray.full_like(instance._dem.z, numpy.nan)
    expected = full_grid_reference(instance, path, region)

    with dask.config.set(scheduler="synchronous"):
        assert instance.add_patch(path, label="patch", layer="z")
        actual = instance._dem.compute()

    for name, reference in zip(("z", "data_source", "lidar_source"), expected):
        numpy.testing.assert_array_equal(actual[name].values, reference.values)


def test_windowed_patch_preserves_roughness_layer_semantics(tmp_path):
    instance, path, region = make_patch_case(tmp_path)
    instance._dem["zo"] = xarray.full_like(instance._dem.z, 0.1)
    original = instance._dem.compute()
    expected_z, _, _ = full_grid_reference(instance, path, region)

    with dask.config.set(scheduler="synchronous"):
        assert instance.add_patch(path, label="patch", layer="zo")
        actual = instance._dem.compute()

    numpy.testing.assert_array_equal(actual.zo.values, expected_z.values)
    for name in ("z", "data_source", "lidar_source"):
        numpy.testing.assert_array_equal(actual[name].values, original[name].values)


def test_windowed_patch_reads_existing_netcdf_fixture():
    path = (
        pathlib.Path(__file__).parents[1]
        / "test_add_patches_ngaruroro"
        / "data"
        / "patch_1.nc"
    )
    with rioxarray.open_rasterio(path, masked=True) as source:
        x = source.x.values[::2] + 1
        y = source.y.values[::2] - 1
        bounds = source.rio.bounds()
    region = geopandas.GeoDataFrame(geometry=[box(*bounds)], crs=2193)
    values = numpy.full((len(y), len(x)), numpy.nan, dtype=numpy.float32)
    values[3:8, 3:8] = 123
    dataset = xarray.Dataset(
        {
            "z": (("y", "x"), values),
            "data_source": (("y", "x"), numpy.ones_like(values)),
            "lidar_source": (("y", "x"), numpy.ones_like(values)),
        },
        coords={"x": x, "y": y},
    ).rio.write_crs(2193)
    instance = object.__new__(dem.PatchDem)
    instance._dem = dataset.chunk({"x": 16, "y": 16})
    instance.catchment_geometry = SimpleNamespace(
        crs={"horizontal": 2193},
        resolution=16,
        land_and_foreshore=region,
        catchment=region,
    )
    instance.logger = logging.getLogger(__name__)
    instance.chunk_size = 16
    instance.drop_patch_offshore = True
    instance.zero_positive_foreshore = False
    instance.patch_on_top = False
    instance.buffer_cells = 0
    expected = full_grid_reference(instance, path, region)

    with dask.config.set(scheduler="synchronous"):
        assert instance.add_patch(path, label="patch", layer="z")
        actual = instance._dem.compute()

    for name, reference in zip(("z", "data_source", "lidar_source"), expected):
        numpy.testing.assert_array_equal(actual[name].values, reference.values)


def test_windowed_patch_gridding_with_distributed_workers(tmp_path):
    from dask.distributed import Client, LocalCluster

    instance, path, region = make_patch_case(tmp_path, exact_grid=True)
    expected = full_grid_reference(instance, path, region)

    with (
        LocalCluster(
            n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None
        ) as cluster,
        Client(cluster),
    ):
        assert instance.add_patch(path, label="patch", layer="z")
        actual = instance._dem.compute()

    for name, reference in zip(("z", "data_source", "lidar_source"), expected):
        numpy.testing.assert_array_equal(actual[name].values, reference.values)
