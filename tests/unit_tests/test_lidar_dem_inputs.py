import copy
from types import SimpleNamespace
from unittest.mock import Mock

import dask
import geopandas
import numpy
import pytest
import rasterio
import rioxarray
import xarray
from rasterio.transform import from_origin
from shapely.geometry import box

from geofabrics import dem, processor

CRS = {"horizontal": 2193, "vertical": 7839}


def write_raster(tmp_path, values=None, crs=2193, bands=1):
    if values is None:
        x = numpy.arange(12) + 0.5
        y = 11.5 - numpy.arange(12)
        values = (x[None, :] + 2 * y[:, None]).astype("float32")
    path = tmp_path / "source.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=12,
        height=12,
        count=bands,
        dtype="float32",
        crs=crs,
        transform=from_origin(0, 12, 1, 1),
        nodata=numpy.nan,
    ) as output:
        for band in range(1, bands + 1):
            output.write(values, band)
    return path, values


def make_raw_dem(resolution=1, chunk_size=2):
    region = geopandas.GeoDataFrame(geometry=[box(0, 0, 12, 12)], crs=2193)
    catchment = SimpleNamespace(
        catchment=region,
        land_and_foreshore=region,
        resolution=resolution,
        crs=CRS,
    )
    metadata = {
        "instructions": {"dataset_mapping": {"lidar": {"raster": 7, "cloud": 3}}},
        "library_name": "GeoFabrics",
        "library_version": "test",
        "class_name": "RawDem",
        "utc_time": "test",
    }
    return dem.RawDem(
        catchment_geometry=catchment,
        lidar_interpolation_method="idw",
        drop_offshore_lidar={"raster": False, "cloud": False},
        zero_positive_foreshore=False,
        buffer_cells=2,
        metadata=metadata,
        chunk_size=chunk_size,
    )


def raster_info(path):
    return {"name": "raster", "file_paths": [path], "crs": CRS}


def write_tile(tmp_path, values, west, north):
    path = tmp_path / "tile.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype="float32",
        crs=2193,
        transform=from_origin(west, north, 1, 1),
        nodata=numpy.nan,
    ) as output:
        output.write(values.astype("float32"), 1)
    return path


@pytest.mark.parametrize("shape", [(1, 4), (4, 1)])
def test_lidar_dem_preserves_single_row_or_column_tile(tmp_path, shape):
    path = write_tile(tmp_path, numpy.full(shape, 42), west=4, north=8)
    raw = make_raw_dem()

    with dask.config.set(scheduler="synchronous"):
        assert raw.add_lidar_dem(raster_info(path))
        result = raw.dem.z.compute()

    assert numpy.count_nonzero(numpy.isfinite(result.values)) == numpy.prod(shape)
    numpy.testing.assert_array_equal(result.values[numpy.isfinite(result.values)], 42)


@pytest.mark.parametrize("shape", [(1, 4), (4, 1)])
@pytest.mark.parametrize("chunk_size", [None, 2])
def test_lidar_dem_resamples_single_row_or_column_tile(tmp_path, shape, chunk_size):
    raw = make_raw_dem(resolution=2, chunk_size=chunk_size)
    path = write_tile(
        tmp_path,
        numpy.full(shape, 42),
        west=float(raw.dem.x.values[2]) - 0.5,
        north=float(raw.dem.y.values[2]) + 0.5,
    )

    with dask.config.set(scheduler="synchronous"):
        assert raw.add_lidar_dem(raster_info(path))
        result = raw.dem.z.compute()

    assert numpy.count_nonzero(numpy.isfinite(result.values)) == 2
    numpy.testing.assert_array_equal(result.values[numpy.isfinite(result.values)], 42)


def test_lidar_dem_skips_non_overlapping_tile_without_reading_pixels(
    tmp_path, monkeypatch
):
    path = write_tile(tmp_path, numpy.ones((4, 4)), west=100, north=104)
    backend = rioxarray._io.RasterioArrayWrapper

    def unexpected_read(*args, **kwargs):
        raise AssertionError("A non-overlapping tile must not read pixels")

    monkeypatch.setattr(backend, "_getitem", unexpected_read)
    raw = make_raw_dem()
    assert not raw.add_lidar_dem(raster_info(path))
    assert raw.dem.z.isnull().all().compute()


def test_lidar_dem_limits_eligibility_masks_to_tile_bounds(tmp_path, monkeypatch):
    path = write_tile(tmp_path, numpy.full((2, 2), 42), west=4, north=8)
    raw = make_raw_dem()
    shapes = []
    real_clip_mask = dem.clip_mask

    def record_clip_mask(arr, *args, **kwargs):
        shapes.append(arr.shape)
        return real_clip_mask(arr, *args, **kwargs)

    monkeypatch.setattr(dem, "clip_mask", record_clip_mask)
    with dask.config.set(scheduler="synchronous"):
        assert raw.add_lidar_dem(raster_info(path))
        result = raw.dem.z.compute()

    assert numpy.count_nonzero(numpy.isfinite(result.values)) == 4
    assert shapes
    assert all(height < 12 and width < 12 for height, width in shapes)


def test_lidar_dem_overlapping_tiles_fill_only_remaining_gaps(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first = write_tile(first_dir, numpy.array([[42, numpy.nan], [42, 42]]), 4, 8)
    second = write_tile(second_dir, numpy.full((2, 2), 99), 4, 8)
    raw = make_raw_dem()

    with dask.config.set(scheduler="synchronous"):
        assert raw.add_lidar_dem({**raster_info(first), "file_paths": [first, second]})
        result = raw.dem.z.compute().values

    assert numpy.count_nonzero(result == 42) == 3
    assert numpy.count_nonzero(result == 99) == 1


def test_lidar_dem_propagates_unexpected_clipping_errors(tmp_path, monkeypatch):
    path, _ = write_raster(tmp_path)
    raw = make_raw_dem()

    def fail_clip(*args, **kwargs):
        raise rioxarray.exceptions.NoDataInBounds("unexpected clipping error")

    monkeypatch.setattr(rioxarray.raster_array.RasterArray, "clip_box", fail_clip)
    with pytest.raises(rioxarray.exceptions.NoDataInBounds, match="unexpected"):
        raw.add_lidar_dem(raster_info(path))


def test_aligned_lidar_dem_preserves_cloud_and_nodata(tmp_path):
    values = numpy.full((12, 12), 10, dtype="float32")
    values[6, 6] = numpy.nan
    path, _ = write_raster(tmp_path, values)
    raw = make_raw_dem()
    cloud = xarray.zeros_like(raw.dem.z, dtype=bool).compute()
    cloud.values[2, 2] = True
    raw._dem["z"] = raw.dem.z.where(~cloud, 123)
    raw._dem["data_source"] = raw.dem.data_source.where(~cloud, 1)
    raw._dem["lidar_source"] = raw.dem.lidar_source.where(~cloud, 3)

    with dask.config.set(scheduler="synchronous"):
        assert raw.add_lidar_dem(raster_info(path))
        result = raw.dem.compute()

    expected = values.copy()
    expected[2, 2] = 123
    numpy.testing.assert_array_equal(result.z.values, expected)
    assert result.data_source.values[2, 2] == 1
    assert result.lidar_source.values[2, 2] == 3
    assert result.data_source.values[6, 6] == -1
    assert result.lidar_source.values[6, 6] == -1
    assert (
        result.data_source.values[3, 3]
        == dem.DemBase.SOURCE_CLASSIFICATION["LiDAR DEM"]
    )
    assert result.lidar_source.values[3, 3] == 7


@pytest.mark.parametrize("chunk_size", [None, 2])
def test_lidar_dem_linear_resampling(tmp_path, chunk_size):
    path, _ = write_raster(tmp_path)
    raw = make_raw_dem(resolution=2, chunk_size=chunk_size)
    expected = raw.dem.x.values[None, :] + 2 * raw.dem.y.values[:, None]
    with dask.config.set(scheduler="synchronous"):
        assert raw.add_lidar_dem(raster_info(path))
        result = raw.dem.compute()

    numpy.testing.assert_array_equal(result.z.values, expected)
    numpy.testing.assert_array_equal(result.lidar_source.values, 7)
    assert result.z.dtype == numpy.float32


def test_lidar_dem_reads_only_window_for_remaining_gap(tmp_path, monkeypatch):
    path, _ = write_raster(tmp_path)
    raw = make_raw_dem(resolution=2)
    raw._dem["z"] = xarray.full_like(raw.dem.z, 123).compute()
    raw._dem.z.values[2, 2] = numpy.nan
    backend = rioxarray._io.RasterioArrayWrapper
    real_getitem = backend._getitem
    windows = []

    def record_read(self, key):
        _, window, _, _ = self._get_indexer(key)
        windows.append(window)
        return real_getitem(self, key)

    monkeypatch.setattr(backend, "_getitem", record_read)
    with dask.config.set(scheduler="synchronous"):
        assert raw.add_lidar_dem(raster_info(path))
        result = raw.dem.compute()
    assert result.z.values[2, 2] == 19
    assert len(windows) == 1
    assert all(stop - start < 12 for start, stop in windows[0])


@pytest.mark.parametrize("crs,bands", [(4326, 1), (2193, 2)])
def test_lidar_dem_rejects_incompatible_source(tmp_path, crs, bands):
    path, _ = write_raster(tmp_path, crs=crs, bands=bands)
    raw = make_raw_dem()
    with pytest.raises(ValueError, match="CRS|exactly one band"):
        raw.add_lidar_dem(raster_info(path))


def make_instructions(tmp_path, path):
    return {
        "output": {"crs": CRS, "grid_params": {"resolution": 1}},
        "data_paths": {
            "local_cache": str(tmp_path),
            "subfolder": "results",
            "extents": "../catchment.geojson",
        },
        "datasets": {
            "raster": {
                "local": {
                    "lidar_dems": {
                        "paths": [str(path.parent)],
                        "names": ["raster"],
                        "crs": CRS,
                    }
                }
            }
        },
        "general": {
            "drop_offshore_lidar": False,
            "zero_positive_foreshore": False,
        },
        "processing": {"chunk_size": 2, "number_of_cores": 1, "memory_limit": "1GiB"},
    }


@pytest.mark.parametrize("cloud_first", [None, False, True])
def test_raw_processor_raster_only_and_shared_priority(
    tmp_path, monkeypatch, cloud_first
):
    values = numpy.full((12, 12), 10, dtype="float32")
    values[6, 6] = numpy.nan
    path, _ = write_raster(tmp_path, values)
    region = geopandas.GeoDataFrame(geometry=[box(0, 0, 12, 12)], crs=2193)
    region.to_file(tmp_path / "catchment.geojson")
    instructions = make_instructions(tmp_path, path)
    calls = []
    real_add_raster = dem.RawDem.add_lidar_dem

    def add_raster(self, info):
        calls.append("raster")
        return real_add_raster(self, info)

    def add_cloud(self, lidar_dataset_info, lidar_classifications_to_keep):
        calls.append("cloud")
        selected = self.dem.z.isnull()
        self._dem["z"] = self.dem.z.where(~selected, 123)
        self._dem["data_source"] = self.dem.data_source.where(~selected, 1)
        identifier = self.metadata["instructions"]["dataset_mapping"]["lidar"]["cloud"]
        self._dem["lidar_source"] = self.dem.lidar_source.where(~selected, identifier)
        return True

    if cloud_first is not None:
        instructions["datasets"]["lidar"] = {
            "local": {"cloud": {"file_paths": ["unused.laz"], "tile_index_file": None}}
        }
        instructions["dataset_mapping"] = {
            "lidar": {
                "raster": 2 if cloud_first else 1,
                "cloud": 1 if cloud_first else 2,
            }
        }
    monkeypatch.setattr(dem.RawDem, "add_lidar_dem", add_raster)
    monkeypatch.setattr(dem.RawDem, "add_lidar", add_cloud)
    monkeypatch.setattr(
        processor,
        "_create_local_cluster",
        lambda **kwargs: processor.distributed.LocalCluster(
            n_workers=1,
            threads_per_worker=1,
            processes=False,
            dashboard_address=None,
            memory_limit=0,
        ),
    )
    runner = processor.RawLidarDemGenerator(instructions, debug=False)
    runner.run()
    with rioxarray.open_rasterio(
        tmp_path / "results" / "raw_dem.nc", masked=True
    ) as output:
        result = output.squeeze("band", drop=True).load()
    if cloud_first is None:
        assert calls == ["raster"]
        numpy.testing.assert_array_equal(result.z.values, values)
        assert result.lidar_source.values[3, 3] == 1
        assert result.lidar_source.values[6, 6] == -1
    elif cloud_first:
        assert calls == ["cloud", "raster"]
        numpy.testing.assert_array_equal(result.z.values, 123)
        numpy.testing.assert_array_equal(result.data_source.values, 1)
        numpy.testing.assert_array_equal(result.lidar_source.values, 1)
    else:
        assert calls == ["raster", "cloud"]
        values[6, 6] = 123
        numpy.testing.assert_array_equal(result.z.values, values)
        assert (
            result.data_source.values[3, 3]
            == dem.DemBase.SOURCE_CLASSIFICATION["LiDAR DEM"]
        )
        assert result.lidar_source.values[3, 3] == 1
        assert result.data_source.values[6, 6] == 1
        assert result.lidar_source.values[6, 6] == 2


def test_linz_lidar_dem_uses_existing_cache_offline(tmp_path, monkeypatch):
    path, _ = write_raster(tmp_path)
    instructions = make_instructions(tmp_path, path)
    instructions["datasets"]["raster"] = {
        "linz": {
            "key": "test-key",
            "lidar_dems": {"layers": [123], "names": ["raster"], "crs": CRS},
        }
    }
    cached = tmp_path / "downloads" / "raster" / "results" / "123"
    cached.mkdir(parents=True)
    cached_path = cached / "source.tif"
    path.rename(cached_path)
    fetcher = Mock()
    fetcher.return_value.run.side_effect = AssertionError("Unexpected network access")
    monkeypatch.setattr(processor.geoapis.raster, "Linz", fetcher)
    runner = processor.RawLidarDemGenerator(instructions)
    info = runner.get_lidar_datasets_info(include_rasters=True)
    assert info["raster"]["file_paths"] == [cached_path.resolve()]
    assert info["lidar_dataset_order"] == ["raster"]
    fetcher.assert_called_once()
    fetcher.return_value.run.assert_not_called()
    assert (
        "key"
        not in runner.create_metadata()["instructions"]["datasets"]["raster"]["linz"]
    )
    assert runner.instructions["datasets"]["raster"]["linz"]["key"] == "test-key"
    runner.instructions["datasets"]["raster"]["linz"]["coarse_dems"] = {"layers": [123]}
    assert runner.get_vector_or_raster_paths("coarse_dems", "raster") == [cached_path]
    assert fetcher.call_count == 2
    fetcher.return_value.run.assert_not_called()


def test_linz_download_retains_dataset_identity_and_cache_layout(tmp_path, monkeypatch):
    path, _ = write_raster(tmp_path)
    instructions = make_instructions(tmp_path, path)
    instructions["datasets"]["raster"] = {
        "linz": {
            "key": "test-key",
            "lidar_dems": {"layers": [123], "names": ["raster"], "crs": CRS},
        }
    }
    fetcher = Mock()
    fetcher.return_value.run.return_value = [path]
    monkeypatch.setattr(processor.geoapis.raster, "Linz", fetcher)
    runner = processor.RawLidarDemGenerator(instructions)
    runner.catchment_geometry = SimpleNamespace(
        catchment=geopandas.GeoDataFrame(geometry=[box(0, 0, 12, 12)], crs=2193)
    )
    info = runner.get_lidar_datasets_info(include_rasters=True)
    assert info["raster"]["file_paths"] == [path.resolve()]
    assert (
        fetcher.call_args.kwargs["cache_path"]
        == tmp_path / "downloads" / "raster" / "results"
    )
    assert fetcher.call_args.kwargs["bounding_polygon"].crs.to_epsg() == 2193
    fetcher.return_value.run.assert_called_once_with(123)


def test_linz_layers_keep_separate_files_priorities_and_provenance(
    tmp_path, monkeypatch
):
    instructions = make_instructions(tmp_path, tmp_path / "unused.tif")
    instructions["datasets"]["raster"] = {
        "linz": {
            "key": "test-key",
            "lidar_dems": {
                "layers": [123, 456],
                "names": ["older", "newer"],
                "crs": CRS,
            },
        }
    }
    instructions["dataset_mapping"] = {"lidar": {"older": 7, "newer": 3}}
    raster_dir = tmp_path / "downloads" / "raster" / "results"
    for layer, value in [(123, 10), (456, 20)]:
        directory = raster_dir / str(layer)
        directory.mkdir(parents=True)
        values = numpy.full((12, 12), value, dtype="float32")
        if layer == 456:
            values[6, 6] = numpy.nan
        write_raster(directory, values)
    extra = raster_dir / "123" / "extra.tif"
    extra.touch()
    fetcher = Mock()
    fetcher.return_value.run.side_effect = AssertionError("Unexpected network access")
    monkeypatch.setattr(processor.geoapis.raster, "Linz", fetcher)
    runner = processor.RawLidarDemGenerator(instructions)
    info = runner.get_lidar_datasets_info(include_rasters=True)

    assert info["lidar_dataset_order"] == ["newer", "older"]
    assert set(info["older"]["file_paths"]) == {
        (raster_dir / "123" / "source.tif").resolve(),
        extra.resolve(),
    }
    assert info["newer"]["file_paths"] == [
        (raster_dir / "456" / "source.tif").resolve()
    ]
    fetcher.return_value.run.assert_not_called()

    # Use the valid first file for each dataset to check priority and provenance.
    info["older"]["file_paths"] = [(raster_dir / "123" / "source.tif").resolve()]
    raw = make_raw_dem()
    raw.drop_offshore_lidar = {"older": False, "newer": False}
    raw.metadata["instructions"]["dataset_mapping"]["lidar"] = {
        "older": 7,
        "newer": 3,
    }
    with dask.config.set(scheduler="synchronous"):
        for name in info["lidar_dataset_order"]:
            raw.add_lidar_dem({**info[name], "name": name})
        result = raw.dem.compute()
    assert result.z.values[3, 3] == 20
    assert result.lidar_source.values[3, 3] == 3
    assert result.z.values[6, 6] == 10
    assert result.lidar_source.values[6, 6] == 7
    assert (
        result.data_source.values[6, 6]
        == dem.DemBase.SOURCE_CLASSIFICATION["LiDAR DEM"]
    )


def test_local_lidar_dem_rejects_non_dictionary_configuration(tmp_path):
    instructions = make_instructions(tmp_path, tmp_path / "unused.tif")
    instructions["datasets"]["raster"] = {"local": {"lidar_dems": []}}
    runner = processor.RawLidarDemGenerator(instructions)
    with pytest.raises(TypeError, match=r"datasets\.raster\.local\.lidar_dems"):
        runner.get_lidar_dem_datasets_info()


@pytest.mark.parametrize(
    "lidar_dems",
    [{}, {"paths": []}, {"names": []}, {"paths": [], "names": []}],
)
def test_local_lidar_dem_allows_empty_configuration(tmp_path, lidar_dems):
    instructions = make_instructions(tmp_path, tmp_path / "unused.tif")
    instructions["datasets"]["raster"] = {"local": {"lidar_dems": lidar_dems}}
    runner = processor.RawLidarDemGenerator(instructions)
    assert runner.get_lidar_dem_datasets_info() == {}


def test_local_lidar_dem_resolves_named_folders_and_tiles(tmp_path):
    (tmp_path / "results").mkdir()
    first = tmp_path / "first"
    second = tmp_path / "second"
    nested = first / "nested"
    nested.mkdir(parents=True)
    second.mkdir()
    tiles = [first / "z.tif", nested / "b.TIFF", first / "a.tif", second / "c.tif"]
    for tile in tiles:
        tile.touch()
    (first / "notes.txt").touch()
    instructions = make_instructions(tmp_path, tmp_path / "unused.tif")
    instructions["datasets"]["raster"]["local"]["lidar_dems"] = {
        "paths": ["../first", str(second)],
        "names": ["one", "two"],
        "crs": CRS,
    }

    info = processor.RawLidarDemGenerator(instructions).get_lidar_dem_datasets_info()
    assert info == {
        "one": {
            "file_paths": sorted(path.resolve() for path in tiles[:3]),
            "crs": CRS,
            "type": "raster",
        },
        "two": {"file_paths": [tiles[3].resolve()], "crs": CRS, "type": "raster"},
    }


@pytest.mark.parametrize(
    "config, message",
    [
        ({"paths": ["folder"], "names": []}, "same length"),
        ({"paths": ["folder"]}, "same length"),
        ({"paths": [None], "names": ["one"]}, "paths"),
        ({"paths": ["folder"], "names": [" "]}, "nonempty"),
        ({"paths": ["a", "b"], "names": ["one", "one"]}, "unique"),
        ({"paths": ["folder"], "names": ["one"], "crs": {}}, "CRS"),
    ],
)
def test_local_lidar_dem_rejects_invalid_configuration(tmp_path, config, message):
    instructions = make_instructions(tmp_path, tmp_path / "unused.tif")
    instructions["datasets"]["raster"]["local"]["lidar_dems"] = config
    runner = processor.RawLidarDemGenerator(instructions)
    with pytest.raises(ValueError, match=message):
        runner.get_lidar_dem_datasets_info()


@pytest.mark.parametrize("folder_type", ["missing", "file"])
def test_local_lidar_dem_rejects_invalid_folder(tmp_path, folder_type):
    folder = tmp_path / "tiles"
    if folder_type == "file":
        folder.touch()
    instructions = make_instructions(tmp_path, tmp_path / "unused.tif")
    instructions["datasets"]["raster"]["local"]["lidar_dems"] = {
        "paths": [str(folder)],
        "names": ["one"],
        "crs": CRS,
    }
    expected_error = {
        "missing": FileNotFoundError,
        "file": NotADirectoryError,
    }[folder_type]
    with pytest.raises(expected_error, match="LiDAR DEM one"):
        processor.RawLidarDemGenerator(instructions).get_lidar_dem_datasets_info()


def test_local_lidar_dem_skips_empty_folder_with_warning(tmp_path, caplog):
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "notes.txt").touch()
    populated = tmp_path / "populated"
    populated.mkdir()
    tile = populated / "tile.tif"
    tile.touch()
    instructions = make_instructions(tmp_path, tile)
    instructions["datasets"]["raster"]["local"]["lidar_dems"] = {
        "paths": [str(empty), str(populated)],
        "names": ["empty", "populated"],
        "crs": CRS,
    }

    info = processor.RawLidarDemGenerator(instructions).get_lidar_dem_datasets_info()

    assert info == {
        "populated": {"file_paths": [tile.resolve()], "crs": CRS, "type": "raster"}
    }
    assert f"No GeoTIFF files found for LiDAR DEM empty: {empty}" in caplog.text
    assert "Skipping dataset." in caplog.text


def test_local_other_raster_types_are_not_lidar_dems(tmp_path):
    instructions = make_instructions(tmp_path, tmp_path / "unused.tif")
    instructions["datasets"]["raster"]["local"] = {"coarse_dems": {"example": {}}}
    runner = processor.RawLidarDemGenerator(instructions)
    assert runner.get_lidar_dem_datasets_info() == {}


def test_local_and_linz_lidar_dems_keep_separate_names(tmp_path, monkeypatch):
    path, _ = write_raster(tmp_path)
    instructions = make_instructions(tmp_path, path)
    instructions["datasets"]["raster"]["linz"] = {
        "key": "test-key",
        "lidar_dems": {"layers": [123], "names": ["remote"], "crs": CRS},
    }
    fetcher = Mock()
    fetcher.return_value.run.return_value = [path]
    monkeypatch.setattr(processor.geoapis.raster, "Linz", fetcher)
    runner = processor.RawLidarDemGenerator(instructions)

    info = runner.get_lidar_dem_datasets_info()
    assert set(info) == {"raster", "remote"}
    assert (
        info["raster"]
        == info["remote"]
        == {
            "file_paths": [path.resolve()],
            "crs": CRS,
            "type": "raster",
        }
    )
    fetcher.return_value.run.assert_called_once_with(123)


def test_local_and_linz_lidar_dems_reject_duplicate_names(tmp_path, monkeypatch):
    path, _ = write_raster(tmp_path)
    instructions = make_instructions(tmp_path, path)
    instructions["datasets"]["raster"]["linz"] = {
        "key": "test-key",
        "lidar_dems": {"layers": [123], "names": ["raster"], "crs": CRS},
    }
    fetcher = Mock()
    monkeypatch.setattr(processor.geoapis.raster, "Linz", fetcher)
    runner = processor.RawLidarDemGenerator(instructions)

    with pytest.raises(ValueError, match="Duplicate LiDAR DEM dataset name: raster"):
        runner.get_lidar_dem_datasets_info()
    fetcher.assert_not_called()


@pytest.mark.parametrize(
    "lidar_dems",
    [{}, {"layers": []}, {"names": []}, {"layers": [], "names": []}],
)
def test_linz_lidar_dem_allows_empty_configuration(tmp_path, monkeypatch, lidar_dems):
    instructions = make_instructions(tmp_path, tmp_path / "unused.tif")
    instructions["datasets"]["raster"] = {"linz": {"lidar_dems": lidar_dems}}
    fetcher = Mock(side_effect=AssertionError("Empty configuration must not fetch"))
    monkeypatch.setattr(processor.geoapis.raster, "Linz", fetcher)
    runner = processor.RawLidarDemGenerator(instructions)
    assert runner.get_lidar_dem_datasets_info() == {}
    fetcher.assert_not_called()


@pytest.mark.parametrize(
    "lidar_dems, message",
    [
        ({"layers": [123, 456], "names": ["one"], "crs": CRS}, "same length"),
        ({"layers": [123], "names": [], "crs": CRS}, "same length"),
        ({"layers": [123], "crs": CRS}, "names"),
        ({"layers": [0], "names": ["one"], "crs": CRS}, "positive integers"),
        ({"layers": None, "names": []}, "layers"),
        ({"layers": [123], "names": [" "], "crs": CRS}, "names"),
        ({"layers": [123, 456], "names": ["one", "one"], "crs": CRS}, "unique"),
        ({"layers": [123], "names": ["one"], "crs": {"horizontal": 2193}}, "CRS"),
    ],
)
def test_linz_lidar_dem_rejects_invalid_layer_configuration(
    tmp_path, monkeypatch, lidar_dems, message
):
    instructions = make_instructions(tmp_path, tmp_path / "unused.tif")
    instructions["datasets"]["raster"] = {
        "linz": {"key": "test-key", "lidar_dems": lidar_dems}
    }
    fetcher = Mock(side_effect=AssertionError("Invalid input must not use the network"))
    monkeypatch.setattr(processor.geoapis.raster, "Linz", fetcher)
    runner = processor.RawLidarDemGenerator(instructions)
    with pytest.raises(ValueError, match=message):
        runner.get_lidar_dem_datasets_info()
    fetcher.assert_not_called()


def test_linz_layer_without_files_is_reported_per_dataset(tmp_path, monkeypatch):
    instructions = make_instructions(tmp_path, tmp_path / "unused.tif")
    instructions["datasets"]["raster"] = {
        "linz": {
            "key": "test-key",
            "lidar_dems": {
                "layers": [123, 456],
                "names": ["available", "missing"],
                "crs": CRS,
            },
        }
    }
    fetcher = Mock()
    fetcher.return_value.run.side_effect = [[tmp_path / "available.tif"], []]
    monkeypatch.setattr(processor.geoapis.raster, "Linz", fetcher)
    runner = processor.RawLidarDemGenerator(instructions)
    with pytest.raises(ValueError, match="missing"):
        runner.get_lidar_dem_datasets_info()


@pytest.mark.parametrize(
    "problem", ["missing_id", "duplicate_id", "duplicate_name", "crs"]
)
def test_mixed_dataset_validation(tmp_path, problem):
    path, _ = write_raster(tmp_path)
    instructions = make_instructions(tmp_path, path)
    instructions["datasets"]["lidar"] = {
        "local": {"cloud": {"file_paths": ["unused.laz"], "tile_index_file": None}}
    }
    instructions["dataset_mapping"] = {"lidar": {"raster": 1, "cloud": 2}}
    if problem == "missing_id":
        del instructions["dataset_mapping"]["lidar"]["raster"]
    elif problem == "duplicate_id":
        instructions["dataset_mapping"]["lidar"]["cloud"] = 1
    elif problem == "duplicate_name":
        instructions["datasets"]["lidar"]["local"]["raster"] = instructions["datasets"][
            "lidar"
        ]["local"].pop("cloud")
    else:
        instructions["datasets"]["raster"]["local"]["lidar_dems"]["crs"] = {
            "horizontal": 2193,
            "vertical": 5773,
        }
    runner = processor.RawLidarDemGenerator(copy.deepcopy(instructions))
    with pytest.raises(ValueError, match="mapping|unique|CRS"):
        runner.get_lidar_datasets_info(include_rasters=True)
