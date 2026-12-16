import pdal

import json
import logging
import weakref
from pathlib import Path
from types import SimpleNamespace

import dask
import dask.array
import geopandas
import numpy
import pytest
import xarray
from shapely.geometry import Point, box

from geofabrics import dem


@pytest.fixture
def points():
    points = numpy.empty(
        7, dtype=[("X", float), ("Y", float), ("Z", float), ("Classification", int)]
    )
    points["X"] = [-1, 0, 1, 2, 0, 1, 3]
    points["Y"] = [0, 0, 0, 0, 1, 1, 1]
    points["Z"] = [8, 1, 2, 3, 4, 5, 50]
    points["Classification"] = [2, 2, 2, 2, 2, 2, 1]
    return points


@pytest.fixture
def options():
    return {
        "radius": 2.5,
        "raster_type": numpy.float32,
        "method": "mean",
        "strict": False,
        "kernel": "linear",
        "elevation_range": [0, 10],
        "lidar_classifications_to_keep": [2],
        "parameters": {"std": 0.5, "mean": 0.2},
        "k_nearest_neighbours": 3,
        "use_edge": False,
    }


@pytest.mark.parametrize("corner", [(1, 1), (-1, 1), (-1, -1), (1, -1)])
def test_chunk_corner_neighbours_match_unchunked_interpolation(
    tmp_path, options, corner
):
    resolution = 32
    radius = resolution / numpy.sqrt(2)
    crs = {"horizontal": 2193, "vertical": 7839}
    x = 1600000 + numpy.arange(100, dtype=numpy.float32) * resolution
    y = 5200000 + numpy.arange(100, dtype=numpy.float32) * resolution
    ix, iy = (49 if sign > 0 else 50 for sign in corner)
    query = numpy.array([[x[ix], y[iy]]], dtype=float)
    angle = numpy.pi / 64
    offsets = numpy.array(
        [
            [0, 0],
            [radius * 0.9995 * numpy.cos(angle), radius * 0.9995 * numpy.sin(angle)],
            [radius * 0.95, radius * 0.95],
        ]
    )
    coordinates = numpy.round(query + offsets * corner, 3)
    cloud = numpy.empty(
        3, dtype=[("X", float), ("Y", float), ("Z", float), ("Classification", "u1")]
    )
    cloud["X"], cloud["Y"] = coordinates.T
    cloud["Z"] = [10, 30, 1000]
    cloud["Classification"] = 2
    path = tmp_path / "corner.laz"
    pdal.Pipeline(
        json.dumps(
            [
                {
                    "type": "writers.las",
                    "filename": str(path),
                    "a_srs": "EPSG:2193+7839",
                    "compression": "laszip",
                    "scale_x": 0.001,
                    "scale_y": 0.001,
                    "scale_z": 0.001,
                    "offset_x": 1600000,
                    "offset_y": 5200000,
                }
            ]
        ),
        [cloud],
    ).execute()
    options["radius"] = radius
    full = dem.load_tiles_in_chunk([path], crs, None, crs, [2])
    expected_z = dem.elevation_from_points(full, query, options)
    expected_zo = dem.roughness_from_points(full, query, [0], options)
    numpy.testing.assert_array_equal(expected_z, [20])
    numpy.testing.assert_array_equal(expected_zo, [5])
    instance = object.__new__(dem.HydrologicallyConditionedDem)
    instance._raw_dem = None
    instance._dem = None
    instance.catchment_geometry = SimpleNamespace(resolution=resolution, crs=crs)
    region = geopandas.GeoDataFrame(
        geometry=[box(1599900, 5199900, 1604000, 5204000)], crs=2193
    )

    for chunk_size in (1, 50, 100):
        start_x, start_y = ix // chunk_size * chunk_size, iy // chunk_size * chunk_size
        crop = instance._define_chunk_region(
            region,
            x[start_x : start_x + chunk_size],
            y[start_y : start_y + chunk_size],
            radius,
        )
        cropped = dem.load_tiles_in_chunk([path], crs, crop, crs, [2])

        numpy.testing.assert_array_equal(
            dem.elevation_from_points(cropped, query, options), expected_z
        )
        numpy.testing.assert_array_equal(
            dem.roughness_from_points(cropped, query, [0], options), expected_zo
        )


@pytest.mark.parametrize("radius", [0, 32 / numpy.sqrt(2)])
def test_chunk_region_preserves_roi_holes_and_exclusions(radius):
    instance = object.__new__(dem.HydrologicallyConditionedDem)
    instance._raw_dem = None
    instance._dem = None
    instance.catchment_geometry = SimpleNamespace(
        resolution=32, crs={"horizontal": 2193}
    )
    region = geopandas.GeoDataFrame(
        geometry=[box(0, 0, 3200, 3200).difference(box(1000, 1000, 2000, 2000))],
        crs=2193,
    )

    crop = instance._define_chunk_region(
        region, numpy.arange(100) * 32, numpy.arange(100) * 32, radius
    )

    assert crop.crs == region.crs
    assert crop.contains(Point(100, 100)).all()
    assert not crop.contains(Point(1500, 1500)).any()
    assert not crop.contains(Point(-1000, 100)).any()


@pytest.mark.parametrize("radius", [0, 1])
def test_chunk_region_retains_small_intersection(radius):
    instance = object.__new__(dem.HydrologicallyConditionedDem)
    instance._raw_dem = None
    instance._dem = None
    instance.catchment_geometry = SimpleNamespace(
        resolution=4, crs={"horizontal": 2193}
    )
    region = geopandas.GeoDataFrame(geometry=[box(6.9, 6.9, 7.1, 7.1)], crs=2193)

    crop = instance._define_chunk_region(
        region, numpy.array([4, 8]), numpy.array([4, 8]), radius
    )

    assert crop.area.sum() > 0
    assert crop.contains(Point(7, 7)).any()


@pytest.mark.parametrize("method", ["mean", "idw", "linear", "rbf", "count"])
def test_masked_elevation_chunk_matches_full_grid(points, options, monkeypatch, method):
    points = points[
        numpy.isin(points["Classification"], options["lidar_classifications_to_keep"])
    ]
    options["method"] = method
    x = numpy.array([0, 1, 2, 10])
    y = numpy.array([1, 0, -1])
    mask = numpy.array(
        [[False, True, False, True], [True, False, True, False], [False] * 4]
    )
    full = dem.elevation_over_chunk(x, y, points, options)
    original = dem.elevation_from_points
    queries = []

    def record(*args, **kwargs):
        queries.append(kwargs["xy_out"].copy())
        return original(*args, **kwargs)

    monkeypatch.setattr(dem, "elevation_from_points", record)
    result = dem.elevation_over_chunk(x, y, points, options, output_mask=mask)

    numpy.testing.assert_array_equal(result[mask], full[mask])
    assert numpy.isnan(result[~mask]).all()
    numpy.testing.assert_array_equal(queries[0], [[1, 1], [10, 1], [0, 0], [2, 0]])
    assert result.dtype == full.dtype


def test_masked_roughness_chunk_uses_matching_ground(points, options, monkeypatch):
    points = points[
        numpy.isin(points["Classification"], options["lidar_classifications_to_keep"])
    ]
    x = numpy.array([0, 1, 2, 10])
    y = numpy.array([1, 0, -1])
    ground = numpy.arange(12, dtype=float)
    ground[1] = numpy.nan
    mask = numpy.array(
        [[False, True, False, True], [True, False, True, False], [False] * 4]
    )
    full = dem.roughness_over_chunk(x, y, points, ground, options)
    original = dem.roughness_from_points
    observed = []

    def record(*args, **kwargs):
        observed.append((kwargs["xy_out"].copy(), kwargs["xy_ground"].copy()))
        return original(*args, **kwargs)

    monkeypatch.setattr(dem, "roughness_from_points", record)
    result = dem.roughness_over_chunk(x, y, points, ground, options, output_mask=mask)

    numpy.testing.assert_array_equal(result[mask], full[mask])
    assert numpy.isnan(result[~mask]).all()
    numpy.testing.assert_array_equal(observed[0][1], ground[mask.flatten()])
    assert len(observed[0][0]) == mask.sum()


@pytest.mark.parametrize("use_edge", [False, True])
@pytest.mark.parametrize("method", ["mean", "idw", "linear", "rbf"])
def test_masked_nearest_chunk_matches_full_grid(
    points, options, monkeypatch, use_edge, method
):
    options.update(use_edge=use_edge, method=method)
    edge = points.copy()
    edge["Y"] += 2
    x = numpy.array([0.2, 1.2, 2.2, 10.2])
    y = numpy.array([1.2, 0.2, -0.8])
    mask = numpy.array(
        [[False, True, False, True], [True, False, True, False], [False] * 4]
    )
    full = dem.elevation_over_chunk_from_nearest(x, y, points, edge, options)
    original = dem.elevation_from_nearest_points
    counts = []

    def record(*args, **kwargs):
        counts.append(len(kwargs["xy_out"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(dem, "elevation_from_nearest_points", record)
    result = dem.elevation_over_chunk_from_nearest(
        x, y, points, edge, options, output_mask=mask
    )

    numpy.testing.assert_array_equal(result[mask], full[mask])
    assert numpy.isnan(result[~mask]).all()
    assert counts == [mask.sum()]
    assert result.dtype == full.dtype


@pytest.mark.parametrize("kind", ["elevation", "roughness"])
def test_filtered_out_points_return_nan_grid(points, options, kind):
    options["lidar_classifications_to_keep"] = [99]
    points = points[
        numpy.isin(points["Classification"], options["lidar_classifications_to_keep"])
    ]
    x, y = numpy.arange(3), numpy.arange(2)
    mask = numpy.array([[True, False, True], [False, True, False]])
    if kind == "elevation":
        result = dem.elevation_over_chunk(x, y, points, options, output_mask=mask)
    else:
        result = dem.roughness_over_chunk(
            x, y, points, numpy.arange(6), options, output_mask=mask
        )
    assert result.shape == mask.shape
    assert numpy.isnan(result).all()


@pytest.mark.parametrize("kind", ["elevation", "roughness", "nearest"])
def test_empty_and_invalid_masks(points, options, kind, monkeypatch):
    x, y = numpy.arange(3), numpy.arange(2)
    ground = numpy.arange(6)
    function = {
        "elevation": dem.elevation_over_chunk,
        "roughness": dem.roughness_over_chunk,
        "nearest": dem.elevation_over_chunk_from_nearest,
    }[kind]
    args = {
        "elevation": (
            x,
            y,
            points[
                numpy.isin(
                    points["Classification"], options["lidar_classifications_to_keep"]
                )
            ],
            options,
        ),
        "roughness": (
            x,
            y,
            points[
                numpy.isin(
                    points["Classification"], options["lidar_classifications_to_keep"]
                )
            ],
            ground,
            options,
        ),
        "nearest": (x, y, points, points, options),
    }[kind]
    monkeypatch.setattr(
        dem.scipy.spatial, "KDTree", lambda *args, **kwargs: pytest.fail("Built a tree")
    )
    result = function(*args, output_mask=numpy.zeros((2, 3), dtype=bool))
    assert numpy.isnan(result).all()
    with pytest.raises(ValueError, match="shape"):
        function(*args, output_mask=numpy.zeros((3, 2), dtype=bool))
    with pytest.raises(ValueError, match="boolean"):
        function(*args, output_mask=numpy.zeros((2, 3), dtype=int))


@pytest.mark.parametrize("kind", ["elevation", "roughness"])
@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("classifications", [[2], [2, 9]])
def test_lidar_workflow_only_queries_cells_used_in_final_dem(
    points, options, monkeypatch, kind, chunked, classifications
):
    options["lidar_classifications_to_keep"] = classifications
    x = numpy.arange(4, dtype=float)
    y = numpy.arange(3, -1, -1, dtype=float)
    original_z = numpy.array(
        [
            [10, numpy.nan, 12, 13],
            [14, numpy.nan, 16, 17],
            [18, 19, numpy.nan, 21],
            [22, 23, 24, 25],
        ],
        dtype=float,
    )
    original_zo = numpy.array(
        [[1, 2, 3, 4], [5, numpy.nan, 7, 8], [9, 10, numpy.nan, 12], [13, 14, 15, 16]],
        dtype=float,
    )
    roi = numpy.array(
        [
            [True, False, True, True],
            [True, True, True, True],
            [True, True, True, True],
            [True, True, True, True],
        ]
    )
    dataset = xarray.Dataset(
        {
            "z": (("y", "x"), dask.array.from_array(original_z, chunks=(2, 2))),
            "zo": (("y", "x"), dask.array.from_array(original_zo, chunks=(2, 2))),
            "data_source": (("y", "x"), numpy.full((4, 4), 9.0)),
            "lidar_source": (("y", "x"), numpy.full((4, 4), 8.0)),
        },
        coords={"x": x, "y": y},
    )
    polygon = geopandas.GeoDataFrame(geometry=[box(-1, -1, 5, 5)], crs=2193)
    instance = object.__new__(dem.RawDem if kind == "elevation" else dem.RoughnessDem)
    instance._dem = dataset
    instance.logger = logging.getLogger(__name__)
    instance.chunk_size = 2 if chunked else None
    instance.drop_offshore_lidar = {"test": False}
    instance.catchment_geometry = SimpleNamespace(
        catchment=polygon,
        land_and_foreshore=polygon,
        crs={"horizontal": 2193, "vertical": 7839},
    )
    instance.metadata = {"instructions": {"dataset_mapping": {"lidar": {"test": 7}}}}
    monkeypatch.setattr(
        dem,
        "clip_mask",
        lambda arr, geometry, chunk_size: xarray.DataArray(
            roi, dims=("y", "x"), coords={"x": x, "y": y}
        ),
    )
    monkeypatch.setattr(
        instance, "_write_netcdf_conventions_in_place", lambda *args: None
    )
    monkeypatch.setattr(instance, "_define_chunk_region", lambda **kwargs: polygon)
    monkeypatch.setattr(
        instance, "_tile_index_column_name", lambda **kwargs: (None, None)
    )
    monkeypatch.setattr(dem, "select_lidar_files", lambda **kwargs: [Path("test.laz")])
    classifications_seen = []

    def load_points(*args, **kwargs):
        classifications = kwargs["lidar_classifications_to_keep"]
        classifications_seen.append(classifications)
        return points[numpy.isin(points["Classification"], classifications)]

    monkeypatch.setattr(dem, "delayed_load_tiles_in_chunk", dask.delayed(load_points))
    monkeypatch.setattr(
        dem,
        "load_tiles_in_chunk",
        load_points,
    )
    if kind == "elevation" and chunked:
        monkeypatch.setattr(
            instance, "_set_up_chunks", lambda: ([x[:2], x[2:]], [y[:2], y[2:]])
        )
    info = {
        "name": "test",
        "file_paths": [Path("test.laz")],
        "tile_index_file": None,
        "crs": None,
    }
    options["crs"] = instance.catchment_geometry.crs
    eligible = roi & numpy.isnan(original_z if kind == "elevation" else original_zo)
    filtered_points = points[numpy.isin(points["Classification"], classifications)]
    if kind == "elevation":
        if chunked:
            baseline = dem.elevation_over_chunk(x, y, filtered_points, options)
        else:
            baseline = instance._elevation_over_tile(x, y, filtered_points, options)
        function_name = "elevation_from_points"
    else:
        if chunked:
            baseline = dem.roughness_over_chunk(
                x,
                y,
                filtered_points,
                original_z.flatten(),
                options,
            )
        else:
            baseline = instance._roughness_over_tile(
                x, y, original_z.flatten(), filtered_points, options
            )
        function_name = "roughness_from_points"
    original = getattr(dem, function_name)
    queries = []

    def record(*args, **kwargs):
        queries.extend(map(tuple, kwargs["xy_out"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(dem, function_name, record)
    add = (
        instance._add_tiled_lidar_chunked
        if chunked
        else instance._add_lidar_no_chunking
    )
    assert add(info, options)
    result = instance._dem.compute(scheduler="synchronous")

    assert classifications_seen
    assert all(
        value == options["lidar_classifications_to_keep"]
        for value in classifications_seen
    )
    old = original_z if kind == "elevation" else original_zo
    numpy.testing.assert_array_equal(
        result["z" if kind == "elevation" else "zo"],
        numpy.where(eligible, baseline, old),
    )
    grid_x, grid_y = numpy.meshgrid(x, y)
    assert sorted(queries) == sorted(zip(grid_x[eligible], grid_y[eligible]))
    if kind == "elevation":
        filled = eligible & ~numpy.isnan(baseline)
        numpy.testing.assert_array_equal(result.data_source, numpy.where(filled, 1, 9))
        numpy.testing.assert_array_equal(result.lidar_source, numpy.where(filled, 7, 8))


@pytest.fixture
def classified_laz_files(tmp_path):
    files = []
    for index in range(2):
        points = numpy.empty(
            8,
            dtype=[("X", float), ("Y", float), ("Z", float), ("Classification", "u1")],
        )
        points["X"] = 1600000 + numpy.arange(8) + index * 10
        points["Y"] = 5200000 + numpy.arange(8)
        points["Z"] = [-4, -3, 0, 1, 10, 11, 5, 6]
        points["Classification"] = [2, 9, 1, 2, 7, 9, 0, 2]
        path = tmp_path / f"classified_{index}.laz"
        pipeline = pdal.Pipeline(
            json.dumps(
                [
                    {
                        "type": "writers.las",
                        "filename": str(path),
                        "a_srs": "EPSG:2193+7839",
                        "compression": "laszip",
                    }
                ]
            ),
            [points],
        )
        pipeline.execute()
        files.append(path)
    return files


@pytest.mark.parametrize("classifications", [[2, 9], [9], [99], []])
@pytest.mark.parametrize("crop", [False, True])
def test_pdal_classification_filter_matches_original_lidar_results(
    classified_laz_files, classifications, crop, options
):
    crs = {"horizontal": 2193, "vertical": 7839}
    region = (
        geopandas.GeoDataFrame(
            geometry=[box(1599999, 5199999, 1600014, 5200010)], crs=2193
        )
        if crop
        else None
    )
    args = (classified_laz_files, crs, region, crs)
    original = numpy.concatenate(
        [
            dem.read_file_with_pdal(path, region, crs, source_crs=crs).arrays[0]
            for path in classified_laz_files
        ]
    )
    filtered = dem.load_tiles_in_chunk(
        *args, lidar_classifications_to_keep=classifications
    )
    expected = original[numpy.isin(original["Classification"], classifications)]
    if len(expected) == 0:
        assert len(filtered) == 0
    else:
        assert set(filtered.dtype.names) == {"X", "Y", "Z", "Classification"}
        assert filtered.dtype.itemsize == 25
        for name in filtered.dtype.names:
            numpy.testing.assert_array_equal(filtered[name], expected[name])

    options["lidar_classifications_to_keep"] = classifications
    options["elevation_range"] = [-3, 10]
    x = numpy.array([1600001.0, 1600011.0, 1600013.0])
    y = numpy.array([5200001.0, 5200002.0])
    ground = numpy.full(len(x) * len(y), 0.0)
    numpy.testing.assert_array_equal(
        dem.elevation_over_chunk(x, y, filtered, options),
        dem.elevation_over_chunk(x, y, expected, options),
    )
    numpy.testing.assert_array_equal(
        dem.roughness_over_chunk(x, y, filtered, ground, options),
        dem.roughness_over_chunk(x, y, expected, ground, options),
    )


def test_streamed_lidar_releases_readers_and_handles_empty_batches(points, monkeypatch):
    batches = [[], [points[:0], points[:2]], [], [points[2:4], points[4:]]]
    readers = []
    concatenate = numpy.concatenate

    class Pipeline:
        def __init__(self, batches):
            self.batches = batches

        def iterator(self, **kwargs):
            assert kwargs["prefetch"] == 0
            assert kwargs["allowed_dims"] == ["X", "Y", "Z", "Classification"]
            return iter(self.batches)

    def build(**kwargs):
        assert all(reader() is None for reader in readers)
        reader = Pipeline(batches.pop(0))
        readers.append(weakref.ref(reader))
        return reader

    def concatenate_after_release(arrays):
        assert all(reader() is None for reader in readers)
        return concatenate(arrays)

    monkeypatch.setattr(dem, "_build_lidar_pipeline", build)
    monkeypatch.setattr(dem.numpy, "concatenate", concatenate_after_release)
    result = dem.load_tiles_in_chunk(
        [Path(f"tile_{i}.laz") for i in range(4)],
        None,
        None,
        {},
        lidar_classifications_to_keep=[2],
    )
    numpy.testing.assert_array_equal(result, points)
    batches.append([])
    empty = dem.load_tiles_in_chunk(
        [Path("empty.laz")], None, None, {}, lidar_classifications_to_keep=[2]
    )
    assert len(empty) == 0


def test_streamed_lidar_single_batch_is_not_copied(points, monkeypatch):
    monkeypatch.setattr(
        dem,
        "_build_lidar_pipeline",
        lambda **kwargs: SimpleNamespace(iterator=lambda **kwargs: iter([points])),
    )
    result = dem.load_tiles_in_chunk([Path("single.laz")], None, None, {})
    assert result is points


def test_streamed_lidar_matches_eager_across_batch_and_file_boundaries(
    tmp_path, options
):
    points = numpy.empty(
        100_003,
        dtype=[
            ("X", float),
            ("Y", float),
            ("Z", float),
            ("Classification", "u1"),
            ("Intensity", "u2"),
        ],
    )
    index = numpy.arange(len(points))
    points["X"] = 1600000 + (index % 1000) * 0.1
    points["Y"] = 5200000 + (index // 1000) * 0.1
    points["Z"] = (index % 31) * 0.1
    points["Classification"] = numpy.where(index % 3 == 0, 9, 2)
    points["Intensity"] = index % 256
    files = []
    crs = {"horizontal": 2193, "vertical": 7839}
    for offset in (0, 100):
        path = tmp_path / f"batch_{offset}.laz"
        points["Z"] += offset
        pipeline = pdal.Pipeline(
            json.dumps(
                [
                    {
                        "type": "writers.las",
                        "filename": str(path),
                        "a_srs": "EPSG:2193+7839",
                        "compression": "laszip",
                    }
                ]
            ),
            [points],
        )
        pipeline.execute()
        files.append(path)
    expected = numpy.concatenate(
        [dem.read_file_with_pdal(path, None, crs).arrays[0] for path in files]
    )
    unfiltered = dem.load_tiles_in_chunk(files, None, None, crs)
    assert set(unfiltered.dtype.names) == {"X", "Y", "Z"}
    for name in unfiltered.dtype.names:
        numpy.testing.assert_array_equal(unfiltered[name], expected[name])
    streamed = dem.load_tiles_in_chunk(
        files, None, None, crs, lidar_classifications_to_keep=[2, 9]
    )
    assert set(streamed.dtype.names) == {"X", "Y", "Z", "Classification"}
    for name in streamed.dtype.names:
        numpy.testing.assert_array_equal(streamed[name], expected[name])
    options["elevation_range"] = None
    x = numpy.array([1600001.0, 1600050.0, 1600098.0])
    y = numpy.array([5200001.0, 5200005.0, 5200009.0])
    ground = numpy.zeros(len(x) * len(y))
    numpy.testing.assert_array_equal(
        dem.elevation_over_chunk(x, y, streamed, options),
        dem.elevation_over_chunk(x, y, expected, options),
    )
    numpy.testing.assert_array_equal(
        dem.roughness_over_chunk(x, y, streamed, ground, options),
        dem.roughness_over_chunk(x, y, expected, ground, options),
    )


@pytest.mark.parametrize("kind", ["elevation", "roughness"])
@pytest.mark.parametrize("empty_view", [False, True])
def test_unchunked_lidar_without_retained_points_leaves_dem_unchanged(
    points, options, monkeypatch, kind, empty_view
):
    instance = object.__new__(dem.RawDem if kind == "elevation" else dem.RoughnessDem)
    instance._dem = xarray.Dataset(
        {
            "z": (("y", "x"), numpy.full((2, 2), numpy.nan)),
            "zo": (("y", "x"), numpy.full((2, 2), numpy.nan)),
        },
        coords={"x": [0, 1], "y": [1, 0]},
    )
    before = instance._dem.copy(deep=True)
    instance.chunk_size = None
    instance.logger = logging.getLogger(__name__)
    instance.drop_offshore_lidar = {"test": False}
    polygon = geopandas.GeoDataFrame(geometry=[box(-1, -1, 2, 2)], crs=2193)
    instance.catchment_geometry = SimpleNamespace(catchment=polygon)
    monkeypatch.setattr(
        dem,
        "clip_mask",
        lambda array, *args, **kwargs: xarray.ones_like(array, dtype=bool),
    )
    monkeypatch.setattr(
        dem,
        "load_tiles_in_chunk",
        lambda *args, **kwargs: points[:0] if empty_view else [],
    )
    options["crs"] = {"horizontal": 2193, "vertical": 7839}
    info = {"name": "test", "file_paths": [Path("empty.laz")], "crs": None}
    assert instance._add_lidar_no_chunking(info, options) is False
    xarray.testing.assert_identical(instance._dem, before)


@pytest.mark.parametrize("kind", ["elevation", "roughness"])
@pytest.mark.parametrize("chunked", [False, True])
def test_prefiltered_lidar_skips_numpy_classification(points, options, kind, chunked):
    class NoClassificationAccess(numpy.ndarray):
        def __getitem__(self, key):
            if isinstance(key, str) and key == "Classification":
                pytest.fail("Pre-filtered points were filtered again")
            return super().__getitem__(key)

    filtered = points[points["Classification"] == 2].view(NoClassificationAccess)
    x = numpy.arange(3)
    y = numpy.arange(2)
    ground = numpy.zeros(len(x) * len(y))
    if kind == "elevation":
        if chunked:
            function = dem.elevation_over_chunk
            original_args = (x, y, points[points["Classification"] == 2], options)
            filtered_args = (x, y, filtered, options)
        else:
            instance = object.__new__(dem.RawDem)
            instance.logger = logging.getLogger(__name__)
            instance._dem = None
            function = instance._elevation_over_tile
            original_args = (x, y, points[points["Classification"] == 2], options)
            filtered_args = (x, y, filtered, options)
    elif chunked:
        function = dem.roughness_over_chunk
        original_args = (x, y, points[points["Classification"] == 2], ground, options)
        filtered_args = (x, y, filtered, ground, options)
    else:
        instance = object.__new__(dem.RoughnessDem)
        instance.logger = logging.getLogger(__name__)
        instance._dem = None
        function = instance._roughness_over_tile
        original_args = (x, y, ground, points[points["Classification"] == 2], options)
        filtered_args = (x, y, ground, filtered, options)
    expected = function(*original_args)
    result = function(*filtered_args)
    numpy.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("kind", ["elevation", "roughness"])
@pytest.mark.parametrize(
    "classifications", [None, [2, 256], [-1], [2.5], ["2"], [True], [numpy.bool_(True)]]
)
def test_add_lidar_rejects_invalid_classifications(kind, classifications):
    instance = object.__new__(dem.RawDem if kind == "elevation" else dem.RoughnessDem)
    instance._dem = None
    args = ({}, classifications) if kind == "elevation" else ({}, classifications, {})
    message = (
        "classifications must be provided"
        if classifications is None
        else "classifications must be integers"
    )
    with pytest.raises(ValueError, match=message):
        instance.add_lidar(*args)


@pytest.mark.parametrize("kind", ["elevation", "roughness"])
@pytest.mark.parametrize("classifications", [[], [0, numpy.int64(2), 255]])
def test_add_lidar_accepts_valid_classifications(kind, classifications, monkeypatch):
    instance = object.__new__(dem.RawDem if kind == "elevation" else dem.RoughnessDem)
    instance._dem = None
    instance.chunk_size = None
    instance.elevation_range = None
    instance.catchment_geometry = SimpleNamespace(resolution=1, crs={})
    instance.lidar_interpolation_method = "mean"
    monkeypatch.setattr(instance, "_check_valid_inputs", lambda **kwargs: None)
    received = []

    def add(lidar_dataset_info, options):
        received.append(options["lidar_classifications_to_keep"])
        return True

    monkeypatch.setattr(instance, "_add_lidar_no_chunking", add)
    args = ({"file_paths": ["test.laz"]}, classifications)
    if kind == "roughness":
        args += ({},)
    assert instance.add_lidar(*args)
    assert received == [classifications]


def test_pdal_classification_filter_after_reprojection_and_crop(tmp_path):
    points = numpy.empty(
        4, dtype=[("X", float), ("Y", float), ("Z", float), ("Classification", "u1")]
    )
    points["X"] = [172.0, 172.001, 172.002, 172.003]
    points["Y"] = [-43.0] * 4
    points["Z"] = [-3, 0, 10, 11]
    points["Classification"] = [2, 1, 9, 2]
    path = tmp_path / "geographic.laz"
    pipeline = pdal.Pipeline(
        json.dumps(
            [
                {
                    "type": "writers.las",
                    "filename": str(path),
                    "a_srs": "EPSG:4326+7839",
                    "scale_x": 0.000001,
                    "scale_y": 0.000001,
                    "compression": "laszip",
                }
            ]
        ),
        [points],
    )
    pipeline.execute()
    source = {"horizontal": 4326, "vertical": 7839}
    target = {"horizontal": 2193, "vertical": 7839}
    projected = dem.load_tiles_in_chunk([path], source, None, target)
    region = geopandas.GeoDataFrame(
        geometry=[
            box(
                projected["X"].min() - 1,
                projected["Y"].min() - 1,
                projected["X"][2] + 1,
                projected["Y"].max() + 1,
            )
        ],
        crs=2193,
    )
    original = dem.load_tiles_in_chunk([path], source, region, target)
    filtered = dem.load_tiles_in_chunk(
        [path], source, region, target, lidar_classifications_to_keep=[2, 9]
    )
    assert 0 < len(original) < len(projected)
    expected = dem.read_file_with_pdal(
        path, region, target, source_crs=source, lidar_classifications_to_keep=[2, 9]
    ).arrays[0]
    for name in filtered.dtype.names:
        numpy.testing.assert_array_equal(filtered[name], expected[name])


@pytest.mark.parametrize("kind", ["polygon", "polygon_nearest", "ocean"])
def test_hydrological_workflow_uses_its_final_mask(points, monkeypatch, tmp_path, kind):
    x = numpy.array([0, 1, 2, 10], dtype=float)
    y = numpy.arange(3, -1, -1, dtype=float)
    original_z = numpy.array(
        [
            [10, numpy.nan, 12, 13],
            [14, numpy.nan, 16, 17],
            [18, 19, numpy.nan, 21],
            [22, 23, 24, 25],
        ],
        dtype=float,
    )
    roi = numpy.array(
        [
            [False, False, False, True],
            [False, True, True, False],
            [False, False, True, False],
            [False, False, False, False],
        ]
    )
    dataset = xarray.Dataset(
        {
            "z": (("y", "x"), dask.array.from_array(original_z, chunks=(2, 2))),
            "data_source": (("y", "x"), numpy.full((4, 4), 9.0)),
            "lidar_source": (("y", "x"), numpy.full((4, 4), 8.0)),
        },
        coords={"x": x, "y": y},
    )
    polygon = geopandas.GeoDataFrame(geometry=[box(-1, -1, 5, 5)], crs=2193)
    instance = object.__new__(dem.HydrologicallyConditionedDem)
    instance._dem = dataset
    instance._raw_dem = None
    instance.logger = logging.getLogger(__name__)
    instance.chunk_size = 2
    instance.catchment_geometry = SimpleNamespace(
        crs={"horizontal": 2193, "vertical": 7839}, resolution=1
    )
    monkeypatch.setattr(
        dem,
        "clip_mask",
        lambda arr, geometry, chunk_size: xarray.DataArray(
            roi, dims=("y", "x"), coords={"x": x, "y": y}
        ),
    )
    monkeypatch.setattr(instance, "_define_chunk_region", lambda **kwargs: polygon)
    monkeypatch.setattr(
        instance, "_write_netcdf_conventions_in_place", lambda *args: None
    )
    monkeypatch.setattr(instance, "calculate_offshore_no_data", lambda: polygon)
    monkeypatch.setattr(
        dem.pdal,
        "Pipeline",
        lambda *args: SimpleNamespace(execute=lambda: None),
    )
    elevation_points = SimpleNamespace(
        polygons=polygon, points_array=points, points={"width": numpy.array([2.0])}
    )
    options = {
        "raster_type": dem.geometry.RASTER_TYPE,
        "elevation_range": None,
        "method": "mean",
        "strict": kind == "ocean",
        "radius": 4,
        "k_nearest_neighbours": 3,
        "use_edge": False,
    }
    if kind == "polygon":
        baseline = dem.elevation_over_chunk(x, y, points, options)
        function_name = "elevation_from_points"
    else:
        baseline = dem.elevation_over_chunk_from_nearest(x, y, points, None, options)
        function_name = "elevation_from_nearest_points"
    original = getattr(dem, function_name)
    queries = []
    loads = []
    tree_builds = []
    original_tree = dem.scipy.spatial.KDTree

    def load(**kwargs):
        loads.append(kwargs)
        return points

    def build_tree(*args, **kwargs):
        tree_builds.append(len(args[0]))
        return original_tree(*args, **kwargs)

    monkeypatch.setattr(dem, "delayed_load_tiles_in_chunk", dask.delayed(load))
    monkeypatch.setattr(dem.scipy.spatial, "KDTree", build_tree)

    def record(*args, **kwargs):
        queries.extend(map(tuple, kwargs["xy_out"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(dem, function_name, record)
    if kind == "polygon":
        instance.add_points_within_polygon_chunked(
            elevation_points, "mean", tmp_path, "rivers and fans", include_edges=False
        )
    elif kind == "polygon_nearest":
        instance.add_points_within_polygon_nearest_chunked(
            elevation_points,
            "mean",
            tmp_path,
            "rivers and fans",
            3,
            include_edges=False,
        )
    else:
        ocean_points = SimpleNamespace(sample=lambda: points)
        instance.interpolate_ocean_chunked(
            ocean_points, tmp_path, 3, use_edge=False, buffer=0, method="mean"
        )

    result = instance._dem.compute(scheduler="synchronous")
    eligible = roi & numpy.isnan(original_z) if kind == "ocean" else roi
    numpy.testing.assert_array_equal(
        result.z, numpy.where(eligible, baseline, original_z)
    )
    grid_x, grid_y = numpy.meshgrid(x, y)
    assert sorted(queries) == sorted(zip(grid_x[eligible], grid_y[eligible]))
    assert len(loads) == 1
    assert loads[0]["chunk_region_to_tile"] is None
    assert tree_builds == [len(points)]
    filled = eligible & ~numpy.isnan(baseline)
    label = 2 if kind == "ocean" else 3
    numpy.testing.assert_array_equal(result.data_source, numpy.where(filled, label, 9))
    numpy.testing.assert_array_equal(result.lidar_source, numpy.where(filled, -1, 8))


@pytest.mark.parametrize("kind", ["polygon", "polygon_nearest", "ocean"])
@pytest.mark.parametrize("chunk_size", [1, 2, 3])
def test_hydrological_features_keep_cells_at_chunk_edges(
    points, monkeypatch, tmp_path, kind, chunk_size
):
    x = numpy.array([2.0, 6.0, 10.0])
    y = numpy.array([10.0, 6.0, 2.0])
    initial = numpy.full((3, 3), numpy.nan if kind == "ocean" else 10.0)
    dataset = xarray.Dataset(
        {
            "z": (("y", "x"), dask.array.from_array(initial, chunks=(2, 2))),
            "data_source": (("y", "x"), numpy.zeros((3, 3))),
            "lidar_source": (("y", "x"), numpy.full((3, 3), -1.0)),
        },
        coords={"x": x, "y": y},
    ).rio.write_crs(2193)
    polygon = geopandas.GeoDataFrame(geometry=[box(5.9, 5.9, 12, 12)], crs=2193)
    expected_mask = dem.clip_mask(dataset.z, polygon.geometry, None).values
    points = points.copy()
    points["X"] += 6
    points["Y"] += 6
    points["Z"] = 42

    instance = object.__new__(dem.HydrologicallyConditionedDem)
    instance._dem = dataset
    instance._raw_dem = None
    instance.logger = logging.getLogger(__name__)
    instance.chunk_size = chunk_size
    instance.catchment_geometry = SimpleNamespace(
        crs={"horizontal": 2193, "vertical": 7839}, resolution=4
    )
    monkeypatch.setattr(
        instance, "_write_netcdf_conventions_in_place", lambda *args: None
    )
    monkeypatch.setattr(instance, "calculate_offshore_no_data", lambda: polygon)
    monkeypatch.setattr(
        dem.pdal, "Pipeline", lambda *args: SimpleNamespace(execute=lambda: None)
    )
    monkeypatch.setattr(
        dem, "delayed_load_tiles_in_chunk", dask.delayed(lambda **kwargs: points)
    )
    elevations = SimpleNamespace(
        polygons=polygon, points_array=points, points={"width": numpy.array([2.0])}
    )
    if kind == "polygon":
        instance.add_points_within_polygon_chunked(
            elevations, "mean", tmp_path, "waterways", include_edges=False
        )
        source = 4
    elif kind == "polygon_nearest":
        instance.add_points_within_polygon_nearest_chunked(
            elevations, "mean", tmp_path, "lakes", 3, include_edges=False
        )
        source = 9
    else:
        instance.interpolate_ocean_chunked(
            SimpleNamespace(sample=lambda: points),
            tmp_path,
            3,
            use_edge=False,
            buffer=0,
            method="mean",
        )
        source = 2

    result = instance._dem.compute(scheduler="synchronous")
    numpy.testing.assert_array_equal(result.z, numpy.where(expected_mask, 42, initial))
    numpy.testing.assert_array_equal(
        result.data_source, numpy.where(expected_mask, source, 0)
    )
