import logging
from pathlib import Path
from types import SimpleNamespace

import dask
import dask.array
import geopandas
import numpy
import pytest
import xarray
from shapely.geometry import box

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


@pytest.mark.parametrize("method", ["mean", "idw", "linear", "rbf", "count"])
def test_masked_elevation_chunk_matches_full_grid(points, options, monkeypatch, method):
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
        "elevation": (x, y, points, options),
        "roughness": (x, y, points, ground, options),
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
def test_lidar_workflow_only_queries_cells_used_in_final_dem(
    points, options, monkeypatch, kind, chunked
):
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
    monkeypatch.setattr(
        dem, "delayed_load_tiles_in_chunk", dask.delayed(lambda **kwargs: points)
    )
    monkeypatch.setattr(
        dem,
        "read_file_with_pdal",
        lambda *args, **kwargs: SimpleNamespace(arrays=[points]),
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
    if kind == "elevation":
        if chunked:
            baseline = dem.elevation_over_chunk(x, y, points, options)
        else:
            baseline = instance._elevation_over_tile(x, y, points, options)
        function_name = "elevation_from_points"
    else:
        if chunked:
            baseline = dem.roughness_over_chunk(
                x, y, points, original_z.flatten(), options
            )
        else:
            baseline = instance._roughness_over_tile(
                x, y, original_z.flatten(), points, options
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
