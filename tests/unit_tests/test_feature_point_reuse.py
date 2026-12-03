import pdal

import json

import dask
import dask.array
import distributed
import numpy
import pytest
from dask.sizeof import sizeof

from geofabrics import dem, processor


@pytest.fixture
def feature_points():
    points = numpy.empty(6, dtype=[("X", float), ("Y", float), ("Z", float)])
    points["X"] = [0, 2, 0, 2, 1, 3]
    points["Y"] = [0, 0, 2, 2, 1, 1]
    points["Z"] = [1.234, 2.345, 3.456, 4.567, 5.678, 6.789]
    return points


@pytest.mark.parametrize(
    "method",
    [
        "mean",
        "median",
        "idw",
        "linear",
        "cubic",
        "nearest",
        "rbf",
        "min",
        "max",
        "std",
        "count",
    ],
)
@pytest.mark.parametrize("nearest", [False, True])
def test_prepared_feature_results_match_original_chunks(
    feature_points, method, nearest
):
    options = {
        "method": method,
        "kernel": "linear",
        "radius": 4,
        "strict": False,
        "raster_type": numpy.float32,
        "elevation_range": None,
    }
    x, y = numpy.array([0.3, 1.3, 20.3]), numpy.array([1.2, 0.2])
    mask = numpy.array([[True, False, True], [False, True, False]])
    prepared = dem._prepare_feature_points(feature_points)
    if nearest:
        edge = feature_points.copy()
        edge["Y"] -= 3
        prepared_edge = dem._prepare_feature_points(edge)
        options.update(k_nearest_neighbours=4, use_edge=True)
        expected = dem.elevation_over_chunk_from_nearest(
            x, y, feature_points, edge, options, output_mask=mask
        )
    else:
        prepared_edge = None
        expected = dem.elevation_over_chunk(
            x, y, feature_points, options, output_mask=mask
        )

    result = dem._feature_elevation_over_chunk(
        x, y, prepared, options, mask, prepared_edge
    )

    numpy.testing.assert_array_equal(result, expected)
    assert result.dtype == expected.dtype


def test_empty_feature_and_mask_do_not_build_a_tree(feature_points, monkeypatch):
    def unexpected_tree(*args, **kwargs):
        pytest.fail("A tree should not be built")

    prepared = dem._prepare_feature_points(feature_points)
    monkeypatch.setattr(dem.scipy.spatial, "KDTree", unexpected_tree)
    empty = dem._prepare_feature_points(feature_points[:0])
    assert empty.tree is None
    result = dem._feature_elevation_over_chunk(
        numpy.arange(2), numpy.arange(2), empty, {"radius": 1}
    )
    assert numpy.isnan(result).all()
    result = dem._feature_elevation_over_chunk(
        numpy.arange(2),
        numpy.arange(2),
        prepared,
        {},
        output_mask=numpy.zeros((2, 2), dtype=bool),
    )
    assert numpy.isnan(result).all()


def test_reused_nearest_tree_preserves_duplicate_and_tied_neighbours(feature_points):
    points = numpy.concatenate((feature_points, feature_points[:1]))
    points["Z"][-1] += 10
    options = {
        "method": "mean",
        "raster_type": numpy.float32,
        "k_nearest_neighbours": 3,
        "use_edge": False,
    }
    x, y = numpy.array([0.0, 1.0]), numpy.array([0.0, 1.0])
    expected = dem.elevation_over_chunk_from_nearest(x, y, points, None, options)
    prepared = dem._prepare_feature_points(points)
    result = dem._feature_elevation_over_chunk(x, y, prepared, options)
    numpy.testing.assert_array_equal(result, expected)


def test_reused_nearest_tree_handles_too_few_edge_points(feature_points):
    options = {
        "method": "mean",
        "raster_type": numpy.float32,
        "k_nearest_neighbours": 4,
        "use_edge": True,
    }
    edge = feature_points[:2]
    x = y = numpy.arange(2)
    expected = dem.elevation_over_chunk_from_nearest(
        x, y, feature_points, edge, options
    )
    result = dem._feature_elevation_over_chunk(
        x,
        y,
        dem._prepare_feature_points(feature_points),
        options,
        prepared_edge_points=dem._prepare_feature_points(edge),
    )
    numpy.testing.assert_array_equal(result, expected)
    assert result.dtype == expected.dtype


def test_prepared_feature_size_includes_retained_arrays(feature_points):
    prepared = dem._prepare_feature_points(feature_points)
    assert (
        sizeof(prepared)
        >= feature_points.nbytes
        + prepared.tree.data.nbytes
        + prepared.tree.indices.nbytes
    )


def test_shared_laz_clouds_and_trees_work_across_worker_processes(
    feature_points, tmp_path
):
    crs = {"horizontal": 2193, "vertical": 7839}
    files = []
    decoded = []
    for label, offset in (("feature", 0), ("edge", -3)):
        points = feature_points.copy()
        points["Y"] += offset
        path = tmp_path / f"{label}.laz"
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
        decoded.append(dem.load_tiles_in_chunk([path], crs, None, crs))
    assert not numpy.array_equal(decoded[0]["Z"], feature_points["Z"])
    options = {
        "method": "idw",
        "raster_type": numpy.float32,
        "k_nearest_neighbours": 4,
        "use_edge": True,
    }
    y = numpy.array([1.2, 0.2])
    chunks = [numpy.array([0.3, 1.3]), numpy.array([2.3, 3.3])]
    expected = numpy.concatenate(
        [
            dem.elevation_over_chunk_from_nearest(x, y, *decoded, options)
            for x in chunks
        ],
        axis=1,
    )

    with (
        processor._create_local_cluster(
            n_workers=2,
            threads_per_worker=1,
            processes=True,
            memory_limit="1GiB",
            dashboard_address=None,
        ) as cluster,
        distributed.Client(cluster) as client,
    ):
        client.wait_for_workers(2)
        addresses = sorted(client.scheduler_info()["workers"])
        prepared = [
            dem.delayed_prepare_feature_points(
                dem.delayed_load_tiles_in_chunk(
                    lidar_files=[path],
                    source_crs=crs,
                    chunk_region_to_tile=None,
                    crs=crs,
                )
            )
            for path in files
        ]
        arrays = []
        for x, address in zip(chunks, addresses):
            with dask.annotate(workers=[address], allow_other_workers=False):
                result = dem.delayed_feature_elevation_over_chunk(
                    x, y, prepared[0], options, prepared_edge_points=prepared[1]
                )
                arrays.append(
                    dask.array.from_delayed(result, shape=(2, 2), dtype=numpy.float32)
                )
        with distributed.get_task_stream(client) as stream:
            result = client.compute(
                dask.array.concatenate(arrays, axis=1), optimize_graph=False
            ).result(timeout=60)

    numpy.testing.assert_array_equal(result, expected)
    keys = [str(task["key"]) for task in stream.data]
    assert sum(key.startswith("load_tiles_in_chunk-") for key in keys) == 2
    assert sum(key.startswith("_prepare_feature_points-") for key in keys) == 2
    interpolation_workers = {
        task["worker"]
        for task in stream.data
        if str(task["key"]).startswith("_feature_elevation_over_chunk-")
    }
    assert interpolation_workers == set(addresses)
