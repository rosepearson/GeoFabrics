import numpy
import pytest
import scipy.spatial

from geofabrics import dem


@pytest.fixture
def samples():
    points = numpy.empty(6, dtype=[("X", float), ("Y", float), ("Z", float)])
    points["X"] = [0, 2, 0, 2, 1, 1]
    points["Y"] = [0, 0, 2, 2, 1, 1]
    points["Z"] = [2, 4, 6, 8, 3, 5]
    queries = numpy.array([[0.5, 0.5], [1, 1], [1.5, 0.5], [100, 100], [0.5, 1.5]])
    return points, queries


@pytest.fixture
def small_batches(monkeypatch):
    original_tree = scipy.spatial.KDTree
    batch_sizes = []

    class RecordingTree(original_tree):
        def query_ball_point(self, x, *args, **kwargs):
            batch_sizes.append(len(x))
            return super().query_ball_point(x, *args, **kwargs)

    monkeypatch.setattr(dem, "NEIGHBOUR_QUERY_BATCH_SIZE", 2)
    monkeypatch.setattr(dem.scipy.spatial, "KDTree", RecordingTree)
    return batch_sizes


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
@pytest.mark.parametrize("eps", [0, 0.2])
def test_elevation_batches_match_full_query(samples, small_batches, method, eps):
    points, queries = samples
    options = {
        "radius": 2,
        "raster_type": numpy.float32,
        "method": method,
        "strict": True,
        "kernel": "linear",
    }
    xy = numpy.column_stack((points["X"], points["Y"]))
    tree = scipy.spatial.KDTree(xy)
    indices = tree.query_ball_point(queries, r=options["radius"], eps=eps)
    expected = numpy.array(
        [
            dem.point_elevation(points["Z"][near], tree.data[near], point, options)
            for near, point in zip(indices, queries)
        ],
        dtype=options["raster_type"],
    )
    small_batches.clear()

    result = dem.elevation_from_points(points, queries, options, eps=eps)

    numpy.testing.assert_array_equal(result, expected)
    assert small_batches == [2, 2, 1]


@pytest.mark.parametrize("eps", [0, 0.2])
def test_roughness_batches_match_full_query(samples, small_batches, eps):
    points, queries = samples
    ground = numpy.array([0, 2, 3, 4, numpy.nan])
    options = {
        "radius": 2,
        "raster_type": numpy.float32,
        "parameters": {"std": 0.5, "mean": 0.2},
    }
    tree = scipy.spatial.KDTree(numpy.column_stack((points["X"], points["Y"])))
    indices = tree.query_ball_point(queries, r=options["radius"], eps=eps)
    expected = numpy.zeros(len(queries), dtype=options["raster_type"])
    for i, (near, elevation) in enumerate(zip(indices, ground)):
        if len(near) == 0:
            expected[i] = numpy.nan
        else:
            heights = points["Z"][near]
            expected[i] = max(
                numpy.std(heights) * options["parameters"]["std"],
                (numpy.mean(heights) - elevation) * options["parameters"]["mean"],
            )
    small_batches.clear()

    result = dem.roughness_from_points(points, queries, ground, options, eps=eps)

    numpy.testing.assert_array_equal(result, expected)
    assert small_batches == [2, 2, 1]


@pytest.mark.parametrize("count", [0, 1, 2, 4])
def test_batch_boundaries_and_empty_queries(samples, small_batches, count):
    points, queries = samples
    queries = queries[:count]
    options = {
        "radius": 2,
        "raster_type": numpy.float32,
        "method": "mean",
        "parameters": {"std": 1, "mean": 1},
    }
    ground = numpy.zeros(count)
    elevation = dem.elevation_from_points(points, queries, options)
    roughness = dem.roughness_from_points(points, queries, ground, options)
    expected_batches = [min(2, count - start) for start in range(0, count, 2)]

    assert small_batches == expected_batches * 2
    assert elevation.shape == roughness.shape == (count,)
    assert elevation.dtype == roughness.dtype == numpy.dtype(numpy.float32)


@pytest.mark.parametrize(
    "queries",
    [numpy.array([]), numpy.empty((0, 3)), numpy.zeros((2, 1))],
)
def test_invalid_query_shape_raises(samples, queries):
    points, _ = samples
    options = {
        "radius": 1,
        "raster_type": numpy.float32,
        "method": "mean",
        "parameters": {"std": 1, "mean": 1},
    }

    with pytest.raises(ValueError, match=r"xy_out must have shape \(n, 2\)"):
        dem.elevation_from_points(points, queries, options)
    with pytest.raises(ValueError, match=r"xy_out must have shape \(n, 2\)"):
        dem.roughness_from_points(points, queries, numpy.zeros(len(queries)), options)


@pytest.mark.parametrize("include_radius", [False, True])
def test_empty_query_returns_without_building_tree(
    samples, monkeypatch, include_radius
):
    points, _ = samples
    queries = numpy.empty((0, 2))
    options = {
        "raster_type": numpy.float32,
        "method": "mean",
        "parameters": {"std": 1, "mean": 1},
    }
    if include_radius:
        options["radius"] = "invalid"

    def unexpected_tree(*args, **kwargs):
        pytest.fail("A tree should not be built for an empty query")

    monkeypatch.setattr(dem.scipy.spatial, "KDTree", unexpected_tree)
    elevation = dem.elevation_from_points(points, queries, options, eps="invalid")
    roughness = dem.roughness_from_points(
        points, queries, numpy.array([]), options, eps="invalid"
    )

    assert elevation.shape == roughness.shape == (0,)
    assert elevation.dtype == roughness.dtype == numpy.dtype(numpy.float32)


@pytest.mark.parametrize("query_count, ground_count", [(0, 1), (2, 1)])
def test_roughness_rejects_mismatched_ground_length(samples, query_count, ground_count):
    points, _ = samples
    queries = numpy.zeros((query_count, 2))
    ground = numpy.zeros(ground_count)

    with pytest.raises(
        ValueError, match="xy_out and xy_ground arrays differ in length"
    ):
        dem.roughness_from_points(
            points, queries, ground, {"raster_type": numpy.float32}
        )


def test_default_batch_limit_with_empty_point_cloud(samples, monkeypatch):
    points, _ = samples
    count = dem.NEIGHBOUR_QUERY_BATCH_SIZE + 1
    queries = numpy.zeros((count, 2))
    ground = numpy.zeros(count)
    options = {
        "radius": 1,
        "raster_type": numpy.float32,
        "method": "mean",
        "parameters": {"std": 1, "mean": 1},
    }
    original_tree = scipy.spatial.KDTree
    batch_sizes = []

    class RecordingTree(original_tree):
        def query_ball_point(self, x, *args, **kwargs):
            batch_sizes.append(len(x))
            return super().query_ball_point(x, *args, **kwargs)

    monkeypatch.setattr(dem.scipy.spatial, "KDTree", RecordingTree)

    elevation = dem.elevation_from_points(points[:0], queries, options)
    roughness = dem.roughness_from_points(points[:0], queries, ground, options)

    assert batch_sizes == [count - 1, 1, count - 1, 1]
    assert numpy.isnan(elevation).all()
    assert numpy.isnan(roughness).all()
