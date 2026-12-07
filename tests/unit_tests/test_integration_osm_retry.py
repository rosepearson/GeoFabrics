import logging
from pathlib import Path
import urllib.error
from unittest.mock import Mock, call

import pytest

from geofabrics import processor
from tests.conftest import _query_overpass_with_extra_attempt

pytest_plugins = ("pytester",)


def test_extra_live_osm_attempt_preserves_options_and_recovers(monkeypatch):
    overpass = Mock()
    overpass.query.side_effect = [urllib.error.URLError("temporary")] * 3 + ["result"]
    sleep = Mock()
    monkeypatch.setattr(
        processor.OSMPythonTools.overpass, "Overpass", Mock(return_value=overpass)
    )
    monkeypatch.setattr(processor.time, "sleep", sleep)
    monkeypatch.setattr(processor.random, "uniform", lambda start, end: 0)

    result = _query_overpass_with_extra_attempt(
        processor._query_overpass, "query", logging.getLogger(__name__), date="2020"
    )

    assert result == "result"
    assert overpass.query.call_args_list == [call("query", timeout=60, date="2020")] * 4
    assert sleep.call_args_list == [call(2), call(4), call(10)]


@pytest.mark.parametrize("final_status", [400, 502])
def test_extra_live_osm_attempt_preserves_failure(monkeypatch, final_status):
    retryable = urllib.error.HTTPError("https://example.invalid", 502, "", {}, None)
    final = urllib.error.HTTPError(
        "https://example.invalid", final_status, "", {}, None
    )
    overpass = Mock()
    overpass.query.side_effect = [retryable] * 3 + [final]
    monkeypatch.setattr(
        processor.OSMPythonTools.overpass, "Overpass", Mock(return_value=overpass)
    )
    monkeypatch.setattr(processor.time, "sleep", Mock())

    expected_error = urllib.error.HTTPError if final_status == 400 else ConnectionError
    with pytest.raises(expected_error) as caught:
        _query_overpass_with_extra_attempt(
            processor._query_overpass, "query", logging.getLogger(__name__)
        )

    assert overpass.query.call_count == 4
    if final_status == 400:
        assert caught.value is final
    else:
        assert (
            str(caught.value)
            == "Did not successfully download the OSM data in 4 attempts."
        )
        assert caught.value.__cause__ is final


@pytest.mark.parametrize(
    "error", [ConnectionError("unrelated connection"), ValueError("invalid query")]
)
def test_extra_live_osm_attempt_does_not_retry_other_errors(monkeypatch, error):
    original = Mock(side_effect=error)
    factory = Mock()
    monkeypatch.setattr(processor.OSMPythonTools.overpass, "Overpass", factory)

    with pytest.raises(type(error)) as caught:
        _query_overpass_with_extra_attempt(
            original, "query", logging.getLogger(__name__)
        )

    assert caught.value is error
    original.assert_called_once()
    factory.assert_not_called()


def test_live_osm_retry_policy_applies_during_class_setup(pytester):
    repo_root = Path(__file__).resolve().parent.parent.parent
    pytester.makeini("[pytest]\nmarkers =\n    live_osm: live OSM test\n")
    pytester.makeconftest(
        f"import sys\nsys.path.insert(0, {str(repo_root)!r})\n"
        "pytest_plugins = ['tests.conftest']\n"
        "\n"
        "def pytest_collection_finish(session):\n"
        "    item = session.items[0]\n"
        "    mark = item.get_closest_marker('flaky')\n"
        "    assert mark.kwargs['reruns'] == 2\n"
        "    assert mark.kwargs['reruns_delay'] == 120\n"
        "    assert 'ConnectionError' in mark.kwargs['only_rerun']\n"
    )
    pytester.makepyfile("""
        import logging
        import unittest
        import urllib.error
        from unittest.mock import Mock

        import pytest
        from geofabrics import processor
        from tests.base_test import Test as Base

        overpass = Mock()
        overpass.query.side_effect = [urllib.error.URLError('temporary')] * 3 + ['ok']
        processor.OSMPythonTools.overpass.Overpass = lambda: overpass
        processor.time.sleep = lambda seconds: None

        @pytest.mark.live_osm
        class TestLive(Base):
            @classmethod
            def setUpClass(cls):
                cls.answer = processor._query_overpass('query', logging.getLogger(__name__))

            def test_query(self):
                self.assertEqual(self.answer, 'ok')
                self.assertEqual(overpass.query.call_count, 4)

            @classmethod
            def clean_data_folder(cls):
                pass
        """)

    result = pytester.runpytest_subprocess("-q")
    result.assert_outcomes(passed=1)


def test_integration_reruns_only_exhausted_osm_downloads(pytester):
    repo_root = Path(__file__).resolve().parent.parent.parent
    pytester.makeini("[pytest]\nmarkers =\n    live_osm: live OSM test\n")
    pytester.makeconftest(
        f"import sys\nsys.path.insert(0, {str(repo_root)!r})\n"
        "pytest_plugins = ['tests.conftest']\n"
        "\n"
        "def pytest_collection_finish(session):\n"
        "    for item in session.items:\n"
        "        mark = item.get_closest_marker('flaky')\n"
        "        if mark is not None:\n"
        "            mark.kwargs['reruns_delay'] = 0\n"
    )
    pytester.makepyfile("""
        import json
        from pathlib import Path
        import urllib.error
        import pytest
        from tests.base_test import Test as Base

        # This subprocess exercises synthetic failures, so skip its retry waits.
        for mark in Base.pytestmark:
            if mark.name == "flaky":
                mark.kwargs["reruns_delay"] = 0

        class Case(Base):
            @classmethod
            def setUpClass(cls):
                cls.test_path = Path(__file__).parent / cls.__name__
                (cls.test_path / "data").mkdir(parents=True, exist_ok=True)
                (cls.test_path / "instruction.json").write_text(json.dumps({}))
                super().setUpClass()
                counter = cls.test_path / "attempts.txt"
                attempt = int(counter.read_text()) + 1 if counter.exists() else 1
                counter.write_text(str(attempt))
                (cls.results_dir / "partial.txt").write_text("result")
                if cls.__name__ == "TestPersistent" or (
                    cls.__name__ == "TestTransient" and attempt == 1
                ):
                    raise ConnectionError(
                        "Did not successfully download the OSM data in 3 attempts."
                    ) from urllib.error.URLError("temporary outage")
                if cls.__name__ == "TestLiveTransient" and attempt < 3:
                    raise ConnectionError(
                        "Did not successfully download the OSM data in 4 attempts."
                    ) from urllib.error.URLError("temporary outage")
                if cls.__name__ == "TestPermanent":
                    raise ValueError("invalid OSM query")
                if cls.__name__ == "TestUnrelatedConnection":
                    raise ConnectionError("unrelated download failure")

        class TestTransient(Case):
            def test_example(self):
                pass

        class TestPersistent(Case):
            def test_example(self):
                pass

        @pytest.mark.live_osm
        class TestLiveTransient(Case):
            def test_example(self):
                pass

        class TestPermanent(Case):
            def test_example(self):
                pass

        @pytest.mark.live_osm
        class TestUnrelatedConnection(Case):
            def test_example(self):
                pass

        @pytest.mark.live_osm
        class TestAssertion(Case):
            def test_example(self):
                self.fail(
                    "Did not successfully download the OSM data in 3 attempts."
                )

        class TestSuccess(Case):
            def test_example(self):
                pass
        """)

    result = pytester.runpytest_subprocess("-q")
    result.assert_outcomes(passed=3, failed=1, errors=3)

    for name in ("TestTransient", "TestPersistent"):
        assert (pytester.path / name / "attempts.txt").read_text() == "2"
    assert (pytester.path / "TestLiveTransient" / "attempts.txt").read_text() == "3"
    for name in (
        "TestPermanent",
        "TestUnrelatedConnection",
        "TestAssertion",
        "TestSuccess",
    ):
        assert (pytester.path / name / "attempts.txt").read_text() == "1"
    for name in ("TestTransient", "TestLiveTransient", "TestSuccess"):
        assert not (pytester.path / name / "data" / "results").exists()
    for name in (
        "TestPersistent",
        "TestPermanent",
        "TestUnrelatedConnection",
        "TestAssertion",
    ):
        assert (pytester.path / name / "data" / "results" / "partial.txt").exists()


@pytest.mark.parametrize("retain_source", [False, True])
def test_live_osm_retry_releases_raster_sources(pytester, retain_source):
    repo_root = Path(__file__).resolve().parent.parent.parent
    pytester.makeini("[pytest]\nmarkers =\n    live_osm: live OSM test\n")
    pytester.makeconftest(
        f"import sys\nsys.path.insert(0, {str(repo_root)!r})\n"
        "pytest_plugins = ['tests.conftest']\n"
        "\n"
        "def pytest_collection_finish(session):\n"
        "    for item in session.items:\n"
        "        item.get_closest_marker('flaky').kwargs['reruns_delay'] = 0\n"
    )
    pytester.makepyfile("""
        retain_source = RETAIN_SOURCE
        from pathlib import Path
        import gc
        import weakref
        import numpy
        import pytest
        import rioxarray
        import xarray
        from tests.base_test import Test as Base

        retained = []
        sources = []
        closed = []

        @pytest.mark.live_osm
        class TestLive(Base):
            @classmethod
            def setUpClass(cls):
                path = Path(__file__).with_suffix('.nc')
                if retained:
                    assert len(closed) == int(retain_source)
                    # Keep the lazy failed-attempt dataset alive, like a retained traceback.
                    path.unlink()
                xarray.Dataset(
                    {
                        name: (('y', 'x'), numpy.ones((2, 2), dtype='float32'))
                        for name in ('z', 'data_source', 'lidar_source')
                    },
                    coords={'x': [0., 1.], 'y': [1., 0.]},
                ).to_netcdf(path, engine='netcdf4')
                source = rioxarray.rioxarray.open_rasterio(path, masked=True, chunks=True)
                original_close = source._close
                def close():
                    closed.append(True)
                    original_close()
                source.set_close(close)
                if retain_source:
                    sources.append(source)
                derived = source.where(source.notnull())
                derived.close()
                retained.append(derived)
                if not retain_source:
                    reference = weakref.ref(source)
                    del source, original_close, close
                    gc.collect()
                    assert reference() is None, 'cleanup tracker retained the source'
                if len(retained) == 1:
                    raise ConnectionError(
                        'Did not successfully download the OSM data in 4 attempts.'
                    )

            def test_result(self):
                assert len(retained) == 2
                assert len(closed) == int(retain_source)

            @classmethod
            def clean_data_folder(cls):
                assert len(closed) == 2 * int(retain_source)
                Path(__file__).with_suffix('.nc').unlink()
        """.replace("RETAIN_SOURCE", repr(retain_source)))
    result = pytester.runpytest_subprocess("-q")
    result.assert_outcomes(passed=1)


def test_live_osm_tracking_allows_same_run_raster_reuse(pytester):
    repo_root = Path(__file__).resolve().parent.parent.parent
    pytester.makeini("[pytest]\nmarkers =\n    live_osm: live OSM test\n")
    pytester.makeconftest(
        f"import sys\nsys.path.insert(0, {str(repo_root)!r})\n"
        "pytest_plugins = ['tests.conftest']\n"
    )
    pytester.makepyfile("""
        import gc
        import numpy
        import pytest
        import rioxarray
        import xarray

        @pytest.mark.live_osm
        class TestLive:
            def test_reuse(self, tmp_path):
                path = tmp_path / 'raw_lidar.nc'
                output = tmp_path / 'output.nc'
                data = xarray.Dataset(
                    {
                        name: (('y', 'x'), numpy.ones((2, 2), dtype='float32'))
                        for name in ('z', 'data_source', 'lidar_source')
                    },
                    coords={'x': [0., 1.], 'y': [1., 0.]},
                )

                def load_and_save():
                    source = rioxarray.rioxarray.open_rasterio(
                        path, masked=True, chunks={'x': 1, 'y': 1}
                    )
                    derived = source.where(source.notnull())
                    derived.to_netcdf(output, engine='netcdf4')
                    derived.close()

                for _ in range(2):
                    data.to_netcdf(path, engine='netcdf4')
                    load_and_save()
                    gc.collect()
                    path.unlink()
        """)
    result = pytester.runpytest_subprocess("-q")
    result.assert_outcomes(passed=1)
