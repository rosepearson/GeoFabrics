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
