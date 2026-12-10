# -*- coding: utf-8 -*-
"""
pytest configuration file for GeoFabrics tests.

IMPORTANT: Import pdal FIRST on Windows to avoid DLL loading conflicts
with GDAL-dependent libraries. This must run before any test modules are loaded.
See: https://github.com/PDAL/PDAL/issues/4408
"""

import pdal  # noqa: F401

import gc
import re
import weakref
from collections import defaultdict
from contextlib import ExitStack

import pytest
import rioxarray
import rioxarray._io
import xarray

from geofabrics import processor
from tests import base_test

_reports_key = pytest.StashKey()
_raster_cleanup_key = pytest.StashKey()


def pytest_collection_modifyitems(items):
    for item in items:
        if item.get_closest_marker("live_osm"):
            flaky = item.get_closest_marker("flaky")
            if flaky is not None:
                options = {**flaky.kwargs, "reruns": 2, "reruns_delay": 120}
                item.add_marker(pytest.mark.flaky(**options), append=False)


def _query_overpass_with_extra_attempt(original_query, query, logger, date=None):
    try:
        return original_query(query, logger, date=date)
    except ConnectionError as error:
        if str(error) != "Did not successfully download the OSM data in 3 attempts.":
            raise
        logger.warning(
            "Live OSM test: retrying the exhausted request once more in 10 seconds.",
            exc_info=True,
        )
        processor.time.sleep(10)

    try:
        overpass = processor.OSMPythonTools.overpass.Overpass()
        kwargs = {"timeout": 60}
        if date is not None:
            kwargs["date"] = date
        return overpass.query(query, **kwargs)
    except Exception as error:
        if not processor._is_retryable_overpass_error(error):
            raise
        raise ConnectionError(
            "Did not successfully download the OSM data in 4 attempts."
        ) from error


@pytest.fixture(scope="class", autouse=True)
def _extra_live_osm_attempt(request):
    """Add the live-OSM request attempt and release raster sources between runs."""
    if not request.node.get_closest_marker("live_osm"):
        yield
        return

    original_query = processor._query_overpass
    original_open = rioxarray.open_rasterio
    resources = weakref.WeakValueDictionary()

    def release_rasters():
        try:
            with ExitStack() as cleanup:
                for resource in list(resources.values()):
                    cleanup.callback(resource.close)
        finally:
            resources.clear()
            gc.collect()

    def open_raster(*args, **kwargs):
        source = original_open(*args, **kwargs)
        resources[id(source)] = source
        if isinstance(source, xarray.DataArray):
            # Lazy graphs can retain a manager after the source array is gone.
            manager = source.rio._manager
            if manager is not None:
                resources[id(manager)] = manager
        return source

    request.node.stash[_raster_cleanup_key] = release_rasters
    with pytest.MonkeyPatch.context() as monkeypatch:

        def query_with_extra_attempt(query, logger, date=None):
            return _query_overpass_with_extra_attempt(
                original_query, query, logger, date
            )

        monkeypatch.setattr(processor, "_query_overpass", query_with_extra_attempt)
        monkeypatch.setattr(rioxarray, "open_rasterio", open_raster)
        monkeypatch.setattr(rioxarray.rioxarray, "open_rasterio", open_raster)
        monkeypatch.setattr(rioxarray._io, "open_rasterio", open_raster)
        try:
            yield
        finally:
            release_rasters()
            del request.node.stash[_raster_cleanup_key]


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    reports = item.stash.setdefault(_reports_key, {})
    reports[report.when] = report
    if (
        report.failed
        and call.excinfo is not None
        and isinstance(call.excinfo.value, ConnectionError)
        and re.fullmatch(
            r"Did not successfully download the OSM data in \d+ attempts\.",
            str(call.excinfo.value),
        )
    ):
        cls = item.getparent(pytest.Class)
        if cls is not None:
            release_rasters = cls.stash.get(_raster_cleanup_key, None)
            if release_rasters is not None:
                release_rasters()


def pytest_sessionfinish(session, exitstatus):
    classes = defaultdict(list)
    for item in session.items:
        cls = item.cls
        if cls is not None and issubclass(cls, base_test.Test):
            classes[cls].append(item.stash.get(_reports_key, {}))

    for cls, reports_by_item in classes.items():
        if (
            all("teardown" in reports for reports in reports_by_item)
            and all(
                not report.failed
                for reports in reports_by_item
                for report in reports.values()
            )
            and any(
                reports.get("call") is not None and reports["call"].passed
                for reports in reports_by_item
            )
        ):
            gc.collect()
            cls.clean_data_folder()
