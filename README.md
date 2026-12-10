# GeoFabrics

![Tests](https://github.com/rosepearson/GeoFabrics/actions/workflows/tests.yml/badge.svg?branch=main)

The `geofabrics` package includes routines and classes for combining point (i.e. LiDAR), vector (i.e. catchment of interest, infrastructure), and raster (i.e. reference DEM) to generate a hydrologically conditioned raster.

A peer-reviewed journal article of the package and methodogy can be found at: [https://www.sciencedirect.com/science/article/pii/S1364815223002281](https://www.sciencedirect.com/science/article/pii/S1364815223002281). This is sadly not Open Access. Please email rose.pearson@niwa.co.nz if you would like a copy of the article.

## Installation
`geofabrics` is avaliable on [conda-forge](https://anaconda.org/conda-forge/geofabrics) and [PyPI](https://pypi.org/project/geofabrics/). Conda is recommended due to difficulties installing geopandas (a dependency) with pip on Windows. See the [Wiki Install Instructions](https://github.com/rosepearson/GeoFabrics/wiki/Package-Install-Instructions) for more information.

## General workflow

![DEM_generation_workflow](https://user-images.githubusercontent.com/22883860/161160412-eef14d39-ed92-4998-838a-15176052afb9.png)

OpenStreetMap downloads retry transient Overpass failures up to three times, with
short increasing delays. Persistent failures are reported with their underlying error.

Chunked LiDAR reads use a rectangular search-radius halo around each chunk,
avoiding the loss of valid neighbours at approximated rounded corners.
Interpolation still uses the configured circular search radius, and catchment
clipping is unchanged. This corrects a source of chunk-size-dependent elevations
and roughness, so affected boundary cells may differ from earlier outputs.

LiDAR loading for DEM and roughness generation streams through PDAL in batches of
100,000 input points, retaining only coordinates and classification. Readers are
released before the retained batches are concatenated, and a single batch needs
no concatenation copy. Interpolation still requires the retained point cloud in
memory; streaming does not provide spatially indexed reads of ordinary LAZ files.
This requires PDAL Python bindings 3.5.0 or newer (`python-pdal` on conda-forge,
`pdal` on PyPI). The general-purpose `read_file_with_pdal` reader remains eager
and retains all dimensions.

Geometry masks use a broadcast constant rather than a full floating-point fill
raster, retaining the existing clipping and NoData behaviour. Ocean-edge sampling
reuses Boolean mask buffers and extracts retained elevations directly when no
downsampling is needed, avoiding a full masked elevation raster. Raster
save/reload checkpoints are unchanged.

For chunked coarse-DEM gap filling, interpolation reads bounded source windows
only for target chunks with eligible gaps and evaluates only those gap cells.
The existing linear interpolation, geometry clipping and gap buffer are retained.
Aligned grids, unchunked interpolation and patches placed on top use their
existing paths. Patches with no data in the requested bounding box or a
one-dimensional clipped result are skipped with a warning; other clipping and
masking errors are reported.

## Documentation
### Wiki
For detailed instructions on installation, usage, and testing please check out the repo [wiki](https://github.com/rosepearson/GeoFabrics/wiki).

Run the standalone unit and test-infrastructure checks with
`python -m pytest tests/unit_tests`. Run `pytest` for the full suite.
CI also runs integration tests in separate groups:

- `pytest --ignore=tests/unit_tests -m "not live_osm"` for integration tests without live OSM.
- `pytest --ignore=tests/unit_tests -m "live_osm"` for integration tests that may query live OSM.

The other integration tests can still depend on external services. Live OSM
failures remain visible failures of the workflow.

Install the `dev` extras to enable integration-test retries with
`pytest-rerunfailures`. Non-live integration tests are rerun once, after a
10-second delay, only when transient OSM downloads exhaust the processor's
attempts. Live-OSM tests make one additional test-only request attempt, then
can rerun twice with 120 seconds between reruns. Assertion failures and
unrelated errors are not rerun, and production retries are unchanged.
Live-OSM tests explicitly close raster sources and run garbage collection after
exhausted OSM failures, before a rerun, and again at class teardown. This avoids
Windows file locks when failed attempts retain lazy datasets in tracebacks.
Tracking uses weak references so it does not keep otherwise-unused raster
sources open or prevent temporary filenames being reused within a run.

### API documentation
For auto-generated API documentation, checkout the repo [pages](https://rosepearson.github.io/GeoFabrics).

## Contributions
Please see our [Issue Tracker](https://github.com/rosepearson/GeoFabrics/issues) for details on coming features and additions to the software.

There is no current expectations of contributions to this project. We accept input in code reviews now. If you would like to be involved in the project, please contact the maintainer.

### License
[GNU GPL](https://github.com/rosepearson/GeoFabrics/LICENSE)

### Contacts
Maintainer: Rose Pearson @rosepearson rose.pearson@niwa.co.nz

### Contributors
<!-- readme: collaborators,contributors -start -->
<table>
<tr>
    <td align="center">
        <a href="https://github.com/jennan">
            <img src="https://avatars.githubusercontent.com/u/2003548?v=4" width="100;" alt="jennan"/>
            <br />
            <sub><b>Maxime Rio</b></sub>
        </a>
    </td>
    <td align="center">
        <a href="https://github.com/CyprienBosserelle">
            <img src="https://avatars.githubusercontent.com/u/3713631?v=4" width="100;" alt="CyprienBosserelle"/>
            <br />
            <sub><b>Cyprien Bosserelle</b></sub>
        </a>
    </td>
    <td align="center">
        <a href="https://github.com/rosepearson">
            <img src="https://avatars.githubusercontent.com/u/22883860?v=4" width="100;" alt="rosepearson"/>
            <br />
            <sub><b>Rose Pearson</b></sub>
        </a>
    </td>
    <td align="center">
        <a href="https://github.com/LukeParky">
            <img src="https://avatars.githubusercontent.com/u/41398636?v=4" width="100;" alt="LukeParky"/>
            <br />
            <sub><b>Luke Parkinson</b></sub>
        </a>
    </td>
    <td align="center">
        <a href="https://github.com/Martin20494">
            <img src="https://avatars.githubusercontent.com/u/55137629?v=4" width="100;" alt="Martin20494"/>
            <br />
            <sub><b>Martin Nguyen</b></sub>
        </a>
    </td>
    <td align="center">
        <a href="https://github.com/AliceHarang">
            <img src="https://avatars.githubusercontent.com/u/82012970?v=4" width="100;" alt="AliceHarang"/>
            <br />
            <sub><b>Alice Harang</b></sub>
        </a>
    </td></tr>
<tr>
    <td align="center">
        <a href="https://github.com/Pooja3894">
            <img src="https://avatars.githubusercontent.com/u/86580534?v=4" width="100;" alt="Pooja3894"/>
            <br />
            <sub><b>PoojaKhosla</b></sub>
        </a>
    </td>
    <td align="center">
        <a href="https://github.com/xandercai">
            <img src="https://avatars.githubusercontent.com/u/16149053?v=4" width="100;" alt="xandercai"/>
            <br />
            <sub><b>Xander Cai</b></sub>
        </a>
    </td>
    <td align="center">
        <a href="https://github.com/kinow">
            <img src="https://avatars.githubusercontent.com/u/304786?v=4" width="100;" alt="kinow"/>
            <br />
            <sub><b>Bruno P. Kinoshita</b></sub>
        </a>
    </td></tr>
</table>
<!-- readme: collaborators,contributors -end -->
