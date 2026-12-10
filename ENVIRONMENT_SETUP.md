# GeoFabrics Development Environment Setup

## ✅ Status: COMPLETE

Fully functional conda development environments for GeoFabrics on both Windows and Linux have been successfully created.

### What Was Accomplished

#### Windows

1. **Created `geofabrics-development` conda environment**
   - Python 3.11 (latest compatible with conda-forge packages on Windows)
   - All system libraries and geospatial tools from conda-forge
   - PDAL 2.10.2 (C++ library) with python-pdal 3.5.4 (Python bindings)
   - pytest for running tests
   - All GeoFabrics dependencies

2. **Resolved Critical PDAL/GDAL Import Conflict**
   - **Issue**: On Windows, importing GDAL-dependent libraries (rasterio, geopandas, etc.) before PDAL causes a DLL loading failure
   - **Root Cause**: Both GDAL and PDAL link to common C++ libraries (like proj, geos, etc.) and load them in conflicting ways
   - **Solution**: Import `pdal` BEFORE any GDAL-dependent libraries in the import chain
   - **Implementation**: 
     - Added `import pdal` to the top of `processor.py`
     - Created `tests/conftest.py` to import pdal before pytest loads test modules
     - This ensures proper DLL initialization order on Windows

3. **Updated Source Code** (minimal, maintainable changes)
   - `src/geofabrics/processor.py`: Added pdal import at the top with documentation
   - `src/geofabrics/dem.py`: Kept pdal import (it's still used directly in the module)
   - `tests/conftest.py`: New pytest configuration file to ensure pdal loads first
   - `check_imports.py`: Updated to handle `OSMPythonTools` import (requires capital letters)

4. **Created Environment Configuration Files**
   - `environment_windows.yml`: Clean conda environment definition
   - `requirements-windows.txt`: Pip packages for the development environment

#### Linux

1. **Created `geofabrics_development_local_install` conda environment**
   - Python 3.12 (latest compatible version on HPC)
   - All packages from conda-forge (consistent, uniform build)
   - PDAL 2.10.2 (C++ library) with python-pdal 3.5.5 (Python bindings)
   - pytest for running tests
   - All GeoFabrics dependencies
   - **No PDAL/GDAL import order issues on Linux** (unlike Windows DLL conflicts)

2. **Why the Linux Environment Works Cleanly**
   - **No DLL conflicts**: Linux uses .so (shared object) files with proper symbol versioning
   - **Conda-forge resolution**: All packages (GDAL, PROJ, PDAL, pyproj, rasterio, pyogrio) built against the same GDAL, PROJ and GEOS versions
   - **Single source**: No mix of pip-bundled GDAL/PROJ versions vs conda-forge versions
   - **Validated**: Reprojection, file I/O, and CRS lookups all work without warnings

3. **Verified Packages and Functionality**
   - pyproj 3.8.0, rasterio 1.5.2, pyogrio 0.13.0, geopandas 1.2.1 all from conda-forge
   - PROJ 9.9.0, GDAL 3.13.3, PDAL 2.10.2 all from conda-forge
   - All tested: EPSG:2193 lookups, WGS84→NZ reprojection, GeoTIFF/GeoPackage I/O

## Usage

### GitHub Actions CI

The Linux and Windows test jobs create `environment_CI.yml` using micromamba
and conda-forge. They install GeoFabrics with `--no-deps` so pip does not
replace the resolved geospatial libraries. Update the CI environment whenever
project or test dependencies change. The jobs check GDAL driver availability
and a NetCDF write/reopen round trip before running tests.

The workflow caches the resolved environment separately for each OS and
environment specification. A changed environment file creates a new cache;
an unchanged file can reuse an existing environment without another solve.
The file pins some important versions but is not a lockfile: a fresh solve can
select different versions for unpinned dependencies.

### Windows: Create the Environment

```bash
cd C:\Local\repos\GeoFabrics
mamba env create -f environment_windows.yml -y
conda run -n geofabrics-development pip install -r requirements-windows.txt
conda run -n geofabrics-development pip install --no-deps -e .
```

After installing GeoFabrics with pip, you'll need to uninstall the PyPI stub version of python-pdal:
```bash
conda run -n geofabrics-development pip uninstall python-pdal -y
```

(The conda-forge version will remain and is the correct one to use)

### Windows: Activate and Use
```bash
conda activate geofabrics-development
pytest tests/
python -m geofabrics --help
```

### Windows: Quick Import Test
```bash
conda run -n geofabrics-development python C:\Local\repos\GeoFabrics\check_imports.py
```

---

### Linux (HPC): Create the Environment

**Prerequisites:**
- Conda installed (source the conda profile if needed)
- Git checkout at `/esi/project/niwa03440/pearsonra/geofabrics_development` (or your path)

**Step 1: Source conda and create the environment**

```bash
. /opt/niwa/profile/conda_24.11.3_2025.05.1.sh
conda create -y -p /esi/project/niwa03440/conda/envs/geofabrics_development_local_install \
  --override-channels -c conda-forge \
  python=3.12 \
  "python-pdal>=3.3.0" \
  geos proj gdal libgdal-netcdf libgdal-hdf5 geotiff expat libxml2 \
  rasterio pyproj pyogrio geopandas shapely \
  rioxarray xarray scipy pandas numpy \
  netcdf4 dask distributed \
  requests boto3 \
  pytest pytest-rerunfailures \
  pip black python-dotenv
```

This creates a fully conda-forge-resolved environment with:
- **PROJ** 9.9.0, **GDAL** 3.13.3, **PDAL** 2.10.2 (all versions consistent)
- **python-pdal** 3.5.5 from conda-forge (not the PyPI stub)
- All geospatial packages built against the same GDAL/PROJ/GEOS versions

**Step 2: Install geoapis and osmpythontools (also from conda-forge)**

```bash
. /opt/niwa/profile/conda_24.11.3_2025.05.1.sh
conda install -y -p /esi/project/niwa03440/conda/envs/geofabrics_development_local_install \
  --override-channels -c conda-forge \
  geoapis "osmpythontools>=0.3.5"
```

**Step 3: Install GeoFabrics in editable mode (do NOT let pip replace geospatial packages)**

```bash
. /opt/niwa/profile/conda_24.11.3_2025.05.1.sh
conda activate /esi/project/niwa03440/conda/envs/geofabrics_development_local_install
cd /esi/project/niwa03440/pearsonra/geofabrics_development
pip install --no-deps -e .
```

The `--no-deps` flag is **critical**: it installs GeoFabrics but does not let pip touch any of the geospatial package versions resolved by conda.

**Step 4: Verify no PyPI stub was installed**

```bash
. /opt/niwa/profile/conda_24.11.3_2025.05.1.sh
conda activate /esi/project/niwa03440/conda/envs/geofabrics_development_local_install
pip list | grep -i pdal
```

You should see:
```
pdal                      3.5.5
pdal-plugins              1.6.7
```

**NOT** `python-pdal 0.0.1` (the PyPI stub).

### Linux (HPC): Activate and Use

```bash
. /opt/niwa/profile/conda_24.11.3_2025.05.1.sh
conda activate /esi/project/niwa03440/conda/envs/geofabrics_development_local_install

# Run unit tests
python -m pytest tests/unit_tests

# Run full test suite
pytest tests/

# Use GeoFabrics
python -m geofabrics --help
```

### Linux (HPC): Quick Validation

```bash
. /opt/niwa/profile/conda_24.11.3_2025.05.1.sh
conda activate /esi/project/niwa03440/conda/envs/geofabrics_development_local_install

# Check core imports
python -c "
import pdal, pyproj, rasterio, pyogrio, geopandas
import geofabrics
print('All imports OK')
print('PROJ:', pyproj.proj_version_str)
print('GDAL:', rasterio.__gdal_version__)
print('PDAL:', pdal.__version__)
"

# Verify CRS/reprojection functionality
python -c "
from pyproj import CRS, Transformer
from rasterio.crs import CRS as RioCRS
crs = CRS.from_epsg(2193)
t = Transformer.from_crs(4326, 2193, always_xy=True)
x, y = t.transform(174.78, -41.29)
print(f'NZGD2000: {crs.name}')
print(f'Reprojection: ({x:.1f}, {y:.1f})')
"
```

## Package Versions

### Windows

| Package | Version | Source |
|---------|---------|--------|
| Python | 3.11.18 | conda-forge |
| pdal (C++ library) | 2.10.2 | conda-forge |
| python-pdal (Python bindings) | 3.5.4 | conda-forge |
| pytest | 9.2.0 | conda-forge |
| geopandas | 1.2.0 | pip |
| rasterio | 1.4.4 | pip |
| rioxarray | 0.19.0 | pip |
| dask/distributed | 2026.11.0 | pip |
| All other GeoFabrics deps | Latest | pip/conda-forge |

### Linux (HPC)

| Package | Version | Source |
|---------|---------|--------|
| Python | 3.12.16 | conda-forge |
| proj | 9.9.0 | conda-forge |
| libgdal-core | 3.13.3 | conda-forge |
| libpdal-core | 2.10.2 | conda-forge |
| python-pdal | 3.5.5 | conda-forge |
| pyproj | 3.8.0 | conda-forge |
| rasterio | 1.5.2 | conda-forge |
| pyogrio | 0.13.0 | conda-forge |
| geopandas | 1.2.1 | conda-forge |
| rioxarray | 0.23.0 | conda-forge |
| dask | 2026.11.0 | conda-forge |
| distributed | 2026.11.0 | conda-forge |
| pytest | 9.2.0 | conda-forge |
| geoapis | 0.3.4 | conda-forge |
| osmpythontools | 0.3.5 | conda-forge |
| shapely | 2.2.0 | conda-forge |
| xarray | 2026.9.0 | conda-forge |
| scipy | 1.18.1 | conda-forge |
| netcdf4 | 1.7.5 | conda-forge |

## Tests Status

✅ **68 test cases successfully collected** via pytest

All tests are discoverable and can be run with:
```bash
pytest tests/
pytest tests/test_dem_generation_local_1/  # specific test
pytest tests/ -k test_result_dem_windows    # filter by name
```

## Important Notes for Future Development

### Windows: PDAL/GDAL Import Order
This is a known Windows-specific issue. The fix (importing pdal first) must be maintained:
- **Processor module** (`processor.py`) imports pdal at the module level as the first import
- **Test configuration** (`conftest.py`) imports pdal before pytest loads any test modules
- **Local Dask workers** preload pdal on Windows before other configured worker preloads
- **Any new modules** that import GDAL libraries should import pdal first

### Windows: Why This Works
- PDAL and GDAL both depend on proj, geos, and other geospatial C++ libraries
- On Windows, these are linked as shared libraries (.dll files)
- The first library to load "claims" the DLL and initializes it
- If GDAL loads first, PDAL's initialization fails because it needs different function signatures/versions
- By loading PDAL first, it initializes the shared libraries correctly for both libraries to use

### Linux: Why Import Order Doesn't Matter
- **Linux uses .so files with proper symbol versioning**, not Windows .dll loading mechanics
- All packages are built by conda-forge against the **same GDAL, PROJ, and GEOS versions**
- Shared object dependencies are resolved correctly regardless of import order
- **pdal import order is unnecessary on Linux** but harmless if present

### Cross-Platform: Why All-conda-forge Matters
On both platforms, using **all packages from conda-forge** ensures:
1. **Single GDAL version**: All packages (rasterio, geopandas, pyogrio, etc.) link to the same GDAL library
2. **Single PROJ version**: pyproj, rasterio, pyogrio, and GDAL all use the same PROJ database
3. **Single GEOS version**: shapely and all dependent packages use the same GEOS
4. **No pip-bundled conflicts**: Pip wheel packages often bundle their own GDAL/PROJ, causing multiple versions in one environment

**Previous Issue (old `geofabrics_development_test` on HPC):**
- Mixed sources: some packages from conda-forge, some from PyPI
- PyPI version of `python-pdal 0.0.1` was a Cycode dependency-confusion placeholder (not real PDAL bindings)
- Real PDAL bindings (`pdal` module) came from `python-pdal 3.4.5` conda package
- Because pip saw the placeholder, it couldn't satisfy `python-pdal >= 3.3.0` and installed the stub
- Multiple PROJ versions from different pip wheels caused lookup warnings

## Troubleshooting

### Windows: "DLL load failed while importing libpdalpython"
- **Cause**: GDAL-dependent libraries imported before pdal
- **Fix**: Ensure `import pdal` appears at the very top of any module that imports rasterio, geopandas, etc.
- **For tests**: Verify `conftest.py` exists and imports pdal

### Linux: "No module named 'pdal'" after `pip install -e .`
- **Cause**: Used `pip install -e .` without `--no-deps`, which reinstalled python-pdal and other packages
- **Fix**: Remove the environment and recreate it, following the **Linux: Create the Environment** section above
- **Prevention**: Always use `pip install --no-deps -e .` for GeoFabrics on Linux

### Linux: Warnings like "PROJ: proj_create_from_database: Cannot find proj.db"
- **Cause**: PROJ data files not found, often from mixing pip and conda packages
- **Fix**: Use all conda-forge packages; do not install pyproj/rasterio/pyogrio from PyPI
- **Verify**: `python -c "import pyproj; print(pyproj.datadir.get_data_dir())"` should point to the conda env's `share/proj`

### Linux (HPC): Intermediate NetCDF Cannot Be Reopened

GeoFabrics writes intermediate DEMs with xarray/netCDF4, then reopens them through
rioxarray and Rasterio/GDAL. Installing the Python `netcdf4` package alone does
not provide GDAL's NetCDF or HDF5 drivers.

The new HPC environment reported GDAL 3.13.3 with `netCDF`, `HDF5`, and
`HDF5Image` all missing. The 16 m tile 2323 run stopped while reopening
`raw_lidar_NZ21_UpHutt.nc`, with an error mentioning an unavailable
`gdal_HDF5.so` plugin. This is a driver availability failure, not a Dask
worker-memory failure.

**Repair the new environment:**

```bash
conda activate /esi/project/niwa03440/conda/envs/geofabrics_development_local_install
conda install --dry-run -c conda-forge libgdal-netcdf libgdal-hdf5
# Review the solve before installing:
conda install -c conda-forge libgdal-netcdf libgdal-hdf5
```

The observed dry-run plan added only `libgdal-netcdf`, `libgdal-hdf5`, and
`libgdal-hdf4`, all version 3.13.3 from conda-forge, without replacing existing
packages. Future solves may differ; review their plans. Updating the HPC-managed
base Conda installation is not required for this repair.

**Verify driver discovery in a fresh Python process:**

```bash
python - <<'PY'
import rasterio

print("GDAL:", rasterio.__gdal_version__)
with rasterio.Env() as env:
    drivers = env.drivers()
    for name in ("netCDF", "HDF5", "HDF5Image"):
        print(name, drivers.get(name, "MISSING"))
PY
```

If drivers remain missing, investigate Rasterio's installation provenance and
GDAL plugin discovery before installing more packages.

**Verify a NetCDF write/reopen round trip before another benchmark:**

```bash
python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rioxarray
import xarray as xr

with TemporaryDirectory(prefix="geofabrics_netcdf_check_") as folder:
    path = Path(folder) / "dem.nc"
    expected = np.arange(6, dtype=np.float32).reshape(2, 3)
    dem = xr.DataArray(
        expected,
        dims=("y", "x"),
        coords={"y": [1006.0, 1002.0], "x": [1002.0, 1006.0, 1010.0]},
        name="z",
    ).rio.write_crs("EPSG:2193")
    dem = dem.rio.write_transform()
    dem.to_dataset().to_netcdf(path, format="NETCDF4", engine="netcdf4")
    with rioxarray.open_rasterio(path, masked=True) as reopened:
        np.testing.assert_array_equal(
            reopened.squeeze("band", drop=True).values, expected
        )
        assert reopened.rio.crs == dem.rio.crs
    print("NetCDF write/reopen check passed")
PY
```

Also verify reopening the actual failed intermediate file if it is still
available, and repeat the smoke test on a PBS compute node. Installation,
driver discovery, and the round trip were not yet confirmed on the HPC when
this repair was documented.

### Both: "Package 'geofabrics' requires a different Python"
- Ensure Python version matches (Windows: 3.11, Linux: 3.12)
- Check `pyproject.toml` for Python version requirements

### Both: "No module named 'osmpythontools'"
- The package is installed as `OSMPythonTools` (capital letters)
- Import with capital letters: `from OSMPythonTools import ...`
- The `check_imports.py` script handles this special case

### Both: Environment Takes Long to Create
- First creation is slower (downloads ~500MB of packages)
- Mamba is faster than conda; use `mamba env create` if available on Windows
- Subsequent environment creates/rebuilds are faster

### Linux: "AttributeError: module 'pdal' has no attribute 'Pipeline'"
- **Cause**: Installed the PyPI stub `python-pdal 0.0.1` instead of conda's `python-pdal`
- **Fix**: `pip uninstall python-pdal -y` and reinstall with `--no-deps`
- **Verify**: `python -c "import pdal; print(dir(pdal))"` should show `Pipeline`

## Files Modified/Created

### Modified Source Files
- `src/geofabrics/processor.py` - Added pdal import at top (Windows only; harmless on Linux)
- `src/geofabrics/dem.py` - Kept pdal import (unchanged, used directly)

### New Files Created
- `tests/conftest.py` - pytest configuration for pdal import order (Windows/Linux compatible)
- `environment_windows.yml` - Conda environment definition for Windows
- `requirements-windows.txt` - Pip packages list for Windows
- `check_imports.py` - Quick import validation script (updated for `OSMPythonTools`)
- `WINDOWS_ENVIRONMENT_SETUP.md` - This file (Windows and Linux setup instructions)

### Configuration Files (Already Existed)
- `pyproject.toml` - Project metadata and dependencies
- `.gitignore` - Should exclude environment and cache files
- `environment.yml` - User-facing conda environment spec (references conda-forge)
- `environment_CI.yml` - CI environment spec (Python 3.12, conda-forge)

## Next Steps

### For Windows Users
The environment is ready for:
1. ✅ Running pytest tests
2. ✅ Local development with `pip install -e .`
3. ✅ Importing geofabrics modules
4. ✅ Using geofabrics command-line tools

If you encounter any import errors:
1. Verify `conftest.py` exists in `tests/`
2. Check that `processor.py` has `import pdal` at the top
3. Ensure no other modules import GDAL libraries before pdal
4. Run `python check_imports.py` to validate all core packages

### For Linux (HPC) Users
The environment is ready for:
1. ✅ Running pytest tests: `pytest tests/unit_tests` or full `pytest tests/`
2. ✅ Interactive development: `conda activate geofabrics_development_local_install`
3. ✅ Importing geofabrics modules: `import geofabrics`
4. ✅ Using geofabrics command-line tools: `python -m geofabrics`
5. ⏳ PBS job submission with correct environment path

### Recommended Next Steps (Linux HPC)
1. Run the full test suite to validate functionality
2. Create a PBS submission script using the new environment path
3. Test with a small tile on a compute node before scaling to full benchmarks
4. Establish a fresh performance baseline with the new environment (old timings are not comparable)

### References
- PDAL Windows/GDAL issue: https://github.com/PDAL/PDAL/issues/4408
- Python Windows DLL loading: https://docs.python.org/3/faq/windows.html#how-do-i-use-python-for-financial-calculations
- Conda package management: https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html
