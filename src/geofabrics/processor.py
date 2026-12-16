# -*- coding: utf-8 -*-
"""
This module contains processors that generate GeoFabrics products from LiDAR,
bathymetry, and other data sources configured in a JSON instruction file.
"""

# IMPORTANT: Import pdal FIRST on Windows to avoid DLL loading conflicts
# with GDAL-dependent libraries (rasterio, geopandas, etc.).
# This is a known issue: https://github.com/PDAL/PDAL/issues/4408
import pdal  # noqa: F401

import numpy
import json
import pathlib
import abc
import gc
import logging
import dask
import distributed
import shutil
import rioxarray
import copy
import geopandas
import pandas
import datetime
import random
import shapely
import sys
import time
import urllib.error
import xarray
import OSMPythonTools.overpass
from . import geometry
from . import bathymetry_estimation
from . import version
import geoapis.lidar
import geoapis.vector
import geoapis.raster
from . import dem


def _is_retryable_overpass_error(error):
    """Recognise transport errors and OSMPythonTools' ambiguous status error."""
    status_error = (
        type(error) is Exception
        and str(error)
        == "[overpass] could not fetch or interpret status of the endpoint"
    )
    cause = error.__context__ if status_error else error
    if (
        type(error) is Exception
        and len(error.args) > 1
        and str(error.args[0]).startswith("The requested data could not be downloaded.")
    ):
        cause = error.args[1]
    if isinstance(cause, urllib.error.HTTPError):
        return cause.code == 429 or 500 <= cause.code < 600
    if status_error:
        return cause is None or isinstance(cause, Exception)
    return isinstance(cause, (urllib.error.URLError, TimeoutError, ConnectionError))


def _query_overpass(query, logger, date=None):
    """Query Overpass, retrying transient failures with bounded backoff."""
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            overpass = OSMPythonTools.overpass.Overpass()
            kwargs = {"timeout": 60}
            if date is not None:
                kwargs["date"] = date
            return overpass.query(query, **kwargs)
        except Exception as error:
            if not _is_retryable_overpass_error(error):
                raise
            if attempt == max_attempts:
                raise ConnectionError(
                    f"Did not successfully download the OSM data in {max_attempts} attempts."
                ) from error
            delay = 2**attempt + random.uniform(0, 1)
            logger.warning(
                "Overpass request failed on attempt %s/%s; retrying in %.1f seconds.",
                attempt,
                max_attempts,
                delay,
                exc_info=True,
            )
            time.sleep(delay)


def _create_local_cluster(**kwargs):
    """Create a local cluster with PDAL loaded first in Windows workers."""
    if sys.platform == "win32":
        configured = dask.config.get("distributed.worker.preload")
        preloads = (
            [configured] if isinstance(configured, str) else list(configured or [])
        )
        argv = dask.config.get("distributed.worker.preload-argv")
        per_preload_argv = bool(argv) and isinstance(argv[0], (list, tuple))
        if per_preload_argv:
            if len(argv) != len(preloads):
                raise ValueError(
                    "Dask worker preload and preload-argv lengths do not match"
                )
            argv = list(argv)

        if "pdal" in preloads:
            index = preloads.index("pdal")
            preloads.insert(0, preloads.pop(index))
            if per_preload_argv:
                argv.insert(0, argv.pop(index))
        else:
            preloads.insert(0, "pdal")
            if per_preload_argv:
                argv.insert(0, [])

        kwargs["preload"] = preloads
        if per_preload_argv:
            kwargs["preload_argv"] = argv
    return distributed.LocalCluster(**kwargs)


class BaseProcessor(abc.ABC):
    """An abstract class with general methods for accessing elements in
    instruction files, including populating default values. It also contains
    functions for downloading remote data through geoapis and constructing data
    file lists.

    The `BaseProcessor` class contains several important class members:
     * instructions - Defines the pipeline execution instructions
     * catchment_geometry - Defines all relevant regions in a catchment required in the
       generation of a DEM as polygons.
     * logger - logging within this class
    """

    OSM_CRS = "EPSG:4326"

    def __init__(self, json_instructions: json):
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.instructions = copy.deepcopy(json_instructions)

        self.catchment_geometry = None

    def create_metadata(self) -> dict:
        """Create metadata to add as netCDF attributes."""

        # Ensure no sensitive key information is included in the instructions.
        cleaned_instructions = copy.deepcopy(self.instructions)
        if "datasets" in cleaned_instructions:
            for services in cleaned_instructions["datasets"].values():
                for service in services.values():
                    if isinstance(service, dict):
                        service.pop("key", None)
        metadata = {
            "library_name": "GeoFabrics",
            "library_version": version.__version__,
            "class_name": self.__class__.__name__,
            "utc_time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "instructions": cleaned_instructions,
        }
        return metadata

    def get_instruction_path(self, key: str, defaults: dict = {}) -> pathlib.Path:
        """Return the file path from the instruction file, or default if there
        is a default value and the local cache is specified. Raise an error if
        the key is not in the instructions."""

        defaults = dict(
            **defaults,
            **{
                "result_dem": "generated_dem.nc",
                "result_geofabric": "generated_geofabric.nc",
                "raw_dem": "raw_dem.nc",
                "subfolder": "results",
                "downloads": "downloads",
            },
        )

        path_instructions = self.instructions["data_paths"]

        # Return the local cache - for downloaded input data
        local_cache = pathlib.Path(path_instructions["local_cache"])
        if key == "local_cache":
            return local_cache
        # Return the subfolder path - where results are stored
        subfolder = (
            path_instructions["subfolder"]
            if "subfolder" in path_instructions
            else defaults["subfolder"]
        )
        # Return the subfolder outputs folder
        if key == "subfolder":
            return local_cache / subfolder
        # return the downloads cache folder
        if key == "downloads":
            downloads = (
                path_instructions["downloads"]
                if "downloads" in path_instructions
                else defaults["downloads"]
            )
            return local_cache / downloads
        # return the full path of the specified key
        if key in path_instructions:
            # check if a list or single path
            if type(path_instructions[key]) is list:
                absolute_file_paths = []
                file_paths = path_instructions[key]
                for file_path in file_paths:
                    file_path = pathlib.Path(file_path)
                    file_path = (
                        file_path
                        if file_path.is_absolute()
                        else local_cache / subfolder / file_path
                    )
                    absolute_file_paths.append(str(file_path))
                return absolute_file_paths
            else:
                file_path = pathlib.Path(path_instructions[key])
                file_path = (
                    file_path
                    if file_path.is_absolute()
                    else local_cache / subfolder / file_path
                )
                return file_path
        elif key in defaults.keys():
            path_instructions[key] = defaults[key]
            return local_cache.absolute() / subfolder / defaults[key]
        else:
            assert False, (
                f"The key `{key}` is either missing from data "
                f"paths, not specified in the defaults: {defaults}"
            )

    def check_instruction_path(self, key: str) -> bool:
        """Return True if the file path exists in the instruction file, or True
        if there is a default value and the local cache is specified."""

        assert (
            "local_cache" in self.instructions["data_paths"]
        ), "local_cache is a required 'data_paths' entry"

        defaults = [
            "result_dem",
            "raw_dem",
            "subfolder",
            "result_geofabric",
            "downloads",
        ]

        if key in self.instructions["data_paths"]:
            return True
        else:
            return key in defaults

    def create_results_folder(self):
        """Ensure the results folder has been created."""

        results_folder = self.get_instruction_path("subfolder")
        results_folder.mkdir(parents=True, exist_ok=True)

    def save_dem(
        self,
        filename: pathlib.Path,
        dataset: xarray.Dataset,
        generator: dem.DemBase,
        compression: int,
    ):
        """Save a DEM or GeoFabrics output array to disk.

        Parameters
        ----------

        filename
            Output path for the DEM or GeoFabrics layer.
        dataset
            The labelled array data to save.
        generator
            The dem.DemBase object with a 'save_dem' function.
        """
        if filename.suffix.lower() == ".nc":
            self.logger.info(
                "In processor.DemGenerator - write out the raw DEM to "
                f"netCDF: {filename}"
            )
            compression = {"zlib": True, "complevel": compression}
        elif filename.suffix.lower() == ".tif":
            self.logger.info(
                "In processor.DemGenerator - write out the raw DEM as a "
                f"series of GeoTiff's': {filename.stem}_data_source.tif, "
                f"{filename.stem}_lidar_source.tif, "
                f"{filename.stem}_dem.tif"
            )
            compression = True
        else:
            raise ValueError(
                "In processor.DemGenerator - unsupported DEM file extension "
                f" of {filename.suffix}. Only .nc and .tif are supported."
            )
        generator.save_dem(
            filename=filename,
            dem=dataset,
            compression=compression,
        )

    def get_resolution(self) -> float:
        """Return the resolution from the instruction file. Raise an error if
        not in the instructions."""

        assert "output" in self.instructions, (
            "'output' is not a key-word in the instructions. It should exist"
            " and is where the resolution and optionally the CRS of the output"
            " DEM is defined."
        )
        assert (
            "resolution" in self.instructions["output"]["grid_params"]
        ), "'resolution' is not a key-word in the instructions"
        return self.instructions["output"]["grid_params"]["resolution"]

    def get_crs(self) -> dict:
        """Return horizontal and vertical CRS information from the instructions.

        Raise an error if ``output`` is missing. Use the default for any
        unspecified CRS values and add those defaults to the instructions.
        """

        defaults = {"horizontal": 2193, "vertical": 7839}

        assert "output" in self.instructions, (
            "'output' is not a key-word in the instructions. It should exist "
            "and is where the resolution and optionally the CRS of the output "
            "DEM is defined."
        )

        if "crs" not in self.instructions["output"]:
            self.logger.warning(
                "No output the coordinate system EPSG values specified. We "
                f"will instead be using the defaults: {defaults}."
            )
            self.instructions["output"]["crs"] = defaults
            return defaults
        else:
            crs_instruction = self.instructions["output"]["crs"]
            crs_dict = {}
            crs_dict["horizontal"] = (
                crs_instruction["horizontal"]
                if "horizontal" in crs_instruction
                else defaults["horizontal"]
            )
            crs_dict["vertical"] = (
                crs_instruction["vertical"]
                if "vertical" in crs_instruction
                else defaults["vertical"]
            )
            self.logger.info(
                f"The output the coordinate system EPSG values of {crs_dict} "
                "will be used. If these are not as expected. Check both the "
                "'horizontal' and 'vertical' values are specified."
            )
            # Update the CRS in case this includes any default values.
            self.instructions["output"]["crs"] = crs_dict
            return crs_dict

    def get_instruction_general(self, key: str, subkey: str = None):
        """Return the general instruction from the instruction file or return
        the default value if not specified in the instruction file. Raise an
        error if the key is not in the instructions and there is no default
        value. If the default is used it is added to the instructions."""

        defaults = {
            "bathymetry_points_type": None,
            "drop_offshore_lidar": True,
            "zero_positive_foreshore": True,
            "lidar_classifications_to_keep": [2],
            "elevation_range": None,
            "download_limit_gbytes": 100,
            "lidar_buffer": 0,
            "interpolation": {
                "rivers": "rbf",
                "waterways": "cubic",
                "lakes": "linear",
                "stopbanks": "nearest",
                "ocean": "rbf",
                "lidar": "idw",
                "no_data": None,
            },
            "z_labels": {
                "waterways": "z",
                "lakes": "z",
                "stopbanks": "z",
                "rivers": "z",
                "ocean": None,
            },
            "ignore_clipping": False,
            "nearest_k_for_interpolation": {
                "ocean": 40,
                "lakes": 500,
                "rivers": 100,
            },
            "use_edge": {
                "ocean": False,
                "lakes": False,
            },
            "is_depth": {
                "ocean": False,
            },
            "filter_waterways_by_osm_ids": [],
            "compression": 1,
        }

        if key not in defaults and key not in self.instructions["general"]:
            raise ValueError(
                f"The key: {key} is missing from the general instructions, and"
                " does not have a default value"
            )
        if "general" not in self.instructions:
            # Ensure general is a dictionary in the instructions
            self.instructions["general"] = {}
        if key not in self.instructions["general"]:
            # Add the default to the instructions
            self.instructions["general"][key] = defaults[key]
        if subkey is None:
            # Return the key value
            return self.instructions["general"][key]
        else:
            # Return the subkey value as specified
            if subkey not in self.instructions["general"][key]:
                # Add the default to the instructions
                self.instructions["general"][key][subkey] = defaults[key][subkey]
            return self.instructions["general"][key][subkey]

    def get_processing_instructions(self, key: str):
        """Return the processing instruction from the instruction file or
        return the default value if not specified in the instruction file. If
        the default is used it is added to the instructions.

        Parameters
        ----------

        key
            The string identifying the instruction
        """

        defaults = {
            "number_of_cores": 1,
            "chunk_size": None,
            "memory_limit": "10GiB",
        }

        assert key in defaults or key in self.instructions["processing"], (
            f"The key: {key} is missing "
            + "from the general instructions, and does not have a default value"
        )
        if "processing" in self.instructions and key in self.instructions["processing"]:
            return self.instructions["processing"][key]
        else:
            if "processing" not in self.instructions:
                self.instructions["processing"] = {}
            self.instructions["processing"][key] = defaults[key]
            return defaults[key]

    def check_datasets(self, key: str, data_type: str) -> bool:
        """Return whether a data service is configured for a dataset type.

        Parameters
        ----------

        key
            Name of the data service (e.g. local, OpenTopography, or LINZ).
        data_type
            Dataset type (e.g. raster, LiDAR, or vector).
        """

        if (
            "datasets" in self.instructions
            and data_type in self.instructions["datasets"]
        ):
            # 'apis' included instructions and Key included in the APIs
            return key in self.instructions["datasets"][data_type]
        else:
            return False

    def check_vector_or_raster(self, key: str, api_type: str) -> bool:
        """Return whether a vector or raster input is configured (either locally or via API).

        Parameters
        ----------

        key
            Name of the vector or raster input.
        api_type
            Input type, either ``vector`` or ``raster``.
        """

        data_services = [
            "linz",
            "lris",
            "statsnz",
        ]  # This list will grow as geoapis supports more vector APIs.

        if "data_paths" in self.instructions and key in self.instructions["data_paths"]:
            # Key included in the data paths
            return True
        elif (
            "datasets" in self.instructions
            and api_type in self.instructions["datasets"]
        ):
            for data_service in data_services:
                if (
                    data_service in self.instructions["datasets"][api_type]
                    and key in self.instructions["datasets"][api_type][data_service]
                ):
                    # Key is included in one or more of the data_service's APIs
                    return True
        else:
            return False

    def get_vector_or_raster_paths(
        self, key: str, data_type: str, required: bool = True
    ) -> list:
        """Get the path to the vector/raster key data included either as a file path or
        as an API. Return all paths where the vector key is specified. In the case that
        an API is specified ensure the data is fetched as well.

        Parameters
        ----------

        key
            The string identifying the vector/raster
        data_type
            The string identifying if the key is a vector or raster
        required
            If `True`, an exception will be raised if no path(s) are found.
        """

        paths = []

        # Check the instructions for vector data specified as a data_paths
        if "data_paths" in self.instructions and key in self.instructions["data_paths"]:
            # Key included in the data paths - add - either list or individual path
            data_paths = self.get_instruction_path(key)
            if type(data_paths) is list:
                paths.extend([pathlib.Path(data_path) for data_path in data_paths])
            else:
                paths.append(pathlib.Path(data_paths))
        if data_type == "vector":
            # Define the supported vector 'datasets' keywords and the geoapis class for
            # accessing that data service
            data_services = {
                "linz": geoapis.vector.Linz,
                "lris": geoapis.vector.Lris,
                "statsnz": geoapis.vector.StatsNz,
            }
        elif data_type == "raster":
            data_services = {
                "linz": geoapis.raster.Linz,
                "lris": geoapis.raster.Lris,
                "statsnz": geoapis.raster.StatsNz,
            }
        else:
            self.logger.warning(
                f"Unsupported API type specified: {data_type}. Ignored."
            )
            return
        # Check the instructions for vector data hosted in the supported vector data
        # services: LINZ and LRIS
        base_dir = pathlib.Path(self.get_instruction_path("local_cache"))
        subfolder = self.get_instruction_path("subfolder").relative_to(base_dir)
        cache_dir = pathlib.Path(self.get_instruction_path("downloads"))
        if data_type == "vector" and self.catchment_geometry is not None:
            bounding_polygon = self.catchment_geometry.catchment.buffer(
                numpy.sqrt(self.catchment_geometry.catchment.area.sum())
            )
        elif data_type == "raster" and self.catchment_geometry is not None:
            bounding_polygon = self.catchment_geometry.catchment
        else:
            bounding_polygon = None

        for data_service in data_services.keys():
            if (
                self.check_datasets(data_service, data_type=data_type)
                and key in self.instructions["datasets"][data_type][data_service]
            ):
                # Get the location to cache vector data downloaded from data services
                assert self.check_instruction_path("local_cache"), (
                    "Local cache file path must exist to specify thelocation to"
                    + f" download vector data from the vector APIs: {data_services}"
                )

                # Get the API key for the data_service being checked
                assert (
                    "key" in self.instructions["datasets"][data_type][data_service]
                ), (
                    f"A 'key' must be specified for the {data_type}:{data_service} data"
                    "  service instead the instruction only includes: "
                    f"{self.instructions['datasets'][data_type][data_service]}"
                )
                api_key = self.instructions["datasets"][data_type][data_service]["key"]

                # Instantiate the geoapis object for downloading vectors from the data
                # service.
                if data_type == "vector":
                    fetcher = data_services[data_service](
                        api_key,
                        bounding_polygon=bounding_polygon,
                        verbose=True,
                        crs=self.get_crs()["horizontal"],
                    )

                    api_instruction = self.instructions["datasets"][data_type][
                        data_service
                    ][key]
                    geometry_type = (
                        api_instruction["geometry_name "]
                        if "geometry_name " in api_instruction
                        else None
                    )

                    self.logger.info(
                        f"Downloading vector layers {api_instruction['layers']} from"
                        f" the {data_service} data service"
                    )

                    # Check all layers specified - save missing & add to the path list
                    for layer in api_instruction["layers"]:
                        layer_file = (
                            cache_dir / "vector" / subfolder / f"{layer}.geojson"
                        )
                        if layer_file.exists():
                            logging.info(
                                f"Using cached vector layer {layer} from {layer_file}"
                            )
                            paths.append(layer_file)
                        else:
                            logging.info(
                                f"Downloading vector layer {layer} from {data_service}"
                            )
                            vector = fetcher.run(layer, geometry_type)
                            if vector is not None:
                                layer_file.parent.mkdir(parents=True, exist_ok=True)
                                vector.to_file(layer_file)
                                paths.append(layer_file)
                elif data_type == "raster":
                    api_instruction = self.instructions["datasets"][data_type][
                        data_service
                    ][key]
                    paths.extend(
                        self._get_raster_layer_paths(
                            data_services[data_service],
                            api_key,
                            api_instruction["layers"],
                        )
                    )

        if required and len(paths) == 0:
            raise Exception(
                f"Error the expected {data_type} key '{key}' "
                "is not included in either the `data_paths` "
                "or in the `datasets. Please add then re-run."
            )
        return paths

    def _get_raster_layer_paths(
        self, fetcher_class, api_key: str, layers: list
    ) -> list:
        """Resolve raster layers from the existing cache before contacting an API."""
        bounding_polygon = None
        if self.catchment_geometry is not None:
            bounding_polygon = geopandas.GeoDataFrame(
                geometry=[
                    shapely.geometry.box(
                        *self.catchment_geometry.catchment.total_bounds
                    )
                ],
                crs=self.catchment_geometry.catchment.crs,
            )
        base_dir = self.get_instruction_path("local_cache")
        subfolder = self.get_instruction_path("subfolder").relative_to(base_dir)
        raster_dir = self.get_instruction_path("downloads") / "raster" / subfolder
        paths = []
        raster_dir.parent.mkdir(parents=True, exist_ok=True)
        fetcher = fetcher_class(
            key=api_key,
            bounding_polygon=bounding_polygon,
            cache_path=raster_dir,
        )
        for layer in layers:
            cached = list((raster_dir / str(layer)).glob("*.tif"))
            if cached:
                self.logger.info(f"Using cached raster layer {layer} from {raster_dir}")
                paths.extend(cached)
                continue
            self.logger.info(f"Downloading raster layer {layer}")
            paths.extend(fetcher.run(layer))
        return paths

    def get_lidar_dem_datasets_info(self) -> dict:
        """Resolve named local and LINZ LiDAR DEMs without losing dataset identity."""
        datasets = {}

        raster_datasets = self.instructions.get("datasets", {}).get("raster", {})
        local = raster_datasets.get("local", {})
        if not isinstance(local, dict):
            raise TypeError("If it exists, datasets.raster.local must be a dictionary.")
        if "lidar_dems" in local:
            config = local["lidar_dems"]
            if not isinstance(config, dict):
                raise TypeError(
                    "If it exists, datasets.raster.local.lidar_dems must be a dictionary."
                )

            folders = config.get("paths", [])
            names = config.get("names", [])
            if not isinstance(folders, list) or any(
                not isinstance(folder, str) or not folder.strip() for folder in folders
            ):
                raise ValueError(
                    "Local LiDAR DEM paths must be a list of folder paths."
                )
            if not isinstance(names, list):
                raise ValueError("Local LiDAR DEM names must be a list.")
            if len(names) != len(folders):
                raise ValueError(
                    "Local LiDAR DEM paths and names must have the same length."
                )
            if any(not isinstance(name, str) or not name.strip() for name in names):
                raise ValueError("Local LiDAR DEM names must be nonempty strings.")
            if len(set(names)) != len(names):
                raise ValueError("Local LiDAR DEM names must be unique.")
            for name, folder in zip(names, folders):
                crs = config.get("crs")
                if (
                    not isinstance(crs, dict)
                    or set(crs) != {"horizontal", "vertical"}
                    or crs != self.get_crs()
                ):
                    raise ValueError(
                        f"LiDAR DEM {name} must declare horizontal and vertical CRS "
                        "matching the output; reprojection is not supported."
                    )
                directory = pathlib.Path(folder)
                if not directory.is_absolute():
                    directory = self.get_instruction_path("subfolder") / directory
                if not directory.exists():
                    raise FileNotFoundError(f"LiDAR DEM {name} folder: {directory}")
                if not directory.is_dir():
                    raise NotADirectoryError(f"LiDAR DEM {name} folder: {directory}")
                paths = sorted(
                    path.resolve()
                    for path in directory.rglob("*")
                    if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
                )
                if not paths:
                    self.logger.warning(
                        f"No GeoTIFF files found for LiDAR DEM {name}: {directory}. "
                        "Skipping dataset."
                    )
                    continue
                datasets[name] = {"file_paths": paths, "crs": crs, "type": "raster"}

        linz = raster_datasets.get("linz", {})
        if "lidar_dems" in linz:
            config = linz["lidar_dems"]
            if not isinstance(config, dict):
                raise ValueError(
                    "datasets.raster.linz.lidar_dems must be a dictionary."
                )
            layers = config.get("layers", [])
            names = config.get("names", [])
            if not isinstance(layers, list) or any(
                type(layer) is not int or layer <= 0 for layer in layers
            ):
                raise ValueError(
                    "LINZ LiDAR DEM layers must be a list of positive integers."
                )
            if not isinstance(names, list):
                raise ValueError("LINZ LiDAR DEM names must be a list.")
            if len(names) != len(layers):
                raise ValueError(
                    "LINZ LiDAR DEM layers and names must have the same length."
                )
            if any(not isinstance(name, str) or not name.strip() for name in names):
                raise ValueError("LINZ LiDAR DEM names must be nonempty strings.")
            if len(set(names)) != len(names):
                raise ValueError("LINZ LiDAR DEM names must be unique.")
            for name, layer in zip(names, layers):
                if name in datasets:
                    raise ValueError(f"Duplicate LiDAR DEM dataset name: {name}.")
                crs = config.get("crs")
                if (
                    not isinstance(crs, dict)
                    or set(crs) != {"horizontal", "vertical"}
                    or crs != self.get_crs()
                ):
                    raise ValueError(
                        f"LiDAR DEM {name} must declare horizontal and vertical CRS "
                        "matching the output; reprojection is not supported."
                    )
                api_key = linz.get("key")
                if not isinstance(api_key, str) or not api_key:
                    raise ValueError("datasets.raster.linz.key must be specified.")
                paths = self._get_raster_layer_paths(
                    geoapis.raster.Linz, api_key, [layer]
                )
                if not paths:
                    raise ValueError(f"No raster files recovered for LiDAR DEM {name}.")
                datasets[name] = {
                    "file_paths": [pathlib.Path(path).resolve() for path in paths],
                    "crs": crs,
                    "type": "raster",
                }
        return datasets

    def get_lidar_dataset_crs(self, data_service, dataset_name) -> dict:
        """Checks to see if source CRS of an associated LiDAR dataset has be specified
        in the instruction file. If it has been specified, this CRS is returned, and
        will later be used to override the CRS encoded in the LAS files.
        """

        dataset_type = "lidar"
        apis_instructions = self.instructions["datasets"]

        if (
            self.check_datasets(data_service, data_type=dataset_type)
            and type(apis_instructions[dataset_type][data_service]) is dict
            and dataset_name in apis_instructions[dataset_type][data_service]
            and type(apis_instructions[dataset_type][data_service][dataset_name])
            is dict
        ):
            dataset_instruction = apis_instructions[dataset_type][data_service][
                dataset_name
            ]

            if (
                "crs" in dataset_instruction
                and "horizontal" in dataset_instruction["crs"]
                and "vertical" in dataset_instruction["crs"]
            ):
                dataset_crs = dataset_instruction["crs"]
                self.logger.info(
                    f"The LiDAR dataset {dataset_name} is assumed to have the source "
                    f"coordinate system EPSG: {dataset_crs} as defined in the "
                    "instruction file"
                )
                return dataset_crs
            else:
                self.logger.info(
                    f"The LiDAR dataset {dataset_name} will use the source the "
                    "coordinate system EPSG defined in its LAZ files"
                )
                return None
        else:
            self.logger.info(
                f"The LiDAR dataset {dataset_name} will use the source coordinate "
                "system EPSG from its LAZ files"
            )
            return None

    def get_lidar_datasets_info(self, include_rasters: bool = False) -> dict:
        """Return LiDAR file paths and their optional CRS and tile index as a
        dictionary. Extract this information from the instruction file as well
        as any API responses.

        ``file_paths`` contains the LiDAR tiles to process. The optional
        ``crs`` value is the EPSG code to use when the source files do not
        contain valid CRS information; explicit CRS values are currently
        supported only for OpenTopography LiDAR. The optional
        ``tile_index_file`` describes tile extents and is currently supported
        only for OpenTopography files.

        When a LiDAR dataset is specified through an API or local source,
        collect its files within the catchment. Otherwise, read the ``lidars``
        entry from ``data_paths``.
        """

        raster_datasets = self.get_lidar_dem_datasets_info() if include_rasters else {}
        # Store dataset information in a dictionary of dictionaries
        lidar_datasets_info = {}
        data_type = "lidar"

        # See if 'OpenTopography' or another data_service has been specified as an area
        # to look first
        data_service = "open_topography"
        if self.check_datasets(data_service, data_type="lidar"):
            if not self.check_instruction_path("local_cache"):
                raise ValueError(
                    "A 'local_cache' must be specified under the 'file_paths' in the "
                    "instruction file if you are going to use an API - like "
                    "'open_topography'"
                )

            # download the specified datasets from the data service - then get the
            # local file path
            if self.catchment_geometry is None:
                search_polygon = None
            else:
                search_polygon = geopandas.GeoDataFrame(
                    self.catchment_geometry.catchment.buffer(
                        self.catchment_geometry.resolution / numpy.sqrt(2)
                    ),
                    columns=["geometry"],
                )
            self.lidar_fetcher = geoapis.lidar.OpenTopography(
                cache_path=self.get_instruction_path("downloads") / "lidar",
                search_polygon=search_polygon,
                verbose=True,
                download_limit_gbytes=self.get_instruction_general(
                    "download_limit_gbytes"
                ),
            )
            # Loop through each specified dataset and download it
            for dataset_name in self.instructions["datasets"][data_type][
                data_service
            ].keys():
                dataset_instructions = self.instructions["datasets"][data_type][
                    data_service
                ][dataset_name]
                if (
                    isinstance(dataset_instructions, dict)
                    and "precached" in dataset_instructions
                    and dataset_instructions["precached"] == True
                ):
                    self.logger.info(f"Precached dataset: {dataset_name}")
                else:
                    self.logger.info(f"Fetching dataset: {dataset_name}")
                    self.lidar_fetcher.run(dataset_name)
                dataset_path = self.lidar_fetcher.cache_path / dataset_name
                lidar_datasets_info[dataset_name] = {
                    "file_paths": sorted(dataset_path.rglob("*.la[zs]")),
                    "crs": self.get_lidar_dataset_crs(data_service, dataset_name),
                    "tile_index_file": dataset_path / f"{dataset_name}_TileIndex.zip",
                }
        # Next check for any additional local LiDAR datasets.
        # for multiple local lidar datasets - must be in separate folders
        data_service = "local"
        if self.check_datasets(data_service, data_type="lidar"):
            local_datasets = copy.deepcopy(
                self.instructions["datasets"][data_type][data_service]
            )
            for dataset_name, dataset in local_datasets.items():
                # Ensure the file_paths (LAZ, and LAS files) are specified
                if "file_paths" not in dataset and "folder_path" in dataset:
                    # Compressed or uncomplressed file type
                    dataset["file_paths"] = sorted(
                        pathlib.Path(dataset["folder_path"]).rglob("*.la[zs]")
                    )
                elif "file_paths" not in dataset and "folder_path" not in dataset:
                    raise Exception(
                        "Local datasets must have either a `folder_path` or "
                        "file_paths specified. Both are missing for dataset:"
                        f"{dataset_name}."
                    )
                # Ensure the tile_index file is specified
                if "tile_index_file" not in dataset and "folder_path" in dataset:
                    dataset["tile_index_file"] = (
                        pathlib.Path(dataset["folder_path"])
                        / f"{dataset_name}_TileIndex.zip"
                    )
                    if not dataset["tile_index_file"].exists():
                        raise Exception(
                            f"{dataset['tile_index_file']} does not exist. If "
                            "the tile index file has a different name it must "
                            "be specified with the key `tile_index_file`. If "
                            "there is not tile index file the lidar files "
                            "need to be included as `cache_path:lidar_files`."
                        )
                elif "tile_index_file" not in dataset and "folder_path" not in dataset:
                    raise Exception(
                        "Local datasets must have either a `folder_path` containing a "
                        f"{dataset_name}_TileIndex.zip file or a `tile_index_file` "
                        f"specified. Both are missing for the dataset {dataset_name}:"
                        f"{dataset_name}."
                    )
                # Ensure the CRS is specified for the local dataset - if not set to None to be read from the LAZ files
                if "crs" not in dataset:
                    dataset["crs"] = None
            # Check no overlap between local and remote (API) keys
            if len(lidar_datasets_info.keys() & local_datasets.keys()) > 0:
                raise Exception(
                    "The local and API (remote) LiDAR dataset names must be "
                    "unique. Both contain the dataset name(s): "
                    f"{lidar_datasets_info.keys() & local_datasets.keys()}."
                )
            # Add the local datasets to any remote (API) datasets
            lidar_datasets_info.update(local_datasets)
        # Finally if there are no LiDAR datasets see if invidividual LiDAR
        # files have been specified.
        if len(lidar_datasets_info) == 0 and self.check_instruction_path("lidar_files"):
            # get the specified file paths from the instructions,
            lidar_datasets_info["local_files"] = {
                "file_paths": self.get_instruction_path("lidar_files"),
                "crs": None,
                "tile_index_file": None,
            }
            # Ensure this is added to the LiDAR mapping - add if missing
            if "dataset_mapping" not in self.instructions:
                self.instructions["dataset_mapping"] = {}
            if "lidar" not in self.instructions["dataset_mapping"]:
                self.instructions["dataset_mapping"]["lidar"] = {"local_files": 1}
        elif (
            len(lidar_datasets_info) == 0
            and not self.check_instruction_path("lidar_files")
            and not raster_datasets
        ):
            self.logger.warning(
                "No LiDAR datasets or `lidar_files` have been "
                "specified. Please check your instruction file/"
                "dict if this is unexpected."
            )
        elif self.check_instruction_path("lidar_files"):
            self.logger.warning(
                "Full LiDAR datasets have been specified as well as "
                "`lidar_files`. The `lidar_files` will be ignored."
            )
        duplicates = lidar_datasets_info.keys() & raster_datasets.keys()
        if duplicates:
            raise ValueError(
                f"Point-cloud and LiDAR DEM dataset names must be unique: {duplicates}."
            )
        lidar_datasets_info.update(raster_datasets)
        # Ensure the data_mapping exists and matches the datasets
        if len(lidar_datasets_info) > 0:
            if (
                "dataset_mapping" not in self.instructions
                or "lidar" not in self.instructions["dataset_mapping"]
            ):
                # Either create if only one dataset or raise and error if many
                if len(lidar_datasets_info) == 1:
                    # only one dataset so can unabiguously create a dataset mapping
                    self.instructions.setdefault("dataset_mapping", {})["lidar"] = {
                        next(iter(lidar_datasets_info)): 1
                    }
                else:
                    raise ValueError(
                        "A dataset_mapping.lidar must be specified when there "
                        "are multiple point-cloud or LiDAR DEM datasets."
                    )

            # Ensure all lidar dataset names are included in the mapping
            lidar_dataset_mapping = self.instructions["dataset_mapping"]["lidar"]
            if not isinstance(lidar_dataset_mapping, dict):
                raise TypeError("dataset_mapping.lidar must be a dictionary.")
            if lidar_datasets_info.keys() - lidar_dataset_mapping.keys():
                raise ValueError(
                    "One of the LiDAR dataset names is missing from the LiDAR "
                    f"dataset mapping. Dataset names are: "
                    f"{lidar_datasets_info.keys()}, and the mappings are: "
                    f"{lidar_dataset_mapping.keys()}"
                )
            # Check the reserved '-1' code for 'no LiDAR' isn't already used
            no_lidar = dem.DemBase.SOURCE_CLASSIFICATION["no data"]
            if no_lidar in lidar_dataset_mapping.values():
                raise ValueError(
                    f"The mapping value of {no_lidar} is reserved for "
                    "no lidar data. Please select a different "
                    f"mapping value. {lidar_dataset_mapping}"
                )
            if include_rasters and raster_datasets:
                identifiers = [
                    lidar_dataset_mapping[name] for name in lidar_datasets_info
                ]
                if any(type(value) is not int for value in identifiers):
                    raise ValueError("LiDAR dataset IDs must be integers.")
                if len(set(identifiers)) != len(identifiers):
                    raise ValueError(
                        "Point-cloud and LiDAR DEM dataset IDs must be unique "
                        "to define their shared priority order."
                    )

            # Sort the lidar_dataset_mapping by value and drop any extra datasets names
            lidar_dataset_order = [
                name
                for (name, value) in sorted(
                    lidar_dataset_mapping.items(), key=lambda item: item[1]
                )
            ]
            lidar_dataset_order = [
                name
                for name in lidar_dataset_order
                if name in lidar_datasets_info.keys()
            ]
            # Add the no LiDAR label to the mapping
            lidar_dataset_mapping["no LiDAR"] = no_lidar
            # Add the sorted list to the dataset info
            lidar_datasets_info["lidar_dataset_order"] = lidar_dataset_order
        else:
            lidar_datasets_info["lidar_dataset_order"] = []

        return lidar_datasets_info

    def create_catchment(self) -> geometry.CatchmentGeometry:
        # create the catchment geometry object
        catchment_dirs = self.get_instruction_path("extents")
        assert type(catchment_dirs) is not list, (
            f"A list of `extents`s is provided: {catchment_dirs}, "
            + "where only one is supported."
        )
        catchment_geometry = geometry.CatchmentGeometry(
            catchment_dirs,
            self.get_crs(),
            self.get_resolution(),
            foreshore_buffer=2,
        )
        land_dirs = self.get_vector_or_raster_paths(
            key="land", data_type="vector", required=False
        )
        # Use the catchment outline as the land outline if the land is not specified
        if len(land_dirs) == 0:
            catchment_geometry.land = catchment_dirs
        elif len(land_dirs) == 1:
            catchment_geometry.land = land_dirs[0]
        else:
            raise Exception(
                f"{len(land_dirs)} land_dir's provided, where only one is "
                f"supported. Specficially land_dirs = {land_dirs}."
            )

        return catchment_geometry

    def setup_temp_folder(self) -> pathlib.Path:
        subfolder = self.get_instruction_path("subfolder")
        temp_folder = subfolder / "temp" / f"{self.get_resolution()}m_results"
        self.logger.info(f"Create folder {temp_folder} for temporary files")
        if temp_folder.exists():
            try:
                gc.collect()
                shutil.rmtree(temp_folder)
            except (Exception, PermissionError) as caught_exception:
                logging.warning(
                    f"Caught error {caught_exception} during rmtree of "
                    f"{temp_folder}. Suppressing the error. You will need to "
                    f"manually delete {temp_folder}."
                )
        temp_folder.mkdir(parents=True, exist_ok=True)
        return temp_folder

    def clean_cached_file(self, cached_file) -> bool:
        # Remove previous cached file
        try:
            gc.collect()
            cached_file.unlink()
            return True
        except (Exception, PermissionError) as caught_exception:
            logging.warning(
                f"Caught error {caught_exception} during unlink of "
                "cached_file. Suppressing the error. You will need to "
                f"manually delete {cached_file}."
            )
            return False

    def clean_temp_folder(self, temp_folder) -> bool:
        self.logger.info(f"Remove folder {temp_folder} for temporary files")
        try:
            gc.collect()
            shutil.rmtree(temp_folder)
            return True
        except (Exception, PermissionError) as caught_exception:
            logging.warning(
                f"Caught error {caught_exception} during rmtree of "
                "temp_folder. Suppressing the error. You will need to "
                f"manually delete {temp_folder}."
            )
            return False

    @abc.abstractmethod
    def run(self):
        """Run the processor workflow."""

        raise NotImplementedError("NETLOC_API must be instantiated in the child class")


class RawLidarDemGenerator(BaseProcessor):
    """Create a DEM from point clouds, LiDAR DEMs and optional coarse DEMs.

    The data sources and pipeline are defined in the JSON instruction file.

    See the GitHub repository wiki or GeoFabrics/tests/ for usage examples and
    other documentation.
    """

    def __init__(self, json_instructions: json, debug: bool = True):
        super(RawLidarDemGenerator, self).__init__(json_instructions=json_instructions)
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        self.debug = debug

    def run(self):
        """Generate a raw DEM from point clouds and LiDAR-derived rasters.

        Multiple LiDAR datasets and tiles are supported. See
        ``get_lidar_datasets_info`` for how their files are selected.
        """

        self.logger.info("Create a raw DEM layer from LiDAR inputs.")

        # Ensure the results folder has been created
        self.create_results_folder()

        # create the catchment geometry object
        self.catchment_geometry = self.create_catchment()

        # Get LiDAR data file-list - this may involve downloading lidar files
        lidar_datasets_info = self.get_lidar_datasets_info(include_rasters=True)

        # Get the drop_offshore_lidar selection for each dataset
        drop_offshore_lidar = self.get_instruction_general("drop_offshore_lidar")
        zero_positive_foreshore = self.get_instruction_general(
            "zero_positive_foreshore"
        )
        if isinstance(drop_offshore_lidar, bool):
            drop_offshore_lidar_bool = drop_offshore_lidar
            drop_offshore_lidar = {}
            for dataset_name in lidar_datasets_info["lidar_dataset_order"]:
                drop_offshore_lidar[dataset_name] = drop_offshore_lidar_bool
        elif not isinstance(drop_offshore_lidar, dict):
            raise TypeError(
                "'drop_offshore_lidar' must be a bool or dict but "
                f"is type {type(drop_offshore_lidar)}"
            )
        else:
            for name in lidar_datasets_info["lidar_dataset_order"]:
                if name not in drop_offshore_lidar or not isinstance(
                    drop_offshore_lidar[name], bool
                ):
                    raise ValueError(
                        f"drop_offshore_lidar must specify a boolean for dataset {name}."
                    )

        # Create folder for caching raw DEM files during DEM generation
        temp_folder = self.setup_temp_folder()
        cached_file = temp_folder / "not_yet_created_file"

        # setup the raw DEM generator
        raw_dem = dem.RawDem(
            catchment_geometry=self.catchment_geometry,
            drop_offshore_lidar=drop_offshore_lidar,
            zero_positive_foreshore=zero_positive_foreshore,
            lidar_interpolation_method=self.get_instruction_general(
                key="interpolation", subkey="lidar"
            ),
            metadata=self.create_metadata(),
            elevation_range=self.get_instruction_general("elevation_range"),
            chunk_size=self.get_processing_instructions("chunk_size"),
            buffer_cells=self.get_instruction_general("lidar_buffer"),
        )

        # Setup Dask cluster and client - LAZY SAVE LIDAR DEM
        dask.config.set({"distributed.comm.timeouts.connect": "120s"})
        cluster_kwargs = {
            "n_workers": self.get_processing_instructions("number_of_cores"),
            "threads_per_worker": 1,
            "processes": True,
            "memory_limit": self.get_processing_instructions("memory_limit"),
        }
        cluster = _create_local_cluster(**cluster_kwargs)
        with cluster, distributed.Client(cluster) as client:
            client.forward_logging()  # Ensure root logging configuration is used
            self.logger.info(f"Dask client: {client}")
            self.logger.info(f"Dask dashboard: {client.dashboard_link}")

            # Both input types follow the same dataset priority order.
            for dataset_name in lidar_datasets_info["lidar_dataset_order"]:
                dataset_info = lidar_datasets_info[dataset_name]
                dataset_info["name"] = dataset_name
                if dataset_info.get("type") == "raster":
                    status = raw_dem.add_lidar_dem(dataset_info)
                else:
                    status = raw_dem.add_lidar(
                        lidar_dataset_info=dataset_info,
                        lidar_classifications_to_keep=self.get_instruction_general(
                            "lidar_classifications_to_keep"
                        ),
                    )

                # Save a cached copy of DEM to temporary memory cache
                if status:
                    temp_file = temp_folder / f"raw_lidar_{dataset_name}.nc"
                    self.logger.info(f"Save temp raw DEM to netCDF: {temp_file}")
                    raw_dem.save_and_load_dem(temp_file)
                    if cached_file.exists():
                        self.clean_cached_file(cached_file)
                    cached_file = temp_file

            # Clip LiDAR - ensure within bounds/foreshore
            if not self.get_instruction_general("ignore_clipping"):
                raw_dem.clip_lidar()
                temp_file = temp_folder / "raw_lidar_clipped.nc"
                self.logger.info(f"Save temp raw DEM to netCDF: {cached_file}")
                raw_dem.save_and_load_dem(temp_file)
                if cached_file.exists():
                    self.clean_cached_file(cached_file)
                cached_file = temp_file
            elif not cached_file.exists():  # Ensure saved even if empty
                cached_file = temp_folder / "raw_lidar_empty.nc"
                self.logger.info(f"Save temp raw DEM to netCDF: {cached_file}")
                raw_dem.save_and_load_dem(cached_file)

            # Add a coarse DEM if significant area without LiDAR and a coarse DEM
            coarse_dem_paths = self.get_vector_or_raster_paths(
                key="coarse_dems", data_type="raster", required=False
            )
            if (
                self.check_vector_or_raster(key="coarse_dems", api_type="raster")
                and len(coarse_dem_paths) == 0
            ):
                logging.warning(
                    "The coarse dem keyword specified in the instructions file, "
                    "but no paths recovered - empty list. Please check the "
                    "instruction file contents."
                )
            elif len(coarse_dem_paths) > 0:
                self.logger.info(f"Incorporating coarse DEMs: {coarse_dem_paths}")
                del raw_dem
                raw_dem = dem.PatchDem(
                    catchment_geometry=self.catchment_geometry,
                    patch_on_top=False,
                    drop_patch_offshore=True,
                    zero_positive_foreshore=zero_positive_foreshore,
                    initial_dem_path=cached_file,
                    elevation_range=self.get_instruction_general("elevation_range"),
                    chunk_size=self.get_processing_instructions("chunk_size"),
                    buffer_cells=self.get_instruction_general("lidar_buffer"),
                )

                # Add coarse DEMs if there are any and if area
                for coarse_dem_path in coarse_dem_paths:
                    # Stop if no areas (on land and foreshore) still without values
                    if not raw_dem.no_values_mask.any():
                        self.logger.info(
                            "No land and foreshore areas without elevation "
                            "values. Ignoring all remaining coarse DEMs."
                        )
                        break

                    status = raw_dem.add_patch(
                        patch_path=coarse_dem_path, label="coarse DEM", layer="z"
                    )
                    if status:  # Only update if the patch was added successfully.
                        temp_file = temp_folder / f"raw_dem_{coarse_dem_path.stem}.nc"
                        self.logger.info(f"Save temp raw DEM to netCDF: {temp_file}")
                        raw_dem.save_and_load_dem(temp_file)

                        # Remove previous cached file and replace with new one
                        self.clean_cached_file(cached_file)
                        cached_file = temp_file

            # Save raw DEM and clean temp folder
            self.save_dem(
                filename=pathlib.Path(self.get_instruction_path("raw_dem")),
                dataset=raw_dem.dem,
                generator=raw_dem,
                compression=self.get_instruction_general("compression"),
            )
            del raw_dem
            self.clean_temp_folder(temp_folder)
        if self.debug:
            # Record the parameter used during execution - append to existing
            subfolder = self.get_instruction_path("subfolder")
            with open(subfolder / "dem_instructions.json", "a") as file_pointer:
                json.dump(self.instructions, file_pointer, sort_keys=True, indent=2)


class HydrologicDemGenerator(BaseProcessor):
    """Create a hydrologically conditioned DEM.

    The generator combines an input DEM with hydrological features such as
    ocean bathymetry, rivers, waterways, and stopbank crest elevations. The
    data and pipeline are defined in the JSON instruction file.

    See the GitHub repository wiki or GeoFabrics/tests/ for usage examples and
    other documentation.
    """

    def __init__(self, json_instructions: json, debug: bool = True):
        super(HydrologicDemGenerator, self).__init__(
            json_instructions=json_instructions
        )
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.debug = debug

    def add_hydrological_features(
        self,
        hydrologic_dem: dem.HydrologicallyConditionedDem,
        area_threshold: float,
        catchment_dirs: pathlib.Path,
        temp_folder: pathlib.Path,
    ):
        """Add in any bathymetry data - ocean or river"""

        cached_file = None

        # Check for ocean bathymetry. Interpolate offshore if significant
        # offshore area is not covered by LiDAR
        if self.check_vector_or_raster(
            key="ocean_contours", api_type="vector"
        ) and self.check_vector_or_raster(key="ocean_points", api_type="vector"):
            self.logger.warning(
                "Both ocean_contours and ocean_points provided. Will use only "
                "ocean_points. Synethsise datasets before use to include both."
            )
            ocean_data_key = "ocean_points"
        elif self.check_vector_or_raster(key="ocean_points", api_type="vector"):
            ocean_data_key = "ocean_points"
        elif self.check_vector_or_raster(key="ocean_contours", api_type="vector"):
            ocean_data_key = "ocean_contours"
        else:
            ocean_data_key = None

        offshore_area_without_lidar = hydrologic_dem.offshore_area_with_no_data()
        offshore_area = self.catchment_geometry.offshore.area.sum()
        if (
            ocean_data_key is not None
            and offshore_area_without_lidar > offshore_area * area_threshold
        ):
            # Get the bathymetry data directory
            ocean_data_dirs = self.get_vector_or_raster_paths(
                key=ocean_data_key,
                data_type="vector",
                required=False,
            )
            if len(ocean_data_dirs) != 1:
                self.logger.warning(
                    f"{len(ocean_data_dirs)} {ocean_data_key}'s provided. "
                    f"Specficially {ocean_data_dirs}. Only consider the "
                    "first if multiple."
                )

            self.logger.info(f"Incorporating Bathymetry: {ocean_data_dirs}")

            # Load in bathymetry
            if len(ocean_data_dirs) > 0 and ocean_data_key == "ocean_points":
                ocean_points = geometry.OceanPoints(
                    points_file=ocean_data_dirs[0],
                    catchment_geometry=self.catchment_geometry,
                    z_label=self.get_instruction_general(
                        key="z_labels", subkey="ocean"
                    ),
                    is_depth=self.get_instruction_general(
                        key="is_depth", subkey="ocean"
                    ),
                )
                # Interpolate
                hydrologic_dem.interpolate_ocean_chunked(
                    ocean_points=ocean_points,
                    cache_path=temp_folder,
                    use_edge=self.get_instruction_general(
                        key="use_edge", subkey="ocean"
                    ),
                    k_nearest_neighbours=self.get_instruction_general(
                        key="nearest_k_for_interpolation", subkey="ocean"
                    ),
                    buffer=self.get_instruction_general(key="lidar_buffer"),
                    method=self.get_instruction_general(
                        key="interpolation", subkey="ocean"
                    ),
                )
                temp_file = temp_folder / "dem_added_ocean_points.nc"
                self.logger.info(f"Save DEM with ocean to netCDF: {temp_file}")
                hydrologic_dem.save_and_load_dem(temp_file)
                cached_file = temp_file
            elif len(ocean_data_dirs) > 0 and ocean_data_key == "ocean_contours":
                ocean_data = geometry.BathymetryContours(
                    ocean_data_dirs[0],
                    self.catchment_geometry,
                    z_label=self.get_instruction_general(
                        key="z_labels", subkey="ocean"
                    ),
                    region_of_interest=hydrologic_dem.calculate_offshore_no_data(),
                )
                # Interpolate
                hydrologic_dem.interpolate_ocean_bathymetry(ocean_data)
                temp_file = temp_folder / "dem_added_ocean_contours.nc"
                self.logger.info(f"Save DEM with ocean to netCDF: {temp_file}")
                hydrologic_dem.save_and_load_dem(temp_file)
                cached_file = temp_file
        # Check for waterways and interpolate if they exist
        if "waterways" in self.instructions["data_paths"]:
            # Load in all open and closed waterway elevation and extents in one go
            # Get the polygons and bathymetry and can be multiple
            subfolder = self.get_instruction_path(key="subfolder")
            elevations = []
            polygons = []
            for waterway_dict in self.instructions["data_paths"]["waterways"]:
                elevation = pathlib.Path(waterway_dict["elevations"])
                if not elevation.is_absolute():
                    elevation = subfolder / elevation
                elevations.append(elevation)
                polygon = pathlib.Path(waterway_dict["extents"])
                if not polygon.is_absolute():
                    polygon = subfolder / polygon
                polygons.append(polygon)

            self.logger.info(f"Incorporating waterways: {elevations}")

            # Load in bathymetry
            estimated_elevations = geometry.ElevationPoints(
                points_files=elevations,
                polygon_files=polygons,
                filter_osm_ids=self.get_instruction_general(
                    key="filter_waterways_by_osm_ids"
                ),
                catchment_geometry=self.catchment_geometry,
                z_labels=self.get_instruction_general(
                    key="z_labels", subkey="waterways"
                ),
            )

            # Call interpolate river on the DEM - the class checks to see if any pixels
            # actually fall inside the polygon
            if len(estimated_elevations.polygons) > 0:  # Skip if no waterways
                hydrologic_dem.add_points_within_polygon_chunked(
                    elevations=estimated_elevations,
                    method=self.get_instruction_general(
                        key="interpolation", subkey="waterways"
                    ),
                    label="waterways",
                    cache_path=temp_folder,
                )
                temp_file = temp_folder / "dem_added_waterways.nc"
                self.logger.info(
                    f"Save temp DEM with waterways added to netCDF: {temp_file}"
                )
                hydrologic_dem.save_and_load_dem(temp_file)
                # Remove previous cached file and replace with new one
                if cached_file is not None:
                    self.clean_cached_file(cached_file)
                cached_file = temp_file
        # Check for lakes
        if "lakes" in self.instructions["data_paths"]:
            # Loop through each lake in turn adding individually
            subfolder = self.get_instruction_path(key="subfolder")
            z_labels = self.get_instruction_general(key="z_labels", subkey="lakes")
            lakes = self.instructions["data_paths"]["lakes"]
            if isinstance(z_labels, str):
                z_labels = [z_labels for i in range(len(lakes))]
            elif not isinstance(z_labels, list) or len(z_labels) != len(lakes):
                raise ValueError(
                    "There is a mismatch in length between the provided z_labels "
                    f"and the lakes: {z_labels} {lakes}"
                )
            for index, lake_dict in enumerate(lakes):
                elevation = pathlib.Path(lake_dict["elevations"])
                polygon = pathlib.Path(lake_dict["extents"])
                if not elevation.is_absolute():
                    elevation = subfolder / elevation
                if not polygon.is_absolute():
                    polygon = subfolder / polygon

                self.logger.info(f"Incorporating lake: {elevation}")
                # Load in elevations
                elevations = geometry.ElevationContours(
                    points_files=[elevation],
                    polygon_files=[polygon],
                    catchment_geometry=self.catchment_geometry,
                    z_labels=z_labels[index],
                )

                if (
                    len(elevations.points_array) == 0
                    or elevations.polygons.area.sum()
                    < self.catchment_geometry.resolution**2
                ):
                    self.logger.warning(
                        "No points or an area less than one grid cell in "
                        f"lake {elevation}. Ignoring."
                    )
                    continue

                # Add lake to DEM
                hydrologic_dem.add_points_within_polygon_nearest_chunked(
                    elevations=elevations,
                    method=self.get_instruction_general(
                        key="interpolation", subkey="lakes"
                    ),
                    cache_path=temp_folder,
                    label="lakes",
                    include_edges=self.get_instruction_general(
                        key="use_edge", subkey="lakes"
                    ),
                    k_nearest_neighbours=self.get_instruction_general(
                        key="nearest_k_for_interpolation", subkey="lakes"
                    ),
                )
                temp_file = temp_folder / f"dem_added_lake_{index + 1}.nc"
                self.logger.info(
                    f"Save temp DEM with lake {index + 1} added to netCDF: {temp_file}"
                )
                hydrologic_dem.save_and_load_dem(temp_file)
                # Remove previous cached file and replace with new one
                if cached_file is not None:
                    self.clean_cached_file(cached_file)
                cached_file = temp_file
        # Load in river bathymetry and incorporate where discernable at the resolution
        if "rivers" in self.instructions["data_paths"]:
            # Loop through each river in turn adding individually
            subfolder = self.get_instruction_path(key="subfolder")
            z_labels = self.get_instruction_general(key="z_labels", subkey="rivers")
            rivers = self.instructions["data_paths"]["rivers"]
            if isinstance(z_labels, str):
                z_labels = [z_labels for i in range(len(rivers))]
            elif not isinstance(z_labels, list) or len(z_labels) != len(rivers):
                raise ValueError(
                    "There is a mismatch in length between the provided z_labels "
                    f"and the rivers: {z_labels} {rivers}"
                )
            for index, river_dict in enumerate(rivers):
                elevation = pathlib.Path(river_dict["elevations"])
                polygon = pathlib.Path(river_dict["extents"])
                if not elevation.is_absolute():
                    elevation = subfolder / elevation
                if not polygon.is_absolute():
                    polygon = subfolder / polygon

                self.logger.info(f"Incorporating river: {elevation}")

                # Load in bathymetry
                estimated_elevations = geometry.ElevationPoints(
                    points_files=[elevation],
                    polygon_files=[polygon],
                    catchment_geometry=self.catchment_geometry,
                    z_labels=z_labels[index],
                )

                if (
                    len(estimated_elevations.points_array) == 0
                    or estimated_elevations.polygons.area.sum()
                    < self.catchment_geometry.resolution**2
                ):
                    self.logger.warning(
                        "No points or an area less than one grid cell in "
                        f"river {elevation}. Ignoring."
                    )
                    continue

                # Call interpolate river on the DEM - the class checks to see if any pixels
                # actually fall inside the polygon
                hydrologic_dem.add_points_within_polygon_nearest_chunked(
                    elevations=estimated_elevations,
                    method=self.get_instruction_general(
                        key="interpolation", subkey="rivers"
                    ),
                    cache_path=temp_folder,
                    label="rivers and fans",
                    k_nearest_neighbours=self.get_instruction_general(
                        key="nearest_k_for_interpolation", subkey="rivers"
                    ),
                )
                temp_file = temp_folder / f"dem_added_rivers_{index + 1}.nc"
                self.logger.info(
                    f"Save temp DEM with rivers added to netCDF: {temp_file}"
                )
                hydrologic_dem.save_and_load_dem(temp_file)
                # Remove previous cached file and replace with new one
                if cached_file is not None:
                    self.clean_cached_file(cached_file)
                cached_file = temp_file

        # Check for stopbanks and interpolate if they exist
        if "stopbanks" in self.instructions["data_paths"]:
            # Load in all open and closed waterway elevation and extents in one go
            # Get the polygons and bathymetry and can be multiple
            subfolder = self.get_instruction_path(key="subfolder")
            elevations = []
            polygons = []
            for stopbank_dict in self.instructions["data_paths"]["stopbanks"]:
                elevation = pathlib.Path(stopbank_dict["elevations"])
                if not elevation.is_absolute():
                    elevation = subfolder / elevation
                elevations.append(elevation)
                polygon = pathlib.Path(stopbank_dict["extents"])
                if not polygon.is_absolute():
                    polygon = subfolder / polygon
                polygons.append(polygon)

            self.logger.info(f"Incorporating stopbanks: {elevations}")

            # Load in bathymetry
            estimated_elevations = geometry.ElevationPoints(
                points_files=elevations,
                polygon_files=polygons,
                catchment_geometry=self.catchment_geometry,
                z_labels=self.get_instruction_general(
                    key="z_labels", subkey="stopbanks"
                ),
            )

            # Call interpolate river on the DEM - the class checks to see if any pixels
            # actually fall inside the polygon
            if len(estimated_elevations.polygons) > 0:  # Skip if no stopbanks
                hydrologic_dem.add_points_within_polygon_chunked(
                    elevations=estimated_elevations,
                    method=self.get_instruction_general(
                        key="interpolation", subkey="stopbanks"
                    ),
                    label="stopbanks",
                    include_edges=False,
                    cache_path=temp_folder,
                )
                temp_file = temp_folder / "dem_added_stopbanks.nc"
                self.logger.info(
                    f"Save temp DEM with stopbanks added to netCDF: {temp_file}"
                )
                hydrologic_dem.save_and_load_dem(temp_file)
                # Remove previous cached file and replace with new one
                if cached_file is not None:
                    self.clean_cached_file(cached_file)
                cached_file = temp_file

        if "feature_masking" in self.instructions["data_paths"]:
            # Remove values inside feature_masking polygons - e.g. to mask stopbanks
            subfolder = self.get_instruction_path(key="subfolder")
            file_names = []
            for file_name in self.instructions["data_paths"]["feature_masking"]:
                file_name = pathlib.Path(file_name)
                if not file_name.is_absolute():
                    file_name = subfolder / file_name
                file_names.append(file_name)

            self.logger.info(f"Removing values in feature_masking: {file_names}")

            if len(file_names) > 0:
                hydrologic_dem.clip_within_polygon(
                    polygon_paths=file_names,
                    label="masked feature",
                )
                temp_file = temp_folder / "dem_feature_masking.nc"
                self.logger.info(
                    f"Save temp DEM with feature_masking added to netCDF: {temp_file}"
                )
                hydrologic_dem.save_and_load_dem(temp_file)
                if cached_file is not None:
                    self.clean_cached_file(cached_file)
                cached_file = temp_file

    def run(self):
        """Generate a hydrologically conditioned DEM."""

        # Ensure the results folder has been created
        self.create_results_folder()

        # Only include data in addition to LiDAR if the area_threshold is not covered
        area_threshold = 10.0 / 100  # Used to decide if bathymetry should be included

        # create the catchment geometry object
        self.catchment_geometry = self.create_catchment()

        # Create folder for caching raw DEM files during DEM generation
        temp_folder = self.setup_temp_folder()

        # Setup Dask cluster and client - LAZY SAVE LIDAR DEM
        cluster_kwargs = {
            "n_workers": self.get_processing_instructions("number_of_cores"),
            "threads_per_worker": 1,
            "processes": True,
            "memory_limit": self.get_processing_instructions("memory_limit"),
        }
        cluster = _create_local_cluster(**cluster_kwargs)
        with cluster, distributed.Client(cluster) as client:
            self.logger.info(f"Dask client: {client}")
            self.logger.info(f"Dask dashboard: {client.dashboard_link}")
            client.forward_logging()  # Ensure root logging configuration is used

            # setup the hydrologically conditioned DEM generator
            hydrologic_dem = dem.HydrologicallyConditionedDem(
                catchment_geometry=self.catchment_geometry,
                raw_dem_path=self.get_instruction_path("raw_dem"),
                chunk_size=self.get_processing_instructions("chunk_size"),
                interpolation_method=self.get_instruction_general(
                    key="interpolation", subkey="no_data"
                ),
            )

            # Check for and add any bathymetry information
            self.add_hydrological_features(
                hydrologic_dem=hydrologic_dem,
                temp_folder=temp_folder,
                area_threshold=area_threshold,
                catchment_dirs=self.get_instruction_path("extents"),
            )

            # fill combined dem - save results
            self.logger.info(
                "In processor.DemGenerator - write out the conditioned DEM to netCDF"
            )
            result_path = pathlib.Path(self.get_instruction_path("result_dem"))
            try:
                self.save_dem(
                    filename=result_path,
                    dataset=hydrologic_dem.dem,
                    generator=hydrologic_dem,
                    compression=self.get_instruction_general("compression"),
                )
            except (Exception, KeyboardInterrupt) as caught_exception:
                self.logger.info(
                    f"Caught error {caught_exception} and deleting"
                    "partially created netCDF output "
                    f"{self.get_instruction_path('result_dem')}"
                    " before re-raising error."
                )
                if result_path.exists():
                    result_path.unlink()
                raise caught_exception
            del hydrologic_dem
            self.clean_temp_folder(temp_folder)
        if self.debug:
            # Record the parameter used during execution - append to existing
            subfolder = self.get_instruction_path("subfolder")
            with open(subfolder / "dem_instructions.json", "a") as file_pointer:
                json.dump(self.instructions, file_pointer, sort_keys=True, indent=2)


class PatchDemGenerator(BaseProcessor):
    """Add specified patches to a GeoFabrics DEM or roughness product.

    See the README or ``GeoFabrics/tests/`` for usage examples and instruction
    files.
    """

    def __init__(self, json_instructions: json, debug: bool = True):
        super(PatchDemGenerator, self).__init__(json_instructions=json_instructions)
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.debug = debug

    def get_patch_instruction(self, key: str):
        """Return the configured patch value for ``key`` or its default, if defined."""
        defaults = {
            "patch_on_top": True,
            "drop_patch_offshore": False,
            "layer": "z",
        }

        if "patch" in self.instructions and key in self.instructions["patch"]:
            value = self.instructions["patch"][key]
            return value
        elif key in defaults:
            if "patch" not in self.instructions:
                self.instructions["patch"] = {}
            self.instructions["patch"][key] = defaults[key]
            return defaults[key]
        else:
            raise KeyError(
                f"The key: {key} is missing from the patch instructions, and"
                " does not have a default value."
            )

    def run(self):
        """Generate a patched DEM or GeoFabrics layer."""

        # Ensure the results folder has been created
        self.create_results_folder()

        # create the catchment geometry object
        self.catchment_geometry = self.create_catchment()

        # Setup cache folder
        temp_folder = self.setup_temp_folder()
        cached_file = None

        # Setup Dask cluster and client - LAZY SAVE LIDAR DEM
        cluster_kwargs = {
            "n_workers": self.get_processing_instructions("number_of_cores"),
            "threads_per_worker": 1,
            "processes": True,
            "memory_limit": self.get_processing_instructions("memory_limit"),
        }
        cluster = _create_local_cluster(**cluster_kwargs)
        with cluster, distributed.Client(cluster) as client:
            self.logger.info(f"Dask client: {client}")
            self.logger.info(f"Dask dashboard: {client.dashboard_link}")
            client.forward_logging()  # Ensure root logging configuration is used

            layer = self.get_patch_instruction("layer")
            if layer != "z" and layer != "zo":
                self.logger.error(
                    f"Invalid 'layer' option {layer}. Valid layers include "
                    "'z' or 'zo'"
                )
                raise ValueError

            # setup the DEM patch generator
            patch_dem = dem.PatchDem(
                catchment_geometry=self.catchment_geometry,
                initial_dem_path=self.get_instruction_path("raw_dem"),
                chunk_size=self.get_processing_instructions("chunk_size"),
                patch_on_top=self.get_patch_instruction("patch_on_top"),
                drop_patch_offshore=self.get_patch_instruction("drop_patch_offshore"),
                zero_positive_foreshore=self.get_instruction_general(
                    "zero_positive_foreshore"
                ),
                buffer_cells=self.get_instruction_general("lidar_buffer"),
                elevation_range=None,
            )
            patch_paths = self.get_vector_or_raster_paths(
                key="patches", data_type="raster"
            )
            if self.get_patch_instruction("patch_on_top"):
                patch_paths = patch_paths[::-1]  # Reverse so first ends up on top
            for patch_path in patch_paths:
                patch_dem.add_patch(patch_path=patch_path, label="patch", layer=layer)

                temp_file = temp_folder / f"dem_patch_{patch_path.stem}.nc"
                self.logger.info(f"Save patched DEM to netCDF: {temp_file}")
                patch_dem.save_and_load_dem(temp_file)
                # Remove previous cached file and replace with new one
                if cached_file is not None:
                    self.clean_cached_file(cached_file)
                cached_file = temp_file

            # fill combined dem - save results
            self.logger.info(
                "In processor.PatchDemGenerator - write out the patched DEM to netCDF"
            )
            try:
                self.save_dem(
                    filename=self.get_instruction_path("result_dem"),
                    dataset=patch_dem.dem,
                    generator=patch_dem,
                    compression=self.get_instruction_general("compression"),
                )
            except (Exception, KeyboardInterrupt) as caught_exception:
                pathlib.Path(self.get_instruction_path("result_dem")).unlink()
                self.logger.info(
                    f"Caught error {caught_exception} and deleting"
                    "partially created netCDF output "
                    f"{self.get_instruction_path('result_dem')}"
                    " before re-raising error."
                )
                raise caught_exception
            del patch_dem
            self.clean_temp_folder(temp_folder)
        if self.debug:
            # Record the parameter used during execution - append to existing
            subfolder = self.get_instruction_path("subfolder")
            with open(subfolder / "patch_instructions.json", "a") as file_pointer:
                json.dump(self.instructions, file_pointer, sort_keys=True, indent=2)


class RoughnessLengthGenerator(BaseProcessor):
    """Generate a roughness-length layer for a hydrologically conditioned DEM.

    The generator uses the DEM and LiDAR tiles. Its data and pipeline are
    defined in the JSON instruction file.

    The `RoughnessLengthGenerator` class contains several important class members:
     * catchment_geometry - Defines all relevant regions in a catchment required in the
       generation of a DEM as polygons.
     * roughness_dem - Adds a roughness layer to the hydrologically conditioned DEM.

    """

    def __init__(self, json_instructions: json, debug: bool = True):
        super(RoughnessLengthGenerator, self).__init__(
            json_instructions=json_instructions
        )
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.debug = debug

    def get_roughness_instruction(self, key: str):
        """Return the configured roughness value for ``key`` or its default, if defined."""
        defaults = {
            "parameters": {"std": 1 / 30, "mean": 1 / 60},
            "default_values": {
                "land": 0.014,
                "ocean": 0.004,
                "lakes": 0.004,
                "waterways": 0.004,
                "rivers": 0.004,
                "minimum": 0.00001,
                "maximum": 5,
                "paved": 0.001,
                "unpaved": 0.011,
            },
            "roads": {
                "source": "osm",
                "ignore": [
                    "pedestrian",
                    "footway",
                    "footpath",
                    "track",
                    "path",
                    "cycleway",
                ],
                "widths": {
                    "default": 8,
                    "residential": 8,
                    "tertiary": 12,
                    "secondary": 12,
                    "motorway": 12,
                },
            },
            "landuse": {"drop_offshore": True},
        }

        if "roughness" in self.instructions and key in self.instructions["roughness"]:
            roughness_instruction = self.instructions["roughness"][key]
            # ensure all default keys included if a dictionary
            if key in defaults.keys() and isinstance(roughness_instruction, dict):
                for sub_key in defaults[key]:
                    if sub_key not in roughness_instruction:
                        roughness_instruction[sub_key] = defaults[key][sub_key]
            return roughness_instruction
        elif key in defaults:
            if "roughness" not in self.instructions:
                self.instructions["roughness"] = {}
            self.instructions["roughness"][key] = defaults[key]
            return defaults[key]
        else:
            raise KeyError(
                f"The key: {key} is missing from the measured instructions, and"
                " does not have a default value."
            )

    def load_landuse_lris(self) -> bool:
        """Download a Landuse map from LRISwithin the catchment BBox."""

        defaults = {
            "landuse_to_roughness": "landuse_to_roughness.geojson",
        }
        landuse_to_roughness_path = self.get_instruction_path(
            "landuse_to_roughness", defaults=defaults
        )

        if landuse_to_roughness_path.is_file():
            landuse_polygon = geopandas.read_file(landuse_to_roughness_path)
            if landuse_polygon.area.sum() == 0:
                message = (
                    "Warning zero area landuse polygon provided. Will ignore. "
                    f"Please check {landuse_to_roughness_path} if unexpected."
                )
                self.logger.warning(message)
                return landuse_polygon
            if "roughness" not in landuse_polygon.columns:
                message = (
                    "No roughnesses defined in the landuse polygon file. This is "
                    f"required. Please check {landuse_to_roughness_path} and add."
                )
                self.logger.error(message)
                raise ValueError(message)
            return landuse_polygon

        else:  # Download from LRIS
            if not self.check_vector_or_raster("landuse", "vector"):
                message = (
                    "No roughnesses landuse dataset specified. This is required"
                    f" if using `landuse`. Please as in the instruction file."
                )
                self.logger.error(message)
                raise ValueError(message)
            landuse_paths = self.get_vector_or_raster_paths(
                "landuse", "vector", required=True
            )
            if len(landuse_paths) > 1:
                self.logger.warning(
                    f"{len(landuse_paths)} landuse datasets provided. "
                    f"Specficially {landuse_paths}. Only consider the "
                    "first if multiple."
                )
            landuse = geopandas.read_file(landuse_paths[0])

            # Standardise columns and add rougness values
            landuse_instructions = self.get_roughness_instruction("landuse")
            if landuse_instructions["landcover"] not in landuse.columns:
                message = (
                    f"Column name {landuse_instructions['landcover']} not in "
                    f"landuse dataset. Please check the instruction file and the "
                    f"dataset. Dataset columns names are: {landuse.columns}."
                )
                self.logger.error(message)
                raise ValueError(message)
            # Remove any landuse classes without a specified roughness value
            landuse = landuse[
                landuse[landuse_instructions["landcover"]].isin(
                    landuse_instructions["classes_to_roughness"].keys()
                )
            ]
            landuse["roughness"] = landuse[landuse_instructions["landcover"]].map(
                landuse_instructions["classes_to_roughness"]
            )

            if landuse_instructions["drop_offshore"]:  # Clip to land
                landuse = landuse.clip(self.catchment_geometry.land).sort_index(
                    ascending=True
                )

            landuse.rename(
                columns={landuse_instructions["landcover"]: "landcover"}, inplace=True
            )
            landuse = landuse[["geometry", "roughness", "landcover"]]

            # Save files
            landuse.to_file(landuse_to_roughness_path)
        return landuse

    def load_roads_osm(self) -> bool:
        """Download OpenStreetMap roads within the catchment BBox."""

        defaults = {
            "roads": "osm_roads.geojson",
            "roads_polygon": "osm_roads_polygon.geojson",
        }
        roads_path = self.get_instruction_path("roads", defaults=defaults)
        roads_polygon_path = self.get_instruction_path(
            "roads_polygon", defaults=defaults
        )

        if roads_polygon_path.is_file():
            roads_polygon = geopandas.read_file(roads_path)
            if roads_polygon.area.sum() == 0:
                message = (
                    "Warning zero area roads polygon provided. Will ignore. "
                    f"Please check {roads_polygon_path} if unexpected."
                )
                self.logger.warning(message)
                return roads_polygon
            if "roughness" not in roads_polygon.columns:
                message = (
                    "No roughnesses defined in the road polygon file. This is "
                    f"required. Please check {roads_polygon_path} and add."
                )
                self.logger.error(message)
                raise ValueError(message)
            return roads_polygon

        else:  # Download from OSM
            # Create area to query within
            bbox_lat_long = self.catchment_geometry.catchment.to_crs(self.OSM_CRS)

            # Construct query
            query = OSMPythonTools.overpass.overpassQueryBuilder(
                bbox=[
                    bbox_lat_long.bounds.miny[0],
                    bbox_lat_long.bounds.minx[0],
                    bbox_lat_long.bounds.maxy[0],
                    bbox_lat_long.bounds.maxx[0],
                ],
                elementType="way",
                selector="highway",
                out="body",
                includeGeometry=True,
            )

            date = (
                self.get_roughness_instruction("osm_date")
                if "osm_date" in self.instructions["roughness"]
                else None
            )
            roads = _query_overpass(query, self.logger, date=date)
            # Extract information
            element_dict = {
                "geometry": [],
                "OSM_id": [],
                "road": [],
                "surface": [],
            }

            for element in roads.elements():
                element_dict["geometry"].append(element.geometry())
                element_dict["OSM_id"].append(element.id())
                element_dict["road"].append(element.tags()["highway"])
                surface = (
                    element.tags()["surface"]
                    if "surface" in element.tags()
                    else "unclassified"
                )
                element_dict["surface"].append(surface)
            roads = (
                geopandas.GeoDataFrame(element_dict, crs=self.OSM_CRS)
                .to_crs(self.catchment_geometry.crs["horizontal"])
                .set_index("OSM_id", drop=True)
            )

            # Ignore tracks and standadise surfacing
            road_instructions = self.get_roughness_instruction("roads")
            roads = roads[~roads["road"].isin(road_instructions["ignore"])]
            for paving in ["asphalt", "concrete"]:
                roads.loc[roads["surface"] == paving, "surface"] = "paved"
            logging.info(
                f"Surfaces of {roads[roads['surface'] != 'paved']['surface'].unique()} "
                "all assumed to be unpaved."
            )
            roads.loc[roads["surface"] != "paved", "surface"] = "unpaved"

            # Add roughness'
            roughness = self.get_roughness_instruction("default_values")
            roads["roughness"] = roughness["paved"]
            roads.loc[roads["surface"] != "paved", "roughness"] = roughness["unpaved"]

            # Add widths
            roads["width"] = road_instructions["widths"]["default"]
            for key, value in road_instructions["widths"].items():
                roads.loc[roads["road"] == key, "width"] = value

            # Clip to land
            roads = roads.clip(self.catchment_geometry.land).sort_index(ascending=True)

            # Save files
            roads.to_file(roads_path)
            roads.set_geometry(roads.buffer(roads["width"] / 2), inplace=True)
            roads.to_file(roads_polygon_path)
        return roads

    def run(self):
        """Generate a roughness layer for the hydrologically conditioned DEM."""

        self.logger.info("Adding a roughness layer to the geofabric.")

        # Ensure the results folder has been created
        self.create_results_folder()

        # create the catchment geometry object
        self.catchment_geometry = self.create_catchment()

        # Get LiDAR data file-list - this may involve downloading lidar files
        lidar_datasets_info = self.get_lidar_datasets_info()

        # Get the drop_offshore_lidar selection for each dataset
        drop_offshore_lidar = self.get_instruction_general("drop_offshore_lidar")
        if isinstance(drop_offshore_lidar, bool):
            drop_offshore_lidar_bool = drop_offshore_lidar
            drop_offshore_lidar = {}
            for dataset_name in lidar_datasets_info.keys():
                drop_offshore_lidar[dataset_name] = drop_offshore_lidar_bool
        elif not isinstance(drop_offshore_lidar, dict):
            raise TypeError(
                "'drop_offshore_lidar' must be a bool or dict but "
                f"is type {type(drop_offshore_lidar)}"
            )

        # Get the roughness information
        roughness_parameters = self.get_roughness_instruction("parameters")
        default_values = self.get_roughness_instruction("default_values")

        # If roads defined download roads
        roads = self.get_roughness_instruction("roads")
        if "source" in roads and "osm" in roads["source"]:
            roads = self.load_roads_osm()
        else:
            roads = None

        landuse = self.get_roughness_instruction("landuse")
        if "source" in landuse and "lris" in landuse["source"]:
            landuse = self.load_landuse_lris()
        else:
            landuse = None

        # Create folder for caching raw DEM files during DEM generation
        temp_folder = self.setup_temp_folder()
        cached_file = temp_folder / "not_yet_created_file"

        # Setup Dask cluster and client
        cluster_kwargs = {
            "n_workers": self.get_processing_instructions("number_of_cores"),
            "threads_per_worker": 1,
            "processes": True,
            "memory_limit": self.get_processing_instructions("memory_limit"),
        }
        cluster = _create_local_cluster(**cluster_kwargs)
        with cluster, distributed.Client(cluster) as client:
            self.logger.info(f"Dask client: {client}")
            self.logger.info(f"Dask dashboard: {client.dashboard_link}")
            client.forward_logging()  # Ensure root logging configuration is used

            # setup the roughness DEM generator
            roughness_dem = dem.RoughnessDem(
                catchment_geometry=self.catchment_geometry,
                hydrological_dem_path=self.get_instruction_path("result_dem"),
                temp_folder=temp_folder,
                chunk_size=self.get_processing_instructions("chunk_size"),
                elevation_range=self.get_instruction_general("elevation_range"),
                interpolation_method=self.get_instruction_general(
                    key="interpolation", subkey="no_data"
                ),
                metadata=self.create_metadata(),
                default_values=default_values,
                drop_offshore_lidar=drop_offshore_lidar,
            )

            # Load in LiDAR tiles
            for dataset_name in lidar_datasets_info["lidar_dataset_order"]:
                dataset_info = lidar_datasets_info[dataset_name]
                dataset_info["name"] = dataset_name
                status = roughness_dem.add_lidar(
                    lidar_dataset_info=dataset_info,
                    lidar_classifications_to_keep=self.get_instruction_general(
                        "lidar_classifications_to_keep"
                    ),
                    parameters=roughness_parameters,
                )  # Note must be called after all others if it is to be complete
                if status:  # Save a cached copy of DEM to temporary memory cache
                    temp_file = temp_folder / f"geofabric_zo_{dataset_name}.nc"
                    self.logger.info(f"Save temp raw DEM to netCDF: {temp_file}")
                    roughness_dem.save_and_load_dem(temp_file)
                    if cached_file.exists():
                        self.clean_cached_file(cached_file)
                    cached_file = temp_file

            if not cached_file.exists():  # Ensure saved even if empty
                cached_file = temp_folder / "geofabric_empty.nc"
                self.logger.info(f"Save temp raw DEM to netCDF: {cached_file}")
                roughness_dem.save_and_load_dem(cached_file)

            # If landuse save temp then add in the landuse
            if landuse is not None and landuse.area.sum() > 0:

                # Add landuse to roughness
                roughness_dem.add_landuse(landuse_polygon=landuse)

                # cache the results
                temp_file = temp_folder / "geofabric_added_landuse.nc"
                self.logger.info(f"Save geofabric with landuse to netCDF: {temp_file}")
                roughness_dem.save_and_load_dem(temp_file)
                self.clean_cached_file(cached_file)
                cached_file = temp_file

            # If roads save temp then add in the roads
            if roads is not None and roads.area.sum() > 0:

                # Add roads to roughness
                roughness_dem.add_roads(roads_polygon=roads)

                # cache the results
                temp_file = temp_folder / "geofabric_added_roads.nc"
                self.logger.info(f"Save geofabric with roads to netCDF: {temp_file}")
                roughness_dem.save_and_load_dem(temp_file)
                self.clean_cached_file(cached_file)
                cached_file = temp_file

            # save results
            result_file = self.get_instruction_path("result_geofabric")
            self.logger.info(f"Write out the geofabric to netCDF: {result_file}")
            self.save_dem(
                filename=result_file,
                dataset=roughness_dem.dem,
                generator=roughness_dem,
                compression=self.get_instruction_general("compression"),
            )
            del roughness_dem
            self.clean_temp_folder(temp_folder)

        if self.debug:
            # Record the parameter used during execution - append to existing
            subfolder = self.get_instruction_path("subfolder")
            with open(subfolder / "roughness_instructions.json", "a") as file_pointer:
                json.dump(self.instructions, file_pointer, sort_keys=True, indent=2)


class MeasuredRiverGenerator(BaseProcessor):
    """Interpolate river-bed elevations from measured cross sections.

    The JSON instruction file defines the input data and pipeline.

    """

    def __init__(self, json_instructions: json, debug: bool = True):
        super(MeasuredRiverGenerator, self).__init__(
            json_instructions=json_instructions
        )
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.debug = debug

    def get_measured_instruction(self, key: str):
        """Return the configured measured-river value or its default, if defined."""
        defaults = {
            "thalweg_centre": False,
            "estimate_fan": False,
        }

        assert key in defaults or key in self.instructions["measured"], (
            f"The key: {key} is missing from the measured instructions, and"
            " does not have a default value"
        )
        if "measured" in self.instructions and key in self.instructions["measured"]:
            return self.instructions["measured"][key]
        else:
            self.instructions["measured"][key] = defaults[key]
            return defaults[key]

    def estimate_river_mouth_fan(self, defaults: dict):
        """Calculate and save depth estimates along the river mouth fan."""

        # Get the required inputs that already exist
        crs = self.get_crs()["horizontal"]
        cross_section_spacing = self.get_measured_instruction("cross_section_spacing")
        river_elevation_file = self.get_instruction_path(
            "result_elevation", defaults=defaults
        )
        river_polygon_file = self.get_instruction_path(
            "result_polygon", defaults=defaults
        )
        ocean_contour_file = self.get_vector_or_raster_paths(
            key="ocean_contours", data_type="vector"
        )[0]
        ocean_elevation_label = self.get_instruction_general(
            key="z_labels", subkey="ocean"
        )
        # Create the required river centreline and bathymetry files if they do not exist.
        # Only create for the two closest points to the river mouth
        # Ensure the transects are perpendicular to the river mouth.
        riverlines = geopandas.read_file(self.get_instruction_path("riverbanks"))
        elevations = geopandas.read_file(river_elevation_file)
        # Resample river edges at same spacing as used to interpolate
        number_of_cross_sections = len(elevations.groupby("level_0"))
        normalised_locations = (
            numpy.arange(number_of_cross_sections) * 1 / number_of_cross_sections
        )
        first_bank_points = riverlines.geometry.iloc[0].interpolate(
            normalised_locations, normalized=True
        )
        second_bank_points = riverlines.geometry.iloc[1].interpolate(
            normalised_locations, normalized=True
        )
        # Calculate the mouth centre, normal and tangent
        segment_dx = first_bank_points[0].x - second_bank_points[0].x
        segment_dy = first_bank_points[0].y - second_bank_points[0].y
        segment_length = numpy.sqrt(segment_dx**2 + segment_dy**2)
        mouth_tangent = shapely.geometry.Point(
            [segment_dx / segment_length, segment_dy / segment_length]
        )
        mouth_normal = shapely.geometry.Point([-mouth_tangent.y, mouth_tangent.x])
        mouth_centre = shapely.geometry.MultiPoint(
            [first_bank_points[0], second_bank_points[0]]
        ).centroid
        spacing = max(
            first_bank_points[0].distance(first_bank_points[1]),
            second_bank_points[0].distance(second_bank_points[1]),
        )
        # Generate and save out a river centreline file normal to the river mouth
        river_centreline = shapely.geometry.LineString(
            [
                mouth_centre,
                shapely.geometry.Point(
                    [
                        mouth_centre.x + mouth_normal.x * spacing,
                        mouth_centre.y + mouth_normal.y * spacing,
                    ]
                ),
            ]
        )
        defaults["river_centreline"] = "river_centreline_for_fan.geojson"
        river_centreline_file = self.get_instruction_path(
            "river_centreline", defaults=defaults
        )
        river_centreline = geopandas.GeoDataFrame(geometry=[river_centreline], crs=crs)
        river_centreline.to_file(river_centreline_file)
        # Create the river bathmetries with needed widths and geometry
        defaults["river_bathymetry"] = "river_bathymetry_for_fan.geojson"
        river_bathymetry_file = self.get_instruction_path(
            "river_bathymetry", defaults=defaults
        )
        elevations_clean = (
            elevations[["level_0", "z"]].groupby("level_0").min().reset_index(drop=True)
        )
        elevations_clean["geometry"] = elevations[
            elevations["level_1"] == int(elevations["level_1"].median())
        ]["geometry"].reset_index(drop=True)
        elevations_clean = elevations_clean.iloc[[0, 1]]
        elevations_clean = elevations_clean.set_geometry("geometry").set_crs(crs)
        elevations_clean["width"] = [
            first_bank_point.distance(second_bank_point)
            for first_bank_point, second_bank_point in zip(
                first_bank_points[0:2], second_bank_points[0:2]
            )
        ]
        # Add signifiers of being zero offset at bank edge and source of data
        elevations_clean["source"] = "measured"
        elevations_clean.to_file(river_bathymetry_file)

        # Create fan object
        if self.check_vector_or_raster(key="ocean_points", api_type="vector"):
            ocean_points_file = self.get_instruction_path("ocean_points")
        else:
            ocean_points_file = None
        fan = geometry.RiverMouthFan(
            aligned_channel_file=river_centreline_file,
            river_bathymetry_file=river_bathymetry_file,
            river_polygon_file=river_polygon_file,
            ocean_contour_file=ocean_contour_file,
            ocean_points_file=ocean_points_file,
            crs=crs,
            cross_section_spacing=cross_section_spacing,
            elevation_labels=["z"],
            ocean_elevation_label=ocean_elevation_label,
        )

        # Estimate the fan extents and bathymetry
        fan_polygon, fan_bathymetry = fan.polygon_and_bathymetry()
        river_polygon = geopandas.read_file(river_polygon_file)

        # Combine and save the river and fan geometries
        elevations["source"] = "measured"
        elevations.to_file(river_bathymetry_file)
        fan_bathymetry["source"] = "fan"
        combined_bathymetry = geopandas.GeoDataFrame(
            pandas.concat([elevations, fan_bathymetry], ignore_index=True),
            crs=elevations_clean.crs,
        )
        combined_bathymetry.to_file(river_bathymetry_file)
        combined_polygon = river_polygon.overlay(fan_polygon, how="union")
        combined_polygon.to_file(river_polygon_file)

    def run(self):
        """Interpolate measured river sections and save elevation outputs."""

        self.logger.info(
            "Interpolating the measured river elevations if not" "already done."
        )

        # Ensure the results folder has been created
        self.create_results_folder()

        # create the measured river interpolator object
        defaults = {
            "result_polygon": "river_polygon.geojson",
            "result_elevation": "river_elevations.geojson",
        }
        result_polygon_file = self.get_instruction_path(
            "result_polygon", defaults=defaults
        )
        result_elevations_file = self.get_instruction_path(
            "result_elevation", defaults=defaults
        )
        if self.check_instruction_path("thalweg"):
            thalweg_file = self.get_instruction_path("thalweg", defaults=defaults)
        else:
            thalweg_file = None
        # Only rerun if files don't exist
        if not (result_polygon_file.exists() and result_elevations_file.exists()):
            self.logger.info("Interpolating measured sections.")
            measured_rivers = bathymetry_estimation.InterpolateMeasuredElevations(
                riverbank_file=self.get_instruction_path("riverbanks"),
                measured_sections_file=self.get_instruction_path("measured_sections"),
                thalweg_file=thalweg_file,
                cross_section_spacing=self.get_measured_instruction(
                    "cross_section_spacing"
                ),
                crs=self.get_crs()["horizontal"],
            )
            river_polygon, river_elevations = measured_rivers.interpolate(
                samples_per_section=self.get_measured_instruction(
                    "samples_per_section"
                ),
                thalweg_centre=self.get_measured_instruction("thalweg_centre"),
            )

            # Save the generated polygon and measured elevations
            river_polygon.to_file(result_polygon_file)
            river_elevations.to_file(result_elevations_file)

        # Estimate a river fan if `estimate_fan` is True
        if self.get_measured_instruction("estimate_fan"):
            # Check if already done
            result_elevations = geopandas.read_file(result_elevations_file)
            if (
                not ("source" in result_elevations.columns)
                or not ("fan" == result_elevations["source"]).any()
            ):
                self.logger.info("Estimating the fan bathymetry.")
                self.estimate_river_mouth_fan(defaults)

        if self.debug:
            # Record the parameter used during execution - append to existing
            with open(
                self.get_instruction_path("subfolder") / "measured_instructions.json",
                "a",
            ) as file_pointer:
                json.dump(self.instructions, file_pointer, sort_keys=True, indent=2)


class RiverBathymetryGenerator(BaseProcessor):
    """Estimate river-bed depths along a main channel.

    The processor uses LiDAR-derived DEMs to characterize channel width and
    slope, then estimates and saves river bathymetry. These saved estimates can
    later be incorporated into a hydrologically conditioned DEM by
    ``HydrologicDemGenerator``.

    """

    def __init__(self, json_instructions: json, debug: bool = True):
        super(RiverBathymetryGenerator, self).__init__(
            json_instructions=json_instructions
        )
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.debug = debug

    def channel_characteristics_exist(self) -> bool:
        """Return whether channel characteristics and polygon files exist."""

        # Check if channel needs to be aligned or widths calculated
        river_characteristics_file = self.get_result_file_path(
            key="river_characteristics"
        )
        river_polygon_file = self.get_result_file_path(key="river_polygon")

        return river_characteristics_file.is_file() and river_polygon_file.is_file()

    def channel_bathymetry_exist(self) -> bool:
        """Return true if the river channel and bathymetry files exist."""

        # Check if the expected bathymetry and polygon files exist
        river_bathymetry_file = self.get_result_file_path(key="river_bathymetry")
        river_polygon_file = self.get_result_file_path(key="river_polygon")

        # Check if the river bathymetry and polygon files exist
        files_exist = river_bathymetry_file.is_file() and river_polygon_file.is_file()

        if not files_exist:
            return False

        if not self.get_bathymetry_instruction("estimate_fan"):
            return files_exist

        # Check if the fan is also present in the bathymetry output.
        bathymetry = geopandas.read_file(river_bathymetry_file)
        return (bathymetry["source"] == "fan").any()

    def alignment_exists(self) -> bool:
        """Return whether the aligned channel file exists."""

        # Check if channel needs to be aligned or widths calculated
        aligned_channel_file = self.get_result_file_path(key="aligned")

        return aligned_channel_file.is_file()

    def get_result_file_name(self, key: str = None, name: str = None) -> str:
        """Return the output filename for a result key or explicit name.

        Provide either ``key`` or ``name``.
        """

        if key is not None and name is not None:
            assert False, "Only either a key or a name can be provided"
        if key is None and name is None:
            assert False, "Either a key or a name must be provided"
        if key is not None:
            area_threshold = self.get_bathymetry_instruction("area_threshold")

            # key to output name mapping
            name_dictionary = {
                "aligned": f"aligned_river_centreline_{area_threshold}.geojson",
                "river_characteristics": "river_characteristics.geojson",
                "river_polygon": "river_polygon.geojson",
                "river_bathymetry": "river_bathymetry.geojson",
                "gnd_dem": "raw_gnd_dem.nc",
                "gnd_dem_extents": "raw_gnd_extents.geojson",
                "veg_dem": "raw_veg_dem.nc",
                "veg_dem_extents": "raw_veg_extents.geojson",
                "catchment": f"river_catchment_{area_threshold}.geojson",
                "network": f"network_river_centreline_{area_threshold}.geojson",
                "network_smoothed": f"network_river_centreline_{area_threshold}_"
                "smoothed.geojson",
            }
            return name_dictionary[key]
        else:
            return name

    def get_result_file_path(self, key: str = None, name: str = None) -> pathlib.Path:
        """Return the output path for a result key or explicit name."""

        subfolder = self.get_instruction_path("subfolder")

        name = self.get_result_file_name(key=key, name=name)

        return subfolder / name

    def get_bathymetry_instruction(self, key: str):
        """Return the configured bathymetry value or its default, if defined."""
        defaults = {
            "sampling_direction": -1,
            "minimum_slope": 0.0001,  # 0.1m per 1km
            "keep_downstream_osm": False,
            "estimate_fan": False,
            "upstream_smoothing_factor": 25,  # i.e. 25 x cross_section_spacing
            "clip_to_land": False,
        }

        assert key in defaults or key in self.instructions["rivers"], (
            f"The key: {key} is missing from the river instructions, and"
            " does not have a default value"
        )
        if "rivers" in self.instructions and key in self.instructions["rivers"]:
            return self.instructions["rivers"][key]
        else:
            self.instructions["rivers"][key] = defaults[key]
            return defaults[key]

    def get_network_channel(self) -> bathymetry_estimation.Channel:
        """Read in or create a channel from a river network."""

        # Get instructions
        cross_section_spacing = self.get_bathymetry_instruction("cross_section_spacing")

        # Check if file exists
        network_name = self.get_result_file_path(key="network")
        if network_name.is_file():
            channel = bathymetry_estimation.Channel(
                channel=geopandas.read_file(network_name),
                resolution=cross_section_spacing,
                sampling_direction=self.get_bathymetry_instruction(
                    "sampling_direction"
                ),
            )
        else:
            # Else, create if it doesn't exist
            channel = bathymetry_estimation.Channel.from_network(
                network_file=self.get_bathymetry_instruction("network_file"),
                crs=self.get_crs()["horizontal"],
                starting_id=self.get_bathymetry_instruction("network_id"),
                resolution=cross_section_spacing,
                area_threshold=self.get_bathymetry_instruction("area_threshold"),
                name_dict=self.get_bathymetry_instruction("network_columns"),
                sampling_direction=self.get_bathymetry_instruction(
                    "sampling_direction"
                ),
            )

            if self.debug:
                # Save the channel and smoothed channel derived from a river network
                network_name = self.get_result_file_path(key="network")
                if not network_name.is_file():
                    channel.channel.to_file(network_name)
                smoothed_rec_name = self.get_result_file_path(key="network_smoothed")
                if not smoothed_rec_name.is_file():
                    channel.get_parametric_spline_fit().to_file(smoothed_rec_name)
        return channel

    def get_dems(self, channel: geometry.CatchmentGeometry) -> tuple:
        """Load or create the ground and vegetation DEMs for the channel.

        Parameters
        ----------
        channel
            Catchment geometry used to define the channel region.

        Returns
        -------
        tuple
            Ground and vegetation DEM datasets.
        """

        dem_instructions = copy.deepcopy(self.instructions)
        instruction_paths = dem_instructions["data_paths"]

        # Extract instructions from JSON
        river_corridor_width = self.get_bathymetry_instruction("river_corridor_width")

        # Define ground and veg files
        gnd_file = self.get_result_file_path(key="gnd_dem")
        veg_file = self.get_result_file_path(key="veg_dem")

        # Ensure channel catchment exists and is up to date if needed
        if not gnd_file.is_file() or not veg_file.is_file():
            catchment_file = self.get_result_file_path(key="catchment")
            instruction_paths["extents"] = self.get_result_file_name(key="catchment")
            channel_catchment = channel.get_channel_catchment(
                corridor_radius=river_corridor_width / 2
            )
            channel_catchment.to_file(catchment_file)

        # Remove bathymetry contour information if it exists while creating river DEMs
        if "ocean_contours" in instruction_paths:
            instruction_paths.pop("ocean_contours")
        if (
            "vector" in dem_instructions["datasets"]
            and "linz" in dem_instructions["datasets"]["vector"]
            and "ocean_contours" in dem_instructions["datasets"]["vector"]["linz"]
        ):
            dem_instructions["datasets"]["vector"]["linz"].pop("ocean_contours")
        # Get the ground DEM
        if not gnd_file.is_file():
            # Create the ground DEM file if it has not been created yet.
            self.logger.info("Generating ground DEM.")
            instruction_paths["raw_dem"] = str(self.get_result_file_name(key="gnd_dem"))
            runner = RawLidarDemGenerator(dem_instructions)
            runner.run()
            del runner
            gc.collect()
        # Load the Ground DEM
        self.logger.info("Loading ground DEM.")  # drop band added by rasterio.open()
        gnd_dem = rioxarray.rioxarray.open_rasterio(gnd_file, masked=True).squeeze(
            "band", drop=True
        )
        # Get the vegetation DEM
        if not veg_file.is_file():
            # Create the vegetation DEM file if it has not been created yet.
            self.logger.info("Generating vegetation DEM.")
            dem_instructions["general"]["lidar_classifications_to_keep"] = (
                self.get_bathymetry_instruction("veg_lidar_classifications_to_keep")
            )
            instruction_paths["raw_dem"] = str(self.get_result_file_name(key="veg_dem"))
            runner = RawLidarDemGenerator(dem_instructions)
            runner.run()
            del runner
            gc.collect()
        # Load the Veg DEM - drop band added by rasterio.open()
        self.logger.info("Loading the vegetation DEM.")
        veg_dem = dem.rioxarray.rioxarray.open_rasterio(veg_file, masked=True).squeeze(
            "band", drop=True
        )
        return gnd_dem, veg_dem

    def align_channel(
        self,
        channel_width: bathymetry_estimation.ChannelCharacteristics,
        channel: bathymetry_estimation.Channel,
    ) -> geopandas.GeoDataFrame:
        """Align the river-network channel using LiDAR and save the result.

        Parameters
        ----------
        channel_width
            Channel-characteristics estimator used to align the network.
        channel
            Initial channel alignment from the river network.
        """

        # Get instruction parameters.
        min_channel_width = self.get_bathymetry_instruction("min_channel_width")
        network_alignment_tolerance = self.get_bathymetry_instruction(
            "network_alignment_tolerance"
        )
        river_corridor_width = self.get_bathymetry_instruction("river_corridor_width")

        bank_threshold = self.get_bathymetry_instruction("min_bank_height")
        width_centre_smoothing_multiplier = self.get_bathymetry_instruction(
            "width_centre_smoothing"
        )

        # The width of cross sections to sample
        corridor_radius = river_corridor_width / 2 + network_alignment_tolerance

        aligned_channel, sampled_cross_sections = channel_width.align_channel(
            threshold=bank_threshold,
            min_channel_width=min_channel_width,
            initial_channel=channel,
            search_radius=network_alignment_tolerance,
            width_centre_smoothing_multiplier=width_centre_smoothing_multiplier,
            cross_section_radius=corridor_radius,
        )

        # Save out results
        aligned_channel_file = self.get_result_file_path(key="aligned")
        aligned_channel.to_file(aligned_channel_file)
        if self.debug:
            sampled_cross_sections[
                ["width_line", "valid", "channel_count"]
            ].set_geometry("width_line").to_file(
                self.get_result_file_path(name="initial_widths.geojson")
            )
            sampled_cross_sections[["geometry", "channel_count", "valid"]].to_file(
                self.get_result_file_path(name="initial_cross_sections.geojson")
            )
        return aligned_channel

    def calculate_channel_characteristics(
        self,
        channel_width: bathymetry_estimation.ChannelCharacteristics,
        aligned_channel: geopandas.GeoDataFrame,
    ) -> None:
        """Estimate channel width and slope from the aligned channel.

        Parameters
        ----------
        channel_width
            Configured estimator that samples ground and vegetation DEMs and
            calculates channel widths and slopes.
        aligned_channel
            Channel alignment used when characterising the channel width, slope,
            and footprint.

        Returns
        -------
        None
            Writes the river polygon and sampled channel characteristics to
            their configured result files.
        """

        # Get instruction parameters.
        max_channel_width = self.get_bathymetry_instruction("max_channel_width")
        min_channel_width = self.get_bathymetry_instruction("min_channel_width")
        bank_threshold = self.get_bathymetry_instruction("min_bank_height")
        max_bank_height = self.get_bathymetry_instruction("max_bank_height")
        river_corridor_width = self.get_bathymetry_instruction("river_corridor_width")

        (
            sampled_cross_sections,
            river_polygon,
        ) = channel_width.estimate_width_and_slope(
            aligned_channel=aligned_channel,
            threshold=bank_threshold,
            cross_section_radius=river_corridor_width / 2,
            search_radius=max_channel_width / 2,
            min_channel_width=min_channel_width,
            max_threshold=max_bank_height,
        )

        river_polygon.to_file(self.get_result_file_path("river_polygon"))
        columns = ["geometry"]
        columns.extend(
            [
                column_name
                for column_name in sampled_cross_sections.columns
                if "slope" in column_name
                or "widths" in column_name
                or "min_z" in column_name
                or "threshold" in column_name
                or "valid" in column_name
                or "channel_count" in column_name
                or "bank_i" in column_name
            ]
        )
        sampled_cross_sections.set_geometry("river_polygon_midpoint", drop=True)[
            columns
        ].to_file(self.get_result_file_path(key="river_characteristics"))

        if self.debug:
            # Write out optional outputs
            sampled_cross_sections[columns].to_file(
                self.get_result_file_path(name="final_cross_sections.geojson")
            )
            sampled_cross_sections.set_geometry("width_line", drop=True)[
                ["geometry", "valid"]
            ].to_file(self.get_result_file_path(name="final_widths.geojson"))
            sampled_cross_sections.set_geometry("flat_midpoint", drop=True)[
                columns
            ].to_file(self.get_result_file_path(name="final_flat_midpoints.geojson"))

    def characterise_channel(self):
        """Calculate the channel width, slope and other characteristics. This requires a
        ground and vegetation DEM. This also may require alignment of the channel
        centreline.

        """

        self.logger.info("The channel hasn't been characerised. Charactreising now.")

        # Decide if aligning from river network alone, or OSM and river network
        if "osm" in self.instructions["rivers"]:
            channel_width, aligned_channel = self.align_channel_from_osm()
        else:
            channel_width, aligned_channel = self.align_channel_from_rec()
        # calculate the channel width and save results
        self.logger.info("Characterising the aligned channel.")
        self.calculate_channel_characteristics(
            channel_width=channel_width, aligned_channel=aligned_channel
        )

    def align_channel_from_rec(self) -> tuple:
        """Calculate the channel width, slope and other characteristics. This requires a
        ground and vegetation DEM. This also may require alignment of the channel
        centreline.

        """

        self.logger.info("Align from river network.")

        # Extract instructions
        cross_section_spacing = self.get_bathymetry_instruction("cross_section_spacing")
        resolution = self.get_resolution()

        # Create river network defined channel
        channel = self.get_network_channel()

        # Get DEMs - create and save if don't exist
        gnd_dem, veg_dem = self.get_dems(channel=channel)

        # Create the channel width object
        channel_width = bathymetry_estimation.ChannelCharacteristics(
            gnd_dem=gnd_dem,
            veg_dem=veg_dem,
            cross_section_spacing=cross_section_spacing,
            resolution=resolution,
            debug=self.debug,
        )

        # Align channel if required
        if not self.alignment_exists():
            self.logger.info("No aligned channel provided. Aligning the channel.")

            # Align and save the river network defined channel
            aligned_channel = self.align_channel(
                channel_width=channel_width, channel=channel
            )
        else:
            aligned_channel_file = self.get_result_file_path(key="aligned")
            aligned_channel = geopandas.read_file(aligned_channel_file)
        return channel_width, aligned_channel

    def download_osm(self):
        """Download the osm file if it doesn't already exist"""

        crs = self.get_crs()["horizontal"]

        if self.get_result_file_path(name="osm_channel_full.geojson").exists():
            osm_channel = geopandas.read_file(
                self.get_result_file_path(name="osm_channel_full.geojson")
            )
        else:
            # Create OSM defined channel
            osm = self.get_bathymetry_instruction("osm")
            query = f"({osm['type']}[waterway]({osm['id']});); out body geom;"
            osm_channel = _query_overpass(query, self.logger, date=osm.get("date"))
            osm_channel = osm_channel.elements()[0]
            osm_channel = geopandas.GeoDataFrame(
                {
                    "geometry": [osm_channel.geometry()],
                    "OSM_id": [osm_channel.id()],
                    "waterway": [osm_channel.tags()["waterway"]],
                },
                crs=self.OSM_CRS,
            ).to_crs(crs)
            osm_channel.to_file(
                self.get_result_file_path(name="osm_channel_full.geojson")
            )
        return osm_channel

    def align_channel_from_osm(
        self,
    ) -> bathymetry_estimation.ChannelCharacteristics:
        """Calculate the channel width, slope and other characteristics. This requires a
        ground and vegetation DEM. This also may require alignment of the channel
        centreline.

        """

        self.logger.info("Align from OSM.")

        # Extract instructions
        cross_section_spacing = self.get_bathymetry_instruction("cross_section_spacing")
        resolution = self.get_resolution()

        # Create river network defined channel
        channel = self.get_network_channel()
        crs = self.get_crs()["horizontal"]

        # Load or download the OSM channel
        osm_channel = self.download_osm()

        # Cut the OSM to size - give warning if OSM line shorter than network
        # Get the start and end point of the smoothed network line
        channel = channel.get_parametric_spline_fit()
        network_extents = channel.boundary.explode(index_parts=False)
        network_start, network_end = (
            network_extents.iloc[0],
            network_extents.iloc[1],
        )
        # Get the distance along the OSM that the start/end points are.
        # Note projection function is limited between [0, osm_channel.length]
        end_split_length = float(osm_channel.geometry.project(network_end)[0])
        start_split_length = float(osm_channel.geometry.project(network_start)[0])
        # Ensure the OSM line is defined mouth to upstream
        if (
            start_split_length > end_split_length
            or start_split_length >= float(osm_channel.length.item()) / 2
        ):
            # Reverse direction of the geometry
            osm_channel.loc[0, "geometry"] = shapely.geometry.LineString(
                list(osm_channel.iloc[0].geometry.coords)[::-1]
            )

        # Cut the OSM to the length of the network. Give warning if shorter.
        start_split_length = float(osm_channel.geometry.project(network_start)[0])
        if start_split_length > 0 and not self.get_bathymetry_instruction(
            "keep_downstream_osm"
        ):
            split_point = osm_channel.interpolate(start_split_length)
            osm_channel = shapely.ops.snap(
                osm_channel.loc[0].geometry, split_point.loc[0], tolerance=0.1
            )
            osm_channel = geopandas.GeoDataFrame(
                geometry=[
                    list(shapely.ops.split(osm_channel, split_point.loc[0]).geoms)[1]
                ],
                crs=crs,
            )
        elif start_split_length == 0 and not self.get_bathymetry_instruction(
            "keep_downstream_osm"
        ):
            self.logger.warning(
                "The OSM reference line starts upstream of the network line. The bottom "
                "of the network will be ignored over a straight-line distance of "
                f"{osm_channel.distance(network_start)}"
            )
        # Recalculate the end clipping position if the front was clipped.
        end_split_length = float(osm_channel.geometry.project(network_end)[0])
        if end_split_length < float(osm_channel.length[0]):
            split_point = osm_channel.interpolate(end_split_length)
            osm_channel = shapely.ops.snap(
                osm_channel.loc[0].geometry, split_point.loc[0], tolerance=0.1
            )
            osm_channel = geopandas.GeoDataFrame(
                geometry=[
                    list(shapely.ops.split(osm_channel, split_point.loc[0]).geoms)[0]
                ],
                crs=crs,
            )
        else:
            self.logger.warning(
                "The OSM reference line ends upstream of the network line. The top of "
                "the network will be ignored over a straight-line distance of "
                f"{osm_channel.distance(network_end)}"
            )
        # In case of both network points at far end ensure only short end is returned
        if start_split_length == 0 and end_split_length == 0:
            split_point = osm_channel.interpolate(channel.length)
            osm_channel = shapely.ops.snap(
                osm_channel.loc[0].geometry, split_point.loc[0], tolerance=0.1
            )
            osm_channel = geopandas.GeoDataFrame(
                geometry=[
                    list(shapely.ops.split(osm_channel, split_point.loc[0]).geoms)[0]
                ],
                crs=crs,
            )
            self.logger.warning(
                "The OSM reference line ends upstream of both ends of the network line. It "
                "will be clipped to the total length of the network line "
                f"{channel.length}. Please review if unexpected."
            )

        if self.debug:
            osm_channel.to_file(
                self.get_result_file_path(name="osm_channel_cut.geojson")
            )
        # smooth
        osm_channel = bathymetry_estimation.Channel(
            channel=osm_channel,
            resolution=cross_section_spacing,
            sampling_direction=1,
        )
        smoothed_osm_channel = osm_channel.get_parametric_spline_fit()
        smoothed_osm_channel.to_file(self.get_result_file_path(key="aligned"))
        # Get DEMs - create and save if don't exist
        gnd_dem, veg_dem = self.get_dems(channel=osm_channel)

        # Create the channel width object
        channel_width = bathymetry_estimation.ChannelCharacteristics(
            gnd_dem=gnd_dem,
            veg_dem=veg_dem,
            cross_section_spacing=cross_section_spacing,
            resolution=resolution,
            debug=self.debug,
        )

        return channel_width, smoothed_osm_channel

    def _rolling_mean_with_padding(
        self, data: geopandas.GeoSeries, number_of_samples: int
    ) -> numpy.ndarray:
        """Calculate the rolling mean of an array after padding the array with
        the edge value to ensure the derivative is smooth.

        Parameters
        ----------

        data
            The array to pad then smooth.
        number_of_samples
            The width in samples of the averaging filter
        """
        assert (
            number_of_samples > 0 and type(number_of_samples) is int
        ), "Must be more than 0 and an int"
        rolling_mean = (
            numpy.convolve(
                numpy.pad(data, int(number_of_samples / 2), "symmetric"),
                numpy.ones(number_of_samples),
                "valid",
            )
            / number_of_samples
        )
        return rolling_mean

    def _apply_upstream_smoothing(self, width_values: geopandas.GeoDataFrame) -> str:
        """Apply upstream smoothing to the width, flat_widths, thresholds, and
        slope. Store in the widths values Then result the smoothing label.
        """

        # Get the level of upstream smoothing to apply
        upstream_smoothing_factor = self.get_bathymetry_instruction(
            "upstream_smoothing_factor"
        )
        cross_section_spacing = self.get_bathymetry_instruction("cross_section_spacing")
        # Cycle through and caluclate the rolling mean
        label = f"{cross_section_spacing * upstream_smoothing_factor / 1000}km"

        # Apply smoothing via '_rolling_mean_with_padding' to each measurement
        # Slope
        width_values[f"slope_mean_{label}"] = self._rolling_mean_with_padding(
            width_values["slope"], upstream_smoothing_factor
        )
        # Width
        widths_no_nan = width_values["valid_widths"].interpolate(
            "index", limit_direction="both"
        )
        width_values[f"widths_mean_{label}"] = self._rolling_mean_with_padding(
            widths_no_nan, upstream_smoothing_factor
        )
        # Flat width
        flat_widths_no_nan = width_values["valid_flat_widths"].interpolate(
            "index", limit_direction="both"
        )
        width_values[f"flat_widths_mean_{label}"] = self._rolling_mean_with_padding(
            flat_widths_no_nan, upstream_smoothing_factor
        )
        # Threshold
        thresholds_no_nan = width_values["valid_threhold"].interpolate(
            "index", limit_direction="both"
        )
        width_values[f"thresholds_mean_{label}"] = self._rolling_mean_with_padding(
            thresholds_no_nan, upstream_smoothing_factor
        )

        return label

    def calculate_river_bed_elevations(self):
        """Estimate and save river-bed elevations using two depth methods.

        Reads the saved channel-characteristics layer, associates each row with
        the nearest river-network reach, and estimates bed elevations using
        the Neal et al. uniform-flow and Rupp and Smart hydraulic-geometry
        methods. The resulting elevations and channel attributes are written
        to the configured river-bathymetry result file. When debug output is
        enabled, the full-bank and area-adjusted depths are included as well.

        Returns
        -------
        None
            Writes the estimates to disk; no result is returned.

        Notes
        -----
        Missing reach IDs, flow, and Manning's n values are filled forward and
        backward from neighboring rows. Other missing or invalid inputs are
        not explicitly imputed and may propagate into the estimates. Negative
        depth estimates are set to zero, and depths below the configured
        threshold are raised to that threshold. Flow is in m^3 / s, width is
        in meters, slope is dimensionless, Manning's n is dimensionless, and
        elevations are in meters.
        """

        # Read in the flow file and calcaulate the depths - write out the results
        width_values = geopandas.read_file(
            self.get_result_file_path(key="river_characteristics")
        )
        width_values["source"] = "river"  # Specify as coming form river estimation
        channel = self.get_network_channel()

        # Define the ID, flow and mannings_n from the nearest reach (defined by channel)
        width_values[["id", "flow", "mannings_n"]] = numpy.nan
        for i, row in width_values.iterrows():
            if row.geometry is not None and not row.geometry.is_empty:
                distances = channel.channel.distance(width_values.loc[i].geometry)
                width_values.loc[i, ("id", "flow", "mannings_n")] = channel.channel[
                    distances == distances.min()
                ][["id", "flow", "mannings_n"]].min()
        # Fill in any missing values
        width_values[["id", "flow", "mannings_n"]] = (
            width_values[["id", "flow", "mannings_n"]].ffill().bfill()
        )
        width_values["id"] = width_values["id"].astype("int")

        # Get the level of upstream smoothing to apply
        label = self._apply_upstream_smoothing(width_values)

        # Names of values to use
        slope_name = f"slope_mean_{label}"
        min_z_name = "min_z_centre_unimodal"
        width_name = f"widths_mean_{label}"
        flat_width_name = f"flat_widths_mean_{label}"
        threshold_name = f"thresholds_mean_{label}"

        # Enfore a minimum slope - as specified in the instructions
        minimum_slope = self.get_bathymetry_instruction("minimum_slope")
        self.logger.info(f"Enforcing a minimum slope of {minimum_slope}")
        width_values.loc[width_values[slope_name] < minimum_slope, slope_name] = (
            minimum_slope
        )

        # Calculate depths and bed elevation using the Neal et al approach (Uniform flow
        # theory)
        full_bank_depth = self._calculate_neal_et_al_depth(
            width_values=width_values,
            width_name=width_name,
            slope_name=slope_name,
            threshold_name=threshold_name,
        )
        if not (full_bank_depth >= 0).all():
            self.logger.warning(
                "Unexpected negative depths. Setting to zero. "
                "Check `river_characteristics.geojson` file."
            )
            full_bank_depth[full_bank_depth < 0] = 0
        active_channel_bank_depth = self._convert_full_bank_to_channel_depth(
            full_bank_depth=full_bank_depth,
            threshold_name=threshold_name,
            flat_width_name=flat_width_name,
            full_bank_width_name=width_name,
            width_values=width_values,
        )
        # Ensure valid depths before converting to bed elevations
        if not ((full_bank_depth - width_values[threshold_name]) >= 0).all():
            mask = (full_bank_depth - width_values[threshold_name]) < 0
            self.logger.warning(
                "Depths less than the thresholds. Try reduce the "
                "`max_bank_height`. Setting to thresholds. "
                f"{mask.sum()} affected."
            )
            full_bank_depth[mask] = width_values[threshold_name][mask]
        width_values["bed_elevation_Neal_et_al"] = (
            width_values[min_z_name] - active_channel_bank_depth
        )
        if self.debug:
            # Optionally write out additional depth information
            width_values["area_adjusted_depth_Neal_et_al"] = active_channel_bank_depth
            width_values["depth_Neal_et_al"] = full_bank_depth
        # Calculate depths and bed elevation using the Rupp & Smart approach (Hydrologic
        # geometry)
        full_bank_depth = self._calculate_rupp_and_smart_depth(
            width_values=width_values,
            width_name=width_name,
            slope_name=slope_name,
            threshold_name=threshold_name,
        )
        if not (full_bank_depth >= 0).all():
            self.logger.warning(
                "Unexpected negative depths. Setting to zero. "
                "Check `river_characteristics.geojson` file."
            )
            full_bank_depth[full_bank_depth < 0] = 0
        active_channel_bank_depth = self._convert_full_bank_to_channel_depth(
            full_bank_depth=full_bank_depth,
            threshold_name=threshold_name,
            flat_width_name=flat_width_name,
            full_bank_width_name=width_name,
            width_values=width_values,
        )
        # Ensure valid depths before converting to bed elevations
        if not ((full_bank_depth - width_values[threshold_name]) >= 0).all():
            mask = (full_bank_depth - width_values[threshold_name]) < 0
            self.logger.warning(
                "Depths less than the thresholds. Try reduce the "
                "`max_bank_height`. Setting to thresholds. "
                f"{mask.sum()} affected."
            )
            full_bank_depth[mask] = width_values[threshold_name][mask]
        width_values["bed_elevation_Rupp_and_Smart"] = (
            width_values[min_z_name] - active_channel_bank_depth
        )
        if self.debug:
            # Optionally write out additional depth information
            width_values["area_adjusted_depth_Rupp_and_Smart"] = (
                active_channel_bank_depth
            )
            width_values["depth_Rupp_and_Smart"] = full_bank_depth
        # Save the bed elevations
        values_to_save = [
            "geometry",
            "bed_elevation_Neal_et_al",
            "bed_elevation_Rupp_and_Smart",
            min_z_name,
            width_name,
            flat_width_name,
            "source",
        ]
        if self.debug:
            # Optionally write out additional depth information
            values_to_save.extend(
                [
                    "depth_Neal_et_al",
                    "depth_Rupp_and_Smart",
                    "area_adjusted_depth_Neal_et_al",
                    "area_adjusted_depth_Rupp_and_Smart",
                ]
            )
        # Save the widths and depths
        width_values[values_to_save].rename(
            columns={min_z_name: "bank_height", width_name: "width"}
        ).to_file(self.get_result_file_path(key="river_bathymetry"))

    def _calculate_neal_et_al_depth(
        self, width_values, width_name, slope_name, threshold_name
    ):
        """Estimate depth using the uniform-flow method described by Neal et al.

        Parameters
        ----------
        width_values
            Channel characteristics used in the estimate.
        width_name
            Column containing channel width values.
        slope_name
            Column containing downstream channel slope values.
        threshold_name
            Column containing bank-height thresholds.
        """

        full_bank_depth = (
            width_values["mannings_n"]
            * width_values["flow"]
            / (numpy.sqrt(width_values[slope_name]) * width_values[width_name])
        ) ** (3 / 5)
        return full_bank_depth

    def _calculate_rupp_and_smart_depth(
        self, width_values, width_name, slope_name, threshold_name
    ):
        """Calculate the hydraulic geometry depth estimate described by Rupp
        and Smart.

        Parameters
        ----------
        width_values
            Channel characteristics used in the estimate.
        width_name
            Column containing channel width values.
        slope_name
            Column containing downstream channel slope values.
        threshold_name
            Column containing bank-height thresholds.
        """

        a = 0.745
        b = 0.305
        K_0 = 6.16
        full_bank_depth = (
            width_values["flow"]
            / (K_0 * width_values[width_name] * width_values[slope_name] ** b)
        ) ** (1 / (1 + a))
        return full_bank_depth

    def _convert_full_bank_to_channel_depth(
        self,
        full_bank_depth,
        threshold_name,
        flat_width_name,
        full_bank_width_name,
        width_values,
    ):
        """Convert full-bank depth to channel depth using estimated channel geometry.

        Parameters
        ----------
        full_bank_depth
            Estimated depth at full-bank flow.
        threshold_name
            Column containing bank-height thresholds.
        flat_width_name
            Column containing the flat-water channel width.
        full_bank_width_name
            Column containing full-bank channel width.
        width_values
            Channel characteristics used in the conversion.
        """

        # Calculate the estimated full bank flow area
        full_flood_area = full_bank_depth * width_values[full_bank_width_name]

        # Threshold is the depth of flood water above the water surface
        threshold = width_values[threshold_name]

        # Calculate the area of flood waters (i.e. above the water surface)
        above_water_area = threshold * width_values[full_bank_width_name]
        # Calculate the above water area that is actually banks (assume linear)
        exposed_bank_area = (
            threshold
            * (width_values[full_bank_width_name] - width_values[flat_width_name])
            / 2
        )
        if not (exposed_bank_area >= 0).all():
            self.logger.warning(
                "The exposed bank area is not always postive. " "Setting to zero."
            )
            exposed_bank_area[exposed_bank_area < 0] = 0
        extra_flood_area = above_water_area - exposed_bank_area

        # The area to convert to the active 'flat' channel depth
        flat_flow_area = full_flood_area - extra_flood_area

        # Calculate the depth from the area
        flat_flow_depth = flat_flow_area / width_values[flat_width_name]

        # Ensure not negative
        if not (flat_flow_depth >= 0).all():
            self.logger.warning(
                "Negative area-adjusted depths. Try reduce the "
                "`max_bank_height`. Setting to zero. # affected: "
                f"{len(flat_flow_depth[flat_flow_depth < 0])}."
            )
            flat_flow_depth[flat_flow_depth < 0] = 0

        return flat_flow_depth

    def estimate_river_mouth_fan(self):
        """Calculate and save depth estimates along the river mouth fan."""

        # Required inputs
        crs = self.get_crs()["horizontal"]
        cross_section_spacing = self.get_bathymetry_instruction("cross_section_spacing")
        river_bathymetry_file = self.get_result_file_path(key="river_bathymetry")
        river_polygon_file = self.get_result_file_path(key="river_polygon")
        aligned_channel_file = self.get_result_file_path(key="aligned")
        ocean_elevation_label = self.get_instruction_general(
            key="z_labels", subkey="ocean"
        )

        # Create fan object
        if self.check_vector_or_raster(key="ocean_contours", api_type="vector"):
            ocean_contour_file = self.get_vector_or_raster_paths(
                key="ocean_contours", data_type="vector"
            )[0]
        else:
            ocean_contour_file = None
        if self.check_vector_or_raster(key="ocean_points", api_type="vector"):
            ocean_points_file = self.get_vector_or_raster_paths(
                "ocean_points", data_type="vector"
            )[0]
        else:
            ocean_points_file = None
        if ocean_points_file is None and ocean_contour_file is None:
            raise ValueError(
                "Need either 'ocean_points' or 'ocean_contours' specified "
                "if a river mouth fan is to be estimated. Neither provided."
            )
        fan = geometry.RiverMouthFan(
            aligned_channel_file=aligned_channel_file,
            river_bathymetry_file=river_bathymetry_file,
            river_polygon_file=river_polygon_file,
            ocean_contour_file=ocean_contour_file,
            ocean_points_file=ocean_points_file,
            crs=crs,
            cross_section_spacing=cross_section_spacing,
            elevation_labels=[
                "bed_elevation_Neal_et_al",
                "bed_elevation_Rupp_and_Smart",
            ],
            ocean_elevation_label=ocean_elevation_label,
        )

        # Estimate the fan extents and bathymetry
        fan_polygon, fan_bathymetry = fan.polygon_and_bathymetry()
        river_bathymetry = geopandas.read_file(river_bathymetry_file)
        river_polygon = geopandas.read_file(river_polygon_file)

        # Combine and save the river and fan geometries
        fan_bathymetry["source"] = "fan"
        fan_bathymetry["bank_height"] = numpy.nan  # No bank height info in ocean
        combined_bathymetry = geopandas.GeoDataFrame(
            pandas.concat(
                [fan_bathymetry.loc[::-1], river_bathymetry], ignore_index=True
            ),
            crs=river_bathymetry.crs,
        )
        combined_bathymetry.to_file(river_bathymetry_file)
        combined_polygon = river_polygon.overlay(fan_polygon, how="union")
        combined_polygon = (
            geopandas.GeoDataFrame(
                geometry=combined_polygon.buffer(self.get_resolution())
            )
            .dissolve()
            .buffer(-self.get_resolution())
        )
        combined_polygon.to_file(river_polygon_file)

    def run(self):
        """Characterize the river channel and estimate channel and fan bathymetry."""

        self.logger.info("Adding river and fan bathymetry if it doesn't already exist.")

        # Ensure the results folder has been created
        self.create_results_folder()

        # Characterise river channel if not already done - may generate DEMs
        if not self.channel_characteristics_exist():
            self.characterise_channel()
        # Estimate channel and fan depths if not already done
        if not self.channel_bathymetry_exist():
            self.logger.info("Estimating the channel bathymetry.")

            # Calculate and save river bathymetry depths
            self.calculate_river_bed_elevations()
            # check if the river mouth is to be estimated
            if self.get_bathymetry_instruction("estimate_fan"):
                self.logger.info("Estimating the fan bathymetry.")
                self.estimate_river_mouth_fan()
        if self.debug:
            # Record the parameter used during execution - append to existing
            with open(
                self.get_instruction_path("subfolder") / "rivers_instructions.json",
                "a",
            ) as file_pointer:
                json.dump(self.instructions, file_pointer, sort_keys=True, indent=2)


class WaterwayBedElevationEstimator(BaseProcessor):
    """Estimate bed elevations for waterways and tunnels.

    Sample a DEM around tunnels to estimate their bed elevations, and enforce
    downhill elevations along open waterways.

    """

    def __init__(self, json_instructions: json, debug: bool = True):
        super(WaterwayBedElevationEstimator, self).__init__(
            json_instructions=json_instructions
        )
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        self.debug = debug

    def load_dem(self, filename: pathlib.Path):
        """Load a DEM"""
        chunk_size = self.get_processing_instructions("chunk_size")
        if chunk_size is not None:
            chunks = {"x": chunk_size, "y": chunk_size}
        else:
            chunks = True

        dem = rioxarray.rioxarray.open_rasterio(
            filename,
            masked=True,
            parse_coordinates=True,
            chunks=chunks,
        ).squeeze("band", drop=True)
        return dem

    def get_waterways_instruction(self, key: str):
        """Return a waterways instruction value, using its default if defined.

        Parameters
        ----------
        key
            Name of the waterways instruction to retrieve.

        Returns
        -------
        object
            Configured value or the default for ``key``.
        """
        defaults = {
            "source": "osm",
        }

        assert key in defaults or key in self.instructions["waterways"], (
            f"The key: '{key}' is missing from the waterways instructions, and"
            " does not have a default value"
        )
        if "waterways" in self.instructions and key in self.instructions["waterways"]:
            return self.instructions["waterways"][key]
        else:
            self.instructions["waterways"][key] = defaults[key]
            return defaults[key]

    def get_result_file_name(self, key: str, index: int) -> str:
        """Return the name of the file to save."""

        # key to output name mapping
        name_dictionary = {
            "raw_dem": f"waterways_raw_dem_{index}.nc",
            "open_polygon": "open_waterways_polygon.geojson",
            "open_elevation": "open_waterways_elevation.geojson",
            "closed_polygon": "closed_waterways_polygon.geojson",
            "closed_elevation": "closed_waterways_elevation.geojson",
            "waterways_polygon": f"waterways_polygon_{index}.geojson",
            "waterways": "waterways.geojson",
        }
        return name_dictionary[key]

    def get_result_file_path(self, key: str, index: int = None) -> pathlib.Path:
        """Return the path for a waterway output file."""

        subfolder = self.get_instruction_path("subfolder")

        name = self.get_result_file_name(key=key, index=index)

        return subfolder / name

    def waterway_elevations_exists(self):
        """Return whether outputs for open and closed waterways have been saved."""

        closed_polygon_file = self.get_result_file_path(key="closed_polygon")
        closed_elevation_file = self.get_result_file_path(key="closed_elevation")
        open_polygon_file = self.get_result_file_path(key="open_polygon")
        open_elevation_file = self.get_result_file_path(key="open_elevation")
        if (
            closed_polygon_file.is_file()
            and closed_elevation_file.is_file()
            and open_polygon_file.is_file()
            and open_elevation_file.is_file()
        ):
            return True
        else:
            return False

    def minimum_elevation_in_polygon(
        self, geometry: shapely.geometry.Polygon, dem: xarray.Dataset
    ):
        """Return the minimum non-missing DEM elevation inside a polygon.

        Parameters
        ----------
        geometry
            Polygon to sample. Its coordinates must use the same CRS as
            ``dem``; this method does not reproject it.
        dem
            DEM dataset containing a ``z`` variable and ``x``/``y``
            coordinates.

        Returns
        -------
        float
            Minimum ``z`` value after clipping the bounding-box window to the
            polygon. Returns NaN if the clipped raster contains no valid
            elevations.

        Notes
        -----
        CRS match those of the DEM also defined in the instruction JSON file.
        """

        # Index in polygon bbox
        bbox = geometry.bounds

        # Select the bounding-box window, supporting ascending or descending axes.
        y_slice = (
            slice(bbox[1], bbox[3])
            if dem.y[-1] - dem.y[0] > 0
            else slice(bbox[3], bbox[1])
        )
        x_slice = (
            slice(bbox[0], bbox[2])
            if dem.x[-1] - dem.x[0] > 0
            else slice(bbox[2], bbox[0])
        )
        small_z = dem.z.sel(x=x_slice, y=y_slice)

        # clip to polygon and return minimum elevation
        return float(small_z.rio.clip([geometry]).min())

    def estimate_closed_elevations(self, waterways: geopandas.GeoDataFrame):
        """Sample the DEM around the tunnels to estimate the bed elevation."""

        # Return if already generated. Otherwise calculate.
        polygon_file = self.get_result_file_path(key="closed_polygon")
        elevation_file = self.get_result_file_path(key="closed_elevation")
        if polygon_file.is_file() and elevation_file.is_file():
            self.logger.info("Closed waterways already recorded. ")
            return
        # Define polygons to calculate lowest elevation
        closed_waterways = waterways[waterways["tunnel"]]
        closed_waterways["polygon"] = closed_waterways.buffer(
            closed_waterways["width"].to_numpy()
        )

        # If no closed waterways write out empty files and return
        if len(closed_waterways) == 0:
            closed_waterways["z"] = []
            closed_waterways.set_geometry("polygon", drop=True)[
                ["geometry", "width", "z"]
            ].to_file(polygon_file)
            closed_waterways.drop(columns=["polygon"]).to_file(elevation_file)
            return

        # Sample the minimum elevation at each tunnel
        elevations = []
        for index, row in closed_waterways.iterrows():
            dem_file = self.get_result_file_path(key="raw_dem", index=index)
            dem = self.load_dem(filename=dem_file)
            polygon = shapely.ops.clip_by_rect(row.polygon, *dem.rio.bounds())
            if polygon.area > 0:
                elevations.append(
                    self.minimum_elevation_in_polygon(geometry=polygon, dem=dem)
                )
            else:
                elevations.append(numpy.nan)

        # Create sampled points to go with the sampled elevations
        points = closed_waterways["geometry"].apply(
            lambda row: shapely.geometry.MultiPoint(
                [
                    # Ensure even spacing across the length of the waterway
                    row.interpolate(
                        i
                        * row.length
                        / int(numpy.ceil(row.length / self.get_resolution()))
                    )
                    for i in range(
                        int(numpy.ceil(row.length / self.get_resolution())) + 1
                    )
                ]
            )
        )
        points = geopandas.GeoDataFrame(
            {
                "z": elevations,
                "geometry": points,
                "width": closed_waterways["width"],
            },
            crs=closed_waterways.crs,
        )
        closed_waterways["z"] = elevations
        # Remove any NaN areas (where no LiDAR data to estimate elevations)
        nan_filter = (
            points.explode(ignore_index=False, index_parts=True)["z"]
            .notnull()
            .groupby(level=0)
            .all()
            .values
        )
        if not nan_filter.all():
            self.logger.warning(
                "Some open waterways are being ignored as there is not enough data to "
                "estimate their elevations."
            )
        points_exploded = points[nan_filter].explode(
            ignore_index=False, index_parts=True
        )
        closed_waterways = closed_waterways[nan_filter]

        # Save out polygons and elevations
        closed_waterways.set_geometry("polygon", drop=True)[
            ["geometry", "width", "z"]
        ].to_file(polygon_file)
        points_exploded.to_file(elevation_file)

    def estimate_open_elevations(self, waterways: geopandas.GeoDataFrame):
        """Sample the DEM along the open waterways to enforce a decreasing elevation."""

        # Return if already generated. Otherwise calculate.
        polygon_file = self.get_result_file_path(key="open_polygon")
        elevation_file = self.get_result_file_path(key="open_elevation")
        if polygon_file.is_file() and elevation_file.is_file():
            self.logger.info("Open waterways already recorded. ")
            return
        # Define polygons
        open_waterways = waterways[numpy.logical_not(waterways["tunnel"])]
        open_waterways = open_waterways[~open_waterways.geometry.isna()]

        # sample polygons at end of each waterway and order uphill first
        open_waterways["start_elevation"] = numpy.nan
        open_waterways["end_elevation"] = numpy.nan
        for index, row in open_waterways.iterrows():
            dem_file = self.get_result_file_path(key="raw_dem", index=index)
            dem = self.load_dem(filename=dem_file)

            waterway = shapely.ops.clip_by_rect(row.geometry, *dem.rio.bounds())
            start_elevation = self.minimum_elevation_in_polygon(
                geometry=waterway.interpolate(0).buffer(row.width), dem=dem
            )
            end_elevation = self.minimum_elevation_in_polygon(
                geometry=waterway.interpolate(1, normalized=True).buffer(row.width),
                dem=dem,
            )
            if start_elevation < end_elevation:
                waterway = waterway.reverse()
                start_elevation, end_elevation = (end_elevation, start_elevation)
            open_waterways.loc[index, "start_elevation"] = start_elevation
            open_waterways.loc[index, "end_elevation"] = end_elevation
            open_waterways.loc[index, "geometry"] = waterway

        # Remove any waterways without data to assess elevations
        nan_filter = (
            open_waterways[["start_elevation", "end_elevation"]]
            .notnull()
            .all(axis=1)
            .values
        )
        if not nan_filter.all():
            self.logger.warning(
                "Some open waterways are being ignored as there is not enough data to "
                "estimate their elevations."
            )
        open_waterways = open_waterways[nan_filter]

        # save out the polygons
        open_waterways.buffer(open_waterways["width"].to_numpy()).to_file(polygon_file)

        # If no closed waterways write out empty files and return
        if len(open_waterways) == 0:
            open_waterways["z"] = []
            open_waterways.to_file(elevation_file)
            return

        # Sample down-slope location along each line
        def sample(geometry):
            """Sample evenly spaced points along a polyline."""

            resolution = self.get_resolution()
            number_of_samples = int(numpy.ceil(geometry.length / resolution))
            normalised_sample_indices = (
                numpy.array(range(number_of_samples + 1)) / number_of_samples
            )

            sampled_multipoints = shapely.geometry.MultiPoint(
                geometry.interpolate(normalised_sample_indices, normalized=True)
            )

            return sampled_multipoints

        open_waterways["points"] = open_waterways["geometry"].apply(
            lambda geometry: sample(geometry=geometry)
        )

        open_waterways = open_waterways.set_geometry("points", drop=True)[
            ["geometry", "width"]
        ]
        # sort index needed to ensure correct behaviour of the explode function
        open_waterways = open_waterways.sort_index(ascending=True).explode(
            ignore_index=False, index_parts=True, column="geometry"
        )
        open_waterways["polygons"] = open_waterways.buffer(
            open_waterways["width"].to_numpy()
        )

        # Sample the minimum elevations along each  open waterway
        open_waterways["z"] = numpy.nan
        for index, rows in open_waterways.groupby(level=0):
            dem_file = self.get_result_file_path(key="raw_dem", index=index)
            dem = self.load_dem(filename=dem_file)
            sampled_elevations = rows["polygons"].apply(
                lambda geometry: self.minimum_elevation_in_polygon(
                    geometry=geometry, dem=dem
                )
            )
            open_waterways.loc[index, "z"] = sampled_elevations

        # Check open waterways take into account culvert bed elevations
        closed_polygons = geopandas.read_file(
            self.get_result_file_path(key="closed_polygon")
        )
        # Check each culvert
        if len(closed_polygons) > 0:
            for closed_polygon, closed_elevation in zip(
                closed_polygons["geometry"], closed_polygons["z"]
            ):
                # Take the nearest closed elevation if lower
                elevations_near_culvert = open_waterways.clip(closed_polygon)
                indices_to_replace = elevations_near_culvert.index[
                    elevations_near_culvert["z"] > closed_elevation
                ]
                open_waterways.loc[indices_to_replace, "z"] = closed_elevation
        # Ensure the sampled elevations monotonically decrease
        for index, waterway_points in open_waterways.groupby(level=0):
            open_waterways.loc[(index,), ("z")] = numpy.fmin.accumulate(
                waterway_points["z"]
            )
        # Save bathymetry
        open_waterways[["geometry", "width", "z"]].to_file(elevation_file)

    def create_dem(self, waterways: geopandas.GeoDataFrame) -> xarray.Dataset:
        """Create and return a DEM at a resolution 1.5x the waterway width."""

        # Download all rasters before creating individual DEMs to avoid overlap
        self.logger.info(
            "Download any missing rasters over the waterways region prior to "
            "DEM generation for all waterway regions."
        )
        catchment_geometry = self.catchment_geometry
        self.catchment_geometry = geometry.CatchmentGeometry(
            self.get_result_file_path(key="waterways"),
            self.get_crs(),
            self.get_resolution(),
            foreshore_buffer=2,
        )
        catchment_geometry.land = self.get_result_file_path(key="waterways")
        self.get_vector_or_raster_paths(
            key="coarse_dems", data_type="raster", required=False
        )
        self.catchment_geometry = catchment_geometry

        # Check if all DEMs are already made
        for index, row in waterways.iterrows():
            dem_file = self.get_result_file_path(key="raw_dem", index=index)
            if not dem_file.is_file():
                # Create DEM over the waterway region
                # Save out the waterway polygons as a file with a single multipolygon
                waterways_polygon_file = self.get_result_file_path(
                    key="waterways_polygon", index=index
                )
                waterways_polygon = geopandas.GeoDataFrame(
                    geometry=[row.geometry.buffer(row.width)], crs=waterways.crs
                )
                waterways_polygon.to_file(waterways_polygon_file)

                # Create DEM generation instructions
                dem_instructions = self.instructions
                dem_instruction_paths = dem_instructions["data_paths"]
                dem_instruction_paths["extents"] = waterways_polygon_file.name
                dem_instruction_paths["raw_dem"] = dem_file.name
                if "general" not in dem_instructions:
                    dem_instructions["general"] = {}
                dem_instructions["general"]["ignore_clipping"] = True

                # Create the ground DEM file if it has not been created yet.
                self.logger.info(f"Generating DEM for waterway {index}.")
                runner = RawLidarDemGenerator(self.instructions)
                runner.run()
                del runner
                gc.collect()
                xarray.backends.file_manager.FILE_CACHE.clear()
        return

    def load_waterways(self) -> bool:
        """Download OpenStreetMap waterways and tunnels within the catchment BBox."""

        waterways_path = self.get_result_file_path(key="waterways")
        source = self.get_waterways_instruction("source")

        if waterways_path.is_file():
            waterways = geopandas.read_file(waterways_path)
            if len(waterways) == 0:  # return if empty instead of further checks
                self.logger.warning(
                    "No waterways. Delete if unexpected & either regenerate if "
                    "source is file or rerun if source is OSM."
                )
                return waterways
            if source == "osm":
                waterways = waterways.set_index("OSM_id", drop=True)
            if "width" not in waterways.columns and source == "osm":
                message = (
                    "For an 'osm' source, the waterways file is generated by "
                    f" GeoFabrics. Please remove {waterways_path} before run."
                )
                self.logger.error(message)
                raise ValueError(message)
            if "width" not in waterways.columns:
                if "width" not in self.instructions["waterways"]:
                    message = (
                        "No waterways width defined either as a entry in the "
                        "instruction file, or as a column in the waterways "
                        f"file: {waterways_path}"
                    )
                    self.logger.error(message)
                    raise ValueError(message)
                widths = self.get_waterways_instruction("widths")
                if isinstance(widths, dict):
                    waterways["width"] = waterways["waterway"].apply(
                        lambda waterway: widths[waterway]
                    )
                else:  # Assume in int / float
                    waterways["width"] = widths
        elif source == "file":
            waterways = geopandas.read_file(self.get_instruction_path("waterways"))
            if "width" not in waterways.columns:
                message = (
                    "No waterways width defined either as a entry in the "
                    "instruction file, or as a column in the waterways "
                    f"file: {waterways_path}"
                )
                self.logger.error(message)
                raise ValueError(message)
            if "tunnel" not in waterways.columns:
                message = (
                    "No tunnel label defined as a column in the waterways "
                    f"file: {waterways_path}. Assuming all are not tunnels."
                )
                self.logger.info(message)
                waterways["tunnel"] = False
            # Clip to land
            waterways = waterways.clip(self.catchment_geometry.land).sort_index(
                ascending=True
            )
            # Save clipped file in waterways folder
            waterways.to_file(waterways_path)

        elif source == "osm":
            # Create area to query within
            bbox_lat_long = self.catchment_geometry.catchment.to_crs(self.OSM_CRS)

            # Construct query
            query = OSMPythonTools.overpass.overpassQueryBuilder(
                bbox=list(bbox_lat_long.total_bounds[[1, 0, 3, 2]]),
                elementType="way",
                selector="waterway",
                out="body",
                includeGeometry=True,
            )

            date = (
                self.get_waterways_instruction("osm_date")
                if "osm_date" in self.instructions["waterways"]
                else None
            )
            waterways = _query_overpass(query, self.logger, date=date)
            # Extract information
            element_dict = {
                "geometry": [],
                "OSM_id": [],
                "waterway": [],
                "tunnel": [],
            }

            for element in waterways.elements():
                element_dict["geometry"].append(element.geometry())
                element_dict["OSM_id"].append(element.id())
                element_dict["waterway"].append(element.tags()["waterway"])
                element_dict["tunnel"].append("tunnel" in element.tags().keys())
            waterways = (
                geopandas.GeoDataFrame(element_dict, crs=self.OSM_CRS)
                .to_crs(self.catchment_geometry.crs["horizontal"])
                .set_index("OSM_id", drop=True)
            )

            # Remove polygons
            waterways = waterways[waterways.geometry.type == "LineString"].sort_index(
                ascending=True
            )

            # Get specified widths
            widths = self.get_waterways_instruction("widths")
            # Check if rivers are specified and remove if not
            if "ditch" not in widths.keys():
                widths["ditch"] = widths["drain"]
            # Identify and remove undefined waterway types
            for waterway_label in waterways["waterway"].unique():
                if waterway_label not in widths.keys():
                    waterways = waterways[waterways["waterway"] != waterway_label]
                    self.logger.info(
                        f"{waterway_label} is not in the specified widths and"
                        " is being removed"
                    )
            # Add width label
            waterways["width"] = waterways["waterway"].apply(
                lambda waterway: widths[waterway]
            )
            # Clip to land
            waterways = waterways.clip(self.catchment_geometry.land).sort_index(
                ascending=True
            )

            # Save file
            waterways.to_file(waterways_path)
        else:
            message = (
                f"waterways source of {source} is not supported. Only 'osm' and 'file' "
                "supported currently."
            )
            logging.error(message)
            raise ValueError(message)
        # Remove any empty results
        if waterways.is_empty.any():
            self.logger.warning(
                f"Some waterways are empty: {waterways[~waterways.is_empty]}. Removing."
            )
        waterways = waterways[~waterways.is_empty]

        return waterways

    def run(self):
        """Estimate and save bed elevations for waterways and tunnels."""

        # Don't reprocess if already estimated
        if self.waterway_elevations_exists():
            self.logger.info("Waterway and tunnel bed elevations already estimated.")
            return
        self.logger.info(
            "Estimating waterway and tunnel bed elevation from OpenStreetMap."
        )

        # Ensure the results folder has been created
        self.create_results_folder()

        # Load in catchment
        self.catchment_geometry = self.create_catchment()

        # Download waterways and tunnels from OSM - the only option currently
        source = self.get_waterways_instruction("source")
        if source == "osm" or source == "file":
            waterways = self.load_waterways()
        else:
            message = (
                "'osm' (OpenStreetMap) and 'file' are the only "
                "'source' options currently supported. Please log an issue on "
                "GitHub if you want another added."
            )
            self.logger.error(message)
            raise ValueError(message)

        # If there are no waterways, write empty output files and exit.
        if len(waterways) == 0:
            self.logger.warning(
                "There are no waterways in the catchment. Writing empty "
                "polygon and elevation files, then returning."
            )
            crs = self.catchment_geometry.crs["horizontal"]
            polygons = geopandas.GeoDataFrame({"geometry": []}, crs=crs)
            elevations = geopandas.GeoDataFrame(
                {"geometry": [], "width": [], "z": []}, crs=crs
            )
            polygons.to_file(self.get_result_file_path(key="open_polygon"))
            polygons.to_file(self.get_result_file_path(key="closed_polygon"))
            elevations.to_file(self.get_result_file_path(key="open_elevation"))
            elevations.to_file(self.get_result_file_path(key="closed_elevation"))
            return
        # Create a DEM where the waterways and tunnels are
        self.create_dem(waterways=waterways)

        # Estimate the waterway and tunnel bed elevations from the DEM
        self.estimate_closed_elevations(waterways=waterways)
        self.estimate_open_elevations(waterways=waterways)

        if self.debug:
            # Record the parameter used during execution - append to existing
            with open(
                self.get_instruction_path("subfolder") / "waterway_instructions.json",
                "a",
            ) as file_pointer:
                json.dump(self.instructions, file_pointer, sort_keys=True, indent=2)


class StopbankCrestElevationEstimator(BaseProcessor):
    """Estimate stopbank crest elevations from a DEM of the surrounding area.

    Crest elevations are estimated from the highest values sampled along each
    stopbank.

    """

    def __init__(self, json_instructions: json, debug: bool = True):
        super(StopbankCrestElevationEstimator, self).__init__(
            json_instructions=json_instructions
        )
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        self.debug = debug

    def load_dem(self, filename: pathlib.Path):
        """Load a DEM"""
        chunk_size = self.get_processing_instructions("chunk_size")
        if chunk_size is not None:
            chunks = {"x": chunk_size, "y": chunk_size}
        else:
            chunks = True

        dem = rioxarray.rioxarray.open_rasterio(
            filename,
            masked=True,
            parse_coordinates=True,
            chunks=chunks,
        ).squeeze("band", drop=True)
        return dem

    def get_stopbanks_instruction(self, key: str):
        """Return a stopbanks instruction value, using its default if defined.

        Parameters
        ----------
        key
            Name of the stopbanks instruction to retrieve.

        Returns
        -------
        object
            Configured value or the default for ``key``.
        """
        defaults = {
            "features": ["dyke", "embankment"],
            "source": "file",
            "method": "simple",
        }

        assert key in defaults or key in self.instructions["stopbanks"], (
            f"The key: '{key}' is missing from the stopbanks instructions, and"
            " does not have a default value"
        )
        if "stopbanks" in self.instructions and key in self.instructions["stopbanks"]:
            return self.instructions["stopbanks"][key]
        else:
            self.instructions["stopbanks"][key] = defaults[key]
            return defaults[key]

    def get_result_file_name(self, key: str, index: int) -> str:
        """Return the name of the file to save."""

        # key to output name mapping
        name_dictionary = {
            "raw_dem": f"stopbank_raw_dem_{index}.nc",
            "stopbank_polygon": f"stopbank_polygon_{index}.geojson",
            "stopbanks_polygon": "stopbank_polygon.geojson",
            "stopbanks_elevation": "stopbank_elevation.geojson",
        }
        return name_dictionary[key]

    def get_result_file_path(self, key: str, index: int = None) -> pathlib.Path:
        """Return the path for a stopbank output file.

        Parameters
        ----------
        key
            Output type used to select the filename.
        index
            Optional stopbank index used for per-stopbank outputs.
        """

        subfolder = self.get_instruction_path("subfolder")

        name = self.get_result_file_name(key=key, index=index)

        return subfolder / name

    def stopbanks_elevations_exists(self):
        """Return whether stopbank polygons and crest elevations are saved."""

        stopbank_polygon_file = self.get_result_file_path(key="stopbanks_polygon")
        stopbank_elevation_file = self.get_result_file_path(key="stopbanks_elevation")
        if stopbank_polygon_file.is_file() and stopbank_elevation_file.is_file():
            return True
        else:
            return False

    def maximum_elevation_in_polygon(
        self, geometry: shapely.geometry.Polygon, dem: xarray.Dataset
    ):
        """Return the maximum DEM elevation in the polygon's bounding box.

        Parameters
        ----------
        geometry
            Polygon whose bounds define the raster window. Its coordinates
            must use the same CRS as ``dem``; this method does not reproject it.
        dem
            DEM dataset containing a ``z`` variable and ``x``/``y``
            coordinates.

        Returns
        -------
        float
            Maximum ``z`` value in the rectangular window. The values are not
            clipped to the polygon itself. Returns NaN if the window contains
            no valid elevations.

        Notes
        -----
        Currently the maximum within the polygon bounding box, and not
        restricted to the polygon itself.
        """

        # Index in polygon bbox
        bbox = geometry.bounds

        # Select the bounding-box window, supporting ascending or descending axes.
        y_slice = (
            slice(bbox[1], bbox[3])
            if dem.y[-1] - dem.y[0] > 0
            else slice(bbox[3], bbox[1])
        )
        x_slice = (
            slice(bbox[0], bbox[2])
            if dem.x[-1] - dem.x[0] > 0
            else slice(bbox[2], bbox[0])
        )

        small_z = dem.z.sel(x=x_slice, y=y_slice)

        # Return the maximum elevation in the polygon's bounding box.
        # TODO: Consider whether to restrict the maximum elevation to cells inside the polygon itself.
        # float(small_z.rio.clip([geometry]).max())
        return float(small_z.max())

    def estimate_elevations_simple(self, stopbanks: geopandas.GeoDataFrame):
        """Sample the DEM along stopbanks to estimate their crest elevations."""

        # Check if already generated
        polygon_file = self.get_result_file_path(key="stopbanks_polygon")
        elevation_file = self.get_result_file_path(key="stopbanks_elevation")
        if polygon_file.is_file() and elevation_file.is_file():
            self.logger.info("Stopbank crests already recorded. ")
            return
        # Remove any out of bounds
        for index, row in stopbanks.iterrows():
            dem_file = self.get_result_file_path(key="raw_dem", index=index)
            dem = self.load_dem(filename=dem_file)
            stopbanks.loc[index, "geometry"] = shapely.ops.clip_by_rect(
                row.geometry, *dem.rio.bounds()
            )

        # If no stopbanks return an empty result
        if len(stopbanks) == 0:
            stopbanks.drop(columns=["width"]).to_file(polygon_file)
            stopbanks["z"] = []
            stopbanks.to_file(elevation_file)
            return

        # Sampled points along stopbanks to define crest elevation at
        def sample(geometry):
            """Sample evenly spaced points along a polyline."""
            resolution = self.get_resolution()
            number_of_samples = int(numpy.ceil(geometry.length / resolution))
            normalised_sample_indices = (
                numpy.array(range(number_of_samples + 1)) / number_of_samples
            )

            sampled_multipoints = shapely.geometry.MultiPoint(
                geometry.interpolate(normalised_sample_indices, normalized=True)
            )

            return sampled_multipoints

        stopbanks["points"] = stopbanks["geometry"].apply(
            lambda geometry: sample(geometry)
        )
        points = stopbanks.set_geometry("points", drop=True)[["geometry", "width"]]
        points = points.sort_index(ascending=True).explode(
            ignore_index=False, index_parts=True, column="geometry"
        )
        points["polygons"] = points.buffer(points["width"].to_numpy() / 2)
        # Sample maximum elevation in polygon around each point
        points["z"] = numpy.nan
        for index, rows in points.groupby(level=0):
            dem_file = self.get_result_file_path(key="raw_dem", index=index)
            dem = self.load_dem(filename=dem_file)

            zs = rows["polygons"].apply(
                lambda geometry: self.maximum_elevation_in_polygon(
                    geometry=geometry, dem=dem
                )
            )
            points.loc[index, "z"] = zs

        # Remove any NaN areas (where no LiDAR data to estimate elevations)
        nan_filter = points["z"].notnull().groupby(level=0).all().values
        if not nan_filter.all():
            self.logger.warning(
                "Some open stopbanks are being ignored as there is not enough data to "
                "estimate their crest elevations."
            )
        # Create, filter to remove NaN areas and save overall polygon
        stopbanks["polygon"] = stopbanks.buffer(stopbanks["width"].to_numpy() / 2)
        stopbanks = stopbanks.sort_index(ascending=True)
        stopbanks = stopbanks[nan_filter]
        stopbanks.set_geometry("polygon", drop=True)[["geometry"]].to_file(polygon_file)
        # Filter points to keep not NaN values then save
        points = points[points["z"].notnull()]
        points[["geometry", "width", "z"]].to_file(elevation_file)

    def create_dem(self, stopbanks: geopandas.GeoDataFrame) -> xarray.Dataset:
        """Generate a raw LiDAR DEM for each stopbank region that needs one."""

        # Check for DEM for each stopbank
        for index, row in stopbanks.iterrows():
            dem_file = self.get_result_file_path(key="raw_dem", index=index)
            if not dem_file.is_file():
                # Create DEM over each stopbank region
                stopbank_polygon_file = self.get_result_file_path(
                    key="stopbank_polygon", index=index
                )
                stopbank_polygon = geopandas.GeoDataFrame(
                    geometry=[row.geometry.buffer(row.width / 2)], crs=stopbanks.crs
                )
                stopbank_polygon.to_file(stopbank_polygon_file)

                # Update instructions for next stopbank
                dem_instructions = self.instructions
                dem_instruction_paths = dem_instructions["data_paths"]
                dem_instruction_paths["extents"] = stopbank_polygon_file.name
                dem_instruction_paths["raw_dem"] = dem_file.name
                if "general" not in dem_instructions:
                    dem_instructions["general"] = {}
                dem_instructions["general"]["ignore_clipping"] = True

                self.logger.info(f"Generating stopbank DEM {index}.")
                runner = RawLidarDemGenerator(self.instructions)
                runner.run()
                del runner
                gc.collect()
                xarray.backends.file_manager.FILE_CACHE.clear()
        return

    def load_stopbanks(self) -> bool:
        """Load or download (OpenStreetMap) stopbanks within the catchment BBox."""

        source = self.get_stopbanks_instruction("source")
        defaults = {"stopbanks": "osm_stopbanks.geojson"} if source == "osm" else {}
        stopbanks_path = self.get_instruction_path("stopbanks", defaults=defaults)

        if stopbanks_path.is_file():
            stopbanks = geopandas.read_file(stopbanks_path)
            stopbanks = stopbanks.clip(self.catchment_geometry.land).sort_index(
                ascending=True
            )
            if "width" not in stopbanks.columns and source == "osm":
                message = (
                    "For an 'osm' source, the stopbanks file is generated by "
                    f" GeoFabrics. Please remove {stopbanks_path} before run."
                )
                self.logger.warning(message)
                raise ValueError(message)
            if "width" not in stopbanks.columns:
                if "width" not in self.instructions["stopbanks"]:
                    message = (
                        "No stopbank width defined either as a entry in the "
                        "instruction file, or as a column in the stopbanks "
                        f"file: {stopbanks_path}"
                    )
                    self.logger.warning(message)
                    raise ValueError(message)
                stopbanks["width"] = self.get_stopbanks_instruction("width")
        elif "osm" == source:
            # Download from OSM and save
            bbox_lat_long = self.catchment_geometry.catchment.to_crs(self.OSM_CRS)
            bbox = list(bbox_lat_long.total_bounds[[1, 0, 3, 2]])
            element_dict = {
                "geometry": [],
                "OSM_id": [],
                "stopbank": [],
            }

            # Construct query
            query = OSMPythonTools.overpass.overpassQueryBuilder(
                bbox=bbox,
                elementType="way",
                selector="man_made",
                out="body",
                includeGeometry=True,
            )

            date = (
                self.get_stopbanks_instruction("osm_date")
                if "osm_date" in self.instructions["stopbanks"]
                else None
            )
            stopbanks = _query_overpass(query, self.logger, date=date)
            # Extract information
            for element in stopbanks.elements():
                element_dict["geometry"].append(element.geometry())
                element_dict["OSM_id"].append(element.id())
                element_dict["stopbank"].append(element.tags()["man_made"])
            stopbanks = (
                geopandas.GeoDataFrame(element_dict, crs=self.OSM_CRS)
                .to_crs(self.catchment_geometry.crs["horizontal"])
                .set_index("OSM_id", drop=True)
            )

            # Remove polygons
            stopbanks = stopbanks[stopbanks.geometry.type == "LineString"].sort_index(
                ascending=True
            )

            # Get specified widths
            width = self.get_stopbanks_instruction("width")
            # Check if rivers are specified and remove if not

            # Identify and remove undefined waterway types
            for stopbank_label in stopbanks["stopbank"].unique():
                if stopbank_label not in self.get_stopbanks_instruction("features"):
                    stopbanks = stopbanks[stopbanks["stopbank"] != stopbank_label]
            # Add width label
            stopbanks["width"] = width
            # Clip to land
            stopbanks = stopbanks.clip(self.catchment_geometry.land).sort_index(
                ascending=True
            )

            # Save file
            stopbanks.to_file(stopbanks_path)
        else:
            message = (
                f"No stopbanks file: {stopbanks_path} exists, and the source "
                "not OSM. Either specify a file or define the source as OSM."
            )
            self.logger.warning(message)
            raise ValueError(message)
        return stopbanks

    def run(self):
        """Estimate and save crest elevations for stopbanks."""

        # Don't reprocess if already estimated
        if self.stopbanks_elevations_exists():
            self.logger.info("Stopbanks elevations already estimated.")
            return
        self.logger.info(
            "Estimating stopbanks crest elevation from source stopbank network."
        )

        # Ensure the results folder has been created
        self.create_results_folder()

        # Load in catchment
        self.catchment_geometry = self.create_catchment()

        # Download waterways and tunnels from OSM - the only option currently
        source = self.get_stopbanks_instruction("source")
        if not (source == "osm" or source == "file"):
            message = "The only valid 'source' keys are 'osm' and 'file'"
            self.logger.warning(message)
            raise ValueError(message)
        stopbanks = self.load_stopbanks()

        # If there are no stopbanks, write empty output files and exit.
        if len(stopbanks) == 0:
            self.logger.warning(
                "There are no stopbanks in the catchment. Writing empty "
                "polygon and elevation files, then returning."
            )
            crs = self.catchment_geometry.crs["horizontal"]
            polygons = geopandas.GeoDataFrame({"geometry": []}, crs=crs)
            elevations = geopandas.GeoDataFrame(
                {"geometry": [], "width": [], "z": []}, crs=crs
            )
            polygons.to_file(self.get_result_file_path(key="stopbanks_polygon"))
            elevations.to_file(self.get_result_file_path(key="stopbanks_elevation"))
            return

        # Create a DEM where the waterways and tunnels are
        self.create_dem(stopbanks=stopbanks)

        # Estimate the stopbank crest elevations from the DEM
        if self.get_stopbanks_instruction("method") == "simple":
            self.estimate_elevations_simple(stopbanks=stopbanks)
        elif self.get_stopbanks_instruction("method") == "aligning":
            self.logger.warning("Auto-aligning stopbanks are not yet supported.")

        if self.debug:
            # Record the parameter used during execution - append to existing
            with open(
                self.get_instruction_path("subfolder") / "stopbank_instructions.json",
                "a",
            ) as file_pointer:
                json.dump(self.instructions, file_pointer, sort_keys=True, indent=2)
