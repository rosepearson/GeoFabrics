import logging
from types import SimpleNamespace
from unittest.mock import Mock, sentinel

import geopandas
import pytest
from shapely.geometry import LineString

from geofabrics import processor


@pytest.mark.parametrize(
    "osm_coordinates",
    [
        [(-2, 0), (12, 0)],
        [(12, 0), (-2, 0)],
    ],
)
def test_align_osm_channel_clips_to_network_in_either_direction(
    monkeypatch, tmp_path, osm_coordinates
):
    crs = 2193
    network = geopandas.GeoDataFrame(geometry=[LineString([(0, 0), (10, 0)])], crs=crs)
    osm = geopandas.GeoDataFrame(geometry=[LineString(osm_coordinates)], crs=crs)
    network_channel = SimpleNamespace(get_parametric_spline_fit=lambda: network)
    instructions = {"cross_section_spacing": 1, "keep_downstream_osm": False}
    generator = SimpleNamespace(
        logger=logging.getLogger(__name__),
        debug=False,
        get_bathymetry_instruction=instructions.__getitem__,
        get_resolution=lambda: 1,
        get_network_channel=lambda: network_channel,
        get_crs=lambda: {"horizontal": crs},
        download_osm=lambda: osm,
        get_result_file_path=lambda **kwargs: tmp_path / "aligned.geojson",
        get_dems=Mock(return_value=(sentinel.ground, sentinel.vegetation)),
    )
    aligned = Mock()
    channel = SimpleNamespace(get_parametric_spline_fit=lambda: aligned)
    channel_factory = Mock(return_value=channel)
    characteristics_factory = Mock(return_value=sentinel.characteristics)
    monkeypatch.setattr(processor.bathymetry_estimation, "Channel", channel_factory)
    monkeypatch.setattr(
        processor.bathymetry_estimation,
        "ChannelCharacteristics",
        characteristics_factory,
    )

    characteristics, result = processor.RiverBathymetryGenerator.align_channel_from_osm(
        generator
    )

    clipped_channel = channel_factory.call_args.kwargs["channel"]
    assert list(clipped_channel.geometry.iloc[0].coords) == [(0, 0), (10, 0)]
    assert characteristics is sentinel.characteristics
    assert result is aligned
    generator.get_dems.assert_called_once_with(channel=channel)


def test_align_osm_channel_rejects_multiple_lengths():
    network = geopandas.GeoDataFrame(geometry=[LineString([(0, 0), (10, 0)])], crs=2193)
    osm = geopandas.GeoDataFrame(
        geometry=[LineString([(-2, 0), (12, 0)]), LineString([(-3, 0), (13, 0)])],
        crs=2193,
    )
    generator = SimpleNamespace(
        logger=logging.getLogger(__name__),
        get_bathymetry_instruction=lambda key: 1,
        get_resolution=lambda: 1,
        get_network_channel=lambda: SimpleNamespace(
            get_parametric_spline_fit=lambda: network
        ),
        get_crs=lambda: {"horizontal": 2193},
        download_osm=lambda: osm,
    )

    with pytest.raises(ValueError, match="size 1"):
        processor.RiverBathymetryGenerator.align_channel_from_osm(generator)
