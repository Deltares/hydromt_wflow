"""Tests for the naming module."""

from hydromt_wflow.naming import _create_hydromt_wflow_mapping_sbm


def test_mapping_shared_staticmap_layer():
    config = {
        "input": {
            "static": {
                "land_surface__slope": "land_slope",
                "subsurface_bottom_surface__slope": "land_slope",
            },
        },
    }
    _, staticmap_to_wflow = _create_hydromt_wflow_mapping_sbm(config)
    assert staticmap_to_wflow["land_slope"] == "land_surface__slope"
