"""Tests for the naming module."""

from hydromt_wflow.naming import _create_hydromt_wflow_mapping


def test_mapping_shared_staticmap_layer():
    model_dict = {
        "layer_a": {
            "wflow_name": "land_surface__slope",
            "hydromt_name": "layer_a_hydromt",
        },
        "layer_b": {
            "wflow_name": "subsurface_bottom_surface__slope",
            "hydromt_name": "layer_b_hydromt",
        },
        "layer_c": {
            "wflow_name": "another_surface__slope",
        },
    }
    config = {
        "input": {
            "static": {
                "land_surface__slope": "layer_a",
                "subsurface_bottom_surface__slope": "layer_b",
            },
        },
    }
    hydromt_to_staticmap, staticmap_to_wflow = _create_hydromt_wflow_mapping(
        {}, model_dict, config
    )

    assert staticmap_to_wflow["layer_a"] == "land_surface__slope", (
        f"expected 'land_surface__slope' for 'layer_a', got {staticmap_to_wflow['layer_a']}"
    )
    assert hydromt_to_staticmap["layer_a_hydromt"] == "layer_a", (
        f"layer a doesn't have a hydromt name, so expected 'layer_a' as default name. got {hydromt_to_staticmap['layer_a_hydromt']}"
    )
    assert hydromt_to_staticmap["layer_b_hydromt"] == "layer_b", (
        f"layer b doesn't have a hydromt name, so expected 'layer_b' as default name. got {hydromt_to_staticmap['layer_b_hydromt']}"
    )
    assert hydromt_to_staticmap["layer_c"] == "layer_c", (
        f"layer c doesn't have a hydromt name, so expected 'layer_c' as default name. got {hydromt_to_staticmap['layer_c']}"
    )
