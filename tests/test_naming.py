"""Tests for the naming module."""

from hydromt_wflow.naming import _create_hydromt_wflow_mapping


def test_mapping_shared_staticmap_layer():
    model_dict = {
        "layer_a": {"wflow_name": "wflow_var_a"},
        "layer_b": {"wflow_name": "wflow_var_b"},
    }
    config = {
        "input": {
            "static": {
                "wflow_var_a": "layer_a",
                "wflow_var_b": "layer_a",
            },
        },
    }
    hydromt_to_staticmap, staticmap_to_wflow = _create_hydromt_wflow_mapping(
        {}, model_dict, config
    )
    assert staticmap_to_wflow["layer_a"] == "wflow_var_a"
    assert hydromt_to_staticmap["layer_a"] == "layer_a"
    assert hydromt_to_staticmap["layer_b"] == "layer_a"
