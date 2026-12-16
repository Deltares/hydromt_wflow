"""Unit tests for cold-state workflow helpers in hydromt_wflow.workflows.states."""

import numpy as np
import pytest
import xarray as xr

from hydromt_wflow.workflows.states import (
    DTYPE,
    NODATA,
    _prepare_glaciers,
    _prepare_paddy,
    _prepare_reservoirs,
    _prepare_rivers,
    _prepare_soil_saturated_depth,
    _prepare_subsurface_q,
)


@pytest.fixture
def ds_like(make_raster_dataset) -> xr.Dataset:
    """Minimal 2x2 raster dataset with land/river masks and soil/reservoir grids."""
    return make_raster_dataset(
        {
            "subcatchment": ([[1, 1], [1, 0]], 0, "int32"),
            "river_mask": ([[1, 0], [0, 0]], 0, "int32"),
            "soil_thickness": [[1000.0, 2000.0], [1500.0, -9999.0]],
            "theta_s": [[0.45, 0.45], [0.45, -9999.0]],
            "theta_r": [[0.05, 0.05], [0.05, -9999.0]],
            "ksh": [[100.0, 100.0], [100.0, -9999.0]],
            "ksv": [[50.0, 50.0], [50.0, -9999.0]],
            "f_param": [[0.002, 0.002], [0.002, -9999.0]],
            "slope": [[0.01, 0.02], [0.0, -9999.0]],
            "reservoir_init_lvl": ([[12.5, -1.0], [-1.0, -1.0]], -1.0, "float32"),
            "glacier_store": [[3000.0, 0.0], [0.0, -9999.0]],
        }
    )


@pytest.fixture
def base_config() -> dict:
    """Minimal Wflow config mapping static soil/reservoir/glacier inputs."""
    return {
        "model": {},
        "input": {
            "static": {
                "soil__thickness": "soil_thickness",
                "soil_water__saturated_volume_fraction": "theta_s",
                "soil_water__residual_volume_fraction": "theta_r",
                "subsurface_water__horizontal_to_vertical_saturated_hydraulic_conductivity_ratio": "ksh",
                "soil_surface_water__vertical_saturated_hydraulic_conductivity": "ksv",
                "soil_water__vertical_saturated_hydraulic_conductivity_scale_parameter": "f_param",
                "land_surface__slope": "slope",
                "reservoir_water_surface__initial_elevation": "reservoir_init_lvl",
                "glacier_ice__initial_leq_depth": "glacier_store",
            }
        },
    }


def test_prepare_soil_saturated_depth(ds_like: xr.Dataset, base_config: dict):
    swd = _prepare_soil_saturated_depth(ds_like, base_config, "subcatchment")

    assert swd.raster.nodata == NODATA
    # 0.85 * st * (0.45 - 0.05) = 0.34 * st inside mask; NODATA outside
    expected = np.array([[340.0, 680.0], [510.0, NODATA]], dtype=DTYPE)
    np.testing.assert_allclose(swd.values, expected, rtol=1e-5)


def test_prepare_subsurface_q(ds_like: xr.Dataset, base_config: dict):
    swd = _prepare_soil_saturated_depth(ds_like, base_config, "subcatchment")
    ssf = _prepare_subsurface_q(
        ds_like, base_config, swd, "subcatchment", timestepsecs=86400
    )

    assert ssf.raster.nodata == NODATA
    assert ssf.values[1, 1] == NODATA
    assert np.all(np.isfinite(ssf.values[ds_like["subcatchment"].values > 0]))
    # Cell (0, 0) has slope 0.01 vs cell (1, 0) slope 0.0 (clamped to 1e-5), so higher flow
    assert ssf.values[0, 0] > ssf.values[1, 0]


@pytest.mark.parametrize(
    ("model_cfg", "expected_vars", "expected_config"),
    [
        pytest.param(
            {"floodplain_1d__flag": False},
            {"river_instantaneous_q", "river_h"},
            {},
            id="no_floodplain",
        ),
        pytest.param(
            {"floodplain_1d__flag": True, "river_routing": "kinematic_wave"},
            {"river_instantaneous_q", "river_h", "floodplain_water_volume"},
            {"state.variables.floodplain_water__volume": "floodplain_water_volume"},
            id="floodplain_1d_kinematic_wave",
        ),
        pytest.param(
            {"floodplain_1d__flag": True, "river_routing": "manning_staggered"},
            {
                "river_instantaneous_q",
                "river_h",
                "floodplain_instantaneous_q",
                "floodplain_h",
            },
            {
                "state.variables.floodplain_water__instantaneous_volume_flow_rate": "floodplain_instantaneous_q",
                "state.variables.floodplain_water__depth": "floodplain_h",
            },
            id="floodplain_1d_manning_staggered",
        ),
        pytest.param(
            {"floodplain_1d__flag": True, "river_routing": "local_inertial"},
            {
                "river_instantaneous_q",
                "river_h",
                "floodplain_instantaneous_q",
                "floodplain_h",
            },
            {
                "state.variables.floodplain_water__instantaneous_volume_flow_rate": "floodplain_instantaneous_q",
                "state.variables.floodplain_water__depth": "floodplain_h",
            },
            id="floodplain_1d_local_inertial",
        ),
    ],
)
def test_prepare_rivers(
    ds_like: xr.Dataset,
    model_cfg: dict,
    expected_vars: set[str],
    expected_config: dict[str, str],
):
    riv_vars, riv_cfg = _prepare_rivers(ds_like, {"model": model_cfg}, "river_mask")

    assert set(riv_vars.keys()) == expected_vars
    assert riv_cfg == expected_config
    for name, da in riv_vars.items():
        assert da.name == name
        assert da.values[0, 0] == 0.0
        assert np.all(da.values[ds_like["river_mask"].values == 0] == NODATA)


def test_prepare_reservoirs_disabled(ds_like: xr.Dataset, base_config: dict):
    assert _prepare_reservoirs(ds_like, base_config) == ({}, {})


def test_prepare_reservoirs_enabled(ds_like: xr.Dataset, base_config: dict):
    base_config["model"]["reservoir__flag"] = True
    res_vars, res_cfg = _prepare_reservoirs(ds_like, base_config)

    assert res_cfg == {
        "state.variables.reservoir_water_surface__elevation": "reservoir_water_level"
    }
    rl = res_vars["reservoir_water_level"]
    assert rl.raster.nodata == NODATA
    expected = np.array([[12.5, NODATA], [NODATA, NODATA]], dtype=DTYPE)
    np.testing.assert_allclose(rl.values, expected)


def test_prepare_glaciers_disabled(ds_like: xr.Dataset, base_config: dict):
    assert _prepare_glaciers(ds_like, base_config, "subcatchment") == ({}, {})


def test_prepare_glaciers_from_grid(ds_like: xr.Dataset, base_config: dict):
    base_config["model"]["glacier__flag"] = True
    glac_vars, glac_cfg = _prepare_glaciers(ds_like, base_config, "subcatchment")

    assert glac_cfg == {"state.variables.glacier_ice__leq_depth": "glacier_leq_depth"}
    np.testing.assert_allclose(
        glac_vars["glacier_leq_depth"].values, ds_like["glacier_store"].values
    )


def test_prepare_glaciers_from_constant(ds_like: xr.Dataset, base_config: dict):
    base_config["model"]["glacier__flag"] = True
    base_config["input"]["static"]["glacier_ice__initial_leq_depth"] = {"value": 3000.0}
    glac_vars, glac_cfg = _prepare_glaciers(ds_like, base_config, "subcatchment")

    assert glac_cfg == {"state.variables.glacier_ice__leq_depth": "glacier_leq_depth"}
    da = glac_vars["glacier_leq_depth"]
    expected = np.array([[3000.0, 3000.0], [3000.0, NODATA]], dtype=DTYPE)
    np.testing.assert_allclose(da.values, expected)


def test_prepare_glaciers_missing_fallback(ds_like: xr.Dataset, base_config: dict):
    base_config["model"]["glacier__flag"] = True
    base_config["input"]["static"].pop("glacier_ice__initial_leq_depth")
    glac_vars, glac_cfg = _prepare_glaciers(ds_like, base_config, "subcatchment")

    assert glac_cfg == {"state.variables.glacier_ice__leq_depth": "glacier_leq_depth"}
    da = glac_vars["glacier_leq_depth"]
    expected = np.array([[5500.0, 5500.0], [5500.0, NODATA]], dtype=DTYPE)
    np.testing.assert_allclose(da.values, expected)


def test_prepare_paddy_disabled(ds_like: xr.Dataset, base_config: dict):
    assert _prepare_paddy(ds_like, base_config, "subcatchment") == ({}, {})


def test_prepare_paddy_enabled(ds_like: xr.Dataset, base_config: dict):
    base_config["model"]["water_demand.paddy__flag"] = True
    paddy_vars, paddy_cfg = _prepare_paddy(ds_like, base_config, "subcatchment")

    assert paddy_cfg == {"state.variables.paddy_surface_water__depth": "demand_paddy_h"}
    da = paddy_vars["demand_paddy_h"]
    expected = np.array([[0.0, 0.0], [0.0, NODATA]], dtype=DTYPE)
    np.testing.assert_allclose(da.values, expected)
