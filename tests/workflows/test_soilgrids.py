from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

from hydromt.gis.raster_utils import full_from_transform
from rasterio.transform import from_origin

from hydromt_wflow.workflows import ptf
from hydromt_wflow.workflows.soilgrids import (
    _compute_soil_water_param,
    air_entry_pressure,
    do_curve_fit,
    soilgrids,
)


def generate_data(b: float = 0.2, n: int = 50):
    x = np.linspace(0, 10, n)
    y = np.exp(-b * x)
    return x, y, b


@pytest.mark.parametrize("b_true", [0.05, 0.1, 0.2, 0.5])
def test_curve_fit_recovers_parameter(b_true):
    x, y, _ = generate_data(b_true)

    b_est = do_curve_fit(x, y)

    assert np.isclose(b_est, b_true, atol=1e-3)


@pytest.mark.parametrize(
    "y_mod",
    [
        lambda y: y,  # clean data
        lambda y: np.where(np.arange(len(y)) == 3, np.nan, y),
        lambda y: np.where(np.arange(len(y)) == 5, -1.0, y),
        lambda y: np.where(np.arange(len(y)) == 7, np.inf, y),
    ],
)
def test_invalid_values_are_filtered(y_mod):
    x, y, b_true = generate_data(0.3)
    y = y_mod(y)

    b_est = do_curve_fit(x, y)

    assert np.isfinite(b_est)
    assert np.isclose(b_est, b_true, atol=1e-3)


def test_returns_nan_if_no_valid_data():
    x = np.arange(5)
    y = np.array([-1, np.nan, -5, np.inf, -3])

    result = do_curve_fit(x, y)

    assert np.isnan(result)


def test_lstsq_fallback_when_curve_fit_fails():
    x, y, b_true = generate_data(0.15)

    with patch("hydromt_wflow.workflows.soilgrids.curve_fit", side_effect=RuntimeError):
        b_est = do_curve_fit(x, y)

    assert np.isclose(b_est, b_true, atol=1e-3)


def test_air_entry_pressure():
    coords = {"sl": [1], "y": [0.0], "x": [0.0]}
    ds = xr.Dataset(
        {
            "clyppt": (("sl", "y", "x"), [[[20.0]]]),
            "sndppt": (("sl", "y", "x"), [[[40.0]]]),
        },
        coords=coords,
    )
    ds.raster.set_spatial_dims(x_dim="x", y_dim="y")
    thetas = xr.DataArray(
        [[[0.45]]],
        dims=("sl", "y", "x"),
        coords=coords,
    )
    thetas.raster.set_spatial_dims(x_dim="x", y_dim="y")

    result = air_entry_pressure(ds, thetas, "brakensiek")

    assert result.name == "soil_hb"
    assert np.isnan(result.raster.nodata)
    assert np.isclose(result.values[0, 0, 0], -26.57336805)


def test_soilgrids_rejects_unknown_air_entry_pressure_ptf():
    with pytest.raises(ValueError, match="expected 'brakensiek', 'clapp', or None"):
        soilgrids(xr.Dataset(), xr.Dataset(), ptf_hb="unknown")


@pytest.mark.parametrize(
    ("soil_fn", "n_layers"),
    [
        ("soilgrids", 7),
        ("soilgrids_2020", 6),
    ],
)
def test_compute_soil_water_param_theta_fc(soil_fn: str, n_layers: int):
    """Test _compute_soil_water_param with thetafc_toth for both soilgrids versions."""
    transform_hr = from_origin(0.0, 4.0, 1.0, 1.0)
    transform_lr = from_origin(0.0, 4.0, 2.0, 2.0)

    ds_like = full_from_transform(
        transform=transform_lr, shape=(2, 2), crs=4326, nodata=np.nan
    ).to_dataset(name="mask")
    soilthickness = full_from_transform(
        transform=transform_hr, shape=(4, 4), crs=4326, nodata=np.nan
    )
    soilthickness.values[:] = 200.0

    sl = np.arange(1, n_layers + 1)
    oc = soilthickness.expand_dims(sl=sl).copy() * 0.0 + 1.0
    clay = soilthickness.expand_dims(sl=sl).copy() * 0.0 + 20.0
    silt = soilthickness.expand_dims(sl=sl).copy() * 0.0 + 40.0

    param, param_sl = _compute_soil_water_param(
        ptf.thetafc_toth,
        (oc, clay, silt),
        soilthickness,
        ds_like,
        soil_fn=soil_fn,
    )

    assert param.shape == (2, 2)
    assert param_sl.sizes["sl"] == n_layers
    np.testing.assert_allclose(param.values, np.full((2, 2), 0.299126), atol=1e-6)
