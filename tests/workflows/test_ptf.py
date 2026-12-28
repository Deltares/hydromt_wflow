import numpy as np
import pytest
import xarray as xr

from hydromt_wflow.workflows.ptf import (
    air_entry_pressure_brakensiek,
    air_entry_pressure_clapp_hornberger,
    thetafc_toth,
)


@pytest.mark.parametrize(
    ("clay", "sand", "expected"),
    [
        (50.0, 30.0, -40.5),
        (45.0, 10.0, -49.0),
        (30.0, 30.0, -63.0),
        (40.0, 50.0, -15.3),
        (30.0, 10.0, -35.6),
        (5.0, 10.0, -78.6),
        (15.0, 40.0, -47.8),
        (25.0, 55.0, -29.9),
        (10.0, 60.0, -21.8),
        (5.0, 80.0, -9.0),
        (2.0, 95.0, -12.1),
    ],
)
def test_air_entry_pressure_clapp_hornberger(clay, sand, expected):
    assert air_entry_pressure_clapp_hornberger(clay, sand) == expected


@pytest.mark.parametrize(
    ("clay", "sand"),
    [(np.nan, 40.0), (20.0, np.nan)],
)
def test_air_entry_pressure_clapp_hornberger_propagates_nan(clay, sand):
    assert np.isnan(air_entry_pressure_clapp_hornberger(clay, sand))


def test_air_entry_pressure_brakensiek():
    result = air_entry_pressure_brakensiek(20.0, 40.0, 0.45)

    assert np.isclose(result, -26.57336805)


@pytest.mark.parametrize(
    ("clay", "sand"),
    [(5.0, 40.0), (60.0, 20.0), (20.0, 5.0), (20.0, 70.0)],
)
def test_air_entry_pressure_brakensiek_falls_back_at_boundaries(clay, sand):
    expected = air_entry_pressure_clapp_hornberger(clay, sand)

    assert air_entry_pressure_brakensiek(clay, sand, 0.45) == expected


def test_air_entry_pressure_brakensiek_propagates_nan():
    assert np.isnan(air_entry_pressure_brakensiek(20.0, 40.0, np.nan))


@pytest.mark.parametrize(
    # Hard coded values based on typical soil properties
    ("oc", "clay", "silt", "expected"),
    [
        # oc=0, clay=0, silt=0 -> 0.2449 - 0.1887 = 0.0562
        (0.0, 0.0, 0.0, 0.0562),
        # typical loam soil (oc=1%, clay=20%, silt=40%)
        (1.0, 20.0, 40.0, 0.299126),
        # high clay, high organic carbon (oc=4%, clay=50%, silt=30%)
        (4.0, 50.0, 30.0, 0.420238),
        # DataArray inputs with NaN propagation
        (
            xr.DataArray([1.0, 4.0, np.nan], dims="x"),
            xr.DataArray([20.0, 50.0, 30.0], dims="x"),
            xr.DataArray([40.0, 30.0, 30.0], dims="x"),
            np.array([0.299126, 0.420238, np.nan]),
        ),
    ],
)
def test_thetafc_toth(oc, clay, silt, expected):
    """Test thetafc_toth with scalar and DataArray inputs."""
    result = (
        xr.apply_ufunc(thetafc_toth, oc, clay, silt)
        if isinstance(oc, xr.DataArray)
        else thetafc_toth(oc=oc, clay=clay, silt=silt)
    )
    np.testing.assert_allclose(result, expected, atol=1e-6)
