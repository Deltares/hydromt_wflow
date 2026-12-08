import numpy as np
import pytest
import xarray as xr

from hydromt_wflow.workflows.ptf import thetafc_toth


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
