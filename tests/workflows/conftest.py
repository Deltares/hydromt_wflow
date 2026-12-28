"""Shared fixtures for workflow unit tests."""

from collections.abc import Callable

import numpy as np
import pytest
import xarray as xr


def _build_raster_dataset(
    layers: dict[str, object],
    *,
    crs: int | str = 4326,
    x: list[float] | None = None,
    y: list[float] | None = None,
) -> xr.Dataset:
    """Build small synthetic Wflow raster datasets (e.g. ``ds_like``).

    Constructs an ``xarray.Dataset`` with HydroMT raster metadata (CRS, north-up
    ``y``/``x`` coordinates, and per-variable ``nodata``).

    Each entry in ``layers`` maps a staticmap layer name to either:
    - a 2D array-like (defaults to ``nodata=-9999.0``, ``dtype="float32"``), or
    - a ``(values, nodata, dtype)`` tuple for custom masks or types (e.g.
      ``"subcatchment": ([[1, 1], [1, 0]], 0, "int32")``).
    """
    data_vars: dict[str, xr.DataArray] = {}
    for name, spec in layers.items():
        if isinstance(spec, tuple):
            values, nodata, dtype = spec
        else:
            values, nodata, dtype = spec, -9999.0, "float32"
        arr = np.asarray(values, dtype=dtype)
        ny, nx = arr.shape
        coords = {
            "y": y if y is not None else np.arange(ny, 0, -1, dtype=float) - 0.5,
            "x": x if x is not None else np.arange(nx, dtype=float) + 0.5,
        }
        da = xr.DataArray(arr, coords=coords, dims=("y", "x"))
        da.raster.set_nodata(nodata)
        data_vars[name] = da

    ds = xr.Dataset(data_vars)
    ds.raster.set_crs(crs)
    return ds


@pytest.fixture
def make_raster_dataset() -> Callable[..., xr.Dataset]:
    """Return a helper function that builds synthetic Wflow raster datasets."""
    return _build_raster_dataset
