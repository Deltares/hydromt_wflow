"""add global fixtures."""

import logging
import platform
import sys
from pathlib import Path
from typing import Callable

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dotenv import find_dotenv, load_dotenv
from hydromt import DataCatalog, log
from hydromt.readers import read_workflow_yaml
from packaging.version import Version
from pytest_mock import MockerFixture
from shapely.geometry import Point, box

from hydromt_wflow import DATA_DIR, WflowSbmModel, WflowSedimentModel, utils
from tests.regression.regression_utils import (
    default_run_root,
    list_profile_choices,
    repo_root,
)


## Pytest configuration
def pytest_addoption(parser):
    parser.addoption(
        "--regression-root",
        action="store",
        default=default_run_root(),
        help="Root directory containing wflow_sbm/<basin> and wflow_sediment/<basin>",
    )
    parser.addoption(
        "--regression-profile",
        action="store",
        default="all",
        choices=list_profile_choices(repo_root()),
        help="Regression basin profile from tests/regression/manifest.json",
    )


## Paths
@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    path = Path(__file__).parent / "data"
    assert path.is_dir()
    return path


@pytest.fixture(scope="session")
def data_dir() -> Path:
    assert DATA_DIR.is_dir()
    return DATA_DIR


@pytest.fixture(scope="session")
def example_dir() -> Path:
    path = Path(__file__).parents[1] / "examples"
    assert path.is_dir()
    return path


@pytest.fixture(scope="session")
def example_models_dir(example_dir: Path) -> Path:
    path = example_dir
    if platform.system().lower() != "windows":
        path = path / "linux64"
    assert path.is_dir()
    return path


@pytest.fixture(scope="session")
def example_data_dir(example_dir: Path) -> Path:
    path = example_dir / "data"
    assert path.is_dir()
    return path


@pytest.fixture(scope="session")
def demand_data_catalog_path(example_data_dir: Path) -> Path:
    path = example_data_dir / "demand" / "data_catalog.yml"
    assert path.is_file()
    return path


@pytest.fixture(scope="session")
def plots_dir(test_data_dir: Path) -> Path:
    return test_data_dir / ".plots"


## Configuration
@pytest.fixture(scope="session", autouse=True)
def load_env_from_file():
    """Load environment variables from a .env file if it exists."""
    path = find_dotenv()
    if path:
        load_dotenv(path)
        print(f"Loading environment variables from {path}")
    else:
        print("No .env file found, skipping loading environment variables.")


@pytest.fixture(scope="session", autouse=True)
def _configure_logging():
    """Set up logging for tests based on test settings."""
    log.initialize_logging()
    logging.getLogger("hydromt").setLevel(logging.INFO)
    root_logger = logging.getLogger("hydromt_wflow")
    root_logger.setLevel(logging.INFO)
    return root_logger


@pytest.fixture(scope="session", autouse=True)
def _configure_pandas():
    """
    Configure pandas to use copy-on-write mode for pandas versions < 3.0.

    This is the recommended by pandas and is default behaviour in pandas 3.0.

    See Also
    --------
    # https://pandas.pydata.org/pandas-docs/stable/user_guide/copy_on_write.html#copy-on-write-chained-assignment
    # https://pandas.pydata.org/pandas-docs/stable/user_guide/indexing.html#returning-a-view-versus-a-copy
    """
    if Version(pd.__version__) < Version("3.0.0"):
        pd.options.mode.copy_on_write = True
    if Version(pd.__version__) >= Version("3.1.0"):
        pd.set_option("future.infer_freq_returns_offset", True)


@pytest.fixture(scope="session", autouse=True)
def _configure_dask_for_py313():
    """Configure dask to use synchronous scheduler for Python 3.13 on Linux.

    There's a known issue with dask's threaded scheduler and netCDF4 locking
    in Python 3.13 on Linux systems that causes timeouts. Using the
    synchronous scheduler avoids the threading/locking issue.
    """
    if sys.version_info >= (3, 13) and platform.system().lower() != "windows":
        try:
            import dask

            dask.config.set(scheduler="synchronous")
        except ImportError:
            pass


## Models
@pytest.fixture
def example_wflow_model(
    example_models_dir: Path, demand_data_catalog_path: Path
) -> WflowSbmModel:
    mod = WflowSbmModel(
        root=str(example_models_dir / "wflow_piave_subbasin"),
        mode="r",
        data_libs=["artifact_data", str(demand_data_catalog_path)],
    )
    return mod


@pytest.fixture
def example_wflow_model_factory(
    example_models_dir: Path, demand_data_catalog_path: Path
) -> Callable[[str, str, list[str]], WflowSbmModel]:
    def factory(
        root: str = str(example_models_dir / "wflow_piave_subbasin"),
        mode: str = "r",
        data_libs: list[str] = ["artifact_data", str(demand_data_catalog_path)],
    ) -> WflowSbmModel:
        return WflowSbmModel(root=root, mode=mode, data_libs=data_libs)

    return factory


@pytest.fixture
def example_sediment_model(example_models_dir: Path) -> WflowSedimentModel:
    mod = WflowSedimentModel(
        root=str(example_models_dir / "wflow_sediment_piave_subbasin"),
        mode="r",
        data_libs=["artifact_data"],
    )
    return mod


@pytest.fixture
def example_models(
    example_wflow_model: WflowSbmModel, example_sediment_model: WflowSedimentModel
):
    models = {
        "wflow": example_wflow_model,
        "wflow_sediment": example_sediment_model,
        "wflow_simple": None,
    }
    return models


@pytest.fixture
def wflow_ini(test_data_dir: Path):
    config = str(test_data_dir / "wflow_piave_build_subbasin.yml")
    _, _, steps = read_workflow_yaml(config)
    return steps


@pytest.fixture
def sediment_ini(test_data_dir: Path):
    config = str(test_data_dir / "wflow_sediment_piave_build_subbasin.yml")
    _, _, steps = read_workflow_yaml(config)
    return steps


@pytest.fixture
def wflow_simple_ini(example_dir: Path):
    config = str(example_dir / "wflow_build.yml")
    _, _, steps = read_workflow_yaml(config)
    return steps


@pytest.fixture
def example_inis(wflow_ini, sediment_ini, wflow_simple_ini):
    inis = {
        "wflow": wflow_ini,
        "wflow_sediment": sediment_ini,
        "wflow_simple": wflow_simple_ini,
    }
    return inis


@pytest.fixture
def example_wflow_outputs(example_models_dir: Path) -> WflowSbmModel:
    return WflowSbmModel(
        root=str(example_models_dir / "wflow_piave_subbasin"),
        mode="r",
        config_filename="wflow_sbm_results.toml",
    )


@pytest.fixture
def clipped_wflow_model(example_models_dir: Path) -> WflowSbmModel:
    return WflowSbmModel(root=str(example_models_dir / "wflow_piave_clip"), mode="r")


@pytest.fixture
def floodplain1d_testdata(test_data_dir: Path) -> xr.Dataset:
    if platform.system().lower() != "windows":
        _data_dir = test_data_dir / "linux64"
    else:
        _data_dir = test_data_dir
    return xr.load_dataset(_data_dir / "floodplain_layers.nc", lock=False)


@pytest.fixture
def globcover_gdf() -> gpd.GeoDataFrame:
    cat = DataCatalog("artifact_data")
    globcover = cat.get_rasterdataset("globcover_2009")
    globcover_gdf = globcover.raster.vectorize()
    return globcover_gdf.rename(columns={"value": "landuse"})


@pytest.fixture
def planted_forest_testdata() -> gpd.GeoDataFrame:
    bbox1 = [12.38, 46.12, 12.42, 46.16]
    bbox2 = [12.21, 46.07, 12.26, 46.11]
    gdf = gpd.GeoDataFrame(geometry=[box(*bbox1), box(*bbox2)], crs="EPSG:4326")
    gdf["forest_type"] = ["Pine", "Orchard"]
    return gdf


@pytest.fixture
def agroforestry_testdata() -> gpd.GeoDataFrame:
    bbox1 = [12.059, 45.858, 12.108, 45.891]
    bbox2 = [12.176, 46.108, 12.225, 46.158]
    gdf = gpd.GeoDataFrame(geometry=[box(*bbox1), box(*bbox2)], crs="EPSG:4326")
    gdf["agroforestry"] = [1, 1]
    return gdf


@pytest.fixture
def pond_mask_testdata() -> gpd.GeoDataFrame:
    bbox1 = [11.841, 45.807, 12.209, 45.975]
    gdf = gpd.GeoDataFrame(geometry=[box(*bbox1)], crs="EPSG:4326")
    return gdf


@pytest.fixture
def rivers1d(example_data_dir: Path) -> gpd.GeoDataFrame:
    # Also for linux the data is in the normal example folder
    return gpd.read_file(example_data_dir / "rivers.geojson")


@pytest.fixture
def nodes1d(rivers1d: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    # The unique ends of the 1d river as nodes with their own ids
    nodes = rivers1d.boundary.explode(index_parts=False)
    nodes = nodes[~nodes.duplicated()]
    ids = 100 + np.arange(len(nodes))
    return gpd.GeoDataFrame({"node_id": ids}, geometry=nodes.values, crs=nodes.crs)


@pytest.fixture
def rivers1d_projected(test_data_dir: Path) -> gpd.GeoDataFrame:
    return gpd.read_file(test_data_dir / "1d-river-3857.geojson")


@pytest.fixture
def df_precip_stations() -> pd.DataFrame:
    np.random.seed(42)
    time = pd.date_range(
        start="2010-02-01T00:00:00", end="2010-09-01T00:00:00", freq="D"
    )
    data = np.random.rand(len(time), 8)
    df = pd.DataFrame(data=data, columns=[1, 2, 3, 4, 5, 6, 7, 8], index=time)
    df.index.name = "time"
    df.columns.name = "index"
    return df


@pytest.fixture
def gdf_precip_stations() -> gpd.GeoDataFrame:
    geometry = [
        # inside Piave basin
        Point(12.6, 46.6),
        Point(11.9, 46.3),
        Point(12.1, 45.9),
        # outside Piave basin
        Point(11.4, 46.9),
        Point(13.1, 46.7),
        Point(11.5, 45.7),
        Point(12.6, 46.0),
        Point(12.5, 45.6),
    ]
    gdf = gpd.GeoDataFrame(
        data=None, index=[1, 2, 3, 4, 5, 6, 7, 8], geometry=geometry, crs="EPSG:4326"
    )
    gdf.index.name = "index"
    return gdf


@pytest.fixture
def da_pet(example_wflow_model: WflowSbmModel) -> xr.DataArray:
    da = example_wflow_model.data_catalog.get_rasterdataset(
        "era5",
        geom=example_wflow_model.region,
        buffer=2,
        variables=["temp"],
    )
    da = 0.5 * (0.45 * da + 8)  # simple pet from Bradley Criddle
    da.name = "pet"
    da = da.astype("float64")

    return da


@pytest.fixture
def demda() -> xr.DataArray:
    np.random.seed(11)
    da = xr.DataArray(
        data=np.random.rand(15, 10),
        dims=("y", "x"),
        coords={"y": -np.arange(0, 1500, 100), "x": np.arange(0, 1000, 100)},
        attrs=dict(_FillValue=-9999),
    )
    # NOTE epsg 3785 is deprecated https://epsg.io/3785
    da.raster.set_crs(3857)
    return da


@pytest.fixture
def reservoir_rating() -> dict[str, pd.DataFrame]:
    """Reservoir rating curves for testing purposes."""
    rating = {
        "reservoir_sh_169986": pd.DataFrame(
            {
                "H": [100, 101, 102, 103, 104, 105],
                "S": [0, 1000, 1500, 2000, 3000, 5000],
            }
        ),
        "reservoir_hq_169986": pd.DataFrame(
            {
                "H": [102, 103, 104, 105],
                "1": [0, 1, 2.5, 4],
            }
        ),
    }
    # repeat column 1 of "reservoir_hq_169986" 365 time (1 column per day of year)
    rating["reservoir_hq_169986"] = pd.concat(
        [rating["reservoir_hq_169986"]] + [rating["reservoir_hq_169986"]["1"]] * 364,
        axis=1,
    )
    rating["reservoir_hq_169986"].columns = ["H"] + [str(i) for i in range(1, 366)]

    # Copy for reservoir id 3367
    rating["reservoir_sh_3367"] = rating["reservoir_sh_169986"].copy()
    rating["reservoir_hq_3367"] = rating["reservoir_hq_169986"].copy()

    return rating


@pytest.fixture
def reservoir_outlets(example_wflow_model: WflowSbmModel) -> gpd.GeoDataFrame:
    """Geodataframe of the reservoir outlets for testing purposes."""
    res = example_wflow_model.staticmaps.data["reservoir_outlet_id"]
    res_outlets = res.raster.vectorize()
    centroid = utils.planar_operation_in_utm(res_outlets, lambda geom: geom.centroid)
    res_outlets["geometry"] = centroid
    # After rasterize use col value for index and reapply dtype
    res_outlets.index = res_outlets["value"].astype(res.dtype)

    return res_outlets


@pytest.fixture
def mock_rasterdataset(mocker: MockerFixture) -> xr.Dataset:
    """Mock rasterdataset for testing purposes."""
    ds = mocker.create_autospec(xr.Dataset, instance=True)

    mock_raster = mocker.Mock()
    mock_raster.crs.is_geographic = True
    mock_raster.res = (1 / 120.0, 1 / 120.0)
    mock_raster.clip_geom.return_value = ds
    mock_raster.geometry_mask.return_value = xr.DataArray(
        np.array([[1, 0], [0, 1]]), dims=("y", "x")
    )
    ds.raster = mock_raster
    ds.coords = {}
    ds.__getitem__.side_effect = lambda key: ds.coords.get(key)

    return ds


@pytest.fixture
def static_layer() -> xr.DataArray:
    da = xr.DataArray(
        np.ones((2, 2)),
        coords={
            "lat": range(2),
            "lon": range(2),
        },
        dims=["lat", "lon"],
    )
    da.raster.set_crs(4326)
    da.raster.set_nodata(-9999)
    return da


@pytest.fixture(scope="session")
def session_rng():
    """Session-scoped RNG for deterministic random sampling in tests."""
    return np.random.default_rng(100)
