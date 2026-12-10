"""Landuse workflows for Wflow plugin."""

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box

from hydromt_wflow.workflows.demand import create_grid_from_bbox

logger = logging.getLogger(f"hydromt.{__name__}")


__all__ = [
    "landuse",
    "landuse_from_vector",
    "lai",
    "create_lulc_lai_mapping_table",
    "lai_from_lulc_mapping",
    "add_paddy_to_landuse",
    "add_planted_forest_to_landuse",
    "add_agroforestry_to_landuse",
    "validate_lulc_vars",
    "LULC_VARS_MAPPING",
]


_RESAMPLING = {
    "landuse": "mode",
    "lai": "average",
    "vegetation_feddes_alpha_h1": "mode",
}

LULC_VARS_MAPPING = {
    "landuse": None,
    "vegetation_kext": "vegetation_canopy__light_extinction_coefficient",
    "land_manning_n": "land_surface_water_flow__manning_n_parameter",
    "soil_compacted_fraction": "compacted_soil__area_fraction",
    "vegetation_root_depth": "vegetation_root__depth",
    "vegetation_leaf_storage": "vegetation__specific_leaf_storage",
    "vegetation_wood_storage": "vegetation_wood_water__storage_capacity",
    "land_water_fraction": "land_water_covered__area_fraction",
    "vegetation_crop_factor": "vegetation__crop_factor",
    "vegetation_feddes_alpha_h1": "vegetation_root__feddes_critical_pressure_head_h1_reduction_coefficient",  # noqa: E501
    "vegetation_feddes_h1": "vegetation_root__feddes_critical_pressure_head_h1",
    "vegetation_feddes_h2": "vegetation_root__feddes_critical_pressure_head_h2",
    "vegetation_feddes_h3_high": "vegetation_root__feddes_critical_pressure_head_h3_high",  # noqa: E501
    "vegetation_feddes_h3_low": "vegetation_root__feddes_critical_pressure_head_h3_low",
    "vegetation_feddes_h4": "vegetation_root__feddes_critical_pressure_head_h4",
    "erosion_usle_c": "soil_erosion__usle_c_factor",
}


def validate_lulc_vars(lulc_vars: list[str]):
    """Throw an error if any lulc_vars are incorrect.

    Parameters
    ----------
    lulc_vars : list[str]
        The lulc_vars that are given to functions like setup_landuse.

    Raises
    ------
        ValueError: An error that indicates which values are not allowed for lulc_vars.
    """
    invalid_vars = set(lulc_vars).difference(LULC_VARS_MAPPING.keys())
    if invalid_vars:
        raise ValueError(
            f"Invalid lulc_vars: {invalid_vars}. "
            f"Allowed values are: {list(LULC_VARS_MAPPING.keys())}."
        )


def landuse(
    da: xr.DataArray,
    ds_like: xr.Dataset,
    df: pd.DataFrame,
    params: list | None = None,
):
    """Return landuse map and related parameter maps.

    The parameter maps are prepared based on landuse map and
    mapping table as provided in the generic data folder of hydromt.

    For vegetation_crop_factor, land use types without any vegetation (e.g. water,
    bare soil) should have a crop factor equivalent to the nodata value. After
    mapping and resampling, the nodata values will be filled with 1.

    Parameters
    ----------
    da : xarray.DataArray
        DataArray containing LULC classes.
    ds_like : xarray.DataArray
        Dataset at model resolution.

    Returns
    -------
    ds_out : xarray.Dataset
        Dataset containing gridded landuse based maps
    """
    keys = df.index.values
    if params is None:
        params = [p for p in df.columns if p != "description"]
    elif not np.all(np.isin(params, df.columns)):
        missing = [p for p in params if p not in df.columns]
        raise ValueError(f"Parameter(s) missing in mapping file: {missing}")
    # setup ds out
    ds_out = xr.Dataset(coords=ds_like.raster.coords)

    # setup reclass method
    def reclass(x):
        return np.vectorize(d.get)(x, nodata)

    da = da.raster.interpolate_na(method="nearest")
    # apply for each parameter
    for param in params:
        method = _RESAMPLING.get(param, "average")
        values = df[param].values
        nodata = values[-1]  # NOTE values is set in last row
        d = dict(zip(keys, values))  # NOTE global param in reclass method
        logger.info(f"Deriving {param} using {method} resampling (nodata={nodata}).")
        da_param = xr.apply_ufunc(
            reclass, da, dask="parallelized", output_dtypes=[values.dtype]
        )
        da_param.attrs.update(_FillValue=nodata)  # first set new nodata values
        ds_out[param] = da_param.raster.reproject_like(
            ds_like, method=method
        )  # then resample

        # For crop factor, fill nodata with 1 (no effect on evapotranspiration)
        if param == "vegetation_crop_factor":
            ds_out[param] = ds_out[param].where(ds_out[param] != nodata, 1.0)

    return ds_out


def landuse_from_vector(
    gdf: gpd.GeoDataFrame,
    ds_like: xr.Dataset,
    df: pd.DataFrame,
    params: list | None = None,
    lulc_res: float | int | None = None,
    all_touched: bool = False,
    buffer: int = 1000,
    lulc_out: str | Path | None = None,
):
    """
    Derive several wflow maps based on vector landuse-landcover (LULC) data.

    The vector lulc data is first rasterized to a raster map at the model resolution
    or at a higher resolution specified in ``lulc_res``.

    Lookup table `df` columns are converted to lulc classes model
    parameters based on literature. The data is remapped at its rasterized resolution
    and then resampled to the model resolution using the average value, unless noted
    differently.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        GeoDataFrame containing LULC classes.
    ds_like : xarray.Dataset
        Dataset at model resolution.
    df : pd.DataFrame
        Mapping table with landuse values.
    params : list of str, optional
        List of parameters to derive, by default None
    lulc_res : float or int, optional
        Resolution of the rasterized LULC data, by default None (use model resolution)
    all_touched : bool, optional
        If True, all pixels touched by the polygon will be burned in, by default False
    buffer : int, optional
        Buffer in meters to add around the bounding box of the vector data, by default
        1000.
    lulc_out : str, optional
        Path to save the rasterised original landuse map to file, by default None.

    Returns
    -------
    ds_out : xarray.Dataset
        Dataset containing gridded landuse based maps
    """
    # intersect with bbox
    bounds = gpd.GeoDataFrame(
        geometry=[box(*ds_like.raster.bounds)], crs=ds_like.raster.crs
    )
    bounds = bounds.to_crs(3857).buffer(buffer).to_crs(gdf.crs)
    gdf = gdf.overlay(gpd.GeoDataFrame(geometry=bounds), how="intersection")

    # rasterize the vector data
    logger.info("Rasterizing landuse map")
    if lulc_res is None:
        gdf_reproj = gdf.to_crs(ds_like.raster.crs)
        grid_like = create_grid_from_bbox(
            gdf_reproj.total_bounds,
            res=max(np.abs(ds_like.raster.res)),
            crs=ds_like.raster.crs,
            align=True,
        )
    else:
        grid_like = create_grid_from_bbox(
            gdf.total_bounds,
            res=lulc_res,
            crs=gdf.crs,
            align=True,
        )
    # get the nodata values of the landuse (last row in the df)
    nodata = df["landuse"].values[-1]
    da = grid_like.raster.rasterize(
        gdf,
        col_name="landuse",
        nodata=nodata,
        all_touched=all_touched,
        dtype="int32",
    )
    if lulc_out is not None:
        logger.info(f"Saving rasterized landuse map to {lulc_out}")
        Path(lulc_out).parent.mkdir(parents=True, exist_ok=True)
        da.raster.to_raster(lulc_out)

    # derive the landuse maps
    ds_out = landuse(da, ds_like, df, params=params)

    return ds_out


def lai(da: xr.DataArray, ds_like: xr.Dataset):
    """Return climatology of Leaf Area Index (LAI).

    The following maps are calculated:
    - LAI

    Parameters
    ----------
    da : xarray.DataArray or xarray.Dataset
        LAI array containing LAI values.
    ds_like : xarray.DataArray
        Dataset at model resolution.

    Returns
    -------
    da_out : xarray.DataArray
        Dataset containing resampled LAI maps
    """
    if isinstance(da, xr.Dataset) and "LAI" in da:
        da = da["LAI"]
    elif not isinstance(da, xr.DataArray):
        raise ValueError("lai method requires a DataArray or Dataset with LAI array")
    method = "average"
    nodata = da.raster.nodata
    logger.info(f"Deriving {da.name} using {method} resampling (nodata={nodata}).")
    da = da.astype(np.float32)
    # Assuming missing values correspond to: bare soil, urban and snow (LAI=0.0)
    da = da.where(da.values != nodata).fillna(0.0)
    da_out = da.raster.reproject_like(ds_like, method=method)
    da_out.attrs.update(_FillValue=nodata)
    return da_out


def create_lulc_lai_mapping_table(
    da_lulc: xr.DataArray,
    da_lai: xr.DataArray,
    sampling_method: str = "any",
    lulc_zero_classes: list[int] = [],
) -> pd.DataFrame:
    """
    Derive LAI values per landuse class.

    Parameters
    ----------
    da_lulc : xr.DataArray
        Landuse map.
    da_lai : xr.DataArray
        Cyclic LAI map.
    sampling_method : str, optional
        Resampling method for the LULC data to LAI resolution.
        Two methods are supported:

        * 'any' (default): if any cell of the desired landuse class is present in the
            resampling window (even just one), it will be used to derive LAI values.
            This method is less exact but will provide LAI values for all landuse
            classes for the high resolution landuse map.
        * 'mode': the most frequent value in the resampling window is
            used. This method is less precise as for cells with a lot of different
            landuse classes, the most frequent value might still be only a small
            fraction of the cell. More landuse classes should however be covered and
            it can always be used with the landuse map of the wflow model instead of
            the original high resolution one.
        * 'q3': only cells with the most frequent value (mode) and that cover 75%
            (q3) of the resampling window will be used. This method is more exact but
            for small basins, you may have less or no samples to derive LAI values
            for some classes.
    lulc_zero_classes : list of int, optional
        List of landuse classes that should have zero for leaf area index values
        for example waterbodies, open ocean etc. For very high resolution landuse
        maps, urban surfaces and bare areas can be included here as well.
        By default empty.

    Returns
    -------
    df_lai_mapping : pd.DataFrame
        Mapping table with LAI values per landuse class. One column for each month and
        one line per landuse class. The number of samples used to derive the mapping
        values is also added to a `samples` column in the dataframe.
    """
    # check the method values
    if sampling_method not in ["any", "mode", "q3"]:
        raise ValueError(f"Unsupported resampling method: {sampling_method}")

    # process the lai da
    if "dim0" in da_lai.dims:
        da_lai = da_lai.rename({"dim0": "time"})
    da_lai = da_lai.raster.mask_nodata()
    da_lai = da_lai.fillna(
        0
    )  # use zeros to better represent city and open water surfaces

    # landuse
    da_lulc.name = "landuse"
    lulc_classes = np.unique(da_lulc.values)

    # Initialise the outputs
    df_lai_mapping = None

    if sampling_method != "any":
        # The data can already be resampled to the LAI resolution
        da_lulc_mode = da_lulc.raster.reproject_like(da_lai, method="mode")
        if sampling_method == "q3":
            # Filter mode cells that cover less than 75% of the resampling window
            da_lulc_q3 = da_lulc.raster.reproject_like(da_lai, method="q3")
            da_lulc = da_lulc_mode.where(
                da_lulc_q3 == da_lulc_mode, da_lulc_mode.raster.nodata
            )
        else:
            da_lulc = da_lulc_mode

    # Loop over the landuse classes
    for lulc_id in lulc_classes:
        logger.info(f"Processing landuse class {lulc_id}")

        if lulc_id in lulc_zero_classes:
            logger.info(f"Using zeros for landuse class {lulc_id}")
            df_lai = pd.DataFrame(
                columns=da_lai.time.values,
                data=[[0] * 12],
                index=[lulc_id],
            )
            df_lai.index.name = "landuse"
            n_samples = 0

        else:
            # Select for a specific landuse class
            lu = da_lulc.where(da_lulc == lulc_id, da_lulc.raster.nodata)
            lu = lu.raster.mask_nodata()

            if sampling_method == "any":
                # Resample the landuse data to the LAI resolution
                lu = lu.raster.reproject_like(da_lai, method="mode")

            # Add lai
            lu = lu.to_dataset()
            lu["lai"] = da_lai

            # Stack and remove the nodata values
            lu = lu.stack(z=(lu.raster.y_dim, lu.raster.x_dim)).dropna(
                dim="z", how="all", subset=["landuse"]
            )

            # Count the number of samples
            n_samples = len(lu["z"])
            if n_samples == 0:
                logger.info(
                    f"No samples found for landuse class {lulc_id}. "
                    "Try using a different resampling method."
                )
                df_lai = pd.DataFrame(
                    columns=da_lai.time.values,
                    data=[[0] * 12],
                    index=[lulc_id],
                )
                df_lai.index.name = "landuse"
            else:
                # Compute the mean
                lai_mean_per_lu = np.round(lu["lai"].load().mean(dim="z"), 3)
                # Add the landuse id as an extra dimension
                lai_mean_per_lu = lai_mean_per_lu.expand_dims("landuse")
                lai_mean_per_lu["landuse"] = [lulc_id]

                # Convert to dataframe
                df_lai = lai_mean_per_lu.drop_vars(
                    "spatial_ref", errors="ignore"
                ).to_pandas()

        # Add number of samples in the first column
        df_lai.insert(0, "samples", n_samples)

        # Append to the output
        if df_lai_mapping is None:
            df_lai_mapping = df_lai
        else:
            df_lai_mapping = pd.concat([df_lai_mapping, df_lai])

    return df_lai_mapping


def lai_from_lulc_mapping(
    da: xr.DataArray,
    ds_like: xr.Dataset,
    df: pd.DataFrame,
) -> xr.Dataset:
    """
    Derive LAI values from a landuse map and a mapping table.

    Parameters
    ----------
    da : xr.DataArray
        Landuse map.
    ds_like : xr.Dataset
        Dataset at model resolution.
    df : pd.DataFrame
        Mapping table with LAI values per landuse class. One column for each month and
        one line per landuse class.

    Returns
    -------
    ds_lai : xr.Dataset
        Dataset with LAI values for each month.
    """
    months = np.arange(1, 13)
    df.columns = [int(col) if str(col).isdigit() else col for col in df.columns]
    # Map the monthly LAI values to the landuse map
    ds_lai = landuse(
        da=da,
        ds_like=ds_like,
        df=df,
        params=months,
    )
    # Re-organise the dataset to have a time dimension
    da_lai = ds_lai.to_dataarray(dim="time", name="LAI")

    return da_lai


def add_paddy_to_landuse(
    landuse: xr.DataArray,
    paddy: xr.DataArray,
    paddy_class: int,
    df_mapping: pd.DataFrame,
    df_paddy_mapping: pd.DataFrame,
    output_paddy_class: int | None = None,
) -> tuple[xr.DataArray, pd.DataFrame]:
    """
    Burn paddy fields into landuse map and update mapping table.

    The resulting paddy class in the landuse map will have ID output_paddy_class
    if provided and paddy_class otherwise. The mapping table will be updated with
    the values from the df_paddy_mapping table.

    Parameters
    ----------
    landuse : xr.DataArray
        Landuse map.
    paddy : xr.DataArray
        Paddy fields map.
    paddy_class : int
        ID of the paddy class in the paddy map.
    df_mapping : pd.DataFrame
        Mapping table with landuse values.
    df_paddy_mapping : pd.DataFrame
        Mapping table with paddy values.
    output_paddy_class : int, optional
        ID of the paddy class in the output landuse map. If not provided, the
        paddy_class will be used.

    Returns
    -------
    landuse : xr.DataArray
        Updated landuse map.
    df_mapping : pd.DataFrame
        Updated mapping table.
    """
    # Get output paddy class
    if output_paddy_class is None:
        output_paddy_class = paddy_class

    # Reproject paddy map to landuse resolution
    # if paddy has lower res than landuse, use nearest resampling
    if abs(paddy.raster.res[0]) >= abs(landuse.raster.res[0]):
        paddy = paddy.raster.reproject_like(landuse, method="nearest")
    # else use mode resampling
    else:
        paddy = paddy.raster.reproject_like(landuse, method="mode")

    # Burn in the rice fields in the landuse map
    landuse = landuse.where(paddy != paddy_class, output_paddy_class)

    # Update the mapping table
    df_paddy_mapping.index = [output_paddy_class]
    df_paddy_mapping["landuse"] = output_paddy_class
    # Add the paddy class to the first line of the mapping table
    df_mapping = pd.concat([df_paddy_mapping, df_mapping])

    return landuse, df_mapping


def add_planted_forest_to_landuse(
    planted_forest: gpd.GeoDataFrame,
    ds_like: xr.Dataset,
    planted_forest_c: float = 0.0881,
    orchard_name: str = "Orchard",
    orchard_c: float = 0.2188,
) -> xr.DataArray:
    """
    Update USLE C map with planted forest and orchard data.

    Default USLE C values for planted forest and orchards are derived from Panagos et
    al., 2015 (10.1016/j.landusepol.2015.05.021).
    For harvested forest at different regrowth stages see also Borrelli and Schutt, 2014
    (10.1016/j.geomorph.2013.08.022).

    Parameters
    ----------
    planted_forest : geopandas.GeoDataFrame
        GeoDataFrame containing planted forest data. Required columns are: 'geometry',
        and optionally 'forest_type' to find orchards.
    ds_like : xr.Dataset
        Dataset at model resolution. Required variables are 'usle_c'.
    planted_forest_c : float, optional
        USLE C value for planted forest, by default 0.0881.
    orchard_name : str, optional
        Name of the orchard landuse class, by default "Orchard".
    orchard_c : float, optional
        USLE C value for orchards, by default 0.2188.

    Returns
    -------
    usle_c : xr.DataArray
        Updated USLE C map.
    """
    # Add a usle_c column with default value
    logger.info(
        "Correcting usle_c with planted forest and orchards using {planted_forest_fn}."  # noqa: E501
    )
    planted_forest["usle_c"] = planted_forest_c
    # If forest_type column is available, update usle_c value for orchards
    if "forest_type" in planted_forest.columns:
        planted_forest.loc[planted_forest["forest_type"] == orchard_name, "usle_c"] = (
            orchard_c
        )
    # Rasterize forest data
    usle_c = ds_like.raster.rasterize(
        gdf=planted_forest,
        col_name="usle_c",
        nodata=ds_like["usle_c"].raster.nodata,
        all_touched=False,
    )
    # Cover nodata with the usle_c map from all landuse classes
    usle_c = usle_c.where(
        usle_c != usle_c.raster.nodata,
        ds_like["usle_c"],
    )

    return usle_c


def add_agroforestry_to_landuse(
    agroforestry_data: xr.DataArray | gpd.GeoDataFrame,
    ds_like: xr.Dataset,
    agroforestry_class: int | None,
    output_agroforestry_class: int | None = None,
    landuse_class_filter: list[int] | None = None,
    df_agroforestry_mapping: pd.DataFrame | None = None,
    df_lulc_mapping: pd.DataFrame | None = None,
    lulc_mix_classes: list[int] | None = None,
    lulc_mix_fractions: list[float] | None = None,
) -> xr.Dataset:
    """
    Add agroforestry areas to landuse map and parameters.

    The resulting agroforestry class in the landuse map will have ID
    output_agroforestry_class if provided and agroforestry_class otherwise.

    Parameters
    ----------
    agroforestry_data : xr.DataArray or gpd.GeoDataFrame
        Agroforestry data as raster or vector data.
    ds_like : xr.Dataset
        Dataset at model resolution.
    agroforestry_class : int, optional
        ID of the agroforestry class in the agroforestry data. If None,
        agroforestry mask will be created for all non-nodata values.
    output_agroforestry_class : int, optional
        ID of the agroforestry class in the output landuse map. If not provided,
        the `agroforestry_class` will be used.
    landuse_class_filter : list[int], optional
        List of landuse classes in the wflow landuse map to convert to agroforestry.
        If None, all landuse classes will be converted to agroforestry.
    df_agroforestry_mapping : pd.DataFrame, optional
        Mapping table with landuse values for agroforestry class.
        If None, the values will be derived based on a
        mix of existing landuse classes from the original landuse mapping table.
    df_lulc_mapping : pd.DataFrame, optional
        Original mapping table with landuse values. Required if
        df_agroforestry_mapping is None.
    lulc_mix_classes : list of int, optional
        List of landuse classes to mix for the agroforestry class.
    lulc_mix_fractions : list of float, optional
        List of fractions for each landuse class in `lulc_mix_classes` to mix.

    Returns
    -------
    ds_out : xr.Dataset
        Dataset containing updated landuse map and related parameter maps.
    """
    # Initialise
    lulc_mix_classes = lulc_mix_classes or []
    lulc_mix_fractions = lulc_mix_fractions or []
    landuse_class_filter = landuse_class_filter or []

    # Get output agroforestry class
    if output_agroforestry_class is None:
        if agroforestry_class is None:
            raise ValueError(
                "Either output_agroforestry_class or agroforestry_class must be provided."  # noqa: E501
            )
        output_agroforestry_class = int(agroforestry_class)

    # Rasterize agroforestry data if vector
    if isinstance(agroforestry_data, gpd.GeoDataFrame):
        logger.info("Rasterizing agroforestry map")
        col_name = (
            "agroforestry" if "agroforestry" in agroforestry_data.columns else "index"
        )
        agro_da = ds_like.raster.rasterize(
            gdf=agroforestry_data,
            col_name=col_name,
            nodata=-9999,
            all_touched=False,
            dtype="int32",
        )
    else:
        # Reproject agroforestry data to model resolution
        agro_da = agroforestry_data.raster.reproject_like(ds_like, method="mode")

    # Create mask for agroforestry class
    if agroforestry_class is None:
        # Use all non-nodata values as agroforestry areas
        agro_da = agro_da.where(agro_da == agro_da.raster.nodata, 1)
        agroforestry_class = 1
    else:
        agro_da = agro_da.where(agro_da == agroforestry_class, agro_da.raster.nodata)

    # Filter landuse classes within the agroforestry mask
    if len(landuse_class_filter) > 0:
        agro_da = agro_da.where(
            ds_like["landuse"].isin(landuse_class_filter), agro_da.raster.nodata
        )

    # Burn in the agroforestry areas in the landuse map
    landuse = ds_like["landuse"].where(
        agro_da != agroforestry_class, output_agroforestry_class
    )
    ds_out = landuse.to_dataset(name="landuse")

    # Update or create the mapping table
    if df_agroforestry_mapping is not None:
        df_agroforestry_mapping = df_agroforestry_mapping.copy()
        df_agroforestry_mapping.index = [output_agroforestry_class]
        df_agroforestry_mapping["landuse"] = output_agroforestry_class
    else:
        if df_lulc_mapping is None:
            raise ValueError(
                "df_lulc_mapping must be provided if df_agroforestry_mapping is None."
            )
        df_agroforestry_mapping = _prepare_agroforestry_mapping(
            df_lulc=df_lulc_mapping,
            agro_id=output_agroforestry_class,
            lulc_mix_classes=lulc_mix_classes,
            lulc_mix_fractions=lulc_mix_fractions,
        )

    # Update the parameter maps based on the updated landuse map and mapping table
    for var in LULC_VARS_MAPPING.keys():
        if var in ["landuse", "erosion_usle_c"] or var not in ds_like:
            continue
        ds_out[var] = ds_like[var].where(
            agro_da != agroforestry_class,
            df_agroforestry_mapping.loc[output_agroforestry_class, var],
        )

    return ds_out


def _prepare_agroforestry_mapping(
    df_lulc: pd.DataFrame,
    agro_id: int,
    lulc_mix_classes: list[int],
    lulc_mix_fractions: list[float],
):
    """Update df_lulc with agroforestry class."""
    # Derive mapping values based on mix of existing landuse classes
    if not lulc_mix_classes or not lulc_mix_fractions:
        raise ValueError(
            "lulc_mix_classes and lulc_mix_fractions must be provided "
            "if df_agroforestry_mapping is None."
        )
    if len(lulc_mix_classes) != len(lulc_mix_fractions):
        raise ValueError(
            "lulc_mix_classes and lulc_mix_fractions must have the same length."
        )
    if not np.isclose(sum(lulc_mix_fractions), 1.0):
        raise ValueError("lulc_mix_fractions must sum to 1.0.")

    # Add a new row to the mapping table (in the first position)
    df_agro = pd.concat([df_lulc.iloc[0:1], df_lulc])
    # Change the index and landuse value of the first row
    df_agro.iloc[0, df_agro.columns.get_loc("landuse")] = agro_id
    df_agro.index = [agro_id] + df_lulc.index.tolist()
    df_agro.at[agro_id, "landuse"] = agro_id
    if "description" in df_agro.columns:
        df_agro.at[agro_id, "description"] = "Agroforestry"

    # Update parameters based on mix of existing landuse classes
    missing = set(lulc_mix_classes) - set(df_lulc.index)
    if missing:
        raise ValueError(f"Landuse classes not found in mapping table: {missing}")

    fractions = np.asarray(lulc_mix_fractions)
    classes = np.asarray(lulc_mix_classes)

    # Select parameters
    exclude_params = ["landuse", "description", "vegetation_feddes_alpha_h1"]
    params = [c for c in df_lulc.columns if c not in exclude_params]

    # Compute weighted averages
    values = df_lulc.loc[classes, params].to_numpy()
    mixed = np.matmul(fractions, values)
    df_agro.loc[agro_id, params] = mixed.astype(np.float32)

    # Use default value for vegetation_feddes_alpha_h1
    # as crops are present in agroforestry areas
    if "vegetation_feddes_alpha_h1" in df_agro.columns:
        df_agro.at[agro_id, "vegetation_feddes_alpha_h1"] = 0

    return df_agro
