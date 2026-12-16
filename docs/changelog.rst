==========
What's new
==========
All notable changes to this project will be documented in this page.

The format is based on `Keep a Changelog`_, and this project adheres to
`Semantic Versioning`_.

Unreleased
==========

Added
-----
- **setup_agroforestry**: possibility to convert only selected landuse classes to agroforestry within polygons.
- **setup_ponding_from_map** and **setup_ponding_from_thresholds**: methods to prepare ponding level based on a raster/vector
  location map or based on landuse/hydrography thresholds. PR #846
- **setup_map_sum**: method to prepare a map by summing layers in staticmaps.
- **setup_soilmaps**: Added support to estimate field capacity based on a PTF using soilgrids data. PTF is based on Tóth et al. (2015), similar to the PTF for theta_s. (#797)
- **setup_lulcmaps**, **setup_lulcmaps_from_vector** and **setup_lulcmaps_with_paddy**: docstrings now link to the default lookup tables on GitHub and to the parameter lookup tables documentation.
- **setup_1dmodel_connection**: the ``nodes`` connection method now also accepts Point geometries (eg the nodes of a Ribasim model) instead of river lines. The ``id_column`` option uses the 1D model node IDs as subcatchment and gauge IDs, the subbasins may cover the entire wflow model and a discharge gauge is added at every point.
- **setup_rivers**, **setup_floodplains**, **setup_cold_states**: added support for Wflow v1.1 ``manning_staggered`` river routing and ``kinematic_wave`` 1D floodplain states. (#897)

Fixed
-----
- **setup_reservoirs_simple_control**: Global Water Watch has shut down; selecting
  ``timeseries_fn="gww"`` now logs an error and falls back to the reservoir database
  attributes (``timeseries_fn=None``). Use ``jrc`` for reservoir time series.
- **setup_reservoirs_simple_control**: log a warning that JRC time series retrieved via
  hydroengine do not include the most recent years (2022-2024) of the dataset.
- **setup_temp_pet_forcing**: use xarray's rename method to rename DataArrays instead of setting the name attribute to prevent errors.
- Remove the trailing space from the Wflow standard name for ``pits`` (``basin_pit_location__mask``), in the naming table and in the v0 to v1 upgrade. Issue #872
- Map ``river_bed_infiltration_conductance`` to ``river_water__infiltration_conductance`` and ``river_bed_exfiltration_conductance`` to ``river_water__exfiltration_conductance``; the two were swapped. Issue #873
- Map ``vegetation_gap_fraction`` to ``vegetation_canopy__gap_fraction`` and
  ``vegetation_water_storage`` to ``vegetation_water__storage_capacity`` for SBM models,
  in the naming table and in the v0 to v1 upgrade. Issue #854 (#885)
- **setup_cold_states**: fixed ``grid_from_constant`` keyword arguments (``constant`` and ``mask_name``) when generating cold states for paddy fields and constant-value glacier stores (#897).

Removed
-------
- Removed the Wflow.jl ``subsurface_water__specific_yield`` parameter mapping, which was replaced in Wflow.jl v1.1 by drainable and dynamic fillable porosity.

Changed
-------
- Changed the default Feddes critical pressure head ``h2`` from -100 cm to -25 cm in the v1.0 land-use mapping tables.
- Updated slope standard names for Wflow.jl v1.1: renamed ``river__slope`` to ``river_bottom_surface__slope`` (SBM and sediment) and added default ``subsurface_bottom_surface__slope = "land_slope"`` for SBM models, including v1.0 to v1.1 config upgrades. (#851)

Documentation
-------------
- **setup_reservoirs_no_control** and **setup_reservoirs_simple_control**: document the
  ``predicate`` keyword argument (default ``'contains'``) used to select reservoirs within the
  model basins. Issue #776

v1.1.0 (18 August 2026)
=======================
Added
-----
- **setup_agroforestry**: method to add agroforestry areas to landuse maps and update related vegetation parameters. PR #2
- **setup_subbasins**: method to delineate subbasins based on streamorder, pfafstetter or area threshold. PR #7
- **setup_grid_from_geodataset**: method to set static/cyclic/forcing grid data from a geodataset. PR #20
- Before writing the forcing to disk, throw an error for any missing values (#748)
- Added upgrade support for the latest Wflow.jl v1.1 (#765)
- Added ability for users to exclude reservoirs that are outside of the river network, using `exclude_outside_reservoirs` flag. (#777)
- Added a configurable fraction parameter to exclude cells that have less than a minimum threshold coverage by a waterbody when deriving the area of reservoirs in ``hydromt_wflow.workflows.reservoirs`` (#796)
- Added ``hydromt_wflow upgrade`` CLI command that copies a model to a new directory and upgrades it to the latest Wflow.jl version without requiring a model instance. (#815)
- **setup_floodplains** (1D) now sets the Wflow.jl ``floodplain_bottom_surface__slope`` config entry, pointing to the river slope map since the floodplain slope is for now assumed equal to the river slope.
- **setup_floodplains**: 1D floodplains are now also supported with ``river_routing`` set to "kinematic_wave" and "manning_staggered". 2D floodplains still require "local_inertial".

Fixed
-----
- Fixed `setup_reservoirs_no_control()` to be able to handle both strings and path objects. (#770)
- The variable set for land surface elevation when using 2D floodplains was incorrectly set to the elevation, instead of the D4 conditioned elevation (#765)
- Fixed outdated imports in ``hydromt_wflow.components.staticmaps``. (#782)
- Fixed `hydrography` workflow to correctly remove no data values outside of the model region. (#785)

Removed
-------
- Removed ``upgrade_to_latest`` and deprecated ``upgrade_to_v1_wflow`` methods from the model classes. Use the ``hydromt_wflow upgrade`` CLI command or ``upgrade_model()`` function instead. (#815)

Changed
-------
- Changed default rasterisation behavior of reservoir area calculation in ``hydromt_wflow.workflows.reservoirs`` from including all cells (`all_touched=True`) to using a configurable fraction parameter, with a default value of 0.1, that excludes cells that have less than a minimum threshold coverage by a waterbody. (#796)

v1.0.2 (3 March 2026)
=====================
Added
-----
- Added Pandas 3.0 support (#713)

Fixed
-----
- ``workflows.demand.surfacewaterfrac_used`` synchronize nodata value and fill value to prevent skipping interpolation. (#706)

v1.0.1 (8 January 2026)
=======================
Added
-----
- Artifact test automation in release pipelines (#690)

Fixed
-----
- limited rasterio to maximum of v1.4 to prevent threading errors (#690)


v1.0.0 (18 December 2025)
=========================
Overview
--------
Version 1.0.0 is a major release that introduces full support for Wflow.jl 1.0.0 and drops support for all earlier Wflow.jl versions.
This is also the release in which the hydromt-core dependency is upgraded to version 1, aligning hydromt_wflow with the new hydromt architecture and APIs.
An explicit upgrade path is provided via the upgrade_to_v1_wflow function to help users migrate existing models.
For more information, see the [migration guide](https://deltares.github.io/hydromt_wflow/latest/user_guide/6_migration_guide/index.html)

Architecture and Model Structure
--------------------------------
The internal model structure has been refactored around hydromt-core v1 concepts.
The model root is now managed by a ModelRoot class, and configuration, static maps, forcing, states, geometries, and outputs are implemented as ModelComponent classes with a uniform data access pattern.
Component and method names were harmonized with Wflow.jl conventions, including renaming grid to staticmaps and standardizing static map, state, and geometry names.

Configuration and Setup Changes
-------------------------------
TOML configuration handling was redesigned to match Wflow.jl 1.0.0.
Configuration options are now added incrementally by setup methods rather than generated from a full template.
Several setup methods were renamed or split for clarity, and clipping a model is now handled through a single clip method.
Users can explicitly control variable names in static maps and selected geometries, enabling multiple variants of the same parameter within one model.

Lakes, Reservoirs, and Rivers
-----------------------------
Lakes and reservoirs are now handled through a unified reservoir framework.
Reservoirs can be added or overwritten, and a combined reservoir geometry is generated by default.
River setup logic was split into generic and model-specific parts, improving reuse and maintainability.
Sediment-related workflows were updated to prepare only sediment-relevant variables.

Compatibility, Fixes, and Cleanup
---------------------------------
The minimum supported Python version was raised to 3.11.
Legacy functionality tied to older Wflow versions and deprecated dependencies was removed, including pcraster support and model-level get/set/read/write methods.
Numerous bug fixes and behavioral improvements were included, particularly around upgrading models, reservoir handling, forcing generation, and geometry processing.

Added
-----
- config component ``WflowConfigComponent``: represents the Wflow configuration TOML file.
- staticmaps component ``WflowStaticMapsComponent``: represents Wflow static and cyclic data (used to be grid).
- forcing component ``WflowForcingComponent``: represents Wflow input forcing data.
- states component ``WflowStatesComponent``: represents Wflow input states data.
- geoms component ``WflowGeomsComponent``: represents Wflow staticgeoms data.
- output_grid ``WflowOutputGridComponent``, output_scalar ``WflowOutputScalarComponent`` and output_csv ``WflowOutputCsvComponent`` components: represent Wflow outputs (used to be results).
- **write_geoms**: added function arguments ``to_wgs84``  to convert the geometry to WGS84 before writing it to file. PR #432
- Reservoirs can now overwrite or be added to existing ones in the model. PR #515
- Create a combined staticgeom for all reservoirs "reservoirs.geojson". PR #515
- **upgrade_to_v1_wflow**: convert models for Wflow.jl version < 1.0.0 to Wflow.jl version 1. PR #364
- Allow users to choose the names of each variables in staticmaps.nc files or the same of some of the staticgeoms (eg lakes, reservoirs).  PR #364
- **setup_areamap**: if the map is linked to a Wflow variable, the TOML file can now be updated to link the new created map to the right Wflow.jl variable.  PR #364
- Support more lake/reservoir output variables in the upgrade to v1 function. (#661)
- Revised version 1.0 of the landuse parameter mapping tables. (#670)

Changed
-------
- Increased minimum python version to 3.11 according to https://scientific-python.org/specs/spec-0000/
- Model root is now a ``ModelRoot`` class. To access the root path, use ``wflow.root.path``.
- Model components like config, forcing are now ``ModelComponent`` classes.
  To access the inherent data objects (dictionary, xarray.Dataset etc.) of the components, the ``data`` property is now used.
  Eg wflow.config.data, wflow.staticmaps.data
- The names of some of the model components have changed: ``grid`` to ``staticmaps``.
- **setup_config**: the method now explicitly uses a dictionary with the options to add/update.
- **utils.read_csv_results** has been renamed to **utils.read_csv_output**.
- Reverted the use of TOMLkit dependency
- Renamed ``WflowModel`` to ``WflowSbmModel``. This also affects the cli command ``hydromt <build/update> wflow``, which now becomes ``hydromt <build/update> wflow_sbm``.
- Split ``WflowModel`` into ``WflowBaseModel`` containing all generic parts of all wflow models, like components and some setup functions, and ``WflowSbmModel``, containing the specific parts for the wflow_sbm concept.
- ``WflowSedimentModel`` and ``WflowSbmModel`` both inherit from ``WflowBaseModel`` and extend it for their specific use cases.
- The old ``WflowModel.setup_rivers`` has been split into three parts: ``WflowBaseModel.setup_rivers``, ``WflowSbmModel.setup_rivers`` and ``WflowSbmModel.setup_river_roughness``. Where the first contains the generic river setup logic, the second Sbm-specific implementations, and the third contains manning roughness implementations.
- Clipping a model is now done by calling a single **clip** method. This function can be called with the ``hydromt update`` cli command.
- **upgrade_to_v1_wflow**: Function now also updates any input variables that link to ``netcdf.variable.name`` to ``netcdf_variable_name``.
- Existing forcing file is now overwritten if the model is in w+ mode (build with --fo).(#598)
- Update values used in example yamls to new defaults used in Wflow.jl (#589)
- Improve behavior of ``merge_reservoirs``, to merge values based on their ID rather than all non-missing pixels. (#597)
- Rename standard names to no longer use "instantaneous" in the name (#601)
- **setup_reservoirs** has been renamed to **setup_reservoirs_simple_control** for sbm. The default output geom is meta_reservoirs_simple_control.geojson. PR #515
- **setup_lakes** has been renamed to **setup_reservoirs_no_control** for sbm. Arguments of the functions have been updated as well. The default output geom is meta_reservoirs_no_control.geojson. PR #515
- **setup_lakes** has been renamed to **setup_natural_reservoirs** for sediment. Arguments of the functions have been updated as well. The default output geom is meta_natural_reservoirs.geojson. PR #515
- **workflows.waterbodies** has been renamed to **workflows.reservoirs**. PR #515
- Support for Wflow.jl >= 1.0.0 kernel. The main implication is for the generation of the TOML file. Consequently support for Wflow.jl < 1.0.0 has been dropped (see below).  PR #364
- All default names in staticmaps.nc and states have been redefined and harmonized. PR #422
- Some of the geoms names have changed: gauges to outlets and subcatch to subcatchment. PR #422
- ``Wflow._config`` is no longer a dictionary but a ``tomlkit.TOMLDocument`` to ensure structure of existing toml files are preserved upon write.
  Due to this change we discourage users from modifying the config structure by hand, and instead rely on ``Wflow.set_config`` to avoid issues. (#387)
- **setup_constant_pars**: add the constant value to the TOML rather than creating an extra map in staticmaps.nc. The values should then be linked to the Wflow.jl variable name.  PR #364
- **setup_lulcmaps** and equivalents: parameters to prepare from the mapping table are now linked to Wflow.jl variable names (dictionary and not list) to allow for renaming.  PR #364
- **setup_output_config_timeseries**, **setup_outlets**, **setup_gauges**: the option to save parameters to netcdf scalar file as been renamed from `netcdf` to `netcdf_scalar` to better match the TOML file structure.  PR #364
- Changed name of `g_tt` parameter to `g_ttm`, to align with the changes in https://github.com/Deltares/Wflow.jl/pull/512
- **setup_soilmaps** [sediment]: add small and large aggregates to soil composition (additional to clay/silt/sand). Composition is now in fraction and not percentage. PR #331
- **setup_soilmaps** [sediment]: additional parameters are prepared by the method (e.g. soil mean diameter, Govers transport capacity parameters). PR #331
- **setup_constant_pars** [sediment]: added additional default values for sediment density and particle diameters. PR #331
- **setup_riverbedsed** [sediment]: added option to derive Kodatie transport capacity parameters based on streamorder mapping. PR #331
- **setup_rivers**, **setup_lakes**, **setup_reservoirs** [sediment]: only create wflow sediment variables and not a mix of sbm and sediment ones.  PR #364
- Grid data is masked to subcatchment on `set_grid` now instead of on `write_grid` (#349)
- Signature of the standalone **set_config** and **get_config** functions, config is now first argument
- TOML file options are added on the fly by each setup method rather than starting from a complete template.
- The default landuse mapping tables are now the revised version (1.0). The previous version is still available as variant version 0.8. (#670)
- vegetation_crop_factor: values for cells without vegetation in the mapping tables are now nodata values. After mapping and resampling, nodata values are filled with 1. (#670)
- When using ``setup_reservoirs_simple_control``, the tables for reservoir accuracy and reservoir timeseries are written to the [model's root]/validation. (#631)
- ``setup_lulcmaps`` and equivalents: Parameters for ``lulc_vars`` are directly linked to the names in the columns of the mapping table. (#623)
- Renamed ``basin_highres`` to ``meta_basins_highres``. (#635)

Fixed
-----
- Updated installation guide (#376)
- **upgrade_to_v1_wflow**: fixed bug for [model] options that kept the same name in Wflow v1. (e.g. type, river_routing, land_routing). PR #487
- **setup_floodplains**: states were not correctly added to the model config. PR #486
- **setup_1d_model_connection**: improve clipping and snapping of 1D river with wflow basins/river. PR #416
- Fix wflow build config example in the docs. PR #486
- Fix crop_factor and water_frac values for grassland in CORINE. PR #523
- included ``floodplain_water_flow__manning_n_parameter`` in naming script (#529)
- Fixed cyclic data layer not having coordinates after setting the data in the ``WflowStaticMapsComponent``.
- Deriving river if dem was not upscaled in setup_basemaps (#638).
- fixed `setup_precip_forcing` producing an empty netcdf file (#649).
- Fixed conversion of reservoir variables in cyclic / forcing sections in `upgrade_to_v1_wflow` (#661).
- Use -1 instead of NaN when merging lakes and reservoirs parameters (#661).
- Convert reservoir location map in netcdf_scalar and csv output (#661).
- Fixed issue with reading reservoir hq rating curve tables (#662).

Deprecated
----------
- **setup_soilmaps**: drop possibility to derive parameters based on soil texture as InfiltCapSoil parameter is no longer supported in Wflow.jl 1.0.0 (duplicate of ksat_vertical). PR #334
- Support for building/updating models for Wflow.jl version < 1.0.0. We encourage you to upgrade your model to the new version using `upgrade_to_v1_wflow` or use an older release of hydromt_wflow if you do not want to upgrade your model.  PR #364

Removed
-------
- Dropped support for `pcraster` and removed deprecated **pcrm** module. PR #408
- Reverted use of tomlkit (#529)
- ``get_*``, ``set_*``, ``read_*``, and ``write_*`` functions on the model have been removed. Their equivalent on the corresponding component should be used instead. (#613)

v0.8.0 (9 April 2025)
=====================
Precipitation from point data and other new features.

Added
-----
- **setup_precip_from_point_timeseries**: method to interpolate rainfall station data as model forcing. PR #315
- Added support for inverse clipping by using the `inverse_clip=True` flag in the `clip_grid` method. PR #336
- **setup_domestic_demand_from_population**: method to compute domestic demand from population and water use per capita. PR #334
- **setup_irrigation_from_vector**: method to add irrigation areas from a vector file. PR #334
- **setup_soilmaps**: possibility to derive parameters based on soil texture. Added defaults for InfiltCapSoil. PR #334

Changed
-------
- **setup_allocation_areas**: added a minimum area threshold (50 km2) to filter too small allocation areas. PR #334

Fixed
-----
- **setup_rivers**: fixed bug if manning or gvf methods are used to compute river depth. PR #334
- **setup_lulcmaps_with_paddy**: input.vertical.kvfrac is set to kvfrac in config. PR #362
- **create_lulc_lai_mapping_table**: hardcoded x and y dim names are now set to raster.y_dim and raster.x_dim. PR #362

v0.7.1 (29 January 2025)
========================
Officially drop support for python 3.9.

Added
-----
- **setup_ksatver_vegetation**: method to calculate KsatVer_vegetation to account for biologically-enhanced soil structure in KsatVer. PR #313
- **setup_lulcmaps_from_vector**: method to prepare LULC map and params from a vector input rather than raster. PR #320

Deprecated
----------
- Support for python 3.9 (already not supported in previous releases).

v0.7.0 (8 November 2024)
========================
This release adds support to create water demand and allocation related data (available since Wflow.jl version 0.8.0).
For now, the new methods for demands support is limited to already gridded input datasets.
The release also includes support for the paddy land use type and additional landuse parameters (crop coefficient and root uptake).

Added
-----
- **setup_lulcmaps_with_paddy**: method to add paddy to the model. Adding paddies leads to changes in landuse and soil parameters. PR #226
- **setup_domestic_demand** and **setup_other_demand**: methods to prepare water demands for different sectors using gridded datasets. PR #226
- **setup_irrigation**: method to prepare irrigation areas and parameters. PR #226
- **setup_allocation_areas**: method to prepare allocation areas for water allocation. PR #226
- **setup_allocation_surfacewaterfrac**: method to prepare surface water fraction for water allocation. PR #226

Changed
-------
- **setup_lulcmaps** prepares new vegetation parameters (crop coefficient kc and h values). PR #226
- **set_grid** supports several cyclic time dimensions. PR #226

Fixed
-----
- Error in computation of LAI values from mapping to landuse in **setup_laimaps**. PR #297
- IO error for write_states in write. PR #297
- Creating the staticgeoms folder if it does not already exist (eg when dir_input is provided). PR #297
- Pedo-transfer function for estimation of residual water content. PR #300

v0.6.1 (16 September 2024)
==========================
This release mainly contains small bugfixes and limits xarray version to 2024.03.0

Added
-----
- Added "fillna_method" option for **setup_temp_pet_forcing** by @tnlim
- Output filenames can now be specified in the model.write function. More detailed arguments should still be specified in each individual write* methods. PR #286

Changed
-------
- Individual methods like write_forcing will not longer write the config file if config settings get updated. Always call write_config as the last write method. PR #286
- More uniform handling of the date typing when reading/writing dates from the wflow toml files. PR #286

Fixed
-----
- Wrong dtype for columns when reading a mapping table in **setup_laimaps_from_lulc_mapping** . PR #290
- Read/write staticgeoms if dir_input folder is present in the wflow toml file. PR #286
- Creating subfolders for the config file of wflow in **write_config**. PR #286
- Fixed access to functions in the **pcrm** module (read_staticmaps_pcr, write_staticmaps_pcr). PR #293
- Bug in **setup_pet_forcing** when doing time resampling. PR #294

v0.6.0 (7 June 2024)
====================
Copious amounts of new features and fixes!

Added
-----
- If applicable, basins geometry based on the higher resolution DEM is stored separately under **basins_highres** `PR #266 <https://github.com/Deltares/hydromt_wflow/pull/266>`_
- New function **setup_1dmodel_connection** to connect wflow to 1D river model (eg Delft3D FM 1D, HEC-RAS, etc.) `PR #210 <https://github.com/Deltares/hydromt_wflow/pull/210>`_
- New setup method for the **KsatHorFrac** parameter **setup_ksathorfarc** to up-downscale existing ksathorfrac maps. `PR #255 <https://github.com/Deltares/hydromt_wflow/pull/255>`_
- New function **setup_pet_forcing** to reproject existing pet data rather than computing from other meteo data. PR #257
- Workflow to compute brooks corey c for the wflow layers based on soilgrids data, soilgrids_brooks_corey. PR #242
- Better support for WflowModel states with new methods: **read_states**, **write_states** and **clip_states**. PR #252
- **setup_lulcmaps** for wflow_sediment: if planted forest data is available, it can be used to update the values of the USLE C parameter. PR #234
- New function **setup_cold_states** to prepare cold states for WflowModel. PR #252
- New utils method **get_grid_from_config** to get the right wflow staticmaps variable based on the TOML configuration (e.g. detects name in netcdf, value, scale and offset). Only applied now to prepare cold states (e.g. not yet in read_grid). PR #252
- Added support for the "GLCNMO" land-use dataset, with a default parameter mapping table (similar to the existing tables). PR #272
- Added the `alpha_h1` parameter (based on land use maps). This parameter represents whether root water uptake reduction at soil water pressure head h1 occurs or not. By default, it is set  to 0.0 for all "non-natural" vegetation (crops) and to 1.0 for all "natural vegetation" PR #272
- Parameter for output filename in **write_grid** (`fn_out`). PR #278
- New function **setup_laimaps_from_lulc_mapping** to set leaf area index (LAI) climatology maps per month based on landuse mapping. PR #273


Changed
-------
- Basins geometry (**basins**) is now based on the actual wflow model resolution basins, instead of based on the supplied DEM `PR #266 <https://github.com/Deltares/hydromt_wflow/pull/266>`
- **setup_soilmaps**: the user can now supply variable sbm soil layer thicknesses. The Brooks Corey coefficient is then computed as weighted average over the sbm layers. PR #242
- **setup_outlets**: the IDs of wflow_subcatch are used to define the outlets IDs rather than [1:n]. PR #247
- wflow forcing data type should always be float32. PR #268
- **setup_laimaps**: if a landuse map if provided, setup_laimaps can also prepare landuse mapping tables for LAI. PR #273

Fixed
-----
- Wrong dtype for wflow_subcatch map. PR #247
- **setup_gauges**: Allow snapping to river/mask for snap_uparea method. PR #248
- Removed building a wflow model without a config file in the build notebook.
- Deprecated np.bool and earlier error message for subbasin delination. PR #263

Deprecated
----------
- **clip_staticmaps** in favour of **clip_grid**
- **read_staticmaps** and **write_staticmaps**, superseded by **read_grid** and **write_grid**
- **read_staticgeoms** and **write_staticgeoms**, superseded by **read_geoms** and **write_geoms**

v0.5.0 (13 February 2024)
=========================
Better handling of nodata and a switch from ini to yaml for configuration.

Added
-----
- **setup_rivers**: Add river depth based on rivdph columns in river_geom_fn rather than only computed from qbankfull column.

Changed
-------
- Remove default values for data sources in the different setup methods. (PR #227)

Fixed
-----
- **setup_reservoirs**: Fix error if optional columns 'Capacity_norm', 'Capacity_min', 'xout', 'yout' are not in reservoir_fn. Allow to pass kwargs to the get_data method.
- **setup_lulcmaps**: Fix error when looking for mapping_fn in self.data_catalog
- **setup_config_output_timeseries**: bugfix for reducer.
- update hydromt configuration files from ini to yml format. PR #230
- remove or update calls to check if source in self.data_catalog `Issue #501 <https://github.com/Deltares/hydromt/issues/501>`_
- Included NoDataStrategy from hydromt-core: setup functions for lakes, reservoirs, glaciers, and gauges are skipped when no data is found within the model region (same behavior as before) PR #229

Deprecated
----------
- **read_staticmaps_pcr** in favour of same method in **pcrm** submodule
- **write_staticmaps_pcr** in favour of same method in **pcrm** submodule

Documentation
-------------
- Extra information for most of the setup methods of **WflowModel** and **WflowSedimentModel**

v0.4.1 (22 November 2023)
=========================
Small update

Fixed
-----
- Make HydroMT-Wflow **v0.4.0** conda installable

v0.4.0 (21 November 2023)
=========================
Small overhaul of internal methods and stability fixes. This version works with HydroMT **v0.9.1** onwards.

Changed
-------
- **WflowModel** and **WflowSedimentModel** now rely on `GridModel` from HydroMT
- PCRaster methods are moved to `pcrm` submodule and are deprecated as methods for the **WflowModel** class
- **read_staticgeoms**, **write_staticgeoms** and **staticgeoms** are now deprecated
- Staticgeoms methods are superseded by **read_geoms**, **write_geoms** and **geoms**
- **read_staticmaps**, **write_staticmaps** and **staticmaps** are now deprecated
- Staticmaps methods are superseded by **read_grid**, **write_grid** and **grid**

Fixed
-----
- Mainly stability fixes

v0.3.0 (27 July 2023)
=====================
Various new features and bugfixes in support of Wflow.jl v0.7.1. This version works with HydroMT v0.8.0.

Added
-----
- Support for models in CRS other than 4326. `PR #161 <https://github.com/Deltares/hydromt_wflow/pull/161>`_
- Support for elevation data other than MERIT Hydro in **setup_basemaps**.
- Add options to calculate daily Penman-Monteith potential evaporation using the pyet package. Depending on the available variables, two options are defined ``penman-monteith_tdew`` (inputs: ['temp', 'temp_min', 'temp_max', 'wind_u', 'wind_v', 'temp_dew', 'kin', 'press_msl']) and ``penman-monteith_rh_simple`` (inputs: ['temp', 'temp_min', 'temp_max', 'wind', 'rh', 'kin']).
- Support in toml for dir_input and dir_output options. `PR #140 <https://github.com/Deltares/hydromt_wflow/pull/140>`_
- Add options to calculate daily Penman-Monteith potential evaporation using the pyet package. Depending on the available variables, two options are defined ``penman-monteith_tdew`` (inputs: ['temp', 'temp_min', 'temp_max', 'wind_u', 'wind_v', 'temp_dew', 'kin', 'press_msl']) and ``penman-monteith_rh_simple`` (inputs: ['temp', 'temp_min', 'temp_max', 'wind', 'rh', 'kin']).
- In **setup_reservoirs**: Global Water Watch compatibility for determining reservoir parameters.
- In **setup_reservoirs**: All downloaded reservoir timeseries are saved to root in 1 csv file. Column headers indicate reservoir id.
- **setup_oulets**: Add map/geom of basin outlets (on river or all) and optionally updates outputs in toml file.
- **setup_config_output_timeseries**: add new variable/column to the netcf/csv output section of the toml based on a selected gauge/area map.
- **setup_gauges**: support for snapping based on a user defined max distance and snapping based on upstream area attribute.
- **setup_gauges**: gauges_fn can be both GeoDataFrame or GeoDataset (new) data_type.
- New **setup_floodplains** method, that allows the user the choose either 1D or 2D floodplains. Note: requires pyflwdir v0.5.7. `PR #123 <https://github.com/Deltares/hydromt_wflow/pull/123>`_
- In **setup_lakes**: Add option to prepare rating curve tables for lake Q-V and Q-H curves. Also updated LakeOutFlowFunc and LakeStorFunc accordingly. `PR #158 <https://github.com/Deltares/hydromt_wflow/pull/158>`_
- In **setup_lakes**: Support setting lake parameters from direct value in the lake_fn columns. `PR #158 <https://github.com/Deltares/hydromt_wflow/pull/158>`_
- In **setup_lakes**: Option to prepare controlled lake parameter maxstorage (new in Wflow.jl 0.7.0).
- New workflow **waterbodies.lakeattrs** to prepare lake parameters from lake_fn attribute and rating curve data.
- New **tables** model property including read/write: dictionary of pandas.DataFrame with model tables (e.g. rating curves of lakes, etc.). `PR #158 <https://github.com/Deltares/hydromt_wflow/pull/158>`_
- Removed hardcoded mapping tables, and added those files an additional .yml file, which is by default read when creating a WflowModel. `PR #168 <https://github.com/Deltares/hydromt_wflow/pull/168>`_

Changed
-------
- Default tomls are now using the dir_output option to specify *run_default* folder.
- in **setup_reservoirs**: options 'usehe' and 'priorityjrc' are removed and replaced with 'timeseries_fn'. Options are ['jrc', 'gww']. By default None to use reservoir_fn data directly.
- in **setup_areamap**: name of the added map is based on column name of the vector data (col2raster) instead of name of the vector data file (area_fn). Allows to add several maps from one vector data file.

Fixed
-----
- Bugfix with wrong nodata value in the hydrography method which caused errors for model which where not based on (sub)basins `PR #144 <https://github.com/Deltares/hydromt_wflow/pull/144>`_
- Bugfix with wrong indexing in the river method that could cause memory issues `PR #147 <https://github.com/Deltares/hydromt_wflow/pull/147>`_
- fix error in **setup_reservoirs** when gdf contains no data in np.nanmax calculation for i.e. damheight #35
- write_forcing with time cftime.DatetimeNoLeap #138 by removing slicing forcing if missing (not needed)
- write_forcing automatic adjustment of starttime and endtime based on forcing content
- When clipping a model from a model with multiple forcing files, a single netcdf is made in write_forcing and the * is removed from the filename.
- Remove deprecated basin_shape method `PR #183 <https://github.com/Deltares/hydromt_wflow/pull/183>`_
- Remove FillValue Nan for lat/lon in staticmaps and forcing `PR #183 <https://github.com/Deltares/hydromt_wflow/pull/183>`_
- Fix compatibility with HydroMT v0.8.0, with updated `clip_geom/mask` functionality `PR #189 <https://github.com/Deltares/hydromt_wflow/pull/189>`_

Deprecated
----------
- The **setup_hydrodem** function has been removed, and the functionality are moved to **setup_rivers** and **setup_floodplains**

Documentation
-------------
- New **prepare_ldd** example notebook to demonstrate how to prepare flow directions and other elevation related data.


v0.2.1 (22 November 2022)
=========================
New setup_staticmaps_from_raster method and river smoothing algorithm. Correct some bugs linked to soon
deprecated staticmaps and staticgeoms objects in hydromt core to work with the new 0.6.0 release.

Added
-----
- Parameters for landuse esa_worlcover. `PR #111 <https://github.com/Deltares/hydromt_wflow/pull/111>`_
- New **setup_staticmaps_from_raster** method. `PR #128 <https://github.com/Deltares/hydromt_wflow/issues/111>`_

Changed
-------
- update forcing example with multiple forcing files #122
- New window smoothing algorithm in `setup_rivers` to avoid cells with small river length.
  Set the min_rivlen_ratio argument to a value larger than zero to apply the smoothing.
  Note: requires pyflwdir v0.5.6 `PR #92 <https://github.com/Deltares/hydromt_wflow/pull/92>`_

Fixed
-----
- write_forcing with time of type cftime.DatetimeNoLeap #109
- write_forcing: re-write config in case of multiple forcing files
- read_forcing with multiple files (* key in toml)
- bug in setup_gauges in update mode with crs.is_epsg_code #108
- bug in self.rivers if no staticgeoms and rivmsk is found #113
- bug in wflow_build_sediment.ini template in examples
- wrong defaults in wflow_build.ini template in examples #116
- temporary fix to update staticgeoms basins+rivers in clip_staticmaps (update when moving away from deprecated staticgeoms).
- fix wrong default value for lai_fn in setup_laimaps #119

Deprecated
----------

v0.2.0 (5 August 2022)
======================
We now use rioxarray to read raster data. We recommend reinstalling your hydromt and hydromt_wflow environment including the rioxarray package.
This enables the writing of CF compliant netcdf files for wflow staticmaps.nc and inmaps.nc.
Following an update in xarray, hydromt version should be >= 0.5.0.

Fixed
-----
- correct float32 dtype for all landuse based maps (by changing values in all lookup tables to floats)
- write **CF-compliant** staticmaps.nc and inmaps.nc
- CRS issue when deriving subcatch for user defined gauges in setup_gauges
- update times in config depending on forcing date range availability in **write_forcing** methods #97

Changed
-------
- In the naming of the generated hydrodem map, it is now specified if a D4 or D8 conditioning has been applied for land cells.
- uint8 dtype *wflow_rivers* and *wflow_streamorder* maps
- except for coordinates (incl *x_out* and *y_out*) all variables are saved with at most 32 bit depth
- new dtype and nodata arguments in **setup_constant_pars**
- read boolean PCRaster maps with int type to be consistent with netcdf based maps
- use latest hydromt github version for the test environment files.
- in **setup_glaciers** predicate to intersects glacier data with model region is 'intersects' (the old 'contains' was not used anyway due to a bug in core).
- in **setup_reservoirs** and **setup_lakes** the predicate 'contains' to open data is now officially used after a bugfix in hydromt core (cf #150).

Added
-----
- nodata argument to **setup_areamap** with a default of -1 (was 0 and not user defined).

v0.1.4 (18 February 2022)
=========================

Changed
-------
- **setup_riverwidth** method **deprecated** (will be removed in future versions) in favour of setup_rivers. We suggest to remove the setup_riverwidth component from your ini files.
- **setup_rivers** calculate river width and depth based on the attributes of the new **river_geom_fn** river geometry file. We suggest adding "river_geom_fn = rivers_lin2019_v1" to the setup_rivers component of your ini files.
- In **setup_soilmaps** the interpolation of missing values (interpolate_na function) is executed on the model parameters at the model resolution, rather than on the original raw soilgrids data at higher resolution. This change will generate small differences in the parameter values, but (largely) improve memory usage.
- Possibility to use any dataset and not just the default ones for setup_laimaps, setup_lakes, setup_glaciers. See the documentation for data requirements.

Added
-----
- Possibility to write_forcing in several files based on time frequency (fn_freq argument).
- setup_hydrodem method for hydrological conditioned elevation used with "local-inertial" routing
- workflow.river.river_bathymetry method to derive river width and depth estimates.
  Note that the new river width estimates are different and result in different model results.
- moved basemaps workflows (hydrography and topography) from HydroMT core. Note that HydroMT_Wflow v0.1.3 there should be used together with HydroMT v0.4.4 (not newer!)
- new ID columns for the outlets staticgeoms
- new ``index_col`` attribute to setup_gauges to choose a specific column of gauges_fn as ID for Wflow_gauges

Fixed
-----
- Calculation of lake_b parameter in setup_lakes.
- Add a minimum averaged discharge to lakes to avoid division by zero when computing lake_b.
- When writing several forcing files instead of one, their time_units should be the same to get one Wflow run (time_units option in write_forcing)
- Filter gauges that could not be snapped to river (if snap_to_river is True) in setup_gauges
- Avoid duplicates in the toml csv column for gauges
- Fill missing values in landslope with zeros within the basin mask
- prevent writing a _FillValue on the time coordinate of forcing data


v0.1.3 (4 October 2021)
=======================
This release adds pyflwdir v0.5 compatibility and a data_catalog of the used data to the write_method.

Added
-----

 - write data_catalog with the used data when writing model
 - tests on staticmaps dtype

Changed
-------

- TOML files only contains reservoir/lake/glacier lines when they are setup and present in the model region.

Fixed
-----
 - pyflwdir v0.5 compatibility: changes from stream order bugfix and improved river slope
 - Fixed docs with rtd v1.0
 - Wrong dtype for Wflow_gauges
 - Removed unnecessary glacier/lake/reservoir lines from the TOML, fixes a bug if missing glacier

v0.1.2 (1 September 2021)
=========================
This release implements the new results attributes for Wflow.

Added
-----

- Add results attributes for Wflow and read_results method (including test+example).
- Add `f_` parameter in soilgrids
- Support soilgrids version 2020
- Setup_areamap component to prepare maps of areas of interest to save Wflow outputs at.
- Support Wflow_sediment with vito landuse.
- New utils.py script for low_level Wflow methods.

Changed
-------

- wfow_sbm.toml remove netcdf output.
- Wflow_soil map is now based on soil texture calculated directly from soilgrids data
- test cases change toml and Wflow_soil.map
- Wflow_sbm.toml now includes links to staticmaps of glacier parameters and outstate of glacierstore is added.

Fixed
-----

- Fix f parameter in soilgrids
- Full reading and writing of Wflow filepaths depending on the toml file (including subfolders).
- The Wflow_gauges now contains river outlets only (instead of all outlets).

Documentation
-------------

- Added Wflow_plot_results example.
- Fixed staticmaps_to_mapstack example.

v0.1.1 (21 May 2021)
====================
This release adds more functionality for saving forcing data for Wflow and fixes several bugs for some parameter values and soilgrids workflow.

Added
-----

- Write the forcing with user defined chunking on time (default is 1) and none on the lat/lon dimensions (makes Wflow.jl run much faster).
- Rounding of the forcing data with user defined number of decimals (by default 2).
- Progress bar when writing the forcing file.

Changed
-------

- Remove unused imports.

Fixed
-----

- Fixed a mistake in the computation of the lake_b parameter for Wflow.
- Missing no data values for soilgrids workflows.
- Streamorder reclass function for Manning roughness.
- New behavior of apply_ufunc from an update of xarray for passing attributes (need to specify keep_attrs=True).

Documentation
-------------

- Added changelog.

Tests
-----

- Tests without hydroengine for the reservoirs (too long).

v0.1.0 (28 April 2021)
======================
Initial open source release of HydroMT Wflow plugin, also published on pypi. Noticeable changes are listed below.

Added
-----

- Minimum HydroMT plugin template in the **plugin-boilerplate** branch.
- Default filename for the forcing file created by HydroMT (when the one in config already exists).

Changed
-------

- Implement new get_basin_geometry from HydroMT core.
- Consistent setup functions arguments for data sources ('_fn').
- Rename **hydrom_merit** source to **merit_hydro** (updated version of data-artifacts).

Fixed
-----

- Bugs using the clip functions

Documentation
-------------

- Initial version of the documentation on github-pages.
- **Latest** and **stable** version of the documentation.
- Setup Binder environment.
- Add examples notebooks for the documentation.

Tests
-----

- Initial tests for Wflow and Wflow_sediment.

.. _Keep a Changelog: https://keepachangelog.com/en/1.0.0/
.. _Semantic Versioning: https://semver.org/spec/v2.0.0.html
