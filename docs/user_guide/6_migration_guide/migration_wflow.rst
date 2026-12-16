.. _migration_wflow_v1:

Migrating to Wflow.jl v1
========================

HydroMT-Wflow provides a dedicated CLI command to upgrade existing Wflow.jl models
(from v0.8 to v1.0 and from v1.0 to v1.1) automatically:

.. code-block:: bash

   hydromt_wflow upgrade <model_root> -o <output_dir> [--model-type wflow_sbm] [-i config.yml] [-d data_catalog] [-v]

Where

- ``<model_root>`` is the folder containing your existing model.
- ``<output_dir>`` is the output folder for the upgraded model (must not already exist).
- ``--model-type`` is ``wflow_sbm`` (default) or ``wflow_sediment``.
- ``-i config.yml`` is an optional upgrade configuration file (see below).
- ``-d data_catalog`` specifies a data catalog, required when upgrade steps need to derive missing staticmaps (e.g. sediment v0.8 → v1.0 or missing elevation in v1.0 → v1.1).
- ``-v`` enables verbose logging.

Run ``hydromt_wflow upgrade --help`` for a detailed overview of the command and options.

The command copies your model to the output directory and chains all necessary
upgrade steps up to the latest Wflow.jl version in a single run (e.g. v0.x → v1.0 → v1.1).
Your original model files are never modified.

For a complete overview of Wflow.jl changes across versions, refer to the official
`Wflow.jl changelog <https://deltares.github.io/Wflow.jl/dev/changelog.html>`_.

Migrating to Wflow.jl v1.0.0
----------------------------

The Wflow.jl v1.0 update mostly introduces a new organisation of the model configuration (TOML), renamed or new (for sediment only) parameters and merging of lakes and reservoirs.

Migrating to Wflow.jl v1.1
--------------------------

The Wflow.jl v1.1 update introduces updated slope and subsurface flow variable names, removes ``subsurface_water__specific_yield``, and requires ``land_surface__elevation`` for all model types.

If your existing staticmaps do not contain an elevation layer, pass ``1.0_1.1`` ``setup_basemaps`` options in the upgrade configuration file together with a data catalog (``-d``):

.. code-block:: yaml

   1.0_1.1:
     setup_basemaps:
       hydrography_fn: merit_hydro

Upgrade configuration
---------------------

For SBM models with a default config filename (``wflow_sbm.toml``), no upgrade
configuration file is needed.

If your config file has a non-default name, or if you need to pass options for
specific upgrade steps (e.g. sediment), create a YAML file:

.. code-block:: yaml

   config_filename: wflow_sediment.toml

   0.8_1.0:
     soil_fn: soilgrids

- ``config_filename`` overrides the config filename to look for in the model root.
- Version-keyed sections (e.g. ``0.8_1.0``, ``1.0_1.1``) pass options to the corresponding
  upgrade step and can be combined in the same file when upgrading across multiple versions.

A template for sediment models is available at:
:download:`Wflow-Sediment Upgrade yml </_examples/data/wflow_upgrade/wflow_upgrade_sediment.yml>`

Examples
--------

Upgrade an SBM model:

.. code-block:: bash

   hydromt_wflow upgrade ./my_model -o ./my_model_upgraded -v

Upgrade a sediment model with options:

.. code-block:: bash

   hydromt_wflow upgrade ./my_model -o ./my_model_upgraded --model-type wflow_sediment -i upgrade_config.yml -d artifact_data -v

An example migration workflow notebook is available :ref:`here <example-upgrade_to_wflow_v1>`.
