pysteps-nwp-importers
=====================

Pysteps plugin to import a variety of NWP rainfall forecasts. This plugin was created with Cookiecutter and makes the NWP importers findable for the Pysteps importer functionality after installation.


License
=======
* BSD license


Documentation
=============

NWP rainfall forecast importer using pysteps utilities. This plugin currently provides importers for:

* KNMI HARMONIE NWP forecasts
* BoM NWP forecasts
* RMI NWP forecasts
* DWD NWP forecasts


Installation
============

The latest stable version of pysteps_nwp_importers can be installed using
pip by running in a terminal::

    pip install "pysteps-nwp-importers==1.*"

or, using uv_ (faster)::

    uv pip install "pysteps-nwp-importers==1.*"

If you want to install and add the dependency to your current uv_ project (recommended), run::

    uv add "pysteps-nwp-importers==1.*"

The DWD importer also needs pygrib, which is installed with the ``pygrib`` extra::

    uv pip install "pysteps-nwp-importers[pygrib]==1.*"

Test the plugin
===============

This plugin comes with a tester, which can also be used to test whether the plugin is correctly hooked up to pysteps.

The development environment is managed with uv_. In a clone of this repository,
install the plugin with its dependencies and run the tests with::

    uv sync --all-extras
    uv run pytest -v --tb=line

The tests download their data from pysteps-data on the first run.

.. _uv: https://docs.astral.sh/uv/

Credits
=======

This package was created with Cookiecutter_ and the `cookiecutter-pysteps-plugin`_ project template. 
The `cookiecutter-pysteps-plugin`_ template was adapted from the cookiecutter-pypackage_
template.

.. _cookiecutter-pypackage: https://github.com/audreyfeldroy/cookiecutter-pypackage
.. _Cookiecutter: https://github.com/audreyr/cookiecutter
.. _`cookiecutter-pysteps-plugin`: https://github.com/pysteps/cookiecutter-pysteps-plugin
