"""pycosmolike: CosmoLike in Python.

CosmoLike's core as classes, designed on the design page of the code's documentation site, cosmolike-map (the
README gives its address): the families as classes in the package's top-level modules (config, survey, cosmology,
halo, layout, tracers, twopoint, datavector, likelihood, covariance, and model), a forecast's covariance, or a
data vector's model's, in `forecast`, Fisher forecasts in `fisher`, the Cobaya adapter in `cobaya`, their numerics in
`kernels`, the package's own support code in `support` (the NPY tables, the settings, the ownership of the global
structures, and the Numba helpers), and in `_translated` the parts of a translation of the C, in the C's structure,
that the classes run on the paths of the Roman data challenge DC1.

A reader starts with `model.py` (`Model`), which builds a point's model from the configuration and calls the
families; each family's `__init__.py` says which of its files holds which class.

A user imports the main names from the package's top: `from pycosmolike import Config, Model, Likelihood`, for a
forecast's covariance `Covariance`, `covariance_from_forecast`, and `roman_dc1_settings`, and for the covariance of a
data vector's model at any point `covariance_from_model` and `covariance_at`. Each is imported when first
asked for, so that `import pycosmolike` alone imports none of the package's modules, and the settings read from the
environment (`support/settings.py`, `support/accel.py`) are read when a module that needs them is first imported.
"""

import importlib

# The names of the package's top, each with the module that defines it.
_NAMES = {"Config": "config", "Model": "model", "Likelihood": "likelihood", "Covariance": "covariance",
          "covariance_from_forecast": "forecast", "roman_dc1_settings": "forecast",
          "covariance_from_model": "forecast", "covariance_at": "forecast"}
__all__ = list(_NAMES)


def __getattr__(name: str):
    if name not in _NAMES:
        raise AttributeError(f"module 'pycosmolike' has no attribute {name!r}")
    value = getattr(importlib.import_module(f"pycosmolike.{_NAMES[name]}"), name)
    globals()[name] = value
    return value


def __dir__() -> list:
    return sorted(set(globals()) | set(__all__))
