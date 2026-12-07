"""A forecast's covariance with its survey built as a model.

Functions
---------
covariance_from_forecast : The covariance of a forecast's survey, its `Model` built and moved to the forecast's point.

Notes
-----
This module sits above both `model.py` and `covariance.py` (the design page's package is layered by dependency: a
lower module never imports a higher one), so that the covariance does not import the model it is given.

"""

import os

from pycosmolike.covariance import Covariance, gaussian_model
from pycosmolike.model import Model


def covariance_from_forecast(settings: dict, project: str) -> Covariance:
    """The covariance of the forecast's survey, its model built and moved to the forecast's cosmology (CAMB's tables,
    refined in log k) and nuisance (the linear biases; the Gaussian model's alignment amplitudes).

    Parameters
    ----------
    settings : dict
        The resolved settings of the core's covariance layer (`Covariance.settings`).
    project : str
        The folder the settings' file names are relative to.

    Returns
    -------
    Covariance
        With its `model` and its CAMB `tables`; `compute` gives the parts.

    Notes
    -----
    The forecast's model is set up in CosmoLike's global structures, so it supersedes the process's active `Model`
    (one active `Model` per process; README, The object-oriented package): that model's next `update` or
    `compute_data_vector` raises until its `activate` sets it up again.
    `Covariance.compute` re-activates the forecast's model in the same way if another took the globals meanwhile.

    Outside the mapped code, it replaces the covariance runner's `initialize_forecast`.
    """
    cfg = Covariance.config_from_forecast(settings, project)
    for f in (cfg.survey.lens_nz_file, cfg.survey.source_nz_file):
        if not os.path.isfile(f):
            raise FileNotFoundError(f"forecast needs redshift file {f}")
    c = settings["cosmology"]
    tables = Covariance.camb_tables(settings)
    model = Model.from_config(cfg)
    nsource = len(settings["source_density_arcmin2"])
    gaussian = gaussian_model(gaussian=settings.get("gaussian", Covariance.GAUSSIAN_DEFAULT), nsource=nsource)
    p = Covariance.FORECAST_PREFIX
    params = {f"{p}B1_{i+1}": float(b) for i, b in enumerate(settings["bias"])}
    for name, key in (("A1", "A1_"), ("A2", "A2_"), ("B_TA", "BTA_")):
        params.update({f"{p}{key}{i+1}": float(v) for i, v in enumerate(gaussian[name])})
    model.update(params, dict(tables, omegam=c["omegam"], omegab=c["omegab"], H0=c["H0"]))
    cov = Covariance(settings, project, model)
    cov.tables = tables
    return cov
