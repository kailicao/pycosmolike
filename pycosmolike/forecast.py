"""A forecast's covariance with its survey built as a model.

Functions
---------
covariance_from_forecast : The covariance of a forecast's survey, its `Model` built and moved to the forecast's point.
roman_real_configuration : The Roman real-space project's forecast configuration.
roman_dc1_settings : The covariance settings of the Roman data challenge DC1's real-space survey.

Notes
-----
This module sits above both `model.py` and `covariance.py` (the design page's package is layered by dependency: a
lower module never imports a higher one), so that the covariance does not import the model it is given.

"""

import os

import numpy as np

from pycosmolike.covariance import Covariance, gaussian_model
from pycosmolike.covariance.accuracy import covariance_accuracy, halo_mass_edges
from pycosmolike.model import Model

# A coarse accuracy for a quick covariance (the tests' COV_LOW): the core's accuracy controls it overrides.
LOW_ACCURACY = dict(ell_max=4096, mask_ell_max=4096, ng_ell_intervals=31, power_accuracyboost=1, nonlimber_lmax=100)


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
    (one active `Model` per process; README, The classes): that model's next `update` or
    `compute_data_vector` raises until its `activate` sets it up again.
    `Covariance.compute` re-activates the forecast's model in the same way if another took the globals meanwhile.

    Outside the mapped code, it corresponds to the covariance runner's `initialize_forecast`.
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


def roman_dc1_settings(params: dict, low: bool = False) -> dict:
    """The covariance settings of the Roman data challenge DC1's real-space survey: the Roman real-space project's
    forecast configuration, with the challenge's survey (its n(z) for lenses and sources, 41.3 galaxies per arcmin^2
    split equally over 8 bins of each, shape noise 0.26 per component), the linear biases of a parameter point, and
    its cosmology with massless neutrinos (the forecast requires them).

    Parameters
    ----------
    params : dict
        A parameter point: `omegam`, `omegab`, `H0`, `ns`, `As_1e9`, and `roman_B1_1` to `roman_B1_8`.
    low : bool, default: False
        The coarse accuracy `LOW_ACCURACY` in place of the configuration's own.

    Returns
    -------
    dict
        The resolved settings for `Covariance` and `covariance_from_forecast`; the n(z) file is
        `dc1_real/challenge1.nz` in the folder given to them.

    Notes
    -----
    It corresponds to `configuration` of cocoa_roman_real's
    `covariance/roman_real_covariance.py` (here `roman_real_configuration`), with the challenge's survey set over it.
    """
    s = roman_real_configuration(**(LOW_ACCURACY if low else {}))
    s["cosmology"].update(omegam=params["omegam"], omegab=params["omegab"], H0=params["H0"], ns=params["ns"],
                          As_1e9=params["As_1e9"], mnu=0.0)
    s["lens_file"] = s["source_file"] = "dc1_real/challenge1.nz"
    s["lens_density_arcmin2"] = [41.3/8]*8
    s["source_density_arcmin2"] = [41.3/8]*8
    s["sigma_e_component"] = [0.26]*8
    s["bias"] = [params[f"roman_B1_{i+1}"] for i in range(8)]
    return s


# The Roman real-space project's base accuracy of the covariance (cocoa_roman_real's `covariance/default.yaml`).
ROMAN_REAL_ACCURACY = dict(accuracy_boost=1, ell_max=100000, mask_ell_max=32768, ng_ell_intervals=127,
                           non_gaussian_accuracyboost=1, window_accuracyboost=1, core_accuracyboost=1,
                           power_accuracyboost=8, response_step=0.00005, integration_accuracy=0, nonlimber_lmax=1000,
                           nonlimber_accuracyboost=2)


def roman_real_configuration(accuracy_boost: int = None, gaussian: dict = None, **accuracy_overrides) -> dict:
    """The Roman real-space project's forecast configuration: its survey, cosmology, and accuracy, resolved.

    Parameters
    ----------
    accuracy_boost : int, optional
        1, 2, 4, or 8 refines the base accuracy (`ROMAN_REAL_ACCURACY`); by default, its own (1).
    gaussian : dict, optional
        The Gaussian part's non-Limber and alignment model (`gaussian_model`).
    **accuracy_overrides
        Controls of `covariance_accuracy` in place of the base's.

    Returns
    -------
    dict
        The resolved settings: the cosmology of the one CAMB run (massless neutrinos), the n(z) files (the project's
        `data/example1.nz`), the excluded GGL pairs, the Fourier bands, the halo-mass panels, the survey (2415 square
        degrees, 41.3 galaxies per arcmin^2 in each catalog split equally over 8 bins, shape noise 0.30 per component,
        the project's linear biases), the angular bins and radial panels, the resolved accuracy, and the Gaussian
        model.

    Notes
    -----
    It corresponds to `configuration` of cocoa_roman_real's
    `covariance/roman_real_covariance.py`, which reads its base accuracy from `covariance/default.yaml`; the values
    are the same, bit for bit (tests/roman_configuration.py).
    """
    base = dict(ROMAN_REAL_ACCURACY)
    base.update(accuracy_overrides)
    if accuracy_boost is not None:
        base["accuracy_boost"] = accuracy_boost
    numerical = covariance_accuracy(**base)
    # 16 rounded log-spaced edges: 15 Fourier bands from l = 30 to 4000, band i the integers band_first[i] to
    # band_last[i].
    band_edges = np.rint(np.geomspace(30, 4001, 16)).astype(np.int32)
    settings = {
        "cosmology": {
            "omegam": 0.3,
            "omegab": 0.04,
            "H0": 67.32,
            "ns": 0.96605,
            "As_1e9": 2.1,
            "w": -1.0,
            "w0pwa": -1.0,
            "mnu": 0.0,
            "AccuracyBoost": 1.0,
            "CLAccuracyBoost": 1.0,
            "CAMBAccuracyBoost": 1.0,
            "kmax": 20.0,
            "k_per_logint": 20,
            "non_linear_emul": 2,
            "lens_potential_accuracy": 1.0,
            "halofit_version": "takahashi",
        },
        "lens_file": "data/example1.nz",
        "source_file": "data/example1.nz",
        "photoz_interpolation": 0,
        "photoz_zmid": 0,
        "excluded_gammat": [[6, 0], [7, 0], [7, 1]],
        "band_first": band_edges[:-1],
        "band_last": band_edges[1:]-1,
        "lnm_edges": halo_mass_edges(),
        "area_deg2": 2415.0,
        "lens_density_arcmin2": [41.3/8]*8,
        "source_density_arcmin2": [41.3/8]*8,
        "sigma_e_component": [0.30]*8,
        "bias": [1.18, 1.40, 1.55, 1.71, 1.90, 2.15, 2.52, 2.44],
        "theta_edges_arcmin": np.geomspace(start=2.5, stop=250.0, num=16),
        "a_edges": 1.0/(1.0+np.array([4.0, 2., 1.5, 1., .7, .4, .2, 1.e-5])),
    }
    settings.update(numerical)
    settings["gaussian"] = gaussian_model(gaussian=gaussian, nsource=len(settings["source_density_arcmin2"]))
    return settings
