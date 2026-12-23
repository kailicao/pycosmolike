"""A forecast's covariance with its survey built as a model.

Classes
-------
SupportError : A point refused because it moves a bin's n(z) to z = 0.

Functions
---------
covariance_from_forecast : The covariance of a forecast's survey, its `Model` built and moved to the forecast's point.
covariance_from_model : The covariance of a data vector's model: the same configuration, at the same point.
covariance_at : The same covariance moved to another point, its point-independent stages kept.
settings_from_model : The covariance settings of a data vector's model, with a survey's area, densities, and noise.
model_differences : Where the covariance follows the data vector's model, and where it differs.
roman_real_configuration : The Roman real-space project's forecast configuration.
roman_dc1_settings : The covariance settings of the Roman data challenge DC1's real-space survey.
resolve_choices : The model's choices with a named set and the changes given over it.

Notes
-----
This module sits above both `model.py` and `covariance.py` (the design page's package is layered by dependency: a
lower module never imports a higher one), so that the covariance does not import the model it is given.

Two ways to a covariance. `covariance_from_forecast` is the C's: the covariance layer's own survey and model choices
(constant alignments per bin with `IA_redshift_evolution` 2, off by default; Limber galaxy-galaxy lensing; linear
bias; no photo-z shifts or shear calibration; its own CAMB run). `covariance_from_model` builds the covariance from
the data vector's `Config` and parameters (one model for both, Dec 16, 2026): the n(z),
photo-z shifts, linear biases, alignments (their model and redshift dependence), shear calibration, and cosmology are
the data vector's, and where the covariance differs from the vector's model (its non-Gaussian parts' Limber
projections and linear bias, and every choice of `MODEL_CHOICES` left off, among them RSD, magnification, and the
alignments of the non-Gaussian parts) is listed by `model_differences`, each choice a setting, so that either way, and
each choice on its own, can be measured.

"""

import copy
import os

import numpy as np

from pycosmolike.covariance import Covariance, gaussian_model
from pycosmolike.covariance.covariance import refine_power_tables
from pycosmolike.covariance.accuracy import covariance_accuracy, halo_mass_edges
from pycosmolike.layout import band_centers, band_limits
from pycosmolike.model import Model

# A coarse accuracy for a quick covariance (the tests' COV_LOW): the core's accuracy controls it overrides.
LOW_ACCURACY = dict(ell_max=4096, mask_ell_max=4096, ng_ell_intervals=31, power_accuracyboost=1, nonlimber_lmax=100)
# Between it and full accuracy (low="middle"), by the space: in real space, the multipoles to the full ell_max, whose
# cut makes nearly all of the coarse accuracy's error, with the Gaussian sums on nodes; the bands of Fourier space need
# more intervals of the non-Gaussian parts instead.
GAUSSIAN_NODES = {"exact_lmax": 300, "per_decade": 400}
MIDDLE_ACCURACY = {
    "real": dict(mask_ell_max=4096, ng_ell_intervals=63, power_accuracyboost=1, nonlimber_lmax=100),
    "fourier": dict(mask_ell_max=4096, ng_ell_intervals=95, power_accuracyboost=1, nonlimber_lmax=300)}


def _named_accuracy(low: "bool | str", space: str = "real") -> dict:
    if isinstance(low, str) and low != "middle":
        raise ValueError(f"low: {low!r} (False, True, or 'middle')")
    return dict(MIDDLE_ACCURACY[space] if isinstance(low, str) else LOW_ACCURACY if low else {})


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
    (one active `Model` per process; docs/status.md, Several models in one process): that model's next
    `update` or `compute_data_vector` raises until its `activate` sets it up again.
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


# The covariance's choices under one model (`covariance_from_model`), each "model" to follow the data vector's
# configuration where the covariance layer can: "ia" ("model", or a Gaussian model as `gaussian_model` takes it, such
# as {"ia": "none"}, the forecast's default), "nonlimber" ("model": the Gaussian part's non-Limber spectra when the
# data vector's galaxy-galaxy lensing or clustering is non-Limber; or True, False), "shear_calibration" (True: the
# data vector's m on the sources' signal), and "tables" ("model": the provider's tables the data vector was given,
# refined in log k as the covariance's accuracy says; "forecast": the covariance's own CAMB run of the point's
# cosmology, as `covariance_from_forecast` makes it), "rsd" ("model": RSD in the Gaussian part's clustering when the
# data vector has it; or True, False), and "neutrinos" (None: massive neutrinos refused, as the C refuses them; "cb":
# the super-sample and connected parts from the cold matter's halo model, `Covariance._matter_tables`), and
# "galaxies" ("bias", the default: the covariance's linear biases, also under an HOD; "model": the data vector's HOD
# where it has one, the Gaussian part's galaxy spectra and the other parts' large-scale bias, a prototype described
# under `Covariance.compute`; "hod": the same, refused without an HOD); "hod_connected" ("bias", the default: the
# connected part's galaxies are the HOD's large-scale biases times matter; "one_halo": its one-halo term the HOD's own,
# `pycosmolike/covariance/hod_trispectrum.py`, with the HOD's galaxies only); "lens_noise" ("survey", the default:
# the survey's lens densities; "hod": each lens bin's shot noise from the HOD's own density, with the HOD's galaxies
# only, `Covariance._hod_lens_noise`); "spectra" ("own", the default: the
# Gaussian part's spectra by the covariance layer's own integrals; "model": the data vector's own, as its sums read
# them, for every pair it computes, the others the layer's own: `Covariance._model_spectra`); "fourier_bands"
# ("model", the default: the vector's `layout.fourier_bands`; "averages": the bands as the C's covariance has them,
# (2l + 1)-weighted averages; "centers": each band's spectra held at its center, `Covariance.band_centers_hold`);
# "magnification" (None: a nonzero BMAG refused, as the C refuses it; "model": the lenses' magnification in every
# part); "alignments" ("none", the default: the super-sample and connected parts without alignments; "linear": with
# the linear alignment window, NLA or TATT's A1; "tatt": A2 and B_TA too, at tree
# level); "nonlinear_bias" (None;
# "tree_level": b2 and bs2 in the super-sample and connected parts, `covariance/nonlinear.py`); and "feedback"
# (None: the connected part's trispectrum without
# baryons; "suppress": the tables' suppression S(k, z) on it, for tables from a `FeedbackProvider`). These three
# are described under `Covariance.compute`. "nz_at_zero": a point whose photo-z shift or stretch moves a bin's galaxies
# to z = 0 is refused ("refuse", the default, as the C) or computed ("keep", for a prior wide enough to reach it).
# "tidal" (None; "tree_level": the super-sample part's response to the long mode's tidal field) and "long_mode" (its
# variance: "footprint", the default, from the footprint's angular power; "flat_sky" or "full_sky") are described
# under `Covariance.compute`, as are "response" ("halo", the default; "tree_level", "tree_level_today"), "survey_mean"
# ("projected"; "local"), "connected" ("halo"; "none"), and "super_sample" ("moves"; "response_held": the shells'
# responses of the first point computed kept at the others).
MODEL_CHOICES = {"ia": "model", "nonlimber": "model", "rsd": "model", "shear_calibration": True, "tables": "model",
                 "neutrinos": None, "galaxies": "bias", "hod_connected": "bias", "lens_noise": "survey",
                 "spectra": "own", "fourier_bands": "model", "magnification": None, "alignments": "none",
                 "feedback": None, "nz_at_zero": "refuse", "tidal": None, "long_mode": "footprint",
                 "response": "halo", "survey_mean": "projected", "connected": "halo",
                 "super_sample": "moves", "sky": "model",
                 "nonlinear_bias": None}

# Named sets of choices, given as `choices="<name>"` or, with changes, `choices={"set": "<name>", ...}`. "cosmolike":
# the choices of the C's own covariance layer, whatever the data vector has (no alignments, non-Limber spectra, no RSD,
# no calibration, bands averaged). "cosmocov": those of CosmoCov (github.com/CosmoLike/CosmoCov), which made the
# challenge's covariance files, whose non-Gaussian column holds the super-sample part alone (docs/checks/covariance.md).
CHOICE_SETS = {
    "cosmolike": {"ia": {"ia": "none"}, "nonlimber": True, "rsd": False, "shear_calibration": False, "sky": "curved",
                  "fourier_bands": "averages"},
    "cosmocov": {"ia": {"ia": "none"}, "nonlimber": False, "rsd": False, "shear_calibration": False, "sky": "curved",
                 "fourier_bands": "averages", "response": "tree_level_today", "survey_mean": "local",
                 "long_mode": "flat_sky", "connected": "none"}}


def resolve_choices(choices: "dict | str" = None) -> dict:
    """`MODEL_CHOICES` with a named set (`CHOICE_SETS`) and the changes given over it; an unknown name is refused."""
    given = {"set": choices} if isinstance(choices, str) else dict(choices or {})
    name = given.pop("set", None)
    if name is not None and name not in CHOICE_SETS:
        raise ValueError(f"covariance_from_model: unknown set of choices {name!r} (known: {sorted(CHOICE_SETS)})")
    unknown = set(given) - set(MODEL_CHOICES)
    if unknown:
        raise ValueError(f"covariance_from_model: unknown choices {sorted(unknown)} (known: {sorted(MODEL_CHOICES)})")
    return {**copy.deepcopy(MODEL_CHOICES), **copy.deepcopy(CHOICE_SETS.get(name, {})), **given}


# The survey of the Roman data challenge DC1, which the data vector's configuration does not hold: its area, its
# densities (41.3 galaxies per arcmin^2 in each catalog, split equally over 8 bins), and its shape noise per component.
DC1_SURVEY = {"area_deg2": 2415.0, "lens_density_arcmin2": [41.3/8]*8, "source_density_arcmin2": [41.3/8]*8,
              "sigma_e_component": [0.26]*8}


# The summed neutrino mass over omega_nu h^2, in eV, by the challenge's conversion (EXAMPLE_MCMC.yaml's omegach2),
# which is within 5e-4 of CAMB's own: for the record, and to tell a mass from none.
NU_EV = 94.0708/(3.046/3)**0.75


def _point_cosmology(params: dict, tables: dict = None) -> dict:
    """A point's cosmology for the covariance's settings: from `params`, or where they lack omegam, omegab, or H0 (a
    sampler that gives the likelihood its nuisance parameters alone), from the tables. `ns` and `As_1e9`, which only
    the covariance's own CAMB run reads, are None where `params` lack them; so are `w` and `w0pwa` where the cosmology
    is the tables', which do not hold them."""
    out = {}
    for name in ("omegam", "omegab", "H0"):
        if name not in params and (tables is None or name not in tables):
            raise ValueError(f"the covariance's point has no {name}, in its parameters or its tables")
        out[name] = params[name] if name in params else float(tables[name])
    if "omegam" not in params and "w" not in params:
        w = w0pwa = None
    else:
        w = float(params.get("w", -1.0))  # As `likelihood_tables` reads them.
        w0pwa = w + float(params.get("wa", 0.0))
    return dict(out, ns=params.get("ns"), As_1e9=params.get("As_1e9"), mnu=float(params.get("mnu", 0.0)), w=w,
                w0pwa=w0pwa)


def settings_from_model(model: Model, params: dict = None, survey: dict = None, low: "bool | str" = False,
                        accuracy_boost: int = None, gaussian: dict = None, tables: dict = None,
                        **accuracy_overrides) -> dict:
    """The covariance settings of a data vector's model: the Roman real-space project's accuracy, with the model's
    n(z) files and conventions, angular bins, Fourier bands, excluded lens-source pairs, linear biases, and cosmology,
    and a survey's area, densities, and shape noise.

    Parameters
    ----------
    model : Model
        The data vector's model, moved to a point (`Model.update`).
    params : dict, optional
        The point's parameters, the cosmology among them (`omegam`, `omegab`, `H0`, `ns`, `As_1e9`, and optionally
        `mnu`, `w`, `wa`); by default the model's last `update`'s.
    survey : dict, optional
        `area_deg2` (a number), and `lens_density_arcmin2`, `source_density_arcmin2`, and `sigma_e_component` (one
        value per bin each), all four; by default `DC1_SURVEY`, from which a change starts:
        `dict(DC1_SURVEY, area_deg2=1000.0)`.
    low : bool or "middle", default: False
        The coarse accuracy `LOW_ACCURACY`, or `MIDDLE_ACCURACY`, in place of the configuration's own.
    accuracy_boost, gaussian, **accuracy_overrides
        As `roman_real_configuration` takes them.
    tables : dict, optional
        The provider's tables, read for `omegam`, `omegab`, and `H0` where the parameters lack them.

    Returns
    -------
    dict
        The resolved settings for `Covariance`; file names absolute (the model's).

    Notes
    -----
    The angular bins are the data vector's (`layout.n_theta` log-spaced bins from `theta_min_arcmin` to
    `theta_max_arcmin`), and the Fourier bands its `n_cl` log-spaced bands from `l_min` to `l_max`, rounded to
    integers as the forecast rounds them. The bands' averages or centers follow the data vector's
    `layout.fourier_bands`.
    """
    if params is None:
        if model._last is None:
            raise ValueError("settings_from_model: the model has no point yet (call model.update first)")
        params = model._last[0]
    overrides = _named_accuracy(low, model.layout.space)
    overrides.update(accuracy_overrides)
    s = roman_real_configuration(accuracy_boost=accuracy_boost, gaussian=gaussian, **overrides)
    cfg = model.cfg
    lay, sv = cfg.layout, cfg.survey
    nlens, nsource = int(sv.lens_ntomo), int(sv.source_ntomo)
    s["lens_file"], s["source_file"] = sv.lens_nz_file, sv.source_nz_file
    s["photoz_interpolation"] = int(sv.photoz_interpolation_type)
    s["photoz_zmid"] = int(sv.photoz_zmid_convention)
    s["excluded_gammat"] = [list(map(int, p)) for p in lay.ggl_exclude]
    s["theta_edges_arcmin"] = np.geomspace(float(lay.theta_min_arcmin), float(lay.theta_max_arcmin),
                                           int(lay.n_theta)+1)
    s["band_first"], s["band_last"] = band_limits(lay.l_min, lay.l_max, lay.n_cl)
    s["band_centers"] = band_centers(lay.l_min, lay.l_max, lay.n_cl)
    s["sky"] = str(lay.sky)
    s["fourier_bands"] = str(lay.fourier_bands)  # The vector's; `covariance_from_model`'s choice may change it.
    survey = dict(DC1_SURVEY if survey is None else survey)
    if set(survey) != set(DC1_SURVEY) or any(np.ndim(survey[key]) != 1 for key in DC1_SURVEY if key != "area_deg2"):
        raise ValueError(f"settings_from_model: the survey takes the keys {sorted(DC1_SURVEY)}, the area a number and "
                         "the others one value per bin; start from dict(pycosmolike.forecast.DC1_SURVEY, "
                         "area_deg2=...)")
    for key in DC1_SURVEY:
        s[key] = copy.deepcopy(survey[key])
    if len(s["lens_density_arcmin2"]) != nlens or not (len(s["source_density_arcmin2"]) == nsource
                                                       == len(s["sigma_e_component"])):
        raise ValueError(f"settings_from_model: the survey's densities and shape noise need {nlens} lens and "
                         f"{nsource} source bins")
    if np.ndim(s["area_deg2"]) != 0 or not 0 < float(s["area_deg2"])*(np.pi/180.0)**2 <= 4*np.pi:
        raise ValueError(f"settings_from_model: area_deg2 is a number up to the whole sky's, not {s['area_deg2']!r}")
    prefix = cfg.tracers.param_prefix
    s["bias"] = [float(params.get(f"{prefix}B1_{i+1}", 1.0)) for i in range(nlens)]
    s["cosmology"].update(_point_cosmology(params, tables))
    if low == "middle" and lay.space == "real":
        s["gaussian_nodes"] = dict(GAUSSIAN_NODES)
    s["gaussian"] = gaussian_model(gaussian=gaussian, nsource=nsource)
    return s


def model_differences(model: Model, settings: dict, params: dict = None, feedback: bool = False) -> list:
    """Where the covariance follows the data vector's model, and where it differs, part by part.

    Parameters
    ----------
    model : Model
        The data vector's model (its configuration is read; its point gives the parameters by default).
    settings : dict
        The covariance's resolved settings (`settings_from_model`, with `covariance_from_model`'s choices applied).
    params : dict, optional
        The point's parameters; by default the model's last `update`'s.
    feedback : bool, default: False
        Whether the data vector's tables hold a baryonic suppression (a `FeedbackProvider`'s).

    Returns
    -------
    list of dict
        One entry per aspect: `aspect`, `data_vector` (what the data vector does), `covariance` (what the
        covariance does), and `status`: "follows", "differs" (the covariance computes without it), or "refused" (the
        covariance stops on it).
    """
    from pycosmolike._translated.cosmolike import IA
    if params is None:
        params = model._last[0] if model._last is not None else {}
    cfg = model.cfg
    tr, tp = cfg.tracers, cfg.twopoint
    prefix = tr.param_prefix
    g = settings.get("gaussian", Covariance.GAUSSIAN_DEFAULT)
    nlens, nsource = int(cfg.survey.lens_ntomo), int(cfg.survey.source_ntomo)

    def nonzero(name, n):
        return any(float(params.get(f"{prefix}{name}{i+1}", 0.0)) != 0.0 for i in range(n))

    out = []

    def add(aspect, dv, cv, status):
        out.append({"aspect": aspect, "data_vector": dv, "covariance": cv, "status": status})

    add("n(z) and photo-z shifts", "the configuration's files, shifted by the point's DZ",
        "the same (the model's readers)", "follows")
    add("linear bias", "b1 per lens bin", "the same (the model's b1)", "follows")
    nonlinear = nonzero("B2_", nlens) or nonzero("B3NL_", nlens) or nonzero("BK_", nlens)
    add("nonlinear bias", "b2, bs2, b3, bK" + (" (nonzero at this point)" if nonlinear else " (zero at this point)"),
        "b2 and bs2 in the super-sample and connected parts, at tree level; the Gaussian part's galaxies linear unless "
        "the spectra are the vector's" if settings.get("nonlinear_bias") else "linear bias only",
        "differs" if nonlinear else "follows")
    bmag = nonzero("BMAG_", nlens)
    if bmag and settings.get("magnification") == "model" and (cfg.accuracy.nonlimber_magnification == "nz_range"
                                                              and tp.adopt_limber_gg == 0):
        add("magnification", "b_mag (nonzero), in w's non-Limber sums within each bin's n(z) alone "
            "(accuracy.nonlimber_magnification nz_range)", "b_mag, everywhere in front of the lenses", "differs")
    elif bmag and settings.get("magnification") == "model":
        add("magnification", "b_mag (nonzero)", "the same, in every part", "follows")
    else:
        add("magnification", "b_mag" + (" (nonzero)" if bmag else " (zero)"), "zero only (the survey assembly stops; "
            "the option magnification: model computes it)", "refused" if bmag else "follows")
    # Every source bin's amplitudes (the per-bin evolutions use them all; the power law, the first two).
    ia_on = tr.IA_redshift_evolution != IA.NO_IA and (nonzero("A1_", nsource) or nonzero("A2_", nsource)
                                                      or nonzero("BTA_", nsource))
    ia_name = "TATT" if tr.IA_model == IA.IA_MODEL_TATT else "NLA"
    # Given amplitudes (the choice `ia`, a dict) are in the covariance whatever the vector's are.
    given_ia = g["ia"] not in ("none", "model") and any(np.any(np.asarray(g.get(name, 0.0), dtype=float) != 0.0)
                                                        for name in ("A1", "A2", "B_TA"))
    if g["ia"] == "model":
        add("alignments, Gaussian part", f"{ia_name}, IA_redshift_evolution {tr.IA_redshift_evolution}",
            "the same (the model's)", "follows")
    else:
        add("alignments, Gaussian part", f"{ia_name}, IA_redshift_evolution {tr.IA_redshift_evolution}"
            + ("" if ia_on else " (zero at this point)"),
            f"{g['ia']}, constant per bin (IA_redshift_evolution 2)",
            "differs" if ia_on or given_ia else "follows")
    linear_ia = settings.get("alignments", "none") != "none"
    second_ia = settings.get("alignments") == "tatt"
    add("alignments, super-sample and connected parts", ia_name + ("" if ia_on else " (zero at this point)"),
        ("the linear alignment window" + (" of the given amplitudes" if g["ia"] != "model" else "")
         + ("" if ia_name == "NLA" else ", with A2 and B_TA at tree level" if second_ia
            else ", without A2 and B_TA")) if linear_ia
        else "none (the layer's zero-alignment model)",
        "follows" if not (ia_on or (linear_ia and given_ia)) or (linear_ia and g["ia"] == "model"
                                                                 and (ia_name == "NLA" or second_ia))
        else "differs")
    if tr.include_halo_IA or (tr.include_HOD_GX and g.get("galaxies", "bias") != "hod"):
        add("halo-model tracers", "halo-model alignments or an HOD", "neither", "differs")
    elif tr.include_HOD_GX:
        one_halo = g.get("hod_connected", "bias") == "one_halo"
        add("halo-model tracers", "an HOD", "the HOD in the Gaussian part's galaxy spectra; its large-scale bias in "
            "the super-sample part and in the connected part's " + ("two- to four-halo terms, its one-halo term the "
            "HOD's own" if one_halo else "terms") + " (a prototype)", "follows")
        own_noise = g.get("lens_noise", "survey") == "hod"
        add("lens shot noise", "the HOD's galaxy density (its occupation)", "the HOD's own density" if own_noise
            else "the survey's densities (consistent only for an HOD fitted to them)",
            "follows" if own_noise else "differs")
    nonlimber_dv = tp.adopt_limber_gs == 0 or tp.adopt_limber_gg == 0
    add("non-Limber, Gaussian part",
        f"galaxy-galaxy lensing {'non-Limber' if tp.adopt_limber_gs == 0 else 'Limber'}, clustering "
        f"{'non-Limber' if tp.adopt_limber_gg == 0 else 'Limber'}",
        f"{'every pair non-Limber' if g['nonlimber'] else 'Limber'} up to l = {settings.get('nonlimber_lmax')}",
        "follows" if g["nonlimber"] == nonlimber_dv else "differs")
    add("non-Limber, super-sample and connected parts", "as above", "Limber", "differs" if nonlimber_dv else "follows")
    if g.get("spectra") == "model":
        add("spectra, Gaussian part (the choice spectra model)", "the vector's own, with what it puts in them",
            "the vector's own for every pair it computes below its lmax (alignments, non-Limber parts, and RSD as "
            "the vector's, whatever the entries above and below say of the Gaussian part); the covariance's own for "
            "cross-bin clustering, the excluded lens-source pairs, and above", "follows")
    rsd_dv = int(getattr(tr, "include_RSD_GG", 1)) == 1 and int(getattr(tr, "include_HOD_GX", 0)) == 0
    if not rsd_dv:
        add("RSD", "none (tracers.include_RSD_GG 0, or the HOD)", "none" if not g.get("rsd") else "Kaiser term",
            "follows" if not g.get("rsd") else "differs")
    else:
        dv = "in clustering, " + ("exact below the non-Limber cutoff, Limber W_RSD above" if tp.adopt_limber_gg == 0
                                  else "Limber W_RSD")
        if not g.get("rsd"):
            cv = "none"
        elif g["nonlimber"]:
            cv = f"exact Kaiser term up to l = {settings.get('nonlimber_lmax')}, Limber W_RSD above"
        else:
            cv = "Limber W_RSD"
        add("RSD, Gaussian part", dv, cv, "follows" if g.get("rsd") else "differs")
        add("RSD, super-sample and connected parts", "as above", "none", "differs")
    if str(cfg.layout.space) == "real" and nonzero("PM", nlens):
        add("point mass", "in galaxy-galaxy lensing (nonzero at this point)", "none", "differs")
    m_on = nonzero("M", nsource)
    calibrated = settings.get("shear_calibration_m") is not None
    add("shear calibration", "(1 + m_i)(1 + m_j) on the signal" + ("" if m_on else " (zero at this point)"),
        "the same, on the sources' signal" if calibrated else "none",
        "follows" if calibrated or not m_on else "differs")
    mnu = float(settings["cosmology"].get("mnu", 0.0))
    if mnu == 0.0:
        add("massive neutrinos", f"mnu = {params.get('mnu', 'the provider')}", "massless", "follows")
    elif settings.get("neutrinos") != "cb":
        add("massive neutrinos", f"mnu = {mnu}", "massless only (the halo model stops; the option neutrinos: cb "
            "computes them)", "refused")
    else:
        add("massive neutrinos, Gaussian part", f"mnu = {mnu}", "the same tables", "follows")
        add("massive neutrinos, super-sample and connected parts", f"mnu = {mnu}",
            "the cold matter's halo model on P_cb, neutrinos smooth below the shells' scales (f_cb^4 T_cb, the "
            "response through P_mm; an approximation the C does not make)", "differs")
    if str(cfg.layout.space) == "fourier":
        dv_bands, cov_bands = str(cfg.layout.fourier_bands), settings.get("fourier_bands", "averages")
        add("Fourier bands", f"{dv_bands} (layout.fourier_bands)",
            "the Gaussian part and the super-sample part's mean signal held at the bands' centers (the center "
            "form), the super-sample response and the connected part band averages" if cov_bands == "centers"
            else "(2l + 1)-weighted band averages, as the C's", "follows" if dv_bands == cov_bands else "differs")
    elif str(cfg.layout.angular_bins) != "averages" or str(cfg.layout.sky) != settings.get("sky", "curved"):
        add("angular bins", f"{cfg.layout.angular_bins}, {cfg.layout.sky} sky (layout.angular_bins, layout.sky)",
            f"averages, {settings.get('sky', 'curved')} sky (a bin's measured correlation is an average)", "differs")
    if feedback:
        add("baryonic feedback, connected part", "the suppressed nonlinear power",
            "the trispectrum times S(k1) S(k2)" if settings.get("feedback") is not None
            else "the trispectrum without baryons (the super-sample part follows the suppressed power)",
            "follows" if settings.get("feedback") is not None else "differs")
    add("power spectra", "the provider's tables",
        "the same, refined in log k" if settings.get("tables") == "model" else "the covariance's own CAMB run",
        "follows" if settings.get("tables") == "model" else "differs")
    return out


def covariance_from_model(model: Model, params: dict = None, tables: dict = None, survey: dict = None,
                          choices: dict = None, low: "bool | str" = False, strict: bool = False,
                          **accuracy_overrides) -> Covariance:
    """The covariance of a data vector's model: a `Model` of the same configuration, moved to the same point (the
    same parameters and the same provider's tables), as the covariance's survey.

    Parameters
    ----------
    model : Model
        The data vector's model, moved to a point (`Model.update`); it is not changed, but the covariance's model
        supersedes it in CosmoLike's globals (call `model.activate()` before its next `update`).
    params : dict, optional
        The point's parameters (cosmology and nuisance); by default the model's last `update`'s.
    tables : dict, optional
        The provider's tables (`likelihood_tables`'s, say); by default the model's last `update`'s.
    survey : dict, optional
        The survey's area, densities, and shape noise (`settings_from_model`); by default `DC1_SURVEY`.
    choices : dict or str, optional
        The covariance's choices, over `MODEL_CHOICES`, or the name of a set of them (`CHOICE_SETS`); each
        with its values in docs/covariance-options.md.
    low : bool or "middle", default: False
        True: the coarse accuracy `LOW_ACCURACY`, to try a script, not for results; "middle": `MIDDLE_ACCURACY`, the
        errors of DC1's parameters within 0.3% of full accuracy's, at a quarter of the time in real space and half of
        it in Fourier space (docs/checks/covariance.md).
    strict : bool, default: False
        Raise `ValueError` when the covariance differs from the data vector in any aspect (`model_differences`).
    **accuracy_overrides
        Controls of `covariance_accuracy` in place of the configuration's.

    Returns
    -------
    Covariance
        With its `model`, its `tables`, its `choices`, and `differences` (`model_differences`).

    Notes
    -----
    The covariance's model is a second `Model`, not the data vector's own, since the covariance's tables are refined
    in log k (`settings["power_refinement"]`), which would move the data vector's model.
    """
    from pycosmolike.config import Config
    from pycosmolike.cosmology import Provider
    choice = resolve_choices(choices)
    if choice["tables"] not in ("model", "forecast"):
        raise ValueError("choices['tables'] must be 'model' or 'forecast'")
    if params is None or tables is None:
        if model._last is None:
            raise ValueError("covariance_from_model: the model has no point yet (call model.update first)")
        params = model._last[0] if params is None else params
        tables = model._last[1] if tables is None else tables
    cfg = model.cfg
    tp = cfg.twopoint
    for name, known in (("nonlimber", ("model", True, False)), ("rsd", ("model", True, False)),
                        ("shear_calibration", (True, False))):
        if not (isinstance(choice[name], (bool, np.bool_)) or choice[name] == "model" in known):
            raise ValueError(f"choices['{name}'] must be one of {known}, not {choice[name]!r}")
    ia = choice["ia"]
    if ia != "model" and not isinstance(ia, dict):
        raise ValueError(f"choices['ia'] must be 'model' or a dictionary, such as {{'ia': 'none'}}, not {ia!r}")
    gaussian = {"ia": "model"} if ia == "model" else dict(ia)
    nonlimber = choice["nonlimber"]
    gaussian["nonlimber"] = (tp.adopt_limber_gs == 0 or tp.adopt_limber_gg == 0) if nonlimber == "model" \
        else bool(nonlimber)
    rsd = choice["rsd"]
    tr = cfg.tracers
    gaussian["rsd"] = (int(tr.include_RSD_GG) == 1 and int(tr.include_HOD_GX) == 0) if rsd == "model" \
        else bool(rsd)
    galaxies = choice["galaxies"]
    if galaxies not in ("bias", "model", "hod"):
        raise ValueError("choices['galaxies'] must be 'bias', 'model', or 'hod'")
    if galaxies == "hod" and int(tr.include_HOD_GX) != 1:  # Refused here, before any computation.
        raise ValueError("choices['galaxies'] 'hod' needs a model with tracers.include_HOD_GX 1")
    if galaxies == "hod" or (galaxies == "model" and int(tr.include_HOD_GX) == 1):
        gaussian["galaxies"] = "hod"
    if choice["hod_connected"] != "bias":  # The connected part's one-halo term from the HOD (`hod_trispectrum`).
        if gaussian.get("galaxies") != "hod":
            raise ValueError("choices['hod_connected'] 'one_halo' needs the HOD's galaxies (choices['galaxies'])")
        gaussian["hod_connected"] = choice["hod_connected"]
    if choice["lens_noise"] not in ("survey", "hod"):
        raise ValueError("choices['lens_noise']: must be 'survey' or 'hod'")
    if choice["lens_noise"] != "survey":  # The lens fields' shot noise from the HOD's own density.
        if gaussian.get("galaxies") != "hod":
            raise ValueError("choices['lens_noise']: 'hod' needs the HOD's galaxies (choices['galaxies'])")
        gaussian["lens_noise"] = choice["lens_noise"]
    if choice["fourier_bands"] not in ("model", "averages", "centers"):
        raise ValueError("choices['fourier_bands'] must be 'model', 'averages', or 'centers'")
    if choice["spectra"] not in ("own", "model"):
        raise ValueError("choices['spectra'] must be 'own' or 'model'")
    if choice["spectra"] != "own":
        gaussian["spectra"] = choice["spectra"]
    given = tables.tables() if isinstance(tables, Provider) else tables
    settings = settings_from_model(model, params=params, survey=survey, low=low, gaussian=gaussian, tables=given,
                                   **accuracy_overrides)
    settings["tables"] = choice["tables"]
    if choice["fourier_bands"] != "model":
        settings["fourier_bands"] = choice["fourier_bands"]
    if choice["sky"] not in ("model", "curved", "flat"):
        raise ValueError("choices['sky'] must be 'model', 'curved', or 'flat'")
    if choice["sky"] != "model":
        settings["sky"] = choice["sky"]
    if choice["neutrinos"] not in (None, "cb"):
        raise ValueError("choices['neutrinos'] must be None or 'cb'")
    settings["neutrinos"] = choice["neutrinos"]
    for name, known in (("magnification", (None, "model")), ("alignments", ("none", "linear", "tatt")),
                        ("nonlinear_bias", (None, "tree_level")),
                        ("feedback", (None, "suppress")), ("tidal", (None, "tree_level")),
                        ("long_mode", ("footprint", "flat_sky", "full_sky")),
                        ("response", ("halo", "tree_level", "tree_level_today")),
                        ("survey_mean", ("projected", "local")),
                        ("connected", ("halo", "none")), ("super_sample", ("moves", "response_held"))):
        if choice[name] not in known:
            raise ValueError(f"choices['{name}'] must be one of {known}, not {choice[name]!r}")
    if choice["alignments"] != "none" and settings["gaussian"]["ia"] == "none":
        raise ValueError(f"choices['alignments'] {choice['alignments']!r} needs the Gaussian part's alignments "
                         "(choices['ia'])")
    if choice["nonlinear_bias"] is not None and settings["gaussian"].get("galaxies") == "hod":
        raise ValueError("choices['nonlinear_bias'] takes the bias galaxies, not the HOD's")
    settings["nonlinear_bias"] = choice["nonlinear_bias"]
    settings["magnification"], settings["alignments"] = choice["magnification"], choice["alignments"]
    if choice["nz_at_zero"] not in ("refuse", "keep"):
        raise ValueError(f"choices['nz_at_zero'] must be 'refuse' or 'keep', not {choice['nz_at_zero']!r}")
    settings["nz_at_zero"] = choice["nz_at_zero"]
    if choice["connected"] == "none" and choice["hod_connected"] != "bias":
        raise ValueError("choices['connected'] 'none' leaves nothing for choices['hod_connected']")
    settings.update({name: choice[name] for name in ("tidal", "long_mode", "response", "survey_mean", "connected",
                                                    "super_sample")})
    settings["model_choices"] = choice
    cov_model = Model(Config.from_dict(copy.deepcopy(cfg.to_dict())))  # Set up by `covariance_at`.
    cov = Covariance(settings, os.path.dirname(settings["lens_file"]), cov_model)
    cov.choices = choice
    return covariance_at(cov, params, tables, strict=strict)


class SupportError(ValueError):
    """A point refused because it moves a bin's n(z) to z = 0 (the choice `nz_at_zero` "keep" computes it)."""


def _check_support(model: Model, prefix: str, nlens: int, nsource: int) -> None:
    """Raise `SupportError` for a bin whose photo-z shift or stretch moves galaxies to z = 0, where the covariance's
    lensing efficiency (an integral over n(z)/chi) needs an empty n(z)."""
    from pycosmolike._translated.cosmolike import redshift_spline
    from pycosmolike._translated.cosmolike.covariances.spectra_cov import ZERO_DENSITY
    for kind, n, tracer, density in (("L", nlens, model.lenses, redshift_spline.nz_lens_photoz),
                                     ("S", nsource, model.sources, redshift_spline.nz_source_photoz)):
        for i in range(n):
            first = abs(density(0.0, i))
            if first == 0.0:
                continue
            peak = max(abs(density(float(x), i)) for x in np.linspace(0.0, tracer.zmax_photoz(), 401))
            if first > ZERO_DENSITY*peak:
                shift = model.cfg.tracers.lens_photoz_param if kind == "L" else "DZ_S"
                raise SupportError(f"covariance_at: {prefix}{shift}{i+1}"
                                   + (f" and {prefix}STRETCH_L{i+1}" if kind == "L" else "")
                                   + f" move bin {kind}{i+1}'s n(z) to z = 0 ({first/peak:.2g} of its largest value "
                                   "there), which the covariance takes only with the choice nz_at_zero 'keep'")


def covariance_at(cov: Covariance, params: dict, tables: dict = None, strict: bool = False) -> Covariance:
    """Move a covariance of a data vector's model (`covariance_from_model`) to another point, with the parameters
    `Model.update` takes (cosmology, linear biases, photo-z shifts, alignments, shear calibration); the stages that do
    not depend on the point (the footprint and the angular operators) are kept from the last computation.

    Parameters
    ----------
    cov : Covariance
        Made by `covariance_from_model` (its `choices` set).
    params : dict
        The point: the cosmology (`omegam`, `omegab`, `H0`, `ns`, `As_1e9`, optionally `mnu`) and the nuisance
        parameters by the configuration's names.
    tables : dict or Provider, optional
        The provider's tables at the point; by default, under the choice `tables` "model", CAMB's
        (`likelihood_tables`, kmax 5/Mpc in real space and 20 in Fourier space, as the challenge's runs); under
        "forecast", the covariance's own CAMB run.
    strict : bool, default: False
        Raise `ValueError` when the covariance differs from the data vector in any aspect (`model_differences`).

    Returns
    -------
    Covariance
        The same object, its model at the point, `tables` and `differences` updated, `result` cleared; `compute`
        gives the parts.
    """
    from pycosmolike.cosmology import Provider
    choice = getattr(cov, "choices", None)
    if choice is None or cov.model is None:
        raise ValueError("covariance_at: the covariance was not made by covariance_from_model")
    cfg = cov.model.cfg
    s = cov.settings
    cov.result = None
    cov.at_point = False  # Until the whole point is in: `compute` refuses a covariance that a refused point left.
    prefix = cfg.tracers.param_prefix
    nlens, nsource = int(cfg.survey.lens_ntomo), int(cfg.survey.source_ntomo)
    s["bias"] = [float(params.get(f"{prefix}B1_{i+1}", 1.0)) for i in range(nlens)]
    s["feedback"] = None
    if choice["tables"] == "model":
        if tables is None:
            from pycosmolike.cosmology.camb_run import likelihood_tables
            space = cfg.layout.space
            tables = likelihood_tables(params, kmax=5.0 if space == "real" else 20.0, space=space)
        if isinstance(tables, Provider):
            tables = tables.tables()
        c = s["cosmology"]
        c.update(_point_cosmology(params, tables))
        if float(tables.get("omegan2", 0.0)) != 0.0:
            # The point's mass, or CAMB's default; from the tables' omega_nu h^2 where the cosmology is the tables'.
            c["mnu"] = float(params.get("mnu", 0.06 if "omegam" in params else NU_EV*float(tables["omegan2"])))
        cov_tables = refine_power_tables(tables=tables, refinement=s["power_refinement"])
        if choice.get("feedback") == "suppress":
            if "feedback" not in tables:
                raise ValueError("choices['feedback'] 'suppress' needs the tables of a FeedbackProvider")
            s["feedback"] = tables["feedback"]
    elif choice.get("feedback") == "suppress":
        raise ValueError("choices['feedback'] 'suppress' needs the data vector's tables (choices['tables'] 'model')")
    else:
        s["cosmology"].update(_point_cosmology(params))
        missing = [name for name in ("ns", "As_1e9") if params.get(name) is None]
        if missing:
            raise ValueError(f"choices['tables'] 'forecast' runs CAMB, which needs {missing} among the parameters")
        cov_tables = Covariance.camb_tables(s)
    s["shear_calibration_m"] = ([float(params.get(f"{prefix}M{i+1}", 0.0)) for i in range(nsource)]
                                if choice["shear_calibration"] else None)
    suppressed = choice["tables"] == "model" and "feedback" in tables
    differences = model_differences(cov.model, s, params, feedback=suppressed)
    if strict:
        bad = [d for d in differences if d["status"] != "follows"]
        if bad:
            raise ValueError("covariance_at: the covariance differs from the data vector in "
                             + "; ".join(f"{d['aspect']} ({d['covariance']})" for d in bad))
    cosmology = {k: params[k] for k in ("omegam", "omegab", "H0") if k in params}
    if cov.model._token is None:  # Not yet set up: the first point.
        cov.model._setup()
    else:
        cov.model.activate()
    cov.model.update(dict(params), dict(cov_tables, **cosmology))
    # A stretched lens n(z) can pass the radial shells' far edge (z = 4, where the n(z) tables end): the first shell
    # then starts at the stretched support's edge. Without a stretch, the edges are the configuration's.
    edges = np.array(s.setdefault("a_edges_unstretched", s["a_edges"]), dtype=float)
    if choice["nz_at_zero"] == "refuse":
        _check_support(cov.model, prefix, nlens, nsource)
    if np.any(cov.model.lenses.stretch[:nlens] != 1.0):
        edges[0] = min(edges[0], 1.0/(1.0 + cov.model.lenses.zmax_photoz()))
    s["a_edges"] = edges
    cov.tables = cov_tables
    cov.differences = differences
    cov.at_point = True
    return cov


def format_differences(differences: list) -> str:
    """`model_differences` as a Markdown table."""
    lines = ["| Aspect | Data vector | Covariance | Status |", "|---|---|---|---|"]
    lines += [f"| {d['aspect']} | {d['data_vector']} | {d['covariance']} | {d['status']} |" for d in differences]
    return "\n".join(lines)


def roman_dc1_settings(params: dict, low: "bool | str" = False) -> dict:
    """The covariance settings of the Roman data challenge DC1's real-space survey: the Roman real-space project's
    forecast configuration, with the challenge's survey (its n(z) for lenses and sources, 41.3 galaxies per arcmin^2
    split equally over 8 bins of each, shape noise 0.26 per component), the linear biases of a parameter point, and
    its cosmology with massless neutrinos (the forecast requires them).

    Parameters
    ----------
    params : dict
        A parameter point: `omegam`, `omegab`, `H0`, `ns`, `As_1e9`, and `roman_B1_1` to `roman_B1_8`.
    low : bool or "middle", default: False
        The coarse accuracy `LOW_ACCURACY`, or `MIDDLE_ACCURACY`, in place of the configuration's own.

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
    s = roman_real_configuration(**_named_accuracy(low))
    if low == "middle":
        s["gaussian_nodes"] = dict(GAUSSIAN_NODES)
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
