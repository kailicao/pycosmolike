"""The covariance: its Gaussian, super-sample, and connected non-Gaussian parts, kept apart.

Classes
-------
Covariance : The analytic covariance of a forecast survey, part by part.

Functions
---------
observable_rows, noise_powers, cap_mask, angular_rule, non_gaussian_multipoles, compress_operators,
observed_spectra, refine_power_tables, gaussian_model : The covariance's inputs, from the survey's settings.

Notes
-----
The covariance's survey is a `Model` built from the forecast's settings (`pycosmolike.forecast`): its samples,
tracers, cosmology, and layout are the families' (corresponding to the forecast's `initialize_forecast`). The assembly
of the parts, the Python of the core's covariance layer (`cosmolike_notebook_utils.covariance` of cocoa-cosmolike-core:
`forecast.compute_forecast` and `survey._survey_covariance` with their helpers), is `Covariance`'s own; the spectra,
windows, halo-model integrals, and projections it calls are the C covariance code on the translation's bindings
(cosmolike/covariances/, wrapped), which read the families' state from CosmoLike's global structures. The decomposition
follows Krause & Eifler (2017), Appendix A; the super-sample response, the code's comment attributes to Takada & Hu
(2013), Eq. 44 and Appendix A. The forecast's survey is its own (the adapter's settings): one survey for the data vector
and the covariance, which would change results, is open question 3 of the design page. The CAMB run of the forecast's
cosmology is `pycosmolike.cosmology.camb_run`. One part is borrowed from the core's checkout, found on Python's path
(`borrowed`): for a covariance made without a model, the forecast's setup
(`cosmolike_notebook_utils.covariance.forecast.initialize_forecast`).

"""

import importlib
import os
import time
import types

import numpy as np

from typing import TYPE_CHECKING

from pycosmolike.support import ownership
from pycosmolike.config import Config

if TYPE_CHECKING:  # Type hints only: the model sits above this module (`pycosmolike.forecast` builds one for it).
    from pycosmolike.model import Model


def _as_arrays(f):
    """f with every list or tuple of numbers among its arguments made a float64 array, as pybind11 with carma
    converts them for the C (the translation's bindings take arrays only)."""
    def conv(v):
        if isinstance(v, (list, tuple)) and all(isinstance(x, (int, float, np.integer, np.floating)) for x in v):
            return np.asarray(v, dtype=np.float64)
        return v

    def g(*args, **kwargs):
        return f(*(conv(a) for a in args), **{k: conv(v) for k, v in kwargs.items()})
    g.__name__ = getattr(f, "__name__", "f")
    return g


def _namespace(module: dict) -> types.SimpleNamespace:
    """A pybind11 module of the translation (a dictionary) as a namespace of its names, functions through
    `_as_arrays`."""
    out = {}
    for k, v in module.items():
        if isinstance(v, dict):
            out[k] = _namespace(v)
        elif callable(v) and not k.startswith("__"):
            out[k] = _as_arrays(v)
        else:
            out[k] = v
    return types.SimpleNamespace(**out)


# The survey's inputs, ported from the core's covariance layer (cosmolike_notebook_utils/covariance/, its survey.py,
# geometry.py, accuracy.py, gaussian.py, power.py, and forecast.py), in its operations.

def observable_rows(nlens: int, nsource: int, excluded_gammat=()) -> np.array:
    """The measured rows (probe, field A, field B) in CoCoA's order, xi+, xi-, gamma_t, w (probes 0 to 3; fields:
    the lenses, then the sources): every source pair once (first <= second), every lens-source pair not excluded,
    every lens bin's auto-correlation.

    Returns
    -------
    np.array, shape: `(nobservable, 3)`, dtype: ``int32``

    Outside the mapped code, it corresponds to the covariance runner's `observable_rows`
    (`cosmolike_notebook_utils/covariance/survey.py`, its core).
    """
    if nlens < 1 or nsource < 1:
        raise ValueError("the 3x2pt layout requires lens and source bins")
    excluded = set()
    for lens, source in excluded_gammat:
        if not 0 <= lens < nlens or not 0 <= source < nsource:
            raise ValueError("excluded gamma_t pair is outside the bin range")
        excluded.add((lens, source))
    rows = []
    for probe in (0, 1):
        for first in range(nsource):
            for second in range(first, nsource):
                rows.append((probe, nlens+first, nlens+second))
    for lens in range(nlens):
        for source in range(nsource):
            if (lens, source) not in excluded:
                rows.append((2, lens, nlens+source))
    for lens in range(nlens):
        rows.append((3, lens, lens))
    return np.array(rows, dtype=np.int32)


ARCMIN2_PER_SR = (180.0*60.0/np.pi)**2  # Square arcminutes in a steradian.


def noise_powers(lens_density, source_density, sigma_component) -> np.array:
    """The white noise of each field, lenses first: N_g = 1/n_g and N_s = sigma_e^2/n_s (sigma_e per component), with
    the densities n per steradian (given per arcmin^2).

    Outside the mapped code, it corresponds to the covariance runner's `noise_powers`
    (`cosmolike_notebook_utils/covariance/geometry.py`, its core).
    """
    lens = np.asarray(a=lens_density, dtype=float)
    source = np.asarray(a=source_density, dtype=float)
    dispersion = np.asarray(a=sigma_component, dtype=float)
    if lens.ndim != 1 or source.ndim != 1 or dispersion.shape != source.shape:
        raise ValueError("supply 1D densities and one dispersion per source bin")
    if len(lens) == 0 or len(source) == 0:
        raise ValueError("at least one lens and one source density are required")
    for values in (lens, source, dispersion):
        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError("densities and component dispersions must be positive")
    result = np.empty(shape=len(lens)+len(source), dtype=float)
    result[:len(lens)] = 1.0/(lens*ARCMIN2_PER_SR)
    result[len(lens):] = dispersion**2/(source*ARCMIN2_PER_SR)
    return result


def cap_mask(area_sr: float, ell_max: int) -> np.array:
    """The angular power C_L (sr^2) of a spherical-cap footprint of area area_sr, L = 0..ell_max: pi times the
    square of the integral of P_L over the cap, (P_{L-1}(x_c) - P_{L+1}(x_c))/(2L+1), x_c = 1 - area/(2 pi).

    Outside the mapped code, it corresponds to the covariance runner's `cap_mask`
    (`cosmolike_notebook_utils/covariance/geometry.py`, its core).
    """
    if not np.isfinite(area_sr) or not 0 < area_sr <= 4*np.pi:
        raise ValueError("area_sr must be finite and inside (0,4*pi]")
    if not isinstance(ell_max, (int, np.integer)) or ell_max < 0:
        raise ValueError("ell_max must be a nonnegative integer")
    boundary = 1.0-area_sr/(2.0*np.pi)
    polynomial = np.empty(shape=ell_max+2, dtype=float)
    polynomial[0] = 1.0
    polynomial[1] = boundary
    for ell in range(1, ell_max+1):
        polynomial[ell+1] = (
            (2*ell+1)*boundary*polynomial[ell]-ell*polynomial[ell-1]
        )/(ell+1)
    integral = np.empty(shape=ell_max+1, dtype=float)
    integral[0] = area_sr/(2.0*np.pi)
    for ell in range(1, ell_max+1):
        integral[ell] = (polynomial[ell-1]-polynomial[ell+1])/(2*ell+1)
    return np.pi*integral**2


ANGULAR_RULE_ORDERS = (64, 96, 128, 256, 512, 1024, 2048, 4096, 8192)  # The Gauss-Legendre orders available.


def angular_rule(nquad: int, npanel: int, interface) -> tuple:
    """The rule in theta/pi of the tree-level terms: npanel panels with edges pi - pi/2^j (j < npanel) and pi, each
    with an nquad-point Gauss-Legendre rule. Returns (theta, weight, corner = 1 + cos theta, as 2 sin^2((pi -
    theta)/2)), each of nquad*npanel.

    Outside the mapped code, it corresponds to the covariance runner's `angular_rule`
    (`cosmolike_notebook_utils/covariance/geometry.py`, its core).
    """
    if not isinstance(nquad, (int, np.integer)) or nquad not in ANGULAR_RULE_ORDERS:
        raise ValueError("nquad must be a supported stored/generated rule of at least 64 nodes")
    if not isinstance(npanel, (int, np.integer)) or not 1 <= npanel <= 40:
        raise ValueError("npanel must be an integer between 1 and 40")
    nodes, weights = interface.covariance_integration_rule(nquad=nquad)
    gaps = np.pi*2.0**(-np.arange(npanel))
    edges = np.append(arr=np.pi-gaps, values=np.pi)
    theta = np.empty(shape=nquad*npanel, dtype=float)
    measure = np.empty_like(prototype=theta)
    corner = np.empty_like(prototype=theta)
    for panel in range(npanel):
        lower = edges[panel]
        width = edges[panel+1]-lower
        rows = slice(panel*nquad, (panel+1)*nquad)
        theta[rows] = lower+width*(nodes+1.0)/2.0
        measure[rows] = weights*width/(2.0*np.pi)
        corner[rows] = 2.0*np.sin((np.pi-theta[rows])/2.0)**2
    if np.any(corner <= 0.0):
        raise ValueError("angular nodes round to pi; reduce npanel or nquad")
    return theta, measure, corner


def non_gaussian_multipoles(samples, ell_max) -> np.array:
    """The non-Gaussian parts' multipole nodes (uniform in ln(l + 1/2), from l = 2) through the first at or above
    ell_max.

    Outside the mapped code, it corresponds to the covariance runner's `non_gaussian_multipoles`
    (`cosmolike_notebook_utils/covariance/accuracy.py`, its core).
    """
    grid = np.asarray(samples, dtype=float)
    if (grid.ndim != 1 or len(grid) < 2 or not np.all(np.isfinite(grid))
            or grid[0] != 2.0 or np.any(np.diff(grid) <= 0.0)):
        raise ValueError("ng_ell needs increasing finite samples starting at ell=2")
    if not np.isfinite(ell_max) or ell_max < 2 or grid[-1] < ell_max:
        raise ValueError("ng_ell must cover the signal range 2 <= ell <= ell_max")
    steps = np.diff(np.log(grid+0.5))
    if not np.allclose(steps, steps[0], rtol=1.e-12, atol=0.0):
        raise ValueError("ng_ell samples must be uniform in ln(ell+1/2)")
    count = max(2, np.count_nonzero(grid < ell_max)+1)
    return grid[:count].copy()


def compress_operators(operators, ell, coarse_ell, source_factor=None) -> np.array:
    """The angular operators [4][ntheta][nell] projected onto the linear interpolation weights of the coarse nodes
    (uniform in ln(l + 1/2)): B_i = sum_l K_l h_i(x_l), each source leg with its transfer, (l-1)(l+2)/(l+1/2)^2 in
    real space (or source_factor), so that K T K^T = B T B^T for a trispectrum interpolated linearly in ln(l + 1/2).

    Outside the mapped code, it corresponds to the covariance runner's `compress_operators`
    (`cosmolike_notebook_utils/covariance/survey.py`, its core).
    """
    grid = np.log(np.asarray(coarse_ell)+0.5)
    query = np.log(np.asarray(ell)+0.5)
    step = (grid[-1]-grid[0])/(len(grid)-1)
    if not np.allclose(np.diff(grid), step, rtol=1.e-12, atol=0):
        raise ValueError("coarse_ell must be uniform in ln(ell+1/2)")
    if query[0] < grid[0] or query[-1] > grid[-1]:
        raise ValueError("the coarse grid must cover every integer multipole")
    position = (query-grid[0])/step
    left = np.minimum(position.astype(np.intp), len(grid)-2)
    fraction = position-left
    spin = (ell-1.0)*(ell+2.0)/(ell+0.5)**2
    if source_factor is not None:
        spin = np.asarray(source_factor, dtype=float)
        if spin.shape != np.shape(ell) or not np.all(np.isfinite(spin)):
            raise ValueError("source_factor must be finite and match ell")
    result = np.empty((4, operators.shape[1], len(grid)))
    for probe, source_legs in enumerate((2, 2, 1, 0)):  # The source legs of xi+, xi-, gamma_t, w.
        for angular_bin, kernel in enumerate(operators[probe]):
            values = kernel*spin**source_legs
            lower = np.bincount(left, weights=values*(1.0-fraction),
                                minlength=len(grid))
            upper = np.bincount(left+1, weights=values*fraction,
                                minlength=len(grid))
            result[probe, angular_bin] = lower+upper
    return result


def observed_spectra(spectra, ell, nlens) -> np.array:
    """The core's spectra [nell][nfield][nfield] in the shear convention of the spin operators: each source leg times
    sqrt((l-1)(l+2)/(l(l+1))).

    Outside the mapped code, it corresponds to the covariance runner's `observed_spectra`
    (`cosmolike_notebook_utils/covariance/gaussian.py`, its core).
    """
    values = np.asarray(a=spectra, dtype=float)
    modes = np.asarray(a=ell, dtype=float)
    if values.ndim != 3 or values.shape[1] != values.shape[2]:
        raise ValueError("spectra must have shape [nell,nfield,nfield]")
    if modes.shape != (values.shape[0],) or np.any(modes < 2):
        raise ValueError("ell must match the spectrum rows and be >= 2")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(modes)):
        raise ValueError("spectra and ell must be finite")
    if not isinstance(nlens, (int, np.integer)) or not 0 <= nlens <= values.shape[1]:
        raise ValueError("nlens must be an integer within the field count")
    factors = np.ones(shape=(len(modes), values.shape[1]), dtype=float)
    spin = np.sqrt((modes-1.0)*(modes+2.0)/(modes*(modes+1.0)))
    factors[:, nlens:] = spin[:, None]
    return np.ascontiguousarray(values*factors[:, :, None]*factors[:, None, :])


def refine_power_tables(tables: dict, refinement: int = 8) -> dict:
    """The power tables with refinement - 1 nodes inserted in each log10 k interval (a natural cubic spline of ln P
    along log10 k at each redshift; the original nodes kept exactly).

    Outside the mapped code, it corresponds to the covariance runner's `refine_power_tables`
    (`cosmolike_notebook_utils/covariance/power.py`, its core).
    """
    from scipy.interpolate import CubicSpline
    if (isinstance(refinement, (bool, np.bool_))
            or not isinstance(refinement, (int, np.integer))
            or refinement < 1):
        raise ValueError("power refinement must be a positive integer")
    result = dict(tables)
    if refinement == 1:
        return result
    log10k = np.asarray(tables["log10k_2D"], dtype=float)
    if (log10k.ndim != 1 or log10k.size < 2
            or not np.all(np.isfinite(log10k))):
        raise ValueError("log10k_2D needs at least two finite samples")
    steps = np.diff(log10k)
    if steps[0] <= 0 or not np.allclose(steps, steps[0], rtol=1.e-10, atol=0.0):
        raise ValueError("log10k_2D must be increasing and uniform")
    nz = len(tables["z_2D"])
    nk = len(log10k)
    dense = np.linspace(log10k[0], log10k[-1], refinement*(nk-1)+1)
    dense[::refinement] = log10k
    result["log10k_2D"] = dense
    for name in ("lnP_linear", "lnP_nonlinear", "lnP_linear_cb"):
        values = np.asarray(tables[name], dtype=float)
        if values.shape != (nz*nk,) or not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain nz*nk finite log powers")
        values = values.reshape((nz, nk), order="F")  # [z][k], z fastest in the flat array.
        spline = CubicSpline(x=log10k, y=values, axis=1, bc_type="natural")
        refined = spline(dense)
        refined[:, ::refinement] = values
        result[name] = refined.ravel(order="F")
    return result


def gaussian_model(gaussian, nsource: int) -> dict:
    """The Gaussian part's choices resolved: nonlimber (default True), rsd (default False), ia ("none", "NLA",
    "TATT"), and per-bin lists A1, A2, B_TA (a scalar for every bin).

    Outside the mapped code, it corresponds to the covariance runner's `gaussian_model`
    (`cosmolike_notebook_utils/covariance/forecast.py`, its core).
    """
    choices = {} if gaussian is None else dict(gaussian)
    allowed = {"nonlimber", "rsd", "ia", "A1", "A2", "B_TA"}
    unknown = set(choices)-allowed
    if unknown:
        raise ValueError(f"unknown Gaussian model choices: {sorted(unknown)}")
    nonlimber = choices.get("nonlimber", True)
    rsd = choices.get("rsd", False)
    model = choices.get("ia", "none")
    if not isinstance(nonlimber, bool):
        raise ValueError("gaussian.nonlimber must be true or false")
    if not isinstance(rsd, bool):
        raise ValueError("gaussian.rsd must be true or false")
    if rsd and not nonlimber:
        raise ValueError("gaussian.rsd needs gaussian.nonlimber: the Kaiser "
                         "term enters through the exact projection")
    if model not in ("none", "NLA", "TATT"):
        raise ValueError("gaussian.ia must be none, NLA or TATT")
    result = {"nonlimber": nonlimber, "rsd": rsd, "ia": model}
    for name in ("A1", "A2", "B_TA"):
        values = np.asarray(choices.get(name, 0.0), dtype=float)
        if values.ndim == 0:
            values = np.full(nsource, float(values))
        if values.shape != (nsource,) or not np.all(np.isfinite(values)):
            raise ValueError(f"gaussian.{name} needs a finite scalar or {nsource} values")
        if model == "none" and np.any(values != 0):
            raise ValueError("nonzero IA amplitudes require gaussian.ia=NLA or TATT")
        if model == "NLA" and name != "A1" and np.any(values != 0):
            raise ValueError("NLA permits A1 only; A2 and B_TA require TATT")
        result[name] = values.tolist()
    return result



# The code the covariance borrows until it is ported, found on Python's path: for each top-level module, the folder of
# its checkout (at the commit in the README) to put there.
BORROWED = {
    "cosmolike_notebook_utils": "the top folder of a checkout of cocoa-cosmolike-core",
}


def borrowed(module: str) -> types.ModuleType:
    """A module of the code the covariance borrows (`BORROWED`), imported from Python's path.

    Raises
    ------
    ImportError
        When the module is not on the path, naming the folder to put there (in PYTHONPATH).
    """
    top = module.split(".")[0]
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as e:
        if not e.name or e.name.split(".")[0] != top:
            raise
        raise ImportError(f"{module}: the covariance borrows it from {BORROWED[top]}, at the commit in pycosmolike's "
                          f"README; put that folder on Python's path (PYTHONPATH)") from e


class Covariance:
    """The analytic covariance of a forecast survey.

    Attributes
    ----------
    model : Model or None
        The forecast's survey, cosmology, and tracers (`pycosmolike.forecast.covariance_from_forecast`).
    settings : dict
        The resolved settings of the core's covariance layer (the Roman adapter's `configuration()`, with the
        survey's densities, shape noise, biases, n(z), and cosmology).
    project : str
        The folder the settings' file names are relative to.
    result : dict or None
        The last computation: `gaussian`, `ssc`, `cng` (each `(ndata, ndata)`), their `total`, and the layer's
        diagnostics.

    Class Methods
    -------------
    config_from_forecast : The configuration of a forecast's survey.
    camb_tables : CAMB's tables of the forecast's cosmology, refined in log k.

    Methods
    -------
    compute : Compute the parts for every row, or for some.
    gaussian, ssc, cng, total : The parts of the last computation.

    """

    def __init__(self, settings: dict, project: str, model: "Model | None" = None) -> None:
        self.settings = settings
        self.project = project
        self.model = model
        self.result = None

    FORECAST_PREFIX = "forecast_"  # The names of the forecast's nuisance parameters in its model.

    @classmethod
    def config_from_forecast(cls, settings: dict, project: str) -> Config:
        """The configuration of the forecast's survey: its n(z) files and conventions, its angular bins, the
        accuracy it sets, and the forecast's model choices (NLA or TATT with constant amplitudes per bin, a constant
        linear bias per lens bin, Limber galaxy-galaxy lensing, CosmoLike's defaults elsewhere).

        Outside the mapped code, it corresponds to the configuration part of the covariance runner's
        `initialize_forecast`.
        """
        nlens, nsource = len(settings["lens_density_arcmin2"]), len(settings["source_density_arcmin2"])
        if nlens < 1 or nsource < 1 or len(settings["bias"]) != nlens:
            raise ValueError("forecast needs lens/source bins and one bias per lens")
        if settings["cosmology"]["mnu"] != 0.0:
            raise ValueError("the full halo forecast currently requires mnu=0")
        noise_powers(lens_density=settings["lens_density_arcmin2"], source_density=settings["source_density_arcmin2"],
                     sigma_component=settings["sigma_e_component"])
        gaussian = gaussian_model(gaussian=settings.get("gaussian", cls.GAUSSIAN_DEFAULT), nsource=nsource)
        edges = np.asarray(settings["theta_edges_arcmin"], dtype=float)
        return Config.from_dict({
            "accuracy": {"accuracy_boost": float(settings["core_accuracyboost"]),
                         "integration_accuracy": int(settings["integration_accuracy"]),
                         "fpt_internal_boost": Config.FPT_INTERNAL_BASELINE},
            "survey": {"lens_nz_file": os.path.join(project, settings["lens_file"]), "lens_ntomo": nlens,
                       "source_nz_file": os.path.join(project, settings["source_file"]), "source_ntomo": nsource,
                       "photoz_interpolation_type": int(settings["photoz_interpolation"]),
                       "photoz_zmid_convention": int(settings["photoz_zmid"])},
            "layout": {"probes": "3x2pt", "space": "real", "n_theta": len(edges) - 1,
                       "theta_min_arcmin": float(edges[0]), "theta_max_arcmin": float(edges[-1]), "ggl_exclude": []},
            "tracers": {"IA_model": 1 if gaussian["ia"] == "TATT" else 0, "IA_redshift_evolution": 2, "IA_code": 0,
                        "bias_model": [0, 0, 0, 0, 0], "param_prefix": cls.FORECAST_PREFIX},
            "twopoint": {"adopt_limber_gs": 1, "adopt_limber_gg": 0},
        })

    GAUSSIAN_DEFAULT = {"nonlimber": False, "ia": "none"}  # The Gaussian part's choices when the settings give none.

    @classmethod
    def camb_tables(cls, settings: dict) -> dict:
        """CAMB's tables of the forecast's cosmology (`pycosmolike.cosmology.camb_run.camb_tables`), refined in log k by
        `settings["power_refinement"]`."""
        names = ("log10k_2D", "z_2D", "lnP_linear", "lnP_nonlinear", "G", "z_G", "z_1D", "chi", "omegan2",
                 "lnP_linear_cb")
        return refine_power_tables(tables=dict(zip(names, cls._camb()(**settings["cosmology"]))),
                                   refinement=settings["power_refinement"])

    @classmethod
    def _camb(cls) -> "object":
        """The CAMB run of the forecast's cosmology (`pycosmolike.cosmology.camb_run.camb_tables`)."""
        from pycosmolike.cosmology.camb_run import camb_tables
        return camb_tables

    def _bindings(self) -> types.SimpleNamespace:
        """The translation's bindings of the Roman project, which the core's `initialize_forecast` takes as its
        interface (a covariance made without a model)."""
        if getattr(self, "_ci", None) is None:
            from pycosmolike._translated.roman_real.interface import interface
            m = {}
            interface.PYBIND11_MODULE(m)
            self._ci = _namespace(m)
        return self._ci

    def _covariance_bindings(self) -> types.SimpleNamespace:
        """The covariance's own bindings (`bind_covariance`'s production layer, `module["covariance"]`), registered as
        the Roman module registers them, BLAS made single-threaded first, without the Roman project's."""
        if getattr(self, "_cov", None) is None:
            from pycosmolike._translated.cosmolike.covariances import generic_interface_cov
            from pycosmolike._translated.cosmolike.generic_interface_helpers import set_blas_single_threaded
            set_blas_single_threaded()
            m = {}
            generic_interface_cov.bind_covariance(m)
            ns = _namespace(m)
            self._cov = getattr(ns, "covariance", None) or ns
        return self._cov

    def compute(self, space: str = "real", rows: np.array = None, progress=None) -> dict:
        """Compute the covariance's parts.

        Parameters
        ----------
        space : str, default: "real"
            "real" (the angular bins) or "fourier" (the E-mode bands `band_first` .. `band_last`).
        rows : np.array, shape: `(nrow, 3)`, dtype: ``int32``, optional
            The (probe, field A, field B) rows to measure; every row of the layout by default.
        progress : callable, optional
            Called with (stage, elapsed seconds).

        Returns
        -------
        dict
            `gaussian`, `ssc`, `cng`, `total` (each `(ndata, ndata)`), the mean signals, the radial geometry, the
            coarse multipoles, the pair areas, the stages' times, the coordinate, and the resolved settings.

        Outside the mapped code, it corresponds to the covariance runner's `compute_forecast`
        (`cosmolike_notebook_utils/covariance/forecast.py`, its core), run after
        `pycosmolike.forecast.covariance_from_forecast` (or, for a covariance made without a model, the
        runner's `initialize_forecast`).
        """
        if space not in ("real", "fourier"):
            raise ValueError("space must be 'real' or 'fourier'")
        settings = self.settings
        if self.model is not None:  # The forecast's model, set up again if another took the globals since.
            self.model.activate()
        else:  # No model: the core's forecast installs its survey itself, superseding the active Model.
            ownership.claim()
            forecast = borrowed("cosmolike_notebook_utils.covariance.forecast")
            forecast.initialize_forecast(interface=self._bindings(), settings=settings, project=self.project)
        # The core accuracy and the Gaussian part's alignment model, reapplied at every computation, as the core's
        # layer does (the model wrote the same values): the setters the Roman module's bindings forward to, called
        # directly, with the bindings' conversion of their arguments.
        from pycosmolike._translated.cosmolike import generic_interface as gi
        _as_arrays(gi.init_accuracy_boost)(settings["core_accuracyboost"], settings["integration_accuracy"])
        nsource = len(settings["source_density_arcmin2"])
        g = gaussian_model(gaussian=settings.get("gaussian", self.GAUSSIAN_DEFAULT), nsource=nsource)
        _as_arrays(gi.init_IA_fastpt)(1 if g["ia"] == "TATT" else 0, 2, 0)
        _as_arrays(gi.set_nuisance_IA)(g["A1"], g["A2"], g["B_TA"])
        cov = self._covariance_bindings()

        nlens = len(settings["lens_density_arcmin2"])
        if rows is None:
            rows = observable_rows(nlens=nlens, nsource=nsource, excluded_gammat=settings["excluded_gammat"])
            if space == "fourier":
                rows = rows[rows[:, 0] != 1]
        rows = np.asarray(rows)
        if rows.dtype.kind not in "iu":
            raise ValueError("observable rows must contain integer probe and field IDs")
        rows = np.ascontiguousarray(rows, dtype=np.int32)
        noise = noise_powers(lens_density=settings["lens_density_arcmin2"],
                             source_density=settings["source_density_arcmin2"],
                             sigma_component=settings["sigma_e_component"])
        resolved = dict(settings)
        resolved["space"] = space
        resolved["mnu"] = settings["cosmology"]["mnu"]
        resolved["area_sr"] = settings["area_deg2"]*(np.pi/180.0)**2
        resolved["edges_rad"] = settings["theta_edges_arcmin"]*np.pi/(180.0*60.0)
        result = self._survey(cov, resolved, rows, noise, progress, space)
        if space == "real":
            edges = settings["theta_edges_arcmin"]
            result["coordinate"] = np.sqrt(edges[:-1]*edges[1:])
            result["coordinate_label"] = r"$\theta\;[\mathrm{arcmin}]$"
        else:
            first, last = settings["band_first"], settings["band_last"]
            result["coordinate"] = np.sqrt(first*last)
            result["coordinate_label"] = r"$\ell$"
        result["settings"] = resolved
        self.result = result
        return result

    LIMBER_BATCH = 512  # Multipoles per call of the covariance's Limber spectra (storage only).

    @classmethod
    def _limber_spectra(cls, cov, ell, a_edges, nquad, nwindow, include_ia=False, include_rsd=False,
                        linear=False) -> dict:
        """Every pair of fields' Limber spectra at the multipoles ell, in batches of LIMBER_BATCH multipoles (each
        multipole its own radial integral): `spectra` [nell][nfield][nfield], the radial `geometry` [4][nradial] (a,
        chi, f_K, dchi in c/H0), the base `windows` [3][nfield][nradial], `nlens`, `nsource`, and the TATT B-mode
        `b_spectra` or None.

        Outside the mapped code, it corresponds to the covariance runner's `limber_spectra`
        (`cosmolike_notebook_utils/covariance/gaussian.py`, its core).
        """
        modes = np.ascontiguousarray(ell, dtype=float)
        if (modes.ndim != 1 or len(modes) == 0 or np.any(modes < 1.0)
                or not np.all(np.isfinite(modes))):
            raise ValueError("ell must be a nonempty finite 1D array with values >= 1")
        edges = np.ascontiguousarray(a_edges, dtype=float)
        snapshot = None
        for first in range(0, len(modes), cls.LIMBER_BATCH):
            last = min(first+cls.LIMBER_BATCH, len(modes))
            block = cov.covariance_limber_spectra(ell=modes[first:last], a_edges=edges, nquad=nquad, nwindow=nwindow,
                                                  include_ia=include_ia, include_rsd=include_rsd, linear=linear)
            if snapshot is None:
                nfield = block["spectra"].shape[1]
                snapshot = dict(block)
                snapshot["spectra"] = np.empty((len(modes), nfield, nfield))
                if block.get("b_spectra") is not None:
                    snapshot["b_spectra"] = np.empty((len(modes), nfield, nfield))
            snapshot["spectra"][first:last] = block["spectra"]
            if block.get("b_spectra") is not None:
                snapshot["b_spectra"][first:last] = block["b_spectra"]
        return snapshot

    # The tree-level terms' coefficients of the halo response (cosmolike/covariances/ssc_cov.c's growth and dilation
    # terms, as the core's layer passes them).
    RESPONSE_GROWTH = 47.0/21.0
    RESPONSE_DILATION = 1.0/3.0
    MATTER_BATCH = 8  # Radial shells per call of the halo moments.

    @classmethod
    def _matter_tables(cls, cov, settings, geometry, coarse_ell, transform, mask_nell, progress=None) -> dict:
        """The matter trispectrum and response of each radial shell, projected on the compressed operators before
        the tracers' windows: `projected` [ntransform][ntransform][nshell] in (c/H0)^9, `response` [ntransform][nshell]
        in (c/H0)^3, and the mask modes' linear power `long_power` [nshell][mask_nell] in (c/H0)^3 (halo moments,
        tree-level angular averages, the halo trispectrum, and the response by the C covariance code).

        Outside the mapped code, it corresponds to the covariance runner's `_matter_covariance_tables`
        (`cosmolike_notebook_utils/covariance/survey.py`, its core).
        """
        if settings["mnu"] != 0.0:
            raise ValueError("matter covariance tables require mnu=0")
        if not np.isfinite(settings["response_step"]) or settings["response_step"] <= 0:
            raise ValueError("response_step must be finite and positive")
        nnode = geometry.shape[1]
        projected = np.empty((len(transform), len(transform), nnode))
        response = np.empty((len(transform), nnode))
        long_power = np.empty((nnode, mask_nell))
        unused, angle_weight, corner = angular_rule(nquad=settings["tree_nquad"], npanel=settings["tree_npanel"],
                                                    interface=cov)
        first, second = np.triu_indices(n=len(coarse_ell))
        modes = coarse_ell+0.5
        magnitude = np.sqrt((modes[first, None]-modes[second, None])**2
                            + 2*modes[first, None]*modes[second, None]*corner)
        log_magnitude = np.log10(magnitude)
        unit_weight = np.ones(len(coarse_ell))
        shift = np.exp(np.array([-settings["response_step"], 0.0, settings["response_step"]]))
        shift = shift[[0, 2]]
        diagonal = np.flatnonzero(first == second)
        mask_modes = np.arange(mask_nell)+0.5
        for begin in range(0, nnode, cls.MATTER_BATCH):
            end = min(begin+cls.MATTER_BATCH, nnode)
            scale_factor = geometry[0, begin:end].copy()
            wave = modes[None, :]/geometry[2, begin:end, None]
            single, moments = cov.covariance_halo_moments(a=scale_factor, k=wave, lnm_edges=settings["lnm_edges"],
                                                          nquad=settings["halo_mass_nquad"])
            shifted_k = wave[:, :, None]*shift
            shifted_single, unused = cov.covariance_halo_moments(a=scale_factor, k=shifted_k.reshape(end-begin, -1),
                                                                 lnm_edges=settings["lnm_edges"],
                                                                 nquad=settings["halo_mass_nquad"],
                                                                 pair_moments=False)
            shifted_single = shifted_single.reshape(shifted_k.shape)
            for row, node in enumerate(range(begin, end)):
                a = scale_factor[row]
                distance = geometry[2, node]
                k = wave[row]
                linear = cov.covariance_power(a=a, k=k, linear=True)
                pk = np.array([linear[first], linear[second]])
                angular = cov.covariance_tree_averages_logk(k=np.array([k[first], k[second]]), pk=pk, corner=corner,
                                                            weight=angle_weight, a=a, log10s=log_magnitude,
                                                            shift=-np.log10(distance))
                terms = cov.covariance_halo_trispectrum(pk=pk, i11=np.array([single[row, first], single[row, second]]),
                                                        moments=np.ascontiguousarray(moments[:, row]), tree=angular)
                trispectrum = np.empty((len(k), len(k)))
                total = np.sum(terms, axis=0)
                trispectrum[first, second] = total
                trispectrum[second, first] = total
                half = cov.covariance_project(left=transform, right=trispectrum, weight=unit_weight)
                projected[:, :, node] = cov.covariance_project(left=half, right=transform, weight=unit_weight)
                shifted_power = cov.covariance_power(a=a, k=shifted_k[row], linear=True)
                two_halo = shifted_single[row]**2*shifted_power
                slope = np.log(two_halo[:, 1]/two_halo[:, 0])
                slope /= 2*settings["response_step"]
                target = cov.covariance_power(a=a, k=k, linear=False)
                dimensional = cov.covariance_halo_response(
                    inputs=np.array([linear, target, single[row], moments[0, row, diagonal], moments[1, row, diagonal],
                                     slope]),
                    growth_coefficient=cls.RESPONSE_GROWTH, dilation_coefficient=cls.RESPONSE_DILATION,
                    fractional=True)[1]
                response[:, node] = cov.covariance_project(left=transform, right=dimensional[None, :],
                                                           weight=unit_weight)[:, 0]
                long_power[node] = cov.covariance_power(a=a, k=mask_modes/distance, linear=True)
                if progress is not None and node % 32 == 0:
                    progress(node+1, nnode)
        return {"projected": projected, "response": response, "long_power": long_power}

    @classmethod
    def _survey(cls, cov, settings, rows, noise, progress, space) -> dict:
        """The parts on the measured rows: the spectra of every pair of fields (Limber, with the Gaussian part's
        alignments and non-Limber correction where chosen), the angular (or band) operators and the footprint, the
        Gaussian part, the mean signals, the shared matter tables, then the super-sample part (the shells' responses
        minus the survey-mean subtraction, weighted by the footprint's variance) and the connected part.

        Outside the mapped code, it corresponds to the covariance runner's `_survey_covariance`
        (`cosmolike_notebook_utils/covariance/survey.py`, its core).
        """
        if settings["mnu"] != 0.0:
            raise ValueError("the full halo matter model currently requires mnu=0")
        if not np.isfinite(settings["response_step"]) or settings["response_step"] <= 0:
            raise ValueError("response_step must be finite and positive")
        if rows.ndim != 2 or rows.shape[1] != 3 or rows.dtype.kind not in "iu":
            raise ValueError("rows must contain integer (probe,A,B) triplets")
        if space == "fourier" and np.any(rows[:, 0] == 1):
            raise ValueError("Fourier rows must omit xi-: retain E-E only once")
        if np.any(rows < 0) or np.any(rows[:, 0] > 3):
            raise ValueError("field IDs must be nonnegative and probe IDs in 0..3")
        started = time.perf_counter()
        stages = {}

        def checkpoint(name, since):
            stages[name] = time.perf_counter()-since
            if progress is not None:
                progress(name, time.perf_counter()-started)

        # 1. The spectra of every pair of fields.
        ell_max = settings["ell_max"]
        if space == "fourier":
            first_band = np.asarray(settings["band_first"])
            last_band = np.asarray(settings["band_last"])
            if (first_band.ndim != 1 or len(first_band) == 0
                    or last_band.shape != first_band.shape
                    or first_band.dtype.kind not in "iu"
                    or last_band.dtype.kind not in "iu"
                    or np.any(first_band < 2)
                    or np.any(last_band < first_band)):
                raise ValueError("need matching integer bands with 2<=first<=last")
            ell_max = int(np.max(last_band))
        coarse_ell = non_gaussian_multipoles(samples=settings["ng_ell"], ell_max=ell_max)
        ell = np.arange(2, ell_max+1, dtype=float)
        snapshot = cls._limber_spectra(cov, ell=ell, a_edges=settings["a_edges"], nquad=settings["radial_nquad"],
                                       nwindow=settings["nwindow"], include_ia=False, include_rsd=False, linear=False)
        geometry = snapshot["geometry"]
        base = snapshot["windows"]
        nlens = snapshot["nlens"]
        if np.any(base[1, :nlens] != 0.0):
            raise ValueError("this separable survey assembly needs zero magnification")
        if len(noise) != base.shape[1]:
            raise ValueError("noise count must match the initialized field count")
        if np.any(rows[:, 1:] >= base.shape[1]):
            raise ValueError("an observable field ID exceeds the initialized count")
        lensing_spectra = snapshot["spectra"]  # Zero-IA Limber: the super-sample part's mean signal.
        model = settings.get("gaussian", cls.GAUSSIAN_DEFAULT)
        if model.get("rsd", False):
            raise ValueError("gaussian.rsd is implemented by the joint cluster "
                             "forecast only; set it to false for this survey")
        if model["ia"] != "none":
            snapshot = cls._limber_spectra(cov, ell=ell, a_edges=settings["a_edges"], nquad=settings["radial_nquad"],
                                           nwindow=settings["nwindow"], include_ia=True, include_rsd=False,
                                           linear=False)
        if model["nonlimber"]:
            cutoff = min(settings["nonlimber_lmax"], ell_max)
            selected = ell <= cutoff
            low = cov.covariance_spectra(ell=ell[selected], a_edges=np.ascontiguousarray(settings["a_edges"]),
                                         nquad=settings["radial_nquad"], nwindow=settings["nwindow"],
                                         include_ia=model["ia"] != "none", include_rsd=False, linear=False,
                                         nonlimber_lmax=cutoff, nonlimber_nchi=settings["nonlimber_nchi"])
            snapshot["spectra"] = snapshot["spectra"].copy()
            snapshot["spectra"][selected] = low["spectra"]
        b_signal = snapshot.get("b_spectra")
        source_factor = None
        if space == "real":
            signal = observed_spectra(snapshot["spectra"], ell=ell, nlens=nlens)
            ssc_signal = observed_spectra(lensing_spectra, ell=ell, nlens=nlens)
            if b_signal is not None:
                b_signal = observed_spectra(b_signal, ell=ell, nlens=nlens)
        else:
            signal = np.ascontiguousarray(snapshot["spectra"])
            ssc_signal = np.ascontiguousarray(lensing_spectra)
            source_factor = np.sqrt((ell-1)*ell*(ell+1)*(ell+2))/(ell+0.5)**2
        checkpoint("all_pairs_gaussian_spectra", started)

        # 2. The footprint and the operators.
        tick = time.perf_counter()
        mask = cap_mask(area_sr=settings["area_sr"], ell_max=settings["mask_ell_max"])
        pair_area = np.empty(0)
        if space == "real":
            operators = cov.covariance_realspace_operator(edges_rad=settings["edges_rad"], ell_max=ell_max,
                                                          nquad=settings["angle_nquad"])
            mask_operator = cov.covariance_realspace_operator(edges_rad=settings["edges_rad"],
                                                              ell_max=settings["mask_ell_max"],
                                                              nquad=settings["angle_nquad"])
            pair_area = cov.covariance_mask_pair_area(edges_rad=settings["edges_rad"], mask_cl=mask,
                                                      area_sr=settings["area_sr"],
                                                      scalar_kernel=np.ascontiguousarray(mask_operator[3]))
            kernels = np.ascontiguousarray(operators[:, :, 2:])
        else:
            bands = cov.covariance_bandpower_operator(first=np.ascontiguousarray(first_band, dtype=np.int32),
                                                      last=np.ascontiguousarray(last_band, dtype=np.int32),
                                                      ell_min=2, nell=len(ell))
            kernels = np.repeat(bands[None, :, :], repeats=4, axis=0)
        nbin = kernels.shape[1]
        ndata = len(rows)*nbin
        checkpoint("angular_and_mask_geometry", tick)

        # 3. The Gaussian part.
        tick = time.perf_counter()
        if space == "real":
            b_options = {}
            if b_signal is not None:
                b_options["b_spectra"] = np.ascontiguousarray(b_signal)
            gaussian = cov.covariance_gaussian_real(spectra=signal, noise=np.ascontiguousarray(noise),
                                                    rows=np.ascontiguousarray(rows, dtype=np.int32),
                                                    operators=kernels, ell_min=2, area_sr=settings["area_sr"],
                                                    pair_area_sr2=pair_area, **b_options)
        else:
            gaussian = cov.covariance_gaussian_fourier(spectra=signal, noise=np.ascontiguousarray(noise),
                                                       pairs=np.ascontiguousarray(rows[:, 1:], dtype=np.int32),
                                                       operators=bands, ell_min=2, area_sr=settings["area_sr"])
        checkpoint("gaussian_blocks", tick)

        # 4. The mean signals of the measured rows (the Gaussian spectra's, and the zero-IA Limber ones).
        tick = time.perf_counter()
        observable_signal = np.empty((len(rows), nbin))
        gaussian_signal = np.empty_like(observable_signal)
        for probe in range(4):
            selected = np.flatnonzero(rows[:, 0] == probe)
            if len(selected) == 0:
                continue
            fields = rows[selected, 1:]
            spectra = np.ascontiguousarray(ssc_signal[:, fields[:, 0], fields[:, 1]].T)
            gaussian_power = signal[:, fields[:, 0], fields[:, 1]].T.copy()
            if b_signal is not None and space == "real" and probe in (0, 1):
                sign = 1.0 if probe == 0 else -1.0
                gaussian_power += sign*b_signal[:, fields[:, 0], fields[:, 1]].T
            gaussian_signal[selected] = cov.covariance_project(left=np.ascontiguousarray(gaussian_power),
                                                               right=kernels[probe], weight=np.ones(len(ell)))
            observable_signal[selected] = cov.covariance_project(left=spectra, right=kernels[probe],
                                                                 weight=np.ones(len(ell)))
        checkpoint("observable_signal", tick)

        # 5. The shared matter tables on the compressed operators.
        tick = time.perf_counter()
        compressed = compress_operators(operators=kernels, ell=ell, coarse_ell=coarse_ell,
                                        source_factor=source_factor)
        transform = compressed.reshape(4*nbin, -1)

        def report_matter(completed, total):
            if progress is not None:
                progress(f"Matter shell {completed}/{total}", time.perf_counter()-started)

        matter = cls._matter_tables(cov, settings=settings, geometry=geometry, coarse_ell=coarse_ell,
                                    transform=transform, mask_nell=len(mask), progress=report_matter)
        projected = matter["projected"]
        response = matter["response"]
        long_power = matter["long_power"]
        nnode = geometry.shape[1]
        checkpoint("shared_halo_response_and_trispectrum", tick)

        # 6. The super-sample and connected parts: the tracers' windows on the shells.
        tick = time.perf_counter()
        windows = np.concatenate((base[0, :nlens], base[1, nlens:]))
        pair_window = windows[rows[:, 1]]*windows[rows[:, 2]]
        mean = np.zeros_like(windows)
        mean[:nlens] = base[0, :nlens]
        pair_mean = mean[rows[:, 1]]+mean[rows[:, 2]]
        response = response.reshape(4, nbin, nnode)
        shell = pair_window[:, None, :]*response[rows[:, 0]]/geometry[2]**2
        shell -= pair_mean[:, None, :]*observable_signal[:, :, None]
        shell = shell.reshape(ndata, nnode)
        variance = cov.covariance_ssc_mask_variance(mask_cl=mask, area_sr=settings["area_sr"],
                                                    distance=np.ascontiguousarray(geometry[2]), power=long_power)
        ssc = cov.covariance_project(left=shell, right=shell, weight=geometry[3]*variance)
        ssc = np.triu(ssc)+np.triu(ssc, k=1).T
        cng = cls._project_connected(cov, rows=rows, pair_window=pair_window, projected=projected,
                                     measure=geometry[3]/(geometry[2]**6*settings["area_sr"]))
        checkpoint("ssc_and_connected_projection", tick)
        total = gaussian+ssc+cng
        checkpoint("total", started)
        return {"gaussian": gaussian, "ssc": ssc, "cng": cng, "total": total, "rows": rows, "geometry": geometry,
                "coarse_ell": coarse_ell, "pair_area_sr2": pair_area, "signal": gaussian_signal,
                "ssc_normalization_signal": observable_signal, "stages_s": stages}

    @staticmethod
    def _project_connected(cov, rows, pair_window, projected, measure) -> np.array:
        """The connected part: the projected trispectrum [4 ntheta][4 ntheta][nradial] weighted by W_A W_B W_C W_D
        dchi/(area f_K^6) and integrated over the shells, for every pair of rows (by the C covariance code).

        Outside the mapped code, it corresponds to the covariance runner's `project_connected`
        (`cosmolike_notebook_utils/covariance/survey.py`, its core).
        """
        indices = np.asarray(rows)
        if (indices.ndim != 2 or indices.shape[1] != 3
                or not np.issubdtype(indices.dtype, np.integer)):
            raise ValueError("rows must be an integer [nobservable,3] array")
        probes = indices[:, 0]
        if np.any(probes < 0) or np.any(probes > 3):
            raise ValueError("row probe IDs must lie in 0..3")
        return cov.covariance_project_connected(probes=np.ascontiguousarray(probes, dtype=np.int32),
                                                pair_window=np.ascontiguousarray(pair_window),
                                                projected=np.ascontiguousarray(projected),
                                                measure=np.ascontiguousarray(measure))

    def gaussian(self) -> np.array:
        return self.result["gaussian"]

    def ssc(self) -> np.array:
        return self.result["ssc"]

    def cng(self) -> np.array:
        return self.result["cng"]

    def total(self) -> np.array:
        return self.result["total"]
