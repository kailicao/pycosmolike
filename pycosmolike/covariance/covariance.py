"""The covariance: its Gaussian, super-sample, and connected non-Gaussian parts, kept apart.

Classes
-------
Covariance : The analytic covariance of a forecast survey, part by part.

Functions
---------
observable_rows, noise_powers, cap_mask, footprint_power, angular_rule, non_gaussian_multipoles, compress_operators,
observed_spectra, refine_power_tables, gaussian_model : The covariance's inputs, from the survey's settings.
flat_sky_modes, long_mode_variance : The variance of the footprint's long mode from its area alone, on the flat sky or
    the full sky, and the multipoles at which the flat-sky form reads the power.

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

from pycosmolike.support import ownership, state
from pycosmolike.support import settings as pkg_settings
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

HUBBLE_DISTANCE = 2997.92458  # c/H0 in Mpc/h: a wavenumber in H0/c over it is in h/Mpc.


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


def footprint_power(settings: dict) -> np.array:
    """The footprint's angular power C_L (sr^2), L = 0..mask_ell_max: the settings' `mask_cl` when given (a footprint
    of any shape: (1/(2L+1)) sum_m |w_Lm|^2 of its mask w, such as a pseudo-spectrum of the mask's map from a package
    for the sphere's harmonics), else the spherical cap of the settings' area (`cap_mask`, the C's footprint).

    A given `mask_cl` must hold mask_ell_max + 1 finite, nonnegative entries, and its monopole must give the settings'
    area, C_0 = area^2/(4 pi), within 1e-6 (the Gaussian part's sky fraction and the pair areas read the area).
    """
    given = settings.get("mask_cl")
    ell_max = int(settings["mask_ell_max"])
    if given is None:
        return cap_mask(area_sr=settings["area_sr"], ell_max=ell_max)
    mask = np.array(given, dtype=float)
    if mask.shape != (ell_max+1,) or not np.all(np.isfinite(mask)) or np.any(mask < 0):
        raise ValueError(f"mask_cl: {ell_max+1} finite, nonnegative entries (L = 0..mask_ell_max), not {mask.shape}")
    area = np.sqrt(4*np.pi*mask[0])
    if not abs(area/settings["area_sr"]-1) < 1e-6:
        raise ValueError(f"mask_cl: its monopole gives an area of {area} sr, the settings {settings['area_sr']} sr")
    return mask


FLAT_SKY_STEPS = 16  # The flat-sky long mode's integration points per unit of l, below FLAT_SKY_FINE.
FLAT_SKY_FINE = 64


def flat_sky_modes(nmode: int) -> np.array:
    """The multipoles at which the flat-sky long mode reads the power: `FLAT_SKY_STEPS` midpoints per unit of l below
    `FLAT_SKY_FINE`, where the footprint's window and, on nearby shells, the power's turnover lie."""
    return (np.arange(min(nmode, FLAT_SKY_FINE)*FLAT_SKY_STEPS)+0.5)/FLAT_SKY_STEPS


def long_mode_variance(form: str, area_sr: float, distance: np.array, power: np.array,
                       fine_power: np.array = None) -> np.array:
    """The variance of the footprint's long mode at each shell, per unit distance (a length in c/H0), in two forms
    that read the footprint's area alone, beside the sum over its angular power that the C makes (`footprint_power`).

    Parameters
    ----------
    form : str
        "flat_sky": a disk of the area on the flat sky, int l dl/(2 pi) P(l/f_K) [2 J1(l t)/(l t)]^2/f_K^2 with
        t = sqrt(area/pi), by the midpoint rule at `flat_sky_modes`, then at l = L + 1/2. "full_sky": the whole sky's,
        whose window holds L = 0 alone, over the sky fraction: P(1/(2 f_K))/(area f_K^2).
    area_sr : float
        The footprint's area.
    distance : np.array, shape: `(nshell,)`
        The transverse distances f_K, in c/H0.
    power : np.array, shape: `(nshell, nmode)`
        The linear power at k = (L + 1/2)/f_K, in (c/H0)^3.
    fine_power : np.array, shape: `(nshell, len(flat_sky_modes(nmode)))`
        For "flat_sky", the linear power at k = l/f_K, l of `flat_sky_modes`.

    Returns
    -------
    np.array, shape: `(nshell,)`
    """
    if form == "full_sky":
        return power[:, 0]/(area_sr*distance**2)
    if form != "flat_sky":
        raise ValueError(f"long_mode must be 'footprint', 'flat_sky', or 'full_sky', not {form!r}")
    from scipy.special import j1
    if fine_power is None:
        raise ValueError("long_mode_variance: flat_sky needs fine_power, the power at flat_sky_modes")
    nmode = power.shape[1]
    fine, coarse = flat_sky_modes(nmode), np.arange(min(nmode, FLAT_SKY_FINE), nmode)+0.5

    def window(ell):
        x = ell*np.sqrt(area_sr/np.pi)
        return ell*(2*j1(x)/x)**2/(2*np.pi)

    return (fine_power @ window(fine)/FLAT_SKY_STEPS+power[:, nmode-coarse.size:] @ window(coarse))/distance**2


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
    "TATT", or "model": the alignments of the covariance's `Model`, as its tracers set them, untouched), galaxies
    ("bias", the default, the linear biases; or "hod", the HOD of the covariance's `Model`: see `Covariance.compute`),
    under "hod" the connected part's galaxies hod_connected ("bias", the default, the HOD's large-scale biases times
    the matter trispectrum; or "one_halo", with the HOD's own one-halo term: `hod_trispectrum`) and lens_noise
    ("survey", the default, the survey's densities; or "hod", each lens bin's shot noise from the HOD's own density:
    `Covariance._hod_lens_noise`), spectra ("own", the
    default, the covariance layer's own spectra; or "model", the data vector's own where it computes them:
    `Covariance._model_spectra`), and per-bin lists A1, A2, B_TA (a scalar for every bin; zero under "model", whose
    amplitudes are the model's).

    Outside the mapped code, it corresponds to the covariance runner's `gaussian_model`
    (`cosmolike_notebook_utils/covariance/forecast.py`, its core).
    """
    choices = {} if gaussian is None else dict(gaussian)
    allowed = {"nonlimber", "rsd", "ia", "galaxies", "hod_connected", "lens_noise", "spectra", "A1", "A2", "B_TA"}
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
    # rsd without nonlimber is the Limber RSD window alone (the core's resolver requires nonlimber; the survey
    # assembly here adds the Limber window above the cutoff and the exact Kaiser term below it).
    if model not in ("none", "NLA", "TATT", "model"):
        raise ValueError("gaussian.ia must be none, NLA, TATT, or model")
    galaxies = choices.get("galaxies", "bias")
    if galaxies not in ("bias", "hod"):
        raise ValueError("gaussian.galaxies must be bias or hod")
    if galaxies == "hod" and rsd:
        raise ValueError("gaussian.galaxies hod takes no RSD (the data vector's HOD spectra have none)")
    connected = choices.get("hod_connected", "bias")
    if connected not in ("bias", "one_halo"):
        raise ValueError("gaussian.hod_connected must be bias or one_halo")
    if connected != "bias" and galaxies != "hod":
        raise ValueError("gaussian.hod_connected one_halo needs gaussian.galaxies hod")
    lens_noise = choices.get("lens_noise", "survey")
    if lens_noise not in ("survey", "hod"):
        raise ValueError("gaussian.lens_noise: must be survey or hod")
    if lens_noise != "survey" and galaxies != "hod":
        raise ValueError("gaussian.lens_noise: hod needs gaussian.galaxies hod")
    spectra = choices.get("spectra", "own")
    if spectra not in ("own", "model"):
        raise ValueError("gaussian.spectra must be own or model")
    if spectra == "model" and galaxies == "hod":
        raise ValueError("gaussian.spectra model takes the bias galaxies (the HOD's ratios are its own path)")
    result = {"nonlimber": nonlimber, "rsd": rsd, "ia": model}
    if galaxies == "hod":  # Only when set: the covariance runner's own resolver, on the path without a Model,
        result["galaxies"] = galaxies  # knows no such choice.
        if connected != "bias":
            result["hod_connected"] = connected
        if lens_noise != "survey":
            result["lens_noise"] = lens_noise
    if spectra != "own":  # Only when set, as galaxies.
        result["spectra"] = spectra
    for name in ("A1", "A2", "B_TA"):
        values = np.asarray(choices.get(name, 0.0), dtype=float)
        if values.ndim == 0:
            values = np.full(nsource, float(values))
        if values.shape != (nsource,) or not np.all(np.isfinite(values)):
            raise ValueError(f"gaussian.{name} needs a finite scalar or {nsource} values")
        if model in ("none", "model") and np.any(values != 0):
            raise ValueError("nonzero IA amplitudes require gaussian.ia=NLA or TATT (under model, the model's)")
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
        self.at_point = True  # False after a point `covariance_at` refused.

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
        if settings["cosmology"]["mnu"] != 0.0 and settings.get("neutrinos") != "cb":
            raise ValueError("the full halo forecast currently requires mnu=0 (or choices={'neutrinos': 'cb'})")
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

    def compute(self, space: str = None, rows: np.array = None, progress=None) -> dict:
        """Compute the covariance's parts.

        Parameters
        ----------
        space : str, optional
            "real" (the angular bins) or "fourier" (the E-mode bands `band_first` .. `band_last`); by default the
            model's (`layout.space`), and "real" without a model.
        rows : np.array, shape: `(nrow, 3)`, dtype: ``int32``, optional
            The (probe, field A, field B) rows to measure; every row of the layout by default.
        progress : callable, optional
            Called with (stage, elapsed seconds).

        Returns
        -------
        dict
            `gaussian`, `ssc`, `cng`, `total` (each `(ndata, ndata)`), the mean signals, the radial geometry, the
            coarse multipoles, the pair areas, the stages' times, the coordinate, and the resolved settings; and the
            super-sample part's factors, `ssc_shell` `(ndata, nshell)` (each entry's response to the long mode on
            each radial shell, the survey-mean subtraction included) and `ssc_weight` `(nshell,)` (the shell's dchi
            times the footprint's variance of the long mode there), with `ssc` = shell diag(weight) shell^T: a
            low-rank form for updates, and, as `shell @ g` with g_n ~ N(0, weight_n), the super-survey mode's
            contribution to a realization; and what the Gaussian part is made of, for mocks (`pycosmolike.mocks`):
            `field_spectra` `(nspectra, nfield, nfield)` (every pair of fields, lenses first, in the operators'
            convention, at the multipoles `spectra_ell`: every one, `ell`, or the nodes of the option
            `gaussian_nodes`), `b_spectra` (the sources' B modes from the alignments, or None), `noise` `(nfield,)`,
            `operators` `(4, nbin, nell)` (each probe's angular operator or the bands'), `ell` (2 to the highest
            multipole), and `nlens`. The object's `windows` `(nfield, nshell)` holds each field's window on the
            shells.

        With the setting `gaussian_nodes` (an option, real space; for example {"exact_lmax": 300, "per_decade": 400}),
        the spectra are computed at nodes only (every multipole up to exact_lmax and the non-Limber cutoff, then
        per_decade log-spaced a decade), and the Gaussian part's and the mean signals' sums over multipoles read them
        through cubic Lagrange weights in ln(l + 1/2), computed once from the operators and kept with them: at
        DC1's full accuracy, the Gaussian part within 2.7e-7 of sqrt(C_ii C_jj) of the exact sums (`docs/speed.md`).

        Three settings, each off by default, carry more of the data vector's model into the parts: `magnification`
        "model", the lenses' magnification in every part (without it, a nonzero one is refused); `alignments`
        "linear", the linear (NLA, or TATT's A1) alignment window in the super-sample and connected parts, beside the
        Gaussian part's own alignments; and `feedback`, the tables' baryonic suppression S(k, z) on the connected
        part's trispectrum, T S(k1) S(k2) (sqrt(S) for each leg). The super-sample response needs no such setting: it
        is the halo model's fractional response times the nonlinear power, which the tables already suppress.

        Two settings change the super-sample part alone. `tidal` "tree_level" adds the matter's response to the long
        mode's tidal field, R_K P/6 per shell, R_K = 8/7 - dln P/dln k at tree level (P the nonlinear power; Barreira,
        Krause & Schmidt 2018, arXiv:1711.07467, in the Limber limit of their Eq. 2.21, where the average over the
        transverse directions leaves 1/6); a galaxy leg takes its linear bias times the matter's, without a tidal bias
        of its own, and the survey means do not respond. `long_mode` takes the long mode's variance from the
        footprint's angular power ("footprint", the C's), from a disk of its area on the flat sky ("flat_sky"), or
        from the full sky's over the sky fraction ("full_sky"): `long_mode_variance`.

        Four more take the non-Gaussian parts as other codes and tests do. `response` "halo", the default, is the halo
        model's fractional response times the nonlinear power P: [(47/21 - (1/3) dln P_2h/dln k) P_2h + I12(k, k)]/
        (P_2h + I02(k, k)) P, P_2h = I11^2 P_lin (Takada & Hu 2013, arXiv:1302.6994, Eq. 44). "tree_level" replaces
        it by (47/21 - (1/3) dln P/dln k) P, without halo integrals (the growth and dilation terms of Li, Hu & Takada
        2014, arXiv:1401.0385); "tree_level_today" has the slope of today's power at every redshift, as
        CosmoCov does. `survey_mean` "local" takes the counts' response to their own mean shell by shell, -2 b P for
        clustering and -b P for galaxy-shear on each shell, as CosmoCov has it, in place of the projected spectra
        times each shell's mean ("projected"). `connected` "none" leaves the connected part at zero.
        `super_sample` "response_held" keeps the shells' responses, `ssc_shell`, of the first point computed, and moves
        only the long mode's variance and the shells' volumes (`ssc_weight`) from point to point: what is left of the
        super-sample part's change when the response does not follow (`held_shell`, None to take it anew).

        `sky` "flat" takes the angular bins' operators on the flat sky (`twopoint/angular.py`), in real space, in place
        of the full-sky ones ("curved", the C's); the pair areas are the footprint's in both.

        With the Gaussian choice `galaxies` "hod" (a prototype; the covariance made from a `Model` with
        `tracers.include_HOD_GX` 1 and Limber galaxy spectra), the galaxies follow the model's HOD: the Gaussian
        part's lens-lens and lens-source spectra are the covariance's own times the ratio of the model's HOD Limber
        spectra to the covariance's Limber ones (taken at 128 multipoles from the model's table's lowest, 20 at
        DC1's accuracy, linear in ln l between them, held outside), the lens-lens cross-bin spectra times the root
        of the two bins' auto ratios (the model has no cross-bin clustering); the super-sample and connected parts
        take each lens bin's linear bias as the HOD's large-scale bias (`bgal`) at the bin's mean redshift, their
        halo-model trispectrum and response staying those of matter times the linear bias. The result's
        `hod_bias` holds the biases, and `hod_ratio_gg` `(nell, nlens)` the auto ratios.

        Outside the mapped code, it corresponds to the covariance runner's `compute_forecast`
        (`cosmolike_notebook_utils/covariance/forecast.py`, its core), run after
        `pycosmolike.forecast.covariance_from_forecast` (or, for a covariance made without a model, the
        runner's `initialize_forecast`).
        """
        if not self.at_point:
            raise RuntimeError("Covariance.compute: the last point was refused; move it with covariance_at first")
        if space is None:
            space = "real" if self.model is None else str(self.model.cfg.layout.space)
        if space not in ("real", "fourier"):
            raise ValueError("space must be 'real' or 'fourier'")
        settings = self.settings
        if self.model is not None:  # The forecast's model, set up again if another took the globals since.
            self.model.activate()
        else:  # No model: the core's forecast installs its survey itself, superseding the active Model.
            if (settings.get("gaussian") or {}).get("galaxies", "bias") == "hod":
                raise ValueError("gaussian.galaxies hod needs a covariance made from a Model with "
                                 "tracers.include_HOD_GX 1")
            if (settings.get("gaussian") or {}).get("ia") == "model":
                raise ValueError("gaussian.ia model needs a covariance made from a Model (its alignments)")
            state.new_owner()  # A state of its own where a "swap" model's is installed, which stays as it is.
            pkg_settings.set_source_edge("shifted")  # The C's edge, whatever the last model set.
            ownership.claim()
            forecast = borrowed("cosmolike_notebook_utils.covariance.forecast")
            forecast.initialize_forecast(interface=self._bindings(), settings=settings, project=self.project)
        nsource = len(settings["source_density_arcmin2"])
        g = gaussian_model(gaussian=settings.get("gaussian", self.GAUSSIAN_DEFAULT), nsource=nsource)
        # The data vector's own spectra (the choice spectra "model"), computed while the globals are still its
        # model's: before the covariance's accuracy and alignment setters below.
        if g.get("spectra", "own") == "model" and space != "real":
            raise ValueError("gaussian.spectra model is an option of the real-space covariance")
        model_spectra = self._model_spectra_inputs() if g.get("spectra", "own") == "model" else None
        self._apply_setters(g)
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
        resolved["neutrinos"] = settings.get("neutrinos")
        resolved["area_sr"] = settings["area_deg2"]*(np.pi/180.0)**2
        resolved["edges_rad"] = settings["theta_edges_arcmin"]*np.pi/(180.0*60.0)
        if getattr(self, "_operators", None) is None:
            self._operators = {}  # The stages that do not depend on the point (`_survey`), kept between points.
        restore = None
        if model_spectra is not None:
            resolved["model_spectra"] = model_spectra
        from pycosmolike._translated.cosmolike.covariances import spectra_cov
        spectra_cov.NZ_AT_ZERO = settings.get("nz_at_zero", "refuse")
        try:  # The HOD's changes to the global biases are undone even if its noise or the covariance raises.
            if g.get("galaxies") == "hod":
                resolved["hod"], restore = self._hod_inputs(nlens, nsource)
                resolved["hod"]["connected"] = g.get("hod_connected", "bias")
                if g.get("lens_noise", "survey") == "hod":  # The HOD's own shot noise on the lens fields.
                    resolved["hod"]["noise"] = self._hod_lens_noise(nlens)
                    noise = noise.copy()
                    noise[:nlens] = resolved["hod"]["noise"]
            if settings.get("super_sample", "moves") == "response_held":
                resolved["held_shell"] = getattr(self, "held_shell", None)
            result = self._survey(cov, resolved, rows, noise, progress, space, cache=self._operators)
        finally:
            spectra_cov.NZ_AT_ZERO = "refuse"
            if restore is not None:
                restore()
        if g.get("galaxies") == "hod":
            result["hod_bias"] = resolved["hod"]["bias"]
            result["hod_ratio_gg"] = result.pop("_hod_ratio_gg")
            if "noise" in resolved["hod"]:
                result["hod_noise"] = resolved["hod"]["noise"]
            if "_hod_one_halo" in result:
                result["hod_one_halo"] = result.pop("_hod_one_halo")
        self.windows = result.pop("_windows", None)
        self.computed = result.pop("_computed", None)
        if "_model_spectra" in result:
            result["model_spectra"] = result.pop("_model_spectra")
        if space == "real":
            edges = settings["theta_edges_arcmin"]
            result["coordinate"] = np.sqrt(edges[:-1]*edges[1:])
            result["coordinate_label"] = r"$\theta\;[\mathrm{arcmin}]$"
        else:
            first, last = settings["band_first"], settings["band_last"]
            result["coordinate"] = np.sqrt(first*last)
            result["coordinate_label"] = r"$\ell$"
        if resolved.pop("held_shell", None) is None and settings.get("super_sample", "moves") == "response_held":
            self.held_shell = {"a": np.array(result["geometry"][0]), "shell": np.array(result["ssc_shell"])}
        result["settings"] = resolved
        self.result = result
        return result

    def _apply_setters(self, g: dict) -> None:
        """The core accuracy and the Gaussian part's alignment model (`g`, of `gaussian_model`), reapplied at every
        computation, as the core's layer does (the model wrote the same values): the setters the Roman module's
        bindings forward to, called directly, with the bindings' conversion of their arguments."""
        from pycosmolike._translated.cosmolike import generic_interface as gi
        _as_arrays(gi.init_accuracy_boost)(self.settings["core_accuracyboost"], self.settings["integration_accuracy"])
        if g["ia"] != "model":  # Under "model", the alignments are the model's, as its tracers set them.
            _as_arrays(gi.init_IA_fastpt)(1 if g["ia"] == "TATT" else 0, 2, 0)
            _as_arrays(gi.set_nuisance_IA)(g["A1"], g["A2"], g["B_TA"])

    LIMBER_BATCH = 512  # Multipoles per call of the covariance's Limber spectra (storage only).
    HOD_NODES = 128  # The multipoles at which the model's HOD spectra are taken (`galaxies` "hod").

    def _hod_inputs(self, nlens: int, nsource: int):
        """The model's HOD Limber spectra at HOD_NODES multipoles and each lens bin's large-scale HOD bias, set as
        the linear bias the covariance's windows take; returns them and a function that restores the biases."""
        from pycosmolike._translated.cosmolike import bias, cosmo2D, halo, redshift_spline, structs
        model = self.model
        if model is None or int(model.cfg.tracers.include_HOD_GX) != 1:
            raise ValueError("gaussian.galaxies hod needs a covariance made from a Model with tracers.include_HOD_GX 1")
        if model.cfg.twopoint.adopt_limber_gs != 1 or model.cfg.twopoint.adopt_limber_gg != 1:
            raise ValueError("gaussian.galaxies hod needs the model's Limber galaxy spectra (adopt_limber_gs/gg 1)")
        if int(structs.like.galaxy_bias_model[0]) != bias.B1_PER_BIN:
            raise ValueError("gaussian.galaxies hod needs a linear bias per bin (like.galaxy_bias_model[0])")
        lowest = max(float(structs.limits.LMIN_tab), 2.0)
        nodes = np.unique(np.rint(np.geomspace(lowest, float(structs.Ntable.LMAX), self.HOD_NODES)))
        gg = np.array([[cosmo2D.C_gg_tomo_limber(float(node), i, i) for i in range(nlens)] for node in nodes])
        gs = np.array([[[cosmo2D.C_gs_tomo_limber(float(node), i, j) for j in range(nsource)] for i in range(nlens)]
                       for node in nodes])
        b = np.array([halo.bgal(i, 1.0/(1.0 + redshift_spline.zmean(i))) for i in range(nlens)])
        saved = structs.nuisance.gb[0, :nlens].copy()
        structs.nuisance.gb[0, :nlens] = b

        def restore():
            structs.nuisance.gb[0, :nlens] = saved

        return {"nodes": nodes, "gg": gg, "gs": gs, "bias": b}, restore

    HOD_NOISE_NZ = 4000  # The redshifts of the HOD's shot-noise integral (`_hod_lens_noise`), over the lens n(z).
    HOD_NOISE_MARGIN = 0.1  # The integral's range past the lens table's, on each side, as a fraction of its width.
    HOD_NOISE_ZMIN = 1e-4  # The integral's lowest redshift, where chi is not 0.

    @classmethod
    def _hod_lens_noise(cls, nlens: int) -> np.array:
        """Each lens bin's shot noise from the HOD's own density, per steradian:
        N_i = int dz n_i(z)^2 (H/H0)(z) / (chi(z)^2 ngal_i(z)), with n_i the bin's normalized n(z) as the windows take
        it (`nz_lens_photoz`), chi in c/H0, and ngal_i the HOD's comoving density in (c/H0)^-3 (`ngal`); over the
        lens table's redshifts widened by 10% on each side (where the photo-z shifts move it), on HOD_NOISE_NZ
        points, the trapezoid rule where n_i and ngal_i are positive. For an HOD whose density follows the bin's
        n(z) with N galaxies per steradian, N_i = 1/N, the survey's form.

        """

        from pycosmolike._translated.cosmolike import cosmo3D, halo, redshift_spline, structs
        zall = structs.redshift.clustering_zdist_zall
        low, high = float(zall[structs.RANGE_MIN]), float(zall[structs.RANGE_MAX])
        width = high - low
        margin = cls.HOD_NOISE_MARGIN*width
        z = np.linspace(max(low - margin, cls.HOD_NOISE_ZMIN), high + margin, cls.HOD_NOISE_NZ)
        a = 1.0/(1.0 + z)
        h = np.array([cosmo3D.hoverh0(float(x)) for x in a])
        chi = np.array([cosmo3D.chi(float(x)) for x in a])
        noise = np.empty(nlens, dtype=float)
        for i_lens in range(nlens):
            n = np.array([redshift_spline.nz_lens_photoz(float(x), i_lens) for x in z])
            density = np.zeros_like(z)
            inside = np.flatnonzero(n > 0)
            density[inside] = [halo.ngal(i_lens, float(a[k])) for k in inside]
            integrand = np.zeros_like(z)
            good = (n > 0) & (density > 0)
            integrand[good] = n[good]**2*h[good]/(chi[good]**2*density[good])
            if not np.any(good):
                raise ValueError(f"gaussian.lens_noise: hod, but the HOD has no galaxies in lens bin {i_lens}")
            noise[i_lens] = np.trapezoid(integrand, z)
        return noise

    def _model_spectra_inputs(self) -> dict:
        """The data vector's own spectra, as its real-space sums read them: its model's vector computed (at the
        covariance's point and tables), then the multipole arrays of its sums copied, C_EE of every shear pair, C_gs
        of every lens-source pair kept, and C_gg of every lens bin (each with what the vector puts in it: alignments,
        non-Limber parts, RSD; without the shear calibration, which both apply after)."""
        model = self.model
        if model is None:
            raise ValueError("gaussian.spectra model needs a covariance made from a Model")
        if model.cfg.layout.space != "real":
            raise ValueError("gaussian.spectra model is an option of the real-space covariance")
        model.require_active("compute (gaussian.spectra model)")
        model.compute_data_vector()
        tp, layout = model.two_point, model.layout
        kept = tp._kept
        return {"lmax": int(tp.lmax), "lmin": int(tp.LMIN),
                "ss": (np.array(layout.shear_pairs), np.array(kept["xi"][0])),
                "gs": (np.array(layout.ggl_pairs), np.array(kept["gt"])),
                "gg": (np.array(layout.clustering_pairs), np.array(kept["w"]))}

    @staticmethod
    def _model_spectra(spectra: np.array, ell: np.array, inputs: dict, nlens: int) -> tuple:
        """The spectra with the data vector's own (`_model_spectra_inputs`) at every multipole its sums read (below
        its lmax), for every pair it computes; the other pairs (cross-bin clustering, the lens-source pairs it
        excludes) and the multipoles above keep the covariance's own. Returns them and, per block, the largest
        fractional difference of the replaced entries from the covariance's own, with the pairs replaced."""
        out = spectra.copy()
        inside = ell < inputs["lmax"]
        index = ell[inside].astype(int)
        if not np.array_equal(index, ell[inside]):
            raise ValueError("gaussian.spectra model needs integer multipoles")
        record = {"lmax": inputs["lmax"], "lmin": inputs["lmin"]}
        for block, (a_offset, b_offset) in (("ss", (nlens, nlens)), ("gs", (0, nlens)), ("gg", (0, 0))):
            pairs, cl = inputs[block]
            pairs = np.asarray(pairs).reshape(len(pairs), -1)
            worst = worst_local = 0.0
            where = where_peak = None
            for n, pair in enumerate(pairs):
                a = int(pair[0]) + a_offset
                b = int(pair[1] if pair.size > 1 else pair[0]) + b_offset
                own = spectra[inside, a, b]
                new = cl[n][index]
                scale = np.abs(own).max()
                if scale > 0:
                    if np.max(np.abs(new - own))/scale > worst:
                        worst = float(np.max(np.abs(new - own))/scale)
                        where_peak = (tuple(int(x) for x in pair), float(ell[inside][np.argmax(np.abs(new - own))]))
                    large = np.abs(own) > 1e-3*scale
                    fraction = np.abs(new[large]/own[large] - 1)
                    if fraction.max() > worst_local:
                        worst_local = float(fraction.max())
                        where = (tuple(int(x) for x in pair), float(ell[inside][large][np.argmax(fraction)]))
                out[inside, a, b] = new
                out[inside, b, a] = new
            record[block] = {"pairs": int(len(pairs)), "largest_difference_of_the_largest": worst,
                             "largest_fraction_above_1e-3_of_the_largest": worst_local,
                             "where_pair_and_ell": where, "where_of_the_largest_difference": where_peak}
        return out, record

    @staticmethod
    def band_centers_hold(ell: np.array, settings: dict):
        """The function that holds each band's spectra at its center (the setting fourier_bands "centers"): within
        band b, every multipole takes the spectra at `settings["band_centers"][b]`, interpolated linearly in ln l
        between the two integers around it (the spectra are computed at the integers)."""
        if settings.get("band_centers") is None:
            raise ValueError("fourier_bands centers needs the settings' band_centers")
        centers = np.asarray(settings["band_centers"], dtype=float)
        first, last = np.asarray(settings["band_first"]), np.asarray(settings["band_last"])
        if centers.shape != first.shape:
            raise ValueError("band_centers needs one center per band")
        if np.any(centers < first) or np.any(centers > last):
            raise ValueError("band_centers: each center must lie in its band")
        start = int(ell[0])

        def hold(spectra):
            out = spectra.copy()
            for c, lo, hi in zip(centers, first, last):
                f = int(np.floor(c))
                t = (np.log(c) - np.log(f))/(np.log(f + 1) - np.log(f))
                value = spectra[f - start] if t == 0 else \
                    spectra[f - start] + t*(spectra[f + 1 - start] - spectra[f - start])
                out[lo - start:hi + 1 - start] = value
            return out

        return hold

    @staticmethod
    def _hod_apply(spectra: np.array, limber: np.array, ell: np.array, hod: dict, nlens: int):
        """The spectra with the HOD's ratios applied to the lens-lens and lens-source blocks; returns them and the
        auto ratios (nell, nlens)."""
        nodes = hod["nodes"]
        index = np.minimum(np.searchsorted(ell, nodes), ell.size - 1)  # The nodes among the multipoles, by value.
        inside = ell[index] == nodes
        nodes, index = nodes[inside], index[inside]
        x, grid = np.log(nodes), np.log(ell)
        out = spectra.copy()
        auto = np.empty((ell.size, nlens))
        for i in range(nlens):
            auto[:, i] = np.interp(grid, x, hod["gg"][inside, i]/limber[index, i, i])
        for i in range(nlens):
            for j in range(nlens):
                out[:, i, j] *= np.sqrt(auto[:, i]*auto[:, j])
            for j in range(hod["gs"].shape[2]):
                cov_node = limber[index, i, nlens + j]
                scale = np.abs(limber[:, i, nlens + j]).max()
                hod_node = hod["gs"][inside, i, j]
                if scale > 0 and np.all(np.abs(cov_node) > 1e-6*scale) and np.all(hod_node != 0):
                    ratio = np.interp(grid, x, hod_node/cov_node)
                else:  # A pair with almost no signal (a source in front of the lens), or one the model's
                    # `test_zoverlap` excludes (its HOD spectrum 0, while the covariance's own is not): the lens's
                    # bias ratio.
                    ratio = np.sqrt(auto[:, i])
                out[:, i, nlens + j] *= ratio
                out[:, nlens + j, i] *= ratio
        return out, auto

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

    # The tree-level terms' coefficients of the halo response (the growth and dilation terms of
    # halo_response_cov, cosmolike/covariances/non_gaussian_cov.c, as the core's layer passes them).
    RESPONSE_GROWTH = 47.0/21.0
    RESPONSE_DILATION = 1.0/3.0
    TODAY = 0.9999  # The scale factor of today's nonlinear power, inside its table.
    TIDAL_GROWTH = 8.0/7.0  # The tree-level tidal response's growth term (Barreira, Krause & Schmidt 2018).
    MATTER_BATCH = 8  # Radial shells per call of the halo moments.

    @staticmethod
    def gaussian_nodes(ell_min: int, ell_max: int, exact_lmax: int, per_decade: int) -> np.array:
        """The multipoles of the option `gaussian_nodes` (before the HOD's are added): every integer from ell_min to
        exact_lmax, then about per_decade a decade, log-spaced and rounded, up to ell_max (included)."""
        exact_lmax = int(min(max(exact_lmax, ell_min), ell_max))
        low = np.arange(int(ell_min), exact_lmax + 1)
        if exact_lmax >= ell_max:
            return low.astype(np.int64)
        count = max(2, int(np.ceil(per_decade*np.log10(ell_max/exact_lmax))) + 1)
        high = np.rint(np.geomspace(exact_lmax, ell_max, count)).astype(np.int64)
        return np.unique(np.concatenate([low, high])).astype(np.int64)

    @classmethod
    def _spectra_nodes(cls, settings, choice, ell_max) -> np.array:
        """The nodes of the option `gaussian_nodes` ({"exact_lmax": 300, "per_decade": 400} by default): every
        multipole up to exact_lmax and the non-Limber cutoff, so that the non-Limber and Kaiser terms see the same
        multipoles as without the option, then log-spaced; with the HOD's nodes, which `_hod_apply` reads."""
        if not isinstance(choice, dict) or set(choice) - {"exact_lmax", "per_decade"}:
            raise ValueError("gaussian_nodes must be a dict with exact_lmax and per_decade")
        exact_lmax = int(choice.get("exact_lmax", 300))
        per_decade = int(choice.get("per_decade", 400))
        if exact_lmax < 2 or per_decade < 2:
            raise ValueError("gaussian_nodes: exact_lmax and per_decade must be at least 2")
        exact_lmax = max(exact_lmax, int(settings.get("nonlimber_lmax") or 0))
        nodes = cls.gaussian_nodes(2, int(ell_max), exact_lmax, per_decade)
        hod = settings.get("hod")
        if hod is not None:
            extra = np.asarray(hod["nodes"]).astype(np.int64)
            nodes = np.unique(np.concatenate([nodes, extra[(extra >= 2) & (extra <= ell_max)]]))
        if len(nodes) < 4:
            raise ValueError("gaussian_nodes: at least four nodes are needed")
        return nodes

    @staticmethod
    def _node_weights(kernels, nodes, cache, key) -> tuple:
        """The operators' weights on the nodes (kept in `cache` with the operators): `pair_weights`
        [npair][nnode][nbin][nbin], for the Gaussian blocks (each multipole's cubic Lagrange weights in ln(l + 1/2) on
        its four nearest nodes, over 2l + 1: `kernels/covariance.py`, `_gaussian_pair_weights_nb`), and
        `single_weights` [4][nbin][nnode], sum_l K_p[bin](l) times the same weights without 1/(2l + 1), for the mean
        signals."""
        from scipy import sparse
        from pycosmolike.kernels.covariance import _gaussian_pair_weights_nb
        nodes = np.asarray(nodes, dtype=np.int64)
        weights_key = (key, nodes.tobytes())
        if cache is not None and cache.get("node_weights_key") == weights_key:
            return cache["node_weights"]
        nprobe, nbin, nell = kernels.shape
        if nprobe != 4 or nodes[0] != 2 or nodes[-1] != nell + 1:
            raise ValueError("gaussian_nodes: the nodes must span the operators' multipoles")
        ell = np.arange(2, nell + 2, dtype=float)
        x, xn = np.log(ell + 0.5), np.log(nodes + 0.5)
        lower = np.searchsorted(nodes, ell, side="right") - 1
        start = np.clip(lower - 1, 0, len(nodes) - 4).astype(np.int64)
        lagrange = np.ones((nell, 4))
        for k in range(4):
            for m in range(4):
                if m != k:
                    lagrange[:, k] *= (x - xn[start + m])/(xn[start + k] - xn[start + m])
        pairs = np.array([(p, q) for p in range(4) for q in range(p, 4)], dtype=np.int64).ravel()
        pair_weights = np.empty((len(pairs)//2, len(nodes), nbin, nbin))
        flat = np.ascontiguousarray(kernels.reshape(4*nbin, nell))
        _gaussian_pair_weights_nb(flat, nbin, start, np.ascontiguousarray(lagrange/(2.0*ell + 1.0)[:, None]), pairs,
                                  pair_weights)
        columns = (start[:, None] + np.arange(4)[None, :]).ravel()
        rows_ = np.repeat(np.arange(nell), 4)
        stencil = sparse.csr_matrix((lagrange.ravel(), (rows_, columns)), shape=(nell, len(nodes)))
        single_weights = np.asarray((sparse.csr_matrix(flat) @ stencil).todense()).reshape(4, nbin, len(nodes))
        result = (pair_weights, single_weights)
        if cache is not None:
            cache.update(node_weights_key=weights_key, node_weights=result)
        return result

    @staticmethod
    def _gaussian_compressed(signal, b_signal, noise, rows, pair_weights, pair_area, settings) -> np.array:
        """The real-space Gaussian part under the option `gaussian_nodes` (the package's own): the harmonic weight
        (2l + 1) G(l), smooth in l, read at the nodes and interpolated between them by cubic Lagrange polynomials in
        ln(l + 1/2), so that each block is sum_n W_n G_n with the operators' pair weights (`_node_weights`); exact
        where the nodes are every multipole. The same terms as `covariance_gaussian_real` (its B modes and the pure
        noise on the diagonal included); `signal` and `b_signal` [nnode][nfield][nfield] at the nodes."""
        from pycosmolike.kernels.covariance import _gaussian_matrix_compressed_nb
        from pycosmolike.support import accel
        nnode, nfield = signal.shape[0], signal.shape[1]
        nbin = pair_weights.shape[2]
        pair_index = np.empty(16, dtype=np.int64)
        for k, (p, q) in enumerate((p, q) for p in range(4) for q in range(p, 4)):
            pair_index[4*p + q] = k
            pair_index[4*q + p] = k if p == q else -1 - k

        def flat(spectra):
            return np.ascontiguousarray(np.transpose(spectra, (1, 2, 0)).reshape(nfield*nfield, nnode))

        nobs = len(rows)
        tasks = np.array([(r, q) for r in range(nobs) for q in range(r, nobs)], dtype=np.int64).ravel()
        out = np.empty((nobs*nbin, nobs*nbin))
        has_b = b_signal is not None
        _gaussian_matrix_compressed_nb(tasks, np.ascontiguousarray(np.asarray(rows, dtype=np.int64).ravel()),
                                       flat(signal), flat(b_signal) if has_b else np.zeros((1, 1)), has_b,
                                       np.asarray(noise, dtype=float), pair_weights, pair_index, nbin, nfield,
                                       settings["area_sr"]/(4.0*np.pi), np.asarray(pair_area, dtype=float),
                                       accel.threads(), out)
        return out

    @classmethod
    def _second_order_operators(cls, settings, nlens) -> list:
        """The operators of `covariance/nonlinear.py` that the choices `nonlinear_bias` and `alignments` "tatt" turn on
        and whose amplitudes are not all zero at this point."""
        from pycosmolike._translated.cosmolike import structs
        nuisance, out = structs.nuisance, []
        if settings.get("nonlinear_bias") == "tree_level":
            out += [name for name, slot in (("b2", 1), ("bs2", 2)) if np.any(nuisance.gb[slot, :nlens] != 0.0)]
        if settings.get("alignments") == "tatt" and nuisance.IA_MODEL == 1:  # With NLA, "linear" is all there is.
            nsource = structs.redshift.shear_nbin
            a1, a2, bta = (np.any(nuisance.ia[slot, :nsource] != 0.0) for slot in range(3))
            out += ["bta"]*bool(a1 and bta) + ["c2"]*bool(a2)
        return out

    @classmethod
    def _matter_tables(cls, cov, settings, geometry, coarse_ell, transform, mask_nell, progress=None,
                       second_order=()) -> dict:
        """The matter trispectrum and response of each radial shell, projected on the compressed operators before
        the tracers' windows: `projected` [ntransform][ntransform][nshell] in (c/H0)^9, `response` [ntransform][nshell]
        in (c/H0)^3, and the mask modes' linear power `long_power` [nshell][mask_nell] in (c/H0)^3 (halo moments,
        tree-level angular averages, the halo trispectrum, and the response by the C covariance code); `times_s`, the
        seconds spent on each term: the halo moments both terms share, the connected part's trispectrum (the tree
        averages, the halo trispectrum, and its projection), the super-sample part's response (the moments at the
        shifted wavenumbers, the response, and its projection), and the mask modes' power. With the setting `tidal`,
        also `tidal` [ntransform][nshell], the response to the long mode's tidal field over 6, as `response`.

        Outside the mapped code, it corresponds to the covariance runner's `_matter_covariance_tables`
        (`cosmolike_notebook_utils/covariance/survey.py`, its core).
        """
        cb = settings.get("neutrinos") == "cb"
        if settings["mnu"] != 0.0 and not cb:
            raise ValueError("matter covariance tables require mnu=0 (or choices={'neutrinos': 'cb'})")
        if not np.isfinite(settings["response_step"]) or settings["response_step"] <= 0:
            raise ValueError("response_step must be finite and positive")
        if settings.get("response", "halo") not in ("halo", "tree_level", "tree_level_today"):
            raise ValueError("response must be 'halo', 'tree_level', or 'tree_level_today', not "
                             f"{settings['response']!r}")
        if settings.get("tidal") not in (None, "tree_level"):
            raise ValueError(f"tidal must be None or 'tree_level', not {settings['tidal']!r}")
        # Massive neutrinos (the option neutrinos "cb", not in the C): the halo model is the cold matter's (CDM and
        # baryons), as the C's halo moments already are (their mass function on sigma_cb and rho_cb), with every
        # linear power it reads the cold matter's (P_cb, the tables' lnP_linear_cb): the halo moments, the tree-level
        # averages, the trispectrum's and the response's linear inputs. Free-streaming neutrinos are taken as smooth
        # below the shells' scales, delta_m = f_cb delta_cb with f_cb = Omega_cb/Omega_m, so the connected part's
        # matter trispectrum is f_cb^4 T_cb, and the response transfers the cold halo model's fractional response to
        # the total nonlinear P_mm (the fractional transfer, unchanged), which is f_cb^2 dP_cb/d delta_b. The long
        # mode's power over the footprint stays the total matter's linear P. With mnu = 0, P_cb is P and f_cb is 1:
        # the two coincide, and the default's tables are read (the covariance is the default's bit for bit).
        from pycosmolike._translated.cosmolike import structs
        cosmology = structs.cosmology
        total_linear = cosmology.lnPL
        cold_linear = total_linear
        f_cb = 1.0
        if cb and cosmology.Omega_nu != 0.0:  # Massless: the cold and total matter coincide, the default's tables.
            from pycosmolike._translated.cosmolike import cosmo3D
            if cosmology.lnPL_cb is not None:  # In lnPL's layout, its axes in the last row and column.
                nk, nz = cosmology.lnPL_nk, cosmology.lnPL_nz
                cold_linear = total_linear.copy()
                cold_linear[:nk, :nz] = cosmology.lnPL_cb[:nk, :nz]
            f_cb = cosmo3D.omega_halo_field()/cosmology.Omega_m
            cosmo3D.sigma2_fields_build()  # Both fields' variances from their own tables, before any swap.
        try:
            return cls._matter_tables_fields(cov, settings, geometry, coarse_ell, transform, mask_nell, progress,
                                             cosmology, total_linear, cold_linear, f_cb, second_order)
        finally:
            cosmology.lnPL = total_linear

    @classmethod
    def _matter_tables_fields(cls, cov, settings, geometry, coarse_ell, transform, mask_nell, progress, cosmology,
                              total_linear, cold_linear, f_cb, second_order=()) -> dict:
        """`_matter_tables`' work, the halo model's linear power read from `cold_linear` and the long mode's from
        `total_linear` (the same array without the option neutrinos "cb"), the connected part scaled by f_cb^4."""
        nnode = geometry.shape[1]
        projected = np.empty((len(transform), len(transform), nnode))
        response = np.empty((len(transform), nnode))
        tidal = None if settings.get("tidal") is None else np.empty_like(response)
        matter_power = None if settings.get("survey_mean", "projected") == "projected" and not second_order \
            else np.empty_like(response)
        connected = second_order and settings.get("connected", "halo") != "none"
        if connected:
            from pycosmolike.covariance.nonlinear import tree_tables
            damping = np.full((len(coarse_ell), nnode), f_cb**2)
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
        suppression = None if settings.get("feedback") is None else cls.feedback_suppression(settings["feedback"])
        mask_modes = np.arange(mask_nell)+0.5
        times = dict.fromkeys(("halo_moments", "trispectrum_connected", "response_super_sample", "mask_power"), 0.0)
        clock = time.perf_counter
        for begin in range(0, nnode, cls.MATTER_BATCH):
            end = min(begin+cls.MATTER_BATCH, nnode)
            scale_factor = geometry[0, begin:end].copy()
            wave = modes[None, :]/geometry[2, begin:end, None]
            tick = clock()
            cosmology.lnPL = cold_linear
            single, moments = cov.covariance_halo_moments(a=scale_factor, k=wave, lnm_edges=settings["lnm_edges"],
                                                          nquad=settings["halo_mass_nquad"])
            times["halo_moments"] += clock()-tick
            tick = clock()
            shifted_k = wave[:, :, None]*shift
            shifted_single, unused = cov.covariance_halo_moments(a=scale_factor, k=shifted_k.reshape(end-begin, -1),
                                                                 lnm_edges=settings["lnm_edges"],
                                                                 nquad=settings["halo_mass_nquad"],
                                                                 pair_moments=False)
            shifted_single = shifted_single.reshape(shifted_k.shape)
            times["response_super_sample"] += clock()-tick
            for row, node in enumerate(range(begin, end)):
                a = scale_factor[row]
                distance = geometry[2, node]
                k = wave[row]
                tick = clock()
                linear = cov.covariance_power(a=a, k=k, linear=True)
                times["halo_moments"] += clock()-tick
                tick = clock()
                pk = np.array([linear[first], linear[second]])
                angular = cov.covariance_tree_averages_logk(k=np.array([k[first], k[second]]), pk=pk, corner=corner,
                                                            weight=angle_weight, a=a, log10s=log_magnitude,
                                                            shift=-np.log10(distance))
                terms = cov.covariance_halo_trispectrum(pk=pk, i11=np.array([single[row, first], single[row, second]]),
                                                        moments=np.ascontiguousarray(moments[:, row]), tree=angular)
                trispectrum = np.empty((len(k), len(k)))
                total = np.sum(terms, axis=0)
                if f_cb != 1.0:
                    total = total*f_cb**4
                if suppression is not None:  # sqrt(S) for each of the four legs, (k1, -k1, k2, -k2).
                    s = suppression(k, 1.0/a-1.0)
                    total = total*s[first]*s[second]
                trispectrum[first, second] = total
                trispectrum[second, first] = total
                half = cov.covariance_project(left=transform, right=trispectrum, weight=unit_weight)
                projected[:, :, node] = cov.covariance_project(left=half, right=transform, weight=unit_weight)
                if connected and suppression is not None:
                    damping[:, node] *= suppression(k, 1.0/a-1.0)
                times["trispectrum_connected"] += clock()-tick
                tick = clock()
                shifted_power = cov.covariance_power(a=a, k=shifted_k[row], linear=True)
                two_halo = shifted_single[row]**2*shifted_power
                slope = np.log(two_halo[:, 1]/two_halo[:, 0])
                slope /= 2*settings["response_step"]
                cosmology.lnPL = total_linear  # The target: the total matter's nonlinear power.
                target = cov.covariance_power(a=a, k=k, linear=False)
                cosmology.lnPL = cold_linear
                dimensional = cov.covariance_halo_response(
                    inputs=np.array([linear, target, single[row], moments[0, row, diagonal], moments[1, row, diagonal],
                                     slope]),
                    growth_coefficient=cls.RESPONSE_GROWTH, dilation_coefficient=cls.RESPONSE_DILATION,
                    fractional=True)[1]
                if settings.get("response", "halo") != "halo":  # Growth and dilation of the nonlinear power.
                    if settings["response"] == "tree_level":
                        tilt = np.gradient(np.log(target), np.log(modes))
                    else:  # The slope of today's nonlinear power at the same k.
                        cosmology.lnPL = total_linear
                        tilt = np.gradient(np.log(cov.covariance_power(a=cls.TODAY, k=k, linear=False)), np.log(modes))
                        cosmology.lnPL = cold_linear
                    dimensional = (cls.RESPONSE_GROWTH-cls.RESPONSE_DILATION*tilt)*target
                response[:, node] = cov.covariance_project(left=transform, right=dimensional[None, :],
                                                           weight=unit_weight)[:, 0]
                if tidal is not None:
                    slope = np.gradient(np.log(target), np.log(modes))
                    leg = np.ascontiguousarray((cls.TIDAL_GROWTH-slope)*target/6.0)
                    tidal[:, node] = cov.covariance_project(left=transform, right=leg[None, :],
                                                            weight=unit_weight)[:, 0]
                if matter_power is not None:
                    matter_power[:, node] = cov.covariance_project(left=transform, right=target[None, :],
                                                                   weight=unit_weight)[:, 0]
                times["response_super_sample"] += clock()-tick
                tick = clock()
                cosmology.lnPL = total_linear
                long_power[node] = cov.covariance_power(a=a, k=mask_modes/distance, linear=True)
                cosmology.lnPL = cold_linear
                times["mask_power"] += clock()-tick
                if progress is not None and node % 32 == 0:
                    progress(node+1, nnode)
        if connected:  # The second-order operators' tree-level terms, on every shell together.
            tick = clock()
            cosmology.lnPL = cold_linear
            tables = tree_tables(modes, geometry[2], lambda node, q: cov.covariance_power(
                a=float(geometry[0, node]), k=np.ascontiguousarray(q), linear=True), corner, angle_weight,
                ["F2", *second_order], transform, damping)
            times["trispectrum_connected"] += clock()-tick
        return {"projected": projected, "response": response, "long_power": long_power, "times_s": times,
                **({} if tidal is None else {"tidal": tidal}),
                **({} if matter_power is None else {"matter_power": matter_power}),
                **({} if not connected else {"second_order": tables})}

    @staticmethod
    def feedback_suppression(table: dict) -> "callable":
        """S(k, z) of the tables' `feedback` entry (`FeedbackProvider`: `log10k`, of k in h/Mpc, `z`, and `lnS`
        [nk][nz]) as a function of k in H0/c (an array) and z (a number): ln S linear in log10 k and z, held at the
        table's edges."""
        order = np.argsort(table["z"])
        z_nodes, log10k = np.asarray(table["z"])[order], np.asarray(table["log10k"])
        columns = np.asarray(table["lnS"])[:, order]

        def suppression(k, z):
            j = int(np.clip(np.searchsorted(z_nodes, z, side="right")-1, 0, len(z_nodes)-2))
            t = min(max((z-z_nodes[j])/(z_nodes[j+1]-z_nodes[j]), 0.0), 1.0)
            lns = (1.0-t)*columns[:, j]+t*columns[:, j+1]
            return np.exp(np.interp(np.log10(np.asarray(k)/HUBBLE_DISTANCE), log10k, lns))
        return suppression

    @classmethod
    def _footprint_and_operators(cls, cov, settings, space, ell, ell_max) -> tuple:
        """The footprint's angular power, the pair areas (real space), and the angular operators (or the bands' and
        `bands`), none of which depends on the point: (mask, pair_area, kernels [4][nbin][nell], bands or None)."""
        mask = footprint_power(settings)
        pair_area = np.empty(0)
        bands = None
        if space == "real":
            operators = cov.covariance_realspace_operator(edges_rad=settings["edges_rad"], ell_max=ell_max,
                                                          nquad=settings["angle_nquad"])
            mask_operator = cov.covariance_realspace_operator(edges_rad=settings["edges_rad"],
                                                              ell_max=settings["mask_ell_max"],
                                                              nquad=settings["angle_nquad"])
            pair_area = cov.covariance_mask_pair_area(edges_rad=settings["edges_rad"], mask_cl=mask,
                                                      area_sr=settings["area_sr"],
                                                      scalar_kernel=np.ascontiguousarray(mask_operator[3]))
            if settings.get("sky", "curved") == "flat":  # The pair areas stay the footprint's own.
                from pycosmolike.twopoint.angular import flat_sky_operators
                operators = flat_sky_operators(settings["edges_rad"], ell_max)
            kernels = np.ascontiguousarray(operators[:, :, 2:])
        else:
            first_band, last_band = np.asarray(settings["band_first"]), np.asarray(settings["band_last"])
            bands = cov.covariance_bandpower_operator(first=np.ascontiguousarray(first_band, dtype=np.int32),
                                                      last=np.ascontiguousarray(last_band, dtype=np.int32),
                                                      ell_min=2, nell=len(ell))
            kernels = np.repeat(bands[None, :, :], repeats=4, axis=0)
        return mask, pair_area, kernels, bands

    @classmethod
    def _survey(cls, cov, settings, rows, noise, progress, space, cache=None) -> dict:
        """The parts on the measured rows: the spectra of every pair of fields (Limber, with the Gaussian part's
        alignments and non-Limber correction where chosen), the angular (or band) operators and the footprint, the
        Gaussian part, the mean signals, the shared matter tables, then the super-sample part (the shells' responses
        minus the survey-mean subtraction, weighted by the footprint's variance) and the connected part.

        Outside the mapped code, it corresponds to the covariance runner's `_survey_covariance`
        (`cosmolike_notebook_utils/covariance/survey.py`, its core).
        """
        if settings["mnu"] != 0.0 and settings.get("neutrinos") != "cb":
            raise ValueError("the full halo matter model currently requires mnu=0 (or choices={'neutrinos': 'cb'})")
        if not np.isfinite(settings["response_step"]) or settings["response_step"] <= 0:
            raise ValueError("response_step must be finite and positive")
        if rows.ndim != 2 or rows.shape[1] != 3 or rows.dtype.kind not in "iu":
            raise ValueError("rows must contain integer (probe,A,B) triplets")
        if space == "fourier" and np.any(rows[:, 0] == 1):
            raise ValueError("Fourier rows must omit xi-: retain E-E only once")
        if np.any(rows < 0) or np.any(rows[:, 0] > 3):
            raise ValueError("field IDs must be nonnegative and probe IDs in 0..3")
        nodes_choice = settings.get("gaussian_nodes")
        if nodes_choice is not None and space != "real":
            raise ValueError("gaussian_nodes is an option of the real-space covariance")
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
        # The multipoles of the spectra: every one, or under the option gaussian_nodes its nodes (every multipole up
        # to the non-Limber cutoff and exact_lmax, then log-spaced, with the HOD's nodes), the operators kept whole.
        grid = ell if nodes_choice is None else cls._spectra_nodes(settings, nodes_choice, ell_max).astype(float)
        snapshot = cls._limber_spectra(cov, ell=grid, a_edges=settings["a_edges"], nquad=settings["radial_nquad"],
                                       nwindow=settings["nwindow"], include_ia=False, include_rsd=False, linear=False)
        geometry = snapshot["geometry"]
        base = snapshot["windows"]
        nlens = snapshot["nlens"]
        magnified = bool(np.any(base[1, :nlens] != 0.0))
        if magnified and settings.get("magnification") != "model":
            raise ValueError("this separable survey assembly needs zero magnification (or the option magnification: "
                             "model)")
        if magnified and settings.get("hod") is not None:
            raise ValueError("magnification: model takes the bias galaxies, not the HOD's")
        if len(noise) != base.shape[1]:
            raise ValueError("noise count must match the initialized field count")
        if np.any(rows[:, 1:] >= base.shape[1]):
            raise ValueError("an observable field ID exceeds the initialized count")
        lensing_spectra = snapshot["spectra"]  # Zero-IA Limber: the super-sample part's mean signal.
        model = settings.get("gaussian", cls.GAUSSIAN_DEFAULT)
        rsd = bool(model.get("rsd", False))
        if model["ia"] != "none":
            snapshot = cls._limber_spectra(cov, ell=grid, a_edges=settings["a_edges"], nquad=settings["radial_nquad"],
                                           nwindow=settings["nwindow"], include_ia=True, include_rsd=False,
                                           linear=False)
        limber = snapshot["spectra"]  # The Limber spectra (the alignments as chosen), before the non-Limber part.
        # One multipole's Limber spectra and the windows, by which `covariance.cmb` knows this computation's point.
        near = int(np.argmin(np.abs(grid-100.0)))
        computed = {"ell": float(grid[near]), "spectra": limber[near].copy(), "windows": snapshot["windows"].copy()}
        aligned = settings.get("alignments", "none") in ("linear", "tatt") and model["ia"] != "none"
        if aligned:  # The linear alignment window in the super-sample and connected parts too, and in their signal.
            base = snapshot["windows"]
            lensing_spectra = limber
        rsd_limber = None
        if rsd:  # The Limber RSD window's term, in clustering alone (cosmo2D.c: include_RSD_GG 1, include_RSD_GS 0).
            rsd_limber = cls._rsd_limber_term(cov, settings, grid, lensing_spectra, nlens, linear=False)
        if model["nonlimber"]:
            cutoff = min(settings["nonlimber_lmax"], ell_max)
            selected = grid <= cutoff
            # With the option neutrinos "cb", the exact linear spectra are the separable total-matter ones (a linear P
            # at one epoch times the growth squared), as the data vector's non-Limber spectra are with massive
            # neutrinos (cosmolike/cosmo2D.c: its epoch per lens bin, the scale-dependent growth left in the Limber
            # term); the core refuses them on Omega_nu alone, which nothing else on this path reads.
            from pycosmolike._translated.cosmolike import structs
            omega_nu = structs.cosmology.Omega_nu
            if settings.get("neutrinos") == "cb":
                structs.cosmology.Omega_nu = 0.0
            try:  # Both non-Limber calls under the same convention (the Kaiser term's too).
                low = cov.covariance_spectra(ell=grid[selected], a_edges=np.ascontiguousarray(settings["a_edges"]),
                                             nquad=settings["radial_nquad"], nwindow=settings["nwindow"],
                                             include_ia=model["ia"] != "none", include_rsd=False, linear=False,
                                             nonlimber_lmax=cutoff, nonlimber_nchi=settings["nonlimber_nchi"])
                kaiser = cls._kaiser_correction(settings, ell=grid[selected], include_ia=model["ia"] != "none",
                                                cutoff=cutoff) if rsd else None
            finally:
                structs.cosmology.Omega_nu = omega_nu
            snapshot["spectra"] = snapshot["spectra"].copy()
            snapshot["spectra"][selected] = low["spectra"]
            if rsd:  # Below the cutoff, the exact Kaiser term, less the linear Limber RSD term (the FKEM pair).
                snapshot["spectra"][selected] += kaiser
                snapshot["spectra"][selected] -= cls._rsd_limber_term(cov, settings, grid[selected], None, nlens,
                                                                      linear=True)
        if rsd:
            snapshot = dict(snapshot, spectra=snapshot["spectra"]+rsd_limber)
        hod_ratio = None
        if settings.get("hod") is not None:
            spectra, hod_ratio = cls._hod_apply(snapshot["spectra"], limber, grid, settings["hod"], nlens)
            snapshot = dict(snapshot, spectra=spectra)
        model_record = None
        if settings.get("model_spectra") is not None:  # The data vector's own spectra (the choice spectra "model").
            spectra, model_record = cls._model_spectra(snapshot["spectra"], grid, settings["model_spectra"], nlens)
            snapshot = dict(snapshot, spectra=spectra)
        if space == "fourier" and settings.get("fourier_bands", "averages") == "centers":
            # Each band's spectra held at the band's center, as the vector at the centers has them: the Gaussian part
            # in the center form, C(l_c)^2 over the band's modes, and the super-sample part's mean signal at l_c.
            held = cls.band_centers_hold(grid, settings)
            snapshot = dict(snapshot, spectra=held(snapshot["spectra"]))
            lensing_spectra = held(lensing_spectra)
            if snapshot.get("b_spectra") is not None:
                snapshot["b_spectra"] = held(snapshot["b_spectra"])
        elif settings.get("fourier_bands", "averages") not in ("averages", "centers"):
            raise ValueError("fourier_bands must be averages or centers")
        b_signal = snapshot.get("b_spectra")
        calibration = settings.get("shear_calibration_m")
        if calibration is not None:  # The model's multiplicative shear bias on every source field's signal.
            factor = cls.calibration_factors(calibration, nlens=nlens, nfield=base.shape[1])
            pair = factor[:, None]*factor[None, :]
            snapshot = dict(snapshot, spectra=snapshot["spectra"]*pair)
            lensing_spectra = lensing_spectra*pair
            if b_signal is not None:
                b_signal = b_signal*pair
            base = base*factor[None, :, None]
        source_factor = None
        if space == "real":
            signal = observed_spectra(snapshot["spectra"], ell=grid, nlens=nlens)
            ssc_signal = observed_spectra(lensing_spectra, ell=grid, nlens=nlens)
            if b_signal is not None:
                b_signal = observed_spectra(b_signal, ell=grid, nlens=nlens)
        else:
            signal = np.ascontiguousarray(snapshot["spectra"])
            ssc_signal = np.ascontiguousarray(lensing_spectra)
            source_factor = np.sqrt((ell-1)*ell*(ell+1)*(ell+2))/(ell+0.5)**2
        checkpoint("all_pairs_gaussian_spectra", started)

        # 2. The footprint and the operators (the same at every point: kept in `cache`, when one is given, under the
        # settings they depend on).
        tick = time.perf_counter()
        key = (space, ell_max, settings.get("sky", "curved"),
               settings["mask_ell_max"], settings["area_sr"], settings["angle_nquad"],
               tuple(np.asarray(settings["edges_rad"]).tolist()), tuple(np.asarray(settings["ng_ell"]).tolist()),
               tuple(np.asarray(settings.get("band_first", ())).tolist()),
               tuple(np.asarray(settings.get("band_last", ())).tolist()),
               None if settings.get("mask_cl") is None else np.asarray(settings["mask_cl"], dtype=float).tobytes())
        if cache is not None and cache.get("key") == key:
            mask, pair_area, kernels, compressed = (cache[k] for k in ("mask", "pair_area", "kernels", "compressed"))
            bands = cache.get("bands")
        else:
            mask, pair_area, kernels, bands = cls._footprint_and_operators(cov, settings, space, ell, ell_max)
            compressed = None
        nbin = kernels.shape[1]
        ndata = len(rows)*nbin
        checkpoint("angular_and_mask_geometry", tick)

        # 3. The Gaussian part.
        tick = time.perf_counter()
        if nodes_choice is not None:  # An option: the sums over multipoles on the nodes (real space).
            pair_weights, single_weights = cls._node_weights(kernels, grid, cache, key)
            gaussian = cls._gaussian_compressed(signal, b_signal, noise, rows, pair_weights, pair_area, settings)
        elif space == "real":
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
            if nodes_choice is not None:  # The operators' weights on the nodes.
                gaussian_signal[selected] = gaussian_power @ single_weights[probe].T
                observable_signal[selected] = spectra @ single_weights[probe].T
                continue
            gaussian_signal[selected] = cov.covariance_project(left=np.ascontiguousarray(gaussian_power),
                                                               right=kernels[probe], weight=np.ones(len(ell)))
            observable_signal[selected] = cov.covariance_project(left=spectra, right=kernels[probe],
                                                                 weight=np.ones(len(ell)))
        checkpoint("observable_signal", tick)

        # 5. The shared matter tables on the compressed operators.
        tick = time.perf_counter()
        if compressed is None:
            compressed = compress_operators(operators=kernels, ell=ell, coarse_ell=coarse_ell,
                                            source_factor=source_factor)
            if cache is not None:
                cache.clear()
                cache.update(key=key, mask=mask, pair_area=pair_area, kernels=kernels, bands=bands,
                             compressed=compressed)
        transform = compressed.reshape(4*nbin, -1)

        def report_matter(completed, total):
            if progress is not None:
                progress(f"Matter shell {completed}/{total}", time.perf_counter()-started)

        # The matter tables depend on the cosmology, the radial shells, and the operators, not on the tracers: kept
        # in `cache` while those stay (a covariance moved in its nuisance parameters alone, `covariance_at`).
        from pycosmolike._translated.cosmolike import structs
        # The accuracy table's values, not its key (reapplying the accuracy at every computation draws a new key).
        accuracy = tuple((name, np.asarray(value).tobytes()) for name, value in sorted(vars(structs.Ntable).items())
                         if name != "random")
        second_order = tuple(cls._second_order_operators(settings, nlens))
        matter_key = (key, structs.cosmology.random, accuracy, np.asarray(geometry).tobytes(),
                      np.asarray(coarse_ell).tobytes(), transform.shape, len(mask), settings.get("neutrinos"),
                      settings["mnu"],
                      None if settings.get("feedback") is None
                      else tuple(np.asarray(settings["feedback"][name]).tobytes() for name in ("log10k", "z", "lnS")),
                      settings["core_accuracyboost"], settings["integration_accuracy"],
                      settings["response_step"], np.asarray(settings["lnm_edges"]).tobytes(),
                      settings["halo_mass_nquad"], settings["tree_nquad"], settings["tree_npanel"],
                      settings.get("tidal"), settings.get("response", "halo"),
                      settings.get("survey_mean", "projected"), second_order)
        if cache is not None and cache.get("matter_key") == matter_key:
            matter = dict(cache["matter"], times_s={name: 0.0 for name in cache["matter"]["times_s"]})
        else:
            matter = cls._matter_tables(cov, settings=settings, geometry=geometry, coarse_ell=coarse_ell,
                                        transform=transform, mask_nell=len(mask), progress=report_matter,
                                        second_order=second_order)
            if cache is not None:
                cache.update(matter_key=matter_key, matter=matter)
        projected = matter["projected"]
        response = matter["response"]
        if settings.get("tidal") is not None:  # The long mode's tidal field, weighed by the same windows.
            response = response+matter["tidal"]
        long_power = matter["long_power"]
        nnode = geometry.shape[1]
        checkpoint("shared_halo_response_and_trispectrum", tick)
        stages.update({f"matter_{name}": value for name, value in matter["times_s"].items()})

        # 6. The super-sample and connected parts: the tracers' windows on the shells.
        tick = time.perf_counter()
        # Each field's window: the lenses' density (and, under the option, magnification), the sources' lensing (and,
        # under the option, the linear alignments). A field's magnification or alignment follows the same matter
        # field on the shell, so the trispectrum and the response are matter's, weighted by the summed window; the
        # factor l(l+1)/(l+1/2)^2 of magnification, 1 within 1/(2l+1)^2, is left out.
        lens_window = base[0, :nlens]+base[1, :nlens] if magnified else base[0, :nlens]
        source_window = base[1, nlens:]+base[2, nlens:] if aligned else base[1, nlens:]
        windows = np.concatenate((lens_window, source_window))
        pair_window = windows[rows[:, 1]]*windows[rows[:, 2]]
        mean = np.zeros_like(windows)
        mean[:nlens] = lens_window  # The counts' survey mean, which magnification changes as clustering does.
        pair_mean = mean[rows[:, 1]]+mean[rows[:, 2]]
        response = response.reshape(4, nbin, nnode)
        shell = pair_window[:, None, :]*response[rows[:, 0]]/geometry[2]**2
        if second_order:  # Nonlinear bias and the alignments' second order (`covariance/nonlinear.py`).
            from pycosmolike.covariance import nonlinear
            coefficients = nonlinear.field_coefficients(settings, geometry, base, windows, nlens)
            coefficients = {name: coefficients.get(name, np.zeros_like(windows)) for name in ("F2",) + second_order}
            added = nonlinear.response_factors(coefficients, rows, settings.get("tidal") is not None)
            shell = shell + (added[:, None, :]*matter["matter_power"].reshape(4, nbin, nnode)[rows[:, 0]]
                             / geometry[2]**2)
        if settings.get("survey_mean", "projected") == "local":  # The counts' mean on the shell itself.
            if settings.get("hod") is not None:
                raise ValueError("survey_mean 'local' takes linear biases, not an HOD's galaxies")
            from pycosmolike._translated.cosmolike import bias
            counts = np.zeros_like(windows)  # b_1(z) of the lens bins, 0 for shear.
            counts[:nlens] = [[bias.gb1(1/a-1, i) for a in geometry[0]] for i in range(nlens)]
            legs = counts[rows[:, 1]]+counts[rows[:, 2]]
            shell -= ((legs*pair_window)[:, None, :]
                      * matter["matter_power"].reshape(4, nbin, nnode)[rows[:, 0]]/geometry[2]**2)
        else:
            shell -= pair_mean[:, None, :]*observable_signal[:, :, None]
        shell = shell.reshape(ndata, nnode)
        if settings.get("long_mode", "footprint") == "footprint":
            variance = cov.covariance_ssc_mask_variance(mask_cl=mask, area_sr=settings["area_sr"],
                                                        distance=np.ascontiguousarray(geometry[2]), power=long_power)
        else:
            fine_power = None
            if settings["long_mode"] == "flat_sky":
                modes = flat_sky_modes(long_power.shape[1])
                fine_power = np.array([cov.covariance_power(a=float(a), k=modes/f_k, linear=True)
                                       for a, f_k in zip(geometry[0], geometry[2])])
            variance = long_mode_variance(settings["long_mode"], settings["area_sr"], geometry[2], long_power,
                                          fine_power)
        ssc_weight = geometry[3]*variance
        held = settings.get("held_shell")
        if held is not None:  # The choice super_sample "response_held": another point's responses, on the same shells.
            if held["shell"].shape != shell.shape or not np.array_equal(held["a"], geometry[0]):
                raise ValueError("super_sample response_held: this point's radial shells are not those of the point "
                                 "whose response is held (its n(z) or its entries differ)")
            shell = held["shell"]
        ssc = cov.covariance_project(left=shell, right=shell, weight=ssc_weight)
        ssc = np.triu(ssc)+np.triu(ssc, k=1).T
        stages["ssc_projection"] = time.perf_counter()-tick
        tick_cng = time.perf_counter()
        if settings.get("connected", "halo") == "none":
            cng = np.zeros_like(ssc)
        else:
            cng = cls._project_connected(cov, rows=rows, pair_window=pair_window, projected=projected,
                                         measure=geometry[3]/(geometry[2]**6*settings["area_sr"]))
            if second_order:
                cng = cng+nonlinear.connected_correction(
                    coefficients, rows, transform, nbin, matter["second_order"],
                    geometry[3]/(geometry[2]**6*settings["area_sr"]))
        stages["connected_projection"] = time.perf_counter()-tick_cng
        one_halo = None
        if settings.get("hod") is not None and settings["hod"].get("connected") == "one_halo":
            # The HOD's one-halo term in place of the biases times the matter one (the choice hod_connected).
            if settings["mnu"] != 0.0:
                raise ValueError("gaussian.hod_connected one_halo needs mnu=0")
            from pycosmolike.covariance.hod_trispectrum import one_halo_correction
            correction, one_halo = one_halo_correction(
                settings, geometry=geometry, coarse_ell=coarse_ell, transform=transform, rows=rows, nlens=nlens,
                nbin=nbin, pair_window=pair_window, measure=geometry[3]/(geometry[2]**6*settings["area_sr"]),
                bias=np.asarray(settings["hod"]["bias"]),
                suppression=(None if settings.get("feedback") is None
                             else cls.feedback_suppression(settings["feedback"])))
            one_halo["correction"] = correction
            cng = cng+correction
            stages["hod_one_halo"] = one_halo["seconds"]
        checkpoint("ssc_and_connected_projection", tick)
        total = gaussian+ssc+cng
        checkpoint("total", started)
        return {"gaussian": gaussian, "ssc": ssc, "cng": cng, "total": total, "rows": rows, "geometry": geometry,
                "coarse_ell": coarse_ell, "pair_area_sr2": pair_area, "signal": gaussian_signal,
                "ssc_normalization_signal": observable_signal, "ssc_shell": shell, "ssc_weight": ssc_weight,
                "field_spectra": signal, "b_spectra": b_signal, "noise": np.asarray(noise, dtype=float),
                "operators": kernels, "ell": ell, "spectra_ell": grid, "nlens": int(nlens), "stages_s": stages,
                "_windows": windows, "_computed": computed,
                **({} if hod_ratio is None else {"_hod_ratio_gg": hod_ratio}),
                **({} if one_halo is None else {"_hod_one_halo": one_halo}),
                **({} if model_record is None else {"_model_spectra": model_record})}

    @classmethod
    def _rsd_limber_term(cls, cov, settings, ell, plain, nlens, linear) -> np.array:
        """The Limber RSD window's term of the clustering spectra, [nell][nfield][nfield]: the spectra of the lens
        pairs with the window W_RSD minus without it (nonlinear, or linear with `linear`), zero in every pair with a
        source, as the data vector carries RSD in clustering alone (cosmolike/cosmo2D.c: include_RSD_GG 1,
        include_RSD_GS 0). `plain`, the spectra without it, when already computed (at `ell`)."""
        kwargs = dict(ell=ell, a_edges=settings["a_edges"], nquad=settings["radial_nquad"], nwindow=settings["nwindow"],
                      include_ia=False, linear=linear)
        with_rsd = cls._limber_spectra(cov, include_rsd=True, **kwargs)["spectra"]
        if plain is None:
            plain = cls._limber_spectra(cov, include_rsd=False, **kwargs)["spectra"]
        out = np.zeros_like(with_rsd)
        out[:, :nlens, :nlens] = with_rsd[:, :nlens, :nlens]-plain[:, :nlens, :nlens]
        return out

    @staticmethod
    def _kaiser_correction(settings, ell, include_ia, cutoff) -> np.array:
        """The linear redshift-space (Kaiser) term of the Gaussian part's non-Limber clustering spectra: the exact
        separable linear spectra with the Kaiser term of every lens field minus those without it, [nell][nfield]
        [nfield], in the pairs of two lens fields at the integer multipoles 2..cutoff, zero elsewhere (the data
        vector carries RSD in clustering alone). With the Limber RSD term (`_rsd_limber_term`), nonlinear added at
        every multipole and linear subtracted below the cutoff, the clustering spectra are the data vector's
        hybrid: below the cutoff, nonlinear Limber + exact - linear Limber, each with RSD; above it, nonlinear
        Limber with RSD.

        Outside the mapped code, it corresponds to cosmolike/covariances/nonlimber_cluster_cov.c's
        `cluster_nonlimber_cov`, steps 3 and 4 (the Kaiser input W_gal(a, l, H/H0) of each lens field l on the
        ln(chi) nodes), for the galaxy fields alone, through the translation's `nonlimber_pairs_cov` of
        cosmolike/covariances/nonlimber_cov.c.
        """
        from pycosmolike._translated.cosmolike import cosmo3D, radial_weights
        from pycosmolike._translated.cosmolike.covariances import nonlimber_cov, spectra_cov
        a_edges = np.ascontiguousarray(settings["a_edges"], dtype=float)
        nchi = int(settings["nonlimber_nchi"])
        chi_min = 1.e-6  # The near distance of `covariance_spectra`'s non-Limber correction (its default).
        radial = spectra_cov.radial_inputs_cov(len(a_edges)-1, a_edges, settings["radial_nquad"],
                                               settings["nwindow"], int(include_ia))
        logarithmic = spectra_cov.radial_logchi_cov(a_edges[0], chi_min, nchi, settings["nwindow"],
                                                    int(include_ia))
        try:
            nlens, nfield = radial.nlens, radial.nlens+radial.nsource
            kaiser = np.empty((nlens, nchi))
            for node in range(nchi):
                a = logarithmic.geometry[0][node]
                hubble = cosmo3D.hoverh0v2(a, cosmo3D.chi_all(a).dchida)
                for field in range(nlens):
                    kaiser[field, node] = radial_weights.W_gal(a, field, hubble)
            npair = nfield*(nfield+1)//2
            exact, plain = np.empty((npair, cutoff-1)), np.empty((npair, cutoff-1))
            matched = np.empty((npair, cutoff-1))
            nonlimber_cov.nonlimber_pairs_cov(radial, logarithmic, kaiser, a_edges[0], cutoff, nchi, chi_min,
                                              exact, matched)
            nonlimber_cov.nonlimber_pairs_cov(radial, logarithmic, None, a_edges[0], cutoff, nchi, chi_min,
                                              plain, matched)
        finally:
            spectra_cov.free_radial_cov(logarithmic)
            spectra_cov.free_radial_cov(radial)
        out = np.zeros((len(ell), nfield, nfield))
        inside = np.flatnonzero((ell >= 2) & (ell <= cutoff) & (ell == np.floor(ell)))
        offset = ell[inside].astype(int)-2
        pair = 0
        for first in range(nfield):
            for second in range(first, nfield):
                if second < nlens:
                    term = exact[pair, offset]-plain[pair, offset]
                    out[inside, first, second] = term
                    out[inside, second, first] = term
                pair += 1
        return out

    @staticmethod
    def calibration_factors(m, nlens: int, nfield: int) -> np.array:
        """The factor 1 + m_i of each field's signal (lenses first, 1; then the sources), for a shear calibration m of
        each source bin, as the data vector applies it (cosmolike/cosmo2D.c's (1 + m_i)(1 + m_j) on xi+-, (1 + m_j) on
        gamma_t): applied to the spectra and the tracers' windows, not to the shape noise."""
        m = np.asarray(m, dtype=float)
        if m.shape != (nfield-nlens,) or not np.all(np.isfinite(m)):
            raise ValueError(f"shear_calibration_m needs {nfield-nlens} finite values")
        return np.concatenate((np.ones(nlens), 1.0+m))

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
