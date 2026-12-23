"""Baryonic feedback as a provider: the nonlinear matter power of another provider's tables multiplied by a ratio
S(k, z) = P_feedback/P_dark-matter-only, so that the data vector and the covariance read the same suppressed power.

Classes
-------
FeedbackProvider : Another provider's tables with ln P_NL + ln S.
RatioTable : S(k, z) from a table of log10 S on a (log10 k, z) grid, interpolated as CosmoLike interpolates its
    scenarios.

Functions
---------
core_scenario : One of CosmoLike's compiled-in scenarios (TNG100, BAHAMAS, OWLS-AGN, ...), read at run time from a
    checkout of the core (cosmolike/baryons.c), as a `RatioTable`.
hmcode_feedback : The ratio of CAMB's HMcode-2020 with baryonic feedback (one parameter, log10 T_AGN) to HMcode-2020
    without it, at a point's cosmology.
principal_components : The principal components of a suite of feedback scenarios' changes to the data vector, in the
    covariance's metric, as additive templates.

Notes
-----
CosmoLike applies a scenario where it evaluates P_NL (cosmolike/cosmo3D.c: `p_nonlin` times `PkRatio_baryons`, a
bilinear interpolation of log10 S in (log10 k, a), extended past the grid by its edge cells); here the ratio
multiplies the provider's table at its nodes, and P_NL is then interpolated as usual. The two differ by the
interpolation between the table's nodes; the scenarios' tables themselves are not copied into the package, which
reads them from the user's checkout of the core.

"""

import math
import os
import re

import numpy as np

from pycosmolike.cosmology.provider import Provider


class RatioTable:
    """S(k, z) from log10 S on a grid: bilinear in (log10 k, a), each point outside the grid given the bilinear form
    of its nearest edge cell, as GSL's `gsl_interp2d_eval_extrap` does for CosmoLike's `PkRatio_baryons`.

    Parameters
    ----------
    log10k : np.array, shape: `(nk,)`
        log10 of k in h/Mpc, increasing.
    z : np.array, shape: `(nz,)`
        The redshifts of the columns (in any order).
    log10_ratio : np.array, shape: `(nk, nz)`
        log10 S at (log10k[i], z[j]).
    """

    def __init__(self, log10k: np.array, z: np.array, log10_ratio: np.array) -> None:
        log10k = np.asarray(log10k, dtype=float)
        a = 1.0/(1.0 + np.asarray(z, dtype=float))
        table = np.asarray(log10_ratio, dtype=float)
        if table.shape != (log10k.size, a.size) or log10k.size < 2 or a.size < 2:
            raise ValueError(f"RatioTable: a table of shape {table.shape} for {log10k.size} k and {a.size} z")
        order = np.argsort(a)
        self.log10k, self.a, self.table = log10k, a[order], table[:, order]
        if np.any(np.diff(self.log10k) <= 0) or np.any(np.diff(self.a) <= 0):
            raise ValueError("RatioTable: the grid's k and z must be strictly ordered, without repeats")

    def __call__(self, log10k: np.array, z: np.array) -> np.array:
        """S at every (log10k[i], z[j]), shape `(len(log10k), len(z))`."""
        x = np.asarray(log10k, dtype=float)
        y = 1.0/(1.0 + np.asarray(z, dtype=float))
        i = np.clip(np.searchsorted(self.log10k, x, side="right") - 1, 0, self.log10k.size - 2)
        j = np.clip(np.searchsorted(self.a, y, side="right") - 1, 0, self.a.size - 2)
        t = (x - self.log10k[i])/(self.log10k[i + 1] - self.log10k[i])
        u = (y - self.a[j])/(self.a[j + 1] - self.a[j])
        T, U = t[:, None], u[None, :]
        I, J = i[:, None], j[None, :]
        f = self.table
        value = ((1 - T)*(1 - U)*f[I, J] + T*(1 - U)*f[I + 1, J] + (1 - T)*U*f[I, J + 1] + T*U*f[I + 1, J + 1])
        return 10.0**value


class FeedbackProvider(Provider):
    """Another provider's tables, the nonlinear power multiplied by a ratio S(k, z).

    Parameters
    ----------
    base : Provider or dict
        The tables without feedback (`TablesProvider`'s keys).
    ratio : callable
        ratio(log10k, z) -> S, `(nk, nz)`, with log10k of k in h/Mpc (the tables' `log10k_2D`) and z the tables'
        `z_2D`: a `RatioTable`, `core_scenario(...)`, `hmcode_feedback(...)`, or any function.
    """

    def __init__(self, base, ratio) -> None:
        self.base = base
        self.ratio = ratio

    def tables(self) -> dict:
        t = dict(self.base.tables() if isinstance(self.base, Provider) else self.base)
        lk = np.asarray(t["log10k_2D"], dtype=float)
        z = np.asarray(t["z_2D"], dtype=float)
        s = np.asarray(self.ratio(lk, z), dtype=float)
        if s.shape != (lk.size, z.size) or not np.all(np.isfinite(s)) or np.any(s <= 0):
            raise ValueError(f"FeedbackProvider: the ratio must be finite and positive, of shape ({lk.size}, {z.size})")
        lnp = np.asarray(t["lnP_nonlinear"], dtype=float).reshape(lk.size, z.size)  # [i_k*nz + i_z]
        t["lnP_nonlinear"] = (lnp + np.log(s)).ravel()
        # For the covariance's choice `feedback`: every suppression applied so far, the base's own included.
        before = t["feedback"]["lnS"] if "feedback" in t else 0.0
        t["feedback"] = {"log10k": lk, "z": z, "lnS": np.log(s) + before}
        return t


# The compiled-in scenarios of cosmolike/baryons.c (`init_baryons`), each label with its tables' names, as the C's
# `init_baryons` chooses them; read from the file at run time.
_SCENARIO_LABEL = re.compile(r'strcmp\(sim,\s*"([^"]+)"\)\s*==\s*0\)\s*\{[^}]*?set_baryon_arrays_generic\(\s*(\w+),\s*'
                             r'(\w+),\s*bary\.Na_bins,\s*(\w+)\s*\)', re.S)


def _c_array(text: str, name: str) -> np.array:
    m = re.search(r"static\s+double\s+" + re.escape(name) + r"\s*((?:\[\d+\])+)\s*=\s*\{(.*?)\};", text, re.S)
    if m is None:
        raise ValueError(f"core_scenario: no array {name} in baryons.c")
    shape = tuple(int(d) for d in re.findall(r"\[(\d+)\]", m.group(1)))
    values = np.array([float(v) for v in re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", m.group(2))])
    if values.size != math.prod(shape):
        raise ValueError(f"core_scenario: {name} holds {values.size} numbers for the shape {shape}")
    return values.reshape(shape)


def core_scenarios(core: str) -> list:
    """The labels of the compiled-in scenarios of a checkout of the core (cocoa-cosmolike-core's top folder)."""
    text = open(os.path.join(core, "cosmolike", "baryons.c")).read()
    return [m.group(1) for m in _SCENARIO_LABEL.finditer(text)]


def core_scenario(label: str, core: str) -> RatioTable:
    """One of CosmoLike's compiled-in scenarios, P_hydro/P_DMO of a hydrodynamical simulation, read from a checkout
    of the core.

    Parameters
    ----------
    label : str
        The scenario's label as cosmolike/baryons.c's `init_baryons` takes it ("TNG100-1", "BAHAMAS-1", "owls_AGN-1",
        ...; `core_scenarios` lists them).
    core : str
        The top folder of a checkout of cocoa-cosmolike-core.

    Returns
    -------
    RatioTable
    """
    text = open(os.path.join(core, "cosmolike", "baryons.c")).read()
    found = {m.group(1): m.group(2, 3, 4) for m in _SCENARIO_LABEL.finditer(text)}
    if label not in found:
        raise ValueError(f"core_scenario: {label!r} is not one of {sorted(found)}")
    zname, kname, rname = found[label]
    return RatioTable(_c_array(text, kname), _c_array(text, zname), _c_array(text, rname))


def hmcode_feedback(params: dict, log10_T_AGN: float, kmax: float = 5.0) -> "callable":
    """The ratio of CAMB's HMcode-2020 with baryonic feedback to HMcode-2020 without it (Mead et al. 2021), at a
    point's cosmology, as a function of (log10 k in h/Mpc, z).

    Parameters
    ----------
    params : dict
        The cosmology, as `likelihood_tables` takes it (`omegam`, `omegab`, `H0`, `ns`, `As_1e9`, optionally `mnu`,
        `w`, and `wa`).
    log10_T_AGN : float
        HMcode-2020's feedback parameter (7.8 its fiducial; 7.6 to 8.0 the range it was fit to).
    kmax : float, default: 5.0
        CAMB's kmax in 1/Mpc; the ratio is read with CAMB's own extrapolation above it, as the tables are.

    Returns
    -------
    callable
        ratio(log10k, z) -> S, `(nk, nz)`.
    """
    try:
        import camb
    except ImportError as e:
        raise ImportError("hmcode_feedback needs CAMB: pip install 'pycosmolike[camb]'") from e
    p = params
    h = p["H0"]/100.0
    mnu = p.get("mnu", 0.06)
    omch2 = (p["omegam"] - p["omegab"])*h**2 - (mnu*(3.046/3)**0.75)/94.0708

    def run(version: str, z: np.array) -> "object":
        pars = camb.set_params(H0=p["H0"], ombh2=p["omegab"]*h**2, omch2=omch2, mnu=mnu, omk=0,
                               As=1e-9*p["As_1e9"], ns=p["ns"], halofit_version=version,
                               HMCode_logT_AGN=float(log10_T_AGN), num_massive_neutrinos=1, nnu=3.046)
        if "w" in p or "wa" in p:
            pars.set_dark_energy(w=float(p.get("w", -1.0)), wa=float(p.get("wa", 0.0)), dark_energy_model="ppf")
        pars.set_matter_power(redshifts=np.sort(np.unique(z))[::-1], kmax=kmax, silent=True)
        results = camb.get_results(pars)
        return results.get_matter_power_interpolator(nonlinear=True, hubble_units=True, k_hunit=True,
                                                     extrap_kmax=2.5e2)

    def ratio(log10k: np.array, z: np.array) -> np.array:
        k = 10.0**np.asarray(log10k, dtype=float)
        z = np.asarray(z, dtype=float)
        with_feedback, without = run("mead2020_feedback", z), run("mead2020", z)
        return (with_feedback.P(z, k)/without.P(z, k)).T

    return ratio


def principal_components(model, params: dict, tables: dict, ratios: dict, cov: np.array, mask: np.array = None,
                         n: int = 4) -> tuple:
    """The principal components of a suite of feedback scenarios: each scenario's change of the data vector,
    D_i = t(scenario i) - t(none), whitened by the covariance's Cholesky factor L of the kept rows, then the singular
    vectors U of the whitened changes; the first n components, L U_k, as additive templates (Eifler et al. 2015; the
    construction of the baryonic principal components the Roman likelihood adds, `Likelihood.add_baryon_pcs`).

    Parameters
    ----------
    model : Model
    params : dict
        The point.
    tables : dict
        The tables without feedback.
    ratios : dict
        name -> ratio (as `FeedbackProvider` takes it), such as {label: core_scenario(label, core)}.
    cov : np.array, shape: `(ndata, ndata)`
    mask : np.array, shape: `(ndata,)`, optional
        1 for a row kept (default every row); the components are 0 on the masked rows.
    n : int, default: 4
        The number of components kept.

    Returns
    -------
    (Templates, dict)
        The components as additive templates named BARYON_Q1 .. Qn; and `singular_values`, `captured` (name -> the
        fraction of the scenario's whitened change, |L^-1 D|^2, that the n components capture), and `chi2` (name ->
        |L^-1 D|^2, the scenario's Delta chi^2 against no feedback).
    """
    from scipy.linalg import solve_triangular
    from pycosmolike.templates import Templates
    keep = np.arange(model.layout.ndata) if mask is None else np.flatnonzero(np.asarray(mask))
    model.activate()
    model.update(params, tables)
    base = np.asarray(model.compute_data_vector(), dtype=float)
    names = list(ratios)
    diffs = []
    for name in names:
        model.update(params, FeedbackProvider(tables, ratios[name]))
        diffs.append(np.asarray(model.compute_data_vector(), dtype=float) - base)
    model.update(params, tables)
    L = np.linalg.cholesky(np.asarray(cov, dtype=float)[np.ix_(keep, keep)])
    white = solve_triangular(L, np.array(diffs)[:, keep].T, lower=True)  # [nkeep][nscenario]
    u, sv, unused = np.linalg.svd(white, full_matrices=False)
    n = min(int(n), len(names))
    pcs = np.zeros((n, model.layout.ndata))
    pcs[:, keep] = (L @ u[:, :n]).T
    total = np.sum(white**2, axis=0)
    captured = np.sum((u[:, :n].T @ white)**2, axis=0)/np.where(total > 0, total, 1.0)
    info = {"singular_values": sv, "captured": dict(zip(names, captured)), "chi2": dict(zip(names, total))}
    return Templates(pcs, names=[f"BARYON_Q{i+1}" for i in range(n)]), info
