"""Gravity and growth beyond general relativity with w0 and wa, as a provider: another provider's tables with their
growth changed, and with the deflection of light.

Classes
-------
GravityProvider : The tables of `likelihood_tables`, a likelihood's, or any other provider's, at a point that has some
    of the parameters below.

Functions
---------
growth_ratio : D(k, z) over general relativity's in the same background, both the same at early times.
light_deflection : Sigma(z).
halofit_boost : ln(P_NL/P_L) of Takahashi et al. (2012), from any linear power.
check_tables : Refuse a point with a gravity parameter that its tables were not made with.

Notes
-----
The parameters, each with the value of general relativity by default:

    mu0, sigma0 (0, 0)      mu(a) = 1 + mu0 X(a) in the Poisson equation of matter, Sigma(a) = 1 + sigma0 X(a) in that
                            of light, X(a) = Omega_DE(a)/Omega_DE(1), or 1 at every time with `evolution` "constant"
    growth_index (None)     the growth rate f = Omega_m(a)^gamma; the ratio is taken to gamma = 0.55, which stands for
                            general relativity: at 0.55, nothing changes
    omegam_growth, w_growth, wa_growth (None: the point's own)
                            the background that the growth equation reads, apart from the distances'
    log10_fR0 (None)        Hu & Sawicki's f(R) with n = 1 (arXiv:0705.1158) in a cosmological constant's background: mu
                            follows the scale, 1 + (1/3) k^2/(k^2 + a^2 m^2(a)), and light is deflected as in general
                            relativity

The growth solves D'' + (2 + d ln H/d ln a) D' = (3/2) Omega_m(a) mu(k, a) D in ln a, on scales below the horizon,
without radiation or the neutrinos' own scale; both solutions share this, and the ratio changes the provider's own
power. The linear power is multiplied by the ratio squared. The nonlinear power (`nonlinear`): "halofit" also
multiplies the nonlinear boost P_NL/P_L by its change in Takahashi et al. (2012)'s halofit from the provider's linear
power to the changed one; "matched" takes the boost of the redshift at which general relativity has the changed linear
power at that wavenumber, so it reads no fit of its own, and holds for a growth that is the same at every scale, while
matter dominates; "ratio" leaves the boost. None has the screening of a particular theory: The scales where that
matters are to be cut.

With a growth that depends on the scale (f(R)), the growth factor that redshift-space distortions, alignments, and
the non-Limber terms read is that at `K_GROWTH`, as with massive neutrinos.
"""

import numpy as np

from pycosmolike.cosmology.provider import Provider

PARAMETERS = ("mu0", "sigma0", "growth_index", "omegam_growth", "w_growth", "wa_growth", "log10_fR0")
GAMMA_GR = 0.55
A_START, STEPS = 1/201, 600  # Where both growths start as D = a, and the steps in ln a to today.
K_GROWTH = 0.05  # h/Mpc.
H0_OVER_C = 1/2997.92458  # h/Mpc.
GENERAL_RELATIVITY = {"mu0": 0.0, "sigma0": 0.0}  # The other parameters are left out there.
DISTANCE_RTOL = 3e-3  # Between the tables' distances below z = 2 and the point's omegam, w, and wa (radiation: 5e-4).


def check_tables(params: dict, tables: dict) -> None:
    """Raise a ValueError where the point `params` has a gravity parameter away from general relativity that the
    provider's tables were not made with."""
    made = tables.get("gravity", {})
    lost = [name for name in PARAMETERS if params.get(name) is not None and params[name] != made.get(name)
            and params[name] != GENERAL_RELATIVITY.get(name)]
    if lost:
        raise ValueError(f"the point has {', '.join(f'{name} = {params[name]}' for name in lost)}, and its tables do "
                         "not: give GravityProvider(tables, point) (cosmology.gravity), or in Cobaya the likelihood's "
                         "option gravity")


def _dark_energy(a: np.array, w: float, wa: float) -> np.array:
    return a**(-3*(1 + w + wa))*np.exp(-3*wa*(1 - a))


def _background(a: float, omegam: float, w: float, wa: float) -> tuple:
    """Omega_m(a), d ln H/d ln a, and Omega_DE(a), flat."""
    matter, dark = omegam*a**-3, (1 - omegam)*_dark_energy(a, w, wa)
    share = dark/(matter + dark)
    return 1 - share, -1.5*(1 + (w + wa*(1 - a))*share), share


def _strength(k: np.array, a: float, point: dict, evolution: str) -> np.array:
    """mu(k, a)."""
    mu = np.ones_like(k)
    if point["mu0"] != 0.0:
        x = 1.0 if evolution == "constant" else (_background(a, point["omegam"], point["w"], point["wa"])[2]
                                                 / (1 - point["omegam"]))
        mu = mu + point["mu0"]*x
    if point["log10_fR0"] is not None:
        m, v = point["omegam"], 1 - point["omegam"]
        mass2 = H0_OVER_C**2*(m*a**-3 + 4*v)**3/(2*10.0**point["log10_fR0"]*(m + 4*v)**2)
        mu = mu*(1 + k**2/(k**2 + a**2*mass2)/3)
    return mu


def _growth(k: np.array, background: tuple, strength: "callable") -> np.array:
    """ln D [nstep + 1][nk] on the uniform grid of ln a, by fourth-order Runge-Kutta steps in f = d ln D/d ln a."""
    step = -np.log(A_START)/STEPS

    def slope(ln_a, f):
        a = np.exp(ln_a)
        omega, drag, _ = _background(a, *background)
        return 1.5*omega*strength(k, a) - f*(2 + drag) - f*f

    out = np.empty((STEPS + 1, k.size))
    out[0], f = np.log(A_START), np.ones(k.size)
    for i in range(STEPS):
        x = np.log(A_START) + i*step
        s1 = slope(x, f)
        s2 = slope(x + step/2, f + step/2*s1)
        s3 = slope(x + step/2, f + step/2*s2)
        s4 = slope(x + step, f + step*s3)
        out[i + 1] = out[i] + step*(f + step/6*(s1 + s2 + s3))
        f = f + step/6*(s1 + 2*s2 + 2*s3 + s4)
    return out


def _resolved(point: dict) -> dict:
    out = {"mu0": 0.0, "sigma0": 0.0, "w": -1.0, "wa": 0.0}
    out.update({name: None if point.get(name) is None else float(point[name]) for name in PARAMETERS[2:]})
    out.update({name: float(point[name]) for name in ("mu0", "sigma0", "w", "wa", "omegam") if name in point})
    if "omegam" not in out:
        raise ValueError("gravity: the point has no omegam")
    split = any(out[name] is not None for name in ("omegam_growth", "w_growth", "wa_growth"))
    if out["growth_index"] is not None and (split or out["mu0"] != 0.0 or out["log10_fR0"] is not None):
        raise ValueError("gravity: growth_index stands alone among the growth's parameters")
    if out["log10_fR0"] is not None and (split or out["w"] != -1.0 or out["wa"] != 0.0):
        raise ValueError("gravity: log10_fR0 takes a cosmological constant's background, and no other for the growth")
    if out["omegam_growth"] is not None and not 0 < out["omegam_growth"] < 1:
        raise ValueError(f"gravity: omegam_growth {out['omegam_growth']} (expected within 0 and 1)")
    return out


def growth_ratio(point: dict, k: np.array, z: np.array, evolution: str = "dark_energy") -> np.array:
    """D(k, z) over general relativity's in the point's background, `(nk, nz)`; 1 above the first step's redshift, 200.

    Parameters
    ----------
    point : dict
        `omegam`, `w` and `wa` (-1 and 0 by default), and the module's parameters; others are ignored.
    k, z : np.array
        In h/Mpc, and the redshifts.
    evolution : {"dark_energy", "constant"}
        How mu0 (and sigma0) evolve.
    """
    p = _resolved(point)
    k, z = np.atleast_1d(np.asarray(k, dtype=float)), np.atleast_1d(np.asarray(z, dtype=float))
    if evolution not in ("dark_energy", "constant"):
        raise ValueError(f"gravity: evolution {evolution!r} (dark_energy or constant)")
    geometry = (p["omegam"], p["w"], p["wa"])
    ln_a = np.linspace(np.log(A_START), 0.0, STEPS + 1)
    if p["growth_index"] is not None:
        share = np.array([_background(np.exp(x), *geometry)[0] for x in ln_a])
        rate = share**p["growth_index"] - share**GAMMA_GR
        change = np.concatenate(([0.0], np.cumsum(0.5*(rate[1:] + rate[:-1])*np.diff(ln_a))))[:, None]
    else:
        growth = tuple(own if p[name] is None else p[name]
                       for name, own in zip(("omegam_growth", "w_growth", "wa_growth"), geometry))
        scales = k if p["log10_fR0"] is not None else np.ones(1)
        change = (_growth(scales, growth, lambda q, a: _strength(q, a, p, evolution))
                  - _growth(np.ones(1), geometry, lambda q, a: np.ones_like(q)))
    from scipy.interpolate import CubicSpline
    out = np.exp(CubicSpline(ln_a, change, axis=0)(np.maximum(-np.log1p(z), ln_a[0]))).T
    return np.broadcast_to(out, (k.size, z.size)).copy()


def light_deflection(point: dict, z: np.array, evolution: str = "dark_energy") -> np.array:
    """Sigma(z) = 1 + sigma0 X(a)."""
    p = _resolved(point)
    a = 1/(1 + np.asarray(z, dtype=float))
    x = 1.0 if evolution == "constant" else (_background(a, p["omegam"], p["w"], p["wa"])[2]/(1 - p["omegam"]))
    return 1 + p["sigma0"]*x*np.ones_like(a)


def halofit_boost(log10k: np.array, ln_power: np.array, omega_m: np.array, dark: np.array = 0.0) -> np.array:
    """ln(P_NL/P_L) of Takahashi et al. (2012, arXiv:1208.2701, their appendix), `(nk, nz)`; 0 where the power's
    variance stays below 1.

    Parameters
    ----------
    log10k : np.array
        Of k in h/Mpc, uniform.
    ln_power : np.array
        ln of the linear power in (Mpc/h)^3, `(nk, nz)`.
    omega_m, dark : np.array
        At each redshift, Omega_m(z) and Omega_DE(z) (1 + w(z)).
    """
    k = 10**np.asarray(log10k, dtype=float)[:, None]
    delta = np.exp(ln_power)*k**3/(2*np.pi**2)
    step = np.log(k[1, 0]/k[0, 0])

    def moments(ln_r):
        x2 = k**2*np.exp(2*ln_r)
        weight = delta*np.exp(-x2)*step
        return weight.sum(0), (-2*x2*weight).sum(0), ((4*x2*x2 - 4*x2)*weight).sum(0)

    low, high = np.full(delta.shape[1], np.log(3/k[-1, 0])), np.full(delta.shape[1], np.log(3/k[0, 0]))
    nonlinear = moments(low)[0] > 1
    for _ in range(45):  # The scale where the variance is 1, by bisection in ln R.
        middle = 0.5*(low + high)
        above = moments(middle)[0] > 1
        low, high = np.where(above, middle, low), np.where(above, high, middle)
    s, first, second = moments(0.5*(low + high))
    n = -3 - first/s
    c = (first/s)**2 - second/s
    y = k*np.exp(0.5*(low + high))
    a_n = 10**(1.5222 + 2.8553*n + 2.3706*n**2 + 0.9903*n**3 + 0.2250*n**4 - 0.6038*c + 0.1749*dark)
    b_n = 10**(-0.5642 + 0.5864*n + 0.5716*n**2 - 1.5474*c + 0.2279*dark)
    c_n = 10**(0.3698 + 2.0404*n + 0.8161*n**2 + 0.5869*c)
    gamma = 0.1971 - 0.0843*n + 0.8460*c
    alpha = np.abs(6.0835 + 1.3373*n - 0.1959*n**2 - 5.5274*c)
    beta = 2.0379 - 0.7354*n + 0.3157*n**2 + 1.2490*n**3 + 0.3980*n**4 - 0.1682*c
    nu = 10**(5.2105 + 3.6902*n)
    halo = (a_n*y**(3*omega_m**-0.0307)/(1 + b_n*y**(omega_m**-0.0585) + (c_n*omega_m**0.0743*y)**(3 - gamma))
            / (1 + nu/y**2))
    ln_quasi = beta*np.log1p(delta) - np.log1p(alpha*delta) - y/4 - y**2/8  # Over the linear power.
    return np.where(nonlinear, np.log(np.exp(ln_quasi) + halo/delta), 0.0)


class GravityProvider(Provider):
    """Another provider's tables, with the growth and the deflection of light of the module's parameters.

    Parameters
    ----------
    base : Provider or dict
        The tables of general relativity (`TablesProvider`'s keys).
    point : dict
        The point: the module's parameters (absent ones at general relativity's values), `w` and `wa` where they are
        not -1 and 0, as the tables were made with; `omegam` is the tables' own.
    nonlinear : {"halofit", "matched", "ratio"}
        How the nonlinear power follows.
    evolution : {"dark_energy", "constant"}
        How mu0 and sigma0 evolve.
    """

    def __init__(self, base, point: dict, nonlinear: str = "halofit", evolution: str = "dark_energy") -> None:
        if nonlinear not in ("halofit", "matched", "ratio"):
            raise ValueError(f"GravityProvider: nonlinear {nonlinear!r} (halofit, matched, or ratio)")
        if nonlinear == "matched" and point.get("log10_fR0") is not None:
            raise ValueError("GravityProvider: nonlinear 'matched' needs a growth that is the same at every scale, not "
                             "log10_fR0's")
        self.base, self.point, self.nonlinear, self.evolution = base, dict(point), nonlinear, evolution

    def tables(self) -> dict:
        """The base's tables with the point's growth in the linear and nonlinear power, the growth factor, and sigma8,
        with the deflection of light where sigma0 is not 0, and with the gravity parameters they are made with."""
        t = dict(self.base.tables() if isinstance(self.base, Provider) else self.base)
        if "IA_PS" in t or "bias_PS" in t:
            raise ValueError("GravityProvider: the tables hold one-loop spectra (tracers.IA_code 1) of another growth")
        if "light_deflection" in t:
            raise ValueError("GravityProvider: the base's tables have a changed gravity already")
        point = dict(self.point, omegam=float(t["omegam"]))
        self._check_background(point, np.asarray(t["z_1D"], dtype=float), np.asarray(t["chi"], dtype=float))
        log10k, z = np.asarray(t["log10k_2D"], dtype=float), np.asarray(t["z_2D"], dtype=float)
        ratio = 2*np.log(growth_ratio(point, 10**log10k, z, self.evolution))
        if np.any(ratio != 0.0):
            shape = (log10k.size, z.size)
            linear = np.asarray(t["lnP_linear"], dtype=float).reshape(shape)
            boost = np.asarray(t["lnP_nonlinear"], dtype=float).reshape(shape) - linear
            if self.nonlinear == "matched":
                boost = np.array([self._matched(x, b, x + r) for x, b, r in zip(linear, boost, ratio)])
            elif self.nonlinear == "halofit":
                p = _resolved(point)
                a = 1/(1 + z)
                omega_m, _, share = _background(a, p["omegam"], p["w"], p["wa"])
                dark = share*(1 + p["w"] + p["wa"]*(1 - a))
                boost = boost + (halofit_boost(log10k, linear + ratio, omega_m, dark)
                                 - halofit_boost(log10k, linear, omega_m, dark))
            t["lnP_nonlinear"] = (linear + ratio + boost).ravel()
            t["lnP_linear"] = (linear + ratio).ravel()
            if len(t["lnP_linear_cb"]):
                t["lnP_linear_cb"] = (np.asarray(t["lnP_linear_cb"], dtype=float).reshape(shape) + ratio).ravel()
            z_growth = z if len(t["z_G"]) == 0 else np.asarray(t["z_G"], dtype=float)
            at = growth_ratio(point, K_GROWTH, z_growth, self.evolution)[0]
            t["G"] = np.asarray(t["G"], dtype=float)*at/at[-1]
            if "sigma8" in t:
                first = int(np.argmin(z))
                t["sigma8"] = t["sigma8"]*np.sqrt(self._variance(log10k, (linear + ratio)[:, first])
                                                  / self._variance(log10k, linear[:, first]))
        if point.get("sigma0", 0.0) != 0.0:
            nodes = np.linspace(0.0, 1.0, 1001)[1:]
            t["light_deflection"] = {"a": nodes, "Sigma": light_deflection(point, 1/nodes - 1, self.evolution)}
        t["gravity"] = {name: point[name] for name in PARAMETERS if point.get(name) is not None}  # For check_tables.
        return t

    @staticmethod
    def _check_background(point: dict, z: np.array, chi: np.array) -> None:
        """Refuse tables whose distances are of another w or wa than the point's (names left out, usually)."""
        p = _resolved(point)
        fine = np.linspace(0.0, 2.0, 401)
        a = 1/(1 + fine)
        inverse = (p["omegam"]*a**-3 + (1 - p["omegam"])*_dark_energy(a, p["w"], p["wa"]))**-0.5/H0_OVER_C
        own = np.concatenate(([0.0], np.cumsum(0.5*(inverse[1:] + inverse[:-1])*np.diff(fine))))
        at = np.array([0.5, 1.0, 2.0])
        off = np.max(np.abs(np.interp(at, z, chi)/np.interp(at, fine, own) - 1))
        if off > DISTANCE_RTOL:
            raise ValueError(f"GravityProvider: the tables' distances differ by {off:.1%} from those of the point's "
                             f"omegam {p['omegam']}, w {p['w']}, and wa {p['wa']}: give the tables' own w and wa")

    @staticmethod
    def _matched(linear: np.array, boost: np.array, wanted: np.array) -> np.array:
        """The boost where the linear power (falling with the redshift, along the last axis) has the wanted value; past
        today's, on by the slope of the first nodes."""
        order = np.argsort(linear)
        x, y = linear[order], boost[order]
        near = max(x.size - 6, 0)
        slope = (y[-1] - y[near])/(x[-1] - x[near])
        return np.where(wanted > x[-1], y[-1] + slope*(wanted - x[-1]), np.interp(wanted, x, y))

    @staticmethod
    def _variance(log10k: np.array, ln_power: np.array) -> float:
        """The variance in spheres of 8 Mpc/h, to a constant."""
        k = 10**log10k
        x = 8*k
        window = np.where(x < 1e-2, 1 - x**2/10, 3*(np.sin(x) - x*np.cos(x))/np.maximum(x, 1e-30)**3)
        return float(np.trapezoid(np.exp(ln_power)*k**3*window**2, np.log(k)))
