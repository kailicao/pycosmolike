"""Each piece of the data vector and the covariance by itself, against its definition written out here in NumPy and
SciPy: no frozen result, no other package, and no piece reads another's check. A piece that fails names itself.

  distance    The comoving distance and its inverse, against the integral of 1/E(z).
  growth      The growth factor and the growth rate, against the provider's table.
  power       The linear and nonlinear P(k, a), against a spline of the provider's table.
  density     Each bin's n(z): its integral, and a photo-z shift.
  efficiency  The lensing efficiency of the sources and of the lenses' magnification, against its integral.
  windows     The lensing, density, and source windows, and the linear alignment amplitude, against their formulas.
  limber      The Limber spectra of shear, galaxy-galaxy lensing, and clustering (with magnification and alignments),
              against the integrals in the comoving distance.
  nonlimber   The clustering at l of 5 to 20 with the linear power, against the double Bessel integral.
  angular     The bin-averaged operators of xi+-, gamma_t, and w, against averages of Wigner's functions.
  sums        xi+- at the larger angles, as the operators times the spectra.
  mask        The spherical cap's angular power, against the integral of P_l over the cap, and its area.
  noise       The noise of each field, against 1/n and sigma^2/n.
  variance    The matter's variance in spheres and its slope, against the integral over the linear power.
  halo_model  The matter's mean bias over the mass function, and the halo profile's Fourier transform.
  gaussian    The Gaussian covariance of the band powers, against Wick's four products of spectra.
  shells      The super-sample part, against the sum over the shells of its factors.

Usage: python pieces.py [names]   (all by default; the inputs' folder in PYCOSMOLIKE_DATA; needs CAMB)
"""
import json
import os
import sys

import numpy as np
from scipy import special
from scipy.interpolate import CubicSpline, RectBivariateSpline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Model
from pycosmolike._translated.cosmolike import IA, cosmo3D, halo, radial_weights, redshift_spline
from pycosmolike.cosmology.camb_run import likelihood_tables

B = os.environ["PYCOSMOLIKE_DATA"]
C_OVER_H0 = 2997.92458  # Mpc/h, the package's unit of length.
ARCMIN = np.pi/180/60
NBIN = 8
A = (0.4, 0.55, 0.7, 0.9)  # Scale factors of the checks.
fails, PIECES = [], {}


def piece(f):
    PIECES[f.__name__] = f
    return f


def check(what, worst, bound):
    ok = bool(worst <= bound)
    print(f"  {what}: {worst:.1e} (at most {bound:.0e}): {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


def off(ours, plain):
    """The largest difference, relative to the largest plain value of each row."""
    ours, plain = np.atleast_2d(ours), np.atleast_2d(plain)
    return float(np.max(np.abs(ours - plain)/np.max(np.abs(plain), axis=1, keepdims=True)))


def trapezoid(y, x):
    return np.sum(0.5*(y[..., 1:] + y[..., :-1])*np.diff(x), axis=-1)


with open(os.path.join(HERE, "params", "dc1_real_assumed_truth.json")) as file:
    POINT = dict(json.load(file), mnu=0.0)
NO_MAGNIFICATION = {f"roman_BMAG_{i + 1}": 0.0 for i in range(NBIN)}
POINT.update({f"roman_BMAG_{i + 1}": 0.5 + 0.1*i for i in range(NBIN)})
OMEGA_M = POINT["omegam"]
TABLES = likelihood_tables(POINT)
SHAPE = (len(TABLES["log10k_2D"]), len(TABLES["z_2D"]))


def model(space="real", **sections):
    folder = os.path.join(B, "dc1_real") if space == "real" else os.path.join(B, "fourier", "dc1_fourier")
    out = Model.from_config(Config.from_dataset(folder, "dc1.dataset", **sections))
    out.update(POINT, TABLES)
    return out


def hubble(a):
    """E(a), from the provider's distances (radiation included)."""
    z = TABLES["z_1D"][TABLES["z_1D"] < 20]
    return 1/CubicSpline(z, TABLES["chi"][:z.size]/C_OVER_H0).derivative()(1/np.asarray(a) - 1)


def distance_of(a):
    z = TABLES["z_1D"][TABLES["z_1D"] < 20]
    return CubicSpline(z, TABLES["chi"][:z.size]/C_OVER_H0)(1/np.asarray(a) - 1)


def growth_of(a):
    """D(a), 1 today."""
    g = CubicSpline(TABLES["z_G"], TABLES["G"])
    return g(1/np.asarray(a) - 1)*np.asarray(a)/g(0.0)


POWER = {}


def power_of(k, a, name="lnP_nonlinear"):
    """P(k, a) in the package's units, k in H0/c."""
    if name not in POWER:
        low = TABLES["z_2D"] < 9.9
        POWER[name] = RectBivariateSpline(TABLES["log10k_2D"], TABLES["z_2D"][low],
                                          TABLES[name].reshape(SHAPE)[:, low], kx=3, ky=3)
    return np.exp(POWER[name](np.log10(np.asarray(k)/C_OVER_H0), 1/np.asarray(a) - 1, grid=False))/C_OVER_H0**3


@piece
def distance():
    model()
    share = 4.15e-5*(1 + 0.2271*3.046)/(POINT["H0"]/100)**2*0.5951  # Radiation, neutrinos included.
    integral = np.array([trapezoid(1/np.sqrt(OMEGA_M*(1 + x)**3 + share*(1 + x)**4 + 1 - OMEGA_M - share), x)
                         for x in (np.linspace(0, 1/a - 1, 4001) for a in A)])
    ours = np.array([cosmo3D.chi(a) for a in A])
    check("the distance", float(np.max(np.abs(ours/integral - 1))), 3e-4)
    check("its inverse", float(np.max(np.abs(np.array([cosmo3D.a_chi(c) for c in ours])/A - 1))), 1e-6)
    check("dchi/da", float(np.max(np.abs([cosmo3D.chi_all(a).dchida*a*a*hubble(a) - 1 for a in A]))), 1e-5)


@piece
def growth():
    m = model()
    check("the growth factor", float(np.max(np.abs([cosmo3D.growfac(a)/growth_of(a) - 1 for a in A]))), 1e-5)
    step = 1e-3
    rate = [np.log(growth_of(a*np.exp(step))/growth_of(a*np.exp(-step)))/(2*step) for a in A]
    check("the growth rate", float(np.max(np.abs([m.cosmology.f_growth(1/a - 1) - f for a, f in zip(A, rate)]))), 1e-4)


@piece
def power():
    model()
    k = np.logspace(-3, 1, 60)*C_OVER_H0
    for name, call in (("lnP_linear", cosmo3D.p_lin), ("lnP_nonlinear", cosmo3D.Pdelta)):
        ours = np.array([[call(x, a) for x in k] for a in A])
        plain = np.array([power_of(k, np.full(k.size, a), name) for a in A])
        check(f"P(k, a), {name}", float(np.max(np.abs(ours/plain - 1))), 1e-3)


@piece
def density():
    z = np.linspace(0, 4, 40001)
    m = model()
    shifted = {name: 0.0 for name in POINT if "_DZ_" in name}
    fine = {}
    for shift in (0.0, 0.02):
        m.update(dict(POINT, **{name: shift for name in shifted}), TABLES)
        fine[shift] = [np.array([[f(x, i) for x in z[::20]] for i in range(NBIN)])
                       for f in (redshift_spline.nz_lens_photoz, redshift_spline.nz_source_photoz)]
    for kind, plain, moved in zip(("lenses", "sources"), fine[0.0], fine[0.02]):
        check(f"{kind}: the integral of n(z)", float(np.max(np.abs(trapezoid(plain, z[::20]) - 1))), 2e-3)
        step = int(round(0.02/(z[20] - z[0])))
        check(f"{kind}: a shift of 0.02", off(moved[:, step:], plain[:, :-step]), 1e-9)


def densities(call, a):
    return np.array([[call(1/x - 1, i) for x in a] for i in range(NBIN)])


@piece
def efficiency():
    model()
    a = np.linspace(0.2, 1 - 1e-6, 60001)
    chi = distance_of(a)
    for kind, density_of, ours in (("the sources'", redshift_spline.nz_source_photoz, redshift_spline.g_tomo),
                                   ("the magnification's", redshift_spline.nz_lens_photoz, redshift_spline.g_lens)):
        n = densities(density_of, a[::4])/a[::4]**2
        x, d = a[::4], chi[::4]
        plain = np.array([trapezoid(n[:, x <= at + 1e-9]*(1 - distance_of(at)/d[x <= at + 1e-9]), x[x <= at + 1e-9])
                          for at in A]).T
        check(f"{kind} efficiency", off(np.array([[ours(at, i) for at in A] for i in range(NBIN)]), plain), 2e-3)


def plain_windows(a):
    """The windows per unit of comoving distance, `(nbin, na)`: the lensing (sources, magnification), and n(z) dz/dchi
    of the lenses and the sources."""
    chi, e = distance_of(a), hubble(a)
    out = {}
    for kind, density_of in (("source", redshift_spline.nz_source_photoz), ("lens", redshift_spline.nz_lens_photoz)):
        n = densities(density_of, a)
        per_a = n/a**2
        up = np.array([np.concatenate(([0.0], np.cumsum(0.5*(row[1:] + row[:-1])*np.diff(a)))) for row in per_a])
        ov = np.array([np.concatenate(([0.0], np.cumsum(0.5*(row[1:] + row[:-1])*np.diff(a)))) for row in per_a/chi])
        out["n_" + kind] = n*e
        out["q_" + kind] = 1.5*OMEGA_M*chi/a*(up - chi*ov)
    return out


@piece
def windows():
    model()
    a = np.linspace(0.2, 0.999, 8001)
    plain = plain_windows(a)
    at = [int(np.argmin(np.abs(a - x))) for x in A]
    chi = [cosmo3D.chi(a[j]) for j in at]
    e = hubble(a[at])
    ours = {"q_source": [[radial_weights.W_kappa(a[j], c, i) for j, c in zip(at, chi)] for i in range(NBIN)],
            "q_lens": [[radial_weights.W_mag(a[j], c, i) for j, c in zip(at, chi)] for i in range(NBIN)],
            "n_source": [[radial_weights.W_source(a[j], i, h) for j, h in zip(at, e)] for i in range(NBIN)],
            "n_lens": [[radial_weights.W_gal(a[j], i, h) for j, h in zip(at, e)] for i in range(NBIN)]}
    for name, values in ours.items():
        check(name, float(np.max(np.abs(np.array(values) - plain[name][:, at]))/np.max(plain[name])), 2e-3)
    amplitude = [alignment(x) for x in A]
    given = [IA.IA_A1_Z1(x, cosmo3D.growfac(x), 0) for x in A]
    check("the linear alignment's amplitude", float(np.max(np.abs(np.array(given)/amplitude - 1))), 1e-4)


def alignment(a):
    """A1 ((1 + z)/1.62)^eta 0.01389 Omega_m/D(a)."""
    return POINT["roman_A1_1"]*(1/(a*1.62))**POINT["roman_A1_2"]*0.01389*OMEGA_M/growth_of(a)


@piece
def limber():
    m = model("fourier", twopoint={"adopt_limber_gs": 1, "adopt_limber_gg": 1}, tracers={"include_RSD_GG": 0},
              layout={"ggl_exclude": []})
    ell = np.array([30.0, 200.0, 1000.0, 3000.0])
    a = np.linspace(0.2, 0.9999, 6001)
    w = plain_windows(a)
    chi = distance_of(a)
    aligned = w["q_source"] - alignment(a)*w["n_source"]
    b1 = np.array([POINT[f"roman_B1_{i + 1}"] for i in range(NBIN)])[:, None]
    bmag = np.array([POINT[f"roman_BMAG_{i + 1}"] for i in range(NBIN)])[:, None]
    spin = np.sqrt((ell - 1)*ell*(ell + 1)*(ell + 2))/(ell + 0.5)**2
    mag = ell*(ell + 1)/(ell + 0.5)**2
    galaxy = [b1*w["n_lens"] + x*bmag*w["q_lens"] for x in mag]
    measure = -np.gradient(chi, a)/chi**2
    p = np.array([power_of((x + 0.5)/chi, a) for x in ell])
    pairs = [(i, j) for i in range(NBIN) for j in range(i, NBIN)]
    ss = np.array([[s**2*trapezoid(aligned[i]*aligned[j]*q*measure, a) for s, q in zip(spin, p)] for i, j in pairs])
    gs = np.array([[s*trapezoid(g[i]*aligned[j]*q*measure, a) for s, q, g in zip(spin, p, galaxy)]
                   for i in range(NBIN) for j in range(NBIN)])
    gg = np.array([[trapezoid(g[i]**2*q*measure, a) for q, g in zip(p, galaxy)] for i in range(NBIN)])
    tp = m.two_point
    check("C_l of shear", off(tp.C_ss_ells(ell, len(pairs))[0], ss), 3e-3)
    # By lens bin: with a source in front of the lens, the density and magnification terms nearly cancel.
    ours = tp.C_gs_ells(ell, NBIN**2)
    check("C_l of galaxy-galaxy lensing", off(ours.reshape(NBIN, -1), gs.reshape(NBIN, -1)), 3e-3)
    check("C_l of clustering", off(tp.C_gg_ells(ell, NBIN), gg), 3e-3)


@piece
def nonlimber():
    m = model("fourier", twopoint={"adopt_limber_gs": 1, "adopt_limber_gg": 0}, tracers={"include_RSD_GG": 0},
              cosmology={"linear": True})
    m.update(dict(POINT, **NO_MAGNIFICATION), TABLES)
    ell = np.array([5.0, 10.0, 20.0])
    ours = m.two_point.C_gg_ells(ell, NBIN)
    a = np.linspace(0.2, 0.99, 3001)
    chi, d = distance_of(a), growth_of(a)
    n = densities(redshift_spline.nz_lens_photoz, a)*hubble(a)
    k = np.logspace(-4, np.log10(0.25), 700)*C_OVER_H0
    linear = power_of(k, np.full(k.size, 1.0), "lnP_linear")
    plain = np.zeros((NBIN, ell.size))
    for j, x in enumerate(ell):
        bessel = special.spherical_jn(int(x), k[:, None]*chi[None, :])
        for i in range(NBIN):
            f = trapezoid(bessel*(POINT[f"roman_B1_{i + 1}"]*n[i]*d), -chi)
            plain[i, j] = 2/np.pi*trapezoid(f**2*k**3*linear, np.log(k))
    # A bin leaves the non-Limber sum where it is within 1% of Limber; the last bin does so at once.
    check("clustering at l of 5, 10, and 20, bins 1 to 7", float(np.max(np.abs(ours/plain - 1)[:-1])), 2e-3)
    check("clustering at l of 5, 10, and 20, bin 8", float(np.max(np.abs(ours/plain - 1)[-1])), 1.2e-2)


def wigner(ell, x):
    """d^l_{22}, d^l_{2-2}, P_l^2/(l (l + 1)), and P_l at x = cos(theta)."""
    c, s = (1 + x)/2, (1 - x)/2
    return (c**2*special.eval_jacobi(ell - 2, 0, 4, x), s**2*special.eval_jacobi(ell - 2, 4, 0, x),
            special.lpmv(2, ell, x)/(ell*(ell + 1)), special.eval_legendre(ell, x))


@piece
def angular():
    m = model()
    edges = np.logspace(np.log10(2.5), np.log10(250), 16)*ARCMIN
    node, weight = np.polynomial.legendre.leggauss(40)
    tp = m.two_point
    operators = {"xi+": tp.G_pm[0], "xi-": tp.G_pm[1], "gamma_t": tp.P_gs, "w": tp.P_gg}
    ells = (2, 10, 100, 1000)
    plain = {name: np.empty((len(ells), 15)) for name in operators}
    ours = {name: np.array([np.asarray(op)[:15, x] for x in ells]) for name, op in operators.items()}
    for j, x in enumerate(ells):
        for i in range(15):
            low, high = np.cos(edges[i + 1]), np.cos(edges[i])
            at = 0.5*(high - low)*node + 0.5*(high + low)
            for name, f in zip(operators, wigner(x, at)):
                plain[name][j, i] = (2*x + 1)/(4*np.pi)*np.sum(weight*f)/2
        # CosmoLike's xi+- take 1/(l (l + 1))^2 where Wigner's functions have (l - 2)!/(l + 2)!.
        plain["xi+"][j] *= (x - 1)*(x + 2)/(x*(x + 1))
        plain["xi-"][j] *= (x - 1)*(x + 2)/(x*(x + 1))
    for name in operators:  # xi-'s vanishes at low l, where rounding is left: on the scale of xi+'s.
        scale = np.max(np.abs(plain["xi+" if name == "xi-" else name]), axis=1, keepdims=True)
        check(f"the operator of {name}", float(np.max(np.abs(ours[name] - plain[name])/scale)), 1e-7)


@piece
def sums():
    m = model()
    tp = m.two_point
    xip, xim = (np.array(x) for x in tp.xi_pm())
    ell = np.arange(2, 20001)
    pairs = NBIN*(NBIN + 1)//2
    nodes = np.unique(np.concatenate((np.arange(2, 200), np.logspace(np.log10(200), np.log10(2e4), 400).astype(int))))
    cl = CubicSpline(np.log(nodes), tp.C_ss_ells(nodes.astype(float), pairs)[0], axis=1)(np.log(ell))
    far = 5  # The larger angles, where l < 20,000 is all that matters.
    for name, ours, op in (("xi+", xip, tp.G_pm[0]), ("xi-", xim, tp.G_pm[1])):
        plain = cl @ np.asarray(op)[far:15, 2:20001].T
        ours = ours.reshape(pairs, 15) if ours.shape != (15, pairs) else ours.T
        check(name, off(ours[:, far:], plain), 2e-3)


@piece
def mask():
    from pycosmolike.covariance import cap_mask
    area = 0.7357
    edge = 1 - area/(2*np.pi)
    node, weight = np.polynomial.legendre.leggauss(400)
    x = 0.5*(1 - edge)*node + 0.5*(1 + edge)
    plain = [np.pi*(0.5*(1 - edge)*np.sum(weight*special.eval_legendre(j, x)))**2 for j in range(200)]
    ours = cap_mask(area, 4000)
    check("the cap's power", off(ours[:200], plain), 1e-12)
    whole = np.sum((2*np.arange(4001) + 1)*ours)
    check("its sum, the area", abs(whole/area - 1), 2e-3)


@piece
def noise():
    from pycosmolike.covariance import noise_powers
    ours = noise_powers([5.0, 4.0], [3.0, 2.0], [0.26, 0.3])
    plain = np.array([1/5.0, 1/4.0, 0.26**2/3, 0.3**2/2])*ARCMIN**2
    check("the noise", off(ours, plain), 1e-12)


@piece
def variance():
    model()
    k = np.logspace(-4, 2, 40001)*C_OVER_H0
    rho = 2.775e11*C_OVER_H0**3  # The critical density, in solar masses/h per (c/H0)^3.
    for a in (0.5, 1.0):
        linear = power_of(k, np.full(k.size, a), "lnP_linear")
        masses = np.array([1e12, 1e13, 1e14, 1e15])
        plain = []
        for mass in masses:
            x = k*(3*mass/(4*np.pi*OMEGA_M*rho))**(1/3)
            top = 3*(np.sin(x) - x*np.cos(x))/x**3
            plain.append(trapezoid(linear*top**2*k**3/(2*np.pi**2), np.log(k)))
        ours = [cosmo3D.sigma2(mass, a) for mass in masses]
        check(f"sigma^2(M) at a = {a}", float(np.max(np.abs(np.array(ours)/plain - 1))), 3e-3)


@piece
def halo_model():
    model()
    ln_nu = np.linspace(-60, np.log(60), 6001)
    nu = np.exp(ln_nu)
    for a in (0.5, 0.95):
        biased = np.array([halo.fnu(x, a)*halo.hb1nu(x, a) for x in nu])*nu
        check(f"the mean bias is 1, at a = {a}", abs(trapezoid(biased, ln_nu) - 1), 1e-6)
    a, worst = 0.7, 0.0
    for mass in (1e12, 1e14):
        c = halo.conc(mass, a)
        radius = (3*mass/(4*np.pi*2.775e11*C_OVER_H0**3*OMEGA_M*200))**(1/3)
        x = np.linspace(1e-6, c, 200001)
        shape = x/(1 + x)**2
        for k in (100.0, 3000.0, 30000.0):
            plain = trapezoid(shape*np.sinc(k*radius*x/c/np.pi), x)/trapezoid(shape, x)
            worst = max(worst, abs(halo.u_nfw_c(c, k, mass, a) - plain))
    check("the profile's Fourier transform", worst, 1e-3)


@piece
def gaussian():
    from pycosmolike.forecast import covariance_from_model
    m = model("fourier")
    m.update(dict(POINT, **NO_MAGNIFICATION), TABLES)
    cov = covariance_from_model(m, dict(POINT, **NO_MAGNIFICATION), TABLES, low=True)
    out, s = cov.compute(), cov.settings
    ell, cl = np.asarray(out["spectra_ell"]), np.asarray(out["field_spectra"])
    white = cl + np.diag(np.asarray(out["noise"]))[None]
    rows = np.asarray(out["rows"])
    sky = s["area_deg2"]*(np.pi/180)**2/(4*np.pi)
    nband, chosen, worst = len(s["band_first"]), np.arange(0, len(rows), 9), 0.0
    for band, (first, last) in enumerate(zip(s["band_first"], s["band_last"])):
        inside = (ell >= first) & (ell <= last)
        modes = 2*ell[inside] + 1
        c = white[inside]
        for i in chosen:
            for j in chosen:
                (_, p, q), (_, u, v) = rows[i], rows[j]
                plain = np.sum(modes*(c[:, p, u]*c[:, q, v] + c[:, p, v]*c[:, q, u]))/(sky*np.sum(modes)**2)
                scale = [np.sum(modes*(c[:, x, x]*c[:, y, y] + c[:, x, y]**2))/(sky*np.sum(modes)**2)
                         for x, y in ((p, q), (u, v))]
                worst = max(worst, abs(out["gaussian"][nband*i + band, nband*j + band] - plain)
                            / np.sqrt(scale[0]*scale[1]))
    check("the Gaussian part, 12 rows", worst, 1e-10)


@piece
def shells():
    from pycosmolike.forecast import covariance_from_model
    cov = covariance_from_model(model(), dict(POINT, **NO_MAGNIFICATION), TABLES, low=True)
    out = cov.compute()
    shell, weight = np.asarray(out["ssc_shell"]), np.asarray(out["ssc_weight"])
    plain = np.einsum("is,s,js->ij", shell, weight, shell)
    scale = np.sqrt(np.diag(plain))
    check("the super-sample part", float(np.max(np.abs(out["ssc"] - plain)/np.outer(scale, scale))), 1e-10)
    # The shells' own response, for two shear entries, from the matter's spectrum: tests/cov_choice_sets.py (item 1) and
    # tests/cov_second_order.py (items 6 and 7) write it out for the options, whose responses are in closed form.
    check("the total, its three parts", off(out["gaussian"] + out["ssc"] + out["cng"], out["total"]), 1e-12)


if __name__ == "__main__":
    unknown = [name for name in sys.argv[1:] if name not in PIECES]
    if unknown:
        sys.exit(f"no piece named {', '.join(unknown)}; the pieces: {', '.join(PIECES)}")
    for name in sys.argv[1:] or PIECES:
        print(name, flush=True)
        PIECES[name]()
    print("PASS" if not fails else f"FAIL ({len(fails)}): {'; '.join(fails)}", flush=True)
    sys.stdout.flush()
    os._exit(bool(fails))
