"""The covariance with the data vector's HOD (`covariance_from_model`'s choice `galaxies`, a prototype) on DC1's
real-space configuration with the HOD of tests/params/hod_gx.json, at low accuracy (about 6 minutes; the inputs' folder
in PYCOSMOLIKE_DATA).

1. Without an HOD, `galaxies` "model" gives the covariance of "bias", bit for bit; "hod" is refused.
2. With the HOD: the Gaussian part's lens-bin spectra at the nodes equal the model's HOD spectra (within 1e-12); the
   auto ratios at the lowest node, where the HOD's large-scale bias is set, within 25% of 1; the lens-source spectra
   of the pairs the model includes (with a signal above 1e-6 of the pair's largest) equal the model's HOD spectra
   (within 1e-12, in the model's convention: the result's real-space spectra carry each source leg's spin factor
   sqrt((l - 1)(l + 2)/(l(l + 1))) and shear calibration 1 + m), and no lens-source spectrum is 0 where the linear
   biases' is not (a pair the model's `test_zoverlap` excludes takes the lens's bias ratio); the linear biases
   restored after the computation.
3. The covariance with the HOD against the one with the model's linear biases, printed: the diagonal's ratio by probe
   and the biases.
4. The connected part's one-halo term with the HOD (the choice `hod_connected` "one_halo"): the Gaussian and
   super-sample parts unchanged bit for bit; the matter one-halo term it removes equal to the C covariance's I04 on
   the same mass nodes (within 1e-12, at three shells); through the function itself, with an occupation for which
   the HOD's own term vanishes, the correction equal to minus the connected part's 1h term on every entry with a
   galaxy leg (within 1e-9) and zero elsewhere; with the HOD's own occupation, the correction equal to its plain form
   (hod_one_halo_plain.py, within 1e-12 of its largest entry); the HOD's densities on those nodes against `ngal`; the
   connected part with the HOD's one-halo term against the large-scale biases' approximation, printed by probe; each
   probe's block positive definite (the whole matrix is not, with either connected part: the Gaussian part with the
   HOD's spectra and the survey's noise is not, at either accuracy, `docs/checks/covariance.md`).
5. The lens fields' noise from the HOD's own density (the choice `lens_noise` "hod"): refused without the HOD's
   galaxies; the lens noise the HOD's, the sources' unchanged; the super-sample and connected parts unchanged bit for
   bit; the total positive definite; for an HOD whose density follows each bin's n(z), the noise (int n dz)/N
   (within 1e-4); the linear biases restored when the noise raises.

Usage: python cov_hod.py
"""
import json
import os

import numpy as np

from pycosmolike.config import Config
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.forecast import covariance_from_model
from pycosmolike.model import Model

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
NAMES = ("xi+", "xi-", "gamma_t", "w")
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


def model_at(hod):
    p = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
    if hod:
        p.update(json.load(open(os.path.join(HERE, "params", "hod_gx.json"))))
    p["mnu"] = 0.0  # The covariance's forecast requires massless neutrinos.
    cfg = Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset", tracers={"include_HOD_GX": hod},
                              twopoint={"adopt_limber_gs": 1, "adopt_limber_gg": 1})
    model = Model.from_config(cfg)
    model.update(p, likelihood_tables(p, kmax=5.0))
    return model, p


# 1.
plain, _ = model_at(0)
a = covariance_from_model(plain, low=True).compute()["total"]
b = covariance_from_model(plain, low=True, choices={"galaxies": "model"}).compute()["total"]
check("no HOD: galaxies 'model' gives the covariance of 'bias', bit for bit", np.array_equal(a, b))
try:
    covariance_from_model(plain, low=True, choices={"galaxies": "hod", "rsd": False}).compute()
    check("no HOD: galaxies 'hod' refused", False)
except ValueError as e:
    print(f"  refused: {e}", flush=True)
    check("no HOD: galaxies 'hod' refused", "include_HOD_GX" in str(e))

# 2.
from pycosmolike._translated.cosmolike import cosmo2D, structs  # noqa: E402

hod, point = model_at(1)
linear = covariance_from_model(hod, low=True).compute()
cov = covariance_from_model(hod, low=True, choices={"galaxies": "model"})
res = cov.compute()
S, ell, nl = res["field_spectra"], res["ell"], res["nlens"]
lowest = max(float(structs.limits.LMIN_tab), 2.0)
nodes = np.unique(np.rint(np.geomspace(lowest, float(structs.Ntable.LMAX), cov.HOD_NODES)))
nodes = nodes[nodes <= ell[-1]]
worst = max(abs(S[int(n) - 2, i, i]/cosmo2D.C_gg_tomo_limber(float(n), i, i) - 1) for n in nodes for i in range(nl))
print(f"the Gaussian part's lens spectra against the model's HOD spectra at {nodes.size} nodes: {worst:.2e}",
      flush=True)
check("the Gaussian part's clustering is the model's HOD", worst < 1e-12)
first = res["hod_ratio_gg"][int(nodes[0]) - 2]
print("the HOD's large-scale biases: " + ", ".join(f"{x:.3f}" for x in res["hod_bias"]), flush=True)
print("the auto ratios at the lowest node, l = %d: " % nodes[0] + ", ".join(f"{x:.3f}" for x in first), flush=True)
check("the auto ratios at the lowest node within 25% of 1", np.all(np.abs(first - 1) < 0.25))
L = linear["field_spectra"]
ns = S.shape[1] - nl
m = np.array([point[f"roman_M{j + 1}"] for j in range(ns)])
at = nodes.astype(int) - 2
spin = np.sqrt((nodes - 1)*(nodes + 2)/(nodes*(nodes + 1)))
worst_gs, taken, other = 0.0, 0, 0
for i in range(nl):
    for j in range(ns):
        model_gs = np.array([cosmo2D.C_gs_tomo_limber(float(n), i, j) for n in nodes])
        own = L[at, i, nl + j]
        if np.all(model_gs != 0) and np.all(np.abs(own) > 1e-6*np.abs(L[:, i, nl + j]).max()):
            taken += 1
            worst_gs = max(worst_gs, np.max(np.abs(S[at, i, nl + j]/(spin*(1 + m[j])*model_gs) - 1)))
        else:
            other += 1
zeroed = int(np.sum((S[:, :nl, nl:] == 0) & (L[:, :nl, nl:] != 0)))
print(f"the lens-source spectra: {taken} pairs the HOD's within {worst_gs:.2e}, {other} on the bias ratio; "
      f"{zeroed} entries 0 where the linear biases' are not", flush=True)
check("the Gaussian part's lens-source spectra are the model's HOD, none zeroed", worst_gs < 1e-12 and zeroed == 0)
b1 = np.array([point[f"roman_B1_{i + 1}"] for i in range(nl)])
check("the linear biases restored (the point's B1)", np.array_equal(structs.nuisance.gb[0, :nl], b1))

# 3.
rows = res["rows"]
nbin = res["signal"].shape[1]
probe = np.repeat(rows[:, 0], nbin)
for part in ("gaussian", "ssc", "cng", "total"):
    ratio = np.diag(res[part])/np.diag(linear[part])
    print(f"{part}, HOD over linear biases: " + "; ".join(
        f"{name} median {np.median(ratio[probe == k]):.3f} (range {ratio[probe == k].min():.3f} to "
        f"{ratio[probe == k].max():.3f})" for k, name in enumerate(NAMES)), flush=True)
check("the covariance finite and symmetric", np.all(np.isfinite(res["total"]))
      and np.allclose(res["total"], res["total"].T, rtol=0, atol=1e-12*np.abs(res["total"]).max()))

# 4.
import time  # noqa: E402

from hod_one_halo_plain import one_halo_correction_plain  # noqa: E402

from pycosmolike.covariance import hod_trispectrum as ht  # noqa: E402

# The correction against its plain form on the same arguments, with the HOD's own occupation (every galaxy row
# nonzero).
plain_result = {}
fast_form = ht.one_halo_correction


def with_plain(*args, **kwargs):
    result = fast_form(*args, **kwargs)
    plain_result["correction"] = one_halo_correction_plain(*args, **kwargs)[0]
    return result


tick = time.perf_counter()
ht.one_halo_correction = with_plain
try:
    one = covariance_from_model(hod, low=True, choices={"galaxies": "model", "hod_connected": "one_halo"}).compute()
finally:
    ht.one_halo_correction = fast_form
print(f"one-halo HOD covariance: {time.perf_counter() - tick:.1f} s, the correction "
      f"{one['hod_one_halo']['seconds']:.1f} s", flush=True)
check("one_halo: the Gaussian and super-sample parts unchanged, bit for bit",
      np.array_equal(one["gaussian"], res["gaussian"]) and np.array_equal(one["ssc"], res["ssc"]))
check("one_halo: the connected part is the approximation's plus the correction",
      np.array_equal(one["cng"], res["cng"] + one["hod_one_halo"]["correction"]))
fast_correction = one["hod_one_halo"]["correction"]
reference = plain_result["correction"]
worst_plain = float(np.abs(fast_correction - reference).max()/np.abs(reference).max())
print(f"one_halo: the correction against its plain form, {worst_plain:.2e} of the largest", flush=True)
check("one_halo: the correction equals its plain form (within 1e-12 of the largest), galaxy rows nonzero",
      worst_plain < 1e-12 and np.all(np.abs(fast_correction).max(axis=1)[probe >= 2] > 0))
lo, hi = one["hod_one_halo"]["density_over_ngal"]
print(f"the HOD's densities on the covariance's mass nodes over ngal: {lo:.4f} to {hi:.4f}", flush=True)
check("the HOD's densities within 2% of ngal", lo > 0.98 and hi < 1.02)
settings = one["settings"]
geometry, coarse = one["geometry"], one["coarse_ell"]
mass, mass_min, tail = ht.mass_rule(np.asarray(settings["lnm_edges"]), int(settings["halo_mass_nquad"]))
bindings = covariance_from_model(hod, low=True)._covariance_bindings()
worst_i04 = 0.0
for shell in (0, geometry.shape[1]//2, geometry.shape[1] - 1):
    a = geometry[0, shell:shell + 1]
    k = (coarse + 0.5)[None, :]/geometry[2, shell]
    weights, u_m, _ = ht.halo_weights_and_profiles(a, k, mass, mass_min, tail, np.ones(nl))
    mine = (weights[4, 0]*u_m[0]**2) @ (u_m[0]**2).T  # sum dn V^4 u(K)^2 u(Q)^2
    _, moments = bindings.covariance_halo_moments(a=a, k=k, lnm_edges=settings["lnm_edges"],
                                                  nquad=settings["halo_mass_nquad"])
    first, second = np.triu_indices(len(coarse))
    worst_i04 = max(worst_i04, np.max(np.abs(mine[first, second]/moments[4, 0] - 1)))
print(f"the matter one-halo term against the C covariance's I04: {worst_i04:.2e}", flush=True)
check("the matter one-halo term is the C's I04 on the same nodes", worst_i04 < 1e-12)
for part in ("cng", "total"):
    ratio = np.diag(one[part])/np.diag(res[part])
    print(f"{part}, HOD one-halo over the large-scale biases: " + "; ".join(
        f"{name} median {np.median(ratio[probe == k]):.3f} (range {ratio[probe == k].min():.3f} to "
        f"{ratio[probe == k].max():.3f})" for k, name in enumerate(NAMES)), flush=True)
check("one_halo: the covariance finite and symmetric", np.all(np.isfinite(one["total"]))
      and np.allclose(one["total"], one["total"].T, rtol=0, atol=1e-12*np.abs(one["total"]).max()))


# The subtraction, through the function itself: with satellites in proportion to the halo's mass (N_s = M/rho_cb),
# no centrals, galaxies on the matter's profile (gc = 1), and every galaxy leg's bias 1e12 times the covariance's,
# the HOD's own term vanishes (to 1e-12), so the correction is minus the one-halo term the connected part holds for
# every entry with a galaxy leg: the connected part with the halo trispectrum's 1h term less without it.
def null_occupation(mass, nlens):
    return np.zeros((nlens, mass.shape[1])), np.tile(mass[1], (nlens, 1)), np.ones(nlens)


def huge_bias(*args, _original=ht.one_halo_correction, **kwargs):
    kwargs["bias"] = 1e12*np.asarray(kwargs["bias"])  # passed by name (Covariance._survey)
    return _original(*args, **kwargs)


saved = ht.occupation, ht.one_halo_correction
ht.occupation, ht.one_halo_correction = null_occupation, huge_bias
try:
    null = covariance_from_model(hod, low=True, choices={"galaxies": "model", "hod_connected": "one_halo"}).compute()
finally:
    ht.occupation, ht.one_halo_correction = saved
without = covariance_from_model(hod, low=True, choices={"galaxies": "model"})
trispectrum = without._covariance_bindings().covariance_halo_trispectrum


def no_one_halo(*args, **kwargs):
    terms = np.array(trispectrum(*args, **kwargs))
    terms[0] = 0.0  # 1h
    return terms


without._covariance_bindings().covariance_halo_trispectrum = no_one_halo
try:
    one_halo_part = res["cng"] - without.compute()["cng"]
finally:
    without._covariance_bindings().covariance_halo_trispectrum = trispectrum
galaxy = (probe[:, None] >= 2) | (probe[None, :] >= 2)
scale = np.abs(one_halo_part[galaxy]).max()
worst_null = float(np.abs(null["hod_one_halo"]["correction"] + one_halo_part)[galaxy].max()/scale)
print(f"the correction with the null occupation against minus the connected part's 1h term: {worst_null:.2e} of the "
      f"largest", flush=True)
check("one_halo: the term removed is the connected part's own 1h term (a null occupation, within 1e-9)",
      worst_null < 1e-9)
check("one_halo: no correction where no row has a galaxy leg",
      not np.any(null["hod_one_halo"]["correction"][~galaxy]))


def smallest(c):
    sigma = np.sqrt(np.abs(np.diag(c)))
    return float(np.linalg.eigvalsh(c/np.outer(sigma, sigma))[0])


print(f"the smallest eigenvalue of the total's correlation matrix: {smallest(res['total']):.3g} with the large-scale "
      f"biases, {smallest(one['total']):.3g} with the one-halo term; of the Gaussian part's, "
      f"{smallest(res['gaussian']):.3g}", flush=True)
blocks = [smallest(one["total"][np.ix_(probe == k, probe == k)]) for k in range(4)]
print("each probe's block, with the one-halo term: " + ", ".join(f"{x:.3g}" for x in blocks), flush=True)
check("one_halo: each probe's block positive definite", min(blocks) > 0)

# 5.
try:
    covariance_from_model(hod, low=True, choices={"lens_noise": "hod"})
    check("lens_noise 'hod' refused without the HOD's galaxies", False)
except ValueError as e:
    check("lens_noise 'hod' refused without the HOD's galaxies", "galaxies" in str(e))
own = covariance_from_model(hod, low=True, choices={"galaxies": "model", "lens_noise": "hod"}).compute()
hod_noise = np.asarray(own["hod_noise"])
print("the HOD's own lens noise over the survey's: " + ", ".join(f"{x:.3g}" for x in hod_noise/res["noise"][:nl]),
      flush=True)
check("lens_noise 'hod': the lens fields' noise is the HOD's own, the sources' unchanged",
      np.array_equal(own["noise"][:nl], hod_noise) and np.array_equal(own["noise"][nl:], res["noise"][nl:])
      and np.all(hod_noise > 0))
check("lens_noise 'hod': the super-sample and connected parts unchanged, bit for bit",
      np.array_equal(own["ssc"], res["ssc"]) and np.array_equal(own["cng"], res["cng"]))
print(f"lens_noise 'hod': the smallest eigenvalue of the total's correlation matrix {smallest(own['total']):.3g}",
      flush=True)
check("lens_noise 'hod': the total positive definite", smallest(own["total"]) > 0)
# An exact case: an HOD whose density follows the bin's n(z), with N_i galaxies per steradian, has the noise
# (int n_i dz)/N_i, 1/N_i where the n(z) integrates to 1 (the last bin's smooth fit stops at z = 3.994, short of the
# table's last redshift, 4, and integrates to 1 - 3.6e-4); the integral of n_i taken on a grid 16 times finer than
# the noise's, whose trapezoid rule at that cut is off by 4e-5.
from pycosmolike._translated.cosmolike import cosmo3D, halo, redshift_spline  # noqa: E402
from pycosmolike.covariance.covariance import Covariance  # noqa: E402

per_sr = 1.0/res["noise"][:nl]
zall = structs.redshift.clustering_zdist_zall
low, high = float(zall[structs.RANGE_MIN]), float(zall[structs.RANGE_MAX])
margin = Covariance.HOD_NOISE_MARGIN*(high - low)
fine = np.linspace(max(low - margin, Covariance.HOD_NOISE_ZMIN), high + margin, 16*Covariance.HOD_NOISE_NZ)
mass = np.array([np.trapezoid([redshift_spline.nz_lens_photoz(float(z), i) for z in fine], fine) for i in range(nl)])
ngal = halo.ngal
halo.ngal = lambda i, a: per_sr[i]*redshift_spline.nz_lens_photoz(1.0/a - 1.0, i)*cosmo3D.hoverh0(a)/cosmo3D.chi(a)**2
try:
    exact = Covariance._hod_lens_noise(nl)
finally:
    halo.ngal = ngal
print(f"lens_noise 'hod', an HOD following n(z): the noise times N over int n dz, "
      f"{np.abs(exact*per_sr/mass - 1).max():.2e} from 1; int n dz - 1, {np.abs(mass - 1).max():.2e} at most",
      flush=True)
check("lens_noise 'hod': an HOD following the bin's n(z) gives (int n dz)/N (within 1e-4)",
      np.allclose(exact*per_sr/mass, 1.0, rtol=0.0, atol=1e-4))


# The linear biases restored when the HOD's noise raises, before the covariance is computed.
def failing_noise(cls, nlens):
    raise RuntimeError("the HOD's noise failed")


noise_method = Covariance.__dict__["_hod_lens_noise"]
Covariance._hod_lens_noise = classmethod(failing_noise)
try:
    covariance_from_model(hod, low=True, choices={"galaxies": "model", "lens_noise": "hod"}).compute()
    raised = False
except RuntimeError:
    raised = True
finally:
    Covariance._hod_lens_noise = noise_method
check("lens_noise 'hod': the linear biases restored when the noise raises",
      raised and np.array_equal(structs.nuisance.gb[0, :nl], b1))

print("PASS" if not fails else f"FAIL: {fails}")
