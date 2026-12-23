"""CMB lensing beside the 3x2pt vector (`pycosmolike.covariance.cmb`, a prototype), at DC1's assumed truth and low
accuracy (about 3 minutes; the inputs' folder in PYCOSMOLIKE_DATA).

1. A source bin handed over as the new field, with its window, spectra, and noise: the new blocks are the covariance's
   own blocks of that bin, part by part, in Fourier and in real space, and with the linear alignments, the shear
   calibration, and the tidal response on.
2. The cross-spectra's band powers on the covariance's shells against `cmb_lensing_vector`'s own quadrature, in both
   spaces, and at the bands' centers.
3. The joint covariance: the 3x2pt block unchanged; positive definite, in both spaces; the auto-spectrum's Gaussian
   variance by hand; a larger area for the auto-spectrum, its share of the modes.
4. A noise so high that the convergence says nothing: the 3x2pt errors as they are; a low one: smaller errors.
5. What is not covered refused by name.

Usage: python cmb_covariance.py
"""
import json
import os

import numpy as np

from pycosmolike import Config, Model, covariance_from_model
from pycosmolike.cmb_lensing import cmb_lensing_vector
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.covariance.cmb import _extended, _legs, joint_covariance, nested_variances

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


def setup(space, choices):
    with open(os.path.join(HERE, "params", f"dc1_{space}_assumed_truth.json")) as f:
        point = json.load(f)
    if space == "real":
        config = Config.roman_real(os.path.join(DATA, "dc1_real"))
    else:
        config = Config.from_dataset(os.path.join(DATA, "fourier", "dc1_fourier"), "dc1.dataset",
                                     layout={"ggl_exclude": [[7, 0], [7, 1]]})
    model = Model.from_config(config)
    given = likelihood_tables(point, kmax=5.0 if space == "real" else 20.0, space=space)
    model.update(point, given)
    cov = covariance_from_model(model, point, given, low=True, choices=dict(choices, neutrinos="cb"))
    cov.compute()
    return cov


# 1. Plain choices, whose mean signals are the field spectra themselves.
plain = {"ia": {"ia": "none"}, "nonlimber": False, "rsd": False, "shear_calibration": False}
fuller = {"alignments": "linear", "tidal": "tree_level", "nonlimber": False, "rsd": False}
for space, label, choices in (("fourier", "fourier", plain), ("real", "real", plain),
                              ("fourier", "fourier with alignments, calibration, and tides", fuller),
                              ("real", "real with alignments, calibration, and tides", fuller)):
    cov = setup(space, choices)
    result, nlens = cov.result, cov.result["nlens"]
    bin_ = nlens + 5
    probe = 2 if space == "real" else 0  # In real space, the galaxy-galaxy lensing's operator alone.
    partners = [0, 3] if space == "real" else [0, 3, nlens + 1, nlens + 2]
    new = result["field_spectra"].shape[1]
    twin = _extended(cov, result, cov.windows[bin_], _legs(result["ell"], space)[1],
                     result["field_spectra"][:, :, bin_], result["field_spectra"][:, bin_, bin_], result["noise"][bin_],
                     np.array([(a, new) for a in partners]), np.array([result["operators"][probe]]*len(partners)))
    rows, nbin = result["rows"], result["operators"].shape[1]
    kind = [2 if a < nlens else 0 for a in partners]
    place = [int(np.flatnonzero((rows[:, 0] == k) & (rows[:, 1] == min(a, bin_)) & (rows[:, 2] == bin_))[0])
             for k, a in zip(kind, partners)]
    own = np.concatenate([np.arange(p*nbin, (p + 1)*nbin) for p in place])
    apart = np.flatnonzero(np.repeat(np.all(rows[:, 1:] != bin_, axis=1), nbin))  # The new field's noise is its own.
    size = np.sqrt(np.diag(result["total"]))
    for part in ("gaussian", "ssc", "cng"):
        expected = result[part]
        off = np.abs(twin[f"{part}_cross"][apart] - expected[np.ix_(apart, own)])/np.outer(size[apart], size[own])
        inner = np.abs(twin[f"{part}_own"] - expected[np.ix_(own, own)])/np.outer(size[own], size[own])
        if space == "real" and part == "gaussian":  # The pure noise is the pair counts' there, not the modes'.
            pure = result["noise"][partners][:, None]*result["noise"][bin_]
            inner = inner[~np.eye(len(partners), dtype=bool).repeat(nbin, 0).repeat(nbin, 1)]
        check(f"{label}, {part}: a source bin as the new field, within {max(off.max(), inner.max()):.1e} of "
              "sqrt(C_ii C_jj)", max(off.max(), inner.max()) < 1e-10)

# 2.
middle = setup("fourier", {"fourier_bands": "centers"})  # The spectra at the bands' centers, both vectors'.
limits = [np.asarray(middle.result["settings"][name]) for name in ("band_first", "band_last")]
at_centers = joint_covariance(middle, 1e-8, *limits)
theirs = cmb_lensing_vector(middle.model, *limits, centers=middle.model.layout.ell)
off = np.abs(at_centers["vector"]/theirs - 1).max()
check(f"at the bands' centers: the vector within {off:.1e} of its own quadrature", off < 2e-3)
sky = middle.result["settings"]["area_deg2"]*(np.pi/180)**2/(4*np.pi)
count = np.array([np.sum(2*np.arange(lo, hi + 1) + 1) for lo, hi in zip(*limits)])
size = len(count)
check("and the auto-spectrum's Gaussian variance by hand", np.allclose(
    np.diag(at_centers["gaussian"])[-size:], 2*(theirs[-size:] + 1e-8)**2/(count*sky), rtol=1e-4))
try:
    joint_covariance(middle, 1e-8, limits[0][:-1], limits[1][:-1])
    check("other bands than the centers' refused", False)
except ValueError as error:
    check("other bands than the centers' refused", "centers" in str(error))

cov = setup("fourier", {"fourier_bands": "averages"})
settings = cov.result["settings"]
first, last = np.asarray(settings["band_first"]), np.asarray(settings["band_last"])
joint = joint_covariance(cov, 1e-8, first, last)
vector = cmb_lensing_vector(cov.model, first, last)
ratio = joint["vector"]/vector
nlens, nfield, nband = cov.result["nlens"], cov.windows.shape[0], len(first)
for name, at in (("gk", slice(0, nlens*nband)), ("sk", slice(nlens*nband, nfield*nband))):
    print(f"  {name}: the shells' vector over the quadrature's, {ratio[at].min():.5f} to {ratio[at].max():.5f}")
check("the band powers on the shells within 2e-3 of their own quadrature", np.all(np.abs(ratio - 1) < 2e-3))

# 3.
n = joint["ndata"]
check("the 3x2pt block unchanged", np.array_equal(joint["total"][:n, :n], cov.result["total"]))
check("symmetric", np.allclose(joint["total"], joint["total"].T, rtol=1e-12))
sigma = np.sqrt(np.diag(joint["total"]))
smallest = np.linalg.eigvalsh(joint["total"]/np.outer(sigma, sigma))[0]
check(f"positive definite (smallest eigenvalue of the correlation {smallest:.1e})", smallest > 0)
f_sky = settings["area_deg2"]*(np.pi/180)**2/(4*np.pi)
band = nband//2
modes = np.arange(first[band], last[band] + 1)
fine = cmb_lensing_vector(cov.model, modes, modes, probes=("kk",))
hand = np.sum((2*modes + 1)*2*(fine + 1e-8)**2)/np.sum(2*modes + 1)**2/f_sky
check("the auto-spectrum's Gaussian variance by hand",
      abs(joint["gaussian"][-nband + band, -nband + band]/hand - 1) < 1e-5)
wide = joint_covariance(cov, 1e-8, first, last, auto_area_deg2=4*settings["area_deg2"])
check("a four times larger area for the auto-spectrum: a fourth of its Gaussian variance",
      np.allclose(np.diag(wide["gaussian"])[-nband:]*4, np.diag(joint["gaussian"])[-nband:], rtol=1e-12))
check("and of its Gaussian covariance with every other entry",
      np.allclose(wide["gaussian"][-nband:, :-nband]*4, joint["gaussian"][-nband:, :-nband], rtol=1e-12))
ratio = np.diag(wide["ssc"])[-nband:]/np.diag(joint["ssc"])[-nband:]
crossed = wide["ssc"][-nband:, :36*nband]/joint["ssc"][-nband:, :36*nband]
print(f"  its super-sample variance times {ratio.min():.3f} to {ratio.max():.3f}, its super-sample covariance with "
      f"the shear times {np.median(crossed):.3f}")
check("its super-sample part falls, the crossed blocks within Cauchy and Schwarz's bound",
      np.all((ratio > 0) & (ratio < 1)) and 0 < np.median(crossed) < np.sqrt(ratio.max()))
white = nested_variances(0.07, 4.0, np.ones((1, 12000)))[:, 0]
check(f"on a white power, the nested disks' variances over the smaller one's, {white[0]:.4f} and {white[1]:.4f}: 1/4",
      np.allclose(white, 0.25, rtol=5e-3))
check("and the entries without it as they were",
      np.array_equal(wide["total"][:-nband, :-nband], joint["total"][:-nband, :-nband]))
smallest = np.linalg.eigvalsh(wide["total"]/np.sqrt(np.outer(np.diag(wide["total"]), np.diag(wide["total"]))))[0]
check(f"positive definite (smallest eigenvalue {smallest:.1e})", smallest > 0)

edges = np.array([30, 60, 120, 250, 500, 1000, 2000])
angular = setup("real", {})
mixed = joint_covariance(angular, 1e-8, edges[:-1], edges[1:] - 1)
smallest = np.linalg.eigvalsh(mixed["total"]/np.sqrt(np.outer(np.diag(mixed["total"]), np.diag(mixed["total"]))))[0]
alone_real = np.linalg.eigvalsh(angular.result["total"]/np.sqrt(np.outer(np.diag(angular.result["total"]),
                                                                         np.diag(angular.result["total"]))))[0]
check(f"beside the angular bins: positive definite (smallest eigenvalue {smallest:.1e}, {alone_real:.1e} without "
      "CMB lensing)", smallest > 0)

low_edges = np.array([2, 3, 5, 10, 50])
low_bands = joint_covariance(angular, 1e-8, low_edges[:-1], low_edges[1:] - 1, probes=("gk", "sk"))["vector"]
ratio = low_bands/cmb_lensing_vector(angular.model, low_edges[:-1], low_edges[1:] - 1, probes=("gk", "sk"))
check(f"the band powers from l = 2 beside the angular bins, within {np.abs(ratio - 1).max():.1e} of the quadrature",
      np.abs(ratio - 1).max() < 2e-3)

# A covariance whose model is at another point, or has another one's alignments.
again = joint_covariance(angular, 1e-8, edges[:-1], edges[1:] - 1)
check("called again: the same", np.array_equal(again["total"], mixed["total"]))
given_ia = setup("fourier", {"ia": {"ia": "NLA", "A1": [2.0]*(nfield - nlens)}})
before = joint_covariance(given_ia, 1e-8, first, last)
cov.model.activate()
after = joint_covariance(given_ia, 1e-8, first, last)
check("alignments of its own, another model active in between: the same",
      np.allclose(after["total"], before["total"], rtol=1e-12) and np.allclose(after["vector"], before["vector"],
                                                                               rtol=1e-12))
with open(os.path.join(HERE, "params", "dc1_real_assumed_truth.json")) as f:
    here = json.load(f)
for name, value in (("As_1e9", 1.1*here["As_1e9"]), ("roman_A1_1", here["roman_A1_1"] + 1.0),
                    ("roman_B1_1", 1.2*here["roman_B1_1"])):
    moved = dict(here, **{name: value})
    angular.model.activate()
    angular.model.update(moved, likelihood_tables(moved, kmax=5.0, space="real"))
    try:
        joint_covariance(angular, 1e-8, edges[:-1], edges[1:] - 1)
        check(f"the model moved in {name} since: refused", False)
    except ValueError as error:
        check(f"the model moved in {name} since: refused", "moved" in str(error))

# 4. One amplitude of every spectrum with a source leg, sigma8-like: 2 for the shear pairs, 1 for the crossed ones.
rows = cov.result["rows"]
slope = np.concatenate(((np.repeat((rows[:, 1:] >= nlens).sum(axis=1), nband)*cov.result["signal"].ravel()),
                        np.repeat([1]*nlens + [2]*(nfield - nlens) + [2], nband)*joint["vector"]))
alone = slope[:n] @ np.linalg.solve(cov.result["total"], slope[:n])
gains = {}
for level in (1e-2, 1e-7, 1e-8):
    total = joint_covariance(cov, level, first, last)["total"]
    gains[level] = float(np.sqrt(slope @ np.linalg.solve(total, slope)/alone))
print("  the gain in an amplitude's error, by the noise level: "
      + ", ".join(f"{level:g}: {gain:.4f}" for level, gain in gains.items()))
check("no gain at a hopeless noise, and more at a lower one", abs(gains[1e-2] - 1) < 1e-3
      and 1 < gains[1e-7] < gains[1e-8])

# 5.
for what, call in (("an unknown probe", lambda: joint_covariance(cov, 1e-8, first, last, probes=("yk",))),
                   ("a band beyond the multipoles", lambda: joint_covariance(cov, 1e-8, first, last + 10**5)),
                   ("a negative noise", lambda: joint_covariance(cov, -1.0, first, last)),
                   ("an area within the footprint's", lambda: joint_covariance(cov, 1e-8, first, last,
                                                                               auto_area_deg2=100.0))):
    try:
        call()
        check(f"{what} refused", False)
    except ValueError as error:
        check(f"{what} refused", "joint_covariance" in str(error))
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
