"""The covariance's options that carry more of the data vector's model into its parts (`covariance_from_model`'s
choices `magnification`, `alignments`, and `feedback`), at low accuracy, at DC1's maximum-likelihood point with
massless neutrinos; each part of this script is one option, on its own.

magnification
  1. A nonzero BMAG is refused by default; with every BMAG zero, "model" gives the default's covariance bit for bit.
  2. The Gaussian part's mean signal against the data vector's own (`spectra` "model"), as close with BMAG as without.
  3. Lenses that only magnify (b1 = 0, BMAG = 1, the lenses' n(z) the sources'): their window is the sources' lensing
     efficiency, so gamma_t of (lens i, source j) and of (lens j, source i) have the same connected covariance, and
     that of a lens-only and a source-only pair agree as their operators do.
alignments
  4. "linear" with A1 = 0 is the default bit for bit. The connected part is a polynomial of degree 4 in A1, and the
     super-sample part too: five amplitudes give the sixth.
feedback
  5. A constant suppression S = s: with "suppress," the connected part is s^2 times the one without baryons and the
     super-sample part s^2 times it in both choices; without, the connected part is unchanged. A `RatioTable`'s
     values are read back at the table's nodes.
feedback_hod
  6. With an HOD and its own one-halo term (`hod_connected` "one_halo"), a constant S gives S^2 times the connected
     part again; and with an S that varies with k and z, the one-halo correction's rows are those of the operators
     multiplied by S(k, z), shell by shell.
stretch
  7. The lens bins' photo-z stretch: 1 is the default bit for bit; from 0.825 (bin 1) to 1.175 (bin 8), whose tail passes
     the n(z) tables' edge, the Gaussian part's mean signal follows the data vector's own spectra within 0.04 error
     bars (0.3 before the radial shells followed the tail), and cosmic shear's covariance moves by less than
     1e-4 of sqrt(C_ii C_jj): the first radial shell is longer, so its quadrature nodes move (4e-5 at low accuracy).

Usage: python cov_model_options.py <magnification|alignments|feedback|feedback_hod|stretch> ...   (the inputs' folder in
       PYCOSMOLIKE_DATA; each part alone in a process, 1 to 3 minutes)
"""
import json
import os
import sys

import numpy as np

from pycosmolike import Config, Model
from pycosmolike.cosmology import FeedbackProvider
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.forecast import covariance_from_model

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
NBIN = 8
PARTS = ("gaussian", "ssc", "cng", "total")
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


def every(name, value):
    return {f"roman_{name}{i+1}": value for i in range(NBIN)}


point = dict(json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json"))), mnu=0.0)
tables = likelihood_tables(point)
model = Model.from_config(Config.roman_real(os.path.join(DATA, "dc1_real")))


def covariance(params, given=tables, **choices):
    """The covariance's parts at a point under the choices, the model set up again for it."""
    model.activate()
    model.update(params, given)
    return covariance_from_model(model, params, given, low=True, choices=choices).compute()


def apart(a, b, total):
    """The largest difference of two matrices, in units of sqrt(C_ii C_jj) of a total covariance."""
    sigma = np.sqrt(np.diag(total))
    return np.max(np.abs(a - b)/np.outer(sigma, sigma))


def block(result, part, first, second):
    """One part's block between two rows (probe, A, B)."""
    rows = [tuple(int(x) for x in row) for row in result["rows"]]
    n = result["signal"].shape[1]
    i, j = rows.index(first), rows.index(second)
    return result[part][i*n:(i + 1)*n, j*n:(j + 1)*n]


def magnification():
    bmag = {f"roman_BMAG_{i+1}": 0.3*(i + 1) for i in range(NBIN)}
    try:
        covariance(dict(point, **bmag))
        check("a nonzero BMAG refused by default", False)
    except ValueError as error:
        check("a nonzero BMAG refused by default", "magnification" in str(error))
    plain = covariance(point)
    zero = covariance(dict(point, **every("BMAG_", 0.0)), magnification="model")
    check("every BMAG zero: the default's covariance, bit for bit",
          all(np.array_equal(plain[p], zero[p]) for p in PARTS))
    off = []
    for params in (point, dict(point, **bmag)):
        own = covariance(params, magnification="model")
        vector = covariance(params, magnification="model", spectra="model")
        sigma = np.sqrt(np.diag(own["total"])).reshape(own["signal"].shape)
        lens = own["rows"][:, 0] >= 2
        off.append(np.max(np.abs(own["signal"] - vector["signal"])[lens]/sigma[lens]))
    print(f"the signal of gamma_t and w against the vector's spectra: {off[0]:.3g} error bars without BMAG, "
          f"{off[1]:.3g} with", flush=True)
    check("the magnified signal follows the data vector's", off[1] < max(2*off[0], 0.02))
    moved = [apart(own[p], plain[p], plain["total"]) for p in PARTS]
    print("largest change with BMAG in sqrt(C_ii C_jj), by part:", np.round(moved, 4), flush=True)
    check("every part moves", min(moved) > 1e-4)

    only = covariance(dict(point, **every("B1_", 0.0), **every("BMAG_", 1.0), **every("M", 0.0)),
                      magnification="model")
    i, j = 3, 6
    a, b = (2, i, NBIN + j), (2, j, NBIN + i)
    one, two = block(only, "cng", a, a), block(only, "cng", b, b)
    off = np.max(np.abs(one - two))/np.max(np.abs(one))
    apart_from_bias = np.max(np.abs(block(plain, "cng", a, a) - block(plain, "cng", b, b)))/np.max(np.abs(one))
    print(f"connected gamma_t covariance, (4, 7) against (7, 4): {off:.2g} of the largest ({apart_from_bias:.2g} for "
          "lenses with b1)", flush=True)
    check("lenses that only magnify weigh the shells as sources do", off < 1e-6 and apart_from_bias > 0.1)


def alignments():
    plain = covariance(dict(point, roman_A1_1=0.0))
    same = covariance(dict(point, roman_A1_1=0.0), alignments="linear")
    check("A1 = 0: the default's covariance, bit for bit", all(np.array_equal(plain[p], same[p]) for p in PARTS))
    amplitudes = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    runs = [covariance(dict(point, roman_A1_1=a), alignments="linear") for a in amplitudes]
    new = 3.0
    weights = [np.prod([(new - b)/(a - b) for b in amplitudes if b != a]) for a in amplitudes]
    ahead = covariance(dict(point, roman_A1_1=new), alignments="linear")
    for part in ("ssc", "cng"):
        predicted = sum(w*r[part] for w, r in zip(weights, runs))
        off = apart(predicted, ahead[part], ahead["total"])
        change = apart(ahead[part], plain[part], ahead["total"])
        print(f"{part}: the sixth amplitude from five within {off:.2g} (the change from A1 = 0: {change:.2g})")
        check(f"{part} is a polynomial of degree 4 in A1, and moves", off < 1e-9 and change > 1e-3)
    none = covariance(dict(point, roman_A1_1=new))
    check("without the option, the two parts take no alignments",
          all(np.array_equal(none[p], plain[p]) for p in ("ssc", "cng")))


def feedback():
    s = 0.8
    constant = FeedbackProvider(tables, lambda log10k, z: np.full((len(log10k), len(z)), s))
    plain = covariance(point)
    left = covariance(point, constant)
    scaled = covariance(point, constant, feedback="suppress")
    check("without the option, the connected part is unchanged, bit for bit",
          np.array_equal(left["cng"], plain["cng"]))
    connected = apart(scaled["cng"]/s**2, plain["cng"], plain["total"])
    print(f"the connected part over S^2: {connected:.2g} of sqrt(C_ii C_jj)", flush=True)
    check("with it, S^2 times it", connected < 1e-12 and apart(scaled["cng"], plain["cng"], plain["total"]) > 1e-3)
    off = [apart(r["ssc"]/s**2, plain["ssc"], plain["total"]) for r in (left, scaled)]
    print("the super-sample part over S^2, off by", off, "of sqrt(C_ii C_jj)", flush=True)
    check("the super-sample part is S^2 times it in both", max(off) < 1e-10)
    from pycosmolike.covariance.covariance import HUBBLE_DISTANCE, Covariance
    log10k, z = np.linspace(-3, 2, 41), np.linspace(3, 0, 13)
    table = 0.1*np.sin(log10k)[:, None]*(1 + z)[None, :]
    read = Covariance.feedback_suppression({"log10k": log10k, "z": z, "lnS": table})
    back = np.array([read(10.0**log10k*HUBBLE_DISTANCE, x) for x in z]).T
    check("a table's values read back at its nodes", np.allclose(back, np.exp(table), rtol=1e-12))
    differences = {d["aspect"]: d["status"] for d in covariance_from_model(
        model_at(point, constant), point, constant, low=True).differences}
    check("model_differences names the connected part", differences["baryonic feedback, connected part"] == "differs")


def feedback_hod():
    from pycosmolike.covariance import hod_trispectrum
    hod = dict(point, **json.load(open(os.path.join(HERE, "params", "hod_dc1_density.json"))))
    config = Config.roman_real(os.path.join(DATA, "dc1_real"))
    config.tracers.update({"include_HOD_GX": 1})
    config.twopoint.update({"adopt_limber_gs": 1, "adopt_limber_gg": 1})
    galaxies = Model.from_config(config)
    s, plain_form, calls = 0.8, hod_trispectrum.one_halo_correction, []

    def recorded(settings, **kwargs):
        out = plain_form(settings, **kwargs)
        calls.append((settings, kwargs, out[0]))
        return out

    hod_trispectrum.one_halo_correction = recorded
    choices = {"galaxies": "model", "hod_connected": "one_halo", "feedback": "suppress"}
    parts = []
    for ratio in (1.0, s):
        given = FeedbackProvider(tables, lambda log10k, z, r=ratio: np.full((len(log10k), len(z)), r))
        galaxies.activate()
        galaxies.update(hod, given)
        parts.append(covariance_from_model(galaxies, hod, given, low=True, choices=choices).compute())
    off = apart(parts[1]["cng"]/s**2, parts[0]["cng"], parts[0]["total"])
    size = apart(calls[0][2], 0.0*calls[0][2], parts[0]["total"])
    print(f"the connected part over S^2: {off:.2g} of sqrt(C_ii C_jj); the one-halo correction {size:.2g}", flush=True)
    check("with the HOD's one-halo term, S^2 times it", off < 1e-12 and size > 1e-3)
    settings, kwargs, _ = calls[0]
    shell = kwargs["geometry"].shape[1]//2
    one = dict(kwargs, geometry=kwargs["geometry"][:, shell:shell + 1], measure=kwargs["measure"][shell:shell + 1],
               pair_window=kwargs["pair_window"][:, shell:shell + 1])

    def varying(k, z):
        return np.exp(-0.05*np.log1p(np.asarray(k)/3000.0)*(1.0 + z))

    k = (kwargs["coarse_ell"] + 0.5)/one["geometry"][2, 0]
    factor = varying(k, 1.0/one["geometry"][0, 0] - 1.0)
    direct = plain_form(settings, **dict(one, suppression=varying))[0]
    by_hand = plain_form(settings, **dict(one, suppression=None, transform=kwargs["transform"]*factor))[0]
    print(f"S over the shell's multipoles: {factor.min():.3f} to {factor.max():.3f}", flush=True)
    check("an S(k, z) that varies: the operators times S", np.allclose(direct, by_hand, rtol=1e-12, atol=0.0)
          and factor.max() - factor.min() > 0.05)


def stretch():
    ones, wide = every("STRETCH_L", 1.0), {f"roman_STRETCH_L{i+1}": 0.825 + 0.05*i for i in range(NBIN)}
    plain, same = covariance(point), covariance(dict(point, **ones))
    check("a stretch of 1: the default's covariance, bit for bit",
          all(np.array_equal(plain[p], same[p]) for p in PARTS))
    own, vector = covariance(dict(point, **wide)), covariance(dict(point, **wide), spectra="model")
    sigma = np.sqrt(np.diag(own["total"])).reshape(own["signal"].shape)
    off = np.max(np.abs(own["signal"] - vector["signal"])/sigma)
    print(f"the signal against the vector's spectra, stretched by 0.825 to 1.175: {off:.3g} error bars", flush=True)
    moved = np.max(np.abs(own["signal"] - plain["signal"])/sigma)
    check("the signal follows the stretched n(z)", off < 0.04 and moved > 1)
    shear = own["rows"][:, 0] < 2
    n = own["signal"].shape[1]*int(np.sum(shear))
    off = max(apart(own[p][:n, :n], plain[p][:n, :n], plain["total"][:n, :n]) for p in PARTS)
    print(f"cosmic shear's covariance, the shells' far edge moved: {off:.2g} of sqrt(C_ii C_jj)", flush=True)
    check("cosmic shear's covariance unchanged but for the first shell's nodes", off < 1e-4)


def model_at(params, given):
    model.activate()
    model.update(params, given)
    return model


PARTS_OF_THE_SCRIPT = {"magnification": magnification, "alignments": alignments, "feedback": feedback,
                       "feedback_hod": feedback_hod, "stretch": stretch}
for name in sys.argv[1:] or ("magnification", "alignments", "feedback", "feedback_hod", "stretch"):
    PARTS_OF_THE_SCRIPT[name]()
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
