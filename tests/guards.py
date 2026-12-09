"""The guards of the classes, on DC1's real-space data (one active Model per process; README, The classes).

Two models in one process: model A at the ML point and at a second point (the references), then a second Model B with
another configuration (IA_redshift_evolution 2, no excluded lens-source pair), whose setup takes CosmoLike's global
structures. A must then raise instead of computing a corrupted vector (the review of Nov 20, 2026 measured chi^2 1352.8
against 473.7 without the guard); after `A.activate()`, A's vector at its last point and at the ML point must equal the
references bit for bit, and B, superseded in turn, must raise, then give its own vector again after `B.activate()`. Then
the code version: changing `pycosmolike.support.settings.cosmolike_version` after the setup must raise. Then the
likelihood made from arrays (`Likelihood(data, covariance, layout, mask)`) against the files', and the cached two-point
arrays read-only. Last, three inputs this version refuses: the 5x2pt probes, a GGL pair outside the bins, and a baryonic
scenario; the covariance without a model, without the code it borrows on Python's path, names the folder to put there;
and the DC1 covariance settings need no checkout. Then the HOD galaxy spectra's refusals (non-Limber galaxy-galaxy
lensing or clustering, as CosmoLike stops on them, and a point without the HOD); what the luminosity-function
alignments refuse (a missing setting or parameter, and a shear probe, at which CosmoLike stops), and their vector with
"wtheta" (no alignments in it); and the halo model's intrinsic alignments refused where the C stops (TATT, the HOD,
non-Limber galaxy-galaxy lensing) and without their parameters. Last, the tables' change tests count a NaN as a
change, as CosmoLike's `fdiff` does, and a covariance file with an index out of range is refused, naming the row.

Usage: python guards.py <repo>   (prints PASS or the failures; exit status 1 on a failure)
"""
import json
import os
import sys

import numpy as np

repo = sys.argv[1]
sys.path.insert(0, repo)
from pycosmolike.config import Config  # noqa: E402
from pycosmolike.likelihood import Likelihood  # noqa: E402
from pycosmolike.model import Model  # noqa: E402

B = os.environ["PYCOSMOLIKE_DATA"]
FOLDER, DATASET = os.path.join(B, "dc1_real"), "dc1.dataset"
P = json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json")))
P2 = {k: (v*1.02 if k.startswith(("roman_B1_", "roman_A1_")) else v + 1e-3 if k.startswith(("roman_M", "roman_DZ_S"))
          else v) for k, v in P.items()}
ML = dict(np.load(os.path.join(B, "camb_dc1_real_ml.npz")))
TRUTH = dict(np.load(os.path.join(B, "camb_dc1_real_truth.npz")))
failures = []


def check(name: str, ok: bool) -> None:
    print(f"{name}: {'ok' if ok else 'FAILED'}", flush=True)
    if not ok:
        failures.append(name)


def raises(f) -> bool:
    try:
        f()
    except RuntimeError as e:
        print("  raised:", str(e)[:100], "...", flush=True)
        return True
    return False


def same(a: np.array, b: np.array) -> bool:
    return a.shape == b.shape and np.array_equal(a.view(np.uint64), b.view(np.uint64))


cfg = Config.from_dataset(FOLDER, DATASET)
A = Model.from_config(cfg)
like = Likelihood.from_config(cfg, A.layout)
A.update(P, ML)
dv1 = A.compute_data_vector(like.mask)
A.update(P2, TRUTH)
dv2 = A.compute_data_vector(like.mask)

cfgB = Config.from_dataset(FOLDER, DATASET, tracers={"IA_redshift_evolution": 2}, layout={"ggl_exclude": []})
Bm = Model.from_config(cfgB)
Bm.update(P, ML)
dvB = Bm.compute_data_vector()
check("A inactive after B's setup", not A.is_active() and Bm.is_active())
check("A.update raises", raises(lambda: A.update(P, ML)))
check("A.compute_data_vector raises", raises(lambda: A.compute_data_vector(like.mask)))

A.activate()
check("A active again, B superseded", A.is_active() and not Bm.is_active())
check("A at its last point after activate, bit for bit", same(A.compute_data_vector(like.mask), dv2))
A.update(P, ML)
check("A at the ML point after activate, bit for bit", same(A.compute_data_vector(like.mask), dv1))
REF = np.load(os.path.join(repo, "tests", "references", "real_ml.npy"))  # the frozen vector (test_references.py)
print("  chi2 at the ML point:", repr(float(like.chi2(dv1))), flush=True)
check("chi2 at the ML point, as the frozen reference's", float(like.chi2(dv1)) == float(like.chi2(REF)))
check("B.compute_data_vector raises", raises(lambda: Bm.compute_data_vector()))
Bm.activate()
check("B after activate, bit for bit", same(Bm.compute_data_vector(), dvB))
check("a model not set up raises", raises(lambda: Model(cfg).update(P, ML)))

# The code version is the configuration's, fixed at the setup (accuracy.cosmolike_version); a change of the package's
# setting afterwards raises instead of mixing the versions' caches.
from pycosmolike.support import settings  # noqa: E402
A.activate()
version = settings.cosmolike_version
settings.set_cosmolike_version("dc1" if version != "dc1" else "3ab49b0")
check("a changed cosmolike_version raises", raises(lambda: A.compute_data_vector(like.mask)))
settings.set_cosmolike_version(version)
check("the version restored, bit for bit", same(A.compute_data_vector(like.mask), dv1))
try:
    Config.from_dict({"accuracy": {"cosmolike_version": "dc2"}}).is_dc1()
    check("an unknown cosmolike_version raises ValueError", False)
except ValueError:
    check("an unknown cosmolike_version raises ValueError", True)

# The likelihood from arrays (the design's signature) gives the files' inverse covariance and chi^2 bit for bit.
like2 = Likelihood(like.data, like.cov, A.layout, like.mask)
check("Likelihood(data, covariance, layout, mask): the same inverse, bit for bit",
      same(like2.inv_cov, like.inv_cov) and same(like2.inv_cov_sqzd, like.inv_cov_sqzd))
check("Likelihood(data, covariance, layout, mask): the same chi2", like2.chi2(dv1) == like.chi2(dv1))

# The cached two-point arrays are read-only (the review's L1): a caller cannot change the next vector.
xp, xm = A.two_point.xi_pm()
try:
    xp *= 2.0
    check("xi_pm read-only", False)
except ValueError:
    check("xi_pm read-only", True)
check("the vector unchanged after the attempt, bit for bit", same(A.compute_data_vector(like.mask), dv1))

# Inputs this version refuses with a ValueError, where the translation in pycosmolike/_translated/ goes on: It ignores
# the CMB-lensing probes of 5x2pt and a GGL pair outside the bins without a word, and applies a baryonic scenario of
# CosmoLike's library, which this version does not hold. Last, since a refused setup may leave the globals half set.


def refuses(name: str, f, message: str) -> None:
    try:
        f()
    except ValueError as e:
        print("  raised:", str(e)[:100], flush=True)
        check(name, message in str(e))
        return
    check(name, False)


refuses("layout.probes 5x2pt refused",
        lambda: Model.from_config(Config.from_dataset(FOLDER, DATASET, layout={"probes": "5x2pt"})),
        "the CMB-lensing probes are not in this version")
refuses("a layout.ggl_exclude pair outside the bins refused",
        lambda: Model.from_config(Config.from_dataset(FOLDER, DATASET, layout={"ggl_exclude": [[9, 0]]})),
        "outside 8 lens and 8 source bins")
refuses("a baryonic scenario refused", lambda: type(A.cosmology.baryons)("owls_AGN"),
        "only None is supported")



def needs(name: str, f, module: str, folder: str) -> None:
    """f() with `module` made unimportable must raise an ImportError naming `folder`."""
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == module or k.startswith(module + ".")}
    sys.modules[module] = None
    try:
        f()
        check(name, False)
    except ImportError as e:
        print("  raised:", str(e)[:120], flush=True)
        check(name, folder in str(e))
    finally:
        del sys.modules[module]
        sys.modules.update(saved)


from pycosmolike.covariance import Covariance  # noqa: E402
from pycosmolike.forecast import roman_dc1_settings  # noqa: E402
S = roman_dc1_settings(P, low=True)
needs("a covariance without a model names the core's folder", lambda: Covariance(S, B).compute(),
      "cosmolike_notebook_utils", "cocoa-cosmolike-core")
saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.startswith(("cosmolike_notebook_utils",
                                                                            "roman_real_covariance"))}
sys.modules["cosmolike_notebook_utils"] = sys.modules["roman_real_covariance"] = None
try:
    check("the DC1 covariance settings need no checkout", roman_dc1_settings(P)["cosmology"]["H0"] == P["H0"])
except ImportError as e:
    check(f"the DC1 covariance settings need no checkout ({e})", False)
finally:
    del sys.modules["cosmolike_notebook_utils"], sys.modules["roman_real_covariance"]
    sys.modules.update(saved)


refuses("tracers.include_HOD_GX 1 with non-Limber galaxy-galaxy lensing refused",
        lambda: Model.from_config(Config.from_dataset(FOLDER, DATASET, tracers={"include_HOD_GX": 1},
                                                      twopoint={"adopt_limber_gs": 0, "adopt_limber_gg": 1})),
        "HOD C_l^gs is Limber-only")
refuses("tracers.include_HOD_GX 1 with non-Limber clustering refused",
        lambda: Model.from_config(Config.from_dataset(FOLDER, DATASET, tracers={"include_HOD_GX": 1},
                                                      twopoint={"adopt_limber_gs": 1, "adopt_limber_gg": 0})),
        "HOD C_l^gg is Limber-only")
HOD = Model.from_config(Config.from_dataset(FOLDER, DATASET, tracers={"include_HOD_GX": 1},
                                            twopoint={"adopt_limber_gs": 1, "adopt_limber_gg": 1}))
refuses("tracers.include_HOD_GX 1 without the HOD parameters refused", lambda: HOD.update(P, ML),
        "missing: roman_HOD_LGMMIN_1")


def vector(**sections):
    """A real-space vector at the ML point under DC1's configuration with `sections` changed."""
    m = Model.from_config(Config.from_dataset(FOLDER, DATASET, **sections))
    m.update(P, ML)
    return m.compute_data_vector()


# The luminosity-function alignments (IA_redshift_evolution 1) refuse a configuration or a point that lacks one of
# their inputs, and a shear probe, at which CosmoLike stops, before computing; with "wtheta" alone, nothing reads them.
LF = {"tracers": {"IA_redshift_evolution": 1, "luminosity_function": "GAMA"}, "survey": {"m_lim": 28.0}}
refuses("IA_redshift_evolution 1 without tracers.luminosity_function refused",
        lambda: vector(tracers={"IA_redshift_evolution": 1}, survey={"m_lim": 28.0}), "tracers.luminosity_function")
refuses("IA_redshift_evolution 1 without survey.m_lim refused",
        lambda: vector(tracers={"IA_redshift_evolution": 1, "luminosity_function": "DEEP2"}), "survey.m_lim")
refuses("IA_redshift_evolution 1 with a shear probe refused, as CosmoLike stops", lambda: vector(**LF),
        "IA_NLA_LF TT not supported")
LF["layout"] = {"probes": "wtheta"}
refuses("IA_redshift_evolution 1 without its parameters refused", lambda: vector(**LF), "roman_IA_ETA_HIGHZ missing")
LF_PARAMS = {"roman_A1_1": 5.92, "roman_A1_2": -0.47, "roman_IA_ETA_HIGHZ": 0.0, "roman_IA_BETA": 1.10,
             "roman_IA_LF_ALPHA": 0.0, "roman_IA_LF_P": 0.0, "roman_IA_LF_Q": 0.0, "roman_IA_LF_RED_ALPHA": 0.0,
             "roman_IA_LF_RED_P": 0.0, "roman_IA_LF_RED_Q": 0.0}
m = Model.from_config(Config.from_dataset(FOLDER, DATASET, **LF))
m.update(dict(P, **LF_PARAMS), ML)
check("IA_redshift_evolution 1 with wtheta: the vector of IA_redshift_evolution 3, bit for bit",
      same(m.compute_data_vector(), vector(layout={"probes": "wtheta"})))
refuses("tracers.include_halo_IA 1 with TATT refused",
        lambda: vector(tracers={"include_halo_IA": 1, "IA_model": 1}, twopoint={"adopt_limber_gs": 1}),
        "supports the NLA model only")
refuses("tracers.include_halo_IA 1 with the HOD refused",
        lambda: vector(tracers={"include_halo_IA": 1, "include_HOD_GX": 1}, twopoint={"adopt_limber_gs": 1}),
        "needs include_HOD_GX = 0 and the Limber gs")
refuses("tracers.include_halo_IA 1 with non-Limber galaxy-galaxy lensing refused",
        lambda: vector(tracers={"include_halo_IA": 1}), "needs include_HOD_GX = 0 and the Limber gs")
refuses("tracers.include_halo_IA 1 without its parameters refused",
        lambda: vector(tracers={"include_halo_IA": 1}, twopoint={"adopt_limber_gs": 1}),
        "the parameter roman_IA_HALO_A1H is missing")

# The change tests count a NaN as a change, as CosmoLike's fdiff does; a value within the tolerance stays unchanged.
from pycosmolike.cosmology.cosmology import changed  # noqa: E402
from pycosmolike.tracers.tracer import _differs  # noqa: E402
x = np.array([1.0, 2.0])
check("a NaN counts as a change (Cosmology)",
      changed(x, np.array([1.0, np.nan])) and changed(np.array([np.nan, 2.0]), x))
check("a change within the tolerance does not (Cosmology)", not changed(x, x*(1 + 1e-15)))
check("a NaN counts as a change (Tracer)", list(_differs(x, np.array([1.0, np.nan]))) == [False, True])

# A covariance file with an index out of range is refused, naming the row (no wrap of a negative index).
cov = np.zeros((3, 3))
for bad in ([[0, 0, 1.0], [-1, 0, 2.0]], [[0, 0, 1.0], [0, 3, 2.0]]):
    try:
        Likelihood._fill_cov(np.array(bad), 3, np.ones(3, dtype=np.int64), cov)
        check(f"a covariance index out of range refused: {bad[1][:2]}", False)
    except ValueError as e:
        check(f"a covariance index out of range refused: {bad[1][:2]}", "row 1" in str(e))

print("PASS" if not failures else f"FAILED: {failures}", flush=True)
sys.exit(1 if failures else 0)
