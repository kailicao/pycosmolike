"""The guards of the object-oriented classes, on DC1's real-space data (one active Model per process; README, The
object-oriented package).

Two models in one process: model A at the ML point and at a second point (the references), then a second Model B
with another configuration (IA_redshift_evolution 2, no excluded lens-source pair), whose setup takes CosmoLike's
global structures. A must then raise instead of computing a corrupted vector (the review of Nov 20, 2026 measured
chi^2 1352.8 against 473.7 without the guard); after `A.activate()`, A's vector at its last point and at the ML
point must equal the references bit for bit, and B, superseded in turn, must raise, then give its own vector again
after `B.activate()`. Then the code version: changing `pycosmolike.settings.cosmolike_version` after the setup must
raise. Last, the likelihood made from arrays (`Likelihood(data, covariance, layout, mask)`) against the files'.

Usage: python oo_guards.py <repo>   (prints PASS or the failures; exit status 1 on a failure)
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

B = os.environ["PYCOSMOLIKE_BUILD"]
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
REF = np.load(os.path.join(repo, "tests", "references", "real_ml.npy"))  # main's frozen vector (test_references.py)
print("  chi2 at the ML point:", repr(float(like.chi2(dv1))), flush=True)
check("chi2 at the ML point, as the frozen reference's", float(like.chi2(dv1)) == float(like.chi2(REF)))
check("B.compute_data_vector raises", raises(lambda: Bm.compute_data_vector()))
Bm.activate()
check("B after activate, bit for bit", same(Bm.compute_data_vector(), dvB))
check("a model not set up raises", raises(lambda: Model(cfg).update(P, ML)))

# The code version is the configuration's, fixed at the setup (accuracy.cosmolike_version); a change of the package's
# setting afterwards raises instead of mixing the versions' caches.
from pycosmolike import settings  # noqa: E402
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

print("PASS" if not failures else f"FAILED: {failures}", flush=True)
sys.exit(1 if failures else 0)
