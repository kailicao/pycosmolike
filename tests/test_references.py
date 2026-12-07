"""The frozen references of main: the DC1 data vectors and covariance from the new classes, in two checks.

1. Bit for bit (their 64-bit patterns) against main's own results (tests/references/), so that any change to the
   numbers shows.
2. Within the tolerance against the translation's results (tests/references/translation/: those of the tree both
   branches were split from, where the classes and the translation gave the same bits). main's kernels may reorder
   the C's arithmetic where the result stays within the C's own spread across compilers (tests/results.md): a data
   vector passes if its Delta chi^2 against the translation's, under DC1's covariance on the mask's kept entries, is
   at most 1e-18, and its largest difference at most 1e-9 of an error bar.

The data vectors are stored as NPY: real space at the Fisher paper's maximum-likelihood point and at a second point
with the nuisance parameters moved, Fourier space with non-Limber and with Limber gs and gg, and both again under the
version toggle's "dc1". The covariance (143 MB an archive) is stored as the SHA-256 of each array's bytes
(tests/references/covariance.json), at low accuracy (COV_LOW=1) and at full accuracy, so only the first check applies
to it; its differences from the translation's are measured in tests/results.md.

After a change that is meant to move the numbers (and stays within the tolerance), REFREEZE=1 writes main's references
from the run (the vectors' NPY files, the covariance's hashes at the level run), then checks them as usual.

Usage, from this folder (the inputs as tests/README.md describes; one process for each run):
    python test_references.py vectors          # "3ab49b0": real space at two points, Fourier space 0 0 and 1 1
    PYCOSMOLIKE_VERSION=dc1 python test_references.py vectors-dc1   # the same under "dc1", with CAMB 1.5.9
    COV_LOW=1 python test_references.py covariance   # or without COV_LOW, at full accuracy (about 4 minutes)
Each run prints one line per check and ends with PASS, or exits with status 1.
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
import driver  # noqa: E402

REF = os.path.join(HERE, "references")
TRANSLATION = os.path.join(REF, "translation")
DCHI2_MAX, SIGMA_MAX = 1e-18, 1e-9
REFREEZE = bool(os.environ.get("REFREEZE"))
B = driver.BUILD
bad = []


def same(name, a, ref_file, like):
    if REFREEZE:
        np.save(os.path.join(REF, ref_file), a)
    r = np.load(os.path.join(REF, ref_file))
    ok = r.shape == a.shape and r.dtype == a.dtype and np.array_equal(r.view(np.uint64), a.view(np.uint64))
    t = np.load(os.path.join(TRANSLATION, ref_file))
    d = (a - t)[like.mask > 0]
    dchi2 = float(d @ like.inv_cov_sqzd @ d)
    sig = float(np.max(np.abs(d) / np.sqrt(np.diag(like.cov_sqzd)))) if d.size else 0.0
    within = dchi2 <= DCHI2_MAX and sig <= SIGMA_MAX
    print(f"{name}: {'identical' if ok else 'DIFFERENT'}; against the translation's, Delta chi2 {dchi2:.2e}, "
          f"largest difference {sig:.2e} of an error bar: {'within' if within else 'BEYOND'} the tolerance",
          flush=True)
    if not ok:
        bad.append(name)
    if not within:
        bad.append(name + " (tolerance)")


def real(camb, ref, ref2):
    from pycosmolike.config import Config
    from pycosmolike.likelihood import Likelihood
    from pycosmolike.model import Model
    params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
    # The second point: the same CAMB tables, nuisance parameters moved (the update path in the same process).
    params2 = {k: (v*1.02 if k.startswith(("roman_B1_", "roman_A1_"))
                   else v + 1e-3 if k.startswith(("roman_M", "roman_DZ_S")) else v) for k, v in params.items()}
    params2.update({f"roman_PM{i}": 0.1*i for i in range(1, 9)})
    cfg = Config.from_dataset(os.path.join(B, "dc1_real"), "dc1.dataset")
    model = Model.from_config(cfg)
    like = Likelihood.from_config(cfg, model.layout)
    like.apply()
    tables = dict(np.load(camb))
    model.update(params, tables)
    same(f"real space, {os.path.basename(ref)}", model.compute_data_vector(like.mask), ref, like)
    model.update(params2, tables)
    same(f"real space, second point, {os.path.basename(ref2)}", model.compute_data_vector(like.mask), ref2, like)


def fourier(camb, lgs, lgg, ref):
    from pycosmolike.config import Config
    from pycosmolike.likelihood import Likelihood
    from pycosmolike.model import Model
    params = json.load(open(os.path.join(HERE, "params", "dc1_fourier_ml.json")))
    cfg = Config.from_dataset(os.path.join(B, "fourier", "dc1_fourier"), "dc1.dataset",
                              layout={"ggl_exclude": [[7, 0], [7, 1]]},
                              twopoint={"adopt_limber_gs": lgs, "adopt_limber_gg": lgg})
    model = Model.from_config(cfg)
    like = Likelihood.from_config(cfg, model.layout)
    like.apply()
    model.update(params, dict(np.load(camb)))
    same(f"Fourier space {lgs} {lgg}, {ref}", model.compute_data_vector(like.mask), ref, like)


what = sys.argv[1] if len(sys.argv) > 1 else "vectors"
if what == "vectors":
    real(os.path.join(B, "camb_dc1_real_ml.npz"), "real_ml.npy", "real_ml_p2.npy")
    fourier(os.path.join(B, "fourier", "camb_ml_zref2.npz"), 0, 0, "fourier00.npy")
    fourier(os.path.join(B, "camb_dc1_fourier_ml.npz"), 1, 1, "fourier11.npy")
elif what == "vectors-dc1":
    from pycosmolike import settings
    assert settings.cosmolike_version == "dc1", "run with PYCOSMOLIKE_VERSION=dc1"
    real(os.path.join(B, "out", "toggle", "camb_dc1_real_ml_dc1.npz"), "dc1_real_ml.npy", "dc1_real_ml_p2.npy")
    fourier(os.path.join(B, "out", "toggle", "camb_dc1_fourier_ml_dc1.npz"), 0, 0, "dc1_fourier00.npy")
elif what == "covariance":
    import cov_run
    from pycosmolike.covariance import Covariance
    s = cov_run.settings_dc1(json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json"))))
    res = Covariance(s, B).compute()
    arrays = {k: np.ascontiguousarray(v) for k, v in res.items() if isinstance(v, np.ndarray)}
    level = "low" if os.environ.get("COV_LOW") else "full"
    hashes = {k: hashlib.sha256(v.tobytes()).hexdigest() + f" {v.dtype} {list(v.shape)}" for k, v in arrays.items()}
    if REFREEZE:
        refs = json.load(open(os.path.join(REF, "covariance.json")))
        refs[level] = hashes
        json.dump(refs, open(os.path.join(REF, "covariance.json"), "w"), indent=1, sort_keys=True)
    ref = json.load(open(os.path.join(REF, "covariance.json")))[level]
    for k in sorted(set(arrays) | set(ref)):
        ok = hashes.get(k) == ref.get(k)
        print(f"covariance ({level}), {k}: {'identical' if ok else 'DIFFERENT'}", flush=True)
        if not ok:
            bad.append(k)
else:
    sys.exit(f"unknown check: {what}")
print("PASS" if not bad else f"FAILED: {bad}", flush=True)
os._exit(1 if bad else 0)
