"""The RSD switch of galaxy clustering (`tracers.include_RSD_GG`): DC1's real-space vector without RSD, against a C
build with CosmoLike's fixed switch turned off, and the switch flipped between two models in one process.

1. `run <out.npy> [0|1]`: the vector at the Fisher paper's maximum-likelihood point (params/dc1_real_ml.json, the
   inputs' `camb_dc1_real_ml.npz`), with the switch as given (default 0).
2. `flip`: a model without RSD, then one with it, then the first again (`activate`): each equal bit for bit to a
   fresh process's (`run`'s) vector, so that a flip recomputes the clustering tables; the two differ in w alone.
3. `compare <ours.npy> <C's.npy>`: block by block on DC1's mask, under DC1's covariance (Δχ²), with the largest
   difference in units of an error bar; PASS when γt and w, the blocks the switch reaches, agree within 1e-9 of an
   error bar (the tolerance of the frozen vectors against the translation, `tests/test_references.py`). ξ± differ
   from the C's by the Legendre derivatives' difference of every build (`docs/checks/real-space.md`, Nov 14:
   Δχ² 7e-10), which the switch does not reach.

The C build is CosmoLike's with `static int include_RSD_GG = 1;` of cosmolike/cosmo2D.c set to 0 (the branch `legacy`,
tools/c-builds/build_c.sh, on a copy of the core changed in that line); its vector comes from `legacy`'s
tests/driver.py. Usage: python rsd_switch.py run|flip|compare ...   (the inputs' folder in PYCOSMOLIKE_DATA)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("PYCOSMOLIKE_DATA", "")
BLOCKS = [("xi+", 0, 540), ("xi-", 540, 1080), ("gammat", 1080, 1995), ("w", 1995, 2115)]


def vector(rsd, models=None):
    from pycosmolike import Config, Model
    cfg = Config.roman_real(os.path.join(DATA, "dc1_real"))
    cfg.tracers.include_RSD_GG = rsd
    model = Model.from_config(cfg)
    params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
    model.update(params, dict(np.load(os.path.join(DATA, "camb_dc1_real_ml.npz"))))
    if models is not None:
        models.append(model)
    return np.array(model.compute_data_vector())


def compare(a, b):
    from pycosmolike import Config, Likelihood, Model
    cfg = Config.roman_real(os.path.join(DATA, "dc1_real"))
    like = Likelihood.from_config(cfg, Model.from_config(cfg).layout)
    keep = np.flatnonzero(like.mask)
    full = np.asarray(like.cov)  # The full covariance (the mask applied below).
    sigma = np.sqrt(np.diag(full))
    worst = 0.0  # Over γt and w.
    for name, lo, hi in BLOCKS:
        sel = keep[(keep >= lo) & (keep < hi)]
        d = a[sel] - b[sel]
        dchi2 = d @ np.linalg.solve(full[np.ix_(sel, sel)], d)
        big = np.max(np.abs(d)/sigma[sel])
        if name in ("gammat", "w"):
            worst = max(worst, big)
        print(f"{name}: Δχ² {dchi2:.3g}, largest difference {big:.3g} of an error bar", flush=True)
    return worst


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "run":
        np.save(sys.argv[2], vector(int(sys.argv[3]) if len(sys.argv) > 3 else 0))
        print("saved", flush=True)
    elif what == "flip":
        models = []
        off, on = vector(0, models), vector(1, models)
        models[0].activate()
        again = np.array(models[0].compute_data_vector())
        print(f"without RSD, again after a model with it: identical {np.array_equal(off, again)}", flush=True)
        changed = [name for name, lo, hi in BLOCKS if not np.array_equal(off[lo:hi], on[lo:hi])]
        print(f"blocks the switch changes: {changed}", flush=True)
        if len(sys.argv) > 3:
            same = [np.array_equal(off, np.load(sys.argv[2])), np.array_equal(on, np.load(sys.argv[3]))]
            print(f"each equal to a fresh process's: {same}", flush=True)
        ok = np.array_equal(off, again) and changed == ["w"] and (len(sys.argv) <= 3 or all(same))
        print("PASS" if ok else "FAIL", flush=True)
        os._exit(0 if ok else 1)
    elif what == "compare":
        worst = compare(np.load(sys.argv[2]), np.load(sys.argv[3]))
        print("PASS" if worst <= 1e-9 else "FAIL", flush=True)
        os._exit(0 if worst <= 1e-9 else 1)
    os._exit(0)
