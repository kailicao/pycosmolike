"""The covariance under one model with the data vector, choice by choice, against the forecast's own (the C's).

Each case computes DC1's real-space covariance at a parameter point into an archive; `compare` then measures every
case against the forecast's covariance (`covariance_from_forecast`, the C's choices), part by part, and by the χ²:
for residuals drawn from the reference covariance A, the χ² under another covariance B shifts on average by
tr(B^-1 A) - n, with a spread sqrt(2 tr((B^-1 A - I)^2)), and the two Gaussians differ by the Kullback-Leibler
divergence (tr(B^-1 A) - n + ln det B - ln det A)/2; these on every row and on the rows DC1's mask keeps.

Usage, from the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA (`dc1_real/`):
    python dev/cov_model.py run <case> <out folder> [--params tests/params/dc1_real_ml.json] [--full] [--mnu 0]
    python dev/cov_model.py compare <out folder> [<md file>] [--ref forecast]
    python dev/cov_model.py --list

The cases: `forecast` (the C's: `covariance_from_forecast` with `roman_dc1_settings`), `model` (every choice of
`MODEL_CHOICES`), `model-as-forecast` (one model with every choice set as the forecast has it, and the point's
photo-z shifts and shear calibration zeroed: the check that the two ways agree where they should; the forecast's
Gaussian part is non-Limber, `gaussian_model`'s default), and one case per choice, the model with that one choice
changed (`model-ia-none`: no alignments in the Gaussian part, as the forecast; `model-limber`: Limber everywhere, as
the forecast's layer before `gaussian_model`'s default; `model-nocal`; `model-tables-forecast`; `model-nodz`), each
measured against `model` as well as against `forecast`. The model's tables are CAMB's at the point with massless
neutrinos (`--mnu`),
which the covariance's halo model requires.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

CASES = {
    "forecast": None,
    "model": {},
    "model-ia-none": {"choices": {"ia": {"ia": "none"}}},
    "model-limber": {"choices": {"nonlimber": False}},
    "model-nocal": {"choices": {"shear_calibration": False}},
    "model-tables-forecast": {"choices": {"tables": "forecast"}},
    "model-nodz": {"zero": ("DZ_S",)},
    "model-norsd": {"choices": {"rsd": False}},
    "model-as-forecast": {"choices": {"ia": {"ia": "none"}, "nonlimber": True, "rsd": False, "shear_calibration": False,
                                      "tables": "forecast"}, "zero": ("DZ_S", "M")},
}
PARTS = ("gaussian", "ssc", "cng", "total")


def run(case, out, params_file, full, mnu):
    from pycosmolike.config import Config
    from pycosmolike.forecast import (covariance_from_forecast, covariance_from_model, format_differences,
                                      roman_dc1_settings)
    from pycosmolike.model import Model
    data = os.environ["PYCOSMOLIKE_DATA"]
    params = json.load(open(params_file))
    t0 = time.time()
    meta = {"case": case, "params": params_file, "full": full, "mnu": mnu}
    if case == "forecast":
        cov = covariance_from_forecast(roman_dc1_settings(params, low=not full), data)
    else:
        spec = CASES[case]
        point = dict(params)
        for prefix in spec.get("zero", ()):
            for k in point:
                if k.startswith("roman_" + prefix) and k[len("roman_" + prefix):].isdigit():
                    point[k] = 0.0
        from pycosmolike.cosmology.camb_run import likelihood_tables
        tables = likelihood_tables(dict(point, mnu=mnu))
        cfg = Config.roman_real(os.path.join(data, "dc1_real"))
        model = Model.from_config(cfg)
        model.update(point, tables)
        cov = covariance_from_model(model, choices=spec.get("choices"), low=not full)
        meta["differences"] = cov.differences
        meta["table"] = format_differences(cov.differences)
    res = cov.compute()
    meta["seconds"] = time.time() - t0
    meta["stages_s"] = res["stages_s"]
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, f"{case}.npz"), **{k: np.asarray(res[k]) for k in PARTS + ("rows",)})
    json.dump(meta, open(os.path.join(out, f"{case}.json"), "w"), indent=1, default=str)
    print(f"{case}: {meta['seconds']:.1f} s", flush=True)


def chi2_effect(A, B):
    """For residuals d ~ N(0, A): the mean and spread of d^T B^-1 d - d^T A^-1 d, and KL(N(0, A) || N(0, B))."""
    n = len(A)
    cb = np.linalg.cholesky(B)
    M = np.linalg.solve(cb.T, np.linalg.solve(cb, A))  # B^-1 A
    tr = np.trace(M)
    E = M - np.eye(n)
    spread = np.sqrt(2*np.sum(E*E.T))
    logdet = 2*np.sum(np.log(np.diag(cb))) - 2*np.sum(np.log(np.diag(np.linalg.cholesky(A))))
    return tr - n, spread, 0.5*(tr - n + logdet)


def compare(folder, md, reference="forecast"):
    data = os.environ.get("PYCOSMOLIKE_DATA", "")
    mask_file = os.path.join(data, "dc1_real", "dc1.mask")
    mask = np.loadtxt(mask_file)[:, 1].astype(bool) if os.path.isfile(mask_file) else None
    ref = np.load(os.path.join(folder, f"{reference}.npz"))
    lines = ["| Case | Part | Largest change of a diagonal entry | Largest change, in units of sqrt(C_ii C_jj) |",
             "|---|---|---|---|"]
    chi = ["| Case | Rows | Mean Δχ² | Spread of Δχ² | KL divergence |", "|---|---|---|---|---|"]
    for case in CASES:
        f = os.path.join(folder, f"{case}.npz")
        if case == reference or not os.path.isfile(f):
            continue
        r = np.load(f)
        for part in PARTS:
            a, b = ref[part], r[part]
            d = np.sqrt(np.abs(np.outer(np.diag(ref["total"]), np.diag(ref["total"]))))
            diag = np.max(np.abs(np.diag(b) - np.diag(a))/np.abs(np.diag(a))) if np.all(np.diag(a) != 0) else np.nan
            lines.append(f"| {case} | {part} | {diag:.3g} | {np.max(np.abs(b - a)/d):.3g} |")
        for label, keep in (("all", None), ("DC1's mask", mask)):
            if label != "all" and keep is None:
                continue
            A, B = ref["total"], r["total"]
            if keep is not None:
                A, B = A[np.ix_(keep, keep)], B[np.ix_(keep, keep)]
            mean, spread, kl = chi2_effect(A, B)
            chi.append(f"| {case} | {label} ({len(A)}) | {mean:.4g} | {spread:.4g} | {kl:.4g} |")
    text = (f"Every case against `{reference}`; the second column of changes is in units of the "
            "reference total's diagonal.\n\n" + "\n".join(lines) + "\n\nThe χ² for residuals drawn from the "
            "reference covariance.\n\n" + "\n".join(chi) + "\n")
    meta = os.path.join(folder, "model.json")
    if os.path.isfile(meta):
        table = json.load(open(meta))["table"]
        text += "\nWhere the covariance follows the data vector (case `model`).\n\n" + table + "\n"
    if md:
        open(md, "w").write(text)
    print(text)


if __name__ == "__main__":
    if "--list" in sys.argv:
        print("\n".join(CASES))
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("run", "compare"))
    ap.add_argument("rest", nargs="+")
    ap.add_argument("--params", default="tests/params/dc1_real_ml.json")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--mnu", type=float, default=0.0)
    ap.add_argument("--ref", default="forecast")
    a = ap.parse_args()
    if a.mode == "run":
        run(a.rest[0], a.rest[1], a.params, a.full, a.mnu)
        os._exit(0)
    compare(a.rest[0], a.rest[1] if len(a.rest) > 1 else None, a.ref)
