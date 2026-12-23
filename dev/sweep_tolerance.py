"""Case by case, the option sweep's outputs from the classes (dev/sweep.py) against the translation's (the branch
`legacy`), in classes.

Usage: python dev/sweep_tolerance.py <out classes> <out translation> <md> <tsv> [--group GROUP ...] [--only NAME ...]

From the repository's top folder, with DC1's inputs in PYCOSMOLIKE_DATA (tests/README.md): DC1's likelihoods are
built as tests/test_references.py builds them (Config.from_dataset, Model.from_config, Likelihood.from_config, apply)
for the mask and the covariance, in real and in Fourier space. The cases are dev/sweep.py's (by default every case;
--group and --only as there); a case neither run wrote is "missing". It writes the table as Markdown and as TSV, and
prints the counts and the cases of classes (iii), (vi), and (?).

The classes:
  (i)    identical bit for bit (the same arrays on both sides, each identical);
  (ii)   within the tolerance: each vector of DC1's layout (2115 real entries, or 1590 Fourier entries in a Fourier
         case) within Delta chi^2 <= 1e-18 under DC1's covariance on the mask's kept entries and largest difference
         <= 1e-9 of an error bar (tests/test_references.py's DCHI2_MAX and SIGMA_MAX); every other array (other
         layouts, chi2, the readers, the halo functions, the covariance) within 1e-12 of its largest |entry| (a
         threshold of this script's);
  (iii)  beyond that, with its size, or an array on one side only;
  (iv)   the classes stop at a stub (NotImplementedError) where the translation gives a vector;
  (v)    both stop (same exception type or not);
  (vi)   the translation stops where the classes give a vector;
  (vii)  skipped (no counterpart in the translation's interface);
  (viii) the classes refuse the input (an error other than a stub) where the translation gives a vector.
"""
import csv
import importlib.util
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DCHI2_MAX, SIGMA_MAX, REL_MAX = 1e-18, 1e-9, 1e-12
CLASS_ORDER = ["(iii)", "(vi)", "(iv)", "(viii)", "(v)", "(ii)", "(i)", "(vii)"]
CLASS_NAME = {"(i)": "identical", "(ii)": "within the tolerance", "(iii)": "beyond the tolerance",
              "(iv)": "the classes stop at a stub, the translation gives a vector", "(v)": "both stop",
              "(vi)": "the translation stops where the classes give a vector", "(vii)": "skipped",
              "(viii)": "the classes refuse, the translation gives a vector"}


def likelihoods():
    sys.path.insert(0, REPO)
    from pycosmolike.config import Config
    from pycosmolike.likelihood import Likelihood
    from pycosmolike.model import Model
    data = os.environ["PYCOSMOLIKE_DATA"]
    out = {}
    for space, folder, sections in (("real", os.path.join(data, "dc1_real"), {}),
                                    ("fourier", os.path.join(data, "fourier", "dc1_fourier"),
                                     {"layout": {"ggl_exclude": [[7, 0], [7, 1]], "fourier_bands": "centers"}})):
        cfg = Config.from_dataset(folder, "dc1.dataset", **sections)
        model = Model.from_config(cfg)
        like = Likelihood.from_config(cfg, model.layout)
        like.apply()
        out[space] = (like.mask.copy(), like.inv_cov_sqzd.copy(), np.sqrt(np.diag(like.cov_sqzd)).copy())
    return out


def load(folder, name):
    f = os.path.join(folder, name)
    if os.path.exists(f + ".npz"):
        return "vector", dict(np.load(f + ".npz"))
    if os.path.exists(f + ".json"):
        d = json.load(open(f + ".json"))
        if "skipped" in d:
            return "skipped", d
        return d.get("outcome", "error"), d
    return "missing", {}


def compare_array(key, a, b, space, likes):
    """(within, summary dict) for one array present on both sides."""
    if a.shape != b.shape:
        return False, {"key": key, "note": f"shapes {a.shape} vs {b.shape}"}
    a = a.astype(float)
    b = b.astype(float)
    d = a - b
    scale = float(np.max(np.abs(b))) if b.size else 0.0
    nz = np.abs(b) > 0
    rel = float(np.max(np.abs(d[nz]/b[nz]))) if nz.any() else 0.0
    of_max = float(np.max(np.abs(d)))/scale if scale > 0 else float(np.max(np.abs(d)) if d.size else 0.0)
    s = {"key": key, "max_rel": rel, "max_of_largest": of_max, "max_abs": float(np.max(np.abs(d))) if d.size else 0.0}
    n_dc1 = {"real": 2115, "fourier": 1590}[space]
    if a.ndim == 1 and a.size == n_dc1 and key not in ("signal", "ssc_normalization_signal"):
        mask, inv, sig = likes[space]
        dk = d[mask > 0]
        s["dchi2"] = float(dk @ inv @ dk)
        s["sigma"] = float(np.max(np.abs(dk)/sig)) if dk.size else 0.0
        return s["dchi2"] <= DCHI2_MAX and s["sigma"] <= SIGMA_MAX, s
    return of_max <= REL_MAX, s


def classify(name, cls_dir, tr_dir, likes, cases):
    oc, dc = load(cls_dir, name)
    ot, dt = load(tr_dir, name)
    space = cases[name]["space"]
    row = {"case": name, "desc": cases[name]["desc"], "classes": oc, "translation": ot, "detail": ""}
    if ot == "skipped":
        row["cls"], row["detail"] = "(vii)", dt["skipped"]
    elif oc == "vector" and ot == "vector":
        keys = sorted(set(dc) & set(dt))
        only = sorted(set(dc) ^ set(dt))
        ident = all(dc[k].dtype == dt[k].dtype and dc[k].shape == dt[k].shape
                    and dc[k].tobytes() == dt[k].tobytes() for k in keys)
        if ident and not only:
            row["cls"] = "(i)"
        else:
            parts, within = [], not only
            for k in keys:
                if dc[k].tobytes() == dt[k].tobytes() and dc[k].shape == dt[k].shape:
                    continue
                ok, s = compare_array(k, dc[k], dt[k], space, likes)
                within &= ok
                if "note" in s:
                    parts.append(f"{k}: {s['note']}")
                elif "dchi2" in s:
                    parts.append(f"{k}: Delta chi2 {s['dchi2']:.2e}, {s['sigma']:.2e} of an error bar, "
                                 f"{s['max_of_largest']:.2e} of its largest entry")
                else:
                    parts.append(f"{k}: max rel {s['max_rel']:.2e}, {s['max_of_largest']:.2e} of its largest entry")
            if only:
                parts.append(f"arrays on one side only: {only}")
            row["cls"] = "(ii)" if within else "(iii)"
            row["detail"] = "; ".join(parts)
    elif oc == "stub" and ot == "vector":
        row["cls"], row["detail"] = "(iv)", f"stub {dc.get('function')} ({dc.get('message', '')[:120]})"
    elif oc == "vector" and ot in ("error", "stub", "timeout"):
        row["cls"] = "(vi)"
        row["detail"] = (f"translation: {dt.get('type', ot)} {dt.get('message', '')[:100]} in {dt.get('function', '')}"
                         f" (stage {dt.get('stage', '')}); critical: {dt.get('critical', [])[-1:]}")
    elif oc in ("error", "stub") and ot == "vector":
        row["cls"] = "(viii)"
        row["detail"] = f"classes: {dc.get('type')} {dc.get('message', '')[:140]} (in {dc.get('function')})"
    elif oc in ("error", "stub") and ot in ("error", "stub", "timeout"):
        row["cls"] = "(v)"
        same = dc.get("type") == dt.get("type")
        row["detail"] = (f"{'same' if same else 'different'} type; classes: {dc.get('type')} "
                         f"{dc.get('message', '')[:100]} (in {dc.get('function')}); translation: "
                         f"{dt.get('type', ot)} {dt.get('message', '')[:60]} (in {dt.get('function', '')}); "
                         f"critical: {dt.get('critical', [])[-1:]}")
    else:
        row["cls"], row["detail"] = "(?)", f"classes {oc}, translation {ot}"
    return row


def main(argv):
    if len(argv) < 4:
        raise SystemExit(__doc__)
    cls_dir, tr_dir, md, tsv = argv[:4]
    spec = importlib.util.spec_from_file_location("sweep", os.path.join(REPO, "dev", "sweep.py"))
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    _, names, _, _ = sweep.parse(argv[4:])
    likes = likelihoods()
    rows = [classify(n, cls_dir, tr_dir, likes, sweep.CASES) for n in names]
    order = {c: i for i, c in enumerate(CLASS_ORDER)}
    rows.sort(key=lambda r: (order.get(r["cls"], 99), names.index(r["case"])))
    counts = {c: sum(r["cls"] == c for r in rows) for c in CLASS_ORDER + ["(?)"]}
    with open(tsv, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["class", "case", "classes", "translation", "detail", "what it changes"])
        for r in rows:
            w.writerow([r["cls"], r["case"], r["classes"], r["translation"], r["detail"], r["desc"]])
    with open(md, "w") as f:
        f.write(f"# The option sweep: the classes against the translation\n\n`{os.path.abspath(cls_dir)}` against "
                f"`{os.path.abspath(tr_dir)}`, by `dev/sweep_tolerance.py`. {len(rows)} cases.\n\n")
        for c in CLASS_ORDER + ["(?)"]:
            if counts[c]:
                f.write(f"- {c} {CLASS_NAME.get(c, 'unclassified')}: {counts[c]}\n")
        f.write("\n| class | case | what it changes | classes | translation | detail |\n|---|---|---|---|---|---|\n")
        for r in rows:
            det = r["detail"].replace("|", "\\|").replace("\n", " ")
            f.write(f"| {r['cls']} | `{r['case']}` | {r['desc']} | {r['classes']} | {r['translation']} | {det} |\n")
    for c in CLASS_ORDER + ["(?)"]:
        print(f"{c}\t{counts[c]}")
    for r in rows:
        if r["cls"] in ("(iii)", "(vi)", "(?)"):
            print(r["cls"], r["case"], r["detail"][:300])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
