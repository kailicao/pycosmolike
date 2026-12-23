"""The README's Python examples, run in order in one process as a reader would run them, from the README's own text.

Checked beside their running at all: the chi^2 that the first one states, a second point's covariance that leaves the
first's arrays as they were, the errors and the second-order chi^2 that the third states, and the fit's convergence.

Usage, from this folder: python readme_examples.py   (the inputs' folder in PYCOSMOLIKE_DATA; about 4 minutes)
"""
import os
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)  # The README's paths are from a clone's folder.
with open("README.md") as f:
    text = f.read()
blocks = re.findall(r"```python\n(.*?)```", text, re.S)
if len(blocks) != 4:
    sys.exit(f"FAIL: {len(blocks)} examples found, not 4")
names = {}
for i, block in enumerate(blocks):
    print(f"--- example {i + 1}", flush=True)
    if "parts2 =" in block:  # The first covariance, copied before the second one is made.
        before, after = block.split("parts2 =")
        exec(compile(before, f"README example {i + 1}", "exec"), names)
        kept = names["parts"]["total"].copy()
        block = "parts2 =" + after
    exec(compile(block, f"README example {i + 1}", "exec"), names)
stated = float(re.search(r"# (\d\.\d{4});", blocks[0]).group(1))
offset = [0.01, 0.0, 0.0]
second_order = names["fisher"].dali_chi2(offset, names["derivatives"], names["second"], names["parts"]["total"],
                                         keep=names["keep"])
checks = {
    f"the chi^2 {names['chi2']:.4f} as stated": abs(names["chi2"] - stated) < 1e-4,
    "the first covariance left as it was": (
        np.array_equal(names["parts"]["total"], kept) and not np.array_equal(kept, names["parts2"]["total"])),
    f"a second-order chi^2, {second_order:.0f} as stated": (
        round(float(second_order)) == int(re.search(r"keep=keep\)\)  # (\d+)", blocks[2]).group(1))),
    "the errors as stated": np.allclose(list(names["fisher"].figures_of_merit(
        names["F"], names["names"], first="As_1e9")["errors"].values()), [0.00095, 0.0212, 0.0070], rtol=0.01),
    "the fit converged, within 4 errors of the truth": names["fit"]["converged"] and all(
        abs(names["fit"]["params"][n] - names["params"][n]) < 4*e for n, e in names["fit"]["error"].items()),
    "finite Fisher matrices": np.all(np.isfinite(names["F"])) and np.all(np.isfinite(names["F8"])),
}
for what, ok in checks.items():
    print(f"{what}: {'ok' if ok else 'FAIL'}")
print("PASS" if all(checks.values()) else "FAIL")
sys.stdout.flush()
os._exit(0 if all(checks.values()) else 1)
