"""List every pycosmolike function the legacy DC1 real-space data vector calls, per phase (the setup, the
parameters, the vector), with call counts. Needs dc1_real/ and camb_dc1_real_ml.npz in the build folder.

Usage: python trace_calls.py <repo> <out.txt>
"""
import collections
import json
import os
import sys

repo, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(repo, "tests"))
import driver  # noqa: E402

B = driver.BUILD
PKG = os.path.join(os.path.realpath(repo), "pycosmolike") + os.sep
counts = {"init": collections.Counter(), "set": collections.Counter(), "dv": collections.Counter()}
phase = ["init"]


def prof(frame, event, arg):
    if event == "call":
        fn = frame.f_code.co_filename
        if fn.startswith(PKG):
            rel = fn[len(PKG):]
            counts[phase[0]][f"{rel}:{frame.f_code.co_name}"] += 1


ci = driver.load("py")
ds = driver.read_dataset(os.path.join(B, "dc1_real"), "dc1.dataset")
sys.setprofile(prof)
driver.initialize(ci, ds)
phase[0] = "set"
driver.set_params(ci, os.path.join(B, "camb_dc1_real_ml.npz"),
                  json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json"))))
phase[0] = "dv"
ci.compute_data_vector_masked()
sys.setprofile(None)
with open(out, "w") as f:
    for p, c in counts.items():
        f.write(f"== {p}: {len(c)} functions\n")
        for k, v in sorted(c.items()):
            f.write(f"{v:9d} {k}\n")
