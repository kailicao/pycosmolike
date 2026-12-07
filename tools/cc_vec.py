"""DC1's masked real-space data vector from one C build (tests/driver.py's load: "c:<variant>" for
<build folder>/c-<variant>, as tools/c-builds/build_c.sh writes it), at the Fisher paper's maximum-likelihood point,
for the C's spread across compilers and flags (tools/compiler_compare.py). Needs dc1_real/ and camb_dc1_real_ml.npz
in the build folder.
Usage: python cc_vec.py <repo> <c:variant> <out.npy>"""
import json
import os
import sys

import numpy as np

repo, iface, out = sys.argv[1:4]
sys.path.insert(0, os.path.join(repo, "tests"))
sys.path.insert(0, repo)
import driver  # noqa: E402

B = driver.BUILD
ci = driver.load(iface)
driver.initialize(ci, driver.read_dataset(os.path.join(B, "dc1_real"), "dc1.dataset"))
driver.set_params(ci, os.path.join(B, "camb_dc1_real_ml.npz"),
                  json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json"))))
dv = np.array(ci.compute_data_vector_masked())
np.save(out, dv)
print(f"{iface}: {dv.size} entries -> {out}")
