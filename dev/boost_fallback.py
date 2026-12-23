"""DC1's real-space (or Fourier) vector from the classes at a given accuracy boost: whether it finishes, whether its
entries are finite, and how many of the FFTLog's phase-2 calls (`kernels.fftlog.inverse`) fell back to the plain loop
(docs/checks/real-space.md, Dec 8, 2026: the plain loops behind two kernels).

Usage: python dev/boost_fallback.py <repo> <boost> [fourier]

From the repository's top folder, on one thread, with DC1's inputs in PYCOSMOLIKE_DATA (tests/README.md: dc1_real/
and camb_dc1_real_ml.npz, or fourier/dc1_fourier/ and fourier/camb_ml_zref2.npz).
"""
import json
import os
import sys
import time
import traceback

import numpy as np


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    repo, boost, fourier = argv[0], float(argv[1]), len(argv) > 2
    sys.path.insert(0, repo)
    from pycosmolike import Config, Model
    from pycosmolike.twopoint import two_point
    calls = {"inverse": 0, "fallback": 0}
    inverse = two_point.kernels.fftlog.inverse

    def counted(*a):
        calls["inverse"] += 1
        ok = inverse(*a)
        calls["fallback"] += (not ok)
        return ok
    two_point.kernels.fftlog.inverse = counted
    data = os.environ["PYCOSMOLIKE_DATA"]
    if fourier:
        cfg = Config.from_dataset(os.path.join(data, "fourier", "dc1_fourier"), "dc1.dataset",
                                  accuracy={"accuracy_boost": boost}, layout={"ggl_exclude": [[7, 0], [7, 1]],
                                                                                    "fourier_bands": "centers"})
        p = json.load(open(os.path.join(repo, "tests", "params", "dc1_fourier_ml.json")))
        camb = os.path.join(data, "fourier", "camb_ml_zref2.npz")
    else:
        cfg = Config.from_dataset(os.path.join(data, "dc1_real"), "dc1.dataset", accuracy={"accuracy_boost": boost})
        p = json.load(open(os.path.join(repo, "tests", "params", "dc1_real_ml.json")))
        camb = os.path.join(data, "camb_dc1_real_ml.npz")
    t = time.time()
    try:
        m = Model.from_config(cfg)
        m.update(p, dict(np.load(camb)))
        v = m.compute_data_vector()
        print(f"boost {boost} {'fourier' if fourier else 'real'}: vector of {v.size}, finite "
              f"{bool(np.all(np.isfinite(v)))}, {time.time() - t:.1f} s; FFTLog phase 2 calls {calls}")
    except NotImplementedError as e:
        print(f"boost {boost}: stopped on a stub: {str(e)[:120]}")
        traceback.print_exc(limit=-4)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
