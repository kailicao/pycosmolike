# Usage: python drivers/roman_covariance.py <params.json> <out.npz>   (from the repository's tests/ folder,
# with PYCOSMOLIKE_CHECKOUTS and PYCOSMOLIKE_BUILD as tests/README.md says; COV_LOW=1 for the coarse setting)
# The Roman real-space covariance with the data challenge's survey (tests/cov_run.py's settings), its Gaussian,
# super-sample, and connected parts saved apart in an .npz archive.
"""The Roman real-space 3x2pt covariance, from the new Covariance class."""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
import cov_run  # noqa: E402  (the challenge's survey over the Roman adapter's configuration)
import driver  # noqa: E402

from pycosmolike.forecast import covariance_from_forecast  # noqa: E402


def main(par_file: str, out: str) -> None:
    t0 = time.perf_counter()
    cov = covariance_from_forecast(cov_run.settings_dc1(json.load(open(par_file))), driver.BUILD)
    res = cov.compute()
    np.savez(out, **{k: np.asarray(v) for k, v in res.items() if isinstance(v, np.ndarray)})
    print(f"covariance {time.perf_counter()-t0:.1f} s -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
