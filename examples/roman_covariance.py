# Usage: python examples/roman_covariance.py <params.json> <folder> <out.npz> [low]
# <folder> holds the challenge's n(z) as dc1_real/challenge1.nz; "low" for the coarse accuracy. It needs CAMB, and no
# checkout of cocoa-cosmolike-core or cocoa_roman_real.
# The Roman real-space covariance with the data challenge's survey (pycosmolike.forecast.roman_dc1_settings), its
# Gaussian, super-sample, and connected parts saved apart in an .npz archive.
"""The Roman real-space 3x2pt covariance, from the Covariance class."""

import json
import sys
import time

import numpy as np

from pycosmolike import covariance_from_forecast, roman_dc1_settings


def main(par_file: str, folder: str, out: str, low: str = "") -> None:
    t0 = time.perf_counter()
    cov = covariance_from_forecast(roman_dc1_settings(json.load(open(par_file)), low=low == "low"), folder)
    res = cov.compute()
    np.savez(out, **{k: np.asarray(v) for k, v in res.items() if isinstance(v, np.ndarray)})
    print(f"covariance {time.perf_counter()-t0:.1f} s -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
