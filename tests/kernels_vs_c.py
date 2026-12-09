"""Three translated functions against the C, called through ctypes.

`csin_sincos` (`legacy/cosmolike/basics.py`) against glibc's `csin`, bit for bit with the signs of zero and of
infinity, at 4,004 arguments, about half of them past the overflow of sinh; then `gaussian_wick_cov` in 200 random
cases and `gaussian_noise_pair_cov` in 2,000 (`legacy/cosmolike/covariances/gaussian_cov.py`) against the functions
that a C build's library exports, bit for bit. The results are in `results.md` (Dec 8, 2026).

Usage: python kernels_vs_c.py <VARIANT>   (a C build, as in `driver.py`: default, nofma, O0)
"""
import ctypes
import glob
import math
import os
import sys

import numpy as np

import driver

sys.path.insert(0, driver.REPO)
from pycosmolike.legacy.cosmolike import basics  # noqa: E402
from pycosmolike.legacy.cosmolike.covariances import gaussian_cov as g  # noqa: E402


class C(ctypes.Structure):
    _fields_ = [("re", ctypes.c_double), ("im", ctypes.c_double)]


libm = ctypes.CDLL("libm.so.6")
libm.csin.argtypes = [C]
libm.csin.restype = C
rng = np.random.default_rng(3)
zs = [complex(x, y) for x, y in zip(rng.uniform(-50, 50, 4000), np.concatenate([rng.uniform(-30, 30, 1000),
      rng.uniform(700, 800, 1000), -rng.uniform(700, 800, 1000), rng.uniform(-1e3, 1e3, 1000)]))]
zs += [complex(0.0, 720.0), complex(math.pi, 750.0), complex(-0.0, -760.0), complex(1e300, 1.0)]
bad = 0
for z in zs:
    a = basics.csin_sincos(z)
    r = libm.csin(C(z.real, z.imag))
    b = complex(r.re, r.im)
    same = all((x == y and math.copysign(1, x) == math.copysign(1, y)) or (math.isnan(x) and math.isnan(y))
               for x, y in ((a.real, b.real), (a.imag, b.imag)))
    bad += not same
    if not same and bad <= 5:
        print("differs", z, a, b)
over = sum(abs(z.imag) > 711.5 for z in zs)
print(f"csin_sincos vs glibc csin: {len(zs)} arguments ({over} with an overflowing sinh), {bad} differ "
      "(bit for bit, signs of zero and infinity included)")

so = ctypes.CDLL(glob.glob(os.path.join(driver.BUILD, "c-" + sys.argv[1], "cosmolike_roman_real_interface*.so"))[0])
D = ctypes.POINTER(ctypes.c_double)
so.gaussian_wick_cov.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(D), D, ctypes.c_int, D]
so.gaussian_noise_pair_cov.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), D, ctypes.c_double]
so.gaussian_noise_pair_cov.restype = ctypes.c_double
bad = n = 0
for t in range(200):
    nell = int(rng.integers(1, 300))
    ell_min = int(rng.integers(0, 50))
    fsky = float(rng.uniform(0.01, 1.0))
    spec = np.ascontiguousarray(rng.uniform(-1, 1, (4, nell))*1e-9)
    noise = rng.uniform(0, 1e-8, 4)
    nn = t % 2
    py = np.empty(nell)
    g.gaussian_wick_cov(ell_min, nell, fsky, spec, noise, nn, py)
    c = np.empty(nell)
    rows = (D*4)(*[spec[i].ctypes.data_as(D) for i in range(4)])
    so.gaussian_wick_cov(ell_min, nell, fsky, rows, noise.ctypes.data_as(D), nn, c.ctypes.data_as(D))
    bad += py.tobytes() != c.tobytes()
    n += 1
print(f"gaussian_wick_cov vs the C: {n} cases, {bad} differ bit for bit")
bad = n = 0
for t in range(2000):
    pl, pr = int(rng.integers(0, 4)), int(rng.integers(0, 4)) if t % 3 else None
    pr = pl if pr is None else pr
    f = rng.integers(0, 3, 4).astype(np.int32)
    nab = rng.uniform(0, 1e-8, 2)
    area = float(rng.uniform(1e-9, 1e-5))
    py = g.gaussian_noise_pair_cov(pl, pr, f, nab, area)
    c = so.gaussian_noise_pair_cov(pl, pr, f.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nab.ctypes.data_as(D), area)
    bad += np.float64(py).tobytes() != np.float64(c).tobytes()
    n += 1
print(f"gaussian_noise_pair_cov vs the C: {n} cases, {bad} differ bit for bit")
