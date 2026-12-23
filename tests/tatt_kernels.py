"""The data vector's TATT kernels against the plain loops they replace.

  1. kernels/fastpt.py's steps of FAST-PT's tensor transform (J_abJ1J2Jk), each on random input: bit for bit.
  2. `_table_rows_nb`, the table's rows at the Limber wavenumbers, on random input that leaves the table's range on
     both sides: bit for bit.
  3. DC1's real-space galaxy-shear spectra with TATT (`C_gs_tomo_limber_work`), the kernels against the plain loop:
     within 1e-15 of the largest entry (the power is read by another kernel, whose sums round otherwise).

Usage: python tatt_kernels.py   (the inputs' folder in PYCOSMOLIKE_DATA; about 30 s)
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Model
from pycosmolike._translated.cosmolike import cosmo2D
from pycosmolike.kernels import fastpt

fails = []


def check(what, ok):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


# 1.
rng = np.random.default_rng(20261222)
N, SIZE = 64, 200
half = N//2


def row(n):
    return rng.normal(size=n) + 1j*rng.normal(size=n)


f, x, nu = rng.normal(size=N), np.exp(rng.normal(size=N)), -1.0
out = np.empty(N)
fastpt._biased_nb(f, x, nu, out)
check("the bias", np.array_equal(out, [f[i]/math.pow(x[i], nu) for i in range(N)]))

window, spectrum = rng.random(9), row(half + 1)
plain = spectrum.copy()
for i in range(len(window)):
    plain[half - i] *= window[i]
fastpt._taper_nb(window, spectrum)
check("the window", np.array_equal(spectrum, plain))

gamma, modes, plain = row(half + 1), np.zeros(SIZE, dtype=complex), np.zeros(SIZE, dtype=complex)
fastpt._mode_input_nb(spectrum, gamma, N, modes)
for i in range(half + 1):
    plain[i + half] = spectrum[i]*(1.0/float(N))*gamma[i]
for i in range(half):
    plain[i] = np.conj(plain[N - i])
check("the convolution's input, the padding untouched", np.array_equal(modes, plain))

a, b = row(SIZE), row(SIZE)
plain = a.copy()
for i in range(SIZE):
    plain[i] *= b[i]
fastpt._multiply_nb(a, b)
check("the product", np.array_equal(a, plain))

convolved, gamma, last, plain = row(SIZE), row(N + 1), np.empty(N + 1, dtype=complex), np.empty(N + 1, dtype=complex)
work = convolved.copy()
fastpt._mode_output_nb(convolved, gamma, N, SIZE, last)
for i in range(SIZE):
    work[i] *= 1.0/float(SIZE)
work[N] = work[N].real
for i in range(N + 1):
    plain[i] = work[i + N]*np.conj(gamma[i])
check("the convolution's output", np.array_equal(last, plain))

# 2.
table = rng.normal(size=(4, 50))
lo, hi = -3.0, 2.0
step = (hi - lo)/table.shape[1]  # As the C defines the table's step.
npts, f_K, ell = np.array([30, 25]), np.exp(rng.uniform(0.0, 6.0, size=(2, 30))), np.array([20.0, 100.0, 3000.0])
rows, plain, outside, edge = np.zeros((4, 2, 3, 30)), np.zeros((4, 2, 3, 30)), 0, 0
f_K[0, 0] = 20.5/math.exp(hi - 0.5*step)  # In the last cell.
fastpt._table_rows_nb(npts, f_K, ell, table, lo, hi, step, rows)
for zl in range(2):
    for i in range(3):
        for p in range(npts[zl]):
            lnk = math.log((ell[i] + 0.5)/f_K[zl, p])
            if not lo <= lnk <= hi:
                outside += 1
                continue
            r = (lnk - lo)/step
            cell = int(math.floor(r))
            end = cell + 1 >= table.shape[1]
            edge += end
            dr, cell = (0.0, table.shape[1] - 2) if end else (r - cell, cell)
            for m in range(4):
                plain[m, zl, i, p] = dr*(table[m, cell + 1] - table[m, cell]) + table[m, cell]
check(f"the table's rows ({outside} nodes outside, {edge} in the last cell)",
      np.array_equal(rows, plain) and outside > 0 and edge > 0)

# 3.
DATA = os.environ["PYCOSMOLIKE_DATA"]
with open(os.path.join(HERE, "params", "dc1_real_ml.json")) as file:
    params = json.load(file)
params.update(roman_A2_1=0.4, roman_A2_2=-0.8, roman_BTA_1=0.6)
config = Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset", tracers={"IA_model": 1})
model = Model.from_config(config)
model.update(params, dict(np.load(os.path.join(DATA, "camb_dc1_real_ml.npz"))))
worker, reader, seen = cosmo2D.C_gs_tomo_limber_work, cosmo2D.limber_p_nodes_numba, []


def both(cn_all, lx, ep, ep2, nell, full, linear):
    """The work with the kernels, then with the plain loop, which runs where the power's kernel declines."""
    worker(cn_all, lx, ep, ep2, nell, full, linear)
    copies = [None if t is None else np.zeros_like(np.asarray(t)) for t in (full, linear)]
    cosmo2D.limber_p_nodes_numba = lambda *args: False
    try:
        worker(cn_all, lx, ep, ep2, nell, *copies)
    finally:
        cosmo2D.limber_p_nodes_numba = reader
    for name, t, c in (("full", full, copies[0]), ("linear", linear, copies[1])):
        if t is not None:
            seen.append((name, float(np.max(np.abs(np.asarray(t) - c))/np.max(np.abs(c)))))


cosmo2D.C_gs_tomo_limber_work = both
model.compute_data_vector()
cosmo2D.C_gs_tomo_limber_work = worker
check("the galaxy-shear spectra: " + ", ".join(f"{name} {d:.1e}" for name, d in seen),
      {name for name, d in seen} >= {"full"} and all(d < 1e-15 for name, d in seen))

print("FAIL: " + str(fails) if fails else "PASS", flush=True)
sys.stdout.flush()
os._exit(1 if fails else 0)
