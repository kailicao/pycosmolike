"""Exact derivatives by dual numbers (`pycosmolike/autodiff.py`, a prototype) on DC1's sources at the
maximum-likelihood point with the alignments at zero (about 3 minutes; the inputs' folder in PYCOSMOLIKE_DATA; CAMB).

1. `Dual`: the derivative of (x^2 + 3)/(1 + x) - 2/x and of a matrix product, against their closed forms, within
   1e-14.
2. `shear_limber`'s spectra against the package's (`C_ss_tomo_limber`) at l = 100, 300, 1000, 3000 for seven bin pairs:
   within 0.2% (the restatement's own n(z) spline and integration rule; measured 7e-4).
3. Its derivatives in the eight photo-z shifts against its own central differences (step 1e-4): within 1e-5 of the
   largest derivative of each pair.
4. Against the package's five-point derivatives in dz_2 and dz_7 (step 0.002), on the pairs of `PAIRS` that hold the
   shifted bin, at the same multipoles: within 0.1% of the largest of each pair (measured 2.4e-4); the times printed.
5. `limber_3x2pt` with the lenses (a model with RSD off, the alignments at zero): its shear spectra those of
   `shear_limber`, value and tangents, within 1e-12, with no tangent in the lens parameters; its clustering and
   galaxy-galaxy lensing spectra against the package's (`C_gg_tomo_limber`, `C_gs_tomo_limber`, the pairs the model
   includes) within 0.5% (measured 1.5e-3 and 6.2e-4); the derivatives in
   the biases against their closed form (C_gg^ii twice over b_i, C_gs^ij once) within 1e-12; and in the shift of bin
   3 (the lens shift equals the source shift, as in the challenge: the sum of the two tangents) against the package's
   five-point derivatives within 0.5% of the largest of each spectrum (measured 1.8e-3).

Usage: python autodiff.py
"""
import json
import os
import time

import numpy as np

from pycosmolike.autodiff import Dual, limber_3x2pt, matmul, nz_spline, shear_limber
from pycosmolike.config import Config
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.model import Model

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
ELL = np.array([100.0, 300.0, 1000.0, 3000.0])
PAIRS = [(0, 0), (3, 3), (7, 7), (2, 6), (1, 1), (1, 5), (6, 6)]
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


# 1.
x = Dual(np.array([0.7, 2.0]), np.eye(2))
f = (x*x + 3.0)/(1.0 + x) - 2.0/x
exact = (2*x.value*(1 + x.value) - (x.value**2 + 3))/(1 + x.value)**2 + 2/x.value**2
A = np.array([[1.0, 2.0], [3.0, -1.0]])
g = matmul(A, x)
err = max(np.abs(np.diag(f.tangent) - exact).max(), np.abs(g.tangent - A.T[:, :]).max())
check("Dual: the derivatives of the closed forms", err < 1e-14)

params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
params.update(roman_A1_1=0.0, roman_A1_2=0.0)
tables = likelihood_tables(params, kmax=5.0)
model = Model.from_config(Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset"))
from pycosmolike._translated.cosmolike import cosmo2D  # noqa: E402


def package(point):
    model.update(point, tables)
    return np.array([[cosmo2D.C_ss_tomo_limber(float(ell), i, j, 1) for ell in ELL] for i, j in PAIRS])


# 2.
nz = nz_spline(os.path.join(DATA, "dc1_real", "challenge1.nz"))
dz = np.array([params[f"roman_DZ_S{i + 1}"] for i in range(8)])
tick = time.perf_counter()
out = shear_limber(ELL, tables, nz, dz)
t_dual = time.perf_counter() - tick
mine = np.array([out.value[i, j] for i, j in PAIRS])
tick = time.perf_counter()
ref = package(params)
t_one = time.perf_counter() - tick
ratio = mine/ref
print("the restatement over the package: "
      + "; ".join(f"{p}: " + ", ".join(f"{r:.4f}" for r in row) for p, row in zip(PAIRS, ratio)), flush=True)
check("the restatement's spectra within 0.2% of the package's", np.all(np.abs(ratio - 1) < 2e-3))

# 3.
h = 1e-4
worst = 0.0
for q in range(8):
    up, down = dz.copy(), dz.copy()
    up[q] += h
    down[q] -= h
    fd = (shear_limber(ELL, tables, nz, up).value - shear_limber(ELL, tables, nz, down).value)/(2*h)
    for i, j in PAIRS:
        scale = np.abs(out.tangent[:, i, j]).max()  # The pair's largest derivative, in any shift.
        worst = max(worst, np.abs(out.tangent[q, i, j] - fd[i, j]).max()/scale)
print(f"the tangents against the restatement's central differences: {worst:.2e} of the largest", flush=True)
check("the tangents are the restatement's derivatives", worst < 1e-5)

# 4.
h = 0.002
for q in (1, 6):
    name = f"roman_DZ_S{q + 1}"
    stencil = []
    for s in (-2, -1, 1, 2):
        stencil.append(package(dict(params, **{name: params[name] + s*h})))
    five = (stencil[0] - 8*stencil[1] + 8*stencil[2] - stencil[3])/(12*h)
    dual = np.array([out.tangent[q, i, j] for i, j in PAIRS])
    held = [r for r, pair in enumerate(PAIRS) if q in pair]
    rel = [np.abs(dual[r] - five[r]).max()/np.abs(five[r]).max() for r in held]
    print(f"d/d{name}: the dual derivative against the package's five-point one, by pair: "
          + ", ".join(f"{PAIRS[r]} {e:.2e}" for r, e in zip(held, rel)), flush=True)
    check(f"d/d{name} within 0.1% of the package's", max(rel) < 1e-3)
print(f"times: the spectra with eight derivatives {t_dual:.2f} s; one point of the package's spectra {t_one:.2f} s "
      f"(the stencils take four per shift)", flush=True)


# 5.
bias = np.array([params[f"roman_B1_{i + 1}"] for i in range(8)])
full = limber_3x2pt(ELL, tables, nz, dz, nz, dz, bias)
same = max(np.abs(full["ss"].value - out.value).max()/np.abs(out.value).max(),
           np.abs(full["ss"].tangent[:8] - out.tangent).max()/np.abs(out.tangent).max(),
           np.abs(full["ss"].tangent[8:]).max())  # The shear spectra depend on no lens parameter.
check("limber_3x2pt's shear spectra are shear_limber's", same < 1e-12)
lens_model = Model.from_config(Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset",
                                                   tracers={"include_RSD_GG": 0}))
GS = [(0, 3), (1, 5), (2, 7), (4, 6), (6, 7), (3, 3)]


def lens_package(point):
    lens_model.update(point, tables)
    gg = np.array([[cosmo2D.C_gg_tomo_limber(float(ell), i, i) for ell in ELL] for i in range(8)])
    gs = np.array([[cosmo2D.C_gs_tomo_limber(float(ell), i, j) for ell in ELL] for i, j in GS])
    return gg, gs


gg_ref, gs_ref = lens_package(params)
included = [r for r in range(len(GS)) if np.all(gs_ref[r] != 0)]
gg_mine = np.array([full["gg"].value[i, i] for i in range(8)])
gs_mine = np.array([full["gs"].value[i, j] for i, j in GS])
rel_gg = np.abs(gg_mine/gg_ref - 1).max()
rel_gs = max(np.abs(gs_mine[r]/gs_ref[r] - 1).max() for r in included)
print(f"the restatement over the package: clustering within {rel_gg:.1e}, galaxy-galaxy lensing within {rel_gs:.1e} "
      f"({len(included)} included pairs)", flush=True)
check("the lens spectra within 0.5% of the package's", rel_gg < 5e-3 and rel_gs < 5e-3)
nb = 16  # The biases' tangents follow the eight source and the eight lens shifts.
closed = max(max(np.abs(full["gg"].tangent[nb + i, i, i] - 2*full["gg"].value[i, i]/bias[i]).max()
                 / np.abs(full["gg"].value[i, i]).max() for i in range(8)),
             max(np.abs(full["gs"].tangent[nb + i, i, j] - full["gs"].value[i, j]/bias[i]).max()
                 / np.abs(full["gs"].value[i, j]).max() for i, j in GS))
check("the derivatives in the biases are the closed form's", closed < 1e-12)
q, h = 2, 0.002
name = f"roman_DZ_S{q + 1}"
stencil = [lens_package(dict(params, **{name: params[name] + s_*h})) for s_ in (-2, -1, 1, 2)]
five_gg = (stencil[0][0] - 8*stencil[1][0] + 8*stencil[2][0] - stencil[3][0])/(12*h)
five_gs = (stencil[0][1] - 8*stencil[1][1] + 8*stencil[2][1] - stencil[3][1])/(12*h)
dual_gg = full["gg"].tangent[8 + q, q, q]
rel = [np.abs(dual_gg - five_gg[q]).max()/np.abs(five_gg[q]).max()]
for r in included:
    i, j = GS[r]
    if q not in (i, j):
        continue
    dual = full["gs"].tangent[q, i, j] + full["gs"].tangent[8 + q, i, j]
    rel.append(np.abs(dual - five_gs[r]).max()/np.abs(five_gs[r]).max())
print(f"d/d{name} (lens and source bin 3 together): the dual derivatives against the package's five-point ones: "
      + ", ".join(f"{e:.2e}" for e in rel), flush=True)
check(f"d/d{name} of the lens spectra within 0.5% of the package's", max(rel) < 5e-3)
print("PASS" if not fails else f"FAIL: {fails}")
