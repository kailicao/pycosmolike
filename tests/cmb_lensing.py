"""The CMB lensing prototype (`pycosmolike/cmb_lensing.py`) at DC1's maximum-likelihood point (about 2 minutes; the
inputs' folder in PYCOSMOLIKE_DATA).

1. C_kk against CAMB's own lensing spectrum at the same cosmology (C_kk = [L(L+1)]^2 C_phiphi/4, CAMB's nonlinear
   lensing with the same halofit), an independent code: within 2% at L = 30 to 1000 (Dec 16, 2026: 0.9%).
2. C_gk and C_sk positive in every bin, and C_sk rising with the source bin's redshift at L = 100.

Usage: python cmb_lensing.py
"""
import json
import os

import numpy as np

from pycosmolike import Config, Model
from pycosmolike.cmb_lensing import cmb_lensing_spectra
from pycosmolike.cosmology.camb_run import likelihood_tables

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


cfg = Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset")
model = Model.from_config(cfg)
p = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
model.update(p, likelihood_tables(p))
ell = np.array([30.0, 100.0, 300.0, 1000.0])
cl = cmb_lensing_spectra(model, ell)

# 1.
import camb  # noqa: E402
h = p["H0"]/100.0
mnu = p.get("mnu", 0.06)
omch2 = (p["omegam"] - p["omegab"])*h**2 - (mnu*(3.046/3)**0.75)/94.0708
pars = camb.set_params(H0=p["H0"], ombh2=p["omegab"]*h**2, omch2=omch2, mnu=mnu, omk=0, As=1e-9*p["As_1e9"],
                       ns=p["ns"], halofit_version="takahashi", lmax=2000, lens_potential_accuracy=1,
                       num_massive_neutrinos=1, nnu=3.046)
pars.NonLinear = camb.model.NonLinear_both
phi = camb.get_results(pars).get_lens_potential_cls(lmax=2000, raw_cl=True)[:, 0]
L = ell.astype(int)
camb_kk = (L*(L + 1.0))**2*phi[L]/4.0
ratio = cl["kk"]/camb_kk
print("C_kk against CAMB at L = " + ", ".join(f"{int(x)}: {r:.4f}" for x, r in zip(ell, ratio)), flush=True)
check("C_kk within 2% of CAMB's", np.all(np.abs(ratio - 1) < 0.02))

# 2.
check("C_gk and C_sk positive", np.all(cl["gk"] > 0) and np.all(cl["sk"] > 0))
print("C_sk at L = 100 by source bin: " + ", ".join(f"{v:.3g}" for v in cl["sk"][:, 1]), flush=True)
check("C_sk rising with the source bin's redshift", np.all(np.diff(cl["sk"][:, 1]) > 0))
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
