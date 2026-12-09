"""The real-space data vector with the HOD galaxy spectra (include_HOD_GX 1), from the C or from the translation, and
the comparison in gamma_t and w, where the HOD enters.

The setup is tests/driver.py's (DC1's real-space 3x2pt at the Fisher paper's maximum-likelihood point), with
include_HOD_GX 1 and galaxy-galaxy lensing and clustering in Limber (adopt_limber_gs 1, adopt_limber_gg 1), which the
option requires, then each lens bin's HOD through set_nuisance_hod: params/hod_gx.json, the Coupon et al. (2012)
fits that set_HOD holds for lens bins 1 to 5 (arXiv:1107.0616, Table B.1; f_c = 1 and gc = 1 as set_HOD sets them),
the fifth bin's for bins 6 to 8, which set_HOD does not cover. "tinker2008" puts the mass function of Tinker et al.
(2008) in place of the default (Tinker et al. 2010): like.halo_model[0] = HMF_TINKER_2008, which no interface call
sets, written after initial_setup (in the C through ctypes, at the offset offsetof gives on the core's structs.h).

"compare" prints, for each vector against the first, on the mask's kept entries of gamma_t and w, the largest
difference in error bars and Delta chi^2 under DC1's covariance two ways: "whole C" is d^T C^{-1} d with C the whole
covariance of the kept entries and d the difference in gamma_t and w (zero in xi+-); "sub-matrix" inverts the two
blocks' joint sub-matrix alone, as tests/chi2.py takes a block. For the whole vector and per block, use
tools/dchi2.py.

Usage: python hod_gx_vector.py <c:VARIANT|py> <out.npy> [tinker2010|tinker2008]
       python hod_gx_vector.py compare <reference.npy> <a.npy> [<b.npy> ...]
"""
import ctypes
import json
import os
import sys
import time

import numpy as np

import driver
from chi2 import load_cov
from compare import BLOCKS
from ia_luminosity_function import c_address, c_library, c_offsets, with_calls

HMF = {"tinker2010": 0, "tinker2008": 1}  # HMF_TINKER_2010, HMF_TINKER_2008 (cosmolike/halo.h)
HOD = ("LGMMIN", "SIGMA_LGM", "LGM1", "LGM0", "ALPHA", "FC")  # set_nuisance_hod's order, then HOD_GC


def set_mass_function(which, ci, hmf):
    if which.startswith("c:"):
        lib = c_library(ci)
        like = c_address(lib, "like") + c_offsets(["likepara.halo_model"])["likepara.halo_model"]
        ctypes.c_int.from_address(like).value = hmf  # like.halo_model[0]
    else:
        from pycosmolike.legacy.cosmolike import structs
        structs.like.halo_model[0] = hmf


def main(which, out, mode="tinker2010"):
    hmf = HMF[mode]
    t0 = time.time()
    ci = driver.load(which)
    ds = driver.read_dataset(os.path.join(driver.BUILD, "dc1_real"), "dc1.dataset")

    def initial_setup():
        ci.initial_setup()
        if hmf != HMF["tinker2010"]:
            set_mass_function(which, ci, hmf)
    wrapped = with_calls(ci, init_include_HOD_GX={"include_HOD_GX": 1}, init_adopt_limber_gs={"adopt_limber_gs": 1},
                         init_adopt_limber_gg={"adopt_limber_gg": 1})
    wrapped.initial_setup = initial_setup
    driver.initialize(wrapped, ds)
    t1 = time.time()
    params = json.load(open(os.path.join(driver.HERE, "params", "dc1_real_ml.json")))
    driver.set_params(ci, os.path.join(driver.BUILD, "camb_dc1_real_ml.npz"), params)
    hod = json.load(open(os.path.join(driver.HERE, "params", "hod_gx.json")))
    for i in range(int(ds["lens_ntomo"])):
        ci.set_nuisance_hod(ni=i, hod=np.array([hod[f"roman_HOD_{k}_{i+1}"] for k in HOD]),
                            gc=float(hod[f"roman_HOD_GC_{i+1}"]))
    dv = np.array(ci.compute_data_vector_masked())
    t2 = time.time()
    np.save(out, dv)
    print(f"{which} {mode}: init {t1-t0:.1f} s, data vector {t2-t1:.1f} s, {dv.size} entries -> {out}")


def compare(ref, others):
    b = np.load(ref)
    mask = np.loadtxt(os.path.join(driver.BUILD, "dc1_real", "dc1.mask"))[:, 1] > 0
    C = load_cov(os.path.join(driver.BUILD, "dc1_real", "cov_dc1"), b.size)
    sig = np.sqrt(np.diag(C))
    blocks = {name: (s, e) for name, s, e in BLOCKS}
    i0, i1 = blocks["gammat"][0], blocks["w"][1]
    k = np.zeros(b.size, bool)
    k[i0:i1] = mask[i0:i1]
    Ck = C[np.ix_(k, k)]
    Cm = C[np.ix_(mask, mask)]
    for f in others:
        d = np.load(f) - b
        dm = np.where(k, d, 0.0)[mask]
        print(f"{os.path.basename(f)} vs {os.path.basename(ref)}\tgammat and w, kept {k.sum()}\t"
              f"Delta chi2 = {dm @ np.linalg.solve(Cm, dm):.2e} (whole C), {d[k] @ np.linalg.solve(Ck, d[k]):.2e} "
              f"(sub-matrix)\tmax |d|/sigma = {np.max(np.abs(d[k])/sig[k]):.2e}")


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3:])
    else:
        main(*sys.argv[1:4])
