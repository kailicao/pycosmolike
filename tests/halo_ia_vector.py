"""The real-space data vector with the halo model's intrinsic alignments (include_halo_IA 1), from the C or from the
translation.

The setup is tests/driver.py's (DC1's real-space 3x2pt at the Fisher paper's maximum-likelihood point), with
include_halo_IA 1 and galaxy-galaxy lensing in Limber (adopt_limber_gs 1), which the option requires, then the
option's parameters through set_nuisance_ia_halo: the Roman project's test values (cocoa_roman_real's
tests/data_vector/test_halo_ia_cache_consistency.py: IA_HALO_FIDUCIAL, IA_RED_FIDUCIAL, IA_HOD_FIDUCIAL). "nohalo"
gives the same vector without the option (adopt_limber_gs 1 still), for its own difference between the codes.

Compare two vectors with tools/dchi2.py (Delta chi^2 under DC1's covariance on the mask's kept entries, and the
largest difference in error bars), from this folder: python ../tools/dchi2.py .. <a.npy> <b.npy> [label]

Usage: python halo_ia_vector.py <c:VARIANT|py> <out.npy> [halo|nohalo]
"""
import json
import os
import sys
import time

import numpy as np

import driver
from ia_luminosity_function import with_calls

IA_HALO = (0.001, 0.0, 0.62)  # a_1h, eta_1h, z_pivot
IA_RED = (13.0, 0.5, 12.5, 0.7)  # the red-fraction sigmoids
IA_HOD = (13.17, 0.39, 14.53, 11.09, 1.27, 1.00)  # the IA population's HOD


def main(which, out, mode="halo"):
    halo = {"halo": 1, "nohalo": 0}[mode]
    t0 = time.time()
    ci = driver.load(which)
    ds = driver.read_dataset(os.path.join(driver.BUILD, "dc1_real"), "dc1.dataset")
    driver.initialize(with_calls(ci, init_include_halo_IA={"include_halo_IA": halo},
                                 init_adopt_limber_gs={"adopt_limber_gs": 1}), ds)
    t1 = time.time()
    params = json.load(open(os.path.join(driver.HERE, "params", "dc1_real_ml.json")))
    driver.set_params(ci, os.path.join(driver.BUILD, "camb_dc1_real_ml.npz"), params)
    if halo:
        ci.set_nuisance_ia_halo(ia_halo=np.array(IA_HALO), ia_red=np.array(IA_RED), ia_hod=np.array(IA_HOD))
    dv = np.array(ci.compute_data_vector_masked())
    t2 = time.time()
    np.save(out, dv)
    print(f"{which} {mode}: init {t1-t0:.1f} s, data vector {t2-t1:.1f} s, {dv.size} entries -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
