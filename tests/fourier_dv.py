"""The Fourier-space 3x2pt data vector of the challenge, assembled from the interface's spectra.

The Roman Fourier project (roman_fourier) is not checked out, so its data-vector assembly is
reproduced here from the challenge's README: C_EE(l) for the 36 source pairs (i <= j), C_gl(l)
for the 62 lens-source pairs (all but (7,0) and (7,1)), C_gg(l) for the 8 auto-pairs, each at the
15 log-centered multipoles of init_binning_fourier (l_i = exp(ln 30 + (i + 1/2) ln(4000/30)/15)),
with the multiplicative shear bias applied as (1 + m) per source leg. Clustering is computed both
in Limber (C_gg_tomo_limber) and non-Limber (C_gg_tomo); which the challenge used is read from the
comparison.

Usage: python fourier_dv.py <c:VARIANT|py> <params.json> <camb.npz> <out.npz>
"""
import json
import os
import sys
import time

import numpy as np

import driver

NT, NCL = 8, 15
EXCL = {(7, 0), (7, 1)}


def ells():
    dl = (np.log(4000) - np.log(30))/NCL
    return np.exp(np.log(30) + (np.arange(NCL) + 0.5)*dl)


def main(which, par_file, camb_npz, out):
    t0 = time.time()
    ci = driver.load(which)
    p = json.load(open(par_file))
    ds = driver.read_dataset(os.path.join(driver.BUILD, "dc1_real"), "dc1.dataset")
    driver.initialize(ci, ds, ggl_exclude=(7, 0, 7, 1), read_data=False)
    driver.set_params(ci, camb_npz, p)
    l = ells()
    m = np.array([p.get(f"roman_M{i+1}", 0.0) for i in range(NT)])
    EE = np.asarray(ci.C_ss_tomo_limber(l)[0])           # (l, i, j)
    gs = np.asarray(ci.C_gs_tomo_limber(l))              # (l, lens, source)
    ggL = np.asarray(ci.C_gg_tomo_limber(l))             # (l, i, j)
    ggN = np.asarray(ci.C_gg_tomo(l))
    ss = [EE[:, i, j]*(1 + m[i])*(1 + m[j]) for i in range(NT) for j in range(i, NT)]
    gl = [gs[:, a, s]*(1 + m[s]) for a in range(NT) for s in range(NT) if (a, s) not in EXCL]
    dvL = np.concatenate(ss + gl + [ggL[:, i, i] for i in range(NT)])
    dvN = np.concatenate(ss + gl + [ggN[:, i, i] for i in range(NT)])
    np.savez(out, limber=dvL, nonlimber=dvN, ell=l)
    print(f"{which}: {time.time()-t0:.1f} s, {dvL.size} entries -> {out}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main(*sys.argv[1:5])
