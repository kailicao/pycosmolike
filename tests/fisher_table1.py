"""The Fisher module (`pycosmolike.fisher`) against Table 1 of Cao et al. (2026) as today's C computes it.

DC1's real-space data vector at the paper's MAP point (params/fisher_dc1_real.json: the point of the paper's repository,
cpip-fisher-2025's `dc1_real_v1_map.json`, with the challenge's mnu and tau), its derivatives in the 31 parameters at
the steps the paper's derivatives were found to use (the reproduction of Nov 20, 2026: A_s and n_s by a 17-point fit
across the challenge's `ref.scale`, H0, Omega_b, Omega_m by the five-point regression at that scale, each nuisance
parameter by the five-point stencil at ref.scale/2^s with the s of `steps`), sigma_8 in place of A_s (dsigma_8/dp
from CAMB 2.0.5, recorded in the same file), and the challenge's covariance file (`cov_dc1`, Gaussian and
non-Gaussian) as the fixed input on DC1's mask. Every entry of the paper's Table 1 and its Gaussian-only and
signal-to-noise companions (154 numbers: seven combinations of probes, with and without the non-Gaussian part, five
choices of parameters and priors) is compared with today's C (CoCoA's core at 3ab49b0, the same steps; references/
fisher_dc1_real.json, "c_3ab49b0"), to the reproduction's record: 1.2e-4 relative (TOLERANCE 2e-4). The paper's own
values are printed beside them for the record (today's code differs from the 2025 code by up to 10%).

The cases follow the paper's code (`cocoa_fisher.py`, `FisherCase.explore_subcase`): FoM1 = 1/sigma^2(sigma_8),
FoM2 = 1/sqrt(det Cov(sigma_8, Omega_m)); suffix "" every parameter free, "P" with the Gaussian priors on the photo-z
shifts and shear calibrations, "N" with n_s, H0, Omega_b fixed, "NP" both, "U" with only sigma_8, Omega_m, and the
linear biases free; cosmic shear alone without the biases, clustering alone without the shear calibrations and the
alignments.

Usage: python fisher_table1.py [<out.json>]   (the inputs' folder in PYCOSMOLIKE_DATA, `dc1_real/`; about 4 minutes
on one thread). Needs CAMB.
"""
import json
import os
import sys
import time

import numpy as np

from pycosmolike.config import Config
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.fisher import DataVectorFunction, invert, planned_derivatives, read_covariance, to_sigma8
from pycosmolike.model import Model

TOLERANCE = 2e-4
HERE = os.path.dirname(os.path.abspath(__file__))
COSMOLOGY = ["As_1e9", "ns", "H0", "omegab", "omegam"]
ALL = COSMOLOGY + [f"roman_DZ_S{i+1}" for i in range(8)] + [f"roman_M{i+1}" for i in range(8)] + \
    [f"roman_A1_{i+1}" for i in range(2)] + [f"roman_B1_{i+1}" for i in range(8)]
PROBES = [("ss", "gs", "gg"), ("gs", "gg"), ("ss",), ("ss", "gs"), ("gs",), ("ss", "gg"), ("gg",)]
NSS, NGS, NGG, NBIN = 2*36*15, 61*15, 8*15, 15  # The real-space layout: xi+ and xi-, gamma_t, w.


def derivatives(inputs, data):
    model = Model.from_config(Config.roman_real(os.path.join(data, "dc1_real")))
    f = DataVectorFunction(model, lambda p: likelihood_tables(p, kmax=5.0))
    point = inputs["point"]
    base = f(point)
    out = planned_derivatives(f, point, inputs["ref_scale"], {p: inputs["steps"][p] for p in ALL},
                              regression=tuple(COSMOLOGY), center=base)
    again = f(point)
    return base, out, bool(np.array_equal(again, base))


def table(base, derivs, inputs, cov, keep):
    D = to_sigma8(derivs, inputs["dsigma8"])
    kept = np.flatnonzero(keep)
    bounds = {"ss": (0, NSS), "gs": (NSS, NSS + NGS), "gg": (NSS + NGS, NSS + NGS + NGG)}
    names_all = ["sigma8"] + ALL[1:]
    out = {}
    for probes in PROBES:
        sub = np.concatenate([kept[(kept >= bounds[q][0]) & (kept < bounds[q][1])] for q in probes])
        names = list(names_all)
        if probes == ("ss",):
            names = [p for p in names if not p.startswith("roman_B1_")]
        elif probes == ("gg",):
            names = [p for p in names if not (p.startswith("roman_M") or p.startswith("roman_A1_"))]
        priors = np.zeros((len(names), len(names)))
        for i, p in enumerate(names):
            if p.startswith("roman_DZ_S") or p.startswith("roman_M"):
                priors[i, i] = 1.0/inputs["prior_scale"][p]**2
        gb = [i for i, p in enumerate(names) if i in (0, 4) or p.startswith("roman_B1_")]
        pm = [i for i in range(len(names)) if not 1 <= i <= 3]
        for label, c in (("G", cov["gaussian"]), ("NG", cov["total"])):
            inv = invert(c[np.ix_(sub, sub)])
            M = np.array([D[p][sub] for p in names])
            F = M @ inv @ M.T
            pre = "".join(probes) + label
            out[f"{pre}_SNR2"] = float(base[sub] @ inv @ base[sub])

            def fom(G, idx, suffix):
                v = invert(G[np.ix_(idx, idx)])
                out[f"{pre}_FoM1{suffix}"] = float(1/v[0, 0])
                j = idx.index(4) if 4 in idx else 1
                out[f"{pre}_FoM2{suffix}"] = float(1/np.sqrt(np.linalg.det(v[np.ix_([0, j], [0, j])])))
            every = list(range(len(names)))
            fom(F, gb, "U")
            fom(F, every, "")
            fom(F + priors, every, "P")
            fom(F, pm, "N")
            fom(F + priors, pm, "NP")
    return out


if __name__ == "__main__":
    data = os.environ["PYCOSMOLIKE_DATA"]
    inputs = json.load(open(os.path.join(HERE, "params", "fisher_dc1_real.json")))
    refs = json.load(open(os.path.join(HERE, "references", "fisher_dc1_real.json")))
    t0 = time.time()
    base, derivs, same = derivatives(inputs, data)
    t1 = time.time()
    cov = read_covariance(os.path.join(data, "dc1_real", "cov_dc1"))
    keep = np.loadtxt(os.path.join(data, "dc1_real", "dc1.mask"))[:, 1] != 0
    got = table(base, derivs, inputs, cov, keep)
    worst = max(abs(got[k]/v - 1) for k, v in refs["c_3ab49b0"].items())
    paper = max(abs(got[k]/v - 1) for k, v in refs["paper_table1"].items())
    print(f"Derivatives: {t1 - t0:.0f} s (the point again, after every step, identical: {same}); "
          f"{len(refs['c_3ab49b0'])} numbers against today's C: largest relative difference {worst:.2e}; "
          f"Table 1 against the paper's (the 2025 code): largest {paper:.2%}")
    if len(sys.argv) > 1:
        json.dump(dict(table=got, worst=worst, seconds=t1 - t0), open(sys.argv[1], "w"), indent=1)
    ok = worst <= TOLERANCE and same
    print("PASS" if ok else f"FAIL (tolerance {TOLERANCE})", flush=True)
    os._exit(0 if ok else 1)
