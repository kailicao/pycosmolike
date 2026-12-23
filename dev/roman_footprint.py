"""A Roman footprint in the covariance: the mask's raw angular power, its pair areas against the f_sky form, and the
parameter errors with each (the map's pages: gaussian_cov.c, test 2; components_interface_cov.cpp, test 2).

The footprint is a planning map of Roman's High Latitude Wide Area Survey, from STScI's public notebooks
(spacetelescope/roman_notebooks, `notebooks/footprint_visualization/aux_data/`, BSD-3-Clause; a HealSparse map, read
with healsparse), every valid pixel taken as observed. It is not DC1's footprint: DC1's forecast assumes 2,415 square
degrees and no shape; the medium tier's F158 map covers about 2,869.

1. The raw power C_L = (1/(2L+1)) sum_m |w_Lm|^2 (healpy's anafast of the 0/1 map, no iterations) at the map's
   resolution and at half of it (the fractional map healpy's ud_grade gives), with the core's check on a raw mask:
   C_0 = area^2/(4 pi) within 1e-8 (components_interface_cov.cpp, `check_raw_mask`).
2. The forecast's covariance at DC1's point (low accuracy) with the footprint's power as `mask_cl` and its area,
   against the f_sky form of the noise term (the area times the annulus's solid angle; solved from a second run with a
   power holding only the monopole, below) and against the spherical cap of the same area (the C's default): the
   pair areas bin by bin, and the Gaussian parts.
3. The parameter errors (DC1's 31 parameters, sigma_8 for A_s, the Fisher module with the derivatives of
   tests/fisher_table1.py's plan, the biases' steps from `pycosmolike.fisher.forecast_steps`) under each covariance,
   with and without the challenge's priors: the largest relative change of a marginalized error, the test's criterion
   being 5%.

Usage: python dev/roman_footprint.py <map.hsp> <inputs folder> <out folder>   (PYCOSMOLIKE_DATA as for the tests)
Needs healpy and healsparse (only for this check).
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # this repository

TOL_RAW = 1e-8


def mask_power(path, lmax):
    import healpy as hp
    import healsparse as hs
    m = hs.HealSparseMap.read(path)
    nside = m.nside_sparse
    full = np.zeros(hp.nside2npix(nside))
    pix = m.valid_pixels
    full[hp.nest2ring(nside, pix)] = 1.0
    out = {}
    for ns in (nside, nside//2):
        mp = full if ns == nside else hp.ud_grade(full, ns)
        area = float(mp.sum()*hp.nside2pixarea(ns))
        t0 = time.time()
        cl = hp.anafast(mp, lmax=lmax, iter=0)  # Its a_lm are sums over pixels times the pixel area: C_L in sr^2.
        c0_check = abs(cl[0]/(area**2/(4*np.pi)) - 1.0)
        out[ns] = dict(area_sr=area, area_deg2=area*(180/np.pi)**2, cl=cl, c0_rel=float(c0_check),
                       passes=bool(c0_check < TOL_RAW), seconds=time.time() - t0)
    return out


def main(hsp, inputs, out):
    from pycosmolike.forecast import covariance_from_forecast, roman_dc1_settings
    os.makedirs(out, exist_ok=True)
    T = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests")
    params = json.load(open(os.path.join(T, "params", "dc1_real_ml.json")))
    base = roman_dc1_settings(params, low=True)
    lmax = int(base["mask_ell_max"])
    masks = mask_power(hsp, lmax)
    res = {"map": os.path.basename(hsp), "mask_ell_max": lmax, "raw": {}}
    for ns, m in masks.items():
        res["raw"][str(ns)] = {k: v for k, v in m.items() if k != "cl"}
    nside = max(masks)
    hi, lo = masks[nside], masks[nside//2]
    res["raw"]["cl_rel_between_resolutions"] = dict(
        L_le_100=float(np.max(np.abs(lo["cl"][:101]/hi["cl"][:101] - 1))),
        L_le_1000=float(np.max(np.abs(lo["cl"][:1001]/hi["cl"][:1001] - 1))))
    print(json.dumps(res["raw"], indent=1), flush=True)

    area_deg2 = hi["area_deg2"]
    variants = {"footprint": hi["cl"], "fsky": np.concatenate([hi["cl"][:1], np.zeros(lmax)]), "cap": None}
    # ("fsky": the monopole alone, from which the f_sky form's noise term is solved below.)
    parts = {}
    for name, cl in variants.items():
        s = roman_dc1_settings(params, low=True)
        s["area_deg2"] = area_deg2
        if cl is not None:
            s["mask_cl"] = cl
        t0 = time.time()
        r = covariance_from_forecast(s, inputs).compute()
        parts[name] = dict(gaussian=r["gaussian"].copy(), total=r["total"].copy(), ssc=r["ssc"].copy(),
                           pair_area=np.asarray(r["pair_area_sr2"]).copy(), seconds=time.time() - t0)
        edges = np.asarray(r["settings"]["edges_rad"])
        print(name, f"{parts[name]['seconds']:.0f} s", flush=True)
    area = float(r["settings"]["area_sr"])
    fsky_form = area*2*np.pi*(np.cos(edges[:-1]) - np.cos(edges[1:]))
    theta = np.degrees(np.sqrt(edges[:-1]*edges[1:]))*60
    res["pair_area_over_fsky_form"] = {("monopole" if n == "fsky" else n):
                                       [float(x) for x in parts[n]["pair_area"]/fsky_form] for n in parts}
    res["theta_arcmin"] = [float(t) for t in theta]
    # The f_sky form's covariance. The Gaussian parts of the footprint's run and of the monopole's differ only in the
    # noise term, which is diagonal in the angular bins and inversely proportional to the pair area: with r the pair
    # area over the f_sky form, their difference is N (1/r_mono - 1/r_fp), N the noise term of the f_sky form, so the
    # f_sky form's Gaussian part is the footprint's plus N (1 - 1/r_fp). (A power holding only the monopole is not
    # itself the f_sky form: its pair areas are f_sky times that form.)
    nbin = len(fsky_form)
    t = np.tile(np.arange(nbin), parts["footprint"]["gaussian"].shape[0]//nbin)
    r_fp, r_mo = parts["footprint"]["pair_area"]/fsky_form, parts["fsky"]["pair_area"]/fsky_form
    delta = parts["fsky"]["gaussian"] - parts["footprint"]["gaussian"]
    off = t[:, None] != t[None, :]
    res["gaussian_difference_off_theta_diagonal"] = float(np.max(np.abs(delta[off])))
    f = (1 - 1/r_fp)/(1/r_mo - 1/r_fp)
    g_fsky = parts["footprint"]["gaussian"] + delta*f[t][:, None]
    cov_fsky = parts["footprint"]["total"] - parts["footprint"]["gaussian"] + g_fsky
    parts["fsky"]["gaussian"] = g_fsky
    g_f, g_m = parts["footprint"]["gaussian"], parts["fsky"]["gaussian"]
    d = np.diag(g_f)/np.diag(g_m) - 1
    res["gaussian_diag_footprint_vs_fsky"] = dict(max=float(np.max(np.abs(d))), median=float(np.median(np.abs(d))))
    res["ssc_diag_footprint_vs_cap"] = float(np.max(np.abs(np.diag(parts["footprint"]["ssc"]) /
                                                          np.diag(parts["cap"]["ssc"]) - 1)))
    np.savez(os.path.join(out, "covariances.npz"), footprint=parts["footprint"]["total"], fsky=cov_fsky,
             cap=parts["cap"]["total"], cl_hi=hi["cl"], cl_lo=lo["cl"])

    # 3. The parameter errors.
    from pycosmolike import Config, Model
    from pycosmolike.cosmology.camb_run import likelihood_tables
    from pycosmolike.fisher import DataVectorFunction, forecast_steps, invert, planned_derivatives, to_sigma8
    inputs_f = json.load(open(os.path.join(T, "params", "fisher_dc1_real.json")))
    every = list(inputs_f["steps"])  # the Fisher paper's 31 parameters, in tests/fisher_table1.py's order
    t0 = time.time()
    dc1 = os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real")
    f = DataVectorFunction(Model.from_config(Config.roman_real(dc1)), lambda p: likelihood_tables(p, kmax=5.0))
    derivs = planned_derivatives(f, inputs_f["point"], inputs_f["ref_scale"], forecast_steps(inputs_f),
                                 regression=tuple(every[:5]), center=f(inputs_f["point"]))
    res["derivatives_s"] = time.time() - t0
    D = to_sigma8(derivs, inputs_f["dsigma8"])
    names = ["sigma8"] + every[1:]
    keep = np.flatnonzero(np.loadtxt(os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real", "dc1.mask"))[:, 1] != 0)
    M = np.array([D[p][keep] for p in names])
    priors = np.zeros((len(names), len(names)))
    for i, p in enumerate(names):
        if p.startswith("roman_DZ_S") or p.startswith("roman_M"):
            priors[i, i] = 1.0/inputs_f["prior_scale"][p]**2
    errs = {}
    for name, C in (("footprint", parts["footprint"]["total"]), ("fsky", cov_fsky), ("cap", parts["cap"]["total"])):
        F = M @ invert(C[np.ix_(keep, keep)]) @ M.T
        errs[name] = {"free": np.sqrt(np.diag(invert(F))), "priors": np.sqrt(np.diag(invert(F + priors)))}
    res["errors"] = {}
    for case in ("free", "priors"):
        for a, b in (("footprint", "fsky"), ("footprint", "cap")):
            r = errs[a][case]/errs[b][case] - 1
            k = int(np.argmax(np.abs(r)))
            res["errors"][f"{a}_vs_{b}_{case}"] = dict(largest=float(r[k]), parameter=names[k],
                                                       sigma8=float(r[0]), omegam=float(r[names.index("omegam")]))
    res["errors_footprint"] = {c: dict(zip(names, map(float, errs["footprint"][c]))) for c in ("free", "priors")}
    json.dump(res, open(os.path.join(out, "roman_footprint.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "errors_footprint"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
