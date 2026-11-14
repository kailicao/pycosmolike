"""Each Numba kernel against the plain Python loop it replaces, on the DC1 setup (accel.py).

The forecast is initialized once on the Python module (as cov_run.py does, at the real-space ML point);
then each public function that uses a kernel is called twice on the same small inputs, with
accel.USE_NUMBA False (the plain loop, the reference) and True, and the outputs are compared: the
kernels keep the plain loops' operations and order, so they should agree bit for bit, and any
difference is printed in units of the output's largest value.

Usage: python test_kernels.py  (ONLY=word1,word2 runs only the cases whose names contain one of the words)
"""
import json
import os
import sys

import numpy as np

import cov_run
import driver

sys.path.insert(0, driver.REPO)
from pycosmolike.legacy import accel  # noqa: E402


def both(f):
    out = []
    for flag in (False, True):
        accel.USE_NUMBA = flag
        out.append(f())
    accel.USE_NUMBA = True
    return out


def report(name, ref, new):
    ok = True
    for key in ref:
        a, b = np.asarray(ref[key], dtype=float), np.asarray(new[key], dtype=float)
        same = np.array_equal(a, b)
        scale = np.max(np.abs(a)) or 1.0
        diff = np.max(np.abs(a - b))/scale if a.shape == b.shape else np.inf
        ok &= same
        print(f"{name}\t{key}\t{a.shape}\t{'identical' if same else f'max |diff|/scale {diff:.2e}'}", flush=True)
    return ok


def main():
    ci = driver.load("py")
    s = cov_run.settings_dc1(json.load(open(os.path.join(driver.HERE, "params", "dc1_real_ml.json"))))
    cov_run.initialize_forecast(interface=ci, settings=s, project=driver.BUILD)
    res = True
    ell = np.array([2.0, 3.0, 10.0, 99.5, 1000.0, 31622.0])

    def spectra():
        d = ci.covariance.covariance_limber_spectra(ell=ell, a_edges=np.asarray(s["a_edges"], dtype=float),
                                                    nquad=int(s["radial_nquad"]), nwindow=int(s["nwindow"]),
                                                    include_ia=False, include_rsd=False, linear=False)
        return {k: v for k, v in d.items() if isinstance(v, np.ndarray)}
    rng = np.random.default_rng(1)
    nl = 5000
    cross = np.ascontiguousarray(rng.uniform(1e-10, 1e-8, (4, nl)))
    left, right = rng.normal(size=(15, nl)), rng.normal(size=(15, nl))

    def wick():
        return {"wick": ci.covariance.covariance_gaussian_wick(cross_spectra=cross, cross_noise=np.array(
            [3e-9, 0.0, 1e-9, 0.0]), ell_min=2, fsky=0.0585, include_noise_noise=False)}

    def project():
        return {"block": ci.covariance.covariance_project(left=left, right=right, weight=cross[0])}
    def nonlimber():
        d = ci.covariance.covariance_spectra(ell=np.arange(2.0, 40.0), a_edges=np.asarray(s["a_edges"], dtype=float),
                                             nquad=int(s["radial_nquad"]), nwindow=int(s["nwindow"]),
                                             include_ia=True, include_rsd=False, linear=False, nonlimber_lmax=39,
                                             nonlimber_nchi=int(s["nonlimber_nchi"]))
        return {k: v for k, v in d.items() if isinstance(v, np.ndarray)}

    def operators():
        edges = np.geomspace(2.5, 250.0, 16)*np.pi/(180*60)
        return {"operators": ci.covariance.covariance_realspace_operator(edges_rad=edges, ell_max=3000, nquad=64)}
    lnm_edges = np.asarray(s["lnm_edges"], dtype=float)
    halo_k = np.array([[0.0, 3.0, 30.0, 300.0, 3000.0], [1.0, 10.0, 100.0, 1000.0, 1.e5]])

    def halo_moments():
        i11, moments = ci.covariance.covariance_halo_moments(a=np.array([0.5, 0.71]), k=halo_k, lnm_edges=lnm_edges,
                                                             nquad=int(s["halo_mass_nquad"]), pair_moments=True)
        single, unused = ci.covariance.covariance_halo_moments(a=np.array([0.3]), k=halo_k[1:, 1:], lnm_edges=lnm_edges,
                                                               nquad=int(s["halo_mass_nquad"]), pair_moments=False)
        return {"i11": i11, "moments": moments, "i11 only": single}

    def halo_models():
        # The other fits' branches of the kernels: Sheth-Mo-Tormen bias (halo._hb1nu_core_nb) and Duffy
        # concentration (halo._conc_nb), set in like.halo_model and restored after.
        from pycosmolike.legacy.cosmolike import halo, structs
        saved = (int(structs.like.halo_model[1]), int(structs.like.halo_model[2]))
        structs.like.halo_model[1] = halo.HALO_BIAS_SHETH_MO_TORMEN_2001
        structs.like.halo_model[2] = halo.CONCENTRATION_DUFFY_2008
        try:
            return halo_moments()
        finally:
            structs.like.halo_model[1], structs.like.halo_model[2] = saved
    x, w = np.polynomial.legendre.leggauss(40)
    theta = 0.5*np.pi*(x+1.0)
    corner = 2.0*np.sin(0.5*(np.pi-theta))**2
    angle_weight = 0.5*w
    tk = np.array([[3.0, 30.0, 300.0, 3000.0, 30.0], [3.0, 40.0, 250.0, 9000.0, 30.0]])
    tpk = np.array([[1.e4, 3.e3, 2.e2, 1.0, 3.e3], [1.e4, 2.e3, 3.e2, 0.1, 3.e3]])
    log_mag = np.log10(rng.uniform(1.0, 1.e4, (5, 40)))

    def tree():
        ps = ci.covariance.covariance_power_logk(a=0.6, log10k=log_mag, shift=-3.1)
        return {"power_logk": ps,
                "tree": ci.covariance.covariance_tree_averages(k=tk, pk=tpk, corner=corner, weight=angle_weight, ps=ps),
                "tree_logk": ci.covariance.covariance_tree_averages_logk(k=tk, pk=tpk, corner=corner,
                                                                         weight=angle_weight, a=0.6, log10s=log_mag,
                                                                         shift=-3.1)}

    i11 = rng.uniform(0.5, 1.5, (2, 5))
    moments = rng.uniform(1.e-3, 1.0, (5, 5))
    averages = rng.uniform(0.1, 2.0, (3, 5))
    inputs = np.array([tpk[0], 1.1*tpk[0], i11[0], moments[0], moments[1], rng.uniform(-3.0, 0.0, 5)])

    def halo_terms():
        terms = ci.covariance.covariance_halo_trispectrum(pk=tpk, i11=i11, moments=moments, tree=averages)
        out = {"terms": terms}
        for fractional in (False, True):
            out[f"response {fractional}"] = ci.covariance.covariance_halo_response(
                inputs=inputs, growth_coefficient=47.0/21.0, dilation_coefficient=1.0/3.0, fractional=fractional)
        return out
    area = 0.7
    mask_cl = rng.uniform(0.0, 1.e-3, 300)
    mask_cl[0] = area*area/(4.0*np.pi)

    long_power = rng.uniform(0.0, 1.e4, (3, 300))

    def ssc_variance():
        return {"variance": ci.covariance.covariance_ssc_mask_variance(
            mask_cl=mask_cl, area_sr=area, distance=np.array([100.0, 2000.0, 3000.0]), power=long_power)}
    cases = [("covariance_realspace_operator", operators), ("covariance_limber_spectra", spectra),
             ("covariance_gaussian_wick", wick),
             ("covariance_project", project), ("covariance_spectra (non-Limber, FFTLog)", nonlimber),
             ("covariance_halo_moments", halo_moments),
             ("covariance_halo_moments (Sheth-Mo-Tormen bias, Duffy concentration)", halo_models),
             ("covariance_tree_averages(_logk), power_logk", tree),
             ("covariance_halo_trispectrum, covariance_halo_response", halo_terms),
             ("covariance_ssc_mask_variance", ssc_variance)]
    only = os.environ.get("ONLY")
    if only:
        cases = [case for case in cases if any(word in case[0] for word in only.split(","))]
    for name, f in cases:
        ref, new = both(f)
        res &= report(name, ref, new)
    print("ALL IDENTICAL" if res else "DIFFERENCES FOUND", flush=True)
    os._exit(0 if res else 1)


if __name__ == "__main__":
    main()
