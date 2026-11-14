"""The covariance's Gaussian real-space kernels, C against Python, on small synthetic inputs.

The full covariance is too slow in pure Python (see results.md), so its Gaussian chain is tested
kernel by kernel, with the same inputs for every module: the quadrature rule, the bin-averaged
real-space operators (xi+, xi-, gamma_t, w) to ell_max = 2000, the mask's ordered-pair areas for a
spherical cap of 2415 deg^2 (the forecast's footprint), the Wick product of four synthetic spectra with noise, and the
projection of that product through the operators (one xi+ x xi- block).

Usage: python cov_kernels.py <c:VARIANT|py> <out.npz>
"""
import sys
import time

import numpy as np

import driver

sys.path.insert(0, driver.os.path.join(driver.PROJECT, "cocoa-cosmolike-core"))
from cosmolike_notebook_utils.covariance.geometry import cap_mask  # noqa: E402


def main(which, out):
    ci = driver.load(which)
    cov = getattr(ci, "covariance", ci)
    t0 = time.time()
    res = {}
    rule = cov.covariance_integration_rule(nquad=64)
    res["rule"] = np.asarray(rule, dtype=float).ravel() if not isinstance(rule, tuple) else \
        np.concatenate([np.ravel(r) for r in rule])
    edges = np.geomspace(2.5, 250.0, 16)*np.pi/(180*60)
    ell_max = 2000
    op = np.asarray(cov.covariance_realspace_operator(edges_rad=edges, ell_max=ell_max, nquad=64))
    res["operators"] = op
    area = 2415.0*(np.pi/180)**2
    # The footprint as the covariance uses it: a spherical cap, its operator to mask_ell_max.
    mask_ell_max = 4096
    mask_op = np.asarray(cov.covariance_realspace_operator(edges_rad=edges, ell_max=mask_ell_max, nquad=64))
    res["pair_area"] = np.asarray(cov.covariance_mask_pair_area(
        edges_rad=edges, mask_cl=cap_mask(area_sr=area, ell_max=mask_ell_max), area_sr=area,
        scalar_kernel=np.ascontiguousarray(mask_op[3])))
    l = np.arange(2, ell_max + 1, dtype=float)
    spectra = np.ascontiguousarray(np.stack([1e-9/(l + 10*k + 10) for k in range(4)]))
    noise = np.array([3e-9, 0.0, 0.0, 3e-9])
    wick = np.asarray(cov.covariance_gaussian_wick(cross_spectra=spectra, cross_noise=noise, ell_min=2,
                                                   fsky=area/(4*np.pi), include_noise_noise=False))
    res["wick"] = wick
    res["block"] = np.asarray(cov.covariance_project(left=np.ascontiguousarray(op[0, :, 2:]),
                                                     right=np.ascontiguousarray(op[1, :, 2:]), weight=wick))
    np.savez(out, **res)
    print(f"{which}: {time.time()-t0:.1f} s; " + ", ".join(f"{k} {np.shape(v)}" for k, v in res.items()),
          flush=True)
    driver.os._exit(0)


if __name__ == "__main__":
    main(*sys.argv[1:3])
