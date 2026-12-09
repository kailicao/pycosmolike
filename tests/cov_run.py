"""The 3x2pt covariance (Gaussian, super-sample, connected), in real or Fourier space, from the C or the Python.

Runs the Roman project's covariance adapter (cocoa_roman_real/covariance/roman_real_covariance.py)
and the core's shared Python layer (cosmolike_notebook_utils.covariance), both read from the
read-only checkouts, on either module, with the adapter's survey replaced by the data challenge's
(2415 deg^2, 41.3 galaxies per arcmin^2 split over 8 bins, sigma_e = 0.26 per component, the
challenge's n(z) and biases, the cosmology of a parameter file). The forecast requires massless
neutrinos (mnu = 0), unlike the challenge (mnu = 0.06 eV).

COV_LOW=1 selects LOW, a coarse setting for both codes. COV_SPACE=fourier computes the covariance of the E-mode
bands (the forecast's space="fourier"; the default, real, is the covariance of xi+-, gamma_t, and w). The Python's
parallel kernels run on PYCOSMOLIKE_THREADS threads (pycosmolike.legacy.accel; by default accel.DEFAULT_THREADS),
with Numba's threading layer chosen by NUMBA_THREADING_LAYER (tbb, omp, or workqueue); the C's, on OMP_NUM_THREADS.

Usage: python cov_run.py <c:VARIANT|py> <params.json> <out.npz> [rows]
  rows: optional "i0:i1", to measure only those observables (rows of the (probe, A, B) table,
        each 15 angular bins or bands; in Fourier space the table without the xi- rows, since
        shear has one E-mode spectrum per pair), for a quicker comparison.
"""
import json
import os
import sys
import time

import numpy as np

import driver

CHECKOUTS = driver.PROJECT
sys.path.insert(0, os.path.join(CHECKOUTS, "cocoa-cosmolike-core"))
sys.path.insert(0, os.path.join(CHECKOUTS, "cocoa_roman_real", "covariance"))
sys.path.insert(0, os.path.join(driver.BUILD, "pylib"))

import roman_real_covariance as survey  # noqa: E402
from cosmolike_notebook_utils.covariance.forecast import compute_forecast, initialize_forecast  # noqa: E402
from cosmolike_notebook_utils.covariance.survey import observable_rows  # noqa: E402


# A low-accuracy setting, the same for both codes, to make the Python run affordable (COV_LOW=1).
LOW = dict(ell_max=4096, mask_ell_max=4096, ng_ell_intervals=31, power_accuracyboost=1, nonlimber_lmax=100)


def settings_dc1(par):
    s = survey.configuration(**(LOW if os.environ.get("COV_LOW") else {}))
    c = s["cosmology"]
    c.update(omegam=par["omegam"], omegab=par["omegab"], H0=par["H0"], ns=par["ns"],
             As_1e9=par["As_1e9"], mnu=0.0)
    s["lens_file"] = s["source_file"] = "dc1_real/challenge1.nz"
    s["lens_density_arcmin2"] = [41.3/8]*8
    s["source_density_arcmin2"] = [41.3/8]*8
    s["sigma_e_component"] = [0.26]*8
    s["bias"] = [par[f"roman_B1_{i+1}"] for i in range(8)]
    return s


def main(which, par_file, out, rows=None):
    if os.environ.get("TRACE_EVERY"):
        driver.faulthandler.dump_traceback_later(float(os.environ["TRACE_EVERY"]), repeat=True)
    if os.environ.get("SAMPLE_TO"):
        driver.start_sampler(os.environ["SAMPLE_TO"])
    ci = driver.load(which)
    s = settings_dc1(json.load(open(par_file)))
    space = os.environ.get("COV_SPACE", "real")
    t0 = time.time()
    initialize_forecast(interface=ci, settings=s, project=driver.BUILD)
    if rows is not None:
        i0, i1 = (int(x) for x in rows.split(":"))
        rows = observable_rows(nlens=8, nsource=8, excluded_gammat=s["excluded_gammat"])
        if space == "fourier":
            rows = rows[rows[:, 0] != 1]  # probe 1 is xi-, which has no band of its own
        rows = rows[i0:i1]
    t1 = time.time()
    stamp = lambda stage, sec: print(f"  {stage}: {sec:.1f} s", flush=True)  # noqa: E731
    res = compute_forecast(interface=ci, settings=s, space=space, rows=rows, progress=stamp,
                           backend=getattr(ci, "covariance", None))
    t2 = time.time()
    arrays = {k: np.asarray(v) for k, v in res.items() if isinstance(v, np.ndarray)}
    np.savez(out, **arrays)
    threads = ""
    if which == "py":
        from pycosmolike.legacy import accel
        if accel.HAVE_NUMBA:
            import numba
            try:
                layer = numba.threading_layer()
            except ValueError:  # no parallel kernel ran
                layer = "none"
            threads = f" ({numba.get_num_threads()} threads, layer {layer})"
    print(f"{which}: setup {t1-t0:.1f} s, covariance {t2-t1:.1f} s{threads}; saved {sorted(arrays)} -> {out}",
          flush=True)
    os._exit(0)


if __name__ == "__main__":
    main(*sys.argv[1:5])
