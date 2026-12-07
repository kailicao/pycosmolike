"""Inclusive times and call counts inside the covariance's first stage (the Gaussian spectra of all pairs),
legacy Python, then stop before the Gaussian blocks. Usage, from pycosmolike's tests folder:
  python cov_spectra_times.py params/dc1_real_ml.json     (COV_LOW=1 for the coarse setting)
"""
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import cov_run  # noqa: E402

cov_run.driver.load("py")  # puts the package on the path

from pycosmolike.legacy.cosmolike import cosmo3D, radial_weights  # noqa: E402
from pycosmolike.legacy.cosmolike.covariances import (assembly_cov, fftlog_cov, nonlimber_cov,  # noqa: E402
                                                      spectra_cov)

TOTAL, COUNT = {}, {}


def timed(module, name):
    f = getattr(module, name)
    label = f"{module.__name__.rsplit('.', 1)[-1]}.{name}"

    def g(*a, **k):
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            TOTAL[label] = TOTAL.get(label, 0.0)+time.perf_counter()-t
            COUNT[label] = COUNT.get(label, 0)+1
    setattr(module, name, g)


for m, names in ((spectra_cov, ("limber_spectra_cov", "radial_inputs_cov", "radial_logchi_cov", "fill_radial_cov",
                                "lensing_efficiency_cov", "_limber_spectra_cov_window_nb",
                                "_limber_spectra_cov_windows_nb", "_fill_radial_cov_nb", "_limber_spectra_cov_power_nb",
                                "_limber_spectra_cov_sum_nb")),
                 (cosmo3D, ("Pdelta_at_a", "p_lin_at_a", "growfac", "a_chi")),
                 (radial_weights, ("W_RSD",)),
                 (nonlimber_cov, ("nonlimber_spectra_cov", "nonlimber_pairs_cov")),
                 (fftlog_cov, ("fftlog_execute_cov", "_fftlog_execute_cov_mellin_nb",
                               "_fftlog_execute_cov_coeffs_rows_nb", "_fftlog_execute_cov_scale_rows_nb",
                               "_fftlog_execute_cov_waves_nb")),
                 (fftlog_cov.gsl, ("gsl_sf_lngamma_complex_array",)),
                 (nonlimber_cov, ("_nonlimber_pairs_cov_transfer_nb", "_nonlimber_pairs_cov_sum_nb")),
                 (fftlog_cov.np.fft, ("irfft", "rfft"))):
    for n in names:
        if hasattr(m, n):
            timed(m, n)

T0 = time.perf_counter()


def stop(*a, **k):
    print(f"up to the Gaussian blocks: {time.perf_counter()-T0:.1f} s (setup included)")
    for label in sorted(TOTAL, key=TOTAL.get, reverse=True):
        print(f"  {TOTAL[label]:8.2f} s  {COUNT[label]:8d} calls  {label}")
    sys.stdout.flush()
    os._exit(0)


assembly_cov.gaussian_matrix_cov = stop
cov_run.main("py", sys.argv[1], os.devnull)
