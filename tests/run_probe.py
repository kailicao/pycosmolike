"""One probe's correlation functions, from the C or the Python, after the same setup as driver.py.

The probes are the interface's own functions: xi (xi_pm_tomo, shape (2, Ntheta, ntomo, ntomo)),
gt (w_gammat_tomo, (Ntheta, nlens, nsource)), w (w_gg_tomo, (Ntheta, nlens, nlens)). A shorter
run than the whole data vector, for chasing one probe's error.

Usage: python run_probe.py <c:VARIANT|py> <xi|gt|w> <dataset folder> <dataset file> <params.json> <camb.npz> <out.npy>
"""
import json
import os
import sys
import time

import numpy as np

import driver

FUNCS = {"xi": "xi_pm_tomo", "gt": "w_gammat_tomo", "w": "w_gg_tomo"}


def main(which, probe, folder, dataset, par_file, camb_npz, out):
    if os.environ.get("TRACE_EVERY"):
        driver.faulthandler.dump_traceback_later(float(os.environ["TRACE_EVERY"]), repeat=True)
    t0 = time.time()
    ci = driver.load(which)
    driver.initialize(ci, driver.read_dataset(folder, dataset))
    driver.set_params(ci, camb_npz, json.load(open(par_file)))
    t1 = time.time()
    res = np.array(getattr(ci, FUNCS[probe])())
    np.save(out, res)
    print(f"{which} {probe}: setup {t1-t0:.1f} s, probe {time.time()-t1:.1f} s, shape {res.shape} -> {out}",
          flush=True)
    os._exit(0)  # the C module can crash in its static destructors at exit


if __name__ == "__main__":
    main(*sys.argv[1:8])
