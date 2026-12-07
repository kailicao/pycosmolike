"""Time the DC1 data vectors: the setup, the first vector, and the vectors after it in one process.

Each vector after the first recomputes every cosmology cache, as a step of a chain does: the vectors alternate
between two parameter points (two CAMB files), since setting the same cosmology again lets the C keep its caches.
Each vector is compared bit for bit with the first vector of its point, so that a timing never hides a change of
result.

Kinds:
  real     the real-space 3x2pt vector (driver.py: the likelihood's initialize and setters)
  fourier  the Fourier project's vector (fourier_project.py: the core's compute_X_N_masked<1,3>)

Usage: python dv_bench.py <real|fourier> <c:VARIANT|py> <params.json> <camb.npz> <params2.json> <camb2.npz> [repeats=10]
Threads come from the environment (OMP_NUM_THREADS; for the Python, PYCOSMOLIKE_THREADS); the NPY path from
PYCOSMOLIKE_IO (pycosmolike/npyio.py). Prints one line per vector and a summary (median and minimum of the
vectors after the first).
"""
import json
import os
import platform
import sys
import time

import numpy as np

import driver


def setup(kind, which):
    """Load the module and run the likelihood's initialize; return the interface."""
    if kind == "real":
        ci = driver.load(which)
        driver.initialize(ci, driver.read_dataset(os.path.join(driver.BUILD, "dc1_real"), "dc1.dataset"))
        return ci
    import fourier_project as fp
    ci = fp.load(which)
    fp.initialize(ci, driver.read_dataset(fp.FOLDER, fp.DATASET))
    return ci


def main(kind, which, par_file, camb_npz, par_file2, camb_npz2, repeats=10):
    repeats = int(repeats)
    points = [(json.load(open(par_file)), camb_npz), (json.load(open(par_file2)), camb_npz2)]
    t0 = time.perf_counter()
    ci = setup(kind, which)
    t_setup = time.perf_counter() - t0
    times, first = [], {}
    for i in range(repeats):
        p, camb = points[i % 2]
        t = time.perf_counter()
        driver.set_params(ci, camb, p)
        dv = np.array(ci.compute_data_vector_masked())
        times.append(time.perf_counter() - t)
        if i % 2 not in first:
            first[i % 2] = dv
        elif not np.array_equal(dv, first[i % 2]):
            d = np.max(np.abs(dv - first[i % 2]))
            print(f"vector {i}: differs from the first at its point (max |diff| {d:.3e})")
        print(f"vector {i}: {times[-1]:.3f} s", flush=True)
    rest = np.array(times[1:]) if len(times) > 1 else np.array(times)
    print(f"{kind} {which} on {platform.node()} ({platform.processor() or platform.machine()}), "
          f"threads {os.environ.get('OMP_NUM_THREADS', '?')}, io {os.environ.get('PYCOSMOLIKE_IO', 'text')}: "
          f"setup {t_setup:.2f} s, first vector {times[0]:.3f} s, later vectors median {np.median(rest):.3f} s "
          f"(min {rest.min():.3f} s, {len(rest)} vectors, alternating two points), {first[0].size} entries", flush=True)
    os._exit(0)  # the C module's OpenMP threads can hold the interpreter's exit


if __name__ == "__main__":
    main(*sys.argv[1:8])
