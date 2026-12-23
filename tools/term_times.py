"""The time of each term of the DC1 real-space vector, and of the covariance, in the C or in its Python translation.

  vector      Vectors alternate between two points, so that every cosmology cache is recomputed; at each, the terms in
              an order that puts each table's time on the first function that needs it: the setters, the Limber tables
              with the angular functions that read them (xi_pm_tomo, w_gammat_tomo, w_gg_tomo), then the masked vector,
              which finds every table made. The median of the rounds after the first two.
  covariance  The forecast's covariance as `tests/cov_run.py` runs it (COV_LOW, COV_SPACE), with the time and the
              number of the calls of each function of the interface.

Usage, from the tests folder: python ../tools/term_times.py <c:VARIANT|py> vector|covariance [rounds=12]
"""
import collections
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.getcwd())
import driver  # noqa: E402

TERMS = ("xi_pm_tomo", "w_gammat_tomo", "w_gg_tomo", "compute_data_vector_masked")


def vector(which, rounds):
    ci = driver.load(which)
    driver.initialize(ci, driver.read_dataset(os.path.join(driver.BUILD, "dc1_real"), "dc1.dataset"))
    points = [(os.path.join(driver.BUILD, f"camb_dc1_real_{name}.npz"), json.load(open(f"params/{file}.json")))
              for name, file in (("ml", "dc1_real_ml"), ("truth", "dc1_real_assumed_truth"))]
    times = collections.defaultdict(list)
    for i in range(rounds + 2):
        start = time.perf_counter()
        driver.set_params(ci, *points[i % 2])
        times["setters"].append(time.perf_counter() - start)
        for name in TERMS:
            start = time.perf_counter()
            getattr(ci, name)()
            times[name].append(time.perf_counter() - start)
    for name, values in times.items():
        print(f"{which} {name}: {1e3*statistics.median(values[2:]):.1f} ms (least {1e3*min(values[2:]):.1f})")
    whole = [sum(v[i] for v in times.values()) for i in range(2, rounds + 2)]
    print(f"{which} in all: {1e3*statistics.median(whole):.1f} ms (least {1e3*min(whole):.1f})", flush=True)


def covariance(which):
    import cov_run
    spent, calls = collections.Counter(), collections.Counter()
    load = driver.load

    def timed(name, f):
        def g(*args, **kwargs):
            start = time.perf_counter()
            try:
                return f(*args, **kwargs)
            finally:
                spent[name] += time.perf_counter() - start
                calls[name] += 1
        return g

    def loaded(name):
        ci = load(name)
        for holder, prefix in ((ci, ""), (getattr(ci, "covariance", None), "covariance.")):
            for key, value in list(vars(holder).items()) if holder is not None else ():
                if callable(value):
                    setattr(holder, key, timed(prefix + key, value))
        return ci

    leave = os._exit

    def report(code):
        for name, seconds in spent.most_common():
            if seconds > 0.01:
                print(f"{which} {name}: {seconds:.2f} s, {calls[name]} calls")
        sys.stdout.flush()
        leave(code)

    driver.load, os._exit = loaded, report
    cov_run.main(which, "params/dc1_real_ml.json", os.devnull)


if __name__ == "__main__":
    if sys.argv[2] == "vector":
        vector(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 12)
        os._exit(0)  # The C module's OpenMP threads can hold the interpreter's exit.
    covariance(sys.argv[1])
