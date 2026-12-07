"""Inclusive times and call counts of chosen functions inside a covariance run (legacy Python), stopping at the
n-th call of one of them. Usage, from pycosmolike's tests folder:
  python cov_times.py params/dc1_real_ml.json <stop: module.function> <n> <module.function> ...
(modules under pycosmolike.legacy.cosmolike.covariances, or full names from pycosmolike on; COV_LOW=1 for the
coarse setting)
"""
import importlib
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import cov_run  # noqa: E402

cov_run.driver.load("py")
TOTAL, COUNT = {}, {}
STOP, NSTOP = sys.argv[2], int(sys.argv[3])
T0 = time.perf_counter()


def report():
    print(f"stopped at call {NSTOP} of {STOP}, {time.perf_counter()-T0:.1f} s after the start (setup included)")
    for label in sorted(TOTAL, key=TOTAL.get, reverse=True):
        print(f"  {TOTAL[label]:8.2f} s  {COUNT[label]:8d} calls  {label}")
    sys.stdout.flush()
    os._exit(0)


def timed(label):
    name, attr = label.rsplit(".", 1)
    module = importlib.import_module(name if name.startswith("pycosmolike.")
                                     else "pycosmolike.legacy.cosmolike.covariances." + name)
    f = getattr(module, attr)

    def g(*a, **k):
        if label == STOP and COUNT.get(label, 0)+1 >= NSTOP:
            report()
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            TOTAL[label] = TOTAL.get(label, 0.0)+time.perf_counter()-t
            COUNT[label] = COUNT.get(label, 0)+1
    setattr(module, attr, g)


for label in dict.fromkeys([STOP] + sys.argv[4:]):
    timed(label)
cov_run.main("py", sys.argv[1], os.devnull)
