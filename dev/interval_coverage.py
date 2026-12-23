"""How often the profiled maximum's 68.3% interval holds the truth, for DC1's 31 parameters with the challenge's priors
and a constant covariance: many noisy vectors, the data vector taken to second order in the parameters
(`posterior_check.py`'s derivatives), each fitted with every parameter free and with one held at the truth. The interval
holds the truth when the least chi^2 rises by at most 1 between the two fits.

Beside it, the same for the interval of the posterior's mean and standard deviation in the linear model (the Fisher
matrix's), and the best fit's mean offset and scatter in units of the Fisher error.

Usage, from the repository's top folder, after posterior_check.py's `setup` and `second` (about a second a
realization on one thread):
    python dev/interval_coverage.py <posterior_check's folder>/<real or fourier> [realizations] [seed]
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike.fisher import _second_order

FOLDER = sys.argv[1]
NUMBER = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
SHIFT_PRIOR, CALIBRATION_PRIOR = 0.002 if os.path.basename(FOLDER.rstrip("/")) == "fourier" else 0.003, 0.005

stored = np.load(f"{FOLDER}/first.npz")
names = [name for name in stored.files if name not in ("cov", "keep")]
curves = {}
for path in glob.glob(f"{FOLDER}/second_*.npz"):
    with np.load(path) as part:
        curves.update({tuple(pair.split("|")): part[pair] for pair in part.files})
first, other, small = _second_order({name: stored[name] for name in names}, curves, stored["cov"],
                                    np.flatnonzero(stored["keep"]))
count = len(names)
width = np.array([SHIFT_PRIOR if "_DZ_S" in name else CALIBRATION_PRIOR if name.startswith("roman_M") else np.inf
                  for name in names])
spread = np.linalg.inv(small[:, :count].T @ small[:, :count] + np.diag(1/width**2))
error = np.sqrt(np.diag(spread))
scaled = small*np.concatenate((error, error[first]*error[other]))  # The offsets in units of the errors.
linear, curved, prior = scaled[:, :count], scaled[:, count:], error/width


def fit(noise, center, start, free):
    """The least chi^2 over the free parameters, by damped Gauss-Newton steps."""
    def terms(x):
        return np.concatenate((noise - linear @ x - curved @ (x[first]*x[other]), prior*(center - x)))

    x, now = start.copy(), terms(start)
    damping = 1e-3
    for _ in range(200):
        slope = linear.copy()
        np.add.at(slope.T, first, (curved*x[other]).T)
        np.add.at(slope.T, other, (curved*x[first]).T)
        slope = np.concatenate((slope, np.diag(prior)))[:, free]
        square, down = slope.T @ slope, slope.T @ now
        step = np.linalg.solve(square + damping*np.diag(np.diag(square)), down)
        moved = x.copy()
        moved[free] += step
        tried = terms(moved)
        if tried @ tried <= now @ now:
            gain, x, now, damping = now @ now - tried @ tried, moved, tried, max(damping/10, 1e-9)
            if gain < 1e-7 and damping < 1e-3:
                break
        else:
            damping *= 10
            if damping > 1e9:
                break
    return now @ now, x


rng = np.random.default_rng(SEED)
chosen = [name for name in ("omegam", "As_1e9", "ns", "H0", "omegab", "roman_A1_1", "roman_B1_1") if name in names]
rise, best = np.empty((NUMBER, len(chosen))), np.empty((NUMBER, count))
for k in range(NUMBER):
    noise = rng.normal(size=len(small))
    center = np.where(np.isfinite(width), rng.normal(size=count)*np.where(np.isfinite(width), width/error, 0.0), 0.0)
    least, best[k] = fit(noise, center, np.zeros(count), np.arange(count))
    for j, name in enumerate(chosen):
        at = names.index(name)
        held = best[k].copy()
        held[at] = 0.0
        rise[k, j] = min(fit(noise, center, begin, np.delete(np.arange(count), at))[0]
                         for begin in (held, np.zeros(count))) - least
print(f"{NUMBER} realizations; the lowest rise {rise.min():.1e} (below 0, a fit found another minimum)")
print("| Parameter | The interval of the profile holds the truth | Of the Fisher error | Best fit's mean offset "
      "(error) | Its scatter (error) |\n|---|---|---|---|---|")
for j, name in enumerate(chosen):
    x = best[:, names.index(name)]
    inside, plain = np.mean(rise[:, j] <= 1), np.mean(np.abs(x) <= 1)
    print(f"| {name} | {inside:.3f} ± {np.sqrt(inside*(1 - inside)/NUMBER):.3f} | {plain:.3f} | {x.mean():+.3f} | "
          f"{x.std():.3f} |")
sys.stdout.flush()
os._exit(0)
