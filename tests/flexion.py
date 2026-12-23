"""The flexion's spectra and signal-to-noise ratio (`pycosmolike.flexion`, a prototype), at DC1's assumed truth
(about 1 minute; the inputs' folder in PYCOSMOLIKE_DATA).

1. The convergence's spectra against the Fourier-space data vector's shear spectra without alignments or calibration.
2. One source bin: the ratios in closed form, with no noise (the number of modes) and with one.
3. Several bins: the shear spectra's ratio is the shear field's information, (1/2) tr (C^-1 S)^2 per mode; so is the
   flexion's; the two fields together hold at least as much as either, and nearly without noise no more.
4. The noise's units by hand; what is not covered refused.

Usage: python flexion.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != HERE]  # This file has the module's name.

from pycosmolike import Config, Model  # noqa: E402
from pycosmolike.cosmology.camb_run import likelihood_tables  # noqa: E402
from pycosmolike.covariance.covariance import noise_powers  # noqa: E402
from pycosmolike.flexion import convergence_spectra, flexion_noise, signal_to_noise  # noqa: E402

DATA = os.environ["PYCOSMOLIKE_DATA"]
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


# 1.
with open(os.path.join(HERE, "params", "dc1_fourier_assumed_truth.json")) as f:
    point = json.load(f)
point.update({name: 0.0 for name in point if "_A1_" in name or name.startswith("roman_M")})
model = Model.from_config(Config.from_dataset(os.path.join(DATA, "fourier", "dc1_fourier"), "dc1.dataset",
                                              layout={"ggl_exclude": [[7, 0], [7, 1]], "fourier_bands": "centers"}))
model.update(point, likelihood_tables(point, kmax=20.0, space="fourier"))
vector = np.array(model.compute_data_vector())
centers = model.layout.ell
nband, nsource = len(centers), 8
kappa = convergence_spectra(model, centers)
spin = (centers - 1)*centers*(centers + 1)*(centers + 2)/(centers + 0.5)**4
pairs = [(i, j) for i in range(nsource) for j in range(i, nsource)]
own = np.concatenate([kappa[:, i, j]*spin for i, j in pairs])
theirs = vector[:len(pairs)*nband]
taken = theirs != 0  # The vector stops the shear at its highest multipole.
off = np.max(np.abs(own[taken]/theirs[taken] - 1))
check(f"the convergence's spectra against the vector's shear spectra, {taken.sum()} entries: within {off:.1e}",
      off < 3e-3)

# 2.
ell = np.geomspace(100, 20000, 60)
shape = 1e-9*(ell/1000)**-1.2
one = shape[:, None, None]
area = 18.0
tiny = np.array([1e-22])
quiet = signal_to_noise(one, ell, tiny, tiny*1e6, area)
f_sky = area*(np.pi/180)**2/(4*np.pi)
modes = f_sky*((ell[-1]**2 + ell[-1]) - (ell[0]**2 + ell[0]))
check("without noise, the root of half the modes", all(abs(quiet[name]/np.sqrt(modes/2) - 1) < 1e-6
                                                       for name in ("shear", "shear_flexion", "flexion")))
noise = flexion_noise(0.03, np.array([10.0]))
fine = np.geomspace(ell[0], ell[-1], 400001)
signal = fine**2*1e-9*(fine/1000)**-1.2
by_hand = np.sqrt(np.trapezoid((2*fine + 1)*f_sky/2*(signal/(signal + noise[0]))**2, fine))
check("with noise, the integral by hand",
      abs(signal_to_noise(one, ell, tiny, noise, area)["flexion"]/by_hand - 1) < 1e-5)

# 3.
grid = np.geomspace(100, 10000, 40)
bins = convergence_spectra(model, grid)
density = np.full(nsource, 41.3/nsource)
shear_noise = noise_powers([1.0], density, np.full(nsource, 0.26))[1:]
loud = np.full(nsource, 1e30)
ratios = signal_to_noise(bins, grid, shear_noise, flexion_noise(0.03, density), area)
print("  signal-to-noise, " + ", ".join(f"{name} {value:.1f}" for name, value in ratios.items()))
check("the shear spectra hold the shear field's information",
      abs(signal_to_noise(bins, grid, shear_noise, loud, area)["both"]/ratios["shear"] - 1) < 1e-8)
check("the flexion spectra hold the flexion field's",
      abs(signal_to_noise(bins, grid, loud, flexion_noise(0.03, density), area)["both"]/ratios["flexion"] - 1) < 1e-8)
check("the two fields hold at least as much as either", ratios["both"] >= max(ratios["shear"], ratios["flexion"]))
faint = np.full(nsource, 1e-16)
clean = signal_to_noise(bins[:, 5:6, 5:6], grid, faint[:1], faint[:1]*1e6, area)
check("nearly without noise, the two fields hold no more than one", abs(clean["both"]/clean["shear"] - 1) < 1e-3)
twice = signal_to_noise(bins, grid, shear_noise, flexion_noise(0.03, density), 2*area)
check("the ratio grows as the root of the area",
      all(abs(twice[name]/ratios[name] - np.sqrt(2)) < 1e-12 for name in ratios))

# 4.
arcsec = np.pi/648000
check("the noise by hand", abs(noise[0]/((0.03/arcsec)**2/(10*(10800/np.pi)**2)) - 1) < 1e-14)
for what, call in (("a multipole beyond those given", lambda: signal_to_noise(one, ell, tiny, noise, area, lmax=1e5)),
                   ("a density of 0", lambda: flexion_noise(0.03, np.zeros(1)))):
    try:
        call()
        check(f"{what} refused", False)
    except ValueError:
        check(f"{what} refused", True)
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
