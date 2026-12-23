"""The provider's options beyond the challenge's settings, and the lens bins' photo-z stretch.

1. `likelihood_tables` with `w` and `wa`: w = -1 and wa = 0 give the default's tables bit for bit; at w = -0.9 and wa =
   0.5, the comoving distances against the direct integral of 1/H within 2e-4, and the linear power's growth changed.
2. `nonlinear`: another halofit version of CAMB's changes the nonlinear power alone; "euclidemu2" (skipped without the
   package), the boost 1 at the largest scales and the halofit tables kept at z >= 10.
3. The stretch `<prefix>STRETCH_L<i>`: 1 gives the default's vector bit for bit; 1.1 keeps each bin's mean redshift and
   widens its n(z) by 1.1 (the shifts zero), and leaves cosmic shear unchanged, bit for bit; a stretch of 0 is refused.

Usage: python tables_options.py   (the inputs' folder in PYCOSMOLIKE_DATA; about 30 seconds)
"""
import json
import os

import numpy as np

from pycosmolike import Config, Model
from pycosmolike.cosmology.camb_run import likelihood_tables

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
NBIN = 8
NSHEAR = 1080  # DC1's entries of cosmic shear, first in the vector.
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


point = dict(json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json"))), mnu=0.0)
base = likelihood_tables(point)

# 1.
same = likelihood_tables(dict(point, w=-1.0, wa=0.0))
check("w = -1 and wa = 0: the default's tables, bit for bit", all(np.array_equal(base[k], same[k]) for k in base))
w0, wa = -0.9, 0.5
dark = likelihood_tables(dict(point, w=w0, wa=wa))
z = np.linspace(0.0, 3.0, 30001)
radiation = 4.15e-5/(point["H0"]/100.0)**2  # Photons and three massless neutrinos.
matter = point["omegam"]
energy = (1 - matter - radiation)*(1 + z)**(3*(1 + w0 + wa))*np.exp(-3*wa*z/(1 + z))
inverse = 1.0/np.sqrt(matter*(1 + z)**3 + radiation*(1 + z)**4 + energy)
distance = 2997.92458*np.concatenate(([0.0], np.cumsum(0.5*(inverse[1:] + inverse[:-1])*np.diff(z))))
nodes = (dark["z_1D"] > 0.1) & (dark["z_1D"] < 3.0)
off = np.max(np.abs(dark["chi"][nodes]/np.interp(dark["z_1D"][nodes], z, distance) - 1))
print(f"distances at w = {w0}, wa = {wa}: within {off:.2g} of the direct integral", flush=True)
check("the distances follow w and wa", off < 2e-4 and np.max(np.abs(dark["chi"][nodes]/base["chi"][nodes] - 1)) > 0.01)
check("the growth follows them", np.max(np.abs(dark["G"]/base["G"] - 1)) > 0.01)

# 2.
mead = likelihood_tables(point, nonlinear="mead2020")
check("another halofit version changes the nonlinear power alone",
      all(np.array_equal(base[k], mead[k]) for k in base if k != "lnP_nonlinear")
      and not np.array_equal(base["lnP_nonlinear"], mead["lnP_nonlinear"]))
try:
    inside_range = dict(point, As_1e9=2.1)  # The emulator takes A_s from 1.7e-9 to 2.5e-9.
    emulated = likelihood_tables(inside_range, nonlinear="euclidemu2")
except ImportError as error:
    print(f"euclidemu2: skipped ({error})", flush=True)
else:
    base = likelihood_tables(inside_range)
    shape = (len(base["z_2D"]), len(base["log10k_2D"]))
    boost = (emulated["lnP_nonlinear"] - emulated["lnP_linear"]).reshape(shape, order="F")
    halofit = (base["lnP_nonlinear"] - base["lnP_linear"]).reshape(shape, order="F")
    low = base["z_2D"] < 10.0
    large = 10.0**base["log10k_2D"] < 8.73e-3
    inside = (base["log10k_2D"] > -1.5) & (base["log10k_2D"] < 0.8)
    near = base["z_2D"] < 2.0
    apart = np.max(np.abs(boost - halofit)[np.ix_(near, inside)])
    print(f"euclidemu2 against halofit at z < 2 and k = 0.03 to 6 h/Mpc: at most {apart:.3f} in ln P", flush=True)
    check("euclidemu2: a boost of 1 at the largest scales", np.max(np.abs(boost[np.ix_(low, large)])) < 1e-12)
    check("euclidemu2: the halofit tables from z = 10", np.array_equal(boost[~low], halofit[~low]))
    check("euclidemu2 near halofit where both apply", 0.001 < apart < 0.15)

# 3.
base = likelihood_tables(point)
model = Model.from_config(Config.roman_real(os.path.join(DATA, "dc1_real")))


def vector(**changes):
    model.update(dict(point, **changes), base)
    return np.array(model.compute_data_vector())


default = vector()
ones = {f"roman_STRETCH_L{i+1}": 1.0 for i in range(NBIN)}
check("a stretch of 1: the default's vector, bit for bit", np.array_equal(vector(**ones), default))
wide = {name: 1.1 for name in ones}
stretched = vector(**wide)
check("a stretch of 1.1: cosmic shear unchanged, the lens probes changed",
      np.array_equal(stretched[:NSHEAR], default[:NSHEAR]) and not np.array_equal(stretched[NSHEAR:], default[NSHEAR:]))
check("back to 1: the default's vector again", np.array_equal(vector(**ones), default))
zero = {f"roman_DZ_S{i+1}": 0.0 for i in range(NBIN)}
grid = np.linspace(0.0, 4.0, 8001)
moments = []
for changes in (zero, dict(zero, **wide)):
    vector(**changes)
    n = np.array([[model.lenses.nz(x, i) for x in grid] for i in range(NBIN)])
    mean = n @ grid/n.sum(axis=1)
    moments.append((mean, np.sqrt(np.array([row @ (grid - m)**2 for row, m in zip(n, mean)])/n.sum(axis=1))))
inner = slice(0, NBIN - 1)  # The last bin's stretched tail passes the table's edge.
print("widths, 1.1 over 1:", np.round(moments[1][1]/moments[0][1], 3), flush=True)
check("the stretch keeps the mean redshift and widens n(z) by 1.1",
      np.max(np.abs(moments[1][0] - moments[0][0])[inner]) < 2e-3
      and np.max(np.abs(moments[1][1]/moments[0][1] - 1.1)[inner]) < 0.01)
try:
    vector(roman_STRETCH_L1=0.0)
    check("a stretch of 0 refused", False)
except ValueError:
    check("a stretch of 0 refused", True)
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
