"""The super-sample part's choices `tidal` and `long_mode`, at low accuracy on DC1's real-space survey, massless
neutrinos.

  1. The default is the covariance without the choices, bit for bit, and either choice leaves the Gaussian and the
     connected parts bit for bit.
  2. The factors: under "tidal" the shells' weights stay, and the shells' change is the tidal response alone, against
     the operators times (8/7 - dln P/dln k) P/6 made here from the power by itself; under "long_mode" the shells stay.
  3. The long mode's variance: "full_sky" against P(1/(2 chi))/(area chi^2); "flat_sky" against the disk's integral
     by a fine quadrature of a power law; and on a small area, where the sky's curvature does not matter, the flat
     disk against the cap's own sum.
  4. A covariance moved from one choice to another reuses no table of the first.

Usage: python cov_super_sample.py   (the inputs' folder in PYCOSMOLIKE_DATA; about 2 minutes on 1 thread)
"""
import json
import os
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import j1

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Model
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.covariance.covariance import cap_mask, flat_sky_modes, long_mode_variance
from pycosmolike.forecast import covariance_from_model

fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


with open(os.path.join(HERE, "params", "dc1_real_ml.json")) as file:
    point = dict(json.load(file), mnu=0.0)
tables = likelihood_tables(point)
model = Model.from_config(Config.from_dataset(os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real"), "dc1.dataset"))
model.update(point, tables)


def covariance(**choices):
    return covariance_from_model(model, point, tables, low=True, choices=choices)


plain_cov = covariance()
plain = plain_cov.compute()
tidal_cov = covariance(tidal="tree_level")
tidal = tidal_cov.compute()
forms = {form: covariance(long_mode=form).compute() for form in ("flat_sky", "full_sky")}
again = covariance(tidal=None, long_mode="footprint").compute()
size = np.sqrt(np.diag(plain["total"]))

# 1.
check("the default, bit for bit", all(np.array_equal(plain[p], again[p]) for p in ("gaussian", "ssc", "cng", "total")))
for name, result in {"tidal": tidal, **forms}.items():
    change = np.max(np.abs(result["total"] - plain["total"])/np.outer(size, size))
    ratio = np.median(np.diag(result["ssc"])/np.diag(plain["ssc"]))
    check(f"{name}: the other parts bit for bit; the total moves by {change:.3g}, the super-sample diagonal by a "
          f"factor {ratio:.3f}", change > 1e-4 and np.linalg.eigvalsh(result["total"]/np.outer(size, size))[0] > 0
          and all(np.array_equal(result[p], plain[p]) for p in ("gaussian", "cng")))

# 2.
check("tidal: the weights stay", np.array_equal(tidal["ssc_weight"], plain["ssc_weight"]))
check("the long mode's form: the shells stay", all(np.array_equal(r["ssc_shell"], plain["ssc_shell"])
                                                   for r in forms.values()))
geometry, coarse = plain["geometry"], np.asarray(plain["coarse_ell"])
tidal_cov.compute()  # Its point, the one the bindings read.
ns = tidal_cov._covariance_bindings()
node = geometry.shape[1]//3
modes = coarse + 0.5
power = ns.covariance_power(a=float(geometry[0, node]), k=modes/geometry[2, node], linear=False)
tables_of = tidal_cov._operators["matter"]
weights = tidal_cov._operators["compressed"].reshape(len(tables_of["tidal"]), -1)
by_hand = weights @ ((8/7 - np.gradient(np.log(power), np.log(modes)))*power/6)
check("the tidal table against the response made here",
      np.max(np.abs(tables_of["tidal"][:, node] - by_hand)) < 1e-12*np.max(np.abs(by_hand)))
rows = np.asarray(plain["rows"])
change = (tidal["ssc_shell"] - plain["ssc_shell"]).reshape(len(rows), -1, geometry.shape[1])
nbin = change.shape[1]
shear = [i for i, row in enumerate(rows) if row[0] < 2]
window = plain["ssc_shell"].reshape(change.shape)[shear, :, node]
expected = tables_of["tidal"].reshape(4, nbin, -1)[rows[shear, 0], :, node]
response = tidal_cov._operators["matter"]["response"].reshape(4, nbin, -1)[rows[shear, 0], :, node]
check("cosmic shear's shells: the tidal response in proportion to the density's",
      np.allclose(change[shear][:, :, node]*response, window*expected, rtol=0,
                  atol=1e-10*np.max(np.abs(window*expected))))
# Each probe's change is its two windows times the tidal table, a galaxy's window its bias among them and the survey
# mean, whose signal varies with the angle, without a part: at every shell one number per row times the table. A
# lens-source row's number is the root of its two auto rows', read at the shell where the row changes the most.
tidal_table = tables_of["tidal"].reshape(4, nbin, -1)[rows[:, 0]]
windows = np.sum(change*tidal_table, axis=1)/np.sum(tidal_table**2, axis=1)
left = np.abs(change - windows[:, None]*tidal_table).max(axis=(1, 2))/np.abs(plain["ssc_shell"]).reshape(
    len(rows), -1).max(axis=1)
moved = np.abs(change).max(axis=(1, 2))/np.abs(plain["ssc_shell"]).reshape(len(rows), -1).max(axis=1)
check(f"every probe's shells: its windows times the tidal table, within {left.max():.1e} (changes from "
      f"{moved.min():.2f})", left.max() < 1e-9 and moved.min() > 1e-3)
auto = {row[1]: windows[i] for i, row in enumerate(rows) if row[0] in (0, 3) and row[1] == row[2]}
peaks = [(i, int(np.argmax(np.abs(change[i]).max(axis=0)))) for i in np.flatnonzero(rows[:, 0] == 2)]
crossed = np.array([(windows[i, k]**2, auto[rows[i, 1]][k]*auto[rows[i, 2]][k]) for i, k in peaks])
check(f"galaxy-galaxy lensing's {len(crossed)} rows: the product of the lens's and the source's windows",
      np.allclose(crossed[:, 0], crossed[:, 1], rtol=1e-9) and crossed.min() > 0)

# 3.
area = plain_cov.settings["area_deg2"]*(np.pi/180)**2
chi = geometry[2]
half = np.array([ns.covariance_power(a=float(a), k=np.array([0.5/x]), linear=True)[0]
                 for a, x in zip(geometry[0], chi)])
check("full_sky: P(1/(2 chi))/(area chi^2)",
      np.allclose(forms["full_sky"]["ssc_weight"], geometry[3]*half/(area*chi**2), rtol=1e-12))


def disk(area_sr, index):
    t = np.sqrt(area_sr/np.pi)
    f = lambda ell: ell/(2*np.pi)*(1 + ell/30.0)**index*(2*j1(ell*t)/(ell*t))**2
    return quad(f, 0, 200/t, limit=2000, epsabs=0, epsrel=1e-9)[0]


ell = np.arange(20001) + 0.5
fine = flat_sky_modes(len(ell))
for area_sr in (area, 0.01):
    flat = long_mode_variance("flat_sky", area_sr, np.ones(1), ((1 + ell/30.0)**-1.5)[None, :],
                              ((1 + fine/30.0)**-1.5)[None, :])[0]
    exact = disk(area_sr, -1.5)
    off = abs(flat/exact - 1)
    check(f"flat_sky, {area_sr:.3g} sr: the disk's integral within {off:.1e}", off < 2e-3)
small = 0.01
cap = (2*ell) @ (cap_mask(small, 20000)*(1 + ell/30.0)**-1.5)/small**2
flat = long_mode_variance("flat_sky", small, np.ones(1), ((1 + ell/30.0)**-1.5)[None, :],
                          ((1 + fine/30.0)**-1.5)[None, :])[0]
check(f"a cap of {small} sr against the flat disk: {abs(flat/cap - 1):.1e}", abs(flat/cap - 1) < 3e-3)

# The real power on shells near and far: against a finer rule of its own.
t = np.sqrt(area/np.pi)
grid = (np.arange(400000) + 0.5)/2000  # To l = 200, where the disk's window has fallen to 1e-5.
weight = grid/(2*np.pi)*(2*j1(grid*t)/(grid*t))**2/2000
shells = [int(np.argmin(np.abs(1/geometry[0] - 1 - z))) for z in (0.002, 0.01, 0.1, 1.0)]
exact = np.array([weight @ ns.covariance_power(a=float(geometry[0, n]), k=grid/chi[n], linear=True) for n in shells])
off = forms["flat_sky"]["ssc_weight"][shells]/(geometry[3, shells]*exact/chi[shells]**2) - 1
check(f"flat_sky on DC1's power, z = 0.002 to 1: within {np.abs(off).max():.1e}", np.abs(off).max() < 3e-3)

# 4.
plain_cov.settings["tidal"] = "tree_level"
check("a moved choice: the new tables", np.array_equal(plain_cov.compute()["ssc"], tidal["ssc"]))
plain_cov.settings["tidal"] = False
plain_cov._operators.clear()
try:
    plain_cov.compute()
    check("an unknown tidal setting refused", False)
except ValueError as error:
    check("an unknown tidal setting refused", "tidal" in str(error))
try:
    covariance(long_mode="cap")
    check("an unknown form refused", False)
except ValueError as error:
    check("an unknown form refused", "long_mode" in str(error))

print("FAIL: " + str(fails) if fails else "PASS", flush=True)
sys.stdout.flush()
os._exit(1 if fails else 0)
