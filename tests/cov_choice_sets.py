"""The covariance's choices `response`, `connected`, and `super_sample`, and the named sets of choices, at low accuracy.

  1. `response` "tree_level": the Gaussian and connected parts bit for bit; the shells' matter response against the
     operators times (47/21 - (1/3) dln P/dln k) P made here from the power by itself; "tree_level_today" the same
     with the slope of today's power. `survey_mean` "local": the shear entries bit for bit, and a clustering shell
     against the operators times (R - 2 b) P.
  2. `connected` "none": the connected part zero, the others bit for bit.
  3. `super_sample` "response_held": at the first point, the covariance without the choice, bit for bit; at a second,
     the first's responses with the second's weights, and the other parts the second's own; a point on other
     shells refused.
  4. The set "cosmolike", with the tables of the covariance's own CAMB run: `covariance_from_forecast` at DC1's survey.
  5. The set "cosmocov" at the inputs inferred for the challenge's two covariance files (docs/checks/covariance.md):
     the medians of the diagonals' ratios to the files, the Gaussian and the non-Gaussian columns apart.
  6. An unknown set, and an unknown value, refused.

Usage: python cov_choice_sets.py [files]   (the inputs' folder in PYCOSMOLIKE_DATA; about 2 minutes on 4 threads;
"files" adds item 5, which reads the challenge's covariance files)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Model, covariance_from_forecast, roman_dc1_settings
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.fisher import read_covariance
from pycosmolike.forecast import DC1_SURVEY, covariance_at, covariance_from_model

DATA = os.environ["PYCOSMOLIKE_DATA"]
PARTS = ("gaussian", "ssc", "cng", "total")
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


with open(os.path.join(HERE, "params", "dc1_real_ml.json")) as file:
    point = dict(json.load(file), mnu=0.0)
tables = likelihood_tables(point)
real = Model.from_config(Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset"))
real.update(point, tables)


def covariance(choices, model=real, at=point, given=tables, **more):
    return covariance_from_model(model, at, given, low=True, choices=choices, **more)


plain = covariance({}).compute()
tree_cov = covariance({"response": "tree_level"})
tree = tree_cov.compute()

# 1.
check("tree_level: the other parts bit for bit", all(np.array_equal(plain[p], tree[p]) for p in ("gaussian", "cng")))
geometry, coarse = plain["geometry"], np.asarray(plain["coarse_ell"])
ns = tree_cov._covariance_bindings()
modes = coarse + 0.5
entry = 5*15 + 7  # A shear entry, xi+ of two source bins: no survey mean to subtract.
for node in (geometry.shape[1]//5, geometry.shape[1]//3):
    a, distance = float(geometry[0, node]), float(geometry[2, node])
    ln_p = np.log(ns.covariance_power(a=a, k=modes/distance, linear=False))
    power = np.exp(ln_p)
    ratio = tree_cov._operators["compressed"].reshape(4, 15, -1)[plain["rows"][5, 0], 7]
    halves = [ratio @ (((47/21 - np.gradient(ln_p, np.log(modes))/3)*power)), tree["ssc_shell"][entry, node],
              plain["ssc_shell"][entry, node]]
    window = np.prod(tree_cov.windows[plain["rows"][5, 1:], node])/distance**2
    check(f"tree_level: a shell's response made here, {halves[1]/(halves[0]*window) - 1:.1e}; the halo model's over "
          f"it {halves[2]/halves[1]:.3f}", abs(halves[1]/(halves[0]*window) - 1) < 1e-10)

local = covariance({"response": "tree_level_today", "survey_mean": "local"}).compute()
shear = np.repeat(plain["rows"][:, 0] < 2, 15)
today = covariance({"response": "tree_level_today"}).compute()
check("survey_mean local: the shear entries bit for bit", np.array_equal(local["ssc"][np.ix_(shear, shear)],
                                                                         today["ssc"][np.ix_(shear, shear)]))
row = int(np.flatnonzero((plain["rows"] == (3, 2, 2)).all(axis=1))[0])  # w of the third lens bin.
node = int(np.argmax(np.abs(local["ssc_shell"][row*15 + 7])))
a, distance = float(geometry[0, node]), float(geometry[2, node])
power = ns.covariance_power(a=a, k=modes/distance, linear=False)
ln_today = np.log(ns.covariance_power(a=0.9999, k=modes/distance, linear=False))
operator = tree_cov._operators["compressed"].reshape(4, 15, -1)[3, 7]
made = operator @ ((47/21 - np.gradient(ln_today, np.log(modes))/3 - 2*point["roman_B1_3"])*power)
made *= tree_cov.windows[2, node]**2/distance**2
ratio = local["ssc_shell"][row*15 + 7, node]/made
check(f"today's slope and the local mean: a clustering shell made here, {ratio - 1:.1e}", abs(ratio - 1) < 1e-10)

# 2.
none = covariance({"connected": "none"}).compute()
check("connected none: zero, the others bit for bit", not none["cng"].any()
      and all(np.array_equal(none[p], plain[p]) for p in ("gaussian", "ssc")))

# 3.
moved = dict(point, omegam=point["omegam"] + 0.01)
moved_tables = likelihood_tables(moved)
held_cov = covariance({"super_sample": "response_held"})
first = held_cov.compute()
check("response_held: the first point's covariance, bit for bit",
      all(np.array_equal(first[p], plain[p]) for p in PARTS))
second = covariance_at(held_cov, moved, moved_tables).compute()
direct = covariance({}, at=moved, given=moved_tables).compute()
check("at a second point, its own weights and other parts", all(np.array_equal(second[p], direct[p])
                                                              for p in ("gaussian", "cng", "ssc_weight")))
made = (first["ssc_shell"]*direct["ssc_weight"]) @ first["ssc_shell"].T
size = np.sqrt(np.outer(np.diag(made), np.diag(made)))
shares = [np.median(np.diag(m["ssc"])/np.diag(plain["ssc"])) - 1 for m in (second, direct)]
check(f"and the first's responses; the super-sample diagonal moves by {shares[0]:+.3f}, by {shares[1]:+.3f} with the "
      "response following", np.max(np.abs(second["ssc"] - made)/size) < 1e-12 and abs(shares[0] - shares[1]) > 1e-3)
held_cov.held_shell["a"] = held_cov.held_shell["a"]*0.999
try:
    held_cov.compute()
    check("a point on other shells refused", False)
except ValueError as error:
    check("a point on other shells refused", "response_held" in str(error))

# 4.
bare = {k: v for k, v in point.items() if not k.startswith("roman_") or "_B1_" in k}  # The forecast has no shifts.
own = covariance({"set": "cosmolike", "tables": "forecast"}, at=bare).compute()
runner = covariance_from_forecast(roman_dc1_settings(bare, low=True), DATA).compute()
worst = max(np.max(np.abs(own[p] - runner[p])/np.outer(*[np.sqrt(np.diag(runner["total"]))]*2)) for p in PARTS)
check(f"the set cosmolike: covariance_from_forecast's, within {worst:.1e} of sqrt(C_ii C_jj)", worst < 1e-10)

# 5.
if sys.argv[1:] == ["files"]:
    planck = {"omegam": 0.3156, "omegab": 0.0491685, "H0": 67.27, "ns": 0.9645, "As_1e9": 2.1274944911, "mnu": 0.0}
    for space, bias, noise, folder in (("real", 1.3, 0.26, "dc1_real"),
                                       ("fourier", 1.4, 0.39441348451/np.sqrt(2), "fourier/dc1_fourier")):
        layout = {} if space == "real" else {"layout": {"ggl_exclude": [[7, 0], [7, 1]]}}
        model = Model.from_config(Config.from_dataset(os.path.join(DATA, folder), "dc1.dataset", **layout))
        at = dict(planck, **{f"roman_B1_{i + 1}": bias + 0.1*i for i in range(8)})
        given = likelihood_tables(at, kmax=5.0 if space == "real" else 20.0, space=space)
        model.update(at, given)
        survey = dict(DC1_SURVEY, sigma_e_component=[noise]*8)
        result = covariance("cosmocov", model, at, given, survey=survey).compute()
        there = read_covariance(os.path.join(DATA, folder, "cov_dc1"), n=len(result["total"]))
        keep = np.loadtxt(os.path.join(DATA, folder, "dc1.mask"))[:, 1] > 0.5
        for probe, name in enumerate(("xi+", "xi-", "gt", "w") if space == "real" else ("ss", None, "gs", "gg")):
            if name is None:
                continue
            pick = np.repeat(result["rows"][:, 0] == probe, 15) & keep
            cells = []
            for mine, column in (("gaussian", "gaussian"), ("ssc", "non_gaussian")):
                ratio = (np.diag(there[column])/np.diag(result[mine]))[pick]
                cells.append(np.percentile(ratio, (10, 50, 90)))
            print(f"  {space} {name}: file over package, 10%, 50%, 90%: Gaussian "
                  f"{np.round(cells[0], 3)}, non-Gaussian {np.round(cells[1], 3)}")
            check(f"{space} {name}: the Gaussian column within 5% at the median", abs(cells[0][1] - 1) < 0.05)
            factor = 0.587 if space == "fourier" else 1.0  # The Fourier file's one factor (docs/checks/covariance.md).
            check(f"{space} {name}: the non-Gaussian column within 15% at the median, over {factor}",
                  abs(cells[1][1]/factor - 1) < 0.15)

# 6.
for wrong in ("nothing", {"response": "one_loop"}, {"set": "cosmocov", "conected": "none"}):
    try:
        covariance(wrong)
        check(f"{wrong} refused", False)
    except ValueError:
        check(f"{wrong} refused", True)
print("PASS" if not fails else f"FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
