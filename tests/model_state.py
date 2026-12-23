"""Each model with its own state (`pycosmolike.support.state`, the "swap" mode), and the run-mode latch at a new setup
(about 2 minutes; the inputs' folder in PYCOSMOLIKE_DATA).

1. Every name the translation rebinds (a `global` statement in `_translated/`) is a module-level value at import, so
   the state covers it.
2. The default mode: a nonlinear model set up again after a linear one reads the nonlinear spectrum through the
   translation's `Pdelta` (the latch reset at every setup), equal to its own before.
3. The "swap" mode: three models in one process (DC1's real space, nonlinear under "3ab49b0"; the same, linear; and
   nonlinear under "dc1", on its own tables; CAMB's massless tables for the first two), each moved between two points
   while the others run in between, with a covariance of the first computed in the middle (low accuracy, twice, the
   second after the others ran): every vector and both covariances identical, bit for bit, to those of single models
   set up alone in the default mode.
4. Switching costs: `activate` and the next vector, in the two modes (printed).
5. The two modes mixed: a "swap" model at the first point, then a model set up in the default mode and moved to the
   second: once activated, the "swap" model finds the translation's structures (cosmology, nuisance, like, tomo,
   redshift) as it left them (the default-mode setup must not write into its state); then each moved between the two
   points after the other ran, every vector identical, bit for bit, to the single models'.

Usage: python model_state.py   (needs CAMB)
"""
import ast
import json
import os
import pickle
import time

import numpy as np

from pycosmolike import Config, Model, covariance_from_model
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.support import settings, state

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


# 1.
names = state._snapshot()
missing = []
root = os.path.join(os.path.dirname(HERE), "pycosmolike", "_translated")
for folder, _, files in os.walk(root):
    for f in files:
        if f.endswith(".py"):
            path = os.path.join(folder, f)
            module = "pycosmolike._translated." + os.path.relpath(path, root)[:-3].replace(os.sep, ".")
            module = module[:-len(".__init__")] if module.endswith(".__init__") else module
            rebound = {n for node in ast.walk(ast.parse(open(path).read())) if isinstance(node, ast.Global)
                       for n in node.names}
            missing += [f"{module}.{n}" for n in sorted(rebound - set(names.get(module, {})))
                        if (module, n) not in state.KEEP]
print(f"names rebound by the translation and not in the state: {missing}", flush=True)
check("the state covers every name the translation rebinds", not missing)

p1 = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
p2 = {k: (v*1.02 if k.startswith(("roman_B1_", "roman_A1_")) else v + 1e-3 if k.startswith(("roman_M", "roman_DZ_S"))
          else v) for k, v in p1.items()}  # Nuisance parameters moved (as test_references.py's second point).
TABLES = {"3ab49b0": likelihood_tables(dict(p1, mnu=0.0)),  # massless, for the covariance (the halo model's limit)
          "dc1": dict(np.load(os.path.join(DATA, "out", "toggle", "camb_dc1_real_ml_dc1.npz")))}


def config(version, linear=False):
    settings.set_cosmolike_version(version)
    cfg = Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset")
    cfg.cosmology.linear = linear
    settings.set_cosmolike_version("3ab49b0")
    return cfg


CASES = {"nonlinear": ("3ab49b0", False), "linear": ("3ab49b0", True), "dc1": ("dc1", False)}


def vector(model, version, p):
    model.activate()
    model.update(p, TABLES[version])
    return np.array(model.compute_data_vector())


def covariance(model):
    return covariance_from_model(model, p1, TABLES["3ab49b0"], low=True).compute()["total"]


# 2.
from pycosmolike._translated.cosmolike import cosmo3D  # noqa: E402
k = 2997.92458  # 1 h/Mpc in units of H0/c
nonlinear = Model.from_config(config("3ab49b0"))
vector(nonlinear, "3ab49b0", p1)
own = cosmo3D.Pdelta(k, 0.5)
linear = Model.from_config(config("3ab49b0", linear=True))
vector(linear, "3ab49b0", p1)
lin = cosmo3D.Pdelta(k, 0.5)
nonlinear.activate()
again = cosmo3D.Pdelta(k, 0.5)
print(f"Pdelta at 1 h/Mpc, a = 0.5: the linear model's / the nonlinear model's {lin/own:.4f}; the nonlinear model "
      f"set up again / its own before {again/own!r}", flush=True)
check("default mode: the latch reset at a new setup", again == own and lin != own)

# References: single models, default mode, each set up alone and moved p1 -> p2; the covariance of the first at p1.
ref = {}
t = time.time()
for name, (version, lin_) in CASES.items():
    m = Model.from_config(config(version, lin_))
    ref[name] = [vector(m, version, p1), vector(m, version, p2)]
    if name == "nonlinear":
        m.update(p1, TABLES[version])
        ref["covariance"] = covariance(m)
print(f"references: {time.time() - t:.1f} s", flush=True)

# 3.
state.set_mode("swap")
models = {name: Model.from_config(config(version, lin_)) for name, (version, lin_) in CASES.items()}
same = []
for i, p in enumerate((p1, p2)):
    for name, (version, _) in CASES.items():
        same.append((f"{name}, point {i + 1}", np.array_equal(vector(models[name], version, p), ref[name][i])))
    if i == 0:
        models["nonlinear"].activate()
        models["nonlinear"].update(p1, TABLES["3ab49b0"])
        same.append(("covariance, first", np.array_equal(covariance(models["nonlinear"]), ref["covariance"])))
for name, (version, _) in CASES.items():  # Back to the first point, each after the others.
    same.append((f"{name}, point 1 again", np.array_equal(vector(models[name], version, p1), ref[name][0])))
models["nonlinear"].activate()
models["nonlinear"].update(p1, TABLES["3ab49b0"])
same.append(("covariance, after the others ran", np.array_equal(covariance(models["nonlinear"]), ref["covariance"])))
for what, ok in same:
    print(f"  {what}: {'identical' if ok else 'DIFFERENT'}", flush=True)
check("swap mode: every vector and covariance identical to the single models'", all(ok for _, ok in same))

# 4.
for mode in ("setup", "swap"):
    state.set_mode(mode)
    a, b = (Model.from_config(config("3ab49b0", lin_)) for lin_ in (False, True))
    vector(a, "3ab49b0", p1)
    vector(b, "3ab49b0", p1)
    t = time.time()
    vector(a, "3ab49b0", p1)
    print(f"{mode} mode: switching back to a model and its vector, {time.time() - t:.3f} s", flush=True)

# 5.
state.set_mode("swap")
a = Model.from_config(config("3ab49b0"))
first = vector(a, "3ab49b0", p1)


def structures():
    from pycosmolike._translated.cosmolike import structs as st
    return {(name, k): pickle.dumps(v) for name in ("cosmology", "nuisance", "like", "tomo", "redshift")
            for k, v in vars(getattr(st, name)).items()}


left = structures()
state.set_mode("setup")
b = Model.from_config(config("3ab49b0", linear=True))
vector(b, "3ab49b0", p2)
a.activate()
changed = [key for key, v in structures().items() if left.get(key) != v]
print(f"  the swap model's structures after the other's setup: {len(changed)} fields changed "
      f"{changed[:4]}", flush=True)
mixed = [("the swap model's structures, as it left them", not changed),
         ("the swap model, point 1", np.array_equal(first, ref["nonlinear"][0])),
         ("the default-mode model after it, point 1", np.array_equal(vector(b, "3ab49b0", p1), ref["linear"][0])),
         ("the swap model, point 2, after it", np.array_equal(vector(a, "3ab49b0", p2), ref["nonlinear"][1])),
         ("the default-mode model, point 2", np.array_equal(vector(b, "3ab49b0", p2), ref["linear"][1]))]
for what, ok in mixed:
    print(f"  {what}: {'identical' if ok else 'DIFFERENT'}", flush=True)
check("mixed modes: the swap model's structures kept, every vector identical to the single models'",
      all(ok for _, ok in mixed))
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
