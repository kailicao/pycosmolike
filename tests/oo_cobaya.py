"""The Cobaya adapter at the ML point, without a chain: Cobaya's model evaluated once, its log-likelihood against
-chi^2/2 of the new classes on the same tables (bit for bit), and, with CAMB, through Cobaya's CAMB.

Usage: python oo_cobaya.py [camb]
  tables: a theory component serves the saved CAMB tables of the ML point (build/camb_dc1_real_ml.npz), and the
          log-likelihood must equal -chi^2/2 of Model and Likelihood on those tables, bit for bit;
  camb:   Cobaya's CAMB theory with the data challenge's settings (tests/camb_inputs.py's), the log-likelihood
          compared with the tables' (CAMB called through Cobaya's interpolators, so not bit for bit).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import driver  # noqa: E402
from cobaya.model import get_model  # noqa: E402
from cobaya.theory import Theory  # noqa: E402

B = driver.BUILD
DATASET = os.path.join(B, "dc1_real", "dc1.dataset")
TABLES = os.path.join(B, "camb_dc1_real_ml.npz")
PARAMS = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
COSMO = ("omegam", "omegab", "H0", "ns", "As_1e9", "mnu", "tau")


class SavedTables(Theory):
    """A theory component serving saved tables as `pycosmolike_tables`."""

    path: str = TABLES

    def initialize(self):
        self.tables = dict(np.load(self.path))

    def get_can_provide(self):
        return ["pycosmolike_tables"]

    def calculate(self, state, want_derived=True, **params_values_dict):
        state["pycosmolike_tables"] = self.tables


def nuisance():
    return {k: v for k, v in PARAMS.items() if k.startswith("roman_")}


def run_tables():
    info = {"likelihood": {"pycosmolike": {"class": "pycosmolike.cobaya.CosmolikeLikelihood",
                                           "config": DATASET, "cosmology_tables": "tables",
                                           "input_params": list(nuisance())}},
            "theory": {"saved": {"external": SavedTables, "input_params": ["tables_point"]}},
            "params": dict(nuisance(), tables_point=0.0)}  # The tables' component needs a parameter (fixed).
    model = get_model(info)
    logl = model.loglikes({})[0][0]
    like = model.likelihood["pycosmolike"]
    chi2 = like.like.chi2(like.theory_vector)
    print(f"tables: Cobaya loglike {logl!r}; -chi2/2 {-0.5*chi2!r}; chi2 {chi2!r}; "
          f"{'IDENTICAL' if logl == -0.5*chi2 else 'DIFFERENT'}")
    from pycosmolike.config import Config
    from pycosmolike.likelihood import Likelihood
    from pycosmolike.model import Model
    cfg = Config.from_dataset(os.path.dirname(DATASET), os.path.basename(DATASET))
    m = Model.from_config(cfg)
    lk = Likelihood.from_config(cfg, m.layout)
    lk.apply()
    m.update(PARAMS, dict(np.load(TABLES)))
    ref = lk.chi2(m.compute_data_vector(lk.mask))
    print(f"tables: Model and Likelihood directly: chi2 {ref!r}; "
          f"{'IDENTICAL' if ref == chi2 else 'DIFFERENT'} to the adapter's")
    return logl


def run_camb(logl_tables):
    c = {k: PARAMS[k] for k in COSMO if k in PARAMS}
    h = c["H0"]/100.0
    mnu = c.get("mnu", 0.06)
    ombh2 = c["omegab"]*h**2
    omch2 = (c["omegam"] - c["omegab"])*h**2 - (mnu*(3.046/3)**0.75)/94.0708
    camb_args = dict(halofit_version="takahashi", AccuracyBoost=1.1, lens_potential_accuracy=1.0,
                     num_massive_neutrinos=1, nnu=3.046, dark_energy_model="ppf",
                     accurate_massive_neutrino_transfers=False, k_per_logint=20, kmax=5.0)
    params = dict(nuisance(), H0=c["H0"], ombh2=ombh2, omch2=omch2, mnu=mnu, tau=c.get("tau", 0.0697186),
                  As=1e-9*c["As_1e9"], ns=c["ns"], omk=0.0, w=-1.0, wa=0.0)
    info = {"likelihood": {"pycosmolike": {"class": "pycosmolike.cobaya.CosmolikeLikelihood",
                                           "config": DATASET, "input_params": list(nuisance())}},
            "theory": {"camb": {"extra_args": camb_args}},
            "params": dict(params, omegam=None, omegab=None, omnuh2=None)}
    model = get_model(info)
    logl = model.loglikes({k: v for k, v in params.items()})[0][0]
    print(f"camb: Cobaya loglike {logl!r} against the saved tables' {logl_tables!r} "
          f"(difference {logl-logl_tables:.3e})")


if __name__ == "__main__":
    lt = run_tables()
    if len(sys.argv) > 1 and sys.argv[1] == "camb":
        run_camb(lt)
    sys.stdout.flush()
    os._exit(0)
