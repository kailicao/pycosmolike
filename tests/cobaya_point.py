"""The Cobaya adapter at the ML point, without a chain: Cobaya's model evaluated once, its log-likelihood against
-chi^2/2 of the classes on the same tables (bit for bit), and, with CAMB, through Cobaya's CAMB.

Usage: python cobaya_point.py [camb]
  tables: a theory component serves the saved CAMB tables of the ML point (build/camb_dc1_real_ml.npz), and the
          log-likelihood must equal -chi^2/2 of Model and Likelihood on those tables, bit for bit;
  camb:   Cobaya's CAMB theory parameterized as the challenge's EXAMPLE_MCMC.yaml, without k_per_logint (as
          tests/camb_inputs.py's CAMB run ends up) the chi^2 within CAMB_TOLERANCE of the tables', and with the
          challenge's k_per_logint 20 (the Roman likelihood's setting) its difference reported.
Prints PASS or FAILED; exit status 1 on a failure.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from cobaya.model import get_model  # noqa: E402
from cobaya.theory import Theory  # noqa: E402

B = os.environ["PYCOSMOLIKE_DATA"]
DATASET = os.path.join(B, "dc1_real", "dc1.dataset")
TABLES = os.path.join(B, "camb_dc1_real_ml.npz")
PARAMS = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
# Cobaya's CAMB without k_per_logint against the saved tables: the largest |Delta chi^2| allowed. The tables reach the
# classes through Cobaya's power-spectrum interpolators, not through CAMB's own as in tests/camb_inputs.py: At the ML
# point, ln P (linear, linear cb, and nonlinear) differs from the saved tables' by at most 1.8e-13, in about 3% of its
# entries, and every other table is the same, so the chi^2 agree to rounding, not bit for bit (measured: 2.2e-16, one
# unit in the last place). The bound is far below the 7.5e-3 that k_per_logint 20 gives.
CAMB_TOLERANCE = 1e-10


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
    return logl, logl == -0.5*chi2 and ref == chi2


def run_camb(logl_tables):
    """Cobaya's CAMB, parameterized as the challenge's EXAMPLE_MCMC.yaml (omegam, omegab, As_1e9 sampled inputs,
    dropped; ombh2, omch2, As, wa derived by its lambdas). Without `k_per_logint` the run is the one
    tests/camb_inputs.py makes (its second set_matter_power resets k_per_logint to 0), and its chi^2 must agree
    with the saved tables' within CAMB_TOLERANCE; with the challenge's `k_per_logint: 20` it is the Roman
    likelihood's own setting. Returns whether the first agrees."""
    nuis = nuisance()
    cosmo = {k: {"value": PARAMS[k], "drop": True} for k in ("omegam", "omegab", "As_1e9")}
    params = dict(nuis, **cosmo, H0=PARAMS["H0"], ns=PARAMS["ns"], mnu=PARAMS.get("mnu", 0.06),
                  tau=PARAMS.get("tau", 0.0697186), w=-1.0, w0pwa={"value": -1.0, "drop": True},
                  As={"value": "lambda As_1e9: 1e-9 * As_1e9"}, wa={"value": "lambda w0pwa, w: w0pwa - w"},
                  ombh2={"value": "lambda omegab, H0: omegab*(H0/100)**2"},
                  omch2={"value": "lambda omegam, omegab, mnu, H0: (omegam-omegab)*(H0/100)**2"
                                  "-(mnu*(3.046/3)**0.75)/94.0708"})
    ok = True
    for kpl in (None, 20):
        camb_args = dict(halofit_version="takahashi", AccuracyBoost=1.1, lens_potential_accuracy=1.0,
                         num_massive_neutrinos=1, nnu=3.046, dark_energy_model="ppf",
                         accurate_massive_neutrino_transfers=False)
        if kpl:
            camb_args["k_per_logint"] = kpl
        info = {"likelihood": {"pycosmolike": {"class": "pycosmolike.cobaya.CosmolikeLikelihood",
                                               "config": DATASET, "kmax_boltzmann": 5.0,
                                               "input_params": list(nuis)}},
                "theory": {"camb": {"extra_args": camb_args}},
                "params": params}
        logl = get_model(info).loglikes({})[0][0]
        if kpl is None:
            dchi2 = -2*(logl - logl_tables)
            ok = abs(dchi2) <= CAMB_TOLERANCE
            print(f"camb (no k_per_logint, as tests/camb_inputs.py): Cobaya loglike {logl!r} against the saved "
                  f"tables' {logl_tables!r}: Delta chi2 {dchi2:.1e}, "
                  f"{'within' if ok else 'BEYOND'} the tolerance {CAMB_TOLERANCE:.0e}")
        else:
            print(f"camb (k_per_logint {kpl}, the challenge's setting): Cobaya loglike {logl!r} "
                  f"(Delta chi2 {-2*(logl - logl_tables):.4e} from the saved tables)")
    return ok


if __name__ == "__main__":
    lt, ok = run_tables()
    if len(sys.argv) > 1 and sys.argv[1] == "camb":
        ok = run_camb(lt) and ok
    print("PASS" if ok else "FAILED", flush=True)
    os._exit(0 if ok else 1)
