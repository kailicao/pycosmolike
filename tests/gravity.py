"""Growth and light's deflection beyond general relativity (`pycosmolike/cosmology/gravity.py`), by themselves, in the
data vector, in the covariance, and in Cobaya.

  1. The growth equation: general relativity's closed form in a flat universe with a cosmological constant; the power
     law of a constant mu in a universe of matter; CAMB's change of growth from w = -1 to -0.9 as `w_growth`.
  2. The parametrizations: `growth_index` 0.55 and f(R) on large scales change nothing; f(R) on small scales is
     mu = 4/3; Hu & Sawicki's Compton wavelength today, about 32 Mpc at |f_R0| = 1e-4.
  3. The nonlinear power: `halofit_boost` against CAMB's Takahashi; with 5% more linear power, each option against
     CAMB's halofit at the raised amplitude.
  4. DC1's vector: at general relativity's values, the tables' own, bit for bit; a constant Sigma multiplies xi+- by
     its square, CMB lensing's own spectrum too, gamma_t by itself, and w not at all; the split background's own
     values change nothing; the derivative in mu0, through `fisher.DataVectorFunction`. A gravity parameter in the
     point that its tables were not made with is refused.
  5. The covariance's super-sample part of xi+: a constant Sigma to the fourth.
  6. Cobaya (where it is installed): the option `gravity` gives the direct log-likelihood, bit for bit, and
     changes the tables only where the cosmology or gravity moved. Refused at the start: a gravity parameter without
     the option, a sampled w that the option does not name, and held responses without the point to hold them at.
  7. Refused: two growths at once, f(R) with w, an unknown option, and tables of another w than the point's.

Usage: python gravity.py [growth|vector|covariance|cobaya]   (all four by default; the inputs' folder in
PYCOSMOLIKE_DATA; needs CAMB; each part about a minute or less)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Likelihood, Model
from pycosmolike.cmb_lensing import cmb_lensing_spectra
from pycosmolike.cosmology import GravityProvider, gravity
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.fisher import DataVectorFunction, derivative
from pycosmolike.forecast import covariance_from_model

B = os.environ["PYCOSMOLIKE_DATA"]
DATASET = os.path.join(B, "dc1_real", "dc1.dataset")
PARTS = sys.argv[1:] or ["growth", "vector", "covariance", "cobaya"]
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


def refused(what, call):
    try:
        call()
    except ValueError as error:
        check(f"refused, {what} ({str(error)[:60]}...)", True)
    else:
        check(f"refused, {what}", False)


# 1. The growth equation.
if "growth" in PARTS:
    z = np.linspace(0, 5, 41)
    ln_a = np.linspace(np.log(gravity.A_START), 0.0, gravity.STEPS + 1)
    a = np.exp(ln_a)
    M = 0.31


    def hubble(x):
        return np.sqrt(M*x**-3 + 1 - M)


    fine = np.linspace(1e-6, 1, 200001)
    integrand = (fine*hubble(fine))**-3.0
    integral = np.concatenate(([0.0], np.cumsum(0.5*(integrand[1:] + integrand[:-1])*np.diff(fine))))
    closed = 2.5*M*hubble(a)*np.interp(a, fine, integral)
    solved = gravity._growth(np.ones(1), (M, -1.0, 0.0), lambda k, x: np.ones_like(k))[:, 0]
    worst = np.max(np.abs(np.exp(solved)/closed - 1)[a > 0.02])
    check(f"growth against the closed form: {worst:.1e}", worst < 3e-4)
    power = gravity._growth(np.ones(1), (1 - 1e-12, -1.0, 0.0), lambda k, x: np.full_like(k, 1.2))[:, 0]
    index = (power[-1] - power[-101])/(ln_a[-1] - ln_a[-101])
    check(f"a constant mu = 1.2 in matter: power {index:.6f}, expected {(np.sqrt(1 + 24*1.2) - 1)/4:.6f}",
          abs(index - (np.sqrt(1 + 24*1.2) - 1)/4) < 1e-4)

    point = {"omegam": 0.31, "omegab": 0.049, "H0": 67.5, "ns": 0.965, "As_1e9": 2.1, "mnu": 0.0}
    base = likelihood_tables(point, kmax=20.0)
    other = likelihood_tables(dict(point, w=-0.9), kmax=20.0)
    shape = (len(base["log10k_2D"]), len(base["z_2D"]))
    i_k = np.argmin(np.abs(base["log10k_2D"] + 1))
    low = base["z_2D"] < 5
    camb = 0.5*(other["lnP_linear"] - base["lnP_linear"]).reshape(shape)[i_k, low]
    ours = np.log(gravity.growth_ratio(dict(point, w_growth=-0.9), 0.1, base["z_2D"][low])[0])
    check(f"w_growth -0.9 against CAMB's own growth ({camb[0]:+.4f} today): {np.max(np.abs(camb - ours)):.1e}",
          np.max(np.abs(camb - ours)) < 5e-4)

    # 2. The parametrizations.
    check("growth_index 0.55 is 1", np.all(gravity.growth_ratio({"omegam": M, "growth_index": 0.55}, 0.1, z) == 1))
    fr = gravity.growth_ratio({"omegam": M, "log10_fR0": -5}, [1e-6, 1e12], z)
    strong = gravity.growth_ratio({"omegam": M, "mu0": 1/3}, 1.0, z, evolution="constant")
    large, small = abs(fr[0] - 1).max(), abs(fr[1]/strong[0] - 1).max()
    check(f"f(R): large scales {large:.1e} from 1, small scales {small:.1e} from mu = 4/3",
          large < 1e-5 and small < 1e-3)
    k_half = np.logspace(-3, 0, 20001)
    excess = gravity._strength(k_half, 1.0, gravity._resolved({"omegam": 0.24, "log10_fR0": -4}), "dark_energy") - 1
    wavelength = 1/k_half[np.argmin(np.abs(excess - 1/6))]/0.73
    check(f"f(R)'s Compton wavelength today {wavelength:.1f} Mpc", abs(wavelength - 32) < 1)

    # 3. The nonlinear power.
    raised = likelihood_tables(dict(point, As_1e9=2.1*1.05), kmax=20.0)
    linear, full, wanted = (t.reshape(shape) for t in (base["lnP_linear"], base["lnP_nonlinear"],
                                                       raised["lnP_nonlinear"]))
    near = (base["z_2D"] < 2)[None, :] & (np.abs(base["log10k_2D"]) < 1)[:, None]
    step = np.log(1.05)
    share = M*(1 + base["z_2D"])**3
    share = share/(share + 1 - M)
    fit = gravity.halofit_boost(base["log10k_2D"], linear, share)
    worst = np.max(np.abs(fit - (full - linear))[near])
    check(f"halofit against CAMB's: {worst:.4f}", worst < 0.005)
    change = gravity.halofit_boost(base["log10k_2D"], linear + step, share) - fit
    off = {"ratio": full + step - wanted, "halofit": full + step + change - wanted,
           "matched": linear + step - wanted + np.array([GravityProvider._matched(x, y - x, x + step)
                                                         for x, y in zip(linear, full)])}
    quasi = near & (np.abs(base["log10k_2D"] + 0.5) < 0.5)[:, None]
    off = {name: (np.max(np.abs(value[near])), np.max(np.abs(value[quasi]))) for name, value in off.items()}
    print("5% more linear power, against CAMB's halofit, k of 0.1 to 10 h/Mpc, and to 1: "
          + ", ".join(f"{name} {both[0]:.4f} and {both[1]:.4f}" for name, both in off.items()))
    check("5% more linear power: halofit's own within 5e-4; matched below ratio up to k = 1 h/Mpc",
          off["halofit"][0] < 5e-4 and off["matched"][1] < 0.5*off["ratio"][1])

    # 7. Refused.
    refused("two growths", lambda: gravity.growth_ratio({"omegam": M, "growth_index": 0.6, "mu0": 0.1}, 0.1, z))
    refused("f(R) with w", lambda: gravity.growth_ratio({"omegam": M, "log10_fR0": -5, "w": -0.9}, 0.1, z))
    refused("an unknown evolution", lambda: gravity.growth_ratio({"omegam": M}, 0.1, z, evolution="linear"))
    refused("matched with f(R)", lambda: GravityProvider(base, {"log10_fR0": -5}, nonlinear="matched"))
    refused("another w's tables", lambda: GravityProvider(other, {"mu0": 0.1}).tables())

# DC1's model and point, without alignments.
with open(os.path.join(HERE, "params", "dc1_real_assumed_truth.json")) as file:
    truth = json.load(file)
truth.update({name: 0.0 for name in truth if name.startswith("roman_A1_") or name.startswith("roman_A2_")})
cfg = Config.from_dataset(os.path.dirname(DATASET), "dc1.dataset")
model = Model.from_config(cfg)
tables = likelihood_tables(truth)

NXI = 2*15*36  # xi+ and xi-: 15 angles, 36 pairs.
like = Likelihood.from_config(cfg, model.layout)


def vector(values, **options):
    model.activate()
    model.update(truth, GravityProvider(tables, values, **options))
    return model.compute_data_vector()


# 4. DC1's vector.
if "vector" in PARTS:
    model.update(truth, tables)
    plain, kk = model.compute_data_vector(), cmb_lensing_spectra(model, np.array([100.0, 1000.0]), bins=False)["kk"]
    check("general relativity's values: bit for bit", np.array_equal(vector({"mu0": 0.0, "sigma0": 0.0}), plain))
    bent = vector({"sigma0": 0.1}, evolution="constant")
    kk_bent = cmb_lensing_spectra(model, np.array([100.0, 1000.0]), bins=False)["kk"]
    worst = np.max(np.abs(bent[:NXI]/plain[:NXI]/1.21 - 1))
    check(f"Sigma = 1.1: xi+- by 1.21 to {worst:.1e}", worst < 1e-9)
    check(f"Sigma = 1.1: CMB lensing by 1.21 to {np.max(np.abs(kk_bent/kk/1.21 - 1)):.1e}",
          np.max(np.abs(kk_bent/kk/1.21 - 1)) < 1e-9)
    ends = np.cumsum(model.layout.sizes)
    worst = np.max(np.abs(bent[ends[0]:ends[1]]/np.where(plain[ends[0]:ends[1]] != 0, plain[ends[0]:ends[1]], np.nan)
                          / 1.1 - 1)[plain[ends[0]:ends[1]] != 0])
    check(f"Sigma = 1.1: gamma_t by 1.1 to {worst:.1e}", worst < 1e-4)
    check("Sigma = 1.1: w untouched, bit for bit", np.array_equal(bent[ends[1]:], plain[ends[1]:]))
    for label, act in (("the model", lambda: model.update(dict(truth, mu0=0.1), tables)),
                       ("another value's tables", lambda: model.update(dict(truth, mu0=0.1),
                                                                       GravityProvider(tables, {"mu0": 0.2}))),
                       ("DataVectorFunction", lambda: DataVectorFunction(model, likelihood_tables)(
                           dict(truth, sigma0=0.1)))):
        try:
            act()
            check(f"a gravity parameter that the tables lack, {label}: refused", False)
        except ValueError as error:
            check(f"a gravity parameter that the tables lack, {label}: refused", "GravityProvider" in str(error))
    check("back in general relativity: bit for bit", np.array_equal(vector({}), plain))
    same = vector({"omegam_growth": truth["omegam"], "w_growth": -1.0})
    check(f"the growth's background the same as the distances': {np.max(np.abs(same/plain - 1)[plain != 0]):.1e}",
          np.max(np.abs(same - plain)) < 1e-12*np.max(np.abs(plain)))
    function = DataVectorFunction(model, lambda p: GravityProvider(likelihood_tables(p), p))
    slope = derivative(function, dict(truth, mu0=0.0), "mu0", 0.02)
    moved = (vector({"mu0": 0.02}) - vector({"mu0": -0.02}))/0.04
    worst = np.max(np.abs(slope - moved))/np.max(np.abs(moved))
    check(f"the derivative in mu0 through DataVectorFunction, not 0: {worst:.1e}", worst < 1e-2)
    for values in ({"mu0": 0.1}, {"sigma0": 0.1}, {"growth_index": 0.6}, {"omegam_growth": truth["omegam"] + 0.01},
                   {"log10_fR0": -6.0}):
        for nonlinear in ("halofit", "matched", "ratio"):
            if nonlinear != "halofit" and ("sigma0" in values or (nonlinear == "matched" and "log10_fR0" in values)):
                continue
            moved = (vector(values, nonlinear=nonlinear) - plain)*like.mask
            print(f"  {values}, {nonlinear}: Delta chi^2 {moved @ like.inv_cov @ moved:.1f}")

# 5. The covariance.
if "covariance" in PARTS:
    cold = dict(truth, mnu=0.0)
    cold_tables = likelihood_tables(cold)
    parts = []
    for sigma0 in (0.0, 0.1):
        cov = covariance_from_model(model, cold, GravityProvider(cold_tables, {"sigma0": sigma0}, evolution="constant"),
                                    low=True)
        parts.append(cov.compute()["ssc"])
    block = slice(0, NXI//2)
    scale = np.sqrt(np.diag(parts[0])[block])
    worst = np.max(np.abs(parts[1][block, block] - 1.1**4*parts[0][block, block])/np.outer(scale, scale))
    check(f"the super-sample part of xi+ by 1.1^4 to {worst:.1e}", worst < 1e-6)

# 6. Cobaya.
if "cobaya" in PARTS:
    try:
        from cobaya.model import get_model
        from cobaya.theory import Theory
    except ImportError:
        print("Cobaya is not installed: its part is skipped")
    else:
        class Saved(Theory):
            def get_can_provide(self):
                return ["pycosmolike_tables"]

            def calculate(self, state, want_derived=True, **params):
                state["pycosmolike_tables"] = tables

        nuisance = {name: value for name, value in truth.items() if name.startswith("roman_")}
        b1 = truth["roman_B1_1"]
        points = [{"mu0": 0.1, "roman_B1_1": b1}, {"mu0": 0.1, "roman_B1_1": 1.01*b1},
                  {"mu0": 0.2, "roman_B1_1": 1.01*b1}]
        direct = []
        for at in points:
            model.activate()
            model.update(dict(truth, **at), GravityProvider(tables, {"sigma0": -0.05, "mu0": at["mu0"]}))
            direct.append(-0.5*like.chi2(model.compute_data_vector(like.mask)))
        free = {name: {"prior": {"min": 0.0, "max": 3.0}} for name in points[0]}
        run = get_model({"theory": {"saved": {"external": Saved, "input_params": ["tables_point"]}},
                         "likelihood": {"pycosmolike.cobaya.CosmolikeLikelihood": {
                             "config": DATASET, "cosmology_tables": "tables", "gravity": {},
                             "input_params": [*nuisance, "mu0", "sigma0"]}},
                         "params": {**nuisance, "sigma0": -0.05, "tables_point": 0.0, **free}})
        plain_tables, made = GravityProvider.tables, []
        GravityProvider.tables = lambda self: made.append(1) or plain_tables(self)
        through = [float(run.loglikes(at, as_dict=False)[0][0]) for at in points]
        check(f"Cobaya's option gravity at three points: {through[0]:.3f} to {through[2]:.3f}", through == direct)
        check(f"the tables changed {len(made)} times, not for the bias alone", len(made) == 2)

        def refused(what, word, block, **params):
            try:
                get_model({"theory": {"saved": {"external": Saved, "input_params": ["tables_point", *params]}},
                           "likelihood": {"pycosmolike.cobaya.CosmolikeLikelihood": {
                               "config": DATASET, "cosmology_tables": "tables",
                               "input_params": [*nuisance, "mu0"], **block}},
                           "params": {**nuisance, "tables_point": 0.0, "mu0": free["mu0"], **params}})
                check(f"{what}: refused at the start", False)
            except Exception as error:
                check(f"{what}: refused at the start", word in str(error))

        refused("mu0 without the option gravity", "option gravity", {})
        refused("a sampled w that gravity does not name", "dark_energy", {"gravity": {}},
                w={"prior": {"min": -1.5, "max": -0.5}})
        refused("held responses without their point", "covariance_held_at",
                {"gravity": {}, "covariance": "model", "covariance_choices": {"super_sample": "response_held"}})

print("PASS" if not fails else f"FAIL ({len(fails)}: {fails})", flush=True)
sys.stdout.flush()
os._exit(bool(fails))
