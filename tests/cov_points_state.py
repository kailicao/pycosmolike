"""What a covariance of the data vector's model takes from a point and its tables, without computing a covariance:

  1. `covariance_at` reads w and wa at every point as `likelihood_tables` does: -1 and 0 when absent, and wa alone.
  2. `CovarianceFunction` and `run_design` ask a Fourier-space model's covariance for Fourier space.
  3. One suppression inside another (`FeedbackProvider`): the tables' `feedback` entry holds both.
  4. A bin that a stretch or a photo-z shift moves to z = 0 is refused by name; the data vector takes it; the
     covariance then computes nothing until it is moved to a point it takes.
  5. `MockGenerator` with B modes on the spectra's nodes (`gaussian_nodes`): the same as with every multipole; and a
     space other than the result's refused.
  6. A point of nuisance parameters alone: the cosmology from the tables.
  7. `compute` without a space takes the model's.
  8. `model_differences` on alignments given by the choice `ia` where the vector has none.
  9. With Cobaya (skipped where it is not installed): its suppression reaches the tables' `feedback` entry; and a
     point that the covariance refuses for galaxies at z = 0 leaves a warning in the log.
 10. A point of nuisance parameters alone records no w, and the neutrino mass of the tables; a survey with a key
     missing, or a density that is not one value per bin, is refused with the form it takes.

Usage: python cov_points_state.py   (the inputs' folder in PYCOSMOLIKE_DATA; about 30 s)
"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Model
from pycosmolike.cosmology import FeedbackProvider
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.covariance import Covariance
from pycosmolike.design import run_design
from pycosmolike.fisher import CovarianceFunction
from pycosmolike.forecast import DC1_SURVEY, SupportError, covariance_at, covariance_from_model

DATA = os.environ["PYCOSMOLIKE_DATA"]
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


point = dict(json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json"))), mnu=0.0)
tables = likelihood_tables(point)
model = Model.from_config(Config.roman_real(os.path.join(DATA, "dc1_real")))
model.update(point, tables)

# 1.
cov = covariance_from_model(model, point, tables, low=True)
read = []
for extra in ({"w": -0.9, "wa": 0.3}, {}, {"wa": 0.5}):
    covariance_at(cov, dict(point, **extra), tables)
    read.append((cov.settings["cosmology"]["w"], round(cov.settings["cosmology"]["w0pwa"], 12)))
check(f"w and w + wa at three points in turn: {read}", read == [(-0.9, -0.6), (-1.0, -1.0), (-1.0, -0.5)])

# 2. `compute` replaced by a recorder.
fourier = Model.from_config(Config.from_dataset(os.path.join(DATA, "fourier", "dc1_fourier"), "dc1.dataset",
                                                layout={"ggl_exclude": [[7, 0], [7, 1]]}))
fourier.update(point, tables)
spaces, compute = [], Covariance.compute


def recorder(self, space="real", **kwargs):
    spaces.append(space)
    return {part: np.zeros((2, 2)) for part in ("gaussian", "ssc", "cng", "total")}


Covariance.compute = recorder
CovarianceFunction(covariance_from_model(fourier, point, tables, low=True), lambda params: tables)(point)
with tempfile.TemporaryDirectory() as out:
    run_design(fourier, [{}], out, base=point, tables=lambda params: tables, covariance={"low": True})
Covariance.compute = compute
check(f"a Fourier-space model's covariance: {spaces}", spaces == ["fourier", "fourier"])


# 3.
def constant(s):
    return lambda log10k, z: np.full((len(log10k), len(z)), s)


both = FeedbackProvider(FeedbackProvider(tables, constant(0.8)), constant(0.9)).tables()
change = np.exp(np.asarray(both["lnP_nonlinear"]) - np.asarray(tables["lnP_nonlinear"]))
check("one suppression inside another: 0.72 in the power and in the entry",
      np.allclose(change, 0.72) and np.allclose(np.exp(both["feedback"]["lnS"]), 0.72))

# 4.
wide = dict(point, roman_STRETCH_L1=1.2)
model.activate()
model.update(wide, tables)
check("a lens bin stretched to z = 0: the data vector is finite", np.all(np.isfinite(model.compute_data_vector())))
try:
    covariance_from_model(model, wide, tables, low=True)
    check("the covariance refuses it", False)
except ValueError as error:
    print("  raised:", error)
    check("the covariance refuses it, naming the bin", "STRETCH_L1" in str(error))

shifted = dict(point, roman_DZ_S1=-0.01)
model.activate()
model.update(shifted, tables)
finite = np.all(np.isfinite(model.compute_data_vector()))
try:
    covariance_at(cov, shifted, tables)
    check("a bin shifted to z = 0", False)
except ValueError as error:
    check("a bin shifted to z = 0 refused by name, the data vector finite", "DZ_S1" in str(error) and finite)
try:
    cov.compute()
    check("no covariance after a refused point", False)
except RuntimeError:
    check("no covariance after a refused point", cov.result is None)
check("moved to a good point, it computes again", covariance_at(cov, point, tables).at_point)

# 5. A made-up result: one lens and one source bin, the exact multipoles 2 to 40, then nodes.
from pycosmolike.mocks import MockGenerator  # noqa: E402

ell = np.arange(2, 101)
grid = np.concatenate((np.arange(2, 41), np.array([60, 80, 100])))


def spectra_at(multipoles):
    return np.array([[2.0, 0.3], [0.3, 1.0]])*1e-8*(10.0/multipoles)[:, None, None]


def b_modes_at(multipoles):
    out = np.zeros((multipoles.size, 2, 2))
    out[:, 1, 1] = 1e-9*(1.0 + multipoles/50.0)
    return out


rows = np.array([[0, 1, 1], [1, 1, 1], [2, 0, 1], [3, 0, 0]])
size = len(rows)*2
operators = np.ones((4, 2, ell.size))*1e-3
made = {"rows": rows, "ell": ell, "spectra_ell": grid, "operators": operators, "nlens": 1,
        "settings": {"area_sr": 1.0, "space": "real"}, "ssc_shell": np.zeros((size, 3)), "ssc_weight": np.zeros(3),
        "signal": np.zeros((len(rows), 2)), "field_spectra": spectra_at(grid),
        "b_spectra": b_modes_at(grid),
        "noise": np.array([1e-9, 1e-9]), "gaussian": np.eye(size)*1e-6}
try:
    generator = MockGenerator(made, l_split=30)
    every = MockGenerator(dict(made, spectra_ell=ell, field_spectra=spectra_at(ell), b_spectra=b_modes_at(ell)),
                          l_split=30)
    none = MockGenerator(dict(made, b_spectra=None), l_split=30)
    check("mocks with B modes on nodes: as with every multipole, and not as without B modes",
          generator.ell.size == 29 and np.array_equal(generator.low_covariance, every.low_covariance)
          and np.array_equal(generator.low_mean, every.low_mean)
          and not np.allclose(generator.low_covariance, none.low_covariance, rtol=1e-3, atol=0.0))
except IndexError as error:
    check(f"mocks with B modes on nodes ({error})", False)
try:
    MockGenerator(made, space="fourier", l_split=30)
    check("mocks in a space other than the result's", False)
except ValueError:
    check("mocks in a space other than the result's: refused", True)

# 6.
nuisance = {k: v for k, v in point.items() if k.startswith("roman_")}
bare_point = covariance_from_model(model, nuisance, tables, low=True)
same = all(np.isclose(bare_point.settings["cosmology"][k], point[k], rtol=1e-12) for k in ("omegam", "omegab", "H0"))
covariance_at(bare_point, nuisance, tables)
check("a point without the cosmology: omegam, omegab, and H0 from the tables", same and bare_point.at_point)
try:
    covariance_from_model(model, {k: v for k, v in point.items() if k != "As_1e9"}, tables, low=True,
                          choices={"tables": "forecast"})
    check("the covariance's own CAMB run without A_s", False)
except ValueError as error:
    check("the covariance's own CAMB run without A_s: refused", "As_1e9" in str(error))

# 7. `_survey` replaced by a recorder.
spaces, survey = [], Covariance._survey


def survey_recorder(self, cov, settings, rows, noise, progress, space, cache=None):
    spaces.append(space)
    return {}


Covariance._survey = survey_recorder
covariance_from_model(fourier, point, tables, low=True).compute()
covariance_from_model(model, point, tables, low=True).compute()
Covariance._survey = survey
check(f"compute() without a space: {spaces}", spaces == ["fourier", "real"])

# 8.
unaligned = dict(point, **{f"roman_{a}{i}": 0.0 for a in ("A1_", "A2_", "BTA_") for i in range(1, 9)})
model.activate()
model.update(unaligned, tables)
for choices, expected in (({"ia": {"ia": "NLA", "A1": 0.5}, "alignments": "linear"}, ["differs", "differs"]),
                          ({"ia": {"ia": "NLA", "A1": 0.5}}, ["differs", "follows"]),
                          ({"alignments": "linear"}, ["follows", "follows"])):
    rows = covariance_from_model(model, unaligned, tables, low=True, choices=choices).differences
    status = [d["status"] for d in rows if d["aspect"].startswith("alignments")]
    check(f"alignments of the covariance alone, {choices}: {status}", status == expected)

# 9. A stand-in for Cobaya's provider: P = k^-1.5/(1 + z)^2, S = exp(-0.1 (1 + z) k) at every redshift of z_2D.
# The adapter's module imports Cobaya, so the check is skipped without it.
class Spectrum:
    def logP(self, z, k):
        return np.log(np.asarray(k))[None, :]*-1.5 - 2.0*np.log1p(np.asarray(z))[:, None]

    def P(self, z, k, grid=True):
        return np.asarray(k)**-1.5/(1.0 + np.asarray(z))**2


class Stand:
    def get_param(self, name):
        return {"H0": 70.0, "omegam": 0.3, "omegab": 0.05, "omnuh2": 0.0}[name]

    def get_Pk_interpolator(self, pair, **kwargs):
        return Spectrum()

    def get_comoving_radial_distance(self, z):
        return 4000.0*np.asarray(z)/(1.0 + np.asarray(z))

    def get_result(self, name):
        return {z: np.exp(-0.1*(1.0 + z)*10.0**adapter.log10k) for z in adapter.z_2D}


try:
    from pycosmolike.cobaya import CobayaTables, CosmolikeLikelihood
except ImportError as error:
    CobayaTables = None
    print(f"Cobaya's suppression: skipped ({error})", flush=True)
if CobayaTables is not None:
    adapter = CobayaTables()
    adapter.provider = Stand()
    bare = adapter.tables()
    adapter.baryon_suppression = True
    suppressed = adapter.tables()
    expected = -0.1*(1.0 + adapter.z_2D)[None, :]*(10.0**adapter.log10k)[:, None]
    entry = suppressed["feedback"]
    check("Cobaya's suppression in the entry, [k][z], and in the power",
          "feedback" not in bare and np.allclose(entry["lnS"], expected, rtol=1e-9, atol=1e-12)
          and np.allclose(np.asarray(suppressed["lnP_nonlinear"]) - bare["lnP_nonlinear"], expected.ravel(), atol=1e-9)
          and np.array_equal(entry["log10k"], suppressed["log10k_2D"]))


    class Log:
        lines = []

        def warning(self, text, *values):
            self.lines.append(text % values)

    class Refuses:
        def update(self, point):
            raise SupportError("bin S1")

    class Idle:
        def activate(self):
            pass

        def update(self, *args, **kwargs):
            pass

    likelihood = object.__new__(CosmolikeLikelihood)
    likelihood.__dict__.update(cosmology_tables="tables", varying=Refuses(), model=Idle(), refused_points=0,
                               provider=type("P", (), {"get_result": lambda self, name: {}})(), log=Log())
    for unused in range(3):
        try:
            likelihood.logp(roman_DZ_S1=-0.0075)
            check("a refused point raises under Cobaya", False)
        except SupportError:
            pass
    check(f"the refused points in Cobaya's log, once: {len(Log.lines)}",
          len(Log.lines) == 1 and "cuts the prior" in Log.lines[0] and likelihood.refused_points == 3)

# 10.
heavy = likelihood_tables(dict(point, mnu=0.1))
massive = covariance_from_model(model, nuisance, heavy, low=True, choices={"neutrinos": "cb"}).settings["cosmology"]
check(f"nuisance parameters alone: w {massive['w']}, mnu {massive['mnu']:.6f}",
      massive["w"] is None and abs(massive["mnu"] - 0.1) < 1e-4)
for survey in ({"area_deg2": 1000.0}, dict(DC1_SURVEY, lens_density_arcmin2=5.0),
               dict(DC1_SURVEY, sigma_e_component=[0.26]*3), dict(DC1_SURVEY, area_deg2=[1000.0]),
               dict(DC1_SURVEY, area_deg2=50000.0)):
    try:
        covariance_from_model(model, point, tables, survey=survey)
        check("a survey of the wrong form", False)
    except ValueError as error:
        check("a survey of the wrong form refused", "settings_from_model" in str(error))
for name, value in (("rsd", "none"), ("nonlimber", "none"), ("shear_calibration", "no"), ("ia", "none")):
    try:
        covariance_from_model(model, point, tables, choices={name: value})
        check(f"the choice {name} {value!r} refused", False)
    except ValueError as error:
        check(f"the choice {name} {value!r} refused", f"['{name}']" in str(error))

print("FAIL: " + str(fails) if fails else "PASS", flush=True)
sys.stdout.flush()
os._exit(1 if fails else 0)
