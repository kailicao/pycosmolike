"""The likelihood with CMB lensing's band powers and systematics templates (`pycosmolike/joint.py`), by itself and in
Cobaya, in Fourier space on DC1's survey, and the warning for parameters that nothing reads.

  1. The theory vector: the 3x2pt vector and `cmb_lensing_vector`'s bands; at the point the data are made at, chi^2 0.
  2. Without CMB lensing and templates, on the challenge's own data and covariance: `Likelihood`'s chi^2.
  3. Templates, additive and multiplicative: sampled amplitudes as `Templates.apply`; marginalized ones, chi^2 and
     ln det against `Templates.marginalized`'s covariance written out.
  4. Saved and loaded: the same log-likelihood, bit for bit; a file with an unknown name refused.
  5. Cobaya (where it is installed): the adapter's option `joint_file`, the amplitudes sampled or marginalized, gives
     the direct log-likelihood, bit for bit; and refused with `covariance: model`.
  6. A misspelled parameter, and one of a bin beyond the survey's, warned of once; a template's name is not.

Usage: python joint_likelihood.py   (the inputs' folder in PYCOSMOLIKE_DATA; about 2 minutes on 2 threads)
"""
import json
import os
import sys
import tempfile
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Likelihood, Model
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.cmb_lensing import cmb_lensing_vector
from pycosmolike.covariance.cmb import joint_covariance
from pycosmolike.forecast import covariance_from_model
from pycosmolike.joint import JointLikelihood
from pycosmolike.templates import Templates

B = os.environ["PYCOSMOLIKE_DATA"]
DATASET = os.path.join(B, "fourier", "dc1_fourier", "dc1.dataset")
TABLES = os.path.join(B, "camb_dc1_fourier_ml.npz")
EXCLUDE = [[7, 0], [7, 1]]
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


def refused(call, word):
    try:
        call()
    except Exception as error:
        return word in str(error)
    return False


with open(os.path.join(HERE, "params", "dc1_fourier_ml.json")) as file:
    point = json.load(file)
tables = dict(np.load(TABLES))
model = Model.from_config(Config.from_dataset(os.path.dirname(DATASET), "dc1.dataset", layout={"ggl_exclude": EXCLUDE}))
model.update(point, tables)
own = Likelihood.from_config(model.cfg, model.layout)
first, last = model.layout.band_limits()
centers = model.layout.ell if model.layout.fourier_bands == "centers" else None
cov = covariance_from_model(model, point, tables, low=True, choices={"neutrinos": "cb"})
cov.compute()
joint = joint_covariance(cov, 3e-8, first, last)
model.activate()
model.update(point, tables)

# 1.
bands = cmb_lensing_vector(model, first, last, centers=centers)
n, mask = model.layout.ndata, np.concatenate((own.mask, np.ones(bands.size)))
truth = np.concatenate((model.compute_data_vector(own.mask), bands))
setup = {"mask": mask, "probes": ("gk", "sk", "kk"), "first": first, "last": last, "centers": centers}
like = JointLikelihood(truth, joint["total"], **setup)
theory = like.theory(model)
check(f"the theory vector, {n} entries and {bands.size} of CMB lensing; chi^2 0 at its own point",
      np.array_equal(theory, truth) and like.chi2(theory) == 0.0)

# 2.
plain = JointLikelihood(own.data, own.cov, mask=own.mask)
vector = plain.theory(model)
ratio = plain.chi2(vector)/own.chi2(vector) - 1
check(f"the challenge's data and covariance: Likelihood's chi^2 within {abs(ratio):.1e}", abs(ratio) < 1e-9)

# 3.
rng = np.random.default_rng(5)
sigma = np.sqrt(np.diag(joint["total"]))
data = truth + 0.5*sigma*rng.standard_normal(truth.size)
kept = mask != 0
named = {}
for kind, vectors in (("additive", rng.standard_normal((2, truth.size))*sigma),
                      ("multiplicative", 0.05*rng.standard_normal((2, truth.size)))):
    made = Templates(vectors, ["PSF", "STARS"], np.array([0.2, -0.1]), np.array([0.7, 1.5]), kind == "multiplicative")
    sampled = JointLikelihood(data, joint["total"], templates=made, **setup)
    integrated = JointLikelihood(data, joint["total"], templates=made, marginalize=True, **setup)
    named[kind] = (sampled, integrated)
    amplitudes = {"roman_PSF": 0.3, "roman_STARS": 0.4}
    want = JointLikelihood(data, joint["total"], **setup).chi2(
        made.apply(theory, np.array([0.3, 0.4])))
    check(f"{kind}, sampled", sampled.chi2(theory, amplitudes, "roman_") == want)
    shift, whole = made.at(theory).marginalized(joint["total"])
    r, whole = (data - theory - shift)[kept], whole[np.ix_(kept, kept)]
    bare = joint["total"][np.ix_(kept, kept)]
    chi2, logdet = integrated.terms(theory)
    direct = r @ np.linalg.solve(whole, r)
    volume = np.linalg.slogdet(whole/np.outer(sigma[kept], sigma[kept]))[1] \
        - np.linalg.slogdet(bare/np.outer(sigma[kept], sigma[kept]))[1]
    check(f"{kind}, marginalized: chi^2 {chi2:.3f} within {abs(chi2/direct - 1):.1e}, ln det {logdet:.3f} within "
          f"{abs(logdet - volume):.1e}", abs(chi2/direct - 1) < 1e-8 and abs(logdet - volume) < 1e-7)

# 4.
folder = tempfile.mkdtemp()
paths = {}
for kind, pair in named.items():
    for way, one in zip(("sampled", "marginalized"), pair):
        paths[kind, way] = os.path.join(folder, f"{kind}_{way}.npz")
        one.save(paths[kind, way])
        again = JointLikelihood.load(paths[kind, way])
        check(f"{kind}, {way}: saved and loaded", again.loglike(theory, amplitudes, "roman_")
              == one.loglike(theory, amplitudes, "roman_"))
np.savez(os.path.join(folder, "wrong.npz"), data=data, covariance=joint["total"], masks=mask)
check("an unknown name in a file refused", refused(lambda: JointLikelihood.load(os.path.join(folder, "wrong.npz")),
                                                   "masks"))
check("probes out of order refused", refused(lambda: JointLikelihood(data, joint["total"], probes=("kk", "gk"),
                                                                     first=first, last=last), "order"))

# 6. (Before Cobaya, whose model takes the globals.)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    model.other_params.add("roman_PSF")
    for _ in range(2):
        model.update(dict(point, roman_DZS_1=0.01, roman_B1_9=1.0, roman_PSF=0.1, roman_BARYON_Q1=0.0), tables)
said = [str(w.message) for w in caught if "nothing reads" in str(w.message)]
check("unread parameters warned of once, by name", len(said) == 1 and "roman_B1_9, roman_DZS_1 (" in said[0])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    model.update(point, tables)
check("DC1's own point: no warning", not any("nothing" in str(w.message) for w in caught))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    for _ in range(2):
        model.update(dict(point, roman_A1_2=0.5, roman_A1_3=0.5, roman_A2_1=1.0, roman_BTA_1=1.0), tables)
said = [str(w.message) for w in caught if "changes nothing" in str(w.message)]
check("amplitudes that NLA's power law ignores warned of once, by name",
      len(said) == 1 and "roman_A1_3, roman_A2_1, roman_BTA_1 changes" in said[0])
check("a cosmological parameter left out, named", refused(
    lambda: likelihood_tables({k: v for k, v in point.items() if k != "ns"}), "ns missing"))
model.update(point, tables)

# 5.
try:
    from cobaya.model import get_model
    from cobaya.theory import Theory
except ImportError:
    get_model = None
    print("Cobaya is not installed: item 5 is left out", flush=True)
if get_model is not None:
    class SavedTables(Theory):
        def get_can_provide(self):
            return ["pycosmolike_tables"]

        def calculate(self, state, want_derived=True, **params_values_dict):
            state["pycosmolike_tables"] = tables

    nuisance = {k: v for k, v in point.items() if k.startswith("roman_")}

    def cobaya(path, more=None, **options):
        values = dict(nuisance, **(more or {}))
        return get_model({
            "likelihood": {"joint": {"class": "pycosmolike.cobaya.CosmolikeLikelihood", "config": DATASET,
                                     "cosmology_tables": "tables", "ggl_exclude": EXCLUDE, "joint_file": path,
                                     "input_params": list(values), **options}},
            "theory": {"saved": {"external": SavedTables, "input_params": ["tables_point"]}},
            "params": dict(values, tables_point=0.0)})

    for (kind, way), path in paths.items():
        more = amplitudes if way == "sampled" else None
        got = cobaya(path, more).loglikes({})[0][0]
        direct = JointLikelihood.load(path).loglike(theory, amplitudes, "roman_")
        check(f"Cobaya, {kind}, {way}: {got:.3f}", got == direct)
    check("joint_file with covariance: model refused",
          refused(lambda: cobaya(paths["additive", "sampled"], amplitudes, covariance="model"), "fixed covariance"))
print("PASS" if not fails else f"FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
