"""What each option of the data vector and of the covariance costs, at DC1's real-space settings on one thread.

A vector's time is the least of ten rounds, each at another value of a bias, a photo-z shift, and the tables (so that
every stage runs again), CAMB left out; a covariance's, at `low=True`, one run after the setup. Run it alone.

Usage, from the repository's top folder: python dev/option_times.py [vector|covariance]   (the inputs' folder in
PYCOSMOLIKE_DATA; about 1 and 6 minutes)
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Likelihood, Model
from pycosmolike.cosmology import GravityProvider
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.forecast import covariance_from_model

PARTS = sys.argv[1:] or ["vector", "covariance"]
FOLDER = os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real")
with open(os.path.join(HERE, "..", "tests", "params", "dc1_real_assumed_truth.json")) as file:
    truth = json.load(file)
TATT = {"roman_A2_1": 0.5, "roman_BTA_1": 1.0}
MAGNIFIED = {f"roman_BMAG_{i}": 0.3*i for i in range(1, 9)}
COVARIANCES = (  # The label, the configuration's sections, the parameters moved, and the covariance's choices.
    ("default", {}, {}, {}),
    ("alignments in every part (`alignments: linear`)", {}, {}, {"alignments": "linear"}),
    ("the same, with TATT's terms (`alignments: tatt`)", {"tracers": {"IA_model": 1}}, TATT, {"alignments": "tatt"}),
    ("nonlinear bias (`nonlinear_bias: tree_level`)", {}, {f"roman_B2_{i}": 0.5 for i in range(1, 9)},
     {"nonlinear_bias": "tree_level"}))


def model_with(**sections):
    config = Config.from_dataset(FOLDER, "dc1.dataset", **sections)
    model = Model.from_config(config)
    return model, Likelihood.from_config(config, model.layout).mask


if "vector" in PARTS:
    points = [dict(truth, omegam=truth["omegam"] + 1e-4*k, roman_B1_1=truth["roman_B1_1"] + 1e-4*k,
                   roman_DZ_S1=truth["roman_DZ_S1"] + 1e-6*k) for k in range(2)]
    tables = [likelihood_tables(p) for p in points]
    print("| Vector | Time (ms) | Of the default |\n|---|---|---|")
    first = None
    for label, sections, more, wrap in (
            ("default", {}, {}, None),
            ("smooth (`nonlimber_tolerance` 0, `source_edge` 3.99)",
             {"accuracy": {"nonlimber_tolerance": 0, "source_edge": 3.99}}, {}, None),
            ("`sky: flat`", {"layout": {"sky": "flat"}}, {}, None),
            ("`angular_bins: centers`", {"layout": {"angular_bins": "centers"}}, {}, None),
            ("the lenses' magnification", {}, MAGNIFIED, None),
            ("TATT", {"tracers": {"IA_model": 1}}, TATT, None),
            ("gravity (mu0, sigma0), its tables included", {}, {}, {"mu0": 0.05, "sigma0": 0.05})):
        model, mask = model_with(**sections)
        spent = []
        for k in range(12):
            start = time.perf_counter()
            given = tables[k % 2] if wrap is None else GravityProvider(tables[k % 2], wrap)
            model.update({**points[k % 2], **more}, given)
            model.compute_data_vector(mask)
            spent.append(time.perf_counter() - start)
        least = min(spent[2:])
        first = first or least
        print(f"| {label} | {1e3*least:.0f} | {least/first:.2f} |", flush=True)

if "covariance" in PARTS:
    cold = dict(truth, mnu=0.0)
    tables = likelihood_tables(cold)
    print("| Covariance, `low=True` | Time (s) | Of the default |\n|---|---|---|")
    first = None
    for label, sections, more, choices in COVARIANCES:
        model, _ = model_with(**sections)
        model.update({**cold, **more}, tables)
        cov = covariance_from_model(model, {**cold, **more}, tables, low=True, choices=choices)
        start = time.perf_counter()
        cov.compute()
        spent = time.perf_counter() - start
        first = first or spent
        print(f"| {label} | {spent:.1f} | {spent/first:.2f} |", flush=True)
sys.stdout.flush()
os._exit(0)
