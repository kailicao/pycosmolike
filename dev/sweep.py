"""The option sweep: DC1's configuration varied one or two options at a time, each case run through the classes.

Usage: python dev/sweep.py <out folder> [--group GROUP ...] [--only NAME ...] [--inputs DIR] [--list]

  <out>      where each case writes <name>.npz (its arrays) or <name>.json (how it stopped), and <name>.meta.json
             (times, the traceback's last frames: not compared).
  --group    the groups to run (default: every group): "options" (one option at a time, 131 cases), "pairs" (two
             options at a time, 204 cases), "tracers" (the halo model's intrinsic alignments, the HOD galaxy spectra,
             and the luminosity-function alignments, alone and with the other options, 78 cases).
  --only     the cases to run (names from --list). With one case in all, it runs in this process; with several, each
             runs in a process of its own (the package keeps global state).
  --inputs   the folder of the sweep's own inputs (default: sweep_inputs/ in the inputs' folder), made once by
             dev/sweep_inputs.py.
  --list     print the cases (name, group, what it changes) and exit.

From the repository's top folder, on one thread, with the inputs of tests/README.md (What they need) in the folder
named by PYCOSMOLIKE_DATA; the cases of kind "cov" (not "cov-model") also need the core's checkout on Python's path
(tests/README.md). One case, then every case of two groups, one process each (the first case alone fills a fresh
Numba cache):

  python dev/sweep.py <out> --only real-nla-b1lin
  python dev/sweep.py --list --group pairs tracers | cut -f1 | xargs -P 8 -I{} python dev/sweep.py <out> --only {}

Without --only, the cases of the groups given run one after another, each in a process of its own.

The translation's runner of the same cases is on the branch `legacy`, and dev/sweep_tolerance.py compares the two
runs. This module is also the case table that runner imports: Importing it imports nothing of the package.

Each case is a dict (see `C`): the Config sections it overrides, a modifier of the parameter point, the CAMB tables,
the mask (DC1's likelihood with its chi2, or none: every row), the version, a change to the model before its setup,
steps after the first point (each vector kept), and extra arrays. The parameters of the tracers group are those of
the tests: tests/test_references.py's HALO_IA, tests/params/hod_gx.json, and tests/guards.py's LF_PARAMS, read from
this repository's files.
"""
import ast
import importlib
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------------------------------------------------
# The building blocks
# ---------------------------------------------------------------------------------------------------------------------
REAL, FOURIER = "real", "fourier"
NB = 8  # tomographic bins
GROUPS = ("options", "pairs", "tracers")


def pset(prefix, values):
    return {f"roman_{prefix}{i+1}": float(v) for i, v in enumerate(values)}


def moved(p):
    """The benchmark's second point: B1 and A1 times 1.02, M and DZ_S plus 1e-3, PM_i = 0.1 i."""
    q = {k: (v*1.02 if k.startswith(("roman_B1_", "roman_A1_"))
             else v + 1e-3 if k.startswith(("roman_M", "roman_DZ_S")) else v) for k, v in p.items()}
    q.update({f"roman_PM{i}": 0.1*i for i in range(1, NB + 1)})
    return q


def add(**sets):
    """A params modifier adding per-bin values: add(B2_=[...]) -> roman_B2_1.. ."""
    def f(p):
        q = dict(p)
        for k, v in sets.items():
            q.update(pset(k, v))
        return q
    return f


def scale(prefix, factor=None, shift=None):
    def f(p):
        return {k: (v*factor if factor is not None else v + shift) if k.startswith("roman_" + prefix) else v
                for k, v in p.items()}
    return f


def chain(*mods):
    """Params modifiers applied in order (None skipped)."""
    def f(p):
        for m in mods:
            if m is not None:
                p = m(p)
        return p
    return f


def merge(*sections):
    out = {}
    for sec in sections:
        for k, v in (sec or {}).items():
            out.setdefault(k, {}).update(v)
    return out


TATT = add(A2_=[0.4, -0.8] + [0.0]*6, BTA_=[0.6] + [0.0]*7)
B2 = add(B2_=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
BMAG = add(BMAG_=[-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4])
B3 = add(B3NL_=[0.05*(i + 1) for i in range(NB)])
BK = add(BK_=[0.02*(i + 1) for i in range(NB)])
A1_PER_BIN = add(A1_=[0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1])
DZ_L = add(DZ_L=[0.002*(i - 3) for i in range(NB)])
PM = add(PM=[0.1*(i + 1) for i in range(NB)])


def C(desc, space=REAL, sections=None, mask="dc1", tables=None, params=None, version=None, pre=None, steps=None,
      extra=None, env=None, kind="dv", gaussian=None):
    """A case. sections: Config overrides; mask: "dc1" (the likelihood's, with chi2) or "none" (every row);
    tables: a key of `tables_path`; params: a modifier of the base point, or "truth" for the assumed-truth point;
    version: "dc1" for the June 2025 code; pre(model): a change to the model before its setup; steps: [(params
    modifier, tables key, force)] after the first point, each vector kept; extra(model, like, params): more arrays;
    env: variables set before the package is imported; kind: "dv" (a data vector), "cov" (`Covariance`) or
    "cov-model" (`covariance_from_forecast`), both at low accuracy; gaussian: the covariance's Gaussian part
    (`gaussian_model`'s choices), or None for the settings' own."""
    return dict(desc=desc, space=space, sections=sections or {}, mask=mask, tables=tables, params=params,
                version=version, pre=pre, steps=steps or [], extra=extra, env=env or {}, kind=kind,
                gaussian=gaussian)


def halo_choice(**kw):
    def pre(model):
        for k, v in kw.items():
            setattr(model.halo, k, v)
    return pre


def stretch(model):
    model.lenses.stretch[:NB] = np.linspace(0.95, 1.10, NB)


def baryon_scenario(model):
    model.cosmology.baryons = type(model.cosmology.baryons)("owls_AGN")


def halo_functions(model, like, params):
    """The halo model's functions on a small grid (`Model.halo`: fnu, hb1nu, conc, u_nfw_c, dlognudlogm)."""
    h = model.halo
    a = np.array([0.4, 0.7, 0.95])  # the halo model's functions take 0 < a < 1
    nu = np.array([0.5, 1.0, 2.0, 4.0])
    m = np.array([1e11, 1e13, 1e15])
    k = np.array([0.1, 1.0, 10.0])
    out = {"fnu": np.array([[h.fnu(x, y) for x in nu] for y in a]),
           "hb1nu": np.array([[h.hb1nu(x, y) for x in nu] for y in a]),
           "conc": np.array([[h.conc(x, y) for x in m] for y in a]),
           "dlognudlogm": np.array([[h.dlognudlogm(x, y) for x in m] for y in a])}
    out["u_nfw_c"] = np.array([[h.u_nfw_c(5.0, x, y, 0.8) for x in k] for y in m])
    return out


def cosmology_readers(model, like, params):
    """The cosmology's readers (`Model.cosmology`: chi, growfac, f_growth, p_lin, Pdelta) on a small grid."""
    c = model.cosmology
    a = np.array([0.3, 0.5, 0.8, 1.0])
    k = np.array([1e-3, 1e-2, 0.1, 1.0, 10.0])*c.COVER_H0  # in (c/H0)^-1, as CosmoLike's readers take k
    return {"chi": np.array([c.chi(x) for x in a]), "growfac": np.array([c.growfac(x) for x in a]),
            "f_growth": np.array([c.f_growth(1.0/x - 1.0) for x in a]),
            "p_lin": np.array([[c.p_lin(x, y) for x in k] for y in a]),
            "Pdelta": np.array([[c.Pdelta(x, y) for x in k] for y in a])}


def baryon_pca(model, like, params):
    q = dict(params, roman_BARYON_Q1=1.5, roman_BARYON_Q2=-0.7, roman_BARYON_Q3=0.3, roman_BARYON_Q4=2.0)
    Q = like.baryon_amplitudes(q, model.cfg.tracers.param_prefix)
    dv = model.compute_data_vector(like.mask)
    dvb = like.add_baryon_pcs(dv, Q)
    return {"Q": np.array(Q), "dv_baryons": dvb, "chi2_baryons": np.array(float(like.chi2(dvb)))}


def mask_cuts(model, like, params):
    """The vector under masks other than DC1's: scale cuts (the first three angular bins of every row), a probe
    block masked whole (w: DataVector skips its sums), and every entry masked."""
    lay = model.layout
    nt = lay.nbins
    cut = like.mask.copy().reshape(-1, nt)
    cut[:, :3] = 0
    now = like.mask.copy()
    now[int(lay.starts[2]):] = 0
    return {"dv_cut": model.compute_data_vector(cut.ravel()), "dv_no_w": model.compute_data_vector(now),
            "dv_none_kept": model.compute_data_vector(np.zeros_like(like.mask))}


def abstract_provider(model, like, params):
    base = type(model.cosmology.provider).__mro__[1]  # Provider, the base class of the model's TablesProvider
    model.update(params, base())  # the base class's hook: tables() raises NotImplementedError
    return {}


def two_models(model, like, params):
    """A second Model of the same configuration takes the globals; the first raises until activate()."""
    other = type(model).from_config(model.cfg)
    other.update(params, model.cosmology.last_tables)
    dv2 = other.compute_data_vector(like.mask if like is not None else None)
    model.activate()
    return {"dv_other": dv2, "dv_after_activate": model.compute_data_vector(like.mask if like is not None else None)}


def _assigned(path, name):
    """The value of a top-level assignment `name = ...` in one of this repository's scripts, evaluated alone."""
    tree = ast.parse(open(os.path.join(REPO, path)).read())
    keep = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(x, "id", "") == name for x in n.targets)]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), name, "exec"), ns)
    return ns[name]


HALO_IA = _assigned(os.path.join("tests", "test_references.py"), "HALO_IA")
LF_PARAMS = _assigned(os.path.join("tests", "guards.py"), "LF_PARAMS")
HOD = json.load(open(os.path.join(REPO, "tests", "params", "hod_gx.json")))


def halo_params(p):
    return dict(p, **{f"roman_{k}": v for k, v in HALO_IA.items()})


def hod_params(p):
    return dict(p, **HOD)


def lf_params(p):
    return dict(p, **LF_PARAMS)


# ---------------------------------------------------------------------------------------------------------------------
# The cases
# ---------------------------------------------------------------------------------------------------------------------
CASES = {}


def case(group, name, *args, **kw):
    assert name not in CASES, name
    CASES[name] = C(*args, **kw)
    CASES[name]["group"] = group


def define_options():
    """One option at a time."""
    def c(name, *args, **kw):
        case("options", name, *args, **kw)
    # Baselines and cache paths.
    c("real-base", "DC1 real space (xi+-, gamma_t, w), ML point, the likelihood's mask; chi2")
    c("real-nomask", "DC1 real space, no mask: every row computed", mask="none")
    c("real-seq-nuisance", "base, then the nuisance parameters moved (the benchmark's second point), then back",
      steps=[(moved, None, False), (None, None, False)])
    c("real-seq-cosmo", "base, then the second cosmology's tables, then back", mask="none",
      steps=[(None, "cosmo2", False), (None, None, False)])
    c("real-seq-force", "base, then the same point with force=True (every cache recomputed)",
      steps=[(None, None, True)])
    c("real-two-models", "a second Model takes the globals; the first is reactivated", extra=two_models)
    c("fourier-base00", "DC1 Fourier space, non-Limber gs and gg (zref2 tables), mask; chi2", space=FOURIER)
    c("fourier-limber11", "Fourier, Limber gs and gg (zref1 tables, as the standard test)", space=FOURIER,
      tables="ml_f1", sections={"twopoint": {"adopt_limber_gs": 1, "adopt_limber_gg": 1}})
    c("fourier-limber10", "Fourier, Limber gs only", space=FOURIER,
      sections={"twopoint": {"adopt_limber_gs": 1, "adopt_limber_gg": 0}})
    c("fourier-limber01", "Fourier, Limber gg only", space=FOURIER,
      sections={"twopoint": {"adopt_limber_gs": 0, "adopt_limber_gg": 1}})
    c("fourier-nomask", "Fourier, no mask", space=FOURIER, mask="none")
    c("fourier-seq-nuisance", "Fourier, then the nuisance moved", space=FOURIER, steps=[(moved, None, False)])

    # Probes (layout.probes), every set the layout allows, in both spaces; no mask (the DC1 mask is 3x2pt's).
    for sp in (REAL, FOURIER):
        for pr in ("xi", "gammat", "wtheta", "2x2pt", "xi_ggl", "xi_gg"):
            c(f"{sp}-probe-{pr}", f"{sp} space, layout.probes {pr}", space=sp, mask="none",
              sections={"layout": {"probes": pr}})
    c("real-probe-2x2pt_ss_sg", "layout.probes 2x2pt_ss_sg (the flags of xi_ggl)", mask="none",
      sections={"layout": {"probes": "2x2pt_ss_sg"}})
    c("real-probe-5x2pt", "layout.probes 5x2pt (CMB lensing: refused)", mask="none",
      sections={"layout": {"probes": "5x2pt"}})

    # Layout.
    c("real-ntheta20", "layout.n_theta 20", mask="none", sections={"layout": {"n_theta": 20}})
    c("real-theta-range", "layout.theta 1 to 400 arcmin", mask="none",
      sections={"layout": {"theta_min_arcmin": 1.0, "theta_max_arcmin": 400.0}})
    c("real-ggl-exclude-none", "layout.ggl_exclude []", mask="none", sections={"layout": {"ggl_exclude": []}})
    c("real-ggl-exclude-more", "layout.ggl_exclude with 5 pairs", mask="none",
      sections={"layout": {"ggl_exclude": [[0, 1], [5, 0], [6, 0], [7, 0], [7, 1]]}})
    c("real-ggl-exclude-bad", "layout.ggl_exclude [[9, 0]] (outside the bins)", mask="none",
      sections={"layout": {"ggl_exclude": [[9, 0]]}})
    c("fourier-ncl20", "Fourier, layout.n_cl 20", space=FOURIER, mask="none", sections={"layout": {"n_cl": 20}})
    c("fourier-lrange", "Fourier, l_min 20, l_max 3000, l_max_shear 3000", space=FOURIER, mask="none",
      sections={"layout": {"l_min": 20, "l_max": 3000, "l_max_shear": 3000}})
    c("fourier-lmax-shear1000", "Fourier, l_max_shear 1000 (C_EE 0 above)", space=FOURIER,
      sections={"layout": {"l_max_shear": 1000}})

    # Survey: the n(z) reconstruction and the bins.
    for f in (3, 5, 7):
        c(f"real-akima-f{f}", f"survey.photoz_histogram_akima 1, factor {f}",
          sections={"survey": {"photoz_histogram_akima": 1, "photoz_histogram_akima_factor": f}})
    c("real-interp1", "survey.photoz_interpolation_type 1 (linear)",
      sections={"survey": {"photoz_interpolation_type": 1}})
    c("real-interp2", "survey.photoz_interpolation_type 2 (Steffen)",
      sections={"survey": {"photoz_interpolation_type": 2}})
    c("real-zmid1", "survey.photoz_zmid_convention 1", sections={"survey": {"photoz_zmid_convention": 1}})
    c("real-ntomo4", "lens_ntomo 4, source_ntomo 4, ggl_exclude []", mask="none",
      sections={"survey": {"lens_ntomo": 4, "source_ntomo": 4}, "layout": {"ggl_exclude": []}})
    c("real-lens-ntomo6", "lens_ntomo 6 with 8 source bins, ggl_exclude []", mask="none",
      sections={"survey": {"lens_ntomo": 6}, "layout": {"ggl_exclude": []}})
    c("fourier-zmid1", "Fourier, photoz_zmid_convention 1", space=FOURIER,
      sections={"survey": {"photoz_zmid_convention": 1}})

    # Accuracy.
    c("real-acc-boost2", "accuracy.accuracy_boost 2.0", sections={"accuracy": {"accuracy_boost": 2.0}})
    c("real-acc-boost0.75", "accuracy.accuracy_boost 0.75", sections={"accuracy": {"accuracy_boost": 0.75}})
    c("real-hdi1", "accuracy.integration_accuracy 1", sections={"accuracy": {"integration_accuracy": 1}})
    c("real-lmax50000", "accuracy.lmax 50000", sections={"accuracy": {"lmax": 50000}})
    c("real-fpt0.5", "accuracy.fpt_internal_boost 0.5 (no one-loop term in DC1: no effect expected)",
      sections={"accuracy": {"fpt_internal_boost": 0.5}})
    c("real-nlboost2", "accuracy.nonlimber_boost 2.0", sections={"accuracy": {"nonlimber_boost": 2.0}})
    c("real-acc-bad", "accuracy.accuracy_boost 0 (refused)", sections={"accuracy": {"accuracy_boost": 0.0}})
    c("fourier-acc-boost2", "Fourier, accuracy_boost 2.0", space=FOURIER,
      sections={"accuracy": {"accuracy_boost": 2.0}})
    c("fourier-nlboost2", "Fourier, nonlimber_boost 2.0", space=FOURIER,
      sections={"accuracy": {"nonlimber_boost": 2.0}})
    c("fourier-hdi1", "Fourier, integration_accuracy 1", space=FOURIER,
      sections={"accuracy": {"integration_accuracy": 1}})

    # The version toggle.
    c("real-dc1", 'cosmolike_version "dc1" (its CAMB 1.5.9 tables)', version="dc1", tables="dc1_real")
    c("real-dc1-limber-gg1", '"dc1" with adopt_limber_gg 1', version="dc1", tables="dc1_real",
      sections={"twopoint": {"adopt_limber_gg": 1}})
    c("fourier-dc1", 'Fourier, "dc1"', space=FOURIER, version="dc1", tables="dc1_f")
    c("fourier-dc1-limber11", 'Fourier, "dc1", Limber gs and gg', space=FOURIER, version="dc1", tables="dc1_f",
      sections={"twopoint": {"adopt_limber_gs": 1, "adopt_limber_gg": 1}})
    c("real-dc1-acc-boost2", '"dc1" with accuracy_boost 2.0', version="dc1", tables="dc1_real",
      sections={"accuracy": {"accuracy_boost": 2.0}})

    # Real-space Limber.
    c("real-limber-gs1", "twopoint.adopt_limber_gs 1", sections={"twopoint": {"adopt_limber_gs": 1}})
    c("real-limber-gg1", "twopoint.adopt_limber_gg 1", sections={"twopoint": {"adopt_limber_gg": 1}})
    c("real-limber-11", "both Limber", sections={"twopoint": {"adopt_limber_gs": 1, "adopt_limber_gg": 1}})
    c("real-limber-bad", "twopoint.adopt_limber_gg 2 (refused)", sections={"twopoint": {"adopt_limber_gg": 2}})

    # Cosmology.
    c("real-linear", "cosmology.linear true", sections={"cosmology": {"linear": True}})
    c("fourier-linear", "Fourier, cosmology.linear true", space=FOURIER, sections={"cosmology": {"linear": True}})
    c("real-cosmo2", "second cosmology: As, ns, H0, omegab, omegam, mnu 0.10 eV all moved", tables="cosmo2")
    c("real-cosmo2-mnu0", "second cosmology, massless neutrinos", tables="cosmo2_mnu0")
    c("real-cosmo2-w0wa", "second cosmology, w0 -0.9, wa -0.3 (in CAMB's tables)", tables="cosmo2_w0wa")
    c("real-truth", "the assumed-truth point (camb_dc1_real_truth.npz, its params file)", tables="truth",
      params="truth")
    c("real-nocb", "ML tables without P_cb (lnP_linear_cb empty)", tables="nocb")
    c("fourier-cosmo2", "Fourier, second cosmology (Fourier grids)", space=FOURIER, tables="cosmo2_f")
    c("cosmo-readers", "the cosmology's readers chi, growfac, f_growth, p_lin, Pdelta", mask="none",
      extra=cosmology_readers)
    c("cosmo-readers-cosmo2", "the readers at the second cosmology", mask="none", tables="cosmo2",
      extra=cosmology_readers)
    c("cosmo-readers-linear", "the readers with cosmology.linear true", mask="none",
      sections={"cosmology": {"linear": True}}, extra=cosmology_readers)
    c("real-baryon-scenario", "cosmology.baryons a scenario (owls_AGN)", pre=baryon_scenario)
    c("provider-base", "the Provider base class as the provider", mask="none", extra=abstract_provider)

    # Intrinsic alignments.
    c("real-ia-evol0", "tracers.IA_redshift_evolution 0 (no IA)", sections={"tracers": {"IA_redshift_evolution": 0}})
    c("real-ia-evol1", "IA_redshift_evolution 1 (NLA with luminosity function)",
      sections={"tracers": {"IA_redshift_evolution": 1}})
    c("real-ia-evol2", "IA_redshift_evolution 2 (per bin), A1 per bin", params=A1_PER_BIN,
      sections={"tracers": {"IA_redshift_evolution": 2}})
    c("real-ia-bad", "IA_redshift_evolution 4 (refused)", sections={"tracers": {"IA_redshift_evolution": 4}})
    c("real-tatt", "tracers.IA_model 1 (TATT), A2 and BTA set", params=TATT, sections={"tracers": {"IA_model": 1}})
    c("real-tatt-evol2", "TATT with IA_redshift_evolution 2", params=lambda p: TATT(A1_PER_BIN(p)),
      sections={"tracers": {"IA_model": 1, "IA_redshift_evolution": 2}})
    c("real-tatt-fpt0.5", "TATT with fpt_internal_boost 0.5", params=TATT,
      sections={"tracers": {"IA_model": 1}, "accuracy": {"fpt_internal_boost": 0.5}})
    c("real-tatt-code1", "TATT with IA_code 1 (Python FAST-PT tables, not given)", params=TATT,
      sections={"tracers": {"IA_model": 1, "IA_code": 1}})
    c("real-nla-code1", "NLA with IA_code 1 (falls back to 0)", sections={"tracers": {"IA_code": 1}})
    c("real-halo-ia", "tracers.include_halo_IA 1", sections={"tracers": {"include_halo_IA": 1}})
    c("fourier-tatt", "Fourier, TATT", space=FOURIER, params=TATT, sections={"tracers": {"IA_model": 1}})

    # Galaxy bias and magnification.
    for b in (1, 2, 3, 4):
        c(f"real-b1-model{b}", f"bias_model b1 = {b}", sections={"tracers": {"bias_model": [b, 0, 0, 1, 0, 0]}})
    c("real-b2", "b2 per bin nonzero (one-loop terms; bs2 from b1)", params=B2)
    c("real-b2-model1", "bias_model b2 = 1 (from b1)", params=B2,
      sections={"tracers": {"bias_model": [0, 1, 0, 1, 0, 0]}})
    c("real-bs2-model1", "bias_model bs2 = 1 (from b1)", params=B2,
      sections={"tracers": {"bias_model": [0, 0, 1, 1, 0, 0]}})
    c("real-b3", "b3nl per bin nonzero", params=B3)
    c("real-b3-model0", "bias_model b3 = 0 (per bin) with b3nl nonzero", params=B3,
      sections={"tracers": {"bias_model": [0, 0, 0, 0, 0, 0]}})
    c("real-bk", "bK per bin nonzero", params=BK)
    c("real-bmag", "magnification on: bmag per bin nonzero", params=BMAG)
    c("real-b2-fpt0.5", "b2 nonzero with fpt_internal_boost 0.5", params=B2,
      sections={"accuracy": {"fpt_internal_boost": 0.5}})
    c("real-b2-bmag-tatt", "b2, bmag, and TATT together", params=lambda p: TATT(BMAG(B2(p))),
      sections={"tracers": {"IA_model": 1}})
    c("real-hod-gx", "tracers.include_HOD_GX 1", sections={"tracers": {"include_HOD_GX": 1}})
    c("real-hod-gx-mf1", "include_HOD_GX 1 with the Tinker 2008 mass function",
      sections={"tracers": {"include_HOD_GX": 1}}, pre=halo_choice(mass_function=1))
    c("fourier-b2", "Fourier, b2 nonzero", space=FOURIER, params=B2)
    c("fourier-bmag", "Fourier, magnification on", space=FOURIER, params=BMAG)
    c("real-bias-bad", "bias_model with 21 entries (refused: at most 20)", sections={"tracers": {"bias_model": [0]*21}})
    c("real-bias-11", "bias_model with 11 entries (allowed up to 20; b3 model 0)",
      sections={"tracers": {"bias_model": [0]*11}})
    c("real-b2-b3", "b2 and b3nl nonzero, default b3 model 1 (b3 from b1: b3nl not read)", params=lambda p: B3(B2(p)))
    c("real-b2-b3-model0", "b2 and b3nl nonzero, bias_model b3 = 0 (per bin: b3nl read; model 1 derives b3 from b1)",
      params=lambda p: B3(B2(p)), sections={"tracers": {"bias_model": [0, 0, 0, 0, 0, 0]}})
    c("real-b2-bk", "b2 and bK nonzero together", params=lambda p: BK(B2(p)))

    # The halo model's choices (`Model.halo`) through its functions.
    c("halo-default", "halo functions, default choices", mask="none", extra=halo_functions)
    c("halo-mf1", "halo functions, mass function Tinker 2008", mask="none", extra=halo_functions,
      pre=halo_choice(mass_function=1))
    c("halo-bias1", "halo functions, halo bias Sheth-Mo-Tormen 2001", mask="none", extra=halo_functions,
      pre=halo_choice(halo_bias=1))
    c("halo-conc1", "halo functions, concentration Duffy 2008", mask="none", extra=halo_functions,
      pre=halo_choice(concentration=1))

    # Nuisance parameters.
    c("real-nuis-moved", "nuisance moved (the benchmark's second point), fresh process", params=moved)
    c("real-shear-m", "shear calibration M_i moved by 0.01", params=scale("M", shift=0.01))
    c("real-dz-s", "source photo-z shifts DZ_S moved by 0.005 (lenses tied to them)", params=scale("DZ_S", shift=0.005))
    c("real-pm", "point mass PM_i = 0.1 i", params=PM)
    c("real-b1-moved", "B1 times 1.05", params=scale("B1_", factor=1.05))
    c("real-a1-moved", "A1_1 and A1_2 moved", params=lambda p: dict(p, roman_A1_1=0.3, roman_A1_2=0.5))
    c("real-lens-dzl", "tracers.lens_photoz_param DZ_L, lens shifts of their own", params=DZ_L,
      sections={"tracers": {"lens_photoz_param": "DZ_L"}})
    c("real-lens-stretch", "lens photo-z stretch 0.95 to 1.10 (GalaxyDensity.stretch)", pre=stretch)
    c("real-prefix", 'tracers.param_prefix "x_" (no parameter found: the defaults)',
      sections={"tracers": {"param_prefix": "x_"}})
    c("real-nan-param", "a NaN nuisance parameter (refused)", params=lambda p: dict(p, roman_M3=float("nan")))
    c("fourier-nuis-moved", "Fourier, nuisance moved", space=FOURIER, params=moved)
    c("fourier-pm", "Fourier, point mass on (not in Fourier space)", space=FOURIER, params=PM)

    # The likelihood. The file name is taken in the sweep's inputs folder (`case_sections`).
    c("real-baryon-pca", "likelihood.use_baryon_pca with 4 components (baryon_pcs.txt of the sweep's inputs)",
      sections={"likelihood": {"use_baryon_pca": True, "baryon_pca_file": "baryon_pcs.txt"}}, extra=baryon_pca)
    c("real-baryon-pca-nofile", "use_baryon_pca without a file (refused)",
      sections={"likelihood": {"use_baryon_pca": True}})
    c("real-mask-cuts", "other masks: theta bins 0-2 cut from every block; the w block masked whole; all masked",
      extra=mask_cuts)
    c("real-io-npy", "PYCOSMOLIKE_IO=npy (tables and inverse from binary copies in <out>/tables)",
      env={"PYCOSMOLIKE_IO": "npy"})

    # The covariance at low accuracy (COV_LOW=1; forecast.roman_dc1_settings).
    c("cov-low", "Covariance at COV_LOW (forecast.roman_dc1_settings)", kind="cov")
    c("cov-low-model", "covariance_from_forecast at COV_LOW (its survey as a Model)", kind="cov-model")
    c("cov-low-nla-nonlimber", "Covariance at COV_LOW, Gaussian part non-Limber with NLA (A1 0.5)", kind="cov",
      gaussian={"nonlimber": True, "ia": "NLA", "A1": 0.5})


IA = {  # name: (sections, params)
    "nla": ({}, None),
    "ia0": ({"tracers": {"IA_redshift_evolution": 0}}, None),
    "ia2": ({"tracers": {"IA_redshift_evolution": 2}}, A1_PER_BIN),
    "tatt": ({"tracers": {"IA_model": 1}}, TATT),
    "tatt2": ({"tracers": {"IA_model": 1, "IA_redshift_evolution": 2}}, chain(A1_PER_BIN, TATT)),
}
BIAS = {  # name: (sections, params)
    "b1lin": ({}, None),
    "b1m2": ({"tracers": {"bias_model": [2, 0, 0, 1, 0, 0]}}, None),
    "b1m4": ({"tracers": {"bias_model": [4, 0, 0, 1, 0, 0]}}, None),
    "b2": ({}, B2),
    "b2m1": ({"tracers": {"bias_model": [0, 1, 0, 1, 0, 0]}}, B2),
    "bs2m1": ({"tracers": {"bias_model": [0, 0, 1, 1, 0, 0]}}, B2),
    "b2b3m0": ({"tracers": {"bias_model": [0, 0, 0, 0, 0, 0]}}, chain(B2, B3)),
    "b2bk": ({}, chain(B2, BK)),
    "bmag": ({}, BMAG),
    "b2bmag": ({}, chain(B2, BMAG)),
}
LIMBER = {"l00": (0, 0), "l10": (1, 0), "l01": (0, 1), "l11": (1, 1)}
PROBES = ("xi", "gammat", "wtheta", "2x2pt", "xi_ggl", "xi_gg", "3x2pt")
TABLES = {"cosmo2": "cosmo2", "w0wa": "cosmo2_w0wa", "mnu0": "cosmo2_mnu0"}


def define_pairs():
    """Two options at a time, where a mistake in how options combine would hide."""
    def c(name, *args, **kw):
        case("pairs", name, *args, **kw)
    # Each IA model with each bias model, real space with the DC1 mask (chi2 too).
    for ia, (ias, iap) in IA.items():
        for b, (bs, bp) in BIAS.items():
            if ia == "nla" and b == "b1lin":
                c("real-nla-b1lin", "the base (NLA, linear bias): the pairs' own baseline")
                continue
            c(f"real-{ia}-{b}", f"real space, IA {ia} with bias {b}", sections=merge(ias, bs), params=chain(iap, bp))
    # Each probe selection with each Limber choice, in both spaces; no mask (the DC1 mask is 3x2pt's).
    for sp in (REAL, FOURIER):
        for pr in PROBES:
            for ln, (gs, gg) in LIMBER.items():
                sec = {"twopoint": {"adopt_limber_gs": gs, "adopt_limber_gg": gg}}
                if pr != "3x2pt":
                    sec["layout"] = {"probes": pr}
                tables = "ml_f1" if (sp == FOURIER and (gs, gg) == (1, 1)) else None
                c(f"{sp}-{pr}-{ln}", f"{sp} space, probes {pr}, Limber gs {gs} gg {gg}", space=sp, mask="none",
                  sections=sec, tables=tables)
    # IA and bias models in Fourier space (mask, chi2).
    for ia in ("ia0", "ia2", "tatt", "tatt2"):
        for b in ("b1lin", "b1m2", "b2", "b2bk", "bmag", "b2bmag"):
            ias, iap = IA[ia]
            bs, bp = BIAS[b]
            c(f"fourier-{ia}-{b}", f"Fourier space, IA {ia} with bias {b}", space=FOURIER, sections=merge(ias, bs),
              params=chain(iap, bp))
    for b in ("b1m2", "b2", "b2bk", "bmag", "b2bmag"):
        bs, bp = BIAS[b]
        c(f"fourier-nla-{b}", f"Fourier space, NLA with bias {b}", space=FOURIER, sections=bs, params=bp)
    # The cosmology's variations with each model ("bmag" is b2 with bmag).
    models = {"tatt": IA["tatt"], "ia2": IA["ia2"], "b2": BIAS["b2"], "bmag": BIAS["b2bmag"], "b2b3m0": BIAS["b2b3m0"]}
    for t, tk in TABLES.items():
        for m, (ms, mp) in models.items():
            c(f"real-{t}-{m}", f"tables {t} with model {m}", tables=tk, sections=ms, params=mp)
    for m, (ms, mp) in models.items():
        c(f"real-linear-{m}", f"cosmology.linear true with model {m}",
          sections=merge({"cosmology": {"linear": True}}, ms), params=mp)
        c(f"real-nuis-{m}", f"nuisance moved with model {m}", sections=ms, params=chain(mp, moved))
        c(f"real-dzs-{m}", f"source photo-z shifts moved by 0.005 with model {m}", sections=ms,
          params=chain(mp, scale("DZ_S", shift=0.005)))
        c(f"real-seq-{m}", f"model {m}, then the nuisance moved, then the second cosmology, then back",
          sections=ms, params=mp, mask="none",
          steps=[(chain(mp, moved), None, False), (mp, "cosmo2", False), (mp, None, False)])
        c(f"fourier-cosmo2-{m}", f"Fourier, second cosmology with model {m}", space=FOURIER, tables="cosmo2_f",
          sections=ms, params=mp)
        c(f"real-acc2-{m}", f"accuracy_boost 2.0 with model {m}",
          sections=merge({"accuracy": {"accuracy_boost": 2.0}}, ms), params=mp)
        c(f"real-lensdzl-{m}", f"lens shifts of their own (DZ_L) with model {m}",
          sections=merge({"tracers": {"lens_photoz_param": "DZ_L"}}, ms), params=chain(mp, DZ_L))
        c(f"real-pm-{m}", f"point mass PM_i = 0.1 i with model {m}", sections=ms, params=chain(mp, PM))
    # The "dc1" version with the models.
    for m, (ms, mp) in models.items():
        c(f"real-dc1-{m}", f'"dc1" with model {m}', version="dc1", tables="dc1_real", sections=ms, params=mp)
        c(f"fourier-dc1-{m}", f'Fourier, "dc1" with model {m}', space=FOURIER, version="dc1", tables="dc1_f",
          sections=ms, params=mp)
    # The covariance's Gaussian model at COV_LOW.
    c("cov-low-tatt", "Covariance at COV_LOW, Gaussian part non-Limber with TATT", kind="cov",
      gaussian={"nonlimber": True, "ia": "TATT", "A1": 0.5, "A2": -0.3, "B_TA": 0.4})
    c("cov-low-rsd", "Covariance at COV_LOW, Gaussian part non-Limber with RSD and NLA", kind="cov",
      gaussian={"nonlimber": True, "rsd": True, "ia": "NLA", "A1": 0.5})
    c("cov-low-limber-nla", "Covariance at COV_LOW, Gaussian part Limber with NLA", kind="cov",
      gaussian={"nonlimber": False, "ia": "NLA", "A1": 0.5})
    c("cov-low-model-tatt", "covariance_from_forecast at COV_LOW, Gaussian part non-Limber with TATT",
      kind="cov-model", gaussian={"nonlimber": True, "ia": "TATT", "A1": 0.5, "A2": -0.3, "B_TA": 0.4})


HALO_S = {"tracers": {"include_halo_IA": 1}, "twopoint": {"adopt_limber_gs": 1}}
HOD_S = {"tracers": {"include_HOD_GX": 1}, "twopoint": {"adopt_limber_gs": 1, "adopt_limber_gg": 1}}
LF_S = {"tracers": {"IA_redshift_evolution": 1, "luminosity_function": "GAMA"}, "survey": {"m_lim": 28.0}}


def define_tracers():
    """The halo model's intrinsic alignments (Limber gs, NLA only) and the HOD galaxy spectra (Limber gs and gg),
    each alone and with the other options, and the luminosity-function alignments (w(theta) only; refused with a
    shear probe, as CosmoLike stops)."""
    def c(name, *args, **kw):
        case("tracers", name, *args, **kw)
    variations = [  # (name, description, extra sections, params modifier, tables)
        ("cosmo2", "tables cosmo2", {}, None, "cosmo2"),
        ("w0wa", "tables w0wa", {}, None, "cosmo2_w0wa"),
        ("mnu0", "tables mnu0", {}, None, "cosmo2_mnu0"),
        ("linear", "cosmology.linear true", {"cosmology": {"linear": True}}, None, None),
        ("nuis", "nuisance moved", {}, moved, None),
        ("dzs", "source photo-z shifts moved by 0.005", {}, scale("DZ_S", shift=0.005), None),
        ("acc2", "accuracy_boost 2.0", {"accuracy": {"accuracy_boost": 2.0}}, None, None),
        ("lensdzl", "lens shifts of their own (DZ_L)", {"tracers": {"lens_photoz_param": "DZ_L"}}, DZ_L, None),
        ("pm", "point mass PM_i = 0.1 i", {}, PM, None),
    ]
    for opt, osec, opar in (("haloia", HALO_S, halo_params), ("hod", HOD_S, hod_params)):
        what = "halo-model IA" if opt == "haloia" else "the HOD"
        c(f"real-{opt}", f"{what} alone", sections=osec, params=opar)
        for v, desc, vsec, vpar, tk in variations:
            c(f"real-{opt}-{v}", f"{what} with {desc}", sections=merge(osec, vsec), params=chain(opar, vpar),
              tables=tk)
        c(f"real-{opt}-seq", f"{what}, then the nuisance moved, then the second cosmology, then back", sections=osec,
          params=opar, mask="none",
          steps=[(chain(opar, moved), None, False), (opar, "cosmo2", False), (opar, None, False)])
        c(f"real-{opt}-mf1", f"{what} with the Tinker 2008 mass function", sections=osec, params=opar,
          pre=halo_choice(mass_function=1))
        for b in ("b1m2", "b1m4", "b2", "b2m1", "b2b3m0", "b2bk", "bmag", "b2bmag"):
            bs, bp = BIAS[b]
            c(f"real-{opt}-{b}", f"{what} with bias {b}", sections=merge(osec, bs), params=chain(opar, bp))
        for ia in ("ia0", "ia2"):
            ias, iap = IA[ia]
            c(f"real-{opt}-{ia}", f"{what} with IA {ia}", sections=merge(osec, ias), params=chain(opar, iap))
        for b in ("b1lin", "b2", "bmag"):
            bs, bp = BIAS[b]
            c(f"fourier-{opt}-{b}", f"Fourier space, {what} with bias {b}", space=FOURIER, sections=merge(osec, bs),
              params=chain(opar, bp), tables="ml_f1" if opt == "hod" else None)
    # Halo IA: each probe selection with each Limber gg (gs Limber, as the option needs).
    for pr in PROBES:
        for gg in (0, 1):
            sec = merge(HALO_S, {"twopoint": {"adopt_limber_gg": gg}})
            if pr != "3x2pt":
                sec["layout"] = {"probes": pr}
            c(f"real-haloia-{pr}-gg{gg}", f"halo-model IA, probes {pr}, Limber gg {gg}", mask="none", sections=sec,
              params=halo_params)
    c("real-haloia-tatt", "halo-model IA with TATT (refused, as CosmoLike stops)",
      sections=merge(HALO_S, IA["tatt"][0]), params=chain(halo_params, IA["tatt"][1]))
    # The HOD: each probe selection (gs and gg Limber), TATT where no gs is computed, the halo model's choices.
    for pr in ("gammat", "wtheta", "2x2pt", "xi_ggl", "xi_gg"):
        c(f"real-hod-{pr}", f"the HOD, probes {pr}", mask="none", sections=merge(HOD_S, {"layout": {"probes": pr}}),
          params=hod_params)
    c("real-hod-tatt-xi_gg", "the HOD with TATT on xi and w(theta) (no gs)", mask="none",
      sections=merge(HOD_S, IA["tatt"][0], {"layout": {"probes": "xi_gg"}}), params=chain(hod_params, IA["tatt"][1]))
    c("real-hod-tatt", "the HOD with TATT on 3x2pt (refused: HOD C_l^gs supports NLA only)",
      sections=merge(HOD_S, IA["tatt"][0]), params=chain(hod_params, IA["tatt"][1]))
    c("real-hod-hb1", "the HOD with halo_bias 1", sections=HOD_S, params=hod_params, pre=halo_choice(halo_bias=1))
    c("real-hod-conc1", "the HOD with concentration 1", sections=HOD_S, params=hod_params,
      pre=halo_choice(concentration=1))
    c("real-hod-nonlimber", "the HOD with non-Limber gg (refused: HOD C_l^gg is Limber-only)",
      sections=merge(HOD_S, {"twopoint": {"adopt_limber_gg": 0}}), params=hod_params)
    # The luminosity-function alignments: w(theta) only computes; a shear probe is refused.
    c("real-ia1-wtheta", "IA_redshift_evolution 1 (GAMA, m_lim 28) on w(theta)", mask="none",
      sections=merge(LF_S, {"layout": {"probes": "wtheta"}}), params=lf_params)
    c("fourier-ia1-wtheta", "Fourier, IA_redshift_evolution 1 on w(theta)", space=FOURIER, mask="none",
      sections=merge(LF_S, {"layout": {"probes": "wtheta"}}), params=lf_params)
    c("real-ia1", "IA_redshift_evolution 1 on 3x2pt (refused: IA_NLA_LF TT not supported)", sections=LF_S,
      params=lf_params)


define_options()
define_pairs()
define_tracers()


# ---------------------------------------------------------------------------------------------------------------------
# What both runners share
# ---------------------------------------------------------------------------------------------------------------------
def default_inputs(data):
    return os.path.join(data, "sweep_inputs")


def tables_path(key, data, inputs):
    """The CAMB tables of a key: those of tests/README.md in the inputs' folder `data`, or the sweep's own."""
    return {None: None, "ml_real": os.path.join(data, "camb_dc1_real_ml.npz"),
            "ml_f2": os.path.join(data, "fourier", "camb_ml_zref2.npz"),
            "ml_f1": os.path.join(data, "camb_dc1_fourier_ml.npz"),
            "dc1_real": os.path.join(data, "out", "toggle", "camb_dc1_real_ml_dc1.npz"),
            "dc1_f": os.path.join(data, "out", "toggle", "camb_dc1_fourier_ml_dc1.npz"),
            "truth": os.path.join(data, "camb_dc1_real_truth.npz"),
            "cosmo2": os.path.join(inputs, "camb_cosmo2.npz"),
            "cosmo2_mnu0": os.path.join(inputs, "camb_cosmo2_mnu0.npz"),
            "cosmo2_w0wa": os.path.join(inputs, "camb_cosmo2_w0wa.npz"),
            "cosmo2_f": os.path.join(inputs, "camb_cosmo2_fourier.npz"),
            "nocb": os.path.join(inputs, "camb_ml_nocb.npz")}[key]


def case_sections(case, inputs):
    """The case's Config sections, a file named in them (baryon_pca_file) taken in the sweep's inputs folder."""
    out = {s: dict(kv) for s, kv in case["sections"].items()}
    f = out.get("likelihood", {}).get("baryon_pca_file")
    if f and not os.path.isabs(f):
        out["likelihood"]["baryon_pca_file"] = os.path.join(inputs, f)
    return out


def params_file(case, real):
    """The parameter point's file in tests/params/."""
    if case["params"] == "truth":
        return "dc1_real_assumed_truth.json"
    return "dc1_real_ml.json" if real else "dc1_fourier_ml.json"


def parse(argv):
    """(positional arguments, cases to run, inputs folder or None, list?) from a runner's command line."""
    opts = {"--only": [], "--group": [], "--inputs": []}
    pos, key, listing = [], None, False
    for a in argv:
        if a == "--list":
            listing, key = True, None
        elif a in opts:
            key = a
        else:
            (opts[key] if key else pos).append(a)
    unknown = [g for g in opts["--group"] if g not in GROUPS] + [n for n in opts["--only"] if n not in CASES]
    if unknown:
        raise SystemExit(f"unknown groups or cases: {unknown}")
    names = [n for n, c in CASES.items() if not opts["--group"] or c["group"] in opts["--group"]]
    if opts["--only"]:
        names = [n for n in names if n in opts["--only"]]
    return pos, names, (opts["--inputs"] or [None])[-1], listing


def report(name, status, times):
    print(f"{name}: {status['outcome']}"
          + (f" {status['type']}: {status['message'][:200]} (in {status['function']}, stage {status['stage']})"
             if status["outcome"] != "vector" else f" {times['sizes']}")
          + f"; {times['total']:.1f} s", flush=True)


def save(out, name, status, times, arrays):
    if status["outcome"] == "vector":
        np.savez(os.path.join(out, f"{name}.npz"), **{k: np.asarray(v) for k, v in arrays.items()})
        times["sizes"] = {k: int(np.asarray(v).size) for k, v in arrays.items()}
    else:
        json.dump(status, open(os.path.join(out, f"{name}.json"), "w"), indent=1)
    json.dump(times, open(os.path.join(out, f"{name}.meta.json"), "w"), indent=1)


def failure(e, stage, tree, times):
    """The status of a case that stopped, with the traceback's last frames in `times`."""
    tb = traceback.extract_tb(e.__traceback__)
    times["traceback_last_frames"] = [
        (os.path.relpath(f.filename, tree) if f.filename.startswith(tree) else os.path.basename(f.filename),
         f.lineno, f.name) for f in tb[-6:]]
    return {"outcome": "stub" if isinstance(e, NotImplementedError) else "error", "type": type(e).__name__,
            "message": str(e), "function": tb[-1].name if tb else "", "stage": stage.name, "tree": tree}


class Stage:
    name = "start"


# ---------------------------------------------------------------------------------------------------------------------
# The classes' runner
# ---------------------------------------------------------------------------------------------------------------------
def run_case(out, name, inputs):
    case = CASES[name]
    for k, v in case["env"].items():
        os.environ[k] = v
    if case["env"].get("PYCOSMOLIKE_IO") == "npy":
        os.environ["PYCOSMOLIKE_TABLES"] = os.path.join(out, "tables")
    if case["version"]:
        os.environ["PYCOSMOLIKE_VERSION"] = case["version"]
    if case["kind"].startswith("cov"):
        os.environ["COV_LOW"] = "1"
    sys.path.insert(0, REPO)
    times = {}
    stage = Stage()
    arrays = {}
    t0 = time.perf_counter()
    try:
        stage.name = "import"
        from pycosmolike.config import Config
        from pycosmolike.likelihood import Likelihood
        from pycosmolike.model import Model
        importlib.import_module("pycosmolike.datavector")  # so that a missing module shows
        data = os.environ["PYCOSMOLIKE_DATA"]
        inputs = inputs or default_inputs(data)
        if case["kind"].startswith("cov"):
            arrays = run_cov(case, stage, data)
        else:
            stage.name = "config"
            real = case["space"] == REAL
            folder = os.path.join(data, "dc1_real") if real else os.path.join(data, "fourier", "dc1_fourier")
            sections = {}
            if not real:
                sections["layout"] = {"ggl_exclude": [[7, 0], [7, 1]], "fourier_bands": "centers"}
            for s, kv in case_sections(case, inputs).items():
                sections.setdefault(s, {}).update(kv)
            if case["version"]:
                sections.setdefault("accuracy", {})["cosmolike_version"] = case["version"]
            cfg = Config.from_dataset(folder, "dc1.dataset", **sections)
            params = json.load(open(os.path.join(REPO, "tests", "params", params_file(case, real))))
            if callable(case["params"]):
                params = case["params"](params)
            tkey = case["tables"] or ("ml_real" if real else "ml_f2")
            tables = dict(np.load(tables_path(tkey, data, inputs)))
            stage.name = "setup"
            model = Model(cfg)
            if case["pre"]:
                case["pre"](model)
            model._setup()
            like = None
            mask = None
            if case["mask"] == "dc1":
                stage.name = "likelihood"
                like = Likelihood.from_config(cfg, model.layout)
                like.apply()
                mask = like.mask
            times["setup"] = time.perf_counter() - t0
            stage.name = "update"
            t1 = time.perf_counter()
            model.update(params, tables)
            stage.name = "compute"
            dv = model.compute_data_vector(mask)
            times["first_vector"] = time.perf_counter() - t1
            arrays["dv"] = dv
            if like is not None:
                stage.name = "chi2"
                arrays["chi2"] = np.array(float(like.chi2(dv)))
            for i, (pmod, tk, force) in enumerate(case["steps"]):
                stage.name = f"step{i + 1}"
                p = pmod(params) if pmod else params
                t = dict(np.load(tables_path(tk, data, inputs))) if tk else tables
                model.update(p, t, force=force)
                arrays[f"dv_step{i + 1}"] = model.compute_data_vector(mask)
            if case["extra"]:
                stage.name = "extra"
                arrays.update(case["extra"](model, like, params))
        status = {"outcome": "vector"}
    except BaseException as e:  # noqa: BLE001 (SystemExit too)
        if isinstance(e, KeyboardInterrupt):
            raise
        status = failure(e, stage, REPO, times)
    times["total"] = time.perf_counter() - t0
    save(out, name, status, times, arrays)
    report(name, status, times)


def run_cov(case, stage, data):
    """The covariance at low accuracy with DC1's settings, the Gaussian part's choices taken from the case."""
    import pycosmolike.forecast as forecast
    stage.name = "cov-settings"
    s = forecast.roman_dc1_settings(json.load(open(os.path.join(REPO, "tests", "params", "dc1_real_ml.json"))),
                                    low=bool(os.environ.get("COV_LOW")))
    if case["gaussian"] is not None:
        s["gaussian"] = forecast.gaussian_model(gaussian=case["gaussian"], nsource=len(s["source_density_arcmin2"]))
    stage.name = "cov-setup"
    if case["kind"] == "cov-model":
        cov = forecast.covariance_from_forecast(s, data)
    else:
        cov = forecast.Covariance(s, data)
    stage.name = "cov-compute"
    res = cov.compute()
    return {k: np.asarray(v) for k, v in res.items() if isinstance(v, np.ndarray)}


def main(argv):
    pos, names, inputs, listing = parse(argv)
    if listing:
        for n in names:
            print(f"{n}\t{CASES[n]['group']}\t{CASES[n]['desc']}")
        return 0
    out = os.path.abspath(pos[0])
    os.makedirs(out, exist_ok=True)
    if len(names) == 1:
        run_case(out, names[0], inputs)
        sys.stdout.flush()
        os._exit(0)  # no teardown of the package's global state
    rc = 0
    extra = ["--inputs", inputs] if inputs else []
    for n in names:
        rc |= subprocess.call([sys.executable, os.path.abspath(__file__), out, "--only", n] + extra)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
