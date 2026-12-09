"""The option sweep of the branch `main` (its dev/sweep.py), run through the translation's own interface or a C build.

Usage: python sweep_translation.py <main tree> <out folder> [--iface py|c:VARIANT] [--group GROUP ...]
                                   [--only NAME ...] [--inputs DIR] [--list]

  <main tree>  a checkout of the branch `main`: the case table is its dev/sweep.py, imported from there (never
               copied), with the parameters it reads from that tree's tests/.
  <out>        where each case writes <name>.npz (its arrays, under the same names as main's runner), or <name>.json
               (how it stopped, or {"skipped": reason}), and <name>.meta.json (times, the traceback's last frames, the
               translation's last critical log messages: not compared).
  --iface      the interface, as driver.load takes it: "py" (the translation, the default) or "c:<variant>" (the C
               build in <build>/c-<variant>; in Fourier space, fourier_project.load's <build>/fourier/c-<variant>).
               With a C build, the cases whose setup writes into the translation's own globals (below), or sets
               its version or its tables' format (environment variables a C build does not read), are skipped.
  --group, --only, --inputs, --list   as main's dev/sweep.py (--inputs: default sweep_inputs/ in the build folder).

From this folder, on one thread, with driver.py's variables (PYCOSMOLIKE_BUILD, PYCOSMOLIKE_CHECKOUTS) and CAMB's
folder on PYTHONPATH as tests/README.md says; the covariance cases also need the core's checkout on Python's path
(cov_run.py). One case, then every case of two groups, one process each:

  python sweep_translation.py <main tree> <out> --only real-nla-b1lin
  python sweep_translation.py <main tree> --list --group pairs tracers | cut -f1 | \\
      xargs -P 8 -I{} python sweep_translation.py <main tree> <out> --only {}
  python sweep_translation.py <main tree> <out-c> --iface c:default --only real-b2-bk

main's dev/sweep_tolerance.py compares a run with main's; main's dev/sweep_entries.py compares two runs entry by
entry.

Each case is set up as the tests set up a vector (driver.py's `initialize` and `set_params`; fourier_project.py's
`load` for Fourier space), with each Config key passed to the interface call that main's classes replace: the mapping
is in `setup()` below, one line per call. The halo model's intrinsic alignments and the HOD take their parameters
through the interface's setters (set_nuisance_ia_halo; set_nuisance_hod for each lens bin), when the case's
parameters hold them. The luminosity-function settings have no counterpart in the interface (CosmoLike leaves them
unset), so those cases run with IA_redshift_evolution 1 alone. What the interface does not reach is written as the
classes write it, into the translation's own globals (the halo-model choices, `like.halo_model`; the mask of a case
without the likelihood's mask, the IP singleton's `mask_`; a forced recomputation, `cosmology.random`), or called in
the translation's core interface (`generic_interface`: the lens photo-z stretch, the compiled-in baryon scenario); a
feature only the classes have, and a covariance with a Gaussian model other than cov-low-nla-nonlimber's (the one
this script maps to the core's settings), is {"skipped": reason}.
"""
import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)  # this repository
S = None  # the case table (main's dev/sweep.py), loaded by `load_table`

# The cases with no counterpart in the translation's interface: features only the classes have.
SKIP = {
    "real-two-models": "a second Model and Model.activate() (the classes' ownership of the globals): the translation "
                       "has one set of globals and no model object",
    "provider-base": "the classes' Provider base class and its hook tables(): the translation takes CAMB's arrays "
                     "through set_cosmology, with no provider object",
    "real-baryon-pca-nofile": "the classes' check of likelihood.use_baryon_pca without baryon_pca_file (a "
                              "Likelihood.from_config guard): the translation's interface has no such option",
}
# cov-low-model (covariance_from_forecast: the classes' Model as the forecast's survey) has no counterpart of its own:
# it runs cov_run's initialize_forecast, as cov-low does, which is what covariance_from_forecast replaces.
# The one Gaussian model mapped to the core's settings (cov-low-nla-nonlimber's), as main's gaussian_model resolves it.
GAUSSIAN_NLA = {"nonlimber": True, "ia": "NLA", "A1": 0.5}

# The defaults of main's Config (Config.DEFAULTS): the same values as driver.py.
DEFAULTS = {
    "accuracy": {"accuracy_boost": 1.0, "integration_accuracy": 0, "lmax": 100000, "fpt_internal_boost": 1.0,
                 "nonlimber_boost": 1.0},
    "survey": {"photoz_histogram_akima": 0, "photoz_histogram_akima_factor": 3, "photoz_interpolation_type": 0,
               "photoz_zmid_convention": 0},
    "layout": {"probes": "3x2pt", "ggl_exclude": [[6, 0], [7, 0], [7, 1]]},
    "cosmology": {"linear": False},
    "tracers": {"IA_model": 0, "IA_redshift_evolution": 3, "IA_code": 0, "bias_model": [0, 0, 0, 1, 0, 0],
                "include_HOD_GX": 0, "include_halo_IA": 0, "param_prefix": "roman_", "lens_photoz_param": "DZ_S"},
    "twopoint": {"adopt_limber_gs": 0, "adopt_limber_gg": 0},
    "likelihood": {"use_baryon_pca": False, "baryon_pca_file": ""},
}
COVER_H0 = 2997.92458  # c/H0 in Mpc/h (cosmolike/structs.c, cosmology.coverH0), as main's cosmology_readers.
ORD = np.array([0, 1, 2], dtype=np.int32)
CRITICAL = []  # the translation's critical log messages (its SystemExit carries only the code 1)
HOD_NAMES = ("HOD_LGMMIN_", "HOD_SIGMA_LGM_", "HOD_LGM1_", "HOD_LGM0_", "HOD_ALPHA_", "HOD_FC_")


def load_table(main_tree):
    global S
    spec = importlib.util.spec_from_file_location("sweep", os.path.join(main_tree, "dev", "sweep.py"))
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    for name, case in S.CASES.items():
        if case["kind"].startswith("cov") and case["gaussian"] not in (None, GAUSSIAN_NLA):
            SKIP.setdefault(name, "a Gaussian model of its own: only cov-low-nla-nonlimber's is mapped to the core's "
                                  "settings")
    return S


def needs_translation(case):
    """Why a case cannot run through a C build (its setup writes into the translation's globals, or sets the
    translation's own environment variables), or None."""
    if case["mask"] != "dc1":
        return "no likelihood's mask: the full mask is written into the translation's IP singleton"
    if halo_choices(case):
        return "the halo-model choices are written into the translation's like.halo_model"
    if case["pre"] is S.stretch or case["pre"] is S.baryon_scenario:
        return "the lens stretch or the baryon scenario is set through the translation's generic_interface"
    if any(force for _, _, force in case["steps"]):
        return "a forced recomputation draws the translation's cosmology.random"
    if case["extra"] in (S.cosmology_readers, S.mask_cuts):
        return "the extra arrays are read from the translation's own modules"
    if case["version"] or case["env"]:
        return "the version and the tables' format are the translation's own settings, read from its environment"
    return None


class Stage:
    name = "start"


def config(case, ds, real, inputs):
    """The case's settings: main's defaults, the dataset's binning and n(z), Fourier's ggl_exclude, the case's own."""
    c = {k: dict(v) for k, v in DEFAULTS.items()}
    if real:
        c["layout"].update(n_theta=int(ds["n_theta"]), theta_min_arcmin=float(ds["theta_min_arcmin"]),
                           theta_max_arcmin=float(ds["theta_max_arcmin"]))
    else:
        c["layout"].update(n_cl=int(ds["n_cl"]), l_min=int(float(ds["l_min"])), l_max=int(float(ds["l_max"])),
                           l_max_shear=int(float(ds["l_max_shear"])), ggl_exclude=[[7, 0], [7, 1]])
    c["survey"].update(lens_nz_file=ds["nz_lens_file"], lens_ntomo=int(ds["lens_ntomo"]),
                       source_nz_file=ds["nz_source_file"], source_ntomo=int(ds["source_ntomo"]))
    for s, kv in S.case_sections(case, inputs).items():
        c[s].update(kv)
    return c


def halo_choices(case):
    """The halo-model choices a case's `pre` sets on model.halo (halo_choice's keyword arguments)."""
    pre = case["pre"]
    if pre is not None and pre.__qualname__.startswith("halo_choice"):
        return dict(pre.__closure__[0].cell_contents)
    return {}


def full_mask(gi, structs, N, mask=None):
    """A case without the likelihood's mask: like.Ndata and the IP singleton's mask set as IP::set_mask would set them
    from a file of ones (or of `mask`), the blocks of disabled probes zeroed; no data vector, no covariance."""
    sizes = gi.compute_data_vector_Mx2pt_N_sizes(N, 3)
    starts = gi.compute_data_vector_Mx2pt_N_starts(N, 3, ORD)
    structs.like.Ndata = int(np.sum(sizes))
    m = np.ones(structs.like.Ndata, dtype=np.int32) if mask is None else np.array(mask, dtype=np.int32)
    for slot, p in enumerate((structs.PROBE_SS, structs.PROBE_GS, structs.PROBE_GG)):
        if structs.like.probe[p] == 0:
            m[int(starts[slot]):int(starts[slot]) + int(sizes[slot])] = 0
    ip = gi.IP.get_instance()
    ip.ndata_ = structs.like.Ndata
    ip.mask_ = m
    ip.is_mask_set_ = True


def setup(ci, c, real, case, ds, structs, gi):
    """The likelihood's initialize() (driver.py's order), each Config key to the call main's classes replace."""
    a, sv, lay, tr, tp = c["accuracy"], c["survey"], c["layout"], c["tracers"], c["twopoint"]
    ci.initial_setup()
    for k, v in halo_choices(case).items():  # HaloModel.apply: like.halo_model[0..3] (no interface call)
        structs.like.halo_model[{"mass_function": 0, "halo_bias": 1, "concentration": 2, "profile": 3}[k]] = v
    ci.init_probes(possible_probes=lay["probes"])  # layout.probes
    if real:  # layout.n_theta, theta_min_arcmin, theta_max_arcmin
        ci.init_binning(int(lay["n_theta"]), float(lay["theta_min_arcmin"]), float(lay["theta_max_arcmin"]))
    else:  # layout.n_cl, l_min, l_max, l_max_shear (init_binning_fourier)
        ci.init_binning(int(lay["n_cl"]), int(lay["l_min"]), int(lay["l_max"]), int(lay["l_max_shear"]))
    ci.init_ggl_exclude(np.array(lay["ggl_exclude"], dtype=np.int32).flatten())  # layout.ggl_exclude
    ci.set_log_level_info()
    ci.init_photoz_histogram_akima(enabled=int(sv["photoz_histogram_akima"]),
                                   preparation_factor=int(sv["photoz_histogram_akima_factor"]))
    ci.init_photoz_conventions(interpolation_type=int(sv["photoz_interpolation_type"]),
                               zmid_convention=int(sv["photoz_zmid_convention"]))
    ci.init_fpt_internal_boost(internal_boost=float(a["fpt_internal_boost"]))
    ci.init_nonlimber_accuracy_boost(nonlimber_boost=float(a["nonlimber_boost"]))
    ci.init_adopt_limber_gs(adopt_limber_gs=int(tp["adopt_limber_gs"]))
    ci.init_adopt_limber_gg(adopt_limber_gg=int(tp["adopt_limber_gg"]))
    ci.init_include_HOD_GX(include_HOD_GX=int(tr["include_HOD_GX"]))
    ci.init_include_halo_IA(include_halo_IA=int(tr["include_halo_IA"]))
    ci.init_ntable_lmax(lmax=int(a["lmax"]))
    ci.init_accuracy_boost(accuracy_boost=float(a["accuracy_boost"]),
                           integration_accuracy=int(a["integration_accuracy"]))
    ci.init_cosmo_runmode(is_linear=bool(c["cosmology"]["linear"]))
    ci.init_redshift_distributions_from_files(
        lens_multihisto_file=sv["lens_nz_file"], lens_ntomo=int(sv["lens_ntomo"]),
        source_multihisto_file=sv["source_nz_file"], source_ntomo=int(sv["source_ntomo"]))
    if case["mask"] == "dc1":  # the likelihood's mask, data, and covariance (init_data_Mx2pt_N<N,3>)
        (ci.init_data_real if real else ci.init_data_fourier)(ds["cov_file"], ds["mask_file"], ds["data_file"])
    ci.init_IA(ia_model=int(tr["IA_model"]), ia_redshift_evolution=int(tr["IA_redshift_evolution"]),
               ia_code=int(tr["IA_code"]))
    ci.init_bias(bias_model=np.array(tr["bias_model"], dtype=float))
    if case["mask"] != "dc1":
        full_mask(gi, structs, 0 if real else 1)


def set_point(ci, tables, p, c, gi, case):
    """set_cosmo_related, set_source_related, set_lens_related (driver.py's set_params), with the parameters' prefix
    and the lens photo-z parameter of the configuration, the source parameters over the source bins and the lens
    parameters over the lens bins; then the halo model's alignments and the HOD, where the parameters hold them."""
    ci.set_cosmology(omegam=float(tables["omegam"]), omegab=float(tables["omegab"]),
                     omegan2=float(tables["omegan2"]), H0=float(tables["H0"]), log10k_2D=tables["log10k_2D"],
                     z_2D=tables["z_2D"], lnP_linear=tables["lnP_linear"], lnP_linear_cb=tables["lnP_linear_cb"],
                     lnP_nonlinear=tables["lnP_nonlinear"], G=tables["G"], z_G=tables["z_G"], z_1D=tables["z_1D"],
                     chi=tables["chi"])
    tr = c["tracers"]
    pre, ns, nl = tr["param_prefix"], int(c["survey"]["source_ntomo"]), int(c["survey"]["lens_ntomo"])

    def g(name, d, n):
        return np.array([p.get(f"{pre}{name}{i+1}", d) for i in range(n)], dtype=float)
    ci.set_nuisance_shear_calib(M=g("M", 0, ns))
    ci.set_nuisance_shear_photoz(bias=g("DZ_S", 0, ns))
    ci.set_nuisance_ia(A1=g("A1_", 0, ns), A2=g("A2_", 0, ns), B_TA=g("BTA_", 0, ns))
    ci.set_point_mass(PMV=g("PM", 0, nl))
    ci.set_nuisance_bias(B1=g("B1_", 1, nl), B2=g("B2_", 0, nl), B_MAG=g("BMAG_", 0, nl), B3nl=g("B3NL_", 0, nl),
                         BK=g("BK_", 0, nl))
    ci.set_nuisance_clustering_photoz(bias=g(tr["lens_photoz_param"], 0, nl))
    if case["pre"] is S.stretch:  # GalaxyDensity.stretch: the core's setter, not bound in the Roman interface
        gi.set_nuisance_clustering_photoz_stretch(np.linspace(0.95, 1.10, nl))
    if int(tr["include_halo_IA"]) == 1 and f"{pre}IA_HALO_A1H" in p:
        ci.set_nuisance_ia_halo(
            ia_halo=np.array([p[f"{pre}IA_HALO_A1H"], p[f"{pre}IA_HALO_ETA1H"], p[f"{pre}IA_HALO_ZPIVOT"]]),
            ia_red=np.array([p[f"{pre}IA_RED_{i + 1}"] for i in range(4)]),
            ia_hod=np.array([p[f"{pre}IA_HOD_{i + 1}"] for i in range(6)]))
    if int(tr["include_HOD_GX"]) == 1 and f"{pre}{HOD_NAMES[0]}1" in p:
        for i in range(nl):
            ci.set_nuisance_hod(ni=i, hod=np.array([p[f"{pre}{n}{i + 1}"] for n in HOD_NAMES]),
                                gc=p[f"{pre}HOD_GC_{i + 1}"])


# The extras: the same arrays as main's, from the translation's functions.
def extra_cosmology(ci, ctx):
    from pycosmolike.legacy.cosmolike import cosmo3D
    a = np.array([0.3, 0.5, 0.8, 1.0])
    k = np.array([1e-3, 1e-2, 0.1, 1.0, 10.0])*COVER_H0
    return {"chi": np.array([cosmo3D.chi(x) for x in a]), "growfac": np.array([cosmo3D.growfac(x) for x in a]),
            "f_growth": np.array([cosmo3D.f_growth(1.0/x - 1.0) for x in a]),
            "p_lin": np.array([[cosmo3D.p_lin(x, y) for x in k] for y in a]),
            "Pdelta": np.array([[cosmo3D.Pdelta(x, y) for x in k] for y in a])}


def extra_halo(ci, ctx):
    a = np.array([0.4, 0.7, 0.95])
    nu = np.array([0.5, 1.0, 2.0, 4.0])
    m = np.array([1e11, 1e13, 1e15])
    k = np.array([0.1, 1.0, 10.0])
    out = {"fnu": np.array([[ci.fnu(x, y) for x in nu] for y in a]),
           "hb1nu": np.array([[ci.hb1nu(x, y) for x in nu] for y in a]),
           "conc": np.array([[ci.conc(x, y) for x in m] for y in a]),
           "dlognudlogm": np.array([[ci.dlognudlogm(x, y) for x in m] for y in a])}
    out["u_nfw_c"] = np.array([[ci.u_nfw_c(5.0, x, y, 0.8) for x in k] for y in m])
    return out


def extra_baryon_pca(ci, ctx):
    q = dict(ctx["params"], roman_BARYON_Q1=1.5, roman_BARYON_Q2=-0.7, roman_BARYON_Q3=0.3, roman_BARYON_Q4=2.0)
    pre = ctx["cfg"]["tracers"]["param_prefix"]
    Q = [float(q.get(f"{pre}BARYON_Q{i + 1}", 0)) for i in range(4)]  # Likelihood.baryon_amplitudes, 4 components
    ci.set_baryon_pcs(eigenvectors=np.loadtxt(ctx["cfg"]["likelihood"]["baryon_pca_file"]))
    dvb = np.array(ci.compute_data_vector_masked_with_baryon_pcs(Q))
    return {"Q": np.array(Q), "dv_baryons": dvb, "chi2_baryons": np.array(float(ci.compute_chi2(dvb)))}


def extra_mask_cuts(ci, ctx):
    gi = ctx["gi"]
    ip = gi.IP.get_instance()
    base = ip.get_mask_2()
    nt = int(ctx["cfg"]["layout"]["n_theta"])
    starts = gi.compute_data_vector_Mx2pt_N_starts(0, 3, ORD)
    cut = base.copy().reshape(-1, nt)
    cut[:, :3] = 0
    now = base.copy()
    now[int(starts[2]):] = 0
    out = {}
    for key, m in (("dv_cut", cut.ravel()), ("dv_no_w", now), ("dv_none_kept", np.zeros_like(base))):
        ip.mask_ = np.array(m, dtype=np.int32)
        out[key] = np.array(ci.compute_data_vector_masked())
    ip.mask_ = base
    return out


def run_case(main_tree, out, name, iface, inputs):
    case = S.CASES[name]
    times = {}
    why = SKIP.get(name) or (needs_translation(case) if iface != "py" else None)
    if why:
        json.dump({"skipped": why}, open(os.path.join(out, f"{name}.json"), "w"), indent=1)
        json.dump(times, open(os.path.join(out, f"{name}.meta.json"), "w"), indent=1)
        print(f"{name}: skipped", flush=True)
        return
    for k, v in case["env"].items():
        os.environ[k] = v
    if case["env"].get("PYCOSMOLIKE_IO") == "npy":
        os.environ["PYCOSMOLIKE_TABLES"] = os.path.join(out, "tables")
    if case["version"]:
        os.environ["PYCOSMOLIKE_VERSION"] = case["version"]
    if case["kind"].startswith("cov"):
        os.environ["COV_LOW"] = "1"
    sys.path.insert(0, REPO)
    stage = Stage()
    arrays = {}
    t0 = time.perf_counter()
    try:
        stage.name = "import"
        import driver
        from pycosmolike.legacy import log as L
        orig = L.spdlog_critical

        def critical(fmt, *args):
            try:
                CRITICAL.append(fmt.format(*args))
            except Exception:  # noqa: BLE001
                CRITICAL.append(f"{fmt} {args}")
            orig(fmt, *args)
        L.spdlog_critical = critical
        from pycosmolike.legacy.cosmolike import generic_interface as gi
        from pycosmolike.legacy.cosmolike import structs
        build = driver.BUILD
        inputs = inputs or S.default_inputs(build)
        if case["kind"].startswith("cov"):
            arrays = run_cov(case, stage, iface)
        else:
            stage.name = "config"
            real = case["space"] == S.REAL
            folder = os.path.join(build, "dc1_real") if real else os.path.join(build, "fourier", "dc1_fourier")
            ds = driver.read_dataset(folder, "dc1.dataset")
            c = config(case, ds, real, inputs)
            if c["likelihood"]["baryon_pca_file"] and not os.path.isabs(c["likelihood"]["baryon_pca_file"]):
                c["likelihood"]["baryon_pca_file"] = os.path.join(folder, c["likelihood"]["baryon_pca_file"])
            params = json.load(open(os.path.join(main_tree, "tests", "params", S.params_file(case, real))))
            if callable(case["params"]):
                params = case["params"](params)
            tkey = case["tables"] or ("ml_real" if real else "ml_f2")
            tables = dict(np.load(S.tables_path(tkey, build, inputs)))
            stage.name = "setup"
            if real:
                ci = driver.load(iface)
            else:
                import fourier_project
                ci = fourier_project.load(iface)
            setup(ci, c, real, case, ds, structs, gi)
            if case["pre"] is S.baryon_scenario:  # Baryons("owls_AGN"): the core's old API, the compiled-in library
                gi.init_baryons_contamination("owls_AGN")
            times["setup"] = time.perf_counter() - t0
            stage.name = "update"
            t1 = time.perf_counter()
            set_point(ci, tables, params, c, gi, case)
            stage.name = "compute"
            dv = np.array(ci.compute_data_vector_masked())
            times["first_vector"] = time.perf_counter() - t1
            arrays["dv"] = dv
            if case["mask"] == "dc1":
                stage.name = "chi2"
                arrays["chi2"] = np.array(float(ci.compute_chi2(dv)))
            for i, (pmod, tk, force) in enumerate(case["steps"]):
                stage.name = f"step{i + 1}"
                p = pmod(params) if pmod else params
                t = dict(np.load(S.tables_path(tk, build, inputs))) if tk else tables
                if force:  # every cache recomputed: a new cosmology key, as set_cosmology draws one
                    structs.cosmology.random = gi.RandomNumber.get_instance().get()
                set_point(ci, t, p, c, gi, case)
                arrays[f"dv_step{i + 1}"] = np.array(ci.compute_data_vector_masked())
            if case["extra"]:
                stage.name = "extra"
                extras = {S.cosmology_readers: extra_cosmology, S.halo_functions: extra_halo,
                          S.baryon_pca: extra_baryon_pca, S.mask_cuts: extra_mask_cuts}
                arrays.update(extras[case["extra"]](ci, {"params": params, "cfg": c, "gi": gi}))
        status = {"outcome": "vector"}
    except BaseException as e:  # noqa: BLE001 (SystemExit too: the translation's critical errors)
        if isinstance(e, KeyboardInterrupt):
            raise
        status = S.failure(e, stage, REPO, times)
        status["critical"] = CRITICAL[-3:]
    times["total"] = time.perf_counter() - t0
    times["critical"] = CRITICAL[-5:]
    times["iface"] = iface
    S.save(out, name, status, times, arrays)
    S.report(name, status, times)
    if status["outcome"] != "vector":
        print(f"   critical: {CRITICAL[-1:]}", flush=True)


def run_cov(case, stage, iface):
    """cov_run.py's run on the interface, at COV_LOW; cov-low-nla-nonlimber with its Gaussian choices as main's
    gaussian_model resolves them."""
    stage.name = "cov-settings"
    import cov_run
    import driver
    from cosmolike_notebook_utils.covariance.forecast import compute_forecast, initialize_forecast
    s = cov_run.settings_dc1(json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json"))))
    if case["gaussian"] == GAUSSIAN_NLA:
        n = len(s["source_density_arcmin2"])
        s["gaussian"] = {"nonlimber": True, "rsd": False, "ia": "NLA", "A1": [0.5]*n, "A2": [0.0]*n,
                         "B_TA": [0.0]*n}
    stage.name = "cov-setup"
    ci = driver.load(iface)
    initialize_forecast(interface=ci, settings=s, project=driver.BUILD)
    stage.name = "cov-compute"
    res = compute_forecast(interface=ci, settings=s, space="real", rows=None, backend=getattr(ci, "covariance", None))
    return {k: np.asarray(v) for k, v in res.items() if isinstance(v, np.ndarray)}


def main(argv):
    if not argv or argv[0].startswith("--"):
        raise SystemExit(__doc__)
    main_tree = os.path.abspath(argv[0])
    rest = list(argv[1:])
    iface = "py"
    if "--iface" in rest:
        i = rest.index("--iface")
        iface = rest[i + 1]
        del rest[i:i + 2]
    load_table(main_tree)
    pos, names, inputs, listing = S.parse(rest)
    if listing:
        for n in names:
            why = SKIP.get(n) or (needs_translation(S.CASES[n]) if iface != "py" else None)
            print(f"{n}\t{S.CASES[n]['group']}\t{S.CASES[n]['desc']}" + (f"\t(skipped: {why})" if why else ""))
        return 0
    out = os.path.abspath(pos[0])
    os.makedirs(out, exist_ok=True)
    if len(names) == 1:
        run_case(main_tree, out, names[0], iface, inputs)
        sys.stdout.flush()
        os._exit(0)  # no teardown of the translation's global state
    rc = 0
    extra = ["--iface", iface] + (["--inputs", inputs] if inputs else [])
    for n in names:
        rc |= subprocess.call([sys.executable, os.path.abspath(__file__), main_tree, out, "--only", n] + extra)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
