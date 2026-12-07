"""Drive the C module or pycosmolike's translation of it through the same calls.

The calls are those of cocoa_roman_real's likelihood (likelihood/_cosmolike_prototype_base.py:
initialize, set_cosmo_related, set_source_related, set_lens_related, internal_get_datavector)
for the probe set "3x2pt", with combo_3x2pt.yaml's defaults and the data challenge's choices
(EXAMPLE_MCMC.yaml: NLA, IA_redshift_evolution 3, ggl_exclude [[6,0],[7,0],[7,1]]).

Usage: python driver.py <c:VARIANT|py> <dataset folder> <dataset file> <params.json> <camb.npz> <out.npy> [lmax]
"""
import faulthandler
import importlib
import json
import os
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)  # this repository
# Outside the repository: the folder holding the checkouts (cocoa-cosmolike-core, cocoa_roman_real), and the folder of
# the C builds and the challenge's data (PYCOSMOLIKE_BUILD), by default the repository's parent and its build/.
PROJECT = os.environ.get("PYCOSMOLIKE_CHECKOUTS", os.path.dirname(REPO))
BUILD = os.environ.get("PYCOSMOLIKE_BUILD", os.path.join(PROJECT, "build"))


def start_sampler(path, every=0.2):
    """Sample the main thread's stack every `every` seconds; keep writing to `path` the counts of the
    innermost pycosmolike function (with its caller), so that a slow run shows where its time goes; with
    SAMPLE_LINES set, the innermost function's line too, so that the time inside a Numba kernel (its call's line)
    is told apart from the Python around it."""
    import collections
    import threading
    main_id = threading.main_thread().ident
    counts = collections.Counter()
    lines = bool(os.environ.get("SAMPLE_LINES"))

    def run():
        n = 0
        while True:
            time.sleep(every)
            frame = sys._current_frames().get(main_id)
            names = []
            while frame is not None and len(names) < 2:
                fn = frame.f_code.co_filename
                if "pycosmolike" in fn and "/tests/" not in fn:
                    name = f"{os.path.basename(fn)}:{frame.f_code.co_name}"
                    if lines and not names:  # the innermost function's line: a kernel's call shows as its line
                        name += f":{frame.f_lineno}"
                    names.append(name)
                frame = frame.f_back
            counts[" <- ".join(names) or "(outside pycosmolike)"] += 1
            n += 1
            if n % 50 == 0:
                with open(path, "w") as out:
                    for k, v in counts.most_common(80 if lines else 40):
                        out.write(f"{v*every:9.1f} s  {k}\n")
    threading.Thread(target=run, daemon=True).start()


def _arrays(f):
    """Call f with every list or tuple of numbers among its arguments made a float64 NumPy array.

    pybind11 with carma converts a Python list to an Armadillo vector; carma 0.8.0 (the release
    used for these builds) borrows the temporary array it makes from a list, which is freed before
    the C reads it (CoCoA pins carma v0.7.0, not tested here), and the translation's bindings do
    not convert at all.
    The core's Python layer (cosmolike_notebook_utils) passes lists, so both modules get arrays.
    A float64 array handed to a vector of int, or the reverse, would again make a temporary in the
    C: the int lists the tests pass (ggl_exclude) are already int32 arrays.
    """
    def conv(v):
        if isinstance(v, (list, tuple)) and all(isinstance(x, (int, float, np.integer, np.floating)) for x in v):
            return np.asarray(v, dtype=np.float64)
        return v

    def g(*args, **kwargs):
        return f(*(conv(a) for a in args), **{k: conv(v) for k, v in kwargs.items()})
    g.__name__ = getattr(f, "__name__", "f")
    return g


def _wrap(mod):
    """A namespace of mod's public names, its functions through _arrays, its submodules wrapped too."""
    out = {}
    for k in dir(mod) if not isinstance(mod, dict) else mod:
        v = mod[k] if isinstance(mod, dict) else getattr(mod, k)
        if k.startswith("__"):
            out[k] = v
        elif isinstance(v, (dict, types.ModuleType)):
            out[k] = _wrap(v)
        elif callable(v):
            out[k] = _arrays(v)
        else:
            out[k] = v
    return types.SimpleNamespace(**out)


def load(which):
    """Return the interface: 'c:<variant>' for build/c-<variant>, 'py' for pycosmolike."""
    if which.startswith("c:"):
        sys.path.insert(0, os.path.join(BUILD, "c-" + which[2:]))
        return _wrap(importlib.import_module("cosmolike_roman_real_interface"))
    sys.path.insert(0, REPO)
    from pycosmolike._cosmolike.roman_real.interface import interface
    m = {}
    interface.PYBIND11_MODULE(m)
    return _wrap(m)  # a pybind11 module or submodule is a dict in the translation: give it attributes


def read_dataset(folder, name):
    """Parse a .dataset file (key = value lines) into a dict, with file names made absolute."""
    d = {}
    for line in open(os.path.join(folder, name)):
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = (s.strip() for s in line.split("=", 1))
            d[k] = v
    for k in ("data_file", "cov_file", "mask_file", "nz_lens_file", "nz_source_file"):
        d[k] = os.path.join(folder, d[k])
    return d


def initialize(ci, ds, lmax=100000, ggl_exclude=(6, 0, 7, 0, 7, 1), read_data=True):
    """The likelihood's initialize() for probe '3x2pt' (use_emulator 0, external_nz_modeling 0).

    read_data=False skips init_data_real (for the Fourier-space spectra, whose GGL pairs differ).
    """
    ci.initial_setup()
    ci.init_probes(possible_probes="3x2pt")
    ci.init_binning(int(ds["n_theta"]), float(ds["theta_min_arcmin"]), float(ds["theta_max_arcmin"]))
    ci.init_ggl_exclude(np.array(ggl_exclude, dtype=np.int32).flatten())
    ci.set_log_level_info()
    ci.init_photoz_histogram_akima(enabled=0, preparation_factor=3)
    ci.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
    ci.init_fpt_internal_boost(internal_boost=1.0)
    ci.init_nonlimber_accuracy_boost(nonlimber_boost=1.0)
    ci.init_adopt_limber_gs(adopt_limber_gs=0)
    ci.init_adopt_limber_gg(adopt_limber_gg=0)
    ci.init_include_HOD_GX(include_HOD_GX=0)
    ci.init_include_halo_IA(include_halo_IA=0)
    ci.init_ntable_lmax(lmax=int(lmax))
    ci.init_accuracy_boost(accuracy_boost=1.0, integration_accuracy=0)
    ci.init_cosmo_runmode(is_linear=False)
    ci.init_redshift_distributions_from_files(
        lens_multihisto_file=ds["nz_lens_file"], lens_ntomo=int(ds["lens_ntomo"]),
        source_multihisto_file=ds["nz_source_file"], source_ntomo=int(ds["source_ntomo"]))
    if read_data:
        ci.init_data_real(ds["cov_file"], ds["mask_file"], ds["data_file"])
    ci.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
    ci.init_bias(bias_model=np.array([0, 0, 0, 1, 0, 0], dtype=float))


def set_params(ci, camb_npz, p, ntomo=8):
    """set_cosmo_related, set_source_related and set_lens_related, from saved CAMB arrays."""
    c = np.load(camb_npz)
    ci.set_cosmology(omegam=float(c["omegam"]), omegab=float(c["omegab"]), omegan2=float(c["omegan2"]),
                     H0=float(c["H0"]), log10k_2D=c["log10k_2D"], z_2D=c["z_2D"],
                     lnP_linear=c["lnP_linear"], lnP_linear_cb=c["lnP_linear_cb"],
                     lnP_nonlinear=c["lnP_nonlinear"], G=c["G"], z_G=c["z_G"], z_1D=c["z_1D"],
                     chi=c["chi"])
    g = lambda name, d: np.array([p.get(f"roman_{name}{i+1}", d) for i in range(ntomo)], dtype=float)  # noqa: E731
    ci.set_nuisance_shear_calib(M=g("M", 0))
    ci.set_nuisance_shear_photoz(bias=g("DZ_S", 0))
    ci.set_nuisance_ia(A1=g("A1_", 0), A2=g("A2_", 0), B_TA=g("BTA_", 0))
    ci.set_point_mass(PMV=g("PM", 0))
    ci.set_nuisance_bias(B1=g("B1_", 1), B2=g("B2_", 0), B_MAG=g("BMAG_", 0), B3nl=g("B3NL_", 0),
                         BK=g("BK_", 0))
    # lens = source: DZ_L<i> = DZ_S<i> (the challenge's yaml).
    ci.set_nuisance_clustering_photoz(bias=g("DZ_S", 0))


def main(which, folder, dataset, par_file, camb_npz, out, lmax=100000):
    if os.environ.get("TRACE_EVERY"):  # print the stack every N seconds, to see where a slow run is
        faulthandler.dump_traceback_later(float(os.environ["TRACE_EVERY"]), repeat=True)
    t0 = time.time()
    ci = load(which)
    ds = read_dataset(folder, dataset)
    initialize(ci, ds, lmax=int(lmax))
    t1 = time.time()
    set_params(ci, camb_npz, json.load(open(par_file)))
    dv = np.array(ci.compute_data_vector_masked())
    t2 = time.time()
    np.save(out, dv)
    print(f"{which}: init {t1-t0:.1f} s, data vector {t2-t1:.1f} s, {dv.size} entries -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:8])
