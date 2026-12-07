"""The Fourier-space 3x2pt data vector of CoCoA's Roman Fourier project, as its likelihood computes it.

cocoa_roman_fourier (github.com/CosmoLike/cocoa_roman_fourier, cloned into the build folder, driver.BUILD) binds the
core's Fourier templates: init_binning -> init_binning_fourier, init_data_fourier -> init_data_Mx2pt_N<1,3>,
compute_data_vector_masked -> compute_Mx2pt_N_masked<1,3>({0,1,2}). This script drives that module
(built by the external harness into <build>/fourier/c-<variant>/) through the calls of the
project's likelihood (likelihood/_cosmolike_prototype_base.py: initialize, set_cosmo_related,
set_source_related, set_lens_related, internal_get_datavector), with combo_3x2pt.yaml's defaults and
the data challenge's overrides (data_challenge1_fourier_medium/EXAMPLE_MCMC.yaml: accuracyboost 1,
kmax_boltzmann 20, NLA, IA_redshift_evolution 3, ggl_exclude [[7,0],[7,1]]).

pycosmolike has no translation of this project's interface.cpp; "py" runs the same calls on the
translation of the real-space interface, with the three Fourier bindings above replaced by direct
calls of the translated core templates (pycosmolike._cosmolike.cosmolike.generic_interface).

Usage:
  python fourier_project.py camb <params.json> <out.npz> [kmax_boltzmann] [pk_z_refinement]
  python fourier_project.py dv <c:VARIANT|py> <params.json> <camb.npz> <out.npy> [limber_gs] [limber_gg]
  python fourier_project.py compare <a> <b> [label]      (.npy, .npz with key limber/base, or .modelvector)
"""
import faulthandler
import json
import os
import sys
import time
import types

import numpy as np

import driver

FOLDER = os.path.join(driver.BUILD, "fourier", "dc1_fourier")  # links to the challenge's files
DATASET = "dc1.dataset"
MASK = os.path.join(FOLDER, "dc1.mask")
COV = os.path.join(driver.BUILD, "challenge_lfs", "fourier", "cov_dc1")
BLOCKS = [("C_EE", 0, 540), ("C_gs", 540, 1470), ("C_gg", 1470, 1590)]


# --------------------------------------------------------------------------------------------------
# CAMB, with the Fourier likelihood's grids
# --------------------------------------------------------------------------------------------------
def grids(accuracyboost=1.0, zref=2):
    """z_interp_1D, z_interp_2D, z_interp_2D_camb, log10k_interp_2D as the Fourier likelihood builds them.

    The 2D z grid is refined by m = 2^ceil(log2(boost)) times pk_z_refinement (combo_3x2pt.yaml: 2);
    CAMB itself receives the 140-node m = 1 grid, and P(k, z) is resampled on the refined one.
    """
    tmp = int(1000 + 250*accuracyboost)
    z1 = np.concatenate((np.linspace(0.0, 3.0, max(100, int(0.80*tmp)), endpoint=False),
                         np.linspace(3.0, 50.1, max(100, int(0.40*tmp)), endpoint=False),
                         np.linspace(1070, 1100, max(50, int(0.10*tmp)))), axis=0)
    m = int(min(2**np.ceil(np.log2(max(1.0, accuracyboost))), 16))*int(zref)
    z2 = np.concatenate((np.linspace(0, 3.0, 105*m, endpoint=False), np.linspace(3.0, 49.99, 34*m + 1)))
    z2c = np.concatenate((np.linspace(0, 3.0, 105, endpoint=False), np.linspace(3.0, 49.99, 35)))
    lk = np.linspace(-4.99, 2.0, int(1250 + 250*accuracyboost))
    return z1, z2, z2c, lk


def camb_main(par_file, out_file, kmax_boltzmann=20.0, zref=2):
    """As camb_inputs.py, but CAMB on z_interp_2D_camb and its interpolator read on the refined grid."""
    import camb_inputs
    if camb_inputs.settings.is_dc1():  # the June 2025 Fourier likelihood's grids (no pk_z_refinement then)
        return camb_inputs.main(par_file, out_file, kmax_boltzmann, "fourier")
    import camb
    p = json.load(open(par_file))
    accuracyboost = 1.0
    z1, z2, z2c, lk = grids(accuracyboost, int(zref))
    h = p["H0"]/100.0
    mnu, tau, w, wa = p.get("mnu", 0.06), p.get("tau", 0.0697186), -1.0, 0.0
    ombh2 = p["omegab"]*h**2
    omch2 = (p["omegam"] - p["omegab"])*h**2 - (mnu*(3.046/3)**0.75)/94.0708
    pars = camb.set_params(H0=p["H0"], ombh2=ombh2, omch2=omch2, mnu=mnu, omk=0, tau=tau,
                           As=1e-9*p["As_1e9"], ns=p["ns"], lmax=10, kmax=kmax_boltzmann*accuracyboost,
                           halofit_version="takahashi", AccuracyBoost=1.1, lens_potential_accuracy=1.0,
                           num_massive_neutrinos=1, nnu=3.046,
                           accurate_massive_neutrino_transfers=False, k_per_logint=20)
    pars.set_dark_energy(w=w, wa=wa, dark_energy_model="ppf")
    pars.set_matter_power(redshifts=z2c, kmax=kmax_boltzmann*accuracyboost, silent=True)
    res = camb.get_results(pars)

    def interp(var, nonlinear):
        return res.get_matter_power_interpolator(var1=var, var2=var, nonlinear=nonlinear,
                                                 extrap_kmax=2.5e2*accuracyboost,
                                                 hubble_units=False, k_hunit=False)
    k = 10.0**lk
    PKL = interp("delta_tot", False)
    lnPL = np.log(PKL.P(z2, k)).flatten(order="F") + np.log(h**3)
    lnPNL = np.log(interp("delta_tot", True).P(z2, k)).flatten(order="F") + np.log(h**3)
    lnPL_cb = np.log(interp("delta_nonu", False).P(z2, k)).flatten(order="F") + np.log(h**3)
    zg = z1[z1 <= z2[-1]]
    gk = 0.05
    G = np.sqrt(PKL.P(zg, gk, grid=False)/PKL.P(0, gk))*(1 + zg)
    G /= np.sqrt(PKL.P(z2[-1], gk)/PKL.P(0, gk))*(1 + z2[-1])
    chi = res.comoving_radial_distance(z1)*h
    np.savez(out_file, omegam=p["omegam"], omegab=p["omegab"], omegan2=res.Params.omnuh2, H0=p["H0"],
             log10k_2D=lk - np.log10(h), z_2D=z2, lnP_linear=lnPL, lnP_linear_cb=lnPL_cb,
             lnP_nonlinear=lnPNL, G=G, z_G=zg, z_1D=z1, chi=chi, sigma8=res.get_sigma8_0())
    print(f"saved {out_file}: {z2.size} z nodes, sigma8 = {res.get_sigma8_0():.6f}")


# --------------------------------------------------------------------------------------------------
# The module, C or Python
# --------------------------------------------------------------------------------------------------
def load(which):
    """'c:<variant>' for build/fourier/c-<variant>/cosmolike_roman_fourier_interface.so; 'py' for pycosmolike."""
    if which.startswith("c:"):
        import importlib
        sys.path.insert(0, os.path.join(driver.BUILD, "fourier", "c-" + which[2:]))
        return driver._wrap(importlib.import_module("cosmolike_roman_fourier_interface"))
    ci = driver.load("py")
    from pycosmolike._cosmolike.cosmolike import generic_interface as gi
    ORD = np.array([0, 1, 2], dtype=np.int32)
    d = dict(vars(ci))
    # interface.cpp lines 184-191: init_binning binds init_binning_fourier.
    d["init_binning"] = driver._arrays(lambda ncl_bins, lmin, lmax, lmax_shear:
                                       gi.init_binning_fourier(ncl_bins, lmin, lmax, lmax_shear))
    # lines 199-208: init_data_Mx2pt_N<1,3>(cov, mask, data, {0, 1, 2}).
    d["init_data_fourier"] = lambda COV, MASK, DATA: gi.init_data_Mx2pt_N(1, 3, COV, MASK, DATA, ORD)
    # lines 510-518: compute_Mx2pt_N_masked<1,3>({0, 1, 2}).
    d["compute_data_vector_masked"] = lambda: gi.compute_Mx2pt_N_masked(1, 3, ORD).tolist()
    d["compute_chi2"] = lambda datavector: gi.IP.get_instance().get_chi2(np.asarray(datavector, dtype=float))
    return types.SimpleNamespace(**d)


def initialize(ci, ds, limber_gs=0, limber_gg=0, ggl_exclude=(7, 0, 7, 1)):
    """The project likelihood's initialize() for probe '3x2pt' (use_emulator 0, external_nz_modeling 0)."""
    ci.initial_setup()
    ci.init_probes(possible_probes="3x2pt")
    ci.init_binning(int(ds["n_cl"]), int(float(ds["l_min"])), int(float(ds["l_max"])), int(float(ds["l_max_shear"])))
    ci.init_ggl_exclude(np.array(ggl_exclude, dtype=np.int32).flatten())
    ci.set_log_level_info()
    ci.init_photoz_histogram_akima(enabled=0, preparation_factor=3)
    ci.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
    ci.init_fpt_internal_boost(internal_boost=1.0)
    ci.init_nonlimber_accuracy_boost(nonlimber_boost=1.0)
    ci.init_adopt_limber_gs(adopt_limber_gs=int(limber_gs))
    ci.init_adopt_limber_gg(adopt_limber_gg=int(limber_gg))
    ci.init_include_HOD_GX(include_HOD_GX=0)
    ci.init_include_halo_IA(include_halo_IA=0)
    ci.init_accuracy_boost(accuracy_boost=1.0, integration_accuracy=0)
    ci.init_cosmo_runmode(is_linear=False)
    ci.init_redshift_distributions_from_files(
        lens_multihisto_file=ds["nz_lens_file"], lens_ntomo=int(ds["lens_ntomo"]),
        source_multihisto_file=ds["nz_source_file"], source_ntomo=int(ds["source_ntomo"]))
    ci.init_data_fourier(ds["cov_file"], ds["mask_file"], ds["data_file"])
    ci.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
    ci.init_bias(bias_model=np.array([0, 0, 0, 1, 0, 0], dtype=float))


def dv_main(which, par_file, camb_npz, out, limber_gs=0, limber_gg=0):
    if os.environ.get("TRACE_EVERY"):
        faulthandler.dump_traceback_later(float(os.environ["TRACE_EVERY"]), repeat=True)
    t0 = time.time()
    ci = load(which)
    ds = driver.read_dataset(FOLDER, DATASET)
    initialize(ci, ds, int(limber_gs), int(limber_gg))
    t1 = time.time()
    driver.set_params(ci, camb_npz, json.load(open(par_file)))  # set_cosmo, source, lens related
    dv = np.array(ci.compute_data_vector_masked())
    t2 = time.time()
    chi2 = float(ci.compute_chi2(dv))
    np.save(out, dv)
    print(f"{which} limber gs/gg {limber_gs}/{limber_gg}: init {t1-t0:.1f} s, data vector {t2-t1:.1f} s, "
          f"{dv.size} entries, chi2 vs challenge (module's own) {chi2:.4f} -> {out}", flush=True)
    os._exit(0)


# --------------------------------------------------------------------------------------------------
# Comparisons
# --------------------------------------------------------------------------------------------------
def read(f):
    if f.endswith(".npy"):
        return np.load(f)
    if f.endswith(".npz"):
        d = np.load(f)
        return d["limber"] if "limber" in d else d["base"]
    return np.loadtxt(f)[:, 1]


def compare_main(fa, fb, label=""):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from chi2 import load_cov
    a, b, mask = read(fa), read(fb), np.loadtxt(MASK)[:, 1] > 0
    C = load_cov(COV, a.size)
    d = a - b
    for name, i0, i1 in [("all", 0, a.size)] + BLOCKS:
        k = np.zeros(a.size, bool)
        k[i0:i1] = mask[i0:i1]
        fr = np.abs(a[k]/b[k] - 1)
        x2 = d[k] @ np.linalg.solve(C[np.ix_(k, k)], d[k])
        print(f"{label}\t{name}\t{k.sum()}\tmax {fr.max():.3e}\tmedian {np.median(fr):.3e}"
              f"\tidentical {np.sum(a[k] == b[k])}\tdchi2 {x2:.4e}")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "camb":
        camb_main(args[0], args[1], *(float(a) for a in args[2:]))
    elif cmd == "dv":
        dv_main(*args)
    elif cmd == "compare":
        compare_main(*args)
