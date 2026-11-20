"""Run CAMB once and save the inputs of set_cosmology, for the C and the Python alike.

The grids and unit conversions are those of cocoa_roman_real's likelihood
(_cosmolike_prototype_base.py: initialize, set_cosmo_related,
get_neutrino_inputs) at accuracyboost = 1; the CAMB settings are the data
challenge's (EXAMPLE_MCMC.yaml, theory.camb.extra_args), called as the Fisher
paper's Provider does (cpip-fisher-2025, cocoa_dvcalc.py). Both codes then read
the same arrays, so a C-Python difference cannot come from CAMB.

With pycosmolike's `cosmolike_version` "dc1" (PYCOSMOLIKE_VERSION=dc1; `pycosmolike/settings.py`), the grids,
growth factor and inputs are instead those of the June 2025 likelihoods (cocoa_roman_real 8a13be5 and
cocoa_roman_fourier 407a35a, _cosmolike_prototype_base.py: initialize, set_cosmo_related, at accuracyboost 1),
which differ between real and Fourier space: G at k = 0.0005/Mpc on the z_2D grid, normalized at its last node,
and no separate cb spectrum (lnP_linear_cb = lnP_linear). The 2025 z_1D grid repeats z = 3.0, which the 2025
code accepted and today's interface refuses; it is kept, and "dc1" accepts it as the 2025 code did. The 2025
runs used CAMB 1.5.9: "dc1" warns once if the CAMB imported is another version.

Usage: python camb_inputs.py <params.json> <out.npz> [kmax_boltzmann] [real|fourier]
(the last argument matters only under "dc1"; default real)
"""
import json
import os
import sys
import warnings

import camb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # this repository
from pycosmolike import settings  # noqa: E402

DC1_CAMB = "1.5.9"
_warned = False


def check_camb_version():
    """Under "dc1", warn once if the CAMB imported is not the 2025 runs' 1.5.9."""
    global _warned
    if settings.is_dc1() and camb.__version__ != DC1_CAMB and not _warned:
        warnings.warn(f"cosmolike_version dc1: CAMB {camb.__version__} imported; the 2025 runs used CAMB "
                      f"{DC1_CAMB}", stacklevel=2)
        _warned = True


def grids(accuracyboost=1.0):
    """Return z_interp_1D, z_interp_2D and log10k_interp_2D as the likelihood builds them."""
    tmp = int(1000 + 250*accuracyboost)
    z1 = np.concatenate((np.linspace(0.0, 3.0, max(100, int(0.80*tmp)), endpoint=False),
                         np.linspace(3.0, 50.1, max(100, int(0.40*tmp)), endpoint=False),
                         np.linspace(1070, 1100, max(50, int(0.10*tmp)))), axis=0)
    m = int(min(2**np.ceil(np.log2(max(1.0, accuracyboost))), 16))
    z2 = np.concatenate((np.linspace(0, 3.0, 105*m, endpoint=False),
                         np.linspace(3.0, 49.99, 34*m + 1)), axis=0)
    lk = np.linspace(-4.99, 2.0, int(1250 + 250*accuracyboost))
    return z1, z2, lk


def grids_dc1(space="real", accuracyboost=1.0):
    """z_interp_1D, z_interp_2D and log10k_interp_2D as the June 2025 likelihoods build them.

    Real space (cocoa_roman_real 8a13be5): nz_interp_2d = min(60 + 15 boost, 150), nk_interp_2d = 500 + 250 boost;
    Fourier space (cocoa_roman_fourier 407a35a): 80 and 600 in place of 60 and 500.
    """
    nz0, nk0 = (60, 500) if space == "real" else (80, 600)
    nz2, nk = int(min(nz0 + 15*accuracyboost, 150)), int(nk0 + 250*accuracyboost)
    z1 = np.linspace(0, 3.0, max(100, int(0.80*nz2)))
    z1 = np.concatenate((z1, np.linspace(3.0, 10.1, max(100, int(0.20*nz2)))), axis=0)
    z1 = np.concatenate((z1, np.linspace(1080, 2000, 20)), axis=0)
    z1[0] = 0
    z2 = np.linspace(0, 3.0, max(10, int(0.85*nz2)))
    z2 = np.concatenate((z2, np.linspace(3.01, 10, max(10, int(0.15*nz2)))), axis=0)
    z2[0] = 0
    lk = np.linspace(-4.2, 2.0, nk)
    return z1, z2, lk  # z = 3.0 appears twice in 2025's z_1D, kept (the module's docstring)


def main(par_file, out_file, kmax_boltzmann=5.0, space="real"):
    check_camb_version()
    p = json.load(open(par_file))
    accuracyboost = 1.0
    dc1 = settings.is_dc1()
    z1, z2, lk = grids_dc1(space, accuracyboost) if dc1 else grids(accuracyboost)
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
    pars.set_matter_power(redshifts=z2, kmax=kmax_boltzmann*accuracyboost, silent=True)
    res = camb.get_results(pars)

    def interp(var, nonlinear):
        return res.get_matter_power_interpolator(var1=var, var2=var, nonlinear=nonlinear,
                                                 extrap_kmax=2.5e2*accuracyboost,
                                                 hubble_units=False, k_hunit=False)
    k = 10.0**lk
    PKL = interp("delta_tot", False)
    lnPL = np.log(PKL.P(z2, k)).flatten(order="F") + np.log(h**3)
    lnPNL = np.log(interp("delta_tot", True).P(z2, k)).flatten(order="F") + np.log(h**3)
    if dc1:  # the 2025 likelihoods: no cb spectrum; G at k = 0.0005/Mpc on z_2D, normalized at its last node
        lnPL_cb = lnPL
        zg = z2
        G = (np.sqrt(PKL.P(zg, 0.0005)/PKL.P(0, 0.0005))*(1 + zg)).ravel()
        G /= G[-1]
    else:
        lnPL_cb = np.log(interp("delta_nonu", False).P(z2, k)).flatten(order="F") + np.log(h**3)
        zg = z1[z1 <= z2[-1]]
        gk = 0.05
        G = np.sqrt(PKL.P(zg, gk, grid=False)/PKL.P(0, gk))*(1 + zg)
        G /= np.sqrt(PKL.P(z2[-1], gk)/PKL.P(0, gk))*(1 + z2[-1])
    omegan2 = res.Params.omnuh2
    chi = res.comoving_radial_distance(z1)*h
    np.savez(out_file, omegam=p["omegam"], omegab=p["omegab"], omegan2=omegan2, H0=p["H0"],
             log10k_2D=lk - np.log10(h), z_2D=z2, lnP_linear=lnPL, lnP_linear_cb=lnPL_cb,
             lnP_nonlinear=lnPNL, G=G, z_G=zg, z_1D=z1, chi=chi,
             sigma8=res.get_sigma8_0())
    print(f"saved {out_file}: sigma8 = {res.get_sigma8_0():.6f}, omnuh2 = {omegan2:.6g}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(float(a) for a in sys.argv[3:4]), *sys.argv[4:5])
