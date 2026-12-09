"""The Fourier-space inputs and comparisons of CoCoA's Roman Fourier project (github.com/CosmoLike/cocoa_roman_fourier).

The project's likelihood (likelihood/_cosmolike_prototype_base.py) builds its CAMB tables on grids of its own, which
`camb` reproduces, with combo_3x2pt.yaml's defaults and the data challenge's settings
(data_challenge1_fourier_medium/EXAMPLE_MCMC.yaml: accuracyboost 1, kmax_boltzmann 20). `compare` gives, for two
Fourier vectors, their differences on the challenge's mask and Delta chi^2 under its covariance, for the whole vector
and per probe. The dataset folder is fourier/dc1_fourier/ in the inputs' folder (PYCOSMOLIKE_DATA).

Usage:
  python fourier_project.py camb <params.json> <out.npz> [kmax_boltzmann] [pk_z_refinement]
  python fourier_project.py compare <a> <b> [label]      (.npy, .npz with key limber/base, or .modelvector)
"""
import json
import os
import sys

import numpy as np

BUILD = os.environ.get("PYCOSMOLIKE_DATA", "")  # read by compare only
FOLDER = os.path.join(BUILD, "fourier", "dc1_fourier")  # links to the challenge's files
DATASET = "dc1.dataset"
MASK = os.path.join(FOLDER, "dc1.mask")
COV = os.path.join(BUILD, "challenge_lfs", "fourier", "cov_dc1")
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
# Comparisons
# --------------------------------------------------------------------------------------------------
def read(f):
    if f.endswith(".npy"):
        return np.load(f)
    if f.endswith(".npz"):
        d = np.load(f)
        return d["limber"] if "limber" in d else d["base"]
    return np.loadtxt(f)[:, 1]


def load_cov(f, n):
    """The challenge's covariance, a CosmoCov file of 10 columns (i, j, ..., Gaussian, non-Gaussian), as the full
    n x n matrix of the two parts' sum."""
    t = np.loadtxt(f, usecols=(0, 1, 8, 9))
    i, j = t[:, 0].astype(int), t[:, 1].astype(int)
    i0 = i.min()
    C = np.zeros((n, n))
    C[i - i0, j - i0] = t[:, 2] + t[:, 3]
    C[j - i0, i - i0] = t[:, 2] + t[:, 3]
    return C


def compare_main(fa, fb, label=""):
    if not BUILD:
        sys.exit("compare reads the challenge's mask and covariance from the folder in PYCOSMOLIKE_DATA")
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
    elif cmd == "compare":
        compare_main(*args)
