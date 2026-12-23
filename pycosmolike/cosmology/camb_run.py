"""One CAMB run, as the tables a model's or a covariance forecast's cosmology needs.

Functions
---------
likelihood_tables : the tables `Model.update` takes, from the cosmological parameters, on the Roman likelihood's grids.
camb_tables : CAMB's linear and nonlinear power spectra, growth, and distances on CosmoLike's grids, for a forecast.
euclidemu2_boost : ln of the EuclidEmulator2 boost P_NL/P_L on a grid of redshifts and wavenumbers.

Notes
-----
`likelihood_tables` runs CAMB with the settings of the Roman data challenge (DC1) on the grids and units of
cocoa_roman_real's likelihood at accuracy boost 1 (`_cosmolike_prototype_base.py`: its
initialization, `set_cosmo_related`, and `get_neutrino_inputs`), or, under the version "dc1", on the June 2025
likelihoods' grids (`docs/versions.md`, point 3); tests/camb_inputs.py writes its tables for the tests. Its CAMB
calls are those of the Fisher paper's runs, which made the challenge's model vectors: `k_per_logint` is passed to
`camb.set_params`, and the second call, `set_matter_power`, sets it back to CAMB's default, so that the tables are
those every frozen reference was made from (`docs/checks/outside-dc1.md`, the Cobaya adapter).

Outside the mapped code, `camb_tables` corresponds to `get_camb_cosmology` of cocoa-cosmolike-core's
`cosmolike_notebook_utils/camb_cosmology.py`, whose docstring describes the grids; its operations are the same, in the
same order, so that the tables are the same bit for bit (tests/camb_tables.py). CAMB is imported at the first call, so
that the package does not need it otherwise.

"""

import numpy as np


LIKELIHOOD_TAU = 0.0697186  # The optical depth of the challenge's CAMB runs, when the parameters give none.
LIKELIHOOD_ACCURACY = 1.1  # CAMB's AccuracyBoost in the challenge's runs.
LIKELIHOOD_K_PER_LOGINT = 20  # Passed to set_params, then reset to CAMB's default by set_matter_power (Notes).
GROWTH_K = 0.05  # 1/Mpc: the wavenumber of the growth table (G at k = 0.0005/Mpc under "dc1").


def likelihood_grids(accuracyboost: float = 1.0) -> tuple:
    """The z_1D, z_2D, and log10 k (1/Mpc) grids of cocoa_roman_real's likelihood at an accuracy boost."""
    tmp = int(1000 + 250*accuracyboost)
    z1 = np.concatenate((np.linspace(0.0, 3.0, max(100, int(0.80*tmp)), endpoint=False),
                         np.linspace(3.0, 50.1, max(100, int(0.40*tmp)), endpoint=False),
                         np.linspace(1070, 1100, max(50, int(0.10*tmp)))), axis=0)
    m = int(min(2**np.ceil(np.log2(max(1.0, accuracyboost))), 16))
    z2 = np.concatenate((np.linspace(0, 3.0, 105*m, endpoint=False),
                         np.linspace(3.0, 49.99, 34*m + 1)), axis=0)
    lk = np.linspace(-4.99, 2.0, int(1250 + 250*accuracyboost))
    return z1, z2, lk


def likelihood_grids_dc1(space: str = "real", accuracyboost: float = 1.0) -> tuple:
    """The z_1D, z_2D, and log10 k grids of the June 2025 likelihoods ("dc1"), which differ between the two spaces.

    Real space (cocoa_roman_real 8a13be5): nz_interp_2d = min(60 + 15 boost, 150), nk_interp_2d = 500 + 250 boost;
    Fourier space (cocoa_roman_fourier 407a35a): 80 and 600 in place of 60 and 500. The node z = 3.0 appears twice in
    z_1D, as in the 2025 code, which accepted it (`docs/versions.md`, point 9).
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
    return z1, z2, lk


def euclidemu2_boost(params: dict, z: np.array, log10k: np.array) -> np.array:
    """ln of the EuclidEmulator2 boost P_NL/P_L at every (z[i], log10k[j]), `(nz, nk)`, k in h/Mpc.

    As the Roman likelihood applies it: taken below z = 10 only (`z` holds no other), the boost linear in log10 k
    between the emulator's nodes and extrapolated past them, and 1 below k = 8.73e-3 h/Mpc.

    Parameters
    ----------
    params : dict
        `omegam`, `omegab`, `H0`, `ns`, `As_1e9`, and `mnu`, `w`, and `wa` (all three given).
    z, log10k : np.array
        The redshifts, below 10, and log10 of k in h/Mpc.

    Explained in: pycosmolike/cosmology/camb_run.py.
    Corresponds to: roman_real/likelihood/_cosmolike_prototype_base.py#_cosmolike_prototype_base.set_cosmo_related
    """
    try:
        import euclidemu2
    except ImportError as e:
        raise ImportError("nonlinear='euclidemu2' needs EuclidEmulator2's Python package (euclidemu2)") from e
    from scipy.interpolate import interp1d
    p = params
    cosmology = {"Omm": p["omegam"], "As": 1e-9*p["As_1e9"], "Omb": p["omegab"], "ns": p["ns"], "h": p["H0"]/100.0,
                 "mnu": p["mnu"], "w": p["w"], "wa": p["wa"]}
    nodes, boost = euclidemu2.get_boost(cosmology, z, 10**np.linspace(-2.0589, 0.973, len(log10k)))
    out = interp1d(np.log10(nodes), np.log(np.array(boost, dtype=float)), axis=1, kind="linear",
                   fill_value="extrapolate", assume_sorted=True)(log10k)
    out[:, 10**np.asarray(log10k) < 8.73e-3] = 0.0
    return out


def likelihood_tables(params: dict, kmax: float = 5.0, space: str = "real", dc1: bool = None,
                      nonlinear: str = "takahashi") -> dict:
    """Run CAMB once and return the tables `Model.update` takes, from the cosmological parameters.

    Parameters
    ----------
    params : dict
        The cosmology: `omegam` (massive neutrinos included), `omegab`, `H0` in km/s/Mpc, `ns`, `As_1e9` (10^9 A_s),
        and optionally `mnu` in eV (one massive state; default 0.06), `tau` (default the challenge's), and the dark
        energy's `w` and `wa` (default -1 and 0; CAMB's PPF).
        Other entries (the nuisance parameters, say) are ignored.
    kmax : float, default: 5.0
        CAMB's kmax in 1/Mpc (the challenge's real-space runs: 5; its Fourier-space runs: 20).
    space : {"real", "fourier"}, default: "real"
        Matters only under "dc1", whose two likelihoods had different grids.
    dc1 : bool, optional
        The June 2025 likelihoods' grids and growth table (no separate cb spectrum); by default, as the package's
        version setting says (`pycosmolike.support.settings.is_dc1`).
    nonlinear : str, default: "takahashi"
        The nonlinear power: a `halofit_version` of CAMB's ("takahashi", the challenge's; "mead2020"; ...), or
        "euclidemu2", EuclidEmulator2's boost on the linear power below z = 10 and Takahashi's halofit above, as the
        Roman likelihood's `non_linear_emul: 1` (needs the package `euclidemu2`).

    Returns
    -------
    dict
        `omegam`, `omegab`, `omegan2`, `H0`, `log10k_2D` (h/Mpc), `z_2D`, `lnP_linear`, `lnP_linear_cb`, and
        `lnP_nonlinear` (ln of (Mpc/h)^3, flattened in Fortran order), `G`, `z_G`, `z_1D`, `chi` (Mpc/h), and
        `sigma8`, CAMB's sigma_8 at z = 0.

    Explained in: pycosmolike/cosmology/camb_run.py.
    Corresponds to: roman_real/likelihood/_cosmolike_prototype_base.py#_cosmolike_prototype_base.set_cosmo_related

    Examples
    --------
    >>> model.update(nuisance, likelihood_tables({"omegam": 0.32, "omegab": 0.05, "H0": 67.0, "ns": 0.966,
    ...                                           "As_1e9": 2.1}))
    """
    try:
        import camb
    except ImportError as e:
        raise ImportError("the power tables need CAMB: pip install 'pycosmolike[camb]' (or [forecast], with PyYAML)") \
            from e

    if dc1 is None:
        from ..support import settings
        dc1 = settings.is_dc1()
    p = params
    missing = [name for name in ("omegam", "omegab", "H0", "ns", "As_1e9") if name not in p]
    if missing:
        raise ValueError(f"likelihood_tables: {', '.join(missing)} missing from the parameters")
    accuracyboost = 1.0
    z1, z2, lk = likelihood_grids_dc1(space, accuracyboost) if dc1 else likelihood_grids(accuracyboost)
    h = p["H0"]/100.0
    mnu, tau = p.get("mnu", 0.06), p.get("tau", LIKELIHOOD_TAU)
    w, wa = float(p.get("w", -1.0)), float(p.get("wa", 0.0))
    emulator = nonlinear == "euclidemu2"
    ombh2 = p["omegab"]*h**2
    omch2 = (p["omegam"] - p["omegab"])*h**2 - (mnu*(3.046/3)**0.75)/94.0708
    pars = camb.set_params(H0=p["H0"], ombh2=ombh2, omch2=omch2, mnu=mnu, omk=0, tau=tau,
                           As=1e-9*p["As_1e9"], ns=p["ns"], lmax=10, kmax=kmax*accuracyboost,
                           halofit_version="takahashi" if emulator else nonlinear,
                           AccuracyBoost=LIKELIHOOD_ACCURACY, lens_potential_accuracy=1.0,
                           num_massive_neutrinos=1, nnu=3.046,
                           accurate_massive_neutrino_transfers=False, k_per_logint=LIKELIHOOD_K_PER_LOGINT)
    pars.set_dark_energy(w=w, wa=wa, dark_energy_model="ppf")
    pars.set_matter_power(redshifts=z2, kmax=kmax*accuracyboost, silent=True)
    res = camb.get_results(pars)

    def interp(var, nonlinear):
        return res.get_matter_power_interpolator(var1=var, var2=var, nonlinear=nonlinear,
                                                 extrap_kmax=2.5e2*accuracyboost,
                                                 hubble_units=False, k_hunit=False)
    k = 10.0**lk
    PKL = interp("delta_tot", False)
    lnPL = np.log(PKL.P(z2, k)).flatten(order="F") + np.log(h**3)
    lnPNL = np.log(interp("delta_tot", True).P(z2, k)).flatten(order="F") + np.log(h**3)
    if emulator:
        low = z2 < 10.0
        boost = euclidemu2_boost(dict(p, mnu=mnu, w=w, wa=wa), z2[low], lk - np.log10(h))
        lnPNL = lnPNL.reshape(z2.size, lk.size, order="F")
        lnPNL[low] = lnPL.reshape(z2.size, lk.size, order="F")[low] + boost
        lnPNL = lnPNL.flatten(order="F")
    if dc1:  # The 2025 likelihoods: no cb spectrum; G at k = 0.0005/Mpc on z_2D, normalized at its last node.
        lnPL_cb = lnPL
        zg = z2
        G = (np.sqrt(PKL.P(zg, 0.0005)/PKL.P(0, 0.0005))*(1 + zg)).ravel()
        G /= G[-1]
    else:
        lnPL_cb = np.log(interp("delta_nonu", False).P(z2, k)).flatten(order="F") + np.log(h**3)
        zg = z1[z1 <= z2[-1]]
        gk = GROWTH_K
        G = np.sqrt(PKL.P(zg, gk, grid=False)/PKL.P(0, gk))*(1 + zg)
        G /= np.sqrt(PKL.P(z2[-1], gk)/PKL.P(0, gk))*(1 + z2[-1])
    return dict(omegam=p["omegam"], omegab=p["omegab"], omegan2=res.Params.omnuh2, H0=p["H0"],
                log10k_2D=lk - np.log10(h), z_2D=z2, lnP_linear=lnPL, lnP_linear_cb=lnPL_cb,
                lnP_nonlinear=lnPNL, G=G, z_G=zg, z_1D=z1, chi=res.comoving_radial_distance(z1)*h,
                sigma8=res.get_sigma8_0())


def camb_tables(omegam: float, omegab: float, H0: float, ns: float, As_1e9: float, w: float, w0pwa: float,
                mnu: float = 0.06, AccuracyBoost: float = 1.0, kmax: float = 10.0, k_per_logint: int = 10,
                CAMBAccuracyBoost: float = 1.0, CLAccuracyBoost: float = 1.0, non_linear_emul: int = 2,
                lens_potential_accuracy: float = 1.0, halofit_version: str = "takahashi") -> tuple:
    """Run CAMB once and return the tables of a forecast's cosmology.

    Parameters
    ----------
    omegam, omegab, H0, ns, As_1e9, w, w0pwa, mnu
        The cosmology: Omega_m (massive neutrinos included), Omega_b, H0 in km/s/Mpc, n_s, 10^9 A_s, w0, w0 + wa, and
        the neutrino mass sum in eV (one massive state).
    AccuracyBoost, CAMBAccuracyBoost, CLAccuracyBoost
        The overall boost (a third of its excess over 1 goes to CAMB; it multiplies CLAccuracyBoost for the grids),
        CAMB's own, and the grids' own.
    kmax, k_per_logint, lens_potential_accuracy, halofit_version
        CAMB's settings before the boost.
    non_linear_emul : int, default: 2
        2: CAMB's halofit; 1: the EuclidEmulator2 boost on the linear spectrum below z = 10 (needs `euclidemu2`).

    Returns
    -------
    tuple
        (log10k_2D in h/Mpc, z_2D, ln P_lin and ln P_nl in (Mpc/h)^3 flattened in Fortran order, G, z_G, z_1D,
        chi in Mpc/h, omega_nu h^2, ln P_cb,lin), the inputs of `set_cosmology`.
    """
    try:
        import camb
    except ImportError as e:
        raise ImportError("the power tables need CAMB: pip install 'pycosmolike[camb]' (or [forecast], with PyYAML)") \
            from e
    from camb import model

    def As(As_1e9): return 1e-9 * As_1e9
    def wa(w0pwa, w): return w0pwa - w
    def omegabh2(omegab, H0): return omegab*(H0/100)**2
    def omegach2(omegam, omegab, mnu, H0): return (omegam-omegab)*(H0/100)**2-(mnu*(3.046/3)**0.75)/94.0708

    # The boost: a third of its excess over 1 to CAMB.
    CAMBAccuracyBoost = CAMBAccuracyBoost*(1.0 + (AccuracyBoost-1.0)/3.0)
    lens_potential_accuracy = lens_potential_accuracy*CAMBAccuracyBoost
    kmax = kmax*(1.0 + 3*(CAMBAccuracyBoost-1))
    k_per_logint = int(k_per_logint) + int(30*(CAMBAccuracyBoost-1))
    extrap_kmax = 2.5e2*CAMBAccuracyBoost

    # The 1D z grid (distances, growth), the 2D z grid (the spectra; refined by the dyadic factor m), the 140 z nodes
    # CAMB is asked for, and the k grid in 1/Mpc.
    tmp = int(1000 + 250*CAMBAccuracyBoost)
    z_interp_1D = np.concatenate((np.linspace(0.0, 3.0, max(100, int(0.80*tmp)), endpoint=False),
                                  np.linspace(3.0, 50.1, max(100, int(0.40*tmp)), endpoint=False),
                                  np.linspace(1070, 1100, max(50, int(0.10*tmp)))), axis=0)
    m = int(min(2**np.ceil(np.log2(max(1.0, CLAccuracyBoost*AccuracyBoost))), 16))
    z_interp_2D = np.concatenate((np.linspace(0, 3.0, 105*m, endpoint=False),
                                  np.linspace(3.0, 49.99, 34*m + 1)), axis=0)
    len_z_interp_2D = len(z_interp_2D)
    z_interp_2D_camb = np.concatenate((np.linspace(0, 3.0, 105, endpoint=False),
                                       np.linspace(3.0, 49.99, 35)), axis=0)
    log10k_interp_2D = np.linspace(-4.99, 2.0, int(1250+250*CLAccuracyBoost*AccuracyBoost))
    len_log10k_interp_2D = len(log10k_interp_2D)

    pars = camb.set_params(H0=H0, ombh2=omegabh2(omegab, H0), omch2=omegach2(omegam, omegab, mnu, H0), mnu=mnu, omk=0,
                           tau=0.06, As=As(As_1e9), ns=ns, halofit_version=halofit_version, lmax=10,
                           AccuracyBoost=CAMBAccuracyBoost, lens_potential_accuracy=lens_potential_accuracy,
                           num_massive_neutrinos=1, nnu=3.046, accurate_massive_neutrino_transfers=False,
                           k_per_logint=k_per_logint, kmax=kmax)
    pars.set_dark_energy(w=w, wa=wa(w0pwa, w), dark_energy_model='ppf')
    pars.NonLinear = model.NonLinear_both
    pars.set_matter_power(redshifts=z_interp_2D_camb, kmax=kmax, silent=True)
    results = camb.get_results(pars)

    # The interpolators take k in 1/Mpc and return P in Mpc^3; the tables are converted to h units.
    PKL = results.get_matter_power_interpolator(var1="delta_tot", var2="delta_tot", nonlinear=False,
                                                extrap_kmax=extrap_kmax, hubble_units=False, k_hunit=False)
    PKL_cb = results.get_matter_power_interpolator(var1="delta_nonu", var2="delta_nonu", nonlinear=False,
                                                   extrap_kmax=extrap_kmax, hubble_units=False, k_hunit=False)
    PKNL = results.get_matter_power_interpolator(var1="delta_tot", var2="delta_tot", nonlinear=True,
                                                 extrap_kmax=extrap_kmax, hubble_units=False, k_hunit=False)
    lnPL = np.log(PKL.P(z_interp_2D, np.power(10.0, log10k_interp_2D)).flatten(order='F')) + np.log((H0/100.0)**3)
    k_grid = np.power(10.0, log10k_interp_2D)
    lnPL_cb = np.log(PKL_cb.P(z_interp_2D, k_grid).flatten(order='F'))
    lnPL_cb = lnPL_cb + np.log((H0/100.0)**3)

    if non_linear_emul == 1:
        import euclidemu2
        from scipy.interpolate import interp1d
        params = {'Omm': omegam, 'As': As(As_1e9), 'Omb': omegab, 'ns': ns, 'h': H0/100., 'mnu': mnu, 'w': w,
                  'wa': wa(w0pwa, w)}
        kbt, tmp_bt = euclidemu2.get_boost(params, z_interp_2D[z_interp_2D < 10.0],
                                           10**np.linspace(-2.0589, 0.973, len_log10k_interp_2D))
        bt = np.array(tmp_bt, dtype='float64')
        tmp = interp1d(np.log10(kbt), np.log(bt), axis=1, kind='linear', fill_value='extrapolate',
                       assume_sorted=True)(log10k_interp_2D-np.log10(H0/100.))
        tmp[:, 10**(log10k_interp_2D-np.log10(H0/100)) < 8.73e-3] = 0.0
        lnbt = np.zeros((len_z_interp_2D, len_log10k_interp_2D))
        lnbt[z_interp_2D < 10.0, :] = tmp
        lnPNL = np.log(PKNL.P(z_interp_2D, np.power(10.0, log10k_interp_2D)).flatten(order='F')) + np.log((H0/100.0)**3)
        lnPNL = np.where((z_interp_2D < 10)[:, None],
                         lnPL.reshape(len_z_interp_2D, len_log10k_interp_2D, order='F') + lnbt,
                         lnPNL.reshape(len_z_interp_2D, len_log10k_interp_2D, order='F')).ravel(order='F')
    elif non_linear_emul == 2:
        lnPNL = np.log(PKNL.P(z_interp_2D, np.power(10.0, log10k_interp_2D)).flatten(order='F')) + np.log((H0/100.0)**3)
    else:
        raise ValueError(f"non_linear_emul must be 1 (EuclidEmulator2) or 2 (halofit), not {non_linear_emul!r}")
    log10k_interp_2D = log10k_interp_2D - np.log10(H0/100.)

    # G(z) = D(z) (1 + z) from the linear P(k) at k = 0.05/Mpc, on the 1D grid up to the last 2D node, divided by its
    # value there.
    z_growth = z_interp_1D[z_interp_1D <= z_interp_2D[-1]]
    power_ratio = PKL.P(z_growth, 0.05)/PKL.P(0, 0.05)
    G_growth = np.sqrt(power_ratio)*(1 + z_growth)
    z_norm = z_interp_2D[-1]
    power_ratio_norm = PKL.P(z_norm, 0.05)/PKL.P(0, 0.05)
    G_growth = G_growth/(np.sqrt(power_ratio_norm)*(1 + z_norm))

    chi = results.comoving_radial_distance(z_interp_1D) * (H0/100.)
    omegan2 = float(pars.omnuh2)
    return (log10k_interp_2D, z_interp_2D, lnPL, lnPNL, G_growth, z_growth, z_interp_1D, chi, omegan2, lnPL_cb)
