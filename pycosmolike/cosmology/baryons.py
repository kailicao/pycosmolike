"""The baryonic-feedback scenarios, P_hydro/P_DMO on a (log10 k, a) grid, and their loaders into the global bary.

Translates cosmolike/baryons.h and cosmolike/baryons.c (cocoa-cosmolike-core 3ab49b0). The short redshift arrays
zBins_X are typed here (C lines 126-132); the large tables logkBins_X and logPkR_X (C lines 134-9618) are generated
into baryons_data.py by pycosmolike/scripts/extract_baryons_data.py and read through that module.
"""

import numpy as np



# ---------------------------------------------------------------------------
# The loaded baryonic-feedback scenario: the ratio
#
#   S(k, a) = P_hydro(k, a) / P_DMO(k, a)
#
# of a hydrodynamical simulation to its dark-matter-only twin, on a
# (log10 k, a) grid (scenario list and table conventions in baryons.c).
# PkRatio_baryons (cosmo3D.c) interpolates it, and p_nonlin multiplies the
# nonlinear matter power spectrum by the result.
#
#   is_Pk_bary - 1 once init_baryons or init_baryons_from_hdf5_file has
#                loaded a scenario; 0 after reset_bary_struct (no baryonic
#                contamination: PkRatio_baryons returns 1)
#   Na_bins    - number of scale-factor (snapshot) nodes
#   Nk_bins    - number of wavenumber nodes
#   a_bins     - a = 1/(1+z) of the snapshots, strictly increasing
#   logk_bins  - log10(k / (h/Mpc)), strictly increasing
#   log_PkR    - log10 S in gsl_interp2d layout, k index fastest:
#                log_PkR[ia*Nk_bins + ik] = log10 S at (logk_bins[ik],
#                a_bins[ia])
#   T          - interpolation type, gsl_interp2d_bilinear (a static GSL
#                object, never freed)
#   interp2d   - GSL interpolator over (logk_bins, a_bins, log_PkR)
# ---------------------------------------------------------------------------
class barypara:
    """The loaded baryonic-feedback scenario, log10 P_hydro/P_DMO on a (log10 k, a) grid, with its GSL interpolator.

    Translates: cosmolike/baryons.h#barypara (3ab49b0)
    """

    def __init__(self) -> None:
        # The fields (header lines 34-44).
        self.is_Pk_bary: int = 0
        self.Na_bins: int = 0
        self.Nk_bins: int = 0
        self.a_bins: np.ndarray | None = None  # double*
        self.logk_bins: np.ndarray | None = None  # double*
        self.log_PkR: np.ndarray | None = None  # double*
        self.T = None  # gsl_interp2d_type*
        self.interp2d = None  # gsl_interp2d*


# The global scenario, empty (C lines 22-31; declared extern in header line 46).
bary = barypara()
bary.is_Pk_bary = 0
bary.Na_bins = 0
bary.Nk_bins = 0
bary.a_bins = None
bary.logk_bins = None
bary.log_PkR = None
bary.interp2d = None


def reset_bary_struct(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("reset_bary_struct: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/baryons.py, reset_bary_struct)")


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# COMPILED-IN BARYONIC SCENARIOS
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Each scenario tabulates the baryonic-feedback ratio
#
#   S(k, z) = P_hydro(k, z) / P_DMO(k, z),
#
# the matter power spectrum of a hydrodynamical simulation divided by that
# of its dark-matter-only (DMO) twin, run from the same initial conditions
# so that cosmic variance largely cancels in the ratio. The ratio is taken
# to be independent of cosmology: p_nonlin (cosmo3D.c) multiplies the
# nonlinear P(k) of the sampled cosmology by S read at the same k in h/Mpc,
# although each simulation has its own h (Huang et al. 2021, 2007.15026,
# sec. 2.1).
#
# Arrays of scenario X:
#   zBins_X[Na]       snapshot redshifts, strictly decreasing to z = 0
#                     (set_baryon_arrays_generic stores a = 1/(1+z),
#                     strictly increasing, as GSL requires)
#   logkBins_X[Nk]    log10(k / (h/Mpc)), strictly increasing, from
#                     k = 5e-4 to 1500 h/Mpc
#   logPkR_X[Nk][Na]  log10 S; row j is the wavenumber logkBins_X[j],
#                     column i the redshift zBins_X[i]
#
# The wavenumber rows come in three ranges:
#   - below the smallest k measured in the simulation box (0.016 to
#     0.22 h/Mpc, depending on the scenario): padding that takes S to 1
#     at k = 5e-4 h/Mpc;
#   - from there to k = 31 h/Mpc (32 h/Mpc for HzAGN): the measured
#     simulation ratio;
#   - above it, up to 1500 h/Mpc: not simulation data. log10 S continues a
#     quadratic spline in log10 k fitted to the ratio at 10 < k < 30 h/Mpc
#     (Huang et al. 2019, 1809.01146, App. B), and S rises there: at
#     z = 0, S(1500 h/Mpc) runs from 1.5 (mb2) to 220 (BAHAMAS_T76).
#
#   label         simulation                               suffix X
#   TNG100-1      IllustrisTNG (TNG100)                    TNG100
#   HzAGN-1       Horizon-AGN                              HzAGN
#   mb2-1         MassiveBlack-II                          mb2
#   illustris-1   Illustris                                illustris
#   eagle-1       EAGLE                                    eagle
#   owls_AGN-1    cosmo-OWLS AGN, Delta T_heat = 10^8.0 K  cowls_AGN_T80
#   owls_AGN-2    cosmo-OWLS AGN, Delta T_heat = 10^8.5 K  cowls_AGN_T85
#   owls_AGN-3    cosmo-OWLS AGN, Delta T_heat = 10^8.7 K  cowls_AGN_T87
#   BAHAMAS-1     BAHAMAS, Delta T_heat = 10^7.8 K         BAHAMAS_T78
#   BAHAMAS-2     BAHAMAS, Delta T_heat = 10^7.6 K         BAHAMAS_T76
#   BAHAMAS-3     BAHAMAS, Delta T_heat = 10^8.0 K         BAHAMAS_T80
#
# The label is the argument of init_baryons. Delta T_heat, the temperature
# increase given to the gas that AGN feedback heats, sets the feedback
# strength (10^7.8 K is the BAHAMAS fiducial). The three variants of a
# suite share one redshift array (zBins_cowls_AGN, zBins_BAHAMAS, which
# hold the same redshifts), and their logkBins arrays are identical.
# init_baryons_from_hdf5_file reads the same tables, and others, from an
# HDF5 library (layout above that function).
# ---------------------------------------------------------------------------

# The snapshot redshifts (C lines 126-132); the large tables logkBins_X and
# logPkR_X (C lines 134-9618) are in baryons_data.
zBins_TNG100 = np.array([3.71, 3.49, 3.28, 2.90, 2.44, 2.1, 1.74, 1.41, 1.04, 0.7, 0.35, 0.18, 0.0])
zBins_HzAGN = np.array([4.9285, 4.249, 3.7384, 3.33445, 3.00295, 1.96615, 1.02715, 0.519195, 0.22878, 0.017865,
                        0.0])
zBins_mb2 = np.array([3.5, 3.25, 2.8, 2.45, 2.1, 2.0, 1.8, 1.7, 1.6, 1.4, 1.2, 1.1, 1.0, 0.8, 0.7, 0.6, 0.4, 0.35,
                      0.2, 0.0625, 0.0])
zBins_illustris = np.array([3.5, 3.49, 3.28, 3.08, 2.90, 2.73, 2.44, 2.1, 2.0, 1.82, 1.74, 1.6, 1.41, 1.21, 1.04, 1.0,
                            0.79, 0.7, 0.6, 0.4, 0.35, 0.2, 0.0])
zBins_eagle = np.array([3.53, 3.02, 2.48, 2.24, 2.01, 1.74, 1.49, 1.26, 1.0, 0.74, 0.5, 0.27, 0.0])
zBins_cowls_AGN = np.array([3.0, 2.75, 2.50, 2.25, 2.00, 1.75, 1.50, 1.25, 1.00, 0.75, 0.50, 0.375, 0.25, 0.125, 0.0])
zBins_BAHAMAS = np.array([3.0, 2.75, 2.50, 2.25, 2.00, 1.75, 1.50, 1.25, 1.00, 0.75, 0.50, 0.375, 0.25, 0.125, 0.0])
