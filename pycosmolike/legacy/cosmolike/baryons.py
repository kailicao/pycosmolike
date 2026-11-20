"""The baryonic-feedback scenarios, P_hydro/P_DMO on a (log10 k, a) grid, and their loaders into the global bary.

Translates cosmolike/baryons.h and cosmolike/baryons.c (cocoa-cosmolike-core 3ab49b0). The short redshift arrays
zBins_X are typed here (C lines 126-132); the large tables logkBins_X and logPkR_X (C lines 134-9618) are generated
into baryons_data.py by pycosmolike/scripts/extract_baryons_data.py and read through that module.
"""

import numpy as np

from pycosmolike.legacy import gsl, hdf5, log
from pycosmolike.legacy.cosmolike import baryons_data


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


# ---------------------------------------------------------------------------
# Unload the scenario: free the tables and the GSL interpolator, zero the
# grid sizes and set is_Pk_bary = 0, so that PkRatio_baryons returns 1 (no
# baryonic contamination) until init_baryons or init_baryons_from_hdf5_file
# loads another scenario.
# ---------------------------------------------------------------------------
def reset_bary_struct() -> None:
    """Unload the scenario: drop the tables and the interpolator, zero the sizes, and set bary.is_Pk_bary = 0.

    Translates: cosmolike/baryons.c#reset_bary_struct (3ab49b0)

    Returns nothing.
    """
    # `cosmolike/baryons.c`, suspected bug 3: neither this function nor the two loaders redraw a cache key, so a data
    # vector computed next at the same cosmology and nuisance parameters is the cached one; kept as in the C.
    # Switch off and zero the sizes (C lines 41-44).
    bary.is_Pk_bary = 0
    bary.T = None
    bary.Na_bins = 0
    bary.Nk_bins = 0

    # Free the tables and the interpolator (C lines 46-65).
    if (bary.a_bins is not None):
        # free(bary.a_bins): nothing in Python
        bary.a_bins = None
    if (bary.logk_bins is not None):
        # free(bary.logk_bins): nothing in Python
        bary.logk_bins = None
    if (bary.log_PkR is not None):
        # free(bary.log_PkR): nothing in Python
        bary.log_PkR = None
    if (bary.interp2d is not None):
        gsl.gsl_interp2d_free(bary.interp2d)
        bary.interp2d = None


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


# ---------------------------------------------------------------------------
# Copy one compiled-in scenario into the bary struct and build its GSL
# bilinear interpolator on the (log10 k, a) grid.
#
# The caller (init_baryons) has emptied the struct (reset_bary_struct) and
# set bary.Nk_bins and bary.Na_bins to the table dimensions. Stored, with
# i the redshift node and j the wavenumber node:
#
#   bary.a_bins[i]              = 1/(1 + zbins[i])
#   bary.logk_bins[j]           = logkBins[j]
#   bary.log_PkR[i*Nk_bins + j] = logPkR[j][i]
#
# zbins decreases, so a_bins increases, as gsl_interp2d_init requires;
# gsl_interp2d_set(interp2d, log_PkR, j, i, ...) writes the GSL layout,
# with the x = log10 k index running fastest. PkRatio_baryons (cosmo3D.c)
# takes k in (c/H0)^-1 units, converts it to h/Mpc (k/coverH0), evaluates
# the interpolator at (log10 k, a) with gsl_interp2d_eval_extrap_e and
# returns S = 10^result; outside the grid (z above the first snapshot, k
# outside 5e-4 to 1500 h/Mpc) GSL extends the bilinear form of the edge
# cell.
#
# logPkR is a C99 variable-length-array parameter: its row length nzbins
# must come before it in the parameter list, so that the compiler can
# place logPkR[j][i] at offset j*nzbins + i from logPkR[0][0].
# ---------------------------------------------------------------------------
def set_baryon_arrays_generic(zbins: np.ndarray, logkBins: np.ndarray, nzbins: int, logPkR: np.ndarray) -> None:
    """Copy one compiled-in scenario into bary (a = 1/(1+z), log10 k, GSL-layout log10 S); build the interpolator.

    Translates: cosmolike/baryons.c#set_baryon_arrays_generic (3ab49b0)

    zbins: snapshot redshifts, strictly decreasing (length Na_bins); logkBins: log10(k / (h/Mpc)), strictly increasing
    (length Nk_bins); nzbins: row length of logPkR, the number of redshift nodes (= bary.Na_bins; the C's
    variable-length-array bound, the 2D array's own shape in Python); logPkR: log10 S, [Nk_bins][nzbins].
    Returns nothing; fills bary.a_bins, logk_bins, log_PkR, T and interp2d, and stops the program if an allocation or
    a GSL call fails.
    """
    # Allocate the three tables (C lines 9697-9718).
    bary.a_bins = np.empty(bary.Na_bins)  # malloc

    if bary.a_bins is None:
        log.log_fatal("array allocation failed")
        raise SystemExit(1)

    bary.logk_bins = np.empty(bary.Nk_bins)  # malloc

    if bary.logk_bins is None:
        log.log_fatal("array allocation failed")
        raise SystemExit(1)

    bary.log_PkR = np.empty(bary.Nk_bins*bary.Na_bins)  # malloc

    if bary.log_PkR is None:
        log.log_fatal("array allocation failed")
        raise SystemExit(1)

    # The bilinear interpolator (C lines 9720-9732).
    bary.T = gsl.gsl_interp2d_bilinear  # (gsl_interp2d_type*) cast

    bary.interp2d = gsl.gsl_interp2d_alloc(
        bary.T,  # (const gsl_interp2d_type*) cast
        bary.Nk_bins,
        bary.Na_bins
    )

    if bary.interp2d is None:
        log.log_fatal("array allocation failed")
        raise SystemExit(1)

    # a = 1/(1+z), log10 k, and log10 S transposed into GSL's layout (C lines 9734-9759).
    for i in range(bary.Na_bins):
        bary.a_bins[i] = 1./(1 + zbins[i])

        for j in range(bary.Nk_bins):
            if (i == 0):
                bary.logk_bins[j] = logkBins[j]

            status = gsl.gsl_interp2d_set(
                bary.interp2d,
                bary.log_PkR,
                j,
                i,
                logPkR[j, i]
            )

            if (status):
                # `cosmolike/baryons.c`, suspected bug 2: the GSL message is passed as a format string.
                log.log_fatal(gsl.gsl_strerror(status))
                raise SystemExit(1)

    # Initialize the interpolator (C lines 9761-9774).
    status = gsl.gsl_interp2d_init(
        bary.interp2d,
        bary.logk_bins,
        bary.a_bins,
        bary.log_PkR,
        bary.Nk_bins,
        bary.Na_bins
    )

    if (status):
        # `cosmolike/baryons.c`, suspected bug 2: the GSL message is passed as a format string.
        log.log_fatal(gsl.gsl_strerror(status))
        raise SystemExit(1)


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Load a compiled-in scenario into the bary struct and switch the baryonic
# contamination on (bary.is_Pk_bary = 1).
#
# Unloads any previous scenario (reset_bary_struct), sets Nk_bins and
# Na_bins to the dimensions of the chosen tables and copies them with
# set_baryon_arrays_generic. The labels and their simulations are listed
# above the tables, at the top of this file. init_baryons_contamination
# (generic_interface.cpp) builds the label from the user spelling, e.g.
# "owls_agn_t85" -> "owls_AGN-2".
# ---------------------------------------------------------------------------
def init_baryons(sim: str) -> None:
    """Load a compiled-in scenario by its label and switch the baryonic contamination on (bary.is_Pk_bary = 1).

    Translates: cosmolike/baryons.c#init_baryons (3ab49b0)

    sim: scenario label "name-tag", case-sensitive (e.g. "TNG100-1").
    Returns nothing; stops the program for an unknown label.
    """
    # Unload any previous scenario (C line 9801).
    reset_bary_struct()

    # The scenario by label (C lines 9803-9917).
    if sim == "TNG100-1":  # strcmp(sim, "TNG100-1") == 0
        bary.Nk_bins = 325
        bary.Na_bins = 13
        set_baryon_arrays_generic(
            zBins_TNG100,
            baryons_data.logkBins_TNG100,
            bary.Na_bins,
            baryons_data.logPkR_TNG100
        )
    elif sim == "HzAGN-1":
        bary.Nk_bins = 675
        bary.Na_bins = 11
        set_baryon_arrays_generic(
            zBins_HzAGN,
            baryons_data.logkBins_HzAGN,
            bary.Na_bins,
            baryons_data.logPkR_HzAGN
        )
    elif sim == "mb2-1":
        bary.Nk_bins = 350
        bary.Na_bins = 21
        set_baryon_arrays_generic(
            zBins_mb2,
            baryons_data.logkBins_mb2,
            bary.Na_bins,
            baryons_data.logPkR_mb2
        )
    elif sim == "illustris-1":
        bary.Nk_bins = 323
        bary.Na_bins = 23
        set_baryon_arrays_generic(
            zBins_illustris,
            baryons_data.logkBins_illustris,
            bary.Na_bins,
            baryons_data.logPkR_illustris
        )
    elif sim == "eagle-1":
        bary.Nk_bins = 309
        bary.Na_bins = 13
        set_baryon_arrays_generic(
            zBins_eagle,
            baryons_data.logkBins_eagle,
            bary.Na_bins,
            baryons_data.logPkR_eagle
        )
    elif sim == "owls_AGN-1":  # owls_AGN_T80 = owls_AGN-1
        bary.Nk_bins = 326
        bary.Na_bins = 15
        set_baryon_arrays_generic(
            zBins_cowls_AGN,
            baryons_data.logkBins_cowls_AGN_T80,
            bary.Na_bins,
            baryons_data.logPkR_cowls_AGN_T80
        )
    elif sim == "owls_AGN-2":  # owls_AGN_T85 = owls_AGN-2
        bary.Nk_bins = 326
        bary.Na_bins = 15
        set_baryon_arrays_generic(
            zBins_cowls_AGN,
            baryons_data.logkBins_cowls_AGN_T85,
            bary.Na_bins,
            baryons_data.logPkR_cowls_AGN_T85
        )
    elif sim == "owls_AGN-3":  # owls_AGN_T87 = owls_AGN-3
        bary.Nk_bins = 326
        bary.Na_bins = 15
        set_baryon_arrays_generic(
            zBins_cowls_AGN,
            baryons_data.logkBins_cowls_AGN_T87,
            bary.Na_bins,
            baryons_data.logPkR_cowls_AGN_T87
        )
    elif sim == "BAHAMAS-2":  # "BAHAMAS_T76" = "BAHAMAS-2"
        bary.Nk_bins = 380
        bary.Na_bins = 15
        set_baryon_arrays_generic(
            zBins_BAHAMAS,
            baryons_data.logkBins_BAHAMAS_T76,
            bary.Na_bins,
            baryons_data.logPkR_BAHAMAS_T76
        )
    elif sim == "BAHAMAS-1":  # "BAHAMAS_T78" = "BAHAMAS-1"
        bary.Nk_bins = 380
        bary.Na_bins = 15
        set_baryon_arrays_generic(
            zBins_BAHAMAS,
            baryons_data.logkBins_BAHAMAS_T78,
            bary.Na_bins,
            baryons_data.logPkR_BAHAMAS_T78
        )
    elif sim == "BAHAMAS-3":  # BAHAMAS_T80 = BAHAMAS-3
        bary.Nk_bins = 380
        bary.Na_bins = 15

        set_baryon_arrays_generic(
            zBins_BAHAMAS,
            baryons_data.logkBins_BAHAMAS_T80,
            bary.Na_bins,
            baryons_data.logPkR_BAHAMAS_T80
        )
    else:
        log.log_fatal("option not implemented")
        raise SystemExit(1)

    # Switch the contamination on (C line 9919).
    bary.is_Pk_bary = 1


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Load scenario tag of simulation group sim from an HDF5 library file into
# the bary struct and switch the baryonic contamination on
# (bary.is_Pk_bary = 1). The conventions are those of the compiled-in
# tables (top of this file); the datasets are read as float and converted
# to double:
#
#   /<sim>/zBins             snapshot redshifts, strictly decreasing;
#                            attribute Na_bins = their number
#   /<sim>/logkBins          log10(k / (h/Mpc)), strictly increasing;
#                            attribute Nk_bins = their number
#   /<sim>/logPkR/sim<tag>   log10 S, [Nk_bins][Na_bins], row-major
#
# The baryons_logPkR.h5 library in projects/<project>/data holds the 11
# compiled-in scenarios (groups TNG100, HzAGN, mb2, illustris and eagle
# with sim1; owls_AGN and BAHAMAS with sim1 to sim3, numbered as the
# labels) and the 400 ANTILLES runs of Salcido et al. 2023 (2305.09710;
# group antilles, sim1 to sim400).
# ---------------------------------------------------------------------------
def init_baryons_from_hdf5_file(sim: str, tag: int, allsims: str) -> None:
    """Load scenario tag of group sim from the HDF5 library allsims and switch the contamination on (is_Pk_bary = 1).

    Translates: cosmolike/baryons.c#init_baryons_from_hdf5_file (3ab49b0)

    sim: simulation group, e.g. "BAHAMAS"; tag: scenario number in the group (dataset sim<tag>); allsims: path of the
    HDF5 library file.
    Returns nothing; stops the program if the file, a dataset or an attribute cannot be read, or an allocation fails.
    """
    # Declarations, and unload any previous scenario (C lines 9957-9959): char ch[1000]; float* tmp; hid_t fid;
    # herr_t status; hid_t dtset; hid_t att; are set below before they are read.
    reset_bary_struct()

    # Open the library (C lines 9961-9962).
    fid = hdf5.H5Fopen(allsims, hdf5.H5F_ACC_RDONLY, hdf5.H5P_DEFAULT)
    if (fid < 0): log.log_fatal("Failed to open HDF5 file %s", allsims); raise SystemExit(1)

    # READ REDSHIFT: Na_bins from the attribute, then a = 1/(1+z) (C lines 9964-10005).
    ch = "/%s/zBins" % sim  # sprintf(ch, "/%s/zBins", sim), into char ch[1000]
    if (len(ch) < 0):  # sprintf's return value, the number of characters written
        log.log_fatal("array allocation failed"); raise SystemExit(1)
    dtset = hdf5.H5Dopen2(fid, ch, hdf5.H5P_DEFAULT)
    if (hdf5.H5I_INVALID_HID == dtset):
        log.log_fatal("Failed to open dataset (file %s, dataset %s)", allsims, sim)
        hdf5.H5Fclose(fid); raise SystemExit(1)
    att = hdf5.H5Aopen(dtset, "Na_bins", hdf5.H5P_DEFAULT)
    if (hdf5.H5I_INVALID_HID == att):
        log.log_fatal("Failed to open attribute (file %s, dataset %s)", allsims, sim)
        hdf5.H5Dclose(dtset); hdf5.H5Fclose(fid); raise SystemExit(1)
    status, bary.Na_bins = hdf5.H5Aread(att, hdf5.H5T_NATIVE_INT32, bary.Na_bins)
    if (status < 0):
        log.log_fatal("Failed to read metadata (file %s, dataset %s)", allsims, sim)
        hdf5.H5Aclose(att); hdf5.H5Dclose(dtset); hdf5.H5Fclose(fid); raise SystemExit(1)
    hdf5.H5Aclose(att)
    tmp = np.zeros(bary.Na_bins, dtype=np.float32)  # calloc
    if (tmp is None):
        log.log_fatal("array allocation failed")
        hdf5.H5Dclose(dtset); hdf5.H5Fclose(fid); raise SystemExit(1)
    # `cosmolike/baryons.c`, suspected bug 1: the whole dataset is read into tmp, sized by the attribute, unchecked.
    status = hdf5.H5Dread(dtset, hdf5.H5T_NATIVE_FLOAT, hdf5.H5S_ALL, hdf5.H5S_ALL, hdf5.H5P_DEFAULT, tmp)
    if (status < 0):
        log.log_fatal("Failed to read data (file %s, dataset %s)", allsims, sim)
        tmp = None; hdf5.H5Dclose(dtset); hdf5.H5Fclose(fid); raise SystemExit(1)  # free(tmp): nothing in Python
    hdf5.H5Dclose(dtset)

    bary.a_bins = np.zeros(bary.Na_bins)  # calloc
    if (bary.a_bins is None):
        log.log_fatal("array allocation failed")
        tmp = None; hdf5.H5Fclose(fid); raise SystemExit(1)  # free(tmp): nothing in Python
    for i in range(bary.Na_bins):
        bary.a_bins[i] = 1.0/(1.0 + float(tmp[i]))
    # free(tmp): nothing in Python
    tmp = None

    # READ LOG(K): Nk_bins from the attribute, then log10 k (C lines 10006-10046).
    ch = "/%s/logkBins" % sim  # sprintf(ch, "/%s/logkBins", sim)
    if (len(ch) < 0):  # sprintf's return value
        log.log_fatal("array allocation failed"); raise SystemExit(1)
    dtset = hdf5.H5Dopen2(fid, ch, hdf5.H5P_DEFAULT)
    if (dtset == hdf5.H5I_INVALID_HID):
        # `cosmolike/baryons.c`, suspected bug 2: exits without closing fid.
        log.log_fatal("Failed to open dataset (file %s, dataset %s)", allsims, sim)
        raise SystemExit(1)
    att = hdf5.H5Aopen(dtset, "Nk_bins", hdf5.H5P_DEFAULT)
    if (hdf5.H5I_INVALID_HID == att):
        log.log_fatal("Failed to open attribute (file %s, dataset %s)", allsims, sim)
        hdf5.H5Dclose(dtset); hdf5.H5Fclose(fid); raise SystemExit(1)
    status, bary.Nk_bins = hdf5.H5Aread(att, hdf5.H5T_NATIVE_INT32, bary.Nk_bins)
    if (status < 0):
        log.log_fatal("Failed to read metadata (file %s, dataset %s)", allsims, sim)
        hdf5.H5Aclose(att); hdf5.H5Dclose(dtset); hdf5.H5Fclose(fid); raise SystemExit(1)
    hdf5.H5Aclose(att)
    tmp = np.zeros(bary.Nk_bins, dtype=np.float32)  # calloc
    if (tmp is None):
        log.log_fatal("array allocation failed")
        hdf5.H5Dclose(dtset); hdf5.H5Fclose(fid); raise SystemExit(1)
    # `cosmolike/baryons.c`, suspected bug 1: the whole dataset is read into tmp, sized by the attribute, unchecked.
    status = hdf5.H5Dread(dtset, hdf5.H5T_NATIVE_FLOAT, hdf5.H5S_ALL, hdf5.H5S_ALL, hdf5.H5P_DEFAULT, tmp)
    if (status < 0):
        log.log_fatal("Failed to read data (file %s, dataset %s)", allsims, sim)
        tmp = None; hdf5.H5Dclose(dtset); hdf5.H5Fclose(fid); raise SystemExit(1)  # free(tmp): nothing in Python
    hdf5.H5Dclose(dtset)

    bary.logk_bins = np.zeros(bary.Nk_bins)  # calloc
    if (bary.logk_bins is None):
        log.log_fatal("array allocation failed")
        tmp = None; hdf5.H5Fclose(fid); raise SystemExit(1)  # free(tmp): nothing in Python
    for i in range(bary.Nk_bins):
        bary.logk_bins[i] = float(tmp[i])
    # free(tmp): nothing in Python
    tmp = None

    # READ P(K,Z): the table, set into GSL's layout (C lines 10047-10089).
    ch = "/%s/logPkR/sim%d" % (sim, tag)  # sprintf(ch, "/%s/logPkR/sim%d", sim, tag)
    if (len(ch) < 0):  # sprintf's return value
        log.log_fatal("array allocation failed"); raise SystemExit(1)
    dtset = hdf5.H5Dopen2(fid, ch, hdf5.H5P_DEFAULT)
    if (hdf5.H5I_INVALID_HID == dtset):
        # `cosmolike/baryons.c`, suspected bug 2: exits without closing fid.
        log.log_fatal("Failed to open dataset (file %s, dataset %s)", allsims, sim)
        raise SystemExit(1)
    tmp = np.zeros(bary.Nk_bins*bary.Na_bins, dtype=np.float32)  # calloc
    if (tmp is None):
        log.log_fatal("array allocation failed"); hdf5.H5Fclose(fid); raise SystemExit(1)
    # `cosmolike/baryons.c`, suspected bug 1: the whole dataset is read into tmp, sized by the attributes, unchecked.
    status = hdf5.H5Dread(dtset, hdf5.H5T_NATIVE_FLOAT, hdf5.H5S_ALL, hdf5.H5S_ALL, hdf5.H5P_DEFAULT, tmp)
    if (status < 0):
        log.log_fatal("Failed to read data (file %s, dataset %s)", allsims, sim)
        tmp = None; hdf5.H5Dclose(dtset); hdf5.H5Fclose(fid); raise SystemExit(1)  # free(tmp): nothing in Python
    hdf5.H5Dclose(dtset)
    hdf5.H5Fclose(fid)

    bary.T = gsl.gsl_interp2d_bilinear  # (gsl_interp2d_type*) cast
    bary.interp2d = gsl.gsl_interp2d_alloc(bary.T,  # (const gsl_interp2d_type*) cast
                                           bary.Nk_bins, bary.Na_bins)
    if (bary.interp2d is None):
        log.log_fatal("Failed Allocation GSL struct"); tmp = None; raise SystemExit(1)  # free(tmp): nothing in Python
    bary.log_PkR = np.zeros(bary.Nk_bins*bary.Na_bins)  # calloc
    if (bary.log_PkR is None):
        log.log_fatal("array allocation failed"); tmp = None; raise SystemExit(1)  # free(tmp): nothing in Python
    # OpenMP: parallel for over i (C line 10078)
    for i in range(bary.Na_bins):
        for j in range(bary.Nk_bins):
            status2 = gsl.gsl_interp2d_set(bary.interp2d, bary.log_PkR, j, i,
                                           float(tmp[j*bary.Na_bins+i]))
            if (status2):
                log.log_fatal("gsl error %s", gsl.gsl_strerror(status2))
                tmp = None; raise SystemExit(1)  # free(tmp): nothing in Python
    # free(tmp): nothing in Python
    tmp = None

    # Initialize the interpolator and switch on (C lines 10091-10096).
    status2 = gsl.gsl_interp2d_init(bary.interp2d, bary.logk_bins, bary.a_bins,
                                    bary.log_PkR, bary.Nk_bins, bary.Na_bins)
    if (status2):
        # `cosmolike/baryons.c`, suspected bug 2: the GSL message is passed as a format string.
        log.log_fatal(gsl.gsl_strerror(status2)); raise SystemExit(1)
    bary.is_Pk_bary = 1
