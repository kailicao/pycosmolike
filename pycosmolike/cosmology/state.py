"""The cosmology's share of CosmoLike's global state: the cosmology's parameters and caches (cosmopara, cosmology), the
matter power spectrum's mode (pdeltapara, pdeltaparams), and the FAST-PT tables (FPT, FPTIA, FPTbias).

Moved unchanged from `_cosmolike/cosmolike/structs.py` (cosmolike/structs.h and cosmolike/structs.c,
cocoa-cosmolike-core 3ab49b0), which imports these names, so that every `structs.<name>` is the same object. A module of
its own, which imports only NumPy and the constants, so that it shadows none of the package's modules (`survey.redshift`
is a module) and closes no import cycle.
"""
import numpy as np
from pycosmolike.constants import MAX_GRID_SEGMENTS


class cosmopara:
    """The cosmology: parameters, and the tables handed over by the theory code (P_lin, P_NL, chi(z), G(z)).

    Translates: cosmolike/structs.h#cosmopara (3ab49b0)
    """

    def __init__(self) -> None:
        # CACHE VARIABLES (C lines 170-175).
        self.random: int = 0  # uint64_t

        # COSMO PARAMETERS (C lines 176-191).
        self.Omega_b: float = 0.0  # baryon density paramter
        self.Omega_m: float = 0.0  # matter density parameter
        self.Omega_v: float = 0.0  # cosmogical constant parameter
        self.h0: float = 0.0  # Hubble constant
        self.Omega_nu: float = 0.0  # massive neutrinos today, omega_nu h^2/h^2; part of
        #                             Omega_m = Omega_cdm + Omega_b + Omega_nu
        self.coverH0: float = 0.0  # units for comoving distances - speeds up code
        self.rho_crit: float = 0.0  # = 3 H_0^2/(8 pi G), critical comoving density
        self.MGSigma: float = 0.0
        self.MGmu: float = 0.0
        self.sigma_8: float = 0.0

        # NONLINEAR MATTER POWER SPECTRUM (C lines 192-213).
        # size = (lnP_nk+1,lnP_nz+1)
        # z = lnP[lnP_nk,j<lnP_nz]
        # log10 k (k in h/Mpc) = lnP[i<lnP_nk,lnP_nz]
        # ln P (P in (Mpc/h)^3) = lnP[i<lnP_nk,j<lnP_nz]
        self.lnP_nk: int = 0
        self.lnP_nz: int = 0
        self.lnP: np.ndarray | None = None  # double**
        # Direct-index lookup metadata
        # log10k axis is required to be a single uniform segment.
        # z axis may be piecewise-uniform with up to MAX_GRID_SEGMENTS segments.
        self.lnP_log10k_min: float = 0.0
        self.lnP_log10k_inv_dx: float = 0.0
        self.lnP_z_nseg: int = 0
        self.lnP_z_seg_start: np.ndarray = np.zeros(MAX_GRID_SEGMENTS, dtype=np.int32)
        self.lnP_z_seg_len: np.ndarray = np.zeros(MAX_GRID_SEGMENTS, dtype=np.int32)
        self.lnP_z_seg_xmin: np.ndarray = np.zeros(MAX_GRID_SEGMENTS)
        self.lnP_z_seg_inv_dx: np.ndarray = np.zeros(MAX_GRID_SEGMENTS)

        # LINEAR MATTER POWER SPECTRUM (C lines 214-235).
        # size = (lnPL_nk+1,lnPL_nz+1)
        # z = lnPL[lnPL_nk,j<lnPL_nz]
        # log10 k (k in h/Mpc) = lnPL[i<lnPL_nk,lnPL_nz]
        # ln P (P in (Mpc/h)^3) = lnPL[i<lnPL_nk,j<lnPL_nz]
        self.lnPL_nk: int = 0
        self.lnPL_nz: int = 0
        self.lnPL: np.ndarray | None = None  # double**
        # Direct-index lookup metadata.
        # log10k axis is required to be a single uniform segment.
        # z axis may be piecewise-uniform with up to MAX_GRID_SEGMENTS segments.
        self.lnPL_log10k_min: float = 0.0
        self.lnPL_log10k_inv_dx: float = 0.0
        self.lnPL_z_nseg: int = 0
        self.lnPL_z_seg_start: np.ndarray = np.zeros(MAX_GRID_SEGMENTS, dtype=np.int32)
        self.lnPL_z_seg_len: np.ndarray = np.zeros(MAX_GRID_SEGMENTS, dtype=np.int32)
        self.lnPL_z_seg_xmin: np.ndarray = np.zeros(MAX_GRID_SEGMENTS)
        self.lnPL_z_seg_inv_dx: np.ndarray = np.zeros(MAX_GRID_SEGMENTS)

        # LINEAR CDM + BARYON POWER SPECTRUM P_cb (the matter without the massive neutrinos; required by all halo
        # statistics) (C lines 236-248).
        # size = (lnPL_nk, lnPL_nz), values only:
        # lnPL_cb[i][j] = ln P_cb at (log10k_i, z_j) of lnPL, whose axes and direct-index metadata p_lin_cb reads.
        # NULL = not installed. A new lnPL table drops it (set_linear_power_spectrum): the two are installed as a pair.
        self.lnPL_cb: np.ndarray | None = None  # double**

        # DISTANCE chi(a) (C lines 249-272).
        # z   = chi[0,j<chi_nz]
        # chi = chi[1,j<chi_nz]
        self.chi_nz: int = 0
        self.chi: np.ndarray | None = None  # double**
        # Bucket index of the chi column for a_chi (built by set_chi_bucket_index, which set_distances calls): the
        # range [chi[1][0], chi[1][chi_nz-1]] cut into chi_nbucket equal buckets; chi_bucket[b] is the bracket of
        # bucket b's lower edge.
        self.chi_nbucket: int = 0
        self.chi_bucket: np.ndarray | None = None  # int*
        self.chi_bucket_min: float = 0.0
        self.chi_bucket_inv_dx: float = 0.0
        # Direct-index lookup metadata for the z axis (chi[0]).
        # z axis may be piecewise-uniform with up to MAX_GRID_SEGMENTS segments.
        self.chi_z_nseg: int = 0
        self.chi_z_seg_start: np.ndarray = np.zeros(MAX_GRID_SEGMENTS, dtype=np.int32)
        self.chi_z_seg_len: np.ndarray = np.zeros(MAX_GRID_SEGMENTS, dtype=np.int32)
        self.chi_z_seg_xmin: np.ndarray = np.zeros(MAX_GRID_SEGMENTS)
        self.chi_z_seg_inv_dx: np.ndarray = np.zeros(MAX_GRID_SEGMENTS)

        # GROWTH FACTOR (C lines 273-291).
        # z = G[0,j<G_nz]
        # G = G[1,j<G_nz], with D = G*a (set_growth)
        # f = G[2,j<G_nz], the growth rate dlnD/dlna at the node (set_growth computes it with a five-point stencil
        #     of G)
        self.G_nz: int = 0
        self.G: np.ndarray | None = None  # double**
        # Direct-index lookup metadata for the z axis (G[0]).
        # z axis may be piecewise-uniform with up to MAX_GRID_SEGMENTS segments.
        # Used by f_growth, growfac, norm_growfac, norm_growfac_all.
        self.G_z_nseg: int = 0
        self.G_z_seg_start: np.ndarray = np.zeros(MAX_GRID_SEGMENTS, dtype=np.int32)
        self.G_z_seg_len: np.ndarray = np.zeros(MAX_GRID_SEGMENTS, dtype=np.int32)
        self.G_z_seg_xmin: np.ndarray = np.zeros(MAX_GRID_SEGMENTS)
        self.G_z_seg_inv_dx: np.ndarray = np.zeros(MAX_GRID_SEGMENTS)


class FPT:
    """The FAST-PT tables (parameters for power spectrum passed to FASTPT): output grid, internal grid, and tables.

    Translates: cosmolike/structs.h#FPT (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (C lines 294-303).
        self.N: int = 0  # output grid points (what the likelihood interpolates)
        self.N_int: int = 0  # internal (convolution) grid points; == N: single grid
        self.krange: np.ndarray = np.zeros(2)  # k range [RANGE_MIN, RANGE_MAX] (units of H0/c)
        self.k_cutoff: float = 0.0
        self.sigma4: float = 0.0
        self.tab: np.ndarray | None = None  # double**: output tables
        self.tab_int: np.ndarray | None = None  # double**: internal work tables; aliases tab when N_int == N


class pdeltapara:
    """The power-spectrum run mode.

    Translates: cosmolike/structs.h#pdeltapara (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (C lines 476-479).
        self.runmode: str = ""  # char[CHAR_MAX_SIZE]


FPTIA = FPT()
FPTbias = FPT()
cosmology = cosmopara()


# pdeltaparams, with its static initializer (C lines 18-21).
pdeltaparams = pdeltapara()
pdeltaparams.runmode = "Halofit"


def reset_cosmology_struct() -> None:
    """Set the constants coverH0 and rho_crit, zero the cosmological parameters, and drop the tables.

    Translates: cosmolike/structs.c#reset_cosmology_struct (3ab49b0)

    No parameters; returns nothing.
    """
    # Constants and parameters (C lines 95-105).
    cosmology.coverH0 = 2997.92458
    cosmology.rho_crit = 7.4775e+21
    cosmology.MGSigma = 0.0
    cosmology.MGmu = 0.0
    cosmology.Omega_b = 0.0
    cosmology.Omega_m = 0.0
    cosmology.Omega_v = 0.0
    cosmology.h0 = 0.0
    cosmology.Omega_nu = 0.0
    cosmology.random = 0  # 0.0 in C, stored as uint64_t
    cosmology.sigma_8 = 0.0

    # Tables (C lines 106-124).
    # `cosmolike/structs.c`, suspected bug 1: lnP, lnPL, chi, and G are set to NULL without being freed (a leak in C;
    # nothing in Python), while lnPL_cb and chi_bucket beside them are freed.
    cosmology.lnP_nk = 0
    cosmology.lnP_nz = 0
    cosmology.lnP = None
    cosmology.lnPL_nk = 0
    cosmology.lnPL_nz = 0
    cosmology.lnPL = None
    # the P_cb table belongs to the lnPL table it was installed with (structs.h), so it goes with it; free(NULL) is a
    # no-op on the first call (the global struct starts zeroed)
    # free(cosmology.lnPL_cb): nothing in Python
    cosmology.lnPL_cb = None
    cosmology.chi_nz = 0
    cosmology.chi = None
    # the bucket index belongs to the chi table (structs.h)
    # free(cosmology.chi_bucket): nothing in Python
    cosmology.chi_bucket = None
    cosmology.chi_nbucket = 0
    cosmology.G_nz = 0
    cosmology.G = None
