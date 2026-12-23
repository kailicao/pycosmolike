"""CosmoLike's global state: the structures of structs.h, their global instances, and the reset functions of structs.c,
with the singletons IP and PointMass of generic_interface.hpp.

Translates cosmolike/structs.h and cosmolike/structs.c (cocoa-cosmolike-core 3ab49b0), and the classes IP and
PointMass of cosmolike/generic_interface.hpp. Each `typedef struct` is a plain class whose fields start at the zero
values of C's static storage (NULL pointers are None, char arrays ""); the twelve global variables are module-level
instances, written by the other modules as `structs.cosmology.Omega_m`. `malloc` and `free` become NumPy allocation
and nothing: a freed pointer is set to None. The macros of structs.h are module-level constants. `generic_interface.py`
attaches the members of IP and PointMass that generic_interface.cpp defines (`IP.set_mask = ...`) when it is
imported, so each class exists once, here, and every module that uses one imports it from here. This module imports
only NumPy and `log.py`, so that every module can import it at its top.
"""

import numpy as np

from pycosmolike._translated.lib import log
from pycosmolike._translated.cosmolike import structs  # IP's methods read the structures as structs.<name>.


# =====================================================================================================================
# structs.h: macros (C lines 10-29).
# =====================================================================================================================

# Maximum number of piecewise-uniform segments tracked for grid metadata (C line 11).
MAX_GRID_SEGMENTS = 10

CHAR_MAX_SIZE = 1024
MAX_SIZE_ARRAYS = 20

# Slots of every [min, max] range array (limits.halo_m[], limits.k_cH0[], Ntable.vt[], redshift.shear_zdist_z[][],
# cmb.lk_wxk[], ...) (C lines 16-21).
RANGE_MIN = 0
RANGE_MAX = 1
# third slot of redshift.clustering_zdist_z[][]: the fiducial mean
ZDIST_MEAN = 2

# Slots of every two-entry node-count array of Ntable whose table is computed exactly on coarse nodes and
# spline-upsampled to dense ones (Ntable.N_ell[], dCX_dlnk_nlnk[], halo_hmf_n[][]; N_M[] keeps the two slots, but no
# table reads its coarse entry) (C lines 23-29).
NODES_DENSE = 0    # the nodes the table is read on
NODES_COARSE = 1   # the exact-quadrature nodes; 0 = exact on every dense node


# Slots of Ntable.halo_uks_n[]: coarse node counts of the u_KS tables (both scaled by init_accuracy_boost; u_KS is in
# future_port_unfinished/halo_tsz.c, not compiled) (C lines 52-57).
UKS_N_LNC = 0     # ln c axis
UKS_N_LNZ = 1     # ln z axis
NUKS_N = 2
# Slots of Ntable.halo_uks_m[]: dense refinement factors of the u_KS coarse -> dense splines
# (future_port_unfinished/halo_tsz.c) (C lines 58-65).
UKS_M_LNC2D = 0   # ln c axis of the 2D table
UKS_M_W = 1       # w axis
UKS_M_LNZ = 2     # ln z axis
UKS_M_LNY = 3     # ln y axis
UKS_M_LNC1D = 4   # ln c axis of the 1D table
NUKS_M = 5


# Slots of like.probe[]: 1 = the probe is part of the data vector. The probe strings of init_probes
# (generic_interface.cpp) and init_probes_cluster (generic_interface_cluster.cpp) set them; the cluster probes are
# cluster.probe[] (structs_cluster.h) (C lines 409-423).
PROBE_SS = 0           # cosmic shear (xi+-, C_ss)
PROBE_GS = 1           # galaxy-galaxy lensing (gamma_t, C_gs)
PROBE_GG = 2           # galaxy clustering (w, C_gg)
PROBE_GK = 3           # galaxy x CMB lensing
PROBE_KK = 4           # CMB lensing
PROBE_KS = 5           # CMB lensing x shear
PROBE_GY = 6           # galaxy x tSZ
PROBE_SY = 7           # shear x tSZ
PROBE_KY = 8           # CMB lensing x tSZ
PROBE_YY = 9           # tSZ
NPROBES = 10

# Slots of like.adopt_limber[] (C lines 425-428).
LIMBER_GG = 0          # galaxy clustering
LIMBER_GS = 1          # galaxy-galaxy lensing
NLIMBER = 2


# =====================================================================================================================
# structs.h: the structures.
# =====================================================================================================================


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
        self.light_deflection = None  # Not in the C: (a, Sigma) of `support/deflection.py`; None in general relativity.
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


class sur:
    """The survey: area, galaxy densities, shape noise, unit conversions, and name.

    Translates: cosmolike/structs.h#sur (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (C lines 464-474).
        self.area: float = 0.0  # survey_area in deg^2.
        self.n_gal: float = 0.0  # galaxy density per arcmin^2
        self.sigma_e: float = 0.0  # rms inrinsic ellipticity noise
        self.area_conversion_factor: float = 0.0  # factor from deg^2 to radian^2:
        self.n_gal_conversion_factor: float = 0.0  # factor from n_gal/arcmin^2 to n_gal/radian^2:
        self.n_lens: float = 0.0  # lens galaxy density per arcmin^2
        self.m_lim: float = 0.0
        self.name: str = ""  # char[CHAR_MAX_SIZE]


class tomopara:
    """The tomographic bin pairs of each probe, and the excluded lens-source pairs.

    Translates: cosmolike/structs.h#tomopara (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (C lines 513-523).
        self.shear_Npowerspectra: int = 0  # num shear-shear tomo power combinations
        self.ggl_Npowerspectra: int = 0  # num galaxy-galaxy lensing tomo combinations
        self.clustering_Npowerspectra: int = 0  # num galaxy-galaxy clustering tomo combinations
        self.ggl_exclude: np.ndarray | None = None  # int*: l-s pairs that are excluded in ggl
        self.N_ggl_exclude: int = 0  # number of l-s ggl pairs excluded
        self.random_ggl: int = 0  # uint64_t: new value whenever the ggl pair list can change (bins, ggl_exclude): the
        #                           pair maps test_zoverlap/ZL/ZS/N_ggl rebuild on it


class redshiftparams:
    """The source and lens redshift distributions.

    Translates: cosmolike/structs.h#redshiftparams (3ab49b0)
    """

    def __init__(self) -> None:
        # CACHE VARIABLES (C lines 527-533).
        self.random_shear: int = 0  # uint64_t
        self.random_clustering: int = 0  # uint64_t

        # SOURCE n(Z) (C lines 534-545).
        self.shear_nbin: int = 0  # number of source tomography bins
        self.shear_photoz: int = 0
        self.shear_nzbins: int = 0
        self.shear_zdist_table: np.ndarray | None = None  # double**
        self.shear_zdist_zall: np.ndarray = np.zeros(2)  # [RANGE_MIN, RANGE_MAX] of the whole table
        self.shear_zdist_z: np.ndarray = np.zeros((2, MAX_SIZE_ARRAYS))  # [RANGE_MIN|RANGE_MAX][bin]: each bin's n(z)
        #                                                                  support

        # CLUSTERING n(z) (C lines 546-559).
        self.clustering_nbin: int = 0  # number of lens galaxy bins
        self.clustering_photoz: int = 0
        self.clustering_nzbins: int = 0
        self.clustering_zdist_table: np.ndarray | None = None  # double**
        self.clustering_zdist_zall: np.ndarray = np.zeros(2)  # [RANGE_MIN, RANGE_MAX] of the table
        self.clustering_zdist_z: np.ndarray = np.zeros((3, MAX_SIZE_ARRAYS))  # [RANGE_MIN|RANGE_MAX][bin]: each bin's
        #                                         n(z) support; [ZDIST_MEAN][bin]: its fiducial mean (zmean())


class nuisanceparams:
    """The nuisance parameters: photo-z, shear calibration, galaxy bias, IA, HOD, and gas.

    Translates: cosmolike/structs.h#nuisanceparams (3ab49b0)
    """

    def __init__(self) -> None:
        # CACHE VARIABLES (C lines 307-317).
        self.random_photoz_shear: int = 0  # uint64_t
        self.random_photoz_clustering: int = 0
        self.random_ia: int = 0
        self.random_galaxy_bias: int = 0
        self.random_gas: int = 0  # gas parameters (u_KS, not compiled)
        self.random_ia_halo: int = 0  # halo-model IA parameters (below)

        # INTRINSIC ALIGMENT (C lines 318-343).
        # ia[0][0] = A_ia          if(IA_NLA_LF || IA_REDSHIFT_EVOLUTION)
        # ia[0][1] = eta_ia        if(IA_NLA_LF || IA_REDSHIFT_EVOLUTION)
        # ia[0][2] = eta_ia_highz  if(IA_NLA_LF, Joachimi2012)
        # ia[0][3] = beta_ia       if(IA_NLA_LF, Joachimi2012)
        # ia[0][4] = LF_alpha      if(IA_NLA_LF, Joachimi2012)
        # ia[0][5] = LF_P          if(IA_NLA_LF, Joachimi2012)
        # ia[0][6] = LF_Q          if(IA_NLA_LF, Joachimi2012)
        # ia[0][7] = LF_red_alpha  if(IA_NLA_LF, Joachimi2012)
        # ia[0][8] = LF_red_P      if(IA_NLA_LF, Joachimi2012)
        # ia[0][9] = LF_red_Q      if(IA_NLA_LF, Joachimi2012)
        # ------------------
        # ia[1][0] = A2_ia        if IA_REDSHIFT_EVOLUTION
        # ia[1][1] = eta_ia_tt    if IA_REDSHIFT_EVOLUTION
        # ------------------
        # ia[2][MAX_SIZE_ARRAYS] = b_ta_z[MAX_SIZE_ARRAYS]
        # Question (see the page, structs.h question 2): under IA_REDSHIFT_BINNING the row ia[0][n] holds one A_1 per
        # source bin, which this comment does not list.
        self.IA: int = 0
        self.IA_MODEL: int = 0
        self.IA_code: int = 0  # 0 = CFASTPT; 1 = PyFASTPT;
        self.ia: np.ndarray = np.zeros((MAX_SIZE_ARRAYS, MAX_SIZE_ARRAYS))
        self.oneplusz0_ia: float = 0.0
        self.c1rhocrit_ia: float = 0.0

        # PHOTOZ (C lines 344-351).
        # 1st index: photoz[0][:][:] = SHEAR; photoz[1][:][:] = CLUSTERING
        # 2nd index: photoz[:][0][:] = bias; photoz[:][1][:] = stretch
        self.photoz: np.ndarray = np.zeros((MAX_SIZE_ARRAYS, MAX_SIZE_ARRAYS, MAX_SIZE_ARRAYS))

        # SHEAR CALIBRATION (C lines 352-357).
        self.shear_calibration_m: np.ndarray = np.zeros(MAX_SIZE_ARRAYS)

        # GALAXY BIAS (C lines 358-375).
        # 1st index: b[0][i]: linear galaxy bias in clustering bin i
        #            b[1][i]: nonlinear b2 galaxy bias in clustering bin i
        #            b[2][i]: leading order tidal bs2 galaxy bias in clustering bin i
        #            b[3][i]: nonlinear b3 galaxy bias in clustering bin i
        #            b[4][i]: amplitude of magnification bias in clustering bin i
        #            b[5][i]: nonlocal bK galaxy bias in clustering bin i
        self.gb: np.ndarray = np.zeros((MAX_SIZE_ARRAYS, MAX_SIZE_ARRAYS))  # galaxy bias
        # hod[i][0..5]: HOD of the galaxies in clustering bin i, the five parameters of Zehavi et al. 2011 (log10 M_min,
        # sigma_lgM, log10 M_1, log10 M_0, alpha; masses in M_sun/h) and the central fraction f_c (0 = unset, read as
        # 1). The concentration modification is gc[i].
        self.hod: np.ndarray = np.zeros((MAX_SIZE_ARRAYS, MAX_SIZE_ARRAYS))
        self.gc: np.ndarray = np.zeros(MAX_SIZE_ARRAYS)  # galaxy concentration parameter

        # GAS (C lines 376-393).
        # gas[0] = gas_Gamma_KS; // Gamma in K-S profile
        # gas[1] = gas_beta;     // beta: mass scaling index in bound gas fraction
        # gas[2] = gas_lgM0;     // critical halo mass, below which gas ejection is significant
        # gas[3] = gas_eps1;
        # gas[4] = gas_eps2;
        # gas[5] = gas_alpha;
        # gas[6] = gas_A_star;
        # gas[7] = gas_lgM_star;
        # gas[8] = gas_sigma_star;
        # gas[9] = gas_lgT_w;
        # gas[10] = gas_f_H;
        self.gas: np.ndarray = np.zeros(MAX_SIZE_ARRAYS)  # Compton-Y related variables (read only by
        #                                                   future_port_unfinished/halo_tsz.c, not compiled)

        # HALO-MODEL INTRINSIC ALIGNMENT (Fortuna et al. 2021; halo.c) (C lines 394-406).
        # ia_halo[0] = a_1h (satellite radial alignment amplitude)
        # ia_halo[1] = eta_1h (a_1h (1+z)^eta_1h / (1+z_pivot)^eta_1h)
        # ia_halo[2] = z_pivot
        self.ia_halo: np.ndarray = np.zeros(MAX_SIZE_ARRAYS)
        # red fractions of centrals and satellites (sigmoids in log10 M):
        # [0] lg M_c,cen [1] width_cen [2] lg M_c,sat [3] width_sat
        self.ia_red: np.ndarray = np.zeros(MAX_SIZE_ARRAYS)
        # HOD of the IA (source) population, {lg M_min, sigma_lgM, lg M_1, lg M_0, alpha, f_c} (the Zheng07 form of
        # HOD_nc, HOD_ns)
        self.ia_hod: np.ndarray = np.zeros(MAX_SIZE_ARRAYS)


class likepara:
    """The data vector's configuration: probes, Fourier binning, Limber choices, and model choices.

    Translates: cosmolike/structs.h#likepara (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (C lines 430-447).
        self.Ncl: int = 0
        self.Ncos: int = 0
        self.Ndata: int = 0
        self.lrange: np.ndarray = np.zeros(2, dtype=np.int32)  # multipole range [RANGE_MIN, RANGE_MAX] of the Fourier
        #                                                        bands (like.ell: Ncl log-spaced centers)
        self.ell: np.ndarray | None = None  # double*
        self.cosmax: float = 0.0
        self.Rmin_bias: float = 0.0
        self.Rmin_shear: float = 0.0
        self.lmax_shear: int = 0
        self.bias: int = 0
        self.probe: np.ndarray = np.zeros(NPROBES, dtype=np.int32)  # 1 = the probe is in the data vector; slots
        #                                                             PROBE_* (above likepara)
        self.adopt_limber: np.ndarray = np.zeros(NLIMBER, dtype=np.int32)  # 1 = Limber at every multipole, 0 = the
        #                                                                    non-Limber low-l path; slots LIMBER_*
        self.use_ggl_efficiency_zoverlap: int = 0

        # HALO MODEL CHOICES (C lines 448-461).
        # Question (see the page, structs.h question 1): the comment lists five slots, while bias.c reads slot 5 (bK).
        self.galaxy_bias_model: np.ndarray = np.zeros(MAX_SIZE_ARRAYS, dtype=np.int32)  # [0] = b1, [1] = b2,
        #                                                                     [2] = bs2, [3] = b3, [4] = bmag
        self.halo_model: np.ndarray = np.zeros(MAX_SIZE_ARRAYS, dtype=np.int32)  # [0] = HMF, [1] = BIAS,
        #                                                       [2] = CONCENTRATION, [3] = HALO PROFILE


class lim:
    """Fixed ranges: a_min, the k range, the non-Limber multipole limit, and the halo-model ranges.

    Translates: cosmolike/structs.h#lim (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (C lines 31-50).
        self.a_min: float = 0.0
        self.a_min_hm: float = 0.0
        self.k_cH0: np.ndarray = np.zeros(2)  # k range [RANGE_MIN, RANGE_MAX] in units of H0/c

        self.LMIN_tab: int = 0
        self.LMAX_NOLIMBER: int = 0
        # HALO MODEL
        self.halo_m: np.ndarray = np.zeros(2)  # halo.c mass range [RANGE_MIN, RANGE_MAX] (M_sun/h)
        self.halo_sigma_min: float = 0.0  # sigma-table floor, including covariance tail
        self.halo_uks_c: np.ndarray = np.zeros(2)  # u_KS concentration range [RANGE_MIN, RANGE_MAX]; queries outside
        #                                            are clamped to it (u_KS: future_port_unfinished/halo_tsz.c, not
        #                                            compiled)


class Ntab:
    """The sizes of CosmoLike's internal grids and its accuracy switches.

    Translates: cosmolike/structs.h#Ntab (3ab49b0)
    """

    def __init__(self) -> None:
        # CACHE VARIABLES (C lines 69-74).
        self.random: int = 0  # uint64_t

        # CONTROL NUM POINTS ON COSMOLIKE TABLES (C lines 75-99).
        self.LMAX: int = 0  # Cosmo2d: lmax used to compute 2D correlation function
        self.N_a: int = 0
        self.N_k_lin: int = 0
        self.N_k_nlin: int = 0
        self.N_ell: np.ndarray = np.zeros(2, dtype=np.int32)  # [NODES_DENSE] ell nodes of the C_l tables;
        #   [NODES_COARSE] coarse exact-quadrature ell nodes of the C_ss, C_gs, C_gk and C_ks tables, cubic-spline
        #   upsampled to the dense ones; 0 = exact (C_gg always exact: BAO wiggles)
        self.Ntheta: int = 0
        self.N_M: np.ndarray = np.zeros(2, dtype=np.int32)  # [NODES_DENSE] ln M nodes of the sigma^2(M) halo-model
        #   table over limits.halo_m (sigma2_fields_build in cosmo3D.c adds lower-mass nodes at the same spacing); no
        #   table reads [NODES_COARSE], although structs.c, init_ntable_nm_internal and the accuracy boost still set it
        self.NL_Nell_block: int = 0  # Cosmo2D - NL = NonLimber
        self.NL_Nchi: int = 0  # Cosmo2D - NL = NonLimber
        self.NL_Nchi_boost: float = 0.0  # NL_Nchi multiplier on top of the accuracy boost
        #                                  (init_nonlimber_accuracy_boost; 1 = none)

        # THETA RANGE ON REAL SPACE CORRELATION FUNCTIONS (C lines 100-105).
        self.vt: np.ndarray = np.zeros(2)  # theta range [RANGE_MIN, RANGE_MAX] (radians)

        # CONTROL NUM POINTS EVALUATED ON COSMOLIKE INTEGRALS (C lines 106-111).
        self.high_def_integration: int = 0

        # CONTROL NUM POINTS EVALUATED ON LIMBER DERIVATIVES (C lines 112-122).
        self.dCX_dlnk_nlnk: np.ndarray = np.zeros(2, dtype=np.int32)  # [NODES_DENSE] ln k nodes of the dC_X/dlnk
        #   scale-cut tables; [NODES_COARSE] their coarse exact ln k nodes (the ell axis pairs with
        #   N_ell[NODES_COARSE]; bicubic upsampled); 0 = exact (ln k carries the BAO wiggles)
        self.dCX_dlnk_k: np.ndarray = np.zeros(2)  # k range [RANGE_MIN, RANGE_MAX] of the dC_X/dlnk tables

        # CONTROL NUM POINTS EVALUATED BY FASPT (C lines 123-128).
        self.FPTboost: int = 0

        # HALO MODEL (C lines 129-154).
        self.halo_uks_n: np.ndarray = np.zeros(NUKS_N, dtype=np.int32)  # u_KS coarse nodes (not compiled; boosted);
        #                                                                  slots UKS_N_* (above Ntab)
        self.halo_nfw_n: int = 0  # u_nfw_c dense ln t nodes (halo.c; boosted)
        self.halo_spline_pad: int = 0  # exact coarse nodes beyond each end of every halo.c coarse -> dense spline
        #                                (tinker_alpha, coarse ln k of p_gm/p_gg; the u_KS axes)
        self.halo_uks_m: np.ndarray = np.zeros(NUKS_M, dtype=np.int32)  # u_KS dense refinement factors; slots UKS_M_*
        # mass-function table sizes, one entry per like.halo_model[0] option (HMF_TINKER_2010: the tinker_alpha
        # normalization table)
        self.halo_hmf_n: np.ndarray = np.zeros((2, MAX_SIZE_ARRAYS), dtype=np.int32)  # [NODES_COARSE] exact aa nodes
        #   on [0.25, 1]; [NODES_DENSE] dense aa lookup nodes
        self.halo_nm: int = 0  # spectra GL mass nodes at high_def_integration 0 (x2 at 1, x4 at 2, then 1024, GSL's
        #                        largest tabulated rule, from 3 on; not boosted)
        self.halo_nk_step: int = 0  # p_gm/p_gg coarse ln k step at high_def_integration 0 (halved per rung, down to
        #                             exact; not boosted)
        self.halo_na_lens: int = 0  # p_gm/p_gg a nodes per lens bin (boosted)
        self.halo_ia_lmax: int = 0  # halo-model IA: highest multipole (2, 4 or 6)
        self.halo_ia_na: int = 0  # halo-model IA tables: a nodes over the source range (boosted)

        # n(z) fin-sampling (C lines 155-165).
        self.nz_fine_sampling_factor: int = 0
        self.photoz_histogram_akima: int = 0  # 0: midpoint, 1: histogram + Akima
        self.photoz_histogram_akima_factor: int = 0  # 3, 5 or 7, independent of accuracy
        self.photoz_interpolation_type: int = 0  # 0: cspline, 1: linear, 2+: steffen (see basics.c: malloc_gsl_interp)
        self.photoz_zmid_convention: int = 0  # 0: n(z) z column = Z_LOW (left bin edges); 1: Z_MID (sample points)
        self.FPT_internal_accuracy_boost: float = 0.0  # C-FAST-PT convolution grid / output grid (pt_cfastpt.c)


class CMBparams:
    """The CMB-lensing settings: beam, HEALPix window, multipole ranges, and the kk band powers.

    Translates: cosmolike/structs.h#CMBparams (3ab49b0)
    """

    def __init__(self) -> None:
        # CACHE VARIABLES (C lines 483-488).
        self.random: int = 0  # uint64_t

        # To be applied on w_xk (real space cross-corr w/ cmb lensing) (C lines 489-500).
        # Why? cross-correlations are measured by projecting the CMB lensing potential into healpix map, then smoothed
        # by a Gaussian beam then cross-correlating with galaxy catalog using TreeCorr.
        self.fwhm: float = 0.0  # beam fwhm in rad (smoothed by a Gaussian beam)
        self.healpixwin_ncls: int = 0  # Precomputed HealPix window function
        self.healpixwin: np.ndarray | None = None  # double*
        self.lk_wxk: np.ndarray = np.zeros(2, dtype=np.int32)  # multipole range [RANGE_MIN, RANGE_MAX] of the w_xk sums

        # auto-correlation kk bandpower (C lines 501-510).
        self.nbp_kk: int = 0
        self.lbp_kk: np.ndarray = np.zeros(2, dtype=np.int32)  # multipole range [RANGE_MIN, RANGE_MAX] of the kk bands
        self.alpha_Hartlap_cov_kkkk: float = 0.0
        self.theory_offset_kk: np.ndarray | None = None  # double*
        self.binning_matrix_kk: np.ndarray | None = None  # double**


# =====================================================================================================================
# structs.c: the global structures (C lines 8-49; declared extern in structs.h, C lines 570-592).
# =====================================================================================================================


FPTIA = FPT()
FPTbias = FPT()
cosmology = cosmopara()


# pdeltaparams, with its static initializer (C lines 18-21).
pdeltaparams = pdeltapara()
pdeltaparams.runmode = "Halofit"


tomo = tomopara()
redshift = redshiftparams()


survey = sur()


nuisance = nuisanceparams()


like = likepara()


# cmb, with its static initializer (C lines 23-35).
cmb = CMBparams()
cmb.random = 0  # 0.0 in C, stored as uint64_t
cmb.fwhm = 0.0
cmb.healpixwin_ncls = 0
cmb.healpixwin = None
cmb.lk_wxk[:] = [0, 0]
cmb.alpha_Hartlap_cov_kkkk = 1.0
cmb.nbp_kk = 0
cmb.lbp_kk[:] = [0, 0]
cmb.binning_matrix_kk = None
cmb.theory_offset_kk = None


# limits, with its static initializer (C lines 37-47); a_min_hm is not initialized (0).
limits = lim()
limits.a_min = 1.0/(1.0 + 40.0)    # a_min (z = 40, needed for CMB lensing)
limits.k_cH0[:] = [2.e-2, 3.e+6]   # k range in units of H0/c
limits.LMIN_tab = 20               # LMIN_tab
limits.LMAX_NOLIMBER = 150         # LMAX_NOLIMBER
limits.halo_m[:] = [1.0e+4, 1.0e+17]  # halo.c mass range (M_sun/h)
limits.halo_sigma_min = 1.0e-40    # sigma coverage, not the HOD mass cutoff
limits.halo_uks_c[:] = [0.05, 100.0]  # u_KS concentration range (not compiled; queries outside are clamped to it)


Ntable = Ntab()


# structs.h also declares reset_bary_struct (C line 604), which is defined in baryons.c
# (pycosmolike/_translated/cosmolike/baryons.py).


# =====================================================================================================================
# structs.c: the reset functions (C lines 51-307).
# =====================================================================================================================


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


def reset_tomo_struct() -> None:
    """Zero the pair counts, free tomo.ggl_exclude, and reset tomo.random_ggl.

    Translates: cosmolike/structs.c#reset_tomo_struct (3ab49b0)

    No parameters; returns nothing.
    """
    # Pair counts and excluded pairs (C lines 129-137).
    tomo.shear_Npowerspectra = 0
    tomo.clustering_Npowerspectra = 0
    tomo.ggl_Npowerspectra = 0
    if tomo.ggl_exclude is not None:
        # free(tomo.ggl_exclude): nothing in Python
        tomo.ggl_exclude = None
    tomo.N_ggl_exclude = 0
    tomo.random_ggl = 0


def reset_redshift_struct() -> None:
    """Free the source and lens n(z) tables and zero the bin counts, ranges, and cache keys.

    Translates: cosmolike/structs.c#reset_redshift_struct (3ab49b0)

    No parameters; returns nothing.
    """
    # Cache keys (C lines 142-143).
    redshift.random_shear = 0  # 0.0 in C, stored as uint64_t
    redshift.random_clustering = 0  # 0.0 in C, stored as uint64_t

    # Sources (C lines 145-153).
    redshift.shear_nbin = 0
    redshift.shear_photoz = 0
    if redshift.shear_zdist_table is not None:
        # free(redshift.shear_zdist_table): nothing in Python
        redshift.shear_zdist_table = None
    redshift.shear_nzbins = 0
    redshift.shear_zdist_zall[RANGE_MIN] = 0.0
    redshift.shear_zdist_zall[RANGE_MAX] = 0.0

    # Lenses (C lines 155-163).
    redshift.clustering_nbin = 0
    redshift.clustering_nzbins = 0
    if redshift.clustering_zdist_table is not None:
        # free(redshift.clustering_zdist_table): nothing in Python
        redshift.clustering_zdist_table = None
    redshift.clustering_photoz = 0
    redshift.clustering_zdist_zall[RANGE_MIN] = 0.0
    redshift.clustering_zdist_zall[RANGE_MAX] = 0.0

    # Each bin's support and mean (C lines 165-171).
    for i in range(MAX_SIZE_ARRAYS):
        redshift.shear_zdist_z[RANGE_MIN, i] = 0.0
        redshift.shear_zdist_z[RANGE_MAX, i] = 0.0
        redshift.clustering_zdist_z[RANGE_MIN, i] = 0.0
        redshift.clustering_zdist_z[RANGE_MAX, i] = 0.0
        redshift.clustering_zdist_z[ZDIST_MEAN, i] = 0.0


def reset_nuisance_struct() -> None:
    """Zero every nuisance array, set the photo-z stretches to 1, c1rhocrit_ia to 0.01389, and the IA model to none.

    Translates: cosmolike/structs.c#reset_nuisance_struct (3ab49b0)

    No parameters; returns nothing.
    """
    # Cache keys; random_galaxy_bias and random_gas are not reset (C lines 195-198).
    nuisance.random_ia = 0  # 0.0 in C, stored as uint64_t
    nuisance.random_ia_halo = 0
    nuisance.random_photoz_shear = 0
    nuisance.random_photoz_clustering = 0

    # Arrays; photo-z stretches to 1 (C lines 199-221).
    for i in range(MAX_SIZE_ARRAYS):
        nuisance.shear_calibration_m[i] = 0.0
        nuisance.gc[i] = 0.0
        nuisance.gas[i] = 0.0
        nuisance.ia_halo[i] = 0.0
        nuisance.ia_red[i] = 0.0
        nuisance.ia_hod[i] = 0.0
        for j in range(MAX_SIZE_ARRAYS):
            nuisance.ia[i, j] = 0.0
            nuisance.ia[i, j] = 0.0
            nuisance.ia[i, j] = 0.0
            nuisance.gb[i, j] = 0.0
            nuisance.hod[i, j] = 0.0
            for k in range(MAX_SIZE_ARRAYS):
                if j == 1:
                    nuisance.photoz[i, j, k] = 1.0
                # photo-z stretch params
                else:
                    nuisance.photoz[i, j, k] = 0.0

    # IA settings (C lines 222-226).
    # Question (see the page, question 1): 0.01389 differs from the C_1 rho_crit ~ 0.0134 of Fang et al. (2020a).
    nuisance.oneplusz0_ia = 0.0
    nuisance.c1rhocrit_ia = 0.01389
    nuisance.IA = 0
    nuisance.IA_MODEL = 0
    nuisance.IA_code = 0  # 0 = CFASTPT; 1 = PyFASTPT


def reset_like_struct() -> None:
    """Set `like` to "no data vector": zero bins, no probes, like.ell freed, the default Limber and halo-model choices.

    Translates: cosmolike/structs.c#reset_like_struct (3ab49b0)

    No parameters; returns nothing.
    """
    # Bins and ranges; free like.ell (C lines 61-75).
    like.bias = 0
    like.Ncl = 0
    like.Ncos = 0
    like.Ndata = 0
    like.lrange[RANGE_MIN] = 0
    like.lrange[RANGE_MAX] = 0
    if (like.ell is not None) == 1:
        # free(like.ell): nothing in Python
        like.ell = None
    like.cosmax = 0
    like.Rmin_bias = 0
    like.Rmin_shear = 0
    like.lmax_shear = 0

    # Probes off; Limber choices (C lines 77-82).
    like.bias = 0
    for i in range(NPROBES):
        like.probe[i] = 0
    like.adopt_limber[LIMBER_GG] = 0
    like.adopt_limber[LIMBER_GS] = 1

    # halo.c model choices (halo.h macros, all 0): HMF_TINKER_2010, HALO_BIAS_TINKER_2010,
    # CONCENTRATION_BHATTACHARYA_2013, HALO_PROFILE_NFW - set explicitly so the defaults are deliberate (C lines 83-90).
    like.halo_model[0] = 0
    like.halo_model[1] = 0
    like.halo_model[2] = 0
    like.halo_model[3] = 0


def reset_Ntable_struct() -> None:
    """Set every grid size and accuracy setting of `Ntable` to its baseline.

    Translates: cosmolike/structs.c#reset_Ntable_struct (3ab49b0)

    No parameters; returns nothing.
    """
    # Imported here, not at the top: every module imports structs, and halo imports it too.
    from pycosmolike._translated.cosmolike import halo

    # Table sizes; multiples of 8 (cache line; OpenMP Core usually set to 4/8; AVX2) (C lines 254-260).
    Ntable.LMAX = 100000
    Ntable.random = 0  # 0.0 in C, stored as uint64_t
    Ntable.N_a = 256  # N_a
    Ntable.N_k_lin = 512  # N_k_lin
    Ntable.N_k_nlin = 512  # N_k_nlin
    Ntable.N_ell[NODES_DENSE] = 512  # N_ell
    Ntable.N_ell[NODES_COARSE] = 192  # ss/gs table coarse grid; 0 = exact N_ell
    # Not in the C: settings.cosmolike_version "dc1" restores the June 2025 table sizes, 300 scale factors and 350 ell
    # nodes, every ell node exact (core dad0eed, "Squash merge with dev - version 4.0," Aug 25, 2025, made them 225
    # and 300; 279910e, "Cosmo2d 50% faster on 3x2pt," May 9, 2026, 256 and 512; a3d19e2, Sep 28, 2026, added the
    # coarse ss/gs grid).
    from pycosmolike.support import settings
    if settings.is_dc1():
        Ntable.N_a = 300
        Ntable.N_ell[NODES_DENSE] = 350
        Ntable.N_ell[NODES_COARSE] = 0

    # Ntheta and the sigma^2(M) nodes (C lines 261-269).
    # Ntheta: number of real-space angular bins (init_binning_real_space sets it); cosmo2D.c's real-space projections
    # and set_bin_average in basics.c read it, contrary to the trailing note on the next line
    Ntable.Ntheta = 256  # N_theta (not used by cosmo2d)
    Ntable.N_M[NODES_DENSE] = 1024  # N_M, M = mass (Halo Model)
    # N_M[NODES_COARSE]: no table reads this slot (structs.h); the FFTLog variance of cosmo3D.c fills every
    # N_M[NODES_DENSE] node itself, so the trailing note on the next line does not apply
    Ntable.N_M[NODES_COARSE] = 192  # coarse sigma^2(M) nodes (upsampled to N_M)

    # Halo model (C lines 270-286).
    Ntable.halo_uks_n[UKS_N_LNC] = 40  # u_KS coarse ln c nodes (u_KS not compiled)
    Ntable.halo_uks_n[UKS_N_LNZ] = 64  # u_KS coarse ln z nodes (u_KS not compiled)
    Ntable.halo_nfw_n = 131072  # u_nfw_c exact dense ln t nodes (halo.c)
    Ntable.halo_spline_pad = 6  # halo.c coarse spline padding nodes
    Ntable.halo_uks_m[UKS_M_LNC2D] = 12  # u_KS dense refinement: ln c (2D)
    Ntable.halo_uks_m[UKS_M_W] = 32  # u_KS dense refinement: w
    Ntable.halo_uks_m[UKS_M_LNZ] = 16  # u_KS dense refinement: ln z
    Ntable.halo_uks_m[UKS_M_LNY] = 115  # u_KS dense refinement: ln y
    Ntable.halo_uks_m[UKS_M_LNC1D] = 70  # u_KS dense refinement: ln c (1D)
    Ntable.halo_hmf_n[NODES_COARSE, halo.HMF_TINKER_2010] = 128  # tinker_alpha exact aa
    Ntable.halo_hmf_n[NODES_DENSE, halo.HMF_TINKER_2010] = 4096  # tinker_alpha dense aa
    Ntable.halo_nm = 64  # spectra mass nodes at hdi 0: chi2 ladder in the skill file (floor: 64)
    Ntable.halo_nk_step = 4  # p_gm/p_gg coarse ln k step at hdi 0
    Ntable.halo_na_lens = 51  # p_gm/p_gg a nodes per lens bin
    Ntable.halo_ia_lmax = 6  # halo IA multipoles: F21's l <= 6
    Ntable.halo_ia_na = 51  # halo IA a nodes over the source range

    # Non-Limber, integration, FAST-PT, and dC_X/dlnk settings (C lines 287-296).
    Ntable.NL_Nchi = 512  # Cosmo2D - NL = NonLimber (NL_Nchi)
    Ntable.NL_Nchi_boost = 1.0  # init_nonlimber_accuracy_boost
    Ntable.high_def_integration = 0
    Ntable.FPTboost = 0
    Ntable.dCX_dlnk_nlnk[NODES_DENSE] = 256
    Ntable.dCX_dlnk_k[RANGE_MIN] = 1.e-5
    Ntable.dCX_dlnk_k[RANGE_MAX] = 1.e2
    Ntable.dCX_dlnk_nlnk[NODES_COARSE] = 128  # half the dCX grid: measured response error <= what the retired fixed
    # quadrature imposed (max |dRF| 5.9e-3, medians ~1e-6) at 2x the refill; 0 = exact

    # n(z) reconstruction and C-FAST-PT grid (C lines 297-306).
    Ntable.nz_fine_sampling_factor = 5  # nz fine-sampling (to ensure uniform points)
    Ntable.photoz_histogram_akima = 0  # preserve the original reconstruction by default
    # The preparation factor selects a model, independently of accuracy.
    Ntable.photoz_histogram_akima_factor = 3
    Ntable.photoz_interpolation_type = 0  # 0: cspline, 1: linear, 2+: steffen
    Ntable.photoz_zmid_convention = 0  # 0: z column = Z_LOW (left edges); 1: Z_MID (points)
    # C-FAST-PT convolution grid / output grid. 0.5 is converged: an lsst_y1 scan measured delta^T C^-1 delta <= 1e-9
    # vs the single-grid path for values down to 0.27, and 1.0 recovers that path exactly
    Ntable.FPT_internal_accuracy_boost = 0.5


def reset_cmb_struct() -> None:
    """Free the CMB-lensing arrays and zero the beam and band-power settings.

    Translates: cosmolike/structs.c#reset_cmb_struct (3ab49b0)

    No parameters; returns nothing.
    """
    # Beam and HEALPix window (C lines 231-237).
    cmb.random = 0  # 0.0 in C, stored as uint64_t
    cmb.fwhm = 0.0
    cmb.healpixwin_ncls = 0
    if cmb.healpixwin is not None:
        # free(cmb.healpixwin): nothing in Python
        cmb.healpixwin = None

    # Band powers (C lines 238-249).
    cmb.alpha_Hartlap_cov_kkkk = 1.0
    cmb.nbp_kk = 0
    cmb.lbp_kk[RANGE_MIN] = 0
    cmb.lbp_kk[RANGE_MAX] = 0
    if cmb.theory_offset_kk is not None:
        # free(cmb.theory_offset_kk): nothing in Python
        cmb.theory_offset_kk = None
    if cmb.binning_matrix_kk is not None:
        # free(cmb.binning_matrix_kk): nothing in Python
        cmb.binning_matrix_kk = None


# ---------------------------------------------------------------------------
# Class IP (InterfaceProducts) (header lines 142-314)
# ---------------------------------------------------------------------------
# The measurement side of the likelihood: one singleton holding the
# mask, the measured data vector and the covariance, in two parallel
# layouts.
#
#   full layout - length like.Ndata, the layout of the files and of
#                 the theory vector; masked entries are kept as zeros
#                 so probe/bin bookkeeping stays trivial.
#   sqzd layout - "squeezed": only the mask == 1 entries, compacted in
#                 order; length ndata_sqzd_ = number of 1s in the
#                 mask. The layout chi2 and the baryon PCA work in.
#
# Member inventory (filled by set_mask -> set_data -> set_inv_cov,
# in that order):
#   mask_                = 0/1 keep flag per full-layout entry
#   ndata_, ndata_sqzd_  = full and squeezed lengths
#   index_sqzd_          = full index -> sqzd index; -1 when masked
#   data_masked_         = data vector, full length, zeroed off-mask
#   cov_masked_, inv_cov_masked_
#                        = covariance and inverse, full layout, with
#                          masked rows/columns zeroed (the covariance
#                          keeps its diagonal so it stays invertible;
#                          the inverse zeroes the diagonal too)
#   data_masked_sqzd_, cov_masked_sqzd_, inv_cov_masked_sqzd_
#                        = the same content compacted to sqzd layout
#
# Moving between the layouts:
#   full -> sqzd : sqzd_theory_data_vector (drops masked entries)
#   sqzd -> full : expand_theory_data_vector_from_sqzd (zeros them)
#   full entry i sits at sqzd index index_sqzd_(i) when mask_(i) = 1
# ---------------------------------------------------------------------------
_IP_get_instance_instance = None  # static IP instance (header line 187)


class IP:
    """InterfaceProducts: singleton class that holds the mask, the data vector, and the covariance.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP (3ab49b0)

    Members declared here and defined outside the class: set_mask (a template, below, header lines 1677-1780),
    set_data, set_inv_cov, get_chi2, expand_theory_data_vector_from_sqzd, and sqzd_theory_data_vector (in
    generic_interface.cpp, other parts), each attached to the class after its definition. Overloads are numbered in
    the header's order: the indexed getter first (get_mask), the whole-array one second (get_mask_2). The private
    constructor and the deleted copy constructor (header lines 312-313) are not enforced: use get_instance().
    """

    # The private format strings (header lines 182-184).
    errornset = "{}: {} not set (?ill-defined) prior to this function call"
    errornv = "{}: idx i={} not supported (min={},max={})"

    @staticmethod
    def get_instance() -> "IP":
        # The one instance, created on the first call (header lines 186-189).
        global _IP_get_instance_instance
        if _IP_get_instance_instance is None:
            _IP_get_instance_instance = IP()
        return _IP_get_instance_instance

    def is_mask_set(self) -> bool:
        # (header lines 190-192)
        return self.is_mask_set_

    def is_data_set(self) -> bool:
        # (header lines 193-195)
        return self.is_data_set_

    def is_inv_cov_set(self) -> bool:
        # (header lines 196-198)
        return self.is_inv_cov_set_

    # void set_data(std::string datavector_filename); (header line 200): defined in generic_interface.cpp.
    # template <int N, int M> void set_mask(std::string mask_filename, arma::Col<int>::fixed<M> ord); (header lines
    #   202-203): defined below, IP_set_mask.
    # void set_inv_cov(std::string covariance_filename); (header line 205): defined in generic_interface.cpp.

    def get_mask(self, ci: int) -> int:
        """Entry ci of the mask (0 or 1); an index out of range stops the program.

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::get_mask (3ab49b0)
        """
        # The bounds test, then the entry (header lines 207-213).
        # The test is ci > like.Ndata, so ci = like.Ndata passes (`cosmolike/generic_interface.hpp`, IP::get_mask);
        # the read then raises, as Armadillo's checked () does.
        fn = "IP::get_mask"
        if ci > structs.like.Ndata or ci < 0:
            log.spdlog_critical(IP.errornv, fn, ci, 0, structs.like.Ndata); raise SystemExit(1)
        return int(self.mask_[ci])

    def get_dv_masked(self, ci: int) -> float:
        """Entry ci of the masked data vector (full layout); an index out of range stops the program.

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::get_dv_masked (3ab49b0)
        """
        # (header lines 215-221) ci > like.Ndata, not >= (`cosmolike/generic_interface.hpp`, IP::get_mask).
        fn = "IP::get_dv_masked"
        if ci > structs.like.Ndata or ci < 0:
            log.spdlog_critical(IP.errornv, fn, ci, 0, structs.like.Ndata); raise SystemExit(1)
        return float(self.data_masked_[ci])

    def get_inv_cov_masked(self, ci: int, cj: int) -> float:
        """Entry (ci, cj) of the masked inverse covariance (full layout); an index out of range stops the program.

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::get_inv_cov_masked (3ab49b0)
        """
        # (header lines 223-233) ci, cj > like.Ndata, not >= (`cosmolike/generic_interface.hpp`, IP::get_mask).
        fn = "IP::get_inv_cov_masked"
        if ci > structs.like.Ndata or ci < 0:
            log.spdlog_critical(IP.errornv, fn, ci, 0, structs.like.Ndata)
            raise SystemExit(1)
        if cj > structs.like.Ndata or cj < 0:
            log.spdlog_critical(IP.errornv, fn, cj, 0, structs.like.Ndata); raise SystemExit(1)
        return float(self.inv_cov_masked_[ci, cj])

    def get_index_sqzd(self, ci: int) -> int:
        """The squeezed index of full entry ci (-1 when masked); an index out of range stops the program.

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::get_index_sqzd (3ab49b0)
        """
        # (header lines 235-241) ci > like.Ndata, not >= (`cosmolike/generic_interface.hpp`, IP::get_mask).
        fn = "IP::get_index_sqzd"
        if ci > structs.like.Ndata or ci < 0:
            log.spdlog_critical(IP.errornv, fn, ci, 0, structs.like.Ndata); raise SystemExit(1)
        return int(self.index_sqzd_[ci])

    def get_dv_masked_sqzd(self, ci: int) -> float:
        """Entry ci of the squeezed data vector; an index out of range stops the program.

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::get_dv_masked_sqzd (3ab49b0)
        """
        # (header lines 243-249) Suspected bug (see the page): tested against like.Ndata, not ndata_sqzd_, and with
        # > rather than >= (`cosmolike/generic_interface.hpp`, IP::get_mask).
        fn = "IP::get_dv_masked_sqzd"
        if ci > structs.like.Ndata or ci < 0:
            log.spdlog_critical(IP.errornv, fn, ci, 0, structs.like.Ndata); raise SystemExit(1)
        return float(self.data_masked_sqzd_[ci])

    def get_inv_cov_masked_sqzd(self, ci: int, cj: int) -> float:
        """Entry (ci, cj) of the squeezed inverse covariance; an index out of range stops the program (its message
        names IP::get_dv_masked_sqzd, as the C++ does).

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::get_inv_cov_masked_sqzd (3ab49b0)
        """
        # (header lines 251-260) Suspected bug (see the page): tested against like.Ndata, not ndata_sqzd_, and with
        # > rather than >= (`cosmolike/generic_interface.hpp`, IP::get_mask).
        fn = "IP::get_dv_masked_sqzd"
        if ci > structs.like.Ndata or ci < 0:
            log.spdlog_critical(IP.errornv, fn, ci, 0, structs.like.Ndata); raise SystemExit(1)
        if cj > structs.like.Ndata or cj < 0:
            log.spdlog_critical(IP.errornv, fn, cj, 0, structs.like.Ndata); raise SystemExit(1)
        return float(self.inv_cov_masked_sqzd_[ci, cj])

    # arma::Col<double> expand_theory_data_vector_from_sqzd(arma::Col<double>) const; (header line 262),
    # arma::Col<double> sqzd_theory_data_vector(arma::Col<double>) const; (header line 264), and
    # double get_chi2(arma::Col<double> datavector) const; (header line 266): defined in generic_interface.cpp.

    def get_ndata(self) -> int:
        # (header lines 268-270)
        return self.ndata_

    def get_mask_2(self) -> np.ndarray:
        """The whole mask, as a copy (the C++ returns by value).

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::get_mask (2) (3ab49b0)
        """
        # (header lines 271-273)
        return self.mask_.copy()

    def get_dv_masked_2(self) -> np.ndarray:
        # The masked data vector, a copy (header lines 274-276).
        return self.data_masked_.copy()

    def get_cov_masked(self) -> np.ndarray:
        # The masked covariance, a copy (header lines 277-279).
        return self.cov_masked_.copy()

    def get_inv_cov_masked_2(self) -> np.ndarray:
        # The masked inverse covariance, a copy (header lines 280-282).
        return self.inv_cov_masked_.copy()

    def get_ndata_sqzd(self) -> int:
        # (header lines 283-285)
        return self.ndata_sqzd_

    def get_dv_masked_sqzd_2(self) -> np.ndarray:
        # The squeezed data vector, a copy (header lines 286-288).
        return self.data_masked_sqzd_.copy()

    def get_cov_masked_sqzd(self) -> np.ndarray:
        # The squeezed covariance, a copy (header lines 289-291).
        return self.cov_masked_sqzd_.copy()

    def get_inv_cov_masked_sqzd_2(self) -> np.ndarray:
        # The squeezed inverse covariance, a copy (header lines 292-294).
        return self.inv_cov_masked_sqzd_.copy()

    def __init__(self) -> None:
        # The private members, with their in-class initializers; Armadillo's empty objects are empty arrays,
        # std::string "" (header lines 295-312).
        self.is_mask_set_: bool = False
        self.is_data_set_: bool = False
        self.is_inv_cov_set_: bool = False
        self.ndata_: int = 0
        self.ndata_sqzd_: int = 0
        self.mask_filename_: str = ""
        self.cov_filename_: str = ""
        self.data_filename_: str = ""
        self.mask_: np.ndarray = np.zeros(0, dtype=np.int32)
        self.data_masked_: np.ndarray = np.zeros(0)
        self.cov_masked_: np.ndarray = np.zeros((0, 0))
        self.index_sqzd_: np.ndarray = np.zeros(0, dtype=np.int32)
        self.inv_cov_masked_: np.ndarray = np.zeros((0, 0))
        self.data_masked_sqzd_: np.ndarray = np.zeros(0)
        self.cov_masked_sqzd_: np.ndarray = np.zeros((0, 0))
        self.inv_cov_masked_sqzd_: np.ndarray = np.zeros((0, 0))


# ---------------------------------------------------------------------------
# Class PointMass (header lines 468-512)
# ---------------------------------------------------------------------------
# Point-mass marginalization of gamma_t. Mass near the lens that the
# model does not track (one-halo and other small-scale contributions)
# acts on the tangential shear like extra mass enclosed at the lens
# center - a pure 1/theta^2 template per (lens, source) pair:
#
#   gamma_t += 4 pi (G/c^2) B_zl 1e13 g_tomo(a_l, zs)
#              / (theta^2 chi_l a_l^3)
#
# (constants and units in the PointMass::get_pm header,
# generic_interface.cpp). One amplitude B_zl per lens bin, stored via
# set_pm_vector; sampling the B_zl marginalizes the unmodeled enclosed
# mass. add_calib_and_set_mask_X_N<N, M=1, P=1> adds the term to the
# real-space gs block before the shear calibration factor.
# ---------------------------------------------------------------------------
_PointMass_get_instance_instance = None  # static PointMass instance (header line 495)


class PointMass:
    """Singleton class that evaluates the point-mass marginalization: the amplitudes B_i, one per lens bin.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::PointMass (3ab49b0)

    get_pm is defined in generic_interface.cpp (another part), attached to the class after its definition. The
    destructor is the default (header line 498); the private and deleted constructors (header lines 510-511) are not
    enforced: use get_instance().
    """

    @staticmethod
    def get_instance() -> "PointMass":
        # The one instance, created on the first call (header lines 494-497).
        global _PointMass_get_instance_instance
        if _PointMass_get_instance_instance is None:
            _PointMass_get_instance_instance = PointMass()
        return _PointMass_get_instance_instance

    def set_pm_vector(self, pm: np.ndarray) -> None:
        # The amplitudes, copied (the C++ takes the vector by value) (header lines 500-503).
        self.pm_ = np.array(pm, dtype=np.float64)
        return

    def get_pm_vector(self) -> np.ndarray:
        # A copy (header lines 504-506).
        return self.pm_.copy()

    # double get_pm(const int zl, const int zs, const double theta) const; (header line 507): defined in
    # generic_interface.cpp.

    def __init__(self) -> None:
        # The private member, an empty column (header lines 508-510).
        self.pm_: np.ndarray = np.zeros(0)
