"""The cluster sector's global state: the structure of structs_cluster.h, its global instance, and its reset.

Translates cosmolike/structs_cluster.h and cosmolike/structs_cluster.c (cocoa-cosmolike-core 3ab49b0). The global
`cluster` is a module-level instance here, written by the other modules as `structs_cluster.cluster.mor_model`.
"""

import numpy as np

from pycosmolike.legacy.cosmolike import structs

# =====================================================================================================================
# structs_cluster.h: macros (C lines 10-77).
# =====================================================================================================================
#
# Every piece of cluster state lives in the single global `cluster` below, so the core structs (structs.h) carry no
# cluster fields.
#
# Model: DES Y6 methods paper, arXiv 2503.13631 (equation numbers below), with switches that recover the DES Y1
# choices of arXiv 2008.10757.
#
# Units (the library's): comoving distance chi in c/H0, wavenumber k in (c/H0)^-1, halo mass M in Msun/h (M200m),
# number densities in (c/H0)^-3, survey area (survey.area) in deg^2.
#
# Index names used by every cluster function:
#   ni, nj = cluster redshift (z_lambda) bin   (0 .. zdist_nbin - 1)
#   nl     = observed-richness (lambda_obs) bin (0 .. richness_nbin - 1)
#   ns     = source redshift bin, ng = lens (galaxy) redshift bin

# mass-observable relation models (cluster.mor_model)
CLUSTER_MOR_LOGNORMAL = 0   # eqs (18)-(19), Buzzard/Cardinal form

# radial kernel of clusters in the 2pt functions (cluster.kernel_mode)
CLUSTER_KERNEL_VOLUME = 0   # q_i(z) ~ dV/dz <phi_i|z> (Y1 eq 15)
CLUSTER_KERNEL_ABUNDANCE = 1  # q_iA(z) ~ dV/dz <phi_i|z> n_A(z)

# selection-bias models (cluster.selection_model)
CLUSTER_SELECTION_NONE = 0
CLUSTER_SELECTION_Y1 = 1     # b_s0 (M/M_piv)^b_s1 ((1+z)/1.45)^b_s2 inside the bias mass integral (Y1 eq 1)
CLUSTER_SELECTION_Y6 = 2     # b_s1 + b_s2 exp(-theta chi(zbar)/r0) on the data vector (eq 23)

# amplitude alpha of the Tinker et al. 2010 multiplicity f(nu) in the cluster mass function (cluster.hmf_alpha_mode).
# Both modes use the same shape, 1001.3162 Eqs. 8-12 with the Table 4 parameters at Delta = 200 (mean), evolved in z
# and frozen at z = 3 (a floored at 0.25):
#   beta = 0.589 a^-0.2, gamma = 0.864 a^0.01, phi = -0.729 a^0.08, eta = -0.243 a^-0.27
# They differ in alpha only, so n_nl and the counts scale with it while b_nl and P1h_nl (ratios over the mass
# function) do not.
CLUSTER_HMF_ALPHA_FIXED = 0  # alpha = 0.368 at every z, Table 4 at Delta = 200: the convention of the DES cluster
#                              analyses (lighthouse code)
CLUSTER_HMF_ALPHA_NORMALIZED = 1  # alpha(a) from int b(nu) f(nu) dnu = 1 (1001.3162 Eq. 7), halo.c's fnu: 0.3684 at
#                                   z = 0, falling with z; alpha/0.368 = 0.967, 0.951, 0.936, 0.923, 0.909 at
#                                   z = 0.2, 0.3, 0.4, 0.5, 0.6 (counts 3-9% below mode 0)

# meaning of the z column of the selection-kernel table (set_cluster_zdist), the encoding of the galaxy
# photoz_zmid_convention:
CLUSTER_ZDIST_ZLOW = 0       # left cell edges: the value of row i belongs at the cell centre, halfway to row i + 1
#                              (the last cell repeats the previous width); the files of the DES analyses and of
#                              lighthouse
CLUSTER_ZDIST_ZMID = 1       # the z values are the sample points themselves (the des_cluster synthetic tables; the
#                              default)

# Slots of cluster.probe[]: 1 = the probe is part of the data vector
CLUSTER_PROBE_N = 0    # cluster counts
CLUSTER_PROBE_CS = 1   # cluster lensing (gamma_t or Sigma)
CLUSTER_PROBE_CC = 2   # cluster-cluster clustering w_cc
CLUSTER_PROBE_CG = 3   # cluster-galaxy clustering w_cg
NCLUSTER_PROBES = 4


class clusterparams:
    """Every setting, table, and nuisance parameter of the cluster analysis.

    Translates: cosmolike/structs_cluster.h#clusterparams (3ab49b0)
    """

    def __init__(self) -> None:
        # CACHE KEYS (C lines 81-92).
        # uint64 counters drawn from RandomNumber (generic_interface.hpp) by the cluster setters, and only when a
        # value actually changed (fdiff). A table stores the keys it was built with and refills when any differs.
        self.random_model: int = 0  # model choices and richness binning
        self.random_zdist: int = 0  # selection kernels <phi_i|z> and bin edges
        self.random_mor: int = 0  # mass-observable relation parameters
        self.random_selection: int = 0  # selection-bias parameters
        self.random_pairs: int = 0  # cs / cg / cc pair lists
        self.random_area: int = 0  # survey area table area(z)

        # MODEL CHOICES (C lines 94-108).
        self.mor_model: int = 0  # CLUSTER_MOR_*
        self.kernel_mode: int = 0  # CLUSTER_KERNEL_*
        self.selection_model: int = 0  # CLUSTER_SELECTION_*
        self.hmf_alpha_mode: int = 0  # CLUSTER_HMF_ALPHA_*
        self.ytransform: int = 0  # 1: cluster lensing is Sigma = Y gamma_t (eq 15, Park+2021); 0: gamma_t (Y1)
        self.include_ia: int = 0  # 1: intrinsic alignments of the sources in the 2-halo cluster-lensing term
        self.magnification: float = 0.0  # cluster magnification coefficient C_c (eq 28: -2); 0 switches it off
        self.mor_pivot_mass: float = 0.0  # M_piv of eq (19), Msun/h
        self.mor_pivot_1pz: float = 0.0  # (1 + z_piv) of eq (19)

        # PROBES IN THE DATA VECTOR (C lines 110-113).
        self.probe: np.ndarray = np.zeros(NCLUSTER_PROBES, dtype=np.int32)  # 1 = in the data vector; slots
        #                                                                     CLUSTER_PROBE_*

        # OBSERVED-RICHNESS BINS (C lines 115-119).
        self.richness_nbin: int = 0
        # [RANGE_MIN|RANGE_MAX][nl]: the lambda_obs edges of bin nl
        self.richness: np.ndarray = np.zeros((2, structs.MAX_SIZE_ARRAYS))

        # CLUSTER REDSHIFT BINS: SELECTION KERNELS <phi_i|z_true> (C lines 122-144).
        # <phi_i|z> = probability that a cluster at true redshift z has its photometric redshift z_lambda inside bin
        # i (Y1 eq 6). Passed as a table from Python (top-hat, erf of a Gaussian photo-z, or from randoms), laid out
        # like redshift.clustering_zdist_table: rows 0 .. zdist_nbin - 1 hold the bins, row zdist_nbin holds z. The
        # stored z are the points where each value belongs: the input z column itself (CLUSTER_ZDIST_ZMID) or the
        # centres of the cells whose left edges it lists (CLUSTER_ZDIST_ZLOW, half a cell higher). <phi_i|z> is the
        # piecewise-linear interpolant of the stored points. The two readings differ by half a cell: for the Cardinal
        # table (dz = 0.01) about 1-2% of the lowest bin's counts.
        self.zdist_nbin: int = 0
        self.zdist_nz: int = 0  # number of z rows of the input
        self.zdist_table: np.ndarray | None = None  # double**: [zdist_nbin + 1][zdist_nz]
        self.zdist_zall: np.ndarray = np.zeros(2)  # [RANGE_MIN, RANGE_MAX] of the table
        # support of <phi_i|z>: the zero nodes bracketing the nonzero values of each column (zmin > 0), so a top-hat
        # edge is kept exactly
        self.zdist_z: np.ndarray = np.zeros((2, structs.MAX_SIZE_ARRAYS))  # [RANGE_MIN|RANGE_MAX][bin]
        # nominal z_lambda edges of each bin: the selection-bias zbar and the physical scale cuts read these; a kernel
        # table never overwrites them
        self.zbin: np.ndarray = np.zeros((2, structs.MAX_SIZE_ARRAYS))  # [RANGE_MIN|RANGE_MAX][bin]

        # SURVEY AREA AS A FUNCTION OF REDSHIFT (OPTIONAL) (C lines 146-161).
        # A volume-limited cluster sample loses the parts of the footprint that are too shallow to detect clusters at
        # redshift z (the DES redMaPPer zmask), so its effective area falls at high z: in the Cardinal simulation from
        # 4143 deg^2 below z = 0.42 to 69% of that at z = 0.65 and 8% at z = 0.75. With area_nz > 0 the counts (eq 16)
        # integrate area(z) instead of the constant survey.area; area_nz = 0 keeps survey.area at every z (the
        # forecast setting). The table is read by linear interpolation and must cover the integration range of every
        # cluster bin. Only the counts read it: the two-point kernels are volume-weighted (CLUSTER_KERNEL_*), as in
        # the DES analyses.
        self.area_nz: int = 0  # 0: constant survey.area
        self.area_table: np.ndarray | None = None  # double**: [2][area_nz]: row 0 = z (strictly increasing),
        #                                            row 1 = deg^2

        # TOMOGRAPHIC PAIRS (C lines 163-174).
        self.cs_npowerspectra: int = 0  # (cluster bin, source bin) pairs
        self.cg_npowerspectra: int = 0  # (cluster bin, lens bin) pairs
        # lens bin paired with cluster bin ni in w_cg (-1: none)
        self.cg_lens_bin: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.int32)
        self.cc_npowerspectra: int = 0  # cluster bins in w_cc (auto only; each holds R(R+1)/2 richness pairs,
        #                                 R = richness_nbin)
        # the three pair counts above are written by the pair maps of redshift_spline_cluster.c (their single owner)

        # NUISANCE PARAMETERS (C lines 176-189).
        # mass-observable relation (lighthouse order):
        #   mor[0] = ln lambda_0, mor[1] = A_lambda (slope in ln M),
        #   mor[2] = sigma_int,   mor[3] = B_lambda (slope in ln (1+z))
        self.mor: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS)
        # selection bias:
        #   CLUSTER_SELECTION_Y6: [0] = b_s1, [1] = b_s2, [2] = r_0 (comoving Mpc/h), [3] = power of (1+zbar)/1.45
        #                         (0 in the paper; lighthouse s3)
        #   CLUSTER_SELECTION_Y1: [0] = b_s0, [1] = b_s1 (mass slope), [2] = b_s2 (power of (1+z)/1.45; Y1 eq F1)
        self.selection: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS)

        # INTEGRATION LIMITS (C lines 191-195).
        self.m: np.ndarray = np.zeros(2)  # mass range [RANGE_MIN, RANGE_MAX] of the cluster integrals, Msun/h


# =====================================================================================================================
# structs_cluster.c: the global structure, with its static initializer (C lines 4-8; extern in the header, line 198).
# =====================================================================================================================

cluster = clusterparams()
cluster.zdist_table = None
cluster.area_table = None


# =====================================================================================================================
# structs_cluster.c: RESET (C lines 10-81).
# =====================================================================================================================
#
# Defaults are the DES Y6 methods-paper model (arXiv 2503.13631): lognormal MOR with M_piv = 5e14 Msun/h and
# 1 + z_piv = 1.45 (eq 19; M_piv is not printed in the paper, it is the value of the lighthouse code the DES analyses
# ran), volume-only cluster kernel (what DES ran), scale-dependent selection bias, the Tinker 2010 mass function at the
# fixed amplitude alpha = 0.368 (what DES ran), Y transform on, NLA-type IA in the 2-halo lensing term, C_c = -2
# magnification. The mass range [1e12, 1e16] Msun/h brackets every halo that can reach lambda_obs >= 20.

def reset_cluster_struct() -> None:
    """Set every field of `cluster` to the DES Y6 defaults, all probes off, and free its two tables.

    Translates: cosmolike/structs_cluster.c#reset_cluster_struct (3ab49b0)

    No parameters; returns nothing.
    """
    # Cache keys (C lines 24-29).
    cluster.random_model = 0
    cluster.random_zdist = 0
    cluster.random_mor = 0
    cluster.random_selection = 0
    cluster.random_pairs = 0
    cluster.random_area = 0

    # Model choices (C lines 31-39).
    cluster.mor_model = CLUSTER_MOR_LOGNORMAL
    cluster.kernel_mode = CLUSTER_KERNEL_VOLUME
    cluster.selection_model = CLUSTER_SELECTION_Y6
    cluster.hmf_alpha_mode = CLUSTER_HMF_ALPHA_FIXED
    cluster.ytransform = 1
    cluster.include_ia = 1
    cluster.magnification = -2.0
    cluster.mor_pivot_mass = 5.0e14
    cluster.mor_pivot_1pz = 1.45

    # Probes off (C lines 41-44).
    cluster.probe[CLUSTER_PROBE_N] = 0
    cluster.probe[CLUSTER_PROBE_CS] = 0
    cluster.probe[CLUSTER_PROBE_CC] = 0
    cluster.probe[CLUSTER_PROBE_CG] = 0

    # Bins and tables (C lines 46-65).
    cluster.richness_nbin = 0

    cluster.zdist_nbin = 0
    cluster.zdist_nz = 0
    if cluster.zdist_table is not None:
        # free(cluster.zdist_table): nothing in Python
        cluster.zdist_table = None
    cluster.zdist_zall[structs.RANGE_MIN] = 0.0
    cluster.zdist_zall[structs.RANGE_MAX] = 0.0

    cluster.area_nz = 0
    if cluster.area_table is not None:
        # free(cluster.area_table): nothing in Python
        cluster.area_table = None

    cluster.cs_npowerspectra = 0
    cluster.cg_npowerspectra = 0
    cluster.cc_npowerspectra = 0

    # Per-bin arrays (C lines 67-77).
    for i in range(structs.MAX_SIZE_ARRAYS):
        cluster.richness[structs.RANGE_MIN, i] = 0.0
        cluster.richness[structs.RANGE_MAX, i] = 0.0
        cluster.zdist_z[structs.RANGE_MIN, i] = 0.0
        cluster.zdist_z[structs.RANGE_MAX, i] = 0.0
        cluster.zbin[structs.RANGE_MIN, i] = 0.0
        cluster.zbin[structs.RANGE_MAX, i] = 0.0
        cluster.cg_lens_bin[i] = -1
        cluster.mor[i] = 0.0
        cluster.selection[i] = 0.0

    # Mass range (C lines 79-80).
    cluster.m[structs.RANGE_MIN] = 1.0e12
    cluster.m[structs.RANGE_MAX] = 1.0e16
