"""The batch evaluators behind the cluster notebook bindings: the cluster two-point functions and counts of
cosmo2D_cluster.c for every bin at once, as arrays (angle or multipole, bin, bin, bin); the cluster counterpart
of cosmo2D_wrapper.py.

Translates cosmolike/cosmo2D_wrapper_cluster.hpp and cosmolike/cosmo2D_wrapper_cluster.cpp (cocoa-cosmolike-core,
3ab49b0), namespace cosmolike_interface. The header only declares this file's functions (no inline content); its
comment is kept below. Armadillo's matrices and cubes are NumPy arrays of the same shape and indices
(`result(i)(nl, ni, ns)` is `result[i][nl, ni, ns]`; Armadillo's size constructors zero-fill, as `np.zeros`); an
`arma::field` of cubes is a list of arrays; `to_np4d` is cosmo2D_wrapper's. Overloads are numbered in the order of
the .cpp, as the site numbers them: the array overload first, the scalar overload `_2`, for C_cs, C_cc, and C_cg.
"""
import numpy as np

from pycosmolike.legacy import log
from pycosmolike.legacy.cosmolike import (basics, cosmo2D_cluster, cosmo2D_wrapper, generic_interface_cluster,
                                          halo_cluster, redshift_spline_cluster, structs, structs_cluster)


# ---------------------------------------------------------------------------
# The header's comment (header lines 19-48)
# ---------------------------------------------------------------------------
# Notebook bindings of the cluster 2D statistics (cosmo2D_cluster.c),
# implemented in cosmo2D_wrapper_cluster.cpp: the cluster analog of
# cosmo2D_wrapper.hpp.
#
# One Python call travels
#
#   ci.w_gammat_cluster_tomo()                 (Python)
#     -> m.def("w_gammat_cluster_tomo")        (project interface.cpp)
#     -> w_gammat_cluster_tomo_cpp()           (this layer: checks the
#                                               state, warms the tables
#                                               on one thread, loops)
#     -> w_gammat_cluster_tomo(nt, nl, ni, ns) (cosmo2D_cluster.c: reads
#                                               a cached block)
#
# Names, as in cosmo2D_wrapper.hpp: each function is the name of its C
# engine plus _cpp, and its Python name is the C name itself
# (cosmo2D_cluster.c w_cc_tomo -> w_cc_tomo_cpp -> ci.w_cc_tomo).
# w_sigma_cluster_tomo_cpp has no single engine: it is named after the
# Sigma of the data vector it returns. The arrays are indexed by the
# bins themselves, in the argument order of the C functions:
#
#   cs, cg  (theta or ell, richness bin, cluster z bin, source or lens bin)
#   cc      (theta or ell, richness bin, richness bin, cluster z bin)
#   N       (richness bin, cluster z bin)
#
# Index names (cosmo2D_cluster.h): nt = theta bin, nl = richness bin,
# ni = cluster redshift bin, ns = source bin, ng = lens bin.
#
# Return type: the 4d arrays are Fortran-ordered numpy arrays built by
# to_np4d (cosmo2D_wrapper.hpp).

# ---------------------------------------------------------------------------
# The .cpp's preamble (C lines 45-84)
# ---------------------------------------------------------------------------
# Pybind-facing batch evaluators of the cluster 2D statistics: the
# Python side asks for whole data products, not per-point C calls.
#
#   Python -> *_cpp overload (scalar diagnostic or array batch)
#     -> *_nointerp_ells / w_*_tomo / N_cluster_tomo engines
#        (cosmo2D_cluster.c)
#     -> numpy arrays (ell-or-theta, bin, bin, bin), stacked by to_np4d
#
# Layout conventions: rows = angular bin or multipole; the trailing
# axes are the bins in the argument order of the C engines,
#
#   cs (cluster lensing)    (nt or l, nl, ni, ns)
#   cc (cluster clustering) (nt or l, nl1, nl2, ni)
#   cg (cluster x galaxy)   (nt or l, nl, ni, ng)
#   N  (counts)             (nl, ni)
#
# with nl = richness bin, ni = cluster redshift bin, ns = source bin,
# ng = lens bin. Only the enumerated pairs are filled: every
# (ZC_cs(n), ZS_cs(n)) for cs, the (ZC_cg(n), ZG_cg(n)) set by
# init_cluster_pairs for cg, and both orderings of every richness pair
# for cc (the statistic is symmetric in nl1 <-> nl2) - all other
# entries stay zero. The scalar overloads are point diagnostics and
# pay the full batch cost per call (see each header).
#
# Cluster lensing comes in two forms. w_gammat_cluster_tomo_cpp is
# the tangential shear gamma_t of the C engine: before the Y transform
# (eq 15 of arXiv 2503.13631), the selection bias (eq 23) and the
# shear calibration (1 + m), which generic_interface_cluster.cpp
# applies on the data vector. w_sigma_cluster_tomo_cpp applies
# those three steps with the interface's own matrices, so it is what
# the cs block of the data vector holds (without the mask). w_cc and
# w_cg are returned before the selection bias too
# (compute_cluster_selection_factor gives the factor).
#
# Thread safety: the cluster tables are filled lazily and a refill is
# not thread-safe (halo_cluster.h, redshift_spline_cluster.h). Every
# evaluator below first warms the pair maps and calls cluster_warmup()
# on the calling thread, then loops serially over the engine, whose
# first call computes and caches the whole block (its OpenMP loops only
# read the warmed tables).


# ---------------------------------------------------------------------------
# STATE CHECKS AND WARM-UP (PRIVATE)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# The wrappers size their arrays with cluster.zdist_nbin and
# cluster.richness_nbin before any engine (and its own checks) runs.
# ---------------------------------------------------------------------------
def check_cluster_bins(fname: str) -> None:
    """Abort unless the cluster redshift bins and the richness bins are set.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::check_cluster_bins (3ab49b0)

    Parameters:
        fname: name of the calling wrapper, for the message.
    Returns: nothing; missing bins abort (spdlog::critical + exit).
    """
    # The cluster selection kernels (C lines 111-115).
    if not (structs_cluster.cluster.zdist_nbin > 0) or None is structs_cluster.cluster.zdist_table:
        log.spdlog_critical("{}: cluster selection kernels not set (call "
                            "set_cluster_zdist first)", fname)
        raise SystemExit(1)

    # The richness bins (C lines 116-120).
    if not (structs_cluster.cluster.richness_nbin > 0):
        log.spdlog_critical("{}: richness bins not set (call "
                            "init_cluster_richness_bins first)", fname)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Build the pair maps of redshift_spline_cluster.c on the calling
# thread (private copy of warmup_cluster_pair_maps of
# generic_interface_cluster.cpp, which is static there).
#
# Any lookup function of the maps (N_cs, N_cc_richness, ZC_cg, ...)
# runs the builder, which rebuilds on a new cluster.random_pairs or bin
# count and writes cluster.cs/cg/cc_npowerspectra; every reader of those
# counts calls this first. The calls respect each lookup function's
# range checks.
# ---------------------------------------------------------------------------
def warmup_pair_maps() -> None:
    """Build the pair maps of redshift_spline_cluster.c on the calling thread.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::warmup_pair_maps (3ab49b0)

    Parameters: none (reads the bin counts of cluster and redshift).
    Returns: nothing; the pair maps and the pair counts are up to date.
    """
    # Each lookup run for its builder, its value discarded ((void) in C) (C lines 145-153).
    if structs_cluster.cluster.zdist_nbin > 0 and structs.redshift.shear_nbin > 0:
        redshift_spline_cluster.N_cs(0, 0)
    if structs_cluster.cluster.richness_nbin > 0:
        redshift_spline_cluster.N_cc_richness(0, 0)
    if structs_cluster.cluster.cg_npowerspectra > 0:  # count written by the builder above
        redshift_spline_cluster.ZC_cg(0)


# ---------------------------------------------------------------------------
# Everything an evaluator needs before its first engine call: the bin
# checks, the pair maps, and the lazily filled cluster tables
# (cluster_warmup: the n_nl and b_nl tables, the selection kernel, the
# cluster n(z) and its lensing efficiency, and the P1h table when
# cluster.probe[CLUSTER_PROBE_CS] = 1), all on the calling thread.
# Otherwise the C_cs engine builds the P1h table itself, serially,
# before its threaded loops. The cosmology and the cluster nuisance
# parameters must be set.
# ---------------------------------------------------------------------------
def warmup_cluster_state(fname: str) -> None:
    """The bin checks, the pair maps, and the lazily filled cluster tables, all on the calling thread.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::warmup_cluster_state (3ab49b0)

    Parameters:
        fname: name of the calling wrapper, for the message.
    Returns: nothing; an unset cluster sample aborts (spdlog::critical + exit).
    """
    # The checks, the maps, the tables (C lines 177-179).
    check_cluster_bins(fname)
    warmup_pair_maps()
    halo_cluster.cluster_warmup()


def check_binning_real_space(fname: str) -> None:
    """Abort unless the angular binning is set.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::check_binning_real_space (3ab49b0)

    Parameters:
        fname: name of the calling wrapper, for the message.
    Returns: nothing; Ntable.Ntheta = 0 aborts (spdlog::critical + exit).
    """
    # The angular bins (C lines 196-200).
    if not (structs.Ntable.Ntheta > 0):
        log.spdlog_critical("{}: angular binning not set (call init_binning "
                            "first)", fname)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# The flag is an argument because the interface's cc / cg Limber
# switches (init_cluster_adopt_limber) are private to
# generic_interface_cluster.cpp. It is passed through to the engine:
# limber = 0 aborts there until the non-Limber w_cc / w_cg exist.
# Question (see the page, question 1): the engines do implement the
# non-Limber path (cosmo2D_cluster.c, w_cc_tomo, w_cg_tomo); the comment
# is out of date.
# ---------------------------------------------------------------------------
def check_limber_flag(fname: str, limber: int) -> None:
    """Abort unless limber is 0 or 1.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::check_limber_flag (3ab49b0)

    Parameters:
        fname: name of the calling wrapper, for the message.
        limber: 1 = Limber, 0 = non-Limber.
    Returns: nothing; any other value aborts (spdlog::critical + exit).
    """
    # Only 0 or 1 (C lines 223-226).
    if not (0 == limber or 1 == limber):
        log.spdlog_critical("{}: limber = {} not supported (0 or 1)", fname, limber)
        raise SystemExit(1)


def check_multipoles(fname: str, l: np.ndarray) -> None:
    """Abort unless the multipole array is non-empty.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::check_multipoles (3ab49b0)

    Parameters:
        fname: name of the calling wrapper, for the message.
        l: multipole values.
    Returns: nothing; an empty array aborts (spdlog::critical + exit).
    """
    # A non-empty array (C lines 244-247).
    if not (l.size > 0):
        log.spdlog_critical("{}: l array size = {}", fname, l.size)
        raise SystemExit(1)


def zero_cubes(nrows: int, n1: int, n2: int, n3: int) -> list:
    """One zero cube per row (angular bin or multipole): the work layout that to_np4d stacks into a
    (nrows, n1, n2, n3) array.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::zero_cubes (3ab49b0)

    Parameters:
        nrows: number of angular bins or multipoles.
        n1, n2, n3: the three bin counts of the trailing axes.
    Returns: a list of nrows arrays of shape (n1, n2, n3), all zeros.
    """
    # A field of nrows cubes, each zero-filled (C lines 271-275).
    result = [None] * nrows
    for i in range(nrows):
        result[i] = np.zeros((n1, n2, n3))
    return result


# ---------------------------------------------------------------------------
# TOMOGRAPHIC PAIR LISTS
# ---------------------------------------------------------------------------

def cs_bins() -> np.ndarray:
    """The (cluster, source) bin indices of every cluster-lensing pair, stored as doubles (the cluster analog of
    gs_bins).

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::cs_bins (3ab49b0)

    Parameters: none (reads cluster.cs_npowerspectra and the ZC_cs/ZS_cs maps).
    Returns: an array (cs_npowerspectra, 2) with row n = (ZC_cs(n), ZS_cs(n)).
    """
    # The checks and the maps (C lines 298-299).
    check_cluster_bins("cs_bins")
    warmup_pair_maps()

    # One row per pair (C lines 300-305).
    result = np.zeros((structs_cluster.cluster.cs_npowerspectra, 2))
    for n in range(structs_cluster.cluster.cs_npowerspectra):
        result[n, 0] = redshift_spline_cluster.ZC_cs(n)
        result[n, 1] = redshift_spline_cluster.ZS_cs(n)
    return result


def cg_bins() -> np.ndarray:
    """The (cluster, lens) bin indices of every cluster x galaxy pair, stored as doubles: cluster bin ni with the
    lens bin cluster.cg_lens_bin[ni] set by init_cluster_pairs.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::cg_bins (3ab49b0)

    Parameters: none (reads cluster.cg_npowerspectra and the ZC_cg/ZG_cg maps).
    Returns: an array (cg_npowerspectra, 2) with row n = (ZC_cg(n), ZG_cg(n)).
    """
    # The checks and the maps (C lines 324-325).
    check_cluster_bins("cg_bins")
    warmup_pair_maps()

    # One row per pair (C lines 326-331).
    result = np.zeros((structs_cluster.cluster.cg_npowerspectra, 2))
    for n in range(structs_cluster.cluster.cg_npowerspectra):
        result[n, 0] = redshift_spline_cluster.ZC_cg(n)
        result[n, 1] = redshift_spline_cluster.ZG_cg(n)
    return result


def cc_richness_bins() -> np.ndarray:
    """The richness bins of every richness pair nl1 <= nl2 of the w_cc block of one cluster redshift bin, stored
    as doubles.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::cc_richness_bins (3ab49b0)

    Parameters: none (reads cluster.richness_nbin and the NL1_cc/NL2_cc maps).
    Returns: an array (R(R+1)/2, 2), R = richness_nbin, with row n = (NL1_cc(n), NL2_cc(n)).
    """
    # The checks and the maps (C lines 350-351).
    check_cluster_bins("cc_richness_bins")
    warmup_pair_maps()

    # One row per richness pair (C lines 352-358).
    npairs = structs_cluster.cluster.richness_nbin*(structs_cluster.cluster.richness_nbin + 1)//2
    result = np.zeros((npairs, 2))
    for n in range(npairs):
        result[n, 0] = redshift_spline_cluster.NL1_cc(n)
        result[n, 1] = redshift_spline_cluster.NL2_cc(n)
    return result


# ---------------------------------------------------------------------------
# REAL-SPACE STATISTICS AND NUMBER COUNTS
# ---------------------------------------------------------------------------

def w_gammat_cluster_tomo_cpp() -> np.ndarray:
    """Cluster tangential shear gamma_t at every angular bin, richness bin and (cluster, source) pair.

    This is gamma_t before the Y transform (eq 15 of arXiv 2503.13631), the selection bias (eq 23) and the shear
    calibration (1 + m): the interface applies the three on the data vector (w_sigma_cluster_tomo_cpp returns that
    form). Engine: w_gammat_cluster_tomo(nt, nl, ni, ns) (full-sky, bin-averaged spin-2 Legendre sum of the Limber
    C_cs; Limber is the only option). Serial loop: the first engine call computes and caches the whole
    (pair, richness, theta) block.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::w_gammat_cluster_tomo_cpp (3ab49b0)

    Parameters: none (reads Ntable.Ntheta, cluster.richness_nbin, cluster.zdist_nbin, redshift.shear_nbin,
        cluster.cs_npowerspectra).
    Returns: an array (Ntheta, richness_nbin, zdist_nbin, shear_nbin): rows = angular bin, entry
    (i, nl, ZC_cs(n), ZS_cs(n)) for every cs pair n (every (cluster, source) pair is enumerated).
    """
    # The checks and the warm-up (C lines 394-395).
    check_binning_real_space("w_gammat_cluster_tomo_cpp")
    warmup_cluster_state("w_gammat_cluster_tomo_cpp")

    # The zero cubes (C lines 397-402).
    ntheta = structs.Ntable.Ntheta
    nrichness = structs_cluster.cluster.richness_nbin
    result = zero_cubes(ntheta,
                        nrichness,
                        structs_cluster.cluster.zdist_nbin,
                        structs.redshift.shear_nbin)

    # Every cs pair, richness bin, and angle (C lines 403-412).
    for n in range(structs_cluster.cluster.cs_npowerspectra):
        ni = redshift_spline_cluster.ZC_cs(n)
        ns = redshift_spline_cluster.ZS_cs(n)
        for nl in range(nrichness):
            for i in range(ntheta):
                result[i][nl, ni, ns] = cosmo2D_cluster.w_gammat_cluster_tomo(i, nl, ni, ns)
    return cosmo2D_wrapper.to_np4d(result)


# ---------------------------------------------------------------------------
# The steps of compute_cs_block_masked (generic_interface_cluster.cpp),
# row by row (one row = one (pair, richness bin)), with the interface's
# own matrices (the Y transform is not re-implemented here):
#
#   gamma_t(theta_k)                          w_gammat_cluster_tomo
#     -> Sigma_i = sum_k T_ik gamma_t(theta_k)   when cluster.ytransform = 1
#        (T = compute_cluster_ytransform_matrix, eq 15 of arXiv
#        2503.13631); Sigma = gamma_t otherwise (the Y1 choice)
#     -> times B(ni, theta_i)                  compute_cluster_selection_factor
#        (eq 23; ones unless CLUSTER_SELECTION_Y6)
#     -> times (1 + m_ns)                      nuisance.shear_calibration_m
#
# The last row of T is zero, so with the Y transform the last angular
# bin is identically zero (the interface always masks it). The matrix
# needs at least five angular bins (compute_cluster_ytransform_matrix
# aborts below that).
# ---------------------------------------------------------------------------
def w_sigma_cluster_tomo_cpp() -> np.ndarray:
    """Cluster lensing as the cs block of the joint data vector holds it, at every angular bin, richness bin and
    (cluster, source) pair, without the mask.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::w_sigma_cluster_tomo_cpp (3ab49b0)

    Parameters: none (reads the state of w_gammat_cluster_tomo_cpp, cluster.ytransform, the selection-bias and
        shear-calibration parameters).
    Returns: an array (Ntheta, richness_nbin, zdist_nbin, shear_nbin): rows = angular bin, entry
    (i, nl, ZC_cs(n), ZS_cs(n)) for every cs pair n.
    """
    # The checks and the warm-up (C lines 451-452).
    check_binning_real_space("w_sigma_cluster_tomo_cpp")
    warmup_cluster_state("w_sigma_cluster_tomo_cpp")

    # The sizes and the switch (C lines 454-456).
    ntheta = structs.Ntable.Ntheta
    nrichness = structs_cluster.cluster.richness_nbin
    ytransform = (1 == structs_cluster.cluster.ytransform)

    # The interface's matrices: the selection factor, and T only with the Y transform (an empty matrix
    # otherwise) (C lines 458-462).
    selection = generic_interface_cluster.compute_cluster_selection_factor()
    T = np.zeros((0, 0))
    if ytransform:
        T = generic_interface_cluster.compute_cluster_ytransform_matrix()

    # The zero cubes and the two work columns (C lines 464-469).
    result = zero_cubes(ntheta,
                        nrichness,
                        structs_cluster.cluster.zdist_nbin,
                        structs.redshift.shear_nbin)
    gammat = np.zeros(ntheta)
    sigma = np.zeros(ntheta)

    # Each cs pair and richness bin: gamma_t, the Y transform, the selection bias and (1 + m)
    # (C lines 471-491).
    for n in range(structs_cluster.cluster.cs_npowerspectra):
        ni = redshift_spline_cluster.ZC_cs(n)
        ns = redshift_spline_cluster.ZS_cs(n)
        shear_calib = 1.0 + structs.nuisance.shear_calibration_m[ns]
        for nl in range(nrichness):
            for i in range(ntheta):
                gammat[i] = cosmo2D_cluster.w_gammat_cluster_tomo(i, nl, ni, ns)
            # same expressions as compute_cs_block_masked, so unmasked entries
            # of the data vector are reproduced bit by bit
            if ytransform:
                sigma = T @ gammat
            else:
                sigma = gammat.copy()  # Armadillo's assignment copies
            for i in range(ntheta):
                result[i][nl, ni, ns] = selection[ni, i]*sigma[i]*shear_calib
    return cosmo2D_wrapper.to_np4d(result)


# ---------------------------------------------------------------------------
# Question (see the page, question 1): the C's comment says limber = 0
# aborts in the engine; the engine implements it.
# ---------------------------------------------------------------------------
def w_cc_tomo_cpp(limber: int) -> np.ndarray:
    """Cluster-cluster angular correlation w_cc at every angular bin, richness pair and cluster redshift bin
    (auto z bin), before the selection bias (the data vector multiplies by B(theta)^2, eq 23).

    Engine: w_cc_tomo(nt, nl1, nl2, ni, limber) (full-sky, bin-averaged spin-0 Legendre sum of C_cc). Serial loop
    over the richness pairs (NL1_cc(n), NL2_cc(n)) with nl1 <= nl2; both orderings are filled (w_cc is symmetric
    in nl1 <-> nl2).

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::w_cc_tomo_cpp (3ab49b0)

    Parameters:
        limber: 1 = Limber at every multipole; 0 = non-Limber, which the engine does not implement yet (it
            aborts); any other value aborts here (spdlog::critical + exit).
    Returns: an array (Ntheta, richness_nbin, richness_nbin, zdist_nbin): rows = angular bin, entries
    (i, nl1, nl2, ni) and (i, nl2, nl1, ni).
    """
    # The checks and the warm-up (C lines 521-523).
    check_limber_flag("w_cc_tomo_cpp", limber)
    check_binning_real_space("w_cc_tomo_cpp")
    warmup_cluster_state("w_cc_tomo_cpp")

    # The sizes and the zero cubes (C lines 525-531).
    ntheta = structs.Ntable.Ntheta
    nrichness = structs_cluster.cluster.richness_nbin
    npairs = nrichness*(nrichness + 1)//2
    result = zero_cubes(ntheta,
                        nrichness,
                        nrichness,
                        structs_cluster.cluster.zdist_nbin)

    # Every cluster bin, richness pair, and angle, both orderings (C lines 532-542).
    for ni in range(structs_cluster.cluster.cc_npowerspectra):
        for n in range(npairs):
            nl1 = redshift_spline_cluster.NL1_cc(n)
            nl2 = redshift_spline_cluster.NL2_cc(n)
            for i in range(ntheta):
                result[i][nl1, nl2, ni] = cosmo2D_cluster.w_cc_tomo(i, nl1, nl2, ni, limber)
                result[i][nl2, nl1, ni] = result[i][nl1, nl2, ni]
    return cosmo2D_wrapper.to_np4d(result)


def w_cg_tomo_cpp(limber: int) -> np.ndarray:
    """Cluster x galaxy angular correlation w_cg at every angular bin, richness bin and (cluster, lens) pair,
    before the selection bias (the data vector multiplies by B(theta), eq 23).

    Engine: w_cg_tomo(nt, nl, ni, ng, limber) (full-sky, bin-averaged spin-0 Legendre sum of C_cg). Serial loop
    over the pairs (ZC_cg(n), ZG_cg(n)): cluster bin ni with the lens bin cluster.cg_lens_bin[ni] of
    init_cluster_pairs. Question (see the page, question 1): the engine does implement limber = 0.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::w_cg_tomo_cpp (3ab49b0)

    Parameters:
        limber: 1 = Limber at every multipole; 0 = non-Limber, which the engine does not implement yet (it
            aborts); any other value aborts here (spdlog::critical + exit).
    Returns: an array (Ntheta, richness_nbin, zdist_nbin, clustering_nbin): rows = angular bin, entry
    (i, nl, ZC_cg(n), ZG_cg(n)) filled for the enumerated cg pairs only, everything else stays zero.
    """
    # The checks and the warm-up (C lines 572-574).
    check_limber_flag("w_cg_tomo_cpp", limber)
    check_binning_real_space("w_cg_tomo_cpp")
    warmup_cluster_state("w_cg_tomo_cpp")

    # The sizes and the zero cubes (C lines 576-581).
    ntheta = structs.Ntable.Ntheta
    nrichness = structs_cluster.cluster.richness_nbin
    result = zero_cubes(ntheta,
                        nrichness,
                        structs_cluster.cluster.zdist_nbin,
                        structs.redshift.clustering_nbin)

    # Every cg pair, richness bin, and angle (C lines 582-591).
    for n in range(structs_cluster.cluster.cg_npowerspectra):
        ni = redshift_spline_cluster.ZC_cg(n)
        ng = redshift_spline_cluster.ZG_cg(n)
        for nl in range(nrichness):
            for i in range(ntheta):
                result[i][nl, ni, ng] = cosmo2D_cluster.w_cg_tomo(i, nl, ni, ng, limber)
    return cosmo2D_wrapper.to_np4d(result)


def N_cluster_tomo_cpp() -> np.ndarray:
    """Expected number of clusters in every richness bin and cluster redshift bin (eq 16 of arXiv 2503.13631):
    no selection bias and no calibration, the N block of the data vector as it is.

    Engine: N_cluster_tomo(nl, ni), a cached table of every (ni, nl) (survey.area in deg^2 must be set:
    init_survey_parameters). Serial loop: the first engine call fills the table.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::N_cluster_tomo_cpp (3ab49b0)

    Parameters: none (reads cluster.richness_nbin, cluster.zdist_nbin, survey.area).
    Returns: an array (richness_nbin, zdist_nbin): rows = richness bin, columns = cluster redshift bin (the
    argument order of the engine; the data vector stores the transpose, [cluster z bin][richness]).
    """
    # The warm-up (C line 616).
    warmup_cluster_state("N_cluster_tomo_cpp")

    # Every cluster bin and richness bin (C lines 618-626).
    result = np.zeros((structs_cluster.cluster.richness_nbin,
                       structs_cluster.cluster.zdist_nbin))
    for ni in range(structs_cluster.cluster.zdist_nbin):
        for nl in range(structs_cluster.cluster.richness_nbin):
            result[nl, ni] = cosmo2D_cluster.N_cluster_tomo(nl, ni)
    return result


# ---------------------------------------------------------------------------
# FOURIER SPACE: CLUSTER LENSING
# ---------------------------------------------------------------------------

def C_cs_tomo_limber_cubes(fname: str, l: np.ndarray) -> list:
    """Shared batch engine of the two C_cs_tomo_limber_cpp overloads: a single C_cs_tomo_limber_nointerp_ells call
    fills every cs pair and richness bin at every multipole (out[n][nl][i], pair n = (ZC_cs(n), ZS_cs(n))), and
    the values are scattered into one (nl, ni, ns) cube per multipole.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::C_cs_tomo_limber_cubes (3ab49b0)

    Parameters:
        fname: name of the calling wrapper, for the messages.
        l: multipole values (need not be integers).
    Returns: a list of nell cubes (richness_nbin, zdist_nbin, shear_nbin); all zeros when no cs pair exists (no
    source bins).
    """
    # The warm-up (C line 657).
    warmup_cluster_state(fname)

    # The sizes and the zero cubes; nothing more without a pair (C lines 659-668).
    nell = int(l.size)
    npairs = structs_cluster.cluster.cs_npowerspectra
    nrichness = structs_cluster.cluster.richness_nbin
    result = zero_cubes(nell,
                        nrichness,
                        structs_cluster.cluster.zdist_nbin,
                        structs.redshift.shear_nbin)
    if 0 == npairs:
        return result

    # One batched engine call, scattered into the cubes (C lines 669-679).
    tmp = basics.malloc3d(npairs, nrichness, nell)
    cosmo2D_cluster.C_cs_tomo_limber_nointerp_ells(l, nell, tmp)
    for n in range(npairs):
        ni = redshift_spline_cluster.ZC_cs(n)
        ns = redshift_spline_cluster.ZS_cs(n)
        for nl in range(nrichness):
            for i in range(nell):
                result[i][nl, ni, ns] = tmp[n][nl][i]
    # free(tmp): nothing in Python (C line 680)
    tmp = None
    return result


def C_cs_tomo_limber_cpp(l: np.ndarray) -> np.ndarray:
    """Cluster-lensing Limber C_l at many multipoles (the array overload), filled by C_cs_tomo_limber_cubes (one
    batched C_cs_tomo_limber_nointerp_ells call: the exact Limber quadrature at each multipole, no table
    interpolation). The spectrum of the gamma_t above: no selection bias and no shear calibration.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::C_cs_tomo_limber_cpp (3ab49b0)

    Parameters:
        l: multipole values (need not be integers); an empty array aborts (spdlog::critical + exit).
    Returns: an array (nell, richness_nbin, zdist_nbin, shear_nbin): rows = multipole, entry
    (i, nl, ZC_cs(n), ZS_cs(n)) for every cs pair n.
    """
    # The check, then the batch stacked (C lines 706-707).
    check_multipoles("C_cs_tomo_limber_cpp", l)
    return cosmo2D_wrapper.to_np4d(C_cs_tomo_limber_cubes("C_cs_tomo_limber_cpp", l))


# ---------------------------------------------------------------------------
# Point diagnostic: runs the full batch of C_cs_tomo_limber_cubes at a
# single multipole and reads one entry, so it pays the whole-tomography
# batch cost per call. Loops over (l, nl, ni, ns) should call the array
# overload once and index the returned array instead.
# ---------------------------------------------------------------------------
def C_cs_tomo_limber_cpp_2(l: float, nl: int, ni: int, ns: int) -> float:
    """Cluster-lensing Limber C_l at one multipole for richness bin nl, cluster bin ni and source bin ns (the
    scalar overload).

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::C_cs_tomo_limber_cpp (2) (3ab49b0)

    Parameters:
        l: multipole.
        nl: richness bin; outside [0, richness_nbin) aborts (spdlog::critical + exit).
        ni: cluster redshift bin; outside [0, zdist_nbin) aborts.
        ns: source redshift bin; outside [0, shear_nbin) aborts.
    Returns: C_l^cs of the (nl, ni, ns) entry.
    """
    # The bins in range (C lines 739-745).
    if (nl < 0 or nl > structs_cluster.cluster.richness_nbin - 1 or
            ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1 or
            ns < 0 or ns > structs.redshift.shear_nbin - 1):
        log.spdlog_critical("{}: invalid bin input (nl, ni, ns) = ({}, {}, {})",
                            "C_cs_tomo_limber_cpp", nl, ni, ns)
        raise SystemExit(1)

    # The batch at one multipole, one entry read (C lines 746-750).
    ell = np.zeros(1)
    ell[0] = l
    res = C_cs_tomo_limber_cubes("C_cs_tomo_limber_cpp", ell)
    return res[0][nl, ni, ns]


# ---------------------------------------------------------------------------
# FOURIER SPACE: CLUSTER CLUSTERING
# ---------------------------------------------------------------------------

def C_cc_tomo_limber_cubes(fname: str, l: np.ndarray) -> list:
    """Shared batch engine of the two C_cc_tomo_limber_cpp overloads: a single C_cc_tomo_limber_nointerp_ells call
    fills every cluster bin and richness pair at every multipole (out[ni][n][i], richness pair
    n = (NL1_cc(n), NL2_cc(n)) with nl1 <= nl2), and the values are scattered into one (nl1, nl2, ni) cube per
    multipole, both orderings of the richness pair filled.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::C_cc_tomo_limber_cubes (3ab49b0)

    Parameters:
        fname: name of the calling wrapper, for the messages.
        l: multipole values (need not be integers).
    Returns: a list of nell cubes (richness_nbin, richness_nbin, zdist_nbin).
    """
    # The warm-up (C line 781).
    warmup_cluster_state(fname)

    # The sizes and the zero cubes; nothing more without a cluster bin (C lines 783-793).
    nell = int(l.size)
    nbins = structs_cluster.cluster.cc_npowerspectra
    nrichness = structs_cluster.cluster.richness_nbin
    npairs = nrichness*(nrichness + 1)//2
    result = zero_cubes(nell,
                        nrichness,
                        nrichness,
                        structs_cluster.cluster.zdist_nbin)
    if 0 == nbins:
        return result

    # One batched engine call, scattered into both orderings (C lines 794-805).
    tmp = basics.malloc3d(nbins, npairs, nell)
    cosmo2D_cluster.C_cc_tomo_limber_nointerp_ells(l, nell, tmp)
    for ni in range(nbins):
        for n in range(npairs):
            nl1 = redshift_spline_cluster.NL1_cc(n)
            nl2 = redshift_spline_cluster.NL2_cc(n)
            for i in range(nell):
                result[i][nl1, nl2, ni] = tmp[ni][n][i]
                result[i][nl2, nl1, ni] = tmp[ni][n][i]
    # free(tmp): nothing in Python (C line 806)
    tmp = None
    return result


def C_cc_tomo_limber_cpp(l: np.ndarray) -> np.ndarray:
    """Cluster-clustering Limber C_l at many multipoles (auto z bin, every richness pair; the array overload),
    filled by C_cc_tomo_limber_cubes (one batched C_cc_tomo_limber_nointerp_ells call: the exact Limber quadrature
    at each multipole, no table interpolation). No selection bias.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::C_cc_tomo_limber_cpp (3ab49b0)

    Parameters:
        l: multipole values (need not be integers); an empty array aborts (spdlog::critical + exit).
    Returns: an array (nell, richness_nbin, richness_nbin, zdist_nbin): rows = multipole, entries
    (i, nl1, nl2, ni) and (i, nl2, nl1, ni).
    """
    # The check, then the batch stacked (C lines 831-832).
    check_multipoles("C_cc_tomo_limber_cpp", l)
    return cosmo2D_wrapper.to_np4d(C_cc_tomo_limber_cubes("C_cc_tomo_limber_cpp", l))


# ---------------------------------------------------------------------------
# Point diagnostic: runs the full batch of C_cc_tomo_limber_cubes at a
# single multipole and reads one entry, so it pays the whole-tomography
# batch cost per call. Loops over (l, nl1, nl2, ni) should call the
# array overload once and index the returned array instead.
# ---------------------------------------------------------------------------
def C_cc_tomo_limber_cpp_2(l: float, nl1: int, nl2: int, ni: int) -> float:
    """Cluster-clustering Limber C_l at one multipole for the richness pair (nl1, nl2), in either ordering, of
    cluster bin ni (the scalar overload).

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::C_cc_tomo_limber_cpp (2) (3ab49b0)

    Parameters:
        l: multipole.
        nl1: first richness bin; outside [0, richness_nbin) aborts (spdlog::critical + exit).
        nl2: second richness bin; same validation as nl1.
        ni: cluster redshift bin; outside [0, zdist_nbin) aborts.
    Returns: C_l^cc of the (nl1, nl2, ni) entry.
    """
    # The bins in range (C lines 864-870).
    if (nl1 < 0 or nl1 > structs_cluster.cluster.richness_nbin - 1 or
            nl2 < 0 or nl2 > structs_cluster.cluster.richness_nbin - 1 or
            ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1):
        log.spdlog_critical("{}: invalid bin input (nl1, nl2, ni) = ({}, {}, {})",
                            "C_cc_tomo_limber_cpp", nl1, nl2, ni)
        raise SystemExit(1)

    # The batch at one multipole, one entry read (C lines 871-875).
    ell = np.zeros(1)
    ell[0] = l
    res = C_cc_tomo_limber_cubes("C_cc_tomo_limber_cpp", ell)
    return res[0][nl1, nl2, ni]


# ---------------------------------------------------------------------------
# FOURIER SPACE: CLUSTER X GALAXY CLUSTERING
# ---------------------------------------------------------------------------

def C_cg_tomo_limber_cubes(fname: str, l: np.ndarray) -> list:
    """Shared batch engine of the two C_cg_tomo_limber_cpp overloads: a single C_cg_tomo_limber_nointerp_ells call
    fills every cg pair and richness bin at every multipole (out[n][nl][i], pair n = (ZC_cg(n), ZG_cg(n))), and
    the values are scattered into one (nl, ni, ng) cube per multipole; pairs outside the enumeration stay zero.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::C_cg_tomo_limber_cubes (3ab49b0)

    Parameters:
        fname: name of the calling wrapper, for the messages.
        l: multipole values (need not be integers).
    Returns: a list of nell cubes (richness_nbin, zdist_nbin, clustering_nbin); all zeros when no cg pair exists
    (init_cluster_pairs paired no cluster bin with a lens bin).
    """
    # The warm-up (C line 908).
    warmup_cluster_state(fname)

    # The sizes and the zero cubes; nothing more without a pair (C lines 910-919).
    nell = int(l.size)
    npairs = structs_cluster.cluster.cg_npowerspectra
    nrichness = structs_cluster.cluster.richness_nbin
    result = zero_cubes(nell,
                        nrichness,
                        structs_cluster.cluster.zdist_nbin,
                        structs.redshift.clustering_nbin)
    if 0 == npairs:
        return result

    # One batched engine call, scattered into the cubes (C lines 920-930).
    tmp = basics.malloc3d(npairs, nrichness, nell)
    cosmo2D_cluster.C_cg_tomo_limber_nointerp_ells(l, nell, tmp)
    for n in range(npairs):
        ni = redshift_spline_cluster.ZC_cg(n)
        ng = redshift_spline_cluster.ZG_cg(n)
        for nl in range(nrichness):
            for i in range(nell):
                result[i][nl, ni, ng] = tmp[n][nl][i]
    # free(tmp): nothing in Python (C line 931)
    tmp = None
    return result


def C_cg_tomo_limber_cpp(l: np.ndarray) -> np.ndarray:
    """Cluster x galaxy Limber C_l at many multipoles (the array overload), filled by C_cg_tomo_limber_cubes (one
    batched C_cg_tomo_limber_nointerp_ells call: the exact Limber quadrature at each multipole, no table
    interpolation). No selection bias.

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::C_cg_tomo_limber_cpp (3ab49b0)

    Parameters:
        l: multipole values (need not be integers); an empty array aborts (spdlog::critical + exit).
    Returns: an array (nell, richness_nbin, zdist_nbin, clustering_nbin): rows = multipole, entry
    (i, nl, ZC_cg(n), ZG_cg(n)) filled for the enumerated cg pairs only.
    """
    # The check, then the batch stacked (C lines 957-958).
    check_multipoles("C_cg_tomo_limber_cpp", l)
    return cosmo2D_wrapper.to_np4d(C_cg_tomo_limber_cubes("C_cg_tomo_limber_cpp", l))


# ---------------------------------------------------------------------------
# Point diagnostic: runs the full batch of C_cg_tomo_limber_cubes at a
# single multipole and reads one entry, so it pays the whole-tomography
# batch cost per call. Loops over (l, nl, ni, ng) should call the array
# overload once and index the returned array instead.
# ---------------------------------------------------------------------------
def C_cg_tomo_limber_cpp_2(l: float, nl: int, ni: int, ng: int) -> float:
    """Cluster x galaxy Limber C_l at one multipole for richness bin nl, cluster bin ni and lens bin ng (the
    scalar overload).

    Translates: cosmolike/cosmo2D_wrapper_cluster.cpp#cosmolike_interface::C_cg_tomo_limber_cpp (2) (3ab49b0)

    Parameters:
        l: multipole.
        nl: richness bin; outside [0, richness_nbin) aborts (spdlog::critical + exit).
        ni: cluster redshift bin; outside [0, zdist_nbin) aborts.
        ng: lens redshift bin; outside [0, clustering_nbin) aborts.
    Returns: C_l^cg of the (nl, ni, ng) entry; 0 for a (ni, ng) outside the enumerated cg list.
    """
    # The bins in range (C lines 991-997).
    if (nl < 0 or nl > structs_cluster.cluster.richness_nbin - 1 or
            ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1 or
            ng < 0 or ng > structs.redshift.clustering_nbin - 1):
        log.spdlog_critical("{}: invalid bin input (nl, ni, ng) = ({}, {}, {})",
                            "C_cg_tomo_limber_cpp", nl, ni, ng)
        raise SystemExit(1)

    # The batch at one multipole, one entry read (C lines 998-1002).
    ell = np.zeros(1)
    ell[0] = l
    res = C_cg_tomo_limber_cubes("C_cg_tomo_limber_cpp", ell)
    return res[0][nl, ni, ng]
