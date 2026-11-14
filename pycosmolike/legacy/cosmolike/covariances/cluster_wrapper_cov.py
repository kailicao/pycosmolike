"""The notebook (Armadillo) layer of the cluster covariance components: five wrappers that check their inputs, copy
them into padded C workspaces (malloc2d, malloc3d) with contiguous rows, call one cluster C routine each, and return a
dict of NumPy arrays.

Translates cosmolike/covariances/cluster_wrapper_cov.hpp and cosmolike/covariances/cluster_wrapper_cov.cpp
(cocoa-cosmolike-core, 3ab49b0), namespace cosmolike_interface. The header holds the declarations and one macro,
`CLUSTER_NONLIMBER_DOC`, a module constant here. Armadillo's columns, matrices, and cubes are NumPy arrays of the same
shape and indices (`cross(index, field, other)` is `cross[index, field, other]`; the size constructors zero-fill, as
`np.zeros`; `n_elem` is `.size`, `n_rows`, `n_cols`, `n_slices` are `.shape[0]`, `.shape[1]`, `.shape[2]`;
`memptr()` is the array itself; Armadillo's linear index `m(entry)` over a matrix or cube, column-major, is
`m.ravel(order="F")[entry]`); an `arma::Col<int>` is an `np.int32` array. CARMA's conversions (`carma::mat_to_arr`,
`carma::cube_to_arr`, `carma::col_to_arr`) are `np.asfortranarray`. A `py::dict` is a dict. spdlog's `critical` is
`log.spdlog_critical` (its `{}` format kept), and `exit(1)` is `raise SystemExit(1)`. `free` is a comment, the
workspace set to None.

Header comment (lines 9-27):

  Armadillo notebook wrappers of the cluster covariance components.

  generic_interface_cluster_cov.cpp copies each NumPy argument with
  notebook_input_cov: C-order, Fortran-order and sliced arrays are all
  accepted, and the caller's array is never modified. The wrappers in
  cluster_wrapper_cov.cpp check shapes and domains, copy into C row
  workspaces and call the shared *_cluster_cov.c routines, which perform
  every integral and OpenMP loop. Each result is an Armadillo matrix or
  cube exported by CARMA into a Python dict; every NumPy array owns its
  memory, independent of later calls. The production interface
  (cluster_interface_cov.cpp) calls the same C routines directly on
  borrowed contiguous NumPy arrays.

  Axes are listed [first,second,third] in Armadillo index order, which is
  also the NumPy shape. L is one consistent length unit (c/H0 in the
  survey workflow). A selected quantity carries the probability S_i that
  a halo enters observed category i.

File comment (C lines 7-8, 30-48):

  Abort on invalid input like the data-vector layer: print through
  the shared logger, then end the process. No C++ exceptions.

  Armadillo notebook wrappers of the cluster covariance components.

  generic_interface_cluster_cov.cpp copies each NumPy argument into an
  owning arma::Col, arma::Mat or arma::Cube with notebook_input_cov, so
  C-order, Fortran-order, sliced and read-only arrays are all accepted and
  never modified. Each wrapper below checks shapes and physical domains,
  copies its inputs into padded malloc2d/malloc3d C workspaces with
  contiguous rows, and calls one shared *_cluster_cov.c routine. Every
  integral, SIMD loop and OpenMP team stays in C, in the same routines
  that the production interface (cluster_interface_cov.cpp) calls. The
  results return to Armadillo by physical indices and leave as a Python
  dict of NumPy arrays that own their memory through CARMA.

  Checks print through the shared logger and end the process (critical
  and exit, the data-vector layer's pattern); the C routines trust the
  sizes these checks establish.
  L denotes one consistent length unit, c/H0 in the survey workflow.
"""

import math

import numpy as np

from pycosmolike.legacy import log
from pycosmolike.legacy.cosmolike import basics, halo, structs, structs_cluster
from pycosmolike.legacy.cosmolike.covariances import (counts_cluster_cov, halo_cluster_cov, moments_cluster_cov,
                                                      nonlimber_cluster_cov, spectra_cluster_cov, spectra_cov)


# The Python docstring of covariance_cluster_nonlimber, shared by the
# notebook and the production bindings (one function serves both).
# (Header lines 76-103)
CLUSTER_NONLIMBER_DOC = """Non-Limber correction of every joint cluster-forecast spectrum.

Arguments:
    a_edges: float64 [npanel+1], the scale-factor panels of the Limber
        spectra it corrects, increasing inside (0,1); a_edges[0] is also
        the far end of the FFTLog distance grid.
    nquad, nwindow: Gauss-Legendre nodes per panel and uniform-a
        efficiency samples, as for those Limber spectra.
    include_rsd: add the linear redshift-space (Kaiser) term to every
        lens and cluster field.
    nonlimber_lmax: last corrected multipole (>= 2).
    nonlimber_nchi, nonlimber_chi_min: FFTLog samples (2^n+1 >= 65,
        default 4097) and near distance in c/H0 (default 1e-6), the
        defaults of covariance_limber_spectra.
Returns:
    ell [nell] = 2..nonlimber_lmax and correction [nell,nfield,nfield],
    exact minus matched-Limber separable linear spectra of every pair of
    lenses, clusters (redshift bin major, richness minor) and sources,
    zero for source-source pairs; add it to the nonlinear Limber spectra
    of the same fields (Fang et al. arXiv:1911.11947). Dimensionless,
    exactly symmetric, in the core harmonic convention.
Requires:
    initialized lens, source and cluster samples, cluster magnification
    0, a flat cosmology with massless neutrinos. Invalid input stops the
    process. No global state changes.
"""


# ---------------------------------------------------------------------------
# Expose count-shell quantities without assigning a mass-selection model.
#
# NumPy supplies selected abundances and their background-density
# derivatives. C converts them to counts per radial distance, using the
# shell volume. Shape and value checks precede C, so a malformed notebook
# input raises a Python exception instead of stopping the Python process.
# Returned arrays own their data and remain valid after subsequent calls.
# No likelihood, nuisance parameter or cosmology state is read or changed.
#
# With n_i the selected comoving abundance of count bin i and
# B_i = dn_i/d(delta_b), a shell of thickness dchi holds the volume
# area_sr f_K^2 dchi, so counts_shell_cluster_cov returns
#
#   S_i(chi)   = dN_i/dchi = area_sr f_K^2 n_i,
#   Phi_i(chi) = area_sr f_K^2 B_i,
#
# both in L^-1. integral dchi S_i gives the mean counts, and
# integral dchi sigma_b^2 Phi_i Phi_j their SSC. Inputs: distance
# arma::Col [nnode] (f_K in L); density and derivative arma::Mat
# [ncount,nnode] in L^-3. Returns a dict of arma::Mat [ncount,nnode]:
# shell_density (S_i) and shell_response (Phi_i).
# (C lines 51-73)
#
# Header (lines 29-31): Count shells (counts_shell_cluster_cov). Dict of
# arma::Mat [ncount,nnode] in L^-1: shell_density S_i = area_sr f_K^2 n_i
# = dN_i/dchi and shell_response Phi_i = area_sr f_K^2 dn_i/d(delta_b).
# ---------------------------------------------------------------------------
def covariance_counts_shell_cpp(distance: np.ndarray, density: np.ndarray, derivative: np.ndarray,
                                area_sr: float) -> dict:
    """The count shells S_i = dN_i/dchi and their responses Phi_i to the background density, from selected
    abundances on radial nodes.

    Translates: cosmolike/covariances/cluster_wrapper_cov.cpp#cosmolike_interface::covariance_counts_shell_cpp
    (3ab49b0)

    Parameters:
        distance: [nnode], f_K in L.
        density: [ncount,nnode], selected n_i, L^-3.
        derivative: matching dn_i/d(delta_b), L^-3.
        area_sr: survey solid angle, sr.
    Returns: a dict of [ncount,nnode] arrays in L^-1, shell_density (S_i) and shell_response (Phi_i).
    """
    # `cosmolike/covariances/production_interface_cov.cpp`, suspected bug 1: the comment above says a malformed input
    # raises a Python exception, but the checks below call exit(1), which stops the process.

    # Shapes and the survey area (C lines 81-96).
    if (distance.size < 1
            or density.shape[0] < 1
            or density.shape[1] != distance.size
            or derivative.shape[0] != density.shape[0]
            or derivative.shape[1] != density.shape[1]):
        log.spdlog_critical("{}: distance must be nonempty [nnode]; "
                            "density and derivative must both have shape [ncount,nnode], with ncount > 0",
                            "covariance_counts_shell_cpp")
        raise SystemExit(1)
    if (not math.isfinite(area_sr)
            or area_sr <= 0.0
            or area_sr > 4.0*math.pi):
        log.spdlog_critical("{}: area_sr must be finite and in (0,4*pi]",
                            "covariance_counts_shell_cpp")
        raise SystemExit(1)

    # A positive distance gives a physical shell volume. Zero abundances
    # are allowed where a bin's selection vanishes; signed responses permit
    # a selection model whose environmental change reduces the abundance.
    # (C lines 98-117)
    for node in range(distance.size):
        if (not math.isfinite(distance[node])
                or distance[node] <= 0.0):
            log.spdlog_critical("{}: distance must be finite and positive",
                                "covariance_counts_shell_cpp")
            raise SystemExit(1)
    density_flat = density.ravel(order="F")        # density(entry): column-major
    derivative_flat = derivative.ravel(order="F")  # derivative(entry): column-major
    for entry in range(density.size):
        if (not math.isfinite(density_flat[entry])
                or density_flat[entry] < 0.0
                or not math.isfinite(derivative_flat[entry])):
            log.spdlog_critical("{}: density must be finite and nonnegative; "
                                "derivative must be finite and may have either sign", "covariance_counts_shell_cpp")
            raise SystemExit(1)

    # Sizes, outputs, and the workspace (C lines 119-123).
    ncount = density.shape[0]
    nnode = distance.size
    shell = np.zeros((ncount, nnode))
    response = np.zeros((ncount, nnode))
    work = basics.malloc3d(4, ncount, nnode)

    # Abundance and its response share the same catalog and radial axes.
    # C consumes contiguous shell rows; the notebook retains matrix axes.
    # Planes 0 and 1 hold n_i and B_i; planes 2 and 3 receive S_i and Phi_i.
    # (C lines 125-135)
    for bin in range(ncount):
        for node in range(nnode):
            work[0][bin][node] = density[bin, node]
            work[1][bin][node] = derivative[bin, node]
    counts_cluster_cov.counts_shell_cluster_cov(ncount, nnode, area_sr, distance,
                                                work[0], work[1], work[2], work[3])

    # Copy back, release the workspace, and return (C lines 137-147).
    for bin in range(ncount):
        for node in range(nnode):
            shell[bin, node] = work[2][bin][node]
            response[bin, node] = work[3][bin][node]
    # free(work): nothing in Python
    work = None
    result = {}
    result["shell_density"] = np.asfortranarray(shell)
    result["shell_response"] = np.asfortranarray(response)
    return result


# ---------------------------------------------------------------------------
# Project supplied cluster ingredients without importing a survey model.
#
# All arrays share the same radial nodes. The caller obtains normalized
# cluster windows, selected biases and one-halo profiles from its model.
# This wrapper checks shapes before copying the C workspace; returned
# cross and auto spectra own their data. The galaxy/shear block is supplied
# separately by the ordinary covariance spectrum builder.
#
# With q_c the normalized cluster window (integral q_c dchi = 1), b_c its
# selected bias and F_ell the core harmonic shear spin factor, the C
# routine limber_cluster_cov evaluates the Limber spectra
#
#   C_cc' = sum_node dchi q_c q_c' b_c b_c' P_NL / f_K^2,
#   C_cg  = sum_node dchi q_c b_c W_g P_NL / f_K^2,
#   C_cs  = F_ell sum_node dchi q_c W_s (b_c P_NL + P_cm^1h) / f_K^2.
#
# W_g already contains the galaxy bias. Only cluster-source spectra see
# the selected halo's own mass profile P_cm^1h. No noise, IA,
# magnification or RSD enters.
#
# Inputs: ell arma::Col [nell]; distance and dchi arma::Col [nnode] in L;
# base arma::Mat [nbase,nnode] (nlens galaxy windows, then lensing
# windows) and window arma::Mat [ncluster,nnode], both in L^-1; bias
# arma::Mat [ncluster,nnode]; power arma::Mat [nell,nnode] (P_NL at
# k=(ell+1/2)/f_K) and profile arma::Cube [nrichness,nell,nnode], both in
# L^3; richness arma::Col<int> [ncluster], the profile row of each
# category. Returns a dict of dimensionless arma::Cube: cluster_base
# [nell,ncluster,nbase] and cluster_cluster [nell,ncluster,ncluster].
# (C lines 151-180)
#
# Header (lines 39-44): Limber cluster spectra (limber_cluster_cov), with
# P_NL and P_cm^1h in L^3: cluster-cluster with b_c b_c' P_NL,
# cluster-galaxy with b_c W_g P_NL, and cluster-source with b_c P_NL +
# P_cm^1h and the core spin factor. Dict of dimensionless arma::Cube:
# cluster_base [nell,ncluster,nbase] and cluster_cluster
# [nell,ncluster,ncluster], the latter exactly symmetric.
# ---------------------------------------------------------------------------
def covariance_cluster_spectra_cpp(ell: np.ndarray, distance: np.ndarray, dchi: np.ndarray, base: np.ndarray,
                                   window: np.ndarray, bias: np.ndarray, power: np.ndarray, profile: np.ndarray,
                                   richness: np.ndarray, nlens: int) -> dict:
    """The Limber cluster-base and cluster-cluster spectra of supplied windows, biases, powers, and one-halo
    profiles.

    Translates: cosmolike/covariances/cluster_wrapper_cov.cpp#cosmolike_interface::covariance_cluster_spectra_cpp
    (3ab49b0)

    Parameters:
        ell: [nell], multipoles >= 2.
        distance: [nnode], f_K in L.
        dchi: [nnode], radial weights in L.
        base: [nbase,nnode], W_g then W_s, L^-1.
        window: [ncluster,nnode], q_c, L^-1.
        bias: [ncluster,nnode], selected b_c.
        power: [nell,nnode], P_NL at (ell+1/2)/f_K.
        profile: [nrichness,nell,nnode], P_cm^1h, L^3.
        richness: [ncluster] (int32), profile row of each q_c.
        nlens: leading galaxy fields in base.
    Returns: a dict of dimensionless arrays, cluster_base [nell,ncluster,nbase] and the symmetric cluster_cluster
        [nell,ncluster,ncluster].
    """
    # The vectors (C lines 194-200).
    if (ell.size < 1
            or distance.size < 1
            or dchi.size != distance.size):
        log.spdlog_critical("{}: ell/distance/dchi/richness must be "
                            "vectors; base/window/bias/power matrices; profile a 3D array; ell/distance nonempty",
                            "covariance_cluster_spectra_cpp")
        raise SystemExit(1)

    # The sizes and the shapes (C lines 201-223).
    nell = ell.size
    nnode = distance.size
    nbase = base.shape[0]
    ncluster = window.shape[0]
    nrichness = profile.shape[0]
    if (nbase < 1
            or ncluster < 1
            or nrichness < 1
            or nlens < 0
            or nlens > nbase
            or base.shape[1] != nnode
            or window.shape[1] != nnode
            or bias.shape[0] != ncluster
            or bias.shape[1] != nnode
            or power.shape[0] != nell
            or power.shape[1] != nnode
            or profile.shape[1] != nell
            or profile.shape[2] != nnode
            or richness.size != ncluster):
        log.spdlog_critical("{}: need base[nbase,nnode], "
                            "window/bias[ncluster,nnode], power[nell,nnode], profile[nrichness,nell,nnode], "
                            "richness[ncluster], positive field counts and 0<=nlens<=nbase",
                            "covariance_cluster_spectra_cpp")
        raise SystemExit(1)

    # Reject nonfinite values before any output allocation or C operation.
    # Signed windows and profiles can be supplied; they are never clipped.
    # (C lines 225-238)
    if (not np.all(np.isfinite(ell))         # .is_finite()
            or not np.all(np.isfinite(distance))
            or not np.all(np.isfinite(dchi))
            or not np.all(np.isfinite(base))
            or not np.all(np.isfinite(window))
            or not np.all(np.isfinite(bias))
            or not np.all(np.isfinite(power))
            or not np.all(np.isfinite(profile))):
        log.spdlog_critical("{}: covariance inputs must be finite",
                            "covariance_cluster_spectra_cpp")
        raise SystemExit(1)

    # The domains of ell, the radial nodes, and the richness rows (C lines 239-261).
    for index in range(nell):
        if ell[index] < 2.0:
            log.spdlog_critical("{}: cluster spectrum ell must be >= 2",
                                "covariance_cluster_spectra_cpp")
            raise SystemExit(1)
    for node in range(nnode):
        if (distance[node] <= 0.0
                or dchi[node] <= 0.0):
            log.spdlog_critical("{}: distance and dchi must be positive",
                                "covariance_cluster_spectra_cpp")
            raise SystemExit(1)
    for field in range(ncluster):
        if (richness[field] < 0
                or richness[field] >= nrichness):
            log.spdlog_critical("{}: richness indices must be in [0,nrichness)",
                                "covariance_cluster_spectra_cpp")
            raise SystemExit(1)

    # The pair count, the outputs, and the C workspaces (C lines 263-271).
    ncross = ncluster*nbase
    npair = ncross+ncluster*(ncluster+1)//2
    cross = np.zeros((nell, ncluster, nbase))
    auto_spectra = np.zeros((nell, ncluster, ncluster))
    base_c = basics.malloc2d(nbase, nnode)
    cluster_c = basics.malloc3d(2, ncluster, nnode)
    power_c = basics.malloc2d(nell, nnode)
    profile_c = basics.malloc3d(nrichness, nell, nnode)
    triangular = basics.malloc2d(npair, nell)

    # Match C's radial rows by copying physical indices. Each catalog has
    # its own window/bias; a richness category selects its one-halo profile.
    # (C lines 273-292)
    for node in range(nnode):
        for field in range(nbase):
            base_c[field][node] = base[field, node]
        for field in range(ncluster):
            cluster_c[0][field][node] = window[field, node]
            cluster_c[1][field][node] = bias[field, node]
        for index in range(nell):
            power_c[index][node] = power[index, node]
            for bin in range(nrichness):
                profile_c[bin][index][node] = profile[bin, index, node]
    spectra_cluster_cov.limber_cluster_cov(nell, ell, nnode, distance,
                                           dchi, nbase, nlens, base_c, ncluster, cluster_c[0],
                                           cluster_c[1], power_c, profile_c, richness, triangular)

    # Expose explicit field axes instead of C's triangular pair index.
    # Both auto-spectrum triangles receive exactly the same value.
    # C rows list the ncluster*nbase (cluster,base) pairs, cluster-major,
    # then the cluster upper triangle (0,0),(0,1),...,(1,1),... .
    # (C lines 294-316)
    pair = 0
    for field in range(ncluster):
        for other in range(nbase):
            for index in range(nell):
                cross[index, field, other] = triangular[pair][index]
            pair += 1
    for field in range(ncluster):
        for other in range(field, ncluster):
            for index in range(nell):
                value = triangular[pair][index]
                auto_spectra[index, field, other] = value
                auto_spectra[index, other, field] = value
            pair += 1

    # Release the workspaces and return (C lines 317-325).
    # free(base_c): nothing in Python
    base_c = None
    # free(cluster_c): nothing in Python
    cluster_c = None
    # free(power_c): nothing in Python
    power_c = None
    # free(profile_c): nothing in Python
    profile_c = None
    # free(triangular): nothing in Python
    triangular = None
    result = {}
    result["cluster_base"] = np.asfortranarray(cross)
    result["cluster_cluster"] = np.asfortranarray(auto_spectra)
    return result


# ---------------------------------------------------------------------------
# Non-Limber correction of the joint cluster forecast spectra.
#
# The Limber spectra of the joint forecast (all_pairs_spectra) sample the
# matter power at one wavenumber per shell, k = (ell+1/2)/f_K. Below
# nonlimber_lmax this misses the exact projection of thin redshift bins
# and, for density fields, the redshift-space (Kaiser) term. Following
# Fang et al. (arXiv:1911.11947), the hybrid spectrum is
#
#   C = C_Limber[P_NL] + C_exact[P_lin] - C_Limber[P_lin],
#
# with both linear terms on the separable field D(a) delta(k,1). This
# wrapper returns the last two terms, the correction, for every pair of
# lenses, selected clusters and sources (cluster_nonlimber_cov); the
# caller adds it to its Limber spectra of the same fields. Source-source
# rows are zero. With include_rsd every lens and cluster transfer gains
# -integral dchi W f D j_l''(k chi).
#
# The radial snapshot is built here, without IA, from the same a_edges,
# nquad and nwindow as the caller's Limber spectra, so the matched term
# uses their windows and nodes. Input checks stop the process (critical +
# exit) before any allocation. Returns ell [nell] = 2..nonlimber_lmax and
# correction [nell,nfield,nfield], both owned NumPy arrays.
# (C lines 329-352)
#
# Header (lines 58-65): Non-Limber correction of the joint cluster
# forecast fields (cluster_nonlimber_cov): radial_inputs_cov without IA on
# a_edges, then exact minus matched separable linear spectra of every pair
# of lenses, clusters (redshift bin major) and sources at
# l = 2..nonlimber_lmax, with the Kaiser term on every density field when
# include_rsd is true; zero for source-source pairs. Dict: ell arma::Col
# [nell] and correction arma::Cube [nell,nfield,nfield], dimensionless,
# exactly symmetric. The production binding (cluster_interface_cov.cpp)
# calls this function too.
# ---------------------------------------------------------------------------
def covariance_cluster_nonlimber_cpp(a_edges: np.ndarray, nquad: int, nwindow: int, include_rsd: bool,
                                     nonlimber_lmax: int, nonlimber_nchi: int, nonlimber_chi_min: float) -> dict:
    """The non-Limber correction (exact minus matched-Limber separable linear spectra) of every pair of the joint
    lens, cluster, and source fields, at ell = 2..nonlimber_lmax.

    Translates: cosmolike/covariances/cluster_wrapper_cov.cpp#cosmolike_interface::covariance_cluster_nonlimber_cpp
    (3ab49b0)

    Parameters:
        a_edges: [npanel+1] scale-factor panel edges.
        nquad: Gauss-Legendre nodes per panel.
        nwindow: uniform-a efficiency samples.
        include_rsd: Kaiser term on density fields.
        nonlimber_lmax: last corrected integer multipole.
        nonlimber_nchi: log-distance samples, 2^n+1.
        nonlimber_chi_min: positive near distance in c/H0.
    Returns: a dict, ell [nell] = 2..nonlimber_lmax and the symmetric correction [nell,nfield,nfield].
    """
    # The checks of covariance_limber_spectra_cpp for the shared inputs.
    # (C lines 363-402)
    if (a_edges.size < 2
            or nwindow < 2):
        log.spdlog_critical("{}: need at least two a_edges and nwindow >= 2",
                            "covariance_cluster_nonlimber_cpp")
        raise SystemExit(1)
    for edge in range(a_edges.size):
        if (not math.isfinite(a_edges[edge])
                or a_edges[edge] <= 0.0
                or a_edges[edge] >= 1.0
                or (edge > 0
                    and a_edges[edge] <= a_edges[edge-1])):
            log.spdlog_critical("{}: a_edges must increase strictly inside (0,1)",
                                "covariance_cluster_nonlimber_cpp")
            raise SystemExit(1)
    if (nquad != 64
            and nquad != 96
            and nquad != 128
            and nquad != 256
            and nquad != 512
            and nquad != 1024
            and nquad != 2048
            and nquad != 4096
            and nquad != 8192):
        log.spdlog_critical("{}: unsupported quadrature rule",
                            "covariance_cluster_nonlimber_cpp")
        raise SystemExit(1)
    if (nonlimber_lmax < 2
            or nonlimber_nchi < 65
            or ((nonlimber_nchi-1) & (nonlimber_nchi-2)) != 0
            or not math.isfinite(nonlimber_chi_min)
            or nonlimber_chi_min <= 0.0):
        log.spdlog_critical("{}: non-Limber requires lmax >= 2, nchi=2^n+1 >= 65, "
                            "chi_min > 0", "covariance_cluster_nonlimber_cpp")
        raise SystemExit(1)

    # The cosmology tables and the samples (C lines 403-413).
    if (structs.cosmology.chi is None
            or structs.cosmology.G is None
            or structs.cosmology.lnPL is None
            or structs.redshift.clustering_nbin < 1
            or structs.redshift.shear_nbin < 1
            or structs_cluster.cluster.zdist_nbin < 1
            or structs_cluster.cluster.richness_nbin < 1):
        log.spdlog_critical("{}: initialize lens/source/cluster samples and "
                            "set_cosmology first", "covariance_cluster_nonlimber_cpp")
        raise SystemExit(1)

    # unique_ptr owns the temporary snapshot; free_radial_cov releases it
    # when this function returns.
    # (C lines 415-419: the try/finally below, which ends at the return)
    radial = spectra_cov.radial_inputs_cov(a_edges.size-1, a_edges, nquad,
                                           nwindow, 0)
    try:
        # Joint fields: lenses, clusters (redshift bin major), sources.
        # (C lines 421-429)
        ncount = structs_cluster.cluster.zdist_nbin*structs_cluster.cluster.richness_nbin
        nfield = radial.nlens+ncount+radial.nsource
        npair = nfield*(nfield+1)//2
        nell = nonlimber_lmax-1
        triangular = basics.malloc2d(npair, nell)
        nonlimber_cluster_cov.cluster_nonlimber_cov(radial, a_edges[0], nwindow,
                                                    1 if include_rsd else 0, nonlimber_lmax, nonlimber_nchi,
                                                    nonlimber_chi_min, triangular)

        # Expand the i-major triangle; both mirror entries get the same value.
        # (C lines 431-447)
        ell = np.zeros(nell)
        correction = np.zeros((nell, nfield, nfield))
        for index in range(nell):
            ell[index] = index+2.0
        pair = 0
        for first in range(nfield):
            for second in range(first, nfield):
                for index in range(nell):
                    correction[index, first, second] = triangular[pair][index]
                    correction[index, second, first] = triangular[pair][index]
                pair += 1
        # free(triangular): nothing in Python
        triangular = None

        # (C lines 449-453)
        result = {}
        # CARMA returns a column as [n,1]; reshape(-1) gives the 1D vector.
        result["ell"] = np.asfortranarray(ell.reshape(-1, 1)).reshape(-1)
        result["correction"] = np.asfortranarray(correction)
        return result
    finally:
        # The unique_ptr's deleter, run as radial leaves scope (C line 454).
        spectra_cov.free_radial_cov(radial)


# ---------------------------------------------------------------------------
# Keep the selection and mass rule explicit at the notebook boundary.
#
# weight already contains the selected abundance and mass quadrature.
# Profiles are shared by every selection at a given state, so C can reuse
# them for single and pair moments without choosing a mass function or
# reading cluster globals. Outputs expose state and selection separately;
# only the temporary C row map combines them into a flat population index.
#
# Write dn S_i for weight (dlnM dn/dlnM times the membership probability
# S_i, which enters once) and p(k) = (M/rho) u(k|M) for profile. The C
# routine moments_cluster_cov sums over the mass nodes
#
#   density = sum dn S_i,           biased_density = sum dn S_i b,
#   J01(K)  = sum dn S_i p(K),      J11(K) = sum dn S_i b p(K),
#   J02(K,Q) = sum dn S_i p(K) p(Q),
#   J03_KKQ = sum dn S_i p(K)^2 p(Q), J03_KQQ = sum dn S_i p(K) p(Q)^2.
#
# Inputs: weight arma::Cube [state,selection,mass] in L^-3, bias
# arma::Mat [state,mass], profile arma::Cube [state,k,mass] in L^3.
# Returns a dict: density and biased_density arma::Mat [state,selection]
# in L^-3; J01 and J11 arma::Cube [state,selection,k], dimensionless;
# J02, J03_KKQ and J03_KQQ arma::Cube [state,selection,kpair] in L^3,
# L^6 and L^6, kpair running over the k pairs (0,0),(0,1),...,(1,1),... .
# (C lines 457-481)
#
# Header (lines 105-109): Selected halo-mass moments (moments_cluster_cov),
# S_i entering once. Dict: density and biased_density, arma::Mat
# [state,selection] in L^-3; J01 and J11, arma::Cube [state,selection,k],
# dimensionless; J02, J03_KKQ and J03_KQQ, arma::Cube
# [state,selection,kpair] in L^3, L^6, L^6, with kpair the nk(nk+1)/2
# upper-triangle pairs (0,0),(0,1),...
# ---------------------------------------------------------------------------
def covariance_cluster_moments_cpp(weight: np.ndarray, bias: np.ndarray, profile: np.ndarray) -> dict:
    """The selected halo-mass moments (densities, J01, J11, J02, J03) of supplied weights, biases, and profiles.

    Translates: cosmolike/covariances/cluster_wrapper_cov.cpp#cosmolike_interface::covariance_cluster_moments_cpp
    (3ab49b0)

    Parameters:
        weight: [state,selection,mass], dn S_i, L^-3.
        bias: [state,mass], linear halo bias.
        profile: [state,k,mass], (M/rho)u(k|M), L^3.
    Returns: a dict, density and biased_density [state,selection]; J01 and J11 [state,selection,k]; J02, J03_KKQ,
        J03_KQQ [state,selection,kpair].
    """
    # The sizes (C lines 488-491).
    na = weight.shape[0]  # independent radial states
    nselection = weight.shape[1]  # observed categories
    nmass = weight.shape[2]  # mass quadrature nodes
    nk = profile.shape[1]  # profiles per radial state

    # Shapes, finiteness, and nonnegative weights (C lines 493-518).
    if (na < 1
            or nselection < 1
            or nmass < 1
            or nk < 1
            or bias.shape[0] != na
            or bias.shape[1] != nmass
            or profile.shape[0] != na
            or profile.shape[2] != nmass):
        log.spdlog_critical("{}: all counts must be positive; weight, "
                            "bias and profile must share their state and mass dimensions",
                            "covariance_cluster_moments_cpp")
        raise SystemExit(1)
    if (not np.all(np.isfinite(weight))      # .is_finite()
            or not np.all(np.isfinite(bias))
            or not np.all(np.isfinite(profile))):
        log.spdlog_critical("{}: covariance inputs must be finite",
                            "covariance_cluster_moments_cpp")
        raise SystemExit(1)
    weight_flat = weight.ravel(order="F")  # weight(entry): column-major
    for entry in range(weight.size):
        if weight_flat[entry] < 0.0:
            log.spdlog_critical("{}: selected mass weights must be nonnegative",
                                "covariance_cluster_moments_cpp")
            raise SystemExit(1)

    # The outputs and the C workspaces (C lines 520-534).
    nrow = na*nselection
    npair = nk*(nk+1)//2
    density = np.zeros((na, nselection))
    biased_density = np.zeros((na, nselection))
    j01 = np.zeros((na, nselection, nk))
    j11 = np.zeros((na, nselection, nk))
    j02 = np.zeros((na, nselection, npair))
    j03_kkq = np.zeros((na, nselection, npair))
    j03_kqq = np.zeros((na, nselection, npair))
    weight_c = basics.malloc3d(na, nselection, nmass)
    bias_c = basics.malloc2d(na, nmass)
    profile_c = basics.malloc3d(na, nk, nmass)
    density_c = basics.malloc2d(2, nrow)
    single_c = basics.malloc3d(2, nrow, nk)
    pair_c = basics.malloc3d(3, nrow, npair)

    # Preserve state, selection and mass as distinct physical coordinates.
    # The membership probability is already in weight and enters once.
    # (C lines 536-550)
    for state in range(na):
        for mass in range(nmass):
            bias_c[state][mass] = bias[state, mass]
            for bin in range(nselection):
                weight_c[state][bin][mass] = weight[state, bin, mass]
            for mode in range(nk):
                profile_c[state][mode][mass] = profile[state, mode, mass]
    moments_cluster_cov.moments_cluster_cov(na, nselection, nk, nmass, weight_c, bias_c,
                                            profile_c, density_c, single_c, pair_c)

    # C combines state and selection into a population row. Unpack that
    # index, and name the physical moments instead of adding a fourth axis.
    # The two J03 quantities repeat K or Q respectively in their profiles.
    # (C lines 552-570)
    for state in range(na):
        for bin in range(nselection):
            row = state*nselection+bin
            density[state, bin] = density_c[0][row]
            biased_density[state, bin] = density_c[1][row]
            for mode in range(nk):
                j01[state, bin, mode] = single_c[0][row][mode]
                j11[state, bin, mode] = single_c[1][row][mode]
            for pair in range(npair):
                j02[state, bin, pair] = pair_c[0][row][pair]
                j03_kkq[state, bin, pair] = pair_c[1][row][pair]
                j03_kqq[state, bin, pair] = pair_c[2][row][pair]

    # Release the workspaces and return (C lines 571-585).
    # free(weight_c): nothing in Python
    weight_c = None
    # free(bias_c): nothing in Python
    bias_c = None
    # free(profile_c): nothing in Python
    profile_c = None
    # free(density_c): nothing in Python
    density_c = None
    # free(single_c): nothing in Python
    single_c = None
    # free(pair_c): nothing in Python
    pair_c = None
    result = {}
    result["density"] = np.asfortranarray(density)
    result["biased_density"] = np.asfortranarray(biased_density)
    result["J01"] = np.asfortranarray(j01)
    result["J11"] = np.asfortranarray(j11)
    result["J02"] = np.asfortranarray(j02)
    result["J03_KKQ"] = np.asfortranarray(j03_kkq)
    result["J03_KQQ"] = np.asfortranarray(j03_kqq)
    return result


# ---------------------------------------------------------------------------
# Read physical halo inputs on a caller-owned covariance mass rule.
#
# This is separate from the supplied-weight moment integrator: notebooks
# can inspect the abundance/profile samples or pass an independent model
# to that integrator. All state and shape guards precede lazy core reads,
# allocation and parallel work. The output arrays own their storage.
#
# For every state a, richness bin and mass node the C routine
# halo_samples_cluster_cov evaluates the selected abundance measure
#
#   weight = dlnM (rho_cb/M) f(nu,a) nu (dlnnu/dlnM) S_lambda(M,z),
#   nu     = 1.686/sigma_cb(M,a),
#
# with the initialized multiplicity f of HMF_TINKER_2010 and lognormal
# richness selection S_lambda, the linear halo bias b_h(M,a) and the profile
# (M/rho_m) u_NFW(k|M). Massless neutrinos give rho_cb = rho_m.
# Inputs: a arma::Col [state]; k arma::Mat [state,k] in (c/H0)^-1; lnm
# and dlnm arma::Col [mass], ln(M/[Msun/h]) and positive dlnM weights.
# Returns a dict: weight arma::Cube [state,richness,mass] in (c/H0)^-3,
# bias arma::Mat [state,mass] and profile arma::Cube [state,k,mass] in
# (c/H0)^3, ready for covariance_cluster_moments_cpp.
# (C lines 589-611)
#
# Header (lines 116-120): Samples of the initialized halo and richness
# model on caller mass nodes (halo_samples_cluster_cov). Dict: weight
# arma::Cube [state,richness,mass] = dlnM dn/dlnM S in (c/H0)^-3; bias
# arma::Mat [state,mass], the linear halo bias; profile arma::Cube
# [state,k,mass] = (M/rho_m) u_NFW in (c/H0)^3. These are the inputs of
# covariance_cluster_moments_cpp.
# ---------------------------------------------------------------------------
def covariance_cluster_halo_samples_cpp(a: np.ndarray, k: np.ndarray, lnm: np.ndarray, dlnm: np.ndarray) -> dict:
    """The selected abundance weights, linear halo biases, and NFW profiles of the initialized cluster model on the
    caller's states, wavenumbers, and mass nodes.

    Translates:
    cosmolike/covariances/cluster_wrapper_cov.cpp#cosmolike_interface::covariance_cluster_halo_samples_cpp (3ab49b0)

    Parameters:
        a: scale factors [state].
        k: wavenumbers [state,k], (c/H0)^-1.
        lnm: ln(M/[Msun/h]) [mass].
        dlnm: positive quadrature measures [mass].
    Returns: a dict, weight [state,richness,mass], bias [state,mass], profile [state,k,mass].
    """
    # The shapes (C lines 619-627).
    if (a.size < 1
            or k.shape[0] != a.size
            or k.shape[1] < 1
            or lnm.size < 1
            or dlnm.size != lnm.size):
        log.spdlog_critical("{}: need nonempty a[state], k[state,k], lnm[mass], dlnm[mass]",
                            "covariance_cluster_halo_samples_cpp")
        raise SystemExit(1)

    # The C routine supports only this initialized model: massless
    # neutrinos, the HMF_TINKER_2010 abundance, NFW profiles and a lognormal
    # mass-richness relation with positive scatter and no extra selection.
    # (C lines 629-651)
    cluster = structs_cluster.cluster
    if (structs.cosmology.Omega_nu != 0.0
            or structs.cosmology.Omega_m <= 0.0
            or structs.like.halo_model[0] != halo.HMF_TINKER_2010
            or structs.like.halo_model[3] != halo.HALO_PROFILE_NFW
            or cluster.richness_nbin < 1
            or cluster.mor_model != structs_cluster.CLUSTER_MOR_LOGNORMAL
            or cluster.selection_model != structs_cluster.CLUSTER_SELECTION_NONE
            or cluster.mor[2] <= 0.0
            or cluster.mor_pivot_mass <= 0.0
            or cluster.mor_pivot_1pz <= 0.0):
        log.spdlog_critical("{}: initialize massless cosmology, NFW "
                            "halos, richness bins and a lognormal MOR with positive scatter and selection_model=0",
                            "covariance_cluster_halo_samples_cpp")
        raise SystemExit(1)
    if (cluster.hmf_alpha_mode != structs_cluster.CLUSTER_HMF_ALPHA_FIXED
            and cluster.hmf_alpha_mode != structs_cluster.CLUSTER_HMF_ALPHA_NORMALIZED):
        log.spdlog_critical("{}: cluster hmf_alpha_mode must be 0 or 1",
                            "covariance_cluster_halo_samples_cpp")
        raise SystemExit(1)

    # Finiteness and the domains of a, k, lnm, and dlnm (C lines 652-683).
    if (not np.all(np.isfinite(a))           # .is_finite()
            or not np.all(np.isfinite(k))
            or not np.all(np.isfinite(lnm))
            or not np.all(np.isfinite(dlnm))):
        log.spdlog_critical("{}: covariance inputs must be finite",
                            "covariance_cluster_halo_samples_cpp")
        raise SystemExit(1)
    for state in range(a.size):
        if (a[state] < structs.limits.a_min
                or a[state] >= 1.0):
            log.spdlog_critical("{}: a must lie in [limits.a_min,1)",
                                "covariance_cluster_halo_samples_cpp")
            raise SystemExit(1)
    k_flat = k.ravel(order="F")  # k(entry): column-major
    for entry in range(k.size):
        if k_flat[entry] < 0.0:
            log.spdlog_critical("{}: k must be nonnegative in core units",
                                "covariance_cluster_halo_samples_cpp")
            raise SystemExit(1)
    for node in range(lnm.size):
        if (lnm[node] < math.log(structs.limits.halo_m[structs.RANGE_MIN])
                or lnm[node] > math.log(structs.limits.halo_m[structs.RANGE_MAX])
                or dlnm[node] <= 0.0):
            log.spdlog_critical("{}: lnm must lie in the core sigma mass "
                                "range; dlnm must be > 0", "covariance_cluster_halo_samples_cpp")
            raise SystemExit(1)

    # The sizes, the outputs, and the C workspaces (C lines 685-695).
    na = a.size  # independent scale-factor states
    nk = k.shape[1]  # wavenumbers per state
    nmass = lnm.size  # mass quadrature nodes
    nrichness = cluster.richness_nbin  # selection bins
    weight = np.zeros((na, nrichness, nmass))
    bias = np.zeros((na, nmass))
    profile = np.zeros((na, nk, nmass))
    k_c = basics.malloc2d(na, nk)
    weight_c = basics.malloc3d(na, nrichness, nmass)
    bias_c = basics.malloc2d(na, nmass)
    profile_c = basics.malloc3d(na, nk, nmass)

    # C samples all requested states in one batch. Its contiguous mass
    # rows are copied into Armadillo without changing any physical axes.
    # (C lines 697-717)
    for state in range(na):
        for mode in range(nk):
            k_c[state][mode] = k[state, mode]
    halo_cluster_cov.halo_samples_cluster_cov(na, a, nk, k_c, nmass,
                                              lnm, dlnm, weight_c, bias_c, profile_c)

    for state in range(na):
        for mass in range(nmass):
            bias[state, mass] = bias_c[state][mass]
            for bin in range(nrichness):
                weight[state, bin, mass] = weight_c[state][bin][mass]
            for mode in range(nk):
                profile[state, mode, mass] = profile_c[state][mode][mass]

    # Release the workspaces and return (C lines 718-726).
    # free(k_c): nothing in Python
    k_c = None
    # free(weight_c): nothing in Python
    weight_c = None
    # free(bias_c): nothing in Python
    bias_c = None
    # free(profile_c): nothing in Python
    profile_c = None
    result = {}
    result["weight"] = np.asfortranarray(weight)
    result["bias"] = np.asfortranarray(bias)
    result["profile"] = np.asfortranarray(profile)
    return result
