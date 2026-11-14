"""The production bindings of the cluster parts of the joint covariance: count shells, cluster spectra, selected
mass moments, halo samples, and the non-Limber correction, with four readers that sample the core's cluster tables,
registered on the submodule `module.covariance`.

Translates cosmolike/covariances/cluster_interface_cov.cpp (cocoa-cosmolike-core, 3ab49b0), namespace
cosmolike_interface; bind_production_cluster_cov is declared in production_interface_cov.hpp. A
`cluster_cov_array` (`py::array_t<double, c_style>`) is a C-contiguous float64 NumPy array; `size()`, `ndim()`,
`shape(i)` are `.size`, `.ndim`, `.shape[i]`; `data()` and `mutable_data()` are the flat storage (`.reshape(-1)`,
a view of a C-contiguous array), and `data(i, j, 0)` the row view `values[i, j]`; a pointer offset into the flat
storage is the view from that offset. A std::vector of row pointers is an object array of `None` (as `basics`
gives pointer tables), so that `rows.data()+offset` is the view `rows[offset:]`, filled later as C fills it; its
`.data()` is the array itself. A new `cluster_cov_array(shape)` is uninitialized (`np.empty`). spdlog's `critical`
is `log.spdlog_critical`, `exit(1)` is `raise SystemExit(1)`.

A pybind11 module is a dictionary of the names it exposes: `module.def(name, f, doc, py::arg...)` becomes a nested
function of that name, with the binding's docstring and defaults, stored as `module[name]`; a nested function calls
a bound function of the same name through this module, imported by its own name
(`cluster_interface_cov.covariance_counts_shell`). pybind11's `.noconvert()` (refuse a converted copy) is kept as a
comment.
"""

import math

import numpy as np

from pycosmolike.legacy import log
from pycosmolike.legacy.cosmolike import halo, halo_cluster, redshift_spline_cluster, structs, structs_cluster
from pycosmolike.legacy.cosmolike.covariances import (
    cluster_interface_cov,
    cluster_wrapper_cov,
    counts_cluster_cov,
    halo_cluster_cov,
    moments_cluster_cov,
    spectra_cluster_cov,
)


# Abort on invalid input like the data-vector layer: print through
# the shared logger, then end the process. No C++ exceptions.
# (C lines 6-9: using spdlog::critical; using std::exit.)


# ---------------------------------------------------------------------------
# Production bindings for the cluster parts of the joint covariance.
#
# Inputs are borrowed: every array argument is noconvert(), so pybind11
# accepts only C-contiguous float64 arrays (int32 for richness indices)
# and C reads the caller's memory without copying or modifying it. Every
# output is a new NumPy array owned by Python.
#
# Threads and lazy tables. The conversions open no OpenMP region and call
# no BLAS routine. counts_shell_cluster_cov, limber_cluster_cov and
# moments_cluster_cov read only their arguments and run their own OpenMP
# loops. halo_samples_cluster_cov warms the core readers it needs on the
# calling thread before its OpenMP loops. The catalog readers at the end
# of this file use serial loops; ncl_richness, bcl_richness and
# pcm_1h_richness call cluster_warmup() first.
# ---------------------------------------------------------------------------
# using cluster_cov_array = py::array_t<double, py::array::c_style> (C line 44): a C-contiguous float64 array.
cluster_cov_array = np.ndarray


# ---------------------------------------------------------------------------
# Expose count-shell quantities without assigning a mass-selection model.
#
# NumPy supplies selected abundances and their background-density
# derivatives. C converts them to counts per radial distance, using the
# shell volume. Shape and value checks precede C, so a malformed input
# raises a Python exception instead of stopping the Python process.
# `cosmolike/covariances/production_interface_cov.cpp`, suspected bug 1: every check below stops the process (critical,
# then exit(1)); none raises a Python exception, as the sentence above says.
# Returned arrays own their data and remain valid after subsequent calls.
# No likelihood, nuisance parameter or cosmology state is read or changed.
#
# A shell of thickness dchi subtends the volume area_sr f_K^2 dchi, so
#
#   shell_density  S_i(chi)   = area_sr f_K^2 n_i         (dN_i/dchi),
#   shell_response Phi_i(chi) = area_sr f_K^2 dn_i/d(delta_b).
#
# Validation: shapes, 0 < area_sr <= 4 pi, finite
# positive distances, finite nonnegative densities, finite derivatives
# of either sign. counts_shell_cluster_cov collapses (bin, node pair)
# over the OpenMP team.
# ---------------------------------------------------------------------------
def covariance_counts_shell(distance: np.ndarray, density: np.ndarray, derivative: np.ndarray,
                            area_sr: float) -> dict:
    """Count densities S_i = area_sr f_K^2 n_i and responses Phi_i = area_sr f_K^2 dn_i/d(delta_b), by
    counts_shell_cluster_cov (static in C).

    Translates: cosmolike/covariances/cluster_interface_cov.cpp#cosmolike_interface::covariance_counts_shell
    (3ab49b0)

    Parameters (one length unit L):
        distance: [nnode], transverse distances f_K in L.
        density: [ncount, nnode], selected n_i in L^-3.
        derivative: [ncount, nnode], the matching dn_i/d(delta_b) in L^-3.
        area_sr: survey solid angle.
    Returns: a dict with shell_density and shell_response, both [ncount, nnode] in L^-1, without a dchi weight.
    """
    # The ranks and shapes (C lines 75-86).
    if distance.ndim != 1 \
            or distance.size < 1 \
            or density.ndim != 2 \
            or derivative.ndim != 2 \
            or density.shape[0] < 1 \
            or density.shape[1] != distance.size \
            or derivative.shape[0] != density.shape[0] \
            or derivative.shape[1] != density.shape[1]:
        log.spdlog_critical("{}: distance must be nonempty [nnode]; "
                            "density and derivative must both have shape [ncount,nnode], with ncount > 0",
                            "covariance_counts_shell")
        raise SystemExit(1)
    # The area (C lines 87-93).
    if not math.isfinite(area_sr) \
            or area_sr <= 0.0 \
            or area_sr > 4.0*math.pi:
        log.spdlog_critical("{}: area_sr must be finite and in (0,4*pi]",
                            "covariance_counts_shell")
        raise SystemExit(1)

    # A positive distance gives a physical shell volume. Zero abundances
    # are allowed where a bin's selection vanishes; signed responses permit
    # a selection model whose environmental change reduces the abundance.
    # (C lines 95-114.)
    for node in range(distance.size):
        if not math.isfinite(distance.reshape(-1)[node]) \
                or distance.reshape(-1)[node] <= 0.0:
            log.spdlog_critical("{}: distance must be finite and positive",
                                "covariance_counts_shell")
            raise SystemExit(1)
    for entry in range(density.size):
        if not math.isfinite(density.reshape(-1)[entry]) \
                or density.reshape(-1)[entry] < 0.0 \
                or not math.isfinite(derivative.reshape(-1)[entry]):
            log.spdlog_critical("{}: density must be finite and nonnegative; "
                                "derivative must be finite and may have either sign", "covariance_counts_shell")
            raise SystemExit(1)

    # The pointer vectors describe NumPy's rows without copying values.
    # Separate output arrays ensure that C never overwrites an input.
    # One loop iteration records the four row addresses of one count bin.
    # (C lines 116-133.)
    ncount = density.shape[0]
    nnode = distance.size
    shell = np.empty((ncount, nnode))
    response = np.empty((ncount, nnode))
    density_rows = np.full(ncount, None, dtype=object)
    derivative_rows = np.full(ncount, None, dtype=object)
    shell_rows = np.full(ncount, None, dtype=object)
    response_rows = np.full(ncount, None, dtype=object)

    for bin in range(ncount):
        density_rows[bin] = density[bin]
        derivative_rows[bin] = derivative[bin]
        shell_rows[bin] = shell[bin]
        response_rows[bin] = response[bin]

    # (C lines 135-137.)
    counts_cluster_cov.counts_shell_cluster_cov(ncount, nnode, area_sr, distance.reshape(-1),
                                                density_rows, derivative_rows, shell_rows,
                                                response_rows)

    # (C lines 139-142.)
    result = {}
    result["shell_density"] = shell
    result["shell_response"] = response
    return result


# ---------------------------------------------------------------------------
# Project supplied cluster ingredients without importing a survey model.
#
# All arrays share the same radial nodes. The caller obtains normalized
# cluster windows, selected biases and one-halo profiles from its model.
# This interface checks shapes before passing row pointers to C; returned
# cross and auto spectra own their data. The galaxy/shear block is supplied
# separately by the ordinary covariance spectrum builder.
#
# In the Limber approximation, with q_c the normalized cluster window and
# b_c its selected bias, limber_cluster_cov evaluates
#
#   C_cc'(ell) = integral dchi q_c b_c q_c' b_c' P_NL / f_K^2,
#   C_cg(ell)  = integral dchi q_c b_c W_g P_NL / f_K^2,
#   C_cs(ell)  = F_ell integral dchi q_c W_s (b_c P_NL + P_cm^1h) / f_K^2,
#
# at k=(ell+1/2)/f_K, with the core shear factor F_ell for source fields.
# Validation: ranks and shapes, finite values, ell >= 2, positive distance
# and dchi, 0 <= nlens <= nbase, richness indices in [0,nrichness).
# limber_cluster_cov reads no global state or lazy table and spreads
# (ell, pair group) outputs over the OpenMP team.
# ---------------------------------------------------------------------------
def covariance_cluster_spectra(ell: np.ndarray, distance: np.ndarray, dchi: np.ndarray, base: np.ndarray,
                               window: np.ndarray, bias: np.ndarray, power: np.ndarray, profile: np.ndarray,
                               richness: np.ndarray, nlens: int) -> dict:
    """The Limber cluster-base and cluster-cluster spectra, by limber_cluster_cov, unpacked into field axes
    (static in C).

    Translates: cosmolike/covariances/cluster_interface_cov.cpp#cosmolike_interface::covariance_cluster_spectra
    (3ab49b0)

    Parameters (one length unit L):
        ell: [nell] multipoles >= 2.
        distance: [nnode] transverse distances f_K, in L.
        dchi: [nnode] radial integration weights, in L.
        base: [nbase, nnode], nlens biased galaxy windows then source lensing windows, in L^-1.
        window: [ncluster, nnode] normalized q_c in L^-1 (integral q_c dchi = 1).
        bias: [ncluster, nnode] selected b_c, dimensionless.
        power: [nell, nnode] nonlinear matter P, in L^3.
        profile: [nrichness, nell, nnode] P_cm^1h, in L^3.
        richness: [ncluster] int32 rows of profile.
        nlens: leading galaxy fields in base.
    Returns: a dict with cluster_base [nell, ncluster, nbase] and cluster_cluster [nell, ncluster, ncluster],
        dimensionless.
    """
    # The ranks (C lines 188-203).
    if ell.ndim != 1 \
            or ell.size < 1 \
            or distance.ndim != 1 \
            or distance.size < 1 \
            or dchi.ndim != 1 \
            or dchi.size != distance.size \
            or base.ndim != 2 \
            or window.ndim != 2 \
            or bias.ndim != 2 \
            or power.ndim != 2 \
            or profile.ndim != 3 \
            or richness.ndim != 1:
        log.spdlog_critical("{}: ell/distance/dchi/richness must be "
                            "vectors; base/window/bias/power matrices; profile a 3D array; ell/distance nonempty",
                            "covariance_cluster_spectra")
        raise SystemExit(1)
    # The sizes and shapes (C lines 204-226).
    nell = ell.size
    nnode = distance.size
    nbase = base.shape[0]
    ncluster = window.shape[0]
    nrichness = profile.shape[0]
    if nbase < 1 \
            or ncluster < 1 \
            or nrichness < 1 \
            or nlens < 0 \
            or nlens > nbase \
            or base.shape[1] != nnode \
            or window.shape[1] != nnode \
            or bias.shape[0] != ncluster \
            or bias.shape[1] != nnode \
            or power.shape[0] != nell \
            or power.shape[1] != nnode \
            or profile.shape[1] != nell \
            or profile.shape[2] != nnode \
            or richness.size != ncluster:
        log.spdlog_critical("{}: need base[nbase,nnode], "
                            "window/bias[ncluster,nnode], power[nell,nnode], profile[nrichness,nell,nnode], "
                            "richness[ncluster], positive field counts and 0<=nlens<=nbase",
                            "covariance_cluster_spectra")
        raise SystemExit(1)

    # Reject nonfinite values before any output allocation or C operation.
    # Signed windows and profiles can be supplied; they are never clipped.
    # (C lines 228-239.)
    for input in (ell, distance, dchi, base, window,
                  bias, power, profile):
        for entry in range(input.size):
            if not math.isfinite(input.reshape(-1)[entry]):
                log.spdlog_critical("{}: cluster spectrum inputs must be finite",
                                    "covariance_cluster_spectra")
                raise SystemExit(1)
    # (C lines 240-246.)
    for index in range(nell):
        if ell.reshape(-1)[index] < 2.0:
            log.spdlog_critical("{}: cluster spectrum ell must be >= 2",
                                "covariance_cluster_spectra")
            raise SystemExit(1)
    # (C lines 247-254.)
    for node in range(nnode):
        if distance.reshape(-1)[node] <= 0.0 \
                or dchi.reshape(-1)[node] <= 0.0:
            log.spdlog_critical("{}: distance and dchi must be positive",
                                "covariance_cluster_spectra")
            raise SystemExit(1)
    # (C lines 255-262.)
    for field in range(ncluster):
        if richness.reshape(-1)[field] < 0 \
                or richness.reshape(-1)[field] >= nrichness:
            log.spdlog_critical("{}: richness indices must be in [0,nrichness)",
                                "covariance_cluster_spectra")
            raise SystemExit(1)

    # Row-pointer vectors describe the supplied contiguous arrays without
    # copying their values. They remain alive until C finishes reading them.
    # The profile cube needs two levels: profile_planes[bin] points at the
    # nell row addresses of that richness bin, stored in profile_rows.
    # (C lines 264-289.)
    base_rows = np.full(nbase, None, dtype=object)
    window_rows = np.full(ncluster, None, dtype=object)
    bias_rows = np.full(ncluster, None, dtype=object)
    power_rows = np.full(nell, None, dtype=object)
    profile_rows = np.full(nrichness*nell, None, dtype=object)
    profile_planes = np.full(nrichness, None, dtype=object)
    for field in range(nbase):
        base_rows[field] = base[field]
    for field in range(ncluster):
        window_rows[field] = window[field]
        bias_rows[field] = bias[field]
    for index in range(nell):
        power_rows[index] = power[index]
    for bin in range(nrichness):
        profile_planes[bin] = profile_rows[bin*nell:]
        for index in range(nell):
            profile_rows[bin*nell+index] = profile[bin, index]

    # C writes one row per pair: first the ncluster*nbase cluster-major
    # (cluster,base) pairs, then the cluster upper triangle (0,0),(0,1),...
    # The temporary triangular array holds them until the copy below.
    # (C lines 291-304.)
    ncross = ncluster*nbase
    npair = ncross+ncluster*(ncluster+1)//2
    triangular = np.empty((npair, nell))
    output_rows = np.full(npair, None, dtype=object)
    for pair in range(npair):
        output_rows[pair] = triangular[pair]
    spectra_cluster_cov.limber_cluster_cov(nell, ell.reshape(-1), nnode, distance.reshape(-1), dchi.reshape(-1),
                                           nbase, nlens, base_rows, ncluster, window_rows,
                                           bias_rows, power_rows, profile_planes,
                                           richness.reshape(-1), output_rows)

    # Python receives explicit field axes, not the C triangular row map.
    # Copy both auto-spectrum triangles from the same integrated value.
    # pair walks the C rows in their written order: the first double loop
    # consumes the cross rows, the second the cluster upper triangle.
    # (C lines 306-330.)
    cross = np.empty((nell, ncluster, nbase))
    auto_spectra = np.empty((nell, ncluster, ncluster))
    pair = 0
    for field in range(ncluster):
        for other in range(nbase):
            for index in range(nell):
                cross[index, field, other] = output_rows[pair][index]
            pair += 1
    for field in range(ncluster):
        for other in range(field, ncluster):
            for index in range(nell):
                value = output_rows[pair][index]
                auto_spectra[index, field, other] = value
                auto_spectra[index, other, field] = value
            pair += 1
    # (C lines 331-334.)
    result = {}
    result["cluster_base"] = cross
    result["cluster_cluster"] = auto_spectra
    return result


# ---------------------------------------------------------------------------
# Keep the selection and mass rule explicit at the Python boundary.
#
# weight already contains the selected abundance and mass quadrature.
# Profiles are shared by every selection at a given state, so C can reuse
# them for single and pair moments without choosing a mass function or
# reading cluster globals. Outputs expose state and selection separately;
# only the temporary C row map combines them into a flat population index.
#
# With dn S_i = weight (dlnM dn/dlnM times one membership probability)
# and p(k) = (M/rho) u(k|M), moments_cluster_cov sums over mass nodes
#
#   density = sum dn S_i,  biased_density = sum dn S_i b,
#   J01(K) = sum dn S_i p(K),  J11(K) = sum dn S_i b p(K),
#   J02(K,Q) = sum dn S_i p(K) p(Q),
#   J03_KKQ = sum dn S_i p(K)^2 p(Q),  J03_KQQ = sum dn S_i p(K) p(Q)^2.
#
# Validation: ranks, positive counts, shared state and mass axes, finite
# values, weight >= 0. C collapses (state, selection, k or pair) over the
# OpenMP team and keeps each mass sum in increasing node order.
# ---------------------------------------------------------------------------
def covariance_cluster_moments(weight: np.ndarray, bias: np.ndarray, profile: np.ndarray) -> dict:
    """The selected abundances and mass moments J01, J11, J02, J03_KKQ, J03_KQQ, by moments_cluster_cov, on the
    [state, selection] axes (static in C).

    Translates: cosmolike/covariances/cluster_interface_cov.cpp#cosmolike_interface::covariance_cluster_moments
    (3ab49b0)

    Parameters (one length unit L):
        weight: [state, selection, mass], selected dn in L^-3.
        bias: [state, mass], linear halo bias.
        profile: [state, k, mass], (M/rho)*u(k|M) in L^3.
    Returns: a dict with density and biased_density [state, selection] in L^-3; J01, J11 [state, selection, k],
        dimensionless; J02, J03_KKQ, J03_KQQ [state, selection, kpair] in L^3, L^6, L^6, kpair in the order
        (0,0),(0,1),...,(1,1),... of k.
    """
    # The ranks (C lines 370-376).
    if weight.ndim != 3 \
            or bias.ndim != 2 \
            or profile.ndim != 3:
        log.spdlog_critical("{}: need weight[state,selection,mass], "
                            "bias[state,mass] and profile[state,k,mass]", "covariance_cluster_moments")
        raise SystemExit(1)
    # The sizes (C lines 377-380).
    na = weight.shape[0]  # independent radial states
    nselection = weight.shape[1]  # observed categories
    nmass = weight.shape[2]  # mass quadrature nodes
    nk = profile.shape[1]  # profiles per radial state

    # (C lines 382-393.)
    if na < 1 \
            or nselection < 1 \
            or nmass < 1 \
            or nk < 1 \
            or bias.shape[0] != na \
            or bias.shape[1] != nmass \
            or profile.shape[0] != na \
            or profile.shape[2] != nmass:
        log.spdlog_critical("{}: all counts must be positive; weight, "
                            "bias and profile must share their state and mass dimensions",
                            "covariance_cluster_moments")
        raise SystemExit(1)
    # (C lines 394-402.)
    for input in (weight, bias, profile):
        for entry in range(input.size):
            if not math.isfinite(input.reshape(-1)[entry]):
                log.spdlog_critical("{}: cluster moment inputs must be finite",
                                    "covariance_cluster_moments")
                raise SystemExit(1)
    # (C lines 403-409.)
    for entry in range(weight.size):
        if weight.reshape(-1)[entry] < 0.0:
            log.spdlog_critical("{}: selected mass weights must be nonnegative",
                                "covariance_cluster_moments")
            raise SystemExit(1)

    # Pointer maps retain the original mass rows without copying numerical
    # inputs. Their vectors own the maps until the synchronous C call ends.
    # One iteration of the state loop builds that state's plane views:
    # weight_planes[state][bin] and profile_planes[state][mode] are mass rows.
    # (C lines 411-432.)
    nrow = na*nselection  # flattened populations
    npair = nk*(nk+1)//2  # triangular k-pair count
    weight_rows = np.full(nrow, None, dtype=object)
    weight_planes = np.full(na, None, dtype=object)
    bias_rows = np.full(na, None, dtype=object)
    profile_rows = np.full(na*nk, None, dtype=object)
    profile_planes = np.full(na, None, dtype=object)
    for state in range(na):
        weight_planes[state] = weight_rows[state*nselection:]
        profile_planes[state] = profile_rows[state*nk:]
        bias_rows[state] = bias[state]
        for bin in range(nselection):
            weight_rows[state*nselection+bin] = weight[state, bin]
        for mode in range(nk):
            profile_rows[state*nk+mode] = profile[state, mode]

    # Named arrays keep the notebook API's physical axes without an
    # Armadillo allocation or a packed fourth numerical axis. C addresses
    # populations by the flat row = state*nselection+selection. In these
    # C-order arrays that row is exactly element (state,selection), so only
    # the row pointers below use the flat index.
    # (C lines 434-454.)
    density = np.empty((na, nselection))
    biased_density = np.empty((na, nselection))
    j01 = np.empty((na, nselection, nk))
    j11 = np.empty((na, nselection, nk))
    j02 = np.empty((na, nselection, npair))
    j03_kkq = np.empty((na, nselection, npair))
    j03_kqq = np.empty((na, nselection, npair))
    density_rows = [
        density.reshape(-1), biased_density.reshape(-1)
    ]
    singles = [j01, j11]
    pairs = [j02, j03_kkq, j03_kqq]
    single_rows = np.full(2*nrow, None, dtype=object)
    single_planes = [None]*2
    pair_rows = np.full(3*nrow, None, dtype=object)
    pair_planes = [None]*3

    # Only addresses are copied. The NumPy values remain in their owned
    # output arrays for the entire synchronous mass integration. Roles
    # follow moments_cluster_cov: single 0,1 = J01, J11; pair 0,1,2 = J02,
    # J03_KKQ, J03_KQQ. Each role's plane holds nrow population rows.
    # (C lines 456-471.)
    for role in range(3):
        pair_planes[role] = pair_rows[role*nrow:]
        if role < 2:
            single_planes[role] = single_rows[role*nrow:]
        for row in range(nrow):
            pair_rows[role*nrow+row] = pairs[role].reshape(-1)[row*npair:]
            if role < 2:
                single_rows[role*nrow+row] = singles[role].reshape(-1)[row*nk:]
    # (C lines 472-474.)
    moments_cluster_cov.moments_cluster_cov(na, nselection, nk, nmass, weight_planes,
                                            bias_rows, profile_planes, density_rows,
                                            single_planes, pair_planes)

    # (C lines 476-484.)
    result = {}
    result["density"] = density
    result["biased_density"] = biased_density
    result["J01"] = j01
    result["J11"] = j11
    result["J02"] = j02
    result["J03_KKQ"] = j03_kkq
    result["J03_KQQ"] = j03_kqq
    return result


# ---------------------------------------------------------------------------
# Read physical halo inputs on a caller-owned covariance mass rule.
#
# This is separate from the supplied-weight moment integrator: notebooks
# can inspect the abundance/profile samples or pass an independent model
# to that integrator. All state and shape guards precede lazy core reads,
# allocation and parallel work. The output arrays own their storage.
#
# At each scale factor and mass node, halo_samples_cluster_cov returns
#
#   weight[state,lambda,mass]  = dlnM (dn/dlnM) S_lambda(M,z),
#   bias[state,mass]           = linear halo bias b_h(M,a),
#   profile[state,k,mass]      = (M/rho_m) u_NFW(k|M,a),
#
# with the Tinker mass function, its initialized amplitude convention and
# the lognormal richness selection S_lambda of each richness bin.
# Validation: shapes and finite values; massless neutrinos, Omega_m > 0,
# Tinker 2010 mass function and NFW profiles; at least one richness bin,
# a lognormal mass-observable relation with positive scatter and pivots,
# selection_model 0 and hmf_alpha_mode 0 or 1; limits.a_min <= a < 1;
# k >= 0; lnm inside [ln halo_m[RANGE_MIN], ln halo_m[RANGE_MAX]], the
# halo.c mass range; dlnm > 0. halo_samples_cluster_cov warms the core
# readers it uses on the calling thread, then distributes (state, mass)
# and (state, k, mass) work over the OpenMP team.
# ---------------------------------------------------------------------------
def covariance_cluster_halo_samples(a: np.ndarray, k: np.ndarray, lnm: np.ndarray, dlnm: np.ndarray) -> dict:
    """The initialized halo and richness model sampled on the caller's nodes, by halo_samples_cluster_cov, after
    the checks of the one model it supports (static in C).

    Translates:
    cosmolike/covariances/cluster_interface_cov.cpp#cosmolike_interface::covariance_cluster_halo_samples (3ab49b0)

    Parameters:
        a: scale factors [state], dimensionless.
        k: core wavenumbers [state, k], in (c/H0)^-1.
        lnm: log masses [mass], ln(M/[Msun/h]).
        dlnm: positive quadrature measures [mass].
    Returns: a dict with weight [state, richness, mass] in (c/H0)^-3, bias [state, mass] dimensionless, and
        profile [state, k, mass] in (c/H0)^3. No redshift-bin selection or catalog normalization is included.
    """
    # The ranks and shapes (C lines 523-535).
    if a.ndim != 1 \
            or a.size < 1 \
            or k.ndim != 2 \
            or k.shape[0] != a.size \
            or k.shape[1] < 1 \
            or lnm.ndim != 1 \
            or lnm.size < 1 \
            or dlnm.ndim != 1 \
            or dlnm.size != lnm.size:
        log.spdlog_critical("{}: need nonempty a[state], k[state,k], lnm[mass], dlnm[mass]",
                            "covariance_cluster_halo_samples")
        raise SystemExit(1)
    # The initialized model (C lines 536-549).
    if structs.cosmology.Omega_nu != 0.0 \
            or structs.cosmology.Omega_m <= 0.0 \
            or structs.like.halo_model[0] != halo.HMF_TINKER_2010 \
            or structs.like.halo_model[3] != halo.HALO_PROFILE_NFW \
            or structs_cluster.cluster.richness_nbin < 1 \
            or structs_cluster.cluster.mor_model != structs_cluster.CLUSTER_MOR_LOGNORMAL \
            or structs_cluster.cluster.selection_model != structs_cluster.CLUSTER_SELECTION_NONE \
            or structs_cluster.cluster.mor[2] <= 0.0 \
            or structs_cluster.cluster.mor_pivot_mass <= 0.0 \
            or structs_cluster.cluster.mor_pivot_1pz <= 0.0:
        log.spdlog_critical("{}: initialize massless cosmology, NFW "
                            "halos, richness bins and a lognormal MOR with positive scatter and selection_model=0",
                            "covariance_cluster_halo_samples")
        raise SystemExit(1)
    # The amplitude mode (C lines 550-555).
    if structs_cluster.cluster.hmf_alpha_mode != structs_cluster.CLUSTER_HMF_ALPHA_FIXED \
            and structs_cluster.cluster.hmf_alpha_mode != structs_cluster.CLUSTER_HMF_ALPHA_NORMALIZED:
        log.spdlog_critical("{}: cluster hmf_alpha_mode must be 0 or 1",
                            "covariance_cluster_halo_samples")
        raise SystemExit(1)
    # (C lines 556-564.)
    for input in (a, k, lnm, dlnm):
        for entry in range(input.size):
            if not math.isfinite(input.reshape(-1)[entry]):
                log.spdlog_critical("{}: halo sample inputs must be finite",
                                    "covariance_cluster_halo_samples")
                raise SystemExit(1)
    # (C lines 565-572.)
    for state in range(a.size):
        if a.reshape(-1)[state] < structs.limits.a_min \
                or a.reshape(-1)[state] >= 1.0:
            log.spdlog_critical("{}: a must lie in [limits.a_min,1)",
                                "covariance_cluster_halo_samples")
            raise SystemExit(1)
    # (C lines 573-579.)
    for entry in range(k.size):
        if k.reshape(-1)[entry] < 0.0:
            log.spdlog_critical("{}: k must be nonnegative in core units",
                                "covariance_cluster_halo_samples")
            raise SystemExit(1)
    # (C lines 580-588.)
    for node in range(lnm.size):
        if lnm.reshape(-1)[node] < math.log(structs.limits.halo_m[structs.RANGE_MIN]) \
                or lnm.reshape(-1)[node] > math.log(structs.limits.halo_m[structs.RANGE_MAX]) \
                or dlnm.reshape(-1)[node] <= 0.0:
            log.spdlog_critical("{}: lnm must lie in the core sigma mass "
                                "range; dlnm must be > 0", "covariance_cluster_halo_samples")
            raise SystemExit(1)

    # The sizes, the outputs, and their row maps (C lines 590-602).
    na = a.size  # independent scale-factor states
    nk = k.shape[1]  # wavenumbers per state
    nmass = lnm.size  # mass quadrature nodes
    nrichness = structs_cluster.cluster.richness_nbin  # selection bins
    weight = np.empty((na, nrichness, nmass))  # dn S, (c/H0)^-3
    bias = np.empty((na, nmass))  # dimensionless linear halo bias
    profile = np.empty((na, nk, nmass))  # (M/rho_m)*u, (c/H0)^3
    k_rows = np.full(na, None, dtype=object)  # input row views
    weight_rows = np.full(na*nrichness, None, dtype=object)  # output mass rows
    weight_planes = np.full(na, None, dtype=object)  # state views of richness rows
    bias_rows = np.full(na, None, dtype=object)  # output bias mass rows
    profile_rows = np.full(na*nk, None, dtype=object)  # output profile mass rows
    profile_planes = np.full(na, None, dtype=object)  # state views of k rows

    # Numerical values stay in NumPy-owned contiguous arrays. Only these
    # small pointer maps translate their axes into C's row-pointer format.
    # One iteration fills every row address of one scale-factor state.
    # (C lines 604-618.)
    for state in range(na):
        k_rows[state] = k[state]
        weight_planes[state] = weight_rows[state*nrichness:]
        bias_rows[state] = bias[state]
        profile_planes[state] = profile_rows[state*nk:]
        for bin in range(nrichness):
            weight_rows[state*nrichness+bin] = weight[state, bin]
        for mode in range(nk):
            profile_rows[state*nk+mode] = profile[state, mode]
    # (C lines 619-621.)
    halo_cluster_cov.halo_samples_cluster_cov(na, a.reshape(-1), nk, k_rows, nmass,
                                              lnm.reshape(-1), dlnm.reshape(-1), weight_planes, bias_rows,
                                              profile_planes)

    # (C lines 623-627.)
    result = {}
    result["weight"] = weight
    result["bias"] = bias
    result["profile"] = profile
    return result


# ---------------------------------------------------------------------------
# Sample existing catalog tables directly into production-owned arrays.
#
# These loops only call the public C readers; the halo integrals and
# interpolation remain in the original C implementations. Every loop here
# is serial. ncl_richness, bcl_richness and pcm_1h_richness first call
# cluster_warmup(), which builds the lazy cluster tables on this thread,
# as the data-vector path does before its threaded loops. phi_cluster
# calls no warm-up: its first read builds the selection table on this
# same thread. A table that cluster_warmup skips (the one-halo table when
# cluster lensing is off) is likewise built by its first serial read.
# The readers return zero outside their tables: phi outside a bin's
# redshift support, abundance, bias and P1h outside the cluster a grid.
# Inputs are borrowed C-contiguous float64 vectors; outputs are owned.
#
# `cosmolike/covariances/cluster_interface_cov.cpp`, suspected bug 1: every reader below reports its
# errors under the name covariance_cluster_halo_samples.
# ---------------------------------------------------------------------------
def bind_production_catalog_cov(module: dict) -> None:
    """Register the four catalog readers phi_cluster, ncl_richness, bcl_richness and pcm_1h_richness, serial
    loops over the core's public C readers (static in C).

    Translates: cosmolike/covariances/cluster_interface_cov.cpp#cosmolike_interface::bind_production_catalog_cov
    (3ab49b0)

    Parameters: module, the submodule `covariance` (a dictionary), changed in place.
    Returns: nothing.
    """
    # <phi_i|z>: probability that a cluster at true redshift z is assigned
    # to cluster redshift bin i. z[node] must be finite and >= 0; the
    # output [node,zbin] is dimensionless. One iteration of the outer read
    # loop evaluates every redshift bin at one z node.
    # z noconvert() (C lines 648-676).
    def phi_cluster(z: np.ndarray) -> np.ndarray:
        """Redshift-selection probability [node,zbin] from core C tables."""
        if z.ndim != 1 \
                or z.size < 1 \
                or structs_cluster.cluster.zdist_nbin < 1:
            log.spdlog_critical("{}: initialize cluster bins and supply z[node]",
                                "covariance_cluster_halo_samples")
            raise SystemExit(1)
        result = np.empty((z.size, int(structs_cluster.cluster.zdist_nbin)))
        for node in range(z.size):
            if not math.isfinite(z.reshape(-1)[node]) \
                    or z.reshape(-1)[node] < 0.0:
                log.spdlog_critical("{}: cluster redshifts must be finite and >=0",
                                    "covariance_cluster_halo_samples")
                raise SystemExit(1)
        for node in range(z.size):
            for bin in range(structs_cluster.cluster.zdist_nbin):
                result[node, bin] = redshift_spline_cluster.phi_cluster(z.reshape(-1)[node], bin)
        return result

    module["phi_cluster"] = phi_cluster

    # Abundance and bias share the same (a,richness) table axes. The flag
    # selects which public C reader fills the output, without mixing them.
    # The loop registers two Python functions; each lambda keeps its own
    # copy of the flag. ncl_richness returns the selected comoving abundance
    # n_lambda(a) in (c/H0)^-3, bcl_richness the dimensionless selected bias
    # b_lambda(a), both [node,richness] for a[node] inside (0,1).
    # The lambda's capture [bias] is the argument of a factory, so that each function keeps its own flag.
    # a noconvert() (C lines 678-715).
    for bias in (False, True):
        name = "bcl_richness" if bias else "ncl_richness"

        def capture(bias: bool):
            def richness_reader(a: np.ndarray) -> np.ndarray:
                """Cached selected abundance or bias [a,richness] from core C readers."""
                if a.ndim != 1 \
                        or a.size < 1 \
                        or structs_cluster.cluster.richness_nbin < 1:
                    log.spdlog_critical("{}: initialize richness bins and supply a[node]",
                                        "covariance_cluster_halo_samples")
                    raise SystemExit(1)
                for node in range(a.size):
                    if not math.isfinite(a.reshape(-1)[node]) \
                            or a.reshape(-1)[node] <= 0.0 \
                            or a.reshape(-1)[node] >= 1.0:
                        log.spdlog_critical("{}: cluster scale factors must lie in (0,1)",
                                            "covariance_cluster_halo_samples")
                        raise SystemExit(1)
                result = np.empty((a.size, int(structs_cluster.cluster.richness_nbin)))
                halo_cluster.cluster_warmup()
                for node in range(a.size):
                    for bin in range(structs_cluster.cluster.richness_nbin):
                        result[node, bin] = halo_cluster.bcl_richness(a.reshape(-1)[node], bin) \
                            if bias \
                            else halo_cluster.ncl_richness(a.reshape(-1)[node], bin)
                return result
            return richness_reader

        module[name] = capture(bias)

    # P_cm^1h(k,a): the one-halo cluster-matter power of each richness bin,
    # the selected halos' own mass profile averaged within the bin, in
    # (c/H0)^3. k[nk] > 0 in (c/H0)^-1 and a[na] inside (0,1); the output
    # is [k,a,richness]. The three read loops visit every combination once.
    # k, a noconvert() (C lines 717-762).
    def pcm_1h_richness(k: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Selected one-halo power [k,a,richness], in (c/H0)^3."""
        if k.ndim != 1 \
                or a.ndim != 1 \
                or k.size < 1 \
                or a.size < 1 \
                or structs_cluster.cluster.richness_nbin < 1:
            log.spdlog_critical("{}: initialize richness bins and supply k,a vectors",
                                "covariance_cluster_halo_samples")
            raise SystemExit(1)
        for mode in range(k.size):
            if not math.isfinite(k.reshape(-1)[mode]) \
                    or k.reshape(-1)[mode] <= 0.0:
                log.spdlog_critical("{}: cluster profile wavenumbers must be >0",
                                    "covariance_cluster_halo_samples")
                raise SystemExit(1)
        for node in range(a.size):
            if not math.isfinite(a.reshape(-1)[node]) \
                    or a.reshape(-1)[node] <= 0.0 \
                    or a.reshape(-1)[node] >= 1.0:
                log.spdlog_critical("{}: cluster scale factors must lie in (0,1)",
                                    "covariance_cluster_halo_samples")
                raise SystemExit(1)
        result = np.empty((k.size, a.size,
                           int(structs_cluster.cluster.richness_nbin)))
        halo_cluster.cluster_warmup()
        for mode in range(k.size):
            for node in range(a.size):
                for bin in range(structs_cluster.cluster.richness_nbin):
                    result[mode, node, bin] = \
                        halo_cluster.pcm_1h_richness(k.reshape(-1)[mode], a.reshape(-1)[node], bin)
        return result

    module["pcm_1h_richness"] = pcm_1h_richness


# Add the cluster bindings to the production submodule parent.covariance.
# That submodule must already exist: bind_covariance_production, called
# through bind_covariance, creates it, so a project interface calls
# bind_covariance before bind_covariance_cluster. Without it, the
# attribute lookup below raises AttributeError during module import.
def bind_production_cluster_cov(parent: dict) -> None:
    """Register the catalog readers and the five cluster bindings, with their docstrings and defaults, on the
    production submodule parent.covariance.

    Translates: cosmolike/covariances/cluster_interface_cov.cpp#cosmolike_interface::bind_production_cluster_cov
    (3ab49b0)

    Parameters: parent, the project's module (a dictionary); its submodule "covariance" is changed in place.
    Returns: nothing.
    """
    # parent.attr("covariance"): a missing submodule raises KeyError here, where pybind11 raises AttributeError
    # (C lines 772-773).
    module = parent["covariance"]
    bind_production_catalog_cov(module)

    # covariance_cluster_halo_samples; every array noconvert() (C lines 774-796).
    def covariance_cluster_halo_samples(a: np.ndarray, k: np.ndarray, lnm: np.ndarray, dlnm: np.ndarray) -> dict:
        """Sample the initialized halo/richness model on covariance nodes.

Arguments (contiguous float64):
    a: [state], limits.a_min <= a < 1.
    k: [state,k], nonnegative wavenumbers in inverse c/H0.
    lnm: [mass], ln(M/[Msun/h]) inside the core sigma mass range.
    dlnm: [mass], positive quadrature weights for dlnM.
Returns:
    Owned weight[state,richness,mass], selected dn in (c/H0)^-3;
    bias[state,mass], dimensionless linear halo bias;
    profile[state,k,mass], (M/rho_m)*u_NFW in (c/H0)^3.
    Pass these arrays to covariance_cluster_moments for mass integration.
Scope:
    Requires initialized massless cosmology, NFW, lognormal richness
    selection and selection_model=0. The HMF amplitude follows the
    initialized cluster hmf_alpha_mode. No redshift-bin selection, low-mass
    completion, catalog normalization or environmental response is added.
    Core reader tables are warmed serially; model settings are not changed.
"""
        return cluster_interface_cov.covariance_cluster_halo_samples(a, k, lnm, dlnm)

    module["covariance_cluster_halo_samples"] = covariance_cluster_halo_samples

    # covariance_cluster_moments; every array noconvert() (C lines 798-826).
    def covariance_cluster_moments(weight: np.ndarray, bias: np.ndarray, profile: np.ndarray) -> dict:
        """Integrate selected halo moments with supplied mass quadrature.

Arguments (float64; one consistent length unit L):
    weight: [state,selection,mass], dlnM*(dn/dlnM)*S_i, in L^-3.
        S_i is the membership probability, included ONCE, even for a
        same-halo correlation with multiple cluster legs. Weight >= 0.
    bias: [state,mass], finite linear halo bias, dimensionless.
    profile: [state,k,mass], finite (M/rho)*u(k|M), in L^3.
Returns:
    density[state,selection]: n_i; biased_density[state,selection]:
        integral dn S_i b. Both have units L^-3.
    J01[state,selection,k] and J11[state,selection,k], dimensionless.
    J02[state,selection,kpair], J03_KKQ[state,selection,kpair] and
        J03_KQQ[state,selection,kpair], with units L^3,L^6,L^6.
        Each named array owns its values. Pair order is the k-grid's
        upper triangle: (0,0),(0,1),...,(1,1),... .
    J_beta_mu = integral dn S_i b_beta product(profile), b_0=1, b_1=b.
Scope:
    These are unnormalized ingredients, not a covariance. No mass function,
    low-mass completion, survey mask, shot noise or catalog normalization is
    chosen. The fixed-selection interpretation requires S_i not to respond
    to the background overdensity; an environmental derivative is separate.
    Distinct exclusive observed categories share no same-halo term, even
    when their true-mass distributions overlap. Their different-halo and
    super-sample correlations must still be computed.
"""
        return cluster_interface_cov.covariance_cluster_moments(weight, bias, profile)

    module["covariance_cluster_moments"] = covariance_cluster_moments

    # covariance_cluster_spectra; every array noconvert() (C lines 828-857).
    def covariance_cluster_spectra(ell: np.ndarray, distance: np.ndarray, dchi: np.ndarray, base: np.ndarray,
                                   window: np.ndarray, bias: np.ndarray, power: np.ndarray, profile: np.ndarray,
                                   richness: np.ndarray, nlens: int) -> dict:
        """Project every cluster-galaxy, cluster-source and cluster pair.

Arguments (contiguous float64, except richness as int32):
    ell: [nell], multipoles >= 2.
    distance, dchi: [nnode], positive transverse distances/radial weights.
    base: [nbase,nnode], biased galaxy windows followed by lensing windows.
    window, bias: [ncluster,nnode], normalized q_c and selected bias b_c.
    power: [nell,nnode], nonlinear matter P at k=(ell+1/2)/f_K.
    profile: [nrichness,nell,nnode], selected P_cm^1h on the same grid.
    richness: [ncluster], index of each category's selected profile.
    nlens: number of leading galaxy fields in base, from 0 to nbase.
Units:
    One length unit L for distance/dchi; windows L^-1; power/profile L^3.
    Bias and the returned angular spectra are dimensionless.
Returns:
    Owned arrays cluster_base[nell,ncluster,nbase] and
    cluster_cluster[nell,ncluster,ncluster], the latter exactly symmetric.
Model:
    cc and cg use biased nonlinear matter power. Only cluster lensing
    adds the selected halo's own mass profile. Source spectra include the
    core harmonic spin factor. No noise, IA, magnification, RSD, non-Limber
    correction or estimator transform is included. No global state changes.
    Validate field positivity with catalog noise before Gaussian assembly.
"""
        return cluster_interface_cov.covariance_cluster_spectra(ell, distance, dchi, base, window, bias, power,
                                                                profile, richness, nlens)

    module["covariance_cluster_spectra"] = covariance_cluster_spectra

    # The non-Limber correction has no large input: its only array, a_edges,
    # is a short vector copied into the Armadillo argument of the notebook
    # wrapper, which builds the radial snapshot and calls the C routine.
    # a_edges noconvert(); the docstring is the macro CLUSTER_NONLIMBER_DOC of cluster_wrapper_cov.hpp
    # (C lines 859-884).
    def covariance_cluster_nonlimber(a_edges: np.ndarray, nquad: int, nwindow: int, include_rsd: bool,
                                     nonlimber_lmax: int, nonlimber_nchi: int = 4097,
                                     nonlimber_chi_min: float = 1.0e-6) -> dict:
        if a_edges.ndim != 1:
            log.spdlog_critical("{}: a_edges must be a vector",
                                "covariance_cluster_nonlimber")
            raise SystemExit(1)
        # arma::Col<double> edges(a_edges.data(), size): a copy of the vector.
        edges = np.array(a_edges.reshape(-1)[:int(a_edges.size)], dtype=np.float64)
        return cluster_wrapper_cov.covariance_cluster_nonlimber_cpp(edges, nquad, nwindow,
                                                                    include_rsd, nonlimber_lmax, nonlimber_nchi,
                                                                    nonlimber_chi_min)

    covariance_cluster_nonlimber.__doc__ = cluster_wrapper_cov.CLUSTER_NONLIMBER_DOC
    module["covariance_cluster_nonlimber"] = covariance_cluster_nonlimber

    # covariance_counts_shell; distance, density, derivative noconvert() (C lines 886-909).
    def covariance_counts_shell(distance: np.ndarray, density: np.ndarray, derivative: np.ndarray,
                                area_sr: float) -> dict:
        """Convert selected abundances into count densities and responses.

Arguments:
    distance: float64 [nnode], positive f_K in one chosen length unit L.
    density: float64 [ncount,nnode], selected abundance in L^-3,
        including richness probability, completeness and redshift selection.
    derivative: same shape, d(density)/d(delta_b), in L^-3. For a fixed
        selection this is the selected, bias-weighted halo abundance.
    area_sr: angular area, in steradians, inside (0,4*pi].
Returns:
    Dict with owned shell_density and shell_response arrays, both
    [ncount,nnode] in L^-1. Neither contains radial quadrature weights.
    Integrating shell_density over dchi gives the expected counts.
    Use shell_response with the same background kernel and two-point
    responses to assemble count-count and count-two-point SSC.
Scope:
    No mass-selection model, Poisson noise, non-SSC cross term or radial
    integration is added. No global interface state is changed.
"""
        return cluster_interface_cov.covariance_counts_shell(distance, density, derivative, area_sr)

    module["covariance_counts_shell"] = covariance_counts_shell
