"""The production bindings of the individual covariance components: sixteen Python functions, each a thin
check-and-call around one C routine of the covariance module (or a core power reader), registered on the submodule
`module.covariance`.

Translates cosmolike/covariances/components_interface_cov.cpp (cocoa-cosmolike-core, 3ab49b0), namespace
cosmolike_interface; bind_production_components_cov is declared in production_interface_cov.hpp. A `cov_array`
(`py::array_t<double, c_style>`) is a C-contiguous float64 NumPy array, a `cov_int_array` an int32 one; `size()`,
`ndim()`, `shape(i)` are `.size`, `.ndim`, `.shape[i]`; `data()` is the flat storage (`.reshape(-1)`, a view of a
C-contiguous array); `data(row, 0)` and `mutable_data(row, 0)` are the row view `values[row]`; a std::vector of row
pointers is a list of row views, its `.data()` the list itself. A new `cov_array(shape)` is uninitialized
(`np.empty`). spdlog's `critical` is `log.spdlog_critical`, `exit(1)` is `raise SystemExit(1)`.

A pybind11 module is a dictionary of the names it exposes: `module.def(name, &f, doc, py::arg...)` becomes a
nested function of that name, with the binding's docstring and defaults, stored as `module[name]`, calling the
bound function through its module. The bound functions here have the Python names themselves, so a nested function
calls them through this module, imported by its own name (`components_interface_cov.covariance_power`).
pybind11's `.noconvert()` (refuse a converted copy) is kept as a comment.
"""

import math

import numpy as np

from pycosmolike.legacy import accel, gsl, log
from pycosmolike.legacy.cosmolike import basics, cosmo3D, halo, structs
from pycosmolike.legacy.cosmolike.covariances import (
    components_interface_cov,
    gaussian_cov,
    halo_cov,
    mask_cov,
    non_gaussian_cov,
    operators_cov,
    perturbation_cov,
    spectra_cov,
    ssc_cov,
)


# ---------------------------------------------------------------------------
# Production bindings to the individual covariance components.
#
# NumPy owns all arrays. A C-style array has adjacent elements within each
# row, so its rows can be passed directly to the existing C components.
# The small pointer vectors below describe those rows; they copy no data.
#
# Inputs are borrowed: every array argument is registered with noconvert(),
# so pybind11 accepts only C-contiguous float64 (cov_array) or int32
# (cov_int_array) arrays and never makes a converted copy. C reads them
# and never writes to them. Each output is a cov_array allocated in its
# binding and owned by Python once returned.
#
# Units are the core ones: distances in c/H0, wavenumbers in (c/H0)^-1,
# power in (c/H0)^3, angles in radians and areas in steradians.
#
# Threads: these conversions open no OpenMP region and call no BLAS
# routine. Each C component distributes its own loop over the OpenMP
# team. Only covariance_halo_moments and covariance_power read core state
# that is initialized on first use (lazy halo tables; the Pdelta run-mode
# latch). Their C routines initialize it serially before any worker reads
# it, and the vector power path is serial throughout.
# ---------------------------------------------------------------------------
# using cov_array = py::array_t<double, py::array::c_style> (C line 54): a C-contiguous float64 array.
# using cov_int_array = py::array_t<int, py::array::c_style> (C line 55): a C-contiguous int32 array.
cov_array = np.ndarray
cov_int_array = np.ndarray


# Reject NaN and infinity anywhere in an array. C arithmetic would carry
# them silently into every covariance entry that reads the value.
def finite_cov(values: np.ndarray, name: str) -> None:
    """Stop if any element is NaN or infinite.

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::finite_cov (3ab49b0)

    Parameters: values, the array; name, its name in the message.
    Returns: nothing.
    """
    # size() multiplies the array dimensions; do it once before the scan.
    # (C lines 61-63.)
    count = values.size  # number of elements to check
    data = values.reshape(-1)  # borrowed contiguous array storage

    if accel.USE_NUMBA:  # the Numba kernels of the scan below (accel.py); a large array in one chunk per thread
        if not (_finite_cov_chunks_nb(data, accel.threads()) if count >= FINITE_COV_PARALLEL_MIN
                else _finite_cov_nb(data)):
            log.spdlog_critical("{}: {} must be finite", "finite_cov", name)
            raise SystemExit(1)
        return

    # The scan (C lines 65-70).
    for index in range(count):
        if not math.isfinite(data[index]):
            log.spdlog_critical("{}: {} must be finite", "finite_cov", name)
            raise SystemExit(1)


@accel.njit
def _finite_cov_nb(data):
    """Numba kernel of finite_cov's scan: True when every element of the flat array is finite.

    Parameters: data [count], the values. Returns: True if none is NaN or infinite.
    """
    for index in range(data.shape[0]):
        if not math.isfinite(data[index]):
            return False
    return True


FINITE_COV_PARALLEL_MIN = 1 << 16  # arrays of this many elements or more are scanned in chunks, one per thread


@accel.njit_parallel
def _finite_cov_chunks_nb(data, nchunk):
    """Parallel Numba kernel of finite_cov's scan for a large array: nchunk contiguous chunks spread over the
    threads (accel.threads), each counting its elements that are not finite (an integer count, with no exit inside
    the chunk, so the compiler can vectorize the scan); the answer does not depend on the number of threads.

    Parameters: data [count], the values; nchunk. Returns: True if none is NaN or infinite.
    """
    n = data.shape[0]
    bad = np.zeros(nchunk, dtype=np.int64)
    for chunk in accel.prange(nchunk):
        count = 0
        for index in range(chunk*n//nchunk, (chunk+1)*n//nchunk):
            if not math.isfinite(data[index]):
                count += 1
        bad[chunk] = count
    for chunk in range(nchunk):
        if bad[chunk] != 0:
            return False
    return True


# A nonempty, finite 1D input.
def vector_cov(values: np.ndarray, name: str) -> None:
    """A nonempty, finite 1D array, or stop.

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::vector_cov (3ab49b0)

    Parameters: values, the array; name, its name in the message.
    Returns: nothing.
    """
    # (C lines 76-81.)
    if (values.ndim != 1
            or values.size < 1):
        log.spdlog_critical("{}: {} must be a nonempty 1D array", "vector_cov", name)
        raise SystemExit(1)
    finite_cov(values, name)


# A finite 2D input with at least one row and one column.
def matrix_cov(values: np.ndarray, name: str) -> None:
    """A finite 2D array with at least one row and one column, or stop.

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::matrix_cov (3ab49b0)

    Parameters: values, the array; name, its name in the message.
    Returns: nothing.
    """
    # (C lines 87-93.)
    if (values.ndim != 2
            or values.shape[0] < 1
            or values.shape[1] < 1):
        log.spdlog_critical("{}: {} must be a nonempty 2D array", "matrix_cov", name)
        raise SystemExit(1)
    finite_cov(values, name)


# Collect the address of each row of a C-contiguous 2D array for C
# routines that take row pointers (const double* const*). The vector owns
# only the addresses; the values stay in the NumPy array, which outlives
# the synchronous C call. output_rows_cov does the same for an output.
def input_rows_cov(values: np.ndarray) -> list:
    """The rows of a C-contiguous 2D array, as views, for C routines taking `const double* const*`.

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::input_rows_cov (3ab49b0)

    Parameters: values, the 2D array.
    Returns: a list of its row views; no values are copied.
    """
    # (C lines 102-106.)
    rows = [None]*values.shape[0]
    for row in range(values.shape[0]):
        rows[row] = values[row]
    return rows


def output_rows_cov(values: np.ndarray) -> list:
    """The rows of a C-contiguous 2D output array, as writable views.

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::output_rows_cov (3ab49b0)

    Parameters: values, the 2D array.
    Returns: a list of its row views.
    """
    # (C lines 111-115.)
    rows = [None]*values.shape[0]
    for row in range(values.shape[0]):
        rows[row] = values[row]
    return rows


# GSL tabulates the Gauss-Legendre nodes for these sizes; the C kernels
# accept no other rule, so reject the rest before calling them.
def quadrature_cov(nquad: int) -> None:
    """Accept only the Gauss-Legendre sizes that GSL tabulates (64, 96, 128, 256, ..., 8192), or stop.

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::quadrature_cov (3ab49b0)

    Parameters: nquad, the rule size.
    Returns: nothing.
    """
    # (C lines 122-133.)
    if (nquad != 64
            and nquad != 96
            and nquad != 128
            and nquad != 256
            and nquad != 512
            and nquad != 1024
            and nquad != 2048
            and nquad != 4096
            and nquad != 8192):
        log.spdlog_critical("{}: unsupported quadrature rule", "quadrature_cov")
        raise SystemExit(1)


# Angular-bin edges in radians: at least two finite values, inside
# [0,pi] (the possible separations on the sphere), strictly increasing.
def angles_cov(edges: np.ndarray) -> None:
    """At least two finite angle edges inside [0, pi], strictly increasing, or stop.

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::angles_cov (3ab49b0)

    Parameters: edges, the angular-bin edges in radians.
    Returns: nothing.
    """
    # The count and the range (C lines 140-146).
    vector_cov(edges, "edges_rad")
    if (edges.size < 2
            or edges.reshape(-1)[0] < 0.0
            or edges.reshape(-1)[edges.size-1] > math.pi):
        log.spdlog_critical("{}: need at least two angle edges inside [0,pi]", "angles_cov")
        raise SystemExit(1)
    # Strictly increasing (C lines 147-152).
    for edge in range(1, edges.size):
        if edges.reshape(-1)[edge] <= edges.reshape(-1)[edge-1]:
            log.spdlog_critical("{}: angle edges must increase strictly", "angles_cov")
            raise SystemExit(1)


# Supply the same precomputed GSL rule to Python-prepared integrals as to
# the C radial, mass and angular kernels. Row 0 contains nodes on [-1,1];
# row 1 contains positive weights for integration over that interval.
# Python maps these onto its physical panels without generating another
# rule: on [lo,hi] a node x becomes (lo+hi)/2 + (hi-lo)/2 x and a weight w
# becomes w (hi-lo)/2. The supported sizes all have at least 64 nodes.
# NumPy owns the output [2,nquad], so releasing GSL's descriptor cannot
# invalidate the returned data. Only nquad is validated; the GSL calls
# are serial and read no cosmology state.
def covariance_integration_rule(nquad: int) -> np.ndarray:
    """The nquad-point Gauss-Legendre nodes (row 0) and weights (row 1) on [-1, 1], the rule the C kernels use.

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_integration_rule
    (3ab49b0)

    Parameters: nquad, a supported GSL rule size.
    Returns: the array [2, nquad].
    """
    # The size, the output, the rule (C lines 168-170).
    quadrature_cov(nquad)
    output = np.empty((2, nquad))
    rule = basics.malloc_gslint_glfixed(nquad)

    # Copy each node and its matching weight before releasing the rule.
    # (C lines 172-176); GSL writes the node and the weight through pointers into output.
    for node in range(nquad):
        _, output[0, node], output[1, node] = gsl.gsl_integration_glfixed_point(
            -1.0, 1.0, node, output[0, node], output[1, node], rule)

    # (C lines 178-179.)
    gsl.gsl_integration_glfixed_table_free(rule)
    return output


# ---------------------------------------------------------------------------
# Project supplied rows through a shared weighted sum.
#
# Every output is sum_node left[i,node]*weight[node]*right[j,node].
# For Gaussian covariance the nodes are multipoles. For density SSC they
# can instead be radial shells. In the latter case, using the same
# responses on both sides and positive weights preserves nonnegative
# variance. The caller can request a rectangular matrix subblock without
# changing the summation order. All parallel work remains in the C code.
#
# Arrays: left[nleft,nnode], right[nright,nnode] and weight[nnode] in,
# output[nleft,nright] out; the units are those of the caller's rows.
# Validation: both matrices and the weights are finite and nonempty, and
# share the node count. gaussian_project_cov first forms the weighted
# left rows in the scratch array (allocated here, discarded at return),
# then one ordered dot product per entry. A standalone call distributes
# output tiles over the OpenMP team; no core table is read.
# ---------------------------------------------------------------------------
def covariance_project(left: np.ndarray, right: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """out[i, j] = sum_node left[i, node]*weight[node]*right[j, node], by gaussian_project_cov.

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_project (3ab49b0)

    Parameters:
        left: [nleft, nnode], the left response or operator rows.
        right: [nright, nnode], the right rows.
        weight: [nnode], the common integration weights.
    Returns: the array [nleft, nright].
    """
    # The checks (C lines 206-214).
    matrix_cov(left, "left")
    matrix_cov(right, "right")
    vector_cov(weight, "weight")
    if (left.shape[1] != weight.size
            or right.shape[1] != weight.size):
        log.spdlog_critical("{}: left/right columns must match weight length",
                            "covariance_project")
        raise SystemExit(1)

    # The scratch, the output, their rows (C lines 216-221).
    scratch = np.empty((left.shape[0], weight.size))
    output = np.empty((left.shape[0], right.shape[0]))
    left_rows = input_rows_cov(left)
    right_rows = input_rows_cov(right)
    scratch_rows = output_rows_cov(scratch)
    output_rows = output_rows_cov(output)

    # (C lines 223-226.)
    gaussian_cov.gaussian_project_cov(left.shape[0], right.shape[0], weight.size,
                                      left_rows, right_rows, weight,
                                      scratch_rows, output_rows)
    return output


# ---------------------------------------------------------------------------
# Gaussian covariance of two spectra C_AB and C_CD at each integer ell.
#
# The four rows are the AC, BD, AD and BC pairings of an AB-by-CD block.
# Noise is supplied separately so real-space calculations can replace the
# pure noise product by the analytic number of available galaxy pairs.
# For ell = ell_min, ..., ell_min+nell-1 the output is
#
#   G(ell) = [(C_AC+N_AC)(C_BD+N_BD) + (C_AD+N_AD)(C_BC+N_BC)]
#            / [(2 ell+1) fsky],
#
# with the pure noise products N*N omitted unless include_noise_noise.
# Arrays: cross_spectra[4,nell] signal spectra, cross_noise[4] white
# noise 1/n or sigma_component^2/n with n per steradian (zero unless the
# two catalogs coincide), output G[nell]. Validation: finite inputs, four
# rows, ell_min >= 0 and 0 < fsky <= 1. gaussian_wick_cov distributes
# the multipoles over the OpenMP team; it reads no global state.
# ---------------------------------------------------------------------------
def covariance_gaussian_wick(cross_spectra: np.ndarray, cross_noise: np.ndarray, ell_min: int, fsky: float,
                             include_noise_noise: bool) -> np.ndarray:
    """G(ell) of gaussian_wick_cov at nell consecutive multipoles from ell_min.

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_gaussian_wick
    (3ab49b0)

    Parameters:
        cross_spectra: [4, nell], the AC, BD, AD, BC signal only.
        cross_noise: [4], the matching white-noise powers.
        ell_min: the first consecutive integer multipole.
        fsky: survey area / (4*pi).
        include_noise_noise: retain the pure noise product.
    Returns: the array [nell].
    """
    # The checks (C lines 255-266).
    matrix_cov(cross_spectra, "cross_spectra")
    vector_cov(cross_noise, "cross_noise")
    if (cross_spectra.shape[0] != 4
            or cross_noise.size != 4
            or ell_min < 0
            or not math.isfinite(fsky)
            or fsky <= 0.0
            or fsky > 1.0):
        log.spdlog_critical("{}: need four pairings, ell_min>=0 and 0<fsky<=1",
                            "covariance_gaussian_wick")
        raise SystemExit(1)

    # The call; the bool passes as int (C lines 268-272).
    rows = input_rows_cov(cross_spectra)
    output = np.empty(cross_spectra.shape[1])
    gaussian_cov.gaussian_wick_cov(ell_min, output.size, fsky, rows,
                                   cross_noise, int(include_noise_noise), output)
    return output


# ---------------------------------------------------------------------------
# Full-sky operators K[probe,bin,ell] that turn a harmonic spectrum into
# an angular-bin average: X_bin = sum_ell K[probe,bin,ell] C_ell.
#
# Build all four estimator operators together. The flattened C row order
# is probe*nbin+bin; reshape on return without copying the owned data.
# Probes are xi+, xi-, gamma_t and w (0..3), and each row already holds
# the (2 ell+1)/(4 pi) factor and the area average over its bin. The
# output [4,nbin,ell_max+1] is dimensionless and covers ell = 0..ell_max;
# spin rows are zero below ell=2. The shear rows act on unit-normalized
# observed-shear spectra; operators_cov.c gives the factor that converts
# each source leg of a core-convention spectrum. Validation:
# edges_rad[nbin+1] finite, strictly increasing inside [0,pi]; tabulated
# nquad; ell_max >= 2.
# realspace_operator_cov gives each OpenMP worker one (probe,bin) row;
# it reads no cosmology, so the result can be kept across cosmologies.
# ---------------------------------------------------------------------------
def covariance_realspace_operator(edges_rad: np.ndarray, ell_max: int, nquad: int) -> np.ndarray:
    """The bin-averaged full-sky operators of xi+, xi-, gamma_t, w: C fills [4*nbin, ell_max+1] rows, reshaped on
    return to [4, nbin, ell_max+1].

    Translates:
    cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_realspace_operator (3ab49b0)

    Parameters:
        edges_rad: the angular-bin boundaries in radians.
        ell_max: the last integer multipole, inclusive.
        nquad: the integration nodes per angular bin.
    Returns: the array [4, nbin, ell_max+1].
    """
    # The checks (C lines 298-304).
    angles_cov(edges_rad)
    quadrature_cov(nquad)
    if ell_max < 2:
        log.spdlog_critical("{}: ell_max must be at least 2",
                            "covariance_realspace_operator")
        raise SystemExit(1)
    # The call, then the in-place reshape (py::array::resize) (C lines 305-310).
    nbin = edges_rad.size-1
    output = np.empty((4*nbin, ell_max+1))
    rows = output_rows_cov(output)
    operators_cov.realspace_operator_cov(nbin, edges_rad, ell_max, nquad, rows)
    output.shape = (4, nbin, ell_max+1)
    return output


# ---------------------------------------------------------------------------
# Mode-weighted Fourier band operators on a consecutive integer ell grid.
#
# Each ell carries 2 ell+1 independent modes, so a band average weights
# it by (2 ell+1)/N_band, where N_band = sum over the band of (2 ell+1).
# Arrays: first[nband] and last[nband], int32 inclusive absolute
# multipoles; output [nband,nell] dimensionless, column j at ell_min+j,
# zero outside each band. Validation: equal nonempty 1D bounds, ell_min
# >= 0, nell >= 1 and every band inside the grid. bandpower_operator_cov
# gives each OpenMP worker one band; no cosmology state is read.
# ---------------------------------------------------------------------------
def covariance_bandpower_operator(first: np.ndarray, last: np.ndarray, ell_min: int, nell: int) -> np.ndarray:
    """The band weights (2 ell+1)/N_band inside each inclusive band [first, last], zero elsewhere.

    Translates:
    cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_bandpower_operator (3ab49b0)

    Parameters:
        first: int [nband], the inclusive lower multipole of each band.
        last: int [nband], the inclusive upper multipole.
        ell_min: the first multipole of the shared output grid.
        nell: the number of consecutive output multipoles.
    Returns: the array [nband, nell].
    """
    # The checks (C lines 331-340).
    if (first.ndim != 1
            or last.ndim != 1
            or first.size < 1
            or first.size != last.size
            or ell_min < 0
            or nell < 1):
        log.spdlog_critical("{}: need equal 1D band bounds and a valid ell grid",
                            "covariance_bandpower_operator")
        raise SystemExit(1)

    # Each band must be nonempty and lie on the supplied grid, whose last
    # multipole is ell_min+nell-1; the C routine would stop otherwise.
    # (C lines 342-352.)
    for band in range(first.size):
        if (first[band] < ell_min
                or last[band] < first[band]
                or last[band] >= ell_min+nell):
            log.spdlog_critical("{}: band bounds must lie inside the ell grid",
                                "covariance_bandpower_operator")
            raise SystemExit(1)

    # (C lines 354-358.)
    output = np.empty((first.size, nell))
    rows = output_rows_cov(output)
    operators_cov.bandpower_operator_cov(first.size, ell_min, nell, first,
                                         last, rows)
    return output


# ---------------------------------------------------------------------------
# Pure shot/shape-noise covariance of two estimators in one angular bin.
#
# For w_AB and w_CD the noise pairings give
#   (delta_AC delta_BD + delta_AD delta_BC) N_A N_B / pair_area,
# where delta compares catalog IDs and N = 1/n or sigma_component^2/n,
# with n per steradian. gamma_t keeps only the direct pairing; xi+ and
# xi- double the w expression; different estimators give zero.
# Inputs: two probe IDs (0 xi+, 1 xi-, 2 gamma_t, 3 w), fields[4] int32
# catalog IDs A,B,C,D (one unique ID per catalog across lenses and
# sources), noise_ab[2] = N_A, N_B, and the ordered-pair area in sr^2.
# Validation: probe IDs in 0..3, four nonnegative IDs, two finite
# nonnegative noise powers, finite positive pair area. The scalar result
# comes from gaussian_noise_pair_cov; there is no threading or state.
# ---------------------------------------------------------------------------
def covariance_noise_pair(probe_left: int, probe_right: int, fields: np.ndarray, noise_ab: np.ndarray,
                          pair_area_sr2: float) -> float:
    """The pure real-space pair-count noise of two estimators in one angular bin (gaussian_noise_pair_cov).

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_noise_pair
    (3ab49b0)

    Parameters:
        probe_left: xi+, xi-, gamma_t, w as 0, 1, 2, 3.
        probe_right: the right estimator in the same convention.
        fields: int [4], the A, B, C, D global catalog indices.
        noise_ab: [2], the powers of catalogs A and B.
        pair_area_sr2: the ordered-pair area within the angular bin.
    Returns: the dimensionless covariance entry.
    """
    # The checks (C lines 384-409).
    vector_cov(noise_ab, "noise_ab")
    if (fields.ndim != 1
            or fields.size != 4
            or noise_ab.size != 2
            or probe_left < 0
            or probe_left > 3
            or probe_right < 0
            or probe_right > 3
            or not math.isfinite(pair_area_sr2)
            or pair_area_sr2 <= 0.0):
        log.spdlog_critical("{}: invalid estimator, catalog or pair-area input",
                            "covariance_noise_pair")
        raise SystemExit(1)
    for index in range(4):
        if fields[index] < 0:
            log.spdlog_critical("{}: catalog indices must be nonnegative",
                                "covariance_noise_pair")
            raise SystemExit(1)
    if (noise_ab[0] < 0.0
            or noise_ab[1] < 0.0):
        log.spdlog_critical("{}: noise powers must be nonnegative", "covariance_noise_pair")
        raise SystemExit(1)
    # (C lines 410-411.)
    return gaussian_cov.gaussian_noise_pair_cov(gaussian_cov.probe_cov(probe_left),
                                                gaussian_cov.probe_cov(probe_right), fields, noise_ab,
                                                pair_area_sr2)


# A raw mask power is nonnegative and keeps C0=area^2/(4*pi). Checking
# that convention here prevents interpreting a normalized mask as raw.
def raw_mask_cov(mask: np.ndarray, area: float) -> None:
    """A raw mask power spectrum: finite, nonnegative, C0 = area^2/(4 pi) to 1e-8, and 0 < area <= 4 pi; or stop.

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::raw_mask_cov (3ab49b0)

    Parameters: mask, the mask power from L = 0; area, the footprint area in sr.
    Returns: nothing.
    """
    # `cosmolike/covariances/components_interface_cov.cpp`, suspected bug 1: the messages below name
    # covariance_noise_pair, not this helper or its caller. The area (C lines 419-425).
    vector_cov(mask, "mask_cl")
    if (not math.isfinite(area)
            or area <= 0.0
            or area > 4.0*math.pi):
        log.spdlog_critical("{}: area_sr must lie in (0,4*pi]", "covariance_noise_pair")
        raise SystemExit(1)
    # Nonnegative power (C lines 426-431).
    for ell in range(mask.size):
        if mask[ell] < 0.0:
            log.spdlog_critical("{}: mask_cl must be nonnegative", "covariance_noise_pair")
            raise SystemExit(1)
    # The monopole (C lines 432-437).
    monopole = area*area/(4.0*math.pi)
    if math.fabs(mask[0]/monopole-1.0) > 1.e-8:
        log.spdlog_critical("{}: raw mask C0 must equal area_sr^2/(4*pi)",
                            "covariance_noise_pair")
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Ordered-pair angular area of a common footprint in each angular bin.
#
# Two unclustered positions inside the mask W, separated by an angle in
# the bin, give n_A n_B A_pair expected ordered pairs. With the raw mask
# power C_L^W and the scalar-bin operator K[bin,L] of w (including its
# (2L+1)/(4 pi) factor and bin average), mask_pair_area_cov evaluates
#   A_pair = 8 pi^2 Delta_x sum_L C_L^W K[bin,L],
# Delta_x = cos(theta_low)-cos(theta_high). The result feeds the pure
# noise term of covariance_noise_pair. Arrays: edges_rad[nbin+1] radians,
# mask_cl[nmask] raw C_L^W from L=0, scalar_kernel[nbin,nmask]; output
# [nbin] in sr^2. Validation: edges, raw-mask convention and shapes.
# C stops the process if a reconstructed area is not positive (check the
# footprint and its band limit). Each OpenMP worker owns two bins.
# ---------------------------------------------------------------------------
def covariance_mask_pair_area(edges_rad: np.ndarray, mask_cl: np.ndarray, area_sr: float,
                              scalar_kernel: np.ndarray) -> np.ndarray:
    """The ordered-pair area of each angular bin for one common binary footprint (mask_pair_area_cov).

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_mask_pair_area
    (3ab49b0)

    Parameters:
        edges_rad: the angular-bin edges in radians.
        mask_cl: the raw footprint spectrum, L = 0 onward.
        area_sr: the footprint area.
        scalar_kernel: [nbin, nmask], the bin-averaged w operator.
    Returns: the array [nbin], in sr^2.
    """
    # The checks (C lines 462-470).
    angles_cov(edges_rad)
    raw_mask_cov(mask_cl, area_sr)
    matrix_cov(scalar_kernel, "scalar_kernel")
    if (scalar_kernel.shape[0] != edges_rad.size-1
            or scalar_kernel.shape[1] != mask_cl.size):
        log.spdlog_critical("{}: scalar_kernel must have shape [nbin,nmask]",
                            "covariance_mask_pair_area")
        raise SystemExit(1)

    # (C lines 472-476.)
    output = np.empty(edges_rad.size-1)
    rows = input_rows_cov(scalar_kernel)
    mask_cov.mask_pair_area_cov(output.size, mask_cl.size, area_sr,
                                edges_rad, mask_cl, rows, output)
    return output


# ---------------------------------------------------------------------------
# Variance of the survey-averaged background mode delta_b at each shell.
#
# The output describes the background power of a radial shell in the
# long-mode Limber approximation. It has units of length; the radial
# quadrature weight is applied later when the observable responses meet:
#
#   sigma_b^2(chi) = sum_L (2L+1) C_L^W P_lin((L+1/2)/f_K, a)
#                    / [area_sr^2 f_K^2].
#
# Arrays: mask_cl[nmask] raw mask power, distance[nnode] f_K in c/H0,
# power[nnode,nmask] = P_lin((L+1/2)/f_K, a) in (c/H0)^3 at each node and
# L; output sigma_b^2[nnode] in c/H0. Validation: raw-mask convention,
# shapes, finite values and positive distances. ssc_mask_variance_cov
# gives each OpenMP worker two radial nodes; it reads no core table.
# ---------------------------------------------------------------------------
def covariance_ssc_mask_variance(mask_cl: np.ndarray, area_sr: float, distance: np.ndarray,
                                 power: np.ndarray) -> np.ndarray:
    """sigma_b^2(chi) at each node (ssc_mask_variance_cov), a length in c/H0.

    Translates:
    cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_ssc_mask_variance (3ab49b0)

    Parameters:
        mask_cl: the raw footprint spectrum.
        area_sr: the footprint area in steradians.
        distance: the positive transverse distances, c/H0.
        power: [nnode, nmask], the linear power, (c/H0)^3.
    Returns: the array [nnode].
    """
    # The checks (C lines 502-517).
    raw_mask_cov(mask_cl, area_sr)
    vector_cov(distance, "distance")
    matrix_cov(power, "power")
    if (power.shape[0] != distance.size
            or power.shape[1] != mask_cl.size):
        log.spdlog_critical("{}: power must have shape [nnode,nmask]",
                            "covariance_ssc_mask_variance")
        raise SystemExit(1)
    for node in range(distance.size):
        if distance[node] <= 0.0:
            log.spdlog_critical("{}: distance must be positive",
                                "covariance_ssc_mask_variance")
            raise SystemExit(1)

    # (C lines 519-523.)
    output = np.empty(distance.size)
    rows = input_rows_cov(power)
    ssc_cov.ssc_mask_variance_cov(distance.size, mask_cl.size, area_sr,
                                  mask_cl, distance, rows, output)
    return output


# ---------------------------------------------------------------------------
# Response of each projected spectrum to the background mode of a shell.
#
# Each row describes one observable at one multipole. Its shell response
# includes the change of matter clustering and, when present, the change
# in the catalog mean used to define observed galaxy density:
#
#   Phi(chi) = W_A W_B D((ell+1/2)/f_K, chi)/f_K^2 - (U_A+U_B) C_AB(ell),
#
# where D = dP/d(delta_b) and U describes the catalog-mean response.
# SSC is then sum_node dchi sigma_b^2 Phi_i Phi_j. Arrays: distance[nnode]
# f_K, signal[nrow] dimensionless C_AB, pair_window[nrow,nnode] W_A W_B in
# (c/H0)^-2, mean_window[nrow,nnode] U_A+U_B in (c/H0)^-1 (zero without a
# catalog-mean normalization), power_response[nrow,nnode] in (c/H0)^3;
# output Phi[nrow,nnode] in (c/H0)^-1, without the dchi weight.
# Validation: finite values, matching shapes, positive distances.
# ssc_shell_response_cov gives each OpenMP worker one row; no core table.
# ---------------------------------------------------------------------------
def covariance_ssc_shell_response(distance: np.ndarray, signal: np.ndarray, pair_window: np.ndarray,
                                  mean_window: np.ndarray, power_response: np.ndarray) -> np.ndarray:
    """Phi for each row (one observable at one multipole) and node, without the dchi weight
    (ssc_shell_response_cov).

    Translates:
    cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_ssc_shell_response (3ab49b0)

    Parameters:
        distance: [nnode], the transverse distances.
        signal: [nrow], the complete projected spectra.
        pair_window: [nrow, nnode], W_A*W_B.
        mean_window: [nrow, nnode], U_A+U_B.
        power_response: [nrow, nnode], dP/d(delta_b).
    Returns: the array [nrow, nnode], in (c/H0)^-1.
    """
    # The checks (C lines 552-576).
    vector_cov(distance, "distance")
    vector_cov(signal, "signal")
    matrix_cov(pair_window, "pair_window")
    matrix_cov(mean_window, "mean_window")
    matrix_cov(power_response, "power_response")
    nrow = signal.size
    nnode = distance.size

    if (pair_window.shape[0] != nrow
            or mean_window.shape[0] != nrow
            or power_response.shape[0] != nrow
            or pair_window.shape[1] != nnode
            or mean_window.shape[1] != nnode
            or power_response.shape[1] != nnode):
        log.spdlog_critical("{}: response inputs must have shape [nrow,nnode]",
                            "covariance_ssc_shell_response")
        raise SystemExit(1)
    for node in range(nnode):
        if distance[node] <= 0.0:
            log.spdlog_critical("{}: distance must be positive",
                                "covariance_ssc_shell_response")
            raise SystemExit(1)

    # (C lines 578-585.)
    output = np.empty((nrow, nnode))
    pair_rows = input_rows_cov(pair_window)
    mean_rows = input_rows_cov(mean_window)
    power_rows = input_rows_cov(power_response)
    rows = output_rows_cov(output)
    ssc_cov.ssc_shell_response_cov(nrow, nnode, distance, signal,
                                   pair_rows, mean_rows, power_rows, rows)
    return output


# ---------------------------------------------------------------------------
# Halo-model mass integrals of the cold-matter-plus-baryon (cb) field.
#
# Return both the one-profile moment and the five pair moments. Their
# NumPy arrays own the values after the C routine releases its workspace.
# The temporary pointers merely give C access to [role][a][pair] rows;
# no moment is copied and no covariance approximation is chosen here.
# A response slope can request I11 alone: its other moments are already
# available at the central k. Return None for the omitted pair array.
#
#   I_mu^beta = integral dlnM (dn/dlnM) b_beta (M/rho_cb)^mu
#               product_i u(k_i|M),
# with b_0 = 1 and b_1 the linear halo bias; array names write beta first
# (I11, I02, ...). I11 receives the completion that restores I11(k->0)=1
# for halos below the lowest mass edge.
# Arrays: a[na]; k[na,nk] in (c/H0)^-1; lnm_edges[npanel+1] = ln(M/[Msun/h]).
# Outputs: i11[na,nk], dimensionless; moments[5,na,nk*(nk+1)/2] for the
# roles I02(K,Q), I12(K,Q), I13(K,Q,Q), I13(K,K,Q), I04(K,K,Q,Q), in
# (c/H0)^3,^3,^6,^6,^9, pairs in (0,0),(0,1),...,(1,1),... order of k.
# Validation: linear power and growth tables set; NFW profiles; finite
# inputs; limits.a_min <= a < 1; k >= 0; edges increasing inside
# [ln halo_sigma_min, ln halo_m[max]]; tabulated nquad. The default
# eleven four-decade panels from 10^-40 to 10^4 Msun/h switch on the
# C routine's Wynn extrapolation of I11; other layouts are finite sums.
# halo_moments_cov warms its lazy core tables serially at entry, then
# runs its OpenMP loops over (a,mass), (a,k) and (a,k-pair) work.
# ---------------------------------------------------------------------------
def covariance_halo_moments(a: np.ndarray, k: np.ndarray, lnm_edges: np.ndarray, nquad: int,
                            pair_moments: bool) -> tuple:
    """I11 [na, nk] and, if pair_moments, the five pair-moment roles [5, na, nk(nk+1)/2] (halo_moments_cov).

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_halo_moments
    (3ab49b0)

    Parameters:
        a: the scale factors.
        k: [na, nk], in inverse c/H0.
        lnm_edges: the logarithmic halo-mass panel boundaries.
        nquad: the Gaussian mass nodes per panel.
        pair_moments: also compute the five pair-moment roles.
    Returns: (i11, moments), moments None without pair_moments.
    """
    # The shapes (C lines 623-632).
    vector_cov(a, "a")
    matrix_cov(k, "k")
    vector_cov(lnm_edges, "lnm_edges")
    quadrature_cov(nquad)
    if (k.shape[0] != a.size
            or lnm_edges.size < 2):
        log.spdlog_critical("{}: k needs na rows and lnm_edges needs two edges",
                            "covariance_halo_moments")
        raise SystemExit(1)
    # The core tables and the profile (C lines 633-639).
    if (structs.cosmology.lnPL is None
            or structs.cosmology.G is None
            or structs.like.halo_model[3] != halo.HALO_PROFILE_NFW):
        log.spdlog_critical("{}: initialize cosmology and NFW halo profiles",
                            "covariance_halo_moments")
        raise SystemExit(1)
    # The scale factors (C lines 640-647).
    for row in range(a.size):
        if (a[row] < structs.limits.a_min
                or a[row] >= 1.0):
            log.spdlog_critical("{}: a must lie in the initialized halo range",
                                "covariance_halo_moments")
            raise SystemExit(1)
    # The wavenumbers, through the flat storage (C lines 648-654).
    for index in range(k.size):
        if k.reshape(-1)[index] < 0.0:
            log.spdlog_critical("{}: halo wavenumbers must be nonnegative",
                                "covariance_halo_moments")
            raise SystemExit(1)
    # The mass edges (C lines 655-664).
    for edge in range(lnm_edges.size):
        if (lnm_edges[edge] < math.log(structs.limits.halo_sigma_min)
                or lnm_edges[edge] > math.log(structs.limits.halo_m[structs.RANGE_MAX])
                or (edge > 0
                    and lnm_edges[edge] <= lnm_edges[edge-1])):
            log.spdlog_critical("{}: mass edges must increase inside halo limits",
                                "covariance_halo_moments")
            raise SystemExit(1)

    # The sizes and I11 (C lines 666-671).
    na = a.size
    nk = k.shape[1]
    npair = nk*(nk+1)//2
    i11 = np.empty((na, nk))
    k_rows = input_rows_cov(k)
    i11_rows = output_rows_cov(i11)

    # I11 alone (C lines 673-677).
    if not pair_moments:
        halo_cov.halo_moments_cov(na, a, nk, k_rows, lnm_edges.size-1,
                                  lnm_edges, nquad, i11_rows, None)
        return (i11, None)

    # The pair moments and their row tables (C lines 679-681).
    moments = np.empty((5, na, npair))
    moment_rows = [[] for _ in range(5)]
    roles = [None]*5

    # Build the [role][a] row map that C expects: moment_rows[role][row]
    # points at moments[role,row,0], the first of its npair pair entries,
    # and roles[role] points at that role's list of rows.
    # (C lines 683-692.)
    for role in range(5):
        moment_rows[role] = [None]*na
        for row in range(na):
            moment_rows[role][row] = moments[role, row]
        roles[role] = moment_rows[role]

    # (C lines 694-696.)
    halo_cov.halo_moments_cov(na, a, nk, k_rows, lnm_edges.size-1,
                              lnm_edges, nquad, i11_rows, roles)
    return (i11, moments)


# ---------------------------------------------------------------------------
# Matter power P(k,a) at one scale factor, read from the core tables.
#
# Read one vector or a matrix of physical wavenumbers at a shared a.
# Matrix rows are independent batches of table reads, distributed by C
# (power_rows_cov) over OpenMP workers after it touches the Pdelta
# run-mode latch serially. A vector retains the original serial
# core-reader path (p_lin_at_a or Pdelta_at_a). The output has the
# input's shape; the caller chooses the k grid and no core grid changes.
# k is in (c/H0)^-1 and P in (c/H0)^3. linear selects p_lin(k,a); else
# the run-mode Pdelta. Validation: finite k > 0, 1D or 2D and nonempty;
# limits.a_min <= a < 1; linear (and, if needed, nonlinear) tables set.
# ---------------------------------------------------------------------------
def covariance_power(a: float, k: np.ndarray, linear: bool) -> np.ndarray:
    """P(k, a) at one scale factor, linear or the run-mode Pdelta, with the shape of k: a 2D k through
    power_rows_cov, a 1D k through the serial core reader.

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_power (3ab49b0)

    Parameters:
        a: the scale factor inside the initialized range.
        k: the physical wavenumbers in inverse c/H0 (1D or 2D).
        linear: the linear total-matter P, or the configured Pdelta.
    Returns: the array of k's shape, in (c/H0)^3.
    """
    # The shape (C lines 718-722).
    if k.ndim == 1:
        vector_cov(k, "k")
    else:
        matrix_cov(k, "k")
    # The scale factor and the tables (C lines 723-732).
    if (not math.isfinite(a)
            or a < structs.limits.a_min
            or a >= 1.0
            or structs.cosmology.lnPL is None
            or (not linear
                and structs.cosmology.lnP is None)):
        log.spdlog_critical("{}: initialize power tables and use a_min<=a<1",
                            "covariance_power")
        raise SystemExit(1)
    # size() multiplies the array dimensions; do it once before the scan.
    # (C lines 733-735.)
    count = k.size  # number of wavenumbers to check
    data = k.reshape(-1)  # borrowed contiguous wavenumber storage

    # (C lines 737-742.)
    if accel.USE_NUMBA:  # the same test by NumPy
        if np.any(data <= 0.0):
            log.spdlog_critical("{}: power wavenumbers must be positive", "covariance_power")
            raise SystemExit(1)
        count = 0
    for index in range(count):
        if data[index] <= 0.0:
            log.spdlog_critical("{}: power wavenumbers must be positive", "covariance_power")
            raise SystemExit(1)

    # Rows in parallel for a matrix, the serial reader for a vector (C lines 744-755); bools pass as int.
    output = np.empty(k.shape)
    if k.ndim == 2:
        k_rows = input_rows_cov(k)
        rows = output_rows_cov(output)
        spectra_cov.power_rows_cov(a, k.shape[0], k.shape[1], k_rows, int(linear),
                                   rows)
    elif linear:
        cosmo3D.p_lin_at_a(a, k.reshape(-1), k.size, output.reshape(-1))
    else:
        cosmo3D.Pdelta_at_a(a, k.reshape(-1), k.size, output.reshape(-1))
    return output


# ---------------------------------------------------------------------------
# Linear power for base-10 log wavenumbers plus one scalar shift.
#
# Same lnPL table read as covariance_power with linear=true, minus the
# per-sample log10: the caller supplies the log wavenumbers once and
# moves the shell dependence into the scalar shift (the
# connected-covariance angle grid is shared by every radial shell up to
# -log10(f_K)). The physical wavenumber of each sample is
# 10^(log10k+shift) in (c/H0)^-1. Not bitwise the physical-k reader: the
# shifted sum rounds differently in the last bits (spectra_cov.h). log10k
# is a 2D array; rows are distributed over OpenMP workers by C.
# ---------------------------------------------------------------------------
def covariance_power_logk(a: float, log10k: np.ndarray, shift: float) -> np.ndarray:
    """Linear power at k = 10^(log10k+shift) (linear_power_logk_rows_cov), with the shape of log10k.

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_power_logk
    (3ab49b0)

    Parameters:
        a: the scale factor inside the initialized range.
        log10k: [nrow, ncol], the base-10 logs before the shift.
        shift: the common addend to every sample.
    Returns: the array [nrow, ncol], in (c/H0)^3.
    """
    # The checks (C lines 777-786).
    matrix_cov(log10k, "log10k")
    if (not math.isfinite(a)
            or a < structs.limits.a_min
            or a >= 1.0
            or not math.isfinite(shift)
            or structs.cosmology.lnPL is None):
        log.spdlog_critical("{}: initialize power tables and use a_min<=a<1",
                            "covariance_power_logk")
        raise SystemExit(1)
    # (C lines 787-792.)
    output = np.empty(log10k.shape)
    logk_rows = input_rows_cov(log10k)
    rows = output_rows_cov(output)
    spectra_cov.linear_power_logk_rows_cov(a, log10k.shape[0], log10k.shape[1],
                                           logk_rows, shift, rows)
    return output


# ---------------------------------------------------------------------------
# Planar angular averages of tree-level P, B and T for the covariance.
#
# The angular rule and its power samples are supplied together. The
# arrays must describe the same K,Q pairs and the same angular nodes;
# otherwise the cancellations between perturbation diagrams are lost.
# The average over the angle theta between k and q uses the measure
# dtheta/pi. Arrays: k[2,npair] = K,Q in (c/H0)^-1; pk[2,npair] linear
# P(K), P(Q) in (c/H0)^3; corner[nangle] = 1+cos(theta), computed as
# 2 sin^2((pi-theta)/2) near pi; weight[nangle]; ps[npair,nangle] linear
# P(|k+q|). Output [3,npair]: <P>, <B_tree>, <T_tree> in (c/H0)^3,^6,^9.
# Validation: finite values and matching shapes; K,Q > 0; 0 < corner
# <= 2; positive weights summing to one within 1e-10. tree_averages_cov
# gives each OpenMP worker two (K,Q) pairs; it reads no core table.
# ---------------------------------------------------------------------------
def covariance_tree_averages(k: np.ndarray, pk: np.ndarray, corner: np.ndarray, weight: np.ndarray,
                             ps: np.ndarray) -> np.ndarray:
    """The planar angular averages <P>, <B_tree>, <T_tree> (tree_averages_cov).

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_tree_averages
    (3ab49b0)

    Parameters:
        k: [2, npair], positive K and Q.
        pk: [2, npair], the matching linear power.
        corner: [nangle], the stable 1+cos(theta).
        weight: [nangle], the normalized dtheta/pi weights.
        ps: [npair, nangle], P(|K+Q|).
    Returns: the array [3, npair].
    """
    # The shapes (C lines 819-833).
    matrix_cov(k, "k")
    matrix_cov(pk, "pk")
    matrix_cov(ps, "ps")
    vector_cov(corner, "corner")
    vector_cov(weight, "weight")
    if (k.shape[0] != 2
            or pk.shape[0] != 2
            or pk.shape[1] != k.shape[1]
            or ps.shape[0] != k.shape[1]
            or ps.shape[1] != corner.size
            or corner.size != weight.size):
        log.spdlog_critical("{}: tree input pair and angle dimensions disagree",
                            "covariance_tree_averages")
        raise SystemExit(1)

    # The stable kernel formulas divide by K and Q. The angular nodes must
    # exclude theta=pi (corner=0), where |k+q| can vanish, and their weights
    # must form a normalized average.
    # (C lines 835-844.)
    for point in range(k.size):
        if k.reshape(-1)[point] <= 0.0:
            log.spdlog_critical("{}: tree wavenumbers must be positive",
                                "covariance_tree_averages")
            raise SystemExit(1)
    # The angular rule (C lines 845-860).
    normalization = 0.0
    for node in range(corner.size):
        if (corner[node] <= 0.0
                or corner[node] > 2.0
                or weight[node] <= 0.0):
            log.spdlog_critical("{}: need 0<corner<=2 and positive weights",
                                "covariance_tree_averages")
            raise SystemExit(1)
        normalization += weight[node]
    if math.fabs(normalization-1.0) > 1.e-10:
        log.spdlog_critical("{}: angular weights must sum to one",
                            "covariance_tree_averages")
        raise SystemExit(1)

    # (C lines 862-870.)
    output = np.empty((3, k.shape[1]))
    k_rows = input_rows_cov(k)
    pk_rows = input_rows_cov(pk)
    ps_rows = input_rows_cov(ps)
    rows = output_rows_cov(output)
    perturbation_cov.tree_averages_cov(k.shape[1], corner.size, k_rows,
                                       pk_rows, corner, weight, ps_rows,
                                       rows)
    return output


# ---------------------------------------------------------------------------
# Tree-level averages fed by the log-domain power reader, block by block.
#
# Same physics and bit-for-bit the same numbers as covariance_power_logk
# followed by covariance_tree_averages, but the npair x nangle power
# table never exists in full: tree_averages_logk_cov evaluates one even
# block of pairs at a time into a cache-resident buffer (the C header
# carries the full argument). log10s is the run-constant [npair,nangle]
# base-10 log of the internal momenta; shift is -log10(f_K) for the
# shell. Validation covers the shapes, the a and shift ranges, K,Q > 0
# and the normalized angle rule, as in the two separate entry points.
# ---------------------------------------------------------------------------
def covariance_tree_averages_logk(k: np.ndarray, pk: np.ndarray, corner: np.ndarray, weight: np.ndarray,
                                  a: float, log10s: np.ndarray, shift: float) -> np.ndarray:
    """The planar averages of covariance_tree_averages, with P(|K+Q|) read from the log table block by block
    (tree_averages_logk_cov).

    Translates:
    cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_tree_averages_logk (3ab49b0)

    Parameters:
        k: [2, npair], positive K and Q.
        pk: [2, npair], the matching linear power.
        corner: [nangle], the stable 1+cos(theta).
        weight: [nangle], the normalized dtheta/pi weights.
        a: the scale factor inside the initialized range.
        log10s: [npair, nangle], the base-10 logs before the shift.
        shift: the common addend; |K+Q| = 10^(log10s+shift).
    Returns: the array [3, npair].
    """
    # The shapes (C lines 896-910).
    matrix_cov(k, "k")
    matrix_cov(pk, "pk")
    matrix_cov(log10s, "log10s")
    vector_cov(corner, "corner")
    vector_cov(weight, "weight")
    if (k.shape[0] != 2
            or pk.shape[0] != 2
            or pk.shape[1] != k.shape[1]
            or log10s.shape[0] != k.shape[1]
            or log10s.shape[1] != corner.size
            or corner.size != weight.size):
        log.spdlog_critical("{}: tree input pair and angle dimensions disagree",
                            "covariance_tree_averages_logk")
        raise SystemExit(1)
    # The scale factor, the shift, the table (C lines 911-919).
    if (not math.isfinite(a)
            or a < structs.limits.a_min
            or a >= 1.0
            or not math.isfinite(shift)
            or structs.cosmology.lnPL is None):
        log.spdlog_critical("{}: initialize power tables and use a_min<=a<1",
                            "covariance_tree_averages_logk")
        raise SystemExit(1)
    # Positive K and Q (C lines 920-926).
    if accel.USE_NUMBA:  # the same test by NumPy
        if np.any(k <= 0.0):
            log.spdlog_critical("{}: tree wavenumbers must be positive",
                                "covariance_tree_averages_logk")
            raise SystemExit(1)
    else:
        for point in range(k.size):
            if k.reshape(-1)[point] <= 0.0:
                log.spdlog_critical("{}: tree wavenumbers must be positive",
                                    "covariance_tree_averages_logk")
                raise SystemExit(1)
    # The angular rule (C lines 927-942).
    normalization = 0.0
    for node in range(corner.size):
        if (corner[node] <= 0.0
                or corner[node] > 2.0
                or weight[node] <= 0.0):
            log.spdlog_critical("{}: need 0<corner<=2 and positive weights",
                                "covariance_tree_averages_logk")
            raise SystemExit(1)
        normalization += weight[node]
    if math.fabs(normalization-1.0) > 1.e-10:
        log.spdlog_critical("{}: angular weights must sum to one",
                            "covariance_tree_averages_logk")
        raise SystemExit(1)

    # (C lines 944-952.)
    output = np.empty((3, k.shape[1]))
    k_rows = input_rows_cov(k)
    pk_rows = input_rows_cov(pk)
    # The kernel takes the 2D array itself (the same rows), not a list of row views (accel.rows_2d).
    logs_rows = log10s if accel.USE_NUMBA else input_rows_cov(log10s)
    rows = output_rows_cov(output)
    spectra_cov.tree_averages_logk_cov(k.shape[1], corner.size, k_rows,
                                       pk_rows, corner, weight, a, logs_rows,
                                       shift, rows)
    return output


# ---------------------------------------------------------------------------
# Angle-averaged halo-model trispectrum T(K,Q) of the connected covariance.
#
# Keep the five halo contributions separate in the returned array so
# callers can examine their scale dependence before projecting their sum.
# All supplied moments and powers must refer to the same density field.
# Arrays (one column per (K,Q,a) point): pk[2,npoint] linear P(K), P(Q);
# i11[2,npoint] I11(K), I11(Q); moments[5,npoint] in halo_cov order
# I02, I12, I13(K,Q,Q), I13(K,K,Q), I04 (I02 unused); tree[3,npoint]
# <P>, <B>, <T> from covariance_tree_averages. Output [5,npoint]: 1h,
# 2h(1+3), 2h(2+2), 3h, 4h, each in (c/H0)^9. Validation: finite values
# and the 2,2,5,3 row counts with a common point count; signs are kept.
# halo_trispectrum_cov splits points over the OpenMP team; no core table.
# ---------------------------------------------------------------------------
def covariance_halo_trispectrum(pk: np.ndarray, i11: np.ndarray, moments: np.ndarray,
                                tree: np.ndarray) -> np.ndarray:
    """The five halo-model trispectrum terms 1h, 2h(1+3), 2h(2+2), 3h, 4h, separately (halo_trispectrum_cov).

    Translates:
    cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_halo_trispectrum (3ab49b0)

    Parameters:
        pk: [2, npoint], the linear power at K, Q.
        i11: [2, npoint], the one-profile moments.
        moments: [5, npoint], the pair moments in halo_cov order.
        tree: [3, npoint], the angular P/B/T averages.
    Returns: the array [5, npoint], in (c/H0)^9.
    """
    # The checks (C lines 976-991).
    matrix_cov(pk, "pk")
    matrix_cov(i11, "i11")
    matrix_cov(moments, "moments")
    matrix_cov(tree, "tree")
    npoint = pk.shape[1]
    if (pk.shape[0] != 2
            or i11.shape[0] != 2
            or moments.shape[0] != 5
            or tree.shape[0] != 3
            or i11.shape[1] != npoint
            or moments.shape[1] != npoint
            or tree.shape[1] != npoint):
        log.spdlog_critical("{}: trispectrum inputs need 2,2,5,3 matching rows",
                            "covariance_halo_trispectrum")
        raise SystemExit(1)

    # (C lines 993-1001.)
    output = np.empty((5, npoint))
    pk_rows = input_rows_cov(pk)
    i11_rows = input_rows_cov(i11)
    moment_rows = input_rows_cov(moments)
    tree_rows = input_rows_cov(tree)
    rows = output_rows_cov(output)
    non_gaussian_cov.halo_trispectrum_cov(npoint, pk_rows, i11_rows,
                                          moment_rows, tree_rows, rows)
    return output


# ---------------------------------------------------------------------------
# Halo power and its response to a background density mode delta_b.
#
# The two coefficients and the differentiated spectrum are explicit:
# the Python workflow selects a response prescription, not the binding.
# Row 0 returns halo power; row 1 returns its dimensional response or
# the fractional response transferred to the supplied target power:
#
#   P_halo = I11^2 P_lin + I02,
#   D_halo = (growth - dilation * slope) I11^2 P_lin + I12,
#   D      = (D_halo/P_halo) P_target if fractional, else D_halo.
#
# Input rows [6,npoint]: P_lin, P_target, I11, I02(k,k), I12(k,k) and the
# slope dlnP_X/dlnk, at independent (k,a) points; powers and moments in
# (c/H0)^3, I11 and slope dimensionless. Output [2,npoint] in (c/H0)^3.
# Validation: finite inputs and coefficients, six rows, P_halo > 0.
# halo_response_cov splits points over the OpenMP team; no core table.
# ---------------------------------------------------------------------------
def covariance_halo_response(inputs: np.ndarray, growth_coefficient: float, dilation_coefficient: float,
                             fractional: bool) -> np.ndarray:
    """P_halo and its background response D (halo_response_cov).

    Translates: cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::covariance_halo_response
    (3ab49b0)

    Parameters:
        inputs: [6, npoint], the documented halo inputs.
        growth_coefficient: the constant growth contribution.
        dilation_coefficient: the coefficient of the logarithmic slope.
        fractional: transfer D_halo/P_halo to P_target.
    Returns: the array [2, npoint], in (c/H0)^3.
    """
    # The checks (C lines 1029-1036).
    matrix_cov(inputs, "inputs")
    if (inputs.shape[0] != 6
            or not math.isfinite(growth_coefficient)
            or not math.isfinite(dilation_coefficient)):
        log.spdlog_critical("{}: need six response rows and finite coefficients",
                            "covariance_halo_response")
        raise SystemExit(1)

    # The fractional response divides by P_halo, and C stops the process
    # when P_halo <= 0. Repeat its check at every point so Python receives
    # an exception instead.
    # `cosmolike/covariances/production_interface_cov.cpp`, suspected bug 1: the check below ends the process, as every
    # other; no exception is raised.
    # (C lines 1038-1051.)
    for point in range(inputs.shape[1]):
        i11 = inputs[2, point]
        phalo = (i11*i11*(inputs[0, point])
                 + inputs[3, point])
        if (not math.isfinite(phalo)
                or phalo <= 0.0):
            log.spdlog_critical("{}: supplied moments must give positive halo P",
                                "covariance_halo_response")
            raise SystemExit(1)

    # The call; the bool passes as int (C lines 1053-1058).
    output = np.empty((2, inputs.shape[1]))
    input_rows = input_rows_cov(inputs)
    rows = output_rows_cov(output)
    non_gaussian_cov.halo_response_cov(inputs.shape[1], growth_coefficient,
                                       dilation_coefficient, int(fractional), input_rows, rows)
    return output


# Register every component above on the production submodule. Each
# string is the Python help text; noconvert() on an array argument makes
# pybind11 reject, rather than copy, a non-contiguous or mistyped array.
def bind_production_components_cov(module: dict) -> None:
    """Register the sixteen component bindings, with their docstrings and defaults, on the production submodule.

    Translates:
    cosmolike/covariances/components_interface_cov.cpp#cosmolike_interface::bind_production_components_cov (3ab49b0)

    Parameters: module, the submodule `covariance` (a dictionary), changed in place.
    Returns: nothing.
    """
    # covariance_integration_rule (C lines 1067-1070).
    def covariance_integration_rule(nquad: int) -> np.ndarray:
        """Precomputed GSL nodes and weights [2,nquad] on [-1,1]. Supported stored/generated rules only; see covariance_accuracy_profile."""  # noqa: E501
        return components_interface_cov.covariance_integration_rule(nquad)

    module["covariance_integration_rule"] = covariance_integration_rule

    # covariance_mask_pair_area; edges_rad, mask_cl, scalar_kernel noconvert() (C lines 1072-1075).
    def covariance_mask_pair_area(edges_rad: np.ndarray, mask_cl: np.ndarray, area_sr: float,
                                  scalar_kernel: np.ndarray) -> np.ndarray:
        """Ordered-pair area [nbin] in sr^2 from a raw mask and bin kernel."""
        return components_interface_cov.covariance_mask_pair_area(edges_rad, mask_cl, area_sr, scalar_kernel)

    module["covariance_mask_pair_area"] = covariance_mask_pair_area

    # covariance_ssc_mask_variance; mask_cl, distance, power noconvert() (C lines 1077-1080).
    def covariance_ssc_mask_variance(mask_cl: np.ndarray, area_sr: float, distance: np.ndarray,
                                     power: np.ndarray) -> np.ndarray:
        """Long-mode Limber background strength [nnode], in c/H0 length units."""
        return components_interface_cov.covariance_ssc_mask_variance(mask_cl, area_sr, distance, power)

    module["covariance_ssc_mask_variance"] = covariance_ssc_mask_variance

    # covariance_ssc_shell_response; every array noconvert() (C lines 1082-1086).
    def covariance_ssc_shell_response(distance: np.ndarray, signal: np.ndarray, pair_window: np.ndarray,
                                      mean_window: np.ndarray, power_response: np.ndarray) -> np.ndarray:
        """Observable response [nrow,nnode], including projected mean subtraction."""
        return components_interface_cov.covariance_ssc_shell_response(distance, signal, pair_window,
                                                                      mean_window, power_response)

    module["covariance_ssc_shell_response"] = covariance_ssc_shell_response

    # covariance_halo_moments; a, k, lnm_edges noconvert() (C lines 1088-1094).
    def covariance_halo_moments(a: np.ndarray, k: np.ndarray, lnm_edges: np.ndarray, nquad: int,
                                pair_moments: bool = True) -> tuple:
        """Return I11 [na,nk] and moments [5,na,nk*(nk+1)/2]. pair_moments=False omits pair sums and returns (I11, None). Both use the cb halo convention."""  # noqa: E501
        return components_interface_cov.covariance_halo_moments(a, k, lnm_edges, nquad, pair_moments)

    module["covariance_halo_moments"] = covariance_halo_moments

    # covariance_power; k noconvert() (C lines 1096-1099).
    def covariance_power(a: float, k: np.ndarray, linear: bool = True) -> np.ndarray:
        """Read power for a k vector or matrix at one a; retain its shape. Matrix rows use OpenMP. Input/output use the core c/H0 units."""  # noqa: E501
        return components_interface_cov.covariance_power(a, k, linear)

    module["covariance_power"] = covariance_power

    # covariance_power_logk; log10k noconvert() (C lines 1101-1105).
    def covariance_power_logk(a: float, log10k: np.ndarray, shift: float) -> np.ndarray:
        """Linear power for [nrow,ncol] base-10 log wavenumbers plus one scalar shift: k = 10^(log10k+shift) in (c/H0)^-1. Rows use OpenMP. Not bitwise covariance_power at the same k (last bits)."""  # noqa: E501
        return components_interface_cov.covariance_power_logk(a, log10k, shift)

    module["covariance_power_logk"] = covariance_power_logk

    # covariance_tree_averages; every array noconvert() (C lines 1107-1111).
    def covariance_tree_averages(k: np.ndarray, pk: np.ndarray, corner: np.ndarray, weight: np.ndarray,
                                 ps: np.ndarray) -> np.ndarray:
        """Planar P/B/T averages [3,npair] from supplied linear-power inputs."""
        return components_interface_cov.covariance_tree_averages(k, pk, corner, weight, ps)

    module["covariance_tree_averages"] = covariance_tree_averages

    # covariance_tree_averages_logk; every array noconvert() (C lines 1113-1119).
    def covariance_tree_averages_logk(k: np.ndarray, pk: np.ndarray, corner: np.ndarray, weight: np.ndarray,
                                      a: float, log10s: np.ndarray, shift: float) -> np.ndarray:
        """Planar P/B/T averages [3,npair] with P(|K+Q|) evaluated block by block from [npair,nangle] base-10 logs plus a scalar shift; bit-for-bit covariance_power_logk + covariance_tree_averages."""  # noqa: E501
        return components_interface_cov.covariance_tree_averages_logk(k, pk, corner, weight, a, log10s, shift)

    module["covariance_tree_averages_logk"] = covariance_tree_averages_logk

    # covariance_halo_trispectrum; every array noconvert() (C lines 1121-1124).
    def covariance_halo_trispectrum(pk: np.ndarray, i11: np.ndarray, moments: np.ndarray,
                                    tree: np.ndarray) -> np.ndarray:
        """Return five halo terms [5,npoint]: 1h,2h(13),2h(22),3h,4h."""
        return components_interface_cov.covariance_halo_trispectrum(pk, i11, moments, tree)

    module["covariance_halo_trispectrum"] = covariance_halo_trispectrum

    # covariance_halo_response; inputs noconvert() (C lines 1126-1129).
    def covariance_halo_response(inputs: np.ndarray, growth_coefficient: float, dilation_coefficient: float,
                                 fractional: bool = True) -> np.ndarray:
        """Return halo power and dimensional response [2,npoint]."""
        return components_interface_cov.covariance_halo_response(inputs, growth_coefficient,
                                                                 dilation_coefficient, fractional)

    module["covariance_halo_response"] = covariance_halo_response

    # covariance_project; every array noconvert() (C lines 1131-1134).
    def covariance_project(left: np.ndarray, right: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Contract rows through common weights; return an owned matrix."""
        return components_interface_cov.covariance_project(left, right, weight)

    module["covariance_project"] = covariance_project

    # covariance_gaussian_wick; cross_spectra, cross_noise noconvert() (C lines 1136-1140).
    def covariance_gaussian_wick(cross_spectra: np.ndarray, cross_noise: np.ndarray, ell_min: int, fsky: float,
                                 include_noise_noise: bool = False) -> np.ndarray:
        """Gaussian AB,CD covariance from AC,BD,AD,BC rows on consecutive ell."""
        return components_interface_cov.covariance_gaussian_wick(cross_spectra, cross_noise, ell_min, fsky,
                                                                 include_noise_noise)

    module["covariance_gaussian_wick"] = covariance_gaussian_wick

    # covariance_realspace_operator; edges_rad noconvert() (C lines 1142-1144).
    def covariance_realspace_operator(edges_rad: np.ndarray, ell_max: int, nquad: int) -> np.ndarray:
        """Return [4,nbin,ell_max+1] full-sky xi+,xi-,gamma_t,w operators."""
        return components_interface_cov.covariance_realspace_operator(edges_rad, ell_max, nquad)

    module["covariance_realspace_operator"] = covariance_realspace_operator

    # covariance_bandpower_operator; first, last noconvert() (C lines 1146-1149).
    def covariance_bandpower_operator(first: np.ndarray, last: np.ndarray, ell_min: int, nell: int) -> np.ndarray:
        """Return normalized integer-mode weights [nband,nell]; bounds inclusive."""
        return components_interface_cov.covariance_bandpower_operator(first, last, ell_min, nell)

    module["covariance_bandpower_operator"] = covariance_bandpower_operator

    # covariance_noise_pair; fields, noise_ab noconvert() (C lines 1151-1155).
    def covariance_noise_pair(probe_left: int, probe_right: int, fields: np.ndarray, noise_ab: np.ndarray,
                              pair_area_sr2: float) -> float:
        """Pure real-space count/shape noise for one angular-bin pair area."""
        return components_interface_cov.covariance_noise_pair(probe_left, probe_right, fields, noise_ab,
                                                              pair_area_sr2)

    module["covariance_noise_pair"] = covariance_noise_pair
