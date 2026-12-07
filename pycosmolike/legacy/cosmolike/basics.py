"""CosmoLike's utility library: the aligned allocators of multi-dimensional arrays and their zeroing functions, GSL
allocation wrappers, interpolation on uniform grids, the natural cubic and Akima splines that upsample cached tables,
the resampling of n(z) histograms, the bin-averaged Legendre data of the real-space projections, SIMD sums, and the
FFTLog kernels of Hamilton (2000).

Translates cosmolike/basics.h and cosmolike/basics.c (cocoa-cosmolike-core 3ab49b0).

The allocators. Each C allocator makes one posix_memalign block: the pointer tables, then the data, every row of the
last index padded to a multiple of 64 bytes (header lines 182-207, C lines 309-334). In Python the pointer tables are
NumPy's strides: the data are allocated with the padded last extent (np.empty, uninitialized as posix_memalign
leaves them), and the allocator returns the view of the logical extents, so that row i+1 still starts nyp (not ny)
values after row i and the padding is never written, as in the C. One `free` becomes nothing. The sizes in bytes
(sizeof) are the module constants SIZEOF_*, for a 64-bit build.

fftw_complex is double[2]: a single one is a 2-element float64 array, and an array of them (malloc2d_fftwc) has a
trailing axis of 2 ([mode][0] real, [mode][1] imaginary), as the C indexes them; C99's `double complex`
(malloc3d_complex) is complex128.
"""

import math

import numpy as np

from pycosmolike.legacy import accel
from pycosmolike.legacy import gsl
from pycosmolike.legacy import log
from pycosmolike.legacy import simde
from pycosmolike.legacy.cosmolike import structs

# ---------------------------------------------------------------------------
# sizeof() on a 64-bit build, for the allocators' byte arithmetic
# ---------------------------------------------------------------------------
SIZEOF_PTR = 8             # any pointer: double*, double**, int*, fftw_plan*, ...
SIZEOF_DOUBLE = 8
SIZEOF_INT = 4
SIZEOF_FFTW_COMPLEX = 16   # double[2]
SIZEOF_FFTW_PLAN = 8       # an opaque pointer
SIZEOF_DOUBLE_COMPLEX = 16

EOF = -1  # fgetc's end of file (stdio.h)
M_LN2 = 0.69314718055994530942  # ln 2 (math.h)


# ---------------------------------------------------------------------------
# The header: macros, the bin_avg struct, inline functions (header lines 1-740)
# ---------------------------------------------------------------------------

# Numerical Recipes leftovers (header lines 18-19); FREE_ARG is the cast `char *`, nothing in Python.
NR_END = 1
FREE_ARG = "char *"


# ---------------------------------------------------------------------------
# Linear interpolation between two adjacent elements of an array.
#
# Computes arr[b] + dr * (arr[b+1] - arr[b]), where dr is the
# fractional distance in [0, 1) between indices b and b+1.
# ---------------------------------------------------------------------------
def LERP(arr: np.ndarray, b: int, dr: float) -> float:
    """The macro LERP: arr[b] + dr*(arr[b+1] - arr[b]), in the macro's order of operations.

    Translates: cosmolike/basics.h#LERP (3ab49b0)

    arr: the array; b: the left index; dr: the fraction in [0, 1). Returns the interpolated value.
    """
    # The macro (header line 27).
    return ((dr)*((arr)[(b)+1] - (arr)[(b)]) + (arr)[(b)])


# ---------------------------------------------------------------------------
# Portable wrapper for simultaneous sine and cosine computation.
#
# On macOS the standard sincos() is unavailable; the Apple-specific
# __sincos() is used instead. Both variants compute sin(x) and cos(x)
# in a single call, storing results through the pointers s and c.
# ---------------------------------------------------------------------------
def cosmo_sincos(x: float, s: float, c: float) -> tuple:
    """The macro cosmo_sincos: sin(x) and cos(x), which the C stores through the pointers s and c.

    Translates: cosmolike/basics.h#cosmo_sincos (3ab49b0)

    x: the angle; s, c: written only (passed so that the arguments match). Returns (s, c).
    """
    # sincos, or __sincos on macOS (header lines 36-40): the C library's own routine, which can round differently
    # from its separate sin and cos (glibc 2.34 dispatches sin and cos to FMA versions but not sincos); the Numba
    # kernels reach the same routine, since LLVM merges a sine and a cosine of one argument into a sincos call.
    return libm_sincos(x)


def _load_sincos():
    """The C library's sincos (or macOS's __sincos) through ctypes; None where neither is found."""
    import ctypes
    import ctypes.util
    try:
        libm = ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6")
    except OSError:
        return None
    for name in ("sincos", "__sincos"):
        f = getattr(libm, name, None)
        if f is not None:
            f.argtypes = [ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
            f.restype = None
            s, c = ctypes.c_double(), ctypes.c_double()
            ps, pc = ctypes.byref(s), ctypes.byref(c)

            def libm_sincos(x, f=f, s=s, c=c, ps=ps, pc=pc):
                f(x, ps, pc)
                return (s.value, c.value)
            return libm_sincos
    return None


_libm_sincos = _load_sincos()


def libm_sincos(x: float) -> tuple:
    """sin(x) and cos(x) from the C library's sincos, as the C and the Numba kernels compute them.

    Falls back to math.sin and math.cos where the C library has no sincos. Not thread-safe (one result buffer), as
    the plain loops that call it run on one thread. Returns (sin x, cos x).
    """
    if _libm_sincos is None:
        return (math.sin(x), math.cos(x))
    return _libm_sincos(x)


def cexp_sincos(z: complex) -> complex:
    """exp(z) of a finite z with the sine and cosine from libm_sincos: cmath.exp's formula (accel.cexp), as glibc's
    cexp and the Numba kernels compute it."""
    if z.real > accel._CM_LOG_LARGE_DOUBLE:
        e = math.exp(z.real - 1.)
        s, c = libm_sincos(z.imag)
        return complex(e*c*accel._M_E, e*s*accel._M_E)
    e = math.exp(z.real)
    s, c = libm_sincos(z.imag)
    return complex(e*c, e*s)


def csin_sincos(z: complex) -> complex:
    """sin(z) of a finite z, -i sinh(i z), with the sine and cosine from libm_sincos: cmath.sin's formula
    (accel.csin), as glibc's csin and the Numba kernels compute it.

    Where sinh or cosh overflows (|Im z| above about 711.5), cmath.sin raises OverflowError, while the C library's
    csin returns a value with an infinite part and the C goes on (cfftlog_ells_p2's Gamma functions at accuracy
    boosts of 2 and above, whose ratio then comes out as zero). So an overflowing sinh or cosh is taken as the
    infinity the C library's returns: The parts are then infinite, with the signs of their trigonometric factors,
    and a part whose factor is zero is that zero, as in glibc."""
    x = -z.imag
    s, c = libm_sincos(z.real)
    if abs(x) > accel._CM_LOG_LARGE_DOUBLE:
        x_minus_one = x - math.copysign(1., x)
        try:
            sh = math.sinh(x_minus_one)
        except OverflowError:
            sh = math.copysign(math.inf, x_minus_one)
        try:
            ch = math.cosh(x_minus_one)
        except OverflowError:
            ch = math.inf
        sre = c*sh*accel._M_E if (c != 0. or math.isfinite(sh)) else c*math.copysign(1., sh)
        sim = s*ch*accel._M_E if (s != 0. or math.isfinite(ch)) else s
    else:
        sre = c*math.sinh(x)
        sim = s*math.cosh(x)
    return complex(sim, -sre)


# Portable alias for the restrict qualifier (header lines 42-52): C++ spells it __restrict__; nothing in Python.
RESTRICT = "restrict"


# ---------------------------------------------------------------------------
# Precomputed Legendre polynomial data at the edges of a single angular
# bin, returned by set_bin_average().
#
# Stores the cosines of the bin edges (xmin, xmax) together with the
# Legendre polynomial P_l and its derivative dP_l/dx evaluated at each
# edge, for use in the bin-averaged angular power spectrum projection.
# ---------------------------------------------------------------------------
class bin_avg:
    """The struct bin_avg (header lines 92-102)."""

    def __init__(self) -> None:
        self.xmin: float = 0.0   # cos(theta_min) - lower theta edge, numerically the
                                 # larger cosine (the names track the theta edges)
        self.xmax: float = 0.0   # cos(theta_max) - upper theta edge, numerically the
                                 # smaller cosine
        self.Pmin: float = 0.0   # P_l(xmin)
        self.Pmax: float = 0.0   # P_l(xmax)
        self.dPmin: float = 0.0  # dP_l/dx evaluated at xmin
        self.dPmax: float = 0.0  # dP_l/dx evaluated at xmax


def fdiff2(a: int, b: int) -> int:
    """0 if two uint64 cache keys are equal, else 1.

    Translates: cosmolike/basics.h#fdiff2 (3ab49b0)

    a, b: the keys. Returns 0 or 1.
    """
    # The comparison (header lines 388-391).
    return 0 if (a == b) else 1


def fdiff_any(a: np.ndarray, b: np.ndarray) -> int:
    """1 if any pair of entries of two arrays of one shape differs by fdiff's test, else 0: fdiff over the arrays in
    one pass, for the setters' change scans (the same comparisons, entry by entry; a NaN counts as a difference, as
    in fdiff).

    Not a translation: the C scans entry by entry (cosmolike/generic_interface.cpp, the setters).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = np.abs(a - b)
    return int(not np.all((d < 1.0e-13 * np.abs(a + b)) | (d < 2.0e-38)))


def fdiff(a: float, b: float) -> int:
    """0 if two doubles agree to a relative 1e-13 (or an absolute 2e-38), else 1.

    Translates: cosmolike/basics.h#fdiff (3ab49b0)

    a, b: the values. Returns 0 or 1.
    """
    # The comparison (header lines 393-396).
    return 0 if (math.fabs(a-b) < 1.0e-13 * math.fabs(a+b) or math.fabs(a-b) < 2.0e-38) else 1


# ---------------------------------------------------------------------------
# Detect uniform or piecewise-uniform structure in a 1D grid.
#
# A "segment" is a maximal contiguous range of x[] with constant spacing
# (within relative tolerance rtol). A perfectly uniform linspace gives 1
# segment; np.concatenate of two linspaces with different spacings gives 2.
#
# Caller provides 4 output arrays of length >= max_seg. On return, the first
# nseg entries describe each segment for direct-index lookup:
#
#     start[s]   = index in x[] where segment s begins
#     len[s]     = number of points in segment s
#     xmin[s]    = x[start[s]]
#     inv_dx[s]  = 1 / spacing within segment s     (multiply, don't divide)
#
# To find the bucket of a query value q in segment s:
#     idx = start[s] + (int)((q - xmin[s]) * inv_dx[s]);
# ---------------------------------------------------------------------------
@accel.njit
def _detect_uniform_segments_nb(x, n, rtol, max_seg, start, length, xmin, inv_dx):
    """Numba kernel of detect_uniform_segments' walk, in its operations. Returns the number of segments, or -1 at
    any of its error conditions (the caller then runs the plain loop, which reports it), the outputs then partly
    written, as the plain loop leaves them before it stops."""
    if n < 2:
        return -1
    nseg = 0
    begin = 0
    dx = x[1] - x[0]
    if dx <= 0.0:
        return -1
    for i in range(1, n):
        d = x[i+1] - x[i] if (i < n - 1) else dx
        if d <= 0.0:
            return -1
        if (i == n - 1) or (math.fabs(d - dx) > rtol * math.fabs(dx)):
            if nseg >= max_seg:
                return -1
            start[nseg] = begin
            length[nseg] = n - begin if (i == n - 1) else i - begin + 1
            xmin[nseg] = x[begin]
            inv_dx[nseg] = 1.0 / dx
            nseg += 1
            begin = i
            dx = d
    return nseg


def detect_uniform_segments(x: np.ndarray, n: int, rtol: float, max_seg: int, start: np.ndarray, len: np.ndarray,
                            xmin: np.ndarray, inv_dx: np.ndarray, name: str) -> int:
    """Split a strictly increasing grid into maximal runs of constant spacing (within rtol), for direct-index lookup.

    Translates: cosmolike/basics.c#detect_uniform_segments (3ab49b0)

    x: the sorted grid, length n; rtol: relative tolerance of the spacing; max_seg: the most segments allowed;
    start, len, xmin, inv_dx: output arrays of length >= max_seg, written in place; name: a label for the error
    messages. Returns the number of segments found (>= 1). Stops the program if x is not strictly increasing, or if
    the number of segments would exceed max_seg.
    """
    if (accel.USE_NUMBA and isinstance(x, np.ndarray) and x.dtype == np.float64 and isinstance(start, np.ndarray)
            and isinstance(len, np.ndarray) and isinstance(xmin, np.ndarray) and isinstance(inv_dx, np.ndarray)):
        nseg = _detect_uniform_segments_nb(x, n, rtol, max_seg, start, len, xmin, inv_dx)  # the walk below
        if nseg > 0:
            return int(nseg)  # else an error condition: the plain loop below reports it

    # At least two points (C lines 55-58).
    if n < 2:
        log.log_fatal("%s: need at least two grid points, got n=%d", name, n)
        raise SystemExit(1)

    # The first segment (C lines 60-67).
    nseg = 0   # number of segments closed out so far
    begin = 0  # index where the current segment started

    dx = x[1] - x[0]  # reference spacing of the current segment
    if dx <= 0.0:
        log.log_fatal("%s: not strictly increasing at first interval", name)
        raise SystemExit(1)

    # Walk pairs (x[i], x[i+1]) and close out a segment whenever the spacing
    # changes, or we hit the end of the array. The (i == n-1) guard handles
    # the final segment without a duplicated close-out block after the loop (C lines 69-109).
    for i in range(1, n):
        # At i == n-1, x[i+1] doesn't exist; reuse dx so is_break fires from
        # the end-of-array condition, not from a phantom spacing comparison.
        d = x[i+1] - x[i] if (i < n - 1) else dx

        if d <= 0.0:
            log.log_fatal("%s: not strictly increasing at i=%d", name, i)
            raise SystemExit(1)

        # Break the segment if (a) we've reached the end of the array, or
        # (b) the spacing has changed by more than rtol relative to the
        # segment's reference spacing dx.
        is_break = 1 if ((i == n - 1) or (math.fabs(d - dx) > rtol * math.fabs(dx))) else 0

        if is_break:
            if nseg >= max_seg:
                log.log_fatal("%s: more than %d segments detected at i=%d "
                              "(d=%.6e, ref=%.6e)", name, max_seg, i, d, dx)
                raise SystemExit(1)

            # Record the segment that just ended.
            # Note: when i == n-1 we extend through index n-1 (n - begin
            # points); otherwise we stop at index i (i - begin + 1 points,
            # because index i is shared with the next segment as its start).
            start[nseg] = begin
            len[nseg] = n - begin if (i == n - 1) else i - begin + 1
            xmin[nseg] = x[begin]
            inv_dx[nseg] = 1.0 / dx
            nseg += 1

            # Begin the next segment at i, with the just-measured spacing
            # as its new reference. (Irrelevant if i == n-1, harmless.)
            begin = i
            dx = d

    return nseg


# ----------------------------------------------------------------------------
# SIMD FUNCTIONS
# ----------------------------------------------------------------------------
# The compile-time warnings when SIMDe emulates NEON, AVX2, or FMA (C lines 121-132): nothing in Python.

# -----------------------------------------------------------------------------
# What is SIMD? How is the basic building block of SIMD?
# A normal double variable holds 1 number (64 bits).
# A simde__m256d holds 4 doubles side-by-side (256 bits = 4 x 64).
#
# Think of it as a box with 4 slots ("lanes"):
#
#   simde__m256d box = [ slot0 | slot1 | slot2 | slot3 ]
#                        64 bit  64 bit  64 bit  64 bit
#                      <----------- 256 bits ---------->
#
# When you add two such boxes, all 4 slots are added in parallel:
#
#   box_a = [ 1.0 | 2.0 | 3.0 | 4.0 ]
#   box_b = [ 5.0 | 6.0 | 7.0 | 8.0 ]
#   result = [ 6.0 | 8.0 | 10.0 | 12.0 ]   (one AVX2 instruction on
#   x86-64; two NEON instructions, one per two-lane half, on arm64)
# -----------------------------------------------------------------------------
def simd_horizontal_sum(four_lanes: np.ndarray) -> float:
    """The sum of the four lanes of a 256-bit register, ((lane 0 + lane 1) + lane 2) + lane 3.

    Translates: cosmolike/basics.c#simd_horizontal_sum (3ab49b0)

    four_lanes: a simde__m256d, a 4-element array. Returns the sum.
    """
    # Store the lanes, add left to right (C lines 154-161).
    tmp = np.zeros(4)  # Store the 4 lanes into a regular C array
    # scalar: for (int l = 0; l < 4; l++) { tmp[l] = four_lanes[l]; }
    #
    # storeu writes lane l of four_lanes to tmp[l], l = 0..3 (the u means
    # tmp needs no 32-byte alignment); the return then adds the four values
    # left to right, ((tmp[0] + tmp[1]) + tmp[2]) + tmp[3]
    simde.simde_mm256_storeu_pd(tmp, four_lanes)
    return tmp[0] + tmp[1] + tmp[2] + tmp[3]


# ---------------------------------------------------------------------------
# SIMD-accelerated horizontal sum of a double array using AVX2.
#
# Computes: result = a[0] + a[1] + ... + a[n-1]
#
# Uses two independent 256-bit accumulators (4 doubles each) to exploit
# instruction-level parallelism — the CPU can issue adds to both accumulators
# simultaneously since they have no data dependency. This halves the
# effective latency of the reduction chain compared to a single accumulator.
#
# The main loop processes 8 elements per iteration (2 × 4-wide loads).
# Then simd_horizontal_sum adds each accumulator's four lanes in lane
# order, the two partial sums are added (accum_A's first), and a scalar
# tail adds the remaining n % 8 elements one at a time. This order
# differs from a left-to-right loop over a, so the two results can
# differ in the last bits.
#
# scalar: double sum_A[4] = {0.0}, sum_B[4] = {0.0};
#         int q = 0;
#         for (; q <= n - 8; q += 8) {
#           for (int l = 0; l < 4; l++) {
#             sum_A[l] += a[q + l];      // lane l of accum_A
#             sum_B[l] += a[q + 4 + l];  // lane l of accum_B
#           }
#         }
#         double result = (((sum_A[0] + sum_A[1]) + sum_A[2]) + sum_A[3])
#                       + (((sum_B[0] + sum_B[1]) + sum_B[2]) + sum_B[3]);
#         for (; q < n; q++) { result += a[q]; }
# ---------------------------------------------------------------------------
def simd_array_sum(a: np.ndarray, n: int) -> float:
    """The sum of a[0..n-1] with two four-lane accumulators and a scalar tail (not a left-to-right sum).

    Translates: cosmolike/basics.c#simd_array_sum (3ab49b0)

    a: the input array, length n (need not be aligned); n: the number of elements to sum. Returns the sum.
    """
    # The accumulators (C lines 198-203).
    if accel.USE_NUMBA:  # the Numba kernel of the loops below (accel.py)
        return _simd_array_sum_nb(a, n)
    # setzero: all four lanes of accum_A start at 0.0; lane l collects
    # a[q + l] over the main-loop steps (scalar: sum_A[l] = 0.0)
    accum_A = simde.simde_mm256_setzero_pd()
    # setzero: accum_B likewise; lane l collects a[q + 4 + l]
    # (scalar: sum_B[l] = 0.0)
    accum_B = simde.simde_mm256_setzero_pd()

    # Main loop: process 8 doubles per iteration (C lines 205-213).
    q = 0
    while q <= n - 8:
        # loadu reads a[q..q+3] into lanes 0..3 (no 32-byte alignment
        # needed; q <= n - 8 keeps this step's eight reads inside a), and
        # add_pd adds lane by lane: sum_A[l] += a[q + l], l = 0..3
        accum_A = simde.simde_mm256_add_pd(accum_A, simde.simde_mm256_loadu_pd(a[q:]))
        # loadu reads a[q+4..q+7]; add_pd: sum_B[l] += a[q + 4 + l]
        accum_B = simde.simde_mm256_add_pd(accum_B, simde.simde_mm256_loadu_pd(a[q + 4:]))
        q += 8

    # The lanes, then the scalar tail: remaining 0-7 elements, one at a time (C lines 214-218).
    result = simd_horizontal_sum(accum_A) + simd_horizontal_sum(accum_B)
    while q < n:
        result += a[q]
        q += 1
    return result


@accel.njit_inline
def _simd_array_sum_nb(a, n):
    """Numba kernel of simd_array_sum (inlined into a kernel that calls it): lane m of accumulator A sums
    a[8p + m] and of B a[8p + 4 + m] in increasing p, then each accumulator's lanes ((0 + 1) + 2) + 3, A's total
    plus B's, and the scalar tail, as simd_array_sum and simd_horizontal_sum add them.

    Parameters: a [>= n]; n. Returns: the sum.
    """
    A0 = 0.0; A1 = 0.0; A2 = 0.0; A3 = 0.0
    B0 = 0.0; B1 = 0.0; B2 = 0.0; B3 = 0.0
    q = 0
    while q <= n - 8:
        A0 += a[q]; A1 += a[q + 1]; A2 += a[q + 2]; A3 += a[q + 3]
        B0 += a[q + 4]; B1 += a[q + 5]; B2 += a[q + 6]; B3 += a[q + 7]
        q += 8
    result = (A0 + A1 + A2 + A3) + (B0 + B1 + B2 + B3)
    while q < n:
        result += a[q]
        q += 1
    return result


# ---------------------------------------------------------------------------
# Allocate a GSL interpolation object using the globally configured
# interpolation scheme.
# ---------------------------------------------------------------------------
def malloc_gsl_interp(n: int) -> object:
    """A gsl_interp of the type Ntable.photoz_interpolation_type sets: 0 cubic spline, 1 linear, else Steffen.

    Translates: cosmolike/basics.c#malloc_gsl_interp (3ab49b0)

    n: number of data points the interpolation object must support (>= 2 for linear, >= 3 for cubic spline).
    Returns the gsl_interp; never None (stops the program on allocation failure).
    """
    # The type (C lines 238-247).
    if 0 == structs.Ntable.photoz_interpolation_type:
        result = gsl.gsl_interp_alloc(gsl.gsl_interp_cspline, n)
    elif 1 == structs.Ntable.photoz_interpolation_type:
        result = gsl.gsl_interp_alloc(gsl.gsl_interp_linear, n)
    else:
        result = gsl.gsl_interp_alloc(gsl.gsl_interp_steffen, n)

    # Allocation failed? (C lines 248-251).
    if result is None:
        log.log_fatal("array allocation failed"); raise SystemExit(1)
    return result


# ---------------------------------------------------------------------------
# Allocate a GSL spline object using the globally configured
# interpolation scheme.
#
# Behaves identically to malloc_gsl_interp() but returns a gsl_spline,
# which bundles the interpolation object together with copies of the
# data arrays for a more convenient evaluation interface.
# ---------------------------------------------------------------------------
def malloc_gsl_spline(n: int) -> object:
    """A gsl_spline of the type Ntable.photoz_interpolation_type sets, as malloc_gsl_interp (no caller).

    Translates: cosmolike/basics.c#malloc_gsl_spline (3ab49b0)

    n: number of data points the spline must support. Returns the gsl_spline; never None (stops the program on
    allocation failure).
    """
    # The type (C lines 271-280).
    if 0 == structs.Ntable.photoz_interpolation_type:
        result = gsl.gsl_spline_alloc(gsl.gsl_interp_cspline, n)
    elif 1 == structs.Ntable.photoz_interpolation_type:
        result = gsl.gsl_spline_alloc(gsl.gsl_interp_linear, n)
    else:
        result = gsl.gsl_spline_alloc(gsl.gsl_interp_steffen, n)

    # Allocation failed? (C lines 281-284).
    if result is None:
        log.log_fatal("array allocation failed"); raise SystemExit(1)
    return result


# ---------------------------------------------------------------------------
# Allocate a Gauss-Legendre integration table using GSL.
#
# Keep node generation and table ownership inside GSL. Callers cache this
# table, so allocation is preparation work rather than part of each integral.
# The wrapper only turns allocation failure into the same fatal error used
# by the other allocation helpers in this file.
# ---------------------------------------------------------------------------
def malloc_gslint_glfixed(n: int) -> object:
    """A GSL Gauss-Legendre table of n nodes; stops the program if the allocation fails.

    Translates: cosmolike/basics.c#malloc_gslint_glfixed (3ab49b0)

    n: number of quadrature points over the integration interval. Returns the gsl_integration_glfixed_table
    (released in C with gsl_integration_glfixed_table_free).
    """
    # The table (C lines 300-306).
    w = gsl.gsl_integration_glfixed_table_alloc(n)
    if w is None:
        log.log_fatal("array allocation failed")
        raise SystemExit(1)

    return w


# ---------------------------------------------------------------------------
# The malloc*d allocators: layout and ownership rules for all of them
#
# One block. Each allocator below makes a single posix_memalign call and
# returns the start of that block: the pointer tables (2D and higher)
# followed by the data.
#
# Padded rows. The data are stored as rows of the last index. Each row
# starts on a 64-byte boundary and is padded up to a multiple of 64 bytes:
# a row of ny doubles occupies nyp = 8*ceil(ny/8) doubles, so row i+1
# starts nyp (not ny) doubles after row i. The ny values of a row are
# contiguous; the block is not one flat array of nx*ny values. Pointer
# tables are padded as a whole, so each table and the data start on a
# 64-byte boundary. Exceptions: malloc2d_fftwp and malloc2d_ptr pad only
# the row-pointer table, and calloc1d does not round its size up.
#
# Padding stays uninitialized. posix_memalign does not zero memory, and
# zero2d/zero3d/zero4d zero only the logical values of each row, so no
# allocator or zeroing function writes the padding; code must not read
# it. A flat memset or memcpy over a 2D+ block is therefore wrong (see
# zero2d).
#
# One free. free(p) on the returned pointer releases the block, row
# pointers included. Rows are addresses inside the block, not separate
# allocations: never free a row, and free each block exactly once.
# (C lines 309-334)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Allocate a 4D array as a single 64-byte-aligned contiguous block with
# pointer indirection for convenient multi-index access (result[i][j][k][l]).
#
# All internal pointer arrays and the data region are padded to 64-byte
# boundaries, suitable for SIMD and cache-friendly access patterns.
# ---------------------------------------------------------------------------
def malloc4d(nx: int, ny: int, nz: int, nw: int) -> np.ndarray:
    """A 4D double array [nx][ny][nz][nw], uninitialized, rows of nw padded to a multiple of 8 doubles.

    Translates: cosmolike/basics.c#malloc4d (3ab49b0)

    nx, ny, nz, nw: the extents. Returns the (nx, ny, nz, nw) view of the padded block.
    """
    # The padded sizes of the three pointer tables and of a row (C lines 353-370).
    align = 64

    nxp = nx * SIZEOF_PTR
    if nxp % align != 0: nxp = nxp + (align - nxp % align)
    nxp = nxp // SIZEOF_PTR

    nxyp = nx * ny * SIZEOF_PTR
    if nxyp % align != 0: nxyp = nxyp + (align - nxyp % align)
    nxyp = nxyp // SIZEOF_PTR

    nxyzp = nx * ny * nz * SIZEOF_PTR
    if nxyzp % align != 0: nxyzp = nxyzp + (align - nxyzp % align)
    nxyzp = nxyzp // SIZEOF_PTR

    # each row of nw doubles, padded
    nwp = nw * SIZEOF_DOUBLE
    if nwp % align != 0: nwp = nwp + (align - nwp % align)
    nwp = nwp // SIZEOF_DOUBLE

    # One block (C lines 372-380): the pointer tables (nxp + nxyp + nxyzp pointers) are NumPy's strides; the data
    # are nx*ny*nz rows of nwp doubles.
    raw_block = np.empty((nx, ny, nz, nwp))
    if raw_block is None:
        log.log_fatal("posix_memalign failed in malloc4d")
        raise SystemExit(1)

    # The pointer tables (C lines 382-402): tab[i][j][k] = data + ((ny*i + j)*nz + k)*nwp, the strides of
    # raw_block; the view keeps the nw logical values of each row.
    # OpenMP: parallel for over i (C line 393)
    tab = raw_block[:, :, :, :nw]
    return tab


# ---------------------------------------------------------------------------
# Allocate a 3D array as a single 64-byte-aligned contiguous block with
# pointer indirection for convenient multi-index access (result[i][j][k]).
#
# All internal pointer arrays and the data region are padded to 64-byte
# boundaries, suitable for SIMD and cache-friendly access patterns.
# ---------------------------------------------------------------------------
def malloc3d(nx: int, ny: int, nz: int) -> np.ndarray:
    """A 3D double array [nx][ny][nz], uninitialized, rows of nz padded to a multiple of 8 doubles.

    Translates: cosmolike/basics.c#malloc3d (3ab49b0)

    nx, ny, nz: the extents (C ints: nx*ny is an int product, Tests to run 5 on the page). Returns the
    (nx, ny, nz) view of the padded block.
    """
    # The padded sizes of the two pointer tables and of a row (C lines 421-436).
    align = 64

    # first pointer table: nx double** pointers
    nxp = nx * SIZEOF_PTR
    if nxp % align != 0: nxp = nxp + (align - nxp % align)
    nxp = nxp // SIZEOF_PTR

    # second pointer table: nx*ny double* pointers
    # Question (see the page, Tests to run 5): nx*ny is an int product in C, which could overflow; not in Python.
    nxyp = nx * ny * SIZEOF_PTR
    if nxyp % align != 0: nxyp = nxyp + (align - nxyp % align)
    nxyp = nxyp // SIZEOF_PTR

    # each row of nz doubles, padded
    nzp = nz * SIZEOF_DOUBLE
    if nzp % align != 0: nzp = nzp + (align - nzp % align)
    nzp = nzp // SIZEOF_DOUBLE

    # One block (C lines 438-444): the pointer tables are NumPy's strides; the data are nx*ny rows of nzp doubles.
    raw_block = np.empty((nx, ny, nzp))
    if raw_block is None:
        log.log_fatal("posix_memalign failed in malloc3d"); raise SystemExit(1)

    # The pointer tables (C lines 446-457): tab[i][j] = data + nzp*(ny*i + j), the strides of raw_block; the view
    # keeps the nz logical values of each row.
    # OpenMP: parallel for over i (C line 447)
    tab = raw_block[:, :, :nz]
    return tab


# ---------------------------------------------------------------------------
# Allocate a 2D array of int as a single 64-byte-aligned contiguous block
# with pointer indirection for convenient multi-index access (result[i][j]).
#
# Both the row-pointer array and each row's data region are padded to
# 64-byte boundaries, suitable for SIMD and cache-friendly OpenMP access.
# Row pointers are wired up in parallel.
# ---------------------------------------------------------------------------
def malloc2d_int(nx: int, ny: int) -> np.ndarray:
    """A 2D int array [nx][ny], uninitialized, rows padded to a multiple of 16 ints (64 bytes).

    Translates: cosmolike/basics.c#malloc2d_int (3ab49b0)

    nx: number of rows; ny: number of columns (ints per row, before padding). Returns the (nx, ny) int32 view of
    the padded block.
    """
    # The padded sizes of the pointer table and of a row (C lines 476-482).
    align = 64
    nxp = nx * SIZEOF_PTR
    if nxp % align != 0: nxp = nxp + (align - nxp % align)
    nxp = nxp // SIZEOF_PTR
    nyp = ny * SIZEOF_INT
    if nyp % align != 0: nyp = nyp + (align - nyp % align)
    nyp = nyp // SIZEOF_INT

    # One block (C lines 483-488): the row pointers are NumPy's strides; the data are nx rows of nyp ints.
    raw_block = np.empty((nx, nyp), dtype=np.int32)
    if raw_block is None:
        log.log_fatal("array allocation failed (malloc2d_int)"); raise SystemExit(1)

    # The row pointers (C lines 489-496): tab[i] = data + i*nyp; the view keeps the ny logical values of each row.
    # OpenMP: parallel for over i (C line 490)
    # with padding, we need to use the byte-level cast
    # (char*) raw_block + nxp*sizeof(int*) to get the exact padded offset
    tab = raw_block[:, :ny]
    return tab


# ---------------------------------------------------------------------------
# Allocate a 2D array of double as a single 64-byte-aligned contiguous
# block with pointer indirection for convenient multi-index access
# (result[i][j]).
#
# Both the row-pointer array and each row's data region are padded to
# 64-byte boundaries, suitable for SIMD and cache-friendly access patterns.
# ---------------------------------------------------------------------------
def malloc2d(nx: int, ny: int) -> np.ndarray:
    """A 2D double array [nx][ny], uninitialized, rows padded to a multiple of 8 doubles: the "malloc2d layout".

    Translates: cosmolike/basics.c#malloc2d (3ab49b0)

    nx: number of rows; ny: number of columns (doubles per row, before padding). Returns the (nx, ny) view of the
    padded block.
    """
    # The padded sizes of the pointer table and of a row (C lines 515-523).
    align = 64

    nxp = nx * SIZEOF_PTR
    if nxp % align != 0: nxp = nxp + (align - nxp % align)
    nxp = nxp//SIZEOF_PTR

    nyp = ny * SIZEOF_DOUBLE
    if nyp % align != 0: nyp = nyp + (align - nyp % align)
    nyp = nyp//SIZEOF_DOUBLE

    # One block (C lines 525-530): the row pointers are NumPy's strides; the data are nx rows of nyp doubles.
    raw_block = np.empty((nx, nyp))
    if raw_block is None:
        log.log_fatal("posix_memalign failed for malloc2d"); raise SystemExit(1)

    # The row pointers (C lines 532-539): tab[i] = data + i*nyp; the view keeps the ny logical values of each row.
    # OpenMP: parallel for over i (C line 533)
    # with padding, the byte-level cast (char*) raw_block plus
    # nxp*sizeof(double*) bytes gives the exact padded start of the data
    tab = raw_block[:, :ny]
    return tab


# ---------------------------------------------------------------------------
# Allocate a 1D array of int as a single 64-byte-aligned contiguous block.
#
# The total allocation is padded to a 64-byte boundary, suitable for
# SIMD and cache-friendly access patterns.
# ---------------------------------------------------------------------------
def malloc1d_int(nx: int) -> np.ndarray:
    """An int vector of nx elements, uninitialized, its size rounded up to 64 bytes.

    Translates: cosmolike/basics.c#malloc1d_int (3ab49b0)

    nx: number of int elements to allocate. Returns the int32 view of the nx logical elements.
    """
    # The rounded size, the block (C lines 555-562).
    align = 64
    nxp = nx * SIZEOF_INT
    if nxp % align != 0: nxp = nxp + (align - nxp % align)
    vec = np.empty(nxp // SIZEOF_INT, dtype=np.int32)
    if vec is None:
        log.log_fatal("array allocation failed (malloc1d_int)"); raise SystemExit(1)
    return vec[:nx]


# ---------------------------------------------------------------------------
# Allocate a 1D array of double as a single 64-byte-aligned contiguous
# block.
#
# The total allocation is padded to a 64-byte boundary, suitable for
# SIMD and cache-friendly access patterns.
# ---------------------------------------------------------------------------
def malloc1d(nx: int) -> np.ndarray:
    """A double vector of nx elements, uninitialized, its size rounded up to 64 bytes.

    Translates: cosmolike/basics.c#malloc1d (3ab49b0)

    nx: number of double elements to allocate. Returns the view of the nx logical elements.
    """
    # The rounded size, the block (C lines 578-585).
    align = 64
    nxp = nx * SIZEOF_DOUBLE
    if nxp % align != 0: nxp = nxp + (align - nxp % align)
    vec = np.empty(nxp // SIZEOF_DOUBLE)
    if vec is None:
        log.log_fatal("array allocation failed (malloc1d)"); raise SystemExit(1)
    return vec[:nx]


# ---------------------------------------------------------------------------
# Allocate a 1D array of double as a single 64-byte-aligned contiguous
# block, zero-initialized.
#
# The block starts on a 64-byte boundary, but unlike malloc1d its size
# is not rounded up: exactly nx doubles, all set to zero before
# returning.
# ---------------------------------------------------------------------------
def calloc1d(nx: int) -> np.ndarray:
    """A zeroed double vector of exactly nx elements.

    Translates: cosmolike/basics.c#calloc1d (3ab49b0)

    nx: number of double elements to allocate. Returns the array.
    """
    # The block, then memset (C lines 602-607).
    vec = np.empty(nx)
    if vec is None:
        log.log_fatal("array allocation failed (calloc1d)"); raise SystemExit(1)
    vec[:nx] = 0.0  # memset(vec, 0, sizeof(double) * nx)
    return vec


# ---------------------------------------------------------------------------
# Allocate a 2D array of fftw_complex as a single 64-byte-aligned
# contiguous block with pointer indirection for convenient multi-index
# access (result[i][j]).
#
# Both the row-pointer array and each row's data region are padded to
# 64-byte boundaries, suitable for SIMD, cache-friendly access, and
# FFTW alignment requirements.
# ---------------------------------------------------------------------------
def malloc2d_fftwc(nx: int, ny: int) -> np.ndarray:
    """A 2D fftw_complex array [nx][ny], uninitialized, rows padded to a multiple of 4 complex values (64 bytes).

    Translates: cosmolike/basics.c#malloc2d_fftwc (3ab49b0)

    nx: number of rows; ny: number of columns (fftw_complex per row, before padding). Returns the (nx, ny, 2)
    float64 view of the padded block, [i][j][0] the real part and [i][j][1] the imaginary part.
    """
    # The padded sizes of the pointer table and of a row (C lines 627-635).
    align = 64

    nxp = nx * SIZEOF_PTR
    if nxp % align != 0: nxp = nxp + (align - nxp % align)
    nxp = nxp // SIZEOF_PTR

    nyp = ny * SIZEOF_FFTW_COMPLEX
    if nyp % align != 0: nyp = nyp + (align - nyp % align)
    nyp = nyp // SIZEOF_FFTW_COMPLEX

    # One block (C lines 637-643): the row pointers are NumPy's strides; the data are nx rows of nyp fftw_complex.
    raw_block = np.empty((nx, nyp, 2))
    if raw_block is None:
        log.log_fatal("array allocation failed (malloc2d_fftwc)")
        raise SystemExit(1)

    # The row pointers (C lines 645-652): tab[i] = data + i*nyp; the view keeps the ny logical values of each row.
    tab = raw_block[:, :ny, :]
    return tab


# ---------------------------------------------------------------------------
# Allocate a 2D array of fftw_plan as a single 64-byte-aligned contiguous
# block with pointer indirection for convenient multi-index access
# (result[i][j]).
#
# The row-pointer array is padded to a 64-byte boundary. The data region
# is not padded per-row, so plans are stored densely after the pointer
# block.
#
# Note that individual fftw_plan handles may need to be destroyed with
# fftw_destroy_plan() before freeing the container.
# ---------------------------------------------------------------------------
def malloc2d_fftwp(nx: int, ny: int) -> np.ndarray:
    """A 2D array [nx][ny] of fftw_plan handles, rows not padded (no caller).

    Translates: cosmolike/basics.c#malloc2d_fftwp (3ab49b0)

    nx: number of rows; ny: number of columns (fftw_plan per row). Returns an (nx, ny) object array of None.
    """
    # The padded size of the pointer table (C lines 674-678).
    align = 64

    nxp = nx * SIZEOF_PTR
    if nxp % align != 0: nxp = nxp + (align - nxp % align)
    nxp = nxp // SIZEOF_PTR

    # One block (C lines 680-686): the row pointers are NumPy's strides; the data are nx*ny plans, dense.
    raw_block = np.empty((nx, ny), dtype=object)
    if raw_block is None:
        log.log_fatal("array allocation failed (malloc2d_fftwp)")
        raise SystemExit(1)

    # The row pointers (C lines 688-695): tab[i] = data + i*ny.
    tab = raw_block
    return tab


# ---------------------------------------------------------------------------
# Allocate a 2D array of double* pointers as a single 64-byte-aligned
# contiguous block with pointer indirection for convenient multi-index
# access (result[i][j]).
#
# The row-pointer array is padded to a 64-byte boundary. Each entry
# result[i][j] is a double* that the caller can later point at an
# independently allocated data buffer.
#
# Buffers that the caller attaches to the entries are separate
# allocations, freed separately by their owner.
# ---------------------------------------------------------------------------
def malloc2d_ptr(nx: int, ny: int) -> np.ndarray:
    """A 2D array [nx][ny] of double* entries, which the caller points at arrays it owns; rows not padded.

    Translates: cosmolike/basics.c#malloc2d_ptr (3ab49b0)

    nx: number of rows; ny: number of columns (double* pointers per row). Returns an (nx, ny) object array of None,
    each entry to be set to an array.
    """
    # The padded size of the pointer table (C lines 717-721).
    align = 64

    nxp = nx * SIZEOF_PTR
    if nxp % align != 0: nxp = nxp + (align - nxp % align)
    nxp = nxp // SIZEOF_PTR

    # One block (C lines 723-729): the row pointers are NumPy's strides; the data are nx*ny pointers, dense.
    raw_block = np.empty((nx, ny), dtype=object)
    if raw_block is None:
        log.log_fatal("array allocation failed (malloc2d_ptr)")
        raise SystemExit(1)

    # The row pointers (C lines 731-738): tab[i] = data + i*ny.
    tab = raw_block
    return tab


# ---------------------------------------------------------------------------
# Allocate a 3D array of double complex as a single 64-byte-aligned
# contiguous block with pointer indirection for convenient multi-index
# access (result[i][j][k]).
#
# All three indirection levels (the row-pointer array, the second-level
# pointer array, and each row's data region) are independently padded to
# 64-byte boundaries, suitable for SIMD and cache-friendly access
# patterns.
# ---------------------------------------------------------------------------
def malloc3d_complex(nx: int, ny: int, nz: int) -> np.ndarray:
    """A 3D double complex array [nx][ny][nz], uninitialized, rows padded to a multiple of 4 values (64 bytes).

    Translates: cosmolike/basics.c#malloc3d_complex (3ab49b0)

    nx, ny, nz: the extents (nz complex elements, before padding). Returns the (nx, ny, nz) complex128 view of the
    padded block.
    """
    # The padded sizes of the two pointer tables and of a row (C lines 760-772).
    align = 64

    nxp = nx * SIZEOF_PTR
    if nxp % align != 0: nxp = nxp + (align - nxp % align)
    nxp = nxp // SIZEOF_PTR

    s2p = nx * ny * SIZEOF_PTR
    if s2p % align != 0: s2p = s2p + (align - s2p % align)
    s2p = s2p // SIZEOF_PTR

    nzp = nz * SIZEOF_DOUBLE_COMPLEX
    if nzp % align != 0: nzp = nzp + (align - nzp % align)
    nzp = nzp // SIZEOF_DOUBLE_COMPLEX

    # One block (C lines 774-781): the pointer tables are NumPy's strides; the data are nx*ny rows of nzp values.
    raw_block = np.empty((nx, ny, nzp), dtype=np.complex128)
    if raw_block is None:
        log.log_fatal("array allocation failed (malloc3d_complex)")
        raise SystemExit(1)

    # The pointer tables (C lines 783-796): tab[i][j] = data + (ny*i + j)*nzp; the view keeps the nz logical values.
    tab = raw_block[:, :, :nz]
    return tab


# ---------------------------------------------------------------------------
# Return the smaller of two doubles.
# ---------------------------------------------------------------------------
def fmin(a: float, b: float) -> float:
    """min(a, b), shadowing the C library's fmin: NaN when b is NaN.

    Translates: cosmolike/basics.c#fmin (3ab49b0)

    a, b: the values. Returns the smaller.
    """
    # (C line 807).
    return a if a < b else b


# ---------------------------------------------------------------------------
# Return the larger of two doubles.
# ---------------------------------------------------------------------------
def fmax(a: float, b: float) -> float:
    """max(a, b), shadowing the C library's fmax: NaN when b is NaN.

    Translates: cosmolike/basics.c#fmax (3ab49b0)

    a, b: the values. Returns the larger.
    """
    # (C line 818).
    return a if a > b else b


# Static locals of set_bin_average (C lines 842-845).
_set_bin_average_P = None
_set_bin_average_xminmax = None
_set_bin_average_ntheta = 0
_set_bin_average_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)


# ---------------------------------------------------------------------------
# Return precomputed Legendre polynomial values and derivatives at the
# angular bin edges for a given angular bin and multipole.
#
# On first call (or when Ntable.Ntheta or Ntable.random changes), this
# function allocates and caches Legendre polynomials P_l(x) and their
# derivatives dP_l(x)/dx evaluated at the cosines of the log-spaced
# angular bin edges [theta_min, theta_max] for all bins and multipoles
# up to Ntable.LMAX. Subsequent calls with unchanged parameters return
# cached values without recomputation.
#
# The angular bins are log-spaced between Ntable.vt[RANGE_MIN] and Ntable.vt[RANGE_MAX].
# The range is not a cache key here: init_binning_real_space
# (generic_interface.cpp) redraws Ntable.random when Ntheta or the range
# changes, which rebuilds this table and every kernel built from it.
# ---------------------------------------------------------------------------
def set_bin_average(i_theta: int, j_L: int) -> bin_avg:
    """The edge cosines of angular bin i_theta and P_l, dP_l/dx at both edges for l = j_L, from a cached table.

    Translates: cosmolike/basics.c#set_bin_average (3ab49b0)

    i_theta: angular bin index, in [0, Ntable.Ntheta); j_L: multipole index, in [0, Ntable.LMAX]. Returns a bin_avg.
    """
    global _set_bin_average_P, _set_bin_average_xminmax, _set_bin_average_ntheta

    # Binning set? (C lines 847-849).
    if structs.Ntable.Ntheta == 0:
        log.log_fatal("Ntable.Ntheta not initialized"); raise SystemExit(1)

    # Rebuild the table when Ntheta or the cache key changes (C lines 850-858).
    # Question (see the page, Tests to run 2): two threads may rebuild the static table at once in C; the loops
    # run in order here.
    if (_set_bin_average_P is None or (_set_bin_average_ntheta != structs.Ntable.Ntheta)
            or fdiff2(_set_bin_average_cache[0], structs.Ntable.random)):
        if _set_bin_average_P is not None:
            # free(P): nothing in Python
            _set_bin_average_P = None
        if _set_bin_average_xminmax is not None:
            # free(xminmax): nothing in Python
            _set_bin_average_xminmax = None

        # The tables (C lines 859-864).
        # Legendre computes l=0,...,lmax (inclusive)
        _set_bin_average_P = malloc3d(4, structs.Ntable.Ntheta, structs.Ntable.LMAX+1)
        Pmin = _set_bin_average_P[0]; Pmax = _set_bin_average_P[1]
        dPmin = _set_bin_average_P[2]; dPmax = _set_bin_average_P[3]

        _set_bin_average_xminmax = malloc2d(2, structs.Ntable.Ntheta)
        xminmax = _set_bin_average_xminmax

        # The cosines of the log-spaced edges (C lines 866-870).
        logdt = (math.log(structs.Ntable.vt[structs.RANGE_MAX])
                 - math.log(structs.Ntable.vt[structs.RANGE_MIN]))/structs.Ntable.Ntheta
        for i in range(structs.Ntable.Ntheta):
            xminmax[0][i] = math.cos(math.exp(math.log(structs.Ntable.vt[structs.RANGE_MIN]) + (i + 0.)*logdt))
            xminmax[1][i] = math.cos(math.exp(math.log(structs.Ntable.vt[structs.RANGE_MIN]) + (i + 1.)*logdt))

        # P_l and dP_l/dx at both edges of each bin (C lines 872-893).
        # OpenMP: parallel for over i (C line 872)
        for i in range(structs.Ntable.Ntheta):
            if math.fabs(xminmax[0][i]) > 1:
                log.log_fatal("logical error: Legendre argument xmin = %.3e>1", xminmax[0][i])
                raise SystemExit(1)
            if math.fabs(xminmax[1][i]) > 1:
                log.log_fatal("logical error: Legendre argument xmax = %.3e>1", xminmax[1][i])
                raise SystemExit(1)

            status = \
                gsl.gsl_sf_legendre_Pl_deriv_array(structs.Ntable.LMAX, xminmax[0][i], Pmin[i], dPmin[i])
            if status:
                log.log_fatal(gsl.gsl_strerror(status)); raise SystemExit(1)
            status = \
                gsl.gsl_sf_legendre_Pl_deriv_array(structs.Ntable.LMAX, xminmax[1][i], Pmax[i], dPmax[i])
            if status:
                log.log_fatal(gsl.gsl_strerror(status)); raise SystemExit(1)

        # The keys (C lines 894-895).
        _set_bin_average_ntheta = structs.Ntable.Ntheta
        _set_bin_average_cache[0] = structs.Ntable.random

    # The indices (C lines 897-904).
    # Question (see the page, Tests to run 3): negative i_theta or j_L are not checked; in C they read before the
    # table, in Python from its end.
    if not (i_theta < structs.Ntable.Ntheta):
        log.log_fatal("bad i_theta index")
        raise SystemExit(1)
    if j_L > structs.Ntable.LMAX:
        log.log_fatal("bad j_L index")
        raise SystemExit(1)

    # The result (C lines 905-912).
    P = _set_bin_average_P
    xminmax = _set_bin_average_xminmax
    r = bin_avg()
    r.xmin = xminmax[0][i_theta]
    r.xmax = xminmax[1][i_theta]
    r.Pmin = P[0][i_theta][j_L]
    r.Pmax = P[1][i_theta][j_L]
    r.dPmin = P[2][i_theta][j_L]
    r.dPmax = P[3][i_theta][j_L]
    return r


def _set_bin_average_rows(ntheta: int, lmax: int, Pmin: np.ndarray, Pmax: np.ndarray, dPmin: np.ndarray,
                          dPmax: np.ndarray) -> None:
    """Not in the C: the values set_bin_average(i, l) returns for every bin i < ntheta and l <= lmax, copied from its
    table in one step per row, for the Numba path of the real-space functions (cosmo2D.xi_pm_tomo, w_gammat_tomo,
    w_gg_tomo), which otherwise call it once per (i, l). The table must already be current (a call of
    set_bin_average first); dPmin and dPmax may be None, when only P_l is needed.

    ntheta, lmax: the extents; Pmin, Pmax, dPmin, dPmax: [ntheta][lmax+1] outputs, written in place.
    """
    P = _set_bin_average_P
    if (P is None or _set_bin_average_ntheta != ntheta or ntheta > structs.Ntable.Ntheta
            or lmax > structs.Ntable.LMAX):
        log.log_fatal("_set_bin_average_rows: the table of set_bin_average is not built for these extents")
        raise SystemExit(1)
    for k, out in enumerate((Pmin, Pmax, dPmin, dPmax)):
        if out is not None:
            for i in range(ntheta):
                out[i][:lmax + 1] = P[k][i][:lmax + 1]


# ---------------------------------------------------------------------------
# Perform 1D linear interpolation on a uniformly spaced grid.
#
# Values outside the grid domain are handled by constant extrapolation
# (clamped to the nearest boundary value).
# ---------------------------------------------------------------------------
def interpol1d(f: np.ndarray, n: int, a: float, b: float, dx: float, x: float) -> float:
    """Linear interpolation on a uniform grid starting at a with spacing dx, constant beyond both ends.

    Translates: cosmolike/basics.c#interpol1d (3ab49b0)

    f: data array of length n; n: number of grid points; a: grid lower bound (x value of f[0]); b: grid upper
    bound (unused; kept for API symmetry); dx: uniform grid spacing; x: query point. Returns the interpolated value.
    """
    # Below, beyond, or inside the grid (C lines 930-944).
    if x < a:
        ans = f[0]  # constant extrapolation
    else:
        r = (x - a) / dx
        i = int(math.floor(r))
        if i + 1 >= n:
            ans = f[n-1]  # constant extrapolation
        else:
            ans = (r - i) * (f[i + 1] - f[i]) + f[i]
    return ans


# Not in the C: interpol1d is pure, so it is its own twin, compiled into the Numba kernels that call it (accel.py).
_interpol1d_nb = accel.njit_inline(interpol1d)


# The input has one coordinate per cell, not an explicit final edge.
# Infer the missing outer edge from its nearest spacing; midpoint inputs
# also need half-spacing caps at both ends.
def histogram_bin_edge(z: np.ndarray, nbins: int, k: int, convention: int) -> float:
    """Edge k (0 to nbins) of a histogram given by left edges (convention 0) or by centres (1).

    Translates: cosmolike/basics.c#histogram_bin_edge (3ab49b0)

    z: input left edges or centres; nbins: number of input cells; k: requested edge, 0 .. nbins; convention:
    0 left edges, 1 centres. Returns the edge.
    """
    # Centres (C lines 957-967).
    # Question (see the page, Tests to run 4): with nbins = 1, z[k - 2] and z[1] are out of range (in C a read
    # outside the array; in Python z[-1], the last element, or an IndexError).
    if 1 == convention:
        if 0 == k:
            return z[0] - 0.5 * (z[1] - z[0])

        if nbins == k:
            return z[k - 1] + 0.5 * (z[k - 1] - z[k - 2])

        return z[k - 1] + 0.5 * (z[k] - z[k - 1])

    # Left edges (C line 969).
    return z[k] if (k < nbins) else z[k - 1] + (z[k - 1] - z[k - 2])


# ---------------------------------------------------------------------------
# A constant input density h_k contributes h_k times its overlap width
# to each uniform output cell J. Thus its new constant density is
#
#   y_J = sum_k h_k * length(J intersect bin_k) / (width(J) * norm),
#   norm = sum_k h_k * width(bin_k).
#
# Summing y_J * width(J) gives one: the output cells partition exactly
# the same support. Nonnegative inputs stay nonnegative. Inside an input
# cell this just repeats its density; a crossing cell averages its pieces.
# That crossing can redistribute mass across an original edge, so only
# the total probability is exactly conserved for arbitrary input edges.
# Refinement reduces the width over which that redistribution occurs.
#
# Each thread walks one histogram from left to right; no binary search
# or temporary allocation is needed. The serial sums within each row
# keep results independent of the number of threads.
# ---------------------------------------------------------------------------
def histogram_upsample_uniform(edges: np.ndarray, hist: np.ndarray, nhist: int, nbins: int, nfine: int,
                               table: np.ndarray) -> None:
    """Resample nhist piecewise-constant densities onto nfine uniform cells, conserving the area, normalized.

    Translates: cosmolike/basics.c#histogram_upsample_uniform (3ab49b0)

    edges: original cell edges, nbins+1; hist: original densities, nhist x nbins; nhist: independent tomographic
    histograms; nbins: original redshift cells; nfine: uniform output cells; table: caller-owned
    [nhist+1][nfine+1], written in place (rows 0 .. nhist-1 the densities, row nhist the nfine+1 edges).
    Returns nothing.
    """
    # The edges (C lines 999-1010).
    for k in range(nbins):
        if not math.isfinite(edges[k]) or not (edges[k + 1] > edges[k]):
            log.log_fatal("n(z) edges must be finite and strictly increasing (cell %d)",
                          k)
            raise SystemExit(1)

    if not math.isfinite(edges[nbins]):
        log.log_fatal("n(z) final edge must be finite")
        raise SystemExit(1)

    # The fine edges (C lines 1012-1021).
    dx = (edges[nbins] - edges[0]) / nfine
    fine = table[nhist]

    for j in range(nfine):
        fine[j] = edges[0] + j * dx

    # Copy the last edge exactly: rounding in edges[0] + nfine * dx must
    # not make the overlap walk extend beyond the original histogram.
    fine[nfine] = edges[nbins]

    # Each histogram (C lines 1023-1064).
    # OpenMP: parallel for over i, schedule(static) (C line 1023)
    for i in range(nhist):
        h = hist[i]
        y = table[i]

        # Normalize using the original cell widths. Interpolated sample
        # sums would give the wrong total for irregularly spaced input bins.
        norm = 0.0
        for k in range(nbins):
            norm += h[k] * (edges[k + 1] - edges[k])

        if not (norm > 0.0) or not math.isfinite(norm):
            log.log_fatal("zero/negative/nonfinite n(z) normalization for bin %d", i)
            raise SystemExit(1)

        # Walk both ordered grids together. Keep k between output cells:
        # a narrow output cell can stay in the same original bin, while a
        # wide one collects several partial-bin areas without searching.
        k = 0
        for j in range(nfine):
            left = fine[j]
            area = 0.0

            while left < fine[j + 1]:
                while k + 1 < nbins and edges[k + 1] <= left:
                    k += 1

                # Stop at whichever boundary comes first. The next iteration
                # either advances the original bin or finishes this output cell.
                right = fmin(edges[k + 1], fine[j + 1])
                area += h[k] * (right - left)
                left = right

            # Store a density, not a probability: dividing by this cell
            # width makes its integral recover the collected normalized area.
            y[j] = area / ((fine[j + 1] - fine[j]) * norm)


# ---------------------------------------------------------------------------
# Natural cubic spline coefficients on a uniform grid.
#
# DERIVATION:
#   A cubic spline S_i(x) = y_i + b_i·δ + c_i·δ^2 + d_i·δ^3 on each
#   interval [x_i, x_{i+1}] (where δ = x − x_i) must satisfy:
#     (1) interpolation:  S_i(x_i) = y_i,  S_i(x_{i+1}) = y_{i+1}
#     (2) C1 continuity:  S_i'(x_{i+1}) = S_{i+1}'(x_{i+1})
#     (3) C2 continuity:  S_i''(x_{i+1}) = S_{i+1}''(x_{i+1})
#
#   Conditions (1) and (3) give b_i and d_i in terms of the c's; then
#   condition (2) yields a tridiagonal system for the c_i coefficients
#   (second derivatives / 2). For general spacing h_i = x_{i+1} − x_i:
#
#     h_{i-1} c_{i-1} + 2(h_{i-1} + h_i) c_i + h_i c_{i+1}
#       = 3 [(y_{i+1} − y_i)/h_i − (y_i − y_{i-1})/h_{i-1}]
#
#   For a uniform grid (h_i = dx for all i), this simplifies to:
#
#     dx · c_{i-1} + 4·dx · c_i + dx · c_{i+1} = (3/dx)(y_{i-1} − 2y_i + y_{i+1})
#
#   Dividing through by dx gives the symmetric tridiagonal system:
#
#     [1  4  1] [c_1, ..., c_{n-2}]^T = (3/dx^2) [y_0−2y_1+y_2, ..., y_{n-3}−2y_{n-2}+y_{n-1}]^T
#
#   with natural boundary conditions c_0 = c_{n-1} = 0.
#
# ALGORITHM:
#   Thomas algorithm (forward elimination + back substitution) for
#   symmetric tridiagonal systems. Subdiagonal = superdiagonal = 1,
#   diagonal = 4. The multiplier m_i = 1/(4 − m_{i-1}) converges
#   quickly to 1/(4 − 1/(4 − ...)) ≈ 0.268 (the continued fraction).
#
#   Forward sweep:  c_i = (rhs_i − c_{i-1}) · m_i
#   Back substitution:  c_i -= m_i · c_{i+1}
#
#   Cost: O(n) time, O(n) scratch space. Called once per cache rebuild.
# ---------------------------------------------------------------------------
def spline_coeffs_uniform(y: np.ndarray, n: int, dx: float, c: np.ndarray) -> None:
    """The coefficients c_i = S''(x_i)/2 of the natural cubic spline through y on a uniform grid.

    Translates: cosmolike/basics.c#spline_coeffs_uniform (3ab49b0)

    y: function values on the uniform grid (length n); n: number of grid points; dx: uniform grid spacing;
    c: output, spline coefficients (length n), with c[0] = c[n-1] = 0, written in place. Returns nothing.
    """
    # Thomas algorithm on the system derived in the header: every
    # interior row reads c_{i-1} + 4 c_i + c_{i+1} = rhs_i with
    # rhs_i = (3/dx^2)(y_{i-1} - 2 y_i + y_{i+1}), and the natural
    # boundaries pin c_0 = c_{n-1} = 0 (C lines 1118-1126).
    scratch = np.empty(n)  # malloc
    inv_dx2 = 3.0 / (dx * dx)  # the right side's scale

    c[0] = 0.0        # natural boundary: S'' = 0 at the first node
    scratch[0] = 0.0  # row 1 has no subdiagonal term to eliminate

    # Forward elimination. After this loop, scratch[i] holds the
    # multiplier m_i = 1/(4 - m_{i-1}) (the off-diagonals are 1, so
    # m_{i-1} is also the eliminated subdiagonal's weight), and c[i]
    # holds the partially solved value (rhs_i - c_{i-1}) m_i (C lines 1128-1139).
    for i in range(1, n - 1):
        # second difference of y: the discrete curvature driving S''
        rhs = inv_dx2 * (y[i-1] - 2.0 * y[i] + y[i+1])
        m = 1.0 / (4.0 - scratch[i-1])
        c[i] = (rhs - c[i-1]) * m
        scratch[i] = m
    c[n-1] = 0.0  # natural boundary: S'' = 0 at the last node

    # Back substitution: remove each row's superdiagonal term (weight
    # m_i after elimination), last interior row first (C lines 1141-1147).
    for i in range(n - 2, 0, -1):
        c[i] -= scratch[i] * c[i+1]

    # free(scratch): nothing in Python
    scratch = None


# ---------------------------------------------------------------------------
# Preserve an Akima curve on a nested uniform lookup grid. GSL prepares
# the slopes on knots x[k] = k. On coarse interval k, with u in [0,1],
#
#   S(u) = y[k] + B*u + C*u^2 + D*u^3,
#   B = S'(k), C = 3*(y[k+1]-y[k]) - 2*B - S'(k+1),
#   D = B + S'(k+1) - 2*(y[k+1]-y[k]).
#
# Substitute u = u0 + t/refine for each fine interval. Its coefficients
# are S(u0), S'(u0)/refine, S''(u0)/(2*refine^2), D/refine^3.
# This is the same polynomial, not a second fit: a natural-cubic refit
# would impose C2 continuity that Akima need not satisfy and can ring.
# The hot reader uses fractional fine-grid t and three Horner steps.
#
# The caller caches the GSL object and arrays, and threads independent
# rows. Only this preparation touches GSL; runtime lookup uses no search.
# ---------------------------------------------------------------------------
def akima_upsample_uniform(x: np.ndarray, y: np.ndarray, n: int, refine: int, spline: object, out: np.ndarray,
                           coeff: np.ndarray) -> None:
    """Write GSL's Akima curve through coarse knots 0..n-1 onto a grid refine times finer: values and the three
    Horner coefficients of each fine cell.

    Translates: cosmolike/basics.c#akima_upsample_uniform (3ab49b0)

    x: coarse knots 0, 1, ..., n-1; y: coarse values; n: coarse node count; refine: integer subdivisions per
    coarse interval; spline: caller-owned Akima gsl_spline of size n; out: fine values, (n-1)*refine+1 entries,
    written in place; coeff: three rows (linear, quadratic, and cubic), written in place. Returns nothing.
    """
    # Prepare GSL's spline (C lines 1177-1183).
    if refine < 1 or gsl.gsl_spline_init(spline, x, y, n) != gsl.GSL_SUCCESS:
        log.log_fatal("Akima preparation failed (n=%d, refinement=%d)", n, refine)
        raise SystemExit(1)

    accel = gsl.gsl_interp_accel()  # gsl_interp_accel accel = {0}
    inv = 1.0 / refine

    # Endpoint derivatives determine each Hermite cubic. Reuse the right
    # derivative as the next interval's left derivative, avoiding a repeat
    # GSL evaluation at their shared knot (C lines 1185-1208).
    left = gsl.gsl_spline_eval_deriv(spline, x[0], accel)
    for k in range(n - 1):
        right = gsl.gsl_spline_eval_deriv(spline, x[k + 1], accel)
        delta = y[k + 1] - y[k]
        c = 3.0 * delta - 2.0 * left - right
        d = left + right - 2.0 * delta

        # Translate and rescale the same polynomial onto each fine cell.
        # These are exact coefficient transformations, not another fit.
        for q in range(refine):
            j = k * refine + q
            u = q * inv

            out[j] = y[k] + u * (left + u * (c + u * d))
            coeff[0][j] = (left + u * (2.0 * c + 3.0 * u * d)) * inv
            coeff[1][j] = (c + 3.0 * u * d) * inv * inv
            coeff[2][j] = d * inv * inv * inv

        left = right

    # The last node supplies the final endpoint value, but starts no
    # interval. Zero its unused coefficient slots to keep storage defined (C lines 1210-1217).
    last = (n - 1) * refine
    out[last] = y[n - 1]

    for p in range(3):
        coeff[p][last] = 0.0


# ---------------------------------------------------------------------------
# Natural bicubic upsampling between two uniform 2D grids.
#
# The 2D version of the 1D strategy (spline_coeffs_uniform + the
# direct-index Horner evaluation): a coarse table zc, exact at its
# nxc x nyc nodes, fills a dense table zf at nxf x nyf nodes. Both
# grids are uniform along each axis and share their endpoints - that
# is the contract that makes every interval lookup pure arithmetic
# (one multiply + one cast, no search).
#
# A tensor-product bicubic spline separates into two 1D passes:
#
#   pass 1 (along y): each coarse row -> 1D natural cubic spline
#     -> evaluated at the nyf fine columns -> tmp[nxc][nyf]
#   pass 2 (along x): each fine column of tmp -> 1D natural cubic
#     spline -> evaluated at the nxf fine rows -> zf[nxf][nyf]
#
# The passes commute in exact arithmetic (both orders give the unique
# tensor-product interpolant), so the order is a convention. Each 1D
# piece is the house machinery: c_q = S''(x_q)/2 from the [1 4 1]
# tridiagonal system (derived and solved by forward elimination +
# back substitution in spline_coeffs_uniform's header), then the cubic
#
#   S(x_q + dx) = y_q + b dx + c_q dx^2 + d dx^3
#     with d = (c_{q+1} - c_q) / (3 h)
#     and  b = (y_{q+1} - y_q)/h - h (c_{q+1} + 2 c_q)/3
#
# in Horner form, b and d computed once per coarse interval. The fine
# spacings follow from the shared endpoints (dxf = dxc (nxc-1)/(nxf-1))
# and the interval index is clamped onto the last interval against a
# 1-ulp overshoot of the shared top endpoint, as in the 1D consumers.
#
# tmp is row-major [x][y], so the x direction is strided in memory:
# pass 2 runs row-wise, every step one contiguous loop over the nyf
# fine columns (SIMDe, 4 doubles per operation, plus a scalar tail).
#
# Cost: O(nxc (nyc + nyf) + nyf (nxc + nxf)) time; O(nxc nyf) scratch
# as one 4 x nxc x nyf block plus O(nxc + nyc + nyf) small arrays.
# Called once per cache rebuild.
# ---------------------------------------------------------------------------
def spline2d_upsample_uniform(zc: np.ndarray, nxc: int, nyc: int, dxc: float, dyc: float, zf: np.ndarray, nxf: int,
                              nyf: int) -> None:
    """The tensor-product natural bicubic spline of a coarse table zc[nxc][nyc], evaluated on a fine grid
    zf[nxf][nyf] with the same endpoints: along y, then along x (vectorized over columns with SIMDe).

    Translates: cosmolike/basics.c#spline2d_upsample_uniform (3ab49b0)

    zc: coarse table [nxc][nyc] (malloc2d layout); nxc, nyc: coarse node counts (>= 4 each, not checked);
    dxc, dyc: coarse grid spacings along x and y; zf: output fine table [nxf][nyf] (malloc2d layout), written in
    place; nxf, nyf: fine node counts. Returns nothing.
    """
    if (accel.USE_NUMBA and isinstance(zc, np.ndarray) and zc.ndim == 2 and isinstance(zf, np.ndarray)
            and zf.ndim == 2):  # the Numba kernel of the passes below (accel.py)
        _spline2d_upsample_uniform_nb(zc, nxc, nyc, dxc, dyc, zf, nxf, nyf)
        return

    # shared endpoints fix the fine spacings: (nxf - 1) dxf = (nxc - 1) dxc
    # and likewise along y (C lines 1278-1281)
    dxf = dxc * (float(nxc - 1)) / (float(nxf - 1))
    dyf = dyc * (float(nyc - 1)) / (float(nyf - 1))

    # four [nxc][nyf] workspaces in one block: tmp (exact in x, fine in
    # y) and the three pass-2 coefficient tables cx, bx, dx3 (below) (C lines 1283-1288)
    w = malloc3d(4, nxc, nyf)
    tmp = w[0]
    ncmax = nxc if (nxc > nyc) else nyc
    cbuf = np.empty(ncmax)  # 1D spline c (malloc)

    # pass 1 (along y): each coarse row onto the fine columns. Fine
    # column j has the same interval q and offset del in every row
    # (qy, ey), and b, d are per coarse interval (by, dy), so no
    # division runs per fine node (C lines 1290-1306).
    qy = np.empty(nyf, dtype=np.int32)  # malloc
    ey = np.empty(nyf)  # malloc
    for j in range(nyf):
        # position of fine column j in coarse spacings: uniform grids with
        # shared endpoints, so the interval index is a cast - no search
        r = float(j) * dyf / dyc
        q = int(r)  # left node of the spline interval [q, q+1]
        if q > nyc - 2:  # shared endpoint (up to 1 ulp overshoot)
            q = nyc - 2
        qy[j] = q
        ey[j] = (r - q) * dyc  # offset inside the interval

    # The y spline of each coarse row, on the fine columns (C lines 1307-1331).
    by = np.empty(nyc - 1)  # malloc
    dy = np.empty(nyc - 1)  # malloc
    for i in range(nxc):
        # natural cubic spline through this row: cbuf[q] = S''(y_q)/2
        spline_coeffs_uniform(zc[i], nyc, dyc, cbuf)
        y = zc[i]
        cc = cbuf
        # cubic S(y_q + del) = y_q + b del + c_q del^2 + d del^3 with
        #   S(y_{q+1}) = y_{q+1} (interpolate the right node)  -> b
        #   S'' linear from 2 c_q to 2 c_{q+1}                 -> d
        for q in range(nyc-1):
            by[q] = (y[q+1] - y[q])/dyc - dyc*(cc[q+1] + 2.0*cc[q])/3.0
            dy[q] = (cc[q+1] - cc[q])/(3.0*dyc)
        out = tmp[i]
        for j in range(nyf):
            q = int(qy[j])
            del_ = ey[j]
            out[j] = y[q] + del_*(by[q] + del_*(cc[q] + del_*dy[q]))  # Horner form
    # free(dy), free(by), free(ey), free(qy): nothing in Python
    dy = None
    by = None
    ey = None
    qy = None

    # pass 2 (along x), row-wise. Every column of tmp has the same
    # [1 4 1] system along x (spline_coeffs_uniform's header), so the
    # multipliers m_q = 1/(4 - m_{q-1}) are shared (mq) and each solve
    # step runs over whole rows, with the per-element arithmetic of a
    # per-column 1D solve. cx[q][j] = S''/2 at coarse x node q of
    # column j; bx, dx3 = per-interval b and d (rows 0 .. nxc-2 used) (C lines 1333-1349).
    cx = w[1]
    bx = w[2]
    dx3 = w[3]
    mq = np.empty(nxc)  # malloc
    inv_dx2 = 3.0 / (dxc * dxc)  # the right side's scale
    mq[0] = 0.0  # row 1 has no subdiagonal term to eliminate
    # natural boundaries: S'' = 0 at the first and last x node
    for j in range(nyf):
        cx[0][j] = 0.0
        cx[nxc-1][j] = 0.0

    # forward elimination, row by row: c_q = (rhs_q - c_{q-1}) m_q with
    # rhs_q = (3/dxc^2)(tmp_{q-1} - 2 tmp_q + tmp_{q+1}) in each column (C lines 1350-1398)
    for q in range(1, nxc-1):
        m = 1.0 / (4.0 - mq[q-1])
        mq[q] = m
        t0 = tmp[q-1]
        t1 = tmp[q]
        t2 = tmp[q+1]
        c0 = cx[q-1]
        c1 = cx[q]
        j = 0
        # SIMDe body, 4 columns per operation (AVX2 on x86, two NEON
        # registers on Apple Silicon); the scalar loop after it finishes
        # the last nyf % 4 columns. Every row loop below has the same shape:
        # lane l holds column j + l, so the four lanes are four independent
        # column splines that share m and never mix.
        #
        # scalar: for (j = 0; j < nyf; j++) {
        #           const double rhs = inv_dx2*(t0[j] - 2.0*t1[j] + t2[j]);
        #           c1[j] = (rhs - c0[j])*m;
        #         }
        #
        # set1 copies one scalar into all four lanes: inv_dx2 = 3/dxc^2, the
        # constant 2.0 and this row's multiplier m = m_q
        vinv = simde.simde_mm256_set1_pd(inv_dx2)
        vtwo = simde.simde_mm256_set1_pd(2.0)
        vm = simde.simde_mm256_set1_pd(m)
        while j <= nyf - 4:
            # s = (t0[j] - 2.0*t1[j]) + t2[j] for columns j..j+3 (lanes 0..3),
            # the second difference at coarse x node q. loadu reads
            # tmp[q-1][j..j+3] (t0), tmp[q][j..j+3] (t1) and tmp[q+1][j..j+3]
            # (t2) without needing 32-byte alignment; mul forms 2.0*t1 (exact),
            # sub gives t0 - 2.0*t1, and add includes t2
            s = simde.simde_mm256_add_pd(
                simde.simde_mm256_sub_pd(simde.simde_mm256_loadu_pd(t0[j:]),
                                         simde.simde_mm256_mul_pd(vtwo, simde.simde_mm256_loadu_pd(t1[j:]))),
                simde.simde_mm256_loadu_pd(t2[j:]))
            # c1[j..j+3] = (inv_dx2*s - c0[j..j+3])*m: mul forms the tail's rhs,
            # loadu reads cx[q-1][j..j+3] (c0), and sub and the second mul
            # finish the step, the same three operations as the tail's two
            # statements; storeu writes the four lanes to cx[q][j..j+3]
            simde.simde_mm256_storeu_pd(c1[j:], simde.simde_mm256_mul_pd(simde.simde_mm256_sub_pd(
                simde.simde_mm256_mul_pd(vinv, s), simde.simde_mm256_loadu_pd(c0[j:])), vm))
            j += 4
        while j < nyf:
            rhs = inv_dx2 * (t0[j] - 2.0 * t1[j] + t2[j])
            c1[j] = (rhs - c0[j]) * m
            j += 1

    # back substitution, last interior row first: c_q -= m_q c_{q+1} in
    # every column (lane l holds column j + l; lanes never mix).
    #
    # scalar: for (j = 0; j < nyf; j++) { c1[j] -= m*c2[j]; }
    #
    # Rounding: on x86 with FMA, simde_mm256_fnmadd_pd is the native fused
    # instruction, and the compiler fuses the scalar tail's c1[j] - m*c2[j]
    # too (contraction is on by default). On arm64 there is no NEON branch
    # at 256 bits, but unlike the four-lane fmadd (a mul, then an add: two
    # roundings) SIMDe writes fnmadd as the per-lane expression
    # -(a*b) + c, the tail's own expression, so lanes and tail round alike
    # whether or not the compiler contracts them (the arm64 clang build
    # fuses both). Vector and tail columns agree bitwise here; the Horner
    # rows below do not on arm64 (C lines 1399-1431).
    # In Python the tail below rounds twice (no contraction); a build of the C that fuses it may differ in the last
    # bit.
    for q in range(nxc-2, 0, -1):
        m = mq[q]
        c2 = cx[q+1]
        c1 = cx[q]
        j = 0
        # set1: this row's multiplier m = m_q in all four lanes
        vm = simde.simde_mm256_set1_pd(m)
        while j <= nyf - 4:
            # c1[j..j+3] = -(m*c2[j..j+3]) + c1[j..j+3], rounded as the tail
            # (see above): loadu reads cx[q+1][j..j+3] (c2) and cx[q][j..j+3]
            # (c1), fnmadd forms -(a*b) + c lane by lane, and storeu writes the
            # result back to cx[q][j..j+3] (the loads complete before the store)
            simde.simde_mm256_storeu_pd(c1[j:], simde.simde_mm256_fnmadd_pd(
                vm, simde.simde_mm256_loadu_pd(c2[j:]), simde.simde_mm256_loadu_pd(c1[j:])))
            j += 4
        while j < nyf:
            c1[j] -= m * c2[j]
            j += 1

    # per-interval b and d, one row per coarse x interval (the pass-1
    # formulas, across the columns) (C lines 1432-1481)
    for q in range(nxc-1):
        t0 = tmp[q]
        t1 = tmp[q+1]
        c0 = cx[q]
        c1 = cx[q+1]
        bq = bx[q]
        dq = dx3[q]
        j = 0
        # scalar: for (j = 0; j < nyf; j++) {
        #           bq[j] = (t1[j] - t0[j])/dxc - dxc*(c1[j] + 2.0*c0[j])/3.0;
        #           dq[j] = (c1[j] - c0[j])/(3.0*dxc);
        #         }
        # Lane l holds column j + l; lanes never mix.
        #
        # set1 copies one scalar into all four lanes: dxc, 2.0, 3.0 and the
        # tail's product 3.0*dxc (computed once, the same double)
        vdx = simde.simde_mm256_set1_pd(dxc)
        vtwo = simde.simde_mm256_set1_pd(2.0)
        vthree = simde.simde_mm256_set1_pd(3.0)
        v3dx = simde.simde_mm256_set1_pd(3.0*dxc)
        while j <= nyf - 4:
            # loadu reads four consecutive columns into lanes 0..3, no 32-byte
            # alignment needed: a0 = tmp[q][j..j+3], a1 = tmp[q+1][j..j+3],
            # k0 = cx[q][j..j+3], k1 = cx[q+1][j..j+3]
            a0 = simde.simde_mm256_loadu_pd(t0[j:])
            a1 = simde.simde_mm256_loadu_pd(t1[j:])
            k0 = simde.simde_mm256_loadu_pd(c0[j:])
            k1 = simde.simde_mm256_loadu_pd(c1[j:])
            # bq[j..j+3] = (a1 - a0)/dxc - (dxc*(k1 + 2.0*k0))/3.0, the tail's
            # order (C reads dxc*(..)/3.0 as (dxc*(..))/3.0): sub and div form
            # (a1 - a0)/dxc; mul gives 2.0*k0 (exact, so k1 + 2.0*k0 is the
            # same double fused or not), add k1, mul by dxc and div by 3.0 form
            # the curvature term; the outer sub combines the two, and storeu
            # writes bx[q][j..j+3]
            simde.simde_mm256_storeu_pd(bq[j:], simde.simde_mm256_sub_pd(
                simde.simde_mm256_div_pd(simde.simde_mm256_sub_pd(a1, a0), vdx),
                simde.simde_mm256_div_pd(simde.simde_mm256_mul_pd(vdx, simde.simde_mm256_add_pd(
                    k1, simde.simde_mm256_mul_pd(vtwo, k0))), vthree)))
            # dq[j..j+3] = (k1 - k0)/(3.0*dxc): sub, then div by v3dx; storeu
            # writes dx3[q][j..j+3]
            simde.simde_mm256_storeu_pd(dq[j:], simde.simde_mm256_div_pd(
                simde.simde_mm256_sub_pd(k1, k0), v3dx))
            j += 4
        while j < nyf:
            bq[j] = (t1[j] - t0[j])/dxc - dxc*(c1[j] + 2.0*c0[j])/3.0
            dq[j] = (c1[j] - c0[j])/(3.0*dxc)
            j += 1

    # each fine row: one interval q and offset del, then a contiguous
    # Horner evaluation over the columns (C lines 1482-1529)
    for i in range(nxf):
        r = float(i) * dxf / dxc
        q = int(r)  # left node of the spline interval [q, q+1]
        if q > nxc - 2:  # shared endpoint (up to 1 ulp overshoot)
            q = nxc - 2
        del_ = (r - q) * dxc  # offset inside the interval
        t0 = tmp[q]
        c0 = cx[q]
        bq = bx[q]
        dq = dx3[q]
        out = zf[i]
        j = 0
        # scalar: for (j = 0; j < nyf; j++) {
        #           out[j] = t0[j] + del*(bq[j] + del*(c0[j] + del*dq[j]));
        #         }
        # Lane l holds column j + l; lanes never mix.
        #
        # Rounding: the compiler contracts the scalar Horner form into three
        # fused multiply-adds. simde_mm256_fmadd_pd matches that on x86 with
        # FMA (one instruction, one rounding), but on arm64 SIMDe writes the
        # four-lane fmadd as simde_mm256_add_pd(simde_mm256_mul_pd(a, b), c),
        # two roundings (the two-lane simde_mm_fmadd_pd would be fused; see
        # limber_fmadd4 in cosmo2D_cluster.c). On arm64 the first 4*(nyf/4)
        # columns of zf can therefore differ from the last nyf % 4 in the
        # last bit.
        # In Python the scalar tail is not contracted (two roundings per step), so it may differ from a fused C
        # build in the last bit.
        #
        # set1: the offset del in all four lanes
        vdel = simde.simde_mm256_set1_pd(del_)
        while j <= nyf - 4:
            # h = del*dq[j..j+3] + c0[j..j+3]: loadu reads dx3[q][j..j+3] and
            # cx[q][j..j+3], and fmadd computes a*b + c lane by lane
            h = simde.simde_mm256_fmadd_pd(vdel,
                                           simde.simde_mm256_loadu_pd(dq[j:]), simde.simde_mm256_loadu_pd(c0[j:]))
            # g = del*h + bq[j..j+3]: loadu reads bx[q][j..j+3], then fmadd
            g = simde.simde_mm256_fmadd_pd(vdel, h,
                                           simde.simde_mm256_loadu_pd(bq[j:]))
            # out[j..j+3] = del*g + t0[j..j+3]: loadu reads tmp[q][j..j+3],
            # fmadd completes the Horner form, and storeu writes zf[i][j..j+3]
            simde.simde_mm256_storeu_pd(out[j:], simde.simde_mm256_fmadd_pd(vdel, g,
                                                                             simde.simde_mm256_loadu_pd(t0[j:])))
            j += 4
        while j < nyf:
            out[j] = t0[j] + del_*(bq[j] + del_*(c0[j] + del_*dq[j]))  # Horner form
            j += 1

    # free(mq), free(cbuf), free(w): nothing in Python (C lines 1530-1532)
    mq = None
    cbuf = None
    w = None


@accel.njit
def _spline_coeffs_uniform_nb(y, n, dx, c, scratch):
    """Numba twin of spline_coeffs_uniform, its scratch passed in: the same Thomas solve, operation by operation."""
    inv_dx2 = 3.0/(dx*dx)
    c[0] = 0.0
    scratch[0] = 0.0
    for i in range(1, n - 1):
        rhs = inv_dx2*(y[i-1] - 2.0*y[i] + y[i+1])
        m = 1.0/(4.0 - scratch[i-1])
        c[i] = (rhs - c[i-1])*m
        scratch[i] = m
    c[n-1] = 0.0
    for i in range(n - 2, 0, -1):
        c[i] -= scratch[i]*c[i+1]


@accel.njit
def _spline2d_upsample_uniform_nb(zc, nxc, nyc, dxc, dyc, zf, nxf, nyf):
    """Numba kernel of spline2d_upsample_uniform: the same two passes, operation by operation; in pass 2 the columns
    of the four-lane body (the first 4*(nyf//4)) are fused where simde fuses them (the back substitution's fnmadd,
    the Horner rows' three fmadds, as accel.fma) and the last nyf % 4 columns round as the plain tail.

    Parameters: as spline2d_upsample_uniform's, zc [nxc][nyc] and zf [nxf][nyf] 2D arrays (zf written in place).
    Returns: nothing.
    """
    dxf = dxc*(float(nxc - 1))/(float(nxf - 1))
    dyf = dyc*(float(nyc - 1))/(float(nyf - 1))
    n4 = nyf - nyf % 4  # the columns of the four-lane body

    tmp = np.empty((nxc, nyf))
    cx = np.empty((nxc, nyf))
    bx = np.empty((nxc, nyf))
    dx3 = np.empty((nxc, nyf))
    ncmax = nxc if (nxc > nyc) else nyc
    cbuf = np.empty(ncmax)
    scratch = np.empty(ncmax)

    # pass 1 (along y)
    qy = np.empty(nyf, dtype=np.int32)
    ey = np.empty(nyf)
    for j in range(nyf):
        r = float(j)*dyf/dyc
        q = int(r)
        if q > nyc - 2:
            q = nyc - 2
        qy[j] = q
        ey[j] = (r - q)*dyc
    by = np.empty(nyc - 1)
    dy = np.empty(nyc - 1)
    for i in range(nxc):
        y = zc[i]
        _spline_coeffs_uniform_nb(y, nyc, dyc, cbuf, scratch)
        for q in range(nyc - 1):
            by[q] = (y[q+1] - y[q])/dyc - dyc*(cbuf[q+1] + 2.0*cbuf[q])/3.0
            dy[q] = (cbuf[q+1] - cbuf[q])/(3.0*dyc)
        for j in range(nyf):
            q = qy[j]
            d = ey[j]
            tmp[i, j] = y[q] + d*(by[q] + d*(cbuf[q] + d*dy[q]))

    # pass 2 (along x): forward elimination (body and tail round alike)
    mq = np.empty(nxc)
    inv_dx2 = 3.0/(dxc*dxc)
    mq[0] = 0.0
    for j in range(nyf):
        cx[0, j] = 0.0
        cx[nxc-1, j] = 0.0
    for q in range(1, nxc - 1):
        m = 1.0/(4.0 - mq[q-1])
        mq[q] = m
        for j in range(nyf):
            rhs = inv_dx2*(tmp[q-1, j] - 2.0*tmp[q, j] + tmp[q+1, j])
            cx[q, j] = (rhs - cx[q-1, j])*m

    # back substitution: fnmadd in the body, c1 - m*c2 in the tail
    for q in range(nxc - 2, 0, -1):
        m = mq[q]
        for j in range(n4):
            cx[q, j] = accel.fma(-m, cx[q+1, j], cx[q, j])
        for j in range(n4, nyf):
            cx[q, j] -= m*cx[q+1, j]

    # per-interval b and d (body and tail round alike)
    for q in range(nxc - 1):
        for j in range(nyf):
            bx[q, j] = (tmp[q+1, j] - tmp[q, j])/dxc - dxc*(cx[q+1, j] + 2.0*cx[q, j])/3.0
            dx3[q, j] = (cx[q+1, j] - cx[q, j])/(3.0*dxc)

    # the fine rows: three fmadds in the body, the unfused Horner form in the tail
    for i in range(nxf):
        r = float(i)*dxf/dxc
        q = int(r)
        if q > nxc - 2:
            q = nxc - 2
        d = (r - q)*dxc
        for j in range(n4):
            h = accel.fma(d, dx3[q, j], cx[q, j])
            g = accel.fma(d, h, bx[q, j])
            zf[i, j] = accel.fma(d, g, tmp[q, j])
        for j in range(n4, nyf):
            zf[i, j] = tmp[q, j] + d*(bx[q, j] + d*(cx[q, j] + d*dx3[q, j]))


# ---------------------------------------------------------------------------
# Count the lines of a text file.
#
# Counts the newline characters, empty lines included, and adds one for
# a last line without a trailing newline, provided the file contains at
# least one newline (a single line without a newline counts as 0).
# Terminates the program if the file cannot be opened.
# ---------------------------------------------------------------------------
def line_count(filename: str) -> int:
    """The number of lines of a text file (no caller).

    Translates: cosmolike/basics.c#line_count (3ab49b0)

    filename: path to the text file. Returns the count.
    """
    # Open (C lines 1549-1554).
    try:
        ein = open(filename, "rb")  # fopen(filename, "r")
    except OSError:
        ein = None
    if ein is None:
        log.log_fatal("File not open (%s)", filename)
        raise SystemExit(1)

    # Count the newlines, character by character (C lines 1556-1572).
    ch = 0
    prev = 0
    nlines = 0

    while True:  # do { ... } while (ch != EOF)
        prev = ch

        b = ein.read(1)  # fgetc(ein)
        ch = b[0] if b else EOF

        if ch == ord('\n'):
            nlines += 1
        if not (ch != EOF):
            break

    ein.close()

    # last line might not end with "\n".
    # However, if previous character does, then the last line is empty (C lines 1574-1580).
    if ch != ord('\n') and prev != ord('\n') and nlines != 0:
        nlines += 1
    return nlines


# ---------------------------------------------------------------------------
# Perform 2D bilinear interpolation on a uniformly spaced grid.
#
# Out-of-range behavior differs by axis:
#   - x out of [ax, bx]: returns 0
#   - y below ay: the edge value f(x, ay), interpolated in x, plus
#     (y - ay): a straight line of unit slope in y, not the table's own
#     slope at the edge
#   - y above by: likewise f(x, by) + (y - by)
#
# Inside [ay, by], boundary cases where the query falls on the last grid
# index in either dimension are handled by dropping the out-of-bounds
# terms from the bilinear formula. The two y extrapolations always read
# row i+1, so they need x < bx.
# ---------------------------------------------------------------------------
def interpol2d(f: np.ndarray, nx: int, ax: float, bx: float, dx: float, x: float, ny: int, ay: float, by: float,
               dy: float, y: float) -> float:
    """Bilinear interpolation on a uniform grid: 0 outside the x range, the edge value plus (y - edge) outside the
    y range.

    Translates: cosmolike/basics.c#interpol2d (3ab49b0)

    f: 2D data array of shape [nx][ny]; nx: number of grid points along x; ax, bx: x-axis bounds; dx: uniform x
    grid spacing; x: x query point; ny: number of grid points along y; ay, by: y-axis bounds; dy: uniform y grid
    spacing; y: y query point. Returns the interpolated value.
    """
    # Outside the x range (C lines 1612-1618).
    if x < ax:
        return 0.
    if x > bx:
        return 0.

    # The x cell (C lines 1620-1622).
    t = (x - ax) / dx
    i = int(math.floor(t))
    dt = t - i

    # Outside the y range (C lines 1624-1631).
    # `cosmolike/basics.c`, suspected bug 1: at the upper x edge (i = nx - 1) these two branches read f[i + 1], past
    # the table: in C memory after the last row; in Python an IndexError (undefined in C;
    # a differential test must avoid this input).
    if y < ay:
        return ((1. - dt) * f[i][0] + dt * f[i + 1][0]) + (y - ay)
    elif y > by:
        return ((1. - dt) * f[i][ny - 1] + dt * f[i + 1][ny - 1]) + (y - by)

    # The y cell (C lines 1632-1634).
    s = (y - ay) / dy
    j = int(math.floor(s))
    ds = s - j

    # The edges, then the bilinear formula (C lines 1636-1650).
    if (i + 1 == nx) and (j + 1 == ny):
        return (1. - dt) * (1. - ds) * f[i][j]
    if i + 1 == nx:
        return (1. - dt) * (1. - ds) * f[i][j] + (1. - dt) * ds * f[i][j + 1]
    if j + 1 == ny:
        return (1. - dt) * (1. - ds) * f[i][j] + dt * (1. - ds) * f[i + 1][j]

    return (1. - dt) * (1. - ds) * f[i][j] + (1. - dt) * ds * f[i][j + 1] + \
        dt * (1. - ds) * f[i + 1][j] + dt * ds * f[i + 1][j + 1]


# ---------------------------------------------------------------------------
# Safe zeroing functions for padded multi-dimensional arrays.
#
# PROBLEM:
#   malloc2d/3d/4d pad the innermost dimension to 64-byte boundaries
#   for SIMD alignment. For example, malloc3d(11, 100, 100) allocates
#   rows of 104 doubles (nzp = 104), not 100. The data layout is:
#
#     row (0,0): [100 logical doubles | 4 padding doubles]
#     row (0,1): [100 logical doubles | 4 padding doubles]
#     ...
#
#   The naive idiom
#     memset(arr[0][0], 0, nx*ny*nz*sizeof(double))
#   treats the data as a flat contiguous block of nx*ny*nz doubles.
#   But the actual stride is nzp, not nz. The flat memset zeros
#   nx*ny*nz doubles starting from arr[0][0], which undershoots the
#   true allocation (nx*ny*nzp doubles). The result:
#     - early rows: logical data and padding zeroed (the flat memset runs
#       straight through the padding between rows)
#     - late rows: logical data left uninitialized (dangerous)
#
#   Example: malloc3d(11, 100, 100), nzp = 104, rows 0-1099
#     memset zeros:  11*100*100 = 110,000 doubles
#     actual data:   11*100*104 = 114,400 doubles
#     last 4,400 doubles uninitialized: rows 1058-1099 entirely, and row
#     1057 from its value 72 on
#
#
# SOLUTION:
#   Zero through the pointer indirection, one innermost row at a time.
#   Each memset follows the actual row pointer (which accounts for
#   padding) and zeros exactly the logical element count, skipping the
#   padding (left uninitialized, so it must not be read). Safe for any
#   dimension size, regardless of 64-byte alignment.
# ---------------------------------------------------------------------------
def zero2d(a: np.ndarray, nx: int, ny: int) -> None:
    """Zero a malloc2d array row by row, leaving the padding alone.

    Translates: cosmolike/basics.c#zero2d (3ab49b0)

    a: the array, written in place; nx, ny: its extents. Returns nothing.
    """
    if accel.USE_NUMBA and isinstance(a, np.ndarray):  # the rows below in one assignment
        a[:nx, :ny] = 0.0
        return
    # Row by row (C lines 1692-1694).
    for i in range(nx):
        a[i][:ny] = 0.0  # memset(a[i], 0, ny * sizeof(double))


def zero3d(a: np.ndarray, nx: int, ny: int, nz: int) -> None:
    """Zero a malloc3d array row by row, leaving the padding alone.

    Translates: cosmolike/basics.c#zero3d (3ab49b0)

    a: the array, written in place; nx, ny, nz: its extents. Returns nothing.
    """
    if accel.USE_NUMBA and isinstance(a, np.ndarray):  # the rows below in one assignment
        a[:nx, :ny, :nz] = 0.0
        return
    # Row by row (C lines 1699-1703).
    for i in range(nx):
        for j in range(ny):
            a[i][j][:nz] = 0.0  # memset(a[i][j], 0, nz * sizeof(double))


def zero4d(a: np.ndarray, nx: int, ny: int, nz: int, nw: int) -> None:
    """Zero a malloc4d array row by row, leaving the padding alone.

    Translates: cosmolike/basics.c#zero4d (3ab49b0)

    a: the array, written in place; nx, ny, nz, nw: its extents. Returns nothing.
    """
    if accel.USE_NUMBA and isinstance(a, np.ndarray):  # the rows below in one assignment
        a[:nx, :ny, :nz, :nw] = 0.0
        return
    # Row by row (C lines 1709-1715).
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                a[i][j][k][:nw] = 0.0  # memset(a[i][j][k], 0, nw * sizeof(double))


# ---------------------------------------------------------------------------
# Compute the Hankel-transform kernel in Fourier space.
#
# Evaluates the FFTLog kernel of Hamilton (2000, Appendix B) at the
# complex argument q + ix and stores it in the caller-provided
# fftw_complex:
#
#   U_mu(q + ix) = int_0^inf t^(q + ix) J_mu(t) dt
#                = 2^(q + ix) Gamma((1+mu+q)/2 + ix/2)
#                             / Gamma((1+mu-q)/2 - ix/2),
#
# i.e. the Gamma ratio times 2^q and the phase 2^(ix) = exp(i x ln 2).
# The factor (k0 r0)^(-ix) of Hamilton's u_m is not included.
#
# The Bessel order is converted with (int)(mu + 0.1): an integer order
# stored slightly below its value maps to that integer, while a
# fractional order is truncated (1.5 -> 1).
# ---------------------------------------------------------------------------
def hankel_kernel_FT(x: float, res: np.ndarray, arg: np.ndarray, argc: int) -> None:
    """The FFTLog kernel U_mu(q + ix) of Hamilton (2000, App. B), for an integer Bessel order (no caller).

    Translates: cosmolike/basics.c#hankel_kernel_FT (3ab49b0)

    x: Fourier-space frequency variable; res: output fftw_complex (real, imaginary), a 2-element array written in
    place; arg: arg[0] = bias q, arg[1] = Bessel order mu; argc: length of arg (unused). Returns nothing.
    """
    # The arguments of the two gamma functions (C lines 1743-1751).
    a1 = np.zeros(2); a2 = np.zeros(2); g1 = np.zeros(2); g2 = np.zeros(2)

    # arguments for complex gamma
    # Question (see the page, Tests to run 6): a fractional mu is truncated (1.5 -> 1).
    q = arg[0]
    mu = int(arg[1] + 0.1)
    a1[0] = 0.5 * (1.0 + mu + q)
    a2[0] = 0.5 * (1.0 + mu - q)
    a1[1] = 0.5 * x
    a2[1] = -a1[1]

    # The gamma functions (C lines 1753-1754).
    cdgamma(a1, g1)
    cdgamma(a2, g2)

    # The ratio times 2^(q + ix) (C lines 1756-1765).
    xln2 = x * M_LN2
    si = math.sin(xln2)
    co = math.cos(xln2)
    d1 = g1[0] * g2[0] + g1[1] * g2[1]  # Re
    d2 = g1[1] * g2[0] - g1[0] * g2[1]  # Im
    mod = g2[0] * g2[0] + g2[1] * g2[1]
    pref = math.exp(M_LN2 * q) / mod

    res[0] = pref * (co * d1 - si * d2)
    res[1] = pref * (si * d1 + co * d2)


# ---------------------------------------------------------------------------
# Evaluate the complex gamma function Gamma(z) using a Lanczos-type
# rational approximation.
#
# For Re(z) >= 0 the approximation is applied directly. For Re(z) < 0
# the reflection formula
#   Gamma(z) = pi / (sin(pi*z) * Gamma(1-z))
# is used to map into the right half-plane first.
#
# The approximation coefficients are tuned for double precision and
# the method is based on the Lanczos decomposition with g ~ 7.
# ---------------------------------------------------------------------------
def cdgamma(x: np.ndarray, res: np.ndarray) -> None:
    """The complex gamma function by a Lanczos-type rational approximation, with reflection for Re z < 0.

    Translates: cosmolike/basics.c#cdgamma (3ab49b0)

    x: input fftw_complex z = (Re, Im), a 2-element array; res: output Gamma(z) = (Re, Im), a 2-element array
    written in place. Returns nothing.
    """
    # The argument, reflected into the right half-plane (C lines 1785-1798).
    xr = float(x[0])
    xi = float(x[1])

    if xr < 0:
        wr = 1 - xr
        wi = -xi
    else:
        wr = xr
        wi = xi

    # The rational part (C lines 1800-1822).
    ur = wr + 6.00009857740312429
    vr = ur * (wr + 4.99999857982434025) - wi * wi
    vi = wi * (wr + 4.99999857982434025) + ur * wi
    yr = ur * 13.2280130755055088 + vr * 66.2756400966213521 + \
        0.293729529320536228
    yi = wi * 13.2280130755055088 + vi * 66.2756400966213521
    ur = vr * (wr + 4.00000003016801681) - vi * wi
    ui = vi * (wr + 4.00000003016801681) + vr * wi
    vr = ur * (wr + 2.99999999944915534) - ui * wi
    vi = ui * (wr + 2.99999999944915534) + ur * wi
    yr += ur * 91.1395751189899762 + vr * 47.3821439163096063
    yi += ui * 91.1395751189899762 + vi * 47.3821439163096063
    ur = vr * (wr + 2.00000000000603851) - vi * wi
    ui = vi * (wr + 2.00000000000603851) + vr * wi
    vr = ur * (wr + 0.999999999999975753) - ui * wi
    vi = ui * (wr + 0.999999999999975753) + ur * wi
    yr += ur * 10.5400280458730808 + vr
    yi += ui * 10.5400280458730808 + vi
    ur = vr * wr - vi * wi
    ui = vi * wr + vr * wi
    t = ur * ur + ui * ui
    vr = yr * ur + yi * ui + t * 0.0327673720261526849
    vi = yi * ur - yr * ui

    # The exponential factor (C lines 1823-1831).
    yr = wr + 7.31790632447016203
    ur = math.log(yr * yr + wi * wi) * 0.5 - 1
    ui = math.atan2(wi, yr)
    yr = math.exp(ur * (wr - 0.5) - ui * wi - 3.48064577727581257) / t
    yi = ui * (wr - 0.5) + ur * wi
    ur = yr * math.cos(yi)
    ui = yr * math.sin(yi)
    yr = ur * vr - ui * vi
    yi = ui * vr + ur * vi

    # The reflection formula (C lines 1832-1843).
    if xr < 0:
        wr = xr * 3.14159265358979324
        wi = math.exp(xi * 3.14159265358979324)
        vi = 1 / wi
        ur = (vi + wi) * math.sin(wr)
        ui = (vi - wi) * math.cos(wr)
        vr = ur * yr + ui * yi
        vi = ui * yr - ur * yi
        ur = 6.2831853071795862 / (vr * vr + vi * vi)
        yr = ur * vr
        yi = ur * vi

    # The result (C lines 1845-1846).
    res[0] = yr
    res[1] = yi


# ---------------------------------------------------------------------------
# Compute the 3D Hankel-transform kernel in Fourier space.
#
# Identical to hankel_kernel_FT() except that the Bessel order mu is
# treated as a continuous real value rather than being converted to an
# integer. This is appropriate for 3D spherical Bessel
# transforms where half-integer orders arise naturally.
# ---------------------------------------------------------------------------
def hankel_kernel_FT_3D(x: float, res: np.ndarray, arg: np.ndarray, argc: int) -> None:
    """The FFTLog kernel of hankel_kernel_FT with a real Bessel order mu (no caller).

    Translates: cosmolike/basics.c#hankel_kernel_FT_3D (3ab49b0)

    x: Fourier-space frequency variable; res: output fftw_complex (real, imaginary), a 2-element array written in
    place; arg: arg[0] = bias q, arg[1] = Bessel order mu (real-valued); argc: length of arg (unused).
    Returns nothing.
    """
    # The arguments (C lines 1866-1875).
    a1 = np.zeros(2); a2 = np.zeros(2); g1 = np.zeros(2); g2 = np.zeros(2)
    q = arg[0]
    mu = arg[1]

    # arguments for complex gamma
    a1[0] = 0.5*(1.0+mu+q)
    a2[0] = 0.5*(1.0+mu-q)
    a1[1] = 0.5*x; a2[1] = -a1[1]

    # The gamma functions, the ratio times 2^(q + ix) (C lines 1876-1887).
    cdgamma(a1, g1)
    cdgamma(a2, g2)
    xln2 = x*M_LN2
    si = math.sin(xln2)
    co = math.cos(xln2)
    d1 = g1[0]*g2[0]+g1[1]*g2[1]  # Re
    d2 = g1[1]*g2[0]-g1[0]*g2[1]  # Im
    mod = g2[0]*g2[0]+g2[1]*g2[1]
    pref = math.exp(M_LN2*q)/mod

    res[0] = pref*(co*d1-si*d2)
    res[1] = pref*(si*d1+co*d2)
