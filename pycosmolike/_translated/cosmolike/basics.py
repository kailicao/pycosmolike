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

from pycosmolike.kernels import _complex
from pycosmolike._translated.lib import gsl
from pycosmolike._translated.lib import log
from pycosmolike._translated.cosmolike import structs
from pycosmolike.kernels.splines import (_detect_uniform_segments_nb)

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
    """exp(z) of a finite z with the sine and cosine from libm_sincos: cmath.exp's formula (_complex.cexp), as glibc's
    cexp and the Numba kernels compute it."""
    if z.real > _complex._CM_LOG_LARGE_DOUBLE:
        e = math.exp(z.real - 1.)
        s, c = libm_sincos(z.imag)
        return complex(e*c*_complex._M_E, e*s*_complex._M_E)
    e = math.exp(z.real)
    s, c = libm_sincos(z.imag)
    return complex(e*c, e*s)


def csin_sincos(z: complex) -> complex:
    """sin(z) of a finite z, -i sinh(i z), with the sine and cosine from libm_sincos: cmath.sin's formula, as the
    kernels' csin (`kernels/_complex.py`) computes it. Near the overflow, for |Im z| from about 708.4 to 715, glibc's
    csin computes it otherwise: a few units in the last place apart, or a part infinite in one and finite in the
    other (`docs/checks/real-space.md`, the plain loops).

    Where sinh or cosh overflows (|Im z| above about 711.5), cmath.sin raises OverflowError, while the C library's
    csin returns a value with an infinite part and the C goes on (cfftlog_ells_p2's Gamma functions at accuracy
    boosts of 2 and above, whose ratio then comes out as zero). So an overflowing sinh or cosh is taken as the
    infinity the C library's returns: The parts are then infinite, with the signs of their trigonometric factors,
    and a part whose factor is zero is that zero, as in glibc."""
    x = -z.imag
    s, c = libm_sincos(z.real)
    if abs(x) > _complex._CM_LOG_LARGE_DOUBLE:
        x_minus_one = x - math.copysign(1., x)
        try:
            sh = math.sinh(x_minus_one)
        except OverflowError:
            sh = math.copysign(math.inf, x_minus_one)
        try:
            ch = math.cosh(x_minus_one)
        except OverflowError:
            ch = math.inf
        sre = c*sh*_complex._M_E if (c != 0. or math.isfinite(sh)) else c*math.copysign(1., sh)
        sim = s*ch*_complex._M_E if (s != 0. or math.isfinite(ch)) else s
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


def fdiff_any(*args, **kwargs):
    """Stub: the package does not compute this (see the error)."""
    raise NotImplementedError("fdiff_any: not part of this package, which covers the paths of the Roman data challenge DC1")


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


def detect_uniform_segments(x: np.ndarray, n: int, rtol: float, max_seg: int, start: np.ndarray, len: np.ndarray,
                            xmin: np.ndarray, inv_dx: np.ndarray, name: str) -> int:
    """Split a strictly increasing grid into maximal runs of constant spacing (within rtol), for direct-index lookup.

    Translates: cosmolike/basics.c#detect_uniform_segments (3ab49b0)

    x: the sorted grid, length n; rtol: relative tolerance of the spacing; max_seg: the most segments allowed;
    start, len, xmin, inv_dx: output arrays of length >= max_seg, written in place; name: a label for the error
    messages. Returns the number of segments found (>= 1). Stops the program if x is not strictly increasing, or if
    the number of segments would exceed max_seg.
    """
    if (isinstance(x, np.ndarray) and x.dtype == np.float64 and isinstance(start, np.ndarray)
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


def simd_array_sum(*args, **kwargs):
    """Stub: the package does not compute this (see the error)."""
    raise NotImplementedError("simd_array_sum: not part of this package, which covers the paths of the Roman data challenge DC1")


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


# Not in the C: interpol1d is pure, so it is its own twin, compiled into the Numba kernels that call it (accel.py).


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
    if isinstance(a, np.ndarray):  # the rows below in one assignment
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
    if isinstance(a, np.ndarray):  # the rows below in one assignment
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
    if isinstance(a, np.ndarray):  # the rows below in one assignment
        a[:nx, :ny, :nz, :nw] = 0.0
        return
    # Row by row (C lines 1709-1715).
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                a[i][j][k][:nw] = 0.0  # memset(a[i][j][k], 0, nw * sizeof(double))
