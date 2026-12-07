"""Numba kernels for the translation's hot loops: the switch, the compiler, and an exact fused multiply-add.

Not a translation of a C file. Numba is used because a kernel compiled by it keeps the C's operations in their
order and IEEE rounding (no fastmath) and gives a correctly rounded fused multiply-add, so a kernel can agree with
the plain loop to the last bit while running at compiled speed.
Each kernel sits beside the plain Python function whose loop it replaces, in that function's module, named
`_<function>_nb`; the plain loop stays in the function as the reference, run when USE_NUMBA is False, and the tests
check that the two agree (pycosmolike/tests/test_kernels.py). A kernel keeps the C's operations and their order, so
that it rounds as the plain loop does; `fma` rounds once, as `math.fma` and the hardware instruction do (the
translation's simde.py, a build with -march=native).

USE_NUMBA is True unless the environment sets PYCOSMOLIKE_NO_NUMBA (to any value), or Numba cannot be imported;
in that case one line on stderr says so, and the plain loops run (much slower).

Parallel kernels (njit_parallel, prange) split a loop over independent items (rows, pairs, blocks) among threads:
each item is computed serially, in the plain loop's order, by one thread and written only to its own entries, and
no floating-point sum crosses threads, so the result is bit for bit the serial one on any number of threads. The
number of threads is a run-time setting: PYCOSMOLIKE_THREADS in the environment, or set_threads(n); by default
DEFAULT_THREADS (at most the processor count).
"""
import math
import os
import sys

try:
    import llvmlite.ir
    import numba
    from numba.core import cgutils
    from numba.extending import intrinsic
    HAVE_NUMBA = True
except ImportError:  # the plain loops still run
    HAVE_NUMBA = False
    print("pycosmolike: Numba is not installed; the covariance's kernels run as plain Python loops (much slower). "
          "Install Numba for the compiled kernels.", file=sys.stderr)

USE_NUMBA = HAVE_NUMBA and not os.environ.get("PYCOSMOLIKE_NO_NUMBA")


def rows_2d(rows, nrow: int, ncol: int):
    """A [nrow][ncol] array for a kernel from the translation's row pointers: a 2D array as it is (its first nrow
    rows and ncol columns), or a list of 1D views (a `double**`, often tails of one flat buffer, as pointer
    arithmetic is translated) as a strided view when the rows are evenly spaced in one buffer, else as a copy.
    The values are those the plain loop reads; nothing is written through the result."""
    import numpy as np
    if isinstance(rows, np.ndarray) and rows.ndim == 2:
        return rows[:nrow, :ncol]
    first = np.asarray(rows[0])
    if nrow > 1 and all(isinstance(r, np.ndarray) and r.base is not None for r in rows[:nrow]):
        step = rows[1].__array_interface__["data"][0] - first.__array_interface__["data"][0]
        addresses = [r.__array_interface__["data"][0] for r in rows[:nrow]]
        if (step > 0 and all(addresses[i] == addresses[0] + i*step for i in range(nrow))
                and all(r.strides == first.strides for r in rows[:nrow])
                and rows[nrow-1].size >= ncol):
            return np.lib.stride_tricks.as_strided(first, shape=(nrow, ncol), strides=(step, first.strides[0]),
                                                   writeable=False)
    return np.array([np.asarray(r)[:ncol] for r in rows[:nrow]])


def njit(f):
    """numba.njit with the options every kernel uses (no fastmath: the operations stay in the C's order and IEEE
    rounding); the function itself when Numba is missing."""
    if not HAVE_NUMBA:
        return f
    return numba.njit(cache=True, fastmath=False, error_model="numpy")(f)


# Numba's parallel transformations, all off except prange: array expressions and NumPy reductions stay serial,
# so that only the loops written with prange run in parallel.
_PRANGE_ONLY = dict(comprehension=False, reduction=False, inplace_binop=False, setitem=False, numpy=False,
                    stencil=False, fusion=False, prange=True)

DEFAULT_THREADS = 4  # the default number of threads, from the timings (pycosmolike/tests/results.md)


def njit_parallel(f):
    """njit for a kernel with a prange loop over independent items (the module's docstring): Numba's parallel
    option with only prange enabled; the function itself when Numba is missing (prange is then range)."""
    if not HAVE_NUMBA:
        return f
    return numba.njit(cache=True, fastmath=False, error_model="numpy", parallel=dict(_PRANGE_ONLY))(f)


def set_threads(n: int) -> None:
    """Set the number of threads of the parallel kernels (at most Numba's NUMBA_NUM_THREADS, by default the
    processor count); nothing without Numba."""
    if HAVE_NUMBA:
        numba.set_num_threads(max(1, min(int(n), numba.config.NUMBA_NUM_THREADS)))


def threads() -> int:
    """The number of threads of the parallel kernels (1 without Numba). A kernel that needs work arrays splits its
    items into this many contiguous chunks (its prange loop is over the chunks), each chunk allocating its arrays
    once: Numba's thread index inside a kernel would stop the kernel from being cached."""
    return numba.get_num_threads() if HAVE_NUMBA else 1


def njit_inline(f):
    """njit for the small functions the kernels call (a twin of a plain function, as a chain's link), compiled into
    each caller (inline='always'), since Numba does not inline calls between separately compiled functions; the
    function itself when Numba is missing."""
    if not HAVE_NUMBA:
        return f
    return numba.njit(cache=True, fastmath=False, error_model="numpy", inline="always")(f)


prange = numba.prange if HAVE_NUMBA else range
set_threads(int(os.environ.get("PYCOSMOLIKE_THREADS", DEFAULT_THREADS)))

if HAVE_NUMBA:
    @intrinsic
    def fma(typingctx, a, b, c):
        """a*b + c rounded once, inside a Numba kernel (LLVM's llvm.fma.f64; a hardware FMA on x86-64 with FMA)."""
        sig = numba.types.float64(numba.types.float64, numba.types.float64, numba.types.float64)

        def codegen(context, builder, signature, args):
            double = llvmlite.ir.DoubleType()
            fn = cgutils.get_or_insert_function(builder.module, llvmlite.ir.FunctionType(double, [double]*3),
                                                "llvm.fma.f64")
            return builder.call(fn, args)
        return sig, codegen
else:

    def fma(a, b, c):
        return math.fma(a, b, c)


# Complex log, exp, and sin inside the kernels, as CPython's cmath computes them for finite arguments (its
# cmathmodule.c: log through the C library's hypot, with log1p for 0.71 <= |z| <= 1.73; exp and sin through exp,
# cos, sin, sinh, and cosh of the parts, scaled by e near overflow), so that a kernel matches a plain loop that calls
# cmath; Numba's own cmath functions round differently in places. A caller checks that the argument is finite (the
# special values of infinities and NaNs are not reproduced).
# These follow CPython's cmathmodule.c (Copyright (c) 2001-2024 Python Software Foundation; PSF License Agreement, in
# LICENSES/CPython-PSF-2.0.txt). The changes made: translated from C to Python for Numba, for finite arguments
# only (the special values of infinities and NaNs, and the error reports, left out), with math.hypot, math.log1p,
# and the math functions in place of the C library's.
_DBL_MIN = sys.float_info.min
_CM_LARGE_DOUBLE = sys.float_info.max/4.0
_CM_LOG_LARGE_DOUBLE = math.log(_CM_LARGE_DOUBLE)
_M_LN2 = math.log(2.0)
_M_E = math.e


@njit_inline
def clog(z):
    """cmath.log(z) of a finite z."""
    ax = abs(z.real)
    ay = abs(z.imag)
    if ax > _CM_LARGE_DOUBLE or ay > _CM_LARGE_DOUBLE:
        re = math.log(math.hypot(ax/2., ay/2.)) + _M_LN2
    elif ax < _DBL_MIN and ay < _DBL_MIN:
        if ax > 0. or ay > 0.:
            re = math.log(math.hypot(math.ldexp(ax, 53), math.ldexp(ay, 53))) - 53*_M_LN2
        else:
            re = -math.inf
    else:
        h = math.hypot(ax, ay)
        if 0.71 <= h and h <= 1.73:
            am = ax if ax > ay else ay
            an = ay if ax > ay else ax
            re = math.log1p((am-1)*(am+1)+an*an)/2.
        else:
            re = math.log(h)
    return complex(re, math.atan2(z.imag, z.real))


@njit_inline
def cexp(z):
    """cmath.exp(z) of a finite z."""
    if z.real > _CM_LOG_LARGE_DOUBLE:
        e = math.exp(z.real - 1.)
        return complex(e*math.cos(z.imag)*_M_E, e*math.sin(z.imag)*_M_E)
    e = math.exp(z.real)
    return complex(e*math.cos(z.imag), e*math.sin(z.imag))


@njit_inline
def csin(z):
    """cmath.sin(z) of a finite z: -i sinh(i z), as cmath computes it. Under Numba, where sinh or cosh overflows
    (|Im z| above about 711.5), this returns infinite parts, as the C library's csin does, except that a part whose
    sine or cosine factor is zero comes out as NaN (glibc gives zero), which a caller leaves to the plain loop."""
    x = -z.imag
    y = z.real
    if abs(x) > _CM_LOG_LARGE_DOUBLE:
        x_minus_one = x - math.copysign(1., x)
        sre = math.cos(y)*math.sinh(x_minus_one)*_M_E
        sim = math.sin(y)*math.cosh(x_minus_one)*_M_E
    else:
        sre = math.cos(y)*math.sinh(x)
        sim = math.sin(y)*math.cosh(x)
    return complex(sim, -sre)


@njit_inline
def cdiv_np(a, b):
    """a/b as NumPy divides complex128 values (a reciprocal scale, not CPython's algorithm), for a kernel whose plain
    loop divides a NumPy complex or float scalar: a float a enters as complex(a, 0).

    Follows NumPy's complex division (Copyright (c) 2005-2025 NumPy Developers; BSD 3-Clause License, in
    LICENSES/NumPy-BSD-3-Clause.txt), translated from C to Python for Numba."""
    ar = a.real
    ai = a.imag
    br = b.real
    bi = b.imag
    abr = abs(br)
    abi = abs(bi)
    if abr >= abi:
        if abr == 0.0 and abi == 0.0:
            return complex(ar/abr, ai/abr)
        rat = bi/br
        scl = 1.0/(br + bi*rat)
        return complex((ar + ai*rat)*scl, (ai - ar*rat)*scl)
    rat = br/bi
    scl = 1.0/(bi + br*rat)
    return complex((ar*rat + ai)*scl, (ai*rat - ar)*scl)
