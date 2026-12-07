"""The kernels' compiler: Numba's decorators with the options every kernel uses, and an exact fused multiply-add.

Numba is used because a kernel compiled by it keeps the C's operations in their order and IEEE rounding (no
fastmath) and gives a correctly rounded fused multiply-add, so that a kernel agrees with the translation's plain loop
(the `legacy` branch's) to the last bit while running at compiled speed; `fma` rounds once, as `math.fma` and the
hardware instruction do. Numba is required. The number of threads of the parallel kernels is set in
`pycosmolike/numerics/accel.py` (`set_threads`, PYCOSMOLIKE_THREADS).

The complex log, exp, and sin and NumPy's complex division (`clog`, `cexp`, `csin`, `cdiv_np`) are imported from
that module, the one import of `numerics/` in `kernels/`: They follow CPython's and NumPy's code, whose
licenses pycosmolike's LICENSE names for that file, so a second copy here is left to a decision on the LICENSE.

"""
import math

import llvmlite.ir
import numba
import numpy as np
from numba.core import cgutils
from numba.extending import intrinsic

from pycosmolike.numerics.accel import cdiv_np, cexp, clog, csin  # (see the docstring)

__all__ = ["cdiv_np", "cexp", "clog", "csin", "exp_row", "fma", "njit", "njit_inline", "njit_parallel", "prange"]


def njit(f):
    """numba.njit with the kernels' options (no fastmath, NumPy's error model, cached)."""
    return numba.njit(cache=True, fastmath=False, error_model="numpy")(f)


def njit_inline(f):
    """njit for the small functions the kernels call, compiled into each caller (inline='always')."""
    return numba.njit(cache=True, fastmath=False, error_model="numpy", inline="always")(f)


# Numba's parallel transformations, all off except prange: array expressions and NumPy reductions stay serial,
# so that only the loops written with prange run in parallel.
_PRANGE_ONLY = dict(comprehension=False, reduction=False, inplace_binop=False, setitem=False, numpy=False,
                    stencil=False, fusion=False, prange=True)


def njit_parallel(f):
    """njit for a kernel with a prange loop over independent items: Numba's parallel option with only prange
    enabled; each item is computed serially by one thread, so the result is the serial one on any number of
    threads."""
    return numba.njit(cache=True, fastmath=False, error_model="numpy", parallel=dict(_PRANGE_ONLY))(f)


prange = numba.prange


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


# The exponential of a row of the kernels' power reads (exp_row), written so that LLVM vectorizes it (the C library's
# exp is called one element at a time and is not): x = k ln 2 + r with k = floor(x/ln 2 + 1/2) and |r| <= ln 2/2,
# r by Cody and Waite's two-part ln 2 (fdlibm's constants, so that k ln2_hi is exact), exp(r) by its Taylor series
# to degree 13 (truncation below 4e-18 of the result) in Horner's form, and 2^k from its bits. Within 1 unit in the
# last place of math.exp, and equal to it for about 90% of arguments, over -700 < x < 700; DC1's covariance reads
# ln P between -15 and 8. Outside -708 < x < 709 the result is wrong (k is clipped to the normal exponents).
_LOG2E = 1.4426950408889634
_LN2_HI = 6.93147180369123816490e-01
_LN2_LO = 1.90821492927058770002e-10


@njit  # not inlined: the caller's fast-math flags, if any, would reach it and undo the two-part ln 2
def exp_row(row, bits):
    """exp of every element of row, in place, vectorizable (the comment above).

    Parameters: row [n], written; bits [n] (int64), a work row.
    Returns: nothing.
    """
    n = row.shape[0]
    for m in range(n):
        x = row[m]
        k = math.floor(x * _LOG2E + 0.5)
        k = min(max(k, -1022.0), 1023.0)
        r = (x - k * _LN2_HI) - k * _LN2_LO
        p = 1.0 / 6227020800.0
        p = p * r + 1.0 / 479001600.0
        p = p * r + 1.0 / 39916800.0
        p = p * r + 1.0 / 3628800.0
        p = p * r + 1.0 / 362880.0
        p = p * r + 1.0 / 40320.0
        p = p * r + 1.0 / 5040.0
        p = p * r + 1.0 / 720.0
        p = p * r + 1.0 / 120.0
        p = p * r + 1.0 / 24.0
        p = p * r + 1.0 / 6.0
        p = p * r + 0.5
        p = p * r + 1.0
        p = p * r + 1.0
        row[m] = p
        bits[m] = (np.int64(k) + 1023) << 52
    scale = bits.view(np.float64)
    for m in range(n):
        row[m] *= scale[m]
