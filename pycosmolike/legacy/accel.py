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
"""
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
    import math

    def fma(a, b, c):
        return math.fma(a, b, c)
