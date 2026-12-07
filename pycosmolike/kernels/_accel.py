"""The kernels' compiler: Numba's decorators with the options every kernel uses, and an exact fused multiply-add.

The same options and the same intrinsic as the legacy translation's `pycosmolike/legacy/accel.py` (whose docstring
says why: no fastmath, so that a kernel keeps the C's operations in their order and IEEE rounding), defined here so
that `kernels/`, the bottom layer of the package, does not import the legacy translation for them (the design page:
a lower module never imports a higher one). The switch between the kernels and the plain loops (`USE_NUMBA`) stays
the legacy module's, since the plain loops are still the legacy ones.

The complex log, exp, and sin and NumPy's complex division (`clog`, `cexp`, `csin`, `cdiv_np`) are imported from
the legacy module, the one import of the legacy translation left in `kernels/`: They follow CPython's and NumPy's
code, whose licenses pycosmolike's LICENSE names for that file, so a second copy here is left to a decision on the
LICENSE.

"""
import math

try:
    import llvmlite.ir
    import numba
    from numba.core import cgutils
    from numba.extending import intrinsic
    HAVE_NUMBA = True
except ImportError:  # the plain loops still run (the legacy module reports it)
    HAVE_NUMBA = False

from pycosmolike.legacy.accel import cdiv_np, cexp, clog, csin  # (see the docstring)

__all__ = ["HAVE_NUMBA", "cdiv_np", "cexp", "clog", "csin", "fma", "njit", "njit_inline"]


def njit(f):
    """numba.njit with the kernels' options (no fastmath, NumPy's error model, cached); f itself without Numba."""
    if not HAVE_NUMBA:
        return f
    return numba.njit(cache=True, fastmath=False, error_model="numpy")(f)


def njit_inline(f):
    """njit for the small functions the kernels call, compiled into each caller (inline='always'); f itself without
    Numba."""
    if not HAVE_NUMBA:
        return f
    return numba.njit(cache=True, fastmath=False, error_model="numpy", inline="always")(f)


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
