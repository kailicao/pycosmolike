"""The complex log, exp, and sin inside the kernels, and NumPy's complex division (`clog`, `cexp`, `csin`, `cdiv_np`).

They follow CPython's and NumPy's code (the comment and the docstrings below), whose licenses pycosmolike's LICENSE
names for this file. `kernels/_accel.py` gives them to the kernels (`_accel.clog`), and the translation's
`_translated/cosmolike/basics.py` reads two of the constants.
"""
import math
import sys

import numba


def njit_inline(f):
    """njit for the complex functions below, compiled into each kernel that calls them (inline='always'), with the
    kernels' options (`kernels/_accel.py`)."""
    return numba.njit(cache=True, fastmath=False, error_model="numpy", inline="always")(f)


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
    sine or cosine factor is zero comes out as NaN (glibc gives zero), which a caller leaves to the plain loop. For
    |Im z| from about 708.4 to 715, glibc's csin differs from cmath's formula by a few units in the last place, or
    by a part infinite in one and finite in the other (`docs/checks/real-space.md`, the plain loops)."""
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
