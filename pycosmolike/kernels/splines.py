"""Interpolation, spline coefficients, and the lane-ordered sum.

From the translation's Numba kernels (the `legacy` branch's pycosmolike/legacy/cosmolike/, the module named above each),
in their operations: array-in, array-out functions with no state, the twins each kernel inlines included. The
translation's modules in `_cosmolike/` import them from here; the `legacy` branch keeps its own copies beside their
plain loops, the reference.

"""

import math

import numpy as np

from pycosmolike.kernels import _accel as accel


# From pycosmolike/legacy/cosmolike/basics.py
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


_interpol1d_nb = accel.njit_inline(interpol1d)


# From pycosmolike/legacy/cosmolike/basics.py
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


# From pycosmolike/legacy/cosmolike/basics.py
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


# From pycosmolike/legacy/cosmolike/basics.py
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
