"""The GNU Scientific Library (GSL 2.7) as CosmoLike calls it: one-dimensional interpolation (linear, natural cubic
spline, Akima, Steffen) and splines, bilinear two-dimensional interpolation, fixed-order Gauss-Legendre quadrature,
the Cholesky decomposition and inverse of a matrix, the special functions used (Si, Ci, Gamma, the incomplete Gamma,
erf, log Gamma of a complex argument, Legendre polynomials and their derivatives), and the error codes and messages.

Stands for GSL's C interface, by its C names, so that each translated line reads like the C's (README, Conventions:
Outside libraries). A function that writes through a pointer returns what it writes after its status, and still takes
the pointer's argument (`status, y = gsl.gsl_interp_eval_e(interp, xa, ya, x, acc, y)`); one that writes into an
array fills it in place and returns the status. Structures are classes with the C's fields (`gsl_function` with
`.function` and `.params`, `gsl_sf_result` with `.val` and `.err`, a Gauss-Legendre table with `.n`); `*_free` does
nothing, as `free` does in the translation.

The routines are written from the published algorithms, not from GSL's code: linear interpolation; the natural cubic
spline, its second derivatives from the symmetric tridiagonal system (solved by an L D L^T factorization; e.g. Press
et al., Numerical Recipes, 3rd ed., 2007, Sec. 3.3); Akima's interpolation (Akima 1970, J. ACM 17, 589), with his
end extrapolation of the slopes; Steffen's monotone interpolation (Steffen 1990, A&A 239, 443), with his one-sided end
slopes (his eqs. 26-27); bilinear interpolation on a rectangular grid; the Gauss-Legendre nodes by Newton's iteration
on the three-term Legendre recurrence, and their weights 2/((1 - x^2) P_n'(x)^2) (Abramowitz & Stegun 1964,
25.4.29); and the Legendre polynomials by the three-term recurrence (l+1) P_{l+1} = (2l+1) x P_l - l P_{l-1}, their
derivatives by P'_{l+1} = x P'_l + (l+1) P_l. The special functions come from SciPy and Python's `math` (the
incomplete Gamma of a negative order from the recurrence in a and a continued fraction, as its docstring says), and
the Cholesky routines from NumPy. Results agree with GSL's to rounding (a few units in the last place in the values;
more where an iteration or a sum of many terms accumulates them), not necessarily bit for bit.

Errors. CosmoLike never installs a GSL error handler, so GSL's default handler is in force: where GSL calls
GSL_ERROR (an invalid argument, a domain error, a matrix not positive definite), it prints "gsl: <file>:<line>:
ERROR: <reason>" and "Default GSL error handler invoked." to stderr and aborts. `gsl_error` does the same, with the
GSL source file's name and line 0 (the line is not known here), and stops with `raise SystemExit(134)` (the shell's
status for SIGABRT) instead of aborting the interpreter. A status returned without GSL_ERROR (such as
gsl_interp_eval_e outside the data's range) is returned here too.
"""

import functools
import math
import sys
from collections.abc import Callable

import numpy as np
import scipy.special

from pycosmolike.legacy import accel


GSL_SUCCESS = 0
GSL_FAILURE = -1
GSL_CONTINUE = -2
GSL_EDOM = 1
GSL_ERANGE = 2
GSL_EFAULT = 3
GSL_EINVAL = 4
GSL_EFAILED = 5
GSL_EFACTOR = 6
GSL_ESANITY = 7
GSL_ENOMEM = 8
GSL_EBADFUNC = 9
GSL_ERUNAWAY = 10
GSL_EMAXITER = 11
GSL_EZERODIV = 12
GSL_EBADTOL = 13
GSL_ETOL = 14
GSL_EUNDRFLW = 15
GSL_EOVRFLW = 16
GSL_ELOSS = 17
GSL_EROUND = 18
GSL_EBADLEN = 19
GSL_ENOTSQR = 20
GSL_ESING = 21
GSL_EDIVERGE = 22
GSL_EUNSUP = 23
GSL_EUNIMPL = 24
GSL_ECACHE = 25
GSL_ETABLE = 26
GSL_ENOPROG = 27
GSL_ENOPROGJ = 28
GSL_ETOLF = 29
GSL_ETOLX = 30
GSL_ETOLG = 31
GSL_EOF = 32

GSL_DBL_EPSILON = 2.220446049250313e-16
GSL_SQRT_DBL_EPSILON = 1.4901161193847656e-08
GSL_NAN = math.nan

_gsl_strerror_messages = {
    GSL_SUCCESS: 'success',
    GSL_FAILURE: 'failure',
    GSL_CONTINUE: 'the iteration has not converged yet',
    GSL_EDOM: 'input domain error',
    GSL_ERANGE: 'output range error',
    GSL_EFAULT: 'invalid pointer',
    GSL_EINVAL: 'invalid argument supplied by user',
    GSL_EFAILED: 'generic failure',
    GSL_EFACTOR: 'factorization failed',
    GSL_ESANITY: "sanity check failed - shouldn't happen",
    GSL_ENOMEM: 'malloc failed',
    GSL_EBADFUNC: 'problem with user-supplied function',
    GSL_ERUNAWAY: 'iterative process is out of control',
    GSL_EMAXITER: 'exceeded max number of iterations',
    GSL_EZERODIV: 'tried to divide by zero',
    GSL_EBADTOL: 'specified tolerance is invalid or theoretically unattainable',
    GSL_ETOL: 'failed to reach the specified tolerance',
    GSL_EUNDRFLW: 'underflow',
    GSL_EOVRFLW: 'overflow',
    GSL_ELOSS: 'loss of accuracy',
    GSL_EROUND: 'roundoff error',
    GSL_EBADLEN: 'matrix/vector sizes are not conformant',
    GSL_ENOTSQR: 'matrix not square',
    GSL_ESING: 'singularity or extremely bad function behavior detected',
    GSL_EDIVERGE: 'integral or series is divergent',
    GSL_EUNSUP: 'the required feature is not supported by this hardware platform',
    GSL_EUNIMPL: 'the requested feature is not (yet) implemented',
    GSL_ECACHE: 'cache limit exceeded',
    GSL_ETABLE: 'table limit exceeded',
    GSL_ENOPROG: 'iteration is not making progress towards solution',
    GSL_ENOPROGJ: 'jacobian evaluations are not improving the solution',
    GSL_ETOLF: 'cannot reach the specified tolerance in F',
    GSL_ETOLX: 'cannot reach the specified tolerance in X',
    GSL_ETOLG: 'cannot reach the specified tolerance in gradient',
    GSL_EOF: 'end of file',
}


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
def gsl_strerror(gsl_errno: int) -> str:
    """The message GSL gives for an error code ("unknown error code" for one it does not know).

    gsl_errno: the status a GSL function returned. Returns the message, as gsl_strerror's.
    """
    return _gsl_strerror_messages.get(gsl_errno, 'unknown error code')


def gsl_error(reason: str, file: str, line: int, gsl_errno: int) -> None:
    """GSL's default error handler: print the error to stderr and stop.

    reason: the message; file, line: where in GSL's source the error was raised (the line is 0 here, not known);
    gsl_errno: the error code. GSL then calls abort(); here `raise SystemExit(134)`, the shell's status for SIGABRT.
    """
    sys.stdout.flush()
    sys.stderr.write("gsl: %s:%d: ERROR: %s\n" % (file, line, reason))
    sys.stderr.write("Default GSL error handler invoked.\n")
    sys.stderr.flush()
    raise SystemExit(134)


# ---------------------------------------------------------------------------
# Structures
# ---------------------------------------------------------------------------
class gsl_function:
    """A function and its parameters, called as function(x, params) (GSL_FN_EVAL)."""

    def __init__(self) -> None:
        self.function: Callable[[float, object], float] | None = None
        self.params: object = None


class gsl_sf_result:
    """A special function's value and its absolute error estimate."""

    def __init__(self) -> None:
        self.val: float = 0.0
        self.err: float = 0.0


# ---------------------------------------------------------------------------
# Matrices and the Cholesky decomposition
# ---------------------------------------------------------------------------
class gsl_matrix:
    """A dense matrix of doubles: size1 rows, size2 columns, the elements in `data`, a (size1, size2) float64 array
    (the C's row-major block with tda = size2)."""

    def __init__(self, size1: int, size2: int) -> None:
        self.size1: int = size1
        self.size2: int = size2
        self.tda: int = size2
        self.data: np.ndarray = np.zeros((size1, size2), dtype=np.float64)


def gsl_matrix_calloc(n1: int, n2: int) -> gsl_matrix:
    """A matrix of n1 rows and n2 columns, its elements zero.

    n1, n2: the dimensions. Returns the matrix (GSL_ERROR, "matrix dimension n1 must be positive integer", if
    either dimension is zero).
    """
    if n1 == 0:
        gsl_error("matrix dimension n1 must be positive integer", "matrix/init_source.c", 0, GSL_EINVAL)
    if n2 == 0:
        gsl_error("matrix dimension n2 must be positive integer", "matrix/init_source.c", 0, GSL_EINVAL)
    return gsl_matrix(n1, n2)


def gsl_matrix_free(m: gsl_matrix | None) -> None:
    """Free a matrix: nothing in Python."""
    return None


def gsl_matrix_set_zero(m: gsl_matrix) -> None:
    """Set every element of m to zero, in place."""
    m.data[:, :] = 0.0


def gsl_matrix_get(m: gsl_matrix, i: int, j: int) -> float:
    """The element (i, j) of m (GSL_ERROR, and 0, if an index is out of range, as with GSL_RANGE_CHECK on)."""
    if i < 0 or i >= m.size1:
        gsl_error("first index out of range", "matrix/getset.h", 0, GSL_EINVAL)
        return 0.0
    if j < 0 or j >= m.size2:
        gsl_error("second index out of range", "matrix/getset.h", 0, GSL_EINVAL)
        return 0.0
    return float(m.data[i, j])


def gsl_matrix_set(m: gsl_matrix, i: int, j: int, x: float) -> None:
    """Set the element (i, j) of m to x, in place (GSL_ERROR if an index is out of range)."""
    if i < 0 or i >= m.size1:
        gsl_error("first index out of range", "matrix/getset.h", 0, GSL_EINVAL)
        return
    if j < 0 or j >= m.size2:
        gsl_error("second index out of range", "matrix/getset.h", 0, GSL_EINVAL)
        return
    m.data[i, j] = x


def gsl_linalg_cholesky_decomp(A: gsl_matrix) -> int:
    """Factor a symmetric positive-definite matrix A = L L^T in place: L in the lower triangle and diagonal, L^T in
    the upper triangle (the layout gsl_linalg_cholesky_invert reads).

    Only the lower triangle of A is read. Returns GSL_SUCCESS; GSL_ERROR "matrix is not positive definite" (EDOM)
    otherwise, and "cholesky decomposition requires square matrix" (ENOTSQR). Not bitwise: L comes from NumPy's
    LAPACK (dpotrf); it agrees with GSL's factor to a few units in the last place.
    """
    if A.size1 != A.size2:
        gsl_error("cholesky decomposition requires square matrix", "linalg/cholesky.c", 0, GSL_ENOTSQR)
        return GSL_ENOTSQR
    lower = np.tril(A.data)
    symmetric = lower + np.tril(A.data, -1).T
    try:
        L = np.linalg.cholesky(symmetric)
    except np.linalg.LinAlgError:
        gsl_error("matrix is not positive definite", "linalg/cholesky.c", 0, GSL_EDOM)
        return GSL_EDOM
    A.data[:, :] = L + np.tril(L, -1).T
    return GSL_SUCCESS


def gsl_linalg_cholesky_invert(LLT: gsl_matrix) -> int:
    """Replace a Cholesky factor (as gsl_linalg_cholesky_decomp leaves it) by the inverse of the original matrix,
    A^-1 = L^-T L^-1, the full symmetric matrix.

    Only the lower triangle (L) is read. Returns GSL_SUCCESS. Not bitwise: the triangular inverse and product are
    NumPy's; they agree with GSL's to a few units in the last place.
    """
    if LLT.size1 != LLT.size2:
        gsl_error("cholesky matrix must be square", "linalg/cholesky.c", 0, GSL_ENOTSQR)
        return GSL_ENOTSQR
    L = np.tril(LLT.data)
    Linv = np.linalg.solve(L, np.eye(LLT.size1))
    Linv = np.tril(Linv)
    Ainv = Linv.T @ Linv
    # Exactly symmetric, as the full matrix GSL returns is.
    Ainv = np.tril(Ainv) + np.tril(Ainv, -1).T
    LLT.data[:, :] = Ainv
    return GSL_SUCCESS


# ---------------------------------------------------------------------------
# One-dimensional interpolation
# ---------------------------------------------------------------------------
class gsl_interp_type:
    """An interpolation type: its name and the minimum number of points it needs."""

    def __init__(self, name: str, min_size: int) -> None:
        self.name: str = name
        self.min_size: int = min_size


gsl_interp_linear = gsl_interp_type('linear', 2)
gsl_interp_cspline = gsl_interp_type('cspline', 3)
gsl_interp_akima = gsl_interp_type('akima', 5)
gsl_interp_steffen = gsl_interp_type('steffen', 3)


class gsl_interp_accel:
    """GSL's lookup accelerator: the last interval found, and the hit and miss counts (all zero to start, as
    `gsl_interp_accel accel = {0}`)."""

    def __init__(self) -> None:
        self.cache: int = 0
        self.miss_count: int = 0
        self.hit_count: int = 0


class gsl_interp:
    """An interpolation object: its type, the data's range (set by gsl_interp_init), its size, and the type's state
    (the coefficients gsl_interp_init computes)."""

    def __init__(self, T: gsl_interp_type, size: int) -> None:
        self.type: gsl_interp_type = T
        self.xmin: float = 0.0
        self.xmax: float = 0.0
        self.size: int = size
        self.state: dict[str, list[float]] | None = None


class gsl_spline:
    """An interpolation object with its own copies of the data, x and y."""

    def __init__(self, interp: gsl_interp, size: int) -> None:
        self.interp: gsl_interp = interp
        self.x: np.ndarray = np.zeros(size, dtype=np.float64)
        self.y: np.ndarray = np.zeros(size, dtype=np.float64)
        self.size: int = size


def gsl_interp_bsearch(x_array: np.ndarray, x: float, index_lo: int, index_hi: int) -> int:
    """The index i of the interval x_array[i] <= x < x_array[i+1] by bisection between index_lo and index_hi (x
    equal to the last point gives the last interval; x outside the range, the first or last interval)."""
    ilo = index_lo
    ihi = index_hi
    while ihi > ilo + 1:
        i = (ihi + ilo) // 2
        if x_array[i] > x:
            ihi = i
        else:
            ilo = i
    return ilo


def gsl_interp_accel_find(a: gsl_interp_accel, xa: np.ndarray, size: int, x: float) -> int:
    """The interval of x, through the accelerator's cache (the same index as gsl_interp_bsearch)."""
    x_index = a.cache
    if x < xa[x_index]:
        a.miss_count += 1
        a.cache = gsl_interp_bsearch(xa, x, 0, x_index)
    elif x >= xa[x_index + 1]:
        a.miss_count += 1
        a.cache = gsl_interp_bsearch(xa, x, x_index, size - 1)
    else:
        a.hit_count += 1
    return a.cache


def _interp_index(xa: np.ndarray, size: int, x: float, a: gsl_interp_accel | None) -> int:
    """The interval of x, through the accelerator if there is one, else by bisection (as each type's eval does)."""
    if a is not None:
        return gsl_interp_accel_find(a, xa, size, x)
    return gsl_interp_bsearch(xa, x, 0, size - 1)


def gsl_interp_alloc(T: gsl_interp_type, size: int) -> gsl_interp:
    """An interpolation object of type T for size points.

    T: gsl_interp_linear, gsl_interp_cspline, gsl_interp_akima, or gsl_interp_steffen; size: the number of points.
    Returns the object (GSL_ERROR "insufficient number of points for interpolation type" if size < T.min_size).
    """
    if size < T.min_size:
        gsl_error("insufficient number of points for interpolation type", "interpolation/interp.c", 0, GSL_EINVAL)
    return gsl_interp(T, size)


def gsl_interp_free(interp: gsl_interp | None) -> None:
    """Free an interpolation object: nothing in Python."""
    return None


def _solve_symm_tridiag(diag: list[float], offdiag: list[float], b: list[float], N: int) -> list[float]:
    """The solution of a symmetric tridiagonal system (diagonal diag[0:N], off-diagonal offdiag[0:N-1], right-hand
    side b) by the factorization L D L^T (L unit lower bidiagonal), then forward and back substitution."""
    d = [0.0] * N    # D's diagonal
    lo = [0.0] * N   # L's subdiagonal, lo[i] = L[i+1, i]
    z = [0.0] * N    # L z = b
    x = [0.0] * N
    d[0] = diag[0]
    z[0] = b[0]
    for i in range(1, N):
        lo[i-1] = offdiag[i-1] / d[i-1]
        d[i] = diag[i] - lo[i-1] * offdiag[i-1]
        z[i] = b[i] - lo[i-1] * z[i-1]
    # D L^T x = z.
    x[N-1] = z[N-1] / d[N-1]
    for i in range(N - 2, -1, -1):
        x[i] = z[i] / d[i] - lo[i] * x[i+1]
    return x


def _cspline_init(xa: list[float], ya: list[float], size: int) -> dict[str, list[float]]:
    """The natural cubic spline's coefficients c, half the second derivatives at the points (so that on interval i
    the spline is y_i + b_i dx + c_i dx^2 + d_i dx^3): c[0] = c[size-1] = 0, the others from the tridiagonal system
    h_{i-1} c_{i-1} + 2 (h_{i-1} + h_i) c_i + h_i c_{i+1} = 3 (s_i - s_{i-1}), with h_i the interval's width and
    s_i its slope."""
    c = [0.0] * size
    N = size - 2  # the interior points
    diag = [0.0] * N
    offdiag = [0.0] * N
    rhs = [0.0] * N
    for i in range(N):
        h_lo = xa[i+1] - xa[i]
        h_hi = xa[i+2] - xa[i+1]
        s_lo = (ya[i+1] - ya[i]) / h_lo
        s_hi = (ya[i+2] - ya[i+1]) / h_hi
        diag[i] = 2.0 * (h_lo + h_hi)
        offdiag[i] = h_hi
        rhs[i] = 3.0 * (s_hi - s_lo)
    if N == 1:
        c[1] = rhs[0] / diag[0]
    else:
        sol = _solve_symm_tridiag(diag, offdiag, rhs, N)
        c[1:size-1] = sol
    return {'c': c}


def _akima_init(xa: list[float], ya: list[float], size: int) -> dict[str, list[float]]:
    """Akima's coefficients b, c, d (on interval i the interpolant is y_i + b_i dx + c_i dx^2 + d_i dx^3), with
    Akima's end extrapolation of the slopes: two slopes added at each end so that the second differences continue,
    m_{-1} = 2 m_0 - m_1, m_{-2} = 3 m_0 - 2 m_1 (and likewise at the far end)."""
    nm = size - 1
    # m[k + 2] holds the slope of interval k, k = -2 .. size.
    m = [0.0] * (size + 3)
    for k in range(nm):
        m[k+2] = (ya[k+1] - ya[k]) / (xa[k+1] - xa[k])
    m[1] = 2.0 * m[2] - m[3]
    m[0] = 3.0 * m[2] - 2.0 * m[3]
    m[nm+2] = 2.0 * m[nm+1] - m[nm]
    m[nm+3] = 3.0 * m[nm+1] - 2.0 * m[nm]

    # The slope at each point (Akima 1970, eq. 1), the mean of the neighbouring slopes where both weights vanish.
    t = [0.0] * size
    for i in range(size):
        m_im2, m_im1, m_i, m_ip1 = m[i], m[i+1], m[i+2], m[i+3]
        w1 = math.fabs(m_ip1 - m_i)
        w2 = math.fabs(m_im1 - m_im2)
        if w1 + w2 == 0.0:
            t[i] = 0.5 * (m_im1 + m_i)
        else:
            t[i] = (w1 * m_im1 + w2 * m_i) / (w1 + w2)

    b = [0.0] * size
    c = [0.0] * size
    d = [0.0] * size
    for i in range(nm):
        h = xa[i+1] - xa[i]
        s = m[i+2]
        b[i] = t[i]
        c[i] = (3.0 * s - 2.0 * t[i] - t[i+1]) / h
        d[i] = (t[i] + t[i+1] - 2.0 * s) / (h * h)
    return {'b': b, 'c': c, 'd': d}


def _steffen_copysign(x: float, y: float) -> float:
    """-x if x and y have opposite signs, else x (so a zero y keeps x's sign)."""
    if (x < 0.0 < y) or (y < 0.0 < x):
        return -x
    return x


def _steffen_end_slope(s0: float, s1: float, h0: float, h1: float) -> float:
    """Steffen's slope at an end point (his eqs. 26-27): the slope of the parabola through the three end points,
    set to zero if its sign differs from the end interval's slope s0, and limited to 2 s0."""
    p = s0 * (1.0 + h0 / (h0 + h1)) - s1 * (h0 / (h0 + h1))
    if p * s0 <= 0.0:
        return 0.0
    if math.fabs(p) > 2.0 * math.fabs(s0):
        return 2.0 * s0
    return p


def _steffen_init(xa: list[float], ya: list[float], size: int) -> dict[str, list[float]]:
    """Steffen's monotone cubic coefficients a, b, c, d (on interval i the interpolant is a_i dx^3 + b_i dx^2 +
    c_i dx + d_i), his limited slopes at the interior points (eq. 11) and one-sided ones at the ends (eqs. 26-27)."""
    nm = size - 1
    h = [xa[i+1] - xa[i] for i in range(nm)]
    s = [(ya[i+1] - ya[i]) / h[i] for i in range(nm)]

    yp = [0.0] * size
    yp[0] = _steffen_end_slope(s[0], s[1], h[0], h[1])
    yp[nm] = _steffen_end_slope(s[nm-1], s[nm-2], h[nm-1], h[nm-2])
    for i in range(1, nm):
        p = (s[i-1] * h[i] + s[i] * h[i-1]) / (h[i-1] + h[i])
        sign_sum = _steffen_copysign(1.0, s[i-1]) + _steffen_copysign(1.0, s[i])
        yp[i] = sign_sum * min(math.fabs(s[i-1]), math.fabs(s[i]), 0.5 * math.fabs(p))

    a = [0.0] * size
    b = [0.0] * size
    c = [0.0] * size
    d = [0.0] * size
    for i in range(nm):
        a[i] = (yp[i] + yp[i+1] - 2.0 * s[i]) / (h[i] * h[i])
        b[i] = (3.0 * s[i] - 2.0 * yp[i] - yp[i+1]) / h[i]
        c[i] = yp[i]
        d[i] = ya[i]
    return {'a': a, 'b': b, 'c': c, 'd': d}


def gsl_interp_init(interp: gsl_interp, xa: np.ndarray, ya: np.ndarray, size: int) -> int:
    """Prepare interp for the data (xa, ya): store the range and compute the type's coefficients.

    xa: strictly increasing abscissae; ya: values; size: the number of points, which must equal interp.size. Returns
    GSL_SUCCESS (GSL_ERROR if the sizes differ or the x values do not increase strictly).
    """
    if size != interp.size:
        gsl_error("data must match size of interpolation object", "interpolation/interp.c", 0, GSL_EINVAL)
        return GSL_EINVAL
    x = [float(v) for v in xa[:size]]
    y = [float(v) for v in ya[:size]]
    for i in range(1, size):
        if not x[i-1] < x[i]:
            gsl_error("x values must be strictly increasing", "interpolation/interp.c", 0, GSL_EINVAL)
            return GSL_EINVAL
    interp.xmin = x[0]
    interp.xmax = x[size-1]
    name = interp.type.name
    if name == 'linear':
        interp.state = {}
    elif name == 'cspline':
        interp.state = _cspline_init(x, y, size)
    elif name == 'akima':
        interp.state = _akima_init(x, y, size)
    elif name == 'steffen':
        interp.state = _steffen_init(x, y, size)
    else:
        gsl_error("unknown interpolation type", "interpolation/interp.c", 0, GSL_EINVAL)
        return GSL_EINVAL
    return GSL_SUCCESS


def _interp_eval(interp: gsl_interp, xa: np.ndarray, ya: np.ndarray, x: float, a: gsl_interp_accel | None,
                 deriv: bool) -> tuple[int, float]:
    """The type's value (deriv False) or derivative (deriv True) at x inside the range: (status, value)."""
    size = interp.size
    i = _interp_index(xa, size, x, a)
    x_lo = float(xa[i])
    x_hi = float(xa[i+1])
    h = x_hi - x_lo
    if not h > 0.0:
        return GSL_EINVAL, GSL_NAN
    dx = x - x_lo
    name = interp.type.name
    state = interp.state
    if name == 'linear':
        slope = (float(ya[i+1]) - float(ya[i])) / h
        if deriv:
            return GSL_SUCCESS, slope
        return GSL_SUCCESS, float(ya[i]) + dx * slope
    if name == 'cspline':
        c_lo = state['c'][i]
        c_hi = state['c'][i+1]
        slope = (float(ya[i+1]) - float(ya[i])) / h
        b = slope - h * (c_hi + 2.0 * c_lo) / 3.0
        d = (c_hi - c_lo) / (3.0 * h)
        if deriv:
            return GSL_SUCCESS, b + dx * (2.0 * c_lo + 3.0 * d * dx)
        return GSL_SUCCESS, float(ya[i]) + dx * (b + dx * (c_lo + dx * d))
    if name == 'akima':
        b = state['b'][i]
        c = state['c'][i]
        d = state['d'][i]
        if deriv:
            return GSL_SUCCESS, b + dx * (2.0 * c + 3.0 * d * dx)
        return GSL_SUCCESS, float(ya[i]) + dx * (b + dx * (c + dx * d))
    if name == 'steffen':
        a3 = state['a'][i]
        b2 = state['b'][i]
        c1 = state['c'][i]
        d0 = state['d'][i]
        if deriv:
            return GSL_SUCCESS, c1 + dx * (2.0 * b2 + 3.0 * a3 * dx)
        return GSL_SUCCESS, d0 + dx * (c1 + dx * (b2 + dx * a3))
    return GSL_EINVAL, GSL_NAN


def gsl_interp_eval_e(interp: gsl_interp, xa: np.ndarray, ya: np.ndarray, x: float, a: gsl_interp_accel | None,
                      y: float) -> tuple[int, float]:
    """The interpolated value at x.

    interp: prepared by gsl_interp_init with (xa, ya); x: the point; a: an accelerator, or None; y: the C's output
    pointer (its value unused). Returns (status, y): GSL_EDOM and NaN outside [xmin, xmax] (no GSL_ERROR, as in GSL's
    _e function), else the type's status and value.
    """
    if x < interp.xmin or x > interp.xmax:
        return GSL_EDOM, GSL_NAN
    return _interp_eval(interp, xa, ya, x, a, False)


def gsl_interp_eval_deriv(interp: gsl_interp, xa: np.ndarray, ya: np.ndarray, x: float,
                          a: gsl_interp_accel | None) -> float:
    """The derivative of the interpolant at x (GSL_ERROR "interpolation error" outside [xmin, xmax], and on a type's
    error status)."""
    if x < interp.xmin or x > interp.xmax:
        gsl_error("interpolation error", "interpolation/interp.c", 0, GSL_EDOM)
        return GSL_NAN
    status, dydx = _interp_eval(interp, xa, ya, x, a, True)
    if status != GSL_SUCCESS:
        gsl_error("interpolation error", "interpolation/interp.c", 0, status)
        return GSL_NAN
    return dydx


def gsl_spline_alloc(T: gsl_interp_type, size: int) -> gsl_spline:
    """A spline of type T for size points (GSL_ERROR if size < T.min_size)."""
    if size < T.min_size:
        gsl_error("insufficient number of points for interpolation type", "interpolation/spline.c", 0, GSL_EINVAL)
    return gsl_spline(gsl_interp_alloc(T, size), size)


def gsl_spline_free(spline: gsl_spline | None) -> None:
    """Free a spline: nothing in Python."""
    return None


def gsl_spline_init(spline: gsl_spline, xa: np.ndarray, ya: np.ndarray, size: int) -> int:
    """Copy the data (xa, ya) into the spline and prepare its interpolation object.

    size must equal the spline's size. Returns gsl_interp_init's status (GSL_ERROR "data must match size of spline
    object" if the sizes differ).
    """
    if size != spline.size:
        gsl_error("data must match size of spline object", "interpolation/spline.c", 0, GSL_EINVAL)
        return GSL_EINVAL
    spline.x[:] = np.asarray(xa[:size], dtype=np.float64)
    spline.y[:] = np.asarray(ya[:size], dtype=np.float64)
    return gsl_interp_init(spline.interp, spline.x, spline.y, size)


def gsl_spline_eval_deriv(spline: gsl_spline, x: float, a: gsl_interp_accel | None) -> float:
    """The derivative of the spline at x (gsl_interp_eval_deriv on the spline's copies of the data)."""
    return gsl_interp_eval_deriv(spline.interp, spline.x, spline.y, x, a)


# ---------------------------------------------------------------------------
# Two-dimensional (bilinear) interpolation
# ---------------------------------------------------------------------------
class gsl_interp2d_type:
    """A two-dimensional interpolation type: its name and the minimum number of points in each direction."""

    def __init__(self, name: str, min_size: int) -> None:
        self.name: str = name
        self.min_size: int = min_size


gsl_interp2d_bilinear = gsl_interp2d_type('bilinear', 2)


class gsl_interp2d:
    """A two-dimensional interpolation object: its type, the data's ranges (set by gsl_interp2d_init), and its
    sizes."""

    def __init__(self, T: gsl_interp2d_type, xsize: int, ysize: int) -> None:
        self.type: gsl_interp2d_type = T
        self.xmin: float = 0.0
        self.xmax: float = 0.0
        self.ymin: float = 0.0
        self.ymax: float = 0.0
        self.xsize: int = xsize
        self.ysize: int = ysize


def gsl_interp2d_alloc(T: gsl_interp2d_type, xsize: int, ysize: int) -> gsl_interp2d:
    """A two-dimensional interpolation object for xsize by ysize points (GSL_ERROR if either is below T.min_size)."""
    if xsize < T.min_size or ysize < T.min_size:
        gsl_error("insufficient number of points for interpolation type", "interpolation/interp2d.c", 0,
                  GSL_EINVAL)
    return gsl_interp2d(T, xsize, ysize)


def gsl_interp2d_free(interp: gsl_interp2d | None) -> None:
    """Free a two-dimensional interpolation object: nothing in Python."""
    return None


def gsl_interp2d_set(interp: gsl_interp2d, zarr: np.ndarray, i: int, j: int, z: float) -> int:
    """Store z as the value at (x_i, y_j): zarr[j*xsize + i] = z, in place.

    Returns GSL_SUCCESS (GSL_ERROR if i >= xsize or j >= ysize).
    """
    if i >= interp.xsize:
        gsl_error("x index out of range", "interpolation/interp2d.c", 0, GSL_ERANGE)
        return GSL_ERANGE
    if j >= interp.ysize:
        gsl_error("y index out of range", "interpolation/interp2d.c", 0, GSL_ERANGE)
        return GSL_ERANGE
    zarr[j * interp.xsize + i] = z
    return GSL_SUCCESS


def gsl_interp2d_init(interp: gsl_interp2d, xarr: np.ndarray, yarr: np.ndarray, zarr: np.ndarray, xsize: int,
                      ysize: int) -> int:
    """Prepare interp for the grid (xarr, yarr) and values zarr: store the ranges (bilinear needs nothing else).

    Returns GSL_SUCCESS (GSL_ERROR if the sizes differ from the object's or x or y do not increase strictly).
    """
    if xsize != interp.xsize or ysize != interp.ysize:
        gsl_error("data must match size of interpolation object", "interpolation/interp2d.c", 0, GSL_EINVAL)
        return GSL_EINVAL
    for i in range(1, xsize):
        if not xarr[i-1] < xarr[i]:
            gsl_error("x values must be strictly increasing", "interpolation/interp2d.c", 0, GSL_EINVAL)
            return GSL_EINVAL
    for j in range(1, ysize):
        if not yarr[j-1] < yarr[j]:
            gsl_error("y values must be strictly increasing", "interpolation/interp2d.c", 0, GSL_EINVAL)
            return GSL_EINVAL
    interp.xmin = float(xarr[0])
    interp.xmax = float(xarr[xsize-1])
    interp.ymin = float(yarr[0])
    interp.ymax = float(yarr[ysize-1])
    return GSL_SUCCESS


def gsl_interp2d_eval_extrap_e(interp: gsl_interp2d, xarr: np.ndarray, yarr: np.ndarray, zarr: np.ndarray, x: float,
                               y: float, xa: gsl_interp_accel | None, ya: gsl_interp_accel | None,
                               z: float) -> tuple[int, float]:
    """The bilinear value at (x, y), extrapolated from the edge cell outside the grid.

    The cell [x_i, x_{i+1}] x [y_j, y_{j+1}] that holds (x, y) (the first or last cell in a direction where the
    point is outside the grid); with t = (x - x_i)/(x_{i+1} - x_i) and u = (y - y_j)/(y_{j+1} - y_j), z = (1-t)(1-u)
    z_{i,j} + t (1-u) z_{i+1,j} + t u z_{i+1,j+1} + (1-t) u z_{i,j+1}. xa, ya: accelerators, or None; z: the C's
    output pointer (its value unused). Returns (GSL_SUCCESS, z).
    """
    xsize = interp.xsize
    i = _interp_index(xarr, xsize, x, xa)
    j = _interp_index(yarr, interp.ysize, y, ya)
    x_lo = float(xarr[i])
    x_hi = float(xarr[i+1])
    y_lo = float(yarr[j])
    y_hi = float(yarr[j+1])
    z_ll = float(zarr[j * xsize + i])
    z_hl = float(zarr[j * xsize + i + 1])
    z_lh = float(zarr[(j + 1) * xsize + i])
    z_hh = float(zarr[(j + 1) * xsize + i + 1])
    t = (x - x_lo) / (x_hi - x_lo)
    u = (y - y_lo) / (y_hi - y_lo)
    value = (1.0 - t) * (1.0 - u) * z_ll + t * (1.0 - u) * z_hl + t * u * z_hh + (1.0 - t) * u * z_lh
    return GSL_SUCCESS, value


# ---------------------------------------------------------------------------
# Fixed-order Gauss-Legendre quadrature
# ---------------------------------------------------------------------------
class gsl_integration_glfixed_table:
    """A Gauss-Legendre table of n points: the m = (n+1)/2 non-negative nodes x of [-1, 1] in increasing order
    (x[0] = 0 for odd n) and their weights w."""

    def __init__(self, n: int, x: np.ndarray, w: np.ndarray) -> None:
        self.n: int = n
        self.x: np.ndarray = x
        self.w: np.ndarray = w
        self.precomputed: int = 0


@functools.lru_cache(maxsize=64)
def _gauss_legendre_half(n: int) -> tuple[np.ndarray, np.ndarray]:
    """The non-negative Gauss-Legendre nodes of order n, increasing, and their weights, as read-only arrays.

    Newton's iteration on P_n, evaluated by the three-term recurrence in long double (80-bit on x86-64), from the
    starting values cos(pi (k - 1/4)/(n + 1/2)), k = 1..m, until the steps fall below long double's resolution; the
    weights 2/((1 - x^2) P_n'(x)^2) at the converged nodes, corrected to first order for the nodes' last bit, in long
    double, then rounded to double.
    """
    m = (n + 1) // 2
    ld = np.longdouble
    k = np.arange(1, m + 1, dtype=ld)
    pi = ld("3.14159265358979323846264338327950288")
    x = np.cos(pi * (k - ld(0.25)) / (ld(n) + ld(0.5)))
    if n % 2 == 1:
        x[m-1] = ld(0)
    one = ld(1)
    tiny = np.finfo(ld).eps

    def legendre_pair(xv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_prev = np.ones_like(xv)   # P_0
        p = xv.copy()               # P_1
        for j in range(1, n):
            p_prev, p = p, ((2 * j + 1) * xv * p - j * p_prev) / (j + 1)
        return p, p_prev            # P_n, P_{n-1}

    if n == 1:
        x = np.zeros(1, dtype=ld)
    else:
        for _ in range(100):
            pn, pnm1 = legendre_pair(x)
            one_minus_x2 = (one - x) * (one + x)
            dpn = n * (pnm1 - x * pn) / one_minus_x2
            step = pn / dpn
            if n % 2 == 1:
                step[m-1] = ld(0)
            x = x - step
            if np.max(np.abs(step)) <= 2 * tiny:
                break
    if n == 1:
        w = np.full(1, ld(2))
    else:
        # 2/((1 - x^2) P_n'(x)^2), with P_n' = n (P_{n-1} - x P_n)/(1 - x^2), then moved to the exact node to first
        # order: x* = x - P_n/P_n', and d ln w/dx = -2x/(1 - x^2) there (Legendre's equation), so the last bit of a
        # node near +-1 does not reach the weight.
        pn, pnm1 = legendre_pair(x)
        one_minus_x2 = (one - x) * (one + x)
        dpn = n * (pnm1 - x * pn) / one_minus_x2
        w = 2 / (one_minus_x2 * dpn * dpn)
        w = w * (one + 2 * x * (pn / dpn) / one_minus_x2)
    xs = np.array(x[::-1], dtype=np.float64)
    ws = np.array(w[::-1], dtype=np.float64)
    if n % 2 == 1:
        xs[0] = 0.0
    xs.flags.writeable = False
    ws.flags.writeable = False
    return xs, ws


def gsl_integration_glfixed_table_alloc(n: int) -> gsl_integration_glfixed_table:
    """The Gauss-Legendre table of n points.

    n: the number of points (GSL_ERROR if n is 0). Returns the table. Not bitwise: GSL takes some orders from printed
    tables and computes the others by its own iteration. Here the nodes come from Newton's iteration on the Legendre
    recurrence in long double (80-bit on x86-64) and the weights 2/((1 - x^2) P_n'(x)^2) are computed there
    too, then rounded to double: nodes within an ulp, weights within a few 1e-16 (relative) of the exact values,
    stored as their non-negative half.
    """
    if n == 0:
        gsl_error("n must be positive", "integration/glfixed.c", 0, GSL_EINVAL)
    xs, ws = _gauss_legendre_half(int(n))
    return gsl_integration_glfixed_table(int(n), xs, ws)


def gsl_integration_glfixed_table_free(t: gsl_integration_glfixed_table | None) -> None:
    """Free a Gauss-Legendre table: nothing in Python."""
    return None


def gsl_integration_glfixed(f: gsl_function, a: float, b: float, t: gsl_integration_glfixed_table) -> float:
    """The n-point Gauss-Legendre estimate of the integral of f over [a, b], summed as the symmetric pairs from the
    centre outwards (the centre point first for odd n), then scaled by (b - a)/2.

    f: the function, called as f.function(x, f.params); a, b: the limits; t: the table. Returns the estimate.
    """
    n = t.n
    m = (n + 1) // 2
    A = 0.5 * (b - a)
    B = 0.5 * (b + a)
    x = t.x
    w = t.w
    func = f.function
    params = f.params
    if n % 2 == 1:
        total = float(w[0]) * func(B, params)
        start = 1
    else:
        total = 0.0
        start = 0
    for i in range(start, m):
        Ax = A * float(x[i])
        total += float(w[i]) * (func(B + Ax, params) + func(B - Ax, params))
    return A * total


def gsl_integration_glfixed_point(a: float, b: float, i: int, xi: float, wi: float,
                                  t: gsl_integration_glfixed_table) -> tuple[int, float, float]:
    """The i-th point of the n-point Gauss-Legendre rule on [a, b], the points in increasing order, and its weight.

    a, b: the interval; i: 0 to n-1; xi, wi: the C's output pointers (their values unused); t: the table. Returns
    (status, xi, wi): GSL_SUCCESS (GSL_ERROR "i must be less than t->n" if i >= n).
    """
    n = t.n
    if i >= n:
        gsl_error("i must be less than t->n", "integration/glfixed.c", 0, GSL_EINVAL)
        return GSL_EINVAL, xi, wi
    m = (n + 1) // 2
    half = n // 2
    A = 0.5 * (b - a)
    B = 0.5 * (b + a)
    if i < half:
        k = m - 1 - i
        node = -float(t.x[k])
    else:
        k = i - half
        node = float(t.x[k])
    return GSL_SUCCESS, B + A * node, A * float(t.w[k])


# ---------------------------------------------------------------------------
# Special functions
# ---------------------------------------------------------------------------
def gsl_sf_Si(x: float) -> float:
    """The sine integral Si(x), the integral of sin(t)/t from 0 to x. From scipy.special.sici: agrees with GSL to a
    few units in the last place, not bitwise."""
    return float(scipy.special.sici(x)[0])


def gsl_sf_Ci(x: float) -> float:
    """The cosine integral Ci(x) for x > 0 (GSL_ERROR "domain error" for x <= 0). From scipy.special.sici: agrees with
    GSL to a few units in the last place, not bitwise."""
    if not x > 0.0:
        gsl_error("domain error", "specfunc/sinint.c", 0, GSL_EDOM)
        return GSL_NAN
    return float(scipy.special.sici(x)[1])


def gsl_sf_gamma(x: float) -> float:
    """Gamma(x) (GSL_ERROR "domain error" at 0 and the negative integers, "overflow" for x >= 171.0, GSL's
    GSL_SF_GAMMA_XMAX). From math.gamma: agrees with GSL's to a few units in the last place, not bitwise."""
    if x <= 0.0 and x == math.floor(x):
        gsl_error("domain error", "specfunc/gamma.c", 0, GSL_EDOM)
        return GSL_NAN
    if x >= 171.0:
        gsl_error("overflow", "specfunc/gamma.c", 0, GSL_EOVRFLW)
        return math.inf
    try:
        return math.gamma(x)
    except OverflowError:
        gsl_error("overflow", "specfunc/gamma.c", 0, GSL_EOVRFLW)
        return math.inf


def _gamma_inc_cf(a: float, x: float) -> float:
    """Gamma(a, x) for x >= 1 and any real a, from its continued fraction (Abramowitz & Stegun 6.5.31), evaluated
    by the modified Lentz method: e^-x x^a / (x + 1 - a - 1 (1 - a)/(x + 3 - a - 2 (2 - a)/(x + 5 - a - ...)))."""
    tiny = 1e-300
    bq = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / bq
    h = d
    for k in range(1, 10000):
        an = -k * (k - a)
        bq += 2.0
        d = an * d + bq
        if math.fabs(d) < tiny:
            d = tiny
        c = bq + an / c
        if math.fabs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if math.fabs(delta - 1.0) < 0.5 * GSL_DBL_EPSILON:
            break
    return math.exp(-x + a * math.log(x)) * h


def gsl_sf_gamma_inc(a: float, x: float) -> float:
    """The unnormalized upper incomplete Gamma function Gamma(a, x), the integral of t^(a-1) e^-t from x to infinity,
    for any real a and x >= 0 (GSL_ERROR "domain error" for x < 0).

    x = 0 gives Gamma(a); a = 0, E1(x); a > 0, scipy.special.gammaincc(a, x) Gamma(a); a < 0, for x >= 1 the
    continued fraction (Abramowitz & Stegun 6.5.31), and for x < 1 the downward recurrence Gamma(a-1, x) =
    (Gamma(a, x) - x^(a-1) e^-x)/(a-1) from the fractional part of a (from E1(x) for an integer a). Agrees with GSL to
    rounding, not bitwise.
    """
    if x < 0.0:
        gsl_error("domain error", "specfunc/gamma_inc.c", 0, GSL_EDOM)
        return GSL_NAN
    if x == 0.0:
        return gsl_sf_gamma(a)
    if a == 0.0:
        return float(scipy.special.exp1(x))
    if a > 0.0:
        return float(scipy.special.gammaincc(a, x)) * gsl_sf_gamma(a)
    if x >= 1.0:
        return _gamma_inc_cf(a, x)
    # a < 0, x < 1: up from the fractional part of a, then down by the recurrence.
    s = a - math.floor(a)
    if s == 0.0:
        g = float(scipy.special.exp1(x))
    else:
        g = float(scipy.special.gammaincc(s, x)) * math.gamma(s)
    log_x = math.log(x)
    while s > a + 0.5:
        g = (g - math.exp((s - 1.0) * log_x - x)) / (s - 1.0)
        s -= 1.0
    return g


def gsl_sf_erf_e(x: float, result: gsl_sf_result) -> tuple[int, gsl_sf_result]:
    """The error function erf(x).

    result: the C's output pointer, written and returned. Returns (GSL_SUCCESS, result). result.val is math.erf(x)
    (agrees with GSL's to a few units in the last place, not bitwise); result.err is 2 DBL_EPSILON |val|, near GSL's
    estimate, not GSL's own.
    """
    if not isinstance(result, gsl_sf_result):
        result = gsl_sf_result()
    result.val = math.erf(x)
    result.err = 2.0 * GSL_DBL_EPSILON * math.fabs(result.val)
    return GSL_SUCCESS, result


def gsl_sf_lngamma_complex_e(zr: float, zi: float, lnr: gsl_sf_result,
                             arg: gsl_sf_result) -> tuple[int, gsl_sf_result, gsl_sf_result]:
    """log Gamma(z) for complex z = zr + i zi: lnr.val = log|Gamma(z)|, arg.val = arg Gamma(z) restricted to
    [-pi, pi], as GSL restricts it.

    lnr, arg: the C's output pointers, written and returned. Returns (GSL_SUCCESS, lnr, arg) (GSL_ERROR "domain
    error" at the poles, zi = 0 and zr a non-positive integer). From scipy.special.loggamma and math.remainder: agrees
    with GSL's to a few units in the last place, not bitwise; err is 2 DBL_EPSILON times the value, not GSL's
    estimate.
    """
    if not isinstance(lnr, gsl_sf_result):
        lnr = gsl_sf_result()
    if not isinstance(arg, gsl_sf_result):
        arg = gsl_sf_result()
    if zi == 0.0 and zr <= 0.0 and zr == math.floor(zr):
        gsl_error("domain error", "specfunc/gamma.c", 0, GSL_EDOM)
        lnr.val = GSL_NAN
        arg.val = GSL_NAN
        return GSL_EDOM, lnr, arg
    lg = complex(scipy.special.loggamma(complex(zr, zi)))
    lnr.val = lg.real
    lnr.err = 2.0 * GSL_DBL_EPSILON * math.fabs(lnr.val)
    arg.val = math.remainder(lg.imag, 2.0 * math.pi)
    arg.err = 2.0 * GSL_DBL_EPSILON * math.fabs(arg.val)
    return GSL_SUCCESS, lnr, arg


def gsl_sf_lngamma_complex_array(zr: float, zi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Not in GSL: gsl_sf_lngamma_complex_e for one real part zr > 0 and an array of imaginary parts zi, as two
    arrays (log|Gamma(z)|, arg Gamma(z) in [-pi, pi]), each element the value the scalar routine returns
    (scipy.special.loggamma evaluates an array's elements as it evaluates single numbers)."""
    z = np.empty(len(zi), dtype=np.complex128)
    z.real = zr
    z.imag = zi
    lg = scipy.special.loggamma(z)
    return lg.real.copy(), _remainder_array(lg.imag, 2.0 * math.pi)


def _remainder_array(x: np.ndarray, y: float) -> np.ndarray:
    """Not in GSL: math.remainder(v, y) for every element v of x and a finite y > 0, by NumPy's elementwise
    operations in the steps math.remainder takes (the exact fmod of the absolute values; the nearer of the two
    multiples; in a tie the even one), so that each element is the value math.remainder returns; a NaN or an
    infinity in x gives NaN where math.remainder gives NaN or raises. The steps follow CPython's m_remainder
    (Modules/mathmodule.c; PSF License Agreement, in LICENSES/CPython-PSF-2.0.txt)."""
    absx = np.abs(x)
    with np.errstate(invalid="ignore"):
        mod = np.fmod(absx, y)
        c = y - mod
        tie = mod - 2.0 * np.fmod(0.5 * (absx - mod), y)
    r = np.where(mod < c, mod, np.where(mod > c, -c, tie))
    return np.copysign(1.0, x) * r


def gsl_sf_legendre_Pl_array(lmax: int, x: float, result_array: np.ndarray) -> int:
    """P_l(x) for l = 0 to lmax into result_array, in place, by the upward recurrence (l+1) P_{l+1} = (2l+1) x P_l -
    l P_{l-1}, from P_0 = 1 and P_1 = x.

    Returns GSL_SUCCESS (GSL_ERROR "domain error" for lmax < 0 or |x| > 1).
    """
    if lmax < 0 or x < -1.0 or x > 1.0:
        gsl_error("domain error", "specfunc/legendre_poly.c", 0, GSL_EDOM)
        return GSL_EDOM
    vals = [0.0] * (lmax + 1)
    vals[0] = 1.0
    if lmax >= 1:
        vals[1] = x
        p_prev = 1.0
        p = x
        for ell in range(1, lmax):
            p_prev, p = p, ((2 * ell + 1) * x * p - ell * p_prev) / (ell + 1)
            vals[ell+1] = p
    result_array[:lmax+1] = vals
    return GSL_SUCCESS


def gsl_sf_legendre_Pl_deriv_array(lmax: int, x: float, result_array: np.ndarray,
                                   result_deriv_array: np.ndarray) -> int:
    """P_l(x) and dP_l/dx for l = 0 to lmax into result_array and result_deriv_array, in place: P_l by the upward
    recurrence (gsl_sf_legendre_Pl_array), dP_l/dx by P'_{l+1} = x P'_l + (l+1) P_l from P'_0 = 0, which needs no
    division by 1 - x^2 and so stays accurate up to x = +1 and x = -1 (where it gives P'_l(1) = l(l+1)/2 exactly).

    Returns GSL_SUCCESS (GSL_ERROR "domain error" for lmax < 0 or |x| > 1).
    """
    if lmax < 0 or x < -1.0 or x > 1.0:
        gsl_error("domain error", "specfunc/legendre_poly.c", 0, GSL_EDOM)
        return GSL_EDOM
    if accel.USE_NUMBA:  # the Numba kernel of the recurrence below (accel.py)
        _legendre_Pl_deriv_array_nb(lmax, float(x), result_array, result_deriv_array)
        return GSL_SUCCESS
    vals = [0.0] * (lmax + 1)
    ders = [0.0] * (lmax + 1)
    vals[0] = 1.0
    if lmax >= 1:
        vals[1] = x
        ders[1] = 1.0
        p_prev = 1.0
        p = x
        dp = 1.0
        for ell in range(1, lmax):
            dp = x * dp + (ell + 1) * p
            p_prev, p = p, ((2 * ell + 1) * x * p - ell * p_prev) / (ell + 1)
            vals[ell+1] = p
            ders[ell+1] = dp
    result_array[:lmax+1] = vals
    result_deriv_array[:lmax+1] = ders
    return GSL_SUCCESS


@accel.njit
def _legendre_Pl_deriv_array_nb(lmax, x, result_array, result_deriv_array):
    """Numba kernel of gsl_sf_legendre_Pl_deriv_array's recurrences, in their operations and order.

    Parameters: lmax >= 0; x in [-1, 1]; result_array, result_deriv_array [>= lmax+1], written at 0..lmax.
    Returns: nothing.
    """
    result_array[0] = 1.0
    result_deriv_array[0] = 0.0
    if lmax >= 1:
        result_array[1] = x
        result_deriv_array[1] = 1.0
        p_prev = 1.0
        p = x
        dp = 1.0
        for ell in range(1, lmax):
            dp = x * dp + (ell + 1) * p
            p_prev, p = p, ((2 * ell + 1) * x * p - ell * p_prev) / (ell + 1)
            result_array[ell+1] = p
            result_deriv_array[ell+1] = dp
