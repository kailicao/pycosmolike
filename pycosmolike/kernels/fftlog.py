"""FFTLog: the non-Limber engines' transforms of the radial kernels, phase 1 (bias, pad, forward FFT, window) and
phase 2 (the Gamma-function kernel per multipole, the inverse FFTs, the normalization).

The translation's `cfftlog_ells_p1` and `cfftlog_ells_p2` (of cosmolike/cosmo2D.c, their Numba path) and their
kernels, in their operations, without state: the FFTW plans of the translation's code hold only the transforms'
sizes, so the transforms are NumPy's real FFTs called as the translation's `fftw.py` calls them, and the window and
the work arrays are built at each call.

"""

import cmath
import math

import numpy as np

from pycosmolike.kernels import _accel

# The Lanczos coefficients of the Gamma function (g = 7, 9 terms), as cosmo2D.py's `_cfftlog_ells_p2_pfac`.
PFAC = np.array([0.99999999999980993227684700473478,
                 676.520368121885098567009190444019,
                 -1259.13921672240287047156078755283,
                 771.3234287776530788486528258894,
                 -176.61502916214059906584551354,
                 12.507343278686904814458936853,
                 -0.13857109526572011689554707,
                 9.984369578019570859563e-6,
                 1.50563273514931155834e-7])


def forward(x: np.array, fx: np.array, Nx: int, cfg: list, toutfwd: np.array, eta_m: np.array, N: np.array, Nmax: int,
            active: "np.array | None", SIZE1: int, SIZE2: int) -> None:
    """Phase 1: each active row fx[i][j] biased by x^-nu, zero-padded to N[j][2], forward-transformed (real FFT),
    the top of its spectrum tapered by the c-window; zero coefficients for an inactive slot; the frequencies eta_m.

    Explained in: pycosmolike/kernels/fftlog.py.
    Corresponds to: cosmolike/cosmo2D.c#cfftlog_ells_p1.
    """
    fb = np.empty((SIZE1, SIZE2, Nmax))
    if active is None:
        act = np.ones((SIZE1, SIZE2), dtype=np.int64)
    else:
        act = np.asarray(active[:SIZE1, :SIZE2], dtype=np.int64)
    nus = np.array([cfg[j].nu for j in range(SIZE2)])
    _bias_nb(SIZE1, SIZE2, np.asarray(N, dtype=np.int64), Nx, x, fx, nus, act, fb)
    W_table = np.empty((SIZE2, Nmax//2 + 1))
    W_kmax = np.empty(SIZE2, dtype=np.int32)
    inv_2pi = 1.0 / (2.0 * math.pi)
    for j in range(SIZE2):
        cww = cfg[j].c_window_width
        if not (cww > 0) or not (cww < 1):
            raise ValueError("FFTLog: improper window width")
        halfN = int(N[j, 2]) // 2
        kmax = int(halfN * cww)
        if kmax <= 0:
            raise ValueError("FFTLog: kmax <= 0 in c-window")
        W_kmax[j] = kmax
        for k in range(0, kmax + 1):
            W_table[j, k] = float(k) / kmax - math.sin(2.0 * math.pi * k / kmax) * inv_2pi
    for j in range(SIZE2):  # each component's active rows in one batched transform, then the taper on the batch
        n = int(N[j, 2])
        halfN = n//2
        kmax = int(W_kmax[j])
        rows = [i for i in range(SIZE1) if active is None or active[i][j]]
        idle = [i*SIZE2 + j for i in range(SIZE1) if not (active is None or active[i][j])]
        if idle:
            toutfwd[idle, :Nmax//2+1] = 0.0
        if rows:
            out = np.fft.rfft(np.array(fb[rows, j, :n], dtype=np.float64), n, axis=-1)
            out[:, halfN-kmax:halfN+1] *= W_table[j, kmax::-1]  # entry halfN - k by W[k], k = 0..kmax
            toutfwd[[i*SIZE2 + j for i in rows], :halfN+1] = out
    dlnx = math.log(x[1]/x[0])
    for j in range(SIZE2):
        scale = (2.0*math.pi/(dlnx * int(N[j, 2])))
        eta_m[j, :int(N[j, 2])//2+1] = scale * np.arange(int(N[j, 2])//2+1)  # scale*q, q = 0..N/2


def inverse(x: np.array, Nx: int, cfg: list, LMAX: int, y: np.array, Fy: np.array, toutfwd: np.array,
            eta_m: np.array, N: np.array, Nmax: int, ks: int, ke: int, converged: np.array,
            active: "np.array | None", SIZE1: int, SIZE2: int) -> bool:
    """Phase 2 for the multipoles ks..ke-1: the wavenumbers y[i][k][q] = (k + 1)/x[Nx-1-q], the Gamma-function kernel
    gl, and for each row not converged, Fy[i][j][k] = the inverse transform of toutfwd times the phase and gl,
    normalized by sqrt(pi)/(4 N (k+1)^nu) x^nu (zero for an inactive slot). Returns False, with y written and Fy
    untouched, when an argument of the Gamma function is not finite (the caller then runs the translation's phase 2,
    whose plain loop gives cmath's special values).

    Explained in: pycosmolike/kernels/fftlog.py.
    Corresponds to: cosmolike/cosmo2D.c#cfftlog_ells_p2 (its Numba path).
    """
    kmax = ke if (ke < LMAX) else LMAX
    BLOCK = ke - ks
    sqrtpi = math.sqrt(math.pi)
    ln2 = math.log(2.)
    x0 = x[0]
    dlnx = math.log(x[1]/x[0])
    clogpi = cmath.log(math.pi)
    ln2pio2 = 0.5*math.log(2*math.pi)
    base_j = np.empty(SIZE2)
    for j in range(SIZE2):
        base_j[j] = x0 / math.exp(2 * int(N[j, 0]) * dlnx)
    _y_nb(SIZE1, Nx, ks, kmax, x, y)
    nq = np.array([int(N[j, 2])//2 + 1 for j in range(SIZE2)], dtype=np.int64)
    deriv = np.array([cfg[j].derivative for j in range(SIZE2)], dtype=np.int64)
    nus = np.array([cfg[j].nu for j in range(SIZE2)])
    if not np.all((deriv >= 0) & (deriv <= 2)):
        return False
    key = _gl_key(SIZE2, BLOCK, Nmax, ks, ke, nq, deriv, nus, eta_m)
    gl = _GL_KEPT.get(key)  # It depends on the block and the configuration only: computed once, then kept.
    if gl is None:
        gl = np.empty((SIZE2, BLOCK, Nmax//2+1), dtype=np.complex128)
        if not _gl_nb(SIZE2, ks, ke, nq, deriv, nus, eta_m, PFAC, clogpi, ln2pio2, ln2, gl):
            return False
        if len(_GL_KEPT) >= _GL_KEPT_MAX:
            _GL_KEPT.clear()
        _GL_KEPT[key] = gl
    x_pow_nu = np.empty((SIZE2, Nx))
    _x_pow_nu_nb(SIZE2, Nx, np.asarray(x, dtype=np.float64), nus, x_pow_nu)
    if active is None:
        act = np.ones((SIZE1, SIZE2), dtype=np.int64)
    else:
        act = np.asarray(active[:SIZE1, :SIZE2], dtype=np.int64)
    done = (np.asarray(converged[:SIZE1]) != 0).astype(np.int64)
    idx = np.empty((SIZE1*SIZE2*max(kmax - ks, 0), 3), dtype=np.int64)
    count = np.empty(SIZE2, dtype=np.int64)
    nrows = _rows_nb(SIZE1, SIZE2, ks, kmax, Nx, done, act, Fy, idx, count)
    if nrows == 0:
        return True
    idx = idx[:nrows]
    spec = np.empty((nrows, int(np.max(nq))), dtype=np.complex128)
    _phase_nb(idx, SIZE2, ks, nq, y, toutfwd, eta_m, gl, base_j, spec)
    nfft = np.array([int(N[j, 2]) for j in range(SIZE2)], dtype=np.int64)
    npad = np.array([int(N[j, 0]) for j in range(SIZE2)], dtype=np.int64)
    obs = np.empty((nrows, int(np.max(nfft))))
    first = 0
    for j in range(SIZE2):  # The rows of each component, a contiguous block, in one batched inverse transform.
        last = first + int(count[j])
        if last > first:
            n = int(nfft[j])
            np.fft.irfft(spec[first:last, :n // 2 + 1], n, norm="forward", axis=-1, out=obs[first:last, :n])
        first = last
    _scale_nb(idx, Nx, nfft, npad, nus, sqrtpi, obs, x_pow_nu, Fy)
    return True


@_accel.njit
def _rows_nb(SIZE1, SIZE2, ks, kmax, Nx, done, act, Fy, idx, count):
    """The rows (i, j, k) that `inverse` transforms, written into idx grouped by the component j (count[j] rows each,
    in the order of j): every row i not done, component j, and multipole k = ks..kmax-1 whose slot is active; an
    inactive slot's Fy[i][j][k][:Nx] is set to zero instead. Returns the number of rows."""
    n = 0
    for j in range(SIZE2):
        count[j] = 0
        for i in range(SIZE1):
            if done[i] != 0:
                continue
            for k in range(ks, kmax):
                if act[i, j] == 0:
                    for q in range(Nx):
                        Fy[i, j, k, q] = 0.0
                    continue
                idx[n, 0] = i
                idx[n, 1] = j
                idx[n, 2] = k
                n += 1
                count[j] += 1
    return n


@_accel.njit
def _x_pow_nu_nb(SIZE2, Nx, x, nus, x_pow_nu):
    """x_pow_nu[j][q] = x[Nx-1-q]^nu_j (x itself where nu_j = 1), as cosmolike/cosmo2D.c#cfftlog_ells_p2 tabulates
    it."""
    for j in range(SIZE2):
        for q in range(Nx):
            xr = x[Nx - 1 - q]
            x_pow_nu[j, q] = xr if (nus[j] == 1.0) else math.pow(xr, nus[j])


_GL_KEPT: dict = {}  # The Gamma-function tables kept between calls, by every input their kernel reads.
# Emptied when it holds this many tables (a run uses one per block of multipoles and engine).
_GL_KEPT_MAX = 256


def _gl_key(SIZE2, BLOCK, Nmax, ks, ke, nq, deriv, nus, eta_m) -> tuple:
    """The key of a kept gl: the sizes, the block, and the bytes of nq, the derivatives, nu, and the frequencies
    eta_m[j][:nq[j]] (all that the kernel reads)."""
    return (SIZE2, BLOCK, Nmax, ks, ke, nq.tobytes(), deriv.tobytes(), nus.tobytes(),
            tuple(np.ascontiguousarray(eta_m[j][:nq[j]], dtype=np.float64).tobytes() for j in range(SIZE2)))


@_accel.njit
def _bias_nb(SIZE1, SIZE2, N, Nx, x, fx, nus, act, fb):
    """fb[i][j] = fx[i][j]/x^nu between N[j][0] zeros in front and zeros up to N[j][2], for the active slots (the
    loop of cosmolike/cosmo2D.c#cfftlog_ells_p1, in its operations)."""
    for i in range(SIZE1):
        for j in range(SIZE2):
            if act[i, j] == 0:
                continue
            for k in range(0, N[j, 0]):
                fb[i, j, k] = 0.
            for k in range(N[j, 0], N[j, 0] + N[j, 1]):
                q = k - N[j, 0]
                fb[i, j, k] = fx[i, j, q] / math.pow(x[q], nus[j])
            for k in range(N[j, 0] + N[j, 1], N[j, 2]):
                fb[i, j, k] = 0.


# From pycosmolike/_translated/cosmolike/cosmo2D.py (_cfftlog_ells_p2_y_nb)
@_accel.njit
def _y_nb(SIZE1, Nx, ks, kmax, x, y):
    """y[i][k][q] = (k + 1)/x[Nx-1-q] for k = ks..kmax-1: the first row by this division, the samples innermost, and
    the other rows as copies of it (the value does not depend on the row)."""
    if SIZE1 <= 0:
        return
    for k in range(ks, kmax):
        kk = k + 1.
        for q in range(Nx):
            y[0, k, q] = kk / x[Nx - 1 - q]
    for i in range(1, SIZE1):
        for k in range(ks, kmax):
            for q in range(Nx):
                y[i, k, q] = y[0, k, q]


# From pycosmolike/_translated/cosmolike/cosmo2D.py (_cfftlog_lngamma_part_nb)
@_accel.njit_inline
def _lngamma_part_nb(a, pfac, clogpi, ln2pio2):
    """ln Gamma(a) (Lanczos, with the reflection for Re a < 1/2) in the translation's plain loop's complex operations;
    (value, False), or (0, True) when an argument of log or sin is not finite. A sine that overflows to infinity is
    kept, as the C library's csin returns it: The value's real part is then minus infinity."""
    if a.real < 0.5:
        tmp = complex(pfac[0], 0.0)
        for w in range(1, 9): tmp += _accel.cdiv_np(complex(pfac[w], 0.0), (-a) + w)
        t = (-a) + 7.5
        s = math.pi*a
        if not (math.isfinite(s.real) and math.isfinite(s.imag) and math.isfinite(t.real) and math.isfinite(t.imag)
                and math.isfinite(tmp.real) and math.isfinite(tmp.imag)):
            return 0j, True
        sn = _accel.csin(s)
        if math.isnan(sn.real) or math.isnan(sn.imag):
            return 0j, True
        if math.isinf(sn.real) or math.isinf(sn.imag):  # The sine overflowed: cmath.log's value of an infinity.
            lsn = complex(math.inf, math.atan2(sn.imag, sn.real))
        else:
            lsn = _accel.clog(sn)
        return clogpi - lsn - (ln2pio2 + ((-a) + 0.5)*_accel.clog(t) - t + _accel.clog(tmp)), False
    tmp = complex(pfac[0], 0.0)
    for w in range(1, 9): tmp += _accel.cdiv_np(complex(pfac[w], 0.0), (a-1) + w)
    t = (a-1) + 7.5
    if not (math.isfinite(t.real) and math.isfinite(t.imag) and math.isfinite(tmp.real) and math.isfinite(tmp.imag)):
        return 0j, True
    return ln2pio2 + ((a-1) + 0.5)*_accel.clog(t) - t + _accel.clog(tmp), False


# From pycosmolike/_translated/cosmolike/cosmo2D.py (_cfftlog_ells_p2_gl_nb)
@_accel.njit
def _gl_nb(SIZE2, ks, ke, nq, deriv, nus, eta_m, pfac, clogpi, ln2pio2, ln2, gl):
    """The Gamma-function ratio gl[j][k-ks][q] at the block's first two multipoles, then the recurrence, for the
    derivative 0, 1, or 2; False when an argument is not finite."""
    for j in range(SIZE2):
        nu = nus[j]
        d = deriv[j]
        ks2 = (ks + 2) if (ks + 2 < ke) else ke
        for k in range(ks, ks2):
            for q in range(0, nq[j]):
                z = nu + 1j*eta_m[j, q]
                if d == 0:
                    a1 = 0.5*(k + z)
                    a2 = 0.5*(3 + k - z)
                elif d == 1:
                    a1 = 0.5*(k + z - 1.)
                    a2 = 0.5*(4 + k - z)
                else:
                    a1 = 0.5*(k + z - 2)
                    a2 = 0.5*(5 + k - z)
                part1, bad1 = _lngamma_part_nb(a1, pfac, clogpi, ln2pio2)
                part2, bad2 = _lngamma_part_nb(a2, pfac, clogpi, ln2pio2)
                if bad1 or bad2:
                    return False
                if d == 0:
                    e = z*ln2 + part1 - part2
                elif d == 1:
                    e = (z-1)*ln2 + part1 - part2
                else:
                    e = (z-2)*ln2+part1-part2
                if not (math.isfinite(e.imag) and (math.isfinite(e.real) or e.real == -math.inf)):
                    return False  # (An exponent of minus infinity, from an overflowed sine, gives a zero below.)
                if d == 0:
                    gl[j, k-ks, q] = _accel.cexp(e)
                elif d == 1:
                    gl[j, k-ks, q] = -(z-1)*_accel.cexp(e)
                else:
                    gl[j, k-ks, q] = (z-1)*(z-2)*_accel.cexp(e)
        for q in range(0, nq[j]):
            for k in range(ks + 2, ke):
                z = nu + 1j*eta_m[j, q]
                if d == 0:
                    gl[j, k-ks, q] = _accel.cdiv_np(gl[j, k-ks-2, q] * (k-2+z), k + 1 - z)
                elif d == 1:
                    gl[j, k-ks, q] = _accel.cdiv_np(gl[j, k-ks-2, q] * (k - 3 + z), k + 2 - z)
                else:
                    gl[j, k-ks, q] = _accel.cdiv_np(gl[j, k-ks-2, q] * (k - 4 + z), k + 3 - z)
    return True


# From pycosmolike/_translated/cosmolike/cosmo2D.py (_cfftlog_ells_p2_phase_nb)
@_accel.njit
def _phase_nb(idx, SIZE2, ks, nq, y, toutfwd, eta_m, gl, base_j, spec):
    """spec[r][q] = conj(toutfwd * phasor * gl) for the listed rows (i, j, k), the phasor by recurrence, refreshed
    exactly every 1024 steps."""
    for r in range(idx.shape[0]):
        i = idx[r, 0]
        j = idx[r, 1]
        k = idx[r, 2]
        lnbase = math.log(base_j[j] * y[i, k, 0])
        delta_phase = -eta_m[j, 1] * lnbase
        step_im = math.sin(delta_phase)
        step_re = math.cos(delta_phase)
        phasor_re = 1.0
        phasor_im = 0.0
        for q in range(nq[j]):
            val = toutfwd[i*SIZE2+j, q]
            if q > 0 and (q % 1024) == 0:
                exact_phase = -eta_m[j, q] * lnbase
                phasor_im = math.sin(exact_phase)
                phasor_re = math.cos(exact_phase)
            val *= phasor_re + 1j * phasor_im
            new_re = phasor_re*step_re - phasor_im*step_im
            new_im = phasor_re*step_im + phasor_im*step_re
            phasor_re = new_re
            phasor_im = new_im
            val *= gl[j, k-ks, q]
            spec[r, q] = np.conj(val)


# From pycosmolike/_translated/cosmolike/cosmo2D.py (_cfftlog_ells_p2_scale_nb)
@_accel.njit
def _scale_nb(idx, Nx, nfft, npad, nu, sqrtpi, obs, x_pow_nu, Fy):
    """Fy[i][j][k][q] = (ob[q] prefactor) x^nu[q], ob the inverse transform past the front guard band."""
    for r in range(idx.shape[0]):
        i = idx[r, 0]
        j = idx[r, 1]
        k = idx[r, 2]
        prefactor = sqrtpi / (4.0 * nfft[j] * math.pow(float(k + 1), nu[j]))
        for q in range(Nx):
            Fy[i, j, k, q] = obs[r, npad[j] + q] * prefactor * x_pow_nu[j, q]
