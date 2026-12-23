"""The angular operators' other forms: on the flat sky, and at the bins' centers in place of their averages.

Functions
---------
bessel_integral : int_0^y t J_n(t) dt, n = 0, 2, or 4.
flat_sky_operators : The operators of xi_+, xi_-, gamma_t, and w on the flat sky, averaged over each bin.
center_operators : The operators at each bin's center, on the curved or the flat sky.
taper : The weights that end a point's sum over multipoles smoothly.

Notes
-----
An operator K_l takes a spectrum to a correlation, sum_l K_l C_l. On the curved sky it is (2l + 1)/(4 pi) times
Wigner's d^l_mn, (m, n) = (2, 2), (2, -2), (2, 0), and (0, 0) for xi_+, xi_-, gamma_t, and w; on the flat sky,
(l + 1/2)/(2 pi) J_n((l + 1/2) theta), n = 0, 4, 2, 0. The averages over an annulus weigh with sin(theta) and theta.
The spectra are the same in both forms, with their own factors of the curved sky. The convention is that of the
covariance's operators; `TwoPoint.setup` multiplies each source leg by sqrt((l - 1)(l + 2)/(l(l + 1))), the vector's.

"""

import math

import numpy as np

ORDERS = (0, 4, 2, 0)  # The Bessel functions of xi_+, xi_-, gamma_t, and w.
SERIES_BELOW, SERIES_TERMS = 1.0, 12  # Below this argument, a power series: the closed forms' terms cancel there.
NARROW = 1e-6  # The half-width, over the angle, of the annulus that stands for a bin's center on the curved sky.


def bessel_integral(n: int, y: np.array) -> np.array:
    """int_0^y t J_n(t) dt: y J_1 (n = 0), 2 - y J_1 - 2 J_0 (n = 2), 4 + (y - 8/y) J_1 - 8 J_2 (n = 4)."""
    from scipy.special import j0, j1
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    small = y < SERIES_BELOW
    s = y[small]
    out[small] = sum((-1)**k*s**(2*k + n + 2)/(2.0**(2*k + n)*math.factorial(k)*math.factorial(k + n)*(2*k + n + 2))
                     for k in range(SERIES_TERMS))
    t = y[~small]
    if n == 0:
        out[~small] = t*j1(t)
    elif n == 2:
        out[~small] = 2.0 - t*j1(t) - 2.0*j0(t)
    elif n == 4:
        out[~small] = 4.0 + (t - 8.0/t)*j1(t) - 8.0*(2.0*j1(t)/t - j0(t))
    else:
        raise ValueError(f"bessel_integral: n = 0, 2, or 4, not {n}")
    return out


def _without_low_modes(kernels: np.array) -> np.array:
    kernels[:, :, 0] = 0.0
    kernels[:3, :, 1] = 0.0  # Shear has no mode below l = 2.
    return kernels


def flat_sky_operators(edges_rad: np.array, ell_max: int) -> np.array:
    """The flat sky's operators averaged over the annuli between `edges_rad`, as an array `(4, nbin, ell_max + 1)`."""
    edges = np.asarray(edges_rad, dtype=float)
    x = np.arange(ell_max + 1) + 0.5
    integrals = {n: bessel_integral(n, edges[:, None]*x) for n in set(ORDERS)}
    norm = 1.0/(np.pi*x*np.diff(edges**2)[:, None])
    return _without_low_modes(np.array([np.diff(integrals[n], axis=0)*norm for n in ORDERS]))


def center_operators(theta_rad: np.array, ell_max: int, sky: str = "curved") -> np.array:
    """The operators at the angles `theta_rad`, as an array `(4, ntheta, ell_max + 1)`."""
    theta = np.asarray(theta_rad, dtype=float)
    if sky == "flat":
        from scipy.special import jv
        x = np.arange(ell_max + 1) + 0.5
        return _without_low_modes(np.array([x/(2*np.pi)*jv(n, theta[:, None]*x) for n in ORDERS]))
    if sky != "curved":
        raise ValueError(f"center_operators: sky curved or flat, not {sky!r}")
    from pycosmolike._translated.cosmolike.covariances.components_interface_cov import covariance_realspace_operator
    return np.concatenate([covariance_realspace_operator(t*np.array([1 - NARROW, 1 + NARROW]), ell_max, 64)
                           for t in theta], axis=1)


def taper(ell_max: int) -> np.array:
    """1 up to half of `ell_max`, then down to 0 there, with two continuous derivatives: At a single angle the sum's
    terms oscillate with a slowly falling amplitude, so that a sharp end leaves a ringing (about 1/(l theta), 1% of w at
    2.5 arcmin for l = 100,000), which an average over a bin does not have."""
    t = np.clip(2*np.arange(ell_max + 1)/ell_max - 1, 0, 1)
    return 1 - t**3*(10 - 15*t + 6*t**2)
