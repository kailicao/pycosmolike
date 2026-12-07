"""The building blocks of the Gaussian covariance: the Wick covariance at each multipole, its projection into bins,
the pair area of a survey without edges, and the pure-noise covariance from pair counts.

Translates cosmolike/covariances/gaussian_cov.c and its header gaussian_cov.h (cocoa-cosmolike-core, 3ab49b0). The
SIMDe vectors of the projection (v2d, two doubles) go through `simde.py` by the C names; the OpenMP pragmas are
comments, and the loops run in order.
"""

import enum

import numpy as np

from pycosmolike.numerics import accel, log
from pycosmolike.kernels.covariance import (_gaussian_project_cov_nb)


class probe_cov(enum.IntEnum):
    """The real-space estimators (header lines 8-16); the values also select the operator row block probe*nbin+bin."""
    XI_PLUS_COV = 0   # <gamma_t gamma_t + gamma_x gamma_x>
    XI_MINUS_COV = 1  # <gamma_t gamma_t - gamma_x gamma_x>
    GAMMA_T_COV = 2   # <delta_g gamma_t>, lens field first
    W_THETA_COV = 3   # <delta_g delta_g>


# C's enumerators are names of the file's scope too.
XI_PLUS_COV = probe_cov.XI_PLUS_COV
XI_MINUS_COV = probe_cov.XI_MINUS_COV
GAMMA_T_COV = probe_cov.GAMMA_T_COV
W_THETA_COV = probe_cov.W_THETA_COV


def gaussian_wick_cov(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("gaussian_wick_cov: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/gaussian_cov.py, gaussian_wick_cov)")


def gaussian_project_cov(nleft: int, nright: int, nell: int, kernel_left: np.ndarray, kernel_right: np.ndarray,
                         gaussian: np.ndarray, weighted_left: np.ndarray, covariance: np.ndarray) -> None:
    """Apply a left and a right binning operator to the diagonal G(ell): covariance[i][j] =
    sum_ell kernel_left[i][ell] gaussian[ell] kernel_right[j][ell], each sum in increasing ell.

    Translates: cosmolike/covariances/gaussian_cov.c#gaussian_project_cov (3ab49b0)

    Parameters:
        nleft, nright, nell: the numbers of left rows, right rows, and multipoles (all > 0).
        kernel_left: [nleft][nell], the left operator, its normalization included.
        kernel_right: [nright][nell], the right operator.
        gaussian: [nell], the harmonic covariance.
        weighted_left: [nleft][nell], scratch owned by the caller, written.
        covariance: [nleft][nright], written.
    Returns: nothing; the result is written into covariance.
    """
    # Invalid sizes stop the program (C lines 246-251).
    if (nleft < 1
            or nright < 1
            or nell < 1):
        log.log_fatal("gaussian_project_cov needs positive nleft, nright and nell")
        raise SystemExit(1)

    out = np.empty((nleft, nright))
    _gaussian_project_cov_nb(accel.rows_2d(kernel_left, nleft, nell), accel.rows_2d(kernel_right, nright, nell),
                             np.asarray(gaussian[:nell]), nell, out)
    for row in range(nleft):
        if isinstance(covariance[row], np.ndarray):  # the same copy by NumPy
            covariance[row][:nright] = out[row]
            continue
        for column in range(nright):
            covariance[row][column] = out[row, column]
    return


def gaussian_noise_pair_cov(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("gaussian_noise_pair_cov: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/gaussian_cov.py, gaussian_noise_pair_cov)")


# The estimators as plain ints, for the kernels.
_XI_MINUS = int(XI_MINUS_COV)
_GAMMA_T = int(GAMMA_T_COV)
_W_THETA = int(W_THETA_COV)

_PROJECT_CHUNK = 256  # multipoles per chunk of _gaussian_project_cov_nb's transposed copies (kept in cache)


