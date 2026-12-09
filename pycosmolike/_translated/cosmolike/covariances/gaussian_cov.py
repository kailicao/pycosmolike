"""The building blocks of the Gaussian covariance: the Wick covariance at each multipole, its projection into bins,
the pair area of a survey without edges, and the pure-noise covariance from pair counts.

Translates cosmolike/covariances/gaussian_cov.c and its header gaussian_cov.h (cocoa-cosmolike-core, 3ab49b0). The
SIMDe vectors of the projection (v2d, two doubles) go through `simde.py` by the C names; the OpenMP pragmas are
comments, and the loops run in order.
"""

import enum
import math

import numpy as np

from pycosmolike.support import accel
from pycosmolike._translated.lib import log
from pycosmolike.kernels.covariance import (_gaussian_project_cov_nb, _gaussian_wick_cov_nb)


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


def gaussian_wick_cov(ell_min: int, nell: int, fsky: float, cross_spectra: np.ndarray, cross_noise: np.ndarray,
                      include_noise_noise: int, gaussian: np.ndarray) -> None:
    """The Gaussian covariance of two angular power spectra at each integer multipole: the Wick pairings AC*BD +
    AD*BC of signal plus noise, divided by the (2 ell + 1) fsky mode count.

    Translates: cosmolike/covariances/gaussian_cov.c#gaussian_wick_cov (3ab49b0)

    Parameters:
        ell_min: the first integer multipole, >= 0.
        nell: the number of consecutive multipoles.
        fsky: survey area / (4 pi), in (0, 1].
        cross_spectra: [4][nell], the signal spectra AC, BD, AD, BC.
        cross_noise: [4], the white noise AC, BD, AD, BC.
        include_noise_noise: 0 omits the noise-noise term (real-space split), 1 includes it.
        gaussian: [nell], written: the covariance at each ell.
    Returns: nothing; the result is written into gaussian.
    """
    # Question (`cosmolike/covariances/gaussian_cov.c`, question 1): the C's comment cites "Eq. 28 in the arXiv v1 text"
    # of Krause & Eifler (2017); the covariance is Eq. A2.

    # Invalid arguments stop the program (C lines 109-119).
    if (ell_min < 0
            or nell < 1
            or not math.isfinite(fsky)
            or fsky <= 0.0
            or fsky > 1.0
            or (include_noise_noise != 0
                and include_noise_noise != 1)):
        log.log_fatal("gaussian_wick_cov needs ell_min >= 0, nell > 0, "
                      "finite 0 < fsky <= 1, and include_noise_noise = 0 or 1")
        raise SystemExit(1)

    # 1. The four spectra of the two Wick pairings, in the order AC, BD, AD, BC (C lines 121-128).
    cl_ac = cross_spectra[0]
    cl_bd = cross_spectra[1]
    cl_ad = cross_spectra[2]
    cl_bc = cross_spectra[3]

    # The white noise, independent of ell (C lines 130-134).
    noise_ac = cross_noise[0]
    noise_bd = cross_noise[1]
    noise_ad = cross_noise[2]
    noise_bc = cross_noise[3]

    # The noise-noise term, kept only for the harmonic covariance (C lines 136-141).
    pure_noise = 0.0
    if include_noise_noise:
        pure_noise = noise_ac*noise_bd + noise_ad*noise_bc

    # 2. Signal and noise combined at each multipole (C lines 143-167), by the Numba kernel of the C's loop.
    # OpenMP: parallel for over node, if(!omp_in_parallel()), schedule(static) (C line 154)
    _gaussian_wick_cov_nb(ell_min, nell, fsky, np.asarray(cl_ac), np.asarray(cl_bd), np.asarray(cl_ad),
                          np.asarray(cl_bc), noise_ac, noise_bd, noise_ad, noise_bc, pure_noise, gaussian)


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


def gaussian_noise_pair_cov(probe_left: int, probe_right: int, fields: np.ndarray, noise_ab: np.ndarray,
                            pair_area_sr2: float) -> float:
    """The pure shot- and shape-noise covariance of two estimators in the same angular bin, from the catalog
    pairings and the ordered-pair area.

    Translates: cosmolike/covariances/gaussian_cov.c#gaussian_noise_pair_cov (3ab49b0)

    Parameters:
        probe_left, probe_right: the estimators (probe_cov) of the left and right blocks.
        fields: int [4], the catalog IDs of A, B, C, D (nonnegative).
        noise_ab: [2], N_A and N_B (finite, nonnegative).
        pair_area_sr2: the ordered-pair area in sr^2 (positive).
    Returns: the dimensionless covariance for the same angular bin.
    """
    # Invalid arguments stop the program (C lines 572-589).
    if (probe_left < XI_PLUS_COV
            or probe_left > W_THETA_COV
            or probe_right < XI_PLUS_COV
            or probe_right > W_THETA_COV
            or not math.isfinite(pair_area_sr2)
            or pair_area_sr2 <= 0.0
            or not math.isfinite(noise_ab[0])
            or not math.isfinite(noise_ab[1])
            or noise_ab[0] < 0.0
            or noise_ab[1] < 0.0
            or fields[0] < 0
            or fields[1] < 0
            or fields[2] < 0
            or fields[3] < 0):
        log.log_fatal("gaussian_noise_pair_cov needs supported probes, nonnegative "
                      "field IDs, finite nonnegative noise and positive pair area")
        raise SystemExit(1)

    # Different estimators share no pure noise (C lines 591-595).
    if probe_left != probe_right:
        return 0.0

    # The direct (A=C, B=D) and exchanged (A=D, B=C) pairings, as C's int (C lines 597-603).
    direct = int(fields[0] == fields[2]
                 and fields[1] == fields[3])
    exchanged = int(fields[0] == fields[3]
                    and fields[1] == fields[2])

    # The variance of one pair term over the expected number of ordered pairs (C lines 605-608).
    pair_variance = noise_ab[0]*noise_ab[1]/pair_area_sr2

    # gamma_t: the direct pairing only (C lines 610-613).
    if probe_left == GAMMA_T_COV:
        return direct*pair_variance

    # w: both pairings (C lines 615-618).
    if probe_left == W_THETA_COV:
        return (direct + exchanged)*pair_variance

    # xi_+ or xi_-: both pairings, times the two shear components (C lines 620-621).
    return 2.0*(direct + exchanged)*pair_variance


# The estimators as plain ints, for the kernels.
_XI_MINUS = int(XI_MINUS_COV)
_GAMMA_T = int(GAMMA_T_COV)
_W_THETA = int(W_THETA_COV)

_PROJECT_CHUNK = 256  # multipoles per chunk of _gaussian_project_cov_nb's transposed copies (kept in cache)


