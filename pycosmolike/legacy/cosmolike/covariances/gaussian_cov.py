"""The building blocks of the Gaussian covariance: the Wick covariance at each multipole, its projection into bins,
the pair area of a survey without edges, and the pure-noise covariance from pair counts.

Translates cosmolike/covariances/gaussian_cov.c and its header gaussian_cov.h (cocoa-cosmolike-core, 3ab49b0). The
SIMDe vectors of the projection (v2d, two doubles) go through `simde.py` by the C names; the OpenMP pragmas are
comments, and the loops run in order.
"""

import enum
import math

import numpy as np

from pycosmolike.legacy import accel, log
from pycosmolike.legacy import simde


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

    if accel.USE_NUMBA:  # the Numba kernel of the loop below (accel.py)
        _gaussian_wick_cov_nb(ell_min, nell, fsky, np.asarray(cl_ac), np.asarray(cl_bd), np.asarray(cl_ad),
                              np.asarray(cl_bc), noise_ac, noise_bd, noise_ad, noise_bc, pure_noise, gaussian)
        return

    # 2. Signal and noise combined at each multipole (C lines 143-167).
    # OpenMP: parallel for over node, if(!omp_in_parallel()), schedule(static) (C line 154)
    for node in range(nell):
        signal = cl_ac[node]*cl_bd[node] + cl_ad[node]*cl_bc[node]
        mixed_ac_bd = cl_ac[node]*noise_bd + noise_ac*cl_bd[node]
        mixed_ad_bc = cl_ad[node]*noise_bc + noise_ad*cl_bc[node]

        mode_count = (2.0*(ell_min + float(node)) + 1.0)*fsky

        gaussian[node] = (signal + mixed_ac_bd + mixed_ad_bc + pure_noise)/mode_count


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

    if accel.USE_NUMBA:  # the Numba kernel of the two loops below (accel.py)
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

    # 1. Each left operator weighted once by G (C lines 253-268).
    # OpenMP: parallel for over left, if(!omp_in_parallel()), schedule(static) (C line 260)
    for left in range(nleft):
        kernel = kernel_left[left]
        weighted = weighted_left[left]

        for node in range(nell):
            weighted[node] = kernel[node]*gaussian[node]

    # 2. Groups of four left and four right bins (C lines 270-278).
    tile_rows = 4  # rows per group; columns are two pairs of lanes

    # OpenMP: parallel for collapse(2) over (left, right) tiles, if(!omp_in_parallel()), schedule(static)
    # (C line 289)
    for left in range(0, nleft, tile_rows):
        for right in range(0, nright, 4):
            # The four right kernels, the last valid one repeated in a partial group (C lines 294-303).
            right1 = right+1 if right+1 < nright else nright-1
            right2 = right+2 if right+2 < nright else nright-1
            right3 = right+3 if right+3 < nright else nright-1
            kernel0 = kernel_right[right]
            kernel1 = kernel_right[right1]
            kernel2 = kernel_right[right2]
            kernel3 = kernel_right[right3]

            # The weighted left rows of the group and the two accumulators of each row (C lines 305-309).
            weighted_rows = [None]*tile_rows  # weighted left rows of group
            vtotals_low = [None]*tile_rows    # per row: sums of columns 0 and 1
            vtotals_high = [None]*tile_rows   # per row: sums of columns 2 and 3

            # The rows of the group, the last valid one repeated, and the sums set to zero (C lines 311-342).
            for row in range(tile_rows):
                index = left+row if left+row < nleft else nleft-1
                weighted_rows[row] = weighted_left[index]

                vtotals_low[row] = simde.simde_mm_setzero_pd()

                vtotals_high[row] = simde.simde_mm_setzero_pd()

            # One pass over the multipoles: each lane accumulates weighted_left*kernel_right for its own column
            # (C lines 344-351).
            for node in range(nell):
                # The right kernels of columns 0 and 1, then 2 and 3; set_pd puts its last argument in lane 0
                # (C lines 352-367).
                vkernels_low = simde.simde_mm_set_pd(
                    kernel1[node], kernel0[node])

                vkernels_high = simde.simde_mm_set_pd(
                    kernel3[node], kernel2[node])

                # Each row's weight times the kernels, added to its sums (C lines 369-397).
                for row in range(tile_rows):
                    weighted = weighted_rows[row]

                    vweight = simde.simde_mm_set1_pd(weighted[node])

                    vtotals_low[row] = simde.simde_mm_fmadd_pd(
                        vweight, vkernels_low, vtotals_low[row])

                    vtotals_high[row] = simde.simde_mm_fmadd_pd(
                        vweight, vkernels_high, vtotals_high[row])

            # The sums copied into the valid rows and columns of the output (C lines 400-428).
            row = 0
            while (row < tile_rows
                   and left+row < nleft):
                results = np.empty(4)  # the four column totals of this left row

                simde.simde_mm_storeu_pd(results, vtotals_low[row])

                # results+2: the view from index 2 (C line 419).
                simde.simde_mm_storeu_pd(results[2:], vtotals_high[row])

                column = 0
                while (column < 4
                       and right+column < nright):
                    covariance[left+row][right+column] = results[column]
                    column += 1
                row += 1


def annulus_pair_area_cov(area_sr: float, theta_low_rad: float, theta_high_rad: float) -> float:
    """The ordered-pair area of a uniform survey without edges, in sr^2: area_sr * 2 pi (cos(theta_low) -
    cos(theta_high)), in the sine form (no caller).

    Translates: cosmolike/covariances/gaussian_cov.c#annulus_pair_area_cov (3ab49b0)

    Parameters:
        area_sr: the survey's solid angle in sr, in (0, 4 pi].
        theta_low_rad: the lower separation in radians, >= 0.
        theta_high_rad: the upper separation in radians, in (theta_low_rad, pi].
    Returns: the ordered-pair area in sr^2.
    """
    # Invalid arguments stop the program (C lines 477-488).
    if (not math.isfinite(area_sr)
            or area_sr <= 0.0
            or area_sr > 4.0*math.pi
            or not math.isfinite(theta_low_rad)
            or not math.isfinite(theta_high_rad)
            or theta_low_rad < 0.0
            or theta_high_rad > math.pi
            or theta_high_rad <= theta_low_rad):
        log.log_fatal("annulus_pair_area_cov needs finite 0 < area_sr <= 4 pi "
                      "and 0 <= theta_low_rad < theta_high_rad <= pi")
        raise SystemExit(1)

    # Delta_x = 2 sin(midpoint) sin(half_width); 4 pi is the ring's 2 pi times the 2 (C lines 490-494).
    midpoint = 0.5*(theta_high_rad + theta_low_rad)
    half_width = 0.5*(theta_high_rad - theta_low_rad)
    return area_sr*4.0*math.pi*math.sin(midpoint)*math.sin(half_width)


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


@accel.njit
def _gaussian_wick_cov_nb(ell_min, nell, fsky, cl_ac, cl_bd, cl_ad, cl_bc, noise_ac, noise_bd, noise_ad, noise_bc,
                          pure_noise, gaussian):
    """Numba kernel of gaussian_wick_cov's loop over multipoles, in its operations and order.

    Parameters: as gaussian_wick_cov, with the four spectra rows and noises unpacked and pure_noise precomputed;
        gaussian [nell], written.
    Returns: nothing.
    """
    for node in range(nell):
        signal = cl_ac[node]*cl_bd[node] + cl_ad[node]*cl_bc[node]
        mixed_ac_bd = cl_ac[node]*noise_bd + noise_ac*cl_bd[node]
        mixed_ad_bc = cl_ad[node]*noise_bc + noise_ad*cl_bc[node]
        mode_count = (2.0*(ell_min + float(node)) + 1.0)*fsky
        gaussian[node] = (signal + mixed_ac_bd + mixed_ad_bc + pure_noise)/mode_count


@accel.njit_inline
def _gaussian_project_cov_transposed_nb(left_t, right_t, gaussian, nell, total, out):
    """The sums of _gaussian_project_cov_work_nb from operators already transposed ([nell][nright4], the columns
    padded with zeros to a multiple of 4), for a caller that projects many blocks from the same operators: every
    (i, j) sum is its own chain, in increasing ell, of fma(K_left[i][ell]*G[ell], K_right[j][ell], total), the
    weight rounded first, as in the plain loop; the chains advance together, one multipole at a time, and the
    innermost loop, over the right columns, is one fused multiply-add per column.

    Parameters: left_t, right_t [>=nell][nright4]: the operators, transposed; gaussian [nell]; nell; total
        [>=nleft][>=nright4]: work; out [nleft][nright], written (its shape gives nleft and nright).
    Returns: nothing.
    """
    nleft = out.shape[0]
    nright = out.shape[1]
    nright4 = right_t.shape[1]
    for left in range(nleft):
        for right in range(nright4):
            total[left, right] = 0.0
    for node in range(nell):
        g = gaussian[node]
        for left in range(nleft):
            w = left_t[node, left]*g
            for right in range(nright4):
                total[left, right] = accel.fma(w, right_t[node, right], total[left, right])
    for left in range(nleft):
        for right in range(nright):
            out[left, right] = total[left, right]


# The estimators as plain ints, for the kernels.
_XI_MINUS = int(XI_MINUS_COV)
_GAMMA_T = int(GAMMA_T_COV)
_W_THETA = int(W_THETA_COV)

_PROJECT_CHUNK = 256  # multipoles per chunk of _gaussian_project_cov_nb's transposed copies (kept in cache)


@accel.njit
def _gaussian_project_cov_nb(kernel_left, kernel_right, gaussian, nell, out):
    """Numba kernel of gaussian_project_cov: out[i][j] = the sum over nodes, in increasing ell, of
    fma(kernel_left[i][node]*gaussian[node], kernel_right[j][node], total), the arithmetic of one SIMD lane of
    the C's tiled loop (the left row weighted once by G, then one fused multiply-add per node for each column).
    The work arrays are allocated here; the loops are _gaussian_project_cov_work_nb's.

    Parameters: kernel_left [nleft][nell]; kernel_right [nright][nell]; gaussian [nell]; nell; out [nleft][nright],
        written.
    Returns: nothing.
    """
    nleft = kernel_left.shape[0]
    nright4 = (kernel_right.shape[0] + 3)//4*4
    _gaussian_project_cov_work_nb(kernel_left, kernel_right, gaussian, nell, np.empty((_PROJECT_CHUNK, nleft)),
                                  np.empty((_PROJECT_CHUNK, nright4)), np.empty((nleft, nright4)), out)


@accel.njit_inline
def _gaussian_project_cov_work_nb(kernel_left, kernel_right, gaussian, nell, weighted, right_t, total, out):
    """The loops of _gaussian_project_cov_nb, on work arrays passed in (for a caller that runs it many times).

    Every (i, j) sum is its own chain, in increasing ell, as in the plain loop; the loops are ordered so that the
    nleft*nright chains advance together, one multipole at a time, over copies of the operators transposed in
    chunks of _PROJECT_CHUNK multipoles: each operator row is read from memory once, not once per row of the other
    side, and the innermost loop, over the right columns, is one fused multiply-add per column, which LLVM packs
    into 4-lane vector instructions (vfmadd...pd on ymm registers), each lane still its own column's chain. The
    columns are padded with zeros to a multiple of 4, so that no column falls to a scalar remainder; the padding
    columns' sums are discarded.

    Parameters: kernel_left, kernel_right, gaussian, nell, out: as _gaussian_project_cov_nb's; weighted
        [_PROJECT_CHUNK][>=nleft], right_t [_PROJECT_CHUNK][>=nright4], total [>=nleft][>=nright4]: work, with
        nright4 = nright rounded up to a multiple of 4.
    Returns: nothing.
    """
    nleft = kernel_left.shape[0]
    nright = kernel_right.shape[0]
    nright4 = (nright + 3)//4*4
    for left in range(nleft):
        for right in range(nright4):
            total[left, right] = 0.0
    for node in range(_PROJECT_CHUNK):
        for right in range(nright, nright4):
            right_t[node, right] = 0.0
    for start in range(0, nell, _PROJECT_CHUNK):
        stop = min(start + _PROJECT_CHUNK, nell)
        for left in range(nleft):
            for node in range(start, stop):
                weighted[node-start, left] = kernel_left[left, node]*gaussian[node]
        for right in range(nright):
            for node in range(start, stop):
                right_t[node-start, right] = kernel_right[right, node]
        for node in range(stop-start):
            for left in range(nleft):
                w = weighted[node, left]
                for right in range(nright4):
                    total[left, right] = accel.fma(w, right_t[node, right], total[left, right])
    for left in range(nleft):
        for right in range(nright):
            out[left, right] = total[left, right]


@accel.njit_inline
def _gaussian_noise_pair_cov_nb(probe_left, probe_right, a, b, c, d, noise_a, noise_b, pair_area_sr2):
    """Twin of gaussian_noise_pair_cov after its checks (the caller makes them), in its operations.

    Parameters: probe_left, probe_right; a, b, c, d, the catalog IDs (fields); noise_a, noise_b (noise_ab);
        pair_area_sr2. Returns: the covariance for the same angular bin.
    """
    if probe_left != probe_right:
        return 0.0
    direct = int(a == c
                 and b == d)
    exchanged = int(a == d
                    and b == c)
    pair_variance = noise_a*noise_b/pair_area_sr2
    if probe_left == _GAMMA_T:
        return direct*pair_variance
    if probe_left == _W_THETA:
        return (direct + exchanged)*pair_variance
    return 2.0*(direct + exchanged)*pair_variance
