"""The two building blocks of the super-sample covariance: the strength sigma_b^2(chi) of the survey-averaged
long-wavelength density at each radial node, from the mask's raw angular power spectrum, and the shell response
Phi_AB(ell, chi) of each measured angular spectrum to that background.

Translates cosmolike/covariances/ssc_cov.c and its header ssc_cov.h (cocoa-cosmolike-core, 3ab49b0). The header
declares only the two functions (with C linkage); their contracts (header lines 8-30, 32-55) are in the docstrings.
The SIMDe vectors (v2d, two doubles) go through `simde.py` by the C names; the OpenMP pragmas are comments, and the
loops run in order. C's pointer tables `const double* const*` are 2D arrays or lists of rows; `distance+node` is the
view `distance[node:]`; a `restrict` pointer is a plain row reference. C's scalar `fma` is `math.fma` (one rounding,
Python 3.13).
"""

import math

import numpy as np

from pycosmolike.support import accel
from pycosmolike._translated.lib import log
from pycosmolike.kernels.covariance import (_ssc_mask_variance_cov_nb)


# SIMD (single instruction, multiple data) applies one arithmetic
# instruction to several numbers at once; each number occupies a position
# called a lane. v2d stores two doubles, lane 0 and lane 1. SIMDe is a
# header-only portability library: each simde_mm_* call compiles to the
# matching native instruction (SSE2/FMA on x86, NEON on ARM processors
# such as Apple Silicon), or to plain C where no such instruction exists.
# In both functions below the two lanes hold two independent radial
# samples; no instruction combines numbers from different lanes.
#
# A fused multiply-add (FMA) evaluates a*b+c with one rounding when
# supported directly by the processor. This differs from rounding a*b
# first and then adding c; the calls below retain the chosen operations.
# The two fused calls used here, fmadd (a*b+c) and fnmadd (c-a*b), are
# single-rounding instructions on ARM64 NEON and on x86 with FMA enabled.
# Unaligned loads/stores accept addresses that are not multiples of 16
# bytes. They still require two valid adjacent doubles in the array.
# typedef simde__m128d v2d (C lines 9-25): an alias of a 2-element array, for hints.
v2d = np.ndarray


# ---------------------------------------------------------------------------
# Average the long-wavelength density field over the angular survey mask.
#
# A density perturbation larger than the footprint changes the clustering
# measured inside it. Its survey average at distance chi is
#
#   delta_b(chi) = integral dOmega W(n) delta(chi*n) / Omega_W,
#
# where W(n) is the mask (one inside the footprint and zero outside, or a
# weight) and Omega_W = integral dOmega W is its area in steradians.
#
# Write the mask in spherical harmonics, W(n) = sum_LM w_LM Y_LM(n). Its
# raw power spectrum is C_L^W = sum_M |w_LM|^2/(2L+1). The monopole is
# fixed by the area: Y_00 = 1/sqrt(4 pi), so w_00 = Omega_W/sqrt(4 pi)
# and C_0^W = Omega_W^2/(4 pi). Expanding delta on two shells the same way,
# the orthogonality of the Y_LM gives the background covariance
#
#   <delta_b(chi) delta_b(chi')> = sum_L (2L+1) C_L^W C_L(chi,chi')
#                                  / Omega_W^2,
#   C_L(chi,chi') = (2/pi) integral k^2 dk P_lin(k) j_L(k chi) j_L(k chi').
#
# The Limber approximation uses that the spherical Bessel functions j_L
# oscillate much faster in k than P_lin varies:
#
#   integral k^2 dk P(k) j_L(k chi) j_L(k chi')
#       ~ (pi/2) P((L+1/2)/chi) delta_D(chi-chi')/chi^2.
#
# Applied to the long modes, the radial covariance becomes local:
#
#   <delta_b(chi) delta_b(chi')> = delta_D(chi-chi') sigma_b^2(chi),
#   sigma_b^2(chi) = sum_L (2L+1) C_L^W P_lin((L+1/2)/f_K,a)
#                   / [Omega_W^2 f_K^2].
#
# The Dirac delta has units 1/length, so sigma_b^2 has units of length.
# It is not the dimensionless variance of a finite radial bin. The later
# SSC integral is sum_p dchi_p sigma_b^2(chi_p) Phi_i,p Phi_j,p.
# With Phi in 1/length this gives a dimensionless angular covariance.
#
# This is the spherical-mask version of Takada & Hu (2013), Appendix A,
# Eq. 54, arXiv:1302.6994v3. The mask harmonic normalization also follows
# Barreira, Krause & Schmidt (2018), Eqs. 60-62, arXiv:1711.07467.
# Applying Limber to the long modes is an approximation even at L=0.
# This routine is not their full curved-sky, non-Limber SSC prediction.
# Keep a general radial covariance kernel available in the survey driver.
#
# Map to the code: weight = (2L+1) mask_cl[L]/area_sr^2 is the same at
# every distance; power[p][L] is P_lin((L+1/2)/f_K, a) at distance p, with
# a the scale factor on the light cone there; the sum runs over the
# supplied band L = 0..nmask-1; the division by f_K^2 comes last.
#
# No allocation or cache. Row pointers allow padded, noncontiguous rows.
# Workers own pairs of radial nodes; each vector lane sums L in increasing
# order. No angular sum is shared between threads or reduced across vector
# lanes.
# (C lines 27-88)
# ---------------------------------------------------------------------------
def ssc_mask_variance_cov(nnode: int, nmask: int, area_sr: float, mask_cl: np.ndarray, distance: np.ndarray,
                          power: np.ndarray, sigma2: np.ndarray) -> None:
    """The background strength sigma_b^2(chi_p) = sum_L (2L+1) mask_cl[L] power[p][L] / (area_sr^2 distance[p]^2) at
    each radial node, in the long-mode Limber approximation, from a raw angular mask spectrum (C_0 = area_sr^2/(4 pi);
    any other normalization stops the run). It has units of length (it multiplies the radial Dirac delta); no dchi
    weight is included.

    Translates: cosmolike/covariances/ssc_cov.c#ssc_mask_variance_cov (3ab49b0)

    Parameters:
        nnode: radial samples (positive).
        nmask: mask multipoles L = 0, ..., nmask-1 (positive).
        area_sr: the integral of the mask W, in steradians (not square degrees).
        mask_cl: [nmask], the nonnegative raw C_L^W, not C_L/C_0 or a unit-variance mask.
        distance: [nnode], positive f_K at each radial sample, in one common unit.
        power: [nnode][nmask] (a 2D array or a list of rows), finite nonnegative linear P_lin((L+1/2)/f_K, a), in
            that same unit cubed.
        sigma2: [nnode], written: the background strength; caller-owned, disjoint from the inputs.
    Returns: nothing; the result is written into sigma2.
    """
    # Invalid sizes or area stop the program (C lines 99-105).
    if (nnode < 1
            or nmask < 1
            or not math.isfinite(area_sr)
            or area_sr <= 0.0):
        log.log_fatal("ssc_mask_variance_cov needs positive sizes and mask area")
        raise SystemExit(1)

    # The monopole checks the mask convention before any background sum.
    # A raw spectrum has C_0 = area^2/(4 pi). A file normalized to C_0 = 1,
    # or to a unit zero-lag correlation, would rescale sigma_b^2 without any
    # visible sign, so it stops here. The relative tolerance 1e-8 accepts
    # rounding in a stored spectrum, not a different normalization.
    # (C lines 106-117)
    monopole = area_sr*area_sr/(4.0*math.pi)
    if (not math.isfinite(mask_cl[0])
            or abs(mask_cl[0]/monopole-1.0) > 1.e-8):
        log.log_fatal("ssc_mask_variance_cov needs raw C_0 = area^2/(4 pi); "
                      "got %g, expected %g", mask_cl[0], monopole)
        raise SystemExit(1)

    # A mask power cannot be negative: each C_L^W is a sum of squared
    # magnitudes |w_LM|^2. Every radial distance must be positive because
    # the result is divided by f_K^2.
    # (C lines 118-128)
    for ell in range(nmask):
        if (not math.isfinite(mask_cl[ell])
                or mask_cl[ell] < 0.0):
            log.log_fatal("ssc_mask_variance_cov: invalid mask C_%d = %g",
                          ell, mask_cl[ell])
            raise SystemExit(1)

    # (C lines 130-137)
    for node in range(nnode):
        if (not math.isfinite(distance[node])
                or distance[node] <= 0.0):
            log.log_fatal("ssc_mask_variance_cov: need positive finite f_K[%d]",
                          node)
            raise SystemExit(1)

    # Area normalization is common to every radial sample. Distance is not:
    # each lane receives its own f_K^-2 only after the angular sum is done.
    # (C lines 139-141)
    inv_area2 = 1.0/(area_sr*area_sr)

    out = np.empty(nnode)
    _ssc_mask_variance_cov_nb(np.asarray(mask_cl[:nmask], dtype=np.float64),
                              np.asarray(distance[:nnode], dtype=np.float64), accel.rows_2d(power, nnode, nmask),
                              inv_area2, out)
    for node in range(nnode):
        sigma2[node] = out[node]
    return


