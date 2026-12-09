"""The two halo-model matter quantities of the non-Gaussian covariance: the halo power and its response to a
background density mode (for the super-sample covariance), and the five halo terms of the angle-averaged connected
trispectrum (for the connected non-Gaussian term). Both are pointwise algebra on supplied rows.

Translates cosmolike/covariances/non_gaussian_cov.c and its header non_gaussian_cov.h (cocoa-cosmolike-core,
3ab49b0). The header declares only the two functions (with C linkage); its contract (header lines 8-17, 27-33) is in
the docstrings. The SIMDe vectors (v2d, two doubles) go through `simde.py` by the C names; the OpenMP pragmas are
comments, and the loops run in order. C's pointer tables (`const double* const*`) are 2D arrays or lists of rows.

File comment (C lines 9-26):

  SIMD (single instruction, multiple data) applies one operation to
  several numbers at once. A v2d holds two doubles, in positions called
  lanes 0 and 1. Every operation below acts separately on two (k,a)
  points (the response) or two (K,Q,a) configurations (the trispectrum):
  lane 0 holds the whole calculation for one of them, lane 1 for the
  other, and the two lanes are never combined.

  SIMDe turns each simde_mm_* call into the vector instructions of the
  build machine (SSE2 or AVX on x86, NEON on arm64). set_pd(x1, x0) puts
  x0 in lane 0 and x1 in lane 1: the high lane is written first.
  set1_pd(x) copies one number into both lanes. A fused multiply-add
  (FMA) evaluates a*b+c with the product kept exact and a single rounding
  of the result. SIMDe emits one fused instruction on arm64 and on x86
  builds with FMA enabled (the optimized -march=native build on FMA
  hardware); its portable fallback for other x86 builds rounds a*b first
  and then adds c. The two can differ in the last bit.
  Unaligned stores (storeu) accept addresses that are not multiples of
  16 bytes. They still require two valid adjacent doubles in the array.
"""

import math

import numpy as np

from pycosmolike.support import accel
from pycosmolike._translated.lib import log
from pycosmolike.kernels.halo import (_halo_response_cov_nb, _halo_trispectrum_cov_nb)

# typedef simde__m128d v2d (C line 27): a 2-element array, for hints.
v2d = np.ndarray


# ---------------------------------------------------------------------------
# Assemble a dimensional halo-model response with explicit model choices.
#
# The two-halo power is P_2h = I11^2 P_lin; the one-halo power is I02.
# A background density mode delta_b, a fluctuation longer than the
# survey, changes their amplitudes. In the adopted halo approximation
# the one-halo derivative is I12, while the two-halo term contains growth
# and a dilation (rescaling of wavenumber):
#
#   P_halo = P_2h + I02,
#   D_halo = (growth_coefficient - dilation_coefficient * slope) P_2h
#            + I12.
#
# I02 and I12 are pair moments at K = Q = k. The supplied slope is
# dlnP_X/dlnk, without the k^3 factor. Published isotropic halo response:
# growth=47/21, dilation=1/3, P_X=P_2h. This is Takada & Hu (2013),
# arXiv:1302.6994v3, corrected Eq. 44 (in the note added after the
# acknowledgments), derived in Li, Hu & Takada (2014), arXiv:1401.0385,
# Section II C:
# 68/21 - (1/3) dln(k^3 P_2h)/dlnk = 47/21 - (1/3) dlnP_2h/dlnk.
#
# PHYSICAL DERIVATION & LOGIC FLOW (separate universe, linear regime)
#   1. Growth: structure grows faster inside the long mode; the local
#      linear power gains a factor 1 + (26/21) delta_b.
#   2. Reference density: contrasts are measured against the global
#      mean density, which multiplies the power by 1 + 2 delta_b.
#   3. Dilation: the region contracts by delta_b/3 in each dimension, so
#      a local wavenumber appears at a different global k. Relabelling k
#      leaves the dimensionless k^3 P unchanged; for the two-halo power
#      this adds -(1/3) dln(k^3 P_2h)/dlnk = -1 - (1/3) dlnP_2h/dlnk.
#   4. Sum: 26/21 + 2 - 1 = 47/21 multiplies P_2h, 1/3 multiplies its
#      slope. One halo: the number density of halos of mass M changes by
#      the fraction b(M) delta_b, so dI02/d(delta_b) = I12; the Eulerian
#      bias b already contains the dilation of the halo positions.
#
# A planar squeezed-tree construction instead uses growth=17/7,
# dilation=1/2 and P_X=P_lin. At tree level, the response of P_lin(k) to
# a long mode whose direction makes cosine mu with k is
# dP_lin/d(delta_b) = [R1 + RK (mu^2 - 1/3)] P_lin, with isotropic part
# R1 = 47/21 - n/3, tidal part RK = 8/7 - n and n = dlnP_lin/dlnk. A 3D
# average over directions, <mu^2> = 1/3, leaves R1. Under flat-sky Limber
# projection both modes lie in the plane of the sky, where
# <mu^2> = <cos^2 theta> = 1/2, giving R1 + RK/6 = 17/7 - n/2.
# In the linear limit (I11 -> 1, I12 -> 0) the planar halo response is
# this R1+RK/6 with tree-level responses, as in Barreira, Krause &
# Schmidt (2018), arXiv:1711.07467, Sections 2 and 4.1. This is not a
# calibrated nonlinear tidal response. These choices are deliberately
# explicit inputs; the code does not present the planar form as a paper
# erratum or silently replace the published two-halo slope.
#
# If fractional=1, preserve the halo model's fractional response but use
# a supplied target power (for example Halofit): D=(D_halo/P_halo) P_target.
# This replacement is a modeling choice, not an identity of perturbation
# theory. If fractional=0, return D_halo. Galaxy survey-mean subtraction
# belongs later in ssc_shell_response_cov, not in this matter response.
#
# Inputs are six rows: P_lin, P_target, I11, I02, I12, slope. All must
# refer to the same density field and (k,a). Power and D have length^3;
# I11, slope and the coefficients are dimensionless. P_halo must be
# positive. output contains P_halo and D; it must not overlap inputs.
# No table lookup, allocation, cache, noise or survey window is added.
# Workers own pairs of points; an odd final lane is read but not stored.
# (C lines 29-91)
# ---------------------------------------------------------------------------
def halo_response_cov(npoint: int, growth_coefficient: float, dilation_coefficient: float, fractional: int,
                      inputs: np.ndarray, output: np.ndarray) -> None:
    """The halo power P_halo = I11^2 P_lin + I02 and its response D_halo = (growth - dilation*slope) I11^2 P_lin +
    I12 to a background density mode, optionally moved to a target power as (D_halo/P_halo) P_target.

    Translates: cosmolike/covariances/non_gaussian_cov.c#halo_response_cov (3ab49b0)

    Header (lines 8-17): (47/21, 1/3) with the slope of I11^2 P_lin is the published isotropic halo response;
    (17/7, 1/2) with the slope of P_lin is the distinct planar (flat-sky projected) tree-level construction.

    Parameters:
        npoint: the number of independent (k,a) points.
        growth_coefficient: the constant part of the two-halo response.
        dilation_coefficient: the coefficient of the supplied log slope.
        fractional: 1 rescales D_halo/P_halo by P_target; 0 returns D_halo.
        inputs: [6][npoint], the rows P_lin, P_target, I11, I02(k,k), I12(k,k), and the slope dlnP_X/dlnk.
        output: [2][npoint], written: P_halo and D.
    Returns: nothing; the results are written into output.
    """
    # Invalid arguments stop the program (C lines 101-109).
    if (npoint < 1
            or not math.isfinite(growth_coefficient)
            or not math.isfinite(dilation_coefficient)
            or (fractional != 0
                and fractional != 1)):
        log.log_fatal("halo_response_cov needs points, finite coefficients, "
                      "and fractional = 0 or 1")
        raise SystemExit(1)
    # A non-positive halo power stops the program (C lines 110-119).
    for point in range(npoint):
        p2h = inputs[2][point]*inputs[2][point]*inputs[0][point]
        phalo = p2h+inputs[3][point]
        if (not math.isfinite(phalo)
                or phalo <= 0.0):
            log.log_fatal("halo_response_cov needs positive halo power at point %d",
                          point)
            raise SystemExit(1)

    # --- 1. COEFFICIENTS SHARED BY EVERY WAVENUMBER ---

    # The response prescription separates a change in clustering strength
    # from a shift in physical length scale. Its two coefficients apply to
    # every point; the power and its slope carry the dependence on k and a.
    # Giving both lanes the same coefficients lets the following loop apply
    # that prescription to two different points at once.

    out = np.empty((2, npoint))
    _halo_response_cov_nb(growth_coefficient, dilation_coefficient, fractional,
                          accel.rows_2d(inputs, 6, npoint), out)
    for role in range(2):
        for point in range(npoint):
            output[role][point] = out[role, point]
    return


# ---------------------------------------------------------------------------
# Assemble the five connected halo contributions at each (K,Q,a).
#
# Here K=|k| and Q=|q| are wavenumber magnitudes; a is the scale factor.
# A density "leg" means one of the four Fourier factors delta(k),
# delta(-k), delta(q), delta(-q) in the power-spectrum covariance.
# Four density legs can occupy one, two, three or four halos. Two halos
# have two different partitions: one leg plus three, or two plus two.
# For the covariance parallelogram (k,-k,q,-q), averaging over the angle
# between k and q in the plane of the sky (dtheta/pi, as flat-sky Limber
# projection requires) gives
#
#   T_1h  = I04(K,K,Q,Q),
#   T_13  = 2 [P_K I11(K) I13(K,Q,Q) + P_Q I11(Q) I13(K,K,Q)],
#   T_22  = 2 I12(K,Q)^2 AvgP,
#   T_3h  = 4 I12(K,Q) I11(K) I11(Q) AvgB,
#   T_4h  = [I11(K) I11(Q)]^2 AvgT.
#
# P_K and P_Q are linear powers at K and Q. AvgP, AvgB and AvgT are the
# angle averages of the linear power at |k+q|, the tree bispectrum and
# the tree trispectrum that correlate the positions of separate halos.
#
# In T_13 the isolated leg can be k, -k, q or -q: four choices. The
# first two have the same magnitudes, as do the last two. Thus each
# displayed term has coefficient two, not one. This follows directly
# from the four set partitions ("+3 perm.") of T^2h_13 in Takada & Hu
# (2013), Eqs. 28-29, arXiv:1302.6994. CosmoCov's tri_2h_13_cov keeps
# one copy of each product, half of this term.
# T_22: of the three ways to split the legs into two pairs, (k,-k)(q,-q)
# exchanges zero momentum, a super-sample (SSC) channel excluded here;
# (k,q)(-k,-q) and (k,-q)(-k,q) exchange |k+q| and |k-q|, whose angle
# averages are equal, hence the factor two. T_3h: of the six choices of
# the two legs that share a halo, (k,-k) and (q,-q) again exchange zero
# momentum and belong to SSC; the four others pair one K leg with one Q
# leg, hence the factor four. tree_averages_cov supplies the linear
# power, bispectrum and trispectrum averages with the exact
# zero-internal-momentum SSC channels already excluded.
#
# The moments follow halo_cov.h: rows I02, I12, I13(K,Q,Q), I13(K,K,Q),
# I04. I02 is not used here; keeping the same row layout avoids a second
# moment-table convention. pk and i11 have K and Q rows. tree has AvgP,
# AvgB, AvgT rows. All inputs are finite and use the same density field,
# redshift, wavenumbers and length unit. Every output has dimension L^9.
#
# terms stores these five contributions separately. The caller can sum
# them and apply the projection integral dchi W_A W_B W_C W_D T
# / (area*f_K^6). No field windows, spin factors, shot-noise trispectrum
# or survey geometry enter this routine. A tree/halo approximation need
# not be a positive-semidefinite covariance at every node; never clip its
# eigenvalues or replace a negative contribution with zero.
#
# All arrays are caller-owned. Output rows are disjoint from one another
# and all inputs. No cache, allocation or cross-thread sum is used.
# SIMD lanes 0 and 1 hold two different (K,Q,a) configurations, point and
# next; an odd final configuration is read twice and its copy discarded.
# (C lines 261-316)
# ---------------------------------------------------------------------------
def halo_trispectrum_cov(npoint: int, pk: np.ndarray, i11: np.ndarray, moments: np.ndarray, tree: np.ndarray,
                         terms: np.ndarray) -> None:
    """The five halo terms of the angle-averaged connected trispectrum at each (K,Q,a): 1h, 2h(1+3), 2h(2+2), 3h,
    and 4h, each in length^9, kept in separate rows.

    Translates: cosmolike/covariances/non_gaussian_cov.c#halo_trispectrum_cov (3ab49b0)

    Header (lines 27-33): all inputs refer to the same field, scale factor and (K,Q); no survey factors are added.
    terms = I04, 2[P_K I11(K) I13(K,Q,Q) + P_Q I11(Q) I13(K,K,Q)], 2 I12^2 AvgP, 4 I12 I11(K) I11(Q) AvgB and
    [I11(K) I11(Q)]^2 AvgT.

    Parameters:
        npoint: the number of independent (K,Q,a) combinations.
        pk: [2][npoint], P_lin(K), P_lin(Q).
        i11: [2][npoint], I11(K), I11(Q).
        moments: [5][npoint], the pair moments I02, I12, I13(K,Q,Q), I13(K,K,Q), I04 (halo_cov.h).
        tree: [3][npoint], the planar averages AvgP, AvgB, AvgT (perturbation_cov.h).
        terms: [5][npoint], written: the five halo contributions.
    Returns: nothing; the results are written into terms.
    """
    # Invalid sizes stop the program (C lines 326-329).
    if npoint < 1:
        log.log_fatal("halo_trispectrum_cov needs at least one point")
        raise SystemExit(1)

    out = np.empty((5, npoint))
    _halo_trispectrum_cov_nb(accel.rows_2d(pk, 2, npoint), accel.rows_2d(i11, 2, npoint),
                             accel.rows_2d(moments, 5, npoint), accel.rows_2d(tree, 3, npoint), out)
    for role in range(5):
        if isinstance(terms[role], np.ndarray):  # the same copy by NumPy
            terms[role][:npoint] = out[role]
            continue
        for point in range(npoint):
            terms[role][point] = out[role, point]
    return


