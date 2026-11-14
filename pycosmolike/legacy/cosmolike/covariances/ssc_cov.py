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

from pycosmolike.legacy import accel, log, simde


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

    if accel.USE_NUMBA:  # the Numba kernel of the loop below (accel.py)
        out = np.empty(nnode)
        _ssc_mask_variance_cov_nb(np.asarray(mask_cl[:nmask], dtype=np.float64),
                                  np.asarray(distance[:nnode], dtype=np.float64), accel.rows_2d(power, nnode, nmask),
                                  inv_area2, out)
        for node in range(nnode):
            sigma2[node] = out[node]
        return

    # Averaging a long-wavelength fluctuation over the footprint weights
    # its angular modes by the mask power. At each distance, the Limber
    # approximation converts mode L into k=(L+1/2)/f_K, so its contribution
    # uses that distance's linear P(k,a) and the geometric factor 1/f_K^2.
    # Sum those contributions to obtain sigma_b^2 at each distance. A worker
    # owns two distances; SIMD shares their mask weights but keeps one
    # complete angular sum per lane. A later stage integrates over distance.
    # One iteration of this loop handles nodes node and node+1; the static
    # schedule gives each thread a contiguous block of such pairs, and no
    # thread writes another thread's outputs.
    # (C lines 143-152)
    # OpenMP: parallel for over node pairs, schedule(static) (C line 153)
    for node in range(0, nnode, 2):
        # Each lane owns a complete sum over mask multipoles at one distance.
        # For an odd node count, repeat the last valid input in lane 1.
        # (C lines 155-157)
        next = node+1 if node+1 < nnode else node

        # P_lin rows of the two distances, indexed by mask multipole L.
        # restrict promises the compiler that no other pointer modifies these
        # rows while they are read. Both may point to the same row at an odd
        # endpoint; that is allowed because neither pointer writes.
        # (C lines 159-164)
        power0 = power[node]
        power1 = power[next]

        # scalar: for each distance j = node (lane 0) and j = next (lane 1),
        #   sum = 0;
        #   for (int ell=0; ell<nmask; ell++) {
        #     weight = (2*ell+1)*mask_cl[ell]*inv_area2;
        #     sum = fma(power[j][ell], weight, sum);
        #   }
        #   sigma2[j] = sum/(distance[j]*distance[j]);
        # Each mask mode contributes background power at that distance.
        # SIMD carries two independent sums; it does not add their distances.

        # vsum = [0, 0]: both distance-specific sums start at zero (setzero
        # sets every lane to 0.0).
        # (C lines 166-178)
        vsum = simde.simde_mm_setzero_pd()

        # Add one mask multipole per iteration to both radial sums, in
        # increasing L. The angular weight (2L+1) C_L^W/Omega_W^2 is common to
        # both distances; only the power differs, because the same L probes
        # the wavenumber k = (L+1/2)/f_K, which is different at each distance.
        # (C lines 180-184)
        for ell in range(nmask):
            # vpower = [power0[ell], power1[ell]] = [P at node, P at next], both
            # at this mask multipole. set_pd takes lane 1 first, lane 0 last.
            # (C lines 185-187)
            vpower = simde.simde_mm_set_pd(power1[ell], power0[ell])

            # weight = (2L+1) C_L^W/Omega_W^2, the mask/mode-count weight
            # shared by the two distances, computed once as an ordinary double.
            # (C lines 189-191)
            weight = (2.0*ell+1.0)*mask_cl[ell]*inv_area2

            # vweight = [weight, weight]: set1 copies the common weight into
            # both lanes.
            # (C lines 193-195)
            vweight = simde.simde_mm_set1_pd(weight)

            # scalar: sum = fma(power[j][ell], weight, sum) in each lane.
            # fmadd computes vpower*vweight + vsum with one rounding per lane on
            # native FMA hardware (NEON fmla on ARM64); lanes stay separate.
            # (C lines 197-200)
            vsum = simde.simde_mm_fmadd_pd(vpower, vweight, vsum)

        # (C line 203)
        result = np.zeros(2)

        # result[0..1] = [sum at node, sum at next]: storeu writes lane 0 to
        # result[0] and lane 1 to result[1]. This ordinary two-double array
        # needs no special vector alignment.
        # (C lines 205-208)
        simde.simde_mm_storeu_pd(result, vsum)

        # Complete each sum with its own f_K^-2, sigma2[j] = sum_j/f_K[j]^2, in
        # scalar code. Discard the duplicate second lane at an odd endpoint, so
        # each physical node is written once.
        # (C lines 210-216)
        sigma2[node] = result[0]/(distance[node]*distance[node])
        if node+1 < nnode:
            sigma2[next] = result[1]/(distance[next]*distance[next])


# ---------------------------------------------------------------------------
# Turn a three-dimensional power response into an angular shell response.
#
# Let D(k,chi) = dP(k,chi)/d(delta_b) at fixed global wavenumber. In the
# Limber spectrum C_AB(ell) = integral dchi W_A W_B P((ell+1/2)/f_K)/f_K^2,
# replacing P by P + D delta_b gives the first term below:
#
#   Phi_AB(ell,chi) = W_A W_B D((ell+1/2)/f_K,chi)/f_K^2
#                     - [U_A(chi)+U_B(chi)] C_AB(ell).
#
# Phi is the functional derivative dC_AB(ell)/d delta_b(chi): to first
# order a background fluctuation changes the measured spectrum by
# delta C_AB(ell) = integral dchi Phi_AB(ell,chi) delta_b(chi).
# Units: W_A W_B is 1/length^2, D is length^3 and f_K^2 is length^2; U is
# 1/length and C_AB is dimensionless. Both terms are 1/length.
#
# U_A describes how the survey mean used to normalize catalog A changes:
# mean_A = mean_A,0 [1 + integral dchi U_A(chi) delta_b(chi)]. Dividing
# the two observed fields by their perturbed means multiplies C_AB by
# 1 - integral dchi (U_A+U_B) delta_b. This derives the minus sign and
# explains why the complete C_AB appears, not just its local integrand.
# Set U=0 for a field whose estimator does not divide by a catalog mean,
# such as cosmic shear.
#
# Example: a narrow galaxy slice of width Delta chi, linear bias b and no
# magnification has U = W = b n_chi with n_chi = 1/Delta chi inside the
# slice, and C_AA = b^2 P/(f_K^2 Delta chi). The mean term 2 U C_AA then
# equals W_A W_A (2 b P)/f_K^2, so Phi = W_A W_A (D - 2 b P)/f_K^2: the
# familiar subtraction of one bias times P per galaxy leg.
#
# The local-mean correction is Takada & Hu (2013), Eq. 23: for a density
# measured against the survey mean, dP_W/d delta_b = dP/d delta_b - 2P.
# Its radial form here follows by differentiating the projected estimator;
# see the external study's derivation, report 10, Section 3.5. U for a
# general counts/RSD/magnification estimator must be supplied explicitly.
# It is not automatically the short-mode, ell-dependent window W_A.
#
# nrow counts independent pair/multipole combinations; nnode is common.
# No dchi weight, mask variance, noise or halo-model choice is inserted.
#
# All arrays are caller-owned and finite. Writable rows are disjoint
# from each other and from inputs. There is no allocation, global state
# or cache. Each worker owns one row. Two lanes process adjacent nodes;
# the scalar tail uses the same fused subtract for an odd node count.
# (C lines 221-275)
# ---------------------------------------------------------------------------
def ssc_shell_response_cov(nrow: int, nnode: int, distance: np.ndarray, signal: np.ndarray, pair_window: np.ndarray,
                           mean_window: np.ndarray, power_response: np.ndarray, response: np.ndarray) -> None:
    """The functional response Phi[row][j] = pair_window[row][j] power_response[row][j]/distance[j]^2 -
    mean_window[row][j] signal[row], the first-order change of one measured spectrum (one field pair at one
    multipole) per unit background density in shell j, in inverse length.

    Translates: cosmolike/covariances/ssc_cov.c#ssc_shell_response_cov (3ab49b0)

    Parameters:
        nrow: pair/multipole combinations (positive).
        nnode: common radial samples (positive).
        distance: [nnode], positive f_K.
        signal: [nrow], the full C_AB(ell) of the mean model whose survey-mean normalization the estimator adopts
            (the shared survey assembly deliberately supplies zero-IA Limber spectra here, even when its Gaussian
            signal adds non-Limber or IA terms; the covariance README states that approximation).
        pair_window: [nrow][nnode], the product W_A W_B including the chosen spin convention (length^-2).
        mean_window: [nrow][nnode], U_A+U_B in inverse length; zero for global-mean spectra.
        power_response: [nrow][nnode], the dimensional D = dP/d(delta_b) at k=(ell+1/2)/f_K, not D/P (length^3).
        response: [nrow][nnode], written: Phi, in inverse length; rows may have padded strides.
    Returns: nothing; the result is written into response.
    """
    # Question (see the page, question 2): "report 10" of the external study is cited in the comment above.

    # Invalid sizes stop the program (C lines 287-291).
    if (nrow < 1
            or nnode < 1):
        log.log_fatal("ssc_shell_response_cov needs positive row and node counts")
        raise SystemExit(1)

    # (C lines 292-299)
    for node in range(nnode):
        if (not math.isfinite(distance[node])
                or distance[node] <= 0.0):
            log.log_fatal("ssc_shell_response_cov: need positive finite f_K[%d]",
                          node)
            raise SystemExit(1)

    # A background fluctuation changes both the matter power in a shell and
    # the catalog means used to normalize the observed fields. The first
    # effect adds W_A*W_B*D/f_K^2. Dividing by the perturbed means reduces
    # the signal by (U_A+U_B)*C_AB to first order, explaining the subtraction.
    # Each worker obtains this net response for one spectrum at every shell.
    # SIMD evaluates two shells together, one per lane. Their responses stay
    # separate because the subsequent SSC integral supplies the radial weights.
    # One iteration of this loop is one row, a field pair at one multipole;
    # the static schedule gives each thread a block of whole rows.
    # (C lines 301-309)
    # OpenMP: parallel for over row, schedule(static) (C line 310)
    for row in range(nrow):
        # This spectrum's rows of W_A W_B, U_A+U_B and D, and its output row.
        # restrict promises the compiler that the output row does not overlap
        # the input rows (the ownership contract above), so values already
        # loaded need not be reloaded after each store to phi.
        # (C lines 312-319)
        pair = pair_window[row]
        mean = mean_window[row]
        dp = power_response[row]
        phi = response[row]

        # scalar: at each shell j of this spectrum,
        #   local = pair[j]*dp[j]/(distance[j]*distance[j]);
        #   phi[j] = fma(-mean[j], signal[row], local);
        # The first line projects the matter response. The second subtracts
        # the change caused by normalizing galaxy counts by their survey mean,
        # local - mean*signal with one rounding. Two SIMD lanes apply these
        # lines to adjacent shells j = node (lane 0) and node+1 (lane 1).

        # vsignal = [signal[row], signal[row]]: the same complete C_AB
        # multiplies both local mean responses. set1_pd copies that spectrum
        # into lanes 0 and 1.
        # (C lines 321-332)
        vsignal = simde.simde_mm_set1_pd(signal[row])

        # (C line 334)
        node = 0

        # Compute Phi = (W_A W_B)*D/f_K^2 - (U_A+U_B)*C_AB at two radial nodes
        # per iteration, then store both values. SIMD lanes own node/node+1;
        # both must exist for each two-value load/store, and are never summed.
        # The bound node+1 < nnode guarantees both; an odd count leaves one
        # final node for the scalar tail after the loop.
        # (C lines 336-341; the index carries on past the loop, so a while loop)
        while node+1 < nnode:
            # vf = distance[node..node+1], node in lane 0 and node+1 in lane 1.
            # loadu reads two consecutive doubles from ordinary array storage
            # without vector alignment.
            # (C lines 342-345)
            vf = simde.simde_mm_loadu_pd(distance[node:])

            # vpair = pair[node..node+1] = W_A W_B at the same nodes, in the
            # same lane order. loadu requires two valid doubles, but no
            # vector-aligned address.
            # (C lines 347-350)
            vpair = simde.simde_mm_loadu_pd(pair[node:])

            # vdp = dp[node..node+1] = D=dP/d(delta_b) at node and node+1. loadu
            # has no extra vector-alignment requirement for this response array.
            # (C lines 352-354)
            vdp = simde.simde_mm_loadu_pd(dp[node:])

            # vmean = mean[node..node+1] = U_A+U_B at both nodes. loadu accepts
            # the ordinary mean-window array address and keeps node in lane 0,
            # node+1 in lane 1.
            # (C lines 356-359)
            vmean = simde.simde_mm_loadu_pd(mean[node:])

            # scalar: local = pair[j]*dp[j]/(distance[j]*distance[j])

            # f_K^2 = distance*distance, each lane squaring its own distance.
            # (C lines 361-364)
            vdistance2 = simde.simde_mm_mul_pd(vf, vf)

            # W_A W_B * D: the two-field window times D at the matching node.
            # (C lines 366-367)
            vproduct = simde.simde_mm_mul_pd(vpair, vdp)

            # local = W_A W_B D/f_K^2, each product divided by its own distance
            # squared: the local projected power response before correcting the
            # catalog means.
            # (C lines 369-372)
            vlocal = simde.simde_mm_div_pd(vproduct, vdistance2)

            # scalar: phi[j] = fma(-mean[j], signal[row], local)
            # fnmadd computes -(vmean*vsignal)+vlocal = local - (U_A+U_B) C_AB in
            # each lane. The subtraction is fused with the product into one
            # native-FMA rounding (NEON fmls on ARM64, one FMA instruction on
            # x86 with FMA).
            # (C lines 374-379)
            vphi = simde.simde_mm_fnmadd_pd(vmean, vsignal, vlocal)

            # phi[node..node+1] = vphi: storeu writes lane 0 to phi[node] and
            # lane 1 to phi[node+1], both valid nodes of this row, without
            # requiring vector alignment.
            # (C lines 381-384)
            simde.simde_mm_storeu_pd(phi[node:], vphi)
            node += 2

        # If one node remains, use the same scalar formula. C's fma() rounds
        # once, like the fused vector lanes on FMA hardware, and no
        # nonexistent second node is read or written.
        # (C lines 387-394)
        if node < nnode:
            local = (pair[node]*dp[node]
                     / (distance[node]*distance[node]))
            phi[node] = math.fma(-mean[node], signal[row], local)


@accel.njit
def _ssc_mask_variance_cov_nb(mask_cl, distance, power, inv_area2, sigma2):
    """Numba kernel of ssc_mask_variance_cov's loop: one SIMD lane of the plain loop per radial node (the weight
    (2L+1) C_L/area^2, one fused multiply-add per multipole in increasing L, then the division by f_K^2).

    Parameters: mask_cl [nmask]; distance [nnode]; power [nnode][nmask]; inv_area2; sigma2 [nnode], written.
    Returns: nothing.
    """
    nnode = power.shape[0]
    nmask = power.shape[1]
    for node in range(nnode):
        total = 0.0
        for ell in range(nmask):
            weight = (2.0*ell+1.0)*mask_cl[ell]*inv_area2
            total = accel.fma(power[node, ell], weight, total)
        sigma2[node] = total/(distance[node]*distance[node])
