"""The non-Limber correction of the Gaussian covariance's angular spectra: for every pair of observed fields, the
exact projection of a separable linear field (spherical-Bessel transfers through FFTLog) and its matched Limber
projection, whose difference turns the nonlinear Limber spectra into the hybrid spectra of Fang et al. (2020a).

Translates cosmolike/covariances/nonlimber_cov.c and its header nonlimber_cov.h (cocoa-cosmolike-core, 3ab49b0). The
header declares only the three functions (with C linkage) and includes spectra_cov.h for the snapshot `radial_cov`
(spectra_cov.radial_cov); its contract (header lines 10-21, 34-43, 56-62) is in the docstrings. The SIMDe vectors
(v2d, two doubles) go through `simde.py` by the C names; the OpenMP pragmas are comments, and the loops run in order.
C's pointer tables (`double* const*`) are 2D arrays or lists of rows; `NULL` is None.

File comment (C lines 13-16):

  SIMD applies one operation to several numbers at once; each number sits
  in a vector position called a lane. A v2d holds two doubles, lanes 0
  and 1 (one SSE2 register on x86-64, one NEON register on arm64). SIMDe
  translates the x86-named simde_mm_* calls to either instruction set.
"""

import math

import numpy as np

from pycosmolike.legacy import accel, log, simde
from pycosmolike.legacy.cosmolike import basics, cosmo3D, structs
from pycosmolike.legacy.cosmolike.covariances import fftlog_cov, spectra_cov

# typedef simde__m128d v2d (C line 17): a 2-element array, for hints.
v2d = np.ndarray


# -----------------------------------------------------------------------
# Project one common separable linear field without the Limber shortcut.
#
# Write delta(k,a)=D(a)*delta(k,1), with D(1)=1 (growfac). Every catalog
# then has a transfer F, and its cross spectrum is
#   C_AB(l) = (2/pi) integral dlnk k^3 P(k,1) F_A(l,k) F_B(l,k).
# A density transfer integrates chi*W_density*D against j_l(k*chi) in
# dlnchi, i.e. integral dchi W_density D j_l(k*chi).
# A lensing/IA transfer integrates chi*(W_lensing+W_IA)*D against
# j_l(k*chi)/(k*chi)^2 and receives an angular derivative factor.
# For galaxy magnification this factor is l(l+1); for shear it is
# sqrt((l-1)l(l+1)(l+2)). Windows include all bias and IA amplitudes.
#
# The caller forms the hybrid of Fang et al. (arXiv:1911.11947, Sec. 2.2):
#   nonlinear Limber + exact separable linear - matched linear Limber.
# Both linear terms must use P(k,1) and the same D(a). Using the supplied
# p_lin(k,a) only in the subtraction would spoil cancellation whenever
# those tables have scale-dependent growth. This prescription does not
# implement general unequal-time massive-neutrino evolution.
#
# PHYSICAL DERIVATION & LOGIC FLOW
# 1. A projected field is A(n) = integral dchi W_A(chi) delta(chi n, a).
#    The plane-wave expansion
#      exp(i k.x) = 4 pi sum_lm i^l j_l(k chi) Y*_lm(k/|k|) Y_lm(n)
#    gives its multipoles
#      a_lm = 4 pi i^l integral d^3k/(2 pi)^3 delta(k,1) Y*_lm(k/|k|)
#             F_A(l,k),    F_A(l,k) = integral dchi W_A D j_l(k chi).
# 2. Statistical isotropy, <delta(k,1) delta*(k',1)> = (2 pi)^3
#    delta_D(k-k') P(k,1), and the orthonormal Y_lm leave the factor
#    (4 pi)^2/(2 pi)^3 = 2/pi of C_AB above.
# 3. Magnification, shear and the NLA tidal field are angular second
#    derivatives of the potential. Poisson's 1/k^2, paired with the chi^2
#    of the projection geometry, gives the kernel j_l(k chi)/(k chi)^2;
#    the derivatives on the sphere give l(l+1) (magnification) or
#    sqrt((l+2)!/(l-2)!) (spin-2 E mode), applied after the transform.
# 4. Limber limit: j_l(x) ~ sqrt(pi/(2l+1)) delta_D(l+1/2-x) reduces C_AB
#    to integral dchi W_A W_B D^2 P((l+1/2)/chi,1)/chi^2, each lensing
#    leg keeping its angular factor of item 3 times 1/(l+1/2)^2.
#    limber_spectra_cov(linear=2) is that matched term, so exact-matched
#    tends to zero at high l and keeps the low-l correction to Limber of
#    the linear field.
# Code map (stages 1-3 in nonlimber_pairs_cov):
#    stage 1  matched = limber_spectra_cov(..., 2, 0, ...); radial inputs
#             chi*W*D on the ln(chi) grid; forward FFTs saved once
#    stage 2  per block of 16 multipoles: component transfers
#             (fftlog_execute_cov), the k weights (2/pi) dlnk k^3 P(k,1)
#             and the observed-field transfers with their angular factors
#    stage 3  exact[p][l-2] = sum_k weight F_A F_B for every pair p
#    caller   spectra += exact - matched (apply_nonlimber_cov)
#
# One common k measure keeps every exact linear pair part of a Gram
# matrix. It includes crossed bins absent from the measured data vector.
# Positivity of this linear matrix does not prove positivity of a hybrid
# matrix; the latter must be checked after its Limber residual is added.
#
# The routine supports flat geometry, zero massive neutrinos, density,
# magnification and linear/NLA alignment, but no RSD transfer (the
# cluster forecast adds one through nonlimber_pairs_cov below). It returns
# ss as a diagnostic too; callers choosing gg/gs corrections may leave
# their shear-shear model Limber. SSC and cNG never call this routine.
#
# Every temporary (ln(chi) snapshot, FFTLog workspace, transfers and k
# rows) is created and released here. Call outside OpenMP regions: the
# loops start their own teams. Each output is summed by one worker in a
# fixed order, so the result does not depend on the thread count.
# (C lines 19-98; the Parameters, lines 80-93, are in the docstring)
# -----------------------------------------------------------------------
def nonlimber_spectra_cov(radial: "spectra_cov.radial_cov", amin: float, nwindow: int, include_ia: int, lmax: int,
                          nchi: int, chi_min: float, exact: np.ndarray, matched: np.ndarray) -> None:
    """The exact separable-linear spectra and their matched linear Limber approximation, for every field pair
    (crosses included) at l = 2..lmax, after checking that the model is the supported one.

    Translates: cosmolike/covariances/nonlimber_cov.c#nonlimber_spectra_cov (3ab49b0)

    Header (lines 10-21): exact[p][l-2] = (2/pi) integral dlnk k^3 P_lin(k,1) F_A F_B; matched[p][l-2] = the Limber
    projection of D(a)^2 P_lin(k,1). Field order and units match spectra_cov.h; no shot or shape noise is added.
    Requires flat geometry and massless neutrinos; call outside OpenMP regions.

    Parameters:
        radial: the quadrature snapshot from radial_inputs_cov; supplies the matched Limber term and the lens and
            source counts.
        amin: the far boundary of the ln(chi) grid: the far edge a_edges[0] used to build radial, enclosing both
            catalogs.
        nwindow: the uniform-a efficiency samples, as used for radial.
        include_ia: 1 adds the signed NLA window to the source fields, as used for radial.
        lmax: the last integer multipole; outputs cover l = 2..lmax.
        nchi: the ln(chi) samples including both ends, 2^n+1 >= 65.
        chi_min: the near boundary in c/H0; the exact term omits closer shells, so lower it to test that
            foreground.
        exact, matched: caller-owned rows [npair][lmax-1], overwritten, in the i-major triangular pair order of
            spectra_cov.h.
    Returns: nothing; the results are written into exact and matched.
    """
    # Supported model only; anything else stops instead of being
    # approximated. Flat geometry: f_K(chi) = chi, and j_l(k chi) are the
    # radial modes of flat space (curved space needs hyperspherical
    # Bessel functions). Massless neutrinos: massive ones make the linear
    # growth scale dependent, which D(a) delta(k,1) cannot represent.
    # intervals = nchi-1 a power of two, at least 64: doubling it keeps
    # the old nodes, the FFT length 4*intervals has only the factor 2, and
    # the reciprocal extension intervals/4 is a whole number of samples.
    # (C lines 111-130)
    intervals = nchi-1
    if (lmax < 2
            or intervals < 64
            or (intervals & (intervals-1)) != 0
            or not math.isfinite(chi_min)
            or chi_min <= 0.0
            or structs.cosmology.Omega_nu != 0.0
            or math.fabs(structs.cosmology.Omega_m+structs.cosmology.Omega_v-1.0) > 1.e-10):
        log.log_fatal("nonlimber_spectra_cov needs flat massless cosmology, "
                      "lmax >= 2, nchi=2^n+1 >= 65 and positive chi_min")
        raise SystemExit(1)

    # The same windows at chi_i = chi_min*exp(i*dlnchi), i = 0..nchi-1, up
    # to chi(amin), then the shared projection without RSD (C lines 132-138).
    logarithmic = spectra_cov.radial_logchi_cov(
        amin, chi_min, nchi, nwindow, include_ia)
    nonlimber_pairs_cov(radial, logarithmic, None, amin, lmax, nchi, chi_min,
                        exact, matched)
    spectra_cov.free_radial_cov(logarithmic)


# -----------------------------------------------------------------------
# The exact and matched spectra of nonlimber_spectra_cov for two snapshots
# the caller supplies, with an optional redshift-space term.
#
# radial is the Limber quadrature snapshot and logarithmic the same fields
# on the ln(chi) grid chi_min*exp(i*dlnchi), i = 0..nchi-1, up to
# chi(amin): radial_inputs_cov and radial_logchi_cov, or extensions of
# them with more lens-type fields (nonlimber_cluster_cov.c inserts the
# selected cluster catalogs). A lens-type field is any field with index
# below nlens: a density window[0] (bias included) and a magnification
# window[1], which may be zero.
#
# rsd = NULL leaves out redshift-space distortions (the galaxy forecasts).
# Otherwise rsd[f][i] is the unbiased density per unit distance of
# lens-type field f at logarithmic node i, and each lens-type transfer
# gains the Kaiser term of linear theory,
#   F_f += -integral dchi rsd_f f(a) D(a) j_l''(k chi),
# with f(a) = dln D/dln a (f_growth). The matched Limber term stays
# without RSD, so below lmax the hybrid spectrum contains the exact RSD
# contribution and above it none, as the likelihood's non-Limber
# clustering spectra (cosmo2D_cluster.c, section NON-LIMBER). Each field
# keeps one transfer in every pair, so the exact spectra remain a Gram
# matrix.
#
# The caller has validated the model (nonlimber_spectra_cov's checks).
# Call outside OpenMP regions; outputs as in nonlimber_spectra_cov.
# (C lines 142-168)
# -----------------------------------------------------------------------
def nonlimber_pairs_cov(radial: "spectra_cov.radial_cov", logarithmic: "spectra_cov.radial_cov",
                        rsd: np.ndarray | None, amin: float, lmax: int, nchi: int, chi_min: float,
                        exact: np.ndarray, matched: np.ndarray) -> None:
    """The exact and matched spectra of nonlimber_spectra_cov on two snapshots the caller builds, with an optional
    Kaiser term on the lens-type fields.

    Translates: cosmolike/covariances/nonlimber_cov.c#nonlimber_pairs_cov (3ab49b0)

    Header (lines 34-43): logarithmic may hold more lens-type fields than the core catalogs (nonlimber_cluster_cov.c
    inserts the clusters); matched stays without RSD. The caller validates the model as nonlimber_spectra_cov does
    and keeps ownership of both snapshots.

    Parameters:
        radial: the Limber quadrature snapshot.
        logarithmic: the same fields on the ln(chi) nodes chi_min*exp(i*dlnchi), i = 0..nchi-1.
        rsd: [nlens][nchi], the unbiased density per unit distance of each lens-type field, or None.
        amin: the far radial boundary in scale factor.
        lmax: the last integer multipole; outputs cover l = 2..lmax.
        nchi: the log-distance samples, 2^n+1 >= 65.
        chi_min: the positive near distance in c/H0.
        exact, matched: [npair][lmax-1], written: the exact-linear and matched-Limber triangular rows.
    Returns: nothing; the results are written into exact and matched.
    """
    # The two snapshots must hold the same fields (C lines 181-187).
    intervals = nchi-1
    if (logarithmic.nnode != nchi
            or logarithmic.nlens != radial.nlens
            or logarithmic.nsource != radial.nsource):
        log.log_fatal("nonlimber_pairs_cov: the two snapshots hold different fields")
        raise SystemExit(1)

    # --- 1. PREPARE THE MATCHING LINEAR FIELD ON TWO RADIAL GRIDS ---

    # The quadrature grid supplies the Limber subtraction. FFTLog samples
    # the same physical windows on log distance, independently of that
    # integration rule. Forward transforms are computed only once below.
    # nfield observed fields, lenses then sources; ncomponent radial
    # inputs, one density per lens plus one spin input per field, plus one
    # redshift-space input per lens with rsd; npair unordered field pairs,
    # crosses included (C lines 191-201).
    nfield = radial.nlens+radial.nsource
    nrsd = 0 if rsd is None else radial.nlens
    ncomponent = radial.nlens+nfield+nrsd
    npair = nfield*(nfield+1)//2

    # matched[p][l-2]: the Limber projection at l = 2..lmax of the same
    # separable field, power mode 2 = D(a)^2 p_lin(k,1), without RSD (0)
    # (C lines 203-210).
    multipoles = basics.malloc1d(lmax-1)
    for index in range(lmax-1):
        multipoles[index] = index+2.0
    spectra_cov.limber_spectra_cov(radial, lmax-1, multipoles, 2, 0, matched)
    # free(multipoles): nothing in Python
    multipoles = None

    # dlnchi is the step radial_logchi_cov used for the logarithmic nodes.
    # inputs[component][node] receives chi*W*D and powers[component] the
    # kernel, 0 (density), 2 (spin) or FFTLOG_RSD_COV (redshift space).
    # (C lines 212-217)
    dlnchi = math.log(cosmo3D.chi(amin)/chi_min)/intervals
    inputs = basics.malloc2d(ncomponent, nchi)
    powers = basics.malloc1d_int(ncomponent)

    # Touch the linear power reader serially, before workers read it in
    # the block loop below. The covariance code builds any table a shared
    # reader might create on first use outside OpenMP; the current p_lin
    # only reads the tables installed by the cosmology interface, so this
    # call is a safeguard rather than a required initialization.
    # (C lines 219-224; the (void) cast discards the value)
    cosmo3D.p_lin(1.0, 1.0)

    # Components are lens densities first, then one spin kernel per field,
    # then (with rsd) one redshift-space input per lens. A spin kernel means
    # magnification for a lens and lensing+IA for a source. Multiplying by
    # chi converts dchi to FFTLog's dlnchi measure. D(a) carries the time
    # dependence of the separable field, so the k integral later needs only
    # the a=1 power. Component c < nlens is the density of lens c;
    # component nlens+f is the spin input of field f; component
    # nlens+nfield+f is the redshift-space input of lens f, rsd_f f(a).
    # One iteration fills one component's radial input; components are
    # independent.
    # OpenMP: parallel for schedule(static) over component (C line 236)
    for component in range(ncomponent):
        # The component's kind, field and kernel power (C lines 238-245).
        density = int(component < radial.nlens)
        redshift_space = int(component >= radial.nlens+nfield)
        field = component if density else component-radial.nlens
        powers[component] = 0 if density else 2
        if redshift_space:
            field = component-radial.nlens-nfield
            powers[component] = fftlog_cov.FFTLOG_RSD_COV
        # chi*W*D at each logarithmic node (C lines 246-263).
        for node in range(nchi):
            a = logarithmic.geometry[0][node]
            distance = chi_min*math.exp(node*dlnchi)

            # window[0]: b1 times the lens distribution per unit distance.
            # window[1]+window[2]: the lensing window (times b_mag for a lens)
            # plus the signed NLA term, which is zero for lenses. rsd: the
            # unbiased distribution times the growth rate f(z).
            window = logarithmic.window[0][field][node]
            if redshift_space:
                window = rsd[field][node]*cosmo3D.f_growth(1.0/a-1.0)
            elif not density:
                window = (logarithmic.window[1][field][node]
                          + logarithmic.window[2][field][node])
            inputs[component][node] = distance*window*cosmo3D.growfac(a)

    # The zero guard below chi_min is as wide in ln(chi) as the physical
    # interval (padding = intervals samples). The FFT length 4*intervals
    # leaves 2*intervals-1 zero samples above chi_max, so each guard spans
    # at least that width. Reading extra = intervals/4 samples, a quarter
    # of the physical log width, at each reciprocal end retains low-k power
    # that a grid beginning at (ell+1)/chi_max would otherwise miss, and
    # part of the high-k tail beyond (ell+1)/chi_min.
    # These physical widths stay fixed when the interval count doubles,
    # and so does the Fourier period 4*intervals*dlnchi =
    # 4 ln(chi_max/chi_min): refinement adds nodes without moving the old
    # ones (C lines 265-278; intervals > 0, so // is C's division).
    padding = intervals
    extra = intervals//4
    nk = nchi+2*extra

    # The workspace copies inputs and saves their forward transforms, so
    # the radial inputs can be released at once (C lines 280-286).
    work = fftlog_cov.fftlog_create_cov(
        nchi, padding, 4*intervals, extra, chi_min, dlnchi,
        ncomponent, powers, inputs)
    # free(inputs): nothing in Python
    inputs = None
    # free(powers): nothing in Python
    powers = None

    # --- 2. TRANSFORM BOUNDED MULTIPOLE BLOCKS AND COMBINE FIELD PARTS ---

    # A block supplies enough independent transforms for eight workers
    # without retaining an ell-by-field-by-k cube for the entire survey.
    # Geometry and matter power are shared by every pair at this ell.
    # Work arrays for one block of at most 16 multipoles, index = l-first:
    #   transfer[index][component][node] - F_l(k) of each radial component;
    #       after the combination step, rows 0..nfield-1 hold the complete
    #       transfers of the observed fields
    #   waves[0][index][node] - the reciprocal grid k of that multipole
    #   waves[1][index][node] - the k weight (2/pi) dlnk k^3 P(k,1)
    #   pairs[0][p], pairs[1][p] - the two fields of pair p
    # (C lines 290-302)
    transfer = basics.malloc3d(16, ncomponent, nk)
    waves = basics.malloc3d(2, 16, nk)
    pairs = basics.malloc2d_int(2, npair)

    # Unordered pairs left <= right in i-major triangular order,
    # (0,0),(0,1),...,(1,1),..., the row order of exact and matched.
    # (C lines 304-313)
    pair = 0
    for left in range(nfield):
        for right in range(left, nfield):
            pairs[0][pair] = left
            pairs[1][pair] = right
            pair += 1

    # Each block covers up to 16 consecutive multipoles, the capacity of
    # the workspace's Mellin-kernel table. Per block: transform every
    # component (all share one k grid per multipole), attach the k weights,
    # assemble the observed-field transfers, then sum every pair. The
    # forward FFTs of stage 1 serve every block; count is 16 except
    # possibly in the last block (C lines 315-323).
    for first in range(2, lmax+1, 16):
        count = lmax-first+1 if lmax-first+1 < 16 else 16
        fftlog_cov.fftlog_execute_cov(work, first, count, waves[0], transfer)

        # Each worker completes an ell. Combining components in increasing
        # field order safely reuses the first nfield transfer rows: every
        # overwritten component has already been consumed at that point.
        # One iteration first forms the k weights of this multipole, then
        # assembles its observed-field transfers. Multipoles are independent.
        # OpenMP: parallel for schedule(static) over index (C line 330)
        for index in range(count):
            ell = float(first+index)

            # The pair integral (2/pi) integral dlnk k^3 P(k,1) F_A F_B uses the
            # reciprocal nodes themselves. Their log step equals dlnchi, so the
            # trapezoid rule weights node q by dlnchi, halved at the two ends
            # (the area under a straight line between neighbouring samples).
            # waves[1] holds P(k,1) times that complete weight, shared by every
            # pair at this multipole. P is the a=1 anchor of the separable
            # field; the growth D(a) already sits in the transfers.
            # (C lines 334-350)
            cosmo3D.p_lin_at_a(1.0, waves[0][index], nk, waves[1][index])
            if accel.USE_NUMBA:  # the Numba kernel of the two loops below (accel.py)
                _nonlimber_pairs_cov_transfer_nb(waves[0][index], waves[1][index], nk, dlnchi, ell,
                                                 np.asarray(transfer[index]), radial.nlens, nfield, nrsd)
                continue
            for node in range(nk):
                k = waves[0][index][node]
                measure = (2.0/math.pi)*dlnchi*k*k*k
                if (node == 0
                        or node == nk-1):
                    measure *= 0.5
                waves[1][index][node] *= measure

            # Combine the parts of each observed field before pairing fields:
            #   lens f:   F = F_density + l(l+1) F_magnification [- F_rsd],
            #   source f: F = sqrt((l-1)l(l+1)(l+2)) F_lensing+IA,
            # so density-magnification and lensing-IA cross terms are kept.
            # Field f's result overwrites row f. Row f < nlens is lens f's own
            # density, read and replaced node by node. Row f >= nlens is the
            # spin input of field f-nlens, already used at iteration
            # f-nlens < f. The spin input read now, row nlens+f > f, has not
            # been overwritten yet; the redshift-space rows, nlens+nfield+f,
            # are never overwritten (C lines 352-381).
            for field in range(nfield):
                spin = transfer[index][radial.nlens+field]
                output = transfer[index][field]
                factor = ell*(ell+1.0)
                if field >= radial.nlens:
                    factor = math.sqrt((ell-1.0)*ell*(ell+1.0)*(ell+2.0))
                if (nrsd > 0
                        and field < radial.nlens):
                    redshift = transfer[index][radial.nlens+nfield+field]
                    for node in range(nk):
                        output[node] = output[node]+factor*spin[node]-redshift[node]
                else:
                    for node in range(nk):
                        density = output[node] if field < radial.nlens else 0
                        output[node] = density+factor*spin[node]

        # --- 3. CONTRACT ALL PAIRS WITH A SHARED POSITIVE K MEASURE ---

        if accel.USE_NUMBA:  # the Numba kernel of the pair sums below (accel.py)
            _nonlimber_pairs_cov_sum_nb(transfer, waves[1], pairs, count, first, exact)
        else:
            # The exact spectrum of pair (A,B) is the k integral of its two
            # transfers, C = sum_k measure[k]*F_A[k]*F_B[k], where measure[k] =
            # (2/pi) dlnk k^3 P(k,1) is the same for every pair. Since it is
            # non-negative and common, the spectra at one l form F W F^T, a Gram
            # matrix: positive semidefinite, crossed bins included. One task is
            # one multipole and two consecutive pairs. Two SIMD lanes accumulate
            # different pairs, in the same k order: lane 0 carries pair and lane 1
            # next, and the lanes are never added together. Collapsing ell and
            # pair tasks keeps small-bin surveys parallel too.
            #
            # scalar, for one pair p with fields A = pairs[0][p], B = pairs[1][p]:
            #   double sum = 0.0;
            #   for (int node=0; node<nk; node++) {
            #     const double product = transfer[index][A][node]
            #                            *transfer[index][B][node];
            #     sum = fma(waves[1][index][node], product, sum);
            #   }
            #   exact[p][first+index-2] = sum;
            # Lane 0 computes this for p = pair and lane 1 for p = next.
            # OpenMP: parallel for collapse(2) schedule(static) over (index, pair) (C line 405)
            for index in range(count):
                for pair in range(0, npair, 2):
                    # Two pairs per task. For an odd npair the final task repeats
                    # pair in lane 1 (next = pair); that duplicate is discarded below.
                    # (C lines 408-410)
                    next = pair+1 if pair+1 < npair else pair

                    # setzero starts both independent spectrum sums at zero:
                    # lane 0 for pair, lane 1 for next (C lines 412-414).
                    total = simde.simde_mm_setzero_pd()

                    # Each step adds the trapezoid term of one k node to both sums.
                    # (C lines 416-447)
                    for node in range(nk):
                        # set_pd takes the high lane first. Lane 0 gets pair's left
                        # transfer; lane 1 gets next's left transfer at the same k.
                        # These are F_A(k) of the two pairs, from two transfer rows.
                        left = simde.simde_mm_set_pd(
                            transfer[index][pairs[0][next]][node],
                            transfer[index][pairs[0][pair]][node])

                        # Keep the right transfer in the same pair order as the left:
                        # set_pd again puts its last argument, F_B(k) of pair, in lane
                        # 0 and F_B(k) of next in lane 1.
                        right = simde.simde_mm_set_pd(
                            transfer[index][pairs[1][next]][node],
                            transfer[index][pairs[1][pair]][node])

                        # set1 copies the shared dlnk*k^3*P*2/pi measure to both lanes:
                        # waves[1][index][node], trapezoid weight included.
                        weight = simde.simde_mm_set1_pd(waves[1][index][node])

                        # mul forms F_A*F_B independently for the two catalog pairs,
                        # each product rounded once; no product crosses lanes.
                        product = simde.simde_mm_mul_pd(left, right)

                        # fmadd accumulates each weighted product, without mixing pairs:
                        # total = weight*product + total in each lane, the scalar
                        # sum = fma(weight, product, sum). It is fused (one rounding)
                        # where FMA is native: arm64 NEON, or x86 built with FMA.
                        # SIMDe's fallback without FMA rounds the product and the sum
                        # separately.
                        total = simde.simde_mm_fmadd_pd(weight, product, total)

                    values = np.empty(2)  # double values[2] (C line 449)

                    # storeu copies the lane sums to an ordinary, unaligned array:
                    # values[0] = lane 0 (pair), values[1] = lane 1 (next).
                    # (C lines 451-453)
                    simde.simde_mm_storeu_pd(values, total)

                    # Store pair's spectrum at l = first+index, row offset l-2.
                    # Store next's only when it is a real pair, discarding the
                    # duplicate lane of an odd final task (C lines 455-461).
                    exact[pair][first+index-2] = values[0]
                    if pair+1 < npair:
                        exact[next][first+index-2] = values[1]

    # The workspace and the block arrays released (C lines 466-469).
    fftlog_cov.fftlog_free_cov(work)
    # free(pairs): nothing in Python
    pairs = None
    # free(waves): nothing in Python
    waves = None
    # free(transfer): nothing in Python
    transfer = None  # noqa: F841


# -----------------------------------------------------------------------
# Turn nonlinear Limber spectra into the hybrid spectra, in place:
#
#   C_hybrid = C_Limber,nonlin + C_exact,lin - C_Limber,matched-lin.
#
# The two linear terms project the same separable field, so where Limber
# is accurate (high l) they cancel and C_hybrid -> C_Limber,nonlin. At
# low l the exact term replaces the Limber projection of the linear
# part, while the nonlinear excess over linear power stays Limber.
#
# Keep the hybrid addition shared between production and notebook APIs.
# Its inputs have already been validated by their public boundary:
# integer ell inside [2,lmax], nchi = 2^n+1 >= 65, chi_min > 0, no RSD
# and massless neutrinos. Parameters as in nonlimber_spectra_cov, plus
# the caller's nell multipoles ell[nell] and spectra[npair][nell], the
# nonlinear Limber input that becomes the hybrid output for gg and gs.
# (C lines 473-489)
# -----------------------------------------------------------------------
def apply_nonlimber_cov(radial: "spectra_cov.radial_cov", amin: float, nwindow: int, include_ia: int, lmax: int,
                        nchi: int, chi_min: float, nell: int, ell: np.ndarray, spectra: np.ndarray) -> None:
    """Add exact minus matched, in place, to the spectra rows that contain a lens field, at the requested integer
    multipoles inside [2, lmax]; source-source rows and other multipoles stay unchanged.

    Translates: cosmolike/covariances/nonlimber_cov.c#apply_nonlimber_cov (3ab49b0)

    Header (lines 56-62): the result is the hybrid spectrum nonlinear Limber + exact separable linear - matched
    linear Limber. Every ell inside [2,lmax] must be an integer (the C++ entry points reject fractional values
    there); amin, nwindow and include_ia must match radial.

    Parameters:
        radial: the common Limber rule and windows.
        amin: the far radial boundary in scale factor.
        nwindow: the lensing-efficiency samples.
        include_ia: the signed linear alignment, 0 or 1.
        lmax: the last corrected integer multipole.
        nchi: the logarithmic radial samples.
        chi_min: the near distance in c/H0.
        nell: the number of requested output multipoles.
        ell: [nell], the multipoles, in the order of spectra's columns.
        spectra: [npair][nell], the nonlinear Limber input, changed in place into the hybrid output.
    Returns: nothing; spectra is changed in place.
    """
    # correction[0][pair][l-2] = exact and correction[1][pair][l-2] =
    # matched, for l = 2..lmax, in the same pair order as spectra.
    # (C lines 503-509)
    nfield = radial.nlens+radial.nsource
    npair = nfield*(nfield+1)//2
    correction = basics.malloc3d(2, npair, lmax-1)
    nonlimber_spectra_cov(radial, amin, nwindow, include_ia, lmax, nchi,
                          chi_min, correction[0], correction[1])

    # Only a pair with at least one galaxy (lens) field receives the
    # correction. Retain the caller's shear-shear spectra, including IA.
    # Lens fields come first, so a pair holds a lens exactly when its first
    # field is a lens. The counter pair walks the triangular order of the
    # spectra rows. For a requested ell inside [2,lmax], an integer here,
    # offset = ell-2 selects the correction at that multipole.
    # (C lines 511-533)
    pair = 0
    for first in range(nfield):
        for second in range(first, nfield):
            if first < radial.nlens:
                for index in range(nell):
                    value = ell[index]
                    if (value >= 2.0
                            and value <= lmax):
                        offset = int(value)-2  # (int) value-2: the cast truncates first
                        spectra[pair][index] += (correction[0][pair][offset]
                                                 - correction[1][pair][offset])
            pair += 1
    # free(correction): nothing in Python
    correction = None  # noqa: F841


@accel.njit
def _nonlimber_pairs_cov_transfer_nb(k, power, nk, dlnchi, ell, transfer, nlens, nfield, nrsd):
    """Numba kernel of nonlimber_pairs_cov's loops at one multipole: the power times the radial measure, then each
    field's total transfer (density, plus the spin-weighted lensing or magnification term, minus the RSD term), in
    the plain loops' operations.

    Parameters: k [nk], the wavenumbers; power [nk], P_lin(k), multiplied in place by the measure; nk, dlnchi, ell,
        nlens, nfield, nrsd: as there; transfer [ncomponent][nk], this multipole's rows, the fields' rows changed in
        place.
    Returns: nothing.
    """
    for node in range(nk):
        kk = k[node]
        measure = (2.0/math.pi)*dlnchi*kk*kk*kk
        if (node == 0
                or node == nk-1):
            measure *= 0.5
        power[node] *= measure
    for field in range(nfield):
        factor = ell*(ell+1.0)
        if field >= nlens:
            factor = math.sqrt((ell-1.0)*ell*(ell+1.0)*(ell+2.0))
        if (nrsd > 0
                and field < nlens):
            for node in range(nk):
                transfer[field, node] = (transfer[field, node]+factor*transfer[nlens+field, node]
                                         - transfer[nlens+nfield+field, node])
        else:
            for node in range(nk):
                density = transfer[field, node] if field < nlens else 0.0
                transfer[field, node] = density+factor*transfer[nlens+field, node]


@accel.njit
def _nonlimber_pairs_cov_sum_nb(transfer, weight, pairs, count, first, exact):
    """Numba kernel of nonlimber_pairs_cov's k sums for one block of multipoles: for each multipole and field pair,
    the sum over nodes, in order, of fma(weight[index][node], F_A*F_B, total), the arithmetic of one lane of the
    C's two-lane SIMD loop.

    Parameters: transfer [16][ncomponent][nk]; weight [16][nk], the measure times P_lin; pairs [2][npair] (int);
        count, the multipoles in the block; first, its first ell; exact [npair][lmax-1], written at
        first+index-2.
    Returns: nothing.
    """
    nk = transfer.shape[2]
    npair = pairs.shape[1]
    for index in range(count):
        for pair in range(npair):
            left = transfer[index, pairs[0, pair]]
            right = transfer[index, pairs[1, pair]]
            total = 0.0
            for node in range(nk):
                total = accel.fma(weight[index, node], left[node]*right[node], total)
            exact[pair][first+index-2] = total
