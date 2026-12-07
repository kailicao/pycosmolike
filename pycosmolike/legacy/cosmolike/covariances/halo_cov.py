"""The halo mass moments of the cold-dark-matter-plus-baryon (cb) field for the non-Gaussian covariance: the
one-profile biased moment I_1^1(k), with its low-mass completion (and the Wynn extrapolation of the default tail),
and five pair moments with two to four profiles of one halo.

Translates cosmolike/covariances/halo_cov.c and its header halo_cov.h (cocoa-cosmolike-core, 3ab49b0). The header
declares only the one function (with C linkage); its contract (header lines 8-27, 40-45) is in the docstring. The
SIMDe vectors (v2d, two doubles) go through `simde.py` by the C names; the OpenMP pragmas are comments, and the
loops run in order (`#ifdef _OPENMP` takes the OpenMP branch, through `omp.py`). C's pointer tables
(`const double* const* k`, `double** const* moments`) are 2D and 3D arrays or lists of rows.
"""

import math

import numpy as np

from pycosmolike.legacy import accel, gsl, log, omp, simde
from pycosmolike.legacy.cosmolike import basics, cosmo3D, halo, structs


# SIMD (single instruction, multiple data) applies one operation to
# several numbers at once. A v2d holds two doubles, in positions called
# lanes 0 and 1. In this file each lane owns one complete mass integral:
# in the I11 sums the lanes are two wavenumbers of one scale factor, and
# in the pair sums they are two different (K,Q) pairs. Lanes are never
# added to each other, because they belong to different outputs.
#
# SIMDe turns each simde_mm_* call into the vector instructions of the
# build machine (SSE2 or AVX on x86, NEON on arm64). set_pd(x1, x0) puts
# x0 in lane 0 and x1 in lane 1: the high lane is written first.
# set1_pd(x) copies one number into both lanes; setzero_pd() gives [0,0].
# A fused multiply-add (FMA) evaluates a*b+c with the product kept exact
# and a single rounding of the sum. SIMDe emits one fused instruction on
# arm64 and on x86 builds with FMA enabled (the optimized -march=native
# build on FMA hardware); its portable fallback for other x86 builds
# rounds a*b first and then adds c. The two can differ in the last bit.
# Unaligned stores (storeu) accept addresses that are not multiples of
# 16 bytes. They still require two valid adjacent doubles in the array.
# typedef simde__m128d v2d (C line 34): an alias of a 2-element array, for hints.
v2d = np.ndarray


# ---------------------------------------------------------------------------
# Estimate the limit of eleven integrals with progressively smaller M_min.
#
# The integrals omit a slowly decreasing low-mass remainder. Wynn's epsilon
# algorithm removes successive geometric parts of that remainder without
# changing the halo abundance or bias. Its recurrence is
#
#   epsilon[-1,n] = 0, epsilon[0,n] = partial[n],
#   epsilon[p+1,n] = epsilon[p-1,n+1]
#                    + 1/(epsilon[p,n+1]-epsilon[p,n]).
#
# Even columns estimate the integral; odd columns are auxiliary reciprocal
# differences. Eleven partial sums permit five extrapolation steps. Here
# the lower mass bounds are 1, 10^-4, ..., 10^-40 M_sun/h. They are equally
# spaced in lnM, the integration coordinate used to construct the sequence.
# partial[n] integrates from the lower bound M_n = 10^(-4n) M_sun/h upward.
#
# Why the remainder is geometric: suppose the integrand below these bounds
# is a power law, dI/dlnM = c M^alpha with alpha > 0. The part still
# missing below M_n is then (c/alpha) M_n^alpha = (c/alpha) r^n, with the
# ratio r = 10^(-4 alpha). Equal steps in lnM make the remainder shrink by
# the same factor from one partial sum to the next. Column 2p of the
# epsilon table equals Shanks' transform of the sequence, which is exact
# when the remainder is a sum of p such geometric terms.
#
# A zero difference gives no further information. Stop at the last finite
# even column in that case, rather than dividing by zero. This guard is
# needed for already-converged sequences, not a substitute for checking
# convergence with more accurate halo tables and quadrature rules.
# Increasing extrapolation order is useful only while its corrections
# shrink. A growing correction can signal a pole in the extrapolation:
# then a tiny change in a partial sum produces a large change in I11.
# Keep the previous estimate when this occurs, instead of always taking
# the highest finite order. This does not rescale any halo mass or bias.
# ---------------------------------------------------------------------------
def halo_wynn_cov(partial: np.ndarray) -> float:
    """Wynn's epsilon extrapolation of eleven partial mass integrals with decreasing lower mass, keeping the last
    estimate whose correction has not grown (static in C).

    Translates: cosmolike/covariances/halo_cov.c#halo_wynn_cov (3ab49b0)

    Parameters:
        partial: [11], the integrals with decreasing lower mass, 1, 10^-4, ..., 10^-40 M_sun/h.
    Returns: the extrapolated integral.
    """
    # The epsilon table, the finite estimate and the last change (C lines 75-77).
    epsilon = np.zeros((12, 11))  # row 0 represents column -1
    estimate = partial[10]  # finite integral before extrapolation
    last_change = math.inf  # accept the first finite correction

    # Column 0 is the sequence itself (C lines 79-81).
    for node in range(11):
        epsilon[1, node] = partial[node]

    # Build one shorter column at a time. Array row column stores the
    # mathematical epsilon column column-1, because row 0 holds epsilon_-1.
    # Thus odd array rows contain integral estimates. Select their last
    # entry to retain the newest, deepest partial integral at every order.
    # (C lines 83-114.)
    for column in range(2, 12):
        # A zero difference means the sequence no longer changes at this
        # order; a non-finite entry means the reciprocal overflowed. Either
        # way, return the last accepted estimate.
        for node in range(12-column):
            difference = (epsilon[column-1, node+1]
                          - epsilon[column-1, node])
            if difference == 0.0:
                return estimate
            epsilon[column, node] = epsilon[column-2, node+1]+1.0/difference
            if not math.isfinite(epsilon[column, node]):
                return estimate

        # An odd array row is an even mathematical column, a new estimate of
        # the integral. Accept its deepest entry only if the change from the
        # previous estimate has not grown; otherwise keep that estimate.
        if column % 2 == 1:
            change = math.fabs(epsilon[column, 11-column]-estimate)
            if change > last_change:
                return estimate
            estimate = epsilon[column, 11-column]
            last_change = change
    return estimate


@accel.njit
def _halo_wynn_cov_nb(partial):
    """Numba twin of halo_wynn_cov, for the kernels of halo_moments_cov: the same table, guards and operations.

    Parameters: partial [11], the partial integrals. Returns: the extrapolated integral.
    """
    epsilon = np.zeros((12, 11))
    estimate = partial[10]
    last_change = math.inf
    for node in range(11):
        epsilon[1, node] = partial[node]
    for column in range(2, 12):
        for node in range(12-column):
            difference = (epsilon[column-1, node+1]
                          - epsilon[column-1, node])
            if difference == 0.0:
                return estimate
            epsilon[column, node] = epsilon[column-2, node+1]+1.0/difference
            if not math.isfinite(epsilon[column, node]):
                return estimate
        if column % 2 == 1:
            change = math.fabs(epsilon[column, 11-column]-estimate)
            if change > last_change:
                return estimate
            estimate = epsilon[column, 11-column]
            last_change = change
    return estimate


# ---------------------------------------------------------------------------
# Build the mass moments shared by halo-model SSC and connected covariance.
#
# A halo of mass M contributes its normalized Fourier profile u(k|M).
# Correlating mu density legs in the same halo gives one profile per leg:
#
#   I_mu^beta(k1,...,kmu;a) = integral dlnM (dn/dlnM)
#                            b_beta(M,a) (M/rho_cb)^mu product_i u(ki|M),
#   b_0 = 1, b_1 = linear halo bias.
#
# Array names write beta first and mu second: I11 = I_1^1 (one profile,
# one bias), I02 = I_2^0, I12 = I_2^1, I13 = I_3^1 and I04 = I_4^0.
# Each leg brings the volume V = M/rho_cb that the halo mass would fill
# at the mean cb density. With one number density per halo, I_mu^beta
# has units of L^(3mu-3), L = c/H0: I11 is dimensionless and I04 is L^9.
#
# This is the halo-moment definition of Takada & Hu (2013), Eq. 25,
# arXiv:1302.6994, applied to the cb field. Halos count collapsed cold
# matter plus baryons, so their peak height and abundance use
#
#   nu = 1.686/sigma_cb(M,a),
#   dn/dlnM = (rho_cb/M) f(nu,a) nu dlnnu/dlnM.
#
# 1.686 is delta_c, the linear density contrast at which a spherical
# overdensity collapses (the value halo.c uses). The multiplicity f
# obeys (M/rho_cb) dn = f(nu) dnu: f(nu) dnu is the mass density in halos
# with peak heights between nu and nu+dnu, divided by the mean cb density.
# The core normalizes the fitted f by integral b f dnu = 1 over all nu
# (matter is unbiased with respect to itself), not by integral f dnu = 1.
#
# See Ichiki & Takada (2012), arXiv:1108.4688, and Castorina et al.
# (2014), arXiv:1311.1212, for the cold-field mass-function prescription.
# There is no total-matter halo-statistics switch. sigma2, fnu, hb1nu,
# conc and u_nfw_c are the public core readers. Concentration inherits
# D_cb(M,a)=sigma_cb(M,a)/sigma_cb(M,1); the M200m radius still uses the
# core's 200*rho_m mass definition. Reusing readers does not change them.
#
# The moment's M/rho_cb factor makes this a cb-density moment. A later
# total-matter observable needs its cb fractions and neutrino cross terms;
# do not silently interpret this as a full massive-neutrino matter model.
# For the pinned massless test configuration cb and total matter coincide.
#
# With ordinary finite mass panels only I11 receives a completion. By the
# normalization above, integral dn b M/rho_cb = 1 over all masses, so
# I11(k=0) should be one: the 2-halo power then tends to P_lin at large
# scales. A finite lower cutoff M_min misses part of that integral. Define
# A = 1 - sum_mass dlnM (dn/dlnM) b M/rho_cb on this same quadrature,
# and add A*u(k|M_min) to I11: the missing biased mass is assigned to
# halos of mass exactly M_min (Mead et al. 2020, arXiv:2005.00009,
# Appendix A). Thus I11(0)=1 at every a, independent of the finite lower
# mass cutoff. Higher moments are left uncorrected, as in the core
# halo-model convention; Mead et al. note that halos below M_min add very
# little to the one-halo integral, which carries an extra mass factor.
# No division by a bias-normalization table is applied.
#
# The default panels extend to 10^-40 with eleven four-decade intervals
# below 10^4. For these panels, extrapolate the raw I11 partial integrals
# with Wynn first. Extrapolate their zero-k bias weights by the same rule
# and add only [1-Wynn(I11(0))]*u(k|M_min). This retains the exact large-
# scale normalization while reducing the weight assigned to that profile.
# In one formula, I11(k) = E(k) + [1-E(0)] u(k|M_min), where E(k) is the
# Wynn limit of the I11 partial integrals at k (with other panel layouts,
# E is the finite integral itself).
# Higher moments converge quickly because of their extra mass factors;
# they use the finite integrals without extrapolation or completion.
#
# Computation proceeds in four visible stages:
# 1. Build one mass rule shared by all a and k, with covariance-owned
#    panels and node counts. The core Ntable settings are never modified.
# 2. Compute each mass/scale-factor abundance, bias and concentration once.
#    Store the five mass weights needed by all later sums together.
# 3. Compute u(k|M) once per (a,k,M), shared by every pair involving k.
# 4. Sum I11 and the five pair moments. In the I11 sums, SIMDe lanes 0
#    and 1 hold the mass integrals at two wavenumbers, k[row][index] and
#    k[row][next]; in the pair sums, they hold the five moments of two
#    different (K,Q) pairs. Each lane adds its mass nodes in a fixed
#    order (I11: nodes above 10^4 first, then the tail panels downward;
#    pairs: increasing mass). No sum is split between threads.
#
# Code map: mass[0..2][node] hold M, V = M/rho_cb and dlnM/V at each
# quadrature node; weights[0..4][row][node] hold dn b V, dn V^2,
# dn b V^2, dn b V^3 and dn V^4 with dn = (dn/dlnM) dlnM at a[row];
# profile[row][index][node] is u(k[row][index]|M), and its extra slot
# node = nmass belongs to the M_min completion halo, whose weight
# 1 - E(0) is completion[row].
#
# Calls are serial at the entry point: one thread enters this function.
# Lazy core tables are warmed before workers read them (stage 2). There
# is no covariance static cache; grouped scratch is released before
# return. Writable rows cannot alias inputs or each other. Public reader
# table precision remains part of the supplied core state and must be
# included in the eventual covariance accuracy scan.
# ---------------------------------------------------------------------------
def halo_moments_cov(na: int, a: np.ndarray, nk: int, k: np.ndarray, npanel: int, lnm_edges: np.ndarray,
                     nquad: int, i11: np.ndarray, moments: np.ndarray | None) -> None:
    """The halo mass moments of the cb field shared by halo-model SSC and the connected covariance: I11 = I_1^1(k),
    with its M_min completion (and the Wynn extrapolation of the default tail), and the five pair moments.

    Translates: cosmolike/covariances/halo_cov.c#halo_moments_cov (3ab49b0)

    Header (lines 8-27, 40-45): I_mu^beta(k1,...,kmu) = integral dlnM (dn/dlnM) b_beta (M/rho_cb)^mu u(k1|M) ...
    u(kmu|M), b_0 = 1, b_1 = bias, one normalized NFW profile u per density leg in the same halo; names put beta
    first (I11 = I_1^1, I02 = I_2^0, I12 = I_2^1). Both the halo abundance and the M/rho normalization use rho_cb;
    the public concentration and M200m NFW profile retain the core's mass definition; with massive neutrinos these
    are cb moments, not a complete total-matter trispectrum. k[a][node] uses (c/H0)^-1; a is inside
    [limits.a_min, 1); the mass-panel edges are increasing ln(M/[M_sun/h]) inside the core sigma-table range. All
    arrays are supplied by the caller; writable arrays do not overlap. Eleven initial four-decade panels from 10^-40
    to 10^4 M_sun/h activate Wynn extrapolation of I11 with a residual zero-k completion, I11(k) = E(k) + [1-E(0)]
    u(k|M_min); other layouts use ordinary finite quadrature. The tail uses half the main rule size, with a minimum
    of 32 nodes. Pair rows use i-major upper-triangle order: (i,j) with i <= j runs (0,0),(0,1),...,(0,nk-1),
    (1,1),..., with K = k[a][i], Q = k[a][j]. Moment roles: 0: I02(K,Q), 1: I12(K,Q), 2: I13(K,Q,Q),
    3: I13(K,K,Q), 4: I04(K,K,Q,Q); their units are L^3, L^3, L^6, L^6, L^9, L = c/H0. I11 is dimensionless; only
    I11 receives the unresolved-low-mass term.

    Parameters:
        na: the number of scale factors.
        a: [na], the current scale factors.
        nk: the number of wavenumbers per scale factor.
        k: [na][nk], the wavenumber rows, finite k >= 0.
        npanel: the number of logarithmic mass intervals.
        lnm_edges: [npanel+1], increasing natural logarithms of mass.
        nquad: the tabulated GL nodes per mass interval.
        i11: [na][nk], written: the one-profile biased moment, with the M_min completion.
        moments: [5][na][npair], npair = nk*(nk+1)/2, written: the five roles; or None for I11 only (no pair
            table is allocated and no two-, three- or four-profile sum is done; the SSC logarithmic slope needs I11
            at two nearby wavenumbers, its higher moments being known at the central one).
    Returns: nothing; the results are written into i11 and moments.
    """
    # Invalid sizes or a profile other than NFW stop the program (C lines 238-244).
    if (na < 1
            or nk < 1
            or npanel < 1
            or structs.like.halo_model[3] != halo.HALO_PROFILE_NFW):
        log.log_fatal("halo_moments_cov needs positive sizes and NFW profiles")
        raise SystemExit(1)
    # An unsupported mass rule stops the program (C lines 245-256).
    if (nquad != 64
            and nquad != 96
            and nquad != 128
            and nquad != 256
            and nquad != 512
            and nquad != 1024
            and nquad != 2048
            and nquad != 4096
            and nquad != 8192):
        log.log_fatal("halo_moments_cov: unsupported mass rule %d", nquad)
        raise SystemExit(1)
    # Check each scale factor and its k grid before any shared tables are
    # constructed. All samples must lie in the public readers' domain.
    # (C lines 257-275.)
    for row in range(na):
        if (not math.isfinite(a[row])
                or a[row] < structs.limits.a_min
                or a[row] >= 1.0):
            log.log_fatal("halo_moments_cov: a[%d] must be in [%g,1)",
                          row, structs.limits.a_min)
            raise SystemExit(1)
        for node in range(nk):
            if (not math.isfinite(k[row][node])
                    or k[row][node] < 0.0):
                log.log_fatal("halo_moments_cov needs finite k >= 0; row %d, node %d",
                              row, node)
                raise SystemExit(1)
    # The core sigma-table range in lnM, and the edges inside it (C lines 276-289).
    lnm_min = math.log(structs.limits.halo_sigma_min)
    lnm_max = math.log(structs.limits.halo_m[structs.RANGE_MAX])

    for edge in range(npanel+1):
        if (not math.isfinite(lnm_edges[edge])
                or lnm_edges[edge] < lnm_min
                or lnm_edges[edge] > lnm_max
                or (edge > 0
                    and lnm_edges[edge] <= lnm_edges[edge-1])):
            log.log_fatal("halo_moments_cov needs increasing lnM edges inside "
                          "the core sigma range [%g,%g]", lnm_min, lnm_max)
            raise SystemExit(1)

    # --- 1. COMMON MASS QUADRATURE AND PAIR ORDER ---

    # Recognize the documented tail sequence: edges 0..11 must equal
    # ln(10^(-40+4*edge)), the bounds 10^-40, 10^-36, ..., 10^4 M_sun/h,
    # to 1e-12 in lnM. Other supplied panel layouts remain ordinary finite
    # integrals, useful for independent comparisons.
    # (C lines 293-305.)
    ntail = 0  # panels used by the eleven-term extrapolation
    if npanel >= 11:
        ntail = 11
        for edge in range(12):
            if math.fabs(lnm_edges[edge]-(-40.0+4.0*edge)*math.log(10.0)) > 1.e-12:
                ntail = 0
    # Tiny-halo profiles vary very slowly within each four-decade panel.
    # The tested tail rule starts at 32 nodes; ordinary mass panels retain
    # at least 64. Refining integration accuracy raises both rules: main
    # rules 64 and 96 pair with 32 tail nodes, larger ones with half.
    # (C lines 306-314.)
    tail_nquad = 32 if nquad <= 96 else nquad//2
    tail_nodes = ntail*tail_nquad
    nmass = tail_nodes+(npanel-ntail)*nquad
    npair = 0 if moments is None else nk*(nk+1)//2  # requested pairs
    rho_cb = structs.cosmology.rho_crit*cosmo3D.omega_halo_field()

    # A non-positive cb density stops the program (C lines 316-320).
    if (not math.isfinite(rho_cb)
            or rho_cb <= 0.0):
        log.log_fatal("halo_moments_cov needs a positive initialized cb density")
        raise SystemExit(1)

    # mass roles are M, the volume V=M/rho_cb, and dlnM/V. The last role
    # supplies the density prefactor of dn/dlnM before f(nu)*nu*dlnnu/dlnM.
    # (C lines 322-330.)
    mass_min = math.exp(lnm_edges[0])
    mass = basics.malloc2d(3, nmass)
    pairs = None  # no pair indices are needed for I11 alone

    if npair > 0:
        pairs = basics.malloc2d_int(2, npair)

    # Two fixed Gauss-Legendre rules: nquad nodes for each ordinary
    # panel and tail_nquad nodes for each tail panel. Each rule is mapped
    # onto every logarithmic interval of its kind.
    # (C lines 332-337.)
    rule = basics.malloc_gslint_glfixed(nquad)
    tail_rule = basics.malloc_gslint_glfixed(tail_nquad)

    # Low-mass tail panels use the smaller rule; every panel above 10^4
    # uses the main nquad rule. Both parts store the same physical
    # quantities, so the later halo and SIMD loops do not need separate
    # integration formulas. GSL returns a panel's nodes in increasing lnM,
    # so the global node index runs through the masses in increasing order:
    # the tail panels first (indices below tail_nodes), then the others.
    # (C lines 339-366.)
    for panel in range(npanel):
        count = tail_nquad if panel < ntail else nquad
        start = (panel*tail_nquad if panel < ntail
                 else tail_nodes+(panel-ntail)*nquad)
        # Map one Gaussian node into this panel and store its three mass-only
        # quantities at the global index used by every redshift and k row.
        for node in range(count):
            index = start+node
            lnm = 0.0  # logarithmic mass abscissa (declared without a value in C)
            measure = 0.0  # positive dlnM quadrature measure (declared without a value in C)

            _, lnm, measure = gsl.gsl_integration_glfixed_point(lnm_edges[panel], lnm_edges[panel+1],
                                                                node, lnm, measure,
                                                                tail_rule if panel < ntail else rule)

            # Store physical mass, cb volume, and the weighted number prefactor
            # separately: subsequent redshift rows share these same mass nodes.
            mass[0, index] = math.exp(lnm)
            mass[1, index] = mass[0, index]/rho_cb
            mass[2, index] = measure/mass[1, index]

    # The rules are released (C lines 368-369).
    gsl.gsl_integration_glfixed_table_free(rule)
    gsl.gsl_integration_glfixed_table_free(tail_rule)

    # Enumerate the upper triangle once. Each output pair can then locate
    # its two profile rows directly, without searching the wavenumber grid.
    # (C lines 371-383.)
    if npair > 0:
        pair = 0  # position in the common upper-triangle pair list

        for first in range(nk):
            for second in range(first, nk):
                pairs[0, pair] = first
                pairs[1, pair] = second
                pair += 1

    # --- 2. HALO STATISTICS AT EACH (a,M), WITH SERIAL TABLE WARMUP ---

    # Public readers may build tables on their first call. Complete that
    # setup here so the parallel loops below only read initialized tables.
    # No table depends on the a or M of the call that builds it, so one
    # serial call per reader suffices: sigma2 builds the shared (lnM,a)
    # variance and mass-slope tables (matter and cb), which dlognudlogm and
    # conc also read; fnu builds the table of its normalization alpha(a);
    # u_nfw_c builds the NFW transform table. hb1nu reads fixed Tinker
    # coefficients and is called so that every reader used below has run
    # once serially. (void) discards the values: only the setup matters.
    # (C lines 387-400.)
    cosmo3D.sigma2(mass_min, a[0])
    halo.dlognudlogm(mass_min, a[0])
    halo.fnu(1.0, a[0])
    halo.hb1nu(1.0, a[0])
    halo.u_nfw_c(halo.conc(mass_min, a[0]), 1.0, mass_min, a[0])

    if accel.USE_NUMBA:  # the Numba kernels of stages 2-4 below (accel.py); the readers' setup has run above
        _halo_moments_cov_numba(na, a, nk, k, nmass, tail_nodes, ntail, tail_nquad, npair, mass, mass_min, pairs,
                                i11, moments)
        return

    # The weights already include dlnM. Their role is the power of volume
    # and whether a bias is present: bV, V^2, bV^2, bV^3, V^4 times dn.
    # Roles 0..4 therefore feed I11, I02, I12, both I13 and I04. The
    # concentration rows have one extra slot, index nmass, for the M_min
    # halo of the completion; completion[row] holds that halo's weight.
    # (C lines 402-409.)
    weights = basics.malloc3d(5, na, nmass)
    concentration = basics.malloc2d(na, nmass+1)
    completion = np.empty(na)

    # A failed allocation stops the program (C lines 411-414; NumPy raises instead).
    if completion is None:
        log.log_fatal("halo_moments_cov: cannot allocate completion weights")
        raise SystemExit(1)

    # A halo moment sums contributions from halos of every mass. Each mass
    # interval contributes its expected number density times profile, volume
    # and bias factors. The abundance, volume and bias do not depend on k,
    # so prepare their products once for all later profile integrals.
    # Every (scale factor, mass) weight is independent. Distribute both
    # indices so a call with only one scale factor still has enough work
    # for eight or ten threads. The completion sum below is separate:
    # sharing its additions among workers would change their rounding order.
    # (C lines 416-423.)
    # OpenMP: parallel for collapse(2) over (row, node), schedule(static) (C line 424)
    for row in range(na):
        # At each mass, turn the peak height into a weighted halo abundance.
        # Combine it with bias and volume powers for the later profile sums.
        # Each worker writes a different node; no shared sum is updated here.
        # The peak height is nu = delta_c/sigma_cb(M,a), delta_c = 1.686.
        # (C lines 426-435.)
        # Question (see the page, test 3): delta_c = 1.686 is hard-coded.
        for node in range(nmass):
            m = mass[0, node]
            volume = mass[1, node]
            nu = 1.686/math.sqrt(cosmo3D.sigma2(m, a[row]))
            bias = halo.hb1nu(nu, a[row])

            # number = (dn/dlnM)*dlnM at this mass and scale factor. mass[2]
            # holds dlnM*rho_cb/M, so number = (rho_cb/M) f(nu) nu
            # (dlnnu/dlnM) dlnM: the header's mass function times the
            # quadrature measure. Attach powers of the halo volume and bias to
            # form the five moment weights.
            # (C lines 436-449.)
            number = (mass[2, node]*halo.fnu(nu, a[row])*nu
                      * halo.dlognudlogm(m, a[row]))
            volume2 = volume*volume

            weights[0, row, node] = number*bias*volume
            weights[1, row, node] = number*volume2
            weights[2, row, node] = number*bias*volume2
            weights[3, row, node] = weights[2, row, node]*volume
            weights[4, row, node] = weights[1, row, node]*volume2

            # Every wavenumber at this mass uses the same concentration.
            # (C lines 451-452.)
            concentration[row, node] = halo.conc(m, a[row])

    # At k=0 every normalized halo profile is one, so the biased mass
    # weights alone give the resolved part of I11(0). Their integral must
    # equal one when all matter is included. For the default tail, estimate
    # that integral's limit before assigning the residual to the minimum-
    # mass profile. One worker owns every partial sum at each scale factor.
    # (C lines 456-460.)
    # OpenMP: parallel for over row, schedule(static) (C line 461)
    for row in range(na):
        # The resolved part above the tail, in increasing mass (C lines 463-467).
        resolved = 0.0  # resolved biased mass fraction at this a

        for node in range(tail_nodes, nmass):
            resolved += weights[0, row, node]

        # Begin with the integral above 10^4. Append successively lower panels
        # to obtain bounds 1, 10^-4, ..., 10^-40. Extrapolation estimates the
        # unintegrated tail; any small remaining normalization error is kept
        # explicit in completion, rather than rescaling the fitted bias.
        # partial[n] is the integral down to 10^(-4n), the Wynn sequence. The
        # I11 loop of stage 4a adds the same nodes in this same order, so at
        # k=0, where u=1, its partial sums equal these exactly.
        # (C lines 469-486.)
        # Question (see the page, test 2): the total mass integral on the default tail.
        if ntail > 0:
            partial = np.zeros(11)  # cumulative bias-weighted integrals (uninitialized in C)
            for panel in range(ntail-1, -1, -1):
                for node in range(panel*tail_nquad, (panel+1)*tail_nquad):
                    resolved += weights[0, row, node]
                partial[ntail-1-panel] = resolved
            resolved = halo_wynn_cov(partial)

        # Assign the missing k=0 weight to a profile at the minimum mass.
        # (C lines 488-490.)
        completion[row] = 1.0-resolved
        concentration[row, nmass] = halo.conc(mass_min, a[row])

    # --- 3. SHARED PROFILES, INCLUDING THE M_min COMPLETION PROFILE ---

    # (C line 495.)
    profile = basics.malloc3d(na, nk, nmass+1)

    # At a fixed (a,k), every halo mass has an independent NFW profile.
    # Whole mass rows let the worker reuse a and k. If fewer rows exist
    # than workers, divide each row into contiguous mass chunks so a small
    # request can still occupy the thread team. Larger requests keep one
    # chunk per row and avoid a parallel-loop index calculation per mass.
    # (C lines 497-505; #ifdef _OPENMP takes the OpenMP branch.)
    threads = 1  # available workers; serial builds use one
    threads = omp.omp_get_max_threads()

    # The chunks per profile row (C lines 507-508).
    nprofile = na*nk  # independent (scale factor, wavenumber) rows
    nchunk = (threads+nprofile-1)//nprofile  # chunks per profile row

    # For example, two profile rows and eight workers give four chunks
    # per row: all eight workers can evaluate different masses. With at
    # least as many rows as workers, nchunk is one and each task instead
    # evaluates one complete mass row. No mass sum is split here; the later
    # moment integrals keep their order.
    # (C lines 510-514.)
    # OpenMP: parallel for collapse(3) over (row, index, chunk), schedule(static) (C line 515)
    for row in range(na):
        # Each k uses this scale factor's shared mass/concentration samples.
        for index in range(nk):
            # Chunks cover disjoint parts of the same profile row. A chunk stops
            # before end; its neighbor starts there, so each mass is written once.
            # (C lines 519-523.)
            for chunk in range(nchunk):
                begin = (nmass+1)*chunk//nchunk  # first owned mass slot
                end = (nmass+1)*(chunk+1)//nchunk  # first unowned mass slot

                # Evaluate each mass in the owned interval. The final physical
                # slot belongs to the minimum-mass completion profile; it is
                # included in the partition just like every resolved halo mass.
                # (C lines 525-539.)
                for node in range(begin, end):
                    m = mass[0, node] if node < nmass else mass_min
                    # u(0|M) = 1 exactly by normalization; u_nfw_c needs k > 0.
                    value = 1.0  # normalized profile at zero wavenumber

                    if k[row][index] > 0.0:
                        value = halo.u_nfw_c(concentration[row, node], k[row][index], m,
                                             a[row])

                    profile[row, index, node] = value

    # --- 4a. I11: ONE PROFILE AND ONE BIAS, PLUS UNRESOLVED MASS ---

    # I11 describes how the halo population contributes to a large-scale
    # density fluctuation. A halo supplies its profile u(k|M), weighted by
    # its mass fraction and bias; integrating over mass gives I11(k).
    # The default low-mass panels give a sequence of partial integrals.
    # Extrapolate that sequence and add only its residual zero-k completion.
    # For one scale factor, each worker computes two such integrals. SIMD
    # shares their mass weights, but each lane keeps a different k and its
    # complete mass sum. Adding lanes would mix different physical scales.
    # (C lines 546-553.)
    # OpenMP: parallel for collapse(2) over (row, index), schedule(static) (C line 554)
    for row in range(na):
        # Integrate two wavenumbers at this scale factor and write their I11
        # values. SIMD lanes 0/1 own index/next, including their completion terms.
        for index in range(0, nk, 2):
            # Lane 0 owns index, lane 1 owns next. Repeat the last valid profile
            # for an odd nk, then discard that duplicate output below.
            # (C lines 559-564; restrict pointers are plain row references.)
            next = index+1 if index+1 < nk else index
            u0 = profile[row][index]
            u1 = profile[row][next]
            weight = weights[0][row]

            # scalar: one I11 sum for wavenumber j = index (lane 0) or j = next
            # (lane 1), over the nodes above the tail, in increasing mass:
            #   double sum = 0.0;
            #   for (int node=tail_nodes; node<nmass; node++) {
            #     sum = fma(profile[row][j][node], weight[node], sum);
            #   }
            # weight[node] is the cb mass fraction in halos of this mass
            # interval, (dn/dlnM) dlnM M/rho_cb, times their bias. Multiplying
            # by u(k_j|M) gives those halos' share of I11(k_j), the factor that
            # a density leg in a separate halo brings to the two-halo terms.
            # Tail panels are appended to these sums below, before extrapolation
            # and completion. The SIMD loop runs the two scalar loops side by
            # side, one per lane, never adding the lanes.

            # setzero_pd returns [0,0]: lane 0 starts the I11 sum at
            # k[row][index], lane 1 the sum at k[row][next].
            # (C lines 566-582.)
            vsum: v2d = simde.simde_mm_setzero_pd()

            # For each mass, update both k-specific sums with u(k|M)*weight.
            # SIMD shares the scalar weight but keeps the two integrals separate.
            # (C lines 584-600.)
            for node in range(tail_nodes, nmass):
                # set_pd takes the high lane first: lane 0 receives u0[node] =
                # u(k[row][index]|M) and lane 1 receives u1[node] =
                # u(k[row][next]|M), both at this common mass node.
                vu: v2d = simde.simde_mm_set_pd(u1[node], u0[node])

                # set1_pd copies weight[node] = (dn/dlnM)*dlnM*b*M/rho_cb into
                # both lanes: the two wavenumbers see the same halos.
                vw: v2d = simde.simde_mm_set1_pd(weight[node])

                # fmadd: in each lane l, vsum[l] = fma(vu[l], vw[l], vsum[l]),
                # i.e. sum += u(k_l|M)*weight with the product kept exact and the
                # sum rounded once where SIMDe emits a fused instruction (header).
                vsum = simde.simde_mm_fmadd_pd(vu, vw, vsum)

            result = np.zeros(2)

            # storeu writes lane 0 to result[0] and lane 1 to result[1]: the
            # I11 integrals above the tail at k[row][index] and k[row][next]
            # (the complete finite integrals when there is no tail). This stack
            # array needs no 16-byte alignment, only its two valid doubles.
            # (C lines 602-608.)
            simde.simde_mm_storeu_pd(result, vsum)

            # Continue the same two sums through the tail, one four-decade panel
            # at a time, from [1,10^4] down to [10^-40,10^-36] M_sun/h. After
            # each panel, save the running sums: partial[lane][n] is the I11
            # integral down to the lower bound 10^(-4n), the sequence that
            # halo_wynn_cov extrapolates. Each wavenumber keeps its own sequence.
            #
            # scalar: lane = 0 (j = index) or 1 (j = next), continuing sum:
            #   for (int panel=ntail-1; panel>=0; panel--) {
            #     for (int node=panel*tail_nquad;
            #          node<(panel+1)*tail_nquad; node++) {
            #       sum = fma(profile[row][j][node], weight[node], sum);
            #     }
            #     partial[lane][ntail-1-panel] = sum;
            #   }
            #   result[lane] = halo_wynn_cov(partial[lane]);
            # (C lines 610-660.)
            if ntail > 0:
                partial = np.zeros((2, 11))  # one eleven-term sequence per wavenumber (uninitialized in C)

                # Panels run downward in mass, nodes upward inside each panel: the
                # order of the zero-k sums in the completion loop of stage 2.
                for panel in range(ntail-1, -1, -1):
                    for node in range(panel*tail_nquad, (panel+1)*tail_nquad):
                        # set_pd takes the high lane first: lane 0 receives u0[node]
                        # (wavenumber index) and lane 1 u1[node] (wavenumber next) at
                        # this tail mass, the same lane order as above the tail.
                        vu = simde.simde_mm_set_pd(u1[node], u0[node])

                        # set1_pd copies this tail node's I11 weight
                        # (dn/dlnM)*dlnM*b*M/rho_cb into both lanes.
                        vw = simde.simde_mm_set1_pd(weight[node])

                        # fmadd: vsum[l] = fma(vu[l], vw[l], vsum[l]) in each lane,
                        # sum += u*weight, rounded once where SIMDe emits a fused
                        # instruction (file header).
                        vsum = simde.simde_mm_fmadd_pd(vu, vw, vsum)

                    # storeu writes the two running sums, now integrated down to this
                    # panel's lower edge 10^(-40+4*panel), to result[0] (index) and
                    # result[1] (next). No alignment is needed on this stack array.
                    simde.simde_mm_storeu_pd(result, vsum)
                    partial[0, ntail-1-panel] = result[0]
                    partial[1, ntail-1-panel] = result[1]

                # Extrapolate each wavenumber's own sequence to zero lower mass:
                # result[0] = E(k[row][index]) and result[1] = E(k[row][next]).
                result[0] = halo_wynn_cov(partial[0])
                result[1] = halo_wynn_cov(partial[1])

            # Add the unresolved-mass contribution at each physical k only once:
            # I11 = E(k) + completion*u(k|M_min). Slot nmass of each profile row
            # is the M_min completion halo. Lane 1 is written only when next is
            # a genuine wavenumber, which discards an odd nk's duplicated lane.
            # (C lines 662-669.)
            i11[row][index] = result[0]+completion[row]*u0[nmass]
            if index+1 < nk:
                i11[row][next] = result[1]+completion[row]*u1[nmass]

    # --- 4b. FIVE PAIR MOMENTS FROM THE SAME FOUR PROFILE READS ---

    # Several factors of the density field can come from the same halo.
    # Each factor supplies a profile u and a volume M/rho_cb; a moment sums
    # their product over the halo abundance, with bias when required. For a
    # fixed (K,Q), the five moments reuse the same two profiles but combine
    # them in different powers. Compute them together to reuse those reads.
    # Each worker handles two pairs at one scale factor. SIMD lane 0 owns
    # the first pair's mass integrals and lane 1 the second pair's; they
    # remain separate because they describe different covariance entries.
    # An I11-only request has no pairs: avoid starting an empty team.
    # (C lines 675-683.)
    # OpenMP: parallel for collapse(2) over (row, index), schedule(static), if(npair > 0) (C line 684)
    for row in range(na):
        # At this scale factor, compute and store five moments for each pair
        # group. SIMD handles two pairs together without adding their results.
        for index in range(0, npair, 2):
            # Each lane owns one full (K,Q) pair, not one of the two magnitudes.
            # An odd final pair is repeated for safe reads and written only once.
            # (C lines 689-695; restrict pointers are plain row references.)
            next = index+1 if index+1 < npair else index
            uk0 = profile[row][pairs[0, index]]
            uq0 = profile[row][pairs[1, index]]
            uk1 = profile[row][pairs[0, next]]
            uq1 = profile[row][pairs[1, next]]

            # scalar: the five sums of one pair, j = index (lane 0) or j = next
            # (lane 1), over every mass node in increasing mass:
            #   double sum[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
            #   for (int node=0; node<nmass; node++) {
            #     uk = profile[row][pairs[0][j]][node];
            #     uq = profile[row][pairs[1][j]][node];
            #     product = uk*uq;
            #     sum[0] = fma(product, weights[1][row][node], sum[0]);
            #     sum[1] = fma(product, weights[2][row][node], sum[1]);
            #     sum[2] = fma(product*uq, weights[3][row][node], sum[2]);
            #     sum[3] = fma(product*uk, weights[3][row][node], sum[3]);
            #     sum[4] = fma(product*product, weights[4][row][node], sum[4]);
            #   }
            #   moments[role][row][j] = sum[role] for role = 0..4.
            # Each extra profile represents another density factor in one halo.
            # SIMD carries two copies of these five sums, one per pair lane.
            # (C lines 697-713.)
            vsums = [None]*5

            for role in range(5):
                # setzero_pd gives [0,0]: lane 0 starts this moment for pair
                # index, lane 1 the same moment for pair next.
                # (C lines 715-719.)
                vsums[role] = simde.simde_mm_setzero_pd()

            # At each mass, form the needed two-, three- and four-leg profile
            # products and add their weighted contributions to all five moments.
            # Lanes remain separate pairs; dn denotes the weighted abundance
            # (dn/dlnM)*dlnM and V denotes M/rho_cb in the comments below.
            # (C lines 721-725.)
            for node in range(nmass):
                # --- PROFILES AT THIS MASS, WITH PAIRS KEPT IN SEPARATE LANES ---

                # set_pd takes lane 1 first: lane 0 receives uk0[node], the
                # profile u(K|M) of pair index, and lane 1 uk1[node], u(K|M) of
                # pair next.
                # (C lines 728-731.)
                vk: v2d = simde.simde_mm_set_pd(uk1[node], uk0[node])

                # Pack the matching Q-profiles in the same index/next lane order:
                # lane 0 uq0[node] = u(Q|M) of pair index, lane 1 uq1[node] of
                # pair next. set_pd again receives the high-lane value first.
                # (C lines 733-736.)
                vq: v2d = simde.simde_mm_set_pd(uq1[node], uq0[node])

                # mul_pd multiplies matching lanes: product = u(K)*u(Q) for each
                # pair, two legs of one halo (an ordinary rounded product).
                # (C lines 738-740.)
                vproduct: v2d = simde.simde_mm_mul_pd(vk, vq)

                # Append another Q leg: product*u(Q) = u(K)*u(Q)^2 in each lane.
                # (C lines 742-743.)
                vkqq: v2d = simde.simde_mm_mul_pd(vproduct, vq)

                # Append another K leg: product*u(K) = u(K)^2*u(Q) in each lane.
                # (C lines 745-746.)
                vkkq: v2d = simde.simde_mm_mul_pd(vproduct, vk)

                # Square the two-profile product: product*product = u(K)^2*u(Q)^2
                # per pair, the four legs of the one-halo term.
                # (C lines 748-750.)
                vkkqq: v2d = simde.simde_mm_mul_pd(vproduct, vproduct)

                # --- MASS WEIGHTS SHARED BY THE TWO PAIRS ---

                # set1_pd copies weights[1][row][node], the unbiased two-leg
                # weight dn*V^2 of this mass, into both lanes.
                # (C lines 754-756.)
                vw02: v2d = simde.simde_mm_set1_pd(weights[1, row, node])

                # set1_pd copies weights[2][row][node], the biased two-leg weight
                # dn*b*V^2, into both lanes.
                # (C lines 758-760.)
                vw12: v2d = simde.simde_mm_set1_pd(weights[2, row, node])

                # set1_pd copies weights[3][row][node], the biased three-leg
                # weight dn*b*V^3 shared by both I13 roles, into both lanes.
                # (C lines 762-764.)
                vw13: v2d = simde.simde_mm_set1_pd(weights[3, row, node])

                # set1_pd copies weights[4][row][node], the unbiased four-leg
                # weight dn*V^4, into both lanes.
                # (C lines 766-768.)
                vw04: v2d = simde.simde_mm_set1_pd(weights[4, row, node])

                # --- ADD THIS MASS NODE TO EACH OF THE FIVE MOMENTS ---

                # Each fmadd below computes, in each pair lane l,
                # vsums[role][l] = fma(legs[l], weight, vsums[role][l]): the
                # product of the profile legs and the mass weight is kept exact
                # and the running sum is rounded once where SIMDe emits a fused
                # instruction (file header). Mass nodes are added in increasing
                # order.

                # I02(K,Q): vsums[0] = fma(vproduct, vw02, vsums[0]), that is
                # sum += u(K)*u(Q)*dn*V^2, two legs in one unbiased halo.
                # (C lines 779-781.)
                vsums[0] = simde.simde_mm_fmadd_pd(vproduct, vw02, vsums[0])

                # I12(K,Q): vsums[1] = fma(vproduct, vw12, vsums[1]), that is
                # sum += u(K)*u(Q)*dn*b*V^2, two legs in one biased halo.
                # (C lines 783-785.)
                vsums[1] = simde.simde_mm_fmadd_pd(vproduct, vw12, vsums[1])

                # I13(K,Q,Q): vsums[2] = fma(vkqq, vw13, vsums[2]), that is
                # sum += u(K)*u(Q)^2*dn*b*V^3, one K leg and two Q legs.
                # (C lines 787-789.)
                vsums[2] = simde.simde_mm_fmadd_pd(vkqq, vw13, vsums[2])

                # I13(K,K,Q): vsums[3] = fma(vkkq, vw13, vsums[3]), that is
                # sum += u(K)^2*u(Q)*dn*b*V^3, two K legs and one Q leg.
                # (C lines 791-793.)
                vsums[3] = simde.simde_mm_fmadd_pd(vkkq, vw13, vsums[3])

                # I04(K,K,Q,Q): vsums[4] = fma(vkkqq, vw04, vsums[4]), that is
                # sum += u(K)^2*u(Q)^2*dn*V^4, all four legs in one halo.
                # (C lines 795-797.)
                vsums[4] = simde.simde_mm_fmadd_pd(vkkqq, vw04, vsums[4])

            # Store each moment's two pair results, discarding a duplicated
            # second lane when the total number of pairs is odd.
            # (C lines 800-814.)
            for role in range(5):
                result = np.zeros(2)

                # storeu writes lane 0 to result[0], this moment for pair index,
                # and lane 1 to result[1], the same moment for pair next. The
                # stack array needs two valid doubles but no 16-byte alignment.
                simde.simde_mm_storeu_pd(result, vsums[role])

                moments[role][row][index] = result[0]
                if index+1 < npair:
                    moments[role][row][next] = result[1]

    # The caller keeps only i11 and moments; all construction tables end here.
    # (C lines 818-824.)
    # free(profile): nothing in Python
    profile = None
    # free(completion): nothing in Python
    completion = None
    # free(concentration): nothing in Python
    concentration = None
    # free(weights): nothing in Python
    weights = None
    # free(pairs): nothing in Python
    pairs = None
    # free(mass): nothing in Python
    mass = None


def _halo_moments_cov_numba(na, a, nk, k, nmass, tail_nodes, ntail, tail_nquad, npair, mass, mass_min, pairs, i11,
                            moments):
    """Stages 2-4 of halo_moments_cov through its Numba kernels, after stage 1 and the readers' setup: packs the
    readers' tables and per-row coefficients (hb1nu_params_at, fnu_params_at at each a, which do not depend on M),
    runs the kernels, and writes i11 and moments as the plain loops do. Not a C function.
    """
    model = int(structs.like.halo_model[2])
    if (model != halo.CONCENTRATION_BHATTACHARYA_2013
            and model != halo.CONCENTRATION_DUFFY_2008):
        log.log_fatal("like.halo_model[2] = %d not supported", structs.like.halo_model[2])
        raise SystemExit(1)
    hb = np.zeros((na, 11))
    fp = np.zeros((na, 10))
    for row in range(na):
        p = halo.hb1nu_params_at(a[row])
        hb[row] = [p.model, p.ALPHA, p.pa, p.dca, p.BETA, p.GAMMA, p.SMT_A, p.SMT_SA, p.SMT_SAB, p.SMT_BC,
                   p.SMT_INV]
        q = halo.fnu_params_at(a[row])
        fp[row] = [q.model, q.alpha, q.beta, q.gamma, q.phi, q.eta, q.t08_amp, q.t08_q, q.t08_b, q.t08_c]
    sf = cosmo3D.sigma_fields_
    grid = (sf.lnm0, sf.lnm1, sf.dlnm, sf.amin, sf.da, sf.nmass, sf.na)
    weights = np.empty((5, na, nmass))
    concentration = np.empty((na, nmass+1))
    completion = np.empty(na)
    a = np.asarray(a[:na], dtype=np.float64)
    _halo_moments_cov_weights_nb(a, mass, hb, fp, model, np.ascontiguousarray(sf.table[0, halo.HALO_FIELD_CB]),
                                 np.ascontiguousarray(sf.table[1, halo.HALO_FIELD_CB]), *grid, tail_nodes, ntail,
                                 tail_nquad, mass_min, weights, concentration, completion)
    nfw = halo.nfw_
    rho_delta = halo.Delta * structs.cosmology.rho_crit * structs.cosmology.Omega_m
    profile = np.empty((na, nk, nmass+1))
    k2d = np.ascontiguousarray(accel.rows_2d(k, na, nk), dtype=np.float64)
    _halo_moments_cov_profile_nb(k2d, mass, mass_min, concentration, np.ascontiguousarray(nfw.tab), nfw.lim[0],
                                 nfw.inv_spacing, nfw.n_nodes, rho_delta, profile)
    out = np.empty((na, nk))
    _halo_moments_cov_i11_nb(profile, weights, completion, tail_nodes, ntail, tail_nquad, out)
    for row in range(na):
        for index in range(nk):
            i11[row][index] = out[row, index]
    if npair > 0:
        pair_out = np.empty((5, na, npair))
        if npair != nk*(nk+1)//2:
            raise ValueError("the pair moments' kernel takes the upper triangle of the wavenumber pairs")
        _halo_moments_cov_pairs_nb(profile, weights, pair_out)
        for role in range(5):
            for row in range(na):
                moments[role][row][:npair] = pair_out[role, row]


@accel.njit
def _halo_moments_cov_weights_nb(a, mass, hb, fp, model, variance_table, slope_table, lnm0, lnm1, dlnm, amin, da,
                                 tnmass, tna, tail_nodes, ntail, tail_nquad, mass_min, weights, concentration,
                                 completion):
    """Numba kernel of halo_moments_cov's stage 2: the five mass weights and the concentration at each (a, M), then
    the completion weight of each row (with Wynn's extrapolation on the default tail) and the M_min concentration,
    in the plain loops' operations and order; sigma2, hb1nu, fnu, dlognudlogm and conc through their twins.

    Parameters: a [na]; mass [3][nmass]; hb [na][11], fp [na][10], the packed bias and multiplicity coefficients at
        each a; model, like.halo_model[2]; variance_table, slope_table [tna][tnmass], the cb tables of
        cosmo3D.sigma_fields_ (ln(sigma^2/a^2), dln sigma/dlnM) and their grid fields lnm0 ... tna; tail_nodes,
        ntail, tail_nquad, as halo_moments_cov; mass_min; weights [5][na][nmass], concentration [na][nmass+1],
        completion [na], written.
    Returns: nothing.
    """
    na = a.shape[0]
    nmass = mass.shape[1]
    for row in range(na):
        for node in range(nmass):
            m = mass[0, node]
            volume = mass[1, node]
            nu = 1.686/math.sqrt(math.exp(cosmo3D._sigma2_field_read_nb(variance_table, lnm0, lnm1, dlnm, amin, da,
                                                                       tnmass, tna, m, a[row]))*a[row]*a[row])
            bias = halo._hb1nu_core_nb(nu, hb[row])
            number = (mass[2, node]*halo._fnu_core_nb(nu, fp[row])*nu
                      * -cosmo3D._sigma2_field_read_nb(slope_table, lnm0, lnm1, dlnm, amin, da, tnmass, tna, m,
                                                       a[row]))
            volume2 = volume*volume
            weights[0, row, node] = number*bias*volume
            weights[1, row, node] = number*volume2
            weights[2, row, node] = number*bias*volume2
            weights[3, row, node] = weights[2, row, node]*volume
            weights[4, row, node] = weights[1, row, node]*volume2
            concentration[row, node] = halo._conc_nb(model, variance_table, lnm0, lnm1, dlnm, amin, da, tnmass,
                                                     tna, m, a[row])
    for row in range(na):
        resolved = 0.0
        for node in range(tail_nodes, nmass):
            resolved += weights[0, row, node]
        if ntail > 0:
            partial = np.zeros(11)
            for panel in range(ntail-1, -1, -1):
                for node in range(panel*tail_nquad, (panel+1)*tail_nquad):
                    resolved += weights[0, row, node]
                partial[ntail-1-panel] = resolved
            resolved = _halo_wynn_cov_nb(partial)
        completion[row] = 1.0-resolved
        concentration[row, nmass] = halo._conc_nb(model, variance_table, lnm0, lnm1, dlnm, amin, da, tnmass, tna,
                                                  mass_min, a[row])


@accel.njit_parallel
def _halo_moments_cov_profile_nb(k, mass, mass_min, concentration, tab, lim0, inv_spacing, n_nodes, rho_delta,
                                 profile):
    """Numba kernel of halo_moments_cov's stage 3: u(k|M) at every (a, k, M) and at the M_min completion halo (1 at
    k = 0), by the operations of the twin of u_nfw_c (halo._u_nfw_c_nb); the chunks of the plain loop only
    partition the masses, so one pass over them writes the same values. What does not depend on k is formed once:
    the halo radius of each mass, and log(1+c) and the normalization of each (a, mass). The a rows are spread over
    the threads (accel.prange).

    Parameters: k [na][nk]; mass [3][nmass]; mass_min; concentration [na][nmass+1]; tab, lim0, inv_spacing,
        n_nodes, the nfw_ table; rho_delta = Delta*rho_crit*Omega_m; profile [na][nk][nmass+1], written.
    Returns: nothing.
    """
    na = k.shape[0]
    nk = k.shape[1]
    nmass = mass.shape[1]
    radius = np.empty(nmass+1)
    for node in range(nmass+1):
        m = mass[0, node] if node < nmass else mass_min
        radius[node] = math.pow(3./(4.0*math.pi)*(m/rho_delta), 1./3.)
    for row in accel.prange(na):
        ln1c = np.empty(nmass+1)
        norm = np.empty(nmass+1)
        for node in range(nmass+1):
            c = concentration[row, node]
            ln1c[node] = math.log1p(c)
            norm[node] = ln1c[node] - c/(1.0 + c)
        for index in range(nk):
            wavenumber = k[row, index]
            for node in range(nmass+1):
                value = 1.0
                if wavenumber > 0.0:
                    c = concentration[row, node]
                    x = wavenumber * radius[node] / c
                    value = halo._nfw_um_nb(tab, lim0, inv_spacing, n_nodes, c, x, math.log(x),
                                            ln1c[node])/norm[node]
                profile[row, index, node] = value


@accel.njit
def _halo_moments_cov_i11_nb(profile, weights, completion, tail_nodes, ntail, tail_nquad, i11):
    """Numba kernel of halo_moments_cov's stage 4a: each I11 sum (one SIMD lane of the plain loop: fused
    multiply-adds over the nodes above the tail, then the tail panels downward, Wynn's extrapolation of the partial
    sums), plus the completion term.

    Parameters: profile [na][nk][nmass+1]; weights [5][na][nmass]; completion [na]; tail_nodes, ntail, tail_nquad;
        i11 [na][nk], written.
    Returns: nothing.
    """
    na = profile.shape[0]
    nk = profile.shape[1]
    nmass = weights.shape[2]
    for row in range(na):
        weight = weights[0, row]
        for index in range(nk):
            u = profile[row, index]
            total = 0.0
            for node in range(tail_nodes, nmass):
                total = accel.fma(u[node], weight[node], total)
            result = total
            if ntail > 0:
                partial = np.zeros(11)
                for panel in range(ntail-1, -1, -1):
                    for node in range(panel*tail_nquad, (panel+1)*tail_nquad):
                        total = accel.fma(u[node], weight[node], total)
                    partial[ntail-1-panel] = total
                result = _halo_wynn_cov_nb(partial)
            i11[row, index] = result+completion[row]*u[nmass]


@accel.njit_parallel
def _halo_moments_cov_pairs_nb(profile, weights, moments):
    """Numba kernel of halo_moments_cov's stage 4b: the five pair moments of each (K, Q) pair of the upper triangle
    (Q >= K, in halo_moments_cov's order: K by K, Q increasing). Each moment is one SIMD lane of the plain loop: the
    products u(K)u(Q), times u(Q), times u(K), squared, each a rounded product, then a fused multiply-add per moment
    and mass node, in increasing mass. For each a the profile is transposed once to (mass, k), and for one K the
    chains of all Q >= K advance together, mass node by mass node, over contiguous memory. The a rows are spread
    over the threads (accel.prange).

    Parameters: profile [na][nk][nmass+1]; weights [5][na][nmass]; moments [5][na][nk(nk+1)/2], written.
    Returns: nothing.
    """
    na = profile.shape[0]
    nk = profile.shape[1]
    nmass = weights.shape[2]
    for row in accel.prange(na):
        turned = np.empty((nmass, nk))
        for index in range(nk):
            for node in range(nmass):
                turned[node, index] = profile[row, index, node]
        s0 = np.empty(nk)
        s1 = np.empty(nk)
        s2 = np.empty(nk)
        s3 = np.empty(nk)
        s4 = np.empty(nk)
        offset = 0
        for first in range(nk):
            count = nk - first
            for j in range(count):
                s0[j] = 0.0
                s1[j] = 0.0
                s2[j] = 0.0
                s3[j] = 0.0
                s4[j] = 0.0
            for node in range(nmass):
                uk = turned[node, first]
                w1 = weights[1, row, node]
                w2 = weights[2, row, node]
                w3 = weights[3, row, node]
                w4 = weights[4, row, node]
                line = turned[node, first:]
                for j in range(count):
                    uq = line[j]
                    product = uk*uq
                    s0[j] = accel.fma(product, w1, s0[j])
                    s1[j] = accel.fma(product, w2, s1[j])
                    s2[j] = accel.fma(product*uq, w3, s2[j])
                    s3[j] = accel.fma(product*uk, w3, s3[j])
                    s4[j] = accel.fma(product*product, w4, s4[j])
            for j in range(count):
                moments[0, row, offset+j] = s0[j]
                moments[1, row, offset+j] = s1[j]
                moments[2, row, offset+j] = s2[j]
                moments[3, row, offset+j] = s3[j]
                moments[4, row, offset+j] = s4[j]
            offset += count
