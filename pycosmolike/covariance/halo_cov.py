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

from pycosmolike.numerics import accel, gsl, log
from pycosmolike._cosmolike.cosmolike import structs
from pycosmolike.halo import halomodel as halo
from pycosmolike.numerics import basics
from pycosmolike.cosmology import background as cosmo3D
from pycosmolike.kernels.halo import (_halo_moments_cov_i11_nb, _halo_moments_cov_pairs_nb,
                                      _halo_moments_cov_profile_nb, _halo_moments_cov_weights_nb)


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


def halo_wynn_cov(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("halo_wynn_cov: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/halo_cov.py, halo_wynn_cov)")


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

    _halo_moments_cov_numba(na, a, nk, k, nmass, tail_nodes, ntail, tail_nquad, npair, mass, mass_min, pairs,
                            i11, moments)
    return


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


