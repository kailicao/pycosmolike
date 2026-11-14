"""The halo model of galaxy clusters selected in observed richness, the cluster analog of halo.c: the probability that
a halo lands in a richness bin, the comoving number density n_nl(a), the richness-weighted linear bias b_nl(a), and the
one-halo cluster-matter spectrum P1h_nl(k, a), with the serial warm-up of every cluster table.

Translates cosmolike/halo_cluster.h and cosmolike/halo_cluster.c (cocoa-cosmolike-core 3ab49b0). The header holds the
declarations of the public functions and the comment that is their contract (below, as comments); no macros, structs,
or inline code. The OpenMP pragmas are comments, and the loops run in order; GSL goes through `gsl.py`, SIMDe's
intrinsics through `simde.py` (a v4d a 4-element array, a v2d a 2-element array), and CosmoLike's logging through
`log.py`, by the C names.
"""
import math
import numpy as np
from pycosmolike.legacy import gsl, log, simde
from pycosmolike.legacy.cosmolike import basics, cosmo3D, halo, redshift_spline_cluster, structs, structs_cluster
import sys


# ============================================================================
# halo_cluster.h (header lines 1-96): the contract.
# ============================================================================
#
# [SECTION] HALO-MODEL CLUSTER QUANTITIES (the halo.c design)
#
# Built on the Tinker 2010 multiplicity and halo.c's bias hb1nu (M200m,
# Delta = 200 mean), sigma2 (cosmo3D.c), dlognudlogm, conc (Bhattacharya
# 2013) and the NFW profile. The multiplicity amplitude follows
# cluster.hmf_alpha_mode: alpha = 0.368 at every z (DES; default) or
# halo.c's fnu, alpha(a) from int b f dnu = 1. Units: M in Msun/h, k in
# (c/H0)^-1, number densities in (c/H0)^-3, P(k) in (c/H0)^3.
#
# The tables below come out of one deep-unrolled fill over (richness bin,
# a node) with Gauss-Legendre nodes in ln M on [ln cluster.m[RANGE_MIN],
# ln cluster.m[RANGE_MAX]] (halo_nm / high_def_integration ladder). Their
# a-range covers every cluster redshift bin's support; outside it they
# return 0.
# Cache keys: Ntable.random, cosmology.random, cluster.random_model,
# cluster.random_zdist, cluster.random_mor (and cluster.random_selection
# when cluster.selection_model == CLUSTER_SELECTION_Y1).
#
# The header's declarations (header lines 27-90), with their comments:
#
# prob_richness_bin_given_m(lnM, z, nl): probability that a halo of mass M
# at redshift z has observed richness in bin nl, for the lognormal MOR of
# eqs (18)-(19):
#   <ln lambda|M,z> = mor[0] + mor[1] ln(M/M_piv)
#                     + mor[3] ln((1+z)/(1+z_piv))
#   sigma^2 = mor[2]^2 + (exp(<ln lambda>) - 1)/exp(2 <ln lambda>)
#             (the Poisson term only when <ln lambda> > 0)
#   P = [erf(x_max) - erf(x_min)]/2,  x = (ln lambda_edge - <ln lambda>)
#                                        /(sqrt(2) sigma)
# (evaluated with erfc of the tails: accurate where P is tiny)
# Closed form: no table.
#
# ncl_richness(a, nl): comoving number density of clusters in richness bin
# nl (eq 16 inner integrals):  n_nl(a) = int dlnM (dn/dlnM)(M, a) P(nl|M, z(a))
#
# bcl_richness(a, nl): richness-weighted linear bias (eq 21):
#   b_nl(a) = int dlnM (dn/dlnM) P(nl|M) b_h(M, a) S(M, a) / n_nl(a)
# with S = 1, or the Y1 mass-dependent selection bias
# b_s0 (M/M_piv)^b_s1 ((1+z)/(1+z_piv))^b_s2 (cluster.mor_pivot_mass,
# cluster.mor_pivot_1pz) when
# cluster.selection_model == CLUSTER_SELECTION_Y1.
#
# pcm_1h_richness(k, a, nl): one-halo cluster-matter power spectrum of
# richness bin nl (eq 22):
#   P1h_nl(k, a) = int dlnM (dn/dlnM) P(nl|M) (M/rho_m) u_NFW(k|M, a)
#                  / n_nl(a)
# Exact ln k nodes (the halo_nk_step ladder, refined: a richness bin
# selects a narrow mass window, so P1h keeps NFW wiggles in k), house
# spline in ln k, linear in a.
#
# pcm_1h_richness_fill(k, a, n, out): the same spectrum at n points and
# every richness bin in one call:
#   out[nl][q] = pcm_1h_richness(k[q], a[q], nl),  q = 0 .. n-1,
#   nl = 0 .. cluster.richness_nbin - 1
# (out: cluster.richness_nbin rows of length >= n; k, a and the rows of
# out must not overlap). The read of the cluster-lensing Limber integrand:
# the n points are the quadrature nodes of one multipole. A point's place
# on the table is found once and serves every richness bin, four points
# per SIMDe vector; every value is bitwise the scalar pcm_1h_richness
# call at that point. After cluster_warmup, calls from threaded loops
# only read the cached table, as in pcm_1h_richness.
#
# cluster_warmup(): builds the lazily filled cluster tables serially: the
# mass tables of this file (its one-halo table only when cluster lensing
# is in the data vector; the cluster-lensing Limber code warms that table
# itself), then the selection-kernel, n(z) and lensing-efficiency tables
# of redshift_spline_cluster.c. The interface calls it before any
# threaded loop reads a cluster table.


# The C's includes (C lines 1-18): float.h, math.h, omp.h, stdint.h, stdio.h, stdlib.h, GSL's integration and special
# functions, basics.h, cosmo3D.h, halo.h, halo_cluster.h, redshift_spline_cluster.h, structs.h, structs_cluster.h,
# and log.c's log.h.

M_SQRT2 = 1.41421356237309504880  # sqrt(2) (math.h)
M_PI_2 = 1.57079632679489661923   # pi/2 (math.h)


# ---------------------------------------------------------------------------
# Halo-model quantities of galaxy clusters selected in observed richness:
# the cluster analog of halo.c for the DES cluster analyses (model of
# arXiv 2503.13631, equation numbers below; Y1 switches from arXiv
# 2008.10757). Its counterpart in the lighthouse code is cluster_util.c.
#
# Physics. A cluster is a dark-matter halo of mass M (M200m) whose
# observed richness lambda scatters around a mean set by M and z, the
# lognormal mass-observable relation (MOR) of eqs (18)-(19):
#
#   <ln lambda|M, z> = mor[0] + mor[1] ln(M/M_piv)
#                      + mor[3] ln((1 + z)/(1 + z_piv))
#   sigma^2_lnlambda = mor[2]^2 + (e^<ln lambda> - 1)/e^(2 <ln lambda>)
#                      (the Poisson term only when <ln lambda> > 0)
#
# so the probability that the halo lands in richness bin nl,
# [lambda_min, lambda_max), is a difference of two error functions,
# P(nl|M, z). Weighting the halo mass function with it gives the three
# tables of this file:
#
#   (16) n_nl(a)      = int dlnM (dn/dlnM) P(nl|M, z)
#   (21) b_nl(a)      = int dlnM (dn/dlnM) P(nl|M, z) b_h(M, a) / n_nl
#   (22) P1h_nl(k, a) = int dlnM (dn/dlnM) P(nl|M, z) (M/rho_m) u(k|M, a)
#                       / n_nl
#
# with the ingredients of halo.c, used exactly as its mass integrals use
# them (hod_tables, p_gm):
#
#   dn/dlnM = (rho_hmf/M) nu f(nu) dln nu/dln M  mass function (f(nu),
#                                                dlognudlogm)
#   nu      = delta_c/sigma_cb(M,a)              peak height (sigma2)
#   b_h     = hb1nu(nu, a)                       Tinker 2010 halo bias
#   u(k|M)  = truncated NFW, c = conc(M,a)        Bhattacharya 2013
#   rho_m   = rho_crit Omega_m                   total matter: r_200m
#                                                and window M/rho_m
#   rho_hmf = rho_crit (Omega_m - Omega_nu)       cb density: R(M) and
#                                                mass-function amplitude
#
# Counts and halo bias always use cb peak heights. The variance is
# integrated from P_cb(k,a) at each scale factor, because neutrino
# free-streaming makes its evolution mass dependent. Concentration
# uses D_cb(M,a) = sigma_cb(M,a)/sigma_cb(M,1) in its D^1.15 prefactor.
# The M_200m definition and the lensing window still use total rho_m.
#
# and, when cluster.selection_model == CLUSTER_SELECTION_Y1, the Y1
# mass-dependent selection bias (Y1 eqs 1 and F1) inside the bias
# integral:
#
#   b_h -> b_h S,   S = b_s0 (M/M_piv)^b_s1 ((1 + z)/(1 + z_piv))^b_s2
#
# with b_s0, b_s1, b_s2 = cluster.selection[0], [1], [2] and the MOR
# pivots M_piv, 1 + z_piv (Y1 uses the same 5e14 Msun/h and 1.45).
#
# One ingredient departs from halo.c: the amplitude alpha of the Tinker
# 2010 multiplicity f(nu) follows cluster.hmf_alpha_mode
# (structs_cluster.h). The DES analyses fix alpha = 0.368 (1001.3162
# Table 4) at every z: the default, CLUSTER_HMF_ALPHA_FIXED, evaluates a
# private copy of halo.c's f(nu) shape at that amplitude (TINKER 2010
# MULTIPLICITY section). CLUSTER_HMF_ALPHA_NORMALIZED calls halo.c's fnu,
# whose alpha(a) satisfies int b f dnu = 1 (Eq. 7) at every z. The shape
# is the same in both modes, so only n_nl (and the counts) depend on it.
#
# Units (the library's): M in Msun/h, k in (c/H0)^-1, n in (c/H0)^-3,
# P(k) in (c/H0)^3.
#
# Glossary of the file:
#
#   prob_richness_bin_given_m = P(nl|M, z), closed form, no table
#   ncl_richness   = n_nl(a), the comoving number density ("n cluster")
#   bcl_richness   = b_nl(a), the richness-weighted linear bias
#   pcm_1h_richness = P1h_nl(k, a), the one-halo cluster-matter spectrum
#                    ("p" power, "cm" cluster-matter, "1h" one halo)
#   pcm_1h_richness_fill = that read at many (k, a) points and every
#                    richness bin in one call (the Limber nodes of one
#                    multipole), four points per SIMDe vector
#   cluster_tinker_* = a private copy of halo.c's Tinker 2010 f(nu) shape,
#                    at the fixed amplitude 0.368 (CLUSTER_HMF_ALPHA_FIXED)
#   cluster_mass_tables = the fill: one deep-unrolled loop nest over
#                    (richness bin, a node) with the Gauss-Legendre mass
#                    nodes innermost; it fills n_nl, b_nl and the 1-halo
#                    mass weights
#   cluster_p1h_table = P1h on exact ln k nodes from those weights
#   cluster_nfw_*  = a private copy of halo.c's NFW kernel (nfw_um and its
#                    f, G table), verified against halo.c's u_nfw_c
#   cluster_nfw_um4 = that kernel on four mass nodes per SIMDe vector (a
#                    private copy of halo.c's nfw_um4), bitwise the scalar
#                    kernel on each node
#   cluster_warmup = builds every lazy cluster table on one thread
#
# Tables and reads:
#
#   a grid  Ntable.halo_na_lens nodes uniform in a over every cluster
#           bin's support, [1/(1 + max_i zdist_zmax[i]),
#           1/(1 + min_i zdist_zmin[i])]; all three tables return 0
#           outside it
#   n_nl    ln n on the a nodes plus Ntable.halo_spline_pad exact pad
#           nodes beyond each end, read with the house natural cubic
#           spline (spline_coeffs_uniform + Horner)
#   b_nl    b on the same padded nodes, same spline
#   P1h_nl  ln P1h on (a node, exact ln k node); natural cubic spline in
#           ln k (pads beyond each end), linear between a nodes
#
# Cache keys (every table): cosmology.random, Ntable.random,
# cluster.random_model, cluster.random_zdist, cluster.random_mor, and
# cluster.random_selection when the Y1 selection bias is on.
#
# Threading: every table value is one serial sum over its quadrature
# nodes; loops are threaded across table nodes only (collapse over
# (richness bin, a node) or (a node, k node)), so no table depends on the
# thread count. Tables are built lazily on the first read after a key
# changed: that first read must run outside any parallel region, which is
# what cluster_warmup is for.
#
# SIMD: the P1h sums evaluate the NFW kernel on four mass nodes per SIMDe
# vector, and the batch read pcm_1h_richness_fill takes four (k, a)
# points per vector (AVX2 on x86-64, NEON on arm64, from one source).
# Both vector paths perform the scalar path's floating-point operations
# in the scalar order on every element, so their values are bitwise the
# scalar path's. Both optimized and debug builds use these vector loops.
# (C lines 20-139)
# ---------------------------------------------------------------------------


# ============================================================================
# [SECTION] CONSTANTS
# ============================================================================

# halo.c's collapse threshold and halo overdensity (its delta_c and Delta
# macros are private to halo.c). The private copies must hold the same
# values: nu = delta_c/(sigma D) feeds halo.c's fnu, hb1nu and conc, and
# Delta fixes r_Delta = (3M/(4 pi Delta rho_m))^(1/3) of the NFW profile
# (checked against u_nfw_c at every P1h refill). (C lines 147-153)
CLUSTER_DELTA_C = 1.686       # linear collapse threshold
CLUSTER_DELTA_HALO = 200.0    # M200m: 200 x mean density

# Highest scale factor of the tables: halo.c's fnu requires a < 1 (the
# bias_norm convention of halo.c). (C lines 155-157)
CLUSTER_A_TOP = 0.9999999

# Amplitude of the Tinker 2010 multiplicity f(nu) under
# CLUSTER_HMF_ALPHA_FIXED: 1001.3162 Table 4 at Delta = 200 (mean), the
# value of the DES cluster analyses, held at every z. (C lines 159-162)
CLUSTER_TINKER_ALPHA_FIXED = 0.368

# Lowest scale factor of the Tinker 2010 parameter evolution: beyond z = 3
# the paper recommends the z = 3 parameters (text after its Eq. 12), as
# halo.c's fnu does. (C lines 164-167)
CLUSTER_TINKER_A_FLOOR = 0.25

# Floor on the richness-bin density n_nl in (c/H0)^-3: 1e-10 clusters per
# Hubble volume (c/H0)^3 = 2.7e10 (Mpc/h)^3, i.e. no cluster in any
# survey. The ratios b_nl and P1h_nl divide by max(n_nl, floor), so a bin
# that empties (an extreme MOR draw, or an erf tail beyond double
# precision) gives b_nl, P1h_nl -> 0 smoothly instead of 0/0; n_nl itself
# reads back as the floor there. (C lines 169-175)
CLUSTER_N_FLOOR = 1.0e-10

# A mass node whose 1-halo weight is below this fraction of the weight
# sum of its row, in every richness bin, is left out of the P1h kernel
# sums (the light halos far below the richness cut). u <= 1 for every
# node and P1h stays above ~1e-6 of its k -> 0 value over the whole
# table, so a skipped node's share of any tabulated value is below 1e-13.
# (C lines 177-182)
CLUSTER_1H_SKIP = 1.0e-20

# P1h ln k sampling: the p_gm coarse step (Ntable.halo_nk_step ladder) on
# the p_gm dense ln k grid, made CLUSTER_K_REFINE times denser. A richness
# bin selects a narrow mass window, so the mass integral does not wash out
# the ringing of the truncated NFW transform in k the way the broad HOD
# window of p_gm does: ln P1h keeps wiggles of period ~2 pi/(k r_Delta) in
# ln k at k ~ 1-30 h/Mpc, which the p_gm step does not resolve.
# (C lines 184-190)
CLUSTER_K_REFINE = 4

# NFW f, G table of the private kernel: the halo.c values (NFW_TMIN,
# NFW_TASY), which the check against u_nfw_c requires. (C lines 192-195)
CLUSTER_NFW_TMIN = 1e-10  # reads clamp below
CLUSTER_NFW_TASY = 50.0   # asymptotic series above


# ============================================================================
# [SECTION] MASS-OBSERVABLE RELATION
# ============================================================================
#
# P(nl|M, z) = int_{lambda_min}^{lambda_max} dlambda
#              LogNormal(lambda; <ln lambda|M, z>, sigma_lnlambda)
#            = [erf(x_max) - erf(x_min)]/2,
#   x = (ln lambda_edge - <ln lambda>)/(sqrt(2) sigma_lnlambda)
#
# sigma does not depend on the observed lambda (only on the mean), so the
# integral over lambda is exact in closed form: no table, no quadrature.
# <ln lambda> splits into a mass part and a redshift part (only mor[3]
# carries z), which the fill hoists to the mass-node and a-node levels.
# (C lines 199-211)


# the mass part of <ln lambda|M, z>: mor[0] + mor[1] ln(M/M_piv)
def mor_mean_mass_part(lnM: float) -> float:
    """The mass part of the mean log-richness, mor[0] + mor[1] ln(M/M_piv).

    Translates: cosmolike/halo_cluster.c#mor_mean_mass_part (3ab49b0)

    lnM: ln(M/(Msun/h)). Returns mor[0] + mor[1] (ln M - ln M_piv).
    """
    # (C lines 215-220.)
    return structs_cluster.cluster.mor[0] + \
        structs_cluster.cluster.mor[1]*(lnM - math.log(structs_cluster.cluster.mor_pivot_mass))


# the redshift part of <ln lambda|M, z>: mor[3] ln((1 + z)/(1 + z_piv))
def mor_mean_redshift_part(z: float) -> float:
    """The redshift part of the mean log-richness, mor[3] ln((1 + z)/(1 + z_piv)).

    Translates: cosmolike/halo_cluster.c#mor_mean_redshift_part (3ab49b0)

    z: redshift. Returns mor[3] ln((1 + z)/(1 + z_piv)).
    """
    # (C lines 224-229.)
    return structs_cluster.cluster.mor[3]*math.log((1.0 + z)/structs_cluster.cluster.mor_pivot_1pz)


# 1/(sqrt(2) sigma_lnlambda) of eq (18) at mean mu = <ln lambda>: the
# factor that turns ln lambda - mu into an erf argument. The Poisson term
# is written e^-mu (1 - e^-mu), the same (e^mu - 1)/e^(2 mu) without
# overflow at large mu or cancellation at small mu.
def mor_inv_sqrt2_sigma(mu: float) -> float:
    """1/(sqrt(2) sigma_lnlambda) at mean log-richness mu, the intrinsic scatter plus the Poisson term when mu > 0.

    Translates: cosmolike/halo_cluster.c#mor_inv_sqrt2_sigma (3ab49b0)

    mu: <ln lambda|M, z>. Returns 1/(sqrt(2) sigma_lnlambda).
    """
    # The intrinsic scatter (C lines 240-242).
    sigma_int = structs_cluster.cluster.mor[2]

    variance = sigma_int*sigma_int

    # The Poisson term, only when mu > 0 (C lines 243-246).
    if mu > 0.0:
        e_minus_mu = math.exp(-mu)
        variance += e_minus_mu*(-math.expm1(-mu))  # (e^mu - 1)/e^(2 mu)

    # (C line 248.)
    return 1.0/(M_SQRT2*math.sqrt(variance))


# [erf(x_max) - erf(x_min)]/2, x_min <= x_max, without cancellation: when
# both edges sit on the same side of the mean the difference is taken
# between the two complementary tails (erfc), which keeps full relative
# precision down to probabilities of 1e-300 (the far tail of a richness
# bin); when the mean lies inside the bin both erf terms have opposite
# signs and add.
def richness_bin_probability(x_min: float, x_max: float) -> float:
    """[erf(x_max) - erf(x_min)]/2, from the upper or lower tails when both edges sit on one side of the mean.

    Translates: cosmolike/halo_cluster.c#richness_bin_probability (3ab49b0)

    x_min: (ln lambda_min - mu)/(sqrt(2) sigma); x_max: (ln lambda_max - mu)/(sqrt(2) sigma).
    Returns the probability of the bin.
    """
    # (C lines 263-274.)
    if x_min >= 0.0:
        # bin above the mean: difference of upper tails
        return 0.5*(math.erfc(x_min) - math.erfc(x_max))
    elif x_max <= 0.0:
        # bin below the mean: difference of lower tails
        return 0.5*(math.erfc(-x_max) - math.erfc(-x_min))
    else:
        # mean inside the bin: erf(x_max) > 0 > erf(x_min)
        return 0.5*(math.erf(x_max) - math.erf(x_min))


# Aborts unless the MOR model and its parameters make sigma > 0 and every
# richness bin a valid interval.
def mor_check() -> None:
    """Stops unless the MOR is log-normal, sigma_int > 0, both pivots are positive, and every richness bin is a valid
    interval.

    Translates: cosmolike/halo_cluster.c#mor_check (3ab49b0)

    No parameters; returns nothing.
    """
    # The model (C lines 282-285).
    if structs_cluster.cluster.mor_model != structs_cluster.CLUSTER_MOR_LOGNORMAL:
        log.log_fatal("cluster.mor_model = %d not supported", structs_cluster.cluster.mor_model)
        raise SystemExit(1)

    # The scatter (C lines 286-290).
    if not (structs_cluster.cluster.mor[2] > 0.0):
        log.log_fatal("MOR scatter sigma_int = cluster.mor[2] = %g must be > 0",
                      structs_cluster.cluster.mor[2])
        raise SystemExit(1)

    # The pivots (C lines 291-295).
    if not (structs_cluster.cluster.mor_pivot_mass > 0.0) or not (structs_cluster.cluster.mor_pivot_1pz > 0.0):
        log.log_fatal("MOR pivots M_piv = %g, 1 + z_piv = %g must be > 0",
                      structs_cluster.cluster.mor_pivot_mass, structs_cluster.cluster.mor_pivot_1pz)
        raise SystemExit(1)

    # The richness bins (C lines 296-303).
    for nl in range(structs_cluster.cluster.richness_nbin):
        if (not (structs_cluster.cluster.richness[structs.RANGE_MIN, nl] > 0.0)
                or not (structs_cluster.cluster.richness[structs.RANGE_MAX, nl]
                        > structs_cluster.cluster.richness[structs.RANGE_MIN, nl])):
            log.log_fatal("richness bin %d = [%g, %g) is not a valid interval", nl,
                          structs_cluster.cluster.richness[structs.RANGE_MIN, nl],
                          structs_cluster.cluster.richness[structs.RANGE_MAX, nl])
            raise SystemExit(1)


# ---------------------------------------------------------------------------
# P(nl|M, z) of the section header. The fill evaluates the same helpers
# in the same order, so this function and the tables agree bitwise at the
# table's own (ln M, z) nodes.
# (C lines 307-319)
# ---------------------------------------------------------------------------
def prob_richness_bin_given_m(lnM: float, z: float, nl: int) -> float:
    """The probability P(nl|M, z) that a halo of mass M at redshift z has its observed richness in bin nl, in closed
    form (the lognormal MOR of eqs 18-19).

    Translates: cosmolike/halo_cluster.c#prob_richness_bin_given_m (3ab49b0)

    Parameters:
      lnM - ln of the halo mass in Msun/h (M200m)
      z   - redshift
      nl  - richness bin, 0 <= nl < cluster.richness_nbin (aborts otherwise)

    Returns:
      the probability, in [0, 1]
    """
    # Range check and the MOR check (C lines 326-330).
    if nl < 0 or nl > structs_cluster.cluster.richness_nbin - 1:
        log.log_fatal("error in selecting richness bin nl = %d", nl)
        raise SystemExit(1)
    mor_check()

    # <ln lambda|M, z> and the erf scale 1/(sqrt 2 sigma) at that mean
    # (C lines 332-334)
    mu = mor_mean_mass_part(lnM) + mor_mean_redshift_part(z)
    inv_sqrt2_sigma = mor_inv_sqrt2_sigma(mu)

    # erf arguments at the two edges of the bin (C lines 336-338)
    x_min = (math.log(structs_cluster.cluster.richness[structs.RANGE_MIN, nl]) - mu)*inv_sqrt2_sigma
    x_max = (math.log(structs_cluster.cluster.richness[structs.RANGE_MAX, nl]) - mu)*inv_sqrt2_sigma

    # (C line 340.)
    return richness_bin_probability(x_min, x_max)


# ============================================================================
# [SECTION] TINKER 2010 MULTIPLICITY AT FIXED AMPLITUDE (private copy of
#           halo.c's fnu_shape and fnu_core)
# ============================================================================
#
# The halo multiplicity of Tinker et al. 2010 (1001.3162 Eq. 8), the mass
# function per unit peak height nu (full derivation: halo.c, fnu header):
#
#   f(nu) = alpha [1 + (beta nu)^(-2 phi)] nu^(2 eta) exp(-gamma nu^2/2)
#
# with the Table 4 parameters at Delta = 200 (mean) evolved by Eqs. 9-12,
# 1 + z = 1/aa, aa = max(a, 0.25) (the fit is frozen at z = 3):
#
#   beta  = 0.589 aa^-0.20,  gamma = 0.864 aa^0.01,
#   phi   = -0.729 aa^0.08,  eta   = -0.243 aa^-0.27
#
# halo.c's fnu takes alpha(a) from the peak-background relation
# int b f dnu = 1 (Eq. 7): 0.3684 at z = 0, falling with z. The DES
# cluster analyses hold alpha = 0.368, the Table 4 value, at every z
# (CLUSTER_HMF_ALPHA_FIXED), and halo.c keeps its shape functions static,
# so this file holds a copy of them at that fixed amplitude. The
# parameters depend on a only: the fill evaluates them once per a row.
# cluster_tinker_check verifies the copy against halo.c's fnu at every
# refill of the mass tables.
# (C lines 345-368)


# Tinker 2010 parameters at one a (the four shape parameters and alpha)
class cluster_tinker_params:
    """The Tinker 2010 parameters at one scale factor (C lines 370-377, a typedef struct)."""

    def __init__(self) -> None:
        self.alpha: float = 0.0  # amplitude: CLUSTER_TINKER_ALPHA_FIXED
        self.beta: float = 0.0   # the four shape parameters, Eqs. 9-12 + Table 4 of
        self.gamma: float = 0.0  #   1001.3162 at Delta = 200
        self.phi: float = 0.0
        self.eta: float = 0.0


# Eqs. 9-12 + Table 4 at aa = max(a, 0.25), alpha = 0.368
def cluster_tinker_params_fixed(a: float) -> cluster_tinker_params:
    """The Tinker 2010 parameters at a, with a floored at 0.25 (z = 3) and the amplitude fixed at 0.368.

    Translates: cosmolike/halo_cluster.c#cluster_tinker_params_fixed (3ab49b0)

    a: scale factor, 0 < a < 1. Returns the cluster_tinker_params (by value in C).
    """
    # (C lines 385-393.)
    aa = max(CLUSTER_TINKER_A_FLOOR, a)  # fmax

    p = cluster_tinker_params()
    p.alpha = CLUSTER_TINKER_ALPHA_FIXED
    p.beta = 0.589*math.pow(aa, -0.2)    # Eq. 9:  beta_0  (1+z)^0.20
    p.gamma = 0.864*math.pow(aa, 0.01)   # Eq. 12: gamma_0 (1+z)^-0.01
    p.phi = -0.729*math.pow(aa, .08)     # Eq. 10: phi_0   (1+z)^-0.08
    p.eta = -0.243*math.pow(aa, -0.27)   # Eq. 11: eta_0   (1+z)^0.27
    return p


# Eq. 8 itself, in halo.c's operation order (fnu_core)
def cluster_tinker_fnu(nu: float, p: cluster_tinker_params) -> float:
    """The Tinker 2010 multiplicity f(nu) (1001.3162 Eq. 8) from the parameters p, in halo.c's order of operations.

    Translates: cosmolike/halo_cluster.c#cluster_tinker_fnu (3ab49b0)

    nu: peak height delta_c/(sigma D); p: from cluster_tinker_params_fixed (a pointer in C). Returns f(nu).
    """
    # (C lines 403-404.)
    return p.alpha*(1. + math.pow(p.beta*nu, -2*p.phi))*math.pow(nu, 2*p.eta) * \
        math.exp(-p.gamma*nu*nu/2.)


# The private shape against halo.c's fnu at two scale factors (one inside
# the fit range, one below its z = 3 floor) and four peak heights: the
# ratio fnu/cluster_tinker_fnu = alpha(a)/0.368 must not depend on nu.
# Aborts on a mismatch (halo.c's Tinker parameters changed). Builds
# halo.c's lazy tinker_alpha table: call it serially.
def cluster_tinker_check() -> None:
    """Stops unless like.halo_model[0] is Tinker 2010 and the private shape equals halo.c's fnu up to a constant in nu
    (at a = 0.7 and 0.2, four nu, tolerance 1e-12).

    Translates: cosmolike/halo_cluster.c#cluster_tinker_check (3ab49b0)

    No parameters; returns nothing.
    """
    # The test points (C lines 415-417).
    TEST_A = np.array([0.7, 0.2])
    TEST_NU = np.array([0.3, 1.0, 2.5, 5.0])
    TOLERANCE = 1.0e-12  # a few roundings of the product

    # The mass-function option (C lines 419-423).
    if structs.like.halo_model[0] != halo.HMF_TINKER_2010:
        log.log_fatal("like.halo_model[0] = %d: the cluster mass function is "
                      "Tinker 2010 only (HMF_TINKER_2010)", structs.like.halo_model[0])
        raise SystemExit(1)

    # The ratio at each nu against the one at nu = 0.3 (C lines 425-442).
    for i in range(2):
        p = cluster_tinker_params_fixed(TEST_A[i])
        ratio0 = halo.fnu(TEST_NU[0], TEST_A[i]) / \
            cluster_tinker_fnu(TEST_NU[0], p)

        for j in range(1, 4):
            ratio = halo.fnu(TEST_NU[j], TEST_A[i]) / \
                cluster_tinker_fnu(TEST_NU[j], p)

            if not (abs(ratio/ratio0 - 1.0) < TOLERANCE):  # fabs
                log.log_fatal("private Tinker 2010 shape differs from halo.c fnu at "
                              "a = %g, nu = %g (ratio %.17g vs %.17g at nu = %g): "
                              "resync halo_cluster.c with halo.c", TEST_A[i],
                              TEST_NU[j], ratio, ratio0, TEST_NU[0])
                raise SystemExit(1)


# ============================================================================
# [SECTION] NFW KERNEL (private copy of halo.c's nfw_um)
# ============================================================================
#
# u(k|M) of the NFW profile truncated at r_Delta (astro-ph/0206508
# Eq. 81), written with the smooth auxiliary functions f, g of Abramowitz
# & Stegun 5.2.6-5.2.7 (the full derivation: halo.c, u_nfw_c header):
#
#   u m(c) = [g(x) - g(xu)] + 2 g(xu) sin^2(c x/2) + [f(xu) - 1/xu] sin(c x)
#   x = k r_s,  xu = (1 + c) x,  m(c) = ln(1 + c) - c/(1 + c)
#
# halo.c keeps its kernel (nfw_um) and its f, G table static, and its
# exported u_nfw_c recomputes r_Delta, ln(1 + c) and ln x on every call.
# The P1h sums call the kernel once per (a node, k node, mass node), so
# this file holds a copy of the table and of the scalar kernel with the
# per-node factors hoisted out; cluster_nfw_check verifies the copy
# against u_nfw_c at every P1h refill.
#
#   tab[0][i] = f(t_i),  tab[1][i] = G(t_i) = g(t_i) + ln t_i,
#   ln t_i uniform on [ln CLUSTER_NFW_TMIN, ln CLUSTER_NFW_TASY],
#   Ntable.halo_nfw_n nodes, read linearly in ln t; the asymptotic series
#   above CLUSTER_NFW_TASY.
# (C lines 447-468)

class cluster_nfw_struct:
    """The anonymous static struct of the cluster_nfw_ table (C lines 470-476); the C's `= {0}` is the zero fields."""

    def __init__(self) -> None:
        self.cache: int = 0                 # Ntable.random of the table (uint64_t)
        self.n_nodes: int = 0               # number of ln t nodes
        self.lim: np.ndarray = np.zeros(3)  # ln t axis: first, last, spacing
        self.inv_spacing: float = 0.0       # 1/spacing
        self.tab = None                     # [2][n_nodes] f(t), G(t) = g(t) + ln t


cluster_nfw_ = cluster_nfw_struct()


# Builds cluster_nfw_ (first call, or Ntable.random changed); runs a
# threaded loop, so it must be called outside any parallel region.
def cluster_nfw_table() -> None:
    """Fills the private cluster_nfw_ table, f(t) and G(t) = g(t) + ln t from GSL's Si and Ci on a uniform ln t grid;
    rebuilt when Ntable.random changes.

    Translates: cosmolike/halo_cluster.c#cluster_nfw_table (3ab49b0)

    No parameters; returns nothing.
    """
    # (C lines 483-486.)
    if cluster_nfw_.tab is None or basics.fdiff2(cluster_nfw_.cache, structs.Ntable.random):
        if cluster_nfw_.tab is not None:
            # free(cluster_nfw_.tab): nothing in Python
            cluster_nfw_.tab = None

        # --- 1. AXIS SETUP --- (C lines 488-494)
        n_nodes = structs.Ntable.halo_nfw_n
        tab = basics.malloc2d(2, n_nodes)
        lim = cluster_nfw_.lim
        lim[0] = math.log(CLUSTER_NFW_TMIN)
        lim[1] = math.log(CLUSTER_NFW_TASY)
        lim[2] = (lim[1] - lim[0])/(float(n_nodes) - 1.0)

        # --- 2. TABLE FILL --- (C lines 496-509)
        # PHYSICAL DERIVATION & LOGIC FLOW
        #   1. node: ln t_i = lim[0] + i lim[2],   t_i = exp(ln t_i)
        #   2. f(t) =  Ci(t) sin t + (pi/2 - Si(t)) cos t
        #   3. G(t) = -Ci(t) cos t + (pi/2 - Si(t)) sin t + ln t = g(t) + ln t
        # OpenMP: parallel for over i, schedule(static) (C line 501)
        for i in range(n_nodes):
            lnt = lim[0] + i*lim[2]
            t = math.exp(lnt)
            si = gsl.gsl_sf_Si(t)
            ci = gsl.gsl_sf_Ci(t)
            tab[0, i] = ci*math.sin(t) + (M_PI_2 - si)*math.cos(t)         # f(t)
            tab[1, i] = -ci*math.cos(t) + (M_PI_2 - si)*math.sin(t) + lnt  # G(t)

        # --- 3. PUBLISH --- (C lines 511-515)
        cluster_nfw_.n_nodes = n_nodes
        cluster_nfw_.inv_spacing = 1.0/lim[2]
        cluster_nfw_.tab = tab
        cluster_nfw_.cache = structs.Ntable.random


# Position of ln t on the table: node index i and the fraction frac of
# the interval [i, i + 1]; clamped below CLUSTER_NFW_TMIN and onto the
# last interval.
def cluster_nfw_pos(lnt: float, frac: float) -> tuple:
    """The node index and interval fraction of ln t on the cluster_nfw_ grid, clamped below CLUSTER_NFW_TMIN and onto
    the last interval.

    Translates: cosmolike/halo_cluster.c#cluster_nfw_pos (3ab49b0)

    lnt: ln t; frac: output, the fraction of the interval [i, i + 1] (any value in).
    Returns (i, frac).
    """
    # (C lines 528-537.)
    lnt_min = cluster_nfw_.lim[0]
    pos = (max(lnt, lnt_min) - lnt_min)*cluster_nfw_.inv_spacing  # fmax

    i = int(pos)
    if i > cluster_nfw_.n_nodes - 2:
        i = cluster_nfw_.n_nodes - 2

    frac = pos - i
    return i, frac


# u m(c) of the section header for one halo at one k: f(xu), G(x), G(xu)
# read from the table up to CLUSTER_NFW_TASY, the asymptotic series
# (A&S 5.2.34-35, nested; 2, 12, 30, 56 and 6, 20, 42, 72 are the ratios
# of consecutive coefficients) above it. The caller passes ln x and
# ln(1 + c) (the table axis is ln t) and divides by m(c).
def cluster_nfw_um(c: float, x: float, lnx: float, ln1c: float) -> float:
    """u m(c) of the NFW transform for one halo at one k, from linear reads of the cluster_nfw_ table or the
    asymptotic series above CLUSTER_NFW_TASY.

    Translates: cosmolike/halo_cluster.c#cluster_nfw_um (3ab49b0)

    c: concentration r_Delta/r_s; x: k r_s; lnx: ln x; ln1c: ln(1 + c). Returns u m(c) (the caller divides by m(c)).
    """
    # The table rows and xu (C lines 553-556).
    tab_f = cluster_nfw_.tab[0]  # f(t)
    tab_G = cluster_nfw_.tab[1]  # G(t) = g(t) + ln t
    lnxu = lnx + ln1c  # ln xu, xu = (1 + c) x
    xu = (1.0 + c)*x

    # f(xu), G(x), G(xu): the table up to CLUSTER_NFW_TASY, the series
    # above (C lines 558-580). The C's comments say the compiler fuses the
    # a*b + c reads into multiply-adds; the Python rounds twice, so the
    # two may differ in the last bit.
    fu = Gx = Gu = 0.0  # double fu, Gx, Gu (uninitialized in C)
    if xu <= CLUSTER_NFW_TASY:
        frac_u = frac_x = 0.0  # double frac_u, frac_x
        iu, frac_u = cluster_nfw_pos(lnxu, frac_u)
        ix, frac_x = cluster_nfw_pos(lnx, frac_x)
        Gu = frac_u*(tab_G[iu + 1] - tab_G[iu]) + tab_G[iu]
        fu = frac_u*(tab_f[iu + 1] - tab_f[iu]) + tab_f[iu]
        Gx = frac_x*(tab_G[ix + 1] - tab_G[ix]) + tab_G[ix]
    else:
        v = 1.0/(xu*xu)  # series variable 1/xu^2
        fu = (1.0 - 2.0*v*(1.0 - 12.0*v*(1.0 - 30.0*v*(1.0 - 56.0*v))))/xu
        Gu = v*(1.0 - 6.0*v*(1.0 - 20.0*v*(1.0 - 42.0*v*(1.0 - 72.0*v)))) + lnxu
        if x <= CLUSTER_NFW_TASY:
            frac_x = 0.0  # double frac_x
            ix, frac_x = cluster_nfw_pos(lnx, frac_x)
            Gx = frac_x*(tab_G[ix + 1] - tab_G[ix]) + tab_G[ix]
        else:
            w = 1.0/(x*x)  # series variable 1/x^2
            Gx = w*(1.0 - 6.0*w*(1.0 - 20.0*w*(1.0 - 42.0*w*(1.0 - 72.0*w)))) + lnx

    # u m(c) = [g(x) - g(xu)] + 2 g(xu) sin^2(c x/2) + [f(xu) - 1/xu] sin(c x),
    # with g(x) - g(xu) = Gx - Gu + ln(1 + c) (C lines 582-586)
    gu = Gu - lnxu                # g(xu)
    sin_half = math.sin(0.5*c*x)  # sin(c x/2)
    return (Gx - Gu + ln1c) + 2.0*gu*sin_half*sin_half + (fu - 1.0/xu)*math.sin(c*x)


# ============================================================================
# [SECTION] SIMDe PATH OF THE NFW KERNEL (private copy of halo.c's nfw_um4)
# ============================================================================
#
# cluster_nfw_um on four mass nodes at once, for the P1h sums of
# cluster_p1h_table (pass B): cluster_nfw_um4 is cluster_nfw_um with each
# of its four arguments carrying four nodes, and each lane of its result
# bitwise the scalar cluster_nfw_um of that node. halo.c keeps its vector
# kernel (nfw_um4 and its helpers) static, as it keeps the scalar one, so
# this file holds a copy of them that reads the private table cluster_nfw_.
# The operations are halo.c's, statement for statement; its headers carry
# the long form of every explanation below.
#
# SIMDe (simde/x86/avx2.h and fma.h) gives AVX2 on x86-64 and NEON on
# arm64 from one source. basics.h supplies it in both optimized and
# debug builds. Scalar calls handle individual nodes and vector tails.
#
# A v4d holds four doubles side by side, its "lanes" 0, 1, 2, 3 (one AVX2
# register on x86-64, two NEON registers on arm64); a v2d holds two: one
# half of a v4d, lanes 0,1 (the low half) or lanes 2,3 (the high half).
# Vector variables carry a v prefix. One simde_mm256_* call applies the
# same operation to all four lanes, so a v4d line does what the scalar
# line quoted above it does for one node, four nodes at a time.
#
# The helpers, in reading order:
#
#   cluster_fmadd4, cluster_fnmadd4 - a*b + c and c - a*b with one rounding
#   cluster_nfw_pos4         - position (node index, fraction) of ln t on
#                              the table grid
#   cluster_nfw_read4        - the linear table read at that position
#   cluster_nfw_sin4         - libm sin on each lane
#   cluster_nfw_series_step4 - one bracket of the asymptotic series
#   cluster_nfw_G_asym4      - the asymptotic series of G(t)
#   cluster_nfw_um4          - the kernel itself
#
# Why each lane is bitwise the scalar path, under the strict IEEE flags of
# the default build (-frounding-math -ftrapping-math): a fused
# multiply-add exactly where the compiler fuses the scalar a*b + c,
# sign-bit masks instead of floating-point compares (the strict flags
# split a vector compare into scalar compares per lane), table indices
# truncated and clamped in double, libm sin on every lane, and every
# helper always inlined (on arm64 a v4d is a union of two NEON registers
# and a real call would pass it through memory).
# (C lines 590-632)
v4d = np.ndarray  # typedef simde__m256d v4d: 4 doubles (C line 633)
v2d = np.ndarray  # typedef simde__m128d v2d: 2 doubles, one half of a v4d (C line 634)


# ---------------------------------------------------------------------------
# cluster_fmadd4: a*b + c on four lanes with one rounding.
#
# A fused multiply-add keeps the product a*b exact and rounds only the
# final sum; a separate multiply and add rounds twice, and the two results
# can differ in the last bit. The compiler fuses the scalar path's
# a*b + c (cluster_nfw_um, the spline reads), so the vector path must fuse
# the same products at the same places to stay bitwise equal to it.
#
# With native x86 FMA, simde_mm256_fmadd_pd is one AVX2 instruction.
# Without it (arm64) SIMDe writes that call as a multiply and then an
# add, two roundings, while the two-lane simde_mm_fmadd_pd is a real
# fused NEON instruction: the v4d is split into its two v2d halves, each
# half is fused, and the halves are joined again. Lane l of the result is
# a[l]*b[l] + c[l] either way.
# (C lines 637-652)
# ---------------------------------------------------------------------------
def cluster_fmadd4(va: v4d, vb: v4d, vc: v4d) -> v4d:
    """a*b + c on four lanes with one rounding.

    Translates: cosmolike/halo_cluster.c#cluster_fmadd4 (3ab49b0)

    va: a on four lanes; vb: b on four lanes; vc: c on four lanes. Returns a*b + c on each lane.
    """
    # The build's branch (C lines 659-684): #ifdef SIMDE_X86_FMA_NATIVE.
    if simde.SIMDE_X86_FMA_NATIVE:
        # a*b + c on all four lanes, one fused instruction
        return simde.simde_mm256_fmadd_pd(va, vb, vc)
    else:
        # the low half of each input (castpd256_pd128 keeps the lower two
        # doubles; it moves no data)
        va_low = simde.simde_mm256_castpd256_pd128(va)  # a, lanes 0,1
        vb_low = simde.simde_mm256_castpd256_pd128(vb)  # b, lanes 0,1
        vc_low = simde.simde_mm256_castpd256_pd128(vc)  # c, lanes 0,1

        # the high half of each input (extractf128_pd(v, 1) takes the upper
        # two doubles)
        va_high = simde.simde_mm256_extractf128_pd(va, 1)  # a, lanes 2,3
        vb_high = simde.simde_mm256_extractf128_pd(vb, 1)  # b, lanes 2,3
        vc_high = simde.simde_mm256_extractf128_pd(vc, 1)  # c, lanes 2,3

        # a*b + c fused on lanes 0,1
        vlow = simde.simde_mm_fmadd_pd(va_low, vb_low, vc_low)

        # a*b + c fused on lanes 2,3
        vhigh = simde.simde_mm_fmadd_pd(va_high, vb_high, vc_high)

        # join the halves: set_m128d(high, low) puts vlow in lanes 0,1 and
        # vhigh in lanes 2,3
        return simde.simde_mm256_set_m128d(vhigh, vlow)


# ---------------------------------------------------------------------------
# cluster_fnmadd4: c - a*b on four lanes with one rounding (cluster_fmadd4
# with the product negated). The asymptotic series of cluster_nfw_um is a
# chain of 1 - k v (...) steps that the compiler fuses this way in the
# scalar path.
# (C lines 688-693)
# ---------------------------------------------------------------------------
def cluster_fnmadd4(va: v4d, vb: v4d, vc: v4d) -> v4d:
    """c - a*b on four lanes with one rounding.

    Translates: cosmolike/halo_cluster.c#cluster_fnmadd4 (3ab49b0)

    va: a on four lanes; vb: b on four lanes; vc: c on four lanes. Returns c - a*b on each lane.
    """
    # The build's branch (C lines 700-722): #ifdef SIMDE_X86_FMA_NATIVE.
    if simde.SIMDE_X86_FMA_NATIVE:
        # c - a*b on all four lanes, one fused instruction
        return simde.simde_mm256_fnmadd_pd(va, vb, vc)
    else:
        # the low half of each input, as in cluster_fmadd4
        va_low = simde.simde_mm256_castpd256_pd128(va)  # a, lanes 0,1
        vb_low = simde.simde_mm256_castpd256_pd128(vb)  # b, lanes 0,1
        vc_low = simde.simde_mm256_castpd256_pd128(vc)  # c, lanes 0,1

        # the high half of each input
        va_high = simde.simde_mm256_extractf128_pd(va, 1)  # a, lanes 2,3
        vb_high = simde.simde_mm256_extractf128_pd(vb, 1)  # b, lanes 2,3
        vc_high = simde.simde_mm256_extractf128_pd(vc, 1)  # c, lanes 2,3

        # c - a*b fused on lanes 0,1
        vlow = simde.simde_mm_fnmadd_pd(va_low, vb_low, vc_low)

        # c - a*b fused on lanes 2,3
        vhigh = simde.simde_mm_fnmadd_pd(va_high, vb_high, vc_high)

        # join the halves: vlow in lanes 0,1, vhigh in lanes 2,3
        return simde.simde_mm256_set_m128d(vhigh, vlow)


# ---------------------------------------------------------------------------
# cluster_nfw_pos4: cluster_nfw_pos on four lanes, the position of ln t on
# the cluster_nfw_ grid for four values of t at once:
#
#   pos  = (max(ln t, ln t_min) - ln t_min)/spacing
#   i    = min(trunc(pos), n_nodes - 2)      (clamped onto the last cell)
#   frac = pos - i
#
# Lane l of vlnt is one ln t; index[l] and lane l of the result are its i
# and frac.
#
# Why it is bitwise cluster_nfw_pos: the scalar path computes pos in
# double, converts it to int (which truncates) and clamps. Here trunc and
# min are taken in double, and both are exact for the non-negative
# positions of the grid, so pos - i is the same double and the int
# conversion, done lane by lane, yields the same i. A vector
# double-to-int conversion is avoided on purpose: the strict IEEE flags
# split it into scalar conversions per lane.
# (C lines 726-744)
# ---------------------------------------------------------------------------
def cluster_nfw_pos4(vlnt: v4d, index: np.ndarray) -> v4d:
    """cluster_nfw_pos on four lanes: the node index of each lane written into index, the cell fraction returned.

    Translates: cosmolike/halo_cluster.c#cluster_nfw_pos4 (3ab49b0)

    vlnt: ln t on four lanes; index: output, the node index i of each lane (an int32 array of 4, written in place).
    Returns frac, the fraction of the cell [i, i + 1], on each lane.
    """
    # The grid constants in all four lanes (C lines 750-759).
    # ln t_min, the first grid node, in all four lanes (set1 copies one
    # scalar into every lane)
    vlnt_min = simde.simde_mm256_set1_pd(cluster_nfw_.lim[0])

    # 1/spacing of the grid in all four lanes
    vinv_spacing = simde.simde_mm256_set1_pd(cluster_nfw_.inv_spacing)

    # n_nodes - 2, the index of the last cell, in all four lanes
    vlast_cell = \
        simde.simde_mm256_set1_pd(float(cluster_nfw_.n_nodes - 2))

    # The position and its cell (C lines 761-774).
    # max(ln t, ln t_min): the table clamp below ln t_min
    vlnt_clamped = simde.simde_mm256_max_pd(vlnt, vlnt_min)

    # ln t - ln t_min, the distance from the first grid node
    vlnt_offset = simde.simde_mm256_sub_pd(vlnt_clamped, vlnt_min)

    # pos = (ln t - ln t_min)/spacing, the position in grid cells
    vpos = simde.simde_mm256_mul_pd(vlnt_offset, vinv_spacing)

    # trunc(pos): round toward zero, the cell number as a double
    vpos_trunc = simde.simde_mm256_round_pd(vpos, simde.SIMDE_MM_FROUND_TO_ZERO)

    # i = min(trunc(pos), n - 2): the last-cell clamp
    vnode = simde.simde_mm256_min_pd(vpos_trunc, vlast_cell)

    # The indices, lane by lane (C lines 776-783).
    node = np.empty(4)  # double node[4]

    # the four cell numbers to the plain double[4] (storeu writes the four
    # lanes to memory), then to int lane by lane
    simde.simde_mm256_storeu_pd(node, vnode)
    for lane in range(4):
        index[lane] = int(node[lane])

    # frac = pos - i on each lane (C lines 785-786)
    return simde.simde_mm256_sub_pd(vpos, vnode)


# ---------------------------------------------------------------------------
# cluster_nfw_read4: the linear table read of cluster_nfw_um on four
# lanes, tab[i] + frac*(tab[i + 1] - tab[i]); lane l reads tab at index[l]
# with lane l of vfrac.
#
# Memory access: each lane needs the two neighbours tab[i], tab[i + 1],
# which sit side by side, so one 16-byte load per lane fetches both (a
# v2d pair); the four pairs are then regrouped into a v4d of left nodes
# and a v4d of right nodes. A gather instruction would do the same, but
# it is slow on several x86 cores and is lane-by-lane loads on NEON
# anyway.
#
# Why it is bitwise cluster_nfw_um: the scalar read is
# frac*(tab[i + 1] - tab[i]) + tab[i], which the compiler fuses into one
# multiply-add; the vector read fuses the same product (cluster_fmadd4).
# (C lines 790-805)
# ---------------------------------------------------------------------------
def cluster_nfw_read4(tab: np.ndarray, index: np.ndarray, vfrac: v4d) -> v4d:
    """The linear read of a cluster_nfw_ table row at four positions, each lane's two neighbouring nodes loaded as a
    pair.

    Translates: cosmolike/halo_cluster.c#cluster_nfw_read4 (3ab49b0)

    tab: table row on the ln t grid, f or G; index: node index i of each lane; vfrac: fraction of the cell of each
    lane. Returns the interpolated table value on each lane.
    """
    # the pair (tab[i], tab[i + 1]) of each lane, one two-double load each
    # (loadu reads two consecutive doubles from memory into a v2d)
    # (C lines 812-817)
    vpair0 = simde.simde_mm_loadu_pd(tab[index[0]:])  # lane 0's pair
    vpair1 = simde.simde_mm_loadu_pd(tab[index[1]:])  # lane 1's pair
    vpair2 = simde.simde_mm_loadu_pd(tab[index[2]:])  # lane 2's pair
    vpair3 = simde.simde_mm_loadu_pd(tab[index[3]:])  # lane 3's pair

    # regroup the pairs into left nodes tab[i] and right nodes tab[i + 1]:
    # unpacklo takes the first double of each pair, unpackhi the second
    # (C lines 819-838)

    # (tab[i0], tab[i1]): the left nodes of lanes 0,1
    vleft_low = simde.simde_mm_unpacklo_pd(vpair0, vpair1)

    # (tab[i2], tab[i3]): the left nodes of lanes 2,3
    vleft_high = simde.simde_mm_unpacklo_pd(vpair2, vpair3)

    # (tab[i0 + 1], tab[i1 + 1]): the right nodes of lanes 0,1
    vright_low = simde.simde_mm_unpackhi_pd(vpair0, vpair1)

    # (tab[i2 + 1], tab[i3 + 1]): the right nodes of lanes 2,3
    vright_high = simde.simde_mm_unpackhi_pd(vpair2, vpair3)

    # tab[i] on all four lanes (set_m128d joins the halves, low first)
    vleft = simde.simde_mm256_set_m128d(vleft_high, vleft_low)

    # tab[i + 1] on all four lanes
    vright = simde.simde_mm256_set_m128d(vright_high, vright_low)

    # The read (C lines 840-844).
    # tab[i + 1] - tab[i], the rise across the cell
    vrise = simde.simde_mm256_sub_pd(vright, vleft)

    # frac*(tab[i + 1] - tab[i]) + tab[i], fused as the scalar read
    return cluster_fmadd4(vfrac, vrise, vleft)


# ---------------------------------------------------------------------------
# cluster_nfw_sin4: sin on each of four lanes, with the libm sin of the
# scalar path.
#
# cluster_nfw_um needs sin(c x/2) and sin(c x) per node, about half of
# the kernel's cost. There is no vector sine here (the rule of halo.c's
# nfw_sin4): a vector math library would give a different last bit from
# libm, and the vector path must be bitwise cluster_nfw_um. So the four
# angles are written out of the v4d into a plain double[4], sin is called
# on each one exactly as the scalar path does, and the four sines are
# read back into a v4d.
# (C lines 848-859)
# ---------------------------------------------------------------------------
def cluster_nfw_sin4(vangle: v4d) -> v4d:
    """sin on each of four lanes, by the scalar sin of each lane.

    Translates: cosmolike/halo_cluster.c#cluster_nfw_sin4 (3ab49b0)

    vangle: the four angles, in radians. Returns sin(angle) on each lane.
    """
    # (C lines 864-876.)
    angle = np.empty(4)  # double angle[4]
    sine = np.empty(4)   # double sine[4]

    # the four angles to a plain double[4]
    simde.simde_mm256_storeu_pd(angle, vangle)

    # sin of each angle, the same libm call as the scalar path
    for lane in range(4):
        sine[lane] = math.sin(angle[lane])

    # the four sines back into one v4d (loadu reads four doubles from memory)
    return simde.simde_mm256_loadu_pd(sine)


# ---------------------------------------------------------------------------
# cluster_nfw_series_step4: one step of the nested asymptotic series of
# cluster_nfw_um, poly -> 1 - k v poly, on four lanes, fused as the
# scalar 1.0 - k*v*(...) (cluster_fnmadd4). Starting from the innermost
# bracket (1 - 56v or 1 - 72v), each call wraps the series in one more
# bracket, k taking the next coefficient ratio (cluster_nfw_um header).
# (C lines 880-886)
# ---------------------------------------------------------------------------
def cluster_nfw_series_step4(k: float, vv: v4d, vpoly: v4d) -> v4d:
    """One bracket 1 - k v poly of the nested asymptotic series, on four lanes, rounded as cluster_fnmadd4 rounds it.

    Translates: cosmolike/halo_cluster.c#cluster_nfw_series_step4 (3ab49b0)

    k: coefficient ratio of this bracket; vv: series variable v = 1/t^2 on four lanes; vpoly: the nested bracket
    built so far. Returns 1 - k v poly on each lane.
    """
    # (C lines 893-903.)
    # the coefficient ratio k in all four lanes
    vratio = simde.simde_mm256_set1_pd(k)

    # k v on each lane
    vkv = simde.simde_mm256_mul_pd(vratio, vv)

    # 1 in all four lanes
    vone = simde.simde_mm256_set1_pd(1.0)

    # 1 - (k v) poly, one rounding, as the scalar 1.0 - k*v*(...)
    return cluster_fnmadd4(vkv, vpoly, vone)


# ---------------------------------------------------------------------------
# cluster_nfw_G_asym4: the asymptotic series of G(t) = g(t) + ln t on
# four lanes,
#
#   G(t) = v(1 - 6v(1 - 20v(1 - 42v(1 - 72v)))) + ln t,   v = 1/t^2,
#
# the same brackets in the same order as cluster_nfw_um, each
# 1 - k v (..) fused (cluster_fnmadd4) and the final v poly + ln t fused
# (cluster_fmadd4), as the compiler fuses the scalar expression.
# (C lines 907-916)
# ---------------------------------------------------------------------------
def cluster_nfw_G_asym4(vv: v4d, vlnt: v4d) -> v4d:
    """The asymptotic series of G(t) = g(t) + ln t on four lanes.

    Translates: cosmolike/halo_cluster.c#cluster_nfw_G_asym4 (3ab49b0)

    vv: series variable v = 1/t^2 on four lanes; vlnt: ln t on four lanes. Returns G(t) on each lane.
    """
    # The constants (C lines 922-926).
    # 1 in all four lanes
    vone = simde.simde_mm256_set1_pd(1.0)

    # the innermost coefficient ratio 72 in all four lanes
    vratio72 = simde.simde_mm256_set1_pd(72.0)

    # The brackets, innermost first (C lines 928-937).
    # 1 - 72v
    vpoly = cluster_fnmadd4(vratio72, vv, vone)

    # the outer brackets, one per step
    vpoly = cluster_nfw_series_step4(42.0, vv, vpoly)  # 1 - 42v(1 - 72v)
    vpoly = cluster_nfw_series_step4(20.0, vv, vpoly)  # 1 - 20v(...)
    vpoly = cluster_nfw_series_step4(6.0, vv, vpoly)   # 1 - 6v(...)

    # v poly + ln t, fused
    return cluster_fmadd4(vv, vpoly, vlnt)


# ---------------------------------------------------------------------------
# cluster_nfw_um4: cluster_nfw_um on four mass nodes at once, u m(c) of
# four halos at one k. Lane l of every argument belongs to one mass node
# and lane l of the result is u m(c) of that node.
#
# Algorithm, in order (the banners in the body):
#   1. branch masks: per lane, table (t <= CLUSTER_NFW_TASY) or asymptotic
#      series (t > CLUSTER_NFW_TASY) for t = xu and for t = x, from the
#      sign bit of CLUSTER_NFW_TASY - t (movemask), no FP compare;
#   2. table reads: f(xu), G(xu), G(x) (cluster_nfw_pos4,
#      cluster_nfw_read4), skipped when every lane is past the table;
#   3. asymptotic series: f(xu), G(xu), G(x) in v = 1/t^2, skipped when no
#      lane needs it; per lane, blendv keeps the table value or takes the
#      series;
#   4. the two sines (cluster_nfw_sin4), then the combination.
#
# Why it is bitwise cluster_nfw_um: the same operations in the same order
# on every lane, a fused multiply-add exactly where the compiler fuses
# the scalar a*b + c, and libm sin on every lane. The branch is taken per
# lane by masks, so a lane past CLUSTER_NFW_TASY gets the series value
# and a lane below it the table value, as the scalar if/else would give.
#
# cluster_nfw_table must have run (the build is not thread-safe; this
# read is).
# (C lines 941-965)
# ---------------------------------------------------------------------------
def cluster_nfw_um4(vc: v4d, vx: v4d, vlnx: v4d, vln1c: v4d) -> v4d:
    """cluster_nfw_um on four mass nodes at once, one per lane, each lane the scalar result (the branch chosen per
    lane by sign-bit masks and blends).

    Translates: cosmolike/halo_cluster.c#cluster_nfw_um4 (3ab49b0)

    vc: concentration r_Delta/r_s on four lanes; vx: k r_s on four lanes; vlnx: ln x on four lanes; vln1c: ln(1 + c)
    on four lanes. Returns u m(c) of each node on its lane.
    """
    # The table rows and the constants (C lines 973-980).
    tab_f = cluster_nfw_.tab[0]  # f(t)
    tab_G = cluster_nfw_.tab[1]  # G(t) = g(t) + ln t

    # 1 in all four lanes
    vone = simde.simde_mm256_set1_pd(1.0)

    # CLUSTER_NFW_TASY, the top of the table, in all four lanes
    vtasy = simde.simde_mm256_set1_pd(CLUSTER_NFW_TASY)

    # scalar: lnxu = lnx + ln1c;  xu = (1.0 + c)*x
    # (C lines 982-991)

    # ln xu = ln x + ln(1 + c)
    vlnxu = simde.simde_mm256_add_pd(vlnx, vln1c)

    # 1 + c
    vone_plus_c = simde.simde_mm256_add_pd(vone, vc)

    # xu = (1 + c) x
    vxu = simde.simde_mm256_mul_pd(vone_plus_c, vx)

    # --- 1. BRANCH MASKS --- (C lines 993-1011)
    # scalar: if (xu <= CLUSTER_NFW_TASY) read the table, else the series;
    # the same for x. CLUSTER_NFW_TASY - t has its sign bit set exactly
    # where t > CLUSTER_NFW_TASY (the series) and clear where the table is
    # read (+0 at t = CLUSTER_NFW_TASY). The masks must see the rounded xu
    # of the scalar compare: xu = (1 + c) x stays unfused because it has
    # other uses (1/xu, the blend), which GCC's -ffp-contract=fast needs to
    # leave the product alone

    # CLUSTER_NFW_TASY - xu: negative (sign bit set) on the series lanes
    vasym_u = simde.simde_mm256_sub_pd(vtasy, vxu)

    # CLUSTER_NFW_TASY - x
    vasym_x = simde.simde_mm256_sub_pd(vtasy, vx)

    # movemask collects the sign bit of each lane into bit l of an int:
    # 0 = every lane reads the table, 0xF = every lane takes the series
    asym_u = simde.simde_mm256_movemask_pd(vasym_u)  # for t = xu
    asym_x = simde.simde_mm256_movemask_pd(vasym_x)  # for t = x

    # --- 2. TABLE READS: f(xu), G(xu), G(x) --- (C lines 1013-1042)
    # lanes past CLUSTER_NFW_TASY read the clamped last interval; the blend
    # below replaces them

    # (0, 0, 0, 0) until a branch fills them
    vfu = simde.simde_mm256_setzero_pd()  # f(xu)
    vGu = simde.simde_mm256_setzero_pd()  # G(xu)
    vGx = simde.simde_mm256_setzero_pd()  # G(x)

    if asym_u != 0xF:
        index_u = np.zeros(4, dtype=np.int32)  # int index_u[4]

        # scalar: iu = cluster_nfw_pos(lnxu, &frac_u), f and G share the grid
        vfrac_u = cluster_nfw_pos4(vlnxu, index_u)

        # scalar: Gu = frac_u*(tab_G[iu + 1] - tab_G[iu]) + tab_G[iu]
        vGu = cluster_nfw_read4(tab_G, index_u, vfrac_u)

        # scalar: fu = frac_u*(tab_f[iu + 1] - tab_f[iu]) + tab_f[iu]
        vfu = cluster_nfw_read4(tab_f, index_u, vfrac_u)
    if asym_x != 0xF:
        index_x = np.zeros(4, dtype=np.int32)  # int index_x[4]

        # scalar: ix = cluster_nfw_pos(lnx, &frac_x)
        vfrac_x = cluster_nfw_pos4(vlnx, index_x)

        # scalar: Gx = frac_x*(tab_G[ix + 1] - tab_G[ix]) + tab_G[ix]
        vGx = cluster_nfw_read4(tab_G, index_x, vfrac_x)

    # --- 3. ASYMPTOTIC SERIES (A&S 5.2.34-35, cluster_nfw_um) --- (C lines 1044-1099)
    # lanes that read the table evaluate the series at t = CLUSTER_NFW_TASY,
    # a finite stand-in (no 1/t^2 overflow at tiny t) that the blend discards
    if asym_u != 0:
        # t = xu on the series lanes, CLUSTER_NFW_TASY on the table lanes
        # (blendv takes lane l from its second argument where the sign bit of
        # lane l of the mask is set, from its first argument otherwise)
        vt = simde.simde_mm256_blendv_pd(vtasy, vxu, vasym_u)

        # t^2
        vt2 = simde.simde_mm256_mul_pd(vt, vt)

        # scalar: v = 1.0/(xu*xu), the series variable
        vv = simde.simde_mm256_div_pd(vone, vt2)

        # scalar: fu = (1 - 2v(1 - 12v(1 - 30v(1 - 56v))))/xu, innermost first

        # the innermost coefficient ratio 56 in all four lanes
        vratio56 = simde.simde_mm256_set1_pd(56.0)

        # 1 - 56v
        vpoly = cluster_fnmadd4(vratio56, vv, vone)

        # the outer brackets, one per step
        vpoly = cluster_nfw_series_step4(30.0, vv, vpoly)  # 1 - 30v(1 - 56v)
        vpoly = cluster_nfw_series_step4(12.0, vv, vpoly)  # 1 - 12v(...)
        vpoly = cluster_nfw_series_step4(2.0, vv, vpoly)   # 1 - 2v(...)

        # poly/t
        vfu_asym = simde.simde_mm256_div_pd(vpoly, vt)

        # f(xu): the series on the series lanes, the table value elsewhere
        vfu = simde.simde_mm256_blendv_pd(vfu, vfu_asym, vasym_u)

        # scalar: Gu = v*(1 - 6v(1 - 20v(1 - 42v(1 - 72v)))) + lnxu
        vGu_asym = cluster_nfw_G_asym4(vv, vlnxu)

        # G(xu): the series on the series lanes, the table value elsewhere
        vGu = simde.simde_mm256_blendv_pd(vGu, vGu_asym, vasym_u)
    if asym_x != 0:
        # t = x on the series lanes, CLUSTER_NFW_TASY on the table lanes
        vt = simde.simde_mm256_blendv_pd(vtasy, vx, vasym_x)

        # t^2
        vt2 = simde.simde_mm256_mul_pd(vt, vt)

        # scalar: w = 1.0/(x*x), the series variable
        vw = simde.simde_mm256_div_pd(vone, vt2)

        # scalar: Gx = w*(1 - 6w(1 - 20w(1 - 42w(1 - 72w)))) + lnx
        vGx_asym = cluster_nfw_G_asym4(vw, vlnx)

        # G(x): the series on the series lanes, the table value elsewhere
        vGx = simde.simde_mm256_blendv_pd(vGx, vGx_asym, vasym_x)

    # --- 4. u m(c) --- (C lines 1101-1154)
    # u m(c) = [Gx - Gu + ln(1+c)] + 2 g(xu) sin^2(c x/2)
    #          + [f(xu) - 1/xu] sin(c x),
    # g(xu) = Gu - ln xu; the scalar sum fuses both products:
    #   gu = Gu - lnxu;  sin_half = sin(0.5*c*x);
    #   (Gx - Gu + ln1c) + 2.0*gu*sin_half*sin_half + (fu - 1.0/xu)*sin(c*x)

    # 2 in all four lanes
    vtwo = simde.simde_mm256_set1_pd(2.0)

    # gu = Gu - ln xu, that is g(xu)
    vgu = simde.simde_mm256_sub_pd(vGu, vlnxu)

    # 2 gu
    vtwo_gu = simde.simde_mm256_mul_pd(vtwo, vgu)

    # 0.5 in all four lanes
    vhalf = simde.simde_mm256_set1_pd(0.5)

    # 0.5 c
    vhalf_c = simde.simde_mm256_mul_pd(vhalf, vc)

    # 0.5 c x, the half angle
    vhalf_cx = simde.simde_mm256_mul_pd(vhalf_c, vx)

    # sin(c x/2)
    vsin_half = cluster_nfw_sin4(vhalf_cx)

    # c x, the full angle
    vcx = simde.simde_mm256_mul_pd(vc, vx)

    # sin(c x)
    vsin_full = cluster_nfw_sin4(vcx)

    # Gx - Gu
    vGx_minus_Gu = simde.simde_mm256_sub_pd(vGx, vGu)

    # Gx - Gu + ln(1 + c), that is g(x) - g(xu)
    vg_diff = simde.simde_mm256_add_pd(vGx_minus_Gu, vln1c)

    # 1/xu
    vinv_xu = simde.simde_mm256_div_pd(vone, vxu)

    # fu - 1/xu
    vf_term = simde.simde_mm256_sub_pd(vfu, vinv_xu)

    # 2 gu sin(c x/2)
    vtwo_gu_sin = simde.simde_mm256_mul_pd(vtwo_gu, vsin_half)

    # (2 gu sin_half) sin_half + g_diff, fused as the scalar sum
    vsum = cluster_fmadd4(vtwo_gu_sin, vsin_half, vg_diff)

    # (fu - 1/xu) sin(c x) + the rest, fused: u m(c) on the four lanes
    return cluster_fmadd4(vf_term, vsin_full, vsum)


# The private kernel against halo.c's u_nfw_c for a cluster-mass halo at
# three k (the linear table, its large-t end, the asymptotic series);
# aborts on a mismatch (halo.c's NFW machinery or its Delta changed).
# Needs the cosmology (rho_m) and both tables built: call it serially.
def cluster_nfw_check() -> None:
    """Stops unless the private NFW kernel equals halo.c's u_nfw_c (M = 1e14 Msun/h, c = 4, three k, tolerance 1e-12).

    Translates: cosmolike/halo_cluster.c#cluster_nfw_check (3ab49b0)

    No parameters; returns nothing.
    """
    # The test halo (C lines 1164-1168).
    TEST_MASS = 1.0e14  # Msun/h
    TEST_CONC = 4.0
    TEST_K = np.array([1.0e2, 1.0e4, 1.0e6])  # (c/H0)^-1: k r_s ~
    #                                           1e-2, 1, 1e2
    TOLERANCE = 1.0e-12  # two roundings of x apart

    # r_Delta, r_s and m(c) of the test halo (C lines 1170-1175).
    rho_delta = CLUSTER_DELTA_HALO*structs.cosmology.rho_crit * \
        structs.cosmology.Omega_m
    r_delta = math.pow(3./(4.0*math.pi)*(TEST_MASS/rho_delta), 1./3.)
    r_s = r_delta/TEST_CONC
    ln1c = math.log1p(TEST_CONC)
    m_c = ln1c - TEST_CONC/(1.0 + TEST_CONC)

    # The private kernel against u_nfw_c at each k (C lines 1177-1189).
    for i in range(3):
        k = TEST_K[i]
        u_private = \
            cluster_nfw_um(TEST_CONC, k*r_s, math.log(k) + math.log(r_s), ln1c)/m_c
        u_halo = halo.u_nfw_c(TEST_CONC, k, TEST_MASS, CLUSTER_A_TOP)

        if not (abs(u_private/u_halo - 1.0) < TOLERANCE):  # fabs
            log.log_fatal("private NFW kernel u = %.17g differs from halo.c u_nfw_c "
                          "= %.17g at k = %g: resync halo_cluster.c with halo.c",
                          u_private, u_halo, k)
            raise SystemExit(1)


# ============================================================================
# [SECTION] RICHNESS-BIN MASS INTEGRALS: n_nl(a), b_nl(a), 1-HALO WEIGHTS
# ============================================================================
#
# One fill (cluster_mass_tables) computes, at every node of the a grid and
# for every richness bin, the Gauss-Legendre sums in ln M on
# [ln cluster.m[RANGE_MIN], ln cluster.m[RANGE_MAX]] (nodes ln M_q,
# weights w_q):
#
#   n_nl(a)    = sum_q dn_q(a) P_q
#   b_nl(a)    = sum_q dn_q(a) P_q b_q(a) / n_nl(a)
#   W_nl(a, q) = dn_q(a) P_q (M_q/rho_m) / (m(c_q) n_nl(a))
#
#   dn_q(a) = w_q (rho_hmf/M_q) (dln nu/dln M) f(nu) nu,
#             nu = delta_c/sigma_cb(M_q, a):
#             the quadrature weight times dn/dlnM (halo.c's product order);
#             f(nu) = cluster_tinker_fnu (alpha = 0.368) or halo.c's fnu
#             (alpha(a) of Eq. 7), per cluster.hmf_alpha_mode
#   P_q     = P(nl|M_q, z(a))
#   b_q(a)  = b_h(nu) (x the Y1 selection factor S)
#   m(c)    = ln(1 + c) - c/(1 + c), c = conc(M_q, a)
#
# W is the 1-halo mass weight: P1h_nl(k, a) = sum_q W_nl(a, q) u m(c)
# (NFW kernel section), with the 1/n_nl normalization and the 1/m(c) of
# u = u m(c)/m(c) folded in.
#
# Loop levels (each quantity at the outermost level it depends on):
#
#   per Ntable rebuild     x_q, w_q on [-1, 1]
#   per refill, per q      ln M_q, M_q, w_q (rho_cb/M_q),
#     (mass_node)          the mass part of
#                          <ln lambda>, r_Delta(M_q), the mass part of S
#   per a row              a, z, the redshift parts of <ln lambda>
#     (a_row)              and of S; the Tinker 2010 parameters (fixed
#                          amplitude mode; inside the threaded row loop)
#   per (a row, q)         dn_q(a), b_q(a), <ln lambda>, 1/(sqrt 2 sigma),
#     (a_node)             c, ln(1 + c), r_s, ln r_s, dn_q (M_q/rho_m)/m(c)
#   per (nl, a row), sum   P_q (two erf), n_nl, b_nl, W_nl
#     over q
#
# The a grid: Ntable.halo_na_lens nodes on [a_lo, a_hi] (every cluster
# bin's support), extended by up to Ntable.halo_spline_pad exact nodes
# beyond each end ("pads": the natural spline's S'' = 0 end condition is
# wrong for the curved n(a), and its error decays by 2 - sqrt(3) per
# interval away from the end, so the pads keep it out of [a_lo, a_hi]).
# Pads are dropped where they would reach a <= 0 or a > CLUSTER_A_TOP
# (only a support touching z = 0 loses its upper pads).
#
# Reads: n_nl and b_nl through the house natural cubic spline in a (of
# ln max(n_nl, floor) and of b_nl): n varies by a large factor over a
# cluster bin (steeply for the rare, massive halos of the high-richness
# bins), so a linear read in a would miss the 1e-4 target, while the
# spline error scales as h^4 and sits far below it.
# (C lines 1194-1246)

# rows of cl_.mass_node: per mass node q, set per refill (an unnamed enum, C lines 1248-1257)
MN_LNM = 0       # ln M_q
MN_M = 1         # M_q, Msun/h
MN_WEIGHT = 2    # half_width w_q (rho_cb/M_q); slope is evaluated per a
MN_MU_MASS = 3   # mor[0] + mor[1] ln(M_q/M_piv)
MN_RDELTA = 4    # r_Delta(M_q) in c/H0
MN_SEL_MASS = 5  # Y1: b_s0 (M_q/M_piv)^b_s1; 1 otherwise
MN_NROWS = 6

# rows of cl_.a_row: per a row r of the padded grid (an unnamed enum, C lines 1259-1266)
AR_A = 0        # scale factor a_r
AR_Z = 1        # redshift 1/a_r - 1
AR_MU_Z = 2     # mor[3] ln((1 + z_r)/(1 + z_piv))
AR_SEL_Z = 3    # Y1: ((1 + z_r)/(1 + z_piv))^b_s2; 1 otherwise
AR_NROWS = 4

# rows of cl_.a_node[r]: per (a row r, mass node q) (an unnamed enum, C lines 1268-1280)
AN_DN = 0       # dn_q(a) = w_q dn/dlnM (with the GL weight)
AN_BIAS = 1     # b_h(nu) S
AN_MU = 2       # <ln lambda|M_q, z_r>
AN_INV_SIG = 3  # 1/(sqrt(2) sigma_lnlambda)
AN_DN_1H = 4    # dn_q(a) (M_q/rho_m)/m(c)
AN_CONC = 5     # c = conc(M_q, D)
AN_LN1C = 6     # ln(1 + c)
AN_RS = 7       # r_s = r_Delta/c
AN_LNRS = 8     # ln r_s
AN_NROWS = 9


# Tables of the fill; zero at program start, so the first call builds.
class cl_struct:
    """The anonymous static struct of the cl_ tables (C lines 1282-1307): the n_nl and b_nl tables on the padded a
    grid, their spline coefficients, the 1-halo weights, the Gauss-Legendre rule, and the per-node and per-row
    factors; the C's `= {0}` is the zero fields.
    """

    def __init__(self) -> None:
        self.cache: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
        #                       [0] cosmology [1] Ntable [2] model
        #                       [3] zdist [4] mor [5] selection tags
        self.nl_bins: int = 0      # richness bins of the allocation
        self.n_mass: int = 0       # Gauss-Legendre nodes in ln M
        self.n_a: int = 0          # a nodes on [a_lo, a_hi]
        self.pad: int = 0          # pad nodes allocated beyond each end
        self.pad_lo: int = 0       # pad nodes in use below a_lo
        self.pad_hi: int = 0       # pad nodes in use above a_hi
        self.n_rows: int = 0       # rows filled: pad_lo + n_a + pad_hi
        self.a_lim: np.ndarray = np.zeros(3)  # a_lo, a_hi, spacing h
        self.a_first: float = 0.0  # a of row 0: a_lo - pad_lo h
        self.lnlam: np.ndarray = np.zeros((2, structs.MAX_SIZE_ARRAYS))  # ln lambda_min (0), ln lambda_max (1)
        self.gl = None         # double**; [2][n_mass] GL nodes x_q (0), weights w_q (1)
        #                        on [-1, 1]
        self.mass_node = None  # double**; [MN_NROWS][n_mass]
        self.a_row = None      # double**; [AR_NROWS][n_a + 2 pad]
        self.a_node = None     # double***; [n_a + 2 pad][AN_NROWS][n_mass]
        self.ln_n = None       # double**; [nl][n_a + 2 pad] ln max(n_nl, floor) per row
        self.ln_n_curv = None  # double**; [nl][n_a + 2 pad] its spline coefficients
        self.bias = None       # double**; [nl][n_a + 2 pad] b_nl per row
        self.bias_curv = None  # double**; [nl][n_a + 2 pad] its spline coefficients
        self.w1h = None        # double***; [nl][n_a][n_mass] W_nl(a_i, q) on the a nodes
        #                        (row i = padded row pad_lo + i)


cl_ = cl_struct()


# 1 when a table stamped with cache[] must be refilled: any key differs
# (the selection tag only counts when the Y1 selection bias is on; a
# switch of the selection model changes cluster.random_model).
def cluster_keys_differ(cache: np.ndarray) -> int:
    """1 when any cache key differs from the stamp in cache (the selection key only under the Y1 selection bias).

    Translates: cosmolike/halo_cluster.c#cluster_keys_differ (3ab49b0)

    cache: [0..5] tags stamped by cluster_keys_stamp (np.uint64). Returns 1 or 0.
    """
    # The five keys of every table (C lines 1317-1321).
    differ = int(basics.fdiff2(cache[0], structs.cosmology.random)
                 or basics.fdiff2(cache[1], structs.Ntable.random)
                 or basics.fdiff2(cache[2], structs_cluster.cluster.random_model)
                 or basics.fdiff2(cache[3], structs_cluster.cluster.random_zdist)
                 or basics.fdiff2(cache[4], structs_cluster.cluster.random_mor))

    # The selection key, under Y1 only (C lines 1323-1325).
    if structs_cluster.CLUSTER_SELECTION_Y1 == structs_cluster.cluster.selection_model:
        differ = int(differ or basics.fdiff2(cache[5], structs_cluster.cluster.random_selection))

    # (C line 1327.)
    return differ


def cluster_keys_stamp(cache: np.ndarray) -> None:
    """Writes the current cache keys into cache.

    Translates: cosmolike/halo_cluster.c#cluster_keys_stamp (3ab49b0)

    cache: output, the current tags (np.uint64, written in place). Returns nothing.
    """
    # (C lines 1335-1340.)
    cache[0] = structs.cosmology.random
    cache[1] = structs.Ntable.random
    cache[2] = structs_cluster.cluster.random_model
    cache[3] = structs_cluster.cluster.random_zdist
    cache[4] = structs_cluster.cluster.random_mor
    cache[5] = structs_cluster.cluster.random_selection


# sizes GSL serves from precomputed tables, from 64 up (GSL also stores
# 2-20, 32 and 100, which this ladder does not use): the static local of
# cluster_mass_node_count (C lines 1351-1353)
_cluster_mass_node_count_GL_TABULATED = np.array([64, 96, 128, 256, 512, 1024], dtype=np.int32)


# Gauss-Legendre node count of the mass integrals: the ladder of halo.c's
# spectra (p_gm), Ntable.halo_nm at high_def_integration 0, doubling per
# step, the largest GSL rule from 3 on; snapped up to the nearest size of
# GL_TABULATED, all of which GSL has precomputed (a non-tabulated size is
# computed on the fly with weights good to only ~5e-7).
def cluster_mass_node_count() -> int:
    """The Gauss-Legendre node count of the mass integrals: Ntable.halo_nm doubled per step of high_def_integration,
    1024 from 3 on, rounded up to a size GSL has tabulated.

    Translates: cosmolike/halo_cluster.c#cluster_mass_node_count (3ab49b0)

    No parameters. Returns the node count (64, 96, 128, 256, 512, or 1024).
    """
    GL_TABULATED = _cluster_mass_node_count_GL_TABULATED
    n_tabulated = int(len(GL_TABULATED))  # sizeof(GL_TABULATED)/sizeof(GL_TABULATED[0])

    # The ladder (C lines 1356-1370).
    accuracy = abs(structs.Ntable.high_def_integration)

    if 0 == accuracy:
        n_requested = structs.Ntable.halo_nm
    elif 1 == accuracy:
        n_requested = 2*structs.Ntable.halo_nm
    elif 2 == accuracy:
        n_requested = 4*structs.Ntable.halo_nm
    else:
        n_requested = 1024

    # Snapped up to a tabulated size (C lines 1372-1377).
    for t in range(n_tabulated):
        if GL_TABULATED[t] >= n_requested:
            return int(GL_TABULATED[t])
    return int(GL_TABULATED[n_tabulated - 1])


# House natural-spline read on a uniform grid, interval j, offset t from
# node j (y the values, curv = S''/2 from spline_coeffs_uniform, h the
# spacing):
#
#   S(x_j + t) = y_j + t (b + t (c_j + t d)),
#   b = (y_{j+1} - y_j)/h - h (c_{j+1} + 2 c_j)/3,  d = (c_{j+1} - c_j)/(3 h)
def spline_horner(y: np.ndarray, curv: np.ndarray, j: int, t: float, h: float) -> float:
    """The house natural-spline read on a uniform grid, in Horner form.

    Translates: cosmolike/halo_cluster.c#spline_horner (3ab49b0)

    y: node values; curv: spline coefficients c_j = S''(x_j)/2; j: interval [x_j, x_{j+1}]; t: offset from x_j,
    0 <= t <= h; h: grid spacing.
    Returns S(x_j + t).
    """
    # The cubic's coefficients, then Horner (C lines 1395-1397). The C compiler may fuse the Horner steps;
    # Python rounds twice, so the two may differ in the last bit.
    b = (y[j+1] - y[j])/h - h*(curv[j+1] + 2.0*curv[j])/3.0
    d = (curv[j+1] - curv[j])/(3.0*h)
    return y[j] + t*(b + t*(curv[j] + t*d))


# ---------------------------------------------------------------------------
# Fills cl_ (section header). Called by every reader; rebuilds and
# refills only when a key changed, and then must run outside any parallel
# region (it owns threaded loops and reads halo.c tables that build
# lazily): cluster_warmup's first call does that.
#
# Cache invalidation:
#   rebuild (sizes, allocations, GL rule): Ntable.random,
#     cluster.random_model (richness bin count)
#   refill: the keys of cluster_keys_differ. The inputs each key stands
#     for (the setters' contract, structs_cluster.h): random_model the
#     richness edges, mass range, MOR and selection models and pivots,
#     the mass-function amplitude mode (hmf_alpha_mode); random_zdist
#     the supports zdist_zmin/zmax (the a grid); random_mor mor[];
#     random_selection selection[] (Y1 only)
# ---------------------------------------------------------------------------
def cluster_mass_tables() -> None:
    """Fills the static table cl_: n_nl(a), b_nl(a) and their splines on the padded a grid, and the one-halo mass
    weights W_nl(a, q) on the a nodes; rebuilds and refills only when a cache key changed.

    Translates: cosmolike/halo_cluster.c#cluster_mass_tables (3ab49b0)

    Returns nothing.
    """
    rebuilt = 0

    # --- 1. REBUILD: SIZES, ALLOCATIONS, GAUSS-LEGENDRE RULE --- (C lines 1421-1476)
    if (cl_.ln_n is None or
            basics.fdiff2(cl_.cache[1], structs.Ntable.random) or
            basics.fdiff2(cl_.cache[2], structs_cluster.cluster.random_model)):
        if cl_.ln_n is not None:
            # free(cl_.gl) ... free(cl_.w1h): nothing in Python
            cl_.gl = None
            cl_.mass_node = None
            cl_.a_row = None
            cl_.a_node = None
            cl_.ln_n = None
            cl_.ln_n_curv = None
            cl_.bias = None
            cl_.bias_curv = None
            cl_.w1h = None

        # The size checks (C lines 1438-1447).
        if (structs_cluster.cluster.richness_nbin < 1 or
                structs_cluster.cluster.richness_nbin > structs.MAX_SIZE_ARRAYS):
            log.log_fatal("cluster.richness_nbin = %d not in [1, %d]",
                          structs_cluster.cluster.richness_nbin, structs.MAX_SIZE_ARRAYS)
            raise SystemExit(1)
        if structs.Ntable.halo_na_lens < 2:
            log.log_fatal("Ntable.halo_na_lens = %d: the a grid needs >= 2 nodes",
                          structs.Ntable.halo_na_lens)
            raise SystemExit(1)

        # The sizes and the allocations (C lines 1449-1465).
        cl_.nl_bins = structs_cluster.cluster.richness_nbin
        cl_.n_mass = cluster_mass_node_count()
        cl_.n_a = structs.Ntable.halo_na_lens
        cl_.pad = structs.Ntable.halo_spline_pad

        n_rows_max = cl_.n_a + 2*cl_.pad

        cl_.gl = basics.malloc2d(2, cl_.n_mass)
        cl_.mass_node = basics.malloc2d(MN_NROWS, cl_.n_mass)
        cl_.a_row = basics.malloc2d(AR_NROWS, n_rows_max)
        cl_.a_node = basics.malloc3d(n_rows_max, AN_NROWS, cl_.n_mass)
        cl_.ln_n = basics.malloc2d(cl_.nl_bins, n_rows_max)
        cl_.ln_n_curv = basics.malloc2d(cl_.nl_bins, n_rows_max)
        cl_.bias = basics.malloc2d(cl_.nl_bins, n_rows_max)
        cl_.bias_curv = basics.malloc2d(cl_.nl_bins, n_rows_max)
        cl_.w1h = basics.malloc3d(cl_.nl_bins, cl_.n_a, cl_.n_mass)

        # x_q, w_q on [-1, 1]; the refill maps them onto [ln m_min, ln m_max] (C lines 1467-1473)
        gauss_table = basics.malloc_gslint_glfixed(cl_.n_mass)
        for q in range(cl_.n_mass):
            _, cl_.gl[0, q], cl_.gl[1, q] = gsl.gsl_integration_glfixed_point(
                -1.0, 1.0, q, cl_.gl[0, q], cl_.gl[1, q], gauss_table)
        gsl.gsl_integration_glfixed_table_free(gauss_table)

        rebuilt = 1

    # --- 2. REFILL --- (C lines 1478-1750)
    if 1 == rebuilt or cluster_keys_differ(cl_.cache):
        nl_bins = cl_.nl_bins
        n_mass = cl_.n_mass
        n_a = cl_.n_a

        selection_y1 = int(structs_cluster.CLUSTER_SELECTION_Y1 == structs_cluster.cluster.selection_model)

        # 1: f(nu) at alpha = 0.368 (the private copy); 0: halo.c's fnu
        alpha_fixed = int(structs_cluster.CLUSTER_HMF_ALPHA_FIXED == structs_cluster.cluster.hmf_alpha_mode)

        # --- 2a. INPUT CHECKS --- (C lines 1490-1517)
        if structs_cluster.cluster.zdist_nbin < 1:
            log.log_fatal("cluster redshift bins not set (cluster.zdist_nbin = %d)",
                          structs_cluster.cluster.zdist_nbin)
            raise SystemExit(1)
        if (structs_cluster.cluster.hmf_alpha_mode != structs_cluster.CLUSTER_HMF_ALPHA_FIXED and
                structs_cluster.cluster.hmf_alpha_mode != structs_cluster.CLUSTER_HMF_ALPHA_NORMALIZED):
            log.log_fatal("cluster.hmf_alpha_mode = %d not supported",
                          structs_cluster.cluster.hmf_alpha_mode)
            raise SystemExit(1)
        # inside the ln M range of halo.c's sigma2 and dlognudlogm tables,
        # which clamp outside it
        if (not (structs_cluster.cluster.m[structs.RANGE_MIN] >= structs.limits.halo_m[structs.RANGE_MIN]) or
                not (structs_cluster.cluster.m[structs.RANGE_MAX] <= structs.limits.halo_m[structs.RANGE_MAX]) or
                not (structs_cluster.cluster.m[structs.RANGE_MAX] > structs_cluster.cluster.m[structs.RANGE_MIN])):
            log.log_fatal("cluster mass range [%g, %g] not inside the halo.c tables' "
                          "[%g, %g]", structs_cluster.cluster.m[structs.RANGE_MIN],
                          structs_cluster.cluster.m[structs.RANGE_MAX],
                          structs.limits.halo_m[structs.RANGE_MIN], structs.limits.halo_m[structs.RANGE_MAX])
            raise SystemExit(1)
        mor_check()

        for nl in range(nl_bins):
            cl_.lnlam[0, nl] = math.log(structs_cluster.cluster.richness[structs.RANGE_MIN, nl])
            cl_.lnlam[1, nl] = math.log(structs_cluster.cluster.richness[structs.RANGE_MAX, nl])

        # --- 2b. THE a GRID: EVERY CLUSTER BIN'S SUPPORT --- (C lines 1519-1555)
        # [a_lo, a_hi] = [1/(1 + max_i zmax_i), 1/(1 + min_i zmin_i)], a_hi
        # capped below 1 (fnu); pads dropped where they would leave (0, A_TOP]
        zmin_support = structs_cluster.cluster.zdist_z[structs.RANGE_MIN, 0]
        zmax_support = structs_cluster.cluster.zdist_z[structs.RANGE_MAX, 0]
        for i in range(1, structs_cluster.cluster.zdist_nbin):
            zmin_support = min(zmin_support, structs_cluster.cluster.zdist_z[structs.RANGE_MIN, i])  # fmin
            zmax_support = max(zmax_support, structs_cluster.cluster.zdist_z[structs.RANGE_MAX, i])  # fmax

        a_lo = 1.0/(1.0 + zmax_support)
        a_hi = min(1.0/(1.0 + zmin_support), CLUSTER_A_TOP)  # fmin
        if not (a_hi > a_lo):
            log.log_fatal("cluster support z in [%g, %g] is empty",
                          zmin_support, zmax_support)
            raise SystemExit(1)
        h = (a_hi - a_lo)/(float(n_a) - 1.0)

        pad_lo = cl_.pad
        while pad_lo > 0 and not (a_lo - pad_lo*h > 0.0):
            pad_lo -= 1
        pad_hi = cl_.pad
        while pad_hi > 0 and a_hi + pad_hi*h > CLUSTER_A_TOP:
            pad_hi -= 1

        cl_.a_lim[0] = a_lo
        cl_.a_lim[1] = a_hi
        cl_.a_lim[2] = h
        cl_.pad_lo = pad_lo
        cl_.pad_hi = pad_hi
        cl_.n_rows = pad_lo + n_a + pad_hi
        cl_.a_first = a_lo - pad_lo*h

        n_rows = cl_.n_rows

        # --- 2c. WARM-UP: THE LAZY TABLES OF halo.c AND cosmo3D.c READ BELOW --- (C lines 1557-1563)
        # sigma2 and dlognudlogm (ln M tables; conc reads sigma2 too) and
        # tinker_alpha (inside fnu, which cluster_tinker_check calls while it
        # checks the private Tinker copy) build here, before the threads start
        cosmo3D.sigma2(structs_cluster.cluster.m[structs.RANGE_MIN], cl_.a_first)  # (void)
        halo.dlognudlogm(structs_cluster.cluster.m[structs.RANGE_MIN], cl_.a_first)  # (void)
        cluster_tinker_check()

        # PHYSICAL DERIVATION & LOGIC FLOW (the section header)
        #   1. per mass node q: M_q, the a-free factor of dn/dlnM, the
        #      mass parts of <ln lambda> and S, r_Delta
        #   2. per a row: a, z, the redshift parts of <ln lambda> and S,
        #      the Tinker 2010 parameters at alpha = 0.368 (fixed mode)
        #   3. per (a row, q): nu = delta_c/sigma_cb(M_q,a),
        #      dn_q = w (rho_hmf/M) dlnnu/dlnM f(nu) nu, b_q = b_h(nu) S,
        #      <ln lambda>, sigma, c(M, a), r_s
        #   4. per (nl, a row): P_q = [erf(x_max) - erf(x_min)]/2,
        #      n = sum dn_q P_q, b = sum dn_q P_q b_q / n,
        #      W_q = dn_q P_q (M_q/rho_m)/(m(c) n)
        #   5. natural splines of ln n and b across the padded a rows
        # (C lines 1565-1576)

        # --- 2d. PER MASS NODE: THE FACTORS INDEPENDENT OF a --- (C lines 1578-1607)
        rho_m = structs.cosmology.rho_crit*structs.cosmology.Omega_m
        rho_delta = CLUSTER_DELTA_HALO*rho_m
        # The cb density normalizes the mass function (section header).
        rho_hmf = structs.cosmology.rho_crit*cosmo3D.omega_halo_field()

        lnM_min = math.log(structs_cluster.cluster.m[structs.RANGE_MIN])
        lnM_max = math.log(structs_cluster.cluster.m[structs.RANGE_MAX])
        half_width = 0.5*(lnM_max - lnM_min)
        mid = 0.5*(lnM_max + lnM_min)

        for q in range(n_mass):
            lnM = mid + half_width*cl_.gl[0, q]
            m = math.exp(lnM)

            cl_.mass_node[MN_LNM, q] = lnM
            cl_.mass_node[MN_M, q] = m
            cl_.mass_node[MN_WEIGHT, q] = half_width*cl_.gl[1, q]*(rho_hmf/m)
            cl_.mass_node[MN_MU_MASS, q] = mor_mean_mass_part(lnM)
            cl_.mass_node[MN_RDELTA, q] = math.pow(3./(4.0*math.pi)*(m/rho_delta), 1./3.)

            # Y1 selection, mass part: b_s0 (M/M_piv)^b_s1
            selection_mass = 1.0
            if selection_y1:
                selection_mass = (structs_cluster.cluster.selection[0]*
                                  math.pow(m/structs_cluster.cluster.mor_pivot_mass,
                                           structs_cluster.cluster.selection[1]))
            cl_.mass_node[MN_SEL_MASS, q] = selection_mass

        # --- 2e. PER a ROW: REDSHIFT AND SELECTION FACTORS --- (C lines 1609-1625)
        for r in range(n_rows):
            a = cl_.a_first + r*h
            z = 1.0/a - 1.0

            cl_.a_row[AR_A, r] = a
            cl_.a_row[AR_Z, r] = z
            cl_.a_row[AR_MU_Z, r] = mor_mean_redshift_part(z)

            # Y1 selection, redshift part: ((1 + z)/(1 + z_piv))^b_s2
            selection_z = 1.0
            if selection_y1:
                selection_z = math.pow((1.0 + z)/structs_cluster.cluster.mor_pivot_1pz,
                                       structs_cluster.cluster.selection[2])
            cl_.a_row[AR_SEL_Z, r] = selection_z

        # --- 2f. PER (a ROW, MASS NODE): THREADED OVER THE a ROWS --- (C lines 1627-1685)
        # OpenMP: parallel for schedule(static) over r (C line 1628)
        for r in range(n_rows):
            a = cl_.a_row[AR_A, r]
            mu_z = cl_.a_row[AR_MU_Z, r]
            selection_z = cl_.a_row[AR_SEL_Z, r]

            # Tinker 2010 parameters of this a row at alpha = 0.368 (read only
            # when alpha_fixed; halo.c's fnu builds its own from a)
            tinker = cluster_tinker_params_fixed(a)

            # per-node rows of this a row (restrict: distinct rows)
            dn_q = cl_.a_node[r, AN_DN]
            bias_q = cl_.a_node[r, AN_BIAS]
            mu_q = cl_.a_node[r, AN_MU]
            inv_sig_q = cl_.a_node[r, AN_INV_SIG]
            dn_1h_q = cl_.a_node[r, AN_DN_1H]
            conc_q = cl_.a_node[r, AN_CONC]
            ln1c_q = cl_.a_node[r, AN_LN1C]
            rs_q = cl_.a_node[r, AN_RS]
            lnrs_q = cl_.a_node[r, AN_LNRS]

            for q in range(n_mass):
                m = cl_.mass_node[MN_M, q]
                nu = CLUSTER_DELTA_C/math.sqrt(cosmo3D.sigma2(m, a))

                # Tinker 2010 f(nu): alpha = 0.368 (the DES convention) or
                # halo.c's alpha(a) of Eq. 7 (cluster.hmf_alpha_mode)
                f_nu = cluster_tinker_fnu(nu, tinker) if alpha_fixed else halo.fnu(nu, a)

                # quadrature weight x dn/dlnM, in halo.c's order: the a-free
                # factor, then dln nu/dln M, then f(nu), then nu
                dn = cl_.mass_node[MN_WEIGHT, q]*halo.dlognudlogm(m, a)*f_nu*nu

                # halo bias, times the Y1 selection factor S (1 otherwise)
                bias = halo.hb1nu(nu, a)*cl_.mass_node[MN_SEL_MASS, q]*selection_z

                # <ln lambda|M, z> and 1/(sqrt 2 sigma) at that mean
                mu = cl_.mass_node[MN_MU_MASS, q] + mu_z

                # NFW profile: c, ln(1 + c), m(c) = ln(1 + c) - c/(1 + c), r_s
                c = halo.conc(m, a)
                ln1c = math.log1p(c)
                m_c = ln1c - c/(1.0 + c)
                r_s = cl_.mass_node[MN_RDELTA, q]/c

                dn_q[q] = dn
                bias_q[q] = bias
                mu_q[q] = mu
                inv_sig_q[q] = mor_inv_sqrt2_sigma(mu)
                dn_1h_q[q] = dn*(m/rho_m)/m_c
                conc_q[q] = c
                ln1c_q[q] = ln1c
                rs_q[q] = r_s
                lnrs_q[q] = math.log(r_s)

        # --- 2g. THE FILL: (RICHNESS BIN, a ROW) PAIRS COLLAPSED AND THREADED --- (C lines 1687-1740)
        # OpenMP: parallel for collapse(2) schedule(static) over (nl, r) (C line 1688)
        for nl in range(nl_bins):
            for r in range(n_rows):
                lnlam_min = cl_.lnlam[0, nl]
                lnlam_max = cl_.lnlam[1, nl]

                dn_q = cl_.a_node[r, AN_DN]
                bias_q = cl_.a_node[r, AN_BIAS]
                mu_q = cl_.a_node[r, AN_MU]
                inv_sig_q = cl_.a_node[r, AN_INV_SIG]
                dn_1h_q = cl_.a_node[r, AN_DN_1H]

                # the 1-halo weights are kept on the a nodes only (not the pads)
                i_node = r - cl_.pad_lo
                has_w1h = int(i_node >= 0 and i_node < n_a)
                w = None
                if has_w1h:
                    w = cl_.w1h[nl, i_node]

                n_sum = 0.0  # sum_q dn_q P_q        -> n_nl(a)
                b_sum = 0.0  # sum_q dn_q P_q b_q    -> b_nl(a) n_nl(a)

                for q in range(n_mass):
                    # P(nl|M_q, z): the erf arguments at the two richness edges
                    x_min = (lnlam_min - mu_q[q])*inv_sig_q[q]
                    x_max = (lnlam_max - mu_q[q])*inv_sig_q[q]
                    prob = richness_bin_probability(x_min, x_max)

                    # node q's share of n_nl(a)
                    dn_prob = dn_q[q]*prob
                    n_sum += dn_prob
                    b_sum += dn_prob*bias_q[q]

                    if has_w1h:
                        w[q] = dn_1h_q[q]*prob

                # the density floor (CONSTANTS) guards the two ratios
                n_norm = max(n_sum, CLUSTER_N_FLOOR)  # fmax

                cl_.ln_n[nl, r] = math.log(n_norm)
                cl_.bias[nl, r] = b_sum/n_norm

                if has_w1h:
                    inv_n = 1.0/n_norm
                    for q in range(n_mass):
                        w[q] *= inv_n

        # --- 2h. NATURAL SPLINES IN a ACROSS THE PADDED ROWS --- (C lines 1742-1746)
        for nl in range(nl_bins):
            basics.spline_coeffs_uniform(cl_.ln_n[nl], n_rows, h, cl_.ln_n_curv[nl])
            basics.spline_coeffs_uniform(cl_.bias[nl], n_rows, h, cl_.bias_curv[nl])

        # --- 2i. CACHE TAGS: THE INPUTS THE TABLES NOW HOLD --- (C lines 1748-1749)
        cluster_keys_stamp(cl_.cache)


# Spline read on the padded a grid of cl_ (a inside [a_lo, a_hi]).
def cluster_a_spline(y: np.ndarray, curv: np.ndarray, a: float) -> float:
    """The spline read of a table of cl_ (ln n_nl or b_nl) at a on the padded a grid.

    Translates: cosmolike/halo_cluster.c#cluster_a_spline (3ab49b0)

    y: [n_rows] node values; curv: [n_rows] spline coefficients; a: scale factor.
    Returns the spline's value at a.
    """
    # The interval, clamped onto the grid (a rounding guard at a_hi), then the read (C lines 1761-1773).
    h = cl_.a_lim[2]
    r = (a - cl_.a_first)/h

    # interval index, clamped onto the grid (a rounding guard at a_hi)
    j = int(r)
    if j > cl_.n_rows - 2:
        j = cl_.n_rows - 2
    if j < 0:
        j = 0

    return spline_horner(y, curv, j, (r - j)*h, h)


# ---------------------------------------------------------------------------
# n_nl(a), eq (16) inner integrals (cluster_mass_tables header): the
# comoving number density of clusters in richness bin nl.
# ---------------------------------------------------------------------------
def ncl_richness(a: float, nl: int) -> float:
    """n_nl(a), eq (16) inner integrals: the comoving number density of clusters in richness bin nl.

    Translates: cosmolike/halo_cluster.c#ncl_richness (3ab49b0)

    a: scale factor; nl: richness bin, 0 <= nl < cluster.richness_nbin (aborts otherwise).
    Returns n_nl(a) in (c/H0)^-3; 0 outside the a grid; the density floor where the bin is empty.
    """
    # The bin check (C lines 1794-1797).
    if nl < 0 or nl > structs_cluster.cluster.richness_nbin - 1:
        log.log_fatal("error in selecting richness bin nl = %d", nl)
        raise SystemExit(1)

    # The table, then the read (C lines 1799-1805).
    cluster_mass_tables()

    if a < cl_.a_lim[0] or a > cl_.a_lim[1]:
        return 0.0

    return math.exp(cluster_a_spline(cl_.ln_n[nl], cl_.ln_n_curv[nl], a))


# ---------------------------------------------------------------------------
# b_nl(a), eq (21) (Y1 eq 16 with the Y1 selection bias): the linear bias
# of clusters in richness bin nl (cluster_mass_tables header).
# ---------------------------------------------------------------------------
def bcl_richness(a: float, nl: int) -> float:
    """b_nl(a), eq (21) (Y1 eq 16 with the Y1 selection bias): the linear bias of clusters in richness bin nl.

    Translates: cosmolike/halo_cluster.c#bcl_richness (3ab49b0)

    a: scale factor; nl: richness bin, 0 <= nl < cluster.richness_nbin (aborts otherwise).
    Returns b_nl(a), dimensionless; 0 outside the a grid.
    """
    # The bin check (C lines 1825-1828).
    if nl < 0 or nl > structs_cluster.cluster.richness_nbin - 1:
        log.log_fatal("error in selecting richness bin nl = %d", nl)
        raise SystemExit(1)

    # The table, then the read (C lines 1830-1836).
    cluster_mass_tables()

    if a < cl_.a_lim[0] or a > cl_.a_lim[1]:
        return 0.0

    return cluster_a_spline(cl_.bias[nl], cl_.bias_curv[nl], a)


# ============================================================================
# [SECTION] ONE-HALO CLUSTER-MATTER POWER SPECTRUM
# ============================================================================
#
#   P1h_nl(k, a) = int dlnM (dn/dlnM) P(nl|M) (M/rho_m) u(k|M, a) / n_nl(a)
#               = sum_q W_nl(a, q) u m(c)(k r_s,q)        (eq 22)
#
# with the 1-halo weights W of the fill (they carry dn/dlnM, P, M/rho_m,
# 1/m(c) and 1/n_nl) and the NFW kernel u m(c) of the NFW section. No bias,
# no selection factor: the 1-halo term is the halo's own mass profile.
# At k -> 0, u -> 1 and P1h -> <M>/rho_m of the bin.
#
# Table: ln P1h_nl on (a node i, ln k node c), exact at every node:
#
#   a nodes     the n_a nodes of the fill (no pads)
#   ln k nodes  uniform, spacing = the p_gm coarse step on the p_gm dense
#               grid (Ntable.N_k_nlin nodes on [ln limits.k_cH0[RANGE_MIN],
#               ln limits.k_cH0[RANGE_MAX]]; step Ntable.halo_nk_step,
#               halved at high_def_integration 1, 1 from 2 on) divided by
#               CLUSTER_K_REFINE (CONSTANTS: why), plus
#               Ntable.halo_spline_pad pads beyond each end
#
# Reads: natural cubic spline in ln k on each of the two bracketing a
# rows, linear in a between them, then exp. Below ln k_min the value at
# k_min (P1h is flat there: u = 1 - O((k r_Delta)^2)); above the last
# ln k node, ln P1h continued linearly in ln k with the slope of the last
# interval (P1h falls as a power law once every halo is resolved).
#
# Loop levels:
#
#   per refill, per a node i      the active mass nodes (weight above
#     (pass A)                    CLUSTER_1H_SKIP of the row in some bin)
#                                 and their c, ln(1 + c), r_s, ln r_s,
#                                 W_nl(a_i, q) compacted
#   per (i, k node), threaded     um = u m(c) per active node, shared by
#     (pass B)                    every richness bin: sum_q W_nl um (the
#                                 kernel four nodes per SIMDe vector,
#                                 cluster_nfw_um4; the sums in node order)
#   per (nl, i), threaded         the spline coefficients in ln k
#     (pass C)
#
# Cache invalidation: as the fill (cluster_keys_differ); rebuild on
# Ntable.random or cluster.random_model.
# (C lines 1841-1883)

# rows of p1h_.node[i]: per (a node i, active mass node j) (C lines 1885-1892)
PN_CONC = 0   # c
PN_LN1C = 1   # ln(1 + c)
PN_RS = 2     # r_s
PN_LNRS = 3   # ln r_s
PN_NROWS = 4


class p1h_struct:
    """The anonymous static struct of the p1h_ table (C lines 1894-1912); the C's `= {0}` is the zero fields."""

    def __init__(self) -> None:
        self.cache: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)  # tags, as cl_.cache
        self.nl_bins: int = 0          # richness bins of the allocation
        self.n_mass: int = 0           # mass nodes of the fill
        self.n_a: int = 0              # a nodes of the fill
        self.n_k: int = 0              # ln k nodes, pads included
        self.k_last: int = 0           # index of the last node inside the range (the pads start after it)
        self.lnk_first: float = 0.0    # ln k of node 0
        self.dlnk: float = 0.0         # ln k spacing
        self.lnk_min: float = 0.0      # ln limits.k_cH0[RANGE_MIN]: reads clamp below
        self.lnk_last: float = 0.0     # ln k of node k_last: reads extrapolate above
        self.ln_p = None               # double***: [nl][n_a][n_k] ln P1h
        self.curv = None               # double***: [nl][n_a][n_k] spline coefficients in ln k
        self.node = None               # double***: [n_a][PN_NROWS][n_mass] profile of active nodes
        self.weight = None             # double***: [n_a][n_mass][nl] W of active nodes, bins last
        self.n_active = None           # int*: [n_a] active mass nodes per a node
        self.k_warned: int = 0         # 1 once the coverage warning was printed


p1h_ = p1h_struct()


# ln k spacing of the P1h nodes (section header).
def cluster_p1h_lnk_spacing() -> float:
    """The ln k spacing of the P1h nodes: halo.c's p_gm coarse step on its dense grid, divided by CLUSTER_K_REFINE.

    Translates: cosmolike/halo_cluster.c#cluster_p1h_lnk_spacing (3ab49b0)

    Returns the ln k spacing.
    """
    # The dense grid's spacing (C lines 1918-1919).
    dlnk_dense = ((math.log(structs.limits.k_cH0[structs.RANGE_MAX]) -
                   math.log(structs.limits.k_cH0[structs.RANGE_MIN]))
                  /(float(structs.Ntable.N_k_nlin) - 1.0))

    accuracy = abs(structs.Ntable.high_def_integration)

    # p_gm's coarse step on its dense grid (C lines 1923-1936)
    if 0 == accuracy:
        k_step = structs.Ntable.halo_nk_step
    elif 1 == accuracy:
        k_step = int(structs.Ntable.halo_nk_step/2)  # C's int division, truncated toward zero
    else:
        k_step = 1
    if k_step < 1:
        k_step = 1

    return k_step*dlnk_dense/CLUSTER_K_REFINE


# ---------------------------------------------------------------------------
# Fills p1h_ (section header), refilling the fill first. Same thread
# rule as cluster_mass_tables: the first call after a key changed runs
# outside any parallel region (cluster_warmup).
# ---------------------------------------------------------------------------
def cluster_p1h_table() -> None:
    """Fills the static table p1h_: ln P1h_nl on (a node, ln k node) and its splines in ln k, refilling cl_ first;
    rebuilds and refills only when a cache key changed.

    Translates: cosmolike/halo_cluster.c#cluster_p1h_table (3ab49b0)

    Returns nothing.
    """
    # the 1-halo weights (and the a grid) this table is built from (C line 1950)
    cluster_mass_tables()

    rebuilt = 0

    # --- 1. REBUILD: SIZES, ALLOCATIONS, THE ln k GRID, THE NFW TABLE --- (C lines 1954-1996)
    if (p1h_.ln_p is None or
            basics.fdiff2(p1h_.cache[1], structs.Ntable.random) or
            basics.fdiff2(p1h_.cache[2], structs_cluster.cluster.random_model)):
        if p1h_.ln_p is not None:
            # free(p1h_.ln_p) ... free(p1h_.n_active): nothing in Python
            p1h_.ln_p = None
            p1h_.curv = None
            p1h_.node = None
            p1h_.weight = None
            p1h_.n_active = None

        K_PAD = structs.Ntable.halo_spline_pad

        p1h_.nl_bins = cl_.nl_bins
        p1h_.n_mass = cl_.n_mass
        p1h_.n_a = cl_.n_a

        # uniform ln k nodes from ln k_min (node K_PAD) past ln k_max (node
        # k_last), K_PAD pads beyond each end
        p1h_.dlnk = cluster_p1h_lnk_spacing()
        p1h_.lnk_min = math.log(structs.limits.k_cH0[structs.RANGE_MIN])

        lnk_span = math.log(structs.limits.k_cH0[structs.RANGE_MAX]) - p1h_.lnk_min
        n_inside = int(math.ceil(lnk_span/p1h_.dlnk)) + 1

        p1h_.n_k = n_inside + 2*K_PAD
        p1h_.k_last = K_PAD + n_inside - 1
        p1h_.lnk_first = p1h_.lnk_min - K_PAD*p1h_.dlnk
        p1h_.lnk_last = p1h_.lnk_first + p1h_.k_last*p1h_.dlnk

        p1h_.ln_p = basics.malloc3d(p1h_.nl_bins, p1h_.n_a, p1h_.n_k)
        p1h_.curv = basics.malloc3d(p1h_.nl_bins, p1h_.n_a, p1h_.n_k)
        p1h_.node = basics.malloc3d(p1h_.n_a, PN_NROWS, p1h_.n_mass)
        p1h_.weight = basics.malloc3d(p1h_.n_a, p1h_.n_mass, p1h_.nl_bins)
        p1h_.n_active = basics.malloc1d_int(p1h_.n_a)

        # the private NFW f, G table (a threaded build: serial context here)
        cluster_nfw_table()

        rebuilt = 1

    # --- 2. REFILL --- (C lines 1998-2191)
    if 1 == rebuilt or cluster_keys_differ(p1h_.cache):
        nl_bins = p1h_.nl_bins
        n_mass = p1h_.n_mass
        n_a = p1h_.n_a
        n_k = p1h_.n_k

        # --- 2a. GUARDS --- (C lines 2006-2026)
        # the rows read the NFW kernel directly (as halo.c's p_gm)
        if structs.like.halo_model[3] != halo.HALO_PROFILE_NFW:
            log.log_fatal("like.halo_model[3] = %d not supported", structs.like.halo_model[3])
            raise SystemExit(1)
        cluster_nfw_table()
        cluster_nfw_check()

        # the Limber integrals reach k = (l + 1/2)/f_K(chi) up to l = LMAX at
        # the near edge of the cluster support; beyond the last node ln P1h
        # is extrapolated (section header), so say so once
        k_limber_max = (structs.Ntable.LMAX + 0.5)/cosmo3D.f_K(cosmo3D.chi(cl_.a_lim[1]))
        if math.log(k_limber_max) > p1h_.lnk_last and 0 == p1h_.k_warned:
            log.log_warn("P1h cluster table ends at k = %g (c/H0)^-1 below the Limber "
                         "k_max = %g of the cluster support: extrapolated as a power "
                         "law (raise limits.k_cH0[RANGE_MAX] to tabulate it)",
                         math.exp(p1h_.lnk_last), k_limber_max)
            p1h_.k_warned = 1

        # PHYSICAL DERIVATION & LOGIC FLOW (the section header)
        #   1. per a node: keep the mass nodes that carry weight, with their
        #      NFW factors c, ln(1 + c), r_s, ln r_s and W_nl of every bin
        #   2. per (a node, k node): um = u m(c)(k r_s) of each kept node,
        #      P1h_nl = sum W_nl um for every bin at once
        #   3. per (bin, a node): natural spline of ln P1h in ln k
        # (C lines 2028-2033)

        # --- 2b. PASS A: ACTIVE MASS NODES OF EACH a NODE --- (C lines 2035-2070)
        # OpenMP: parallel for schedule(static) over i (C line 2036)
        for i in range(n_a):
            r = cl_.pad_lo + i  # the padded row of the fill

            # weight sum of the row, per bin: the scale of the skip test
            row_sum = np.zeros(structs.MAX_SIZE_ARRAYS)
            for nl in range(nl_bins):
                row_sum[nl] = 0.0
                for q in range(n_mass):
                    row_sum[nl] += cl_.w1h[nl, i, q]

            j = 0  # compacted index of the active nodes
            for q in range(n_mass):
                active = 0
                for nl in range(nl_bins):
                    if cl_.w1h[nl, i, q] > CLUSTER_1H_SKIP*row_sum[nl]:
                        active = 1

                if 1 == active:
                    p1h_.node[i, PN_CONC, j] = cl_.a_node[r, AN_CONC, q]
                    p1h_.node[i, PN_LN1C, j] = cl_.a_node[r, AN_LN1C, q]
                    p1h_.node[i, PN_RS, j] = cl_.a_node[r, AN_RS, q]
                    p1h_.node[i, PN_LNRS, j] = cl_.a_node[r, AN_LNRS, q]
                    for nl in range(nl_bins):
                        p1h_.weight[i, j, nl] = cl_.w1h[nl, i, q]
                    j += 1
            p1h_.n_active[i] = j

        # --- 2c. PASS B: (a NODE, k NODE) PAIRS COLLAPSED AND THREADED --- (C lines 2072-2178)
        # OpenMP: parallel for collapse(2) schedule(static) over (i, c) (C line 2073)
        for i in range(n_a):
            for c in range(n_k):
                lnk = p1h_.lnk_first + c*p1h_.dlnk
                k = math.exp(lnk)

                n_active = int(p1h_.n_active[i])
                conc = p1h_.node[i, PN_CONC]  # restrict
                ln1c = p1h_.node[i, PN_LN1C]  # restrict
                r_s = p1h_.node[i, PN_RS]     # restrict
                lnrs = p1h_.node[i, PN_LNRS]  # restrict

                # sum_q W_nl um, all bins at once (one kernel call per node)
                sum = np.zeros(structs.MAX_SIZE_ARRAYS)
                for nl in range(nl_bins):
                    sum[nl] = 0.0

                # Evaluate the kernel in sum_q W_nl*um on
                # four active nodes j, j+1, j+2, j+3 per step (one per lane of a
                # v4d; cluster_nfw_um4 = cluster_nfw_um on each lane, bitwise).
                # Only the kernel is vectorized: its four values go back to a
                # plain double[4] and enter the sums one node at a time, in the
                # order j, j+1, j+2, j+3 of the reference loop, so every sum[nl]
                # adds the same terms in the same order and the table is bitwise
                # the reference's. (halo.c's spectra keep one partial sum per
                # lane instead, which changes the last digits of the sums; here
                # the sums are nl_bins multiply-adds per node next to a kernel
                # with two sines, so keeping the scalar order costs nothing.)

                # k and ln k of this column in all four lanes (set1 copies one
                # scalar into every lane)
                vk = simde.simde_mm256_set1_pd(k)      # k
                vlnk = simde.simde_mm256_set1_pd(lnk)  # ln k

                # The vector loop over four active nodes at a time (C lines 2112-2148).
                j = 0
                while j <= n_active-4:
                    # the four arguments of cluster_nfw_um at nodes j..j+3; scalar:
                    #   cluster_nfw_um(conc[j], k*r_s[j], lnk + lnrs[j], ln1c[j])

                    # c, the concentrations of nodes j..j+3 (loadu reads four
                    # consecutive doubles from memory into the lanes)
                    vconc = simde.simde_mm256_loadu_pd(conc[j:])

                    # r_s of nodes j..j+3
                    vrs = simde.simde_mm256_loadu_pd(r_s[j:])

                    # x = k r_s
                    vkrs = simde.simde_mm256_mul_pd(vk, vrs)

                    # ln r_s of nodes j..j+3
                    vlnrs = simde.simde_mm256_loadu_pd(lnrs[j:])

                    # ln x = ln k + ln r_s
                    vlnkrs = simde.simde_mm256_add_pd(vlnk, vlnrs)

                    # ln(1 + c) of nodes j..j+3
                    vln1c = simde.simde_mm256_loadu_pd(ln1c[j:])

                    # um = u m(c) at nodes j..j+3
                    vum = cluster_nfw_um4(vconc, vkrs, vlnkrs, vln1c)

                    # the four kernel values to a plain double[4] (storeu writes
                    # the four lanes to memory)
                    um = np.zeros(4)
                    simde.simde_mm256_storeu_pd(um, vum)

                    # scalar: sum[nl] += w[nl]*um, node by node in the reference
                    # order (lane 0 is node j, lane 3 is node j+3)
                    for lane in range(4):
                        w = p1h_.weight[i, j + lane]  # restrict
                        for nl in range(nl_bins):
                            sum[nl] += w[nl]*um[lane]
                    j += 4

                # scalar tail: n_active not a multiple of four (the reference
                # loop's body on the leftover nodes) (C lines 2150-2160)
                while j < n_active:
                    um = cluster_nfw_um(conc[j], k*r_s[j], lnk + lnrs[j],
                                        ln1c[j])

                    w = p1h_.weight[i, j]  # restrict
                    for nl in range(nl_bins):
                        sum[nl] += w[nl]*um
                    j += 1

                # The NaN check and the log of each bin's sum (C lines 2162-2176).
                for nl in range(nl_bins):
                    if math.isnan(sum[nl]):
                        log.log_fatal("NaN in the 1-halo cluster sum at ln k = %g", lnk)
                        raise SystemExit(1)

                    # u > 0 for the truncated NFW, so the sum is positive whenever
                    # the bin holds any weight; an empty bin (every weight 0) is
                    # held at the smallest double, P1h ~ 0, instead of ln 0
                    p1h = sum[nl]
                    if not (p1h > 0.0):
                        p1h = sys.float_info.min  # DBL_MIN
                    p1h_.ln_p[nl, i, c] = math.log(p1h)

        # --- 2d. PASS C: NATURAL SPLINES IN ln k --- (C lines 2180-2187)
        # OpenMP: parallel for collapse(2) schedule(static) over (nl, i) (C line 2181)
        for nl in range(nl_bins):
            for i in range(n_a):
                basics.spline_coeffs_uniform(p1h_.ln_p[nl, i], n_k, p1h_.dlnk,
                                             p1h_.curv[nl, i])

        # --- 2e. CACHE TAGS --- (C lines 2189-2190)
        cluster_keys_stamp(p1h_.cache)


# ln P1h of richness bin nl on a node i at ln k (inside [ln k_min,
# ln k_last] after the caller's clamp), plus the linear continuation
# beyond ln k_last by lnk_beyond.
def cluster_p1h_row(nl: int, i: int, lnk: float, lnk_beyond: float) -> float:
    """ln P1h of richness bin nl on a node i at ln k, plus the linear continuation beyond the last ln k node.

    Translates: cosmolike/halo_cluster.c#cluster_p1h_row (3ab49b0)

    nl: richness bin; i: a node; lnk: ln k, clamped to [ln k_min, ln k_last]; lnk_beyond: ln k - ln k_last above the
    table, else 0.
    Returns ln P1h.
    """
    # The row, the interval, and the spline read (C lines 2205-2217).
    y = p1h_.ln_p[nl, i]
    curv = p1h_.curv[nl, i]
    h = p1h_.dlnk

    r = (lnk - p1h_.lnk_first)/h

    j = int(r)
    if j > p1h_.n_k - 2:
        j = p1h_.n_k - 2

    ln_p = spline_horner(y, curv, j, (r - j)*h, h)

    # The power-law continuation above the table (C lines 2219-2224).
    if lnk_beyond > 0.0:
        # slope d ln P1h/d ln k of the last interval inside the range
        jl = p1h_.k_last
        ln_p += lnk_beyond*(y[jl] - y[jl-1])/h

    return ln_p


# ---------------------------------------------------------------------------
# P1h_nl(k, a), eq (22): the one-halo cluster-matter power spectrum of
# richness bin nl (section header).
# ---------------------------------------------------------------------------
def pcm_1h_richness(k: float, a: float, nl: int) -> float:
    """P1h_nl(k, a), eq (22): the one-halo cluster-matter power spectrum of richness bin nl; flat below k_min, a
    power law above the table, linear in a between nodes.

    Translates: cosmolike/halo_cluster.c#pcm_1h_richness (3ab49b0)

    k: wavenumber in (c/H0)^-1; a: scale factor; nl: richness bin, 0 <= nl < cluster.richness_nbin (aborts
    otherwise).
    Returns P1h_nl(k, a) in (c/H0)^3; 0 outside the a grid.
    """
    # The bin check, the table, the a range (C lines 2245-2256).
    if nl < 0 or nl > structs_cluster.cluster.richness_nbin - 1:
        log.log_fatal("error in selecting richness bin nl = %d", nl)
        raise SystemExit(1)

    cluster_p1h_table()

    if a < cl_.a_lim[0] or a > cl_.a_lim[1]:
        return 0.0

    # --- a: node i and fraction t_a (linear between the two rows) --- (C lines 2258-2263)
    ra = (a - cl_.a_lim[0])/cl_.a_lim[2]
    i = int(ra)
    if i > p1h_.n_a - 2:
        i = p1h_.n_a - 2
    t_a = ra - i

    # --- ln k: flat below k_min, power-law continuation above k_last --- (C lines 2265-2274)
    lnk = math.log(k)
    lnk_beyond = 0.0
    if lnk < p1h_.lnk_min:
        lnk = p1h_.lnk_min
    elif lnk > p1h_.lnk_last:
        lnk_beyond = lnk - p1h_.lnk_last
        lnk = p1h_.lnk_last

    # The two rows, linear in a (C lines 2276-2279).
    ln_p_lo = cluster_p1h_row(nl, i, lnk, lnk_beyond)
    ln_p_hi = cluster_p1h_row(nl, i + 1, lnk, lnk_beyond)

    return math.exp(ln_p_lo + t_a*(ln_p_hi - ln_p_lo))


# ---------------------------------------------------------------------------
# cluster_load_pairs4: two neighbouring table values per lane, regrouped.
#
# A spline read needs the two nodes that bracket its point: (y_j, y_{j+1})
# and (c_j, c_{j+1}). They sit side by side in memory, so one 16-byte
# load per lane fetches a pair; the four pairs are then regrouped into a
# v4d of left values and a v4d of right values. This is the memory access
# of cluster_nfw_read4 with one difference: there the four lanes read one
# table row at four indices, here each lane has its own row as well (its
# own a node), so the caller passes the four addresses.
#
# Why no gather instruction (the limber_fill_interp idiom of cosmo2D.c):
# a gather takes one base address, and the lanes read different rows;
# paired loads also fetch both neighbours at once.
# ---------------------------------------------------------------------------
def cluster_load_pairs4(left_node: list, vleft: v4d, vright: v4d) -> None:
    """Loads two neighbouring table values per lane from four addresses and regroups them into the left and right
    values on four lanes.

    Translates: cosmolike/halo_cluster.c#cluster_load_pairs4 (3ab49b0)

    left_node: four views, each starting at its lane's left value; vleft: output, left_node[l][0] on lane l, written
    in place; vright: output, left_node[l][1] on lane l, written in place.
    Returns nothing.
    """
    # the pair of each lane, one two-double load each (loadu reads two
    # consecutive doubles from memory into a v2d) (C lines 2304-2309)
    vpair0 = simde.simde_mm_loadu_pd(left_node[0])  # lane 0's pair
    vpair1 = simde.simde_mm_loadu_pd(left_node[1])  # lane 1's pair
    vpair2 = simde.simde_mm_loadu_pd(left_node[2])  # lane 2's pair
    vpair3 = simde.simde_mm_loadu_pd(left_node[3])  # lane 3's pair

    # unpacklo takes the first double of each pair, unpackhi the second (C lines 2311-2323)

    # the left values of lanes 0,1
    vleft_low = simde.simde_mm_unpacklo_pd(vpair0, vpair1)

    # the left values of lanes 2,3
    vleft_high = simde.simde_mm_unpacklo_pd(vpair2, vpair3)

    # the right values of lanes 0,1
    vright_low = simde.simde_mm_unpackhi_pd(vpair0, vpair1)

    # the right values of lanes 2,3
    vright_high = simde.simde_mm_unpackhi_pd(vpair2, vpair3)

    # the left values on all four lanes (set_m128d joins the halves, low
    # first) (C lines 2325-2330)
    vleft[:] = simde.simde_mm256_set_m128d(vleft_high, vleft_low)

    # the right values on all four lanes
    vright[:] = simde.simde_mm256_set_m128d(vright_high, vright_low)


# ---------------------------------------------------------------------------
# cluster_spline_horner4: spline_horner on four lanes, the house
# natural-spline read
#
#   S(x_j + t) = y_j + t (b + t (c_j + t d)),
#   b = (y_{j+1} - y_j)/h - h (c_{j+1} + 2 c_j)/3,  d = (c_{j+1} - c_j)/(3 h)
#
# with lane l holding one read: its own interval (the caller loaded y_j,
# y_{j+1}, c_j, c_{j+1} of that interval into lane l) and its own offset t.
#
# Why it is bitwise spline_horner: the same operations in the same order,
# the divisions kept as divisions (a vector division rounds as the scalar
# one does), and the three multiply-adds of the Horner form fused
# (cluster_fmadd4), as the compiler fuses the scalar expression. In b,
# c_{j+1} + 2 c_j is the same double fused or not (2 c_j is exact), and
# neither difference of b has a product as a direct operand, so nothing
# else can fuse.
# ---------------------------------------------------------------------------
def cluster_spline_horner4(vy0: v4d, vy1: v4d, vc0: v4d, vc1: v4d, vt: v4d, h: float) -> v4d:
    """spline_horner on four lanes, each lane its own interval and offset, bitwise the scalar read on each lane.

    Translates: cosmolike/halo_cluster.c#cluster_spline_horner4 (3ab49b0)

    vy0: y_j of each lane; vy1: y_{j+1}; vc0: c_j = S''(x_j)/2; vc1: c_{j+1}; vt: offset t from x_j of each lane,
    0 <= t <= h; h: grid spacing.
    Returns S(x_j + t) on each lane.
    """
    # h, 2, 3 and 3 h in all four lanes (set1 copies one scalar into every
    # lane; 3.0*h is the scalar path's product, computed once) (C lines 2361-2366)
    vh = simde.simde_mm256_set1_pd(h)
    vtwo = simde.simde_mm256_set1_pd(2.0)
    vthree = simde.simde_mm256_set1_pd(3.0)
    v3h = simde.simde_mm256_set1_pd(3.0*h)

    # scalar: b = (y[j+1] - y[j])/h - h*(curv[j+1] + 2.0*curv[j])/3.0 (C lines 2368-2389)

    # y_{j+1} - y_j
    vdy = simde.simde_mm256_sub_pd(vy1, vy0)

    # (y_{j+1} - y_j)/h, the chord slope
    vslope = simde.simde_mm256_div_pd(vdy, vh)

    # 2 c_j
    vtwo_c0 = simde.simde_mm256_mul_pd(vtwo, vc0)

    # c_{j+1} + 2 c_j
    vcsum = simde.simde_mm256_add_pd(vc1, vtwo_c0)

    # h (c_{j+1} + 2 c_j)
    vh_csum = simde.simde_mm256_mul_pd(vh, vcsum)

    # h (c_{j+1} + 2 c_j)/3
    vcurv_term = simde.simde_mm256_div_pd(vh_csum, vthree)

    # b
    vb = simde.simde_mm256_sub_pd(vslope, vcurv_term)

    # scalar: d = (curv[j+1] - curv[j])/(3.0*h) (C lines 2391-2397)

    # c_{j+1} - c_j
    vdc = simde.simde_mm256_sub_pd(vc1, vc0)

    # d
    vd = simde.simde_mm256_div_pd(vdc, v3h)

    # scalar: y[j] + t*(b + t*(curv[j] + t*d)), innermost bracket first,
    # each t*(..) + .. fused (C lines 2399-2409)

    # c_j + t d
    vinner = cluster_fmadd4(vt, vd, vc0)

    # b + t (c_j + t d)
    vouter = cluster_fmadd4(vt, vinner, vb)

    # y_j + t (b + t (c_j + t d))
    return cluster_fmadd4(vt, vouter, vy0)


# ---------------------------------------------------------------------------
# P1h_nl at n points and every richness bin in one call:
#
#   out[nl][q] = pcm_1h_richness(k[q], a[q], nl),
#   q = 0 .. n-1,  nl = 0 .. cluster.richness_nbin - 1
#
# the read of the cluster-lensing Limber integrand, whose n points are
# the quadrature nodes of one multipole: a_q along the line of sight,
# k_q = (l + 1/2)/f_K(a_q) (C_cs_tomo_limber_work of cosmo2D_cluster.c).
#
# Why a batch: a point's place on the table does not depend on the
# richness bin. ln k, the a node i with its fraction t_a and the ln k
# interval j with its offset t are found once per point and serve every
# bin, and four points are read per SIMDe vector (one per lane of a v4d).
#
# The vector body takes the groups of four points that read the table
# the ordinary way: every a inside the a grid and every k at or below
# the last ln k node. A group with a point outside the a grid (P1h = 0)
# or above the table (the power-law continuation), and the last n % 4
# points, go through pcm_1h_richness itself. Both are the scalar read,
# so every value is bitwise pcm_1h_richness's: the same operations in
# the same order per point (cluster_spline_horner4), libm log and exp on
# every lane.
#
# Thread rule of pcm_1h_richness: the first call after a key changed must
# run outside any parallel region (cluster_warmup); after it, calls from
# threaded loops only read.
# ---------------------------------------------------------------------------
def pcm_1h_richness_fill(k: np.ndarray, a: np.ndarray, n: int, out: np.ndarray) -> None:
    """P1h_nl at n points and every richness bin in one call, four points per SIMDe vector; each value bitwise
    pcm_1h_richness's at that point.

    Translates: cosmolike/halo_cluster.c#pcm_1h_richness_fill (3ab49b0)

    k: [n] wavenumbers in (c/H0)^-1; a: [n] scale factors; n: number of points; out: [cluster.richness_nbin][>= n]
    output, P1h_nl(k_q, a_q) in (c/H0)^3 (0 outside the a grid), written in place (rows indexed out[nl][q]).
    Returns nothing.
    """
    nl_bins = structs_cluster.cluster.richness_nbin

    cluster_p1h_table()

    # --- table geometry: the numbers of pcm_1h_richness, cluster_p1h_row --- (C lines 2459-2464)
    a_lo = cl_.a_lim[0]        # first a node
    a_hi = cl_.a_lim[1]        # last a node
    lnk_min = p1h_.lnk_min     # reads clamp below
    lnk_last = p1h_.lnk_last   # reads extrapolate above
    h = p1h_.dlnk              # ln k spacing

    # the same numbers in all four lanes (set1 copies one scalar into
    # every lane) (C lines 2466-2486)

    # a_lo
    va_lo = simde.simde_mm256_set1_pd(a_lo)

    # the a spacing
    vh_a = simde.simde_mm256_set1_pd(cl_.a_lim[2])

    # n_a - 2, the index of the last a interval
    vlast_a = simde.simde_mm256_set1_pd(float(p1h_.n_a - 2))

    # ln k of node 0
    vlnk_first = simde.simde_mm256_set1_pd(p1h_.lnk_first)

    # the ln k spacing
    vh = simde.simde_mm256_set1_pd(h)

    # n_k - 2, the index of the last ln k interval
    vlast_k = simde.simde_mm256_set1_pd(float(p1h_.n_k - 2))

    # The groups of four points (C lines 2487-2639).
    q = 0
    while q <= n-4:
        # --- 1. ln k OF EACH POINT, AND THE GROUP TEST (scalar) --- (C lines 2489-2509)
        # scalar (pcm_1h_richness): 0 outside the a grid; lnk = log(k),
        # clamped to ln k_min below the table, continued as a power law above
        # ln k_last. The libm log runs per lane, as the scalar path calls it.
        lnk = np.zeros(4)
        ordinary = 1  # 1: every point of the group reads the table
        for lane in range(4):
            a_lane = a[q + lane]
            if a_lane < a_lo or a_lane > a_hi:
                ordinary = 0  # outside the a grid

            lnk_lane = math.log(k[q + lane])
            if lnk_lane < lnk_min:
                lnk_lane = lnk_min  # flat below k_min
            elif lnk_lane > lnk_last:
                ordinary = 0  # above the table
            lnk[lane] = lnk_lane

        # The scalar read for a group that leaves the table (C lines 2511-2519).
        if 0 == ordinary:
            # the scalar read for the four points of this group
            for lane in range(4):
                for nl in range(nl_bins):
                    out[nl][q + lane] = pcm_1h_richness(k[q + lane], a[q + lane], nl)
            q += 4
            continue

        # --- 2. a: NODE i AND FRACTION t_a OF EACH POINT --- (C lines 2521-2545)
        # scalar: ra = (a - a_lo)/h_a;  i = min((int) ra, n_a - 2);
        #         t_a = ra - i
        # trunc and min in double, exact for the non-negative ra of a point
        # inside the grid (cluster_nfw_pos4 header: why not a vector
        # double-to-int conversion)

        # a of points q..q+3 (loadu reads four consecutive doubles from
        # memory into the lanes)
        va = simde.simde_mm256_loadu_pd(a[q:])

        # a - a_lo
        va_offset = simde.simde_mm256_sub_pd(va, va_lo)

        # ra = (a - a_lo)/h_a, the position in a intervals
        vra = simde.simde_mm256_div_pd(va_offset, vh_a)

        # trunc(ra): round toward zero, the interval number as a double
        vra_trunc = simde.simde_mm256_round_pd(vra, simde.SIMDE_MM_FROUND_TO_ZERO)

        # i = min(trunc(ra), n_a - 2): the last-interval clamp
        vnode_a = simde.simde_mm256_min_pd(vra_trunc, vlast_a)

        # t_a = ra - i
        vt_a = simde.simde_mm256_sub_pd(vra, vnode_a)

        # --- 3. ln k: INTERVAL j AND OFFSET t OF EACH POINT --- (C lines 2547-2584)
        # scalar (cluster_p1h_row): r = (lnk - lnk_first)/h;
        #         j = min((int) r, n_k - 2);  t = (r - j)*h

        # the four clamped ln k
        vlnk = simde.simde_mm256_loadu_pd(lnk)

        # ln k - ln k of node 0
        vlnk_offset = simde.simde_mm256_sub_pd(vlnk, vlnk_first)

        # r = (ln k - ln k_first)/h, the position in ln k intervals
        vr = simde.simde_mm256_div_pd(vlnk_offset, vh)

        # trunc(r)
        vr_trunc = simde.simde_mm256_round_pd(vr, simde.SIMDE_MM_FROUND_TO_ZERO)

        # j = min(trunc(r), n_k - 2): the last-interval clamp
        vnode_k = simde.simde_mm256_min_pd(vr_trunc, vlast_k)

        # r - j
        vr_frac = simde.simde_mm256_sub_pd(vr, vnode_k)

        # t = (r - j) h, the offset from node j in ln k
        vt = simde.simde_mm256_mul_pd(vr_frac, vh)

        # i and j of each lane to plain arrays (storeu writes the four lanes
        # to memory), then to int lane by lane
        node_a = np.zeros(4)
        node_k = np.zeros(4)
        simde.simde_mm256_storeu_pd(node_a, vnode_a)
        simde.simde_mm256_storeu_pd(node_k, vnode_k)

        index_a = np.zeros(4, dtype=np.int32)  # a node i of each lane
        index_k = np.zeros(4, dtype=np.int32)  # ln k interval j of each lane
        for lane in range(4):
            index_a[lane] = int(node_a[lane])
            index_k[lane] = int(node_k[lane])

        # --- 4. EVERY RICHNESS BIN AT THESE FOUR POINTS --- (C lines 2586-2638)
        for nl in range(nl_bins):
            # where each lane reads: its interval j on its two a rows i and
            # i + 1, in ln P1h (y) and in the spline coefficients (c)
            y_lo = [None]*4  # &ln_p[nl][i][j]
            c_lo = [None]*4  # &curv[nl][i][j]
            y_hi = [None]*4  # &ln_p[nl][i + 1][j]
            c_hi = [None]*4  # &curv[nl][i + 1][j]
            for lane in range(4):
                ia = int(index_a[lane])
                jk = int(index_k[lane])

                y_lo[lane] = p1h_.ln_p[nl, ia, jk:]
                c_lo[lane] = p1h_.curv[nl, ia, jk:]
                y_hi[lane] = p1h_.ln_p[nl, ia + 1, jk:]
                c_hi[lane] = p1h_.curv[nl, ia + 1, jk:]

            # declared without a value in C; written by cluster_load_pairs4
            vy0 = np.zeros(4)  # y_j
            vy1 = np.zeros(4)  # y_{j+1}
            vc0 = np.zeros(4)  # c_j
            vc1 = np.zeros(4)  # c_{j+1}

            # scalar: ln_p_lo = cluster_p1h_row(nl, i, lnk, 0), the spline on
            # the lower a row
            cluster_load_pairs4(y_lo, vy0, vy1)
            cluster_load_pairs4(c_lo, vc0, vc1)
            vln_p_lo = cluster_spline_horner4(vy0, vy1, vc0, vc1, vt, h)

            # scalar: ln_p_hi = cluster_p1h_row(nl, i + 1, lnk, 0), the upper
            # a row
            cluster_load_pairs4(y_hi, vy0, vy1)
            cluster_load_pairs4(c_hi, vc0, vc1)
            vln_p_hi = cluster_spline_horner4(vy0, vy1, vc0, vc1, vt, h)

            # scalar: exp(ln_p_lo + t_a*(ln_p_hi - ln_p_lo)), linear in a

            # ln_p_hi - ln_p_lo
            vrise = simde.simde_mm256_sub_pd(vln_p_hi, vln_p_lo)

            # ln_p_lo + t_a (ln_p_hi - ln_p_lo), fused as the scalar sum
            vln_p = cluster_fmadd4(vt_a, vrise, vln_p_lo)

            # the four ln P1h to a plain double[4], then the libm exp of the
            # scalar path on each
            ln_p = np.zeros(4)
            simde.simde_mm256_storeu_pd(ln_p, vln_p)

            out_nl = out[nl]  # restrict
            for lane in range(4):
                out_nl[q + lane] = math.exp(ln_p[lane])
        q += 4

    # scalar tail: n not a multiple of four (C lines 2641-2646)
    while q < n:
        for nl in range(nl_bins):
            out[nl][q] = pcm_1h_richness(k[q], a[q], nl)
        q += 1


# ============================================================================
# [SECTION] WARM-UP
# ============================================================================

# ---------------------------------------------------------------------------
# Builds the lazily filled cluster tables on the calling thread, so that
# threaded loops only read them (the halo_warmup rule of halo.c): the fill
# and, when cluster lensing is in the data vector, the P1h table of this
# file (with the halo.c and cosmo3D.c tables they read: sigma2,
# dlognudlogm, tinker_alpha, u_nfw_c's table), then the selection-kernel,
# n(z) and lensing-efficiency tables of redshift_spline_cluster.c through
# one read per (cluster bin, richness bin) at the middle of the bin's
# support. nz_cluster comes after the fill: the abundance-weighted kernel
# reads n_nl. The pair maps are warmed by the interface. Does nothing
# while no cluster sample (redshift or richness bins) is set.
#
# Must be called outside any parallel region, after every cluster setter
# and cosmology update of the step.
# ---------------------------------------------------------------------------
def cluster_warmup() -> None:
    """Builds every lazily filled cluster table on the calling thread: the mass tables, the P1h table when cluster
    lensing is on, then the tables of redshift_spline_cluster.c; does nothing until the redshift and richness bins
    are set.

    Translates: cosmolike/halo_cluster.c#cluster_warmup (3ab49b0)

    Returns nothing.
    """
    # Nothing to build without a cluster sample (C lines 2672-2674).
    if structs_cluster.cluster.richness_nbin < 1 or structs_cluster.cluster.zdist_nbin < 1:
        return

    # --- 1. THIS FILE --- (C lines 2676-2683)
    cluster_mass_tables()
    # the one-halo table only enters cluster lensing (C_cs); its work
    # function warms pcm_1h_richness serially itself before its threaded
    # loops, so a run without cluster lensing skips this refill
    if 1 == structs_cluster.cluster.probe[structs_cluster.CLUSTER_PROBE_CS]:
        cluster_p1h_table()

    # --- 2. redshift_spline_cluster.c --- (C lines 2685-2696)
    for ni in range(structs_cluster.cluster.zdist_nbin):
        z_mid = 0.5*(structs_cluster.cluster.zdist_z[structs.RANGE_MIN, ni] +
                     structs_cluster.cluster.zdist_z[structs.RANGE_MAX, ni])
        a_mid = 1.0/(1.0 + z_mid)

        redshift_spline_cluster.phi_cluster(z_mid, ni)  # (void)

        for nl in range(structs_cluster.cluster.richness_nbin):
            redshift_spline_cluster.nz_cluster(z_mid, ni, nl)  # (void)
            redshift_spline_cluster.g_cluster(a_mid, ni, nl)  # (void)
