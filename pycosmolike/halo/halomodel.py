"""CosmoLike's halo model: the halo mass function, the linear halo bias, and the concentration, the Fourier transform
of the NFW profile, the halo occupation distribution of the lens galaxies, the galaxy-matter and galaxy-galaxy power
spectra built from them, and the halo-model intrinsic alignments of Fortuna et al. (2021).

Translates cosmolike/halo.h and cosmolike/halo.c (cocoa-cosmolike-core 3ab49b0). The header holds the model-option
and variance-field macros (module constants below) and declarations; no inline code. The OpenMP pragmas are comments,
and the loops run in order; GSL goes through `gsl.py`, SIMDe's intrinsics through `simde.py` (a v4d a 4-element
array, a v2d a 2-element array), and CosmoLike's logging through `log.py`, by the C names.
"""
import math
import numpy as np
from pycosmolike.numerics import gsl, log
from pycosmolike._cosmolike.cosmolike import structs
from pycosmolike.halo import halomodel_data as halo_data
from pycosmolike.numerics import basics
from pycosmolike.cosmology import background as cosmo3D


# ---------------------------------------------------------------------------
# halo.h: the model options (header lines 7-25).
# ---------------------------------------------------------------------------

# HALO BIAS OPTIONS ---------------------------
HALO_BIAS_TINKER_2010 = 0
HALO_BIAS_SHETH_MO_TORMEN_2001 = 1

# HMF OPTIONS ---------------------------------
HMF_TINKER_2010 = 0
HMF_TINKER_2008 = 1

# CONCENTRATION OPTIONS -----------------------
CONCENTRATION_BHATTACHARYA_2013 = 0
CONCENTRATION_DUFFY_2008 = 1

# HALO PROFILE OPTIONS ------------------------
HALO_PROFILE_NFW = 0

# FIELDS EXPOSED BY sigma2_field(M,a,field) -------------------------
# Both variances are available for diagnostics. Halo statistics always
# use CB: P_cb and rho_crit (Omega_m - Omega_nu), excluding neutrinos.
# MATTER uses P_lin and rho_crit Omega_m for total-matter comparisons.
HALO_FIELD_MATTER = 0
HALO_FIELD_CB = 1

M_PI_2 = 1.57079632679489661923  # pi/2 (math.h)


# Halo mass-node loops use SIMDe in both optimized and debug builds.
# Scalar kernels remain for individual-node calls and incomplete vectors.

# SIMDe vectors (simde/x86/avx2.h and fma.h, included by basics.h).
#
# A v4d holds four doubles side by side, its "lanes" 0, 1, 2, 3, and one
# simde_mm256_* call applies the same operation to all four lanes at
# once (one AVX2 register on x86-64, two NEON registers on arm64). A v2d
# holds two doubles: one half of a v4d, lanes 0,1 (the low half) or
# lanes 2,3 (the high half). Vector variables carry a v prefix. In the
# halo spectra the four lanes are four consecutive mass nodes q, q+1,
# q+2, q+3 of one quadrature sum, so a v4d line does what the scalar
# path's line does for one node, four nodes at a time.
v4d = np.ndarray  # typedef simde__m256d v4d: a 4-element float64 array
v2d = np.ndarray  # typedef simde__m128d v2d: a 2-element float64 array

# ---------------------------------------------------------------------------
# Halo model: peak-background split, halo and galaxy profiles, and the
# galaxy power spectra. The gas (electron-pressure) profiles and the
# spectra built from them (p_my, p_yy), and the halo-model matter spectrum
# (p_mm), are kept, not compiled, in future_port_unfinished/ (halo_tsz.c,
# halo_pmm.c).
#
# Units, shared by every routine in this file:
#
#   k        = comoving wavenumber in (c/H0)^-1
#   r, R     = comoving lengths in c/H0
#   M, m     = halo masses in M_sun/h
#   rho_crit = 3 H0^2/(8 pi G) = cosmology.rho_crit
#            = 7.4775e21 M_sun/h per (c/H0)^3
#              (2.775e11 h^2 M_sun/Mpc^3 times 2997.92^3)
#   P(k)     = (c/H0)^3
#
# A halo of mass M is labeled by its peak height
#
#   nu(M, a) = delta_c/sigma_cb(M, a).
#
# sigma2(M,a) integrates P_cb at that scale factor, with Lagrangian
# radius R = (3M/(4 pi rho_cb))^(1/3). No single growth factor can
# evolve all halo masses when neutrinos free-stream. This is the nu
# of Tinker et al. 2010 (1001.3162 sec. 2), not the squared peak height
# of Cooray & Sheth 2002 (astro-ph/0206508 Eq. 57).
#
# The two constants below:
#
#   delta_c          = 1.686, the linear collapse threshold of
#                      spherical collapse, (3/20)(12 pi)^(2/3); the
#                      value the Tinker fits assume (1001.3162 sec. 2)
#   Delta            = 200, the halo overdensity with respect to the
#                      mean matter density,
#                      M = (4 pi/3) R_Delta^3 Delta rho_m
#                      (1001.3162 Eq. 1). With the comoving mean
#                      density rho_m = rho_crit Omega_m, R_Delta is
#                      comoving and a-independent. The mass function,
#                      the bias and the concentration below all use
#                      this halo definition.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Glossary: the function names of this file are terse. Each one maps to
# a halo-model quantity:
#
# Halo demographics (bias and mass function: Tinker et al. 2010,
# 1001.3162; concentration: Bhattacharya et al. 2013, 1112.5479; these
# are the defaults, and like.halo_model selects the alternatives listed
# in the hb1nu, fnu and conc headers):
#
#   hb1nu        = b_1(nu), the linear (first-order) halo bias as a
#                  function of the peak height nu: "h" halo, "b1" bias of
#                  first order, "nu" its variable
#   fnu          = f(nu), the halo multiplicity function: the mass
#                  function per unit nu
#   tinker_alpha = alpha(a), the amplitude of f(nu), fixed at every a
#                  by int b_1 f dnu = 1 (a table in a)
#   conc         = c(M), the NFW concentration r_Delta/r_s
#   dlognudlogm  = d ln nu/d ln M, the Jacobian from nu to halo mass
#   bias_norm    = int b_1 f dnu over the tabulated mass range;
#                  1 - bias_norm is the share of the matter that range
#                  misses (a table in a)
#   *_params_at,
#   *_core       = the two halves of hb1nu and fnu: the nu-independent
#                  coefficients and the nu-dependent remainder
#
# Profiles, in Fourier space ("u" = a profile transform):
#
#   u_nfw_c      = u(k|M) of the NFW profile, given its concentration c
#   u_g          = u_g(k|M), the satellite-galaxy profile: u_nfw at
#                  c_g = gc[ni] c(M) (computed inline by p_gm, p_gg)
#   (the gas profiles u_KS, frac_bnd, frac_ejc, u_y_ejc and the window
#   W_p are in future_port_unfinished/halo_tsz.c)
#
# Halo occupation distribution, HOD (Zehavi et al. 2011, 1005.2413):
#
#   HOD_nc       = <N_c|M>, mean number of central galaxies
#   HOD_ns       = <N_s|M>, mean number of satellite galaxies
#   HOD_fc       = f_c, completeness factor of the centrals
#   ngal         = n_g, comoving galaxy number density
#   bgal         = b_g, number-weighted mean galaxy bias
#   set_HOD      = built-in HOD values for lens bin ni: fills
#                  nuisance.hod[ni][0..5], sets nuisance.gc[ni] = 1 and
#                  stores b_g in nuisance.gb[0][ni]
#
# Halo-model intrinsic alignment (Fortuna et al. 2021, 2003.02700;
# HALO-MODEL INTRINSIC ALIGNMENT banner), one IA population over the
# source redshift range:
#
#   ia_f_red_central = f_rc(a), the red-central fraction that scales the
#                      NLA (2-halo) alignment of the centrals
#   ia_p1h_dI        = a_1h f_1h(k) S_dI(k, a), the satellites' 1-halo
#                      matter-intrinsic power (signed with a_1h)
#   ia_p1h_II        = a_1h^2 f_1h(k) S_II(k, a), their 1-halo
#                      intrinsic-intrinsic power
#   ia_window_2h     = f_2h(k), the window on the 2-halo IA power
#
# Halo-model integrals, named after the I^beta_mu of Cooray & Hu 2001
# (astro-ph/0012087 Eq. 12, whose delta_halo(k, M) is (M/rho_m) u(k|M);
# Cooray & Sheth 2002, astro-ph/0206508 sec. 4.2, write the same
# integral as M_ij):
#
#   I^beta_mu(k_1 .. k_mu) = int dM n(M) b_beta(M) (M/rho_m)^mu
#                                 u(k_1|M) ... u(k_mu|M)
#
#   beta = order of the halo bias (0 = none, 1 = linear)
#   mu   = number of profiles in the integrand
#
# so that P(k) = I^0_2(k, k) + [I^1_1(k)]^2 P_lin(k) (astro-ph/0012087
# Eqs. 14-15):
#
#   I02          = I^0_2: no bias, two profiles  -> the 1-halo term of
#                  P_XY
#   I11          = I^1_1: linear bias, one profile -> the 2-halo
#                  amplitude, P_2h = I11_X I11_Y P_lin, plus the HMx
#                  term for the halos below M_min (POWER SPECTRA banner)
#   (the 1-halo sums of p_gm and p_gg: the galaxy-matter and the
#   galaxy-galaxy pairs of one halo, divided by n_g and n_g^2)
#
# Spectra: p_gm(k, a) and p_gg(k, a) (m = matter, g = galaxies). The
# halo-model matter spectrum p_mm and the y = electron-pressure spectra
# p_my, p_yy are kept, not compiled, in future_port_unfinished/
# (halo_pmm.c, halo_tsz.c).
#
# Suffixes:
#
#   *_work       = batched computation over many inputs
#   int_for_*,
#   int_*        = integrand of a mass or radius integral
#   (no suffix)  = the cached table, read by interpolation
# ---------------------------------------------------------------------------

# The two constants (C lines 169-170).
delta_c = 1.686
Delta = 200


# ============================================================================
# [SECTION] BASIC PEAK BACKGROUND SPLIT ROUTINES
# ============================================================================
#
# The halo model needs three functions of the halo mass: how many halos
# there are (the mass function), how they cluster on large scales (the
# linear bias) and how concentrated they are. In the peak height nu the
# first two are nearly universal (Tinker et al. 2010, 1001.3162):
#
#   f(nu) dnu = fraction of all matter in halos with peak height in
#               [nu, nu + dnu]                          -> fnu
#   b(nu)     = large-scale linear bias of those halos  -> hb1nu
#
# and the mass function follows by the change of variable nu -> M:
#
#   dn/dlnM = (rho_cb/M) nu f(nu) dln nu/dln M           -> dlognudlogm
#
# bias_norm measures how much of the consistency relation int b f dnu = 1
# the finite mass range of the halo-model integrals covers; a halo-model
# matter spectrum adds the rest, 1 - bias_norm, back as halos of mass M_min
# (future_port_unfinished/halo_pmm.c). conc gives the NFW concentration,
# a function of nu for the default fit (of M and z for Duffy et al. 2008).


# ---------------------------------------------------------------------------
# hb1nu and fnu are each split in two, so that a loop over many nu at
# one scale factor computes the nu-independent part once:
#
#   *_params_at(a)   = the fit coefficients at a (dispatch on
#                      like.halo_model)
#   *_core(nu, par)  = the nu-dependent remainder, Eq. 6 or Eq. 8
#
# hb1nu(nu, a) and fnu(nu, a) are params_at followed by core; a batched
# caller and a scalar caller get the same values bitwise.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# hb1nu = b_1(nu): the linear (first-order) halo bias as a function
# of the peak height nu, from Tinker et al. 2010 (1001.3162 Eq. 6):
#
#   b(nu) = 1 - A nu^a/(nu^a + delta_c^a) + B nu^b + C nu^c
#
# 1001.3162 Table 2 gives the six coefficients as functions of
# y = log10(Delta); at Delta = 200 (mean density, see the file header):
#
#   A = 1 + 0.24 y exp[-(4/y)^4]              = 1.00006
#   a = 0.44 y - 0.88                         = 0.13245
#   B = 0.183,  b = 1.5
#   C = 0.019 + 0.107 y + 0.19 exp[-(4/y)^4]  = 0.26523
#   c = 2.4
#
# (hb1nu_params holds A, a, delta_c^a, B, C; b and c are literals in
# hb1nu_core.) b -> 1 as nu -> 0, slowly because a is small (b ~ 0.6
# at nu = 0.2); b ~ 1 near nu = 1; the C nu^2.4 term takes over for
# rare, massive halos (b ~ 5 at nu = 3). The fit has no redshift
# dependence: it combines all outputs 0 <= z <= 2.5, over which the
# evolution at fixed nu is at most very weak (1001.3162 sec. 3.1). The
# scale factor stays in the signature so that a z-dependent fit could
# use it.
#
# HALO_BIAS_SHETH_MO_TORMEN_2001: Sheth, Mo & Tormen 2001
# (astro-ph/9907024, Eq. 8) with their a = 0.707, b = 0.5, c = 0.6.
# Writing x = a nu^2,
#
#   b(nu) = 1 + [ sqrt(a) x + sqrt(a) b x^(1-c)
#                 - x^c / (x^c + b (1-c)(1-c/2)) ] / (sqrt(a) delta_c).
#
# Like the Tinker fit it has no redshift dependence at fixed nu. It was
# calibrated on virial spherical-overdensity halos, so at this file's
# Delta = 200 rho_mean definition it is an approximation, provided for
# cross-code comparison (CCL applies it at this definition only when its
# strict mass-definition check is relaxed, as TJPCov does); it does not
# replace the Delta-matched Tinker default.
# ---------------------------------------------------------------------------
class hb1nu_params:
    """The coefficients of the linear-bias fit at one scale factor (C lines 258-272, a typedef struct)."""

    def __init__(self) -> None:
        self.model: int = 0      # like.halo_model[1]: selects which fields below apply
        # HALO_BIAS_TINKER_2010 (Eq. 6 of 1001.3162):
        self.ALPHA: float = 0.0  # A of Eq. 6 (1001.3162)
        self.pa: float = 0.0     # exponent a = 0.44 y - 0.88, y = log10(Delta)
        self.dca: float = 0.0    # delta_c^a
        self.BETA: float = 0.0   # B = 0.183
        self.GAMMA: float = 0.0  # C
        # HALO_BIAS_SHETH_MO_TORMEN_2001 (Eq. 8 of astro-ph/9907024):
        self.SMT_A: float = 0.0    # a = 0.707, multiplying nu^2 in x = a nu^2
        self.SMT_SA: float = 0.0   # sqrt(a)
        self.SMT_SAB: float = 0.0  # sqrt(a) b, the x^(1-c) coefficient
        self.SMT_BC: float = 0.0   # b (1-c)(1-c/2), the denominator offset
        self.SMT_INV: float = 0.0  # 1/(sqrt(a) delta_c), the overall bracket factor


# The compile-time check (C lines 274-276).
if Delta != 200:
    raise SystemExit("hb1nu_params_at: the Tinker bias literals assume Delta = 200")  # #error


def hb1nu_params_at(a: float) -> hb1nu_params:
    """The coefficients of the bias fit selected by like.halo_model[1], as literals; aborts on an unknown option.

    Translates: cosmolike/halo.c#hb1nu_params_at (3ab49b0)

    a: scale factor (unused: the Delta = 200 fit is z-free). Returns the hb1nu_params.
    """
    p = hb1nu_params()

    # The dispatch on like.halo_model[1] (C lines 283-316).
    if structs.like.halo_model[1] == HALO_BIAS_TINKER_2010:
        # A, a, delta_c^a, B, C of the header (Table 2 of 1001.3162 at
        # y = log10(200)), as literals so nothing is recomputed per call.
        p.model = HALO_BIAS_TINKER_2010
        p.ALPHA = 1.00005974393421592059
        p.pa = 0.132453198092151725894
        p.dca = 1.07163776686581864305
        p.BETA = 0.183
        p.GAMMA = 0.265230764366423426079
    elif structs.like.halo_model[1] == HALO_BIAS_SHETH_MO_TORMEN_2001:
        # a, sqrt(a), sqrt(a) b, b(1-c)(1-c/2) and 1/(sqrt(a) delta_c)
        # of the header, as literals (mpmath, 21 digits) so nothing is
        # recomputed per call; delta_c = 1.686 as everywhere in this file.
        p.model = HALO_BIAS_SHETH_MO_TORMEN_2001
        p.SMT_A = 0.707
        p.SMT_SA = 0.840832920383116303209
        p.SMT_SAB = 0.420416460191558151604
        p.SMT_BC = 0.14
        p.SMT_INV = 0.705395561738249015697
    else:
        log.log_fatal("like.halo_model[1] = %d not supported", structs.like.halo_model[1])
        raise SystemExit(1)
    return p


def hb1nu_core(nu: float, p: hb1nu_params) -> float:
    """The bias b(nu) from the coefficients of hb1nu_params_at: Tinker et al. (2010, Eq. 6) or Sheth, Mo & Tormen
    (2001, Eq. 8).

    Translates: cosmolike/halo.c#hb1nu_core (3ab49b0)

    nu: peak height delta_c/sigma_cb(M,a); p: coefficients from hb1nu_params_at. Returns b(nu).
    """
    # Sheth, Mo & Tormen (C lines 325-333).
    if p.model == HALO_BIAS_SHETH_MO_TORMEN_2001:
        # Eq. 8 of the header with x = a nu^2; 0.6 and 0.4 = 1 - c are the
        # fit's own exponents, independent of the halo-mass definition.
        x = p.SMT_A*nu*nu
        xc = math.pow(x, 0.6)
        return 1.0 + p.SMT_INV*(p.SMT_SA*x + p.SMT_SAB*math.pow(x, 0.4)
                                - xc/(xc + p.SMT_BC))

    # Tinker 2010 (C lines 334-340).
    # Eq. 6 with nu_alpha = nu^a, nu_beta = nu^b (b = 1.5) and
    # nu_gamma = nu^c (c = 2.4).
    nu_alpha = math.pow(nu, p.pa)
    nu_beta = math.pow(nu, 1.5)
    nu_gamma = math.pow(nu, 2.4)
    return 1.0 - p.ALPHA * nu_alpha / (nu_alpha + p.dca) \
        + p.BETA * nu_beta + p.GAMMA * nu_gamma


def hb1nu(nu: float, a: float) -> float:
    """b_1(nu), the linear halo bias at peak height nu (like.halo_model[1] selects the fit).

    Translates: cosmolike/halo.c#hb1nu (3ab49b0)

    nu: peak height delta_c/sigma_cb(M,a); a: scale factor (unused by the Tinker bias fit).
    Returns b(nu), dimensionless. like.halo_model[1] selects the fit: HALO_BIAS_TINKER_2010 (the default) or
    HALO_BIAS_SHETH_MO_TORMEN_2001; other values abort.
    """
    # (C lines 349-350.)
    p = hb1nu_params_at(a)
    return hb1nu_core(nu, p)


# ---------------------------------------------------------------------------
# fnu = f(nu): the halo multiplicity function, i.e. the mass function
# per unit peak height nu, of Tinker et al. 2010 (1001.3162 Eq. 8):
#
#   f(nu) = alpha [1 + (beta nu)^(-2 phi)] nu^(2 eta) exp(-gamma nu^2/2)
#
# It turns into the halo mass function through
#
#   dn/dM = f(nu) (rho_cb/M) dnu/dM
#     ->  dn/dlnM = (rho_cb/M) nu f(nu) dln nu/dln M,
#
# so nu f(nu) is the g(sigma) of Tinker et al. 2008 (1001.3162 sec. 4):
# the normalized form of their App. C, not the Eq. 3 f(sigma) that the
# HMF_TINKER_2008 option below evaluates.
#
# Shape parameters (fnu_params.beta, .gamma, .phi, .eta). 1001.3162
# Table 4 gives the z = 0 values at Delta = 200 (mean density),
#
#   beta_0 = 0.589, gamma_0 = 0.864, phi_0 = -0.729, eta_0 = -0.243,
#
# and Eqs. 9-12 evolve them, with 1 + z = 1/a:
#
#   beta  = beta_0  (1+z)^0.20   = 0.589  a^-0.20
#   phi   = phi_0   (1+z)^-0.08  = -0.729 a^0.08
#   eta   = eta_0   (1+z)^0.27   = -0.243 a^-0.27
#   gamma = gamma_0 (1+z)^-0.01  = 0.864  a^0.01
#
# At small nu the bracket tends to 1 (-2 phi = 1.46 > 0) and f is a
# power law that grows toward light halos, f -> alpha nu^(2 eta) =
# alpha nu^-0.49 at z = 0; at large nu the Gaussian exp(-gamma nu^2/2)
# makes massive halos (nu > 2) exponentially few. Beyond z = 3 the
# paper recommends the z = 3 parameters (text after Eq. 12):
# everything is evaluated at aa = max(a, 0.25).
#
# Amplitude (fnu_params.alpha). alpha is not fitted: the peak-background
# split fixes it at each z through the consistency relation
# (1001.3162 Eq. 7)
#
#   int_0^inf b(nu) f(nu) dnu = 1,
#
# with b(nu) the linear halo bias of hb1nu: the matter-weighted mean
# bias of all halos is the bias of matter with respect to itself, 1.
# This is what makes the 2-halo term P_2h = I11_m^2 P_lin tend to
# P_lin as k -> 0. Since alpha factors out of f, Eq. 7 gives it
# directly,
#
#   alpha(a) = 1 / int_0^inf b(nu) ftilde(nu; a) dnu,
#   ftilde   = f with alpha = 1,
#
# which tinker_alpha tabulates in aa: alpha = 0.3684 at z = 0 (Table 4
# lists 0.368), falling to 0.2520 for z >= 3. The other natural
# normalization, int f dnu = 1 (all matter in halos), is not imposed
# and holds only approximately.
#
# HMF_TINKER_2008: Tinker et al. 2008 (0803.2706, Eqs. 3 and 5-8,
# Table 2 at Delta = 200 rho_mean, this file's halo definition),
#
#   f_T08(sigma) = A [ (sigma/b)^-q + 1 ] exp(-c/sigma^2),
#   A(z) = 0.186 (1+z)^-0.14,   q(z) = 1.47 (1+z)^-0.06,
#   b(z) = 2.57 (1+z)^-alpha,   log10 alpha = -(0.75/log10(200/75))^1.2,
#   c = 1.19,
#
# written with q for the paper's exponent a, to keep a for the scale
# factor; (1+z)^-x = a^x. The paper's own redshift scaling is used at
# every a, as CCL and TJPCov do; the fit was calibrated at z <= 2.5.
#
# Convention bridge: this file's f(nu) is per unit nu, with
# dn/dlnM = (rho/M) nu f(nu) dln(nu)/dlnM, while Tinker 2008 defines
# dn/dlnM = (rho/M) f_T08(sigma) dln(1/sigma)/dlnM. Since
# dln(1/sigma) = dln(nu) at fixed delta_c, the two agree exactly when
#
#   f(nu) = f_T08(delta_c/nu) / nu,
#
# which is what fnu_core returns for this model. The amplitude A is
# the paper's own: no tinker_alpha table and no bias-weighted Eq.-7
# normalization enter this option.
# ---------------------------------------------------------------------------
class fnu_params:
    """The coefficients of the multiplicity function at one scale factor (C lines 440-454, a typedef struct)."""

    def __init__(self) -> None:
        self.model: int = 0      # like.halo_model[0]: selects which fields below apply
        # HMF_TINKER_2010 (Eq. 8 of 1001.3162):
        self.alpha: float = 0.0  # amplitude: 1 from fnu_shape, Eq. 7 from tinker_alpha
        self.beta: float = 0.0   # the four shape parameters, Eqs. 9-12 + Table 4 of
        self.gamma: float = 0.0  #   1001.3162 at Delta = 200
        self.phi: float = 0.0
        self.eta: float = 0.0
        # HMF_TINKER_2008 (Eqs. 3, 5-8 of 0803.2706 at Delta = 200), at the
        # requested scale factor:
        self.t08_amp: float = 0.0  # A(z)
        self.t08_q: float = 0.0    # the sigma exponent q(z) (the paper's a)
        self.t08_b: float = 0.0    # b(z)
        self.t08_c: float = 0.0    # c = 1.19


# The four shape parameters of Eq. 8 at aa (Eqs. 9-12) with alpha = 1:
# the ftilde of the Eq. 7 integral. No clamp on aa: tinker_alpha calls
# this beyond [0.25, 1] at its padding nodes; fnu_params_at clamps.
def fnu_shape(aa: float) -> fnu_params:
    """The Tinker 2010 shape parameters at aa with alpha = 1 (Eqs. 9-12, Table 4 at Delta = 200), unclamped.

    Translates: cosmolike/halo.c#fnu_shape (3ab49b0)

    aa: scale factor of the Tinker evolution (no clamp). Returns the fnu_params.
    """
    # (C lines 463-470.)
    p = fnu_params()
    p.model = HMF_TINKER_2010  # fnu_shape is the Tinker 2010 shape
    p.alpha = 1.0
    p.beta = 0.589 * math.pow(aa, -0.2)    # Eq. 9:  beta_0  (1+z)^0.20
    p.gamma = 0.864 * math.pow(aa, 0.01)   # Eq. 12: gamma_0 (1+z)^-0.01
    p.phi = -0.729 * math.pow(aa, .08)     # Eq. 10: phi_0   (1+z)^-0.08
    p.eta = -0.243 * math.pow(aa, -0.27)   # Eq. 11: eta_0   (1+z)^0.27
    return p


# Eq. 8 itself, the nu-dependent remainder:
#
#   f(nu) = alpha [1 + (beta nu)^(-2 phi)] nu^(2 eta) exp(-gamma nu^2/2)
def fnu_core(nu: float, p: fnu_params) -> float:
    """The multiplicity function f(nu) from the parameters of fnu_params_at or fnu_shape: Tinker et al. (2010,
    Eq. 8), or for HMF_TINKER_2008 f_T08(delta_c/nu)/nu.

    Translates: cosmolike/halo.c#fnu_core (3ab49b0)

    nu: peak height delta_c/sigma_cb(M,a); p: parameters from fnu_params_at or fnu_shape. Returns f(nu).
    """
    # Tinker 2008 (C lines 482-489).
    if p.model == HMF_TINKER_2008:
        # The header's convention bridge: evaluate the sigma-form fit at
        # sigma = delta_c/nu and divide by nu, so nu f(nu) = f_T08(sigma).
        sigma = delta_c/nu
        return p.t08_amp*(math.pow(sigma/p.t08_b, -p.t08_q) + 1.0) * \
            math.exp(-p.t08_c/(sigma*sigma))/nu

    # Tinker 2010 (C lines 490-491).
    return p.alpha*(1. + math.pow(p.beta*nu, -2*p.phi))*math.pow(nu, 2*p.eta) * \
        math.exp(-p.gamma*nu*nu/2.)


# ---------------------------------------------------------------------------
# tinker_alpha = alpha(aa): the amplitude of the Tinker et al. 2010
# multiplicity function that satisfies 1001.3162 Eq. 7 at the scale
# factor aa (fnu header),
#
#   alpha(aa) = 1/I(aa),   I(aa) = int_0^inf b(nu) ftilde(nu; aa) dnu,
#
# with b the linear bias of hb1nu_core (the Tinker bias by default,
# the like.halo_model[1] fit otherwise) and ftilde the Eq. 8 shape at
# alpha = 1 (fnu_shape). The bias option therefore also sets the
# amplitude of this mass function: with HALO_BIAS_SHETH_MO_TORMEN_2001,
# alpha = 0.321 at z = 0 instead of 0.368. alpha depends on aa alone,
# so it is tabulated once and read by linear interpolation.
#
# The integral, in s = ln nu (dnu = nu ds), as a trapezoid sum:
#
#   I(aa) = int b ftilde nu ds ~ sum_q bias_weight[q] ftilde(nu_q; aa)
#
# The integrand decays exponentially at both ends (nu^(1 + 2 eta) with
# 1 + 2 eta > 0 toward small nu, exp(-gamma nu^2/2) toward large nu),
# so the trapezoid rule on s = -90 .. 3.5 in steps DS = 0.1 (nu from
# 8e-40 to 33) converges far faster than its nominal h^2. Only ftilde
# depends on aa; the rest is folded into one weight per node.
#
# Map of the build:
#
#   nu_node[q]      = nu_q = e^(s_q)              (NS trapezoid nodes)
#   bias_weight[q]  = w_q nu_q b(nu_q), w_q = DS (DS/2 at the two ends)
#   alpha_coarse[i] = alpha(aa_i) = 1/I(aa_i) at the coarse nodes
#                     aa_i = aa0 + i hc: NC on [0.25, 1] plus PAD
#                     beyond each end (NE = NC + 2 PAD)
#   spline_curv[j]  = S''(aa_j)/2 of the natural cubic spline S
#                     through the coarse alpha values
#   table[i]        = S(aa) at the ND dense nodes aa = 0.25 + i lim[2]
#
# The PAD nodes put the spline's S'' = 0 end condition, wrong for the
# curved alpha(aa), six intervals outside [0.25, 1], where its effect
# has died out; this is why fnu_shape is called outside [0.25, 1] and
# carries no clamp.
#
# Accuracy: alpha(aa) to 5e-8 relative over [0.25, 1].
#
# Cache invalidation:
#   rebuilt when like.halo_model[0] or [1] (the mass-function and the
#   bias fit) differ from the pair the table holds, or when
#   Ntable.random changes (the node counts Ntable.halo_hmf_n and
#   Ntable.halo_spline_pad). The cosmology does not enter (nu is the
#   integration variable).
#
# Thread safety: the first call builds the table and must run outside
# any parallel region.
# ---------------------------------------------------------------------------

# The table and the pair of fits it holds; NULL and {-1, -1} make
# the first call build (static locals, C lines 560-564).
_tinker_alpha_key = np.array([-1, -1], dtype=np.int32)  # like.halo_model[0..1] of the table
_tinker_alpha_ntable_key = 0  # Ntable.random of the table (sizes)
_tinker_alpha_table = None    # [ND] alpha on the dense aa grid
_tinker_alpha_lim = np.zeros(3)  # aa_min, aa_max, dense spacing
_tinker_alpha_ND = 0          # dense lookup nodes on [0.25, 1]


def tinker_alpha(aa: float) -> float:
    """alpha(aa), the amplitude of the Tinker 2010 f(nu) fixed by int b f dnu = 1, from a cached table in aa.

    Translates: cosmolike/halo.c#tinker_alpha (3ab49b0)

    aa: scale factor of the Tinker evolution, max(a, 0.25), in [0.25, 1).
    Returns alpha(aa), dimensionless; the end values for aa outside [0.25, 1].
    """
    global _tinker_alpha_ntable_key, _tinker_alpha_table, _tinker_alpha_ND

    # Build block: the first call, or a change of the fits in use (C lines 566-571).
    if (_tinker_alpha_table is None or
            _tinker_alpha_key[0] != structs.like.halo_model[0] or
            _tinker_alpha_key[1] != structs.like.halo_model[1] or
            basics.fdiff2(_tinker_alpha_ntable_key, structs.Ntable.random)):
        _tinker_alpha_ND = int(structs.Ntable.halo_hmf_n[structs.NODES_DENSE, structs.like.halo_model[0]])

        # PHYSICAL DERIVATION & LOGIC FLOW
        #   1. trapezoid in s = ln nu: bias_weight[q] = w_q nu_q b(nu_q)
        #   2. alpha_coarse[i] = 1/sum_q bias_weight[q] ftilde(nu_q; aa_i)
        #   3. natural cubic spline through alpha_coarse -> table[] on the
        #      dense aa grid (full derivation: the header above)

        # --- 1. COARSE PADDED aa NODES --- (C lines 580-587)
        # aa_i = aa0 + i hc: NC exact nodes on [0.25, 1] plus PAD beyond
        # each end; 0.75 below is the width of the [0.25, 1] range.
        NC = int(structs.Ntable.halo_hmf_n[structs.NODES_COARSE, structs.like.halo_model[0]])  # exact nodes
        PAD = structs.Ntable.halo_spline_pad  # exact nodes beyond each end
        NE = NC + 2*PAD
        hc = 0.75/(float(NC) - 1.0)
        aa0 = 0.25 - PAD*hc

        # --- 2. TRAPEZOID RULE IN s = ln nu --- (C lines 589-613)
        # Nodes s_q = SMIN + q DS (NS = 936). bias_weight[q] folds the
        # trapezoid weight w_q, the Jacobian of dnu = nu ds and the bias
        # b(nu_q) of hb1nu_core: only ftilde still depends on aa. The bias
        # fit does not evolve, so hb1nu_params_at takes any a; 1.0 is a
        # placeholder.
        SMIN = -90.0  # trapezoid range in s = ln nu
        SMAX = 3.5
        DS = 0.1      # trapezoid step
        lround_arg = (SMAX - SMIN)/DS
        NS = int(math.copysign(math.floor(abs(lround_arg) + 0.5), lround_arg)) + 1  # lround: half away from zero

        nu_node = np.empty(NS)      # malloc
        bias_weight = np.empty(NS)  # malloc
        bias_par = hb1nu_params_at(1.0)

        for q in range(NS):
            nu_node[q] = math.exp(SMIN + q*DS)

            # trapezoid weight: DS inside the range, DS/2 at the two ends
            wtrap = DS
            if 0 == q or NS - 1 == q:
                wtrap = 0.5*DS
            bias_weight[q] = wtrap*nu_node[q]*hb1nu_core(nu_node[q], bias_par)

        # --- 3. EXACT ALPHA AT EACH COARSE NODE --- (C lines 615-632)
        # alpha_coarse[i] = 1/I(aa_i), I = sum_q bias_weight[q] ftilde(nu_q)
        alpha_coarse = np.empty(NE)  # malloc
        spline_curv = np.empty(NE)   # malloc

        nu_q = nu_node      # const double* restrict
        bw_q = bias_weight  # const double* restrict

        # OpenMP: parallel for over i, schedule(static) (C line 623)
        for i in range(NE):
            shape_par = fnu_shape(aa0 + i*hc)

            sum_ = 0.0  # C's sum
            for q in range(NS):
                sum_ += bw_q[q]*fnu_core(nu_q[q], shape_par)
            alpha_coarse[i] = 1.0/sum_

        # --- 4. NATURAL CUBIC SPLINE THROUGH THE COARSE VALUES --- (C lines 634-636)
        # spline_curv[j] = S''(aa_j)/2, zero at the two padding ends
        basics.spline_coeffs_uniform(alpha_coarse, NE, hc, spline_curv)

        # --- 5. DENSE LOOKUP TABLE --- (C lines 638-646)
        # ND nodes uniform on [0.25, 1], both ends included.
        if _tinker_alpha_table is not None:
            # free(table): nothing in Python
            _tinker_alpha_table = None
        _tinker_alpha_table = np.empty(_tinker_alpha_ND)  # malloc
        _tinker_alpha_lim[0] = 0.25
        _tinker_alpha_lim[1] = 1.0
        _tinker_alpha_lim[2] = (_tinker_alpha_lim[1] - _tinker_alpha_lim[0])/(float(_tinker_alpha_ND) - 1.0)

        # table[i] = S(aa) at dense node aa = 0.25 + i lim[2], which lies
        # r coarse spacings from aa0: coarse interval j, offset t (in aa)
        # from coarse node j. The cubic on interval j, in Horner form:
        #
        #   S(aa_j + t) = y_j + t (b + t (c_j + t d)),
        #   b = (y_{j+1} - y_j)/hc - hc (c_{j+1} + 2 c_j)/3,
        #   d = (c_{j+1} - c_j)/(3 hc),
        #
        # with y = alpha_coarse and c = spline_curv. (The clamp on j is a
        # guard only: the last dense node has r = 133.)
        # (C lines 648-671.)
        for i in range(_tinker_alpha_ND):
            r = (_tinker_alpha_lim[0] + i*_tinker_alpha_lim[2] - aa0)/hc

            j = int(r)
            if j > NE - 2:
                j = NE - 2

            t = (r - j)*hc
            b = (alpha_coarse[j+1] - alpha_coarse[j])/hc \
                - hc*(spline_curv[j+1] + 2.0*spline_curv[j])/3.0
            d = (spline_curv[j+1] - spline_curv[j])/(3.0*hc)
            _tinker_alpha_table[i] = alpha_coarse[j] + t*(b + t*(spline_curv[j] + t*d))

        # free(nu_node): nothing in Python (C lines 673-676)
        nu_node = None
        # free(bias_weight): nothing in Python
        bias_weight = None
        # free(alpha_coarse): nothing in Python
        alpha_coarse = None
        # free(spline_curv): nothing in Python
        spline_curv = None

        # --- 6. RECORD THE FITS THE TABLE HOLDS --- (C lines 678-681)
        _tinker_alpha_key[0] = structs.like.halo_model[0]
        _tinker_alpha_key[1] = structs.like.halo_model[1]
        _tinker_alpha_ntable_key = structs.Ntable.random

    # The read (C line 684).
    return basics.interpol1d(_tinker_alpha_table, _tinker_alpha_ND, _tinker_alpha_lim[0], _tinker_alpha_lim[1],
                             _tinker_alpha_lim[2], aa)


def fnu_params_at(a: float) -> fnu_params:
    """The multiplicity-function parameters at a for like.halo_model[0]; aborts unless 0 < a < 1.

    Translates: cosmolike/halo.c#fnu_params_at (3ab49b0)

    a: scale factor, 0 < a < 1 (aborts otherwise). Returns the fnu_params.
    """
    # The range check (C lines 692-695).
    if not (a > 0) or not (a < 1):
        log.log_fatal("a>0 and a<1 not true")
        raise SystemExit(1)

    # The dispatch on like.halo_model[0] (C lines 697-729).
    p = fnu_params()
    if structs.like.halo_model[0] == HMF_TINKER_2010:
        # Eqs. 8-12 + Table 4 of 1001.3162 at aa = max(a, 0.25): the
        # evolution is frozen at z = 3, as the paper recommends, and shape
        # and amplitude are both taken at aa, so Eq. 7 keeps holding.
        aa = max(0.25, a)  # fmax
        p = fnu_shape(aa)          # beta, gamma, phi, eta; alpha = 1
        p.alpha = tinker_alpha(aa)  # alpha from Eq. 7 (a table read)
    elif structs.like.halo_model[0] == HMF_TINKER_2008:
        # A(z), q(z), b(z) and c of the header, with (1+z)^-x = a^x and
        # the Delta = 200 exponent alpha = 0.0106756286522959060767
        # (its log10 is -1.97160654139105438701; mpmath, 21 digits).
        # The paper's own amplitude: nothing reads tinker_alpha here.
        p.model = HMF_TINKER_2008
        p.t08_amp = 0.186*math.pow(a, 0.14)
        p.t08_q = 1.47*math.pow(a, 0.06)
        p.t08_b = 2.57*math.pow(a, 0.0106756286522959060767)
        p.t08_c = 1.19
    else:
        log.log_fatal("like.halo_model[0] = %d not supported", structs.like.halo_model[0])
        raise SystemExit(1)
    return p


def fnu(nu: float, a: float) -> float:
    """f(nu, a), the halo multiplicity function per unit nu (like.halo_model[0] selects the fit).

    Translates: cosmolike/halo.c#fnu (3ab49b0)

    nu: peak height delta_c/sigma(M, a); a: scale factor, 0 < a < 1 (aborts otherwise).
    Returns f(nu), dimensionless, per unit nu. like.halo_model[0] selects the fit: HMF_TINKER_2010 (the default) or
    HMF_TINKER_2008; other values abort.
    """
    # (C lines 738-739.)
    p = fnu_params_at(a)
    return fnu_core(nu, p)


# ---------------------------------------------------------------------------
# Halo concentration c = r_Delta/r_s of the NFW profile, Bhattacharya et
# al. 2013 (1112.5479 Table 2, full halo sample, Delta = 200 times the
# mean density: the halo definition of this file):
#
#   c(M,a) = 9.0 nu^-0.29 D_cb(M,a)^1.15,
#   nu = delta_c/sigma_cb(M,a), D_cb = sigma_cb(M,a)/sigma_cb(M,1).
#
# The same cold variance sets both the peak height and its growth.
# This extends the massless fit consistently to scale-dependent growth;
# it is not a separate calibration of concentration with neutrinos.
#
# The fit is calibrated at z = 0-2 and group-to-cluster masses, with
# delta_c = 1.673 where this file uses 1.686 (a -0.2% shift in c). The
# halo model evaluates it over all of [limits.halo_m[RANGE_MIN],
# limits.halo_m[RANGE_MAX]] and at every z, so also in extrapolation.
#
# CONCENTRATION_DUFFY_2008: Duffy et al. 2008 (0804.2486 Table 1, FULL
# halo sample, mean-200 row: the same Delta = 200 rho_mean definition),
#
#   c(M,a) = 10.14 (M/M_piv)^-0.081 a^1.01,   M_piv = 2e12 Msun/h,
#
# with a^1.01 = (1+z)^-1.01. A pure (M, z) fit from massless N-body
# runs at z = 0-2: no growth factor enters, so with massive neutrinos
# it has no cb extension (unlike the Bhattacharya default's D_cb^1.15).
# OneCov and TJPCov (through CCL) use exactly this relation.
# ---------------------------------------------------------------------------
def conc(m: float, a: float) -> float:
    """The NFW concentration c(M, a): Bhattacharya et al. (2013) by default, Duffy et al. (2008) as the option.

    Translates: cosmolike/halo.c#conc (3ab49b0)

    m: halo mass in M_sun/h; a: scale factor, limits.a_min <= a <= 1.
    Returns c, dimensionless. like.halo_model[2] selects the fit: CONCENTRATION_BHATTACHARYA_2013 (the default) or
    CONCENTRATION_DUFFY_2008; other values abort.
    """
    # The dispatch on like.halo_model[2] (C lines 784-810).
    # Question (see the page, Tests to run 2): the fit's delta_c is 1.673, this file's 1.686.
    c = 0.0
    if structs.like.halo_model[2] == CONCENTRATION_BHATTACHARYA_2013:
        # Bhattacharya et al. 2013, Delta = 200 rho_{mean} (Table 2, full
        # halo sample): c = 9.0 nu^-0.29 D^1.15
        variance = cosmo3D.sigma2(m, a)
        growth_cb = math.sqrt(variance/cosmo3D.sigma2(m, 1.0))
        nu = delta_c/math.sqrt(variance)
        c = 9.0*math.pow(nu, -0.29)*math.pow(growth_cb, 1.15)
    elif structs.like.halo_model[2] == CONCENTRATION_DUFFY_2008:
        # Duffy et al. 2008, Delta = 200 rho_mean (Table 1, full sample):
        # c = 10.14 (M/2e12)^-0.081 (1+z)^-1.01, and (1+z)^-1.01 = a^1.01.
        c = 10.14*math.pow(m/2.0e12, -0.081)*math.pow(a, 1.01)
    else:
        log.log_fatal("like.halo_model[2] = %d not supported", structs.like.halo_model[2])
        raise SystemExit(1)
    return c


# ---------------------------------------------------------------------------
# Cached bias_norm(a): the bias-weighted multiplicity integral over the
# tabulated mass range,
#
#   bias_norm(a) = int_{nu_min(a)}^{nu_max(a)} b(nu) f(nu, a) dnu,
#   nu(M, a)     = delta_c / sigma_cb(M,a),
#
# with b the linear halo bias (hb1nu), f the multiplicity function
# (fnu), and nu_min, nu_max the cold-field peak heights of
# limits.halo_m[RANGE_MIN] and limits.halo_m[RANGE_MAX].
#
# Why the 2-halo term needs it: matter is unbiased with respect to
# itself, int b f dnu = 1 over all nu, so P_2h = I11_m^2 P_lin (file
# glossary) tends to P_lin as k -> 0. The mass integrals of this file
# stop at M_min, and f grows toward light halos. Below M_min = 1e4
# M_sun/h, halos hold about 0.17 of the integral at z = 0 (0.28 at
# z = 1) for a Planck-like cosmology, so I11_m(k -> 0) would be ~0.83
# and P_2h -> 0.68 P_lin. The I11 sum of a halo-model matter spectrum
# (future_port_unfinished/halo_pmm.c) adds the missing 1 - bias_norm(a)
# back as halos of mass M_min; this function measures the shortfall.
#
# At each a, the lower and upper peak heights are read from the cb
# variance at M_min and M_max. Growth is mass dependent, so these two
# endpoints cannot be obtained by dividing z=0 values by one D(a).
# Map a Gauss-Legendre rule x_q, w_q on [-1,1] to the current interval:
#
#   mid  = (nu_max + nu_min)/2,   half = (nu_max - nu_min)/2,
#   nu_q = mid + half x_q,
#   bias_norm(a) = half sum_q w_q b(nu_q) f(nu_q,a).
#
# Code map: agrid[i] is the scale factor; numin, numax, numid and
# nuhalf are these endpoints, midpoint and half-width; x[q], w[q]
# are the fixed Gauss-Legendre nodes and weights. Only the interval
# changes with a; the same quadrature rule is reused for every row.
#
# Cache invalidation:
#   the a grid and the Gauss-Legendre nodes: rebuilt when Ntable.random
#     changes
#   table refill: cosmology.random (cache[0]) or Ntable.random (cache[1])
# ---------------------------------------------------------------------------

# Static locals (C lines 865-871).
_bias_norm_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)  # [0] cosmology, [1] Ntable tag
_bias_norm_table = None      # [N_a] bias_norm on the a grid
_bias_norm_agrid = None      # [N_a] the a nodes
_bias_norm_lim = np.zeros(3)  # a_min, 0.9999999, spacing in a
_bias_norm_n_gauss = 0       # number of Gauss-Legendre nodes
_bias_norm_gl_node = None    # [n_gauss] nodes x_q on [-1, 1]
_bias_norm_gl_weight = None  # [n_gauss] weights w_q on [-1, 1]


# ---------------------------------------------------------------------------
# Logarithmic slope d ln nu/d ln M of the peak height: the Jacobian that
# turns f(nu) dnu into dn/dlnM (section banner).
#
# dln nu/dlnM = -dln sigma_cb/dlnM at fixed a. The FFTLog derivative
# kernel supplies this slope on the same (a, lnM) grid as sigma2;
# finite differencing the interpolated variance would add grid noise.
# Cache invalidation:
# follows the variance tables (cosmology.random and Ntable.random).
# ---------------------------------------------------------------------------
def dlognudlogm(M: float, a: float) -> float:
    """d ln nu/d ln M = -d ln sigma_cb/d ln M, from cosmo3D's FFTLog slope tables.

    Translates: cosmolike/halo.c#dlognudlogm (3ab49b0)

    M: halo mass in M_sun/h; a: scale factor. Returns d ln nu/d ln M, dimensionless.
    """
    # (C line 971.)
    return -cosmo3D.dlnsigma_dlnm_field(M, a, HALO_FIELD_CB)


# ============================================================================
# [SECTION] HALO PROFILES
# ============================================================================
#
# A profile enters the halo model through its Fourier transform. For
# the matter it is normalized by the halo mass,
#
#   u(k|M) = int_0^{r_Delta} 4 pi r^2 [sin(kr)/(kr)] rho(r|M) dr / M
#
# (astro-ph/0206508 Eq. 80), so u -> 1 as k -> 0 (on scales much larger
# than the halo it is a point mass) and u falls off once k r_s ~ 1 (the
# halo is resolved). Truncating the profile at r_Delta makes its mass
# exactly the M of the mass function.


# ---------------------------------------------------------------------------
# The NFW transform table nfw_, shared by u_nfw_c and the spectrum table
# builders: the two smooth functions f, g of Abramowitz & Stegun
# 5.2.6-5.2.7 that carry the non-oscillating part of the sine and
# cosine integrals (u_nfw_c header),
#
#   Si(t) = pi/2 - f(t) cos t - g(t) sin t,   Ci(t) = f(t) sin t - g(t) cos t
#   ->  f = Ci sin t + (pi/2 - Si) cos t,   g = -Ci cos t + (pi/2 - Si) sin t
#
# stored as f(t) and G(t) = g(t) + ln t (g ~ -ln t at t -> 0; G stays
# finite, -gamma_E there) at Ntable.halo_nfw_n nodes uniform in ln t
# over [NFW_TMIN, NFW_TASY]:
#
#   tab[0][i] = f(t_i),   tab[1][i] = G(t_i),   ln t_i = lim[0] + i lim[2]
#
# Reads (nfw_um) interpolate linearly in ln t between nodes, clamp
# below NFW_TMIN and switch to the asymptotic series above NFW_TASY.
# ---------------------------------------------------------------------------
NFW_TMIN = 1e-10  # reads clamp below NFW_TMIN
NFW_TASY = 50.0   # asymptotic series above NFW_TASY


class nfw_struct:
    """The anonymous static struct of the nfw_ table (C lines 1012-1018); the C's `= {0}` is the zero fields."""

    def __init__(self) -> None:
        self.cache: int = 0             # Ntable.random of the table (uint64_t)
        self.n_nodes: int = 0           # number of ln t nodes
        self.lim: np.ndarray = np.zeros(3)  # ln t axis: first, last, spacing
        self.inv_spacing: float = 0.0   # 1/spacing (nfw_pos multiplies by it)
        self.tab = None                 # [2][n_nodes] f(t), G(t) = g(t) + ln t


nfw_ = nfw_struct()


def nfw_table() -> None:
    """Fills the static nfw_ table, f(t) and G(t) = g(t) + ln t from GSL's Si and Ci on a uniform ln t grid; rebuilt
    when Ntable.random changes.

    Translates: cosmolike/halo.c#nfw_table (3ab49b0)

    No parameters; returns nothing.
    """
    # f(t_i), G(t_i) from GSL Si, Ci (formulas in the nfw_ header);
    # rebuilt when Ntable.random changes (C lines 1023-1029)
    if nfw_.tab is None or basics.fdiff2(nfw_.cache, structs.Ntable.random):
        if nfw_.tab is not None:
            # free(nfw_.tab): nothing in Python
            nfw_.tab = None

        # --- 1. AXIS SETUP --- (C lines 1030-1036)
        n_nodes = structs.Ntable.halo_nfw_n
        tab = basics.malloc2d(2, n_nodes)
        lim = nfw_.lim
        lim[0] = math.log(NFW_TMIN)
        lim[1] = math.log(NFW_TASY)
        lim[2] = (lim[1] - lim[0])/(float(n_nodes) - 1.0)

        # --- 2. TABLE FILL --- (C lines 1038-1051)
        # PHYSICAL DERIVATION & LOGIC FLOW
        #   1. node: ln t_i = lim[0] + i lim[2],   t_i = exp(ln t_i)
        #   2. f(t) =  Ci(t) sin t + (pi/2 - Si(t)) cos t
        #   3. G(t) = -Ci(t) cos t + (pi/2 - Si(t)) sin t + ln t = g(t) + ln t
        # OpenMP: parallel for over i, schedule(static) (C line 1043)
        for i in range(n_nodes):
            lnt = lim[0] + i*lim[2]
            t = math.exp(lnt)
            si = gsl.gsl_sf_Si(t)
            ci = gsl.gsl_sf_Ci(t)
            tab[0, i] = ci*math.sin(t) + (M_PI_2 - si)*math.cos(t)         # f(t)
            tab[1, i] = -ci*math.cos(t) + (M_PI_2 - si)*math.sin(t) + lnt  # G(t)

        # --- 3. PUBLISH --- (C lines 1053-1057)
        nfw_.n_nodes = n_nodes
        nfw_.inv_spacing = 1.0/lim[2]
        nfw_.tab = tab
        nfw_.cache = structs.Ntable.random


# Position of ln t on the nfw_ grid: node index i and the fraction frac
# of the interval [i, i + 1], so a read is
# tab[i] + frac*(tab[i + 1] - tab[i]); f and G share the grid. Below
# NFW_TMIN the read returns tab[0]; i is clamped onto the last
# interval. nfw_table must have run.
def nfw_pos(lnt: float, frac: float) -> tuple:
    """The node index and interval fraction of ln t on the nfw_ grid, clamped below NFW_TMIN and onto the last
    interval.

    Translates: cosmolike/halo.c#nfw_pos (3ab49b0)

    lnt: ln t; frac: output, the fraction of the interval [i, i + 1] (any value in).
    Returns (i, frac).
    """
    # (C lines 1072-1080.)
    pos = (max(lnt, nfw_.lim[0]) - nfw_.lim[0])*nfw_.inv_spacing  # fmax

    i = int(pos)
    if i > nfw_.n_nodes - 2:
        i = nfw_.n_nodes - 2

    frac = pos - i
    return i, frac


# u m(c) of the NFW transform for one halo at one k (u_nfw_c header),
#
#   u m(c) = [g(x) - g(xu)] + 2 g(xu) sin^2(c x/2) + [f(xu) - 1/xu] sin(c x)
#   x = k r_s,   xu = (1 + c) x
#
# with f, g read from the nfw_ table as f and G = g + ln t:
#
#   fu = f(xu),   Gx = G(x),   Gu = G(xu),   gu = g(xu) = Gu - ln xu,
#   g(x) - g(xu) = Gx - Gu + ln(1 + c)
#
# The caller passes lnx = ln x and ln1c = ln(1 + c) (the table axis is
# ln t) and divides by m(c). nfw_table must have run (the build is not
# thread-safe; this read is).
def nfw_um(c: float, x: float, lnx: float, ln1c: float) -> float:
    """u m(c) of the NFW transform for one halo at one k, from linear reads of the nfw_ table or the asymptotic
    series above NFW_TASY.

    Translates: cosmolike/halo.c#nfw_um (3ab49b0)

    c: concentration r_Delta/r_s; x: k r_s; lnx: ln x; ln1c: ln(1 + c). Returns u m(c) (the caller divides by m(c)).
    """
    # The table rows and xu (C lines 1104-1107).
    tab_f = nfw_.tab[0]  # f(t) on the ln t grid
    tab_G = nfw_.tab[1]  # G(t) = g(t) + ln t
    lnxu = lnx + ln1c    # ln xu, xu = (1 + c) x
    xu = (1.0 + c)*x

    # f(xu), G(x), G(xu): table reads up to NFW_TASY, the asymptotic
    # series (A&S 5.2.34-35) above it, nested,
    #   f(t) ~ (1 - 2!/t^2 + 4!/t^4 - 6!/t^6 + 8!/t^8)/t
    #   g(t) ~ (1 - 3!/t^2 + 5!/t^4 - 7!/t^6 + 9!/t^8)/t^2
    # (2, 12, 30, 56 and 6, 20, 42, 72 are the ratios of consecutive
    # coefficients). x < xu, so x may sit in the table when xu does not.
    # (C lines 1109-1138.) The C's comments say the compiler fuses the a*b + c reads into multiply-adds; the Python
    # rounds twice, so the two may differ in the last bit.
    fu = Gu = Gx = 0.0  # double fu, Gx, Gu (uninitialized in C)
    if xu <= NFW_TASY:
        frac_u = frac_x = 0.0  # double frac_u, frac_x
        iu, frac_u = nfw_pos(lnxu, frac_u)  # f and G share the grid
        ix, frac_x = nfw_pos(lnx, frac_x)
        Gu = frac_u*(tab_G[iu + 1] - tab_G[iu]) + tab_G[iu]
        fu = frac_u*(tab_f[iu + 1] - tab_f[iu]) + tab_f[iu]
        Gx = frac_x*(tab_G[ix + 1] - tab_G[ix]) + tab_G[ix]
    else:
        v = 1.0/(xu*xu)  # series variable v = 1/xu^2
        fu = (1.0 - 2.0*v*(1.0 - 12.0*v*(1.0 - 30.0*v*(1.0 - 56.0*v))))/xu
        Gu = v*(1.0 - 6.0*v*(1.0 - 20.0*v*(1.0 - 42.0*v*(1.0 - 72.0*v)))) + lnxu
        if x <= NFW_TASY:
            frac_x = 0.0  # double frac_x
            ix, frac_x = nfw_pos(lnx, frac_x)
            Gx = frac_x*(tab_G[ix + 1] - tab_G[ix]) + tab_G[ix]
        else:
            w = 1.0/(x*x)  # series variable w = 1/x^2
            Gx = w*(1.0 - 6.0*w*(1.0 - 20.0*w*(1.0 - 42.0*w*(1.0 - 72.0*w)))) + lnx

    # u m(c) = [g(x) - g(xu)] + 2 g(xu) sin^2(c x/2) + [f(xu) - 1/xu] sin(c x),
    # with g(x) - g(xu) = Gx - Gu + ln1c (C lines 1140-1143)
    gu = Gu - lnxu                # g(xu)
    sin_half = math.sin(0.5*c*x)  # sin(c x/2)
    return (Gx - Gu + ln1c) + 2.0*gu*sin_half*sin_half + (fu - 1.0/xu)*math.sin(c*x)


# ---------------------------------------------------------------------------
# Normalized Fourier transform u(k|M) of the NFW profile truncated at
# r_Delta (astro-ph/0206508 Eq. 81).
#
# The NFW profile (astro-ph/9611107) rho(r) = rho_s/[(r/r_s)(1 + r/r_s)^2],
# r_s = r_Delta/c, holds M = 4 pi rho_s r_s^3 m(c) inside r_Delta, with
# m(c) = ln(1+c) - c/(1+c) (astro-ph/0206508 Eq. 76). With
#
#   r_Delta = (3M/(4 pi Delta rho_m))^(1/3)   (comoving, c/H0)
#   x       = k r_Delta/c = k r_s,   xu = (1 + c) x
#
# Eq. 81 reads
#
#   u = { sin x [Si(xu) - Si(x)] - sin(c x)/xu
#         + cos x [Ci(xu) - Ci(x)] } / m(c)
#
# with Si, Ci the sine and cosine integrals. At k -> 0 the three terms
# tend to 0, -c/(1+c) and ln(1+c), so u -> 1. r_Delta and k are
# comoving (rho_m = rho_crit Omega_m): the scale factor never enters.
#
# Si, Ci oscillate. Abramowitz & Stegun 5.2.6-5.2.7 split them into the
# explicit sin t, cos t and two smooth functions f, g (nfw_ header):
#
#   Si(t) = pi/2 - f(t) cos t - g(t) sin t,   Ci(t) = f(t) sin t - g(t) cos t
#
# In Eq. 81 the sin x, cos x factors then collapse (xu - x = c x); with
# cos(c x) = 1 - 2 sin^2(c x/2) (no cancellation at small c x), exactly
#
#   u m(c) = [g(x) - g(xu)] + 2 g(xu) sin^2(c x/2) + [f(xu) - 1/xu] sin(c x)
#
# Code map: nfw_um reads f, g from the nfw_ table (as f and G = g + ln t,
# linear in ln t) and assembles u m(c); this function supplies r_Delta,
# x, ln x, ln(1 + c) and divides by m(c). Accurate to 6e-7 relative for
# c in [0.05, 100].
#
# Cache invalidation:
#   f, G depend on no parameter: built on the first call, rebuilt when
#   Ntable.random changes (halo_nfw_n). The build is not thread-safe:
#   the first call is halo_warmup's nfw_table(), single-threaded.
# (C lines 1838-1886)
# ---------------------------------------------------------------------------
def u_nfw_c(c: float, k: float, m: float, a: float) -> float:
    """The normalized Fourier transform u(k|M) of the NFW profile truncated at r_Delta, at concentration c.

    Translates: cosmolike/halo.c#u_nfw_c (3ab49b0)

    Parameters:
      c - concentration r_Delta/r_s, c > 0 (m(0) = 0)
      k - wavenumber in (c/H0)^-1, k > 0
      m - halo mass in M_sun/h
      a - scale factor (unused: r_Delta and k are comoving)

    Returns:
      u(k|M), dimensionless; 1 at k -> 0
    """
    # The f, G table (C line 1894).
    nfw_table()

    # r_Delta = (3M/(4 pi Delta rho_m))^(1/3),  x = k r_s = k r_Delta/c (C lines 1896-1899).
    rho_delta = Delta * structs.cosmology.rho_crit * structs.cosmology.Omega_m
    r_delta = math.pow(3./(4.0*math.pi)*(m/rho_delta), 1./3.)
    x = k * r_delta / c

    # The two logarithms nfw_um takes (C lines 1901-1902).
    ln1c = math.log1p(c)  # ln(1 + c)
    lnx = math.log(x)     # ln x

    # u m(c) / m(c) (C line 1904).
    return nfw_um(c, x, lnx, ln1c)/(ln1c - c/(1.0 + c))


# ============================================================================
# [SECTION] HALO MODEL ROUTINES
# ============================================================================


# ---------------------------------------------------------------------------
# Tables of ngal and bgal, built and refilled by hod_tables (its header
# maps each array to the integrals); zero at program start, so the
# first call builds everything.
# (C lines 2090-2095)
# ---------------------------------------------------------------------------
class hod_struct:
    """The file-level cache of hod_tables (an anonymous static struct in the C): the tables of ngal and bgal, their
    a grid, the Gauss-Legendre rule, and the per-node and per-a factors.

    Translates: cosmolike/halo.c#hod_ (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields, zero as the C's "= {0}" gives (C lines 2096-2113).
        self.cache: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
        #                          [0] cosmology, [1] Ntable, [2] HOD,
        #                          [3] clustering n(z), [4] lens
        #                          photo-z, [5] source n(z) (the a
        #                          grid) tags
        self.nbin: int = 0                     # lens bins of the allocation
        self.n_nodes: int = 0                  # Gauss-Legendre mass nodes per lens bin
        self.lim: np.ndarray = np.zeros(3)     # a grid: min, max, step
        self.tab: np.ndarray | None = None     # double***; [2][nbin][N_a] ngal(a_j) (0), bgal(a_j) (1)
        self.node_data: np.ndarray | None = None  # double***; [2][nbin][n_nodes] per mass node q:
        #                                           M_q (0), P_q (1), see hod_tables header
        self.gauss_legendre: np.ndarray | None = None  # double**; [2][n_nodes] Gauss-Legendre nodes x_q (0)
        #                                                and weights w_q (1) on [-1, 1]
        self.a_nodes: np.ndarray | None = None  # double*; [N_a] scale factors of the variance reads
        self.bias_pars: list | None = None      # hb1nu_params*; [N_a] Tinker bias b(nu) parameters at a_j
        self.mult_pars: list | None = None      # fnu_params*; [N_a] Tinker multiplicity f(nu) parameters
        #                                         at a_j


# The cache, a file-level static (C line 2113).
hod_ = hod_struct()


# ---------------------------------------------------------------------------
# P_gm(k, a, ni), the halo-model galaxy-matter power spectrum of lens bin
# ni, from a table of ln P per bin on na x Ntable.N_k_nlin nodes, na =
# Ntable.halo_na_lens, uniform in a over the bin's range [amin_lens,
# amax_lens]
# and in ln k, read bilinearly (interpol2d) and exponentiated:
#
#   P_gm = P_delta b_gal + GM02/n_gal
#   GM02 = int dlnM dn/dlnM (M/rho_m) u_m(k|M) [N_s u_g(k|M) + f_c N_c]
#
# 2-halo: the nonlinear matter spectrum (Pdelta) times the mean galaxy
# bias (bgal). 1-halo: the satellite-matter and central-matter pairs of
# one halo per galaxy (ngal): satellites follow u_g, the NFW profile at
# c_g = gc c, gc = nuisance.gc[ni] (file glossary); the central sits at the
# center (window 1). dn/dlnM, (M/rho_m) u_m as in the section banner;
# N_c, N_s, f_c the occupation of the GALAXY PROFILES banner.
#
# 1. Quadrature: the Gauss-Legendre rule of the section banner
# (item 1) over ln M from ln 10^(lg M_min - 1) of the bin to
# ln limits.halo_m[RANGE_MAX]: nodes x_q, weights w_q on [-1, 1] (gl) are
# mapped per bin in the refill, ln M_q = mid + half_width x_q, weight
# half_width w_q.
#
# 2. Loop levels as in the section banner (item 2): the innermost loop is
# the NFW kernel nfw_um alone. The occupation does not depend on a
# (HOD_nc, HOD_ns only range-check it: amin_lens is a placeholder):
#
#   per refill, per (bin, node) -> bin_tab:
#     M, half_width w (rho_cb/M), r_Delta, N_s, f_c N_c
#   per bin, per a row, threaded:
#     a; Tinker f parameters; ngal, bgal
#   per (a, node) -> a_tab:
#     c = conc(M, a) and c_g = gc c, each with ln(1+c), m(c), r_s, ln r_s;
#     w_matter = dn_halo (M/rho_m)/m(c);
#     W1 = w_matter N_s/m(c_g), W0 = w_matter f_c N_c
#   per (a, k), sum over nodes:
#     um = u_m m(c), ug = u_g m(c_g); GM02 = sum um (W1 ug + W0); ln P
#
# w_matter carries the 1/m(c) of the matter leg, W1 the 1/m(c_g) of the
# satellite leg (the central has no profile). gc = 1 makes c_g = c
# exactly, so ug = um bitwise and one kernel call serves both legs (the
# same_conc branch): half the kernel calls. like.halo_model[3] must be
# HALO_PROFILE_NFW (the rows read nfw_um directly) and nuisance.gc[l] > 0
# in every bin (u_g's condition, checked in the refill); else abort.
#
# Thread safety: the single-threaded halo_warmup call before the
# threaded loops builds every lazy table the rows read (its header). One
# parallel region per bin.
#
# Cache invalidation:
#   rebuild block (table, lim, gl, bin_tab, a_tab, k_tab, k_mult; every
#     allocation lives here, one block each from malloc1d/malloc2d/
#     malloc3d): Ntable.random or redshift.random_clustering (bin count:
#     clustering n(z))
#   refill: cosmology.random, Ntable.random, nuisance.random_galaxy_bias
#     (HOD, gc, and the magnification bias that widens amax_lens),
#     redshift.random_clustering, nuisance.random_photoz_clustering or
#     redshift.random_shear (the source n(z) edge amax_lens widens to);
#     the per-bin a ranges (amin_lens, amax_lens: they move with the
#     lens photo-z shift and stretch) are set at every refill
# (C lines 2722-2791)
# ---------------------------------------------------------------------------

# The static locals of p_gm (C lines 2798-2822).
_p_gm_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_p_gm_table = None    # double***
_p_gm_lim = None      # double**; [nbin+1][3]: row l < nbin the a grid
#                       of bin l (min, max, step); row nbin
#                       the ln k grid (min, max, step)
_p_gm_nbin = 0        # lens bins of the allocation
_p_gm_na = 0          # a nodes per bin
_p_gm_nnode = 0       # Gauss-Legendre mass nodes in ln M
_p_gm_gl = None       # double**; [2][nnode] GL nodes (0), weights (1)
#                       on [-1, 1]
_p_gm_bin_tab = None  # double***; [nbin][5][nnode] per (bin, mass
#                       node): M, half_width w (rho_cb/M)
#                       r_Delta,
#                       N_s, f_c N_c
_p_gm_a_tab = None    # double***; [n_threads][10][nnode]: one (bin,
#                       a-row) iteration's scratch: c,
#                       ln(1+c), r_s, ln r_s and the same
#                       for c_g = gc c, then W1, W0
_p_gm_k_tab = None    # double***; [n_threads][3][n_dense + pads]:
#                       the coarse ln k scratch (coarse
#                       ln GM02, curvatures,
#                       dense ln GM02)
_p_gm_k_step = 0      # dense ln k nodes per coarse one
_p_gm_k_mult = None   # double*; [n_coarse] Thomas multipliers
_p_gm_n_coarse = 0    # coarse ln k nodes, pads included


def p_gm(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("p_gm: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo.py, p_gm)")


# ---------------------------------------------------------------------------
# P_gg(k, a, ni, nj), the halo-model galaxy power spectrum of lens bin ni
# (auto-spectra only: nj must equal ni), from a table of ln P per bin as
# in p_gm (its header: na x Ntable.N_k_nlin nodes uniform in a over the
# bin's range and in ln k, read bilinearly and exponentiated):
#
#   P_gg = P_delta b_gal^2 + G02/n_gal^2
#   G02  = int dlnM dn/dlnM [N_s^2 u_g(k|M)^2 + 2 f_c N_c N_s u_g(k|M)]
#
# 2-halo: the nonlinear matter spectrum (Pdelta) times the mean galaxy
# bias (bgal) squared. 1-halo: the satellite-satellite and
# central-satellite pairs of one halo per galaxy pair (ngal^2);
# satellites follow u_g, the NFW profile at c_g = gc c (file glossary), the
# central sits at the center (window 1). dn/dlnM as in the section
# banner; N_c(M), N_s(M), f_c the occupation of the GALAXY PROFILES
# banner.
#
# 1. Quadrature: the Gauss-Legendre rule of the section banner
# (item 1) over [ln limits.halo_m[RANGE_MIN], ln limits.halo_m[RANGE_MAX]],
# the same for every bin: nodes and weights are mapped once, in the
# rebuild block.
#
# 2. Loop levels as in the section banner (item 2): the innermost loop is
# the NFW kernel nfw_um alone. The occupation does not depend on a
# (HOD_nc, HOD_ns only range-check it: amin_lens is a placeholder):
#
#   per refill, per node -> mass_tab:
#     M, w, r_Delta, w (rho_cb/M)
#   per refill, per (bin, node) -> occ_tab:
#     N_s, f_c N_c
#   per bin, per a row, threaded:
#     a; Tinker f parameters; ngal, bgal
#   per (a, node) -> a_tab:
#     c_g = gc conc(M, a), ln(1+c_g), m(c_g), r_s,g = r_Delta/c_g,
#     ln r_s,g; W2 = dn_halo (N_s/m(c_g))^2,
#     W1 = 2 dn_halo (N_s/m(c_g)) f_c N_c
#   per (a, k), sum over nodes:
#     ug = u_g m(c_g) (nfw_um); G02 = sum ug (W2 ug + W1); ln P
#
# W2 and W1 carry the 1/m(c_g) of each u_g (the central has no profile).
# like.halo_model[3] must be HALO_PROFILE_NFW (the rows read nfw_um
# directly) and nuisance.gc[l] > 0 in every bin (u_g's condition,
# checked in the refill); else abort.
#
# Thread safety: as p_gm (its header).
#
# Cache invalidation:
#   as p_gm (its header); the rebuild block here holds table, lim,
#     mass_tab (with the mapped GL nodes), occ_tab, a_tab, k_tab and
#     k_mult
# (C lines 3259-3319)
# ---------------------------------------------------------------------------

# The static locals of p_gg (C lines 3327-3351).
_p_gg_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_p_gg_table = None     # double***
_p_gg_lim = None       # double**; [nbin+1][3]: row l < nbin the a
#                        grid of bin l (min, max, step);
#                        row nbin the ln k grid
#                        (min, max, step)
_p_gg_nbin = 0         # lens bins of the allocation
_p_gg_na = 0           # a nodes per bin
_p_gg_nnode = 0        # Gauss-Legendre mass nodes in ln M
_p_gg_mass_tab = None  # double**; [4][nnode] per mass node: M,
#                        weight, r_Delta,
#                        weight x (rho_cb/M)
_p_gg_occ_tab = None   # double***; [nbin][2][nnode] per (bin, mass
#                        node): N_s, f_c N_c
_p_gg_a_tab = None     # double***; [n_threads][6][nnode]: one
#                        (bin, a-row) iteration's scratch:
#                        c_g, ln(1+c_g), r_s,g, ln r_s,g,
#                        W2, W1
_p_gg_k_tab = None     # double***; [n_threads][3][n_dense + pads]:
#                        the coarse ln k scratch (coarse
#                        ln G02, curvatures,
#                        dense ln G02)
_p_gg_k_step = 0       # dense ln k nodes per coarse one
_p_gg_k_mult = None    # double*; [n_coarse] Thomas multipliers
_p_gg_n_coarse = 0     # coarse ln k nodes, pads included


def p_gg(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("p_gg: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo.py, p_gg)")


# ============================================================================
# [SECTION] HALO-MODEL INTRINSIC ALIGNMENT
# ============================================================================
#
# Halo-model intrinsic alignments of Fortuna et al. 2021 (F21,
# 2003.02700): red central galaxies align with the large-scale tidal
# field (the NLA 2-halo term, built in cosmo2D.c from Pdelta and the
# red-central fraction read here), and satellite galaxies point
# radially at the center of their host halo (the 1-halo term, tabulated
# here).
#
# One IA population, the shape (source) sample, with an a-free HOD and
# red fractions per halo mass (nuisance.ia_hod, nuisance.ia_red; their
# layouts: the guards of ia_tables):
#
#   N_tot(M) = f_c N_c(M) + N_s(M)          all galaxies of the sample
#   N_rc(M)  = f_c N_c(M) f_red,cen(M)      red centrals
#   N_rs(M)  = N_s(M) f_red,sat(M)          red satellites
#   n_g(a)   = int dlnM dn/dlnM N_tot       number density
#   f_rc(a)  = int dlnM dn/dlnM N_rc / n_g  red-central fraction
#
# The satellite alignment (F21 Eq. 20 with the 0.3 ceiling of F21
# sec. 4.2): the shear of a satellite at distance r from the center is
#
#   gamma_bar(r) = sign(a_1h) min{ |a_1h| [max(r, r_floor)/r_vir]^-2,
#                                  gamma_max }
#
# with r_vir = r_Delta (Delta = 200 times the mean density: F21's
# halo definition and this file's), r_floor = 0.06 Mpc/h and
# gamma_max = 0.3. Both limits are one radius r_e below which
# gamma_bar is flat:
#
#   r_e = max( r_floor, r_vir (|a_1h|/gamma_max)^(1/2) )
#   gamma_bar(r) = a_1h g(r),   g(r) = [max(r, r_e)/r_vir]^-2
#
# The alignment amplitude a_1h(a) = a_1h ((1+z)/(1+z_pivot))^eta_1h
# (nuisance.ia_halo[0..2]) is global; its sign multiplies the dI
# spectrum, its square the II spectrum, and |a_1h(a)| moves r_e.
#
# The Fourier transform of the density-weighted alignment field, per
# unit a_1h (F21 sec. 4.1 and App. C, Eqs. C1-C9; Schneider & Bridle
# 2010, 0903.3870, App. B), at theta_k = pi/2 (F21's choice):
#
#   gamma_hat(k|M) = sum_{l = 2, 4, 6} P_l K_l(k r_s) / m(c)
#   K_l(t)         = int_0^c g(x) x (1 + x)^-2 j_l(t x) dx,   x = r/r_s
#   P_l            = i^l (2l + 1) A_l / (4 pi)
#   m(c)           = ln(1 + c) - c/(1 + c)
#
# j_l the spherical Bessel function and A_l the angular integral of
# sin^-2(theta) e^(2 i phi) against P_l: F21's alignment depends on the
# projected radius, (r sin theta/r_vir)^-2 = (r/r_vir)^-2 sin^-2 theta,
# and e^(2 i phi) is the spin-2 phase of the shear. One angular set
# serves every radius: A_2 = 3 pi/2, A_4 = -5 pi/6, A_6 = 21 pi/32, so
# P_2 = P_4 = -15/8 and P_6 = -273/128.
# Ntable.halo_ia_lmax (2, 4 or 6) truncates the multipole sum; F21 use
# l <= 6. gamma_hat -> 0 as k^2 at k -> 0 (j_l ~ (tx)^l).
#
# The 1-halo spectra (F21 Eqs. 17-18 with f_s <N_s>/n_s = N_rs/n_g, a
# Poisson satellite count, and F21's |gamma_hat| in the dI term):
#
#   P_dI^1h = a_1h(a) f_1h(k) S_dI(k, a)
#   P_II^1h = a_1h(a)^2 f_1h(k) S_II(k, a)
#   S_dI    = int dlnM dn/dlnM (M/rho_m) u(k|M) (N_rs/n_g) |gamma_hat|
#   S_II    = int dlnM dn/dlnM (N_rs/n_g)^2 gamma_hat^2
#
# |gamma_hat| is F21's convention (Eq. 17); the signed halo-model
# product gamma_hat u differs from it only where gamma_hat rings,
# k r_s >~ 3. u(k|M) is the NFW transform (nfw_um); the F21 windows
# (App. B, Eqs. B1-B2) that split the scales between the two terms:
#
#   f_1h(k) = 1 - exp[-(k/k_1h)^2],   f_2h(k) = exp[-(k/k_2h)^2]
#   k_1h = 4 h/Mpc,   k_2h = 6 h/Mpc
#
# Sign convention: the readers return P_dI^1h with the sign of a_1h;
# the C_l cores of cosmo2D.c subtract it, as they subtract the NLA term
# (P_dI^phys = -[f_rc C_1 P_delta f_2h + P_dI^1h], C_1(a) the NLA
# amplitude IA_A1_Z1 of cosmo2D.c, > 0 for A_IA > 0). Radial alignment,
# a_1h > 0, is a negative dI correlation, the same sense as A_IA > 0.
#
# Scope: the matter-intrinsic and intrinsic-intrinsic 1-halo terms. The
# lens-galaxy x satellite 1-halo term S_gI of the HOD galaxy-shear core
# is not tabulated here (that combination aborts in cosmo2D.c).
#
# Glossary of this section:
#
#   ia_a1h            = a_1h(a), the satellite alignment amplitude
#   ia_window_1h,
#   ia_window_2h      = f_1h(k), f_2h(k)
#   ia_fg_read        = f(t), g(t) of the nfw_ table, cubic Hermite read
#   ia_moments        = M_p(x) = int_0^x y^p (1 + y)^-2 dy
#   ia_edge_setup     = the per-halo constants of one integration edge
#   ia_gamma_hat_m    = m(c) gamma_hat(k|M), the satellite kernel
#   ia_tables         = the owner of the S_dI, S_II and f_rc tables
#   ia_f_red_central  = f_rc(a)
#   ia_p1h_dI,
#   ia_p1h_II         = P_dI^1h, P_II^1h
# ---------------------------------------------------------------------------

# r_floor, gamma_max: the F21 alignment profile (F21 sec. 4.2) (C lines 3807-3809)
IA_R_FLOOR_MPCH = 0.06  # Mpc/h, comoving
IA_GAMMA_MAX = 0.3

# k_1h, k_2h of the F21 windows (F21 App. B, Eqs. B1-B2), h/Mpc (C lines 3811-3813)
IA_K1H_HMPC = 4.0
IA_K2H_HMPC = 6.0

# P_l = i^l (2l + 1) A_l/(4 pi) for l = 2, 4, 6 (section banner) (C lines 3815-3817)
IA_NL = 3
IA_MULTIPOLE_WEIGHT = np.array([-1.875, -1.875, -2.1328125])


# ---------------------------------------------------------------------------
# The satellite kernel K_l(t) in closed form. With x_e = r_e/r_s,
# g = (c/x_e)^2 is flat inside x_e and g = c^2 x^-2 outside, so K_l is
# two radial integrals of one family,
#
#   K_l^beta(x0, x1) = int_{x0}^{x1} y^beta (1 + y)^-2 j_l(t y) dy
#
#   K_l(t) = (c/x_e)^2 K_l^+1(0, x_in) + c^2 K_l^-1(x_in, c)
#   x_in   = min(x_e, c)       (the second piece is absent if x_e >= c)
#
# Each integral is E(x1) - E(x0), E(x) = int_0^x, evaluated at each
# edge x by one of two exact formulas:
#
# 1. Closed form (large t x). j_l is a finite sum of sin u/u^n and
#    cos u/u^n (u = t y); partial fractions in y and integration by
#    parts leave the sine and cosine integrals at u = t x and at
#    z = t (1 + x), which the auxiliary functions f, g of A&S 5.2.6-7
#    (the nfw_ table functions) turn into
#
#      G(x) = R_s sin u + R_c cos u - S_u [f(u) cos u + g(u) sin u]
#             - S_z [f(z) cos u + g(z) sin u] + C_z [f(z) sin u - g(z) cos u]
#      E(x) = G(x) - G(0)
#
#    R_s, R_c are polynomials in 1/t whose coefficients are rational
#    functions of the edge x (per-halo constants: ia_edge_setup);
#    S_u, S_z, C_z and G(0) (a combination of f(t), g(t) and pi) are
#    polynomials in 1/t alone. The tables below hold their coefficients,
#    split by parity in 1/t. G is the antiderivative with
#    G(infinity) = 0, so E(x) = G(x) - G(0) and
#    G(0) = -int_0^infinity y^beta (1 + y)^-2 j_l(t y) dy.
#
# 2. Taylor series (small t x). The closed form cancels there (its
#    terms grow like (t x)^-(l+1) while the result is ~ (t x)^l: a
#    cancellation of (t x)^-(2l+1)), while the power series of j_l,
#    j_l(u) = sum_k a_k u^(l+2k), a_k = -a_(k-1)/(2k (2l + 2k + 1)),
#    a_0 = 1/(2l + 1)!!, integrates term by term:
#
#      E(x) = t^l sum_{k < K} a_k M_(beta+l+2k)(x) t^(2k),
#      M_p(x) = int_0^x y^p (1 + y)^-2 dy          (ia_moments)
#
#    a_k M_p(x) is a per-halo constant, so per k the series is one
#    Horner polynomial in t^2.
#
# Switch rule, per edge x and multipole l: the series below
# u = t x < s_l(x), the closed form at and above it, with
#
#   s_l(x) = min( max(U_MIN_l, T_MIN_l x), U_MAX ),   K = ceil(K0 + K1 s_l)
#
# The closed form is accurate once both u and t are large enough
# (U_MIN, T_MIN); the series loses digits once its alternating terms
# (~ e^u) grow past the result (U_MAX), and needs K0 + K1 u terms.
# ---------------------------------------------------------------------------
# The switch constants (C lines 3872-3876).
IA_SWITCH_U_MIN = np.array([3.0, 4.4, 5.0])
IA_SWITCH_T_MIN = np.array([0.6, 2.0, 3.2])
IA_SWITCH_U_MAX = 24.0
IA_SERIES_K0 = 12.0
IA_SERIES_K1 = 1.2

# sizes: terms of the series at s_l = U_MAX, ceil(K0 + K1 U_MAX); the
# highest moment it reads, M_p with p = 1 + 6 + 2 (IA_KMAX - 1); the
# coefficients in 1/t of the l = 6 polynomials (up to t^-7), also the
# number of x-coefficients (x^0 .. x^7) of the r_s,j, r_c,j numerators;
# and the coefficients of one parity (C lines 3878-3886)
IA_KMAX = 41
IA_PMAX = 87
IA_NCOEF = 8
IA_NHALF = 4

# Coefficient tables, index [l/2 - 1][0: beta = +1, 1: beta = -1]:
#
#   S_u, S_z (odd in 1/t)  = (1/t) sum_j IA_S_U[j] t^-2j (same for S_Z)
#   C_z (even in 1/t)      = sum_j IA_C_Z[j] t^-2j
#   G(0) = f(t) (1/t) sum_j IA_G0_F[j] t^-2j + g(t) sum_j IA_G0_G[j] t^-2j
#          + sum_n IA_G0_C[n] t^-n
#   R_s = (1/t) sum_j r_s,j t^-2j,   R_c = sum_j r_c,j t^-2j, with
#   r_s,j = [sum_i IA_R_S_NUM[j][i] x^i] / [x^IA_R_S_XPOW[j] (1 + x)]
#   (same for r_c,j with IA_R_C_NUM, IA_R_C_XPOW)
# (C lines 3888-3910)
IA_S_U = np.array([
    [  # l = 2
        [0.0, -6.0, 0.0, 0.0],  # beta = +1
        [-1.0, -12.0, 0.0, 0.0],  # beta = -1
    ],
    [  # l = 4
        [0.0, -15.0, -420.0, 0.0],  # beta = +1
        [-0.75, -30.0, -630.0, 0.0],  # beta = -1
    ],
    [  # l = 6
        [0.0, -26.25, -1890.0, -62370.0],  # beta = +1
        [-0.625, -52.5, -2835.0, -83160.0],  # beta = -1
    ],
])

# (C lines 3912-3925)
IA_S_Z = np.array([
    [  # l = 2
        [-3.0, 6.0, 0.0, 0.0],  # beta = +1
        [-5.0, 12.0, 0.0, 0.0],  # beta = -1
    ],
    [  # l = 4
        [10.0, -195.0, 420.0, 0.0],  # beta = +1
        [12.0, -285.0, 630.0, 0.0],  # beta = -1
    ],
    [  # l = 6
        [-21.0, 1680.0, -29295.0, 62370.0],  # beta = +1
        [-23.0, 2100.0, -38745.0, 83160.0],  # beta = -1
    ],
])

# (C lines 3927-3940)
IA_C_Z = np.array([
    [  # l = 2
        [-1.0, 6.0, 0.0, 0.0],  # beta = +1
        [-1.0, 12.0, 0.0, 0.0],  # beta = -1
    ],
    [  # l = 4
        [1.0, -55.0, 420.0, 0.0],  # beta = +1
        [1.0, -75.0, 630.0, 0.0],  # beta = -1
    ],
    [  # l = 6
        [-1.0, 231.0, -8505.0, 62370.0],  # beta = +1
        [-1.0, 273.0, -11025.0, 83160.0],  # beta = -1
    ],
])

# (C lines 3942-3955)
IA_G0_F = np.array([
    [  # l = 2
        [3.0, -6.0, 0.0, 0.0],  # beta = +1
        [5.0, -12.0, 0.0, 0.0],  # beta = -1
    ],
    [  # l = 4
        [-10.0, 195.0, -420.0, 0.0],  # beta = +1
        [-12.0, 285.0, -630.0, 0.0],  # beta = -1
    ],
    [  # l = 6
        [21.0, -1680.0, 29295.0, -62370.0],  # beta = +1
        [23.0, -2100.0, 38745.0, -83160.0],  # beta = -1
    ],
])

# (C lines 3957-3970)
IA_G0_G = np.array([
    [  # l = 2
        [1.0, -6.0, 0.0, 0.0],  # beta = +1
        [1.0, -12.0, 0.0, 0.0],  # beta = -1
    ],
    [  # l = 4
        [-1.0, 55.0, -420.0, 0.0],  # beta = +1
        [-1.0, 75.0, -630.0, 0.0],  # beta = -1
    ],
    [  # l = 6
        [1.0, -231.0, 8505.0, -62370.0],  # beta = +1
        [1.0, -273.0, 11025.0, -83160.0],  # beta = -1
    ],
])

# (C lines 3972-3991)
IA_G0_C = np.array([
    [  # l = 2
        [0.0, 0.0, -6.0, 9.4247779607693793, 0.0, 0.0, 0.0, 0.0],  # beta = +1
        [-0.33333333333333331, 1.5707963267948966, -12.0, 18.849555921538759,
         0.0, 0.0, 0.0, 0.0],  # beta = -1
    ],
    [  # l = 4
        [0.0, 0.0, 8.3333333333333339, 23.56194490192345, -420.0,
         659.73445725385659, 0.0, 0.0],  # beta = +1
        [-0.13333333333333333, 1.1780972450961724, 5.0, 47.1238898038469,
         -630.0, 989.60168588078488, 0.0, 0.0],  # beta = -1
    ],
    [  # l = 6
        [0.0, 0.0, -25.199999999999999, 41.233403578366037, 1575.0,
         2968.8050576423548, -62370.0, 97970.566902197708],  # beta = +1
        [-0.076190476190476197, 0.98174770424681035, -33.600000000000001,
         82.466807156732074, 1785.0, 4453.2075864635317, -83160.0,
         130627.42253626361],  # beta = -1
    ],
])

# 192 numbers, generated from the C by pycosmolike/scripts/extract_halo_data.py (C lines 3993-4037)
IA_R_S_NUM = halo_data.IA_R_S_NUM

# (C lines 4039-4043)
IA_R_S_XPOW = np.array([
    [[0, 1, 0, 0], [0, 3, 0, 0]],  # l = 2
    [[0, 1, 3, 0], [0, 3, 5, 0]],  # l = 4
    [[0, 1, 3, 5], [0, 3, 5, 7]],  # l = 6
], dtype=np.int32)

# 192 numbers, generated from the C by pycosmolike/scripts/extract_halo_data.py (C lines 4045-4088)
IA_R_C_NUM = halo_data.IA_R_C_NUM

# (C lines 4090-4094)
IA_R_C_XPOW = np.array([
    [[0, 0, 0, 0], [0, 2, 0, 0]],  # l = 2
    [[0, 0, 2, 0], [0, 2, 4, 0]],  # l = 4
    [[0, 0, 2, 4], [0, 2, 4, 6]],  # l = 6
], dtype=np.int32)


# ---------------------------------------------------------------------------
# Per-halo constants of the satellite kernel. One ia_edge per edge x of
# the radial integrals (x_in, and c when the power-law piece exists);
# every array is indexed [l/2 - 1][beta: 0 = +1, 1 = -1].
# ---------------------------------------------------------------------------
class ia_edge:
    """The per-halo constants of one edge x of the IA kernel's radial integrals.

    Translates: cosmolike/halo.c#ia_edge (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (C lines 4103-4112).
        self.x: float = 0.0  # edge radius in units of r_s
        self.lnx: float = 0.0  # ln x
        self.ln1x: float = 0.0  # ln(1 + x)
        self.switch_u: np.ndarray = np.zeros(IA_NL)  # s_l(x): series below u = t x < s_l
        self.n_series: np.ndarray = np.zeros(IA_NL, dtype=np.int32)  # K: series terms at this edge
        self.series: np.ndarray = np.zeros((IA_NL, 2, IA_KMAX))  # a_k M_(beta+l+2k)(x)
        self.r_sin: np.ndarray = np.zeros((IA_NL, 2, IA_NHALF))  # r_s,j(x): R_s = (1/t) sum r_s,j t^-2j
        self.r_cos: np.ndarray = np.zeros((IA_NL, 2, IA_NHALF))  # r_c,j(x): R_c = sum r_c,j t^-2j


class ia_halo:
    """The per-halo constants of the IA kernel: concentration, r_s, weights, and its one or two edges.

    Translates: cosmolike/halo.c#ia_halo (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (C lines 4115-4126).
        self.conc: float = 0.0  # c(M, a)
        self.ln1c: float = 0.0  # ln(1 + c)
        self.r_s: float = 0.0  # r_s = r_Delta/c, c/H0
        self.lnrs: float = 0.0  # ln r_s
        self.w_inner: float = 0.0  # (c/x_e)^2: g inside x_e
        self.conc2: float = 0.0  # c^2: g = c^2 x^-2 outside x_e
        self.w_dI: float = 0.0  # dn (M/rho_m) (N_rs/n_g)/m(c)^2
        self.w_II: float = 0.0  # dn (N_rs/n_g)^2/m(c)^2
        self.has_power: int = 0  # 1: x_e < c, the power-law piece exists
        self.edge: list = [ia_edge(), ia_edge()]  # [0] x_in = min(x_e, c), [1] c


# ---------------------------------------------------------------------------
# Tables of the halo-model IA, built and refilled by ia_tables (its
# header maps each array to the integrals); zero at program start, so
# the first call builds everything.
# ---------------------------------------------------------------------------
class ia_struct:
    """The file-level tables of the halo-model IA (an anonymous static struct in the C), filled by ia_tables.

    Translates: cosmolike/halo.c#ia_ (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields, zero as the C's "= {0}" gives (C lines 4134-4160).
        self.cache: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)  # [0] cosmology, [1] Ntable,
        #   [2] nuisance.random_ia_halo, [3] shear n(z), [4] source photo-z
        self.n_a: int = 0  # a nodes
        self.n_nodes: int = 0  # Gauss-Legendre mass nodes in ln M
        self.n_active: int = 0  # mass nodes with red satellites, N_rs > 0
        self.n_l: int = 0  # multipoles in the kernel, halo_ia_lmax/2
        self.k_step: int = 0  # dense ln k nodes per coarse one
        self.n_coarse: int = 0  # coarse ln k nodes, pads included
        self.block_rows: int = 0  # a rows per block of the halo scratch
        self.lim: np.ndarray = np.zeros((2, 3))  # [0] a grid, [1] ln k grid: min, max, step
        self.tab: np.ndarray | None = None  # double***; [2][n_a][N_k_nlin] ln S_dI (0), ln S_II (1)
        self.f_red_cen: np.ndarray | None = None  # double*; [n_a] f_rc(a_i)
        self.mass_node: np.ndarray | None = None  # double**; [8][n_nodes] per mass node q: M, GL weight,
        #   GL weight x (rho_cb/M), r_Delta, M/rho_m, N_tot, N_rc, N_rs
        self.active: np.ndarray | None = None  # int*; [n_nodes] mass-node index of each active node
        self.row: np.ndarray | None = None  # double**; [2][n_a] per a row: a_1h(a), n_g(a)
        self.fnu_pars: list | None = None  # fnu_params*; [n_a] Tinker f(nu) parameters per a row
        self.dn: np.ndarray | None = None  # double**; [n_a][n_nodes] GL weight x dn/dlnM
        self.halo: list | None = None  # ia_halo*; [block_rows x n_nodes] kernel constants
        self.ln_coarse: np.ndarray | None = None  # double***; [2][n_a][n_coarse] ln S_dI, ln S_II, coarse
        self.curv: np.ndarray | None = None  # double**; [n_a][n_coarse] spline curvatures (scratch)
        self.k_mult: np.ndarray | None = None  # double*; [n_coarse] Thomas multipliers of the spline
        self.fg_slope: np.ndarray | None = None  # double**; [2][nfw_.n_nodes] Hermite slopes of f, G


ia_ = ia_struct()


def ia_window_2h(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("ia_window_2h: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo.py, ia_window_2h)")


# Per-k quantities of one edge that every multipole shares: the phase
# u = t x and the three f, g combinations of the closed form G(x)
class ia_phase:
    """The per-k phase u = t x of one edge and the three f, g combinations of the closed form G(x).

    Translates: cosmolike/halo.c#ia_phase (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (C lines 4493-4499).
        self.sin_u: float = 0.0  # sin u
        self.cos_u: float = 0.0  # cos u
        self.comb_u: float = 0.0  # f(u) cos u + g(u) sin u   (multiplies S_u)
        self.comb_z1: float = 0.0  # f(z) cos u + g(z) sin u   (multiplies S_z)
        self.comb_z2: float = 0.0  # f(z) sin u - g(z) cos u   (multiplies C_z)


# Per-k quantities of one multipole l and slope beta: the polynomials in
# 1/t of the closed form and its value at 0 (tables' header)
class ia_poly:
    """The per-k polynomials in 1/t of one multipole and slope, and G(0).

    Translates: cosmolike/halo.c#ia_poly (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (C lines 4504-4509).
        self.S_u: float = 0.0
        self.S_z: float = 0.0
        self.C_z: float = 0.0
        self.G_zero: float = 0.0  # G(0)


# ---------------------------------------------------------------------------
# Fills ia_: the 1-halo IA sums S_dI, S_II and the red-central fraction
# f_rc on one (a, ln k) grid over the source redshift range (section
# banner for the physics):
#
#   S_dI(k, a) = int dlnM dn/dlnM (M/rho_m) u(k|M) (N_rs/n_g) |gamma_hat|
#   S_II(k, a) = int dlnM dn/dlnM (N_rs/n_g)^2 gamma_hat^2
#   f_rc(a)    = int dlnM dn/dlnM N_rc / n_g(a)
#   n_g(a)     = int dlnM dn/dlnM N_tot
#
#   dn/dlnM = (rho_cb/M) nu f(nu) dlnnu/dlnM,  nu = delta_c/sigma_cb(M,a)
#
# with the occupations of the section banner (nuisance.ia_hod, the
# Zheng et al. form of HOD_nc, HOD_ns with the IA population's own
# parameters; nuisance.ia_red, the red fractions
# f_red = (1/2) [1 + tanh((log10 M - log10 M_red)/width)]), u(k|M) the
# NFW transform and gamma_hat the satellite kernel (ia_gamma_hat_m).
#
# 1. Quadrature: the Gauss-Legendre rule of the POWER SPECTRA banner
# (item 1: the Ntable.halo_nm ladder on Ntable.high_def_integration)
# over [ln limits.halo_m[RANGE_MIN], ln limits.halo_m[RANGE_MAX]]. Only
# the nodes with red satellites (N_rs > 0: above the satellite cutoff
# M_0) enter the S sums ("active" nodes); every node enters n_g and
# f_rc.
#
# 2. Grids: Ntable.halo_ia_na nodes uniform in a over the source range
# [min_i amin_source(i), max_i amax_source(i)], set at every refill
# (it moves with the source photo-z parameters); the ln k grid of the
# spectra (Ntable.N_k_nlin nodes on [ln k_min, ln k_max]). The S sums are
# computed exactly on the coarse ln k grid of p_gm (every k_step-th
# node, plus pads) and their logs splined to the dense grid
# (ln_k_spline_upsample).
#
# 3. Loop nests (each a separate OpenMP loop, so every expensive
# per-halo or per-k quantity is spread over all threads):
#
#   per refill, per mass node q (serial)
#     -> mass_node: M, w (rho_cb/M),
#        r_Delta, M/rho_m, N_tot, N_rc, N_rs; the active node list
#   per a row i (threaded)
#     -> row: a_1h(a); fnu_pars; dn[i][q] = w (rho_cb/M)
#        dlnnu/dlnM f(nu) nu; n_g(a_i); f_red_cen[i]
#   per row block, collapse(2) over (row, active node) (threaded)
#     -> halo: c = conc(M, a), ln(1+c), r_s, ln r_s, x_e, the weights
#        w_dI, w_II and the kernel's edge constants (ia_edge_setup)
#   per row block, collapse(2) over (row, coarse k) (threaded)
#     -> ln_coarse: ln sum_q w_dI um |gamma_m|, ln sum_q w_II gamma_m^2,
#        um = u m(c) (nfw_um), gamma_m = m(c) gamma_hat (ia_gamma_hat_m)
#   per a row i (threaded)
#     -> tab: the two coarse ln k rows splined to the dense ln k grid
#
# The halo constants of all (row, active node) pairs are held at once
# when they fit IA_HALO_SCRATCH halos; otherwise the rows are processed
# in blocks of block_rows (a scratch of block_rows x n_nodes halos).
# The 1/m(c)^2 of um and gamma_m lives in w_dI and w_II.
#
# The logs: u m(c) > 0 on the table's (c, k r_s) range (checked
# numerically for the truncated NFW transform) and |gamma_hat| >= 0, so
# both sums are positive; a non-positive sum aborts. f_1h(k)
# and the amplitude a_1h(a) multiply at read (ia_p1h_dI, ia_p1h_II), so
# the tables keep the smooth k^2 (S_dI) and k^4 (S_II) rise at low k.
#
# Thread safety: the single-threaded halo_warmup call before the
# threaded loops builds every lazy table the rows read (its header);
# the Hermite slopes of the nfw_ table are built in the rebuild block.
# Every table value is one serial sum over mass nodes; threads only
# split the table nodes, so no table depends on the thread count.
#
# Aborts: like.halo_model[3] not HALO_PROFILE_NFW; Ntable.halo_ia_lmax
# not 2, 4 or 6; an IA HOD that is not set (log10 M_min outside
# [10, 16]) or has sigma_lgM <= 0; a red-fraction width <= 0; no mass
# node with red satellites; n_g = 0 at some a.
#
# Cache invalidation:
#   rebuild (sizes, allocations, the GL rule, the ln k axes, the
#     Hermite slopes): Ntable.random
#   refill: cosmology.random, Ntable.random, nuisance.random_ia_halo,
#     redshift.random_shear, nuisance.random_photoz_shear
# ---------------------------------------------------------------------------
IA_HALO_SCRATCH = 4096  # halo constants held at once (C line 4796)


def ia_f_red_central(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("ia_f_red_central: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo.py, ia_f_red_central)")


def ia_p1h_dI(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("ia_p1h_dI: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo.py, ia_p1h_dI)")


def ia_p1h_II(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("ia_p1h_II: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo.py, ia_p1h_II)")
