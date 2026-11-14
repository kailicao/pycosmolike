"""The Python-facing wrappers of the halo model (halo.c), and three inputs of it from cosmo3D.c: each checks its
input, calls one C function (in a serial loop over k for the array overloads), and returns the result; four
setters write the HOD and halo-model intrinsic-alignment parameters into `structs.nuisance` and draw the cache keys.

Translates cosmolike/halo_wrapper.hpp and cosmolike/halo_wrapper.cpp (cocoa-cosmolike-core 3ab49b0), namespace
cosmolike_interface. The header holds only declarations and comments (kept below, as header lines). Armadillo's
columns are 1D NumPy arrays (`k(i)` is `k[i]`, `n_elem` is `.size`, `arma::Col<double> res(n, arma::fill::zeros)`
is `np.zeros(n)`); CARMA turns a returned column into a NumPy array of shape (n, 1) at the pybind11 boundary, which
is not part of these functions. Overloads are numbered in the order of the .cpp, as the site numbers them: the
scalar overload first (`p_gm_cpp`), the array one second (`p_gm_cpp_2`). spdlog goes through `log.py`, by the C
names (`spdlog::critical` is `log.spdlog_critical`, its `{}` format kept).

Header comments (header lines 15-73):

  Halo-model bindings (halo.c), implemented in halo_wrapper.cpp.

  halo.c computes the halo model: the halo mass function and halo bias (Tinker et al. 2010 fits by default;
  like.halo_model selects the alternatives), the halo concentration and density profile (NFW), the HOD galaxy
  counts, and the power spectra assembled from them. Its functions are plain C. This layer makes them callable from
  Python, so the unit tests (projects/roman_real/tests/data_vector/test_halo.py) and notebooks can evaluate them one
  number at a time.

  One Python call travels

    ci.p_gm(k, a, ni)                     (Python)
      -> m.def("p_gm", ...)               (project interface.cpp)
      -> p_gm_cpp(k, a, ni)               (this layer: checks the input, loops over arrays)
      -> p_gm(k, a, ni)                   (halo.c: reads a cached table)
      -> on first use, or after a cache key changed: the table is refilled (the halo-model mass integrals at
         every (a, ln k) node)

  Names: each function below is the C function's name plus _cpp, and its Python name is the C name itself (as for
  the sigma2 and scale-cut bindings): halo.c p_gm -> p_gm_cpp -> ci.p_gm.

  Units: halo.c works in cosmolike code units and this layer passes them through unconverted (unlike the scale-cut
  wrappers, whose k is in (Mpc/h)^-1):

    k      = wavenumber in (c/H0)^-1: k = k[h/Mpc] * coverH0, with coverH0 = c/H0 = 2997.92458 Mpc/h
    P      = power spectra in (c/H0)^3: P = P[(Mpc/h)^3] / coverH0^3
    m, M   = halo mass in M_sun/h
    rv     = halo radius in c/H0
    ngal   = comoving galaxy number density in (c/H0)^-3
    a      = scale factor; wherever the mass function (fnu) or the HOD enter, halo.c requires 0 < a < 1
             (a = 1 aborts)
    ni, nj = lens (clustering) tomographic bins, counted from 0

  Dimensionless: u_nfw_c, conc, hb1nu, fnu, dlognudlogm, bias_norm, bgal, ia_f_red_central, ia_window_2h.

  Warm-up: halo.c's spectrum builders call halo_warmup before their OpenMP loops, so every lazily built table is
  built on one thread. Python calls arrive one at a time, so any lazy build a wrapper triggers is serial already.

  Threading: the array overloads loop serially over their inputs. The parallelism lives inside halo.c, in the table
  builders a first call triggers.

Source comments (C lines 41-60):

  Pybind wrappers of the halo model (halo.c). The header (halo_wrapper.hpp) documents the call chain, the units and
  the warm-up once; each function below says which C function it calls and what comes back.

  Conventions shared by every wrapper here:

    scalar overload = one C call, one number back
    array overload  = the same C call in a serial loop over the k array, one number per k, returned as
                      arma::Col<double>
    bad input       = spdlog::critical + exit(1), the same way the C code itself fails (a bad bin or k <= 0
                      would otherwise index a table out of bounds or take log(0))

  carma converts at the pybind11 boundary: a numpy array handed to an arma::Col<double> parameter arrives as an
  armadillo column (a copy), and a returned arma::Col<double> reaches Python as a numpy array of shape (n, 1) -
  np.ravel gives the flat (n,) array.
"""

import math

import numpy as np

from pycosmolike.legacy import log
from pycosmolike.legacy.cosmolike import basics, cosmo3D, generic_interface, halo, structs


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# INPUT CHECKS (PRIVATE)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Abort unless ni names a lens (clustering) tomographic bin.
#
# The HOD tables are indexed [ni][...], so a bin outside
# [0, clustering_nbin) would read unrelated memory rather than fail.
# (C lines 73-85)
# ---------------------------------------------------------------------------
def check_lens_bin(fname: str, ni: int) -> None:
    """Stop the program unless 0 <= ni < redshift.clustering_nbin.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::check_lens_bin (3ab49b0)

    Parameters:
      fname - name of the calling wrapper, for the message
      ni    - lens bin to check

    Returns:
      nothing; an invalid bin aborts (spdlog::critical + exit)
    """
    # The bin's range (C lines 88-92).
    if ni < 0 or ni > structs.redshift.clustering_nbin - 1:
        log.spdlog_critical("{}: invalid bin input ni = {} (clustering_nbin = {})",
                            fname, ni, structs.redshift.clustering_nbin)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Abort unless k is a positive wavenumber (the spectra tables are read
# at ln k).
# (C lines 98-108)
# ---------------------------------------------------------------------------
def check_wavenumber(fname: str, k: float) -> None:
    """Stop the program unless k > 0 (a NaN fails too).

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::check_wavenumber (3ab49b0)

    Parameters:
      fname - name of the calling wrapper, for the message
      k     - wavenumber in (c/H0)^-1

    Returns:
      nothing; k <= 0 (or NaN) aborts (spdlog::critical + exit)
    """
    # k > 0, written so that a NaN fails (C lines 111-114).
    if not (k > 0):
        log.spdlog_critical("{}: k = {} not positive", fname, k)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Abort unless the k array is non-empty and every entry is positive.
# (C lines 120-130)
# ---------------------------------------------------------------------------
def check_wavenumbers(fname: str, k: np.ndarray) -> None:
    """Stop the program on an empty k array or any k[i] <= 0 (or NaN).

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::check_wavenumbers (3ab49b0)

    Parameters:
      fname - name of the calling wrapper, for the message
      k     - wavenumbers in (c/H0)^-1

    Returns:
      nothing; an empty array or any k(i) <= 0 aborts (spdlog::critical + exit)
    """
    # An empty array (C lines 133-136).
    if 0 == k.size:
        log.spdlog_critical("{}: k array size = 0", fname)
        raise SystemExit(1)

    # Each entry, k(i) > 0 written so that a NaN fails (C lines 137-142).
    for i in range(k.size):
        if not (k[i] > 0):
            log.spdlog_critical("{}: k({}) = {} not positive", fname, i, k[i])
            raise SystemExit(1)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Abort unless a is a scale factor strictly inside (0, 1).
#
# The IA readers index their tables at a and evaluate (1 + z) = 1/a, so
# a <= 0 would divide by zero or read a negative redshift, and a >= 1
# lies outside every source redshift range.
# (C lines 148-161)
# ---------------------------------------------------------------------------
def check_scale_factor(fname: str, a: float) -> None:
    """Stop the program unless 0 < a < 1 (a NaN fails too); used by the IA wrappers only.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::check_scale_factor (3ab49b0)

    Parameters:
      fname - name of the calling wrapper, for the message
      a     - scale factor

    Returns:
      nothing; a outside (0, 1) (or NaN) aborts (spdlog::critical + exit)
    """
    # 0 < a < 1, written so that a NaN fails (C lines 164-167).
    if not (a > 0 and a < 1):
        log.spdlog_critical("{}: a = {} outside (0, 1)", fname, a)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# PEAK-BACKGROUND SPLIT KERNELS (Tinker et al. 2010) AND CONCENTRATION
#
# The halo model labels a halo of mass M by its peak height
#
#   nu = delta_c / sigma(M, a),   sigma(M, a) = sqrt(sigma2(M,a))
#
# (delta_c = 1.686 the collapse threshold, sigma the rms linear cb
# density fluctuation at a in a sphere holding mass M). Rare, massive
# halos have nu >> 1. In this variable the Tinker et al. 2010 fits (the
# defaults) are nearly universal:
#
#   f(nu) dnu = fraction of all matter in halos with peak height in
#               [nu, nu + dnu]            (Eqs. 8-12, Table 4)
#   b(nu)     = linear bias of those halos (Eq. 6, Table 2)
#
# and the mass function follows as dn/dlnM = (rho_cb/M) f(nu) nu
# dln nu/dln M - which is where dlognudlogm enters.
# (C lines 170-192; header lines 75-81)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Halo bias b(nu) of the peak-background split: Tinker et al. 2010 Eq. 6
# with the Table 2 coefficients at Delta = 200 (the default), or Sheth,
# Mo & Tormen 2001 Eq. 8.
#
# Calls halo.c hb1nu (fit selected by like.halo_model[1]). A closed form,
# no table.
# (C lines 194-209; header line 83: halo bias b(nu) at peak height
# nu = delta_c/sigma_cb(M, a))
# ---------------------------------------------------------------------------
def hb1nu_cpp(nu: float, a: float) -> float:
    """Halo bias b(nu) of the peak-background split, from halo.c hb1nu.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::hb1nu_cpp (3ab49b0)

    Parameters:
      nu - peak height delta_c/sigma(M, a)
      a  - scale factor (the Delta = 200 fit does not evolve; kept for the halo.c signature)

    Returns:
      b(nu), dimensionless
    """
    # The C call (C line 215).
    return halo.hb1nu(nu, a)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Multiplicity function f(nu) of the Tinker et al. 2010 mass function
# (the default), Eqs. 8-12 with the Table 4 parameters at Delta = 200;
# the redshift evolution of the parameters is frozen beyond z = 3, as
# the paper recommends (its simulations span 0 <= z <= 2.5). The
# amplitude alpha of f(nu) is set at every a by Eq. 7 of the paper,
# int b f dnu = 1 over all nu (matter is unbiased with respect to
# itself). HMF_TINKER_2008 evaluates Tinker et al. 2008 instead, with
# that paper's own amplitude and no table.
#
# Calls halo.c fnu (fit selected by like.halo_model[0]): a closed form
# in nu whose alpha is read from a table in a (halo.c tinker_alpha,
# rebuilt when like.halo_model[0..1] or Ntable.random change).
# (C lines 223-243; header line 86: multiplicity function f(nu) of the
# halo mass function)
# ---------------------------------------------------------------------------
def fnu_cpp(nu: float, a: float) -> float:
    """Multiplicity function f(nu) of the halo mass function, from halo.c fnu.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::fnu_cpp (3ab49b0)

    Parameters:
      nu - peak height delta_c/sigma(M, a)
      a  - scale factor, 0 < a < 1 (halo.c aborts otherwise)

    Returns:
      f(nu), dimensionless (per unit nu)
    """
    # The C call (C line 249).
    return halo.fnu(nu, a)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Halo concentration c = r_Delta/r_s at Delta = 200 times the mean
# matter density. The default is Bhattacharya et al. 2013 Table 2,
#
#   c = 9.0 nu^-0.29 D^1.15,   nu = delta_c/sigma_cb(m,a),
#
# with D = sigma_cb(m,a)/sigma_cb(m,1) read from the cached sigma2(m,a)
# table of cosmo3D.c; CONCENTRATION_DUFFY_2008 gives Duffy et al. 2008,
# c = 10.14 (m/2e12)^-0.081 a^1.01, with no sigma2 read.
#
# Calls halo.c conc (fit selected by like.halo_model[2]).
# (C lines 257-275; header lines 89-90: halo concentration c(m),
# Delta = 200 mean (Bhattacharya et al. 2013 by default; like.halo_model[2]
# selects Duffy et al. 2008))
# ---------------------------------------------------------------------------
def conc_cpp(m: float, a: float) -> float:
    """Halo concentration c(m) at Delta = 200 times the mean density, from halo.c conc.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::conc_cpp (3ab49b0)

    Parameters:
      m - halo mass in M_sun/h
      a - scale factor

    Returns:
      c(m), dimensionless
    """
    # The C call (C line 281).
    return halo.conc(m, a)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Logarithmic slope d ln nu / d ln M of the peak height.
#
# Massive neutrinos give mass-dependent growth, so the cb slope must
# be evaluated at the requested scale factor:
#
#   d ln nu/d ln M = -(1/2) d ln sigma2(M,a)/d ln M at fixed a
#
# Calls halo.c dlognudlogm, which reads the FFTLog slope table by
# bilinear interpolation in ln M and a. The mass grid contains
# Ntable.N_M[NODES_DENSE] nodes between limits.halo_m's endpoints, with
# additional lower-mass nodes at the same spacing for the covariance tail.
# (C lines 289-308; header line 93: d ln nu / d ln M at (M, a), read from
# the cached sigma2 slope table)
# ---------------------------------------------------------------------------
def dlognudlogm_cpp(M: float, a: float) -> float:
    """Logarithmic slope d ln nu / d ln M of the peak height at fixed a, from halo.c dlognudlogm.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::dlognudlogm_cpp (3ab49b0)

    Parameters:
      M - halo mass in M_sun/h
      a - scale factor at which the mass slope is evaluated

    Returns:
      d ln nu/d ln M at fixed a, dimensionless
    """
    # The C call (C line 314).
    return halo.dlognudlogm(M, a)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Share of the halo-bias consistency relation that the tabulated mass
# range covers:
#
#   bias_norm(a) = int_{nu(M_min)}^{nu(M_max)} b(nu) f(nu) dnu
#
# with M_min, M_max = limits.halo_m[RANGE_MIN], limits.halo_m[RANGE_MAX].
# Over all nu the integral is 1 by construction for the default mass
# function: the amplitude alpha of f(nu) is set at every a by Tinker et
# al. 2010 Eq. 7, int b f dnu = 1 (matter is unbiased with respect to
# itself; halo.c tinker_alpha). Over the tabulated mass range it is
# below 1, 0.83 at z = 0 and 0.72 at z = 1 with the defaults, because
# the light halos under M_min hold a sizable share of the matter. The
# 2-halo sum of a halo-model matter spectrum
# (future_port_unfinished/halo_pmm.c) runs over the tabulated range and
# adds the missing 1 - bias_norm(a) back as halos of mass exactly M_min,
# the additive correction of Mead et al. 2020 (2005.00009 App. A), so
# that P_2h -> P_lin as k -> 0 with the mass function left as fitted.
#
# Calls halo.c bias_norm: a cached table on Ntable.N_a nodes in a over
# [limits.a_min, 0.9999999], filled by one threaded Gauss-Legendre pass
# and read by linear interpolation (constant extrapolation past the
# last node).
# (C lines 322-351; header lines 98-100: integral of b(nu) f(nu) over the
# tabulated mass range; 1 - bias_norm is the HMx additive 2-halo
# correction of a halo-model I11 sum (future_port_unfinished/halo_pmm.c;
# table in a))
# ---------------------------------------------------------------------------
def bias_norm_cpp(a: float) -> float:
    """The integral of b(nu) f(nu) dnu over the tabulated mass range, from halo.c bias_norm.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::bias_norm_cpp (3ab49b0)

    Parameters:
      a - scale factor

    Returns:
      bias_norm(a), dimensionless
    """
    # The C call (C line 356).
    return halo.bias_norm(a)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# HALO PROFILES
#
# A profile enters the halo model through its Fourier transform
# normalized by the enclosed mass, u(k|m): u -> 1 as k -> 0 (on scales
# much larger than the halo it is a point mass) and u falls off once
# k r_Delta/c ~ 1 (the halo is resolved).
# (C lines 359-370; header lines 103-109)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Fourier transform of the NFW density profile truncated at r_Delta,
# normalized to 1 at k = 0 (Cooray & Sheth 2002, analytic form in the
# sine and cosine integrals Si, Ci):
#
#   r_Delta = (3 m/(4 pi Delta rho_m))^(1/3)   (Delta = 200)
#   x       = k r_Delta/c                      (k times the scale radius)
#
# Calls halo.c u_nfw_c: a cached table in ln t of the smooth auxiliary
# functions f, g of Si, Ci (Ntable.halo_nfw_n nodes), built once and
# rebuilt only when Ntable changes.
# (C lines 372-393; header line 111: Fourier transform of the NFW density
# profile, normalized to 1 at k = 0)
# ---------------------------------------------------------------------------
def u_nfw_c_cpp(c: float, k: float, m: float, a: float) -> float:
    """Fourier transform u(k|m) of the truncated NFW profile, 1 at k = 0, from halo.c u_nfw_c.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::u_nfw_c_cpp (3ab49b0)

    Parameters:
      c - concentration r_Delta/r_s
      k - wavenumber in (c/H0)^-1
      m - halo mass in M_sun/h
      a - scale factor (unused by the NFW form; kept for the halo.c signature)

    Returns:
      u(k|m), dimensionless; equals 1 at k = 0
    """
    # The C call (C line 401).
    return halo.u_nfw_c(c, k, m, a)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# HOD INTEGRALS
#
# The halo occupation distribution (Zehavi et al. 2011 form) gives the
# mean number of galaxies of lens bin ni in a halo of mass M,
#
#   <N|M> = f_c N_c(M) + N_s(M)   (centrals + satellites)
#
# with the six parameters nuisance.hod[ni][0..5] = {lg M_min, sigma_lgM,
# lg M_1, lg M_0, alpha, f_c}. Each quantity below integrates a weight
# times <N|M> over the mass function dn/dlnM, from
# 10^(nuisance.hod[ni][0] - 2) to limits.halo_m[RANGE_MAX] in M_sun/h:
#
#   ngal  = int dlnM dn/dlnM <N|M>                 (number density)
#   bgal  = int dlnM dn/dlnM <N|M> b(M) / ngal     (mean galaxy bias)
#
# halo.c aborts on a bin whose lg M_min lies outside [10, 16]. The
# ngal/bgal tables build all bins at once, so table reads (ngal, bgal,
# p_gm, p_gg) need every lens bin set first.
# (C lines 404-427; header lines 115-121: HOD INTEGRALS (galaxies in lens
# bin ni))
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Galaxy number density of lens bin ni.
#
# Calls halo.c ngal: a cached table over (bin, a) on Ntable.N_a nodes in
# a across the whole lens redshift range, rebuilt when the cosmology,
# the HOD (nuisance.random_galaxy_bias) or the lens n(z) change; 0
# outside that range.
# (C lines 429-443; header line 123: galaxy number density (table))
# ---------------------------------------------------------------------------
def ngal_cpp(ni: int, a: float) -> float:
    """HOD number density of the galaxies of lens bin ni, from halo.c ngal, after the bin's check.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::ngal_cpp (3ab49b0)

    Parameters:
      ni - lens bin
      a  - scale factor

    Returns:
      ngal in (c/H0)^-3 (multiply by coverH0^-3 for (h/Mpc)^3)
    """
    # The bin's check, then the C call (C lines 449-450).
    check_lens_bin("ngal_cpp", ni)
    return halo.ngal(ni, a)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Number-weighted mean galaxy bias of lens bin ni (the bgal line of
# the banner above).
#
# Calls halo.c bgal: a cached (bin, a) table like ngal's, rebuilt on the
# same keys; 0 outside the lens redshift range.
# (C lines 458-471; header line 126: number-weighted mean galaxy bias
# (table))
# ---------------------------------------------------------------------------
def bgal_cpp(ni: int, a: float) -> float:
    """Mean galaxy bias of lens bin ni, from halo.c bgal, after the bin's check.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::bgal_cpp (3ab49b0)

    Parameters:
      ni - lens bin
      a  - scale factor

    Returns:
      bgal, dimensionless (order unity)
    """
    # The bin's check, then the C call (C lines 477-478).
    check_lens_bin("bgal_cpp", ni)
    return halo.bgal(ni, a)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# HALO-MODEL POWER SPECTRA
#
# Every spectrum is a 1-halo term (both points in the same halo) plus a
# 2-halo term (points in two different halos, correlated through the
# linear bias):
#
#   P_XY(k) = int dn u_X u_Y           (1-halo)
#           + I_X(k) I_Y(k) P(k)       (2-halo)
#
#   u_X = the profile of field X in one halo (matter, galaxies through
#         the HOD)
#   I_X = int dn b u_X, the bias-weighted mean profile, plus the HMx
#         term that stands in for the halos below limits.halo_m[RANGE_MIN]
#         (halo.c POWER SPECTRA banner)
#
# halo.c tabulates ln P on a uniform (a, ln k) grid - per lens bin,
# Ntable.halo_na_lens nodes over that bin's a-range times
# Ntable.N_k_nlin nodes over [limits.k_cH0[RANGE_MIN],
# limits.k_cH0[RANGE_MAX]] in k - and interpolates bilinearly. The
# first call pays the whole table build (a mass integral per node);
# later calls are lookups.
# (C lines 481-507; header lines 129-138: HALO-MODEL POWER SPECTRA (cached
# 2D tables in (a, ln k)). m = matter, g = galaxies. Scalar overloads
# return one value; array overloads batch over k at one a.)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Galaxy-matter power spectrum of lens bin ni at one (k, a):
#
#   P_gm = bgal Pdelta + (1-halo HOD integral)/ngal
#
# Calls halo.c p_gm: one table per lens bin over that bin's a-range
# [amin_lens(ni), amax_lens(ni)] (0 outside it), rebuilt when the
# cosmology, the HOD or the lens n(z) change.
# (C lines 509-525; header line 140)
# ---------------------------------------------------------------------------
def p_gm_cpp(k: float, a: float, ni: int) -> float:
    """Galaxy-matter power spectrum of lens bin ni at one (k, a), from halo.c p_gm, after the checks.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::p_gm_cpp (3ab49b0)

    Parameters:
      k  - wavenumber in (c/H0)^-1; k <= 0 aborts (spdlog::critical + exit)
      a  - scale factor
      ni - lens bin; outside [0, clustering_nbin) aborts

    Returns:
      P_gm(k, a) in (c/H0)^3
    """
    # The checks, then the C call (C lines 532-534).
    check_wavenumber("p_gm_cpp", k)
    check_lens_bin("p_gm_cpp", ni)
    return halo.p_gm(k, a, ni)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Galaxy-matter power spectrum of lens bin ni at many k, one a (serial
# loop over the scalar call).
# (C lines 540-552; header lines 142-146)
# ---------------------------------------------------------------------------
def p_gm_cpp_2(k: np.ndarray, a: float, ni: int) -> np.ndarray:
    """Galaxy-matter power spectrum of lens bin ni at many k, one a (a serial loop over halo.c p_gm).

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::p_gm_cpp (2) (3ab49b0)

    Parameters:
      k  - wavenumbers in (c/H0)^-1; an empty array or any k(i) <= 0 aborts
      a  - scale factor
      ni - lens bin; outside [0, clustering_nbin) aborts

    Returns:
      a column (1D array) of P_gm(k(i), a) in (c/H0)^3, same length and order as k
    """
    # The checks (C lines 559-560).
    check_wavenumbers("p_gm_cpp", k)
    check_lens_bin("p_gm_cpp", ni)

    # The serial loop over k (C lines 561-565).
    res = np.zeros(k.size)
    for i in range(k.size):
        res[i] = halo.p_gm(k[i], a, ni)
    return res


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Galaxy-galaxy power spectrum of lens bin ni at one (k, a):
#
#   P_gg = bgal^2 Pdelta + (1-halo HOD integral)/ngal^2
#
# Calls halo.c p_gg, tabulated like p_gm. Only the auto spectrum exists:
# halo.c aborts when ni != nj.
# (C lines 573-589; header line 150)
# ---------------------------------------------------------------------------
def p_gg_cpp(k: float, a: float, ni: int, nj: int) -> float:
    """Galaxy-galaxy power spectrum of lens bin ni at one (k, a), from halo.c p_gg, after the checks.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::p_gg_cpp (3ab49b0)

    Parameters:
      k  - wavenumber in (c/H0)^-1; k <= 0 aborts (spdlog::critical + exit)
      a  - scale factor
      ni - lens bin; outside [0, clustering_nbin) aborts
      nj - second lens bin; must equal ni

    Returns:
      P_gg(k, a) in (c/H0)^3
    """
    # The checks, then the C call (C lines 597-600).
    check_wavenumber("p_gg_cpp", k)
    check_lens_bin("p_gg_cpp", ni)
    check_lens_bin("p_gg_cpp", nj)
    return halo.p_gg(k, a, ni, nj)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Galaxy-galaxy power spectrum of lens bin ni at many k, one a (serial
# loop over the scalar call).
# (C lines 606-619; header lines 152-157)
# ---------------------------------------------------------------------------
def p_gg_cpp_2(k: np.ndarray, a: float, ni: int, nj: int) -> np.ndarray:
    """Galaxy-galaxy power spectrum of lens bin ni at many k, one a (a serial loop over halo.c p_gg).

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::p_gg_cpp (2) (3ab49b0)

    Parameters:
      k  - wavenumbers in (c/H0)^-1; an empty array or any k(i) <= 0 aborts
      a  - scale factor
      ni - lens bin; outside [0, clustering_nbin) aborts
      nj - second lens bin; must equal ni

    Returns:
      a column (1D array) of P_gg(k(i), a) in (c/H0)^3, same length and order as k
    """
    # The checks (C lines 627-629).
    check_wavenumbers("p_gg_cpp", k)
    check_lens_bin("p_gg_cpp", ni)
    check_lens_bin("p_gg_cpp", nj)

    # The serial loop over k (C lines 630-634).
    res = np.zeros(k.size)
    for i in range(k.size):
        res[i] = halo.p_gg(k[i], a, ni, nj)
    return res


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# HALO-MODEL INPUTS FROM cosmo3D.c
#
# The halo model is built on top of these; the unit tests compare the
# halo-model spectra against them on large scales, where the 2-halo
# term must reduce to them.
# (C lines 637-647; header lines 159-166: HALO-MODEL INPUTS FROM cosmo3D.c
# (the reference values of the unit tests' large-scale limits))
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Linear growth factor D(a), normalized to D(1) = 1.
#
# Calls cosmo3D.c growfac (interpolated from the growth table the
# likelihood hands over through set_cosmology).
# (C lines 649-660; header line 168: linear growth factor D(a), D(1) = 1)
# ---------------------------------------------------------------------------
def growfac_cpp(a: float) -> float:
    """Linear growth factor D(a), D(1) = 1, from cosmo3D.c growfac.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::growfac_cpp (3ab49b0)

    Parameters:
      a - scale factor

    Returns:
      D(a), dimensionless
    """
    # The C call (C line 665).
    return cosmo3D.growfac(a)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Linear matter power spectrum at one (k, a).
#
# Calls cosmo3D.c p_lin (interpolated from the linear P(k, z) table the
# likelihood hands over).
# (C lines 671-683; header line 171: linear matter power spectrum)
# ---------------------------------------------------------------------------
def p_lin_cpp(k: float, a: float) -> float:
    """Linear matter power spectrum at one (k, a), from cosmo3D.c p_lin, after the check of k.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::p_lin_cpp (3ab49b0)

    Parameters:
      k - wavenumber in (c/H0)^-1; k <= 0 aborts (spdlog::critical + exit)
      a - scale factor

    Returns:
      P_lin(k, a) in (c/H0)^3
    """
    # The check, then the C call (C lines 689-690).
    check_wavenumber("p_lin_cpp", k)
    return cosmo3D.p_lin(k, a)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Matter power spectrum of the run mode at one (k, a): nonlinear
# (Halofit or emulator table) unless the run mode is linear.
#
# Calls cosmo3D.c Pdelta.
# (C lines 696-708; header line 174: nonlinear matter power spectrum (the
# 2-halo term of p_gm/p_gg uses it))
# ---------------------------------------------------------------------------
def Pdelta_cpp(k: float, a: float) -> float:
    """Matter power spectrum of the run mode at one (k, a), from cosmo3D.c Pdelta, after the check of k.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::Pdelta_cpp (3ab49b0)

    Parameters:
      k - wavenumber in (c/H0)^-1; k <= 0 aborts (spdlog::critical + exit)
      a - scale factor

    Returns:
      P(k, a) in (c/H0)^3
    """
    # The check, then the C call (C lines 714-715).
    check_wavenumber("Pdelta_cpp", k)
    return cosmo3D.Pdelta(k, a)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# HOD PARAMETER SETTERS
#
# halo.c reads its galaxy parameters from the nuisance struct, and its
# tables remember which parameters they were built with through a cache
# key:
#
#   nuisance.random_galaxy_bias -> ngal, bgal, p_gm, p_gg tables
#
# A setter that changes a parameter must therefore draw a new key
# (RandomNumber, generic_interface.hpp), or the next call would return
# a table built for the old values.
# (C lines 718-734; header lines 177-183)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Load halo.c's built-in HOD for lens bin ni: the Coupon et al. 2012
# fits for all galaxies with M_g - 5 log h < -21.8 (1107.0616 Table
# B.1) that halo.c set_HOD hard-codes for bins 0-4, one redshift slice
# of width 0.2 each from z = 0.2 to 1.2. set_HOD also sets the galaxy
# concentration factor nuisance.gc[ni] = 1 and stores the resulting
# mean galaxy bias in nuisance.gb[0][ni].
#
# Cache invalidation:
# draws a new nuisance.random_galaxy_bias before calling set_HOD.
# set_HOD integrates the HOD directly (no table reads), but it writes
# nuisance.hod, gc and gb, so the fresh key makes every HOD-keyed
# table rebuild on its next read and the galaxy-bias caches of
# cosmo2D.c see a changed key too.
# (C lines 736-757; header line 185: halo.c's built-in HOD table (Coupon
# et al. 2012) for lens bin ni)
# ---------------------------------------------------------------------------
def set_HOD_cpp(ni: int) -> None:
    """Load halo.c's built-in HOD (Coupon et al. 2012) for lens bin ni, drawing a new
    nuisance.random_galaxy_bias first.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::set_HOD_cpp (3ab49b0)

    Parameters:
      ni - lens bin; outside [0, clustering_nbin) aborts (halo.c itself has values for bins 0-4 only)

    Returns:
      nothing
    """
    # The bin's check, a new cache key, then the C call (C lines 762-764).
    check_lens_bin("set_HOD_cpp", ni)
    structs.nuisance.random_galaxy_bias = generic_interface.RandomNumber.get_instance().get()
    halo.set_HOD(ni)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Set the HOD of lens bin ni from explicit values (unit tests and
# notebooks use this instead of set_HOD's built-in table):
#
#   hod(0) = lg M_min    (M_sun/h; centrals switch on around M_min)
#   hod(1) = sigma_lgM   (width of that switch)
#   hod(2) = lg M_1      (mass scale of the satellite power law)
#   hod(3) = lg M_0      (satellite cutoff mass)
#   hod(4) = alpha       (satellite power-law slope)
#   hod(5) = f_c         (central fraction; 0 is read as 1)
#   gc     = f_g         (galaxy concentration = f_g x halo
#                         concentration)
#
# written into nuisance.hod[ni][0..5] and nuisance.gc[ni].
#
# Cache invalidation:
# draws a new nuisance.random_galaxy_bias when any value changed (fdiff);
# unchanged input leaves the key alone.
# (C lines 770-797; header line 188: HOD parameters and galaxy
# concentration factor of lens bin ni)
# ---------------------------------------------------------------------------
def set_nuisance_hod_cpp(ni: int, hod: np.ndarray, gc: float) -> None:
    """Write the six HOD parameters of lens bin ni into nuisance.hod[ni] and its galaxy concentration factor into
    nuisance.gc[ni], drawing a new nuisance.random_galaxy_bias if a value changed.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::set_nuisance_hod_cpp (3ab49b0)

    Parameters:
      ni  - lens bin; outside [0, clustering_nbin) aborts
      hod - the six HOD parameters {lgMmin, sigma_lgM, lgM1, lgM0, alpha, f_c}; any other length or a NaN entry
            aborts (spdlog::critical + exit)
      gc  - galaxy concentration factor f_g

    Returns:
      nothing
    """
    # The bin and the array's size (C lines 805-810).
    check_lens_bin("set_nuisance_hod_cpp", ni)
    if 6 != hod.size:
        log.spdlog_critical("{}: hod array size = {} (!= 6)",
                            "set_nuisance_hod_cpp", hod.size)
        raise SystemExit(1)

    # The six parameters, each checked for NaN and written if it changed (C lines 811-822).
    cache_update = 0
    for j in range(6):
        if math.isnan(hod[j]):
            log.spdlog_critical("{}: NaN found on index {}",
                                "set_nuisance_hod_cpp", j)
            raise SystemExit(1)
        if basics.fdiff(structs.nuisance.hod[ni, j], hod[j]):
            cache_update = 1
            structs.nuisance.hod[ni, j] = hod[j]

    # The concentration factor, the same way (C lines 823-830).
    if math.isnan(gc):
        log.spdlog_critical("{}: gc is NaN", "set_nuisance_hod_cpp")
        raise SystemExit(1)
    if basics.fdiff(structs.nuisance.gc[ni], gc):
        cache_update = 1
        structs.nuisance.gc[ni] = gc

    # A new cache key only on a change (C lines 831-833).
    if 1 == cache_update:
        structs.nuisance.random_galaxy_bias = generic_interface.RandomNumber.get_instance().get()


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# HALO-MODEL INTRINSIC ALIGNMENT (Fortuna et al. 2021, 2003.02700)
#
# One IA population, the shape (source) sample. Red central galaxies
# align with the large-scale tidal field (the NLA 2-halo term, built in
# cosmo2D.c), and satellite galaxies point radially at the center of
# their host halo (the 1-halo term, tabulated in halo.c):
#
#   P_dI^1h(k, a) = a_1h(a)   f_1h(k) S_dI(k, a)     (signed with a_1h)
#   P_II^1h(k, a) = a_1h(a)^2 f_1h(k) S_II(k, a)     (>= 0)
#
#   a_1h(a) = a_1h [(1 + z)/(1 + z_pivot)]^eta_1h    (nuisance.ia_halo)
#   f_1h(k) = 1 - exp[-(k/k_1h)^2],   k_1h = 4 h/Mpc
#   f_2h(k) = exp[-(k/k_2h)^2],       k_2h = 6 h/Mpc
#
# S_dI, S_II are the halo-mass integrals of the satellite alignment
# (halo.c HALO-MODEL INTRINSIC ALIGNMENT banner). The red-central
# fraction f_rc(a) weights the NLA 2-halo term, and f_2h switches that
# term off above k_2h.
#
# Sign convention: the C_l cores of cosmo2D.c subtract the dI spectrum,
#
#   P_dI^phys = -[f_rc C_1 P_delta f_2h + P_dI^1h]
#
# (C_1 the NLA amplitude, > 0 for A_IA > 0), so radial alignment,
# a_1h > 0, returns a positive ia_p1h_dI and gives a negative physical
# dI correlation - the same sense as A_IA > 0.
#
# halo.c tabulates ln S_dI and ln S_II on a uniform (a, ln k) grid -
# Ntable.halo_ia_na x Ntable.N_k_nlin nodes over the source a range
# [min_i amin_source(i), max_i amax_source(i)] x [limits.k_cH0[RANGE_MIN],
# limits.k_cH0[RANGE_MAX]] - and f_rc on the same a nodes. The readers return
# 0 outside the source a range. The tables are refilled when the
# cosmology, Ntable, the IA parameters (nuisance.random_ia_halo), the
# source n(z) or the source photo-z shifts change; the first call pays
# the build (a mass integral per node), later calls are lookups.
# (C lines 836-876; header lines 195-207: HALO-MODEL INTRINSIC ALIGNMENT
# (Fortuna et al. 2021; cached tables over the source a range, 0 outside
# it). ia_p1h_dI is signed with a_1h: the C_l cores of cosmo2D.c subtract
# it, P_dI^phys = -[f_rc C_1 P_delta f_2h + P_dI^1h]. Scalar overloads
# return one value; array overloads batch over k at one a. The IA wrappers
# abort for a outside (0, 1).)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Red-central fraction of the IA (source) sample,
#
#   f_rc(a) = int dlnM dn/dlnM f_c N_c(M) f_red,cen(M) / n_g(a)
#
# (F21's f_cen^red, the weight of the NLA 2-halo term).
#
# Calls halo.c ia_f_red_central: a cached table on Ntable.halo_ia_na
# nodes in a over the source range, read by linear interpolation.
# (C lines 878-893; header line 209: red-central fraction f_rc(a) of the
# IA (source) sample (table in a))
# ---------------------------------------------------------------------------
def ia_f_red_central_cpp(a: float) -> float:
    """Red-central fraction f_rc(a) of the IA (source) sample, from halo.c ia_f_red_central, after the check of a.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::ia_f_red_central_cpp (3ab49b0)

    Parameters:
      a - scale factor; outside (0, 1) aborts (spdlog::critical + exit)

    Returns:
      f_rc(a), dimensionless, in [0, 1]; 0 outside the source a range
    """
    # The check, then the C call (C lines 898-899).
    check_scale_factor("ia_f_red_central_cpp", a)
    return halo.ia_f_red_central(a)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Window of the NLA 2-halo term (F21 App. B, Eq. B1),
#
#   f_2h(k) = exp[-(k/k_2h)^2],   k_2h = 6 h/Mpc x coverH0
#
# Calls halo.c ia_window_2h. A closed form, no table.
# (C lines 907-919; header line 214: f_2h(k) = exp[-(k/k_2h)^2], the
# window of the NLA 2-halo term)
# ---------------------------------------------------------------------------
def ia_window_2h_cpp(k: float) -> float:
    """Window f_2h(k) of the NLA 2-halo term, from halo.c ia_window_2h, after the check of k.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::ia_window_2h_cpp (3ab49b0)

    Parameters:
      k - wavenumber in (c/H0)^-1; k <= 0 aborts (spdlog::critical + exit)

    Returns:
      f_2h(k), dimensionless, in (0, 1]
    """
    # The check, then the C call (C lines 924-925).
    check_wavenumber("ia_window_2h_cpp", k)
    return halo.ia_window_2h(k)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Window of the NLA 2-halo term at many k (serial loop over the scalar
# call).
# (C lines 931-940; header line 217)
# ---------------------------------------------------------------------------
def ia_window_2h_cpp_2(k: np.ndarray) -> np.ndarray:
    """Window f_2h of the NLA 2-halo term at many k (a serial loop over halo.c ia_window_2h).

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::ia_window_2h_cpp (2) (3ab49b0)

    Parameters:
      k - wavenumbers in (c/H0)^-1; an empty array or any k(i) <= 0 aborts

    Returns:
      a column (1D array) of f_2h(k(i)), dimensionless, same length and order as k
    """
    # The check (C line 945).
    check_wavenumbers("ia_window_2h_cpp", k)

    # The serial loop over k (C lines 946-950).
    res = np.zeros(k.size)
    for i in range(k.size):
        res[i] = halo.ia_window_2h(k[i])
    return res


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Satellite (1-halo) part of the matter-intrinsic spectrum at one (k, a)
# (F21 Eq. 17):
#
#   P_dI^1h = a_1h(a) f_1h(k) S_dI(k, a)
#
# Signed with a_1h: the C_l cores of cosmo2D.c subtract it (section
# banner), so a_1h > 0 returns a positive value.
#
# Calls halo.c ia_p1h_dI: ln S_dI read bilinearly in (a, ln k) from the
# cached table and exponentiated (ln S_dI continued with unit slope
# outside [ln k_min, ln k_max]).
# (C lines 958-978; header line 221: P_dI^1h = a_1h(a) f_1h(k) S_dI(k, a),
# signed with a_1h)
# ---------------------------------------------------------------------------
def ia_p1h_dI_cpp(k: float, a: float) -> float:
    """Satellite (1-halo) matter-intrinsic spectrum at one (k, a), from halo.c ia_p1h_dI, after the checks.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::ia_p1h_dI_cpp (3ab49b0)

    Parameters:
      k - wavenumber in (c/H0)^-1; k <= 0 aborts (spdlog::critical + exit)
      a - scale factor; outside (0, 1) aborts

    Returns:
      P_dI^1h(k, a) in (c/H0)^3, signed; 0 outside the source a range or for a_1h = 0
    """
    # The checks, then the C call (C lines 984-986).
    check_wavenumber("ia_p1h_dI_cpp", k)
    check_scale_factor("ia_p1h_dI_cpp", a)
    return halo.ia_p1h_dI(k, a)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Satellite (1-halo) part of the matter-intrinsic spectrum at many k,
# one a (serial loop over the scalar call; signed with a_1h, as above).
# (C lines 992-1002; header line 224)
# ---------------------------------------------------------------------------
def ia_p1h_dI_cpp_2(k: np.ndarray, a: float) -> np.ndarray:
    """Satellite (1-halo) matter-intrinsic spectrum at many k, one a (a serial loop over halo.c ia_p1h_dI).

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::ia_p1h_dI_cpp (2) (3ab49b0)

    Parameters:
      k - wavenumbers in (c/H0)^-1; an empty array or any k(i) <= 0 aborts
      a - scale factor; outside (0, 1) aborts

    Returns:
      a column (1D array) of P_dI^1h(k(i), a) in (c/H0)^3, same length and order as k
    """
    # The checks (C lines 1008-1009).
    check_wavenumbers("ia_p1h_dI_cpp", k)
    check_scale_factor("ia_p1h_dI_cpp", a)

    # The serial loop over k (C lines 1010-1014).
    res = np.zeros(k.size)
    for i in range(k.size):
        res[i] = halo.ia_p1h_dI(k[i], a)
    return res


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Satellite (1-halo) part of the intrinsic-intrinsic E-mode spectrum at
# one (k, a) (F21 Eq. 18):
#
#   P_II^1h = a_1h(a)^2 f_1h(k) S_II(k, a)
#
# The B mode of radial alignment vanishes by symmetry (a radial pattern
# has no 45-degree component); F21 sec. 4.1 likewise keeps only the II
# and dI satellite terms.
#
# Calls halo.c ia_p1h_II: ln S_II read bilinearly in (a, ln k) from the
# cached table and exponentiated (ln S_II continued with unit slope
# outside [ln k_min, ln k_max]).
# (C lines 1022-1043; header line 228: P_II^1h = a_1h(a)^2 f_1h(k)
# S_II(k, a), >= 0)
# ---------------------------------------------------------------------------
def ia_p1h_II_cpp(k: float, a: float) -> float:
    """Satellite (1-halo) intrinsic-intrinsic E-mode spectrum at one (k, a), from halo.c ia_p1h_II, after the
    checks.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::ia_p1h_II_cpp (3ab49b0)

    Parameters:
      k - wavenumber in (c/H0)^-1; k <= 0 aborts (spdlog::critical + exit)
      a - scale factor; outside (0, 1) aborts

    Returns:
      P_II^1h(k, a) in (c/H0)^3, >= 0; 0 outside the source a range or for a_1h = 0
    """
    # The checks, then the C call (C lines 1049-1051).
    check_wavenumber("ia_p1h_II_cpp", k)
    check_scale_factor("ia_p1h_II_cpp", a)
    return halo.ia_p1h_II(k, a)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Satellite (1-halo) part of the intrinsic-intrinsic spectrum at many k,
# one a (serial loop over the scalar call).
# (C lines 1057-1067; header line 231)
# ---------------------------------------------------------------------------
def ia_p1h_II_cpp_2(k: np.ndarray, a: float) -> np.ndarray:
    """Satellite (1-halo) intrinsic-intrinsic spectrum at many k, one a (a serial loop over halo.c ia_p1h_II).

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::ia_p1h_II_cpp (2) (3ab49b0)

    Parameters:
      k - wavenumbers in (c/H0)^-1; an empty array or any k(i) <= 0 aborts
      a - scale factor; outside (0, 1) aborts

    Returns:
      a column (1D array) of P_II^1h(k(i), a) in (c/H0)^3, same length and order as k
    """
    # The checks (C lines 1073-1074).
    check_wavenumbers("ia_p1h_II_cpp", k)
    check_scale_factor("ia_p1h_II_cpp", a)

    # The serial loop over k (C lines 1075-1079).
    res = np.zeros(k.size)
    for i in range(k.size):
        res[i] = halo.ia_p1h_II(k[i], a)
    return res


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Set the halo-model intrinsic-alignment parameters (Fortuna et al.
# 2021; halo.c's IA tables, cosmo2D.c's include_halo_IA mode):
#
#   ia_halo(0) = a_1h     satellite radial alignment amplitude; |a_1h|
#                         must stay below 0.3 (the profile saturates
#                         at the 0.3 cap there - F21 Eq. 20)
#   ia_halo(1) = eta_1h   a_1h (1+z)^eta_1h/(1+z_pivot)^eta_1h
#   ia_halo(2) = z_pivot
#   ia_red(0..3)          red fractions of centrals and satellites,
#                         sigmoids in log10 M: lg M_c,cen, width_cen,
#                         lg M_c,sat, width_sat
#   ia_hod(0..5)          HOD of the IA (source) population, {lg M_min,
#                         sigma_lgM, lg M_1, lg M_0, alpha, f_c}
#
# Cache invalidation:
# draws new nuisance.random_ia_halo (the halo IA tables) and
# nuisance.random_ia (every IA consumer downstream) when any value
# changed (fdiff); unchanged input leaves both keys alone.
# (C lines 1087-1114; header lines 233-234: halo-model IA parameters:
# a_1h, eta_1h, z_pivot; red-fraction sigmoids; IA-population HOD
# (halo_wrapper.cpp header))
# ---------------------------------------------------------------------------
def set_nuisance_ia_halo_cpp(ia_halo: np.ndarray, ia_red: np.ndarray, ia_hod: np.ndarray) -> None:
    """Write the halo-model IA parameters into nuisance.ia_halo, nuisance.ia_red, and nuisance.ia_hod, drawing new
    nuisance.random_ia_halo and nuisance.random_ia if a value changed.

    Translates: cosmolike/halo_wrapper.cpp#cosmolike_interface::set_nuisance_ia_halo_cpp (3ab49b0)

    Parameters:
      ia_halo - a_1h, eta_1h, z_pivot
      ia_red  - the four red-fraction sigmoid parameters
      ia_hod  - the six IA-population HOD parameters
      Wrong sizes, NaN entries, |a_1h| >= 0.3 or a red-fraction width <= 0 abort (spdlog::critical + exit).

    Returns:
      nothing
    """
    # The function's name, a local constant (C line 1121).
    fname = "set_nuisance_ia_halo_cpp"

    # --- 1. SIZES AND VALUES ---

    # The sizes (C lines 1125-1130).
    if ia_halo.size != 3 or ia_red.size != 4 or ia_hod.size != 6:
        log.spdlog_critical("{}: sizes (ia_halo, ia_red, ia_hod) = ({}, {}, {}); "
                            "expected (3, 4, 6)", fname, ia_halo.size,
                            ia_red.size, ia_hod.size)
        raise SystemExit(1)

    # The red-fraction widths, > 0 written so that a NaN fails (C lines 1131-1135).
    if not (ia_red[1] > 0) or not (ia_red[3] > 0):
        log.spdlog_critical("{}: red-fraction widths ({}, {}) must be > 0",
                            fname, ia_red[1], ia_red[3])
        raise SystemExit(1)

    # |a_1h| < 0.3, written so that a NaN fails (C lines 1136-1140).
    if not (math.fabs(ia_halo[0]) < 0.3):
        log.spdlog_critical("{}: |a_1h| = {} must be < 0.3 (the alignment "
                            "profile saturates at the cap)", fname, ia_halo[0])
        raise SystemExit(1)

    # --- 2. WRITE, NOTING ANY CHANGE ---

    # The C++ lambda `write`, which captures cache_update by reference (nonlocal) and writes through
    # the pointer dst (an array, changed in place) (C lines 1144-1156).
    cache_update = 0

    def write(v: np.ndarray, dst: np.ndarray) -> None:
        nonlocal cache_update
        for j in range(int(v.size)):
            if math.isnan(v[j]):
                log.spdlog_critical("{}: NaN found on index {}", fname, j)
                raise SystemExit(1)
            if basics.fdiff(dst[j], v[j]):
                cache_update = 1
                dst[j] = v[j]

    # The three arrays (C lines 1157-1159).
    write(ia_halo, structs.nuisance.ia_halo)
    write(ia_red, structs.nuisance.ia_red)
    write(ia_hod, structs.nuisance.ia_hod)

    # the halo IA tables key on random_ia_halo; every IA consumer
    # downstream (C_ss, C_gs, xi_pm, gamma_t) keys on random_ia
    # (C lines 1161-1166).
    if 1 == cache_update:
        structs.nuisance.random_ia_halo = generic_interface.RandomNumber.get_instance().get()
        structs.nuisance.random_ia = generic_interface.RandomNumber.get_instance().get()
