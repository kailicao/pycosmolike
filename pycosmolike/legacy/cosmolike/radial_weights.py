"""The radial weight functions (line-of-sight kernels) of the Limber integrals: lensing, galaxies, magnification, RSD,
CMB lensing, and Compton-y.

Translates cosmolike/radial_weights.h and cosmolike/radial_weights.c (cocoa-cosmolike-core 3ab49b0). The header
declares every function here except W2_kappa; its two commented-out cluster kernels (radial_weights.h lines 29-30),
W_mag_cluster and W_cluster, have no Python.
"""

import math

from pycosmolike.legacy.cosmolike import structs
from pycosmolike.legacy.cosmolike import cosmo3D
from pycosmolike.legacy.cosmolike import redshift_spline
from pycosmolike.legacy import accel, log


# ---------------------------------------------------------------------------
# Lensing convergence projection kernel for source tomographic bin nz.
#
#   W_kappa(a, nz) = 1.5 * Omega_m * (H0/c)^2 * fK(chi(a))/a * g_tomo(a, nz)
#
# where g_tomo is the cumulative lensing efficiency of the source n(z)
# (see redshift_spline.c). Distances are in c/H0 units, so (H0/c)^2 = 1
# and the code prefactor reduces to 1.5*Omega_m.
# ---------------------------------------------------------------------------
def W_kappa(a: float, fK: float, nz: int) -> float:
    """The convergence kernel of source bin nz, 1.5 Omega_m fK/a g_tomo(a, nz) (Krause & Eifler 2017, Eq. 7).

    Translates: cosmolike/radial_weights.c#W_kappa (3ab49b0)

    a: scale factor, 0 < a < 1; fK: f_K(chi(a)) in c/H0 units; nz: source bin (0 .. shear_nbin-1).
    Returns the convergence kernel value at (a, nz).
    """
    # Range checks (C lines 34-41).
    if not (a > 0) or not (a < 1):
        log.log_fatal("a>0 and a<1 not true")
        raise SystemExit(1)
    if nz < 0 or nz > structs.redshift.shear_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", nz)
        raise SystemExit(1)

    # The kernel (C line 42).
    return (1.5*structs.cosmology.Omega_m*fK/a) * redshift_spline.g_tomo(a, nz)


# ---------------------------------------------------------------------------
# Squared-efficiency convergence kernel for source tomographic bin nz.
#
#   W2_kappa(a, nz) = (1.5 * Omega_m * fK(chi(a))/a)^2 * g2_tomo(a, nz)
#
# g2_tomo is the integral of the squared lensing efficiency over the
# source n(z), not the square of the integral, so W2_kappa differs from
# W_kappa^2: both of its lensing factors belong to the same source
# galaxy (see g2_tomo in redshift_spline.c). Nothing in this library
# calls W2_kappa, and radial_weights.h does not declare it. Distances in
# c/H0 units.
# ---------------------------------------------------------------------------
def W2_kappa(a: float, fK: float, nz: int) -> float:
    """The squared-efficiency convergence kernel of source bin nz, (1.5 Omega_m fK/a)^2 g2_tomo(a, nz) (no caller).

    Translates: cosmolike/radial_weights.c#W2_kappa (3ab49b0)

    a: scale factor, 0 < a < 1; fK: f_K(chi(a)) in c/H0 units; nz: source bin (0 .. shear_nbin-1).
    Returns the squared-kernel weight at (a, nz).
    """
    # Range checks (C lines 67-74).
    if not (a > 0) or not (a < 1):
        log.log_fatal("a>0 and a<1 not true")
        raise SystemExit(1)
    if nz < 0 or nz > structs.redshift.shear_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", nz)
        raise SystemExit(1)

    # The kernel (C lines 75-76).
    tmp = (1.5*structs.cosmology.Omega_m*fK/a)
    return tmp*tmp*redshift_spline.g2_tomo(a, nz)


# ---------------------------------------------------------------------------
# Magnification convergence kernel for lens tomographic bin nz.
#
#   W_mag(a, nz) = 1.5 * Omega_m * fK(chi(a))/a * g_lens(a, nz)
#
# Same convergence prefactor as W_kappa, with the lensing efficiency
# g_lens integrated over the lens-sample n(z): the magnified galaxies are
# the lenses of bin nz. The magnification bias amplitude (gbmag) is
# applied by the callers, not here. Distances in c/H0 units.
# ---------------------------------------------------------------------------
def W_mag(a: float, fK: float, nz: int) -> float:
    """The magnification kernel of lens bin nz, 1.5 Omega_m fK/a g_lens(a, nz); the callers apply bmag.

    Translates: cosmolike/radial_weights.c#W_mag (3ab49b0)

    a: scale factor, 0 < a < 1; fK: f_K(chi(a)) in c/H0 units; nz: lens bin (0 .. clustering_nbin-1).
    Returns the magnification kernel value at (a, nz).
    """
    # Range checks (C lines 99-106).
    if not (a > 0) or not (a < 1):
        log.log_fatal("a>0 and a<1 not true")
        raise SystemExit(1)
    if nz < 0 or nz > structs.redshift.clustering_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", nz)
        raise SystemExit(1)

    # The kernel (C line 107).
    return (1.5 * structs.cosmology.Omega_m * fK / a) * redshift_spline.g_lens(a, nz)


# ---------------------------------------------------------------------------
# Radial galaxy density kernel for lens tomographic bin ni.
#
#   W_gal(a, ni) = n_i(z(a)) * dz/dchi = nz_lens_photoz(1/a - 1, ni) * H/H0
#
# The hoverh0 factor converts the normalized redshift distribution into a
# distribution in comoving distance (chi in c/H0 units gives dz/dchi =
# H(z)/H0). Galaxy bias is applied by the callers, not here.
# ---------------------------------------------------------------------------
def W_gal(a: float, ni: int, hoverh0: float) -> float:
    """The lens bin's density per unit comoving distance, nz_lens_photoz(1/a - 1, ni) H/H0.

    Translates: cosmolike/radial_weights.c#W_gal (3ab49b0)

    a: scale factor, 0 < a < 1; ni: lens bin (0 .. clustering_nbin-1); hoverh0: H(a)/H0, supplied by the caller.
    Returns n_i(chi(a)), the lens density per unit comoving distance.
    """
    # Range checks (C lines 128-133).
    if not (a > 0) or not (a < 1):
        log.log_fatal("a>0 and a<1 not true"); raise SystemExit(1)
    if ni < 0 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni); raise SystemExit(1)

    # The kernel (C lines 134-135).
    z = 1. / a - 1
    return redshift_spline.nz_lens_photoz(z, ni) * hoverh0


# ---------------------------------------------------------------------------
# Radial galaxy density kernel for source tomographic bin ni.
#
#   W_source(a, ni) = n_i(z(a)) * dz/dchi
#                   = nz_source_photoz(1/a - 1, ni) * H/H0
#
# Same construction as W_gal with the source photo-z distribution; it
# enters the intrinsic alignment and source-clustering terms.
# ---------------------------------------------------------------------------
def W_source(a: float, ni: int, hoverh0: float) -> float:
    """The source bin's density per unit comoving distance, nz_source_photoz(1/a - 1, ni) H/H0 (for IA terms).

    Translates: cosmolike/radial_weights.c#W_source (3ab49b0)

    a: scale factor, 0 < a < 1; ni: source bin (0 .. shear_nbin-1); hoverh0: H(a)/H0, supplied by the caller.
    Returns n_i(chi(a)), the source density per unit comoving distance.
    """
    # Range checks (C lines 157-162).
    if not (a > 0) or not (a < 1):
        log.log_fatal("a>0 and a<1 not true"); raise SystemExit(1)
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni); raise SystemExit(1)

    # The kernel (C lines 163-164).
    z = 1.0 / a - 1.0
    return redshift_spline.nz_source_photoz(z, ni) * hoverh0


# ---------------------------------------------------------------------------
# Logarithmic growth rate at scale factor a.
#
#   f_rsd(a) = f_growth(z = 1/a - 1) = dln D / dln a
#
# Thin wrapper converting a to redshift for the RSD kernel below.
# ---------------------------------------------------------------------------
def f_rsd(a: float) -> float:
    """The growth rate f = dln D/dln a at z = 1/a - 1.

    Translates: cosmolike/radial_weights.c#f_rsd (3ab49b0)

    a: scale factor, 0 < a < 1. Returns the linear growth rate f(z(a)) (dimensionless).
    """
    # Range check (C lines 182-184).
    if not (a > 0) or not (a < 1):
        log.log_fatal("a>0 and a<1 not true"); raise SystemExit(1)

    # The growth rate (C lines 185-186).
    z = 1.0 / a - 1.0
    return cosmo3D.f_growth(z)


# ---------------------------------------------------------------------------
# Linear redshift-space distortion kernel for lens tomographic bin ni.
#
# Limber RSD correction to the galaxy density kernel, combining the
# growth-weighted density f * n_i * H/H0 at two line-of-sight points:
#
#   W_RSD = (1 + 8*l)/(2*l + 1)^2 * n_i(z(a0)) * (H/H0)(a0) * f_rsd(a0)
#         - 4/(2*l + 3) * sqrt((2*l + 1)/(2*l + 3))
#              * n_i(z(a1)) * (H/H0)(a1) * f_rsd(a1)
#
# with n_i = nz_lens_photoz. The Limber callers pass l = ell + 0.5 (a
# half-integer) and the scale factors of the two Bessel-peak points,
# a0 = a(chi) at chi = l/k and a1 = a(chi') at chi' = (l + 1)/k.
# ---------------------------------------------------------------------------
def W_RSD(l: float, a0: float, a1: float, ni: int) -> float:
    """The Limber RSD kernel of lens bin ni (Fang et al. 2020a, Eq. 4.4), from two line-of-sight points.

    Translates: cosmolike/radial_weights.c#W_RSD (3ab49b0)

    l: multipole argument of the RSD prefactors (callers pass ell + 0.5); a0, a1: scale factors of the two evaluation
    points, each in (0, 1); ni: lens bin (0 .. clustering_nbin-1). Returns the RSD kernel value.
    """
    # Range checks (C lines 214-222).
    if not (a0 > 0) or not (a0 < 1):
        log.log_fatal("a>0 and a<1 not true"); raise SystemExit(1)
    if not (a1 > 0) or not (a1 < 1):
        log.log_fatal("a>0 and a<1 not true"); raise SystemExit(1)
    if ni < 0 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni); raise SystemExit(1)

    # The two terms (C lines 223-229).
    # `cosmolike/radial_weights.c`, suspected bug 1: the prefactors take l = ell + 1/2, where Fang et al.
    # (2020a, Eq. 4.4) take the integer ell.
    w = (1 + 8. * l) / ((2. * l + 1.) * (2. * l + 1.)) * \
        redshift_spline.nz_lens_photoz(1. / a0 - 1., ni) * cosmo3D.hoverh0(a0) * f_rsd(a0)

    w -= 4. / (2 * l + 3.) * math.sqrt((2 * l + 1.) / (2 * l + 3.)) * \
        redshift_spline.nz_lens_photoz(1./a1 - 1., ni) * cosmo3D.hoverh0(a1) * f_rsd(a1)

    return w


@accel.njit_inline
def _W_RSD_nb(l, a0, a1, ni, nz_args, chi_args, g_args):
    """Twin of W_RSD for the Numba kernels (accel.py), in its operations (with f_rsd, nz_lens_photoz, and hoverh0
    through their twins); the range checks are the caller's (a0, a1 in (0, 1), ni a lens bin).

    Parameters: l, a0, a1, ni: as W_RSD's; nz_args, chi_args, g_args: the tuples of
        redshift_spline.nz_lens_photoz_args, cosmo3D.chi_args, and cosmo3D.f_growth_args. Returns: the kernel.
    """
    f0 = cosmo3D._f_growth_nb(1.0 / a0 - 1.0, g_args)
    f1 = cosmo3D._f_growth_nb(1.0 / a1 - 1.0, g_args)
    n0 = redshift_spline._nz_lens_photoz_nb(1. / a0 - 1., ni, nz_args)
    n1 = redshift_spline._nz_lens_photoz_nb(1. / a1 - 1., ni, nz_args)
    h0 = cosmo3D._hoverh0_nb(a0, chi_args)
    h1 = cosmo3D._hoverh0_nb(a1, chi_args)
    w = (1 + 8. * l) / ((2. * l + 1.) * (2. * l + 1.)) * n0 * h0 * f0

    w -= 4. / (2 * l + 3.) * math.sqrt((2 * l + 1.) / (2 * l + 3.)) * n1 * h1 * f1

    return w


@accel.njit_inline
def _W_RSD_point_nb(a, ni, nz_args, chi_args, g_args):
    """One evaluation point of _W_RSD_nb (W_RSD's twin): n_i(z(a)), H(a)/H0, and f_rsd(a), each through its twin as
    _W_RSD_nb reads them; with _W_RSD_combine_nb, the same value as _W_RSD_nb. Parameters: a in (0, 1), ni; the
    twins' arguments, as _W_RSD_nb's. Returns: (n, hoverh0, f)."""
    f = cosmo3D._f_growth_nb(1.0 / a - 1.0, g_args)
    n = redshift_spline._nz_lens_photoz_nb(1. / a - 1., ni, nz_args)
    h = cosmo3D._hoverh0_nb(a, chi_args)
    return n, h, f


@accel.njit_inline
def _W_RSD_combine_nb(l, n0, h0, f0, n1, h1, f1):
    """W_RSD's two terms from the values of _W_RSD_point_nb at its two points, in W_RSD's operations and order."""
    w = (1 + 8. * l) / ((2. * l + 1.) * (2. * l + 1.)) * n0 * h0 * f0
    w -= 4. / (2 * l + 3.) * math.sqrt((2 * l + 1.) / (2 * l + 3.)) * n1 * h1 * f1
    return w


@accel.njit_inline
def _W_kappa_nb(a, fK, nz, Omega_m, g_args):
    """Twin of W_kappa for the Numba kernels (accel.py), in its operations (g_tomo through its twin); the range
    checks are the caller's (a in (0, 1), nz a source bin).

    Parameters: a, fK, nz: as W_kappa's; Omega_m, cosmology.Omega_m; g_args, the tuple of redshift_spline.g_tomo_args.
    Returns: the convergence kernel.
    """
    return (1.5*Omega_m*fK/a) * redshift_spline._g_tomo_nb(a, nz, g_args)


@accel.njit_inline
def _W_mag_nb(a, fK, nz, Omega_m, g_args):
    """Twin of W_mag for the Numba kernels (accel.py), in its operations (g_lens through its twin); the range checks
    are the caller's (a in (0, 1), nz a lens bin).

    Parameters: a, fK, nz: as W_mag's; Omega_m, cosmology.Omega_m; g_args, the tuple of redshift_spline.g_lens_args.
    Returns: the magnification kernel.
    """
    return (1.5 * Omega_m * fK / a) * redshift_spline._g_lens_nb(a, nz, g_args)


@accel.njit_inline
def _W_gal_nb(a, ni, hoverh0, nz_args):
    """Twin of W_gal for the Numba kernels (accel.py), in its operations (nz_lens_photoz through its twin); the range
    checks are the caller's.

    Parameters: a, ni, hoverh0: as W_gal's; nz_args, the tuple of redshift_spline.nz_lens_photoz_args.
    Returns: the lens density per unit comoving distance.
    """
    z = 1. / a - 1
    return redshift_spline._nz_lens_photoz_nb(z, ni, nz_args) * hoverh0


@accel.njit_inline
def _W_source_nb(a, ni, hoverh0, nz_args):
    """Twin of W_source for the Numba kernels (accel.py), in its operations (nz_source_photoz through its twin); the
    range checks are the caller's.

    Parameters: a, ni, hoverh0: as W_source's; nz_args, the tuple of redshift_spline.nz_source_photoz_args.
    Returns: the source density per unit comoving distance.
    """
    z = 1.0 / a - 1.0
    return redshift_spline._nz_source_photoz_nb(z, ni, nz_args) * hoverh0


# ---------------------------------------------------------------------------
# CMB lensing convergence kernel.
#
#   W_k(a) = 1.5 * Omega_m * fK(chi(a))/a * g_cmb(a)
#
# with g_cmb(a) = f_K(chi_cmb - chi(a)) / f_K(chi_cmb), the lensing
# efficiency of the CMB source plane (see redshift_spline.c). Distances
# in c/H0 units, so the (H0/c)^2 prefactor is unity.
# ---------------------------------------------------------------------------
def W_k(a: float, fK: float) -> float:
    """The CMB-lensing convergence kernel, 1.5 Omega_m fK/a g_cmb(a), with the CMB as one source plane.

    Translates: cosmolike/radial_weights.c#W_k (3ab49b0)

    a: scale factor, 0 < a < 1; fK: f_K(chi(a)) in c/H0 units. Returns the CMB convergence kernel value at a.
    """
    # Range check (C lines 250-253).
    if not (a > 0) or not (a < 1):
        log.log_fatal("a>0 and a<1 not true")
        raise SystemExit(1)

    # The kernel (C line 254).
    return (1.5*structs.cosmology.Omega_m*fK/a)*redshift_spline.g_cmb(a)


# ---------------------------------------------------------------------------
# Compton-y projection kernel (thermal Sunyaev-Zeldovich).
#
#   W_y(a) = sigma_Th / (m_e c^2 * a^2)      (Eq. D9 of 2005.00009)
#
# evaluated in code units: sigma_Th converted from Mpc^2 to (c/H0)^2 and
# the electron rest energy from MeV to G*(M_solar/h)^2/(c/H0) (the body
# comments give the conversion factors). No range check is applied to a.
# ---------------------------------------------------------------------------
def W_y(a: float) -> float:  # efficiency weight function for Compton-y
    """The Compton-y kernel sigma_Th/(m_e c^2 a^2) in code units (no caller in the compiled code).

    Translates: cosmolike/radial_weights.c#W_y (3ab49b0)

    a: scale factor. Returns the kernel value; units [c/H0]^2 / [G*(M_solar/h)^2/(c/H0)].
    """
    # sigma_Th /(m_e*c^2) / a^2 , see Eq.D9 of 2005.00009 (C lines 273-278).
    # `cosmolike/radial_weights.c`, suspected bug 2: 7.012e-74 Mpc^2 is 0.4% above the CODATA Thomson cross-section.
    real_coverH0 = structs.cosmology.coverH0 / structs.cosmology.h0  # unit Mpc
    sigma_Th = 7.012e-74 / (real_coverH0*real_coverH0)  # from Mpc^2 to (c/H0)^2
    E_e = 0.511*structs.cosmology.h0*5.6131e-38  # from MeV to [G(M_solar/h)^2/(c/H0)]
    return sigma_Th/(E_e*a*a)  # dim = [comoving L]^2 / [Energy],
    #                            units = [c/H0]^2 / [G(M_solar/h)^2/(c/H0)]
