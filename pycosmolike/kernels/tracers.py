"""The tracers' windows, n(z), lensing efficiencies, alignment amplitudes, and bias.

The translation's Numba kernels (of the module in `pycosmolike/_translated/` named above each), in their
operations: array-in, array-out functions with no state, the twins each kernel inlines included. The translation's
modules import them from here.

"""

import math

import numpy as np

from pycosmolike.kernels import _accel
from pycosmolike.kernels.background import (_chi_all_nb, _f_growth_nb, _hoverh0_nb)
from pycosmolike.kernels.splines import (_interpol1d_nb)

NO_IA = 0  # IA.py's NO_IA
IA_REDSHIFT_BINNING = 2  # IA.py's IA_REDSHIFT_BINNING
IA_REDSHIFT_EVOLUTION = 3  # IA.py's IA_REDSHIFT_EVOLUTION
# The redshift dependences that the three alignment twins below hold (`Shear.ia_args` hands them no other); an unknown
# one gives NaN, not an amplitude of 0.
IA_TWIN_MODELS = (NO_IA, IA_REDSHIFT_BINNING, IA_REDSHIFT_EVOLUTION)
B1_PER_BIN = 0  # bias.py's B1_PER_BIN


# From pycosmolike/_translated/cosmolike/IA.py
@_accel.njit_inline
def _IA_A1_Z1_nb(a, growfac_a, n1, args):
    """Twin of IA_A1_Z1 for the Numba kernels (accel.py), in IA_A1_Z1Z2's operations for one bin; the models NO_IA,
    IA_REDSHIFT_BINNING, and IA_REDSHIFT_EVOLUTION (IA_args gives None for the others), a > 0 checked by the caller.

    Parameters: a, growfac_a, n1: as IA_A1_Z1's; args, the tuple of IA_args. Returns: C1.
    """
    model, ia, oneplusz0_ia, c1rhocrit_ia, Omega_m = args
    A_Z1 = 0.0
    if model == IA_REDSHIFT_BINNING:
        A_Z1 = ia[0, n1]
    elif model == IA_REDSHIFT_EVOLUTION:
        A_Z1 = ia[0, 0]*math.pow((1.0/a)/oneplusz0_ia, ia[0, 1])
    elif model != NO_IA:
        A_Z1 = math.nan
    x = Omega_m*c1rhocrit_ia/growfac_a
    return A_Z1 * x


# From pycosmolike/_translated/cosmolike/bias.py
@_accel.njit_inline
def _gb1_nb(z, ni, args):
    """Twin of gb1 for the Numba kernels (accel.py), in its operations; the models B1_PER_BIN and B1_POWER_LAW
    (bias_args gives None for the others), the bin checked by the caller.

    Parameters: z, ni: as gb1's; args, the tuple of bias_args. Returns: b1.
    """
    gb, model_b1 = args
    if model_b1 == B1_PER_BIN:
        return gb[0, ni]
    return gb[0, 0] * math.pow(1 + z, gb[0, 1])


# From pycosmolike/_translated/cosmolike/redshift_spline.py
@_accel.njit_inline
def _g_lens_nb(a, ni, args):
    """Twin of g_lens's evaluation (after its table is built) for the Numba kernels (accel.py), in its operations; the
    bin in range.

    Parameters: a, ni; args, the tuple of g_lens_args (the table [clustering_nbin][N_a], N_a, amin, amax, dac).
    Returns: g(a, ni), as g_lens's.
    """
    table, N_a, amin, amax, dac = args
    return 0.0 if (a < amin or a > 1.0 - dac) else \
        _interpol1d_nb(table[ni], N_a, amin, amax, dac, a)


# From pycosmolike/_translated/cosmolike/radial_weights.py
@_accel.njit_inline
def _W_mag_nb(a, fK, nz, Omega_m, g_args):
    """Twin of W_mag for the Numba kernels (accel.py), in its operations (g_lens through its twin); the range checks
    are the caller's (a in (0, 1), nz a lens bin).

    Parameters: a, fK, nz: as W_mag's; Omega_m, cosmology.Omega_m; g_args, the tuple of g_lens_args.
    Returns: the magnification kernel.
    """
    return (1.5 * Omega_m * fK / a) * _g_lens_nb(a, nz, g_args)


# From pycosmolike/_translated/cosmolike/redshift_spline.py
@_accel.njit_inline
def _nz_lens_photoz_nb(zz, nj, args):
    """Twin of nz_lens_photoz's evaluation (its step 5, after the tables are built) for the Numba kernels
    (accel.py), in its operations; the midpoint path only (Ntable.photoz_histogram_akima 0), the bin in range.

    Parameters: zz, nj; args, the tuple of nz_lens_photoz_args (the built tables fine [2][ntomo+1][nzbins_fine],
        zmin_fine, inv_dz_fine, nzbins_fine; the per-bin shift nuisance.photoz[1][0], stretch nuisance.photoz[1][1],
        and fiducial mean redshift.clustering_zdist_z[ZDIST_MEAN]). Returns: n(z) of bin nj, as nz_lens_photoz's.
    """
    fine, zmin_fine, inv_dz_fine, nzbins_fine, shift, stretch, zmean = args
    zz = (zz - shift[nj] - zmean[nj]) / stretch[nj] + zmean[nj]
    if zz <= zmin_fine or zz >= zmin_fine + (nzbins_fine - 1) / inv_dz_fine:
        return 0.0
    r = (zz - zmin_fine) * inv_dz_fine
    index = int(r)
    dx = 1.0 / inv_dz_fine
    delx = (r - index) * dx
    dy = fine[0, nj+1, index+1] - fine[0, nj+1, index]
    c_i = fine[1, nj+1, index]
    c_i1 = fine[1, nj+1, index+1]
    b = (dy * inv_dz_fine) - dx * (c_i1 + 2.0 * c_i) / 3.0
    d = (c_i1 - c_i) / (3.0 * dx)
    res = fine[0, nj+1, index] + delx * (b + delx * (c_i + delx * d))
    res = res / stretch[nj]
    return res


# From pycosmolike/_translated/cosmolike/redshift_spline.py
@_accel.njit_inline
def _g_tomo_nb(ainput, ni, args):
    """Twin of g_tomo's evaluation (after its table is built) for the Numba kernels (accel.py), in its operations; the
    bin in range.

    Parameters: ainput, ni; args, the tuple of g_tomo_args (the table [shear_nbin][N_a], N_a, amin, amax, dac).
    Returns: g(a, ni), as g_tomo's.
    """
    table, N_a, amin, amax, dac = args
    return 0.0 if (ainput <= amin or ainput > 1.0 - dac) else \
        _interpol1d_nb(table[ni], N_a, amin, amax, dac, ainput)


# From pycosmolike/_translated/cosmolike/radial_weights.py
@_accel.njit_inline
def _W_kappa_nb(a, fK, nz, Omega_m, g_args):
    """Twin of W_kappa for the Numba kernels (accel.py), in its operations (g_tomo through its twin); the range
    checks are the caller's (a in (0, 1), nz a source bin).

    Parameters: a, fK, nz: as W_kappa's; Omega_m, cosmology.Omega_m; g_args, the tuple of g_tomo_args.
    Returns: the convergence kernel.
    """
    return (1.5*Omega_m*fK/a) * _g_tomo_nb(a, nz, g_args)


# From pycosmolike/_translated/cosmolike/redshift_spline.py
@_accel.njit_inline
def _nz_source_photoz_nb(zz, nj, args):
    """Twin of nz_source_photoz's evaluation (after the tables are built) for the Numba kernels (accel.py), in its
    operations; the midpoint path only (Ntable.photoz_histogram_akima 0), the bin in range.

    Parameters: zz, nj; args, the tuple of nz_source_photoz_args (the built tables fine [2][ntomo+1][nzbins_fine],
        zmin_fine, inv_dz_fine, nzbins_fine; the per-bin shift nuisance.photoz[0][0]). Returns: n(z) of bin nj.
    """
    fine, zmin_fine, inv_dz_fine, nzbins_fine, shift = args
    zz = zz - shift[nj]
    if zz <= zmin_fine or zz >= zmin_fine + (nzbins_fine - 1) / inv_dz_fine:
        return 0.0
    r = (zz - zmin_fine) * inv_dz_fine
    index = int(r)
    dx = 1.0 / inv_dz_fine
    delx = (r - index) * dx
    dy = fine[0, nj+1, index+1] - fine[0, nj+1, index]
    c_i = fine[1, nj+1, index]
    c_i1 = fine[1, nj+1, index+1]
    b = (dy * inv_dz_fine) - dx * (c_i1 + 2.0 * c_i) / 3.0
    d = (c_i1 - c_i) / (3.0 * dx)
    return fine[0, nj+1, index] + delx * (b + delx * (c_i + delx * d))


# From pycosmolike/_translated/cosmolike/radial_weights.py
@_accel.njit_inline
def _W_source_nb(a, ni, hoverh0, nz_args):
    """Twin of W_source for the Numba kernels (accel.py), in its operations (nz_source_photoz through its twin); the
    range checks are the caller's.

    Parameters: a, ni, hoverh0: as W_source's; nz_args, the tuple of nz_source_photoz_args.
    Returns: the source density per unit comoving distance.
    """
    z = 1.0 / a - 1.0
    return _nz_source_photoz_nb(z, ni, nz_args) * hoverh0


# From pycosmolike/_translated/cosmolike/IA.py
@_accel.njit_inline
def _IA_A2_Z1_nb(a, growfac_a, n1, args):
    """Twin of IA_A2_Z1 for the Numba kernels (accel.py), in IA_A2_Z1Z2's operations for one bin; the models of
    _IA_A1_Z1_nb.

    Parameters: a, growfac_a, n1: as IA_A2_Z1's; args, the tuple of IA_args. Returns: C2.
    """
    model, ia, oneplusz0_ia, c1rhocrit_ia, Omega_m = args
    A2_Z1 = 0.0
    if model == IA_REDSHIFT_BINNING:
        A2_Z1 = ia[1, n1]
    elif model == IA_REDSHIFT_EVOLUTION:
        A2_Z1 = ia[1, 0]*math.pow(1.0/(a*oneplusz0_ia), ia[1, 1])
    elif model != NO_IA:
        A2_Z1 = math.nan
    x = Omega_m*c1rhocrit_ia/(growfac_a*growfac_a)
    return A2_Z1 * x


# From pycosmolike/_translated/cosmolike/IA.py
@_accel.njit_inline
def _IA_BTA_Z1_nb(a, growfac_a, n1, args):
    """Twin of IA_BTA_Z1 for the Numba kernels (accel.py), in IA_BTA_Z1Z2's operations for one bin; the models of
    _IA_A1_Z1_nb.

    Parameters: a, growfac_a, n1: as IA_BTA_Z1's; args, the tuple of IA_args. Returns: b_TA.
    """
    model, ia, oneplusz0_ia, c1rhocrit_ia, Omega_m = args
    BTA_Z1 = 1.0
    if model == IA_REDSHIFT_BINNING:
        BTA_Z1 = ia[2, n1]
    elif model == IA_REDSHIFT_EVOLUTION:
        BTA_Z1 = ia[2, 0]
    elif model != NO_IA:
        BTA_Z1 = math.nan
    return BTA_Z1


# From pycosmolike/_translated/cosmolike/redshift_spline.py
@_accel.njit
def _g_tomo_table_nb(nbin, Na, x, amin, da, nz_args, chi_args, Pint, Qint, table):
    """Numba kernel of g_tomo's two loops (the integrands on the fine grid, then the running trapezoid sums read
    every x steps), with nz_source_photoz and chi through their twins, in the plain loops' operations.

    Parameters: nbin, Na, x, amin, da: as there; nz_args, chi_args: the twins' arguments; Pint, Qint [nbin][>=Na]
        and table [nbin][>=N_a], written.
    Returns: True, or False on chi <= 0 (the plain loop's fatal error).
    """
    # The distance at each step of the fine grid is the same for every bin: read once. n(z) of a bin is formed in two
    # passes over the steps (the brackets and the table's entries into work rows, then the cubic as a plain loop),
    # each value by nz_source_photoz's own operations (its midpoint path), written out.
    fine, zmin_fine, inv_dz_fine, nzbins_fine, shift = nz_args
    chi_row = np.empty(Na)
    for i in range(Na):
        chi_row[i] = _chi_all_nb(amin + i*da, chi_args)[0]
    for i in range(Na):
        if not (chi_row[i] > 0.0):
            return False
    t = np.empty((6, Na))
    zhi = zmin_fine + (nzbins_fine - 1) / inv_dz_fine
    dx = 1.0 / inv_dz_fine
    for j in range(nbin):
        sh = shift[j]
        for i in range(Na):
            a = amin + i*da
            zz = (1./a-1.) - sh
            if zz <= zmin_fine or zz >= zhi:
                t[0, i] = 0.0
                t[1, i] = 0.0
                t[2, i] = 0.0
                t[3, i] = 0.0
                t[4, i] = 0.0
                t[5, i] = -1.0
            else:
                r = (zz - zmin_fine) * inv_dz_fine
                index = int(r)
                t[0, i] = fine[0, j+1, index]
                t[1, i] = fine[0, j+1, index+1]
                t[2, i] = fine[1, j+1, index]
                t[3, i] = fine[1, j+1, index+1]
                t[4, i] = (r - index) * dx
                t[5, i] = 1.0
        for i in range(Na):
            a = amin + i*da
            delx = t[4, i]
            dy = t[1, i] - t[0, i]
            c_i = t[2, i]
            c_i1 = t[3, i]
            b = (dy * inv_dz_fine) - dx * (c_i1 + 2.0 * c_i) / 3.0
            d = (c_i1 - c_i) / (3.0 * dx)
            res = t[0, i] + delx * (b + delx * (c_i + delx * d))
            res = res if t[5, i] > 0.0 else 0.0
            Pint[j, i] = res / (a * a)
            Qint[j, i] = Pint[j, i] / chi_row[i]
    for j in range(nbin):
        P = 0.0
        Q = 0.0
        table[j, 0] = 0.0
        for i in range(1, Na):
            P += 0.5 * da * (Pint[j, i-1] + Pint[j, i])
            Q += 0.5 * da * (Qint[j, i-1] + Qint[j, i])
            if i % x == 0:
                k = i // x
                table[j, k] = P - chi_row[i] * Q
    return True


# From pycosmolike/_translated/cosmolike/redshift_spline.py
@_accel.njit
def _g_lens_table_nb(nbin, Na, x, amin, da, nz_args, chi_args, Pint, Qint, table):
    """Numba kernel of g_lens's two loops, with nz_lens_photoz and chi through their twins, in the plain loops'
    operations.

    Parameters: as _g_tomo_table_nb's, nz_args those of nz_lens_photoz. Returns: nothing.
    """
    # The distance at each step of the fine grid is the same for every bin: read once. n(z) of a bin is formed in two
    # passes over the steps (the brackets and the table's entries into work rows, then the cubic as a plain loop),
    # each value by nz_lens_photoz's own operations (its midpoint path), written out.
    fine, zmin_fine, inv_dz_fine, nzbins_fine, shift, stretch, zmean = nz_args
    chi_row = np.empty(Na)
    for i in range(Na):
        chi_row[i] = _chi_all_nb(amin + i * da, chi_args)[0]
    t = np.empty((6, Na))
    zhi = zmin_fine + (nzbins_fine - 1) / inv_dz_fine
    dx = 1.0 / inv_dz_fine
    for j in range(nbin):
        sh = shift[j]
        st = stretch[j]
        zm = zmean[j]
        for i in range(Na):
            ap = amin + i * da
            z = 1.0/ap - 1.0
            zz = (z - sh - zm) / st + zm
            if zz <= zmin_fine or zz >= zhi:
                t[0, i] = 0.0
                t[1, i] = 0.0
                t[2, i] = 0.0
                t[3, i] = 0.0
                t[4, i] = 0.0
                t[5, i] = -1.0
            else:
                r = (zz - zmin_fine) * inv_dz_fine
                index = int(r)
                t[0, i] = fine[0, j+1, index]
                t[1, i] = fine[0, j+1, index+1]
                t[2, i] = fine[1, j+1, index]
                t[3, i] = fine[1, j+1, index+1]
                t[4, i] = (r - index) * dx
                t[5, i] = 1.0
        for i in range(Na):
            ap = amin + i * da
            delx = t[4, i]
            dy = t[1, i] - t[0, i]
            c_i = t[2, i]
            c_i1 = t[3, i]
            b = (dy * inv_dz_fine) - dx * (c_i1 + 2.0 * c_i) / 3.0
            d = (c_i1 - c_i) / (3.0 * dx)
            res = t[0, i] + delx * (b + delx * (c_i + delx * d))
            res = res / st
            res = res if t[5, i] > 0.0 else 0.0
            Pint[j, i] = res / (ap * ap)
            Qint[j, i] = Pint[j, i] / chi_row[i]
    for j in range(nbin):
        P = 0.0
        Q = 0.0
        table[j, 0] = P - chi_row[0] * Q
        for i in range(1, Na):
            P += 0.5 * da * (Pint[j, i-1] + Pint[j, i])
            Q += 0.5 * da * (Qint[j, i-1] + Qint[j, i])
            if i % x == 0:
                k = i // x
                table[j, k] = P - chi_row[i] * Q


# From pycosmolike/_translated/cosmolike/bias.py
@_accel.njit_inline
def _gbmag_nb(z, ni, args):
    """Twin of gbmag for the Numba kernels (accel.py): bmag per bin. Parameters: as _gb1_nb's. Returns: bmag."""
    gb, model_b1 = args
    return gb[4, ni]


# From pycosmolike/_translated/cosmolike/radial_weights.py
@_accel.njit_inline
def _W_gal_nb(a, ni, hoverh0, nz_args):
    """Twin of W_gal for the Numba kernels (accel.py), in its operations (nz_lens_photoz through its twin); the range
    checks are the caller's.

    Parameters: a, ni, hoverh0: as W_gal's; nz_args, the tuple of nz_lens_photoz_args.
    Returns: the lens density per unit comoving distance.
    """
    z = 1. / a - 1
    return _nz_lens_photoz_nb(z, ni, nz_args) * hoverh0


# From pycosmolike/_translated/cosmolike/radial_weights.py
@_accel.njit_inline
def _W_RSD_combine_nb(l, n0, h0, f0, n1, h1, f1):
    """W_RSD's two terms from the values of _W_RSD_point_nb at its two points, in W_RSD's operations and order."""
    w = (1 + 8. * l) / ((2. * l + 1.) * (2. * l + 1.)) * n0 * h0 * f0
    w -= 4. / (2 * l + 3.) * math.sqrt((2 * l + 1.) / (2 * l + 3.)) * n1 * h1 * f1
    return w


# From pycosmolike/_translated/cosmolike/radial_weights.py
@_accel.njit_inline
def _W_RSD_point_nb(a, ni, nz_args, chi_args, g_args):
    """One evaluation point of _W_RSD_nb (W_RSD's twin): n_i(z(a)), H(a)/H0, and f_rsd(a), each through its twin as
    _W_RSD_nb reads them; with _W_RSD_combine_nb, the same value as _W_RSD_nb. Parameters: a in (0, 1), ni; the
    twins' arguments, as _W_RSD_nb's. Returns: (n, hoverh0, f)."""
    f = _f_growth_nb(1.0 / a - 1.0, g_args)
    n = _nz_lens_photoz_nb(1. / a - 1., ni, nz_args)
    h = _hoverh0_nb(a, chi_args)
    return n, h, f
