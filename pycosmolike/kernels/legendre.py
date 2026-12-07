"""The real-space operators and the Legendre sums.

From the translation's Numba kernels (the `legacy` branch's pycosmolike/legacy/cosmolike/, the module named above each),
in their operations: array-in, array-out functions with no state, the twins each kernel inlines included. The
translation's modules in `_cosmolike/` import them from here; the `legacy` branch keeps its own copies beside their
plain loops, the reference.

"""

import math

import numpy as np

from pycosmolike.kernels import _accel as accel

LEGENDRE_LBLOCK = 2048  # cosmo2D.py's LEGENDRE_LBLOCK


# From pycosmolike/legacy/cosmolike/cosmo2D.py
@accel.njit
def _xi_pm_tomo_kernels_nb(Ntheta, lmin, LMAX, xmin, xmax, Pmin, Pmax, dPmin, dPmax, Glp, Glm):
    """Numba kernel of xi_pm_tomo's loop over (i, l) that builds the bin-averaged kernels Gl_+ and Gl_-, in the plain
    loop's expressions (integer factors as Python ints, then made doubles where the plain loop's are).

    Parameters: Ntheta, lmin, LMAX; xmin, xmax [Ntheta]; Pmin, Pmax, dPmin, dPmax [Ntheta][LMAX+1]; Glp, Glm
        [Ntheta][LMAX], written at l = lmin..LMAX-1.
    Returns: nothing.
    """
    for i in range(Ntheta):
        for l in range(lmin, LMAX):
            Glp[i, l] = (2.*l+1)/(2.*math.pi*l*l*(l+1)*(l+1))*(
                -l*(l-1.)/2*(l+2./(2*l+1)) * (Pmin[i, l-1]-Pmax[i, l-1])
                - l*(l-1.)*(2.-l)/2 * (xmin[i]*Pmin[i, l]-xmax[i]*Pmax[i, l])
                + l*(l-1.)/(2.*l+1) * (Pmin[i, l+1]-Pmax[i, l+1])
                + (4-l)*(dPmin[i, l]-dPmax[i, l])
                + (l+2)*(xmin[i]*dPmin[i, l-1] - xmax[i]*dPmax[i, l-1] - Pmin[i, l-1] + Pmax[i, l-1])
                + 2*(l-1)*(xmin[i]*dPmin[i, l] - xmax[i]*dPmax[i, l] - Pmin[i, l] + Pmax[i, l])
                - 2*(l+2)*(dPmin[i, l-1]-dPmax[i, l-1])
            )/(xmin[i]-xmax[i])

            Glm[i, l] = (2.*l+1)/(2.*math.pi*l*l*(l+1)*(l+1))*(
                -l*(l-1.)/2*(l+2./(2*l+1)) * (Pmin[i, l-1]-Pmax[i, l-1])
                - l*(l-1.)*(2.-l)/2 * (xmin[i]*Pmin[i, l]-xmax[i]*Pmax[i, l])
                + l*(l-1.)/(2.*l+1) * (Pmin[i, l+1]-Pmax[i, l+1])
                + (4-l)*(dPmin[i, l]-dPmax[i, l])
                + (l+2)*(xmin[i]*dPmin[i, l-1] - xmax[i]*dPmax[i, l-1] - Pmin[i, l-1] + Pmax[i, l-1])
                - 2*(l-1)*(xmin[i]*dPmin[i, l] - xmax[i]*dPmax[i, l] - Pmin[i, l] + Pmax[i, l])
                + 2*(l+2)*(dPmin[i, l-1]-dPmax[i, l-1])
            )/(xmin[i]-xmax[i])


# From pycosmolike/legacy/cosmolike/cosmo2D.py
@accel.njit
def _w_gg_tomo_kernel_nb(Ntheta, lmin, LMAX, xmin, xmax, Pmin, Pmax, Pl):
    """Numba kernel of w_gg_tomo's loop over (i, l) that builds the bin-averaged kernel of w, in the plain loop's
    expression.

    Parameters: Ntheta, lmin, LMAX; xmin, xmax [Ntheta]; Pmin, Pmax [Ntheta][LMAX+1]; Pl [Ntheta][LMAX], written at
        l = lmin..LMAX-1.
    Returns: nothing.
    """
    for i in range(Ntheta):
        for l in range(lmin, LMAX):
            tmp = (1.0/(xmin[i] - xmax[i]))*(1. / (4.0 * math.pi))
            Pl[i, l] = tmp*(Pmin[i, l + 1] - Pmax[i, l + 1]
                            - Pmin[i, l - 1] + Pmax[i, l - 1])


# From pycosmolike/legacy/cosmolike/cosmo2D.py
@accel.njit
def _w_gammat_tomo_kernel_nb(Ntheta, lmin, LMAX, xmin, xmax, Pmin, Pmax, Pl):
    """Numba kernel of w_gammat_tomo's loop over (i, l) that builds the bin-averaged kernel of gamma_t, in the plain
    loop's expression.

    Parameters: Ntheta, lmin, LMAX; xmin, xmax [Ntheta]; Pmin, Pmax [Ntheta][LMAX+1]; Pl [Ntheta][LMAX], written at
        l = lmin..LMAX-1.
    Returns: nothing.
    """
    for i in range(Ntheta):
        for l in range(lmin, LMAX):
            Pl[i, l] = ((2.*l+1)/(4.*math.pi*l*(l+1)*(xmin[i]-xmax[i]))
                        * ((l+2./(2*l+1.))*(Pmin[i, l-1]-Pmax[i, l-1])
                           + (2-l)*(xmin[i]*Pmin[i, l]-xmax[i]*Pmax[i, l])
                           - 2./(2*l+1.)*(Pmin[i, l+1]-Pmax[i, l+1])))


# From pycosmolike/legacy/cosmolike/cosmo2D.py
@accel.njit
def _legendre_sums_nb(NSIZE, ntheta, lmin, lmax, Pl, Cl, w_vec):
    """Numba kernel of legendre_sums: every sum w[nz][i] = sum over l of Pl[i][l] Cl[nz][l], each in increasing l, as
    the plain loop adds it (its groups of four by four only share the reads). The multipoles are taken in blocks of
    LEGENDRE_LBLOCK, the block's kernel transposed to [l][i], so that the sums of all theta bins of one spectrum
    advance together in a contiguous innermost loop (vector instructions), each still adding its own products in
    the same order.
    The sums are kept in W = ntheta rounded up to a multiple of 8 lanes: the innermost loops then run over whole
    vectors, and the padded lanes (zeros times the spectrum) are dropped at the end.
    Parameters: NSIZE, ntheta, lmin, lmax: as legendre_sums'; Pl [ntheta][>=lmax]; Cl [NSIZE][>=lmax]; w_vec
        [NSIZE*ntheta], written.
    Returns: nothing.
    """
    W = (ntheta + 7)//8*8
    acc = np.zeros((NSIZE, W))
    pt = np.zeros((LEGENDRE_LBLOCK, W))
    for l0 in range(lmin, lmax, LEGENDRE_LBLOCK):
        l1 = min(l0 + LEGENDRE_LBLOCK, lmax)
        for i in range(ntheta):
            for l in range(l0, l1):
                pt[l-l0, i] = Pl[i, l]
        for nz in range(NSIZE):
            a = acc[nz]
            for l in range(l0, l1):
                c = Cl[nz, l]
                p = pt[l-l0]
                for i in range(W):
                    a[i] += p[i] * c
    for nz in range(NSIZE):
        for i in range(ntheta):
            w_vec[nz*ntheta + i] = acc[nz, i]


# From pycosmolike/legacy/cosmolike/cosmo2D.py
@accel.njit
def _legendre_sums_xipm_nb(NSIZE, ntheta, lmin, lmax, Glp, Glm, Cl_EE, Cl_BB, xip, xim):
    """Numba kernel of legendre_sums_xipm: EE + BB and EE - BB formed per l as the plain loop forms them, and every
    sum over l in increasing l, as the plain loop adds it (its groups of two pairs by four theta bins only share the
    reads). The multipoles are taken in blocks of LEGENDRE_LBLOCK with the kernels transposed, as in
    _legendre_sums_nb, so that the sums of all theta bins of one pair advance together in contiguous innermost loops.
    The sums are kept in W = ntheta rounded up to a multiple of 8 lanes: the innermost loops then run over whole
    vectors, and the padded lanes (zeros times the spectrum) are dropped at the end.
    Parameters: NSIZE, ntheta, lmin, lmax: as legendre_sums_xipm's; Glp, Glm [ntheta][>=lmax]; Cl_EE, Cl_BB
        [NSIZE][>=lmax]; xip, xim [NSIZE*ntheta], written.
    Returns: nothing.
    """
    W = (ntheta + 7)//8*8
    accp = np.zeros((NSIZE, W))
    accm = np.zeros((NSIZE, W))
    gp = np.zeros((LEGENDRE_LBLOCK, W))
    gm = np.zeros((LEGENDRE_LBLOCK, W))
    for l0 in range(lmin, lmax, LEGENDRE_LBLOCK):
        l1 = min(l0 + LEGENDRE_LBLOCK, lmax)
        for i in range(ntheta):
            for l in range(l0, l1):
                gp[l-l0, i] = Glp[i, l]
                gm[l-l0, i] = Glm[i, l]
        for nz in range(NSIZE):
            ap = accp[nz]
            am = accm[nz]
            for l in range(l0, l1):
                ee = Cl_EE[nz, l]
                bb = Cl_BB[nz, l]
                sum_eb = ee + bb
                dif_eb = ee - bb
                g1 = gp[l-l0]
                g2 = gm[l-l0]
                for i in range(W):
                    ap[i] += g1[i] * sum_eb
                for i in range(W):
                    am[i] += g2[i] * dif_eb
    for nz in range(NSIZE):
        for i in range(ntheta):
            xip[nz*ntheta + i] = accp[nz, i]
            xim[nz*ntheta + i] = accm[nz, i]


# From pycosmolike/legacy/gsl.py
@accel.njit
def _legendre_Pl_deriv_array_nb(lmax, x, result_array, result_deriv_array):
    """Numba kernel of gsl_sf_legendre_Pl_deriv_array's recurrences, in their operations and order.

    Parameters: lmax >= 0; x in [-1, 1]; result_array, result_deriv_array [>= lmax+1], written at 0..lmax.
    Returns: nothing.
    """
    result_array[0] = 1.0
    result_deriv_array[0] = 0.0
    if lmax >= 1:
        result_array[1] = x
        result_deriv_array[1] = 1.0
        p_prev = 1.0
        p = x
        dp = 1.0
        for ell in range(1, lmax):
            dp = x * dp + (ell + 1) * p
            p_prev, p = p, ((2 * ell + 1) * x * p - ell * p_prev) / (ell + 1)
            result_array[ell+1] = p
            result_deriv_array[ell+1] = dp
