"""The non-Limber engines' radial kernels and sums.

From the translation's Numba kernels (the `legacy` branch's pycosmolike/legacy/cosmolike/, the module named above each),
in their operations: array-in, array-out functions with no state, the twins each kernel inlines included. The
translation's modules in `_cosmolike/` import them from here; the `legacy` branch keeps its own copies beside their
plain loops, the reference.

"""

import math

import numpy as np

from pycosmolike.kernels import _accel as accel
from pycosmolike.kernels.background import (_a_chi_nb, _hoverh0_nb, _norm_growfac_all_nb,
                                            _piecewise_index_nb)
from pycosmolike.kernels.splines import (_simd_array_sum_nb)
from pycosmolike.kernels.tracers import (_IA_A1_Z1_nb, _W_kappa_nb, _W_mag_nb, _W_source_nb, _gb1_nb,
                                         _nz_lens_photoz_nb)


# From pycosmolike/legacy/cosmolike/cosmo2D.py
@accel.njit_inline
def _nonlimber_lens_rows_nb(j, nlens, chi, a, z, fK, D, f, hoverh0_a, real_coverH0, zlo, zhi, rsd, fx, Omega_m,
                            nzl_args, gl_args, b_args):
    """The lens rows of C_gs_tomo_core's and C_cl_tomo_core's radial kernels at chi node j (density, RSD,
    magnification), through the twins, in the plain loops' operations; inlined into the kernels below."""
    for i in range(nlens):
        if z < zlo[i] or z > zhi[i]:
            fx[i, 0, j] = 0.
            fx[i, 1, j] = 0.
            fx[i, 2, j] = 0.
        else:
            pf = _nz_lens_photoz_nb(z, i, nzl_args)
            WM = _W_mag_nb(a, fK, i, Omega_m, gl_args)
            fx[i, 0, j] = chi*pf*D*hoverh0_a*_gb1_nb(z, i, b_args)
            fx[i, 1, j] = -chi*pf*D*hoverh0_a*f if (1 == rsd) else 0.0
            fx[i, 2, j] = (WM/fK/(real_coverH0*real_coverH0))*D  # [Mpc^-2]


# From pycosmolike/legacy/cosmolike/cosmo2D.py
@accel.njit
def _nonlimber_radial_rows_nb(nchi, nlens, nsrc, chi_min, dlnchi, real_coverH0, zlo, zhi, rsd, x, fx, Omega_m,
                              a_args, chi_args, g_args, nzl_args, gl_args, b_args, nzs_args, gt_args, ia_args,
                              with_sources):
    """Numba kernel of the loop over the chi grid that fills x and the radial kernels fx of C_gs_tomo_core (lens and
    source rows; with_sources) and C_cl_tomo_core (lens rows; nsrc 0), with a_chi, hoverh0, growfac_all, and the
    radial weights through their twins, in the plain loops' operations.

    Parameters: nchi, nlens, nsrc; chi_min, dlnchi, real_coverH0; zlo, zhi [nlens]: the Limber lens ranges; rsd (0
        or 1); x [nchi], fx [nlens+nsrc][3][nchi], written; Omega_m; the twins' arguments (a_chi_args,
        chi_args, f_growth_args; nz_lens_photoz_args, g_lens_args; bias_args; for the source
        rows nz_source_photoz_args, g_tomo_args, IA_args, else any tuples of those types, unused).
    Returns: True, or False when a scale factor is outside (0, 1), the radial weights' fatal error (the caller then
        runs the plain loop, which reports it).
    """
    for j in range(nchi):
        x[j] = chi_min * math.exp(dlnchi * j)
        chi = x[j]/real_coverH0
        a = _a_chi_nb(chi, a_args)
        if not (a > 0) or not (a < 1):
            return False
        z = 1. / a - 1.
        hoverh0_a = _hoverh0_nb(a, chi_args)
        fK = chi
        D, f = _norm_growfac_all_nb(a, True, g_args)
        _nonlimber_lens_rows_nb(j, nlens, chi, a, z, fK, D, f, hoverh0_a, real_coverH0, zlo, zhi, rsd, fx, Omega_m,
                                nzl_args, gl_args, b_args)
        if with_sources:
            for js in range(nsrc):
                i = nlens + js
                WK = _W_kappa_nb(a, fK, js, Omega_m, gt_args)
                WS = _W_source_nb(a, js, hoverh0_a, nzs_args)
                C1 = _IA_A1_Z1_nb(a, D, js, ia_args)
                fx[i, 0, j] = 0.
                fx[i, 1, j] = 0.
                fx[i, 2, j] = ((WK - WS*C1)/fK/(real_coverH0*real_coverH0))*D  # [Mpc^-2]
    return True


# From pycosmolike/legacy/cosmolike/cosmo2D.py
@accel.njit
def _C_gs_tomo_core_sum_nb(NSIZE, ks, ke, nchi, nlens, zl_of, zs_of, bmag_of, converged, Fy, PK, IY2, dlnk, CLnl,
                           CLlin, Cl):
    """Numba kernel of C_gs_tomo_core's loop over (pair, multipole) of the block: the FFTLog sum over q in increasing
    q, plus the two Limber terms, in the plain loop's operations. Each sum in two passes: the terms into a work row by
    the plain loop's operations, then added in increasing q.

    Parameters: NSIZE, ks, ke, nchi, nlens; zl_of, zs_of [NSIZE]: ZL and ZS of each pair; bmag_of [nlens]:
        gbmag(0, zl); converged [NSIZE]; Fy [SIZE1][3][LNL][>=nchi]; PK, IY2: from _C_gs_tomo_core_pk_nb; dlnk;
        CLnl, CLlin [NSIZE][LNL]; Cl [NSIZE][>=LNL], written for the pairs not converged.
    Returns: nothing.
    """
    term = np.empty(max(nchi, 1))
    for nz in range(NSIZE):
        for k in range(ks, ke):
            if converged[nz]:
                continue
            if k < 2:
                Cl[nz, k] = 0.0
                continue
            zl = zl_of[nz]
            zs = zs_of[nz]
            bmag = bmag_of[zl]
            lp = k*(k + 1.)
            ep2x = math.sqrt((k - 1.)*k*(k + 1.)*(k + 2.))
            for q in range(nchi):
                iy2 = IY2[k-ks, q]
                FL = Fy[zl, 0, k, q] + Fy[zl, 1, k, q] + bmag*lp*Fy[zl, 2, k, q]*iy2
                term[q] = FL*Fy[nlens + zs, 2, k, q]*iy2*PK[zl, k-ks, q]
            sum = 0.0
            for q in range(nchi):
                sum += term[q]
            Cl[nz, k] = ep2x*sum*dlnk*2./math.pi + CLnl[nz, k] - CLlin[nz, k]


# From pycosmolike/legacy/cosmolike/cosmo2D.py
@accel.njit
def _C_gs_tomo_core_pk_nb(nlens, ks, ke, nchi, y0, real_coverH0, apivL, invgf2L, PK, IY2, plin_args):
    """Numba kernel of C_gs_tomo_core's loops over the block's multipoles that fill 1/y^2 and the pivot spectrum
    times k^3 (P_lin through its twin), in their operations.

    Parameters: nlens; ks, ke: the block; nchi; y0 [LNL][nchi], y of row 0; real_coverH0; apivL, invgf2L [nlens];
        PK [nlens][BLOCK][>=nchi], IY2 [BLOCK][>=nchi], written; plin_args: p_lin_args().
    Returns: nothing.
    """
    # The wavenumber half of p_lin's read (the logarithm, the cell, the fraction) and k^3 are the same for every
    # lens bin: computed once per (multipole, node); each bin then does its bilinear read and exponential, in
    # p_lin's operations.
    lnPL, nk, nz, log10k_min, log10k_inv_dx, nseg, seg_start, seg_xmin, seg_inv_dx, coverH0 = plin_args
    c3 = coverH0 * coverH0 * coverH0
    for k in range(ks, ke):
        for q in range(nchi):
            ty = y0[k, q]
            IY2[k-ks, q] = 1.0/(ty*ty)
    k3 = np.empty(nchi)
    dxs = np.empty(nchi)
    cell = np.empty(nchi, dtype=np.int64)
    for k in range(ks, ke):
        for q in range(nchi):
            k1cH0 = y0[k, q]*real_coverH0
            k3[q] = k1cH0*k1cH0*k1cH0
            log10k = math.log10(k1cH0 / coverH0)
            i = int((log10k - log10k_min) * log10k_inv_dx)
            if i < 0:
                i = 0
            if i > nk - 2:
                i = nk - 2
            xi = lnPL[i, nz]
            xi1 = lnPL[i+1, nz]
            dxs[q] = (log10k - xi) / (xi1 - xi)
            cell[q] = i
        for zl in range(nlens):
            z = 1.0 / apivL[zl] - 1.0
            j = _piecewise_index_nb(z, nseg, seg_start, seg_xmin, seg_inv_dx, nz)
            zj = lnPL[nk, j]
            zj1 = lnPL[nk, j+1]
            dy = (z - zj) / (zj1 - zj)
            g = invgf2L[zl]
            for q in range(nchi):
                i = cell[q]
                dx = dxs[q]
                out_lnP = ((1-dx)*(1-dy) * lnPL[i, j]
                           + (1-dx)*dy * lnPL[i, j+1]
                           + dx*(1-dy) * lnPL[i+1, j]
                           + dx*dy * lnPL[i+1, j+1])
                PK[zl, k-ks, q] = (k3[q] * (math.exp(out_lnP) / c3))*g


# From pycosmolike/legacy/cosmolike/cosmo2D.py
@accel.njit
def _C_cl_tomo_core_rows_nb(i, ks, kk, nchi, y, Fy, real_coverH0, bmag, apiv, invgf2piv, plin_args, vres, dlnk, CLnl,
                            CLlin, Cl):
    """Numba kernel of C_cl_tomo_core's two loops over the block's multipoles of lens bin i: the FFTLog integrand
    (P_lin through its twin) and its sum (simd_array_sum's lanes), plus the two Limber terms, in the plain
    loops' operations.

    Parameters: i; ks, kk: the multipoles; nchi; y, Fy: as there; real_coverH0; bmag: gbmag(0, i); apiv,
        invgf2piv: bin i's pivot and 1/D(a_piv)^2; plin_args: p_lin_args(); vres [nbins][LNL][>=nchi]
        (row i written); dlnk; CLnl, CLlin [nbins][LNL]; Cl [nbins][>=LNL] (row i written).
    Returns: nothing.
    """
    # The z cell of p_lin's read is the same for the whole call: found once. A multipole's nodes go in passes (the
    # logarithms; the cells and the table's entries into work rows; the bilinear reads as a plain loop; the
    # exponentials; the integrand's factors as a plain loop), each value by the plain loop's and p_lin's operations.
    lnPL, nk, nz, log10k_min, log10k_inv_dx, nseg, seg_start, seg_xmin, seg_inv_dx, coverH0 = plin_args
    c3 = coverH0 * coverH0 * coverH0
    z = 1.0 / apiv - 1.0
    j = _piecewise_index_nb(z, nseg, seg_start, seg_xmin, seg_inv_dx, nz)
    zj = lnPL[nk, j]
    zj1 = lnPL[nk, j+1]
    dy = (z - zj) / (zj1 - zj)
    lk = np.empty(nchi)
    x0 = np.empty(nchi)
    x1 = np.empty(nchi)
    t00 = np.empty(nchi)
    t01 = np.empty(nchi)
    t10 = np.empty(nchi)
    t11 = np.empty(nchi)
    pl = np.empty(nchi)
    bits = np.empty(nchi, dtype=np.int64)
    for k in range(ks, kk):
        ell_prefactor = k * (k + 1.)
        for q in range(nchi):
            lk[q] = math.log10(y[i, k, q]*real_coverH0 / coverH0)
        for q in range(nchi):
            c = int((lk[q] - log10k_min) * log10k_inv_dx)
            if c < 0:
                c = 0
            if c > nk - 2:
                c = nk - 2
            x0[q] = lnPL[c, nz]
            x1[q] = lnPL[c+1, nz]
            t00[q] = lnPL[c, j]
            t01[q] = lnPL[c, j+1]
            t10[q] = lnPL[c+1, j]
            t11[q] = lnPL[c+1, j+1]
        for q in range(nchi):
            dx = (lk[q] - x0[q]) / (x1[q] - x0[q])
            pl[q] = ((1-dx)*(1-dy) * t00[q]
                     + (1-dx)*dy * t01[q]
                     + dx*(1-dy) * t10[q]
                     + dx*dy * t11[q])
        accel.exp_row(pl, bits)
        for q in range(nchi):
            ty = y[i, k, q]
            k1cH0 = ty*real_coverH0
            F = Fy[i, 0, k, q] + Fy[i, 1, k, q] + \
                bmag*ell_prefactor*Fy[i, 2, k, q]/(ty*ty)
            vres[i, k, q] = F*F*(k1cH0*k1cH0*k1cH0) * \
                (pl[q] / c3)*invgf2piv
    for k in range(ks, kk):
        tcl = _simd_array_sum_nb(vres[i, k], nchi)
        Cl[i, k] = tcl * dlnk * 2. / math.pi + CLnl[i, k] - CLlin[i, k]


# From pycosmolike/legacy/cosmolike/cosmo2D.py
@accel.njit
def _cfftlog_ells_p2_list_nb(SIZE1, SIZE2, ks, kmax, Nx, done, act, Fy, idx):
    """Numba kernel that lists the rows (i, j, k) _cfftlog_ells_p2_rows transforms, in the plain loop's order: every
    row i not done, component j, and multipole k = ks..kmax-1 whose slot is active; an inactive slot's
    Fy[i][j][k][:Nx] is set to zero instead.

    Parameters: SIZE1, SIZE2, ks, kmax, Nx; done [SIZE1], act [SIZE1][SIZE2] (int64); Fy: as cfftlog_ells_p2's;
        idx [>= SIZE1*SIZE2*(kmax-ks)][3] (int64), written.
    Returns: the number of rows listed.
    """
    n = 0
    for i in range(SIZE1):
        if done[i] != 0:
            continue
        for j in range(SIZE2):
            for k in range(ks, kmax):
                if act[i, j] == 0:
                    for q in range(Nx):
                        Fy[i, j, k, q] = 0.0
                    continue
                idx[n, 0] = i
                idx[n, 1] = j
                idx[n, 2] = k
                n += 1
    return n
