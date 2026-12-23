"""The Limber integrals at the quadrature nodes: weights, P at the nodes, the sums, the RSD kernel, and the tables'
fills.

The translation's Numba kernels (of the module in `pycosmolike/_translated/` named above each), in their
operations: array-in, array-out functions with no state, the twins each kernel inlines included. The translation's
modules import them from here.

"""

import math

import numpy as np

from pycosmolike.kernels import _accel
from pycosmolike.kernels.background import (_a_chi_nb, _bisect_index_nb, _p_zcell_nb,
                                            _piecewise_index_nb)
from pycosmolike.kernels.splines import (_spline_coeffs_uniform_nb)
from pycosmolike.kernels.tracers import (_IA_A1_Z1_nb, _IA_A2_Z1_nb, _IA_BTA_Z1_nb,
                                         _W_RSD_point_nb, _W_gal_nb,
                                         _W_kappa_nb, _W_mag_nb,
                                         _W_source_nb, _gb1_nb, _gbmag_nb)
from pycosmolike.kernels.background import (_chi_all_nb, _norm_growfac_all_nb)

CN_A = 0  # cosmo2D.py's CN_A
CN_FK = 2  # cosmo2D.py's CN_FK
CN_GROWFAC = 3  # cosmo2D.py's CN_GROWFAC
CN_HOVERH0 = 4  # cosmo2D.py's CN_HOVERH0
CN_DCHIDA = 5  # cosmo2D.py's CN_DCHIDA
CN_WT = 1  # cosmo2D.py's CN_WT


# From pycosmolike/_translated/cosmolike/cosmo2D.py
@_accel.njit
def _limber_fill_interp_rows_nb(nrow, tab, out, lmin, lmax, ln_ell, a, inv_dx, n):
    """Numba kernel of limber_fill_interp for nrow tables on one grid (the fills of every pair of a probe): the cell
    and fraction of each multipole computed once, as _limber_fill_interp_nb computes them (its vector loop's lane
    operations for the multipoles it takes four at a time, its scalar tail's for the rest), then every row read with
    them, in its operations; each output value is the one a call of limber_fill_interp on that row gives.

    Parameters: nrow; tab [nrow][n], out [nrow][>=lmax] (written at lmin..lmax-1); lmin, lmax, ln_ell, a, inv_dx, n: as
        limber_fill_interp's.
    Returns: nothing.
    """
    m = lmax - lmin
    if m <= 0:
        return
    cell = np.empty(m, dtype=np.int64)
    frac = np.empty(m)
    vmax_idx = float(n - 2)
    l = lmin
    while l <= lmax - 4:  # the vector loop's lanes
        for j in range(4):
            vr = (ln_ell[l + j] - a) * inv_dx
            vi = math.floor(vr)
            mx = vi if vi > 0.0 else 0.0
            vicdb = mx if mx < vmax_idx else vmax_idx
            frac[l + j - lmin] = vr - vicdb
            cell[l + j - lmin] = int(vicdb)
        l += 4
    nvec = l - lmin
    while l < lmax:  # the scalar tail
        r = (ln_ell[l] - a) * inv_dx
        i = int(math.floor(r))
        ic = 0 if i < 0 else (n - 2 if i >= n - 1 else i)
        frac[l - lmin] = r - ic
        cell[l - lmin] = ic
        l += 1
    for q in range(nrow):
        for u in range(nvec):
            ic = cell[u]
            v0 = tab[q, ic]
            v1 = tab[q, ic + 1]
            out[q, lmin + u] = _accel.fma(frac[u], v1 - v0, v0)
        for u in range(nvec, m):
            ic = cell[u]
            t = frac[u]
            out[q, lmin + u] = tab[q, ic] + t * (tab[q, ic + 1] - tab[q, ic])


# From pycosmolike/_translated/cosmolike/cosmo2D.py
@_accel.njit
def _limber_source_weights_nb(npts, a_, fK_, hoh0_, gf_, nsrc, WC, Omega_m, nz_args, gt_args, ia_args):
    """Numba kernel of the Limber functions' loop over one node set and the source bins (C_ss_tomo_limber_work;
    C_gs_tomo_limber_work per lens bin): WC[0..4][b][p] = W_kappa, W_source, IA_A1_Z1, IA_A2_Z1, IA_BTA_Z1, through
    their twins, in the plain loops' operations.

    Parameters: npts; a_, fK_, hoh0_, gf_ [>=npts]: the nodes' CN_A, CN_FK, CN_HOVERH0, CN_GROWFAC rows; nsrc, the
        source bins; WC [>=5][nsrc][>=npts], written; Omega_m; nz_args, gt_args, ia_args: the twins' arguments
        (nz_source_photoz_args, g_tomo_args, IA_args).
    Returns: True, or False (nothing written) when a scale factor is outside (0, 1), the plain functions' fatal error.
    """
    for p in range(npts):
        a = a_[p]
        if not (a > 0) or not (a < 1):
            return False
    for p in range(npts):
        a = a_[p]
        fK = fK_[p]
        hoh0 = hoh0_[p]
        gf = gf_[p]
        for b in range(nsrc):
            WC[0, b, p] = _W_kappa_nb(a, fK, b, Omega_m, gt_args)
            WC[1, b, p] = _W_source_nb(a, b, hoh0, nz_args)
            WC[2, b, p] = _IA_A1_Z1_nb(a, gf, b, ia_args)
            WC[3, b, p] = _IA_A2_Z1_nb(a, gf, b, ia_args)
            WC[4, b, p] = _IA_BTA_Z1_nb(a, gf, b, ia_args)
    return True


# From pycosmolike/_translated/cosmolike/cosmo2D.py
@_accel.njit
def _limber_p_nodes_nb(nbin, npts, cn, lx, nell, pivot, apiv, invgf2, args, out, split_log=False):
    """Numba kernel of the Limber functions' loops over the nodes that read P(k, a) at the node's Limber wavenumbers
    k = (l + 1/2)/f_K (C_gg_tomo_limber_work, C_gs_tomo_limber_work, C_ss_tomo_limber_work): out[zl][i][p] =
    P((lx[i] + 0.5)/f_K, a) with a the node's scale factor, or, with pivot, gf^2 invgf2[zl] P(k, apiv[zl]) (the
    separable linear term), through the twins of p_lin_at_a and p_nonlin_at_a, in the plain loops' operations.

    Parameters: nbin; npts, cn: the nodes (cosmo_nodes_stack); lx [nell]; pivot (bool); apiv, invgf2 [nbin] (read
        with pivot); args: p_at_a_args; out [nbin][>=nell][>=npts_max], written; split_log (bool, False by default:
        the plain loops' operations): log10 k as log10(l + 1/2) - log10(f_K c/H0), the first taken once per
        multipole and the second once per node, in place of a logarithm per multipole and node (the classes'
        choice: within the tolerance, docs/speed.md, Dec 17, 2026).
    Returns: nothing.
    """
    # A node's multipoles in passes (the logarithms; the cells and the table's entries into work rows; the bilinear
    # reads as a plain loop; the exponentials), each value by the operations of p_lin_at_a's and p_nonlin_at_a's read.
    table, nk, nz, log10k_min, inv_dx, coverH0, nseg, seg_start, seg_xmin, seg_inv_dx = args
    c3 = coverH0 * coverH0 * coverH0
    lk = np.empty(nell)
    x0 = np.empty(nell)
    x1 = np.empty(nell)
    t00 = np.empty(nell)
    t01 = np.empty(nell)
    t10 = np.empty(nell)
    t11 = np.empty(nell)
    ln = np.empty(nell)
    bits = np.empty(nell, dtype=np.int64)
    log_ell = np.empty(nell, dtype=np.float64)
    if split_log:
        for i in range(nell):
            log_ell[i] = math.log10(lx[i] + 0.5)
    for zl in range(nbin):
        for p in range(npts[zl]):
            fK = cn[zl, CN_FK, p]
            if pivot:
                j, dy = _p_zcell_nb(apiv[zl], args)
            else:
                j, dy = _p_zcell_nb(cn[zl, CN_A, p], args)
            if split_log:
                log_dist = math.log10(fK * coverH0)
                for i in range(nell):
                    lk[i] = log_ell[i] - log_dist
            else:
                for i in range(nell):
                    lk[i] = math.log10((lx[i] + 0.5)/fK / coverH0)
            for i in range(nell):
                c = int((lk[i] - log10k_min) * inv_dx)
                if c < 0:
                    c = 0
                if c > nk - 2:
                    c = nk - 2
                x0[i] = table[c, nz]
                x1[i] = table[c+1, nz]
                t00[i] = table[c, j]
                t01[i] = table[c, j+1]
                t10[i] = table[c+1, j]
                t11[i] = table[c+1, j+1]
            for i in range(nell):
                dx = (lk[i] - x0[i]) / (x1[i] - x0[i])
                ln[i] = ((1-dx)*(1-dy) * t00[i]
                         + (1-dx)*dy * t01[i]
                         + dx*(1-dy) * t10[i]
                         + dx*dy * t11[i])
            _accel.exp_row(ln, bits)
            if pivot:
                gf = cn[zl, CN_GROWFAC, p]
                f = gf*gf*invgf2[zl]
                for i in range(nell):
                    out[zl, i, p] = f*(ln[i] / c3)
            else:
                for i in range(nell):
                    out[zl, i, p] = ln[i] / c3


# From pycosmolike/_translated/cosmolike/cosmo2D.py
@_accel.njit
def _limber_lens_weights_nb(nbin, npts, cn, WB, Omega_m, nz_args, gl_args, b_args):
    """Numba kernel of the Limber functions' loop over the lens nodes (C_gs_tomo_limber_work, C_gg_tomo_limber_work):
    WB[0..3][zl][p] = W_gal, W_mag, gb1, gbmag at each node, through their twins, in the plain loops' operations.

    Parameters: nbin; npts [nbin], cn [nbin][CN_NPARAMS][npts_max]: the nodes (cosmo_nodes_stack); WB
        [>=4][nbin][>=npts_max], written; Omega_m; nz_args, gl_args, b_args: the twins' arguments
        (nz_lens_photoz_args, g_lens_args, bias_args).
    Returns: True, or False (nothing written) when a scale factor is outside (0, 1), W_gal's and W_mag's fatal error
        (the caller then runs the plain loop, which reports it).
    """
    for zl in range(nbin):
        for p in range(npts[zl]):
            a = cn[zl, CN_A, p]
            if not (a > 0) or not (a < 1):
                return False
    for zl in range(nbin):
        for p in range(npts[zl]):
            a = cn[zl, CN_A, p]
            z = 1.0/a - 1.0
            WB[0, zl, p] = _W_gal_nb(a, zl, cn[zl, CN_HOVERH0, p], nz_args)
            WB[1, zl, p] = _W_mag_nb(a, cn[zl, CN_FK, p], zl, Omega_m, gl_args)
            WB[2, zl, p] = _gb1_nb(z, zl, b_args)
            WB[3, zl, p] = _gbmag_nb(z, zl, b_args)
    return True


# From pycosmolike/_translated/cosmolike/cosmo2D.py
@_accel.njit
def _limber_coarse_to_dense_nb(nrow, ncoarse, nell, hc, inv_hc, qidx, qdel, tabc, cspl, table):
    """Numba kernel of C_ss_tomo_limber's and C_gs_tomo_limber's loops that read their coarse tables onto the dense
    grid: per row, the natural spline's coefficients (_spline_coeffs_uniform_nb, spline_coeffs_uniform's
    twin), then the cubic at every dense node, in the plain loops' operations.

    Parameters: nrow, ncoarse, nell; hc, inv_hc: the coarse spacing in ln l and its inverse; qidx, qdel [nell]: each
        dense node's coarse cell and offset; tabc [nrow][ncoarse]; cspl [nrow][ncoarse], written; table
        [nrow][>=nell], written.
    Returns: nothing.
    """
    scratch = np.empty(ncoarse)
    for nz in range(nrow):
        _spline_coeffs_uniform_nb(tabc[nz], ncoarse, hc, cspl[nz], scratch)
    for nz in range(nrow):
        for i in range(nell):
            j = qidx[i]
            b = ((tabc[nz, j+1] - tabc[nz, j])*inv_hc
                 - hc*(cspl[nz, j+1] + 2.0*cspl[nz, j])/3.0)
            d = (cspl[nz, j+1] - cspl[nz, j])/(3.0*hc)
            table[nz, i] = tabc[nz, j] + qdel[i]*(b + qdel[i]*(cspl[nz, j] + qdel[i]*d))


# From pycosmolike/_translated/cosmolike/cosmo2D.py
def int_for_C_ss_tomo_limber_tatt_BB_core(PK: float, WK1: float, WK2: float, WS1: float, WS2: float, C11: float,
                                          C12: float, C21: float, C22: float, bta1: float, bta2: float, tt: float,
                                          ta: float, mix: float) -> float:
    """The TATT shear-shear BB integrand at one quadrature node (zero for NLA).

    Translates: cosmolike/cosmo2D.c#int_for_C_ss_tomo_limber_tatt_BB_core (3ab49b0)

    Parameters:
      PK   - P_delta(k, a): NL MPS (unused but kept for API consistency)
      WK1  - W_kappa(a, fK, n1): convergence kernel (unused, no tree level)
      WK2  - W_kappa(a, fK, n2): convergence kernel (unused, no tree level)
      WS1  - W_source(a, n1, h/h0): source distribution, bin 1
      WS2  - W_source(a, n2, h/h0): source distribution, bin 2
      C11  - IA_A1(a, D, n1): linear tidal alignment amplitude, bin 1
      C12  - IA_A1(a, D, n2): linear tidal alignment amplitude, bin 2
      C21  - IA_A2(a, D, n1): quadratic tidal alignment amplitude, bin 1
      C22  - IA_A2(a, D, n2): quadratic tidal alignment amplitude, bin 2
      bta1 - IA_BTA(a, D, n1): density weighting of tidal field, bin 1
      bta2 - IA_BTA(a, D, n2): density weighting of tidal field, bin 2
      tt   - g4 * P_tt_BB(k): tidal-tidal BB one-loop kernel (FPTIA.tab[1])
      ta   - g4 * P_ta_BB(k): tidal-alignment BB kernel (FPTIA.tab[5])
      mix  - g4 * P_mix_BB(k): mixed BB one-loop kernel (FPTIA.tab[9])

    Returns:
      the BB integrand value at one quadrature node (no dchida/fK^2
      amplitude and no quadrature weight - the caller applies both)
    """
    # The quadratic terms (C lines 2487-2490; inline in C, for vectorization).
    ans = WS1*WS2*(C11*C12*bta1*bta2*ta
                   - 5.*(C11*bta1*C22+C12*bta2*C21)*mix
                   + 25.*C21*C22*tt)
    return ans


_int_for_C_ss_tomo_limber_tatt_BB_core_nb = _accel.njit_inline(int_for_C_ss_tomo_limber_tatt_BB_core)


# From pycosmolike/_translated/cosmolike/cosmo2D.py
def int_for_C_ss_tomo_limber_tatt_EE_core(PK: float, WK1: float, WK2: float, WS1: float, WS2: float, C11: float,
                                          C12: float, C21: float, C22: float, bta1: float, bta2: float, tt: float,
                                          ta_dE1: float, ta_dE2: float, ta: float, mixA: float, mixB: float,
                                          mixEE: float) -> float:
    """The TATT shear-shear EE integrand at one quadrature node.

    Translates: cosmolike/cosmo2D.c#int_for_C_ss_tomo_limber_tatt_EE_core (3ab49b0)

    Parameters:
      PK     - P_delta(k, a): nonlinear matter power spectrum
      WK1    - W_kappa(a, fK, n1): lensing convergence kernel, bin 1
      WK2    - W_kappa(a, fK, n2): lensing convergence kernel, bin 2
      WS1    - W_source(a, n1, h/h0): source distribution, bin 1
      WS2    - W_source(a, n2, h/h0): source distribution, bin 2
      C11    - IA_A1(a, D, n1): linear tidal alignment amplitude, bin 1
      C12    - IA_A1(a, D, n2): linear tidal alignment amplitude, bin 2
      C21    - IA_A2(a, D, n1): quadratic tidal alignment amplitude, bin 1
      C22    - IA_A2(a, D, n2): quadratic tidal alignment amplitude, bin 2
      bta1   - IA_BTA(a, D, n1): density weighting of tidal field, bin 1
      bta2   - IA_BTA(a, D, n2): density weighting of tidal field, bin 2
      tt     - g4 * P_tt(k): tidal-tidal one-loop kernel (FPTIA.tab[0])
      ta_dE1 - g4 * P_ta_dE1(k): tidal-density E-mode kernel (FPTIA.tab[2])
      ta_dE2 - g4 * P_ta_dE2(k): tidal-density E-mode kernel (FPTIA.tab[3])
      ta     - g4 * P_ta(k): tidal-alignment one-loop kernel (FPTIA.tab[4])
      mixA   - g4 * P_mixA(k): mixed A one-loop kernel (FPTIA.tab[6])
      mixB   - g4 * P_mixB(k): mixed B one-loop kernel (FPTIA.tab[7])
      mixEE  - g4 * P_mixEE(k): mixed EE one-loop kernel (FPTIA.tab[8])

    Returns:
      the EE integrand value at one quadrature node (no dchida/fK^2
      amplitude and no quadrature weight - the caller applies both)
    """
    # The expanded product (C lines 2424-2432; inline in C, for vectorization).
    ans = (WK1*WK2*PK
           - WS1*WK2*(C11*PK + C11*bta1*(ta_dE1+ta_dE2) - 5*C21*(mixA+mixB))
           - WS2*WK1*(C12*PK + C12*bta2*(ta_dE1+ta_dE2) - 5*C22*(mixA+mixB))
           + WS1*WS2*(C11*C12*PK
                      + C11*C12*(bta1*bta2*ta + (bta1+bta2)*(ta_dE1+ta_dE2))
                      - 5.*(C11*C22 + C12*C21)*(mixA+mixB)
                      - 5.*(C11*bta1*C22+C12*bta2*C21)*mixEE
                      + 25.*C21*C22*tt))
    return ans


_int_for_C_ss_tomo_limber_tatt_EE_core_nb = _accel.njit_inline(int_for_C_ss_tomo_limber_tatt_EE_core)


# From pycosmolike/_translated/cosmolike/cosmo2D.py
# Two callers. The classes (TwoPoint._ss_work) call it with NLA or no alignments only, and its TATT terms then read
# zeros. The translation's engine (C_ss_tomo_limber_work) calls it with TATT too, for the classes as well, whose TATT
# spectra run there; its TATT terms are then the model's.
@_accel.njit
def _C_ss_tomo_limber_sum_nb(nell, NSIZE, z1_of, z2_of, npts, cn, lx, WC, KIA, table):
    """Numba kernel of C_ss_tomo_limber_work's main loop without halo-model IA: the Limber sums of EE and BB over the
    nodes, in increasing p, through the twins of the integrand cores, as the plain loop adds them. Each sum in two
    passes: the nodes' terms into work rows by the plain loop's operations, then added in increasing p.

    Parameters: nell, NSIZE; z1_of, z2_of [NSIZE]: Z1 and Z2 of each pair; npts and cn [CN_NPARAMS][npts]: the
        nodes; lx [nell]; WC [5][nsource][>=npts]; KIA [11][nell][>=npts]; table [2][NSIZE][nell], written.
    Returns: nothing.
    """
    tEE = np.empty(max(npts, 1))
    tBB = np.empty(max(npts, 1))
    for i in range(nell):
        for k in range(NSIZE):
            z1 = z1_of[k]
            z2 = z2_of[k]
            l = lx[i]
            ell = l + 0.5
            ell4 = ell*ell*ell*ell
            ell_pf = l*(l-1.)*(l+1.)*(l+2.)/ell4
            for p in range(npts):
                fK = cn[CN_FK, p]
                amp = (cn[CN_DCHIDA, p]/(fK*fK))*ell_pf
                tEE[p] = _int_for_C_ss_tomo_limber_tatt_EE_core_nb(
                    KIA[10, i, p], WC[0, z1, p], WC[0, z2, p], WC[1, z1, p], WC[1, z2, p],
                    WC[2, z1, p], WC[2, z2, p], WC[3, z1, p], WC[3, z2, p], WC[4, z1, p], WC[4, z2, p],
                    KIA[0, i, p], KIA[1, i, p], KIA[2, i, p], KIA[3, i, p],
                    KIA[4, i, p], KIA[5, i, p], KIA[6, i, p]) * amp * cn[CN_WT, p]
                tBB[p] = _int_for_C_ss_tomo_limber_tatt_BB_core_nb(
                    KIA[10, i, p], WC[0, z1, p], WC[0, z2, p], WC[1, z1, p], WC[1, z2, p],
                    WC[2, z1, p], WC[2, z2, p], WC[3, z1, p], WC[3, z2, p], WC[4, z1, p], WC[4, z2, p],
                    KIA[7, i, p], KIA[8, i, p], KIA[9, i, p]) * amp * cn[CN_WT, p]
            sEE = 0.0
            sBB = 0.0
            for p in range(npts):
                sEE += tEE[p]
                sBB += tBB[p]
            table[0, k, i] = sEE
            table[1, k, i] = sBB


# From pycosmolike/_translated/cosmolike/cosmo2D.py
def int_for_C_gs_tomo_limber_bias_oneloop_core(k: float, PK: float, g4: float, b2: float, bs2: float, b3: float,
                                               bk: float, d1d2: float, d1s2: float, d1p3: float) -> float:
    """The one-loop galaxy bias correction to the galaxy-matter spectrum at one quadrature node.

    Translates: cosmolike/cosmo2D.c#int_for_C_gs_tomo_limber_bias_oneloop_core (3ab49b0)

    Parameters:
      k    - wavenumber k = (l+0.5) / fK
      PK   - P_delta(k, a): nonlinear matter power spectrum
      g4   - D(a)^4: fourth power of the linear growth factor
      b2   - gb2(z, nl): second-order galaxy bias
      bs2  - gbs2(z, nl): tidal (s^2) galaxy bias
      b3   - gb3(z, nl): third-order galaxy bias
      bk   - gbK(z, nl): higher-derivative bias coefficient
      d1d2 - P_{delta,delta2}(k): one-loop matter-b2 correlator
      d1s2 - P_{delta,s2}(k): one-loop matter-tidal correlator
      d1p3 - P_{delta,psi3}(k): one-loop matter-b3 correlator

    Returns:
      the one-loop galaxy bias correction at one quadrature node
    """
    # (C line 3781)
    return 0.5*g4*(b2*d1d2 + bs2*d1s2 + b3*d1p3) + (bk * k * k * PK)


_int_for_C_gs_tomo_limber_bias_oneloop_core_nb = _accel.njit_inline(int_for_C_gs_tomo_limber_bias_oneloop_core)


# From pycosmolike/_translated/cosmolike/cosmo2D.py
def int_for_C_gs_tomo_limber_tatt_core(PK: float, WK: float, WS: float, WGAL: float, WMAG: float, WRSD: float,
                                       C1: float, C2: float, BTA: float, ta_dE1: float, ta_dE2: float,
                                       mixA: float, mixB: float, b1: float, bmag: float, oneloop: float,
                                       bmag_ell_prefactor: float) -> float:
    """The galaxy-shear Limber integrand at one node (TATT, reducing to NLA), without amplitude and weight.

    Translates: cosmolike/cosmo2D.c#int_for_C_gs_tomo_limber_tatt_core (3ab49b0)

    Parameters:
      PK      - P_delta(k, a): nonlinear matter power spectrum
      WK      - W_kappa(a, fK, ns): lensing convergence kernel
      WS      - W_source(a, ns, h/h0): source galaxy distribution
      WGAL    - W_gal(a, nl, h/h0): lens galaxy distribution
      WMAG    - W_mag(a, fK, nl): magnification lensing kernel
      WRSD    - W_RSD(ell, a0, a1, nl): RSD kernel (0 if disabled)
      C1      - IA_A1(a, D, ns): linear tidal alignment amplitude
      C2      - IA_A2(a, D, ns): quadratic tidal alignment amplitude
      BTA     - IA_BTA(a, D, ns): density weighting of tidal field
      ta_dE1  - g4 * P_ta_dE1(k): tidal-density kernel (FPTIA.tab[2])
      ta_dE2  - g4 * P_ta_dE2(k): tidal-density kernel (FPTIA.tab[3])
      mixA    - g4 * P_mixA(k): mixed A kernel (FPTIA.tab[6])
      mixB    - g4 * P_mixB(k): mixed B kernel (FPTIA.tab[7])
      b1      - gb1(z, nl): linear galaxy bias
      bmag    - gbmag(z, nl): magnification bias coefficient
      oneloop - one-loop galaxy bias correction (from bias_oneloop_core)
      bmag_ell_prefactor - l*(l+1)/(l+0.5)^2: magnification ell prefactor

    Returns:
      the integrand value at one quadrature node (no dchida/fK^2 amplitude
      and no quadrature weight - the caller applies both)
    """
    # First term: delta_g_D x (delta_kappa + delta_IA)
    #             Here one-loop bias should only multiply
    #             linear part of IA (otherwise it is 2-loop)
    # Second Term: delta_RSD x (delta_kappa + delta_IA) (RSD)
    # Third Term:  delta_mu  x (delta_kappa + delta_IA) (magnification)
    # Where galaxy bias shows up? delta_g_D = b(z) x delta_m
    # For RSD delta_RSD \propto velocity divergence (not galaxy)
    # For delta_mu - magnification depends on matter
    # (C lines 3861-3874)
    IATATT = C1*BTA*(ta_dE1 + ta_dE2) - 5.0*C2*(mixA + mixB)
    IA = C1*PK + IATATT
    ft = WGAL*b1*(WK*PK - WS*IA) + WGAL*oneloop*(WK - WS*C1)
    st = WRSD*(WK*PK - WS*IA)
    tt = (WMAG*bmag_ell_prefactor*bmag)*(WK*PK - WS*IA)
    return ft + st + tt


_int_for_C_gs_tomo_limber_tatt_core_nb = _accel.njit_inline(int_for_C_gs_tomo_limber_tatt_core)


# From pycosmolike/_translated/cosmolike/cosmo2D.py
# The classes call it with the linear bias and NLA only (TATT, b2, the HOD, and RSD run the translation's engine:
# TwoPoint._gs_runs_translation), so its one-loop and TATT inputs read zeros there; kept whole, as a copy of the
# translation's kernel, so that it gives the translation's kernel's bits.
@_accel.njit
def _C_gs_tomo_limber_sum_nb(npairs, nell, zl_of, zs_of, npts, cn, lx, ell_prefactor, ell_prefactor2, WB, WC, KIA,
                             table, table_lin, do_table, do_lin):
    """Numba kernel of C_gs_tomo_limber_work's main loop, its last branch (no HOD, no halo-model IA): the Limber
    sums over the lens bin's nodes, in increasing p, through the twins of the integrand cores, as the plain loop
    adds them; the linear term reads zeros for the one-loop bias and TATT inputs, as the plain loop's ZERO. Each
    sum in two passes: the nodes' terms into a work row by the plain loop's operations, then added in increasing p.

    Parameters: npairs, nell; zl_of, zs_of [npairs]: ZL and ZS of each pair; npts, cn: the nodes of the lens bins
        (cosmo_nodes_stack); lx, ell_prefactor, ell_prefactor2 [nell]; WB [10][nlens][>=npts_max]; WC
        [5][nlens][nsource][>=npts_max]; KIA [10][nlens][nell][>=npts_max]; table, table_lin [npairs][nell], written
        when do_table, do_lin.
    Returns: nothing.
    """
    term = np.empty(cn.shape[2])
    for j in range(npairs):
        for i in range(nell):
            zl = zl_of[j]
            zs = zs_of[j]
            ell = lx[i] + 0.5
            ep = ell_prefactor[i]
            ep2 = ell_prefactor2[i]
            for o in range(2):
                if (o == 0 and not do_table) or (o == 1 and not do_lin):
                    continue
                for p in range(npts[zl]):
                    fK = cn[zl, CN_FK, p]
                    growfac = cn[zl, CN_GROWFAC, p]
                    if o == 0:
                        b2 = WB[4, zl, p]; bs2 = WB[5, zl, p]; b3 = WB[6, zl, p]; bk = WB[7, zl, p]
                        PK = KIA[0, zl, i, p]
                        mixA = KIA[2, zl, i, p]; mixB = KIA[3, zl, i, p]
                        ta_dE1 = KIA[4, zl, i, p]; ta_dE2 = KIA[5, zl, i, p]
                        d1d2 = KIA[6, zl, i, p]; d1s2 = KIA[7, zl, i, p]; d1p3 = KIA[8, zl, i, p]
                    else:
                        b2 = 0.0; bs2 = 0.0; b3 = 0.0; bk = 0.0
                        PK = KIA[9, zl, i, p]
                        mixA = 0.0; mixB = 0.0; ta_dE1 = 0.0; ta_dE2 = 0.0
                        d1d2 = 0.0; d1s2 = 0.0; d1p3 = 0.0
                    g4 = growfac*growfac*growfac*growfac
                    k = ell / fK
                    amp = (cn[zl, CN_DCHIDA, p]/(fK*fK))*ep2
                    b1l = _int_for_C_gs_tomo_limber_bias_oneloop_core_nb(k, PK, g4, b2, bs2, b3, bk, d1d2, d1s2, d1p3)
                    ans = _int_for_C_gs_tomo_limber_tatt_core_nb(PK, WC[0, zl, zs, p], WC[1, zl, zs, p],
                                                                 WB[0, zl, p], WB[1, zl, p], KIA[1, zl, i, p],
                                                                 WC[2, zl, zs, p], WC[3, zl, zs, p], WC[4, zl, zs, p],
                                                                 g4*ta_dE1, g4*ta_dE2, g4*mixA, g4*mixB,
                                                                 WB[2, zl, p], WB[3, zl, p], b1l, ep)
                    term[p] = ans*amp*cn[zl, CN_WT, p]
                sum = 0.0
                for p in range(npts[zl]):
                    sum += term[p]
                if o == 0:
                    table[j, i] = sum
                else:
                    table_lin[j, i] = sum


# From pycosmolike/_translated/cosmolike/cosmo2D.py
@_accel.njit
def _C_gg_tomo_limber_sum_nb(nbin, nell, npts, cn, ell_prefactor, WB, KG, table, table_lin, do_table, do_lin):
    """Numba kernel of C_gg_tomo_limber_work's main loop, its last branch (no HOD, no one-loop bias): the Limber
    sums over the nodes, in increasing p, as the plain loop adds them. Each sum in two passes: the nodes' terms into
    a work row by the plain loop's operations, then added in increasing p.

    Parameters: nbin, nell; npts, cn: the nodes (cosmo_nodes_stack); ell_prefactor [nell]; WB [4][nbin][>=npts_max];
        KG [3 or 4][nbin][nell][>=npts_max]; table, table_lin [nbin][nell], written when do_table, do_lin.
    Returns: nothing.
    """
    term = np.empty(cn.shape[2])
    for zl in range(nbin):
        for i in range(nell):
            ep = ell_prefactor[i]
            for o in range(2):
                if (o == 0 and not do_table) or (o == 1 and not do_lin):
                    continue
                kg = 0 if o == 0 else 3
                for p in range(npts[zl]):
                    W = WB[0, zl, p]*WB[2, zl, p] + WB[1, zl, p]*ep*WB[3, zl, p] + KG[1, zl, i, p]
                    fK = cn[zl, CN_FK, p]
                    term[p] = KG[2, zl, i, p]*((W*W*KG[kg, zl, i, p])*cn[zl, CN_DCHIDA, p]/(fK*fK))*cn[zl, CN_WT, p]
                sum = 0.0
                for p in range(npts[zl]):
                    sum += term[p]
                if o == 0:
                    table[zl, i] = sum
                else:
                    table_lin[zl, i] = sum


# From pycosmolike/_translated/cosmolike/cosmo2D.py
@_accel.njit
def _C_gg_tomo_limber_rsd_nb(nbin, nell, npts, cn, lx, rsd, chi_a_min, WRSD, mask, nlens, a_args, nz_args,
                             chi_args, g_args):
    """Numba kernel of C_gg_tomo_limber_work's loop over (zl, i, p) without HOD and one-loop bias: the RSD kernel
    (a_chi and W_RSD through their twins) and its mask, in the plain loop's operations; the values at the first point
    are reused across multipoles when chi_0 repeats exactly (see below).

    Parameters: nbin, nell; npts [nbin] and cn [nbin][CN_NPARAMS][npts_max]: the nodes (cosmo_nodes_stack); lx
        [nell]; rsd (0 or 1); chi_a_min; WRSD, mask: KG[1], KG[2] [nbin][nell][>=npts_max], written; nlens,
        redshift.clustering_nbin (W_RSD's bin check); a_args, nz_args, chi_args, g_args: the twins' arguments
        (a_chi_args, nz_lens_photoz_args, chi_args, f_growth_args).
    Returns: True, or False when a scale factor or the bin is outside W_RSD's range (its fatal error; the caller then
        runs the plain loop, which reports it).
    """
    if rsd == 1 and nbin > nlens:
        return False
    # The first point's values (a_0 and W_RSD's n, H/H0, f there) depend on chi_0 = ell/(ell/f_K) alone, which takes
    # a few values per node (f_K or a rounding step from it): kept per node in three slots (below, at, above f_K),
    # each reused only when chi_0 is the same double, so that every value is the one the plain loop computes.
    npts_max = 0
    for zl in range(nbin):
        npts_max = max(npts_max, npts[zl])
    m_chi = np.zeros((npts_max, 3))
    m_val = np.zeros((npts_max, 3, 4))  # a_0, n0, h0, f0
    m_ok = np.zeros((npts_max, 3), dtype=np.bool_)
    # The second point's values (a_1 and W_RSD's n, H/H0, f there) are formed in stages over the nodes of one
    # multipole: for each table, the brackets node by node, its entries copied into a work row, then the
    # interpolation as a plain loop over the row, which the compiler can vectorize. Each value is formed by the
    # twins' own operations (a_chi, f_growth, nz_lens_photoz's midpoint path, hoverh0 through chi_all), written out.
    a_tab, a_nz, a_coverH0, bucket, bucket_min, bucket_inv_dx, nbucket, a_dc1 = a_args
    fine, zmin_fine, inv_dz_fine, nzbins_fine, shift, stretch, zmean = nz_args
    chi_tab, c_nseg, c_start, c_xmin, c_inv_dx, chi_nz, coverH0, c_dc1 = chi_args
    G, g_nseg, g_start, g_xmin, g_inv_dx, G_nz = g_args
    idx = np.empty(npts_max, dtype=np.int64)  # The nodes of this multipole inside the reach.
    v0 = np.empty((3, npts_max))  # n0, h0, f0 of those nodes
    x = np.empty(npts_max)  # chi_1 in the table's units, then z_1
    t = np.empty((8, npts_max))  # A table's entries at the brackets.
    a1 = np.empty(npts_max)
    f1 = np.empty(npts_max)
    n1 = np.empty(npts_max)
    h1 = np.empty(npts_max)
    for zl in range(nbin):
        m_ok[:, :] = False
        st = stretch[zl]
        sh = shift[zl]
        zm = zmean[zl]
        for i in range(nell):
            ell = lx[i] + 0.5
            n = 0
            for p in range(npts[zl]):
                fK = cn[zl, CN_FK, p]
                k = ell/fK
                WRSD[zl, i, p] = 0.0
                mask[zl, i, p] = 1.0
                if rsd == 1:
                    chi_0 = ell/k
                    chi_1 = (ell + 1.0)/k
                    if chi_1 > chi_a_min:
                        mask[zl, i, p] = 0.0
                    else:
                        slot = 1 if chi_0 == fK else (0 if chi_0 < fK else 2)
                        if not (m_ok[p, slot] and m_chi[p, slot] == chi_0):
                            a_0 = _a_chi_nb(chi_0, a_args)
                            if not (a_0 > 0) or not (a_0 < 1):
                                return False
                            n0, h0, f0 = _W_RSD_point_nb(a_0, zl, nz_args, chi_args, g_args)
                            m_chi[p, slot] = chi_0
                            m_val[p, slot, 0] = a_0
                            m_val[p, slot, 1] = n0
                            m_val[p, slot, 2] = h0
                            m_val[p, slot, 3] = f0
                            m_ok[p, slot] = True
                        v0[0, n] = m_val[p, slot, 1]
                        v0[1, n] = m_val[p, slot, 2]
                        v0[2, n] = m_val[p, slot, 3]
                        idx[n] = p
                        x[n] = chi_1
                        n += 1
            if n == 0:
                continue
            # a_1 = a_chi(chi_1).
            for q in range(n):
                chi = x[q]*a_coverH0
                x[q] = chi
                j = 0
                if a_dc1:
                    j = _bisect_index_nb(a_tab[1], a_nz, chi)
                elif chi >= a_tab[1, 0] and chi < a_tab[1, a_nz-1]:
                    b = int((chi - bucket_min)*bucket_inv_dx)
                    if b > nbucket - 1:
                        b = nbucket - 1
                    j = int(bucket[b])
                    while j > 0 and a_tab[1, j] > chi:
                        j -= 1
                    while j < a_nz-2 and a_tab[1, j+1] <= chi:
                        j += 1
                else:
                    j = 0 if (chi < a_tab[1, 0]) else a_nz-2
                t[0, q] = a_tab[1, j]
                t[1, q] = a_tab[1, j+1]
                t[2, q] = a_tab[0, j]
                t[3, q] = a_tab[0, j+1]
            bad = False
            for q in range(n):
                dy = ((x[q] - t[0, q]) /
                      (t[1, q] - t[0, q]))
                z = t[2, q] + dy*(t[3, q]-t[2, q])
                a = 1.0/(1.0+z)
                a1[q] = a
                x[q] = 1.0/a - 1.0
                if not (a > 0) or not (a < 1):
                    bad = True
            if bad:
                return False
            # f_growth(z_1).
            for q in range(n):
                j = _piecewise_index_nb(x[q], g_nseg, g_start, g_xmin, g_inv_dx, G_nz)
                t[0, q] = G[0, j]
                t[1, q] = G[0, j+1]
                t[2, q] = G[2, j]
                t[3, q] = G[2, j+1]
            for q in range(n):
                dy = (x[q] - t[0, q]) / (t[1, q] - t[0, q])
                f1[q] = t[2, q] + dy * (t[3, q] - t[2, q])
            # nz_lens_photoz(z_1, zl), the midpoint path; zero outside the fine grid.
            zhi = zmin_fine + (nzbins_fine - 1) / inv_dz_fine
            dx = 1.0 / inv_dz_fine
            for q in range(n):
                zz = (x[q] - sh - zm) / st + zm
                if zz <= zmin_fine or zz >= zhi:
                    t[0, q] = 0.0
                    t[1, q] = 0.0
                    t[2, q] = 0.0
                    t[3, q] = 0.0
                    t[4, q] = 0.0
                    t[5, q] = -1.0
                else:
                    r = (zz - zmin_fine) * inv_dz_fine
                    index = int(r)
                    t[0, q] = fine[0, zl+1, index]
                    t[1, q] = fine[0, zl+1, index+1]
                    t[2, q] = fine[1, zl+1, index]
                    t[3, q] = fine[1, zl+1, index+1]
                    t[4, q] = (r - index) * dx
                    t[5, q] = 1.0
            for q in range(n):
                delx = t[4, q]
                dy = t[1, q] - t[0, q]
                c_i = t[2, q]
                c_i1 = t[3, q]
                b = (dy * inv_dz_fine) - dx * (c_i1 + 2.0 * c_i) / 3.0
                d = (c_i1 - c_i) / (3.0 * dx)
                res = t[0, q] + delx * (b + delx * (c_i + delx * d))
                res = res / st
                n1[q] = res if t[5, q] > 0.0 else 0.0
            # hoverh0(a_1), from chi_all's derivative.
            for q in range(n):
                z = 1.0/a1[q] - 1.0
                if c_dc1:
                    j = _bisect_index_nb(chi_tab[0], chi_nz, z)
                else:
                    j = _piecewise_index_nb(z, c_nseg, c_start, c_xmin, c_inv_dx, chi_nz)
                jc = chi_nz - 3 if (j > chi_nz - 3) else j
                t[0, q] = chi_tab[0, jc]
                t[1, q] = chi_tab[0, jc+1]
                t[2, q] = chi_tab[0, jc+2]
                t[3, q] = chi_tab[1, jc]
                t[4, q] = chi_tab[1, jc+1]
                t[5, q] = chi_tab[1, jc+2]
                if jc > 0:
                    t[6, q] = chi_tab[0, jc-1]
                    t[7, q] = chi_tab[1, jc-1]
                else:  # chi_all's one-sided slope, (cj1 - cj)/(zj1 - zj): the same expression with the node itself.
                    t[6, q] = chi_tab[0, jc]
                    t[7, q] = chi_tab[1, jc]
            for q in range(n):
                a = a1[q]
                z = 1.0/a - 1.0
                dy = (z - t[0, q]) / (t[1, q] - t[0, q])
                up = (t[5, q] - t[3, q]) / (t[2, q] - t[0, q])
                down = (t[4, q] - t[7, q]) / (t[1, q] - t[6, q])
                dchidz = down + dy * (up - down)
                dchida = dchidz / coverH0 / (a * a)
                h1[q] = 1.0/((a*a)*dchida)
            # W_RSD's two terms (_W_RSD_combine_nb's operations).
            for q in range(n):
                w = (1 + 8. * ell) / ((2. * ell + 1.) * (2. * ell + 1.)) * v0[0, q] * v0[1, q] * v0[2, q]
                w -= 4. / (2 * ell + 3.) * math.sqrt((2 * ell + 1.) / (2 * ell + 3.)) * n1[q] * h1[q] * f1[q]
                WRSD[zl, i, idx[q]] = w
    return True


# From pycosmolike/_translated/cosmolike/cosmo2D.py
@_accel.njit
def _create_cosmo_nodes_nb(amin, amax, n, x, w, chi_args, G_args, out):
    """Numba kernel of create_cosmo_nodes's loop over the nodes, in its operations (gsl_integration_glfixed_point's,
    chi_all's, growfac's, and hoverh0v2's, through their twins).

    Parameters: amin, amax; n; x, w: the rule's non-negative half (the GSL table's x, w); chi_args, G_args:
        cosmo3D.chi_args(), cosmo3D.f_growth_args(); out [CN_NPARAMS][n], written.
    Returns: nothing.
    """
    m = (n + 1)//2
    half = n//2
    A = 0.5*(amax - amin)
    B = 0.5*(amax + amin)
    for p in range(n):
        if p < half:
            k = m - 1 - p
            node = -x[k]
        else:
            k = p - half
            node = x[k]
        a = B + A*node
        out[CN_A, p] = a
        out[CN_WT, p] = A*w[k]
        chi, dchida = _chi_all_nb(a, chi_args)
        out[CN_FK, p] = chi
        out[CN_GROWFAC, p] = _norm_growfac_all_nb(a, True, G_args)[0]
        out[CN_HOVERH0, p] = 1.0/((a*a)*dchida)
        out[CN_DCHIDA, p] = dchida


@_accel.njit
def _limber_fill_interp_nb(ntab, tab0, tab1, out0, out1, lmin, lmax, ln_ell, a, inv_dx, n):
    """Numba kernel of limber_fill_interp's two loops, in their operations and order: the vector loop lane by lane,
    as simde.py's intrinsics compute it (the max and min of the instructions, truncation to int32, one rounding in
    the fused multiply-add), then the scalar tail.

    Parameters: ntab (1 or 2); tab0, tab1: the tables [n] (tab1 read only when ntab is 2); out0, out1: the outputs,
        written at lmin..lmax-1; lmin, lmax, ln_ell, a, inv_dx, n: as limber_fill_interp's.
    Returns: nothing.
    """
    vmax_idx = float(n - 2)
    l = lmin
    while l <= lmax - 4:
        for j in range(4):
            vr = (ln_ell[l + j] - a) * inv_dx
            vi = math.floor(vr)
            m = vi if vi > 0.0 else 0.0  # simde_mm256_max_pd(vi, 0)
            vicdb = m if m < vmax_idx else vmax_idx  # simde_mm256_min_pd(., n - 2)
            vt = vr - vicdb
            vic = int(vicdb)  # simde_mm256_cvttpd_epi32: whole numbers in [0, n - 2]
            v0 = tab0[vic]
            v1 = tab0[vic + 1]
            out0[l + j] = _accel.fma(vt, v1 - v0, v0)
            if ntab == 2:
                v0 = tab1[vic]
                v1 = tab1[vic + 1]
                out1[l + j] = _accel.fma(vt, v1 - v0, v0)
        l += 4

    while l < lmax:
        r = (ln_ell[l] - a) * inv_dx
        i = int(math.floor(r))
        ic = 0 if i < 0 else (n - 2 if i >= n - 1 else i)
        t = r - ic
        out0[l] = tab0[ic] + t * (tab0[ic + 1] - tab0[ic])
        if ntab == 2:
            out1[l] = tab1[ic] + t * (tab1[ic + 1] - tab1[ic])
        l += 1
