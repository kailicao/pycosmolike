"""The halo model's kernels: the mass function, bias, concentration, NFW profile, the 1-halo sums of the HOD galaxy
spectra, and the halo-model covariance's moments, response, and trispectrum.

The kernels of the translation's modules (`pycosmolike/_translated/`, the module named above each), in their
operations: array-in, array-out functions with no state. The translation's modules import them from here.

"""

import math

import numpy as np

from pycosmolike.kernels import _accel
from pycosmolike.kernels.background import (_sigma2_field_read_nb)

CONCENTRATION_BHATTACHARYA_2013 = 0  # halo.py's CONCENTRATION_BHATTACHARYA_2013
HALO_BIAS_SHETH_MO_TORMEN_2001 = 1  # halo.py's HALO_BIAS_SHETH_MO_TORMEN_2001
HMF_TINKER_2008 = 1  # halo.py's HMF_TINKER_2008
NFW_TASY = 50.0  # halo.py's NFW_TASY
delta_c = 1.686  # halo.py's delta_c


# From pycosmolike/_translated/cosmolike/halo.py
@_accel.njit
def _hb1nu_core_nb(nu, p):
    """Numba twin of hb1nu_core, for kernels: the same formulas and operations, with the coefficients packed in an
    array.

    Parameters: nu, the peak height; p [11], hb1nu_params' model, ALPHA, pa, dca, BETA, GAMMA, SMT_A, SMT_SA,
        SMT_SAB, SMT_BC, SMT_INV, in that order.
    Returns: b(nu).
    """
    if p[0] == HALO_BIAS_SHETH_MO_TORMEN_2001:
        x = p[6]*nu*nu
        xc = math.pow(x, 0.6)
        return 1.0 + p[10]*(p[7]*x + p[8]*math.pow(x, 0.4)
                            - xc/(xc + p[9]))

    nu_alpha = math.pow(nu, p[2])
    nu_beta = math.pow(nu, 1.5)
    nu_gamma = math.pow(nu, 2.4)
    return 1.0 - p[1] * nu_alpha / (nu_alpha + p[3]) \
        + p[4] * nu_beta + p[5] * nu_gamma


@_accel.njit
def _fnu_core_nb(nu, p):
    """Numba twin of fnu_core, for kernels: the same formulas and operations, with the parameters packed in an
    array.

    Parameters: nu, the peak height; p [10], fnu_params' model, alpha, beta, gamma, phi, eta, t08_amp, t08_q, t08_b,
        t08_c, in that order.
    Returns: f(nu).
    """
    if p[0] == HMF_TINKER_2008:
        sigma = delta_c/nu
        return p[6]*(math.pow(sigma/p[8], -p[7]) + 1.0) * \
            math.exp(-p[9]/(sigma*sigma))/nu

    return p[1]*(1. + math.pow(p[2]*nu, -2*p[4]))*math.pow(nu, 2*p[5]) * \
        math.exp(-p[3]*nu*nu/2.)


@_accel.njit
def _conc_nb(model, variance_table, lnm0, lnm1, dlnm, amin, da, nmass, na, m, a):
    """Numba twin of conc, for kernels: the same fits and operations; the cb variance is read through
    _sigma2_field_read_nb, as sigma2 reads it (exp of the table value, times a twice).

    Parameters: model, like.halo_model[2] (BHATTACHARYA_2013 or DUFFY_2008, checked by the caller);
        variance_table [na][nmass], the cb ln(sigma^2/a^2) table; lnm0 ... na, its grid fields; m, the mass; a, the
        scale factor.
    Returns: c, dimensionless.
    """
    c = 0.0
    if model == CONCENTRATION_BHATTACHARYA_2013:
        variance = math.exp(_sigma2_field_read_nb(variance_table, lnm0, lnm1, dlnm, amin, da, nmass, na,
                                                         m, a))*a*a
        variance1 = math.exp(_sigma2_field_read_nb(variance_table, lnm0, lnm1, dlnm, amin, da, nmass, na,
                                                          m, 1.0))*1.0*1.0
        growth_cb = math.sqrt(variance/variance1)
        nu = delta_c/math.sqrt(variance)
        c = 9.0*math.pow(nu, -0.29)*math.pow(growth_cb, 1.15)
    else:
        c = 10.14*math.pow(m/2.0e12, -0.081)*math.pow(a, 1.01)
    return c


@_accel.njit
def _nfw_pos_nb(lim0, inv_spacing, n_nodes, lnt):
    """Numba twin of nfw_pos: (i, frac) of ln t on the nfw_ grid, the same clamps and operations."""
    pos = (max(lnt, lim0) - lim0)*inv_spacing
    i = int(pos)
    if i > n_nodes - 2:
        i = n_nodes - 2
    frac = pos - i
    return i, frac


@_accel.njit
def _nfw_um_nb(tab, lim0, inv_spacing, n_nodes, c, x, lnx, ln1c):
    """Numba twin of nfw_um, for kernels: the same table reads, series and operations (each a*b + c rounded twice,
    as the Python reference does).

    Parameters: tab [2][n_nodes], nfw_.tab (f and G); lim0, nfw_.lim[0]; inv_spacing, n_nodes, nfw_'s fields;
        c, x, lnx, ln1c, as nfw_um.
    Returns: u m(c).
    """
    tab_f = tab[0]
    tab_G = tab[1]
    lnxu = lnx + ln1c
    xu = (1.0 + c)*x
    fu = Gu = Gx = 0.0
    if xu <= NFW_TASY:
        iu, frac_u = _nfw_pos_nb(lim0, inv_spacing, n_nodes, lnxu)
        ix, frac_x = _nfw_pos_nb(lim0, inv_spacing, n_nodes, lnx)
        Gu = frac_u*(tab_G[iu + 1] - tab_G[iu]) + tab_G[iu]
        fu = frac_u*(tab_f[iu + 1] - tab_f[iu]) + tab_f[iu]
        Gx = frac_x*(tab_G[ix + 1] - tab_G[ix]) + tab_G[ix]
    else:
        v = 1.0/(xu*xu)
        fu = (1.0 - 2.0*v*(1.0 - 12.0*v*(1.0 - 30.0*v*(1.0 - 56.0*v))))/xu
        Gu = v*(1.0 - 6.0*v*(1.0 - 20.0*v*(1.0 - 42.0*v*(1.0 - 72.0*v)))) + lnxu
        if x <= NFW_TASY:
            ix, frac_x = _nfw_pos_nb(lim0, inv_spacing, n_nodes, lnx)
            Gx = frac_x*(tab_G[ix + 1] - tab_G[ix]) + tab_G[ix]
        else:
            w = 1.0/(x*x)
            Gx = w*(1.0 - 6.0*w*(1.0 - 20.0*w*(1.0 - 42.0*w*(1.0 - 72.0*w)))) + lnx
    gu = Gu - lnxu
    sin_half = math.sin(0.5*c*x)
    return (Gx - Gu + ln1c) + 2.0*gu*sin_half*sin_half + (fu - 1.0/xu)*math.sin(c*x)


@_accel.njit_inline
def _nfw_pos4_lane_nb(lim0, inv_spacing, last_cell, lnt):
    """One lane of nfw_pos4: (i, frac) of ln t, with max_pd's, round_pd's (toward zero), and min_pd's operations;
    last_cell is float(n_nodes - 2)."""
    clamped = lnt if lnt > lim0 else lim0     # simde_mm256_max_pd
    pos = (clamped - lim0)*inv_spacing
    trunc = np.trunc(pos)                      # simde_mm256_round_pd(TO_ZERO)
    node = trunc if trunc < last_cell else last_cell  # simde_mm256_min_pd
    return int(node), pos - node


@_accel.njit_inline
def _nfw_G_asym4_lane_nb(v, lnt):
    """One lane of nfw_G_asym4: v(1 - 6v(1 - 20v(1 - 42v(1 - 72v)))) + ln t, fused as there."""
    poly = _accel.fma(-72.0, v, 1.0)
    poly = _accel.fma(-(42.0*v), poly, 1.0)
    poly = _accel.fma(-(20.0*v), poly, 1.0)
    poly = _accel.fma(-(6.0*v), poly, 1.0)
    return _accel.fma(v, poly, lnt)


@_accel.njit_inline
def _nfw_um4_lane_nb(tab_f, tab_G, lim0, inv_spacing, last_cell, c, x, lnx, ln1c):
    """One lane of nfw_um4: u m(c) of one node, by nfw_um4's operations on that lane (the table read where
    NFW_TASY - t has its sign bit clear, the asymptotic series where it is set)."""
    lnxu = lnx + ln1c
    xu = (1.0 + c)*x
    asym_u = math.copysign(1.0, NFW_TASY - xu) < 0.0  # movemask's sign bit
    asym_x = math.copysign(1.0, NFW_TASY - x) < 0.0

    # f(xu), G(xu): nfw_pos4 and nfw_read4, or the series
    if not asym_u:
        iu, frac_u = _nfw_pos4_lane_nb(lim0, inv_spacing, last_cell, lnxu)
        Gu = _accel.fma(frac_u, tab_G[iu + 1] - tab_G[iu], tab_G[iu])
        fu = _accel.fma(frac_u, tab_f[iu + 1] - tab_f[iu], tab_f[iu])
    else:
        v = 1.0/(xu*xu)
        poly = _accel.fma(-56.0, v, 1.0)
        poly = _accel.fma(-(30.0*v), poly, 1.0)
        poly = _accel.fma(-(12.0*v), poly, 1.0)
        poly = _accel.fma(-(2.0*v), poly, 1.0)
        fu = poly/xu
        Gu = _nfw_G_asym4_lane_nb(v, lnxu)

    # G(x)
    if not asym_x:
        ix, frac_x = _nfw_pos4_lane_nb(lim0, inv_spacing, last_cell, lnx)
        Gx = _accel.fma(frac_x, tab_G[ix + 1] - tab_G[ix], tab_G[ix])
    else:
        Gx = _nfw_G_asym4_lane_nb(1.0/(x*x), lnx)

    # u m(c), section 4 of nfw_um4
    two_gu = 2.0*(Gu - lnxu)
    sin_half = math.sin((0.5*c)*x)
    sin_full = math.sin(c*x)
    g_diff = (Gx - Gu) + ln1c
    f_term = fu - 1.0/xu
    vsum = _accel.fma(two_gu*sin_half, sin_half, g_diff)
    return _accel.fma(f_term, sin_full, vsum)


@_accel.njit
def _halo_1h_coarse_nb(tab, lim0, inv_spacing, n_nodes, n_coarse, lnk_first, k_step, dlnk, nnode, same,
                       conc_a, r_a, lnr_a, ln1c_a, conc_b, r_b, lnr_b, ln1c_b, w_a, w_b, ln_coarse):
    """The coarse ln k row of the 1-halo sum of p_gm or p_gg: at each coarse node c, ln of
    sum_q u_a (w_a[q] u_b + w_b[q]), four nodes per step as the plain loop's nfw_um4 steps (per-lane partial sums
    fused, added in lane order) and a scalar tail by nfw_um (_nfw_um_nb), unfused, as there.

    Parameters: tab, nfw_.tab; lim0, inv_spacing, n_nodes, nfw_'s fields; n_coarse, lnk_first, k_step, dlnk, as in
    the plain loop; nnode, the mass nodes; same, 1 when u_b = u_a (p_gm's same_conc, and p_gg, whose sum has one
    profile: there the a set is the galaxy profile); conc_a, r_a, lnr_a, ln1c_a and conc_b, r_b, lnr_b, ln1c_b, the
    nodes' c, r_s, ln r_s, ln(1 + c) of the two profiles (b unread when same); w_a, w_b, the weights (p_gm's W1, W0;
    p_gg's W2, W1); ln_coarse, [n_coarse] output.
    Returns -1, or the first coarse node whose sum is not positive (ln_coarse filled up to it).
    """
    tab_f = tab[0]
    tab_G = tab[1]
    last_cell = float(n_nodes - 2)
    acc = np.empty(4)
    for c in range(n_coarse):
        lnk = lnk_first + (c*k_step)*dlnk
        kj = math.exp(lnk)

        for lane in range(4):
            acc[lane] = 0.0
        q = 0
        while q <= nnode - 4:
            for lane in range(4):
                p = q + lane
                um = _nfw_um4_lane_nb(tab_f, tab_G, lim0, inv_spacing, last_cell,
                                      conc_a[p], kj*r_a[p], lnk + lnr_a[p], ln1c_a[p])
                ug = um
                if not same:
                    ug = _nfw_um4_lane_nb(tab_f, tab_G, lim0, inv_spacing, last_cell,
                                          conc_b[p], kj*r_b[p], lnk + lnr_b[p], ln1c_b[p])
                acc[lane] = _accel.fma(um, _accel.fma(w_a[p], ug, w_b[p]), acc[lane])
            q += 4
        s = acc[0] + acc[1] + acc[2] + acc[3]  # simd_horizontal_sum

        while q < nnode:
            um = _nfw_um_nb(tab, lim0, inv_spacing, n_nodes, conc_a[q], kj*r_a[q], lnk + lnr_a[q], ln1c_a[q])
            ug = um
            if not same:
                ug = _nfw_um_nb(tab, lim0, inv_spacing, n_nodes, conc_b[q], kj*r_b[q], lnk + lnr_b[q], ln1c_b[q])
            s += um*(w_a[q]*ug + w_b[q])
            q += 1

        if not (s > 0):
            return c
        ln_coarse[c] = math.log(s)
    return -1


# From pycosmolike/_translated/cosmolike/covariances/halo_cov.py
@_accel.njit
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


@_accel.njit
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
            nu = 1.686/math.sqrt(math.exp(_sigma2_field_read_nb(variance_table, lnm0, lnm1, dlnm, amin, da,
                                                                       tnmass, tna, m, a[row]))*a[row]*a[row])
            bias = _hb1nu_core_nb(nu, hb[row])
            number = (mass[2, node]*_fnu_core_nb(nu, fp[row])*nu
                      * -_sigma2_field_read_nb(slope_table, lnm0, lnm1, dlnm, amin, da, tnmass, tna, m,
                                                       a[row]))
            volume2 = volume*volume
            weights[0, row, node] = number*bias*volume
            weights[1, row, node] = number*volume2
            weights[2, row, node] = number*bias*volume2
            weights[3, row, node] = weights[2, row, node]*volume
            weights[4, row, node] = weights[1, row, node]*volume2
            concentration[row, node] = _conc_nb(model, variance_table, lnm0, lnm1, dlnm, amin, da, tnmass,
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
        concentration[row, nmass] = _conc_nb(model, variance_table, lnm0, lnm1, dlnm, amin, da, tnmass, tna,
                                                  mass_min, a[row])


@_accel.njit_parallel
def _halo_moments_cov_profile_nb(k, mass, mass_min, concentration, tab, lim0, inv_spacing, n_nodes, rho_delta,
                                 profile):
    """Numba kernel of halo_moments_cov's stage 3: u(k|M) at every (a, k, M) and at the M_min completion halo (1 at
    k = 0), by the operations of the twin of u_nfw_c (halo._u_nfw_c_nb); the chunks of the plain loop only
    partition the masses, so one pass over them writes the same values. What does not depend on k is formed once:
    the halo radius of each mass, and log(1+c) and the normalization of each (a, mass). The a rows are spread over
    the threads (_accel.prange).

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
    for row in _accel.prange(na):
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
                    value = _nfw_um_nb(tab, lim0, inv_spacing, n_nodes, c, x, math.log(x),
                                            ln1c[node])/norm[node]
                profile[row, index, node] = value


@_accel.njit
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
                total = _accel.fma(u[node], weight[node], total)
            result = total
            if ntail > 0:
                partial = np.zeros(11)
                for panel in range(ntail-1, -1, -1):
                    for node in range(panel*tail_nquad, (panel+1)*tail_nquad):
                        total = _accel.fma(u[node], weight[node], total)
                    partial[ntail-1-panel] = total
                result = _halo_wynn_cov_nb(partial)
            i11[row, index] = result+completion[row]*u[nmass]


@_accel.njit_parallel
def _halo_moments_cov_pairs_nb(profile, weights, moments):
    """Numba kernel of halo_moments_cov's stage 4b: the five pair moments of each (K, Q) pair of the upper triangle
    (Q >= K, in halo_moments_cov's order: K by K, Q increasing). Each moment is one SIMD lane of the plain loop: the
    products u(K)u(Q), times u(Q), times u(K), squared, each a rounded product, then a fused multiply-add per moment
    and mass node, in increasing mass. For each a the profile is transposed once to (mass, k), and for one K the
    chains of all Q >= K advance together, mass node by mass node, over contiguous memory. The a rows are spread
    over the threads (_accel.prange).

    Parameters: profile [na][nk][nmass+1]; weights [5][na][nmass]; moments [5][na][nk(nk+1)/2], written.
    Returns: nothing.
    """
    na = profile.shape[0]
    nk = profile.shape[1]
    nmass = weights.shape[2]
    for row in _accel.prange(na):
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
                    s0[j] = _accel.fma(product, w1, s0[j])
                    s1[j] = _accel.fma(product, w2, s1[j])
                    s2[j] = _accel.fma(product*uq, w3, s2[j])
                    s3[j] = _accel.fma(product*uk, w3, s3[j])
                    s4[j] = _accel.fma(product*product, w4, s4[j])
            for j in range(count):
                moments[0, row, offset+j] = s0[j]
                moments[1, row, offset+j] = s1[j]
                moments[2, row, offset+j] = s2[j]
                moments[3, row, offset+j] = s3[j]
                moments[4, row, offset+j] = s4[j]
            offset += count


# From pycosmolike/_translated/cosmolike/covariances/non_gaussian_cov.py
@_accel.njit
def _halo_response_cov_nb(growth_coefficient, dilation_coefficient, fractional, inputs, output):
    """Numba kernel of halo_response_cov's loop: one SIMD lane of the plain loop per point (fnmadd as
    fma(-dilation, slope, growth), then one fused multiply-add), in its operations and order.

    Parameters: growth_coefficient, dilation_coefficient, fractional; inputs [6][npoint]; output [2][npoint],
        written.
    Returns: nothing.
    """
    npoint = inputs.shape[1]
    for point in range(npoint):
        i11_squared = inputs[2, point]*inputs[2, point]
        p2h = i11_squared*inputs[0, point]
        phalo = p2h+inputs[3, point]
        coefficient = _accel.fma(-dilation_coefficient, inputs[5, point], growth_coefficient)
        response = _accel.fma(coefficient, p2h, inputs[4, point])
        if fractional:
            fraction = response/phalo
            response = fraction*inputs[1, point]
        output[0, point] = phalo
        output[1, point] = response


@_accel.njit
def _halo_trispectrum_cov_nb(pk, i11, moments, tree, terms):
    """Numba kernel of halo_trispectrum_cov's loop: one SIMD lane of the plain loop per point, the same products
    and sums in the same order.

    Parameters: pk [2][npoint]; i11 [2][npoint]; moments [5][npoint]; tree [3][npoint]; terms [5][npoint], written.
    Returns: nothing.
    """
    npoint = pk.shape[1]
    for point in range(npoint):
        i_product = i11[0, point]*i11[1, point]
        biased_pk = pk[0, point]*i11[0, point]
        left13 = biased_pk*moments[2, point]
        biased_pq = pk[1, point]*i11[1, point]
        right13 = biased_pq*moments[3, point]
        terms[0, point] = moments[4, point]
        partitions13 = left13+right13
        terms[1, point] = 2.0*partitions13
        i12_squared = moments[1, point]*moments[1, point]
        two_i12_squared = 2.0*i12_squared
        terms[2, point] = two_i12_squared*tree[0, point]
        three_halo_weight = moments[1, point]*i_product
        four_partitions = 4.0*three_halo_weight
        terms[3, point] = four_partitions*tree[1, point]
        four_halo_weight = i_product*i_product
        terms[4, point] = four_halo_weight*tree[2, point]
