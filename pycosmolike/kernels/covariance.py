"""The covariance's kernels: the Limber spectra and windows, the tree-level averages, the Gaussian Wick terms and
projections, the real-space operators, the non-Limber pair sums, the FFTLog steps, the mask variance, and the matrices'
assembly and checks.

The kernels of the translation's modules (`pycosmolike/_translated/`, the module named above each), in their
operations: array-in, array-out functions with no state. The translation's modules import them from here.

"""

import cmath
import math

import numpy as np

from pycosmolike.kernels import _accel
from pycosmolike.kernels.background import (_chi_all_nb, _p_read_nb, _p_zcell_nb)
from pycosmolike.kernels.tracers import (_gb1_nb, _gbmag_nb, _nz_lens_photoz_nb, _nz_source_photoz_nb)

_GAMMA_T = 2  # gaussian_cov.py's _GAMMA_T
_PROJECT_CHUNK = 256  # gaussian_cov.py's _PROJECT_CHUNK
_W_THETA = 3  # gaussian_cov.py's _W_THETA
_XI_MINUS = 1  # gaussian_cov.py's _XI_MINUS


# From pycosmolike/_translated/cosmolike/covariances/spectra_cov.py
@_accel.njit
def _linear_power_logk_rows_cov_nb(lnPL, nk, nz, j, dy, log10k, total_shift, log10k_min, inv_dx, coverH0, power):
    """Numba kernel of linear_power_logk_rows_cov's z slice and row loops, in the plain loops' operations, each
    row in two passes (the interpolated ln P, then its exponential with the unit factor).

    Parameters: lnPL [nk+1][nz+1], cosmology.lnPL; nk, nz, its sizes; j, dy, the z bracket and weight; log10k
        [nrow][ncol]; total_shift; log10k_min, inv_dx, the table's log10 k axis; coverH0; power [nrow][ncol], written.
    Returns: nothing.
    """
    slice = np.empty(2 * nk)
    for i in range(nk):
        slice[2*i] = lnPL[i, nz]
        slice[2*i+1] = ((1.0-dy) * lnPL[i, j]
                        + dy * lnPL[i, j+1])
    nrow = log10k.shape[0]
    ncol = log10k.shape[1]
    bits = np.empty(ncol, dtype=np.int64)
    for row in range(nrow):
        for m in range(ncol):
            lg = log10k[row, m] + total_shift
            i = int((lg - log10k_min) * inv_dx)
            if i < 0:
                i = 0
            if i > nk - 2:
                i = nk - 2
            dx = (lg - slice[2*i]) / (slice[2*i+2] - slice[2*i])
            power[row, m] = ((1.0-dx) * slice[2*i+1]
                             + dx * slice[2*i+3])
        _accel.exp_row(power[row], bits)  # a second pass over the row: ln P to P, in place
        for m in range(ncol):
            power[row, m] = (power[row, m]
                             / (coverH0
                                * coverH0
                                * coverH0))


@_accel.njit_parallel
def _tree_averages_logk_cov_nb(lnPL, nk, nz, j, dy, log10s, total_shift, log10k_min, inv_dx, coverH0, k0, k1, pk0,
                               pk1, corner, weight, pair_block, nchunk, average):
    """Parallel Numba kernel of tree_averages_logk_cov's loop over blocks of pair_block pairs: each block's power
    rows (_linear_power_logk_rows_cov_nb) into its thread's buffer, then its averages (perturbation_cov's
    _tree_averages_cov_nb, which takes the pairs four at a time), the blocks split into nchunk contiguous chunks
    spread over the threads (accel.threads), each with one buffer. Each pair's values depend only on its own row, so
    they are the serial loop's on any number of threads.

    Parameters: lnPL, nk, nz, j, dy, total_shift, log10k_min, inv_dx, coverH0: as _linear_power_logk_rows_cov_nb's;
        log10s [npair][nangle]; k0, k1, pk0, pk1 [npair], corner, weight [nangle]: as _tree_averages_cov_nb's;
        pair_block; nchunk; average [3][npair], written.
    Returns: nothing.
    """
    npair = log10s.shape[0]
    nangle = log10s.shape[1]
    nblock = (npair + pair_block - 1) // pair_block
    for chunk in _accel.prange(nchunk):
        buffer = np.empty((pair_block, nangle))
        for block in range(chunk*nblock//nchunk, (chunk+1)*nblock//nchunk):
            start = block * pair_block
            stop = min(start + pair_block, npair)
            ps = buffer[:stop-start]
            _linear_power_logk_rows_cov_nb(lnPL, nk, nz, j, dy, log10s[start:stop], total_shift, log10k_min, inv_dx,
                                           coverH0, ps)
            _tree_averages_cov_nb(k0[start:stop], k1[start:stop], pk0[start:stop],
                                                   pk1[start:stop], corner, weight, ps, average[:, start:stop])


@_accel.njit_parallel
def _limber_spectra_cov_sum_nb(window, measure, pairs, nchunk, out):
    """Numba kernel of limber_spectra_cov's radial sums: out[p][index] = the sum over nodes, in order, of
    fma(window[index][A_p][node]*window[index][B_p][node], measure[node][index], total), the arithmetic of one lane
    of the C's two-lane SIMD loop (each pair's own total; one product, then one fused multiply-add per node).

    At each multipole four pairs' sums advance together along the nodes (each still its own chain, in node order,
    its total in a local variable), so that the independent chains overlap in the processor's pipelines; the
    multipoles are split into nchunk contiguous chunks spread over the threads (_accel.prange), each chunk with its
    own row for the measure of one multipole.

    Parameters: window [nell][nfield][nnode]; measure [nnode][nell] (dchi P/f_K^2); pairs [2][npair] (int);
        nchunk; out [npair][nell], written.
    Returns: nothing.
    """
    nell = window.shape[0]
    nnode = window.shape[2]
    npair = pairs.shape[1]
    for chunk in _accel.prange(nchunk):
        weights = np.empty(nnode)
        for index in range(chunk*nell//nchunk, (chunk+1)*nell//nchunk):
            for node in range(nnode):
                weights[node] = measure[node, index]
            rows = window[index]
            pair = 0
            while pair+4 <= npair:
                left0 = rows[pairs[0, pair]]
                right0 = rows[pairs[1, pair]]
                left1 = rows[pairs[0, pair+1]]
                right1 = rows[pairs[1, pair+1]]
                left2 = rows[pairs[0, pair+2]]
                right2 = rows[pairs[1, pair+2]]
                left3 = rows[pairs[0, pair+3]]
                right3 = rows[pairs[1, pair+3]]
                total0 = 0.0
                total1 = 0.0
                total2 = 0.0
                total3 = 0.0
                for node in range(nnode):
                    weight = weights[node]
                    total0 = _accel.fma(left0[node]*right0[node], weight, total0)
                    total1 = _accel.fma(left1[node]*right1[node], weight, total1)
                    total2 = _accel.fma(left2[node]*right2[node], weight, total2)
                    total3 = _accel.fma(left3[node]*right3[node], weight, total3)
                out[pair, index] = total0
                out[pair+1, index] = total1
                out[pair+2, index] = total2
                out[pair+3, index] = total3
                pair += 4
            while pair < npair:  # the last one to three pairs, one chain at a time
                left0 = rows[pairs[0, pair]]
                right0 = rows[pairs[1, pair]]
                total0 = 0.0
                for node in range(nnode):
                    total0 = _accel.fma(left0[node]*right0[node], weights[node], total0)
                out[pair, index] = total0
                pair += 1


@_accel.njit_parallel
def _limber_spectra_cov_power_nb(nell, ell_half, geometry, anchored, growth, power_args, nchunk, power):
    """Parallel Numba kernel of limber_spectra_cov's loop over the distance nodes without RSD, the power half: at
    each node the Limber wavenumbers k = (ell+1/2)/f_K, the power there (p_lin_at_a or p_nonlin_at_a through
    their twins, the z cell once per node), and the radial measure dchi P/f_K^2, in the plain loop's operations;
    the nodes are split into nchunk contiguous chunks spread over the threads (_accel.prange), each node writing
    only its own rows.

    Parameters: nell; ell_half [nell], ell+1/2; geometry [4][nnode] (a, chi, f_K, dchi); anchored: true for
        linear == 2, the read at a = 1 times growth[node]^2; growth [nnode], D(a) (read only if anchored);
        power_args, the tuple of cosmo3D.p_at_a_args; nchunk; power [2][nnode][nell], written: [0] the measure,
        [1] the power.
    Returns: nothing.
    """
    nnode = geometry.shape[1]
    for chunk in _accel.prange(nchunk):
        for node in range(chunk*nnode//nchunk, (chunk+1)*nnode//nchunk):
            a = geometry[0, node]
            fk = geometry[2, node]
            cell, dy = _p_zcell_nb(1.0 if anchored else a, power_args)
            for index in range(nell):
                pk = _p_read_nb(ell_half[index]/fk, cell, dy, power_args)
                if anchored:
                    pk *= growth[node]*growth[node]
                power[1, node, index] = pk
                power[0, node, index] = geometry[3, node]*pk/(fk*fk)


@_accel.njit_parallel
def _limber_spectra_cov_windows_nb(ell, base, nlens, nchunk, window):
    """Numba kernel of limber_spectra_cov's window loop without RSD, for all nodes: each field's complete window at
    each multipole, density plus magnification for lens fields, the spin factor times (lensing + NLA) for source
    fields, each value by the plain loop's operations, filled in the array's order (multipole, field, node).

    Parameters: ell [nell]; base [3][nfield][nnode], the snapshot's windows; nlens; nchunk, the contiguous chunks
        of multipoles spread over the threads (_accel.prange); window [nell][nfield][nnode], written.
    Returns: nothing.
    """
    nell = ell.shape[0]
    nfield = base.shape[1]
    nnode = window.shape[2]
    for chunk in _accel.prange(nchunk):
        for index in range(chunk*nell//nchunk, (chunk+1)*nell//nchunk):
            l = ell[index]
            ell_shift = l+0.5
            magnification = l*(l+1.0)/(ell_shift*ell_shift)
            shear = (math.sqrt((l-1.0)*l*(l+1.0)*(l+2.0))
                     / (ell_shift*ell_shift))
            for field in range(nfield):
                if field < nlens:
                    for node in range(nnode):
                        window[index, field, node] = (base[0, field, node]
                                                      + magnification*base[1, field, node])
                else:
                    for node in range(nnode):
                        window[index, field, node] = (shear
                                                      * (base[1, field, node]
                                                         + base[2, field, node]))


@_accel.njit
def _fill_radial_cov_nb(nnode, nlens, amin, inv_da, lensing_front, chi_args, lens_args, source_args, bias_args,
                        efficiency, geometry, window):
    """Numba kernel of fill_radial_cov's loop over the samples, for a flat cosmology (f_K = chi) and without the
    NLA window: each sample's distances, measure, and base windows, with chi_all, nz_lens_photoz, nz_source_photoz,
    gb1, and gbmag through their twins, in the plain loop's operations and order.

    Parameters: nnode, nlens, amin: as there; inv_da, (nwindow-1)/(1-amin); lensing_front, 1.5 Omega_m; chi_args,
        lens_args, source_args, bias_args: the twins' arguments; efficiency [nfield][nwindow]; geometry [4][nnode],
        rows 1 and 2 written, row 3 multiplied by dchi/da; window [3][nfield][nnode], rows 0 and 1 written.
    Returns: -1, or the first sample with a nonpositive distance or measure (the samples before it are filled).
    """
    nfield = window.shape[1]
    for node in range(nnode):
        a = geometry[0, node]
        z = 1.0/a-1.0
        chi, dchida = _chi_all_nb(a, chi_args)
        fk = chi
        if (not (fk > 0.0)
                or not (dchida > 0.0)):
            return node
        hubble = 1.0/((a*a)*dchida)
        geometry[1, node] = chi
        geometry[2, node] = fk
        geometry[3, node] *= dchida
        position = (a-amin)*inv_da
        left = int(position)
        fraction = position-left
        prefactor = lensing_front*fk/a
        for field in range(nfield):
            g = ((1.0-fraction)*efficiency[field, left]
                 + fraction*efficiency[field, left+1])
            if field < nlens:
                window[0, field, node] = (_gb1_nb(z, field, bias_args)
                                          * (_nz_lens_photoz_nb(1./a-1, field, lens_args)*hubble))
                window[1, field, node] = (_gbmag_nb(z, field, bias_args)
                                          * prefactor*g)
            else:
                source = field-nlens
                window[0, field, node] = _nz_source_photoz_nb(1.0/a-1.0, source, source_args)*hubble
                window[1, field, node] = prefactor*g
    return -1


@_accel.njit
def _lensing_efficiency_cov_density_nb(amin, da, nlens, chi_args, lens_args, source_args, distance, density):
    """Numba kernel of lensing_efficiency_cov's grid and n(z) loops: chi(a) on the uniform-a grid (0 at a = 1) and
    n(z)/a^2 of every field, with chi, nz_lens_photoz, and nz_source_photoz through their twins, in the plain loops'
    operations (the midpoint path of the photo-z functions).

    Parameters: amin, da, nlens: as lensing_efficiency_cov's; chi_args, lens_args, source_args: the twins'
        arguments; distance [nwindow] and density [nfield][nwindow], written.
    Returns: nothing.
    """
    nfield = density.shape[0]
    nwindow = density.shape[1]
    for node in range(nwindow):
        a = 1.0 if node == nwindow-1 else amin+node*da
        distance[node] = _chi_all_nb(a, chi_args)[0]
    distance[nwindow-1] = 0.0
    for field in range(nfield):
        for node in range(nwindow):
            a = 1.0 if node == nwindow-1 else amin+node*da
            z = 1.0/a-1.0
            if field < nlens:
                density[field, node] = _nz_lens_photoz_nb(z, field, lens_args)/(a*a)
            else:
                density[field, node] = _nz_source_photoz_nb(z, field-nlens, source_args)/(a*a)


@_accel.njit
def _lensing_efficiency_cov_nb(distance, density, da, efficiency):
    """Numba kernel of lensing_efficiency_cov's cumulative trapezoid sums, one SIMD lane per integral (lane 0 the
    density, lane 1 the density over the distance, 0 at the last node), in the plain loop's operations and order.

    Parameters: distance [nwindow] (chi, 0 at a = 1); density [nfield][nwindow], n(z)/a^2; da;
        efficiency [nfield][nwindow], written: A - chi B.
    Returns: nothing.
    """
    nfield = density.shape[0]
    nwindow = density.shape[1]
    half = da/2.0
    for field in range(nfield):
        previous0 = 0.0
        previous1 = 0.0
        integral0 = 0.0
        integral1 = 0.0
        for node in range(nwindow):
            current0 = density[field, node]
            inverse_distance = 0.0
            if node < nwindow-1:
                inverse_distance = 1.0/distance[node]
            current1 = density[field, node]*inverse_distance
            if node > 0:
                integral0 = _accel.fma(half, previous0 + current0, integral0)
                integral1 = _accel.fma(half, previous1 + current1, integral1)
            efficiency[field, node] = integral0-distance[node]*integral1
            previous0 = current0
            previous1 = current1


# From pycosmolike/_translated/cosmolike/covariances/perturbation_cov.py
@_accel.njit
def _paired_f3_cov_nb(paired, other):
    """Numba twin of paired_f3_cov, for the kernel of tree_averages_cov: the same branches and operations."""
    ratio = other/paired
    ratio2 = ratio*ratio
    if ratio <= 1.0:
        return -ratio2*(9.0-ratio2)/126.0
    return -(21.0*ratio2-12.0+7.0/ratio2)/252.0


@_accel.njit
def _tree_averages_cov_nb(k0, k1, pk0, pk1, corner, weight, ps, average):
    """Numba kernel of tree_averages_cov's loop: for each pair, the arithmetic of one SIMD lane of the plain loop
    (the angle-independent pieces of G, the angular sums of P_s, P_s G and P_s G^2 with the same fused
    multiply-adds, fmsub as fma(2/7, sum, -correction) and fnmadd as fma(-mu, slope, base)), then the analytic F2/F3
    terms, in the plain loop's operations and order.
    The pairs are taken four at a time: G and the weighted power of each at every node into work rows (a loop with
    no sum in it, which the compiler can vectorize), then the twelve sums advanced together node by node, so that
    one pair's additions do not wait for another's; each sum still adds its own terms in the nodes' order. A last
    group short of four repeats its last pair in the spare lanes, whose sums are not written.

    Parameters: k0, k1 [npair], K and Q; pk0, pk1 [npair], P_K and P_Q; corner, weight [nangle]; ps [npair][nangle];
        average [3][npair], written.
    Returns: nothing.
    """
    npair = k0.shape[0]
    nangle = corner.shape[0]
    g_rows = np.empty((4, nangle))
    w_rows = np.empty((4, nangle))
    for first_pair in range(0, npair, 4):
        for lane in range(4):
            pair = min(first_pair + lane, npair - 1)
            K = k0[pair]
            Q = k1[pair]
            PK = pk0[pair]
            PQ = pk1[pair]
            diff = Q-K
            diff2 = diff*diff
            kq = K*Q
            twokq = 2.0*kq
            power_sum = PK+PQ
            base = (-1.0/28.0)*power_sum
            k_pq_over_q = (K*PQ)/Q
            q_pk_over_k = (Q*PK)/K
            ratio_sum = k_pq_over_q+q_pk_over_k
            slope = 0.5*ratio_sum
            power_diff = PQ-PK
            sum_kq = Q+K
            square_diff = diff*sum_kq
            correction_product = square_diff*power_diff
            correction = 0.25*correction_product
            row = ps[pair]
            g_row = g_rows[lane]
            w_row = w_rows[lane]
            for node in range(nangle):
                c = corner[node]
                mu = corner[node]-1.0
                s2 = _accel.fma(twokq, c, diff2)
                proj_q = _accel.fma(K, c, diff)
                qc = Q*c
                proj_k = qc-diff
                term_q = PQ*(proj_q*proj_q)
                term_k = PK*(proj_k*proj_k)
                projection_sum = term_q+term_k
                numerator = _accel.fma(2.0/7.0, projection_sum, -correction)
                regular = _accel.fma(-mu, slope, base)
                fraction = numerator/s2
                g_row[node] = regular+fraction
                w_row[node] = weight[node]*row[node]
        sum_p0 = 0.0
        sum_b0 = 0.0
        sum_t0 = 0.0
        sum_p1 = 0.0
        sum_b1 = 0.0
        sum_t1 = 0.0
        sum_p2 = 0.0
        sum_b2 = 0.0
        sum_t2 = 0.0
        sum_p3 = 0.0
        sum_b3 = 0.0
        sum_t3 = 0.0
        for node in range(nangle):
            weighted_p0 = w_rows[0, node]
            g0 = g_rows[0, node]
            weighted_p1 = w_rows[1, node]
            g1 = g_rows[1, node]
            weighted_p2 = w_rows[2, node]
            g2 = g_rows[2, node]
            weighted_p3 = w_rows[3, node]
            g3 = g_rows[3, node]
            sum_p0 = sum_p0+weighted_p0
            sum_b0 = _accel.fma(weighted_p0, g0, sum_b0)
            sum_t0 = _accel.fma(weighted_p0, g0*g0, sum_t0)
            sum_p1 = sum_p1+weighted_p1
            sum_b1 = _accel.fma(weighted_p1, g1, sum_b1)
            sum_t1 = _accel.fma(weighted_p1, g1*g1, sum_t1)
            sum_p2 = sum_p2+weighted_p2
            sum_b2 = _accel.fma(weighted_p2, g2, sum_b2)
            sum_t2 = _accel.fma(weighted_p2, g2*g2, sum_t2)
            sum_p3 = sum_p3+weighted_p3
            sum_b3 = _accel.fma(weighted_p3, g3, sum_b3)
            sum_t3 = _accel.fma(weighted_p3, g3*g3, sum_t3)
        pair = first_pair
        if pair < npair:
            p = pk0[pair]
            q = pk1[pair]
            first = _paired_f3_cov_nb(k0[pair], k1[pair])
            second = _paired_f3_cov_nb(k1[pair], k0[pair])
            average[0, pair] = sum_p0
            average[1, pair] = (12.0/7.0)*p*q+2.0*sum_b0
            average[2, pair] = (12.0*first*p*p*q+12.0*second*q*q*p
                                + 8.0*sum_t0)
        pair = first_pair + 1
        if pair < npair:
            p = pk0[pair]
            q = pk1[pair]
            first = _paired_f3_cov_nb(k0[pair], k1[pair])
            second = _paired_f3_cov_nb(k1[pair], k0[pair])
            average[0, pair] = sum_p1
            average[1, pair] = (12.0/7.0)*p*q+2.0*sum_b1
            average[2, pair] = (12.0*first*p*p*q+12.0*second*q*q*p
                                + 8.0*sum_t1)
        pair = first_pair + 2
        if pair < npair:
            p = pk0[pair]
            q = pk1[pair]
            first = _paired_f3_cov_nb(k0[pair], k1[pair])
            second = _paired_f3_cov_nb(k1[pair], k0[pair])
            average[0, pair] = sum_p2
            average[1, pair] = (12.0/7.0)*p*q+2.0*sum_b2
            average[2, pair] = (12.0*first*p*p*q+12.0*second*q*q*p
                                + 8.0*sum_t2)
        pair = first_pair + 3
        if pair < npair:
            p = pk0[pair]
            q = pk1[pair]
            first = _paired_f3_cov_nb(k0[pair], k1[pair])
            second = _paired_f3_cov_nb(k1[pair], k0[pair])
            average[0, pair] = sum_p3
            average[1, pair] = (12.0/7.0)*p*q+2.0*sum_b3
            average[2, pair] = (12.0*first*p*p*q+12.0*second*q*q*p
                                + 8.0*sum_t3)


# From pycosmolike/_translated/cosmolike/covariances/gaussian_cov.py
@_accel.njit
def _gaussian_wick_cov_nb(ell_min, nell, fsky, cl_ac, cl_bd, cl_ad, cl_bc, noise_ac, noise_bd, noise_ad, noise_bc,
                          pure_noise, gaussian):
    """Numba kernel of gaussian_wick_cov's loop over multipoles, in its operations and order.

    Parameters: as gaussian_wick_cov, with the four spectra rows and noises unpacked and pure_noise precomputed;
        gaussian [nell], written.
    Returns: nothing.
    """
    for node in range(nell):
        signal = cl_ac[node]*cl_bd[node] + cl_ad[node]*cl_bc[node]
        mixed_ac_bd = cl_ac[node]*noise_bd + noise_ac*cl_bd[node]
        mixed_ad_bc = cl_ad[node]*noise_bc + noise_ad*cl_bc[node]
        mode_count = (2.0*(ell_min + float(node)) + 1.0)*fsky
        gaussian[node] = (signal + mixed_ac_bd + mixed_ad_bc + pure_noise)/mode_count


@_accel.njit_inline
def _gaussian_project_cov_transposed_nb(left_t, right_t, gaussian, nell, total, out):
    """The sums of _gaussian_project_cov_work_nb from operators already transposed ([nell][nright4], the columns
    padded with zeros to a multiple of 4), for a caller that projects many blocks from the same operators: every
    (i, j) sum is its own chain, in increasing ell, of fma(K_left[i][ell]*G[ell], K_right[j][ell], total), the
    weight rounded first, as in the plain loop; the chains advance together, one multipole at a time, and the
    innermost loop, over the right columns, is one fused multiply-add per column.

    Parameters: left_t, right_t [>=nell][nright4]: the operators, transposed; gaussian [nell]; nell; total
        [>=nleft][>=nright4]: work; out [nleft][nright], written (its shape gives nleft and nright).
    Returns: nothing.
    """
    nleft = out.shape[0]
    nright = out.shape[1]
    nright4 = right_t.shape[1]
    for left in range(nleft):
        for right in range(nright4):
            total[left, right] = 0.0
    for node in range(nell):
        g = gaussian[node]
        for left in range(nleft):
            w = left_t[node, left]*g
            for right in range(nright4):
                total[left, right] = _accel.fma(w, right_t[node, right], total[left, right])
    for left in range(nleft):
        for right in range(nright):
            out[left, right] = total[left, right]


@_accel.njit
def _gaussian_project_cov_nb(kernel_left, kernel_right, gaussian, nell, out):
    """Numba kernel of gaussian_project_cov: out[i][j] = the sum over nodes, in increasing ell, of
    fma(kernel_left[i][node]*gaussian[node], kernel_right[j][node], total), the arithmetic of one SIMD lane of
    the C's tiled loop (the left row weighted once by G, then one fused multiply-add per node for each column).
    The work arrays are allocated here; the loops are _gaussian_project_cov_work_nb's.

    Parameters: kernel_left [nleft][nell]; kernel_right [nright][nell]; gaussian [nell]; nell; out [nleft][nright],
        written.
    Returns: nothing.
    """
    nleft = kernel_left.shape[0]
    nright4 = (kernel_right.shape[0] + 3)//4*4
    _gaussian_project_cov_work_nb(kernel_left, kernel_right, gaussian, nell, np.empty((_PROJECT_CHUNK, nleft)),
                                  np.empty((_PROJECT_CHUNK, nright4)), np.empty((nleft, nright4)), out)


@_accel.njit_inline
def _gaussian_project_cov_work_nb(kernel_left, kernel_right, gaussian, nell, weighted, right_t, total, out):
    """The loops of _gaussian_project_cov_nb, on work arrays passed in (for a caller that runs it many times).

    Every (i, j) sum is its own chain, in increasing ell, as in the plain loop; the loops are ordered so that the
    nleft*nright chains advance together, one multipole at a time, over copies of the operators transposed in
    chunks of _PROJECT_CHUNK multipoles: each operator row is read from memory once, not once per row of the other
    side, and the innermost loop, over the right columns, is one fused multiply-add per column, which LLVM packs
    into 4-lane vector instructions (vfmadd...pd on ymm registers), each lane still its own column's chain. The
    columns are padded with zeros to a multiple of 4, so that no column falls to a scalar remainder; the padding
    columns' sums are discarded.

    Parameters: kernel_left, kernel_right, gaussian, nell, out: as _gaussian_project_cov_nb's; weighted
        [_PROJECT_CHUNK][>=nleft], right_t [_PROJECT_CHUNK][>=nright4], total [>=nleft][>=nright4]: work, with
        nright4 = nright rounded up to a multiple of 4.
    Returns: nothing.
    """
    nleft = kernel_left.shape[0]
    nright = kernel_right.shape[0]
    nright4 = (nright + 3)//4*4
    for left in range(nleft):
        for right in range(nright4):
            total[left, right] = 0.0
    for node in range(_PROJECT_CHUNK):
        for right in range(nright, nright4):
            right_t[node, right] = 0.0
    for start in range(0, nell, _PROJECT_CHUNK):
        stop = min(start + _PROJECT_CHUNK, nell)
        for left in range(nleft):
            for node in range(start, stop):
                weighted[node-start, left] = kernel_left[left, node]*gaussian[node]
        for right in range(nright):
            for node in range(start, stop):
                right_t[node-start, right] = kernel_right[right, node]
        for node in range(stop-start):
            for left in range(nleft):
                w = weighted[node, left]
                for right in range(nright4):
                    total[left, right] = _accel.fma(w, right_t[node, right], total[left, right])
    for left in range(nleft):
        for right in range(nright):
            out[left, right] = total[left, right]


@_accel.njit_inline
def _gaussian_noise_pair_cov_nb(probe_left, probe_right, a, b, c, d, noise_a, noise_b, pair_area_sr2):
    """Twin of gaussian_noise_pair_cov after its checks (the caller makes them), in its operations.

    Parameters: probe_left, probe_right; a, b, c, d, the catalog IDs (fields); noise_a, noise_b (noise_ab);
        pair_area_sr2. Returns: the covariance for the same angular bin.
    """
    if probe_left != probe_right:
        return 0.0
    direct = int(a == c
                 and b == d)
    exchanged = int(a == d
                    and b == c)
    pair_variance = noise_a*noise_b/pair_area_sr2
    if probe_left == _GAMMA_T:
        return direct*pair_variance
    if probe_left == _W_THETA:
        return (direct + exchanged)*pair_variance
    return 2.0*(direct + exchanged)*pair_variance


# From pycosmolike/_translated/cosmolike/covariances/assembly_cov.py
@_accel.njit_parallel
def _connected_matrix_cov_nb(tasks, counts, groups, windows, projected, measure, nobs, nbin, largest, nchunk,
                             output):
    """Parallel Numba kernel of connected_matrix_cov's loop over the tasks (probe pair and bin pair), with
    gaussian_project_cov's kernel inside, in the plain loop's operations: the tasks are split into nchunk
    contiguous chunks spread over the threads (accel.threads), each chunk with its own work arrays; each task is
    computed serially and writes only its own entries (and their mirrors), so the matrix is the serial loop's on any
    number of threads.

    Parameters: tasks int [4*ntask], (left probe, right probe, left bin, right bin); counts int [4]; groups int
        [4*nobs]; windows [4*nobs][nnode], the pair windows by group slot; projected [(4*nbin)^2][nnode]; measure
        [nnode]; nobs, nbin; largest, the largest count; nchunk; output [nobs*nbin][nobs*nbin], written in full.
    Returns: nothing.
    """
    ntask = tasks.shape[0]//4
    nnode = measure.shape[0]
    for chunk in _accel.prange(nchunk):
        weight = np.empty(nnode)
        block = np.empty((largest, largest))
        weighted = np.empty((_PROJECT_CHUNK, largest))
        right_t = np.empty((_PROJECT_CHUNK, (largest + 3)//4*4))
        totals = np.empty((largest, (largest + 3)//4*4))
        for task in range(chunk*ntask//nchunk, (chunk+1)*ntask//nchunk):
            left = tasks[4*task]
            right = tasks[4*task+1]
            first = tasks[4*task+2]
            second = tasks[4*task+3]
            i = left*nbin+first
            j = right*nbin+second
            matter = projected[i*(4*nbin)+j]
            for node in range(nnode):
                weight[node] = measure[node]*matter[node]
            nleft = counts[left]
            nright = counts[right]
            _gaussian_project_cov_work_nb(windows[left*nobs:left*nobs+nleft],
                                                       windows[right*nobs:right*nobs+nright], weight, nnode,
                                                       weighted, right_t, totals, block)
            diagonal = (left == right
                        and first == second)
            for a in range(nleft):
                start = a if diagonal else 0
                for b in range(start, nright):
                    row = groups[left*nobs+a]*nbin+first
                    col = groups[right*nobs+b]*nbin+second
                    output[row, col] = block[a, b]
                    output[col, row] = block[a, b]


@_accel.njit_parallel
def _gaussian_matrix_cov_nb(tasks, rows, spectra, b_spectra, has_b, noise, kernels, ell_min, nell, nbin, nfield,
                            fsky, pair_area, realspace, nchunk, output):
    """Parallel Numba kernel of gaussian_matrix_cov's loop over the tasks (observable pairs r <= s), with
    gaussian_wick_cov's, gaussian_project_cov's, and gaussian_noise_pair_cov's kernels inside, in the plain loop's
    operations: the tasks are split into nchunk contiguous chunks spread over the threads (accel.threads), each
    chunk with its own work arrays; each task is computed serially and writes only its own block (and its mirror),
    so the matrix is the serial loop's on any number of threads. The operators are first copied once, transposed
    ([estimator][multipole][bin], the bins padded with zeros to a multiple of 4), for the projection of every block
    (_gaussian_project_cov_transposed_nb).

    Parameters: tasks int [2*ntask]; rows int [nobs*3]; spectra, b_spectra [nfield*nfield][nell] (b_spectra unused
        unless has_b); noise [nfield]; kernels [(4 or 1)*nbin][nell]; ell_min, nell, nbin, nfield; fsky =
        area_sr/(4 pi); pair_area [nbin] (unused in Fourier space); realspace; nchunk; output
        [nobs*nbin][nobs*nbin], written in full.
    Returns: nothing.
    """
    ntask = tasks.shape[0]//2
    nbin4 = (nbin + 3)//4*4
    nprobe = kernels.shape[0]//nbin
    transposed = np.zeros((nprobe, nell, nbin4))
    for probe in range(nprobe):
        for bin in range(nbin):
            for node in range(nell):
                transposed[probe, node, bin] = kernels[probe*nbin+bin, node]
    for chunk in _accel.prange(nchunk):
        harmonics = np.empty((2, nell))
        block = np.empty((nbin, nbin))
        totals = np.empty((nbin, nbin4))
        for index in range(chunk*ntask//nchunk, (chunk+1)*ntask//nchunk):
            first = tasks[2*index]
            second = tasks[2*index+1]
            a = rows[3*first+1]
            b = rows[3*first+2]
            c = rows[3*second+1]
            d = rows[3*second+2]
            left_probe = rows[3*first] if realspace else 0
            right_probe = rows[3*second] if realspace else 0
            noise_ac = noise[a] if a == c else 0.0
            noise_bd = noise[b] if b == d else 0.0
            noise_ad = noise[a] if a == d else 0.0
            noise_bc = noise[b] if b == c else 0.0
            pure_noise = 0.0
            if not realspace:  # include_noise_noise
                pure_noise = noise_ac*noise_bd + noise_ad*noise_bc
            harmonic = harmonics[0]
            _gaussian_wick_cov_nb(ell_min, nell, fsky, spectra[a*nfield+c], spectra[b*nfield+d],
                                               spectra[a*nfield+d], spectra[b*nfield+c], noise_ac, noise_bd,
                                               noise_ad, noise_bc, pure_noise, harmonic)
            if (realspace
                    and has_b
                    and left_probe <= _XI_MINUS
                    and right_probe <= _XI_MINUS):
                harmonic_b = harmonics[1]
                _gaussian_wick_cov_nb(ell_min, nell, fsky, b_spectra[a*nfield+c],
                                                   b_spectra[b*nfield+d], b_spectra[a*nfield+d],
                                                   b_spectra[b*nfield+c], noise_ac, noise_bd, noise_ad, noise_bc,
                                                   0.0, harmonic_b)
                sign = 1.0 if left_probe == right_probe else -1.0
                for ell in range(nell):
                    harmonic[ell] = harmonic[ell] + sign*harmonic_b[ell]
            _gaussian_project_cov_transposed_nb(transposed[left_probe], transposed[right_probe],
                                                             harmonic, nell, totals, block)
            if realspace:
                for bin in range(nbin):
                    block[bin, bin] += _gaussian_noise_pair_cov_nb(left_probe, right_probe, a, b, c, d,
                                                                                noise[a], noise[b], pair_area[bin])
            for left in range(nbin):
                start = left if first == second else 0
                for right in range(start, nbin):
                    i = first*nbin+left
                    j = second*nbin+right
                    output[i, j] = block[left, right]
                    output[j, i] = block[left, right]


# From pycosmolike/_translated/cosmolike/covariances/operators_cov.py
@_accel.njit
def _realspace_operator_cov_coefficients_nb(alpha, beta, is_gamma_t, first_ell, ndegree, coefficient):
    """Numba kernel of realspace_operator_cov's coefficients for one probe: A_n, B_n, C_n of the Jacobi recurrence
    (DLMF 18.9.2) and the normalization at ell = n + first_ell, in the plain loop's operations and order.

    Parameters: alpha, beta, the Jacobi indices of the probe; is_gamma_t (the probe takes the square-root
        factor); first_ell; ndegree; coefficient [4][>=ndegree], written.
    Returns: nothing.
    """
    sum = alpha+beta
    difference = alpha-beta
    for degree in range(ndegree):
        n = float(degree)
        twice = 2.0*n+sum
        denominator = 2.0*(n+1.0)*(n+sum+1.0)
        coefficient[0, degree] = (twice+1.0)*(twice+2.0)/denominator
        if degree == 0:
            coefficient[1, degree] = difference/2.0
            coefficient[2, degree] = 0.0
        else:
            coefficient[1, degree] = (difference*sum*(twice+1.0)
                                      / (denominator*twice))
            coefficient[2, degree] = (2.0*(n+alpha)*(n+beta)
                                      * (twice+2.0)/(denominator*twice))
        ell = float(degree+first_ell)
        normalization = (2.0*ell+1.0)/(4.0*math.pi)
        if is_gamma_t:
            normalization *= math.sqrt((ell+2.0)*(ell+1.0)/(ell*(ell-1.0)))
        coefficient[3, degree] = normalization


@_accel.njit
def _realspace_operator_cov_nb(coefficient, cosine, weight, previous, current, nnode, first_ell, ndegree, output):
    """Numba kernel of realspace_operator_cov's Jacobi recurrence for one probe and bin: at each degree, the
    weighted sum of the current polynomial over the angular nodes, accumulated in two lanes (even and odd nodes,
    as the C's two-lane SIMD loop), then the next polynomial by the three-term recurrence with its fused
    multiply-adds, each value by the plain loop's operations. The sum and the recurrence are two passes over the
    nodes (the plain loop takes them node pair by node pair; the recurrence of a node reads nothing of another).

    Parameters: coefficient [4][ndegree] (a, b, c, and the normalization); cosine, weight [nnode]; previous,
        current [nnode], set by the caller (0 and 1) and overwritten; nnode (even); first_ell; ndegree;
        output [first_ell+ndegree], written from first_ell on.
    Returns: nothing.
    """
    for degree in range(ndegree):
        a = coefficient[0, degree]
        b = coefficient[1, degree]
        c = coefficient[2, degree]
        sum0 = 0.0
        sum1 = 0.0
        for node in range(0, nnode, 2):
            sum0 = _accel.fma(weight[node], current[node], sum0)
            sum1 = _accel.fma(weight[node+1], current[node+1], sum1)
        for q in range(nnode):
            linear = _accel.fma(a, cosine[q], b)
            backward = c*previous[q]
            following = _accel.fma(linear, current[q], -backward)
            previous[q] = current[q]
            current[q] = following
        output[degree+first_ell] = (sum0+sum1)*coefficient[3, degree]


# From pycosmolike/_translated/cosmolike/covariances/nonlimber_cov.py
@_accel.njit
def _nonlimber_pairs_cov_transfer_nb(k, power, nk, dlnchi, ell, transfer, nlens, nfield, nrsd):
    """Numba kernel of nonlimber_pairs_cov's loops at one multipole: the power times the radial measure, then each
    field's total transfer (density, plus the spin-weighted lensing or magnification term, minus the RSD term), in
    the plain loops' operations.

    Parameters: k [nk], the wavenumbers; power [nk], P_lin(k), multiplied in place by the measure; nk, dlnchi, ell,
        nlens, nfield, nrsd: as there; transfer [ncomponent][nk], this multipole's rows, the fields' rows changed in
        place.
    Returns: nothing.
    """
    for node in range(nk):
        kk = k[node]
        measure = (2.0/math.pi)*dlnchi*kk*kk*kk
        if (node == 0
                or node == nk-1):
            measure *= 0.5
        power[node] *= measure
    for field in range(nfield):
        factor = ell*(ell+1.0)
        if field >= nlens:
            factor = math.sqrt((ell-1.0)*ell*(ell+1.0)*(ell+2.0))
        if (nrsd > 0
                and field < nlens):
            for node in range(nk):
                transfer[field, node] = (transfer[field, node]+factor*transfer[nlens+field, node]
                                         - transfer[nlens+nfield+field, node])
        else:
            for node in range(nk):
                density = transfer[field, node] if field < nlens else 0.0
                transfer[field, node] = density+factor*transfer[nlens+field, node]


@_accel.njit
def _nonlimber_pairs_cov_sum_nb(transfer, weight, pairs, count, first, exact):
    """Numba kernel of nonlimber_pairs_cov's k sums for one block of multipoles: for each multipole and field pair,
    the sum over nodes, in order, of fma(weight[index][node], F_A*F_B, total), the arithmetic of one lane of the
    C's two-lane SIMD loop.

    Parameters: transfer [16][ncomponent][nk]; weight [16][nk], the measure times P_lin; pairs [2][npair] (int);
        count, the multipoles in the block; first, its first ell; exact [npair][lmax-1], written at
        first+index-2.
    Returns: nothing.
    """
    nk = transfer.shape[2]
    npair = pairs.shape[1]
    for index in range(count):
        for pair in range(npair):
            left = transfer[index, pairs[0, pair]]
            right = transfer[index, pairs[1, pair]]
            total = 0.0
            for node in range(nk):
                total = _accel.fma(weight[index, node], left[node]*right[node], total)
            exact[pair][first+index-2] = total


# From pycosmolike/_translated/cosmolike/covariances/fftlog_cov.py
@_accel.njit
def _fftlog_execute_cov_mellin_nb(first, nell, nfreq, period, parity, seeds, kernel):
    """Numba kernel of fftlog_execute_cov's table of Mellin kernels for one parity: at each frequency, the seed
    stored for the first multipole of the parity and stepped up by two with M_(l+2)(s) = (l+s)/(l+3-s) M_l(s), in
    the plain loop's operations and order. The complex division is written out as CPython's (the larger component
    of the divisor divides first, then two real divisions), so that each quotient is the plain loop's.

    Parameters: first, nell, nfreq, period: as there; parity (0 or 1); seeds [nfreq] (complex): M_l(s_j) at l =
        first+parity; kernel [>=nell][nfreq] (complex), written at the multipoles of this parity.
    Returns: nothing.
    """
    for node in range(nfreq):
        eta = 2.0*math.pi*node/period
        s = 1.0+1j*eta
        mellin = seeds[node]
        for index in range(parity, nell, 2):
            ell = float(first+index)
            kernel[index, node] = mellin
            top = ell+s
            bottom = ell+3.0-s
            if abs(bottom.real) >= abs(bottom.imag):
                ratio = bottom.imag/bottom.real
                denom = bottom.real+bottom.imag*ratio
                quotient = complex((top.real+top.imag*ratio)/denom, (top.imag-top.real*ratio)/denom)
            else:
                ratio = bottom.real/bottom.imag
                denom = bottom.real*ratio+bottom.imag
                quotient = complex((top.real*ratio+top.imag)/denom, (top.imag*ratio-top.real)/denom)
            mellin *= quotient


@_accel.njit
def _fftlog_execute_cov_waves_nb(first, nell, nk, extra, dlnchi, chi_max, wave):
    """Numba kernel of fftlog_execute_cov's k grids, in the plain loop's operations.

    Parameters: first, nell, nk, extra, dlnchi, chi_max: as there; wave [>=nell][>=nk], written.
    Returns: nothing.
    """
    for index in range(nell):
        k0 = (first+index+1.0)/chi_max
        for node in range(nk):
            wave[index, node] = k0*math.exp((node-extra)*dlnchi)


@_accel.njit
def _fftlog_execute_cov_factors_nb(kernel, nfreq, ell, period, phase_step, shared):
    """Numba kernel of what fftlog_execute_cov's coefficient loop computes alike for every field at one multipole:
    at each frequency the Mellin kernel as the density fields use it (shared[0]), divided by (l+s-2)(l+3-s) for
    lensing (shared[1]), and that times (s-1)(s-2) for RSD (shared[2]), and the output-grid phase (shared[3]),
    advanced by rotation and reset exactly every 64 nodes, in the plain loop's operations and order.

    Parameters: kernel [nfreq] (complex); nfreq; ell; period; phase_step; shared [4][nfreq] (complex), written.
    Returns: nothing.
    """
    rotation = cmath.exp(1j*phase_step)
    phase = complex(1.0)
    for node in range(nfreq):
        if node % 64 == 0:
            phase = cmath.exp(1j*(node*phase_step))
        value = kernel[node]
        shared[0, node] = value
        s = 1.0+1j*(2.0*math.pi*node/period)
        value /= (ell+s-2.0)*(ell+3.0-s)
        shared[1, node] = value
        value *= (s-1.0)*(s-2.0)
        shared[2, node] = value
        shared[3, node] = phase
        phase *= rotation


@_accel.njit
def _fftlog_execute_cov_coeffs_nb(forward, value, phase, scratch, nfreq):
    """Numba kernel of fftlog_execute_cov's coefficient loop for one field and multipole, from the factors of
    _fftlog_execute_cov_factors_nb: the field's forward transform times its form of the kernel, times the phase,
    conjugated for the complex-to-real inverse, in the plain loop's operations and order.

    Parameters: forward [nfreq] (complex); value [nfreq] (complex), the kernel in the field's form; phase [nfreq]
        (complex); scratch [nfreq] (complex), written; nfreq.
    Returns: nothing.
    """
    for node in range(nfreq):
        scratch[node] = (forward[node]*value[node]*phase[node]).conjugate()


@_accel.njit
def _fftlog_execute_cov_scale_nb(input, wave, output, nk, nfft):
    """Numba kernel of fftlog_execute_cov's normalization: output[q] = input[q]/(nfft*wave[q]), each lane of the
    two-lane loop and the odd tail rounded as the plain loop rounds them.

    Parameters: input [nk]; wave [nk]; output [nk], written; nk; nfft (as a double).
    Returns: nothing.
    """
    for node in range(nk):
        output[node] = input[node]/(nfft*wave[node])


# From pycosmolike/_translated/cosmolike/covariances/ssc_cov.py
@_accel.njit
def _ssc_mask_variance_cov_nb(mask_cl, distance, power, inv_area2, sigma2):
    """Numba kernel of ssc_mask_variance_cov's loop: one SIMD lane of the plain loop per radial node (the weight
    (2L+1) C_L/area^2, one fused multiply-add per multipole in increasing L, then the division by f_K^2).

    Parameters: mask_cl [nmask]; distance [nnode]; power [nnode][nmask]; inv_area2; sigma2 [nnode], written.
    Returns: nothing.
    """
    nnode = power.shape[0]
    nmask = power.shape[1]
    for node in range(nnode):
        total = 0.0
        for ell in range(nmask):
            weight = (2.0*ell+1.0)*mask_cl[ell]*inv_area2
            total = _accel.fma(power[node, ell], weight, total)
        sigma2[node] = total/(distance[node]*distance[node])


# From pycosmolike/_translated/cosmolike/covariances/production_interface_cov.py
@_accel.njit
def _spectra_matrix_cov_nb(triangular, nfield, spectra):
    """Numba kernel of covariance_limber_spectra's copy of the pairs' spectra into the [ell][field][field] layout:
    spectra[node][first][second] = spectra[node][second][first] = triangular[pair][node], the pairs in the upper
    triangle's order (first, then second >= first), one multipole after another, so that the writes run through
    the output's memory in order.

    Parameters: triangular [npair][nell]; nfield; spectra [nell][nfield][nfield], written.
    Returns: nothing.
    """
    for node in range(spectra.shape[0]):
        pair = 0
        for first in range(nfield):
            for second in range(first, nfield):
                value = triangular[pair, node]
                spectra[node, first, second] = value
                spectra[node, second, first] = value
                pair += 1


# From pycosmolike/_translated/cosmolike/covariances/components_interface_cov.py
@_accel.njit
def _finite_cov_nb(data):
    """Numba kernel of finite_cov's scan: True when every element of the flat array is finite.

    Parameters: data [count], the values. Returns: True if none is NaN or infinite.
    """
    for index in range(data.shape[0]):
        if not math.isfinite(data[index]):
            return False
    return True


@_accel.njit_parallel
def _finite_cov_chunks_nb(data, nchunk):
    """Parallel Numba kernel of finite_cov's scan for a large array: nchunk contiguous chunks spread over the
    threads (accel.threads), each counting its elements that are not finite (an integer count, with no exit inside
    the chunk, so the compiler can vectorize the scan); the answer does not depend on the number of threads.

    Parameters: data [count], the values; nchunk. Returns: True if none is NaN or infinite.
    """
    n = data.shape[0]
    bad = np.zeros(nchunk, dtype=np.int64)
    for chunk in _accel.prange(nchunk):
        count = 0
        for index in range(chunk*n//nchunk, (chunk+1)*n//nchunk):
            if not math.isfinite(data[index]):
                count += 1
        bad[chunk] = count
    for chunk in range(nchunk):
        if bad[chunk] != 0:
            return False
    return True
