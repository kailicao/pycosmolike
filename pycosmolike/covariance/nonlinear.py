"""Nonlinear galaxy bias and the alignments' second-order terms in the covariance's super-sample and connected parts, at
tree level (the choices `nonlinear_bias` "tree_level" and `alignments` "tatt").

Functions
---------
operator_kernels : The second-order kernels K_a(p, q) of the fields' operators.
tree_tables : The tree-level trispectrum's tables on pairs of wavenumbers, for each pair of operators.
field_coefficients : Each field's coefficient of each operator on the radial shells.
pair_coefficients : The rows' products of coefficients.
connected_correction : What the second-order terms add to the connected part.
response_factors : What they add to each row's response to the long mode, over the matter power.

Notes
-----
A field on a shell is f = c_1 delta + sum_a c_a O_a, O_a(k) = int K_a(p, k - p) delta(p) delta(k - p), with delta the
matter's own density, F_2 for its second order. The operators, for wavenumbers in the plane of the sky as in the Limber
approximation, phi their angles from k and mu their cosine:

    delta^2 (galaxies, c = b_2):            K = 1/2
    s^2 (galaxies, c = b_s2):               K = (mu^2 - 1/3)/2
    delta s_ij (alignments, c = C_1 b_TA):  K = (cos 2 phi_p + cos 2 phi_q)/2
    s_ik s_kj (alignments, c = C_2):        K = mu cos(phi_p + phi_q) - (cos 2 phi_p + cos 2 phi_q)/3

the last two the E mode's. Their tree-level trispectrum at (k1, -k1, k2, -k2), averaged over the angle between k1 and
k2, adds to the halo model's with the linear coefficients, whose tree-level term is the one of F_2 and F_3 alone: With
q = k1 + k2, P the linear power, and W and S the products of coefficients of `pair_coefficients`,

    X_ab(k1, k2) = 8 P(k2)^2 <K_a(q, -k2) K_b(q, -k2) P(q)>          two second-order fields at +-k1
    Y_ab(k1, k2) = 4 P(k1) P(k2) <K_a(q, -k2) K_b(q, -k1) P(q)>      one at +-k1, one at +-k2
    R_a(k1, k2) = 8 P(k1) P(k2)^2 <K_a(q, -k2) F_2(k1, k2)>          one operator with the matter's second order

(the cubic operators of their own, b_3 among them, are left out). The response to a long mode delta_L of the density is
2 K_a at p -> 0, averaged over its directions: b_2 P for each density leg and C_1 b_TA P for each alignment, the tidal
operators averaging to zero; to the long mode's tidal field in the plane, weighed as the matter's (the choice `tidal`),
b_s2 P/6 and C_2 P/3.
"""

import numpy as np

from pycosmolike.kernels import _accel

OPERATORS = ("F2", "b2", "bs2", "bta", "c2")
DENSITY_RESPONSE = {"b2": 1.0, "bs2": 0.0, "bta": 1.0, "c2": 0.0}
TIDAL_RESPONSE = {"b2": 0.0, "bs2": 1/6, "bta": 0.0, "c2": 1/3}
NODE_STEP = 0.01  # The step in ln q of the nodes at which the angular sums read P(q).
LOWEST = 1e-3  # The first node, over the lowest multipole; below it, P in proportion to q.


@_accel.njit
def _operator_kernels_nb(px, py, qx, qy, kx, ky, out):
    """K_a(p, q) of `OPERATORS`, (kx, ky) the unit vector the E mode is measured from; written into out [5]."""
    p2, q2 = px*px + py*py, qx*qx + qy*qy
    dot = px*qx + py*qy
    mu2 = dot*dot/(p2*q2)
    out[0] = 5.0/7.0 + 0.5*dot*(1.0/p2 + 1.0/q2) + 2.0/7.0*mu2
    out[1] = 0.5
    out[2] = 0.5*(mu2 - 1.0/3.0)
    p1, p2t = px*kx + py*ky, py*kx - px*ky  # Along k, and across it.
    q1, q2t = qx*kx + qy*ky, qy*kx - qx*ky
    cos_p, cos_q = (p1*p1 - p2t*p2t)/p2, (q1*q1 - q2t*q2t)/q2
    out[3] = 0.5*(cos_p + cos_q)
    out[4] = dot*(p1*q1 - p2t*q2t)/(p2*q2) - (cos_p + cos_q)/3.0


def operator_kernels(p: np.array, q: np.array, k_direction: np.array) -> np.array:
    """K_a(p, q) of `OPERATORS` for two wave vectors in the plane, the E mode's frame along `k_direction`."""
    out = np.empty(len(OPERATORS))
    unit = np.asarray(k_direction, dtype=float)/np.hypot(*k_direction)
    _operator_kernels_nb(float(p[0]), float(p[1]), float(q[0]), float(q[1]), unit[0], unit[1], out)
    return out


@_accel.njit
def _tree_tables_nb(modes, corner, weight, ln_first, step, active, power, nodes, damping, transform, x, y, r):
    """The tables of the module's notes, for every shell, projected on `transform` [nrow][nk] on both sides: x, y
    [nactive][nactive][nrow][nrow][nshell] and r [nactive][nrow][nrow][nshell], added to. The kernels depend on the
    ratio of the wavenumbers alone, so the angular sums are taken once, for all shells, onto the linear interpolation
    weights of P at nodes uniform in the logarithm of q; `power` [nk][nshell] and `nodes` [nnode][nshell] hold P at
    the modes and at the nodes, `damping` [nk][nshell] a factor per wavenumber."""
    nk, nangle, n, nrow = modes.shape[0], corner.shape[0], active.shape[0], transform.shape[0]
    nnode, nshell = nodes.shape
    at1, at2 = np.empty(5), np.empty(5)
    sum_x, sum_y, sum_r = np.zeros((nnode, n, n)), np.zeros((nnode, n, n)), np.empty(n)
    line = np.empty(nshell)
    for i in range(nk):
        half_x, half_y = np.zeros((n, n, nrow, nshell)), np.zeros((n, n, nrow, nshell))
        half_r = np.zeros((n, nrow, nshell))
        for j in range(nk):
            k1, k2 = modes[i], modes[j]
            sum_r[:] = 0.0
            low, high = nnode, -1
            for t in range(nangle):
                c = corner[t]
                cosine, sine = c - 1.0, np.sqrt(c*(2.0 - c))
                qx, qy = (k1 - k2) + k2*c, k2*sine
                q2 = qx*qx + qy*qy
                if q2 <= 0.0:
                    continue
                _operator_kernels_nb(qx, qy, -k2*cosine, -k2*sine, 1.0, 0.0, at1)
                _operator_kernels_nb(qx, qy, -k1, 0.0, cosine, sine, at2)
                f2 = 5.0/7.0 + 0.5*cosine*(k1/k2 + k2/k1) + 2.0/7.0*cosine*cosine
                position = (0.5*np.log(q2) - ln_first)/step
                if position < 0.0:  # Below the nodes, P in proportion to q.
                    left, up, down = 0, 0.0, np.exp(position*step)
                else:
                    left = min(int(position), nnode - 2)
                    up = position - left
                    down = 1.0 - up
                low, high = min(low, left), max(high, left + 1)
                for a in range(n):
                    first = weight[t]*at1[active[a]]
                    sum_r[a] += first*f2
                    for b in range(n):
                        xx, yy = first*at1[active[b]], first*at2[active[b]]
                        sum_x[left, a, b] += down*xx
                        sum_x[left + 1, a, b] += up*xx
                        sum_y[left, a, b] += down*yy
                        sum_y[left + 1, a, b] += up*yy
            for a in range(n):
                for shell in range(nshell):
                    line[shell] = 8.0*sum_r[a]*power[i, shell]*power[j, shell]**2*damping[i, shell]*damping[j, shell]
                for row in range(nrow):
                    if transform[row, j] != 0.0:
                        for shell in range(nshell):
                            half_r[a, row, shell] += transform[row, j]*line[shell]
                for b in range(n):
                    for table in range(2):
                        source = sum_x if table == 0 else sum_y
                        half = half_x if table == 0 else half_y
                        line[:] = 0.0
                        for node in range(low, high + 1):
                            value = source[node, a, b]
                            for shell in range(nshell):
                                line[shell] += value*nodes[node, shell]
                        for shell in range(nshell):
                            factor = 8.0*power[j, shell] if table == 0 else 4.0*power[i, shell]
                            line[shell] *= factor*power[j, shell]*damping[i, shell]*damping[j, shell]
                        for row in range(nrow):
                            if transform[row, j] != 0.0:
                                for shell in range(nshell):
                                    half[a, b, row, shell] += transform[row, j]*line[shell]
            if high >= 0:
                sum_x[low:high + 1] = 0.0
                sum_y[low:high + 1] = 0.0
        for row in range(nrow):
            value = transform[row, i]
            if value != 0.0:
                for a in range(n):
                    r[a, row] += value*half_r[a]
                    for b in range(n):
                        x[a, b, row] += value*half_x[a, b]
                        y[a, b, row] += value*half_y[a, b]


def tree_tables(modes: np.array, distances: np.array, linear_power: "callable", corner: np.array, weight: np.array,
                active: list, transform: np.array = None, damping: np.array = None) -> tuple:
    """(X, Y, R) of the module's notes for the operators named in `active`, on every shell (the last axis).

    `modes` are the wavenumbers times each shell's distance, `linear_power(shell, k)` gives P, and `corner` and
    `weight` are the rule in the angle (`covariance.angular_rule`); `transform` [nrow][nmode] projects both sides
    (none by default), and `damping` [nmode][nshell] multiplies each side."""
    modes, distances = np.ascontiguousarray(modes, dtype=float), np.asarray(distances, dtype=float)
    transform = np.eye(modes.size) if transform is None else np.ascontiguousarray(transform, dtype=float)
    damping = np.ones((modes.size, distances.size)) if damping is None else np.ascontiguousarray(damping, dtype=float)
    first, last = np.log(LOWEST*modes.min()), np.log(2.001*modes.max())
    grid = np.linspace(first, last, int(np.ceil((last - first)/NODE_STEP)) + 1)
    nodes = np.array([linear_power(shell, np.exp(grid)/f_k) for shell, f_k in enumerate(distances)]).T
    power = np.array([linear_power(shell, modes/f_k) for shell, f_k in enumerate(distances)]).T
    n, nrow = len(active), transform.shape[0]
    index = np.array([OPERATORS.index(name) for name in active])
    x, y = (np.zeros((n, n, nrow, nrow, distances.size)) for _ in range(2))
    r = np.zeros((n, nrow, nrow, distances.size))
    _tree_tables_nb(modes, np.ascontiguousarray(corner), np.ascontiguousarray(weight), first, grid[1] - grid[0], index,
                    np.ascontiguousarray(power), np.ascontiguousarray(nodes), damping, transform, x, y, r)
    return x, y, r


def field_coefficients(settings: dict, geometry: np.array, base: np.array, linear: np.array, nlens: int) -> dict:
    """Operator -> its coefficient [nfield][nshell] in each field, with the windows, zero ones left out; "F2" the
    linear windows `linear`. `base` [3][nfield][nshell] holds the density, the lensing or magnification, and the NLA
    windows."""
    from pycosmolike._translated.cosmolike import IA, bias, cosmo3D
    out = {name: np.zeros_like(linear) for name in OPERATORS[1:]}
    if settings.get("nonlinear_bias") == "tree_level":
        for i in range(nlens):  # base[0] holds b_1(z) n: the density's own window is that over b_1(z).
            for node, a in enumerate(geometry[0]):
                z = 1/a - 1
                b1 = bias.gb1(z, i)
                if b1 == 0.0:
                    raise ValueError(f"nonlinear_bias 'tree_level': lens bin {i + 1} has b1 = 0 at z = {z:.3g}")
                density = base[0, i, node]/b1
                out["b2"][i, node], out["bs2"][i, node] = bias.gb2(z, i)*density, bias.gbs2(z, i)*density
    if settings.get("alignments") == "tatt":
        for source in range(linear.shape[0] - nlens):
            field = nlens + source
            for node, a in enumerate(geometry[0]):
                growth = cosmo3D.growfac(a)
                # The alignments' sign and 5 are the data vector's: I = -C_1 (1 + b_TA delta) s + 5 C_2 s^2.
                out["bta"][field, node] = base[2, field, node]*IA.IA_BTA_Z1(a, growth, source)
                out["c2"][field, node] = 5.0*IA.IA_A2_Z1(a, growth, source)*base[0, field, node]
    return {"F2": linear, **{name: value for name, value in out.items() if np.any(value != 0.0)}}


def pair_coefficients(coefficients: dict, rows: np.array) -> tuple:
    """For the rows' fields A and B: W_11 = A_1 B_1; W_ab = A_a B_b; S_a = A_a B_1 + A_1 B_a, each
    [...][nrow][nshell], the operators in the order of `coefficients`, whose first is the linear one."""
    values = np.array(list(coefficients.values()))
    first, second = values[:, rows[:, 1]], values[:, rows[:, 2]]
    both = first[:, None]*second[None]
    single = first*second[0] + first[0]*second
    single[0] = 2*first[0]*second[0]
    return both[0, 0], both, single


def connected_correction(coefficients: dict, rows: np.array, transform: np.array, nbin: int, tables: list,
                         measure: np.array) -> np.array:
    """The connected part's change [ndata][ndata]; `tables` the shells' `tree_tables` projected on `transform`
    ([4 nbin][ncoarse]) on both sides, each quantity's last axis the shells, `measure` the shells' weights."""
    x, y, r = tables
    linear, both, single = pair_coefficients(coefficients, rows)
    n, nrow = len(coefficients), len(rows)
    out = np.zeros((nrow, nbin, nrow, nbin))
    probes = rows[:, 0]
    for p in np.unique(probes):
        for q in np.unique(probes):
            left, right = np.flatnonzero(probes == p), np.flatnonzero(probes == q)
            block = np.zeros((left.size*right.size, nbin*nbin))
            at, to = slice(p*nbin, (p + 1)*nbin), slice(q*nbin, (q + 1)*nbin)

            def add(one, table, two):
                weights = (one[left][:, None]*two[right][None]*measure).reshape(-1, measure.size)
                block[:] += weights @ table.reshape(nbin*nbin, -1).T

            for a in range(n):
                if a:
                    add(single[a], r[a, at, to], linear)
                    add(linear, r[a, to, at].transpose(1, 0, 2), single[a])
                for b in range(n):
                    if a or b:  # The matter's own term is in the halo model's trispectrum.
                        add(both[a, b], x[a, b, at, to], linear)
                        add(linear, x[a, b, to, at].transpose(1, 0, 2), both[a, b])
                        add(single[a], y[a, b, at, to], single[b])
            out[np.ix_(left, range(nbin), right, range(nbin))] = block.reshape(
                left.size, right.size, nbin, nbin).transpose(0, 2, 1, 3)
    out = out.reshape(nrow*nbin, nrow*nbin)
    return 0.5*(out + out.T)


def response_factors(coefficients: dict, rows: np.array, tidal: bool) -> np.array:
    """Each row's added response over the matter power, [nrow][nshell]: sum_a S_a times the operators' responses."""
    single = pair_coefficients(coefficients, rows)[2]
    out = np.zeros(single.shape[1:])
    for name, value in list(zip(coefficients, single))[1:]:
        out += (DENSITY_RESPONSE[name] + (TIDAL_RESPONSE[name] if tidal else 0.0))*value
    return out
