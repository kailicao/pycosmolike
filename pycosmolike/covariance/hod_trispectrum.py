"""The connected part's one-halo term with the HOD's galaxies (the Gaussian choice `hod_connected` "one_halo").

Under the choice `galaxies` "hod", the connected part takes each lens bin's linear bias as the HOD's large-scale bias
and keeps the matter trispectrum: a galaxy leg is b times a matter leg in every term, the one-halo term included. This
module replaces that one-halo term with the HOD's own. It returns a correction to add to the connected part: for every
pair of rows, the one-halo trispectrum with each lens field's galaxies from the HOD, less the biases times the matter
one-halo term that the connected part already holds. The two-, three-, and four-halo terms stay those of matter times
the large-scale biases.

The one-halo trispectrum, in the covariance's configuration (k, -k, k', -k'), the first row's two fields at k and the
second's at k' (Cooray & Sheth 2002, Section 3.4, with the occupation of CosmoLike's HOD, `cosmolike/halo.c`):

    T_1h(k, k') = int dlnM dn/dlnM  F_1(k, M) F_2(k', M)  -  [same lens bin] int dlnM dn/dlnM  C_1(k, M) C_2(k', M)

A row's factor F is the product of its legs: a matter leg (M/rho_cb) u_m(k|M); one galaxy leg of lens bin i,
(N_s u_g(k|M) + f_c N_c)/n_i; two of the same bin (clustering), (N_s^2 u_g^2 + 2 f_c N_c N_s u_g)/n_i^2, the 1-halo
sums of `p_gm` and `p_gg`. As there, satellites are Poisson with mean N_s, independent of the central, and the central
(probability f_c N_c) sits at the center; u_g is the NFW profile at the concentration gc c. The product F_1 F_2
counts a halo's central twice when both rows hold the same bin, once in each row: that term, C_1 C_2 with
C = f_c N_c (M/rho_cb) u_m/n_i for one galaxy leg and 2 f_c N_c N_s u_g/n_i^2 for two, is removed, so that every leg
is a distinct galaxy
(the trispectrum, without the shot-noise terms in which one galaxy fills two legs, as the C's covariance has none).
n_i is the HOD's number density on the same mass nodes (`int dn (f_c N_c + N_s)`).

The mass nodes, the abundance, and the NFW profiles are those of the C covariance's halo moments
(`cosmolike/covariances/halo_cov.c`, `halo_moments_cov`, stages 1 to 3), so that the matter one-halo term removed is
the C's `I04(K, K, Q, Q)` on the same nodes. A row holding two different lens bins (cross-bin clustering) is refused:
CosmoLike's HOD spectra have none, and the choice `galaxies` "hod" takes them from the auto ratios.
"""
import math

import numpy as np


def mass_rule(lnm_edges: np.array, nquad: int) -> tuple:
    """The halo moments' mass nodes (`halo_moments_cov`, stage 1): `mass` [3][nmass] (M, V = M/rho_cb, dlnM/V),
    `mass_min`, and the tail's layout (tail_nodes, ntail, tail_nquad)."""
    from pycosmolike._translated.cosmolike import basics, cosmo3D, structs
    from pycosmolike._translated.lib import gsl
    npanel = len(lnm_edges) - 1
    ntail = 0
    if npanel >= 11:
        ntail = 11
        for edge in range(12):
            if math.fabs(lnm_edges[edge] - (-40.0 + 4.0*edge)*math.log(10.0)) > 1.e-12:
                ntail = 0
    tail_nquad = 32 if nquad <= 96 else nquad//2
    tail_nodes = ntail*tail_nquad
    nmass = tail_nodes + (npanel - ntail)*nquad
    rho_cb = structs.cosmology.rho_crit*cosmo3D.omega_halo_field()
    mass = np.empty((3, nmass))
    rule = basics.malloc_gslint_glfixed(nquad)
    tail_rule = basics.malloc_gslint_glfixed(tail_nquad)
    for panel in range(npanel):
        count = tail_nquad if panel < ntail else nquad
        start = panel*tail_nquad if panel < ntail else tail_nodes + (panel - ntail)*nquad
        for node in range(count):
            _, lnm, measure = gsl.gsl_integration_glfixed_point(lnm_edges[panel], lnm_edges[panel + 1], node, 0.0,
                                                                0.0, tail_rule if panel < ntail else rule)
            mass[0, start + node] = math.exp(lnm)
            mass[1, start + node] = mass[0, start + node]/rho_cb
            mass[2, start + node] = measure/mass[1, start + node]
    gsl.gsl_integration_glfixed_table_free(rule)
    gsl.gsl_integration_glfixed_table_free(tail_rule)
    return mass, math.exp(lnm_edges[0]), (tail_nodes, ntail, tail_nquad)


def halo_weights_and_profiles(a: np.array, k: np.array, mass, mass_min, tail, gc: np.array) -> tuple:
    """At the scale factors a [na] and wavenumbers k [na][nk] (c/H0 units): the mass weights [5][na][nmass] of the
    halo moments, the matter profiles u_m [na][nk][nmass], and the galaxy profiles u_g [nlens][na][nk][nmass] at the
    concentrations gc c (`halo_moments_cov`, stages 2 and 3, by the same kernels)."""
    from pycosmolike._translated.cosmolike import cosmo3D, halo, structs
    from pycosmolike.kernels.halo import _halo_moments_cov_profile_nb, _halo_moments_cov_weights_nb
    model = int(structs.like.halo_model[2])
    na, nmass = len(a), mass.shape[1]
    hb = np.zeros((na, 11))
    fp = np.zeros((na, 10))
    for row in range(na):
        p = halo.hb1nu_params_at(a[row])
        hb[row] = [p.model, p.ALPHA, p.pa, p.dca, p.BETA, p.GAMMA, p.SMT_A, p.SMT_SA, p.SMT_SAB, p.SMT_BC,
                   p.SMT_INV]
        q = halo.fnu_params_at(a[row])
        fp[row] = [q.model, q.alpha, q.beta, q.gamma, q.phi, q.eta, q.t08_amp, q.t08_q, q.t08_b, q.t08_c]
    sf = cosmo3D.sigma_fields_
    grid = (sf.lnm0, sf.lnm1, sf.dlnm, sf.amin, sf.da, sf.nmass, sf.na)
    weights = np.empty((5, na, nmass))
    concentration = np.empty((na, nmass + 1))
    completion = np.empty(na)
    _halo_moments_cov_weights_nb(np.ascontiguousarray(a, dtype=np.float64), mass, hb, fp, model,
                                 np.ascontiguousarray(sf.table[0, halo.HALO_FIELD_CB]),
                                 np.ascontiguousarray(sf.table[1, halo.HALO_FIELD_CB]), *grid, *tail, mass_min,
                                 weights, concentration, completion)
    nfw = halo.nfw_
    rho_delta = halo.Delta*structs.cosmology.rho_crit*structs.cosmology.Omega_m
    k = np.ascontiguousarray(k, dtype=np.float64)

    def profile(conc):
        out = np.empty((na, k.shape[1], nmass + 1))
        _halo_moments_cov_profile_nb(k, mass, mass_min, np.ascontiguousarray(conc), np.ascontiguousarray(nfw.tab),
                                     nfw.lim[0], nfw.inv_spacing, nfw.n_nodes, rho_delta, out)
        return out[:, :, :nmass]

    u_m = profile(concentration)
    u_g = np.array([u_m if g == 1.0 else profile(concentration*g) for g in gc])
    return weights, u_m, u_g


def occupation(mass: np.array, nlens: int) -> tuple:
    """The HOD's occupation at the mass nodes: f_c N_c [nlens][nmass] and N_s [nlens][nmass] (`HOD_nc`, `HOD_ns`,
    `HOD_fc`; the HOD does not evolve, a only range-checked), and gc [nlens]. Zero outside the masses of the HOD's own
    density integral (`hod_tables`: from 10^(lg M_min - 2) to the halo model's largest mass), since `HOD_ns` is
    floored at 1e-15, which the abundance of the covariance's lightest nodes (down to 1e-40) would multiply."""
    from pycosmolike._translated.cosmolike import halo, structs
    central = np.zeros((nlens, mass.shape[1]))
    satellite = np.zeros_like(central)
    upper = float(structs.limits.halo_m[structs.RANGE_MAX])
    for i in range(nlens):
        fc = halo.HOD_fc(i)
        lower = 10.0**(float(structs.nuisance.hod[i, 0]) - 2.0)
        for node, m in enumerate(mass[0]):
            if lower <= m <= upper:
                central[i, node] = fc*halo.HOD_nc(m, 0.5, i)
                satellite[i, node] = halo.HOD_ns(m, 0.5, i)
    gc = np.array([float(structs.nuisance.gc[i]) for i in range(nlens)])
    return central, satellite, gc


def row_categories(rows: np.array, nlens: int) -> tuple:
    """Each row's lens bin (-1 for none) and number of galaxy legs (0, 1, or 2); refuses a row with two lens bins."""
    lens = np.full(len(rows), -1)
    legs = np.zeros(len(rows), dtype=int)
    for r, (probe, A, B) in enumerate(rows):
        bins = [f for f in (A, B) if f < nlens]
        if len(bins) == 2 and bins[0] != bins[1]:
            raise ValueError("hod_connected one_halo takes no cross-bin clustering rows (the HOD has none)")
        if bins:
            lens[r], legs[r] = bins[0], len(bins)
    return lens, legs


def expand_rows(per_shell: np.array, pair_window: np.array, row_combo: np.array, ncombo: int,
                nbin: int) -> np.array:
    """The correction between entries (row r, bin t) and (row q, bin u):
    sum over shells s of w_r(s) w_q(s) per_shell[s][c_r nbin + t][c_q nbin + u], with w the rows' window products
    `pair_window` [nrow][nshell] and c the rows' combinations `row_combo`. For each pair of combinations, one product
    over the shells: (w_r w_q)[(r, q)][s] times per_shell[s][(t, u)]; per_shell is symmetric, and so is the result.

    """

    nshell = per_shell.shape[0]
    blocks = per_shell.reshape(nshell, ncombo, nbin, ncombo, nbin)
    nrow = len(row_combo)
    members = [np.flatnonzero(row_combo == c) for c in range(ncombo)]
    entries = [(m[:, None]*nbin + np.arange(nbin)[None, :]).ravel() for m in members]
    correction = np.zeros((nrow*nbin, nrow*nbin), dtype=float)
    for c_first in range(ncombo):
        first = members[c_first]
        for c_second in range(c_first, ncombo):
            second = members[c_second]
            if len(first) == 0 or len(second) == 0:
                continue
            pair = (pair_window[first, None, :]*pair_window[None, second, :]).reshape(-1, nshell)
            block = pair @ blocks[:, c_first, :, c_second, :].reshape(nshell, nbin*nbin)
            block = block.reshape(len(first), len(second), nbin, nbin).transpose(0, 2, 1, 3)
            block = block.reshape(len(first)*nbin, len(second)*nbin)
            correction[np.ix_(entries[c_first], entries[c_second])] = block
            if c_second != c_first:
                correction[np.ix_(entries[c_second], entries[c_first])] = block.T
    return correction


def one_halo_correction(settings: dict, geometry: np.array, coarse_ell: np.array, transform: np.array,
                        rows: np.array, nlens: int, nbin: int, pair_window: np.array, measure: np.array,
                        bias: np.array, batch: int = 8, suppression: "callable" = None) -> tuple:
    """The correction to the connected part (ndata, ndata) and its record: the HOD's one-halo trispectrum for every
    pair of rows less the matter one-halo term times the rows' biases (module docstring).

    Parameters: the covariance's resolved `settings` (lnm_edges, halo_mass_nquad); `geometry` [4][nshell] (a, chi,
    f_K, dchi); `coarse_ell` [ncoarse]; `transform` [4 nbin][ncoarse], the compressed operators; `rows` [nrow][3];
    `pair_window` [nrow][nshell], the windows' products with the biases `bias` [nlens] in the lens windows;
    `measure` [nshell], dchi/(area f_K^6); `suppression`, S(k, z) of the choice `feedback` "suppress"
    (`Covariance.feedback_suppression`), which multiplies this term by S(k1) S(k2) as it does the matter one.
    Returns: (correction, record): record holds the HOD densities against `ngal` and the time.
    """
    from pycosmolike._translated.cosmolike import halo
    import time
    started = time.perf_counter()
    rows = np.asarray(rows)
    lens, legs = row_categories(rows, nlens)
    # The row combinations that share a factor: (probe, lens bin, legs).
    keys = sorted(set(zip(rows[:, 0].tolist(), lens.tolist(), legs.tolist())))
    combo = {key: n for n, key in enumerate(keys)}
    row_combo = np.array([combo[(p, b, g)] for p, b, g in zip(rows[:, 0], lens, legs)])
    ncombo = len(keys)
    mass, mass_min, tail = mass_rule(np.asarray(settings["lnm_edges"]), int(settings["halo_mass_nquad"]))
    central, satellite, gc = occupation(mass, nlens)
    volume = mass[1]
    modes = coarse_ell + 0.5
    nshell = geometry.shape[1]
    # The combinations with galaxy legs, by number of legs, and each combination's probe among those present.
    probes = sorted({key[0] for key in keys})
    probe_of = np.array([probes.index(key[0]) for key in keys])
    lensed = [n for n, key in enumerate(keys) if key[2] > 0]
    lensed_bin = np.array([keys[n][1] for n in lensed], dtype=int)
    lensed_legs = np.array([keys[n][2] for n in lensed], dtype=int)
    one_leg, two_legs = lensed_legs == 1, lensed_legs == 2
    used_bins = sorted(set(lensed_bin.tolist()))
    bin_slot = np.array([used_bins.index(b) for b in lensed_bin], dtype=int)
    # Entries [ncombo nbin]: each combination's rows in the probes' matter-only projection, and the lensed ones'.
    probe_entries = (probe_of[:, None]*nbin + np.arange(nbin)[None, :]).ravel()
    lensed_entries = (np.asarray(lensed, dtype=int)[:, None]*nbin + np.arange(nbin)[None, :]).ravel()
    # The centrals' term pairs the lensed combinations of one lens bin only.
    same_bin = np.repeat(np.repeat(lensed_bin[:, None] == lensed_bin[None, :], nbin, axis=0), nbin, axis=1)
    # Each probe's angular operator [nprobe][nbin][ncoarse] and each lensed combination's [nlensed][nbin][ncoarse].
    plain_probe = np.ascontiguousarray(np.stack([transform[p*nbin:(p + 1)*nbin] for p in probes]))
    plain_lensed = np.ascontiguousarray(plain_probe[probe_of[lensed]])
    # Each shell's one-halo matrix between the combinations' entries, times the shell's measure.
    per_shell = np.empty((nshell, ncombo*nbin, ncombo*nbin), dtype=float)
    density_ratio = np.empty((nshell, nlens), dtype=float)
    for begin in range(0, nshell, batch):
        end = min(begin + batch, nshell)
        a = geometry[0, begin:end]
        k = modes[None, :]/geometry[2, begin:end, None]
        weights, u_m, u_g = halo_weights_and_profiles(a, k, mass, mass_min, tail, gc)
        for row, shell in enumerate(range(begin, end)):
            dn = weights[1, row]/volume**2  # (dn/dlnM) dlnM; weights[1] = dn V^2.
            density = (central + satellite) @ dn  # [nlens]
            density_ratio[shell] = density/np.array([halo.ngal(i, a[row]) for i in range(nlens)])
            matter = volume[None, :]*u_m[row]  # [ncoarse][nmass]
            # A row's two legs share one k, so the suppression enters its operator once.
            op_probe, op_lensed = plain_probe, plain_lensed
            if suppression is not None:
                s = suppression(k[row], 1.0/a[row]-1.0)
                op_probe, op_lensed = plain_probe*s, plain_lensed*s
            # The matter legs projected, by probe: one, (V u_m) [nprobe][nbin][nmass], and two, (V u_m)^2.
            matter_one = np.matmul(op_probe, matter)
            matter_two = np.matmul(op_probe, matter**2).reshape(len(probes)*nbin, -1)
            # The lensed combinations, with the occupation and n b, which depend on the mass alone, taken out of the
            # projections (A the operator, s = N_s u_g of the combination's bin, p = f_c N_c):
            # one galaxy leg, [A(V u_m s) + A(V u_m) p]/(n b), its centrals' part A(V u_m) p/(n b);
            # two, [A(s^2) + 2 p A(s)]/(n b)^2, its centrals' part 2 p A(s)/(n b)^2.
            sat = satellite[used_bins][:, None, :]*u_g[used_bins, row]  # [nused][ncoarse][nmass]
            pc = central[lensed_bin][:, None, :]  # [nlensed][1][nmass]
            norm = (density[lensed_bin]*bias[lensed_bin])[:, None, None]
            X_lensed = np.empty((len(lensed), nbin, mass.shape[1]), dtype=float)
            Q = np.empty_like(X_lensed)
            if np.any(one_leg):
                op, slot = op_lensed[one_leg], bin_slot[one_leg]
                own = matter_one[probe_of[lensed][one_leg]]
                Q[one_leg] = own*pc[one_leg]/norm[one_leg]
                X_lensed[one_leg] = np.matmul(op, matter*sat[slot])/norm[one_leg] + Q[one_leg]
            if np.any(two_legs):
                op, slot = op_lensed[two_legs], bin_slot[two_legs]
                Q[two_legs] = 2*pc[two_legs]*np.matmul(op, sat[slot])/norm[two_legs]**2
                X_lensed[two_legs] = np.matmul(op, sat[slot]**2)/norm[two_legs]**2 + Q[two_legs]
            # Every combination's rows [ncombo nbin][nmass], the matter-only ones from the probes'.
            X = matter_two[probe_entries]
            # The sizes given, so that a covariance with no galaxy leg (no lensed combination) takes empty arrays.
            X[lensed_entries] = X_lensed.reshape(len(lensed)*nbin, mass.shape[1])
            Q = Q.reshape(len(lensed)*nbin, mass.shape[1])
            if np.any(dn < 0):
                raise ValueError("hod_connected: the one-halo term met a negative halo abundance on the mass nodes")
            root = np.sqrt(dn)  # The products as Gram matrices: (X dn X^T) = (X root)(X root)^T.
            Xr, Br, Qr = X*root, matter_two*root, Q*root
            D = Xr @ Xr.T
            D -= (Br @ Br.T)[np.ix_(probe_entries, probe_entries)]
            D[np.ix_(lensed_entries, lensed_entries)] -= np.where(same_bin, Qr @ Qr.T, 0.0)
            per_shell[shell] = D*measure[shell]
    correction = expand_rows(per_shell, pair_window, row_combo, ncombo, nbin)
    record = {"density_over_ngal": [float(density_ratio.min()), float(density_ratio.max())],
              "seconds": time.perf_counter() - started}
    return correction, record
