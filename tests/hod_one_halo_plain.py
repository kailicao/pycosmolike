"""The plain form of the HOD's one-halo correction (`pycosmolike.covariance.hod_trispectrum.one_halo_correction`),
the reference that tests/cov_hod.py, part 4, holds the faster form to: the function as first written (pycosmolike's
commit 368b3e2), before the occupation was applied after the angular projection and the shells' terms were summed by
one product per pair of combinations.

Functions
---------
one_halo_correction_plain : The correction and its record, as `one_halo_correction` gives them.

"""

import numpy as np


def one_halo_correction_plain(settings: dict, geometry: np.array, coarse_ell: np.array, transform: np.array,
                              rows: np.array, nlens: int, nbin: int, pair_window: np.array, measure: np.array,
                              bias: np.array, batch: int = 8, suppression: "callable" = None) -> tuple:
    """`hod_trispectrum.one_halo_correction` as it was written first: the same arguments and result, with each
    combination's factor projected per multipole and mass and the shells' terms added to the whole matrix one shell
    at a time.

    Parameters: the covariance's resolved `settings` (lnm_edges, halo_mass_nquad); `geometry` [4][nshell] (a, chi,
    f_K, dchi); `coarse_ell` [ncoarse]; `transform` [4 nbin][ncoarse], the compressed operators; `rows` [nrow][3];
    `pair_window` [nrow][nshell], the windows' products with the biases `bias` [nlens] in the lens windows;
    `measure` [nshell], dchi/(area f_K^6).
    Returns: (correction, record): record holds the HOD densities against `ngal` and the time.

    """

    import time

    from pycosmolike._translated.cosmolike import halo
    from pycosmolike.covariance.hod_trispectrum import (halo_weights_and_profiles, mass_rule, occupation,
                                                       row_categories)
    if suppression is not None:
        raise ValueError("one_halo_correction_plain has no baryonic suppression")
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
    index = (row_combo[:, None]*nbin + np.arange(nbin)[None, :]).ravel()  # Each entry's row in the combinations.
    same = np.array([[keys[x][1] >= 0 and keys[x][1] == keys[y][1] for y in range(ncombo)] for x in range(ncombo)])
    same_entries = np.repeat(np.repeat(same, nbin, axis=0), nbin, axis=1)
    window = np.repeat(pair_window, nbin, axis=0)  # [ndata][nshell]
    correction = np.zeros((len(index), len(index)), dtype=float)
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
            factor = np.empty((ncombo, len(coarse_ell), mass.shape[1]), dtype=float)
            centrals = np.zeros_like(factor)
            plain = np.empty_like(factor)
            for (probe, b, g), n in combo.items():
                plain[n] = matter**2
                if g == 0:
                    factor[n] = matter**2
                    continue
                ug = u_g[b, row]
                ns, pc = satellite[b][None, :], central[b][None, :]
                if g == 1:
                    factor[n] = matter*(ns*ug + pc)/(density[b]*bias[b])
                    centrals[n] = matter*pc/(density[b]*bias[b])
                else:
                    factor[n] = (ns**2*ug**2 + 2*pc*ns*ug)/(density[b]*bias[b])**2
                    centrals[n] = 2*pc*ns*ug/(density[b]*bias[b])**2
            # Projected on each combination's angular operator: [ncombo nbin][nmass].
            op = np.array([transform[keys[n][0]*nbin:(keys[n][0] + 1)*nbin] for n in range(ncombo)])
            X = np.einsum("ctl,clm->ctm", op, factor).reshape(ncombo*nbin, -1)
            Q = np.einsum("ctl,clm->ctm", op, centrals).reshape(ncombo*nbin, -1)
            B = np.einsum("ctl,clm->ctm", op, plain).reshape(ncombo*nbin, -1)
            D = (X*dn) @ X.T - (B*dn) @ B.T - np.where(same_entries, (Q*dn) @ Q.T, 0.0)
            w = window[:, shell]
            correction += (w[:, None]*w[None, :]*measure[shell])*D[np.ix_(index, index)]
    record = {"density_over_ngal": [float(density_ratio.min()), float(density_ratio.max())],
              "seconds": time.perf_counter() - started}
    return correction, record
