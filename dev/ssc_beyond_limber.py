"""The super-sample part beyond the long mode's Limber approximation, with and without the tidal term (the test
`ssc_cov.c` 2 of the code's map: Barreira, Krause & Schmidt 2018, arXiv:1711.07467).

CosmoLike's super-sample part (`cosmolike/covariances/ssc_cov.c`) takes the long mode in the Limber approximation:
the background density delta_b(chi) of the footprint W at each distance has the variance

    sigma_b^2(chi) = sum_L (2L + 1) C^W_L P_lin((L + 1/2)/f_K, chi) / (Omega_W^2 f_K^2)

per unit chi (`ssc_mask_variance_cov`; C^W_L the footprint's power, Omega_W its area), and the covariance is
sum_chi dchi sigma_b^2(chi) Phi_i(chi) Phi_j(chi), with Phi the response of each entry to delta_b at chi. On the
curved sky, without Limber (the paper's Eqs. 2.17 to 2.21 in this notation), the long modes at two distances are
correlated:

    Cov_ij = sum_L (2L + 1) C^W_L / Omega_W^2  (2/pi) int dk k^2 F^L_i(k) F^L_j(k),
    F^L_i(k) = sum_chi dchi P_lin(k, chi)^(1/2) [Phi_i(chi) j_L(k chi) + T_i(chi) (j_L(k chi)/6 + j_L''(k chi)/2)],

with the unequal-time power [P_lin(k, chi) P_lin(k, chi')]^(1/2) (linear theory's one growing mode, whose growth near
the horizon depends on k). T_i is the response to the long mode's tidal field: each entry's matter legs with
R_K P_nl = (8/7 - dln P_nl/dln k) P_nl (the tree-level tidal response, the paper's choice) in place of CosmoLike's
response to delta_b, and no count term (the tidal field leaves the mean density alone); a galaxy leg is its linear
bias times the matter's (no tidal bias). The Limber limit of the first term,
(2/pi) int dk k^2 P j_L(k chi) j_L(k chi') -> P((L + 1/2)/chi) delta(chi - chi')/chi^2, is CosmoLike's.

Multipoles below `--lsplit` are summed exactly, the others in the Limber form; `kernel` reports each multipole's
exact-over-Limber ratio, which shows where the two meet.

Usage, from the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA:
    python dev/ssc_beyond_limber.py capture <params.json> <out.npz> [--full] [--footprint <map.hsp>]
    python dev/ssc_beyond_limber.py kernel <capture.npz> <out.npz> [--lsplit N] [--dk F] [--nfine N] [--kreach F]
                                           [--processes N]
    python dev/ssc_beyond_limber.py fisher <capture.npz> <kernel.npz> <derivs.npz> <out.json>
`capture` writes the covariance's parts and its super-sample factors (as they are, the count term alone, and with
the tidal response), for the spherical cap of DC1's area (the C's default) or, with `--footprint`, a footprint's
HealSparse map, every valid pixel observed, with its own area and power (healpy and healsparse, for this check
only); `kernel`, the super-sample part in the Limber form (which reproduces the package's) and exact
without and with the tidal term; `fisher`, the parameter errors with each, from `dev/fisher_covariances.py`'s
derivatives.

Functions
---------
run : One covariance with its super-sample factor, the halo response as it is, zero, or tidal.
footprint_power : A footprint map's area and raw power.
capture : The three runs, the footprint, and the linear power at each shell.
limber_weights : Each shell's Limber weight per multipole, as the package's sigma_b^2 sums it.
fine_setup : The fine grid's arrays, set once in each worker.
exact_multipoles : The exact kernel's three parts, j j, j T, and T T, for a group of multipoles.
kernel : The super-sample part in the three forms.
fisher : The parameter errors with each form.

"""

import json
import os
import sys
import time

import numpy as np

from pycosmolike.forecast import covariance_from_forecast, roman_dc1_settings

SHELL_ROWS = 100  # Fewer than the super-sample factor's rows (one per data entry), more than other projections'.
TIDAL_GROWTH = 8.0/7.0  # The tree-level tidal response's growth term (the paper's G_K).
NK_POWER = 4000  # The linear power's table for the k integral, log-spaced over the k grid's range.
CUT_FRACTION = 1e-5  # The share of a multipole's Limber diagonal left out at the smallest distances.
K_REACH = 4.0  # The k range's top, in units of (L + 1/2) over the smallest distance kept.
NFINE = 2000  # The fine grid's points, even in ln chi.
K_CHUNK = 2000  # The k values computed at once in a worker.
K_LOW_WIDTH = 6.0  # Below k chi_max = L + 1/2 - K_LOW_WIDTH ((L + 1)^(1/3) + 1), j_L is negligible.
POWER_REACH = 4.0  # The power table's top, in units of the highest mask multipole's k at the nearest shell.
LIMBER_SHIFT = 0.5  # Limber's k = (L + 1/2)/chi.
RAW_MASK_TOLERANCE = 1e-8  # The core's check of a raw mask's monopole.
FULL_SKY_SR = 4.0*np.pi  # The sphere's solid angle.
DEG2_PER_SR = np.degrees(1.0)**2  # Square degrees per steradian.
TASKS_PER_PROCESS = 4  # The multipoles' groups per worker, so that the slow high multipoles spread.


def run(settings: dict, mode: str, coarse_ell: np.ndarray = None) -> tuple:
    """The covariance's result, its super-sample factor [ndata][nshell], and the footprint's (mask_cl, area_sr), with
    the halo response as it is ("as is"), 0 ("zero"), or the tidal response R_K P_nl ("tidal", which needs the
    coarse multipoles of an earlier run).

    """

    cov = covariance_from_forecast(settings, os.environ["PYCOSMOLIKE_DATA"])
    ns = cov._covariance_bindings()
    captured = {}
    project, response, variance = ns.covariance_project, ns.covariance_halo_response, ns.covariance_ssc_mask_variance

    def capture_shell(left: np.ndarray, right: np.ndarray, weight: np.ndarray) -> np.ndarray:
        if left is right and left.shape[0] > SHELL_ROWS:  # The super-sample projection (the factor with itself).
            captured["shell"] = np.array(left)
        return project(left=left, right=right, weight=weight)

    def capture_mask(mask_cl: np.ndarray, area_sr: float, distance: np.ndarray, power: np.ndarray) -> np.ndarray:
        captured["mask"] = (np.array(mask_cl), float(area_sr), np.array(power))
        return variance(mask_cl=mask_cl, area_sr=area_sr, distance=distance, power=power)

    def replaced(*args: object, **kwargs: object) -> np.ndarray:
        r = np.array(response(*args, **kwargs))
        power = np.asarray(kwargs["inputs"])[1]  # inputs[1]: the nonlinear power at k = (l + 1/2)/f_K
        if mode == "zero":
            r[1] = 0.0
        else:
            slope = np.gradient(np.log(power), np.log(coarse_ell + LIMBER_SHIFT))
            r[1] = (TIDAL_GROWTH - slope)*power
        return r

    ns.covariance_project, ns.covariance_ssc_mask_variance = capture_shell, capture_mask
    if mode != "as is":
        ns.covariance_halo_response = replaced
    try:
        result = cov.compute()
    finally:
        ns.covariance_project, ns.covariance_halo_response = project, response
        ns.covariance_ssc_mask_variance = variance
    return result, captured["shell"], captured["mask"], ns


def footprint_power(path: str, lmax: int) -> tuple:
    """A HealSparse footprint map's area in square degrees and raw power C_L in sr^2 to `lmax` (healpy's anafast of
    the 0/1 map at its own resolution, no iterations), checked by C_0 = area^2/(4 pi) as the core checks a raw mask
    (`components_interface_cov.cpp`, `check_raw_mask`).

    """

    import healpy as hp
    import healsparse as hs
    footprint = hs.HealSparseMap.read(path)
    nside = footprint.nside_sparse
    full_map = np.zeros(hp.nside2npix(nside), dtype=float)
    full_map[hp.nest2ring(nside, footprint.valid_pixels)] = 1.0
    area = float(full_map.sum()*hp.nside2pixarea(nside))
    power = hp.anafast(full_map, lmax=lmax, iter=0)
    if abs(power[0]/(area**2/FULL_SKY_SR) - 1.0) > RAW_MASK_TOLERANCE:
        raise ValueError(f"--footprint: C_0 of {path} is not area^2/(4 pi) (footprint_power)")
    return area*DEG2_PER_SR, power


def capture(par_file: str, out: str, full: bool, footprint: str = None) -> None:
    """The three runs at the point of `par_file`, with the footprint and the linear power at each shell; writes
    `out`. With `footprint`, a map's area and power in place of the cap of DC1's area.

    """

    with open(par_file) as f:
        params = json.load(f)
    settings = roman_dc1_settings(params, low=not full)
    if footprint:
        settings["area_deg2"], settings["mask_cl"] = footprint_power(footprint, int(settings["mask_ell_max"]))
    result, shell, (mask_cl, area_sr, long_power), ns = run(settings, "as is")
    count = run(settings, "zero")[1]
    tidal = run(settings, "tidal", np.asarray(result["coarse_ell"]))[1] - count  # The matter legs' R_K P alone.
    geometry = np.asarray(result["geometry"])
    a, chi, f_k = geometry[0], geometry[1], geometry[2]
    # The linear power the long mode reads, at each shell's scale factor on a log-spaced table (its growth is
    # scale-dependent near the horizon, so it is not taken as D(a)^2 P(k)), checked against the Limber form's.
    k_table = np.geomspace(LIMBER_SHIFT/chi.max(), POWER_REACH*(len(mask_cl) + LIMBER_SHIFT)/chi.min(), NK_POWER)
    power = np.array([ns.covariance_power(a=float(x), k=k_table, linear=True) for x in a])
    modes = np.arange(len(mask_cl)) + LIMBER_SHIFT
    rebuilt = np.array([np.exp(np.interp(np.log(modes/f_k[n]), np.log(k_table), np.log(power[n])))
                        for n in range(len(a))])
    rebuilt_error = float(np.abs(rebuilt/long_power - 1).max())
    print(f"the long mode's power from the table within {rebuilt_error:.1e}; f_K = chi within "
          f"{np.abs(f_k/chi - 1).max():.1e}", flush=True)
    np.savez(out, gaussian=result["gaussian"], cng=result["cng"], ssc=result["ssc"], rows=result["rows"],
             shell=shell, count=count, tidal=tidal, geometry=geometry, mask_cl=mask_cl, area_sr=area_sr,
             long_power=long_power, k_table=k_table, power_table=power, rebuilt_error=rebuilt_error, full=full,
             params=os.path.basename(par_file))


def limber_weights(z: dict) -> np.ndarray:
    """Each multipole's Limber kernel on the shells, (2L + 1) C^W_L dchi P_lin((L + 1/2)/f_K, chi)/(Omega_W f_K)^2
    [nmask][nshell]: the diagonal of K_L dchi dchi', which sums over L to CosmoLike's dchi sigma_b^2.

    """

    g, mask, area = z["geometry"], z["mask_cl"], float(z["area_sr"])
    ell = np.arange(len(mask))
    return ((2*ell + 1)*mask)[:, None]*(g[3]/(area*g[2])**2)[None, :]*z["long_power"].T


FINE = {}  # The fine grid's arrays, set once in each worker (`fine_setup`).


def fine_setup(arrays: dict) -> None:
    """Keeps the fine grid's arrays in the worker."""
    FINE.update(arrays)


def exact_multipoles(ells: list) -> tuple:
    """The exact kernels of the multipoles `ells` on the fine grid, each weighted by (2L + 1) C^W_L/Omega_W^2 and
    summed (with dchi dchi' and the power's square roots): of the density, j_L j_L; across, j_L t_L; of the tidal
    field, t_L t_L, with t_L = j_L/6 + j_L''/2. Also each multipole's exact and Limber diagonals of the super-sample
    part, summed over the entries, and its number of k.

    """

    from scipy.special import spherical_jn

    chi, dchi, log_power, log_k = FINE["chi"], FINE["dchi"], FINE["log_power"], FINE["log_k"]
    shell, weights, limber = FINE["shell"], FINE["weights"], FINE["limber"]
    nfine = len(chi)
    kjj, kjt, ktt = (np.zeros((nfine, nfine), dtype=float), np.zeros((nfine, nfine), dtype=float),
                     np.zeros((nfine, nfine), dtype=float))
    record = []
    for ell in ells:
        k_low, k_high = FINE["k_range"][ell]
        k_all = np.arange(k_low + FINE["dk"]/2, k_high, FINE["dk"])
        jj, jt, tt = (np.zeros((nfine, nfine), dtype=float), np.zeros((nfine, nfine), dtype=float),
                      np.zeros((nfine, nfine), dtype=float))
        for begin in range(0, len(k_all), K_CHUNK):  # In chunks of k, to bound the worker's memory.
            k = k_all[begin:begin + K_CHUNK]
            x = chi[:, None]*k[None, :]
            j = spherical_jn(ell, x)
            dj = spherical_jn(ell, x, derivative=True)
            t = j/6 + (-2*dj/x - (1 - ell*(ell + 1)/x**2)*j)/2  # j'' from the spherical Bessel equation.
            root = np.exp(0.5*np.array([np.interp(np.log(k), log_k, row) for row in log_power]))
            scale = dchi[:, None]*root*k[None, :]*np.sqrt(2/np.pi*FINE["dk"])
            mj, mt = j*scale, t*scale
            jj += mj @ mj.T
            jt += mj @ mt.T
            tt += mt @ mt.T
        kjj += weights[ell]*jj
        kjt += weights[ell]*jt
        ktt += weights[ell]*tt
        exact = float(np.einsum("in,nm,im->", shell, weights[ell]*jj, shell, optimize=True))
        record.append((ell, exact, float((shell**2 @ limber[ell]).sum()), len(k_all)))
    return kjj, kjt, ktt, record


def kernel(capture_file: str, out: str, lsplit: int, dk_factor: float, processes: int, nfine: int = None,
           k_reach: float = None) -> None:
    """The super-sample part in the Limber form (the package's), and with the multipoles below `lsplit` exact,
    without and with the tidal term; writes `out`.

    The exact multipoles are computed on a grid even in ln chi (NFINE points, the factors interpolated linearly
    between the shells), on which the k integral's period in chi, 2 pi chi/(L + 1/2), is resolved at every distance;
    each multipole's exact kernel less its Limber kernel on the same grid is added to the package's super-sample part.

    """

    from multiprocessing import Pool

    z = dict(np.load(capture_file))
    g = z["geometry"]
    order = np.argsort(g[1])
    chi_node = g[1][order]
    shell, tidal = z["shell"][:, order], z["tidal"][:, order]
    limber_node = limber_weights(z)[:, order]
    package = z["ssc"]
    reproduced = float(np.abs(shell @ (limber_node.sum(0)[:, None]*shell.T) - package).max()/np.abs(package).max())
    # The fine grid starts where the Limber form's diagonal below holds less than CUT_FRACTION of each multipole's.
    diag = (shell**2).sum(0)
    starts = []
    for ell in range(lsplit):
        part = limber_node[ell]*diag
        starts.append(chi_node[np.searchsorted(np.cumsum(part)/part.sum(), CUT_FRACTION)])
    nfine = nfine or NFINE
    k_reach = k_reach or K_REACH
    edges = np.geomspace(min(starts), chi_node[-1], nfine + 1)
    chi = np.sqrt(edges[1:]*edges[:-1])
    dchi = np.diff(edges)
    interp = np.array([np.interp(chi, chi_node, row) for row in np.eye(len(chi_node))]).T  # [nfine][nshell]
    shell_fine, tidal_fine = shell @ interp.T, tidal @ interp.T
    log_k = np.log(z["k_table"])
    log_power = interp @ np.log(z["power_table"][order])  # [nfine][nk]
    mask, area = z["mask_cl"], float(z["area_sr"])
    weights = (2*np.arange(lsplit) + 1)*mask[:lsplit]/area**2
    modes = np.arange(lsplit) + LIMBER_SHIFT
    limber_fine = np.empty((lsplit, len(chi)), dtype=float)
    for f in range(len(chi)):
        limber_fine[:, f] = weights*dchi[f]/chi[f]**2*np.exp(np.interp(np.log(modes/chi[f]), log_k, log_power[f]))
    dk = dk_factor*np.pi/(2*chi[-1])
    k_range = {ell: (max(0.0, ell + LIMBER_SHIFT - K_LOW_WIDTH*((ell + 1)**(1/3) + 1))/chi[-1],
                     k_reach*(ell + LIMBER_SHIFT)/starts[ell]) for ell in range(lsplit)}
    arrays = {"chi": chi, "dchi": dchi, "log_power": log_power, "log_k": log_k, "shell": shell_fine,
              "weights": weights, "limber": limber_fine, "k_range": k_range, "dk": dk}
    kjj, kjt, ktt = (np.zeros((nfine, nfine), dtype=float), np.zeros((nfine, nfine), dtype=float),
                     np.zeros((nfine, nfine), dtype=float))
    records = []
    groups = [list(range(lsplit))[i::processes*TASKS_PER_PROCESS] for i in range(processes*TASKS_PER_PROCESS)]
    with Pool(processes, initializer=fine_setup, initargs=(arrays,)) as pool:
        # In the groups' order, not as the workers finish, so that a rerun adds the same terms in the same order.
        for jj, jt, tt, record in pool.imap(exact_multipoles, [x for x in groups if x]):
            kjj += jj
            kjt += jt
            ktt += tt
            records += record
            for ell, exact, limber, nk in record:
                print(f"L = {ell}: exact over Limber, the diagonal's sum, {exact/limber:.5f} ({nk} k)", flush=True)
    records.sort()
    correction = kjj - np.diag(limber_fine.sum(0))
    exact = package + shell_fine @ correction @ shell_fine.T
    stacked = np.concatenate((shell_fine, tidal_fine), axis=1)
    big = np.block([[correction, kjt], [kjt.T, ktt]])
    exact_tidal = package + stacked @ big @ stacked.T
    fine_limber = float(np.abs(shell_fine @ (limber_fine.sum(0)[:, None]*shell_fine.T)
                               - shell @ (limber_node[:lsplit].sum(0)[:, None]*shell.T)).max()/np.abs(package).max())
    print(f"the Limber form reproduces the package's super-sample part within {reproduced:.1e}; below L = {lsplit}, "
          f"the fine grid's Limber form the shells' within {fine_limber:.1e} of the largest entry", flush=True)
    np.savez(out, limber=package, exact=exact, exact_tidal=exact_tidal, per_ell=np.array(records), lsplit=lsplit,
             dk_factor=dk_factor, nfine=nfine, k_reach=k_reach, reproduced=reproduced, fine_limber=fine_limber)


def fisher(capture_file: str, kernel_file: str, derivs_file: str, out: str) -> None:
    """The parameter errors of DC1's forecast with the package's super-sample part and the two exact forms, for
    3x2pt and for cosmic shear alone, every parameter free and with the challenge's priors on the shear calibrations
    and source photo-z shifts; writes `out`.

    """

    from pycosmolike.fisher import figures_of_merit, fisher_matrix, to_sigma8

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "params",
                           "fisher_dc1_real.json")) as f:
        inp = json.load(f)
    z, k = np.load(capture_file), np.load(kernel_file)
    raw = np.load(derivs_file)
    derivs = to_sigma8({p: raw[p] for p in inp["steps"]}, inp["dsigma8"])
    keep = np.loadtxt(os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real", "dc1.mask"))[:, 1] != 0
    probe = np.asarray(z["rows"])[:, 0].repeat(z["shell"].shape[0]//len(z["rows"]))
    base = z["gaussian"] + z["cng"]
    forms = {name: base + k[name] for name in ("limber", "exact", "exact_tidal")}
    result = {"capture": os.path.basename(capture_file), "kernel": os.path.basename(kernel_file),
              "lsplit": int(k["lsplit"]), "nfine": int(k["nfine"]), "k_reach": float(k["k_reach"])}
    for case, rows, excluded in (("3x2pt", keep, ()), ("cosmic shear", keep & (probe < 2), ("roman_B1_",))):
        names = [p for p in derivs if not p.startswith(excluded)]
        use = {p: derivs[p] for p in names}
        priors = np.diag([1.0/inp["prior_scale"][p]**2 if p.startswith(("roman_DZ_S", "roman_M")) else 0.0
                          for p in names])
        entry = {}
        for form, cov in forms.items():
            F, _ = fisher_matrix(use, cov, names, rows)
            entry[form] = {"free": figures_of_merit(F, names), "priors": figures_of_merit(F, names, priors)}
        for form in ("exact", "exact_tidal"):
            for prior in ("free", "priors"):
                ratio = {p: entry[form][prior]["errors"][p]/entry["limber"][prior]["errors"][p] for p in names}
                worst = max(ratio, key=lambda p: abs(ratio[p] - 1))
                entry[f"{form} over limber, {prior}"] = {"sigma8": ratio["sigma8"], "omegam": ratio["omegam"],
                                                        "largest": [worst, ratio[worst]]}
                print(f"{case}, {form}, {prior}: errors over the package's, sigma8 {ratio['sigma8']:.4f}, Omega_m "
                      f"{ratio['omegam']:.4f}, the largest change {worst} {ratio[worst]:.4f}", flush=True)
        for form in forms:
            for prior in ("free", "priors"):
                fom = entry[form][prior]
                fom["errors"] = {p: float(v) for p, v in fom["errors"].items()}
                fom["FoM1"], fom["FoM2"] = float(fom["FoM1"]), float(fom["FoM2"])
        result[case] = entry
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "capture":
        started = time.perf_counter()
        capture(sys.argv[2], sys.argv[3], "--full" in sys.argv,
                sys.argv[sys.argv.index("--footprint") + 1] if "--footprint" in sys.argv else None)
        print(f"@ t = {time.perf_counter() - started:.6f} s", flush=True)
    elif sys.argv[1] == "fisher":
        fisher(*sys.argv[2:6])
    elif sys.argv[1] == "kernel":
        started = time.perf_counter()
        options = dict(zip(sys.argv[4::2], sys.argv[5::2]))
        kernel(sys.argv[2], sys.argv[3], int(options.get("--lsplit", 100)), float(options.get("--dk", 0.25)),
               int(options.get("--processes", 8)), int(options.get("--nfine", NFINE)),
               float(options.get("--kreach", K_REACH)))
        print(f"@ t = {time.perf_counter() - started:.6f} s", flush=True)
