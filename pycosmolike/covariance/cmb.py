"""The covariance of the 3x2pt vector with CMB lensing (a prototype): the cross-spectra of the CMB's convergence with
the lens and the source bins, and its own spectrum, in bands of multipoles, beside a covariance already computed.

Functions
---------
joint_covariance : The joint vector's three parts and total, from a `Covariance` after its `compute`.
nested_variances : The long mode's covariance between a disk and a larger one around it, and the larger one's variance,
    over the smaller one's variance.

Notes
-----
The convergence is one more field beside the lenses and the sources, with its window on the same radial shells, its
spectra with every field, and its reconstruction noise. The Gaussian part is, for the entries sum_l K(l) C^AB(l) and
sum_l K'(l) C^CD(l),

    sum_l K(l) K'(l) (C^AC C^BD + C^AD C^BC)/((2l + 1) f_sky),

each spectrum with its noise where the two fields are one; the super-sample and connected parts are the 3x2pt
covariance's own formulas with that window, on the matter's response and trispectrum taken at the coarse multipoles
themselves (`Covariance._matter_tables` with the identity in place of the operators, so that the cost is the 3x2pt
covariance's matter stage once more). The 3x2pt block is the one computed, unchanged.

Left out: non-Limber terms and redshift-space distortions in the cross-spectra; TATT's terms beyond A1; the shells
beyond the last source, which only the convergence's own spectrum sees, from the super-sample and connected parts;
and what a lensing reconstruction adds beyond its noise (the N1 bias, and the correlation of the noise with the
galaxies' fields).

"""

import numpy as np

PROBES = ("gk", "sk", "kk")


def _shells(cov, result: dict) -> tuple:
    """The radial shells and every field's window split by its leg: (a, chi, f_K, dchi), and the lenses' density and
    magnification, the sources' lensing and linear alignments, [3][nfield][nshell], as the Gaussian part takes them."""
    settings = result["settings"]
    computed = cov.computed
    snapshot = cov._limber_spectra(cov._covariance_bindings(), ell=np.array([computed["ell"]]),
                                   a_edges=settings["a_edges"],
                                   nquad=settings["radial_nquad"], nwindow=settings["nwindow"],
                                   include_ia=(settings.get("gaussian") or {}).get("ia", "none") != "none")
    if not (np.array_equal(snapshot["geometry"], result["geometry"])
            and np.allclose(snapshot["windows"], computed["windows"], rtol=1e-10, atol=0)
            and np.allclose(snapshot["spectra"][0], computed["spectra"], rtol=1e-10, atol=0)):
        raise ValueError("joint_covariance: the model has moved since the covariance was computed; compute it again")
    return snapshot["geometry"], snapshot["windows"]


def _legs(ell: np.array, space: str) -> tuple:
    """The transfers of a convergence leg, l(l+1)/(l+1/2)^2, and of a shear leg in the operators' convention:
    sqrt((l-1) l (l+1)(l+2))/(l+1/2)^2 for the bands of Fourier space, (l-1)(l+2)/(l+1/2)^2 for the angular bins."""
    shear = (ell - 1)*(ell + 2) if space == "real" else np.sqrt((ell - 1)*ell*(ell + 1)*(ell + 2))
    return ell*(ell + 1)/(ell + 0.5)**2, shear/(ell + 0.5)**2


def _coarse(kernel: np.array, ell: np.array, coarse_ell: np.array) -> np.array:
    """Kernels [nbin][nell] onto the linear interpolation weights of the coarse multipoles, uniform in ln(l + 1/2)
    (`covariance.compress_operators`, for one kernel)."""
    grid = np.log(coarse_ell + 0.5)
    position = (np.log(ell + 0.5) - grid[0])/((grid[-1] - grid[0])/(grid.size - 1))
    left = np.minimum(position.astype(int), grid.size - 2)
    fraction = position - left
    out = np.zeros((kernel.shape[0], grid.size))
    for i, row in enumerate(kernel):
        out[i] = (np.bincount(left, row*(1 - fraction), grid.size) + np.bincount(left + 1, row*fraction, grid.size))
    return out


def nested_variances(area_sr: float, ratio: float, power: np.array) -> np.array:
    """The long mode's covariance between a disk and a disk `ratio` times larger around it, and the larger one's
    variance, over the smaller one's variance, on the flat sky [2][nshell]; `power` [nshell][nmode] at L + 1/2. For a
    power that does not depend on the scale, both are 1/ratio, to the sum over multipoles: 1.5% for a larger disk of
    2.8 sr, in proportion to its area."""
    from scipy.special import j1
    modes = np.arange(power.shape[1]) + 0.5
    small, large = (2*j1(modes*t)/(modes*t) for t in np.sqrt(area_sr*np.array([1.0, ratio])/np.pi))
    return np.array([power @ (modes*small*large), power @ (modes*large**2)])/(power @ (modes*small**2))


def _field(cov, result: dict, window: np.array, leg: np.array, ell: np.array) -> tuple:
    """One more field's Limber spectra with every field [nell][nfield], on the covariance's shells and with its
    transfers (`leg` the new field's), and the shells."""
    settings, nlens = result["settings"], result["nlens"]
    geometry, windows = _shells(cov, result)
    conv, spin = _legs(ell, str(settings["space"]))
    nodes = np.geomspace(ell[0] + 0.5, ell[-1] + 0.5, min(ell.size, 200))
    bindings = cov._covariance_bindings()
    power = np.array([bindings.covariance_power(a=float(a), k=np.ascontiguousarray(nodes/f_k), linear=False)
                      for a, f_k in zip(geometry[0], geometry[2])])  # [nshell][nnode]
    from scipy.interpolate import CubicSpline
    measure = geometry[3]*window/geometry[2]**2

    def limber(w):
        # l C(l) at the nodes, then at every multipole.
        values = ((w*measure) @ power).T*nodes[:, None]
        return CubicSpline(np.log(nodes), values)(np.log(ell + 0.5))/(ell + 0.5)[:, None]

    cross = np.empty((ell.size, windows.shape[1]))
    cross[:, :nlens] = limber(windows[0, :nlens]) + conv[:, None]*limber(windows[1, :nlens])
    cross[:, nlens:] = spin[:, None]*limber(windows[1, nlens:] + windows[2, nlens:])
    calibration = settings.get("shear_calibration_m")
    if calibration is not None:
        cross = cross*cov.calibration_factors(calibration, nlens=nlens, nfield=windows.shape[1])
    return cross*leg[:, None], geometry


def _extended(cov, result: dict, window: np.array, leg: np.array, cross: np.array, auto: np.array, noise: np.array,
              rows: np.array, kernels: np.array, auto_area_ratio: float = 1.0) -> dict:
    """The parts of the entries of `rows` (pairs of fields, the new one numbered nfield; [nrow][2]) in the bins of
    `kernels` [nrow][nbin][nell], with the 3x2pt entries and among themselves: each part `cross` [ndata][nextra] and
    `own` [nextra][nextra], and `signal`."""
    settings, ell, nlens = result["settings"], result["ell"], result["nlens"]
    old, new_field = result["rows"], result["field_spectra"].shape[1]
    nbin, nold = kernels.shape[1], result["operators"].shape[1]
    f_sky = settings["area_sr"]/(4*np.pi)
    spectra = np.empty((ell.size, new_field + 1, new_field + 1))
    spectra[:, :-1, :-1] = result["field_spectra"]
    spectra[:, :-1, -1] = spectra[:, -1, :-1] = cross
    spectra[:, -1, -1] = auto
    signal = np.array([kernel @ spectra[:, a, b] for kernel, (a, b) in zip(kernels, rows)])
    noisy = spectra.copy()
    fields = np.arange(new_field)
    noisy[:, fields, fields] += result["noise"]
    noisy[:, -1, -1] += noise
    # The auto-spectrum's own footprint: two entries measured on nested areas share the larger one's modes.
    share = np.where(np.all(np.asarray(rows) == new_field, axis=1), 1/auto_area_ratio, 1.0)

    def gaussian(first, first_kernels, second, shares):
        out = np.empty((len(first), first_kernels[0].shape[0], len(second), nbin))
        for i, (a, b) in enumerate(first):
            for j, (c, d) in enumerate(second):
                product = noisy[:, a, c]*noisy[:, b, d] + noisy[:, a, d]*noisy[:, b, c]
                out[i, :, j] = (first_kernels[i]*(product/((2*ell + 1)*f_sky))) @ kernels[j].T*shares[i, j]
        return out.reshape(len(first)*first_kernels[0].shape[0], -1)

    # The matter's response and trispectrum on the coarse multipoles.
    coarse, geometry = result["coarse_ell"], result["geometry"]
    bindings = cov._covariance_bindings()
    tables = cov._matter_tables(bindings, settings=settings, geometry=geometry, coarse_ell=coarse,
                                transform=np.eye(coarse.size), mask_nell=int(settings["mask_ell_max"]) + 1)
    response = tables["response"] + (tables["tidal"] if settings.get("tidal") is not None else 0.0)
    spin = _legs(ell, str(settings["space"]))[1]
    windows = np.vstack((cov.windows, window))
    mean = np.vstack((cov.windows[:nlens], np.zeros((windows.shape[0] - nlens, windows.shape[1]))))
    kinds, transforms, shells = [], [], []
    for (a, b), values, kernel in zip(rows, signal, kernels):
        legs = np.ones(ell.size)
        for field in (a, b):
            legs = legs*(leg if field == new_field else spin if field >= nlens else 1.0)
        transforms.append(_coarse(kernel*legs, ell, coarse))
        kinds.append(windows[a]*windows[b])
        shells.append(kinds[-1]*(transforms[-1] @ response)/geometry[2]**2 - (mean[a] + mean[b])*values[:, None])
    # The long mode's variance on the auto-spectrum's larger area, over the footprint's: disks on the flat sky.
    ratios = np.ones((len(rows), 2, geometry.shape[1]))
    if auto_area_ratio != 1.0:
        ratios[share != 1.0] = nested_variances(settings["area_sr"], auto_area_ratio, tables["long_power"])
    weight = result["ssc_weight"]
    measure = geometry[3]/(geometry[2]**6*settings["area_sr"])
    old_shells = result["ssc_shell"]
    old_transform = cov._operators["compressed"].reshape(4, nold, -1)
    parts = {"signal": signal, "gaussian_cross": gaussian(old[:, 1:], [result["operators"][p] for p in old[:, 0]], rows,
                                                         np.tile(share, (len(old), 1))),
             "gaussian_own": gaussian(rows, kernels, rows, np.minimum.outer(share, share))}
    size = len(rows)*nbin
    ssc_cross, ssc_own = np.empty((old_shells.shape[0], size)), np.empty((size, size))
    cng_cross, cng_own = np.empty_like(ssc_cross), np.empty_like(ssc_own)
    old_windows = cov.windows[old[:, 1]]*cov.windows[old[:, 2]]
    for j in range(len(rows)):
        at = slice(j*nbin, (j + 1)*nbin)
        ssc_cross[:, at] = (old_shells*(weight*ratios[j, 0])) @ shells[j].T
        half = np.einsum("bk,klm->blm", transforms[j], tables["projected"])  # [nbin][ncoarse][nshell]
        for probe in np.unique(old[:, 0]):
            taken = np.flatnonzero(old[:, 0] == probe)
            pair = np.einsum("tl,blm->tbm", old_transform[probe], half)
            block = np.einsum("tbm,rm->rtb", pair, old_windows[taken]*(kinds[j]*measure*share[j]))
            for row, values in zip(taken, block):
                cng_cross[row*nold:(row + 1)*nold, at] = values
        for i in range(len(rows)):
            to = slice(i*nbin, (i + 1)*nbin)
            both = ratios[i, 1] if share[i] != 1.0 and share[j] != 1.0 else ratios[i, 0]*ratios[j, 0]
            ssc_own[to, at] = (shells[i]*(weight*both)) @ shells[j].T
            cng_own[to, at] = np.einsum("tl,blm,m->tb", transforms[i], half,
                                        kinds[i]*kinds[j]*measure*min(share[i], share[j]))
    if settings.get("connected", "halo") == "none":
        cng_cross[:], cng_own[:] = 0.0, 0.0
    return dict(parts, ssc_cross=ssc_cross, ssc_own=ssc_own, cng_cross=cng_cross, cng_own=cng_own)


def joint_covariance(cov, noise, first: np.array, last: np.array, probes: tuple = PROBES,
                     auto_area_deg2: float = None) -> dict:
    """The covariance of the 3x2pt vector followed by CMB lensing's band powers.

    Parameters
    ----------
    cov : Covariance
        Computed (`compute`) at the active model's point, in either space.
    noise : float or np.array or callable
        The reconstruction noise N_L of the convergence: a white one, an array on the multipoles 2 to the
        covariance's highest, or N(L).
    first, last : np.array of int
        The bands' lowest and highest multipoles, inclusive, within the covariance's multipoles; the covariance's
        own where its spectra are at the bands' centers (`fourier_bands` "centers"), as these then are too.
    probes : tuple of str, default: ("gk", "sk", "kk")
        Among the cross-spectra with every lens bin, those with every source bin, and the auto-spectrum, in this
        order in the vector (that of `cmb_lensing.cmb_lensing_vector`).
    auto_area_deg2 : float, optional
        The area of the auto-spectrum, the footprint within it; by default the footprint's.

    Returns
    -------
    dict
        `gaussian`, `ssc`, `cng`, and `total` (joint, the 3x2pt entries first), `vector` (CMB lensing's band powers,
        on the covariance's own shells), `rows` (the pairs of fields, the convergence numbered after the sources),
        and `ndata` (the number of 3x2pt entries).
    """
    from pycosmolike.cmb_lensing import cmb_window, cmb_lensing_spectra
    result = getattr(cov, "result", None)
    if result is None:
        raise ValueError("joint_covariance: compute the covariance first")
    settings = result["settings"]
    if settings.get("hod") is not None or settings.get("gaussian_nodes") is not None or settings.get("feedback") \
            is not None or settings.get("model_spectra") is not None:
        raise ValueError("joint_covariance: not with the choices galaxies hod, feedback, or spectra model, or with "
                         "gaussian_nodes")
    if not probes or set(probes) - set(PROBES):
        raise ValueError(f"joint_covariance: probes among {PROBES}, not {probes!r}")
    if settings.get("super_sample", "moves") != "moves" or settings.get("survey_mean", "projected") != "projected":
        raise ValueError("joint_covariance: not with the choices super_sample response_held or survey_mean local")
    if settings.get("nonlinear_bias") is not None or settings.get("alignments") == "tatt":
        raise ValueError("joint_covariance: not with the choices nonlinear_bias tree_level or alignments tatt")
    if cov.model is None:
        raise ValueError("joint_covariance: the covariance needs a model")
    cov.model.activate()
    from pycosmolike.covariance.covariance import gaussian_model
    cov._apply_setters(gaussian_model(gaussian=settings.get("gaussian", cov.GAUSSIAN_DEFAULT),
                                      nsource=len(settings["source_density_arcmin2"])))
    ell = result["ell"]
    first, last = np.asarray(first), np.asarray(last)
    if first.shape != last.shape or np.any(first < ell[0]) or np.any(last > ell[-1]) or np.any(last < first):
        raise ValueError(f"joint_covariance: bands first <= last within {int(ell[0])} to {int(ell[-1])}")
    noise = np.asarray(noise(ell) if callable(noise) else noise, dtype=float)*np.ones(ell.size)
    if not np.all(np.isfinite(noise)) or np.any(noise < 0):
        raise ValueError("joint_covariance: the noise must be finite and not negative")
    ratio = 1.0 if auto_area_deg2 is None else auto_area_deg2*(np.pi/180)**2/settings["area_sr"]
    if ratio < 1.0 or ratio*settings["area_sr"] > 4*np.pi:
        raise ValueError("joint_covariance: auto_area_deg2 between the footprint's area and the whole sky's")
    kernel = np.array([np.where((ell >= lo) & (ell <= hi), 2*ell + 1, 0.0) for lo, hi in zip(first, last)])
    kernel /= kernel.sum(axis=1)[:, None]
    window = cmb_window(result["geometry"][0])
    leg = _legs(ell, str(settings["space"]))[0]
    cross, _ = _field(cov, result, window, leg, ell)
    nodes = np.geomspace(ell[0], ell[-1], 80)
    from scipy.interpolate import CubicSpline
    auto = CubicSpline(np.log(nodes), nodes*cmb_lensing_spectra(cov.model, nodes, bins=False)["kk"])(np.log(ell))/ell
    if str(settings["space"]) == "fourier" and settings.get("fourier_bands", "averages") == "centers":
        # The 3x2pt spectra are held at the bands' centers (`Covariance.band_centers_hold`), and so are these.
        if not (np.array_equal(first, settings["band_first"]) and np.array_equal(last, settings["band_last"])):
            raise ValueError("joint_covariance: with fourier_bands centers, the bands are the covariance's own")
        held = cov.band_centers_hold(ell, settings)
        cross, auto, noise = held(cross), held(auto), held(noise)
    nfield = cross.shape[1]
    rows = []
    for probe in PROBES:
        if probe in probes:
            rows += {"gk": [(i, nfield) for i in range(result["nlens"])],
                     "sk": [(i, nfield) for i in range(result["nlens"], nfield)], "kk": [(nfield, nfield)]}[probe]
    kernels = np.repeat(kernel[None], len(rows), axis=0)
    if str(settings["space"]) == "real":  # The band powers of sk itself, not of the angular operators' convention.
        shear = [i for i, (field, _) in enumerate(rows) if result["nlens"] <= field < nfield]
        kernels[shear] /= np.sqrt((ell - 1)*(ell + 2)/(ell*(ell + 1)))
    parts = _extended(cov, result, window, leg, cross, auto, noise, np.array(rows), kernels, ratio)
    out = {name: np.block([[result[name], parts[f"{name}_cross"]], [parts[f"{name}_cross"].T, parts[f"{name}_own"]]])
           for name in ("gaussian", "ssc", "cng")}
    return dict(out, total=out["gaussian"] + out["ssc"] + out["cng"], vector=parts["signal"].ravel(),
                rows=np.array(rows), ndata=result["total"].shape[0])
