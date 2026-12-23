"""Weak lensing flexion's power spectra and their signal-to-noise ratio, beside the shear's (a prototype).

Functions
---------
convergence_spectra : The source bins' convergence spectra, every pair, at the active model's point.
flexion_noise : The white noise of a flexion component's field from a dispersion per galaxy and the densities.
signal_to_noise : The signal-to-noise ratio of the shear-shear, shear-flexion, and flexion-flexion spectra.

Notes
-----
On the flat sky the flexion F is the convergence's gradient and G the third derivatives' spin-3 part, so that both have
the spectrum P_F(l) = P_G(l) = l^2 P_kappa(l), and l P_kappa(l) with the shear (Bacon et al. 2006, astro-ph/0504478).
The spectra grow toward small scales, where the flexion's noise per galaxy, a dispersion per arcsecond, is white: the
highest multipole is the user's choice, and with it the result. Limber, without intrinsic flexion or alignments; the
covariance is Gaussian, so that the ratio is an upper limit where the fields are nonlinear.

"""

import numpy as np

ARCSEC = np.pi/(180.0*3600.0)
ARCMIN2_PER_SR = (180.0*60.0/np.pi)**2


def convergence_spectra(model, ell: np.array, nquad: int = 256) -> np.array:
    """The convergence's Limber spectra of every pair of source bins, [nell][nsource][nsource], with the model's
    nonlinear matter power at k = (l + 1/2)/f_K (beyond its tables, their extrapolation); no transfer of a shear's
    spin, which is 1 within 1/l^2."""
    from pycosmolike._translated.cosmolike import cosmo3D, radial_weights, redshift_spline, structs
    model.activate()
    ell = np.asarray(ell, dtype=float)
    nsource = structs.redshift.shear_nbin
    # Panels in ln(1 - a), so that the nearest shells, where the highest multipoles gather, are resolved.
    low, high = min(redshift_spline.amin_source(s) for s in range(nsource)), 1.0 - 1e-4
    x, w = np.polynomial.legendre.leggauss(nquad)
    edges = np.log([1.0 - high, 1.0 - low])
    span = 0.5*(edges[1] - edges[0])
    distance = np.exp(span*x + 0.5*(edges[0] + edges[1]))  # 1 - a
    total = np.zeros((ell.size, nsource, nsource))
    for gap, weight in zip(distance, w*span*distance):
        a = 1.0 - gap
        c = cosmo3D.chi_all(a)
        f_k = cosmo3D.f_K(c.chi)
        window = np.array([radial_weights.W_kappa(a, f_k, s) for s in range(nsource)])
        power = np.array([cosmo3D.Pdelta((x_ + 0.5)/f_k, a) for x_ in ell])
        total += (weight*c.dchida/f_k**2)*power[:, None, None]*(window[:, None]*window[None, :])
    return total


def flexion_noise(dispersion_per_arcsec, density_arcmin2) -> np.array:
    """The noise power sigma^2/n of a flexion field in each source bin, per component, for a dispersion of one galaxy's
    flexion per component (1/arcsec) and the bins' densities (1/arcmin^2); in 1/rad^2 sr, beside l^2 P_kappa."""
    density = np.asarray(density_arcmin2, dtype=float)
    dispersion = np.asarray(dispersion_per_arcsec, dtype=float)*np.ones(density.shape)
    if np.any(density <= 0) or np.any(dispersion <= 0):
        raise ValueError("flexion_noise: positive densities and dispersions")
    return (dispersion/ARCSEC)**2/(density*ARCMIN2_PER_SR)


def signal_to_noise(kappa: np.array, ell: np.array, shear_noise: np.array, flexion_noise_power: np.array,
                    area_deg2: float, lmin: float = None, lmax: float = None) -> dict:
    """The signal-to-noise ratio of each kind of spectrum, all pairs of source bins together, with a Gaussian
    covariance: (S/N)^2 = sum_l (2l + 1) f_sky s^T Cov^-1 s, Cov = C^AC C^BD + C^AD C^BC with the noise.

    Parameters
    ----------
    kappa : np.array, shape: `(nell, nsource, nsource)`
        The convergence's spectra at `ell`, interpolated between them (their logarithms, in ln l).
    ell : np.array
    shear_noise, flexion_noise_power : np.array, shape: `(nsource,)`
        The noise powers: sigma_e^2/n (`covariance.noise_powers`), and `flexion_noise`'s.
    area_deg2 : float
    lmin, lmax : float, optional
        The range of multipoles; by default `ell`'s.

    Returns
    -------
    dict
        `shear`, `shear_flexion`, `flexion` (each kind of spectrum alone), and `both` (the two fields' information
        together, (1/2) tr (C^-1 S)^2 per mode).
    """
    ell = np.asarray(ell, dtype=float)
    lmin, lmax = ell[0] if lmin is None else lmin, ell[-1] if lmax is None else lmax
    if lmin < ell[0] or lmax > ell[-1] or lmax <= lmin:
        raise ValueError("signal_to_noise: lmin < lmax within the multipoles given")
    # The sum over multipoles as an integral in ln l, on nodes of its own.
    x, w = np.polynomial.legendre.leggauss(200)
    span = 0.5*np.log(lmax/lmin)
    nodes = np.exp(span*x + 0.5*np.log(lmax*lmin))
    modes = w*span*nodes*(2*nodes + 1)*area_deg2*(np.pi/180.0)**2/(4*np.pi)
    n = kappa.shape[1]
    spectra = np.exp(np.array([[np.interp(np.log(nodes), np.log(ell), np.log(kappa[:, i, j])) for j in range(n)]
                               for i in range(n)])).transpose(2, 0, 1)
    square = {name: 0.0 for name in ("shear", "shear_flexion", "flexion", "both")}
    upper = np.array([(i, j) for i in range(n) for j in range(i, n)])
    every = np.array([(i, j) for i in range(n) for j in range(n)])
    for l_, mode, k in zip(nodes, modes, spectra):
        signal = np.block([[k, l_*k], [l_*k, l_**2*k]])
        total = signal + np.diag(np.concatenate((shear_noise, flexion_noise_power)))
        for name, pairs in (("shear", upper), ("shear_flexion", every + [0, n]), ("flexion", upper + n)):
            a, b = pairs.T
            cov = total[np.ix_(a, a)]*total[np.ix_(b, b)] + total[np.ix_(a, b)]*total[np.ix_(b, a)]
            s = signal[a, b]
            size = np.sqrt(np.diag(cov))
            square[name] += mode*(s/size) @ np.linalg.solve(cov/np.outer(size, size), s/size)
        ratio = np.linalg.solve(total, signal)
        square["both"] += mode*0.5*np.trace(ratio @ ratio)
    return {name: float(np.sqrt(value)) for name, value in square.items()}
