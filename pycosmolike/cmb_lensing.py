"""CMB lensing, a prototype: the CMB convergence's Limber spectra with the data vector's own tracers, kk, gk, and sk.

Functions
---------
cmb_lensing_spectra : C_kk(l), C_gk(l) for every lens bin, and C_sk(l) for every source bin, at the active model's
    point.
cmb_lensing_vector : The same spectra averaged over bands of multipoles, one vector.
cmb_window : The CMB convergence's window W_k on a set of scale factors.
interpolated_spectra : `cmb_lensing_spectra` at every multipole of a set, from a spline through a few of them.

Notes
-----
A prototype behind its own functions: `pycosmolike.covariance.cmb` gives the vector's covariance, with the 3x2pt
vector's; no layout or likelihood reads them yet. It follows
CosmoLike's CMB-lensing code (cosmolike/cosmo2D.c: `int_for_C_kk_limber`, `C_gk_tomo_limber`, `C_ks_tomo_limber`;
cosmolike/radial_weights.c: `W_k`; cosmolike/redshift_spline.c: `g_cmb`), which pycosmolike's translation does not
hold: the CMB convergence window W_k(a) = 1.5 Omega_m f_K/a g_cmb(a), with g_cmb = f_K(chi_cmb - chi)/f_K(chi_cmb) and
chi_cmb = chi(1/1091); the Limber integrals over a with P_delta at k = (l + 1/2)/f_K; the multipole prefactors
l(l+1)/(l+1/2)^2 for each convergence and sqrt((l-1)l(l+1)(l+2))/(l+1/2)^2 for the shear (Fang et al. 2020a's
conventions, the code's comment citing arXiv:1812.05995, Eqs. 74-79). The galaxies' window is the linear bias's
W_gal plus the magnification's W_mag, the sources' the lensing W_kappa, with the option `alignments` less the linear
alignments' C_1 n_s H/H0 (NLA, or TATT's A1; TATT's other terms are left out); each read
through the translation's functions after the model's `update` (one active model per process). The integrals use a
Gauss-Legendre rule of `nquad` nodes in a; the C's uses its accuracy setting's.

"""

import math

import numpy as np

from pycosmolike.support import deflection


def _rule(a0: float, a1: float, nquad: int) -> tuple:
    x, w = np.polynomial.legendre.leggauss(nquad)
    return 0.5*(a1 - a0)*x + 0.5*(a1 + a0), 0.5*(a1 - a0)*w


def cmb_window(a: np.array) -> np.array:
    """The CMB convergence's window at the scale factors `a`, 1.5 Omega_m f_K/a f_K(chi_cmb - chi)/f_K(chi_cmb), at the
    active model's point; per unit of comoving distance, in c/H0."""
    from pycosmolike._translated.cosmolike import cosmo3D, structs
    chi_cmb = cosmo3D.chi(1.0/1091.0)
    chi = [cosmo3D.chi(float(ai)) for ai in np.atleast_1d(a)]
    window = np.array([1.5*structs.cosmology.Omega_m*cosmo3D.f_K(c)/ai*cosmo3D.f_K(chi_cmb - c)
                       for c, ai in zip(chi, np.atleast_1d(a))])/cosmo3D.f_K(chi_cmb)
    sigma = deflection.factor(np.atleast_1d(a))
    return window if sigma is None else window*sigma


def cmb_lensing_vector(model, first: np.array, last: np.array, probes: tuple = ("gk", "sk", "kk"),
                       alignments: bool = True, nquad: int = 512, nnode: int = 80,
                       calibration: bool = True, centers: np.array = None) -> np.array:
    """The spectra averaged over bands, (2l + 1)-weighted, or at the bands' centers: every lens bin's gk, every source
    bin's sk, then kk.

    Parameters
    ----------
    model : Model
        Updated to the point, and active.
    first, last : np.array of int
        The bands' lowest and highest multipoles, inclusive (`Layout.band_limits`, or others).
    probes : tuple of str
    alignments : bool, default: True
        The linear alignments in sk.
    nquad : int, default: 512
        `cmb_lensing_spectra`'s.
    nnode : int, default: 80
        The spectra are computed at this many multipoles and interpolated between them (a cubic spline in ln l).
    calibration : bool, default: True
        Each sk times 1 + m of its source bin, the model's shear calibration, as in the 3x2pt vector.
    centers : np.array, optional
        Take the spectra at these multipoles, one per band, in place of the averages (`Layout.ell`, where the 3x2pt
        vector's `fourier_bands` is "centers").
    """
    from pycosmolike._translated.cosmolike import structs
    ell = np.arange(int(np.min(first)), int(np.max(last)) + 1, dtype=float) if centers is None \
        else np.asarray(centers, dtype=float)
    spectra = interpolated_spectra(model, ell, alignments, nquad, nnode)
    if calibration:
        m = np.asarray(structs.nuisance.shear_calibration_m[:structs.redshift.shear_nbin])
        spectra["sk"] = spectra["sk"]*(1.0 + m)[:, None]
    if centers is not None:
        return np.concatenate([np.ravel(spectra[probe]) for probe in probes])
    weights = np.array([np.where((ell >= lo) & (ell <= hi), 2*ell + 1, 0.0) for lo, hi in zip(first, last)])
    weights /= weights.sum(axis=1)[:, None]
    return np.concatenate([(np.atleast_2d(spectra[probe]) @ weights.T).ravel() for probe in probes])


def interpolated_spectra(model, ell: np.array, alignments: bool = True, nquad: int = 512, nnode: int = 80) -> dict:
    """`cmb_lensing_spectra` at every multipole of `ell` (ascending), from `nnode` of them."""
    from scipy.interpolate import CubicSpline
    if ell.size <= nnode:
        return cmb_lensing_spectra(model, ell, nquad, alignments)
    nodes = np.geomspace(ell[0], ell[-1], nnode)
    taken = cmb_lensing_spectra(model, nodes, nquad, alignments)
    # l C(l), smooth in ln l; not its logarithm, since a bin's sk can change sign with strong alignments.
    return {probe: CubicSpline(np.log(nodes), value*nodes, axis=-1)(np.log(ell))/ell
            for probe, value in taken.items()}


def cmb_lensing_spectra(model, ell: np.array, nquad: int = 512, alignments: bool = False, bins: bool = True) -> dict:
    """The CMB convergence's Limber spectra at the active model's point.

    Parameters
    ----------
    model : Model
        Updated to the point (`model.update`), and active.
    ell : np.array
        The multipoles.
    nquad : int, default: 512
        The Gauss-Legendre nodes in a of each integral.
    alignments : bool, default: False
        The sources' linear alignments in sk (none with an amplitude of 0).
    bins : bool, default: True
        Compute gk and sk too, not kk alone.

    Returns
    -------
    dict
        `kk` `(nell,)`; `gk` `(nlens, nell)`; `sk` `(nsource, nell)`.
    """
    from pycosmolike._translated.cosmolike import IA, bias, cosmo3D, radial_weights, redshift_spline, structs
    model.activate()
    ell = np.asarray(ell, dtype=float)
    half = ell + 0.5
    conv = ell*(ell + 1.0)/half**2
    spin = np.sqrt(np.maximum((ell - 1.0)*ell*(ell + 1.0)*(ell + 2.0), 0.0))/half**2
    omega_m = structs.cosmology.Omega_m
    chi_cmb = cosmo3D.chi(1.0/1091.0)
    f_cmb = cosmo3D.f_K(chi_cmb)

    def nodes(a0, a1):
        a, w = _rule(a0, a1, nquad)
        fk, dchida, wk, h = (np.empty(nquad) for _ in range(4))
        for i, ai in enumerate(a):
            c = cosmo3D.chi_all(ai)
            fk[i], dchida[i] = cosmo3D.f_K(c.chi), c.dchida
            h[i] = cosmo3D.hoverh0v2(ai, c.dchida)
            wk[i] = 1.5*omega_m*fk[i]/ai*cosmo3D.f_K(chi_cmb - c.chi)/f_cmb
        sigma = deflection.factor(a)
        if sigma is not None:
            wk = wk*sigma
        p = np.array([[cosmo3D.Pdelta(h_ell/fk[i], ai) for h_ell in half] for i, ai in enumerate(a)])  # [node][ell]
        measure = w*dchida/fk**2
        return a, fk, h, wk, p, measure

    amin, amax = structs.limits.a_min*(1.0 + 1e-5), 0.99999
    a, fk, h, wk, p, measure = nodes(amin, amax)
    kk = conv**2*np.einsum("i,ij->j", measure*wk*wk, p)
    if not bins:
        return {"kk": kk}
    nlens, nsource = structs.redshift.clustering_nbin, structs.redshift.shear_nbin
    gk = np.empty((nlens, ell.size))
    for b in range(nlens):
        a, fk, h, wk, p, measure = nodes(redshift_spline.amin_lens(b), redshift_spline.amax_lens(b))
        z = 1.0/a - 1.0
        dens = np.array([bias.gb1(zi, b)*radial_weights.W_gal(ai, b, hi) for zi, ai, hi in zip(z, a, h)])
        mag = np.array([bias.gbmag(zi, b)*radial_weights.W_mag(ai, fi, b) for zi, ai, fi in zip(z, a, fk)])
        gk[b] = conv*(np.einsum("i,ij->j", measure*dens*wk, p) + conv*np.einsum("i,ij->j", measure*mag*wk, p))
    sk = np.empty((nsource, ell.size))
    for s in range(nsource):
        a, fk, h, wk, p, measure = nodes(redshift_spline.amin_source(s), redshift_spline.amax_source(s))
        ws = np.array([radial_weights.W_kappa(ai, fi, s) for ai, fi in zip(a, fk)])
        if alignments:
            ws -= np.array([IA.IA_A1_Z1(ai, cosmo3D.growfac(ai), s)*radial_weights.W_source(ai, s, hi)
                            for ai, hi in zip(a, h)])
        sk[s] = spin*conv*np.einsum("i,ij->j", measure*ws*wk, p)
    if not (math.isfinite(kk.sum()) and np.all(np.isfinite(gk)) and np.all(np.isfinite(sk))):
        raise ValueError("cmb_lensing_spectra: a spectrum is not finite")
    return {"kk": kk, "gk": gk, "sk": sk}
