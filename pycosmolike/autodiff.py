"""Exact derivatives by forward-mode dual numbers, a prototype: the shear Limber spectra written as array functions of
dual numbers, so that one evaluation gives the spectra and their derivatives in the sources' photo-z shifts.

Classes
-------
Dual : An array with tangents, one per parameter, carried through arithmetic and the functions here.

Functions
---------
shear_limber : The shear spectra C_ss^ij(l) in Limber (no alignments), and their derivatives in the photo-z shifts.
limber_3x2pt : The shear, galaxy-galaxy lensing, and clustering spectra in Limber (linear bias, no alignments,
    magnification, or RSD), and their derivatives in the sources' and lenses' photo-z shifts and the linear biases.
nz_spline : The n(z) histograms of a file as natural cubic splines, normalized, for `shear_limber`.

Notes
-----
The package's kernels (`pycosmolike/kernels/`) are compiled by Numba for float arguments, so neither a framework of
automatic differentiation nor complex steps pass through them. This module restates one chain, the sources' n(z)
shifted by dz_j, their lensing efficiency, and the Limber integral, in NumPy on `Dual` arrays: The value is the
package's within the n(z) interpolation's difference, and the tangents are exact derivatives of the restated
function, with no step to choose (the Fisher paper's photo-z derivatives needed a step search). The cosmology enters
through the power tables, which CAMB gives without derivatives, so the derivatives here are those of the nuisance
parameters only; a port of the kernels to a framework such as JAX would carry the same structure.

The spectra (flat space, f_K = chi; chi in Mpc/h, P in (Mpc/h)^3):
    C^ij(l) = int dchi W_i(chi) W_j(chi)/chi^2 P_NL((l + 1/2)/chi, z(chi)),
    W_i(chi) = (3/2) Omega_m (H0/c)^2 chi/a(chi) int_chi dchi' n_i(z(chi') - dz_i) (dz/dchi') (chi' - chi)/chi'
for a source bin, and W_i(chi) = b_i n_i(z(chi) - dz_i) dz/dchi for a lens bin.
"""

import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline

C_KMS = 299792.458


class Dual:
    """An array `value` with `tangent`, its derivative in each of `nparam` parameters (shape `(nparam,) +
    value.shape`)."""

    __array_priority__ = 100

    def __init__(self, value, tangent=None, nparam: int = None) -> None:
        self.value = np.asarray(value, dtype=float)
        if tangent is None:
            tangent = np.zeros((nparam,) + self.value.shape)
        self.tangent = np.asarray(tangent, dtype=float)

    @property
    def nparam(self) -> int:
        return self.tangent.shape[0]

    def __add__(self, other):
        if isinstance(other, Dual):
            return Dual(self.value + other.value, self.tangent + other.tangent)
        other = np.asarray(other, dtype=float)
        shape = (self.nparam,) + np.broadcast_shapes(self.value.shape, other.shape)
        return Dual(self.value + other, np.broadcast_to(self.tangent, shape))

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.value, -self.tangent)

    def __sub__(self, other):
        return self + (-other if isinstance(other, Dual) else -np.asarray(other, dtype=float))

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if isinstance(other, Dual):
            return Dual(self.value*other.value, self.tangent*other.value + self.value*other.tangent)
        other = np.asarray(other, dtype=float)  # A constant: no tangent of its own.
        return Dual(self.value*other, self.tangent*other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, Dual):
            return Dual(self.value/other.value,
                        (self.tangent*other.value - self.value*other.tangent)/other.value**2)
        other = np.asarray(other, dtype=float)
        return Dual(self.value/other, self.tangent/other)

    def __rtruediv__(self, other):
        other = np.asarray(other, dtype=float)  # A constant over a dual.
        return Dual(other/self.value, -other*self.tangent/self.value**2)

    def __getitem__(self, index):
        index = index if isinstance(index, tuple) else (index,)
        return Dual(self.value[index], self.tangent[(slice(None),) + index])

    def sum(self, axis):
        return Dual(self.value.sum(axis=axis), self.tangent.sum(axis=axis + 1 if axis >= 0 else axis))


def matmul(a: np.array, x: Dual) -> Dual:
    """A constant matrix times a dual array along the dual's first axis: a @ x."""
    return Dual(a @ x.value, np.einsum("ij,pj...->pi...", a, x.tangent))


def nz_spline(path: str, zmid: bool = True) -> list:
    """The n(z) of each bin of a histogram file (z, then a column per bin), normalized to unit integral, as natural
    cubic splines in z, at the bins' midpoints when `zmid` (CosmoLike's convention), zero outside the table."""
    t = np.loadtxt(path)
    z = t[:, 0] + (0.5*(t[1, 0] - t[0, 0]) if zmid else 0.0)
    out = []
    for column in t[:, 1:].T:
        s = CubicSpline(z, column, bc_type="natural")
        out.append(CubicSpline(z, column/s.integrate(z[0], z[-1]), bc_type="natural"))
    return out


def _shifted(splines: list, z: np.array, dz: Dual, zlo: float, zhi: float) -> Dual:
    """n_i(z - dz_i) on a grid z, each bin's tangent the derivative -n_i'(z - dz_i) in its own dz_i."""
    nbin = len(splines)
    value = np.empty((nbin, z.size))
    slope = np.empty((nbin, z.size))
    for i, s in enumerate(splines):
        x = z - dz.value[i]
        inside = (x >= zlo) & (x <= zhi)
        value[i] = np.where(inside, s(x), 0.0)
        slope[i] = np.where(inside, -s(x, 1), 0.0)
    tangent = dz.tangent[:, :, None]*slope[None, :, :]
    return Dual(value, tangent)


def limber_3x2pt(ell: np.array, tables: dict, nz_source: list, dz_source: np.array, nz_lens: list = None,
                 dz_lens: np.array = None, bias: np.array = None, nchi: int = 2000) -> dict:
    """The 3x2pt spectra in Limber, with linear bias and without alignments, magnification, or RSD, with their
    derivatives in the parameters (dz_source, then dz_lens, then bias, in that order along the tangents' first axis).

    Parameters
    ----------
    ell : np.array, shape: `(nell,)`
    tables : dict
        `likelihood_tables`'s: `omegam`, `log10k_2D`, `z_2D`, `lnP_nonlinear`, `z_1D`, `chi`.
    nz_source, nz_lens : list
        The bins' n(z) splines (`nz_spline`); without lenses, the shear spectra alone.
    dz_source, dz_lens : np.array
        The photo-z shifts (n_i evaluated at z - dz_i), at most 0.5 in size.
    bias : np.array
        The lens bins' linear biases.
    nchi : int, default: 2000
        The comoving-distance nodes of the integrals (the trapezoidal rule).

    Returns
    -------
    dict
        `"ss"` `(nsource, nsource, nell)`, and with lenses `"gs"` `(nlens, nsource, nell)` (lens first) and `"gg"`
        `(nlens, nlens, nell)`, each a `Dual` with tangents `(nparam, ...)`; `"names"`, the parameters' names
        (`dz_source_<i>`, `dz_lens_<i>`, `b1_<i>`, from 1).
    """
    ns = len(nz_source)
    nl = 0 if nz_lens is None else len(nz_lens)
    nparam = ns + 2*nl
    dz_source = np.asarray(dz_source, dtype=float)
    shifts = [np.abs(dz_source)] + ([] if nl == 0 else [np.abs(np.asarray(dz_lens, dtype=float))])
    if any(np.any(x > 0.5) for x in shifts):
        raise ValueError("limber_3x2pt: photo-z shifts beyond 0.5")
    z1, chi1 = np.asarray(tables["z_1D"]), np.asarray(tables["chi"])
    zhi = max(float(nz_source[0].x[-1]), 0.0 if nl == 0 else float(nz_lens[0].x[-1]))
    zmax = min(z1[-1], zhi + 0.5)  # The grid does not depend on the shifts (it holds shifts up to 0.5).
    chi = np.linspace(chi1[1], np.interp(zmax, z1, chi1), nchi)
    z = np.interp(chi, chi1, z1)
    dzdchi = np.gradient(z, chi)
    a = 1.0/(1.0 + z)
    step = np.full(nchi, chi[1] - chi[0])
    step[[0, -1]] *= 0.5

    def seeded(values, first):  # The parameters `values`, seeded at their place among the nparam.
        tangent = np.zeros((nparam, len(values)))
        tangent[first:first + len(values)] = np.eye(len(values))
        return Dual(np.asarray(values, dtype=float), tangent)

    # The sources' lensing efficiency: the inner integral int_chi dchi' p(chi') (1 - chi/chi').
    src = nz_source[0]
    p = _shifted(nz_source, z, seeded(dz_source, 0), float(src.x[0]), float(src.x[-1]))*dzdchi
    kernel = np.clip(1.0 - chi[:, None]/chi[None, :], 0.0, None)*step[None, :]
    kernel[np.tril_indices(nchi, -1)] = 0.0
    inner = matmul(kernel, Dual(p.value.T, np.swapaxes(p.tangent, 1, 2)))  # (nchi, ns)
    amplitude = 1.5*float(tables["omegam"])*(100.0/C_KMS)**2*chi/a
    windows = {"s": Dual(inner.value.T*amplitude, np.swapaxes(inner.tangent, 1, 2)*amplitude)}  # (ns, nchi)
    if nl:
        lens = nz_lens[0]
        n = _shifted(nz_lens, z, seeded(dz_lens, ns), float(lens.x[0]), float(lens.x[-1]))*dzdchi
        b = seeded(bias, ns + nl)
        windows["g"] = Dual(n.value*b.value[:, None],
                            n.tangent*b.value[None, :, None] + b.tangent[:, :, None]*n.value[None, :, :])
    # The power at k = (l + 1/2)/chi, z(chi).
    logk, zt = np.asarray(tables["log10k_2D"]), np.asarray(tables["z_2D"])
    lnP = np.asarray(tables["lnP_nonlinear"]).reshape(zt.size, logk.size, order="F")
    spline = RectBivariateSpline(zt, logk, lnP)
    k = (np.asarray(ell, dtype=float)[:, None] + 0.5)/chi[None, :]
    P = np.exp(spline.ev(np.broadcast_to(z, k.shape), np.log10(k)))  # (nell, nchi)
    weight = step*P/chi**2  # (nell, nchi)

    def spectra(x, y):
        value = np.einsum("ic,jc,lc->ijl", x.value, y.value, weight)
        tangent = (np.einsum("pic,jc,lc->pijl", x.tangent, y.value, weight)
                   + np.einsum("ic,pjc,lc->pijl", x.value, y.tangent, weight))
        return Dual(value, tangent)

    out = {"ss": spectra(windows["s"], windows["s"]),
           "names": [f"dz_source_{i + 1}" for i in range(ns)] + [f"dz_lens_{i + 1}" for i in range(nl)]
           + [f"b1_{i + 1}" for i in range(nl)]}
    if nl:
        out["gs"] = spectra(windows["g"], windows["s"])
        out["gg"] = spectra(windows["g"], windows["g"])
    return out


def shear_limber(ell: np.array, tables: dict, nz: list, dz: np.array, nchi: int = 2000) -> Dual:
    """The shear spectra C^ij(l) in Limber without alignments, with their derivatives in the photo-z shifts
    (`limber_3x2pt` without lenses).

    Returns
    -------
    Dual
        `value` `(nbin, nbin, nell)`; `tangent` `(nbin, nbin, nbin, nell)`, the derivative in dz_p first.
    """
    return limber_3x2pt(ell, tables, nz, dz, nchi=nchi)["ss"]
