"""The theory data vector: the probes in the layout's order, with the shear calibration and the point mass.

Classes
-------
DataVector : The masked theory vector of a model at its current point.

Notes
-----
3x2pt, the layout's blocks: {xi_pm, gamma_t, w} in real space, {C_EE, C_gs, C_gg} in Fourier space. The response
tables for physical scale cuts (cosmolike/cosmo2D_scuts.c) belong here too, and are not in this version; the baryonic
principal components are applied by `Likelihood` (`likelihood.use_baryon_pca`).

"""

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # A lower module names a higher one only in type hints.
    from pycosmolike.model import Model


class DataVector:
    """The theory vector of a model: each probe's two-point functions from `TwoPoint`, then
    xi_pm^ij -> (1 + m^i)(1 + m^j) xi_pm^ij, gamma_t^ij -> (1 + m^j)(gamma_t^ij + gamma_t,PM^ij), and w unchanged;
    the entries outside the likelihood's mask are 0.

    Parameters
    ----------
    model : Model
        The model at its current point.
    mask : np.array, shape: `(ndata,)`, dtype: ``int``, optional
        The likelihood's row mask; every row is kept without one.

    Attributes
    ----------
    model : Model
    mask : np.array, shape: `(ndata,)`, dtype: ``int``
        The row mask (1 kept, 0 masked).

    Methods
    -------
    compute : The vector.

    Explained in: pycosmolike/datavector.py#DataVector.
    Corresponds to: cosmolike/generic_interface.hpp#cosmolike_interface::compute_Mx2pt_N_masked,
    cosmolike/generic_interface.hpp#cosmolike_interface::compute_X_N_masked,
    cosmolike/generic_interface.hpp#cosmolike_interface::add_calib_and_set_mask_X_N,
    cosmolike/generic_interface.hpp#cosmolike_interface::compute_add_calib_and_set_mask_Mx2pt_N (3x2pt, P = 1).

    """

    def __init__(self, model: "Model", mask: np.array = None) -> None:
        self.model = model
        self.mask = np.ones(model.layout.ndata, dtype=np.int32) if mask is None else mask

    def compute(self) -> np.array:
        """The masked theory vector.

        Returns
        -------
        np.array, shape: `(ndata,)`, dtype: ``float``

        """
        self.model.require_active("compute_data_vector")
        if self.model.layout.space == "fourier":
            return self._compute_fourier()
        layout, two_point = self.model.layout, self.model.two_point
        nt = layout.nbins
        dv = np.zeros(layout.ndata)
        mask = self.mask.astype(bool)
        m = self.model.sources.m

        # Cosmic shear: xi_+ rows, then xi_- rows; two calibration factors.
        if layout.flags["ss"]:
            s, n = int(layout.starts[0]), len(layout.shear_pairs)
            kp, km = mask[s:s + n*nt].reshape(n, nt), mask[s + n*nt:s + 2*n*nt].reshape(n, nt)
            if kp.any() or km.any():  # The two-point functions are computed only for a block with a kept entry.
                xp, xm = two_point.xi_pm()
                z1, z2 = layout.shear_pairs[:, 0], layout.shear_pairs[:, 1]
                fac = ((1.0 + m[z1])*(1.0 + m[z2]))[:, None]
                dv[s:s + n*nt] = np.where(kp, xp*fac, 0.0).ravel()
                dv[s + n*nt:s + 2*n*nt] = np.where(km, xm*fac, 0.0).ravel()

        # Galaxy-galaxy lensing: the point mass added, then one calibration factor.
        if layout.flags["gs"]:
            s, n = int(layout.starts[1]), len(layout.ggl_pairs)
            k = mask[s:s + n*nt].reshape(n, nt)
            if k.any():
                gt = two_point.gamma_t()
                pm = self.point_mass()
                zs = layout.ggl_pairs[:, 1]
                dv[s:s + n*nt] = np.where(k, (gt + pm)*(1.0 + m[zs])[:, None], 0.0).ravel()

        # Clustering.
        if layout.flags["gg"]:
            s, n = int(layout.starts[2]), len(layout.clustering_pairs)
            k = mask[s:s + n*nt].reshape(n, nt)
            if k.any():
                dv[s:s + n*nt] = np.where(k, self.model.two_point.w(), 0.0).ravel()
        return dv

    def _compute_fourier(self) -> np.array:
        """The Fourier-space vector: C_EE (below `lmax_shear`; 0 above it where the mask keeps it, CosmoLike's
        known limitation), C_gs, and C_gg at the bands' centers, with the calibration factors and no point mass. With
        `layout.fourier_bands` "averages", each band's spectra are the (2l + 1)-weighted average over its integer
        multipoles (`Layout.band_weights`, the covariance's band operator), a band's C_EE still 0 where its center is
        at or above `lmax_shear`.

        Explained in: pycosmolike/datavector.py#DataVector.
        Corresponds to: cosmolike/generic_interface.hpp#cosmolike_interface::compute_X_N_masked (with N = 1),
        cosmolike/generic_interface.hpp#cosmolike_interface::add_calib_and_set_mask_X_N (with N = 1).
        """
        layout, two_point = self.model.layout, self.model.two_point
        nl, ell = layout.nbins, layout.ell
        if layout.fourier_bands == "averages":  # The spectra at every integer multipole, then each band's average.
            ell, weights = layout.band_weights()
            average = lambda c: c @ weights.T  # noqa: E731
        else:
            average = lambda c: c  # noqa: E731
        dv = np.zeros(layout.ndata)
        mask = self.mask.astype(bool)
        m = self.model.sources.m
        if layout.flags["ss"]:
            s, n = int(layout.starts[0]), len(layout.shear_pairs)
            EE = average(two_point.C_ss_ells(ell, n)[0])
            k = mask[s:s + n*nl].reshape(n, nl)
            z1, z2 = layout.shear_pairs[:, 0], layout.shear_pairs[:, 1]
            fac = ((1.0 + m[z1])*(1.0 + m[z2]))[:, None]
            below = (layout.ell < layout.lmax_shear)[None, :]
            dv[s:s + n*nl] = np.where(k, np.where(below, EE, 0.0)*fac, 0.0).ravel()
        if layout.flags["gs"]:
            s, n = int(layout.starts[1]), len(layout.ggl_pairs)
            out = average(two_point.C_gs_ells(ell, n))
            k = mask[s:s + n*nl].reshape(n, nl)
            zs = layout.ggl_pairs[:, 1]
            dv[s:s + n*nl] = np.where(k, out*(1.0 + m[zs])[:, None], 0.0).ravel()
        if layout.flags["gg"]:
            s, n = int(layout.starts[2]), len(layout.clustering_pairs)
            out = average(two_point.C_gg_ells(ell, n))
            k = mask[s:s + n*nl].reshape(n, nl)
            dv[s:s + n*nl] = np.where(k, out, 0.0).ravel()
        return dv

    def point_mass(self) -> np.array:
        """The point-mass term of gamma_t of every lens-source pair kept, at the angular bins' centers.

        Returns
        -------
        np.array, shape: `(npairs, ntheta)`, dtype: ``float``

        Notes
        -----
        `GalaxyDensity.point_mass` for whole rows: the factors that do not depend on the angle are computed once per
        pair, in the same operations and order, so that each entry is the same double.

        """
        from pycosmolike._translated.cosmolike import redshift_spline
        from pycosmolike._translated.cosmolike import cosmo3D
        lenses, theta = self.model.lenses, self.model.layout.theta
        out = np.zeros((len(self.model.layout.ggl_pairs), theta.size))
        tt = theta*theta
        for p, (zl, zs) in enumerate(self.model.layout.ggl_pairs):
            if lenses.pm[zl] == 0.0:
                continue  # The term is 0.0, as the zeros already there.
            a_lens = 1.0/(1.0 + redshift_spline.zmean(int(zl)))
            chi_lens = cosmo3D.chi(a_lens)
            num = 4*math.pi*lenses.G_OVER_C2*lenses.pm[zl]*lenses.PM_UNIT*redshift_spline.g_tomo(a_lens, int(zs))
            out[p] = num/tt/(chi_lens*a_lens*a_lens*a_lens)
        return out
