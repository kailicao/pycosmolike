"""The galaxy-density tracer.

Classes
-------
GalaxyDensity : The lens galaxies' density: galaxy bias, magnification, photo-z shift and stretch, point mass.

"""

import math

import numpy as np

from pycosmolike import kernels
from pycosmolike.config import Config
from pycosmolike.survey import Sample
from pycosmolike.tracers.tracer import Tracer
from pycosmolike._translated.cosmolike.generic_interface_helpers import almost_equal
from pycosmolike._translated.cosmolike.structs import PointMass


class GalaxyDensity(Tracer):
    """The density of the lens galaxies.

    Attributes
    ----------
    bias_model : list of int
        The redshift-evolution model of each bias parameter, [b1, b2, bs2, b3, bmag, bK] (cosmolike/bias.c).
    include_HOD_GX : int
        1: the halo-model (HOD) galaxy power instead of the perturbative bias.
    include_RSD_GG : int
        1 (CosmoLike's fixed value): the linear redshift-space distortions in galaxy clustering; 0: none.
    hod : np.array, shape: `(MAX_SIZE_ARRAYS, 6)`, dtype: ``float``
        With `include_HOD_GX` 1, the HOD of each bin, {lg M_min, sigma_lgM, lg M_1, lg M_0, alpha, f_c} (masses in
        M_sun/h; copied to `nuisance.hod`).
    gc : np.array, shape: `(MAX_SIZE_ARRAYS,)`, dtype: ``float``
        With `include_HOD_GX` 1, the galaxy concentration factor of each bin, c_g = gc c(M) (copied to `nuisance.gc`).
    pm : np.array, shape: `(nbin,)`, dtype: ``float``
        The point-mass amplitude of each lens bin.
    gb : np.array, shape: `(MAX_SIZE_ARRAYS, MAX_SIZE_ARRAYS)`, dtype: ``float``
        The bias parameters in the layout of `nuisance.gb` (rows b1, b2, bs2, b3, bmag, bK), copied there.
    dz, stretch : np.array, shape: `(MAX_SIZE_ARRAYS,)`, dtype: ``float``
        The photo-z shift (0) and stretch (1) of each bin (copied to `nuisance.photoz[1][0]` and `[1][1]`).
    foreground : Sample or None
        The source sample, whose near edge bounds the magnification's Limber range.

    Methods
    -------
    apply_models : The bias models (`like.galaxy_bias_model`) and the HOD switch.
    check_params : With `include_HOD_GX` 1, refuse a point that lacks an HOD parameter or has gc <= 0.
    update : The bias parameters, the photo-z shifts, the point mass, and the HOD (each copied into the translation's
        globals).
    point_mass : The point-mass term of gamma_t.
    W_gal, W_mag, W_RSD : The windows of a lens bin.
    nz : n(z) of a lens bin with its photo-z shift and stretch.

    """

    G_OVER_C2 = 1.6e-23  # G/c^2 of the point mass, in CosmoLike's units (cosmolike/generic_interface.cpp).
    PM_UNIT = 1.e+13  # The point-mass amplitude's unit.
    STRETCH_PARAM = "STRETCH_L"  # `<prefix>STRETCH_L<i>`, the photo-z stretch of lens bin i.
    # The HOD parameters `<prefix><name><i>` of lens bin i, in the order of `nuisance.hod[i - 1][0..5]`, then gc.
    HOD_PARAMS = ("HOD_LGMMIN_", "HOD_SIGMA_LGM_", "HOD_LGM1_", "HOD_LGM0_", "HOD_ALPHA_", "HOD_FC_")
    HOD_GC_PARAM = "HOD_GC_"

    def __init__(self, cfg: Config, sample: Sample, foreground: Sample | None = None) -> None:
        super().__init__(cfg, sample)
        self.foreground = foreground
        t = cfg.tracers
        if len(t.bias_model) > Sample.MAX_BINS:
            raise ValueError(f"tracers.bias_model: {len(t.bias_model)} entries (at most {Sample.MAX_BINS})")
        if t.include_HOD_GX not in (0, 1):
            raise ValueError(f"tracers.include_HOD_GX: {t.include_HOD_GX} (expected 0 or 1)")
        self.bias_model = [int(b) for b in t.bias_model]
        self.include_HOD_GX = int(t.include_HOD_GX)
        if t.include_RSD_GG not in (0, 1):
            raise ValueError(f"tracers.include_RSD_GG: {t.include_RSD_GG} (expected 0 or 1)")
        self.include_RSD_GG = int(t.include_RSD_GG)
        self.pm = np.zeros(self.nbin)
        n = Sample.MAX_BINS  # The nuisance's defaults (cosmolike/structs.c, reset_nuisance_struct).
        self.gb, self.dz, self.stretch = np.zeros((n, n)), np.zeros(n), np.ones(n)
        self.hod, self.gc = np.zeros((n, len(self.HOD_PARAMS))), np.zeros(n)

    def apply_switches(self) -> None:
        """The HOD switch (`cosmo2D`'s include_HOD_GX) and the RSD switch (`cosmo2D`'s include_RSD_GG, a constant in
        the C); a flip of either draws a new `nuisance.random_galaxy_bias`, so that the clustering tables are
        recomputed.

        Explained in: pycosmolike/tracers/galaxy_density.py#GalaxyDensity.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::init_include_HOD_GX.
        """
        from pycosmolike._translated.cosmolike import structs
        from pycosmolike._translated.cosmolike import cosmo2D
        if cosmo2D.get_include_HOD_GX() != self.include_HOD_GX:
            cosmo2D.set_include_HOD_GX(self.include_HOD_GX)
            structs.nuisance.random_galaxy_bias = self._new_key()
        if cosmo2D.include_RSD_GG != self.include_RSD_GG:
            cosmo2D.include_RSD_GG = self.include_RSD_GG
            structs.nuisance.random_galaxy_bias = self._new_key()

    def apply_models(self) -> None:
        """Explained in: pycosmolike/tracers/galaxy_density.py#GalaxyDensity.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::init_bias."""
        from pycosmolike._translated.cosmolike import structs
        for i, b in enumerate(self.bias_model):
            structs.like.galaxy_bias_model[i] = b

    def check_params(self, params: dict) -> None:
        """With `include_HOD_GX` 1, raise a `ValueError` naming the HOD parameters the point lacks, or a galaxy
        concentration factor that is not positive (the halo model's spectra stop on it); nothing otherwise.

        Explained in: pycosmolike/tracers/galaxy_density.py#GalaxyDensity.
        Corresponds to: cosmolike/halo_wrapper.cpp#cosmolike_interface::set_nuisance_hod_cpp (its inputs),
        cosmolike/halo.c#p_gm (its check of gc).
        """
        if self.include_HOD_GX != 1:
            return
        prefix = self.cfg.tracers.param_prefix
        names = [f"{prefix}{name}{i+1}" for name in self.HOD_PARAMS + (self.HOD_GC_PARAM,) for i in range(self.nbin)]
        missing = [name for name in names if name not in params]
        if missing:
            raise ValueError(f"tracers.include_HOD_GX 1 needs the HOD of every lens bin; missing: {', '.join(missing)}")
        for i in range(self.nbin):
            gc = params[f"{prefix}{self.HOD_GC_PARAM}{i+1}"]
            if not gc > 0:
                raise ValueError(f"{prefix}{self.HOD_GC_PARAM}{i+1}: {gc} (the galaxy concentration factor must be "
                                 "> 0)")

    def update(self, params: dict, force: bool = False) -> None:
        """Explained in: pycosmolike/tracers/galaxy_density.py#GalaxyDensity.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_bias_fastpt (linear,
        nonlinear, magnification, nonlocal),
        cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_clustering_photoz,
        cosmolike/generic_interface.hpp#cosmolike_interface::PointMass::set_pm_vector,
        cosmolike/halo_wrapper.cpp#cosmolike_interface::set_nuisance_hod_cpp (with `include_HOD_GX` 1).

        Each value is kept where it changed less than fdiff's tolerance.

        The lens photo-z shifts are the parameters named by `tracers.lens_photoz_param` (the challenge's yaml: the
        sources', DZ_S), and the stretches of each bin's n(z) about its fiducial mean, `<prefix>STRETCH_L<i>` (1 by
        default; CosmoLike has the parameter in its core, with no setter in the Roman module).
        """
        from pycosmolike._translated.cosmolike import structs
        n, nu = self.nbin, structs.nuisance
        B1, B2 = self._params(params, "B1_", 1.0), self._params(params, "B2_", 0.0)
        BMAG, B3, BK = (self._params(params, name, 0.0) for name in ("BMAG_", "B3NL_", "BK_"))
        # The tidal bias bs2 = -(4/7)(b1 - 1) where b2 is not zero, else 0.
        bs2 = np.array([0.0 if almost_equal(B2[i], 0.) else (-4./7.)*(B1[i]-1.0) for i in range(n)])

        gb = self.gb
        update = False
        mask = self._mask(force, gb[0, :n], B1)
        gb[0, :n][mask] = B1[mask]
        update |= bool(mask.any())
        pair = self._mask(force, gb[1, :n], B2) | self._mask(force, gb[2, :n], bs2)  # b2 and bs2 together
        gb[1, :n][pair], gb[2, :n][pair] = B2[pair], bs2[pair]
        update |= bool(pair.any())
        for slot, new in ((4, BMAG), (3, B3), (5, BK)):
            mask = self._mask(force, gb[slot, :n], new)
            gb[slot, :n][mask] = new[mask]
            update |= bool(mask.any())
        nu.gb[:, :] = gb  # The copy the translation's readers use.
        if self.include_HOD_GX == 1:  # The HOD of each bin, read by the halo model's spectra.
            self.check_params(params)
            columns = [self._params(params, name, 0.0) for name in self.HOD_PARAMS]
            for j, new in enumerate(columns):
                mask = self._mask(force, self.hod[:n, j], new)
                self.hod[:n, j][mask] = new[mask]
                update |= bool(mask.any())
            gc = self._params(params, self.HOD_GC_PARAM, 0.0)
            mask = self._mask(force, self.gc[:n], gc)
            self.gc[:n][mask] = gc[mask]
            update |= bool(mask.any())
            nu.hod[:n, :len(self.HOD_PARAMS)] = self.hod[:n]
            nu.gc[:n] = self.gc[:n]
        if force or update:
            nu.random_galaxy_bias = self._new_key()

        dz = self._params(params, self.cfg.tracers.lens_photoz_param, 0.0)
        mask = self._mask(force, self.dz[:n], dz)
        self.dz[:n][mask] = dz[mask]
        stretch = self._params(params, self.STRETCH_PARAM, 1.0)
        if not np.all(stretch > 0.0):
            raise ValueError(f"{self.STRETCH_PARAM}<i>: the lens n(z)'s stretch must be positive, not {stretch}")
        wider = self._mask(force, self.stretch[:n], stretch)
        self.stretch[:n][wider] = stretch[wider]
        nu.photoz[1, 0, :n], nu.photoz[1, 1, :n] = self.dz[:n], self.stretch[:n]
        if force or mask.any() or wider.any():
            nu.random_photoz_clustering = self._new_key()

        self.pm = self._params(params, "PM", 0.0)
        PointMass.get_instance().set_pm_vector(self.pm)  # For the translation's assembly, until DataVector's family.

    def bias_args(self) -> tuple | None:
        """The arguments of the bias twins (`kernels.tracers._gb1_nb`, `_gbmag_nb`): the bias parameters `gb`
        [6][bins] and b1's model; None for models the twins do not cover (b1 other than per bin or a power law, bmag
        other than per bin).

        Explained in: pycosmolike/tracers/galaxy_density.py#GalaxyDensity.
        Corresponds to: cosmolike/bias.c#gb1, cosmolike/bias.c#gbmag (the translation's bias_args; from the tracer's own
        models).
        """
        from pycosmolike._translated.cosmolike import bias
        if self.bias_model[0] not in (bias.B1_PER_BIN, bias.B1_POWER_LAW) or self.bias_model[4] != bias.BMAG_PER_BIN:
            return None
        return (self.gb, int(self.bias_model[0]))

    def zmax_photoz(self) -> float:
        """The far edge in z of the shifted and stretched support: max(zall_max, max_i over bins moved outward of
        zmean_i + stretch_i (zall_max - zmean_i) + shift_i).

        Explained in: pycosmolike/tracers/galaxy_density.py#GalaxyDensity.
        Corresponds to: cosmolike/redshift_spline.c#zmax_lens_photoz.
        """
        zmax_all = self.sample.zall[1]
        zmax = zmax_all
        zmeans = self.sample.zmean()
        for i in range(self.nbin):
            zmean, stretch, shift = zmeans[i], self.stretch[i], self.dz[i]
            if shift > 0.0 or stretch > 1.0:
                zmax = max(zmax, zmean + stretch*(zmax_all - zmean) + shift)
        return zmax

    def nz_args(self) -> tuple | None:
        """The arguments of the n(z) twin (`kernels.tracers._nz_lens_photoz_nb`): the interpolant, the photo-z shifts
        and stretches, and the fiducial means; None on the Akima path.

        Explained in: pycosmolike/tracers/galaxy_density.py#GalaxyDensity.
        Corresponds to: cosmolike/redshift_spline.c#nz_lens_photoz (the translation's nz_lens_photoz_args; the
        interpolant the tracer's own).
        """
        nz = self._nz_fine()
        if nz is None:
            return None
        if getattr(self, "_zmean_row", None) is None:  # The fiducial means, 0 beyond the bins (the global's layout).
            self._zmean_row = np.zeros(Sample.MAX_BINS)
            self._zmean_row[:self.nbin] = self.sample.zmean()
        return nz + (self.dz, self.stretch, self._zmean_row)

    def efficiency_args(self, cosmology: "object") -> tuple:
        """The arguments of the magnification's lensing efficiency twin (`kernels.tracers._g_lens_nb`), its table kept
        by the cosmology's version and the photo-z shifts and stretches.

        Explained in: pycosmolike/tracers/galaxy_density.py#GalaxyDensity.
        Corresponds to: cosmolike/redshift_spline.c#g_lens (its table; by the translation's kernel `_g_lens_table_nb`).
        """
        photoz = tuple(self.dz[:self.nbin]) + tuple(self.stretch[:self.nbin])
        return self._efficiency_table(cosmology, kernels.tracers._g_lens_table_nb, self.zmax_photoz(), photoz)

    def window_args(self, cosmology: "object") -> tuple | None:
        """The arguments of the lens windows' twins (`_limber_lens_weights_nb`): Omega_m, the n(z) interpolant with
        its photo-z, the magnification efficiency's table, and the bias; None outside the twins' cover.

        Explained in: pycosmolike/tracers/galaxy_density.py#GalaxyDensity.
        Corresponds to: cosmolike/radial_weights.c#W_gal, cosmolike/radial_weights.c#W_mag (the translation's
        limber_lens_weights_numba; the n(z) and the efficiency
        the tracer's own).
        """
        nz_args, b_args = self.nz_args(), self.bias_args()
        if nz_args is None or b_args is None:
            return None
        return (float(cosmology.Omega_m), nz_args, self.efficiency_args(cosmology), b_args)

    def bmag_at_zero(self) -> np.array:
        """The magnification bias of each lens bin at z = 0, b_mag(0, i) (`bias.gbmag`, wrapped), as the non-Limber
        engines read it; the translation's reader for a model it does not support."""
        from pycosmolike._translated.cosmolike import bias
        if self.bias_model[4] == bias.BMAG_PER_BIN:
            return np.array(self.gb[4, :self.nbin])
        return np.array([bias.gbmag(0., i) for i in range(self.nbin)])  # The translation's reader reports the model.

    LIMBER_Z_FLOOR = 0.001  # The near edge of a Limber range is at least this redshift (a < 1).

    def limber_range(self, ni: int) -> tuple:
        """Lens bin ni's Limber range in a and the near edge of its n(z) support: (amin, amax, a_nz), with

            amin = 1/(1 + zmax + 2|dz|),   a_nz = 1/(1 + max(zmin - 2|dz|, LIMBER_Z_FLOOR)),

        zmax, zmin the support's edges stretched about the fiducial mean, dz the shift; amax = a_nz, or, with
        magnification, the source sample's near edge 1/(1 + max(zall[0], LIMBER_Z_FLOOR)), zall[0] the lower end of
        the source sample's table.

        Explained in: pycosmolike/tracers/galaxy_density.py#GalaxyDensity.
        Corresponds to: cosmolike/redshift_spline.c#amin_lens, cosmolike/redshift_spline.c#amax_lens,
        cosmolike/cosmo2D.c#amax_lens_nz.
        """
        if ni < 0 or ni > self.nbin - 1:
            raise ValueError(f"GalaxyDensity.limber_range: bin {ni} (of {self.nbin})")
        s, zmean, stretch, shift = self.sample, self.sample.zmean()[ni], self.stretch[ni], self.dz[ni]
        s_zmin, s_zmax = s.zmin[ni], s.zmax[ni]  # As the n(z) left them, Akima's rewrite included (`Sample.apply`).
        zmax = (s_zmax - zmean)*stretch + zmean
        amin = 1. / (1 + zmax + 2.*math.fabs(shift))
        zmin = (s_zmin - zmean)*stretch + zmean
        a_nz = 1. / (1 + max(zmin - 2.*math.fabs(shift), self.LIMBER_Z_FLOOR))
        if self.bmag_at_zero()[ni] != 0:
            if self.foreground is None:
                raise ValueError("GalaxyDensity.limber_range: magnification needs the source sample (foreground)")
            amax = 1. / (1. + max(self.foreground.zall[0], self.LIMBER_Z_FLOOR))
        else:
            amax = a_nz
        return amin, amax, a_nz

    def limber_panels(self, ni: int) -> tuple:
        """The panels of lens bin ni's Limber nodes, (lower, upper) arrays: one panel [amin_lens, amax_lens], or, with
        magnification reaching in front of the padded n(z) support, two split at its near edge a_nz (the n(z) panel
        first, then the foreground), each to take a full rule; one panel under `cosmolike_version` "dc1".

        Explained in: pycosmolike/tracers/galaxy_density.py#GalaxyDensity.
        Corresponds to: cosmolike/cosmo2D.c#create_cosmo_nodes_lens (the range and the split; the bounds of
        cosmolike/redshift_spline.c#amin_lens, #amax_lens, and cosmolike/cosmo2D.c#amax_lens_nz; the nodes are
        `Cosmology.nodes_panels`).
        """
        from pycosmolike._translated.cosmolike import cosmo2D
        amin, amax, a_nz = self.limber_range(ni)
        split = self.bmag_at_zero()[ni] != 0 and a_nz < amax and amin < a_nz
        if cosmo2D.COSMO2D_LENS_SINGLE_RULE or self.cfg.is_dc1():
            split = False
        if split:
            return np.array([amin, a_nz]), np.array([a_nz, amax])
        return np.array([amin]), np.array([amax])

    def point_mass(self, zl: int, zs: int, theta: float) -> float:
        """The point-mass term of gamma_t for lens bin zl, source bin zs, at angle theta (radians):
        4 pi (G/c^2) PM 1e13 g(a_l, zs) / (theta^2 chi_l a_l^3), at the lens bin's mean redshift.

        Explained in: pycosmolike/tracers/galaxy_density.py#GalaxyDensity.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::PointMass::get_pm.
        """
        from pycosmolike._translated.cosmolike import redshift_spline
        from pycosmolike._translated.cosmolike import cosmo3D
        a_lens = 1.0/(1.0 + redshift_spline.zmean(zl))
        chi_lens = cosmo3D.chi(a_lens)
        return 4*math.pi*self.G_OVER_C2*self.pm[zl]*self.PM_UNIT * \
            redshift_spline.g_tomo(a_lens, zs)/(theta*theta)/(chi_lens*a_lens*a_lens*a_lens)

    @staticmethod
    def W_gal(a: float, ni: int, hoverh0: float) -> float:
        """The clustering window n(z) dz/dchi of lens bin ni (cosmolike/radial_weights.c)."""
        from pycosmolike._translated.cosmolike import radial_weights
        return radial_weights.W_gal(a, ni, hoverh0)

    @staticmethod
    def W_mag(a: float, fK: float, ni: int) -> float:
        """The magnification window of lens bin ni."""
        from pycosmolike._translated.cosmolike import radial_weights
        return radial_weights.W_mag(a, fK, ni)

    @staticmethod
    def W_RSD(l: float, a0: float, a1: float, ni: int) -> float:
        """The RSD window of lens bin ni. The callers pass l = ell + 1/2, where the prefactors of Fang et al. (2020a,
        Eq. 4.4) have the integer ell: a suspected bug of the C, one that can change results, kept here as the C has
        it. It moves DC1's real-space vector by a chi^2 of 1.1e-6 (cosmolike/radial_weights.c, suspected bug 1)."""
        from pycosmolike._translated.cosmolike import radial_weights
        return radial_weights.W_RSD(l, a0, a1, ni)

    @staticmethod
    def nz(z: float, ni: int) -> float:
        """n(z) of lens bin ni, with its photo-z shift and stretch."""
        from pycosmolike._translated.cosmolike import redshift_spline
        return redshift_spline.nz_lens_photoz(z, ni)
