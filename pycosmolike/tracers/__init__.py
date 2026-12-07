"""The tracers: the fields whose two-point functions are measured, each with its radial window and nuisance.

Classes
-------
Tracer : Base class: one sample's field, its models, and its nuisance parameters.
Shear : The source galaxies' shear: intrinsic alignments, shear calibration m, photo-z shift.
GalaxyDensity : The lens galaxies' density: galaxy bias, magnification, photo-z shift and stretch, point mass.

Notes
-----
The windows (W_kappa, W_source, W_gal, W_mag, W_RSD of cosmolike/radial_weights.c), the alignment amplitudes
(cosmolike/IA.c), the bias models (cosmolike/bias.c), and the n(z) with its photo-z (cosmolike/redshift_spline.c)
are the tracers' products. Each tracer keeps its nuisance parameters as its own attributes (the photo-z shifts and
stretches, the alignment amplitudes, the bias parameters) and hands them, with its n(z) interpolant and lensing
efficiency tables, to the kernels of `pycosmolike.kernels` through `nz_args`, `window_args`, `efficiency_args`,
`ia_args`, and `bias_args`; it reads its accuracy settings from the configuration (`Config.ntable`). It still
writes its models and nuisance into CosmoLike's global structures (`nuisance`, `like.galaxy_bias_model`), as a copy,
for the legacy code that reads them: the engines for models the kernels do not cover, the covariance's C code, and
the per-value methods below (`W_kappa`, `nz`, `point_mass`, and the others), which call the legacy functions.

"""

import math

import numpy as np

from pycosmolike import kernels
from pycosmolike.config import Config
from pycosmolike.survey import Sample
from pycosmolike.numerics.helpers import RandomNumber, almost_equal


# ---------------------------------------------------------------------------
# Class PointMass (header lines 468-512)
# ---------------------------------------------------------------------------
# Point-mass marginalization of gamma_t. Mass near the lens that the
# model does not track (one-halo and other small-scale contributions)
# acts on the tangential shear like extra mass enclosed at the lens
# center - a pure 1/theta^2 template per (lens, source) pair:
#
#   gamma_t += 4 pi (G/c^2) B_zl 1e13 g_tomo(a_l, zs)
#              / (theta^2 chi_l a_l^3)
#
# (constants and units in the PointMass::get_pm header,
# generic_interface.cpp). One amplitude B_zl per lens bin, stored via
# set_pm_vector; sampling the B_zl marginalizes the unmodeled enclosed
# mass. add_calib_and_set_mask_X_N<N, M=1, P=1> adds the term to the
# real-space gs block before the shear calibration factor.
# ---------------------------------------------------------------------------
_PointMass_get_instance_instance = None  # static PointMass instance (header line 495)


class PointMass:
    """Singleton class that evaluates the point-mass marginalization: the amplitudes B_i, one per lens bin.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::PointMass (3ab49b0)

    get_pm is defined in generic_interface.cpp (another part), attached to the class after its definition. The
    destructor is the default (header line 498); the private and deleted constructors (header lines 510-511) are not
    enforced: use get_instance().
    """

    @staticmethod
    def get_instance() -> "PointMass":
        # The one instance, created on the first call (header lines 494-497).
        global _PointMass_get_instance_instance
        if _PointMass_get_instance_instance is None:
            _PointMass_get_instance_instance = PointMass()
        return _PointMass_get_instance_instance

    def set_pm_vector(self, pm: np.ndarray) -> None:
        # The amplitudes, copied (the C++ takes the vector by value) (header lines 500-503).
        self.pm_ = np.array(pm, dtype=np.float64)
        return

    def get_pm_vector(self) -> np.ndarray:
        # A copy (header lines 504-506).
        return self.pm_.copy()

    # double get_pm(const int zl, const int zs, const double theta) const; (header line 507): defined in
    # generic_interface.cpp.

    def __init__(self) -> None:
        # The private member, an empty column (header lines 508-510).
        self.pm_: np.ndarray = np.zeros(0)


def _differs(old: np.array, new: np.array) -> np.array:
    """Entry by entry, whether `new` differs from `old` beyond CosmoLike's tolerance (`fdiff`)."""
    d = np.abs(old - new)
    return (d >= Tracer.RTOL_CHANGE*np.abs(old + new)) & (d >= Tracer.ATOL_CHANGE)


def _nz_interpolant(z: np.array, nz: np.array, zall: np.array, zmid_convention: int, fine_factor: int) -> tuple:
    """A sample's n(z) interpolant on a uniform fine grid: the histogram's heights placed at the cells' centers (or
    their left edges, `zmid_convention` 1), each bin normalized to a unit histogram sum (row 0 the whole sample), a
    GSL fit through each row (`Ntable.photoz_interpolation_type`, read by the legacy allocator: cubic spline, linear,
    Steffen), sampled on fine_factor * nzbins + 1 points just inside the fit's range, and a natural cubic there.

    Parameters: z [nzbins], the file's z column; nz [ntomo][nzbins], the bins' heights; zall, the sample's whole
    range; zmid_convention (`survey.photoz_zmid_convention`); fine_factor (`Ntable.nz_fine_sampling_factor`, from
    `Config.ntable`). Returns: (fine [2][ntomo+1][nfine]: the values and the cubic's coefficients, zmin_fine,
    inv_dz_fine, nfine), the arguments of the n(z) twins.

    Replaces: cosmolike/redshift_spline.c#nz_source_photoz (the table preparation; their midpoint path; one builder for
    both, the samples' histogram readers `zdistr_histo_n` and `pf_histo_n` being the same),
    cosmolike/redshift_spline.c#nz_lens_photoz (the table preparation; their midpoint path; one builder for both, the
    samples' histogram readers `zdistr_histo_n` and `pf_histo_n` being the same).
    """
    from pycosmolike.numerics import gsl
    from pycosmolike.numerics import basics
    ntomo, nzbins = nz.shape[0], z.size
    table = basics.malloc2d(ntomo + 2, nzbins)
    zmin, zmax = zall[0], zall[1]
    dz_histo = (zmax - zmin) / float(nzbins)
    off = 0.0 if (1 == zmid_convention) else 0.5
    for k in range(nzbins):
        table[ntomo+1][k] = zmin + (k + off) * dz_histo
    dz_cell = (z[nzbins - 1] - z[0]) / (float(nzbins) - 1.)

    def height(zq: float, ni: int) -> float:  # The raw height of the cell holding zq; 0 outside [zall).
        if zq >= zall[0] and zq < zall[1]:
            nj = int(math.floor((zq - z[0]) / dz_cell))
            if nj < 0 or nj > nzbins - 1:
                raise ValueError(f"tracers: n(z) cell {nj} of bin {ni} outside the table")
            return nz[ni][nj]
        return 0.0

    NORM = np.zeros(ntomo)
    norm = 0
    for i in range(ntomo):
        NORM[i] = 0.0
        for k in range(nzbins):
            NORM[i] += height(table[ntomo+1][k], i) * dz_histo
        if not (NORM[i] > 0.0):
            raise ValueError(f"tracers: zero or negative n(z) normalization of bin {i}")
        norm += NORM[i]
    for k in range(nzbins):
        table[0][k] = 0
        for i in range(ntomo):
            table[i + 1][k] = height(table[ntomo+1][k], i) / NORM[i]
            table[0][k] += table[i+1][k] * NORM[i] / norm
    nfine = fine_factor*nzbins + 1
    eps = 1e-15  # Both ends just inside the fit's range.
    zmin_fine = table[ntomo+1][0] + eps
    zmax_fine = table[ntomo+1][nzbins - 1] - eps
    dz_fine = (zmax_fine - zmin_fine) / (float(nfine) - 1)
    fine = basics.malloc3d(2, ntomo + 1, nfine)
    for i in range(ntomo+1):
        spline = basics.malloc_gsl_interp(nzbins)
        status = gsl.gsl_interp_init(spline, table[ntomo+1], table[i], nzbins)
        if status:
            raise ValueError(f"tracers: n(z) fit of row {i}: {gsl.gsl_strerror(status)}")
        for k in range(nfine):
            zq = zmin_fine + k * dz_fine if (k < nfine - 1) else zmax_fine
            status, fine[0][i][k] = gsl.gsl_interp_eval_e(spline, table[ntomo+1], table[i], zq, None, fine[0][i][k])
            if status:
                raise ValueError(f"tracers: n(z) fit of row {i} at z = {zq}: {gsl.gsl_strerror(status)}")
        basics.spline_coeffs_uniform(fine[0][i], nfine, dz_fine, fine[1][i])
    return fine, zmin_fine, 1.0 / dz_fine, nfine


class Tracer:
    """Base class: one sample's field.

    Attributes
    ----------
    cfg : Config
    sample : Sample
        The galaxy sample (its fiducial n(z)).
    nbin : int
        The number of tomographic bins.
    version : int
        Raised whenever a nuisance parameter that enters the two-point functions changes (not the shear
        calibration or the point mass, applied at the vector's assembly).
    n_a, high_def_integration, nz_fine_sampling_factor : int
        The accuracy settings the tracer's tables read (`Config.ntable`).
    photoz_histogram_akima, photoz_interpolation_type, photoz_zmid_convention : int
        The n(z) reconstruction (the `survey` section).

    Methods
    -------
    apply_models : Write the field's model choices into the legacy globals (once per run).
    update : Take the nuisance parameters of a point.
    nz : The n(z) of a bin at z, with its photo-z nuisance.

    """

    RTOL_CHANGE = 1.0e-13  # A nuisance value changed if it differs by more than this, relatively (fdiff).
    ATOL_CHANGE = 2.0e-38  # ... and by more than this, absolutely.

    def __init__(self, cfg: Config, sample: Sample) -> None:
        self.cfg = cfg
        self.sample = sample
        self.nbin = sample.ntomo
        self.version = 0
        acc = cfg.ntable()
        self.n_a, self.high_def_integration = int(acc["N_a"]), int(acc["high_def_integration"])
        self.nz_fine_sampling_factor = int(acc["nz_fine_sampling_factor"])
        self.photoz_histogram_akima = int(cfg.survey.photoz_histogram_akima)
        self.photoz_interpolation_type = int(cfg.survey.photoz_interpolation_type)
        self.photoz_zmid_convention = int(cfg.survey.photoz_zmid_convention)

    def _params(self, params: dict, name: str, default: float) -> np.array:
        """The parameters `<prefix><name><i>` of the bins, i from 1, with a default for the missing ones."""
        prefix = self.cfg.tracers.param_prefix
        values = np.array([params.get(f"{prefix}{name}{i+1}", default) for i in range(self.nbin)], dtype=float)
        if np.any(np.isnan(values)):
            raise ValueError(f"tracers: NaN in {prefix}{name}<i>")
        return values

    @staticmethod
    def _mask(force: bool, old: np.array, new: np.array) -> np.array:
        """The entries to write: those that changed beyond fdiff's tolerance, or every one with `force`."""
        return _differs(old, new) | bool(force)

    def _new_key(self) -> int:
        """A new cache key for the legacy tables; the tracer's version is raised with it."""
        self.version += 1
        return RandomNumber.get_instance().get()

    EFFICIENCY_AMAX = 0.999999  # The lensing efficiency's table ends just short of a = 1 (chi = 0).
    EFFICIENCY_STEPS = 60  # Fine trapezoid steps per table cell, times 1 + |integration accuracy|.

    def _nz_fine(self) -> tuple | None:
        """The n(z) interpolant (`_nz_interpolant`), built once per run (again if its settings change); None on the
        Akima path, which has no twin."""
        if 1 == self.photoz_histogram_akima:
            return None
        key = (self.photoz_interpolation_type, self.photoz_zmid_convention, self.nz_fine_sampling_factor)
        if getattr(self, "_nz_key", None) != key:
            s = self.sample
            self._nz = _nz_interpolant(s.z, s.nz, s.zall, self.photoz_zmid_convention, self.nz_fine_sampling_factor)
            self._nz_key = key
        return self._nz

    def _efficiency_table(self, cosmology: "object", kernel: "object", zmax: float, photoz: tuple) -> tuple:
        """The lensing efficiency g(a) = int_a^1 da' n(z(a'))/a'^2 (1 - chi(a)/chi(a')) of each bin on N_a nodes in
        a from 1/(1 + zmax) to EFFICIENCY_AMAX, by running trapezoid sums on a grid EFFICIENCY_STEPS (1 + |accuracy|)
        times finer (the legacy kernel `kernel`), kept by the cosmology's version and the photo-z values.
        Returns: the arguments of the efficiency's twin, (table, N_a, amin, amax, dac)."""
        from pycosmolike.numerics import basics
        N_a, hdi = self.n_a, self.high_def_integration
        key = (cosmology.version, N_a, hdi, photoz)
        if getattr(self, "_g_key", None) == key:
            return self._g_args
        x = self.EFFICIENCY_STEPS*(1 + abs(hdi))
        Na = x * (N_a - 1) + 1
        amin = 1.0/(zmax + 1.0)
        amax = self.EFFICIENCY_AMAX
        if getattr(self, "_g_shape", None) != (N_a, Na):
            self._g_tab = basics.malloc2d(self.nbin, N_a)
            self._g_P, self._g_Q = basics.malloc2d(self.nbin, Na), basics.malloc2d(self.nbin, Na)
            self._g_shape = (N_a, Na)
        da = (amax - amin) / (float(Na) - 1.0)
        ok = kernel(self.nbin, Na, x, amin, da, self.nz_args(), cosmology.chi_args(), self._g_P, self._g_Q,
                    self._g_tab)
        if ok is False:
            raise ValueError("tracers: the lensing efficiency met chi = 0")
        dac = (amax - amin) / (float(N_a) - 1.0)
        self._g_args = (self._g_tab, N_a, amin, amax, dac)
        self._g_key = key
        return self._g_args

    def apply_models(self) -> None:
        """Write the model choices. This is a hook for derived classes."""

    def update(self, params: dict, force: bool = False) -> None:
        """Take the nuisance parameters of a point. This is a hook for derived classes."""


class Shear(Tracer):
    """The shear of the source galaxies.

    Attributes
    ----------
    IA_model : int
        0 NLA, 1 TATT.
    IA_redshift_evolution : int
        `NO_IA` (0), `IA_NLA_LF` (1), `IA_REDSHIFT_BINNING` (2), or `IA_REDSHIFT_EVOLUTION` (3) (cosmolike/IA.c).
    IA_code : int
        0 C-FAST-PT, 1 Python's FAST-PT tables (`set_IA_PS`), given with each point's tables (`Model.update`); 0
        under NLA whatever the configuration says, as in cocoa_roman_real's likelihood.
    include_halo_IA : int
        1: the halo-model alignments instead.
    m : np.array, shape: `(nbin,)`, dtype: ``float``
        The shear calibration of each bin (copied to `nuisance.shear_calibration_m`).
    dz : np.array, shape: `(MAX_SIZE_ARRAYS,)`, dtype: ``float``
        The photo-z shift of each bin, 0 beyond the bins (copied to `nuisance.photoz[0][0]`).
    ia : np.array, shape: `(MAX_SIZE_ARRAYS, MAX_SIZE_ARRAYS)`, dtype: ``float``
        The alignment amplitudes in the layout of `nuisance.ia` (rows A_1, A_2, b_TA; per bin, or (A, eta) in slots
        0 and 1 for IA_REDSHIFT_EVOLUTION), copied there.
    oneplusz0, c1rhocrit : float
        1 + z_0 (IA_REDSHIFT_EVOLUTION; 0 otherwise) and C_1 rho_crit of the amplitudes.

    Methods
    -------
    apply_models : The alignment model (`nuisance.IA_MODEL`, `IA`, `IA_code`) and the halo-IA switch.
    update : m, the photo-z shifts, and the alignment amplitudes (each copied into `nuisance`).
    W_kappa, W_source : The lensing and source windows of a bin.
    nz : n(z) of a bin with its photo-z shift.

    """

    C1_RHOCRIT = 0.01389  # C_1 rho_crit of the NLA amplitude.
    ONEPLUSZ0 = 1.62  # 1 + z_0 of IA_REDSHIFT_EVOLUTION.

    def __init__(self, cfg: Config, sample: Sample) -> None:
        super().__init__(cfg, sample)
        t = cfg.tracers
        if t.IA_model not in (0, 1):
            raise ValueError(f"tracers.IA_model: {t.IA_model} (expected 0 NLA or 1 TATT)")
        if t.IA_redshift_evolution not in (0, 1, 2, 3):
            raise ValueError(f"tracers.IA_redshift_evolution: {t.IA_redshift_evolution} (expected 0 to 3)")
        if t.IA_code not in (0, 1):
            raise ValueError(f"tracers.IA_code: {t.IA_code} (expected 0 or 1)")
        if t.include_halo_IA not in (0, 1):
            raise ValueError(f"tracers.include_halo_IA: {t.include_halo_IA} (expected 0 or 1)")
        self.IA_model, self.IA_redshift_evolution = int(t.IA_model), int(t.IA_redshift_evolution)
        self.IA_code, self.include_halo_IA = int(t.IA_code), int(t.include_halo_IA)
        # NLA needs no one-loop alignment tables, so IA_code 1 falls back to the C's FAST-PT, as in cocoa_roman_real's
        # likelihood (which then asks for no Python FAST-PT tables).
        if self.IA_model == 0 and self.IA_code == 1:
            self.IA_code = 0
        self.m = np.zeros(self.nbin)
        n = Sample.MAX_BINS  # The nuisance's defaults (cosmolike/structs.c, reset_nuisance_struct).
        self.dz, self.ia = np.zeros(n), np.zeros((n, n))
        self.oneplusz0, self.c1rhocrit = 0.0, self.C1_RHOCRIT

    def apply_switches(self) -> None:
        """The halo-model alignment switch (`cosmo2D`'s include_halo_IA); a flip draws a new `nuisance.random_ia`.

        Replaces: cosmolike/generic_interface.cpp#cosmolike_interface::init_include_halo_IA.
        """
        from pycosmolike._cosmolike.cosmolike import structs
        from pycosmolike.twopoint import angular as cosmo2D
        if cosmo2D.get_include_halo_IA() != self.include_halo_IA:
            cosmo2D.set_include_halo_IA(self.include_halo_IA)
            structs.nuisance.random_ia = self._new_key()

    def apply_models(self) -> None:
        """Replaces: cosmolike/generic_interface.cpp#cosmolike_interface::init_IA_fastpt."""
        from pycosmolike._cosmolike.cosmolike import structs
        structs.nuisance.IA_MODEL = self.IA_model
        structs.nuisance.IA = self.IA_redshift_evolution
        structs.nuisance.IA_code = self.IA_code

    def update(self, params: dict, force: bool = False) -> None:
        """Replaces: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_shear_calib,
        cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_shear_photoz,
        cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_IA (each value kept where it changed less than
        fdiff's tolerance)."""
        from pycosmolike._cosmolike.cosmolike import structs
        from pycosmolike.tracers import ia as IA
        n, nu = self.nbin, structs.nuisance

        # The shear calibration, read at the vector's assembly (no cache key).
        self.m = self._params(params, "M", 0.0)
        nu.shear_calibration_m[:n] = self.m

        # The photo-z shifts.
        dz = self._params(params, "DZ_S", 0.0)
        mask = self._mask(force, self.dz[:n], dz)
        self.dz[:n][mask] = dz[mask]
        nu.photoz[0, 0, :n] = self.dz[:n]  # The copy the legacy readers use.
        if force or mask.any():
            nu.random_photoz_shear = self._new_key()

        # The alignment amplitudes: per bin, or (A, eta) in slots 0 and 1 for IA_REDSHIFT_EVOLUTION.
        A1, A2 = self._params(params, "A1_", 0.0), self._params(params, "A2_", 0.0)
        BTA = self._params(params, "BTA_", 0.0)
        update = False
        ia = self.ia
        self.c1rhocrit = self.C1_RHOCRIT
        if self.IA_redshift_evolution == IA.IA_REDSHIFT_BINNING:
            new = np.array([A1, A2, BTA])
            rows = self._mask(force, ia[:3, :n], new).any(axis=0)
            ia[:3, :n][:, rows] = new[:, rows]
            update = bool(rows.any())
        elif self.IA_redshift_evolution == IA.IA_REDSHIFT_EVOLUTION:
            self.oneplusz0 = self.ONEPLUSZ0
            old = np.array([ia[0, 0], ia[0, 1], ia[1, 0], ia[1, 1], ia[2, 0]])
            new = np.array([A1[0], A1[1], A2[0], A2[1], BTA[0]])
            if self._mask(force, old, new).any():
                ia[0, 0], ia[0, 1], ia[1, 0], ia[1, 1], ia[2, 0] = new
                update = True
        nu.ia[:, :] = ia  # The copies the legacy readers use.
        nu.oneplusz0_ia, nu.c1rhocrit_ia = self.oneplusz0, self.c1rhocrit
        if force or update:
            nu.random_ia = self._new_key()

    def ia_args(self, Omega_m: float) -> tuple | None:
        """The arguments of the alignment amplitudes' twins (`kernels.tracers._IA_A1_Z1_nb` and the others): the
        redshift dependence, the amplitudes `ia` [3][bins], 1 + z_0, C_1 rho_cr, and Omega_m; None for a model the
        twins do not cover (IA_NLA_LF).

        Replaces: cosmolike/IA.c (the translation's IA_args; from the tracer's own state).
        """
        from pycosmolike.tracers import ia as IA
        if self.IA_redshift_evolution not in (IA.NO_IA, IA.IA_REDSHIFT_BINNING, IA.IA_REDSHIFT_EVOLUTION):
            return None
        return (int(self.IA_redshift_evolution), self.ia, float(self.oneplusz0), float(self.c1rhocrit),
                float(Omega_m))

    def zmax_photoz(self) -> float:
        """The far edge in z of the shifted support: zall_max + max(0, max_j dz_j).

        Replaces: cosmolike/redshift_spline.c#zmax_source_photoz.
        """
        max_shift = 0.0
        for j in range(self.nbin):
            max_shift = max(max_shift, self.dz[j])
        return self.sample.zall[1] + max_shift

    def nz_args(self) -> tuple | None:
        """The arguments of the n(z) twin (`kernels.tracers._nz_source_photoz_nb`): the interpolant and the photo-z
        shifts; None on the Akima path.

        Replaces: cosmolike/redshift_spline.c (the translation's nz_source_photoz_args; the interpolant the tracer's
        own).
        """
        nz = self._nz_fine()
        if nz is None:
            return None
        return nz + (self.dz,)

    def efficiency_args(self, cosmology: "object") -> tuple:
        """The arguments of the lensing efficiency's twin (`kernels.tracers._g_tomo_nb`), its table kept by the
        cosmology's version and the photo-z shifts.

        Replaces: cosmolike/redshift_spline.c#g_tomo (its table; by the legacy kernel `_g_tomo_table_nb`).
        """
        photoz = tuple(self.dz[:self.nbin])
        return self._efficiency_table(cosmology, kernels.tracers._g_tomo_table_nb, self.zmax_photoz(), photoz)

    def window_args(self, cosmology: "object") -> tuple | None:
        """The arguments of the source windows' twins (`_limber_source_weights_nb`): Omega_m, the n(z) interpolant
        with its photo-z, the lensing efficiency's table, and the alignment amplitudes; None when the twins do not
        cover the models (the Akima n(z), IA_NLA_LF).

        Replaces: cosmolike/cosmo2D.c (the translation's limber_source_args; the n(z) and the efficiency the tracer's
        own).
        """
        nz_args, ia_args = self.nz_args(), self.ia_args(cosmology.Omega_m)
        if nz_args is None or ia_args is None:
            return None
        return (float(cosmology.Omega_m), nz_args, self.efficiency_args(cosmology), ia_args)

    @staticmethod
    def W_kappa(a: float, fK: float, ni: int) -> float:
        """The lensing window of source bin ni at scale factor a and f_K(chi) (cosmolike/radial_weights.c)."""
        from pycosmolike.tracers import weights as radial_weights
        return radial_weights.W_kappa(a, fK, ni)

    @staticmethod
    def W_source(a: float, ni: int, hoverh0: float) -> float:
        """The source window n(z) dz/dchi of bin ni (for the alignments)."""
        from pycosmolike.tracers import weights as radial_weights
        return radial_weights.W_source(a, ni, hoverh0)

    @staticmethod
    def nz(z: float, ni: int) -> float:
        """n(z) of source bin ni, with its photo-z shift."""
        from pycosmolike.survey import redshift as redshift_spline
        return redshift_spline.nz_source_photoz(z, ni)


class GalaxyDensity(Tracer):
    """The density of the lens galaxies.

    Attributes
    ----------
    bias_model : list of int
        The redshift-evolution model of each bias parameter, [b1, b2, bs2, b3, bmag, bK] (cosmolike/bias.c).
    include_HOD_GX : int
        1: the halo-model (HOD) galaxy power instead of the perturbative bias.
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
    update : The bias parameters, the photo-z shifts, and the point mass (each copied into the legacy globals).
    point_mass : The point-mass term of gamma_t.
    W_gal, W_mag, W_RSD : The windows of a lens bin.
    nz : n(z) of a lens bin with its photo-z shift and stretch.

    """

    G_OVER_C2 = 1.6e-23  # G/c^2 of the point mass, in CosmoLike's units (cosmolike/generic_interface.cpp).
    PM_UNIT = 1.e+13  # The point-mass amplitude's unit.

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
        self.pm = np.zeros(self.nbin)
        n = Sample.MAX_BINS  # The nuisance's defaults (cosmolike/structs.c, reset_nuisance_struct).
        self.gb, self.dz, self.stretch = np.zeros((n, n)), np.zeros(n), np.ones(n)

    def apply_switches(self) -> None:
        """The HOD switch (`cosmo2D`'s include_HOD_GX); a flip draws a new `nuisance.random_galaxy_bias`.

        Replaces: cosmolike/generic_interface.cpp#cosmolike_interface::init_include_HOD_GX.
        """
        from pycosmolike._cosmolike.cosmolike import structs
        from pycosmolike.twopoint import angular as cosmo2D
        if cosmo2D.get_include_HOD_GX() != self.include_HOD_GX:
            cosmo2D.set_include_HOD_GX(self.include_HOD_GX)
            structs.nuisance.random_galaxy_bias = self._new_key()

    def apply_models(self) -> None:
        """Replaces: cosmolike/generic_interface.cpp#cosmolike_interface::init_bias."""
        from pycosmolike._cosmolike.cosmolike import structs
        for i, b in enumerate(self.bias_model):
            structs.like.galaxy_bias_model[i] = b

    def update(self, params: dict, force: bool = False) -> None:
        """Replaces: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_bias_fastpt (linear, nonlinear,
        magnification, nonlocal), cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_clustering_photoz,
        cosmolike/generic_interface.hpp#cosmolike_interface::PointMass::set_pm_vector.

        Each value is kept where it changed less than fdiff's tolerance.

        The lens photo-z shifts are the parameters named by `tracers.lens_photoz_param` (the challenge's yaml: the
        sources', DZ_S).
        """
        from pycosmolike._cosmolike.cosmolike import structs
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
        nu.gb[:, :] = gb  # The copy the legacy readers use.
        if force or update:
            nu.random_galaxy_bias = self._new_key()

        dz = self._params(params, self.cfg.tracers.lens_photoz_param, 0.0)
        mask = self._mask(force, self.dz[:n], dz)
        self.dz[:n][mask] = dz[mask]
        nu.photoz[1, 0, :n], nu.photoz[1, 1, :n] = self.dz[:n], self.stretch[:n]
        if force or mask.any():
            nu.random_photoz_clustering = self._new_key()

        self.pm = self._params(params, "PM", 0.0)
        PointMass.get_instance().set_pm_vector(self.pm)  # For the legacy assembly, until DataVector's family.

    def bias_args(self) -> tuple | None:
        """The arguments of the bias twins (`kernels.tracers._gb1_nb`, `_gbmag_nb`): the bias parameters `gb`
        [6][bins] and b1's model; None for models the twins do not cover (b1 other than per bin or a power law, bmag
        other than per bin).

        Replaces: cosmolike/bias.c (the translation's bias_args; from the tracer's own models).
        """
        from pycosmolike.tracers import bias
        if self.bias_model[0] not in (bias.B1_PER_BIN, bias.B1_POWER_LAW) or self.bias_model[4] != bias.BMAG_PER_BIN:
            return None
        return (self.gb, int(self.bias_model[0]))

    def zmax_photoz(self) -> float:
        """The far edge in z of the shifted and stretched support: max(zall_max, max_i over bins moved outward of
        zmean_i + stretch_i (zall_max - zmean_i) + shift_i).

        Replaces: cosmolike/redshift_spline.c#zmax_lens_photoz.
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

        Replaces: cosmolike/redshift_spline.c (the translation's nz_lens_photoz_args; the interpolant the tracer's own).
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

        Replaces: cosmolike/redshift_spline.c#g_lens (its table; by the legacy kernel `_g_lens_table_nb`).
        """
        photoz = tuple(self.dz[:self.nbin]) + tuple(self.stretch[:self.nbin])
        return self._efficiency_table(cosmology, kernels.tracers._g_lens_table_nb, self.zmax_photoz(), photoz)

    def window_args(self, cosmology: "object") -> tuple | None:
        """The arguments of the lens windows' twins (`_limber_lens_weights_nb`): Omega_m, the n(z) interpolant with
        its photo-z, the magnification efficiency's table, and the bias; None outside the twins' cover.

        Replaces: cosmolike/cosmo2D.c (the translation's limber_lens_weights_numba; the n(z) and the efficiency the
        tracer's own).
        """
        nz_args, b_args = self.nz_args(), self.bias_args()
        if nz_args is None or b_args is None:
            return None
        return (float(cosmology.Omega_m), nz_args, self.efficiency_args(cosmology), b_args)

    def bmag_at_zero(self) -> np.array:
        """The magnification bias of each lens bin at z = 0, b_mag(0, i) (`bias.gbmag`, wrapped), as the non-Limber
        engines read it; the legacy reader for a model it does not support."""
        from pycosmolike.tracers import bias
        if self.bias_model[4] == bias.BMAG_PER_BIN:
            return np.array(self.gb[4, :self.nbin])
        return np.array([bias.gbmag(0., i) for i in range(self.nbin)])  # The legacy reader reports the model.

    LIMBER_Z_FLOOR = 0.001  # The near edge of a Limber range is at least this redshift (a < 1).

    def limber_range(self, ni: int) -> tuple:
        """Lens bin ni's Limber range in a and the near edge of its n(z) support: (amin, amax, a_nz), with

            amin = 1/(1 + zmax + 2|dz|),   a_nz = 1/(1 + max(zmin - 2|dz|, LIMBER_Z_FLOOR)),

        zmax, zmin the support's edges stretched about the fiducial mean, dz the shift; amax = a_nz, or, with
        magnification, the source sample's near edge 1/(1 + max(zmin_sources, LIMBER_Z_FLOOR)).

        Replaces: cosmolike/redshift_spline.c#amin_lens, cosmolike/redshift_spline.c#amax_lens,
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

        Replaces: cosmolike/cosmo2D.c#create_cosmo_nodes_lens (the range and the split; the bounds of
        cosmolike/redshift_spline.c#amin_lens, #amax_lens, and cosmolike/cosmo2D.c#amax_lens_nz; the nodes are
        `Cosmology.nodes_panels`).
        """
        from pycosmolike.twopoint import angular as cosmo2D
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

        Replaces: cosmolike/generic_interface.cpp#cosmolike_interface::PointMass::get_pm.
        """
        from pycosmolike.survey import redshift as redshift_spline
        from pycosmolike.cosmology import background as cosmo3D
        a_lens = 1.0/(1.0 + redshift_spline.zmean(zl))
        chi_lens = cosmo3D.chi(a_lens)
        return 4*math.pi*self.G_OVER_C2*self.pm[zl]*self.PM_UNIT * \
            redshift_spline.g_tomo(a_lens, zs)/(theta*theta)/(chi_lens*a_lens*a_lens*a_lens)

    @staticmethod
    def W_gal(a: float, ni: int, hoverh0: float) -> float:
        """The clustering window n(z) dz/dchi of lens bin ni (cosmolike/radial_weights.c)."""
        from pycosmolike.tracers import weights as radial_weights
        return radial_weights.W_gal(a, ni, hoverh0)

    @staticmethod
    def W_mag(a: float, fK: float, ni: int) -> float:
        """The magnification window of lens bin ni."""
        from pycosmolike.tracers import weights as radial_weights
        return radial_weights.W_mag(a, fK, ni)

    @staticmethod
    def W_RSD(l: float, a0: float, a1: float, ni: int) -> float:
        """The RSD window of lens bin ni (the callers pass l = ell + 1/2: cosmolike/radial_weights.c, suspected
        bug of kind (a), reproduced)."""
        from pycosmolike.tracers import weights as radial_weights
        return radial_weights.W_RSD(l, a0, a1, ni)

    @staticmethod
    def nz(z: float, ni: int) -> float:
        """n(z) of lens bin ni, with its photo-z shift and stretch."""
        from pycosmolike.survey import redshift as redshift_spline
        return redshift_spline.nz_lens_photoz(z, ni)
