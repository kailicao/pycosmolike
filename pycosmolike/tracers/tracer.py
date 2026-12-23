"""The tracers' base class: one sample's field, its models, and its nuisance parameters.

Classes
-------
Tracer : Base class: one sample's field, its models, and its nuisance parameters.

Notes
-----
The windows (W_kappa, W_source, W_gal, W_mag, W_RSD of cosmolike/radial_weights.c), the alignment amplitudes
(cosmolike/IA.c), the bias models (cosmolike/bias.c), and the n(z) with its photo-z (cosmolike/redshift_spline.c)
are the tracers' products. Each tracer keeps its nuisance parameters as its own attributes (the photo-z shifts and
stretches, the alignment amplitudes, the bias parameters) and hands them, with its n(z) interpolant and lensing
efficiency tables, to the kernels of `pycosmolike.kernels` through `nz_args`, `window_args`, `efficiency_args`,
`ia_args`, and `bias_args`; it reads its accuracy settings from the configuration (`Config.ntable`). It
writes its models and nuisance into CosmoLike's global structures (`nuisance`, `like.galaxy_bias_model`), as a copy,
for the translation's code that reads them: the engines for models the kernels do not cover, the covariance's C code,
and the per-value methods of the tracers (`W_kappa`, `nz`, `point_mass`, and the others), which call the translation's
functions.

"""

import math

import numpy as np

from pycosmolike.support import deflection
from pycosmolike.config import Config
from pycosmolike.survey import Sample
from pycosmolike._translated.cosmolike.generic_interface_helpers import RandomNumber


def _differs(old: np.array, new: np.array) -> np.array:
    """Entry by entry, whether `new` differs from `old` beyond CosmoLike's tolerance (`fdiff`, negated as written there,
    so that a NaN on either side counts as a change, as in the C)."""
    d = np.abs(old - new)
    return ~((d < Tracer.RTOL_CHANGE*np.abs(old + new)) | (d < Tracer.ATOL_CHANGE))


def _nz_interpolant(z: np.array, nz: np.array, zall: np.array, zmid_convention: int, fine_factor: int) -> tuple:
    """A sample's n(z) interpolant on a uniform fine grid: the histogram's heights placed at the cells' centers: half
    a cell above the file's z, or at the file's z where it lists the centers (`zmid_convention` 1), each bin normalized
    to a unit histogram sum (row 0 the whole sample), a GSL fit through each row (`Ntable.photoz_interpolation_type`,
    read by the translation's allocator: cubic spline, linear, Steffen), sampled on fine_factor * nzbins + 1 points just
    inside the fit's range, and a natural cubic there.

    Parameters: z [nzbins], the file's z column; nz [ntomo][nzbins], the bins' heights; zall, the sample's whole
    range; zmid_convention (`survey.photoz_zmid_convention`); fine_factor (`Ntable.nz_fine_sampling_factor`, from
    `Config.ntable`). Returns: (fine [2][ntomo+1][nfine]: the values and the cubic's coefficients, zmin_fine,
    inv_dz_fine, nfine), the arguments of the n(z) twins.

    Explained in: pycosmolike/tracers/tracer.py.
    Corresponds to: cosmolike/redshift_spline.c#nz_source_photoz (the table preparation; their midpoint path; one
    builder for both, the samples' histogram readers `zdistr_histo_n` and `pf_histo_n` being the same),
    cosmolike/redshift_spline.c#nz_lens_photoz (the table preparation; their midpoint path; one builder for both, the
    samples' histogram readers `zdistr_histo_n` and `pf_histo_n` being the same).
    """
    from pycosmolike._translated.lib import gsl
    from pycosmolike._translated.cosmolike import basics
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
    apply_models : Write the field's model choices into the translation's globals (once per run).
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
        """A new cache key for the translation's tables; the tracer's version is raised with it."""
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
        """The lensing efficiency g(a) = int_amin^a da' n(z(a'))/a'^2 (1 - chi(a)/chi(a')) of each bin on N_a nodes in
        a from 1/(1 + zmax) to EFFICIENCY_AMAX, by running trapezoid sums on a grid EFFICIENCY_STEPS (1 + |accuracy|)
        times finer (the translation's kernel `kernel`), kept by the cosmology's version and the photo-z values.
        Returns: the arguments of the efficiency's twin, (table, N_a, amin, amax, dac)."""
        from pycosmolike._translated.cosmolike import basics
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
        deflection.apply(self._g_tab, amin, amax)
        dac = (amax - amin) / (float(N_a) - 1.0)
        self._g_args = (self._g_tab, N_a, amin, amax, dac)
        self._g_key = key
        return self._g_args

    def apply_models(self) -> None:
        """Write the model choices. This is a hook for derived classes."""

    def update(self, params: dict, force: bool = False) -> None:
        """Take the nuisance parameters of a point. This is a hook for derived classes."""
