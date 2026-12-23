"""The shear tracer.

Classes
-------
Shear : The source galaxies' shear: intrinsic alignments, shear calibration m, photo-z shift.

"""

import numpy as np

from pycosmolike import kernels
from pycosmolike.config import Config
from pycosmolike.support import settings
from pycosmolike.survey import Sample
from pycosmolike.tracers.tracer import Tracer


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
        1: the halo-model alignments of Fortuna et al. (2021) (NLA only): the NLA term for the red centrals, and the
        satellites' 1-halo terms, with the parameters `<prefix>IA_HALO_A1H`, `IA_HALO_ETA1H`, `IA_HALO_ZPIVOT`
        (a_1h, eta_1h, z_pivot), `IA_RED_1` to `IA_RED_4` (the red fractions' sigmoids: lg M and width of the
        centrals, then of the satellites), and `IA_HOD_1` to `IA_HOD_6` (the HOD of the shape sample: lg M_min,
        sigma_lgM, lg M_1, lg M_0, alpha, f_c).
    m : np.array, shape: `(nbin,)`, dtype: ``float``
        The shear calibration of each bin (copied to `nuisance.shear_calibration_m`).
    dz : np.array, shape: `(MAX_SIZE_ARRAYS,)`, dtype: ``float``
        The photo-z shift of each bin, 0 beyond the bins (copied to `nuisance.photoz[0][0]`).
    luminosity_function : str or None
        "GAMA" or "DEEP2" under IA_NLA_LF (`tracers.luminosity_function`), None otherwise.
    m_lim : float or None
        The source sample's limiting apparent magnitude under IA_NLA_LF (`survey.m_lim`), None otherwise.
    ia : np.array, shape: `(MAX_SIZE_ARRAYS, MAX_SIZE_ARRAYS)`, dtype: ``float``
        The alignment amplitudes in the layout of `nuisance.ia` (rows A_1, A_2, b_TA; per bin, or (A, eta) in slots
        0 and 1 for IA_REDSHIFT_EVOLUTION; the ten parameters of the luminosity-function model in row 0 for
        IA_NLA_LF), copied there.
    oneplusz0, c1rhocrit : float
        1 + z_0 (IA_REDSHIFT_EVOLUTION; 0 otherwise, IA_NLA_LF included, where CosmoLike sets none) and C_1 rho_crit
        of the amplitudes.
    ia_halo, ia_red, ia_hod : np.array, shape: `(MAX_SIZE_ARRAYS,)`, dtype: ``float``
        The halo-model alignments' parameters (include_halo_IA 1) in the layouts of `nuisance.ia_halo`,
        `nuisance.ia_red`, and `nuisance.ia_hod`, copied there.

    Methods
    -------
    apply_models : The alignment model (`nuisance.IA_MODEL`, `IA`, `IA_code`), with IA_NLA_LF's luminosity
        functions and limiting magnitude.
    update : m, the photo-z shifts, the alignment amplitudes, and the halo-model alignments' parameters (each copied
        into `nuisance`).
    idle_amplitudes : The alignment amplitudes given and not 0 that the vector's alignment model does not read.
    W_kappa, W_source : The lensing and source windows of a bin.
    nz : n(z) of a bin with its photo-z shift.

    """

    C1_RHOCRIT = 0.01389  # C_1 rho_crit of the NLA amplitude.
    ONEPLUSZ0 = 1.62  # 1 + z_0 of IA_REDSHIFT_EVOLUTION.
    LF_PARAMS = ("IA_ETA_HIGHZ", "IA_BETA", "IA_LF_ALPHA", "IA_LF_P", "IA_LF_Q", "IA_LF_RED_ALPHA", "IA_LF_RED_P",
                 "IA_LF_RED_Q")  # IA_NLA_LF's parameters in nuisance.ia[0][2..9], after A and eta (A1_1, A1_2).
    LUMINOSITY_FUNCTIONS = ("GAMA", "DEEP2")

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
        if t.include_halo_IA == 1 and t.IA_model != 0:
            raise ValueError("tracers.include_halo_IA 1 needs tracers.IA_model 0: the halo-model alignments support "
                             "the NLA model only (cosmolike/cosmo2D.c stops: \"include_halo_IA supports the NLA model "
                             "only\")")
        self.IA_model, self.IA_redshift_evolution = int(t.IA_model), int(t.IA_redshift_evolution)
        self.IA_code, self.include_halo_IA = int(t.IA_code), int(t.include_halo_IA)
        # NLA needs no one-loop alignment tables, so IA_code 1 falls back to the C's FAST-PT, as in cocoa_roman_real's
        # likelihood (which then asks for no Python FAST-PT tables).
        if self.IA_model == 0 and self.IA_code == 1:
            self.IA_code = 0
        # IA_NLA_LF reads the luminosity functions and the limiting magnitude, which the C leaves unset (it then stops
        # with "Missing Luminosity function"): both are required.
        self.luminosity_function, self.m_lim = None, None
        if self.IA_redshift_evolution == 1:
            if t.luminosity_function not in self.LUMINOSITY_FUNCTIONS:
                raise ValueError(f"tracers.luminosity_function: {t.luminosity_function!r} (IA_redshift_evolution 1 "
                                 "needs \"GAMA\" or \"DEEP2\"; CosmoLike stops with \"Missing Luminosity function\" "
                                 "without one)")
            m_lim = cfg.survey.m_lim
            if (m_lim is None or isinstance(m_lim, bool) or not isinstance(m_lim, (int, float))
                    or not np.isfinite(m_lim)):
                raise ValueError(f"survey.m_lim: {m_lim!r} (IA_redshift_evolution 1 needs the source sample's limiting "
                                 "apparent magnitude)")
            self.luminosity_function, self.m_lim = t.luminosity_function, float(m_lim)
            # CosmoLike's shear and galaxy-galaxy lensing spectra evaluate the tidal-torquing amplitude under NLA as
            # well, and IA_A2_Z1Z2 stops there under IA_NLA_LF: only the probes without shear run.
            from pycosmolike.layout import Layout
            flags = Layout.PROBE_SETS.get(cfg.layout.probes.strip("\t ").lower(), (0,)*6)
            if flags[0] or flags[1]:
                raise ValueError(f"tracers.IA_redshift_evolution 1 with layout.probes {cfg.layout.probes!r}: CosmoLike "
                                 "stops with \"IA_NLA_LF TT not supported\" (cosmolike/IA.c, IA_A2_Z1Z2), which its "
                                 "shear and galaxy-galaxy lensing spectra reach under NLA too; only probes without "
                                 "shear (\"wtheta\") run with it")
        self.m = np.zeros(self.nbin)
        n = Sample.MAX_BINS  # The nuisance's defaults (cosmolike/structs.c, reset_nuisance_struct).
        self.dz, self.ia = np.zeros(n), np.zeros((n, n))
        self.oneplusz0, self.c1rhocrit = 0.0, self.C1_RHOCRIT
        self.ia_halo, self.ia_red, self.ia_hod = np.zeros(n), np.zeros(n), np.zeros(n)

    def apply_switches(self) -> None:
        """The halo-model alignment switch (`cosmo2D`'s include_halo_IA); a flip draws a new `nuisance.random_ia`.

        Explained in: pycosmolike/tracers/shear.py#Shear.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::init_include_halo_IA.
        """
        from pycosmolike._translated.cosmolike import structs
        from pycosmolike._translated.cosmolike import cosmo2D
        if cosmo2D.get_include_halo_IA() != self.include_halo_IA:
            cosmo2D.set_include_halo_IA(self.include_halo_IA)
            structs.nuisance.random_ia = self._new_key()

    def apply_models(self) -> None:
        """The alignment model; under IA_NLA_LF, also the luminosity functions (`LF_coefficients`) and the limiting
        magnitude (`survey.m_lim`), which CosmoLike's interface does not set.

        Explained in: pycosmolike/tracers/shear.py#Shear.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::init_IA_fastpt,
        cosmolike/IA.c#set_LF_GAMA, cosmolike/IA.c#set_LF_DEEP2.
        """
        from pycosmolike._translated.cosmolike import structs
        from pycosmolike._translated.cosmolike import IA
        structs.nuisance.IA_MODEL = self.IA_model
        structs.nuisance.IA = self.IA_redshift_evolution
        structs.nuisance.IA_code = self.IA_code
        if self.IA_redshift_evolution == IA.IA_NLA_LF:
            (IA.set_LF_GAMA if self.luminosity_function == "GAMA" else IA.set_LF_DEEP2)()
            structs.survey.m_lim = self.m_lim

    def idle_amplitudes(self, params: dict) -> list:
        """The alignment amplitudes given and not 0 that the vector's alignment model has no use for: the
        second-order ones under NLA, and the numbers beyond those that the redshift dependence reads.

        Explained in: pycosmolike/tracers/shear.py#Shear.
        """
        from pycosmolike._translated.cosmolike import IA
        reads = {IA.IA_REDSHIFT_BINNING: (self.nbin, self.nbin, self.nbin), IA.IA_REDSHIFT_EVOLUTION: (2, 2, 1),
                 IA.IA_NLA_LF: (2, 0, 0)}.get(self.IA_redshift_evolution, (0, 0, 0))
        if self.IA_model != IA.IA_MODEL_TATT:
            reads = (reads[0], 0, 0)
        prefix = self.cfg.tracers.param_prefix
        names = [f"{prefix}{amplitude}_{i + 1}" for amplitude, count in zip(("A1", "A2", "BTA"), reads)
                 for i in range(count, self.nbin)]
        return [name for name in names if params.get(name, 0.0) != 0.0]

    def update(self, params: dict, force: bool = False) -> None:
        """Explained in: pycosmolike/tracers/shear.py#Shear.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_shear_calib,
        cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_shear_photoz,
        cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_IA (each value kept where it changed less than
        fdiff's tolerance; under IA_NLA_LF, which that setter leaves alone, the ten parameters of the model in
        `nuisance.ia[0][0..9]`, the pivot 1 + z_0 left at 0 as CosmoLike leaves it).

        Raises
        ------
        ValueError
            Under IA_NLA_LF, when one of the model's parameters is missing: `<prefix>A1_1` (A), `<prefix>A1_2`
            (eta), and `<prefix>` + each name of `LF_PARAMS`.
        """
        from pycosmolike._translated.cosmolike import structs
        from pycosmolike._translated.cosmolike import IA
        n, nu = self.nbin, structs.nuisance

        # The shear calibration, read at the vector's assembly (no cache key).
        self.m = self._params(params, "M", 0.0)
        nu.shear_calibration_m[:n] = self.m

        # The photo-z shifts.
        dz = self._params(params, "DZ_S", 0.0)
        mask = self._mask(force, self.dz[:n], dz)
        self.dz[:n][mask] = dz[mask]
        nu.photoz[0, 0, :n] = self.dz[:n]  # The copy the translation's readers use.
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
        elif self.IA_redshift_evolution == IA.IA_NLA_LF:
            new = np.array([self._param(params, name) for name in ("A1_1", "A1_2") + self.LF_PARAMS])
            mask = self._mask(force, ia[0, :10], new)
            if mask.any():
                ia[0, :10][mask] = new[mask]
                update = True
        nu.ia[:, :] = ia  # The copies the translation's readers use.
        nu.oneplusz0_ia, nu.c1rhocrit_ia = self.oneplusz0, self.c1rhocrit
        if force or update:
            nu.random_ia = self._new_key()
        if self.include_halo_IA == 1:
            self._update_halo_ia(params, force)

    # The halo-model alignments' parameters: (name after the prefix, array, slot).
    HALO_IA_PARAMS = (("IA_HALO_A1H", "ia_halo", 0), ("IA_HALO_ETA1H", "ia_halo", 1), ("IA_HALO_ZPIVOT", "ia_halo", 2),
                      *((f"IA_RED_{i + 1}", "ia_red", i) for i in range(4)),
                      *((f"IA_HOD_{i + 1}", "ia_hod", i) for i in range(6)))

    def _update_halo_ia(self, params: dict, force: bool) -> None:
        """The halo-model alignments' parameters, each required, checked as the C checks them, and copied into
        `nuisance.ia_halo`, `nuisance.ia_red`, and `nuisance.ia_hod`; a change draws new `nuisance.random_ia_halo` and
        `nuisance.random_ia`.

        Explained in: pycosmolike/tracers/shear.py#Shear.
        Corresponds to: cosmolike/halo_wrapper.cpp#cosmolike_interface::set_nuisance_ia_halo_cpp.
        """
        from pycosmolike._translated.cosmolike import structs
        prefix = self.cfg.tracers.param_prefix
        new = {"ia_halo": np.zeros(3), "ia_red": np.zeros(4), "ia_hod": np.zeros(6)}
        for name, array, slot in self.HALO_IA_PARAMS:
            if f"{prefix}{name}" not in params:
                raise ValueError(f"tracers.include_halo_IA 1: the parameter {prefix}{name} is missing")
            value = float(params[f"{prefix}{name}"])
            if np.isnan(value):
                raise ValueError(f"tracers.include_halo_IA 1: {prefix}{name} is NaN")
            new[array][slot] = value
        red, a1h = new["ia_red"], new["ia_halo"][0]
        if not (red[1] > 0 and red[3] > 0):
            raise ValueError(f"tracers.include_halo_IA 1: the red-fraction widths {prefix}IA_RED_2 and "
                             f"{prefix}IA_RED_4 ({red[1]}, {red[3]}) must be > 0")
        if not abs(a1h) < 0.3:
            raise ValueError(f"tracers.include_halo_IA 1: |{prefix}IA_HALO_A1H| = {abs(a1h)} must be < 0.3 (the "
                             "alignment profile saturates at the cap)")
        update = False
        for array, values in new.items():
            old = getattr(self, array)[:values.size]
            mask = self._mask(force, old, values)
            old[mask] = values[mask]
            getattr(structs.nuisance, array)[:values.size] = old  # The copies the translation's readers use.
            update = update or bool(mask.any())
        if update:
            structs.nuisance.random_ia_halo = self._new_key()
            structs.nuisance.random_ia = self._new_key()

    def _param(self, params: dict, name: str) -> float:
        """The parameter `<prefix><name>`, which must be given and not NaN."""
        key = f"{self.cfg.tracers.param_prefix}{name}"
        if key not in params:
            raise ValueError(f"tracers: {key} missing (IA_redshift_evolution 1 needs it)")
        value = float(params[key])
        if np.isnan(value):
            raise ValueError(f"tracers: NaN in {key}")
        return value

    def ia_args(self, Omega_m: float) -> tuple | None:
        """The arguments of the alignment amplitudes' twins (`kernels.tracers._IA_A1_Z1_nb` and the others): the
        redshift dependence, the amplitudes `ia` [3][bins], 1 + z_0, C_1 rho_cr, and Omega_m; None for a model the
        twins do not cover (IA_NLA_LF).

        Explained in: pycosmolike/tracers/shear.py#Shear.
        Corresponds to: cosmolike/IA.c#IA_A1_Z1, cosmolike/IA.c#IA_A2_Z1, cosmolike/IA.c#IA_BTA_Z1 (the translation's
        IA_args; from the tracer's own state).
        """
        if self.IA_redshift_evolution not in kernels.tracers.IA_TWIN_MODELS:
            return None
        return (int(self.IA_redshift_evolution), self.ia, float(self.oneplusz0), float(self.c1rhocrit),
                float(Omega_m))

    def zmax_photoz(self) -> float:
        """The far edge in z of the shifted support: zall_max + max(0, max_j dz_j); zall_max alone under
        `accuracy.source_edge` "fixed" (the June 2025 code's edge), or the redshift it gives.

        Explained in: pycosmolike/tracers/shear.py#Shear.
        Corresponds to: cosmolike/redshift_spline.c#zmax_source_photoz.
        """
        max_shift = 0.0
        for j in range(self.nbin):
            max_shift = max(max_shift, self.dz[j])
        return settings.source_edge_at(self.cfg.accuracy.source_edge, self.sample.zall[1], max_shift)

    def nz_args(self) -> tuple | None:
        """The arguments of the n(z) twin (`kernels.tracers._nz_source_photoz_nb`): the interpolant and the photo-z
        shifts; None on the Akima path.

        Explained in: pycosmolike/tracers/shear.py#Shear.
        Corresponds to: cosmolike/redshift_spline.c#nz_source_photoz (the translation's nz_source_photoz_args; the
        interpolant the tracer's own).
        """
        nz = self._nz_fine()
        if nz is None:
            return None
        return nz + (self.dz,)

    def efficiency_args(self, cosmology: "object") -> tuple:
        """The arguments of the lensing efficiency's twin (`kernels.tracers._g_tomo_nb`), its table kept by the
        cosmology's version and the photo-z shifts.

        Explained in: pycosmolike/tracers/shear.py#Shear.
        Corresponds to: cosmolike/redshift_spline.c#g_tomo (its table; by the translation's kernel `_g_tomo_table_nb`).
        """
        photoz = tuple(self.dz[:self.nbin])
        return self._efficiency_table(cosmology, kernels.tracers._g_tomo_table_nb, self.zmax_photoz(), photoz)

    def window_args(self, cosmology: "object") -> tuple | None:
        """The arguments of the source windows' twins (`_limber_source_weights_nb`): Omega_m, the n(z) interpolant
        with its photo-z, the lensing efficiency's table, and the alignment amplitudes; None when the twins do not
        cover the models (the Akima n(z), IA_NLA_LF).

        Explained in: pycosmolike/tracers/shear.py#Shear.
        Corresponds to: cosmolike/radial_weights.c#W_kappa, cosmolike/radial_weights.c#W_source (the translation's
        limber_source_args; the n(z) and the efficiency the
        tracer's own).
        """
        nz_args, ia_args = self.nz_args(), self.ia_args(cosmology.Omega_m)
        if nz_args is None or ia_args is None:
            return None
        return (float(cosmology.Omega_m), nz_args, self.efficiency_args(cosmology), ia_args)

    @staticmethod
    def W_kappa(a: float, fK: float, ni: int) -> float:
        """The lensing window of source bin ni at scale factor a and f_K(chi) (cosmolike/radial_weights.c)."""
        from pycosmolike._translated.cosmolike import radial_weights
        return radial_weights.W_kappa(a, fK, ni)

    @staticmethod
    def W_source(a: float, ni: int, hoverh0: float) -> float:
        """The source window n(z) dz/dchi of bin ni (for the alignments)."""
        from pycosmolike._translated.cosmolike import radial_weights
        return radial_weights.W_source(a, ni, hoverh0)

    @staticmethod
    def nz(z: float, ni: int) -> float:
        """n(z) of source bin ni, with its photo-z shift."""
        from pycosmolike._translated.cosmolike import redshift_spline
        return redshift_spline.nz_source_photoz(z, ni)
