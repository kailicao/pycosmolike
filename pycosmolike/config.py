"""The run's settings: one object, grouped by family, passed down to every family.

Classes
-------
Section : The settings of one family, guarded against misspelled keys.
Config : Every section of a run, from YAML, a dictionary, or today's `.dataset` files.

Notes
-----
The defaults are Roman's real-space choices for the data challenge DC1 (cocoa_roman_real's
`likelihood/combo_3x2pt.yaml` with `EXAMPLE_MCMC.yaml`'s NLA, `IA_redshift_evolution` 3, and
`ggl_exclude` [[6, 0], [7, 0], [7, 1]]), the same as `tests/driver.py`. Each key keeps the name of
the yaml entry it comes from where there is one, so that today's files map onto it line by line.

"""

import copy
import os

import numpy as np

from pycosmolike.constants import (MAX_SIZE_ARRAYS, NODES_COARSE, NODES_DENSE, NUKS_M, NUKS_N, RANGE_MAX, RANGE_MIN,
                                   UKS_M_LNC1D, UKS_M_LNC2D, UKS_M_LNY, UKS_M_LNZ, UKS_M_W, UKS_N_LNC, UKS_N_LNZ)
from pycosmolike.numerics.helpers import RandomNumber


class Section:
    """The settings of one family: attributes with defaults; an unknown key raises `ValueError`.

    Parameters
    ----------
    name : str
        The section's name (the family's), for error messages.
    defaults : dict
        The keys and their default values.

    """

    def __init__(self, name: str, defaults: dict) -> None:
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_keys", tuple(defaults))
        for k, v in defaults.items():
            object.__setattr__(self, k, copy.deepcopy(v))

    def __setattr__(self, key: str, value: object) -> None:
        if key not in self._keys:
            raise ValueError(f"{self._name}.{key}: no such setting (known: {', '.join(self._keys)})")
        object.__setattr__(self, key, value)

    def update(self, values: dict) -> None:
        """Set several keys at once (each checked)."""
        for k, v in values.items():
            setattr(self, k, v)

    def to_dict(self) -> dict:
        """The section as a dictionary, defaults included."""
        return {k: copy.deepcopy(getattr(self, k)) for k in self._keys}

    def __repr__(self) -> str:
        return f"Section({self._name!r}, {self.to_dict()!r})"


class Config:
    """Every setting of a run, one section per family.

    Attributes
    ----------
    accuracy : Section
        The accuracy boosts and grids (`Ntable` today): `accuracy_boost`, `integration_accuracy`, `lmax`,
        `fpt_internal_boost` (the FAST-PT grid), `nonlimber_boost` (the non-Limber chi grid), and
        `cosmolike_version`, the code whose outputs are reproduced ("3ab49b0" or "dc1", `pycosmolike.settings`; by
        default the package's setting when the configuration is made, itself `PYCOSMOLIKE_VERSION` or "3ab49b0").
    survey : Section
        The samples' n(z) files and their reconstruction: `lens_nz_file`, `lens_ntomo`, `source_nz_file`,
        `source_ntomo`, `photoz_histogram_akima`, `photoz_histogram_akima_factor`, `photoz_interpolation_type`,
        `photoz_zmid_convention`.
    layout : Section
        What is measured: `probes` ("3x2pt"), `space` ("real" or "fourier"), `n_theta`, `theta_min_arcmin`,
        `theta_max_arcmin` (real space), `n_cl`, `l_min`, `l_max`, `l_max_shear` (Fourier space: the band powers),
        `ggl_exclude` (lens-source pairs left out).
    cosmology : Section
        `linear` (the run mode of P_delta: True for linear, False for Halofit's table).
    tracers : Section
        The tracers' models: `IA_model` (0 NLA, 1 TATT), `IA_redshift_evolution`, `IA_code`, `bias_model`
        (six codes, [b1, b2, bs2, b3, bmag, bK]), `include_HOD_GX`, `include_halo_IA`, `param_prefix` (the
        prefix of the nuisance parameters' names, "roman_"), `lens_photoz_param` (the parameter of the lens
        photo-z shifts: "DZ_S", the sources', as the challenge's yaml ties them).
    twopoint : Section
        `adopt_limber_gs`, `adopt_limber_gg` (0: non-Limber below LMAX_NOLIMBER; 1: Limber everywhere).
    likelihood : Section
        `data_file`, `cov_file`, `mask_file`, `use_baryon_pca` (default False), and `baryon_pca_file` (the baryonic
        principal components, one row per entry of the vector and one column per component, added to the theory
        vector when `use_baryon_pca` is true, as cocoa_roman_real's option of that name).

    Class Methods
    -------------
    from_dict : A configuration from a nested dictionary (section -> key -> value).
    from_yaml : A configuration from a YAML file (needs PyYAML).
    roman_real : Roman's real-space choices for DC1, from the package's YAML file.
    from_dataset : A configuration from today's `.dataset` file (the converter of the design page).

    Methods
    -------
    to_dict : The configuration as a nested dictionary, defaults included.
    is_dc1 : Whether the configuration reproduces the June 2025 code (`accuracy.cosmolike_version` "dc1").

    """

    DEFAULTS = {
        "accuracy": {"accuracy_boost": 1.0, "integration_accuracy": 0, "lmax": 100000,
                     "fpt_internal_boost": 1.0, "nonlimber_boost": 1.0, "cosmolike_version": None},
        "survey": {"lens_nz_file": "", "lens_ntomo": 0, "source_nz_file": "", "source_ntomo": 0,
                   "photoz_histogram_akima": 0, "photoz_histogram_akima_factor": 3,
                   "photoz_interpolation_type": 0, "photoz_zmid_convention": 0},
        "layout": {"probes": "3x2pt", "space": "real", "n_theta": 15, "theta_min_arcmin": 2.5,
                   "theta_max_arcmin": 250.0, "n_cl": 15, "l_min": 30, "l_max": 4000, "l_max_shear": 4000,
                   "ggl_exclude": [[6, 0], [7, 0], [7, 1]]},
        "cosmology": {"linear": False},
        "tracers": {"IA_model": 0, "IA_redshift_evolution": 3, "IA_code": 0, "bias_model": [0, 0, 0, 1, 0, 0],
                    "include_HOD_GX": 0, "include_halo_IA": 0, "param_prefix": "roman_",
                    "lens_photoz_param": "DZ_S"},
        "twopoint": {"adopt_limber_gs": 0, "adopt_limber_gg": 0},
        "likelihood": {"data_file": "", "cov_file": "", "mask_file": "", "use_baryon_pca": False,
                       "baryon_pca_file": ""},
    }  # Roman's real-space choices for DC1 (combo_3x2pt.yaml, EXAMPLE_MCMC.yaml).

    def __init__(self) -> None:
        from pycosmolike import settings
        for name, defaults in self.DEFAULTS.items():
            setattr(self, name, Section(name, defaults))
        self.accuracy.cosmolike_version = settings.cosmolike_version  # Fixed here, read once by the model.

    def is_dc1(self) -> bool:
        """Whether the configuration reproduces the June 2025 code (`accuracy.cosmolike_version` "dc1")."""
        from pycosmolike import settings
        return settings._check(self.accuracy.cosmolike_version) == "dc1"

    @classmethod
    def from_dict(cls, values: dict) -> "Config":
        """A configuration from a nested dictionary; missing keys keep their defaults.

        Parameters
        ----------
        values : dict
            Section name -> {key: value}.

        Returns
        -------
        Config

        """
        cfg = cls()
        for name, section in values.items():
            if name not in cls.DEFAULTS:
                raise ValueError(f"{name}: no such section (known: {', '.join(cls.DEFAULTS)})")
            getattr(cfg, name).update(section or {})
        return cfg

    @classmethod
    def from_yaml(cls, path: str, folder: str | None = None) -> "Config":
        """A configuration from a YAML file, grouped by section (`configs/roman_real.yaml` is the model).

        Parameters
        ----------
        path : str
            The YAML file.
        folder : str, optional
            The folder relative file names are taken from; by default the YAML file's.

        Returns
        -------
        Config

        """
        import yaml  # PyYAML, needed only here.
        with open(path) as f:
            values = yaml.safe_load(f) or {}
        cfg = cls.from_dict(values)
        cfg._absolute(folder or os.path.dirname(os.path.abspath(path)))
        return cfg

    @classmethod
    def roman_real(cls, folder: str) -> "Config":
        """Roman's real-space choices for DC1 (the package's `configs/roman_real.yaml`), its files in `folder`."""
        from importlib.resources import files
        return cls.from_yaml(str(files(__package__).joinpath("configs/roman_real.yaml")), folder)

    @classmethod
    def from_dataset(cls, folder: str, dataset: str, **sections: dict) -> "Config":
        """A configuration from today's `.dataset` file (key = value lines), with the defaults for the rest.

        Parameters
        ----------
        folder : str
            The dataset's folder; its file names are taken from it.
        dataset : str
            The `.dataset` file's name.
        **sections : dict
            Overrides, section name -> {key: value}.

        Returns
        -------
        Config

        """
        d = {}
        with open(os.path.join(folder, dataset)) as f:
            for line in f:
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = (s.strip() for s in line.split("=", 1))
                    d[k] = v
        if "n_cl" in d:  # Fourier space: the band powers (cocoa_roman_fourier's dataset).
            layout = {"space": "fourier", "n_cl": int(d["n_cl"]), "l_min": int(float(d["l_min"])),
                      "l_max": int(float(d["l_max"])), "l_max_shear": int(float(d["l_max_shear"]))}
        else:
            layout = {"n_theta": int(d["n_theta"]), "theta_min_arcmin": float(d["theta_min_arcmin"]),
                      "theta_max_arcmin": float(d["theta_max_arcmin"])}
        cfg = cls.from_dict({
            "survey": {"lens_nz_file": d["nz_lens_file"], "lens_ntomo": int(d["lens_ntomo"]),
                       "source_nz_file": d["nz_source_file"], "source_ntomo": int(d["source_ntomo"])},
            "layout": layout,
            "likelihood": {"data_file": d["data_file"], "cov_file": d["cov_file"], "mask_file": d["mask_file"],
                           "baryon_pca_file": d.get("baryon_pca_file", "")},
        })
        cfg._absolute(folder)
        for name, values in sections.items():
            getattr(cfg, name).update(values)
        return cfg

    def _absolute(self, folder: str) -> None:
        """Make the file names absolute, taken from `folder`."""
        for section, key in (("survey", "lens_nz_file"), ("survey", "source_nz_file"), ("likelihood", "data_file"),
                             ("likelihood", "cov_file"), ("likelihood", "mask_file"),
                             ("likelihood", "baryon_pca_file")):
            value = getattr(getattr(self, section), key)
            if value and not os.path.isabs(value):
                setattr(getattr(self, section), key, os.path.join(folder, value))

    def to_dict(self) -> dict:
        """The configuration as a nested dictionary, defaults included (to write it beside an output)."""
        return {name: getattr(self, name).to_dict() for name in self.DEFAULTS}

    # The baselines of the grids the accuracy boost scales (cosmolike/structs.c, reset_Ntable_struct).
    N_A = 256  # Scale factors of the cosmology tables.
    N_A_DC1 = 300  # The same, under settings.cosmolike_version "dc1" (the June 2025 code).
    N_ELL = (512, 192)  # Dense and coarse multipole nodes of the C_l tables.
    N_ELL_DC1 = (350, 0)  # The same under "dc1" (no coarse grid: every node exact).
    DCX_DLNK_NLNK = (256, 128)  # Dense and coarse ln k nodes of the dC_X/dlnk tables.
    NL_NCHI = 512  # The non-Limber chi grid.
    NZ_FINE_SAMPLING_FACTOR = 5  # The n(z) fine sampling.
    N_M_COARSE = 192  # Coarse sigma^2(M) nodes.
    HALO_UKS_N = (40, 64)  # u_KS coarse ln c and ln z nodes.
    HALO_NFW_N = 131072  # u_nfw_c dense ln t nodes.
    HALO_NA_LENS = 51  # p_gm/p_gg scale factors per lens bin.
    HALO_IA_NA = 51  # Halo IA scale factors.
    MAX_GRID_REFINEMENT = 16.0  # The largest refinement of the scale-factor grid (a power of 2).
    FPT_INTERNAL_BASELINE = 0.5  # FAST-PT's internal grid when no run sets it (cosmolike/structs.c).

    def ntable(self) -> dict:
        """The accuracy settings of `Ntable`, computed from the accuracy section and the baselines.

        Returns
        -------
        dict
            `Ntable` field (or `(field, slot)`) -> value.

        Notes
        -----
        The legacy setters keep the first call's values as baselines; a configuration is applied once, so the
        baselines are the class constants above, which give the same values. The FAST-PT internal grid is
        `fpt_internal_boost` times the accuracy boost, as the likelihood's order of calls gives.

        """
        import math
        from pycosmolike._cosmolike.cosmolike import structs
        a = self.accuracy
        b = float(a.accuracy_boost)
        if not b > 0:
            raise ValueError(f"accuracy.accuracy_boost: {b} (expected > 0)")
        if not float(a.fpt_internal_boost) > 0:
            raise ValueError(f"accuracy.fpt_internal_boost: {a.fpt_internal_boost} (expected > 0)")
        if not float(a.nonlimber_boost) > 0:
            raise ValueError(f"accuracy.nonlimber_boost: {a.nonlimber_boost} (expected > 0)")
        dc1 = self.is_dc1()
        n_a = self.N_A_DC1 if dc1 else self.N_A
        n_ell = self.N_ELL_DC1 if dc1 else self.N_ELL
        D, C = structs.NODES_DENSE, structs.NODES_COARSE
        if b > 1.0:
            n_a = (n_a - 1)*int(min(math.pow(2.0, math.ceil(math.log2(b))), self.MAX_GRID_REFINEMENT)) + 1
        else:
            n_a = int(math.ceil(n_a*b))
        return {
            "LMAX": int(a.lmax),
            "N_a": n_a,
            ("N_ell", D): int(math.ceil(n_ell[0]*b)),
            ("N_ell", C): int(math.ceil(n_ell[1]*b)),
            ("dCX_dlnk_nlnk", D): int(math.ceil(self.DCX_DLNK_NLNK[0]*b)),
            ("dCX_dlnk_nlnk", C): int(math.ceil(self.DCX_DLNK_NLNK[1]*b)),
            "NL_Nchi_boost": float(a.nonlimber_boost),
            "NL_Nchi": int(math.ceil(self.NL_NCHI*b*float(a.nonlimber_boost))),
            "nz_fine_sampling_factor": int(math.ceil(self.NZ_FINE_SAMPLING_FACTOR*b)),
            ("N_M", C): int(math.ceil(self.N_M_COARSE*b)),
            ("halo_uks_n", structs.UKS_N_LNC): int(math.ceil(self.HALO_UKS_N[0]*b)),
            ("halo_uks_n", structs.UKS_N_LNZ): int(math.ceil(self.HALO_UKS_N[1]*b)),
            "halo_nfw_n": int(math.ceil(self.HALO_NFW_N*b)),
            "halo_na_lens": int(math.ceil(self.HALO_NA_LENS*b)),
            "halo_ia_na": int(math.ceil(self.HALO_IA_NA*b)),
            "FPT_internal_accuracy_boost": float(a.fpt_internal_boost)*b,
            "FPTboost": int(b - 1.0) if b > 1 else 0,
            "high_def_integration": int(a.integration_accuracy),
        }

    def apply_accuracy(self) -> None:
        """Write the accuracy section into the legacy globals (`Ntable`, with a new cache key).

        Replaces: cosmolike/generic_interface.cpp#cosmolike_interface::init_fpt_internal_boost,
        cosmolike/generic_interface.cpp#cosmolike_interface::init_nonlimber_accuracy_boost,
        cosmolike/generic_interface.cpp#cosmolike_interface::init_ntable_lmax,
        cosmolike/generic_interface.cpp#cosmolike_interface::init_accuracy_boost.
        """
        from pycosmolike._cosmolike.cosmolike import generic_interface as gi
        from pycosmolike._cosmolike.cosmolike import structs
        values = self.ntable()
        for key, value in values.items():
            if isinstance(key, tuple):
                getattr(structs.Ntable, key[0])[key[1]] = value
            else:
                setattr(structs.Ntable, key, value)
        structs.Ntable.random = RandomNumber.get_instance().get()
        self._apply_legacy_baselines()

    def _apply_legacy_baselines(self) -> None:
        """The first-call baselines the legacy `init_accuracy_boost` and `init_nonlimber_accuracy_boost` keep, so that
        a later legacy call (the covariance layer reapplies the boost) scales the same baselines as the C would."""
        from pycosmolike._cosmolike.cosmolike import generic_interface as gi
        cache = gi._init_accuracy_boost_cache
        cache[0] = self.N_A_DC1 if self.is_dc1() else self.N_A
        cache[1] = (self.N_ELL_DC1 if self.is_dc1() else self.N_ELL)[0]
        cache[2] = self.DCX_DLNK_NLNK[0]
        cache[4] = self.NZ_FINE_SAMPLING_FACTOR
        cache[5] = (self.N_ELL_DC1 if self.is_dc1() else self.N_ELL)[1]
        cache[6] = self.DCX_DLNK_NLNK[1]
        cache[7] = self.N_M_COARSE
        cache[8], cache[9] = self.HALO_UKS_N
        cache[10] = self.HALO_NFW_N
        cache[11] = self.HALO_NA_LENS
        cache[12] = self.HALO_IA_NA
        gi._init_accuracy_boost_fptcache = float(self.accuracy.fpt_internal_boost)
        gi.nl_nchi_base = self.NL_NCHI
        gi.nl_accuracy_boost = float(self.accuracy.accuracy_boost)

# =====================================================================================================================
# The accuracy grids and fixed ranges: the structures lim and Ntab of structs.h, their global instances limits and
# Ntable, and reset_Ntable_struct of structs.c, moved here unchanged (their comments give the C lines).
# =====================================================================================================================

class lim:
    """Fixed ranges: a_min, the k range, the non-Limber multipole limit, and the halo-model ranges.

    Translates: cosmolike/structs.h#lim (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (C lines 31-50).
        self.a_min: float = 0.0
        self.a_min_hm: float = 0.0
        self.k_cH0: np.ndarray = np.zeros(2)  # k range [RANGE_MIN, RANGE_MAX] in units of H0/c

        self.LMIN_tab: int = 0
        self.LMAX_NOLIMBER: int = 0
        # HALO MODEL
        self.halo_m: np.ndarray = np.zeros(2)  # halo.c mass range [RANGE_MIN, RANGE_MAX] (M_sun/h)
        self.halo_sigma_min: float = 0.0  # sigma-table floor, including covariance tail
        self.halo_uks_c: np.ndarray = np.zeros(2)  # u_KS concentration range [RANGE_MIN, RANGE_MAX]; queries outside
        #                                            are clamped to it (u_KS: future_port_unfinished/halo_tsz.c, not
        #                                            compiled)


class Ntab:
    """The sizes of CosmoLike's internal grids and its accuracy switches.

    Translates: cosmolike/structs.h#Ntab (3ab49b0)
    """

    def __init__(self) -> None:
        # CACHE VARIABLES (C lines 69-74).
        self.random: int = 0  # uint64_t

        # CONTROL NUM POINTS ON COSMOLIKE TABLES (C lines 75-99).
        self.LMAX: int = 0  # Cosmo2d: lmax used to compute 2D correlation function
        self.N_a: int = 0
        self.N_k_lin: int = 0
        self.N_k_nlin: int = 0
        self.N_ell: np.ndarray = np.zeros(2, dtype=np.int32)  # [NODES_DENSE] ell nodes of the C_l tables;
        #   [NODES_COARSE] coarse exact-quadrature ell nodes of the C_ss, C_gs, C_gk and C_ks tables, cubic-spline
        #   upsampled to the dense ones; 0 = exact (C_gg always exact: BAO wiggles)
        self.Ntheta: int = 0
        self.N_M: np.ndarray = np.zeros(2, dtype=np.int32)  # [NODES_DENSE] ln M nodes of the sigma^2(M) halo-model
        #   table over limits.halo_m (sigma2_fields_build in cosmo3D.c adds lower-mass nodes at the same spacing); no
        #   table reads [NODES_COARSE], although structs.c, init_ntable_nm_internal and the accuracy boost still set it
        self.NL_Nell_block: int = 0  # Cosmo2D - NL = NonLimber
        self.NL_Nchi: int = 0  # Cosmo2D - NL = NonLimber
        self.NL_Nchi_boost: float = 0.0  # NL_Nchi multiplier on top of the accuracy boost
        #                                  (init_nonlimber_accuracy_boost; 1 = none)

        # THETA RANGE ON REAL SPACE CORRELATION FUNCTIONS (C lines 100-105).
        self.vt: np.ndarray = np.zeros(2)  # theta range [RANGE_MIN, RANGE_MAX] (radians)

        # CONTROL NUM POINTS EVALUATED ON COSMOLIKE INTEGRALS (C lines 106-111).
        self.high_def_integration: int = 0

        # CONTROL NUM POINTS EVALUATED ON LIMBER DERIVATIVES (C lines 112-122).
        self.dCX_dlnk_nlnk: np.ndarray = np.zeros(2, dtype=np.int32)  # [NODES_DENSE] ln k nodes of the dC_X/dlnk
        #   scale-cut tables; [NODES_COARSE] their coarse exact ln k nodes (the ell axis pairs with
        #   N_ell[NODES_COARSE]; bicubic upsampled); 0 = exact (ln k carries the BAO wiggles)
        self.dCX_dlnk_k: np.ndarray = np.zeros(2)  # k range [RANGE_MIN, RANGE_MAX] of the dC_X/dlnk tables

        # CONTROL NUM POINTS EVALUATED BY FASPT (C lines 123-128).
        self.FPTboost: int = 0

        # HALO MODEL (C lines 129-154).
        self.halo_uks_n: np.ndarray = np.zeros(NUKS_N, dtype=np.int32)  # u_KS coarse nodes (not compiled; boosted);
        #                                                                  slots UKS_N_* (above Ntab)
        self.halo_nfw_n: int = 0  # u_nfw_c dense ln t nodes (halo.c; boosted)
        self.halo_spline_pad: int = 0  # exact coarse nodes beyond each end of every halo.c coarse -> dense spline
        #                                (tinker_alpha, coarse ln k of p_gm/p_gg; the u_KS axes)
        self.halo_uks_m: np.ndarray = np.zeros(NUKS_M, dtype=np.int32)  # u_KS dense refinement factors; slots UKS_M_*
        # mass-function table sizes, one entry per like.halo_model[0] option (HMF_TINKER_2010: the tinker_alpha
        # normalization table)
        self.halo_hmf_n: np.ndarray = np.zeros((2, MAX_SIZE_ARRAYS), dtype=np.int32)  # [NODES_COARSE] exact aa nodes
        #   on [0.25, 1]; [NODES_DENSE] dense aa lookup nodes
        self.halo_nm: int = 0  # spectra GL mass nodes at high_def_integration 0 (x2 at 1, x4 at 2, then 1024, GSL's
        #                        largest tabulated rule, from 3 on; not boosted)
        self.halo_nk_step: int = 0  # p_gm/p_gg coarse ln k step at high_def_integration 0 (halved per rung, down to
        #                             exact; not boosted)
        self.halo_na_lens: int = 0  # p_gm/p_gg a nodes per lens bin (boosted)
        self.halo_ia_lmax: int = 0  # halo-model IA: highest multipole (2, 4 or 6)
        self.halo_ia_na: int = 0  # halo-model IA tables: a nodes over the source range (boosted)

        # n(z) fin-sampling (C lines 155-165).
        self.nz_fine_sampling_factor: int = 0
        self.photoz_histogram_akima: int = 0  # 0: midpoint, 1: histogram + Akima
        self.photoz_histogram_akima_factor: int = 0  # 3, 5 or 7, independent of accuracy
        self.photoz_interpolation_type: int = 0  # 0: cspline, 1: linear, 2+: steffen (see basics.c: malloc_gsl_interp)
        self.photoz_zmid_convention: int = 0  # 0: n(z) z column = Z_LOW (left bin edges); 1: Z_MID (sample points)
        self.FPT_internal_accuracy_boost: float = 0.0  # C-FAST-PT convolution grid / output grid (pt_cfastpt.c)


limits = lim()
limits.a_min = 1.0/(1.0 + 40.0)    # a_min (z = 40, needed for CMB lensing)
limits.k_cH0[:] = [2.e-2, 3.e+6]   # k range in units of H0/c
limits.LMIN_tab = 20               # LMIN_tab
limits.LMAX_NOLIMBER = 150         # LMAX_NOLIMBER
limits.halo_m[:] = [1.0e+4, 1.0e+17]  # halo.c mass range (M_sun/h)
limits.halo_sigma_min = 1.0e-40    # sigma coverage, not the HOD mass cutoff
limits.halo_uks_c[:] = [0.05, 100.0]  # u_KS concentration range (not compiled; queries outside are clamped to it)

Ntable = Ntab()


def reset_Ntable_struct() -> None:
    """Set every grid size and accuracy setting of `Ntable` to its baseline.

    Translates: cosmolike/structs.c#reset_Ntable_struct (3ab49b0)

    No parameters; returns nothing.
    """
    # Imported here, not at the top: every module imports structs, and halo imports it too.
    from pycosmolike.halo import halomodel as halo

    # Table sizes; multiples of 8 (cache line; OpenMP Core usually set to 4/8; AVX2) (C lines 254-260).
    Ntable.LMAX = 100000
    Ntable.random = 0  # 0.0 in C, stored as uint64_t
    Ntable.N_a = 256  # N_a
    Ntable.N_k_lin = 512  # N_k_lin
    Ntable.N_k_nlin = 512  # N_k_nlin
    Ntable.N_ell[NODES_DENSE] = 512  # N_ell
    Ntable.N_ell[NODES_COARSE] = 192  # ss/gs table coarse grid; 0 = exact N_ell
    # Not in the C: settings.cosmolike_version "dc1" restores the June 2025 table sizes, 300 scale factors and 350 ell
    # nodes, every ell node exact (core dad0eed, "Squash merge with dev - version 4.0," Aug 25, 2025, made them 225
    # and 300; 279910e, "Cosmo2d 50% faster on 3x2pt," May 9, 2026, 256 and 512; a3d19e2, Sep 28, 2026, added the
    # coarse ss/gs grid).
    from pycosmolike import settings
    if settings.is_dc1():
        Ntable.N_a = 300
        Ntable.N_ell[NODES_DENSE] = 350
        Ntable.N_ell[NODES_COARSE] = 0

    # Ntheta and the sigma^2(M) nodes (C lines 261-269).
    # Ntheta: number of real-space angular bins (init_binning_real_space sets it); cosmo2D.c's real-space projections
    # and set_bin_average in basics.c read it, contrary to the trailing note on the next line
    Ntable.Ntheta = 256  # N_theta (not used by cosmo2d)
    Ntable.N_M[NODES_DENSE] = 1024  # N_M, M = mass (Halo Model)
    # N_M[NODES_COARSE]: no table reads this slot (structs.h); the FFTLog variance of cosmo3D.c fills every
    # N_M[NODES_DENSE] node itself, so the trailing note on the next line does not apply
    Ntable.N_M[NODES_COARSE] = 192  # coarse sigma^2(M) nodes (upsampled to N_M)

    # Halo model (C lines 270-286).
    Ntable.halo_uks_n[UKS_N_LNC] = 40  # u_KS coarse ln c nodes (u_KS not compiled)
    Ntable.halo_uks_n[UKS_N_LNZ] = 64  # u_KS coarse ln z nodes (u_KS not compiled)
    Ntable.halo_nfw_n = 131072  # u_nfw_c exact dense ln t nodes (halo.c)
    Ntable.halo_spline_pad = 6  # halo.c coarse spline padding nodes
    Ntable.halo_uks_m[UKS_M_LNC2D] = 12  # u_KS dense refinement: ln c (2D)
    Ntable.halo_uks_m[UKS_M_W] = 32  # u_KS dense refinement: w
    Ntable.halo_uks_m[UKS_M_LNZ] = 16  # u_KS dense refinement: ln z
    Ntable.halo_uks_m[UKS_M_LNY] = 115  # u_KS dense refinement: ln y
    Ntable.halo_uks_m[UKS_M_LNC1D] = 70  # u_KS dense refinement: ln c (1D)
    Ntable.halo_hmf_n[NODES_COARSE, halo.HMF_TINKER_2010] = 128  # tinker_alpha exact aa
    Ntable.halo_hmf_n[NODES_DENSE, halo.HMF_TINKER_2010] = 4096  # tinker_alpha dense aa
    Ntable.halo_nm = 64  # spectra mass nodes at hdi 0: chi2 ladder in the skill file (floor: 64)
    Ntable.halo_nk_step = 4  # p_gm/p_gg coarse ln k step at hdi 0
    Ntable.halo_na_lens = 51  # p_gm/p_gg a nodes per lens bin
    Ntable.halo_ia_lmax = 6  # halo IA multipoles: F21's l <= 6
    Ntable.halo_ia_na = 51  # halo IA a nodes over the source range

    # Non-Limber, integration, FAST-PT, and dC_X/dlnk settings (C lines 287-296).
    Ntable.NL_Nchi = 512  # Cosmo2D - NL = NonLimber (NL_Nchi)
    Ntable.NL_Nchi_boost = 1.0  # init_nonlimber_accuracy_boost
    Ntable.high_def_integration = 0
    Ntable.FPTboost = 0
    Ntable.dCX_dlnk_nlnk[NODES_DENSE] = 256
    Ntable.dCX_dlnk_k[RANGE_MIN] = 1.e-5
    Ntable.dCX_dlnk_k[RANGE_MAX] = 1.e2
    Ntable.dCX_dlnk_nlnk[NODES_COARSE] = 128  # half the dCX grid: measured response error <= what the retired fixed
    # quadrature imposed (max |dRF| 5.9e-3, medians ~1e-6) at 2x the refill; 0 = exact

    # n(z) reconstruction and C-FAST-PT grid (C lines 297-306).
    Ntable.nz_fine_sampling_factor = 5  # nz fine-sampling (to ensure uniform points)
    Ntable.photoz_histogram_akima = 0  # preserve the original reconstruction by default
    # The preparation factor selects a model, independently of accuracy.
    Ntable.photoz_histogram_akima_factor = 3
    Ntable.photoz_interpolation_type = 0  # 0: cspline, 1: linear, 2+: steffen
    Ntable.photoz_zmid_convention = 0  # 0: z column = Z_LOW (left edges); 1: Z_MID (points)
    # C-FAST-PT convolution grid / output grid. 0.5 is converged: an lsst_y1 scan measured delta^T C^-1 delta <= 1e-9
    # vs the single-grid path for values down to 0.27, and 1.0 recovers that path exactly
    Ntable.FPT_internal_accuracy_boost = 0.5
