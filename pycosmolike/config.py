"""The run's settings: one object, grouped by family, passed down to every family.

Classes
-------
Section : The settings of one family, guarded against misspelled keys.
Config : Every section of a run, from YAML, a dictionary, or the `.dataset` files.

Notes
-----
The defaults are Roman's real-space choices for the data challenge DC1 (cocoa_roman_real's
`likelihood/combo_3x2pt.yaml` with `EXAMPLE_MCMC.yaml`'s NLA, `IA_redshift_evolution` 3, and
`ggl_exclude` [[6, 0], [7, 0], [7, 1]]). Each key keeps the name of
the yaml entry it comes from where there is one, so that the `.dataset` files map onto it line by line.

"""

import copy
import os

from pycosmolike._translated.cosmolike.generic_interface_helpers import RandomNumber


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
        The accuracy boosts and grids (CosmoLike's `Ntable`): `accuracy_boost`, `integration_accuracy`, `lmax`,
        `fpt_internal_boost` (the FAST-PT grid), `nonlimber_boost` (the non-Limber chi grid), `halo_ia_lmax` (the
        highest multipole of the halo-model alignments' satellite profile: 2, 4, or 6),
        `cosmolike_version`, the code whose outputs are reproduced ("3ab49b0" or "dc1", `pycosmolike.support.settings`;
        by default the package's setting when the configuration is made, itself `PYCOSMOLIKE_VERSION` or "3ab49b0"),
        `source_edge`, the far edge of the source integrals ("shifted", the default, "fixed", the June 2025
        code's, or a redshift, which keeps the vector smooth in the photo-z shifts when it is a little below the n(z)
        table's top; `pycosmolike.support.settings`), `nonlimber_magnification`, where the lenses' magnification enters
        clustering's non-Limber sums: "lens_range", the default, everywhere in front of the lenses, or "nz_range",
        within the bin's own n(z) alone, an error of the core until its commit ad317e3 (Sep 30, 2026), with which the
        challenge's magnified real-space vector was made (docs/versions.md), and `nonlimber_tolerance`, the relative
        difference at which gamma_t's and w's spectra go over from the non-Limber sums to Limber: None, the default,
        for the core's (0.01 and 0.002), whose switch jumps from one block of multipoles to the next as the parameters
        move; 0 keeps the sums up to the fixed multipole 150, so that the vector is smooth in the parameters.
    survey : Section
        The samples' n(z) files and their reconstruction: `lens_nz_file`, `lens_ntomo`, `source_nz_file`,
        `source_ntomo`, `photoz_histogram_akima`, `photoz_histogram_akima_factor`, `photoz_interpolation_type`,
        `photoz_zmid_convention`, and `m_lim` (the source sample's limiting apparent magnitude, read only by the
        intrinsic alignments of `tracers.IA_redshift_evolution` 1; no default).
    layout : Section
        What is measured: `probes` ("3x2pt"), `space` ("real" or "fourier"), `n_theta`, `theta_min_arcmin`,
        `theta_max_arcmin` (real space), `angular_bins` ("averages", the default: each correlation averaged over its
        bin, as CosmoLike has it; or "centers": at the bin's area-weighted mean angle), `sky` ("curved", the default:
        full-sky sums over Wigner's functions; or "flat": Bessel functions of (l + 1/2) theta),
        `n_cl`, `l_min`, `l_max`, `l_max_shear` (Fourier space: the band powers),
        `fourier_bands` ("averages", the default: the (2l + 1)-weighted average of each band's spectra over its
        integer multipoles, as the covariance's band operator has them; or "centers": each band's spectra at its
        log-centered multipole, as CosmoLike's Fourier vector and DC1's data have them, which the comparisons with
        the C, the reproduction of DC1, and a Fourier `.dataset` (`from_dataset`) use), `ggl_exclude` (lens-source
        pairs left out).
    cosmology : Section
        `linear` (the run mode of P_delta: True for linear, False for Halofit's table).
    tracers : Section
        The tracers' models: `IA_model` (0 NLA, 1 TATT), `IA_redshift_evolution`, `IA_code`, `bias_model`
        (six codes, [b1, b2, bs2, b3, bmag, bK]), `include_HOD_GX`, `include_halo_IA`, `include_RSD_GG` (1, the
        default: the linear redshift-space distortions in galaxy clustering, Limber and non-Limber, as CosmoLike's
        fixed `include_RSD_GG` of cosmolike/cosmo2D.c; 0 leaves them out), `param_prefix` (the
        prefix of the nuisance parameters' names, "roman_"), `lens_photoz_param` (the parameter of the lens
        photo-z shifts: "DZ_S", the sources', as the challenge's yaml ties them), `luminosity_function` (the
        luminosity functions of `IA_redshift_evolution` 1, "GAMA" or "DEEP2"; no default, ignored by the other
        redshift dependences).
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
    from_dataset : A configuration from a `.dataset` file (the converter of the design page).

    Methods
    -------
    to_dict : The configuration as a nested dictionary, defaults included.
    is_dc1 : Whether the configuration reproduces the June 2025 code (`accuracy.cosmolike_version` "dc1").

    """

    DEFAULTS = {
        "accuracy": {"accuracy_boost": 1.0, "integration_accuracy": 0, "lmax": 100000,
                     "fpt_internal_boost": 1.0, "nonlimber_boost": 1.0, "halo_ia_lmax": 6, "cosmolike_version": None,
                     "source_edge": "shifted", "nonlimber_magnification": "lens_range",
                     "nonlimber_tolerance": None},
        "survey": {"lens_nz_file": "", "lens_ntomo": 0, "source_nz_file": "", "source_ntomo": 0,
                   "photoz_histogram_akima": 0, "photoz_histogram_akima_factor": 3,
                   "photoz_interpolation_type": 0, "photoz_zmid_convention": 0, "m_lim": None},
        "layout": {"probes": "3x2pt", "space": "real", "n_theta": 15, "theta_min_arcmin": 2.5,
                   "theta_max_arcmin": 250.0, "angular_bins": "averages", "sky": "curved",
                   "n_cl": 15, "l_min": 30, "l_max": 4000, "l_max_shear": 4000, "fourier_bands": "averages",
                   "ggl_exclude": [[6, 0], [7, 0], [7, 1]]},
        "cosmology": {"linear": False},
        "tracers": {"IA_model": 0, "IA_redshift_evolution": 3, "IA_code": 0, "bias_model": [0, 0, 0, 1, 0, 0],
                    "include_HOD_GX": 0, "include_halo_IA": 0, "include_RSD_GG": 1, "param_prefix": "roman_",
                    "lens_photoz_param": "DZ_S", "luminosity_function": None},
        "twopoint": {"adopt_limber_gs": 0, "adopt_limber_gg": 0},
        "likelihood": {"data_file": "", "cov_file": "", "mask_file": "", "use_baryon_pca": False,
                       "baryon_pca_file": ""},
    }  # Roman's real-space choices for DC1 (combo_3x2pt.yaml, EXAMPLE_MCMC.yaml).

    def __init__(self) -> None:
        from pycosmolike.support import settings
        for name, defaults in self.DEFAULTS.items():
            setattr(self, name, Section(name, defaults))
        self.accuracy.cosmolike_version = settings.cosmolike_version  # Fixed here, read once by the model.

    def is_dc1(self) -> bool:
        """Whether the configuration reproduces the June 2025 code (`accuracy.cosmolike_version` "dc1")."""
        from pycosmolike.support import settings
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
        try:
            import yaml  # PyYAML, needed only here.
        except ImportError as e:
            raise ImportError("Config.from_yaml and Config.roman_real need PyYAML: pip install 'pycosmolike[yaml]' "
                              "(or [forecast], with CAMB)") from e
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
        """A configuration from a `.dataset` file (key = value lines), with the defaults for the rest. A `.dataset` in
        Fourier space (the challenge's) takes the bands' centers (`layout.fourier_bands`), as its data were made;
        its lens-source pairs left out (`layout.ggl_exclude`), which the format does not hold, differ from one
        dataset to another and are given in `sections`.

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
            # At the bands' centers, as the Fourier challenge's data were made (docs/checks/fourier-space.md); the
            # layout's default, the averages, holds everywhere else.
            layout = {"space": "fourier", "n_cl": int(d["n_cl"]), "l_min": int(float(d["l_min"])),
                      "l_max": int(float(d["l_max"])), "l_max_shear": int(float(d["l_max_shear"])),
                      "fourier_bands": "centers"}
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
        The translation's setters keep the first call's values as baselines; a configuration is applied once, so the
        baselines are the class constants above, which give the same values. The FAST-PT internal grid is
        `fpt_internal_boost` times the accuracy boost, as the likelihood's order of calls gives.

        """
        import math
        from pycosmolike._translated.cosmolike import structs
        a = self.accuracy
        b = float(a.accuracy_boost)
        if not b > 0:
            raise ValueError(f"accuracy.accuracy_boost: {b} (expected > 0)")
        if not float(a.fpt_internal_boost) > 0:
            raise ValueError(f"accuracy.fpt_internal_boost: {a.fpt_internal_boost} (expected > 0)")
        if not float(a.nonlimber_boost) > 0:
            raise ValueError(f"accuracy.nonlimber_boost: {a.nonlimber_boost} (expected > 0)")
        if a.halo_ia_lmax not in (2, 4, 6):
            raise ValueError(f"accuracy.halo_ia_lmax: {a.halo_ia_lmax} (expected 2, 4, or 6)")
        from pycosmolike.support import settings
        settings.check_source_edge(a.source_edge)
        if a.nonlimber_magnification not in ("lens_range", "nz_range"):
            raise ValueError(f"accuracy.nonlimber_magnification: {a.nonlimber_magnification!r} (expected 'lens_range' "
                             "or 'nz_range')")
        if a.nonlimber_tolerance is not None and not float(a.nonlimber_tolerance) >= 0:
            raise ValueError(f"accuracy.nonlimber_tolerance: {a.nonlimber_tolerance} (expected None, or >= 0)")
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
            "halo_ia_lmax": int(a.halo_ia_lmax),
            "FPT_internal_accuracy_boost": float(a.fpt_internal_boost)*b,
            "FPTboost": int(b - 1.0) if b > 1 else 0,
            "high_def_integration": int(a.integration_accuracy),
        }

    def apply_accuracy(self) -> None:
        """Write the accuracy section into the translation's globals (`Ntable`, with a new cache key).

        Explained in: pycosmolike/config.py#Config.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::init_fpt_internal_boost,
        cosmolike/generic_interface.cpp#cosmolike_interface::init_nonlimber_accuracy_boost,
        cosmolike/generic_interface.cpp#cosmolike_interface::init_ntable_lmax,
        cosmolike/generic_interface.cpp#cosmolike_interface::init_ntable_halo_ia_lmax,
        cosmolike/generic_interface.cpp#cosmolike_interface::init_accuracy_boost.
        """
        from pycosmolike._translated.cosmolike import structs
        values = self.ntable()
        for key, value in values.items():
            if isinstance(key, tuple):
                getattr(structs.Ntable, key[0])[key[1]] = value
            else:
                setattr(structs.Ntable, key, value)
        structs.Ntable.random = RandomNumber.get_instance().get()
        self._apply_boost_baselines()

    def _apply_boost_baselines(self) -> None:
        """The first-call baselines the translation's `init_accuracy_boost` and `init_nonlimber_accuracy_boost` keep, so
        that a later call of the translation's (the covariance layer reapplies the boost) scales the same baselines as
        the C would."""
        from pycosmolike._translated.cosmolike import generic_interface as gi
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
