"""The model: the survey, the cosmology, and the tracers at one point of the parameter space.

Classes
-------
Model : One point: `Model.from_config(cfg)` once per run, then `model.update(params, tables)` per point.

Notes
-----
While the families run on the translation (`pycosmolike._translated`), they share CosmoLike's global
structures, so only one `Model` is active in a process at a time: `from_config` resets the globals
(`initial_setup`) and every family then writes its state into them, in the order of the likelihood's
`initialize` (cocoa_roman_real's `likelihood/_cosmolike_prototype_base.py`), which the translation's caches depend on.
The rule is enforced (`pycosmolike.support.ownership`): once another `Model` is set up, or a covariance is made without
a model, `update` and `compute_data_vector` of the earlier model raise `RuntimeError`; `activate` sets it up again and
moves it back to its last point. With `pycosmolike.support.state.set_mode("swap")` (an option), each model set up
afterwards keeps its own copy of the translation's module-level state, and `activate` installs it instead: Several
models then alternate in one process at 0.006 s a switch, each keeping its caches (`support/state.py`). The
configuration's `accuracy.cosmolike_version` is written into `pycosmolike.support.settings` at the setup (the
translation reads it there), and the model raises if the package's setting is changed after it.

"""

import warnings

import numpy as np

from pycosmolike.support import ownership, settings, state
from pycosmolike.config import Config
from pycosmolike.cosmology import Cosmology, Provider, TablesProvider, gravity
from pycosmolike.datavector import DataVector
from pycosmolike.halo import HaloModel
from pycosmolike.layout import Layout
from pycosmolike.survey import Survey
from pycosmolike.tracers import GalaxyDensity, Shear
from pycosmolike.twopoint import TwoPoint


state.init()  # The translation's module-level values at import, before any setup (for the "swap" mode).


class _Read(dict):
    """A point's parameters that notes which of them were read."""

    def __init__(self, params: dict) -> None:
        super().__init__(params)
        self.names = set()

    def get(self, name: str, default: object = None) -> object:
        self.names.add(name)
        return super().get(name, default)

    def __getitem__(self, name: str) -> object:
        self.names.add(name)
        return super().__getitem__(name)


class Model:
    """One point of the survey and the cosmology.

    Attributes
    ----------
    cfg : Config
        The run's settings.
    layout : Layout
        What is measured, and its order.
    survey : Survey
        The footprint and the samples, fixed for a run.
    cosmology : Cosmology
        The parameters and the provider's tables at the current point.
    halo : HaloModel
        The halo model's choices (not read by the DC1 data vectors).
    sources : Shear
        The shear of the source sample.
    lenses : GalaxyDensity
        The density of the lens sample.
    tracers : list of Tracer
        `[sources, lenses]`.
    two_point : TwoPoint
        The two-point functions of the fields.

    Class Methods
    -------------
    from_config : Build the model's fixed part from a configuration.

    Methods
    -------
    update : Move the model to a new point (the provider's tables and the parameters).
    compute_data_vector : The theory vector in the layout's order.
    is_active : Whether this model set up CosmoLike's global structures last.
    activate : Set the model up again, and move it back to its last point, if another took the globals.

    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.layout = Layout(cfg)
        self.survey = Survey(cfg)
        self.cosmology = Cosmology(cfg)
        self.halo = HaloModel(cfg)
        self.sources = Shear(cfg, self.survey.sources)
        self.lenses = GalaxyDensity(cfg, self.survey.lenses, self.survey.sources)
        self.tracers = [self.sources, self.lenses]
        self.two_point = TwoPoint(cfg)
        self._check_options()
        self._token = None  # This model's claim on the globals (`ownership`), taken by `_setup`.
        self._last = None  # (params, provider) of the last `update`, for `activate`.
        self.other_params = set()  # Names with the tracers' prefix that others read (`_warn_unread`).
        self._idle = set()  # The alignment amplitudes already warned of.
        self._state = None  # In the "swap" mode, this model's copy of the translation's state (`support/state.py`).

    def _check_options(self) -> None:
        """Refuse, with a `ValueError` and CosmoLike's reason, the combinations of options its two-point engines stop
        on: the HOD's spectra (`tracers.include_HOD_GX` 1) in galaxy-galaxy lensing or clustering outside Limber, and
        with TATT alignments in galaxy-galaxy lensing.

        Explained in: pycosmolike/model.py#Model.
        Corresponds to: cosmolike/cosmo2D.c#C_gs_tomo_limber_work, cosmolike/cosmo2D.c#C_gg_tomo_limber_work (their
        checks of the HOD).
        """
        from pycosmolike._translated.cosmolike import IA
        if self.lenses.include_HOD_GX != 1:
            return
        flags = self.layout.flags
        if flags["gs"] and self.two_point.adopt_limber_gs != 1:
            raise ValueError("tracers.include_HOD_GX 1 with twopoint.adopt_limber_gs 0: HOD C_l^gs is Limber-only "
                             "(set adopt_limber_gs = 1)")
        if flags["gg"] and self.two_point.adopt_limber_gg != 1:
            raise ValueError("tracers.include_HOD_GX 1 with twopoint.adopt_limber_gg 0: HOD C_l^gg is Limber-only "
                             "(set adopt_limber_gg = 1)")
        if flags["gs"] and self.sources.IA_model == IA.IA_MODEL_TATT:
            raise ValueError("tracers.include_HOD_GX 1 with tracers.IA_model 1 (TATT): TATT with HOD has no "
                             "tree-level density leg (HOD C_l^gs supports NLA only)")

    @classmethod
    def from_config(cls, cfg: Config) -> "Model":
        """Build the model and write its fixed part into the translation's globals (the setup, once per run)."""
        model = cls(cfg)
        model._setup()
        return model

    def _setup(self) -> None:
        """The setup, in the order of the likelihood's `initialize` (the translation's caches depend on it)."""
        from pycosmolike._translated.lib import log
        from pycosmolike._translated.cosmolike import generic_interface as gi
        from pycosmolike._translated.cosmolike import cosmo3D
        cfg = self.cfg
        # "swap": a state of its own, from the import-time values, installed before the setup; the default mode: a
        # fresh state kept by no one if a "swap" model's is installed, so that the setup leaves that one as it is.
        self._state = state.new_owner()
        self._token = ownership.claim()  # First: from here on, an earlier model's globals are gone.
        cosmo3D.pdelta_type = -1  # The run-mode latch of Pdelta, as in a new process (an earlier linear model set it).
        settings.set_cosmolike_version(cfg.accuracy.cosmolike_version)  # For the translation's readers.
        settings.set_source_edge(cfg.accuracy.source_edge)
        gi.initial_setup()
        self.halo.apply()
        self.layout.apply()
        log.spdlog_set_level(log.spdlog_level_info)
        self.survey.apply_reconstruction()
        self.two_point.apply_switches()
        self.lenses.apply_switches()
        self.sources.apply_switches()
        cfg.apply_accuracy()
        self.cosmology.apply_runmode()
        self.survey.apply()
        self.layout.set_pairs(self.survey)
        self.layout.apply_pairs()
        for tracer in self.tracers:
            tracer.apply_models()
        self.two_point.setup(self.layout, self.cosmology, self.sources, self.lenses)

    def update(self, params: dict, tables: "dict | Provider", force: bool = False) -> None:
        """Move the model to a new point.

        Parameters
        ----------
        params : dict
            The sampled parameters by name (the nuisance parameters `<prefix><name><bin>`, as in the yaml).
        tables : dict or Provider
            A provider, or its tables (CAMB's, in the likelihood's grids and units): `omegam`, `omegab`, `omegan2`,
            `H0`, `log10k_2D`, `z_2D`, `lnP_linear`, `lnP_linear_cb`, `lnP_nonlinear`, `G`, `z_G`, `z_1D`, `chi`;
            with `tracers.IA_code` 1, also `IA_PS` and `bias_PS` (Python FAST-PT's tables).
        force : bool, default: False
            Recompute every product even where the inputs did not change (for timing).

        A parameter beyond general relativity (`cosmology.gravity.PARAMETERS`) that the tables were not made with
        raises a ValueError.
        """
        self.require_active("update")
        self.lenses.check_params(params)  # Before anything is computed.
        provider = tables if isinstance(tables, Provider) else TablesProvider(tables)
        self._last = (dict(params), provider)
        self.cosmology.update(provider, force=force)
        gravity.check_tables(params, self.cosmology.last_tables)
        if self.sources.IA_code == 1:  # The one-loop tables from Python's FAST-PT, after the cosmology (its units).
            t = self.cosmology.last_tables
            if "IA_PS" not in t or "bias_PS" not in t:
                raise ValueError("Model.update: tracers.IA_code 1 needs the tables IA_PS and bias_PS")
            self.cosmology.one_loop.set_python_tables(t["IA_PS"], t["bias_PS"])
        read = _Read(params)
        self.sources.update(read, force=force)
        self.lenses.update(read, force=force)
        self._warn_unread(params, read.names)

    def _warn_unread(self, params: dict, read: set) -> None:
        """Warn, once per name, of parameters that carry the tracers' prefix and that nothing reads: misspelled, of a
        bin the survey does not have, or of a model that the configuration leaves off. `other_params` holds the names
        that others read (the baryonic amplitudes, a likelihood's templates). The same for alignment amplitudes that
        the alignment model in use ignores."""
        prefix = self.cfg.tracers.param_prefix
        if not prefix:
            return
        unread = [name for name in params if name.startswith(prefix) and name not in read
                  and name not in self.other_params and not name.startswith(f"{prefix}BARYON_Q")]
        if unread:
            self.other_params.update(unread)
            warnings.warn(f"Model.update: nothing reads {', '.join(sorted(unread))} (misspelled, a bin that the "
                          "survey does not have, or a model that the configuration leaves off)", stacklevel=3)
        idle = [name for name in self.sources.idle_amplitudes(params) if name not in self._idle]
        if idle:
            self._idle.update(idle)
            warnings.warn(f"Model.update: {', '.join(idle)} changes nothing under tracers.IA_model "
                          f"{self.sources.IA_model} and tracers.IA_redshift_evolution "
                          f"{self.sources.IA_redshift_evolution}", stacklevel=3)

    def compute_data_vector(self, mask: np.array = None) -> np.array:
        """The theory vector in the layout's order, zeros off the mask (every row computed without one)."""
        return DataVector(self, mask).compute()

    def is_active(self) -> bool:
        """Whether this model set up CosmoLike's global structures last (`pycosmolike.support.ownership`)."""
        return ownership.holds(self._token)

    def require_active(self, what: str) -> None:
        """Raise `RuntimeError` unless this model is the active one (one active `Model` per process;
        docs/status.md, Several models in one process)."""
        if self._token is None:
            raise RuntimeError(f"Model.{what}: the model is not set up (build it with Model.from_config)")
        if not ownership.holds(self._token):
            raise RuntimeError(f"Model.{what}: another Model (or a covariance made without one) set up CosmoLike's "
                               "global structures after this one, so this model's state is gone; call "
                               "model.activate() to set it up again (one active Model per process)")
        if settings.cosmolike_version != self.cfg.accuracy.cosmolike_version:
            raise RuntimeError(f"Model.{what}: pycosmolike.support.settings.cosmolike_version is "
                               f"{settings.cosmolike_version!r}, but this model was set up with "
                               f"{self.cfg.accuracy.cosmolike_version!r} (accuracy.cosmolike_version); the version "
                               "is fixed for a model, its caches are not keyed on it")
        if settings.source_edge != self.cfg.accuracy.source_edge:
            raise RuntimeError(f"Model.{what}: pycosmolike.support.settings.source_edge is {settings.source_edge!r}, "
                               f"but this model was set up with {self.cfg.accuracy.source_edge!r}")

    def activate(self) -> None:
        """Set the model up again and move it back to its last point (every product recomputed), if another model
        or a covariance took CosmoLike's global structures since; nothing if this model is still the active one. A
        model set up in the "swap" mode installs its own state instead, with its caches (`support/state.py`)."""
        if self._token is not None and ownership.holds(self._token):
            return
        if self._state is not None:  # "swap": this model's own state, with its caches; no setup again.
            state.install(self._state)
            self._token = ownership.claim()
            settings.set_cosmolike_version(self.cfg.accuracy.cosmolike_version)
            settings.set_source_edge(self.cfg.accuracy.source_edge)
            return
        self._setup()
        if self._last is not None:
            params, provider = self._last
            self.update(params, provider, force=True)
