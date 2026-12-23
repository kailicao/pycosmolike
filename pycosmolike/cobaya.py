"""The Cobaya adapter: a Cobaya likelihood over `Model` and `Likelihood`.

Classes
-------
CobayaTables : A provider of the cosmology's tables from Cobaya's theory code (CAMB through Cobaya).
CosmolikeLikelihood : The Cobaya likelihood: the model moved to each point, its data vector, and chi^2 (or, with
    `covariance: model`, chi^2 + ln det C with the covariance of the model at each point).

Notes
-----
Cobaya is an optional dependency (it is not in pycosmolike's tested environment); the module imports it when it is
loaded. The likelihood takes its configuration from a YAML file of pycosmolike (`configs/roman_real.yaml` is the
model) or from a `.dataset` file, and the cosmology's tables from one of two sources:

- "camb" (the default): Cobaya's theory code, through the requirements and the grids of cocoa_roman_real's
  likelihood at accuracy boost 1 (`_cosmolike_prototype_base.py`: `initialize`, `get_requirements`,
  `set_cosmo_related`). Cobaya hands the theory block's `extra_args` to CAMB in one `camb.set_params` call, as in
  the likelihood's own runs, so `k_per_logint` (20 in the data challenge's EXAMPLE_MCMC.yaml) takes effect.
  pycosmolike's `likelihood_tables` (`cosmology/camb_run.py`), like the Fisher paper's Provider
  (cpip-fisher-2025, `cocoa_dvcalc.py`), calls `set_matter_power` a second time without it, which resets CAMB's
  `Transfer.k_per_logint` to 0 (CAMB's default k spacing): Its tables are those of a run without `k_per_logint`.
  At the DC1 real-space ML point the two differ by Delta chi^2 = 0.0075 (`docs/checks/outside-dc1.md`); the parameter
  `omegam` should be a sampled input, as in EXAMPLE_MCMC.yaml, since `omegam` derived by CAMB (a run sampling
  `omch2`) differs from the input by about 5e-7 (the neutrino density's approximation in the yaml's `omegach2`),
  a further Delta chi^2 of about 1e-4;
- "tables": a theory component that provides `pycosmolike_tables`, the tables themselves (the keys of
  `cosmology.TablesProvider`), as the tests do with saved CAMB tables.

The nuisance parameters are the model's (`<prefix><name><bin>`, the yaml's `tracers.param_prefix`), declared as this
likelihood's input parameters in the run's `params` block; the log-likelihood is -chi^2/2. As in cocoa_roman_real,
the likelihood can add baryonic principal components to the theory vector (`use_baryon_pca`), take the one-loop tables
from Python's FAST-PT (`tracers.IA_code` 1), and multiply the nonlinear P(k, z) by a theory block's baryonic
suppression (`external_baryon_suppression`, with "camb" tables).

"""

import os

import numpy as np

from cobaya.likelihood import Likelihood as _CobayaLikelihood

from pycosmolike.config import Config
from pycosmolike.cosmology import Provider, gravity
from pycosmolike.forecast import SupportError
from pycosmolike.likelihood import Likelihood, VaryingCovarianceLikelihood
from pycosmolike.model import Model


class CobayaTables(Provider):
    """The cosmology's tables from Cobaya's theory code, in the likelihood's grids and units.

    Attributes
    ----------
    z_1D, z_2D, log10k : np.array
        The grids of the distances, of P(k, z), and of log10 k in 1/Mpc (cocoa_roman_real's `z_interp_1D`,
        `z_interp_2D`, `log10k_interp_2D` at accuracy boost 1).
    provider : object
        Cobaya's provider of the current point (set by the likelihood).
    python_fastpt, baryon_suppression : bool
        Whether the tables include Python FAST-PT's, and whether a theory block's S(k, z) multiplies the nonlinear P
        (both set by the likelihood).
    log : logging.Logger or None
        The likelihood's logger, for the suppression's warnings.

    Methods
    -------
    requirements : What the tables need from the theory code.
    add_suppression : Add ln S(k, z) to the nonlinear ln P.
    tables : The tables at the current point.

    """

    ACCURACY_BOOST = 1.0
    EXTRAP_KMIN = 1.0e-6  # The interpolators' extrapolation limits, in 1/Mpc (the upper one times the boost).
    EXTRAP_KMAX = 2.5e2
    GROWTH_K = 0.05  # The growth factor's wavenumber, in 1/Mpc.

    def __init__(self, kmax_boltzmann: float = 5.0) -> None:
        b = self.ACCURACY_BOOST
        self.kmax_boltzmann = float(kmax_boltzmann)
        tmp = int(1000 + 250*b)
        self.z_1D = np.concatenate((np.linspace(0.0, 3.0, max(100, int(0.80*tmp)), endpoint=False),
                                    np.linspace(3.0, 50.1, max(100, int(0.40*tmp)), endpoint=False),
                                    np.linspace(1070, 1100, max(50, int(0.10*tmp)))), axis=0)
        m = int(min(2**np.ceil(np.log2(max(1.0, b))), 16))
        self.z_2D = np.concatenate((np.linspace(0, 3.0, 105*m, endpoint=False), np.linspace(3.0, 49.99, 34*m + 1)),
                                   axis=0)
        # CAMB's transfer module takes at most 256 redshifts: P(k, z) is requested on the 140-node grid and read
        # on z_2D (the same at boost 1).
        self.z_camb = np.concatenate((np.linspace(0, 3.0, 105, endpoint=False), np.linspace(3.0, 49.99, 35)), axis=0)
        self.log10k = np.linspace(-4.99, 2.0, int(1250 + 250*b))
        self.provider = None
        self.python_fastpt = False
        self.baryon_suppression = False
        self.log = None

    def requirements(self) -> dict:
        """The theory code's products the tables are made of (cocoa_roman_real's `get_requirements` for CAMB): the
        nonlinear and linear P(k, z) of all matter and of cold matter and baryons up to kmax_boltzmann times the
        boost, chi(z) on `z_1D`, the parameters, and the CMB spectrum the likelihood asks for alongside."""
        return {
            "Pk_interpolator": {"z": self.z_camb, "k_max": self.kmax_boltzmann*self.ACCURACY_BOOST,
                                "nonlinear": (True, False),
                                "vars_pairs": [("delta_tot", "delta_tot"), ("delta_nonu", "delta_nonu")]},
            "comoving_radial_distance": {"z": self.z_1D},
            "Cl": {"tt": 0},
            "H0": None, "omegam": None, "omegab": None, "omnuh2": None,
            **({"IA_PS": None, "bias_PS": None} if self.python_fastpt else {}),
            **({"baryon_suppression": {"z": self.z_2D, "k": 10.0**self.log10k}} if self.baryon_suppression else {}),
        }

    def add_suppression(self, lnPNL: np.array, supp: dict) -> list:
        """Add ln S(k, z) to the flattened nonlinear ln P (z fastest), each redshift of `z_2D` that `supp` holds (a
        dict from z to S on the k grid, as the theory block returns it); the redshifts it lacks are returned, and
        left unsuppressed, as in cocoa_roman_real's `set_cosmo_related`.

        Explained in: pycosmolike/cobaya.py#CobayaTables.
        Corresponds to: roman_real/likelihood/_cosmolike_prototype_base.py#_cosmolike_prototype_base.set_cosmo_related
        (the suppression).
        """
        nz, missing = len(self.z_2D), []
        for i, z in enumerate(self.z_2D):
            if z in supp:
                lnPNL[i::nz] += np.log(supp[z])
            else:
                missing.append(z)
        return missing

    def tables(self) -> dict:
        """The tables at the current point: ln P in (Mpc/h)^3 on log10 k in h/Mpc and `z_2D` (z fastest), G(z) =
        sqrt(P_lin(k_G, z)/P_lin(k_G, 0)) (1 + z) on the distances' grid up to the last node of `z_2D`, normalized
        there, and chi(z) in Mpc/h.
        Explained in: pycosmolike/cobaya.py#CobayaTables.
        Corresponds to: roman_real/likelihood/_cosmolike_prototype_base.py#_cosmolike_prototype_base.set_cosmo_related
        (CAMB without the emulators).
        """
        p = self.provider
        h = p.get_param("H0")/100.0
        k = 10.0**self.log10k
        extrap = self.EXTRAP_KMAX*self.ACCURACY_BOOST

        def interp(var: str, nonlinear: bool) -> "object":
            return p.get_Pk_interpolator((var, var), nonlinear=nonlinear, extrap_kmin=self.EXTRAP_KMIN,
                                         extrap_kmax=extrap)

        PKL = interp("delta_tot", False)
        lnPL = PKL.logP(self.z_2D, k).flatten(order="F") + np.log(h**3)
        lnPNL = interp("delta_tot", True).logP(self.z_2D, k).flatten(order="F") + np.log(h**3)
        feedback = {}
        if self.baryon_suppression:  # Before the neutrinos' inputs, as in cocoa_roman_real.
            before = lnPNL.copy()
            missing = self.add_suppression(lnPNL, p.get_result("baryon_suppression"))
            # For the covariance's choice `feedback` (`pycosmolike.forecast.MODEL_CHOICES`).
            feedback = {"feedback": {"log10k": self.log10k - np.log10(h), "z": self.z_2D,
                                     "lnS": (lnPNL - before).reshape(len(self.log10k), len(self.z_2D))}}
            if missing and self.log is not None:
                self.log.warning("baryon_suppression has no S(k) at %d redshifts of z_2D (first z=%.3f); those are "
                                 "not suppressed", len(missing), missing[0])
        lnPL_cb = interp("delta_nonu", False).logP(self.z_2D, k).flatten(order="F") + np.log(h**3)
        zg = self.z_1D[self.z_1D <= self.z_2D[-1]]
        gk = self.GROWTH_K
        G = np.sqrt(PKL.P(zg, gk, grid=False)/PKL.P(0, gk))*(1 + zg)
        G /= np.sqrt(PKL.P(self.z_2D[-1], gk)/PKL.P(0, gk))*(1 + self.z_2D[-1])
        return {"omegam": p.get_param("omegam"), "omegab": p.get_param("omegab"), "omegan2": p.get_param("omnuh2"),
                "H0": p.get_param("H0"), "log10k_2D": self.log10k - np.log10(h), "z_2D": self.z_2D,
                "lnP_linear": lnPL, "lnP_linear_cb": lnPL_cb, "lnP_nonlinear": lnPNL, "G": G, "z_G": zg,
                "z_1D": self.z_1D, "chi": p.get_comoving_radial_distance(self.z_1D)*h,
                **feedback, **({"IA_PS": p.get_IA_PS(), "bias_PS": p.get_bias_PS()} if self.python_fastpt else {})}


class CosmolikeLikelihood(_CobayaLikelihood):
    """pycosmolike's likelihood in Cobaya.

    Options (the likelihood's block of a Cobaya run)
    -------------------------------------------------
    config : str
        A pycosmolike YAML configuration, or a `.dataset` file (CosmoLike's format; its folder holds its files).
    cosmology_tables : str, default: "camb"
        "camb" (Cobaya's theory code, `CobayaTables`) or "tables" (a theory component providing
        `pycosmolike_tables`).
    kmax_boltzmann : float, default: 5.0
        The theory code's k_max in 1/Mpc (the data challenge's EXAMPLE_MCMC.yaml; cocoa_roman_real's likelihood
        yaml files set 7.5).
    ggl_exclude : list, default: None
        The lens-source pairs of galaxy-galaxy lensing left out, as (lens bin, source bin) counted from 0
        (`layout.ggl_exclude`), as the challenge's EXAMPLE_MCMC.yaml gives them; by default the configuration's.
        A `.dataset` does not hold them: The challenge's Fourier data leave out [[7, 0], [7, 1]], and its real-space
        data [[6, 0], [7, 0], [7, 1]] (the default).
    force : bool, default: False
        Recompute every product at every point (for timing).
    use_baryon_pca : bool, default: False
        Add the baryonic principal components of the configuration's `likelihood.baryon_pca_file` to the theory
        vector, with the amplitudes `<prefix>BARYON_Q1` to `Q4` (sets `likelihood.use_baryon_pca`).
    external_baryon_suppression : bool, default: False
        Multiply the nonlinear P(k, z) by S(k, z) = P_baryons/P_dark-matter-only from a theory block that provides
        `baryon_suppression` (with "camb" tables only); the baryonic principal components are then not added, as in
        cocoa_roman_real.
    covariance : str, default: "fixed"
        "fixed": the dataset's covariance file; "model": the covariance of the data vector's model at each point
        (`pycosmolike.forecast.covariance_from_model`, then `covariance_at`, on the point's tables), with the
        log-likelihood -(chi^2 + ln det C)/2 (`VaryingCovarianceLikelihood`). A covariance costs about 20 s at low
        accuracy and 200 s at full on one thread; massive neutrinos need `covariance_choices`' {"neutrinos": "cb"}.
    covariance_low : bool or "middle", default: False
        With "model", the covariance's coarse accuracy (`forecast.LOW_ACCURACY`), or the one between it and full
        accuracy (`forecast.MIDDLE_ACCURACY`).
    covariance_nodes : dict or bool, default: None
        With "model", the covariance's Gaussian sums on nodes (`VaryingCovarianceLikelihood.from_model`'s
        `gaussian_nodes`: a dict, or True for its default nodes); by default the exact sums.
    covariance_choices : dict, default: None
        With "model", `covariance_from_model`'s `choices`, such as {"neutrinos": "cb"} for massive neutrinos, or
        {"feedback": "suppress"} with `external_baryon_suppression`. A photo-z shift that moves a bin's galaxies to
        z = 0 (DC1's first source bin below about -0.005, 1.8 of the challenge's prior widths) is refused as the C
        refuses it, and Cobaya gives such a point zero likelihood, which cuts the prior: The log then holds a warning,
        and {"nz_at_zero": "keep"} computes the point.
    covariance_held_at : dict, default: None
        With the choice {"super_sample": "response_held"}, which needs it: the point (cosmology and nuisance
        parameters, as `Model.update` takes them) whose responses are held, computed at the start with CAMB, so that
        every chain samples the same posterior.
    covariance_survey : dict, default: None
        With "model", the survey's area, densities, and shape noise (`covariance_from_model`'s `survey`, all four
        keys); by default DC1's.
    joint_file : str, default: None
        A file of `pycosmolike.joint.JointLikelihood.save`: its data and fixed covariance in place of the
        configuration's, on the 3x2pt entries and, where the file has them, CMB lensing's band powers after them, and
        its systematics templates, whose amplitudes are marginalized, or are parameters `<prefix><name>` of this
        likelihood's block. With `covariance: fixed` only.
    gravity : dict, default: None
        Growth and light's deflection beyond general relativity (`cosmology.gravity.GravityProvider`): its options
        `nonlinear` and `evolution`, and `dark_energy`, the names among w and wa that the theory code has in this run
        (none by default: a cosmological constant); {} takes every default. The parameters (`mu0`, `sigma0`,
        `growth_index`, ...) are declared in this likelihood's block.

    """

    config: str = None
    cosmology_tables: str = "camb"
    kmax_boltzmann: float = 5.0
    force: bool = False
    ggl_exclude: list = None
    use_baryon_pca: bool = False
    external_baryon_suppression: bool = False
    covariance: str = "fixed"
    covariance_low: "bool | str" = False
    covariance_nodes: "dict | bool" = None
    covariance_choices: dict = None
    covariance_held_at: dict = None
    covariance_survey: dict = None
    joint_file: str = None
    gravity: dict = None

    def initialize(self) -> None:
        if not self.config:
            raise ValueError("CosmolikeLikelihood: no config (a pycosmolike yaml or a .dataset file)")
        if self.cosmology_tables not in ("camb", "tables"):
            raise ValueError(f"CosmolikeLikelihood.cosmology_tables: {self.cosmology_tables!r} (camb or tables)")
        path = os.path.abspath(self.config)
        if path.endswith(".dataset"):
            self.cfg = Config.from_dataset(os.path.dirname(path), os.path.basename(path))
        else:
            self.cfg = Config.from_yaml(path)
        if self.ggl_exclude is not None:
            self.cfg.layout.update({"ggl_exclude": [[int(i), int(j)] for i, j in self.ggl_exclude]})
        if self.use_baryon_pca:
            self.cfg.likelihood.update({"use_baryon_pca": True})
        self.model = Model.from_config(self.cfg)
        self.like = Likelihood.from_config(self.cfg, self.model.layout)
        self.like.apply()
        self.cobaya_tables = CobayaTables(self.kmax_boltzmann) if self.cosmology_tables == "camb" else None
        if self.external_baryon_suppression and self.cobaya_tables is None:
            raise ValueError("CosmolikeLikelihood.external_baryon_suppression needs cosmology_tables: camb")
        if self.cobaya_tables is not None:
            self.cobaya_tables.python_fastpt = self.model.sources.IA_code == 1
            self.cobaya_tables.baryon_suppression = bool(self.external_baryon_suppression)
            self.cobaya_tables.log = self.log
        self.theory_vector = None
        if self.covariance not in ("fixed", "model"):
            raise ValueError(f"CosmolikeLikelihood.covariance: {self.covariance!r} (fixed or model)")
        self.varying = None
        if self.covariance_nodes and self.covariance != "model":
            raise ValueError("CosmolikeLikelihood.covariance_nodes needs covariance: model")
        if self.covariance_choices and self.covariance != "model":
            raise ValueError("CosmolikeLikelihood.covariance_choices needs covariance: model")
        if self.covariance_survey and self.covariance != "model":
            raise ValueError("CosmolikeLikelihood.covariance_survey needs covariance: model")
        held = (self.covariance_choices or {}).get("super_sample") == "response_held"
        if held != bool(self.covariance_held_at):
            raise ValueError("CosmolikeLikelihood.covariance_held_at goes with covariance_choices {super_sample: "
                             "response_held}, and is needed there: Otherwise the responses would be those of the "
                             "chain's first point")
        self.joint = None
        if self.joint_file:
            if self.covariance != "fixed":
                raise ValueError("CosmolikeLikelihood.joint_file has a fixed covariance: not with covariance: model")
            from pycosmolike.joint import JointLikelihood
            self.joint = JointLikelihood.load(self.joint_file)
            if self.joint.templates is not None and not self.joint.marginalize:
                prefix = self.model.cfg.tracers.param_prefix
                self.model.other_params.update(prefix + name for name in self.joint.templates.names)
        if self.gravity is not None and set(self.gravity) - {"nonlinear", "evolution", "dark_energy"}:
            raise ValueError(f"CosmolikeLikelihood.gravity: {sorted(self.gravity)} (nonlinear, evolution, or "
                             "dark_energy)")
        self.gravity_last = None  # The last point, the tables before, and after.
        self.refused_points = 0
        if self.covariance == "model":
            self.varying = VaryingCovarianceLikelihood.from_model(self.like.data, self.model, self.like.mask,
                                                                  low=self.covariance_low,
                                                                  gaussian_nodes=self.covariance_nodes or None,
                                                                  choices=self.covariance_choices or None,
                                                                  survey=self.covariance_survey or None)
            if held:
                from pycosmolike.cosmology.camb_run import likelihood_tables
                space, point = self.cfg.layout.space, dict(self.covariance_held_at)
                tables = likelihood_tables(point, kmax=5.0 if space == "real" else 20.0, space=space)
                self.model.activate()
                self.model.update(point, tables)
                self.varying.update((point, tables))

    def initialize_with_params(self) -> None:
        """Cobaya's hook, once the parameters are assigned: a gravity parameter that nothing would read is refused."""
        super().initialize_with_params()
        lost = [name for name in gravity.PARAMETERS if name in self.input_params]
        if lost and self.gravity is None:
            raise ValueError(f"CosmolikeLikelihood: {lost} are read only with the option gravity ({{}} for its "
                             "defaults)")

    def initialize_with_provider(self, provider: "object") -> None:
        """Cobaya's hook, once the theory code is there: with `gravity`, w and wa are to be named in `dark_energy`
        where the run has them, or the growth would keep a cosmological constant."""
        super().initialize_with_provider(provider)
        if self.gravity is None:
            return
        parameters = provider.model.parameterization
        constant = parameters.constant_params()
        named = self.gravity.get("dark_energy") or ()
        lost = [name for name, plain in (("w", -1.0), ("wa", 0.0)) if name not in named
                and (name in parameters.sampled_params() or constant.get(name, plain) != plain)]
        if lost:
            raise ValueError(f"CosmolikeLikelihood.gravity: the run has {lost}: name them in gravity's dark_energy")

    @property
    def model_covariance(self):
        """The covariance of the model (with "model"), made at the first point; None before it."""
        return None if self.varying is None else self.varying.model_covariance.get("cov")

    def get_requirements(self) -> dict:
        background = {name: None for name in (self.gravity or {}).get("dark_energy", ())}
        if self.cosmology_tables == "tables":
            return {"pycosmolike_tables": None, **background}
        return {**self.cobaya_tables.requirements(), **background}

    def _with_gravity(self, tables: "dict | Provider", params: dict) -> dict:
        """The tables with the option `gravity`; those of the last point where only nuisance parameters moved."""
        options = dict(self.gravity)
        point = {name: self.provider.get_param(name) for name in options.pop("dark_energy", ())}
        point.update({name: params[name] for name in gravity.PARAMETERS if name in params})
        base = tables if isinstance(tables, dict) else tables.tables()
        if self.gravity_last is not None:
            last_point, last_base, changed = self.gravity_last
            if last_point == point and all(np.array_equal(base[name], last_base[name]) for name in base
                                           if name != "feedback"):
                return changed
        self.gravity_last = (point, base, gravity.GravityProvider(base, point, **options).tables())
        return self.gravity_last[2]

    def logp(self, **params_values) -> float:
        if self.cosmology_tables == "tables":
            tables = self.provider.get_result("pycosmolike_tables")
        else:
            self.cobaya_tables.provider = self.provider
            tables = self.cobaya_tables
        params = {k: v for k, v in params_values.items() if k != "_derived"}
        if self.gravity is not None:
            tables = self._with_gravity(tables, params)
        if self.varying is not None:  # The covariance first: its model takes CosmoLike's globals.
            self.model.activate()
            self.model.update(params, tables, force=self.force)
            try:
                self.varying.update((params, tables if isinstance(tables, dict) else tables.tables()))
            except SupportError as error:
                # Cobaya takes an exception as zero likelihood, without a message unless it stops at errors: said here,
                # since it cuts the prior.
                self.refused_points += 1
                if self.refused_points == 1 or self.refused_points % 100 == 0:
                    self.log.warning("%d points given zero likelihood because the covariance refuses them, which cuts "
                                     "the prior (covariance_choices nz_at_zero: keep computes them); the last: %s",
                                     self.refused_points, error)
                raise
        # Nothing unless another Model took the globals since (one active Model per process;
        # docs/status.md, Several models in one process).
        self.model.activate()
        self.model.update(params, tables, force=self.force)
        if self.joint is not None:
            self.theory_vector = self.joint.theory(self.model)
        else:
            self.theory_vector = self.model.compute_data_vector(self.like.mask)
        if self.like.baryon_pcs is not None and not self.external_baryon_suppression:  # The principal components.
            Q = self.like.baryon_amplitudes(params, self.model.cfg.tracers.param_prefix)
            n = self.model.layout.ndata
            self.theory_vector = np.concatenate((self.like.add_baryon_pcs(self.theory_vector[:n], Q),
                                                 self.theory_vector[n:]))
        if self.joint is not None:
            return self.joint.loglike(self.theory_vector, params, self.model.cfg.tracers.param_prefix)
        if self.varying is not None:
            return self.varying.loglike(self.theory_vector)
        return -0.5*self.like.chi2(self.theory_vector)
