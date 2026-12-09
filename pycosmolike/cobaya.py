"""The Cobaya adapter: a Cobaya likelihood over `Model` and `Likelihood`.

Classes
-------
CobayaTables : A provider of the cosmology's tables from Cobaya's theory code (CAMB through Cobaya).
CosmolikeLikelihood : The Cobaya likelihood: the model moved to each point, its data vector, and chi^2.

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
from pycosmolike.cosmology import Provider
from pycosmolike.likelihood import Likelihood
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
        there, and chi(z) in Mpc/h. Corresponds to: cocoa_roman_real's `set_cosmo_related` (CAMB without the
        emulators)."""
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
        if self.baryon_suppression:  # Before the neutrinos' inputs, as in cocoa_roman_real.
            missing = self.add_suppression(lnPNL, p.get_result("baryon_suppression"))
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
                **({"IA_PS": p.get_IA_PS(), "bias_PS": p.get_bias_PS()} if self.python_fastpt else {})}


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
    force : bool, default: False
        Recompute every product at every point (for timing).
    use_baryon_pca : bool, default: False
        Add the baryonic principal components of the configuration's `likelihood.baryon_pca_file` to the theory
        vector, with the amplitudes `<prefix>BARYON_Q1` to `Q4` (sets `likelihood.use_baryon_pca`).
    external_baryon_suppression : bool, default: False
        Multiply the nonlinear P(k, z) by S(k, z) = P_baryons/P_dark-matter-only from a theory block that provides
        `baryon_suppression` (with "camb" tables only); the baryonic principal components are then not added, as in
        cocoa_roman_real.

    """

    config: str = None
    cosmology_tables: str = "camb"
    kmax_boltzmann: float = 5.0
    force: bool = False
    use_baryon_pca: bool = False
    external_baryon_suppression: bool = False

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

    def get_requirements(self) -> dict:
        if self.cosmology_tables == "tables":
            return {"pycosmolike_tables": None}
        return self.cobaya_tables.requirements()

    def logp(self, **params_values) -> float:
        if self.cosmology_tables == "tables":
            tables = self.provider.get_result("pycosmolike_tables")
        else:
            self.cobaya_tables.provider = self.provider
            tables = self.cobaya_tables
        params = {k: v for k, v in params_values.items() if k != "_derived"}
        # Nothing unless another Model took the globals since (one active Model per process; README, The
        # classes).
        self.model.activate()
        self.model.update(params, tables, force=self.force)
        self.theory_vector = self.model.compute_data_vector(self.like.mask)
        if self.like.baryon_pcs is not None and not self.external_baryon_suppression:  # The principal components.
            Q = self.like.baryon_amplitudes(params, self.model.cfg.tracers.param_prefix)
            self.theory_vector = self.like.add_baryon_pcs(self.theory_vector, Q)
        return -0.5*self.like.chi2(self.theory_vector)
