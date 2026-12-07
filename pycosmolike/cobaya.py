"""The Cobaya adapter: a Cobaya likelihood over `Model` and `Likelihood`.

Classes
-------
CobayaTables : A provider of the cosmology's tables from Cobaya's theory code (CAMB through Cobaya).
CosmolikeLikelihood : The Cobaya likelihood: the model moved to each point, its data vector, and chi^2.

Notes
-----
Cobaya is an optional dependency (it is not in pycosmolike's tested environment); the module imports it when it is
loaded. The likelihood takes its configuration from a YAML file of pycosmolike (`configs/roman_real.yaml` is the
model) or from today's `.dataset` file, and the cosmology's tables from one of two sources:

- "camb" (the default): Cobaya's theory code, through the requirements and the grids of cocoa_roman_real's
  likelihood at accuracy boost 1 (`_cosmolike_prototype_base.py`: `initialize`, `get_requirements`,
  `set_cosmo_related`), as pycosmolike's `tests/camb_inputs.py` builds them from CAMB directly;
- "tables": a theory component that provides `pycosmolike_tables`, the tables themselves (the keys of
  `cosmology.TablesProvider`), as the tests do with saved CAMB tables.

The nuisance parameters are the model's (`<prefix><name><bin>`, the yaml's `tracers.param_prefix`), declared as this
likelihood's input parameters in the run's `params` block; the log-likelihood is -chi^2/2.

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

    Methods
    -------
    requirements : What the tables need from the theory code.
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
        }

    def tables(self) -> dict:
        """The tables at the current point: ln P in (Mpc/h)^3 on log10 k in h/Mpc and `z_2D` (z fastest), G(z) =
        sqrt(P_lin(k_G, z)/P_lin(k_G, 0)) (1 + z) on the distances' grid up to the last node of `z_2D`, normalized
        there, and chi(z) in Mpc/h. Replaces: cocoa_roman_real's `set_cosmo_related` (CAMB without the emulators)."""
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
        lnPL_cb = interp("delta_nonu", False).logP(self.z_2D, k).flatten(order="F") + np.log(h**3)
        zg = self.z_1D[self.z_1D <= self.z_2D[-1]]
        gk = self.GROWTH_K
        G = np.sqrt(PKL.P(zg, gk, grid=False)/PKL.P(0, gk))*(1 + zg)
        G /= np.sqrt(PKL.P(self.z_2D[-1], gk)/PKL.P(0, gk))*(1 + self.z_2D[-1])
        return {"omegam": p.get_param("omegam"), "omegab": p.get_param("omegab"), "omegan2": p.get_param("omnuh2"),
                "H0": p.get_param("H0"), "log10k_2D": self.log10k - np.log10(h), "z_2D": self.z_2D,
                "lnP_linear": lnPL, "lnP_linear_cb": lnPL_cb, "lnP_nonlinear": lnPNL, "G": G, "z_G": zg,
                "z_1D": self.z_1D, "chi": p.get_comoving_radial_distance(self.z_1D)*h}


class CosmolikeLikelihood(_CobayaLikelihood):
    """pycosmolike's likelihood in Cobaya.

    Options (the likelihood's block of a Cobaya run)
    -------------------------------------------------
    config : str
        A pycosmolike YAML configuration, or a `.dataset` file (today's format; its folder holds its files).
    cosmology_tables : str, default: "camb"
        "camb" (Cobaya's theory code, `CobayaTables`) or "tables" (a theory component providing
        `pycosmolike_tables`).
    kmax_boltzmann : float, default: 5.0
        The theory code's k_max in 1/Mpc (the data challenge's, as pycosmolike's `tests/camb_inputs.py`).
    force : bool, default: False
        Recompute every product at every point (for timing).

    """

    config: str = None
    cosmology_tables: str = "camb"
    kmax_boltzmann: float = 5.0
    force: bool = False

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
        self.model = Model.from_config(self.cfg)
        self.like = Likelihood.from_config(self.cfg, self.model.layout)
        self.like.apply()
        self.cobaya_tables = CobayaTables(self.kmax_boltzmann) if self.cosmology_tables == "camb" else None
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
        # object-oriented package).
        self.model.activate()
        self.model.update(params, tables, force=self.force)
        self.theory_vector = self.model.compute_data_vector(self.like.mask)
        return -0.5*self.like.chi2(self.theory_vector)
