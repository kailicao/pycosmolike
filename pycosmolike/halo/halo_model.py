"""The halo model: the mass function, the halo bias, the concentration, and the NFW profile.

Classes
-------
HaloModel : The halo model's choices and its demographics, at the model's cosmology.

Notes
-----
The halo model serves the HOD spectra and the halo-model alignments of the tracers, the super-sample response, and
the connected trispectrum of the covariance; DC1's data vectors do not read it. It depends only on the cosmology
(the variance of P_cb). The computations run on the translation (cosmolike/halo.c and the covariance's
cosmolike/covariances/halo_cov.c), which read the choices from `like.halo_model`; `HaloModel` writes them and
evaluates through those functions.

"""

from pycosmolike.config import Config


class HaloModel:
    """The halo model of a run.

    Attributes
    ----------
    mass_function : int
        `HMF_TINKER_2010` (0) or `HMF_TINKER_2008` (1) (`like.halo_model[0]`).
    halo_bias : int
        `HALO_BIAS_TINKER_2010` (0) or `HALO_BIAS_SHETH_MO_TORMEN_2001` (1) (`like.halo_model[1]`).
    concentration : int
        `CONCENTRATION_BHATTACHARYA_2013` (0) or `CONCENTRATION_DUFFY_2008` (1) (`like.halo_model[2]`).
    profile : int
        `HALO_PROFILE_NFW` (0) (`like.halo_model[3]`).

    Methods
    -------
    apply : Write the choices into `like.halo_model`.
    fnu : The mass function's shape f(nu) at scale factor a.
    hb1nu : The linear halo bias b_1(nu).
    conc : The concentration c(M, a).
    u_nfw_c : The normalized NFW profile in Fourier space.
    dlognudlogm : d ln nu / d ln M.

    """

    # Documentation only: the translation's code holds these values, and changing them here changes nothing.
    DELTA_C = 1.686  # The linear collapse threshold delta_c (cosmolike/halo.c, delta_c).
    DELTA = 200.0  # The halo overdensity, times the mean matter density, not the critical (cosmolike/halo.c's comment).

    def __init__(self, cfg: Config, mass_function: int = 0, halo_bias: int = 0, concentration: int = 0,
                 profile: int = 0) -> None:
        self.cfg = cfg
        for name, value, allowed in (("mass_function", mass_function, (0, 1)), ("halo_bias", halo_bias, (0, 1)),
                                     ("concentration", concentration, (0, 1)), ("profile", profile, (0,))):
            if value not in allowed:
                raise ValueError(f"halo.{name}: {value} (expected one of {allowed})")
        self.mass_function, self.halo_bias = int(mass_function), int(halo_bias)
        self.concentration, self.profile = int(concentration), int(profile)

    def apply(self) -> None:
        """Write the choices into `like.halo_model` (the defaults of cosmolike/structs.c: every slot 0)."""
        from pycosmolike._translated.cosmolike import structs
        h = structs.like.halo_model
        h[0], h[1], h[2], h[3] = self.mass_function, self.halo_bias, self.concentration, self.profile

    @staticmethod
    def fnu(nu: float, a: float) -> float:
        """The mass function's shape f(nu) at scale factor a (cosmolike/halo.c)."""
        from pycosmolike._translated.cosmolike import halo
        return halo.fnu(nu, a)

    @staticmethod
    def hb1nu(nu: float, a: float) -> float:
        """The linear halo bias b_1(nu) at scale factor a."""
        from pycosmolike._translated.cosmolike import halo
        return halo.hb1nu(nu, a)

    @staticmethod
    def conc(m: float, a: float) -> float:
        """The concentration of a halo of mass m (M_sun/h) at scale factor a."""
        from pycosmolike._translated.cosmolike import halo
        return halo.conc(m, a)

    @staticmethod
    def u_nfw_c(c: float, k: float, m: float, a: float) -> float:
        """The NFW profile in Fourier space, normalized to 1 at k = 0, for concentration c and mass m."""
        from pycosmolike._translated.cosmolike import halo
        return halo.u_nfw_c(c, k, m, a)

    @staticmethod
    def dlognudlogm(m: float, a: float) -> float:
        """d ln nu / d ln M at mass m and scale factor a."""
        from pycosmolike._translated.cosmolike import halo
        return halo.dlognudlogm(m, a)
