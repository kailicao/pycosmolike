"""Systematics templates: additive terms of the data vector, sum_i A_i T_i, or multiplicative ones,
t (1 + sum_i A_i M_i), each with its amplitude, sampled or marginalized analytically.

Classes
-------
Templates : The templates' vectors, names, and Gaussian priors; the theory vector with given amplitudes; the
    covariance with the amplitudes marginalized.

Notes
-----
A template is a vector in the data vector's layout: a measured systematic's signature (the PSF's leakage into the
shear correlations, a stellar-density map's correlation with the galaxies), or a model's residual mode (the baryonic
principal components that `Likelihood` already adds are one such set). With Gaussian priors A_i ~ N(mu_i, sigma_i^2),
the amplitudes can be integrated out exactly for a Gaussian likelihood: the data vector's mean gains sum_i mu_i T_i and
the covariance sum_i sigma_i^2 T_i T_i^T (Bridle et al. 2002); the chi^2 under that covariance equals the minimum over
the amplitudes of the chi^2 with the priors' terms added (Woodbury's identity), which `tests/templates.py` checks.
A multiplicative template M_i (a calibration's signature: a shear bias per bin, a redshift-dependent amplitude) is
linear in its amplitude too, t (1 + A_i M_i) = t + A_i (t M_i): at a given theory vector it is the additive template
t M_i, which `at` forms, so that the same marginalization applies at that point.

"""

import numpy as np


class Templates:
    """Additive or multiplicative systematics templates.

    Parameters
    ----------
    vectors : np.array, shape: `(ntemplate, ndata)`, dtype: ``float``
        The templates, in the data vector's layout.
    names : list of str, optional
        The amplitudes' parameter names (default "TEMPLATE_A1", ...).
    prior_mean, prior_sigma : np.array, shape: `(ntemplate,)`, optional
        The amplitudes' Gaussian priors (default mean 0); `prior_sigma` is needed to marginalize.
    multiplicative : bool, default: False
        The templates multiply the theory vector, t (1 + sum_i A_i M_i), instead of adding to it.

    Methods
    -------
    amplitudes : The amplitudes from a point's parameters.
    apply : The theory vector with sum_i A_i T_i added (or multiplied by 1 + sum_i A_i M_i).
    at : The additive templates equal to multiplicative ones at a theory vector.
    marginalized : The mean shift and the covariance with the amplitudes integrated out.
    """

    def __init__(self, vectors: np.array, names: list = None, prior_mean: np.array = None,
                 prior_sigma: np.array = None, multiplicative: bool = False) -> None:
        t = np.atleast_2d(np.asarray(vectors, dtype=float))
        if not np.all(np.isfinite(t)):
            raise ValueError("Templates: the vectors must be finite")
        self.vectors = t
        self.multiplicative = bool(multiplicative)
        n = t.shape[0]
        self.names = list(names) if names is not None else [f"TEMPLATE_A{i+1}" for i in range(n)]
        if len(self.names) != n:
            raise ValueError(f"Templates: {len(self.names)} names for {n} templates")
        self.prior_mean = np.zeros(n) if prior_mean is None else np.asarray(prior_mean, dtype=float)
        self.prior_sigma = None if prior_sigma is None else np.asarray(prior_sigma, dtype=float)
        if self.prior_mean.shape != (n,) or (self.prior_sigma is not None and (self.prior_sigma.shape != (n,)
                                                                               or np.any(self.prior_sigma < 0))):
            raise ValueError("Templates: one prior mean and one nonnegative prior sigma per template")

    def amplitudes(self, params: dict, prefix: str = "") -> np.array:
        """The amplitudes `<prefix><name>` of a point's parameters (a missing one at its prior mean)."""
        return np.array([float(params.get(prefix + name, mu)) for name, mu in zip(self.names, self.prior_mean)])

    def apply(self, theory: np.array, amplitudes: np.array) -> np.array:
        """theory + sum_i A_i T_i, or theory (1 + sum_i A_i M_i) for multiplicative templates."""
        a = np.asarray(amplitudes, dtype=float)
        if a.shape != (self.vectors.shape[0],):
            raise ValueError(f"Templates.apply: {a.size} amplitudes for {self.vectors.shape[0]} templates")
        theory = np.asarray(theory, dtype=float)
        if self.multiplicative:
            return theory*(1.0 + a @ self.vectors)
        return theory + a @ self.vectors

    def at(self, theory: np.array) -> "Templates":
        """The additive templates t M_i equal to these multiplicative ones at the theory vector t (the same names and
        priors), for `marginalized` at that point; additive templates are returned as they are."""
        if not self.multiplicative:
            return self
        return Templates(self.vectors*np.asarray(theory, dtype=float), self.names, self.prior_mean, self.prior_sigma)

    def marginalized(self, cov: np.array) -> tuple:
        """The amplitudes integrated out under their Gaussian priors: (the mean's shift sum_i mu_i T_i, the covariance
        C + sum_i sigma_i^2 T_i T_i^T)."""
        if self.prior_sigma is None:
            raise ValueError("Templates.marginalized: needs prior_sigma")
        if self.multiplicative:
            raise ValueError("Templates.marginalized: multiplicative templates are marginalized at a theory vector, "
                             "through at(theory)")
        cov = np.asarray(cov, dtype=float)
        t = self.vectors
        return self.prior_mean @ t, cov + (t.T*self.prior_sigma**2) @ t
