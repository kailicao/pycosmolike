"""A likelihood of the 3x2pt vector with more than the vector itself: CMB lensing's band powers after it, and
systematics templates, their amplitudes sampled or marginalized analytically.

Classes
-------
JointLikelihood : The data, the covariance, the entries kept, and the templates; the theory vector of a model at its
    point, chi^2, and the log-likelihood; saved to a file and read from one, which the Cobaya adapter takes
    (`CosmolikeLikelihood.joint_file`).

Notes
-----
The covariance is a fixed one: `covariance.cmb.joint_covariance`'s with CMB lensing, or any on the same entries.
Amplitudes A_i with Gaussian priors N(mu_i, sigma_i^2) are integrated out as `Templates.marginalized` does, here by
Woodbury's identity on the inverse of the fixed covariance: with r the residual after the prior means, V = C^-1 S^T,
S_i = sigma_i T_i, and K = 1 + S V,

    chi^2 = r^T C^-1 r - (V^T r)^T K^-1 (V^T r),   -2 ln L = chi^2 + ln det K,

exact for additive templates, whose ln det K is one constant, and for multiplicative ones, linear in their amplitudes,
whose S follows the theory vector.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from pycosmolike.templates import Templates


class JointLikelihood:
    """The likelihood of a 3x2pt vector, optionally followed by CMB lensing's band powers, with templates.

    Parameters
    ----------
    data : np.array
        The whole measured vector: the 3x2pt entries in the layout's order, then CMB lensing's bands in the order of
        `cmb_lensing.cmb_lensing_vector`.
    covariance : np.array
        Of every entry of `data`.
    mask : np.array, optional
        The kept entries (nonzero); all by default.
    probes : tuple of str, default: ()
        CMB lensing's: among "gk", "sk", and "kk", in this order; none by default.
    first, last : np.array of int, optional
        Its bands' lowest and highest multipoles, inclusive.
    centers : np.array, optional
        Its bands' multipoles, where the data are spectra at the centers and not averages over the bands.
    alignments : bool, default: True
        The linear alignments in its cross-spectra with the sources.
    templates : Templates, optional
        On the entries of `data`.
    marginalize : bool, default: False
        Integrate the templates' amplitudes out under their priors; by default they are read from the parameters,
        `<prefix><name>`, with the priors left to the sampler.
    """

    FIELDS = ("data", "covariance", "mask", "probes", "first", "last", "centers", "alignments", "marginalize")

    def __init__(self, data: np.array, covariance: np.array, mask: np.array = None, probes: tuple = (),
                 first: np.array = None, last: np.array = None, centers: np.array = None, alignments: bool = True,
                 templates: Templates = None, marginalize: bool = False) -> None:
        self.data = np.asarray(data, dtype=float)
        self.covariance = np.asarray(covariance, dtype=float)
        n = self.data.size
        if self.data.ndim != 1 or self.covariance.shape != (n, n):
            raise ValueError(f"JointLikelihood: {self.data.shape} data and a covariance of {self.covariance.shape}")
        self.mask = np.ones(n, dtype=bool) if mask is None else np.asarray(mask) != 0
        if self.mask.shape != (n,) or not self.mask.any():
            raise ValueError(f"JointLikelihood: a mask of {self.mask.shape} for {n} entries, or one that keeps none")
        self.probes = tuple(str(p) for p in probes)
        if self.probes != tuple(p for p in ("gk", "sk", "kk") if p in self.probes):
            raise ValueError(f"JointLikelihood: probes among gk, sk, kk, in this order, not {self.probes}")
        if self.probes and (first is None or last is None):
            raise ValueError("JointLikelihood: CMB lensing's probes need the bands' first and last multipoles")
        self.first, self.last = (None if v is None else np.asarray(v, dtype=int) for v in (first, last))
        self.centers = None if centers is None else np.asarray(centers, dtype=float)
        if self.probes and (self.first.shape != self.last.shape or (self.centers is not None
                                                                   and self.centers.shape != self.first.shape)):
            raise ValueError("JointLikelihood: one first and one last multipole (and one center) per band")
        self.alignments = bool(alignments)
        self.templates, self.marginalize = templates, bool(marginalize)
        if templates is not None and templates.vectors.shape[1] != n:
            raise ValueError(f"JointLikelihood: templates of {templates.vectors.shape[1]} entries for {n}")
        if self.marginalize and (templates is None or templates.prior_sigma is None):
            raise ValueError("JointLikelihood: marginalize needs templates with prior_sigma")
        kept = self.covariance[np.ix_(self.mask, self.mask)]
        try:
            self._factor = cho_factor(kept, lower=True)
        except np.linalg.LinAlgError as error:
            raise ValueError("JointLikelihood: the covariance of the kept entries is not positive definite") from error

    def theory(self, model, mask: np.array = None) -> np.array:
        """The model's vector at its point: the 3x2pt entries, then CMB lensing's bands (the model updated, active).
        `mask`, over the 3x2pt entries, are those to compute; by default this likelihood's."""
        n = model.layout.ndata
        vector = model.compute_data_vector(self.mask[:n].astype(float) if mask is None else mask)
        if self.probes:
            from pycosmolike.cmb_lensing import cmb_lensing_vector
            vector = np.concatenate((vector, cmb_lensing_vector(model, self.first, self.last, self.probes,
                                                                self.alignments, centers=self.centers)))
        if vector.size != self.data.size:
            raise ValueError(f"JointLikelihood: {self.data.size} data for a theory vector of {vector.size}")
        return vector

    def terms(self, theory: np.array, params: dict = None, prefix: str = "") -> tuple:
        """chi^2 and ln det K (0 unless the amplitudes are marginalized) of a theory vector without templates."""
        theory = np.asarray(theory, dtype=float)
        if self.templates is not None and not self.marginalize:
            theory = self.templates.apply(theory, self.templates.amplitudes(params or {}, prefix))
        elif self.marginalize:
            added = self.templates.at(theory)
            theory = theory + added.prior_mean @ added.vectors
        residual = (self.data - theory)[self.mask]
        weighted = cho_solve(self._factor, residual)
        chi2 = float(residual @ weighted)
        if not self.marginalize:
            return chi2, 0.0
        scaled = (added.vectors*added.prior_sigma[:, None])[:, self.mask]
        inner = np.eye(len(scaled)) + scaled @ cho_solve(self._factor, scaled.T)
        factor, along = cho_factor(inner, lower=True), scaled @ weighted
        return chi2 - float(along @ cho_solve(factor, along)), 2*float(np.sum(np.log(np.diag(factor[0]))))

    def chi2(self, theory: np.array, params: dict = None, prefix: str = "") -> float:
        """`terms`' first: with marginalized amplitudes, the chi^2 under the covariance that holds them."""
        return self.terms(theory, params, prefix)[0]

    def loglike(self, theory: np.array, params: dict = None, prefix: str = "") -> float:
        """-(chi^2 + ln det K)/2; without marginalized templates, -chi^2/2."""
        return -0.5*sum(self.terms(theory, params, prefix))

    def save(self, path: str) -> None:
        """Write the likelihood to one `.npz` file, which `load` and the Cobaya adapter read."""
        out = {name: np.asarray(getattr(self, name)) for name in self.FIELDS if getattr(self, name) is not None}
        if self.templates is not None:
            t = self.templates
            out.update(template_vectors=t.vectors, template_names=np.array(t.names), template_mean=t.prior_mean,
                       template_multiplicative=t.multiplicative,
                       **({} if t.prior_sigma is None else {"template_sigma": t.prior_sigma}))
        np.savez(path, **out)

    @classmethod
    def load(cls, path: str) -> "JointLikelihood":
        """The likelihood of a file `save` wrote, or of one with the same names (`data` and `covariance` at least)."""
        with np.load(path, allow_pickle=False) as z:
            known = set(cls.FIELDS) | {f"template_{n}" for n in ("vectors", "names", "mean", "sigma",
                                                                "multiplicative")}
            unknown = set(z.files) - known
            if unknown or not {"data", "covariance"} <= set(z.files):
                raise ValueError(f"JointLikelihood.load: {path} needs data and covariance; not known: "
                                 f"{sorted(unknown)}")
            options = {name: z[name] for name in cls.FIELDS if name in z.files}
            templates = None
            if "template_vectors" in z.files:
                templates = Templates(
                    z["template_vectors"], [str(n) for n in z["template_names"]] if "template_names" in z.files
                    else None, z["template_mean"] if "template_mean" in z.files else None,
                    z["template_sigma"] if "template_sigma" in z.files else None,
                    bool(z["template_multiplicative"]) if "template_multiplicative" in z.files else False)
        for name in ("alignments", "marginalize"):
            if name in options:
                options[name] = bool(options[name])
        return cls(templates=templates, **options)
