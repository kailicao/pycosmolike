"""The likelihood: the data, the row mask, the inverse covariance, and chi^2.

Classes
-------
Likelihood : The measured data vector with its mask and covariance, and the chi^2 of a theory vector.
VaryingCovarianceLikelihood : A Gaussian likelihood whose covariance follows the point (chi^2 + ln det C).

Notes
-----
`Likelihood(data, covariance, layout, mask)` takes its inputs as arrays, as the design page draws it, so that a
covariance computed from a model (`Covariance`, open question 10 of the design page) can be passed in;
`Likelihood.from_config(cfg, layout)` reads the dataset's three files (data, covariance, mask). The
inverse is that of the masked correlation matrix, rescaled, as cosmolike/generic_interface.cpp does, with its
checks; on the NPY path (`pycosmolike/support/npyio.py`, its mode read when the likelihood is made) an inverse computed
and checked by an earlier setup on the same masked covariance and linear algebra is loaded instead.

"""

import numpy as np

from pycosmolike import kernels
from pycosmolike.support import npyio
from pycosmolike.config import Config
from pycosmolike.layout import Layout
from pycosmolike._translated.cosmolike.generic_interface_helpers import ScopedSerialAlgebra, set_blas_single_threaded
from pycosmolike._translated.cosmolike import structs
from pycosmolike._translated.cosmolike.structs import IP


class Likelihood:
    """The data, the mask, and the inverse covariance of a run, and the chi^2 of a theory vector.

    Parameters
    ----------
    data : np.array, shape: `(ndata,)`, dtype: ``float``
        The measured vector in the layout's order.
    covariance : np.array, shape: `(ndata, ndata)`, dtype: ``float``, or Covariance
        The covariance in the layout's order, or a computed `Covariance` (its `total()`).
    layout : Layout
    mask : np.array, shape: `(ndata,)`, dtype: ``int``, optional
        1 for a row kept, 0 for a masked one; every row of the probes run by default.

    Attributes
    ----------
    cfg : Config or None
        The configuration the files came from (`from_config`).
    layout : Layout
    mask : np.array, shape: `(ndata,)`, dtype: ``int32``
        1 for a row kept, 0 for a masked one (the mask file's column 1, and 0 in the blocks of probes not run).
    index_sqzd : np.array, shape: `(ndata,)`, dtype: ``int32``
        The row of each kept entry in the squeezed vectors, -1 for a masked one.
    data : np.array, shape: `(ndata,)`, dtype: ``float``
        The measured vector, 0 at the masked rows.
    data_sqzd : np.array, shape: `(ndata_sqzd,)`, dtype: ``float``
    cov : np.array, shape: `(ndata, ndata)`, dtype: ``float``
        The covariance, its off-diagonal entries of masked rows 0.
    inv_cov : np.array, shape: `(ndata, ndata)`, dtype: ``float``
        Its inverse, the masked rows and columns 0.
    cov_sqzd, inv_cov_sqzd : np.array, shape: `(ndata_sqzd, ndata_sqzd)`, dtype: ``float``
    baryon_pcs : np.array, shape: `(ndata, npcs)`, dtype: ``float``, or None
        The baryonic principal components (`likelihood.use_baryon_pca` and `baryon_pca_file`), or None.

    Class Methods
    -------------
    from_config : The likelihood of the dataset's files (the `likelihood` section's data, covariance, and mask, and the
        baryonic principal components when switched on).

    Methods
    -------
    chi2 : (t - d)^T C^-1 (t - d) over the kept rows.
    apply : Write the likelihood into the translation's `IP` singleton and `like.Ndata`.
    set_baryon_pcs : Keep the baryonic principal components.
    add_baryon_pcs : The theory vector with sum_i Q_i PC_i added to the entries the mask keeps.
    baryon_amplitudes : The amplitudes Q_1 .. Q_npcs from a point's parameters.

    """

    MASK_GUARD = 1e-13  # Added to the mask file's values before truncating them to integers.
    RESIDUAL_TOL = 1.0e-8  # The inverse is accepted if max |R R^-1 - I| is below this.
    COV_COLUMNS = {3: (2,), 4: (2, 3), 10: (8, 9)}  # The covariance file's layouts: the columns summed.
    BARYON_NPCS = 4  # The amplitudes the likelihood samples, <prefix>BARYON_Q1 .. Q4 (cocoa_roman_real's npcs).
    SET_INV_COV_VERSION = 1  # The version of the kept inverses' keys (generic_interface._SET_INV_COV_VERSION).

    def __init__(self, data: np.array, covariance: "np.array | object", layout: Layout, mask: np.array = None) -> None:
        self.cfg = None
        self.files = ("", "", "")  # (mask, data, covariance) file names, for `apply`.
        self.baryon_pcs = None  # The baryonic principal components, [entry][component] (`set_baryon_pcs`), or None.
        self.layout = layout
        self.ndata = layout.ndata
        if not self.ndata > 0:
            raise ValueError("likelihood: the layout's vector is empty")
        self._set_mask(np.ones(self.ndata, dtype=np.int32) if mask is None else mask, "mask")
        data = np.asarray(data, dtype=float)
        if data.shape != (self.ndata,):
            raise ValueError(f"likelihood: data of shape {data.shape} for {self.ndata} entries")
        self.data = data*self.mask  # The masked rows 0.
        self.data_sqzd = self.data[self.mask > 0]
        if hasattr(covariance, "total"):  # A computed Covariance.
            covariance = covariance.total()
        cov = np.array(covariance, dtype=float)  # A copy: the caller's array is not changed.
        if cov.shape != (self.ndata, self.ndata):
            raise ValueError(f"likelihood: covariance of shape {cov.shape} for {self.ndata} entries")
        keep = np.outer(self.mask, self.mask).astype(float)  # The masked rows' off-diagonal entries 0.
        np.fill_diagonal(keep, 1.0)
        cov *= keep
        self._invert(cov)

    @classmethod
    def from_config(cls, cfg: Config, layout: Layout) -> "Likelihood":
        """The likelihood of the dataset's files: the `likelihood` section's data vector, covariance, and mask,
        and, with `use_baryon_pca`, the principal components of `baryon_pca_file`.

        Parameters
        ----------
        cfg : Config
        layout : Layout

        Returns
        -------
        Likelihood

        Explained in: pycosmolike/likelihood.py#Likelihood.
        Corresponds to: cosmolike/generic_interface.hpp#cosmolike_interface::init_data_Mx2pt_N (3x2pt),
        cosmolike/generic_interface.hpp#cosmolike_interface::IP::set_mask,
        cosmolike/generic_interface.cpp#cosmolike_interface::IP::set_data,
        cosmolike/generic_interface.cpp#cosmolike_interface::IP::set_inv_cov (its reading).
        """
        lk, n = cfg.likelihood, layout.ndata
        if not n > 0:
            raise ValueError("likelihood: the layout's vector is empty")
        table = npyio.read_table(lk.mask_file)
        if int(table.shape[0]) != n:
            raise ValueError(f"likelihood.mask_file: {table.shape[0]} rows for {n} entries")
        mask = (table[:, 1] + cls.MASK_GUARD).astype(np.int32)  # Truncated toward zero, as the C's int().
        if np.any((mask != 0) & (mask != 1)):
            raise ValueError(f"likelihood.mask_file: {lk.mask_file}: entries other than 0 and 1")
        table = npyio.read_table(lk.data_file)
        if int(table.shape[0]) != n:
            raise ValueError(f"likelihood.data_file: {table.shape[0]} rows for {n} entries")
        data = table[:, 1]  # Read by position (column 1).
        table = npyio.read_table(lk.cov_file)
        ncols = int(table.shape[1])
        if ncols not in cls.COV_COLUMNS:
            raise ValueError(f"likelihood.cov_file: {lk.cov_file}: {ncols} columns (expected 3, 4, or 10)")
        kept = cls._probe_mask(mask, layout)
        cov = np.zeros((n, n))
        if not (kernels.linalg._set_inv_cov_fill_nb(table, ncols, kept, n, cov)):
            cls._fill_cov(table, ncols, kept, cov)
        like = cls(data, cov, layout, mask)
        like.cfg = cfg
        like.files = (lk.mask_file, lk.data_file, lk.cov_file)
        if lk.use_baryon_pca:  # As cocoa_roman_real: the file is read only when the switch is on.
            if not lk.baryon_pca_file:
                raise ValueError("likelihood.use_baryon_pca: no baryon_pca_file")
            like.set_baryon_pcs(npyio.read_table(lk.baryon_pca_file))
        return like

    def set_baryon_pcs(self, pcs: np.array) -> None:
        """Keep the baryonic principal components, one row per entry of the vector and one column per component.

        Explained in: pycosmolike/likelihood.py#Likelihood.
        Corresponds to: cosmolike/generic_interface.hpp#cosmolike_interface::BaryonScenario::set_pcs.
        """
        pcs = np.array(pcs, dtype=float)
        if pcs.ndim != 2 or pcs.shape[0] != self.ndata:
            raise ValueError(f"likelihood.baryon_pca_file: components of shape {pcs.shape} for {self.ndata} entries")
        if not np.all(np.isfinite(pcs)):
            raise ValueError("likelihood.baryon_pca_file: components not finite")
        self.baryon_pcs = pcs

    def add_baryon_pcs(self, theory: np.array, Q: "np.array | list") -> np.array:
        """The theory vector with sum_i Q_i PC_i added to each entry the mask keeps; a new array. Each entry receives
        its terms in the C's order (Q_1 PC_1 first), so the sums are the C's bit for bit, though the loop runs over
        the components with the entries inside, where the C's runs over the entries.

        Explained in: pycosmolike/likelihood.py#Likelihood.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::compute_add_baryons_pcs.
        """
        Q = np.asarray(Q, dtype=float)
        if self.baryon_pcs is None:
            raise ValueError("Likelihood.add_baryon_pcs: no principal components (likelihood.baryon_pca_file)")
        if self.baryon_pcs.shape[1] < Q.size:
            raise ValueError(f"Likelihood.add_baryon_pcs: {Q.size} amplitudes for {self.baryon_pcs.shape[1]} "
                             "components")
        if theory.size != self.ndata:
            raise ValueError(f"Likelihood.add_baryon_pcs: a vector of {theory.size} entries for {self.ndata}")
        out = np.array(theory, dtype=float)
        kept = self.mask > 0
        for i in range(Q.size):
            out[kept] += Q[i]*self.baryon_pcs[kept, i]
        return out

    def baryon_amplitudes(self, params: dict, prefix: str) -> list:
        """The sampled amplitudes Q_1 .. Q_npcs from a point's parameters, <prefix>BARYON_Q<i>, 0 where absent (as
        cocoa_roman_real's likelihood reads them).

        Explained in: pycosmolike/likelihood.py#Likelihood.
        Corresponds to:
        roman_real/likelihood/_cosmolike_prototype_base.py#_cosmolike_prototype_base.internal_get_datavector (its
        amplitudes).
        """
        return [float(params.get(f"{prefix}BARYON_Q{i + 1}", 0)) for i in range(self.BARYON_NPCS)]

    @staticmethod
    def _probe_mask(mask: np.array, layout: Layout) -> np.array:
        """The mask with the blocks of the probes not run set to 0 (a copy)."""
        mask = np.array(mask, dtype=np.int32)
        for name, start, size in zip(("ss", "gs", "gg"), layout.starts, layout.sizes):
            if not layout.flags[name]:
                mask[start:start + size] = 0
        return mask

    def _set_mask(self, mask: np.array, name: str) -> None:
        """Explained in: pycosmolike/likelihood.py#Likelihood.
        Corresponds to: cosmolike/generic_interface.hpp#cosmolike_interface::IP::set_mask (3x2pt; the mask given)."""
        mask = np.asarray(mask)
        if mask.shape != (self.ndata,):
            raise ValueError(f"likelihood: {name} of shape {mask.shape} for {self.ndata} entries")
        if np.any((mask != 0) & (mask != 1)):
            raise ValueError(f"likelihood: {name} has entries other than 0 and 1")
        mask = self._probe_mask(mask, self.layout)
        self.ndata_sqzd = int(np.sum(mask))
        if not self.ndata_sqzd > 0:
            raise ValueError(f"likelihood: the {name} leaves no data points")
        self.mask = mask
        self.index_sqzd = np.where(mask > 0, np.cumsum(mask) - 1, -1).astype(np.int32)

    def _invert(self, cov: np.array) -> None:
        """Check and invert the masked covariance (through its correlation matrix).

        Explained in: pycosmolike/likelihood.py#Likelihood.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::IP::set_inv_cov (without the CMB band
        powers' Hartlap factor, outside this version's layouts).
        """
        from pycosmolike.support import npyio
        n = self.ndata
        self.cov = cov

        # The inverse of the correlation matrix R = C/(sigma_i sigma_j), with BLAS and OpenMP on one thread.
        set_blas_single_threaded()
        with ScopedSerialAlgebra():
            diag = np.diag(cov)
            if np.any(~(diag > 0.0)):
                i = int(np.flatnonzero(~(diag > 0.0))[0])
                raise ValueError(f"likelihood: non-positive variance {diag[i]} at entry {i}")
            copy = cached = None
            if npyio.mode == "npy":
                copy = npyio.inverse_path("set_inv_cov", self.SET_INV_COV_VERSION, cov)
                cached = npyio.load_inverse(copy, cov.shape, "set_inv_cov")
            if cached is not None:
                inv = cached
            else:
                sigma = np.sqrt(np.diag(cov))
                sigma_pair = np.outer(sigma, sigma)
                corr = cov/sigma_pair
                eigvals = np.linalg.eigvalsh(corr)
                if np.any(~(eigvals > 0.0)):
                    raise ValueError("likelihood: the masked correlation matrix is not positive definite "
                                     f"(smallest eigenvalue {eigvals.min()})")
                ident = np.eye(n, n)
                inv_corr = np.linalg.solve(corr, ident)
                residual = np.abs(corr @ inv_corr - ident).max()
                if not residual < self.RESIDUAL_TOL:
                    raise ValueError(f"likelihood: the inverse is wrong (max |R R^-1 - I| = {residual})")
                inv = inv_corr/sigma_pair
                if copy is not None:
                    npyio.save_inverse(copy, inv, "set_inv_cov")

        # The mask applied again to the inverse, and the squeezed copies.
        m = self.ndata_sqzd
        self.cov_sqzd, self.inv_cov_sqzd = np.empty((m, m)), np.empty((m, m))
        kernels.linalg._set_inv_cov_masks_nb(n, self.mask, self.index_sqzd, cov, inv, self.cov_sqzd,
                                             self.inv_cov_sqzd)
        self.inv_cov = inv

    @classmethod
    def _fill_cov(cls, table: np.array, ncols: int, mask: np.array, cov: np.array) -> None:
        """The covariance from the file's rows, in their order: entry (j, k), masked off the diagonal, mirrored (the
        plain loop of `_set_inv_cov_fill_nb`, which falls back on it when an index is out of range; it raises
        `ValueError` there, where NumPy would wrap a negative index or raise an `IndexError` with no row named)."""
        cols = cls.COV_COLUMNS[ncols]
        n = cov.shape[0]
        for i, row in enumerate(table):
            j, k = int(row[0]), int(row[1])
            if not (0 <= j < n and 0 <= k < n):
                raise ValueError(f"likelihood: the covariance file's row {i} has the index ({j}, {k}), "
                                 f"outside 0 to {n - 1}")
            cov[j, k] = row[cols[0]] if len(cols) == 1 else row[cols[0]] + row[cols[1]]
            if j != k:
                cov[j, k] *= mask[j]
                cov[j, k] *= mask[k]
                cov[k, j] = cov[j, k]

    def chi2(self, theory: np.array) -> float:
        """chi^2 = (t - d)^T C^-1 (t - d) over the kept rows.

        Parameters
        ----------
        theory : np.array, shape: `(ndata,)`, dtype: ``float``
            The theory vector in the layout's order (its masked rows are not read).

        Returns
        -------
        float

        Explained in: pycosmolike/likelihood.py#Likelihood.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::IP::get_chi2.
        """
        if theory.size != self.ndata:
            raise ValueError(f"Likelihood.chi2: a vector of {theory.size} entries for {self.ndata}")
        delta = theory[self.mask > 0] - self.data_sqzd
        chi2 = np.dot(delta, self.inv_cov_sqzd @ delta)
        if chi2 < 0.0:
            raise ValueError(f"Likelihood.chi2: chi2 = {chi2} (the inverse covariance is not positive definite)")
        return chi2

    def apply(self) -> None:
        """Write the likelihood into `like.Ndata` and the translation's `IP` singleton, for the translation's code that
        reads them (the bindings, the baryonic principal components).

        Explained in: pycosmolike/likelihood.py#Likelihood.
        Corresponds to: cosmolike/generic_interface.hpp#cosmolike_interface::init_data_Mx2pt_N (3x2pt).
        """
        structs.like.Ndata = self.ndata
        ip = IP.get_instance()
        ip.ndata_, ip.ndata_sqzd_ = self.ndata, self.ndata_sqzd
        ip.mask_filename_, ip.data_filename_, ip.cov_filename_ = self.files
        ip.mask_, ip.index_sqzd_ = self.mask, self.index_sqzd
        ip.data_masked_, ip.data_masked_sqzd_ = self.data, self.data_sqzd
        ip.cov_masked_, ip.inv_cov_masked_ = self.cov, self.inv_cov
        ip.cov_masked_sqzd_, ip.inv_cov_masked_sqzd_ = self.cov_sqzd, self.inv_cov_sqzd
        ip.is_mask_set_ = ip.is_data_set_ = ip.is_inv_cov_set_ = True


class VaryingCovarianceLikelihood:
    """A Gaussian likelihood whose covariance follows the point: -2 ln L = (t - d)^T C(p)^-1 (t - d) + ln det C(p) over
    the kept rows (the constant n ln 2 pi left out), with C(p) from a function of the point, such as a covariance of
    the data vector's model moved by `pycosmolike.forecast.covariance_at`.

    Parameters
    ----------
    data : np.array, shape: `(ndata,)`, dtype: ``float``
        The measured vector in the layout's order.
    covariance : callable
        covariance(params) -> the covariance in the layout's order, `(ndata, ndata)` (or a dict with "total", as
        `Covariance.compute` returns); with `precision`, the inverse covariance of the kept rows in the same layout
        (its masked rows and columns not read).
    layout : Layout
    mask : np.array, shape: `(ndata,)`, dtype: ``int``, optional
        1 for a row kept; every row by default.
    precision : bool, default: False
        Whether `covariance` returns the precision matrix (ln det C = -ln det of it).
    eigenvalue : bool, default: True
        Record the smallest eigenvalue of the kept rows' correlation matrix at each point (an O(n^3) step of about the
        Cholesky factorization's cost), the guard of a covariance that loses positivity between points.

    Attributes
    ----------
    logdet : float
        ln det C of the kept rows at the last point.
    smallest_eigenvalue : float or None
        The smallest eigenvalue of the kept rows' correlation matrix (of the precision's, with `precision`) at the
        last point.
    records : list of dict
        Per point: `logdet` and `smallest_eigenvalue`.

    Methods
    -------
    update : The covariance at a point: its Cholesky factor, log-determinant, and smallest eigenvalue.
    chi2 : (t - d)^T C^-1 (t - d) over the kept rows, at the last point.
    loglike : -(chi2 + ln det C)/2, at the last point.

    Notes
    -----
    The Cholesky factor of the kept rows' covariance (or precision) gives both the chi^2 (two triangular solves) and
    ln det C = 2 sum ln L_ii; a covariance that is not positive definite raises `ValueError` naming the smallest
    eigenvalue. The masked rows are left out, not zeroed, so ln det C is that of the kept rows.
    """

    def __init__(self, data: np.array, covariance, layout: Layout, mask: np.array = None, precision: bool = False,
                 eigenvalue: bool = True) -> None:
        self.layout = layout
        self.ndata = layout.ndata
        mask = np.ones(self.ndata, dtype=np.int32) if mask is None else np.asarray(mask, dtype=np.int32)
        if mask.shape != (self.ndata,) or not np.all((mask == 0) | (mask == 1)) or not mask.any():
            raise ValueError("VaryingCovarianceLikelihood: a mask of 0 and 1 over the layout's entries, not all 0")
        data = np.asarray(data, dtype=float)
        if data.shape != (self.ndata,):
            raise ValueError(f"VaryingCovarianceLikelihood: data of shape {data.shape} for {self.ndata} entries")
        self.mask = mask
        self.keep = np.flatnonzero(mask)
        self.data_sqzd = data[self.keep]
        expands_inverse = getattr(covariance, "inverse", None)  # A `fisher.CovarianceExpansion` says what it gives.
        if expands_inverse is not None:
            if expands_inverse != bool(precision):
                raise ValueError("VaryingCovarianceLikelihood: an expansion of the "
                                 + ("inverse needs precision=True" if expands_inverse
                                    else "covariance needs precision=False"))
            if expands_inverse and not np.array_equal(covariance.kept, self.keep):
                raise ValueError("VaryingCovarianceLikelihood: the inverse was expanded on other rows than the mask's "
                                 "(give CovarianceExpansion keep=mask)")
        self.covariance = covariance
        self.precision = bool(precision)
        self.eigenvalue = bool(eigenvalue)
        self.factor = None
        self.logdet = None
        self.smallest_eigenvalue = None
        self.records = []

    DEFAULT_NODES = {"exact_lmax": 300, "per_decade": 400}  # The option gaussian_nodes's default nodes.

    @classmethod
    def from_model(cls, data: np.array, model, mask: np.array = None, low: "bool | str" = False, gaussian_nodes=None,
                   choices: dict = None, eigenvalue: bool = True,
                   survey: dict = None) -> "VaryingCovarianceLikelihood":
        """The likelihood with the covariance of the data vector's model at each point: made by
        `pycosmolike.forecast.covariance_from_model` at the first point, moved by `covariance_at` after; `update`
        then takes the point as (params, tables), the model's parameters and the provider's tables.

        Parameters
        ----------
        data, mask, eigenvalue : as the constructor's.
        model : Model
            The data vector's model (its layout is the likelihood's).
        low : bool or "middle", default: False
            The covariance's coarse accuracy (`forecast.LOW_ACCURACY`), or the one between (`forecast.MIDDLE_ACCURACY`).
        gaussian_nodes : dict or bool, optional
            The covariance's option `gaussian_nodes` (the Gaussian part's sums over multipoles on nodes, about 2e-7
            of sqrt(C_ii C_jj) from the exact sums, `docs/checks/covariance.md`): a dict ({"exact_lmax": 300,
            "per_decade": 400}), or True for `DEFAULT_NODES`; by default (None or False) the exact sums. Real space
            only, as the covariance's option.
        choices : dict, optional
            `covariance_from_model`'s choices.
        survey : dict, optional
            `covariance_from_model`'s survey; by default DC1's.
        """
        from pycosmolike.forecast import covariance_at, covariance_from_model
        nodes = dict(cls.DEFAULT_NODES) if gaussian_nodes is True else (gaussian_nodes or None)
        if nodes is not None and not isinstance(nodes, dict):
            raise ValueError("VaryingCovarianceLikelihood.from_model: gaussian_nodes is a dict, a bool, or None")
        if nodes is not None and str(model.layout.space) != "real":
            raise ValueError("VaryingCovarianceLikelihood.from_model: gaussian_nodes is an option of real space")
        made = {}

        def covariance(point):
            params, tables = point
            if "cov" not in made:
                made["cov"] = covariance_from_model(model, params, tables, survey=survey, low=low,
                                                    choices=choices)
                if nodes is not None:
                    made["cov"].settings["gaussian_nodes"] = dict(nodes)
            else:
                covariance_at(made["cov"], params, tables)
            return made["cov"].compute(space=str(model.layout.space))  # the model's angular bins or bands

        like = cls(data, covariance, model.layout, mask, eigenvalue=eigenvalue)
        like.model_covariance = made  # Its "cov", once made: the covariance object, for its records.
        like.gaussian_nodes = nodes
        return like

    def update(self, params: dict) -> None:
        """The covariance (or precision) at the point: its Cholesky factor, ln det C, and the smallest eigenvalue."""
        matrix = self.covariance(params)
        if isinstance(matrix, dict):
            matrix = matrix["total"]
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (self.ndata, self.ndata):
            raise ValueError(f"VaryingCovarianceLikelihood: a matrix of shape {matrix.shape} for {self.ndata} entries")
        kept = matrix[np.ix_(self.keep, self.keep)]
        kept = 0.5*(kept + kept.T)
        smallest = None
        if self.eigenvalue:
            sigma = np.sqrt(np.abs(np.diag(kept)))
            smallest = float(np.linalg.eigvalsh(kept/np.outer(sigma, sigma))[0])
        try:
            factor = np.linalg.cholesky(kept)
        except np.linalg.LinAlgError:
            if smallest is None:
                sigma = np.sqrt(np.abs(np.diag(kept)))
                smallest = float(np.linalg.eigvalsh(kept/np.outer(sigma, sigma))[0])
            raise ValueError("VaryingCovarianceLikelihood: the " + ("precision" if self.precision else "covariance")
                             + f" is not positive definite at this point (smallest eigenvalue of its correlation "
                             f"matrix {smallest})") from None
        logdet = 2.0*float(np.sum(np.log(np.diag(factor))))
        self.factor = factor
        self.logdet = -logdet if self.precision else logdet
        self.smallest_eigenvalue = smallest
        self.records.append({"logdet": self.logdet, "smallest_eigenvalue": smallest})

    def chi2(self, theory: np.array) -> float:
        """(t - d)^T C^-1 (t - d) over the kept rows, at the last point (`update`)."""
        if self.factor is None:
            raise ValueError("VaryingCovarianceLikelihood.chi2: no point yet (call update first)")
        theory = np.asarray(theory, dtype=float)
        if theory.size != self.ndata:
            raise ValueError(f"VaryingCovarianceLikelihood.chi2: a vector of {theory.size} entries for {self.ndata}")
        delta = theory[self.keep] - self.data_sqzd
        if self.precision:  # P = L L^T: chi^2 = |L^T delta|^2.
            y = self.factor.T @ delta
        else:  # C = L L^T: chi^2 = |L^-1 delta|^2.
            from scipy.linalg import solve_triangular
            y = solve_triangular(self.factor, delta, lower=True)
        return float(y @ y)

    def loglike(self, theory: np.array) -> float:
        """-(chi^2 + ln det C)/2 at the last point (`update`), the constant n ln 2 pi left out."""
        return -0.5*(self.chi2(theory) + self.logdet)
