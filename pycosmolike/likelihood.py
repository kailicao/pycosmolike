"""The likelihood: the data, the row mask, the inverse covariance, and chi^2.

Classes
-------
Likelihood : The measured data vector with its mask and covariance, and the chi^2 of a theory vector.

Notes
-----
`Likelihood(data, covariance, layout, mask)` takes its inputs as arrays, as the design page draws it, so that a
covariance computed from a model (`Covariance`, open question 10 of the design page) can be passed in;
`Likelihood.from_config(cfg, layout)` reads the three files of today's datasets (data, covariance, mask). The
inverse is that of the masked correlation matrix, rescaled, as cosmolike/generic_interface.cpp does, with its
checks; on the NPY path (`pycosmolike/npyio.py`, its mode read when the likelihood is made) an inverse computed and
checked by an earlier setup on the same masked covariance and linear algebra is loaded instead.

"""

import numpy as np

from pycosmolike import kernels, npyio
from pycosmolike.config import Config
from pycosmolike.layout import Layout
from pycosmolike.numerics import log
from pycosmolike.numerics.helpers import ScopedSerialAlgebra, set_blas_single_threaded
from pycosmolike._cosmolike.cosmolike import structs


# ---------------------------------------------------------------------------
# Class IP (InterfaceProducts) (header lines 142-314)
# ---------------------------------------------------------------------------
# The measurement side of the likelihood: one singleton holding the
# mask, the measured data vector and the covariance, in two parallel
# layouts.
#
#   full layout - length like.Ndata, the layout of the files and of
#                 the theory vector; masked entries are kept as zeros
#                 so probe/bin bookkeeping stays trivial.
#   sqzd layout - "squeezed": only the mask == 1 entries, compacted in
#                 order; length ndata_sqzd_ = number of 1s in the
#                 mask. The layout chi2 and the baryon PCA work in.
#
# Member inventory (filled by set_mask -> set_data -> set_inv_cov,
# in that order):
#   mask_                = 0/1 keep flag per full-layout entry
#   ndata_, ndata_sqzd_  = full and squeezed lengths
#   index_sqzd_          = full index -> sqzd index; -1 when masked
#   data_masked_         = data vector, full length, zeroed off-mask
#   cov_masked_, inv_cov_masked_
#                        = covariance and inverse, full layout, with
#                          masked rows/columns zeroed (the covariance
#                          keeps its diagonal so it stays invertible;
#                          the inverse zeroes the diagonal too)
#   data_masked_sqzd_, cov_masked_sqzd_, inv_cov_masked_sqzd_
#                        = the same content compacted to sqzd layout
#
# Moving between the layouts:
#   full -> sqzd : sqzd_theory_data_vector (drops masked entries)
#   sqzd -> full : expand_theory_data_vector_from_sqzd (zeros them)
#   full entry i sits at sqzd index index_sqzd_(i) when mask_(i) = 1
# ---------------------------------------------------------------------------
_IP_get_instance_instance = None  # static IP instance (header line 187)


class IP:
    """InterfaceProducts: singleton class that holds the mask, the data vector, and the covariance.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP (3ab49b0)

    Members declared here and defined outside the class: set_mask (a template, below, header lines 1677-1780),
    set_data, set_inv_cov, get_chi2, expand_theory_data_vector_from_sqzd, and sqzd_theory_data_vector (in
    generic_interface.cpp, other parts), each attached to the class after its definition. Overloads are numbered in
    the header's order: the indexed getter first (get_mask), the whole-array one second (get_mask_2). The private
    constructor and the deleted copy constructor (header lines 312-313) are not enforced: use get_instance().
    """

    # The private format strings (header lines 182-184).
    errornset = "{}: {} not set (?ill-defined) prior to this function call"
    errornv = "{}: idx i={} not supported (min={},max={})"

    @staticmethod
    def get_instance() -> "IP":
        # The one instance, created on the first call (header lines 186-189).
        global _IP_get_instance_instance
        if _IP_get_instance_instance is None:
            _IP_get_instance_instance = IP()
        return _IP_get_instance_instance

    def is_mask_set(self) -> bool:
        # (header lines 190-192)
        return self.is_mask_set_

    def is_data_set(self) -> bool:
        # (header lines 193-195)
        return self.is_data_set_

    def is_inv_cov_set(self) -> bool:
        # (header lines 196-198)
        return self.is_inv_cov_set_

    # void set_data(std::string datavector_filename); (header line 200): defined in generic_interface.cpp.
    # template <int N, int M> void set_mask(std::string mask_filename, arma::Col<int>::fixed<M> ord); (header lines
    #   202-203): defined below, IP_set_mask.
    # void set_inv_cov(std::string covariance_filename); (header line 205): defined in generic_interface.cpp.

    def get_mask(self, ci: int) -> int:
        """Entry ci of the mask (0 or 1); an index out of range stops the program.

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::get_mask (3ab49b0)
        """
        # The bounds test, then the entry (header lines 207-213).
        # The test is ci > like.Ndata, so ci = like.Ndata passes (`cosmolike/generic_interface.hpp`, IP::get_mask);
        # the read then raises, as Armadillo's checked () does.
        fn = "IP::get_mask"
        if ci > structs.like.Ndata or ci < 0:
            log.spdlog_critical(IP.errornv, fn, ci, 0, structs.like.Ndata); raise SystemExit(1)
        return int(self.mask_[ci])

    def get_dv_masked(self, ci: int) -> float:
        """Entry ci of the masked data vector (full layout); an index out of range stops the program.

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::get_dv_masked (3ab49b0)
        """
        # (header lines 215-221) ci > like.Ndata, not >= (`cosmolike/generic_interface.hpp`, IP::get_mask).
        fn = "IP::get_dv_masked"
        if ci > structs.like.Ndata or ci < 0:
            log.spdlog_critical(IP.errornv, fn, ci, 0, structs.like.Ndata); raise SystemExit(1)
        return float(self.data_masked_[ci])

    def get_inv_cov_masked(self, ci: int, cj: int) -> float:
        """Entry (ci, cj) of the masked inverse covariance (full layout); an index out of range stops the program.

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::get_inv_cov_masked (3ab49b0)
        """
        # (header lines 223-233) ci, cj > like.Ndata, not >= (`cosmolike/generic_interface.hpp`, IP::get_mask).
        fn = "IP::get_inv_cov_masked"
        if ci > structs.like.Ndata or ci < 0:
            log.spdlog_critical(IP.errornv, fn, ci, 0, structs.like.Ndata)
            raise SystemExit(1)
        if cj > structs.like.Ndata or cj < 0:
            log.spdlog_critical(IP.errornv, fn, cj, 0, structs.like.Ndata); raise SystemExit(1)
        return float(self.inv_cov_masked_[ci, cj])

    def get_index_sqzd(self, ci: int) -> int:
        """The squeezed index of full entry ci (-1 when masked); an index out of range stops the program.

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::get_index_sqzd (3ab49b0)
        """
        # (header lines 235-241) ci > like.Ndata, not >= (`cosmolike/generic_interface.hpp`, IP::get_mask).
        fn = "IP::get_index_sqzd"
        if ci > structs.like.Ndata or ci < 0:
            log.spdlog_critical(IP.errornv, fn, ci, 0, structs.like.Ndata); raise SystemExit(1)
        return int(self.index_sqzd_[ci])

    def get_dv_masked_sqzd(self, ci: int) -> float:
        """Entry ci of the squeezed data vector; an index out of range stops the program.

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::get_dv_masked_sqzd (3ab49b0)
        """
        # (header lines 243-249) Suspected bug (see the page): tested against like.Ndata, not ndata_sqzd_, and with
        # > rather than >= (`cosmolike/generic_interface.hpp`, IP::get_mask).
        fn = "IP::get_dv_masked_sqzd"
        if ci > structs.like.Ndata or ci < 0:
            log.spdlog_critical(IP.errornv, fn, ci, 0, structs.like.Ndata); raise SystemExit(1)
        return float(self.data_masked_sqzd_[ci])

    def get_inv_cov_masked_sqzd(self, ci: int, cj: int) -> float:
        """Entry (ci, cj) of the squeezed inverse covariance; an index out of range stops the program (its message
        names IP::get_dv_masked_sqzd, as the C++ does).

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::get_inv_cov_masked_sqzd (3ab49b0)
        """
        # (header lines 251-260) Suspected bug (see the page): tested against like.Ndata, not ndata_sqzd_, and with
        # > rather than >= (`cosmolike/generic_interface.hpp`, IP::get_mask).
        fn = "IP::get_dv_masked_sqzd"
        if ci > structs.like.Ndata or ci < 0:
            log.spdlog_critical(IP.errornv, fn, ci, 0, structs.like.Ndata); raise SystemExit(1)
        if cj > structs.like.Ndata or cj < 0:
            log.spdlog_critical(IP.errornv, fn, cj, 0, structs.like.Ndata); raise SystemExit(1)
        return float(self.inv_cov_masked_sqzd_[ci, cj])

    # arma::Col<double> expand_theory_data_vector_from_sqzd(arma::Col<double>) const; (header line 262),
    # arma::Col<double> sqzd_theory_data_vector(arma::Col<double>) const; (header line 264), and
    # double get_chi2(arma::Col<double> datavector) const; (header line 266): defined in generic_interface.cpp.

    def get_ndata(self) -> int:
        # (header lines 268-270)
        return self.ndata_

    def get_mask_2(self) -> np.ndarray:
        """The whole mask, as a copy (the C++ returns by value).

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::get_mask (2) (3ab49b0)
        """
        # (header lines 271-273)
        return self.mask_.copy()

    def get_dv_masked_2(self) -> np.ndarray:
        # The masked data vector, a copy (header lines 274-276).
        return self.data_masked_.copy()

    def get_cov_masked(self) -> np.ndarray:
        # The masked covariance, a copy (header lines 277-279).
        return self.cov_masked_.copy()

    def get_inv_cov_masked_2(self) -> np.ndarray:
        # The masked inverse covariance, a copy (header lines 280-282).
        return self.inv_cov_masked_.copy()

    def get_ndata_sqzd(self) -> int:
        # (header lines 283-285)
        return self.ndata_sqzd_

    def get_dv_masked_sqzd_2(self) -> np.ndarray:
        # The squeezed data vector, a copy (header lines 286-288).
        return self.data_masked_sqzd_.copy()

    def get_cov_masked_sqzd(self) -> np.ndarray:
        # The squeezed covariance, a copy (header lines 289-291).
        return self.cov_masked_sqzd_.copy()

    def get_inv_cov_masked_sqzd_2(self) -> np.ndarray:
        # The squeezed inverse covariance, a copy (header lines 292-294).
        return self.inv_cov_masked_sqzd_.copy()

    def __init__(self) -> None:
        # The private members, with their in-class initializers; Armadillo's empty objects are empty arrays,
        # std::string "" (header lines 295-312).
        self.is_mask_set_: bool = False
        self.is_data_set_: bool = False
        self.is_inv_cov_set_: bool = False
        self.ndata_: int = 0
        self.ndata_sqzd_: int = 0
        self.mask_filename_: str = ""
        self.cov_filename_: str = ""
        self.data_filename_: str = ""
        self.mask_: np.ndarray = np.zeros(0, dtype=np.int32)
        self.data_masked_: np.ndarray = np.zeros(0)
        self.cov_masked_: np.ndarray = np.zeros((0, 0))
        self.index_sqzd_: np.ndarray = np.zeros(0, dtype=np.int32)
        self.inv_cov_masked_: np.ndarray = np.zeros((0, 0))
        self.data_masked_sqzd_: np.ndarray = np.zeros(0)
        self.cov_masked_sqzd_: np.ndarray = np.zeros((0, 0))
        self.inv_cov_masked_sqzd_: np.ndarray = np.zeros((0, 0))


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
    from_config : The likelihood of today's files (the `likelihood` section's data, covariance, and mask, and the
        baryonic principal components when switched on).

    Methods
    -------
    chi2 : (t - d)^T C^-1 (t - d) over the kept rows.
    apply : Write the likelihood into the legacy `IP` singleton and `like.Ndata`.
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
        """The likelihood of today's files: the `likelihood` section's data vector, covariance, and mask, and, with
        `use_baryon_pca`, the principal components of `baryon_pca_file`.

        Parameters
        ----------
        cfg : Config
        layout : Layout

        Returns
        -------
        Likelihood

        Replaces: cosmolike/generic_interface.hpp#cosmolike_interface::init_data_Mx2pt_N (3x2pt),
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

        Replaces: cosmolike/generic_interface.hpp#cosmolike_interface::BaryonScenario::set_pcs.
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

        Replaces: cosmolike/generic_interface.cpp#cosmolike_interface::compute_add_baryons_pcs.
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

        Replaces: roman_real/likelihood/_cosmolike_prototype_base.py#_cosmolike_prototype_base.internal_get_datavector
        (its amplitudes).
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
        """Replaces: cosmolike/generic_interface.hpp#cosmolike_interface::IP::set_mask (3x2pt; the mask given)."""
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

        Replaces: cosmolike/generic_interface.cpp#cosmolike_interface::IP::set_inv_cov (without the CMB band
        powers' Hartlap factor, outside this version's layouts).
        """
        from pycosmolike import npyio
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
        plain loop of `_set_inv_cov_fill_nb`)."""
        cols = cls.COV_COLUMNS[ncols]
        for row in table:
            j, k = int(row[0]), int(row[1])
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

        Replaces: cosmolike/generic_interface.cpp#cosmolike_interface::IP::get_chi2.
        """
        if theory.size != self.ndata:
            raise ValueError(f"Likelihood.chi2: a vector of {theory.size} entries for {self.ndata}")
        delta = theory[self.mask > 0] - self.data_sqzd
        chi2 = np.dot(delta, self.inv_cov_sqzd @ delta)
        if chi2 < 0.0:
            raise ValueError(f"Likelihood.chi2: chi2 = {chi2} (the inverse covariance is not positive definite)")
        return chi2

    def apply(self) -> None:
        """Write the likelihood into `like.Ndata` and the legacy `IP` singleton, for the legacy code that reads them
        (the bindings, the baryonic principal components).

        Replaces: cosmolike/generic_interface.hpp#cosmolike_interface::init_data_Mx2pt_N (3x2pt).
        """
        from pycosmolike._cosmolike.cosmolike import structs
        structs.like.Ndata = self.ndata
        ip = IP.get_instance()
        ip.ndata_, ip.ndata_sqzd_ = self.ndata, self.ndata_sqzd
        ip.mask_filename_, ip.data_filename_, ip.cov_filename_ = self.files
        ip.mask_, ip.index_sqzd_ = self.mask, self.index_sqzd
        ip.data_masked_, ip.data_masked_sqzd_ = self.data, self.data_sqzd
        ip.cov_masked_, ip.inv_cov_masked_ = self.cov, self.inv_cov
        ip.cov_masked_sqzd_, ip.inv_cov_masked_sqzd_ = self.cov_sqzd, self.inv_cov_sqzd
        ip.is_mask_set_ = ip.is_data_set_ = ip.is_inv_cov_set_ = True
