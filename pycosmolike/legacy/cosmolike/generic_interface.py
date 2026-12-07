"""The C++ layer between Python and CosmoLike's C core (namespace cosmolike_interface): it takes what the likelihood
sends (options, file names, arrays of P(k,z), chi(z), G(z), nuisance parameters), checks them, writes them into the
global structures of structs.py, and redraws the cache keys that tell the core's tables to rebuild; and the
singletons IP (mask, data vector, inverse covariance, chi^2), IPCMB (CMB-lensing settings), PointMass, and
BaryonScenario, with the header's templates that assemble the Mx2pt data vector.

Translates cosmolike/generic_interface.hpp and cosmolike/generic_interface.cpp (cocoa-cosmolike-core 3ab49b0),
namespace cosmolike_interface. The namespace is this module. Armadillo's columns and matrices are NumPy arrays
(`arma::Col<int>` int32; Armadillo's size constructors zero-fill, `set_size` and `fill::none` are `np.empty`); a
template's integer arguments (N, M, P) are leading int parameters (`compute_Mx2pt_N_masked<0,3>(ord)` is
`compute_Mx2pt_N_masked(0, 3, ord)`); a singleton's `get_instance()` is a static method returning one instance kept
in a module variable; a member defined outside its class (`IP::set_mask` here, the others in the .cpp's later parts)
is a module function `<Class>_<member>` attached to the class right after it (`IP.set_mask = IP_set_mask`). spdlog
goes through `log.py` (`log.spdlog_critical(fmt, *args)`, `{}` formats kept), OpenMP's runtime through `omp.py`, and
the OpenMP pragmas are comments (the loops run in order).
"""
import ctypes
import math
import random
import re
import sys
import warnings
from errno import ERANGE
import numpy as np
from pycosmolike import npyio, settings
from pycosmolike.legacy import accel, log, omp
from pycosmolike.legacy.cosmolike import baryons, basics, cosmo2D, cosmo3D, IA, redshift_spline, structs


# ---------------------------------------------------------------------------
# generic_interface.hpp (header lines 50-1783): the header guard (lines 50-51) needs nothing in Python.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Struct ScopedSerialAlgebra (header lines 55-85)
# ---------------------------------------------------------------------------
# Run one scope's dense Armadillo algebra on a single OpenMP thread.
#
# set_blas_single_threaded caps a pthreads OpenBLAS once and for all,
# but the OpenMP build (the one Cocoa's macOS environment pins) resizes
# its team from omp_get_max_threads() on every BLAS call made outside a
# parallel region, and its threaded factorization has produced
# incorrect inverses that only the residual guards catch (one caught
# instance: max |R R^-1 - I| = 1.7e-4 on a matrix the same build
# inverts correctly on one thread). An instance of this struct caps
# omp_get_max_threads() at one for its scope and restores the entering
# team when the scope ends, so CosmoLike's own parallel loops after it
# keep their requested width. Declare one right before a factorization,
# inversion or decomposition, in a scope that closes before the next
# omp parallel region.
# ---------------------------------------------------------------------------
class ScopedSerialAlgebra:
    """A guard that runs one scope on a single OpenMP thread: the constructor caps the team at one, the end of the
    scope (here the end of a `with` block, for the C++ destructor) restores the team it found.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::ScopedSerialAlgebra (3ab49b0)
    """

    def __init__(self) -> None:
        # #ifdef _OPENMP: the build defines it (header lines 79-81): the member team, then the constructor.
        self.team: int = omp.omp_get_max_threads()
        omp.omp_set_num_threads(1)

    def __enter__(self) -> "ScopedSerialAlgebra":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        # The destructor (header line 82); without OpenMP the struct is empty and the guard is a no-op (line 84).
        omp.omp_set_num_threads(self.team)


# ---------------------------------------------------------------------------
# Class RandomNumber (header lines 87-140)
# ---------------------------------------------------------------------------
# Source of the cache nonces that drive every C-side table rebuild.
#
# Cosmolike caches its expensive tables in C static variables keyed on
# the .random members of the global structs (cosmology.random,
# Ntable.random, nuisance.random_*, redshift.random_*, tomo.random_ggl,
# cmb.random, and cluster.random_* in the cluster interface). Each
# cached function stores the nonce its table was built with and starts
# by comparing (fdiff2) that copy against the current struct member:
# equal = reuse the table, different = rebuild.
#
# The set_ functions in generic_interface.cpp write a fresh draw into
# the relevant member only when an input actually changed (most init_
# functions, called once at setup, draw on every call), so one draw
# invalidates exactly the tables keyed on that member:
#
#   set_* sees a changed input -> X.random = RandomNumber::get()
#     -> next C call finds fdiff2(cache, X.random) -> table rebuilt
#
# A Mersenne-Twister-64 singleton seeded from std::random_device;
# draws are uniform on [1, 2^64), so a nonce is never 0 (the value of
# a zero-initialized static cache) and repeated draws collide with
# negligible probability.
# ---------------------------------------------------------------------------
_RandomNumber_get_instance_instance = None  # static RandomNumber instance (header line 123)


class RandomNumber:
    """Singleton class that holds a random number generator: the cache keys, uniform on [1, 2^64 - 1].

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::RandomNumber (3ab49b0)

    std::random_device is `random.SystemRandom`; std::mt19937_64 is Python's `random.Random`, a 32-bit Mersenne
    Twister (Python has no 64-bit one), seeded with one 32-bit draw of the device as rd_() gives; the draws differ
    from the C++'s in any case, since the seed is random. The private constructor and the deleted copy constructor
    (header lines 133-139) are not enforced in Python: use get_instance().
    """

    @staticmethod
    def get_instance() -> "RandomNumber":
        # The one instance, created on the first call (header lines 122-125).
        global _RandomNumber_get_instance_instance
        if _RandomNumber_get_instance_instance is None:
            _RandomNumber_get_instance_instance = RandomNumber()
        return _RandomNumber_get_instance_instance

    def get(self) -> int:
        # One draw of the distribution (header lines 126-128).
        return self.mt_.randint(self.dist_[0], self.dist_[1])

    def __init__(self) -> None:
        # The protected members and the private constructor (header lines 129-138): the device, the generator
        # seeded from it, and the distribution's bounds [1, numeric_limits<uint64_t>::max()].
        self.rd_ = random.SystemRandom()
        self.mt_ = random.Random(self.rd_.getrandbits(32))
        self.dist_ = (1, 2**64 - 1)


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


# ---------------------------------------------------------------------------
# Class IPCMB (Interface to the Cosmolike C global struct CMBparams cmb) (header lines 315-467)
# ---------------------------------------------------------------------------
# Front end to the C global cmb (CMBparams): the CMB-lensing settings.
# get_instance() binds params_ to &cmb, so every setter/getter below
# reads and writes the C struct the cosmo2D.c kernels consume.
#
# Two kk representations coexist; is_kk_bandpower_ selects one:
#   bandpower = nbp_kk bands: binning_matrix_kk compresses C_kk(L)
#               over [lminbp, lmaxbp], theory_offset_kk is subtracted
#               per band (primary-CMB marginalization), and
#               alpha_Hartlap_cov_kkkk rescales the kkkk covariance
#               block (IP::set_inv_cov)
#   plain Ncl = C_kk read directly at the like.Ncl bin-center ells,
#               no matrix, offset or Hartlap factor
#
# "wxk" names the real-space w_xk = (galaxy or shear) x CMB-kappa
# cross settings: the kappa-map beam and multipole range consumed by
# the beam/window functions of cosmo2D.c.
#
# name = meaning of the wrapped fields:
#   fwhm                   = kappa-map beam fwhm (rad)
#   healpixwin             = HealPix pixel window, one entry per l
#   lk_wxk[RANGE_MIN/MAX]  = multipole range of the w_xk sums
#   nbp_kk                 = number of kk band powers
#   lbp_kk[RANGE_MIN/MAX]  = multipole range entering the bands
#   binning_matrix_kk      = (nbp) x (lmax - lmin + 1) band weights
#   theory_offset_kk       = per-band offset subtracted from theory
#   alpha_Hartlap_cov_kkkk = kkkk covariance debias factor
#
# Several functions in this header bind IPCMB& cmb locally; inside
# them that name shadows the C global struct the class wraps.
# ---------------------------------------------------------------------------
_IPCMB_get_instance_instance = None  # static IPCMB instance (header line 361)


class IPCMB:
    """Singleton front end of the global structs.cmb (CMBparams): params_ refers to it, so the setters write the
    structure the CMB-lensing kernels read.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IPCMB (3ab49b0)

    Members declared here and defined in generic_interface.cpp (other parts): set_wxk_healpix_window,
    set_kk_binning_mat, set_kk_theory_offset, set_kk_binning_bandpower, attached to the class after their
    definitions. The destructor is the default (header line 367); the private constructor and the deleted copy
    constructor (header lines 465-466) are not enforced: use get_instance().
    """

    # The private format strings (header lines 356-358).
    errornset = "{}: {} not set (?ill-defined) prior to this function call"
    errornv = "{}: idx i={} not supported (min={},max={})"

    @staticmethod
    def get_instance() -> "IPCMB":
        # The one instance, bound to the global cmb on the first call (header lines 360-366).
        global _IPCMB_get_instance_instance
        if _IPCMB_get_instance_instance is None:
            _IPCMB_get_instance_instance = IPCMB()
        instance = _IPCMB_get_instance_instance
        if None is instance.params_:
            instance.params_ = structs.cmb
        return instance

    def is_kk_bandpower(self) -> bool:
        # (header lines 370-372)
        return self.is_kk_bandpower_

    def update_cache(self, random: float) -> None:
        # The CMB cache key (header lines 374-377); the parameter is a double in C++, stored in the uint64_t field.
        self.params_.random = random
        return

    def set_wxk_beam_size(self, fwhm: float) -> None:
        # (header lines 379-383)
        self.params_.fwhm = fwhm
        self.is_wxk_fwhm_set_ = True
        return

    def set_wxk_lminmax(self, lmin: int, lmax: int) -> None:
        # (header lines 385-390)
        self.params_.lk_wxk[structs.RANGE_MIN] = lmin
        self.params_.lk_wxk[structs.RANGE_MAX] = lmax
        self.is_wxk_lminmax_set_ = True
        return

    def set_alpha_Hartlap_cov_kkkk(self, alpha: float) -> None:
        # (header lines 392-396)
        self.params_.alpha_Hartlap_cov_kkkk = alpha
        self.is_alpha_Hartlap_cov_kkkk_set_ = True
        return

    # void set_wxk_healpix_window(std::string healpixwin_filename); (header line 398),
    # void set_kk_binning_mat(std::string binned_matrix_filename); (header line 400),
    # void set_kk_theory_offset(std::string theory_offset_filename); (header line 402), and
    # void set_kk_binning_bandpower(const int, const int, const int); (header line 404): defined in
    # generic_interface.cpp.

    def get_kk_binning_matrix(self, ci: int, cj: int) -> float:
        """Entry (ci, cj) of the kk band-power binning matrix, after checking that it was read and the indices are in
        range.

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IPCMB::get_kk_binning_matrix (3ab49b0)
        """
        # (header lines 406-422) ci > nbp and cj > ncl, not >= (`cosmolike/generic_interface.hpp`, IP::get_mask).
        fn = "IPCMB::get_kk_binning_matrix"
        if not self.is_kk_binning_matrix_set_:
            log.spdlog_critical(IPCMB.errornset, fn, "is_kk_binning_matrix_set_"); raise SystemExit(1)
        nbp = self.get_nbins_kk_bandpower()
        lmax = self.get_lmax_kk_bandpower()
        lmin = self.get_lmin_kk_bandpower()
        ncl = lmax - lmin + 1
        if ci > nbp or ci < 0:
            log.spdlog_critical(IPCMB.errornv, fn, ci, 0, nbp); raise SystemExit(1)
        if cj > ncl or cj < 0:
            log.spdlog_critical(IPCMB.errornv, fn, cj, 0, ncl); raise SystemExit(1)
        return float(self.params_.binning_matrix_kk[ci, cj])

    def get_kk_theory_offset(self, ci: int) -> float:
        """Entry ci of the kk band powers' theory offsets, after checking that they were read and the index.

        Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IPCMB::get_kk_theory_offset (3ab49b0)
        """
        # (header lines 424-434) ci > nbp, not >= (`cosmolike/generic_interface.hpp`, IP::get_mask).
        fn = "IPCMB::get_kk_theory_offset"
        if not self.is_kk_offset_set_:
            log.spdlog_critical(IPCMB.errornset, fn, "is_kk_offset_set_"); raise SystemExit(1)
        nbp = self.get_nbins_kk_bandpower()
        if ci > nbp or ci < 0:
            log.spdlog_critical(IPCMB.errornv, fn, ci, 0, nbp); raise SystemExit(1)
        return float(self.params_.theory_offset_kk[ci])

    def get_alpha_Hartlap_cov_kkkk(self) -> float:
        # The Hartlap factor, after checking that it was set (header lines 436-442).
        fn = "IPCMB::get_alpha_Hartlap_cov_kkkk"
        if not self.is_alpha_Hartlap_cov_kkkk_set_:
            log.spdlog_critical(IPCMB.errornset, fn, "is_alpha_Hartlap_cov_kkkk_set_"); raise SystemExit(1)
        return self.params_.alpha_Hartlap_cov_kkkk

    def get_nbins_kk_bandpower(self) -> int:
        # (header lines 444-446)
        return self.params_.nbp_kk

    def get_lmin_kk_bandpower(self) -> int:
        # (header lines 448-450)
        return int(self.params_.lbp_kk[structs.RANGE_MIN])

    def get_lmax_kk_bandpower(self) -> int:
        # (header lines 452-454)
        return int(self.params_.lbp_kk[structs.RANGE_MAX])

    def __init__(self) -> None:
        # The private members, with their in-class initializers; CMBparams* params_ = NULL (header lines 456-465).
        self.params_: structs.CMBparams | None = None
        self.is_wxk_fwhm_set_: bool = False
        self.is_wxk_lminmax_set_: bool = False
        self.is_wxk_healpix_window_set_: bool = False
        self.is_kk_bandpower_: bool = False
        self.is_kk_binning_matrix_set_: bool = False
        self.is_kk_offset_set_: bool = False
        self.is_alpha_Hartlap_cov_kkkk_set_: bool = False


# ---------------------------------------------------------------------------
# Class PointMass (header lines 468-512)
# ---------------------------------------------------------------------------
# Point-mass marginalization of gamma_t. Mass near the lens that the
# model does not track (one-halo and other small-scale contributions)
# acts on the tangential shear like extra mass enclosed at the lens
# center - a pure 1/theta^2 template per (lens, source) pair:
#
#   gamma_t += 4 pi (G/c^2) B_zl 1e13 g_tomo(a_l, zs)
#              / (theta^2 chi_l a_l^3)
#
# (constants and units in the PointMass::get_pm header,
# generic_interface.cpp). One amplitude B_zl per lens bin, stored via
# set_pm_vector; sampling the B_zl marginalizes the unmodeled enclosed
# mass. add_calib_and_set_mask_X_N<N, M=1, P=1> adds the term to the
# real-space gs block before the shear calibration factor.
# ---------------------------------------------------------------------------
_PointMass_get_instance_instance = None  # static PointMass instance (header line 495)


class PointMass:
    """Singleton class that evaluates the point-mass marginalization: the amplitudes B_i, one per lens bin.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::PointMass (3ab49b0)

    get_pm is defined in generic_interface.cpp (another part), attached to the class after its definition. The
    destructor is the default (header line 498); the private and deleted constructors (header lines 510-511) are not
    enforced: use get_instance().
    """

    @staticmethod
    def get_instance() -> "PointMass":
        # The one instance, created on the first call (header lines 494-497).
        global _PointMass_get_instance_instance
        if _PointMass_get_instance_instance is None:
            _PointMass_get_instance_instance = PointMass()
        return _PointMass_get_instance_instance

    def set_pm_vector(self, pm: np.ndarray) -> None:
        # The amplitudes, copied (the C++ takes the vector by value) (header lines 500-503).
        self.pm_ = np.array(pm, dtype=np.float64)
        return

    def get_pm_vector(self) -> np.ndarray:
        # A copy (header lines 504-506).
        return self.pm_.copy()

    # double get_pm(const int zl, const int zs, const double theta) const; (header line 507): defined in
    # generic_interface.cpp.

    def __init__(self) -> None:
        # The private member, an empty column (header lines 508-510).
        self.pm_: np.ndarray = np.zeros(0)


# ---------------------------------------------------------------------------
# Class BaryonScenario (header lines 513-610)
# ---------------------------------------------------------------------------
_BaryonScenario_get_instance_instance = None  # static BaryonScenario instance (header line 525)


class BaryonScenario:
    """Singleton class that maps the baryon scenarios (integer to name) and holds the baryonic principal components.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::BaryonScenario (3ab49b0)

    set_scenarios (two overloads) is defined in generic_interface.cpp (another part), attached to the class after
    its definitions; select_baryons_sim is declared (header line 565) and defined nowhere. Overloads of get_pcs are
    numbered in the header's order: the whole matrix first (get_pcs), the entry second (get_pcs_2). The destructor
    is the default (header line 528); the private and deleted constructors (header lines 608-609) are not
    enforced: use get_instance().
    """

    @staticmethod
    def get_instance() -> "BaryonScenario":
        # The one instance, created on the first call (header lines 523-527).
        global _BaryonScenario_get_instance_instance
        if _BaryonScenario_get_instance_instance is None:
            _BaryonScenario_get_instance_instance = BaryonScenario()
        return _BaryonScenario_get_instance_instance

    def nscenarios(self) -> int:
        # The number of scenarios, after checking that they were set (header lines 530-537).
        fn = "BaryonScenario::nscenarios"
        if not self.is_scenarios_set_:
            log.spdlog_critical("{}: {} not set", fn, "Baryon Scenarios")
            raise SystemExit(1)
        return self.nscenarios_

    def is_pcs_set(self) -> bool:
        # (header lines 539-541)
        return self.is_pcs_set_

    def is_allsims_file_set(self) -> bool:
        # (header lines 543-545)
        return self.is_allsims_file_set_

    def is_scenarios_set(self) -> bool:
        # (header lines 547-549)
        return self.is_scenarios_set_

    def set_pcs(self, eigenvectors: np.ndarray) -> None:
        # The principal components, copied (by value in the C++) (header lines 551-554).
        self.eigenvectors_ = np.array(eigenvectors, dtype=np.float64)
        self.is_pcs_set_ = True

    def set_sims_file(self, data_sims: str) -> None:
        # (header lines 556-559)
        self.allsims_file_ = data_sims
        self.is_allsims_file_set_ = True

    # void set_scenarios(std::string data_sims, std::string scenarios); (header line 561) and
    # void set_scenarios(std::string scenarios); (header line 563): defined in generic_interface.cpp.
    # std::tuple<std::string,int> select_baryons_sim(const std::string scenario); (header line 565): declared,
    # defined nowhere.

    def get_scenario(self, i: int) -> str:
        # The name of scenario i, after checking that they were set; std::map::at throws for a missing key, as a
        # dict raises KeyError (header lines 567-574).
        fn = "BaryonScenario::get_scenario"
        if not self.is_scenarios_set_:
            log.spdlog_critical("{}: {} not set", fn, "Baryon Scenarios")
            raise SystemExit(1)
        return self.scenarios_[i]

    def get_pcs(self) -> np.ndarray:
        # The principal components, a copy, after checking that they were set (header lines 576-583).
        fn = "BaryonScenario::get_pcs"
        if not self.is_pcs_set_:
            log.spdlog_critical("{}: {} not set", fn, "PC eigenvectors")
            raise SystemExit(1)
        return self.eigenvectors_.copy()

    def get_pcs_2(self, ci: int, cj: int) -> float:
        # Entry (ci, cj) of the principal components, after checking that they were set (header lines 585-592).
        fn = "BaryonScenario::get_pcs"
        if not self.is_pcs_set_:
            log.spdlog_critical("{}: {} not set", fn, "PC eigenvectors")
            raise SystemExit(1)
        return float(self.eigenvectors_[ci, cj])

    def get_allsims_file(self) -> str:
        # The file of all simulations, after checking that it was set (header lines 594-601).
        fn = "BaryonScenario::get_allsims_file"
        if not self.is_allsims_file_set_:
            log.spdlog_critical("{}: {} not set", fn, "all sims HDF5 file")
            raise SystemExit(1)
        return self.allsims_file_

    def __init__(self) -> None:
        # The private members (header lines 602-608). The flags and nscenarios_ have no
        # initializers; they start false and 0 only because the singleton is a static object, zero-initialized
        # (noted on the page of `cosmolike/generic_interface.hpp`); here they are set to those values.
        self.is_allsims_file_set_: bool = False
        self.is_pcs_set_: bool = False
        self.is_scenarios_set_: bool = False
        self.nscenarios_: int = 0
        self.allsims_file_: str = ""
        self.scenarios_: dict = {}  # std::map<int, std::string>
        self.eigenvectors_: np.ndarray = np.zeros((0, 0))


# ---------------------------------------------------------------------------
# Global Functions (header lines 612-892)
# ---------------------------------------------------------------------------
# The declarations of the .cpp's functions (header lines 620, 634-892), with their defaults:
# init_photoz_histogram_akima's preparation_factor = 3 (header lines 648-653) and set_cosmological_parameters'
# omega_nu_h2 = 0.0 (header lines 779-786) are the Python defaults of those functions.
# init_photoz_histogram_akima's comment (header lines 648-649): Optional histogram/Akima curve. Preparation stays
# fixed at 3x, 5x or 7x when numerical accuracy changes; omitted factor retains the 3x model.
# init_photoz_conventions' (header lines 655-657): n(z) file conventions: the stage-1 interpolant and the z-column
# reading. A live change reloads loaded histograms through the sample setters, so bounds and lens means follow it,
# like init_photoz_histogram_akima.
# set_blas_single_threaded's (header lines 746-753): Ask the linked OpenBLAS for one thread.
# Explicit CosmoLike OpenMP loops own parallelism; this setting is not restored after inversion. A pthreads OpenBLAS
# keeps the limit; an OpenMP OpenBLAS resizes its team from omp_get_max_threads() at its next call
# (generic_interface.cpp), which is why the dense-algebra call sites also hold a ScopedSerialAlgebra guard for the
# factorizations themselves. Has no effect when the linked BLAS does not export the OpenBLAS API.

# https://en.cppreference.com/w/cpp/types/numeric_limits/epsilon
def almost_equal(x: float, y: float, ulp: int = 100) -> bool:
    """Floating-point equality to ulp units in the last place (cppreference's example).

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::almost_equal (3ab49b0)

    The template parameter T is deduced from the arguments (only double is used), so it takes no leading argument;
    std::enable_if restricts it to non-integer types.

    Parameters: x, y, the values; ulp, the precision in units in the last place (default 100).
    Returns: True if |x-y| <= epsilon |x+y| ulp, or |x-y| is below the smallest normal double.
    """
    # the machine epsilon has to be scaled to the magnitude of the values used
    # and multiplied by the desired precision in ULPs (units in the last place)
    # (header lines 623-632)
    return (math.fabs(x-y) <= sys.float_info.epsilon * math.fabs(x+y) * ulp
            # unless the result is subnormal
            or math.fabs(x-y) < sys.float_info.min)


# ---------------------------------------------------------------------------
# Length of each probe block of the Mx2pt data vector.
#
# Template letters, shared by every Mx2pt template below:
#   N = data-vector space: 0 = real (theta bins), 1 = fourier (ells)
#   M = number of two-point probes: 3 = 3x2pt, 6 = 6x2pt
#
# Block sizes (Nlen = Ntable.Ntheta real / like.Ncl fourier):
#   sizes(0) = 2*Ntheta*shear_Npowerspectra  real ss: xi+ and xi-
#            = Ncl*shear_Npowerspectra       fourier ss: EE only
#   sizes(1) = Nlen*ggl_Npowerspectra        gs (lens, source) pairs
#   sizes(2) = Nlen*clustering_Npowerspectra gg auto pairs
#   sizes(3) = Nlen*clustering_nbin          gk: one row per lens bin
#   sizes(4) = Nlen*shear_nbin               ks: one row per source bin
#   sizes(5) = nbins_kk_bandpower, or Ncl in the plain-C_kk mode
#              (IPCMB::is_kk_bandpower() picks the branch)
#
# The factor 2 in real ss is the xi+/xi- stacking. Sizes are counted
# whether or not a probe is enabled: disabled blocks keep their slots
# and are zeroed by IP::set_mask, so the data/mask/cov file layout
# never depends on the probe selection.
# ---------------------------------------------------------------------------
def compute_data_vector_Mx2pt_N_sizes(N: int, M: int) -> np.ndarray:
    """The length of each probe block of the Mx2pt data vector.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::compute_data_vector_Mx2pt_N_sizes (3ab49b0)

    Parameters: N, the template's 0 (real) or 1 (Fourier); M, the template's 3 (3x2pt) or 6 (6x2pt).
    Returns: an int32 array of M block sizes.
    """
    # The log, and the static_asserts as checks at entry (header lines 926-932).
    errbegins = "Begins Execution"
    errends = "Ends Execution"
    fname = "compute_data_vector_Mx2pt_N_sizes"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if not (0 == N or 1 == N): raise SystemExit("N must be 0 (real) or 1 (fourier)")
    if not (3 == M or 6 == M): raise SystemExit("M must be 3 (3x2pt) or 6 (6x2pt)")

    # The block lengths; a fixed<M> column is not initialized, and every entry is written (header lines 933-948).
    Nlen = np.array([structs.Ntable.Ntheta, structs.like.Ncl], dtype=np.int32)
    sizes = np.empty(M, dtype=np.int32)
    if N == 0:
        sizes[0] = 2*structs.Ntable.Ntheta*structs.tomo.shear_Npowerspectra
    else:
        sizes[0] = structs.like.Ncl*structs.tomo.shear_Npowerspectra
    sizes[1] = Nlen[N]*structs.tomo.ggl_Npowerspectra
    sizes[2] = Nlen[N]*structs.tomo.clustering_Npowerspectra
    if 6 == M:
        cmb = IPCMB.get_instance()
        sizes[3] = Nlen[N]*structs.redshift.clustering_nbin
        sizes[4] = Nlen[N]*structs.redshift.shear_nbin
        sizes[5] = cmb.get_nbins_kk_bandpower() if cmb.is_kk_bandpower() == 1 else structs.like.Ncl
    log.spdlog_debug("{}: {}", fname, errends)
    return sizes


# ---------------------------------------------------------------------------
# One-call setup of the measurement side: computes the block sizes,
# adds them into like.Ndata, then fills the IP singleton from the
# three files.
#
#   compute_..._sizes<N,M>() -> like.Ndata += sum of the block sizes
#     -> IP::set_mask    (needs like.Ndata; builds the sqzd index map)
#     -> IP::set_data    (needs the mask to zero and compact the data)
#     -> IP::set_inv_cov (needs the mask to zero, invert and compact)
#
# The += assumes like.Ndata is 0 on entry (initial_setup /
# reset_like_struct leave it there): a second call doubles like.Ndata.
# ---------------------------------------------------------------------------
def init_data_Mx2pt_N(N: int, M: int, cov: str, mask: str, data: str, ord: np.ndarray) -> None:
    """Add the block sizes into like.Ndata, then fill the IP singleton from the mask, data, and covariance files.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::init_data_Mx2pt_N (3ab49b0)

    Parameters: N, the template's 0 (real) or 1 (Fourier); M, the template's 3 or 6; cov, mask, data, the file
        paths handed to the IP setters; ord, the block ordering (see compute_data_vector_Mx2pt_N_starts), M ints.
    Returns: nothing.
    """
    # The sizes, added into like.Ndata (header lines 985-993).
    # `cosmolike/generic_interface.hpp`, known limitation 2: += assumes like.Ndata is 0, so a second call doubles it.
    errbegins = "Begins Execution"
    errends = "Ends Execution"
    fname = "init_data_Mx2pt_N"
    log.spdlog_debug("{}: {}", fname, errbegins)
    ndv = compute_data_vector_Mx2pt_N_sizes(N, M)
    for i in range(int(ndv.size)):
        structs.like.Ndata += int(ndv[i])

    # The three setters, the mask first (header lines 994-999).
    survey = IP.get_instance()
    survey.set_mask(N, M, mask, ord)  # set_mask must be called first
    survey.set_data(data)
    survey.set_inv_cov(cov)
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Offset of each probe block inside the data vector.
#
# ord(i) = the slot probe block i occupies in the stored vector, so
# start(i) = the summed sizes of the blocks in earlier slots. Worked
# example, the canonical ord = {0, 1, 2} (ss, gs, gg in file order):
#
#   start(0) = 0                     ss block first
#   start(1) = sizes(0)              gs after ss
#   start(2) = sizes(0) + sizes(1)   gg after both
#
# Invariant: ord must be a self-inverse permutation of 0..M-1 (the
# identity, or disjoint swaps). The loop reads stable_sort_index(ord)
# both as "how many blocks precede probe i" and as "which block sits
# in slot j", and the two readings coincide only for self-inverse ord.
# Every project interface passes the identity.
# ---------------------------------------------------------------------------
def compute_data_vector_Mx2pt_N_starts(N: int, M: int, ord: np.ndarray) -> np.ndarray:
    """The offset of each probe block in the stored data vector.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::compute_data_vector_Mx2pt_N_starts (3ab49b0)

    Parameters: N, the template's 0 (real) or 1 (Fourier); M, the template's 3 or 6; ord, the slot of each block
        (M ints).
    Returns: an int32 array of M block starts.
    """
    # The log and the static_asserts (header lines 1029-1036).
    errbegins = "Begins Execution"
    errends = "Ends Execution"
    fname = "compute_data_vector_Mx2pt_N_starts"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if not (0 == N or 1 == N): raise SystemExit("N must be 0 (real) or 1 (fourier)")
    if not (3 == M or 6 == M): raise SystemExit("M must be 3 (3x2pt) or 6 (6x2pt)")

    # The sizes, the stable ascending sort index of ord (arma::stable_sort_index), and the starts (header lines
    # 1037-1046).
    # `cosmolike/generic_interface.hpp`, known limitation 3: right only for an ord that is its own inverse.
    sizes = compute_data_vector_Mx2pt_N_sizes(N, M)
    indices = np.argsort(ord, kind="stable").astype(np.int32)
    start = np.zeros(M, dtype=np.int32)
    for i in range(M):
        for j in range(indices[i]):
            start[i] += sizes[indices[j]]
    log.spdlog_debug("{}: {}", fname, errends)
    return start


def _block_in_mask(survey: "IP", start: int, extent: int) -> bool:
    """Not in the C: whether the entries start..start+extent-1 all lie inside the mask and below like.Ndata, so that
    IP.get_mask would accept every one of them and a block can be read from the mask as a slice."""
    return 0 <= start and start + extent <= min(int(survey.mask_.size), int(structs.like.Ndata))


# ---------------------------------------------------------------------------
# Apply shear calibration (and optionally the gs point mass) to one
# probe block of a theory vector, and hard-zero its masked entries.
#
# Template letters: N = 0 real / 1 fourier; M = the probe block below;
# P = 1 adds the point-mass term (real-space gs only), P = 0 skips it.
#
# Per-probe action (index runs over the block starting at `start`):
#   M = 0  ss  dv *= (1+m_i)(1+m_j)    one factor per source bin; in
#              real space the xi- half-block gets the same treatment
#   M = 1  gs  dv += PM(zl, zs, theta) real space with P = 1 only,
#              then dv *= (1+m_zs)     the source-bin factor
#   M = 2  gg  mask-zeroing only
#   M = 3  gk  mask-zeroing only
#   M = 4  ks  dv *= (1+m_nz)          one source bin
#   M = 5  kk  mask-zeroing only (bandpower or plain-Ncl length)
#
# Why theory picks up (1+m): the data vector on disk is not corrected
# for the multiplicative shear bias, so the prediction absorbs it -
# each source shear leg contributes one sampled (1+m) factor, hence
# two factors for ss and one for gs/ks. Masked entries are set to 0
# either way, matching the zeroed rows of the masked covariance.
#
# A block whose like.* probe flag is off is skipped entirely.
# ---------------------------------------------------------------------------
def add_calib_and_set_mask_X_N(N: int, M: int, P: int, dv: np.ndarray, start: int) -> None:
    """Apply the shear calibration (and, for real-space gs with P = 1, the point mass) to one probe block of a theory
    vector, in place, and set its masked entries to 0.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::add_calib_and_set_mask_X_N (3ab49b0)

    The template's default P = 1 has no Python default, since P precedes the function's parameters: a call
    `add_calib_and_set_mask_X_N<N,M>(dv, start)` passes P = 1.

    Parameters: N, 0 (real) or 1 (Fourier); M, the probe block (0 ss, 1 gs, 2 gg, 3 gk, 4 ks, 5 kk); P, 1 to add
        the point mass; dv, the theory vector (full layout), changed in place; start, the block's offset.
    Returns: nothing.
    """
    # The log and the static_asserts; the log names the whole-vector wrapper, as the C++ does (header lines
    # 1084-1093).
    errbegins = "Begins Execution"
    errends = "Ends Execution"
    fname = "compute_add_calib_and_set_mask_Mx2pt_N"
    log.spdlog_debug("{}<{},{},{}>: {}", fname, N, M, P, errbegins)
    if not (0 == N or 1 == N): raise SystemExit("N must be 0 (real) or 1 (fourier)")
    if not (P == 0 or P == 1): raise SystemExit("P must be 0/1 (include PM))")
    survey = IP.get_instance()
    Nlen = np.array([structs.Ntable.Ntheta, structs.like.Ncl], dtype=np.int32)

    # ss: two calibration factors; in real space the xi- half-block too (header lines 1095-1122).
    if 0 == M:
        if 1 == structs.like.probe[structs.PROBE_SS]:
            # Not in the C: on the Numba path each pair's bins as array operations, in place of the loop below (each
            # element by the same operations; skipped unless the block lies inside the mask).
            rows = accel.USE_NUMBA and _block_in_mask(
                survey, start, (2 if N == 0 else 1)*int(Nlen[N])*structs.tomo.shear_Npowerspectra)
            for nz in range(structs.tomo.shear_Npowerspectra if rows else 0):
                z1 = redshift_spline.Z1(nz)
                z2 = redshift_spline.Z2(nz)
                factor = ((1.0 + structs.nuisance.shear_calibration_m[z1]) *
                          (1.0 + structs.nuisance.shear_calibration_m[z2]))
                for half in range(2 if N == 0 else 1):
                    first = start + int(Nlen[N])*nz + half*int(Nlen[N])*structs.tomo.shear_Npowerspectra
                    sel = survey.mask_[first:first + int(Nlen[N])] != 0
                    block = dv[first:first + int(Nlen[N])]
                    block[sel] *= factor
                    block[~sel] = 0.0
            for nz in range(0 if rows else structs.tomo.shear_Npowerspectra):
                z1 = redshift_spline.Z1(nz)
                z2 = redshift_spline.Z2(nz)
                for i in range(Nlen[N]):
                    index = start + Nlen[N]*nz + i
                    if survey.get_mask(index):
                        dv[index] *= ((1.0 + structs.nuisance.shear_calibration_m[z1]) *
                                      (1.0 + structs.nuisance.shear_calibration_m[z2]))
                    else:
                        dv[index] = 0.0
                    if N == 0:
                        index += Nlen[N]*structs.tomo.shear_Npowerspectra
                        if survey.get_mask(index):
                            dv[index] *= ((1.0 + structs.nuisance.shear_calibration_m[z1]) *
                                          (1.0 + structs.nuisance.shear_calibration_m[z2]))
                        else:
                            dv[index] = 0.0

    # gs: the point mass (real space, P = 1), then one calibration factor (header lines 1123-1145).
    elif 1 == M:
        theta_once = None
        if 1 == structs.like.probe[structs.PROBE_GS]:
            # Not in the C: on the Numba path each pair's bins as array operations, in place of the loop below (each
            # element by the same operations, PointMass.get_pm's included, which takes the angles as an array;
            # skipped unless the block lies inside the mask).
            rows = accel.USE_NUMBA and _block_in_mask(survey, start, int(Nlen[N])*structs.tomo.ggl_Npowerspectra)
            for nz in range(structs.tomo.ggl_Npowerspectra if rows else 0):
                zs = redshift_spline.ZS(nz)
                first = start + int(Nlen[N])*nz
                sel = survey.mask_[first:first + int(Nlen[N])] != 0
                block = dv[first:first + int(Nlen[N])]
                if 0 == N and 1 == P and sel.any():
                    if theta_once is None:
                        theta_once = compute_binning_real_space()
                    theta = np.asarray(theta_once, dtype=np.float64)[:int(Nlen[N])]
                    zl = redshift_spline.ZL(nz)
                    block[sel] += PointMass.get_instance().get_pm(zl, zs, theta[sel])
                block[sel] *= (1.0+structs.nuisance.shear_calibration_m[zs])
                block[~sel] = 0.0
            for nz in range(0 if rows else structs.tomo.ggl_Npowerspectra):
                zs = redshift_spline.ZS(nz)
                for i in range(Nlen[N]):
                    index = start + Nlen[N]*nz + i
                    if survey.get_mask(index):
                        if 0 == N and 1 == P:
                            # rebuilds the full theta grid once per unmasked
                            # (pair, bin) entry - the innermost loop of the block
                            if accel.USE_NUMBA:  # Not in the C: the same grid, built once (the function is pure)
                                if theta_once is None:
                                    theta_once = compute_binning_real_space()
                                theta = theta_once
                            else:
                                theta = compute_binning_real_space()
                            zl = redshift_spline.ZL(nz)
                            dv[index] += PointMass.get_instance().get_pm(zl, zs, theta[i])
                        dv[index] *= (1.0+structs.nuisance.shear_calibration_m[zs])
                    else:
                        dv[index] = 0.0

    # gg: masking only (header lines 1146-1157).
    elif 2 == M:
        if 1 == structs.like.probe[structs.PROBE_GG]:
            for nz in range(structs.tomo.clustering_Npowerspectra):
                for i in range(Nlen[N]):
                    index = start + Nlen[N]*nz + i
                    if not survey.get_mask(index):
                        dv[index] = 0.0

    # gk: masking only (header lines 1158-1169).
    elif 3 == M:
        if 1 == structs.like.probe[structs.PROBE_GK]:
            for nz in range(structs.redshift.clustering_nbin):
                for i in range(Nlen[N]):
                    index = start + Nlen[N]*nz + i
                    if not survey.get_mask(index):
                        dv[index] = 0.0

    # ks: one calibration factor (header lines 1170-1184).
    elif 4 == M:
        if 1 == structs.like.probe[structs.PROBE_KS]:
            for nz in range(structs.redshift.shear_nbin):
                for i in range(Nlen[N]):
                    index = start + Nlen[N]*nz + i
                    if survey.get_mask(index):
                        dv[index] *= (1.0 + structs.nuisance.shear_calibration_m[nz])
                    else:
                        dv[index] = 0.0

    # kk: masking only, over Ncl or the band powers (header lines 1185-1206).
    elif 5 == M:
        if 1 == structs.like.probe[structs.PROBE_KK]:
            cmb = IPCMB.get_instance()
            if 0 == cmb.is_kk_bandpower():
                for i in range(structs.like.Ncl):
                    index = start + i
                    if not survey.get_mask(index):
                        dv[index] = 0.0
            else:
                nbp = cmb.get_nbins_kk_bandpower()
                for i in range(nbp):  # Loop through bandpower bins
                    index = start + i
                    if not survey.get_mask(index):
                        dv[index] = 0.0
    log.spdlog_debug("{}<{},{},{}>: {}", fname, N, M, P, errends)


# ---------------------------------------------------------------------------
# Whole-vector wrapper of the above: computes the block starts from
# ord and runs add_calib_and_set_mask_X_N on every probe block (3 or
# 6 of them), returning the modified copy.
# ---------------------------------------------------------------------------
def compute_add_calib_and_set_mask_Mx2pt_N(N: int, M: int, P: int, data_vector: np.ndarray,
                                           ord: np.ndarray) -> np.ndarray:
    """Run add_calib_and_set_mask_X_N on every probe block of a theory vector, and return the modified copy.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::compute_add_calib_and_set_mask_Mx2pt_N (3ab49b0)

    Parameters: N, 0 (real) or 1 (Fourier); M, 3 or 6; P, 1 to add the point mass; data_vector, the theory vector
        (taken by value: copied, the caller's array unchanged); ord, the block ordering (M ints).
    Returns: the calibrated and masked copy.
    """
    # The log and the static_asserts; the vector passed by value (header lines 1228-1235).
    errbegins = "Begins Execution"
    errends = "Ends Execution"
    fname = "compute_add_calib_and_set_mask_Mx2pt_N"
    log.spdlog_debug("{}<{},{},{}>: {}", fname, N, M, P, errbegins)
    if not (0 == N or 1 == N): raise SystemExit("N must be 0 (real) or 1 (fourier)")
    if not (3 == M or 6 == M): raise SystemExit("M must be 3 (3x2pt) or 6 (6x2pt)")
    if not (P == 0 or P == 1): raise SystemExit("P must be 0/1 (include PM))")
    data_vector = np.array(data_vector, dtype=np.float64)

    # Every block (header lines 1236-1246).
    start = compute_data_vector_Mx2pt_N_starts(N, M, ord)
    add_calib_and_set_mask_X_N(N, 0, P, data_vector, int(start[0]))
    add_calib_and_set_mask_X_N(N, 1, P, data_vector, int(start[1]))
    add_calib_and_set_mask_X_N(N, 2, P, data_vector, int(start[2]))
    if 6 == M:
        add_calib_and_set_mask_X_N(N, 3, P, data_vector, int(start[3]))
        add_calib_and_set_mask_X_N(N, 4, P, data_vector, int(start[4]))
        add_calib_and_set_mask_X_N(N, 5, P, data_vector, int(start[5]))
    log.spdlog_debug("{}<{},{},{}>: {}", fname, N, M, P, errends)
    return data_vector


# ---------------------------------------------------------------------------
# Fill one probe block of the theory vector dv (full layout) with its
# engine, then hand the block to add_calib_and_set_mask_X_N.
#
# M = probe = engine (real N = 0 / fourier N = 1):
#   M = 0  ss  xi_pm_tomo (xi+ half-block, then xi-)
#              / C_ss_tomo_limber_nointerp_ells (EE only)
#   M = 1  gs  w_gammat_tomo / C_gs_tomo_limber_nointerp_ells or the
#              non-Limber C_gs_tomo_ells (like.adopt_limber[LIMBER_GS] picks)
#   M = 2  gg  w_gg_tomo / C_gg_tomo_limber_nointerp_ells or the
#              non-Limber C_gg_tomo_ells (like.adopt_limber[LIMBER_GG] picks)
#   M = 3  gk  w_gk_tomo (real only; fourier: no engine, block stays
#              at the caller's zeros)
#   M = 4  ks  w_ks_tomo (real only; fourier: no engine, ditto)
#   M = 5  kk  C_kk_limber (C_kk_limber_nointerp at l <= LMIN_tab),
#              plain or bandpower branch
#
# Only mask == 1 entries are computed; masked ones stay at the
# caller's zeros. Fourier ss additionally skips ells at or above
# like.lmax_shear: those entries keep theory 0 even where the mask is
# 1, and the data and inverse covariance keep them, so the mask file
# must also exclude them or chi2 compares the data there against 0.
#
# kk bandpower branch (IPCMB::is_kk_bandpower() == 1):
#   zero the bands -> C_kk(L) at every integer L in [lminbp, lmaxbp]
#     -> band j += binning_matrix(j, L - lminbp) * C_kk(L)
#     -> band j -= theory_offset(j)   (primary-CMB marginalization)
# ---------------------------------------------------------------------------
def compute_X_N_masked(N: int, M: int, dv: np.ndarray, start: int) -> None:
    """Fill one probe block of the theory vector, at the entries with mask 1, from its engine, then calibrate and
    mask it (add_calib_and_set_mask_X_N with the default P = 1).

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::compute_X_N_masked (3ab49b0)

    Parameters: N, 0 (real) or 1 (Fourier); M, the probe block (0 ss, 1 gs, 2 gg, 3 gk, 4 ks, 5 kk); dv, the theory
        vector (full layout), changed in place; start, the block's offset.
    Returns: nothing.
    """
    # The log and the static_assert (header lines 1287-1294).
    errbegins = "Begins Execution"
    errends = "Ends Execution"
    fname = "compute_X_N_masked"
    log.spdlog_debug("{}<{},{}>: {}", fname, N, M, errbegins)
    if not (0 == N or 1 == N): raise SystemExit("N must be 0 (real) or 1 (fourier)")
    survey = IP.get_instance()
    Nlen = np.array([structs.Ntable.Ntheta, structs.like.Ncl], dtype=np.int32)

    # ss: xi+ then xi- in real space; C_l^EE below like.lmax_shear in Fourier space (header lines 1296-1336).
    if 0 == M:
        if 1 == structs.like.probe[structs.PROBE_SS]:
            if 0 == N:
                # Not in the C: on the Numba path each pair's bins in one read (cosmo2D.xi_pm_tomo_row), in place of
                # the loop below (the same values; skipped unless the block lies inside the mask).
                nth = int(Nlen[N])
                rows = accel.USE_NUMBA and _block_in_mask(survey, start, 2*nth*structs.tomo.shear_Npowerspectra)
                for nz in range(structs.tomo.shear_Npowerspectra if rows else 0):
                    z1 = redshift_spline.Z1(nz)
                    z2 = redshift_spline.Z2(nz)
                    for pm in (1, -1):
                        first = start + nth*nz + (0 if pm > 0 else nth*structs.tomo.shear_Npowerspectra)
                        sel = survey.mask_[first:first + nth] != 0
                        if sel.any():
                            dv[first:first + nth][sel] = cosmo2D.xi_pm_tomo_row(pm, int(np.argmax(sel)), z1, z2, 1)[sel]
                for nz in range(0 if rows else structs.tomo.shear_Npowerspectra):
                    z1 = redshift_spline.Z1(nz)
                    z2 = redshift_spline.Z2(nz)
                    for i in range(Nlen[N]):
                        index = start + Nlen[N]*nz + i
                        if survey.get_mask(index):
                            dv[index] = cosmo2D.xi_pm_tomo(1, i, z1, z2, 1)
                        index += Nlen[N]*structs.tomo.shear_Npowerspectra
                        if survey.get_mask(index):
                            dv[index] = cosmo2D.xi_pm_tomo(-1, i, z1, z2, 1)
            else:
                out_EE = basics.malloc2d(structs.tomo.shear_Npowerspectra, Nlen[N])
                out_BB = basics.malloc2d(structs.tomo.shear_Npowerspectra, Nlen[N])
                cosmo2D.C_ss_tomo_limber_nointerp_ells(structs.like.ell, structs.like.Ncl,
                                                       structs.tomo.shear_Npowerspectra,
                                                       out_EE,
                                                       out_BB)
                # Not in the C: settings.cosmolike_version "dc1" reads the C_ss table, interpolated in ln l,
                # at each multipole, as the June 2025 Fourier assembly did (core 05937ea, "small updates and
                # bug fixes from YZ and JX cosmolike_core (SBU-cosmo org)," Apr 1, 2026, made it exact).
                if settings.is_dc1():
                    for nz in range(structs.tomo.shear_Npowerspectra):
                        for i in range(structs.like.Ncl):
                            out_EE[nz, i] = cosmo2D.C_ss_tomo_limber(structs.like.ell[i], redshift_spline.Z1(nz),
                                                                     redshift_spline.Z2(nz), 1)

                # `cosmolike/generic_interface.hpp`, known limitation 1: entries at l >= like.lmax_shear keep theory 0
                # where the mask is 1.
                for nz in range(structs.tomo.shear_Npowerspectra):
                    for i in range(Nlen[N]):
                        index = start + Nlen[N]*nz + i
                        if survey.get_mask(index) and (structs.like.ell[i] < structs.like.lmax_shear):
                            dv[index] = out_EE[nz, i]
                # free(out_EE): nothing in Python
                out_EE = None
                # free(out_BB): nothing in Python
                out_BB = None
            add_calib_and_set_mask_X_N(N, M, 1, dv, start)

    # gs: gamma_t in real space; C_l^gs, Limber or not, in Fourier space (header lines 1337-1380).
    elif 1 == M:
        if 1 == structs.like.probe[structs.PROBE_GS]:
            if 0 == N:
                # Not in the C: on the Numba path each pair's bins in one read (cosmo2D.w_gammat_tomo_row), in place of
                # the loop below (the same values; skipped unless the block lies inside the mask).
                nth = int(Nlen[N])
                rows = accel.USE_NUMBA and _block_in_mask(survey, start, nth*structs.tomo.ggl_Npowerspectra)
                for nz in range(structs.tomo.ggl_Npowerspectra if rows else 0):
                    zl = redshift_spline.ZL(nz)
                    zs = redshift_spline.ZS(nz)
                    first = start + nth*nz
                    sel = survey.mask_[first:first + nth] != 0
                    if sel.any():
                        dv[first:first + nth][sel] = cosmo2D.w_gammat_tomo_row(
                            int(np.argmax(sel)), zl, zs, structs.like.adopt_limber[structs.LIMBER_GS])[sel]
                for nz in range(0 if rows else structs.tomo.ggl_Npowerspectra):
                    zl = redshift_spline.ZL(nz)
                    zs = redshift_spline.ZS(nz)
                    for i in range(Nlen[N]):
                        index = start + Nlen[N]*nz + i
                        if survey.get_mask(index):
                            dv[index] = cosmo2D.w_gammat_tomo(i, zl, zs,
                                                              structs.like.adopt_limber[structs.LIMBER_GS])
            else:
                out = basics.malloc2d(structs.tomo.ggl_Npowerspectra, Nlen[N])

                if 1 == structs.like.adopt_limber[structs.LIMBER_GS]:
                    cosmo2D.C_gs_tomo_limber_nointerp_ells(structs.like.ell,
                                                           Nlen[N],
                                                           structs.tomo.ggl_Npowerspectra,
                                                           out)
                    # Not in the C: settings.cosmolike_version "dc1" reads the C_gs table, interpolated in ln l,
                    # at each multipole, as the June 2025 Fourier assembly did (core 05937ea, "small updates and
                    # bug fixes from YZ and JX cosmolike_core (SBU-cosmo org)," Apr 1, 2026, made it exact).
                    if settings.is_dc1():
                        for nz in range(structs.tomo.ggl_Npowerspectra):
                            for i in range(Nlen[N]):
                                out[nz, i] = cosmo2D.C_gs_tomo_limber(structs.like.ell[i], redshift_spline.ZL(nz),
                                                                      redshift_spline.ZS(nz))
                else:
                    cosmo2D.C_gs_tomo_ells(structs.like.ell,
                                           Nlen[N],
                                           structs.tomo.ggl_Npowerspectra,
                                           out)

                for nz in range(structs.tomo.ggl_Npowerspectra):
                    for i in range(Nlen[N]):
                        index = start + Nlen[N]*nz + i
                        if survey.get_mask(index):
                            dv[index] = out[nz, i]
                # free(out): nothing in Python
                out = None
            add_calib_and_set_mask_X_N(N, M, 1, dv, start)

    # gg: w(theta) in real space; C_l^gg, Limber or not, in Fourier space, in one batch (header lines 1381-1415).
    elif 2 == M:
        if 1 == structs.like.probe[structs.PROBE_GG]:
            out = None  # Fourier space: every multipole in one batch
            if N != 0:
                out = basics.malloc2d(structs.tomo.clustering_Npowerspectra, Nlen[N])
                # Not in the C: settings.cosmolike_version "dc1" takes the Limber C_gg, as the June 2025 Fourier
                # code did (Limber only in Fourier space).
                if 1 == structs.like.adopt_limber[structs.LIMBER_GG] or settings.is_dc1():
                    cosmo2D.C_gg_tomo_limber_nointerp_ells(structs.like.ell,
                                                           Nlen[N],
                                                           structs.tomo.clustering_Npowerspectra,
                                                           out)
                    # Not in the C: settings.cosmolike_version "dc1" reads the C_gg table, interpolated in ln l,
                    # at each multipole, as the June 2025 Fourier assembly did (core 05937ea, "small updates and
                    # bug fixes from YZ and JX cosmolike_core (SBU-cosmo org)," Apr 1, 2026, made it exact).
                    if settings.is_dc1():
                        for nz in range(structs.tomo.clustering_Npowerspectra):
                            for i in range(Nlen[N]):
                                out[nz, i] = cosmo2D.C_gg_tomo_limber(structs.like.ell[i], nz, nz)
                else:
                    cosmo2D.C_gg_tomo_ells(structs.like.ell,
                                           Nlen[N],
                                           structs.tomo.clustering_Npowerspectra,
                                           out)
            for nz in range(structs.tomo.clustering_Npowerspectra):
                for i in range(Nlen[N]):
                    index = start + Nlen[N]*nz + i
                    if survey.get_mask(index):
                        if N == 0:
                            dv[index] = cosmo2D.w_gg_tomo(i, nz, nz, structs.like.adopt_limber[structs.LIMBER_GG])
                        else:
                            dv[index] = out[nz, i]
            if out is not None: out = None  # free(out): nothing in Python
            add_calib_and_set_mask_X_N(N, M, 1, dv, start)

    # gk: w_gk in real space; no engine in Fourier space (header lines 1416-1436).
    elif 3 == M:
        if 1 == structs.like.probe[structs.PROBE_GK]:
            for nz in range(structs.redshift.clustering_nbin):
                if N == 0:
                    for i in range(structs.Ntable.Ntheta):
                        index = start + structs.Ntable.Ntheta*nz + i
                        if survey.get_mask(index):
                            if N == 0:
                                dv[index] = cosmo2D.w_gk_tomo(i, nz, 1)
                            else:
                                log.spdlog_critical("not implemented")
                                raise SystemExit(1)
            add_calib_and_set_mask_X_N(N, M, 1, dv, start)

    # ks: w_ks in real space; no engine in Fourier space (header lines 1437-1457).
    elif 4 == M:
        if 1 == structs.like.probe[structs.PROBE_KS]:
            for nz in range(structs.redshift.shear_nbin):
                if N == 0:
                    for i in range(structs.Ntable.Ntheta):
                        index = start + structs.Ntable.Ntheta*nz + i
                        if survey.get_mask(index):
                            if N == 0:
                                dv[index] = cosmo2D.w_ks_tomo(i, nz, 1)
                            else:
                                log.spdlog_critical("not implemented")
                                raise SystemExit(1)
            add_calib_and_set_mask_X_N(N, M, 1, dv, start)

    # kk: C_kk at the like.ell, or the band powers (header lines 1458-1500).
    elif 5 == M:
        if 1 == structs.like.probe[structs.PROBE_KK]:
            cmb = IPCMB.get_instance()
            if 0 == cmb.is_kk_bandpower():
                for i in range(structs.like.Ncl):
                    index = start + i
                    if survey.get_mask(index):
                        l = structs.like.ell[i]
                        dv[index] = (cosmo2D.C_kk_limber_nointerp(l, 0) if (l <= structs.limits.LMIN_tab) else
                                     cosmo2D.C_kk_limber(l))
            else:
                nbp = cmb.get_nbins_kk_bandpower()
                lminbp = cmb.get_lmin_kk_bandpower()
                lmaxbp = cmb.get_lmax_kk_bandpower()
                for j in range(nbp):
                    index = start + j
                    if survey.get_mask(index):
                        dv[index] = 0.0
                for L in range(lminbp, lmaxbp + 1):
                    Ckk = (cosmo2D.C_kk_limber_nointerp(float(L), 0) if (L <= structs.limits.LMIN_tab) else
                           cosmo2D.C_kk_limber(float(L)))
                    for j in range(nbp):  # Loop through bandpower bins
                        index = start + j
                        if survey.get_mask(index):
                            dv[index] += (Ckk*cmb.get_kk_binning_matrix(j, L-lminbp))
                for j in range(nbp):  # offset due to marginalizing over primary CMB
                    index = start + j
                    if survey.get_mask(index):
                        dv[index] -= cmb.get_kk_theory_offset(j)
            add_calib_and_set_mask_X_N(N, M, 1, dv, start)
    log.spdlog_debug("{}<{},{}>: {}", fname, N, M, errends)


# ---------------------------------------------------------------------------
# The cobaya-facing theory vector: the masked Mx2pt prediction in the
# full layout.
#
#   sizes -> starts(ord) -> dv = zeros(like.Ndata)
#     -> compute_X_N_masked per probe block (engines fill mask == 1)
#        -> add_calib_and_set_mask_X_N inside each block
#     -> full-length masked theory vector (zeros off-mask)
#
# N = 0 real / 1 fourier; M = 3 (ss, gs, gg) or 6 (+ gk, ks, kk).
# The result matches data_masked_ entry by entry: IP::get_chi2
# squeezes both and contracts with the squeezed inverse covariance.
# ---------------------------------------------------------------------------
def compute_Mx2pt_N_masked(N: int, M: int, ord: np.ndarray) -> np.ndarray:
    """The masked Mx2pt theory vector in the full layout (zeros off the mask).

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::compute_Mx2pt_N_masked (3ab49b0)

    Parameters: N, 0 (real) or 1 (Fourier); M, 3 or 6; ord, the block ordering (M ints).
    Returns: an array of length like.Ndata.
    """
    # The log and the static_asserts (header lines 1527-1533).
    errbegins = "Begins Execution"
    errends = "Ends Execution"
    fname = "compute_Mx2pt_N_masked"
    log.spdlog_debug("{}<{},{}>: {}", fname, N, M, errbegins)
    if not (0 == N or 1 == N): raise SystemExit("N must be 0 (real) or 1 (fourier)")
    if not (3 == M or 6 == M): raise SystemExit("M must be 3 (3x2pt) or 6 (6x2pt)")

    # The starts, the zero vector, and every block (header lines 1534-1546).
    start = compute_data_vector_Mx2pt_N_starts(N, M, ord)
    data_vector = np.zeros(structs.like.Ndata)
    compute_X_N_masked(N, 0, data_vector, int(start[0]))
    compute_X_N_masked(N, 1, data_vector, int(start[1]))
    compute_X_N_masked(N, 2, data_vector, int(start[2]))
    if 6 == M:
        compute_X_N_masked(N, 3, data_vector, int(start[3]))
        compute_X_N_masked(N, 4, data_vector, int(start[4]))
        compute_X_N_masked(N, 5, data_vector, int(start[5]))
    log.spdlog_debug("{}<{},{}>: {}", fname, N, M, errends)
    return data_vector


# ---------------------------------------------------------------------------
# Baryon principal components: the directions, in data space, along
# which the registered hydro scenarios push the theory vector away
# from the dark-matter-only prediction.
#
# Pipeline (vectors in the sqzd layout until the final expansion):
#   dv_dm = theory with baryons reset
#   D.col(i) = dv(scenario i) - dv_dm      difference matrix
#   inv_L * D                              whiten with L = chol(cov):
#                                          differences in noise units
#   svd(U, s, V, inv_L * D)                rank modes by significance
#   PC = L * U                             map back to data space
#   R.col(i) = expand_..._from_sqzd(PC.col(i))   full layout
#
# The whitening makes the SVD order modes by chi2 impact rather than
# raw amplitude. The likelihood then samples amplitudes Q_i of the
# leading columns (compute_add_baryons_pcs adds sum_i Q_i PC_i).
# Every theory evaluation here draws a fresh cosmology.random nonce
# so the C-side caches rebuild with and without each contamination.
# ---------------------------------------------------------------------------
def compute_baryon_pcas_Mx2pt_N(N: int, M: int, ord: np.ndarray) -> np.ndarray:
    """The baryonic principal components: the whitened SVD of the differences between each scenario's theory vector
    and the dark-matter-only one, mapped back to data space and expanded to the full layout.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::compute_baryon_pcas_Mx2pt_N (3ab49b0)

    Armadillo's chol(X, "lower") is np.linalg.cholesky (lower), inv np.linalg.inv, and svd(U, s, V, X) the full
    np.linalg.svd (X = U diag(s) V^T; NumPy returns V^T).

    Parameters: N, 0 (real) or 1 (Fourier); M, 3 or 6; ord, the block ordering (see
        compute_data_vector_Mx2pt_N_starts).
    Returns: an (ndata x nscenarios) array: column i is PC i in the full layout.
    """
    # The singletons and sizes (header lines 1584-1593).
    fname = "compute_baryon_pcas_Mx2pt_N"
    if not (0 == N or 1 == N): raise SystemExit("N must be 0 (real) or 1 (fourier)")
    if not (3 == M or 6 == M): raise SystemExit("M must be 3 (3x2pt) or 6 (6x2pt)")
    ip = IP.get_instance()
    ndata = ip.get_ndata()
    ndata_sqzd = ip.get_ndata_sqzd()
    bs = BaryonScenario.get_instance()
    nscenarios = bs.nscenarios()

    # Compute Cholesky Decomposition of the Covariance Matrix --------------
    # The factorization runs on one thread (ScopedSerialAlgebra: the
    # OpenMP OpenBLAS resizes its team on every call outside a parallel
    # region, and threaded factorizations have produced wrong results);
    # the scope closes before the scenario loop below, whose data-vector
    # evaluations keep the full CosmoLike team.
    # (header lines 1595-1608)
    log.spdlog_debug("{}: Cholesky Decomposition of the cov Matrix begins", fname)
    L = np.zeros((0, 0))
    inv_L = np.zeros((0, 0))
    with ScopedSerialAlgebra():
        L = np.linalg.cholesky(ip.get_cov_masked_sqzd())
        inv_L = np.linalg.inv(L)
    log.spdlog_debug("{}: Cholesky Decomposition of the cov Matrix ends", fname)

    # Compute Dark Matter data vector -------------------------------------- (header lines 1610-1615)
    log.spdlog_debug("{}: Comp. DM only data vector begins", fname)
    structs.cosmology.random = RandomNumber.get_instance().get()  # clear cosmolike cache
    baryons.reset_bary_struct()  # make sure there is no baryon contamination
    dv_dm = ip.sqzd_theory_data_vector(compute_Mx2pt_N_masked(N, M, ord))
    log.spdlog_debug("{}: Comp. DM only data vector ends", fname)
    # Compute data vector for all Baryon scenarios ------------------------- (header lines 1616-1631)
    D = np.zeros((ndata_sqzd, nscenarios))
    for i in range(nscenarios):
        log.spdlog_debug("{}: comp. dv w/ scenario {} begins", fname, bs.get_scenario(i))
        structs.cosmology.random = RandomNumber.get_instance().get()  # clear cosmolike cache
        if bs.is_allsims_file_set():  # new api
            init_baryons_contamination_2(bs.get_scenario(i), bs.get_allsims_file())
        else:  # old api
            init_baryons_contamination(bs.get_scenario(i))
        dv = ip.sqzd_theory_data_vector(compute_Mx2pt_N_masked(N, M, ord))
        D[:, i] = dv - dv_dm
        log.spdlog_debug("{}: comp. dv w/ scenario {} ends", fname, bs.get_scenario(i))
    baryons.reset_bary_struct()
    structs.cosmology.random = RandomNumber.get_instance().get()  # clear cosmolike cache

    # weight the diff matrix by inv_L; then SVD ----------------------------
    # one thread again for the decomposition and the dense products
    # (header lines 1633-1643)
    U = np.zeros((0, 0))
    V = np.zeros((0, 0))
    PC = np.zeros((0, 0))
    s = np.zeros(0)
    with ScopedSerialAlgebra():
        U, s, Vt = np.linalg.svd(inv_L @ D, full_matrices=True)
        V = Vt.T  # noqa: F841

        # compute PCs --------------------------------------------------------
        PC = L @ U

    # Expand the number of dims -------------------------------------------- (header lines 1645-1650)
    R = np.zeros((ndata, nscenarios))
    for i in range(nscenarios):
        R[:, i] = ip.expand_theory_data_vector_from_sqzd(PC[:, i])
    return R


# ---------------------------------------------------------------------------
# Build the mask and the full <-> sqzd index map. Must run before
# set_data and set_inv_cov: both compact through index_sqzd_.
#
# Stages:
#   read column 1 of the mask file (like.Ndata rows)
#     -> validate: every entry is 0 or 1 (after the +1e-13
#        float-to-int rounding guard)
#     -> zero the blocks of probes disabled by init_probes: the file
#        mask and the like.* probe flags both gate an entry
#     -> ndata_sqzd_ = number of surviving 1s (must be > 0)
#     -> index_sqzd_(i) = running count of 1s before i, -1 if masked
#
# The probe-flag zeroing walks the sizes/starts<N,M>(ord) blocks, so
# the mask file always carries the full M-probe layout even when some
# probes are disabled.
# ---------------------------------------------------------------------------
def IP_set_mask(self: IP, N: int, M: int, mask_filename: str, ord: np.ndarray) -> None:
    """Read the mask (column 1 of the file, like.Ndata rows of 0 or 1), zero the blocks of disabled probes, and build
    the map from the full to the squeezed layout.

    Translates: cosmolike/generic_interface.hpp#cosmolike_interface::IP::set_mask (3ab49b0)

    Parameters: self, the IP instance; N, 0 (real) or 1 (Fourier); M, 3 or 6; mask_filename, the mask file; ord, the
        block ordering (M ints).
    Returns: nothing.
    """
    # The messages, and like.Ndata must be set (header lines 1680-1689).
    debug1 = "{}: mask file {} left {} non-masked elements after masking"
    errleii = "logical error, internal inconsistent"
    fname = "IP::set_mask"
    errornset = "{}: {} not set (?ill-defined) prior to this function call"
    errorndp = "{}: mask file {} left no data points after masking"
    errorim = "{}: inconsistent mask"
    if not (structs.like.Ndata > 0):
        log.spdlog_critical(errornset, fname, "like.Ndata"); raise SystemExit(1)

    # The mask, read from column 1, each 0 or 1 after the 1e-13 guard (header lines 1691-1705).
    self.ndata_ = structs.like.Ndata
    self.mask_ = np.empty(self.ndata_, dtype=np.int32)
    self.mask_filename_ = mask_filename

    table = read_table(mask_filename)
    if int(table.shape[0]) != self.ndata_:
        log.spdlog_critical(errorim, fname); raise SystemExit(1)

    for i in range(self.ndata_):
        self.mask_[i] = int(table[i, 1]+1e-13)
        if not (0 == self.mask_[i] or 1 == self.mask_[i]):
            log.spdlog_critical(errorim, fname); raise SystemExit(1)

    # The blocks of disabled probes zeroed (header lines 1707-1754); the C++ writes 0.0 into the int mask for
    # gk, ks, kk.
    sizes = compute_data_vector_Mx2pt_N_sizes(N, M)
    start = compute_data_vector_Mx2pt_N_starts(N, M, ord)
    if 0 == structs.like.probe[structs.PROBE_SS]:
        A = int(start[0])
        B = A + int(sizes[0])
        for i in range(A, B):
            self.mask_[i] = 0
    if 0 == structs.like.probe[structs.PROBE_GS]:
        A = int(start[1])
        B = A + int(sizes[1])
        for i in range(A, B):
            self.mask_[i] = 0
    if 0 == structs.like.probe[structs.PROBE_GG]:
        A = int(start[2])
        B = A + int(sizes[2])
        for i in range(A, B):
            self.mask_[i] = 0
    if 6 == M:
        if 0 == structs.like.probe[structs.PROBE_GK]:
            A = int(start[3])
            B = A + int(sizes[3])
            for i in range(A, B):
                self.mask_[i] = 0.0
        if 0 == structs.like.probe[structs.PROBE_KS]:
            A = int(start[4])
            B = A + int(sizes[4])
            for i in range(A, B):
                self.mask_[i] = 0.0
        if 0 == structs.like.probe[structs.PROBE_KK]:
            A = int(start[5])
            B = A + int(sizes[5])
            for i in range(A, B):
                self.mask_[i] = 0.0

    # The count of 1s (arma::accu), which must be positive (header lines 1756-1761).
    self.ndata_sqzd_ = int(np.sum(self.mask_))
    if not (self.ndata_sqzd_ > 0):
        log.spdlog_critical(errorndp, fname, mask_filename); raise SystemExit(1)

    log.spdlog_debug(debug1, fname, mask_filename, self.ndata_sqzd_)

    # The map to the squeezed layout, -1 where masked (header lines 1763-1780).
    self.index_sqzd_ = np.empty(self.ndata_, dtype=np.int32)
    j = 0
    for i in range(self.ndata_):
        if self.get_mask(i) > 0:
            self.index_sqzd_[i] = j
            j += 1
        else:
            self.index_sqzd_[i] = -1
    if j != self.ndata_sqzd_:
        log.spdlog_critical("{}: {} mask operation", fname, errleii); raise SystemExit(1)
    self.is_mask_set_ = True


IP.set_mask = IP_set_mask

# }  // namespace cosmolike_interface, #endif // HEADER GUARD (header lines 1782-1783)


# ---------------------------------------------------------------------------
# generic_interface.cpp (C lines 1-1844).
# ---------------------------------------------------------------------------

# std::isnan: no compile w/ -O3 or -fast-math stackoverflow.com/a/47703550/2472169

# The file's format strings (C lines 16-28).
errbegins = "Begins Execution"
errends = "Ends Execution"
errleii = "logical error, internal inconsistent"
erriiwz = "incompatible input vector with size = "
errnanit = "NaN found on interpolation table"
errnance = "common error if `params_values.get(p, None)` return None"
errnance2 = "{}: NaN found on index {} ({})."
errorns = "{}: {}={} not supported (max={})"
errorns2 = "{}: {} = {} not supported"
debugsel = "{}: {} = {} selected."
errornset = "{}: {} not set (?ill-defined) prior to this function call"
errorsz1d = "{}: {} {} (!= {})"
erroric0 = "{}: {} incompatible input"

force_cache_update_test = 0  # static const int (C line 30)

# The type aliases (C lines 32-34), for hints; `using spdlog::info, debug, critical` (C lines 35-37) are
# log.spdlog_info, log.spdlog_debug, log.spdlog_critical.
vector = np.ndarray
matrix = np.ndarray
cube = np.ndarray
# Interface functions take and return arma types (arma::Col, arma::Mat,
# arma::Cube); the carma headers pulled in by generic_interface.hpp
# convert them to and from numpy arrays at the pybind11 boundary.

# namespace cosmolike_interface { (C line 42): this module.


# ---------------------------------------------------------------------------
# AUX FUNCTIONS (PRIVATE)
# ---------------------------------------------------------------------------
# Ask the linked OpenBLAS to run BLAS matrix operations on one thread
# while CosmoLike's explicit OpenMP loops use the requested number of
# workers.
#
# Armadillo sends matrix products, eigenvalue calculations and inversions
# to BLAS/LAPACK. OpenBLAS can start its own workers there, independently
# of CosmoLike's parallel loops. Besides oversubscribing the machine, its
# threaded factorization has produced incorrect cluster covariance
# inverses.
#
# Set the OpenBLAS limit directly: an OpenMP build of OpenBLAS need not
# obey OPENBLAS_NUM_THREADS. How long the limit lasts depends on the
# build:
#   pthreads build - it stays at one until changed again.
#   OpenMP build   - (pinned by Cocoa's macOS conda environment) every
#     BLAS call outside a parallel region resizes the team to
#     omp_get_max_threads(), capped at the value that function had when
#     OpenBLAS was loaded (num_cpu_avail in OpenBLAS's common_thread.h).
#     After set_omp_threads(n) the next BLAS call therefore sizes its
#     team to min(n, load-time value): BLAS stays serial only when
#     OMP_NUM_THREADS was 1 at load (the Cocoa default). The dense
#     algebra call sites therefore also hold a ScopedSerialAlgebra
#     guard (generic_interface.hpp), which caps omp_get_max_threads()
#     at one for the factorization scope and restores the team after.
# dlsym finds the function in the loaded libraries without requiring an
# OpenBLAS-specific link symbol when another BLAS backend is used.
#
# Called during interface initialization, when choosing the OpenMP team,
# and before either covariance inversion. The latter call reasserts the
# limit if another library has changed it since initialization.
#
# Cache invalidation:
# the function address is looked up once; loaded BLAS libraries remain
# installed for the lifetime of the interface.
# ---------------------------------------------------------------------------
_set_blas_single_threaded_set_threads = None  # static const blas_thread_setter set_threads (C lines 96-98)
_set_blas_single_threaded_set_threads_init = False  # whether the static was initialized (C++ does it on first call)


def set_blas_single_threaded() -> None:
    """Ask the linked OpenBLAS for one thread, if its openblas_set_num_threads can be found in the loaded libraries.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_blas_single_threaded (3ab49b0)

    dlsym(RTLD_DEFAULT, name) is ctypes' lookup in the process's global symbol table (`ctypes.CDLL(None)`); an
    OpenBLAS loaded privately (as NumPy's bundled one, under a prefixed name) is not found, as dlsym would not find it.

    Parameters: none. Returns: nothing; changes the linked OpenBLAS thread limit, when available.
    """
    global _set_blas_single_threaded_set_threads, _set_blas_single_threaded_set_threads_init

    # The address returned by dlsym is callable as a function taking one
    # integer (the thread limit) and returning no value.
    # (C lines 93-98: the static is looked up once.)
    if not _set_blas_single_threaded_set_threads_init:
        try:
            _set_blas_single_threaded_set_threads = ctypes.CDLL(None).openblas_set_num_threads
            _set_blas_single_threaded_set_threads.argtypes = [ctypes.c_int]
            _set_blas_single_threaded_set_threads.restype = None
        except AttributeError:
            _set_blas_single_threaded_set_threads = None  # dlsym returns nullptr
        _set_blas_single_threaded_set_threads_init = True
    set_threads = _set_blas_single_threaded_set_threads

    # A different BLAS backend need not provide this OpenBLAS entry point.
    # (C lines 100-103)
    if set_threads is not None:
        set_threads(1)


# The C library's strtod, as parse_double_or_throw uses it: leading whitespace, then the longest prefix that is a
# decimal or hexadecimal float, an infinity, or a NaN (case-insensitive). A private helper for C's library call.
_strtod_re = re.compile(
    r"[ \t\n\v\f\r]*"
    r"([+-]?(?:"
    r"0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)(?:[pP][+-]?[0-9]+)?"
    r"|(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
    r"|[iI][nN][fF](?:[iI][nN][iI][tT][yY])?"
    r"|[nN][aA][nN](?:\([0-9A-Za-z_]*\))?"
    r"))")


def _strtod(s: str) -> tuple:
    """C's strtod: (value, number of characters consumed, errno), with errno = ERANGE on overflow (a finite literal
    whose value is infinite). C's strtod also sets ERANGE on underflow; that case is not modeled, since its only
    reader here tests ERANGE together with a non-finite value.
    """
    m = _strtod_re.match(s)
    if m is None:
        return (0.0, 0, 0)
    text = m.group(1)
    body = text.lstrip("+-")
    if body[:2] in ("0x", "0X"):
        v = float.fromhex(text)
    elif body[:1] in ("n", "N"):
        v = float("-nan") if text.startswith("-") else float("nan")
    else:
        v = float(text)
    err = 0
    if math.isinf(v) and body[:1] not in ("i", "I"):
        err = ERANGE
    return (v, m.end(1), err)


# ---------------------------------------------------------------------------
# Parse one whitespace-trimmed token as a double, accepting underflow and
# rejecting overflow.
#
# Cosmolike covariance and data-vector tables routinely contain entries
# well below DBL_MIN (~2.2e-308), e.g. deep-tail covariance off-diagonals
# or noise-model entries pre-multiplied by tiny prefactors. Such values are
# numerically fine: they round to a subnormal or to 0.0, which is exactly
# what the downstream Cholesky / matrix-vector code expects. std::stod and
# std::stold throw std::out_of_range on any ERANGE, with no distinction
# between
#
#     (a) overflow  -> result is +/-HUGE_VAL, truly unusable, rejected here;
#     (b) underflow -> result is a finite subnormal or 0.0, perfectly safe;
#
# under which a table holding a legitimate 1e-320 aborts the run before a
# single likelihood is evaluated. std::strtod keeps the two cases apart:
# errno is set on either range error, and std::isfinite(v) is false for
# +/-HUGE_VAL and NaN but true for every normal, subnormal and zero value,
# so only the non-finite branch is treated as fatal.
#
# Implementation notes:
#   - errno must be cleared before the call. strtod sets errno on range
#     errors but never clears it, so a stale ERANGE from elsewhere would
#     otherwise be misattributed to this parse.
#   - end == tok.c_str() is the canonical "no digits consumed" check;
#     this catches empty tokens, pure whitespace, and garbage like "abc".
#   - Tokens like "nan" and "inf" parse without a range error, so they
#     come back as NaN or +/-inf rather than being rejected; a caller
#     that must exclude them needs its own isfinite check.
#
# Error behavior: throws std::runtime_error when the token contains no
# numeric prefix (strtod consumes zero characters) or on overflow
# (errno == ERANGE with a non-finite result).
# ---------------------------------------------------------------------------
def parse_double_or_throw(tok: str) -> float:
    """Parse one token as a double, accepting underflow and rejecting overflow; raises RuntimeError (C++'s
    std::runtime_error) when no number can be read or on overflow.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::parse_double_or_throw (3ab49b0)

    Parameters: tok, the token to parse.
    Returns: the parsed double; underflowed input comes back as subnormal or 0.0.
    """
    # strtod with errno cleared first; end is the number of characters consumed (C lines 149-151).
    errno = 0
    v, end, errno = _strtod(tok)

    # No numeric prefix, or overflow (C lines 153-161).
    if end == 0:
        raise RuntimeError(
            "read_table: cannot parse '{}' as double".format(tok))
    if errno == ERANGE and not math.isfinite(v):
        raise RuntimeError(
            "read_table: range error parsing '{}' (non-finite)".format(tok))
    return v


# ---------------------------------------------------------------------------
# Read a whitespace-delimited numeric ASCII table into an arma matrix.
#
# Stages:
#   1. Slurp the whole file into one string (single read).
#   2. Split into lines; drop lines starting with "#".
#   3. Tokenize the first line to fix the column count, then parse the
#      remaining lines in parallel (OpenMP) with parse_double_or_throw.
#
# Validation / error behavior: critical() + exit(1) when the file cannot be
# opened, is empty, or a row disagrees with the first-row column count;
# parse_double_or_throw throws std::runtime_error on unparsable or
# overflowing tokens (underflow to subnormal/zero is accepted). Only a
# first-row error reaches the caller as an exception: later rows parse
# inside the OpenMP loop, where an uncaught throw terminates the process.
# ---------------------------------------------------------------------------
_read_table_space = " \t\n\v\f\r"  # boost::trim's whitespace (std::isspace in the C locale)
_READ_TABLE_VERSION = 1  # not in the C: the version of read_table's binary copies (pycosmolike/npyio.py),
#                         raised when its parsing changes


def read_table(file_name: str) -> np.ndarray:
    """Read a whitespace-delimited numeric ASCII table (lines starting with # skipped) into a matrix.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::read_table (3ab49b0)

    The file is read as bytes (Latin-1, no newline translation), as the C++ reads it. boost::split with
    token_compress_on is a split on runs of the delimiters.

    Parameters: file_name, the path of the ASCII table.
    Returns: an (nrows x ncols) array of the parsed values.
    """
    if npyio.active():  # the NPY path (not in the C): the table from its binary copy, or parsed below and copied
        return npyio.cached_table("read_table", _READ_TABLE_VERSION, file_name, read_table)

    # The file opened (C lines 188-192).
    try:
        input_file = open(file_name, "r", encoding="latin-1", newline="")
    except OSError:
        log.spdlog_critical("{}: file {} cannot be opened", "read_table", file_name)
        raise SystemExit(1)

    # --------------------------------------------------------
    # Read the entire file into memory
    # --------------------------------------------------------
    # (C lines 198-214)
    tmp = input_file.read()

    input_file.close()

    if len(tmp) == 0:
        log.spdlog_critical("{}: file {} is empty", "read_table", file_name)
        raise SystemExit(1)

    if accel.USE_NUMBA:  # the fast path (not in the C): the same values for a plain numeric table, or None
        result = _read_table_fast(tmp)
        if result is not None:
            return result

    # --------------------------------------------------------
    # Second: Split file into lines
    # --------------------------------------------------------
    # (C lines 220-227; lines.reserve(50000) needs nothing)
    lines = []

    tmp = tmp.strip("\t ")

    tmp = tmp.strip("\n")

    lines = re.split("[\n]+", tmp)

    # Erase comment/blank lines
    # (C lines 229-234)
    # `cosmolike/generic_interface.cpp`, suspected bug 3: a comment line indented by a space is not recognized.
    def check(mystr: str) -> bool:
        return mystr.startswith("#")
    lines = [s for s in lines if not check(s)]

    # --------------------------------------------------------
    # Third: Split line into words
    # --------------------------------------------------------
    # (C lines 240-241)
    result = np.zeros((0, 0))
    ncols = 0

    # first line (C lines 243-262)
    # Suspected bug (see the page): a file of comment lines only leaves `lines` empty, and lines[0] is read anyway;
    # undefined in C++, an IndexError here (`cosmolike/generic_interface.cpp`, suspected bug 3).
    words = []

    lines[0] = lines[0].lstrip(_read_table_space)
    lines[0] = lines[0].rstrip(_read_table_space)

    words = re.split("[ \t]+", lines[0])

    ncols = len(words)

    result = np.empty((len(lines), ncols))

    for j in range(ncols):
        result[0, j] = parse_double_or_throw(words[j])

    # OpenMP: parallel for schedule(static) over i (C line 264); the loop runs in order.
    # `cosmolike/generic_interface.cpp`, known limitation 1: in the C++, a parse error here is thrown inside the OpenMP
    # loop and ends the process without the message; here the RuntimeError reaches the caller.
    for i in range(1, len(lines)):
        words = []

        lines[i] = lines[i].lstrip(_read_table_space)
        lines[i] = lines[i].rstrip(_read_table_space)

        words = re.split("[ \t]+", lines[i])

        if len(words) != ncols:
            log.spdlog_critical("{}: file {} is not well formatted"
                                " (regular table required)",
                                "read_table",
                                file_name
                                )
            raise SystemExit(1)

        for j in range(ncols):
            result[i, j] = parse_double_or_throw(words[j])

    return result


def _fill_table_checked(table: np.ndarray, nk: int, nz: int, io_log10k: np.ndarray | None, io_z: np.ndarray | None,
                        io_lnP: np.ndarray) -> bool:
    """Not in the C: the setters' copy of a ln P table (set_linear_power_spectrum, set_non_linear_power_spectrum,
    set_linear_power_spectrum_cb) as array operations, the same values: table[i][j] = io_lnP[i*nz + j], and with the
    axes, table[i][nz] = io_log10k[i], table[nk][j] = io_z[j]. Returns False, writing nothing, when an input holds a
    NaN, which the setters' loops then report.
    """
    lnP = np.asarray(io_lnP)[:nk*nz]
    if (np.any(np.isnan(lnP)) or (io_log10k is not None and np.any(np.isnan(np.asarray(io_log10k)[:nk])))
            or (io_z is not None and np.any(np.isnan(np.asarray(io_z)[:nz])))):
        return False
    if io_log10k is not None:
        table[:nk, nz] = np.asarray(io_log10k)[:nk]
    if io_z is not None:
        table[nk, :nz] = np.asarray(io_z)[:nz]
    table[:nk, :nz] = lnP.reshape(nk, nz)
    return True


_read_table_fast_chars = b"0123456789.eE+- \t\n"


def _read_table_fast(text: str) -> np.ndarray | None:
    """Not in the C: read_table's result for a plain numeric table, parsed by NumPy in one call instead of token by
    token, or None when the text is not one, and read_table then parses it as the C++ does.

    Taken only when every line that is not a comment (a line whose first character is #) holds nothing but decimal
    numbers ([0-9.eE+-]) separated by spaces and tabs, no line is blank but for spaces and tabs, and every line has
    the first line's number of fields; NumPy's parser (np.fromstring) must then read exactly that many values, all
    finite. For such a text read_table's tokens are the same, each one a whole decimal literal that strtod consumes
    entirely, and both parsers round correctly, so the values are the same (checked value by value on the data
    challenge's tables, tests/test_kernels.py); anything else (garbage after a number, overflow, NaN, other
    whitespace) goes to the plain path, which reads or rejects it as the C++ does.

    text: the file's contents, as read_table reads them. Returns the (nrows x ncols) table, or None.
    """
    # The comment lines (a # at the start of a line, after read_table's strip of tabs and spaces) cut out; a # anywhere
    # else is left to the plain path.
    text = text.strip("\t ").strip("\n")
    if "#" in text:
        pieces = []
        pos = 0  # start of the text not yet kept
        hit = text.find("#")
        while hit >= 0:
            if hit > 0 and text[hit - 1] != "\n":
                return None
            end = text.find("\n", hit)
            pieces.append(text[pos:hit])
            pos = len(text) if end < 0 else end + 1
            hit = text.find("#", pos)
        pieces.append(text[pos:])
        text = "".join(pieces)
    data = text.encode("latin-1")
    del text
    if len(data) == 0 or data.translate(None, _read_table_fast_chars):
        return None

    # The fields of each line counted in one pass (a Numba kernel), then NumPy's parser over the whole text.
    nrows, ncols = _read_table_fields_nb(np.frombuffer(data, dtype=np.uint8))
    if nrows <= 0:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            values = np.fromstring(data, dtype=np.float64, sep=" ")
    except ValueError:  # NumPy stops at a field it cannot read whole (garbage after a number)
        return None
    if values.size != nrows*ncols or not np.all(np.isfinite(values)):
        return None
    return values.reshape(nrows, ncols)


@accel.njit
def _read_table_fields_nb(b):
    """The rows and columns of a table of fields separated by spaces and tabs, lines by newlines, for
    _read_table_fast: (nrows, ncols) when every line that is not empty has the first such line's number of fields,
    else (-1, -1) (also for a line of spaces and tabs only, which read_table would keep and reject).

    Parameters: b, the text's bytes (uint8). Returns: (nrows, ncols).
    """
    nrows = 0
    ncols = -1
    fields = 0
    chars = 0
    blank = True  # the previous character is a space, a tab, or a newline (or the text starts)
    for i in range(b.size + 1):
        c = b[i] if i < b.size else 10
        if c == 10:
            if chars > 0:
                if fields == 0:
                    return -1, -1
                if ncols < 0:
                    ncols = fields
                elif fields != ncols:
                    return -1, -1
                nrows += 1
            fields = 0
            chars = 0
            blank = True
        elif c == 32 or c == 9:
            chars += 1
            blank = True
        else:
            chars += 1
            if blank:
                fields += 1
            blank = False
    if nrows == 0:
        return -1, -1
    return nrows, ncols


# C++'s std::stoi, as get_baryon_sim_name_and_tag uses it: leading whitespace, an optional sign, and the digits that
# follow; ValueError for std::invalid_argument (no digits), OverflowError for std::out_of_range. A private helper
# for C++'s library call.
_stoi_re = re.compile(r"[ \t\n\v\f\r]*([+-]?[0-9]+)")


def _stoi(s: str) -> int:
    m = _stoi_re.match(s)
    if m is None:
        raise ValueError("stoi")
    v = int(m.group(1))
    if v < -2**31 or v > 2**31 - 1:
        raise OverflowError("stoi")
    return v


# ---------------------------------------------------------------------------
# Normalize a user-facing baryon-simulation label into (name, tag).
#
# Stages: trim and lowercase; restore the canonical family spelling
# (owls_AGN, BAHAMAS, HzAGN, TNG) and translate the legacy temperature
# suffixes into numeric tags (owls_AGN: _t80/_t85/_t87 -> 1/2/3;
# BAHAMAS: _t78/_t76/_t80 -> 1/2/3); split at the last "-" into name and
# integer tag; a label without "-" gets tag = 1.
#
# Validation: more than one "-" is rejected with critical() + exit(1)
# (the two-dash range syntax is expanded earlier, by the two-argument
# BaryonScenario::set_scenarios only).
# ---------------------------------------------------------------------------
def get_baryon_sim_name_and_tag(sim: str) -> tuple:
    """Normalize a baryon-simulation label into (name, tag): trimmed, lowercased, the family's spelling restored,
    the legacy temperature suffixes made tags, and split at the last "-".

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::get_baryon_sim_name_and_tag (3ab49b0)

    Parameters: sim, the scenario label from Python, case-insensitive (e.g. "owls_agn_t80").
    Returns: (name, tag), e.g. ("owls_AGN", 1).
    """
    fname = "get_baryon_sim_name_and_tag"
    # Desired Convention:
    # (1) Python input: not be case sensitive
    # (2) simulation names only have "_" as deliminator, e.g., owls_AGN.
    # (3) simulation IDs are indicated by "-", e.g., antilles-1.
    # (C lines 322-329)
    sim = sim.strip("\t ")
    sim = sim.lower()

    # Count occurrences of - (dashes) (C lines 331-343)
    pos = 0
    count = 0
    tmp = sim
    while True:
        pos = tmp.rfind("-")
        if pos == -1:
            break
        tmp = tmp[0:pos]
        count += 1
    if count > 1:
        log.spdlog_critical("{}: Scenario {} not supported (too many dashes)", fname, sim)
        raise SystemExit(1)

    # The family's spelling and the legacy tags (C lines 345-362).
    if sim.rfind("owls_agn") != -1:
        sim = sim.replace("owls_agn", "owls_AGN")
        sim = sim.replace("_t80", "-1")
        sim = sim.replace("_t85", "-2")
        sim = sim.replace("_t87", "-3")
    elif sim.rfind("bahamas") != -1:
        sim = sim.replace("bahamas", "BAHAMAS")
        sim = sim.replace("_t78", "-1")
        sim = sim.replace("_t76", "-2")
        sim = sim.replace("_t80", "-3")
    elif sim.rfind("hzagn") != -1:
        sim = sim.replace("hzagn", "HzAGN")
    elif sim.rfind("tng") != -1:
        sim = sim.replace("tng", "TNG")

    # The name and the tag, split at the last "-" (C lines 364-376).
    name = ""
    tag = 0
    if sim.rfind('-') != -1:
        pos = sim.rfind('-')
        name = sim[0:pos]
        tag = _stoi(sim[pos + 1:])
    else:
        name = sim
        tag = 1

    return (name, tag)


# ---------------------------------------------------------------------------
# INIT FUNCTIONS
# ---------------------------------------------------------------------------
# How a likelihood option reaches the C kernels (representative rows;
# each project's interface.cpp binds the python names):
#
#   yaml option      -> init_* here            -> C struct field
#                                              -> consumer
#   probe            -> init_probes            -> like.probe[PROBE_SS]..kk
#                       -> gates every Mx2pt block (the hpp templates)
#   n_theta, theta_* -> init_binning_real_space-> Ntable.Ntheta/vt[]
#                       -> real-space kernels (cosmo2D.c)
#   accuracyboost    -> init_accuracy_boost    -> Ntable.N_a/N_ell/...
#                       -> every interpolation-table resolution
#   lmax             -> init_ntable_lmax       -> Ntable.LMAX
#                       -> Legendre sums (cosmo2D.c)
#   mask/cov/data    -> init_data_Mx2pt_N      -> IP singleton
#                       -> IP::get_chi2
#   lens/source file -> init_redshift_distributions_from_files
#                       -> redshift.*_zdist_table -> redshift_spline.c
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Reset every Cosmolike global struct to a defined startup state.
#
# First asks OpenBLAS for one thread (set_blas_single_threaded) and loads
# the spdlog verbosity from the environment (SPDLOG_LEVEL). Then zeroes
# every like.probe[] slot (ss, gs, gg, gk, kk, ks and the tSZ slots) and
# the Fourier binning (like.Ncl, like.lrange), runs the reset_*_struct
# family (redshift, nuisance, cosmology, tomo, Ntable, like, cmb), and
# sets the defaults like.adopt_limber[LIMBER_GG] = 0,
# like.adopt_limber[LIMBER_GS] = 1 and pdeltaparams.runmode = "Halofit".
# The cluster probe flags (cluster.probe[]) are reset by reset_cluster
# (generic_interface_cluster.cpp), not here.
#
# Runs once, before any other init_/set_ call, so later writes land on a
# defined state.
# ---------------------------------------------------------------------------
def initial_setup() -> None:
    """Reset every CosmoLike global structure to a defined startup state, after asking OpenBLAS for one thread and
    loading spdlog's levels from the environment.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::initial_setup (3ab49b0)

    Parameters: none. Returns: nothing.
    """
    # BLAS, the log levels (C lines 434-437).
    fname = "initial_setup"
    set_blas_single_threaded()
    log.spdlog_cfg_load_env_levels()
    log.spdlog_debug("{}: {}", fname, errbegins)

    # every probe off; init_probes and init_probes_cluster turn them on
    # (C lines 439-446)
    for i in range(structs.NPROBES):
        structs.like.probe[i] = 0

    structs.like.Ncl = 0
    structs.like.lrange[structs.RANGE_MIN] = 0
    structs.like.lrange[structs.RANGE_MAX] = 0

    # reset bias - pretty important to setup variables to zero or 1 via reset
    # (C lines 448-455)
    structs.reset_redshift_struct()
    structs.reset_nuisance_struct()
    structs.reset_cosmology_struct()
    structs.reset_tomo_struct()
    structs.reset_Ntable_struct()
    structs.reset_like_struct()
    structs.reset_cmb_struct()

    # The defaults (C lines 457-463); memcpy of the string with its terminator is an assignment.
    structs.like.adopt_limber[structs.LIMBER_GG] = 0
    structs.like.adopt_limber[structs.LIMBER_GS] = 1

    mode = "Halofit"
    structs.pdeltaparams.runmode = mode
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Set Ntable.LMAX, the highest multipole of the 2D projection tables, and
# bump Ntable.random so every table keyed on it rebuilds.
# ---------------------------------------------------------------------------
def init_ntable_lmax(lmax: int) -> None:
    """Set Ntable.LMAX and redraw Ntable.random.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_ntable_lmax (3ab49b0)

    Parameters: lmax, the new Ntable.LMAX. Returns: nothing.
    """
    # (C lines 484-490)
    fname = "init_ntable_lmax"
    log.spdlog_debug("{}: {}", fname, errbegins)
    structs.Ntable.LMAX = lmax
    structs.Ntable.random = RandomNumber.get_instance().get()  # update cache
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Set the internal coarse ell grid of the Limber C_l tables.
#
# The C_ss, C_gs, C_gk and C_ks tables keep Ntable.N_ell[NODES_DENSE] nodes with
# linear interpolation (the real-space Legendre sums interpolate
# ~100k multipoles through the vectorized gather fill), but their
# construction cost is N_ell x N_pairs Limber quadratures. Those
# spectra are smooth in ln l, so the exact quadrature runs on this
# coarse grid and a cubic spline upsamples to the unchanged N_ell
# nodes at cache-build time. The same knob coarsens the ell axis of
# the dC_X/dlnk scale-cut tables (their ln k axis has its own knob,
# init_ntable_dcx_dlnk_nlnk_internal). 0 disables the trick (exact
# quadrature at every node): the A/B switch for validation. Galaxy
# clustering never uses it (BAO wiggles; see C_gg_tomo_limber).
#
#
# init_accuracy_boost (the catch-all) also scales this knob from its
# first-boost-call baseline; calling this setter afterwards
# overwrites the boosted value.
# Cache invalidation:
# bumps Ntable.random so every table rebuilds.
# ---------------------------------------------------------------------------
def init_ntable_ell_internal(nell_internal: int) -> None:
    """Set Ntable.N_ell[NODES_COARSE], the coarse ell grid of the Limber C_l tables (0 = exact), and redraw
    Ntable.random.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_ntable_ell_internal (3ab49b0)

    Parameters: nell_internal, the coarse node count (4 <= n <= Ntable.N_ell[NODES_DENSE]), or 0 for exact.
    Returns: nothing.
    """
    # The check, the store, the cache key (C lines 522-534).
    fname = "init_ntable_ell_internal"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if (nell_internal != 0 and
            (nell_internal < 4 or nell_internal > structs.Ntable.N_ell[structs.NODES_DENSE])):
        log.spdlog_critical("{}: nell_internal = {} not 0 and outside [4, {}]",
                            fname, nell_internal, structs.Ntable.N_ell[structs.NODES_DENSE])
        raise SystemExit(1)
    structs.Ntable.N_ell[structs.NODES_COARSE] = nell_internal
    structs.Ntable.random = RandomNumber.get_instance().get()  # update cache
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Set the internal coarse ln k grid of the dC_X/dlnk scale-cut tables.
#
# The (ln k, ln l) tables in cosmo2D_scuts.c cost one exact
# single-node Limber evaluation per entry. When a coarse axis is
# active, the exact evaluations run on the coarse nodes and a
# tensor-product bicubic (spline2d_upsample_uniform, basics.c) fills
# the unchanged dense table. This knob coarsens the ln k axis; the
# ell axis follows Ntable.N_ell[NODES_COARSE]. The ln k direction carries
# the BAO wiggles of P(k); the default (128 of the 256-node grid)
# keeps the measured response error at or below what the retired
# fixed quadrature imposed (max |dRF| 5.9e-3, medians ~1e-6) at
# twice the refill speed. 0 = exact: the A/B switch.
#
#
# init_accuracy_boost (the catch-all) also scales this knob from its
# first-boost-call baseline; calling this setter afterwards
# overwrites the boosted value.
# Cache invalidation:
# bumps Ntable.random so every table rebuilds.
# ---------------------------------------------------------------------------
def init_ntable_dcx_dlnk_nlnk_internal(nlnk_internal: int) -> None:
    """Set Ntable.dCX_dlnk_nlnk[NODES_COARSE], the coarse ln k grid of the dC_X/dlnk scale-cut tables (0 = exact),
    and redraw Ntable.random.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_ntable_dcx_dlnk_nlnk_internal (3ab49b0)

    Parameters: nlnk_internal, the coarse ln k node count (4 <= n <= Ntable.dCX_dlnk_nlnk[NODES_DENSE]), or 0.
    Returns: nothing.
    """
    # The check, the store, the cache key (C lines 565-579).
    fname = "init_ntable_dcx_dlnk_nlnk_internal"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if (nlnk_internal != 0 and
            (nlnk_internal < 4 or
             nlnk_internal > structs.Ntable.dCX_dlnk_nlnk[structs.NODES_DENSE])):
        log.spdlog_critical("{}: nlnk_internal = {} not 0 and outside [4, {}]",
                            fname, nlnk_internal, structs.Ntable.dCX_dlnk_nlnk[structs.NODES_DENSE])
        raise SystemExit(1)
    structs.Ntable.dCX_dlnk_nlnk[structs.NODES_COARSE] = nlnk_internal
    structs.Ntable.random = RandomNumber.get_instance().get()  # update cache
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Set Ntable.N_M[NODES_COARSE], the coarse mass-grid knob of the
# sigma^2(M) halo-model table (0 = exact on every dense node).
#
# No code reads this value: sigma2_fields_build (cosmo3D.c) computes
# sigma^2(M, a) by FFTLog and tabulates it at the ln M spacing set by
# Ntable.N_M[NODES_DENSE], so the setting changes no table value (the
# Ntable.random bump below still forces a rebuild). The setter only
# validates and stores it.
#
# init_accuracy_boost (the catch-all) also scales this knob from its
# first-boost-call baseline; calling this setter afterwards
# overwrites the boosted value.
#
# Cache invalidation:
# bumps Ntable.random so every table rebuilds.
# ---------------------------------------------------------------------------
def init_ntable_nm_internal(nm_internal: int) -> None:
    """Set Ntable.N_M[NODES_COARSE] (read by no code) and redraw Ntable.random.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_ntable_nm_internal (3ab49b0)

    Parameters: nm_internal, the coarse node count (4 <= n <= Ntable.N_M[NODES_DENSE]), or 0 for exact.
    Returns: nothing.
    """
    # The check, the store, the cache key (C lines 606-618).
    fname = "init_ntable_nm_internal"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if (nm_internal != 0 and
            (nm_internal < 4 or nm_internal > structs.Ntable.N_M[structs.NODES_DENSE])):
        log.spdlog_critical("{}: nm_internal = {} not 0 and outside [4, {}]",
                            fname, nm_internal, structs.Ntable.N_M[structs.NODES_DENSE])
        raise SystemExit(1)
    structs.Ntable.N_M[structs.NODES_COARSE] = nm_internal
    structs.Ntable.random = RandomNumber.get_instance().get()  # update cache
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Highest multipole of the halo-model IA satellite-alignment profile
# (halo.c ia_tables; Fortuna et al. 2021 use l <= 6): 2, 4 or 6.
#
# Cache invalidation:
# redraws Ntable.random, so every Ntable-keyed table rebuilds.
# ---------------------------------------------------------------------------
def init_ntable_halo_ia_lmax(halo_ia_lmax: int) -> None:
    """Set Ntable.halo_ia_lmax (2, 4, or 6) and redraw Ntable.random.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_ntable_halo_ia_lmax (3ab49b0)

    Parameters: halo_ia_lmax, 2, 4, or 6 (anything else stops the program). Returns: nothing.
    """
    # The check, the store, the cache key (C lines 634-644).
    fname = "init_ntable_halo_ia_lmax"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if halo_ia_lmax != 2 and halo_ia_lmax != 4 and halo_ia_lmax != 6:
        log.spdlog_critical("{}: halo_ia_lmax = {} (allowed: 2, 4, 6)", fname, halo_ia_lmax)
        raise SystemExit(1)
    structs.Ntable.halo_ia_lmax = halo_ia_lmax
    structs.Ntable.random = RandomNumber.get_instance().get()  # update cache
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Diagnostic read of the smoothed linear variance sigma_field^2(M,a).
# The FFTLog tables in cosmo3D.c integrate each field's spectrum at
# each scale factor. The field also chooses the mean density in the
# Lagrangian relation M = (4 pi/3) rho_field R^3.
#
# Cache invalidation:
# none here; the cached table rebuilds on cosmology.random /
# Ntable.random as usual.
# ---------------------------------------------------------------------------
def compute_sigma2(M: float, a: float, field: int) -> float:
    """The smoothed linear variance sigma_field^2(M, a), a diagnostic read of cosmo3D's table.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::compute_sigma2 (3ab49b0)

    Parameters: M, the halo mass in M_sun/h; a, the scale factor in [limits.a_min, 1]; field, 0 for total matter, 1
        for cold dark matter plus baryons.
    Returns: sigma_field^2(M, a), dimensionless. This diagnostic selection does not change halo statistics, which
        always use the cb field.
    """
    # (C lines 670-672)
    return cosmo3D.sigma2_field(M, a, field)


# ---------------------------------------------------------------------------
# Re-feed the loaded source and lens histograms through their sample
# setters. An n(z) selection that changes how the stored histograms are
# read (the reconstruction mode and factor, or the file conventions)
# must not wait for a lazy table rebuild: the curve, its endpoint
# support, the per-bin integration bounds and the fiducial lens means
# (the photo-z stretch pivot) all derive from the selection, and only
# the sample setters recompute every one of them together, invalidating
# dependent kernels through the redshift stamps. Samples that are not
# loaded yet are skipped, so calling this before any load changes nothing.
# ---------------------------------------------------------------------------
def reload_loaded_redshift_samples() -> None:
    """Re-feed the loaded source and lens histograms through set_source_sample and set_lens_sample; samples not yet
    loaded are skipped.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::reload_loaded_redshift_samples (3ab49b0)

    Parameters: none. Returns: nothing.
    """
    # One reload recipe serves both samples: index 0 is the source (shear)
    # sample, index 1 the lens (clustering) sample. Each keeps its own
    # tomographic bin count, histogram length and stored table.
    for sample in range(2):
        # --- 1. LOCATE THE STORED HISTOGRAM OF THIS SAMPLE ---

        # ntomo  - number of tomographic bins.
        # nzbins - number of redshift cells in each histogram column.
        # hist   - the table its loader stored: rows 0 .. ntomo-1 hold one
        #          density column per tomographic bin, and the extra row
        #          ntomo holds the z column shared by every bin.
        # (C lines 699-711)
        ntomo = (structs.redshift.shear_nbin if (sample == 0)
                 else structs.redshift.clustering_nbin)
        nzbins = (structs.redshift.shear_nzbins if (sample == 0)
                  else structs.redshift.clustering_nzbins)
        hist = (structs.redshift.shear_zdist_table if (sample == 0)
                else structs.redshift.clustering_zdist_table)

        # A sample that was never loaded has nothing to re-feed. The new
        # selection already sits in Ntable, so it simply takes effect when
        # this sample is loaded for the first time.
        # (C lines 713-718)
        if hist is None or ntomo == 0:
            continue

        # --- 2. REBUILD THE LOADER'S INPUT MATRIX FROM THE STORED TABLE ---

        # The sample setters expect the n(z) file layout: one row per
        # redshift cell, column 0 the z column, columns 1 .. ntomo the
        # tomographic densities. The stored table is the transpose of that,
        # so the copy swaps row and column roles cell by cell.
        #
        # The copy is also required for memory safety, not a convenience:
        # the setter releases its previous stored table before installing
        # the new one, so handing it pointers into `hist` would make it
        # read memory that the same call just freed.
        # (C lines 720-738)
        # `cosmolike/generic_interface.cpp`, suspected bug 1: the stored table has one row per bin of the sample that
        # was loaded, but hist[ntomo] takes the current bin count; after set_*_sample_size raised it, the row lies past
        # the table (undefined in C, an IndexError here).
        input = np.zeros((nzbins, ntomo + 1))
        for k in range(nzbins):
            input[k, 0] = hist[ntomo, k]  # the shared z column

            for i in range(ntomo):
                input[k, i + 1] = hist[i, k]  # bin i's density in cell k

        # --- 3. RELOAD THROUGH THE USUAL SAMPLE SETTER ---

        # The setter re-derives the curve under the current Ntable
        # selection, rewrites the endpoint support and per-bin projection
        # bounds, recomputes the fiducial lens means for the clustering
        # sample, and bumps the redshift stamp that every dependent kernel
        # watches - the same path a newly supplied histogram takes, so a
        # live selection change cannot leave any derived quantity behind.
        # (C lines 740-752)
        if sample == 0:
            set_source_sample(input)
        else:
            set_lens_sample(input)


# ---------------------------------------------------------------------------
# Select the histogram reconstruction without changing the default curve.
#
# 0 keeps the original midpoint interpolant. 1 prepares three, five or seven
# constant cells per input cell, then uses Akima for the final lookup.
# The preparation factor defines the model; accuracy boosts never scale it.
#
# A live switch must reload existing histograms: the two reconstructions
# have different endpoint support, per-bin integration bounds and lens
# means. The sample loaders restore those quantities and invalidate all
# dependent kernels through the redshift stamps, including on 1 -> 0
# and on a factor change with Akima still enabled.
# Called before loading any samples, this only records the selection.
# ---------------------------------------------------------------------------
def init_photoz_histogram_akima(enabled: int, preparation_factor: int = 3) -> None:
    """Select the n(z) histogram reconstruction (0 midpoint, 1 histogram + Akima, prepared 3, 5, or 7 times finer);
    on a change, redraw Ntable.random and reload the loaded samples.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_photoz_histogram_akima (3ab49b0)

    Parameters: enabled, 0 (midpoint) or 1 (histogram + Akima); preparation_factor, 3, 5, or 7, independent of
        accuracy boosts (the header's default 3).
    Returns: nothing.
    """
    # The checks (C lines 775-787).
    if enabled != 0 and enabled != 1:
        log.spdlog_critical(
            "photoz_histogram_akima = {}: expected 0 (midpoint) or 1 (Akima)",
            enabled)
        raise SystemExit(1)

    if (preparation_factor != 3 and preparation_factor != 5 and
            preparation_factor != 7):
        log.spdlog_critical("photoz_histogram_akima_factor = {}: expected 3, 5 or 7",
                            preparation_factor)
        raise SystemExit(1)

    # Unchanged: nothing to do (C lines 789-792).
    if (structs.Ntable.photoz_histogram_akima == enabled and
            structs.Ntable.photoz_histogram_akima_factor == preparation_factor):
        return

    # The store, the cache key, the reload (C lines 794-799).
    structs.Ntable.photoz_histogram_akima = enabled
    structs.Ntable.photoz_histogram_akima_factor = preparation_factor
    structs.Ntable.random = RandomNumber.get_instance().get()

    reload_loaded_redshift_samples()


# ---------------------------------------------------------------------------
# Select the n(z) ingestion conventions.
#
# Writes Ntable.photoz_interpolation_type, the n(z) stage-1 interpolant
# (0 = cspline, 1 = linear, 2+ = steffen), and
# Ntable.photoz_zmid_convention, the reading of the n(z) file z column
# (0 = Z_LOW left bin edges, values at cell centers z + dz/2; 1 = Z_MID
# sample points). The zmid convention also defines the histogram bin
# edges of the Akima reconstruction, so both readers key their caches
# on these values.
#
# A live change must not wait for those caches: it reloads existing
# histograms through the sample setters, so the curves, their endpoint
# support, the per-bin integration bounds and the fiducial lens means
# (the photo-z stretch pivot) all follow the new convention together,
# and the redshift stamps invalidate every dependent kernel. Unchanged
# values return without touching any cache.
# Called before loading any samples, this only records the selection.
# ---------------------------------------------------------------------------
def init_photoz_conventions(interpolation_type: int, zmid_convention: int) -> None:
    """Select the n(z) file conventions (the interpolant, the reading of the z column); on a change, redraw
    Ntable.random and reload the loaded samples.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_photoz_conventions (3ab49b0)

    Parameters: interpolation_type, 0 = cspline, 1 = linear, 2+ = steffen; zmid_convention, 0 = Z_LOW left edges,
        1 = Z_MID sample points.
    Returns: nothing.
    """
    # The checks (C lines 832-843).
    if interpolation_type < 0:
        log.spdlog_critical("photoz_interpolation = {}: expected 0 (cspline), 1 (linear) "
                            "or 2+ (steffen)", interpolation_type)
        raise SystemExit(1)

    if (zmid_convention != 0 and
            zmid_convention != 1):
        log.spdlog_critical("photoz_zmid = {}: expected 0 (Z_LOW left bin edges) or "
                            "1 (Z_MID sample points)", zmid_convention)
        raise SystemExit(1)

    # Unchanged: nothing to do (C lines 845-848).
    if (structs.Ntable.photoz_interpolation_type == interpolation_type and
            structs.Ntable.photoz_zmid_convention == zmid_convention):
        return

    # The store, the cache key, the reload (C lines 850-855).
    structs.Ntable.photoz_interpolation_type = interpolation_type
    structs.Ntable.photoz_zmid_convention = zmid_convention
    structs.Ntable.random = RandomNumber.get_instance().get()

    reload_loaded_redshift_samples()


# ---------------------------------------------------------------------------
# Set the C-FAST-PT internal (convolution) grid as a fraction of the output
# table: Ntable.FPT_internal_accuracy_boost = internal_boost. 1.0 keeps the
# two grids equal (the exact reference path); smaller values run the FFTLog
# convolutions on fewer points and cubic-spline upsample onto the output
# table (see pt_cfastpt.c: fpt_regrid).
#
# Cache invalidation:
# bumps Ntable.random.
#
# Validation: internal_boost > 0, else critical() + exit(1).
#
#
# init_accuracy_boost (the catch-all) also scales this knob from its
# first-boost-call baseline; calling this setter afterwards
# overwrites the boosted value.
# ---------------------------------------------------------------------------
def init_fpt_internal_boost(internal_boost: float) -> None:
    """Set Ntable.FPT_internal_accuracy_boost, C-FAST-PT's internal grid as a fraction of the output table, and
    redraw Ntable.random.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_fpt_internal_boost (3ab49b0)

    Parameters: internal_boost, the internal-grid fraction of the output grid (> 0). Returns: nothing.
    """
    # The check, the store, the cache key (C lines 888-898).
    fname = "init_fpt_internal_boost"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if not (internal_boost > 0):
        log.spdlog_critical("{}: invalid internal_boost = {}", fname, internal_boost)
        raise SystemExit(1)
    structs.Ntable.FPT_internal_accuracy_boost = internal_boost
    structs.Ntable.random = RandomNumber.get_instance().get()  # update cache
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# The unboosted NL_Nchi and the last global accuracy boost, shared by
# init_accuracy_boost and init_nonlimber_accuracy_boost so that
#
#   Ntable.NL_Nchi = ceil(baseline * accuracy_boost * Ntable.NL_Nchi_boost)
#
# holds whichever of the two runs last (the baseline is captured once, by
# the first of them to run, before either has scaled NL_Nchi).
# ---------------------------------------------------------------------------
nl_nchi_base = 0  # static int (C line 916)
nl_accuracy_boost = 1.0  # static double (C line 917)


# ---------------------------------------------------------------------------
# Refine the non-Limber FFTLog chi grid on top of the accuracy boost:
# Ntable.NL_Nchi = ceil(512 * accuracy_boost * nonlimber_boost) (512 = the
# baseline). The yaml key nonlimber_accuracyboost of every likelihood.
#
# Why a separate knob: the non-Limber C_l (C_gs_tomo, C_cl_tomo and their
# Fourier-space versions) sample the radial kernels on a log chi grid over
# z = 0.002 - 4, and narrow lens bins need a finer grid than the rest of
# cosmolike needs tables. Measured at the 3x2pt fiducial with
# non-Limber gg: roman_kl (10 narrow bins) moves by delta^T C^-1 delta =
# 8.4, 0.09, 1e-5 from NL_Nchi 512 to 1024, 2048, 4096, while roman_fourier,
# roman_real and lsst_y1 move by <= 1e-4 already from 512 to 1024. Raising
# the global accuracy boost would refine NL_Nchi too, together with every
# other table; this refines it alone. The accuracy boost stays global: it
# multiplies NL_Nchi as before, on top of this factor.
#
# Cache invalidation:
# bumps Ntable.random.
#
# Validation: nonlimber_boost > 0, else critical() + exit(1).
# ---------------------------------------------------------------------------
def init_nonlimber_accuracy_boost(nonlimber_boost: float) -> None:
    """Refine the non-Limber chi grid on top of the accuracy boost: Ntable.NL_Nchi = ceil(baseline *
    accuracy_boost * nonlimber_boost); redraw Ntable.random.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_nonlimber_accuracy_boost (3ab49b0)

    Parameters: nonlimber_boost, the NL_Nchi multiplier on top of the accuracy boost (> 0). Returns: nothing.
    """
    global nl_nchi_base

    # The check, the baseline captured once, the grid, the cache key (C lines 948-963).
    fname = "init_nonlimber_accuracy_boost"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if not (nonlimber_boost > 0):
        log.spdlog_critical("{}: invalid nonlimber_boost = {}", fname, nonlimber_boost)
        raise SystemExit(1)
    if 0 == nl_nchi_base:
        nl_nchi_base = structs.Ntable.NL_Nchi
    structs.Ntable.NL_Nchi_boost = nonlimber_boost
    structs.Ntable.NL_Nchi = int(
        math.ceil(nl_nchi_base*nl_accuracy_boost*structs.Ntable.NL_Nchi_boost))
    structs.Ntable.random = RandomNumber.get_instance().get()  # update cache
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Choose the galaxy-galaxy lensing C_l^gs computation, writing
# like.adopt_limber[LIMBER_GS]: 1 = Limber at every multipole (the default); 0 =
# the non-Limber C_gs_tomo below limits.LMAX_NOLIMBER, in gamma_t
# (w_gammat_tomo) and in the Fourier-space data vectors (C_gs_tomo_ells).
# Likelihood yaml key: adopt_limber_gs. Example: adopt_limber_gs: 0 in
# combo_3x2pt.yaml -> the likelihood calls init_adopt_limber_gs(0) and the
# next data vector uses the non-Limber path. No cache key is bumped here:
# w_gammat_tomo keys its cache on the flag itself.
#
# Validation: the value must be 0 or 1, else critical() + exit(1).
# ---------------------------------------------------------------------------
def init_adopt_limber_gs(adopt_limber_gs: int) -> None:
    """Set like.adopt_limber[LIMBER_GS]: 1 = Limber at every multipole, 0 = non-Limber at low ell.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_adopt_limber_gs (3ab49b0)

    Parameters: adopt_limber_gs, 0 or 1. Returns: nothing.
    """
    # (C lines 985-994)
    fname = "init_adopt_limber_gs"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if adopt_limber_gs != 0 and adopt_limber_gs != 1:
        log.spdlog_critical("{}: invalid adopt_limber_gs = {}", fname, adopt_limber_gs)
        raise SystemExit(1)
    # Not in the C: with settings.cosmolike_version "dc1" (the June 2025 code, which had Limber galaxy-galaxy lensing
    # only), the Limber path is kept whatever the likelihood passes.
    if settings.is_dc1() and adopt_limber_gs != 1:
        log.spdlog_info("{}: cosmolike_version dc1: adopt_limber_gs = 1 (Limber), not {}", fname, adopt_limber_gs)
        adopt_limber_gs = 1
    structs.like.adopt_limber[structs.LIMBER_GS] = adopt_limber_gs
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Choose the galaxy clustering C_l^gg computation, writing
# like.adopt_limber[LIMBER_GG]: 0 = the non-Limber C_cl_tomo below
# limits.LMAX_NOLIMBER (the default here and in every likelihood), in
# w(theta) (w_gg_tomo) and in the Fourier-space data vectors
# (C_gg_tomo_ells); 1 = Limber at every multipole. Likelihood yaml
# key: adopt_limber_gg. Example: adopt_limber_gg: 1 in combo_3x2pt.yaml of
# lsst_y1 -> the likelihood calls init_adopt_limber_gg(1) and the next
# data vector uses Limber w(theta). No cache key is bumped here: w_gg_tomo
# keys its cache on the flag itself.
#
# Validation: the value must be 0 or 1, else critical() + exit(1).
# ---------------------------------------------------------------------------
def init_adopt_limber_gg(adopt_limber_gg: int) -> None:
    """Set like.adopt_limber[LIMBER_GG]: 0 = non-Limber at low ell, 1 = Limber at every multipole.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_adopt_limber_gg (3ab49b0)

    Parameters: adopt_limber_gg, 0 or 1. Returns: nothing.
    """
    # (C lines 1024-1033)
    fname = "init_adopt_limber_gg"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if adopt_limber_gg != 0 and adopt_limber_gg != 1:
        log.spdlog_critical("{}: invalid adopt_limber_gg = {}", fname, adopt_limber_gg)
        raise SystemExit(1)
    structs.like.adopt_limber[structs.LIMBER_GG] = adopt_limber_gg
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Switch the galaxy probes to the halo-model (HOD) galaxy power,
# writing cosmo2D.c's include_HOD_GX through set_include_HOD_GX: 0 =
# the perturbative galaxy bias model (the default), 1 = C_l^gg and
# C_l^gs from p_gg/p_gm of halo.c (HOD occupations set per lens bin with
# set_nuisance_hod). HOD C_l^gg and C_l^gs are Limber-only, so 1
# requires adopt_limber_gg = 1 and adopt_limber_gs = 1; the batched
# engines abort otherwise. Likelihood yaml key: include_HOD_GX. A flip
# redraws nuisance.random_galaxy_bias, the tag every galaxy-bias
# consumer (C_gg, C_gs, w, gamma_t) keys on, so it takes effect on the
# next data vector.
#
# Validation: the value must be 0 or 1, else critical() + exit(1).
# ---------------------------------------------------------------------------
def init_include_HOD_GX(include_HOD_GX: int) -> None:
    """Switch the galaxy probes to the halo-model (HOD) galaxy power (1) or the perturbative bias (0); a flip redraws
    nuisance.random_galaxy_bias.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_include_HOD_GX (3ab49b0)

    Parameters: include_HOD_GX, 0 or 1. Returns: nothing.
    """
    # The check (C lines 1057-1062).
    fname = "init_include_HOD_GX"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if include_HOD_GX != 0 and include_HOD_GX != 1:
        log.spdlog_critical("{}: invalid include_HOD_GX = {}", fname, include_HOD_GX)
        raise SystemExit(1)
    # every galaxy-bias consumer (C_gg, C_gs and their projections w,
    # gamma_t) keys on nuisance.random_galaxy_bias: redraw it on a flip,
    # so none of them serves a value of the other galaxy model
    # (C lines 1063-1072)
    if cosmo2D.get_include_HOD_GX() != include_HOD_GX:
        cosmo2D.set_include_HOD_GX(include_HOD_GX)
        structs.nuisance.random_galaxy_bias = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Switch cosmic shear and galaxy-galaxy lensing to the halo-model
# intrinsic alignments (Fortuna et al. 2021), writing cosmo2D.c's
# include_halo_IA through set_include_halo_IA: 0 = the IA model of
# init_IA (the default), 1 = NLA 2-halo for red centrals times the
# red-central fraction and the k window, plus the satellites' 1-halo
# terms (parameters: set_nuisance_ia_halo). NLA only; Limber gs only;
# perturbative-bias galaxies only (include_HOD_GX = 0). Likelihood yaml
# key: include_halo_IA. A flip redraws nuisance.random_ia, the tag
# every IA consumer (C_ss, C_gs, xi_pm, gamma_t) keys on.
#
# Validation: the value must be 0 or 1, else critical() + exit(1).
# ---------------------------------------------------------------------------
def init_include_halo_IA(include_halo_IA: int) -> None:
    """Switch cosmic shear and galaxy-galaxy lensing to the halo-model intrinsic alignments (1) or the init_IA model
    (0); a flip redraws nuisance.random_ia.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_include_halo_IA (3ab49b0)

    Parameters: include_halo_IA, 0 or 1. Returns: nothing.
    """
    # The check (C lines 1095-1100).
    fname = "init_include_halo_IA"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if include_halo_IA != 0 and include_halo_IA != 1:
        log.spdlog_critical("{}: invalid include_halo_IA = {}", fname, include_halo_IA)
        raise SystemExit(1)
    # every IA consumer (C_ss, C_gs and their projections xi_pm,
    # gamma_t) keys on nuisance.random_ia: redraw it on a flip, so none
    # of them serves a value of the other IA model
    # (C lines 1101-1110)
    if cosmo2D.get_include_halo_IA() != include_halo_IA:
        cosmo2D.set_include_halo_IA(include_halo_IA)
        structs.nuisance.random_ia = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Scale every Cosmolike sampling knob with one accuracy boost (the
# catch-all: a single call shifts them all).
#
# The first call snapshots the incoming values of the knobs below in
# a static cache; every call rescales from those baselines, so
# repeated calls do not compound:
#
#   Ntable.N_a                     -> (baseline - 1) * m + 1, m =
#                                     2^ceil(log2(boost)) <= 16 (nested,
#                                     see below); ceil(baseline * boost)
#                                     at boost <= 1
#   Ntable.N_ell[NODES_DENSE]                   -> ceil(baseline * boost)
#   Ntable.N_ell[NODES_COARSE]          -> ceil(baseline * boost)
#   Ntable.dCX_dlnk_nlnk[NODES_DENSE]           -> ceil(baseline * boost)
#   Ntable.dCX_dlnk_nlnk[NODES_COARSE]  -> ceil(baseline * boost)
#   Ntable.N_M[NODES_COARSE]            -> ceil(baseline * boost)
#   Ntable.halo_uks_n[UKS_N_LNC]   -> ceil(baseline * boost) (u_KS, not
#   Ntable.halo_uks_n[UKS_N_LNZ]   -> ceil(baseline * boost)  compiled)
#   Ntable.halo_nfw_n              -> ceil(baseline * boost)
#   Ntable.halo_na_lens            -> ceil(baseline * boost)
#   Ntable.halo_ia_na              -> ceil(baseline * boost)
#   Ntable.NL_Nchi                 -> ceil(baseline * boost *
#                                     Ntable.NL_Nchi_boost)
#   Ntable.nz_fine_sampling_factor -> ceil(baseline * boost)
#   Ntable.FPT_internal_accuracy_boost -> baseline * boost (double)
#
# The internal coarse grids scale together with their dense tables,
# so the coarse/dense ratios are boost-invariant, and a knob whose
# baseline is 0 (disabled) stays 0 under any boost. The dedicated setters (init_ntable_ell_internal,
# init_ntable_dcx_dlnk_nlnk_internal, init_fpt_internal_boost) remain
# for individual overrides: called before the first boost call they
# define the baseline, called after they overwrite the boosted value.
#
# Also writes Ntable.FPTboost (int(boost - 1) for boost > 1, else 0;
# enlarges the FAST-PT grids in pt_cfastpt.c) and
# Ntable.high_def_integration = integration_accuracy (selects larger
# fixed-order quadrature tables downstream).
#
# Cache invalidation:
# bumps Ntable.random so all tables keyed on it rebuild.
# ---------------------------------------------------------------------------
_init_accuracy_boost_cache = np.zeros(structs.MAX_SIZE_ARRAYS*structs.MAX_SIZE_ARRAYS, dtype=np.int32)  # static int
_init_accuracy_boost_fptcache = 0.0  # static double: FPT_internal_accuracy_boost baseline


def init_accuracy_boost(accuracy_boost: float, integration_accuracy: int) -> None:
    """Scale every CosmoLike sampling knob from its first-call baseline by one accuracy boost; set Ntable.FPTboost
    and Ntable.high_def_integration; redraw Ntable.random.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_accuracy_boost (3ab49b0)

    Parameters: accuracy_boost, the multiplier on the baseline table sizes (ceil); integration_accuracy, written to
        Ntable.high_def_integration.
    Returns: nothing.
    """
    global nl_nchi_base, nl_accuracy_boost, _init_accuracy_boost_fptcache
    cache = _init_accuracy_boost_cache  # standard: static vars init to zero
    fname = "init_accuracy_boost"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # N_a: the a grid of the lensing-efficiency tables (g_tomo and its
    # relatives in redshift_spline.c, read by linear interpolation) and of
    # the halo-model tables. Above boost 1 it refines dyadically with
    # nested nodes, N_a - 1 = (baseline - 1)*m, so every coarser grid's
    # nodes are a subset of every finer grid's and a higher boost tightens
    # the same interpolation (the scheme of the P(k) z nodes in the
    # likelihoods). ceil(baseline*boost) re-phased the nodes at every
    # boost: desy1xplanck's 6x2pt chi2 (real data, far from its best fit)
    # jumped between +0.28 and -0.17 from boost 2 to 5 with no trend, for
    # data-vector changes of delta^T C^-1 delta <= 1e-4.
    # Boost <= 1 (the emulator path asks for 0.35) keeps ceil(baseline*boost).
    # (C lines 1179-1198)
    if 0 == cache[0]: cache[0] = structs.Ntable.N_a
    if accuracy_boost > 1.0:
        m = int(
            min(math.pow(2.0, math.ceil(math.log2(accuracy_boost))), 16.0))
        structs.Ntable.N_a = (int(cache[0]) - 1)*m + 1
    else:
        structs.Ntable.N_a = int(math.ceil(int(cache[0])*accuracy_boost))

    # The dense ell and ln k grids (C lines 1200-1204).
    if 0 == cache[1]: cache[1] = structs.Ntable.N_ell[structs.NODES_DENSE]
    structs.Ntable.N_ell[structs.NODES_DENSE] = int(math.ceil(int(cache[1])*accuracy_boost))

    if 0 == cache[2]: cache[2] = structs.Ntable.dCX_dlnk_nlnk[structs.NODES_DENSE]
    structs.Ntable.dCX_dlnk_nlnk[structs.NODES_DENSE] = int(math.ceil(int(cache[2])*accuracy_boost))

    # NL_Nchi: the baseline shared with init_nonlimber_accuracy_boost (see
    # nl_nchi_base), times the boost, times the non-Limber refinement
    # (C lines 1206-1213; cache[3] is not used)
    if 0 == nl_nchi_base:
        nl_nchi_base = structs.Ntable.NL_Nchi
    nl_accuracy_boost = accuracy_boost
    structs.Ntable.NL_Nchi = int(
        math.ceil(nl_nchi_base*accuracy_boost*structs.Ntable.NL_Nchi_boost))

    # The other knobs, each from its baseline (C lines 1215-1242).
    if 0 == cache[4]: cache[4] = structs.Ntable.nz_fine_sampling_factor
    structs.Ntable.nz_fine_sampling_factor = \
        int(math.ceil(int(cache[4])*accuracy_boost))

    if 0 == cache[5]: cache[5] = structs.Ntable.N_ell[structs.NODES_COARSE]
    structs.Ntable.N_ell[structs.NODES_COARSE] = int(math.ceil(int(cache[5])*accuracy_boost))

    if 0 == cache[6]: cache[6] = structs.Ntable.dCX_dlnk_nlnk[structs.NODES_COARSE]
    structs.Ntable.dCX_dlnk_nlnk[structs.NODES_COARSE] = \
        int(math.ceil(int(cache[6])*accuracy_boost))

    if 0 == cache[7]: cache[7] = structs.Ntable.N_M[structs.NODES_COARSE]
    structs.Ntable.N_M[structs.NODES_COARSE] = int(math.ceil(int(cache[7])*accuracy_boost))

    if 0 == cache[8]: cache[8] = structs.Ntable.halo_uks_n[structs.UKS_N_LNC]
    structs.Ntable.halo_uks_n[structs.UKS_N_LNC] = int(math.ceil(int(cache[8])*accuracy_boost))

    if 0 == cache[9]: cache[9] = structs.Ntable.halo_uks_n[structs.UKS_N_LNZ]
    structs.Ntable.halo_uks_n[structs.UKS_N_LNZ] = int(math.ceil(int(cache[9])*accuracy_boost))

    if 0 == cache[10]: cache[10] = structs.Ntable.halo_nfw_n
    structs.Ntable.halo_nfw_n = int(math.ceil(int(cache[10])*accuracy_boost))

    if 0 == cache[11]: cache[11] = structs.Ntable.halo_na_lens
    structs.Ntable.halo_na_lens = int(math.ceil(int(cache[11])*accuracy_boost))

    if 0 == cache[12]: cache[12] = structs.Ntable.halo_ia_na
    structs.Ntable.halo_ia_na = int(math.ceil(int(cache[12])*accuracy_boost))

    # The C-FAST-PT internal grid, and FPTboost; 0.0 is stored in the int field as 0 (C lines 1244-1252).
    if 0 == _init_accuracy_boost_fptcache: _init_accuracy_boost_fptcache = structs.Ntable.FPT_internal_accuracy_boost
    structs.Ntable.FPT_internal_accuracy_boost = _init_accuracy_boost_fptcache*accuracy_boost

    if accuracy_boost > 1:
        structs.Ntable.FPTboost = int(accuracy_boost-1.0)
    else:
        structs.Ntable.FPTboost = int(0.0)

    # A block left commented out in the C++ (C lines 1254-1263):
    # Ntable.N_k_lin =
    #   static_cast<int>(ceil(Ntable.N_k_lin*sampling_boost));
    #
    # Ntable.N_k_nlin =
    #   static_cast<int>(ceil(Ntable.N_k_nlin*sampling_boost));
    #
    # Ntable.N_M[NODES_DENSE] =
    #   static_cast<int>(ceil(Ntable.N_M[NODES_DENSE]*sampling_boost));

    # The integration tables and the cache key (C lines 1265-1269).
    structs.Ntable.high_def_integration = int(integration_accuracy)
    structs.Ntable.random = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Contaminate the matter power spectrum with a fixed baryon scenario from
# the library compiled into baryons.c. Parses sim with
# get_baryon_sim_name_and_tag and forwards "name-tag" to init_baryons,
# which fills the bary struct 2D interpolator read by PkRatio_baryons.
# ---------------------------------------------------------------------------
def init_baryons_contamination(sim: str) -> None:
    """Contaminate the matter power spectrum with a baryon scenario of the library compiled into baryons.c (the old
    API): init_baryons("name-tag").

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_baryons_contamination (3ab49b0)

    Parameters: sim, the scenario label, case-insensitive (see get_baryon_sim_name_and_tag). Returns: nothing.
    """
    # (C lines 1292-1300)
    fname = "init_baryons_contamination"
    log.spdlog_debug("{}: {}", fname, errbegins)
    name, tag = get_baryon_sim_name_and_tag(sim)
    log.spdlog_debug("{}: Baryon simulation w/ Name = {} & Tag = {} selected", fname, name, tag)
    tmp = name + "-" + str(tag)
    baryons.init_baryons(tmp)
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Overload of the above that reads the scenario from an HDF5 library file:
# forwards (name, tag, all_sims_file) to init_baryons_from_hdf5_file.
# ---------------------------------------------------------------------------
def init_baryons_contamination_2(sim: str, all_sims_file: str) -> None:
    """Contaminate the matter power spectrum with a baryon scenario read from an HDF5 library file (the new API).

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_baryons_contamination (2) (3ab49b0)

    Parameters: sim, the scenario label, case-insensitive; all_sims_file, the HDF5 library with the scenario
        suppression tables.
    Returns: nothing.
    """
    # (C lines 1322-1329)
    fname = "init_baryons_contamination"
    log.spdlog_debug("{}: {}", fname, errbegins)
    name, tag = get_baryon_sim_name_and_tag(sim)
    log.spdlog_debug("{}: Baryon simulation w/ Name = {} & Tag = {} selected", fname, name, tag)
    baryons.init_baryons_from_hdf5_file(name, tag, all_sims_file)
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Select the redshift-evolution model of each galaxy-bias parameter.
#
# Writes like.galaxy_bias_model[i] (model codes, not amplitudes; bias.c
# dispatches on them, e.g. [0] = b1 evolution: B1_PER_BIN,
# B1_PER_BIN_EVOLV, B1_PER_BIN_PASS_EVOLV, B1_GROWTH_SCALING,
# B1_POWER_LAW). Amplitudes arrive separately via set_nuisance_*_bias.
# No cache key is bumped.
#
# Validation: input size <= MAX_SIZE_ARRAYS and no NaN entries, else
# critical() + exit(1).
# ---------------------------------------------------------------------------
def init_bias(bias_z_evol_model: np.ndarray) -> None:
    """Set the redshift-evolution model code of each galaxy-bias parameter, like.galaxy_bias_model[i].

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_bias (3ab49b0)

    Parameters: bias_z_evol_model, the evolution-model code per bias slot (layout in the body's comment); size <=
        MAX_SIZE_ARRAYS.
    Returns: nothing.
    """
    # The size check (C lines 1359-1365).
    fname = "init_bias"
    log.spdlog_debug("{}: {}", fname, errbegins)
    nsz = int(bias_z_evol_model.size)
    if structs.MAX_SIZE_ARRAYS < nsz:
        log.spdlog_critical("{}: {} = {:d} (>{:d})", fname, erriiwz, nsz, structs.MAX_SIZE_ARRAYS)
        raise SystemExit(1)
    # like.galaxy_bias_model slot layout (parallel to the nuisance.gb
    # rows; bias.c dispatches gb1/gb2/gbs2/gb3/gbmag/gbK on these):
    #   [0] = b1    linear bias
    #   [1] = b2    quadratic bias
    #   [2] = bs2   tidal bias
    #   [3] = b3    third-order bias
    #   [4] = bmag  magnification bias
    #   [5] = bK    nonlocal bias
    # (C lines 1366-1384; the double is stored in the int field, truncated toward zero as C converts)
    for i in range(nsz):
        if math.isnan(bias_z_evol_model[i]):
            log.spdlog_critical(errnance2, fname, i, errnance); raise SystemExit(1)
        bias = float(bias_z_evol_model[i])
        structs.like.galaxy_bias_model[i] = int(bias)
        log.spdlog_debug("{}: {}[{}] = {} selected.", fname, "like.galaxy_bias_model", i, bias)
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Define the Fourier-space band powers of the data vector.
#
# Writes like.Ncl, like.lrange[RANGE_MIN, RANGE_MAX], like.lmax_shear and
# reallocates like.ell with the Ncl log-spaced bin centers
#   ell_i = exp(ln(lmin) + (i + 0.5) dlnl),  dlnl = ln(lmax/lmin)/Ncl.
# No cache key is bumped, and none is needed (unlike the real-space
# binning below): no cached table holds values at the band powers. The
# Fourier data vectors hand like.ell to the *_ells functions of
# cosmo2D.c on every call.
#
# Validation: nells > 0, else critical() + exit(1).
# ---------------------------------------------------------------------------
def init_binning_fourier(nells: int, lmin: int, lmax: int, lmax_shear: int) -> None:
    """Define the Fourier-space band powers: like.Ncl, like.lrange, like.lmax_shear, and like.ell, the Ncl
    log-spaced bin centers.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_binning_fourier (3ab49b0)

    Parameters: nells, the number of band powers (> 0); lmin, the lowest multipole; lmax, the highest multipole;
        lmax_shear, the highest shear-shear multipole.
    Returns: nothing.
    """
    # The check and the log (C lines 1422-1431).
    fname = "init_binning_fourier"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if not (nells > 0):
        log.spdlog_critical(errorns2, fname, "Number of l modes (nells)", nells)
        raise SystemExit(1)
    log.spdlog_debug(debugsel, fname, "nells", nells)
    log.spdlog_debug(debugsel, fname, "l_min", lmin)
    log.spdlog_debug(debugsel, fname, "l_max", lmax)
    log.spdlog_debug(debugsel, fname, "l_max_shear", lmax_shear)

    # The binning, and like.ell reallocated (C lines 1433-1442).
    # Suspected bug (see the page): only nells > 0 is checked; lmin = 0 gives a log of 0 (-inf in C, a ValueError
    # from math.log here), lmax < lmin a reversed grid (`cosmolike/generic_interface.cpp`, suspected bug 2).
    structs.like.Ncl = nells
    structs.like.lrange[structs.RANGE_MIN] = lmin
    structs.like.lrange[structs.RANGE_MAX] = lmax
    structs.like.lmax_shear = lmax_shear

    logdl = (math.log(lmax) - math.log(lmin)) / float(structs.like.Ncl)
    if structs.like.ell is not None:
        # free(like.ell): nothing in Python
        structs.like.ell = None
    structs.like.ell = np.empty(structs.like.Ncl)

    # The bin centers (C lines 1444-1460); a commented-out debug message (C lines 1446-1456) is left out of the
    # Python, as it does nothing.
    for i in range(structs.like.Ncl):
        structs.like.ell[i] = math.exp(math.log(structs.like.lrange[structs.RANGE_MIN]) + (i + 0.5)*logdl)
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Define the real-space angular binning of the data vector.
#
# Writes Ntable.Ntheta and the angular range Ntable.vt[RANGE_MIN] to
# Ntable.vt[RANGE_MAX] (input in arcmin, stored in rad). Bin centers
# derive from these in compute_binning_real_space and in the real-space
# projections (cosmo2D.c).
#
# Cache invalidation:
# bumps Ntable.random when Ntheta or the range changed (fdiff), so the
# bin-averaged Legendre kernels and the real-space blocks summed with
# them rebuild (they are keyed on Ntable.random, not on the range);
# unchanged input leaves the key alone.
#
# Validation: Ntheta > 0, else critical() + exit(1).
# ---------------------------------------------------------------------------
def init_binning_real_space(Ntheta: int, theta_min_arcmin: float, theta_max_arcmin: float) -> None:
    """Define the real-space angular binning: Ntable.Ntheta and Ntable.vt (radians); redraw Ntable.random when
    either changed.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_binning_real_space (3ab49b0)

    Parameters: Ntheta, the number of angular bins (> 0); theta_min_arcmin, theta_max_arcmin, the edges of the
        angular range (arcmin).
    Returns: nothing.
    """
    # The check, the log, the range in radians (C lines 1499-1509).
    fname = "init_binning_real_space"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if not (Ntheta > 0):
        log.spdlog_critical(errorns2, fname, "Ntheta", Ntheta)
        raise SystemExit(1)
    log.spdlog_debug(debugsel, fname, "Ntheta", Ntheta)
    log.spdlog_debug(debugsel, fname, "theta_min_arcmin", theta_min_arcmin)
    log.spdlog_debug(debugsel, fname, "theta_max_arcmin", theta_max_arcmin)
    vtmin = theta_min_arcmin * 2.90888208665721580e-4  # arcmin to rad conv
    vtmax = theta_max_arcmin * 2.90888208665721580e-4  # arcmin to rad conv
    # The bin-averaged Legendre kernels (set_bin_average in basics.c, the
    # kernels of cosmo2D.c, cosmo2D_scuts.c and cosmo2D_cluster.c) and the
    # real-space blocks summed with them are cached on Ntable.random, not
    # on the binning itself. Without a new key, a new range with the same
    # Ntheta returned the old range's values, and a new Ntheta read blocks
    # allocated with the old one.
    # (C lines 1510-1530)
    cache_update = 0
    if (structs.Ntable.Ntheta != Ntheta or
            basics.fdiff(structs.Ntable.vt[structs.RANGE_MIN], vtmin) or
            basics.fdiff(structs.Ntable.vt[structs.RANGE_MAX], vtmax)):
        cache_update = 1
        structs.Ntable.Ntheta = Ntheta
        structs.Ntable.vt[structs.RANGE_MIN] = vtmin
        structs.Ntable.vt[structs.RANGE_MAX] = vtmax
    if 1 == cache_update or 1 == force_cache_update_test:
        structs.Ntable.random = RandomNumber.get_instance().get()  # update cache
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Configure the w_xk real-space cross correlation with CMB lensing through
# the IPCMB singleton (a front end to the C global struct cmb).
#
# Writes cmb.fwhm (input beam fwhm in arcmin, stored in rad),
# cmb.lk_wxk[RANGE_MIN] and cmb.lk_wxk[RANGE_MAX], and the tabulated
# HealPix window (cmb.healpixwin = column 1 of healpixwin_filename).
#
# Cache invalidation:
# bumps cmb.random so tables keyed on it rebuild.
# ---------------------------------------------------------------------------
def init_cmb_cross_correlation(lmin: int, lmax: int, fwhm: float, healpixwin_filename: str) -> None:
    """Configure the real-space cross-correlations with CMB lensing through IPCMB: the beam (radians), the multipole
    range, and the HEALPix window; redraw cmb.random.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_cmb_cross_correlation (3ab49b0)

    Parameters: lmin, lmax, the multipole range of the w_xk sums; fwhm, the CMB beam's fwhm (arcmin; stored in
        radians); healpixwin_filename, a table whose column 1 is the HEALPix window.
    Returns: nothing.
    """
    # (C lines 1566-1576)
    fname = "init_cmb_cross_correlation"
    log.spdlog_debug("{}: {}", fname, errbegins)
    cmb = IPCMB.get_instance()
    # fwhm = beam size in arcmin - cmb.fwhm = beam size in rad
    cmb.set_wxk_beam_size(fwhm*2.90888208665721580e-4)
    cmb.set_wxk_lminmax(lmin, lmax)
    cmb.set_wxk_healpix_window(healpixwin_filename)
    cmb.update_cache(RandomNumber.get_instance().get())
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Configure the CMB lensing auto-spectrum (kk) bandpower compression
# through the IPCMB singleton.
#
# Writes cmb.nbp_kk and cmb.lbp_kk[RANGE_MIN, RANGE_MAX], the nbins x
# (lmax - lmin + 1) binning matrix, the per-band theory offsets (zeros
# when theory_offset is an empty string) and the Hartlap alpha that
# IP::set_inv_cov applies to the kkkk covariance block.
#
# The Hartlap alpha debiases an inverse covariance estimated from a
# finite set of simulated realizations: the unbiased estimate is
# alpha * (sample cov)^-1 with
#
#   alpha = (N_sim - N_data - 2) / (N_sim - 1) < 1
#
# (Hartlap et al. 2007). The caller computes alpha; IP::set_inv_cov
# applies it by dividing the kkkk covariance block by alpha before the
# joint inversion, which scales that block of the inverse by exactly
# alpha when kk has no cross-covariance with the other probes.
#
# Cache invalidation:
# bumps cmb.random so tables keyed on it rebuild.
# ---------------------------------------------------------------------------
def init_cmb_auto_bandpower(nbins: int, lmin: int, lmax: int, binning_matrix: str, theory_offset: str,
                            alpha: float) -> None:
    """Configure the CMB-lensing auto spectrum's band powers through IPCMB: their number and multipole range, the
    binning matrix, the theory offsets, and the Hartlap factor; redraw cmb.random.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_cmb_auto_bandpower (3ab49b0)

    Parameters: nbins, the number of kk band powers (> 0); lmin, lmax, the multipoles entering the bands (> 0);
        binning_matrix, the file of the nbins x (lmax - lmin + 1) matrix; theory_offset, the file of the per-band
        offsets ("" = zeros); alpha, the Hartlap factor of the kkkk covariance block.
    Returns: nothing.
    """
    # (C lines 1635-1645)
    fname = "init_cmb_auto_bandpower"
    log.spdlog_debug("{}: Begins", fname)
    cmb = IPCMB.get_instance()
    cmb.set_kk_binning_bandpower(nbins, lmin, lmax)
    cmb.set_kk_binning_mat(binning_matrix)
    cmb.set_kk_theory_offset(theory_offset)
    cmb.set_alpha_Hartlap_cov_kkkk(alpha)
    cmb.update_cache(RandomNumber.get_instance().get())
    log.spdlog_debug("{}: Ends", fname)
    return


# ---------------------------------------------------------------------------
# Select the matter power spectrum consumed downstream:
# pdeltaparams.runmode = "linear" or "Halofit" (string parsed in cosmo3D.c).
# ---------------------------------------------------------------------------
def init_cosmo_runmode(is_linear: bool) -> None:
    """Select the matter power spectrum: pdeltaparams.runmode = "linear" or "Halofit".

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_cosmo_runmode (3ab49b0)

    Parameters: is_linear, True for "linear", False for "Halofit". Returns: nothing.
    """
    # (C lines 1666-1674); memcpy of the string with its terminator is an assignment.
    fname = "init_cosmo_runmode"
    log.spdlog_debug("{}: {}", fname, errbegins)
    mode = "linear" if is_linear else "Halofit"
    size = len(mode)  # noqa: F841
    structs.pdeltaparams.runmode = mode
    log.spdlog_debug(debugsel, fname, "runmode", mode)
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Select the intrinsic-alignment model.
#
# Writes nuisance.IA_MODEL (0 = IA_MODEL_NLA, 1 = IA_MODEL_TATT),
# nuisance.IA (redshift dependence: NO_IA, IA_NLA_LF, IA_REDSHIFT_BINNING
# or IA_REDSHIFT_EVOLUTION, see IA.h) and nuisance.IA_code (0 = CFASTPT,
# 1 = python FAST-PT fed through set_IA_PS). No cache key is bumped.
#
# Validation: values outside these sets are critical() + exit(1).
# ---------------------------------------------------------------------------
def init_IA_fastpt(IA_MODEL: int, IA_REDSHIFT_EVOL: int, IA_code: int) -> None:
    """Select the intrinsic-alignment model: nuisance.IA_MODEL (NLA or TATT), nuisance.IA (the redshift dependence),
    and nuisance.IA_code (C-FAST-PT or Python's FAST-PT).

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_IA_fastpt (3ab49b0)

    Parameters: IA_MODEL, 0 = IA_MODEL_NLA, 1 = IA_MODEL_TATT; IA_REDSHIFT_EVOL, NO_IA, IA_NLA_LF,
        IA_REDSHIFT_BINNING, or IA_REDSHIFT_EVOLUTION; IA_code, 0 = CFASTPT, 1 = Python's FAST-PT via set_IA_PS.
    Returns: nothing.
    """
    # The log (C lines 1704-1708).
    fname = "init_IA_fastpt"
    log.spdlog_debug("{}: {}", fname, errbegins)
    log.spdlog_debug(debugsel, fname, "IA MODEL", IA_MODEL)
    log.spdlog_debug(debugsel, fname, "IA REDSHIFT EVOLUTION", IA_REDSHIFT_EVOL)
    log.spdlog_debug(debugsel, fname, "IA code", IA_code)

    # The model (C lines 1710-1716).
    if 0 == IA_MODEL or 1 == IA_MODEL:
        structs.nuisance.IA_MODEL = IA_MODEL
    else:
        log.spdlog_critical(errorns2, fname, "nuisance.IA_MODEL", IA_MODEL)
        raise SystemExit(1)

    # The redshift dependence (C lines 1718-1728).
    if (IA_REDSHIFT_EVOL == IA.NO_IA or
            IA_REDSHIFT_EVOL == IA.IA_NLA_LF or
            IA_REDSHIFT_EVOL == IA.IA_REDSHIFT_BINNING or
            IA_REDSHIFT_EVOL == IA.IA_REDSHIFT_EVOLUTION):
        structs.nuisance.IA = IA_REDSHIFT_EVOL
    else:
        log.spdlog_critical(errorns2, fname, "nuisance.IA", IA_REDSHIFT_EVOL)
        raise SystemExit(1)

    # The code (C lines 1730-1739).
    if 0 == IA_code or 1 == IA_code:
        structs.nuisance.IA_code = IA_code
    else:
        log.spdlog_critical(errorns2, fname, "nuisance.IA_code", IA_code)
        raise SystemExit(1)
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Backward-compatible alias: init_IA_fastpt with IA_code = 0 (CFASTPT).
# ---------------------------------------------------------------------------
def init_IA(IA_MODEL: int, IA_REDSHIFT_EVOL: int) -> None:
    """init_IA_fastpt with IA_code = 0 (C-FAST-PT), the backward-compatible alias.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_IA (3ab49b0)

    Parameters: IA_MODEL, 0 = IA_MODEL_NLA, 1 = IA_MODEL_TATT; IA_REDSHIFT_EVOL, the redshift-dependence mode (see
        init_IA_fastpt).
    Returns: nothing.
    """
    # (C lines 1752-1754)
    init_IA_fastpt(IA_MODEL, IA_REDSHIFT_EVOL, 0)


# ---------------------------------------------------------------------------
# Turn on the probes that enter the data vector.
#
# Writes the flags like.probe[PROBE_SS], like.probe[PROBE_GS], like.probe[PROBE_GG], like.probe[PROBE_GK],
# like.probe[PROBE_KS], like.probe[PROBE_KK] from a named combination (probe_map keys: "xi",
# "gammat", "wtheta", "2x2pt", "3x2pt", "5x2pt", "6x2pt" and the partial
# ss/sg/gg/gk/sk/kk combinations below; input trimmed and lowercased for
# the lookup). IP::set_mask reads these flags to zero the mask entries of
# disabled probes. No cache key is bumped.
#
# Validation: unknown names are critical() + exit(1).
# ---------------------------------------------------------------------------
# The static const maps of init_probes (C lines 1786-1823): each name's six flags (ss, gs, gg, gk, ks, kk), and its
# name in the log.
_init_probes_probe_map = {
    "xi": np.array([1, 0, 0, 0, 0, 0], dtype=np.int32),
    "gammat": np.array([0, 1, 0, 0, 0, 0], dtype=np.int32),
    "wtheta": np.array([0, 0, 1, 0, 0, 0], dtype=np.int32),
    "2x2pt": np.array([0, 1, 1, 0, 0, 0], dtype=np.int32),
    "3x2pt": np.array([1, 1, 1, 0, 0, 0], dtype=np.int32),
    "5x2pt": np.array([1, 1, 1, 1, 1, 0], dtype=np.int32),
    "6x2pt": np.array([1, 1, 1, 1, 1, 1], dtype=np.int32),
    "3x2pt_ks_gk_kk": np.array([0, 0, 0, 1, 1, 1], dtype=np.int32),
    "3x2pt_ss_sk_sk": np.array([1, 0, 0, 0, 1, 1], dtype=np.int32),
    "xi_ggl": np.array([1, 1, 0, 0, 0, 0], dtype=np.int32),
    "xi_gg": np.array([1, 0, 1, 0, 0, 0], dtype=np.int32),
    "2x2pt_ss_sg": np.array([1, 1, 0, 0, 0, 0], dtype=np.int32),
    "2x2pt_ss_gg": np.array([1, 0, 1, 0, 0, 0], dtype=np.int32),
    "2x2pt_ss_sk": np.array([1, 0, 0, 0, 1, 0], dtype=np.int32),
    "2x2pt_ss_gk": np.array([1, 0, 0, 1, 0, 0], dtype=np.int32),
    "2x2pt_ss_kk": np.array([1, 0, 0, 0, 0, 1], dtype=np.int32),
}
_init_probes_names = {
    "xi": "cosmic shear",
    "gammat": "gammat",
    "wtheta": "wtheta",
    "2x2pt": "2x2pt",
    "3x2pt": "3x2pt",
    "xi_ggl": "xi + ggl (2x2pt)",
    "xi_gg": "xi + gg (2x2pt)",
    "2x2pt_ss_sg": "ss + sg (2x2pt)",
    "2x2pt_ss_gg": "ss + gg (2x2pt)",
    "2x2pt_ss_sk": "ss + sk (2x2pt)",
    "2x2pt_ss_gk": "ss + gk (2x2pt)",
    "2x2pt_ss_kk": "ss + kk (2x2pt)",
    "5x2pt": "5x2pt",
    "3x2pt_ks_gk_kk": "3x2pt (gk + sk + kk)",
    "3x2pt_ss_sk_sk": "3x2pt (ss + sk + kk)",
    "6x2pt": "6x2pt",
}


def init_probes(possible_probes: str) -> None:
    """Turn on the probes that enter the data vector (like.probe[PROBE_SS ... PROBE_KK]) from a named combination
    ("xi", "3x2pt", "6x2pt", ...; trimmed and case-insensitive).

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_probes (3ab49b0)

    Parameters: possible_probes, the combination's name (a key of the map). Returns: nothing.
    """
    # The lookup, after trimming and lowercasing (C lines 1783-1833).
    fname = "init_probes"
    log.spdlog_debug("{}: {}", fname, errbegins)

    probe_map = _init_probes_probe_map
    names = _init_probes_names

    possible_probes = possible_probes.strip("\t ")
    probe_key = possible_probes.lower()
    if probe_key not in probe_map:
        log.spdlog_critical(errorns2, fname, "possible_probes", possible_probes)
        raise SystemExit(1)
    flags = probe_map[probe_key]

    # The flags (C lines 1835-1844); names.at() throws for a missing key, as a dict raises KeyError.
    structs.like.probe[structs.PROBE_SS] = flags[0]
    structs.like.probe[structs.PROBE_GS] = flags[1]
    structs.like.probe[structs.PROBE_GG] = flags[2]
    structs.like.probe[structs.PROBE_GK] = flags[3]
    structs.like.probe[structs.PROBE_KS] = flags[4]
    structs.like.probe[structs.PROBE_KK] = flags[5]
    log.spdlog_debug(debugsel, fname, "possible_probes", names[probe_key])
    log.spdlog_debug("{}: Ends", "init_probes")
    return


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Read an n(z) file: column 0 = redshift grid, columns 1..Ntomo = per-bin
# histograms (read_table format, "#" comment lines allowed).
#
# Validation: non-empty filename, 0 < Ntomo <= MAX_SIZE_ARRAYS and a
# monotonically increasing z column, else critical() + exit(1).
# ---------------------------------------------------------------------------
def read_nz_sample(multihisto_file: str, Ntomo: int) -> np.ndarray:
    """Read an n(z) file (column 0 the redshift grid, then one column per bin) and check that z increases.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::read_nz_sample (3ab49b0)

    Parameters:
      multihisto_file - path of the n(z) file
      Ntomo           - number of tomographic bins (columns after z)

    Returns:
      the parsed (nz x (Ntomo+1)) table

    `cosmolike/generic_interface.cpp`, suspected bug 1: the column count is never checked against Ntomo + 1.
    """
    # The checks of the arguments (C lines 1869-1880).
    fname = "read_nz_sample"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if not (len(multihisto_file) > 0):
        log.spdlog_critical("{}: empty {} string not supported", fname, "multihisto_file")
        raise SystemExit(1)
    if not (Ntomo > 0) or Ntomo > structs.MAX_SIZE_ARRAYS:
        log.spdlog_critical(errorns, fname, "Ntomo", Ntomo, structs.MAX_SIZE_ARRAYS)
        raise SystemExit(1)
    log.spdlog_debug(debugsel, fname, "redshift file:", multihisto_file)
    log.spdlog_debug(debugsel, fname, "Ntomo", Ntomo)

    # READ THE N(Z) FILE BEGINS; Armadillo's is_sorted("ascend"): no element followed by a smaller one
    # (C lines 1881-1888).
    input_table = read_table(multihisto_file)
    col0 = input_table[:, 0].copy()  # .eval()
    is_sorted = True
    for k in range(col0.size - 1):
        if col0[k] > col0[k + 1]:
            is_sorted = False
            break
    if not is_sorted:
        log.spdlog_critical("bad n(z) file (z vector not monotonic)")
        raise SystemExit(1)
    log.spdlog_debug("{}: {}", fname, errends)
    return input_table


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Lens n(z) from file: set_lens_sample_size(Ntomo), then set_lens_sample on
# the table returned by read_nz_sample.
# ---------------------------------------------------------------------------
def init_lens_sample(multihisto_file: str, Ntomo: int) -> None:
    """The lens n(z) from a file: set_lens_sample_size, then set_lens_sample on the file's table.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_lens_sample (3ab49b0)

    Parameters:
      multihisto_file - path of the lens n(z) file
      Ntomo           - number of lens tomographic bins

    Returns:
      nothing
    """
    # The size, then the table (C lines 1911-1916).
    fname = "init_lens_sample v2.0"
    log.spdlog_debug("{}: {}", fname, errbegins)
    set_lens_sample_size(Ntomo)
    set_lens_sample(read_nz_sample(multihisto_file, Ntomo))
    log.spdlog_debug("{}: Ends", "init_lens_sample v2.0")
    return


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Source n(z) from file: set_source_sample_size(Ntomo), then
# set_source_sample on the table returned by read_nz_sample.
# ---------------------------------------------------------------------------
def init_source_sample(multihisto_file: str, Ntomo: int) -> None:
    """The source n(z) from a file: set_source_sample_size, then set_source_sample on the file's table.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_source_sample (3ab49b0)

    Parameters:
      multihisto_file - path of the source n(z) file
      Ntomo           - number of source tomographic bins

    Returns:
      nothing
    """
    # The size, then the table (C lines 1939-1944).
    fname = "init_source_sample"
    log.spdlog_debug("{}: {}", fname, errbegins)
    set_source_sample_size(Ntomo)
    set_source_sample(read_nz_sample(multihisto_file, Ntomo))
    log.spdlog_debug("{}: Ends", "init_source_sample")
    return


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Count the tomographic power spectra entering the data vector and warm the
# GGL pair maps.
#
# Writes tomo.shear_Npowerspectra = nbin (nbin + 1) / 2 (auto + cross),
# tomo.ggl_Npowerspectra = number of lens-source pairs with
# test_zoverlap(l, s) = 1 (all pairs minus the init_ggl_exclude list) and
# tomo.clustering_Npowerspectra = clustering_nbin (auto only).
#
# Cache invalidation:
# bumps tomo.random_ggl, then (when any pair survives)
# touches ZL(0)/ZS(0)/N_ggl so the static pair maps of redshift_spline.c
# rebuild here, single-threaded - never inside an OpenMP region (see the
# inline comments).
#
# Validation: redshift.shear_nbin and redshift.clustering_nbin must already
# be set, else critical() + exit(1).
# ---------------------------------------------------------------------------
def init_ntomo_powerspectra() -> None:
    """Count the power spectra of the data vector (shear pairs, unexcluded lens-source pairs, lens autos), redraw
    tomo.random_ggl, and build the pair maps of redshift_spline.c here, single-threaded.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_ntomo_powerspectra (3ab49b0)

    Parameters:
      (none)

    Returns:
      nothing
    """
    # The bin counts must be set (C lines 1980-1987).
    fname = "init_ntomo_powerspectra"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if 0 == structs.redshift.shear_nbin:
        log.spdlog_critical(errornset, fname, "redshift.shear_nbin"); raise SystemExit(1)
    if 0 == structs.redshift.clustering_nbin:
        log.spdlog_critical(errornset, fname, "redshift.clustering_nbin"); raise SystemExit(1)

    # The shear pairs; a new key makes the static pair maps of redshift_spline.c rebuild (C lines 1988-1993).
    # Integer division of nonnegative ints.
    structs.tomo.shear_Npowerspectra = structs.redshift.shear_nbin * (structs.redshift.shear_nbin + 1) // 2
    # The bins (and possibly ggl_exclude) of this model can differ from the
    # previous model built in the same process (the unit tests build a 3x2pt
    # model, then a cosmic-shear model with another ggl_exclude list): a new
    # key makes the static pair maps of redshift_spline.c rebuild.
    structs.tomo.random_ggl = RandomNumber.get_instance().get()

    # The lens-source pairs not excluded, each excluded one logged (C lines 1994-2004).
    n = 0
    for i in range(structs.redshift.clustering_nbin):
        for j in range(structs.redshift.shear_nbin):
            n += redshift_spline.test_zoverlap(i, j)
            if redshift_spline.test_zoverlap(i, j) == 0:
                log.spdlog_info("{}: GGL pair L{:d}-S{:d} is excluded", fname, i, j)
    structs.tomo.ggl_Npowerspectra = n
    structs.tomo.clustering_Npowerspectra = structs.redshift.clustering_nbin

    # Rebuild the pair maps here, single-threaded, so no call inside an OpenMP region ever writes them
    # (C lines 2005-2010).
    if n > 0:
        redshift_spline.ZL(0)
        redshift_spline.ZS(0)
        redshift_spline.N_ggl(redshift_spline.ZL(0), redshift_spline.ZS(0))

    # The counts logged (C lines 2012-2016).
    log.spdlog_debug("{}: tomo.shear_Npowerspectra = {}", fname, structs.tomo.shear_Npowerspectra)
    log.spdlog_debug("{}: tomo.ggl_Npowerspectra = {}", fname, structs.tomo.ggl_Npowerspectra)
    log.spdlog_debug("{}: tomo.clustering_Npowerspectra = {}", fname, structs.tomo.clustering_Npowerspectra)
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Read both n(z) files and return them to python as a (lens, source) tuple
# of numpy arrays. No C global is written; the init_ companion below
# installs the tables instead.
# ---------------------------------------------------------------------------
def read_redshift_distributions_from_files(
        lens_multihisto_file: str, lens_ntomo: int,
        source_multihisto_file: str, source_ntomo: int) -> tuple:
    """Read both n(z) files and return them to Python, without touching the global state.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::read_redshift_distributions_from_files (3ab49b0)

    Parameters:
      lens_multihisto_file   - path of the lens n(z) file
      lens_ntomo             - number of lens bins
      source_multihisto_file - path of the source n(z) file
      source_ntomo           - number of source bins

    Returns:
      (lens table, source table), CARMA's conversion (carma::mat_to_arr) being np.asfortranarray
    """
    # Both files, as a tuple (C lines 2044-2046).
    ilt = read_nz_sample(lens_multihisto_file, lens_ntomo)
    ist = read_nz_sample(source_multihisto_file, source_ntomo)
    return (np.asfortranarray(ilt), np.asfortranarray(ist))


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# One-call n(z) setup: init_lens_sample, init_source_sample, then
# init_ntomo_powerspectra (pair counts + pair-map warm-up).
# ---------------------------------------------------------------------------
def init_redshift_distributions_from_files(
        lens_multihisto_file: str, lens_ntomo: int,
        source_multihisto_file: str, source_ntomo: int) -> None:
    """The one-call n(z) setup: the lens sample, the source sample, then init_ntomo_powerspectra.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_redshift_distributions_from_files (3ab49b0)

    Parameters:
      lens_multihisto_file   - path of the lens n(z) file
      lens_ntomo             - number of lens bins
      source_multihisto_file - path of the source n(z) file
      source_ntomo           - number of source bins

    Returns:
      nothing
    """
    # The three calls (C lines 2073-2075).
    init_lens_sample(lens_multihisto_file, lens_ntomo)
    init_source_sample(source_multihisto_file, source_ntomo)
    init_ntomo_powerspectra()


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Set the survey identity: survey.name (trimmed, lowercased), survey.area
# (deg^2) and survey.sigma_e. No cache key is bumped.
#
# Validation: name non-empty and shorter than CHAR_MAX_SIZE, else
# critical() + exit(1).
# ---------------------------------------------------------------------------
def init_survey(
        surveyname: str,
        area: float,
        sigma_e: float) -> None:
    """Store the survey's name (trimmed, lowercased), area (deg^2), and shape-noise dispersion.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_survey (3ab49b0)

    Parameters:
      surveyname - survey label (trimmed and lowercased before storing)
      area       - survey area (deg^2)
      sigma_e    - shape-noise dispersion

    Returns:
      nothing
    """
    # The name, trimmed of tabs and spaces (boost::trim_if) and lowercased (C lines 2105-2108).
    fname = "init_survey"
    log.spdlog_debug("{}: {}", fname, errbegins)
    surveyname = surveyname.strip("\t ")
    surveyname = surveyname.lower()

    # Its length, in the C's bytes (C lines 2109-2115).
    if len(surveyname.encode()) > structs.CHAR_MAX_SIZE - 1:
        log.spdlog_critical("{}: survey name too large for Cosmolike (C char overflow)", fname)
        raise SystemExit(1)
    if not (len(surveyname.encode()) > 0):
        log.spdlog_critical(erroric0, fname, "surveyname.size()"); raise SystemExit(1)

    # The fields; memcpy of the name with its terminator (C lines 2116-2120).
    structs.survey.name = surveyname
    structs.survey.area = area
    structs.survey.sigma_e = sigma_e
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Install the lens-source pairs excluded from galaxy-galaxy lensing.
#
# Writes tomo.ggl_exclude as a flat [lens0, src0, lens1, src1, ...] array
# and tomo.N_ggl_exclude = input size / 2; test_zoverlap(l, s) returns 0
# for listed pairs. tomo.ggl_Npowerspectra is not recounted here; that (and
# the single-threaded pair-map warm-up) happens in init_ntomo_powerspectra.
#
# Cache invalidation:
# bumps tomo.random_ggl so the static pair maps
# (test_zoverlap/ZL/ZS/N_ggl in redshift_spline.c) rebuild on next use.
#
# Validation: an odd input length (pairs required), NaN entries and
# allocation failure are critical() + exit(1).
# ---------------------------------------------------------------------------
def init_ggl_exclude(ggl_exclude: np.ndarray) -> None:
    """Store the excluded lens-source pairs as a flat list in tomo.ggl_exclude, their number in tomo.N_ggl_exclude,
    and redraw tomo.random_ggl.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::init_ggl_exclude (3ab49b0)

    Parameters:
      ggl_exclude - flat (lens0, src0, lens1, src1, ...) pair list (arma::Col<int>: an integer array)

    Returns:
      nothing
    """
    # `cosmolike/generic_interface.cpp`, suspected bug 4: the old list is freed and the new one allocated before the
    # input is checked; malloc(0) may return NULL (reported as an allocation failure); the bin indices are never
    # checked; and isnan of an integer is always false. Reproduced as written.

    # The old list freed, the new one allocated (C lines 2153-2162).
    fname = "init_ggl_exclude"
    log.spdlog_debug("{}: {}", fname, errbegins)
    nsize = int(ggl_exclude.size)
    if structs.tomo.ggl_exclude is not None:
        # free(tomo.ggl_exclude): nothing in Python
        structs.tomo.ggl_exclude = None
    structs.tomo.ggl_exclude = np.empty(nsize, dtype=np.int32)
    if structs.tomo.ggl_exclude is None:
        log.spdlog_critical("array allocation failed"); raise SystemExit(1)

    # The length must be even; the count, and a new key (C lines 2163-2170).
    if 0 != nsize % 2:
        log.spdlog_critical("{}: ggl_exclude length = {} is odd (lens, source pairs "
                            "required)", fname, nsize)
        raise SystemExit(1)
    structs.tomo.N_ggl_exclude = int(nsize / 2)
    structs.tomo.random_ggl = RandomNumber.get_instance().get()  # pair maps rebuild
    log.spdlog_debug("{}: {} ggl pairs excluded", fname, structs.tomo.N_ggl_exclude)

    # The pairs copied (the NaN test of an integer never fires) (C lines 2171-2177).
    for i in range(nsize):
        if math.isnan(ggl_exclude[i]):
            log.spdlog_critical(errnance2, fname, i, errnance); raise SystemExit(1)
        structs.tomo.ggl_exclude[i] = ggl_exclude[i]
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# SET FUNCTIONS
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Update the background parameters Cosmolike keeps (Cobaya supplies P(k,z),
# distances and growth through the other set_ functions).
#
# When any input changed (fdiff): writes cosmology.Omega_m,
# Omega_v = 1 - Omega_m, Omega_b, Omega_nu = omega_nu_h2/h^2
# (part of Omega_m; halo statistics use Omega_m - Omega_nu),
# h0 = hubble/100 (input H0 in km/s/Mpc) and MGSigma = MGmu = 0, and
# bumps cosmology.random so every table keyed on the cosmology
# rebuilds. Unchanged inputs leave the cache key alone.
#
# Validation: hubble > 0, omega_nu_h2 >= 0 and Omega_nu < Omega_m,
# else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_cosmological_parameters(
        omega_matter: float,
        omega_baryon: float,
        hubble: float,
        omega_nu_h2: float = 0.0) -> None:
    """Store Omega_m, Omega_v = 1 - Omega_m, Omega_b, Omega_nu = omega_nu_h2/h^2, and h = H0/100 in cosmology, set
    MGSigma = MGmu = 0, and redraw cosmology.random when an input changed.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_cosmological_parameters (3ab49b0)

    Parameters:
      omega_matter - Omega_m today, massive neutrinos included
      omega_baryon - Omega_b today (0 = not provided)
      hubble       - H0 (km/s/Mpc)
      omega_nu_h2  - omega_nu h^2 = Omega_nu h^2 of the massive neutrinos
                     today (CAMB's omnuh2; 0 = none; the default of the
                     declaration in generic_interface.hpp, header line 785)

    Returns:
      nothing
    """
    # The checks; the negated comparisons also reject NaN (C lines 2226-2245).
    fname = "set_cosmological_parameters"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if not (hubble > 0.0):
        log.spdlog_critical("{}: H0 = {} km/s/Mpc must be > 0", fname, hubble)
        raise SystemExit(1)
    if not (omega_nu_h2 >= 0.0):
        log.spdlog_critical("{}: omega_nu h^2 = {} must be >= 0", fname, omega_nu_h2)
        raise SystemExit(1)
    # Omega_nu from the physical density omega_nu h^2 and h = H0/100
    h = hubble/100.0
    omega_nu = omega_nu_h2/(h*h)
    if not (omega_nu < omega_matter):
        log.spdlog_critical("{}: Omega_nu = omega_nu h^2/h^2 = {} must be < Omega_m = {} "
                            "(Omega_m includes the massive neutrinos)",
                            fname, omega_nu, omega_matter)
        raise SystemExit(1)

    # Cosmolike should not need parameters from inflation or dark energy.
    # Cobaya provides P(k,z), H(z), D(z), Chi(z)...
    # It may require H0 to set scales and \Omega_M to set the halo model
    # (C lines 2246-2255).
    cache_update = 0
    if (basics.fdiff(structs.cosmology.Omega_m, omega_matter) or
            basics.fdiff(structs.cosmology.Omega_b, omega_baryon) or
            basics.fdiff(structs.cosmology.Omega_nu, omega_nu) or
            basics.fdiff(structs.cosmology.h0, hubble/100.0)):  # assuming H0 in km/s/Mpc
        cache_update = 1

    # The parameters stored, and a new key (C lines 2256-2267).
    if 1 == cache_update or 1 == force_cache_update_test:
        structs.cosmology.Omega_m = omega_matter
        structs.cosmology.Omega_v = 1.0-omega_matter
        structs.cosmology.Omega_b = omega_baryon
        structs.cosmology.Omega_nu = omega_nu
        structs.cosmology.h0 = hubble/100.0
        structs.cosmology.MGSigma = 0.0
        structs.cosmology.MGmu = 0.0
        structs.cosmology.random = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)
    return


# ---------------------------------------------------------------------------
# Install the python FAST-PT intrinsic-alignment tables (nuisance.IA_code
# = 1 path), replacing FPTIA.tab wholesale.
#
# Units: input k in h/Mpc, spectra in (Mpc/h)^3; stored as k * coverH0 and
# P / coverH0^3 (row 10 is the k row, every other row a spectrum).
#
# The rebuild is skipped when N, k_min, k_max, k_cutoff and every table
# entry match the stored values (fdiff). On update: frees a separate
# internal table only, then the output table (see the aliasing comment
# below), reallocates tab as 12 x N, re-aliases tab_int = tab and
# N_int = N, and bumps nuisance.random_ia so the C_ell caches recompute.
# get_FPT_IA (pt_cfastpt.c, the IA_code = 0 path) detects the replaced
# table through its owned-table pointer and rebuilds its own grid on its
# next call.
#
# Validation: PS must hold exactly 12 x N elements (out-of-bounds guard,
# see below) and no NaN entries, else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_IA_PS(
        PS: np.ndarray,
        kmin: float,
        kmax: float,
        cutoff: float,
        N: int) -> None:
    """Install the 12-row intrinsic-alignment table of the Python FAST-PT in FPTIA (the k row at index 10),
    converted to the code's units, and redraw nuisance.random_ia when it changed.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_IA_PS (3ab49b0)

    Parameters:
      PS     - flattened 12 x N table, row-major (row 10 = k grid)
      kmin   - lower k edge (h/Mpc)
      kmax   - upper k edge (h/Mpc)
      cutoff - high-k cutoff (h/Mpc)
      N      - number of k points per row

    Returns:
      nothing
    """
    # The row count and the units (C lines 2307-2314).
    fname = "set_IA_PS"
    # Row count of the IA table the python fastpt theory block sends:
    # 10 spectra (tt_E, tt_B, ta_dE1, ta_dE2, ta_0E0E, ta_0B0B, mixA,
    # mixBtype2, mixDEE, mixDBB) plus the k row (index 10, rescaled as
    # a wavenumber by the i != 10 branches below) plus P_lin.
    NIAPS = 12
    coverH0 = structs.cosmology.coverH0
    coverH0cube = coverH0*coverH0*coverH0

    # Both loops below index PS[i*N+j] up to NIAPS*N, and arma's
    # operator[] does not bounds-check in release builds: a sender
    # whose row count disagrees with NIAPS would be read out of
    # bounds silently (see the NBIAS comment in set_bias_PS for the
    # abort that mismatch caused). Refuse mismatched input instead.
    # (C lines 2316-2325.)
    if PS.size != NIAPS * N:
        log.spdlog_critical("{}: PS has {} elements; expected NIAPS x N = {} x {} = {}",
                            fname, PS.size, NIAPS, N, NIAPS * N)
        raise SystemExit(1)

    # A change of the grid or of any entry; each break leaves the inner loop only, as in C (C lines 2327-2352).
    cache_update = 0
    if (structs.FPTIA.tab is None or
            structs.FPTIA.N != N or
            basics.fdiff(structs.FPTIA.krange[structs.RANGE_MIN], kmin * coverH0) or
            basics.fdiff(structs.FPTIA.krange[structs.RANGE_MAX], kmax * coverH0) or
            basics.fdiff(structs.FPTIA.k_cutoff, cutoff * coverH0)):
        cache_update = 1
    else:
        for i in range(NIAPS):
            for j in range(structs.FPTIA.N):
                if i != 10:
                    if basics.fdiff(structs.FPTIA.tab[i, j], PS[i*structs.FPTIA.N+j]/(coverH0cube)):
                        cache_update = 1
                        break
                else:
                    if basics.fdiff(structs.FPTIA.tab[i, j], PS[i*structs.FPTIA.N+j]*coverH0):  # k
                        cache_update = 1
                        break

    # The grid's parameters (C lines 2353-2358).
    if 1 == cache_update or 1 == force_cache_update_test:
        structs.FPTIA.krange[structs.RANGE_MIN] = kmin * coverH0      # input in units of h/Mpc
        structs.FPTIA.krange[structs.RANGE_MAX] = kmax * coverH0      # input in units of h/Mpc
        structs.FPTIA.N = N
        structs.FPTIA.sigma4 = 0.0                 # Not relevant for IA
        structs.FPTIA.k_cutoff = cutoff * coverH0  # input in units of h/Mpc

        # FPTIA.tab_int aliases FPTIA.tab after a cfastpt call at the default
        # internal boost; free a separate internal table only, and re-alias it
        # to the new table (freeing tab alone would leave tab_int dangling, and
        # the next cfastpt rebuild would free it a second time: a malloc abort).
        # The pointer comparison is identity (C lines 2359-2371).
        if structs.FPTIA.tab_int is not None and structs.FPTIA.tab_int is not structs.FPTIA.tab:
            # free(FPTIA.tab_int): nothing in Python
            structs.FPTIA.tab_int = None
        if structs.FPTIA.tab is not None:
            # free(FPTIA.tab): nothing in Python
            structs.FPTIA.tab = None
        structs.FPTIA.tab = basics.malloc2d(NIAPS, structs.FPTIA.N)
        structs.FPTIA.tab_int = structs.FPTIA.tab
        structs.FPTIA.N_int = structs.FPTIA.N

        # The table filled, converted to the code's units; a new key (C lines 2373-2387).
        for i in range(NIAPS):
            for j in range(structs.FPTIA.N):
                if math.isnan(PS[i*structs.FPTIA.N+j]):
                    log.spdlog_critical("{}: {}", fname, errnanit); raise SystemExit(1)
                if i != 10:
                    structs.FPTIA.tab[i, j] = PS[i*structs.FPTIA.N+j] / (coverH0cube)
                else:
                    structs.FPTIA.tab[i, j] = PS[i*structs.FPTIA.N+j] * coverH0  # k
        structs.nuisance.random_ia = RandomNumber.get_instance().get()


# ---------------------------------------------------------------------------
# Install the python FAST-PT galaxy-bias tables (nuisance.IA_code = 1
# path), replacing FPTbias.tab wholesale.
#
# Units: input k in h/Mpc and spectra in (Mpc/h)^3; stored as k * coverH0,
# P / coverH0^3 (row 6 is the k row) and sigma4 / coverH0^3.
#
# The rebuild is skipped when N, k_min, k_max, k_cutoff, sigma4 and every
# table entry match the stored values (fdiff). On update: frees a separate
# internal table only, then the output table (see the aliasing comment
# below), reallocates tab as 8 x N, re-aliases tab_int = tab and N_int = N,
# and bumps nuisance.random_galaxy_bias so the C_ell caches recompute.
# get_FPT_bias (pt_cfastpt.c, the IA_code = 0 path) detects the replaced
# table through its owned-table pointer and rebuilds its own grid on its
# next call.
#
# Validation: PS must hold exactly 8 x N elements (see the NBIAS comment
# below for the abort a mismatch caused) and no NaN entries, else
# critical() + exit(1).
# ---------------------------------------------------------------------------
def set_bias_PS(
        PS: np.ndarray,
        kmin: float,
        kmax: float,
        cutoff: float,
        sigma4: float,
        N: int) -> None:
    """Install the 8-row galaxy-bias table of the Python FAST-PT in FPTbias (the k row at index 6), with sigma4
    divided by (c/H0)^3, and redraw nuisance.random_galaxy_bias when it changed.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_bias_PS (3ab49b0)

    Parameters:
      PS     - flattened 8 x N table, row-major (row 6 = k grid)
      kmin   - lower k edge (h/Mpc)
      kmax   - upper k edge (h/Mpc)
      cutoff - high-k cutoff (h/Mpc)
      sigma4 - FAST-PT sigma^4 constant (stored / coverH0^3)
      N      - number of k points per row

    Returns:
      nothing
    """
    # The row count and the units (C lines 2430-2448).
    fname = "set_bias_PS"
    # Row count of the bias table the python fastpt theory block sends:
    # (d1d2, d2d2, d1s2, d2s2, s2s2, d1p3, k, P_lin) - 8 rows, with the
    # k row at index 6 (the i != 6 branches below rescale it as a
    # wavenumber). This constant was 12, copy-pasted from NIAPS in
    # set_IA_PS: the two scan loops then read PS[i*N+j] for i = 8..11,
    # 4*N doubles past the end of the input vector (arma operator[]
    # does not bounds-check in release builds). Whenever the heap
    # bytes there happened to encode a NaN, the isnan tripwire below
    # killed the process ("NaN found on interpolation table"): a
    # nondeterministic, machine-load-dependent abort, observed in the
    # lsst_y1 CFASTPT-vs-FASTPT sweep at OMP_NUM_THREADS 1 and 4.
    # The garbage rows also made the cache comparison
    # below report a change on almost every call, so the table was
    # freed and rebuilt every evaluation. Downstream code reads rows
    # 0, 2, and 5 only (GS_BIAS_SRC in cosmo2D.c).
    NBIAS = 8
    coverH0 = structs.cosmology.coverH0
    coverH0cube = coverH0*coverH0*coverH0

    # same refusal as set_IA_PS: a row-count mismatch must fail loudly
    # here, not as an out-of-bounds read inside the loops
    # (C lines 2450-2456).
    if PS.size != NBIAS * N:
        log.spdlog_critical("{}: PS has {} elements; expected NBIAS x N = {} x {} = {}",
                            fname, PS.size, NBIAS, N, NBIAS * N)
        raise SystemExit(1)

    # A change of the grid, sigma4, or any entry; each break leaves the inner loop only, as in C
    # (C lines 2458-2484).
    cache_update = 0
    if (structs.FPTbias.tab is None or
            structs.FPTbias.N != N or
            basics.fdiff(structs.FPTbias.krange[structs.RANGE_MIN], kmin * coverH0) or
            basics.fdiff(structs.FPTbias.krange[structs.RANGE_MAX], kmax * coverH0) or
            basics.fdiff(structs.FPTbias.k_cutoff, cutoff * coverH0) or
            basics.fdiff(structs.FPTbias.sigma4, sigma4 / (coverH0cube))):
        cache_update = 1
    else:
        for i in range(NBIAS):
            for j in range(structs.FPTbias.N):
                if i != 6:
                    if basics.fdiff(structs.FPTbias.tab[i, j], PS[i*structs.FPTbias.N+j]/(coverH0cube)):
                        cache_update = 1
                        break
                else:
                    if basics.fdiff(structs.FPTbias.tab[i, j], PS[i*structs.FPTbias.N+j]*coverH0):  # k
                        cache_update = 1
                        break

    # The grid's parameters (C lines 2486-2491).
    if 1 == cache_update or 1 == force_cache_update_test:
        structs.FPTbias.N = N
        structs.FPTbias.krange[structs.RANGE_MIN] = kmin * coverH0    # input in units of h/Mpc
        structs.FPTbias.krange[structs.RANGE_MAX] = kmax * coverH0    # input in units of h/Mpc
        structs.FPTbias.k_cutoff = cutoff * coverH0  # input in units of h/Mpc
        structs.FPTbias.sigma4 = sigma4 / (coverH0cube)

        # FPTbias.tab_int aliases FPTbias.tab after a cfastpt call at the default
        # internal boost; free a separate internal table only, and re-alias it
        # to the new table (freeing tab alone would leave tab_int dangling, and
        # the next cfastpt rebuild would free it a second time: a malloc abort).
        # The pointer comparison is identity (C lines 2492-2504).
        if structs.FPTbias.tab_int is not None and structs.FPTbias.tab_int is not structs.FPTbias.tab:
            # free(FPTbias.tab_int): nothing in Python
            structs.FPTbias.tab_int = None
        if structs.FPTbias.tab is not None:
            # free(FPTbias.tab): nothing in Python
            structs.FPTbias.tab = None
        structs.FPTbias.tab = basics.malloc2d(NBIAS, structs.FPTbias.N)
        structs.FPTbias.tab_int = structs.FPTbias.tab
        structs.FPTbias.N_int = structs.FPTbias.N

        # The table filled, converted to the code's units; a new key (C lines 2506-2520).
        for i in range(NBIAS):
            for j in range(structs.FPTbias.N):
                if math.isnan(PS[i*structs.FPTbias.N + j]):
                    log.spdlog_critical("{}: {}", fname, errnanit); raise SystemExit(1)
                if i != 6:
                    structs.FPTbias.tab[i, j] = PS[i*structs.FPTbias.N+j] / (coverH0cube)
                else:
                    structs.FPTbias.tab[i, j] = PS[i*structs.FPTbias.N+j] * coverH0  # k
        structs.nuisance.random_galaxy_bias = RandomNumber.get_instance().get()


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Install the comoving-distance table chi(z) from Cobaya.
#
# When the size or any entry changed (fdiff scan): writes cosmology.chi
# (row 0 = z, row 1 = chi) and cosmology.chi_nz, precomputes the
# direct-index segment metadata
# (detect_uniform_segments), NaN-scans during the parallel fill, rebuilds
# a_chi's bucket index (set_chi_bucket_index), and bumps
# cosmology.random. Unchanged input leaves the cache key alone.
#
# Validation: equal input sizes and at least 5 points, else critical() +
# exit(1); NaN entries abort inside the fill.
# ---------------------------------------------------------------------------
def set_distances(io_z: np.ndarray, io_chi: np.ndarray) -> None:
    """Install chi(z) in cosmology.chi (row 0 z, row 1 chi in Mpc/h), with the segment data for direct indexing and
    the bucket index of a_chi, and redraw cosmology.random when a value changed.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_distances (3ab49b0)

    Parameters:
      io_z   - redshift grid (>= 5 points)
      io_chi - comoving distance at io_z in Mpc/h (same length); chi(a)
               returns it in c/H0 units (cosmo3D.c)

    Returns:
      nothing
    """
    # The sizes; the first message names G.size, copied from set_growth (C lines 2553-2571).
    fname = "set_distances"
    log.spdlog_debug("{}: Begins", "set_distances")
    debug_fail = False
    if io_z.size != io_chi.size:
        debug_fail = True
    else:
        if io_z.size == 0:
            debug_fail = True
    if debug_fail:
        log.spdlog_critical("{}: {} = {:d} and G.size = {:d}", fname, erriiwz, io_z.size, io_chi.size)
        raise SystemExit(1)
    if io_z.size < 5:
        log.spdlog_critical("{}: {} = {:d} and chi.size = {:d}", fname, erriiwz, io_z.size, io_chi.size)
        raise SystemExit(1)

    # A change of the size or of any entry (C lines 2573-2585).
    cache_update = 0
    if structs.cosmology.chi_nz != int(io_z.size) or structs.cosmology.chi is None:
        cache_update = 1
    elif accel.USE_NUMBA:  # the scan below as array comparisons
        n = structs.cosmology.chi_nz
        cache_update = (basics.fdiff_any(structs.cosmology.chi[0, :n], io_z) or
                        basics.fdiff_any(structs.cosmology.chi[1, :n], io_chi))
    else:
        for i in range(structs.cosmology.chi_nz):
            if (basics.fdiff(structs.cosmology.chi[0, i], io_z[i]) or
                    basics.fdiff(structs.cosmology.chi[1, i], io_chi[i])):
                cache_update = 1
                break

    if 1 == cache_update or 1 == force_cache_update_test:
        # The table reallocated, and the segments of the z axis (C lines 2587-2597).
        structs.cosmology.chi_nz = int(io_z.size)
        if structs.cosmology.chi is not None:
            # free(cosmology.chi): nothing in Python
            structs.cosmology.chi = None
        structs.cosmology.chi = basics.malloc2d(2, structs.cosmology.chi_nz)

        # Not in 3ab49b0: under cosmolike_version "dc1", no segments and no bucket index (below), since chi_all and
        # a_chi bisect as the June 2025 code did, which accepts the 2025 likelihoods' grid with z = 3.0 repeated.
        if not settings.is_dc1():
            structs.cosmology.chi_z_nseg = basics.detect_uniform_segments(
                io_z, structs.cosmology.chi_nz, 1e-9, structs.MAX_GRID_SEGMENTS,
                structs.cosmology.chi_z_seg_start, structs.cosmology.chi_z_seg_len,
                structs.cosmology.chi_z_seg_xmin, structs.cosmology.chi_z_seg_inv_dx,
                "chi z")

        # OpenMP: parallel for over i (C line 2599). The fill, with its NaN scan (C lines 2600-2607).
        for i in range(structs.cosmology.chi_nz):
            if math.isnan(io_z[i]) or math.isnan(io_chi[i]):
                log.spdlog_critical("{}: {}", fname, errnanit)
                raise SystemExit(1)
            structs.cosmology.chi[0, i] = io_z[i]
            structs.cosmology.chi[1, i] = io_chi[i]

        # a_chi's bracket lookup (cosmo3D.c), and a new key (C lines 2608-2610).
        if settings.is_dc1():
            structs.cosmology.chi_bucket = None
            structs.cosmology.chi_nbucket = 0
        else:
            cosmo3D.set_chi_bucket_index()
        structs.cosmology.random = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: Ends", "set_distances")


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Install the growth table G(z) from Cobaya (D = G * a).
#
# When the size or any entry changed (fdiff scan): writes cosmology.G
# (row 0 = z, row 1 = G, row 2 = the growth rate f at each node, from a
# five-point stencil of G; see the fill below) and cosmology.G_nz,
# precomputes the direct-index segment metadata (consumed by
# f_growth/growfac and friends), NaN-scans during the parallel fill, and
# bumps cosmology.random. Unchanged input leaves the cache key alone.
#
# Validation: equal input sizes and at least five nodes (the stencil's
# width), else critical() + exit(1); NaN entries abort inside the fill.
# ---------------------------------------------------------------------------
@accel.njit
def _set_growth_rate_nb(G_nz, stencil_width, zgrid, ggrid, f):
    """Numba kernel of set_growth's loop that fills the growth rate f = 1 - (1 + z) dG/dz / G at each node from the
    five-point Lagrange derivative of G, in the plain loop's operations and order.

    Parameters: G_nz, stencil_width; zgrid, ggrid [G_nz]: rows 0 and 1 of cosmology.G; f [G_nz]: row 2, written.
    Returns: nothing.
    """
    for i in range(G_nz):
        first = i - 2
        if first < 0:
            first = 0
        if first > G_nz - stencil_width:
            first = G_nz - stencil_width
        zi = zgrid[i]
        dGdz = 0.0
        for node in range(first, first+stencil_width):
            weight = 0.0
            for skip in range(first, first+stencil_width):
                if skip == node:
                    continue
                term = 1.0/(zgrid[node] - zgrid[skip])
                for other in range(first, first+stencil_width):
                    if other == node:
                        continue
                    if other == skip:
                        continue
                    term *= (zi - zgrid[other])/(zgrid[node] - zgrid[other])
                weight += term
            dGdz += weight*ggrid[node]
        f[i] = 1.0 - (1.0 + zi)*dGdz/ggrid[i]


def set_growth(io_z: np.ndarray, io_G: np.ndarray) -> None:
    """Install G(z) in cosmology.G (row 0 z, row 1 G, with D = G a), fill row 2 with the growth rate f from the
    five-point Lagrange derivative of G, and redraw cosmology.random when z or G changed.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_growth (3ab49b0)

    Parameters:
      io_z - redshift grid
      io_G - growth G at io_z, with D = G * a (same length)

    Returns:
      nothing
    """
    # The sizes; the stencil needs stencil_width (= 5) nodes even at the two ends of the table (C lines 2643-2658).
    fname = "set_growth"
    # number of nodes in the window of the five-point stencil that gives
    # the growth rate f (row 2 of cosmology.G, filled below)
    stencil_width = 5
    log.spdlog_debug("{}: {}", fname, errbegins)
    if io_z.size != io_G.size:
        log.spdlog_critical(errorsz1d, fname, erriiwz, io_z.size, io_G.size); raise SystemExit(1)
    if io_z.size < stencil_width:
        log.spdlog_critical("{}: the growth table has {} nodes; the five-point stencil "
                            "of the growth rate f needs at least {}", fname, io_z.size,
                            stencil_width)
        raise SystemExit(1)

    # A change of the size or of any entry (C lines 2660-2671).
    cache_update = 0
    if structs.cosmology.G_nz != int(io_z.size) or structs.cosmology.G is None:
        cache_update = 1
    elif accel.USE_NUMBA:  # the scan below as array comparisons
        n = structs.cosmology.G_nz
        cache_update = (basics.fdiff_any(structs.cosmology.G[0, :n], io_z) or
                        basics.fdiff_any(structs.cosmology.G[1, :n], io_G))
    else:
        for i in range(structs.cosmology.G_nz):
            if basics.fdiff(structs.cosmology.G[0, i], io_z[i]) or basics.fdiff(structs.cosmology.G[1, i], io_G[i]):
                cache_update = 1
                break

    if 1 == cache_update or 1 == force_cache_update_test:
        # Validate grid uniformity and precompute direct-index metadata.
        # f_growth, growfac, norm_growfac, norm_growfac_all use these
        # fields to skip the per-call binary search on z.
        # (C lines 2674-2685.)
        structs.cosmology.G_nz = int(io_z.size)
        structs.cosmology.G_z_nseg = basics.detect_uniform_segments(
            io_z, structs.cosmology.G_nz, 1e-9, structs.MAX_GRID_SEGMENTS,
            structs.cosmology.G_z_seg_start, structs.cosmology.G_z_seg_len,
            structs.cosmology.G_z_seg_xmin, structs.cosmology.G_z_seg_inv_dx,
            "G z")

        # The table reallocated (C lines 2687-2688).
        if structs.cosmology.G is not None:
            # free(cosmology.G): nothing in Python
            structs.cosmology.G = None
        structs.cosmology.G = basics.malloc2d(3, structs.cosmology.G_nz)

        # OpenMP: parallel for over i (C line 2690). Rows 0 and 1, with the NaN scan (C lines 2691-2697).
        for i in range(structs.cosmology.G_nz):
            if math.isnan(io_z[i]) or math.isnan(io_G[i]):
                log.spdlog_critical("{}: {}", fname, errnanit); raise SystemExit(1)
            structs.cosmology.G[0, i] = io_z[i]
            structs.cosmology.G[1, i] = io_G[i]

        # -----------------------------------------------------------------
        # Row 2: the growth rate f = dlnD/dlna at every node. With D = G*a
        # and a = 1/(1+z),
        #
        #   f = 1 - (1+z) (dG/dz) / G,
        #
        # and dG/dz comes from a five-point finite-difference stencil on the
        # nodes of the table. The readers (f_growth, norm_growfac_all)
        # interpolate this row linearly, exactly as they interpolate G.
        #
        # Why a stencil and not the slope of the interpolation bracket,
        # (G[j+1] - G[j])/dz: that slope is the derivative at the bracket's
        # midpoint, so elsewhere in the bracket it is wrong by G''*dz/2, an
        # error that shrinks only like the node spacing, not its square.
        # Measured against CAMB (growth at k = 0.05/Mpc), the slope misses f
        # by 1.6e-3 on the likelihoods' dense 1D grid (dz = 0.003) and by
        # 1.2e-2 on the coarse 2D grid (dz = 0.029). The five-point stencil
        # is exact for polynomials up to degree four, so at the nodes its
        # error shrinks like dz^4; what remains is the linear read of f
        # between nodes, f''*dz^2/8: 1.6e-5 on the dense grid below z = 3,
        # 100 times smaller. Above z = 3 the error, about 1e-3, comes from
        # the G values themselves (the likelihoods sample them from cobaya's
        # spline through CAMB's 35 transfer redshifts on [3, 50)), not from
        # the stencil.
        #
        # The stencil: node i uses the five nodes around it. Near the two
        # ends of the table the window slides inward (it starts at node 0
        # for i = 0, 1 and ends at the last node for the last two), so the
        # formula becomes one-sided there, as at z = 0. The weights are the
        # derivative at z_i of the Lagrange polynomial through the five
        # nodes. On equally spaced nodes this is the textbook stencil
        # (G[i-2] - 8 G[i-1] + 8 G[i+1] - G[i+2]) / (12 dz); unlike the
        # textbook formula it stays fourth order when the window straddles
        # the junction of two uniform blocks with different spacing (z = 3
        # in the likelihoods' grids, where dz jumps from 0.003 to 0.094).
        #
        # Filled here, in the setter, and never lazily inside the readers:
        # the readers run inside OpenMP loops, where a fill triggered on
        # first use would race between threads.
        # -----------------------------------------------------------------
        # stencil_width (= 5, declared at the top of this function) is the
        # number of nodes in the stencil window.
        # The z and G rows filled just above (the previous loop's implicit
        # barrier guarantees every thread sees them complete)
        # (C lines 2698-2744: views of the rows.)
        zgrid = structs.cosmology.G[0]
        ggrid = structs.cosmology.G[1]

        # OpenMP: parallel for over i (C line 2745). The window of each node: two nodes below i when possible, slid
        # inward at the two ends of the table (C lines 2746-2756).
        if accel.USE_NUMBA:  # the Numba kernel of the loop below (accel.py)
            _set_growth_rate_nb(structs.cosmology.G_nz, stencil_width, zgrid, ggrid, structs.cosmology.G[2])
        for i in range(0 if accel.USE_NUMBA else structs.cosmology.G_nz):
            first = i - 2
            if first < 0:
                first = 0
            if first > structs.cosmology.G_nz - stencil_width:
                first = structs.cosmology.G_nz - stencil_width
            zi = zgrid[i]

            # dG/dz at z_i = sum over the window of weight(node) * G(node),
            # where weight(node) is the derivative at z_i of the Lagrange
            # basis polynomial that equals 1 at that node and 0 at the other
            # four. Differentiating that product of four linear factors
            # (z - z_other)/(z_node - z_other) gives a sum of four terms,
            # each with one factor differentiated (1/(z_node - z_skip)) and
            # the other three evaluated at z_i.
            # (C lines 2757-2785.)
            dGdz = 0.0
            for node in range(first, first+stencil_width):
                weight = 0.0
                for skip in range(first, first+stencil_width):
                    if skip == node:
                        continue
                    term = 1.0/(zgrid[node] - zgrid[skip])
                    for other in range(first, first+stencil_width):
                        if other == node:
                            continue
                        if other == skip:
                            continue
                        term *= (zi - zgrid[other])/(zgrid[node] - zgrid[other])
                    weight += term
                dGdz += weight*ggrid[node]

            # The rate at the node (C line 2786).
            structs.cosmology.G[2, i] = 1.0 - (1.0 + zi)*dGdz/ggrid[i]

        # A new key (C line 2788).
        structs.cosmology.random = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Install ln P_lin(log10k, z) from Cobaya.
#
# Table layout (structs.h): (nk+1) x (nz+1), values in [i<nk][j<nz], the
# log10k axis in column nz and the z axis in row nk. When sizes, values or
# either axis changed (fdiff scans): reallocates cosmology.lnPL, writes
# lnPL_nk/lnPL_nz, NaN-scans during the parallel fill, drops the P_cb
# table of the previous P_lin (cosmology.lnPL_cb: it lives on lnPL's
# grid and belongs to that spectrum; set_linear_power_spectrum_cb
# installs the new one) and bumps cosmology.random. Unchanged input
# leaves the cache key and the P_cb table alone.
#
# The log10k axis must be one
# uniform segment (critical() otherwise) and the z axis may be piecewise
# uniform; p_lin uses the stored metadata for direct indexing.
#
# Validation: io_lnP size must equal nk * nz, else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_linear_power_spectrum(io_log10k: np.ndarray, io_z: np.ndarray, io_lnP: np.ndarray) -> None:
    """Install ln P_lin in cosmology.lnPL, an (nk+1) x (nz+1) table with log10 k in the last column and z in the last
    row; on a change, drop cosmology.lnPL_cb and redraw cosmology.random.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_linear_power_spectrum (3ab49b0)

    Parameters:
      io_log10k - log10 k grid, k in h/Mpc
      io_z      - redshift grid
      io_lnP    - flattened ln P_lin, io_lnP(i*nz + j) = ln P(k_i, z_j),
                  P in (Mpc/h)^3

    Returns:
      nothing
    """
    # The size (C lines 2829-2834).
    fname = "set_linear_power_spectrum"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if io_z.size*io_log10k.size != io_lnP.size:
        log.spdlog_critical(errorsz1d, fname, erriiwz, io_z.size*io_log10k.size, io_lnP.size)
        raise SystemExit(1)

    # A change of the sizes, the values, or either axis; `goto jump` is the flag goto_jump, which skips the
    # remaining scans (C lines 2836-2865).
    cache_update = 0
    goto_jump = False
    if (structs.cosmology.lnPL_nk != int(io_log10k.size) or
            structs.cosmology.lnPL_nz != int(io_z.size) or
            structs.cosmology.lnPL is None):
        cache_update = 1
    elif accel.USE_NUMBA:  # the three scans below as array comparisons
        nk, nz = structs.cosmology.lnPL_nk, structs.cosmology.lnPL_nz
        cache_update = (basics.fdiff_any(structs.cosmology.lnPL[:nk, :nz], np.asarray(io_lnP).reshape(nk, nz)) or
                        basics.fdiff_any(structs.cosmology.lnPL[:nk, nz], io_log10k) or
                        basics.fdiff_any(structs.cosmology.lnPL[nk, :nz], io_z))
    else:
        for i in range(structs.cosmology.lnPL_nk):
            for j in range(structs.cosmology.lnPL_nz):
                if basics.fdiff(structs.cosmology.lnPL[i, j], io_lnP[i*structs.cosmology.lnPL_nz+j]):
                    cache_update = 1
                    goto_jump = True
                    break
            if goto_jump:
                break
        if not goto_jump:
            for i in range(structs.cosmology.lnPL_nk):
                if basics.fdiff(structs.cosmology.lnPL[i, structs.cosmology.lnPL_nz], io_log10k[i]):
                    cache_update = 1
                    goto_jump = True
                    break
        if not goto_jump:
            for j in range(structs.cosmology.lnPL_nz):
                if basics.fdiff(structs.cosmology.lnPL[structs.cosmology.lnPL_nk, j], io_z[j]):
                    cache_update = 1
                    goto_jump = True
                    break

    # jump: (C line 2865)

    if 1 == cache_update or 1 == force_cache_update_test:
        # The sizes (C lines 2869-2870).
        structs.cosmology.lnPL_nk = int(io_log10k.size)
        structs.cosmology.lnPL_nz = int(io_z.size)

        # Validate grid uniformity and precompute direct-index metadata.
        # p_lin uses these fields to skip the per-call binary search on log10k & z
        # log10k axis: required to be a single uniform segment; the local arrays are declared without values
        # (C lines 2871-2891).
        s_start = np.empty(structs.MAX_GRID_SEGMENTS, dtype=np.int32)
        s_len = np.empty(structs.MAX_GRID_SEGMENTS, dtype=np.int32)
        s_xmin = np.empty(structs.MAX_GRID_SEGMENTS)
        s_inv_dx = np.empty(structs.MAX_GRID_SEGMENTS)
        nseg = basics.detect_uniform_segments(io_log10k,
                                              structs.cosmology.lnPL_nk,
                                              1e-9, structs.MAX_GRID_SEGMENTS,
                                              s_start, s_len, s_xmin, s_inv_dx,
                                              "lnPL log10k")
        if nseg != 1:
            log.spdlog_critical("{}: lnPL log10k expected single uniform segment, got {}",
                                fname, nseg)
            raise SystemExit(1)
        structs.cosmology.lnPL_log10k_min = s_xmin[0]
        structs.cosmology.lnPL_log10k_inv_dx = s_inv_dx[0]

        # z axis: piecewise-uniform allowed (1..MAX_GRID_SEGMENTS segments) (C lines 2892-2899).
        structs.cosmology.lnPL_z_nseg = basics.detect_uniform_segments(
            io_z, structs.cosmology.lnPL_nz, 1e-9, structs.MAX_GRID_SEGMENTS,
            structs.cosmology.lnPL_z_seg_start, structs.cosmology.lnPL_z_seg_len,
            structs.cosmology.lnPL_z_seg_xmin, structs.cosmology.lnPL_z_seg_inv_dx,
            "lnPL z")

        # The table reallocated (C lines 2900-2901).
        if structs.cosmology.lnPL is not None:
            # free(cosmology.lnPL): nothing in Python
            structs.cosmology.lnPL = None
        structs.cosmology.lnPL = basics.malloc2d(structs.cosmology.lnPL_nk+1, structs.cosmology.lnPL_nz+1)

        # OpenMP: parallel region with three `for nowait` loops (C lines 2903-2928): the log10k column, the z row,
        # and the values (collapse(2)), each with its NaN scan.
        if accel.USE_NUMBA and _fill_table_checked(structs.cosmology.lnPL, structs.cosmology.lnPL_nk,
                                                   structs.cosmology.lnPL_nz, io_log10k, io_z, io_lnP):
            pass  # the three loops below as array operations (no NaN; else the loops report it)
        else:
            for i in range(structs.cosmology.lnPL_nk):
                if math.isnan(io_log10k[i]):
                    log.spdlog_critical("{}: {}", fname, errnanit); raise SystemExit(1)
                structs.cosmology.lnPL[i, structs.cosmology.lnPL_nz] = io_log10k[i]
            for j in range(structs.cosmology.lnPL_nz):
                if math.isnan(io_z[j]):
                    log.spdlog_critical("{}: {}", fname, errnanit); raise SystemExit(1)
                structs.cosmology.lnPL[structs.cosmology.lnPL_nk, j] = io_z[j]
            for i in range(structs.cosmology.lnPL_nk):
                for j in range(structs.cosmology.lnPL_nz):
                    if math.isnan(io_lnP[i * structs.cosmology.lnPL_nz + j]):
                        log.spdlog_critical("{}: {}", fname, errnanit); raise SystemExit(1)
                    structs.cosmology.lnPL[i, j] = io_lnP[i * structs.cosmology.lnPL_nz + j]

        # the P_cb table of the replaced spectrum (structs.h: installed as a
        # pair with lnPL, after it); a new key (C lines 2929-2936)
        if structs.cosmology.lnPL_cb is not None:
            # free(cosmology.lnPL_cb): nothing in Python
            structs.cosmology.lnPL_cb = None
        structs.cosmology.random = RandomNumber.get_instance().get()

    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Install ln P_cb(log10k, z), the linear power spectrum of cold dark
# matter plus baryons (CAMB's delta_nonu), on the grid of the linear
# P_lin table. Its evolving variance supplies all halo statistics.
#
# Order: after set_linear_power_spectrum of the same cosmology, which
# drops the P_cb table of the previous spectrum. The table stores values
# only (structs.h); p_lin_cb reads lnPL's axes, so both axes must equal
# lnPL's.
#
# When cosmology.lnPL_cb is not installed or any value changed (fdiff
# scan): allocates it if needed, fills it (NaN scan) and bumps
# cosmology.random. Unchanged input leaves the cache key alone.
#
# Validation: io_lnP size = nk * nz; lnPL installed with nk = io_log10k
# size and nz = io_z size; each axis node equal to lnPL's (fdiff); no
# NaN. Else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_linear_power_spectrum_cb(io_log10k: np.ndarray, io_z: np.ndarray, io_lnP: np.ndarray) -> None:
    """Install ln P_cb (cold dark matter and baryons) in cosmology.lnPL_cb, on exactly the grid of lnPL, and redraw
    cosmology.random when it changed; stops the program if either axis differs from lnPL's.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_linear_power_spectrum_cb (3ab49b0)

    Parameters:
      io_log10k - log10 k grid (h/Mpc), lnPL's
      io_z      - redshift grid, lnPL's
      io_lnP    - flattened ln P_cb, io_lnP(i*nz + j) = ln P_cb(k_i, z_j),
                  (Mpc/h)^3

    Returns:
      nothing
    """
    # --- 1. THE GRID MUST BE lnPL's --- (C lines 2970-3005).
    fname = "set_linear_power_spectrum_cb"
    log.spdlog_debug("{}: {}", fname, errbegins)

    if io_z.size*io_log10k.size != io_lnP.size:
        log.spdlog_critical(errorsz1d, fname, erriiwz, io_z.size*io_log10k.size, io_lnP.size)
        raise SystemExit(1)
    if structs.cosmology.lnPL is None:
        log.spdlog_critical("{}: no linear P(k) installed: call set_linear_power_spectrum "
                            "first (the P_cb table lives on its grid)", fname)
        raise SystemExit(1)
    nk = structs.cosmology.lnPL_nk
    nz = structs.cosmology.lnPL_nz
    if (nk != int(io_log10k.size) or
            nz != int(io_z.size)):
        log.spdlog_critical("{}: P_cb grid {} x {} (log10k x z) differs from the linear "
                            "P(k) grid {} x {}", fname, io_log10k.size, io_z.size, nk, nz)
        raise SystemExit(1)
    for i in range(nk):
        if basics.fdiff(structs.cosmology.lnPL[i, nz], io_log10k[i]):
            log.spdlog_critical("{}: log10k node {} = {} differs from the linear P(k) "
                                "node {}", fname, i, io_log10k[i], structs.cosmology.lnPL[i, nz])
            raise SystemExit(1)
    for j in range(nz):
        if basics.fdiff(structs.cosmology.lnPL[nk, j], io_z[j]):
            log.spdlog_critical("{}: z node {} = {} differs from the linear P(k) node {}",
                                fname, j, io_z[j], structs.cosmology.lnPL[nk, j])
            raise SystemExit(1)

    # --- 2. CHANGE DETECTION ---; `goto jump` is the flag goto_jump (C lines 3006-3022).
    cache_update = 0
    goto_jump = False
    if structs.cosmology.lnPL_cb is None:
        cache_update = 1
    elif accel.USE_NUMBA:  # the scan below as an array comparison
        cache_update = basics.fdiff_any(structs.cosmology.lnPL_cb[:nk, :nz], np.asarray(io_lnP).reshape(nk, nz))
    else:
        for i in range(nk):
            for j in range(nz):
                if basics.fdiff(structs.cosmology.lnPL_cb[i, j], io_lnP[i*nz + j]):
                    cache_update = 1
                    goto_jump = True
                    break
            if goto_jump:
                break

    # jump: (C line 3022)

    # --- 3. FILL --- (C lines 3024-3042).
    if 1 == cache_update or 1 == force_cache_update_test:
        if structs.cosmology.lnPL_cb is None:
            structs.cosmology.lnPL_cb = basics.malloc2d(nk, nz)
        # OpenMP: parallel for collapse(2) over i, j (C line 3029).
        if accel.USE_NUMBA and _fill_table_checked(structs.cosmology.lnPL_cb, nk, nz, None, None, io_lnP):
            pass  # the loop below as one array operation (no NaN; else the loop reports it)
        else:
            for i in range(nk):
                for j in range(nz):
                    if math.isnan(io_lnP[i*nz + j]):
                        log.spdlog_critical("{}: {}", fname, errnanit); raise SystemExit(1)
                    structs.cosmology.lnPL_cb[i, j] = io_lnP[i*nz + j]
        structs.cosmology.random = RandomNumber.get_instance().get()

    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Remove the P_cb table (cosmology.lnPL_cb): the call of a caller that
# has no cold dark matter + baryon spectrum to hand over. sigma2 aborts
# if a halo calculation is requested while no table is installed.
#
# Cache invalidation:
# bumps cosmology.random when a table was installed; a call with none
# installed changes nothing.
# ---------------------------------------------------------------------------
def clear_linear_power_spectrum_cb() -> None:
    """Free cosmology.lnPL_cb and redraw cosmology.random, if a table was installed.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::clear_linear_power_spectrum_cb (3ab49b0)

    Parameters:
      (none)

    Returns:
      nothing
    """
    # The table dropped, and a new key (C lines 3058-3066).
    fname = "clear_linear_power_spectrum_cb"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if structs.cosmology.lnPL_cb is not None:
        # free(cosmology.lnPL_cb): nothing in Python
        structs.cosmology.lnPL_cb = None
        structs.cosmology.random = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Install ln P_nonlin(log10k, z) from Cobaya.
#
# Same machinery as set_linear_power_spectrum, applied to cosmology.lnP /
# lnP_nk / lnP_nz: fdiff change scans, uniform-grid metadata for
# direct indexing (consumed by p_nonlin), NaN scan during
# the parallel fill, and a cosmology.random bump on update.
#
# Validation: io_lnP size must equal nk * nz, else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_non_linear_power_spectrum(io_log10k: np.ndarray, io_z: np.ndarray, io_lnP: np.ndarray) -> None:
    """Install ln P_NL in cosmology.lnP, as set_linear_power_spectrum does for ln P_lin (without the P_cb step), and
    redraw cosmology.random when it changed.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_non_linear_power_spectrum (3ab49b0)

    Parameters:
      io_log10k - log10 k grid, k in h/Mpc
      io_z      - redshift grid
      io_lnP    - flattened ln P_nonlin, io_lnP(i*nz + j) = ln P(k_i, z_j),
                  P in (Mpc/h)^3

    Returns:
      nothing
    """
    # The size (C lines 3096-3101).
    fname = "set_non_linear_power_spectrum"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if io_z.size*io_log10k.size != io_lnP.size:
        log.spdlog_critical(errorsz1d, fname, erriiwz, io_z.size*io_log10k.size, io_lnP.size)
        raise SystemExit(1)

    # A change of the sizes, the values, or either axis; `goto jump` is the flag goto_jump (C lines 3103-3133).
    cache_update = 0
    goto_jump = False
    if (structs.cosmology.lnP_nk != int(io_log10k.size) or
            structs.cosmology.lnP_nz != int(io_z.size) or
            structs.cosmology.lnP is None):
        cache_update = 1
    elif accel.USE_NUMBA:  # the three scans below as array comparisons
        nk, nz = structs.cosmology.lnP_nk, structs.cosmology.lnP_nz
        cache_update = (basics.fdiff_any(structs.cosmology.lnP[:nk, :nz], np.asarray(io_lnP).reshape(nk, nz)) or
                        basics.fdiff_any(structs.cosmology.lnP[:nk, nz], io_log10k) or
                        basics.fdiff_any(structs.cosmology.lnP[nk, :nz], io_z))
    else:
        for i in range(structs.cosmology.lnP_nk):
            for j in range(structs.cosmology.lnP_nz):
                if basics.fdiff(structs.cosmology.lnP[i, j], io_lnP[i*structs.cosmology.lnP_nz+j]):
                    cache_update = 1
                    goto_jump = True
                    break
            if goto_jump:
                break
        if not goto_jump:
            for i in range(structs.cosmology.lnP_nk):
                if basics.fdiff(structs.cosmology.lnP[i, structs.cosmology.lnP_nz], io_log10k[i]):
                    cache_update = 1
                    goto_jump = True
                    break
        if not goto_jump:
            for j in range(structs.cosmology.lnP_nz):
                if basics.fdiff(structs.cosmology.lnP[structs.cosmology.lnP_nk, j], io_z[j]):
                    cache_update = 1
                    goto_jump = True
                    break

    # jump: (C line 3133)

    if 1 == cache_update or 1 == force_cache_update_test:
        # The sizes (C lines 3137-3138).
        structs.cosmology.lnP_nk = int(io_log10k.size)
        structs.cosmology.lnP_nz = int(io_z.size)

        # Validate grid uniformity and precompute direct-index metadata.
        # p_nonlin uses these fields to skip the per-call binary search on
        # log10k & z
        # log10k axis: required to be a single uniform segment; the local arrays are declared without values
        # (C lines 3139-3160).
        s_start = np.empty(structs.MAX_GRID_SEGMENTS, dtype=np.int32)
        s_len = np.empty(structs.MAX_GRID_SEGMENTS, dtype=np.int32)
        s_xmin = np.empty(structs.MAX_GRID_SEGMENTS)
        s_inv_dx = np.empty(structs.MAX_GRID_SEGMENTS)
        nseg = basics.detect_uniform_segments(io_log10k,
                                              structs.cosmology.lnP_nk,
                                              1e-9, structs.MAX_GRID_SEGMENTS,
                                              s_start, s_len, s_xmin, s_inv_dx,
                                              "lnP log10k")
        if nseg != 1:
            log.spdlog_critical("{}: lnP log10k expected single uniform segment, got {}",
                                fname, nseg)
            raise SystemExit(1)
        structs.cosmology.lnP_log10k_min = s_xmin[0]
        structs.cosmology.lnP_log10k_inv_dx = s_inv_dx[0]

        # z axis: piecewise-uniform allowed (1..MAX_GRID_SEGMENTS segments) (C lines 3161-3168).
        structs.cosmology.lnP_z_nseg = basics.detect_uniform_segments(
            io_z, structs.cosmology.lnP_nz, 1e-9, structs.MAX_GRID_SEGMENTS,
            structs.cosmology.lnP_z_seg_start, structs.cosmology.lnP_z_seg_len,
            structs.cosmology.lnP_z_seg_xmin, structs.cosmology.lnP_z_seg_inv_dx,
            "lnP z")

        # The table reallocated (C lines 3169-3170).
        if structs.cosmology.lnP is not None:
            # free(cosmology.lnP): nothing in Python
            structs.cosmology.lnP = None
        structs.cosmology.lnP = basics.malloc2d(structs.cosmology.lnP_nk+1, structs.cosmology.lnP_nz+1)

        # OpenMP: parallel region with three `for nowait` loops (C lines 3172-3197): the log10k column, the z row,
        # and the values (collapse(2)), each with its NaN scan.
        if accel.USE_NUMBA and _fill_table_checked(structs.cosmology.lnP, structs.cosmology.lnP_nk,
                                                   structs.cosmology.lnP_nz, io_log10k, io_z, io_lnP):
            pass  # the three loops below as array operations (no NaN; else the loops report it)
        else:
            for i in range(structs.cosmology.lnP_nk):
                if math.isnan(io_log10k[i]):
                    log.spdlog_critical("{}: {}", fname, errnanit); raise SystemExit(1)
                structs.cosmology.lnP[i, structs.cosmology.lnP_nz] = io_log10k[i]
            for j in range(structs.cosmology.lnP_nz):
                if math.isnan(io_z[j]):
                    log.spdlog_critical("{}: {}", fname, errnanit); raise SystemExit(1)
                structs.cosmology.lnP[structs.cosmology.lnP_nk, j] = io_z[j]
            for i in range(structs.cosmology.lnP_nk):
                for j in range(structs.cosmology.lnP_nz):
                    if math.isnan(io_lnP[i * structs.cosmology.lnP_nz + j]):
                        log.spdlog_critical("{}: {}", fname, errnanit); raise SystemExit(1)
                    structs.cosmology.lnP[i, j] = io_lnP[i * structs.cosmology.lnP_nz + j]

        # A new key (C line 3198).
        structs.cosmology.random = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Set the per-bin multiplicative shear calibration
# nuisance.shear_calibration_m[i]. No cache key exists for m: the (1 + m)
# factors are applied at data-vector assembly (compute_*_masked in
# generic_interface.hpp), not through cached tables.
#
# Validation: shear_nbin set and equal to the input size, no NaN entries,
# else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_nuisance_shear_calib(M: np.ndarray) -> None:
    """Store the shear calibration m^i in nuisance.shear_calibration_m (no cache key: applied at data-vector assembly).

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_shear_calib (3ab49b0)

    Parameters:
      M - per-bin multiplicative shear bias m_i (length shear_nbin)

    Returns:
      nothing
    """
    # The size (C lines 3227-3234).
    fname = "set_nuisance_shear_calib"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if 0 == structs.redshift.shear_nbin:
        log.spdlog_critical(errorns2, fname, "shear_Nbin", 0); raise SystemExit(1)
    if structs.redshift.shear_nbin != int(M.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, M.size, structs.redshift.shear_nbin); raise SystemExit(1)

    # The values, with the NaN test (C lines 3235-3242).
    for i in range(structs.redshift.shear_nbin):
        if math.isnan(M[i]):  # can't compile w/ -O3 or -fast-math
            log.spdlog_critical(errnance2, fname, i, errnance); raise SystemExit(1)
        structs.nuisance.shear_calibration_m[i] = M[i]
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Set the per-bin source photo-z shift nuisance.photoz[0][0][i]
# (nz_source_photoz evaluates n(z - shift)).
#
# Cache invalidation:
# bumps nuisance.random_photoz_shear when any value
# changed (fdiff), so the source-side kernels and C_ell caches recompute;
# unchanged input leaves the key alone.
#
# Validation: shear_nbin set and equal to the input size, no NaN entries,
# else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_nuisance_shear_photoz(SP: np.ndarray) -> None:
    """Store the source photo-z shifts in nuisance.photoz[0][0][i], and redraw nuisance.random_photoz_shear on a
    change.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_shear_photoz (3ab49b0)

    Parameters:
      SP - per-bin source photo-z shifts (length shear_nbin)

    Returns:
      nothing
    """
    # The size (C lines 3271-3278).
    fname = "set_nuisance_shear_photoz"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if 0 == structs.redshift.shear_nbin:
        log.spdlog_critical(errorns2, fname, "shear_Nbin", 0); raise SystemExit(1)
    if structs.redshift.shear_nbin != int(SP.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, SP.size, structs.redshift.shear_nbin); raise SystemExit(1)

    # The values that changed, and a new key (C lines 3279-3293).
    cache_update = 0
    for i in range(structs.redshift.shear_nbin):
        if math.isnan(SP[i]):
            log.spdlog_critical(errnance2, fname, i, errnance); raise SystemExit(1)
        if basics.fdiff(structs.nuisance.photoz[0, 0, i], SP[i]):
            cache_update = 1
            structs.nuisance.photoz[0, 0, i] = SP[i]
    if 1 == cache_update or 1 == force_cache_update_test:
        structs.nuisance.random_photoz_shear = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Set the per-bin lens photo-z shift nuisance.photoz[1][0][i]
# (nz_lens_photoz shifts z before the stretch transform).
#
# Cache invalidation:
# bumps nuisance.random_photoz_clustering when any
# value changed (fdiff); unchanged input leaves the key alone.
#
# Validation: clustering_nbin set and equal to the input size, no NaN
# entries, else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_nuisance_clustering_photoz(CP: np.ndarray) -> None:
    """Store the lens photo-z shifts in nuisance.photoz[1][0][i], and redraw nuisance.random_photoz_clustering on a
    change.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_clustering_photoz (3ab49b0)

    Parameters:
      CP - per-bin lens photo-z shifts (length clustering_nbin)

    Returns:
      nothing
    """
    # The size (C lines 3321-3330).
    fname = "set_nuisance_clustering_photoz"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if 0 == structs.redshift.clustering_nbin:
        log.spdlog_critical(errorns2, fname, "clustering_Nbin", 0)
        raise SystemExit(1)
    if structs.redshift.clustering_nbin != int(CP.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, CP.size, structs.redshift.clustering_nbin)
        raise SystemExit(1)

    # The values that changed, and a new key (C lines 3332-3347).
    cache_update = 0
    for i in range(structs.redshift.clustering_nbin):
        if math.isnan(CP[i]):
            log.spdlog_critical(errnance2, fname, i, errnance)
            raise SystemExit(1)
        if basics.fdiff(structs.nuisance.photoz[1, 0, i], CP[i]):
            cache_update = 1
            structs.nuisance.photoz[1, 0, i] = CP[i]
    if 1 == cache_update or 1 == force_cache_update_test:
        structs.nuisance.random_photoz_clustering = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Set the per-bin lens photo-z stretch nuisance.photoz[1][1][i]
# (nz_lens_photoz rescales z around the fiducial bin mean
# redshift.clustering_zdist_z[ZDIST_MEAN] by 1/stretch).
#
# Cache invalidation:
# bumps nuisance.random_photoz_clustering when any
# value changed (fdiff); unchanged input leaves the key alone.
#
# Validation: clustering_nbin set and equal to the input size, no NaN
# entries, else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_nuisance_clustering_photoz_stretch(CPS: np.ndarray) -> None:
    """Store the lens photo-z stretches in nuisance.photoz[1][1][i], and redraw nuisance.random_photoz_clustering on
    a change.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_clustering_photoz_stretch (3ab49b0)

    Parameters:
      CPS - per-bin lens photo-z stretch factors (length clustering_nbin)

    Returns:
      nothing
    """
    # The size (C lines 3376-3386).
    fname = "set_nuisance_clustering_photoz_stretch"
    log.spdlog_debug("{}: {}", fname, errbegins)

    if 0 == structs.redshift.clustering_nbin:
        log.spdlog_critical(errorns2, fname, "clustering_Nbin", 0)
        raise SystemExit(1)
    if structs.redshift.clustering_nbin != int(CPS.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, CPS.size, structs.redshift.clustering_nbin)
        raise SystemExit(1)

    # The values that changed, and a new key (C lines 3388-3403).
    cache_update = 0
    for i in range(structs.redshift.clustering_nbin):
        if math.isnan(CPS[i]):
            log.spdlog_critical(errnance2, fname, i, errnance)
            raise SystemExit(1)
        if basics.fdiff(structs.nuisance.photoz[1, 1, i], CPS[i]):
            cache_update = 1
            structs.nuisance.photoz[1, 1, i] = CPS[i]
    if 1 == cache_update or 1 == force_cache_update_test:
        structs.nuisance.random_photoz_clustering = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: Ends", "set_nuisance_clustering_photoz_stretch")


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Set the per-bin linear galaxy bias b1 = nuisance.gb[0][i] (row layout in
# the block comment below).
#
# Cache invalidation:
# bumps nuisance.random_galaxy_bias when any value
# changed (fdiff); unchanged input leaves the key alone.
#
# Validation: clustering_nbin set and equal to the input size, no NaN
# entries, else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_nuisance_linear_bias(B1: np.ndarray) -> None:
    """Store the linear bias b1 in nuisance.gb[0][i], and redraw nuisance.random_galaxy_bias on a change.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_linear_bias (3ab49b0)

    Parameters:
      B1 - per-bin linear bias b1 (length clustering_nbin)

    Returns:
      nothing
    """
    # The size (C lines 3431-3439).
    fname = "set_nuisance_linear_bias"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if 0 == structs.redshift.clustering_nbin:
        log.spdlog_critical(errorns2, fname, "clustering_Nbin", 0); raise SystemExit(1)
    if structs.redshift.clustering_nbin != int(B1.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, B1.size, structs.redshift.clustering_nbin)
        raise SystemExit(1)

    # GALAXY BIAS ------------------------------------------
    # 1st index: b[0][i]: linear galaxy bias in clustering bin i
    #            b[1][i]: nonlinear b2 galaxy bias in clustering bin i
    #            b[2][i]: leading order tidal bs2 galaxy bias in clustering bin i
    #            b[3][i]: nonlinear b3 galaxy bias  in clustering bin i
    #            b[4][i]: amplitude of magnification bias in clustering bin i
    #            b[5][i]: nonlocal bK galaxy bias in clustering bin i
    # The values that changed, and a new key (C lines 3440-3461).
    cache_update = 0
    for i in range(structs.redshift.clustering_nbin):
        if math.isnan(B1[i]):
            log.spdlog_critical(errnance2, fname, i, errnance); raise SystemExit(1)
        if basics.fdiff(structs.nuisance.gb[0, i], B1[i]):
            cache_update = 1
            structs.nuisance.gb[0, i] = B1[i]
    if 1 == cache_update or 1 == force_cache_update_test:
        structs.nuisance.random_galaxy_bias = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Set the per-bin quadratic bias b2 = nuisance.gb[1][i] and derive the
# coevolution tidal bias gb[2][i] = bs2 = -(4/7)(b1 - 1) (zero when b2 is
# zero). Both are written for every bin whose b2 or derived bs2 changed
# (fdiff on each), so a change of b1 alone still updates bs2.
#
# Cache invalidation:
# bumps nuisance.random_galaxy_bias when any b2 or bs2
# changed; unchanged input leaves the key alone.
#
# Validation: clustering_nbin set, both inputs of that size, no NaN
# entries, else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_nuisance_nonlinear_bias(B1: np.ndarray, B2: np.ndarray) -> None:
    """Store b2 in nuisance.gb[1][i] and the derived tidal bias bs2 = -(4/7)(b1 - 1) (0 when b2 = 0) in
    nuisance.gb[2][i], and redraw nuisance.random_galaxy_bias on a change.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_nonlinear_bias (3ab49b0)

    Parameters:
      B1 - per-bin linear bias (enters only the derived bs2)
      B2 - per-bin quadratic bias b2 (length clustering_nbin)

    Returns:
      nothing
    """
    # The sizes (C lines 3492-3503).
    fname = "set_nuisance_nonlinear_bias"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if 0 == structs.redshift.clustering_nbin:
        log.spdlog_critical(errorns2, fname, "clustering_Nbin", 0); raise SystemExit(1)
    if structs.redshift.clustering_nbin != int(B1.size):
        log.spdlog_critical("{}: {} {}(!= {})", fname, erriiwz, B1.size, structs.redshift.clustering_nbin)
        raise SystemExit(1)
    if structs.redshift.clustering_nbin != int(B2.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, B2.size, structs.redshift.clustering_nbin); raise SystemExit(1)

    # GALAXY BIAS ------------------------------------------
    # 1st index: b[0][i]: linear galaxy bias in clustering bin i
    #            b[1][i]: nonlinear b2 galaxy bias in clustering bin i
    #            b[2][i]: leading order tidal bs2 galaxy bias in clustering bin i
    #            b[3][i]: nonlinear b3 galaxy bias  in clustering bin i
    #            b[4][i]: amplitude of magnification bias in clustering bin i
    #            b[5][i]: nonlocal bK galaxy bias in clustering bin i
    # The values that changed, and a new key (C lines 3504-3529).
    # Question (see the page, question 1): bs2 is always derived from b1, and set to 0 when b2 = 0.
    cache_update = 0
    for i in range(structs.redshift.clustering_nbin):
        if math.isnan(B1[i]) or math.isnan(B2[i]):
            log.spdlog_critical(errnance2, fname, i, errnance); raise SystemExit(1)
        # bs2 depends on both inputs: recompute the candidate first, so a
        # B1-only change with B2 fixed still updates the derived tidal bias;
        # the C's int 0 is converted to double by the conditional
        bs2 = 0.0 if almost_equal(B2[i], 0.) else (-4./7.)*(B1[i]-1.0)
        if basics.fdiff(structs.nuisance.gb[1, i], B2[i]) or basics.fdiff(structs.nuisance.gb[2, i], bs2):
            cache_update = 1
            structs.nuisance.gb[1, i] = B2[i]
            structs.nuisance.gb[2, i] = bs2
    if 1 == cache_update or 1 == force_cache_update_test:
        structs.nuisance.random_galaxy_bias = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Set the per-bin magnification-bias amplitude b_mag = nuisance.gb[4][i].
#
# Cache invalidation:
# bumps nuisance.random_galaxy_bias when any value
# changed (fdiff); unchanged input leaves the key alone.
#
# Validation: clustering_nbin set and equal to the input size, no NaN
# entries, else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_nuisance_magnification_bias(B_MAG: np.ndarray) -> None:
    """Store the magnification-bias amplitude in nuisance.gb[4][i], and redraw nuisance.random_galaxy_bias on a
    change.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_magnification_bias (3ab49b0)

    Parameters:
      B_MAG - per-bin magnification-bias amplitude (length clustering_nbin)

    Returns:
      nothing
    """
    # The size (C lines 3556-3564).
    fname = "set_nuisance_magnification_bias"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if 0 == structs.redshift.clustering_nbin:
        log.spdlog_critical(errorns2, fname, "clustering_Nbin", 0); raise SystemExit(1)
    if structs.redshift.clustering_nbin != int(B_MAG.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, B_MAG.size, structs.redshift.clustering_nbin)
        raise SystemExit(1)

    # GALAXY BIAS ------------------------------------------
    # 1st index: b[0][i]: linear galaxy bias in clustering bin i
    #            b[1][i]: nonlinear b2 galaxy bias in clustering bin i
    #            b[2][i]: leading order tidal bs2 galaxy bias in clustering bin i
    #            b[3][i]: nonlinear b3 galaxy bias  in clustering bin i
    #            b[4][i]: amplitude of magnification bias in clustering bin i
    #            b[5][i]: nonlocal bK galaxy bias in clustering bin i
    # The values that changed, and a new key (C lines 3565-3586).
    cache_update = 0
    for i in range(structs.redshift.clustering_nbin):
        if math.isnan(B_MAG[i]):
            log.spdlog_critical(errnance2, fname, i, errnance); raise SystemExit(1)
        if basics.fdiff(structs.nuisance.gb[4, i], B_MAG[i]):
            cache_update = 1
            structs.nuisance.gb[4, i] = B_MAG[i]
    if 1 == cache_update or 1 == force_cache_update_test:
        structs.nuisance.random_galaxy_bias = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Set the per-bin third-order bias b3nl = nuisance.gb[3][i] and nonlocal
# bias bK = nuisance.gb[5][i].
#
# Cache invalidation:
# bumps nuisance.random_galaxy_bias when any value
# changed (fdiff); unchanged input leaves the key alone.
#
# Validation: clustering_nbin set, both inputs of that size, no NaN
# entries, else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_nuisance_nonlocal_bias(B3nl: np.ndarray, BK: np.ndarray) -> None:
    """Store b3nl in nuisance.gb[3][i] and bK in nuisance.gb[5][i], and redraw nuisance.random_galaxy_bias on a
    change.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_nonlocal_bias (3ab49b0)

    Parameters:
      B3nl - per-bin third-order bias b3nl (length clustering_nbin)
      BK   - per-bin nonlocal bias bK (length clustering_nbin)

    Returns:
      nothing
    """
    # The sizes (C lines 3615-3627).
    fname = "set_nuisance_nonlocal_bias"
    log.spdlog_debug("{}: {}", fname, errbegins)
    if 0 == structs.redshift.clustering_nbin:
        log.spdlog_critical(errorns2, fname, "clustering_Nbin", 0); raise SystemExit(1)
    if structs.redshift.clustering_nbin != int(B3nl.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, B3nl.size, structs.redshift.clustering_nbin)
        raise SystemExit(1)
    if structs.redshift.clustering_nbin != int(BK.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, BK.size, structs.redshift.clustering_nbin)
        raise SystemExit(1)

    # GALAXY BIAS ------------------------------------------
    # 1st index: b[0][i]: linear galaxy bias in clustering bin i
    #            b[1][i]: nonlinear b2 galaxy bias in clustering bin i
    #            b[2][i]: leading order tidal bs2 galaxy bias in clustering bin i
    #            b[3][i]: nonlinear b3 galaxy bias  in clustering bin i
    #            b[4][i]: amplitude of magnification bias in clustering bin i
    #            b[5][i]: nonlocal bK galaxy bias in clustering bin i
    # The values that changed, and a new key (C lines 3628-3656).
    cache_update = 0
    for i in range(structs.redshift.clustering_nbin):
        if math.isnan(B3nl[i]):
            log.spdlog_critical(errnance2, fname, i, errnance); raise SystemExit(1)
        if basics.fdiff(structs.nuisance.gb[3, i], B3nl[i]):
            cache_update = 1
            structs.nuisance.gb[3, i] = B3nl[i]
        if math.isnan(BK[i]):
            log.spdlog_critical(errnance2, fname, i, errnance); raise SystemExit(1)
        if basics.fdiff(structs.nuisance.gb[5, i], BK[i]):
            cache_update = 1
            structs.nuisance.gb[5, i] = BK[i]
    if 1 == cache_update or 1 == force_cache_update_test:
        structs.nuisance.random_galaxy_bias = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Sampler-facing bias update: b1, b2 (+ derived bs2), b_mag, then b3nl/bK.
# Each stage bumps nuisance.random_galaxy_bias only on change.
# ---------------------------------------------------------------------------
def set_nuisance_bias_fastpt(
        B1: np.ndarray,
        B2: np.ndarray,
        B_MAG: np.ndarray,
        B3nl: np.ndarray,
        BK: np.ndarray) -> None:
    """All four bias setters in turn (the Python name set_nuisance_bias).

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_bias_fastpt (3ab49b0)

    Parameters: B1, per-bin linear bias b1; B2, per-bin quadratic bias b2; B_MAG, per-bin magnification-bias
    amplitude; B3nl, per-bin third-order bias b3nl; BK, per-bin nonlocal bias bK.
    Returns: nothing.
    """
    # The four stages (C lines 3681-3684).
    set_nuisance_linear_bias(B1)
    set_nuisance_nonlinear_bias(B1, B2)
    set_nuisance_magnification_bias(B_MAG)
    set_nuisance_nonlocal_bias(B3nl, BK)


# ---------------------------------------------------------------------------
# Backward-compatible bias update: as set_nuisance_bias_fastpt without the
# nonlocal b3nl/bK stage.
# ---------------------------------------------------------------------------
def set_nuisance_bias(B1: np.ndarray, B2: np.ndarray, B_MAG: np.ndarray) -> None:
    """The bias setters without b3nl and bK; the C++ alias kept for old callers.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_bias (3ab49b0)

    Parameters: B1, per-bin linear bias b1; B2, per-bin quadratic bias b2; B_MAG, per-bin magnification-bias
    amplitude.
    Returns: nothing.
    """
    # The three stages (C lines 3708-3710).
    set_nuisance_linear_bias(B1)
    set_nuisance_nonlinear_bias(B1, B2)
    set_nuisance_magnification_bias(B_MAG)


# ---------------------------------------------------------------------------
# Set the intrinsic-alignment amplitudes for the active nuisance.IA mode
# (array layout in the block comment below).
#
# IA_REDSHIFT_BINNING: per-bin ia[0][i] = A1, ia[1][i] = A2, ia[2][i] =
# b_TA, with a NaN scan. IA_REDSHIFT_EVOLUTION: ia[0][0..1] = (A_ia,
# eta_ia), ia[1][0..1] = (A2_ia, eta_ia_tt), ia[2][0] = b_TA, and the
# pivot nuisance.oneplusz0_ia = 1.62. Every call writes
# nuisance.c1rhocrit_ia = 0.01389; other IA modes change nothing else.
#
# Cache invalidation:
# bumps nuisance.random_ia when any stored value
# changed (fdiff); unchanged input leaves the key alone.
#
# Validation: shear_nbin set and each input at least shear_nbin long, else
# critical() + exit(1).
# ---------------------------------------------------------------------------
def set_nuisance_IA(A1: np.ndarray, A2: np.ndarray, BTA: np.ndarray) -> None:
    """Store the intrinsic-alignment amplitudes for the mode chosen by init_IA_fastpt, and redraw
    nuisance.random_ia on a change.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_nuisance_IA (3ab49b0)

    Parameters: A1, tidal-alignment amplitudes: per bin, or (A_ia, eta_ia) in slots 0-1 for IA_REDSHIFT_EVOLUTION;
    A2, tidal-torque amplitudes: per bin, or (A2_ia, eta_ia_tt); BTA, b_TA amplitudes: per bin, or slot 0 only.
    Returns: nothing.
    """
    fname = "set_nuisance_IA"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The bin count set, and each input long enough (C lines 3750-3761).
    if 0 == structs.redshift.shear_nbin:
        log.spdlog_critical(errorns2, fname, "shear_Nbin", 0); raise SystemExit(1)
    if structs.redshift.shear_nbin > int(A1.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, A1.size, structs.redshift.shear_nbin); raise SystemExit(1)
    if structs.redshift.shear_nbin > int(A2.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, A2.size, structs.redshift.shear_nbin); raise SystemExit(1)
    if structs.redshift.shear_nbin > int(BTA.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, BTA.size, structs.redshift.shear_nbin); raise SystemExit(1)
    # INTRINSIC ALIGMENT ------------------------------------------
    # ia[0][0] = A_ia          if(IA_NLA_LF || IA_REDSHIFT_EVOLUTION)
    # ia[0][1] = eta_ia        if(IA_NLA_LF || IA_REDSHIFT_EVOLUTION)
    # ia[0][2] = eta_ia_highz  if(IA_NLA_LF, Joachimi2012)
    # ia[0][3] = beta_ia       if(IA_NLA_LF, Joachimi2012)
    # ia[0][4] = LF_alpha      if(IA_NLA_LF, Joachimi2012)
    # ia[0][5] = LF_P          if(IA_NLA_LF, Joachimi2012)
    # ia[0][6] = LF_Q          if(IA_NLA_LF, Joachimi2012)
    # ia[0][7] = LF_red_alpha  if(IA_NLA_LF, Joachimi2012)
    # ia[0][8] = LF_red_P      if(IA_NLA_LF, Joachimi2012)
    # ia[0][9] = LF_red_Q      if(IA_NLA_LF, Joachimi2012)
    # ------------------
    # ia[1][0] = A2_ia        if IA_REDSHIFT_EVOLUTION
    # ia[1][1] = eta_ia_tt    if IA_REDSHIFT_EVOLUTION
    # ------------------
    # ia[2][MAX_SIZE_ARRAYS] = b_ta_z[MAX_SIZE_ARRAYS]

    # The normalization, written at every call (C lines 3779-3780).
    cache_update = 0
    structs.nuisance.c1rhocrit_ia = 0.01389

    # Per source bin, with a NaN scan (C lines 3782-3798).
    if structs.nuisance.IA == IA.IA_REDSHIFT_BINNING:
        for i in range(structs.redshift.shear_nbin):
            if math.isnan(A1[i]) or math.isnan(A2[i]) or math.isnan(BTA[i]):
                log.spdlog_critical(errnance2, fname, i, errnance); raise SystemExit(1)
            if (basics.fdiff(structs.nuisance.ia[0, i], A1[i]) or
                    basics.fdiff(structs.nuisance.ia[1, i], A2[i]) or
                    basics.fdiff(structs.nuisance.ia[2, i], BTA[i])):
                structs.nuisance.ia[0, i] = A1[i]
                structs.nuisance.ia[1, i] = A2[i]
                structs.nuisance.ia[2, i] = BTA[i]
                cache_update = 1

    # The power laws: A1(1) and A2(1) are read whatever the size check allowed, and no NaN scan (C lines 3799-3815).
    # Suspected bug (see the page): with one source bin and one-element vectors, A1(1) and A2(1) are out of range
    # (an Armadillo bounds error in C; an IndexError here).
    elif structs.nuisance.IA == IA.IA_REDSHIFT_EVOLUTION:
        structs.nuisance.oneplusz0_ia = 1.62
        if (basics.fdiff(structs.nuisance.ia[0, 0], A1[0]) or
                basics.fdiff(structs.nuisance.ia[0, 1], A1[1]) or
                basics.fdiff(structs.nuisance.ia[1, 0], A2[0]) or
                basics.fdiff(structs.nuisance.ia[1, 1], A2[1]) or
                basics.fdiff(structs.nuisance.ia[2, 0], BTA[0])):
            structs.nuisance.ia[0, 0] = A1[0]
            structs.nuisance.ia[0, 1] = A1[1]
            structs.nuisance.ia[1, 0] = A2[0]
            structs.nuisance.ia[1, 1] = A2[1]
            structs.nuisance.ia[2, 0] = BTA[0]
            cache_update = 1

    # A new key on a change (C lines 3816-3819).
    if 1 == cache_update or 1 == force_cache_update_test:
        structs.nuisance.random_ia = RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Declare the lens tomography: redshift.clustering_nbin = Ntomo and
# redshift.clustering_photoz = 4.
#
# Validation: 0 < Ntomo <= MAX_SIZE_ARRAYS, else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_lens_sample_size(Ntomo: int) -> None:
    """Set the number of lens bins and the (unread) photo-z mode flag; redraws no key.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_lens_sample_size (3ab49b0)

    Parameters: Ntomo, the number of lens tomographic bins.
    Returns: nothing.
    """
    fname = "set_lens_sample_size"

    # The range check (C lines 3844-3847).
    if not (Ntomo > 0) or Ntomo > structs.MAX_SIZE_ARRAYS:
        log.spdlog_critical(errorns, fname, "Ntomo", Ntomo, structs.MAX_SIZE_ARRAYS)
        raise SystemExit(1)

    # photo-z mode flag; no code in cosmolike_core reads it (C lines 3848-3850)
    structs.redshift.clustering_photoz = 4
    structs.redshift.clustering_nbin = Ntomo


# ---------------------------------------------------------------------------
# Install the lens n(z) table and derive the per-bin support.
#
# When the table changed (size or any entry, fdiff): rebuilds
# redshift.clustering_zdist_table as (Ntomo + 1) x nzbins with the z grid
# in row Ntomo, sets clustering_zdist_zall[RANGE_MIN] = max(z_0, 1e-5)
# and clustering_zdist_zall[RANGE_MAX] one grid spacing beyond the last
# z, and scans each column for its support: entries above 0.999e-8 of
# the column maximum, zmin = z of the first such entry, zmax = z of the
# last (clustering_zdist_z[RANGE_MIN/RANGE_MAX][k]; plain loops on
# purpose - see the inline comment). A column with no entry above the
# threshold is critical() + exit(1).
#
# Cache invalidation:
# bumps redshift.random_clustering first, then calls
# nz_lens_photoz(0.1, 0) so the static interpolant rebuilds here,
# single-threaded, and stores clustering_zdist_z[ZDIST_MEAN][k], the
# mean of bin k with no photo-z shift and no stretch (zmean_all): the
# fiducial means zmean() returns and the photo-z stretch rescales around.
#
# Validation: redshift.clustering_nbin already set and within
# MAX_SIZE_ARRAYS, else critical() + exit(1).
# ---------------------------------------------------------------------------

# The static locals of set_lens_sample (C lines 3905-3908): the reconstruction settings of the last call.
_set_lens_sample_reconstruction_cache = -1
_set_lens_sample_preparation_factor_cache = -1
_set_lens_sample_interpolation_cache = -1
_set_lens_sample_zmid_cache = -1


def set_lens_sample(input_table: np.ndarray) -> None:
    """Install the lens n(z): the table (one row per bin, the z row last), the whole range, each bin's support, a
    new redshift.random_clustering, the warmed interpolant, and the fiducial means with no shift and no stretch.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_lens_sample (3ab49b0)

    Parameters: input_table, the (nz, Ntomo+1) table: column 0 the z grid, column k+1 the n(z) of lens bin k
    (read_nz_sample's layout).
    Returns: nothing.
    """
    global _set_lens_sample_reconstruction_cache, _set_lens_sample_preparation_factor_cache
    global _set_lens_sample_interpolation_cache, _set_lens_sample_zmid_cache
    fname = "set_lens_sample"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The bin count, set before (C lines 3895-3898).
    Ntomo = structs.redshift.clustering_nbin
    if not (Ntomo > 0) or Ntomo > structs.MAX_SIZE_ARRAYS:
        log.spdlog_critical(errorns, fname, "Ntomo", Ntomo, structs.MAX_SIZE_ARRAYS); raise SystemExit(1)

    # Equal input values still need reloading after a reconstruction or
    # file-convention switch: bounds and fiducial means belong to the
    # selected curve, not just the file. Changing 3x to 5x narrows its
    # edges even when Akima remains enabled, and the Z_LOW/Z_MID reading
    # moves every histogram edge by half a cell (C lines 3900-3913).
    cache_update = int(
        (_set_lens_sample_reconstruction_cache != structs.Ntable.photoz_histogram_akima) or
        (_set_lens_sample_preparation_factor_cache != structs.Ntable.photoz_histogram_akima_factor) or
        (_set_lens_sample_interpolation_cache != structs.Ntable.photoz_interpolation_type) or
        (_set_lens_sample_zmid_cache != structs.Ntable.photoz_zmid_convention))

    # A new size or no table, else a comparison entry by entry; the first difference ends the scan, by break
    # (z column) or goto jump (a bin) (C lines 3914-3937).
    if (structs.redshift.clustering_nzbins != int(input_table.shape[0]) or
            None is structs.redshift.clustering_zdist_table):
        cache_update = 1
    else:
        for i in range(structs.redshift.clustering_nzbins):
            tab = structs.redshift.clustering_zdist_table  # alias
            # `cosmolike/generic_interface.cpp`, suspected bug 1: the stored table has the rows of the sample last
            # loaded, so after set_lens_sample_size raised the bin count, row Ntomo lies past it (an invalid read in C;
            # an IndexError here).
            z_v = structs.redshift.clustering_zdist_table[Ntomo]  # alias

            if basics.fdiff(z_v[i], input_table[i, 0]):
                cache_update = 1
                break
            jump = False
            for k in range(Ntomo):
                if basics.fdiff(tab[k, i], input_table[i, k+1]):
                    cache_update = 1
                    jump = True  # goto jump
                    break
            if jump: break

    # jump: (C line 3937)

    # The table rebuilt (C lines 3939-3957).
    if 1 == cache_update or 1 == force_cache_update_test:
        structs.redshift.clustering_nzbins = int(input_table.shape[0])
        nzbins = structs.redshift.clustering_nzbins  # alias

        if structs.redshift.clustering_zdist_table is not None:
            # free(redshift.clustering_zdist_table): nothing in Python
            structs.redshift.clustering_zdist_table = None
        structs.redshift.clustering_zdist_table = basics.malloc2d(Ntomo + 1, nzbins)

        tab = structs.redshift.clustering_zdist_table  # alias
        z_v = structs.redshift.clustering_zdist_table[Ntomo]  # alias

        for i in range(nzbins):
            z_v[i] = input_table[i, 0]
            for k in range(Ntomo):
                tab[k, i] = input_table[i, k+1]

        # The whole range: the lower end at least 1e-5, the upper one grid spacing beyond the last z
        # (C lines 3959-3962).
        structs.redshift.clustering_zdist_zall[structs.RANGE_MIN] = max(z_v[0], 1.e-5)

        structs.redshift.clustering_zdist_zall[structs.RANGE_MAX] = z_v[nzbins-1] + \
            (z_v[nzbins-1] - z_v[0]) / (float(nzbins) - 1.)

        for k in range(Ntomo):  # Set tomography bin boundaries
            # The bin support is where n(z) exceeds 0.999e-8 of its maximum.
            # Plain loops: under COSMOLIKE_AGGRESSIVE_MODE (-ffast-math, LTO)
            # the equivalent arma::find(nofz > c*nofz.max()) expression has
            # returned an empty index list for a valid n(z) column (C lines 3964-3987).
            nzmax = input_table[0, k+1]
            for i in range(1, nzbins):
                nzmax = max(nzmax, input_table[i, k+1])
            first = -1
            last = -1
            for i in range(nzbins):
                if input_table[i, k+1] > 0.999e-8*nzmax:
                    if first < 0: first = i
                    last = i
            if first < 0:
                log.spdlog_critical("{}: n(z) of bin {} has no positive entry", fname, k)
                raise SystemExit(1)
            structs.redshift.clustering_zdist_z[structs.RANGE_MIN, k] = z_v[first]
            structs.redshift.clustering_zdist_z[structs.RANGE_MAX, k] = z_v[last]
        # READ THE N(Z) FILE ENDS ------------

        # The new key, then the warm-up (C lines 3989-3991).
        structs.redshift.random_clustering = RandomNumber.get_instance().get()

        redshift_spline.nz_lens_photoz(0.1, 0)  # init static variables

        # The fiducial means: the n(z) with no photo-z shift and no stretch,
        # whatever the nuisance holds right now (a notebook may have set it
        # before loading the n(z)). The nuisance is written directly and
        # restored, so its cache key does not move; zmean_all is uncached,
        # so nothing keeps the identity values. The means are computed into
        # zm first and copied after, so every bin's stretch center inside
        # nz_lens_photoz is the stored value from before this load (C lines 3993-4015).
        zm = np.zeros(structs.MAX_SIZE_ARRAYS)
        shift = np.zeros(structs.MAX_SIZE_ARRAYS)
        stretch = np.zeros(structs.MAX_SIZE_ARRAYS)
        for k in range(Ntomo):
            shift[k] = structs.nuisance.photoz[1, 0, k]
            stretch[k] = structs.nuisance.photoz[1, 1, k]
            structs.nuisance.photoz[1, 0, k] = 0.0
            structs.nuisance.photoz[1, 1, k] = 1.0
        redshift_spline.zmean_all(zm)
        for k in range(Ntomo):
            structs.nuisance.photoz[1, 0, k] = shift[k]
            structs.nuisance.photoz[1, 1, k] = stretch[k]
            structs.redshift.clustering_zdist_z[structs.ZDIST_MEAN, k] = zm[k]
            log.spdlog_debug("{}: bin {} - {} = {}.", fname, k, "<z_l>", zm[k])

    # The settings of this call remembered (C lines 4017-4021).
    _set_lens_sample_reconstruction_cache = structs.Ntable.photoz_histogram_akima
    _set_lens_sample_preparation_factor_cache = structs.Ntable.photoz_histogram_akima_factor
    _set_lens_sample_interpolation_cache = structs.Ntable.photoz_interpolation_type
    _set_lens_sample_zmid_cache = structs.Ntable.photoz_zmid_convention
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Declare the source tomography: redshift.shear_nbin = Ntomo and
# redshift.shear_photoz = 4.
#
# Validation: 0 < Ntomo <= MAX_SIZE_ARRAYS, else critical() + exit(1).
# ---------------------------------------------------------------------------
def set_source_sample_size(Ntomo: int) -> None:
    """Set the number of source bins and the (unread) photo-z mode flag; redraws no key.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_source_sample_size (3ab49b0)

    Parameters: Ntomo, the number of source tomographic bins.
    Returns: nothing.
    """
    fname = "set_source_sample_size"

    # The range check (C lines 4046-4049).
    if not (Ntomo > 0) or Ntomo > structs.MAX_SIZE_ARRAYS:
        log.spdlog_critical(errorns, fname, "Ntomo", Ntomo, structs.MAX_SIZE_ARRAYS)
        raise SystemExit(1)

    # photo-z mode flag; no code in cosmolike_core reads it (C lines 4050-4052)
    structs.redshift.shear_photoz = 4
    structs.redshift.shear_nbin = Ntomo


# ---------------------------------------------------------------------------
# Install the source n(z) table and derive the per-bin support (source
# twin of set_lens_sample).
#
# When the table changed (size or any entry, fdiff): rebuilds
# redshift.shear_zdist_table as (Ntomo + 1) x nzbins with the z grid in
# row Ntomo, sets shear_zdist_zall[RANGE_MIN] = max(z_0, 1e-5) and
# shear_zdist_zall[RANGE_MAX] one grid spacing beyond the last z, and
# scans each column for its support: entries above 0.999e-8 of the
# column maximum, zmin = z of the first such entry (clamped to at least
# 1.001e-5), zmax = z of the last (plain loops on purpose - see the
# inline comment). A column with no entry above the threshold is
# critical() + exit(1), and so is a bin-0 zmin below
# shear_zdist_zall[RANGE_MIN] or a last-bin zmax above
# shear_zdist_zall[RANGE_MAX].
#
# Cache invalidation:
# bumps redshift.random_shear first, then warms the static interpolant
# with nz_source_photoz(0.1, 0) and prints zmean_source(k) at debug
# level, so both see the sample just installed.
#
# Validation: redshift.shear_nbin already set and within MAX_SIZE_ARRAYS,
# else critical() + exit(1).
# ---------------------------------------------------------------------------

# The static locals of set_source_sample (C lines 4108-4111): the reconstruction settings of the last call.
_set_source_sample_reconstruction_cache = -1
_set_source_sample_preparation_factor_cache = -1
_set_source_sample_interpolation_cache = -1
_set_source_sample_zmid_cache = -1


def set_source_sample(input_table: np.ndarray) -> None:
    """Install the source n(z): the table (one row per bin, the z row last), the whole range, each bin's support
    (lower ends at least 1.001e-5, checked against the range), a new redshift.random_shear, and the warmed
    interpolant.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::set_source_sample (3ab49b0)

    Parameters: input_table, the (nz, Ntomo+1) table: column 0 the z grid, column k+1 the n(z) of source bin k
    (read_nz_sample's layout).
    Returns: nothing.
    """
    global _set_source_sample_reconstruction_cache, _set_source_sample_preparation_factor_cache
    global _set_source_sample_interpolation_cache, _set_source_sample_zmid_cache
    fname = "set_source_sample"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The bin count, set before (C lines 4098-4101).
    Ntomo = structs.redshift.shear_nbin
    if not (Ntomo > 0) or Ntomo > structs.MAX_SIZE_ARRAYS:
        log.spdlog_critical(errorns, fname, "Ntomo", Ntomo, structs.MAX_SIZE_ARRAYS); raise SystemExit(1)

    # Equal input values still need reloading after a reconstruction or
    # file-convention switch: bounds and fiducial means belong to the
    # selected curve, not just the file. Changing 3x to 5x narrows its
    # edges even when Akima remains enabled, and the Z_LOW/Z_MID reading
    # moves every histogram edge by half a cell (C lines 4103-4116).
    cache_update = int(
        (_set_source_sample_reconstruction_cache != structs.Ntable.photoz_histogram_akima) or
        (_set_source_sample_preparation_factor_cache != structs.Ntable.photoz_histogram_akima_factor) or
        (_set_source_sample_interpolation_cache != structs.Ntable.photoz_interpolation_type) or
        (_set_source_sample_zmid_cache != structs.Ntable.photoz_zmid_convention))

    # A new size or no table, else a comparison entry by entry; the first difference ends the scan
    # (goto jump) (C lines 4117-4139).
    if (structs.redshift.shear_nzbins != int(input_table.shape[0]) or
            None is structs.redshift.shear_zdist_table):
        cache_update = 1
    else:
        tab = structs.redshift.shear_zdist_table  # alias
        # `cosmolike/generic_interface.cpp`, suspected bug 1: row Ntomo lies past the stored table when the bin count
        # grew since the last load (an invalid read in C; an IndexError here).
        z_v = structs.redshift.shear_zdist_table[Ntomo]  # alias
        for i in range(structs.redshift.shear_nzbins):
            if basics.fdiff(z_v[i], input_table[i, 0]):
                cache_update = 1
                break  # goto jump
            jump = False
            for k in range(Ntomo):
                if basics.fdiff(tab[k, i], input_table[i, k+1]):
                    cache_update = 1
                    jump = True  # goto jump
                    break
            if jump: break

    # jump: (C line 4139)

    # The table rebuilt (C lines 4141-4158).
    if 1 == cache_update or 1 == force_cache_update_test:
        structs.redshift.shear_nzbins = int(input_table.shape[0])
        nzbins = structs.redshift.shear_nzbins  # alias

        if structs.redshift.shear_zdist_table is not None:
            # free(redshift.shear_zdist_table): nothing in Python
            structs.redshift.shear_zdist_table = None
        structs.redshift.shear_zdist_table = basics.malloc2d(Ntomo + 1, nzbins)

        tab = structs.redshift.shear_zdist_table  # alias
        z_v = structs.redshift.shear_zdist_table[Ntomo]  # alias
        for i in range(nzbins):
            z_v[i] = input_table[i, 0]
            for k in range(Ntomo):
                tab[k, i] = input_table[i, k+1]

        # The whole range (C lines 4160-4161).
        structs.redshift.shear_zdist_zall[structs.RANGE_MIN] = max(z_v[0], 1.e-5)
        structs.redshift.shear_zdist_zall[structs.RANGE_MAX] = \
            z_v[nzbins-1] + (z_v[nzbins-1] - z_v[0]) / (float(nzbins) - 1.)

        for k in range(Ntomo):  # Set tomography bin boundaries
            # The bin support is where n(z) exceeds 0.999e-8 of its maximum.
            # Plain loops: under COSMOLIKE_AGGRESSIVE_MODE (-ffast-math, LTO)
            # the equivalent arma::find(nofz > c*nofz.max()) expression has
            # returned an empty index list for a valid n(z) column (C lines 4163-4186).
            nzmax = input_table[0, k+1]
            for i in range(1, nzbins):
                nzmax = max(nzmax, input_table[i, k+1])
            first = -1
            last = -1
            for i in range(nzbins):
                if input_table[i, k+1] > 0.999e-8*nzmax:
                    if first < 0: first = i
                    last = i
            if first < 0:
                log.spdlog_critical("{}: n(z) of bin {} has no positive entry", fname, k)
                raise SystemExit(1)
            structs.redshift.shear_zdist_z[structs.RANGE_MIN, k] = max(z_v[first], 1.001e-5)
            structs.redshift.shear_zdist_z[structs.RANGE_MAX, k] = z_v[last]

        # READ THE N(Z) FILE ENDS ------------
        # The bins inside the table's range (C lines 4188-4197).
        if (structs.redshift.shear_zdist_zall[structs.RANGE_MAX] <
                structs.redshift.shear_zdist_z[structs.RANGE_MAX, Ntomo-1] or
                structs.redshift.shear_zdist_zall[structs.RANGE_MIN] >
                structs.redshift.shear_zdist_z[structs.RANGE_MIN, 0]):
            log.spdlog_critical("{}: {} = {}, {} = {}", fname, "zhisto_min",
                                structs.redshift.shear_zdist_zall[structs.RANGE_MIN], "zhisto_max",
                                structs.redshift.shear_zdist_zall[structs.RANGE_MAX])
            log.spdlog_critical("{}: {} = {}, {} = {}", fname, "shear_zdist_zmin[0]",
                                structs.redshift.shear_zdist_z[structs.RANGE_MIN, 0],
                                "shear_zdist_zmax[redshift.shear_nbin-1]",
                                structs.redshift.shear_zdist_z[structs.RANGE_MAX, Ntomo-1])
            raise SystemExit(1)
        # bump the key before the warm-up, as set_lens_sample does: the
        # warm-up and the debug prints must see the sample just installed (C lines 4198-4204)
        structs.redshift.random_shear = RandomNumber.get_instance().get()
        redshift_spline.nz_source_photoz(0.1, 0)  # init static variables
        for k in range(Ntomo):
            log.spdlog_debug("{}: bin {} - {} = {}.", fname, k, "<z_s>", redshift_spline.zmean_source(k))

    # The settings of this call remembered (C lines 4206-4210).
    _set_source_sample_reconstruction_cache = structs.Ntable.photoz_histogram_akima
    _set_source_sample_preparation_factor_cache = structs.Ntable.photoz_histogram_akima_factor
    _set_source_sample_interpolation_cache = structs.Ntable.photoz_interpolation_type
    _set_source_sample_zmid_cache = structs.Ntable.photoz_zmid_convention
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# GET FUNCTIONS
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Baryonic suppression ratio P_hydro / P_DMO at (log10 k [h/Mpc], a), from
# the 2D interpolant loaded by init_baryons_contamination
# (PkRatio_baryons; returns 1 when no scenario is loaded).
# ---------------------------------------------------------------------------
def get_baryon_power_spectrum_ratio(log10k: float, a: float) -> float:
    """P_hydro/P_DMO of the loaded baryonic scenario at (log10 k, a), k in h/Mpc; no caller in the checkouts.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::get_baryon_power_spectrum_ratio (3ab49b0)

    Parameters: log10k, log10 of the wavenumber (h/Mpc); a, the scale factor.
    Returns: P_hydro / P_DMO at (k, a); 1 when no scenario is loaded.
    """
    # k in units of H0/c, then the ratio (C lines 4241-4242).
    KNL = math.pow(10.0, log10k)*structs.cosmology.coverH0
    return cosmo3D.PkRatio_baryons(KNL, a)


# ---------------------------------------------------------------------------
# COMPUTE FUNCTIONS
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Point-mass contribution to gamma_t for lens bin zl, source bin zs at
# angle theta (rad); forwards to PointMass::get_pm with the amplitudes
# stored via PointMass::set_pm_vector.
# ---------------------------------------------------------------------------
def compute_pm(zl: int, zs: int, theta: float) -> float:
    """PointMass::get_pm for one pair and angle; no caller in the checkouts.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::compute_pm (3ab49b0)

    Parameters: zl, the lens tomographic bin; zs, the source tomographic bin; theta, the angle (rad).
    Returns: the point-mass gamma_t contribution for the (zl, zs) pair at theta.
    """
    # The singleton's member (C line 4274).
    return PointMass.get_instance().get_pm(zl, zs, theta)


# ---------------------------------------------------------------------------
# Area-weighted centers of the log-spaced angular bins:
#
#   theta_i = (2/3) (th_max^3 - th_min^3) / (th_max^2 - th_min^2)
#
# over Ntable.Ntheta bins spanning [Ntable.vt[RANGE_MIN], Ntable.vt[RANGE_MAX]].
#
# Validation: Ntheta and the (vtmin, vtmax) range must be set (via
# init_binning_real_space), else critical() + exit(1).
# ---------------------------------------------------------------------------
def compute_binning_real_space() -> np.ndarray:
    """The area-weighted centers of the Ntable.Ntheta log-spaced angular bins, in radians.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::compute_binning_real_space (3ab49b0)

    Parameters: none (reads Ntable.Ntheta and Ntable.vt).
    Returns: an array of Ntable.Ntheta bin-center angles (rad).
    """
    fname = "compute_binning_real_space"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The binning set (C lines 4304-4309).
    if 0 == structs.Ntable.Ntheta:
        log.spdlog_critical(errornset, fname, "Ntable.Ntheta"); raise SystemExit(1)
    if not (structs.Ntable.vt[structs.RANGE_MAX] > structs.Ntable.vt[structs.RANGE_MIN]):
        log.spdlog_critical(errornset, fname, "Ntable.vt[RANGE_MAX] and Ntable.vt[RANGE_MIN]"); raise SystemExit(1)

    # The log step (C lines 4310-4313).
    logvtmin = math.log(structs.Ntable.vt[structs.RANGE_MIN])
    logvtmax = math.log(structs.Ntable.vt[structs.RANGE_MAX])
    logdt = (logvtmax - logvtmin)/structs.Ntable.Ntheta
    fac = (2./3.)

    # Each bin's area-weighted center (C lines 4315-4326).
    theta = np.zeros(structs.Ntable.Ntheta)
    for i in range(structs.Ntable.Ntheta):
        thetamin = math.exp(logvtmin + (i + 0.)*logdt)
        thetamax = math.exp(logvtmin + (i + 1.)*logdt)
        theta[i] = fac * (math.pow(thetamax, 3) - math.pow(thetamin, 3)) / \
            (thetamax*thetamax - thetamin*thetamin)
        log.spdlog_debug("{}: Bin {:d} - {} = {:.4e}, {} = {:.4e} and {} = {:.4e}",
                         fname, i, "theta_min [rad]", thetamin, "theta [rad]",
                         theta[i], "theta_max [rad]", thetamax)
    log.spdlog_debug("{}: {}", fname, errends)
    return theta


# ---------------------------------------------------------------------------
# Add the baryon principal-component expansion to a data vector:
#
#   dv(j) += sum_i Q(i) * PC(j, i)   wherever the IP mask is 1
#
# with the PCs from BaryonScenario::set_pcs; masked-out entries pass
# through unchanged.
#
# Validation: PCs set, PC column count >= size of Q, PC row count == size
# of dv, else critical() + exit(1).
# ---------------------------------------------------------------------------
def compute_add_baryons_pcs(Q: np.ndarray, dv: np.ndarray) -> np.ndarray:
    """Add sum_k Q_k PC_jk to each unmasked entry of a theory vector.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::compute_add_baryons_pcs (3ab49b0)

    Parameters: Q, the PC amplitudes (one per retained principal component); dv, the full-length data vector.
    Returns: the contaminated data vector (a modified copy of dv).
    """
    # dv is passed by value in C++: the function changes its own copy.
    dv = dv.copy()
    fname = "compute_add_baryons_pcs"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The components set and of matching sizes (C lines 4358-4368).
    bs = BaryonScenario.get_instance()
    if not bs.is_pcs_set():
        log.spdlog_critical(errornset, fname, "baryon PCs"); raise SystemExit(1)
    if bs.get_pcs()[0, :].size < Q.size:
        log.spdlog_critical("{}: invalid PC amplitude vector / eigenvectors", fname); raise SystemExit(1)
    if bs.get_pcs()[:, 0].size != dv.size:
        log.spdlog_critical(errorsz1d, fname, erriiwz, bs.get_pcs()[:, 0].size, dv.size)
        raise SystemExit(1)

    # The sum over components, on the unmasked rows (C lines 4369-4377).
    for j in range(int(dv.size)):
        for i in range(int(Q.size)):
            if IP.get_instance().get_mask(j):
                dv[j] += Q[i] * bs.get_pcs_2(j, i)
    log.spdlog_debug("{}: {}", fname, errends)
    return dv


# ---------------------------------------------------------------------------
# Class IP MEMBER FUNCTIONS
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Load the measured data vector (column 1 of the file) into the
# full-length masked view and the squeezed (masked-entries-only) view.
#
# Writes data_masked_(i) = value * mask(i) over the full ndata_ range and
# data_masked_sqzd_ at the compact index get_index_sqzd(i) for unmasked
# entries. Requires set_mask first (ndata_ and the index map come from
# it). Sets is_data_set_.
#
# Validation: mask set, file row count == ndata_, consistent squeezed
# indices, else critical() + exit(1).
# ---------------------------------------------------------------------------
def IP_set_data(self: "IP", datavector_filename: str) -> None:
    """Read the data file (column 1, one row per entry), zero the masked entries, and fill the squeezed copy.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::IP::set_data (3ab49b0)

    Parameters: self, the IP singleton; datavector_filename, the data-vector file (column 1 the value, ndata_ rows).
    Returns: nothing.
    """
    fname = "IP::set_data"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The mask first (C lines 4416-4418).
    if not (self.is_mask_set_):
        log.spdlog_critical(self.errornset, fname, "mask"); raise SystemExit(1)

    # The two vectors sized, uninitialized (set_size) (C lines 4420-4422).
    self.data_masked_ = np.empty(self.ndata_)

    self.data_masked_sqzd_ = np.empty(self.ndata_sqzd_)

    # The file, one row per entry (C lines 4424-4429).
    self.data_filename_ = datavector_filename

    table = read_table(datavector_filename)
    if int(table.shape[0]) != self.ndata_:
        log.spdlog_critical("{}: inconsistent data vector", fname); raise SystemExit(1)

    # Rows read by position (the page's Tests to run, 1), masked, and squeezed (C lines 4430-4442).
    for i in range(structs.like.Ndata):
        self.data_masked_[i] = table[i, 1]
        self.data_masked_[i] *= self.get_mask(i)
        if self.get_mask(i) == 1:
            if self.get_index_sqzd(i) < 0:
                log.spdlog_critical("{}: {} mask operation", fname, errleii); raise SystemExit(1)
            self.data_masked_sqzd_[self.get_index_sqzd(i)] = self.data_masked_[i]
    self.is_data_set_ = True
    log.spdlog_debug("{}: {}", fname, errends)


IP.set_data = IP_set_data


# ---------------------------------------------------------------------------
# Load the covariance, mask and invert it, and build the squeezed copies.
#
# Accepted formats (read_table columns): 3 = (i, j, cov); 4 = (i, j,
# gauss, non-gauss) summed; 10 = legacy CosmoCov layout, cov = col 8 +
# col 9. The stored triangle is symmetrized; off-diagonal entries are
# zeroed when either index is masked.
#
# When the kk bandpower probe is configured, the trailing kk block (last
# nbins_kk rows/columns) is divided by the Hartlap alpha from
# init_cmb_auto_bandpower before inversion:
# alpha = (N_sim - N_data - 2)/(N_sim - 1) < 1 is the Hartlap et al.
# 2007 debias of a simulation-estimated inverse covariance. Inflating
# the covariance block by 1/alpha shrinks the kk block of the joint
# inverse by exactly alpha only when kk has no cross-covariance with
# the other probes.
#
# Stages after assembly: eigenvalue scan (any negative eigenvalue is
# critical() + exit(1)), arma::inv, an inverse residual check in
# correlation units, re-masking of the inverse (masked
# rows/columns zeroed, diagonal included, so they cannot leak into chi2),
# then compaction of covariance and inverse into the ndata_sqzd_ square
# matrices. Sets is_inv_cov_set_.
# ---------------------------------------------------------------------------
_SET_INV_COV_VERSION = 1  # not in the C: the version of IP_set_inv_cov's cached inverses (pycosmolike/npyio.py),
#                           raised when its inversion or its checks change


def IP_set_inv_cov(self: "IP", cov_filename: str) -> None:
    """Read, mask, check, and invert the covariance (through its correlation matrix), apply the Hartlap factor to
    the kk block when band powers are configured, and fill the squeezed covariance and inverse.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::IP::set_inv_cov (3ab49b0)

    Parameters: self, the IP singleton; cov_filename, the covariance file in one of the accepted column layouts.
    Returns: nothing.
    """
    fname = "IP::set_inv_cov"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The mask first (C lines 4478-4480).
    if not (self.is_mask_set_):
        log.spdlog_critical(self.errornset, fname, "mask"); raise SystemExit(1)

    # The file, and the matrices sized: the full one zeroed, the squeezed ones uninitialized (C lines 4482-4488).
    self.cov_filename_ = cov_filename
    table = read_table(cov_filename)

    self.cov_masked_ = np.empty((self.ndata_, self.ndata_))
    self.cov_masked_[:, :] = 0.0  # .zeros()
    self.cov_masked_sqzd_ = np.empty((self.ndata_sqzd_, self.ndata_sqzd_))
    self.inv_cov_masked_sqzd_ = np.empty((self.ndata_sqzd_, self.ndata_sqzd_))

    # The entries by column layout; off-diagonal entries masked and mirrored (C lines 4490-4548).
    if (accel.USE_NUMBA and table.shape[1] in (3, 4, 10)
            and _set_inv_cov_fill_nb(table, int(table.shape[1]), self.mask_, structs.like.Ndata, self.cov_masked_)):
        pass  # the Numba kernel of the three loops below (accel.py): done
    elif table.shape[1] == 3:
        # OpenMP: parallel for over i, schedule(static) (C line 4494)
        for i in range(int(table.shape[0])):
            j = int(table[i, 0])
            k = int(table[i, 1])
            self.cov_masked_[j, k] = table[i, 2]
            if j != k:
                # apply mask to off-diagonal covariance elements
                self.cov_masked_[j, k] *= self.get_mask(j)
                self.cov_masked_[j, k] *= self.get_mask(k)
                # m(i,j) = m(j,i)
                self.cov_masked_[k, j] = self.cov_masked_[j, k]
    elif table.shape[1] == 4:
        # OpenMP: parallel for over i, schedule(static) (C line 4511)
        for i in range(int(table.shape[0])):
            j = int(table[i, 0])
            k = int(table[i, 1])
            self.cov_masked_[j, k] = table[i, 2] + table[i, 3]
            if j != k:
                # apply mask to off-diagonal covariance elements
                self.cov_masked_[j, k] *= self.get_mask(j)
                self.cov_masked_[j, k] *= self.get_mask(k)
                # m(i,j) = m(j,i)
                self.cov_masked_[k, j] = self.cov_masked_[j, k]
    elif table.shape[1] == 10:
        # OpenMP: parallel for over i, schedule(static) (C line 4528)
        for i in range(int(table.shape[0])):
            j = int(table[i, 0])
            k = int(table[i, 1])
            self.cov_masked_[j, k] = table[i, 8] + table[i, 9]
            if j != k:
                # apply mask to off-diagonal covariance elements
                self.cov_masked_[j, k] *= self.get_mask(j)
                self.cov_masked_[j, k] *= self.get_mask(k)
                # m(i,j) = m(j,i)
                self.cov_masked_[k, j] = self.cov_masked_[j, k]
    else:
        log.spdlog_critical("{}: invalid format for cov file = {}", fname, cov_filename)
        raise SystemExit(1)

    # The Hartlap factor on the trailing kk block (C lines 4550-4565).
    if 1 == IPCMB.get_instance().is_kk_bandpower():
        cmb = IPCMB.get_instance()
        N5x2pt = self.ndata_ - cmb.get_nbins_kk_bandpower()
        if not (N5x2pt > 0):
            log.spdlog_critical("{}, {}: inconsistent dv size and number of binning in (kk)",
                                fname, self.ndata_, cmb.get_nbins_kk_bandpower()); raise SystemExit(1)
        hartlap_factor = cmb.get_alpha_Hartlap_cov_kkkk()
        # OpenMP: parallel for collapse(2) over i, j, schedule(static) (C line 4559)
        for i in range(N5x2pt, self.ndata_):
            for j in range(N5x2pt, self.ndata_):
                self.cov_masked_[i, j] /= hartlap_factor

    # Ask OpenBLAS for one thread (a pthreads build keeps it; an OpenMP
    # build follows omp_get_max_threads() at its next call, see
    # set_blas_single_threaded), then hold the dense algebra itself on one
    # thread with the scope guard. The scope closes before the masking
    # loops, which keep their own requested team size.
    #
    # Invert the CORRELATION matrix, never the raw covariance. A joint
    # data vector mixes probes whose variances span many orders of
    # magnitude (counts ~1e4 next to two-point entries ~1e-15 in the
    # cluster 6x2pt+N vector), so the raw matrix's condition number
    # leaves arma::inv's LU factorization almost no correct digits:
    # the residual test below caught wrong inverses from the raw-matrix
    # path at max |R R^-1 - I| = 1.7e-4 (threaded BLAS) and 3.5e-3 (one
    # BLAS thread) on matrices whose equilibrated form inverts to 1e-13.
    # R = C/(sigma_i sigma_j) is scale invariant with a unit diagonal,
    # solve(R, I) gives R^-1 column by column, and
    # (C^-1)_ij = (R^-1)_ij/(sigma_i sigma_j) restores the covariance
    # inverse. The sibling IPCluster::set_inv_cov uses this same
    # equilibrated solve, for the same measured reason (C lines 4567-4586).
    set_blas_single_threaded()

    # The scope of the guard (C lines 4587-4629): its constructor caps the OpenMP team at one, the end of the
    # `with` block (the C++ destructor) restores the team it found.
    with ScopedSerialAlgebra():
        # Every variance positive (C lines 4589-4595).
        for i in range(self.ndata_):
            if not (self.cov_masked_[i, i] > 0.0):
                log.spdlog_critical("{}: non-positive variance {} at entry {}",
                                    fname, self.cov_masked_[i, i], i)
                raise SystemExit(1)

        # Not in the C: on the NPY path, the inverse computed by an earlier setup from the same masked covariance
        # (with the same linear algebra; pycosmolike/npyio.py, load_inverse) is loaded, and the eigenvalue
        # check, the solve, and the residual check below are skipped. This is safe because a copy is written only
        # after those checks have passed on exactly this matrix (its bytes are in the copy's key) and the loaded
        # inverse is the computed one bit for bit (its SHA-256 is checked); the text path always computes, as the
        # C++ does.
        inv_copy = None
        cached = None
        if npyio.mode == "npy":
            inv_copy = npyio.inverse_path("set_inv_cov", _SET_INV_COV_VERSION, self.cov_masked_)
            cached = npyio.load_inverse(inv_copy, self.cov_masked_.shape, "set_inv_cov")
        if cached is not None:
            self.inv_cov_masked_ = cached
        else:
            # The positivity check also runs on the correlation matrix: raw
            # eigenvalues carry round-off of order 1e-16 times the largest
            # eigenvalue, which crosses zero exactly when the scales are mixed (C lines 4597-4610).
            sigma = np.sqrt(np.diag(self.cov_masked_))
            sigma_pair = np.outer(sigma, sigma)  # sigma*sigma.t()
            corr = self.cov_masked_/sigma_pair  # element-wise, as Armadillo's Mat / Mat
            eigvals = np.linalg.eigvalsh(corr)  # arma::eig_sym: the eigenvalues, ascending
            for i in range(self.ndata_):
                if not (eigvals[i] > 0.0):
                    log.spdlog_critical("{}: masked correlation matrix not positive definite "
                                        "(eigenvalue {} = {})", fname, i, eigvals[i])
                    raise SystemExit(1)

            # Solve R X = I: each column of X is the solution for one unit
            # vector on the right-hand side, so X is R^-1. A wrong inverse would
            # change every chi2; stop here if the residual exceeds tolerance (C lines 4612-4627).
            # arma::solve returns false on failure; np.linalg.solve raises LinAlgError instead, only for an exactly
            # singular matrix (Armadillo may first try an approximate solution); the residual check catches a poor
            # inverse.
            ident = np.eye(self.ndata_, self.ndata_)
            inv_corr = np.empty((0, 0))
            try:
                inv_corr = np.linalg.solve(corr, ident)
                solved = True
            except np.linalg.LinAlgError:
                solved = False
            if not solved:
                log.spdlog_critical("{}: inversion of the masked correlation matrix failed",
                                    fname)
                raise SystemExit(1)
            residual = np.abs(corr @ inv_corr - ident).max()
            if not (residual < 1.0e-8):
                log.spdlog_critical("{}: the inverse of the masked correlation matrix is wrong "
                                    "(max |R R^-1 - I| = {})", fname, residual)
                raise SystemExit(1)
            self.inv_cov_masked_ = inv_corr/sigma_pair
            if inv_copy is not None:  # not in the C: the checks passed, so the inverse is kept (above)
                npyio.save_inverse(inv_copy, self.inv_cov_masked_, "set_inv_cov")

    # apply mask again to make sure numerical errors in matrix inversion don't
    # cause problems. Also, set diagonal elements corresponding to datavector
    # elements outside mask to 0, so that they don't contribute to chi2 (C lines 4631-4641)
    # OpenMP: parallel for over i, schedule(static) (C line 4634)
    if accel.USE_NUMBA:  # the Numba kernel of this loop and the next (accel.py)
        if not _set_inv_cov_masks_nb(self.ndata_, self.mask_, self.index_sqzd_, self.cov_masked_,
                                     self.inv_cov_masked_, self.cov_masked_sqzd_, self.inv_cov_masked_sqzd_):
            log.spdlog_critical("{}: {} mask operation", fname, errleii); raise SystemExit(1)
        self.is_inv_cov_set_ = True
        log.spdlog_debug("{}: {}", fname, errends)
        return
    for i in range(self.ndata_):
        self.inv_cov_masked_[i, i] *= self.get_mask(i)*self.get_mask(i)
        for j in range(i):
            self.inv_cov_masked_[i, j] *= self.get_mask(i)*self.get_mask(j)
            self.inv_cov_masked_[j, i] = self.inv_cov_masked_[i, j]

    # The squeezed copies of the covariance and the inverse (C lines 4643-4664).
    # OpenMP: parallel for collapse(2) over i, j, schedule(static) (C line 4643)
    for i in range(self.ndata_):
        for j in range(self.ndata_):
            if (self.mask_[i] > 0.99) and (self.mask_[j] > 0.99):
                if self.get_index_sqzd(i) < 0:
                    log.spdlog_critical("{}: {} mask operation", fname, errleii); raise SystemExit(1)
                if self.get_index_sqzd(j) < 0:
                    log.spdlog_critical("{}: {} mask operation", fname, errleii); raise SystemExit(1)
                idxa = self.get_index_sqzd(i)
                idxb = self.get_index_sqzd(j)
                self.cov_masked_sqzd_[idxa, idxb] = self.cov_masked_[i, j]
                self.inv_cov_masked_sqzd_[idxa, idxb] = self.inv_cov_masked_[i, j]
    self.is_inv_cov_set_ = True
    log.spdlog_debug("{}: {}", fname, errends)


IP.set_inv_cov = IP_set_inv_cov


@accel.njit
def _set_inv_cov_fill_nb(table, ncols, mask, Ndata, cov):
    """Numba kernel of IP_set_inv_cov's loops over the file's rows (3, 4, or 10 columns), in their order and
    operations: the entry (j, k), masked by get_mask(j) and get_mask(k) off the diagonal, mirrored to (k, j).

    Parameters: table [nrows][ncols], the file; ncols; mask [ndata] (int); Ndata, like.Ndata, get_mask's bound;
        cov [ndata][ndata], written.
    Returns: True, or False before writing anything when an index is out of the range the plain loop accepts (the
        caller then runs the plain loop, which reports it).
    """
    n = cov.shape[0]
    for i in range(table.shape[0]):
        j = int(table[i, 0])
        k = int(table[i, 1])
        if j < 0 or k < 0 or j >= n or k >= n or j > Ndata or k > Ndata:
            return False
    for i in range(table.shape[0]):
        j = int(table[i, 0])
        k = int(table[i, 1])
        if ncols == 3:
            cov[j, k] = table[i, 2]
        elif ncols == 4:
            cov[j, k] = table[i, 2] + table[i, 3]
        else:
            cov[j, k] = table[i, 8] + table[i, 9]
        if j != k:
            cov[j, k] *= mask[j]
            cov[j, k] *= mask[k]
            cov[k, j] = cov[j, k]
    return True


@accel.njit
def _set_inv_cov_masks_nb(ndata, mask, index_sqzd, cov, inv_cov, cov_sqzd, inv_cov_sqzd):
    """Numba kernel of IP_set_inv_cov's last two loops: the mask applied again to the inverse (mirrored), then the
    squeezed copies of the covariance and the inverse, in the plain loops' order and operations.

    Parameters: ndata; mask [ndata] (int); index_sqzd [ndata] (int); cov, inv_cov [ndata][ndata] (inv_cov
        written); cov_sqzd, inv_cov_sqzd [ndata_sqzd][ndata_sqzd], written.
    Returns: True, or False when a kept entry has a negative squeezed index (the plain loop's fatal error).
    """
    for i in range(ndata):
        inv_cov[i, i] *= mask[i]*mask[i]
        for j in range(i):
            inv_cov[i, j] *= mask[i]*mask[j]
            inv_cov[j, i] = inv_cov[i, j]
    for i in range(ndata):
        for j in range(ndata):
            if mask[i] > 0.99 and mask[j] > 0.99:
                if index_sqzd[i] < 0 or index_sqzd[j] < 0:
                    return False
                cov_sqzd[index_sqzd[i], index_sqzd[j]] = cov[i, j]
                inv_cov_sqzd[index_sqzd[i], index_sqzd[j]] = inv_cov[i, j]
    return True


# ---------------------------------------------------------------------------
# chi2 of a theory vector against the stored data on the squeezed views:
#
#   delta = sqzd(theory) - data_masked_sqzd_
#   chi2  = delta^T inv_cov_masked_sqzd_ delta
#
# Masked entries never enter (the squeezed views drop them).
#
# Validation: data, mask and inverse covariance set; theory vector of full
# length like.Ndata; a negative chi2 is critical() + exit(1).
# ---------------------------------------------------------------------------
def IP_get_chi2(self: "IP", datavector: np.ndarray) -> float:
    """chi2 = (t - d)^T C^-1 (t - d) on the squeezed vectors; stops on missing inputs, a wrong length, or a
    negative chi2.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::IP::get_chi2 (3ab49b0)

    Parameters: self, the IP singleton; datavector, the theory vector at full (unmasked) length like.Ndata.
    Returns: chi2 (non-negative).
    """
    fname = "IP::get_chi2"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # Data, mask, inverse, and the length (C lines 4694-4705).
    if not (self.is_data_set_):
        log.spdlog_critical(self.errornset, fname, "data_vector"); raise SystemExit(1)
    if not (self.is_mask_set_):
        log.spdlog_critical(self.errornset, fname, "mask"); raise SystemExit(1)
    if not (self.is_inv_cov_set_):
        log.spdlog_critical(self.errornset, fname, "inv_cov"); raise SystemExit(1)
    if int(datavector.size) != structs.like.Ndata:
        log.spdlog_critical(errorsz1d, fname, erriiwz, datavector.size, structs.like.Ndata); raise SystemExit(1)
    # The C's commented-out loop over the full vectors (C lines 4706-4717):
    # double chi2 = 0.0;
    # #pragma omp parallel for collapse (2) reduction(+:chi2) schedule(static)
    # for (int i=0; i<like.Ndata; i++) {
    #   for (int j=0; j<like.Ndata; j++) {
    #     if (this->get_mask(i) && this->get_mask(j)) {
    #       const double x = datavector(i) - this->get_dv_masked(i);
    #       const double y = datavector(j) - this->get_dv_masked(j);
    #       chi2 += x*this->get_inv_cov_masked(i,j)*y;
    #     }
    #   }
    # }

    # The quadratic form on the squeezed vectors (C lines 4719-4721).
    delta = self.sqzd_theory_data_vector(datavector) - \
        self.data_masked_sqzd_
    chi2 = np.dot(delta, self.inv_cov_masked_sqzd_ @ delta)

    # A negative chi2 stops the program (C lines 4723-4727).
    if chi2 < 0.0:
        log.spdlog_critical("{}: chi2 = {} (invalid)", fname, chi2); raise SystemExit(1)
    log.spdlog_debug("{}: {}", fname, errends)
    return chi2


IP.get_chi2 = IP_get_chi2


# ---------------------------------------------------------------------------
# Scatter a squeezed vector back to full length: unmasked entries return
# to their original positions, masked entries are 0 (inverse of
# sqzd_theory_data_vector).
#
# Validation: input length == ndata_sqzd_ and consistent squeezed indices,
# else critical() + exit(1).
# ---------------------------------------------------------------------------
def IP_expand_theory_data_vector_from_sqzd(self: "IP", input_: np.ndarray) -> np.ndarray:
    """Put a squeezed vector back at full length, zeros at the masked entries.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::IP::expand_theory_data_vector_from_sqzd
    (3ab49b0)

    Parameters: self, the IP singleton; input_ (C's `input`, a Python built-in's name), the squeezed vector
    (length ndata_sqzd_).
    Returns: the full-length vector (masked entries zero).
    """
    fname = "IP::expand_theory_data_vector_from_sqzd"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The length (C lines 4748-4750).
    if self.ndata_sqzd_ != int(input_.size):
        log.spdlog_critical("{}: invalid input data vector", fname); raise SystemExit(1)

    # Each unmasked entry back at its place (C lines 4751-4761).
    result = np.zeros(self.ndata_)
    for i in range(self.ndata_):
        if self.mask_[i] > 0.99:
            if self.get_index_sqzd(i) < 0:
                log.spdlog_critical("{}: {} mask operation", fname, errleii); raise SystemExit(1)
            result[i] = input_[self.get_index_sqzd(i)]
    log.spdlog_debug("{}: {}", fname, errends)
    return result


IP.expand_theory_data_vector_from_sqzd = IP_expand_theory_data_vector_from_sqzd


# ---------------------------------------------------------------------------
# Compact a full-length vector to its unmasked entries, ordered by
# get_index_sqzd (the layout data_masked_sqzd_ and the squeezed
# covariance use).
#
# Validation: input length == ndata_, else critical() + exit(1).
# ---------------------------------------------------------------------------
def IP_sqzd_theory_data_vector(self: "IP", input_: np.ndarray) -> np.ndarray:
    """Keep the unmasked entries of a full-length vector, in the squeezed order.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::IP::sqzd_theory_data_vector (3ab49b0)

    Parameters: self, the IP singleton; input_ (C's `input`), the full-length vector (length ndata_).
    Returns: the squeezed vector of unmasked entries (length ndata_sqzd_).
    """
    fname = "IP::sqzd_theory_data_vector"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The length (C lines 4788-4790).
    if self.ndata_ != int(input_.size):
        log.spdlog_critical("{}: invalid input data vector", fname); raise SystemExit(1)

    # The unmasked entries, compacted (C lines 4791-4798).
    result = np.zeros(self.ndata_sqzd_)
    for i in range(self.ndata_):
        if self.get_mask(i) > 0.99:
            result[self.get_index_sqzd(i)] = input_[i]
    log.spdlog_debug("{}: {}", fname, errends)
    return result


IP.sqzd_theory_data_vector = IP_sqzd_theory_data_vector


# The C's disabled ima::RealData::set_PMmarg, kept out of the build by a block comment (C lines 4808-4927; the
# `cosmolike/generic_interface.cpp`, suspected bug 7), copied here as comments:
# /*
# // ---------------------------------------------------------------------------
# // Disabled code: the enclosing block comment keeps this RealData method out
# // of the build.
# //
# // Point-mass marginalization of gamma_t: updates the masked inverse
# // covariance in place with the Sherman-Morrison-Woodbury identity
# //
# //   invC -= invC U (I + U^T invC U)^-1 U^T invC
# //
# // with the (ndata x Nlens) template U read from U_PMmarg_file as (row,
# // lens bin, value) triples, masked rows zeroed. Checks the central block
# // and the corrected inverse for positive definiteness, then refreshes the
# // reduced-dimension covariance and inverse copies.
# //
# // Parameters:
# //   U_PMmarg_file - three-column (row index, lens bin, value) table for U
# //
# // Returns:
# //   void
# // ---------------------------------------------------------------------------
# void ima::RealData::set_PMmarg(std::string U_PMmarg_file)
# {
#   if (!(this->is_mask_set_))
#   {
#     critical(
#       errornset, "set_PMmarg", "mask"
#     );
#     exit(1);
#   }
#
#   arma::Mat<double> table = ima::read_table(U_PMmarg_file);
#   if (table.n_cols!=3){
#     critical(
#       "\x1b[90m{}\x1b[0m: U_PMmarg_file should has three columns, but has {}!"
#       "set_PMmarg", table.n_cols);
#     exit(1);
#   }
#   // U has shape of Ndata x Nlens
#   arma::Mat<double> U;
#   U.set_size(this->ndata_, tomo.clustering_Nbin);
#   U.zeros();
#   for (int i=0; i<static_cast<int>(table.n_rows); i++)
#   {
#     const int j = static_cast<int>(table(i,0));
#     const int k = static_cast<int>(table(i,1));
#     U(j,k) = static_cast<double>(table(i,2)) * this->get_mask(j);
#   };
#   // Calculate precision matrix correction
#   // invC * U * (I+UT*invC*U)^-1 * UT * invC
#   // one thread for the dense products, the inversion and the eigenvalue
#   // checks (ScopedSerialAlgebra: the OpenMP OpenBLAS hazard of
#   // IP::set_inv_cov); the scope runs to the end of this function
#   [[maybe_unused]] const cosmolike_interface::ScopedSerialAlgebra serial_algebra;
#   arma::Mat<double> iden = arma::eye<arma::Mat<double>>(tomo.clustering_Nbin, tomo.clustering_Nbin);
#   arma::Mat<double> central_block = iden + U.t() * this->inv_cov_masked_ * U;
#   // test positive-definite
#   vector eigvals = arma::eig_sym(central_block);
#   for(int i=0; i<tomo.clustering_Nbin; i++)
#   {
#     if(eigvals(i)<=0.0){
#       critical("{}: central block not positive definite!", "set_PMmarg");
#       exit(-1);
#     }
#   }
#   arma::Mat<double> invcov_PMmarg = this->inv_cov_masked_ * U
#     * arma::inv_sympd(central_block) * U.t() * this->inv_cov_masked_;
#   //invcov_PMmarg.save("PMmarg_invcov_corr.h5", arma::hdf5_binary);
#   // add the PM correction to inverse covariance
#   for (int i=0; i<this->ndata_; i++)
#   {
#     invcov_PMmarg(i,i) *= this->get_mask(i);
#     this->inv_cov_masked_(i,i) -= invcov_PMmarg(i,i);
#     for (int j=0; j<i; j++)
#     {
#       double corr = this->get_mask(i)*this->get_mask(j)*(invcov_PMmarg(i,j)+invcov_PMmarg(j,i))/2.0;
#       this->inv_cov_masked_(i,j) -= corr;
#       this->inv_cov_masked_(j,i) -= corr;
#     }
#   }
#   // examine again the positive-definite-ness
#   vector eigvals_corr = arma::eig_sym(this->inv_cov_masked_);
#   for(int i=0; i<tomo.clustering_Nbin; i++)
#   {
#     if(eigvals(i)<0){
#       critical("{}: PM-marged invcov not positive definite!", "set_PMmarg");
#       exit(-1);
#     }
#   }
#
#   // Update the reduced covariance and precision matrix
#   for(int i=0; i<this->ndata_; i++)
#   {
#     for(int j=0; j<this->ndata_; j++)
#     {
#       if((this->mask_(i)>0.99) && (this->mask_(j)>0.99))
#       {
#         if(this->get_index_reduced_dim(i) < 0)
#         {
#           critical("\x1b[90m{}\x1b[0m: logical error, internal"
#             " inconsistent mask operation", "set_PMmarg");
#           exit(1);
#         }
#         if(this->get_index_reduced_dim(j) < 0)
#         {
#           critical("\x1b[90m{}\x1b[0m: logical error, internal"
#             " inconsistent mask operation", "set_PMmarg");
#           exit(1);
#         }
#
#         this->cov_masked_reduced_dim_(this->get_index_reduced_dim(i),
#           this->get_index_reduced_dim(j)) = this->cov_masked_(i,j);
#
#         this->inv_cov_masked_reduced_dim_(this->get_index_reduced_dim(i),
#           this->get_index_reduced_dim(j)) = this->inv_cov_masked_(i,j);
#       }
#     }
#   }
#   //this->inv_cov_masked_.save("cocoa_invcov_PMmarg_masked.h5",arma::hdf5_binary);
# }
# */


# ---------------------------------------------------------------------------
# Class IPCMB MEMBER FUNCTIONS
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Load the HealPix window applied to the w_xk real-space cross
# correlation: cmb.healpixwin[l] = column 1 of the file,
# cmb.healpixwin_ncls = row count. Sets is_wxk_healpix_window_set_.
# ---------------------------------------------------------------------------
def IPCMB_set_wxk_healpix_window(self: "IPCMB", healpixwin_filename: str) -> None:
    """Read the HealPix pixel window (column 1, one row per l) into cmb.healpixwin.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::IPCMB::set_wxk_healpix_window (3ab49b0)

    Parameters: self, the IPCMB singleton (params_ is structs.cmb); healpixwin_filename, a table whose column 1 is
    the window (row = l).
    Returns: nothing.
    """
    fname = "IPCMB::set_wxk_healpix_window"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The file, the window reallocated and filled (C lines 4957-4967).
    table = read_table(healpixwin_filename)
    self.params_.healpixwin_ncls = int(table.shape[0])
    if self.params_.healpixwin is not None:
        # free(this->params_->healpixwin): nothing in Python
        self.params_.healpixwin = None
    self.params_.healpixwin = basics.malloc1d(self.params_.healpixwin_ncls)
    for i in range(self.params_.healpixwin_ncls):
        self.params_.healpixwin[i] = float(table[i, 1])
    self.is_wxk_healpix_window_set_ = True
    log.spdlog_debug("{}: {}", fname, errends)


IPCMB.set_wxk_healpix_window = IPCMB_set_wxk_healpix_window


# ---------------------------------------------------------------------------
# Load the kk bandpower binning matrix, nbins x (lmax - lmin + 1), into
# cmb.binning_matrix_kk. Requires set_kk_binning_bandpower first (sizes
# and the bandpower flag), else critical() + exit(1). Sets
# is_kk_binning_matrix_set_.
# ---------------------------------------------------------------------------
def IPCMB_set_kk_binning_mat(self: "IPCMB", binned_matrix_filename: str) -> None:
    """Read the band-power binning matrix, nbp x (lmax - lmin + 1), into cmb.binning_matrix_kk; requires
    set_kk_binning_bandpower first.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::IPCMB::set_kk_binning_mat (3ab49b0)

    Parameters: self, the IPCMB singleton; binned_matrix_filename, the file of the matrix.
    Returns: nothing.
    """
    fname = "IPCMB::set_kk_binning_mat"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The band powers declared first (C lines 4993-4996).
    if not self.is_kk_bandpower_:
        log.spdlog_critical(erroric0, fname, "is_kk_bandpower"); raise SystemExit(1)
    table = read_table(binned_matrix_filename)

    # The sizes (C lines 4998-5001).
    nbp = self.get_nbins_kk_bandpower()
    lmax = self.get_lmax_kk_bandpower()
    lmin = self.get_lmin_kk_bandpower()
    ncl = lmax - lmin + 1

    # The matrix reallocated and filled (C lines 5003-5017).
    if self.params_.binning_matrix_kk is not None:
        # free(this->params_->binning_matrix_kk): nothing in Python
        self.params_.binning_matrix_kk = None
    self.params_.binning_matrix_kk = basics.malloc2d(nbp, ncl)

    # `cosmolike/generic_interface.cpp`, suspected bug 6: the file's size is never compared with nbp x ncl; a smaller
    # file is read out of range (an IndexError here).
    # OpenMP: parallel for over i, schedule(static) (C line 5008)
    for i in range(nbp):
        for j in range(ncl):
            self.params_.binning_matrix_kk[i, j] = table[i, j]
    log.spdlog_debug("{}: kk binning matrix has {} x {} elements", fname, nbp, ncl)
    log.spdlog_debug("{}: {}", fname, errends)
    self.is_kk_binning_matrix_set_ = True


IPCMB.set_kk_binning_mat = IPCMB_set_kk_binning_mat


# ---------------------------------------------------------------------------
# Load the per-band kk theory offsets (column 0 of the file), or zeros
# when the filename is empty. Requires set_kk_binning_bandpower first,
# else critical() + exit(1). Sets is_kk_offset_set_.
# ---------------------------------------------------------------------------
def IPCMB_set_kk_theory_offset(self: "IPCMB", theory_offset_filename: str) -> None:
    """Read the band powers' theory offsets (column 0) into cmb.theory_offset_kk, or zeros for an empty file name.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::IPCMB::set_kk_theory_offset (3ab49b0)

    Parameters: self, the IPCMB singleton; theory_offset_filename, the column-0 offsets file ("" installs zeros).
    Returns: nothing.
    """
    fname = "IPCMB::set_kk_theory_offset"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The band powers declared first (C lines 5041-5043).
    if not self.is_kk_bandpower_:
        log.spdlog_critical(erroric0, fname, "is_kk_bandpower"); raise SystemExit(1)

    # The offsets reallocated (C lines 5044-5048).
    nbp = self.get_nbins_kk_bandpower()
    if self.params_.theory_offset_kk is not None:
        # free(this->params_->theory_offset_kk): nothing in Python
        self.params_.theory_offset_kk = None
    self.params_.theory_offset_kk = basics.malloc1d(nbp)

    # From the file, or zeros (C lines 5050-5064).
    # `cosmolike/generic_interface.cpp`, suspected bug 6: the file's length is never compared with nbp (an IndexError
    # here).
    if not (len(theory_offset_filename) == 0):
        table = read_table(theory_offset_filename)
        for i in range(nbp):
            self.params_.theory_offset_kk[i] = float(table[i, 0])
    else:
        for i in range(nbp):
            self.params_.theory_offset_kk[i] = 0.0
    log.spdlog_debug("{}: CMB theory offset has {} elements", fname, nbp)
    log.spdlog_debug("{}: {}", fname, errends)
    self.is_kk_offset_set_ = True


IPCMB.set_kk_theory_offset = IPCMB_set_kk_theory_offset


# ---------------------------------------------------------------------------
# Declare the kk bandpower compression: cmb.nbp_kk bands over multipoles
# [lmin, lmax], and raise the is_kk_bandpower_ flag that gates the other
# kk setters and the Hartlap scaling in IP::set_inv_cov.
#
# Validation: nb, lmin, lmax > 0, else critical() + exit(1).
# ---------------------------------------------------------------------------
def IPCMB_set_kk_binning_bandpower(self: "IPCMB", nb: int, lmin: int, lmax: int) -> None:
    """Set the number of band powers and their multipole range (cmb.nbp_kk, cmb.lbp_kk), and turn on the
    band-power path.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::IPCMB::set_kk_binning_bandpower (3ab49b0)

    Parameters: self, the IPCMB singleton; nb, the number of kk band powers (cmb.nbp_kk); lmin, the lowest
    multipole entering the bands (cmb.lbp_kk[RANGE_MIN]); lmax, the highest (cmb.lbp_kk[RANGE_MAX]).
    Returns: nothing.
    """
    fname = "IPCMB::set_kk_binning_bandpower"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # Each value positive (C lines 5096-5104).
    if not (nb > 0):
        log.spdlog_critical(errorns2, fname, "nbins", nb); raise SystemExit(1)
    if not (lmin > 0):
        log.spdlog_critical(errorns2, fname, "lmin", lmin); raise SystemExit(1)
    if not (lmax > 0):
        log.spdlog_critical(errorns2, fname, "lmax", lmax); raise SystemExit(1)
    log.spdlog_debug(debugsel, fname, "nbins", nb)
    log.spdlog_debug(debugsel, fname, "lmin", lmin)
    log.spdlog_debug(debugsel, fname, "lmax", lmax)

    # The flag and the values (C lines 5108-5113).
    self.is_kk_bandpower_ = True  # = 1 in C, a bool member
    self.params_.nbp_kk = nb
    self.params_.lbp_kk[structs.RANGE_MIN] = lmin
    self.params_.lbp_kk[structs.RANGE_MAX] = lmax
    log.spdlog_debug("{}: {}", fname, errends)


IPCMB.set_kk_binning_bandpower = IPCMB_set_kk_binning_bandpower


# ---------------------------------------------------------------------------
# Class PointMass MEMBER FUNCTIONS
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Point-mass contribution to gamma_t(theta) for lens bin zl, source bin zs:
#
#   pm = 4 pi (G/c^2) B_zl 1e13 g_tomo(a_l, zs) / (theta^2 chi_l a_l^3)
#
# with a_l = 1/(1 + zmean(zl)), chi_l = chi(a_l), B_zl = pm_[zl] from
# set_pm_vector, g_tomo the lens efficiency of source bin zs, and
# Goverc2 = 1.6e-23. The a_l^3 (rather than a_l) in the denominator
# matches the DES y3_production convention.
#
# Units: chi is in cosmolike's c/H0 units (cosmo3D.c; coverH0 =
# 2997.92 Mpc/h), theta in rad, g_tomo dimensionless. Goverc2 =
# 1.6e-23 is G/c^2 = 4.79e-20 Mpc/Msun divided by coverH0, i.e. G/c^2
# in c/H0 distance units per Msun/h; the 1e13 then puts the sampled
# amplitude B_zl in units of 10^13 Msun/h, and the returned gamma_t
# is dimensionless.
# ---------------------------------------------------------------------------
def PointMass_get_pm(self: "PointMass", zl: int, zs: int, theta: float) -> float:
    """The point-mass term of gamma_t for lens bin zl, source bin zs, and angle theta in radians.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::PointMass::get_pm (3ab49b0)

    Parameters: self, the PointMass singleton; zl, the lens tomographic bin; zs, the source tomographic bin;
    theta, the angle (rad).
    Returns: the point-mass gamma_t contribution for the (zl, zs) pair at theta.
    """
    fname = "PointMass::get_pm"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The lens at its bin's fiducial mean (C lines 5162-5164).
    # Question (see the page, question 2): which definition of B the priors assume; G/c^2 rounded to 1.6e-23.
    Goverc2 = 1.6e-23
    a_lens = 1.0/(1.0 + redshift_spline.zmean(zl))
    chi_lens = cosmo3D.chi(a_lens)
    log.spdlog_debug("{}: {}", fname, errends)

    # The term, in the C's order of operations (C lines 5166-5167).
    return 4*math.pi*Goverc2*self.pm_[zl]*1.e+13 * \
        redshift_spline.g_tomo(a_lens, zs)/(theta*theta)/(chi_lens*a_lens*a_lens*a_lens)


PointMass.get_pm = PointMass_get_pm


# ---------------------------------------------------------------------------
# BaryonScenario MEMBER FUNCTIONS
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Register the baryon scenarios entering the PCA from one delimited string
# (separators: "/", space, tab). Each token is normalized by
# get_baryon_sim_name_and_tag and stored as "name-tag"; writes nscenarios_
# and sets is_scenarios_set_.
#
# Validation: an empty string is critical() + exit(1).
# ---------------------------------------------------------------------------
def BaryonScenario_set_scenarios(self: "BaryonScenario", scenarios: str) -> None:
    """Register the baryonic scenarios of the PCA from one string separated by '/', spaces, or tabs, each label
    normalized by get_baryon_sim_name_and_tag.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::BaryonScenario::set_scenarios (3ab49b0)

    Parameters: self, the BaryonScenario singleton; scenarios, the delimited scenario list.
    Returns: nothing.
    """
    fname = "BaryonScenario::set_scenarios"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # Tabs and spaces, then newlines, trimmed at both ends; an empty string stops (C lines 5203-5209).
    lines = []  # lines.reserve(50)
    scenarios = scenarios.strip("\t ")  # boost::trim_if(scenarios, boost::is_any_of("\t "))
    scenarios = scenarios.strip("\n")  # boost::trim_if(scenarios, boost::is_any_of("\n"))
    if len(scenarios) == 0:
        log.spdlog_critical("{}: invalid string input (empty)", fname); raise SystemExit(1)

    log.spdlog_debug("{}: Selecting baryon scenarios for PCA", fname)

    # The tokens (boost::split with token_compress_on: a run of separators is one), each normalized
    # (C lines 5213-5224).
    lines = re.split("[/ \t]+", scenarios)
    nscenarios = 0
    for it in lines:
        name, tag = get_baryon_sim_name_and_tag(it)
        self.scenarios_[nscenarios] = name + "-" + str(tag); nscenarios += 1
    self.nscenarios_ = nscenarios
    self.is_scenarios_set_ = True
    log.spdlog_debug("{}: {} scenarios are registered", fname, self.nscenarios_)
    log.spdlog_debug("{}: Registering baryon scenarios for PCA done!", fname)
    log.spdlog_debug("{}: {}", fname, errends)


BaryonScenario.set_scenarios = BaryonScenario_set_scenarios


# ---------------------------------------------------------------------------
# Overload that also records the scenario library file (set_sims_file) and
# expands range tokens: "root-a-b" (two dashes) registers root-min(a,b)
# through root-(max(a,b) - 1), the upper tag exclusive. Single-tag tokens
# behave as in the one-argument overload.
# ---------------------------------------------------------------------------
def BaryonScenario_set_scenarios_2(self: "BaryonScenario", data_sims: str, scenarios: str) -> None:
    """As set_scenarios, after recording the HDF5 library file, with ranges: a label root-a-b registers the tags
    min(a,b) to max(a,b)-1.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::BaryonScenario::set_scenarios (2) (3ab49b0)

    Parameters: self, the BaryonScenario singleton; data_sims, the scenario library file (set_sims_file);
    scenarios, the delimited scenario list ("root-a-b" expands a tag range).
    Returns: nothing.
    """
    fname = "BaryonScenario::set_scenarios"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The library file, then the string trimmed; an empty string stops (C lines 5243-5251).
    self.set_sims_file(data_sims)
    lines = []  # lines.reserve(50)
    scenarios = scenarios.strip("\t ")  # boost::trim_if(scenarios, boost::is_any_of("\t "))
    scenarios = scenarios.strip("\n")  # boost::trim_if(scenarios, boost::is_any_of("\n"))
    if len(scenarios) == 0:
        log.spdlog_critical("{}: invalid string input (empty)", fname)
        raise SystemExit(1)

    log.spdlog_debug("{}: Selecting baryon scenarios for PCA", fname)

    # The tokens (boost::split with token_compress_on) (C line 5255).
    lines = re.split("[/ \t]+", scenarios)

    nscenarios = 0
    for it in lines:
        # check if the name contains 2 dashes (range) begins ----------------------
        # Each dash from the right: the part after it cast to int (boost::lexical_cast<int>, which throws on a
        # non-numeric part; Python's int() raises ValueError) (C lines 5259-5269).
        tags = []
        root = it
        count = 0
        pos = 0
        while (pos := root.rfind("-")) != -1:  # std::string::npos
            tag = int(root[pos+1:])  # boost::lexical_cast<int>
            tags.append(tag)
            root = root[0:pos]
            count += 1
        # check if the name contains 2 dashes (range) ends ------------------------

        # A range registers min(a,b) to max(a,b)-1; otherwise the token itself (C lines 5271-5284).
        if 2 == count:
            a = min(tags[0], tags[1])
            b = max(tags[0], tags[1])
            for i in range(a, b):
                sim = root + "-" + str(i)
                name, tag = get_baryon_sim_name_and_tag(sim)
                self.scenarios_[nscenarios] = name + "-" + str(tag); nscenarios += 1
        else:
            name, tag = get_baryon_sim_name_and_tag(it)
            self.scenarios_[nscenarios] = name + "-" + str(tag); nscenarios += 1
    self.nscenarios_ = nscenarios
    self.is_scenarios_set_ = True
    log.spdlog_debug("{}: {} scenarios are registered", fname, self.nscenarios_)
    log.spdlog_debug("{}: Registering baryon scenarios for PCA done!", fname)
    log.spdlog_debug("{}: {}", fname, errends)


BaryonScenario.set_scenarios_2 = BaryonScenario_set_scenarios_2

# } // end namespace cosmolike_interface (C line 5296)
