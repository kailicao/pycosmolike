"""The C++ interface of the cluster likelihood (namespace cosmolike_interface), written beside the core interface
without editing it: the setters of the global `cluster` (structs_cluster.py), the joint theory vector ss, gs, gg, cg,
N, cc, cs with the two data-vector-level parts of the model (the Y transform of cluster lensing and the
scale-dependent selection bias), and the singleton IPCluster (mask, data vector, inverse covariance, chi^2).

Translates cosmolike/generic_interface_cluster.hpp and cosmolike/generic_interface_cluster.cpp (cocoa-cosmolike-core
3ab49b0), namespace cosmolike_interface. The namespace is this module; the nested namespace cluster_block is a class
of constants (`cluster_block.ss` for `cluster_block::ss`). The conventions are generic_interface.py's: Armadillo's
columns and matrices are NumPy arrays (`arma::Col<int>` int32; size constructors zero-fill, `set_size` is
`np.empty`); a singleton's `get_instance()` is a static method returning one instance kept in a module variable; a
member defined outside its class is a module function `IPCluster_<member>` attached to the class right after it.
The core interface's RandomNumber, read_table, compute_binning_real_space, PointMass, set_blas_single_threaded, and
ScopedSerialAlgebra are called through `generic_interface`; spdlog through `log.py` (`{}` formats kept).
"""
import math
import sys

import numpy as np

from pycosmolike.legacy import log
from pycosmolike.legacy.cosmolike import (basics, cosmo2D, cosmo2D_cluster, cosmo3D, generic_interface, halo_cluster,
                                          redshift_spline, redshift_spline_cluster, structs, structs_cluster)


# ---------------------------------------------------------------------------
# generic_interface_cluster.hpp (header lines 1-325). The includes (header lines 1-22) are this module's imports;
# `using namespace std::literals` (line 5) and the header guard (lines 24-25) need nothing in Python.
# ---------------------------------------------------------------------------

# ============================================================================
# [SECTION] PYTHON INTERFACE OF THE 4x2pt + N CLUSTER ANALYSIS
# ============================================================================
#
# Everything the cluster likelihood needs on the C++ side, written next to
# (and without editing) generic_interface.cpp/.hpp:
#
#   1. setters of the global `cluster` (structs_cluster.h): model choices,
#      probes, richness bins, selection kernels <phi_i|z>, tomographic
#      pairs, mass-observable relation (MOR) and selection-bias parameters.
#      Each setter checks sizes and NaNs and draws a new cache key from
#      RandomNumber only when a value actually changed (fdiff), exactly as
#      the galaxy setters of generic_interface.cpp do (the pair setter
#      init_cluster_pairs always draws, as init_ntomo_powerspectra does);
#   2. the joint data vector ss, gs, gg, cg, N, cc, cs (lighthouse order):
#      block sizes and starts, and the masked theory vector, including the
#      data-vector-level parts of the model: the Y transform of cluster
#      lensing (eq 15 of arXiv 2503.13631, Park et al. 2021) and the
#      scale-dependent selection bias (eq 23);
#   3. IPCluster, the measurement side of the joint vector (mask, data,
#      covariance, chi2). The core IP singleton cannot hold it: its mask
#      setter is hard-wired to the Mx2pt block sizes, and it inverts the
#      full covariance, which is singular in Y space (see IPCluster).
#
# The Python arrays of the cluster statistics, indexed by the bins
# themselves, live in cosmo2D_wrapper_cluster.cpp/.hpp.
#
# Joint data-vector layout (Nt = Ntable.Ntheta, NL = cluster.richness_nbin,
# NRP = NL (NL + 1)/2 richness pairs; blocks in this order):
#
#   ss  xi+ then xi-   [shear pair][theta]              2 Nt Npower_ss
#   gs  gamma_t        [ggl pair][theta]                Nt Npower_gs
#   gg  w_gg           [lens bin][theta]                Nt Npower_gg
#   cg  w_cg           [cg pair][lambda][theta]         Nt NL Npower_cg
#   N   counts         [cluster z bin][lambda]          Nz_c NL
#   cc  w_cc           [cluster z bin][lambda pair][theta]  Nt NRP Npower_cc
#   cs  Sigma (or gamma_t without the Y transform)
#                      [cs pair][lambda][theta]         Nt NL Npower_cs
#
# Every block keeps its slots whether or not its probe is on (a disabled
# block is zeroed by the mask), so 4x2pt+N (gg + cg + N + cc + cs) and
# 6x2pt+N (all seven) read the same data, mask and covariance files.
#
# Files: the data vector and the covariance must be in the space of the
# model. With cluster.ytransform = 1 the cs rows are Sigma = T gamma_t
# and the covariance carries T C T^T on the cs blocks (eq 31); the last
# theta bin of every cs row is identically zero there and IPCluster always
# masks it.

# namespace cosmolike_interface { (header line 76): this module.


# ---------------------------------------------------------------------------
# Block indices of the joint data vector (the order of the layout above).
# ---------------------------------------------------------------------------
class cluster_block:
    """The block indices of the joint data vector, in its order (namespace cluster_block, header lines 82-92).

    Translates: cosmolike/generic_interface_cluster.hpp#cosmolike_interface::cluster_block (3ab49b0)
    """

    ss = 0     # cosmic shear xi+ and xi-
    gs = 1     # galaxy-galaxy lensing gamma_t
    gg = 2     # galaxy clustering w_gg
    cg = 3     # cluster-galaxy clustering w_cg
    N = 4      # cluster counts
    cc = 5     # cluster-cluster clustering w_cc
    cs = 6     # cluster lensing (Sigma or gamma_t)
    count = 7  # number of blocks


# Number of parameters of each cluster nuisance vector (header lines 94-96).
cluster_nmor_lognormal = 4  # ln lambda_0, A, sigma_int, B
cluster_nselection = 4      # see structs_cluster.h


# ============================================================================
# [SECTION] CLASS IPCluster: MASK, DATA AND COVARIANCE OF THE JOINT VECTOR
# ============================================================================
#
# The IP singleton of generic_interface.hpp, rewritten for the joint vector
# (two layouts, the same member names):
#
#   full layout - length ndata_ (the sum of the seven block sizes), the
#                 layout of the files and of the theory vector; masked
#                 entries are kept as zeros;
#   sqzd layout - only the mask == 1 entries, compacted in order.
#
# One difference in the covariance recipe. The core IP keeps the file's
# diagonal at masked entries so that the full matrix stays invertible,
# then inverts the full matrix. In Y space the last theta bin of every cs
# row is identically zero (the last row of T is zero), so its variance is
# 0 and the full matrix is singular. IPCluster therefore checks and
# inverts the squeezed matrix, which contains only unmasked entries, and
# expands the inverse back to the full layout with zeros at masked
# entries. Unmasked entries give the same chi2 either way.
# ---------------------------------------------------------------------------
_IPCluster_get_instance_instance = None  # static IPCluster instance (header line 126)


class IPCluster:
    """The measurement side of the joint vector: a singleton holding the mask, the data vector, and the covariance,
    in the full and the squeezed layouts.

    Translates: cosmolike/generic_interface_cluster.hpp#cosmolike_interface::IPCluster (3ab49b0)

    Members declared here and defined in generic_interface_cluster.cpp (below, each attached to the class after its
    definition): reset, set_mask, set_data, set_inv_cov, expand_theory_data_vector_from_sqzd,
    sqzd_theory_data_vector, and get_chi2. The overloads of get_mask are numbered in the header's order: the indexed
    getter first (get_mask), the whole-array one second (get_mask_2). The private default constructor and the deleted
    copy constructor (header lines 220-221) are not enforced: use get_instance().
    """

    # The private format string (header lines 121-123).
    errornv = "{}: idx i={} not supported (min={},max={})"

    @staticmethod
    def get_instance() -> "IPCluster":
        """The one instance, created on the first call (a function-local static).

        Translates: cosmolike/generic_interface_cluster.hpp#cosmolike_interface::IPCluster::get_instance (3ab49b0)
        """
        # (header lines 125-128)
        global _IPCluster_get_instance_instance
        if _IPCluster_get_instance_instance is None:
            _IPCluster_get_instance_instance = IPCluster()
        return _IPCluster_get_instance_instance

    # forget mask, data and covariance (a new model in the same process)
    # void reset(); (header lines 130-131): defined in generic_interface_cluster.cpp, IPCluster_reset.

    def is_mask_set(self) -> bool:
        # (header lines 133-135)
        return self.is_mask_set_

    def is_data_set(self) -> bool:
        # (header lines 136-138)
        return self.is_data_set_

    def is_inv_cov_set(self) -> bool:
        # (header lines 139-141)
        return self.is_inv_cov_set_

    # order: set_mask, then set_data and set_inv_cov (both use the mask)
    # void set_mask(std::string mask_filename); void set_data(std::string datavector_filename);
    # void set_inv_cov(std::string covariance_filename); (header lines 143-148): defined in
    # generic_interface_cluster.cpp.

    def get_mask(self, ci: int) -> int:
        """Entry ci of the mask (0 or 1); an index outside the vector stops the program.

        Translates: cosmolike/generic_interface_cluster.hpp#cosmolike_interface::IPCluster::get_mask (3ab49b0)
        """
        # The bounds test, then the entry (header lines 150-157).
        fn = "IPCluster::get_mask"
        if ci >= self.ndata_ or ci < 0:
            log.spdlog_critical(IPCluster.errornv, fn, ci, 0, self.ndata_ - 1)
            raise SystemExit(1)
        return int(self.mask_[ci])

    def get_index_sqzd(self, ci: int) -> int:
        """The squeezed index of full entry ci (-1 where masked); an index outside the vector stops the program.

        Translates: cosmolike/generic_interface_cluster.hpp#cosmolike_interface::IPCluster::get_index_sqzd (3ab49b0)
        """
        # (header lines 159-166)
        fn = "IPCluster::get_index_sqzd"
        if ci >= self.ndata_ or ci < 0:
            log.spdlog_critical(IPCluster.errornv, fn, ci, 0, self.ndata_ - 1)
            raise SystemExit(1)
        return int(self.index_sqzd_[ci])

    # arma::Col<double> expand_theory_data_vector_from_sqzd(arma::Col<double> input) const; (header lines 168-170),
    # arma::Col<double> sqzd_theory_data_vector(arma::Col<double> input) const; (header line 172), and
    # double get_chi2(arma::Col<double> datavector) const; (header line 174): defined in generic_interface_cluster.cpp.

    def get_ndata(self) -> int:
        # (header lines 176-178)
        return self.ndata_

    def get_ndata_sqzd(self) -> int:
        # (header lines 179-181)
        return self.ndata_sqzd_

    def get_mask_2(self) -> np.ndarray:
        """The whole mask, as a copy (the C++ returns by value), without a check.

        Translates: cosmolike/generic_interface_cluster.hpp#cosmolike_interface::IPCluster::get_mask (2) (3ab49b0)
        """
        # (header lines 182-184)
        return self.mask_.copy()

    def get_dv_masked(self) -> np.ndarray:
        # The masked data vector, a copy (header lines 185-187).
        return self.data_masked_.copy()

    def get_cov_masked(self) -> np.ndarray:
        # The masked covariance, a copy (header lines 188-190).
        return self.cov_masked_.copy()

    def get_inv_cov_masked(self) -> np.ndarray:
        # The masked inverse covariance, a copy (header lines 191-193).
        return self.inv_cov_masked_.copy()

    def get_dv_masked_sqzd(self) -> np.ndarray:
        # The squeezed data vector, a copy (header lines 194-196).
        return self.data_masked_sqzd_.copy()

    def get_cov_masked_sqzd(self) -> np.ndarray:
        # The squeezed covariance, a copy (header lines 197-199).
        return self.cov_masked_sqzd_.copy()

    def get_inv_cov_masked_sqzd(self) -> np.ndarray:
        # The squeezed inverse covariance, a copy (header lines 200-202).
        return self.inv_cov_masked_sqzd_.copy()

    def __init__(self) -> None:
        # The private members, with their in-class initializers; Armadillo's empty objects are empty arrays,
        # std::string "" (header lines 203-220).
        self.is_mask_set_: bool = False
        self.is_data_set_: bool = False
        self.is_inv_cov_set_: bool = False
        self.ndata_: int = 0
        self.ndata_sqzd_: int = 0
        self.mask_filename_: str = ""
        self.cov_filename_: str = ""
        self.data_filename_: str = ""
        self.mask_: np.ndarray = np.zeros(0, dtype=np.int32)
        self.index_sqzd_: np.ndarray = np.zeros(0, dtype=np.int32)
        self.data_masked_: np.ndarray = np.zeros(0)
        self.cov_masked_: np.ndarray = np.zeros((0, 0))
        self.inv_cov_masked_: np.ndarray = np.zeros((0, 0))
        self.data_masked_sqzd_: np.ndarray = np.zeros(0)
        self.cov_masked_sqzd_: np.ndarray = np.zeros((0, 0))
        self.inv_cov_masked_sqzd_: np.ndarray = np.zeros((0, 0))


# ============================================================================
# [SECTION] INIT AND SET FUNCTIONS (header lines 224-301), and
# [SECTION] JOINT DATA VECTOR (header lines 303-322): the declarations only; the functions are defined below, in the
# order of generic_interface_cluster.cpp. The default of set_cluster_zdist's zmid_convention (CLUSTER_ZDIST_ZMID,
# header line 280) is on its definition.
# ============================================================================

# } // namespace cosmolike_interface, and the end of the header guard (header lines 324-325).


# ---------------------------------------------------------------------------
# generic_interface_cluster.cpp (C lines 1-2031). The includes (C lines 1-12) are this module's imports.
# ---------------------------------------------------------------------------

# std::isnan: no compile w/ -O3 or -fast-math stackoverflow.com/a/47703550/2472169

# The file's format strings (C lines 16-26).
errbegins = "Begins Execution"
errends = "Ends Execution"
errleii = "logical error, internal inconsistent"
erriiwz = "incompatible input vector with size = "
errnance = "common error if `params_values.get(p, None)` return None"
errnance2 = "{}: NaN found on index {} ({})."
errorns = "{}: {}={} not supported (max={})"
errorns2 = "{}: {} = {} not supported"
debugsel = "{}: {} = {} selected."
errornset = "{}: {} not set (?ill-defined) prior to this function call"
errorsz1d = "{}: {} {} (!= {})"

# The type aliases (C lines 28-29), for hints; `using spdlog::info, debug, critical` (C lines 30-32) are
# log.spdlog_info, log.spdlog_debug, log.spdlog_critical.
vector = np.ndarray
matrix = np.ndarray

# namespace cosmolike_interface { (C line 34): this module.

# ============================================================================
# [SECTION] INTERFACE STATE AND PRIVATE HELPERS
# ============================================================================

# Limber switches of w_cc and w_cg. They are interface choices, not model
# parameters, so they live here and not in the frozen `cluster` struct (C lines 41-44).
cluster_adopt_limber_cc = 1  # static int
cluster_adopt_limber_cg = 1  # static int

# Lowest redshift of the selection-kernel table (set_lens_sample: z = 0
# would put a cluster at chi = 0) (C lines 46-48).
cluster_zdist_zmin_floor = 1.0e-5

# (1 + z_piv) of the redshift factor of the Y6 selection bias,
# ((1 + zbar)/1.45)^s3 (lighthouse SELECTIONB; the paper fixes s3 = 0) (C lines 50-52).
cluster_selection_pivot_1pz = 1.45

# Guard of the float-to-int conversion of the mask column (the IP recipe) (C lines 54-55).
mask_rounding_guard = 1.0e-13

# Stencils of the Y transform need five theta bins (the one-sided rows) (C lines 57-58).
ytransform_min_ntheta = 5


# Number of richness pairs (nl1 <= nl2) of the w_cc block.
def cluster_richness_npairs() -> int:
    """N_lambda (N_lambda + 1)/2, the number of richness pairs nl1 <= nl2 of the cc block.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::cluster_richness_npairs (3ab49b0)
    """
    # (C lines 62-65): both factors non-negative, so // is C's integer division.
    return structs_cluster.cluster.richness_nbin * (structs_cluster.cluster.richness_nbin + 1) // 2


# 1 when any cluster probe is on.
def any_cluster_probe() -> int:
    """1 when any of the four cluster probes is on, else 0.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::any_cluster_probe (3ab49b0)
    """
    # (C lines 69-76)
    cluster = structs_cluster.cluster
    if (cluster.probe[structs_cluster.CLUSTER_PROBE_N] or cluster.probe[structs_cluster.CLUSTER_PROBE_CS] or
            cluster.probe[structs_cluster.CLUSTER_PROBE_CC] or cluster.probe[structs_cluster.CLUSTER_PROBE_CG]):
        return 1
    return 0


# ---------------------------------------------------------------------------
# Build the pair maps of redshift_spline_cluster.c here, single-threaded,
# and never inside an OpenMP region of a C function (the ZL/ZS race of
# pitfalls #2b). The maps own the pair counts: their builder rebuilds on a
# new cluster.random_pairs or on any bin-count change (cluster, source,
# lens, richness) and writes cluster.cs/cg/cc_npowerspectra, so every
# reader of those counts calls this first. Any accessor runs the builder;
# the calls below respect each accessor's range checks.
# ---------------------------------------------------------------------------
def warmup_cluster_pair_maps() -> None:
    """Call one accessor of each pair map (N_cs, N_cc_richness, ZC_cg), so that the maps rebuild and write the pair
    counts when a key or a bin count changed.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::warmup_cluster_pair_maps (3ab49b0)
    """
    # The three accessors, results discarded ((void)) (C lines 88-99).
    cluster = structs_cluster.cluster
    if cluster.zdist_nbin > 0 and structs.redshift.shear_nbin > 0:
        redshift_spline_cluster.N_cs(0, 0)
    if cluster.richness_nbin > 0:
        redshift_spline_cluster.N_cc_richness(0, 0)
    if cluster.cg_npowerspectra > 0:  # count written by the builder above
        redshift_spline_cluster.ZC_cg(0)


# ---------------------------------------------------------------------------
# Consistency of the cluster setters, checked (single-threaded) before the
# data files are read and before any theory vector is computed; it also
# brings the pair maps and their counts up to date.
# ---------------------------------------------------------------------------
def check_cluster_state(fname: str) -> None:
    """With any cluster probe on: require the selection kernels and the richness bins, build the pair maps, require
    a cg pair when cg is on, and at least five angular bins for the Y transform; stop the program otherwise.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::check_cluster_state (3ab49b0)

    Parameters: fname, the caller's name, for the messages. Returns: nothing.
    """
    cluster = structs_cluster.cluster

    # No cluster probe, nothing to check (C lines 109-111).
    if 0 == any_cluster_probe():
        return

    # The kernels and the richness bins (C lines 112-119).
    if not (cluster.zdist_nbin > 0) or cluster.zdist_table is None:
        log.spdlog_critical(errornset, fname, "cluster selection kernels (set_cluster_zdist)"); raise SystemExit(1)
    if not (cluster.richness_nbin > 0):
        log.spdlog_critical(errornset, fname, "richness bins (init_cluster_richness_bins)"); raise SystemExit(1)

    # The pair maps, then the cg pairs and the Y transform's angular bins (C lines 120-131).
    warmup_cluster_pair_maps()
    if 1 == cluster.probe[structs_cluster.CLUSTER_PROBE_CG] and 0 == cluster.cg_npowerspectra:
        log.spdlog_critical("{}: w_cg is on but no cluster bin has a lens bin (call "
                            "init_cluster_pairs after set_cluster_zdist)", fname)
        raise SystemExit(1)
    if (1 == cluster.probe[structs_cluster.CLUSTER_PROBE_CS] and 1 == cluster.ytransform and
            structs.Ntable.Ntheta < ytransform_min_ntheta):
        log.spdlog_critical("{}: the Y transform needs Ntheta >= {} (Ntheta = {})",
                            fname, ytransform_min_ntheta, structs.Ntable.Ntheta)
        raise SystemExit(1)


# ============================================================================
# [SECTION] INIT AND SET FUNCTIONS
# ============================================================================

# ---------------------------------------------------------------------------
# Reset the cluster state to the defaults of structs_cluster.c.
#
# reset_cluster_struct() leaves every cache key at 0; fresh draws follow
# so that no table built by a previous model in the same process can
# match them. The IPCluster measurement state and the interface Limber
# switches are reset too. Call after initial_setup().
# ---------------------------------------------------------------------------
def reset_cluster() -> None:
    """Reset `cluster` to the defaults of reset_cluster_struct, draw five fresh cache keys, clear IPCluster, and set
    both Limber switches back to 1.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::reset_cluster (3ab49b0)

    No parameters; returns nothing.
    """
    global cluster_adopt_limber_cc, cluster_adopt_limber_cg
    fname = "reset_cluster"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The defaults (C line 153).
    structs_cluster.reset_cluster_struct()

    # Fresh cache keys; cluster.random_area is not drawn, and stays at reset_cluster_struct's 0 (C lines 155-160).
    random = generic_interface.RandomNumber.get_instance()
    structs_cluster.cluster.random_model = random.get()
    structs_cluster.cluster.random_zdist = random.get()
    structs_cluster.cluster.random_mor = random.get()
    structs_cluster.cluster.random_selection = random.get()
    structs_cluster.cluster.random_pairs = random.get()

    # The measurement state and the Limber switches (C lines 162-165).
    IPCluster.get_instance().reset()

    cluster_adopt_limber_cc = 1
    cluster_adopt_limber_cg = 1

    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Probe combination by name. Flags in the cluster_block order
# (ss, gs, gg, cg, N, cc, cs). The CMB-lensing probes (gk, ks, kk) are
# always off: they have no slot in the joint vector.
#
#   4x2pt_N = CL+GC of arXiv 2503.13631: gg + cg + N + cc + cs
#   6x2pt_N = CL+3x2pt: every block
#   n, n_cc, n_cs, cs, cc, cg: subsets for validation runs and tests
#   3x2pt   = the joint layout with every cluster probe off
# ---------------------------------------------------------------------------
# The function-local static map (C lines 186-198), flags_t = arma::Col<int>::fixed<cluster_block::count>.
#                                                   ss gs gg cg  N cc cs
_init_probes_cluster_probe_map = {
    "4x2pt_n": np.array([0, 0, 1, 1, 1, 1, 1], dtype=np.int32),
    "6x2pt_n": np.array([1, 1, 1, 1, 1, 1, 1], dtype=np.int32),
    "n": np.array([0, 0, 0, 0, 1, 0, 0], dtype=np.int32),
    "n_cc": np.array([0, 0, 0, 0, 1, 1, 0], dtype=np.int32),
    "n_cs": np.array([0, 0, 0, 0, 1, 0, 1], dtype=np.int32),
    "cs": np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.int32),
    "cc": np.array([0, 0, 0, 0, 0, 1, 0], dtype=np.int32),
    "cg": np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.int32),
    "3x2pt": np.array([1, 1, 1, 0, 0, 0, 0], dtype=np.int32),
}


def init_probes_cluster(possible_probes: str) -> None:
    """Set like.probe (ss, gs, gg; gk, ks, kk off) and cluster.probe (cg, N, cc, cs) from a named combination
    ("4x2pt_N", "6x2pt_N", "n", "n_cc", "n_cs", "cs", "cc", "cg", "3x2pt"; trimmed and case-insensitive).

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::init_probes_cluster (3ab49b0)

    Parameters: possible_probes, the combination's name. Returns: nothing.
    """
    fname = "init_probes_cluster"
    log.spdlog_debug("{}: {}", fname, errbegins)

    probe_map = _init_probes_cluster_probe_map

    # The lookup, after trimming tabs and blanks and lowercasing (C lines 200-208).
    possible_probes = possible_probes.strip("\t ")
    probe_key = possible_probes.lower()
    if probe_key not in probe_map:
        log.spdlog_critical(errorns2, fname, "possible_probes", possible_probes); raise SystemExit(1)
    flags = probe_map[probe_key]

    # The galaxy flags; the CMB-lensing probes off (C lines 210-215).
    structs.like.probe[structs.PROBE_SS] = flags[cluster_block.ss]
    structs.like.probe[structs.PROBE_GS] = flags[cluster_block.gs]
    structs.like.probe[structs.PROBE_GG] = flags[cluster_block.gg]
    structs.like.probe[structs.PROBE_GK] = 0
    structs.like.probe[structs.PROBE_KS] = 0
    structs.like.probe[structs.PROBE_KK] = 0

    # The cluster flags (C lines 217-220).
    structs_cluster.cluster.probe[structs_cluster.CLUSTER_PROBE_CG] = flags[cluster_block.cg]
    structs_cluster.cluster.probe[structs_cluster.CLUSTER_PROBE_N] = flags[cluster_block.N]
    structs_cluster.cluster.probe[structs_cluster.CLUSTER_PROBE_CC] = flags[cluster_block.cc]
    structs_cluster.cluster.probe[structs_cluster.CLUSTER_PROBE_CS] = flags[cluster_block.cs]

    log.spdlog_debug(debugsel, fname, "possible_probes", probe_key)
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# The four cluster probe flags one by one (0 or 1); like.* is untouched.
# ---------------------------------------------------------------------------
def init_cluster_probes(N: int, cs: int, cc: int, cg: int) -> None:
    """Set the four cluster probe flags (N, cs, cc, cg), each 0 or 1; like.probe is untouched.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::init_cluster_probes (3ab49b0)

    Parameters: N, cs, cc, cg, the flags of the counts, cluster lensing, w_cc, and w_cg. Returns: nothing.
    """
    fname = "init_cluster_probes"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # Each flag 0 or 1 (C lines 240-247).
    flags = [N, cs, cc, cg]
    names = ["N", "cs", "cc", "cg"]
    for i in range(4):
        if not (0 == flags[i] or 1 == flags[i]):
            log.spdlog_critical(errorns2, fname, names[i], flags[i]); raise SystemExit(1)

    # The flags (C lines 248-251).
    structs_cluster.cluster.probe[structs_cluster.CLUSTER_PROBE_N] = N
    structs_cluster.cluster.probe[structs_cluster.CLUSTER_PROBE_CS] = cs
    structs_cluster.cluster.probe[structs_cluster.CLUSTER_PROBE_CC] = cc
    structs_cluster.cluster.probe[structs_cluster.CLUSTER_PROBE_CG] = cg

    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Model choices of the cluster analysis (structs_cluster.h).
#
# Cache invalidation: draws cluster.random_model when any choice changed,
# so every cluster table keyed on it (halo_cluster.c, cosmo2D_cluster.c)
# rebuilds; unchanged input leaves the key alone.
#
# Validation: each choice within its enumeration, a finite magnification,
# else critical() + exit(1).
# ---------------------------------------------------------------------------
def init_cluster_model(mor_model: int, kernel_mode: int, selection_model: int, ytransform: int, include_ia: int,
                       magnification: float) -> None:
    """Set the model choices of `cluster`, and draw cluster.random_model when any of them changed.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::init_cluster_model (3ab49b0)

    Parameters (header lines 244-251):
      mor_model       - CLUSTER_MOR_*
      kernel_mode     - CLUSTER_KERNEL_*
      selection_model - CLUSTER_SELECTION_*
      ytransform      - 1: Sigma = Y gamma_t (eq 15)
      include_ia      - 1: source IA in the 2-halo lensing term
      magnification   - cluster magnification C_c (eq 28: -2)

    Returns: nothing.
    """
    fname = "init_cluster_model"
    log.spdlog_debug("{}: {}", fname, errbegins)
    cluster = structs_cluster.cluster

    # Each choice within its enumeration, a finite magnification (C lines 279-305).
    if mor_model != structs_cluster.CLUSTER_MOR_LOGNORMAL:
        log.spdlog_critical(errorns2, fname, "mor_model", mor_model); raise SystemExit(1)
    if (kernel_mode != structs_cluster.CLUSTER_KERNEL_VOLUME and
            kernel_mode != structs_cluster.CLUSTER_KERNEL_ABUNDANCE):
        log.spdlog_critical(errorns2, fname, "kernel_mode", kernel_mode); raise SystemExit(1)
    if (selection_model != structs_cluster.CLUSTER_SELECTION_NONE and
            selection_model != structs_cluster.CLUSTER_SELECTION_Y1 and
            selection_model != structs_cluster.CLUSTER_SELECTION_Y6):
        log.spdlog_critical(errorns2, fname, "selection_model", selection_model); raise SystemExit(1)
    if not (0 == ytransform or 1 == ytransform):
        log.spdlog_critical(errorns2, fname, "ytransform", ytransform); raise SystemExit(1)
    if not (0 == include_ia or 1 == include_ia):
        log.spdlog_critical(errorns2, fname, "include_ia", include_ia); raise SystemExit(1)
    if not math.isfinite(magnification):
        log.spdlog_critical(errorns2, fname, "magnification", magnification); raise SystemExit(1)

    # The change test, the choices, and the key (C lines 307-323).
    changed = ((cluster.mor_model != mor_model) or
               (cluster.kernel_mode != kernel_mode) or
               (cluster.selection_model != selection_model) or
               (cluster.ytransform != ytransform) or
               (cluster.include_ia != include_ia) or
               bool(basics.fdiff(cluster.magnification, magnification)))

    cluster.mor_model = mor_model
    cluster.kernel_mode = kernel_mode
    cluster.selection_model = selection_model
    cluster.ytransform = ytransform
    cluster.include_ia = include_ia
    cluster.magnification = magnification

    if changed:
        cluster.random_model = generic_interface.RandomNumber.get_instance().get()

    # The log (C lines 325-331).
    log.spdlog_debug(debugsel, fname, "mor_model", mor_model)
    log.spdlog_debug(debugsel, fname, "kernel_mode", kernel_mode)
    log.spdlog_debug(debugsel, fname, "selection_model", selection_model)
    log.spdlog_debug(debugsel, fname, "ytransform", ytransform)
    log.spdlog_debug(debugsel, fname, "include_ia", include_ia)
    log.spdlog_debug(debugsel, fname, "magnification", magnification)
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Amplitude alpha of the Tinker 2010 multiplicity in the cluster mass
# function (structs_cluster.h): CLUSTER_HMF_ALPHA_FIXED (0.368 at every z,
# 1001.3162 Table 4; the DES convention and the default) or
# CLUSTER_HMF_ALPHA_NORMALIZED (halo.c's alpha(a) from int b f dnu = 1).
#
# Cache invalidation: draws cluster.random_model when the mode changed, so
# the n_nl, b_nl and P1h tables (halo_cluster.c) and everything built on
# them refill; the same mode leaves the key alone.
#
# Validation: one of the two modes, else critical() + exit(1).
# ---------------------------------------------------------------------------
def init_cluster_hmf_alpha_mode(hmf_alpha_mode: int) -> None:
    """Choose the amplitude alpha of the Tinker et al. (2010) multiplicity (fixed or normalized), and draw
    cluster.random_model on a change.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::init_cluster_hmf_alpha_mode (3ab49b0)

    Parameters: hmf_alpha_mode, CLUSTER_HMF_ALPHA_FIXED or CLUSTER_HMF_ALPHA_NORMALIZED. Returns: nothing.
    """
    fname = "init_cluster_hmf_alpha_mode"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # One of the two modes (C lines 352-356).
    if (hmf_alpha_mode != structs_cluster.CLUSTER_HMF_ALPHA_FIXED and
            hmf_alpha_mode != structs_cluster.CLUSTER_HMF_ALPHA_NORMALIZED):
        log.spdlog_critical(errorns2, fname, "hmf_alpha_mode", hmf_alpha_mode); raise SystemExit(1)

    # The mode and the key, on a change (C lines 358-361).
    if structs_cluster.cluster.hmf_alpha_mode != hmf_alpha_mode:
        structs_cluster.cluster.hmf_alpha_mode = hmf_alpha_mode
        structs_cluster.cluster.random_model = generic_interface.RandomNumber.get_instance().get()

    log.spdlog_debug(debugsel, fname, "hmf_alpha_mode", hmf_alpha_mode)
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Limber (1) or non-Limber (0) for the w_cc and w_cg blocks.
# ---------------------------------------------------------------------------
def init_cluster_adopt_limber(adopt_limber_cc: int, adopt_limber_cg: int) -> None:
    """Set the file's two Limber switches of w_cc and w_cg (1 Limber, 0 non-Limber).

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::init_cluster_adopt_limber (3ab49b0)

    The header's comment (header lines 258-261: "The cosmo2D_cluster.c engines implement Limber only: 0 aborts at the
    first w_cc / w_cg evaluation"):
    Question (see the page): w_cc_tomo and w_cg_tomo implement the non-Limber path, so the comment looks out of date
    (question 1).

    Parameters: adopt_limber_cc, adopt_limber_cg, each 0 or 1. Returns: nothing.
    """
    global cluster_adopt_limber_cc, cluster_adopt_limber_cg
    fname = "init_cluster_adopt_limber"

    # Each 0 or 1, then the switches (C lines 377-386).
    if not (0 == adopt_limber_cc or 1 == adopt_limber_cc):
        log.spdlog_critical(errorns2, fname, "adopt_limber_cc", adopt_limber_cc); raise SystemExit(1)
    if not (0 == adopt_limber_cg or 1 == adopt_limber_cg):
        log.spdlog_critical(errorns2, fname, "adopt_limber_cg", adopt_limber_cg); raise SystemExit(1)
    cluster_adopt_limber_cc = adopt_limber_cc
    cluster_adopt_limber_cg = adopt_limber_cg


# ---------------------------------------------------------------------------
# Observed-richness bins [lambda_min(nl), lambda_max(nl)).
#
# Cache invalidation: draws cluster.random_model when any edge changed
# (the richness binning belongs to that key); a new number of bins also
# draws cluster.random_pairs (the w_cc richness-pair map).
#
# Validation: equal sizes within MAX_SIZE_ARRAYS, no NaN edge, and
# 0 < lambda_min < lambda_max (the MOR works in ln lambda).
# ---------------------------------------------------------------------------
def init_cluster_richness_bins(lambda_min: np.ndarray, lambda_max: np.ndarray) -> None:
    """Set the observed-richness bins [lambda_min, lambda_max) in cluster.richness and cluster.richness_nbin; draw
    cluster.random_model when an edge changed, and cluster.random_pairs when the number of bins changed.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::init_cluster_richness_bins (3ab49b0)

    Parameters: lambda_min, lambda_max, the lower and upper edges of each bin. Returns: nothing.
    """
    fname = "init_cluster_richness_bins"
    log.spdlog_debug("{}: {}", fname, errbegins)
    cluster = structs_cluster.cluster

    # The sizes (C lines 405-413).
    nbin = int(lambda_min.size)
    if not (nbin > 0) or nbin > structs.MAX_SIZE_ARRAYS:
        log.spdlog_critical(errorns, fname, "richness nbin", nbin, structs.MAX_SIZE_ARRAYS); raise SystemExit(1)
    if nbin != int(lambda_max.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, lambda_max.size, nbin); raise SystemExit(1)

    # No NaN, and 0 < lambda_min < lambda_max (C lines 414-424).
    for nl in range(nbin):
        if math.isnan(lambda_min[nl]) or math.isnan(lambda_max[nl]):
            log.spdlog_critical(errnance2, fname, nl, errnance); raise SystemExit(1)
        if not (lambda_min[nl] > 0.0) or not (lambda_max[nl] > lambda_min[nl]):
            log.spdlog_critical("{}: richness bin {} = [{}, {}] not supported",
                                fname, nl, lambda_min[nl], lambda_max[nl])
            raise SystemExit(1)

    # The change test and the edges (C lines 426-436).
    changed = (cluster.richness_nbin != nbin)
    new_nbin = changed
    for nl in range(nbin):
        if (basics.fdiff(cluster.richness[structs.RANGE_MIN, nl], lambda_min[nl]) or
                basics.fdiff(cluster.richness[structs.RANGE_MAX, nl], lambda_max[nl])):
            changed = True
        cluster.richness[structs.RANGE_MIN, nl] = lambda_min[nl]
        cluster.richness[structs.RANGE_MAX, nl] = lambda_max[nl]
    cluster.richness_nbin = nbin

    # The keys (C lines 438-443).
    if changed:
        cluster.random_model = generic_interface.RandomNumber.get_instance().get()
    if new_nbin:
        cluster.random_pairs = generic_interface.RandomNumber.get_instance().get()

    # The log (C lines 444-448).
    for nl in range(nbin):
        log.spdlog_debug("{}: richness bin {} = [{}, {}]", fname, nl,
                         cluster.richness[structs.RANGE_MIN, nl], cluster.richness[structs.RANGE_MAX, nl])
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Install the cluster selection kernels <phi_i|z_true> and the nominal
# z_lambda edges of each cluster redshift bin.
#
# Layout (the set_lens_sample design): cluster.zdist_table is
# (nbin + 1) x nz with <phi_i|z> in row i and the z grid in row nbin.
#
# The z column (zmid_convention, the encoding of the galaxy
# photoz_zmid_convention):
#   CLUSTER_ZDIST_ZMID (1, the default): the value of row i belongs at z_i,
#     a sample point of the function; the stored z are the input z.
#   CLUSTER_ZDIST_ZLOW (0): z_i is the left edge of the cell
#     [z_i, z_(i+1)), and the value belongs at its centre: the stored z
#     are (z_i + z_(i+1))/2, and for the last row z_last + (z_last -
#     z_(last-1))/2 (the last cell repeats the previous width, as the
#     galaxy readers do). The DES and lighthouse tables use it: a
#     Cardinal table's P = 0.5 crossings sit 0.005 below every nominal
#     edge, half of its 0.01 cell.
# The stored z are computed before the change check, so an unchanged
# table under an unchanged convention never refills.
#
# Support of bin i: the zero nodes that bracket the nonzero entries of
# <phi_i|z> (the first nonzero node and the last one, each widened by one
# grid point, clamped to the table). The kernel is read by linear
# interpolation of the table, which ramps from the last nonzero node to
# the next (zero) one; the widening keeps that whole ramp inside the
# integration range, so the cut removes nothing of the interpolant (it
# matters for a top-hat kernel, whose ramp is the bin edge itself). No
# tail is truncated here: a kernel table should be exactly zero outside
# the range it means (the table generator's +- n sigma_z cut), or the
# support, and with it the Limber integration range, spans the table.
#
# The nominal edges zbin_min/zbin_max are kept separately: the selection
# bias (zbar, eq 23) and the physical scale cuts read them, and no kernel
# table redefines them.
#
# Cache invalidation: when the table or an edge changed (fdiff), draws
# cluster.random_zdist; a new number of bins also draws
# cluster.random_pairs and clears the w_cg pairing (cg_lens_bin), so
# init_cluster_pairs must run again before the next data vector. The
# fine-z kernel table of redshift_spline_cluster.c is rebuilt by
# cluster_warmup at the next computation, single-threaded.
#
# Validation: 0 < nbin <= MAX_SIZE_ARRAYS, at least two z rows, strictly
# increasing z >= 0, finite non-negative kernels with a positive maximum,
# finite edges with zbin_min < zbin_max, zmid_convention 0 or 1.
# ---------------------------------------------------------------------------
def set_cluster_zdist(input_table: np.ndarray, zbin_min: np.ndarray, zbin_max: np.ndarray,
                      zmid_convention: int = structs_cluster.CLUSTER_ZDIST_ZMID) -> None:
    """Install the selection kernels <phi_i|z> (column 0 of the table z, column i+1 bin i) in cluster.zdist_table,
    with the stored z in its last row, each bin's support in cluster.zdist_z, and the nominal edges in cluster.zbin;
    draw cluster.random_zdist on a change (and cluster.random_pairs, clearing cg_lens_bin, on a new number of bins).

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::set_cluster_zdist (3ab49b0)

    Parameters:
      input_table     - nz x (nbin + 1): column 0 = z, column i+1 = <phi_i|z>
      zbin_min        - nominal z_lambda lower edge of each bin
      zbin_max        - nominal z_lambda upper edge of each bin
      zmid_convention - what the z column means: CLUSTER_ZDIST_ZMID (sample points, the default, header line 280) or
                        CLUSTER_ZDIST_ZLOW (left cell edges)

    Returns: nothing.
    """
    fname = "set_cluster_zdist"
    log.spdlog_debug("{}: {}", fname, errbegins)
    cluster = structs_cluster.cluster

    # --- 1. VALIDATION ---

    # The sizes (C lines 511-528).
    nbin = int(input_table.shape[1]) - 1
    nz = int(input_table.shape[0])
    if not (nbin > 0) or nbin > structs.MAX_SIZE_ARRAYS:
        log.spdlog_critical(errorns, fname, "cluster nbin", nbin, structs.MAX_SIZE_ARRAYS); raise SystemExit(1)
    if nz < 2:
        log.spdlog_critical(errorns2, fname, "number of z rows", nz); raise SystemExit(1)
    if nbin != int(zbin_min.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, zbin_min.size, nbin); raise SystemExit(1)
    if nbin != int(zbin_max.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, zbin_max.size, nbin); raise SystemExit(1)

    # The table: finite, z >= 0 and strictly increasing, kernels non-negative (C lines 529-550).
    for i in range(nz):
        for k in range(nbin + 1):
            if not math.isfinite(input_table[i, k]):
                log.spdlog_critical("{}: non-finite entry at row {}, column {}", fname, i, k); raise SystemExit(1)
        if input_table[i, 0] < 0.0:
            log.spdlog_critical("{}: negative redshift at row {}", fname, i); raise SystemExit(1)
        if i > 0 and not (input_table[i, 0] > input_table[i-1, 0]):
            log.spdlog_critical("{}: z column not strictly increasing at row {}", fname, i); raise SystemExit(1)
        for k in range(nbin):
            if input_table[i, k+1] < 0.0:
                log.spdlog_critical("{}: negative <phi|z> of bin {} at row {}", fname, k, i); raise SystemExit(1)

    # The edges and the convention (C lines 551-563).
    for k in range(nbin):
        if (not math.isfinite(zbin_min[k]) or not math.isfinite(zbin_max[k]) or
                zbin_min[k] < 0.0 or not (zbin_max[k] > zbin_min[k])):
            log.spdlog_critical("{}: cluster z bin {} = [{}, {}] not supported",
                                fname, k, zbin_min[k], zbin_max[k])
            raise SystemExit(1)
    if (zmid_convention != structs_cluster.CLUSTER_ZDIST_ZLOW and
            zmid_convention != structs_cluster.CLUSTER_ZDIST_ZMID):
        log.spdlog_critical(errorns2, fname, "zmid_convention", zmid_convention); raise SystemExit(1)

    # --- 2. THE STORED z: SAMPLE POINTS OR CELL CENTRES --- (C lines 565-577)

    z_in = np.zeros(nz)
    for i in range(nz):
        z_in[i] = input_table[i, 0]
    if structs_cluster.CLUSTER_ZDIST_ZLOW == zmid_convention:
        for i in range(nz - 1):
            z_in[i] = 0.5*(input_table[i, 0] + input_table[i+1, 0])
        z_in[nz-1] = (input_table[nz-1, 0] +
                      0.5*(input_table[nz-1, 0] - input_table[nz-2, 0]))

    # --- 3. DID ANYTHING CHANGE? --- (C lines 579-606)
    # The C's `for (...; i<nz && !changed; ...)` loops are while loops.

    changed = ((cluster.zdist_nbin != nbin) or
               (cluster.zdist_nz != nz) or
               (cluster.zdist_table is None))
    if not changed:
        z_v = cluster.zdist_table[nbin]
        i = 0
        while i < nz and not changed:
            if basics.fdiff(z_v[i], z_in[i]):
                changed = True
            k = 0
            while k < nbin and not changed:
                if basics.fdiff(cluster.zdist_table[k][i], input_table[i, k+1]):
                    changed = True
                k += 1
            i += 1
        k = 0
        while k < nbin and not changed:
            if (basics.fdiff(cluster.zbin[structs.RANGE_MIN, k], zbin_min[k]) or
                    basics.fdiff(cluster.zbin[structs.RANGE_MAX, k], zbin_max[k])):
                changed = True
            k += 1
    if not changed:
        log.spdlog_debug("{}: {}", fname, errends)
        return

    # --- 4. A NEW NUMBER OF BINS INVALIDATES THE w_cg PAIRING --- (C lines 608-615)

    if cluster.zdist_nbin != nbin:
        for k in range(structs.MAX_SIZE_ARRAYS):
            cluster.cg_lens_bin[k] = -1
        cluster.random_pairs = generic_interface.RandomNumber.get_instance().get()

    # --- 5. COPY THE TABLE (THE STORED z IN THE LAST ROW) --- (C lines 617-635)

    if cluster.zdist_table is not None:
        # free(cluster.zdist_table): nothing in Python
        cluster.zdist_table = None
    cluster.zdist_table = basics.malloc2d(nbin + 1, nz)
    cluster.zdist_nbin = nbin
    cluster.zdist_nz = nz

    tab = cluster.zdist_table  # alias
    z_v = cluster.zdist_table[nbin]  # alias
    for i in range(nz):
        z_v[i] = z_in[i]
        for k in range(nbin):
            tab[k][i] = input_table[i, k+1]
    cluster.zdist_zall[structs.RANGE_MIN] = max(z_v[0], cluster_zdist_zmin_floor)
    cluster.zdist_zall[structs.RANGE_MAX] = z_v[nz-1]

    # --- 6. SUPPORT OF EACH KERNEL --- (C lines 637-670)

    for k in range(nbin):
        # The largest value (C lines 640-647).
        phi_max = tab[k][0]
        for i in range(1, nz):
            phi_max = max(phi_max, tab[k][i])
        if not (phi_max > 0.0):
            log.spdlog_critical("{}: <phi|z> of cluster bin {} has no positive entry", fname, k); raise SystemExit(1)

        # The first and last nonzero nodes (C lines 648-657).
        first = -1
        last = -1
        for i in range(nz):
            if tab[k][i] > 0.0:
                if first < 0:
                    first = i
                last = i

        # widen by one grid point: the linear interpolant ramps to zero there (C lines 658-665)
        first_widened = first - 1 if (first > 0) else 0
        last_widened = last + 1 if (last < nz - 1) else nz - 1

        cluster.zdist_z[structs.RANGE_MIN, k] = max(z_v[first_widened], cluster.zdist_zall[structs.RANGE_MIN])
        cluster.zdist_z[structs.RANGE_MAX, k] = z_v[last_widened]
        cluster.zbin[structs.RANGE_MIN, k] = zbin_min[k]
        cluster.zbin[structs.RANGE_MAX, k] = zbin_max[k]

        log.spdlog_debug("{}: cluster bin {}: nominal [{}, {}], support [{}, {}]", fname, k,
                         cluster.zbin[structs.RANGE_MIN, k], cluster.zbin[structs.RANGE_MAX, k],
                         cluster.zdist_z[structs.RANGE_MIN, k], cluster.zdist_z[structs.RANGE_MAX, k])

    # The key (C lines 672-673).
    cluster.random_zdist = generic_interface.RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Install the survey area of the cluster sample as a function of redshift,
# or remove it.
#
# input_table: column 0 = z, column 1 = area in deg^2, one row per z. A
# table with zero rows removes the current one, and the counts return to
# the constant survey.area (init_survey_parameters) at every z: the
# forecast setting. With a table, N_cluster_tomo integrates area(z), read
# by linear interpolation, and stops if a counts node falls outside the
# table (no extrapolation).
#
# Cache invalidation: draws cluster.random_area when the table changed
# (fdiff) or was removed; N_cluster_tomo refills its counts.
#
# Validation: two columns, at least two rows, strictly increasing z >= 0,
# finite areas in [0, 41253] deg^2 (the full sky) with a positive maximum.
# ---------------------------------------------------------------------------
def set_cluster_area(input_table: np.ndarray) -> None:
    """Install the cluster sample's area as a function of z (column 0 z, column 1 deg^2) in cluster.area_table, or
    remove it with a table of zero rows; draw cluster.random_area on a change.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::set_cluster_area (3ab49b0)

    Parameters: input_table, nz x 2 (z, area in deg^2), or zero rows. Returns: nothing.
    """
    fname = "set_cluster_area"
    log.spdlog_debug("{}: {}", fname, errbegins)
    cluster = structs_cluster.cluster

    nz = int(input_table.shape[0])

    # --- 1. AN EMPTY TABLE REMOVES THE CURRENT ONE --- (C lines 701-713)

    if 0 == nz:
        if cluster.area_nz > 0:
            # free(cluster.area_table): nothing in Python
            cluster.area_table = None
            cluster.area_nz = 0
            cluster.random_area = generic_interface.RandomNumber.get_instance().get()
        log.spdlog_debug("{}: constant survey area", fname)
        log.spdlog_debug("{}: {}", fname, errends)
        return

    # --- 2. VALIDATION --- (C lines 715-753)

    full_sky_deg2 = 41253.0  # static constexpr
    if 2 != int(input_table.shape[1]):
        log.spdlog_critical("{}: expected 2 columns (z, area in deg^2), got {}",
                            fname, input_table.shape[1])
        raise SystemExit(1)
    if nz < 2:
        log.spdlog_critical(errorns2, fname, "number of z rows", nz); raise SystemExit(1)
    area_max = 0.0
    for i in range(nz):
        z = input_table[i, 0]
        area = input_table[i, 1]
        if not math.isfinite(z) or not math.isfinite(area):
            log.spdlog_critical("{}: non-finite entry at row {}", fname, i); raise SystemExit(1)
        if z < 0.0:
            log.spdlog_critical("{}: negative redshift at row {}", fname, i); raise SystemExit(1)
        if i > 0 and not (z > input_table[i-1, 0]):
            log.spdlog_critical("{}: z column not strictly increasing at row {}", fname, i); raise SystemExit(1)
        if area < 0.0 or area > full_sky_deg2:
            log.spdlog_critical("{}: area {} deg^2 at row {} outside [0, {}]",
                                fname, area, i, full_sky_deg2)
            raise SystemExit(1)
        area_max = max(area_max, area)
    if not (area_max > 0.0):
        log.spdlog_critical("{}: the area table has no positive entry", fname); raise SystemExit(1)

    # --- 3. DID ANYTHING CHANGE? --- (C lines 755-767)

    changed = (cluster.area_nz != nz) or (cluster.area_table is None)
    i = 0
    while i < nz and not changed:
        if (basics.fdiff(cluster.area_table[0][i], input_table[i, 0]) or
                basics.fdiff(cluster.area_table[1][i], input_table[i, 1])):
            changed = True
        i += 1
    if not changed:
        log.spdlog_debug("{}: {}", fname, errends)
        return

    # --- 4. COPY THE TABLE --- (C lines 769-783)

    if cluster.area_table is not None:
        # free(cluster.area_table): nothing in Python
        cluster.area_table = None
    cluster.area_table = basics.malloc2d(2, nz)
    cluster.area_nz = nz
    for i in range(nz):
        cluster.area_table[0][i] = input_table[i, 0]
        cluster.area_table[1][i] = input_table[i, 1]
    cluster.random_area = generic_interface.RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {} rows, z in [{}, {}]", fname, nz,
                     cluster.area_table[0][0], cluster.area_table[0][nz-1])
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Tomographic pairs of the cluster blocks (the rules live in the pair maps
# of redshift_spline_cluster.c, which own the counts
# cluster.cs/cg/cc_npowerspectra):
#
#   cs: every (cluster bin, source bin) pair, cluster-major (lighthouse);
#       unwanted pairs are masked, not removed
#   cg: cluster bin ni with lens bin cg_lens_bin(ni); -1 = no w_cg for ni
#   cc: every cluster bin (auto z bin), all richness pairs nl1 <= nl2
#
# Cache invalidation: sets cluster.cg_lens_bin and always draws
# cluster.random_pairs (the bins can differ from a previous model in the
# same process, the init_ntomo_powerspectra rule), then builds the pair
# maps here, single-threaded, and reads the counts they wrote.
#
# Validation: cluster bins and richness bins set; one entry per cluster
# bin, each -1 or a lens bin in [0, clustering_nbin).
# ---------------------------------------------------------------------------
def init_cluster_pairs(cg_lens_bin: np.ndarray) -> None:
    """Set cluster.cg_lens_bin (the lens bin of each cluster bin in w_cg, -1 for none), always draw
    cluster.random_pairs, and build the pair maps.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::init_cluster_pairs (3ab49b0)

    Parameters: cg_lens_bin, one int per cluster bin, -1 or a lens bin. Returns: nothing.
    """
    fname = "init_cluster_pairs"
    log.spdlog_debug("{}: {}", fname, errbegins)
    cluster = structs_cluster.cluster

    # The bins set, the size, and each entry (C lines 810-829).
    if not (cluster.zdist_nbin > 0):
        log.spdlog_critical(errornset, fname, "cluster bins (set_cluster_zdist)"); raise SystemExit(1)
    if not (cluster.richness_nbin > 0):
        log.spdlog_critical(errornset, fname, "richness bins (init_cluster_richness_bins)"); raise SystemExit(1)
    if cluster.zdist_nbin != int(cg_lens_bin.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, cg_lens_bin.size, cluster.zdist_nbin); raise SystemExit(1)
    for ni in range(cluster.zdist_nbin):
        ng = int(cg_lens_bin[ni])
        if ng < -1 or ng >= structs.redshift.clustering_nbin:
            log.spdlog_critical("{}: cg_lens_bin({}) = {} not supported (lens nbin = {})",
                                fname, ni, ng, structs.redshift.clustering_nbin)
            raise SystemExit(1)

    # The pairing (C lines 831-836).
    for k in range(structs.MAX_SIZE_ARRAYS):
        cluster.cg_lens_bin[k] = -1
    for ni in range(cluster.zdist_nbin):
        cluster.cg_lens_bin[ni] = cg_lens_bin[ni]

    # the maps own the pair counts: build them, then read the counts (C lines 838-845)
    cluster.random_pairs = generic_interface.RandomNumber.get_instance().get()
    warmup_cluster_pair_maps()

    log.spdlog_debug("{}: cluster.cs_npowerspectra = {}", fname, cluster.cs_npowerspectra)
    log.spdlog_debug("{}: cluster.cg_npowerspectra = {}", fname, cluster.cg_npowerspectra)
    log.spdlog_debug("{}: cluster.cc_npowerspectra = {}", fname, cluster.cc_npowerspectra)
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Mass-observable relation (eqs 18-19), lighthouse order:
#   MOR = {ln lambda_0, A_lambda, sigma_int, B_lambda}
#
# Cache invalidation: draws cluster.random_mor when any value changed.
# Validation: length of the mor_model, no NaN.
# ---------------------------------------------------------------------------
def set_nuisance_cluster_mor(MOR: np.ndarray) -> None:
    """Set cluster.mor = {ln lambda_0, A_lambda, sigma_int, B_lambda}, and draw cluster.random_mor on a change.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::set_nuisance_cluster_mor (3ab49b0)

    Parameters: MOR, the four parameters of the mass-richness relation. Returns: nothing.
    """
    fname = "set_nuisance_cluster_mor"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The size (C lines 861-865).
    nmor = cluster_nmor_lognormal  # CLUSTER_MOR_LOGNORMAL only
    if nmor != int(MOR.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, MOR.size, nmor); raise SystemExit(1)

    # The values, NaN-tested, each changed one written (C lines 866-876).
    cache_update = 0
    for i in range(nmor):
        if math.isnan(MOR[i]):
            log.spdlog_critical(errnance2, fname, i, errnance); raise SystemExit(1)
        if basics.fdiff(structs_cluster.cluster.mor[i], MOR[i]):
            cache_update = 1
            structs_cluster.cluster.mor[i] = MOR[i]

    # The key (C lines 877-880).
    if 1 == cache_update:
        structs_cluster.cluster.random_mor = generic_interface.RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Selection-bias parameters (structs_cluster.h):
#   CLUSTER_SELECTION_Y6: {b_s1, b_s2, r_0 [comoving Mpc/h], s3}
#   CLUSTER_SELECTION_Y1: {b_s0, b_s1, b_s2, unused}
#
# Cache invalidation: draws cluster.random_selection when any value
# changed (only the Y1 bias tables read it; the Y6 factor is applied on
# the data vector at every call).
# Validation: four entries, no NaN; r_0 > 0 under CLUSTER_SELECTION_Y6
# (it divides theta chi(zbar) in eq 23).
# ---------------------------------------------------------------------------
def set_nuisance_cluster_selection(SEL: np.ndarray) -> None:
    """Set cluster.selection (four parameters, by the selection model), and draw cluster.random_selection on a
    change.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::set_nuisance_cluster_selection (3ab49b0)

    Parameters: SEL, {b_s1, b_s2, r_0, s3} under Y6, {b_s0, b_s1, b_s2, unused} under Y1. Returns: nothing.
    """
    fname = "set_nuisance_cluster_selection"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The size, no NaN, and r_0 > 0 under Y6 (C lines 900-915).
    if cluster_nselection != int(SEL.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, SEL.size, cluster_nselection); raise SystemExit(1)
    for i in range(cluster_nselection):
        if math.isnan(SEL[i]):
            log.spdlog_critical(errnance2, fname, i, errnance); raise SystemExit(1)
    if (structs_cluster.CLUSTER_SELECTION_Y6 == structs_cluster.cluster.selection_model and
            not (SEL[2] > 0.0)):
        log.spdlog_critical("{}: r_0 = {} must be positive (CLUSTER_SELECTION_Y6)",
                            fname, SEL[2])
        raise SystemExit(1)

    # Each changed value written, then the key (C lines 916-926).
    cache_update = 0
    for i in range(cluster_nselection):
        if basics.fdiff(structs_cluster.cluster.selection[i], SEL[i]):
            cache_update = 1
            structs_cluster.cluster.selection[i] = SEL[i]
    if 1 == cache_update:
        structs_cluster.cluster.random_selection = generic_interface.RandomNumber.get_instance().get()
    log.spdlog_debug("{}: {}", fname, errends)


# ---------------------------------------------------------------------------
# Measurement side of the joint vector: mask, then data, then covariance
# (IPCluster). The block sizes come from the current setters, so every
# init/set function above (and init_ntomo_powerspectra, init_binning)
# must have run first.
# ---------------------------------------------------------------------------
def init_data_cluster(cov: str, mask: str, data: str) -> None:
    """Check the cluster state, then read the mask, the data vector, and the covariance into IPCluster, in that
    order.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::init_data_cluster (3ab49b0)

    Parameters: cov, mask, data, the three file names. Returns: nothing.
    """
    # (C lines 936-946)
    fname = "init_data_cluster"
    log.spdlog_debug("{}: {}", fname, errbegins)
    check_cluster_state(fname)
    ipc = IPCluster.get_instance()
    ipc.set_mask(mask)  # set_mask must be called first
    ipc.set_data(data)
    ipc.set_inv_cov(cov)
    log.spdlog_debug("{}: {}", fname, errends)


# ============================================================================
# [SECTION] BLOCK SIZES AND STARTS
# ============================================================================

# ---------------------------------------------------------------------------
# Length of each block (cluster_block order). The ss, gs, gg lengths come
# from the core (compute_data_vector_Mx2pt_N_sizes<0,3>: real space, xi+
# and xi- stacked). Sizes do not depend on the probe flags.
# ---------------------------------------------------------------------------
def compute_data_vector_cluster_sizes() -> np.ndarray:
    """The seven block sizes of the joint vector, in the cluster_block order.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::compute_data_vector_cluster_sizes
    (3ab49b0)

    No parameters. Returns: an int32 array of cluster_block.count sizes.
    """
    fname = "compute_data_vector_cluster_sizes"
    log.spdlog_debug("{}: {}", fname, errbegins)
    cluster = structs_cluster.cluster

    # the pair counts below are written by the pair maps: bring them up to date (C lines 964-965)
    warmup_cluster_pair_maps()

    # The core's real-space 3x2pt sizes (C lines 967-971).
    sizes_3x2pt = generic_interface.compute_data_vector_Mx2pt_N_sizes(0, 3)

    ntheta = structs.Ntable.Ntheta
    nrichness = cluster.richness_nbin

    # The seven sizes; a fixed column is not initialized, and every entry is written (C lines 973-984).
    sizes = np.empty(cluster_block.count, dtype=np.int32)
    sizes[cluster_block.ss] = sizes_3x2pt[0]
    sizes[cluster_block.gs] = sizes_3x2pt[1]
    sizes[cluster_block.gg] = sizes_3x2pt[2]
    sizes[cluster_block.cg] = ntheta*nrichness*cluster.cg_npowerspectra
    sizes[cluster_block.N] = cluster.zdist_nbin*nrichness
    sizes[cluster_block.cc] = (ntheta*cluster_richness_npairs()*
                               cluster.cc_npowerspectra)
    sizes[cluster_block.cs] = ntheta*nrichness*cluster.cs_npowerspectra

    log.spdlog_debug("{}: {}", fname, errends)
    return sizes


# Offset of each block: the summed sizes of the blocks before it.
def compute_data_vector_cluster_starts() -> np.ndarray:
    """The offset of each block of the joint vector: the summed sizes of the blocks before it.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::compute_data_vector_cluster_starts
    (3ab49b0)

    No parameters. Returns: an int32 array of cluster_block.count offsets.
    """
    # (C lines 989-998)
    sizes = compute_data_vector_cluster_sizes()
    start = np.zeros(cluster_block.count, dtype=np.int32)
    for b in range(1, cluster_block.count):
        start[b] = start[b-1] + sizes[b-1]
    return start


# ============================================================================
# [SECTION] Y TRANSFORM AND SELECTION BIAS (DATA-VECTOR LEVEL)
# ============================================================================

# ---------------------------------------------------------------------------
# The Park, Rozo & Krause (2021, arXiv 2004.07504) localization matrix on
# the analysis theta grid, eq (15) of 2503.13631: Sigma = T gamma_t.
#
# PHYSICAL DERIVATION & LOGIC FLOW
#    1. Y(R) = Sigma(R) - Sigma(R_max)
#            = int_{ln R}^{ln R_max} dln R' [2 DSigma + dDSigma/dln R']
#       (P21 eq 9). The integrand removes the enclosed mass: Y at R depends
#       only on the profile between R and R_max.
#    2. With R = f_K(chi(zbar)) theta the map is the same in ln theta, and
#       gamma_t = DSigma/Sigma_crit with Sigma_crit constant per block, so
#       T acts on gamma_t directly (P21 eq 12) and Sigma_crit cancels.
#    3. The bins are uniform in ln theta, Delta = ln(theta_max/theta_min)/N
#       (the area-weighted centers are uniform in ln theta too).
#    4. S = trapezoid rule from theta_i to theta_max (P21 eq 10):
#         S[i][i] = Delta/2, S[i][j] = Delta (i < j < N-1),
#         S[i][N-1] = Delta/2, row N-1 = 0 (Y(R_max) = 0).
#    5. D = d/dln theta by finite differences, divided by Delta: central
#       stencils of half-width min(i, N-1-i, 4) (orders 2 to 8), the
#       one-sided 5-point stencil in rows 0 and N-1.
#    6. T = 2 S + S D (lighthouse cluster_util.c T_Ytransform).
#    Consequence: row N-1 of T is zero (the last theta bin of every cs row
#    carries no information), and Y at bin i reads gamma_t down to bin
#    i - 4: gamma_t is needed at every bin, masked or not.
# ---------------------------------------------------------------------------
def compute_cluster_ytransform_matrix() -> np.ndarray:
    """The Ntheta x Ntheta matrix T = 2S + SD of the Y transform (Sigma = T gamma_t), on the current theta binning.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::compute_cluster_ytransform_matrix
    (3ab49b0)

    No parameters (reads Ntable.Ntheta and Ntable.vt). Returns: T, Ntheta x Ntheta.
    """
    fname = "compute_cluster_ytransform_matrix"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The binning, and the log step (C lines 1036-1046).
    N = structs.Ntable.Ntheta
    if N < ytransform_min_ntheta:
        log.spdlog_critical("{}: the Y transform needs Ntheta >= {} (Ntheta = {})",
                            fname, ytransform_min_ntheta, N)
        raise SystemExit(1)
    if (not (structs.Ntable.vt[structs.RANGE_MAX] > structs.Ntable.vt[structs.RANGE_MIN]) or
            not (structs.Ntable.vt[structs.RANGE_MIN] > 0.0)):
        log.spdlog_critical(errornset, fname, "Ntable.vt[RANGE_MAX] and Ntable.vt[RANGE_MIN]"); raise SystemExit(1)
    Delta = math.log(structs.Ntable.vt[structs.RANGE_MAX]/structs.Ntable.vt[structs.RANGE_MIN])/N

    # --- 1. TRAPEZOID MATRIX S --- (C lines 1048-1057)

    S = np.zeros((N, N))
    for i in range(N - 1):
        S[i, i] = 0.5*Delta
        for j in range(i + 1, N - 1):
            S[i, j] = Delta
        S[i, N-1] = 0.5*Delta

    # --- 2. FINITE-DIFFERENCE MATRIX D --- (C lines 1059-1088)

    # one-sided 5-point first derivative (4th order): coefficients of
    # f(0), f(1), ..., f(4) in row 0; row N-1 mirrors it with the sign flipped
    one_sided = np.array([-25.0/12.0, 4.0, -3.0, 4.0/3.0, -1.0/4.0])

    # central first derivative of half-width w: coefficient of f(i + m),
    # m = 1..w (f(i - m) gets the opposite sign)
    central = np.array([
        [0.0,         0.0,         0.0,         0.0],        # w = 0 (unused)
        [1.0/2.0,     0.0,         0.0,         0.0],        # 2nd order
        [2.0/3.0,    -1.0/12.0,    0.0,         0.0],        # 4th order
        [3.0/4.0,    -3.0/20.0,    1.0/60.0,    0.0],        # 6th order
        [4.0/5.0,    -1.0/5.0,     4.0/105.0,  -1.0/280.0],  # 8th order
    ])
    max_half_width = 4

    D = np.zeros((N, N))
    for m in range(5):
        D[0, m] = one_sided[m]
        D[N-1, N-1-m] = -one_sided[m]
    for i in range(1, N - 1):
        width = min(min(i, N - 1 - i), max_half_width)
        for m in range(1, width + 1):
            D[i, i + m] = central[width, m-1]
            D[i, i - m] = -central[width, m-1]
    D /= Delta

    # --- 3. T = 2 S + S D --- (C lines 1090-1095)

    T = 2.0*S + S @ D

    log.spdlog_debug("{}: {}", fname, errends)
    return T


# ---------------------------------------------------------------------------
# Selection-bias factor of eq (23), applied on the data vector:
#
# PHYSICAL DERIVATION & LOGIC FLOW
#    1. Clusters selected by richness sit preferentially in filaments
#       aligned with the line of sight, which boosts their lensing and
#       clustering signal on large scales (Wu et al. 2022). Eq (23) models
#       the ratio to the unbiased prediction:
#         B(theta) = [b_s1 + b_s2 exp(-R/r_0)] ((1 + zbar)/1.45)^s3,
#         R = theta f_K(chi(zbar)): the comoving transverse separation in
#         Mpc/h (= chi in a flat universe), r_0 in comoving Mpc/h.
#       The redshift factor is the lighthouse s3 extension (0 in the paper).
#    2. theta = the area-weighted center of each angular bin (radians),
#       zbar = zmid_cluster(ni), the nominal bin midpoint (as lighthouse;
#       the paper defines zbar as the mean redshift of the bin's clusters).
#    3. Sigma and w_cg carry B, w_cc carries B^2 (one factor per cluster
#       leg); the counts carry none.
# ---------------------------------------------------------------------------
def compute_cluster_selection_factor() -> np.ndarray:
    """The selection-bias factor B(theta) of eq (23) on the data vector, per cluster bin and angular bin.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::compute_cluster_selection_factor
    (3ab49b0)

    No parameters (reads cluster.selection_model and cluster.selection).
    Returns: the (cluster z bin) x (theta bin) matrix; ones unless cluster.selection_model == CLUSTER_SELECTION_Y6.
    """
    fname = "compute_cluster_selection_factor"
    log.spdlog_debug("{}: {}", fname, errbegins)
    cluster = structs_cluster.cluster

    # Ones, and the return without Y6 (no end log there, as in the C) (C lines 1125-1129).
    ntheta = structs.Ntable.Ntheta
    B = np.ones((cluster.zdist_nbin, ntheta))
    if structs_cluster.CLUSTER_SELECTION_Y6 != cluster.selection_model:
        return B

    # The parameters (C lines 1131-1138).
    b_s1 = cluster.selection[0]
    b_s2 = cluster.selection[1]
    r_0 = cluster.selection[2]  # comoving Mpc/h
    s3 = cluster.selection[3]
    if not (r_0 > 0.0):
        log.spdlog_critical("{}: r_0 = {} must be positive (CLUSTER_SELECTION_Y6)", fname, r_0); raise SystemExit(1)

    theta = generic_interface.compute_binning_real_space()  # radians

    # Each cluster bin at its midpoint; each angular bin (C lines 1142-1157).
    # Question (see the page): zbar is the nominal midpoint, not the clusters' mean redshift (test 1).
    for ni in range(cluster.zdist_nbin):
        # comoving transverse distance to the bin midpoint in Mpc/h
        zbar = redshift_spline_cluster.zmid_cluster(ni)
        a_bar = 1.0/(1.0 + zbar)
        D_M = cosmo3D.f_K(cosmo3D.chi(a_bar))*structs.cosmology.coverH0

        redshift_factor = math.pow((1.0 + zbar)/cluster_selection_pivot_1pz, s3)

        for nt in range(ntheta):
            R = theta[nt]*D_M  # Mpc/h
            B[ni, nt] = (b_s1 + b_s2*math.exp(-R/r_0))*redshift_factor
    log.spdlog_debug("{}: {}", fname, errends)
    return B


# ============================================================================
# [SECTION] BLOCK FILLERS OF THE JOINT THEORY VECTOR
# ============================================================================
#
# Each filler computes the model at the unmasked entries of its block
# (the core compute_X_N_masked engines, read through the IPCluster mask),
# applies the data-vector-level factors, and leaves masked entries at 0.

# ---------------------------------------------------------------------------
# ss: xi+ half-block then xi- half-block, times (1+m_z1)(1+m_z2).
# ---------------------------------------------------------------------------
def compute_ss_block_masked(dv: np.ndarray, start: int) -> None:
    """Fill the ss block at its unmasked entries: xi+ then xi-, times (1+m^i)(1+m^j) (Limber only).

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::compute_ss_block_masked (3ab49b0)

    Parameters: dv, the theory vector (full layout), changed in place; start, the block's offset. Returns: nothing.
    """
    # (C lines 1173-1195)
    ipc = IPCluster.get_instance()
    ntheta = structs.Ntable.Ntheta
    xim_offset = ntheta*structs.tomo.shear_Npowerspectra

    for nz in range(structs.tomo.shear_Npowerspectra):
        z1 = redshift_spline.Z1(nz)
        z2 = redshift_spline.Z2(nz)
        shear_calib = ((1.0 + structs.nuisance.shear_calibration_m[z1])*
                       (1.0 + structs.nuisance.shear_calibration_m[z2]))
        for i in range(ntheta):
            index_xip = start + ntheta*nz + i
            index_xim = index_xip + xim_offset
            if ipc.get_mask(index_xip):
                dv[index_xip] = cosmo2D.xi_pm_tomo(1, i, z1, z2, 1)*shear_calib
            if ipc.get_mask(index_xim):
                dv[index_xim] = cosmo2D.xi_pm_tomo(-1, i, z1, z2, 1)*shear_calib


# ---------------------------------------------------------------------------
# gs: gamma_t plus the point-mass term, times (1+m_zs) (the core real-space
# recipe, add_calib_and_set_mask_X_N<0,1,1>).
# ---------------------------------------------------------------------------
def compute_gs_block_masked(dv: np.ndarray, start: int) -> None:
    """Fill the gs block at its unmasked entries: gamma_t plus the point-mass term, times (1+m^j) of the source bin.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::compute_gs_block_masked (3ab49b0)

    Parameters: dv, the theory vector (full layout), changed in place; start, the block's offset. Returns: nothing.
    """
    # (C lines 1202-1222)
    ipc = IPCluster.get_instance()
    ntheta = structs.Ntable.Ntheta
    theta = generic_interface.compute_binning_real_space()  # radians

    for nz in range(structs.tomo.ggl_Npowerspectra):
        zl = redshift_spline.ZL(nz)
        zs = redshift_spline.ZS(nz)
        shear_calib = 1.0 + structs.nuisance.shear_calibration_m[zs]
        for i in range(ntheta):
            index = start + ntheta*nz + i
            if ipc.get_mask(index):
                gammat = cosmo2D.w_gammat_tomo(i, zl, zs, structs.like.adopt_limber[structs.LIMBER_GS])
                point_mass = generic_interface.PointMass.get_instance().get_pm(zl, zs, theta[i])
                dv[index] = (gammat + point_mass)*shear_calib


# ---------------------------------------------------------------------------
# gg: w_gg auto spectra of the lens bins.
# ---------------------------------------------------------------------------
def compute_gg_block_masked(dv: np.ndarray, start: int) -> None:
    """Fill the gg block at its unmasked entries: w of each lens bin with itself.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::compute_gg_block_masked (3ab49b0)

    Parameters: dv, the theory vector (full layout), changed in place; start, the block's offset. Returns: nothing.
    """
    # (C lines 1228-1241)
    ipc = IPCluster.get_instance()
    ntheta = structs.Ntable.Ntheta

    for nz in range(structs.tomo.clustering_Npowerspectra):
        for i in range(ntheta):
            index = start + ntheta*nz + i
            if ipc.get_mask(index):
                dv[index] = cosmo2D.w_gg_tomo(i, nz, nz, structs.like.adopt_limber[structs.LIMBER_GG])


# ---------------------------------------------------------------------------
# cg: w_cg times the selection factor B(theta) of its cluster bin.
# Layout [cg pair][lambda][theta].
# ---------------------------------------------------------------------------
def compute_cg_block_masked(dv: np.ndarray, start: int, selection: np.ndarray) -> None:
    """Fill the cg block at its unmasked entries: B w_cg for each cg pair and richness bin.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::compute_cg_block_masked (3ab49b0)

    Parameters: dv, the theory vector (full layout), changed in place; start, the block's offset; selection, the
        (cluster bin) x (theta bin) factor B. Returns: nothing.
    """
    # (C lines 1248-1272)
    ipc = IPCluster.get_instance()
    ntheta = structs.Ntable.Ntheta
    nrichness = structs_cluster.cluster.richness_nbin

    for n in range(structs_cluster.cluster.cg_npowerspectra):
        ni = redshift_spline_cluster.ZC_cg(n)
        ng = redshift_spline_cluster.ZG_cg(n)
        for nl in range(nrichness):
            row_start = start + ntheta*(nrichness*n + nl)
            for i in range(ntheta):
                index = row_start + i
                if ipc.get_mask(index):
                    w_cg = cosmo2D_cluster.w_cg_tomo(i, nl, ni, ng, cluster_adopt_limber_cg)
                    dv[index] = selection[ni, i]*w_cg


# ---------------------------------------------------------------------------
# N: expected counts, layout [cluster z bin][lambda]. No selection bias
# and no calibration: eq (16) as it is.
# ---------------------------------------------------------------------------
def compute_N_block_masked(dv: np.ndarray, start: int) -> None:
    """Fill the counts block at its unmasked entries: N_cluster_tomo of each (cluster bin, richness bin).

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::compute_N_block_masked (3ab49b0)

    Parameters: dv, the theory vector (full layout), changed in place; start, the block's offset. Returns: nothing.
    """
    # (C lines 1279-1292)
    ipc = IPCluster.get_instance()
    nrichness = structs_cluster.cluster.richness_nbin

    for ni in range(structs_cluster.cluster.zdist_nbin):
        for nl in range(nrichness):
            index = start + nrichness*ni + nl
            if ipc.get_mask(index):
                dv[index] = cosmo2D_cluster.N_cluster_tomo(nl, ni)


# ---------------------------------------------------------------------------
# cc: w_cc times B(theta)^2 (one selection factor per cluster leg).
# Layout [cluster z bin][richness pair nl1 <= nl2][theta].
# ---------------------------------------------------------------------------
def compute_cc_block_masked(dv: np.ndarray, start: int, selection: np.ndarray) -> None:
    """Fill the cc block at its unmasked entries: B^2 w_cc for each cluster bin and richness pair.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::compute_cc_block_masked (3ab49b0)

    Parameters: dv, the theory vector (full layout), changed in place; start, the block's offset; selection, the
        (cluster bin) x (theta bin) factor B. Returns: nothing.
    """
    # (C lines 1299-1324)
    ipc = IPCluster.get_instance()
    ntheta = structs.Ntable.Ntheta
    npairs = cluster_richness_npairs()

    for ni in range(structs_cluster.cluster.cc_npowerspectra):
        for n in range(npairs):
            nl1 = redshift_spline_cluster.NL1_cc(n)
            nl2 = redshift_spline_cluster.NL2_cc(n)
            row_start = start + ntheta*(npairs*ni + n)
            for i in range(ntheta):
                index = row_start + i
                if ipc.get_mask(index):
                    w_cc = cosmo2D_cluster.w_cc_tomo(i, nl1, nl2, ni, cluster_adopt_limber_cc)
                    dv[index] = selection[ni, i]*selection[ni, i]*w_cc


# ---------------------------------------------------------------------------
# cs: cluster lensing. Layout [cs pair][lambda][theta].
#
# PHYSICAL DERIVATION & LOGIC FLOW
#    1. gamma_t(theta_k) of the (cluster bin, source bin, richness bin) row
#       at every theta bin with the Y transform (at the unmasked bins only
#       without it): T couples bin i to bins i-4 .. N-1, so a masked bin
#       still feeds the unmasked ones (only a fully masked row is skipped).
#    2. Localization, eq (15): Sigma_i = sum_k T_ik gamma_t(theta_k)
#       (cluster.ytransform = 1); Sigma = gamma_t otherwise (Y1).
#    3. Selection bias, eq (23), after the transform: Sigma_i *= B_i.
#    4. Shear calibration of the source leg: Sigma_i *= (1 + m_ns).
#    5. Mask.
# ---------------------------------------------------------------------------
def compute_cs_block_masked(dv: np.ndarray, start: int, selection: np.ndarray, T: np.ndarray) -> None:
    """Fill the cs block: for each (cs pair, richness bin) row with an unmasked entry, gamma_t, then T gamma_t (with
    the Y transform), times B and (1+m^j); masked entries set to 0.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::compute_cs_block_masked (3ab49b0)

    Parameters: dv, the theory vector (full layout), changed in place; start, the block's offset; selection, the
        (cluster bin) x (theta bin) factor B; T, the Y-transform matrix (empty without the Y transform).
    Returns: nothing.
    """
    # The sizes and the two work vectors (C lines 1348-1354).
    ipc = IPCluster.get_instance()
    ntheta = structs.Ntable.Ntheta
    nrichness = structs_cluster.cluster.richness_nbin
    ytransform = (1 == structs_cluster.cluster.ytransform)

    gammat = np.zeros(ntheta)
    sigma = np.zeros(ntheta)

    for n in range(structs_cluster.cluster.cs_npowerspectra):
        # The pair and its calibration (C lines 1356-1359).
        ni = redshift_spline_cluster.ZC_cs(n)
        ns = redshift_spline_cluster.ZS_cs(n)
        shear_calib = 1.0 + structs.nuisance.shear_calibration_m[ns]

        for nl in range(nrichness):
            row_start = start + ntheta*(nrichness*n + nl)

            # A fully masked row is skipped (C lines 1364-1370).
            nkept = 0
            for i in range(ntheta):
                nkept += ipc.get_mask(row_start + i)
            if 0 == nkept:
                continue

            # --- 1. GAMMA_T (EVERY BIN WITH THE Y TRANSFORM) --- (C lines 1372-1378)
            gammat[:] = 0.0  # .zeros()
            for i in range(ntheta):
                if ytransform or ipc.get_mask(row_start + i):
                    gammat[i] = cosmo2D_cluster.w_gammat_cluster_tomo(i, nl, ni, ns)

            # --- 2. LOCALIZATION --- (C lines 1380-1386); Armadillo's assignment copies.
            if ytransform:
                sigma = T @ gammat
            else:
                sigma = gammat.copy()

            # --- 3.-5. SELECTION BIAS, CALIBRATION, MASK --- (C lines 1388-1397)
            for i in range(ntheta):
                index = row_start + i
                if ipc.get_mask(index):
                    dv[index] = selection[ni, i]*sigma[i]*shear_calib
                else:
                    dv[index] = 0.0


# ---------------------------------------------------------------------------
# The cobaya-facing theory vector of the joint analysis, full layout
# (zeros off-mask), to be compared with IPCluster's data by get_chi2.
#
#   sizes/starts -> dv = 0
#     -> ss, gs, gg (like.* flags)
#     -> pair maps + cluster_warmup(), single-threaded, then
#        B(theta), T -> cg, N, cc, cs (cluster.probe_* flags)
# ---------------------------------------------------------------------------
def compute_data_vector_cluster_masked() -> np.ndarray:
    """The joint theory vector in the full layout (zeros off the mask); the blocks of probes that are off stay at
    zero.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::compute_data_vector_cluster_masked
    (3ab49b0)

    No parameters. Returns: the theory vector, length the sum of the block sizes.
    """
    fname = "compute_data_vector_cluster_masked"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The mask and the state (C lines 1417-1422).
    ipc = IPCluster.get_instance()
    if not ipc.is_mask_set():
        log.spdlog_critical(errornset, fname, "mask (init_data_cluster)"); raise SystemExit(1)
    check_cluster_state(fname)

    # The sizes against the mask's (C lines 1424-1435).
    sizes = compute_data_vector_cluster_sizes()
    start = compute_data_vector_cluster_starts()
    ndata = int(np.sum(sizes))  # arma::accu (integers: exact in any order)
    if ndata != ipc.get_ndata():
        log.spdlog_critical("{}: {} (data vector size {} != mask size {})",
                            fname, errleii, ndata, ipc.get_ndata())
        raise SystemExit(1)

    dv = np.zeros(ndata)

    # --- 1. GALAXY BLOCKS --- (C lines 1437-1447)

    if 1 == structs.like.probe[structs.PROBE_SS]:
        compute_ss_block_masked(dv, int(start[cluster_block.ss]))
    if 1 == structs.like.probe[structs.PROBE_GS]:
        compute_gs_block_masked(dv, int(start[cluster_block.gs]))
    if 1 == structs.like.probe[structs.PROBE_GG]:
        compute_gg_block_masked(dv, int(start[cluster_block.gg]))

    # --- 2. CLUSTER BLOCKS --- (C lines 1449-1477)

    cluster = structs_cluster.cluster
    if 1 == any_cluster_probe():
        # the pair maps and the lazily filled cluster tables are built here,
        # single-threaded, before any threaded loop of a C function reads
        # them (cluster_warmup skips the one-halo table when cluster lensing
        # is off; only the cs block reads it)
        warmup_cluster_pair_maps()
        halo_cluster.cluster_warmup()

        selection = compute_cluster_selection_factor()

        if 1 == cluster.probe[structs_cluster.CLUSTER_PROBE_CG]:
            compute_cg_block_masked(dv, int(start[cluster_block.cg]), selection)
        if 1 == cluster.probe[structs_cluster.CLUSTER_PROBE_N]:
            compute_N_block_masked(dv, int(start[cluster_block.N]))
        if 1 == cluster.probe[structs_cluster.CLUSTER_PROBE_CC]:
            compute_cc_block_masked(dv, int(start[cluster_block.cc]), selection)
        if 1 == cluster.probe[structs_cluster.CLUSTER_PROBE_CS]:
            T = np.zeros((0, 0))  # matrix T; (empty)
            if 1 == cluster.ytransform:
                T = compute_cluster_ytransform_matrix()
            compute_cs_block_masked(dv, int(start[cluster_block.cs]), selection, T)

    log.spdlog_debug("{}: {}", fname, errends)
    return dv


# ============================================================================
# [SECTION] CLASS IPCluster MEMBER FUNCTIONS
# ============================================================================

def IPCluster_reset(self: IPCluster) -> None:
    """Clear the mask, the data, and the covariance, and their flags.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::IPCluster::reset (3ab49b0)

    Parameters: self, the IPCluster singleton. Returns: nothing.
    """
    # The flags, the sizes, the file names, and the arrays emptied (Armadillo's .reset()) (C lines 1489-1507).
    self.is_mask_set_ = False
    self.is_data_set_ = False
    self.is_inv_cov_set_ = False
    self.ndata_ = 0
    self.ndata_sqzd_ = 0
    self.mask_filename_ = ""
    self.cov_filename_ = ""
    self.data_filename_ = ""
    self.mask_ = np.zeros(0, dtype=np.int32)
    self.index_sqzd_ = np.zeros(0, dtype=np.int32)
    self.data_masked_ = np.zeros(0)
    self.cov_masked_ = np.zeros((0, 0))
    self.inv_cov_masked_ = np.zeros((0, 0))
    self.data_masked_sqzd_ = np.zeros(0)
    self.cov_masked_sqzd_ = np.zeros((0, 0))
    self.inv_cov_masked_sqzd_ = np.zeros((0, 0))


IPCluster.reset = IPCluster_reset


# ---------------------------------------------------------------------------
# Build the mask of the joint vector and the full <-> sqzd index map.
#
# Stages:
#   read column 1 of the mask file (one row per joint-vector entry)
#     -> validate: every entry is 0 or 1
#     -> zero the blocks whose probe is off (like.* for ss/gs/gg,
#        cluster.probe_* for cg/N/cc/cs)
#     -> with the Y transform, zero the last theta bin of every cs row:
#        the last row of T vanishes, so model, data and covariance are
#        identically zero there
#     -> ndata_sqzd_ = number of surviving 1s (> 0)
#     -> index_sqzd_(i) = running count of 1s before i, -1 if masked
# ---------------------------------------------------------------------------
def IPCluster_set_mask(self: IPCluster, mask_filename: str) -> None:
    """Read the mask (column 1 of the file, each 0 or 1), zero the blocks of the probes that are off and, with cs and
    the Y transform, the last angular bin of every cs row; build the full-to-squeezed index map.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::IPCluster::set_mask (3ab49b0)

    Parameters: self, the IPCluster singleton; mask_filename, the mask file (one row per entry of the joint vector).
    Returns: nothing.
    """
    fname = "IPCluster::set_mask"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The sizes and starts, and the mask sized (C lines 1529-1540).
    sizes = compute_data_vector_cluster_sizes()
    start = compute_data_vector_cluster_starts()

    self.ndata_ = int(np.sum(sizes))  # arma::accu
    if not (self.ndata_ > 0):
        log.spdlog_critical(errornset, fname, "data-vector size"); raise SystemExit(1)
    self.mask_filename_ = mask_filename
    self.mask_ = np.empty(self.ndata_, dtype=np.int32)  # set_size

    # --- 1. READ AND VALIDATE --- (C lines 1542-1561)

    table = generic_interface.read_table(mask_filename)
    if int(table.shape[0]) != self.ndata_:
        log.spdlog_critical("{}: mask file {} has {} rows (joint data vector: {})",
                            fname, mask_filename, table.shape[0], self.ndata_)
        raise SystemExit(1)
    if table.shape[1] < 2:
        log.spdlog_critical("{}: mask file {} needs two columns (index, mask)",
                            fname, mask_filename)
        raise SystemExit(1)
    for i in range(self.ndata_):
        self.mask_[i] = int(table[i, 1] + mask_rounding_guard)  # static_cast<int>: truncation toward zero
        if not (0 == self.mask_[i] or 1 == self.mask_[i]):
            log.spdlog_critical("{}: inconsistent mask (entry {} = {})", fname, i, table[i, 1]); raise SystemExit(1)

    # --- 2. ZERO THE BLOCKS OF DISABLED PROBES --- (C lines 1563-1579)

    enabled = np.empty(cluster_block.count, dtype=np.int32)
    enabled[cluster_block.ss] = structs.like.probe[structs.PROBE_SS]
    enabled[cluster_block.gs] = structs.like.probe[structs.PROBE_GS]
    enabled[cluster_block.gg] = structs.like.probe[structs.PROBE_GG]
    enabled[cluster_block.cg] = structs_cluster.cluster.probe[structs_cluster.CLUSTER_PROBE_CG]
    enabled[cluster_block.N] = structs_cluster.cluster.probe[structs_cluster.CLUSTER_PROBE_N]
    enabled[cluster_block.cc] = structs_cluster.cluster.probe[structs_cluster.CLUSTER_PROBE_CC]
    enabled[cluster_block.cs] = structs_cluster.cluster.probe[structs_cluster.CLUSTER_PROBE_CS]
    for b in range(cluster_block.count):
        if 0 == enabled[b]:
            for i in range(int(start[b]), int(start[b]) + int(sizes[b])):
                self.mask_[i] = 0

    # --- 3. Y SPACE: THE LAST THETA BIN OF EVERY cs ROW --- (C lines 1581-1596)
    # Question (see the page): the mask is not rebuilt when the probes change later (test 2).

    if (1 == structs_cluster.cluster.probe[structs_cluster.CLUSTER_PROBE_CS] and
            1 == structs_cluster.cluster.ytransform):
        ntheta = structs.Ntable.Ntheta
        nrows = structs_cluster.cluster.cs_npowerspectra*structs_cluster.cluster.richness_nbin
        nforced = 0
        for row in range(nrows):
            index = int(start[cluster_block.cs]) + ntheta*row + (ntheta - 1)
            nforced += int(self.mask_[index])
            self.mask_[index] = 0
        if nforced > 0:
            log.spdlog_info("{}: masked the last theta bin of {} cs rows (zero in Y space)",
                            fname, nforced)

    # --- 4. SQUEEZED INDEX MAP --- (C lines 1598-1620)

    self.ndata_sqzd_ = int(np.sum(self.mask_))  # arma::accu
    if not (self.ndata_sqzd_ > 0):
        log.spdlog_critical("{}: mask file {} left no data points after masking",
                            fname, mask_filename)
        raise SystemExit(1)
    self.index_sqzd_ = np.empty(self.ndata_, dtype=np.int32)  # set_size
    j = 0
    for i in range(self.ndata_):
        if self.mask_[i] > 0:
            self.index_sqzd_[i] = j
            j += 1
        else:
            self.index_sqzd_[i] = -1
    if j != self.ndata_sqzd_:
        log.spdlog_critical("{}: {} mask operation", fname, errleii); raise SystemExit(1)

    # the data and covariance of a previous mask are no longer valid (C lines 1622-1629)
    self.is_data_set_ = False
    self.is_inv_cov_set_ = False
    self.is_mask_set_ = True

    log.spdlog_debug("{}: mask file {} left {} non-masked elements",
                     fname, mask_filename, self.ndata_sqzd_)
    log.spdlog_debug("{}: {}", fname, errends)


IPCluster.set_mask = IPCluster_set_mask


# ---------------------------------------------------------------------------
# Load the measured joint vector (column 1 of the file), zeroed off-mask,
# in both layouts. Requires set_mask.
# ---------------------------------------------------------------------------
def IPCluster_set_data(self: IPCluster, datavector_filename: str) -> None:
    """Read the data vector (column 1 of the file), zeroed off the mask, in the full and the squeezed layouts.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::IPCluster::set_data (3ab49b0)

    Parameters: self, the IPCluster singleton; datavector_filename, the data file (ndata_ rows). Returns: nothing.
    """
    fname = "IPCluster::set_data"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The mask first, then the file (C lines 1641-1653).
    if not (self.is_mask_set_):
        log.spdlog_critical(errornset, fname, "mask"); raise SystemExit(1)
    self.data_filename_ = datavector_filename

    table = generic_interface.read_table(datavector_filename)
    if (int(table.shape[0]) != self.ndata_ or
            table.shape[1] < 2):
        log.spdlog_critical("{}: inconsistent data vector {} ({} rows, joint vector {})",
                            fname, datavector_filename, table.shape[0], self.ndata_)
        raise SystemExit(1)

    # The two layouts (set_size: uninitialized) (C lines 1655-1664).
    self.data_masked_ = np.empty(self.ndata_)
    self.data_masked_sqzd_ = np.empty(self.ndata_sqzd_)
    for i in range(self.ndata_):
        self.data_masked_[i] = table[i, 1]*self.mask_[i]
        if 1 == self.mask_[i]:
            self.data_masked_sqzd_[self.index_sqzd_[i]] = self.data_masked_[i]
    self.is_data_set_ = True
    log.spdlog_debug("{}: {}", fname, errends)


IPCluster.set_data = IPCluster_set_data


# ---------------------------------------------------------------------------
# True when the file starts with the NumPy .npy magic string.
# ---------------------------------------------------------------------------
def is_npy_file(file_name: str) -> bool:
    """True when the file starts with the NumPy magic string (the format is recognized by content, not by name).

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::is_npy_file (3ab49b0)

    Parameters: file_name, the file. Returns: whether its first six bytes are b"\\x93NUMPY".
    """
    # (C lines 1671-1677): an ifstream that cannot open reads nothing (gcount 0), so the answer is False.
    try:
        with open(file_name, "rb") as input_file:
            magic = input_file.read(6)
    except OSError:
        magic = b""
    return (6 == len(magic)) and (magic == b"\x93NUMPY")


# ---------------------------------------------------------------------------
# Read a covariance stored as a NumPy .npy file: the packed upper triangle
# (diagonal included) of the n x n matrix, row by row (row i holds columns
# j = i ... n-1; numpy: C[np.triu_indices(n)]), as little-endian float64.
# Returns the (i, j, cov) table that read_table returns for the 3-column
# text format, so both formats share every later stage of set_inv_cov.
#
# Why: the joint covariance of the cluster data set (n = 2812) is 124 MB as
# text and 32 MB in this form, and every regeneration of it adds a Git LFS
# object. The doubles are stored exactly (scripts/make_synthetic_data.py
# writes them), so the inverse and every chi2 are bitwise those of the
# text file holding the same numbers.
#
# Validation: critical() + exit(1) unless the file holds an .npy header of
# version 1-3 describing a C-ordered 1-D '<f8' array of n(n+1)/2 entries,
# followed by exactly that many doubles.
# ---------------------------------------------------------------------------
def read_npy_packed_upper_cov(file_name: str, n: int) -> np.ndarray:
    """Read a covariance stored as the packed upper triangle of little-endian doubles in a .npy file (version 1 to
    3), and return it as the (i, j, cov) table of the three-column text format.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::read_npy_packed_upper_cov (3ab49b0)

    The ifstream's state is the flag `input_file_ok`: a read that gets fewer bytes than asked clears it, and later
    reads get nothing, as a failed stream's do.

    Parameters:
      file_name - the .npy file
      n         - size of the joint vector (the covariance is n x n)

    Returns:
      (n(n+1)/2 x 3) matrix of (i, j, cov) rows, i <= j
    """
    fname = "read_npy_packed_upper_cov"

    # A big-endian host (if constexpr: a compile-time test in C++) (C lines 1706-1710).
    if sys.byteorder != "little":
        log.spdlog_critical("{}: {} holds little-endian doubles; this host is big-endian",
                            fname, file_name)
        raise SystemExit(1)

    # The file (C lines 1711-1715).
    try:
        input_file = open(file_name, "rb")
    except OSError:
        log.spdlog_critical("{}: file {} cannot be opened", fname, file_name); raise SystemExit(1)
    input_file_ok = True

    try:
        # magic (6 bytes), major and minor version, header length: 2 bytes
        # (version 1) or 4 bytes (versions 2 and 3), little-endian (C lines 1716-1735)
        lead = bytearray(10)
        got = input_file.read(8)
        lead[:len(got)] = got
        if len(got) < 8:
            input_file_ok = False
        major = lead[6]
        hlen = 0
        if 1 == major:
            got = input_file.read(2) if input_file_ok else b""
            lead[8:8 + len(got)] = got
            if len(got) < 2:
                input_file_ok = False
            hlen = lead[8] | (lead[9] << 8)
        elif 2 == major or 3 == major:
            b = bytearray(4)
            got = input_file.read(4) if input_file_ok else b""
            b[:len(got)] = got
            if len(got) < 4:
                input_file_ok = False
            hlen = b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)
        else:
            log.spdlog_critical("{}: {}: unsupported .npy version {}", fname, file_name, major)
            raise SystemExit(1)

        # The header, blank-filled, then read over (C lines 1736-1741).
        got = input_file.read(hlen) if input_file_ok else b""
        header = got.decode("latin-1") + " "*(hlen - len(got))
        if len(got) < hlen:
            input_file_ok = False
        if not input_file_ok:
            log.spdlog_critical("{}: {}: truncated .npy header", fname, file_name); raise SystemExit(1)

        # the header is a python dict literal; compare it without whitespace (C lines 1742-1758)
        h = ""
        for c in header:
            if c not in " \t\n\v\f\r":  # std::isspace in the C locale
                h += c
        npacked = n*(n + 1)//2
        shape = "'shape':({},)".format(npacked)  # fmt::format
        if ("'descr':'<f8'" not in h or
                "'fortran_order':False" not in h or
                shape not in h):
            log.spdlog_critical("{}: {}: header {} is not a 1-D '<f8' array of {} entries "
                                "(the packed upper triangle of the {} x {} covariance)",
                                fname, file_name, header, npacked, n, n)
            raise SystemExit(1)

        # The doubles, and nothing after them (C lines 1759-1770).
        got = input_file.read(npacked*8)
        if len(got) < npacked*8:
            input_file_ok = False
        if not input_file_ok:
            log.spdlog_critical("{}: {}: fewer than {} doubles after the header",
                                fname, file_name, npacked)
            raise SystemExit(1)
        packed = np.frombuffer(got, dtype="<f8")
        if input_file.peek(1)[:1] != b"":  # std::char_traits<char>::eof() != input_file.peek()
            log.spdlog_critical("{}: {}: bytes left after {} doubles", fname, file_name, npacked)
            raise SystemExit(1)
    finally:
        input_file.close()

    # The (i, j, cov) rows (C lines 1771-1781).
    table = np.empty((npacked, 3))
    r = 0
    for i in range(n):
        for j in range(i, n):
            table[r, 0] = i
            table[r, 1] = j
            table[r, 2] = packed[r]
            r += 1
    return table


# ---------------------------------------------------------------------------
# Load, mask and invert the covariance of the joint vector.
#
# Accepted formats (read_table columns): 3 = (i, j, cov); 4 = (i, j,
# gauss, non-gauss), summed; 10 = CosmoCov, cov = col 8 + col 9. A NumPy
# .npy file (recognized by its magic string, not its name) holds the
# packed upper triangle in binary and is read as the 3-column format (see
# read_npy_packed_upper_cov). Each stored element is mirrored; off-diagonal
# elements are zeroed when either index is masked, masked diagonals are
# kept (the IP recipe, so get_cov_masked shows the file's variances).
#
# Stages after assembly (see the class header for why the squeezed
# matrix is the one inverted):
#   squeeze to the unmasked entries -> positive diagonal check -> eig_sym
#   check of the correlation matrix (every eigenvalue > 0) -> invert it by
#   solve(R, I) and check the residual R R^-1 - I -> rescale by the
#   standard deviations -> expand the inverse to the full layout (zero rows
#   and columns at masked entries).
# ---------------------------------------------------------------------------
def IPCluster_set_inv_cov(self: IPCluster, cov_filename: str) -> None:
    """Read the covariance (3, 4, or 10 columns, or .npy), mirror and mask it, squeeze it, check it, invert it
    through its correlation matrix, and expand the inverse to the full layout.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::IPCluster::set_inv_cov (3ab49b0)

    Parameters: self, the IPCluster singleton; cov_filename, the covariance file. Returns: nothing.
    """
    fname = "IPCluster::set_inv_cov"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # The mask first, then the file in either format (C lines 1807-1814).
    if not (self.is_mask_set_):
        log.spdlog_critical(errornset, fname, "mask"); raise SystemExit(1)
    self.cov_filename_ = cov_filename
    table = (read_npy_packed_upper_cov(cov_filename, self.ndata_) if is_npy_file(cov_filename) else
             generic_interface.read_table(cov_filename))

    # --- 1. COLUMNS OF THE FILE FORMAT --- (C lines 1816-1845)

    ncols = int(table.shape[1])
    col_a = -1  # covariance = table(r, col_a) [+ table(r, col_b)]
    col_b = -1
    if ncols == 3:
        col_a = 2
    elif ncols == 4:
        col_a = 2
        col_b = 3
    elif ncols == 10:
        col_a = 8
        col_b = 9
    else:
        log.spdlog_critical("{}: invalid format for cov file = {}", fname, cov_filename); raise SystemExit(1)

    # --- 2. FULL MASKED MATRIX --- (C lines 1847-1870)

    self.cov_masked_ = np.zeros((self.ndata_, self.ndata_))
    for r in range(int(table.shape[0])):
        # std::lround: half away from zero
        j = int(math.copysign(math.floor(abs(table[r, 0]) + 0.5), table[r, 0]))
        k = int(math.copysign(math.floor(abs(table[r, 1]) + 0.5), table[r, 1]))
        if j < 0 or k < 0 or j >= self.ndata_ or k >= self.ndata_:
            log.spdlog_critical("{}: cov file {} row {}: index ({}, {}) outside [0, {})",
                                fname, cov_filename, r, j, k, self.ndata_)
            raise SystemExit(1)
        value = table[r, col_a]
        if col_b >= 0:
            value += table[r, col_b]
        if j == k:
            self.cov_masked_[j, k] = value
        else:
            masked = value*self.mask_[j]*self.mask_[k]
            self.cov_masked_[j, k] = masked
            self.cov_masked_[k, j] = masked

    # --- 3. SQUEEZE --- (C lines 1872-1886)

    self.cov_masked_sqzd_ = np.zeros((self.ndata_sqzd_, self.ndata_sqzd_))
    for i in range(self.ndata_):
        if 0 == self.mask_[i]:
            continue
        for j in range(self.ndata_):
            if 1 == self.mask_[j]:
                a = self.index_sqzd_[i]
                b = self.index_sqzd_[j]
                self.cov_masked_sqzd_[a, b] = self.cov_masked_[i, j]

    # --- 4. CHECK AND INVERT THE SQUEEZED MATRIX --- (C lines 1888-1939)

    # Ask OpenBLAS for one thread, then hold the dense algebra itself on
    # one thread with the scope guard: a pthreads OpenBLAS keeps the
    # limit, but the OpenMP build resizes its team from
    # omp_get_max_threads() at every call outside a parallel region, and
    # its threaded factorization has produced a wrong inverse in the
    # sibling IP::set_inv_cov (caught by the residual test). The scope
    # runs through the solve, the residual check and the rescale below.
    generic_interface.set_blas_single_threaded()
    # [[maybe_unused]] const ScopedSerialAlgebra serial_algebra; (C line 1898): the guard lives to the end of the
    # function, so the `with` block runs to the end (the C++ destructor restores the team there).
    with generic_interface.ScopedSerialAlgebra():
        # Every variance positive (C lines 1900-1906).
        for a in range(self.ndata_sqzd_):
            if not (self.cov_masked_sqzd_[a, a] > 0.0):
                log.spdlog_critical("{}: non-positive variance {} at unmasked squeezed entry {}",
                                    fname, self.cov_masked_sqzd_[a, a], a)
                raise SystemExit(1)
        # The joint vector's variances span ~19 orders of magnitude (xi- ~1e-15,
        # counts ~1e4), so eigenvalues of the raw matrix carry round-off of order
        # 1e-16 * lambda_max (a positive-definite covariance showed raw
        # eigenvalues down to -1e-12 next to lambda_max = 7.6e3). The test and
        # the inversion run on the correlation matrix R = D^-1/2 C D^-1/2
        # (scale invariant, unit diagonal), and C^-1 = D^-1/2 R^-1 D^-1/2 (C lines 1907-1922).
        inv_sigma = 1.0/np.sqrt(np.diag(self.cov_masked_sqzd_))
        corr = self.cov_masked_sqzd_*np.outer(inv_sigma, inv_sigma)  # % (inv_sigma*inv_sigma.t())
        eigvals = np.linalg.eigvalsh(corr)  # arma::eig_sym: the eigenvalues, ascending
        for a in range(self.ndata_sqzd_):
            if not (eigvals[a] > 0.0):
                log.spdlog_critical("{}: masked correlation matrix not positive definite "
                                    "(eigenvalue {} = {})", fname, a, eigvals[a])
                raise SystemExit(1)
        # Solve R X = I: each column of X is the solution for one unit vector
        # on the right-hand side, so X is R^-1. Keep OpenBLAS at one thread
        # for both the solve and the product checking R X = I. A wrong inverse
        # would change every chi2; stop here if the residual exceeds tolerance (C lines 1923-1939).
        # arma::solve returns false on failure; np.linalg.solve raises LinAlgError instead.
        ident = np.eye(self.ndata_sqzd_, self.ndata_sqzd_)
        inv_corr = np.empty((0, 0))
        try:
            inv_corr = np.linalg.solve(corr, ident)
            solved = True
        except np.linalg.LinAlgError:
            solved = False
        if not solved:
            log.spdlog_critical("{}: inversion of the masked correlation matrix failed", fname); raise SystemExit(1)
        residual = np.abs(corr @ inv_corr - ident).max()
        if not (residual < 1.0e-8):
            log.spdlog_critical("{}: the inverse of the masked correlation matrix is wrong "
                                "(max |R R^-1 - I| = {})", fname, residual)
            raise SystemExit(1)
        self.inv_cov_masked_sqzd_ = inv_corr*np.outer(inv_sigma, inv_sigma)

        # --- 5. EXPAND THE INVERSE --- (C lines 1941-1958)

        self.inv_cov_masked_ = np.zeros((self.ndata_, self.ndata_))
        for i in range(self.ndata_):
            if 0 == self.mask_[i]:
                continue
            for j in range(self.ndata_):
                if 1 == self.mask_[j]:
                    a = self.index_sqzd_[i]
                    b = self.index_sqzd_[j]
                    self.inv_cov_masked_[i, j] = self.inv_cov_masked_sqzd_[a, b]

        self.is_inv_cov_set_ = True
        log.spdlog_debug("{}: {}", fname, errends)


IPCluster.set_inv_cov = IPCluster_set_inv_cov


# ---------------------------------------------------------------------------
# chi2 = delta^T C^-1 delta on the squeezed views,
# delta = sqzd(theory) - data.
# ---------------------------------------------------------------------------
def IPCluster_get_chi2(self: IPCluster, datavector: np.ndarray) -> float:
    """chi2 = (t - d)^T C^-1 (t - d) on the squeezed vectors; stops on missing inputs, a wrong length, or a
    negative chi2.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::IPCluster::get_chi2 (3ab49b0)

    Parameters: self, the IPCluster singleton; datavector, the theory vector in the full layout (length ndata_).
    Returns: chi2 (non-negative).
    """
    fname = "IPCluster::get_chi2"
    log.spdlog_debug("{}: {}", fname, errbegins)

    # Data, inverse, and the length (C lines 1970-1981).
    if not (self.is_data_set_):
        log.spdlog_critical(errornset, fname, "data_vector"); raise SystemExit(1)
    if not (self.is_inv_cov_set_):
        log.spdlog_critical(errornset, fname, "inv_cov"); raise SystemExit(1)
    if int(datavector.size) != self.ndata_:
        log.spdlog_critical(errorsz1d, fname, erriiwz, datavector.size, self.ndata_); raise SystemExit(1)

    # The quadratic form, and a negative value stops the program (C lines 1982-1990).
    delta = (self.sqzd_theory_data_vector(datavector) -
             self.data_masked_sqzd_)
    chi2 = float(np.dot(delta, self.inv_cov_masked_sqzd_ @ delta))
    if chi2 < 0.0:
        log.spdlog_critical("{}: chi2 = {} (invalid)", fname, chi2); raise SystemExit(1)
    log.spdlog_debug("{}: {}", fname, errends)
    return chi2


IPCluster.get_chi2 = IPCluster_get_chi2


# Scatter a squeezed vector back to the full layout (zeros off-mask).
def IPCluster_expand_theory_data_vector_from_sqzd(self: IPCluster, input_: np.ndarray) -> np.ndarray:
    """Put a squeezed vector back in the full layout, zeros at the masked entries.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::IPCluster::expand_theory_data_vector_from_sqzd
    (3ab49b0)

    Parameters: self, the IPCluster singleton; input_ (C's `input`, a Python built-in's name), the squeezed vector
        (length ndata_sqzd_).
    Returns: the full-layout vector.
    """  # noqa: E501 (the Translates line names the member in one piece)
    # (C lines 1995-2010)
    fname = "IPCluster::expand_theory_data_vector_from_sqzd"
    if self.ndata_sqzd_ != int(input_.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, input_.size, self.ndata_sqzd_); raise SystemExit(1)
    result = np.zeros(self.ndata_)
    for i in range(self.ndata_):
        if 1 == self.mask_[i]:
            result[i] = input_[self.index_sqzd_[i]]
    return result


IPCluster.expand_theory_data_vector_from_sqzd = IPCluster_expand_theory_data_vector_from_sqzd


# Compact a full-layout vector to its unmasked entries.
def IPCluster_sqzd_theory_data_vector(self: IPCluster, input_: np.ndarray) -> np.ndarray:
    """Keep the unmasked entries of a full-layout vector, in the squeezed order.

    Translates: cosmolike/generic_interface_cluster.cpp#cosmolike_interface::IPCluster::sqzd_theory_data_vector
    (3ab49b0)

    Parameters: self, the IPCluster singleton; input_ (C's `input`), the full-layout vector (length ndata_).
    Returns: the squeezed vector (length ndata_sqzd_).
    """
    # (C lines 2014-2029)
    fname = "IPCluster::sqzd_theory_data_vector"
    if self.ndata_ != int(input_.size):
        log.spdlog_critical(errorsz1d, fname, erriiwz, input_.size, self.ndata_); raise SystemExit(1)
    result = np.zeros(self.ndata_sqzd_)
    for i in range(self.ndata_):
        if 1 == self.mask_[i]:
            result[self.index_sqzd_[i]] = input_[i]
    return result


IPCluster.sqzd_theory_data_vector = IPCluster_sqzd_theory_data_vector

# }  // namespace cosmolike_interface (C line 2031)
