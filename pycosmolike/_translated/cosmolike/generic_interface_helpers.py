"""The interface's general helpers, from `generic_interface.hpp` and `generic_interface.cpp`.

`ScopedSerialAlgebra` (one OpenMP thread for the scope of a dense factorization), `RandomNumber` (the nonces that
mark a changed input, so that the caches keyed on them are rebuilt), `almost_equal` (a comparison within a number of
units in the last place), and `set_blas_single_threaded` (one thread for the linked OpenBLAS).
`_translated/cosmolike/generic_interface.py` imports them under the same names. They are kept in a module of their
own so that the classes can import them without loading the interface.
"""
import ctypes
import math
import random
import sys

from pycosmolike._translated.lib import omp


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


# set_blas_single_threaded's (header lines 746-753): Ask the linked OpenBLAS for one thread.
# Explicit CosmoLike OpenMP loops own parallelism; this setting is not restored after inversion. A pthreads OpenBLAS
# keeps the limit; an OpenMP OpenBLAS resizes its team from omp_get_max_threads() at its next call
# (generic_interface.cpp), which is why the dense-algebra call sites also hold a ScopedSerialAlgebra guard for the
# factorizations themselves. Has no effect when the linked BLAS does not export the OpenBLAS API.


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
