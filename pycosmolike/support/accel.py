"""Helpers for the code that calls the kernels: the row pointers as arrays, and the number of threads.

Not a translation of a C file. The kernels, each named `_<function>_nb` after the Python function whose loop it
computes, and the decorators they are compiled with are in `pycosmolike/kernels/` (`kernels/_accel.py` says why
Numba: no fastmath, so that a kernel keeps the C's operations in their order and IEEE rounding, and an exact fused
multiply-add), from which the translation's modules import them. Numba is required, so the kernels always run;
each keeps the operations of the translation's plain loop, its reference, bit for bit.

Parallel kernels (njit_parallel, prange) split a loop over independent items (rows, pairs, blocks) among threads:
each item is computed serially, in the plain loop's order, by one thread and written only to its own entries, and
no floating-point sum crosses threads, so the result is bit for bit the serial one on any number of threads. The
number of threads is a run-time setting: PYCOSMOLIKE_THREADS in the environment, or set_threads(n); by default
DEFAULT_THREADS (at most the processor count).
"""
import os

import numba


def rows_2d(rows, nrow: int, ncol: int):
    """A [nrow][ncol] array for a kernel from the translation's row pointers: a 2D array as it is (its first nrow
    rows and ncol columns), or a list of 1D views (a `double**`, often tails of one flat buffer, as pointer
    arithmetic is translated) as a strided view when the rows are evenly spaced in one buffer, else as a copy.
    The values are those the plain loop reads; nothing is written through the result."""
    import numpy as np
    if isinstance(rows, np.ndarray) and rows.ndim == 2:
        return rows[:nrow, :ncol]
    first = np.asarray(rows[0])
    if nrow > 1 and all(isinstance(r, np.ndarray) and r.base is not None for r in rows[:nrow]):
        step = rows[1].__array_interface__["data"][0] - first.__array_interface__["data"][0]
        addresses = [r.__array_interface__["data"][0] for r in rows[:nrow]]
        if (step > 0 and all(addresses[i] == addresses[0] + i*step for i in range(nrow))
                and all(r.strides == first.strides for r in rows[:nrow])
                and rows[nrow-1].size >= ncol):
            return np.lib.stride_tricks.as_strided(first, shape=(nrow, ncol), strides=(step, first.strides[0]),
                                                   writeable=False)
    return np.array([np.asarray(r)[:ncol] for r in rows[:nrow]])


DEFAULT_THREADS = 4  # the default number of threads, from the timings (docs/speed.md)


def set_threads(n: int) -> None:
    """Set the number of threads of the parallel kernels (at most Numba's NUMBA_NUM_THREADS, by default the
    processor count)."""
    numba.set_num_threads(max(1, min(int(n), numba.config.NUMBA_NUM_THREADS)))


def threads() -> int:
    """The number of threads of the parallel kernels. A kernel that needs work arrays splits its
    items into this many contiguous chunks (its prange loop is over the chunks), each chunk allocating its arrays
    once: Numba's thread index inside a kernel would stop the kernel from being cached."""
    return numba.get_num_threads()


set_threads(int(os.environ.get("PYCOSMOLIKE_THREADS", DEFAULT_THREADS)))
