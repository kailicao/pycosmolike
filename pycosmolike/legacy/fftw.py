"""FFTW 3 as CosmoLike calls it: one-dimensional complex, real-to-complex (r2c), and complex-to-real (c2r) plans, their
execution on the planned arrays or on new ones, and their destruction.

Stands for FFTW's C interface, by its C names (README, Conventions: Outside libraries). A plan records its length n
(from n, not from the arrays, since plans are made on views), its kind, its sign, and the arrays it was planned on;
`fftw_execute` runs it on those, `fftw_execute_dft`, `fftw_execute_dft_r2c`, and `fftw_execute_dft_c2r` on new ones,
writing the output in place. An `fftw_complex` array is either complex128 (where <complex.h> comes first, so FFTW's
fftw_complex is C99's double complex) or float64 with a last axis of 2, [mode, 0] the real part (the arrays of
basics.malloc2d_fftwc); both are accepted, as input and output. An array longer than the transform (a view to the
end of a block) is used for its first n (or n/2+1) elements.

The transforms are NumPy's (pocketfft), unnormalized as FFTW's are: forward sum_j x_j e^(-2 pi i jk/n), backward
with e^(+2 pi i jk/n) (numpy.fft.ifft and irfft with norm="forward", which leaves the backward transforms
unscaled); irfft, as FFTW's c2r, ignores the imaginary parts of the zero and, for even n, the Nyquist modes. Not
bitwise: pocketfft and FFTW's codelets round differently, agreeing to a few units in the last place times log n.
FFTW's c2r may overwrite its input (FFTW_DESTROY_INPUT, its default); here the input is left as it was, so a C
caller that reads it afterwards would see other values. Planning with FFTW_ESTIMATE does not touch the arrays, as
here.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import accel


FFTW_FORWARD = -1
FFTW_BACKWARD = 1
FFTW_MEASURE = 0
FFTW_DESTROY_INPUT = 1
FFTW_UNALIGNED = 1 << 1
FFTW_PRESERVE_INPUT = 1 << 4
FFTW_PATIENT = 1 << 5
FFTW_ESTIMATE = 1 << 6


class fftw_plan:
    """A plan: the transform's kind ("dft", "r2c", or "c2r"), its length n, its sign (for "dft"), its flags, and the
    arrays it was planned on (in and out)."""

    def __init__(self, kind: str, n: int, in_: np.ndarray, out: np.ndarray, sign: int, flags: int) -> None:
        self.kind = kind
        self.n = n
        self.in_ = in_
        self.out = out
        self.sign = sign
        self.flags = flags


def _read_complex(a: np.ndarray, m: int) -> np.ndarray:
    """The first m complex values of an fftw_complex array (complex128, or float64 with a last axis of 2), copied."""
    if np.iscomplexobj(a): return np.array(a[:m], dtype=np.complex128)
    return a[:m, 0] + 1j * a[:m, 1]


def _write_complex(a: np.ndarray, values: np.ndarray) -> None:
    """Write complex values into the first len(values) entries of an fftw_complex array, in place."""
    m = len(values)
    if np.iscomplexobj(a):
        a[:m] = values
    else:
        a[:m, 0] = values.real
        a[:m, 1] = values.imag


def fftw_plan_dft_1d(n: int, in_: np.ndarray, out: np.ndarray, sign: int, flags: int) -> fftw_plan:
    """A plan for the complex DFT of length n from in_ to out.

    sign: FFTW_FORWARD (-1) or FFTW_BACKWARD (+1); flags: the planner flags (FFTW_ESTIMATE). Returns the plan.
    """
    return fftw_plan("dft", n, in_, out, sign, flags)


def fftw_plan_dft_r2c_1d(n: int, in_: np.ndarray, out: np.ndarray, flags: int) -> fftw_plan:
    """A plan for the real-to-complex DFT of length n: n doubles in in_ to n/2+1 complex values in out. Returns the
    plan."""
    return fftw_plan("r2c", n, in_, out, FFTW_FORWARD, flags)


def fftw_plan_dft_c2r_1d(n: int, in_: np.ndarray, out: np.ndarray, flags: int) -> fftw_plan:
    """A plan for the complex-to-real DFT of length n (unnormalized): n/2+1 complex values in in_ to n doubles in out.
    Returns the plan."""
    return fftw_plan("c2r", n, in_, out, FFTW_BACKWARD, flags)


def fftw_execute_dft(p: fftw_plan, in_: np.ndarray, out: np.ndarray) -> None:
    """Run a complex plan on new arrays: out = the unnormalized DFT of in_ with the plan's sign, in place."""
    n = p.n
    x = _read_complex(in_, n)
    if p.sign == FFTW_FORWARD: y = np.fft.fft(x, n)
    else: y = np.fft.ifft(x, n, norm="forward")
    _write_complex(out, y)


def fftw_execute_dft_r2c(p: fftw_plan, in_: np.ndarray, out: np.ndarray) -> None:
    """Run a real-to-complex plan on new arrays: out[k] = sum_j in_[j] e^(-2 pi i jk/n), k = 0 to n/2, in place."""
    n = p.n
    x = np.array(in_[:n], dtype=np.float64)
    _write_complex(out, np.fft.rfft(x, n))


def fftw_execute_dft_c2r(p: fftw_plan, in_: np.ndarray, out: np.ndarray) -> None:
    """Run a complex-to-real plan on new arrays: out[j] = sum over the Hermitian spectrum of in_ (n/2+1 values) of
    in_[k] e^(+2 pi i jk/n), unnormalized, in place."""
    n = p.n
    x = _read_complex(in_, n // 2 + 1)
    out[:n] = np.fft.irfft(x, n, norm="forward")


def fftw_execute_dft_r2c_rows(p: fftw_plan, in_rows: np.ndarray, out_rows: np.ndarray) -> None:
    """Not in FFTW: fftw_execute_dft_r2c on each row of in_rows (at least n columns) into the same row of out_rows
    (complex128, at least n/2+1 columns), in one call of NumPy's real FFT along the last axis. Each row's values are
    those of a call of fftw_execute_dft_r2c on that row (NumPy's pocketfft transforms the rows of a batch as it
    transforms a single row; checked bit for bit on the transform sizes of the FFTLog)."""
    n = p.n
    out_rows[:, :n // 2 + 1] = np.fft.rfft(np.array(in_rows[:, :n], dtype=np.float64), n, axis=-1)


def fftw_execute_dft_c2r_rows(p: fftw_plan, in_rows: np.ndarray, out_rows: np.ndarray) -> None:
    """Not in FFTW: fftw_execute_dft_c2r on each row of in_rows (complex128, at least n/2+1 columns) into the same row
    of out_rows (at least n columns), in one call of NumPy's inverse real FFT along the last axis. Each row's values
    are those of a call of fftw_execute_dft_c2r on that row (NumPy's pocketfft transforms the rows of a batch as it
    transforms a single row; checked bit for bit on the transform sizes of the FFTLog). With more than one thread
    (accel.threads(), on the Numba path), a batch of C2R_ROWS_THREADS_MIN elements or more is transformed in
    contiguous chunks of rows, one per thread, with the same values (tests/test_kernels.py)."""
    n = p.n
    rows = in_rows.shape[0]
    parts = min(accel.threads(), rows) if accel.USE_NUMBA and rows * n >= C2R_ROWS_THREADS_MIN else 1
    if parts <= 1:
        out_rows[:, :n] = np.fft.irfft(in_rows[:, :n // 2 + 1], n, norm="forward", axis=-1)
        return
    edges = [rows * k // parts for k in range(parts + 1)]

    def chunk(k: int) -> None:
        out_rows[edges[k]:edges[k + 1], :n] = np.fft.irfft(in_rows[edges[k]:edges[k + 1], :n // 2 + 1], n,
                                                           norm="forward", axis=-1)
    list(_c2r_rows_pool(parts).map(chunk, range(parts)))


C2R_ROWS_THREADS_MIN = 1 << 16  # elements (rows times n) from which a batch is transformed in threads
_c2r_rows_pool_kept = None  # (process id, threads, the pool)


def _c2r_rows_pool(threads: int) -> ThreadPoolExecutor:
    """The thread pool of fftw_execute_dft_c2r_rows, made at the first use and again when the number of threads
    changes or in a forked process (a pool's threads do not follow a fork)."""
    global _c2r_rows_pool_kept
    kept = _c2r_rows_pool_kept
    if kept is None or kept[0] != os.getpid() or kept[1] != threads:
        if kept is not None and kept[0] == os.getpid():
            kept[2].shutdown(wait=True)
        kept = _c2r_rows_pool_kept = (os.getpid(), threads, ThreadPoolExecutor(threads))
    return kept[2]


def fftw_execute(p: fftw_plan) -> None:
    """Run a plan on the arrays it was planned on."""
    if p.kind == "dft": fftw_execute_dft(p, p.in_, p.out)
    elif p.kind == "r2c": fftw_execute_dft_r2c(p, p.in_, p.out)
    else: fftw_execute_dft_c2r(p, p.in_, p.out)


def fftw_destroy_plan(p: fftw_plan | None) -> None:
    """Destroy a plan: nothing in Python."""
    return None
