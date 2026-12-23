"""FAST-PT's tensor transform (cfastpt.c's J_abJ1J2Jk) between its FFTs, and the reads of its table at the Limber
nodes: the loops of the TATT alignments that every new cosmology runs.

Each kernel does the operations of the translation's plain loop in its order, without state, so that the results are
the same to the last bit; the FFTs stay the translation's.

"""
import math

import numpy as np

from pycosmolike.kernels import _accel


@_accel.njit
def _biased_nb(f_unbias, x_full, nu, out):
    """out[i] = f_unbias[i]/x_full[i]^nu, the input of a term's forward FFT, with its power-law bias."""
    for i in range(out.shape[0]):
        out[i] = f_unbias[i]/math.pow(x_full[i], nu)


@_accel.njit
def _taper_nb(window, spectrum):
    """The window on the high frequencies of a forward FFT: window[i] multiplies the i-th from the end, in place."""
    last = spectrum.shape[0]-1
    for i in range(window.shape[0]):
        spectrum[last-i] *= window[i]


@_accel.njit
def _mode_input_nb(spectrum, gamma_ratios, N, out):
    """A convolution's input over the frequencies -N/2 to N/2, out[0..N]: the spectrum over N times the Gamma ratios
    at the frequencies >= 0, and their conjugates below."""
    half = N//2
    for i in range(half+1):
        out[i+half] = spectrum[i]*(1.0/float(N))*gamma_ratios[i]
    for i in range(half):
        out[i] = np.conj(out[N-i])


@_accel.njit
def _multiply_nb(a, b):
    """a *= b, element by element."""
    for i in range(a.shape[0]):
        a[i] *= b[i]


@_accel.njit
def _mode_output_nb(convolved, gamma_ratios, N, size, out):
    """The last FFT's input: the convolution's upper half, over the FFT's `size`, times the conjugate Gamma ratios;
    its first mode is made real."""
    for i in range(size):
        convolved[i] *= 1.0/float(size)
    convolved[N] = complex(convolved[N].real, 0.0)
    for i in range(N+1):
        out[i] = convolved[i+N]*np.conj(gamma_ratios[i])


@_accel.njit
def _table_rows_nb(npts, f_K, ell, table, lnk_min, lnk_max, step, out):
    """The table's rows [row][N] at the Limber wavenumbers k = (l + 1/2)/f_K of each lens bin's nodes, linear in
    ln k and zero outside [lnk_min, lnk_max]; in the last cell, the last sample but one, as the C reads it.

    Parameters: npts [nlens], each bin's nodes; f_K [nlens][>=npts]; ell [nell]; table; lnk_min, lnk_max, step, its
        range and step in ln k; out [row][nlens][nell][>=npts], written where the wavenumber is in range.
    Returns: nothing.
    """
    size = table.shape[1]
    for zl in range(npts.shape[0]):
        for i in range(ell.shape[0]):
            for p in range(npts[zl]):
                lnk = math.log((ell[i]+0.5)/f_K[zl, p])
                if not (lnk >= lnk_min and lnk <= lnk_max):
                    continue
                r = (lnk-lnk_min)/step
                b = int(math.floor(r))
                last = b+1 >= size
                dr = 0.0 if last else r-b
                index = size-2 if last else b
                for row in range(table.shape[0]):
                    out[row, zl, i, p] = dr*(table[row, index+1]-table[row, index])+table[row, index]
