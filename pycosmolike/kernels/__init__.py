"""The package's numerics: array-in, array-out Numba functions with no state, which the classes call.

Modules
-------
splines : Linear interpolation, uniform cubic-spline coefficients, the lane-ordered sum.
background : The cosmology's interpolators (chi, a(chi), D and f, P(k, a)), the growth rate, the Limber nodes.
tracers : The tracers' windows, n(z), lensing efficiencies, alignment amplitudes, and bias.
limber : The Limber integrals at the quadrature nodes, the RSD kernel, and the tables' fills.
nonlimber : The non-Limber engines' radial kernels and sums.
legendre : The real-space operators and the Legendre sums.
fftlog : FFTLog's two phases (the non-Limber engines' transforms).
fastpt : FAST-PT's tensor transform between its FFTs, and its table's reads (the TATT alignments).
linalg : The inverse covariance's masks and fill.
tables : The tables' reader (the fields of a text table).
halo : The halo model (mass function, bias, concentration, NFW profile) and the halo-model covariance's terms.
covariance : The covariance's spectra, windows, Gaussian terms, operators, non-Limber and FFTLog steps, and assembly.

Notes
-----
The package's compiled numerics, all of them: the classes and the translation's code in `pycosmolike/_translated/`
import them from here. The decorators and the fused multiply-add are `kernels/_accel.py`'s, and the complex functions
that follow CPython's and NumPy's code are `kernels/_complex.py`'s (`_accel.py` says why they are apart); the number of
threads is set in `support/accel.py`. The allocators are the translation's.

"""

from pycosmolike.kernels import (background, covariance, fastpt, fftlog, halo, legendre, limber, linalg, nonlimber,
                                 splines, tables, tracers)

__all__ = ["background", "covariance", "fastpt", "fftlog", "halo", "legendre", "limber", "linalg", "nonlimber",
           "splines", "tables", "tracers"]
