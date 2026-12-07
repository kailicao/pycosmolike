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
linalg : The inverse covariance's masks and fill.

Notes
-----
Copied from the legacy translation's kernels in their operations, so that the classes no longer reach into the
legacy modules for their numerics; the decorators and the fused multiply-add are `kernels/_accel.py`'s (the legacy
`accel.py`'s options), and only the complex functions that follow CPython's and NumPy's code are still imported from
the legacy `accel.py` (`_accel.py` says why). The plain loops and the allocators are still the legacy ones.

"""

from pycosmolike.kernels import background, fftlog, legendre, limber, linalg, nonlimber, splines, tracers

__all__ = ["background", "fftlog", "legendre", "limber", "linalg", "nonlimber", "splines", "tracers"]
