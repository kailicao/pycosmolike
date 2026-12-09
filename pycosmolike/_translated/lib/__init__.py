"""The stand-ins for the C libraries CosmoLike calls (GSL, FFTW, OpenMP, SIMD intrinsics, spdlog), with the same
calls, so that each line of the code reads beside its C. The plain loops' complex arithmetic, where Numba's differs,
is in `pycosmolike/kernels/_complex.py`."""
