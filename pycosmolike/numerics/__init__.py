"""The stand-ins for the C libraries CosmoLike calls (GSL, FFTW, OpenMP, SIMD intrinsics, spdlog), with the same
calls, so that each line of the code still reads beside its C, and the plain loops' arithmetic where Numba's differs
(accel.py)."""
