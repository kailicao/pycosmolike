"""The planar tree-level averages of perturbation theory that the halo-model trispectrum needs: the mean linear power
at the internal momentum <P_s>, and the tree bispectrum <B_tree> and trispectrum <T_tree> of the covariance
configuration (k,-k,q,-q), averaged over the angle between k and q.

Translates cosmolike/covariances/perturbation_cov.c and its header perturbation_cov.h (cocoa-cosmolike-core,
3ab49b0). The header declares only tree_averages_cov (with C linkage); its contract (header lines 8-32) is in the
docstring. The SIMDe vectors (v2d, two doubles) go through `simde.py` by the C names; the OpenMP pragma is a
comment, and the loop runs in order. C's pointer tables (`const double* const* k`, `double* const* average`) are
2D arrays or lists of rows.
"""


import numpy as np



# SIMD (single instruction, multiple data) applies one operation to two
# doubles at once. The two positions, called lanes, hold independent (K,Q)
# pairs, each with its own complete angle sum; no instruction combines
# numbers from different pairs. v2d stores the two doubles, lane 0 and
# lane 1. SIMDe is a header-only portability library: each simde_mm_* call
# compiles to the matching native instruction (SSE2/FMA on x86, NEON on
# ARM processors such as Apple Silicon), or to plain C where none exists.
#
# A fused multiply-add (FMA) evaluates a*b+c with one rounding when
# supported directly by the processor. This differs from rounding a*b
# first and then adding c; the calls below retain the chosen operations.
# fmadd (a*b+c) and fnmadd (c-a*b) are single-rounding instructions on
# ARM64 NEON and on x86 with FMA enabled. fmsub (a*b-c) is one fused
# instruction only on x86 with FMA: elsewhere SIMDe writes it as a
# multiply followed by a subtraction, and clang on ARM64 (Apple Silicon)
# rounds the two separately.
# Unaligned loads/stores accept addresses that are not multiples of 16
# bytes. They still require two valid adjacent doubles in the array.
# typedef simde__m128d v2d (C line 27): an alias of a 2-element array, for hints.
v2d = np.ndarray


def tree_averages_cov(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("tree_averages_cov: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/perturbation_cov.py, tree_averages_cov)")


