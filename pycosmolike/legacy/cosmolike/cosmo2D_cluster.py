"""The cluster part of the DES 4x2pt + N analysis, on the design of cosmo2D: the Limber angular spectra of cluster
lensing (cs), cluster clustering (cc), and cluster-galaxy clustering (cg); from them the full-sky, angular-bin-averaged
real-space functions gamma_t of clusters, w_cc, and w_cg (the last two optionally beyond Limber, with redshift-space
distortions at low l); and the expected cluster number counts.

Translates cosmolike/cosmo2D_cluster.h and cosmolike/cosmo2D_cluster.c (cocoa-cosmolike-core 3ab49b0). The header
holds the declarations of the public functions and the comment that is their contract (below, as comments); no macros,
structs, or inline code. The OpenMP pragmas are comments, and the loops run in order; GSL goes through `gsl.py`, SIMDe's
intrinsics through `simde.py` (a v4d a 4-element array, a v2d a 2-element array), and CosmoLike's logging through
`log.py`, by the C names.
"""
from typing import Callable
import math
import numpy as np
from pycosmolike.legacy import gsl, log, simde
from pycosmolike.legacy.cosmolike import (
    basics,
    bias,
    cosmo2D,
    cosmo3D,
    halo_cluster,
    IA,
    radial_weights,
    radial_weights_cluster,
    redshift_spline,
    redshift_spline_cluster,
    structs,
    structs_cluster,
)


# ============================================================================
# cosmo2D_cluster.h (header lines 1-34): the contract.
# ============================================================================
#
# [SECTION] CLUSTER ANGULAR STATISTICS (the cosmo2D.c design)
#
# Naming: c = clusters, s = shear (sources), g = galaxy positions (lenses).
# Index names: nt = theta bin, nl = richness bin, ni = cluster redshift bin,
# ns = source bin, ng = lens bin. Units: chi in c/H0, k in (c/H0)^-1.
#
# Limber: k = (l + 1/2)/f_K(chi), batched over every pair and multipole in
# one work function per statistic (the C_gs_tomo_limber_work design), with
# cosmo_nodes kept private to cosmo2D_cluster.c (no core export).
#
#   C_cs = int dchi/f_K^2 { [W_kappa_ns - W_IA_ns] (b_nl W_c + C_c W_mag,c)
#                           P_NL + W_kappa_ns W_c P1h_nl }
#   C_cc = int dchi/f_K^2 (b_nl1 W_c + C_c W_mag,c)(b_nl2 W_c + C_c W_mag,c)
#                           P_NL
#   C_cg = int dchi/f_K^2 (b_nl W_c + C_c W_mag,c)(b_g W_gal + b_mag W_mag)
#                           P_NL
# with W_c = W_cluster(a, ni, nl, H/H0), W_mag,c = W_mag_cluster(...),
# C_c = cluster.magnification (the sign convention of the magnification
# term follows cosmo2D.c's galaxy b_mag term), W_IA only when
# cluster.include_ia. Magnification kernels extend over the whole
# foreground (a up to 1), not only the cluster bin.
#
# Real space: full-sky, angular-bin-averaged Legendre sums with the same
# kernels as w_gammat_tomo (P_l^2, spin 2) and w_gg_tomo (P_l, spin 0),
# over the same theta binning (Ntable.Ntheta bins on Ntable.vt) and
# l < Ntable.LMAX.
#
# The header's declarations (header lines 36-88), with their comments, stand
# above the functions they declare: C_cs_tomo_limber_nointerp_ells,
# C_cc_tomo_limber_nointerp_ells, C_cg_tomo_limber_nointerp_ells (the Limber
# batches), C_cs_tomo_limber, C_cc_tomo_limber, C_cg_tomo_limber (the cached
# tables), w_gammat_cluster_tomo, w_cc_tomo, w_cg_tomo, and N_cluster_tomo.


# ============================================================================
# cosmo2D_cluster.c: ANGULAR STATISTICS AND NUMBER COUNTS OF GALAXY CLUSTERS
# (C lines 1-60)
# ============================================================================
#
# The cluster part of the DES 4x2pt + N analysis, written on the cosmo2D.c
# design. Model: DES Y6 methods paper, arXiv 2503.13631 (the equation
# numbers below are that paper's); the Y1 switches of structs_cluster.h
# recover arXiv 2008.10757. cosmo2D_cluster.h is the contract.
#
# What this file computes:
#
#   C_cs, C_cc, C_cg   Limber angular spectra (eq 10) of cluster lensing,
#                      cluster clustering and cluster-galaxy clustering
#   w_gammat_cluster_tomo, w_cc_tomo, w_cg_tomo
#                      full-sky, angular-bin-averaged real-space statistics
#                      (eqs 11 and 12); w_cc and w_cg optionally non-Limber
#                      with redshift-space distortions below LMAX_NOLIMBER
#   N_cluster_tomo     expected number counts (eq 16)
#
# ARCHITECTURE MAP (the same chain as cosmo2D.c):
#
#   w_*_tomo                      one cached real-space block per statistic
#     -> l = 1 .. LMIN_tab - 1:   C_xx_tomo_limber_batch_rows, the exact
#                                 Limber quadrature at every integer l
#     -> l = LMIN_tab .. LMAX-1:  C_xx_tomo_limber_table (exact quadrature
#                                 on a log-l grid, cubic spline onto a
#                                 denser log-l grid) read by
#                                 limber_fill_interp (cosmo2D.c, AVX2
#                                 gathers)
#     -> limber = 0 (w_cc, w_cg): C_cluster_nonlimber_core replaces the
#        multipoles below each row's freeze point (FFTLog of the radial
#        rows through cfftlog_ells_p1/p2 of cosmo2D.c, FKEM split)
#     -> Legendre sum against the bin-averaged kernels
#
#   C_xx_tomo_limber_batch_rows
#     -> create_cosmo_nodes_cluster  Gauss-Legendre nodes per cluster bin
#                                    in TWO panels: the bin's support and
#                                    its foreground (magnification)
#     -> C_xx_tomo_limber_work       weights per node, spectra per (node,
#                                    l), one vectorized sum per (row, l)
#
# Units (the library's): chi and f_K in c/H0, k in (c/H0)^-1, P(k) in
# (c/H0)^3, cluster number densities in (c/H0)^-3, survey area in deg^2.
#
# Determinism: every lazily built table is refilled outside parallel
# regions, every output number is one serial sum inside one thread, and no
# reduction crosses threads, so no result depends on OMP_NUM_THREADS.
#
# SIMD: the loops whose loads are not contiguous carry explicit SIMDe
# code (AVX2 on x86-64, NEON on arm64, from one source): the spline onto
# the dense l grid (limber_table_cluster_upsample), the P1h read at the
# Limber nodes (pcm_1h_richness_fill of halo_cluster.c) and the table
# read at every integer l (limber_fill_interp of cosmo2D.c). The first
# two perform the scalar operations in the scalar order on every
# element, so they match the scalar reference bitwise. Both optimized
# and debug builds use these vector paths. The Limber and Legendre sums
# read contiguous rows: they stay
# `omp simd` reductions over local restrict pointers, the cosmo2D.c
# rule.
# ============================================================================

# <complex.h> before every header that includes <fftw3.h> (basics.h,
# cosmo2D.h): fftw_complex is then the native complex type, as in
# cosmo2D.c, whose FFTLog functions the non-Limber spectra call
# The C's includes (C lines 62-89): complex.h, math.h, stdint.h, stdio.h, stdlib.h, string.h, GSL's integration,
# basics.h, bias.h, cosmo3D.h, cosmo2D.h, IA.h, radial_weights.h, redshift_spline.h, structs.h, structs_cluster.h,
# redshift_spline_cluster.h, radial_weights_cluster.h, halo_cluster.h, cosmo2D_cluster.h, and log.c's log.h.



# ============================================================================
# [SECTION] CONSTANTS AND SMALL HELPERS
# ============================================================================

# Lowest redshift of the foreground (magnification) panel. It is the floor
# the core puts under every line-of-sight integral that reaches the
# observer (amax_source and amax_lens in redshift_spline.c): it keeps
# a < 1, where the lensing kernels are defined.
# (C line 101)
CLUSTER_FOREGROUND_ZMIN = 0.001

# Capacity of every cache-key array of this file (each statistic uses
# fewer keys; see the CACHE KEYS section).
# (C line 105)
CLUSTER_NKEYS_MAX = 24


# ---------------------------------------------------------------------------
# The bits of a double as a uint64 cache key. Two keys are equal exactly
# when the two doubles are identical, so a switch stored as a double (the
# magnification coefficient C_c, the survey area) refills a table the
# moment it changes, even if no setter drew a new random key.
# ---------------------------------------------------------------------------
def double_bits_key(x: float) -> int:
    """The bits of a double as a uint64 cache key.

    Translates: cosmolike/cosmo2D_cluster.c#double_bits_key (3ab49b0)

    Parameters:
      x - the double

    Returns:
      its 64 bits read as an unsigned integer
    """
    # memcpy(&bits, &x, sizeof(bits)): the double's bytes reread as a uint64 (C lines 116-118).
    bits = int(np.float64(x).view(np.uint64))
    return bits


# ---------------------------------------------------------------------------
# 1 when any key differs from the key the table was built with (fdiff2,
# the core's comparison of uint64 cache keys), 0 otherwise.
# ---------------------------------------------------------------------------
def keys_changed(cache: np.ndarray, keys: np.ndarray, nkeys: int) -> int:
    """1 when any of the first nkeys keys differs from the cached key, 0 otherwise.

    Translates: cosmolike/cosmo2D_cluster.c#keys_changed (3ab49b0)

    Parameters:
      cache - keys the table was built with
      keys  - current keys
      nkeys - number of keys

    Returns:
      1 or 0
    """
    # The comparison, key by key (C lines 132-138).
    changed = 0
    for k in range(nkeys):
        if basics.fdiff2(cache[k], keys[k]):
            changed = 1
    return changed


# ---------------------------------------------------------------------------
# Record the keys a table was just built with.
# ---------------------------------------------------------------------------
def keys_stamp(cache: np.ndarray, keys: np.ndarray, nkeys: int) -> None:
    """Record the keys a table was just built with.

    Translates: cosmolike/cosmo2D_cluster.c#keys_stamp (3ab49b0)

    Parameters:
      cache - output: keys the table is now built with (written in place)
      keys  - current keys
      nkeys - number of keys

    Returns:
      nothing
    """
    # The copy (C lines 151-153).
    for k in range(nkeys):
        cache[k] = keys[k]


# ---------------------------------------------------------------------------
# Curved-sky (extended Limber) multipole prefactors (1812.05995 eqs
# 74-79), the formulas of cosmo2D.c. The Limber kernel is evaluated at
# k = (l + 1/2)/f_K, and each projected field carries the exact factor of
# its spin:
#
#   magnification  l (l+1)/(l+1/2)^2: the angular Laplacian eigenvalue
#                  l(l+1) over its flat-sky value (l+1/2)^2
#   shear          sqrt((l-1) l (l+1) (l+2))/(l+1/2)^2: two covariant
#                  derivatives of the lensing potential (spin 2); exactly
#                  0 at l = 1, where a spin-2 field has no multipole
#
# Both tend to 1 for l >> 1 (the flat-sky limit).
# ---------------------------------------------------------------------------
def ell_prefactor_magnification(l: float) -> float:
    """The magnification prefactor l (l+1)/(l+1/2)^2.

    Translates: cosmolike/cosmo2D_cluster.c#ell_prefactor_magnification (3ab49b0)

    Parameters:
      l - multipole

    Returns:
      the prefactor
    """
    # (C lines 173-174)
    ell = l + 0.5
    return l*(l + 1.0)/(ell*ell)


def ell_prefactor_shear(l: float) -> float:
    """The shear (spin-2) prefactor sqrt((l-1) l (l+1) (l+2))/(l+1/2)^2, 0 where the product is not positive.

    Translates: cosmolike/cosmo2D_cluster.c#ell_prefactor_shear (3ab49b0)

    Parameters:
      l - multipole

    Returns:
      the prefactor
    """
    # (C lines 180-186)
    ell = l + 0.5
    spin2_product = (l - 1.0)*l*(l + 1.0)*(l + 2.0)
    # the guard keeps sqrt away from a negative rounding of 0 at l = 1
    if spin2_product > 0.0:
        return math.sqrt(spin2_product)/(ell*ell)
    return 0.0


# ---------------------------------------------------------------------------
# Gauss-Legendre table shared by every quadrature of this file (both
# Limber panels and the counts). Ntable.high_def_integration selects the
# rule size. Even the smallest rule must resolve the erf edges of the
# selection kernels <phi_i|z> (width sigma_z ~ 0.006 (1+z)) on a cluster bin.
#
# Cache invalidation: rebuilt when Ntable.random changes.
# ---------------------------------------------------------------------------
_limber_gl_table_cluster_w = None
_limber_gl_table_cluster_cache_ntable = 0


def limber_gl_table_cluster() -> object:
    """The Gauss-Legendre table of every quadrature of this file, sized by Ntable.high_def_integration.

    Translates: cosmolike/cosmo2D_cluster.c#limber_gl_table_cluster (3ab49b0)

    Returns:
      the gsl_integration_glfixed_table (cached; rebuilt when Ntable.random changes)
    """
    global _limber_gl_table_cluster_w, _limber_gl_table_cluster_cache_ntable

    # (C lines 203-225)
    if (_limber_gl_table_cluster_w is None or
            basics.fdiff2(_limber_gl_table_cluster_cache_ntable, structs.Ntable.random)):
        hdi = abs(structs.Ntable.high_def_integration)

        # Levels 0-4 retain their original rules.
        nodes_per_panel = (1024 if (hdi <= 4) else
                           2048 if (hdi == 5) else
                           4096 if (hdi == 6) else 8192)
        if 0 == hdi:
            nodes_per_panel = 128
        elif 1 == hdi:
            nodes_per_panel = 256
        elif 2 == hdi:
            nodes_per_panel = 512

        if _limber_gl_table_cluster_w is not None:
            gsl.gsl_integration_glfixed_table_free(_limber_gl_table_cluster_w)
        _limber_gl_table_cluster_w = basics.malloc_gslint_glfixed(nodes_per_panel)
        _limber_gl_table_cluster_cache_ntable = structs.Ntable.random
    return _limber_gl_table_cluster_w



# ============================================================================
# [SECTION] SIMDe VECTORS AND FUSED MULTIPLY-ADDS (private copies of halo.c's)
# ============================================================================
#
# The explicit vector code of this file goes through SIMDe
# (simde/x86/avx2.h and fma.h): AVX2 on x86-64, NEON on arm64, from one
# source. basics.h supplies these types in both optimized and debug
# builds. Scalar calls handle individual points and incomplete vectors.
#
# A v4d holds four doubles side by side, its "lanes" 0, 1, 2, 3 (one AVX2
# register on x86-64, two NEON registers on arm64); a v2d holds two: one
# half of a v4d. Vector variables carry a v prefix.
#
# halo.c keeps its fused multiply-add helpers (nfw_fmadd4) static, so
# this file holds its own copy (as halo_cluster.c does). Both helpers are
# always inlined: on arm64 a v4d is a union of two NEON registers and a
# real call would pass it through memory.
# (C lines 248-249)
v4d = np.ndarray  # typedef simde__m256d v4d: 4 doubles
v2d = np.ndarray  # typedef simde__m128d v2d: 2 doubles, one half of a v4d


# ---------------------------------------------------------------------------
# limber_fmadd4: a*b + c on four lanes with one rounding.
#
# A fused multiply-add keeps the product a*b exact and rounds only the
# final sum; a separate multiply and add rounds twice, and the two results
# can differ in the last bit. The compiler fuses the scalar a*b + c of
# the reference loops, so a vector path must fuse the same products at
# the same places to stay bitwise equal to them.
#
# With native x86 FMA, simde_mm256_fmadd_pd is one AVX2 instruction.
# Without it (arm64) SIMDe writes that call as a multiply and then an
# add, two roundings, while the two-lane simde_mm_fmadd_pd is a real
# fused NEON instruction: the v4d is split into its two v2d halves (lanes
# 0,1 low, lanes 2,3 high), each half is fused, and the halves are joined
# again. Lane l of the result is a[l]*b[l] + c[l] either way.
# ---------------------------------------------------------------------------
def limber_fmadd4(va: v4d, vb: v4d, vc: v4d) -> v4d:
    """a*b + c on four lanes with one rounding.

    Translates: cosmolike/cosmo2D_cluster.c#limber_fmadd4 (3ab49b0)

    Parameters:
      va - a on four lanes
      vb - b on four lanes
      vc - c on four lanes

    Returns:
      a*b + c on each lane
    """
    # The build's branch (C lines 274-299): #ifdef SIMDE_X86_FMA_NATIVE.
    if simde.SIMDE_X86_FMA_NATIVE:
        # a*b + c on all four lanes, one fused instruction
        return simde.simde_mm256_fmadd_pd(va, vb, vc)
    else:
        # the low half of each input (castpd256_pd128 keeps the lower two
        # doubles; it moves no data)
        va_low = simde.simde_mm256_castpd256_pd128(va)  # a, lanes 0,1
        vb_low = simde.simde_mm256_castpd256_pd128(vb)  # b, lanes 0,1
        vc_low = simde.simde_mm256_castpd256_pd128(vc)  # c, lanes 0,1

        # the high half of each input (extractf128_pd(v, 1) takes the upper
        # two doubles)
        va_high = simde.simde_mm256_extractf128_pd(va, 1)  # a, lanes 2,3
        vb_high = simde.simde_mm256_extractf128_pd(vb, 1)  # b, lanes 2,3
        vc_high = simde.simde_mm256_extractf128_pd(vc, 1)  # c, lanes 2,3

        # a*b + c fused on lanes 0,1
        vlow = simde.simde_mm_fmadd_pd(va_low, vb_low, vc_low)

        # a*b + c fused on lanes 2,3
        vhigh = simde.simde_mm_fmadd_pd(va_high, vb_high, vc_high)

        # join the halves: set_m128d(high, low) puts vlow in lanes 0,1 and
        # vhigh in lanes 2,3
        return simde.simde_mm256_set_m128d(vhigh, vlow)


# ---------------------------------------------------------------------------
# limber_fmsub4: a*b - c on four lanes with one rounding, the vector form
# of the scalar a*b - c that the compiler fuses.
#
# Written as a*b + (-c) through limber_fmadd4: IEEE 754 defines x - y as
# x + (-y), so the two are the same double, signed zeros included. -c is
# exact: xor with -0.0 (only the sign bit set) flips the sign bit of each
# lane and touches nothing else. SIMDe's own simde_mm256_fmsub_pd is not
# used because without native x86 FMA it is a multiply and then a
# subtraction (two roundings), in its two-lane form as well.
# ---------------------------------------------------------------------------
def limber_fmsub4(va: v4d, vb: v4d, vc: v4d) -> v4d:
    """a*b - c on four lanes with one rounding, as a*b + (-c).

    Translates: cosmolike/cosmo2D_cluster.c#limber_fmsub4 (3ab49b0)

    Parameters:
      va - a on four lanes
      vb - b on four lanes
      vc - c on four lanes

    Returns:
      a*b - c on each lane
    """
    # -0.0 in all four lanes: the sign bit alone (C line 321)
    vsign_bit = simde.simde_mm256_set1_pd(-0.0)

    # -c on each lane (C line 324)
    vminus_c = simde.simde_mm256_xor_pd(vc, vsign_bit)

    # a*b + (-c), one rounding (C line 327)
    return limber_fmadd4(va, vb, vminus_c)


# ---------------------------------------------------------------------------
# limber_load_pairs4: the two neighbours row[j], row[j+1] of four lanes,
# each lane with its own index j, regrouped into a v4d of left values
# and a v4d of right values.
#
# An interpolation between two table nodes needs both, and they sit side
# by side in memory: one 16-byte load per lane fetches the pair. The four
# pairs are then regrouped (unpacklo takes the first double of each pair,
# unpackhi the second). The memory access of halo.c's nfw_read4.
# ---------------------------------------------------------------------------
def limber_load_pairs4(row: np.ndarray, index: np.ndarray, vleft: v4d, vright: v4d) -> None:
    """The pairs row[j], row[j+1] of four lanes (each its own j), regrouped into left and right values.

    Translates: cosmolike/cosmo2D_cluster.c#limber_load_pairs4 (3ab49b0)

    Parameters:
      row    - table row
      index  - [4] left index j of each lane (int32)
      vleft  - output: row[j] on each lane (written in place)
      vright - output: row[j+1] on each lane (written in place)

    Returns:
      nothing; vleft and vright are written in place
    """
    # the pair (row[j], row[j+1]) of each lane, one two-double load each
    # (loadu reads two consecutive doubles from memory into a v2d)
    # (C lines 350-353)
    vpair0 = simde.simde_mm_loadu_pd(row[index[0]:])  # lane 0's pair
    vpair1 = simde.simde_mm_loadu_pd(row[index[1]:])  # lane 1's pair
    vpair2 = simde.simde_mm_loadu_pd(row[index[2]:])  # lane 2's pair
    vpair3 = simde.simde_mm_loadu_pd(row[index[3]:])  # lane 3's pair

    # the left values row[j] of lanes 0,1 (C line 356)
    vleft_low = simde.simde_mm_unpacklo_pd(vpair0, vpair1)

    # the left values of lanes 2,3 (C line 359)
    vleft_high = simde.simde_mm_unpacklo_pd(vpair2, vpair3)

    # the right values row[j+1] of lanes 0,1 (C line 362)
    vright_low = simde.simde_mm_unpackhi_pd(vpair0, vpair1)

    # the right values of lanes 2,3 (C line 365)
    vright_high = simde.simde_mm_unpackhi_pd(vpair2, vpair3)

    # row[j] on all four lanes (set_m128d joins the halves, low first) (C line 368)
    vleft[:] = simde.simde_mm256_set_m128d(vleft_high, vleft_low)

    # row[j+1] on all four lanes (C line 371)
    vright[:] = simde.simde_mm256_set_m128d(vright_high, vright_low)



# ============================================================================
# [SECTION] QUADRATURE NODES (PRIVATE COPY OF cosmo2D.c's cosmo_nodes)
# ============================================================================
#
# The Limber integrals run over Gauss-Legendre nodes in the scale factor.
# Everything that depends on the node alone (a, weight, f_K, D, H/H0,
# dchi/da) is computed once per node and reused for every (row, l). This
# is cosmo2D.c's cosmo_nodes, copied here so the core exports nothing for
# clusters.
#
# Two panels per cluster bin ni, concatenated into one node list:
#
#   support    [amin_cluster(ni), amax_cluster(ni)]: where <phi_ni|z> is
#              nonzero; the density terms (b W_c, W_c) live here
#   foreground [amax_cluster(ni), a(z = CLUSTER_FOREGROUND_ZMIN)]: the
#              cluster magnification kernel W_mag,c extends over the whole
#              foreground, down to the observer, not only over the bin
#
# Nodes 0 .. nsupport-1 are the support panel, the rest the foreground.
# Each panel is a full Gauss-Legendre rule on its own interval, so the
# support panel (and every density term) is the same whether or not the
# foreground is present: switching magnification off drops the foreground
# panel without moving a single support node, so C_c -> 0 is a smooth
# limit (the lens-bin range of the core, amax_lens in redshift_spline.c,
# instead jumps when b_mag crosses 0). Without magnification the
# foreground carries no signal: the density kernels vanish there and every
# integrand has a cluster leg.

class cosmo_nodes:
    """The struct cosmo_nodes (C lines 404-408), this file's private copy of cosmo2D.c's, with nsupport added."""

    def __init__(self) -> None:
        self.npts: int = 0                   # number of nodes (support + foreground)
        self.nsupport: int = 0               # nodes 0 .. nsupport-1 lie on the cluster-bin support
        self.data: np.ndarray | None = None  # data[CN_*][p]: node quantities (malloc2d)


# The columns of cosmo_nodes.data (an unnamed enum, C lines 410-418).
CN_A = 0         # scale factor a
CN_WT = 1        # Gauss-Legendre weight of the node's panel
CN_FK = 2        # comoving distance chi(a) (= f_K, flat cosmology)
CN_GROWFAC = 3   # linear growth factor D(a)
CN_HOVERH0 = 4   # H(a)/H0
CN_DCHIDA = 5    # dchi/da (the Limber measure dchi/da / f_K^2)
CN_NPARAMS = 6   # number of columns


# ---------------------------------------------------------------------------
# Fill the nodes of one Gauss-Legendre panel [amin, amax] into cn, starting
# at node index offset. Single-threaded: it performs the first (lazy)
# initialization of the chi_all, growfac and hoverh0v2 tables.
# ---------------------------------------------------------------------------
def fill_cosmo_nodes_panel(cn: cosmo_nodes, offset: int, amin: float, amax: float, w: object) -> None:
    """Fill the nodes of one Gauss-Legendre panel [amin, amax] into cn, from node index offset.

    Translates: cosmolike/cosmo2D_cluster.c#fill_cosmo_nodes_panel (3ab49b0)

    Parameters:
      cn     - nodes being filled (its data written in place)
      offset - index of the panel's first node
      amin   - panel lower bound in a
      amax   - panel upper bound in a
      w      - Gauss-Legendre rule

    Returns:
      nothing
    """
    # (C line 434)
    nodes = int(w.n)

    # The nodes, and the cosmology at each (C lines 436-453).
    for q in range(nodes):
        p = offset + q

        _, cn.data[CN_A, p], cn.data[CN_WT, p] = gsl.gsl_integration_glfixed_point(amin,
                                                                                    amax,
                                                                                    q,
                                                                                    cn.data[CN_A, p],
                                                                                    cn.data[CN_WT, p],
                                                                                    w)

        a = cn.data[CN_A, p]
        cdca = cosmo3D.chi_all(a)

        cn.data[CN_FK, p] = cdca.chi
        cn.data[CN_GROWFAC, p] = cosmo3D.growfac(a)
        cn.data[CN_HOVERH0, p] = cosmo3D.hoverh0v2(a, cdca.dchida)
        cn.data[CN_DCHIDA, p] = cdca.dchida


# ---------------------------------------------------------------------------
# Nodes of cluster bin ni: the support panel, then (with_foreground = 1)
# the foreground panel. If the support already reaches the foreground floor
# the support is clipped there and the foreground panel is dropped.
#
# Returns: the nodes; the caller releases them (free_cosmo_nodes_cluster_all)
# ---------------------------------------------------------------------------
def create_cosmo_nodes_cluster(ni: int, with_foreground: int, w: object) -> cosmo_nodes:
    """The nodes of cluster bin ni: its support panel, then (with_foreground = 1) the foreground panel.

    Translates: cosmolike/cosmo2D_cluster.c#create_cosmo_nodes_cluster (3ab49b0)

    Parameters:
      ni              - cluster redshift bin
      with_foreground - 1: add the foreground panel
      w               - Gauss-Legendre rule per panel

    Returns:
      the nodes; the caller releases them (free_cosmo_nodes_cluster_all)
    """
    # (C line 470)
    a_foreground_max = 1.0/(1.0 + CLUSTER_FOREGROUND_ZMIN)

    # support of <phi_ni|z> in scale factor: far edge, near edge (C lines 473-474)
    a_far = redshift_spline_cluster.amin_cluster(ni)
    a_near = redshift_spline_cluster.amax_cluster(ni)

    # The clip at the foreground floor (C lines 476-480).
    use_foreground = with_foreground
    if a_near >= a_foreground_max:
        a_near = a_foreground_max
        use_foreground = 0

    # (C lines 482-486)
    if not (a_far > 0.0) or not (a_far < a_near):
        log.log_fatal("invalid support of cluster bin %d: a = [%e, %e]",
                      ni, a_far, a_near)
        raise SystemExit(1)

    # (C line 488)
    nodes_per_panel = int(w.n)

    # The struct (C lines 490-496).
    cn = cosmo_nodes()
    cn.nsupport = nodes_per_panel
    cn.npts = nodes_per_panel
    if 1 == use_foreground:
        cn.npts = 2*nodes_per_panel
    cn.data = basics.malloc2d(CN_NPARAMS, cn.npts)

    # The two panels (C lines 498-503).
    fill_cosmo_nodes_panel(cn, 0, a_far, a_near, w)

    if 1 == use_foreground:
        fill_cosmo_nodes_panel(cn, cn.nsupport, a_near, a_foreground_max, w)
    return cn


# ---------------------------------------------------------------------------
# Nodes of every cluster bin, cn_all[0 .. zdist_nbin-1].
#
# Returns: the largest node count over the bins (the padded size of every
# per-node array of the work functions)
# ---------------------------------------------------------------------------
def create_cosmo_nodes_cluster_all(cn_all: list, with_foreground: int) -> int:
    """The nodes of every cluster bin, written into cn_all.

    Translates: cosmolike/cosmo2D_cluster.c#create_cosmo_nodes_cluster_all (3ab49b0)

    Parameters:
      cn_all          - output [cluster.zdist_nbin] (a list, filled in place)
      with_foreground - 1: add the foreground (magnification) panel

    Returns:
      the largest node count over the bins (the padded size of every per-node array of the work functions)
    """
    # (C line 518)
    w = limber_gl_table_cluster()

    # (C lines 520-527)
    npts_max = 0
    for ni in range(structs_cluster.cluster.zdist_nbin):
        cn_all[ni] = create_cosmo_nodes_cluster(ni, with_foreground, w)
        if cn_all[ni].npts > npts_max:
            npts_max = cn_all[ni].npts
    return npts_max


def free_cosmo_nodes_cluster_all(cn_all: list) -> None:
    """Release the data block of every cluster bin's nodes.

    Translates: cosmolike/cosmo2D_cluster.c#free_cosmo_nodes_cluster_all (3ab49b0)

    Parameters:
      cn_all - nodes per cluster bin [cluster.zdist_nbin]

    Returns:
      nothing
    """
    # (C lines 533-535)
    for ni in range(structs_cluster.cluster.zdist_nbin):
        # free(cn_all[ni].data): nothing in Python
        cn_all[ni].data = None



# ============================================================================
# [SECTION] CACHE KEYS
# ============================================================================
#
# A table stores the keys it was built with and refills when any differs
# (the core's two-tier pattern: Ntable.random reallocates, the physics keys
# refill). Each statistic keys on exactly what its integrand reads.

# ---------------------------------------------------------------------------
# Keys every cluster statistic shares: cluster model, selection kernels,
# MOR, pair lists, and the switches themselves (the include_HOD_GX pattern
# of cosmo2D.c: a switch flipped without a key bump still refills).
#
# Selection bias: the Y1 model sits inside the bias mass integral
# (halo_cluster.c), so its parameters change the spectra; the Y6 model acts
# on the data vector only (the interface), and keying on it would refill
# every cluster table at every MCMC step for nothing.
#
# Returns: the new number of keys (the position count stays fixed)
# ---------------------------------------------------------------------------
def append_cluster_keys(keys: np.ndarray, nkeys: int) -> int:
    """Append the keys every cluster statistic shares.

    Translates: cosmolike/cosmo2D_cluster.c#append_cluster_keys (3ab49b0)

    Parameters:
      keys  - key array (CLUSTER_NKEYS_MAX, np.uint64), written in place
      nkeys - keys already written

    Returns:
      the new number of keys (the position count stays fixed)
    """
    # (C lines 565-579)
    keys[nkeys] = structs_cluster.cluster.random_model
    nkeys += 1
    keys[nkeys] = structs_cluster.cluster.random_zdist
    nkeys += 1
    keys[nkeys] = structs_cluster.cluster.random_mor
    nkeys += 1
    keys[nkeys] = structs_cluster.cluster.random_pairs
    nkeys += 1
    keys[nkeys] = int(structs_cluster.cluster.selection_model)  # (uint64_t) cast
    nkeys += 1
    if structs_cluster.CLUSTER_SELECTION_Y1 == structs_cluster.cluster.selection_model:
        keys[nkeys] = structs_cluster.cluster.random_selection
        nkeys += 1
    else:
        keys[nkeys] = 0
        nkeys += 1
    keys[nkeys] = int(structs_cluster.cluster.kernel_mode)  # (uint64_t) cast
    nkeys += 1
    keys[nkeys] = int(structs_cluster.cluster.include_ia)  # (uint64_t) cast
    nkeys += 1
    keys[nkeys] = double_bits_key(structs_cluster.cluster.magnification)
    nkeys += 1
    return nkeys


# cluster lensing: cosmology, source n(z) and its photo-z shifts, NLA
# amplitudes, plus the cluster keys
def cluster_keys_cs(keys: np.ndarray) -> int:
    """The cache keys of cluster lensing.

    Translates: cosmolike/cosmo2D_cluster.c#cluster_keys_cs (3ab49b0)

    Parameters:
      keys - key array (CLUSTER_NKEYS_MAX, np.uint64), written in place

    Returns:
      the number of keys
    """
    # (C lines 587-593)
    nkeys = 0
    keys[nkeys] = structs.Ntable.random
    nkeys += 1
    keys[nkeys] = structs.cosmology.random
    nkeys += 1
    keys[nkeys] = structs.nuisance.random_photoz_shear
    nkeys += 1
    keys[nkeys] = structs.nuisance.random_ia
    nkeys += 1
    keys[nkeys] = structs.redshift.random_shear
    nkeys += 1
    return append_cluster_keys(keys, nkeys)


# cluster clustering: cosmology plus the cluster keys
def cluster_keys_cc(keys: np.ndarray) -> int:
    """The cache keys of cluster clustering.

    Translates: cosmolike/cosmo2D_cluster.c#cluster_keys_cc (3ab49b0)

    Parameters:
      keys - key array (CLUSTER_NKEYS_MAX, np.uint64), written in place

    Returns:
      the number of keys
    """
    # (C lines 600-603)
    nkeys = 0
    keys[nkeys] = structs.Ntable.random
    nkeys += 1
    keys[nkeys] = structs.cosmology.random
    nkeys += 1
    return append_cluster_keys(keys, nkeys)


# cluster-galaxy clustering: cosmology, lens n(z) and its photo-z
# parameters, galaxy bias and magnification, plus the cluster keys
def cluster_keys_cg(keys: np.ndarray) -> int:
    """The cache keys of cluster-galaxy clustering.

    Translates: cosmolike/cosmo2D_cluster.c#cluster_keys_cg (3ab49b0)

    Parameters:
      keys - key array (CLUSTER_NKEYS_MAX, np.uint64), written in place

    Returns:
      the number of keys
    """
    # (C lines 611-617)
    nkeys = 0
    keys[nkeys] = structs.Ntable.random
    nkeys += 1
    keys[nkeys] = structs.cosmology.random
    nkeys += 1
    keys[nkeys] = structs.nuisance.random_photoz_clustering
    nkeys += 1
    keys[nkeys] = structs.nuisance.random_galaxy_bias
    nkeys += 1
    keys[nkeys] = structs.redshift.random_clustering
    nkeys += 1
    return append_cluster_keys(keys, nkeys)



# ============================================================================
# [SECTION] CACHED LOG-ELL TABLES (shared by the three statistics)
# ============================================================================
#
# One table per statistic: rows = the statistic's block (e.g. cs: (pair,
# richness)), columns = log-spaced multipoles over [LMIN_tab, LMAX + 1]
# (the range of cosmo2D.c). Two uniform grids in ln l share those ends:
#
#   exact grid  the Limber quadrature runs here:
#                 C_cs        Ntable.N_ell[NODES_COARSE] nodes (pattern P1b, as
#                             cosmo2D.c's C_gs: smooth in ln l with one
#                             broad lensing kernel; the 1-halo/2-halo
#                             transition spans about an e-fold in l)
#                 C_cc, C_cg  Ntable.N_ell[NODES_DENSE] nodes (two narrow density kernels
#                             leave BAO wiggles in l: the node count of
#                             cosmo2D.c's exact C_gg)
#   dense grid  CLUSTER_ELL_REFINEMENT (N_ell - 1) + 1 nodes, filled by the
#               house natural cubic spline in ln l (spline_coeffs_uniform +
#               Horner) through the exact nodes. The N_ell exact nodes of
#               cc and cg sit exactly on dense nodes (the x (N - 1) + 1
#               alignment rule).
#
# The real-space sums read the dense grid at every integer l through
# limber_fill_interp (linear in ln l); the scalar readers through
# interpol1d. Why the refinement: a linear read leaves an error
# (d ln l)^2/8 x (d^2 C/d ln l^2) inside every cell, and the Y transform
# of cluster lensing (eq 15) takes differences of gamma_t across
# neighbouring angular bins, which amplifies any error that is not smooth.
# Refining cuts that error by CLUSTER_ELL_REFINEMENT^2 at one Horner
# evaluation per dense node and refill; the integer-l reads cost the same
# at any table size.

# dense nodes per exact N_ell interval (see above) (C line 655)
CLUSTER_ELL_REFINEMENT = 8

# A statistic's exact Limber batch: C_l of every row of its block at nell
# multipoles, rows[row][i] (the *_batch_rows functions below).
# typedef void (*limber_batch_rows)(const double* ells, const int nell, double** rows) (C lines 659-660)
limber_batch_rows = Callable[[np.ndarray, int, np.ndarray], None]


class limber_table_cluster:
    """The struct limber_table_cluster (C lines 662-683): a statistic's cached log-ell table."""

    def __init__(self) -> None:
        # --- dense grid: what the readers see ---
        self.tab: np.ndarray | None = None       # [nrows][nell]: C_l at l_i = exp(lim[0] + i lim[2])
        self.nrows: int = 0                      # rows of the statistic's block
        self.nell: int = 0                       # dense nodes
        self.lim: np.ndarray = np.zeros(3)       # ln l_min, ln l_max, uniform spacing in ln l

        # --- exact grid: where the Limber quadrature runs ---
        self.smooth_in_ln_ell: int = 0           # the statistic's choice when allocated (1: cs)
        self.nexact: int = 0                     # exact nodes
        self.dlnx: float = 0.0                   # exact spacing in ln l
        self.lxe: np.ndarray | None = None       # the nexact multipoles of the exact grid
        self.tabe: np.ndarray | None = None      # [nrows][nexact]: exact C_l
        self.cspl: np.ndarray | None = None      # [nrows][nexact]: spline c coefficients
        self.qidx: np.ndarray | None = None      # dense node -> exact interval (left node)
        self.qdel: np.ndarray | None = None      # dense node -> ln l offset inside that interval

        # --- cache ---
        self.cache_ntable: int = 0                                          # Ntable.random of the allocation
        self.cache: np.ndarray = np.zeros(CLUSTER_NKEYS_MAX, dtype=np.uint64)  # keys of the values


# how the real-space functions reach a statistic's table
# typedef const limber_table_cluster* (*limber_table_getter)(void) (C line 686)
limber_table_getter = Callable[[], limber_table_cluster]


# ---------------------------------------------------------------------------
# Release every array of a table (the struct itself is static storage).
# ---------------------------------------------------------------------------
def limber_table_cluster_free(T: limber_table_cluster) -> None:
    """Release every array of a table.

    Translates: cosmolike/cosmo2D_cluster.c#limber_table_cluster_free (3ab49b0)

    Parameters:
      T - the table (its arrays set to None)

    Returns:
      nothing
    """
    # (C lines 694-717)
    if T.tab is not None:
        # free(T->tab): nothing in Python
        T.tab = None
    if T.lxe is not None:
        # free(T->lxe): nothing in Python
        T.lxe = None
    if T.tabe is not None:
        # free(T->tabe): nothing in Python
        T.tabe = None
    if T.cspl is not None:
        # free(T->cspl): nothing in Python
        T.cspl = None
    if T.qidx is not None:
        # free(T->qidx): nothing in Python
        T.qidx = None
    if T.qdel is not None:
        # free(T->qdel): nothing in Python
        T.qdel = None


# ---------------------------------------------------------------------------
# Fill the dense grid from the exact rows with the house natural cubic
# spline in ln l.
#
# On interval [x_j, x_j + h] the spline is
#
#   S(x_j + dx) = y_j + b dx + c_j dx^2 + d dx^3
#
# with c from spline_coeffs_uniform (S''/2, natural ends c = 0) and
#
#   d = (c_{j+1} - c_j)/(3 h)                        (S'' linear in the cell)
#   b = (y_{j+1} - y_j)/h - h (c_{j+1} + 2 c_j)/3    (S hits y_{j+1})
#
# evaluated in Horner form at each dense node's precomputed (j, dx).
# ---------------------------------------------------------------------------
def limber_table_cluster_upsample(T: limber_table_cluster) -> None:
    """Fill the dense grid T.tab from the exact rows T.tabe with the natural cubic spline in ln l.

    Translates: cosmolike/cosmo2D_cluster.c#limber_table_cluster_upsample (3ab49b0)

    Parameters:
      T - the table (T.cspl and T.tab written in place)

    Returns:
      nothing
    """
    # (C lines 738-739)
    h = T.dlnx
    inv_h = 1.0/T.dlnx

    # The spline coefficients of every row (C lines 741-744).
    # OpenMP: parallel for schedule(static) over row (C line 741)
    for row in range(T.nrows):
        basics.spline_coeffs_uniform(T.tabe[row], T.nexact, h, T.cspl[row])

    # Evaluate the cubic polynomial above at four dense nodes i, i+1,
    # i+2, i+3 per step, one per lane of a v4d.
    #
    # Why explicit SIMDe: every dense node reads its exact interval through
    # an index (y[j], y[j+1], c[j], c[j+1] with j = qidx[i]), so the loads
    # are not contiguous and the compiler leaves the loop scalar (the
    # blocker of cosmo2D.c's limber_fill_interp). Here the two neighbours
    # of a lane sit side by side, so one 16-byte load per lane fetches
    # both and the four pairs are regrouped into a v4d of left values and a
    # v4d of right values (limber_load_pairs4; halo.c's nfw_read4 idiom:
    # a gather instruction is slow on several x86 cores and is lane-by-lane
    # loads on NEON anyway).
    #
    # Bitwise the reference: the same operations in the same order on
    # every node, with the multiply-adds fused where the compiler fuses the
    # scalar expressions: the product (y[j+1] - y[j])*inv_h into the
    # subtraction that forms b (limber_fmsub4) and the three t*(..) + ..
    # of the Horner form (limber_fmadd4). c[j+1] + 2.0*c[j] is the same
    # double fused or not (2 c[j] is exact), and the divisions stay
    # divisions.
    #
    # One row per task (the reference collapses rows and nodes): a row is
    # the unit the vector loop walks contiguously. Each dense node is
    # computed on its own, so no value depends on the thread count.
    # OpenMP: parallel for schedule(static) over row (C line 770)
    # (C lines 771-863)
    for row in range(T.nrows):
        # Local restrict pointers: the rows are reached through
        # pointer-to-pointer indirection inside the parallel region, and
        # without them the compiler cannot prove that a store to the dense
        # row leaves the exact rows and the node map unchanged, and reloads
        # them at every step (the cosmo2D.c idiom)
        y = T.tabe[row]      # exact C_l
        c = T.cspl[row]      # spline c coefficients
        qidx = T.qidx        # dense node -> interval j
        qdel = T.qdel        # dense node -> offset dx
        dense = T.tab[row]   # output: dense C_l
        nell = T.nell

        # h, 1/h, 2, 3 and 3 h in all four lanes (set1 copies one scalar into
        # every lane; 3.0*h is the reference's product, computed once)
        vh = simde.simde_mm256_set1_pd(h)
        vinv_h = simde.simde_mm256_set1_pd(inv_h)
        vtwo = simde.simde_mm256_set1_pd(2.0)
        vthree = simde.simde_mm256_set1_pd(3.0)
        v3h = simde.simde_mm256_set1_pd(3.0*h)

        # The vector loop; its index carries on into the scalar tail (C lines 792-850).
        i = 0
        while i <= nell - 4:
            # declared without a value in C; written by limber_load_pairs4
            vy0 = np.zeros(4)  # y[j]   of dense nodes i..i+3
            vy1 = np.zeros(4)  # y[j+1]
            vc0 = np.zeros(4)  # c[j]
            vc1 = np.zeros(4)  # c[j+1]

            # the exact nodes that bracket each dense node: j = qidx[i + lane]
            limber_load_pairs4(y, qidx[i:], vy0, vy1)
            limber_load_pairs4(c, qidx[i:], vc0, vc1)

            # dx = qdel[i..i+3] (loadu reads four consecutive doubles from
            # memory into the lanes)
            vdx = simde.simde_mm256_loadu_pd(qdel[i:])

            # scalar: b = (y[j+1] - y[j])*inv_h - h*(c[j+1] + 2.0*c[j])/3.0

            # y[j+1] - y[j]
            vdy = simde.simde_mm256_sub_pd(vy1, vy0)

            # 2 c[j]
            vtwo_c0 = simde.simde_mm256_mul_pd(vtwo, vc0)

            # c[j+1] + 2 c[j]
            vcsum = simde.simde_mm256_add_pd(vc1, vtwo_c0)

            # h (c[j+1] + 2 c[j])
            vh_csum = simde.simde_mm256_mul_pd(vh, vcsum)

            # h (c[j+1] + 2 c[j])/3
            vcurv_term = simde.simde_mm256_div_pd(vh_csum, vthree)

            # b = (y[j+1] - y[j]) inv_h - h (c[j+1] + 2 c[j])/3, the product
            # fused into the subtraction
            vb = limber_fmsub4(vdy, vinv_h, vcurv_term)

            # scalar: d = (c[j+1] - c[j])/(3.0*h)

            # c[j+1] - c[j]
            vdc = simde.simde_mm256_sub_pd(vc1, vc0)

            # d
            vd = simde.simde_mm256_div_pd(vdc, v3h)

            # scalar: y[j] + dx*(b + dx*(c[j] + dx*d)), innermost bracket
            # first, each dx*(..) + .. fused

            # c[j] + dx d
            vinner = limber_fmadd4(vdx, vd, vc0)

            # b + dx (c[j] + dx d)
            vouter = limber_fmadd4(vdx, vinner, vb)

            # y[j] + dx (b + dx (c[j] + dx d))
            vdense = limber_fmadd4(vdx, vouter, vy0)

            # to dense[i..i+3] (storeu writes the four lanes to memory)
            simde.simde_mm256_storeu_pd(dense[i:], vdense)
            i += 4

        # scalar tail: the last nell % 4 dense nodes, the statements of the
        # reference loop (C lines 854-862)
        while i < nell:
            j = qidx[i]
            dx = qdel[i]

            b = (y[j+1] - y[j])*inv_h - h*(c[j+1] + 2.0*c[j])/3.0
            d = (c[j+1] - c[j])/(3.0*h)

            dense[i] = y[j] + dx*(b + dx*(c[j] + dx*d))
            i += 1


# ---------------------------------------------------------------------------
# Bring a statistic's table up to date.
#
#   1. GEOMETRY (Ntable.random, block size): both grids, the dense-node map
#      onto the exact grid, every array. Every allocation lives here; a
#      refill only fills.
#   2. VALUES (the statistic's keys): exact Limber batch on the exact grid,
#      spline onto the dense grid.
#
# Thread safety: call outside parallel regions (the batch runs its own).
# ---------------------------------------------------------------------------
def limber_table_cluster_update(T: limber_table_cluster, nrows: int, smooth_in_ln_ell: int, keys: np.ndarray,
                                nkeys: int, batch_rows: limber_batch_rows) -> None:
    """Bring a statistic's table up to date: its geometry (on Ntable.random and the block size), then its values.

    Translates: cosmolike/cosmo2D_cluster.c#limber_table_cluster_update (3ab49b0)

    Parameters:
      T                - the statistic's static table (written in place)
      nrows            - rows of the statistic's block
      smooth_in_ln_ell - 1: exact grid N_ell_internal (P1b)
      keys             - the statistic's current keys
      nkeys            - number of keys
      batch_rows       - the statistic's exact Limber batch

    Returns:
      nothing
    """
    # (C line 887)
    refill = 0

    # --- 1. GEOMETRY --- (C lines 889-958)
    if (T.tab is None or
            basics.fdiff2(T.cache_ntable, structs.Ntable.random) or
            nrows != T.nrows or
            smooth_in_ln_ell != T.smooth_in_ln_ell):
        limber_table_cluster_free(T)

        # the spline needs at least four nodes
        nell_house = int(structs.Ntable.N_ell[structs.NODES_DENSE])
        if nell_house < 4:
            log.log_fatal("Ntable.N_ell[NODES_DENSE] = %d < 4", nell_house)
            raise SystemExit(1)

        nexact = nell_house
        if (1 == smooth_in_ln_ell and
                structs.Ntable.N_ell[structs.NODES_COARSE] > 3 and
                structs.Ntable.N_ell[structs.NODES_COARSE] < nell_house):
            nexact = int(structs.Ntable.N_ell[structs.NODES_COARSE])
        nell = CLUSTER_ELL_REFINEMENT*(nell_house - 1) + 1

        T.nrows = nrows
        T.nell = nell
        T.nexact = nexact
        T.smooth_in_ln_ell = smooth_in_ln_ell

        # same l range as cosmo2D.c: from the first multipole the real-space
        # sums read from the table to one past the last one they need
        T.lim[0] = math.log(max(structs.limits.LMIN_tab, 1.0))
        T.lim[1] = math.log(structs.Ntable.LMAX + 1.0)
        T.lim[2] = (T.lim[1] - T.lim[0])/(float(nell) - 1.0)

        T.dlnx = (T.lim[1] - T.lim[0])/(float(nexact) - 1.0)

        T.lxe = basics.malloc1d(nexact)
        for i in range(nexact):
            T.lxe[i] = math.exp(T.lim[0] + i*T.dlnx)

        # Where does dense node i sit on the exact grid? Both grids span the
        # same [lim[0], lim[1]] in ln l, so the map is arithmetic:
        #   r = i lim[2]/dlnx (exact spacings from the left end),
        #   j = (int) r (left node), qdel = (r - j) dlnx (offset in ln l).
        # The clamp: at the shared top end r can round one ulp above
        # nexact - 1; the last legal interval starts at nexact - 2.
        T.qidx = basics.malloc1d_int(nell)
        T.qdel = basics.malloc1d(nell)
        for i in range(nell):
            r = float(i)*T.lim[2]/T.dlnx
            j = int(r)
            if j > nexact - 2:
                j = nexact - 2
            T.qidx[i] = j
            T.qdel[i] = (r - j)*T.dlnx

        T.tab = basics.malloc2d(nrows, nell)
        T.tabe = basics.malloc2d(nrows, nexact)
        T.cspl = basics.malloc2d(nrows, nexact)
        basics.zero2d(T.tab, nrows, nell)
        basics.zero2d(T.tabe, nrows, nexact)
        basics.zero2d(T.cspl, nrows, nexact)

        T.cache_ntable = structs.Ntable.random
        refill = 1

    # --- 2. VALUES --- (C lines 960-965)
    if 1 == refill or keys_changed(T.cache, keys, nkeys):
        batch_rows(T.lxe, T.nexact, T.tabe)
        limber_table_cluster_upsample(T)
        keys_stamp(T.cache, keys, nkeys)


# ---------------------------------------------------------------------------
# Read row `row` of a table at multipole l (linear in ln l, the core's
# interpol1d; outside the grid it warns and extrapolates, as cosmo2D.c).
# ---------------------------------------------------------------------------
def limber_table_cluster_read(T: limber_table_cluster, row: int, l: float) -> float:
    """Row `row` of a table at multipole l, linear in ln l (warns and extrapolates outside the grid).

    Translates: cosmolike/cosmo2D_cluster.c#limber_table_cluster_read (3ab49b0)

    Parameters:
      T   - the table
      row - the row
      l   - multipole

    Returns:
      the interpolated C_l
    """
    # (C lines 979-988)
    lnl = math.log(l)

    if lnl < T.lim[0]:
        log.log_warn("l = %e < lmin = %e. Extrapolation adopted", l, math.exp(T.lim[0]))
    if lnl > T.lim[1]:
        log.log_warn("l = %e > lmax = %e. Extrapolation adopted", l, math.exp(T.lim[1]))
    return basics.interpol1d(T.tab[row], T.nell, T.lim[0], T.lim[1], T.lim[2],
                             lnl)



# ============================================================================
# [SECTION] CLUSTER LEG AT THE NODES (shared by C_cs, C_cc, C_cg)
# ============================================================================

# ---------------------------------------------------------------------------
# Node quantities of the cluster field, per (cluster bin, richness bin,
# node):
#
#   limber_weight          w_p (dchi/da) / f_K^2    (the Limber measure)
#   cluster_kernel         W_c = n_c(z) H/H0        (W_cluster; may be NULL)
#   cluster_density        b_nl(a) W_c              (eq 21 bias x kernel)
#   cluster_magnification  C_c W_mag,c              (eqs 27-28)
#
# The density terms are evaluated on the support panel only (they vanish
# in the foreground), the magnification on both panels. The caller zeroes
# the arrays, so padding nodes (p >= cn->npts) and switched-off terms stay 0.
# ---------------------------------------------------------------------------
def cluster_leg_at_nodes(cn_all: list, nbin_cluster: int, npts_max: int, limber_weight: np.ndarray,
                         cluster_kernel: np.ndarray | None, cluster_density: np.ndarray,
                         cluster_magnification: np.ndarray) -> None:
    """The node quantities of the cluster field: Limber weight, W_c, b W_c, and C_c W_mag,c.

    Translates: cosmolike/cosmo2D_cluster.c#cluster_leg_at_nodes (3ab49b0)

    Parameters:
      cn_all                - nodes per cluster bin
      nbin_cluster          - cluster bins 0 .. nbin_cluster-1
      npts_max              - padded node count
      limber_weight         - out [nbin_cluster][npts_max]
      cluster_kernel        - out [nbin_cluster][richness][npts_max] (may be None)
      cluster_density       - out [nbin_cluster][richness][npts_max]
      cluster_magnification - out [nbin_cluster][richness][npts_max]

    Returns:
      nothing; the outputs are written in place
    """
    # (C lines 1020-1021)
    nbin_richness = structs_cluster.cluster.richness_nbin
    C_c = structs_cluster.cluster.magnification  # eq 28: -2

    # OpenMP: parallel for collapse(2) schedule(static) over (ni, p) (C line 1023)
    # (C lines 1024-1082)
    for ni in range(nbin_cluster):
        for p in range(npts_max):
            cn = cn_all[ni]
            if p >= cn.npts:
                continue  # padding node: every array stays 0 there

            a = cn.data[CN_A, p]
            wt = cn.data[CN_WT, p]
            fK = cn.data[CN_FK, p]
            hoverh0 = cn.data[CN_HOVERH0, p]
            dchida = cn.data[CN_DCHIDA, p]

            limber_weight[ni, p] = wt*dchida/(fK*fK)

            on_support = int(p < cn.nsupport)

            # The volume-only kernel (Y1 eq 15, the default) does not depend on
            # the richness bin: W_c and W_mag,c are evaluated once per node and
            # shared by every richness bin (the same calls with the same
            # arguments, so the values are bitwise those of a per-bin call).
            # The abundance-weighted kernel differs per bin and is evaluated
            # inside the loop.
            kernel_per_richness = int(structs_cluster.CLUSTER_KERNEL_ABUNDANCE ==
                                      structs_cluster.cluster.kernel_mode)
            W_c_shared = 0.0
            W_mag_shared = 0.0
            if 0 == kernel_per_richness:
                if 1 == on_support:
                    W_c_shared = radial_weights_cluster.W_cluster(a, ni, 0, hoverh0)
                if 0.0 != C_c:
                    W_mag_shared = radial_weights_cluster.W_mag_cluster(a, fK, ni, 0)

            for nl in range(nbin_richness):
                if 1 == on_support:
                    W_c = W_c_shared
                    if 1 == kernel_per_richness:
                        W_c = radial_weights_cluster.W_cluster(a, ni, nl, hoverh0)
                    b_c = halo_cluster.bcl_richness(a, nl)

                    if cluster_kernel is not None:
                        cluster_kernel[ni, nl, p] = W_c
                    cluster_density[ni, nl, p] = b_c*W_c
                if 0.0 != C_c:
                    W_mag = W_mag_shared
                    if 1 == kernel_per_richness:
                        W_mag = radial_weights_cluster.W_mag_cluster(a, fK, ni, nl)
                    cluster_magnification[ni, nl, p] = C_c*W_mag


# ---------------------------------------------------------------------------
# Nonlinear matter power at every (cluster bin, multipole, node), at the
# Limber wavenumber k = (l + 1/2)/f_K: the P_delta accessor the galaxy
# spectra of cosmo2D.c read.
# ---------------------------------------------------------------------------
def nonlinear_power_at_nodes(cn_all: list, nbin_cluster: int, npts_max: int, lx: np.ndarray, nell: int,
                             p_nonlinear: np.ndarray) -> None:
    """P_NL at the Limber wavenumber of every (cluster bin, multipole, node).

    Translates: cosmolike/cosmo2D_cluster.c#nonlinear_power_at_nodes (3ab49b0)

    Parameters:
      cn_all       - nodes per cluster bin
      nbin_cluster - cluster bins 0 .. nbin_cluster-1
      npts_max     - padded node count
      lx           - multipoles (length nell)
      nell         - number of multipoles
      p_nonlinear  - out [nbin_cluster][nell][npts_max]

    Returns:
      nothing; p_nonlinear is written in place
    """
    # One batched read per node (Pdelta_at_a: the z half of the table read
    # once per node instead of once per multipole), so the threads split
    # the (bin, node) pairs and each walks the multipoles of its node;
    # kn and pn are the thread's scratch for the node's wavenumbers and P.
    # OpenMP: parallel region (C lines 1104-1128)
    kn = basics.malloc1d(nell)
    pn = basics.malloc1d(nell)
    # OpenMP: for collapse(2) schedule(static) over (ni, p) (C line 1108)
    for ni in range(nbin_cluster):
        for p in range(npts_max):
            cn = cn_all[ni]
            if p >= cn.npts:
                continue  # padding node
            a = cn.data[CN_A, p]
            fK = cn.data[CN_FK, p]
            for i in range(nell):
                kn[i] = (lx[i] + 0.5)/fK
            cosmo3D.Pdelta_at_a(a, kn, nell, pn)
            for i in range(nell):
                p_nonlinear[ni, i, p] = pn[i]
    # free(kn): nothing in Python
    kn = None
    # free(pn): nothing in Python
    pn = None


# ---------------------------------------------------------------------------
# Separable linear matter power at every (cluster bin, multipole, node), at
# the Limber wavenumber k = (l + 1/2)/f_K:
#
#   P_lin(k, a_piv) [D(a)/D(a_piv)]^2,   a_piv = apiv[cluster bin],
#
# the spectrum of the FFTLog term of the non-Limber cluster spectra, so the
# Limber term built from it cancels that term at high l (the FKEM split,
# section NON-LIMBER below). D from growfac_all, as in the radial rows.
# ---------------------------------------------------------------------------
def linear_power_at_nodes(cn_all: list, nbin_cluster: int, npts_max: int, lx: np.ndarray, nell: int,
                          apiv: np.ndarray, p_linear: np.ndarray) -> None:
    """The separable linear spectrum P_lin(k, a_piv) [D(a)/D(a_piv)]^2 at every (cluster bin, multipole, node).

    Translates: cosmolike/cosmo2D_cluster.c#linear_power_at_nodes (3ab49b0)

    Parameters:
      cn_all       - nodes per cluster bin
      nbin_cluster - cluster bins 0 .. nbin_cluster-1
      npts_max     - padded node count
      lx           - multipoles (length nell)
      nell         - number of multipoles
      apiv         - growth pivot of each cluster bin
      p_linear     - out [nbin_cluster][nell][npts_max]

    Returns:
      nothing; p_linear is written in place
    """
    # 1/D(a_piv)^2 per cluster bin (C lines 1152-1157).
    inv_dpiv2 = np.empty(nbin_cluster)  # a variable-length array, uninitialized in C
    for ni in range(nbin_cluster):
        dpiv = cosmo3D.growfac(apiv[ni])
        inv_dpiv2[ni] = 1.0/(dpiv*dpiv)
    cosmo3D.p_lin(0.1, apiv[0])  # warm the table outside the parallel region

    # OpenMP: parallel for collapse(2) schedule(static) over (ni, p) (C line 1159)
    # (C lines 1160-1174)
    for ni in range(nbin_cluster):
        for p in range(npts_max):
            cn = cn_all[ni]
            if p >= cn.npts:
                continue  # padding node
            a = cn.data[CN_A, p]
            fK = cn.data[CN_FK, p]
            D = cosmo3D.growfac_all(a).D
            growth2 = D*D*inv_dpiv2[ni]
            for i in range(nell):
                p_linear[ni, i, p] = cosmo3D.p_lin((lx[i] + 0.5)/fK, apiv[ni])*growth2


# ---------------------------------------------------------------------------
# Warm the lazily built tables every cluster Limber integrand reads, single
# threaded, before any parallel region: every cluster table
# (cluster_warmup, the contract of halo_cluster.h), then one call of each
# reader at a support node.
# ---------------------------------------------------------------------------
def warmup_cluster_leg(cn_all: list, lx: np.ndarray) -> None:
    """One call of each cluster-leg reader at the first node of cluster bin 0, results discarded.

    Translates: cosmolike/cosmo2D_cluster.c#warmup_cluster_leg (3ab49b0)

    Parameters:
      cn_all - nodes per cluster bin
      lx     - multipoles (at least one)

    Returns:
      nothing
    """
    # (C lines 1189-1194)
    cn = cn_all[0]

    a = cn.data[CN_A, 0]
    fK = cn.data[CN_FK, 0]
    hoverh0 = cn.data[CN_HOVERH0, 0]
    k = (lx[0] + 0.5)/fK

    # The warm-up calls, results discarded ((void) in C) (C lines 1196-1199).
    radial_weights_cluster.W_cluster(a, 0, 0, hoverh0)
    radial_weights_cluster.W_mag_cluster(a, fK, 0, 0)
    halo_cluster.bcl_richness(a, 0)
    cosmo3D.Pdelta(k, a)


# basic checks shared by every cluster statistic
def check_cluster_setup() -> None:
    """Stop the program if the cluster redshift or richness bins are not set.

    Translates: cosmolike/cosmo2D_cluster.c#check_cluster_setup (3ab49b0)

    Returns:
      nothing
    """
    # (C lines 1206-1215)
    if structs_cluster.cluster.zdist_nbin <= 0:
        log.log_fatal("cluster.zdist_nbin = %d: cluster redshift bins not set",
                      structs_cluster.cluster.zdist_nbin)
        raise SystemExit(1)
    if structs_cluster.cluster.richness_nbin <= 0:
        log.log_fatal("cluster.richness_nbin = %d: richness bins not set",
                      structs_cluster.cluster.richness_nbin)
        raise SystemExit(1)



# ============================================================================
# [SECTION] CLUSTER LENSING: C_cs
# ============================================================================
#
# PHYSICAL DERIVATION & LOGIC FLOW (2503.13631 eqs 4, 10, 20-22, 27-28)
#   1. Limber (eq 10) at k = (l + 1/2)/f_K(chi):
#        C_cs(l) = ep_shear(l) int da (dchi/da)/f_K^2 [two-halo + one-halo]
#   2. two-halo (eqs 20-21, 27-28): the cluster field is b_nl delta_m plus
#      its magnification C_c kappa_c; the source field is kappa minus the
#      NLA alignment term (eq 4; the A_1 part only, IA_A1_Z1, as the gs
#      engine of cosmo2D.c builds it):
#        [W_kappa - W_source A_1] [b_nl W_c + C_c ep_mag W_mag,c] P_NL
#   3. one-halo (eq 22): the clusters' own halo profile; no bias, no
#      magnification, no alignment:
#        W_kappa W_c P1h_nl
#   4. The magnification enters with a PLUS sign and the coefficient C_c,
#      exactly as cosmo2D.c's galaxy term W_mag ep b_mag: C_c = -2 gives
#      b W_c - 2 W_mag,c, the geometric dilution of a flux-free sample.

def check_cluster_setup_cs() -> None:
    """Stop the program if cluster lensing is requested without cs pairs or source bins.

    Translates: cosmolike/cosmo2D_cluster.c#check_cluster_setup_cs (3ab49b0)

    Returns:
      nothing
    """
    # (C lines 1241-1251)
    check_cluster_setup()
    if structs_cluster.cluster.cs_npowerspectra <= 0:
        log.log_fatal("cluster lensing requested but cs_npowerspectra = %d",
                      structs_cluster.cluster.cs_npowerspectra)
        raise SystemExit(1)
    if structs.redshift.shear_nbin <= 0:
        log.log_fatal("cluster lensing requested but shear_nbin = %d",
                      structs.redshift.shear_nbin)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Core of every cluster-lensing C_l (the C_gs_tomo_limber_work design):
# node quantities once per (bin, node), spectra once per (bin, l, node),
# then one vectorized sum over the nodes per (row, l).
#
# Memory layout (padded to npts_max; unused entries are 0):
#   limber_weight          [cluster bin][node]
#   cluster_kernel         [cluster bin][richness][node]   W_c
#   cluster_density        [cluster bin][richness][node]   b W_c
#   cluster_magnification  [cluster bin][richness][node]   C_c W_mag,c
#   source_kappa           [cluster bin][source bin][node] W_kappa
#   source_alignment       [cluster bin][source bin][node] W_source A_1
#   p_nonlinear            [cluster bin][l][node]          P_NL(k, a)
#   p_one_halo             [cluster bin][richness][l][node] P1h_nl(k, a)
#
# Output: table[n*richness_nbin + nl][i] for cs pair n = (ZC_cs(n),
# ZS_cs(n)), richness bin nl, multipole lx[i].
# ---------------------------------------------------------------------------
def C_cs_tomo_limber_work(cn_all: list, npts_max: int, lx: np.ndarray, ep_mag: np.ndarray, ep_shear: np.ndarray,
                          nell: int, table: np.ndarray) -> None:
    """The engine of every cluster-lensing C_l: all (cs pair, richness bin) rows at all multipoles.

    Translates: cosmolike/cosmo2D_cluster.c#C_cs_tomo_limber_work (3ab49b0)

    Parameters:
      cn_all   - nodes per cluster bin [zdist_nbin]
      npts_max - largest node count over the bins
      lx       - multipoles (length nell)
      ep_mag   - l(l+1)/(l+1/2)^2 per multipole
      ep_shear - sqrt((l-1)l(l+1)(l+2))/(l+1/2)^2
      nell     - number of multipoles
      table    - out [cs_npowerspectra*richness_nbin][nell]

    Returns:
      nothing; table is written in place
    """
    # (C lines 1283-1288)
    nbin_cluster = structs_cluster.cluster.zdist_nbin
    nbin_richness = structs_cluster.cluster.richness_nbin
    nbin_source = structs.redshift.shear_nbin
    npairs = structs_cluster.cluster.cs_npowerspectra
    nrows = npairs*nbin_richness
    include_ia = structs_cluster.cluster.include_ia

    # --- 1. WARM-UP (single-threaded, before any parallel region) ---
    # The warm-up calls, results discarded ((void) in C) (C lines 1291-1305).
    warmup_cluster_leg(cn_all, lx)
    # (a C block scope, C lines 1292-1305)
    cn = cn_all[0]

    a = cn.data[CN_A, 0]
    fK = cn.data[CN_FK, 0]
    hoverh0 = cn.data[CN_HOVERH0, 0]
    growfac_a = cn.data[CN_GROWFAC, 0]
    k = (lx[0] + 0.5)/fK

    halo_cluster.pcm_1h_richness(k, a, 0)
    radial_weights.W_kappa(a, fK, 0)
    radial_weights.W_source(a, 0, hoverh0)
    IA.IA_A1_Z1(a, growfac_a, 0)

    # --- 2. PAIR LIST, read once outside the parallel regions ---
    # (C lines 1308-1323)
    cluster_bin_of_pair = np.empty(npairs, dtype=np.int32)  # a variable-length array
    source_bin_of_pair = np.empty(npairs, dtype=np.int32)   # a variable-length array
    for n in range(npairs):
        cluster_bin_of_pair[n] = redshift_spline_cluster.ZC_cs(n)
        source_bin_of_pair[n] = redshift_spline_cluster.ZS_cs(n)

        if (cluster_bin_of_pair[n] < 0 or
                cluster_bin_of_pair[n] > nbin_cluster - 1 or
                source_bin_of_pair[n] < 0 or
                source_bin_of_pair[n] > nbin_source - 1):
            log.log_fatal("invalid cs pair %d: (cluster, source) = (%d, %d)",
                          n, cluster_bin_of_pair[n], source_bin_of_pair[n])
            raise SystemExit(1)

    # --- 3. ALLOCATION ---
    # (C line 1326)
    limber_weight = basics.malloc2d(nbin_cluster, npts_max)

    # The three cluster-leg kernels share one shape, so they live in one
    # block (one allocation, one zero, one free), each named by an alias:
    #   [0] W_c, [1] b_nl W_c, [2] C_c W_mag,c  (cluster bin, richness, node)
    # (C lines 1331-1336)
    ncluster_leg = 3
    cluster_leg = basics.malloc4d(ncluster_leg,
                                  nbin_cluster, nbin_richness, npts_max)
    cluster_kernel = cluster_leg[0]
    cluster_density = cluster_leg[1]
    cluster_magnification = cluster_leg[2]

    # Same for the source leg:
    #   [0] W_kappa, [1] W_source x IA amplitude  (cluster bin, source, node)
    # (C lines 1340-1344)
    nsource_leg = 2
    source_leg = basics.malloc4d(nsource_leg,
                                 nbin_cluster, nbin_source, npts_max)
    source_kappa = source_leg[0]
    source_alignment = source_leg[1]

    # (C lines 1346-1349)
    p_nonlinear = basics.malloc3d(nbin_cluster, nell, npts_max)
    p_one_halo = basics.malloc4d(nbin_cluster, nbin_richness, nell, npts_max)

    # (C lines 1351-1355)
    basics.zero2d(limber_weight, nbin_cluster, npts_max)
    basics.zero4d(cluster_leg, ncluster_leg, nbin_cluster, nbin_richness, npts_max)
    basics.zero4d(source_leg, nsource_leg, nbin_cluster, nbin_source, npts_max)
    basics.zero3d(p_nonlinear, nbin_cluster, nell, npts_max)
    basics.zero4d(p_one_halo, nbin_cluster, nbin_richness, nell, npts_max)

    # --- 4. NODE QUANTITIES: cluster leg, source leg ---
    # (C lines 1358-1359)
    cluster_leg_at_nodes(cn_all, nbin_cluster, npts_max, limber_weight,
                         cluster_kernel, cluster_density, cluster_magnification)

    # OpenMP: parallel for collapse(2) schedule(static) over (ni, p) (C line 1361)
    # (C lines 1362-1385)
    for ni in range(nbin_cluster):
        for p in range(npts_max):
            cn = cn_all[ni]
            if p >= cn.npts:
                continue  # padding node

            a = cn.data[CN_A, p]
            fK = cn.data[CN_FK, p]
            hoverh0 = cn.data[CN_HOVERH0, p]
            growfac_a = cn.data[CN_GROWFAC, p]

            for ns in range(nbin_source):
                source_kappa[ni, ns, p] = radial_weights.W_kappa(a, fK, ns)

                # NLA contamination of the source shapes (eq 4): W_source A_1,
                # the C1 term of the cosmo2D.c gs engine
                if 1 == include_ia:
                    source_alignment[ni, ns, p] = (
                        radial_weights.W_source(a, ns, hoverh0)*IA.IA_A1_Z1(a, growfac_a, ns))

    # --- 5. SPECTRA AT (NODE, l): P_NL everywhere, P1h on the support ---
    # (C lines 1388-1389)
    nonlinear_power_at_nodes(cn_all, nbin_cluster, npts_max, lx, nell,
                             p_nonlinear)

    # One (cluster bin, l) row of support nodes per task, read by the batch
    # reader of halo_cluster.c: pcm_1h_richness_fill takes the row's nodes
    # four per SIMDe vector and every richness bin at once (a node's place
    # on the P1h table does not depend on the richness bin). Each value is
    # bitwise the scalar pcm_1h_richness call at that node, and no value
    # depends on how the threads share the rows.
    # OpenMP: parallel for collapse(2) schedule(static) over (ni, i) (C line 1397)
    # (C lines 1398-1427)
    for ni in range(nbin_cluster):
        for i in range(nell):
            cn = cn_all[ni]

            # the one-halo term lives where W_c does: the support panel
            nsupport = cn.nsupport

            # Local restrict pointers (the cosmo2D.c idiom): the node rows are
            # reached through pointer-to-pointer indirection inside a
            # collapse(2) region, and without them the compiler reloads the
            # row addresses at every node
            a_node = cn.data[CN_A]
            fK_node = cn.data[CN_FK]

            # Limber wavenumbers of the row, k = (l + 1/2)/f_K (thread-private:
            # declared inside the task)
            k_node = np.empty(nsupport)  # a variable-length array
            for p in range(nsupport):
                k_node[p] = (lx[i] + 0.5)/fK_node[p]

            # the output row of each richness bin at this (cluster bin, l)
            p1h_rows = np.full(nbin_richness, None, dtype=object)  # double* p1h_rows[nbin_richness]
            for nl in range(nbin_richness):
                p1h_rows[nl] = p_one_halo[ni, nl, i]

            halo_cluster.pcm_1h_richness_fill(k_node, a_node, nsupport, p1h_rows)

    # --- 6. LIMBER SUM: one row (pair, richness) and one l per task ---
    # OpenMP: parallel for collapse(2) schedule(static) over (row, i) (C line 1430)
    # (C lines 1431-1469)
    for row in range(nrows):
        for i in range(nell):
            n = row//nbin_richness
            nl = row - n*nbin_richness
            ni = cluster_bin_of_pair[n]
            ns = source_bin_of_pair[n]

            npts = cn_all[ni].npts
            ep = ep_mag[i]

            # Local restrict pointers: without them the compiler cannot prove
            # that rows reached through pointer-to-pointer indirection do not
            # alias inside the collapse(2) region, and it reloads every operand
            # (the cosmo2D.c idiom; see SKILL.md)
            weight = limber_weight[ni]
            kernel = cluster_kernel[ni, nl]
            density = cluster_density[ni, nl]
            magnification = cluster_magnification[ni, nl]
            kappa = source_kappa[ni, ns]
            alignment = source_alignment[ni, ns]
            pnl = p_nonlinear[ni, i]
            p1h = p_one_halo[ni, nl, i]

            sum = 0.0
            # OpenMP: simd reduction(+:sum) (C line 1455); the sum runs in order
            for p in range(npts):
                # two-halo: [W_kappa - W_source A_1][b W_c + C_c ep W_mag,c] P_NL
                cluster_leg = density[p] + ep*magnification[p]
                source_leg = kappa[p] - alignment[p]
                two_halo = source_leg*cluster_leg*pnl[p]

                # one-halo: W_kappa W_c P1h
                one_halo = kappa[p]*kernel[p]*p1h[p]

                sum += (two_halo + one_halo)*weight[p]
            table[row, i] = ep_shear[i]*sum

    # --- 7. RELEASE --- (C lines 1472-1476)
    # free(limber_weight): nothing in Python
    limber_weight = None
    # free(cluster_leg): nothing in Python (the name was rebound in the sum above, as C's loop-local double
    # cluster_leg shadows the block)
    cluster_leg = None
    # free(source_leg): nothing in Python (likewise shadowed in the sum)
    source_leg = None
    # free(p_nonlinear): nothing in Python
    p_nonlinear = None
    # free(p_one_halo): nothing in Python
    p_one_halo = None


# ---------------------------------------------------------------------------
# Exact cluster-lensing C_l of every row (pair n, richness nl) at nell
# multipoles: nodes, prefactors, work function. rows[n*richness_nbin +
# nl][i].
# ---------------------------------------------------------------------------
def C_cs_tomo_limber_batch_rows(ells: np.ndarray, nell: int, rows: np.ndarray) -> None:
    """The exact cluster-lensing C_l of every (cs pair, richness bin) row at nell multipoles.

    Translates: cosmolike/cosmo2D_cluster.c#C_cs_tomo_limber_batch_rows (3ab49b0)

    Parameters:
      ells - multipoles (length nell; need not be integers)
      nell - number of multipoles
      rows - out [cs_npowerspectra*richness_nbin][nell]

    Returns:
      nothing; rows is written in place
    """
    # (C lines 1491-1495)
    if nell <= 0:
        log.log_fatal("nell = %d <= 0", nell)
        raise SystemExit(1)
    check_cluster_setup_cs()

    # every lazily built cluster table, before the nodes read the support
    # (C line 1498)
    halo_cluster.cluster_warmup()

    # (C line 1500)
    with_foreground = int(0.0 != structs_cluster.cluster.magnification)

    # (C lines 1502-1503)
    cn_all = [None]*structs_cluster.cluster.zdist_nbin  # cosmo_nodes cn_all[cluster.zdist_nbin]
    npts_max = create_cosmo_nodes_cluster_all(cn_all, with_foreground)

    # The prefactors (C lines 1505-1510).
    ep_mag = basics.malloc1d(nell)
    ep_shear = basics.malloc1d(nell)
    for i in range(nell):
        ep_mag[i] = ell_prefactor_magnification(ells[i])
        ep_shear[i] = ell_prefactor_shear(ells[i])

    # (C line 1512)
    C_cs_tomo_limber_work(cn_all, npts_max, ells, ep_mag, ep_shear, nell, rows)

    # (C lines 1514-1516)
    # free(ep_mag): nothing in Python
    ep_mag = None
    # free(ep_shear): nothing in Python
    ep_shear = None
    free_cosmo_nodes_cluster_all(cn_all)


# ---------------------------------------------------------------------------
# Limber batches at arbitrary multipoles (the *_nointerp_ells design).
# Output layouts (malloc3d by the caller):
#   cs: out[cs pair n][nl][ell]        (ZC_cs(n), ZS_cs(n))
#   cc: out[cluster bin ni][richness pair n][ell]  (NL1_cc(n), NL2_cc(n))
#   cg: out[cg pair n][nl][ell]        (ZC_cg(n), ZG_cg(n))
# (header lines 36-50)
# ---------------------------------------------------------------------------
# Public batch: out[n][nl][i] = C_cs(ells[i]) of cs pair n = (ZC_cs(n),
# ZS_cs(n)) and richness bin nl (out: malloc3d by the caller).
# ---------------------------------------------------------------------------
def C_cs_tomo_limber_nointerp_ells(ells: np.ndarray, nell: int, out: np.ndarray) -> None:
    """C_cs at nell multipoles for every cs pair and richness bin, out[n][nl][i].

    Translates: cosmolike/cosmo2D_cluster.c#C_cs_tomo_limber_nointerp_ells (3ab49b0)

    Parameters:
      ells - multipoles (length nell)
      nell - number of multipoles
      out  - out [cs_npowerspectra][richness_nbin][nell] (malloc3d by the caller)

    Returns:
      nothing; out is written in place
    """
    # (C lines 1530-1536)
    check_cluster_setup_cs()

    nbin_richness = structs_cluster.cluster.richness_nbin
    npairs = structs_cluster.cluster.cs_npowerspectra
    nrows = npairs*nbin_richness

    rows = basics.malloc2d(nrows, nell)

    # (C line 1538)
    C_cs_tomo_limber_batch_rows(ells, nell, rows)

    # The copy into out (C lines 1540-1547).
    for n in range(npairs):
        for nl in range(nbin_richness):
            for i in range(nell):
                out[n, nl, i] = rows[n*nbin_richness + nl, i]
    # free(rows): nothing in Python
    rows = None


# ---------------------------------------------------------------------------
# The cached cluster-lensing table (exact at Ntable.N_ell[NODES_COARSE]
# nodes, spline onto the dense grid).
# ---------------------------------------------------------------------------
_C_cs_tomo_limber_table_table = limber_table_cluster()  # static limber_table_cluster table (zero storage)


def C_cs_tomo_limber_table() -> limber_table_cluster:
    """The cached cluster-lensing table, brought up to date.

    Translates: cosmolike/cosmo2D_cluster.c#C_cs_tomo_limber_table (3ab49b0)

    Returns:
      the table (module storage)
    """
    # (C lines 1559-1570)
    check_cluster_setup_cs()

    keys = np.zeros(CLUSTER_NKEYS_MAX, dtype=np.uint64)  # uint64_t keys[CLUSTER_NKEYS_MAX] (uninitialized in C)
    nkeys = cluster_keys_cs(keys)

    nrows = structs_cluster.cluster.cs_npowerspectra*structs_cluster.cluster.richness_nbin
    smooth_in_ln_ell = 1  # exact grid: N_ell_internal nodes

    limber_table_cluster_update(_C_cs_tomo_limber_table_table, nrows, smooth_in_ln_ell, keys, nkeys,
                                C_cs_tomo_limber_batch_rows)

    return _C_cs_tomo_limber_table_table


# ---------------------------------------------------------------------------
# Cached Limber tables (log-spaced l, refilled on the cache keys), read
# at one multipole: wrappers and diagnostics. (header lines 52-55)
# ---------------------------------------------------------------------------
# C_cs at multipole l for richness bin nl, cluster bin ni, source bin ns,
# read from the cached table. 0 for a (ni, ns) outside the pair list.
# ---------------------------------------------------------------------------
def C_cs_tomo_limber(l: float, nl: int, ni: int, ns: int) -> float:
    """C_cs at multipole l, read from the cached table; 0 for a (ni, ns) outside the pair list.

    Translates: cosmolike/cosmo2D_cluster.c#C_cs_tomo_limber (3ab49b0)

    Parameters:
      l  - multipole
      nl - richness bin
      ni - cluster redshift bin
      ns - source redshift bin

    Returns:
      C_cs(l)
    """
    # (C lines 1585-1594)
    check_cluster_setup_cs()

    if (nl < 0 or nl > structs_cluster.cluster.richness_nbin - 1 or
            ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1 or
            ns < 0 or ns > structs.redshift.shear_nbin - 1):
        log.log_fatal("error in selecting bin number (nl, ni, ns) = (%d, %d, %d)",
                      nl, ni, ns)
        raise SystemExit(1)

    # (C lines 1596-1603)
    T = C_cs_tomo_limber_table()

    n = redshift_spline_cluster.N_cs(ni, ns)
    if n < 0:
        return 0.0
    row = n*structs_cluster.cluster.richness_nbin + nl
    return limber_table_cluster_read(T, row, l)



# ============================================================================
# [SECTION] CLUSTER CLUSTERING: C_cc
# ============================================================================
#
# PHYSICAL DERIVATION & LOGIC FLOW (2503.13631 eqs 10, 20-21, 27-28)
#   1. Each cluster field of cluster bin ni and richness bin nl is its
#      biased density plus its magnification:
#        W_nl = b_nl W_c + C_c ep_mag W_mag,c
#   2. Limber (eq 10), auto redshift bin, every richness pair nl1 <= nl2:
#        C_cc(l) = int da (dchi/da)/f_K^2 W_nl1 W_nl2 P_NL(k, a)
#   3. The block covers cluster bins 0 .. cluster.cc_npowerspectra - 1
#      (the w_cc data vector: [z][nl1 <= nl2][theta]).

# number of richness pairs nl1 <= nl2 of a cluster bin
def cc_richness_npairs() -> int:
    """The number of richness pairs nl1 <= nl2 of a cluster bin.

    Translates: cosmolike/cosmo2D_cluster.c#cc_richness_npairs (3ab49b0)

    Returns:
      richness_nbin (richness_nbin + 1)/2
    """
    # (C line 1624; integer division of non-negative ints)
    return structs_cluster.cluster.richness_nbin*(structs_cluster.cluster.richness_nbin + 1)//2


def check_cluster_setup_cc() -> None:
    """Stop the program if cluster clustering is requested with cc_npowerspectra out of range.

    Translates: cosmolike/cosmo2D_cluster.c#check_cluster_setup_cc (3ab49b0)

    Returns:
      nothing
    """
    # (C lines 1630-1637)
    check_cluster_setup()
    if (structs_cluster.cluster.cc_npowerspectra <= 0 or
            structs_cluster.cluster.cc_npowerspectra > structs_cluster.cluster.zdist_nbin):
        log.log_fatal("cluster clustering requested but cc_npowerspectra = %d "
                      "(zdist_nbin = %d)", structs_cluster.cluster.cc_npowerspectra,
                      structs_cluster.cluster.zdist_nbin)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Core of every cluster-clustering C_l (the C_gg_tomo_limber_work design).
#
# Memory layout (padded to npts_max; unused entries are 0):
#   limber_weight          [cluster bin][node]
#   cluster_density        [cluster bin][richness][node]   b W_c
#   cluster_magnification  [cluster bin][richness][node]   C_c W_mag,c
#   p_matter               [cluster bin][l][node]          P_NL(k, a), or
#                          with apiv the separable linear spectrum
#                          (linear_power_at_nodes)
#
# Output: table[ni*npairs_richness + n][i] for cluster bin ni, richness
# pair n = (NL1_cc(n), NL2_cc(n)), multipole lx[i].
# ---------------------------------------------------------------------------
def C_cc_tomo_limber_work(cn_all: list, npts_max: int, lx: np.ndarray, ep_mag: np.ndarray, nell: int,
                          apiv: np.ndarray | None, table: np.ndarray) -> None:
    """The engine of every cluster-clustering C_l: all (cluster bin, richness pair) rows at all multipoles.

    Translates: cosmolike/cosmo2D_cluster.c#C_cc_tomo_limber_work (3ab49b0)

    Parameters:
      cn_all   - nodes per cluster bin [zdist_nbin]
      npts_max - largest node count over the bins
      lx       - multipoles (length nell)
      ep_mag   - l(l+1)/(l+1/2)^2 per multipole
      nell     - number of multipoles
      apiv     - None: P_NL; else the growth pivots of the separable linear spectrum
      table    - out [cc_npowerspectra*npairs][nell]

    Returns:
      nothing; table is written in place
    """
    # (C lines 1666-1669)
    nbin_cluster = structs_cluster.cluster.cc_npowerspectra
    nbin_richness = structs_cluster.cluster.richness_nbin
    npairs_richness = cc_richness_npairs()
    nrows = nbin_cluster*npairs_richness

    # --- 1. WARM-UP (single-threaded) --- (C line 1672)
    warmup_cluster_leg(cn_all, lx)

    # --- 2. RICHNESS PAIR LIST, read once outside the parallel regions ---
    # (C lines 1675-1690)
    richness1_of_pair = np.empty(npairs_richness, dtype=np.int32)  # a variable-length array
    richness2_of_pair = np.empty(npairs_richness, dtype=np.int32)  # a variable-length array
    for n in range(npairs_richness):
        richness1_of_pair[n] = redshift_spline_cluster.NL1_cc(n)
        richness2_of_pair[n] = redshift_spline_cluster.NL2_cc(n)

        if (richness1_of_pair[n] < 0 or
                richness1_of_pair[n] > nbin_richness - 1 or
                richness2_of_pair[n] < 0 or
                richness2_of_pair[n] > nbin_richness - 1):
            log.log_fatal("invalid cc richness pair %d: (%d, %d)",
                          n, richness1_of_pair[n], richness2_of_pair[n])
            raise SystemExit(1)

    # --- 3. ALLOCATION ---
    # (C line 1693)
    limber_weight = basics.malloc2d(nbin_cluster, npts_max)

    # One block for both cluster-leg kernels (see C_cs_tomo_limber_work):
    #   [0] b_nl W_c, [1] C_c W_mag,c  (cluster bin, richness, node)
    # (C lines 1697-1701)
    ncluster_leg = 2
    cluster_leg = basics.malloc4d(ncluster_leg,
                                  nbin_cluster, nbin_richness, npts_max)
    cluster_density = cluster_leg[0]
    cluster_magnification = cluster_leg[1]

    # (C lines 1703-1704)
    p_matter = basics.malloc3d(nbin_cluster, nell, npts_max)

    # (C lines 1706-1708)
    basics.zero2d(limber_weight, nbin_cluster, npts_max)
    basics.zero4d(cluster_leg, ncluster_leg, nbin_cluster, nbin_richness, npts_max)
    basics.zero3d(p_matter, nbin_cluster, nell, npts_max)

    # --- 4. NODE QUANTITIES AND SPECTRA --- (C lines 1711-1721)
    cluster_leg_at_nodes(cn_all, nbin_cluster, npts_max, limber_weight,
                         None, cluster_density, cluster_magnification)

    if apiv is None:
        nonlinear_power_at_nodes(cn_all, nbin_cluster, npts_max, lx, nell,
                                 p_matter)
    else:
        linear_power_at_nodes(cn_all, nbin_cluster, npts_max, lx, nell, apiv,
                              p_matter)

    # --- 5. LIMBER SUM: one row (cluster bin, richness pair) and one l ---
    # OpenMP: parallel for collapse(2) schedule(static) over (row, i) (C line 1724)
    # (C lines 1725-1754)
    for row in range(nrows):
        for i in range(nell):
            ni = row//npairs_richness
            n = row - ni*npairs_richness
            nl1 = richness1_of_pair[n]
            nl2 = richness2_of_pair[n]

            npts = cn_all[ni].npts
            ep = ep_mag[i]

            # local restrict pointers (the cosmo2D.c idiom); for nl1 = nl2 two
            # of them read the same row, which restrict allows (no writes)
            weight = limber_weight[ni]
            density1 = cluster_density[ni, nl1]
            density2 = cluster_density[ni, nl2]
            magnification1 = cluster_magnification[ni, nl1]
            magnification2 = cluster_magnification[ni, nl2]
            pnl = p_matter[ni, i]

            sum = 0.0
            # OpenMP: simd reduction(+:sum) (C line 1745); the sum runs in order
            for p in range(npts):
                cluster_leg1 = density1[p] + ep*magnification1[p]
                cluster_leg2 = density2[p] + ep*magnification2[p]

                sum += cluster_leg1*cluster_leg2*pnl[p]*weight[p]
            table[row, i] = sum

    # --- 6. RELEASE --- (C lines 1757-1759)
    # free(limber_weight): nothing in Python
    limber_weight = None
    # free(cluster_leg): nothing in Python
    cluster_leg = None
    # free(p_matter): nothing in Python
    p_matter = None


# ---------------------------------------------------------------------------
# Exact cluster-clustering C_l of every row (cluster bin ni, richness pair
# n) at nell multipoles: rows[ni*npairs_richness + n][i].
# ---------------------------------------------------------------------------
def C_cc_tomo_limber_batch_rows(ells: np.ndarray, nell: int, rows: np.ndarray) -> None:
    """The exact cluster-clustering C_l of every (cluster bin, richness pair) row at nell multipoles.

    Translates: cosmolike/cosmo2D_cluster.c#C_cc_tomo_limber_batch_rows (3ab49b0)

    Parameters:
      ells - multipoles (length nell; need not be integers)
      nell - number of multipoles
      rows - out [cc_npowerspectra*npairs_richness][nell]

    Returns:
      nothing; rows is written in place
    """
    # (C lines 1773-1777)
    if nell <= 0:
        log.log_fatal("nell = %d <= 0", nell)
        raise SystemExit(1)
    check_cluster_setup_cc()

    # (C line 1779)
    halo_cluster.cluster_warmup()

    # (C line 1781)
    with_foreground = int(0.0 != structs_cluster.cluster.magnification)

    # (C lines 1783-1784)
    cn_all = [None]*structs_cluster.cluster.zdist_nbin  # cosmo_nodes cn_all[cluster.zdist_nbin]
    npts_max = create_cosmo_nodes_cluster_all(cn_all, with_foreground)

    # The prefactor (C lines 1786-1789).
    ep_mag = basics.malloc1d(nell)
    for i in range(nell):
        ep_mag[i] = ell_prefactor_magnification(ells[i])

    # (C line 1791)
    C_cc_tomo_limber_work(cn_all, npts_max, ells, ep_mag, nell, None, rows)

    # (C lines 1793-1794)
    # free(ep_mag): nothing in Python
    ep_mag = None
    free_cosmo_nodes_cluster_all(cn_all)


# ---------------------------------------------------------------------------
# Public batch: out[ni][n][i] = C_cc(ells[i]) of cluster bin ni and
# richness pair n = (NL1_cc(n), NL2_cc(n)) (out: malloc3d by the caller).
# ---------------------------------------------------------------------------
def C_cc_tomo_limber_nointerp_ells(ells: np.ndarray, nell: int, out: np.ndarray) -> None:
    """The exact cluster-clustering C_l of every cluster bin and richness pair at the nell multipoles ells.

    Translates: cosmolike/cosmo2D_cluster.c#C_cc_tomo_limber_nointerp_ells (3ab49b0)

    Parameters:
      ells - multipoles (length nell)
      nell - number of multipoles
      out  - out [cc_npowerspectra][npairs_richness][nell], written in place

    Returns nothing.
    """
    # Checks and block size (C lines 1808-1812).
    check_cluster_setup_cc()

    nbin_cluster = structs_cluster.cluster.cc_npowerspectra
    npairs_richness = cc_richness_npairs()
    nrows = nbin_cluster*npairs_richness

    # The exact batch, copied into the caller's layout (C lines 1814-1825).
    rows = basics.malloc2d(nrows, nell)

    C_cc_tomo_limber_batch_rows(ells, nell, rows)

    for ni in range(nbin_cluster):
        for n in range(npairs_richness):
            for i in range(nell):
                out[ni, n, i] = rows[ni*npairs_richness + n, i]
    # free(rows): nothing in Python
    rows = None


# ---------------------------------------------------------------------------
# The cached cluster-clustering table (exact at N_ell nodes for the BAO
# wiggles, spline onto the dense grid).
# ---------------------------------------------------------------------------
# static limber_table_cluster table (C line 1835): static storage, zero
# (NULL) fields.
_C_cc_tomo_limber_table_table = limber_table_cluster()


def C_cc_tomo_limber_table() -> "limber_table_cluster":
    """The cached cluster-clustering table, brought up to date on its keys.

    Translates: cosmolike/cosmo2D_cluster.c#C_cc_tomo_limber_table (3ab49b0)

    Returns:
      the static table (limber_table_cluster)
    """
    table = _C_cc_tomo_limber_table_table

    # Checks and keys (C lines 1837-1840).
    check_cluster_setup_cc()

    keys = np.zeros(CLUSTER_NKEYS_MAX, dtype=np.uint64)  # uint64_t keys[CLUSTER_NKEYS_MAX] (declared without a value)
    nkeys = cluster_keys_cc(keys)

    # Block size and the update (C lines 1842-1848).
    nrows = structs_cluster.cluster.cc_npowerspectra*cc_richness_npairs()
    smooth_in_ln_ell = 0  # BAO wiggles: exact grid N_ell nodes

    limber_table_cluster_update(table, nrows, smooth_in_ln_ell, keys, nkeys,
                                C_cc_tomo_limber_batch_rows)

    return table


# ---------------------------------------------------------------------------
# Row of (cluster bin ni, richness pair nl1, nl2) in the cc block; the
# spectrum is symmetric in the richness pair, so the order is free.
# ---------------------------------------------------------------------------
def cc_row(nl1: int, nl2: int, ni: int) -> int:
    """The row of cluster bin ni and richness pair (nl1, nl2) in the cc block, in either order of the pair.

    Translates: cosmolike/cosmo2D_cluster.c#cc_row (3ab49b0)

    Parameters:
      nl1, nl2 - richness bins
      ni       - cluster redshift bin

    Returns:
      ni*npairs_richness + n, n the richness pair (nl_low, nl_high)
    """
    # Order the pair (C lines 1858-1863).
    nl_low = nl1
    nl_high = nl2
    if nl1 > nl2:
        nl_low = nl2
        nl_high = nl1

    # The pair index and the row (C lines 1865-1870).
    n = redshift_spline_cluster.N_cc_richness(nl_low, nl_high)
    if n < 0 or n > cc_richness_npairs() - 1:
        log.log_fatal("(nl1, nl2) = (%d, %d) is not a cc richness pair", nl1, nl2)
        raise SystemExit(1)
    return ni*cc_richness_npairs() + n


# ---------------------------------------------------------------------------
# C_cc at multipole l for richness bins (nl1, nl2) in cluster bin ni, read
# from the cached table.
# ---------------------------------------------------------------------------
def C_cc_tomo_limber(l: float, nl1: int, nl2: int, ni: int) -> float:
    """C_cc at multipole l for richness bins (nl1, nl2) in cluster bin ni, read from the cached table.

    Translates: cosmolike/cosmo2D_cluster.c#C_cc_tomo_limber (3ab49b0)

    Parameters:
      l   - multipole
      nl1 - first richness bin
      nl2 - second richness bin
      ni  - cluster redshift bin (0 .. cc_npowerspectra-1)

    Returns:
      C_cc(l)
    """
    # Checks (C lines 1885-1894).
    check_cluster_setup_cc()

    if (nl1 < 0 or nl1 > structs_cluster.cluster.richness_nbin - 1 or
            nl2 < 0 or nl2 > structs_cluster.cluster.richness_nbin - 1 or
            ni < 0 or ni > structs_cluster.cluster.cc_npowerspectra - 1):
        log.log_fatal("error in selecting bin number (nl1, nl2, ni) = (%d, %d, %d)",
                      nl1, nl2, ni)
        raise SystemExit(1)

    # The table and the read (C lines 1896-1898).
    T = C_cc_tomo_limber_table()

    return limber_table_cluster_read(T, cc_row(nl1, nl2, ni), l)


# ============================================================================
# [SECTION] CLUSTER-GALAXY CLUSTERING: C_cg
# ============================================================================
#
# PHYSICAL DERIVATION & LOGIC FLOW (2503.13631 eqs 7, 9, 10, 20-21, 27-28)
#   1. cluster leg (bin ni, richness nl): b_nl W_c + C_c ep_mag W_mag,c
#   2. galaxy leg (lens bin ng = ZG_cg(n)), exactly cosmo2D.c's lens side:
#        b_1 W_gal + ep_mag b_mag W_mag     (gb1, gbmag, W_gal, W_mag)
#   3. Limber (eq 10):
#        C_cg(l) = int da (dchi/da)/f_K^2 [cluster leg] [galaxy leg] P_NL
#   4. Range: the cluster leg vanishes behind the cluster bin (both W_c and
#      the lensing efficiency g_c), so the cluster panels (support +
#      foreground) cover every nonzero integrand, the galaxy tails and the
#      galaxy magnification included.

def check_cluster_setup_cg() -> None:
    """Stop unless the cluster bins, the cg pairs, and the lens bins are set.

    Translates: cosmolike/cosmo2D_cluster.c#check_cluster_setup_cg (3ab49b0)

    Returns nothing.
    """
    # The checks (C lines 1920-1930).
    check_cluster_setup()
    if structs_cluster.cluster.cg_npowerspectra <= 0:
        log.log_fatal("cluster-galaxy clustering requested but cg_npowerspectra = %d",
                      structs_cluster.cluster.cg_npowerspectra)
        raise SystemExit(1)
    if structs.redshift.clustering_nbin <= 0:
        log.log_fatal("cluster-galaxy clustering requested but clustering_nbin = %d",
                      structs.redshift.clustering_nbin)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Core of every cluster-galaxy C_l.
#
# Memory layout (padded to npts_max; unused entries are 0):
#   limber_weight          [cluster bin][node]
#   cluster_density        [cluster bin][richness][node]   b W_c
#   cluster_magnification  [cluster bin][richness][node]   C_c W_mag,c
#   galaxy_density         [cg pair][node]   b_1 W_gal     (on the nodes of
#   galaxy_magnification   [cg pair][node]   b_mag W_mag    the pair's
#                                                            cluster bin)
#   p_nonlinear            [cluster bin][l][node]          P_NL(k, a)
#
# Output: table[n*richness_nbin + nl][i] for cg pair n = (ZC_cg(n),
# ZG_cg(n)), richness bin nl, multipole lx[i].
# ---------------------------------------------------------------------------
def C_cg_tomo_limber_work(cn_all: list, npts_max: int, lx: np.ndarray, ep_mag: np.ndarray, nell: int,
                          apiv: np.ndarray | None, table: np.ndarray) -> None:
    """Core of every cluster-galaxy C_l: node quantities once per (bin, node), spectra once per (bin, l, node), then
    one sum over the nodes per (row, l).

    Translates: cosmolike/cosmo2D_cluster.c#C_cg_tomo_limber_work (3ab49b0)

    Parameters:
      cn_all   - nodes per cluster bin [zdist_nbin] (cosmo_nodes)
      npts_max - largest node count over the bins
      lx       - multipoles (length nell)
      ep_mag   - l(l+1)/(l+1/2)^2 per multipole
      nell     - number of multipoles
      apiv     - None: P_NL; else the growth pivots of the separable linear spectrum
      table    - out [cg_npowerspectra*richness_nbin][nell], written in place

    Returns nothing.
    """
    # Sizes (C lines 1960-1964).
    nbin_cluster = structs_cluster.cluster.zdist_nbin
    nbin_richness = structs_cluster.cluster.richness_nbin
    nbin_lens = structs.redshift.clustering_nbin
    npairs = structs_cluster.cluster.cg_npowerspectra
    nrows = npairs*nbin_richness

    # --- 1. WARM-UP (single-threaded) --- (C lines 1966-1979)
    warmup_cluster_leg(cn_all, lx)
    if True:  # a C block scope
        cn = cn_all[0]

        a = cn.data[CN_A, 0]
        fK = cn.data[CN_FK, 0]
        hoverh0 = cn.data[CN_HOVERH0, 0]

        radial_weights.W_gal(a, 0, hoverh0)
        radial_weights.W_mag(a, fK, 0)
        bias.gb1(0.1, 0)
        bias.gbmag(0.1, 0)

    # --- 2. PAIR LIST, read once outside the parallel regions --- (C lines 1981-1997)
    cluster_bin_of_pair = np.empty(npairs, dtype=np.int32)  # int cluster_bin_of_pair[npairs]
    lens_bin_of_pair = np.empty(npairs, dtype=np.int32)  # int lens_bin_of_pair[npairs]
    for n in range(npairs):
        cluster_bin_of_pair[n] = redshift_spline_cluster.ZC_cg(n)
        lens_bin_of_pair[n] = redshift_spline_cluster.ZG_cg(n)

        if (cluster_bin_of_pair[n] < 0 or
                cluster_bin_of_pair[n] > nbin_cluster - 1 or
                lens_bin_of_pair[n] < 0 or
                lens_bin_of_pair[n] > nbin_lens - 1):
            log.log_fatal("invalid cg pair %d: (cluster, lens) = (%d, %d)",
                          n, cluster_bin_of_pair[n], lens_bin_of_pair[n])
            raise SystemExit(1)

    # --- 3. ALLOCATION --- (C lines 1999-2024)
    limber_weight = basics.malloc2d(nbin_cluster, npts_max)

    # One block for both cluster-leg kernels (see C_cs_tomo_limber_work):
    #   [0] b_nl W_c, [1] C_c W_mag,c  (cluster bin, richness, node)
    ncluster_leg = 2
    cluster_leg = basics.malloc4d(ncluster_leg,
                                  nbin_cluster, nbin_richness, npts_max)
    cluster_density = cluster_leg[0]
    cluster_magnification = cluster_leg[1]

    # and one for the galaxy leg:
    #   [0] b1 W_gal, [1] b_mag W_mag  (cg pair, node)
    ngalaxy_leg = 2
    galaxy_leg = basics.malloc3d(ngalaxy_leg, npairs, npts_max)
    galaxy_density = galaxy_leg[0]
    galaxy_magnification = galaxy_leg[1]

    p_matter = basics.malloc3d(nbin_cluster, nell, npts_max)

    basics.zero2d(limber_weight, nbin_cluster, npts_max)
    basics.zero4d(cluster_leg, ncluster_leg, nbin_cluster, nbin_richness, npts_max)
    basics.zero3d(galaxy_leg, ngalaxy_leg, npairs, npts_max)
    basics.zero3d(p_matter, nbin_cluster, nell, npts_max)

    # --- 4. NODE QUANTITIES: cluster leg, galaxy leg --- (C lines 2026-2058)
    cluster_leg_at_nodes(cn_all, nbin_cluster, npts_max, limber_weight,
                         None, cluster_density, cluster_magnification)

    # OpenMP: parallel for collapse(2) schedule(static) over (n, p) (C line 2030)
    for n in range(npairs):
        for p in range(npts_max):
            ni = int(cluster_bin_of_pair[n])
            ng = int(lens_bin_of_pair[n])

            cn = cn_all[ni]
            if p >= cn.npts:
                continue  # padding node

            a = cn.data[CN_A, p]
            z = 1.0/a - 1.0
            fK = cn.data[CN_FK, p]
            hoverh0 = cn.data[CN_HOVERH0, p]

            galaxy_density[n, p] = radial_weights.W_gal(a, ng, hoverh0)*bias.gb1(z, ng)
            galaxy_magnification[n, p] = radial_weights.W_mag(a, fK, ng)*bias.gbmag(z, ng)

    if apiv is None:
        nonlinear_power_at_nodes(cn_all, nbin_cluster, npts_max, lx, nell,
                                 p_matter)
    else:
        linear_power_at_nodes(cn_all, nbin_cluster, npts_max, lx, nell, apiv,
                              p_matter)

    # --- 5. LIMBER SUM: one row (pair, richness) and one l per task --- (C lines 2060-2089)
    # OpenMP: parallel for collapse(2) schedule(static) over (row, i) (C line 2061)
    for row in range(nrows):
        for i in range(nell):
            n = row//nbin_richness
            nl = row - n*nbin_richness
            ni = int(cluster_bin_of_pair[n])

            npts = cn_all[ni].npts
            ep = ep_mag[i]

            # local restrict pointers (the cosmo2D.c idiom)
            weight = limber_weight[ni]
            density = cluster_density[ni, nl]
            magnification = cluster_magnification[ni, nl]
            gal_density = galaxy_density[n]
            gal_magnif = galaxy_magnification[n]
            pnl = p_matter[ni, i]

            sum = 0.0
            # OpenMP: simd reduction(+:sum) (C line 2080); the Python adds in order of p
            for p in range(npts):
                cluster_leg = density[p] + ep*magnification[p]
                galaxy_leg = gal_density[p] + ep*gal_magnif[p]

                sum += cluster_leg*galaxy_leg*pnl[p]*weight[p]
            table[row, i] = sum

    # --- 6. RELEASE --- (C lines 2091-2095)
    # free(limber_weight), free(cluster_leg), free(galaxy_leg), free(p_matter): nothing in Python
    limber_weight = None
    cluster_leg = None
    galaxy_leg = None
    p_matter = None


# ---------------------------------------------------------------------------
# Exact cluster-galaxy C_l of every row (cg pair n, richness nl) at nell
# multipoles: rows[n*richness_nbin + nl][i].
# ---------------------------------------------------------------------------
def C_cg_tomo_limber_batch_rows(ells: np.ndarray, nell: int, rows: np.ndarray) -> None:
    """Exact cluster-galaxy C_l of every row (cg pair n, richness nl) at nell multipoles: nodes, prefactors, work
    function.

    Translates: cosmolike/cosmo2D_cluster.c#C_cg_tomo_limber_batch_rows (3ab49b0)

    Parameters:
      ells - multipoles (length nell; need not be integers)
      nell - number of multipoles
      rows - out [cg_npowerspectra*richness_nbin][nell], written in place

    Returns nothing.
    """
    # Checks and warm-up (C lines 2109-2115).
    if nell <= 0:
        log.log_fatal("nell = %d <= 0", nell)
        raise SystemExit(1)
    check_cluster_setup_cg()

    halo_cluster.cluster_warmup()

    # The nodes (C lines 2117-2120).
    with_foreground = 1 if (0.0 != structs_cluster.cluster.magnification) else 0

    cn_all = [None] * structs_cluster.cluster.zdist_nbin  # cosmo_nodes cn_all[cluster.zdist_nbin]
    npts_max = create_cosmo_nodes_cluster_all(cn_all, with_foreground)

    # The prefactors and the work function (C lines 2122-2130).
    ep_mag = basics.malloc1d(nell)
    for i in range(nell):
        ep_mag[i] = ell_prefactor_magnification(ells[i])

    C_cg_tomo_limber_work(cn_all, npts_max, ells, ep_mag, nell, None, rows)

    # free(ep_mag): nothing in Python
    ep_mag = None
    free_cosmo_nodes_cluster_all(cn_all)


# ---------------------------------------------------------------------------
# Public batch: out[n][nl][i] = C_cg(ells[i]) of cg pair n = (ZC_cg(n),
# ZG_cg(n)) and richness bin nl (out: malloc3d by the caller).
# ---------------------------------------------------------------------------
def C_cg_tomo_limber_nointerp_ells(ells: np.ndarray, nell: int, out: np.ndarray) -> None:
    """The exact cluster-galaxy C_l of every cg pair and richness bin at the nell multipoles ells.

    Translates: cosmolike/cosmo2D_cluster.c#C_cg_tomo_limber_nointerp_ells (3ab49b0)

    Parameters:
      ells - multipoles (length nell)
      nell - number of multipoles
      out  - out [cg_npowerspectra][richness_nbin][nell], written in place

    Returns nothing.
    """
    # Checks and block size (C lines 2144-2148).
    check_cluster_setup_cg()

    nbin_richness = structs_cluster.cluster.richness_nbin
    npairs = structs_cluster.cluster.cg_npowerspectra
    nrows = npairs*nbin_richness

    # The exact batch, copied into the caller's layout (C lines 2150-2161).
    rows = basics.malloc2d(nrows, nell)

    C_cg_tomo_limber_batch_rows(ells, nell, rows)

    for n in range(npairs):
        for nl in range(nbin_richness):
            for i in range(nell):
                out[n, nl, i] = rows[n*nbin_richness + nl, i]
    # free(rows): nothing in Python
    rows = None


# ---------------------------------------------------------------------------
# The cached cluster-galaxy table (exact at N_ell nodes for the BAO
# wiggles, spline onto the dense grid).
# ---------------------------------------------------------------------------
# static limber_table_cluster table (C line 2171): static storage, zero
# (NULL) fields.
_C_cg_tomo_limber_table_table = limber_table_cluster()


def C_cg_tomo_limber_table() -> "limber_table_cluster":
    """The cached cluster-galaxy table, brought up to date on its keys.

    Translates: cosmolike/cosmo2D_cluster.c#C_cg_tomo_limber_table (3ab49b0)

    Returns:
      the static table (limber_table_cluster)
    """
    table = _C_cg_tomo_limber_table_table

    # Checks and keys (C lines 2173-2176).
    check_cluster_setup_cg()

    keys = np.zeros(CLUSTER_NKEYS_MAX, dtype=np.uint64)  # uint64_t keys[CLUSTER_NKEYS_MAX] (declared without a value)
    nkeys = cluster_keys_cg(keys)

    # Block size and the update (C lines 2178-2184).
    nrows = structs_cluster.cluster.cg_npowerspectra*structs_cluster.cluster.richness_nbin
    smooth_in_ln_ell = 0  # BAO wiggles: exact grid N_ell nodes

    limber_table_cluster_update(table, nrows, smooth_in_ln_ell, keys, nkeys,
                                C_cg_tomo_limber_batch_rows)

    return table


# ---------------------------------------------------------------------------
# C_cg at multipole l for richness bin nl, cluster bin ni, lens bin ng,
# read from the cached table. 0 for a (ni, ng) outside the pair list.
# ---------------------------------------------------------------------------
def C_cg_tomo_limber(l: float, nl: int, ni: int, ng: int) -> float:
    """C_cg at multipole l for richness bin nl, cluster bin ni, lens bin ng, read from the cached table.

    Translates: cosmolike/cosmo2D_cluster.c#C_cg_tomo_limber (3ab49b0)

    Parameters:
      l  - multipole
      nl - richness bin
      ni - cluster redshift bin
      ng - lens (galaxy) redshift bin

    Returns:
      C_cg(l); 0 for a (ni, ng) outside the pair list
    """
    # Checks (C lines 2199-2208).
    check_cluster_setup_cg()

    if (nl < 0 or nl > structs_cluster.cluster.richness_nbin - 1 or
            ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1 or
            ng < 0 or ng > structs.redshift.clustering_nbin - 1):
        log.log_fatal("error in selecting bin number (nl, ni, ng) = (%d, %d, %d)",
                      nl, ni, ng)
        raise SystemExit(1)

    # The table, the pair, and the read (C lines 2210-2217).
    T = C_cg_tomo_limber_table()

    n = redshift_spline_cluster.N_cg(ni, ng)
    if n < 0:
        return 0.0
    row = n*structs_cluster.cluster.richness_nbin + nl
    return limber_table_cluster_read(T, row, l)


# ============================================================================
# [SECTION] BIN-AVERAGED LEGENDRE KERNELS (private copies of cosmo2D.c's)
# ============================================================================
#
# The real-space statistics are full-sky Legendre sums, averaged over each
# angular bin (the theta binning of the galaxy statistics: Ntable.Ntheta
# log bins in [Ntable.vt[RANGE_MIN], Ntable.vt[RANGE_MAX]], set_bin_average of basics.c):
#
#   spin 0 (w_cc, w_cg; eq 11, the w_gg_tomo kernel):
#     w(theta_i) = sum_l Pl0[i][l] C_l
#     Pl0[i][l]  = [P_{l+1}(xmin) - P_{l+1}(xmax) - P_{l-1}(xmin)
#                   + P_{l-1}(xmax)] / (4 pi (xmin - xmax))
#     from int P_l dx = [P_{l+1} - P_{l-1}]/(2l+1): the (2l+1) of the
#     antiderivative cancels the (2l+1)/(4 pi) of the Legendre series.
#
#   spin 2 (gamma_t of clusters; eq 12, the w_gammat_tomo kernel):
#     gamma_t(theta_i) = sum_l Pl2[i][l] C_l
#     Pl2[i][l] = (2l+1)/(4 pi l(l+1)(xmin - xmax))
#                 [ (l + 2/(2l+1)) (P_{l-1}(xmin) - P_{l-1}(xmax))
#                 + (2 - l) (xmin P_l(xmin) - xmax P_l(xmax))
#                 - 2/(2l+1) (P_{l+1}(xmin) - P_{l+1}(xmax)) ]
#     the bin average of P_l^2(x) = 2x P_l'(x) - l(l+1) P_l(x) (derivation
#     in cosmo2D.c's w_gammat_tomo).
#
# xmin = cos(theta_min) > xmax = cos(theta_max) (names track theta). The
# Legendre edge values are needed at l + 1 for l up to LMAX - 1, so the
# edge arrays hold LMAX + 1 entries (l = 0 .. LMAX).

# ---------------------------------------------------------------------------
# Pl[Ntheta][LMAX] of the given spin (0 or 2), l = 0 set to 0.
#
# Cache invalidation: rebuilt when Ntable.random, Ntable.Ntheta or
# Ntable.LMAX change. Call outside parallel regions.
# ---------------------------------------------------------------------------
# Static locals of legendre_kernel_cluster (C lines 2258-2261).
_legendre_kernel_cluster_Pl = [None, None]  # [0]: spin 0, [1]: spin 2
_legendre_kernel_cluster_cache_ntable = np.zeros(2, dtype=np.uint64)
_legendre_kernel_cluster_ntheta_built = np.zeros(2, dtype=np.int32)
_legendre_kernel_cluster_lmax_built = np.zeros(2, dtype=np.int32)


def legendre_kernel_cluster(spin: int) -> np.ndarray:
    """The bin-averaged Legendre kernel Pl[Ntheta][LMAX] of the given spin (0 or 2), l = 0 set to 0, cached.

    Translates: cosmolike/cosmo2D_cluster.c#legendre_kernel_cluster (3ab49b0)

    Parameters:
      spin - 0 (w_cc, w_cg) or 2 (gamma_t of clusters)

    Returns:
      the static kernel Pl[ntheta][lmax]
    """
    Pl = _legendre_kernel_cluster_Pl
    cache_ntable = _legendre_kernel_cluster_cache_ntable
    ntheta_built = _legendre_kernel_cluster_ntheta_built
    lmax_built = _legendre_kernel_cluster_lmax_built

    # The kind of kernel (C lines 2263-2270).
    kind = 0
    if 2 == spin:
        kind = 1
    elif 0 != spin:
        log.log_fatal("spin = %d not supported (0 or 2)", spin)
        raise SystemExit(1)

    if (Pl[kind] is None or
            basics.fdiff2(cache_ntable[kind], structs.Ntable.random) or
            ntheta_built[kind] != structs.Ntable.Ntheta or
            lmax_built[kind] != structs.Ntable.LMAX):
        # Sizes and the kernel's allocation (C lines 2277-2285).
        ntheta = structs.Ntable.Ntheta
        lmax = structs.Ntable.LMAX
        lmin = 1

        if Pl[kind] is not None:
            Pl[kind] = None  # free(Pl[kind]): nothing in Python
        Pl[kind] = basics.malloc2d(ntheta, lmax)
        kernel = Pl[kind]

        # Legendre polynomials at the bin edges, l = 0 .. LMAX (C lines 2287-2290)
        P = basics.malloc3d(2, ntheta, lmax + 1)
        Pmin = P[0]
        Pmax = P[1]

        # The bin edges (C lines 2292-2299).
        xmin = np.empty(ntheta)  # double xmin[ntheta]
        xmax = np.empty(ntheta)  # double xmax[ntheta]
        for i in range(ntheta):
            # serial: the first call initializes set_bin_average's statics
            r = basics.set_bin_average(i, 0)
            xmin[i] = r.xmin
            xmax[i] = r.xmax

        # The edge values (C lines 2301-2308).
        # OpenMP: parallel for collapse(2) schedule(static) over (i, l) (C line 2301)
        for i in range(ntheta):
            for l in range(lmax + 1):
                r = basics.set_bin_average(i, l)
                Pmin[i, l] = r.Pmin
                Pmax[i, l] = r.Pmax

        # no monopole in the sums (C lines 2310-2313)
        for i in range(ntheta):
            kernel[i, 0] = 0.0

        # The kernel of each spin (C lines 2315-2343).
        if 0 == kind:
            # OpenMP: parallel for collapse(2) schedule(static) over (i, l) (C line 2316)
            for i in range(ntheta):
                for l in range(lmin, lmax):
                    norm = (1.0/(xmin[i] - xmax[i]))*(1.0/(4.0*math.pi))
                    kernel[i, l] = norm*(Pmin[i, l + 1] - Pmax[i, l + 1]
                                         - Pmin[i, l - 1] + Pmax[i, l - 1])
        else:
            # OpenMP: parallel for collapse(2) schedule(static) over (i, l) (C line 2326)
            for i in range(ntheta):
                for l in range(lmin, lmax):
                    ll = float(l)

                    # (2l+1)/(4 pi l (l+1)): Legendre norm x single spin-2 field
                    prefactor = \
                        (2.0*ll + 1.0)/(4.0*math.pi*ll*(ll + 1.0)*(xmin[i] - xmax[i]))

                    term_lm1 = \
                        (ll + 2.0/(2.0*ll + 1.0))*(Pmin[i, l - 1] - Pmax[i, l - 1])
                    term_l = \
                        (2.0 - ll)*(xmin[i]*Pmin[i, l] - xmax[i]*Pmax[i, l])
                    term_lp1 = \
                        2.0/(2.0*ll + 1.0)*(Pmin[i, l + 1] - Pmax[i, l + 1])

                    kernel[i, l] = prefactor*(term_lm1 + term_l - term_lp1)

        # Release and stamp (C lines 2345-2350).
        # free(P): nothing in Python
        P = None

        cache_ntable[kind] = structs.Ntable.random
        ntheta_built[kind] = ntheta
        lmax_built[kind] = lmax
    return Pl[kind]


# ============================================================================
# [SECTION] NON-LIMBER w_cc AND w_cg (FFTLog WITH THE FKEM SPLIT)
# ============================================================================
#
# PHYSICAL DERIVATION & LOGIC FLOW (the C_cl_tomo / C_gs_tomo design of
# cosmo2D.c; Fang, Krause, Eifler & MacCrann 2020, arXiv 1911.11947)
#   1. Below limits.LMAX_NOLIMBER the Limber spectra of this file miss two
#      effects of the cluster and galaxy fields on large angular scales:
#      the exact projection (a spherical Bessel function j_l(k chi) in
#      each leg instead of Limber's single k = (l + 1/2)/f_K) and the
#      redshift-space distortions (the Kaiser term, -f d^2 j_l/dx^2, of
#      every leg). In the Cardinal setup of the lighthouse comparison the
#      two together move w_cg and w_cc of the 0.55-0.65 bin by 45% at
#      177 arcmin; the Limber-only data vector misses them.
#   2. Radial rows on the log-chi grid of C_cl_tomo (the grid in Mpc, the
#      rows' own chi in c/H0, as there), three slots each:
#        cluster row (cluster bin ni, richness nl):
#          [0] density        chi n_c(z) D(a) (H/H0) b_nl(a)
#          [1] RSD           -chi n_c(z) D(a) (H/H0) f(a)
#          [2] magnification  W_mag,c D(a) / (f_K (c/H0)^2)
#        lens row (lens bin ng, w_cg only): the rows of C_cl_tomo,
#          with gb1 for b, W_mag and gbmag for the magnification
#      n_c = nz_cluster (the radial kernel of every cluster spectrum),
#      b_nl = bcl_richness, D and f from growfac_all.
#   3. Phase 1 (cfftlog_ells_p1) transforms every active slot once;
#      phase 2 (cfftlog_ells_p2) gives the projected slots Fy at each
#      multipole of a block of 16. Per leg
#        F = Fy[0] + Fy[1] + C l(l+1) Fy[2]/y^2,
#      C = C_c (cluster.magnification) or gbmag of the lens bin, and
#        C^fft_l = (2/pi) dlnk sum_q F_1 F_2 k^3 P_lin(k, a_piv)/D(a_piv)^2,
#      with separable growth anchored at the mean redshift of the cluster
#      kernel, a_piv = 1/(1 + zbar_ni) (cluster_pivot_a).
#   4. FKEM split: C_l = C^fft_l + C^Limber_l(P_NL) - C^Limber_l(P_lin,sep).
#      The two Limber terms are this file's Limber spectra (density and
#      magnification, no RSD) with the nonlinear and with the same
#      separable linear spectrum, so the density and magnification parts
#      of C^fft cancel against C^Limber(P_lin,sep) at high l, and the RSD
#      of step 3 is the only RSD term (as in lighthouse, whose Limber
#      cluster spectra carry no RSD either).
#   5. Early exit per output row: at the last multipole of each block,
#      once |C_l/C^Limber_l(P_NL) - 1| < tol the row keeps the Limber
#      values from the next multipole on. A row that never converges
#      switches at LMAX_NOLIMBER.
#   Every richness pair is computed from its own rows. Lighthouse instead
#   computes the first richness pair of each redshift bin and rescales it
#   by b(nl1) b(nl2)/b(0)^2 at the bin midpoint for the others
#   (Cell_memorized in clusters_DES_nonlimber.c), so its cross-richness
#   pairs differ from these by that approximation.

CLUSTER_NL_CC = 0  # statistic of C_cluster_nonlimber_core: w_cc (C line 2407)
CLUSTER_NL_CG = 1  # w_cg (C line 2408)


# ---------------------------------------------------------------------------
# next_fft_size of cosmo2D.c (static there): the smallest m >= n whose only
# prime factors are 2, 3, 5 and 7, the sizes FFTW transforms fastest.
# ---------------------------------------------------------------------------
def next_fft_size_cluster(n: int) -> int:
    """The smallest m >= n whose only prime factors are 2, 3, 5, and 7.

    Translates: cosmolike/cosmo2D_cluster.c#next_fft_size_cluster (3ab49b0)

    Parameters:
      n - minimum acceptable transform size

    Returns:
      the smallest such m
    """
    # Divide out the small primes; step n until nothing else is left (C lines 2416-2426).
    # (m is positive here, so C's truncating division is Python's //.)
    while True:
        m = n
        while m % 2 == 0: m //= 2
        while m % 3 == 0: m //= 3
        while m % 5 == 0: m //= 5
        while m % 7 == 0: m //= 7
        if m == 1:
            return n
        n += 1


# ---------------------------------------------------------------------------
# Growth pivot of each cluster bin: a_piv = 1/(1 + zbar), zbar the mean
# redshift of the bin's radial kernel nz_cluster (richness bin 0: the
# volume kernel is the same for every richness bin), by the trapezoid rule
# on 512 points of the support. The analog of zmean(lens bin) in
# C_cl_tomo: the separable growth D(z)/D(z_piv) is exact at the pivot.
# ---------------------------------------------------------------------------
def cluster_pivot_a(apiv: np.ndarray) -> None:
    """The growth pivot a_piv = 1/(1 + zbar) of each cluster bin, zbar the trapezoid mean of nz_cluster(z, ni, 0).

    Translates: cosmolike/cosmo2D_cluster.c#cluster_pivot_a (3ab49b0)

    Parameters:
      apiv - out [zdist_nbin], written in place

    Returns nothing.
    """
    # The trapezoid mean over the support of each bin (C lines 2441-2460).
    npts = 512
    for ni in range(structs_cluster.cluster.zdist_nbin):
        z0 = 1.0/redshift_spline_cluster.amax_cluster(ni) - 1.0
        z1 = 1.0/redshift_spline_cluster.amin_cluster(ni) - 1.0
        dz = (z1 - z0)/(npts - 1)
        num = 0.0
        den = 0.0
        for j in range(npts):
            z = z0 + j*dz
            w = ((0.5 if (0 == j or npts - 1 == j) else 1.0) *
                 redshift_spline_cluster.nz_cluster(z, ni, 0))
            num += w*z
            den += w
        if not (den > 0.0):
            log.log_fatal("cluster bin %d: empty radial kernel", ni)
            raise SystemExit(1)
        apiv[ni] = 1.0/(1.0 + num/den)


# ---------------------------------------------------------------------------
# Limber terms of the FKEM split (step 4) at the multipoles ells: the full
# model with P_NL (rows_nl) and with the separable linear spectrum of the
# FFTLog term (rows_lin), rows in the order of the statistic's Limber
# table. The nodes are those of the Limber path (with the magnification
# foreground when C_c != 0), so rows_nl equals the exact Limber values.
# ---------------------------------------------------------------------------
def cluster_limber_split_rows(stat: int, ells: np.ndarray, nell: int, apiv: np.ndarray, rows_nl: np.ndarray,
                              rows_lin: np.ndarray) -> None:
    """The two Limber terms of the FKEM split at the multipoles ells: with P_NL (rows_nl) and with the separable
    linear spectrum of pivots apiv (rows_lin).

    Translates: cosmolike/cosmo2D_cluster.c#cluster_limber_split_rows (3ab49b0)

    Parameters:
      stat     - CLUSTER_NL_CC or CLUSTER_NL_CG
      ells     - multipoles (length nell)
      nell     - number of multipoles
      apiv     - growth pivot of each cluster bin
      rows_nl  - out [nrows][nell], written in place
      rows_lin - out [nrows][nell], written in place

    Returns nothing.
    """
    # Warm-up and the nodes (C lines 2480-2485).
    halo_cluster.cluster_warmup()

    with_foreground = 1 if (0.0 != structs_cluster.cluster.magnification) else 0

    cn_all = [None] * structs_cluster.cluster.zdist_nbin  # cosmo_nodes cn_all[cluster.zdist_nbin]
    npts_max = create_cosmo_nodes_cluster_all(cn_all, with_foreground)

    # The prefactors (C lines 2487-2490).
    ep_mag = basics.malloc1d(nell)
    for i in range(nell):
        ep_mag[i] = ell_prefactor_magnification(ells[i])

    # The two work calls of the statistic (C lines 2492-2499).
    if CLUSTER_NL_CC == stat:
        C_cc_tomo_limber_work(cn_all, npts_max, ells, ep_mag, nell, None, rows_nl)
        C_cc_tomo_limber_work(cn_all, npts_max, ells, ep_mag, nell, apiv, rows_lin)
    else:
        C_cg_tomo_limber_work(cn_all, npts_max, ells, ep_mag, nell, None, rows_nl)
        C_cg_tomo_limber_work(cn_all, npts_max, ells, ep_mag, nell, apiv, rows_lin)

    # Release (C lines 2501-2502).
    # free(ep_mag): nothing in Python
    ep_mag = None
    free_cosmo_nodes_cluster_all(cn_all)


# ---------------------------------------------------------------------------
# The FFTLog machinery of the non-Limber cluster spectra (steps 2-5 of the
# section header) for one statistic, on blocks of 16 multipoles from 0 to
# LMAX_NOLIMBER - 1.
#
# Radial rows: cluster rows ni*richness_nbin + nl for every cluster bin and
# richness bin, then one lens row per lens bin (w_cg only; inactive for
# w_cc). Output rows follow the Limber tables: w_cc row
# ni*npairs_richness + n (richness pair n = (NL1_cc(n), NL2_cc(n))), w_cg
# row n*richness_nbin + nl (cg pair n = (ZC_cg(n), ZG_cg(n))).
#
# Cache invalidation: the chi grid, the work arrays and the FFTLog
# configuration rebuild when Ntable.random or the number of radial rows
# changes. Kernels and transforms are recomputed at every call (the
# caller, real_space_cluster_update, caches its output instead).
# ---------------------------------------------------------------------------
# Static locals of C_cluster_nonlimber_core (C lines 2537-2543).
_C_cluster_nonlimber_core_cache_ntable = 0
_C_cluster_nonlimber_core_nrad_built = 0
_C_cluster_nonlimber_core_x = None
_C_cluster_nonlimber_core_fx = None
_C_cluster_nonlimber_core_y = None
_C_cluster_nonlimber_core_Fy = None
_C_cluster_nonlimber_core_cfg = [cosmo2D.cfftlog_config() for _ in range(3)]  # static cfftlog_config cfg[3]


def C_cluster_nonlimber_core(stat: int, Cl: np.ndarray, LMAX: np.ndarray, tol: float) -> None:
    """The non-Limber cluster spectra of one statistic (FFTLog with RSD, plus the FKEM split's two Limber terms), on
    blocks of 16 multipoles from 0 to LMAX_NOLIMBER - 1, with an early exit per row.

    Translates: cosmolike/cosmo2D_cluster.c#C_cluster_nonlimber_core (3ab49b0)

    Parameters:
      stat - CLUSTER_NL_CC or CLUSTER_NL_CG
      Cl   - out [nrows][LMAX_NOLIMBER]: the non-Limber C_l at the multipoles
             a row reached before converging (the others are not written)
      LMAX - out [nrows] (int32): the first multipole at which the row takes the
             Limber values (LMAX_NOLIMBER if it never converged)
      tol  - early-exit tolerance (step 5); tol <= 0 runs every block

    Returns nothing.
    """
    global _C_cluster_nonlimber_core_cache_ntable, _C_cluster_nonlimber_core_nrad_built
    global _C_cluster_nonlimber_core_x, _C_cluster_nonlimber_core_fx
    global _C_cluster_nonlimber_core_y, _C_cluster_nonlimber_core_Fy
    cfg = _C_cluster_nonlimber_core_cfg

    # Sizes (C lines 2545-2559).
    nbin_richness = structs_cluster.cluster.richness_nbin
    nbin_cluster = structs_cluster.cluster.zdist_nbin
    nlens = structs.redshift.clustering_nbin
    ncluster_row = nbin_cluster*nbin_richness
    nrad = ncluster_row + nlens
    SIZE2 = 3
    nchi = structs.Ntable.NL_Nchi
    LNL = structs.limits.LMAX_NOLIMBER
    BLOCK = 16
    C_c = structs_cluster.cluster.magnification

    npairs_cc = cc_richness_npairs()
    nrows = (structs_cluster.cluster.cc_npowerspectra*npairs_cc if (CLUSTER_NL_CC == stat) else
             structs_cluster.cluster.cg_npowerspectra*nbin_richness)

    # --- 1. GEOMETRY: chi grid, work arrays, FFTLog configuration --- (C lines 2561-2591)
    if (_C_cluster_nonlimber_core_x is None or
            basics.fdiff2(_C_cluster_nonlimber_core_cache_ntable, structs.Ntable.random) or
            nrad != _C_cluster_nonlimber_core_nrad_built):
        if _C_cluster_nonlimber_core_x is not None: _C_cluster_nonlimber_core_x = None  # free(x)
        _C_cluster_nonlimber_core_x = basics.malloc1d(nchi)
        if _C_cluster_nonlimber_core_fx is not None: _C_cluster_nonlimber_core_fx = None  # free(fx)
        _C_cluster_nonlimber_core_fx = basics.malloc3d(nrad, SIZE2, nchi)
        if _C_cluster_nonlimber_core_y is not None: _C_cluster_nonlimber_core_y = None  # free(y)
        _C_cluster_nonlimber_core_y = basics.malloc3d(nrad, LNL, nchi)
        if _C_cluster_nonlimber_core_Fy is not None: _C_cluster_nonlimber_core_Fy = None  # free(Fy)
        _C_cluster_nonlimber_core_Fy = basics.malloc4d(nrad, SIZE2, LNL, nchi)
        # the three configurations of C_cl_tomo (density, RSD, magnification),
        # so the FFTW plans cached in cfftlog_ells_p1/p2 serve both files; the
        # guard band N_pad scales with nchi (see C_cl_tomo_core)
        cfg[0].nu = 1.
        cfg[0].c_window_width = 0.25
        cfg[0].derivative = 0
        cfg[0].N_pad = int(math.ceil(200.0*nchi/512.0))
        cfg[1].nu = 1.01
        cfg[1].c_window_width = 0.25
        cfg[1].derivative = 2
        cfg[1].N_pad = int(math.ceil(500.0*nchi/512.0))
        cfg[2].nu = 1.
        cfg[2].c_window_width = 0.25
        cfg[2].derivative = 0
        cfg[2].N_pad = int(math.ceil(500.0*nchi/512.0))
        _C_cluster_nonlimber_core_cache_ntable = structs.Ntable.random
        _C_cluster_nonlimber_core_nrad_built = nrad
    x = _C_cluster_nonlimber_core_x
    fx = _C_cluster_nonlimber_core_fx
    y = _C_cluster_nonlimber_core_y
    Fy = _C_cluster_nonlimber_core_Fy

    # chi in Mpc (real_coverH0 = c/H0 in Mpc): the z = 0.002..4 window of
    # C_cl_tomo, which covers every cluster and lens kernel (C lines 2593-2599)
    real_coverH0 = structs.cosmology.coverH0/structs.cosmology.h0
    chi_min = cosmo3D.chi(1./(1.0 + 0.002))*real_coverH0
    chi_max = cosmo3D.chi(1./(1.0 + 4.0))*real_coverH0
    dlnchi = math.log(chi_max/chi_min)/(float(nchi) - 1.0)
    dlnk = dlnchi

    # --- 2. WARM-UP (single-threaded): every lazily built table read below --- (C lines 2601-2621)
    halo_cluster.cluster_warmup()
    if True:  # a C block scope
        chi_c = chi_min/real_coverH0
        a = cosmo3D.a_chi(chi_c)
        z = 1./a - 1.
        cosmo3D.growfac_all(a)
        cosmo3D.hoverh0(a)
        redshift_spline_cluster.nz_cluster(z, 0, 0)
        halo_cluster.bcl_richness(a, 0)
        if 0.0 != C_c:
            radial_weights_cluster.W_mag_cluster(a, chi_c, 0, 0)
        for ng in range(nlens):
            redshift_spline.nz_lens_photoz(z, ng)
            radial_weights.W_mag(a, chi_c, ng)
            bias.gb1(z, ng)
            bias.gbmag(0., ng)
        cosmo3D.p_lin(0.1, 1.0)

    # --- 3. OUTPUT ROWS: their radial rows, magnification coefficients and
    #        cluster bin (read once, outside the parallel regions) --- (C lines 2623-2651)
    row_r1 = np.empty(nrows, dtype=np.int32)  # int row_r1[nrows]
    row_r2 = np.empty(nrows, dtype=np.int32)  # int row_r2[nrows]
    row_ni = np.empty(nrows, dtype=np.int32)  # int row_ni[nrows]
    row_c1 = np.empty(nrows)  # double row_c1[nrows]
    row_c2 = np.empty(nrows)  # double row_c2[nrows]
    for row in range(nrows):
        if CLUSTER_NL_CC == stat:
            ni = row//npairs_cc
            n = row - ni*npairs_cc
            row_ni[row] = ni
            row_r1[row] = ni*nbin_richness + redshift_spline_cluster.NL1_cc(n)
            row_r2[row] = ni*nbin_richness + redshift_spline_cluster.NL2_cc(n)
            row_c1[row] = C_c
            row_c2[row] = C_c
        else:
            n = row//nbin_richness
            nl = row - n*nbin_richness
            ni = redshift_spline_cluster.ZC_cg(n)
            ng = redshift_spline_cluster.ZG_cg(n)
            row_ni[row] = ni
            row_r1[row] = ni*nbin_richness + nl
            row_r2[row] = ncluster_row + ng
            row_c1[row] = C_c
            row_c2[row] = bias.gbmag(0., ng)  # per lens bin (BMAG_PER_BIN)

    # --- 4. GROWTH PIVOTS AND THE LIMBER TERMS OF THE SPLIT --- (C lines 2653-2669)
    apiv = np.empty(nbin_cluster)  # double apiv[nbin_cluster]
    invgf2piv = np.empty(nbin_cluster)  # double invgf2piv[nbin_cluster]
    cluster_pivot_a(apiv)
    for ni in range(nbin_cluster):
        gfp = cosmo3D.growfac(apiv[ni])
        invgf2piv[ni] = 1.0/(gfp*gfp)

    lx = basics.malloc1d(LNL)
    for l in range(LNL):
        lx[l] = float(l)
    CLnl = basics.malloc2d(nrows, LNL)
    CLlin = basics.malloc2d(nrows, LNL)
    cluster_limber_split_rows(stat, lx, LNL, apiv, CLnl, CLlin)
    # free(lx): nothing in Python
    lx = None

    # --- 5. RADIAL ROWS ON THE CHI GRID (step 2 of the section header) --- (C lines 2671-2717)
    zlo = np.empty(nlens)  # the Limber lens range of C_cl_tomo
    zhi = np.empty(nlens)
    for ng in range(nlens):
        zlo[ng] = 1./redshift_spline.amax_lens(ng) - 1.
        zhi[ng] = 1./redshift_spline.amin_lens(ng) - 1.
    with_lens = 1 if (CLUSTER_NL_CG == stat) else 0

    # OpenMP: parallel for schedule(static) over j (C line 2680)
    for j in range(nchi):
        x[j] = chi_min*math.exp(dlnchi*j)
        chi_c = x[j]/real_coverH0
        a = cosmo3D.a_chi(chi_c)
        z = 1./a - 1.
        fK = chi_c
        h = cosmo3D.hoverh0(a)
        g = cosmo3D.growfac_all(a)
        D = g.D
        f = g.f

        for ni in range(nbin_cluster):
            for nl in range(nbin_richness):
                r = ni*nbin_richness + nl
                nc = redshift_spline_cluster.nz_cluster(z, ni, nl)
                b = halo_cluster.bcl_richness(a, nl) if (nc > 0.0) else 0.0
                fx[r, 0, j] = chi_c*nc*D*h*b
                fx[r, 1, j] = -chi_c*nc*D*h*f
                fx[r, 2, j] = ((radial_weights_cluster.W_mag_cluster(a, fK, ni, nl)/fK/(real_coverH0*real_coverH0))*D
                               if (0.0 != C_c) else 0.0)
        for ng in range(nlens):
            r = ncluster_row + ng
            if 0 == with_lens or z < zlo[ng] or z > zhi[ng]:
                fx[r, 0, j] = 0.
                fx[r, 1, j] = 0.
                fx[r, 2, j] = 0.
            else:
                pf = redshift_spline.nz_lens_photoz(z, ng)
                fx[r, 0, j] = chi_c*pf*D*h*bias.gb1(z, ng)
                fx[r, 1, j] = -chi_c*pf*D*h*f
                fx[r, 2, j] = (radial_weights.W_mag(a, fK, ng)/fK/(real_coverH0*real_coverH0))*D

    # --- 6. PHASE 1: forward transforms of the active slots --- (C lines 2719-2763)
    active = basics.malloc2d_int(nrad, SIZE2)
    for r in range(ncluster_row):
        active[r, 0] = 1
        active[r, 1] = 1
        active[r, 2] = 1 if (0.0 != C_c) else 0
    for ng in range(nlens):
        r = ncluster_row + ng
        active[r, 0] = with_lens
        active[r, 1] = with_lens
        active[r, 2] = 1 if (1 == with_lens and 0.0 != bias.gbmag(0., ng)) else 0

    Nmax = 0
    N = np.empty((SIZE2, 3), dtype=np.int32)  # int N[SIZE2][3]
    for s in range(SIZE2):
        N[s, 0] = cfg[s].N_pad
        N[s, 1] = nchi
        raw = 2*int(N[s, 0]) + int(N[s, 1])
        if raw % 2: raw += 1
        N[s, 2] = int(next_fft_size_cluster(raw))
        if N[s, 2] % 2:
            N[s, 2] = int(next_fft_size_cluster(int(N[s, 2]) + 1))
        if N[s, 2] > Nmax:
            Nmax = int(N[s, 2])

    # fftw_complex is double complex here (<complex.h> comes first): the complex view of the (n, m, 2) block
    toutfwd = basics.malloc2d_fftwc(nrad*SIZE2, Nmax//2 + 1).view(np.complex128)[:, :, 0]
    eta_m = basics.malloc2d(SIZE2, Nmax//2 + 1)

    cosmo2D.cfftlog_ells_p1(x,
                            fx,
                            nchi,
                            cfg,
                            toutfwd,
                            eta_m,
                            N,
                            Nmax,
                            active,
                            nrad,
                            SIZE2)

    # --- 7. PHASE 2 AND THE ASSEMBLY, BLOCK BY BLOCK --- (C lines 2765-2877)
    PK = basics.malloc3d(nbin_cluster, BLOCK, nchi)
    IY2 = basics.malloc2d(BLOCK, nchi)
    converged = np.empty(nrows, dtype=np.int32)  # int converged[nrows]
    row_done = np.empty(nrad, dtype=np.int32)  # int row_done[nrad]
    for row in range(nrows):
        converged[row] = 0
        LMAX[row] = LNL

    all_done = 0
    ks = 0
    while ks < LNL and 0 == all_done:  # for (ks = 0; ks < LNL && 0 == all_done; ks += BLOCK)
        ke = ks + BLOCK if (ks + BLOCK < LNL) else LNL

        # a radial row is transformed while one output row still needs it (C lines 2784-2792)
        for r in range(nrad):
            row_done[r] = 1
        for row in range(nrows):
            if 0 == converged[row]:
                row_done[row_r1[row]] = 0
                row_done[row_r2[row]] = 0

        # Phase 2 (C lines 2794-2809).
        cosmo2D.cfftlog_ells_p2(x,
                                nchi,
                                cfg,
                                LNL,
                                y,
                                Fy,
                                toutfwd,
                                eta_m,
                                N,
                                Nmax,
                                ks,
                                ke,
                                row_done,
                                active,
                                nrad,
                                SIZE2)

        # y is the same for every row (p2 writes it for all of them) (C lines 2811-2817)
        # OpenMP: parallel for collapse(2) schedule(static) over (k, q) (C line 2812)
        for k in range(ks, ke):
            for q in range(nchi):
                ty = y[0, k, q]
                IY2[k - ks, q] = 1.0/(ty*ty)
        # The linear spectrum at each pivot (C lines 2818-2826).
        # OpenMP: parallel for collapse(3) schedule(static) over (ni, k, q) (C line 2818)
        for ni in range(nbin_cluster):
            for k in range(ks, ke):
                for q in range(nchi):
                    k1cH0 = y[0, k, q]*real_coverH0
                    PK[ni, k - ks, q] = ((k1cH0*k1cH0*k1cH0) *
                                         cosmo3D.p_lin(k1cH0, apiv[ni])*invgf2piv[ni])

        # The FFTLog sum and the FKEM split per (row, l) (C lines 2828-2858).
        # OpenMP: parallel for collapse(2) schedule(static) over (row, k) (C line 2829)
        for row in range(nrows):
            for k in range(ks, ke):
                if 1 == converged[row]:
                    continue
                r1 = int(row_r1[row])
                r2 = int(row_r2[row])
                lp = k*(k + 1.)
                m1 = row_c1[row]*lp
                m2 = row_c2[row]*lp
                d1 = Fy[r1, 0, k]
                v1 = Fy[r1, 1, k]
                g1 = Fy[r1, 2, k]
                d2 = Fy[r2, 0, k]
                v2 = Fy[r2, 1, k]
                g2 = Fy[r2, 2, k]
                pk = PK[row_ni[row], k - ks]
                iy2 = IY2[k - ks]
                sum = 0.0
                # OpenMP: simd reduction(+:sum) (C line 2849); the Python adds in order of q
                for q in range(nchi):
                    F1 = d1[q] + v1[q] + m1*g1[q]*iy2[q]
                    F2 = d2[q] + v2[q] + m2*g2[q]*iy2[q]
                    sum += F1*F2*pk[q]
                Cl[row, k] = sum*dlnk*2./math.pi + CLnl[row, k] - CLlin[row, k]

        # early exit (step 5), at the block's last multipole (C lines 2860-2876)
        for row in range(nrows):
            if 1 == converged[row]:
                continue
            L = ke - 1
            denom = CLnl[row, L]
            if abs(denom) > 1e-300:
                dev = Cl[row, L]/denom - 1.0
                if tol > 0.0 and math.isfinite(dev) and abs(dev) < tol:
                    converged[row] = 1
                    LMAX[row] = ke
        all_done = 1
        for row in range(nrows):
            if 0 == converged[row]:
                all_done = 0
        ks += BLOCK

    # --- 8. RELEASE --- (C lines 2879-2886)
    # free(active), free(toutfwd), free(eta_m), free(PK), free(IY2), free(CLnl), free(CLlin): nothing in Python
    active = None
    toutfwd = None
    eta_m = None
    PK = None
    IY2 = None
    CLnl = None
    CLlin = None


# ---------------------------------------------------------------------------
# Non-Limber hook of real_space_cluster_update: on entry Cl holds the Limber
# C_l of every row at every multipole; each row's multipoles 1 .. LMAX - 1
# below its freeze point are replaced by the non-Limber values. The
# tolerance is the gg one of w_gg_tomo: a row that freezes at l_s keeps
# the Limber value from there, and the step it leaves is at most tol.
# ---------------------------------------------------------------------------
def cluster_nonlimber_overwrite(stat: int, Cl: np.ndarray, nrows: int) -> None:
    """Replace each row's Limber C_l below its freeze point by the non-Limber values (tolerance 0.002).

    Translates: cosmolike/cosmo2D_cluster.c#cluster_nonlimber_overwrite (3ab49b0)

    Parameters:
      stat  - CLUSTER_NL_CC or CLUSTER_NL_CG
      Cl    - in/out [nrows][Ntable.LMAX], changed in place
      nrows - rows of the statistic

    Returns nothing.
    """
    # The non-Limber spectra (C lines 2903-2908).
    tolerance = 0.002
    LNL = structs.limits.LMAX_NOLIMBER
    Cnl = basics.malloc2d(nrows, LNL)
    LMAX = np.empty(nrows, dtype=np.int32)  # int LMAX[nrows]

    C_cluster_nonlimber_core(stat, Cnl, LMAX, tolerance)

    # The overwrite below each freeze point (C lines 2910-2916).
    for row in range(nrows):
        lend = int(LMAX[row]) if (LMAX[row] < structs.Ntable.LMAX) else structs.Ntable.LMAX
        for l in range(1, lend):
            Cl[row, l] = Cnl[row, l]
    # free(Cnl): nothing in Python
    Cnl = None


def cc_nonlimber_rows(Cl: np.ndarray, nrows: int) -> None:
    """The non-Limber hook of w_cc.

    Translates: cosmolike/cosmo2D_cluster.c#cc_nonlimber_rows (3ab49b0)

    Parameters:
      Cl    - in/out [nrows][Ntable.LMAX], changed in place
      nrows - rows of the statistic

    Returns nothing.
    """
    # (C line 2921)
    cluster_nonlimber_overwrite(CLUSTER_NL_CC, Cl, nrows)


def cg_nonlimber_rows(Cl: np.ndarray, nrows: int) -> None:
    """The non-Limber hook of w_cg.

    Translates: cosmolike/cosmo2D_cluster.c#cg_nonlimber_rows (3ab49b0)

    Parameters:
      Cl    - in/out [nrows][Ntable.LMAX], changed in place
      nrows - rows of the statistic

    Returns nothing.
    """
    # (C line 2926)
    cluster_nonlimber_overwrite(CLUSTER_NL_CG, Cl, nrows)


# ============================================================================
# [SECTION] REAL SPACE: gamma_t OF CLUSTERS, w_cc, w_cg
# ============================================================================
#
# One cached block per statistic: w_vec[row][theta] for every row of the
# statistic's Limber block. The C_l of a row at every integer l < LMAX:
#
#   l = 0                      : 0 (no monopole)
#   l = 1 .. LMIN_tab - 1      : exact Limber batch at each integer l
#   l = LMIN_tab .. LMAX - 1   : the cached log-l table, read with
#                                limber_fill_interp (cosmo2D.c)
#
# then one Legendre sum per (row, theta bin). The table's first node sits
# exactly at LMIN_tab, so the two C_l pieces join without a step.

class real_space_cluster:
    """The struct real_space_cluster (C lines 2946-2956): one statistic's cached real-space block."""

    def __init__(self) -> None:
        self.Cl: np.ndarray | None = None       # [nrows][LMAX]: C_l at every integer l
        self.w_vec: np.ndarray | None = None    # [nrows][Ntheta]: the real-space block (flat)
        self.lnell: np.ndarray | None = None    # [LMAX + 1]: ln l, read by limber_fill_interp
        self.nrows: int = 0
        self.ntheta: int = 0
        self.lmax: int = 0
        self.cache_ntable: int = 0                                     # Ntable.random of the allocation
        self.cache: np.ndarray = np.zeros(CLUSTER_NKEYS_MAX, dtype=np.uint64)  # keys of the values


# ---------------------------------------------------------------------------
# Legendre sums w[row][i] = sum_{l=1}^{lmax-1} Pl[i][l] Cl[row][l].
#
# The only sum is over l: every (row, theta bin) has its own.
#
# Why a scalar one-output loop is slow: at LMAX = 75000
# a C_l row and a kernel row are 600 kB each, far more than the L1 cache
# holds. The reference loop makes one full pass over l per (row, theta
# bin), so it reads the whole of Cl[row] again for every theta bin and
# the whole of Pl[i] again for every row: two values fetched from memory
# per multiply-add, and the loop waits on memory, not on arithmetic (the
# des_cluster blocks hold 90 rows x 20 theta bins).
#
# The default loop takes 4 rows and 4 theta bins in one pass over l: 8
# values fetched per 16 multiply-adds, each C_l row read Ntheta/4 times
# and each kernel row nrows/4 times. Each of the 16 sums adds the same
# products in the same order as the reference loop does for that (row,
# theta bin), so the results are bitwise those of the reference. Measured
# on the 6x2pt + N data vector: 22% less cosmolike time at 4 and at 8
# threads (cluster lensing alone 27-35%).
#
# Why 4 x 4: the 16 sums and the 8 fetched values must stay in the CPU's
# vector registers (32 on arm64); a larger group spills them to memory.
#
# Thread safety: call outside parallel regions.
# ---------------------------------------------------------------------------
def legendre_sums_cluster(nrows: int, ntheta: int, lmax: int, Pl: np.ndarray, Cl: np.ndarray,
                          w_vec: np.ndarray) -> None:
    """Legendre sums w_vec[row*ntheta + i] = sum_{l=1}^{lmax-1} Pl[i][l] Cl[row][l], four rows by four theta bins
    per pass over l.

    Translates: cosmolike/cosmo2D_cluster.c#legendre_sums_cluster (3ab49b0)

    Parameters:
      nrows  - C_l rows
      ntheta - theta bins
      lmax   - sums run over l = 1 .. lmax - 1
      Pl     - [ntheta][lmax] bin-averaged kernel
      Cl     - [nrows][lmax] C_l at every integer l
      w_vec  - output: [nrows][ntheta] (flat), written in place

    Returns nothing.
    """
    # Group the Legendre sums into 4 rows x 4 theta bins per
    # pass over l: `row` and `i` are the first row and the first theta bin
    # of the group, which covers rows row .. row+3 and bins i .. i+3.
    # OpenMP: parallel for collapse(2) schedule(static) over (row, i) (C line 2997)
    for row in range(0, nrows, 4):
        for i in range(0, ntheta, 4):
            # Past the end of the block (nrows or ntheta not a multiple of 4)
            # the extra slots point at the last valid row / theta bin: the loop
            # below always reads valid memory, and those repeats are computed
            # but never stored (C lines 2999-3009)
            row1 = row + 1 if (row + 1 < nrows) else nrows - 1
            row2 = row + 2 if (row + 2 < nrows) else nrows - 1
            row3 = row + 3 if (row + 3 < nrows) else nrows - 1
            i1 = i + 1 if (i + 1 < ntheta) else ntheta - 1
            i2 = i + 2 if (i + 2 < ntheta) else ntheta - 1
            i3 = i + 3 if (i + 3 < ntheta) else ntheta - 1

            # restrict: as in the reference loop, the compiler cannot otherwise
            # prove the eight arrays do not alias and reloads them every step
            # (C lines 3011-3020)
            cl0 = Cl[row]   # C_l of rows row .. row+3
            cl1 = Cl[row1]
            cl2 = Cl[row2]
            cl3 = Cl[row3]
            pl0 = Pl[i]     # kernel of bins i .. i+3
            pl1 = Pl[i1]
            pl2 = Pl[i2]
            pl3 = Pl[i3]

            # sum<a><b>: the sum of row + a and theta bin i + b. Sixteen
            # separate sums over l; nothing is added across rows or bins, they
            # only share the reads of cl and pl (C lines 3022-3028)
            sum00 = 0.0; sum01 = 0.0; sum02 = 0.0; sum03 = 0.0
            sum10 = 0.0; sum11 = 0.0; sum12 = 0.0; sum13 = 0.0
            sum20 = 0.0; sum21 = 0.0; sum22 = 0.0; sum23 = 0.0
            sum30 = 0.0; sum31 = 0.0; sum32 = 0.0; sum33 = 0.0

            # OpenMP: simd reduction(+: the 16 sums) (C lines 3030-3033); the Python adds in order of l
            # (C lines 3034-3054)
            for l in range(1, lmax):
                sum00 += pl0[l]*cl0[l]
                sum01 += pl1[l]*cl0[l]
                sum02 += pl2[l]*cl0[l]
                sum03 += pl3[l]*cl0[l]

                sum10 += pl0[l]*cl1[l]
                sum11 += pl1[l]*cl1[l]
                sum12 += pl2[l]*cl1[l]
                sum13 += pl3[l]*cl1[l]

                sum20 += pl0[l]*cl2[l]
                sum21 += pl1[l]*cl2[l]
                sum22 += pl2[l]*cl2[l]
                sum23 += pl3[l]*cl2[l]

                sum30 += pl0[l]*cl3[l]
                sum31 += pl1[l]*cl3[l]
                sum32 += pl2[l]*cl3[l]
                sum33 += pl3[l]*cl3[l]

            # store the sums of the rows and bins that exist (C lines 3056-3067)
            sum = ((sum00, sum01, sum02, sum03),
                   (sum10, sum11, sum12, sum13),
                   (sum20, sum21, sum22, sum23),
                   (sum30, sum31, sum32, sum33))
            for a in range(4):
                for b in range(4):
                    if row + a < nrows and i + b < ntheta:
                        w_vec[(row + a)*ntheta + (i + b)] = sum[a][b]


# Non-Limber hook of real_space_cluster_update: replaces the low multipoles
# of every row (cc_nonlimber_rows, cg_nonlimber_rows)
# typedef void (*nonlimber_rows)(double** Cl, const int nrows) (C line 3075): a type alias for hints.
nonlimber_rows = Callable[[np.ndarray, int], None]


# ---------------------------------------------------------------------------
# Bring a real-space block up to date.
#
#   1. GEOMETRY (Ntable.random, Ntheta, LMAX, block size): allocate.
#   2. VALUES (the statistic's keys): C_l at every integer l (exact batch
#      below the table, table fill above); with a non-Limber hook, the
#      multipoles below each row's freeze point are then replaced by the
#      non-Limber values; then the Legendre sums, collapse(2) over
#      (row, theta) with a vectorized sum over l.
#
# Thread safety: call outside parallel regions.
# ---------------------------------------------------------------------------
def real_space_cluster_update(R: real_space_cluster, nrows: int, spin: int, keys: np.ndarray, nkeys: int,
                              get_table: "limber_table_getter", batch_rows: "limber_batch_rows",
                              nonlimber: nonlimber_rows | None) -> None:
    """Bring a statistic's real-space block up to date: allocate on the geometry, refill the C_l at every integer l
    and the Legendre sums on the keys.

    Translates: cosmolike/cosmo2D_cluster.c#real_space_cluster_update (3ab49b0)

    Parameters:
      R          - the statistic's static block, changed in place
      nrows      - rows of the statistic's block
      spin       - 0 (w) or 2 (gamma_t)
      keys       - the statistic's current keys (uint64)
      nkeys      - number of keys
      get_table  - the statistic's cached l table (a function returning a limber_table_cluster)
      batch_rows - the statistic's exact Limber batch
      nonlimber  - None: Limber at every l; else the non-Limber hook

    Returns nothing.
    """
    refill = 0

    # --- 1. GEOMETRY --- (C lines 3102-3141)
    if (R.Cl is None or
            basics.fdiff2(R.cache_ntable, structs.Ntable.random) or
            nrows != R.nrows or
            structs.Ntable.Ntheta != R.ntheta or
            structs.Ntable.LMAX != R.lmax):
        if structs.Ntable.LMAX <= structs.limits.LMIN_tab:
            log.log_fatal("Ntable.LMAX = %d <= limits.LMIN_tab = %d",
                          structs.Ntable.LMAX, structs.limits.LMIN_tab)
            raise SystemExit(1)
        if R.Cl is not None:
            R.Cl = None  # free(R->Cl): nothing in Python
        if R.w_vec is not None:
            R.w_vec = None  # free(R->w_vec): nothing in Python
        if R.lnell is not None:
            R.lnell = None  # free(R->lnell): nothing in Python

        R.nrows = nrows
        R.ntheta = structs.Ntable.Ntheta
        R.lmax = structs.Ntable.LMAX

        R.lnell = basics.malloc1d(structs.Ntable.LMAX + 1)
        R.lnell[0] = 0.0  # never read (the fill starts at l >= 1)
        for l in range(1, structs.Ntable.LMAX + 1):
            R.lnell[l] = math.log(float(l))

        R.Cl = basics.malloc2d(nrows, structs.Ntable.LMAX)
        basics.zero2d(R.Cl, nrows, structs.Ntable.LMAX)

        R.w_vec = basics.calloc1d(nrows*structs.Ntable.Ntheta)

        R.cache_ntable = structs.Ntable.random
        refill = 1

    # --- 2. VALUES --- (C lines 3143-3197)
    if 1 == refill or keys_changed(R.cache, keys, nkeys):
        Pl = legendre_kernel_cluster(spin)
        T = get_table()

        lmax = structs.Ntable.LMAX

        # first multipole read from the table
        l_table_min = structs.limits.LMIN_tab
        if l_table_min < 1:
            l_table_min = 1

        # l = 0: no monopole
        for row in range(nrows):
            R.Cl[row, 0] = 0.0

        # l = 1 .. l_table_min - 1: exact Limber quadrature at each integer l (C lines 3161-3178)
        nexact = l_table_min - 1
        if nexact > 0:
            ells = basics.malloc1d(nexact)
            for i in range(nexact):
                ells[i] = float(i + 1)
            exact = basics.malloc2d(nrows, nexact)

            batch_rows(ells, nexact, exact)

            for row in range(nrows):
                for i in range(nexact):
                    R.Cl[row, i + 1] = exact[row, i]
            # free(exact), free(ells): nothing in Python
            exact = None
            ells = None

        # l = l_table_min .. LMAX - 1: the log-l table, read at every integer (C lines 3180-3187)
        # OpenMP: parallel for schedule(static) over row (C line 3182)
        for row in range(nrows):
            tab = [T.tab[row]]  # const double* tab[1] = { T->tab[row] }
            dst = [R.Cl[row]]   # double* dst[1] = { R->Cl[row] }
            cosmo2D.limber_fill_interp(1, tab, dst, l_table_min, lmax, R.lnell,
                                       T.lim[0], 1.0/T.lim[2], T.nell)

        if nonlimber is not None:
            nonlimber(R.Cl, nrows)

        legendre_sums_cluster(nrows, structs.Ntable.Ntheta, lmax, Pl, R.Cl, R.w_vec)

        keys_stamp(R.cache, keys, nkeys)


# basic checks of a real-space request
def check_real_space_setup(nt: int) -> None:
    """Stop unless the theta bins are set and nt is one of them.

    Translates: cosmolike/cosmo2D_cluster.c#check_real_space_setup (3ab49b0)

    Parameters:
      nt - theta bin

    Returns nothing.
    """
    # The checks (C lines 3204-3212).
    if 0 == structs.Ntable.Ntheta:
        log.log_fatal("Ntable.Ntheta not initialized")
        raise SystemExit(1)
    if nt < 0 or nt > structs.Ntable.Ntheta - 1:
        log.log_fatal("error in selecting bin number nt = %d (max %d)",
                      nt, structs.Ntable.Ntheta)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Cluster tangential shear gamma_t(theta_nt) of richness bin nl, cluster
# bin ni and source bin ns: full-sky, bin-averaged spin-2 Legendre sum of
# C_cs (eq 12). This is gamma_t BEFORE the Y transform (eq 15), the
# selection bias (eq 23) and the shear calibration (1 + m): the interface
# applies all three on the data vector. It is computed at every theta bin
# regardless of the mask, because the Y transform mixes neighbouring bins.
# ---------------------------------------------------------------------------
# static real_space_cluster block (C line 3233)
_w_gammat_cluster_tomo_block = real_space_cluster()


def w_gammat_cluster_tomo(nt: int, nl: int, ni: int, ns: int) -> float:
    """Cluster tangential shear gamma_t(theta_nt) of richness bin nl, cluster bin ni, source bin ns, before the Y
    transform, the selection bias, and the shear calibration.

    Translates: cosmolike/cosmo2D_cluster.c#w_gammat_cluster_tomo (3ab49b0)

    Parameters:
      nt - theta bin
      nl - richness bin
      ni - cluster redshift bin
      ns - source redshift bin

    Returns:
      gamma_t; 0 for a (ni, ns) outside the cs pair list
    """
    block = _w_gammat_cluster_tomo_block

    # Checks (C lines 3235-3246).
    check_cluster_setup_cs()
    check_real_space_setup(nt)

    if (nl < 0 or nl > structs_cluster.cluster.richness_nbin - 1 or
            ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1 or
            ns < 0 or ns > structs.redshift.shear_nbin - 1):
        log.log_fatal("error in selecting bin number (nl, ni, ns) = (%d, %d, %d)",
                      nl, ni, ns)
        raise SystemExit(1)

    # Keys and the update (C lines 3248-3255).
    keys = np.zeros(CLUSTER_NKEYS_MAX, dtype=np.uint64)  # uint64_t keys[CLUSTER_NKEYS_MAX] (declared without a value)
    nkeys = cluster_keys_cs(keys)

    nrows = structs_cluster.cluster.cs_npowerspectra*structs_cluster.cluster.richness_nbin
    spin = 2

    real_space_cluster_update(block, nrows, spin, keys, nkeys,
                              C_cs_tomo_limber_table, C_cs_tomo_limber_batch_rows, None)

    # The read (C lines 3257-3261).
    n = redshift_spline_cluster.N_cs(ni, ns)
    if n < 0:
        return 0.0
    row = n*structs_cluster.cluster.richness_nbin + nl
    return block.w_vec[row*structs.Ntable.Ntheta + nt]


# ---------------------------------------------------------------------------
# Cluster-cluster angular correlation w_cc(theta_nt) of richness bins
# (nl1, nl2) in cluster bin ni: full-sky, bin-averaged spin-0 Legendre sum
# of C_cc (eq 11), before the selection bias (the interface multiplies by
# its square, eq 23). limber = 0 replaces the multipoles below
# LMAX_NOLIMBER by the non-Limber spectra with RSD (section NON-LIMBER).
# ---------------------------------------------------------------------------
# static real_space_cluster block (C line 3280)
_w_cc_tomo_block = real_space_cluster()


def w_cc_tomo(nt: int, nl1: int, nl2: int, ni: int, limber: int) -> float:
    """Cluster-cluster angular correlation w_cc(theta_nt) of richness bins (nl1, nl2) in cluster bin ni, before the
    selection bias; limber = 0 takes the non-Limber spectra with RSD below LMAX_NOLIMBER.

    Translates: cosmolike/cosmo2D_cluster.c#w_cc_tomo (3ab49b0)

    Parameters:
      nt     - theta bin
      nl1    - first richness bin
      nl2    - second richness bin
      ni     - cluster redshift bin (0 .. cc_npowerspectra-1)
      limber - 1: Limber; 0: non-Limber below LMAX_NOLIMBER

    Returns:
      w_cc
    """
    block = _w_cc_tomo_block

    # Checks (C lines 3282-3299).
    if 1 != limber and 0 != limber:
        log.log_fatal("w_cc_tomo: limber = %d must be 0 or 1", limber)
        raise SystemExit(1)

    check_cluster_setup_cc()
    check_real_space_setup(nt)

    if (nl1 < 0 or nl1 > structs_cluster.cluster.richness_nbin - 1 or
            nl2 < 0 or nl2 > structs_cluster.cluster.richness_nbin - 1 or
            ni < 0 or ni > structs_cluster.cluster.cc_npowerspectra - 1):
        log.log_fatal("error in selecting bin number (nl1, nl2, ni) = (%d, %d, %d)",
                      nl1, nl2, ni)
        raise SystemExit(1)

    # Keys and the update (C lines 3301-3308).
    keys = np.zeros(CLUSTER_NKEYS_MAX, dtype=np.uint64)  # uint64_t keys[CLUSTER_NKEYS_MAX] (declared without a value)
    nkeys = cluster_keys_cc(keys)
    keys[nkeys] = limber  # the block holds one projection
    nkeys += 1

    nrows = structs_cluster.cluster.cc_npowerspectra*cc_richness_npairs()
    spin = 0

    real_space_cluster_update(block, nrows, spin, keys, nkeys,
                              C_cc_tomo_limber_table, C_cc_tomo_limber_batch_rows,
                              cc_nonlimber_rows if (0 == limber) else None)

    # The read (C lines 3310-3311).
    row = cc_row(nl1, nl2, ni)
    return block.w_vec[row*structs.Ntable.Ntheta + nt]


# ---------------------------------------------------------------------------
# Cluster-galaxy angular correlation w_cg(theta_nt) of richness bin nl,
# cluster bin ni and lens bin ng: full-sky, bin-averaged spin-0 Legendre
# sum of C_cg (eq 11), before the selection bias (the interface, eq 23).
# limber = 0 replaces the multipoles below LMAX_NOLIMBER by the non-Limber
# spectra with RSD (section NON-LIMBER).
# ---------------------------------------------------------------------------
# static real_space_cluster block (C line 3332)
_w_cg_tomo_block = real_space_cluster()


def w_cg_tomo(nt: int, nl: int, ni: int, ng: int, limber: int) -> float:
    """Cluster-galaxy angular correlation w_cg(theta_nt) of richness bin nl, cluster bin ni, lens bin ng, before the
    selection bias; limber = 0 takes the non-Limber spectra with RSD below LMAX_NOLIMBER.

    Translates: cosmolike/cosmo2D_cluster.c#w_cg_tomo (3ab49b0)

    Parameters:
      nt     - theta bin
      nl     - richness bin
      ni     - cluster redshift bin
      ng     - lens (galaxy) redshift bin
      limber - 1: Limber; 0: non-Limber below LMAX_NOLIMBER

    Returns:
      w_cg; 0 for a (ni, ng) outside the cg pair list
    """
    block = _w_cg_tomo_block

    # Checks (C lines 3334-3351).
    if 1 != limber and 0 != limber:
        log.log_fatal("w_cg_tomo: limber = %d must be 0 or 1", limber)
        raise SystemExit(1)

    check_cluster_setup_cg()
    check_real_space_setup(nt)

    if (nl < 0 or nl > structs_cluster.cluster.richness_nbin - 1 or
            ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1 or
            ng < 0 or ng > structs.redshift.clustering_nbin - 1):
        log.log_fatal("error in selecting bin number (nl, ni, ng) = (%d, %d, %d)",
                      nl, ni, ng)
        raise SystemExit(1)

    # Keys and the update (C lines 3353-3360).
    keys = np.zeros(CLUSTER_NKEYS_MAX, dtype=np.uint64)  # uint64_t keys[CLUSTER_NKEYS_MAX] (declared without a value)
    nkeys = cluster_keys_cg(keys)
    keys[nkeys] = limber  # the block holds one projection
    nkeys += 1

    nrows = structs_cluster.cluster.cg_npowerspectra*structs_cluster.cluster.richness_nbin
    spin = 0

    real_space_cluster_update(block, nrows, spin, keys, nkeys,
                              C_cg_tomo_limber_table, C_cg_tomo_limber_batch_rows,
                              cg_nonlimber_rows if (0 == limber) else None)

    # The read (C lines 3362-3367).
    n = redshift_spline_cluster.N_cg(ni, ng)
    if n < 0:
        return 0.0
    row = n*structs_cluster.cluster.richness_nbin + nl
    return block.w_vec[row*structs.Ntable.Ntheta + nt]


# ============================================================================
# [SECTION] CLUSTER NUMBER COUNTS
# ============================================================================
#
# PHYSICAL DERIVATION & LOGIC FLOW (2503.13631 eq 16)
#   1. Comoving volume per unit redshift and solid angle (flat):
#        dV/dz dOmega = f_K(chi)^2 / (H/H0)            [(c/H0)^3 / sr]
#   2. Clusters of richness bin nl per unit volume at true redshift z:
#        n_nl(z) = int dlnM (dn/dlnM) P(nl|M, z)       (ncl_richness)
#   3. Probability that such a cluster lands in redshift bin ni:
#        <phi_ni|z>                                     (phi_cluster)
#   4. N_{ni, nl} = int dz Omega_s(z) [dV/dz dOmega] <phi_ni|z> n_nl(z)
#      over the support of <phi_ni|z>. Omega_s(z) is the survey solid
#      angle at redshift z, in (pi/180)^2 sr per deg^2:
#      - no area table (cluster.area_nz = 0): Omega_s = survey.area, a
#        constant, applied once after the z integral;
#      - with a table (set_cluster_area): Omega_s(z) = area(z) at every
#        node, because a volume-limited sample loses the shallow parts of
#        the footprint at high z (Cardinal: 69% of the area left at
#        z = 0.65). In the Cardinal setup the constant area overestimates
#        the counts of the 0.55-0.65 bin by 15%.
#      The deg^2 conversion is a local constant:
#      survey.area_conversion_factor is set only by reset_survey_struct,
#      which the interface never calls, so it is 0 at run time.
#   5. Gauss-Legendre in z on the support: the same tabulated-size rule
#      (hdi ladder) as the Limber support panel; a top-hat kernel is
#      smooth inside its support, an erf kernel has its edges resolved.

# ---------------------------------------------------------------------------
# Survey area at redshift z in deg^2: linear interpolation of
# cluster.area_table. Stops outside the table: the table must cover the
# counts integration range of every cluster bin. Binary search over the
# strictly increasing z row (a few hundred calls per counts fill).
# ---------------------------------------------------------------------------
def cluster_area_deg2(z: float) -> float:
    """The survey area at redshift z in deg^2, linear in cluster.area_table; stops outside the table.

    Translates: cosmolike/cosmo2D_cluster.c#cluster_area_deg2 (3ab49b0)

    Parameters:
      z - redshift

    Returns:
      area(z) in deg^2
    """
    # The table and its range (C lines 3410-3418).
    n = structs_cluster.cluster.area_nz
    zt = structs_cluster.cluster.area_table[0]
    at = structs_cluster.cluster.area_table[1]
    if z < zt[0] or z > zt[n-1]:
        log.log_fatal("z = %e outside the cluster area table [%e, %e]",
                      z, zt[0], zt[n-1])
        raise SystemExit(1)
    # Binary search (C lines 3419-3429).
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi)//2
        if zt[mid] <= z:
            lo = mid
        else:
            hi = mid
    # The linear interpolation (C lines 3429-3430).
    t = (z - zt[lo])/(zt[hi] - zt[lo])
    return at[lo] + t*(at[hi] - at[lo])


# ---------------------------------------------------------------------------
# Fill counts[ni][nl] for every cluster bin and richness bin (eq 16),
# serially: a few hundred node evaluations per bin, and no thread can
# change the summation order.
# ---------------------------------------------------------------------------
def cluster_counts_fill(counts: np.ndarray) -> None:
    """Fill counts[ni][nl], the expected cluster numbers of every cluster bin and richness bin (eq 16), serially.

    Translates: cosmolike/cosmo2D_cluster.c#cluster_counts_fill (3ab49b0)

    Parameters:
      counts - out [zdist_nbin][richness_nbin], written in place

    Returns nothing.
    """
    # Sizes, the rule, and the solid angle (C lines 3442-3454).
    nbin_cluster = structs_cluster.cluster.zdist_nbin
    nbin_richness = structs_cluster.cluster.richness_nbin

    w = limber_gl_table_cluster()
    nodes = int(w.n)

    # survey solid angle in steradians
    deg2_to_sr = (math.pi/180.0)*(math.pi/180.0)
    omega_s = structs.survey.area*deg2_to_sr

    basics.zero2d(counts, nbin_cluster, nbin_richness)

    for ni in range(nbin_cluster):
        # support of <phi_ni|z> in redshift (the far edge in a is amin_cluster) (C lines 3457-3468)
        z_min = 1.0/redshift_spline_cluster.amax_cluster(ni) - 1.0
        z_max = 1.0/redshift_spline_cluster.amin_cluster(ni) - 1.0
        if z_min < 0.0:
            z_min = 0.0  # a rounding of a = 1 must not reach negative z
        if not (z_min < z_max):
            log.log_fatal("invalid support of cluster bin %d: z = [%e, %e]",
                          ni, z_min, z_max)
            raise SystemExit(1)

        # The nodes of the support (C lines 3470-3492).
        for q in range(nodes):
            z = 0.0  # double z (declared without a value)
            wq = 0.0  # double wq (declared without a value)
            _, z, wq = gsl.gsl_integration_glfixed_point(z_min, z_max, q, z, wq, w)

            a = 1.0/(1.0 + z)
            cdca = cosmo3D.chi_all(a)
            fK = cdca.chi
            hoverh0 = cosmo3D.hoverh0v2(a, cdca.dchida)

            # dV/dz dOmega = f_K^2 / (H/H0), and the bin's selection kernel
            dVdz = fK*fK/hoverh0
            phi = redshift_spline_cluster.phi_cluster(z, ni)

            if 0 == structs_cluster.cluster.area_nz:
                for nl in range(nbin_richness):
                    counts[ni, nl] += wq*dVdz*phi*halo_cluster.ncl_richness(a, nl)
            else:
                # the survey solid angle at this node, in sr
                omega_z = cluster_area_deg2(z)*deg2_to_sr
                for nl in range(nbin_richness):
                    counts[ni, nl] += wq*omega_z*dVdz*phi*halo_cluster.ncl_richness(a, nl)

        # The constant area, once (C lines 3494-3498).
        if 0 == structs_cluster.cluster.area_nz:
            for nl in range(nbin_richness):
                counts[ni, nl] *= omega_s


# ---------------------------------------------------------------------------
# Expected number of clusters in redshift bin ni and richness bin nl
# (eq 16), read from a table of every (ni, nl).
#
# Cache invalidation: Ntable.random, cosmology.random, cluster.random_model,
# cluster.random_zdist, cluster.random_mor, the survey area and the area
# table (cluster.random_area).
# ---------------------------------------------------------------------------
# Static locals of N_cluster_tomo (C lines 3517-3520).
_N_cluster_tomo_counts = None  # [zdist_nbin][richness_nbin]
_N_cluster_tomo_nbin_cluster_built = 0
_N_cluster_tomo_nbin_richness_built = 0
_N_cluster_tomo_cache = np.zeros(CLUSTER_NKEYS_MAX, dtype=np.uint64)


def N_cluster_tomo(nl: int, ni: int) -> float:
    """Expected number of clusters in redshift bin ni and richness bin nl (eq 16), from a cached table of every
    (ni, nl).

    Translates: cosmolike/cosmo2D_cluster.c#N_cluster_tomo (3ab49b0)

    Parameters:
      nl - richness bin
      ni - cluster redshift bin

    Returns:
      N_{ni, nl}
    """
    global _N_cluster_tomo_counts, _N_cluster_tomo_nbin_cluster_built, _N_cluster_tomo_nbin_richness_built
    cache = _N_cluster_tomo_cache

    # Checks (C lines 3522-3533).
    check_cluster_setup()

    if (nl < 0 or nl > structs_cluster.cluster.richness_nbin - 1 or
            ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1):
        log.log_fatal("error in selecting bin number (nl, ni) = (%d, %d)", nl, ni)
        raise SystemExit(1)
    if not (structs.survey.area > 0.0):
        log.log_fatal("survey.area = %e deg^2 not set", structs.survey.area)
        raise SystemExit(1)

    # The keys (C lines 3535-3543).
    keys = np.zeros(CLUSTER_NKEYS_MAX, dtype=np.uint64)  # uint64_t keys[CLUSTER_NKEYS_MAX] (declared without a value)
    nkeys = 0
    keys[nkeys] = structs.Ntable.random; nkeys += 1
    keys[nkeys] = structs.cosmology.random; nkeys += 1
    keys[nkeys] = structs_cluster.cluster.random_model; nkeys += 1
    keys[nkeys] = structs_cluster.cluster.random_zdist; nkeys += 1
    keys[nkeys] = structs_cluster.cluster.random_mor; nkeys += 1
    keys[nkeys] = double_bits_key(structs.survey.area); nkeys += 1
    keys[nkeys] = structs_cluster.cluster.random_area; nkeys += 1

    refill = 0

    # --- 1. GEOMETRY --- (C lines 3547-3559)
    if (_N_cluster_tomo_counts is None or
            structs_cluster.cluster.zdist_nbin != _N_cluster_tomo_nbin_cluster_built or
            structs_cluster.cluster.richness_nbin != _N_cluster_tomo_nbin_richness_built):
        if _N_cluster_tomo_counts is not None:
            _N_cluster_tomo_counts = None  # free(counts): nothing in Python
        _N_cluster_tomo_counts = basics.malloc2d(structs_cluster.cluster.zdist_nbin,
                                                 structs_cluster.cluster.richness_nbin)
        _N_cluster_tomo_nbin_cluster_built = structs_cluster.cluster.zdist_nbin
        _N_cluster_tomo_nbin_richness_built = structs_cluster.cluster.richness_nbin
        refill = 1
    counts = _N_cluster_tomo_counts

    # --- 2. VALUES --- (C lines 3561-3566)
    if 1 == refill or keys_changed(cache, keys, nkeys):
        halo_cluster.cluster_warmup()
        cluster_counts_fill(counts)
        keys_stamp(cache, keys, nkeys)

    return counts[ni, nl]
