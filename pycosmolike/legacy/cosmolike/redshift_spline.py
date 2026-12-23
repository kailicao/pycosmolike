"""Tomographic redshift distributions and the projection kernels built from them: the normalized n(z) of each source
and lens bin with its photo-z nuisance, the integration limits in scale factor, the maps between a flat pair index
and a pair of tomographic bins, and the lensing efficiencies.

Translates cosmolike/redshift_spline.h and cosmolike/redshift_spline.c (cocoa-cosmolike-core 3ab49b0). The header
holds declarations only (no macros, structs, or inline code), so it has no Python of its own. The OpenMP pragmas are
comments, and the loops run in order; GSL goes through `gsl.py` by the C names, CosmoLike's logging through `log.py`.
"""
import math
import numpy as np
from pycosmolike import settings
from pycosmolike.legacy import accel, gsl, log
from pycosmolike.legacy.cosmolike import basics, bias, cosmo3D, structs


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# integration boundary routines
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Highest true redshift where the SHIFTED source n(z) can be nonzero.
#
# nz_source_photoz evaluates the tabulated n(z) at z - dz_j (dz_j =
# nuisance.photoz[0][0][j], the photo-z shift of source bin j), so a
# positive shift moves n(z) mass above the table's upper edge zmax_all:
#
#   zmax = zmax_all + max(0, max_j dz_j)
#
# Every line-of-sight integral over the source sample (the lensing
# efficiencies g_tomo, g2_tomo and the Limber ranges) must start at
# a = 1/(1 + zmax); starting at 1/(1 + zmax_all) silently drops that
# mass (for the DES Y6 source n(z), which reaches z = 3, a shift of
# +0.034 drops 0.17% of bin 0 and lowers g(a) by 3% at z = 0.6 and 16%
# at z = 2). With every dz_j <= 0, zmax = zmax_all exactly.
# ---------------------------------------------------------------------------
def zmax_source_photoz() -> float:
    """The far edge in z of the shifted source support, zmax_all + max(0, max_j dz_j).

    Translates: cosmolike/redshift_spline.c#zmax_source_photoz (3ab49b0)

    Returns the upper edge of the shifted source support, in redshift.
    """
    # Under the option source_edge "fixed" (pycosmolike.settings), the June 2025 code's edge: amin_source and the
    # tables of g_tomo and g2_tomo started at 1/(1 + zmax_all) (CoCoA aa1530b2, redshift_spline.c lines 34, 859,
    # 947). The shifted edge below follows max_j dz_j, so a derivative in the largest shift moves every source
    # integral's range.
    if settings.fixed_source_edge():
        return structs.redshift.shear_zdist_zall[structs.RANGE_MAX]
    # The largest positive shift, added to the table's top (C lines 91-95).
    max_shift = 0.0
    for j in range(structs.redshift.shear_nbin):
        max_shift = max(max_shift, structs.nuisance.photoz[0, 0, j])  # fmax
    return structs.redshift.shear_zdist_zall[structs.RANGE_MAX] + max_shift


# ---------------------------------------------------------------------------
# Highest true redshift where the shifted and stretched lens n(z) can be
# nonzero.
#
# nz_lens_photoz evaluates the tabulated n(z) at
# (z - dz_i - zmean_i)/sigma_i + zmean_i (shift dz_i, stretch sigma_i,
# nuisance.photoz[1][0][i] and [1][1][i]), so the table's upper edge
# zmax_all maps to
#
#   z_i = zmean_i + sigma_i (zmax_all - zmean_i) + dz_i,
#
# and the support of the whole sample ends at
#
#   zmax = max(zmax_all, max_i z_i).
#
# The lens magnification efficiency g_lens must start at 1/(1 + zmax).
# With dz_i <= 0 and sigma_i <= 1 for every bin, zmax = zmax_all exactly.
# ---------------------------------------------------------------------------
def zmax_lens_photoz() -> float:
    """The far edge in z of the shifted and stretched lens support, max(zmax_all, max_i z_i).

    Translates: cosmolike/redshift_spline.c#zmax_lens_photoz (3ab49b0)

    Returns the upper edge of the shifted and stretched lens support, in redshift.
    """
    # The edge of each bin that can move above zmax_all (C lines 121-135).
    zmax_all = structs.redshift.clustering_zdist_zall[structs.RANGE_MAX]
    zmax = zmax_all
    for i in range(structs.redshift.clustering_nbin):
        zmean = structs.redshift.clustering_zdist_z[structs.ZDIST_MEAN, i]
        stretch = structs.nuisance.photoz[1, 1, i]
        shift = structs.nuisance.photoz[1, 0, i]
        # Only a positive shift or a stretch > 1 can move the edge above
        # zmax_all. Skipping the other bins is exact, and it keeps the result
        # bitwise equal to zmax_all at the defaults: in floating point
        # zmean + 1.0*(zmax_all - zmean) + 0.0 can land one ulp above zmax_all.
        if shift > 0.0 or stretch > 1.0:
            zmax = max(zmax, zmean + stretch*(zmax_all - zmean) + shift)  # fmax
    return zmax


# ---------------------------------------------------------------------------
# Lower scale-factor bound for line-of-sight integrals over source bin ni.
#
#   a_min = 1 / (1 + zmax_source_photoz())
#
# the upper edge of the tabulated source n(z) range moved up by the largest
# positive photo-z shift (zmax_source_photoz). The same bound applies to
# every source bin; ni is only validated.
# ---------------------------------------------------------------------------
def amin_source(ni: int) -> float:
    """The smallest scale factor of the source sample, 1/(1 + zmax_source_photoz()), common to all bins.

    Translates: cosmolike/redshift_spline.c#amin_source (3ab49b0)

    ni: source tomographic bin index (0 .. shear_nbin-1), only checked.
    Returns the smallest scale factor with source n(z) support.
    """
    # Range check, then the bound (C lines 155-159).
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)
    return 1. / (zmax_source_photoz() + 1.)


# ---------------------------------------------------------------------------
# Upper scale-factor bound for line-of-sight integrals over the source
# sample.
#
#   a_max = 1 / (1 + max(zmin_all, 0.001))
#
# where zmin_all = redshift.shear_zdist_zall[RANGE_MIN], the lower edge of the
# tabulated source n(z) range; the z >= 0.001 floor keeps a_max strictly
# below 1. The bin argument is unused: the bound is common to all bins.
# ---------------------------------------------------------------------------
def amax_source(i: int) -> float:
    """The largest scale factor of the source sample, 1/(1 + max(zmin_all, 0.001)), common to all bins.

    Translates: cosmolike/redshift_spline.c#amax_source (3ab49b0)

    i: source tomographic bin index; unused (the bound is bin-independent; __attribute__((unused)) in C).
    Returns the largest scale factor with source n(z) support.
    """
    # The bound (C line 180).
    return 1. / (1. + max(structs.redshift.shear_zdist_zall[structs.RANGE_MIN], 0.001))  # fmax


# ---------------------------------------------------------------------------
# Upper scale-factor bound for intrinsic-alignment integrals over source
# bin ni. Identical value to amax_source; this variant validates the bin
# index.
# ---------------------------------------------------------------------------
def amax_source_IA(ni: int) -> float:
    """The same bound as amax_source, with a check of the bin (no caller).

    Translates: cosmolike/redshift_spline.c#amax_source_IA (3ab49b0)

    ni: source tomographic bin index (0 .. shear_nbin-1).
    Returns 1 / (1 + max(redshift.shear_zdist_zall[RANGE_MIN], 0.001)).
    """
    # Range check, then the bound (C lines 196-200).
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)
    return 1. / (1. + max(structs.redshift.shear_zdist_zall[structs.RANGE_MIN], 0.001))  # fmax


# ---------------------------------------------------------------------------
# Lower scale-factor bound for line-of-sight integrals over lens bin ni.
#
# The tabulated per-bin upper edge is stretched about the fiducial mean
# redshift by the photo-z stretch parameter, then padded by twice the
# absolute photo-z shift:
#
#   zmax  = (zdist_zmax[ni] - zmean[ni]) * sigma_ni + zmean[ni]
#   a_min = 1 / (1 + zmax + 2*|dz_ni|)
#
# with sigma_ni = nuisance.photoz[1][1][ni] (stretch) and
# dz_ni = nuisance.photoz[1][0][ni] (shift), so the bound covers the
# support of nz_lens_photoz after its shift-and-stretch mapping. The
# mapping moves the stretched edge by exactly dz_ni: one |dz_ni| of
# padding covers either sign of the shift, the second is margin.
# ---------------------------------------------------------------------------
def amin_lens(ni: int) -> float:
    """The smallest scale factor of lens bin ni: its upper edge stretched about the fiducial mean, padded by 2|dz|.

    Translates: cosmolike/redshift_spline.c#amin_lens (3ab49b0)

    ni: lens tomographic bin index (0 .. clustering_nbin-1).
    Returns the smallest scale factor with lens n(z) support for bin ni.
    """
    # Range check (C lines 227-230).
    if ni < 0 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)

    # The stretched edge and the bound (C lines 231-235).
    zmax = \
        (structs.redshift.clustering_zdist_z[structs.RANGE_MAX, ni]
         - structs.redshift.clustering_zdist_z[structs.ZDIST_MEAN, ni])*structs.nuisance.photoz[1, 1, ni] \
        + structs.redshift.clustering_zdist_z[structs.ZDIST_MEAN, ni]
    return 1. / (1 + zmax + 2.*math.fabs(structs.nuisance.photoz[1, 0, ni]))


# ---------------------------------------------------------------------------
# Upper scale-factor bound for line-of-sight integrals over lens bin ni.
#
# Mirror of amin_lens: the tabulated per-bin lower edge is stretched about
# the fiducial mean redshift and padded by twice the absolute photo-z
# shift,
#
#   zmin  = (zdist_zmin[ni] - zmean[ni]) * sigma_ni + zmean[ni]
#   a_max = 1 / (1 + max(zmin - 2*|dz_ni|, 0.001))
#
# with sigma_ni = nuisance.photoz[1][1][ni] and dz_ni =
# nuisance.photoz[1][0][ni]; as in amin_lens, one |dz_ni| of padding
# covers either sign of the shift and the second is margin. When
# magnification bias is active for the bin (gbmag(0, ni) != 0), the
# kernel W_mag has support well in front of the lens galaxies, and
# the bound widens to the source-sample value
# 1 / (1 + max(shear_zdist_zall[RANGE_MIN], 0.001)) (same as amax_source).
# ---------------------------------------------------------------------------
def amax_lens(ni: int) -> float:
    """The largest scale factor of lens bin ni (the mirror of amin_lens), or amax_source's value when the bin has
    magnification bias.

    Translates: cosmolike/redshift_spline.c#amax_lens (3ab49b0)

    ni: lens tomographic bin index (0 .. clustering_nbin-1).
    Returns the largest scale factor the bin's projection kernels support.
    """
    # Range check (C lines 264-267).
    if ni < 0 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)

    # The stretched lower edge (C lines 269-272).
    zmin = \
        (structs.redshift.clustering_zdist_z[structs.RANGE_MIN, ni]
         - structs.redshift.clustering_zdist_z[structs.ZDIST_MEAN, ni])*structs.nuisance.photoz[1, 1, ni] \
        + structs.redshift.clustering_zdist_z[structs.ZDIST_MEAN, ni]

    # With magnification, the source sample's bound; otherwise the padded edge (C lines 274-277).
    if bias.gbmag(0.0, ni) != 0:
        return 1. / (1. + max(structs.redshift.shear_zdist_zall[structs.RANGE_MIN], 0.001))  # fmax
    return 1. / (1 + max(zmin - 2.*math.fabs(structs.nuisance.photoz[1, 0, ni]), 0.001))  # fmax


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------

# static double chiref[MAX_SIZE_ARRAYS] = {-1.}; of test_kmax (C line 311): the first entry -1, the rest 0.
_test_kmax_chiref = np.zeros(structs.MAX_SIZE_ARRAYS)
_test_kmax_chiref[0] = -1.


# ---------------------------------------------------------------------------
# Linear-regime scale cut for galaxy clustering.
#
# Tests whether multipole l in lens bin ni maps to a wavenumber inside the
# range where the bias model is trusted:
#
#   k = (l + 0.5) / chiref[ni]  <  kmax = 2*pi / Rmin_bias * coverH0
#
# with like.Rmin_bias in Mpc/h and cosmology.coverH0 converting kmax to
# 1/(c/H0) units, matching chiref. chiref[ni] is the comoving distance to
# the midpoint of the bin's tabulated n(z) range,
# z = (zdist_zmin[ni] + zdist_zmax[ni]) / 2.
#
# Cache invalidation:
# chiref is built on the first call (sentinel
# chiref[0] = -1) and never rebuilt, so later cosmology changes do not
# move the cut. First call must happen outside OpenMP regions.
# ---------------------------------------------------------------------------
def test_kmax(l: float, ni: int) -> int:
    """1 when multipole l of lens bin ni maps to k = (l + 1/2)/chiref[ni] below 2 pi/Rmin_bias, else 0 (no caller).

    Translates: cosmolike/redshift_spline.c#test_kmax (3ab49b0)

    l: multipole; ni: lens tomographic bin index (0 .. clustering_nbin-1).
    Returns 1 when (l, ni) passes the cut, 0 otherwise.
    """
    # The reference distances, built once (C lines 311-318).
    if _test_kmax_chiref[0] < 0:
        for i in range(structs.redshift.clustering_nbin):
            _test_kmax_chiref[i] = cosmo3D.chi(
                1.0/(1. + 0.5 * (structs.redshift.clustering_zdist_z[structs.RANGE_MIN, i] +
                                 structs.redshift.clustering_zdist_z[structs.RANGE_MAX, i])))

    # Range check (C lines 320-323).
    if ni < 0 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)

    # The cut (C lines 325-333).
    R_min = structs.like.Rmin_bias  # set minimum scale to which
                                    # we trust our bias model, in Mpc/h
    kmax = 2.0*math.pi / R_min * structs.cosmology.coverH0

    res = 0
    if (l + 0.5) / _test_kmax_chiref[ni] < kmax:
        res = 1
    return res


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------

# static int N[MAX_SIZE_ARRAYS][MAX_SIZE_ARRAYS] = {{-42}}; static uint64_t cache = 0; of test_zoverlap
# (C lines 374-375): the first entry -42, the rest 0.
_test_zoverlap_N = np.zeros((structs.MAX_SIZE_ARRAYS, structs.MAX_SIZE_ARRAYS), dtype=np.int32)
_test_zoverlap_N[0, 0] = -42
_test_zoverlap_cache = 0  # tomo.random_ggl the map was built with


# ---------------------------------------------------------------------------
# GGL pair admission test: is (lens bin ni, source bin nj) a usable
# galaxy-galaxy lensing pair?
#
# With no exclusion list (tomo.ggl_exclude == NULL) every pair is
# admitted. Otherwise a static lookup table N[lens][source] is built from
# the flat exclusion list: pair k is (ggl_exclude[2k], ggl_exclude[2k+1]),
# k < tomo.N_ggl_exclude. Excluded pairs store 0, all others 1.
#
# Cache invalidation:
# the table is stamped with the tomo.random_ggl key
# it was built with and rebuilds when the stamp differs or while the
# static-initializer sentinel is present (N[0][0] = -42 < -1; built
# entries are 0 or 1).
#
# init_ntomo_powerspectra draws a fresh random_ggl key and evaluates
# every pair single-threaded, so parallel callers only read; the first
# call after a key change must happen outside OpenMP regions.
# ---------------------------------------------------------------------------
def test_zoverlap(ni: int, nj: int) -> int:
    """1 unless (lens ni, source nj) is listed in tomo.ggl_exclude; no redshift test, despite the name.

    Translates: cosmolike/redshift_spline.c#test_zoverlap (3ab49b0)

    ni: lens (clustering) tomographic bin index; nj: source (shear) tomographic bin index.
    Returns 1 when the pair enters the GGL data vector, 0 when excluded.
    """
    global _test_zoverlap_cache

    # Range check (C lines 368-372).
    if ni < 0 or ni > structs.redshift.clustering_nbin - 1 or \
            nj < 0 or nj > structs.redshift.shear_nbin - 1:
        log.log_fatal("invalid bin input (ni, nj) = (%d, %d)", ni, nj)
        raise SystemExit(1)

    # The table of admitted pairs, rebuilt on a new tomo.random_ggl (C lines 373-397).
    if structs.tomo.ggl_exclude is not None:
        if _test_zoverlap_N[0, 0] < -1 or basics.fdiff2(_test_zoverlap_cache, structs.tomo.random_ggl):
            # Suspected bug (see the page): the stamp is written before the map is filled (C line 377), so a thread
            # reading during a rebuild sees a current stamp and a half-built map.
            _test_zoverlap_cache = structs.tomo.random_ggl
            for i in range(structs.redshift.clustering_nbin):
                for j in range(structs.redshift.shear_nbin):
                    _test_zoverlap_N[i, j] = 1
                    for k in range(structs.tomo.N_ggl_exclude):
                        p = k*2+0
                        q = k*2+1
                        if (i == structs.tomo.ggl_exclude[p]) and \
                                (j == structs.tomo.ggl_exclude[q]):
                            _test_zoverlap_N[i, j] = 0
                            break
        return int(_test_zoverlap_N[ni, nj])
    else:
        return 1


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Pair bookkeeping. Every 2-point data vector runs over a flat pair
# index n; the maps below convert between n and the tomographic bin
# pair (i, j). All enumerations are row-major (i outer, j inner):
#
#   GGL, admitted (lens i, source j) pairs only:
#     (i, j) -> test_zoverlap admits? -> counted in order -> n
#     n -> (ZL(n), ZS(n))          (i, j) -> N_ggl(i, j) (-1 = excluded)
#
#   shear-shear / clustering, unordered pairs with z1 <= z2:
#     n -> (Z1(n), Z2(n))          (i, j) -> N_shear(i, j)
#     n -> (ZCL1(n), ZCL2(n))      (i, j) -> N_CL(i, j)
# ---------------------------------------------------------------------------

# static int N[MAX_SIZE_ARRAYS*MAX_SIZE_ARRAYS] = {-42}; static uint64_t cache = 0; of ZL (C lines 441-442).
_ZL_N = np.zeros(structs.MAX_SIZE_ARRAYS*structs.MAX_SIZE_ARRAYS, dtype=np.int32)
_ZL_N[0] = -42
_ZL_cache = 0  # tomo.random_ggl the map was built with


# ---------------------------------------------------------------------------
# Lens bin of the ni-th galaxy-galaxy lensing power spectrum.
#
# Admitted (lens, source) pairs are flattened in row-major order (lens
# outer, source inner, test_zoverlap deciding admission); returns the
# lens bin of pair ni.
#
# Cache invalidation:
# static map with sentinel N[0] = -42; rebuilds while
# N[0] < -1 (never built; built entries are bin indices >= 0) or when the
# stored tomo.random_ggl stamp changes.
#
# Warmed single-threaded by init_ntomo_powerspectra; the first call
# after a key change must happen outside OpenMP regions.
# ---------------------------------------------------------------------------
def ZL(ni: int) -> int:
    """The lens bin of galaxy-galaxy lensing pair ni, over the admitted pairs in row-major order.

    Translates: cosmolike/redshift_spline.c#ZL (3ab49b0)

    ni: GGL power spectrum index (0 .. ggl_Npowerspectra-1).
    Returns the lens (clustering) tomographic bin of that pair.
    """
    global _ZL_cache

    # The map, rebuilt on a new tomo.random_ggl (C lines 443-454).
    if _ZL_N[0] < -1 or basics.fdiff2(_ZL_cache, structs.tomo.random_ggl):
        # Suspected bug (see the page): the stamp is written before the map is filled (C line 444).
        _ZL_cache = structs.tomo.random_ggl
        n = 0
        for i in range(structs.redshift.clustering_nbin):
            for j in range(structs.redshift.shear_nbin):
                if test_zoverlap(i, j):
                    _ZL_N[n] = i
                    n += 1

    # Range check, then the lookup (C lines 456-461).
    if ni < 0 or ni > structs.tomo.ggl_Npowerspectra - 1:
        log.log_fatal("invalid bin input ni = %d (max %d)", ni, structs.tomo.ggl_Npowerspectra)
        raise SystemExit(1)
    return int(_ZL_N[ni])


# static int N[MAX_SIZE_ARRAYS*MAX_SIZE_ARRAYS] = {-42}; static uint64_t cache = 0; of ZS (C lines 486-487).
_ZS_N = np.zeros(structs.MAX_SIZE_ARRAYS*structs.MAX_SIZE_ARRAYS, dtype=np.int32)
_ZS_N[0] = -42
_ZS_cache = 0  # tomo.random_ggl the map was built with


# ---------------------------------------------------------------------------
# Source bin of the nj-th galaxy-galaxy lensing power spectrum.
#
# Same admitted-pair flattening as ZL (lens outer, source inner); returns
# the source bin of pair nj.
#
# Cache invalidation:
# static map with sentinel N[0] = -42; rebuilds while
# N[0] < -1 (never built; built entries are bin indices >= 0) or when the
# stored tomo.random_ggl stamp changes.
#
# Warmed single-threaded by init_ntomo_powerspectra; the first call
# after a key change must happen outside OpenMP regions.
# ---------------------------------------------------------------------------
def ZS(nj: int) -> int:
    """The source bin of galaxy-galaxy lensing pair nj, over the admitted pairs in row-major order.

    Translates: cosmolike/redshift_spline.c#ZS (3ab49b0)

    nj: GGL power spectrum index (0 .. ggl_Npowerspectra-1).
    Returns the source (shear) tomographic bin of that pair.
    """
    global _ZS_cache

    # The map, rebuilt on a new tomo.random_ggl (C lines 488-499).
    if _ZS_N[0] < -1 or basics.fdiff2(_ZS_cache, structs.tomo.random_ggl):
        # Suspected bug (see the page): the stamp is written before the map is filled (C line 489).
        _ZS_cache = structs.tomo.random_ggl
        n = 0
        for i in range(structs.redshift.clustering_nbin):
            for j in range(structs.redshift.shear_nbin):
                if test_zoverlap(i, j):
                    _ZS_N[n] = j
                    n += 1

    # Range check, then the lookup (C lines 501-506).
    if nj < 0 or nj > structs.tomo.ggl_Npowerspectra - 1:
        log.log_fatal("invalid bin input nj = %d (max %d)", nj, structs.tomo.ggl_Npowerspectra)
        raise SystemExit(1)
    return int(_ZS_N[nj])


# static int N[MAX_SIZE_ARRAYS][MAX_SIZE_ARRAYS] = {{-42}}; static uint64_t cache = 0; of N_ggl (C lines 535-536).
_N_ggl_N = np.zeros((structs.MAX_SIZE_ARRAYS, structs.MAX_SIZE_ARRAYS), dtype=np.int32)
_N_ggl_N[0, 0] = -42
_N_ggl_cache = 0  # tomo.random_ggl the map was built with


# ---------------------------------------------------------------------------
# GGL power spectrum index of lens bin ni and source bin nj.
#
# Inverse of (ZL, ZS): admitted pairs are numbered in row-major order
# (lens outer, source inner) and excluded pairs store -1.
#
# Cache invalidation:
# static map stamped with tomo.random_ggl. The
# rebuild guard is N[0][0] < -1, so the static-initializer sentinel (-42)
# triggers the first build and a changed stamp triggers later ones; an
# excluded pair (0, 0) stores -1, which does not satisfy the guard, so it
# does not force a rebuild.
#
# Warmed single-threaded by init_ntomo_powerspectra; the first call
# after a key change must happen outside OpenMP regions.
# ---------------------------------------------------------------------------
def N_ggl(ni: int, nj: int) -> int:
    """The galaxy-galaxy lensing pair index of (lens ni, source nj), the inverse of ZL and ZS; -1 when excluded.

    Translates: cosmolike/redshift_spline.c#N_ggl (3ab49b0)

    ni: lens (clustering) tomographic bin index; nj: source (shear) tomographic bin index.
    Returns the pair index (0 .. ggl_Npowerspectra-1), or -1 when the pair is excluded.
    """
    global _N_ggl_cache

    # The map, rebuilt on a new tomo.random_ggl (C lines 537-551).
    if _N_ggl_N[0, 0] < -1 or basics.fdiff2(_N_ggl_cache, structs.tomo.random_ggl):
        # Suspected bug (see the page): the stamp is written before the map is filled (C line 538).
        _N_ggl_cache = structs.tomo.random_ggl
        n = 0
        for i in range(structs.redshift.clustering_nbin):
            for j in range(structs.redshift.shear_nbin):
                if test_zoverlap(i, j):
                    _N_ggl_N[i, j] = n
                    n += 1
                else:
                    _N_ggl_N[i, j] = -1

    # Range check, then the lookup (C lines 552-558).
    if ni < 0 or ni > structs.redshift.clustering_nbin - 1 or \
            nj < 0 or nj > structs.redshift.shear_nbin - 1:
        log.log_fatal("invalid bin input (ni, nj) = (%d, %d)", ni, nj)
        raise SystemExit(1)
    return int(_N_ggl_N[ni, nj])


# static int N[MAX_SIZE_ARRAYS*MAX_SIZE_ARRAYS] = {-42}; of Z1 (C line 581).
_Z1_N = np.zeros(structs.MAX_SIZE_ARRAYS*structs.MAX_SIZE_ARRAYS, dtype=np.int32)
_Z1_N[0] = -42


# ---------------------------------------------------------------------------
# First source bin of the ni-th shear-shear power spectrum.
#
# Shear pairs (z1, z2) with z1 <= z2 are numbered in row-major order:
# (0,0), (0,1), ..., (0,nbin-1), (1,1), ...; returns z1 of pair ni.
#
# Cache invalidation:
# built once, on the first call (sentinel N[0] = -42,
# rebuilt while N[0] < -1; built entries are >= 0). There is no
# invalidation key: the layout depends only on redshift.shear_nbin.
# First call must happen outside OpenMP regions.
# ---------------------------------------------------------------------------
def Z1(ni: int) -> int:
    """The first bin z1 of shear pair ni, over z1 <= z2 in row-major order; the map is built once.

    Translates: cosmolike/redshift_spline.c#Z1 (3ab49b0)

    ni: shear power spectrum index (0 .. shear_Npowerspectra-1).
    Returns the first source bin z1 of that pair.
    """
    # The map, built on the first call (C lines 582-593).
    if _Z1_N[0] < -1:
        n = 0
        for i in range(structs.redshift.shear_nbin):
            for j in range(i, structs.redshift.shear_nbin):
                _Z1_N[n] = i
                n += 1

    # Range check, then the lookup (C lines 595-601).
    if ni < 0 or ni > structs.tomo.shear_Npowerspectra - 1:
        log.log_fatal("invalid bin input ni = %d (max = %d)",
                      ni, structs.tomo.shear_Npowerspectra)
        raise SystemExit(1)
    return int(_Z1_N[ni])


# static int N[MAX_SIZE_ARRAYS*MAX_SIZE_ARRAYS] = {-42}; of Z2 (C line 623).
_Z2_N = np.zeros(structs.MAX_SIZE_ARRAYS*structs.MAX_SIZE_ARRAYS, dtype=np.int32)
_Z2_N[0] = -42


# ---------------------------------------------------------------------------
# Second source bin of the nj-th shear-shear power spectrum.
#
# Same z1 <= z2 row-major pair layout as Z1; returns z2 of pair nj.
#
# Cache invalidation:
# built once, on the first call (sentinel N[0] = -42,
# rebuilt while N[0] < -1; built entries are >= 0). There is no
# invalidation key: the layout depends only on redshift.shear_nbin.
# First call must happen outside OpenMP regions.
# ---------------------------------------------------------------------------
def Z2(nj: int) -> int:
    """The second bin z2 of shear pair nj, over z1 <= z2 in row-major order; the map is built once.

    Translates: cosmolike/redshift_spline.c#Z2 (3ab49b0)

    nj: shear power spectrum index (0 .. shear_Npowerspectra-1).
    Returns the second source bin z2 of that pair.
    """
    # The map, built on the first call (C lines 624-635).
    if _Z2_N[0] < -1:
        n = 0
        for i in range(structs.redshift.shear_nbin):
            for j in range(i, structs.redshift.shear_nbin):
                _Z2_N[n] = j
                n += 1

    # Range check, then the lookup (C lines 637-643).
    if nj < 0 or nj > structs.tomo.shear_Npowerspectra - 1:
        log.log_fatal("invalid bin input nj = %d (max = %d)",
                      nj, structs.tomo.shear_Npowerspectra)
        raise SystemExit(1)
    return int(_Z2_N[nj])


# static int N[MAX_SIZE_ARRAYS][MAX_SIZE_ARRAYS] = {{-42}}; of N_shear (C line 667).
_N_shear_N = np.zeros((structs.MAX_SIZE_ARRAYS, structs.MAX_SIZE_ARRAYS), dtype=np.int32)
_N_shear_N[0, 0] = -42


# ---------------------------------------------------------------------------
# Shear-shear power spectrum index of source bin pair (ni, nj).
#
# Inverse of (Z1, Z2) with symmetric storage, N[i][j] = N[j][i], so the
# bin order does not matter. Indices follow the Z1/Z2 row-major layout
# over pairs with z1 <= z2.
#
# Cache invalidation:
# built once, on the first call (sentinel
# N[0][0] = -42, rebuilt while N[0][0] < -1; built entries are >= 0).
# There is no invalidation key: the layout depends only on
# redshift.shear_nbin. First call must happen outside OpenMP regions.
# ---------------------------------------------------------------------------
def N_shear(ni: int, nj: int) -> int:
    """The shear pair index of source bins (ni, nj), symmetric in its arguments; the map is built once.

    Translates: cosmolike/redshift_spline.c#N_shear (3ab49b0)

    ni, nj: source tomographic bin indices (0 .. shear_nbin-1).
    Returns the shear power spectrum index (0 .. shear_Npowerspectra-1).
    """
    # The map, built on the first call (C lines 668-680).
    if _N_shear_N[0, 0] < -1:
        n = 0
        for i in range(structs.redshift.shear_nbin):
            for j in range(i, structs.redshift.shear_nbin):
                _N_shear_N[i, j] = n
                _N_shear_N[j, i] = n
                n += 1

    # Range check, then the lookup (C lines 682-688).
    ntomo = structs.redshift.shear_nbin
    if ni < 0 or ni > ntomo - 1 or nj < 0 or nj > ntomo - 1:
        log.log_fatal("invalid bin input (ni, nj) = (%d, %d) (max = %d)", ni, nj, ntomo)
        raise SystemExit(1)
    return int(_N_shear_N[ni, nj])


# static int N[MAX_SIZE_ARRAYS*MAX_SIZE_ARRAYS] = {-42}; of ZCL1 (C line 712).
_ZCL1_N = np.zeros(structs.MAX_SIZE_ARRAYS*structs.MAX_SIZE_ARRAYS, dtype=np.int32)
_ZCL1_N[0] = -42


# ---------------------------------------------------------------------------
# First lens bin of the ni-th clustering bin pair.
#
# Clustering pairs (zcl1, zcl2) with zcl1 <= zcl2 are numbered in
# row-major order, as in Z1; returns zcl1 of pair ni. The bound check
# uses tomo.clustering_Npowerspectra.
#
# Cache invalidation:
# built once, on the first call (sentinel N[0] = -42,
# rebuilt while N[0] < -1; built entries are >= 0). There is no
# invalidation key: the layout depends only on redshift.clustering_nbin.
# First call must happen outside OpenMP regions.
# ---------------------------------------------------------------------------
def ZCL1(ni: int) -> int:
    """The first bin of clustering pair ni, laid out as Z1; the map is built once.

    Translates: cosmolike/redshift_spline.c#ZCL1 (3ab49b0)

    ni: clustering power spectrum index (0 .. clustering_Npowerspectra-1).
    Returns the first lens bin zcl1 of that pair.
    """
    # The map, built on the first call (C lines 713-724).
    if _ZCL1_N[0] < -1:
        n = 0
        for i in range(structs.redshift.clustering_nbin):
            for j in range(i, structs.redshift.clustering_nbin):
                _ZCL1_N[n] = i
                n += 1

    # Range check, then the lookup (C lines 726-732).
    if ni < 0 or ni > structs.tomo.clustering_Npowerspectra - 1:
        log.log_fatal("invalid bin input ni = %d (max %d)", ni,
                      structs.tomo.clustering_Npowerspectra)
        raise SystemExit(1)
    return int(_ZCL1_N[ni])


# static int N[MAX_SIZE_ARRAYS*MAX_SIZE_ARRAYS] = {-42}; of ZCL2 (C line 755).
_ZCL2_N = np.zeros(structs.MAX_SIZE_ARRAYS*structs.MAX_SIZE_ARRAYS, dtype=np.int32)
_ZCL2_N[0] = -42


# ---------------------------------------------------------------------------
# Second lens bin of the nj-th clustering bin pair.
#
# Same zcl1 <= zcl2 row-major pair layout as ZCL1; returns zcl2 of pair
# nj. The bound check uses tomo.clustering_Npowerspectra.
#
# Cache invalidation:
# built once, on the first call (sentinel N[0] = -42,
# rebuilt while N[0] < -1; built entries are >= 0). There is no
# invalidation key: the layout depends only on redshift.clustering_nbin.
# First call must happen outside OpenMP regions.
# ---------------------------------------------------------------------------
def ZCL2(nj: int) -> int:
    """The second bin of clustering pair nj, laid out as Z2; the map is built once.

    Translates: cosmolike/redshift_spline.c#ZCL2 (3ab49b0)

    nj: clustering power spectrum index (0 .. clustering_Npowerspectra-1).
    Returns the second lens bin zcl2 of that pair.
    """
    # The map, built on the first call (C lines 756-767).
    if _ZCL2_N[0] < -1:
        n = 0
        for i in range(structs.redshift.clustering_nbin):
            for j in range(i, structs.redshift.clustering_nbin):
                _ZCL2_N[n] = j
                n += 1

    # Range check, then the lookup (C lines 769-775).
    if nj < 0 or nj > structs.tomo.clustering_Npowerspectra - 1:
        log.log_fatal("invalid bin input nj = %d (max %d)", nj,
                      structs.tomo.clustering_Npowerspectra)
        raise SystemExit(1)
    return int(_ZCL2_N[nj])


# static int N[MAX_SIZE_ARRAYS][MAX_SIZE_ARRAYS] = {{-42}}; of N_CL (C line 799).
_N_CL_N = np.zeros((structs.MAX_SIZE_ARRAYS, structs.MAX_SIZE_ARRAYS), dtype=np.int32)
_N_CL_N[0, 0] = -42


# ---------------------------------------------------------------------------
# Clustering pair index of lens bin pair (ni, nj).
#
# Inverse of (ZCL1, ZCL2) with symmetric storage, N[i][j] = N[j][i], over
# the zcl1 <= zcl2 row-major pair layout.
#
# Cache invalidation:
# built once, on the first call (sentinel
# N[0][0] = -42, rebuilt while N[0][0] < -1; built entries are >= 0).
# There is no invalidation key: the layout depends only on
# redshift.clustering_nbin. First call must happen outside OpenMP
# regions.
# ---------------------------------------------------------------------------
def N_CL(ni: int, nj: int) -> int:
    """The clustering pair index of lens bins (ni, nj), symmetric in its arguments; the map is built once.

    Translates: cosmolike/redshift_spline.c#N_CL (3ab49b0)

    ni, nj: lens tomographic bin indices (0 .. clustering_nbin-1).
    Returns the pair index in the zcl1 <= zcl2 enumeration.
    """
    # The map, built on the first call (C lines 800-812).
    if _N_CL_N[0, 0] < -1:
        n = 0
        for i in range(structs.redshift.clustering_nbin):
            for j in range(i, structs.redshift.clustering_nbin):
                _N_CL_N[i, j] = n
                _N_CL_N[j, i] = n
                n += 1

    # Range check, then the lookup (C lines 814-820).
    ntomo = structs.redshift.clustering_nbin
    if ni < 0 or ni > ntomo - 1 or nj < 0 or nj > ntomo - 1:
        log.log_fatal("invalid bin input (ni, nj) = (%d, %d) (max = %d)", ni, nj, ntomo)
        raise SystemExit(1)
    return int(_N_CL_N[ni, nj])


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# Shear routines for redshift distributions
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Raw (unnormalized) histogram lookup for the source galaxy redshift
# distribution in tomography bin ni.
#
# Locates the histogram cell containing z by direct index on the uniform
# grid stored in redshift.shear_zdist_table (row ntomo holds the z nodes)
# and returns its stored density:
#
#   nj = floor((z - z_v[0]) / dz),  dz = (z_v[nzbins-1] - z_v[0])
#                                        / (nzbins - 1)
# ---------------------------------------------------------------------------
def zdistr_histo_n(z: float, ni: int) -> float:
    """The raw source histogram value of the cell containing z; used only to build the midpoint table.

    Translates: cosmolike/redshift_spline.c#zdistr_histo_n (3ab49b0)

    z: redshift; ni: source tomographic bin index (0 .. shear_nbin-1).
    Returns the tabulated n(z) value; 0 outside [zmin_all, zmax_all).
    """
    # The table must be loaded (C lines 851-854).
    if structs.redshift.shear_zdist_table is None:
        log.log_fatal("redshift n(z) not loaded")
        raise SystemExit(1)

    # The cell by direct index on the node grid (C lines 855-872).
    res = 0.0
    if (z >= structs.redshift.shear_zdist_zall[structs.RANGE_MIN]) and \
            (z < structs.redshift.shear_zdist_zall[structs.RANGE_MAX]):
        ntomo = structs.redshift.shear_nbin
        nzbins = structs.redshift.shear_nzbins
        tab = structs.redshift.shear_zdist_table
        z_v = structs.redshift.shear_zdist_table[ntomo]

        dz_histo = (z_v[nzbins - 1] - z_v[0]) / (float(nzbins) - 1.)
        zhisto_min = z_v[0]
        nj = int(math.floor((z - zhisto_min) / dz_histo))
        if ni < 0 or ni > ntomo-1 or nj < 0 or nj > nzbins-1:
            log.log_fatal("invalid bin input (zbin = ni, bin = nj) = (%d, %d)", ni, nj)
            raise SystemExit(1)
        res = tab[ni][nj]
    return res


# The cache record of nz_histogram_akima, a struct local to that function in C (C lines 939-952).
class nz_akima_cache:
    """Source and lens samples are rebuilt independently. Each record owns its arrays and GSL workspaces; only
    serial cache preparation writes it (C lines 937-952)."""

    def __init__(self) -> None:
        self.cache: np.ndarray = np.zeros(4, dtype=np.uint64)  # histogram, convention, lookup and preparation
        self.table: np.ndarray | None = None  # double**: ntomo density rows + z row, each of length nfine
        self.edges: np.ndarray | None = None  # double*: nzbins + 1 original histogram edges
        self.coeff: np.ndarray | None = None  # double***: [tomographic bin][polynomial power - 1][interval]
        self.prepared: np.ndarray | None = None  # double**: ntomo density rows + edges, nprep + 2 slots each
        self.knots: np.ndarray | None = None  # double*: nprep + 2 sample positions in preparation units
        self.splines: list | None = None  # gsl_spline**: one reusable GSL workspace per tomographic bin
        self.ntomo_cache: int = 0  # allocated tomographic bin count
        self.nzbins_cache: int = 0  # allocated input cell count
        self.nprep_cache: int = 0  # allocated preparation cell count (3x, 5x or 7x)
        self.nfine_cache: int = 0  # allocated final lookup node count
        self.inv_dz: float = 0.0  # inverse final-grid spacing in redshift


# static struct nz_akima_cache storage[2]; of nz_histogram_akima (C line 954): one record per sample.
_nz_histogram_akima_storage = [nz_akima_cache(), nz_akima_cache()]


# ---------------------------------------------------------------------------
# Optional histogram/Akima density for a source (sample=0) or lens (sample=1).
#
# INPUT HISTOGRAM:
#   Each input value is a density: multiplying it by the bin width gives
#   the probability in that bin before normalization. The z column means:
#     - Z_LOW (0): left bin edges. The last bin repeats the previous width.
#     - Z_MID (1): bin centres. Edges lie halfway between adjacent centres;
#       the outer edges extend by half the nearest centre spacing.
#
# 1. FIXED HISTOGRAM PREPARATION:
#   Replace the input by preparation_factor * nzbins equal-width cells.
#   The user chooses three, five or seven, independently of accuracy.
#   For uniform input, each bin becomes that many equal-density cells;
#   all three odd factors retain an output centre at the original bin centre.
#   For irregular input, a new cell may overlap several old bins: add their
#   overlap probabilities and divide by the new cell width. Normalize these
#   densities by the input histogram's total probability.
#
#   Increasing the first factor narrows transitions between bins and
#   changes the reconstructed n(z). It does not refine the same smooth model.
#   For irregular input, uniform remapping need not retain every old centre.
#
# 2. SMOOTH CURVE AND FAST LOOKUP:
#   Fit Akima through the prepared cell centres, joining their densities
#   with cubic polynomials. Extra endpoint samples let the curve reach
#   both histogram edges; their placement is explained beside the fit.
#
#   Split each polynomial into smaller intervals for the final table.
#   This stores the SAME curve: there is no second spline fit. The number
#   of subdivisions is ceil(max(4, nz_fine_sampling_factor) / prep_factor).
#   At the default lookup density, 3x preparation gets 2x subdivision;
#   5x and 7x need none. Every curve stays fixed under refinement.
#   Uniform spacing locates the required interval without a binary search.
#
# PROBABILITY:
#   For uniform input, repeated densities per bin and the endpoint
#   padding preserve total probability to rounding. Smoothing transfers
#   probability between neighbouring bins, so individual bin areas change.
#   For irregular input, the overlap step preserves the total, but the
#   Akima fit need not. General Akima curves can also dip below zero.
#   This reader applies no extra normalization, clipping or area correction.
#
# CACHE INVALIDATION:
#   Rebuild when the histogram, edge convention, preparation factor or final
#   grid factor changes. Both grid sizes are checked before reusing storage.
#   Reuse allocated storage whenever its dimensions still match.
#   photoz_interpolation_type has no effect: this reader always uses Akima.
#   Cosmology does not enter this reconstruction. Photo-z shifts and lens
#   stretch change the query coordinates, without rebuilding the table.
#
# PHOTO-Z MODEL:
#   Evaluate the stored curve at z - delta_z. A positive shift moves the
#   distribution to higher redshift. Lens queries also apply the usual
#   stretch and its density Jacobian.
# ---------------------------------------------------------------------------
def nz_histogram_akima(zz: float, nj: int, sample: int) -> float:
    """The histogram-plus-Akima n(z) of bin nj of a sample, with its photo-z shift (and for lenses the stretch and
    1/sigma); a rebuild also writes the sample's ranges in `redshift`.

    Translates: cosmolike/redshift_spline.c#nz_histogram_akima (3ab49b0)

    zz: query redshift, before photo-z shifts/stretch; nj: tomographic bin; sample: 0 source, 1 lens.
    Returns the density at zz; 0 outside the histogram's edges.
    """
    # The sample's record (C lines 954-955).
    t = _nz_histogram_akima_storage[sample]

    # Both samples use the same preparation, but own different input
    # histograms and projection bounds. Select those arrays before rebuilding
    # (C lines 957-974).
    ntomo = structs.redshift.shear_nbin if (0 == sample) \
        else structs.redshift.clustering_nbin
    nzbins = structs.redshift.shear_nzbins if (0 == sample) \
        else structs.redshift.clustering_nzbins

    input = structs.redshift.shear_zdist_table if (0 == sample) \
        else structs.redshift.clustering_zdist_table
    bounds = structs.redshift.shear_zdist_zall if (0 == sample) \
        else structs.redshift.clustering_zdist_zall
    ranges = structs.redshift.shear_zdist_z if (0 == sample) \
        else structs.redshift.clustering_zdist_z

    stamp = structs.redshift.random_shear if (0 == sample) \
        else structs.redshift.random_clustering
    factor = 4 if (structs.Ntable.nz_fine_sampling_factor < 4) \
        else structs.Ntable.nz_fine_sampling_factor

    # The user selects the model. Numerical accuracy can only subdivide its
    # polynomials below; it must not narrow the fitted edge transitions
    # (C lines 976-979).
    prep_factor = float(structs.Ntable.photoz_histogram_akima_factor)  # const double
    nprep = int(math.ceil(prep_factor * nzbins))

    # Akima uses one cubic between each pair of prepared sample positions.
    # Keep every such position in the final grid, so each lookup interval
    # uses just one cubic. Including two endpoint samples gives nprep + 1
    # intervals; subdividing them needs (nprep + 1) * refine + 1 grid points
    # (C lines 981-986).
    refine = int(math.ceil(factor / prep_factor))
    nfine = (nprep + 1) * refine + 1

    # --- 1. REBUILD ONLY WHEN THE RECONSTRUCTION CHANGES --- (C lines 988-997)
    if t.table is None or \
            basics.fdiff2(t.cache[0], stamp) or \
            t.cache[1] != (1 + structs.Ntable.photoz_zmid_convention) or \
            t.cache[2] != factor or \
            t.cache[3] != int(prep_factor):  # (uint64_t) prep_factor
        if nzbins < 2 or input is None:
            log.log_fatal("n(z) needs at least two histogram cells")
            raise SystemExit(1)

        # Preparation storage depends on the number of tomographic bins
        # and prepared redshift cells. Replace it only if those sizes change;
        # new density values with the same sizes reuse the existing storage.
        # Refining the final lookup grid does not enlarge this first stage
        # (C lines 999-1060).
        if t.prepared is None or \
                t.ntomo_cache != ntomo or \
                t.nprep_cache != nprep:
            # These arrays have the old dimensions. Release them before
            # allocating the preparation rows and sample positions below.
            if t.prepared is not None:
                # free(t->prepared): nothing in Python
                t.prepared = None

            if t.knots is not None:
                # free(t->knots): nothing in Python
                t.knots = None

            # Each pointer owns a GSL spline with its own internal storage.
            # Free those objects using the OLD bin count, then free the pointer
            # array itself. Freeing only that array would leak the GSL storage.
            if t.splines is not None:
                for i in range(t.ntomo_cache):
                    gsl.gsl_spline_free(t.splines[i])

                # free(t->splines): nothing in Python
                t.splines = None

            # Each distribution needs its own preparation row and GSL
            # workspace. The two extra slots hold the endpoint copies;
            # the extra row holds preparation-cell edges shared by all bins.
            t.prepared = basics.malloc2d(ntomo + 1, nprep + 2)
            t.knots = basics.malloc1d(nprep + 2)
            t.splines = [None] * ntomo  # malloc(ntomo * sizeof(gsl_spline*))

            if t.splines is None:
                log.log_fatal("Akima workspace allocation failed")
                raise SystemExit(1)

            # Equal spacing lets GSL fit in cell units, 0, 1, 2, ... .
            # The query below converts physical redshift back to grid units.
            for k in range(nprep + 2):
                t.knots[k] = k

            # Give each bin a separate Akima workspace: the fits below
            # run in parallel and must not share GSL's mutable working arrays.
            # Allocate them here, before entering the parallel region.
            for i in range(ntomo):
                t.splines[i] = gsl.gsl_spline_alloc(gsl.gsl_interp_akima, nprep + 2)

                if t.splines[i] is None:
                    log.log_fatal("Akima allocation failed")
                    raise SystemExit(1)

            # Increasing the factor requires larger GSL workspaces even when the
            # original input dimensions are unchanged. Record the allocated size.
            t.nprep_cache = nprep

        # The final lookup may be refined without changing the Akima
        # preparation. Resize its values and coefficients separately, keeping
        # the same fitted curve on a denser grid (C lines 1062-1083).
        if t.table is None or \
                t.ntomo_cache != ntomo or \
                t.nfine_cache != nfine:
            if t.table is not None:
                # free(t->table): nothing in Python
                t.table = None

            if t.coeff is not None:
                # free(t->coeff): nothing in Python
                t.coeff = None

            # Store each density row and its linear/quadratic/cubic
            # coefficients. The final table row holds the shared redshift grid.
            t.table = basics.malloc2d(ntomo + 1, nfine)
            t.coeff = basics.malloc3d(ntomo, 3, nfine)

            t.ntomo_cache = ntomo
            t.nfine_cache = nfine

        # Original edges are needed for the overlap calculation and the
        # runtime range check. Their array size depends only on the input
        # histogram, not on either uniform grid (C lines 1085-1096).
        if t.edges is None or \
                t.nzbins_cache != nzbins:
            if t.edges is not None:
                # free(t->edges): nothing in Python
                t.edges = None

            t.edges = basics.malloc1d(nzbins + 1)
            t.nzbins_cache = nzbins

        # --- 2. TURN THE INPUT HISTOGRAM INTO UNIFORM CELL AVERAGES ---
        # A uniform grid makes later queries arithmetic, even when the input
        # bin widths differ. This is a change of representation, not a spline.
        #
        # Density rows come first in the input table; its final row is
        # the z column. Convert that column to bin edges using the selected
        # left-edge or centre convention before calculating overlap areas
        # (C lines 1098-1111).
        histogram = input  # (const double* const*) input
        z = histogram[ntomo]

        for k in range(nzbins + 1):
            t.edges[k] = basics.histogram_bin_edge(
                z, nzbins, k, structs.Ntable.photoz_zmid_convention)

        # For a prepared cell J of width dx, use
        #
        #   density[J] = sum_k(input_density[k] * overlap_width[J,k])
        #                / (dx * input_total_area).
        #
        # Multiplication by dx recovers the probability assigned to J. Since
        # the new cells cover the old ones without gaps, summing those masses
        # preserves the total. For uniform input this just repeats each bin's
        # density; an edge inside a new cell instead contributes a weighted mix
        # (C lines 1113-1123).
        basics.histogram_upsample_uniform(
            t.edges, histogram, ntomo, nzbins, nprep, t.prepared)

        # dx is the preparation-cell width. The lookup grid starts at
        # the extra sample half a cell before the first histogram edge and
        # ends half a cell beyond the last edge. Its spacing is dx/refine
        # (C lines 1125-1133).
        dx = (t.edges[nzbins] - t.edges[0]) / nprep
        t.inv_dz = (nfine - 1) / ((nprep + 1) * dx)

        for k in range(nfine):
            t.table[ntomo][k] = t.edges[0] - 0.5 * dx + k / t.inv_dz

        # The extra row of prepared holds cell edges, not densities.
        # Use the full input range for the common projection bounds. Each
        # tomographic bin below also gets its own bounds after omitting tails
        # below about 1e-8 of its peak. This only sets integration limits;
        # it does not remove those tail values from the stored n(z)
        # (C lines 1135-1142).
        fine = t.prepared[ntomo]
        bounds[structs.RANGE_MIN] = max(fine[0], 1.e-5)  # fmax
        bounds[structs.RANGE_MAX] = fine[nprep]

        # --- 3. SET PROJECTION BOUNDS AND FIT EACH TOMOGRAPHIC CURVE ---
        # Each tomographic bin owns its spline and output rows, so parallel
        # fits never modify another bin's workspace (C lines 1144-1204).
        # OpenMP: parallel for schedule(static) over i (C line 1147)
        for i in range(ntomo):
            # Measure the largest density in this tomographic bin. The tail
            # cutoff is relative to this peak, so rescaling the whole n(z)
            # would not change which cells define its integration bounds.
            peak = 0.0
            for k in range(nprep):
                peak = max(peak, t.prepared[i][k])  # fmax

            # Start with every cell included. Only trim the two outer tails;
            # low-density gaps between peaks must remain inside the range.
            first = 0
            last = nprep - 1

            # From low redshift, skip cells below about 1e-8 of the peak.
            # first < last prevents the selected range from becoming empty.
            while first < last and t.prepared[i][first] <= 0.999e-8 * peak:
                first += 1

            # Apply the same relative-density cutoff from high redshift.
            # This threshold does not bound the total probability in the tails.
            while last > first and t.prepared[i][last] <= 0.999e-8 * peak:
                last -= 1

            # Use the retained cell edges: a centre would discard half a cell.
            ranges[structs.RANGE_MIN][i] = max(fine[first], 1.001e-5) if (0 == sample) \
                else fine[first]  # fmax
            ranges[structs.RANGE_MAX][i] = fine[last + 1]

            # Akima interpolates only between its first and last sample.
            # Our samples sit at cell centres, half a cell inside either edge.
            # Add a sample half a cell OUTSIDE each edge, repeating the nearest
            # cell's density. Both histogram edges then lie inside the fitted
            # range, so their remaining half-cells can be evaluated normally.
            # Queries outside the histogram still return zero below.
            #
            # Move the existing samples right to make room for the left copy.
            # Work backwards so each value is read before its slot is overwritten.
            for k in range(nprep, 0, -1):
                t.prepared[i][k] = t.prepared[i][k - 1]

            t.prepared[i][0] = t.prepared[i][1]
            t.prepared[i][nprep + 1] = t.prepared[i][nprep]

            # Fit once, then store the SAME polynomial on smaller intervals.
            # For example, if one Akima piece is P(u) = a + b*u + c*u^2 + d*u^3,
            # a subinterval starting at u0 with width h stores P(u0 + h*t).
            # Expanding this expression changes coefficients, not the curve.
            # Thus an accuracy boost refines lookup storage without moving the
            # histogram edge or applying a second smoothing operation.
            # akima_upsample_uniform performs this algebra and stores each piece.
            basics.akima_upsample_uniform(t.knots, t.prepared[i], nprep + 2, refine,
                                          t.splines[i], t.table[i], t.coeff[i])

        # All parallel fits have finished. Only now mark this reconstruction
        # current, so subsequent queries reuse the completed values and bounds
        # (C lines 1206-1211).
        t.cache[0] = stamp
        t.cache[1] = 1 + structs.Ntable.photoz_zmid_convention  # (uint64_t)
        t.cache[2] = factor  # (uint64_t)
        t.cache[3] = int(prep_factor)  # (uint64_t) prep_factor

    # Range check (C lines 1214-1217).
    if nj < 0 or nj >= ntomo:
        log.log_fatal("nj = %d bin outside range (max = %d)", nj, ntomo)
        raise SystemExit(1)

    # --- 4. ANSWER A QUERY WITHOUT REFITTING OR SEARCHING --- (C lines 1219-1220)
    zz -= structs.nuisance.photoz[sample, 0, nj]

    # Only lenses have a stretch. Skipping the identity transform avoids
    # rounding a point across an endpoint by subtracting/restoring its mean
    # (C lines 1222-1228).
    stretch = 1.0 if (0 == sample) else structs.nuisance.photoz[1, 1, nj]
    if 1.0 != stretch:
        mean = structs.redshift.clustering_zdist_z[structs.ZDIST_MEAN, nj]
        zz = (zz - mean) / stretch + mean

    # Outside the histogram's edges, zero (C lines 1230-1234).
    fine = t.table[ntomo]

    if zz < t.edges[0] or zz >= t.edges[nzbins]:
        return 0.0

    # r counts final-grid intervals from the first stored redshift.
    # Its integer part selects an interval; del gives the position within
    # that interval, from zero to one. The stored coefficients already
    # include its width: n(z) = y + b*del + c*del^2 + d*del^3
    # (C lines 1236-1248).
    r = (zz - fine[0]) * t.inv_dz
    index = int(min(r, nfine - 2))  # (int) fmin
    del_ = r - index  # del in C (a Python keyword)
    y = t.table[nj]
    b = t.coeff[nj][0]
    c = t.coeff[nj][1]
    d = t.coeff[nj][2]
    value = \
        y[index] + del_ * (b[index] + del_ * (c[index] + del_ * d[index]))

    # A stretch widens dz by this factor. Divide the density by it so
    # n(z) dz retains the same probability under the coordinate change
    # (C lines 1250-1252).
    return value / stretch


# The static locals of nz_source_photoz (C lines 1337-1345), with C's initial values (zero, NULL).
_nz_source_photoz_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_nz_source_photoz_table: np.ndarray | None = None
_nz_source_photoz_photoz_splines: list = [None] * (structs.MAX_SIZE_ARRAYS+1)
# uniform fine grid for direct-index evaluation (no binary search)
# fine[0] = table_fine (y values), fine[1] = c_fine (spline coefficients)
_nz_source_photoz_fine: np.ndarray | None = None
_nz_source_photoz_zmin_fine = 0.0
_nz_source_photoz_inv_dz_fine = 0.0
_nz_source_photoz_nzbins_fine = 0


# ---------------------------------------------------------------------------
# Photometric redshift distribution n(z) for source tomographic bin nj.
#
# PHYSICS:
#   Returns the normalized redshift distribution of source (background)
#   galaxies in tomographic bin nj, evaluated at redshift zz. This
#   function is called inside the Limber projection integrals for every
#   probe involving source galaxies (shear-shear, galaxy-shear, CMB
#   lensing × shear), where it enters through the radial weight
#   functions W_kappa, W_source, and g_tomo.
#
# PHOTO-Z MODEL:
#   The raw histogram n_raw(z, i) from the survey (accessed via
#   zdistr_histo_n) is normalized per bin:
#     n_i(z) = n_raw(z, i) / ∫ n_raw(z', i) dz'
#
#   A combined distribution (stored in table[0]) sums over all bins
#   weighted by their fractional contribution to the total sample.
#
#   At query time, a shift photo-z model is applied:
#     z → z − Δz_i
#   where Δz_i = nuisance.photoz[0][0][nj] is the per-bin shift.
#   Unlike nz_lens_photoz, there is no stretch factor — only a shift.
#
# RECONSTRUCTION CHOICE:
#   photoz_histogram_akima = 0 follows the midpoint path described below.
#   Value 1 delegates to nz_histogram_akima: fixed 3x, 5x or 7x preparation,
#   then Akima with exact subdivision for the uniform lookup. That helper
#   explains its support, probability changes and independent caches.
#
# NUMERICAL SCHEME (DEFAULT MIDPOINT PATH):
#   Two-stage interpolation for speed on the hot path:
#
#   raw histogram -> normalize per bin -> GSL spline on the node grid
#     -> resample onto a uniform fine grid
#     -> tridiagonal solve for the cubic coefficients
#     -> hot path: direct-index lookup + Horner cubic
#
#   Stage 1: prepare the default midpoint reconstruction on a cache rebuild.
#     - Place the samples. photoz_zmid_convention selects left edges
#       (Z_LOW: density at z + dz/2) or centres (Z_MID: density at z).
#     - Fit the normalized samples. photoz_interpolation_type selects
#       natural cubic (default), linear or Steffen interpolation.
#     - Sample that curve on the uniform fine grid, with
#       nz_fine_sampling_factor * nzbins + 1 nodes. Compute its natural
#       cubic coefficients with spline_coeffs_uniform.
#
#   The histogram is normalized before these fits. Neither fit explicitly
#   conserves individual cell probabilities or renormalizes its own area.
#   Uniform-grid preparation is mandatory. GSL is used only during
#   preparation; all integrand queries evaluate the stored cubic directly.
#
#   Stage 2 (hot path, called millions of times per likelihood): one
#   multiply computes the fine-grid index (no binary search, no GSL
#   function-pointer dispatch), then a Horner-form cubic.
#
# Cache invalidation:
#   Recomputes when redshift.random_shear changes, which tracks:
#     - source n(z) histogram values
#     - number of bins, redshift range, bin edges
#   Also recomputes when Ntable.photoz_interpolation_type or
#   Ntable.photoz_zmid_convention change, via the packed settings key
#   described above the rebuild condition, and when
#   Ntable.nz_fine_sampling_factor changes (init_accuracy_boost scales
#   it; without this key a boost set after the n(z) is loaded would
#   keep the fine grid of the old factor).
# ---------------------------------------------------------------------------
def nz_source_photoz(zz: float, nj: int) -> float:
    """The source n(z - dz) of bin nj: the Akima path when Ntable.photoz_histogram_akima is 1, else the midpoint
    path (a GSL fit through the normalized histogram, resampled on a uniform grid, and a natural cubic there).

    Translates: cosmolike/redshift_spline.c#nz_source_photoz (3ab49b0)

    zz: redshift at which to evaluate (before photo-z shift); nj: source tomographic bin index (0 .. shear_nbin-1).
    Returns n(z - dz_nj, nj); 0 outside the tabulated range.
    """
    global _nz_source_photoz_table, _nz_source_photoz_fine, _nz_source_photoz_zmin_fine
    global _nz_source_photoz_inv_dz_fine, _nz_source_photoz_nzbins_fine

    # The default path below retains the original midpoint reconstruction (C lines 1332-1335).
    if 1 == structs.Ntable.photoz_histogram_akima:
        return nz_histogram_akima(zz, nj, 0)

    # --- 1. DECIDE WHETHER THE STORED CURVE CAN BE REUSED ---
    # The histogram stamp changes when its values or dimensions change.
    # The other keys track the interpretation of the z column and the
    # interpolation grids. Cosmology and photo-z shifts do not change the
    # curve itself, so they must not force this preparation to run again.
    #
    # Pack interpolation type and edge convention into separate bit ranges:
    #   key = 1 + type + 8*convention.
    # Types 0..7 cannot overlap the convention's contribution. The added one
    # also distinguishes a valid key from the initially zero static cache.
    # The fine-grid factor has its own key; unrelated Ntable changes do not
    # require rebuilding n(z) (C lines 1347-1368).
    if _nz_source_photoz_table is None or \
            basics.fdiff2(_nz_source_photoz_cache[0], structs.redshift.random_shear) or \
            _nz_source_photoz_cache[1] != (1 + structs.Ntable.photoz_interpolation_type
                                           + 8*structs.Ntable.photoz_zmid_convention) or \
            _nz_source_photoz_cache[2] != structs.Ntable.nz_fine_sampling_factor:
        if _nz_source_photoz_table is None:
            for i in range(structs.MAX_SIZE_ARRAYS+1):
                _nz_source_photoz_photoz_splines[i] = None

        ntomo = structs.redshift.shear_nbin
        nzbins = structs.redshift.shear_nzbins

        # Suspected bug (see the page): the reader frees its table before rebuilding it (C lines 1373-1375), not
        # safe while another thread reads it.
        if _nz_source_photoz_table is not None:
            # free(table): nothing in Python
            _nz_source_photoz_table = None

        # --- 2. PLACE THE ORIGINAL DENSITIES AT THEIR SAMPLE POSITIONS ---
        # This branch treats the tabulated heights as point values at centres.
        # It does not first repeat each histogram cell as the Akima branch does
        # (C lines 1377-1396).
        _nz_source_photoz_table = basics.malloc2d(ntomo + 2, nzbins)
        table = _nz_source_photoz_table
        zmin = structs.redshift.shear_zdist_zall[structs.RANGE_MIN]
        zmax = structs.redshift.shear_zdist_zall[structs.RANGE_MAX]
        dz_histo = (zmax - zmin) / float(nzbins)
        # dz_histo here is the width of the nzbins cells spanning
        # [zmin_all, zmax_all). It equals the node spacing zdistr_histo_n
        # computes as range/(nzbins - 1) over the nzbins file nodes,
        # because the loader places zmax_all one node spacing past the
        # last file node.
        #
        # Z_LOW convention (default): the file z column holds left bin edges,
        # so the tabulated value belongs at the cell center z + dz/2.
        # Z_MID: the column holds the sample points themselves.
        off = 0.0 if (1 == structs.Ntable.photoz_zmid_convention) else 0.5
        for k in range(nzbins):
            table[ntomo+1][k] = zmin + (k + off) * dz_histo

        # --- 3. NORMALIZE THE HISTOGRAM BEFORE INTERPOLATING ---
        # This fixes the discrete histogram sum. A later smooth fit can still
        # move probability between cells and slightly change the total area.
        #
        # Row layout of table (ntomo + 2 rows, nzbins columns):
        #
        #   table[0]        = combined n(z) of the whole sample
        #   table[1..ntomo] = per-bin density samples, normalized by histogram area
        #   table[ntomo+1]  = the z nodes shared by every row
        #
        # NORM[i] = bin i's raw-histogram integral (cell sum times width
        # dz_histo) and norm = sum_i NORM[i], the whole sample's. Dividing
        # bin i by NORM[i] gives each row a unit histogram sum; the
        # combined row then reweights them by the sample fractions
        # NORM[i]/norm:
        #
        #   table[0][k] = sum_i (raw_i(z_k)/NORM[i]) * (NORM[i]/norm)
        #               = sum_i raw_i(z_k) / norm
        #
        # the raw histograms stacked, normalized to unit total integral
        # (C lines 1398-1436).
        NORM = np.zeros(structs.MAX_SIZE_ARRAYS)
        norm = 0
        # OpenMP: parallel for reduction(+ : norm) over i (C line 1420); in C the order of the sum over threads varies
        for i in range(ntomo):
            NORM[i] = 0.0
            for k in range(nzbins):
                z = table[ntomo+1][k]
                NORM[i] += zdistr_histo_n(z, i) * dz_histo
            if not (NORM[i] > 0.0):
                log.log_fatal("zero/negative n(z) normalization for source bin %d", i)
                raise SystemExit(1)
            norm += NORM[i]
        if not (norm > 0.0):
            log.log_fatal("zero/negative total n(z) normalization")
            raise SystemExit(1)

        # The normalized rows and the combined row (C lines 1438-1446).
        # OpenMP: parallel for schedule(static) over k (C line 1438)
        for k in range(nzbins):
            table[0][k] = 0
            for i in range(ntomo):
                z = table[ntomo+1][k]
                table[i + 1][k] = zdistr_histo_n(z, i) / NORM[i]
                table[0][k] += table[i+1][k] * NORM[i] / norm

        # One GSL interpolant per row (C lines 1448-1454).
        for i in range(ntomo+1):
            if _nz_source_photoz_photoz_splines[i] is not None:
                gsl.gsl_interp_free(_nz_source_photoz_photoz_splines[i])

            _nz_source_photoz_photoz_splines[i] = basics.malloc_gsl_interp(nzbins)

        # -----------------------------------------------------------------
        # --- 4. PREPARE A UNIFORM GRID FOR REPEATED INTEGRAND QUERIES ---
        # Fit the original density samples, sample that curve on a finer grid,
        # and fit a natural cubic to those fine samples. Unlike the Akima
        # branch, this IS a second fit, so its accuracy depends on the grid.
        # The benefit is that every later query finds its interval directly:
        # dividing by a constant spacing replaces a binary search
        # (C lines 1455-1478).
        # -----------------------------------------------------------------
        _nz_source_photoz_nzbins_fine = structs.Ntable.nz_fine_sampling_factor*nzbins + 1
        # eps nudges both fine-grid endpoints just inside the spline's
        # native domain [z_0, z_{nzbins-1}], so rounding in the node
        # formula below can never hand gsl_interp_eval_e a point outside
        # it (outside the domain, GSL fails with GSL_EDOM).
        eps = 1e-15
        _nz_source_photoz_zmin_fine = table[ntomo+1][0] + eps
        zmax_fine = table[ntomo+1][nzbins - 1] - eps
        dz_fine = (zmax_fine - _nz_source_photoz_zmin_fine) / (float(_nz_source_photoz_nzbins_fine) - 1)
        _nz_source_photoz_inv_dz_fine = 1.0 / dz_fine

        if _nz_source_photoz_fine is not None:
            # free(fine): nothing in Python
            _nz_source_photoz_fine = None

        _nz_source_photoz_fine = basics.malloc3d(2, ntomo + 1, _nz_source_photoz_nzbins_fine)
        fine = _nz_source_photoz_fine

        # Fit each row, sample it on the fine grid, and solve for the cubic there (C lines 1480-1503).
        # OpenMP: parallel for schedule(static) over i (C line 1480)
        for i in range(ntomo+1):
            status = gsl.gsl_interp_init(_nz_source_photoz_photoz_splines[i],
                                         table[ntomo+1],
                                         table[i],
                                         nzbins)
            if status:
                log.log_fatal(gsl.gsl_strerror(status))
                raise SystemExit(1)
            for k in range(_nz_source_photoz_nzbins_fine):
                z = _nz_source_photoz_zmin_fine + k * dz_fine if (k < _nz_source_photoz_nzbins_fine - 1) \
                    else zmax_fine
                # The inner `int status` shadows the outer one in C (C line 1493).
                status, fine[0][i][k] = gsl.gsl_interp_eval_e(_nz_source_photoz_photoz_splines[i],
                                                              table[ntomo+1], table[i],
                                                              z, None, fine[0][i][k])
                if status:
                    print("gsl_interp_eval_e failed: bin=%d k=%d z=%.10e status=%s\n"
                          % (i, k, z, gsl.gsl_strerror(status)), end="")
                    raise SystemExit(1)
            basics.spline_coeffs_uniform(fine[0][i], _nz_source_photoz_nzbins_fine, dz_fine, fine[1][i])

        # The new stamps (C lines 1504-1508).
        _nz_source_photoz_cache[0] = structs.redshift.random_shear
        # same packed encoding as the rebuild condition above
        _nz_source_photoz_cache[1] = (1 + structs.Ntable.photoz_interpolation_type
                                      + 8*structs.Ntable.photoz_zmid_convention)
        _nz_source_photoz_cache[2] = structs.Ntable.nz_fine_sampling_factor

    # --- 5. EVALUATE THE PREPARED CURVE AT A PHOTO-Z-SHIFTED REDSHIFT ---
    # Everything above belongs to preparation. This part runs at each
    # quadrature point and only reads the completed tables (C lines 1511-1518).
    ntomo = structs.redshift.shear_nbin
    if nj < 0 or nj > ntomo - 1:
        log.log_fatal("nj = %d bin outside range (max = %d)", nj, ntomo)
        raise SystemExit(1)

    # A positive delta-z moves the distribution to higher redshift;
    # evaluating it here therefore queries the stored curve at z - delta-z
    # (C lines 1520-1522).
    zz = zz - structs.nuisance.photoz[0, 0, nj]

    # out-of-support test; the upper bound rebuilds the grid edge:
    # zmin_fine + (nzbins_fine - 1)*dz_fine = zmax_fine
    # (C lines 1524-1528).
    if zz <= _nz_source_photoz_zmin_fine or \
            zz >= _nz_source_photoz_zmin_fine + (_nz_source_photoz_nzbins_fine - 1) / _nz_source_photoz_inv_dz_fine:
        return 0.0
    # -----------------------------------------------------------------------
    # Hot-path cubic spline evaluation on the uniform fine grid.
    #
    # Direct-index lookup: the uniform spacing turns the interval search
    # into one multiply (no binary search, no accelerator):
    #
    #   r     = fractional grid index (floating point)
    #   index = integer part -> left node of the bracketing interval
    #   delx  = (r - index) * dx -> offset from that node, in z
    #
    # On interval [z_i, z_i + dx] the house spline (spline_coeffs_uniform)
    # is the cubic
    #
    #   S(z_i + delx) = y_i + b delx + c_i delx^2 + d delx^3
    #
    # where c = fine[1][..] is the coefficient array the tridiagonal
    # solve in the rebuild produced: the spline's second derivative / 2,
    # with natural boundaries c_0 = c_{n-1} = 0.
    #
    # The other two coefficients follow from two conditions:
    #
    #   S'' runs linearly from 2 c_i to 2 c_{i+1}
    #     -> d = (c_{i+1} - c_i) / (3 dx)
    #
    #   S(z_{i+1}) = y_{i+1}, interpolate the right node
    #     -> b = (y_{i+1} - y_i)/dx - dx (c_{i+1} + 2 c_i)/3
    #
    # The polynomial is evaluated in Horner form (C lines 1529-1567).
    # -----------------------------------------------------------------------
    fine = _nz_source_photoz_fine
    r = (zz - _nz_source_photoz_zmin_fine) * _nz_source_photoz_inv_dz_fine
    index = int(r)
    dx = 1.0 / _nz_source_photoz_inv_dz_fine
    delx = (r - index) * dx
    dy = fine[0][nj+1][index+1] - fine[0][nj+1][index]
    c_i = fine[1][nj+1][index]
    c_i1 = fine[1][nj+1][index+1]
    b = (dy * _nz_source_photoz_inv_dz_fine) - dx * (c_i1 + 2.0 * c_i) / 3.0
    d = (c_i1 - c_i) / (3.0 * dx)
    return fine[0][nj+1][index] + delx * (b + delx * (c_i + delx * d))


@accel.njit_inline
def _nz_source_photoz_nb(zz, nj, args):
    """Twin of nz_source_photoz's evaluation (after the tables are built) for the Numba kernels (accel.py), in its
    operations; the midpoint path only (Ntable.photoz_histogram_akima 0), the bin in range.

    Parameters: zz, nj; args, the tuple of nz_source_photoz_args (the built tables fine [2][ntomo+1][nzbins_fine],
        zmin_fine, inv_dz_fine, nzbins_fine; the per-bin shift nuisance.photoz[0][0]). Returns: n(z) of bin nj.
    """
    fine, zmin_fine, inv_dz_fine, nzbins_fine, shift = args
    zz = zz - shift[nj]
    if zz <= zmin_fine or zz >= zmin_fine + (nzbins_fine - 1) / inv_dz_fine:
        return 0.0
    r = (zz - zmin_fine) * inv_dz_fine
    index = int(r)
    dx = 1.0 / inv_dz_fine
    delx = (r - index) * dx
    dy = fine[0, nj+1, index+1] - fine[0, nj+1, index]
    c_i = fine[1, nj+1, index]
    c_i1 = fine[1, nj+1, index+1]
    b = (dy * inv_dz_fine) - dx * (c_i1 + 2.0 * c_i) / 3.0
    d = (c_i1 - c_i) / (3.0 * dx)
    return fine[0, nj+1, index] + delx * (b + delx * (c_i + delx * d))


def nz_source_photoz_args() -> tuple | None:
    """Not in the C: the arguments of _nz_source_photoz_nb (the tuple args), from the tables nz_source_photoz built
    (it is called once first), or None on the Akima path, which has no twin."""
    if 1 == structs.Ntable.photoz_histogram_akima:
        return None
    nz_source_photoz(0.5, 0)  # builds or refreshes the tables
    return (_nz_source_photoz_fine, _nz_source_photoz_zmin_fine, _nz_source_photoz_inv_dz_fine,
            _nz_source_photoz_nzbins_fine, np.ascontiguousarray(structs.nuisance.photoz[0, 0]))


# ---------------------------------------------------------------------------
# Integrand for the mean source redshift: z * n_j(z).
#
# GSL quadrature callback used by zmean_source, with n_j =
# nz_source_photoz.
# ---------------------------------------------------------------------------
def int_for_zmean_source(z: float, params: np.ndarray) -> float:
    """The integrand z * nz_source_photoz(z, bin) of zmean_source.

    Translates: cosmolike/redshift_spline.c#int_for_zmean_source (3ab49b0)

    z: redshift; params: double[1], params[0] = source bin index (cast to double).
    Returns z * nz_source_photoz(z, bin).
    """
    # The bin from the parameters, checked (C lines 1585-1591).
    ar = params
    ni = int(ar[0])

    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)
    return z * nz_source_photoz(z, ni)


# The static locals of zmean_source (C lines 1623-1625), with C's initial values (zero, NULL).
_zmean_source_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_zmean_source_table: np.ndarray | None = None
_zmean_source_w: object | None = None


# ---------------------------------------------------------------------------
# Mean true redshift of source galaxies in tomography bin ni.
#
#   zmean_source(ni) = int_{zmin[ni]}^{zmax[ni]} z * n_i(z) dz
#
# over the bin's tabulated range, with n_i = nz_source_photoz.
# The input histogram is normalized before smoothing; unlike zmean_all,
# this function does not divide by the fitted curve's area. All bins
# are tabulated at once with fixed-order
# Gauss-Legendre quadrature, refined by |Ntable.high_def_integration|.
# The source mean integrates z*n(z) directly; it is not the normalized
# mean of the smoothed curve if that curve's total area differs from one.
#
# Cache invalidation:
# the table rebuilds when Ntable.random or
# redshift.random_shear change. nz_source_photoz is warmed
# single-threaded before the parallel loop over bins.
# The source photo-z shifts enter through nz_source_photoz at the
# rebuild; a later shift change does not rebuild the table.
# ---------------------------------------------------------------------------
def zmean_source(ni: int) -> float:
    """The integral of z n(z) over source bin ni's tabulated range (not divided by the area), cached for all bins.

    Translates: cosmolike/redshift_spline.c#zmean_source (3ab49b0)

    ni: source tomographic bin index (0 .. shear_nbin-1).
    Returns the tabulated mean redshift of bin ni.
    """
    global _zmean_source_table, _zmean_source_w

    # Rebuild on a new grid or a new source n(z) (C lines 1627-1634).
    if _zmean_source_table is None or \
            basics.fdiff2(_zmean_source_cache[0], structs.Ntable.random) or \
            basics.fdiff2(_zmean_source_cache[1], structs.redshift.random_shear):
        if _zmean_source_table is not None:
            # free(table): nothing in Python
            _zmean_source_table = None

        # The table and the Gauss-Legendre rule (C lines 1635-1649).
        _zmean_source_table = basics.malloc1d(structs.redshift.shear_nbin)
        table = _zmean_source_table
        hdi = abs(structs.Ntable.high_def_integration)
        # Refine the moment rule up to the shared maximum. Sharper reconstructed
        # edges must be refinable here too. Keeping the old low-order rule
        # would hide moment error behind an otherwise refined projection.
        szint = 256 if (0 == hdi) else \
            512 if (1 == hdi) else \
            1024 if (2 == hdi) else \
            2048 if (3 == hdi) else \
            4096 if (4 == hdi) else 8192
        if _zmean_source_w is not None:
            gsl.gsl_integration_glfixed_table_free(_zmean_source_w)

        _zmean_source_w = basics.malloc_gslint_glfixed(szint)

        # One integral per bin (C lines 1651-1660).
        nz_source_photoz(0., 0)  # init static variables
        # OpenMP: parallel for schedule(static) over i (C line 1652)
        for i in range(structs.redshift.shear_nbin):
            ar = np.array([float(i)])
            F = gsl.gsl_function()
            F.params = ar
            F.function = int_for_zmean_source
            table[i] = gsl.gsl_integration_glfixed(F, structs.redshift.shear_zdist_z[structs.RANGE_MIN, i],
                                                   structs.redshift.shear_zdist_z[structs.RANGE_MAX, i],
                                                   _zmean_source_w)
        # The new stamps (C lines 1661-1662).
        _zmean_source_cache[0] = structs.Ntable.random
        _zmean_source_cache[1] = structs.redshift.random_shear

    # Range check and the value (C lines 1664-1668).
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)
    return _zmean_source_table[ni]


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# Lenses routines for redshift distributions
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Raw (unnormalized) histogram lookup for the lens galaxy redshift
# distribution in tomography bin ni.
#
# Locates the histogram cell containing z by direct index on the uniform
# grid stored in redshift.clustering_zdist_table (row ntomo holds the z
# nodes) and returns its stored density:
#
#   nj = floor((z - z_v[0]) / dz),  dz = (z_v[nzbins-1] - z_v[0])
#                                        / (nzbins - 1)
# ---------------------------------------------------------------------------
def pf_histo_n(z: float, ni: int) -> float:
    """The raw lens histogram value of the cell containing z; used only to build the midpoint table.

    Translates: cosmolike/redshift_spline.c#pf_histo_n (3ab49b0)

    z: redshift; ni: lens tomographic bin index (0 .. clustering_nbin-1).
    Returns the tabulated n(z) value; 0 outside [zmin_all, zmax_all).
    """
    # The table must be loaded (C lines 1697-1701).
    if structs.redshift.clustering_zdist_table is None:
        log.log_fatal("redshift n(z) not loaded")
        raise SystemExit(1)

    # The cell by direct index on the node grid (C lines 1703-1723).
    res = 0.0
    if (z >= structs.redshift.clustering_zdist_zall[structs.RANGE_MIN]) and \
            (z < structs.redshift.clustering_zdist_zall[structs.RANGE_MAX]):
        ntomo = structs.redshift.clustering_nbin  # alias
        nzbins = structs.redshift.clustering_nzbins  # alias
        tab = structs.redshift.clustering_zdist_table  # alias
        z_v = structs.redshift.clustering_zdist_table[ntomo]  # alias

        dz_histo = (z_v[nzbins - 1] - z_v[0]) / (float(nzbins) - 1.)
        zhisto_min = z_v[0]
        nj = int(math.floor((z - zhisto_min) / dz_histo))

        if ni < 0 or ni > ntomo - 1 or nj < 0 or nj > nzbins - 1:
            log.log_fatal("invalid bin input (zbin = ni, bin = nj) = (%d, %d)", ni, nj)
            raise SystemExit(1)
        res = tab[ni][nj]
    return res


# The static locals of nz_lens_photoz (C lines 1810-1818), with C's initial values (zero, NULL).
_nz_lens_photoz_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_nz_lens_photoz_table: np.ndarray | None = None
_nz_lens_photoz_photoz_splines: list = [None] * (structs.MAX_SIZE_ARRAYS+1)
# uniform fine grid for direct-index evaluation (no binary search)
# fine[0] = table_fine (y values), fine[1] = c_fine (spline coefficients)
_nz_lens_photoz_fine: np.ndarray | None = None
_nz_lens_photoz_zmin_fine = 0.0
_nz_lens_photoz_inv_dz_fine = 0.0
_nz_lens_photoz_nzbins_fine = 0


# ---------------------------------------------------------------------------
# Photometric redshift distribution n(z) for lens tomographic bin nj.
#
# PHYSICS:
#   Returns the normalized redshift distribution of lens (foreground)
#   galaxies in tomographic bin nj, evaluated at redshift zz. This
#   function is called inside the Limber projection integrals for every
#   probe involving lens galaxies (galaxy-galaxy lensing, galaxy
#   clustering, galaxy–CMB lensing), where it enters through the
#   radial weight functions W_gal and g_lens.
#
# PHOTO-Z MODEL:
#   The raw histogram n_raw(z, i) from the survey (accessed via
#   pf_histo_n) is normalized per bin:
#     n_i(z) = n_raw(z, i) / ∫ n_raw(z', i) dz'
#
#   A combined distribution (stored in table[0]) sums over all bins
#   weighted by their fractional contribution to the total sample.
#
#   At query time, a shift-and-stretch photo-z model is applied:
#     z → (z − Δz_i − z̄_i) / σ_i + z̄_i
#   where Δz_i = nuisance.photoz[1][0][nj] is the per-bin shift,
#   σ_i = nuisance.photoz[1][1][nj] is the per-bin stretch, and
#   z̄_i = redshift.clustering_zdist_z[ZDIST_MEAN][nj] is the fiducial mean
#   redshift (the value zmean returns).
#   The returned value is divided by σ_i to preserve normalization
#   under the stretch (∫ n(z) dz = 1).
#
# RECONSTRUCTION CHOICE:
#   photoz_histogram_akima = 0 follows the midpoint path described below.
#   Value 1 delegates to nz_histogram_akima: fixed 3x, 5x or 7x preparation,
#   then Akima with exact subdivision for the uniform lookup. That helper
#   explains its support, probability changes and independent caches.
#
# NUMERICAL SCHEME (DEFAULT MIDPOINT PATH):
#   Two-stage interpolation for speed on the hot path:
#
#   raw histogram -> normalize per bin -> GSL spline on the node grid
#     -> resample onto a uniform fine grid
#     -> tridiagonal solve for the cubic coefficients
#     -> hot path: direct-index lookup + Horner cubic
#
#   Stage 1: prepare the default midpoint reconstruction on a cache rebuild.
#     - Place the samples. photoz_zmid_convention selects left edges
#       (Z_LOW: density at z + dz/2) or centres (Z_MID: density at z).
#     - Fit the normalized samples. photoz_interpolation_type selects
#       natural cubic (default), linear or Steffen interpolation.
#     - Sample that curve on the uniform fine grid, with
#       nz_fine_sampling_factor * nzbins + 1 nodes. Compute its natural
#       cubic coefficients with spline_coeffs_uniform.
#
#   The histogram is normalized before these fits. Neither fit explicitly
#   conserves individual cell probabilities or renormalizes its own area.
#   Uniform-grid preparation is mandatory. GSL is used only during
#   preparation; all integrand queries evaluate the stored cubic directly.
#
#   Stage 2 (hot path, called millions of times per likelihood): one
#   multiply computes the fine-grid index (no binary search, no GSL
#   function-pointer dispatch), then a Horner-form cubic.
#
# Cache invalidation:
#   Recomputes when redshift.random_clustering changes, which tracks:
#     - lens n(z) histogram values
#     - number of bins, redshift range, bin edges
#   Also recomputes when Ntable.photoz_interpolation_type or
#   Ntable.photoz_zmid_convention change, via the packed settings key
#   described above the rebuild condition, and when
#   Ntable.nz_fine_sampling_factor changes (as in nz_source_photoz).
# ---------------------------------------------------------------------------
def nz_lens_photoz(zz: float, nj: int) -> float:
    """The lens n(z) of bin nj with shift, stretch about the fiducial mean, and the 1/stretch Jacobian: the Akima
    path when Ntable.photoz_histogram_akima is 1, else the midpoint path (as in nz_source_photoz).

    Translates: cosmolike/redshift_spline.c#nz_lens_photoz (3ab49b0)

    zz: redshift at which to evaluate (before photo-z transformation); nj: lens tomographic bin index
    (0 .. clustering_nbin - 1).
    Returns n(z_transformed, nj) / sigma_nj, the stretch-corrected normalized redshift distribution; 0 outside the
    tabulated range.
    """
    global _nz_lens_photoz_table, _nz_lens_photoz_fine, _nz_lens_photoz_zmin_fine
    global _nz_lens_photoz_inv_dz_fine, _nz_lens_photoz_nzbins_fine

    # The default path below retains the original midpoint reconstruction (C lines 1805-1808).
    if 1 == structs.Ntable.photoz_histogram_akima:
        return nz_histogram_akima(zz, nj, 1)

    # --- 1. DECIDE WHETHER THE STORED CURVE CAN BE REUSED ---
    # The histogram stamp changes when its values or dimensions change.
    # The other keys track the interpretation of the z column and the
    # interpolation grids. Cosmology and photo-z shifts do not change the
    # curve itself, so they must not force this preparation to run again.
    #
    # Pack interpolation type and edge convention into separate bit ranges:
    #   key = 1 + type + 8*convention.
    # Types 0..7 cannot overlap the convention's contribution. The added one
    # also distinguishes a valid key from the initially zero static cache.
    # The fine-grid factor has its own key; unrelated Ntable changes do not
    # require rebuilding n(z) (C lines 1820-1850).
    if _nz_lens_photoz_table is None or \
            basics.fdiff2(_nz_lens_photoz_cache[0], structs.redshift.random_clustering) or \
            _nz_lens_photoz_cache[1] != (1 + structs.Ntable.photoz_interpolation_type
                                         + 8*structs.Ntable.photoz_zmid_convention) or \
            _nz_lens_photoz_cache[2] != structs.Ntable.nz_fine_sampling_factor:
        if _nz_lens_photoz_table is None:
            for i in range(structs.MAX_SIZE_ARRAYS+1):
                _nz_lens_photoz_photoz_splines[i] = None

        ntomo = structs.redshift.clustering_nbin
        nzbins = structs.redshift.clustering_nzbins

        # Suspected bug (see the page): the reader frees its table before rebuilding it (C lines 1847-1849), not
        # safe while another thread reads it.
        if _nz_lens_photoz_table is not None:
            # free(table): nothing in Python
            _nz_lens_photoz_table = None

        # --- 2. PLACE THE ORIGINAL DENSITIES AT THEIR SAMPLE POSITIONS ---
        # This branch treats the tabulated heights as point values at centres.
        # It does not first repeat each histogram cell as the Akima branch does
        # (C lines 1851-1870).
        _nz_lens_photoz_table = basics.malloc2d(ntomo + 2, nzbins)
        table = _nz_lens_photoz_table
        zmin = structs.redshift.clustering_zdist_zall[structs.RANGE_MIN]
        zmax = structs.redshift.clustering_zdist_zall[structs.RANGE_MAX]
        dz_histo = (zmax - zmin) / float(nzbins)
        # dz_histo here is the width of the nzbins cells spanning
        # [zmin_all, zmax_all). It equals the node spacing pf_histo_n
        # computes as range/(nzbins - 1) over the nzbins file nodes,
        # because the loader places zmax_all one node spacing past the
        # last file node.
        #
        # Z_LOW convention (default): the file z column holds left bin edges,
        # so the tabulated value belongs at the cell center z + dz/2.
        # Z_MID: the column holds the sample points themselves.
        off = 0.0 if (1 == structs.Ntable.photoz_zmid_convention) else 0.5
        for k in range(nzbins):
            table[ntomo+1][k] = zmin + (k + off) * dz_histo

        # --- 3. NORMALIZE THE HISTOGRAM BEFORE INTERPOLATING ---
        # This fixes the discrete histogram sum. A later smooth fit can still
        # move probability between cells and slightly change the total area.
        #
        # Row layout of table (ntomo + 2 rows, nzbins columns):
        #
        #   table[0]        = combined n(z) of the whole sample
        #   table[1..ntomo] = per-bin density samples, normalized by histogram area
        #   table[ntomo+1]  = the z nodes shared by every row
        #
        # NORM[i] = bin i's raw-histogram integral (cell sum times width
        # dz_histo) and norm = sum_i NORM[i], the whole sample's. Dividing
        # bin i by NORM[i] gives each row a unit histogram sum; the
        # combined row then reweights them by the sample fractions
        # NORM[i]/norm:
        #
        #   table[0][k] = sum_i (raw_i(z_k)/NORM[i]) * (NORM[i]/norm)
        #               = sum_i raw_i(z_k) / norm
        #
        # the raw histograms stacked, normalized to unit total integral
        # (C lines 1872-1911).
        NORM = np.zeros(structs.MAX_SIZE_ARRAYS)
        norm = 0
        # OpenMP: parallel for reduction(+ : norm) over i (C line 1894); in C the order of the sum over threads varies
        for i in range(ntomo):
            NORM[i] = 0.0
            for k in range(nzbins):
                z = table[ntomo+1][k]
                NORM[i] += pf_histo_n(z, i) * dz_histo
            if not (NORM[i] > 0.0):
                # The message says "source bin" in this lens function, as in the C.
                log.log_fatal("zero/negative n(z) normalization for source bin %d", i)
                raise SystemExit(1)
            norm += NORM[i]

        if not (norm > 0.0):
            log.log_fatal("zero/negative total n(z) normalization")
            raise SystemExit(1)

        # The normalized rows and the combined row (C lines 1913-1921).
        # OpenMP: parallel for schedule(static) over k (C line 1913)
        for k in range(nzbins):
            table[0][k] = 0
            for i in range(ntomo):
                z = table[ntomo+1][k]
                table[i + 1][k] = pf_histo_n(z, i) / NORM[i]
                table[0][k] += table[i+1][k] * NORM[i] / norm

        # One GSL interpolant per row (C lines 1923-1929).
        for i in range(ntomo+1):
            if _nz_lens_photoz_photoz_splines[i] is not None:
                gsl.gsl_interp_free(_nz_lens_photoz_photoz_splines[i])

            _nz_lens_photoz_photoz_splines[i] = basics.malloc_gsl_interp(nzbins)

        # Fit each row (C lines 1931-1941).
        # OpenMP: parallel for schedule(static) over i (C line 1931)
        for i in range(ntomo+1):
            status = gsl.gsl_interp_init(_nz_lens_photoz_photoz_splines[i],
                                         table[ntomo+1],
                                         table[i],
                                         nzbins)
            if status:
                log.log_fatal(gsl.gsl_strerror(status))
                raise SystemExit(1)
        # -----------------------------------------------------------------
        # --- 4. PREPARE A UNIFORM GRID FOR REPEATED INTEGRAND QUERIES ---
        # Fit the original density samples, sample that curve on a finer grid,
        # and fit a natural cubic to those fine samples. Unlike the Akima
        # branch, this IS a second fit, so its accuracy depends on the grid.
        # The benefit is that every later query finds its interval directly:
        # dividing by a constant spacing replaces a binary search
        # (C lines 1942-1966).
        # -----------------------------------------------------------------
        _nz_lens_photoz_nzbins_fine = structs.Ntable.nz_fine_sampling_factor*nzbins + 1

        # eps nudges both fine-grid endpoints just inside the spline's
        # native domain [z_0, z_{nzbins-1}], so rounding in the node
        # formula below can never hand gsl_interp_eval_e a point outside
        # it (outside the domain, GSL fails with GSL_EDOM).
        eps = 1e-15
        _nz_lens_photoz_zmin_fine = table[ntomo+1][0] + eps
        zmax_fine = table[ntomo+1][nzbins - 1] - eps
        dz_fine = (zmax_fine - _nz_lens_photoz_zmin_fine) / (float(_nz_lens_photoz_nzbins_fine) - 1)
        _nz_lens_photoz_inv_dz_fine = 1.0 / dz_fine

        if _nz_lens_photoz_fine is not None:
            # free(fine): nothing in Python
            _nz_lens_photoz_fine = None

        _nz_lens_photoz_fine = basics.malloc3d(2, ntomo + 1, _nz_lens_photoz_nzbins_fine)
        fine = _nz_lens_photoz_fine

        # Sample each row on the fine grid, and solve for the cubic there (C lines 1968-1982).
        # OpenMP: parallel for schedule(static) over i (C line 1968)
        for i in range(ntomo+1):
            for k in range(_nz_lens_photoz_nzbins_fine):
                z = _nz_lens_photoz_zmin_fine + k * dz_fine if (k < _nz_lens_photoz_nzbins_fine - 1) \
                    else zmax_fine  # clamp last point to exact endpoint
                status, fine[0][i][k] = gsl.gsl_interp_eval_e(_nz_lens_photoz_photoz_splines[i],
                                                              table[ntomo+1], table[i],
                                                              z, None, fine[0][i][k])
                if status:
                    log.log_fatal(gsl.gsl_strerror(status))
                    raise SystemExit(1)
            basics.spline_coeffs_uniform(fine[0][i], _nz_lens_photoz_nzbins_fine, dz_fine, fine[1][i])
        # The new stamps (C lines 1983-1987).
        _nz_lens_photoz_cache[0] = structs.redshift.random_clustering
        # same packed encoding as the rebuild condition above
        _nz_lens_photoz_cache[1] = (1 + structs.Ntable.photoz_interpolation_type
                                    + 8*structs.Ntable.photoz_zmid_convention)
        _nz_lens_photoz_cache[2] = structs.Ntable.nz_fine_sampling_factor

    # --- 5. EVALUATE THE PREPARED CURVE AT A PHOTO-Z-SHIFTED REDSHIFT ---
    # Everything above belongs to preparation. This part runs at each
    # quadrature point and only reads the completed tables (C lines 1990-1997).
    ntomo = structs.redshift.clustering_nbin
    if nj < 0 or nj > ntomo - 1:
        log.log_fatal("nj = %d bin outside range (max = %d)", nj, ntomo)
        raise SystemExit(1)

    # Undo the shift and stretch to query the unmodified stored curve.
    # The final division by stretch below is the Jacobian: widening dz
    # requires lowering the density by the same factor to preserve n(z) dz
    # (C lines 1999-2004).
    zz = (zz - structs.nuisance.photoz[1, 0, nj]
          - structs.redshift.clustering_zdist_z[structs.ZDIST_MEAN, nj]) / structs.nuisance.photoz[1, 1, nj] \
        + structs.redshift.clustering_zdist_z[structs.ZDIST_MEAN, nj]

    # -----------------------------------------------------------------------
    # Hot-path cubic spline evaluation on the uniform fine grid.
    #
    # Direct-index lookup: the uniform spacing turns the interval search
    # into one multiply (no binary search, no accelerator):
    #
    #   r     = fractional grid index (floating point)
    #   index = integer part -> left node of the bracketing interval
    #   delx  = (r - index) * dx -> offset from that node, in z
    #
    # On interval [z_i, z_i + dx] the house spline (spline_coeffs_uniform)
    # is the cubic
    #
    #   S(z_i + delx) = y_i + b delx + c_i delx^2 + d delx^3
    #
    # where c = fine[1][..] is the coefficient array the tridiagonal
    # solve in the rebuild produced: the spline's second derivative / 2,
    # with natural boundaries c_0 = c_{n-1} = 0.
    #
    # The other two coefficients follow from two conditions:
    #
    #   S'' runs linearly from 2 c_i to 2 c_{i+1}
    #     -> d = (c_{i+1} - c_i) / (3 dx)
    #
    #   S(z_{i+1}) = y_{i+1}, interpolate the right node
    #     -> b = (y_{i+1} - y_i)/dx - dx (c_{i+1} + 2 c_i)/3
    #
    # The polynomial is evaluated in Horner form. The final division by
    # nuisance.photoz[1][1][nj] applies the photo-z stretch factor to
    # the interpolated n(z) value (C lines 2006-2053).
    # -----------------------------------------------------------------------
    # out-of-support test; the upper bound rebuilds the grid edge:
    # zmin_fine + (nzbins_fine - 1)*dz_fine = zmax_fine
    if zz <= _nz_lens_photoz_zmin_fine or \
            zz >= _nz_lens_photoz_zmin_fine + (_nz_lens_photoz_nzbins_fine - 1) / _nz_lens_photoz_inv_dz_fine:
        return 0.0
    fine = _nz_lens_photoz_fine
    r = (zz - _nz_lens_photoz_zmin_fine) * _nz_lens_photoz_inv_dz_fine
    index = int(r)
    dx = 1.0 / _nz_lens_photoz_inv_dz_fine
    delx = (r - index) * dx
    dy = fine[0][nj+1][index+1] - fine[0][nj+1][index]
    c_i = fine[1][nj+1][index]
    c_i1 = fine[1][nj+1][index+1]
    b = (dy * _nz_lens_photoz_inv_dz_fine) - dx * (c_i1 + 2.0 * c_i) / 3.0
    d = (c_i1 - c_i) / (3.0 * dx)
    res = fine[0][nj+1][index] + delx * (b + delx * (c_i + delx * d))
    res = res / structs.nuisance.photoz[1, 1, nj]
    return res


@accel.njit_inline
def _nz_lens_photoz_nb(zz, nj, args):
    """Twin of nz_lens_photoz's evaluation (its step 5, after the tables are built) for the Numba kernels
    (accel.py), in its operations; the midpoint path only (Ntable.photoz_histogram_akima 0), the bin in range.

    Parameters: zz, nj; args, the tuple of nz_lens_photoz_args (the built tables fine [2][ntomo+1][nzbins_fine],
        zmin_fine, inv_dz_fine, nzbins_fine; the per-bin shift nuisance.photoz[1][0], stretch nuisance.photoz[1][1],
        and fiducial mean redshift.clustering_zdist_z[ZDIST_MEAN]). Returns: n(z) of bin nj, as nz_lens_photoz's.
    """
    fine, zmin_fine, inv_dz_fine, nzbins_fine, shift, stretch, zmean = args
    zz = (zz - shift[nj] - zmean[nj]) / stretch[nj] + zmean[nj]
    if zz <= zmin_fine or zz >= zmin_fine + (nzbins_fine - 1) / inv_dz_fine:
        return 0.0
    r = (zz - zmin_fine) * inv_dz_fine
    index = int(r)
    dx = 1.0 / inv_dz_fine
    delx = (r - index) * dx
    dy = fine[0, nj+1, index+1] - fine[0, nj+1, index]
    c_i = fine[1, nj+1, index]
    c_i1 = fine[1, nj+1, index+1]
    b = (dy * inv_dz_fine) - dx * (c_i1 + 2.0 * c_i) / 3.0
    d = (c_i1 - c_i) / (3.0 * dx)
    res = fine[0, nj+1, index] + delx * (b + delx * (c_i + delx * d))
    res = res / stretch[nj]
    return res


def nz_lens_photoz_args() -> tuple | None:
    """Not in the C: the arguments of _nz_lens_photoz_nb (the tuple args), from the tables nz_lens_photoz built (it is
    called once first), or None on the Akima path, which has no twin."""
    if 1 == structs.Ntable.photoz_histogram_akima:
        return None
    nz_lens_photoz(0.5, 0)  # builds or refreshes the tables
    return (_nz_lens_photoz_fine, _nz_lens_photoz_zmin_fine, _nz_lens_photoz_inv_dz_fine,
            _nz_lens_photoz_nzbins_fine, np.ascontiguousarray(structs.nuisance.photoz[1, 0]),
            np.ascontiguousarray(structs.nuisance.photoz[1, 1]),
            np.ascontiguousarray(structs.redshift.clustering_zdist_z[structs.ZDIST_MEAN]))


# ---------------------------------------------------------------------------
# Integrand for the mean lens redshift: z * n_j(z).
#
# GSL quadrature callback used by zmean_all, with n_j = nz_lens_photoz.
# ---------------------------------------------------------------------------
def int_for_zmean(z: float, params: np.ndarray) -> float:
    """The integrand z * nz_lens_photoz(z, bin) of zmean_all's numerator.

    Translates: cosmolike/redshift_spline.c#int_for_zmean (3ab49b0)

    z: redshift; params: double[1], params[0] = lens bin index (cast to double).
    Returns z * nz_lens_photoz(z, bin).
    """
    # The bin from the parameters, checked (C lines 2070-2077).
    ar = params
    ni = int(ar[0])

    if ni < 0 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)
    return z * nz_lens_photoz(z, ni)


# ---------------------------------------------------------------------------
# Normalization integrand for the mean lens redshift: n_j(z).
#
# GSL quadrature callback used by zmean_all to compute the denominator
# int n_j(z) dz, with n_j = nz_lens_photoz.
# ---------------------------------------------------------------------------
def norm_for_zmean(z: float, params: np.ndarray) -> float:
    """The integrand nz_lens_photoz(z, bin) of zmean_all's denominator.

    Translates: cosmolike/redshift_spline.c#norm_for_zmean (3ab49b0)

    z: redshift; params: double[1], params[0] = lens bin index (cast to double).
    Returns nz_lens_photoz(z, bin).
    """
    # The bin from the parameters, checked (C lines 2096-2103).
    ar = params
    ni = int(ar[0])

    if ni < 0 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)
    return nz_lens_photoz(z, ni)


# ---------------------------------------------------------------------------
# Mean true redshift of the lens n(z) of every bin, at the current lens
# photo-z nuisance:
#
#   out[i] = int z * n_i(z) dz / int n_i(z) dz
#
# over the bin's tabulated range [zdist_zmin[i], zdist_zmax[i]], with
# n_i = nz_lens_photoz. Unlike zmean_source, this divides by the norm:
# the 1/sigma of nz_lens_photoz preserves the curve's total area during
# a stretch. A shift or stretch can move part of n_i outside the bin's
# tabulated range, and the division makes the result the mean of n_i
# over that range. The fixed Gauss-Legendre rule is refined by
# |Ntable.high_def_integration|, independently of the n(z) reconstruction.
#
# No cache: set_lens_sample calls it once per n(z) load, with the lens
# photo-z nuisance at the identity, to fill the fiducial means
# redshift.clustering_zdist_z[ZDIST_MEAN] that zmean() returns. A cached copy
# keyed on the n(z) alone would hand a later caller the value of
# whatever shifts were current at its last rebuild.
# ---------------------------------------------------------------------------
def zmean_all(out: np.ndarray) -> None:
    """The lens means int z n dz / int n dz over each bin's tabulated range, at the current nuisance (uncached).

    Translates: cosmolike/redshift_spline.c#zmean_all (3ab49b0)

    out: clustering_nbin doubles, written in place.
    Returns nothing.
    """
    # The Gauss-Legendre rule (C lines 2132-2141).
    hdi = abs(structs.Ntable.high_def_integration)
    # Refine the moment rule up to the shared maximum. Sharper reconstructed
    # edges must be refinable here too. The lens mean is the stretch
    # pivot, so its integration error can move the entire distribution.
    szint = 256 if (0 == hdi) else \
        512 if (1 == hdi) else \
        1024 if (2 == hdi) else \
        2048 if (3 == hdi) else \
        4096 if (4 == hdi) else 8192
    w = basics.malloc_gslint_glfixed(szint)

    # Numerator and denominator per bin (C lines 2143-2163).
    nz_lens_photoz(0., 0)  # init static vars
    # OpenMP: parallel for schedule(static) over i (C line 2144)
    for i in range(structs.redshift.clustering_nbin):
        ar = np.array([float(i)])
        F = gsl.gsl_function()
        F.params = ar

        F.function = int_for_zmean
        num = gsl.gsl_integration_glfixed(F,
                                          structs.redshift.clustering_zdist_z[structs.RANGE_MIN, i],
                                          structs.redshift.clustering_zdist_z[structs.RANGE_MAX, i], w)
        F.function = norm_for_zmean
        den = gsl.gsl_integration_glfixed(F,
                                          structs.redshift.clustering_zdist_z[structs.RANGE_MIN, i],
                                          structs.redshift.clustering_zdist_z[structs.RANGE_MAX, i], w)
        if not (den > 0.0):
            log.log_fatal("zmean denominator is non-positive (lens bin %d)", i)
            raise SystemExit(1)
        out[i] = num/den
    gsl.gsl_integration_glfixed_table_free(w)


# ---------------------------------------------------------------------------
# Fiducial mean true redshift of lens bin ni: the mean of the loaded lens
# n(z) with no photo-z shift and no stretch, computed once per n(z) load
# by set_lens_sample (zmean_all) and stored in
# redshift.clustering_zdist_z[ZDIST_MEAN].
#
# Its users treat it as a fixed reference redshift of the bin: the pivot
# of the separable linear term of the non-Limber w_gg (cosmo2D.c), the
# pivot of the evolving linear bias (bias.c), the lens redshift of the
# point-mass term (generic_interface.cpp), the redshift of the HOD
# (halo.c), and the center of the photo-z stretch (nz_lens_photoz). A
# fixed value makes every one of them a function of the parameters only,
# never of the order in which earlier calls moved the photo-z nuisance.
# ---------------------------------------------------------------------------
def zmean(ni: int) -> float:
    """The stored fiducial mean redshift of lens bin ni; stops the program if it is not positive.

    Translates: cosmolike/redshift_spline.c#zmean (3ab49b0)

    ni: lens tomographic bin index (0 .. clustering_nbin-1).
    Returns the fiducial mean redshift of bin ni.
    """
    # Range check (C lines 2189-2192).
    if ni < 0 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)
    # a mean redshift is positive once a lens n(z) is loaded; the stored
    # value is zero before set_lens_sample runs (C lines 2193-2200)
    if not (structs.redshift.clustering_zdist_z[structs.ZDIST_MEAN, ni] > 0.0):
        log.log_fatal("lens bin %d has no fiducial mean redshift (lens n(z) not "
                      "loaded)", ni)
        raise SystemExit(1)
    return structs.redshift.clustering_zdist_z[structs.ZDIST_MEAN, ni]


# The static locals of g_tomo (C lines 2265-2268), with C's initial values (zero, NULL).
_g_tomo_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_g_tomo_table: np.ndarray | None = None
_g_tomo_Pint: np.ndarray | None = None  # P integrand samples on fine grid
_g_tomo_Qint: np.ndarray | None = None  # Q integrand samples on fine grid


# ---------------------------------------------------------------------------
# Lensing efficiency g(a) for source tomographic bin ni.
#
# PHYSICS:
#   The lensing convergence kernel W_κ(a) for source bin j involves the
#   cumulative lensing efficiency — the integrated geometric weight of all
#   sources behind scale factor a. For a flat cosmology (f_K = χ) it
#   reads:
#
#     g(a) = ∫_{a_min}^{a} [n_j(z(a')) / a'^2]
#                           × [1 − χ(a)/χ(a')]  da'
#
#   where n_j = nz_source_photoz is the (normalized) source photometric
#   redshift distribution for bin j and the 1/a'^2 Jacobian converts
#   dz → da.  This is the same functional form as
#   g_lens, but integrated against the source distribution rather than the
#   lens distribution.  It enters the convergence kernel
#   W_κ(a, j) = (3/2) Ω_m (χ(a)/a) g(a, j) (W_kappa in radial_weights.c,
#   distances in c/H0), which enters every shear-related angular power
#   spectrum (shear-shear, galaxy-shear, CMB lensing × shear).
#
#   Splitting the geometric factor [1 − χ(a)/χ(a')] gives two cumulative
#   integrals:
#
#     P(a) = ∫_{a_min}^{a} n_j(z') / a'^2              da'
#     Q(a) = ∫_{a_min}^{a} n_j(z') / [χ(a') · a'^2]    da'
#
#   so that g(a) = P(a) − χ(a) · Q(a).
#
# NUMERICAL SCHEME:
#   Same fine/coarse two-grid scheme as g_lens:
#
#     Fine grid:   Na = x·(N_a − 1) + 1 points on [a_min, a_max]
#     Coarse grid: N_a points (every x-th fine point)
#     x = 60·(1 + |high_def_integration|)
#
#   Step 1 — Sample integrands on the fine grid (parallel over bins × points):
#     Pint[j][i] = n_j(z(a_i)) / a_i^2
#     Qint[j][i] = Pint[j][i] / χ(a_i)
#
#   Step 2 — Cumulative trapezoidal integration on the fine grid (serial
#   within each bin). Every x-th fine step, subsample onto the coarse grid:
#     table[j][k] = P − χ(a_k) · Q
#
#   Step 3 — At query time, linearly interpolate table[ni] at a.
#
# Cache invalidation:
#   Recomputes when any of these change:
#     - Ntable.random             (grid parameters: N_a, high_def_integration)
#     - cosmology.random          (χ(a) depends on cosmological parameters)
#     - nuisance.random_photoz_shear  (source photo-z nuisance shifts)
#     - redshift.random_shear         (source n(z) distribution)
# ---------------------------------------------------------------------------
def g_tomo(ainput: float, ni: int) -> float:
    """The source lensing efficiency g(a) = P - chi Q of bin ni, linearly interpolated from a cached coarse table.

    Translates: cosmolike/redshift_spline.c#g_tomo (3ab49b0)

    ainput: scale factor at which to evaluate the lensing efficiency; ni: source tomographic bin index
    (0 .. shear_nbin - 1).
    Returns g(a, ni), linearly interpolated from the precomputed table; 0 if a <= a_min or a > 1 - dac (outside the
    tabulated range).
    """
    global _g_tomo_table, _g_tomo_Pint, _g_tomo_Qint

    # The grids (C lines 2270-2277).
    # x = fine trapezoid steps per coarse table cell (Na - 1 = x*(N_a - 1))
    x = 60*(1 + abs(structs.Ntable.high_def_integration))
    Na = x * (structs.Ntable.N_a - 1) + 1
    # start of the SHIFTED source support (zmax_source_photoz)
    amin = 1.0/(zmax_source_photoz() + 1.0)
    # amax stops just short of a = 1 (today): chi(1) = 0 and the Q
    # integrand divides by chi(a')
    amax = 0.999999

    # Reallocate on a new grid (C lines 2279-2295).
    # Suspected bug (see the page): reallocated only when Ntable.random changes, not when redshift.shear_nbin does,
    # so a second sample with more bins writes past the arrays (in Python, an IndexError).
    if _g_tomo_table is None or basics.fdiff2(_g_tomo_cache[0], structs.Ntable.random):
        if _g_tomo_table is not None:
            # free(table): nothing in Python
            _g_tomo_table = None

        _g_tomo_table = basics.malloc2d(structs.redshift.shear_nbin, structs.Ntable.N_a)
        if _g_tomo_Pint is not None:
            # free(Pint): nothing in Python
            _g_tomo_Pint = None

        _g_tomo_Pint = basics.malloc2d(structs.redshift.shear_nbin, Na)
        if _g_tomo_Qint is not None:
            # free(Qint): nothing in Python
            _g_tomo_Qint = None

        _g_tomo_Qint = basics.malloc2d(structs.redshift.shear_nbin, Na)
    table = _g_tomo_table
    Pint = _g_tomo_Pint
    Qint = _g_tomo_Qint

    # Rebuild on a new grid, cosmology, source nuisance, or source n(z) (C lines 2296-2303).
    if basics.fdiff2(_g_tomo_cache[0], structs.Ntable.random) or \
            basics.fdiff2(_g_tomo_cache[1], structs.cosmology.random) or \
            basics.fdiff2(_g_tomo_cache[2], structs.nuisance.random_photoz_shear) or \
            basics.fdiff2(_g_tomo_cache[3], structs.redshift.random_shear):
        nz_source_photoz(0.0, 0)  # init static variables
        da = (amax - amin) / (float(Na) - 1.0)  # fine

        nz_args = nz_source_photoz_args() if accel.USE_NUMBA else None
        if nz_args is not None:  # the Numba kernel of the two loops below (accel.py)
            if not _g_tomo_table_nb(structs.redshift.shear_nbin, Na, x, amin, da, nz_args, cosmo3D.chi_args(), Pint,
                                    Qint, table):
                log.log_fatal("division by zero (chi = 0)")
                raise SystemExit(1)
        else:
            # The integrands on the fine grid (C lines 2304-2316).
            # OpenMP: parallel for collapse(2) schedule(static) over j, i (C line 2304)
            for j in range(structs.redshift.shear_nbin):
                for i in range(Na):
                    a = amin + i*da
                    Pint[j][i] = nz_source_photoz(1./a-1., j) / (a * a)
                    c = cosmo3D.chi(amin + i*da)
                    if not (c > 0.0):
                        log.log_fatal("division by zero (chi = 0)")
                        raise SystemExit(1)
                    Qint[j][i] = Pint[j][i] / c

            # The running trapezoid sums, kept at every x-th node (C lines 2317-2333).
            # OpenMP: parallel for schedule(static) over j (C line 2317)
            for j in range(structs.redshift.shear_nbin):
                P = 0.0
                Q = 0.0
                # 1st point: 0 (P = Q = 0; the source n(z) support starts at amin)
                table[j][0] = 0.0
                for i in range(1, Na):
                    P += 0.5 * da * (Pint[j][i-1] + Pint[j][i])
                    Q += 0.5 * da * (Qint[j][i-1] + Qint[j][i])
                    # every x-th fine step lands on coarse node k; assemble the
                    # kernel there from the running sums: g = P - chi * Q
                    if i % x == 0:
                        k = i // x
                        table[j][k] = P - cosmo3D.chi(amin+i*da) * Q  # that is glens
        # The new stamps (C lines 2334-2337).
        _g_tomo_cache[0] = structs.Ntable.random
        _g_tomo_cache[1] = structs.cosmology.random
        _g_tomo_cache[2] = structs.nuisance.random_photoz_shear
        _g_tomo_cache[3] = structs.redshift.random_shear

    # Range check and the interpolation (C lines 2339-2345).
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)
    dac = (amax - amin) / (float(structs.Ntable.N_a) - 1.0)  # coarse
    return 0.0 if (ainput <= amin or ainput > 1.0 - dac) else \
        basics.interpol1d(table[ni], structs.Ntable.N_a, amin, amax, dac, ainput)


@accel.njit_inline
def _g_tomo_nb(ainput, ni, args):
    """Twin of g_tomo's evaluation (after its table is built) for the Numba kernels (accel.py), in its operations; the
    bin in range.

    Parameters: ainput, ni; args, the tuple of g_tomo_args (the table [shear_nbin][N_a], N_a, amin, amax, dac).
    Returns: g(a, ni), as g_tomo's.
    """
    table, N_a, amin, amax, dac = args
    return 0.0 if (ainput <= amin or ainput > 1.0 - dac) else \
        basics._interpol1d_nb(table[ni], N_a, amin, amax, dac, ainput)


def g_tomo_args() -> tuple:
    """Not in the C: the arguments of _g_tomo_nb (the tuple args), from the table g_tomo built (it is called once
    first), with the range g_tomo computes at each call."""
    g_tomo(0.5, 0)  # builds or refreshes the table
    amin = 1.0/(zmax_source_photoz() + 1.0)
    amax = 0.999999
    dac = (amax - amin) / (float(structs.Ntable.N_a) - 1.0)
    return (_g_tomo_table, int(structs.Ntable.N_a), amin, amax, dac)


# The static locals of g2_tomo (C lines 2414-2418), with C's initial values (zero, NULL).
_g2_tomo_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_g2_tomo_table: np.ndarray | None = None
_g2_tomo_Pint: np.ndarray | None = None  # P integrand on fine grid
_g2_tomo_Qint: np.ndarray | None = None  # Q integrand on fine grid
_g2_tomo_Rint: np.ndarray | None = None  # R integrand on fine grid


# ---------------------------------------------------------------------------
# Integral of the squared lensing kernel for source tomographic bin ni.
#
# PHYSICS:
#   The integral of the *squared* lensing efficiency kernel over the
#   source distribution, here in its flat-cosmology (f_K = χ) form:
#
#     g2(a) = ∫_{a_min}^{a} [n_j(z(a')) / a'^2]
#                            × [1 − χ(a)/χ(a')]^2  da'
#
#   This is distinct from [g(a)]^2: g2 is the integral of the square,
#   not the square of the integral.  g(a) is the lensing weight of the
#   matter at a, averaged over the source galaxies of bin j, so [g(a)]^2
#   pairs two different source galaxies, as every shear power spectrum
#   does ([g_lens(a)]^2 likewise pairs two magnified lens galaxies in the
#   magnification auto-correlations). g2(a) averages the squared weight
#   of a single source galaxy: the form a term takes when both lensing
#   factors belong to the same galaxy. In this library only W2_kappa
#   (radial_weights.c) calls g2_tomo, and nothing calls W2_kappa.
#
#   Expanding the squared kernel:
#
#     [1 − χ(a)/χ(a')]^2 = 1 − 2χ(a)/χ(a') + χ(a)^2/χ(a')^2
#
#   the integral splits into three cumulative pieces:
#
#     P(a) = ∫_{a_min}^{a} n_j(z') / a'^2                da'
#     Q(a) = ∫_{a_min}^{a} n_j(z') / [χ(a') · a'^2]      da'
#     R(a) = ∫_{a_min}^{a} n_j(z') / [χ(a')^2 · a'^2]    da'
#
#   so that g2(a) = P(a) − 2χ(a)·Q(a) + χ(a)^2·R(a), with each integral
#   computable as a single running sum rather than a nested quadrature.
#
# NUMERICAL SCHEME:
#   Same fine/coarse two-grid scheme as g_lens:
#
#     Fine grid:   Na = x·(N_a − 1) + 1 points on [a_min, a_max]
#     Coarse grid: N_a points (every x-th fine point)
#
#   Step 1 — Sample the three integrands on the fine grid:
#     Pint[j][i] = n_j(z(a_i)) / a_i^2
#     Qint[j][i] = Pint[j][i] / χ(a_i)
#     Rint[j][i] = Qint[j][i] / χ(a_i)
#
#   Step 2 — Cumulative trapezoidal integration. Every x-th fine step,
#   subsample onto the coarse grid: table[j][k] = P − 2χ(a_k)·Q + χ(a_k)^2·R.
#
#   Step 3 — At query time, linearly interpolate table[ni] at a.
#
# Cache invalidation:
#   Recomputes when any of these change:
#     - Ntable.random             (grid parameters)
#     - cosmology.random          (χ(a) depends on cosmology)
#     - nuisance.random_photoz_shear  (source photo-z shifts)
#     - redshift.random_shear         (source n(z) distribution)
# ---------------------------------------------------------------------------
def g2_tomo(a: float, ni: int) -> float:
    """The integral of the squared source efficiency, P - 2 chi Q + chi^2 R, of bin ni, linearly interpolated from a
    cached coarse table (called only by the unused W2_kappa).

    Translates: cosmolike/redshift_spline.c#g2_tomo (3ab49b0)

    a: scale factor at which to evaluate; ni: source tomographic bin index (0 .. shear_nbin - 1).
    Returns g2(a, ni), linearly interpolated from the precomputed table; 0 if a is outside the tabulated range.
    """
    global _g2_tomo_table, _g2_tomo_Pint, _g2_tomo_Qint, _g2_tomo_Rint

    # The grids (C lines 2420-2427).
    # x = fine trapezoid steps per coarse table cell (Na - 1 = x*(N_a - 1))
    x = 60*(1 + abs(structs.Ntable.high_def_integration))
    Na = x * (structs.Ntable.N_a - 1) + 1
    # start of the SHIFTED source support (zmax_source_photoz)
    amin = 1.0 / (zmax_source_photoz() + 1.0)
    # amax stops just short of a = 1 (today): chi(1) = 0 and the Q and R
    # integrands divide by chi(a')
    amax = 0.999999

    # Reallocate on a new grid (C lines 2429-2449).
    # Suspected bug (see the page): reallocated only when Ntable.random changes, not when redshift.shear_nbin does,
    # so a second sample with more bins writes past the arrays (in Python, an IndexError).
    if _g2_tomo_table is None or basics.fdiff2(_g2_tomo_cache[0], structs.Ntable.random):
        if _g2_tomo_table is not None:
            # free(table): nothing in Python
            _g2_tomo_table = None

        if _g2_tomo_Pint is not None:
            # free(Pint): nothing in Python
            _g2_tomo_Pint = None

        if _g2_tomo_Qint is not None:
            # free(Qint): nothing in Python
            _g2_tomo_Qint = None

        if _g2_tomo_Rint is not None:
            # free(Rint): nothing in Python
            _g2_tomo_Rint = None
        _g2_tomo_table = basics.malloc2d(structs.redshift.shear_nbin, structs.Ntable.N_a)
        _g2_tomo_Pint = basics.malloc2d(structs.redshift.shear_nbin, Na)
        _g2_tomo_Qint = basics.malloc2d(structs.redshift.shear_nbin, Na)
        _g2_tomo_Rint = basics.malloc2d(structs.redshift.shear_nbin, Na)
    table = _g2_tomo_table
    Pint = _g2_tomo_Pint
    Qint = _g2_tomo_Qint
    Rint = _g2_tomo_Rint

    # Rebuild on a new grid, cosmology, source nuisance, or source n(z) (C lines 2451-2458).
    if basics.fdiff2(_g2_tomo_cache[0], structs.Ntable.random) or \
            basics.fdiff2(_g2_tomo_cache[1], structs.cosmology.random) or \
            basics.fdiff2(_g2_tomo_cache[2], structs.nuisance.random_photoz_shear) or \
            basics.fdiff2(_g2_tomo_cache[3], structs.redshift.random_shear):
        da = (amax - amin) / (float(Na) - 1.0)  # fine

        nz_source_photoz(0.0, 0)  # warm cache before threading

        # chi on the fine grid (C lines 2460-2468).
        # Suspected bug (see the page): `double chia[Na]` is a variable-length array on the stack, about 1 MB at
        # N_a = 256 and |h| = 7, which can overflow an OpenMP worker's stack.
        chia = np.zeros(Na)
        for i in range(Na):
            c = cosmo3D.chi(amin + i * da)
            if not (c > 0.0):
                log.log_fatal("division by zero (chi = 0)")
                raise SystemExit(1)
            chia[i] = c

        # The integrands on the fine grid (C lines 2470-2479).
        # OpenMP: parallel for collapse(2) schedule(static) over j, i (C line 2470)
        for j in range(structs.redshift.shear_nbin):
            for i in range(Na):
                ap = amin + i * da
                z = 1.0/ap - 1.0
                Pint[j][i] = nz_source_photoz(z, j) / (ap * ap)
                Qint[j][i] = Pint[j][i] / chia[i]
                Rint[j][i] = Qint[j][i] / chia[i]

        # The running trapezoid sums, kept at every x-th node (C lines 2480-2494).
        # OpenMP: parallel for schedule(static) over j (C line 2480)
        for j in range(structs.redshift.shear_nbin):
            P = 0.0; Q = 0.0; R = 0.0
            table[j][0] = 0.0
            for i in range(1, Na):
                P += 0.5 * da * (Pint[j][i-1] + Pint[j][i])
                Q += 0.5 * da * (Qint[j][i-1] + Qint[j][i])
                R += 0.5 * da * (Rint[j][i-1] + Rint[j][i])
                if i % x == 0:
                    k = i // x
                    c = chia[i]
                    table[j][k] = P - 2.0*c*Q + c*c*R

        # The new stamps (C lines 2496-2499).
        _g2_tomo_cache[0] = structs.Ntable.random
        _g2_tomo_cache[1] = structs.cosmology.random
        _g2_tomo_cache[2] = structs.nuisance.random_photoz_shear
        _g2_tomo_cache[3] = structs.redshift.random_shear

    # Range check and the interpolation (C lines 2502-2508).
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)
    dac = (amax - amin) / (float(structs.Ntable.N_a) - 1.0)  # coarse
    return 0.0 if (a <= amin or a > 1.0 - dac) else \
        basics.interpol1d(table[ni], structs.Ntable.N_a, amin, amax, dac, a)


# The static locals of g_lens (C lines 2580-2583), with C's initial values (zero, NULL).
_g_lens_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_g_lens_table: np.ndarray | None = None
_g_lens_Pint: np.ndarray | None = None  # P integrand samples on fine grid
_g_lens_Qint: np.ndarray | None = None  # Q integrand samples on fine grid


# ---------------------------------------------------------------------------
# Bin-averaged lensing efficiency g(a) for lens tomographic bin ni.
#
# PHYSICS:
#   Lensing magnification of the lens sample: the matter at scale factor
#   a magnifies the lens galaxies of bin j that lie behind it (a' < a).
#   The magnification kernel W_mag (radial_weights.c) weights that matter
#   by the lensing efficiency of the lens galaxies themselves, treated as
#   sources; for a flat cosmology (f_K = χ):
#
#     g(a) = ∫_{a_min}^{a} [n_j(z(a')) / a'^2]
#                           × [1 - χ(a)/χ(a')] da'
#
#   where n_j = nz_lens_photoz is the (normalized) photometric redshift
#   distribution for lens bin j, and the 1/a'^2 Jacobian converts dz → da.
#   The geometric factor [1 − χ(a)/χ(a')] = [χ(a') − χ(a)] / χ(a')
#   is the standard lensing efficiency: it vanishes when the deflecting
#   matter sits at the same distance as the galaxy (χ = χ') and grows as
#   the matter moves closer to the observer relative to the galaxy.
#
#   Rather than evaluating the full expression directly, the code splits
#   the kernel into two simpler cumulative integrals:
#
#     P(a) = ∫_{a_min}^{a} n_j(z') / a'^2              da'
#     Q(a) = ∫_{a_min}^{a} n_j(z') / [χ(a') · a'^2]    da'
#
#   so that g(a) = P(a) − χ(a) · Q(a).  This avoids recomputing the full
#   double integral for each query point a.
#
# NUMERICAL SCHEME:
#   Two nested grids are used:
#
#     Fine grid:   Na = x·(N_a − 1) + 1 points on [a_min, a_max]
#                  spacing da = (a_max − a_min) / (Na − 1)
#                  x = 60·(1 + |high_def_integration|), so x ∈ {60, 120, ...}
#
#     Coarse grid: N_a points on [a_min, a_max]
#                  spacing dac = (a_max − a_min) / (N_a − 1)
#                  every x-th fine point maps to a coarse grid point
#
#   Step 1 — Sample integrands on the fine grid (parallelized over bins × points):
#     Pint[j][i] = n_j(z(a_i)) / a_i^2
#     Qint[j][i] = Pint[j][i] / χ(a_i)
#
#   Step 2 — Cumulative trapezoidal integration on the fine grid:
#     P and Q start at zero. Every x-th fine step, the running sums are
#     subsampled onto the coarse grid: table[j][k] = P − χ(a_k) · Q.
#     This gives the accuracy of fine-grid trapezoidal integration with
#     the memory footprint and lookup speed of the coarse grid.
#
#   Step 3 — At query time, linearly interpolate table[ni] at the requested a.
#
# Cache invalidation:
#   Recomputes when any of these change:
#     - Ntable.random          (grid parameters: N_a, high_def_integration)
#     - cosmology.random       (χ(a) depends on cosmological parameters)
#     - nuisance.random_photoz_clustering  (photo-z nuisance shifts)
#     - redshift.random_clustering         (lens n(z) distribution)
# ---------------------------------------------------------------------------
def g_lens(a: float, ni: int) -> float:
    """The lens-sample lensing efficiency g(a) = P - chi Q of bin ni (for magnification), linearly interpolated from a
    cached coarse table.

    Translates: cosmolike/redshift_spline.c#g_lens (3ab49b0)

    a: scale factor at which to evaluate the lensing efficiency; ni: lens tomographic bin index
    (0 .. clustering_nbin - 1).
    Returns g(a, ni), linearly interpolated from the precomputed table; 0 if a < a_min or a > 1 - dac (outside the
    tabulated range).
    """
    global _g_lens_table, _g_lens_Pint, _g_lens_Qint

    # The grids (C lines 2585-2592).
    # x = fine trapezoid steps per coarse table cell (Na - 1 = x*(N_a - 1))
    x = 60*(1 + abs(structs.Ntable.high_def_integration))
    Na = x * (structs.Ntable.N_a - 1) + 1
    # start of the shifted and stretched lens support (zmax_lens_photoz)
    amin = 1.0 / (zmax_lens_photoz() + 1.0)
    # amax stops just short of a = 1 (today): chi(1) = 0 and the Q
    # integrand divides by chi(a')
    amax = 0.999999

    # Reallocate on a new grid (C lines 2594-2609).
    # Suspected bug (see the page): reallocated only when Ntable.random changes, not when redshift.clustering_nbin
    # does, so a second sample with more bins writes past the arrays (in Python, an IndexError).
    if _g_lens_table is None or basics.fdiff2(_g_lens_cache[0], structs.Ntable.random):
        if _g_lens_table is not None:
            # free(table): nothing in Python
            _g_lens_table = None

        if _g_lens_Pint is not None:
            # free(Pint): nothing in Python
            _g_lens_Pint = None

        if _g_lens_Qint is not None:
            # free(Qint): nothing in Python
            _g_lens_Qint = None
        _g_lens_table = basics.malloc2d(structs.redshift.clustering_nbin, structs.Ntable.N_a)
        _g_lens_Pint = basics.malloc2d(structs.redshift.clustering_nbin, Na)
        _g_lens_Qint = basics.malloc2d(structs.redshift.clustering_nbin, Na)
    table = _g_lens_table
    Pint = _g_lens_Pint
    Qint = _g_lens_Qint

    # Rebuild on a new grid, cosmology, lens nuisance, or lens n(z) (C lines 2611-2618).
    if basics.fdiff2(_g_lens_cache[0], structs.Ntable.random) or \
            basics.fdiff2(_g_lens_cache[1], structs.cosmology.random) or \
            basics.fdiff2(_g_lens_cache[2], structs.nuisance.random_photoz_clustering) or \
            basics.fdiff2(_g_lens_cache[3], structs.redshift.random_clustering):
        nz_lens_photoz(0.0, 0)
        da = (amax - amin) / (float(Na) - 1.0)

        nz_args = nz_lens_photoz_args() if accel.USE_NUMBA else None
        if nz_args is not None:  # the Numba kernel of the two loops below (accel.py)
            _g_lens_table_nb(structs.redshift.clustering_nbin, Na, x, amin, da, nz_args, cosmo3D.chi_args(), Pint, Qint,
                             table)
        else:
            # The integrands on the fine grid (C lines 2619-2627).
            # OpenMP: parallel for collapse(2) schedule(static) over j, i (C line 2619)
            for j in range(structs.redshift.clustering_nbin):
                for i in range(Na):
                    ap = amin + i * da
                    z = 1.0/ap - 1.0
                    Pint[j][i] = nz_lens_photoz(z, j) / (ap * ap)
                    Qint[j][i] = Pint[j][i] / cosmo3D.chi(amin + i * da)

            # The running trapezoid sums, kept at every x-th node (C lines 2628-2642).
            # OpenMP: parallel for schedule(static) over j (C line 2628)
            for j in range(structs.redshift.clustering_nbin):
                P = 0.0
                Q = 0.0
                table[j][0] = P - cosmo3D.chi(amin) * Q  # 1st point: 0 (P = Q = 0; the lens
                                                         # n(z) support starts at amin)
                for i in range(1, Na):
                    P += 0.5 * da * (Pint[j][i-1] + Pint[j][i])
                    Q += 0.5 * da * (Qint[j][i-1] + Qint[j][i])
                    if i % x == 0:
                        k = i // x
                        table[j][k] = P - cosmo3D.chi(amin + i * da) * Q
        # The new stamps (C lines 2643-2646).
        _g_lens_cache[0] = structs.Ntable.random
        _g_lens_cache[1] = structs.cosmology.random
        _g_lens_cache[2] = structs.nuisance.random_photoz_clustering
        _g_lens_cache[3] = structs.redshift.random_clustering

    # Range check and the interpolation (C lines 2648-2654).
    if ni < 0 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)
    dac = (amax - amin) / (float(structs.Ntable.N_a) - 1.0)  # coarse
    return 0.0 if (a < amin or a > 1.0 - dac) else \
        basics.interpol1d(table[ni], structs.Ntable.N_a, amin, amax, dac, a)


@accel.njit_inline
def _g_lens_nb(a, ni, args):
    """Twin of g_lens's evaluation (after its table is built) for the Numba kernels (accel.py), in its operations; the
    bin in range.

    Parameters: a, ni; args, the tuple of g_lens_args (the table [clustering_nbin][N_a], N_a, amin, amax, dac).
    Returns: g(a, ni), as g_lens's.
    """
    table, N_a, amin, amax, dac = args
    return 0.0 if (a < amin or a > 1.0 - dac) else \
        basics._interpol1d_nb(table[ni], N_a, amin, amax, dac, a)


def g_lens_args() -> tuple:
    """Not in the C: the arguments of _g_lens_nb (the tuple args), from the table g_lens built (it is called once
    first), with the range g_lens computes at each call."""
    g_lens(0.5, 0)  # builds or refreshes the table
    amin = 1.0 / (zmax_lens_photoz() + 1.0)
    amax = 0.999999
    dac = (amax - amin) / (float(structs.Ntable.N_a) - 1.0)
    return (_g_lens_table, int(structs.Ntable.N_a), amin, amax, dac)


@accel.njit
def _g_tomo_table_nb(nbin, Na, x, amin, da, nz_args, chi_args, Pint, Qint, table):
    """Numba kernel of g_tomo's two loops (the integrands on the fine grid, then the running trapezoid sums read
    every x steps), with nz_source_photoz and chi through their twins, in the plain loops' operations.

    Parameters: nbin, Na, x, amin, da: as there; nz_args, chi_args: the twins' arguments; Pint, Qint [nbin][>=Na]
        and table [nbin][>=N_a], written.
    Returns: True, or False on chi <= 0 (the plain loop's fatal error).
    """
    # The distance at each step of the fine grid is the same for every bin: read once. n(z) of a bin is formed in two
    # passes over the steps (the brackets and the table's entries into work rows, then the cubic as a plain loop),
    # each value by nz_source_photoz's own operations (its midpoint path), written out.
    fine, zmin_fine, inv_dz_fine, nzbins_fine, shift = nz_args
    chi_row = np.empty(Na)
    for i in range(Na):
        chi_row[i] = cosmo3D._chi_all_nb(amin + i*da, chi_args)[0]
    for i in range(Na):
        if not (chi_row[i] > 0.0):
            return False
    t = np.empty((6, Na))
    zhi = zmin_fine + (nzbins_fine - 1) / inv_dz_fine
    dx = 1.0 / inv_dz_fine
    for j in range(nbin):
        sh = shift[j]
        for i in range(Na):
            a = amin + i*da
            zz = (1./a-1.) - sh
            if zz <= zmin_fine or zz >= zhi:
                t[0, i] = 0.0
                t[1, i] = 0.0
                t[2, i] = 0.0
                t[3, i] = 0.0
                t[4, i] = 0.0
                t[5, i] = -1.0
            else:
                r = (zz - zmin_fine) * inv_dz_fine
                index = int(r)
                t[0, i] = fine[0, j+1, index]
                t[1, i] = fine[0, j+1, index+1]
                t[2, i] = fine[1, j+1, index]
                t[3, i] = fine[1, j+1, index+1]
                t[4, i] = (r - index) * dx
                t[5, i] = 1.0
        for i in range(Na):
            a = amin + i*da
            delx = t[4, i]
            dy = t[1, i] - t[0, i]
            c_i = t[2, i]
            c_i1 = t[3, i]
            b = (dy * inv_dz_fine) - dx * (c_i1 + 2.0 * c_i) / 3.0
            d = (c_i1 - c_i) / (3.0 * dx)
            res = t[0, i] + delx * (b + delx * (c_i + delx * d))
            res = res if t[5, i] > 0.0 else 0.0
            Pint[j, i] = res / (a * a)
            Qint[j, i] = Pint[j, i] / chi_row[i]
    for j in range(nbin):
        P = 0.0
        Q = 0.0
        table[j, 0] = 0.0
        for i in range(1, Na):
            P += 0.5 * da * (Pint[j, i-1] + Pint[j, i])
            Q += 0.5 * da * (Qint[j, i-1] + Qint[j, i])
            if i % x == 0:
                k = i // x
                table[j, k] = P - chi_row[i] * Q
    return True


@accel.njit
def _g_lens_table_nb(nbin, Na, x, amin, da, nz_args, chi_args, Pint, Qint, table):
    """Numba kernel of g_lens's two loops, with nz_lens_photoz and chi through their twins, in the plain loops'
    operations.

    Parameters: as _g_tomo_table_nb's, nz_args those of nz_lens_photoz. Returns: nothing.
    """
    # The distance at each step of the fine grid is the same for every bin: read once. n(z) of a bin is formed in two
    # passes over the steps (the brackets and the table's entries into work rows, then the cubic as a plain loop),
    # each value by nz_lens_photoz's own operations (its midpoint path), written out.
    fine, zmin_fine, inv_dz_fine, nzbins_fine, shift, stretch, zmean = nz_args
    chi_row = np.empty(Na)
    for i in range(Na):
        chi_row[i] = cosmo3D._chi_all_nb(amin + i * da, chi_args)[0]
    t = np.empty((6, Na))
    zhi = zmin_fine + (nzbins_fine - 1) / inv_dz_fine
    dx = 1.0 / inv_dz_fine
    for j in range(nbin):
        sh = shift[j]
        st = stretch[j]
        zm = zmean[j]
        for i in range(Na):
            ap = amin + i * da
            z = 1.0/ap - 1.0
            zz = (z - sh - zm) / st + zm
            if zz <= zmin_fine or zz >= zhi:
                t[0, i] = 0.0
                t[1, i] = 0.0
                t[2, i] = 0.0
                t[3, i] = 0.0
                t[4, i] = 0.0
                t[5, i] = -1.0
            else:
                r = (zz - zmin_fine) * inv_dz_fine
                index = int(r)
                t[0, i] = fine[0, j+1, index]
                t[1, i] = fine[0, j+1, index+1]
                t[2, i] = fine[1, j+1, index]
                t[3, i] = fine[1, j+1, index+1]
                t[4, i] = (r - index) * dx
                t[5, i] = 1.0
        for i in range(Na):
            ap = amin + i * da
            delx = t[4, i]
            dy = t[1, i] - t[0, i]
            c_i = t[2, i]
            c_i1 = t[3, i]
            b = (dy * inv_dz_fine) - dx * (c_i1 + 2.0 * c_i) / 3.0
            d = (c_i1 - c_i) / (3.0 * dx)
            res = t[0, i] + delx * (b + delx * (c_i + delx * d))
            res = res / st
            res = res if t[5, i] > 0.0 else 0.0
            Pint[j, i] = res / (ap * ap)
            Qint[j, i] = Pint[j, i] / chi_row[i]
    for j in range(nbin):
        P = 0.0
        Q = 0.0
        table[j, 0] = P - chi_row[0] * Q
        for i in range(1, Na):
            P += 0.5 * da * (Pint[j, i-1] + Pint[j, i])
            Q += 0.5 * da * (Qint[j, i-1] + Qint[j, i])
            if i % x == 0:
                k = i // x
                table[j, k] = P - chi_row[i] * Q


# The static locals of g_cmb (C lines 2680-2682), with C's initial values.
_g_cmb_cache_cosmo_params = 0
_g_cmb_chi_cmb = 0.
_g_cmb_fchi_cmb = 0.


# ---------------------------------------------------------------------------
# Lensing efficiency of the CMB source plane.
#
#   g_cmb(a) = f_K(chi_cmb - chi(a)) / f_K(chi_cmb)
#
# with chi_cmb = chi(a = 1/1091), the comoving distance to z = 1090, and
# f_K the curvature-dependent comoving angular diameter distance. The
# single-source analog of g_tomo; it enters the CMB lensing convergence
# kernel W_k.
#
# Cache invalidation:
# chi_cmb and f_K(chi_cmb) are recomputed when
# cosmology.random changes. The first call after a cosmology change must
# happen outside OpenMP regions.
# ---------------------------------------------------------------------------
def g_cmb(a: float) -> float:
    """The lensing efficiency of the CMB source plane at z = 1090, f_K(chi_cmb - chi(a)) / f_K(chi_cmb).

    Translates: cosmolike/redshift_spline.c#g_cmb (3ab49b0)

    a: scale factor.
    Returns g_cmb(a) (dimensionless).
    """
    global _g_cmb_cache_cosmo_params, _g_cmb_chi_cmb, _g_cmb_fchi_cmb

    # The distance to the CMB, on a new cosmology (C lines 2684-2689).
    if basics.fdiff2(_g_cmb_cache_cosmo_params, structs.cosmology.random):
        _g_cmb_chi_cmb = cosmo3D.chi(1./1091.)
        _g_cmb_fchi_cmb = cosmo3D.f_K(_g_cmb_chi_cmb)
        _g_cmb_cache_cosmo_params = structs.cosmology.random

    # The efficiency (C line 2691).
    return cosmo3D.f_K(_g_cmb_chi_cmb - cosmo3D.chi(a))/_g_cmb_fchi_cmb

# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
