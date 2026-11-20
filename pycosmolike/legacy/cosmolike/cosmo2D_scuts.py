"""CosmoLike's physical scale cuts: the tables of the response function RF(kmax) (arXiv:2011.06469, Eq. 17) of every
data point of C_ss (EE and BB), C_ks, xi_pm, and w_ks, from the cached dC_X/dlnk tables of cosmo2D.c and the
Legendre sums of the real-space functions.

Translates cosmolike/cosmo2D_scuts.h and cosmolike/cosmo2D_scuts.c (cocoa-cosmolike-core 3ab49b0). The header holds
only the naming convention and the declarations (no macros, structs, or inline code). The OpenMP pragmas are
comments, and the loops run in order; GSL's and the C library's calls need nothing here, SIMDe's intrinsics go
through `simde.py` (a v4d a 4-element array), and CosmoLike's logging through `log.py`, by the C names.
"""
# The C's includes (C lines 1-26): assert.h, GSL's spline, math, sf, sum, and integration headers, math.h, the C
# library, fftw3.h, bias.h, basics.h, cfastpt/cfastpt.h, cosmo3D.h, cosmo2D.h, cosmo2D_scuts.h, halo.h, IA.h,
# pt_cfastpt.h, radial_weights.h, redshift_spline.h, structs.h, and log.c's log.h; their Python modules below (this
# file uses math, NumPy, log, simde, basics, cosmo2D, redshift_spline, and structs).
import math

import numpy as np

from pycosmolike.legacy import accel, log, simde
from pycosmolike.legacy.cosmolike import basics, cosmo2D, redshift_spline, structs


# ----------------------------------------------------------------------------
# cosmo2D_scuts.h (header lines 1-149): the header guard and extern "C" (nothing in Python), the naming convention
# below, and the declarations of the public functions defined in this file (their comments are in the docstrings).
# ----------------------------------------------------------------------------
# Naming convention (header lines 7-13):
# ----------------------------------------------------------------------------
# c = cluster position ("c" as in "cluster")
# g = galaxy positions ("g" as in "galaxy")
# k = kappa CMB ("k" as in "kappa")
# s = kappa from source galaxies ("s" as in "shear")

# -----------------------------------------------------------------------------
# DERIVATIVE: dlnX/dlnk: important to determine scale cuts (2011.06469 eq 17)
# (header lines 15-21)
# -----------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Legendre sums with a multipole filter, for every spectrum nz and theta
# bin i:
#
#   w_vec[nz*ntheta + i] = sum_{l=lmin}^{lmax-1} (Pl[i][l]*filter[l])*Cl[nz][l]
#
# The filtered counterpart of legendre_sums (cosmo2D.c; the reasons for
# the grouping are given there): 4 spectra and 4 theta bins per pass over
# l. The product keeps the left-to-right order of the plain reference
# loop, sum += Pl[i][l]*filter[l]*Cl[nz][l], that is (Pl*filter)*Cl,
# and every (nz, i) keeps its own sum, so the results are bitwise those
# of that loop. Pl*filter is formed once per theta bin of the group
# instead of once per (nz, i). (w_ks_tomo multiplies Cl*filter first;
# the two orders agree to rounding.)
#
# Thread safety: call outside parallel regions.
# ---------------------------------------------------------------------------
def legendre_sums_filtered(NSIZE: int, ntheta: int, lmin: int, lmax: int, Pl: np.ndarray, filter: np.ndarray,
                           Cl: np.ndarray, w_vec: np.ndarray) -> None:
    """w_vec[nz*ntheta + i] = sum over l = lmin..lmax-1 of (Pl[i][l] filter[l]) Cl[nz][l], for every spectrum nz and
    theta bin i, four spectra by four theta bins per pass over l.

    Translates: cosmolike/cosmo2D_scuts.c#legendre_sums_filtered (3ab49b0)

    Parameters:
      NSIZE  - number of spectra (rows of Cl)
      ntheta - number of theta bins (rows of Pl)
      lmin   - first multipole of the sums
      lmax   - one past the last multipole of the sums
      Pl     - [ntheta][lmax] bin-averaged Legendre kernel
      filter - [lmax] multipole filter (the CMB beam/filter)
      Cl     - [NSIZE][lmax] spectra at every integer l
      w_vec  - output [NSIZE*ntheta], indexed nz*ntheta + i (written in place)

    Returns:
      nothing
    """
    if accel.USE_NUMBA:  # the Numba kernel of the loops below (accel.py)
        _legendre_sums_filtered_nb(NSIZE, ntheta, lmin, lmax, accel.rows_2d(Pl, ntheta, lmax), filter,
                                   accel.rows_2d(Cl, NSIZE, lmax), w_vec)
        return

    # nz and i are the first spectrum and the first theta bin of the group,
    # which covers spectra nz .. nz+3 and theta bins i .. i+3
    # OpenMP: parallel for collapse(2) over (nz, i), schedule(static) (C line 67)
    for nz in range(0, NSIZE, 4):
        for i in range(0, ntheta, 4):
            # past the end: repeats of the last valid spectrum / theta bin,
            # computed but never stored (see legendre_sums in cosmo2D.c)
            # (C lines 70-77)
            nz1 = nz + 1 if (nz + 1 < NSIZE) else NSIZE - 1
            nz2 = nz + 2 if (nz + 2 < NSIZE) else NSIZE - 1
            nz3 = nz + 3 if (nz + 3 < NSIZE) else NSIZE - 1
            i1 = i + 1 if (i + 1 < ntheta) else ntheta - 1
            i2 = i + 2 if (i + 2 < ntheta) else ntheta - 1
            i3 = i + 3 if (i + 3 < ntheta) else ntheta - 1

            # (C lines 79-87)
            cf = filter
            cl0 = Cl[nz]   # spectra nz .. nz+3
            cl1 = Cl[nz1]
            cl2 = Cl[nz2]
            cl3 = Cl[nz3]
            pl0 = Pl[i]    # kernel of theta bins i .. i+3
            pl1 = Pl[i1]
            pl2 = Pl[i2]
            pl3 = Pl[i3]

            # sum<a><b>: the sum of spectrum nz + a and theta bin i + b
            # (C lines 89-93)
            sum00 = 0.0; sum01 = 0.0; sum02 = 0.0; sum03 = 0.0
            sum10 = 0.0; sum11 = 0.0; sum12 = 0.0; sum13 = 0.0
            sum20 = 0.0; sum21 = 0.0; sum22 = 0.0; sum23 = 0.0
            sum30 = 0.0; sum31 = 0.0; sum32 = 0.0; sum33 = 0.0

            # OpenMP: simd reduction(+) over the sixteen sums (C lines 95-98); the loop runs in order of l
            # (a vectorized reduction may add in a different order, so the C's sums can differ in the last bits)
            # (C lines 99-126)
            for l in range(lmin, lmax):
                # Pl*filter of the four theta bins: (Pl*filter)*Cl below is the
                # product order of the reference loop
                pf0 = pl0[l] * cf[l]
                pf1 = pl1[l] * cf[l]
                pf2 = pl2[l] * cf[l]
                pf3 = pl3[l] * cf[l]

                sum00 += pf0 * cl0[l]
                sum01 += pf1 * cl0[l]
                sum02 += pf2 * cl0[l]
                sum03 += pf3 * cl0[l]

                sum10 += pf0 * cl1[l]
                sum11 += pf1 * cl1[l]
                sum12 += pf2 * cl1[l]
                sum13 += pf3 * cl1[l]

                sum20 += pf0 * cl2[l]
                sum21 += pf1 * cl2[l]
                sum22 += pf2 * cl2[l]
                sum23 += pf3 * cl2[l]

                sum30 += pf0 * cl3[l]
                sum31 += pf1 * cl3[l]
                sum32 += pf2 * cl3[l]
                sum33 += pf3 * cl3[l]

            # store the sums of the spectra and theta bins that exist
            # (C lines 128-140)
            sum_ = ((sum00, sum01, sum02, sum03),  # C's sum[4][4]
                    (sum10, sum11, sum12, sum13),
                    (sum20, sum21, sum22, sum23),
                    (sum30, sum31, sum32, sum33))
            for a in range(4):
                for b in range(4):
                    if nz + a < NSIZE and i + b < ntheta:
                        w_vec[(nz + a)*ntheta + (i + b)] = sum_[a][b]


@accel.njit
def _legendre_sums_filtered_nb(NSIZE, ntheta, lmin, lmax, Pl, filter, Cl, w_vec):
    """Numba kernel of legendre_sums_filtered: the same groups of four spectra by four theta bins, each of the
    sixteen sums over l in increasing l of (Pl[i][l]*filter[l])*Cl[nz][l], as the plain loop adds them.

    Parameters: NSIZE, ntheta, lmin, lmax: as legendre_sums_filtered's; Pl [ntheta][>=lmax]; filter [>=lmax];
        Cl [NSIZE][>=lmax]; w_vec [NSIZE*ntheta], written.
    Returns: nothing.
    """
    s = np.empty((4, 4))
    for nz in range(0, NSIZE, 4):
        for i in range(0, ntheta, 4):
            nzs = (nz, min(nz + 1, NSIZE - 1), min(nz + 2, NSIZE - 1), min(nz + 3, NSIZE - 1))
            iis = (i, min(i + 1, ntheta - 1), min(i + 2, ntheta - 1), min(i + 3, ntheta - 1))
            for a in range(4):
                for b in range(4):
                    s[a, b] = 0.0
            for l in range(lmin, lmax):  # noqa: E741
                cf = filter[l]
                pf0 = Pl[iis[0], l]*cf; pf1 = Pl[iis[1], l]*cf; pf2 = Pl[iis[2], l]*cf; pf3 = Pl[iis[3], l]*cf
                for a in range(4):
                    c = Cl[nzs[a], l]
                    s[a, 0] += pf0*c
                    s[a, 1] += pf1*c
                    s[a, 2] += pf2*c
                    s[a, 3] += pf3*c
            for a in range(4):
                for b in range(4):
                    if nz + a < NSIZE and i + b < ntheta:
                        w_vec[(nz + a)*ntheta + (i + b)] = s[a, b]


# ---------------------------------------------------------------------------
# Physical scale cuts from the response function RF (2011.06469 eq 17).
#
# The cut quantity is the comoving wavenumber k, in h/Mpc. Each data
# point - one multipole l of C_ss or C_ks, or one angular bin theta of
# xi_pm or w_ks - receives power from a range of k through the Limber
# relation k = (l + 1/2)/chi, with chi the comoving distance. For an
# observable X, the weight of the modes below a candidate cut kmax is
# measured by
#
#   RF(kmax) = int_{-infty}^{ln kmax} dlnk |dlnX/dlnk|
#              / int_{-infty}^{+infty} dlnk |dlnX/dlnk|,
#
# the fraction of X's total logarithmic response contributed by
# k < kmax (RF grows monotonically from 0 to 1). Eq 17 writes the
# condition as int |dlnX/dlnk| dlnk = alpha, with alpha defined in the
# text as a fraction of the total; the denominator above makes that
# normalization explicit. The absolute value counts the k ranges where
# the integrand is negative (xi_+ has some) as response too.
#
# A data point's scale cut is the kk solving RF(kk) = alpha for a chosen
# threshold alpha: the modes beyond kk carry the remaining fraction
# 1 - alpha of the response. 2011.06469 keeps a point when kk <= kmax,
# equivalently RF(kmax) >= alpha (alpha = 0.95 there), so at most the
# fraction 1 - alpha of its response comes from k > kmax.
#
# The responses are tabulated on [Ntable.dCX_dlnk_k[RANGE_MIN],
# Ntable.dCX_dlnk_k[RANGE_MAX]] and are zero outside it, so RF = 0 for
# kmax at or below that range and RF = 1 at or above it (for a row
# whose response is not identically zero; see the RF workers' guards).
#
# Pipeline:
#
#   CAMB P(k)
#     -> dC_X/dlnk tables, one Limber node per (k, l) entry
#        (filled by the _work functions in cosmo2D.c; cached here)
#     -> dlnC_X/dlnk = (dC_X/dlnk)/C_X (Fourier space) and, through
#        the Legendre sums below, dlnxi_pm/dlnk and dlnw_ks/dlnk
#        (real space)
#     -> RF(kmax, l) and RF(kmax, theta) tables (the RF_*_work
#        functions)
#     -> root-find RF(kk) = alpha, one kk per data point.
#
# Observables: Fourier C_ss (EE and BB) and C_ks; real-space xi_pm and
# w_ks. This file only tabulates RF: the root-find happens downstream
# of the cosmo2D_scuts_wrapper.cpp exports.
# (C lines 145-188)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# DERIVATIVE: dlnX/dlnk: FOURIER SPACE (C lines 190-201)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Shared state between the cached dC tables (which own the static
# storage) and the dln*_nointerp node fills (which read it).
#
# At one fixed k, evaluating a dC table on its own ell nodes is a
# single fixed-weight blend of the two k-rows that bracket k - the
# same weight for every (pair, ell) entry. The nointerp fills read
# the rows through these structs instead of paying the scalar
# lookup (cache-key checks, bin mapping, one bilinear read) once
# per entry. Builder and reader never call each other, so the
# file-scope struct carries the table pointer and the grid geometry
# between them - the ss_/gs_ pattern of cosmo2D.c.
#
#   tab        - the cached table ([2][pairs][nlnk][nell] for ss,
#                [nbin][nlnk][nell] for ks), owned by the builder
#   lim        - its grid: [0..2] = ln l (min, max, step),
#                [3..5] = ln k (min, max, step)
#   nlnk, nell - node counts along ln k and ln l
# ---------------------------------------------------------------------------
class dCss_struct:
    """The anonymous static struct of dCss_ (C lines 221-222)."""

    def __init__(self) -> None:
        self.tab: np.ndarray | None = None  # double****
        self.lim: np.ndarray = np.zeros(6)
        self.nlnk: int = 0
        self.nell: int = 0


dCss_ = dCss_struct()  # = {0}


class dCks_struct:
    """The anonymous static struct of dCks_ (C lines 223-224)."""

    def __init__(self) -> None:
        self.tab: np.ndarray | None = None  # double***
        self.lim: np.ndarray = np.zeros(6)
        self.nlnk: int = 0
        self.nell: int = 0


dCks_ = dCks_struct()  # = {0}

# basics.h supplies SIMDe in both optimized and debug builds. A v4d
# holds four doubles side by side, its lanes 0, 1, 2, 3 (one AVX2
# register on x86-64, two NEON registers on arm64); one SIMDe call
# applies the same operation to all four lanes.
# (C lines 226-230)
v4d = np.ndarray  # typedef simde__m256d v4d: 4 doubles, AVX2-width (as in cosmo2D.c)


# ---------------------------------------------------------------------------
# Blend two k-rows of a cached (ln k, ln l) table at one fixed weight.
#
# At a fixed k, reading a bilinear table on its own ell nodes
# reduces to out[i] = r0[i] + t (r1[i] - r0[i]) with the same t for
# every entry: linear interpolation in ln k between the two k-rows
# that bracket k. The nointerp fills below call this once per (plane,
# pair) row instead of one scalar table lookup per entry.
#
# Why explicit SIMDe instead of an omp simd pragma: under the strict
# IEEE flags of the default build (-frounding-math -ftrapping-math),
# clang leaves this loop scalar even with restrict pointers and an omp
# simd pragma (its loop-vectorize remark reports the loop as not
# vectorized). The SIMDe intrinsics compile to vector instructions in
# every build (AVX2 on x86, NEON on Apple Silicon), as in
# limber_fill_interp (cosmo2D.c).
#
# Why this is simpler than limber_fill_interp: there, every output
# multipole lands at a different grid position, so each vector lane
# needs its own index and the loads must be gathers. Here the
# weight t and the row offset are the same for every entry - the k
# bracket is fixed - so the body is two contiguous 4-wide loads, one
# subtraction and one multiply-add per lane, no gathers, plus a
# scalar tail for the last nell % 4 entries.
#
# Rounding: simde_mm256_fmadd_pd is one fused instruction (one
# rounding) on x86 built with FMA. Elsewhere, arm64 included, SIMDe
# computes it as simde_mm256_mul_pd followed by simde_mm256_add_pd:
# the product t*(r1 - r0) is rounded, then the sum. The compiler
# contracts the scalar tail's a[i] + t*(b[i] - a[i]) into one fused
# multiply-add where the CPU has one, so on arm64 the tail entries and
# the vector entries can differ in the last bit.
# ---------------------------------------------------------------------------
def limber_krow_blend(ntab: int, row0: list, row1: list, out: list, t: float, nell: int) -> None:
    """Linear interpolation in ln k between two k-rows of a cached table at one weight t, o = a + t (b - a), four
    entries per vector pass and a scalar tail.

    Translates: cosmolike/cosmo2D_scuts.c#limber_krow_blend (3ab49b0)

    Parameters:
      ntab - number of planes blended together (1 or 2)
      row0 - left k-row per plane [ntab][nell]
      row1 - right k-row per plane [ntab][nell]
      out  - output rows [ntab][nell] (written in place)
      t    - the fixed blend weight, in [0, 1) on the interior
      nell - row length

    Returns:
      nothing (out filled)
    """
    # the blend weight t in all four lanes (set1 copies one scalar into
    # every lane): every entry of every row uses the same k-bracket weight
    # (C lines 290-292)
    vt = simde.simde_mm256_set1_pd(t)  # the weight in all 4 lanes
    for q in range(ntab):
        # (C lines 294-296)
        a = row0[q]
        b = row1[q]
        o = out[q]

        # scalar:
        #   for (int i = 0; i < nell; i++) {
        #     o[i] = a[i] + t*(b[i] - a[i]);
        #   }
        #
        # a and b are dC_X/dlnk at the k nodes below and above k, o the
        # value at k, all along the table's ell nodes. Lane j of an
        # iteration handles ell node i + j; nothing is added across lanes.
        # The vector loop runs while four entries remain (i <= nell - 4);
        # the scalar tail below finishes the last nell % 4 nodes.
        # (C lines 298-321)
        i = 0
        while i <= nell - 4:  # 4 entries per iteration
            # a[i..i+3]: the lower k-row at ell nodes i..i+3 (loadu reads
            # four consecutive doubles; no aligned address is required)
            v0 = simde.simde_mm256_loadu_pd(a[i:])

            # b[i..i+3]: the upper k-row at the same ell nodes
            v1 = simde.simde_mm256_loadu_pd(b[i:])

            # o[i..i+3] = a[i] + t*(b[i] - a[i]), the nested calls evaluated
            # inside out: sub_pd forms b[i] - a[i] on each lane; fmadd_pd
            # multiplies that by t and adds a[i] (one rounding with x86 FMA;
            # on arm64 the product is rounded, then the sum - see the
            # header); storeu_pd writes the four lanes to o[i..i+3]
            simde.simde_mm256_storeu_pd(o[i:],
                                        simde.simde_mm256_fmadd_pd(vt, simde.simde_mm256_sub_pd(v1, v0), v0))
            i += 4
        # scalar tail (C lines 322-324)
        while i < nell:
            o[i] = a[i] + t*(b[i] - a[i])
            i += 1


# ---------------------------------------------------------------------------
# Cached dC_ss/dlnk (2011.06469 eq 17): interpolates a (ln k, ln l)
# table filled by dC_ss_dlnk_tomo_limber_work (cosmo2D.c).
#
# One table entry = one Limber node. At fixed l, the Limber relation
# k = (l + 1/2)/chi makes each k select a single line-of-sight point
# (k the comoving wavenumber, in h/Mpc; chi the comoving distance):
#
#   fixed l:  k -> chi = (l + 1/2)/k -> a(chi) -> one evaluation of
#   the C_ss integrand core at that node
#
# where the "core" is the radial-weights x P_delta combination of the
# C_ss quadrature, TATT IA terms included (reducing identically to
# NLA) - everything under the C_ss line-of-sight integral except the
# measure and the ell prefactor. Each entry is the core times the
# change-of-variables amplitude:
#
#   dC_ss/dlnk(k, l) = core * ell_prefactor/fK,
#
# with fK = chi(a) the node's comoving distance in units of c/H0 (the
# C_ss code's fK: it equals the comoving angular diameter distance
# only in a flat cosmology) and
# ell_prefactor = l*(l-1)*(l+1)*(l+2)/(l+1/2)^4 the curved-sky spin-2
# prefactor: one factor sqrt((l+2)!/(l-2)!)/(l+1/2)^2 per shear field,
# -> 1 for l >> 1 (see the prefactor blocks in cosmo2D.c).
#
# The entry is exactly 0 when the node falls outside the source
# support. See the _work header for the derivation (the dchida
# cancellation) and the normalize-mode contract; this lookup function fills
# its table in the raw mode (normalize = 0), so the entries are dC
# itself, not dC/C.
#
# Table design: [2][shear_Npowerspectra][nlnk][nell] (EE and BB), with
# nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE] log-spaced k in
# [Ntable.dCX_dlnk_k[RANGE_MIN], Ntable.dCX_dlnk_k[RANGE_MAX]] and
# nell = Ntable.N_ell[NODES_DENSE] log-spaced multipoles covering
# 1 <= l <= Ntable.LMAX + 1; lookups interpolate bilinearly in
# (ln k, ln l) and a (k, l) outside the table returns 0.
#
# When the internal coarse grids are active (Ntable.N_ell[NODES_COARSE] on
# the ell axis, Ntable.dCX_dlnk_nlnk[NODES_COARSE] on ln k), the exact
# evaluations run on the coarse nodes and a tensor-product bicubic
# upsamples onto the unchanged dense table (see the strategy note in
# the refill block).
#
# Cache invalidation:
# recomputes when any of these change:
#   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
#   redshift.random_shear, Ntable.random
# (allocation and grid limits rebuild on Ntable.random alone).
# ---------------------------------------------------------------------------

# Static locals of dC_ss_dlnk_tomo_limber (C lines 400-414).
_dC_ss_dlnk_tomo_limber_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_dC_ss_dlnk_tomo_limber_table = None
# lim = table grid: [0..2] = ln l (min, max, step), [3..5] = ln k
_dC_ss_dlnk_tomo_limber_lim = np.zeros(6)
_dC_ss_dlnk_tomo_limber_nell = 0
_dC_ss_dlnk_tomo_limber_nlnk = 0
_dC_ss_dlnk_tomo_limber_lnkx = None  # fine ln k nodes
_dC_ss_dlnk_tomo_limber_lxv = None   # fine ell values
_dC_ss_dlnk_tomo_limber_nkc = 0      # used ln k node count (= nlnk when exact)
_dC_ss_dlnk_tomo_limber_nlc = 0      # used ell node count  (= nell when exact)
_dC_ss_dlnk_tomo_limber_dkc = 0.     # used grid spacings (ln k, ln l)
_dC_ss_dlnk_tomo_limber_dlc = 0.
_dC_ss_dlnk_tomo_limber_lnkc = None  # coarse ln k nodes
_dC_ss_dlnk_tomo_limber_lxc = None   # coarse ell values
_dC_ss_dlnk_tomo_limber_tabc = None  # coarse dC values


def dC_ss_dlnk_tomo_limber(k: float, l: float, ni: int, nj: int, EE: int) -> float:
    """The cached dC_ss/dlnk (EE or BB) of the pair (ni, nj) at (k, l), read bilinearly in (ln k, ln l) from a table
    filled by dC_ss_dlnk_tomo_limber_work in raw mode; the table is also published in dCss_.

    Translates: cosmolike/cosmo2D_scuts.c#dC_ss_dlnk_tomo_limber (3ab49b0)

    Parameters:
      k  - wavenumber in (Mpc/h)^-1
      l  - multipole (continuous)
      ni - first source redshift bin
      nj - second source redshift bin
      EE - 1 = E-mode, 0 = B-mode

    Returns:
      dC_ss/dlnk at (k, l) for the (ni, nj) pair; 0 outside the table
    """
    global _dC_ss_dlnk_tomo_limber_table, _dC_ss_dlnk_tomo_limber_nell, _dC_ss_dlnk_tomo_limber_nlnk
    global _dC_ss_dlnk_tomo_limber_lnkx, _dC_ss_dlnk_tomo_limber_lxv, _dC_ss_dlnk_tomo_limber_nkc
    global _dC_ss_dlnk_tomo_limber_nlc, _dC_ss_dlnk_tomo_limber_dkc, _dC_ss_dlnk_tomo_limber_dlc
    global _dC_ss_dlnk_tomo_limber_lnkc, _dC_ss_dlnk_tomo_limber_lxc, _dC_ss_dlnk_tomo_limber_tabc
    cache = _dC_ss_dlnk_tomo_limber_cache
    lim = _dC_ss_dlnk_tomo_limber_lim

    # The allocation tier, keyed on Ntable.random alone (C lines 416-428).
    # `cosmolike/cosmo2D_scuts.c`, suspected bug 1: the table is sized by tomo.shear_Npowerspectra but reallocated only
    # when Ntable.random changes.
    if None is _dC_ss_dlnk_tomo_limber_table or basics.fdiff2(cache[4], structs.Ntable.random):
        _dC_ss_dlnk_tomo_limber_nell = int(structs.Ntable.N_ell[structs.NODES_DENSE])
        nell = _dC_ss_dlnk_tomo_limber_nell
        lim[0] = 0.0  # ln(l = 1): the grid covers every multipole l >= 1
        lim[1] = math.log(structs.Ntable.LMAX + 1.)
        lim[2] = (lim[1] - lim[0]) / (float(nell) - 1.)

        _dC_ss_dlnk_tomo_limber_nlnk = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_DENSE])
        nlnk = _dC_ss_dlnk_tomo_limber_nlnk
        lim[3] = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MIN])
        lim[4] = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MAX])
        lim[5] = (lim[4] - lim[3]) / (float(nlnk) - 1.)

        if _dC_ss_dlnk_tomo_limber_table is not None: _dC_ss_dlnk_tomo_limber_table = None  # free(table)
        _dC_ss_dlnk_tomo_limber_table = basics.malloc4d(2, structs.tomo.shear_Npowerspectra, nlnk, nell)
        table = _dC_ss_dlnk_tomo_limber_table

        # The table published for the nointerp fills (C lines 430-435).
        dCss_.tab = table
        for j in range(6):
            dCss_.lim[j] = lim[j]
        dCss_.nlnk = nlnk
        dCss_.nell = nell

        # The fine nodes (C lines 437-446).
        if _dC_ss_dlnk_tomo_limber_lnkx is not None: _dC_ss_dlnk_tomo_limber_lnkx = None  # free(lnkx)
        _dC_ss_dlnk_tomo_limber_lnkx = basics.malloc1d(nlnk)
        for f in range(nlnk):
            _dC_ss_dlnk_tomo_limber_lnkx[f] = lim[3] + f*lim[5]
        if _dC_ss_dlnk_tomo_limber_lxv is not None: _dC_ss_dlnk_tomo_limber_lxv = None  # free(lxv)
        _dC_ss_dlnk_tomo_limber_lxv = basics.malloc1d(nell)
        for i in range(nell):
            _dC_ss_dlnk_tomo_limber_lxv[i] = math.exp(lim[0] + i*lim[2])

        # Coarse-grid workspace: allocations live here, in the Ntable
        # rebuild block; the per-cosmology refill only fills. Each axis
        # coarsens independently: Ntable.N_ell[NODES_COARSE] on the ell axis
        # (smooth) and Ntable.dCX_dlnk_nlnk[NODES_COARSE] on the ln k axis
        # (where the BAO wiggles live; structs.c records the measured RF
        # error of its default). An axis whose knob is 0 (off) or out of
        # range - fewer than the 4 nodes a natural cubic spline needs, or
        # not below the exact count - keeps its exact count.
        # (C lines 448-476)
        if _dC_ss_dlnk_tomo_limber_lnkc is not None: _dC_ss_dlnk_tomo_limber_lnkc = None  # free(lnkc); lnkc = NULL
        if _dC_ss_dlnk_tomo_limber_lxc is not None: _dC_ss_dlnk_tomo_limber_lxc = None    # free(lxc); lxc = NULL
        if _dC_ss_dlnk_tomo_limber_tabc is not None: _dC_ss_dlnk_tomo_limber_tabc = None  # free(tabc); tabc = NULL
        nk_int = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_COARSE])
        nl_int = int(structs.Ntable.N_ell[structs.NODES_COARSE])
        _dC_ss_dlnk_tomo_limber_nkc = nk_int if (nk_int > 3 and nk_int < nlnk) else nlnk
        _dC_ss_dlnk_tomo_limber_nlc = nl_int if (nl_int > 3 and nl_int < nell) else nell
        nkc = _dC_ss_dlnk_tomo_limber_nkc
        nlc = _dC_ss_dlnk_tomo_limber_nlc
        _dC_ss_dlnk_tomo_limber_dkc = (lim[4] - lim[3]) / (float(nkc) - 1.0)
        _dC_ss_dlnk_tomo_limber_dlc = (lim[1] - lim[0]) / (float(nlc) - 1.0)
        dkc = _dC_ss_dlnk_tomo_limber_dkc
        dlc = _dC_ss_dlnk_tomo_limber_dlc
        if nkc < nlnk or nlc < nell:
            _dC_ss_dlnk_tomo_limber_lnkc = basics.malloc1d(nkc)
            for f in range(nkc):
                _dC_ss_dlnk_tomo_limber_lnkc[f] = lim[3] + f*dkc
            _dC_ss_dlnk_tomo_limber_lxc = basics.malloc1d(nlc)
            for i in range(nlc):
                _dC_ss_dlnk_tomo_limber_lxc[i] = math.exp(lim[0] + i*dlc)
            _dC_ss_dlnk_tomo_limber_tabc = basics.malloc4d(2, structs.tomo.shear_Npowerspectra, nkc, nlc)

    table = _dC_ss_dlnk_tomo_limber_table
    nell = _dC_ss_dlnk_tomo_limber_nell
    nlnk = _dC_ss_dlnk_tomo_limber_nlnk
    nkc = _dC_ss_dlnk_tomo_limber_nkc
    nlc = _dC_ss_dlnk_tomo_limber_nlc
    dkc = _dC_ss_dlnk_tomo_limber_dkc
    dlc = _dC_ss_dlnk_tomo_limber_dlc
    tabc = _dC_ss_dlnk_tomo_limber_tabc

    # The refill tier (C lines 477-537).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_shear) or
            basics.fdiff2(cache[2], structs.nuisance.random_ia) or
            basics.fdiff2(cache[3], structs.redshift.random_shear) or
            basics.fdiff2(cache[4], structs.Ntable.random)):
        if nkc < nlnk or nlc < nell:
            # ---------------------------------------------------------------
            # The internal coarse grid, in 2D: general strategy.
            #
            # Every entry of this (ln k, ln l) table costs one exact
            # single-node Limber evaluation, and the full table is
            # 2 x pairs x nlnk x nell of them - the expensive part. The
            # consumers then read the table through bilinear interpolation
            # (interpol2d), which needs dense nodes to be accurate.
            #
            # So, exactly as in the 1D C_XY tables (cosmo2D.c): run the
            # exact evaluations on a coarse grid and upsample with a cubic
            # spline - here the tensor-product natural bicubic of
            # spline2d_upsample_uniform (basics.c), two 1D passes of the
            # house spline - and hand every consumer the same dense table:
            #
            #   exact single-node Limber on (nkc x nlc) nodes
            #     -> spline pass along ln l, one per coarse k row
            #     -> spline pass along ln k, one per fine ell column
            #     -> the unchanged (nlnk x nell) dense table
            #     -> the same bilinear reads by every consumer
            #
            # The two axes coarsen independently because their smoothness
            # differs: the ell direction is smooth (as in cosmo2D.c), but
            # the ln k direction carries the BAO wiggles of P(k), so its
            # knob needs the denser default (128 of 256 nodes, set in
            # structs.c, which records its measured RF error).
            # ---------------------------------------------------------------
            cosmo2D.dC_ss_dlnk_tomo_limber_work(_dC_ss_dlnk_tomo_limber_lnkc, nkc, _dC_ss_dlnk_tomo_limber_lxc, nlc,
                                                structs.tomo.shear_Npowerspectra, 0, tabc)

            # one tensor-product bicubic upsample per stored plane (each
            # call reads and writes only its own plane, so the planes
            # thread freely); an axis left exact passes through
            # (near-)unchanged
            # OpenMP: parallel for collapse(2) over (c, q), schedule(static) (C line 518)
            for c in range(2):
                for q in range(structs.tomo.shear_Npowerspectra):
                    basics.spline2d_upsample_uniform(tabc[c][q], nkc, nlc, dkc, dlc,
                                                     table[c][q], nlnk, nell)
        else:
            # exact fill: one single-node Limber evaluation per dense
            # (ln k, ln l) node, no upsampling
            cosmo2D.dC_ss_dlnk_tomo_limber_work(_dC_ss_dlnk_tomo_limber_lnkx, nlnk, _dC_ss_dlnk_tomo_limber_lxv, nell,
                                                structs.tomo.shear_Npowerspectra, 0, table)
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_shear
        cache[2] = structs.nuisance.random_ia
        cache[3] = structs.redshift.random_shear
        cache[4] = structs.Ntable.random

    # The bin checks (C lines 538-545).
    if (ni < 0 or ni > structs.redshift.shear_nbin - 1 or
            nj < 0 or nj > structs.redshift.shear_nbin - 1):
        log.log_fatal("error in selecting bin number (ni,nj) = [%d,%d]", ni, nj); raise SystemExit(1)
    q = redshift_spline.N_shear(ni, nj)
    if q < 0 or q > structs.tomo.shear_Npowerspectra - 1:
        log.log_fatal("internal logic error in selecting bin number"); raise SystemExit(1)

    # The bilinear read, 0 outside the table (C lines 546-552).
    lnl = math.log(l)
    lnk = math.log(k)
    return (0.0 if (lnk < lim[3] or lnk > lim[4]) else
            0.0 if (lnl < lim[0] or lnl > lim[1]) else
            basics.interpol2d(table[0][q] if (1 == EE) else table[1][q],
                              nlnk, lim[3], lim[4], lim[5], lnk,
                              nell, lim[0], lim[1], lim[2], lnl))


# ---------------------------------------------------------------------------
# Cached dlnC_ss/dlnk = (dC_ss/dlnk)/C_ss (2011.06469 eq 17): interpolates
# a (ln k, ln l) table filled by the normalized (normalize = 1) mode of
# dC_ss_dlnk_tomo_limber_work, which computes the C_ss rows with its own
# quadrature and divides each dC row in place (see
# dC_ss_dlnk_tomo_limber above for the tabulated node amplitude and
# the _work header for the fill).
#
# Each tabulated numerator entry is the single Limber-node evaluation
#
#   dC_ss/dlnk(k, l) = core * ell_prefactor/fK,
#
# at chi(a) = (l + 1/2)/k (see dC_ss_dlnk_tomo_limber above), and the
# denominator C_ss(l) row comes from the _work function's own
# Gauss-Legendre quadrature. The division is guarded: an effectively
# zero dC entry passes through unnormalized and an effectively zero
# C_ss maps the entry to 0.
#
# Table design: [2][shear_Npowerspectra][nlnk][nell] (EE and BB), with
# nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE] log-spaced k in
# [Ntable.dCX_dlnk_k[RANGE_MIN], Ntable.dCX_dlnk_k[RANGE_MAX]] and
# nell = Ntable.N_ell[NODES_DENSE] log-spaced multipoles covering
# 1 <= l <= Ntable.LMAX + 1 (the same grid as dC_ss_dlnk_tomo_limber);
# lookups interpolate bilinearly in (ln k, ln l) and a (k, l) outside
# the table returns 0.
#
# When the internal coarse grids are active (Ntable.N_ell[NODES_COARSE] on
# the ell axis, Ntable.dCX_dlnk_nlnk[NODES_COARSE] on ln k), the exact
# evaluations run on the coarse nodes and a tensor-product bicubic
# upsamples onto the unchanged dense table (see the strategy note in
# the refill block).
#
# Cache invalidation:
# recomputes when any of these change:
#   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
#   redshift.random_shear, Ntable.random
# (allocation and grid limits rebuild on Ntable.random alone).
# ---------------------------------------------------------------------------

# Static locals of dlnC_ss_dlnk_tomo_limber (C lines 615-629).
_dlnC_ss_dlnk_tomo_limber_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_dlnC_ss_dlnk_tomo_limber_table = None
# lim = table grid: [0..2] = ln l (min, max, step), [3..5] = ln k
_dlnC_ss_dlnk_tomo_limber_lim = np.zeros(6)
_dlnC_ss_dlnk_tomo_limber_nell = 0
_dlnC_ss_dlnk_tomo_limber_nlnk = 0
_dlnC_ss_dlnk_tomo_limber_lnkx = None  # fine ln k nodes
_dlnC_ss_dlnk_tomo_limber_lxv = None   # fine ell values
_dlnC_ss_dlnk_tomo_limber_nkc = 0      # used ln k node count (= nlnk when exact)
_dlnC_ss_dlnk_tomo_limber_nlc = 0      # used ell node count  (= nell when exact)
_dlnC_ss_dlnk_tomo_limber_dkc = 0.     # used grid spacings (ln k, ln l)
_dlnC_ss_dlnk_tomo_limber_dlc = 0.
_dlnC_ss_dlnk_tomo_limber_lnkc = None  # coarse ln k nodes
_dlnC_ss_dlnk_tomo_limber_lxc = None   # coarse ell values
_dlnC_ss_dlnk_tomo_limber_tabc = None  # coarse dC values


def dlnC_ss_dlnk_tomo_limber(k: float, l: float, ni: int, nj: int, EE: int) -> float:
    """The cached dlnC_ss/dlnk = (dC_ss/dlnk)/C_ss (EE or BB) of the pair (ni, nj) at (k, l), read bilinearly in
    (ln k, ln l) from a table filled by dC_ss_dlnk_tomo_limber_work in normalized mode.

    Translates: cosmolike/cosmo2D_scuts.c#dlnC_ss_dlnk_tomo_limber (3ab49b0)

    Parameters:
      k  - wavenumber in (Mpc/h)^-1
      l  - multipole (continuous)
      ni - first source redshift bin
      nj - second source redshift bin
      EE - 1 = E-mode, 0 = B-mode

    Returns:
      dlnC_ss/dlnk at (k, l) for the (ni, nj) pair; 0 outside the table
    """
    global _dlnC_ss_dlnk_tomo_limber_table, _dlnC_ss_dlnk_tomo_limber_nell, _dlnC_ss_dlnk_tomo_limber_nlnk
    global _dlnC_ss_dlnk_tomo_limber_lnkx, _dlnC_ss_dlnk_tomo_limber_lxv, _dlnC_ss_dlnk_tomo_limber_nkc
    global _dlnC_ss_dlnk_tomo_limber_nlc, _dlnC_ss_dlnk_tomo_limber_dkc, _dlnC_ss_dlnk_tomo_limber_dlc
    global _dlnC_ss_dlnk_tomo_limber_lnkc, _dlnC_ss_dlnk_tomo_limber_lxc, _dlnC_ss_dlnk_tomo_limber_tabc
    cache = _dlnC_ss_dlnk_tomo_limber_cache
    lim = _dlnC_ss_dlnk_tomo_limber_lim

    # The allocation tier, keyed on Ntable.random alone (C lines 631-643).
    # `cosmolike/cosmo2D_scuts.c`, suspected bug 1: the table is sized by tomo.shear_Npowerspectra but reallocated only
    # when Ntable.random changes.
    if None is _dlnC_ss_dlnk_tomo_limber_table or basics.fdiff2(cache[4], structs.Ntable.random):
        _dlnC_ss_dlnk_tomo_limber_nell = int(structs.Ntable.N_ell[structs.NODES_DENSE])
        nell = _dlnC_ss_dlnk_tomo_limber_nell
        lim[0] = 0.0  # ln(l = 1): the grid covers every multipole l >= 1
        lim[1] = math.log(structs.Ntable.LMAX + 1.)
        lim[2] = (lim[1] - lim[0]) / (float(nell) - 1.)

        _dlnC_ss_dlnk_tomo_limber_nlnk = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_DENSE])
        nlnk = _dlnC_ss_dlnk_tomo_limber_nlnk
        lim[3] = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MIN])
        lim[4] = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MAX])
        lim[5] = (lim[4] - lim[3]) / (float(nlnk) - 1.)

        if _dlnC_ss_dlnk_tomo_limber_table is not None: _dlnC_ss_dlnk_tomo_limber_table = None  # free(table)
        _dlnC_ss_dlnk_tomo_limber_table = basics.malloc4d(2, structs.tomo.shear_Npowerspectra, nlnk, nell)
        table = _dlnC_ss_dlnk_tomo_limber_table

        # The fine nodes (C lines 645-654).
        if _dlnC_ss_dlnk_tomo_limber_lnkx is not None: _dlnC_ss_dlnk_tomo_limber_lnkx = None  # free(lnkx)
        _dlnC_ss_dlnk_tomo_limber_lnkx = basics.malloc1d(nlnk)
        for f in range(nlnk):
            _dlnC_ss_dlnk_tomo_limber_lnkx[f] = lim[3] + f*lim[5]
        if _dlnC_ss_dlnk_tomo_limber_lxv is not None: _dlnC_ss_dlnk_tomo_limber_lxv = None  # free(lxv)
        _dlnC_ss_dlnk_tomo_limber_lxv = basics.malloc1d(nell)
        for i in range(nell):
            _dlnC_ss_dlnk_tomo_limber_lxv[i] = math.exp(lim[0] + i*lim[2])

        # Coarse-grid workspace: allocations live here, in the Ntable
        # rebuild block; the per-cosmology refill only fills. Each axis
        # coarsens independently: Ntable.N_ell[NODES_COARSE] on the ell axis
        # (smooth) and Ntable.dCX_dlnk_nlnk[NODES_COARSE] on the ln k axis
        # (where the BAO wiggles live; structs.c records the measured RF
        # error of its default). An axis whose knob is 0 (off) or out of
        # range - fewer than the 4 nodes a natural cubic spline needs, or
        # not below the exact count - keeps its exact count.
        # (C lines 656-684)
        if _dlnC_ss_dlnk_tomo_limber_lnkc is not None: _dlnC_ss_dlnk_tomo_limber_lnkc = None  # free(lnkc); lnkc = NULL
        if _dlnC_ss_dlnk_tomo_limber_lxc is not None: _dlnC_ss_dlnk_tomo_limber_lxc = None    # free(lxc); lxc = NULL
        if _dlnC_ss_dlnk_tomo_limber_tabc is not None: _dlnC_ss_dlnk_tomo_limber_tabc = None  # free(tabc); tabc = NULL
        nk_int = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_COARSE])
        nl_int = int(structs.Ntable.N_ell[structs.NODES_COARSE])
        _dlnC_ss_dlnk_tomo_limber_nkc = nk_int if (nk_int > 3 and nk_int < nlnk) else nlnk
        _dlnC_ss_dlnk_tomo_limber_nlc = nl_int if (nl_int > 3 and nl_int < nell) else nell
        nkc = _dlnC_ss_dlnk_tomo_limber_nkc
        nlc = _dlnC_ss_dlnk_tomo_limber_nlc
        _dlnC_ss_dlnk_tomo_limber_dkc = (lim[4] - lim[3]) / (float(nkc) - 1.0)
        _dlnC_ss_dlnk_tomo_limber_dlc = (lim[1] - lim[0]) / (float(nlc) - 1.0)
        dkc = _dlnC_ss_dlnk_tomo_limber_dkc
        dlc = _dlnC_ss_dlnk_tomo_limber_dlc
        if nkc < nlnk or nlc < nell:
            _dlnC_ss_dlnk_tomo_limber_lnkc = basics.malloc1d(nkc)
            for f in range(nkc):
                _dlnC_ss_dlnk_tomo_limber_lnkc[f] = lim[3] + f*dkc
            _dlnC_ss_dlnk_tomo_limber_lxc = basics.malloc1d(nlc)
            for i in range(nlc):
                _dlnC_ss_dlnk_tomo_limber_lxc[i] = math.exp(lim[0] + i*dlc)
            _dlnC_ss_dlnk_tomo_limber_tabc = basics.malloc4d(2, structs.tomo.shear_Npowerspectra, nkc, nlc)

    table = _dlnC_ss_dlnk_tomo_limber_table
    nell = _dlnC_ss_dlnk_tomo_limber_nell
    nlnk = _dlnC_ss_dlnk_tomo_limber_nlnk
    nkc = _dlnC_ss_dlnk_tomo_limber_nkc
    nlc = _dlnC_ss_dlnk_tomo_limber_nlc
    dkc = _dlnC_ss_dlnk_tomo_limber_dkc
    dlc = _dlnC_ss_dlnk_tomo_limber_dlc
    tabc = _dlnC_ss_dlnk_tomo_limber_tabc

    # The refill tier (C lines 685-725).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_shear) or
            basics.fdiff2(cache[2], structs.nuisance.random_ia) or
            basics.fdiff2(cache[3], structs.redshift.random_shear) or
            basics.fdiff2(cache[4], structs.Ntable.random)):
        if nkc < nlnk or nlc < nell:
            # Internal coarse grid, in 2D: exact single-node Limber on the
            # (nkc x nlc) coarse nodes, then the tensor-product natural
            # bicubic of spline2d_upsample_uniform fills the unchanged
            # dense table (full strategy note: dC_ss_dlnk_tomo_limber's
            # refill above; the ell axis is smooth, the ln k axis carries
            # the BAO wiggles; structs.c records the default's measured RF
            # error).
            cosmo2D.dC_ss_dlnk_tomo_limber_work(_dlnC_ss_dlnk_tomo_limber_lnkc, nkc, _dlnC_ss_dlnk_tomo_limber_lxc, nlc,
                                                structs.tomo.shear_Npowerspectra, 1, tabc)

            # one tensor-product bicubic upsample per stored plane (each
            # call reads and writes only its own plane, so the planes
            # thread freely); an axis left exact passes through
            # (near-)unchanged
            # OpenMP: parallel for collapse(2) over (c, q), schedule(static) (C line 706)
            for c in range(2):
                for q in range(structs.tomo.shear_Npowerspectra):
                    basics.spline2d_upsample_uniform(tabc[c][q], nkc, nlc, dkc, dlc,
                                                     table[c][q], nlnk, nell)
        else:
            # exact fill: one single-node Limber evaluation per dense
            # (ln k, ln l) node, no upsampling
            cosmo2D.dC_ss_dlnk_tomo_limber_work(_dlnC_ss_dlnk_tomo_limber_lnkx, nlnk,
                                                _dlnC_ss_dlnk_tomo_limber_lxv, nell,
                                                structs.tomo.shear_Npowerspectra, 1, table)
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_shear
        cache[2] = structs.nuisance.random_ia
        cache[3] = structs.redshift.random_shear
        cache[4] = structs.Ntable.random

    # The bin checks (C lines 726-733).
    if (ni < 0 or ni > structs.redshift.shear_nbin - 1 or
            nj < 0 or nj > structs.redshift.shear_nbin - 1):
        log.log_fatal("error in selecting bin number (ni,nj) = [%d,%d]", ni, nj); raise SystemExit(1)
    q = redshift_spline.N_shear(ni, nj)
    if q < 0 or q > structs.tomo.shear_Npowerspectra - 1:
        log.log_fatal("internal logic error in selecting bin number"); raise SystemExit(1)

    # The bilinear read, 0 outside the table (C lines 734-740).
    lnl = math.log(l)
    lnk = math.log(k)
    return (0.0 if (lnk < lim[3] or lnk > lim[4]) else
            0.0 if (lnl < lim[0] or lnl > lim[1]) else
            basics.interpol2d(table[0][q] if (1 == EE) else table[1][q],
                              nlnk, lim[3], lim[4], lim[5], lnk,
                              nell, lim[0], lim[1], lim[2], lnl))


# ---------------------------------------------------------------------------
# Cached dC_ks/dlnk (2011.06469 eq 17): interpolates a (ln k, ln l)
# table filled by dC_ks_dlnk_tomo_limber_work (cosmo2D.c).
#
# One table entry = one Limber node, as in the ss case:
#
#   fixed l:  k -> chi = (l + 1/2)/k -> a(chi) -> one evaluation of
#   the C_ks integrand core (W_kappa - W_source*IA_A1)*W_k*P_delta
#
# times the change-of-variables amplitude:
#
#   dC_ks/dlnk(k, l) = core * pf1*pf2/fK,
#
# with fK = chi(a) the node's comoving distance in units of c/H0 (as in
# the ss case: the comoving angular diameter distance only in a flat
# cosmology) and the curved-sky prefactors of the spin-0 x spin-2
# cross (1812.05995 eqs 74-79):
#
#   pf1 = l*(l+1)/(l+1/2)^2                    (CMB kappa, spin-0)
#   pf2 = sqrt((l-1)*l*(l+1)*(l+2))/(l+1/2)^2  (shear, spin-2)
#
# The entry is exactly 0 when the node falls outside bin ni's source
# support. See the _work header for the derivation and the
# normalize-mode contract; this lookup function fills its table in the raw
# mode (normalize = 0), so the entries are dC itself, not dC/C.
#
# Table design: [shear_nbin][nlnk][nell] (the ks cross has one component
# per source bin, so there is no EE/BB leading dimension), on the same
# (ln k, ln l) grid as the ss tables: the Ntable.dCX_dlnk k range and
# 1 <= l <= Ntable.LMAX + 1; a (k, l) outside the table returns 0.
#
# When the internal coarse grids are active (Ntable.N_ell[NODES_COARSE] on
# the ell axis, Ntable.dCX_dlnk_nlnk[NODES_COARSE] on ln k), the exact
# evaluations run on the coarse nodes and a tensor-product bicubic
# upsamples onto the unchanged dense table (see the strategy note in
# the refill block).
#
# Cache invalidation:
# recomputes when any of these change:
#   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
#   redshift.random_shear, Ntable.random
# (the same keys as the C_ks C_ell cache; the CMB beam enters only
# downstream, in the w_ks projection, so cmb.random is not a key here).
# ---------------------------------------------------------------------------

# Static locals of dC_ks_dlnk_tomo_limber (C lines 805-819).
_dC_ks_dlnk_tomo_limber_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_dC_ks_dlnk_tomo_limber_table = None
# lim = table grid: [0..2] = ln l (min, max, step), [3..5] = ln k
_dC_ks_dlnk_tomo_limber_lim = np.zeros(6)
_dC_ks_dlnk_tomo_limber_nell = 0
_dC_ks_dlnk_tomo_limber_nlnk = 0
_dC_ks_dlnk_tomo_limber_lnkx = None  # fine ln k nodes
_dC_ks_dlnk_tomo_limber_lxv = None   # fine ell values
_dC_ks_dlnk_tomo_limber_nkc = 0      # used ln k node count (= nlnk when exact)
_dC_ks_dlnk_tomo_limber_nlc = 0      # used ell node count  (= nell when exact)
_dC_ks_dlnk_tomo_limber_dkc = 0.     # used grid spacings (ln k, ln l)
_dC_ks_dlnk_tomo_limber_dlc = 0.
_dC_ks_dlnk_tomo_limber_lnkc = None  # coarse ln k nodes
_dC_ks_dlnk_tomo_limber_lxc = None   # coarse ell values
_dC_ks_dlnk_tomo_limber_tabc = None  # coarse dC values


def dC_ks_dlnk_tomo_limber(k: float, l: float, ni: int) -> float:
    """The cached dC_ks/dlnk of source bin ni at (k, l), read bilinearly in (ln k, ln l) from a table filled by
    dC_ks_dlnk_tomo_limber_work in raw mode; the table is also published in dCks_.

    Translates: cosmolike/cosmo2D_scuts.c#dC_ks_dlnk_tomo_limber (3ab49b0)

    Parameters:
      k  - wavenumber in (Mpc/h)^-1
      l  - multipole (continuous)
      ni - source redshift bin

    Returns:
      dC_ks/dlnk at (k, l) for bin ni; 0 outside the table
    """
    global _dC_ks_dlnk_tomo_limber_table, _dC_ks_dlnk_tomo_limber_nell, _dC_ks_dlnk_tomo_limber_nlnk
    global _dC_ks_dlnk_tomo_limber_lnkx, _dC_ks_dlnk_tomo_limber_lxv, _dC_ks_dlnk_tomo_limber_nkc
    global _dC_ks_dlnk_tomo_limber_nlc, _dC_ks_dlnk_tomo_limber_dkc, _dC_ks_dlnk_tomo_limber_dlc
    global _dC_ks_dlnk_tomo_limber_lnkc, _dC_ks_dlnk_tomo_limber_lxc, _dC_ks_dlnk_tomo_limber_tabc
    cache = _dC_ks_dlnk_tomo_limber_cache
    lim = _dC_ks_dlnk_tomo_limber_lim

    # The allocation tier, keyed on Ntable.random alone (C lines 821-833).
    # `cosmolike/cosmo2D_scuts.c`, suspected bug 1: the table is sized by redshift.shear_nbin but reallocated only when
    # Ntable.random changes.
    if None is _dC_ks_dlnk_tomo_limber_table or basics.fdiff2(cache[4], structs.Ntable.random):
        _dC_ks_dlnk_tomo_limber_nell = int(structs.Ntable.N_ell[structs.NODES_DENSE])
        nell = _dC_ks_dlnk_tomo_limber_nell
        lim[0] = 0.0  # ln(l = 1): the grid covers every multipole l >= 1
        lim[1] = math.log(structs.Ntable.LMAX + 1.)
        lim[2] = (lim[1] - lim[0]) / (float(nell) - 1.)

        _dC_ks_dlnk_tomo_limber_nlnk = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_DENSE])
        nlnk = _dC_ks_dlnk_tomo_limber_nlnk
        lim[3] = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MIN])
        lim[4] = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MAX])
        lim[5] = (lim[4] - lim[3]) / (float(nlnk) - 1.)

        if _dC_ks_dlnk_tomo_limber_table is not None: _dC_ks_dlnk_tomo_limber_table = None  # free(table)
        _dC_ks_dlnk_tomo_limber_table = basics.malloc3d(structs.redshift.shear_nbin, nlnk, nell)
        table = _dC_ks_dlnk_tomo_limber_table

        # The table published for the nointerp fills (C lines 835-840).
        dCks_.tab = table
        for j in range(6):
            dCks_.lim[j] = lim[j]
        dCks_.nlnk = nlnk
        dCks_.nell = nell

        # The fine nodes (C lines 842-851).
        if _dC_ks_dlnk_tomo_limber_lnkx is not None: _dC_ks_dlnk_tomo_limber_lnkx = None  # free(lnkx)
        _dC_ks_dlnk_tomo_limber_lnkx = basics.malloc1d(nlnk)
        for f in range(nlnk):
            _dC_ks_dlnk_tomo_limber_lnkx[f] = lim[3] + f*lim[5]
        if _dC_ks_dlnk_tomo_limber_lxv is not None: _dC_ks_dlnk_tomo_limber_lxv = None  # free(lxv)
        _dC_ks_dlnk_tomo_limber_lxv = basics.malloc1d(nell)
        for i in range(nell):
            _dC_ks_dlnk_tomo_limber_lxv[i] = math.exp(lim[0] + i*lim[2])

        # Coarse-grid workspace: allocations live here, in the Ntable
        # rebuild block; the per-cosmology refill only fills. Each axis
        # coarsens independently: Ntable.N_ell[NODES_COARSE] on the ell axis
        # (smooth) and Ntable.dCX_dlnk_nlnk[NODES_COARSE] on the ln k axis
        # (where the BAO wiggles live; structs.c records the measured RF
        # error of its default). An axis whose knob is 0 (off) or out of
        # range - fewer than the 4 nodes a natural cubic spline needs, or
        # not below the exact count - keeps its exact count.
        # (C lines 853-881)
        if _dC_ks_dlnk_tomo_limber_lnkc is not None: _dC_ks_dlnk_tomo_limber_lnkc = None  # free(lnkc); lnkc = NULL
        if _dC_ks_dlnk_tomo_limber_lxc is not None: _dC_ks_dlnk_tomo_limber_lxc = None    # free(lxc); lxc = NULL
        if _dC_ks_dlnk_tomo_limber_tabc is not None: _dC_ks_dlnk_tomo_limber_tabc = None  # free(tabc); tabc = NULL
        nk_int = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_COARSE])
        nl_int = int(structs.Ntable.N_ell[structs.NODES_COARSE])
        _dC_ks_dlnk_tomo_limber_nkc = nk_int if (nk_int > 3 and nk_int < nlnk) else nlnk
        _dC_ks_dlnk_tomo_limber_nlc = nl_int if (nl_int > 3 and nl_int < nell) else nell
        nkc = _dC_ks_dlnk_tomo_limber_nkc
        nlc = _dC_ks_dlnk_tomo_limber_nlc
        _dC_ks_dlnk_tomo_limber_dkc = (lim[4] - lim[3]) / (float(nkc) - 1.0)
        _dC_ks_dlnk_tomo_limber_dlc = (lim[1] - lim[0]) / (float(nlc) - 1.0)
        dkc = _dC_ks_dlnk_tomo_limber_dkc
        dlc = _dC_ks_dlnk_tomo_limber_dlc
        if nkc < nlnk or nlc < nell:
            _dC_ks_dlnk_tomo_limber_lnkc = basics.malloc1d(nkc)
            for f in range(nkc):
                _dC_ks_dlnk_tomo_limber_lnkc[f] = lim[3] + f*dkc
            _dC_ks_dlnk_tomo_limber_lxc = basics.malloc1d(nlc)
            for i in range(nlc):
                _dC_ks_dlnk_tomo_limber_lxc[i] = math.exp(lim[0] + i*dlc)
            _dC_ks_dlnk_tomo_limber_tabc = basics.malloc3d(structs.redshift.shear_nbin, nkc, nlc)

    table = _dC_ks_dlnk_tomo_limber_table
    nell = _dC_ks_dlnk_tomo_limber_nell
    nlnk = _dC_ks_dlnk_tomo_limber_nlnk
    nkc = _dC_ks_dlnk_tomo_limber_nkc
    nlc = _dC_ks_dlnk_tomo_limber_nlc
    dkc = _dC_ks_dlnk_tomo_limber_dkc
    dlc = _dC_ks_dlnk_tomo_limber_dlc
    tabc = _dC_ks_dlnk_tomo_limber_tabc

    # The refill tier (C lines 882-920).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_shear) or
            basics.fdiff2(cache[2], structs.nuisance.random_ia) or
            basics.fdiff2(cache[3], structs.redshift.random_shear) or
            basics.fdiff2(cache[4], structs.Ntable.random)):
        if nkc < nlnk or nlc < nell:
            # Internal coarse grid, in 2D: exact single-node Limber on the
            # (nkc x nlc) coarse nodes, then the tensor-product natural
            # bicubic of spline2d_upsample_uniform fills the unchanged
            # dense table (full strategy note: dC_ss_dlnk_tomo_limber's
            # refill above; the ell axis is smooth, the ln k axis carries
            # the BAO wiggles; structs.c records the default's measured RF
            # error).
            cosmo2D.dC_ks_dlnk_tomo_limber_work(_dC_ks_dlnk_tomo_limber_lnkc, nkc, _dC_ks_dlnk_tomo_limber_lxc, nlc,
                                                structs.redshift.shear_nbin, 0, tabc)

            # one tensor-product bicubic upsample per stored plane (each
            # call reads and writes only its own plane, so the planes
            # thread freely); an axis left exact passes through
            # (near-)unchanged
            # OpenMP: parallel for over nz, schedule(static) (C line 903)
            for nz in range(structs.redshift.shear_nbin):
                basics.spline2d_upsample_uniform(tabc[nz], nkc, nlc, dkc, dlc,
                                                 table[nz], nlnk, nell)
        else:
            # exact fill: one single-node Limber evaluation per dense
            # (ln k, ln l) node, no upsampling
            cosmo2D.dC_ks_dlnk_tomo_limber_work(_dC_ks_dlnk_tomo_limber_lnkx, nlnk, _dC_ks_dlnk_tomo_limber_lxv, nell,
                                                structs.redshift.shear_nbin, 0, table)
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_shear
        cache[2] = structs.nuisance.random_ia
        cache[3] = structs.redshift.random_shear
        cache[4] = structs.Ntable.random

    # The bin checks (C lines 921-923).
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.log_fatal("error in selecting bin number ni = %d", ni); raise SystemExit(1)

    # The bilinear read, 0 outside the table (C lines 924-930).
    lnl = math.log(l)
    lnk = math.log(k)
    return (0.0 if (lnk < lim[3] or lnk > lim[4]) else
            0.0 if (lnl < lim[0] or lnl > lim[1]) else
            basics.interpol2d(table[ni],
                              nlnk, lim[3], lim[4], lim[5], lnk,
                              nell, lim[0], lim[1], lim[2], lnl))


# ---------------------------------------------------------------------------
# Cached dlnC_ks/dlnk = (dC_ks/dlnk)/C_ks (2011.06469 eq 17): interpolates
# a (ln k, ln l) table filled by the normalized (normalize = 1) mode of
# dC_ks_dlnk_tomo_limber_work, which computes the C_ks rows with its own
# per-bin quadrature and divides each dC row in place (see
# dC_ks_dlnk_tomo_limber above for the tabulated node amplitude).
#
# Each tabulated numerator entry is the single Limber-node evaluation
#
#   dC_ks/dlnk(k, l) = core * pf1*pf2/fK,
#
# at chi(a) = (l + 1/2)/k (see dC_ks_dlnk_tomo_limber above for the
# spin-0 x spin-2 prefactors), and the denominator C_ks(l) row comes
# from the _work function's own per-bin Gauss-Legendre quadrature. The
# division is guarded: an effectively zero dC entry passes through
# unnormalized and an effectively zero C_ks maps the entry to 0.
#
# Table design: [shear_nbin][nlnk][nell] (one component per source
# bin), with nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE] log-spaced k in
# [Ntable.dCX_dlnk_k[RANGE_MIN], Ntable.dCX_dlnk_k[RANGE_MAX]] and
# nell = Ntable.N_ell[NODES_DENSE] log-spaced multipoles covering
# 1 <= l <= Ntable.LMAX + 1 (the same grid as
# dC_ks_dlnk_tomo_limber); lookups interpolate bilinearly in
# (ln k, ln l) and a (k, l) outside the table returns 0.
#
# When the internal coarse grids are active (Ntable.N_ell[NODES_COARSE] on
# the ell axis, Ntable.dCX_dlnk_nlnk[NODES_COARSE] on ln k), the exact
# evaluations run on the coarse nodes and a tensor-product bicubic
# upsamples onto the unchanged dense table (see the strategy note in
# the refill block).
#
# Cache invalidation:
# recomputes when any of these change:
#   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
#   redshift.random_shear, Ntable.random
# (cmb.random is not a key: the CMB beam enters only downstream, in the
# w_ks projection).
# ---------------------------------------------------------------------------

# Static locals of dlnC_ks_dlnk_tomo_limber (C lines 989-1003).
_dlnC_ks_dlnk_tomo_limber_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_dlnC_ks_dlnk_tomo_limber_table = None
# lim = table grid: [0..2] = ln l (min, max, step), [3..5] = ln k
_dlnC_ks_dlnk_tomo_limber_lim = np.zeros(6)
_dlnC_ks_dlnk_tomo_limber_nell = 0
_dlnC_ks_dlnk_tomo_limber_nlnk = 0
_dlnC_ks_dlnk_tomo_limber_lnkx = None  # fine ln k nodes
_dlnC_ks_dlnk_tomo_limber_lxv = None   # fine ell values
_dlnC_ks_dlnk_tomo_limber_nkc = 0      # used ln k node count (= nlnk when exact)
_dlnC_ks_dlnk_tomo_limber_nlc = 0      # used ell node count  (= nell when exact)
_dlnC_ks_dlnk_tomo_limber_dkc = 0.     # used grid spacings (ln k, ln l)
_dlnC_ks_dlnk_tomo_limber_dlc = 0.
_dlnC_ks_dlnk_tomo_limber_lnkc = None  # coarse ln k nodes
_dlnC_ks_dlnk_tomo_limber_lxc = None   # coarse ell values
_dlnC_ks_dlnk_tomo_limber_tabc = None  # coarse dC values


def dlnC_ks_dlnk_tomo_limber(k: float, l: float, ni: int) -> float:
    """The cached dlnC_ks/dlnk = (dC_ks/dlnk)/C_ks of source bin ni at (k, l), read bilinearly in (ln k, ln l) from a
    table filled by dC_ks_dlnk_tomo_limber_work in normalized mode.

    Translates: cosmolike/cosmo2D_scuts.c#dlnC_ks_dlnk_tomo_limber (3ab49b0)

    Parameters:
      k  - wavenumber in (Mpc/h)^-1
      l  - multipole (continuous)
      ni - source redshift bin

    Returns:
      dlnC_ks/dlnk at (k, l) for bin ni; 0 outside the table
    """
    global _dlnC_ks_dlnk_tomo_limber_table, _dlnC_ks_dlnk_tomo_limber_nell, _dlnC_ks_dlnk_tomo_limber_nlnk
    global _dlnC_ks_dlnk_tomo_limber_lnkx, _dlnC_ks_dlnk_tomo_limber_lxv, _dlnC_ks_dlnk_tomo_limber_nkc
    global _dlnC_ks_dlnk_tomo_limber_nlc, _dlnC_ks_dlnk_tomo_limber_dkc, _dlnC_ks_dlnk_tomo_limber_dlc
    global _dlnC_ks_dlnk_tomo_limber_lnkc, _dlnC_ks_dlnk_tomo_limber_lxc, _dlnC_ks_dlnk_tomo_limber_tabc
    cache = _dlnC_ks_dlnk_tomo_limber_cache
    lim = _dlnC_ks_dlnk_tomo_limber_lim

    # The allocation tier, keyed on Ntable.random alone (C lines 1005-1017).
    # `cosmolike/cosmo2D_scuts.c`, suspected bug 1: the table is sized by redshift.shear_nbin but reallocated only when
    # Ntable.random changes.
    if None is _dlnC_ks_dlnk_tomo_limber_table or basics.fdiff2(cache[4], structs.Ntable.random):
        _dlnC_ks_dlnk_tomo_limber_nell = int(structs.Ntable.N_ell[structs.NODES_DENSE])
        nell = _dlnC_ks_dlnk_tomo_limber_nell
        lim[0] = 0.0  # ln(l = 1): the grid covers every multipole l >= 1
        lim[1] = math.log(structs.Ntable.LMAX + 1.)
        lim[2] = (lim[1] - lim[0]) / (float(nell) - 1.)

        _dlnC_ks_dlnk_tomo_limber_nlnk = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_DENSE])
        nlnk = _dlnC_ks_dlnk_tomo_limber_nlnk
        lim[3] = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MIN])
        lim[4] = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MAX])
        lim[5] = (lim[4] - lim[3]) / (float(nlnk) - 1.)

        if _dlnC_ks_dlnk_tomo_limber_table is not None: _dlnC_ks_dlnk_tomo_limber_table = None  # free(table)
        _dlnC_ks_dlnk_tomo_limber_table = basics.malloc3d(structs.redshift.shear_nbin, nlnk, nell)
        table = _dlnC_ks_dlnk_tomo_limber_table

        # The fine nodes (C lines 1019-1028).
        if _dlnC_ks_dlnk_tomo_limber_lnkx is not None: _dlnC_ks_dlnk_tomo_limber_lnkx = None  # free(lnkx)
        _dlnC_ks_dlnk_tomo_limber_lnkx = basics.malloc1d(nlnk)
        for f in range(nlnk):
            _dlnC_ks_dlnk_tomo_limber_lnkx[f] = lim[3] + f*lim[5]
        if _dlnC_ks_dlnk_tomo_limber_lxv is not None: _dlnC_ks_dlnk_tomo_limber_lxv = None  # free(lxv)
        _dlnC_ks_dlnk_tomo_limber_lxv = basics.malloc1d(nell)
        for i in range(nell):
            _dlnC_ks_dlnk_tomo_limber_lxv[i] = math.exp(lim[0] + i*lim[2])

        # Coarse-grid workspace: allocations live here, in the Ntable
        # rebuild block; the per-cosmology refill only fills. Each axis
        # coarsens independently: Ntable.N_ell[NODES_COARSE] on the ell axis
        # (smooth) and Ntable.dCX_dlnk_nlnk[NODES_COARSE] on the ln k axis
        # (where the BAO wiggles live; structs.c records the measured RF
        # error of its default). An axis whose knob is 0 (off) or out of
        # range - fewer than the 4 nodes a natural cubic spline needs, or
        # not below the exact count - keeps its exact count.
        # (C lines 1030-1058)
        if _dlnC_ks_dlnk_tomo_limber_lnkc is not None: _dlnC_ks_dlnk_tomo_limber_lnkc = None  # free(lnkc); lnkc = NULL
        if _dlnC_ks_dlnk_tomo_limber_lxc is not None: _dlnC_ks_dlnk_tomo_limber_lxc = None    # free(lxc); lxc = NULL
        if _dlnC_ks_dlnk_tomo_limber_tabc is not None: _dlnC_ks_dlnk_tomo_limber_tabc = None  # free(tabc); tabc = NULL
        nk_int = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_COARSE])
        nl_int = int(structs.Ntable.N_ell[structs.NODES_COARSE])
        _dlnC_ks_dlnk_tomo_limber_nkc = nk_int if (nk_int > 3 and nk_int < nlnk) else nlnk
        _dlnC_ks_dlnk_tomo_limber_nlc = nl_int if (nl_int > 3 and nl_int < nell) else nell
        nkc = _dlnC_ks_dlnk_tomo_limber_nkc
        nlc = _dlnC_ks_dlnk_tomo_limber_nlc
        _dlnC_ks_dlnk_tomo_limber_dkc = (lim[4] - lim[3]) / (float(nkc) - 1.0)
        _dlnC_ks_dlnk_tomo_limber_dlc = (lim[1] - lim[0]) / (float(nlc) - 1.0)
        dkc = _dlnC_ks_dlnk_tomo_limber_dkc
        dlc = _dlnC_ks_dlnk_tomo_limber_dlc
        if nkc < nlnk or nlc < nell:
            _dlnC_ks_dlnk_tomo_limber_lnkc = basics.malloc1d(nkc)
            for f in range(nkc):
                _dlnC_ks_dlnk_tomo_limber_lnkc[f] = lim[3] + f*dkc
            _dlnC_ks_dlnk_tomo_limber_lxc = basics.malloc1d(nlc)
            for i in range(nlc):
                _dlnC_ks_dlnk_tomo_limber_lxc[i] = math.exp(lim[0] + i*dlc)
            _dlnC_ks_dlnk_tomo_limber_tabc = basics.malloc3d(structs.redshift.shear_nbin, nkc, nlc)

    table = _dlnC_ks_dlnk_tomo_limber_table
    nell = _dlnC_ks_dlnk_tomo_limber_nell
    nlnk = _dlnC_ks_dlnk_tomo_limber_nlnk
    nkc = _dlnC_ks_dlnk_tomo_limber_nkc
    nlc = _dlnC_ks_dlnk_tomo_limber_nlc
    dkc = _dlnC_ks_dlnk_tomo_limber_dkc
    dlc = _dlnC_ks_dlnk_tomo_limber_dlc
    tabc = _dlnC_ks_dlnk_tomo_limber_tabc

    # The refill tier (C lines 1059-1097).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_shear) or
            basics.fdiff2(cache[2], structs.nuisance.random_ia) or
            basics.fdiff2(cache[3], structs.redshift.random_shear) or
            basics.fdiff2(cache[4], structs.Ntable.random)):
        if nkc < nlnk or nlc < nell:
            # Internal coarse grid, in 2D: exact single-node Limber on the
            # (nkc x nlc) coarse nodes, then the tensor-product natural
            # bicubic of spline2d_upsample_uniform fills the unchanged
            # dense table (full strategy note: dC_ss_dlnk_tomo_limber's
            # refill above; the ell axis is smooth, the ln k axis carries
            # the BAO wiggles; structs.c records the default's measured RF
            # error).
            cosmo2D.dC_ks_dlnk_tomo_limber_work(_dlnC_ks_dlnk_tomo_limber_lnkc, nkc, _dlnC_ks_dlnk_tomo_limber_lxc, nlc,
                                                structs.redshift.shear_nbin, 1, tabc)

            # one tensor-product bicubic upsample per stored plane (each
            # call reads and writes only its own plane, so the planes
            # thread freely); an axis left exact passes through
            # (near-)unchanged
            # OpenMP: parallel for over nz, schedule(static) (C line 1080)
            for nz in range(structs.redshift.shear_nbin):
                basics.spline2d_upsample_uniform(tabc[nz], nkc, nlc, dkc, dlc,
                                                 table[nz], nlnk, nell)
        else:
            # exact fill: one single-node Limber evaluation per dense
            # (ln k, ln l) node, no upsampling
            cosmo2D.dC_ks_dlnk_tomo_limber_work(_dlnC_ks_dlnk_tomo_limber_lnkx, nlnk,
                                                _dlnC_ks_dlnk_tomo_limber_lxv, nell,
                                                structs.redshift.shear_nbin, 1, table)
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_shear
        cache[2] = structs.nuisance.random_ia
        cache[3] = structs.redshift.random_shear
        cache[4] = structs.Ntable.random

    # The bin checks (C lines 1098-1100).
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.log_fatal("error in selecting bin number ni = %d", ni); raise SystemExit(1)

    # The bilinear read, 0 outside the table (C lines 1101-1107).
    lnl = math.log(l)
    lnk = math.log(k)
    return (0.0 if (lnk < lim[3] or lnk > lim[4]) else
            0.0 if (lnl < lim[0] or lnl > lim[1]) else
            basics.interpol2d(table[ni],
                              nlnk, lim[3], lim[4], lim[5], lnk,
                              nell, lim[0], lim[1], lim[2], lnl))


# ---------------------------------------------------------------------------
# physical mode cut-off (R = response function): FOURIER SPACE
# find kk such that RF \equiv \int_{-\infty}^{ln(kk)} dlnk |dlnXdlnk| = alpha
# (RF is normalized by its kk -> infty value, so RF runs from 0 to 1;
# alpha = the kept response fraction. The functions below tabulate
# RF(kmax, l) on a kmax grid - the root-find for kk happens downstream.
# See the file preamble.)
# (C lines 1109-1128)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Exact integrals of |v(x)| over one grid interval, v linear inside.
#
# The RF numerators and denominators integrate the absolute log
# response |dlnX/dlnk|, and the tabulated response is piecewise
# linear in ln k (the dln caches store nodes on the uniform
# Ntable.dCX_dlnk grid and interpolate linearly between them). The
# integral of |v| over one interval of width dx is therefore closed
# form:
#
#   v keeps its sign across the interval
#     -> the plain trapezoid: 0.5 (|va| + |vb|) dx
#
#   v crosses zero inside (va vb < 0), at t* = |va|/(|va|+|vb|) dx
#     -> two triangles: 0.5 |va| t* + 0.5 |vb| (dx - t*)
#
# scuts_abs_lin_part integrates only [0, tt] of the interval - the
# cut last piece of a partial integral: v(tt) closes the trapezoid,
# or, when the crossing t* lies before tt, the second triangle is
# cut at tt.
#
# These make the RF integrals exact for the tabulated integrand:
# summing them interval by interval is not a quadrature rule
# approximating the tables - it is the integral of what the tables
# define. A 512-node Gauss-Legendre sweep per kmax would be an
# expensive approximation of a function whose integral has a closed
# form; that is why no quadrature rule appears in the RF workers.
# ---------------------------------------------------------------------------
def scuts_abs_lin_full(va: float, vb: float, dx: float) -> float:
    """The integral of |v| over one interval of width dx, v linear from va to vb: the trapezoid, or two triangles
    when v changes sign.

    Translates: cosmolike/cosmo2D_scuts.c#scuts_abs_lin_full (3ab49b0)

    Parameters:
      va - v at the interval's left node
      vb - v at the interval's right node
      dx - interval width (the uniform ln k spacing)

    Returns:
      the integral of |v| over [0, dx]
    """
    # no sign change on [0, dx]: |v| is the trapezoid over the interval
    # (C lines 1165-1168)
    if va*vb >= 0.0:
        return 0.5*(abs(va) + abs(vb))*dx
    # v crosses zero at ts (similar triangles: |va| : |vb| splits dx),
    # so |v| is two triangles, one on each side of the crossing
    # (C lines 1169-1172)
    ts = abs(va)/(abs(va) + abs(vb))*dx
    return 0.5*abs(va)*ts + 0.5*abs(vb)*(dx - ts)


def scuts_abs_lin_part(va: float, vb: float, dx: float, tt: float) -> float:
    """The integral of |v| over the first part [0, tt] of an interval of width dx, v linear from va to vb; the
    crossing point is that of the whole line.

    Translates: cosmolike/cosmo2D_scuts.c#scuts_abs_lin_part (3ab49b0)

    Parameters:
      va - v at the interval's left node
      vb - v at the interval's right node
      dx - interval width (the uniform ln k spacing)
      tt - integrate |v| over [0, tt], 0 <= tt <= dx

    Returns:
      the integral of |v| over [0, tt]
    """
    # v at the cut point: the same straight line, evaluated at tt
    # (C lines 1182-1183)
    vt = va + (vb - va)*(tt/dx)
    # no sign change on [0, tt]: the trapezoid closed by v(tt)
    # (C lines 1184-1187)
    if va*vt >= 0.0:
        return 0.5*(abs(va) + abs(vt))*tt
    # v changes sign inside [0, tt]. The zero crossing is a property
    # of the line, not of where the integral stops, so the
    # full-interval formula (from va and vb) still locates it, and
    # va*vt < 0 guarantees ts < tt. Two triangles again, the second
    # one cut at tt with height |v(tt)|.
    # (C lines 1188-1194)
    ts = abs(va)/(abs(va) + abs(vb))*dx
    return 0.5*abs(va)*ts + 0.5*abs(vt)*(tt - ts)


# ---------------------------------------------------------------------------
# RF of C_ss over kmax, exact from the tabulated response.
#
# RF(kmax) is the fraction of the total absolute log response below
# kmax,
#
#   RF(kmax) = int_(-inf)^(ln kmax) |dlnX/dlnk| dlnk
#            / int_(-inf)^(+inf)    |dlnX/dlnk| dlnk,
#
# and the response it integrates is the dlnC_ss_dlnk table read at
# fixed l: a table on the uniform Ntable.dCX_dlnk grid in ln k,
# read by bilinear interpolation in (ln k, ln l) - at fixed l that
# read is linear between the ln k nodes - and exactly zero outside
# the grid. The integrand is therefore piecewise linear, and both
# integrals are closed form (see scuts_abs_lin_full/_part above):
# no quadrature rule, no error.
#
# Per (EE/BB, pair, multipole) row:
#
#   sample the response at the grid's own ln k nodes
#     -> cumulative sum of the per-interval |v| integrals
#        (trapezoids, sign-crossing triangles)
#     -> denominator = the full cumulative
#     -> every requested kmax = prefix + the cut last piece,
#        found by one division and a cast (uniform grid, no search)
#
# Vanishing-denominator guard: the BB response is identically zero
# under NLA, so a zero full cumulative writes 0, never 0/0 = NaN.
#
# Cache invalidation:
# none (stateless); each call first builds (or reuses) the cached
# dlnC_ss table with one single-threaded read, and the parallel
# rows then sample it read-only.
# ---------------------------------------------------------------------------
def RF_C_ss_tomo_limber_work(lnkmaxx: np.ndarray, nkmax: int, lx: np.ndarray, nl: int, NSIZE: int,
                             table: np.ndarray) -> None:
    """RF(kmax, l) of every EE and BB pair and multipole: the exact integral of |dlnC_ss/dlnk| below each kmax over
    the full one, from the cached dlnC_ss table sampled at its ln k nodes.

    Translates: cosmolike/cosmo2D_scuts.c#RF_C_ss_tomo_limber_work (3ab49b0)

    Parameters:
      lnkmaxx - ln kmax values (length nkmax), k in (Mpc/h)^-1
      nkmax   - number of ln kmax values
      lx      - multipole values (length nl)
      nl      - number of multipole values
      NSIZE   - number of tomo shear power spectra
      table   - output [2][NSIZE][nkmax][nl]: EE and BB (written in place)

    Returns:
      nothing (table filled for every kmax and multipole)
    """
    # The check (C lines 1251-1254).
    if nkmax <= 0:
        log.log_fatal("nkmax = %d must be positive", nkmax)
        raise SystemExit(1)

    # The grid's own k nodes (C lines 1255-1262).
    nlnk = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_DENSE])
    lnk0 = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MIN])
    dx = ((math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MAX]) - lnk0)
          / (float(nlnk) - 1.0))
    lnk1 = lnk0 + (nlnk - 1)*dx
    kv = basics.malloc1d(nlnk)  # the grid's own k nodes
    for f in range(nlnk):
        kv[f] = math.exp(lnk0 + f*dx)
    # build the cached dlnC table (and the statics it warms) single-threaded
    # (C lines 1264-1265)
    dlnC_ss_dlnk_tomo_limber(1.0, lx[0], redshift_spline.Z1(0), redshift_spline.Z2(0), 1)

    # OpenMP: parallel region (C lines 1266-1312); each thread's prof and cum, one pair here
    prof = basics.malloc1d(nlnk)  # one row's response
    cum = basics.malloc1d(nlnk)   # its running integral
    # OpenMP: for collapse(3) over (ee, nz, i), schedule(static) (C line 1270)
    for ee in range(2):  # 0 = EE, 1 = BB output row
        for nz in range(NSIZE):
            for i in range(nl):
                # The row's response at the k nodes (C lines 1273-1280).
                Z1NZ = redshift_spline.Z1(nz)
                Z2NZ = redshift_spline.Z2(nz)
                l = lx[i]
                EEflag = 1 if (0 == ee) else 0
                for f in range(nlnk):
                    prof[f] = dlnC_ss_dlnk_tomo_limber(kv[f], l, Z1NZ, Z2NZ, EEflag)
                # Its running integral (C lines 1281-1285).
                cum[0] = 0.0
                for f in range(1, nlnk):
                    cum[f] = cum[f-1] + scuts_abs_lin_full(prof[f-1], prof[f], dx)
                dden = cum[nlnk-1]
                # RF at every kmax (C lines 1286-1305).
                for m in range(nkmax):
                    L = lnkmaxx[m]
                    if L <= lnk0:
                        num = 0.0
                    elif L >= lnk1:
                        num = dden
                    else:
                        r = (L - lnk0)/dx
                        j = int(r)  # interval's left node (uniform grid)
                        if j > nlnk - 2:  # 1-ulp division overshoot near lnk1
                            j = nlnk - 2
                        num = (cum[j] +
                               scuts_abs_lin_part(prof[j], prof[j+1], dx, (r - j)*dx))
                    table[ee][nz][m][i] = (num/dden if (abs(dden) > 1e-300) else
                                           0.0)
    # free(prof), free(cum): nothing in Python (C lines 1310-1311)
    prof = None
    cum = None
    # end of the parallel region
    # free(kv): nothing in Python (C line 1313)
    kv = None


# ---------------------------------------------------------------------------
# RF of C_ks over kmax, exact from the tabulated response.
#
# RF(kmax) is the fraction of the total absolute log response below
# kmax,
#
#   RF(kmax) = int_(-inf)^(ln kmax) |dlnX/dlnk| dlnk
#            / int_(-inf)^(+inf)    |dlnX/dlnk| dlnk,
#
# and the response it integrates is the dlnC_ks_dlnk table read at
# fixed l: a table on the uniform Ntable.dCX_dlnk grid in ln k,
# read by bilinear interpolation in (ln k, ln l) - at fixed l that
# read is linear between the ln k nodes - and exactly zero outside
# the grid. The integrand is therefore piecewise linear, and both
# integrals are closed form (see scuts_abs_lin_full/_part above):
# no quadrature rule, no error.
#
# Per (source bin, multipole) row:
#
#   sample the response at the grid's own ln k nodes
#     -> cumulative sum of the per-interval |v| integrals
#        (trapezoids, sign-crossing triangles)
#     -> denominator = the full cumulative
#     -> every requested kmax = prefix + the cut last piece,
#        found by one division and a cast (uniform grid, no search)
#
# Vanishing-denominator guard kept for symmetry with RF_C_ss: a zero
# full cumulative writes 0, never 0/0 = NaN.
#
# Cache invalidation:
# none (stateless); each call first builds (or reuses) the cached
# dlnC_ks table with one single-threaded read, and the parallel
# rows then sample it read-only.
# ---------------------------------------------------------------------------
def RF_C_ks_tomo_limber_work(lnkmaxx: np.ndarray, nkmax: int, lx: np.ndarray, nl: int, NSIZE: int,
                             table: np.ndarray) -> None:
    """RF(kmax, l) of CMB lensing x shear for every source bin and multipole, from the cached dlnC_ks table sampled
    at its ln k nodes.

    Translates: cosmolike/cosmo2D_scuts.c#RF_C_ks_tomo_limber_work (3ab49b0)

    Parameters:
      lnkmaxx - ln kmax values (length nkmax), k in (Mpc/h)^-1
      nkmax   - number of ln kmax values
      lx      - multipole values (length nl)
      nl      - number of multipole values
      NSIZE   - number of source tomographic bins (= shear_nbin)
      table   - output [NSIZE][nkmax][nl] (written in place)

    Returns:
      nothing (table filled for every kmax and multipole)
    """
    # The check (C lines 1374-1377).
    if nkmax <= 0:
        log.log_fatal("nkmax = %d must be positive", nkmax)
        raise SystemExit(1)

    # The grid's own k nodes (C lines 1378-1385).
    nlnk = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_DENSE])
    lnk0 = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MIN])
    dx = ((math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MAX]) - lnk0)
          / (float(nlnk) - 1.0))
    lnk1 = lnk0 + (nlnk - 1)*dx
    kv = basics.malloc1d(nlnk)  # the grid's own k nodes
    for f in range(nlnk):
        kv[f] = math.exp(lnk0 + f*dx)
    # build the cached dlnC_ks table single-threaded before the
    # parallel region below reads it
    # (C lines 1386-1389)
    dlnC_ks_dlnk_tomo_limber(1.0, lx[0], 0)

    # OpenMP: parallel region (C lines 1390-1430); each thread's prof and cum, one pair here
    prof = basics.malloc1d(nlnk)  # one row's response
    cum = basics.malloc1d(nlnk)   # its running integral
    # OpenMP: for collapse(2) over (nz, i), schedule(static) (C line 1394)
    for nz in range(NSIZE):
        for i in range(nl):
            # The row's response at the k nodes (C lines 1397-1400).
            l = lx[i]
            for f in range(nlnk):
                prof[f] = dlnC_ks_dlnk_tomo_limber(kv[f], l, nz)
            # Its running integral (C lines 1401-1405).
            cum[0] = 0.0
            for f in range(1, nlnk):
                cum[f] = cum[f-1] + scuts_abs_lin_full(prof[f-1], prof[f], dx)
            dden = cum[nlnk-1]
            # RF at every kmax (C lines 1406-1425).
            for m in range(nkmax):
                L = lnkmaxx[m]
                if L <= lnk0:
                    num = 0.0
                elif L >= lnk1:
                    num = dden
                else:
                    r = (L - lnk0)/dx
                    j = int(r)  # interval's left node (uniform grid)
                    if j > nlnk - 2:  # 1-ulp division overshoot near lnk1
                        j = nlnk - 2
                    num = (cum[j] +
                           scuts_abs_lin_part(prof[j], prof[j+1], dx, (r - j)*dx))
                table[nz][m][i] = num/dden if (abs(dden) > 1e-300) else 0.0
    # free(prof), free(cum): nothing in Python (C lines 1428-1429)
    prof = None
    cum = None
    # end of the parallel region
    # free(kv): nothing in Python (C line 1431)
    kv = None


# ---------------------------------------------------------------------------
# DERIVATIVE: dlnX/dlnk: REAL SPACE (C lines 1434-1446)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# dlnxi_pm/dlnk at one wavenumber, for every tomographic pair and angular
# bin (2011.06469 eq 17):
#
#   dxi_pm/dlnk(theta)  = sum_l Glpm(theta, l) * (dC_EE +- dC_BB)(k, l)
#   dlnxi_pm/dlnk       = (dxi_pm/dlnk) / xi_pm(theta)
#
# Pipeline (the same design as the C_ell -> xi_pm real-space pipeline):
#   1. read dC_ss/dlnk at this k on the cached dC table's own multipole
#      log-grid — an exact-node read in ln l, so only the ln k direction
#      is interpolated;
#   2. gather those rows onto every integer multipole with the vectorized
#      linear interpolation of limber_fill_interp;
#   3. Legendre-sum against the bin-averaged Glpm kernels (hoisted
#      restrict pointers and a SIMD reduction, as in xi_pm_tomo);
#   4. normalize by xi_pm(theta).
# Steps 1 and 2 combined equal one bilinear (ln k, ln l) read of the
# 2D table at each integer multipole — same knots, same weights — so
# splitting the read loses no accuracy and no per-multipole cache is
# needed.
#
# Static state, rebuilt when Ntable or the tomography change:
#   Glpm[2][Ntheta][LMAX] - bin-averaged Legendre kernels (Gl+ and Gl-)
#   ln_ell[LMAX]          - log(l) at every integer multipole
#   dCgrid[2][NSIZE][N_ell], cx[2][NSIZE][LMAX] - work arrays the
#                           pipeline overwrites on every call
#
# Cache invalidation:
# Ntable.random (or a tomography-size change)
# rebuilds the static state above. No cosmology key is needed: the
# cosmology enters only through the cached dC and xi tables read on
# every call.
# ---------------------------------------------------------------------------

# Static locals of dlnxi_dlnk_pm_tomo_nointerp (C lines 1495-1500).
_dlnxi_dlnk_pm_tomo_nointerp_Glpm = None    # Glpm[0] = Gl+, Glpm[1] = Gl-
_dlnxi_dlnk_pm_tomo_nointerp_ln_ell = None
_dlnxi_dlnk_pm_tomo_nointerp_dCgrid = None  # dC at one k on the table's ell grid
_dlnxi_dlnk_pm_tomo_nointerp_cx = None      # dC at one k at every integer multipole
_dlnxi_dlnk_pm_tomo_nointerp_NSIZE_alloc = 0
_dlnxi_dlnk_pm_tomo_nointerp_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)


def dlnxi_dlnk_pm_tomo_nointerp(k: float) -> np.ndarray:
    """dlnxi_pm/dlnk at one k for every tomographic pair and angular bin: the dC_ss/dlnk table's two k-rows blended
    at k, interpolated onto every integer multipole, summed against the bin-averaged kernels of xi_pm_tomo, and
    divided by xi_pm; zeros for k outside the open table range.

    Translates: cosmolike/cosmo2D_scuts.c#dlnxi_dlnk_pm_tomo_nointerp (3ab49b0)

    Parameters:
      k - wavenumber in (Mpc/h)^-1

    Returns:
      newly allocated [2][NSIZE*Ntheta] array of dlnxi_pm/dlnk values
      (caller frees), one row per xi component ([0] = xi+, [1] = xi-), each row flattened as
      nz*Ntheta + i over (tomo pair nz, angular bin i) with
      NSIZE = tomo.shear_Npowerspectra; all zeros when k is outside the
      open interval (Ntable.dCX_dlnk_k[RANGE_MIN], Ntable.dCX_dlnk_k[RANGE_MAX])
    """
    global _dlnxi_dlnk_pm_tomo_nointerp_Glpm, _dlnxi_dlnk_pm_tomo_nointerp_ln_ell
    global _dlnxi_dlnk_pm_tomo_nointerp_dCgrid, _dlnxi_dlnk_pm_tomo_nointerp_cx
    global _dlnxi_dlnk_pm_tomo_nointerp_NSIZE_alloc
    cache = _dlnxi_dlnk_pm_tomo_nointerp_cache

    # the kernel formulas below divide by l (and the l < lmin rows are
    # zeroed): the monopole is excluded, so the sums start at lmin = 1
    # (C lines 1501-1507)
    lmin = 1
    if 0 == structs.Ntable.Ntheta:
        log.log_fatal("Ntable.Ntheta not initialized"); raise SystemExit(1)
    NSIZE = structs.tomo.shear_Npowerspectra

    # The static state, rebuilt on Ntable.random or a new number of pairs (C lines 1508-1598).
    if (None is _dlnxi_dlnk_pm_tomo_nointerp_Glpm or NSIZE != _dlnxi_dlnk_pm_tomo_nointerp_NSIZE_alloc or
            basics.fdiff2(cache[4], structs.Ntable.random)):
        # The kernels' storage and the Legendre polynomials at the bin edges (C lines 1510-1524).
        if _dlnxi_dlnk_pm_tomo_nointerp_Glpm is not None: _dlnxi_dlnk_pm_tomo_nointerp_Glpm = None  # free(Glpm)
        _dlnxi_dlnk_pm_tomo_nointerp_Glpm = basics.malloc3d(2, structs.Ntable.Ntheta, structs.Ntable.LMAX)
        Glpm = _dlnxi_dlnk_pm_tomo_nointerp_Glpm

        P = basics.malloc3d(4, structs.Ntable.Ntheta, structs.Ntable.LMAX + 1)
        Pmin = P[0]; Pmax = P[1]
        dPmin = P[2]; dPmax = P[3]

        xmin = np.empty(structs.Ntable.Ntheta)  # double xmin[Ntable.Ntheta]
        xmax = np.empty(structs.Ntable.Ntheta)  # double xmax[Ntable.Ntheta]
        for i in range(structs.Ntable.Ntheta):
            # Cocoa: dont thread (init of static variables inside set_bin_average)
            r = basics.set_bin_average(i, 0)
            xmin[i] = r.xmin
            xmax[i] = r.xmax
        # OpenMP: parallel for collapse(2) over (i, l), schedule(static) (C line 1525)
        if accel.USE_NUMBA:  # the same values, copied from set_bin_average's table (built by the calls above)
            basics._set_bin_average_rows(structs.Ntable.Ntheta, structs.Ntable.LMAX, Pmin, Pmax, dPmin, dPmax)
        else:
            for i in range(structs.Ntable.Ntheta):
                for l in range(structs.Ntable.LMAX + 1):
                    r = basics.set_bin_average(i, l)
                    Pmin[i][l] = r.Pmin
                    Pmax[i][l] = r.Pmax
                    dPmin[i][l] = r.dPmin
                    dPmax[i][l] = r.dPmax
        # The rows below lmin (C lines 1535-1540).
        for i in range(structs.Ntable.Ntheta):
            for l in range(lmin):
                Glpm[0][i][l] = 0.0
                Glpm[1][i][l] = 0.0
        # Exact analytic bin averages of the spin-2 Legendre kernels for
        # xi_+ (Glpm[0]) and xi_- (Glpm[1]): the point kernels of the sums
        #
        #   xi_+/-(theta) = sum_l Gl_+/-(theta, l) (C_EE +/- C_BB)
        #
        # integrated in x = cos(theta) over the angular bin and divided by
        # the bin width - hence the trailing /(xmin - xmax), with
        # xmin = cos(theta) at the bin's lower angular edge and xmax at
        # the upper (cosine reverses the order, so xmin > xmax). Every
        # term reduces, via Legendre recurrences, to P_l and dP_l at the
        # two edges - the Pmin/Pmax/dPmin/dPmax arrays above. The two
        # formulas differ only in the sign of their last two terms (the
        # d^l_{2,+2} vs d^l_{2,-2} parts of the spin-2 kernel). Identical
        # to the kernels xi_pm_tomo sums against - see the derivation
        # block inside xi_pm_tomo (cosmo2D.c).
        # OpenMP: parallel for collapse(2) over (i, l), schedule(static) (C lines 1556-1579)
        if accel.USE_NUMBA:  # xi_pm_tomo's Numba kernel of the same loop (cosmo2D.py, the same expressions)
            cosmo2D._xi_pm_tomo_kernels_nb(structs.Ntable.Ntheta, lmin, structs.Ntable.LMAX, xmin, xmax, Pmin, Pmax,
                                           dPmin, dPmax, Glpm[0], Glpm[1])
        else:
            for i in range(structs.Ntable.Ntheta):
                for l in range(lmin, structs.Ntable.LMAX):
                    Glpm[0][i][l] = (2.*l+1)/(2.*math.pi*l*l*(l+1)*(l+1))*(
                        -l*(l-1.)/2*(l+2./(2*l+1)) * (Pmin[i][l-1]-Pmax[i][l-1])
                        - l*(l-1.)*(2.-l)/2 * (xmin[i]*Pmin[i][l]-xmax[i]*Pmax[i][l])
                        + l*(l-1.)/(2.*l+1) * (Pmin[i][l+1]-Pmax[i][l+1])
                        + (4-l)*(dPmin[i][l]-dPmax[i][l])
                        + (l+2)*(xmin[i]*dPmin[i][l-1] - xmax[i]*dPmax[i][l-1] - Pmin[i][l-1] + Pmax[i][l-1])
                        + 2*(l-1)*(xmin[i]*dPmin[i][l] - xmax[i]*dPmax[i][l] - Pmin[i][l] + Pmax[i][l])
                        - 2*(l+2)*(dPmin[i][l-1]-dPmax[i][l-1])
                    )/(xmin[i]-xmax[i])

                    Glpm[1][i][l] = (2.*l+1)/(2.*math.pi*l*l*(l+1)*(l+1))*(
                        -l*(l-1.)/2*(l+2./(2*l+1)) * (Pmin[i][l-1]-Pmax[i][l-1])
                        - l*(l-1.)*(2.-l)/2 * (xmin[i]*Pmin[i][l]-xmax[i]*Pmax[i][l])
                        + l*(l-1.)/(2.*l+1) * (Pmin[i][l+1]-Pmax[i][l+1])
                        + (4-l)*(dPmin[i][l]-dPmax[i][l])
                        + (l+2)*(xmin[i]*dPmin[i][l-1] - xmax[i]*dPmax[i][l-1] - Pmin[i][l-1] + Pmax[i][l-1])
                        - 2*(l-1)*(xmin[i]*dPmin[i][l] - xmax[i]*dPmax[i][l] - Pmin[i][l] + Pmax[i][l])
                        + 2*(l+2)*(dPmin[i][l-1]-dPmax[i][l-1])
                    )/(xmin[i]-xmax[i])
        # free(P): nothing in Python (C line 1580)
        P = None

        # ln l at every integer multipole (C lines 1582-1587).
        if _dlnxi_dlnk_pm_tomo_nointerp_ln_ell is not None: _dlnxi_dlnk_pm_tomo_nointerp_ln_ell = None  # free(ln_ell)
        _dlnxi_dlnk_pm_tomo_nointerp_ln_ell = basics.malloc1d(structs.Ntable.LMAX)
        ln_ell = _dlnxi_dlnk_pm_tomo_nointerp_ln_ell
        ln_ell[0] = 0.0  # unused (the sums start at lmin = 1)
        for l in range(1, structs.Ntable.LMAX):
            ln_ell[l] = math.log(float(l))
        # per-call work arrays whose sizes only change with Ntable or the
        # tomography: allocated once here, overwritten on every call
        # (C lines 1588-1597)
        if _dlnxi_dlnk_pm_tomo_nointerp_dCgrid is not None: _dlnxi_dlnk_pm_tomo_nointerp_dCgrid = None  # free(dCgrid)
        _dlnxi_dlnk_pm_tomo_nointerp_dCgrid = basics.malloc3d(2, NSIZE, structs.Ntable.N_ell[structs.NODES_DENSE])
        basics.zero3d(_dlnxi_dlnk_pm_tomo_nointerp_dCgrid, 2, NSIZE, structs.Ntable.N_ell[structs.NODES_DENSE])
        if _dlnxi_dlnk_pm_tomo_nointerp_cx is not None: _dlnxi_dlnk_pm_tomo_nointerp_cx = None  # free(cx)
        _dlnxi_dlnk_pm_tomo_nointerp_cx = basics.malloc3d(2, NSIZE, structs.Ntable.LMAX)
        basics.zero3d(_dlnxi_dlnk_pm_tomo_nointerp_cx, 2, NSIZE, structs.Ntable.LMAX)
        _dlnxi_dlnk_pm_tomo_nointerp_NSIZE_alloc = NSIZE
        cache[4] = structs.Ntable.random
    Glpm = _dlnxi_dlnk_pm_tomo_nointerp_Glpm
    ln_ell = _dlnxi_dlnk_pm_tomo_nointerp_ln_ell
    dCgrid = _dlnxi_dlnk_pm_tomo_nointerp_dCgrid
    cx = _dlnxi_dlnk_pm_tomo_nointerp_cx

    # The result, zeroed (C lines 1599-1608).
    ans = basics.malloc2d(2, NSIZE*structs.Ntable.Ntheta)
    # OpenMP: parallel for collapse(3) over (p, nz, i), schedule(static) (C line 1600)
    for p in range(2):
        for nz in range(NSIZE):
            for i in range(structs.Ntable.Ntheta):
                q = nz * structs.Ntable.Ntheta + i
                ans[p][q] = 0.0

    # Inside the open k range of the table (C lines 1609-1679).
    lnk = math.log(k)
    if (lnk > math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MIN]) and
            lnk < math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MAX])):
        # build (or reuse) the cached dC table single-threaded before the
        # parallel loops below read it
        # (C lines 1611-1614)
        dC_ss_dlnk_tomo_limber(k, float(structs.limits.LMIN_tab),
                               redshift_spline.Z1(0), redshift_spline.Z2(0), 1)
        # dC_ss/dlnk at this k on the dC table's own multipole log-grid.
        # la/ldx must reproduce the dC table's ln l grid (lim[0], lim[2])
        # exactly: the exact-node read here, and limber_fill_interp's
        # inverse map below, rely on the two grids being the same
        # (C lines 1615-1621)
        nell = int(structs.Ntable.N_ell[structs.NODES_DENSE])
        la = 0.0  # ln(l = 1): the dC table's multipole grid start
        ldx = (math.log(structs.Ntable.LMAX + 1.) - la)/(float(nell) - 1.)
        # At fixed k the bilinear table read at an exact ell node is one
        # fixed-weight blend of the two bracketing k-rows - the same
        # weight tk for every (pair, ell) entry - so read the rows
        # through the dCss_ struct instead of one scalar lookup per
        # entry (cache-key checks, bin mapping, bilinear read, nell x
        # pairs times per k)
        # (C lines 1622-1633)
        rk = (math.log(k) - dCss_.lim[3])/dCss_.lim[5]
        fk = int(rk)
        if fk > dCss_.nlnk - 2:  # 1-ulp division overshoot near kmax
            fk = dCss_.nlnk - 2
        tk = rk - fk
        # SIMDe-vectorized fixed-weight blend (limber_krow_blend, the
        # limber_fill_interp companion), both planes per pair at once
        # OpenMP: parallel for over nz, schedule(static) (C lines 1636-1643)
        for nz in range(NSIZE):
            r0 = [dCss_.tab[0][nz][fk], dCss_.tab[1][nz][fk]]
            r1 = [dCss_.tab[0][nz][fk+1],
                  dCss_.tab[1][nz][fk+1]]
            out2 = [dCgrid[0][nz], dCgrid[1][nz]]
            limber_krow_blend(2, r0, r1, out2, tk, nell)
        # gather onto every integer multipole (vectorized linear interpolation)
        # OpenMP: parallel for over nz, schedule(static) (C lines 1644-1651)
        for nz in range(NSIZE):
            tab2 = [dCgrid[0][nz], dCgrid[1][nz]]
            out2 = [cx[0][nz], cx[1][nz]]
            cosmo2D.limber_fill_interp(2, tab2, out2, lmin, structs.Ntable.LMAX, ln_ell,
                                       la, 1.0/ldx, nell)
        # the grouped xi+- sums of xi_pm_tomo (cosmo2D.c): same sums, 2 pairs
        # x 4 theta bins per pass over l instead of one (pair, theta) per pass
        # (C lines 1652-1655)
        cosmo2D.legendre_sums_xipm(NSIZE, structs.Ntable.Ntheta, lmin, structs.Ntable.LMAX,
                                   Glpm[0], Glpm[1], cx[0], cx[1], ans[0], ans[1])
        # warm xi_pm_tomo's cached tables single-threaded (one call builds
        # both xi+ and xi-); the parallel loop below then only reads them
        # (C lines 1656-1658)
        cosmo2D.xi_pm_tomo(0, 0, redshift_spline.Z1(0), redshift_spline.Z2(0), 1)
        # OpenMP: parallel for collapse(3) over (p, nz, i), schedule(static) (C lines 1659-1678)
        for p in range(2):
            for nz in range(NSIZE):
                for i in range(structs.Ntable.Ntheta):
                    q = nz * structs.Ntable.Ntheta + i
                    # ans rows are p = 0 -> xi+, p = 1 -> xi-, while xi_pm_tomo
                    # takes 1 = xi+, 0 = xi-: hence the 1 - p index flip (its
                    # last argument is the limber flag, 1 = Limber). Double
                    # guard, as in the dlnC fill (cosmo2D.c): a ~0 derivative
                    # stays 0 without reading xi, and a ~0 xi denominator maps
                    # to 0, so the ratio never blows up where the signal
                    # vanishes
                    dxipmdlnk = ans[p][q]
                    if abs(ans[p][q]) > 1.e-50:
                        xipm = cosmo2D.xi_pm_tomo(1 - p, i, redshift_spline.Z1(nz), redshift_spline.Z2(nz), 1)
                        ans[p][q] = dxipmdlnk/xipm if (abs(xipm) > 1.e-50) else 0.0
    return ans


# ---------------------------------------------------------------------------
# Cached dlnxi_pm/dlnk: interpolates in ln k a table of
# dlnxi_dlnk_pm_tomo_nointerp results (see that header for the quantity
# and the pipeline). This is what the RF_xi integrals read.
#
# The tabulated quantity (2011.06469 eq 17) is
#
#   dxi_pm/dlnk(theta) = sum_l Glpm(theta, l) * (dC_EE +- dC_BB)(k, l)
#   dlnxi_pm/dlnk      = (dxi_pm/dlnk) / xi_pm(theta),
#
# with each dC read from the cached dC_ss_dlnk_tomo_limber table (one
# Limber node per (k, l), amplitude ell_prefactor/fK) and Glpm the
# bin-averaged Legendre kernels of xi_pm_tomo.
#
# Table design: [2][shear_Npowerspectra*Ntheta][nlnk], one row per
# (xi component, tomo pair x angular bin), with nlnk =
# Ntable.dCX_dlnk_nlnk[NODES_DENSE] log-spaced k in
# [Ntable.dCX_dlnk_k[RANGE_MIN], Ntable.dCX_dlnk_k[RANGE_MAX]]; lookups
# interpolate linearly in ln k and a k outside the grid returns 0.
# Each nointerp call returns every pair and angular bin at one k. With
# the coarse ln k grid active (Ntable.dCX_dlnk_nlnk[NODES_COARSE], on
# by default) the fill calls it once per coarse node and a natural
# cubic spline in ln k upsamples every row onto the dense nodes;
# otherwise it calls it once per dense node. The two end nodes lie on
# the edges of the nointerp's open k interval, where it returns zeros.
#
# Cache invalidation:
# recomputes when any of these change:
#   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
#   redshift.random_shear, Ntable.random
# (allocation and grid limits rebuild on Ntable.random alone).
# ---------------------------------------------------------------------------

# Static locals of dlnxi_dlnk_pm_tomo (C lines 1737-1747).
_dlnxi_dlnk_pm_tomo_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_dlnxi_dlnk_pm_tomo_table = None
# lim = ln k grid: [0..2] = (min, max, step); [3..5] unused here
_dlnxi_dlnk_pm_tomo_lim = np.zeros(6)
_dlnxi_dlnk_pm_tomo_nlnk = 0
_dlnxi_dlnk_pm_tomo_nkc = 0     # used coarse ln k count (= nlnk when exact)
_dlnxi_dlnk_pm_tomo_dkc = 0.    # coarse grid spacing in ln k
_dlnxi_dlnk_pm_tomo_qidx = None  # fine node -> coarse interval (uniform
_dlnxi_dlnk_pm_tomo_qdel = None  #   grids: precomputed, no search)
_dlnxi_dlnk_pm_tomo_tabc = None  # coarse dlnxi values
_dlnxi_dlnk_pm_tomo_cspl = None  # natural-cubic-spline c coefficients


def dlnxi_dlnk_pm_tomo(k: float, pm: int, nt: int, ni: int, nj: int) -> float:
    """The cached dlnxi_pm/dlnk of the pair (ni, nj) in angular bin nt at k, read linearly in ln k from a table of
    dlnxi_dlnk_pm_tomo_nointerp results (coarse nodes spline-upsampled when the coarse grid is on).

    Translates: cosmolike/cosmo2D_scuts.c#dlnxi_dlnk_pm_tomo (3ab49b0)

    Parameters:
      k  - wavenumber in (Mpc/h)^-1
      pm - 1 = xi_+, 0 = xi_-
      nt - angular bin index (0..Ntheta-1)
      ni - first source redshift bin
      nj - second source redshift bin

    Returns:
      dlnxi_pm/dlnk at k for (theta_nt, ni, nj); 0 outside the grid
    """
    global _dlnxi_dlnk_pm_tomo_table, _dlnxi_dlnk_pm_tomo_nlnk, _dlnxi_dlnk_pm_tomo_nkc, _dlnxi_dlnk_pm_tomo_dkc
    global _dlnxi_dlnk_pm_tomo_qidx, _dlnxi_dlnk_pm_tomo_qdel, _dlnxi_dlnk_pm_tomo_tabc, _dlnxi_dlnk_pm_tomo_cspl
    cache = _dlnxi_dlnk_pm_tomo_cache
    lim = _dlnxi_dlnk_pm_tomo_lim
    NSIZE = structs.tomo.shear_Npowerspectra

    # The allocation tier, keyed on Ntable.random alone (C lines 1749-1755).
    # `cosmolike/cosmo2D_scuts.c`, suspected bug 1: the table is sized by tomo.shear_Npowerspectra but reallocated only
    # when Ntable.random changes.
    if None is _dlnxi_dlnk_pm_tomo_table or basics.fdiff2(cache[4], structs.Ntable.random):
        _dlnxi_dlnk_pm_tomo_nlnk = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_DENSE])
        nlnk = _dlnxi_dlnk_pm_tomo_nlnk
        lim[0] = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MIN])
        lim[1] = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MAX])
        lim[2] = (lim[1] - lim[0]) / (float(nlnk) - 1.)
        if _dlnxi_dlnk_pm_tomo_table is not None: _dlnxi_dlnk_pm_tomo_table = None  # free(table)
        _dlnxi_dlnk_pm_tomo_table = basics.malloc3d(2, NSIZE*structs.Ntable.Ntheta, nlnk)

        # Coarse-grid workspace: allocations live here, in the Ntable
        # rebuild block; the per-cosmology refill only fills. Unlike the
        # dC tables (whose nodes are cheap), every ln k node of this
        # cache costs one full nointerp build - the expensive-node case
        # the coarse-exact + cubic-upsample pattern exists for. The same
        # scale-cut k knob gates both grids
        # (Ntable.dCX_dlnk_nlnk[NODES_COARSE]; 0 or out of range = exact;
        # > 3 because a natural cubic spline needs 4 nodes).
        # (C lines 1757-1790)
        if _dlnxi_dlnk_pm_tomo_qidx is not None: _dlnxi_dlnk_pm_tomo_qidx = None  # free(qidx); qidx = NULL
        if _dlnxi_dlnk_pm_tomo_qdel is not None: _dlnxi_dlnk_pm_tomo_qdel = None  # free(qdel); qdel = NULL
        if _dlnxi_dlnk_pm_tomo_tabc is not None: _dlnxi_dlnk_pm_tomo_tabc = None  # free(tabc); tabc = NULL
        if _dlnxi_dlnk_pm_tomo_cspl is not None: _dlnxi_dlnk_pm_tomo_cspl = None  # free(cspl); cspl = NULL
        nk_int = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_COARSE])
        _dlnxi_dlnk_pm_tomo_nkc = nk_int if (nk_int > 3 and nk_int < nlnk) else nlnk
        nkc = _dlnxi_dlnk_pm_tomo_nkc
        _dlnxi_dlnk_pm_tomo_dkc = (lim[1] - lim[0]) / (float(nkc) - 1.0)
        dkc = _dlnxi_dlnk_pm_tomo_dkc
        if nkc < nlnk:
            _dlnxi_dlnk_pm_tomo_qidx = np.empty(nlnk, dtype=np.int32)  # malloc(sizeof(int)*nlnk)
            _dlnxi_dlnk_pm_tomo_qdel = basics.malloc1d(nlnk)
            for f in range(nlnk):
                # fine node f -> its coarse interval and offset: both grids
                # are uniform in ln k with shared endpoints, so the map is
                # arithmetic and a cast, clamped onto the last interval
                # against a 1-ulp division overshoot near the top endpoint
                r = float(f) * lim[2] / dkc
                j = int(r)
                if j > nkc - 2:
                    j = nkc - 2
                _dlnxi_dlnk_pm_tomo_qidx[f] = j
                _dlnxi_dlnk_pm_tomo_qdel[f] = (r - j) * dkc
            _dlnxi_dlnk_pm_tomo_tabc = basics.malloc3d(2, NSIZE*structs.Ntable.Ntheta, nkc)
            _dlnxi_dlnk_pm_tomo_cspl = basics.malloc3d(2, NSIZE*structs.Ntable.Ntheta, nkc)

    table = _dlnxi_dlnk_pm_tomo_table
    nlnk = _dlnxi_dlnk_pm_tomo_nlnk
    nkc = _dlnxi_dlnk_pm_tomo_nkc
    dkc = _dlnxi_dlnk_pm_tomo_dkc
    qidx = _dlnxi_dlnk_pm_tomo_qidx
    qdel = _dlnxi_dlnk_pm_tomo_qdel
    tabc = _dlnxi_dlnk_pm_tomo_tabc
    cspl = _dlnxi_dlnk_pm_tomo_cspl

    # The refill tier (C lines 1792-1879).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_shear) or
            basics.fdiff2(cache[2], structs.nuisance.random_ia) or
            basics.fdiff2(cache[3], structs.redshift.random_shear) or
            basics.fdiff2(cache[4], structs.Ntable.random)):
        if nkc < nlnk:
            # exact nointerp builds on the coarse ln k nodes only - the
            # expensive part - then the house natural cubic spline
            # upsamples every (xi_+/-, pair, angular bin) row onto the
            # unchanged dense ln k grid (spline_coeffs_uniform + Horner at
            # the offsets precomputed in the rebuild block above)
            #
            # the f loop stays serial: every nointerp call runs its own
            # OpenMP-parallel fills inside, so threading it here would
            # only nest parallel regions
            # (C lines 1798-1819)
            for f in range(nkc):
                tmp = dlnxi_dlnk_pm_tomo_nointerp(math.exp(lim[0] + f*dkc))
                for p in range(2):
                    for nz in range(NSIZE):
                        for i in range(structs.Ntable.Ntheta):
                            q = nz * structs.Ntable.Ntheta + i
                            tabc[p][q][f] = tmp[p][q]
                # free(tmp): nothing in Python
                tmp = None
            nrows = NSIZE*structs.Ntable.Ntheta
            # OpenMP: parallel for collapse(2) over (p, q), schedule(static) (C lines 1820-1826)
            for p in range(2):
                for q in range(nrows):
                    basics.spline_coeffs_uniform(tabc[p][q], nkc, dkc, cspl[p][q])
            # Evaluate each row's spline at every fine ln k node, in
            # Horner form. On coarse interval [j, j+1] the cubic is
            #
            #   S(x_j + u) = y_j + b u + c_j u^2 + d u^3,
            #
            # with c_j = S''(x_j)/2 from spline_coeffs_uniform, and two
            # conditions fix the remaining coefficients:
            #
            #   S(x_{j+1}) = y_{j+1} (hit the right node)  -> b
            #   S'' linear from 2 c_j to 2 c_{j+1}         -> d
            #
            # - the same evaluation spline2d_upsample_uniform uses
            # (basics.c). qidx/qdel hold each fine node's coarse interval
            # j and offset u, precomputed once in the rebuild block.
            # OpenMP: parallel for collapse(3) over (p, q, f), schedule(static) (C lines 1827-1856)
            for p in range(2):
                for q in range(nrows):
                    for f in range(nlnk):
                        y = tabc[p][q]
                        cc = cspl[p][q]
                        j = int(qidx[f])
                        b = ((y[j+1] - y[j])/dkc
                             - dkc*(cc[j+1] + 2.0*cc[j])/3.0)
                        d = (cc[j+1] - cc[j])/(3.0*dkc)
                        table[p][q][f] = (
                            y[j] + qdel[f]*(b + qdel[f]*(cc[j] + qdel[f]*d)))
        else:
            # exact build: one nointerp call per dense ln k node (the f
            # loop stays serial - each call parallelizes internally - and
            # each call returns every row at that node)
            # (C lines 1858-1872)
            for f in range(nlnk):
                tmp = dlnxi_dlnk_pm_tomo_nointerp(math.exp(lim[0] + f*lim[2]))
                for p in range(2):
                    for nz in range(NSIZE):
                        for i in range(structs.Ntable.Ntheta):
                            q = nz * structs.Ntable.Ntheta + i
                            table[p][q][f] = tmp[p][q]
                # free(tmp): nothing in Python
                tmp = None
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_shear
        cache[2] = structs.nuisance.random_ia
        cache[3] = structs.redshift.random_shear
        cache[4] = structs.Ntable.random

    # The bin checks (C lines 1880-1891).
    if nt < 0 or nt > structs.Ntable.Ntheta - 1:
        log.log_fatal("error in selecting bin number nt = %d", nt); raise SystemExit(1)
    if (ni < 0 or ni > structs.redshift.shear_nbin - 1 or
            nj < 0 or nj > structs.redshift.shear_nbin - 1):
        log.log_fatal("error in selecting bin number (ni,nj) = [%d,%d]", ni, nj); raise SystemExit(1)
    ntomo = redshift_spline.N_shear(ni, nj)
    q = ntomo*structs.Ntable.Ntheta + nt
    if q < 0 or q > NSIZE*structs.Ntable.Ntheta - 1:
        log.log_fatal("internal logic error in selecting bin number"); raise SystemExit(1)

    # The linear read in ln k, 0 outside the grid (C lines 1892-1894).
    lnk = math.log(k)
    return (0.0 if (lnk < lim[0] or lnk > lim[1]) else
            basics.interpol1d(table[0][q] if (pm > 0) else table[1][q], nlnk, lim[0], lim[1], lim[2], lnk))


# ---------------------------------------------------------------------------
# dlnw_ks/dlnk at one wavenumber, for every source bin and angular bin
# (2011.06469 eq 17):
#
#   dw_ks/dlnk(theta) = sum_l Pl(theta, l) * cmbf(l) * dC_ks(k, l)
#   dlnw_ks/dlnk      = (dw_ks/dlnk) / w_ks(theta)
#
# Pipeline (the same design as dlnxi_dlnk_pm_tomo_nointerp, with the
# w_ks projection in place of xi_pm's):
#   1. read dC_ks/dlnk at this k on the cached dC table's own multipole
#      log-grid — an exact-node read in ln l, so only the ln k direction
#      is interpolated;
#   2. gather those rows onto every integer multipole with the vectorized
#      linear interpolation of limber_fill_interp;
#   3. Legendre-sum against the bin-averaged Pl kernel — the same spin-0
#      x spin-2 (gamma_t-type) kernel as w_ks_tomo — with each multipole
#      weighted by the CMB filter cmbf(l) = beam_cmb(l) (times the
#      HEALPix pixel window when one is loaded), exactly as w_ks_tomo
#      filters its C_l before summing;
#   4. normalize by w_ks(theta).
# Steps 1 and 2 combined equal one bilinear (ln k, ln l) read of the
# 2D table at each integer multipole — same knots, same weights — so
# splitting the read loses no accuracy and no per-multipole cache is
# needed.
#
# Static state, rebuilt when Ntable or the tomography change:
#   Pl[Ntheta][LMAX] - bin-averaged Legendre kernel (as in w_ks_tomo)
#   ln_ell[LMAX]     - log(l) at every integer multipole
#   dCgrid[NSIZE][N_ell], cx[NSIZE][LMAX] - work arrays the pipeline
#                      overwrites on every call
#   cmbf[LMAX]       - CMB filter, refilled when cmb or Ntable change
#
# Cache invalidation:
# Ntable.random (or a tomography-size change)
# rebuilds the static geometry; cmbf refills on cmb.random or
# Ntable.random. No cosmology key is needed: the cosmology enters only
# through the cached dC and w_ks tables read on every call.
# ---------------------------------------------------------------------------

# Static locals of dlnw_ks_dlnk_tomo_nointerp (C lines 1953-1959).
_dlnw_ks_dlnk_tomo_nointerp_Pl = None
_dlnw_ks_dlnk_tomo_nointerp_cmbf = None    # CMB filter
_dlnw_ks_dlnk_tomo_nointerp_ln_ell = None
_dlnw_ks_dlnk_tomo_nointerp_dCgrid = None  # dC at one k on the table's ell grid
_dlnw_ks_dlnk_tomo_nointerp_cx = None      # dC at one k at every integer multipole
_dlnw_ks_dlnk_tomo_nointerp_NSIZE_alloc = 0
_dlnw_ks_dlnk_tomo_nointerp_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)


def dlnw_ks_dlnk_tomo_nointerp(k: float) -> np.ndarray:
    """dlnw_ks/dlnk at one k for every source bin and angular bin: the dC_ks/dlnk table's two k-rows blended at k,
    interpolated onto every integer multipole, summed against the kernel of w_ks_tomo times the CMB filter, and
    divided by w_ks; zeros for k outside the open table range.

    Translates: cosmolike/cosmo2D_scuts.c#dlnw_ks_dlnk_tomo_nointerp (3ab49b0)

    Parameters:
      k - wavenumber in (Mpc/h)^-1

    Returns:
      newly allocated [NSIZE*Ntheta] array of dlnw_ks/dlnk values (caller
      frees), flattened as nz*Ntheta + i over (source bin nz, angular
      bin i) with NSIZE = redshift.shear_nbin; all zeros when k is
      outside the open interval (Ntable.dCX_dlnk_k[RANGE_MIN],
      Ntable.dCX_dlnk_k[RANGE_MAX])
    """
    global _dlnw_ks_dlnk_tomo_nointerp_Pl, _dlnw_ks_dlnk_tomo_nointerp_cmbf, _dlnw_ks_dlnk_tomo_nointerp_ln_ell
    global _dlnw_ks_dlnk_tomo_nointerp_dCgrid, _dlnw_ks_dlnk_tomo_nointerp_cx
    global _dlnw_ks_dlnk_tomo_nointerp_NSIZE_alloc
    cache = _dlnw_ks_dlnk_tomo_nointerp_cache

    # the kernel formulas below divide by l (and the l < lmin rows are
    # zeroed): the monopole is excluded, so the sums start at lmin = 1
    # (C lines 1960-1970)
    lmin = 1
    if 0 == structs.Ntable.Ntheta:
        log.log_fatal("Ntable.Ntheta not initialized"); raise SystemExit(1)
    NSIZE = structs.redshift.shear_nbin
    if NSIZE <= 0:
        log.log_fatal("dlnw_ks requested but redshift.shear_nbin = %d", NSIZE)
        raise SystemExit(1)

    # The static geometry, rebuilt on Ntable.random or a new number of bins (C lines 1971-2032).
    if (None is _dlnw_ks_dlnk_tomo_nointerp_Pl or NSIZE != _dlnw_ks_dlnk_tomo_nointerp_NSIZE_alloc or
            basics.fdiff2(cache[4], structs.Ntable.random)):
        # The kernel's storage and the Legendre polynomials at the bin edges (C lines 1973-1993).
        if _dlnw_ks_dlnk_tomo_nointerp_Pl is not None: _dlnw_ks_dlnk_tomo_nointerp_Pl = None  # free(Pl)
        _dlnw_ks_dlnk_tomo_nointerp_Pl = basics.malloc2d(structs.Ntable.Ntheta, structs.Ntable.LMAX)
        Pl = _dlnw_ks_dlnk_tomo_nointerp_Pl

        P = basics.malloc3d(2, structs.Ntable.Ntheta, structs.Ntable.LMAX + 1)
        Pmin = P[0]; Pmax = P[1]

        xmin = np.empty(structs.Ntable.Ntheta)  # double xmin[Ntable.Ntheta]
        xmax = np.empty(structs.Ntable.Ntheta)  # double xmax[Ntable.Ntheta]
        for i in range(structs.Ntable.Ntheta):
            # Cocoa: dont thread (init of static variables inside set_bin_average)
            r = basics.set_bin_average(i, 0)
            xmin[i] = r.xmin
            xmax[i] = r.xmax
        # OpenMP: parallel for collapse(2) over (i, l), schedule(static) (C line 1987)
        for i in range(structs.Ntable.Ntheta):
            for l in range(structs.Ntable.LMAX + 1):
                r = basics.set_bin_average(i, l)
                Pmin[i][l] = r.Pmin
                Pmax[i][l] = r.Pmax
        # The rows below lmin (C lines 1995-1999).
        for i in range(structs.Ntable.Ntheta):
            for l in range(lmin):
                Pl[i][l] = 0.0
        # the same bin-averaged spin-0 x spin-2 kernel as w_ks_tomo (see the
        # w_gammat kernel documentation for the derivation)
        # OpenMP: parallel for collapse(2) over (i, l), schedule(static) (C lines 2000-2010)
        for i in range(structs.Ntable.Ntheta):
            for l in range(lmin, structs.Ntable.LMAX):
                Pl[i][l] = ((2.*l+1)/(4.*math.pi*l*(l+1)*(xmin[i]-xmax[i]))
                            * ((l+2./(2*l+1.))*(Pmin[i][l-1]-Pmax[i][l-1])
                               + (2-l)*(xmin[i]*Pmin[i][l]-xmax[i]*Pmax[i][l])
                               - 2./(2*l+1.)*(Pmin[i][l+1]-Pmax[i][l+1])))
        # free(P): nothing in Python (C line 2011)
        P = None

        # The CMB filter's storage, filled below (C lines 2013-2014).
        # `cosmolike/cosmo2D_scuts.c`, known limitation 1: when only redshift.shear_nbin changes, cmbf is reallocated
        # here but not refilled below, so the sums read uninitialized memory (np.empty here).
        if _dlnw_ks_dlnk_tomo_nointerp_cmbf is not None: _dlnw_ks_dlnk_tomo_nointerp_cmbf = None  # free(cmbf)
        _dlnw_ks_dlnk_tomo_nointerp_cmbf = basics.malloc1d(structs.Ntable.LMAX)

        # ln l at every integer multipole (C lines 2016-2021).
        if _dlnw_ks_dlnk_tomo_nointerp_ln_ell is not None: _dlnw_ks_dlnk_tomo_nointerp_ln_ell = None  # free(ln_ell)
        _dlnw_ks_dlnk_tomo_nointerp_ln_ell = basics.malloc1d(structs.Ntable.LMAX)
        ln_ell = _dlnw_ks_dlnk_tomo_nointerp_ln_ell
        ln_ell[0] = 0.0  # unused (the sums start at lmin = 1)
        for l in range(1, structs.Ntable.LMAX):
            ln_ell[l] = math.log(float(l))
        # per-call work arrays whose sizes only change with Ntable or the
        # tomography: allocated once here, overwritten on every call
        # (C lines 2022-2031)
        if _dlnw_ks_dlnk_tomo_nointerp_dCgrid is not None: _dlnw_ks_dlnk_tomo_nointerp_dCgrid = None  # free(dCgrid)
        _dlnw_ks_dlnk_tomo_nointerp_dCgrid = basics.malloc2d(NSIZE, structs.Ntable.N_ell[structs.NODES_DENSE])
        basics.zero2d(_dlnw_ks_dlnk_tomo_nointerp_dCgrid, NSIZE, structs.Ntable.N_ell[structs.NODES_DENSE])
        if _dlnw_ks_dlnk_tomo_nointerp_cx is not None: _dlnw_ks_dlnk_tomo_nointerp_cx = None  # free(cx)
        _dlnw_ks_dlnk_tomo_nointerp_cx = basics.malloc2d(NSIZE, structs.Ntable.LMAX)
        basics.zero2d(_dlnw_ks_dlnk_tomo_nointerp_cx, NSIZE, structs.Ntable.LMAX)
        _dlnw_ks_dlnk_tomo_nointerp_NSIZE_alloc = NSIZE
        cache[4] = structs.Ntable.random
    Pl = _dlnw_ks_dlnk_tomo_nointerp_Pl
    cmbf = _dlnw_ks_dlnk_tomo_nointerp_cmbf
    ln_ell = _dlnw_ks_dlnk_tomo_nointerp_ln_ell
    dCgrid = _dlnw_ks_dlnk_tomo_nointerp_dCgrid
    cx = _dlnw_ks_dlnk_tomo_nointerp_cx

    # CMB filter, exactly as w_ks_tomo builds it. cache[6] tracks Ntable
    # separately from the geometry block above, so a reallocation caused
    # by an Ntable change also refills the filter. A reallocation caused
    # only by a change of redshift.shear_nbin (NSIZE != NSIZE_alloc) does
    # not: cmbf is then left unfilled.
    # (C lines 2033-2049)
    # `cosmolike/cosmo2D_scuts.c`, known limitation 1: the unfilled cmbf above.
    if basics.fdiff2(cache[5], structs.cmb.random) or basics.fdiff2(cache[6], structs.Ntable.random):
        # OpenMP: parallel for over l, schedule(static) (C line 2039)
        for l in range(structs.Ntable.LMAX):
            f = cosmo2D.beam_cmb(l)
            if structs.cmb.healpixwin_ncls > 0:
                f *= cosmo2D.w_pixel(l)
            cmbf[l] = f
        cache[5] = structs.cmb.random
        cache[6] = structs.Ntable.random

    # The result, zeroed (C line 2050).
    ans = basics.calloc1d(NSIZE*structs.Ntable.Ntheta)

    # Inside the open k range of the table (C lines 2051-2110).
    lnk = math.log(k)
    if (lnk > math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MIN]) and
            lnk < math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MAX])):
        # build (or reuse) the cached dC table single-threaded before the
        # parallel loops below read it
        # (C lines 2053-2055)
        dC_ks_dlnk_tomo_limber(k, float(structs.limits.LMIN_tab), 0)
        # dC_ks/dlnk at this k on the dC table's own multipole log-grid.
        # la/ldx must reproduce the dC table's ln l grid (lim[0], lim[2])
        # exactly: the exact-node read here, and limber_fill_interp's
        # inverse map below, rely on the two grids being the same
        # (C lines 2056-2062)
        nell = int(structs.Ntable.N_ell[structs.NODES_DENSE])
        la = 0.0  # ln(l = 1): the dC table's multipole grid start
        ldx = (math.log(structs.Ntable.LMAX + 1.) - la)/(float(nell) - 1.)
        # the same fixed-weight two-row blend as the ss fill above, on
        # the dCks_ struct (one weight tk for every (bin, ell) entry)
        # (C lines 2063-2070)
        rk = (math.log(k) - dCks_.lim[3])/dCks_.lim[5]
        fk = int(rk)
        if fk > dCks_.nlnk - 2:  # 1-ulp division overshoot near kmax
            fk = dCks_.nlnk - 2
        tk = rk - fk
        # SIMDe-vectorized fixed-weight blend (limber_krow_blend), one
        # plane per source bin
        # OpenMP: parallel for over nz, schedule(static) (C lines 2071-2079)
        for nz in range(NSIZE):
            r0 = [dCks_.tab[nz][fk]]
            r1 = [dCks_.tab[nz][fk+1]]
            out1 = [dCgrid[nz]]
            limber_krow_blend(1, r0, r1, out1, tk, nell)
        # gather onto every integer multipole (vectorized linear interpolation)
        # OpenMP: parallel for over nz, schedule(static) (C lines 2080-2087)
        for nz in range(NSIZE):
            tab1 = [dCgrid[nz]]
            out1 = [cx[nz]]
            cosmo2D.limber_fill_interp(1, tab1, out1, lmin, structs.Ntable.LMAX, ln_ell,
                                       la, 1.0/ldx, nell)
        # The filtered Legendre sums (C lines 2088-2089).
        legendre_sums_filtered(NSIZE, structs.Ntable.Ntheta, lmin, structs.Ntable.LMAX,
                               Pl, cmbf, cx, ans)
        # warm w_ks_tomo's cached table single-threaded (one call builds
        # every bin; the third argument is the limber flag, 1 = Limber);
        # the parallel loop below then only reads it
        # (C lines 2090-2093)
        cosmo2D.w_ks_tomo(0, 0, 1)
        # OpenMP: parallel for collapse(2) over (nz, i), schedule(static) (C lines 2094-2109)
        for nz in range(NSIZE):
            for i in range(structs.Ntable.Ntheta):
                q = nz * structs.Ntable.Ntheta + i
                # double guard, as in the dlnC fill (cosmo2D.c): a ~0
                # derivative stays 0 without reading w_ks, and a ~0 w_ks
                # denominator maps to 0, so the ratio never blows up where
                # the signal vanishes (w_ks_tomo's last argument is the
                # limber flag, 1 = Limber)
                dwksdlnk = ans[q]
                if abs(ans[q]) > 1.e-50:
                    wks = cosmo2D.w_ks_tomo(i, nz, 1)
                    ans[q] = dwksdlnk/wks if (abs(wks) > 1.e-50) else 0.0
    return ans


# ---------------------------------------------------------------------------
# Cached dlnw_ks/dlnk: interpolates in ln k a table of
# dlnw_ks_dlnk_tomo_nointerp results (see that header for the quantity
# and the pipeline). This is what the RF_w_ks integrals read.
#
# The tabulated quantity (2011.06469 eq 17) is
#
#   dw_ks/dlnk(theta) = sum_l Pl(theta, l) * cmbf(l) * dC_ks(k, l)
#   dlnw_ks/dlnk      = (dw_ks/dlnk) / w_ks(theta),
#
# with each dC read from the cached dC_ks_dlnk_tomo_limber table (one
# Limber node per (k, l), amplitude pf1*pf2/fK), Pl the bin-averaged
# spin-0 x spin-2 Legendre kernel of w_ks_tomo, and cmbf the CMB
# beam/pixel-window filter w_ks_tomo applies.
#
# Table design: [shear_nbin*Ntheta][nlnk], one row per (source bin x
# angular bin), with nlnk = Ntable.dCX_dlnk_nlnk[NODES_DENSE]
# log-spaced k in [Ntable.dCX_dlnk_k[RANGE_MIN],
# Ntable.dCX_dlnk_k[RANGE_MAX]]; lookups interpolate linearly in ln k
# and a k outside the grid returns 0. Each nointerp call returns every
# bin at one k; the fill calls it once per coarse ln k node and
# upsamples with a natural cubic spline when the coarse grid is active
# (as in dlnxi_dlnk_pm_tomo above), once per dense node otherwise. The
# two end nodes lie on the edges of the nointerp's open k interval,
# where it returns zeros.
#
# Cache invalidation:
# recomputes when any of these change:
#   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
#   redshift.random_shear, Ntable.random, cmb.random
# (cmb.random is a key here, unlike the Fourier-space dC tables, because
# the CMB beam enters the w_ks projection; allocation and grid limits
# rebuild on Ntable.random alone).
# ---------------------------------------------------------------------------

# Static locals of dlnw_ks_dlnk_tomo (C lines 2166-2176).
_dlnw_ks_dlnk_tomo_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_dlnw_ks_dlnk_tomo_table = None
# lim = ln k grid: (min, max, step)
_dlnw_ks_dlnk_tomo_lim = np.zeros(3)
_dlnw_ks_dlnk_tomo_nlnk = 0
_dlnw_ks_dlnk_tomo_nkc = 0      # used coarse ln k count (= nlnk when exact)
_dlnw_ks_dlnk_tomo_dkc = 0.     # coarse grid spacing in ln k
_dlnw_ks_dlnk_tomo_qidx = None  # fine node -> coarse interval (uniform
_dlnw_ks_dlnk_tomo_qdel = None  #   grids: precomputed, no search)
_dlnw_ks_dlnk_tomo_tabc = None  # coarse dlnw values
_dlnw_ks_dlnk_tomo_cspl = None  # natural-cubic-spline c coefficients


def dlnw_ks_dlnk_tomo(k: float, nt: int, ni: int) -> float:
    """The cached dlnw_ks/dlnk of source bin ni in angular bin nt at k, read linearly in ln k from a table of
    dlnw_ks_dlnk_tomo_nointerp results (coarse nodes spline-upsampled when the coarse grid is on).

    Translates: cosmolike/cosmo2D_scuts.c#dlnw_ks_dlnk_tomo (3ab49b0)

    Parameters:
      k  - wavenumber in (Mpc/h)^-1
      nt - angular bin index (0..Ntheta-1)
      ni - source redshift bin

    Returns:
      dlnw_ks/dlnk at k for (theta_nt, ni); 0 outside the grid
    """
    global _dlnw_ks_dlnk_tomo_table, _dlnw_ks_dlnk_tomo_nlnk, _dlnw_ks_dlnk_tomo_nkc, _dlnw_ks_dlnk_tomo_dkc
    global _dlnw_ks_dlnk_tomo_qidx, _dlnw_ks_dlnk_tomo_qdel, _dlnw_ks_dlnk_tomo_tabc, _dlnw_ks_dlnk_tomo_cspl
    cache = _dlnw_ks_dlnk_tomo_cache
    lim = _dlnw_ks_dlnk_tomo_lim

    # (C lines 2177-2180)
    NSIZE = structs.redshift.shear_nbin
    if 0 == structs.Ntable.Ntheta:
        log.log_fatal("Ntable.Ntheta not initialized"); raise SystemExit(1)

    # The allocation tier, keyed on Ntable.random alone (C lines 2181-2187).
    # `cosmolike/cosmo2D_scuts.c`, suspected bug 1: the table is sized by redshift.shear_nbin but reallocated only when
    # Ntable.random changes.
    if None is _dlnw_ks_dlnk_tomo_table or basics.fdiff2(cache[4], structs.Ntable.random):
        _dlnw_ks_dlnk_tomo_nlnk = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_DENSE])
        nlnk = _dlnw_ks_dlnk_tomo_nlnk
        lim[0] = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MIN])
        lim[1] = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MAX])
        lim[2] = (lim[1] - lim[0]) / (float(nlnk) - 1.)
        if _dlnw_ks_dlnk_tomo_table is not None: _dlnw_ks_dlnk_tomo_table = None  # free(table)
        _dlnw_ks_dlnk_tomo_table = basics.malloc2d(NSIZE*structs.Ntable.Ntheta, nlnk)

        # Coarse-grid workspace: allocations live here, in the Ntable
        # rebuild block; the per-cosmology refill only fills. Unlike the
        # dC tables (whose nodes are cheap), every ln k node of this
        # cache costs one full dlnw nointerp build - the expensive-node case
        # the coarse-exact + cubic-upsample pattern exists for. The same
        # scale-cut k knob gates both grids
        # (Ntable.dCX_dlnk_nlnk[NODES_COARSE]; 0 or out of range = exact;
        # > 3 because a natural cubic spline needs 4 nodes).
        # (C lines 2189-2222)
        if _dlnw_ks_dlnk_tomo_qidx is not None: _dlnw_ks_dlnk_tomo_qidx = None  # free(qidx); qidx = NULL
        if _dlnw_ks_dlnk_tomo_qdel is not None: _dlnw_ks_dlnk_tomo_qdel = None  # free(qdel); qdel = NULL
        if _dlnw_ks_dlnk_tomo_tabc is not None: _dlnw_ks_dlnk_tomo_tabc = None  # free(tabc); tabc = NULL
        if _dlnw_ks_dlnk_tomo_cspl is not None: _dlnw_ks_dlnk_tomo_cspl = None  # free(cspl); cspl = NULL
        nk_int = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_COARSE])
        _dlnw_ks_dlnk_tomo_nkc = nk_int if (nk_int > 3 and nk_int < nlnk) else nlnk
        nkc = _dlnw_ks_dlnk_tomo_nkc
        _dlnw_ks_dlnk_tomo_dkc = (lim[1] - lim[0]) / (float(nkc) - 1.0)
        dkc = _dlnw_ks_dlnk_tomo_dkc
        if nkc < nlnk:
            _dlnw_ks_dlnk_tomo_qidx = np.empty(nlnk, dtype=np.int32)  # malloc(sizeof(int)*nlnk)
            _dlnw_ks_dlnk_tomo_qdel = basics.malloc1d(nlnk)
            for f in range(nlnk):
                # fine node f -> its coarse interval and offset: both grids
                # are uniform in ln k with shared endpoints, so the map is
                # arithmetic and a cast, clamped onto the last interval
                # against a 1-ulp division overshoot near the top endpoint
                r = float(f) * lim[2] / dkc
                j = int(r)
                if j > nkc - 2:
                    j = nkc - 2
                _dlnw_ks_dlnk_tomo_qidx[f] = j
                _dlnw_ks_dlnk_tomo_qdel[f] = (r - j) * dkc
            _dlnw_ks_dlnk_tomo_tabc = basics.malloc2d(NSIZE*structs.Ntable.Ntheta, nkc)
            _dlnw_ks_dlnk_tomo_cspl = basics.malloc2d(NSIZE*structs.Ntable.Ntheta, nkc)

    table = _dlnw_ks_dlnk_tomo_table
    nlnk = _dlnw_ks_dlnk_tomo_nlnk
    nkc = _dlnw_ks_dlnk_tomo_nkc
    dkc = _dlnw_ks_dlnk_tomo_dkc
    qidx = _dlnw_ks_dlnk_tomo_qidx
    qdel = _dlnw_ks_dlnk_tomo_qdel
    tabc = _dlnw_ks_dlnk_tomo_tabc
    cspl = _dlnw_ks_dlnk_tomo_cspl

    # The refill tier, cmb.random among its keys (C lines 2224-2286).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_shear) or
            basics.fdiff2(cache[2], structs.nuisance.random_ia) or
            basics.fdiff2(cache[3], structs.redshift.random_shear) or
            basics.fdiff2(cache[4], structs.Ntable.random) or
            basics.fdiff2(cache[5], structs.cmb.random)):
        if nkc < nlnk:
            # coarse exact nointerp builds + house cubic upsample in ln k,
            # as in dlnxi_dlnk_pm_tomo above (serial f loop for the same
            # nesting reason: each nointerp call parallelizes internally)
            # (C lines 2232-2244)
            for f in range(nkc):
                tmp = dlnw_ks_dlnk_tomo_nointerp(math.exp(lim[0] + f*dkc))
                for nz in range(NSIZE):
                    for i in range(structs.Ntable.Ntheta):
                        q = nz * structs.Ntable.Ntheta + i
                        tabc[q][f] = tmp[q]
                # free(tmp): nothing in Python
                tmp = None
            nrows = NSIZE*structs.Ntable.Ntheta
            # OpenMP: parallel for over q, schedule(static) (C lines 2245-2249)
            for q in range(nrows):
                basics.spline_coeffs_uniform(tabc[q], nkc, dkc, cspl[q])
            # same Horner spline evaluation as dlnxi_dlnk_pm_tomo above
            # (b hits the right node, d makes S'' linear; qidx/qdel are
            # the precomputed interval and offset of each fine node)
            # OpenMP: parallel for collapse(2) over (q, f), schedule(static) (C lines 2250-2265)
            for q in range(nrows):
                for f in range(nlnk):
                    y = tabc[q]
                    cc = cspl[q]
                    j = int(qidx[f])
                    b = ((y[j+1] - y[j])/dkc
                         - dkc*(cc[j+1] + 2.0*cc[j])/3.0)
                    d = (cc[j+1] - cc[j])/(3.0*dkc)
                    table[q][f] = y[j] + qdel[f]*(b + qdel[f]*(cc[j] + qdel[f]*d))
        else:
            # exact build: one nointerp call per dense ln k node, as in
            # dlnxi_dlnk_pm_tomo above
            # (C lines 2267-2279)
            for f in range(nlnk):
                tmp = dlnw_ks_dlnk_tomo_nointerp(math.exp(lim[0] + f*lim[2]))
                for nz in range(NSIZE):
                    for i in range(structs.Ntable.Ntheta):
                        q = nz * structs.Ntable.Ntheta + i
                        table[q][f] = tmp[q]
                # free(tmp): nothing in Python
                tmp = None
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_shear
        cache[2] = structs.nuisance.random_ia
        cache[3] = structs.redshift.random_shear
        cache[4] = structs.Ntable.random
        cache[5] = structs.cmb.random

    # The bin checks (C lines 2287-2296).
    if nt < 0 or nt > structs.Ntable.Ntheta - 1:
        log.log_fatal("error in selecting bin number nt = %d", nt); raise SystemExit(1)
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.log_fatal("error in selecting bin number ni = %d", ni); raise SystemExit(1)
    q = ni*structs.Ntable.Ntheta + nt
    if q < 0 or q > NSIZE*structs.Ntable.Ntheta - 1:
        log.log_fatal("internal logic error in selecting bin number"); raise SystemExit(1)

    # The linear read in ln k, 0 outside the grid (C lines 2297-2299).
    lnk = math.log(k)
    return (0.0 if (lnk < lim[0] or lnk > lim[1]) else
            basics.interpol1d(table[q], nlnk, lim[0], lim[1], lim[2], lnk))


# ---------------------------------------------------------------------------
# physical mode cut-off (R = response function): REAL SPACE
# find kk such that RF \equiv \int_{-\infty}^{ln(kk)} dlnk |dlnXdlnk| = alpha
# (RF is normalized by its kk -> infty value, so RF runs from 0 to 1;
# alpha = the kept response fraction. The functions below tabulate
# RF(kmax, theta) on a kmax grid - the root-find for kk happens
# downstream. See the file preamble.)
# (C lines 2302-2321)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# RF of xi_pm over kmax, exact from the tabulated response.
#
# RF(kmax) is the fraction of the total absolute log response below
# kmax,
#
#   RF(kmax) = int_(-inf)^(ln kmax) |dlnX/dlnk| dlnk
#            / int_(-inf)^(+inf)    |dlnX/dlnk| dlnk,
#
# and the response it integrates is the dlnxi_dlnk_pm_tomo cache:
# a table on the uniform Ntable.dCX_dlnk grid in ln k, read by
# linear interpolation and exactly zero outside the grid. The
# integrand is therefore piecewise linear, and both integrals are
# closed form (see scuts_abs_lin_full/_part above): no quadrature
# rule, no error.
#
# Per (xi_+/xi_-, pair, angular bin) row:
#
#   sample the response at the grid's own ln k nodes
#     -> cumulative sum of the per-interval |v| integrals
#        (trapezoids, sign-crossing triangles)
#     -> denominator = the full cumulative
#     -> every requested kmax = prefix + the cut last piece,
#        found by one division and a cast (uniform grid, no search)
#
# No vanishing-denominator guard: the xi_+/- responses mix the EE
# rows into every entry, so the full cumulative is positive whenever
# the tabulated response is not identically zero.
#
# Cache invalidation:
# none (stateless); each call first builds (or reuses) the cached
# dlnxi table with one single-threaded read, and the parallel rows
# then sample it read-only.
# ---------------------------------------------------------------------------
def RF_xi_tomo_limber_work(lnkmaxx: np.ndarray, nkmax: int, NSIZE: int, table: np.ndarray) -> None:
    """RF(kmax, theta) of xi_+ and xi_- for every pair and angular bin: the exact integral of |dlnxi_pm/dlnk| below
    each kmax over the full one, from the cached dlnxi table sampled at its ln k nodes.

    Translates: cosmolike/cosmo2D_scuts.c#RF_xi_tomo_limber_work (3ab49b0)

    Parameters:
      lnkmaxx - ln kmax values (length nkmax), k in (Mpc/h)^-1
      nkmax   - number of ln kmax values
      NSIZE   - number of tomo shear power spectra
      table   - output [2][NSIZE][nkmax][Ntheta]: xi+ and xi- (written in place)

    Returns:
      nothing (table filled for every kmax and angular bin)
    """
    # The checks (C lines 2373-2379).
    if nkmax <= 0:
        log.log_fatal("nkmax = %d must be positive", nkmax)
        raise SystemExit(1)
    if 0 == structs.Ntable.Ntheta:
        log.log_fatal("Ntable.Ntheta not initialized"); raise SystemExit(1)

    # The grid's own k nodes (C lines 2380-2388).
    nlnk = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_DENSE])
    lnk0 = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MIN])
    dx = ((math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MAX]) - lnk0)
          / (float(nlnk) - 1.0))
    lnk1 = lnk0 + (nlnk - 1)*dx
    kv = basics.malloc1d(nlnk)  # the grid's own k nodes
    for f in range(nlnk):
        kv[f] = math.exp(lnk0 + f*dx)
    # build the k-cached dlnxi table single-threaded before the parallel
    # region below reads it
    # (C lines 2389-2391)
    dlnxi_dlnk_pm_tomo(1.0, 1, 0, redshift_spline.Z1(0), redshift_spline.Z2(0))

    # OpenMP: parallel region (C lines 2392-2436); each thread's prof and cum, one pair here
    prof = basics.malloc1d(nlnk)  # one row's response
    cum = basics.malloc1d(nlnk)   # its running integral
    # OpenMP: for collapse(3) over (sp, nz, nt), schedule(static) (C line 2396)
    for sp in range(2):  # 0 = xi_+, 1 = xi_-
        for nz in range(NSIZE):
            for nt in range(structs.Ntable.Ntheta):
                # The row's response at the k nodes (C lines 2400-2405).
                Z1NZ = redshift_spline.Z1(nz)
                Z2NZ = redshift_spline.Z2(nz)
                pm = 1 - sp  # the lookup's flag: 1 = xi_+
                for f in range(nlnk):
                    prof[f] = dlnxi_dlnk_pm_tomo(kv[f], pm, nt, Z1NZ, Z2NZ)
                # Its running integral (C lines 2406-2410).
                cum[0] = 0.0
                for f in range(1, nlnk):
                    cum[f] = cum[f-1] + scuts_abs_lin_full(prof[f-1], prof[f], dx)
                dden = cum[nlnk-1]
                # RF at every kmax (C lines 2411-2430).
                for m in range(nkmax):
                    L = lnkmaxx[m]
                    if L <= lnk0:
                        num = 0.0
                    elif L >= lnk1:
                        num = dden
                    else:
                        r = (L - lnk0)/dx
                        j = int(r)  # interval's left node (uniform grid)
                        if j > nlnk - 2:  # 1-ulp division overshoot near lnk1
                            j = nlnk - 2
                        num = (cum[j] +
                               scuts_abs_lin_part(prof[j], prof[j+1], dx, (r - j)*dx))
                    # `cosmolike/cosmo2D_scuts.c`, suspected bug 2: no guard on dden; a row of zeros gives 0/0, NaN
                    # (dden is a NumPy scalar here, so Python gives NaN with a warning, as C does).
                    table[sp][nz][m][nt] = num/dden
    # free(prof), free(cum): nothing in Python (C lines 2434-2435)
    prof = None
    cum = None
    # end of the parallel region
    # free(kv): nothing in Python (C line 2437)
    kv = None


# ---------------------------------------------------------------------------
# RF of w_ks over kmax, exact from the tabulated response.
#
# RF(kmax) is the fraction of the total absolute log response below
# kmax,
#
#   RF(kmax) = int_(-inf)^(ln kmax) |dlnX/dlnk| dlnk
#            / int_(-inf)^(+inf)    |dlnX/dlnk| dlnk,
#
# and the response it integrates is the dlnw_ks_dlnk_tomo cache:
# a table on the uniform Ntable.dCX_dlnk grid in ln k, read by
# linear interpolation and exactly zero outside the grid. The
# integrand is therefore piecewise linear, and both integrals are
# closed form (see scuts_abs_lin_full/_part above): no quadrature
# rule, no error.
#
# Per (source bin, angular bin) row:
#
#   sample the response at the grid's own ln k nodes
#     -> cumulative sum of the per-interval |v| integrals
#        (trapezoids, sign-crossing triangles)
#     -> denominator = the full cumulative
#     -> every requested kmax = prefix + the cut last piece,
#        found by one division and a cast (uniform grid, no search)
#
# No vanishing-denominator guard: w_ks has no identically-zero rows
# (there is no BB analog here), so the full cumulative is positive
# whenever the tabulated response is not identically zero.
#
# Cache invalidation:
# none (stateless); each call first builds (or reuses) the cached
# dlnw_ks table with one single-threaded read, and the parallel
# rows then sample it read-only.
# ---------------------------------------------------------------------------
def RF_w_ks_tomo_limber_work(lnkmaxx: np.ndarray, nkmax: int, NSIZE: int, table: np.ndarray) -> None:
    """RF(kmax, theta) of w_ks for every source bin and angular bin, from the cached dlnw_ks table sampled at its
    ln k nodes.

    Translates: cosmolike/cosmo2D_scuts.c#RF_w_ks_tomo_limber_work (3ab49b0)

    Parameters:
      lnkmaxx - ln kmax values (length nkmax), k in (Mpc/h)^-1
      nkmax   - number of ln kmax values
      NSIZE   - number of source tomographic bins (= shear_nbin)
      table   - output [NSIZE][nkmax][Ntheta] (written in place)

    Returns:
      nothing (table filled for every kmax and angular bin)
    """
    # The checks (C lines 2494-2500).
    if nkmax <= 0:
        log.log_fatal("nkmax = %d must be positive", nkmax)
        raise SystemExit(1)
    if 0 == structs.Ntable.Ntheta:
        log.log_fatal("Ntable.Ntheta not initialized"); raise SystemExit(1)

    # The grid's own k nodes (C lines 2501-2509).
    nlnk = int(structs.Ntable.dCX_dlnk_nlnk[structs.NODES_DENSE])
    lnk0 = math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MIN])
    dx = ((math.log(structs.Ntable.dCX_dlnk_k[structs.RANGE_MAX]) - lnk0)
          / (float(nlnk) - 1.0))
    lnk1 = lnk0 + (nlnk - 1)*dx
    kv = basics.malloc1d(nlnk)  # the grid's own k nodes
    for f in range(nlnk):
        kv[f] = math.exp(lnk0 + f*dx)
    # build the k-cached dlnw_ks table single-threaded before the
    # parallel region below reads it
    # (C lines 2510-2512)
    dlnw_ks_dlnk_tomo(1.0, 0, 0)

    # OpenMP: parallel region (C lines 2513-2552); each thread's prof and cum, one pair here
    prof = basics.malloc1d(nlnk)  # one row's response
    cum = basics.malloc1d(nlnk)   # its running integral
    # OpenMP: for collapse(2) over (nz, nt), schedule(static) (C line 2517)
    for nz in range(NSIZE):
        for nt in range(structs.Ntable.Ntheta):
            # The row's response at the k nodes (C lines 2520-2522).
            for f in range(nlnk):
                prof[f] = dlnw_ks_dlnk_tomo(kv[f], nt, nz)
            # Its running integral (C lines 2523-2527).
            cum[0] = 0.0
            for f in range(1, nlnk):
                cum[f] = cum[f-1] + scuts_abs_lin_full(prof[f-1], prof[f], dx)
            dden = cum[nlnk-1]
            # RF at every kmax (C lines 2528-2547).
            for m in range(nkmax):
                L = lnkmaxx[m]
                if L <= lnk0:
                    num = 0.0
                elif L >= lnk1:
                    num = dden
                else:
                    r = (L - lnk0)/dx
                    j = int(r)  # interval's left node (uniform grid)
                    if j > nlnk - 2:  # 1-ulp division overshoot near lnk1
                        j = nlnk - 2
                    num = (cum[j] +
                           scuts_abs_lin_part(prof[j], prof[j+1], dx, (r - j)*dx))
                # `cosmolike/cosmo2D_scuts.c`, suspected bug 2: no guard on dden; a row of zeros gives 0/0, NaN (dden
                # is a NumPy scalar here, so Python gives NaN with a warning, as C does).
                table[nz][m][nt] = num/dden
    # free(prof), free(cum): nothing in Python (C lines 2550-2551)
    prof = None
    cum = None
    # end of the parallel region
    # free(kv): nothing in Python (C line 2553)
    kv = None


# ---------------------------------------------------------------------------
# (C lines 2556-2561: the closing separator lines)
# ---------------------------------------------------------------------------
