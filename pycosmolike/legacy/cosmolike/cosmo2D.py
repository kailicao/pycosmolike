"""CosmoLike's projected two-point functions: the angular power spectra C_l of every probe pair (ss, gs, gg, gk, ks,
kk) in the Limber approximation and, for gg and gs at low l, beyond it with FFTLog; and from them the real-space
functions xi_pm(theta), gamma_t(theta), w(theta), and the CMB-lensing cross-correlations, averaged over the angular
bins.

Translates cosmolike/cosmo2D.h and cosmolike/cosmo2D.c (cocoa-cosmolike-core 3ab49b0). The header holds the RESTRICT
macro, the declarations, and the struct cfftlog_config of the FFTLog phases (a class below); no inline code. The
OpenMP pragmas are comments, and the loops run in order; GSL goes through `gsl.py`, FFTW through `fftw.py`, SIMDe's
intrinsics through `simde.py` (a v4d a 4-element array, a v4i a 4-element int32 array), and CosmoLike's logging
through `log.py`, by the C names.
"""
import math
import numpy as np
from pycosmolike import settings
from pycosmolike.legacy import accel, fftw, gsl, log, omp, simde
from pycosmolike.legacy.cosmolike import (
    basics,
    bias,
    cosmo3D,
    halo,
    IA,
    pt_cfastpt,
    radial_weights,
    redshift_spline,
    structs,
)
import cmath


# ---------------------------------------------------------------------------
# cosmo2D.h (header lines 1-11, 395-472).
# ---------------------------------------------------------------------------

# #define RESTRICT __restrict__ (C++) or restrict (C) (header lines 7-11): a pointer qualifier, no meaning in Python.
RESTRICT = "restrict"

# ----------------------------------------------------------------------------
# Naming convention (header lines 13-19):
# ----------------------------------------------------------------------------
# c = cluster position ("c" as in "cluster")
# g = galaxy positions ("g" as in "galaxy")
# k = kappa CMB ("k" as in "kappa")
# s = kappa from source galaxies ("s" as in "shear")


# ---------------------------------------------------------------------------
# Configuration for one radial component in the FFTLog non-Limber calculation.
#
# Each radial component (galaxy density, RSD velocity, magnification) has
# its own config controlling the FFTLog bias parameter, windowing, and
# whether the transform computes C_l or its derivatives.
#
# Typical values used in C_cl_tomo and C_gs_tomo:
#   Galaxy density: nu=1.0,  c_window_width=0.25, derivative=0, N_pad=200
#   RSD velocity:   nu=1.01, c_window_width=0.25, derivative=2, N_pad=500
#   Magnification:  nu=1.0,  c_window_width=0.25, derivative=0, N_pad=500
# ---------------------------------------------------------------------------
class cfftlog_config:
    """The struct cfftlog_config (header lines 413-432), declared only for C (not C++)."""

    def __init__(self) -> None:
        self.nu: float = 0.0              # bias parameter: input f(x) is divided by x^nu before FFT
        #                                   (must be > 0; nu=1 is the standard Hankel transform;
        #                                   slight offsets like 1.01 improve convergence for RSD)
        self.c_window_width: float = 0.0  # fractional width of the Fourier-space tapering window
        #                                   (0 < c_window_width < 1; typically 0.25; controls how
        #                                   aggressively high-frequency ringing is suppressed)
        self.derivative: int = 0          # order of the spherical Bessel derivative in the kernel:
        #                                     0: j_l(kr)   - standard projection (density, magnification)
        #                                     1: j_l'(kr)  - first derivative
        #                                     2: j_l''(kr) - second derivative (RSD, which involves
        #                                                    the second derivative of the velocity field)
        self.N_pad: int = 0               # number of zero-padding elements added on each side of the
        #                                   input array before FFT (larger N_pad reduces edge effects
        #                                   but increases FFT cost; 200 for density, 500 for RSD/mag)
        self.N_extrap_low: int = 0        # number of points for low-x power-law extrapolation (unused)
        self.N_extrap_high: int = 0       # number of points for high-x power-law extrapolation (unused)


# ---------------------------------------------------------------------------
# The physics gates (C lines 34-65).
# ---------------------------------------------------------------------------

# Physics gates for the Limber integrands (0 or 1). include_HOD_GX is
# runtime-switchable (set_include_HOD_GX); the RSD gates are
# compile-time.
#
#   include_HOD_GX    = halo-model (HOD) galaxy power in the galaxy
#                       probes: gg reads p_gg/p_gm and gs reads p_gm
#                       from halo.c (Limber-only; no RSD, no one-loop
#                       bias; gs is NLA-only); the gk batched path
#                       aborts. 0 by default.
#   include_halo_IA   = halo-model intrinsic alignments (Fortuna et al.
#                       2021; halo.c ia_* readers) in the Limber ss and
#                       gs engines: NLA 2-halo for red centrals times
#                       f_rc(a) and the k window, plus the satellite
#                       1-halo terms. NLA only, perturbative-bias
#                       galaxies only; ks, non-Limber gs and the
#                       scale-cut responses abort. Runtime
#                       (set_include_halo_IA); 0 by default.
#   include_RSD_GS/GK = add the W_RSD (redshift-space distortion)
#                       kernel to that probe's Limber integrand; GS
#                       also gates the RSD row of the non-Limber
#                       C_gs_tomo
#   include_RSD_GG    = same gate for gg, in the Limber C_gg and in
#                       the RSD row of the non-Limber C_cl_tomo (the
#                       FKEM pair cancels at high l only when both
#                       carry the term); 1 by default
#   include_RSD_GY    = never read (no gy probe in this file)
# Question (see the page, question 3): do gs and gk RSD stay off, and could these switches be runtime settings?
include_HOD_GX = 0  # 0 or 1
include_halo_IA = 0  # 0 or 1
include_RSD_GS = 0  # 0 or 1
include_RSD_GG = 1  # 0 or 1
include_RSD_GK = 0  # 0 or 1
include_RSD_GY = 0  # 0 or 1


# ---------------------------------------------------------------------------
# Runtime switch of include_HOD_GX (generic_interface.cpp
# init_include_HOD_GX; the likelihoods read the yaml key of the same
# name). The C_l^gg and C_l^gs interpolation tables key their caches on
# the flag, so flipping it rebuilds them on the next read. The real-space
# projections key on nuisance.random_galaxy_bias instead, which
# init_include_HOD_GX redraws on a flip.
# ---------------------------------------------------------------------------
def set_include_HOD_GX(flag: int) -> None:
    """Set the halo-model (HOD) switch of the galaxy probes; any value other than 0 or 1 stops the program.

    Translates: cosmolike/cosmo2D.c#set_include_HOD_GX (3ab49b0)

    flag: 0 or 1.
    """
    global include_HOD_GX

    # The check and the store (C lines 77-82).
    if flag != 0 and flag != 1:
        log.log_fatal("invalid include_HOD_GX = %d (0 or 1)", flag)
        raise SystemExit(1)
    include_HOD_GX = flag


def get_include_HOD_GX() -> int:
    """The halo-model (HOD) switch of the galaxy probes.

    Translates: cosmolike/cosmo2D.c#get_include_HOD_GX (3ab49b0)

    Returns include_HOD_GX (0 or 1).
    """
    # (C line 86)
    return include_HOD_GX


# ---------------------------------------------------------------------------
# Runtime switch of include_halo_IA (generic_interface.cpp
# init_include_halo_IA; yaml key of the same name). The C_ss and C_gs
# interpolation tables key their caches on the flag and on
# nuisance.random_ia_halo.
# ---------------------------------------------------------------------------
def set_include_halo_IA(flag: int) -> None:
    """Set the halo-model intrinsic-alignment switch of ss and gs; any value other than 0 or 1 stops the program.

    Translates: cosmolike/cosmo2D.c#set_include_halo_IA (3ab49b0)

    flag: 0 or 1.
    """
    global include_halo_IA

    # The check and the store (C lines 97-102).
    if flag != 0 and flag != 1:
        log.log_fatal("invalid include_halo_IA = %d (0 or 1)", flag)
        raise SystemExit(1)
    include_halo_IA = flag


def get_include_halo_IA() -> int:
    """The halo-model intrinsic-alignment switch.

    Translates: cosmolike/cosmo2D.c#get_include_halo_IA (3ab49b0)

    Returns include_halo_IA (0 or 1).
    """
    # (C line 106)
    return include_halo_IA


# refuse a path that has no halo-model IA implementation
def halo_IA_unsupported(where: str) -> None:
    """Stop the program when include_halo_IA is 1 in a path without halo-model IA.

    Translates: cosmolike/cosmo2D.c#halo_IA_unsupported (3ab49b0)

    where: the name of the path, for the message.
    """
    # (C lines 112-116)
    if 1 == include_halo_IA:
        log.log_fatal("include_halo_IA = 1 is not implemented in %s", where)
        raise SystemExit(1)


# ----------------------------------------------------------------------------
# BASIC DEFINITIONS & DECLARATIONS (C lines 118-136, a banner)
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# ARCHITECTURE MAP: how a data-vector entry is computed (C lines 138-182).
#
# The probes are xy = ss (shear-shear), gs (galaxy-shear), gg (clustering),
# gk (galaxy x CMB lensing), ks (CMB lensing x shear), kk (CMB lensing auto).
#
# Real space (the public entry points the data vector calls):
#
#   xi_pm_tomo / w_gammat_tomo / w_gg_tomo / w_gk_tomo / w_ks_tomo
#     -> l = 1..LMIN_tab-1:      C_xy_tomo_limber_nointerp_batch
#                                (exact quadrature per integer multipole)
#     -> l = LMIN_tab..LMAX-1:   C_xy_tomo_limber builds the log-spaced
#                                C_l table (optionally: exact quadrature
#                                on a coarse grid -> cubic-spline
#                                upsampling onto the dense table)
#                                -> C_xy_tomo_limber_fill reads the
#                                table at every integer l (AVX2 batch)
#     -> Legendre sum over l = 1..LMAX-1 against the bin-averaged kernels
#
# Limber engines (one chain per probe):
#
#   C_xy_tomo_limber_nointerp_ells
#     -> create_cosmo_nodes      (chi, D, H/H0, dchi/da at the
#                                Gauss-Legendre nodes; ell
#                                independent, computed once per call:
#                                one node set for ss, one per bin for
#                                gs, gg, gk, ks; the lens bins of gs,
#                                gg, gk go through
#                                create_cosmo_nodes_lens, one rule on
#                                the n(z) support and one on the
#                                magnification foreground)
#     -> C_xy_tomo_limber_work   (precompute weights + kernels per node
#                                -> SIMD quadrature per (ell, pair))
#
# Non-Limber (gg and gs, l < LMAX_NOLIMBER, FKEM split):
#
#   C_cl_tomo / C_gs_tomo
#     -> radial kernels on the log-chi grid
#     -> cfftlog_ells_p1         (ell-independent forward FFT, once)
#     -> cfftlog_ells_p2         (ell-dependent inverse transform,
#                                blocks of 16 multipoles)
#     -> C_l = C^fftlog(P_lin) + C^Limber(P_NL) - C^Limber(P_lin)
#     -> early exit per bin/pair once the ratio to Limber converges;
#        the remaining multipoles take the Limber-path values
# ----------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# CMB beam transfer function (Gaussian approximation).
#
# Models the smoothing of the CMB convergence map by the instrument beam
# as a Gaussian in harmonic space:
#   B_l = exp(-l*(l+1)*sigma^2)
# where sigma = FWHM / sqrt(16*ln(2)) converts the beam full-width at
# half-maximum to the Gaussian width parameter.
#
# Where the sqrt(16 ln 2) comes from: a real-space Gaussian beam
# exp(-theta^2/(2 sigma_b^2)) falls to half its peak at theta = FWHM/2,
#   exp(-(FWHM/2)^2 / (2 sigma_b^2)) = 1/2  ->  sigma_b = FWHM/sqrt(8 ln 2),
# and its harmonic transform is B_l = exp(-l(l+1) sigma_b^2 / 2). The
# code folds that 1/2 into the width: sigma^2 = sigma_b^2/2, i.e.
# sigma = FWHM/sqrt(16 ln 2).
# ---------------------------------------------------------------------------
def beam_cmb(l: int) -> float:
    """The Gaussian beam of the CMB lensing map, B_l = exp(-l(l+1) sigma^2), sigma = FWHM/sqrt(16 ln 2).

    Translates: cosmolike/cosmo2D.c#beam_cmb (3ab49b0)

    l: multipole moment.
    Returns B_l for l inside [cmb.lk_wxk[RANGE_MIN], cmb.lk_wxk[RANGE_MAX]], the multipole range of the real-space
    CMB-lensing cross-correlation sums (gk, ks); 0 outside it.
    """
    # (C lines 212-213)
    s = structs.cmb.fwhm/math.sqrt(16.0*math.log(2.0))
    return (0.0 if ((l < structs.cmb.lk_wxk[structs.RANGE_MIN]) or (l > structs.cmb.lk_wxk[structs.RANGE_MAX]))
            else math.exp(-l*(l+1.0)*s*s))


# ---------------------------------------------------------------------------
# HEALPix pixel window function.
#
# Returns the precomputed HEALPix pixel window function at multipole l,
# which accounts for the finite pixel size of the CMB convergence map.
# The window function is loaded at initialization into cmb.healpixwin[]
# with cmb.healpixwin_ncls entries (typically lmax+1).
# ---------------------------------------------------------------------------
def w_pixel(l: int) -> float:
    """The HEALPix pixel window at multipole l; stops the program if the window was never loaded.

    Translates: cosmolike/cosmo2D.c#w_pixel (3ab49b0)

    l: multipole moment.
    Returns cmb.healpixwin[l] for l < cmb.healpixwin_ncls; 0 beyond the precomputed range.
    """
    # (C lines 235-238)
    if 0 == structs.cmb.healpixwin_ncls:
        log.log_fatal("cmb.healpixwin_ncls not initialized"); raise SystemExit(1)
    return structs.cmb.healpixwin[l] if (l < structs.cmb.healpixwin_ncls) else 0.0


# ---------------------------------------------------------------------------
# Check whether any lens bin has nonzero second-order galaxy bias (b2).
#
# Used to guard the allocation and computation of FPTbias one-loop kernels
# (d1d2, d1s2, d1p3) and the higher-derivative counterterm (bk*k^2*PK) in
# the GS, GG and GK probes.
# ---------------------------------------------------------------------------
def has_b2_galaxies() -> int:
    """1 if any lens bin has a nonzero second-order bias b2 (nuisance.gb[1][i]), else 0.

    Translates: cosmolike/cosmo2D.c#has_b2_galaxies (3ab49b0)

    Returns 1 if one-loop galaxy bias corrections should be computed (at least one bin has nuisance.gb[1][i] != 0),
    0 otherwise.
    """
    # (C lines 253-257)
    res = 0
    for i in range(structs.redshift.clustering_nbin):
        if structs.nuisance.gb[1, i]:
            res = 1
    return res


# ---------------------------------------------------------------------------
# SIMD type aliases for readability (C lines 260-282).
#
# All SIMD code goes through SIMDe (SIMD Everywhere), which provides
# portable intrinsics: native AVX2/SSE2 instructions on x86; on arm64,
# NEON instructions, a 256-bit operation running as two 128-bit halves.
# An operation without a NEON counterpart (the gather) runs as a loop
# over its lanes.
#
# The short aliases keep the vectorized code readable without repeating
# the simde__ prefix on every variable declaration.
#
#   v4d  = 4 doubles (one AVX2 register on x86, two NEON registers on
#          arm64): the lanes of limber_fill_interp and of the Fy
#          normalization in cfftlog_ells_p2
#   v2d  = 2 doubles (SSE2, one NEON register); not used in this file
#   v4i  = 4 int32s (SSE2): the per-lane table indices of the gathers in
#          limber_fill_interp (i32gather_pd: one instruction on x86 AVX2)
# ---------------------------------------------------------------------------
v4d = np.ndarray  # typedef simde__m256d v4d: 4 doubles, AVX2-width
v2d = np.ndarray  # typedef simde__m128d v2d: 2 doubles (SSE2)
v4i = np.ndarray  # typedef simde__m128i v4i: 4 int32s (SSE2) - used for SIMD gather indices


# ---------------------------------------------------------------------------
# Generic Limber table interpolation with SIMDe vector arithmetic.
#
# Interpolates ntab precomputed C_l tables simultaneously at multipoles
# l = lmin..lmax-1, sharing the index arithmetic (log-space position,
# clamping, fractional offset) across all tables.
#
# The tables are log-spaced grids: tab[q][i] = C_l at l_i = exp(a + i*dx),
# where a = lim[0], dx = lim[2], and n = nell grid points. Given ln(l),
# the interpolation finds the enclosing grid cell and does linear interp:
#   r = (ln_ell[l] - a) * inv_dx       (fractional grid position)
#   ic = clamp(floor(r), 0, n-2)       (grid index, clamped to valid range)
#   t = r - ic                          (fractional offset within cell)
#   out[q][l] = tab[q][ic] + t * (tab[q][ic+1] - tab[q][ic])
#
# SIMD path (AVX2):
#   Processes 4 ells per iteration using 256-bit vector arithmetic.
#   The table access uses i32gather_pd (AVX2 gather instruction) because
#   the grid indices ic are data-dependent - different ells map to
#   different table positions, so contiguous vector loads are not
#   possible. GCC cannot auto-vectorize this pattern, which is why the
#   loop uses explicit intrinsics. A scalar tail handles the remaining
#   (lmax - lmin) % 4 multipoles.
#
# The inner loop over q (number of tables) is unrolled by the compiler
# when ntab is a compile-time constant at the call site:
#   ntab = 1: GGL (C_gs), GG (C_gg), GK (C_gk), KS (C_ks)
#   ntab = 2: SS (C_ss, EE + BB simultaneously)
# ---------------------------------------------------------------------------
def limber_fill_interp(ntab: int, tab: np.ndarray, out: np.ndarray, lmin: int, lmax: int, ln_ell: np.ndarray,
                       a: float, inv_dx: float, n: int) -> None:
    """Linear interpolation in ln l of ntab log-spaced C_l tables at every integer l from lmin to lmax-1, four
    multipoles per vector pass and a scalar tail.

    Translates: cosmolike/cosmo2D.c#limber_fill_interp (3ab49b0)

    ntab: number of tables to interpolate simultaneously (1 or 2); tab: input tables tab[ntab][n], precomputed C_l on
    the log-spaced grid; out: output arrays out[ntab][>=lmax], written at indices lmin..lmax-1; lmin: first multipole
    to fill (inclusive); lmax: last multipole to fill (exclusive); ln_ell: precomputed log(l) array, indexed by l
    (ln_ell[l] = log(l)); a: log(l_min) of the interpolation grid (= lim[0]); inv_dx: reciprocal of grid spacing
    (= 1/lim[2]); n: number of grid points in the interpolation table (= nell).
    Returns nothing; the interpolated values are written into out[q][lmin..lmax-1] for every table q.
    """
    if accel.USE_NUMBA:  # the Numba kernel of the two loops below (accel.py)
        _limber_fill_interp_nb(ntab, tab[0], tab[ntab - 1], out[0], out[ntab - 1], lmin, lmax, ln_ell, a, inv_dx, n)
        return

    # Vector constants: one copy of each scalar, broadcast to all 4 lanes
    # of a 256-bit register (a v4d holds 4 doubles side by side)
    # (C lines 339-350)
    va = simde.simde_mm256_set1_pd(a)  # ln(l_min) of the grid
    vinv_dx = simde.simde_mm256_set1_pd(inv_dx)  # 1 / grid spacing
    vzero = simde.simde_mm256_setzero_pd()  # lower index clamp: 0
    vmax_idx = simde.simde_mm256_set1_pd(float(n - 2))  # upper clamp
    vone = simde.simde_mm_set1_epi32(1)  # to form ic + 1
    # Why the clamp is n - 2 and not n - 1: linear interpolation reads the
    # pair (tab[ic], tab[ic + 1]), so a grid with n points has only n - 1
    # segments (slopes) between them, and the last valid left index is
    # ic = n - 2. Clamping to it makes a multipole beyond the grid follow
    # the last segment (edge extrapolation) instead of reading past the
    # end of the table.

    # scalar: for every multipole l = lmin..lmax-1 and every table q,
    #   r  = (ln_ell[l] - a)*inv_dx;
    #   ic = min(max(floor(r), 0), n - 2);
    #   t  = r - ic;
    #   out[q][l] = tab[q][ic] + t*(tab[q][ic + 1] - tab[q][ic]);
    # The vector loop runs these statements on four multipoles per pass
    # (lane j of every v4d below holds multipole l + j); the scalar loop
    # after it runs them on the last (lmax - lmin) % 4 multipoles.
    # The vector loop (C lines 361-399).
    l = lmin
    while l <= lmax - 4:  # 4 multipoles per iteration (AVX2 width)
        # load ln(l), ln(l+1), ln(l+2), ln(l+3) with one contiguous load
        vlnell = simde.simde_mm256_loadu_pd(ln_ell[l:])
        # fractional grid position r = (ln_ell[l + j] - a)*inv_dx on lane j:
        # sub forms ln(l + j) - a, mul scales it by 1/dx (the scalar order)
        vr = simde.simde_mm256_mul_pd(simde.simde_mm256_sub_pd(vlnell, va), vinv_dx)
        # i = floor(r): the grid cell each of the 4 multipoles falls into
        vi = simde.simde_mm256_floor_pd(vr)
        # clamp i to [0, n - 2] (see above); the clamp stays in double
        # precision because the min/max instructions act on doubles here
        vicdb = simde.simde_mm256_min_pd(simde.simde_mm256_max_pd(vi, vzero), vmax_idx)
        # t = r - ic: fractional position inside the cell, in [0, 1) on the
        # interior; for a clamped index t leaves that range and the formula
        # below extrapolates the edge segment
        vt = simde.simde_mm256_sub_pd(vr, vicdb)
        # the 4 left indices as 32-bit integers (truncation is exact
        # because vicdb already holds whole numbers), and the 4 right
        # indices ic + 1
        vic = simde.simde_mm256_cvttpd_epi32(vicdb)
        vicp1 = simde.simde_mm_add_epi32(vic, vone)
        for q in range(ntab):
            # fetch tab[q][ic] and tab[q][ic + 1] for the 4 lanes: the indices
            # differ per lane, so these are gather loads (the 8 is the index
            # scale, sizeof(double)), not contiguous vector loads
            v0 = simde.simde_mm256_i32gather_pd(tab[q], vic, 8)
            v1 = simde.simde_mm256_i32gather_pd(tab[q], vicp1, 8)
            # linear interpolation out[q][l + j] = v0 + t*(v1 - v0) on lane j:
            # sub forms v1 - v0, fmadd forms t*(v1 - v0) + v0, storeu writes
            # out[q][l..l+3]. This 256-bit fmadd is one fused rounding only on
            # x86 built with FMA; elsewhere (arm64, x86 without FMA) SIMDe
            # composes it from a multiply and an add intrinsic, two roundings
            # the compiler does not contract. On arm64 the compiler does fuse
            # the scalar tail's expression into one fma, so there the tail and
            # the lanes can differ in the last bit.
            simde.simde_mm256_storeu_pd(out[q][l:],
                                        simde.simde_mm256_fmadd_pd(vt, simde.simde_mm256_sub_pd(v1, v0), v0))
        l += 4

    # The scalar tail (C lines 400-408).
    while l < lmax:  # scalar tail: the last lmax % 4 multipoles
        r = (ln_ell[l] - a) * inv_dx
        i = int(math.floor(r))
        ic = 0 if i < 0 else (n - 2 if i >= n - 1 else i)
        t = r - ic
        for q in range(ntab):
            out[q][l] = tab[q][ic] + t * (tab[q][ic + 1] - tab[q][ic])
        l += 1


@accel.njit
def _limber_fill_interp_rows_nb(nrow, tab, out, lmin, lmax, ln_ell, a, inv_dx, n):
    """Numba kernel of limber_fill_interp for nrow tables on one grid (the fills of every pair of a probe): the cell
    and fraction of each multipole computed once, as _limber_fill_interp_nb computes them (its vector loop's lane
    operations for the multipoles it takes four at a time, its scalar tail's for the rest), then every row read with
    them, in its operations; each output value is the one a call of limber_fill_interp on that row gives.

    Parameters: nrow; tab [nrow][n], out [nrow][>=lmax] (written at lmin..lmax-1); lmin, lmax, ln_ell, a, inv_dx, n: as
        limber_fill_interp's.
    Returns: nothing.
    """
    m = lmax - lmin
    if m <= 0:
        return
    cell = np.empty(m, dtype=np.int64)
    frac = np.empty(m)
    vmax_idx = float(n - 2)
    l = lmin
    while l <= lmax - 4:  # the vector loop's lanes
        for j in range(4):
            vr = (ln_ell[l + j] - a) * inv_dx
            vi = math.floor(vr)
            mx = vi if vi > 0.0 else 0.0
            vicdb = mx if mx < vmax_idx else vmax_idx
            frac[l + j - lmin] = vr - vicdb
            cell[l + j - lmin] = int(vicdb)
        l += 4
    nvec = l - lmin
    while l < lmax:  # the scalar tail
        r = (ln_ell[l] - a) * inv_dx
        i = int(math.floor(r))
        ic = 0 if i < 0 else (n - 2 if i >= n - 1 else i)
        frac[l - lmin] = r - ic
        cell[l - lmin] = ic
        l += 1
    for q in range(nrow):
        for u in range(nvec):
            ic = cell[u]
            v0 = tab[q, ic]
            v1 = tab[q, ic + 1]
            out[q, lmin + u] = accel.fma(frac[u], v1 - v0, v0)
        for u in range(nvec, m):
            ic = cell[u]
            t = frac[u]
            out[q, lmin + u] = tab[q, ic] + t * (tab[q, ic + 1] - tab[q, ic])


@accel.njit
def _limber_fill_interp_nb(ntab, tab0, tab1, out0, out1, lmin, lmax, ln_ell, a, inv_dx, n):
    """Numba kernel of limber_fill_interp's two loops, in their operations and order: the vector loop lane by lane,
    as simde.py's intrinsics compute it (the max and min of the instructions, truncation to int32, one rounding in
    the fused multiply-add), then the scalar tail.

    Parameters: ntab (1 or 2); tab0, tab1: the tables [n] (tab1 read only when ntab is 2); out0, out1: the outputs,
        written at lmin..lmax-1; lmin, lmax, ln_ell, a, inv_dx, n: as limber_fill_interp's.
    Returns: nothing.
    """
    vmax_idx = float(n - 2)
    l = lmin
    while l <= lmax - 4:
        for j in range(4):
            vr = (ln_ell[l + j] - a) * inv_dx
            vi = math.floor(vr)
            m = vi if vi > 0.0 else 0.0  # simde_mm256_max_pd(vi, 0)
            vicdb = m if m < vmax_idx else vmax_idx  # simde_mm256_min_pd(., n - 2)
            vt = vr - vicdb
            vic = int(vicdb)  # simde_mm256_cvttpd_epi32: whole numbers in [0, n - 2]
            v0 = tab0[vic]
            v1 = tab0[vic + 1]
            out0[l + j] = accel.fma(vt, v1 - v0, v0)
            if ntab == 2:
                v0 = tab1[vic]
                v1 = tab1[vic + 1]
                out1[l + j] = accel.fma(vt, v1 - v0, v0)
        l += 4

    while l < lmax:
        r = (ln_ell[l] - a) * inv_dx
        i = int(math.floor(r))
        ic = 0 if i < 0 else (n - 2 if i >= n - 1 else i)
        t = r - ic
        out0[l] = tab0[ic] + t * (tab0[ic + 1] - tab0[ic])
        if ntab == 2:
            out1[l] = tab1[ic] + t * (tab1[ic + 1] - tab1[ic])
        l += 1


# ---------------------------------------------------------------------------
# Index mappings from FPTIA/FPTbias internal table ordering to the KIA
# precomputed array ordering used by the vectorized inner loops.
#
# FPTIA.tab stores 10 one-loop IA kernels computed by C-FAST-PT in a fixed
# order that reflects the mathematical structure of the perturbative expansion.
# The KIA arrays reorder these for cache-friendly access per probe.
#
# SS (shear-shear): KIA[0..9] maps all 10 FPTIA kernels
#   KIA[0]  <- FPTIA.tab[0]  tt      (tidal-tidal, EE)
#   KIA[1]  <- FPTIA.tab[2]  ta_dE1  (tidal-density E-mode 1, EE)
#   KIA[2]  <- FPTIA.tab[3]  ta_dE2  (tidal-density E-mode 2, EE)
#   KIA[3]  <- FPTIA.tab[4]  ta      (tidal-alignment, EE)
#   KIA[4]  <- FPTIA.tab[6]  mixA    (mixed A, EE)
#   KIA[5]  <- FPTIA.tab[7]  mixB    (mixed B, EE)
#   KIA[6]  <- FPTIA.tab[8]  mixEE   (mixed EE)
#   KIA[7]  <- FPTIA.tab[1]  tt      (tidal-tidal, BB)
#   KIA[8]  <- FPTIA.tab[5]  ta      (tidal-alignment, BB)
#   KIA[9]  <- FPTIA.tab[9]  mix     (mixed, BB)
#
# GS (galaxy-shear): KIA[2..5] maps the 4 FPTIA kernels needed for GGL
#   KIA[2]  <- FPTIA.tab[6]  mixA    (mixed A)
#   KIA[3]  <- FPTIA.tab[7]  mixB    (mixed B)
#   KIA[4]  <- FPTIA.tab[2]  ta_dE1  (tidal-density 1)
#   KIA[5]  <- FPTIA.tab[3]  ta_dE2  (tidal-density 2)
#   (GS has no BB mode - galaxy density is spin-0)
#
# GS_BIAS (galaxy-shear one-loop bias): KIA[6..8] maps FPTbias correlators
#   KIA[6]  <- FPTbias.tab[0]  d1d2  (delta x delta_2 correlator)
#   KIA[7]  <- FPTbias.tab[2]  d1s2  (delta x s_2 correlator)
#   KIA[8]  <- FPTbias.tab[5]  d1p3  (delta x psi_3 correlator)
#
# These mappings are used with the LERP macro in the precompute loops
# (the ss form; the gs loops store KIA[offset+m][zl][i][p] without g4
# and apply g4 in the main loop):
#   for (int m = 0; m < N; m++)
#     KIA[offset+m][i][p] = g4 * LERP(FPTIA.tab[SRC[m]], idx, dr);
# (C lines 410-451)
# ---------------------------------------------------------------------------
SS_IA_SRC = np.array([0, 2, 3, 4, 6, 7, 8, 1, 5, 9], dtype=np.int32)
GS_IA_SRC = np.array([6, 7, 2, 3], dtype=np.int32)  # KIA[2..5] <- FPTIA.tab
GS_BIAS_SRC = np.array([0, 2, 5], dtype=np.int32)  # KIA[6..8] <- FPTbias.tab

# -------------------------------------------------------------------------
# Forward declarations of the per-probe batch table readers (defined next
# to their probes below). The real-space functions above the definitions
# (xi_pm_tomo, w_gammat_tomo, ...) call them to fill C_l at every integer
# multipole from the cached interpolation tables.
# (C lines 453-499: the declarations of C_ss_tomo_limber_fill, C_gs_tomo_limber_fill, C_gg_tomo_limber_fill,
# C_gk_tomo_limber_fill, and C_ks_tomo_limber_fill; nothing in Python, which looks names up at the call.)
# -------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# Correlation Functions (real Space) - Full Sky - bin average (C lines 494-512, a banner, C lines 501-519)
# ----------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Legendre sums of the real-space functions below, for every spectrum nz
# and every theta bin i:
#
#   w_vec[nz*ntheta + i] = sum_{l=lmin}^{lmax-1} Pl[i][l] * Cl[nz][l]
#
# The only sum is over l: every (nz, i) has its own.
#
# Why a scalar one-output loop is slow: at LMAX = 75000 a
# C_l array and a kernel array are 600 kB each, far more than the L1 cache
# holds. The reference loop makes one full pass over l per (nz, i), so it
# reads the whole of Cl[nz] again for every theta bin and the whole of
# Pl[i] again for every spectrum: two values fetched from memory per
# multiply-add, and the loop waits on memory, not on arithmetic.
#
# The loop below takes 4 spectra and 4 theta bins in one pass over l: 8
# values fetched per 16 multiply-adds, each Cl[nz] read ntheta/4 times and
# each Pl[i] read NSIZE/4 times. Each of the 16 sums adds the same products
# in the same order as the reference loop does for that (nz, i), so the
# results are bitwise those of the reference.
#
# Why 4 x 4: the 16 sums and the 8 fetched values must stay in the CPU's
# vector registers; a larger group spills them to memory.
#
# Thread safety: call outside parallel regions.
# ---------------------------------------------------------------------------
def legendre_sums(NSIZE: int, ntheta: int, lmin: int, lmax: int, Pl: np.ndarray, Cl: np.ndarray,
                  w_vec: np.ndarray) -> None:
    """w_vec[nz*ntheta + i] = sum over l = lmin..lmax-1 of Pl[i][l] Cl[nz][l], for every spectrum nz and theta bin
    i, four spectra by four theta bins per pass over l.

    Translates: cosmolike/cosmo2D.c#legendre_sums (3ab49b0)

    NSIZE: number of spectra (rows of Cl); ntheta: number of theta bins (rows of Pl); lmin: first multipole of the
    sums; lmax: one past the last multipole of the sums; Pl: [ntheta][lmax] bin-averaged Legendre kernel; Cl:
    [NSIZE][lmax] C_l at every integer l; w_vec: output [NSIZE*ntheta], indexed nz*ntheta + i (written in place).
    """
    if accel.USE_NUMBA:  # the Numba kernel of the loops below (accel.py)
        _legendre_sums_nb(NSIZE, ntheta, lmin, lmax, accel.rows_2d(Pl, ntheta, lmax), accel.rows_2d(Cl, NSIZE, lmax),
                          w_vec)
        return

    # nz and i are the first spectrum and the first theta bin of the group,
    # which covers spectra nz .. nz+3 and theta bins i .. i+3
    # OpenMP: parallel for collapse(2) over (nz, i), schedule(static) (C line 568)
    for nz in range(0, NSIZE, 4):
        for i in range(0, ntheta, 4):
            # Past the end (NSIZE or ntheta not a multiple of 4) the extra slots
            # point at the last valid spectrum / theta bin: the loop below always
            # reads valid memory, and those repeats are computed but never stored
            # (C lines 571-579)
            nz1 = nz + 1 if (nz + 1 < NSIZE) else NSIZE - 1
            nz2 = nz + 2 if (nz + 2 < NSIZE) else NSIZE - 1
            nz3 = nz + 3 if (nz + 3 < NSIZE) else NSIZE - 1
            i1 = i + 1 if (i + 1 < ntheta) else ntheta - 1
            i2 = i + 2 if (i + 2 < ntheta) else ntheta - 1
            i3 = i + 3 if (i + 3 < ntheta) else ntheta - 1

            # (C lines 581-588)
            cl0 = Cl[nz]   # C_l of spectra nz .. nz+3
            cl1 = Cl[nz1]
            cl2 = Cl[nz2]
            cl3 = Cl[nz3]
            pl0 = Pl[i]    # kernel of theta bins i .. i+3
            pl1 = Pl[i1]
            pl2 = Pl[i2]
            pl3 = Pl[i3]

            # sum<a><b>: the sum of spectrum nz + a and theta bin i + b. Sixteen
            # separate sums over l; nothing is added across spectra or bins,
            # they only share the reads of cl and pl
            # (C lines 590-596)
            sum00 = 0.0; sum01 = 0.0; sum02 = 0.0; sum03 = 0.0
            sum10 = 0.0; sum11 = 0.0; sum12 = 0.0; sum13 = 0.0
            sum20 = 0.0; sum21 = 0.0; sum22 = 0.0; sum23 = 0.0
            sum30 = 0.0; sum31 = 0.0; sum32 = 0.0; sum33 = 0.0

            # OpenMP: simd reduction(+) over the sixteen sums (C lines 598-601); the loop runs in order of l
            # (a vectorized reduction may add in a different order, so the C's sums can differ in the last bits)
            # (C lines 602-622)
            for l in range(lmin, lmax):
                sum00 += pl0[l] * cl0[l]
                sum01 += pl1[l] * cl0[l]
                sum02 += pl2[l] * cl0[l]
                sum03 += pl3[l] * cl0[l]

                sum10 += pl0[l] * cl1[l]
                sum11 += pl1[l] * cl1[l]
                sum12 += pl2[l] * cl1[l]
                sum13 += pl3[l] * cl1[l]

                sum20 += pl0[l] * cl2[l]
                sum21 += pl1[l] * cl2[l]
                sum22 += pl2[l] * cl2[l]
                sum23 += pl3[l] * cl2[l]

                sum30 += pl0[l] * cl3[l]
                sum31 += pl1[l] * cl3[l]
                sum32 += pl2[l] * cl3[l]
                sum33 += pl3[l] * cl3[l]

            # store the sums of the spectra and theta bins that exist
            # (C lines 624-635)
            sum_ = ((sum00, sum01, sum02, sum03),  # C's sum[4][4]
                    (sum10, sum11, sum12, sum13),
                    (sum20, sum21, sum22, sum23),
                    (sum30, sum31, sum32, sum33))
            for a in range(4):
                for b in range(4):
                    if nz + a < NSIZE and i + b < ntheta:
                        w_vec[(nz + a)*ntheta + (i + b)] = sum_[a][b]


# Not in the C: the block of multipoles the Legendre kernels below sum in one pass (2,048 l: the block's kernel rows,
# transposed, stay in the processor's cache).
LEGENDRE_LBLOCK = 2048


@accel.njit
def _legendre_sums_nb(NSIZE, ntheta, lmin, lmax, Pl, Cl, w_vec):
    """Numba kernel of legendre_sums: every sum w[nz][i] = sum over l of Pl[i][l] Cl[nz][l], each in increasing l, as
    the plain loop adds it (its groups of four by four only share the reads). The multipoles are taken in blocks of
    LEGENDRE_LBLOCK, the block's kernel transposed to [l][i], so that the sums of all theta bins of one spectrum
    advance together in a contiguous innermost loop (vector instructions), each still adding its own products in
    the same order.
    The sums are kept in W = ntheta rounded up to a multiple of 8 lanes: the innermost loops then run over whole
    vectors, and the padded lanes (zeros times the spectrum) are dropped at the end.
    Parameters: NSIZE, ntheta, lmin, lmax: as legendre_sums'; Pl [ntheta][>=lmax]; Cl [NSIZE][>=lmax]; w_vec
        [NSIZE*ntheta], written.
    Returns: nothing.
    """
    W = (ntheta + 7)//8*8
    acc = np.zeros((NSIZE, W))
    pt = np.zeros((LEGENDRE_LBLOCK, W))
    for l0 in range(lmin, lmax, LEGENDRE_LBLOCK):
        l1 = min(l0 + LEGENDRE_LBLOCK, lmax)
        for i in range(ntheta):
            for l in range(l0, l1):
                pt[l-l0, i] = Pl[i, l]
        for nz in range(NSIZE):
            a = acc[nz]
            for l in range(l0, l1):
                c = Cl[nz, l]
                p = pt[l-l0]
                for i in range(W):
                    a[i] += p[i] * c
    for nz in range(NSIZE):
        for i in range(ntheta):
            w_vec[nz*ntheta + i] = acc[nz, i]


# ---------------------------------------------------------------------------
# Legendre sums of xi_pm_tomo, for every shear pair nz and theta bin i:
#
#   xip[nz*ntheta + i] = sum_l Glp[i][l] * (Cl_EE[nz][l] + Cl_BB[nz][l])
#   xim[nz*ntheta + i] = sum_l Glm[i][l] * (Cl_EE[nz][l] - Cl_BB[nz][l])
#
# Same idea as legendre_sums (see the note there): the reference loop
# makes one full pass over l per (nz, i), fetching
# four values (EE, BB, Gl+, Gl-) for two multiply-adds and recomputing
# EE + BB and EE - BB for every theta bin. The loop below takes 2 pairs
# and 4 theta bins in one pass: 12 values fetched per 16 multiply-adds,
# and EE +- BB computed once per pair. Each sum adds the same products in
# the same order as the reference, so the results are bitwise identical.
#
# Why 2 x 4: each pair brings two C_l arrays and each theta bin two
# kernels, so 2 x 4 already holds 16 sums, 12 fetched values and 4
# temporaries in the vector registers. Measured against 1x4, 2x2 and 4x2
# at 10 to 55 pairs: the fastest or within noise of it at 4 threads.
#
# Thread safety: call outside parallel regions.
# ---------------------------------------------------------------------------
def legendre_sums_xipm(NSIZE: int, ntheta: int, lmin: int, lmax: int, Glp: np.ndarray, Glm: np.ndarray,
                       Cl_EE: np.ndarray, Cl_BB: np.ndarray, xip: np.ndarray, xim: np.ndarray) -> None:
    """xi_+ = sum_l Glp (C_EE + C_BB) and xi_- = sum_l Glm (C_EE - C_BB) for every shear pair and theta bin, two
    pairs by four theta bins per pass over l.

    Translates: cosmolike/cosmo2D.c#legendre_sums_xipm (3ab49b0)

    NSIZE: number of shear pairs (rows of Cl_EE, Cl_BB); ntheta: number of theta bins (rows of Glp, Glm); lmin: first
    multipole of the sums; lmax: one past the last multipole of the sums; Glp: [ntheta][lmax] bin-averaged kernel of
    xi_+; Glm: [ntheta][lmax] bin-averaged kernel of xi_-; Cl_EE: [NSIZE][lmax] E-mode C_l at every integer l; Cl_BB:
    [NSIZE][lmax] B-mode C_l at every integer l; xip, xim: outputs [NSIZE*ntheta], indexed nz*ntheta + i (written in
    place).
    """
    if accel.USE_NUMBA:  # the Numba kernel of the loops below (accel.py)
        _legendre_sums_xipm_nb(NSIZE, ntheta, lmin, lmax, accel.rows_2d(Glp, ntheta, lmax),
                               accel.rows_2d(Glm, ntheta, lmax), accel.rows_2d(Cl_EE, NSIZE, lmax),
                               accel.rows_2d(Cl_BB, NSIZE, lmax), xip, xim)
        return

    # nz and i are the first pair and the first theta bin of the group,
    # which covers pairs nz, nz+1 and theta bins i .. i+3
    # OpenMP: parallel for collapse(2) over (nz, i), schedule(static) (C line 688)
    for nz in range(0, NSIZE, 2):
        for i in range(0, ntheta, 4):
            # past the end: repeats of the last valid pair / theta bin,
            # computed but never stored (see legendre_sums)
            # (C lines 691-696)
            nz1 = nz + 1 if (nz + 1 < NSIZE) else NSIZE - 1
            i1 = i + 1 if (i + 1 < ntheta) else ntheta - 1
            i2 = i + 2 if (i + 2 < ntheta) else ntheta - 1
            i3 = i + 3 if (i + 3 < ntheta) else ntheta - 1

            # (C lines 698-709)
            ee0 = Cl_EE[nz]   # pair nz
            bb0 = Cl_BB[nz]
            ee1 = Cl_EE[nz1]  # pair nz+1
            bb1 = Cl_BB[nz1]
            gp0 = Glp[i]      # Gl+ of theta bins i .. i+3
            gp1 = Glp[i1]
            gp2 = Glp[i2]
            gp3 = Glp[i3]
            gm0 = Glm[i]      # Gl- of theta bins i .. i+3
            gm1 = Glm[i1]
            gm2 = Glm[i2]
            gm3 = Glm[i3]

            # xip<a><b>, xim<a><b>: the sums of pair nz + a and theta bin i + b.
            # Sixteen separate sums over l; nothing is added across pairs or bins
            # (C lines 711-716)
            xip00 = 0.0; xip01 = 0.0; xip02 = 0.0; xip03 = 0.0
            xip10 = 0.0; xip11 = 0.0; xip12 = 0.0; xip13 = 0.0
            xim00 = 0.0; xim01 = 0.0; xim02 = 0.0; xim03 = 0.0
            xim10 = 0.0; xim11 = 0.0; xim12 = 0.0; xim13 = 0.0

            # OpenMP: simd reduction(+) over the sixteen sums (C lines 718-721); the loop runs in order of l
            # (a vectorized reduction may add in a different order, so the C's sums can differ in the last bits)
            # (C lines 722-747)
            for l in range(lmin, lmax):
                sum_eb0 = ee0[l] + bb0[l]  # EE + BB of pair nz
                dif_eb0 = ee0[l] - bb0[l]  # EE - BB of pair nz
                sum_eb1 = ee1[l] + bb1[l]  # EE + BB of pair nz+1
                dif_eb1 = ee1[l] - bb1[l]  # EE - BB of pair nz+1

                xip00 += gp0[l] * sum_eb0
                xip01 += gp1[l] * sum_eb0
                xip02 += gp2[l] * sum_eb0
                xip03 += gp3[l] * sum_eb0

                xip10 += gp0[l] * sum_eb1
                xip11 += gp1[l] * sum_eb1
                xip12 += gp2[l] * sum_eb1
                xip13 += gp3[l] * sum_eb1

                xim00 += gm0[l] * dif_eb0
                xim01 += gm1[l] * dif_eb0
                xim02 += gm2[l] * dif_eb0
                xim03 += gm3[l] * dif_eb0

                xim10 += gm0[l] * dif_eb1
                xim11 += gm1[l] * dif_eb1
                xim12 += gm2[l] * dif_eb1
                xim13 += gm3[l] * dif_eb1

            # store the sums of the pairs and theta bins that exist
            # (C lines 748-761)
            sp = ((xip00, xip01, xip02, xip03),
                  (xip10, xip11, xip12, xip13))
            sm = ((xim00, xim01, xim02, xim03),
                  (xim10, xim11, xim12, xim13))
            for a in range(2):
                for b in range(4):
                    if nz + a < NSIZE and i + b < ntheta:
                        xip[(nz + a)*ntheta + (i + b)] = sp[a][b]
                        xim[(nz + a)*ntheta + (i + b)] = sm[a][b]


@accel.njit
def _legendre_sums_xipm_nb(NSIZE, ntheta, lmin, lmax, Glp, Glm, Cl_EE, Cl_BB, xip, xim):
    """Numba kernel of legendre_sums_xipm: EE + BB and EE - BB formed per l as the plain loop forms them, and every
    sum over l in increasing l, as the plain loop adds it (its groups of two pairs by four theta bins only share the
    reads). The multipoles are taken in blocks of LEGENDRE_LBLOCK with the kernels transposed, as in
    _legendre_sums_nb, so that the sums of all theta bins of one pair advance together in contiguous innermost loops.
    The sums are kept in W = ntheta rounded up to a multiple of 8 lanes: the innermost loops then run over whole
    vectors, and the padded lanes (zeros times the spectrum) are dropped at the end.
    Parameters: NSIZE, ntheta, lmin, lmax: as legendre_sums_xipm's; Glp, Glm [ntheta][>=lmax]; Cl_EE, Cl_BB
        [NSIZE][>=lmax]; xip, xim [NSIZE*ntheta], written.
    Returns: nothing.
    """
    W = (ntheta + 7)//8*8
    accp = np.zeros((NSIZE, W))
    accm = np.zeros((NSIZE, W))
    gp = np.zeros((LEGENDRE_LBLOCK, W))
    gm = np.zeros((LEGENDRE_LBLOCK, W))
    for l0 in range(lmin, lmax, LEGENDRE_LBLOCK):
        l1 = min(l0 + LEGENDRE_LBLOCK, lmax)
        for i in range(ntheta):
            for l in range(l0, l1):
                gp[l-l0, i] = Glp[i, l]
                gm[l-l0, i] = Glm[i, l]
        for nz in range(NSIZE):
            ap = accp[nz]
            am = accm[nz]
            for l in range(l0, l1):
                ee = Cl_EE[nz, l]
                bb = Cl_BB[nz, l]
                sum_eb = ee + bb
                dif_eb = ee - bb
                g1 = gp[l-l0]
                g2 = gm[l-l0]
                for i in range(W):
                    ap[i] += g1[i] * sum_eb
                for i in range(W):
                    am[i] += g2[i] * dif_eb
    for nz in range(NSIZE):
        for i in range(ntheta):
            xip[nz*ntheta + i] = accp[nz, i]
            xim[nz*ntheta + i] = accm[nz, i]


# ---------------------------------------------------------------------------
# Shear-shear real-space two-point correlation functions xi_+(theta) and
# xi_-(theta) with bin-averaged Hankel transform.
#
# Computes xi_pm by summing the angular power spectrum C_l against
# bin-averaged Legendre polynomial kernels Gl_pm:
#
#   xi_+(theta_i) = sum_l Gl_+(i,l) * [C_l^EE + C_l^BB]
#   xi_-(theta_i) = sum_l Gl_-(i,l) * [C_l^EE - C_l^BB]
#
# The Gl_pm kernels are precomputed from the Legendre polynomials P_l and
# their derivatives P_l' (Pmin, Pmax, dPmin, dPmax) evaluated at the
# angular bin edges (xmin = cos(theta_min), xmax = cos(theta_max),
# following set_bin_average in basics.c: the min/max names track the
# theta edges, so xmin > xmax numerically). This replaces the naive
# point-evaluation J_0/J_4 Hankel transform with an exact bin average
# (the closed forms of Friedrich et al. 2021, arXiv:2012.08568, appendix
# on bin averaging).
#
# The C_l array is filled in two stages:
#   1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
#      C_ss_tomo_limber_nointerp_batch
#   2. High-ell (l = LMIN_tab..LMAX-1): fast interpolation from the cached
#      log-spaced table via C_ss_tomo_limber_fill with AVX2 gather
#
# The final Hankel sum over ~100k multipoles is legendre_sums_xipm (above):
# 2 pairs x 4 theta bins per pass over l, SIMD-vectorized via #pragma omp
# simd with one reduction accumulator per (pair, theta bin, +/-).
#
# Cache invalidation:
# recomputes when cosmology, shear photo-z, IA, shear
# redshift distribution, or Ntable settings change. The Gl_pm kernels only
# depend on angular binning (Ntable.Ntheta, Ntable.LMAX) and are rebuilt
# when Ntable.random changes.
# ---------------------------------------------------------------------------

# Static locals (C lines 819-823).
_xi_pm_tomo_Glpm = None  # Glpm[0] = Gl+, Glpm[1] = Gl-
_xi_pm_tomo_xipm = None  # xipm[0] = xi+, xipm[1] = xi-
_xi_pm_tomo_Cl = None
_xi_pm_tomo_lnell = None
_xi_pm_tomo_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)


def xi_pm_tomo(pm: int, nt: int, ni: int, nj: int, limber: int) -> float:
    """xi_+ or xi_- of the source pair (ni, nj) in angular bin nt, from cached tables of every pair and bin.

    Translates: cosmolike/cosmo2D.c#xi_pm_tomo (3ab49b0)

    pm: 1 for xi_+, 0 for xi_-; nt: angular bin index (0..Ntable.Ntheta-1); ni: first source redshift bin; nj: second
    source redshift bin; limber: 1 for full Limber (only supported option; 0 exits with error).
    Returns xi_+(theta_nt) or xi_-(theta_nt) for the (ni, nj) tomographic pair.
    """
    global _xi_pm_tomo_Glpm, _xi_pm_tomo_xipm, _xi_pm_tomo_Cl, _xi_pm_tomo_lnell
    cache = _xi_pm_tomo_cache

    # The checks (C lines 825-834).
    if 0 == structs.Ntable.Ntheta:
        log.log_fatal("Ntable.Ntheta not initialized"); raise SystemExit(1)

    NSIZE = structs.tomo.shear_Npowerspectra
    if NSIZE <= 0:
        log.log_fatal("cosmic shear requested but tomo.shear_Npowerspectra = %d", NSIZE)
        raise SystemExit(1)

    # -------------------------------------------------------------------------
    # The cache mechanism (every cached function in this file follows it).
    #
    # Each parameter group in structs.h (cosmology, nuisance.*, redshift.*,
    # Ntable, cmb) carries a uint64 tag named random/random_*. The set_*
    # functions of the C++ interface (generic_interface) draw a fresh
    # random uint64 into the tag whenever they change that group. A cached
    # function keeps the tags it last computed with in a static uint64
    # cache[] and compares with fdiff2 (plain uint64 inequality): any
    # mismatch means that group changed after the cached values were built.
    #
    # Static storage zero-initializes cache[] and the table pointers, so
    # the first call always rebuilds (NULL pointers) and refills.
    #
    # Two tiers, one per if-block below:
    #   geometry tier - allocations and the Gl kernels, which depend only
    #     on the angular binning and Ntable.LMAX: rebuilt when a pointer
    #     is NULL or Ntable.random changed;
    #   physics tier - the C_l values and their Legendre sums: refilled
    #     when any physics tag (cosmology, photo-z, IA, n(z)) or
    #     Ntable.random changed.
    # -------------------------------------------------------------------------
    # The geometry tier: lnell, the arrays, and P_l, P_l' at the bin edges (C lines 857-901).
    # `cosmolike/cosmo2D.c`, suspected bug 1: the arrays are sized by tomo.shear_Npowerspectra but rebuilt only when
    # Ntable.random changes.
    if (_xi_pm_tomo_Glpm is None or
            _xi_pm_tomo_xipm is None or
            _xi_pm_tomo_Cl is None or
            basics.fdiff2(cache[4], structs.Ntable.random)):
        if _xi_pm_tomo_lnell is not None:
            # free(lnell): nothing in Python
            _xi_pm_tomo_lnell = None
        _xi_pm_tomo_lnell = basics.malloc1d(structs.Ntable.LMAX + 1)
        lnell = _xi_pm_tomo_lnell
        for l in range(1, structs.Ntable.LMAX + 1):
            lnell[l] = math.log(float(l))

        if _xi_pm_tomo_Glpm is not None:
            # free(Glpm): nothing in Python
            _xi_pm_tomo_Glpm = None
        _xi_pm_tomo_Glpm = basics.malloc3d(2, structs.Ntable.Ntheta, structs.Ntable.LMAX)
        Glpm = _xi_pm_tomo_Glpm
        if _xi_pm_tomo_xipm is not None:
            # free(xipm): nothing in Python
            _xi_pm_tomo_xipm = None
        _xi_pm_tomo_xipm = basics.malloc2d(2, NSIZE*structs.Ntable.Ntheta)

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

        # OpenMP: parallel for collapse(2) over (i, l), schedule(static) (C line 892)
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

        # The kernels below lmin are zero (C lines 903-909).
        lmin = 1
        for i in range(structs.Ntable.Ntheta):
            for l in range(lmin):
                Glpm[0][i][l] = 0.0
                Glpm[1][i][l] = 0.0
        # -----------------------------------------------------------------------
        # Bin-averaged Hankel transform kernels Gl_pm for xi_+(theta), xi_-(theta).
        #
        # MOTIVATION:
        #   The standard shear 2pt functions are defined at a single angle:
        #     xi_+(theta) = sum_l (2l+1)/(4pi) * C_l * d^l_{2,2}(cos(theta))
        #     xi_-(theta) = sum_l (2l+1)/(4pi) * C_l * d^l_{2,-2}(cos(theta))
        #   where d^l_{2,m'} are reduced Wigner d-matrix elements for spin-2
        #   fields. In practice, data is binned in angular bins [theta_min, theta_max].
        #   Using a point evaluation at the bin center introduces discretization
        #   error. The bin-averaged kernel integrates the exact kernel over the bin:
        #
        #     Gl_pm(i,l) = integral_{theta_min}^{theta_max} kernel_l_pm(theta) sin(theta) dtheta
        #                  ---------------------------------------------------------------
        #                  integral_{theta_min}^{theta_max} sin(theta) dtheta
        #
        #   Substituting x = cos(theta), dx = -sin(theta) dtheta, and noting
        #   xmin = cos(theta_min), xmax = cos(theta_max) (set_bin_average's
        #   convention: the names track the theta edges, and cosine reverses
        #   order, so xmin > xmax numerically):
        #
        #     Gl_pm(i,l) = 1/(xmin - xmax) * integral_{xmax}^{xmin} kernel_l_pm(x) dx
        #
        # THE KERNEL:
        #   The Wigner d-matrices for spin-2 fields can be decomposed into
        #   Legendre polynomials P_l(x) and their derivatives dP_l/dx.
        #   The code multiplies the bracket below by
        #
        #     prefactor = (2l+1) / (2*pi * l^2 * (l+1)^2)
        #               = [(2l+1)/(4*pi)] * [2/(l(l+1))^2]
        #
        #   The un-integrated kernel (what the big bracket below is the
        #   antiderivative of; upper signs xi_+, lower signs xi_-):
        #
        #     G_l^{+/-}(x) = l^2 (l^2-1)/2 * P_l(x)
        #                    - l (l-1) * x P_l'(x)
        #                    + (4-l) * P_l''(x)
        #                    + (l+2) * x P_{l-1}''(x)
        #                    +/- 2 [ (l-1) x P_l''(x) - (l+2) P_{l-1}''(x) ]
        #
        #   and it satisfies (checked term by term at l = 2 and l = 3)
        #
        #     G_l^{+/-}(x) = (1/2) * [(l+2)!/(l-2)!] * d^l_{2,+/-2}(x),
        #
        #   so prefactor * G_l^{+/-} = [(2l+1)/(4 pi)] * d^l_{2,+/-2} times
        #   (l+2)!/(l-2)! / [l(l+1)]^2 = (l-1)(l+2)/[l(l+1)], which -> 1 at
        #   large l. The C_l^EE, C_l^BB summed against this kernel come from
        #   C_ss_tomo_limber_work, whose ell_pf applies
        #   sqrt((l-1)l(l+1)(l+2))/(l+1/2)^2 per source leg: relative to the
        #   d^l_{2,+/-2} sum, the code applies both factors.
        #
        # ANALYTIC BIN INTEGRATION:
        #   Every term of G_l^{+/-} has a closed-form antiderivative via the
        #   Legendre identities
        #
        #     integral P_l(x) dx = [P_{l+1}(x) - P_{l-1}(x)] / (2l+1)
        #     integral x*P_l'(x) dx = x*P_l(x) - integral P_l(x) dx
        #     integral P_l''(x) dx = P_l'(x)
        #     integral x*P_l''(x) dx = x*P_l'(x) - P_l(x)
        #
        #   Term -> antiderivative map onto the seven coefficient lines of
        #   the code below (line n = n-th summand inside the bracket):
        #
        #     l^2(l^2-1)/2 P_l - l(l-1) x P_l'  ->  lines 1-3: integrate with
        #       the first two identities, then regroup with the recurrence
        #       x*P_l = [(l+1)*P_{l+1} + l*P_{l-1}]/(2l+1) into the
        #       P_{l-1} / x*P_l / P_{l+1} split the code uses (the split is
        #       not unique; any regrouping differs by that recurrence)
        #     (4-l)   P_l''            ->  line 4:  (4-l)   * dP_l
        #     (l+2)   x P_{l-1}''      ->  line 5:  (l+2)*(x dP_{l-1} - P_{l-1})
        #     +/-2(l-1) x P_l''        ->  line 6:  +/-2(l-1) * (x dP_l - P_l)
        #     -/+2(l+2) P_{l-1}''      ->  line 7:  -/+2(l+2) * dP_{l-1}
        #
        #   So the bin-averaged kernel evaluates as differences of P_l and dP_l
        #   at the two bin edges, which is what the precomputed arrays provide:
        #     Pmin[i][l]  = P_l(xmin[i])       Pmax[i][l]  = P_l(xmax[i])
        #     dPmin[i][l] = P_l'(xmin[i])      dPmax[i][l] = P_l'(xmax[i])
        #
        # XI_+ vs XI_-:
        #   The two kernels differ only in the sign of the last two terms,
        #   corresponding to the difference between d^l_{2,+2} and d^l_{2,-2}:
        #     Gl_+: ... +2*(l-1)*(x*dP_l - P_l) - 2*(l+2)*dP_{l-1}
        #     Gl_-: ... -2*(l-1)*(x*dP_l - P_l) + 2*(l+2)*dP_{l-1}
        #   Physically, xi_+ = <E*E> + <B*B> and xi_- = <E*E> - <B*B>, so the
        #   sign flip selects additive vs subtractive mixing of E/B modes.
        #
        # NOTATION in the code below:
        #   Pmin[i][l+/-1], Pmax[i][l+/-1] = P_{l+/-1} at bin edges
        #   dPmin[i][l], dPmax[i][l]     = P_l' at bin edges
        #   xmin[i], xmax[i]             = cos(theta_min), cos(theta_max)
        #   (xmin - xmax) in denominator = bin width in cos(theta), positive
        # -----------------------------------------------------------------------
        # The kernels (C lines 1002-1025).
        # Question (see the page, question 1): with the spin factor of C_l^EE, the code applies both factors.
        # OpenMP: parallel for collapse(2) over (i, l), schedule(static) (C line 1002)
        if accel.USE_NUMBA:  # the Numba kernel of the loop below (accel.py)
            _xi_pm_tomo_kernels_nb(structs.Ntable.Ntheta, lmin, structs.Ntable.LMAX, xmin, xmax, Pmin, Pmax, dPmin,
                                   dPmax, Glpm[0], Glpm[1])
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
        # free(P): nothing in Python
        P = None

        # The C_l arrays (C lines 1028-1031).
        if _xi_pm_tomo_Cl is not None:
            # free(Cl): nothing in Python
            _xi_pm_tomo_Cl = None
        _xi_pm_tomo_Cl = basics.malloc3d(2, NSIZE, structs.Ntable.LMAX)  # Cl_EE=Cl[0], Cl_BB=Cl[1]

    Glpm = _xi_pm_tomo_Glpm
    xipm = _xi_pm_tomo_xipm
    Cl = _xi_pm_tomo_Cl
    lnell = _xi_pm_tomo_lnell

    # The physics tier: C_l at every integer l and the Legendre sums (C lines 1034-1071).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_shear) or
            basics.fdiff2(cache[2], structs.nuisance.random_ia) or
            basics.fdiff2(cache[3], structs.redshift.random_shear) or
            basics.fdiff2(cache[4], structs.Ntable.random)):
        lmin = 1
        for i in range(NSIZE):
            for l in range(lmin):
                Cl[0][i][l] = 0.0
                Cl[1][i][l] = 0.0

        # init static vars. Z1(nz)/Z2(nz) (redshift_spline.c) map the flat
        # shear pair index nz = 0..shear_Npowerspectra-1 to its two source
        # bins; N_shear(ni, nj) below is the inverse map.
        C_ss_tomo_limber(float(structs.limits.LMIN_tab)+1, redshift_spline.Z1(0), redshift_spline.Z2(0), 1)  # (void)

        if 1 == limber:
            C_ss_tomo_limber_nointerp_batch(lmin, structs.limits.LMIN_tab, NSIZE, Cl)
            # OpenMP: parallel for over nz, schedule(static) (C line 1055)
            fill_nb = accel.USE_NUMBA and isinstance(Cl, np.ndarray)  # the Numba kernel of the fills below, every
            for c in range(2 if fill_nb else 0):                         # pair in one call (accel.py)
                _limber_fill_interp_rows_nb(NSIZE, accel.rows_2d(ss_.tab[c], NSIZE, ss_.nell), Cl[c],
                                            structs.limits.LMIN_tab, structs.Ntable.LMAX, lnell, ss_.lim[0],
                                            1.0/ss_.lim[2], ss_.nell)
            for nz in range(0 if fill_nb else NSIZE):
                C_ss_tomo_limber_fill(nz, structs.limits.LMIN_tab, structs.Ntable.LMAX,
                                      lnell, Cl[0][nz], Cl[1][nz])
        else:
            log.log_fatal("NonLimber not implemented"); raise SystemExit(1)
        legendre_sums_xipm(NSIZE, structs.Ntable.Ntheta, lmin, structs.Ntable.LMAX,
                           Glpm[0], Glpm[1], Cl[0], Cl[1], xipm[0], xipm[1])
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_shear
        cache[2] = structs.nuisance.random_ia
        cache[3] = structs.redshift.random_shear
        cache[4] = structs.Ntable.random

    # The read (C lines 1072-1084).
    if nt < 0 or nt > structs.Ntable.Ntheta - 1:
        log.log_fatal("error in selecting bin number nt = %d", nt); raise SystemExit(1)
    if (ni < 0 or ni > structs.redshift.shear_nbin - 1 or
            nj < 0 or nj > structs.redshift.shear_nbin - 1):
        log.log_fatal("error in selecting bin number (ni,nj) = [%d,%d]", ni, nj); raise SystemExit(1)
    ntomo = redshift_spline.N_shear(ni, nj)  # flat pair index of (ni, nj)
    q = ntomo*structs.Ntable.Ntheta + nt
    if q < 0 or q > NSIZE*structs.Ntable.Ntheta - 1:
        log.log_fatal("internal logic error in selecting bin number"); raise SystemExit(1)
    return xipm[0][q] if (pm > 0) else xipm[1][q]


def xi_pm_tomo_row(pm: int, nt: int, ni: int, nj: int, limber: int) -> np.ndarray:
    """Not in the C: xi_pm_tomo of one source pair for every angular bin, as an array. One call of xi_pm_tomo for bin
    nt (its checks, and its tables' update when a cache key changed), then the pair's row of the same table, so
    entry i is the value xi_pm_tomo(pm, i, ni, nj, limber) returns.

    pm, ni, nj, limber: as xi_pm_tomo's; nt: the bin of the one call (any valid bin).
    Returns a copy of the row, length Ntable.Ntheta.
    """
    xi_pm_tomo(pm, nt, ni, nj, limber)
    q = redshift_spline.N_shear(ni, nj)*structs.Ntable.Ntheta
    return np.array(_xi_pm_tomo_xipm[0 if pm > 0 else 1][q:q + structs.Ntable.Ntheta], dtype=np.float64)


@accel.njit
def _xi_pm_tomo_kernels_nb(Ntheta, lmin, LMAX, xmin, xmax, Pmin, Pmax, dPmin, dPmax, Glp, Glm):
    """Numba kernel of xi_pm_tomo's loop over (i, l) that builds the bin-averaged kernels Gl_+ and Gl_-, in the plain
    loop's expressions (integer factors as Python ints, then made doubles where the plain loop's are).

    Parameters: Ntheta, lmin, LMAX; xmin, xmax [Ntheta]; Pmin, Pmax, dPmin, dPmax [Ntheta][LMAX+1]; Glp, Glm
        [Ntheta][LMAX], written at l = lmin..LMAX-1.
    Returns: nothing.
    """
    for i in range(Ntheta):
        for l in range(lmin, LMAX):
            Glp[i, l] = (2.*l+1)/(2.*math.pi*l*l*(l+1)*(l+1))*(
                -l*(l-1.)/2*(l+2./(2*l+1)) * (Pmin[i, l-1]-Pmax[i, l-1])
                - l*(l-1.)*(2.-l)/2 * (xmin[i]*Pmin[i, l]-xmax[i]*Pmax[i, l])
                + l*(l-1.)/(2.*l+1) * (Pmin[i, l+1]-Pmax[i, l+1])
                + (4-l)*(dPmin[i, l]-dPmax[i, l])
                + (l+2)*(xmin[i]*dPmin[i, l-1] - xmax[i]*dPmax[i, l-1] - Pmin[i, l-1] + Pmax[i, l-1])
                + 2*(l-1)*(xmin[i]*dPmin[i, l] - xmax[i]*dPmax[i, l] - Pmin[i, l] + Pmax[i, l])
                - 2*(l+2)*(dPmin[i, l-1]-dPmax[i, l-1])
            )/(xmin[i]-xmax[i])

            Glm[i, l] = (2.*l+1)/(2.*math.pi*l*l*(l+1)*(l+1))*(
                -l*(l-1.)/2*(l+2./(2*l+1)) * (Pmin[i, l-1]-Pmax[i, l-1])
                - l*(l-1.)*(2.-l)/2 * (xmin[i]*Pmin[i, l]-xmax[i]*Pmax[i, l])
                + l*(l-1.)/(2.*l+1) * (Pmin[i, l+1]-Pmax[i, l+1])
                + (4-l)*(dPmin[i, l]-dPmax[i, l])
                + (l+2)*(xmin[i]*dPmin[i, l-1] - xmax[i]*dPmax[i, l-1] - Pmin[i, l-1] + Pmax[i, l-1])
                - 2*(l-1)*(xmin[i]*dPmin[i, l] - xmax[i]*dPmax[i, l] - Pmin[i, l] + Pmax[i, l])
                + 2*(l+2)*(dPmin[i, l-1]-dPmax[i, l-1])
            )/(xmin[i]-xmax[i])


# ---------------------------------------------------------------------------
# Galaxy-shear (tangential shear) real-space two-point correlation function
# gamma_t(theta) with bin-averaged Hankel transform.
#
# Computes gamma_t by summing the galaxy-shear angular power spectrum C_l^gs
# against a bin-averaged Legendre polynomial kernel Pl:
#
#   gamma_t(theta_i) = sum_l Pl(i,l) * C_l^gs
#
# The kernel Pl is the bin average of the associated Legendre polynomial
# P_l^2(cos(theta)) (spin-2 field x spin-0 field), in closed form from
# the Legendre polynomials P_{l-1}, P_l, P_{l+1} at the bin edges
# (Friedrich et al. 2021, arXiv:2012.08568, appendix on bin averaging).
#
# The C_l array is filled via two paths depending on the limber flag:
#   limber = 1: full Limber approximation
#     1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
#        C_gs_tomo_limber_nointerp_batch
#     2. High-ell (l = LMIN_tab..LMAX-1): interpolation of the cached
#        log-spaced table via C_gs_tomo_limber_fill (AVX2 gather)
#   limber = 0: the non-Limber C_gs_tomo for l < LMAX_NOLIMBER (it already
#     continues converged pairs with the Limber values), then
#     C_gs_tomo_limber_fill for l = LMAX_NOLIMBER..LMAX-1
# The data vector selects the path with like.adopt_limber[LIMBER_GS] (yaml key
# adopt_limber_gs; 1 by default).
#
# The final Hankel sum is SIMD-vectorized via #pragma omp simd.
#
# Only lens-source pairs with redshift overlap contribute (test_zoverlap);
# non-overlapping pairs return 0.
#
# Cache invalidation:
# recomputes when cosmology, photo-z (shear or clustering),
# IA, redshift distributions, Ntable, galaxy bias parameters, or the limber
# flag change. The flag is part of the cache key so that one process can
# switch between the two paths (the projects'
# tests/data_vector/test_nonlimber_ggl.py do).
# ---------------------------------------------------------------------------

# Static locals (C lines 1142-1147).
_w_gammat_tomo_Pl = None
_w_gammat_tomo_w_vec = None
_w_gammat_tomo_Cl = None
_w_gammat_tomo_lnell = None
_w_gammat_tomo_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_w_gammat_tomo_cache_limber = -1  # limber flag the cached w_vec was built with


def w_gammat_tomo(nt: int, ni: int, nj: int, limber: int) -> float:
    """gamma_t of lens bin ni and source bin nj in angular bin nt, from cached tables of every pair and bin.

    Translates: cosmolike/cosmo2D.c#w_gammat_tomo (3ab49b0)

    nt: angular bin index (0..Ntable.Ntheta-1); ni: lens redshift bin; nj: source redshift bin; limber: 1 for full
    Limber; 0 for non-Limber below LMAX_NOLIMBER.
    Returns gamma_t(theta_nt) for the (ni, nj) pair; 0 for a pair excluded by test_zoverlap.
    """
    global _w_gammat_tomo_Pl, _w_gammat_tomo_w_vec, _w_gammat_tomo_Cl, _w_gammat_tomo_lnell
    global _w_gammat_tomo_cache_limber
    cache = _w_gammat_tomo_cache

    # The checks (C lines 1149-1158).
    if 0 == structs.Ntable.Ntheta:
        log.log_fatal("Ntable.Ntheta not initialized")
        raise SystemExit(1)

    NSIZE = structs.tomo.ggl_Npowerspectra
    if NSIZE <= 0:
        log.log_fatal("ggl requested but tomo.ggl_Npowerspectra == %d", NSIZE)
        raise SystemExit(1)

    # The geometry tier: lnell, the arrays, and P_l at the bin edges (C lines 1160-1208).
    # `cosmolike/cosmo2D.c`, suspected bug 1: the arrays are sized by tomo.ggl_Npowerspectra but rebuilt only when
    # Ntable.random changes.
    if (_w_gammat_tomo_Pl is None or
            _w_gammat_tomo_w_vec is None or
            _w_gammat_tomo_Cl is None or
            basics.fdiff2(cache[6], structs.Ntable.random)):
        lmin = 1

        if _w_gammat_tomo_lnell is not None:
            # free(lnell): nothing in Python
            _w_gammat_tomo_lnell = None
        _w_gammat_tomo_lnell = basics.malloc1d(structs.Ntable.LMAX + 1)
        lnell = _w_gammat_tomo_lnell
        for l in range(1, structs.Ntable.LMAX + 1):
            lnell[l] = math.log(float(l))

        if _w_gammat_tomo_Pl is not None:
            # free(Pl): nothing in Python
            _w_gammat_tomo_Pl = None
        _w_gammat_tomo_Pl = basics.malloc2d(structs.Ntable.Ntheta, structs.Ntable.LMAX)
        Pl = _w_gammat_tomo_Pl

        if _w_gammat_tomo_w_vec is not None:
            # free(w_vec): nothing in Python
            _w_gammat_tomo_w_vec = None
        _w_gammat_tomo_w_vec = basics.calloc1d(NSIZE*structs.Ntable.Ntheta)

        P = basics.malloc3d(2, structs.Ntable.Ntheta, structs.Ntable.LMAX + 1)
        Pmin = P[0]; Pmax = P[1]

        xmin = np.empty(structs.Ntable.Ntheta)  # double xmin[Ntable.Ntheta]
        xmax = np.empty(structs.Ntable.Ntheta)  # double xmax[Ntable.Ntheta]
        for i in range(structs.Ntable.Ntheta):
            # Cocoa: dont thread (init of static variables inside set_bin_average)
            r = basics.set_bin_average(i, 0)
            xmin[i] = r.xmin
            xmax[i] = r.xmax

        # OpenMP: parallel for collapse(2) over (i, l), schedule(static) (C line 1197)
        if accel.USE_NUMBA:  # the same values, copied from set_bin_average's table (built by the calls above)
            basics._set_bin_average_rows(structs.Ntable.Ntheta, structs.Ntable.LMAX, Pmin, Pmax, None, None)
        else:
            for i in range(structs.Ntable.Ntheta):
                for l in range(structs.Ntable.LMAX + 1):
                    r = basics.set_bin_average(i, l)
                    Pmin[i][l] = r.Pmin
                    Pmax[i][l] = r.Pmax
        for i in range(structs.Ntable.Ntheta):
            for l in range(lmin):
                Pl[i][l] = 0.0
        # -----------------------------------------------------------------------
        # Bin-averaged Hankel transform kernel Pl for gamma_t(theta)
        # (tangential shear).
        #
        # MOTIVATION:
        #   The code evaluates the galaxy-shear (GGL) correlation function as
        #     gamma_t(theta) = sum_l (2l+1)/(4pi*l*(l+1)) * C_l^gs
        #                      * P_l^2(cos(theta))
        #   where P_l^2(x) is the associated Legendre polynomial of degree l,
        #   order 2. With P_l^2 = sqrt((l+2)!/(l-2)!) d^l_{20}, this kernel is
        #   (2l+1)/(4pi) d^l_{20} times sqrt((l-1)(l+2)/[l(l+1)]), which -> 1
        #   at large l. The C_l^gs summed against it carries
        #   sqrt((l-1)l(l+1)(l+2)) on its source leg (over (l+1/2)^2 in the
        #   ell_prefactor2 of C_gs_tomo_limber_work, over k^2 in the F_src of
        #   C_gs_tomo): relative to the d^l_{20} sum, the code applies both.
        #
        #   As with xi_pm, the kernel is bin-averaged over [theta_min, theta_max]:
        #
        #     Pl(i,l) = 1/(xmin - xmax) * integral_{xmax}^{xmin} kernel_l(x) dx
        #
        #   where xmin = cos(theta_min), xmax = cos(theta_max)
        #   (set_bin_average's convention: min/max track the theta edges,
        #   so xmin > xmax numerically).
        #
        # ANALYTIC BIN INTEGRATION:
        #   The associated Legendre polynomial of order 2 is
        #     P_l^2(x) = (1-x^2) * P_l''(x),
        #   and Legendre's differential equation turns that into first
        #   derivatives and below:
        #     (1-x^2) P_l''(x) = 2x P_l'(x) - l(l+1) P_l(x).
        #   Integrating with
        #     integral x*P_l'(x) dx = x*P_l - integral P_l dx
        #     integral P_l(x) dx    = [P_{l+1} - P_{l-1}] / (2l+1)
        #   and regrouping with (2l+1)*x*P_l = (l+1)*P_{l+1} + l*P_{l-1}
        #   gives the antiderivative in the form the code uses:
        #
        #     integral P_l^2(x) dx = (l+2/(2l+1)) * P_{l-1}(x)
        #                          + (2-l) * x * P_l(x)
        #                          - 2/(2l+1) * P_{l+1}(x)
        #
        #   The bin-averaged kernel is then the difference of these
        #   antiderivatives evaluated at the two bin edges, divided by
        #   (xmin - xmax).
        #
        # NOTATION:
        #   Pmin[i][l] = P_l(xmin[i])       Pmax[i][l] = P_l(xmax[i])
        #   xmin[i] = cos(theta_min)        xmax[i] = cos(theta_max)
        #   (xmin - xmax) in denominator = bin width in cos(theta), positive
        #
        # PREFACTOR:
        #   (2l+1) / (4*pi*l*(l+1))
        #   = [(2l+1)/(4*pi)] * [1/(l*(l+1))]
        #     ~~~~~~~~~~~~~~~~   ~~~~~~~~~~~~~~
        #     Legendre norm       1/[l(l+1)] (see MOTIVATION)
        # -----------------------------------------------------------------------
        # The kernel (C lines 1265-1273).
        # Question (see the page, question 1): with the spin factor of C_l^gs, the code applies both factors.
        # OpenMP: parallel for collapse(2) over (i, l), schedule(static) (C line 1265)
        if accel.USE_NUMBA:  # the Numba kernel of the loop below (accel.py)
            _w_gammat_tomo_kernel_nb(structs.Ntable.Ntheta, lmin, structs.Ntable.LMAX, xmin, xmax, Pmin, Pmax, Pl)
        else:
            for i in range(structs.Ntable.Ntheta):
                for l in range(lmin, structs.Ntable.LMAX):
                    Pl[i][l] = ((2.*l+1)/(4.*math.pi*l*(l+1)*(xmin[i]-xmax[i]))
                                * ((l+2./(2*l+1.))*(Pmin[i][l-1]-Pmax[i][l-1])
                                   + (2-l)*(xmin[i]*Pmin[i][l]-xmax[i]*Pmax[i][l])
                                   - 2./(2*l+1.)*(Pmin[i][l+1]-Pmax[i][l+1])))

        # free(P): nothing in Python
        P = None
        # The C_l array (C lines 1276-1277).
        if _w_gammat_tomo_Cl is not None:
            # free(Cl): nothing in Python
            _w_gammat_tomo_Cl = None
        _w_gammat_tomo_Cl = basics.malloc2d(NSIZE, structs.Ntable.LMAX)

    Pl = _w_gammat_tomo_Pl
    w_vec = _w_gammat_tomo_w_vec
    Cl = _w_gammat_tomo_Cl
    lnell = _w_gammat_tomo_lnell

    # The physics tier: C_l at every integer l and the Legendre sums (C lines 1280-1327).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_shear) or
            basics.fdiff2(cache[2], structs.nuisance.random_photoz_clustering) or
            basics.fdiff2(cache[3], structs.nuisance.random_ia) or
            basics.fdiff2(cache[4], structs.redshift.random_shear) or
            basics.fdiff2(cache[5], structs.redshift.random_clustering) or
            basics.fdiff2(cache[6], structs.Ntable.random) or
            basics.fdiff2(cache[7], structs.nuisance.random_galaxy_bias) or
            _w_gammat_tomo_cache_limber != limber):
        lmin = 1
        for i in range(NSIZE):
            for l in range(lmin):
                Cl[i][l] = 0.0

        # init static vars. ZL(nz)/ZS(nz) (redshift_spline.c) map the flat
        # ggl pair index nz = 0..ggl_Npowerspectra-1 to its lens and source
        # bins; N_ggl(ni, nj) below is the inverse map (-1 for pairs the
        # data vector excludes).
        C_gs_tomo_limber(float(structs.limits.LMIN_tab) + 1, redshift_spline.ZL(0), redshift_spline.ZS(0))  # (void)
        if 1 == limber:
            C_gs_tomo_limber_nointerp_batch(lmin, structs.limits.LMIN_tab, NSIZE, Cl)
            # OpenMP: parallel for over nz, schedule(static) (C line 1304)
            fill_nb = accel.USE_NUMBA and isinstance(Cl, np.ndarray)  # the Numba kernel of the fills below, every
            if fill_nb:                                                  # pair in one call (accel.py)
                _limber_fill_interp_rows_nb(NSIZE, accel.rows_2d(gs_.tab, NSIZE, gs_.nell),
                                            Cl, structs.limits.LMIN_tab,
                                            structs.Ntable.LMAX, lnell, gs_.lim[0], 1.0/gs_.lim[2],
                                            gs_.nell)
            for nz in range(0 if fill_nb else NSIZE):
                C_gs_tomo_limber_fill(nz, structs.limits.LMIN_tab, structs.Ntable.LMAX, lnell, Cl[nz])
        else:
            tolerance = 0.01
            C_gs_tomo(Cl, tolerance)
            # OpenMP: parallel for over nz, schedule(static) (C line 1312)
            fill_nb = accel.USE_NUMBA and isinstance(Cl, np.ndarray)  # the Numba kernel of the fills below, every
            if fill_nb:                                                  # pair in one call (accel.py)
                _limber_fill_interp_rows_nb(NSIZE, accel.rows_2d(gs_.tab, NSIZE, gs_.nell),
                                            Cl, structs.limits.LMAX_NOLIMBER,
                                            structs.Ntable.LMAX, lnell, gs_.lim[0], 1.0/gs_.lim[2],
                                            gs_.nell)
            for nz in range(0 if fill_nb else NSIZE):  # LIMBER PART
                C_gs_tomo_limber_fill(nz, structs.limits.LMAX_NOLIMBER, structs.Ntable.LMAX, lnell, Cl[nz])
        legendre_sums(NSIZE, structs.Ntable.Ntheta, lmin, structs.Ntable.LMAX, Pl, Cl, w_vec)
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_shear
        cache[2] = structs.nuisance.random_photoz_clustering
        cache[3] = structs.nuisance.random_ia
        cache[4] = structs.redshift.random_shear
        cache[5] = structs.redshift.random_clustering
        cache[6] = structs.Ntable.random
        cache[7] = structs.nuisance.random_galaxy_bias
        _w_gammat_tomo_cache_limber = limber

    # ---------------------------------------------------------------------------
    # The read (C lines 1328-1352).
    if nt < 0 or nt > structs.Ntable.Ntheta - 1:
        log.log_fatal("error in selecting bin number nt = %d (max %d)", nt, structs.Ntable.Ntheta)
        raise SystemExit(1)
    if (ni < 0 or
            ni > structs.redshift.clustering_nbin - 1 or
            nj < 0 or
            nj > structs.redshift.shear_nbin - 1):
        log.log_fatal("error in selecting bin number (ni, nj) = [%d,%d]", ni, nj)
        raise SystemExit(1)

    if redshift_spline.test_zoverlap(ni, nj):
        q = redshift_spline.N_ggl(ni, nj)*structs.Ntable.Ntheta + nt
        if q < 0 or q > NSIZE*structs.Ntable.Ntheta - 1:
            log.log_fatal("internal logic error in selecting bin number")
            raise SystemExit(1)
        return w_vec[q]
    else:
        return 0.0


def w_gammat_tomo_row(nt: int, ni: int, nj: int, limber: int) -> np.ndarray:
    """Not in the C: w_gammat_tomo of one lens-source pair for every angular bin, as an array. One call of
    w_gammat_tomo for bin nt (its checks, and its tables' update when a cache key changed), then the pair's row of
    the same table, or zeros for a pair excluded by test_zoverlap, so entry i is the value
    w_gammat_tomo(i, ni, nj, limber) returns.

    ni, nj, limber: as w_gammat_tomo's; nt: the bin of the one call (any valid bin).
    Returns a copy of the row, length Ntable.Ntheta.
    """
    w_gammat_tomo(nt, ni, nj, limber)
    if redshift_spline.test_zoverlap(ni, nj):
        q = redshift_spline.N_ggl(ni, nj)*structs.Ntable.Ntheta
        return np.array(_w_gammat_tomo_w_vec[q:q + structs.Ntable.Ntheta], dtype=np.float64)
    return np.zeros(structs.Ntable.Ntheta)


@accel.njit
def _w_gammat_tomo_kernel_nb(Ntheta, lmin, LMAX, xmin, xmax, Pmin, Pmax, Pl):
    """Numba kernel of w_gammat_tomo's loop over (i, l) that builds the bin-averaged kernel of gamma_t, in the plain
    loop's expression.

    Parameters: Ntheta, lmin, LMAX; xmin, xmax [Ntheta]; Pmin, Pmax [Ntheta][LMAX+1]; Pl [Ntheta][LMAX], written at
        l = lmin..LMAX-1.
    Returns: nothing.
    """
    for i in range(Ntheta):
        for l in range(lmin, LMAX):
            Pl[i, l] = ((2.*l+1)/(4.*math.pi*l*(l+1)*(xmin[i]-xmax[i]))
                        * ((l+2./(2*l+1.))*(Pmin[i, l-1]-Pmax[i, l-1])
                           + (2-l)*(xmin[i]*Pmin[i, l]-xmax[i]*Pmax[i, l])
                           - 2./(2*l+1.)*(Pmin[i, l+1]-Pmax[i, l+1])))


# ---------------------------------------------------------------------------
# Galaxy clustering real-space two-point correlation function w(theta) with
# bin-averaged Hankel transform.
#
# Computes w(theta) by summing the galaxy clustering angular power spectrum
# C_l^gg against a bin-averaged Legendre polynomial kernel Pl:
#
#   w(theta_i) = sum_l Pl(i,l) * C_l^gg
#
# The kernel Pl encodes the bin-averaged P_l(cos(theta)) projection
# (spin-0 x spin-0), computed from Legendre polynomials at the bin edges.
#
# The C_l array is filled via two paths depending on the limber flag:
#   limber = 1: full Limber approximation
#     1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
#        C_gg_tomo_limber_nointerp_batch
#     2. High-ell (l = LMIN_tab..LMAX-1): C_gg_tomo_limber_fill
#   limber = 0: non-Limber FFTLog (C_cl_tomo) for l < LMAX_NOLIMBER,
#     then Limber fill for l >= LMAX_NOLIMBER
# The data vector selects the path with like.adopt_limber[LIMBER_GG] (yaml key
# adopt_limber_gg; 0 by default in the real-space projects).
#
# Only auto-correlations (ni = nj) are supported.
#
# Cache invalidation:
# recomputes when cosmology, clustering photo-z,
# clustering redshift distribution, Ntable, galaxy bias, the source
# n(z) (with magnification it sets the lens range), or the limber
# flag change. The flag is part of the cache key so that one process can
# switch between the two paths (the projects'
# tests/data_vector/test_nonlimber_gg.py do).
# ---------------------------------------------------------------------------

# Static locals (C lines 1402-1407).
_w_gg_tomo_Pl = None
_w_gg_tomo_w_vec = None
_w_gg_tomo_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_w_gg_tomo_Cl = None
_w_gg_tomo_lnell = None
_w_gg_tomo_cache_limber = -1  # limber flag the cached w_vec was built with


def w_gg_tomo(nt: int, ni: int, nj: int, limber: int) -> float:
    """w(theta) of the lens auto pair (ni, ni) in angular bin nt, from cached tables of every bin.

    Translates: cosmolike/cosmo2D.c#w_gg_tomo (3ab49b0)

    nt: angular bin index (0..Ntable.Ntheta-1); ni: first lens redshift bin; nj: second lens redshift bin (must equal
    ni); limber: 1 for full Limber; 0 for non-Limber below LMAX_NOLIMBER.
    Returns w(theta_nt) for the auto pair (ni, ni).
    """
    global _w_gg_tomo_Pl, _w_gg_tomo_w_vec, _w_gg_tomo_Cl, _w_gg_tomo_lnell, _w_gg_tomo_cache_limber
    cache = _w_gg_tomo_cache

    # The checks (C lines 1409-1418).
    if 0 == structs.Ntable.Ntheta:
        log.log_fatal("Ntable.Ntheta not initialized")
        raise SystemExit(1)

    NSIZE = structs.tomo.clustering_Npowerspectra
    if NSIZE <= 0:
        log.log_fatal("wgg requested but tomo.clustering_Npowerspectra = %d", NSIZE)
        raise SystemExit(1)

    # The geometry tier: lnell, the arrays, and P_l at the bin edges (C lines 1420-1468).
    # `cosmolike/cosmo2D.c`, suspected bug 1: the arrays are sized by tomo.clustering_Npowerspectra but rebuilt only
    # when Ntable.random changes.
    if (_w_gg_tomo_Pl is None or
            _w_gg_tomo_w_vec is None or
            _w_gg_tomo_Cl is None or
            basics.fdiff2(cache[3], structs.Ntable.random)):
        lmin = 1

        if _w_gg_tomo_lnell is not None:
            # free(lnell): nothing in Python
            _w_gg_tomo_lnell = None
        _w_gg_tomo_lnell = basics.malloc1d(structs.Ntable.LMAX + 1)
        lnell = _w_gg_tomo_lnell
        for l in range(1, structs.Ntable.LMAX + 1):
            lnell[l] = math.log(float(l))

        if _w_gg_tomo_Pl is not None:
            # free(Pl): nothing in Python
            _w_gg_tomo_Pl = None
        _w_gg_tomo_Pl = basics.malloc2d(structs.Ntable.Ntheta, structs.Ntable.LMAX)
        Pl = _w_gg_tomo_Pl
        if _w_gg_tomo_w_vec is not None:
            # free(w_vec): nothing in Python
            _w_gg_tomo_w_vec = None
        _w_gg_tomo_w_vec = basics.calloc1d(NSIZE*structs.Ntable.Ntheta)

        P = basics.malloc3d(2, structs.Ntable.Ntheta, structs.Ntable.LMAX + 1)
        Pmin = P[0]; Pmax = P[1]

        xmin = np.empty(structs.Ntable.Ntheta)  # double xmin[Ntable.Ntheta]
        xmax = np.empty(structs.Ntable.Ntheta)  # double xmax[Ntable.Ntheta]
        for i in range(structs.Ntable.Ntheta):
            # Cocoa: dont thread (init of static variables inside set_bin_average)
            r = basics.set_bin_average(i, 0)
            xmin[i] = r.xmin
            xmax[i] = r.xmax

        # OpenMP: parallel for collapse(2) over (i, l), schedule(static) (C line 1456)
        if accel.USE_NUMBA:  # the same values, copied from set_bin_average's table (built by the calls above)
            basics._set_bin_average_rows(structs.Ntable.Ntheta, structs.Ntable.LMAX, Pmin, Pmax, None, None)
        else:
            for i in range(structs.Ntable.Ntheta):
                for l in range(structs.Ntable.LMAX + 1):
                    r = basics.set_bin_average(i, l)
                    Pmin[i][l] = r.Pmin
                    Pmax[i][l] = r.Pmax

        for i in range(structs.Ntable.Ntheta):
            for l in range(lmin):
                Pl[i][l] = 0.0
        # -----------------------------------------------------------------------
        # Bin-averaged Hankel transform kernel Pl for w(theta) (galaxy clustering).
        #
        # MOTIVATION:
        #   The galaxy clustering correlation function is:
        #     w(theta) = sum_l (2l+1)/(4*pi) * C_l^gg * P_l(cos(theta))
        #   where P_l(x) is the ordinary Legendre polynomial (spin-0 x spin-0,
        #   no 1/[l(l+1)] prefactor unlike the shear probes).
        #
        #   Bin-averaging over [theta_min, theta_max]:
        #
        #     Pl(i,l) = 1/(xmin - xmax) * integral_{xmax}^{xmin} P_l(x) dx
        #
        # ANALYTIC BIN INTEGRATION:
        #   The Legendre recurrence relation gives a closed-form antiderivative:
        #
        #     integral P_l(x) dx = [P_{l+1}(x) - P_{l-1}(x)] / (2l+1)
        #
        #   The bin-averaged kernel is the difference at the two bin edges:
        #
        #     Pl(i,l) = [P_{l+1}(xmin) - P_{l+1}(xmax) - P_{l-1}(xmin) + P_{l-1}(xmax)]
        #               / [(2l+1) * (xmin - xmax)]
        #
        #   The (2l+1) from the antiderivative cancels with the (2l+1)/(4*pi)
        #   prefactor from the Legendre expansion, leaving just 1/(4*pi) as the
        #   overall normalization.
        #
        # NOTATION:
        #   Pmin[i][l] = P_l(xmin[i])       Pmax[i][l] = P_l(xmax[i])
        #   xmin[i] = cos(theta_min)        xmax[i] = cos(theta_max)
        #   (xmin - xmax) in denominator = bin width in cos(theta), positive
        # -----------------------------------------------------------------------
        # The kernel (C lines 1502-1509).
        # OpenMP: parallel for collapse(2) over (i, l), schedule(static) (C line 1502)
        if accel.USE_NUMBA:  # the Numba kernel of the loop below (accel.py)
            _w_gg_tomo_kernel_nb(structs.Ntable.Ntheta, lmin, structs.Ntable.LMAX, xmin, xmax, Pmin, Pmax, Pl)
        else:
            for i in range(structs.Ntable.Ntheta):
                for l in range(lmin, structs.Ntable.LMAX):
                    tmp = (1.0/(xmin[i] - xmax[i]))*(1. / (4.0 * math.pi))
                    Pl[i][l] = tmp*(Pmin[i][l + 1] - Pmax[i][l + 1]
                                    - Pmin[i][l - 1] + Pmax[i][l - 1])

        # free(P): nothing in Python
        P = None

        # The C_l array (C lines 1513-1516).
        if _w_gg_tomo_Cl is not None:
            # free(Cl): nothing in Python
            _w_gg_tomo_Cl = None
        _w_gg_tomo_Cl = basics.malloc2d(NSIZE, structs.Ntable.LMAX)

    Pl = _w_gg_tomo_Pl
    w_vec = _w_gg_tomo_w_vec
    Cl = _w_gg_tomo_Cl
    lnell = _w_gg_tomo_lnell

    # The physics tier: C_l at every integer l and the Legendre sums (C lines 1519-1571).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_clustering) or
            basics.fdiff2(cache[2], structs.redshift.random_clustering) or
            basics.fdiff2(cache[3], structs.Ntable.random) or
            basics.fdiff2(cache[4], structs.nuisance.random_galaxy_bias) or
            # redshift.random_shear: with magnification bias on, amax_lens
            # (redshift_spline.c) ends the lens range at the source z_min,
            # so a new source n(z) alone moves these integrals
            basics.fdiff2(cache[5], structs.redshift.random_shear) or
            _w_gg_tomo_cache_limber != limber):
        lmin = 1
        for i in range(NSIZE):
            for l in range(lmin):
                Cl[i][l] = 0.0
        C_gg_tomo_limber(float(structs.limits.LMIN_tab) + 1, 0, 0)  # (void) init static vars
        if 1 == limber:
            C_gg_tomo_limber_nointerp_batch(lmin, structs.limits.LMIN_tab, NSIZE, Cl)
            # OpenMP: parallel for over nz, schedule(static) (C line 1539)
            fill_nb = accel.USE_NUMBA and isinstance(Cl, np.ndarray)  # the Numba kernel of the fills below, every
            if fill_nb:                                                  # pair in one call (accel.py)
                _limber_fill_interp_rows_nb(NSIZE, accel.rows_2d(gg_.tab, NSIZE, gg_.nell),
                                            Cl, structs.limits.LMIN_tab,
                                            structs.Ntable.LMAX, lnell, gg_.lim[0], 1.0/gg_.lim[2],
                                            gg_.nell)
            for nz in range(0 if fill_nb else NSIZE):
                C_gg_tomo_limber_fill(nz, structs.limits.LMIN_tab, structs.Ntable.LMAX, lnell, Cl[nz])
        else:
            # Switch-to-Limber tolerance of the non-Limber gg path. The
            # per-bin early exit of C_cl_tomo hands the multipoles above its
            # switch point l_s to the Limber table while the exact C_l still
            # differs from Limber by up to the tolerance. That difference is
            # real beyond-Limber and RSD power (it scales as the extended-
            # Limber correction (chi0/sigma_chi)^2/(l + 0.5)^2 of each lens
            # kernel), so the tolerance bounds a physical modeling step at
            # l_s, not a numerical one: at 0.01 the step reaches 0.25-0.96%
            # of C_l at l_s = 32-80 (lsst_y1) and l_s = 32-112 (des_y3).
            # 0.002 keeps the step at the size of the residual the split
            # itself leaves at l = 149, at roughly twice the FFTLog cost.
            tolerance = 0.002
            # Not in the C: settings.cosmolike_version "dc1" restores the June 2025 tolerance, 0.01 (before 8b3ec5a).
            if settings.is_dc1():
                tolerance = 0.01
            C_cl_tomo(Cl, tolerance)
            # OpenMP: parallel for over nz, schedule(static) (C line 1558)
            fill_nb = accel.USE_NUMBA and isinstance(Cl, np.ndarray)  # the Numba kernel of the fills below, every
            if fill_nb:                                                  # pair in one call (accel.py)
                _limber_fill_interp_rows_nb(NSIZE, accel.rows_2d(gg_.tab, NSIZE, gg_.nell),
                                            Cl, structs.limits.LMAX_NOLIMBER,
                                            structs.Ntable.LMAX, lnell, gg_.lim[0], 1.0/gg_.lim[2],
                                            gg_.nell)
            for nz in range(0 if fill_nb else NSIZE):  # LIMBER PART
                C_gg_tomo_limber_fill(nz, structs.limits.LMAX_NOLIMBER, structs.Ntable.LMAX, lnell, Cl[nz])
        legendre_sums(NSIZE, structs.Ntable.Ntheta, lmin, structs.Ntable.LMAX, Pl, Cl, w_vec)
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_clustering
        cache[2] = structs.redshift.random_clustering
        cache[3] = structs.Ntable.random
        cache[4] = structs.nuisance.random_galaxy_bias
        cache[5] = structs.redshift.random_shear
        _w_gg_tomo_cache_limber = limber

    # The read (C lines 1573-1593).
    if nt < 0 or nt > structs.Ntable.Ntheta - 1:
        log.log_fatal("error in selecting bin number nt = %d (max %d)", nt, structs.Ntable.Ntheta)
        raise SystemExit(1)
    if (ni < 0 or
            ni > structs.redshift.clustering_nbin - 1 or
            nj < 0 or
            nj > structs.redshift.clustering_nbin - 1):
        log.log_fatal("error in selecting bin number (ni,nj) = [%d,%d]", ni, nj); raise SystemExit(1)
    if ni != nj:
        log.log_fatal("ni != nj tomography not supported"); raise SystemExit(1)
    q = ni * structs.Ntable.Ntheta + nt
    if q < 0 or q > NSIZE*structs.Ntable.Ntheta - 1:
        log.log_fatal("internal logic error in selecting bin number")
        raise SystemExit(1)
    return w_vec[q]


@accel.njit
def _w_gg_tomo_kernel_nb(Ntheta, lmin, LMAX, xmin, xmax, Pmin, Pmax, Pl):
    """Numba kernel of w_gg_tomo's loop over (i, l) that builds the bin-averaged kernel of w, in the plain loop's
    expression.

    Parameters: Ntheta, lmin, LMAX; xmin, xmax [Ntheta]; Pmin, Pmax [Ntheta][LMAX+1]; Pl [Ntheta][LMAX], written at
        l = lmin..LMAX-1.
    Returns: nothing.
    """
    for i in range(Ntheta):
        for l in range(lmin, LMAX):
            tmp = (1.0/(xmin[i] - xmax[i]))*(1. / (4.0 * math.pi))
            Pl[i, l] = tmp*(Pmin[i, l + 1] - Pmax[i, l + 1]
                            - Pmin[i, l - 1] + Pmax[i, l - 1])


# ---------------------------------------------------------------------------
# Galaxy-CMB lensing real-space two-point correlation function with
# bin-averaged Hankel transform.
#
# Computes the cross-correlation between the galaxy density field and the
# CMB convergence map by summing C_l^gk against a bin-averaged Legendre
# polynomial kernel (same kernel as w_gg - spin-0 x spin-0):
#
#   w_gk(theta_i) = sum_l Pl(i,l) * C_l^gk
#
# The C_l array is filled in two stages:
#   1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
#      C_gk_tomo_limber_nointerp_batch
#   2. High-ell (l = LMIN_tab..LMAX-1): interpolation of the cached
#      log-spaced table via C_gk_tomo_limber_fill (AVX2 gather)
# and then multiplied by the CMB filter cmbf[l] = beam_cmb(l), times
# w_pixel(l) when cmb.healpixwin_ncls > 0.
#
# No intrinsic alignment contribution: neither field is a galaxy shape
# (galaxy density x CMB convergence). One lens bin index only (no source
# bin - the CMB is a single source plane).
#
# Cache invalidation:
# recomputes when cosmology, clustering photo-z,
# clustering redshift distribution, Ntable, galaxy bias, the source
# n(z) (with magnification it sets the lens range), or the CMB
# configuration (cmb.random) change.
# ---------------------------------------------------------------------------

# Static locals (C lines 1637-1642).
_w_gk_tomo_Pl = None
_w_gk_tomo_w_vec = None
_w_gk_tomo_Cl = None
_w_gk_tomo_cmbf = None  # CMB filter
_w_gk_tomo_lnell = None
_w_gk_tomo_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)


def w_gk_tomo(nt: int, ni: int, limber: int) -> float:
    """w_gk(theta) of lens bin ni against CMB lensing in angular bin nt, from cached tables of every bin.

    Translates: cosmolike/cosmo2D.c#w_gk_tomo (3ab49b0)

    nt: angular bin index (0..Ntable.Ntheta-1); ni: lens redshift bin; limber: 1 for full Limber (only supported
    option; 0 exits with error).
    Returns w_gk(theta_nt) for lens bin ni.
    """
    global _w_gk_tomo_Pl, _w_gk_tomo_w_vec, _w_gk_tomo_Cl, _w_gk_tomo_cmbf, _w_gk_tomo_lnell
    cache = _w_gk_tomo_cache

    # The checks (C lines 1645-1654).
    if 0 == structs.Ntable.Ntheta:
        log.log_fatal("Ntable.Ntheta not initialized")
        raise SystemExit(1)

    NSIZE = structs.redshift.clustering_nbin
    if NSIZE <= 0:
        log.log_fatal("wgk requested but redshift.clustering_nbin = %d", NSIZE)
        raise SystemExit(1)

    # The geometry tier: the arrays, lnell, and P_l at the bin edges (C lines 1656-1704).
    # `cosmolike/cosmo2D.c`, suspected bug 1: the arrays are sized by redshift.clustering_nbin but rebuilt only when
    # Ntable.random changes.
    if (_w_gk_tomo_Pl is None or
            _w_gk_tomo_w_vec is None or
            _w_gk_tomo_Cl is None or
            basics.fdiff2(cache[3], structs.Ntable.random)):
        if _w_gk_tomo_Pl is not None: _w_gk_tomo_Pl = None  # free(Pl): nothing in Python
        _w_gk_tomo_Pl = basics.malloc2d(structs.Ntable.Ntheta, structs.Ntable.LMAX)
        Pl = _w_gk_tomo_Pl

        if _w_gk_tomo_w_vec is not None: _w_gk_tomo_w_vec = None  # free(w_vec): nothing in Python
        _w_gk_tomo_w_vec = basics.calloc1d(NSIZE*structs.Ntable.Ntheta)

        if _w_gk_tomo_cmbf is not None: _w_gk_tomo_cmbf = None  # free(cmbf): nothing in Python
        _w_gk_tomo_cmbf = basics.malloc1d(structs.Ntable.LMAX)  # CMB filter

        if _w_gk_tomo_lnell is not None:
            # free(lnell): nothing in Python
            _w_gk_tomo_lnell = None
        _w_gk_tomo_lnell = basics.malloc1d(structs.Ntable.LMAX + 1)
        lnell = _w_gk_tomo_lnell
        for l in range(1, structs.Ntable.LMAX + 1):
            lnell[l] = math.log(float(l))

        P = basics.malloc3d(2, structs.Ntable.Ntheta, structs.Ntable.LMAX+1)
        Pmin = P[0]; Pmax = P[1]

        xmin = np.empty(structs.Ntable.Ntheta)  # double xmin[Ntable.Ntheta]
        xmax = np.empty(structs.Ntable.Ntheta)  # double xmax[Ntable.Ntheta]
        for i in range(structs.Ntable.Ntheta):
            # Cocoa: dont thread (init of static variables inside set_bin_average)
            r = basics.set_bin_average(i, 0)
            xmin[i] = r.xmin
            xmax[i] = r.xmax

        # OpenMP: parallel for collapse(2) over (i, l), schedule(static) (C line 1690)
        for i in range(structs.Ntable.Ntheta):
            for l in range(structs.Ntable.LMAX + 1):
                r = basics.set_bin_average(i, l)
                Pmin[i][l] = r.Pmin
                Pmax[i][l] = r.Pmax

        lmin = 1
        for i in range(structs.Ntable.Ntheta):
            for l in range(lmin):
                Pl[i][l] = 0.0
        # -----------------------------------------------------------------------
        # Bin-averaged Hankel transform kernel Pl for w_gk(theta)
        # (galaxy-CMB lensing).
        #
        # MOTIVATION:
        #   Galaxy density and CMB convergence are both spin-0 fields, so the
        #   cross-correlation function has the same Legendre expansion as
        #   galaxy clustering:
        #     w_gk(theta) = sum_l (2l+1)/(4*pi) * C_l^gk * P_l(cos(theta))
        #   where P_l(x) is the ordinary Legendre polynomial (spin-0 x spin-0,
        #   no 1/[l(l+1)] spin factor). Only the C_l summed against differs
        #   (C_l^gk instead of C_l^gg).
        #
        #   Bin-averaging over [theta_min, theta_max]:
        #
        #     Pl(i,l) = 1/(xmin - xmax) * integral_{xmax}^{xmin} P_l(x) dx
        #
        #   with x = cos(theta), so xmin = cos(theta_min), xmax = cos(theta_max)
        #   (set_bin_average's convention: the min/max names track the theta
        #   edges, so xmin > xmax numerically).
        #
        # ANALYTIC BIN INTEGRATION:
        #   The Legendre recurrence relation gives a closed-form antiderivative:
        #
        #     integral P_l(x) dx = [P_{l+1}(x) - P_{l-1}(x)] / (2l+1)
        #
        #   The bin-averaged kernel is the difference at the two bin edges:
        #
        #     Pl(i,l) = [P_{l+1}(xmin) - P_{l+1}(xmax) - P_{l-1}(xmin) + P_{l-1}(xmax)]
        #               / [(2l+1) * (xmin - xmax)]
        #
        #   The (2l+1) from the antiderivative cancels with the (2l+1)/(4*pi)
        #   prefactor from the Legendre expansion, leaving just 1/(4*pi) as the
        #   overall normalization.
        #
        # NOTATION:
        #   Pmin[i][l] = P_l(xmin[i])       Pmax[i][l] = P_l(xmax[i])
        #   xmin[i] = cos(theta_min)        xmax[i] = cos(theta_max)
        #   (xmin - xmax) in denominator = bin width in cos(theta), positive
        # -----------------------------------------------------------------------
        # The kernel (C lines 1745-1751).
        # OpenMP: parallel for collapse(2) over (i, l), schedule(static) (C line 1745)
        for i in range(structs.Ntable.Ntheta):
            for l in range(lmin, structs.Ntable.LMAX):
                tmp = (1.0/(xmin[i] - xmax[i]))*(1.0 / (4.0 * math.pi))
                Pl[i][l] = tmp*(Pmin[i][l + 1] - Pmax[i][l + 1] - Pmin[i][l - 1] + Pmax[i][l - 1])
        # free(P): nothing in Python
        P = None

        # The C_l array (C lines 1754-1757).
        if _w_gk_tomo_Cl is not None:
            # free(Cl): nothing in Python
            _w_gk_tomo_Cl = None
        _w_gk_tomo_Cl = basics.malloc2d(NSIZE, structs.Ntable.LMAX)

    Pl = _w_gk_tomo_Pl
    w_vec = _w_gk_tomo_w_vec
    Cl = _w_gk_tomo_Cl
    cmbf = _w_gk_tomo_cmbf
    lnell = _w_gk_tomo_lnell

    # The physics tier: the CMB filter, C_l at every integer l, and the Legendre sums (C lines 1760-1811).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_clustering) or
            basics.fdiff2(cache[2], structs.redshift.random_clustering) or
            basics.fdiff2(cache[3], structs.Ntable.random) or
            basics.fdiff2(cache[4], structs.nuisance.random_galaxy_bias) or
            basics.fdiff2(cache[5], structs.cmb.random) or
            # redshift.random_shear: with magnification bias on, amax_lens
            # (redshift_spline.c) ends the lens range at the source z_min,
            # so a new source n(z) alone moves these integrals
            basics.fdiff2(cache[6], structs.redshift.random_shear)):
        # OpenMP: parallel for over l (C line 1771)
        for l in range(structs.Ntable.LMAX):
            f = beam_cmb(l)
            if structs.cmb.healpixwin_ncls > 0:
                f *= w_pixel(l)
            cmbf[l] = f
        lmin = 1
        for i in range(NSIZE):
            for l in range(lmin):
                Cl[i][l] = 0.0
        C_gk_tomo_limber(float(structs.limits.LMIN_tab) + 1, 0)  # (void) init static vars
        if 1 == limber:
            C_gk_tomo_limber_nointerp_batch(lmin, structs.limits.LMIN_tab, NSIZE, Cl)
            # OpenMP: parallel for over nz, schedule(static) (C line 1788)
            for nz in range(NSIZE):
                C_gk_tomo_limber_fill(nz, structs.limits.LMIN_tab, structs.Ntable.LMAX, lnell, Cl[nz])
            # OpenMP: parallel for collapse(2) over (nz, l), schedule(static) (C line 1792)
            for nz in range(NSIZE):
                for l in range(lmin, structs.Ntable.LMAX):
                    Cl[nz][l] *= cmbf[l]  # multiply by CMB beam filter
        else:
            log.log_fatal("NonLimber not implemented")
            raise SystemExit(1)
        legendre_sums(NSIZE, structs.Ntable.Ntheta, lmin, structs.Ntable.LMAX, Pl, Cl, w_vec)
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_clustering
        cache[2] = structs.redshift.random_clustering
        cache[3] = structs.Ntable.random
        cache[4] = structs.nuisance.random_galaxy_bias
        cache[5] = structs.cmb.random
        cache[6] = structs.redshift.random_shear

    # The read (C lines 1812-1825).
    if ni < 0 or ni > structs.redshift.clustering_nbin-1:
        log.log_fatal("error in selecting bin number ni = %d (max %d)", ni, structs.redshift.clustering_nbin)
        raise SystemExit(1)
    if nt < 0 or nt > structs.Ntable.Ntheta - 1:
        log.log_fatal("error in selecting bin number nt = %d (max %d)", nt, structs.Ntable.Ntheta)
        raise SystemExit(1)
    q = ni * structs.Ntable.Ntheta + nt
    if q < 0 or q > NSIZE*structs.Ntable.Ntheta - 1:
        log.log_fatal("internal logic error in selecting bin number")
        raise SystemExit(1)
    return w_vec[q]


# ---------------------------------------------------------------------------
# CMB lensing-shear real-space two-point correlation function with
# bin-averaged Hankel transform.
#
# Computes the cross-correlation between the CMB convergence map and the
# shear field by summing C_l^ks against a bin-averaged Legendre polynomial
# kernel (same spin-2 kernel as gamma_t):
#
#   w_ks(theta_i) = sum_l Pl(i,l) * C_l^ks
#
# The C_l array is filled in two stages:
#   1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
#      C_ks_tomo_limber_nointerp_batch
#   2. High-ell (l = LMIN_tab..LMAX-1): interpolation of the cached
#      log-spaced table via C_ks_tomo_limber_fill (AVX2 gather)
# and then multiplied by the CMB filter cmbf[l] = beam_cmb(l), times
# w_pixel(l) when cmb.healpixwin_ncls > 0.
#
# Includes the NLA intrinsic alignment contribution (C1 * W_source x
# W_k_cmb). One source bin index only (the CMB is a single source plane).
#
# Cache invalidation:
# recomputes when cosmology, shear photo-z, IA,
# shear redshift distribution, Ntable, or the CMB configuration
# (cmb.random) change.
# ---------------------------------------------------------------------------

# Static locals of w_ks_tomo (C lines 1868-1873).
_w_ks_tomo_Pl = None
_w_ks_tomo_w_vec = None
_w_ks_tomo_Cl = None
_w_ks_tomo_cmbf = None  # CMB filter
_w_ks_tomo_lnell = None
_w_ks_tomo_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)


def w_ks_tomo(nt: int, ni: int, limber: int) -> float:
    """The CMB lensing-shear correlation w_ks(theta_nt) of source bin ni: the C_l^ks (times the CMB filter) summed
    against the bin-averaged spin-2 Legendre kernel of gamma_t.

    Translates: cosmolike/cosmo2D.c#w_ks_tomo (3ab49b0)

    Parameters:
      nt     - angular bin index (0..Ntable.Ntheta-1)
      ni     - source redshift bin
      limber - 1 for full Limber (only supported option; 0 exits with error)

    Returns:
      w_ks(theta_nt) for source bin ni
    """
    global _w_ks_tomo_Pl, _w_ks_tomo_w_vec, _w_ks_tomo_Cl, _w_ks_tomo_cmbf, _w_ks_tomo_lnell
    cache = _w_ks_tomo_cache

    # Guards (C lines 1875-1883).
    if 0 == structs.Ntable.Ntheta:
        log.log_fatal("Ntable.Ntheta not initialized"); raise SystemExit(1)

    NSIZE = structs.redshift.shear_nbin
    if NSIZE <= 0:
        log.log_fatal("wks requested but redshift.shear_nbin = %d", NSIZE)
        raise SystemExit(1)

    # The allocation tier, keyed on Ntable.random alone (C lines 1885-1905).
    # `cosmolike/cosmo2D.c`, suspected bug 1: the arrays are sized by redshift.shear_nbin but rebuilt only when
    # Ntable.random changes.
    if (_w_ks_tomo_Pl is None or
            _w_ks_tomo_w_vec is None or
            None is _w_ks_tomo_Cl or
            basics.fdiff2(cache[4], structs.Ntable.random)):
        if _w_ks_tomo_Pl is not None: _w_ks_tomo_Pl = None  # free(Pl): nothing in Python
        _w_ks_tomo_Pl = basics.malloc2d(structs.Ntable.Ntheta, structs.Ntable.LMAX)
        Pl = _w_ks_tomo_Pl

        if _w_ks_tomo_w_vec is not None: _w_ks_tomo_w_vec = None  # free(w_vec): nothing in Python
        _w_ks_tomo_w_vec = basics.calloc1d(NSIZE*structs.Ntable.Ntheta)

        if _w_ks_tomo_cmbf is not None: _w_ks_tomo_cmbf = None  # free(cmbf): nothing in Python
        _w_ks_tomo_cmbf = basics.malloc1d(structs.Ntable.LMAX)  # CMB filter

        if _w_ks_tomo_lnell is not None:
            # free(lnell): nothing in Python
            _w_ks_tomo_lnell = None
        _w_ks_tomo_lnell = basics.malloc1d(structs.Ntable.LMAX + 1)
        for l in range(1, structs.Ntable.LMAX + 1):
            _w_ks_tomo_lnell[l] = math.log(float(l))

        # The Legendre polynomials at the bin edges (C lines 1907-1926).
        P = basics.malloc3d(2, structs.Ntable.Ntheta, structs.Ntable.LMAX + 1)
        Pmin = P[0]; Pmax = P[1]

        xmin = np.empty(structs.Ntable.Ntheta)  # double xmin[Ntable.Ntheta] (uninitialized)
        xmax = np.empty(structs.Ntable.Ntheta)  # double xmax[Ntable.Ntheta] (uninitialized)
        for i in range(structs.Ntable.Ntheta):
            # Cocoa: dont thread (init of static variables inside set_bin_average)
            r = basics.set_bin_average(i, 0)
            xmin[i] = r.xmin
            xmax[i] = r.xmax

        # OpenMP: parallel for collapse(2) schedule(static) over (i, l) (C line 1919)
        for i in range(structs.Ntable.Ntheta):
            for l in range(0, (structs.Ntable.LMAX + 1)):
                r = basics.set_bin_average(i, l)
                Pmin[i, l] = r.Pmin
                Pmax[i, l] = r.Pmax

        # The kernel below lmin (C lines 1928-1933).
        lmin = 1
        for i in range(structs.Ntable.Ntheta):
            for l in range(0, lmin):
                Pl[i, l] = 0.0

        # -----------------------------------------------------------------------
        # Bin-averaged Hankel transform kernel Pl for w_ks(theta)
        # (CMB lensing-shear).
        #
        # MOTIVATION:
        #   The CMB convergence (spin-0) crossed with the shear field (spin-2)
        #   uses the same harmonic expansion as galaxy-shear gamma_t(theta):
        #     w_ks(theta) = sum_l (2l+1)/(4*pi*l*(l+1)) * C_l^ks
        #                   * P_l^2(cos(theta))
        #   where P_l^2(x) is the associated Legendre polynomial of degree l,
        #   order 2; as in w_gammat_tomo, this kernel is (2l+1)/(4pi) d^l_{20}
        #   times sqrt((l-1)(l+2)/[l(l+1)]). The C_l^ks summed against it
        #   carries sqrt((l-1)l(l+1)(l+2))/(l+1/2)^2 on its source leg and
        #   l(l+1)/(l+1/2)^2 on its CMB leg (C_ks_tomo_limber_work): relative
        #   to the d^l_{20} sum, the code applies both shear factors.
        #   Only the C_l summed against differs (C_l^ks instead of C_l^gs).
        #
        #   Bin-averaging the kernel over [theta_min, theta_max]:
        #
        #     Pl(i,l) = 1/(xmin - xmax) * integral_{xmax}^{xmin} kernel_l(x) dx
        #
        #   with x = cos(theta), so xmin = cos(theta_min), xmax = cos(theta_max)
        #   (set_bin_average's convention: the min/max names track the theta
        #   edges, so xmin > xmax numerically).
        #
        # ANALYTIC BIN INTEGRATION:
        #   Same kernel and antiderivative as w_gammat_tomo (the derivation
        #   lives there: P_l^2 = (1-x^2) P_l'', reduced with Legendre's
        #   differential equation and integrated by parts):
        #
        #     integral P_l^2(x) dx = (l+2/(2l+1)) * P_{l-1}(x)
        #                          + (2-l) * x * P_l(x)
        #                          - 2/(2l+1) * P_{l+1}(x)
        #
        #   The bin-averaged kernel is the difference of these
        #   antiderivatives evaluated at the bin edges, divided by
        #   (xmin - xmax).
        #
        # NOTATION:
        #   Pmin[i][l] = P_l(xmin[i])       Pmax[i][l] = P_l(xmax[i])
        #   xmin[i] = cos(theta_min)        xmax[i] = cos(theta_max)
        #   (xmin - xmax) in denominator = bin width in cos(theta), positive
        #
        # PREFACTOR:
        #   (2l+1) / (4*pi*l*(l+1))
        #   = [(2l+1)/(4*pi)] * [1/(l*(l+1))]
        #     ~~~~~~~~~~~~~~~~   ~~~~~~~~~~~~~~
        #     Legendre norm       1/[l(l+1)] (see MOTIVATION)
        #
        # Question (see the page, Questions 1): whether the spin factor is applied twice.
        # -----------------------------------------------------------------------
        # OpenMP: parallel for collapse(2) schedule(static) over (i, l) (C lines 1984-1992)
        for i in range(structs.Ntable.Ntheta):
            for l in range(lmin, structs.Ntable.LMAX):
                Pl[i, l] = ((2.*l+1)/(4.*math.pi*l*(l+1)*(xmin[i]-xmax[i]))
                            * ((l+2./(2*l+1.))*(Pmin[i, l-1]-Pmax[i, l-1])
                               + (2-l)*(xmin[i]*Pmin[i, l]-xmax[i]*Pmax[i, l])
                               - 2./(2*l+1.)*(Pmin[i, l+1]-Pmax[i, l+1])))

        # The C_l array (C lines 1993-1997).
        # free(P): nothing in Python
        P = None
        if _w_ks_tomo_Cl is not None:
            # free(Cl): nothing in Python
            _w_ks_tomo_Cl = None
        _w_ks_tomo_Cl = basics.malloc2d(NSIZE, structs.Ntable.LMAX)

    Pl = _w_ks_tomo_Pl
    w_vec = _w_ks_tomo_w_vec
    Cl = _w_ks_tomo_Cl
    cmbf = _w_ks_tomo_cmbf
    lnell = _w_ks_tomo_lnell

    # The C_l and the sums, on every input's tag (C lines 2000-2006).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_shear) or
            basics.fdiff2(cache[2], structs.nuisance.random_ia) or
            basics.fdiff2(cache[3], structs.redshift.random_shear) or
            basics.fdiff2(cache[4], structs.Ntable.random) or
            basics.fdiff2(cache[5], structs.cmb.random)):
        # The CMB filter (C lines 2007-2014).
        # OpenMP: parallel for over l (C line 2007)
        for l in range(0, structs.Ntable.LMAX):
            f = beam_cmb(l)
            if structs.cmb.healpixwin_ncls > 0:
                f *= w_pixel(l)
            cmbf[l] = f

        # C_l below lmin (C lines 2015-2020).
        lmin = 1
        for i in range(NSIZE):
            for l in range(0, lmin):
                Cl[i, l] = 0.0

        _ = C_ks_tomo_limber(float(structs.limits.LMIN_tab) + 1, 0)  # init static vars (C line 2021)

        # Limber: the exact low-ell batch, the table above, and the filter (C lines 2022-2038).
        if 1 == limber:
            C_ks_tomo_limber_nointerp_batch(lmin, structs.limits.LMIN_tab, NSIZE, Cl)
            # OpenMP: parallel for schedule(static) over nz (C line 2024)
            for nz in range(NSIZE):
                C_ks_tomo_limber_fill(nz, structs.limits.LMIN_tab, structs.Ntable.LMAX, lnell, Cl[nz])
            # OpenMP: parallel for collapse(2) schedule(static) over (nz, l) (C line 2028)
            for nz in range(NSIZE):
                for l in range(lmin, structs.Ntable.LMAX):
                    Cl[nz, l] *= cmbf[l]  # multiply by CMB beam filter
        else:
            log.log_fatal("NonLimber not implemented")
            raise SystemExit(1)

        # The sums, and the tags (C lines 2039-2045).
        legendre_sums(NSIZE, structs.Ntable.Ntheta, lmin, structs.Ntable.LMAX, Pl, Cl, w_vec)
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_shear
        cache[2] = structs.nuisance.random_ia
        cache[3] = structs.redshift.random_shear
        cache[4] = structs.Ntable.random
        cache[5] = structs.cmb.random

    # The bin checks, and the value (C lines 2047-2060).
    if nt < 0 or nt > structs.Ntable.Ntheta - 1:
        log.log_fatal("error in selecting bin number nt = %d (max %d)", nt, structs.Ntable.Ntheta)
        raise SystemExit(1)
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.log_fatal("error in selecting bin number ni = %d (max %d)", ni, structs.redshift.shear_nbin)
        raise SystemExit(1)
    q = ni * structs.Ntable.Ntheta + nt
    if q < 0 or q > NSIZE*structs.Ntable.Ntheta - 1:
        log.log_fatal("internal logic error in selecting bin number")
        raise SystemExit(1)
    return w_vec[q]


# ----------------------------------------------------------------------------
# Limber Approximation (Angular Power Spectrum)
# ----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
#  create_cosmo_nodes once: chi, G, f_K, hoverh0 at all quadrature nodes
#                           These are independent of ell and tomo bins.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Precomputed cosmological quantities at Gauss-Legendre quadrature nodes.
#
# The Limber integral for angular power spectra is evaluated as a weighted
# sum over quadrature points in scale factor a. Each point requires several
# expensive cosmological functions (comoving distance, growth factor,
# Hubble rate). Since these depend only on a (not on multipole l or
# tomographic bin), they can be computed once and reused across all
# (ell, bin-pair) combinations.
#
# This is the core data structure enabling the loop-inversion optimization
# of the Limber _work engines (ss, gs, gg, gk, ks): instead of recomputing
# chi(a), D(a), H(a)/H0 inside every per-ell integrand call, the engines
# evaluate them once at all quadrature nodes and pass flat arrays to the
# vectorized inner loops.
#
# Memory layout: data[CN_NPARAMS][npts], contiguous via malloc2d.
# ---------------------------------------------------------------------------
class cosmo_nodes:
    """The struct cosmo_nodes (C lines 2111-2115)."""

    def __init__(self) -> None:
        self.npts: int = 0                     # number of Gauss-Legendre quadrature points (= w->n;
                                               # 2 w->n for a lens bin split by create_cosmo_nodes_lens)
        self.data: np.ndarray | None = None    # data[param][p]: cosmological quantities at each node


# ---------------------------------------------------------------------------
# Column indices into cosmo_nodes.data[param][p].
# CN_NPARAMS is not a real parameter - it exploits enum auto-increment to
# give the total number of columns, used to size the malloc2d allocation.
# (an unnamed enum, C lines 2122-2130)
# ---------------------------------------------------------------------------
CN_A = 0         # scale factor a (quadrature abscissa in [amin, amax])
CN_WT = 1        # Gauss-Legendre quadrature weight
CN_FK = 2        # comoving distance chi(a) (= f_K for flat cosmology)
CN_GROWFAC = 3   # linear growth factor D(a) = growfac(a)
CN_HOVERH0 = 4   # H(a)/H0 computed via hoverh0v2(a, dchi/da)
CN_DCHIDA = 5    # dchi/da from chi_all(a) - used in the Limber prefactor dchi/da / fK^2
CN_NPARAMS = 6   # total number of columns (auto-set by enum)


@accel.njit
def _create_cosmo_nodes_nb(amin, amax, n, x, w, chi_args, G_args, out):
    """Numba kernel of create_cosmo_nodes's loop over the nodes, in its operations (gsl_integration_glfixed_point's,
    chi_all's, growfac's, and hoverh0v2's, through their twins).

    Parameters: amin, amax; n; x, w: the rule's non-negative half (the GSL table's x, w); chi_args, G_args:
        cosmo3D.chi_args(), cosmo3D.f_growth_args(); out [CN_NPARAMS][n], written.
    Returns: nothing.
    """
    m = (n + 1)//2
    half = n//2
    A = 0.5*(amax - amin)
    B = 0.5*(amax + amin)
    for p in range(n):
        if p < half:
            k = m - 1 - p
            node = -x[k]
        else:
            k = p - half
            node = x[k]
        a = B + A*node
        out[CN_A, p] = a
        out[CN_WT, p] = A*w[k]
        chi, dchida = cosmo3D._chi_all_nb(a, chi_args)
        out[CN_FK, p] = chi
        out[CN_GROWFAC, p] = cosmo3D._norm_growfac_all_nb(a, True, G_args)[0]
        out[CN_HOVERH0, p] = 1.0/((a*a)*dchida)
        out[CN_DCHIDA, p] = dchida


# ---------------------------------------------------------------------------
# Create cosmo_nodes by evaluating cosmological functions at all Gauss-Legendre
# quadrature points in the scale factor range [amin, amax].
#
# The quadrature points and weights come from the GSL fixed-order table w,
# which is shared with the Limber integration routines. The number of points
# is selected by Ntable.high_def_integration. Increasing this setting
# refines the integral without changing its physical support.
#
# Thread safety: the loop over nodes runs single-threaded, so it safely
# performs the first (lazy) initialization of the static interpolation
# tables inside chi_all, growfac and hoverh0v2 when needed.
# ---------------------------------------------------------------------------
def create_cosmo_nodes(amin: float, amax: float, w: object) -> cosmo_nodes:
    """Evaluate chi, D, H/H0 and dchi/da at every node of the Gauss-Legendre rule w on [amin, amax].

    Translates: cosmolike/cosmo2D.c#create_cosmo_nodes (3ab49b0)

    Parameters:
      amin - minimum scale factor (integration lower bound)
      amax - maximum scale factor (integration upper bound)
      w    - GSL Gauss-Legendre table (provides nodes and weights)

    Returns:
      a cosmo_nodes whose data[CN_NPARAMS][npts] is filled at every node;
      the caller releases it with free_cosmo_nodes
    """
    # The struct (C lines 2160-2162).
    cn = cosmo_nodes()
    cn.npts = int(w.n)
    cn.data = basics.malloc2d(CN_NPARAMS, cn.npts)

    # The nodes, and the cosmology at each (C lines 2164-2178).
    if accel.USE_NUMBA and cn.npts > 0:
        _create_cosmo_nodes_nb(float(amin), float(amax), cn.npts, np.asarray(w.x, dtype=np.float64),
                               np.asarray(w.w, dtype=np.float64), cosmo3D.chi_args(), cosmo3D.f_growth_args(),
                               cn.data)
        return cn
    for p in range(cn.npts):
        _, cn.data[CN_A, p], cn.data[CN_WT, p] = gsl.gsl_integration_glfixed_point(amin,
                                                                                    amax,
                                                                                    p,
                                                                                    cn.data[CN_A, p],
                                                                                    cn.data[CN_WT, p],
                                                                                    w)
        a = cn.data[CN_A, p]
        chidchi = cosmo3D.chi_all(a)
        cn.data[CN_FK, p] = chidchi.chi
        cn.data[CN_GROWFAC, p] = cosmo3D.growfac(a)
        cn.data[CN_HOVERH0, p] = cosmo3D.hoverh0v2(a, chidchi.dchida)
        cn.data[CN_DCHIDA, p] = chidchi.dchida
    return cn


# ---------------------------------------------------------------------------
# Release the data block of a cosmo_nodes created by create_cosmo_nodes.
# The struct itself is caller-owned storage; only data is heap allocated
# (one malloc2d block, so a single free releases it).
# ---------------------------------------------------------------------------
def free_cosmo_nodes(cn: cosmo_nodes) -> None:
    """Release the data block of a cosmo_nodes.

    Translates: cosmolike/cosmo2D.c#free_cosmo_nodes (3ab49b0)

    Parameters:
      cn - the cosmo_nodes whose data block to release

    Returns:
      nothing
    """
    # free(cn->data): nothing in Python (C line 2193)
    cn.data = None


# ---------------------------------------------------------------------------
# Near edge (largest scale factor) of the photo-z padded n(z) support of
# lens bin ni:
#
#   zmin = (zdist_zmin[ni] - zmean[ni]) * sigma_ni + zmean[ni]
#   a_nz = 1 / (1 + max(zmin - 2*|dz_ni|, 0.001))
#
# with sigma_ni = nuisance.photoz[1][1][ni] (stretch) and
# dz_ni = nuisance.photoz[1][0][ni] (shift): the stretched table edge,
# padded by one |dz_ni| for either sign of the shift and one more as
# margin. This is the bound amax_lens (redshift_spline.c) returns for a
# bin without magnification, written with the same operations in the
# same order, so the two are the same double: keep them in step. With
# magnification amax_lens moves past a_nz to the lower edge of the source
# sample, and a_nz stays the near edge of the padded lens n(z), the
# support of the density kernel W_gal.
# ---------------------------------------------------------------------------
def amax_lens_nz(ni: int) -> float:
    """The largest scale factor of lens bin ni's photo-z padded n(z) support.

    Translates: cosmolike/cosmo2D.c#amax_lens_nz (3ab49b0)

    Parameters:
      ni - lens tomographic bin index (0 .. clustering_nbin-1)

    Returns:
      the largest scale factor of the bin's padded n(z) support
    """
    # the redshift floor of amax_lens: it keeps a < 1, where the kernels
    # are defined (C line 2223)
    z_floor = 0.001

    # The stretched edge, padded (C lines 2225-2229).
    zmin = ((structs.redshift.clustering_zdist_z[structs.RANGE_MIN, ni]
             - structs.redshift.clustering_zdist_z[structs.ZDIST_MEAN, ni])*structs.nuisance.photoz[1, 1, ni]
            + structs.redshift.clustering_zdist_z[structs.ZDIST_MEAN, ni])
    return 1. / (1 + max(zmin - 2.*math.fabs(structs.nuisance.photoz[1, 0, ni]), z_floor))


# The compile-time switch of create_cosmo_nodes_lens (C lines 2303-2305): not defined in the build
# (-DCOSMO2D_LENS_SINGLE_RULE would define it).
COSMO2D_LENS_SINGLE_RULE = False


# ---------------------------------------------------------------------------
# Gauss-Legendre nodes of lens bin ni on its Limber range [amin_lens(ni),
# amax_lens(ni)]: the nodes of the C_gs, C_gg and C_gk Limber integrals,
# and so of the Limber terms the non-Limber C_cl_tomo and C_gs_tomo
# subtract.
#
# Why the range is split. Without magnification the range is the bin's
# photo-z padded n(z) support, and one rule w covers it. With
# magnification (gbmag(0, ni) != 0) amax_lens widens the range down to the
# lower edge of the source sample, because the magnification kernel W_mag
# has support in front of the lens galaxies. One rule on the widened range
# spreads its nodes over the whole foreground and leaves fewer on the
# narrow density kernel W_gal: the density terms then depend on how far
# the range stretches, and b_mag = 0 against any b_mag != 0 changes the
# resolution of the density terms, not only the physics. The widened range
# is therefore split at a_nz = amax_lens_nz(ni), the near edge of the
# padded n(z) support, into two panels, each a full rule w on its own
# interval:
#
#   n(z) panel        [amin_lens, a_nz]: node for node the rule of the bin
#                     without magnification; every density term lives here
#   foreground panel  [a_nz, amax_lens]: in front of the padded n(z)
#                     support, where the magnification kernel carries the
#                     signal
#
# Both panels take the size of w, so each scales with
# Ntable.high_def_integration exactly as the single rule does, and the
# resolution of the density kernel no longer depends on the extent of the
# foreground.
#
# Nodes 0 .. w->n - 1 are the n(z) panel and the rest the foreground (the
# layout of the cluster bins in cosmo2D_cluster.c). A Limber sum runs over
# all cn.npts nodes of its bin, so the consumers need only the count,
# which is larger for a bin with the foreground panel.
#
# One rule over the whole range (create_cosmo_nodes) remains when
#   - the bin has no magnification: amax_lens = a_nz, nothing to split,
#     and the nodes are bitwise those of the unsplit design;
#   - the foreground is empty: the source sample starts behind a_nz, so
#     amax_lens is the nearer bound;
#   - COSMO2D_LENS_SINGLE_RULE is defined: every bin, the reference for
#     debugging the split.
#
# Thread safety: call it outside parallel regions; like create_cosmo_nodes
# it performs the lazy initialization of chi_all, growfac and hoverh0v2.
# ---------------------------------------------------------------------------
def create_cosmo_nodes_lens(ni: int, w: object) -> cosmo_nodes:
    """The Limber nodes of lens bin ni: one rule w on [amin_lens, amax_lens], or, with magnification reaching into
    the foreground, two panels split at amax_lens_nz(ni), each a full rule w.

    Translates: cosmolike/cosmo2D.c#create_cosmo_nodes_lens (3ab49b0)

    Parameters:
      ni - lens tomographic bin index (0 .. clustering_nbin-1)
      w  - Gauss-Legendre rule of each panel

    Returns:
      a cosmo_nodes the caller releases with free_cosmo_nodes
    """
    # --- 1. THE LIMBER RANGE AND THE NEAR EDGE OF THE N(Z) SUPPORT --- (C lines 2291-2309)
    amin = redshift_spline.amin_lens(ni)
    amax = redshift_spline.amax_lens(ni)
    a_nz = amax_lens_nz(ni)

    has_magnification = int(bias.gbmag(0.0, ni) != 0)
    has_foreground = int(a_nz < amax)
    has_nz_panel = int(amin < a_nz)

    split = 0
    if has_magnification and has_foreground and has_nz_panel:
        split = 1
    if COSMO2D_LENS_SINGLE_RULE:  # #ifdef COSMO2D_LENS_SINGLE_RULE
        split = 0  # the reference: one rule on every bin
    if settings.is_dc1():
        split = 0  # Not in 3ab49b0: the June 2025 code's one rule on [amin_lens, amax_lens]

    if 0 == split:
        return create_cosmo_nodes(amin, amax, w)

    # --- 2. TWO PANELS, ONE RULE EACH, CONCATENATED (N(Z) PANEL FIRST) --- (C lines 2312-2319)
    nodes_per_panel = int(w.n)

    panel_lower = np.array([amin, a_nz])  # n(z) panel, foreground
    panel_upper = np.array([a_nz, amax])

    cn = cosmo_nodes()
    cn.npts = 2*nodes_per_panel
    cn.data = basics.malloc2d(CN_NPARAMS, cn.npts)

    # The nodes of each panel, and the cosmology at each (C lines 2321-2342).
    for panel in range(2):
        for q in range(nodes_per_panel):
            p = panel*nodes_per_panel + q

            # node q of the rule, mapped onto the panel's interval
            _, cn.data[CN_A, p], cn.data[CN_WT, p] = gsl.gsl_integration_glfixed_point(panel_lower[panel],
                                                                                        panel_upper[panel],
                                                                                        q,
                                                                                        cn.data[CN_A, p],
                                                                                        cn.data[CN_WT, p],
                                                                                        w)

            # the cosmology at the node, as in create_cosmo_nodes
            a = cn.data[CN_A, p]
            chidchi = cosmo3D.chi_all(a)
            cn.data[CN_FK, p] = chidchi.chi
            cn.data[CN_GROWFAC, p] = cosmo3D.growfac(a)
            cn.data[CN_HOVERH0, p] = cosmo3D.hoverh0v2(a, chidchi.dchida)
            cn.data[CN_DCHIDA, p] = chidchi.dchida
    return cn


# ---------------------------------------------------------------------------
# SS = SHEAR SHEAR
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# TATT shear-shear EE integrand core.
# Pure arithmetic on preloaded scalars for vectorization.
#
# Extends NLA with tidal torquing (C2), density weighting (bta) and
# one-loop IA kernels (tt, ta, ta_dE, mix). The formula expands the product
#   (WK1 - WS1*IA1) * (WK2 - WS2*IA2) * PK
# where IA_i includes linear (C1*PK), density-weighted (C1*bta*ta_dE),
# and quadratic (C2*mix, C2^2*tt) contributions.
#
# Where the factors 5 and 25 come from: Blazek et al. 2019
# (arXiv:1708.09247) define the tidal-torquing amplitude as
#   C2 = 5 * A2 * Cbar1 * rho_crit * Omega_m^2 / (Omega_m,fid * D(z)^2)
# while IA_A2_Z1 (IA.c) returns A2 * Omega_m * c1rhocrit_ia / D^2: one
# power of Omega_m (the DES Y1 scaling of Troxel et al. 2018, noted by
# Blazek et al. 2019) and the 5 left out. The 5 is applied here instead,
# one per power of the quadratic field in each correlator: 5*C2 in the
# terms linear in C2, 25 = 5^2 in the C2*C2 (tt) term.
# ---------------------------------------------------------------------------
def int_for_C_ss_tomo_limber_tatt_EE_core(PK: float, WK1: float, WK2: float, WS1: float, WS2: float, C11: float,
                                          C12: float, C21: float, C22: float, bta1: float, bta2: float, tt: float,
                                          ta_dE1: float, ta_dE2: float, ta: float, mixA: float, mixB: float,
                                          mixEE: float) -> float:
    """The TATT shear-shear EE integrand at one quadrature node.

    Translates: cosmolike/cosmo2D.c#int_for_C_ss_tomo_limber_tatt_EE_core (3ab49b0)

    Parameters:
      PK     - P_delta(k, a): nonlinear matter power spectrum
      WK1    - W_kappa(a, fK, n1): lensing convergence kernel, bin 1
      WK2    - W_kappa(a, fK, n2): lensing convergence kernel, bin 2
      WS1    - W_source(a, n1, h/h0): source distribution, bin 1
      WS2    - W_source(a, n2, h/h0): source distribution, bin 2
      C11    - IA_A1(a, D, n1): linear tidal alignment amplitude, bin 1
      C12    - IA_A1(a, D, n2): linear tidal alignment amplitude, bin 2
      C21    - IA_A2(a, D, n1): quadratic tidal alignment amplitude, bin 1
      C22    - IA_A2(a, D, n2): quadratic tidal alignment amplitude, bin 2
      bta1   - IA_BTA(a, D, n1): density weighting of tidal field, bin 1
      bta2   - IA_BTA(a, D, n2): density weighting of tidal field, bin 2
      tt     - g4 * P_tt(k): tidal-tidal one-loop kernel (FPTIA.tab[0])
      ta_dE1 - g4 * P_ta_dE1(k): tidal-density E-mode kernel (FPTIA.tab[2])
      ta_dE2 - g4 * P_ta_dE2(k): tidal-density E-mode kernel (FPTIA.tab[3])
      ta     - g4 * P_ta(k): tidal-alignment one-loop kernel (FPTIA.tab[4])
      mixA   - g4 * P_mixA(k): mixed A one-loop kernel (FPTIA.tab[6])
      mixB   - g4 * P_mixB(k): mixed B one-loop kernel (FPTIA.tab[7])
      mixEE  - g4 * P_mixEE(k): mixed EE one-loop kernel (FPTIA.tab[8])

    Returns:
      the EE integrand value at one quadrature node (no dchida/fK^2
      amplitude and no quadrature weight - the caller applies both)
    """
    # The expanded product (C lines 2424-2432; inline in C, for vectorization).
    ans = (WK1*WK2*PK
           - WS1*WK2*(C11*PK + C11*bta1*(ta_dE1+ta_dE2) - 5*C21*(mixA+mixB))
           - WS2*WK1*(C12*PK + C12*bta2*(ta_dE1+ta_dE2) - 5*C22*(mixA+mixB))
           + WS1*WS2*(C11*C12*PK
                      + C11*C12*(bta1*bta2*ta + (bta1+bta2)*(ta_dE1+ta_dE2))
                      - 5.*(C11*C22 + C12*C21)*(mixA+mixB)
                      - 5.*(C11*bta1*C22+C12*bta2*C21)*mixEE
                      + 25.*C21*C22*tt))
    return ans


# ---------------------------------------------------------------------------
# TATT shear-shear BB integrand core.
# Pure arithmetic on preloaded scalars for vectorization.
#
# BB modes arise only from the IA terms quadratic in the fields (density
# weighting, bta, and tidal torquing, C2).
# There is no tree-level BB contribution, so WK does not appear:
#   BB = WS1*WS2 * (C11*C12*bta1*bta2*ta
#                    - 5*(C11*bta1*C22 + C12*bta2*C21)*mix
#                    + 25*C21*C22*tt)
# For NLA the one-loop kernels (tt, ta, mix) are zero, so BB = 0
# identically, whatever C2 and bta are.
# The 5/25 factors are the Blazek et al. 2019 C2 normalization, applied
# once per power of the quadratic field (see the EE core above).
# ---------------------------------------------------------------------------
def int_for_C_ss_tomo_limber_tatt_BB_core(PK: float, WK1: float, WK2: float, WS1: float, WS2: float, C11: float,
                                          C12: float, C21: float, C22: float, bta1: float, bta2: float, tt: float,
                                          ta: float, mix: float) -> float:
    """The TATT shear-shear BB integrand at one quadrature node (zero for NLA).

    Translates: cosmolike/cosmo2D.c#int_for_C_ss_tomo_limber_tatt_BB_core (3ab49b0)

    Parameters:
      PK   - P_delta(k, a): NL MPS (unused but kept for API consistency)
      WK1  - W_kappa(a, fK, n1): convergence kernel (unused, no tree level)
      WK2  - W_kappa(a, fK, n2): convergence kernel (unused, no tree level)
      WS1  - W_source(a, n1, h/h0): source distribution, bin 1
      WS2  - W_source(a, n2, h/h0): source distribution, bin 2
      C11  - IA_A1(a, D, n1): linear tidal alignment amplitude, bin 1
      C12  - IA_A1(a, D, n2): linear tidal alignment amplitude, bin 2
      C21  - IA_A2(a, D, n1): quadratic tidal alignment amplitude, bin 1
      C22  - IA_A2(a, D, n2): quadratic tidal alignment amplitude, bin 2
      bta1 - IA_BTA(a, D, n1): density weighting of tidal field, bin 1
      bta2 - IA_BTA(a, D, n2): density weighting of tidal field, bin 2
      tt   - g4 * P_tt_BB(k): tidal-tidal BB one-loop kernel (FPTIA.tab[1])
      ta   - g4 * P_ta_BB(k): tidal-alignment BB kernel (FPTIA.tab[5])
      mix  - g4 * P_mix_BB(k): mixed BB one-loop kernel (FPTIA.tab[9])

    Returns:
      the BB integrand value at one quadrature node (no dchida/fK^2
      amplitude and no quadrature weight - the caller applies both)
    """
    # The quadratic terms (C lines 2487-2490; inline in C, for vectorization).
    ans = WS1*WS2*(C11*C12*bta1*bta2*ta
                   - 5.*(C11*bta1*C22+C12*bta2*C21)*mix
                   + 25.*C21*C22*tt)
    return ans


# ---------------------------------------------------------------------------
# Single-ell shear-shear C_l: a point diagnostic on the batch engine.
#
# Runs one C_ss_tomo_limber_nointerp_ells call at a single multipole and
# reads one entry, so it pays the whole-tomography batch cost per call
# (every enumerated Z1 <= Z2 pair is computed even though one number is
# returned). Never loop this over (l, ni, nj): call
# C_ss_tomo_limber_nointerp_ells once and index the result instead.
#
# Kept in the API as the exact per-multipole entry point a future
# non-Limber computation needs (the non-Limber pipelines evaluate the
# Limber part per integer multipole; C_cl_tomo and C_gs_tomo take it from
# their batch engines).
# ---------------------------------------------------------------------------
def C_ss_tomo_limber_nointerp(l: float, ni: int, nj: int, EE: int) -> float:
    """C_l^EE or C_l^BB of the pair (ni, nj) at one multipole, by exact quadrature (slow: whole-tomography batch per
    call; use the batch version).

    Translates: cosmolike/cosmo2D.c#C_ss_tomo_limber_nointerp (3ab49b0)

    Parameters:
      l    - multipole moment
      ni   - first source redshift bin index
      nj   - second source redshift bin index
      EE   - 1 for E-mode power spectrum, 0 for B-mode

    Returns:
      C_l^EE (EE = 1) or C_l^BB (EE = 0) of the (ni, nj) pair with the full
      Limber model (nonlinear P_delta, the configured IA model)
    """
    # The bin check (C lines 2524-2527).
    if (ni < 0 or ni > structs.redshift.shear_nbin - 1 or
            nj < 0 or nj > structs.redshift.shear_nbin - 1):
        log.log_fatal("invalid bin input (ni, nj) = (%d, %d)", ni, nj); raise SystemExit(1)

    # One multipole through the batch engine (C lines 2528-2533).
    NSIZE = structs.tomo.shear_Npowerspectra
    tmp_EE = basics.malloc2d(NSIZE, 1)
    tmp_BB = basics.malloc2d(NSIZE, 1)
    ell = l

    C_ss_tomo_limber_nointerp_ells(np.array([ell]), 1, NSIZE, tmp_EE, tmp_BB)  # &ell: a one-element array

    # N_shear is symmetric in (ni, nj), so no bin ordering is needed (C lines 2535-2540)
    nz = redshift_spline.N_shear(ni, nj)
    res = tmp_EE[nz, 0] if (1 == EE) else tmp_BB[nz, 0]
    # free(tmp_EE): nothing in Python
    tmp_EE = None
    # free(tmp_BB): nothing in Python
    tmp_BB = None
    return res


# ---------------------------------------------------------------------------
# Core workhorse for all shear-shear C_l computations (both the interp table
# in C_ss_tomo_limber and the low-ell batch in C_ss_tomo_limber_nointerp_batch).
#
# Precomputes all expensive quantities (radial weights, IA amplitudes, matter
# power spectrum, TATT one-loop kernels) on a fixed grid of quadrature points,
# then evaluates the Limber integral for every (ell, tomo-pair) combination.
#
# The key optimization is the loop nesting: precompute all quadrature
# points, resolve the IA model once, then run a SIMD loop per ell. A
# per-ell scalar quadrature would re-evaluate every kernel and branch on
# the IA model inside the innermost loop; here the IA model branch sits
# outside, and the inner loop is pure arithmetic on contiguous arrays -
# vectorizable with AVX2.
#
# Memory layout:
#   WC[5][shear_nbin][npts]:  radial weight functions and IA amplitudes
#     WC[0] = W_kappa    (lensing convergence kernel)
#     WC[1] = W_source   (source galaxy distribution)
#     WC[2] = IA_A1      (linear tidal alignment amplitude, C1)
#     WC[3] = IA_A2      (quadratic tidal alignment amplitude, C2)
#     WC[4] = IA_BTA     (density weighting of tidal field)
#   KIA[11][nell][npts]:  power spectrum and one-loop IA kernels
#     KIA[0..9] = TATT one-loop kernels (see SS_IA_SRC mapping), zero for NLA
#     KIA[10]   = P_delta(k, a), the nonlinear matter power spectrum
#
# Cache invalidation:
# none here - every input arrives precomputed; the
# warm-up prelude initializes the lazily-built statics of the kernel and
# power-spectrum functions single-threaded before the parallel regions.
# ---------------------------------------------------------------------------
def C_ss_tomo_limber_work(cn: cosmo_nodes, lx: np.ndarray, nell: int, NSIZE: int, table: np.ndarray) -> None:
    """The shear-shear Limber engine: C_l^EE and C_l^BB of every pair at every multipole of lx, summed over the
    quadrature nodes cn.

    Translates: cosmolike/cosmo2D.c#C_ss_tomo_limber_work (3ab49b0)

    Parameters:
      cn     - precomputed cosmological quantities at quadrature nodes
               (scale factor, comoving distance, growth factor, dchi/da, weights)
      lx     - array of multipole values, length nell
               (log-spaced for C_ss_tomo_limber, integer-spaced for batch)
      nell   - number of multipole values
      NSIZE  - number of tomographic shear power spectra (= shear_nbin*(shear_nbin+1)/2)
      table  - output array [2][NSIZE][nell]: table[0] = EE, table[1] = BB

    Returns:
      nothing; the result is written into table
    """
    # -----------------------------------------------------------------------
    # Warm up all functions that lazily initialize internal static tables.
    # Must be called single-threaded before any parallel region touches them.
    # -----------------------------------------------------------------------
    # halo-model IA (include_halo_IA; Fortuna et al. 2021): the IA leg of
    # each source bin becomes f_rc(a) C1 P_delta f_2h + P_1h,dI and the
    # IA-IA term f_rc^2 C1 C1' P_delta f_2h + P_1h,II (halo.c readers)
    # (C lines 2601-2630)
    halo_ia = include_halo_IA
    if 1 == halo_ia and structs.nuisance.IA_MODEL == IA.IA_MODEL_TATT:
        log.log_fatal("include_halo_IA supports the NLA model only")
        raise SystemExit(1)
    if True:  # a block scope in C
        a = cn.data[CN_A, 0]
        fK = cn.data[CN_FK, 0]
        hoh0 = cn.data[CN_HOVERH0, 0]
        gf = cn.data[CN_GROWFAC, 0]
        ell = lx[0] + 0.5
        if 1 == halo_ia:
            # halo.c builds its IA tables in its own OpenMP regions: trigger
            # them here, before this function's parallel regions
            _ = halo.ia_f_red_central(a)
            _ = halo.ia_p1h_dI(ell/fK, a)
            _ = halo.ia_p1h_II(ell/fK, a)
        _ = radial_weights.W_kappa(a, fK, 0)
        _ = radial_weights.W_source(a, 0, hoh0)
        _ = IA.IA_A1_Z1(a, gf, 0)
        _ = IA.IA_A2_Z1(a, gf, 0)
        _ = IA.IA_BTA_Z1(a, gf, 0)
        _ = cosmo3D.Pdelta(ell/fK, a)
        _ = redshift_spline.Z1(0)
        _ = redshift_spline.Z2(0)
        if structs.nuisance.IA_MODEL == IA.IA_MODEL_TATT:
            if 0 == structs.nuisance.IA_code: pt_cfastpt.get_FPT_IA()

    # -----------------------------------------------------------------------
    # Allocate precomputed arrays (C lines 2635-2654)
    # -----------------------------------------------------------------------
    WC = basics.malloc3d(5, structs.redshift.shear_nbin, cn.npts)
    KIA = basics.malloc3d(11, nell, cn.npts)
    basics.zero3d(KIA, 11, nell, cn.npts)

    # halo IA at the nodes: KHI[0] = P_delta f_2h, KHI[1] = P_1h,dI,
    # KHI[2] = P_1h,II; FRC = f_rc(a)
    KHI = None
    FRC = None
    if 1 == halo_ia:
        KHI = basics.malloc3d(3, nell, cn.npts)
        FRC = basics.malloc1d(cn.npts)

    limTATT = np.empty(3)  # double limTATT[3] (uninitialized)
    if structs.nuisance.IA_MODEL == IA.IA_MODEL_TATT:
        if 0 == structs.nuisance.IA_code: pt_cfastpt.get_FPT_IA()
        limTATT[0] = math.log(structs.FPTIA.krange[structs.RANGE_MIN])
        limTATT[1] = math.log(structs.FPTIA.krange[structs.RANGE_MAX])
        limTATT[2] = (limTATT[1] - limTATT[0])/structs.FPTIA.N
    # -----------------------------------------------------------------------
    # Precompute: radial weights per (bin, quadrature point) and
    #             P(k,a) + TATT kernels per (ell, quadrature point)
    # (C lines 2659-2708)
    # -----------------------------------------------------------------------
    # per-thread scratch of the batched P reads (Pdelta_at_a: one call per
    # node, the z half of the table read once per node instead of once per
    # multipole): KPN[2t] = the node's Limber wavenumbers, KPN[2t+1] = P
    KPN = basics.malloc2d(2*omp.omp_get_max_threads(), nell)
    # OpenMP: parallel for schedule(static) over p (C line 2663)
    src_args = limber_source_args() if accel.USE_NUMBA else None
    weights_nb = src_args is not None and _limber_source_weights_nb(  # the Numba kernel of the loop over b below
        cn.npts, cn.data[CN_A], cn.data[CN_FK], cn.data[CN_HOVERH0], cn.data[CN_GROWFAC],
        structs.redshift.shear_nbin, WC, *src_args)
    p_nb = False  # the Numba kernel of the P reads below too, when the loop has nothing else to do (no TATT)
    if weights_nb and structs.nuisance.IA_MODEL != IA.IA_MODEL_TATT:
        cn_one, npts_one = cosmo_nodes_stack([cn], 1, cn.npts)
        p_nb = limber_p_nodes_numba(cn_one, npts_one, 1, lx, nell, False, False, np.zeros(1), np.zeros(1),
                                    KIA[10][None])
    for p in range(0 if p_nb else cn.npts):
        a = cn.data[CN_A, p]
        fK = cn.data[CN_FK, p]
        hoh0 = cn.data[CN_HOVERH0, p]
        gf = cn.data[CN_GROWFAC, p]
        g4 = gf*gf*gf*gf
        for b in range(0 if weights_nb else structs.redshift.shear_nbin):
            WC[0, b, p] = radial_weights.W_kappa(a, fK, b)
            WC[1, b, p] = radial_weights.W_source(a, b, hoh0)
            WC[2, b, p] = IA.IA_A1_Z1(a, gf, b)
            WC[3, b, p] = IA.IA_A2_Z1(a, gf, b)
            WC[4, b, p] = IA.IA_BTA_Z1(a, gf, b)
        kn = KPN[2*omp.omp_get_thread_num()]
        pn = KPN[2*omp.omp_get_thread_num() + 1]
        if accel.USE_NUMBA:  # the loop below as one array operation, element by element the same
            kn[:nell] = (lx[:nell] + 0.5) / fK
        else:
            for i in range(nell):
                kn[i] = (lx[i] + 0.5) / fK
        cosmo3D.Pdelta_at_a(a, kn, nell, pn)
        if accel.USE_NUMBA and structs.nuisance.IA_MODEL != IA.IA_MODEL_TATT:
            KIA[10, :nell, p] = pn[:nell]  # the loop below without TATT: the copy
            continue
        for i in range(nell):
            ell = lx[i] + 0.5
            k = ell / fK
            lnk = math.log(k)
            KIA[10, i, p] = pn[i]
            if structs.nuisance.IA_MODEL == IA.IA_MODEL_TATT:
                # Top-of-table clamp (the idiom of every FPTIA/FPTbias LERP
                # read in this file): the table spacing is limTATT[2] =
                # range/FPTIA.N, so the gated k range's top lies up to one
                # spacing beyond the last node and b can reach FPTIA.N. When
                # b+1 would step past the table, the read clamps to
                # idx = N - 2 with dr = 0: it returns the penultimate sample
                # tab[N - 2] (not the last node tab[N - 1]) instead of
                # indexing out of bounds.
                if lnk >= limTATT[0] and lnk <= limTATT[1]:
                    r = (lnk - limTATT[0]) / limTATT[2]
                    b = int(math.floor(r))
                    dr = 0.0 if (b+1 >= structs.FPTIA.N) else r - b
                    idx = structs.FPTIA.N - 2 if (b+1 >= structs.FPTIA.N) else b
                    for m in range(10):
                        KIA[m, i, p] = g4*basics.LERP(structs.FPTIA.tab[SS_IA_SRC[m]], idx, dr)
    # -----------------------------------------------------------------------
    # Precompute (halo-model IA only): its own loop nests, after P_delta is
    # in place, so the flag is tested once and the table reads thread over
    # every (node, ell) pair (C lines 2714-2731)
    # -----------------------------------------------------------------------
    if 1 == halo_ia:
        # OpenMP: parallel for schedule(static) over p (C line 2715)
        for p in range(cn.npts):
            FRC[p] = halo.ia_f_red_central(cn.data[CN_A, p])

        # OpenMP: parallel for collapse(2) schedule(static) over (p, i) (C line 2720)
        for p in range(cn.npts):
            for i in range(nell):
                a = cn.data[CN_A, p]
                k = (lx[i] + 0.5)/cn.data[CN_FK, p]

                KHI[0, i, p] = KIA[10, i, p]*halo.ia_window_2h(k)  # P_delta f_2h
                KHI[1, i, p] = halo.ia_p1h_dI(k, a)                # satellites' dI
                KHI[2, i, p] = halo.ia_p1h_II(k, a)                # satellites' II

    # -----------------------------------------------------------------------
    # Main integration loop.
    # Always uses the TATT core function, which reduces identically to NLA
    # when the one-loop kernels KIA[0..9] are zero: every C2 and bta term
    # multiplies one of them, and they keep their zero3d initialization
    # unless the IA model is TATT.
    # This avoids the IA model switch inside the loop, so the SIMD reduction
    # over quadrature points (p) sees only pure arithmetic - no branches.
    # The restrict pointers are hoisted before the p-loop to eliminate
    # gather instructions and enable contiguous AVX2 vector loads.
    #
    # Ell prefactor (1812.05995 eqs 74-79): two spin-2 shear fields, each
    # carrying the curved-sky factor sqrt((l-1)*l*(l+1)*(l+2))/(l+0.5)^2,
    # so
    #   ell_pf = [sqrt((l-1)*l*(l+1)*(l+2))/(l+0.5)^2]^2
    #          = l*(l-1)*(l+1)*(l+2)/(l+0.5)^4
    # xi_pm_tomo's bin-averaged kernel applies a further (l-1)(l+2)/[l(l+1)]
    # relative to the d^l_{2,+/-2} sum (see the note there).
    # (C lines 2752-2829)
    # -----------------------------------------------------------------------
    # OpenMP: parallel for collapse(2) schedule(static) over (i, k) (C line 2752)
    kernels = accel.USE_NUMBA and 0 == halo_ia
    if kernels:  # the Numba kernel of the loop below (accel.py), without halo-model IA
        z1_of = np.array([redshift_spline.Z1(k) for k in range(NSIZE)], dtype=np.int64)
        z2_of = np.array([redshift_spline.Z2(k) for k in range(NSIZE)], dtype=np.int64)
        _C_ss_tomo_limber_sum_nb(nell, NSIZE, z1_of, z2_of, cn.npts, cn.data, lx, WC, KIA, table)
    else:
        for i in range(nell):
            for k in range(NSIZE):
                Z1NZ = redshift_spline.Z1(k)
                Z2NZ = redshift_spline.Z2(k)
                fK = cn.data[CN_FK]
                dchida = cn.data[CN_DCHIDA]
                wt = cn.data[CN_WT]
                PK = KIA[10, i]
                WK1 = WC[0, Z1NZ]
                WK2 = WC[0, Z2NZ]
                WS1 = WC[1, Z1NZ]
                WS2 = WC[1, Z2NZ]
                C11 = WC[2, Z1NZ]
                C12 = WC[2, Z2NZ]
                C21 = WC[3, Z1NZ]
                C22 = WC[3, Z2NZ]
                bta1 = WC[4, Z1NZ]
                bta2 = WC[4, Z2NZ]
                tt = KIA[0, i]
                ta_dE1 = KIA[1, i]
                ta_dE2 = KIA[2, i]
                ta = KIA[3, i]
                mixA = KIA[4, i]
                mixB = KIA[5, i]
                mixEE = KIA[6, i]
                ttbb = KIA[7, i]
                tabb = KIA[8, i]
                mixbb = KIA[9, i]
                l = lx[i]
                ell = l + 0.5
                ell4 = ell*ell*ell*ell
                ell_pf = l*(l-1.)*(l+1.)*(l+2.)/ell4
                sEE = 0.0; sBB = 0.0
                if 1 == halo_ia:
                    # PHYSICAL DERIVATION & LOGIC FLOW (Fortuna et al. 2021)
                    #  1. IA leg of bin j: f_rc C1_j P f_2h + P_1h,dI  (red centrals'
                    #     NLA, windowed, plus the satellites' 1-halo term)
                    #  2. EE = WK1 WK2 P - WS1 WK2 leg_1 - WS2 WK1 leg_2
                    #          + WS1 WS2 (f_rc^2 C1_1 C1_2 P f_2h + P_1h,II)
                    #  3. BB = 0 (neither term sources B modes)
                    PKT = KHI[0, i]
                    P1DI = KHI[1, i]
                    P1II = KHI[2, i]
                    frc = FRC
                    # OpenMP: simd reduction(+:sEE) over p; summed in order here (C line 2797)
                    for p in range(cn.npts):
                        amp = (dchida[p]/(fK[p]*fK[p]))*ell_pf
                        leg1 = frc[p]*C11[p]*PKT[p] + P1DI[p]
                        leg2 = frc[p]*C12[p]*PKT[p] + P1DI[p]
                        ii = frc[p]*frc[p]*C11[p]*C12[p]*PKT[p] + P1II[p]
                        ee = (WK1[p]*WK2[p]*PK[p]
                              - WS1[p]*WK2[p]*leg1
                              - WS2[p]*WK1[p]*leg2
                              + WS1[p]*WS2[p]*ii)
                        sEE += ee*amp*wt[p]
                    table[0, k, i] = sEE
                    table[1, k, i] = 0.0
                    continue
                # OpenMP: simd reduction(+:sEE, sBB) over p; summed in order here (C line 2813)
                for p in range(cn.npts):
                    amp = (dchida[p]/(fK[p]*fK[p]))*ell_pf
                    sEE += int_for_C_ss_tomo_limber_tatt_EE_core(
                        PK[p], WK1[p], WK2[p], WS1[p], WS2[p],
                        C11[p], C12[p], C21[p], C22[p], bta1[p], bta2[p],
                        tt[p], ta_dE1[p], ta_dE2[p], ta[p],
                        mixA[p], mixB[p], mixEE[p]) * amp * wt[p]
                    sBB += int_for_C_ss_tomo_limber_tatt_BB_core(
                        PK[p], WK1[p], WK2[p], WS1[p], WS2[p],
                        C11[p], C12[p], C21[p], C22[p], bta1[p], bta2[p],
                        ttbb[p], tabb[p], mixbb[p]) * amp * wt[p]
                table[0, k, i] = sEE
                table[1, k, i] = sBB

    # The scratch arrays (C lines 2830-2836).
    # free(WC): nothing in Python
    WC = None
    # free(KIA): nothing in Python
    KIA = None
    # free(KPN): nothing in Python
    KPN = None
    if KHI is not None:
        # free(KHI): nothing in Python
        KHI = None
        # free(FRC): nothing in Python
        FRC = None


# Twins of the integrand cores for the Numba kernels (accel.py): the same functions, compiled.
_int_for_C_ss_tomo_limber_tatt_EE_core_nb = accel.njit_inline(int_for_C_ss_tomo_limber_tatt_EE_core)
_int_for_C_ss_tomo_limber_tatt_BB_core_nb = accel.njit_inline(int_for_C_ss_tomo_limber_tatt_BB_core)


@accel.njit
def _C_ss_tomo_limber_sum_nb(nell, NSIZE, z1_of, z2_of, npts, cn, lx, WC, KIA, table):
    """Numba kernel of C_ss_tomo_limber_work's main loop without halo-model IA: the Limber sums of EE and BB over the
    nodes, in increasing p, through the twins of the integrand cores, as the plain loop adds them. Each sum in two
    passes: the nodes' terms into work rows by the plain loop's operations, then added in increasing p.

    Parameters: nell, NSIZE; z1_of, z2_of [NSIZE]: Z1 and Z2 of each pair; npts and cn [CN_NPARAMS][npts]: the
        nodes; lx [nell]; WC [5][nsource][>=npts]; KIA [11][nell][>=npts]; table [2][NSIZE][nell], written.
    Returns: nothing.
    """
    tEE = np.empty(max(npts, 1))
    tBB = np.empty(max(npts, 1))
    for i in range(nell):
        for k in range(NSIZE):
            z1 = z1_of[k]
            z2 = z2_of[k]
            l = lx[i]
            ell = l + 0.5
            ell4 = ell*ell*ell*ell
            ell_pf = l*(l-1.)*(l+1.)*(l+2.)/ell4
            for p in range(npts):
                fK = cn[CN_FK, p]
                amp = (cn[CN_DCHIDA, p]/(fK*fK))*ell_pf
                tEE[p] = _int_for_C_ss_tomo_limber_tatt_EE_core_nb(
                    KIA[10, i, p], WC[0, z1, p], WC[0, z2, p], WC[1, z1, p], WC[1, z2, p],
                    WC[2, z1, p], WC[2, z2, p], WC[3, z1, p], WC[3, z2, p], WC[4, z1, p], WC[4, z2, p],
                    KIA[0, i, p], KIA[1, i, p], KIA[2, i, p], KIA[3, i, p],
                    KIA[4, i, p], KIA[5, i, p], KIA[6, i, p]) * amp * cn[CN_WT, p]
                tBB[p] = _int_for_C_ss_tomo_limber_tatt_BB_core_nb(
                    KIA[10, i, p], WC[0, z1, p], WC[0, z2, p], WC[1, z1, p], WC[1, z2, p],
                    WC[2, z1, p], WC[2, z2, p], WC[3, z1, p], WC[3, z2, p], WC[4, z1, p], WC[4, z2, p],
                    KIA[7, i, p], KIA[8, i, p], KIA[9, i, p]) * amp * cn[CN_WT, p]
            sEE = 0.0
            sBB = 0.0
            for p in range(npts):
                sEE += tEE[p]
                sBB += tBB[p]
            table[0, k, i] = sEE
            table[1, k, i] = sBB


# ---------------------------------------------------------------------------
# Batch computation of shear-shear C_l at arbitrary multipole values.
#
# Unlike C_ss_tomo_limber_nointerp_batch (which takes a contiguous integer
# range lmin..lmax-1 and writes into Cl[k][l] indexed by multipole), this
# version takes an arbitrary array of ell values and writes results into
# output arrays indexed 0..nell-1: entry i belongs to ells[i], with no
# multipole-to-index correspondence, so the ell values need not be
# integers, contiguous, or start anywhere in particular.
#
# Designed for the fourier-space likelihood (roman_fourier) which evaluates
# C_l at a sparse set of ell values (like.ell[]).
#
# Cache invalidation:
# the static Gauss-Legendre table w, whose size is selected by
# abs(Ntable.high_def_integration), rebuilds when
# Ntable.random changes; the cosmo_nodes are rebuilt on every call (they
# depend on the current cosmology).
# ---------------------------------------------------------------------------

# Static locals of C_ss_tomo_limber_nointerp_ells (C lines 2876-2877).
_C_ss_tomo_limber_nointerp_ells_w = None
_C_ss_tomo_limber_nointerp_ells_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)


def C_ss_tomo_limber_nointerp_ells(ells: np.ndarray, nell: int, NSIZE: int, out_EE: np.ndarray,
                                   out_BB: np.ndarray) -> None:
    """C_l^EE and C_l^BB of every pair at any list of multipoles, by exact quadrature over the source range.

    Translates: cosmolike/cosmo2D.c#C_ss_tomo_limber_nointerp_ells (3ab49b0)

    Parameters:
      ells    - array of multipole values, length nell (need not be integers)
      nell    - number of multipole values
      NSIZE   - number of tomographic shear power spectra (= shear_Npowerspectra)
      out_EE  - output array [NSIZE][nell], indexed as out_EE[nz][i]
      out_BB  - output array [NSIZE][nell], indexed as out_BB[nz][i]

    Returns:
      nothing; the results are written into out_EE and out_BB
    """
    global _C_ss_tomo_limber_nointerp_ells_w
    cache = _C_ss_tomo_limber_nointerp_ells_cache

    # The Gauss-Legendre rule, rebuilt on Ntable.random (C lines 2878-2896).
    if None is _C_ss_tomo_limber_nointerp_ells_w or basics.fdiff2(cache[0], structs.Ntable.random):
        # Ntable.high_def_integration is the quadrature-accuracy knob the
        # interface writes from the yaml integration_accuracy key
        # (init_accuracy_boost). Its magnitude picks the fixed
        # Gauss-Legendre order in the ladder below; only abs() is ever
        # read - here and in every other ladder of this form.
        hdi = abs(structs.Ntable.high_def_integration)
        szint = (60 + 50*structs.Ntable.high_def_integration if settings.is_dc1() else 96 if (0 == hdi) else
                 128 if (1 == hdi) else
                 256 if (2 == hdi) else
                 512 if (3 == hdi) else
                 1024 if (4 == hdi) else
                 2048 if (5 == hdi) else
                 4096 if (6 == hdi) else 8192)
        if _C_ss_tomo_limber_nointerp_ells_w is not None:
            gsl.gsl_integration_glfixed_table_free(_C_ss_tomo_limber_nointerp_ells_w)
        _C_ss_tomo_limber_nointerp_ells_w = basics.malloc_gslint_glfixed(szint)
        cache[0] = structs.Ntable.random
    w = _C_ss_tomo_limber_nointerp_ells_w

    # The source range and its nodes (C lines 2898-2901).
    amin = 1./(redshift_spline.zmax_source_photoz() + 1.)  # shifted support
    amax = 1./(1.+max(structs.redshift.shear_zdist_zall[structs.RANGE_MIN], 1e-6))

    cn = create_cosmo_nodes(amin, amax, w)

    # The count check (C lines 2903-2906).
    if nell <= 0:
        log.log_fatal("nell = %d <= 0", nell)
        raise SystemExit(1)

    # The engine, and the copy out (C lines 2908-2920).
    tmp = basics.malloc3d(2, NSIZE, nell)
    basics.zero3d(tmp, 2, NSIZE, nell)

    C_ss_tomo_limber_work(cn, ells, nell, NSIZE, tmp)

    for k in range(NSIZE):
        for i in range(nell):
            out_EE[k, i] = tmp[0, k, i]
            out_BB[k, i] = tmp[1, k, i]

    tmp = None; free_cosmo_nodes(cn)  # free(tmp): nothing in Python


# ---------------------------------------------------------------------------
# Batch shear-shear Limber C_l at the integer multipoles l = lmin..lmax-1,
# written at their own index: Cl[0][nz][l] (EE) and Cl[1][nz][l] (BB).
# Thin wrapper around C_ss_tomo_limber_nointerp_ells.
#
# Example: xi_pm_tomo calls it with lmin = 1 and lmax = limits.LMIN_tab
# for the multipoles below the interpolation table; Cl[0/1][nz][0] is
# left untouched.
# ---------------------------------------------------------------------------
def C_ss_tomo_limber_nointerp_batch(lmin: int, lmax: int, NSIZE: int, Cl: np.ndarray) -> None:
    """C_l^EE and C_l^BB of every pair at the integer multipoles lmin..lmax-1, written at index l.

    Translates: cosmolike/cosmo2D.c#C_ss_tomo_limber_nointerp_batch (3ab49b0)

    Parameters:
      lmin  - first multipole (inclusive)
      lmax  - last multipole (exclusive)
      NSIZE - number of tomo shear power spectra (= shear_Npowerspectra)
      Cl    - output [2][NSIZE][>= lmax], indexed Cl[0/1][nz][l] (EE/BB)

    Returns:
      nothing; the result is written into Cl
    """
    # The multipoles (C lines 2948-2958).
    nell = lmax - lmin
    if nell <= 0:
        log.log_fatal("lmax = %d <= lmin = %d", lmax, lmin)
        raise SystemExit(1)
    lx = basics.malloc1d(nell)
    for i in range(nell):
        lx[i] = float(lmin + i)
    tmp_EE = basics.malloc2d(NSIZE, nell)
    tmp_BB = basics.malloc2d(NSIZE, nell)

    # The batch, copied to index l (C lines 2960-2967).
    C_ss_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp_EE, tmp_BB)

    for k in range(NSIZE):
        for i in range(nell):
            Cl[0, k, lmin+i] = tmp_EE[k, i]
            Cl[1, k, lmin+i] = tmp_BB[k, i]

    # (C lines 2969-2971)
    # free(tmp_EE): nothing in Python
    tmp_EE = None
    # free(tmp_BB): nothing in Python
    tmp_BB = None
    # free(lx): nothing in Python
    lx = None


# ---------------------------------------------------------------------------
# Batch computation of the scale-cut derivative dC_ss/dlnk on a
# (ln k, ell) grid (2011.06469 eq 17).
#
# In the Limber integral each scale factor maps one-to-one onto
# k = (l + 1/2)/chi(a), so dC_ss/dlnk at a given (k, ell) is the per-chi
# C_ss integrand core/fK^2 evaluated at the single node with
# chi(a) = (l + 1/2)/k, times |dchi/dlnk| = chi: the per-node amplitude
# is 1/fK. Equivalently, it is the quadrature's per-a amplitude
# dchida/fK^2 times |da/dlnk| = fK/dchida - the dchida cancels. There is
# no quadrature sum here - every (k, ell, tomo pair) output is one core
# evaluation.
#
# Same design as C_ss_tomo_limber_work: precompute every expensive
# quantity per node - the nodes are the nlnk*nell grid points, flattened
# as p = f*nell + i so each fixed f is one contiguous stretch - then fill
# every (tomo pair, node) output with the always-TATT cores, which reduce
# identically to NLA when the KIA kernels stay zero. A node whose scale
# factor falls outside the source support (a outside (amin, amax)) keeps
# AMP = 0 and zeroed kernels, so its outputs are exactly 0.
#
# With normalize = 0 the output is dC_ss/dlnk itself - what the real-space
# dlnxi machinery needs, since it Legendre-sums dC over ell before
# normalizing by xi(theta). With normalize = 1 the function also computes
# C_ss(ell, pair) - the same quadrature machinery as C_ss_tomo_limber_work
# -and writes dlnC_ss/dlnk = dC/C: one thread team computes the C_ss rows
# and then fills the dC rows, dividing each one right after filling it,
# while it is still cache-hot. No separate C_ss batch call, no
# intermediate dC table, no second pass over the output.
#
# Cache invalidation:
# none - no static state; every call recomputes
# from its arguments after its own single-threaded warm-up.
# ---------------------------------------------------------------------------
def dC_ss_dlnk_tomo_limber_work(lnkx: np.ndarray, nlnk: int, lx: np.ndarray, nell: int, NSIZE: int, normalize: int,
                                table: np.ndarray) -> None:
    """The scale-cut response dC_ss/dlnk (or, with normalize = 1, dlnC_ss/dlnk) of every pair on a (ln k, ell) grid.

    Translates: cosmolike/cosmo2D.c#dC_ss_dlnk_tomo_limber_work (3ab49b0)

    Parameters:
      lnkx      - ln k grid values (length nlnk), k in (Mpc/h)^-1
      nlnk      - number of ln k grid values
      lx        - multipole values (length nell)
      nell      - number of multipole values
      NSIZE     - number of tomo shear power spectra (= shear_Npowerspectra)
      normalize - 1: write dlnC = dC/C_ss; 0: write dC
      table     - output [2][NSIZE][nlnk][nell]: EE and BB

    Returns:
      nothing; the result is written into table
    """
    # The guard, and the source range (C lines 3030-3032).
    halo_IA_unsupported("dC_ss_dlnk_tomo_limber_work")
    amin = 1./(redshift_spline.zmax_source_photoz() + 1.)  # shifted support
    amax = 1./(1. + max(structs.redshift.shear_zdist_zall[structs.RANGE_MIN], 1e-6))

    # -----------------------------------------------------------------------
    # Warm up all functions that lazily initialize internal static tables.
    # Must be called single-threaded before any parallel region touches them.
    # (C lines 3038-3058)
    # -----------------------------------------------------------------------
    if True:  # a block scope in C
        a = 0.5*(amin + amax)  # inside the source support
        chidchi = cosmo3D.chi_all(a)
        fK = chidchi.chi
        hoh0 = cosmo3D.hoverh0v2(a, chidchi.dchida)
        gf = cosmo3D.growfac(a)
        ell = lx[0] + 0.5
        _ = cosmo3D.a_chi(fK)
        _ = cosmo3D.f_K(fK)
        _ = radial_weights.W_kappa(a, fK, 0)
        _ = radial_weights.W_source(a, 0, hoh0)
        _ = IA.IA_A1_Z1(a, gf, 0)
        _ = IA.IA_A2_Z1(a, gf, 0)
        _ = IA.IA_BTA_Z1(a, gf, 0)
        _ = cosmo3D.Pdelta(ell/fK, a)
        _ = redshift_spline.Z1(0)
        _ = redshift_spline.Z2(0)
        if structs.nuisance.IA_MODEL == IA.IA_MODEL_TATT:
            if 0 == structs.nuisance.IA_code: pt_cfastpt.get_FPT_IA()

    # The grid check (C lines 3060-3063).
    if nlnk <= 0 or nell <= 0:
        log.log_fatal("nlnk = %d and nell = %d must be positive", nlnk, nell)
        raise SystemExit(1)

    # -----------------------------------------------------------------------
    # Allocate precomputed arrays (one entry per node p = f*nell + i)
    # (C lines 3068-3082)
    # -----------------------------------------------------------------------
    npts = nlnk*nell

    AMP = basics.malloc1d(npts)
    WC = basics.malloc3d(5, structs.redshift.shear_nbin, npts)
    basics.zero3d(WC, 5, structs.redshift.shear_nbin, npts)
    KIA = basics.malloc2d(11, npts)
    basics.zero2d(KIA, 11, npts)

    limTATT = np.empty(3)  # double limTATT[3] (uninitialized)
    if structs.nuisance.IA_MODEL == IA.IA_MODEL_TATT:
        if 0 == structs.nuisance.IA_code: pt_cfastpt.get_FPT_IA()
        limTATT[0] = math.log(structs.FPTIA.krange[structs.RANGE_MIN])
        limTATT[1] = math.log(structs.FPTIA.krange[structs.RANGE_MAX])
        limTATT[2] = (limTATT[1] - limTATT[0])/structs.FPTIA.N

    # -----------------------------------------------------------------------
    # Quadrature-side precompute (only when normalizing): C_ss needs its own
    # Gauss-Legendre node set along the line of sight, because the C_ell sum
    # runs over quadrature nodes, not (k, ell) grid nodes. Same machinery
    # and layouts as C_ss_tomo_limber_work: radial weights and IA amplitudes
    # per (source bin, node) in WCq, P_delta plus TATT kernels per
    # (ell, node) in KIAq (there k = (l + 1/2)/chi varies with ell at fixed
    # node, so KIAq keeps the ell dimension the grid-side KIA does not need)
    # (C lines 3093-3147)
    # -----------------------------------------------------------------------
    w = None
    cn = cosmo_nodes()  # cosmo_nodes cn; declared without a value, set only when normalizing
    WCq = None
    KIAq = None
    CEE = None
    CBB = None
    if 1 == normalize:
        hdi = abs(structs.Ntable.high_def_integration)
        szint = (96 if (0 == hdi) else
                 128 if (1 == hdi) else
                 256 if (2 == hdi) else
                 512 if (3 == hdi) else
                 1024 if (4 == hdi) else
                 2048 if (5 == hdi) else
                 4096 if (6 == hdi) else 8192)
        w = basics.malloc_gslint_glfixed(szint)
        cn = create_cosmo_nodes(amin, amax, w)
        WCq = basics.malloc3d(5, structs.redshift.shear_nbin, cn.npts)
        KIAq = basics.malloc3d(11, nell, cn.npts)
        basics.zero3d(KIAq, 11, nell, cn.npts)
        CEE = basics.malloc2d(NSIZE, nell)
        CBB = basics.malloc2d(NSIZE, nell)
        # OpenMP: parallel for schedule(static) over p (C line 3115)
        for p in range(cn.npts):
            a = cn.data[CN_A, p]
            fK = cn.data[CN_FK, p]
            hoh0 = cn.data[CN_HOVERH0, p]
            gf = cn.data[CN_GROWFAC, p]
            g4 = gf*gf*gf*gf
            for b in range(structs.redshift.shear_nbin):
                WCq[0, b, p] = radial_weights.W_kappa(a, fK, b)
                WCq[1, b, p] = radial_weights.W_source(a, b, hoh0)
                WCq[2, b, p] = IA.IA_A1_Z1(a, gf, b)
                WCq[3, b, p] = IA.IA_A2_Z1(a, gf, b)
                WCq[4, b, p] = IA.IA_BTA_Z1(a, gf, b)
            for i in range(nell):
                ell = lx[i] + 0.5
                k = ell / fK
                lnk = math.log(k)
                KIAq[10, i, p] = cosmo3D.Pdelta(k, a)
                if structs.nuisance.IA_MODEL == IA.IA_MODEL_TATT:
                    if lnk >= limTATT[0] and lnk <= limTATT[1]:
                        r = (lnk - limTATT[0]) / limTATT[2]
                        b = int(math.floor(r))
                        dr = 0.0 if (b+1 >= structs.FPTIA.N) else r - b
                        idx = structs.FPTIA.N - 2 if (b+1 >= structs.FPTIA.N) else b
                        for m in range(10):
                            KIAq[m, i, p] = g4*basics.LERP(structs.FPTIA.tab[SS_IA_SRC[m]], idx, dr)

    # -----------------------------------------------------------------------
    # Precompute per node: the dlnk amplitude, radial weights and IA
    # amplitudes per source bin (WC, same layout as C_ss_tomo_limber_work),
    # and P_delta plus the TATT one-loop kernels (KIA; each node has a
    # single k, so KIA needs no separate ell dimension here)
    # (C lines 3155-3200)
    # -----------------------------------------------------------------------
    # OpenMP: parallel for collapse(2) schedule(static) over (f, i) (C line 3155)
    for f in range(nlnk):
        for i in range(nell):
            p = f*nell + i
            l = lx[i]
            ell = l + 0.5
            # the (k, ell) pair selects one Limber node: chi(a) = ell/k, with k
            # converted from h/Mpc to the code's units of H0/c (times
            # cosmology.coverH0 = c/H0 in Mpc/h)
            a = cosmo3D.a_chi(cosmo3D.f_K(ell/(math.exp(lnkx[f])*structs.cosmology.coverH0)))
            if not (a > amin and a < amax):
                AMP[p] = 0.0
                continue
            chidchi = cosmo3D.chi_all(a)
            growfac_a = cosmo3D.growfac(a)
            hoverh0 = cosmo3D.hoverh0v2(a, chidchi.dchida)
            fK = chidchi.chi
            k = ell/fK
            g4 = growfac_a*growfac_a*growfac_a*growfac_a
            ell4 = ell*ell*ell*ell
            # two spin-2 shear prefactors, as in C_ss_tomo_limber_work
            ell_prefactor = l*(l - 1.)*(l + 1.)*(l + 2.)/ell4
            AMP[p] = ell_prefactor/fK
            for b in range(structs.redshift.shear_nbin):
                WC[0, b, p] = radial_weights.W_kappa(a, fK, b)
                WC[1, b, p] = radial_weights.W_source(a, b, hoverh0)
                WC[2, b, p] = IA.IA_A1_Z1(a, growfac_a, b)
                WC[3, b, p] = IA.IA_A2_Z1(a, growfac_a, b)
                WC[4, b, p] = IA.IA_BTA_Z1(a, growfac_a, b)
            KIA[10, p] = cosmo3D.Pdelta(k, a)
            if structs.nuisance.IA_MODEL == IA.IA_MODEL_TATT:
                lnk = math.log(k)
                if lnk >= limTATT[0] and lnk <= limTATT[1]:
                    r = (lnk - limTATT[0]) / limTATT[2]
                    b = int(math.floor(r))
                    dr = 0.0 if (b+1 >= structs.FPTIA.N) else r - b
                    idx = structs.FPTIA.N - 2 if (b+1 >= structs.FPTIA.N) else b
                    for m in range(10):
                        KIA[m, p] = g4*basics.LERP(structs.FPTIA.tab[SS_IA_SRC[m]], idx, dr)

    # -----------------------------------------------------------------------
    # Main fill loop.
    #
    # Where the derivative differs from C_ss: in C_ss_tomo_limber_work each
    # output is a quadrature sum over the line of sight,
    #
    #   C_ss(l) = sum_p core(p) * (dchida[p]/fK[p]^2) * ell_prefactor * wt[p],
    #
    # because every scale factor contributes to one C_ell. Here each output
    # is one core evaluation with no reduction,
    #
    #   dC_ss/dlnk(k, l) = core(p(k, l)) * (1/fK) * ell_prefactor,
    #
    # because at fixed ell the Limber relation k = (l + 1/2)/chi picks a
    # single node p(k, l), and changing variables from a to ln k multiplies
    # the per-a integrand core * (dchida/fK^2) by |da/dlnk| = fK/dchida:
    # the dchida cancels and one power of 1/fK survives (2011.06469 eq 17).
    # AMP carries that per-node amplitude, with AMP = 0 marking nodes
    # outside the source support. The core functions and their inputs
    # (WC, KIA) are exactly the ones the C_ell sum uses: only the amplitude
    # and the absence of the sum differ.
    #
    # When normalizing, one thread team does everything: its first loop
    # computes the C_ss rows (the quadrature sum below, one row per tomo
    # pair - C_ss does not depend on k, so each row serves every f), and
    # after the loop's implicit barrier the same team fills the dC rows and
    # divides each one to dlnC = dC/C while it is still cache-hot. No
    # intermediate dC table exists and no pass re-reads the output.
    #
    # Always uses the TATT core function, which reduces identically to NLA
    # when the one-loop kernels (KIA[0..9], KIAq[0..9]) keep their zero
    # initialization, i.e. unless the IA model is TATT: every C2 and bta
    # term multiplies one of them.
    # This avoids the IA model switch inside the loop, so the SIMD body over
    # the nell contiguous nodes of each f sees only pure arithmetic.
    # The restrict pointers are hoisted before the inner loops to eliminate
    # gather instructions and enable contiguous vector loads.
    # (C lines 3240-3354)
    # -----------------------------------------------------------------------
    # OpenMP: parallel region (C lines 3240-3354); its two work-shared loops run in order
    if 1 == normalize:  # C_ss rows first: the division below reads them
        # OpenMP: for collapse(2) schedule(static) over (nz, i) (C line 3243)
        for nz in range(NSIZE):
            for i in range(nell):
                Z1NZ = redshift_spline.Z1(nz)
                Z2NZ = redshift_spline.Z2(nz)
                fKq = cn.data[CN_FK]
                dchida = cn.data[CN_DCHIDA]
                wt = cn.data[CN_WT]
                PK = KIAq[10, i]
                tt = KIAq[0, i]
                ta_dE1 = KIAq[1, i]
                ta_dE2 = KIAq[2, i]
                ta = KIAq[3, i]
                mixA = KIAq[4, i]
                mixB = KIAq[5, i]
                mixEE = KIAq[6, i]
                ttbb = KIAq[7, i]
                tabb = KIAq[8, i]
                mixbb = KIAq[9, i]
                WK1 = WCq[0, Z1NZ]
                WK2 = WCq[0, Z2NZ]
                WS1 = WCq[1, Z1NZ]
                WS2 = WCq[1, Z2NZ]
                C11 = WCq[2, Z1NZ]
                C12 = WCq[2, Z2NZ]
                C21 = WCq[3, Z1NZ]
                C22 = WCq[3, Z2NZ]
                bta1 = WCq[4, Z1NZ]
                bta2 = WCq[4, Z2NZ]
                l = lx[i]
                ell = l + 0.5
                ell4 = ell*ell*ell*ell
                ell_pf = l*(l - 1.)*(l + 1.)*(l + 2.)/ell4
                sEE = 0.0
                sBB = 0.0
                # OpenMP: simd reduction(+:sEE, sBB) over p; summed in order here (C line 3278)
                for p in range(cn.npts):
                    ampq = (dchida[p]/(fKq[p]*fKq[p]))*ell_pf
                    sEE += int_for_C_ss_tomo_limber_tatt_EE_core(
                        PK[p], WK1[p], WK2[p], WS1[p], WS2[p],
                        C11[p], C12[p], C21[p], C22[p], bta1[p], bta2[p],
                        tt[p], ta_dE1[p], ta_dE2[p], ta[p],
                        mixA[p], mixB[p], mixEE[p]) * ampq * wt[p]
                    sBB += int_for_C_ss_tomo_limber_tatt_BB_core(
                        PK[p], WK1[p], WK2[p], WS1[p], WS2[p],
                        C11[p], C12[p], C21[p], C22[p], bta1[p], bta2[p],
                        ttbb[p], tabb[p], mixbb[p]) * ampq * wt[p]
                CEE[nz, i] = sEE
                CBB[nz, i] = sBB
        # implicit barrier: C_ss rows complete before any division below

    # OpenMP: for collapse(2) schedule(static) over (nz, f) (C line 3296)
    for nz in range(NSIZE):
        for f in range(nlnk):
            Z1NZ = redshift_spline.Z1(nz)
            Z2NZ = redshift_spline.Z2(nz)
            amp = AMP[f*nell:]
            PK = KIA[10, f*nell:]
            tt = KIA[0, f*nell:]
            ta_dE1 = KIA[1, f*nell:]
            ta_dE2 = KIA[2, f*nell:]
            ta = KIA[3, f*nell:]
            mixA = KIA[4, f*nell:]
            mixB = KIA[5, f*nell:]
            mixEE = KIA[6, f*nell:]
            ttbb = KIA[7, f*nell:]
            tabb = KIA[8, f*nell:]
            mixbb = KIA[9, f*nell:]
            WK1 = WC[0, Z1NZ, f*nell:]
            WK2 = WC[0, Z2NZ, f*nell:]
            WS1 = WC[1, Z1NZ, f*nell:]
            WS2 = WC[1, Z2NZ, f*nell:]
            C11 = WC[2, Z1NZ, f*nell:]
            C12 = WC[2, Z2NZ, f*nell:]
            C21 = WC[3, Z1NZ, f*nell:]
            C22 = WC[3, Z2NZ, f*nell:]
            bta1 = WC[4, Z1NZ, f*nell:]
            bta2 = WC[4, Z2NZ, f*nell:]
            outEE = table[0, nz, f]
            outBB = table[1, nz, f]
            # OpenMP: simd over i (C line 3325)
            for i in range(nell):
                outEE[i] = int_for_C_ss_tomo_limber_tatt_EE_core(
                    PK[i], WK1[i], WK2[i], WS1[i], WS2[i],
                    C11[i], C12[i], C21[i], C22[i], bta1[i], bta2[i],
                    tt[i], ta_dE1[i], ta_dE2[i], ta[i],
                    mixA[i], mixB[i], mixEE[i]) * amp[i]
                outBB[i] = int_for_C_ss_tomo_limber_tatt_BB_core(
                    PK[i], WK1[i], WK2[i], WS1[i], WS2[i],
                    C11[i], C12[i], C21[i], C22[i], bta1[i], bta2[i],
                    ttbb[i], tabb[i], mixbb[i]) * amp[i]
            if 1 == normalize:  # dlnC = dC/C, dividing while the row is
                # cache-hot; a near-zero dC passes through and a near-zero C gives
                # 0, so the ratio never blows up where the spectra vanish
                cee = CEE[nz]
                cbb = CBB[nz]
                # OpenMP: simd over i (C line 3342)
                for i in range(nell):
                    dCEE = outEE[i]
                    CEEv = cee[i] if (math.fabs(dCEE) > 1e-30) else 1.0
                    outEE[i] = dCEE/CEEv if (math.fabs(CEEv) > 1e-30) else 0.0
                    dCBB = outBB[i]
                    CBBv = cbb[i] if (math.fabs(dCBB) > 1e-30) else 1.0
                    outBB[i] = dCBB/CBBv if (math.fabs(CBBv) > 1e-30) else 0.0
    # end of the parallel region

    # The scratch arrays (C lines 3355-3366).
    # free(AMP): nothing in Python
    AMP = None
    # free(WC): nothing in Python
    WC = None
    # free(KIA): nothing in Python
    KIA = None
    if 1 == normalize:
        # free(CEE): nothing in Python
        CEE = None
        # free(CBB): nothing in Python
        CBB = None
        # free(WCq): nothing in Python
        WCq = None
        # free(KIAq): nothing in Python
        KIAq = None
        free_cosmo_nodes(cn)
        gsl.gsl_integration_glfixed_table_free(w)


# ---------------------------------------------------------------------------
# Shared state between C_ss_tomo_limber (which builds the interpolation table)
# and C_ss_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
# values for real-space correlation functions).
#
# This avoids passing the table through function arguments, since both
# functions are called independently from different places (C_ss_tomo_limber
# from direct C_l queries, C_ss_tomo_limber_fill from xi_pm_tomo).
#
#   tab     - pointer to the cached table[2][shear_Npowerspectra][nell]
#             tab[0] = EE, tab[1] = BB (owned by C_ss_tomo_limber's static)
#   lim[0]  - log(l_min) of the interpolation grid
#   lim[1]  - log(l_max) of the interpolation grid
#   lim[2]  - uniform spacing in log(l): (lim[1] - lim[0]) / (nell - 1)
#   nell    - number of grid points in the interpolation table
# ---------------------------------------------------------------------------
class ss_struct:
    """The anonymous static struct of ss_ (C line 3384)."""

    def __init__(self) -> None:
        self.tab: np.ndarray | None = None
        self.lim: np.ndarray = np.zeros(3)
        self.nell: int = 0


ss_ = ss_struct()  # = {0}


# ---------------------------------------------------------------------------
# Shear-shear angular power spectrum C_l^EE or C_l^BB with interpolation.
#
# On first call (or when cosmology/nuisance parameters change), builds a
# log-spaced interpolation table covering l = LMIN_tab..LMAX using
# C_ss_tomo_limber_work, then caches it for subsequent lookups. Returns
# the interpolated value at the requested l via interpol1d.
#
# When Ntable.N_ell[NODES_COARSE] is active, the exact quadrature instead
# runs on the internal coarse grid and the house cubic spline
# upsamples onto the unchanged N_ell nodes (the strategy block inside
# explains why this wins).
#
# Why the table is shared through the ss_ static struct: the
# real-space projection (xi_pm_tomo) needs C_l at every integer
# multipole up to Ntable.LMAX ~ 1e5, for every tomographic pair,
# inside its Legendre/Hankel sums - millions of table reads per
# likelihood evaluation. Only the vectorized batch reader
# (C_ss_tomo_limber_fill, which runs the interpol1d linear read four
# multipoles at a time through AVX2 gathers) sustains that rate;
# calling this function one multipole at a time would dominate the
# whole evaluation.
#
# The struct is how the table travels between the two functions.
# The builder (this function) and the reader (the _fill) never call
# each other - the real-space projection calls the builder once to
# refresh the table and then the reader, the C_ell paths call only the
# builder - so no argument list connects them. Instead the
# builder publishes the table pointer and the grid geometry (the
# ln(ell) limits, spacing and node count) in the file-scope struct,
# and the reader picks them up there.
#
# Cache invalidation:
# recomputes when any of these change:
#   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
#   redshift.random_shear, Ntable.random, include_halo_IA,
#   nuisance.random_ia_halo
# ---------------------------------------------------------------------------

# Static locals of C_ss_tomo_limber (C lines 3440-3452).
_C_ss_tomo_limber_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_C_ss_tomo_limber_table = None
_C_ss_tomo_limber_lim = np.zeros(3)
_C_ss_tomo_limber_nell = 0
_C_ss_tomo_limber_w = None
_C_ss_tomo_limber_lx = None
_C_ss_tomo_limber_ncoarse = 0   # active internal coarse grid size (0 = off)
_C_ss_tomo_limber_dlnc = 0.     # coarse grid spacing in ln(ell)
_C_ss_tomo_limber_lxc = None    # coarse ell nodes
_C_ss_tomo_limber_qidx = None   # fine node -> coarse interval (uniform
_C_ss_tomo_limber_qdel = None   #   grids: precomputed, no search)
_C_ss_tomo_limber_tabc = None   # coarse C_ell values
_C_ss_tomo_limber_cspl = None   # natural-cubic-spline c coefficients


def C_ss_tomo_limber(l: float, ni: int, nj: int, EE: int) -> float:
    """The cached, interpolated C_l^EE or C_l^BB of the pair (ni, nj), the table rebuilt when its inputs change.

    Translates: cosmolike/cosmo2D.c#C_ss_tomo_limber (3ab49b0)

    Parameters:
      l  - multipole moment (continuous, interpolated from the cached table)
      ni - first source redshift bin index
      nj - second source redshift bin index
      EE - 1 for E-mode, 0 for B-mode

    Returns:
      C_l^EE (EE=1) or C_l^BB (EE=0) for the (ni, nj) bin pair
    """
    global _C_ss_tomo_limber_table, _C_ss_tomo_limber_nell, _C_ss_tomo_limber_w, _C_ss_tomo_limber_lx
    global _C_ss_tomo_limber_ncoarse, _C_ss_tomo_limber_dlnc, _C_ss_tomo_limber_lxc, _C_ss_tomo_limber_qidx
    global _C_ss_tomo_limber_qdel, _C_ss_tomo_limber_tabc, _C_ss_tomo_limber_cspl
    cache = _C_ss_tomo_limber_cache
    lim = _C_ss_tomo_limber_lim

    # The allocation tier, keyed on Ntable.random alone (C lines 3454-3469).
    # `cosmolike/cosmo2D.c`, suspected bug 1: the table is sized by tomo.shear_Npowerspectra but rebuilt only when
    # Ntable.random changes.
    if None is _C_ss_tomo_limber_table or basics.fdiff2(cache[4], structs.Ntable.random):
        _C_ss_tomo_limber_nell = int(structs.Ntable.N_ell[structs.NODES_DENSE])
        nell = _C_ss_tomo_limber_nell
        lim[0] = math.log(max(structs.limits.LMIN_tab - 1., 1.0))
        lim[1] = math.log(structs.Ntable.LMAX + 1)
        lim[2] = (lim[1] - lim[0]) / (float(nell) - 1.)

        if _C_ss_tomo_limber_table is not None: _C_ss_tomo_limber_table = None  # free(table): nothing in Python
        _C_ss_tomo_limber_table = basics.malloc3d(2, structs.tomo.shear_Npowerspectra, nell)
        table = _C_ss_tomo_limber_table
        basics.zero3d(table, 2, structs.tomo.shear_Npowerspectra, nell)

        # The table published for C_ss_tomo_limber_fill (C lines 3465-3469).
        ss_.tab = table
        ss_.lim[0] = lim[0]
        ss_.lim[1] = lim[1]
        ss_.lim[2] = lim[2]
        ss_.nell = nell

        # The Gauss-Legendre rule (C lines 3471-3480).
        hdi = abs(structs.Ntable.high_def_integration)
        szint = (60 + 50*structs.Ntable.high_def_integration if settings.is_dc1() else 96 if (0 == hdi) else
                 128 if (1 == hdi) else
                 256 if (2 == hdi) else
                 512 if (3 == hdi) else
                 1024 if (4 == hdi) else
                 2048 if (5 == hdi) else
                 4096 if (6 == hdi) else 8192)
        if _C_ss_tomo_limber_w is not None: gsl.gsl_integration_glfixed_table_free(_C_ss_tomo_limber_w)
        _C_ss_tomo_limber_w = basics.malloc_gslint_glfixed(szint)

        # The dense ell nodes (C lines 3482-3486).
        if _C_ss_tomo_limber_lx is not None: _C_ss_tomo_limber_lx = None  # free(lx): nothing in Python
        _C_ss_tomo_limber_lx = basics.malloc1d(nell)
        for i in range(nell):
            _C_ss_tomo_limber_lx[i] = math.exp(lim[0] + i * lim[2])

        # Coarse-grid workspace (the strategy is explained where the grid
        # is used, in the refill block below): every allocation lives
        # here, in the Ntable rebuild block; the per-cosmology refill only
        # fills. The pieces are:
        #   lxc        - the ncoarse ell nodes, log-spaced over the same
        #                [lim[0], lim[1]] range as the fine table
        #   tabc, cspl - the coarse C_ell values and their cubic-spline
        #                coefficients, one row per (EE/BB, bin pair)
        #   qidx, qdel - for each fine node, the coarse interval it falls
        #                in and its ln(ell) offset from that interval's
        #                left node: both grids are uniform in ln(ell) with
        #                shared endpoints, so this is pure grid geometry,
        #                computed once - no search of any kind at refill
        # (C lines 3501-3547)
        if _C_ss_tomo_limber_lxc is not None: _C_ss_tomo_limber_lxc = None    # free(lxc); lxc = NULL
        if _C_ss_tomo_limber_qidx is not None: _C_ss_tomo_limber_qidx = None  # free(qidx); qidx = NULL
        if _C_ss_tomo_limber_qdel is not None: _C_ss_tomo_limber_qdel = None  # free(qdel); qdel = NULL
        if _C_ss_tomo_limber_tabc is not None: _C_ss_tomo_limber_tabc = None  # free(tabc); tabc = NULL
        if _C_ss_tomo_limber_cspl is not None: _C_ss_tomo_limber_cspl = None  # free(cspl); cspl = NULL
        nc = int(structs.Ntable.N_ell[structs.NODES_COARSE])
        _C_ss_tomo_limber_ncoarse = nc if (nc > 3 and nc < nell) else 0
        ncoarse = _C_ss_tomo_limber_ncoarse
        if ncoarse > 0:
            _C_ss_tomo_limber_dlnc = (lim[1] - lim[0]) / (float(ncoarse) - 1.0)
            dlnc = _C_ss_tomo_limber_dlnc
            _C_ss_tomo_limber_lxc = basics.malloc1d(ncoarse)
            for i in range(ncoarse):
                _C_ss_tomo_limber_lxc[i] = math.exp(lim[0] + i*dlnc)
            _C_ss_tomo_limber_qidx = np.empty(nell, dtype=np.int32)  # malloc(sizeof(int) * nell)
            _C_ss_tomo_limber_qdel = basics.malloc1d(nell)
            for i in range(nell):
                # Where does fine node i sit on the coarse grid? Both grids
                # run over the same [lim[0], lim[1]] in ln(ell), so the map
                # is pure arithmetic:
                #
                #   fine node i -> ln(ell) = lim[0] + i*lim[2]
                #               -> r = i*lim[2]/dlnc   (coarse spacings in)
                #               -> j = (int) r         (interval's left node)
                #               -> qdel = (r - j)*dlnc (offset inside it)
                #
                # The spline evaluates on interval [j, j+1], so the largest
                # legal j is ncoarse-2, the left node of the last interval.
                #
                # Why the clamp: at the shared top endpoint, i*lim[2] and
                # (ncoarse-1)*dlnc are two floating-point roundings of the
                # same length lim[1] - lim[0]. r can therefore land one ulp
                # above ncoarse-1 and truncate to j = ncoarse-1 - one past
                # the last interval. The clamp moves that node back onto the
                # last interval, where it evaluates at (at most one ulp
                # past) the interval's right endpoint.
                r = float(i) * lim[2] / dlnc
                j = int(r)
                if j > ncoarse - 2:
                    j = ncoarse - 2
                _C_ss_tomo_limber_qidx[i] = j
                _C_ss_tomo_limber_qdel[i] = (r - j) * dlnc  # offset from node j, in ln(ell)
            _C_ss_tomo_limber_tabc = basics.malloc3d(2, structs.tomo.shear_Npowerspectra, ncoarse)
            _C_ss_tomo_limber_cspl = basics.malloc3d(2, structs.tomo.shear_Npowerspectra, ncoarse)

    table = _C_ss_tomo_limber_table
    nell = _C_ss_tomo_limber_nell
    w = _C_ss_tomo_limber_w
    lx = _C_ss_tomo_limber_lx
    ncoarse = _C_ss_tomo_limber_ncoarse
    dlnc = _C_ss_tomo_limber_dlnc
    lxc = _C_ss_tomo_limber_lxc
    qidx = _C_ss_tomo_limber_qidx
    qdel = _C_ss_tomo_limber_qdel
    tabc = _C_ss_tomo_limber_tabc
    cspl = _C_ss_tomo_limber_cspl

    # The refill, on every input's tag (C lines 3549-3556).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_shear) or
            basics.fdiff2(cache[2], structs.nuisance.random_ia) or
            basics.fdiff2(cache[3], structs.redshift.random_shear) or
            basics.fdiff2(cache[4], structs.Ntable.random) or
            basics.fdiff2(cache[5], int(include_halo_IA)) or
            basics.fdiff2(cache[6], structs.nuisance.random_ia_halo)):
        # The source range and its nodes (C lines 3557-3560).
        amin = 1./(redshift_spline.zmax_source_photoz() + 1.)  # shifted support
        amax = 1./(1.+max(structs.redshift.shear_zdist_zall[structs.RANGE_MIN], 1e-6))

        cn = create_cosmo_nodes(amin, amax, w)

        if ncoarse > 0:
            # ---------------------------------------------------------------
            # The internal coarse grid: general strategy.
            #
            # The real-space projections (xi_pm_tomo, via the shared ss_
            # struct and C_ss_tomo_limber_fill) read this table at every
            # integer ell up to Ntable.LMAX inside their Legendre
            # sums. At that call rate only the optimized, vectorized linear
            # read is affordable: a cubic-spline lookup per ell would
            # dominate the whole evaluation.
            #
            # A linear read, however, is only accurate on a dense table -
            # and each dense-table node costs one exact Limber
            # quadrature, which is the expensive part.
            #
            # The coarse grid splits the difference: a cubic spline carries
            # far more accuracy per node than a linear segment, so the
            # expensive quadratures run on few nodes and a cheap cubic
            # upsampling fills the dense table:
            #
            #   exact Limber quadrature on ncoarse nodes
            #     -> spline_coeffs_uniform: one tridiagonal solve per row
            #     -> Horner evaluation at the precomputed fine offsets
            #     -> the unchanged dense table
            #     -> the same fast linear reads by every consumer
            #
            # This is safe because
            # C_ss is smooth in ln(ell); C_gg keeps the exact grid - its
            # BAO wiggles would be undersampled (see its header).
            # (C lines 3592-3603)
            # ---------------------------------------------------------------
            basics.zero3d(tabc, 2, structs.tomo.shear_Npowerspectra, ncoarse)

            C_ss_tomo_limber_work(cn, lxc, ncoarse, structs.tomo.shear_Npowerspectra,
                                  tabc)

            hc = dlnc
            inv_hc = 1.0/dlnc
            dense_nb = accel.USE_NUMBA  # the Numba kernel of the two loops below (accel.py)
            for c in range(2 if dense_nb else 0):
                _limber_coarse_to_dense_nb(structs.tomo.shear_Npowerspectra, ncoarse, nell, hc, inv_hc, qidx, qdel,
                                           tabc[c], cspl[c], table[c])
            # OpenMP: parallel for collapse(2) schedule(static) over (c, nz) (C line 3599)
            for c in range(0 if dense_nb else 2):
                for nz in range(structs.tomo.shear_Npowerspectra):
                    basics.spline_coeffs_uniform(tabc[c, nz], ncoarse, hc, cspl[c, nz])
            # Upsampling. On interval [x_j, x_j + h] the house spline
            # (spline_coeffs_uniform) is the cubic
            #
            #   S(x_j + dx) = y_j + b dx + c_j dx^2 + d dx^3
            #
            # where c is the coefficient array the tridiagonal solve above
            # produced: the spline's second derivative / 2, with natural
            # boundaries c_0 = c_{n-1} = 0.
            #
            # The other two coefficients follow from two conditions:
            #
            #   S'' runs linearly from 2 c_j to 2 c_{j+1}
            #     -> d = (c_{j+1} - c_j) / (3 h)
            #
            #   S(x_{j+1}) = y_{j+1}, interpolate the right node
            #     -> b = (y_{j+1} - y_j)/h - h (c_{j+1} + 2 c_j)/3
            #
            # The polynomial is evaluated in Horner form; qidx/qdel hold
            # each fine node's precomputed interval j and offset dx.
            # (C lines 3624-3638)
            # OpenMP: parallel for collapse(3) schedule(static) over (c, nz, i) (C line 3624)
            for c in range(0 if dense_nb else 2):
                for nz in range(structs.tomo.shear_Npowerspectra):
                    for i in range(nell):
                        y = tabc[c, nz]
                        cc = cspl[c, nz]
                        j = int(qidx[i])
                        b = ((y[j+1] - y[j])*inv_hc
                             - hc*(cc[j+1] + 2.0*cc[j])/3.0)
                        d = (cc[j+1] - cc[j])/(3.0*hc)
                        table[c, nz, i] = (
                            y[j] + qdel[i]*(b + qdel[i]*(cc[j] + qdel[i]*d)))
        else:
            # The exact quadrature at every dense node (C lines 3640-3642).
            C_ss_tomo_limber_work(cn, lx, nell, structs.tomo.shear_Npowerspectra, table)

        free_cosmo_nodes(cn)

        # The tags (C lines 3646-3652).
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_shear
        cache[2] = structs.nuisance.random_ia
        cache[3] = structs.redshift.random_shear
        cache[4] = structs.Ntable.random
        cache[5] = int(include_halo_IA)
        cache[6] = structs.nuisance.random_ia_halo

    # The bin check, the range warnings, and the read (C lines 3655-3672).
    if (ni < 0 or ni > structs.redshift.shear_nbin - 1 or
            nj < 0 or nj > structs.redshift.shear_nbin - 1):
        log.log_fatal("error in selecting bin number (ni,nj) = [%d,%d]", ni, nj)
        raise SystemExit(1)
    lnl = math.log(l)
    if lnl < lim[0]:
        log.log_warn("l = %e < lmin = %e. Extrapolation adopted", l, math.exp(lim[0]))
    if lnl > lim[1]:
        log.log_warn("l = %e > lmax = %e. Extrapolation adopted", l, math.exp(lim[1]))
    q = redshift_spline.N_shear(ni, nj)
    if q < 0 or q > structs.tomo.shear_Npowerspectra - 1:
        log.log_fatal("internal logic error in selecting bin number")
        raise SystemExit(1)
    return basics.interpol1d(table[0, q] if (1 == EE) else table[1, q], nell, lim[0], lim[1], lim[2], lnl)


# ---------------------------------------------------------------------------
# Fast batch interpolation of the shear-shear C_l table at integer multipoles.
#
# Called by xi_pm_tomo to fill ~100k ell values for the Hankel transform
# C_l -> xi_pm(theta). Reading the ss_ table one ell at a time via interpol1d
# would be too slow; this function processes 4 ells per iteration using AVX2
# gather instructions (i32gather_pd) through limber_fill_interp.
#
# The EE and BB tables are interpolated simultaneously, sharing the index
# arithmetic (log-space position, clamping, fractional offset) across both.
#
# Requires C_ss_tomo_limber to have been called first to populate ss_.tab.
# (C lines 3675-3699)
# ---------------------------------------------------------------------------
def C_ss_tomo_limber_fill(nz: int, lmin: int, lmax: int, ln_ell: np.ndarray, out_EE: np.ndarray,
                          out_BB: np.ndarray) -> None:
    """Reads the ss_ table at every integer multipole in [lmin, lmax), EE and BB together.

    Translates: cosmolike/cosmo2D.c#C_ss_tomo_limber_fill (3ab49b0)

    Parameters:
      nz     - tomographic pair index (0..shear_Npowerspectra-1)
      lmin   - first ell to fill (inclusive)
      lmax   - last ell to fill (exclusive)
      ln_ell - precomputed log(l) array, indexed as ln_ell[l]
      out_EE - output array for E-mode C_l, indexed as out_EE[l]
      out_BB - output array for B-mode C_l, indexed as out_BB[l]

    Returns:
      nothing; the interpolated C_l are written into out_EE and out_BB at
      indices lmin..lmax-1
    """
    # The two tables and outputs, read together (C lines 3708-3712).
    tab = [ss_.tab[0][nz], ss_.tab[1][nz]]
    dst = [out_EE, out_BB]
    limber_fill_interp(2, tab, dst, lmin, lmax, ln_ell,
                       ss_.lim[0], 1.0/ss_.lim[2], ss_.nell)


# ---------------------------------------------------------------------------
# GS = GALAXY SHEAR (GGL)  (C lines 3715-3726)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# One-loop galaxy bias correction to the galaxy-matter cross spectrum.
# Pure arithmetic on preloaded scalars for SIMD vectorization.
#
# Computes: 0.5 * g4 * (b2*d1d2 + bs2*d1s2 + b3*d1p3) + bk*k^2*PK
#
# The 1/2: the galaxy density is expanded as
#   delta_g = b1*d + (b2/2)*d^2 + (bs2/2)*s^2 + (b3/2)*psi3 + ...
# so in the galaxy-matter cross each second-order operator carries its
# 1/2 into the correlator (the gg auto squares the expansion instead:
# 1/4 on operator autos, 1/2 on the b2-bs2 cross, 1 on operator-matter
# crosses - see C_gg_tomo_limber_work).
#
# The first three terms are the standard one-loop SPT contributions from
# second-order (b2), tidal (bs2), and third-order (b3) galaxy bias operators
# convolved with the corresponding matter field correlators (d1d2, d1s2, d1p3).
# The last term (bk*k^2*PK) is the higher-derivative counterterm that absorbs
# sensitivity to small-scale modes beyond the perturbative regime.
#
# This function returns the one-loop piece only - it does not include the
# tree-level b1*PK contribution, which is handled separately in the calling
# NLA/TATT core functions to enforce one-loop consistency (oneloop x linear IA
# only, avoiding two-loop cross terms).
# (C lines 3728-3767)
# ---------------------------------------------------------------------------
def int_for_C_gs_tomo_limber_bias_oneloop_core(k: float, PK: float, g4: float, b2: float, bs2: float, b3: float,
                                               bk: float, d1d2: float, d1s2: float, d1p3: float) -> float:
    """The one-loop galaxy bias correction to the galaxy-matter spectrum at one quadrature node.

    Translates: cosmolike/cosmo2D.c#int_for_C_gs_tomo_limber_bias_oneloop_core (3ab49b0)

    Parameters:
      k    - wavenumber k = (l+0.5) / fK
      PK   - P_delta(k, a): nonlinear matter power spectrum
      g4   - D(a)^4: fourth power of the linear growth factor
      b2   - gb2(z, nl): second-order galaxy bias
      bs2  - gbs2(z, nl): tidal (s^2) galaxy bias
      b3   - gb3(z, nl): third-order galaxy bias
      bk   - gbK(z, nl): higher-derivative bias coefficient
      d1d2 - P_{delta,delta2}(k): one-loop matter-b2 correlator
      d1s2 - P_{delta,s2}(k): one-loop matter-tidal correlator
      d1p3 - P_{delta,psi3}(k): one-loop matter-b3 correlator

    Returns:
      the one-loop galaxy bias correction at one quadrature node
    """
    # (C line 3781)
    return 0.5*g4*(b2*d1d2 + bs2*d1s2 + b3*d1p3) + (bk * k * k * PK)


# ---------------------------------------------------------------------------
# TATT galaxy-shear (galaxy-galaxy lensing) Limber integrand core.
# Pure arithmetic on preloaded scalars for SIMD vectorization.
#
# Extends the NLA core with tidal torquing (C2), density weighting
# (BTA) and one-loop IA kernels.
# The intrinsic alignment field is:
#   IA = C1*PK + IATATT
# where IATATT = C1*BTA*(ta_dE1 + ta_dE2) - 5*C2*(mixA + mixB) collects
# the density-weighted tidal alignment and quadratic tidal torquing terms.
# The 5 is the Blazek et al. 2019 C2 normalization that IA_A2_Z1 leaves
# out, one factor per power of the quadratic field (see the ss EE core);
# gs correlators are linear in C2, so no 25 appears here.
#
# Three physical contributions to <delta_g, kappa + IA>:
#
#   ft (galaxy density):  WGAL * [b1*(WK*PK - WS*IA) + oneloop*(WK - WS*C1)]
#   st (RSD):             WRSD * (WK*PK - WS*IA)
#   tt (magnification):   WMAG * bmag * ell_pf * (WK*PK - WS*IA)
#
# One-loop consistency: the TATT terms (C2, BTA, ta_dE, mix) are already
# one-loop order in the perturbative fields (products of two first-order
# tidal/density fields). Crossing them with the one-loop galaxy bias would
# produce two-loop contributions. Therefore:
#   - Tree-level galaxy (b1*PK) multiplies the full IA (C1*PK + IATATT)
#   - One-loop galaxy (oneloop) multiplies only linear IA (WK - WS*C1)
#   - RSD and magnification are tree-level, so they get the full IA
#
# Reduces to the NLA product (WGAL*b1 + WMAG*ep*bmag + WRSD) *
# (WK - WS*C1) * PK when the TATT kernels (ta_dE1, ta_dE2, mixA, mixB)
# and oneloop are zero: every C2 and BTA term multiplies a kernel, and
# the caller's kernel table keeps its zero4d initialization unless the
# IA model is TATT.
# (C lines 3784-3840)
# ---------------------------------------------------------------------------
def int_for_C_gs_tomo_limber_tatt_core(PK: float, WK: float, WS: float, WGAL: float, WMAG: float, WRSD: float,
                                       C1: float, C2: float, BTA: float, ta_dE1: float, ta_dE2: float,
                                       mixA: float, mixB: float, b1: float, bmag: float, oneloop: float,
                                       bmag_ell_prefactor: float) -> float:
    """The galaxy-shear Limber integrand at one node (TATT, reducing to NLA), without amplitude and weight.

    Translates: cosmolike/cosmo2D.c#int_for_C_gs_tomo_limber_tatt_core (3ab49b0)

    Parameters:
      PK      - P_delta(k, a): nonlinear matter power spectrum
      WK      - W_kappa(a, fK, ns): lensing convergence kernel
      WS      - W_source(a, ns, h/h0): source galaxy distribution
      WGAL    - W_gal(a, nl, h/h0): lens galaxy distribution
      WMAG    - W_mag(a, fK, nl): magnification lensing kernel
      WRSD    - W_RSD(ell, a0, a1, nl): RSD kernel (0 if disabled)
      C1      - IA_A1(a, D, ns): linear tidal alignment amplitude
      C2      - IA_A2(a, D, ns): quadratic tidal alignment amplitude
      BTA     - IA_BTA(a, D, ns): density weighting of tidal field
      ta_dE1  - g4 * P_ta_dE1(k): tidal-density kernel (FPTIA.tab[2])
      ta_dE2  - g4 * P_ta_dE2(k): tidal-density kernel (FPTIA.tab[3])
      mixA    - g4 * P_mixA(k): mixed A kernel (FPTIA.tab[6])
      mixB    - g4 * P_mixB(k): mixed B kernel (FPTIA.tab[7])
      b1      - gb1(z, nl): linear galaxy bias
      bmag    - gbmag(z, nl): magnification bias coefficient
      oneloop - one-loop galaxy bias correction (from bias_oneloop_core)
      bmag_ell_prefactor - l*(l+1)/(l+0.5)^2: magnification ell prefactor

    Returns:
      the integrand value at one quadrature node (no dchida/fK^2 amplitude
      and no quadrature weight - the caller applies both)
    """
    # First term: delta_g_D x (delta_kappa + delta_IA)
    #             Here one-loop bias should only multiply
    #             linear part of IA (otherwise it is 2-loop)
    # Second Term: delta_RSD x (delta_kappa + delta_IA) (RSD)
    # Third Term:  delta_mu  x (delta_kappa + delta_IA) (magnification)
    # Where galaxy bias shows up? delta_g_D = b(z) x delta_m
    # For RSD delta_RSD \propto velocity divergence (not galaxy)
    # For delta_mu - magnification depends on matter
    # (C lines 3861-3874)
    IATATT = C1*BTA*(ta_dE1 + ta_dE2) - 5.0*C2*(mixA + mixB)
    IA = C1*PK + IATATT
    ft = WGAL*b1*(WK*PK - WS*IA) + WGAL*oneloop*(WK - WS*C1)
    st = WRSD*(WK*PK - WS*IA)
    tt = (WMAG*bmag_ell_prefactor*bmag)*(WK*PK - WS*IA)
    return ft + st + tt


# ---------------------------------------------------------------------------
# Single-ell galaxy-galaxy lensing C_l: a point diagnostic on the batch
# engine.
#
# Runs one C_gs_tomo_limber_nointerp_ells call at a single multipole and
# reads one entry, so it pays the whole-tomography batch cost per call
# (every enumerated lens-source pair is computed even though one number is
# returned). Never loop this over (l, nl, ns): call
# C_gs_tomo_limber_nointerp_ells once and index the result instead.
#
# Kept in the API as the exact per-multipole entry point of the probe (the
# C_ss_tomo_limber_nointerp pattern): notebooks evaluate single points
# here, and a per-integer-multipole Limber value is what a non-Limber
# pipeline consumes (C_gs_tomo backfills from the batch, not from this
# wrapper).
# (C lines 3877-3903)
# ---------------------------------------------------------------------------
def C_gs_tomo_limber_nointerp(l: float, nl: int, ns: int) -> float:
    """One C_l^gs at one multipole by exact quadrature, computing every ggl pair (slow: a diagnostic).

    Translates: cosmolike/cosmo2D.c#C_gs_tomo_limber_nointerp (3ab49b0)

    Parameters:
      l    - multipole moment
      nl   - lens redshift bin index (0..redshift.clustering_nbin-1)
      ns   - source redshift bin index (0..redshift.shear_nbin-1); (nl, ns)
             must be an enumerated ggl pair (test_zoverlap true), the pairs
             the data vector carries

    Returns:
      C_l^gs of the (nl, ns) pair with the full Limber model (nonlinear
      P_delta, one-loop bias when enabled, the configured IA model)
    """
    # Bin checks (C lines 3910-3919).
    if (nl < 0 or nl > structs.redshift.clustering_nbin - 1 or
            ns < 0 or ns > structs.redshift.shear_nbin - 1):
        log.log_fatal("invalid bin input (nl, ns) = (%d, %d)", nl, ns); raise SystemExit(1)
    nz = redshift_spline.N_ggl(nl, ns)
    if nz < 0:
        log.log_fatal("(nl, ns) = (%d, %d) is not an enumerated ggl pair", nl, ns)
        raise SystemExit(1)

    # One batch call at one multipole, one entry read (C lines 3920-3928).
    NSIZE = structs.tomo.ggl_Npowerspectra
    tmp = basics.malloc2d(NSIZE, 1)
    ell = l

    C_gs_tomo_limber_nointerp_ells(np.array([ell]), 1, NSIZE, tmp)  # &ell: a one-element array

    res = tmp[nz, 0]
    # free(tmp): nothing in Python
    tmp = None
    return res


# ---------------------------------------------------------------------------
# Core workhorse for all galaxy-shear C_l computations (both the interpolation
# table in C_gs_tomo_limber and the low-ell batch in C_gs_tomo_limber_nointerp_batch).
#
# Same design philosophy as C_ss_tomo_limber_work: precomputes all expensive
# quantities on a fixed grid of quadrature points, then evaluates the Limber
# integral for every (ell, tomo-pair) combination with SIMD-vectorized inner loops.
#
# Key difference from SS: galaxy-shear has different integration limits per
# lens bin (amin_lens, amax_lens vary with nl), so cosmo_nodes are created
# per lens bin (cn_all[clustering_nbin]) rather than a single global cn.
# The node count may differ between lens bins as well (cn_all[zl].npts):
# every per-node array below is padded to the largest count, npts_max,
# the precompute loops skip a bin's padding nodes, and each pair's sum
# runs over the nodes of its own lens bin only.
#
# Memory layout (npts = npts_max, the largest node count over the bins):
#   WB[10][clustering_nbin][npts]: lens weights and galaxy bias parameters
#     WB[0] = W_gal      (lens galaxy radial kernel)
#     WB[1] = W_mag       (magnification lensing kernel)
#     WB[2] = b1          (linear galaxy bias)
#     WB[3] = bmag        (magnification bias coefficient)
#     WB[4] = b2          (second-order galaxy bias, 0 if no oneloop)
#     WB[5] = bs2         (tidal galaxy bias, 0 if no oneloop)
#     WB[6] = b3          (third-order galaxy bias, 0 if no oneloop)
#     WB[7] = bK          (higher-derivative bias, 0 if no oneloop)
#     WB[8..9] = unused (allocated to 10 for alignment)
#   WC[5][clustering_nbin][shear_nbin][npts]: source weights and IA amplitudes
#     WC[0] = W_kappa     (lensing convergence kernel)
#     WC[1] = W_source    (source galaxy distribution)
#     WC[2] = IA_A1       (linear tidal alignment, C1)
#     WC[3] = IA_A2       (quadratic tidal alignment, C2)
#     WC[4] = IA_BTA      (density weighting of tidal field)
#   KIA[10][clustering_nbin][nell][npts]: power spectrum, RSD, IA and bias kernels
#     KIA[0]   = P_delta(k, a)
#     KIA[1]   = W_RSD(ell, a0, a1, nl) (0 if RSD disabled)
#     KIA[2..5] = TATT IA kernels (mixA, mixB, ta_dE1, ta_dE2), via GS_IA_SRC
#     KIA[6..8] = one-loop bias kernels (d1d2, d1s2, d1p3), via GS_BIAS_SRC
#     KIA[9]   = the separable P_lin of the linear term (table_lin)
#
# One-loop consistency: the inner loop calls _tatt_core which ensures
#   - tree-level galaxy (b1*PK) multiplies the full IA (C1*PK + TATT terms)
#   - one-loop galaxy (b1l from _bias_oneloop_core) multiplies only linear IA
#   (the TATT kernels and the one-loop bias are each already one-loop
#   order, so their cross terms would be two-loop and are dropped)
#
# Cache invalidation:
# none here - every input arrives precomputed; the
# warm-up prelude initializes the lazily-built statics of the kernel and
# power-spectrum functions single-threaded before the parallel regions.
#
# Why one call can fill both: the non-Limber C_gs_tomo needs both terms
# at the same multipoles. The nodes, the lens and source weights, the IA
# amplitudes and the RSD kernel are computed once; the sum runs once per
# output, the linear one reading the one-loop bias and TATT inputs at
# zero (their values in a linear-only call), so filling both at once is
# bitwise two separate calls.
# (C lines 3931-4003)
# ---------------------------------------------------------------------------

# The FKEM pivot switch of C lines 4184, 5457, 9195, and 9844: no build file defines it
# (-DCOSMO2D_FKEM_PIVOT_Z0 would define it); the later parts read this constant by its bare name.
COSMO2D_FKEM_PIVOT_Z0 = False


def C_gs_tomo_limber_work(cn_all: list, lx: np.ndarray, ell_prefactor: np.ndarray, ell_prefactor2: np.ndarray,
                          nell: int, table: np.ndarray | None, table_lin: np.ndarray | None) -> None:
    """The engine of every Limber C_l^gs: all ggl pairs at all multipoles, the full model and/or the linear term.

    Translates: cosmolike/cosmo2D.c#C_gs_tomo_limber_work (3ab49b0)

    Parameters:
      cn_all - array of cosmo_nodes, one per lens bin [clustering_nbin]
      lx     - array of multipole values, length nell
      ell_prefactor  - l*(l+1)/(l+0.5)^2 per ell (magnification)
      ell_prefactor2 - sqrt(l*(l-1)*(l+1)*(l+2))/(l+0.5)^2 per ell (shear)
      nell   - number of multipole values
      table  - output array [ggl_Npowerspectra][nell], the full model
               (Limber path; None: not computed)
      table_lin - output array [ggl_Npowerspectra][nell], the linear
               counterpart of the FFTLog term of C_gs_tomo ((D(a)/D(a_piv))^2
               P_lin(k, a_piv) per lens bin, no one-loop bias, IA through C1
               only; None: not computed)

    Returns:
      nothing; the results are written into table and table_lin
    """
    # -----------------------------------------------------------------------
    # Warm up all functions that lazily initialize internal static tables.
    # Must be called single-threaded before any parallel region touches them.
    # -----------------------------------------------------------------------
    # The linear term (table_lin) reads the one-loop bias and the TATT
    # kernels at zero (ZERO below), so the cores reduce to b1*P_lin times
    # (WK - WS*C1): exactly the physics of the FFTLog term.
    # -------------------------------------------------------------------------
    # HOD mode (include_HOD_GX = 1): the lens galaxies are the halo-model
    # occupation field. The density leg's power with matter is p_gm, and
    # its cross with the NLA alignment field is C1 p_gm (delta_I = C1
    # times the linear tidal field, so <delta_g delta_I> = C1 <delta_g
    # delta_m>); magnification traces matter and keeps the standard
    # term. Per quadrature node:
    #
    #   [ W_gal p_gm(k, a, zl) + W_mag ep b_mag P_delta ] (W_K - W_S C1)
    #
    # TATT crosses the density with one-loop tidal operators, which has
    # no HOD counterpart: TATT + HOD aborts (NLA only). RSD and the
    # one-loop bias are off in this mode, and HOD C_l^gs is Limber-only
    # (the FFTLog linear term aborts): run with adopt_limber_gs = 1.
    # -------------------------------------------------------------------------
    # The modes and their incompatible combinations (C lines 4036-4050).
    hod = include_HOD_GX
    # halo-model IA (include_halo_IA): the source IA leg becomes f_rc C1
    # P_delta f_2h + P_1h,dI (see C_ss_tomo_limber_work); Limber, NLA and
    # perturbative-bias galaxies only in this version
    halo_ia = include_halo_IA
    if 1 == halo_ia and (1 == hod or table_lin is not None):
        log.log_fatal("include_halo_IA: needs include_HOD_GX = 0 and the "
                      "Limber gs (adopt_limber_gs = 1)")
        raise SystemExit(1)
    if 1 == hod and table_lin is not None:
        log.log_fatal("HOD C_l^gs is Limber-only: set adopt_limber_gs = 1")
        raise SystemExit(1)

    # One-loop bias and RSD switches (C lines 4051-4060).
    nonlinear_bias = 0
    if table is not None and 0 == hod:
        nonlinear_bias = has_b2_galaxies()

    # RSD is not part of the HOD model (see the note above)
    rsd = 0
    if 1 == include_RSD_GS and 0 == hod:
        rsd = 1

    # The warm-up calls, results discarded ((void) in C) (C lines 4061-4110).
    cn = cn_all[0]
    a = cn.data[CN_A][0]
    fK = cn.data[CN_FK][0]
    hoh0 = cn.data[CN_HOVERH0][0]
    gf = cn.data[CN_GROWFAC][0]
    ell = lx[0] + 0.5
    radial_weights.W_gal(a, 0, hoh0)
    radial_weights.W_mag(a, fK, 0)
    radial_weights.W_kappa(a, fK, 0)
    radial_weights.W_source(a, 0, hoh0)
    IA.IA_A1_Z1(a, gf, 0)
    IA.IA_A2_Z1(a, gf, 0)
    IA.IA_BTA_Z1(a, gf, 0)
    cosmo3D.Pdelta(ell/fK, a)
    if table_lin is not None:
        cosmo3D.p_lin(ell/fK, a)
    bias.gb1(0.1, 0)
    bias.gbmag(0.1, 0)
    redshift_spline.ZL(0)
    redshift_spline.ZS(0)
    if 1 == hod:
        # halo.c builds its (a, ln k) tables inside its own OpenMP
        # regions; trigger them before this function's parallel regions
        halo.p_gm(ell/fK, a, 0)
    if 1 == halo_ia:
        halo.ia_f_red_central(a)
        halo.ia_p1h_dI(ell/fK, a)
    if 1 == nonlinear_bias:
        bias.gb2(0.1, 0)
        bias.gbs2(0.1, 0)
        bias.gb3(0.1, 0)
        bias.gbK(0.1, 0)
    if 1 == rsd:
        cosmo3D.a_chi(0.9)
        radial_weights.W_RSD(100, 0.9, 0.95, 0)
    if structs.nuisance.IA_MODEL == IA.IA_MODEL_TATT and table is not None:
        if 0 == structs.nuisance.IA_code: pt_cfastpt.get_FPT_IA()
    if 1 == nonlinear_bias:
        if 0 == structs.nuisance.IA_code:
            pt_cfastpt.get_FPT_bias()

    # -----------------------------------------------------------------------
    # Allocate precomputed arrays, padded to the largest node count over the
    # lens bins (the bins' counts may differ; see the header)
    # -----------------------------------------------------------------------
    # The padded size (C lines 4116-4121).
    npts_max = 0
    for zl in range(structs.redshift.clustering_nbin):
        if cn_all[zl].npts > npts_max:
            npts_max = cn_all[zl].npts

    # WB, WC, KIA, zeroed (C lines 4123-4136).
    WB = basics.malloc3d(10, structs.redshift.clustering_nbin, npts_max)
    basics.zero3d(WB, 10, structs.redshift.clustering_nbin, npts_max)

    WC = basics.malloc4d(5,
                         structs.redshift.clustering_nbin,
                         structs.redshift.shear_nbin,
                         npts_max)
    basics.zero4d(WC, 5, structs.redshift.clustering_nbin, structs.redshift.shear_nbin, npts_max)

    KIA = basics.malloc4d(10,
                          structs.redshift.clustering_nbin,
                          nell,
                          npts_max)
    basics.zero4d(KIA, 10, structs.redshift.clustering_nbin, nell, npts_max)

    # HOD galaxy-matter spectrum at the nodes: KH[0] = p_gm(k, a, zl)
    # (C lines 4138-4142)
    KH = None
    if 1 == hod:
        KH = basics.malloc4d(1, structs.redshift.clustering_nbin, nell, npts_max)

    # halo IA at the nodes: KHI[0] = P_delta f_2h, KHI[1] = P_1h,dI;
    # FRC = f_rc(a) per lens-bin node
    # (C lines 4144-4151)
    KHI = None
    FRC = None
    if 1 == halo_ia:
        KHI = basics.malloc4d(2, structs.redshift.clustering_nbin, nell, npts_max)
        FRC = basics.malloc2d(structs.redshift.clustering_nbin, npts_max)

    # The TATT and one-loop bias k ranges in ln k (C lines 4153-4176).
    limTATT = np.empty(3)  # double limTATT[3], uninitialized
    limbias = np.empty(3)  # double limbias[3], uninitialized
    tatt = int(structs.nuisance.IA_MODEL == IA.IA_MODEL_TATT and table is not None)
    if 1 == halo_ia and 1 == tatt:
        log.log_fatal("include_halo_IA supports the NLA model only")
        raise SystemExit(1)
    if 1 == hod and 1 == tatt:
        log.log_fatal("TATT with HOD has no tree-level density leg: "
                      "HOD C_l^gs supports NLA only")
        raise SystemExit(1)
    if tatt:
        if 0 == structs.nuisance.IA_code: pt_cfastpt.get_FPT_IA()
        limTATT[0] = math.log(structs.FPTIA.krange[structs.RANGE_MIN])
        limTATT[1] = math.log(structs.FPTIA.krange[structs.RANGE_MAX])
        limTATT[2] = (limTATT[1] - limTATT[0])/structs.FPTIA.N
    if 1 == nonlinear_bias:
        if 0 == structs.nuisance.IA_code: pt_cfastpt.get_FPT_bias()
        limbias[0] = math.log(structs.FPTbias.krange[structs.RANGE_MIN])
        limbias[1] = math.log(structs.FPTbias.krange[structs.RANGE_MAX])
        limbias[2] = (limbias[1] - limbias[0])/structs.FPTbias.N

    # FKEM pivot per lens bin, as in C_cl_tomo (see the note there);
    # COSMO2D_FKEM_PIVOT_Z0 selects the z = 0 anchor instead.
    # (C lines 4178-4192)
    apivw = np.empty(structs.MAX_SIZE_ARRAYS)    # uninitialized in C
    invgf2w = np.empty(structs.MAX_SIZE_ARRAYS)  # uninitialized in C
    if table_lin is not None:
        for i in range(structs.redshift.clustering_nbin):
            if COSMO2D_FKEM_PIVOT_Z0:  # #ifdef COSMO2D_FKEM_PIVOT_Z0 (not defined in the build)
                apivw[i] = 1.0
            else:
                apivw[i] = 1.0/(1.0 + redshift_spline.zmean(i))
            gfp = cosmo3D.growfac(apivw[i])
            invgf2w[i] = 1.0/(gfp*gfp)

    # per-thread scratch of the batched P reads (Pdelta_at_a: one call per
    # node, the z half of the table read once per node instead of once per
    # multipole): KPN[3t] = the node's Limber wavenumbers, KPN[3t+1] =
    # P_delta, KPN[3t+2] = P_lin(k, a_piv) of the linear term
    # (C lines 4194-4204)
    KPN = basics.malloc2d(3*omp.omp_get_max_threads(), nell)
    # the one-loop bias and TATT inputs of the linear term's sum: zero, as
    # in a linear-only call
    ZERO = basics.malloc1d(npts_max)
    for p in range(npts_max):
        ZERO[p] = 0.0

    # OpenMP: parallel region (C lines 4205-4329)
    # -----------------------------------------------------------------------
    # Precompute: lens weights, galaxy biases, source weights, IA amplitudes
    # -----------------------------------------------------------------------
    # OpenMP: for collapse(2) schedule(static) nowait over (zl, p) (C line 4210)
    # (C lines 4211-4238)
    weights_nb = False
    if accel.USE_NUMBA and 0 == nonlinear_bias:  # the Numba kernels of the loop below (accel.py), when they cover it
        nlens = structs.redshift.clustering_nbin
        cn_stack, npts_all = cosmo_nodes_stack(cn_all, nlens, npts_max)
        src_args = limber_source_args()
        weights_nb = src_args is not None and limber_lens_weights_numba(cn_stack, npts_all, nlens, WB)
        for zl in range(nlens if weights_nb else 0):
            weights_nb = weights_nb and _limber_source_weights_nb(
                npts_all[zl], cn_stack[zl, CN_A], cn_stack[zl, CN_FK], cn_stack[zl, CN_HOVERH0],
                cn_stack[zl, CN_GROWFAC], structs.redshift.shear_nbin, WC[:, zl], *src_args)
    for zl in range(0 if weights_nb else structs.redshift.clustering_nbin):
        for p in range(npts_max):
            cn = cn_all[zl]
            if p >= cn.npts:
                continue  # padding node: bin zl has fewer nodes
            a = cn.data[CN_A][p]
            z = 1.0/a - 1.0
            growfac_a = cn.data[CN_GROWFAC][p]
            WB[0, zl, p] = radial_weights.W_gal(cn.data[CN_A][p], zl, cn.data[CN_HOVERH0][p])
            WB[1, zl, p] = radial_weights.W_mag(cn.data[CN_A][p], cn.data[CN_FK][p], zl)
            WB[2, zl, p] = bias.gb1(z, zl)
            WB[3, zl, p] = bias.gbmag(z, zl)
            if 1 == nonlinear_bias:
                WB[4, zl, p] = bias.gb2(z, zl)
                WB[5, zl, p] = bias.gbs2(z, zl)
                WB[6, zl, p] = bias.gb3(z, zl)
                WB[7, zl, p] = bias.gbK(z, zl)
            for zs in range(structs.redshift.shear_nbin):
                WC[0, zl, zs, p] = radial_weights.W_kappa(cn.data[CN_A][p], cn.data[CN_FK][p], zs)
                WC[1, zl, zs, p] = radial_weights.W_source(cn.data[CN_A][p], zs, cn.data[CN_HOVERH0][p])
                WC[2, zl, zs, p] = IA.IA_A1_Z1(a, growfac_a, zs)
                WC[3, zl, zs, p] = IA.IA_A2_Z1(a, growfac_a, zs)
                WC[4, zl, zs, p] = IA.IA_BTA_Z1(a, growfac_a, zs)

    # -----------------------------------------------------------------------
    # Precompute: P(k,a), RSD, TATT kernels, one-loop bias kernels
    #
    # Threaded over (bin, node), the multipoles in the inner loop: one
    # batched P read per node (see KPN).
    # -----------------------------------------------------------------------
    # OpenMP: for collapse(2) schedule(static) over (zl, p) (C line 4245)
    # (C lines 4246-4327)
    p_nb = False
    if accel.USE_NUMBA and 0 == hod and 0 == rsd and not tatt and 0 == nonlinear_bias:  # the Numba kernel of the
        nlens = structs.redshift.clustering_nbin                                         # loop below (accel.py)
        cn_stack, npts_all = cosmo_nodes_stack(cn_all, nlens, npts_max)
        p_nb = table is None or limber_p_nodes_numba(cn_stack, npts_all, nlens, lx, nell, False, False, apivw,
                                                     invgf2w, KIA[0])
        if p_nb and table_lin is not None:
            p_nb = limber_p_nodes_numba(cn_stack, npts_all, nlens, lx, nell, True, True, apivw, invgf2w, KIA[9])
    for zl in range(0 if p_nb else structs.redshift.clustering_nbin):
        for p in range(npts_max):
            cn = cn_all[zl]
            if p >= cn.npts:
                continue  # padding node: bin zl has fewer nodes
            # P_delta, and the P_lin(k, a_piv) of the separable linear term
            kn = KPN[3*omp.omp_get_thread_num()]
            pn = KPN[3*omp.omp_get_thread_num() + 1]
            pl = KPN[3*omp.omp_get_thread_num() + 2]
            if accel.USE_NUMBA:  # the loop below as one array operation, element by element the same
                kn[:nell] = (lx[:nell] + 0.5) / cn.data[CN_FK][p]
            else:
                for i in range(nell):
                    kn[i] = (lx[i] + 0.5) / cn.data[CN_FK][p]
            if table is not None:
                cosmo3D.Pdelta_at_a(cn.data[CN_A][p], kn, nell, pn)
            if table_lin is not None:
                cosmo3D.p_lin_at_a(apivw[zl], kn, nell, pl)
            if accel.USE_NUMBA and 0 == hod and 0 == rsd and not tatt and 0 == nonlinear_bias:
                # the loop below with HOD, RSD, TATT, and the one-loop bias off: the two copies, as array operations
                gf = cn.data[CN_GROWFAC][p]
                if table is not None:
                    KIA[0, zl, :nell, p] = pn[:nell]
                if table_lin is not None:
                    KIA[9, zl, :nell, p] = gf*gf*invgf2w[zl]*pl[:nell]
                continue
            for i in range(nell):
                a = cn.data[CN_A][p]
                fK = cn.data[CN_FK][p]
                ell = lx[i] + 0.5
                k = ell / fK
                lnk = math.log(k)
                # Linear term: the separable spectrum of the FFTLog term,
                # (D(a)/D(a_piv))^2 * P_lin(k, a_piv) anchored per lens bin,
                # never p_lin(k,a): only an identical separable form on both
                # sides lets the FFTLog/Limber pair cancel at high l.
                #
                # CAMB's growth is scale dependent (massive neutrinos); the
                # scale-dependent part lives in the Limber P_delta term,
                # where the FKEM split puts it.
                gf = cn.data[CN_GROWFAC][p]
                if table is not None:
                    KIA[0, zl, i, p] = pn[i]
                if table_lin is not None:
                    KIA[9, zl, i, p] = gf*gf*invgf2w[zl]*pl[i]
                if 1 == hod:
                    KH[0, zl, i, p] = halo.p_gm(k, a, zl)
                # RSD in Limber samples the kernel at two radii: the j_l''
                # of the exact velocity term couples neighboring Bessel
                # orders, so the extended-Limber W_RSD (radial_weights.c)
                # combines n(z)*H*f at the j_l peak chi_0 = (l+1/2)/k and at
                # the j_{l+1} peak chi_1 = (l+3/2)/k (here ell = l + 1/2,
                # so chi_0 = ell/k and chi_1 = (ell+1)/k). The gg and gk
                # copies of this recipe add a reach mask (see
                # C_gg_tomo_limber_work).
                # Question (see the page, question 3): the gs Limber RSD has no reach mask, unlike gg and gk.
                if 1 == rsd:
                    chi_0 = ell/k
                    chi_1 = (ell + 1.0)/k
                    a_0 = cosmo3D.a_chi(chi_0)
                    a_1 = cosmo3D.a_chi(chi_1)
                    KIA[1, zl, i, p] = radial_weights.W_RSD(ell, a_0, a_1, zl)
                if tatt:
                    if lnk >= limTATT[0] and lnk <= limTATT[1]:
                        r = (lnk - limTATT[0]) / limTATT[2]
                        b = int(math.floor(r))
                        dr = 0.0 if (b+1 >= structs.FPTIA.N) else r - b
                        idx = structs.FPTIA.N - 2 if (b+1 >= structs.FPTIA.N) else b
                        for m in range(4):
                            KIA[2+m, zl, i, p] = basics.LERP(structs.FPTIA.tab[GS_IA_SRC[m]], idx, dr)
                if 1 == nonlinear_bias:
                    if lnk >= limbias[0] and lnk <= limbias[1]:
                        r = (lnk - limbias[0]) / limbias[2]
                        b = int(math.floor(r))
                        dr = 0.0 if (b+1 >= structs.FPTbias.N) else r - b
                        idx = structs.FPTbias.N - 2 if (b+1 >= structs.FPTbias.N) else b
                        for m in range(3):
                            KIA[6+m, zl, i, p] = basics.LERP(structs.FPTbias.tab[GS_BIAS_SRC[m]], idx, dr)

    # -----------------------------------------------------------------------
    # Precompute (halo-model IA only): its own loop nests over every (lens
    # bin, ell, node), after P_delta is in place (as in C_ss_tomo_limber_work)
    # -----------------------------------------------------------------------
    # (C lines 4335-4362)
    if 1 == halo_ia:
        # OpenMP: parallel for collapse(2) schedule(static) over (zl, p) (C line 4336)
        for zl in range(structs.redshift.clustering_nbin):
            for p in range(npts_max):
                if p >= cn_all[zl].npts:
                    continue  # padding node: bin zl has fewer nodes
                FRC[zl, p] = halo.ia_f_red_central(cn_all[zl].data[CN_A][p])

        # OpenMP: parallel for collapse(3) schedule(static) over (zl, i, p) (C line 4346)
        for zl in range(structs.redshift.clustering_nbin):
            for i in range(nell):
                for p in range(npts_max):
                    if p >= cn_all[zl].npts:
                        continue  # padding node: bin zl has fewer nodes
                    a = cn_all[zl].data[CN_A][p]
                    k = (lx[i] + 0.5)/cn_all[zl].data[CN_FK][p]

                    KHI[0, zl, i, p] = KIA[0, zl, i, p]*halo.ia_window_2h(k)  # P f_2h
                    KHI[1, zl, i, p] = halo.ia_p1h_dI(k, a)                    # sats' dI

    # -----------------------------------------------------------------------
    # Main integration loop.
    # Always calls _tatt_core (it reduces to NLA when the TATT kernels
    # KIA[2..5] keep their zero4d initialization, i.e. without TATT).
    # restrict pointers hoisted for contiguous AVX2 loads.
    #
    # Ell prefactors (1812.05995 eqs 74-79):
    #   ell_prefactor  = l*(l+1)/(l+0.5)^2       (magnification)
    #   ell_prefactor2 = sqrt(l*(l-1)*(l+1)*(l+2))/(l+0.5)^2  (shear field)
    # w_gammat_tomo's bin-averaged kernel applies a further
    # sqrt((l-1)(l+2)/[l(l+1)]) relative to the d^l_{20} sum (see there).
    # -----------------------------------------------------------------------
    # OpenMP: parallel for collapse(2) schedule(static) over (j, i) (C line 4375)
    # (C lines 4376-4488)
    kernels = accel.USE_NUMBA and 0 == hod and 0 == halo_ia
    if kernels:  # the Numba kernel of the loop below (accel.py), for its last branch
        npairs = structs.tomo.ggl_Npowerspectra
        zl_of = np.array([redshift_spline.ZL(j) for j in range(npairs)], dtype=np.int64)
        zs_of = np.array([redshift_spline.ZS(j) for j in range(npairs)], dtype=np.int64)
        cn_stack, npts_all = cosmo_nodes_stack(cn_all, structs.redshift.clustering_nbin, npts_max)
        _C_gs_tomo_limber_sum_nb(npairs, nell, zl_of, zs_of, npts_all, cn_stack, lx, ell_prefactor, ell_prefactor2,
                                 WB, WC, KIA, table if table is not None else np.empty((0, 0)),
                                 table_lin if table_lin is not None else np.empty((0, 0)),
                                 table is not None, table_lin is not None)
    else:
        for j in range(structs.tomo.ggl_Npowerspectra):
            for i in range(nell):
                ZLNZ = redshift_spline.ZL(j)
                ZSNZ = redshift_spline.ZS(j)
                cn = cn_all[ZLNZ]
                npts = cn.npts  # the nodes of this pair's lens bin

                ell = lx[i] + 0.5
                ep = ell_prefactor[i]
                ep2 = ell_prefactor2[i]

                fK = cn.data[CN_FK]
                growfac = cn.data[CN_GROWFAC]
                dchida = cn.data[CN_DCHIDA]
                wt = cn.data[CN_WT]

                WK = WC[0, ZLNZ, ZSNZ]
                WS = WC[1, ZLNZ, ZSNZ]
                C1 = WC[2, ZLNZ, ZSNZ]
                C2 = WC[3, ZLNZ, ZSNZ]
                BTA = WC[4, ZLNZ, ZSNZ]

                WRSD = KIA[1, ZLNZ, i]
                WGAL = WB[0, ZLNZ]
                WMAG = WB[1, ZLNZ]
                b1 = WB[2, ZLNZ]
                bmag = WB[3, ZLNZ]

                # o = 0: the full model into table; o = 1: the linear term into
                # table_lin (PK = the separable P_lin, the one-loop bias and TATT
                # inputs at zero; no HOD and no halo IA, so always the plain sum)
                for o in range(2):
                    out = table if (0 == o) else table_lin
                    if out is None:
                        continue
                    b2 = WB[4, ZLNZ] if (0 == o) else ZERO
                    bs2 = WB[5, ZLNZ] if (0 == o) else ZERO
                    b3 = WB[6, ZLNZ] if (0 == o) else ZERO
                    bk = WB[7, ZLNZ] if (0 == o) else ZERO

                    PK = KIA[0, ZLNZ, i] if (0 == o) else KIA[9, ZLNZ, i]
                    mixA = KIA[2, ZLNZ, i] if (0 == o) else ZERO
                    mixB = KIA[3, ZLNZ, i] if (0 == o) else ZERO
                    ta_dE1 = KIA[4, ZLNZ, i] if (0 == o) else ZERO
                    ta_dE2 = KIA[5, ZLNZ, i] if (0 == o) else ZERO
                    d1d2 = KIA[6, ZLNZ, i] if (0 == o) else ZERO
                    d1s2 = KIA[7, ZLNZ, i] if (0 == o) else ZERO
                    d1p3 = KIA[8, ZLNZ, i] if (0 == o) else ZERO

                    sum = 0.0
                    if 0 == o and 1 == hod:
                        # PHYSICAL DERIVATION & LOGIC FLOW
                        # 1. lens leg = W_gal p_gm + W_mag ell_prefactor b_mag P_delta
                        #    (bias inside p_gm; magnification traces matter)
                        # 2. source leg = W_kappa - W_source C1           (NLA only)
                        # 3. C_l^gs = sum_p lens x source x (dchi/da) ep2 w_p / f_K^2
                        PGM = KH[0, ZLNZ, i]
                        # OpenMP: simd reduction(+:sum) (C line 4434); summed in order here
                        for p in range(npts):
                            amp = (dchida[p]/(fK[p]*fK[p]))*ep2
                            lens = WGAL[p]*PGM[p] + WMAG[p]*ep*bmag[p]*PK[p]
                            ans = lens*(WK[p] - WS[p]*C1[p])
                            sum += ans*amp*wt[p]
                    elif 0 == o and 1 == halo_ia:
                        # PHYSICAL DERIVATION & LOGIC FLOW (Fortuna et al. 2021)
                        # 1. lens leg = WGAL b1 + WMAG ep bmag + WRSD (perturbative)
                        # 2. source leg = WK P - WS (f_rc C1 P f_2h + P_1h,dI)
                        # 3. C_l^gs = sum_p [lens x source + WGAL oneloop (WK - WS f_rc
                        #    C1)] (dchi/da) ep2 w_p / f_K^2 - the one-loop bias meets
                        #    the tree-level IA only, as in the NLA core
                        PKT = KHI[0, ZLNZ, i]
                        P1DI = KHI[1, ZLNZ, i]
                        frc = FRC[ZLNZ]
                        # OpenMP: simd reduction(+:sum) (C line 4452); summed in order here
                        for p in range(npts):
                            g4 = growfac[p]*growfac[p]*growfac[p]*growfac[p]
                            k = ell / fK[p]
                            amp = (dchida[p]/(fK[p]*fK[p]))*ep2
                            b1l = int_for_C_gs_tomo_limber_bias_oneloop_core(k, PK[p], g4,
                                                                             b2[p], bs2[p], b3[p], bk[p], d1d2[p],
                                                                             d1s2[p], d1p3[p])
                            ia = frc[p]*C1[p]*PKT[p] + P1DI[p]
                            lens = WGAL[p]*b1[p] + WMAG[p]*ep*bmag[p] + WRSD[p]
                            source = WK[p]*PK[p] - WS[p]*ia
                            ans = (lens*source
                                   + WGAL[p]*b1l*(WK[p] - WS[p]*frc[p]*C1[p]))
                            sum += ans*amp*wt[p]
                    else:
                        # OpenMP: simd reduction(+:sum) (C line 4469); summed in order here
                        for p in range(npts):
                            g4 = growfac[p]*growfac[p]*growfac[p]*growfac[p]
                            k = ell / fK[p]
                            amp = (dchida[p]/(fK[p]*fK[p]))*ep2
                            b1l = int_for_C_gs_tomo_limber_bias_oneloop_core(k, PK[p], g4,
                                                                             b2[p], bs2[p], b3[p], bk[p], d1d2[p],
                                                                             d1s2[p], d1p3[p])
                            ans = int_for_C_gs_tomo_limber_tatt_core(PK[p], WK[p], WS[p],
                                                                     WGAL[p], WMAG[p], WRSD[p], C1[p], C2[p], BTA[p],
                                                                     g4*ta_dE1[p], g4*ta_dE2[p], g4*mixA[p],
                                                                     g4*mixB[p],
                                                                     b1[p], bmag[p], b1l, ep)
                            sum += ans*amp*wt[p]
                    out[j, i] = sum

    # free(WB), free(WC), free(KIA), free(KPN), free(ZERO), free(KH), free(KHI), free(FRC): nothing in Python
    # (C lines 4489-4496)
    WB = None; WC = None; KIA = None; KPN = None; ZERO = None
    if KH is not None:
        KH = None
    if KHI is not None:
        KHI = None
        FRC = None


# Twins of the integrand cores for the Numba kernels (accel.py): the same functions, compiled.
_int_for_C_gs_tomo_limber_bias_oneloop_core_nb = accel.njit_inline(int_for_C_gs_tomo_limber_bias_oneloop_core)
_int_for_C_gs_tomo_limber_tatt_core_nb = accel.njit_inline(int_for_C_gs_tomo_limber_tatt_core)


@accel.njit
def _C_gs_tomo_limber_sum_nb(npairs, nell, zl_of, zs_of, npts, cn, lx, ell_prefactor, ell_prefactor2, WB, WC, KIA,
                             table, table_lin, do_table, do_lin):
    """Numba kernel of C_gs_tomo_limber_work's main loop, its last branch (no HOD, no halo-model IA): the Limber
    sums over the lens bin's nodes, in increasing p, through the twins of the integrand cores, as the plain loop
    adds them; the linear term reads zeros for the one-loop bias and TATT inputs, as the plain loop's ZERO. Each
    sum in two passes: the nodes' terms into a work row by the plain loop's operations, then added in increasing p.

    Parameters: npairs, nell; zl_of, zs_of [npairs]: ZL and ZS of each pair; npts, cn: the nodes of the lens bins
        (cosmo_nodes_stack); lx, ell_prefactor, ell_prefactor2 [nell]; WB [10][nlens][>=npts_max]; WC
        [5][nlens][nsource][>=npts_max]; KIA [10][nlens][nell][>=npts_max]; table, table_lin [npairs][nell], written
        when do_table, do_lin.
    Returns: nothing.
    """
    term = np.empty(cn.shape[2])
    for j in range(npairs):
        for i in range(nell):
            zl = zl_of[j]
            zs = zs_of[j]
            ell = lx[i] + 0.5
            ep = ell_prefactor[i]
            ep2 = ell_prefactor2[i]
            for o in range(2):
                if (o == 0 and not do_table) or (o == 1 and not do_lin):
                    continue
                for p in range(npts[zl]):
                    fK = cn[zl, CN_FK, p]
                    growfac = cn[zl, CN_GROWFAC, p]
                    if o == 0:
                        b2 = WB[4, zl, p]; bs2 = WB[5, zl, p]; b3 = WB[6, zl, p]; bk = WB[7, zl, p]
                        PK = KIA[0, zl, i, p]
                        mixA = KIA[2, zl, i, p]; mixB = KIA[3, zl, i, p]
                        ta_dE1 = KIA[4, zl, i, p]; ta_dE2 = KIA[5, zl, i, p]
                        d1d2 = KIA[6, zl, i, p]; d1s2 = KIA[7, zl, i, p]; d1p3 = KIA[8, zl, i, p]
                    else:
                        b2 = 0.0; bs2 = 0.0; b3 = 0.0; bk = 0.0
                        PK = KIA[9, zl, i, p]
                        mixA = 0.0; mixB = 0.0; ta_dE1 = 0.0; ta_dE2 = 0.0
                        d1d2 = 0.0; d1s2 = 0.0; d1p3 = 0.0
                    g4 = growfac*growfac*growfac*growfac
                    k = ell / fK
                    amp = (cn[zl, CN_DCHIDA, p]/(fK*fK))*ep2
                    b1l = _int_for_C_gs_tomo_limber_bias_oneloop_core_nb(k, PK, g4, b2, bs2, b3, bk, d1d2, d1s2, d1p3)
                    ans = _int_for_C_gs_tomo_limber_tatt_core_nb(PK, WC[0, zl, zs, p], WC[1, zl, zs, p],
                                                                 WB[0, zl, p], WB[1, zl, p], KIA[1, zl, i, p],
                                                                 WC[2, zl, zs, p], WC[3, zl, zs, p], WC[4, zl, zs, p],
                                                                 g4*ta_dE1, g4*ta_dE2, g4*mixA, g4*mixB,
                                                                 WB[2, zl, p], WB[3, zl, p], b1l, ep)
                    term[p] = ans*amp*cn[zl, CN_WT, p]
                sum = 0.0
                for p in range(npts[zl]):
                    sum += term[p]
                if o == 0:
                    table[j, i] = sum
                else:
                    table_lin[j, i] = sum


# ---------------------------------------------------------------------------
# Batch galaxy-shear Limber C_l^gs at arbitrary multipole values, for every
# ggl pair: the entry point of C_gs_tomo_limber_work.
#
# Builds the Gauss-Legendre quadrature nodes of each lens bin on its Limber
# range [amin_lens, amax_lens], with resolution selected by
# Ntable.high_def_integration. Magnification extends the support: those
# bins get a separate foreground rule (see create_cosmo_nodes_lens).
# Also builds the ell prefactors
#
#   ell_prefactor  = l (l+1) / (l + 1/2)^2                  (magnification)
#   ell_prefactor2 = sqrt((l-1) l (l+1) (l+2)) / (l + 1/2)^2 (spin-2 shear)
#
# and hands everything to C_gs_tomo_limber_work.
#
# Two outputs, either may be NULL:
#   out     - the full model (P_delta, one-loop galaxy bias, NLA or TATT):
#             the Limber C_l of the likelihood
#             (C_gs_tomo_limber_nointerp_ells);
#   out_lin - the linear term that the non-Limber C_gs_tomo subtracts:
#             (D(a)/D(a_piv))^2 * P_lin(k, a_piv) per lens bin, b1 only,
#             IA through C1 only (the exact content of the FFTLog term).
# With both, one pass shares the nodes, the weights and the RSD kernel
# between them (see C_gs_tomo_limber_work), bitwise two separate calls.
#
# Example: w_gammat_tomo with like.adopt_limber[LIMBER_GS] = 0 calls C_gs_tomo,
# which calls this function once with ells = 0, 1, ..., 149 and both
# outputs to get both Limber terms of the non-Limber split at once.
#
# Cache invalidation:
# the static Gauss-Legendre table w, whose size is selected by
# abs(Ntable.high_def_integration), rebuilds when
# Ntable.random changes; the per-lens-bin cosmo_nodes are rebuilt on
# every call (they depend on the current cosmology).
# (C lines 4500-4544)
# ---------------------------------------------------------------------------

# Static locals (C lines 4553-4554).
_C_gs_tomo_limber_nl_lin_nointerp_ells_w = None
_C_gs_tomo_limber_nl_lin_nointerp_ells_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)


def C_gs_tomo_limber_nl_lin_nointerp_ells(ells: np.ndarray, nell: int, NSIZE: int, out: np.ndarray | None,
                                          out_lin: np.ndarray | None) -> None:
    """Builds the per-lens-bin nodes and the ell prefactors, then runs C_gs_tomo_limber_work for either or both
    outputs.

    Translates: cosmolike/cosmo2D.c#C_gs_tomo_limber_nl_lin_nointerp_ells (3ab49b0)

    Parameters:
      ells  - multipole values, length nell (need not be integers)
      nell  - number of multipole values
      NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
      out     - output [NSIZE][nell], the full model, indexed out[nz][i];
                pair nz is (ZL(nz), ZS(nz)) (None: not computed)
      out_lin - output [NSIZE][nell], the linear term (None: not computed)

    Returns:
      nothing; the results are written into out and out_lin
    """
    global _C_gs_tomo_limber_nl_lin_nointerp_ells_w
    cache = _C_gs_tomo_limber_nl_lin_nointerp_ells_cache

    # The Gauss-Legendre rule, rebuilt on Ntable.random (C lines 4555-4567).
    if _C_gs_tomo_limber_nl_lin_nointerp_ells_w is None or basics.fdiff2(cache[0], structs.Ntable.random):
        hdi = abs(structs.Ntable.high_def_integration)
        szint = (60 + 50*structs.Ntable.high_def_integration if settings.is_dc1() else 64 if (0 == hdi) else
                 128 if (1 == hdi) else
                 256 if (2 == hdi) else
                 512 if (3 == hdi) else
                 1024 if (4 == hdi) else
                 2048 if (5 == hdi) else
                 4096 if (6 == hdi) else 8192)
        if _C_gs_tomo_limber_nl_lin_nointerp_ells_w is not None:
            gsl.gsl_integration_glfixed_table_free(_C_gs_tomo_limber_nl_lin_nointerp_ells_w)
        _C_gs_tomo_limber_nl_lin_nointerp_ells_w = basics.malloc_gslint_glfixed(szint)
        cache[0] = structs.Ntable.random
    w = _C_gs_tomo_limber_nl_lin_nointerp_ells_w

    # The nodes of each lens bin, and the input checks (C lines 4569-4579).
    cn_all = [None] * structs.redshift.clustering_nbin  # cosmo_nodes cn_all[clustering_nbin]
    for zl in range(structs.redshift.clustering_nbin):
        cn_all[zl] = create_cosmo_nodes_lens(zl, w)
    if nell <= 0:
        log.log_fatal("nell = %d <= 0", nell); raise SystemExit(1)
    if out is None and out_lin is None:
        log.log_fatal("no output requested"); raise SystemExit(1)

    # The scratch outputs (C lines 4580-4589).
    tmp_table = None
    if out is not None:
        tmp_table = basics.malloc2d(NSIZE, nell)
        basics.zero2d(tmp_table, NSIZE, nell)
    tmp_lin = None
    if out_lin is not None:
        tmp_lin = basics.malloc2d(NSIZE, nell)
        basics.zero2d(tmp_lin, NSIZE, nell)

    # The ell prefactors (C lines 4591-4598).
    ep1 = basics.malloc1d(nell)
    ep2 = basics.malloc1d(nell)
    for i in range(nell):
        ep1[i] = ells[i]*(ells[i] + 1.)/((ells[i] + 0.5)*(ells[i] + 0.5))

        tmp = (ells[i] - 1.)*ells[i]*(ells[i] + 1.)*(ells[i] + 2.)
        ep2[i] = math.sqrt(tmp)/((ells[i] + 0.5)*(ells[i] + 0.5)) if (tmp > 0) else 0.0

    # The engine (C line 4600).
    C_gs_tomo_limber_work(cn_all, ells, ep1, ep2, nell, tmp_table, tmp_lin)

    # Copy out (C lines 4602-4611).
    for k in range(NSIZE):
        for i in range(nell):
            if out is not None:
                out[k, i] = tmp_table[k, i]
            if out_lin is not None:
                out_lin[k, i] = tmp_lin[k, i]

    # free(tmp_table), free(tmp_lin), free(ep1), free(ep2): nothing in Python; the nodes released
    # (C lines 4613-4625)
    if tmp_table is not None:
        tmp_table = None
    if tmp_lin is not None:
        tmp_lin = None
    ep1 = None; ep2 = None

    for zl in range(structs.redshift.clustering_nbin):
        free_cosmo_nodes(cn_all[zl])

    return


# ---------------------------------------------------------------------------
# One of the two outputs of C_gs_tomo_limber_nl_lin_nointerp_ells:
# use_linear_ps = 0 the full model, 1 the linear term of the non-Limber
# split.
# (C lines 4629-4642)
# ---------------------------------------------------------------------------
def C_gs_tomo_limber_linpsopt_nointerp_ells(ells: np.ndarray, nell: int, NSIZE: int, use_linear_ps: int,
                                            out: np.ndarray) -> None:
    """One of the two outputs: the full model (use_linear_ps = 0) or the linear term (1).

    Translates: cosmolike/cosmo2D.c#C_gs_tomo_limber_linpsopt_nointerp_ells (3ab49b0)

    Parameters:
      ells  - multipole values, length nell (need not be integers)
      nell  - number of multipole values
      NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
      use_linear_ps - 1 = linear term of the non-Limber split, 0 = full model
      out   - output [NSIZE][nell], indexed out[nz][i]

    Returns:
      nothing; the result is written into out
    """
    # (C lines 4651-4656)
    if 0 == use_linear_ps:
        C_gs_tomo_limber_nl_lin_nointerp_ells(ells, nell, NSIZE, out, None)
    else:
        C_gs_tomo_limber_nl_lin_nointerp_ells(ells, nell, NSIZE, None, out)


# ---------------------------------------------------------------------------
# Batch galaxy-shear Limber C_l^gs (full model) at arbitrary multipole
# values: C_gs_tomo_limber_linpsopt_nointerp_ells with use_linear_ps = 0.
# Used by the Fourier-space data vectors (Limber case), the notebook
# wrapper C_gs_tomo_limber_cpp, and C_gs_tomo_limber_nointerp_batch.
# (C lines 4659-4673)
# ---------------------------------------------------------------------------
def C_gs_tomo_limber_nointerp_ells(ells: np.ndarray, nell: int, NSIZE: int, out: np.ndarray) -> None:
    """The full Limber C_l^gs model of every ggl pair at a list of multipoles.

    Translates: cosmolike/cosmo2D.c#C_gs_tomo_limber_nointerp_ells (3ab49b0)

    Parameters:
      ells  - multipole values, length nell (need not be integers)
      nell  - number of multipole values
      NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
      out   - output [NSIZE][nell], indexed out[nz][i]

    Returns:
      nothing; the result is written into out
    """
    # (C line 4681)
    C_gs_tomo_limber_linpsopt_nointerp_ells(ells, nell, NSIZE, 0, out)


# ---------------------------------------------------------------------------
# Batch galaxy-shear Limber C_l at the integer multipoles l = lmin..lmax-1,
# written at their own index: Cl[nz][l]. Thin wrapper around
# C_gs_tomo_limber_nointerp_ells.
#
# Example: w_gammat_tomo calls it with lmin = 1 and lmax = limits.LMIN_tab
# for the multipoles below the interpolation table; Cl[nz][0] is left
# untouched.
# (C lines 4684-4701)
# ---------------------------------------------------------------------------
def C_gs_tomo_limber_nointerp_batch(lmin: int, lmax: int, NSIZE: int, Cl: np.ndarray) -> None:
    """The full Limber C_l^gs at l = lmin..lmax-1, written at index l.

    Translates: cosmolike/cosmo2D.c#C_gs_tomo_limber_nointerp_batch (3ab49b0)

    Parameters:
      lmin  - first multipole (inclusive)
      lmax  - last multipole (exclusive)
      NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
      Cl    - output [NSIZE][>= lmax], indexed Cl[nz][l]

    Returns:
      nothing; the result is written into Cl
    """
    # The multipoles (C lines 4709-4717).
    nell = lmax - lmin
    if nell <= 0:
        log.log_fatal("lmax = %d <= lmin = %d", lmax, lmin)
        raise SystemExit(1)
    lx = basics.malloc1d(nell)
    for i in range(nell):
        lx[i] = float(lmin + i)

    # The batch, written at index l (C lines 4719-4727).
    tmp = basics.malloc2d(NSIZE, nell)

    C_gs_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp)

    for k in range(NSIZE):
        for i in range(nell):
            Cl[k, lmin+i] = tmp[k, i]

    # free(tmp), free(lx): nothing in Python (C line 4729)
    tmp = None; lx = None


# ---------------------------------------------------------------------------
# Shared state between C_gs_tomo_limber (which builds the interpolation table)
# and C_gs_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
# values for real-space correlation functions).
#
#   tab     - pointer to the cached table[ggl_Npowerspectra][nell]
#             (owned by C_gs_tomo_limber's static)
#   lim[0]  - log(l_min) of the interpolation grid
#   lim[1]  - log(l_max) of the interpolation grid
#   lim[2]  - uniform spacing in log(l): (lim[1] - lim[0]) / (nell - 1)
#   nell    - number of grid points in the interpolation table
# (C lines 4732-4744)
# ---------------------------------------------------------------------------
class gs_struct:
    """The anonymous static struct of gs_ (C line 4744): the C_gs_tomo_limber table and its grid."""

    def __init__(self) -> None:
        self.tab = None              # double** tab
        self.lim = np.zeros(3)       # double lim[3]
        self.nell: int = 0           # int nell


gs_ = gs_struct()  # = {0}


# ---------------------------------------------------------------------------
# Galaxy-shear angular power spectrum C_l^gs with interpolation.
#
# On first call (or when cosmology/nuisance parameters change), builds a
# log-spaced interpolation table covering l = LMIN_tab..LMAX
# (Ntable.N_ell[NODES_DENSE] points) using C_gs_tomo_limber_work with
# per-lens-bin cosmo_nodes and precomputed ell prefactors, then caches
# it for subsequent lookups.
# Returns the interpolated value at the requested l via interpol1d.
#
# When Ntable.N_ell[NODES_COARSE] is active, the exact quadrature instead
# runs on the internal coarse grid and the house cubic spline
# upsamples onto the unchanged N_ell nodes (the strategy block inside
# explains why this wins).
#
# Why the table is shared through the gs_ static struct: the
# real-space projection (w_gammat_tomo) needs C_l at every integer
# multipole up to Ntable.LMAX ~ 1e5, for every tomographic pair,
# inside its Legendre/Hankel sums - millions of table reads per
# likelihood evaluation. Only the vectorized batch reader
# (C_gs_tomo_limber_fill, which runs the interpol1d linear read four
# multipoles at a time through AVX2 gathers) sustains that rate;
# calling this function one multipole at a time would dominate the
# whole evaluation.
#
# The struct is how the table travels between the two functions.
# The builder (this function) and the reader (the _fill) never call
# each other - the real-space projection calls the builder once to
# refresh the table and then the reader, the C_ell paths call only the
# builder - so no argument list connects them. Instead the
# builder publishes the table pointer and the grid geometry (the
# ln(ell) limits, spacing and node count) in the file-scope struct,
# and the reader picks them up there.
#
# Only lens-source pairs with redshift overlap contribute (test_zoverlap).
#
# Cache invalidation:
# the static table, grid limits, Gauss-Legendre table
# and ell arrays rebuild when the table is NULL or Ntable.random changes;
# the values refill when any of these change:
#   cosmology.random, nuisance.random_photoz_shear,
#   nuisance.random_photoz_clustering, nuisance.random_ia,
#   redshift.random_shear, redshift.random_clustering,
#   Ntable.random, nuisance.random_galaxy_bias, include_HOD_GX,
#   include_halo_IA, nuisance.random_ia_halo
# (C lines 4746-4800)
# ---------------------------------------------------------------------------

# Static locals (C lines 4807-4823).
_C_gs_tomo_limber_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_C_gs_tomo_limber_table = None
_C_gs_tomo_limber_nell = 0
_C_gs_tomo_limber_lim = np.zeros(3)
_C_gs_tomo_limber_w = None
_C_gs_tomo_limber_lx = None
_C_gs_tomo_limber_ep = None
_C_gs_tomo_limber_ep2 = None
_C_gs_tomo_limber_ncoarse = 0     # active internal coarse grid size (0 = off)
_C_gs_tomo_limber_dlnc = 0.       # coarse grid spacing in ln(ell)
_C_gs_tomo_limber_lxc = None      # coarse ell nodes
_C_gs_tomo_limber_epc = None      # coarse ell prefactors (as ep/ep2)
_C_gs_tomo_limber_ep2c = None
_C_gs_tomo_limber_qidx = None     # fine node -> coarse interval (uniform
_C_gs_tomo_limber_qdel = None     #   grids: precomputed, no search)
_C_gs_tomo_limber_tabc = None     # coarse C_ell values
_C_gs_tomo_limber_cspl = None     # natural-cubic-spline c coefficients


def C_gs_tomo_limber(l: float, ni: int, nj: int) -> float:
    """The cached C_l^gs table of every ggl pair, read by linear interpolation in ln(ell).

    Translates: cosmolike/cosmo2D.c#C_gs_tomo_limber (3ab49b0)

    Parameters:
      l  - multipole moment (continuous; outside the grid the lookup warns
           and extrapolates)
      ni - lens redshift bin
      nj - source redshift bin

    Returns:
      C_l^gs of the (ni, nj) pair; 0 for a pair excluded by test_zoverlap
    """
    global _C_gs_tomo_limber_table, _C_gs_tomo_limber_nell, _C_gs_tomo_limber_w, _C_gs_tomo_limber_lx
    global _C_gs_tomo_limber_ep, _C_gs_tomo_limber_ep2, _C_gs_tomo_limber_ncoarse, _C_gs_tomo_limber_dlnc
    global _C_gs_tomo_limber_lxc, _C_gs_tomo_limber_epc, _C_gs_tomo_limber_ep2c, _C_gs_tomo_limber_qidx
    global _C_gs_tomo_limber_qdel, _C_gs_tomo_limber_tabc, _C_gs_tomo_limber_cspl
    cache = _C_gs_tomo_limber_cache
    lim = _C_gs_tomo_limber_lim

    # `cosmolike/cosmo2D.c`, suspected bug 1: the table is sized by tomo.ggl_Npowerspectra but rebuilt only when
    # Ntable.random changes, so a later sample with more bins writes past its end.

    # --- The Ntable rebuild: the grid, the table, the rule, the ell arrays --- (C lines 4825-4954)
    if _C_gs_tomo_limber_table is None or basics.fdiff2(cache[6], structs.Ntable.random):
        _C_gs_tomo_limber_nell = structs.Ntable.N_ell[structs.NODES_DENSE]
        nell = _C_gs_tomo_limber_nell
        lim[0] = math.log(max(structs.limits.LMIN_tab, 1.0))
        lim[1] = math.log(structs.Ntable.LMAX + 1)
        lim[2] = (lim[1] - lim[0]) / (float(nell) - 1.0)

        if _C_gs_tomo_limber_table is not None:
            _C_gs_tomo_limber_table = None  # free(table): nothing in Python
        _C_gs_tomo_limber_table = basics.malloc2d(structs.tomo.ggl_Npowerspectra, nell)
        basics.zero2d(_C_gs_tomo_limber_table, structs.tomo.ggl_Npowerspectra, nell)

        # Published for C_gs_tomo_limber_fill (C lines 4835-4839).
        gs_.tab = _C_gs_tomo_limber_table
        gs_.lim[0] = lim[0]
        gs_.lim[1] = lim[1]
        gs_.lim[2] = lim[2]
        gs_.nell = nell

        # The Gauss-Legendre rule (C lines 4841-4851).
        hdi = abs(structs.Ntable.high_def_integration)
        szint = (60 + 50*structs.Ntable.high_def_integration if settings.is_dc1() else 64 if (0 == hdi) else
                 128 if (1 == hdi) else
                 256 if (2 == hdi) else
                 512 if (3 == hdi) else
                 1024 if (4 == hdi) else
                 2048 if (5 == hdi) else
                 4096 if (6 == hdi) else 8192)
        if _C_gs_tomo_limber_w is not None:
            gsl.gsl_integration_glfixed_table_free(_C_gs_tomo_limber_w)
        _C_gs_tomo_limber_w = basics.malloc_gslint_glfixed(szint)

        # The ell arrays (C lines 4853-4858; free: nothing in Python).
        _C_gs_tomo_limber_lx = basics.malloc1d(nell)
        _C_gs_tomo_limber_ep = basics.malloc1d(nell)
        _C_gs_tomo_limber_ep2 = basics.malloc1d(nell)
        lx = _C_gs_tomo_limber_lx
        ep = _C_gs_tomo_limber_ep
        ep2 = _C_gs_tomo_limber_ep2

        # Curved-sky (extended Limber) ell prefactors, tabulated per node
        # (1812.05995 eqs 74-79). The Limber kernel is evaluated at
        # k = (l + 1/2)/chi, and each projected field carries the
        # prefactor of its spin:
        #
        #   ep  = l(l+1)/(l+1/2)^2                  magnification (the
        #         angular Laplacian eigenvalue l(l+1) over the flat-sky
        #         (l+1/2)^2)
        #
        #   ep2 = sqrt((l-1)l(l+1)(l+2))/(l+1/2)^2  shear (the spin-2
        #         factor sqrt((l+2)!/(l-2)!) from two covariant
        #         derivatives acting on the lensing potential)
        #
        # Both approach 1 for l >> 1 (the flat-sky limit). At l = 1 the
        # (l-1) factor makes ep2 exactly zero - a spin-2 field has no
        # l < 2 multipoles - which the (tmp > 0) guard implements without
        # taking the sqrt of a negative rounding.
        # (C lines 4860-4883)
        for i in range(nell):
            lx[i] = math.exp(lim[0] + i * lim[2])
            ell = lx[i] + 0.5
            ep[i] = lx[i]*(lx[i]+1.)/(ell*ell)
            tmp = (lx[i]-1.)*lx[i]*(lx[i]+1.)*(lx[i]+2.)
            ep2[i] = math.sqrt(tmp)/(ell*ell) if (tmp > 0) else 0.0

        # Coarse-grid workspace (the strategy is explained where the grid
        # is used, in the refill block below): every allocation lives
        # here, in the Ntable rebuild block; the per-cosmology refill only
        # fills. The pieces are:
        #   lxc, epc, ep2c - the ncoarse ell nodes, log-spaced over the
        #                same [lim[0], lim[1]] range as the fine table,
        #                and their curved-sky prefactors: the same
        #                formulas tabulated for the fine grid above,
        #                evaluated on the coarse nodes
        #   tabc, cspl - the coarse C_ell values and their cubic-spline
        #                coefficients, one row per (lens, source) pair
        #   qidx, qdel - for each fine node, the coarse interval it falls
        #                in and its ln(ell) offset from that interval's
        #                left node: both grids are uniform in ln(ell) with
        #                shared endpoints, so this is pure grid geometry,
        #                computed once - no search of any kind at refill
        # (C lines 4885-4908; free: nothing in Python)
        _C_gs_tomo_limber_lxc = None
        _C_gs_tomo_limber_epc = None
        _C_gs_tomo_limber_ep2c = None
        _C_gs_tomo_limber_qidx = None
        _C_gs_tomo_limber_qdel = None
        _C_gs_tomo_limber_tabc = None
        _C_gs_tomo_limber_cspl = None
        nc = structs.Ntable.N_ell[structs.NODES_COARSE]
        _C_gs_tomo_limber_ncoarse = nc if (nc > 3 and nc < nell) else 0
        ncoarse = _C_gs_tomo_limber_ncoarse
        if ncoarse > 0:
            # The coarse nodes and prefactors (C lines 4910-4920).
            _C_gs_tomo_limber_dlnc = (lim[1] - lim[0]) / (float(ncoarse) - 1.0)
            dlnc = _C_gs_tomo_limber_dlnc
            _C_gs_tomo_limber_lxc = basics.malloc1d(ncoarse)
            _C_gs_tomo_limber_epc = basics.malloc1d(ncoarse)
            _C_gs_tomo_limber_ep2c = basics.malloc1d(ncoarse)
            lxc = _C_gs_tomo_limber_lxc
            epc = _C_gs_tomo_limber_epc
            ep2c = _C_gs_tomo_limber_ep2c
            for i in range(ncoarse):
                lxc[i] = math.exp(lim[0] + i*dlnc)
                ell = lxc[i] + 0.5
                epc[i] = lxc[i]*(lxc[i]+1.)/(ell*ell)
                tmp = (lxc[i]-1.)*lxc[i]*(lxc[i]+1.)*(lxc[i]+2.)
                ep2c[i] = math.sqrt(tmp)/(ell*ell) if (tmp > 0) else 0.0
            # The fine-to-coarse map (C lines 4921-4950).
            _C_gs_tomo_limber_qidx = np.empty(nell, dtype=np.int32)  # (int*) malloc(sizeof(int) * nell)
            _C_gs_tomo_limber_qdel = basics.malloc1d(nell)
            qidx = _C_gs_tomo_limber_qidx
            qdel = _C_gs_tomo_limber_qdel
            for i in range(nell):
                # Where does fine node i sit on the coarse grid? Both grids
                # run over the same [lim[0], lim[1]] in ln(ell), so the map
                # is pure arithmetic:
                #
                #   fine node i -> ln(ell) = lim[0] + i*lim[2]
                #               -> r = i*lim[2]/dlnc   (coarse spacings in)
                #               -> j = (int) r         (interval's left node)
                #               -> qdel = (r - j)*dlnc (offset inside it)
                #
                # The spline evaluates on interval [j, j+1], so the largest
                # legal j is ncoarse-2, the left node of the last interval.
                #
                # Why the clamp: at the shared top endpoint, i*lim[2] and
                # (ncoarse-1)*dlnc are two floating-point roundings of the
                # same length lim[1] - lim[0]. r can therefore land one ulp
                # above ncoarse-1 and truncate to j = ncoarse-1 - one past
                # the last interval. The clamp moves that node back onto the
                # last interval, where it evaluates at (at most one ulp
                # past) the interval's right endpoint.
                r = float(i) * lim[2] / dlnc
                j = int(r)
                if j > ncoarse - 2:
                    j = ncoarse - 2
                qidx[i] = j
                qdel[i] = (r - j) * dlnc  # offset from node j, in ln(ell)
            _C_gs_tomo_limber_tabc = basics.malloc2d(structs.tomo.ggl_Npowerspectra, ncoarse)
            _C_gs_tomo_limber_cspl = basics.malloc2d(structs.tomo.ggl_Npowerspectra, ncoarse)

    # Local names for the statics (pointers in C).
    table = _C_gs_tomo_limber_table
    nell = _C_gs_tomo_limber_nell
    ncoarse = _C_gs_tomo_limber_ncoarse

    # --- The refill: the quadrature, on the dense grid or on the coarse one with upsampling --- (C lines 4956-5066)
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_shear) or
            basics.fdiff2(cache[2], structs.nuisance.random_photoz_clustering) or
            basics.fdiff2(cache[3], structs.nuisance.random_ia) or
            basics.fdiff2(cache[4], structs.redshift.random_shear) or
            basics.fdiff2(cache[5], structs.redshift.random_clustering) or
            basics.fdiff2(cache[6], structs.Ntable.random) or
            basics.fdiff2(cache[7], structs.nuisance.random_galaxy_bias) or
            basics.fdiff2(cache[8], int(include_HOD_GX)) or
            basics.fdiff2(cache[9], int(include_halo_IA)) or
            basics.fdiff2(cache[10], structs.nuisance.random_ia_halo)):
        # per-lens-bin nodes (split rule with magnification, see
        # create_cosmo_nodes_lens)
        # (C lines 4968-4974)
        cn_all = [None] * structs.redshift.clustering_nbin  # cosmo_nodes cn_all[clustering_nbin]
        for zl in range(structs.redshift.clustering_nbin):
            cn_all[zl] = create_cosmo_nodes_lens(zl, _C_gs_tomo_limber_w)

        if ncoarse > 0:
            # ---------------------------------------------------------------
            # The internal coarse grid: general strategy.
            #
            # The real-space projections (w_gammat_tomo, via the shared gs_
            # struct and C_gs_tomo_limber_fill) read this table at every
            # integer ell up to Ntable.LMAX inside their Legendre
            # sums. At that call rate only the optimized, vectorized linear
            # read is affordable: a cubic-spline lookup per ell would
            # dominate the whole evaluation.
            #
            # A linear read, however, is only accurate on a dense table -
            # and each dense-table node costs one exact Limber
            # quadrature, which is the expensive part.
            #
            # The coarse grid splits the difference: a cubic spline carries
            # far more accuracy per node than a linear segment, so the
            # expensive quadratures run on few nodes and a cheap cubic
            # upsampling fills the dense table:
            #
            #   exact Limber quadrature on ncoarse nodes
            #     -> spline_coeffs_uniform: one tridiagonal solve per row
            #     -> Horner evaluation at the precomputed fine offsets
            #     -> the unchanged dense table
            #     -> the same fast linear reads by every consumer
            #
            # This is safe because
            # C_gs is smooth in ln(ell); C_gg keeps the exact grid - its
            # BAO wiggles would be undersampled (see its header).
            # ---------------------------------------------------------------
            # The coarse quadrature and the spline coefficients (C lines 5005-5014).
            tabc = _C_gs_tomo_limber_tabc
            cspl = _C_gs_tomo_limber_cspl
            qidx = _C_gs_tomo_limber_qidx
            qdel = _C_gs_tomo_limber_qdel
            basics.zero2d(tabc, structs.tomo.ggl_Npowerspectra, ncoarse)

            C_gs_tomo_limber_work(cn_all, _C_gs_tomo_limber_lxc, _C_gs_tomo_limber_epc, _C_gs_tomo_limber_ep2c,
                                  ncoarse, tabc, None)

            hc = _C_gs_tomo_limber_dlnc
            inv_hc = 1.0/_C_gs_tomo_limber_dlnc
            dense_nb = accel.USE_NUMBA  # the Numba kernel of the two loops below (accel.py)
            if dense_nb:
                _limber_coarse_to_dense_nb(structs.tomo.ggl_Npowerspectra, ncoarse, nell, hc, inv_hc, qidx, qdel,
                                           tabc, cspl, table)
            # OpenMP: parallel for schedule(static) over nz (C line 5011)
            for nz in range(0 if dense_nb else structs.tomo.ggl_Npowerspectra):
                basics.spline_coeffs_uniform(tabc[nz], ncoarse, hc, cspl[nz])
            # Upsampling. On interval [x_j, x_j + h] the house spline
            # (spline_coeffs_uniform) is the cubic
            #
            #   S(x_j + dx) = y_j + b dx + c_j dx^2 + d dx^3
            #
            # where c is the coefficient array the tridiagonal solve above
            # produced: the spline's second derivative / 2, with natural
            # boundaries c_0 = c_{n-1} = 0.
            #
            # The other two coefficients follow from two conditions:
            #
            #   S'' runs linearly from 2 c_j to 2 c_{j+1}
            #     -> d = (c_{j+1} - c_j) / (3 h)
            #
            #   S(x_{j+1}) = y_{j+1}, interpolate the right node
            #     -> b = (y_{j+1} - y_j)/h - h (c_{j+1} + 2 c_j)/3
            #
            # The polynomial is evaluated in Horner form; qidx/qdel hold
            # each fine node's precomputed interval j and offset dx.
            # OpenMP: parallel for collapse(2) schedule(static) over (nz, i) (C line 5034)
            # (C lines 5035-5045)
            for nz in range(0 if dense_nb else structs.tomo.ggl_Npowerspectra):
                for i in range(nell):
                    y = tabc[nz]
                    cc = cspl[nz]
                    j = int(qidx[i])
                    b = ((y[j+1] - y[j])*inv_hc
                         - hc*(cc[j+1] + 2.0*cc[j])/3.0)
                    d = (cc[j+1] - cc[j])/(3.0*hc)
                    table[nz, i] = y[j] + qdel[i]*(b + qdel[i]*(cc[j] + qdel[i]*d))
        else:
            # The dense grid, exact (C lines 5047-5049).
            C_gs_tomo_limber_work(cn_all, _C_gs_tomo_limber_lx, _C_gs_tomo_limber_ep, _C_gs_tomo_limber_ep2,
                                  nell, table, None)

        # The nodes released, and the tags stored (C lines 5051-5065).
        for zl in range(structs.redshift.clustering_nbin):
            free_cosmo_nodes(cn_all[zl])

        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_shear
        cache[2] = structs.nuisance.random_photoz_clustering
        cache[3] = structs.nuisance.random_ia
        cache[4] = structs.redshift.random_shear
        cache[5] = structs.redshift.random_clustering
        cache[6] = structs.Ntable.random
        cache[7] = structs.nuisance.random_galaxy_bias
        cache[8] = int(include_HOD_GX)
        cache[9] = int(include_halo_IA)
        cache[10] = structs.nuisance.random_ia_halo

    # --- The read --- (C lines 5068-5091)
    if (ni < 0 or ni > structs.redshift.clustering_nbin - 1 or
            nj < 0 or nj > structs.redshift.shear_nbin - 1):
        log.log_fatal("error in selecting bin number (ni, nj) = [%d,%d]", ni, nj)
        raise SystemExit(1)
    res = 0.0
    if redshift_spline.test_zoverlap(ni, nj):
        lnl = math.log(l)
        if lnl < lim[0]:
            log.log_warn("l = %e < lmin = %e. Extrapolation adopted", l, math.exp(lim[0]))
        if lnl > lim[1]:
            log.log_warn("l = %e > lmax = %e. Extrapolation adopted", l, math.exp(lim[1]))
        q = redshift_spline.N_ggl(ni, nj)
        if q < 0 or q > structs.tomo.ggl_Npowerspectra - 1:
            log.log_fatal("internal logic error in selecting bin number")
            raise SystemExit(1)
        res = basics.interpol1d(table[q], nell, lim[0], lim[1], lim[2], lnl)
    return res


# ---------------------------------------------------------------------------
# Fast batch interpolation of the galaxy-shear C_l table at integer multipoles.
#
# Called by w_gammat_tomo to fill ~100k ell values for the Hankel transform
# C_l -> gamma_t(theta). Uses limber_fill_interp which processes 4 ells per
# iteration via AVX2 gather instructions (i32gather_pd).
#
# Requires C_gs_tomo_limber to have been called first to populate gs_.tab.
# (C lines 5094-5111)
# ---------------------------------------------------------------------------
def C_gs_tomo_limber_fill(nz: int, lmin: int, lmax: int, ln_ell: np.ndarray, out: np.ndarray) -> None:
    """Reads the gs_ table at every integer multipole in [lmin, lmax).

    Translates: cosmolike/cosmo2D.c#C_gs_tomo_limber_fill (3ab49b0)

    Parameters:
      nz     - tomographic pair index (0..ggl_Npowerspectra-1)
      lmin   - first multipole to fill (inclusive)
      lmax   - last multipole to fill (exclusive)
      ln_ell - precomputed log(l) array, indexed by l
      out    - output C_l array, indexed by l

    Returns:
      nothing; the interpolated C_l are written into out at indices
      lmin..lmax-1
    """
    # (C lines 5120-5123)
    tab = [gs_.tab[nz]]
    dst = [out]
    limber_fill_interp(1, tab, dst, lmin, lmax, ln_ell,
                       gs_.lim[0], 1.0/gs_.lim[2], gs_.nell)


# ---------------------------------------------------------------------------
# GG = GALAXY CLUSTERING  (C lines 5126-5170)
# ---------------------------------------------------------------------------
# GG opens the four remaining probe families (GG, GK, KS, KK). Unlike SS
# and GS, these have Npowerspectra = nbin (auto-correlations only for GG,
# or one index per bin for GK/KS/KK), not nbin*(nbin+1)/2. GG, GK and KS
# use the same _work batch design as SS and GS (cosmo_nodes, precomputed
# radial weights and kernels, SIMD-vectorized quadrature); KK uses a
# scalar GSL quadrature per multipole (a single spectrum, no tomography).
#
# The vectorized _fill functions (C_gg_tomo_limber_fill, etc.) are used
# for the real-space Hankel transforms, sharing limber_fill_interp with
# the SS and GS probes.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Single-ell galaxy clustering C_l with the linear-spectrum switch: a point
# diagnostic on the batch engine.
#
# Runs one C_gg_tomo_limber_linpsopt_nointerp_ells call at a single
# multipole and reads one entry, so it pays the whole-tomography batch cost
# per call (every lens bin is computed even though one number is returned).
# Never loop this over (l, ni): call the batch once and index the result
# instead.
#
# Kept in the API as the exact per-multipole entry point of the probe (the
# C_ss_tomo_limber_nointerp pattern): notebooks evaluate single points
# here, and validation scripts compare the two use_linear_ps contents at
# one multipole (C_cl_tomo backfills from the batch, not from this
# wrapper).
# (C lines 5172-5203)
# ---------------------------------------------------------------------------
def C_gg_tomo_limber_linpsopt_nointerp(l: float, ni: int, nj: int, use_linear_ps: int) -> float:
    """One C_l^gg of lens bin ni at one multipole, full model or linear term, computing every bin (a diagnostic).

    Translates: cosmolike/cosmo2D.c#C_gg_tomo_limber_linpsopt_nointerp (3ab49b0)

    Parameters:
      l             - multipole moment
      ni            - lens redshift bin index (0..redshift.clustering_nbin-1)
      nj            - second lens redshift bin index; must equal ni (the data
                      vector carries clustering auto spectra only)
      use_linear_ps - 1: separable linear spectrum
                      (D(a)/D(a_piv))^2 P_lin(k, a_piv) per lens bin, no
                      one-loop bias (the linear term C_cl_tomo subtracts);
                      0: the full model

    Returns:
      C_l^gg of lens bin ni with the selected power-spectrum content
    """
    # Bin checks (C lines 5211-5219).
    if (ni < 0 or ni > structs.redshift.clustering_nbin - 1 or
            nj < 0 or nj > structs.redshift.clustering_nbin - 1):
        log.log_fatal("error in selecting bin number (ni, nj) = [%d,%d]", ni, nj)
        raise SystemExit(1)
    if ni != nj:
        log.log_fatal("cross-tomography (ni,nj) = (%d,%d) bins not supported", ni, nj)
        raise SystemExit(1)

    # One batch call at one multipole, one entry read (C lines 5220-5228).
    NSIZE = structs.redshift.clustering_nbin
    tmp = basics.malloc2d(NSIZE, 1)
    ell = l

    C_gg_tomo_limber_linpsopt_nointerp_ells(np.array([ell]), 1, NSIZE, use_linear_ps, tmp)  # &ell

    res = tmp[ni, 0]
    # free(tmp): nothing in Python
    tmp = None
    return res


# ---------------------------------------------------------------------------
# Single-ell galaxy clustering C_l using the nonlinear power spectrum.
#
# Convenience wrapper around C_gg_tomo_limber_linpsopt_nointerp with
# use_linear_ps = 0, matching the API pattern of the other probes
# (C_ss_tomo_limber_nointerp, C_gs_tomo_limber_nointerp): the same
# whole-tomography batch cost per call applies.
# (C lines 5231-5248)
# ---------------------------------------------------------------------------
def C_gg_tomo_limber_nointerp(l: float, ni: int, nj: int) -> float:
    """One C_l^gg of lens bin ni at one multipole, full model (a diagnostic).

    Translates: cosmolike/cosmo2D.c#C_gg_tomo_limber_nointerp (3ab49b0)

    Parameters:
      l    - multipole moment
      ni   - lens redshift bin index (0..redshift.clustering_nbin-1)
      nj   - second lens redshift bin index; must equal ni (the data vector
             carries clustering auto spectra only)

    Returns:
      C_l^gg of lens bin ni with the full Limber model (nonlinear P_delta,
      one-loop bias when enabled)
    """
    # (C line 5255)
    return C_gg_tomo_limber_linpsopt_nointerp(l, ni, nj, 0)


# ---------------------------------------------------------------------------
# Batched galaxy-clustering Limber C_l^gg (auto spectra, ni = nj): the core
# of the gg batch API. Callers: the interpolation table of C_gg_tomo_limber,
# the low-ell loop of w_gg_tomo (through C_gg_tomo_limber_nointerp_batch),
# the two Limber terms of the non-Limber C_cl_tomo, the Fourier-space data
# vectors, and the notebook wrapper C_gg_tomo_limber_cpp.
#
# Computes, for every lens bin and every multipole in lx,
#
#   C_l = SUM_p wt_p * mask_p * [ (WGAL*b1 + WMAG*ep*bmag + WRSD)^2 * PK
#                                 + oneloop ] * (dchi/da) / fK^2
#
# over the Gauss-Legendre nodes p of the bin (cn_all[bin], cn_all[bin].npts
# of them; the count may differ between bins), with
#   ep      = l (l+1) / (l + 1/2)^2           (magnification ell prefactor)
#   PK      = P_delta(k, a) for table, or (D(a)/D(a_piv))^2 *
#             P_lin(k, a_piv) per lens bin for the linear term table_lin,
#             at the Limber wavenumber k = (l + 1/2)/fK
#   WRSD    = W_RSD(l + 1/2, a_0, a_1, bin), chi_0 = fK, chi_1 = (l + 3/2)/k
#             (zero unless include_RSD_GG)
#   oneloop = WGAL^2 * [ D^4 (b1 b2 P_d1d2 + b2^2/4 P_d2d2 + b1 bs2 P_d1s2
#             + b2 bs2/2 P_d2s2 + bs2^2/4 P_s2s2 + b1 b3 P_d1p3)
#             + 2 b1 bK k^2 PK ]   (one-loop bias on, use_linear_ps = 0)
#   mask_p  = 0 where the RSD kernel would reach beyond chi(limits.a_min)
#             (chi_1 > chi(a_min)), 1 elsewhere.
# The scalar C_gg_tomo_limber_linpsopt_nointerp reads one entry of one
# batch call, so scalar and batch agree exactly by construction.
#
# The functions of the node alone (W_gal, W_mag, b1, bmag, b2, bs2, b3,
# bK) are evaluated once per node, and only P(k,a), W_RSD and the one-loop
# tables once per (node, ell); the sum over nodes is a vectorized loop.
# W_RSD and P_delta dominate the cost (lsst_y1, 1750 ells x 5 bins, one
# thread: 33 ms).
#
# Memory layout (npts = npts_max, the largest node count over the bins;
# the precompute loops skip a bin's padding nodes and its sum never reads
# them):
#   WB[4][nbin][npts]        W_gal, W_mag, b1, bmag
#   WO[4][nbin][npts]        b2, bs2, b3, bK            (one-loop bias only)
#   KG[4][nbin][nell][npts]  P_delta, W_RSD, mask, separable P_lin
#                            (slot 3 only with table_lin)
#   KB[6][nbin][nell][npts]  P_d1d2, P_d2d2 - 2 sigma4, P_d1s2,
#                            P_d2s2 - 4/3 sigma4, P_s2s2 - 8/9 sigma4, P_d1p3
#                            (one-loop bias only; zero outside the FPTbias
#                            k range, as in the scalar integrand)
#
# Cache invalidation:
# none here - every input arrives precomputed; the
# warm-up prelude initializes the lazily-built statics of the kernel and
# power-spectrum functions single-threaded before the parallel regions.
#
# Why one call can fill both: the non-Limber C_cl_tomo needs both terms
# at the same multipoles, and they differ only in PK (and in the one-loop
# terms, which the linear term never has). The nodes, the radial weights
# and the RSD kernel with its mask - the a_chi and W_RSD lookups that
# dominate the cost - are computed once and summed twice. Each output's
# sum is the same code it would be alone, so filling both at once is
# bitwise two separate calls.
# (C lines 5258-5330)
# ---------------------------------------------------------------------------
def C_gg_tomo_limber_work(cn_all: list, lx: np.ndarray, ell_prefactor: np.ndarray, nell: int,
                          table: np.ndarray | None, table_lin: np.ndarray | None) -> None:
    """The engine of every Limber C_l^gg (auto spectra): all lens bins at all multipoles, the full model and/or the
    linear term.

    Translates: cosmolike/cosmo2D.c#C_gg_tomo_limber_work (3ab49b0)

    Parameters:
      cn_all        - quadrature nodes per lens bin [clustering_nbin]
      lx            - multipole values (length nell)
      ell_prefactor - l (l+1)/(l + 1/2)^2 per multipole
      nell          - number of multipole values
      table         - output [clustering_nbin][nell], the full model
                      (None: not computed)
      table_lin     - output [clustering_nbin][nell], the linear term
                      C_cl_tomo subtracts: separable linear spectrum, no
                      one-loop bias (None: not computed)

    Returns:
      nothing; the results are written into table and table_lin
    """
    # -------------------------------------------------------------------------
    # HOD mode (include_HOD_GX = 1): the galaxies are the halo-model
    # occupation field, so the density weight is W_gal alone
    # (n_i(z) H/H0; no bias factor - the bias lives inside
    # the HOD spectra) and the power comes from halo.c:
    #
    #   density-density         W_gal^2                  p_gg(k, a, zl, zl)
    #   density-magnification   2 W_gal W_mag ep b_mag   p_gm(k, a, zl)
    #   magnification-magnif.   (W_mag ep b_mag)^2       P_delta(k, a)
    #
    # The one-loop bias expansion and the RSD term have no HOD
    # counterpart; both are off in this mode. HOD C_l^gg is Limber-only,
    # so the linear term of the non-Limber split aborts: run with
    # adopt_limber_gg = 1.
    # -------------------------------------------------------------------------
    # (C lines 5355-5359)
    hod = include_HOD_GX
    if 1 == hod and table_lin is not None:
        log.log_fatal("HOD C_l^gg is Limber-only: set adopt_limber_gg = 1")
        raise SystemExit(1)

    nbin = structs.redshift.clustering_nbin

    # per-node arrays are padded to the largest node count over the bins
    # (C lines 5363-5369)
    npts_max = 0
    for zl in range(nbin):
        if cn_all[zl].npts > npts_max:
            npts_max = cn_all[zl].npts

    # One-loop bias and RSD switches (C lines 5371-5380).
    nonlinear_bias = 0
    if table is not None and 0 == hod:
        nonlinear_bias = has_b2_galaxies()

    # RSD is not part of the HOD model (see the note above)
    rsd = 0
    if 1 == include_RSD_GG and 0 == hod:
        rsd = 1

    # -----------------------------------------------------------------------
    # Warm up all functions that lazily initialize internal static tables.
    # Must be called single-threaded before any parallel region touches them.
    # -----------------------------------------------------------------------
    # The warm-up calls, results discarded ((void) in C) (C lines 5385-5420).
    cn = cn_all[0]
    a = cn.data[CN_A][0]
    fK = cn.data[CN_FK][0]
    hoh0 = cn.data[CN_HOVERH0][0]
    ell = lx[0] + 0.5
    radial_weights.W_gal(a, 0, hoh0)
    radial_weights.W_mag(a, fK, 0)
    cosmo3D.Pdelta(ell/fK, a)
    if table_lin is not None:
        cosmo3D.p_lin(ell/fK, a)
    bias.gb1(0.1, 0)
    bias.gbmag(0.1, 0)
    if 1 == hod:
        # halo.c builds its (a, ln k) tables inside its own OpenMP
        # regions; trigger the builds here, before this function's
        # parallel regions (one call fills every lens bin)
        halo.p_gg(ell/fK, a, 0, 0)
        halo.p_gm(ell/fK, a, 0)
    if 1 == rsd:
        cosmo3D.chi(structs.limits.a_min)
        cosmo3D.a_chi(0.9)
        radial_weights.W_RSD(100, 0.9, 0.95, 0)
    if 1 == nonlinear_bias:
        bias.gb2(0.1, 0)
        bias.gbs2(0.1, 0)
        bias.gb3(0.1, 0)
        bias.gbK(0.1, 0)
        if 0 == structs.nuisance.IA_code:
            pt_cfastpt.get_FPT_bias()

    # The RSD reach, and the one-loop bias k range and sigma4 (C lines 5421-5430).
    chi_a_min = cosmo3D.chi(structs.limits.a_min) if (1 == rsd) else 0.0
    limbias = np.zeros(3)  # {0.0, 0.0, 0.0}
    s4 = 0.0
    if 1 == nonlinear_bias:
        limbias[0] = math.log(structs.FPTbias.krange[structs.RANGE_MIN])
        limbias[1] = math.log(structs.FPTbias.krange[structs.RANGE_MAX])
        limbias[2] = (limbias[1] - limbias[0])/structs.FPTbias.N
        s4 = structs.FPTbias.sigma4

    # -----------------------------------------------------------------------
    # Allocate precomputed arrays (padded to npts_max)
    # -----------------------------------------------------------------------
    # (C lines 5434-5449; not zeroed in C)
    WB = basics.malloc3d(4, nbin, npts_max)
    # KG[3], the separable linear spectrum, exists only with table_lin
    KG = basics.malloc4d(4 if (table_lin is not None) else 3,
                         nbin, nell, npts_max)
    # HOD spectra at the nodes: KH[0] = p_gg(k, a, zl, zl),
    # KH[1] = p_gm(k, a, zl)
    KH = None
    if 1 == hod:
        KH = basics.malloc4d(2, nbin, nell, npts_max)
    WO = None
    KB = None
    if 1 == nonlinear_bias:
        WO = basics.malloc3d(4, nbin, npts_max)
        KB = basics.malloc4d(6, nbin, nell, npts_max)

    # FKEM pivot per lens bin, as in C_cl_tomo (see the note there);
    # COSMO2D_FKEM_PIVOT_Z0 selects the z = 0 anchor instead.
    # (C lines 5451-5465)
    apivw = np.empty(structs.MAX_SIZE_ARRAYS)    # uninitialized in C
    invgf2w = np.empty(structs.MAX_SIZE_ARRAYS)  # uninitialized in C
    if table_lin is not None:
        for i in range(nbin):
            # Not in the C: settings.cosmolike_version "dc1" keeps the z = 0 anchor (before 3c9ed69).
            if COSMO2D_FKEM_PIVOT_Z0 or settings.is_dc1():  # #ifdef COSMO2D_FKEM_PIVOT_Z0 (not defined in the build)
                apivw[i] = 1.0
            else:
                apivw[i] = 1.0/(1.0 + redshift_spline.zmean(i))
            gfp = cosmo3D.growfac(apivw[i])
            invgf2w[i] = 1.0/(gfp*gfp)

    # per-thread scratch of the batched P reads (Pdelta_at_a: one call per
    # node, the z half of the table read once per node instead of once per
    # multipole): KPN[2t] = the node's Limber wavenumbers, KPN[2t+1] = P
    # (C lines 5467-5470)
    KPN = basics.malloc2d(2*omp.omp_get_max_threads(), nell)

    # OpenMP: parallel region (C lines 5471-5622)
    # -----------------------------------------------------------------------
    # Precompute: lens weights and galaxy biases
    # -----------------------------------------------------------------------
    # OpenMP: for collapse(2) schedule(static) nowait over (zl, p) (C line 5476)
    # (C lines 5477-5497)
    weights_nb = False
    if accel.USE_NUMBA and 0 == nonlinear_bias:  # the Numba kernel of the loop below (accel.py), when it covers it
        cn_stack, npts_all = cosmo_nodes_stack(cn_all, nbin, npts_max)
        weights_nb = limber_lens_weights_numba(cn_stack, npts_all, nbin, WB)
    for zl in range(0 if weights_nb else nbin):
        for p in range(npts_max):
            cn = cn_all[zl]
            if p >= cn.npts:
                continue  # padding node: bin zl has fewer nodes
            a = cn.data[CN_A][p]
            z = 1.0/a - 1.0
            WB[0, zl, p] = radial_weights.W_gal(a, zl, cn.data[CN_HOVERH0][p])
            WB[1, zl, p] = radial_weights.W_mag(a, cn.data[CN_FK][p], zl)
            WB[2, zl, p] = bias.gb1(z, zl)
            WB[3, zl, p] = bias.gbmag(z, zl)
            if 1 == nonlinear_bias:
                WO[0, zl, p] = bias.gb2(z, zl)
                WO[1, zl, p] = bias.gbs2(z, zl)
                WO[2, zl, p] = bias.gb3(z, zl)
                WO[3, zl, p] = bias.gbK(z, zl)

    # -----------------------------------------------------------------------
    # Precompute: P(k,a) of every node at every multipole, one batched read
    # per node (see KPN). Its own loop over (bin, node), since the fill
    # below runs over (bin, ell, node); nowait, because the two write
    # disjoint slots: a thread done here starts on the fill at once.
    # -----------------------------------------------------------------------
    # OpenMP: for collapse(2) schedule(static) nowait over (zl, p) (C line 5503)
    # (C lines 5504-5537)
    p_nb = False
    if accel.USE_NUMBA:  # the Numba kernel of the loop below (accel.py), when it covers it
        cn_stack, npts_all = cosmo_nodes_stack(cn_all, nbin, npts_max)
        p_nb = table is None or limber_p_nodes_numba(cn_stack, npts_all, nbin, lx, nell, False, False, apivw,
                                                     invgf2w, KG[0])
        if p_nb and table_lin is not None:
            if settings.is_dc1():
                p_nb = limber_p_nodes_numba(cn_stack, npts_all, nbin, lx, nell, True, False, apivw, invgf2w, KG[3])
            else:
                p_nb = limber_p_nodes_numba(cn_stack, npts_all, nbin, lx, nell, True, True, apivw, invgf2w, KG[3])
    for zl in range(0 if p_nb else nbin):
        for p in range(npts_max):
            cn = cn_all[zl]
            if p >= cn.npts:
                continue  # padding node: bin zl has fewer nodes
            kn = KPN[2*omp.omp_get_thread_num()]
            pn = KPN[2*omp.omp_get_thread_num() + 1]
            vec = accel.USE_NUMBA  # the loops over i below as array operations, element by element the same
            if vec:
                kn[:nell] = (lx[:nell] + 0.5)/cn.data[CN_FK][p]
            else:
                for i in range(nell):
                    kn[i] = (lx[i] + 0.5)/cn.data[CN_FK][p]
            if table is not None:
                cosmo3D.Pdelta_at_a(cn.data[CN_A][p], kn, nell, pn)
                if vec:
                    KG[0, zl, :nell, p] = pn[:nell]
                else:
                    for i in range(nell):
                        KG[0, zl, i, p] = pn[i]
            if table_lin is not None:
                # Linear term: the separable spectrum of the FFTLog term of
                # C_cl_tomo, (D(a)/D(a_piv))^2 * P_lin(k, a_piv) anchored per
                # lens bin, never p_lin(k,a): only an identical separable
                # form on both sides lets the FFTLog/Limber pair cancel at
                # high l.
                #
                # CAMB's growth is scale dependent (massive neutrinos); the
                # scale-dependent part lives in the Limber P_delta term,
                # where the FKEM split puts it.
                gf = cn.data[CN_GROWFAC][p]
                if settings.is_dc1():
                    # Not in the C: settings.cosmolike_version "dc1" restores the June 2025 linear term, CAMB's
                    # P_lin(k, a) at the node, scale-dependent growth included (before core 0082374, "cosmo2D:
                    # separable growth in the subtracted Limber term of non-Limber C_gg," Sep 28, 2026).
                    cosmo3D.p_lin_at_a(cn.data[CN_A][p], kn, nell, pn)
                    if vec:
                        KG[3, zl, :nell, p] = pn[:nell]
                    else:
                        for i in range(nell):
                            KG[3, zl, i, p] = pn[i]
                else:
                    cosmo3D.p_lin_at_a(apivw[zl], kn, nell, pn)
                    if vec:
                        KG[3, zl, :nell, p] = gf*gf*invgf2w[zl]*pn[:nell]
                    else:
                        for i in range(nell):
                            KG[3, zl, i, p] = gf*gf*invgf2w[zl]*pn[i]

    # -----------------------------------------------------------------------
    # Precompute: RSD kernel and its support, one-loop kernels
    #
    # schedule(dynamic): the iterations cost very different amounts - a
    # padding node returns at once, a node the RSD mask drops skips
    # a_chi and W_RSD, a full node pays for all of them - so a static
    # split leaves threads idle at this loop's barrier (~4% of all cycles
    # of a des_cluster 6x2pt+N evaluation), and one thread preempted by
    # another process stalls the whole team.
    # Each iteration writes only its own (bin, ell, node) slots, so the
    # order the chunks run in cannot change a bit of the result. A chunk
    # of 128 iterations is ~50 us of work, far above the cost of taking
    # it from the shared counter.
    # -----------------------------------------------------------------------
    # OpenMP: for collapse(3) schedule(dynamic, 128) over (zl, i, p) (C line 5553)
    # (C lines 5554-5621)
    cn_stack = None
    kernels = accel.USE_NUMBA and 0 == hod and 0 == nonlinear_bias
    nz_args = redshift_spline.nz_lens_photoz_args() if kernels else None
    if nz_args is not None:  # the Numba kernel of the loop below (accel.py), unless a W_RSD argument is out of range
        cn_stack, npts_all = cosmo_nodes_stack(cn_all, nbin, npts_max)
        kernels = _C_gg_tomo_limber_rsd_nb(nbin, nell, npts_all, cn_stack, lx, rsd, chi_a_min, KG[1], KG[2],
                                           structs.redshift.clustering_nbin, cosmo3D.a_chi_args(), nz_args,
                                           cosmo3D.chi_args(), cosmo3D.f_growth_args())
    else:
        kernels = False
    if not kernels:
        for zl in range(nbin):
            for i in range(nell):
                for p in range(npts_max):
                    cn = cn_all[zl]
                    if p >= cn.npts:
                        continue  # padding node: bin zl has fewer nodes
                    a = cn.data[CN_A][p]
                    fK = cn.data[CN_FK][p]
                    ell = lx[i] + 0.5
                    k = ell/fK
                    KG[1, zl, i, p] = 0.0
                    KG[2, zl, i, p] = 1.0
                    if 1 == hod:
                        KH[0, zl, i, p] = halo.p_gg(k, a, zl, zl)
                        KH[1, zl, i, p] = halo.p_gm(k, a, zl)
                    if 1 == rsd:
                        # two-radius sampling: see the W_RSD note in
                        # C_gs_tomo_limber_work. The mask: the distance tables
                        # cover a >= limits.a_min, i.e. chi <= chi(a_min); a node
                        # whose second radius chi_1 reaches beyond that cannot be
                        # converted by a_chi, so the whole node is masked to zero
                        # instead of extrapolated.
                        chi_0 = ell/k
                        chi_1 = (ell + 1.0)/k
                        if chi_1 > chi_a_min:
                            KG[2, zl, i, p] = 0.0
                        else:
                            a_0 = cosmo3D.a_chi(chi_0)
                            a_1 = cosmo3D.a_chi(chi_1)
                            KG[1, zl, i, p] = radial_weights.W_RSD(ell, a_0, a_1, zl)
                    if 1 == nonlinear_bias:
                        lnk = math.log(k)
                        in_ = int(lnk >= limbias[0] and lnk <= limbias[1])
                        lb = limbias
                        N = structs.FPTbias.N
                        # sigma4 subtractions: the quadratic-operator spectra tend
                        # to constants as k -> 0 (two Wick contractions of two
                        # P_lin factors; each s^2 leg contributes the k -> 0 limit
                        # of the tidal kernel, S2(q, -q) = 2/3):
                        #   P_d2d2 -> 2*sigma4
                        #   P_d2s2 -> (2/3)*2*sigma4  = 4/3*sigma4
                        #   P_s2s2 -> (2/3)^2*2*sigma4 = 8/9*sigma4
                        # with sigma4 = P_d2d2(k_min)/2 (pt_cfastpt.c). Subtracting
                        # exactly these limits renormalizes the operators so every
                        # one-loop correlator vanishes at large scales instead of
                        # adding a constant, shot-noise-like power.
                        KB[0, zl, i, p] = (
                            basics.interpol1d(structs.FPTbias.tab[0], N, lb[0], lb[1], lb[2], lnk) if in_ else 0.0)
                        KB[1, zl, i, p] = (
                            basics.interpol1d(structs.FPTbias.tab[1], N, lb[0], lb[1], lb[2], lnk) - 2.*s4
                            if in_ else 0.0)
                        KB[2, zl, i, p] = (
                            basics.interpol1d(structs.FPTbias.tab[2], N, lb[0], lb[1], lb[2], lnk) if in_ else 0.0)
                        KB[3, zl, i, p] = (
                            basics.interpol1d(structs.FPTbias.tab[3], N, lb[0], lb[1], lb[2], lnk) - 4./3.*s4
                            if in_ else 0.0)
                        KB[4, zl, i, p] = (
                            basics.interpol1d(structs.FPTbias.tab[4], N, lb[0], lb[1], lb[2], lnk) - 8./9.*s4
                            if in_ else 0.0)
                        KB[5, zl, i, p] = (
                            basics.interpol1d(structs.FPTbias.tab[5], N, lb[0], lb[1], lb[2], lnk) if in_ else 0.0)

    # -----------------------------------------------------------------------
    # Main integration loop. restrict pointers hoisted for contiguous loads.
    # -----------------------------------------------------------------------
    # OpenMP: parallel for collapse(2) schedule(static) over (zl, i) (C line 5626)
    # (C lines 5627-5711)
    if kernels:  # the Numba kernel of the loop below (accel.py), for its last branch
        _C_gg_tomo_limber_sum_nb(nbin, nell, npts_all, cn_stack, ell_prefactor, WB, KG,
                                 table if table is not None else np.empty((0, 0)),
                                 table_lin if table_lin is not None else np.empty((0, 0)),
                                 table is not None, table_lin is not None)
    else:
        for zl in range(nbin):
            for i in range(nell):
                cn = cn_all[zl]
                npts = cn.npts  # the nodes of bin zl
                ell = lx[i] + 0.5
                ep = ell_prefactor[i]

                fK = cn.data[CN_FK]
                dchida = cn.data[CN_DCHIDA]
                wt = cn.data[CN_WT]
                WGAL = WB[0, zl]
                WMAG = WB[1, zl]
                b1 = WB[2, zl]
                bmag = WB[3, zl]
                WRSD = KG[1, zl, i]
                mask = KG[2, zl, i]

                # o = 0: the full model into table (PK = P_delta);
                # o = 1: the linear term into table_lin (PK = the separable P_lin;
                #        no HOD and no one-loop bias, so always the plain sum)
                for o in range(2):
                    out = table if (0 == o) else table_lin
                    if out is None:
                        continue
                    PK = KG[0, zl, i] if (0 == o) else KG[3, zl, i]

                    sum = 0.0
                    if 0 == o and 1 == hod:
                        # PHYSICAL DERIVATION & LOGIC FLOW
                        # 1. galaxy density weight  W_d = W_gal    (no bias factor)
                        # 2. magnification weight   W_m = W_mag ell_prefactor b_mag
                        # 3. Limber sum over the nodes p:
                        #    C_l^gg += [W_d^2 p_gg + 2 W_d W_m p_gm + W_m^2 P_delta]
                        #              (dchi/da) w_p / f_K^2
                        PGG = KH[0, zl, i]
                        PGM = KH[1, zl, i]
                        # OpenMP: simd reduction(+:sum) (C line 5664); summed in order here
                        for p in range(npts):
                            Wd = WGAL[p]
                            Wm = WMAG[p]*ep*bmag[p]
                            P2 = Wd*Wd*PGG[p] + 2.0*Wd*Wm*PGM[p] + Wm*Wm*PK[p]
                            sum += (P2*dchida[p]/(fK[p]*fK[p]))*wt[p]
                    elif 0 == o and 1 == nonlinear_bias:
                        growfac = cn.data[CN_GROWFAC]
                        b2 = WO[0, zl]
                        bs2 = WO[1, zl]
                        b3 = WO[2, zl]
                        bk = WO[3, zl]
                        d1d2 = KB[0, zl, i]
                        d2d2 = KB[1, zl, i]
                        d1s2 = KB[2, zl, i]
                        d2s2 = KB[3, zl, i]
                        s2s2 = KB[4, zl, i]
                        d1p3 = KB[5, zl, i]
                        # One-loop coefficients from squaring
                        #   delta_g = b1 d + (b2/2) d^2 + (bs2/2) s^2 + (b3/2) psi3:
                        # operator autos get (1/2)^2 = 1/4, the b2-bs2 cross gets
                        # 2*(1/2)*(1/2) = 1/2, operator-b1 crosses get 2*(1/2) = 1.
                        # OpenMP: simd reduction(+:sum) (C line 5688); summed in order here
                        for p in range(npts):
                            W = WGAL[p]*b1[p] + WMAG[p]*ep*bmag[p] + WRSD[p]
                            k = ell/fK[p]
                            g4 = growfac[p]*growfac[p]*growfac[p]*growfac[p]
                            oneloop = ((WGAL[p]*WGAL[p]) *
                                       (g4*(b1[p]*b2[p]*d1d2[p] + 0.25*b2[p]*b2[p]*d2d2[p] +
                                            b1[p]*bs2[p]*d1s2[p] + 0.5*b2[p]*bs2[p]*d2s2[p] +
                                            0.25*bs2[p]*bs2[p]*s2s2[p] + b1[p]*b3[p]*d1p3[p]) +
                                        (2*b1[p]*bk[p]*k*k*PK[p])))
                            sum += mask[p]*((W*W*PK[p] + oneloop)*dchida[p]/(fK[p]*fK[p]))*wt[p]
                    else:
                        # OpenMP: simd reduction(+:sum) (C line 5702); summed in order here
                        for p in range(npts):
                            W = WGAL[p]*b1[p] + WMAG[p]*ep*bmag[p] + WRSD[p]
                            sum += mask[p]*((W*W*PK[p])*dchida[p]/(fK[p]*fK[p]))*wt[p]
                    out[zl, i] = sum

    # free(WB), free(KG), free(KPN), free(WO), free(KB), free(KH): nothing in Python (C lines 5712-5717)
    WB = None; KG = None; KPN = None
    if WO is not None: WO = None
    if KB is not None: KB = None
    if KH is not None:
        KH = None


def cosmo_nodes_stack(cn_all: list, nbin: int, npts_max: int) -> tuple:
    """Not in the C: the nodes of nbin bins as one array [nbin][CN_NPARAMS][npts_max] (zero past each bin's npts)
    and the counts [nbin], for the Numba kernels of the Limber functions."""
    stack = np.zeros((nbin, CN_NPARAMS, npts_max))
    npts = np.zeros(nbin, dtype=np.int64)
    for b in range(nbin):
        npts[b] = cn_all[b].npts
        stack[b, :, :npts[b]] = cn_all[b].data[:CN_NPARAMS, :npts[b]]
    return stack, npts


@accel.njit
def _limber_lens_weights_nb(nbin, npts, cn, WB, Omega_m, nz_args, gl_args, b_args):
    """Numba kernel of the Limber functions' loop over the lens nodes (C_gs_tomo_limber_work, C_gg_tomo_limber_work):
    WB[0..3][zl][p] = W_gal, W_mag, gb1, gbmag at each node, through their twins, in the plain loops' operations.

    Parameters: nbin; npts [nbin], cn [nbin][CN_NPARAMS][npts_max]: the nodes (cosmo_nodes_stack); WB
        [>=4][nbin][>=npts_max], written; Omega_m; nz_args, gl_args, b_args: the twins' arguments
        (redshift_spline.nz_lens_photoz_args, g_lens_args, bias.bias_args).
    Returns: True, or False (nothing written) when a scale factor is outside (0, 1), W_gal's and W_mag's fatal error
        (the caller then runs the plain loop, which reports it).
    """
    for zl in range(nbin):
        for p in range(npts[zl]):
            a = cn[zl, CN_A, p]
            if not (a > 0) or not (a < 1):
                return False
    for zl in range(nbin):
        for p in range(npts[zl]):
            a = cn[zl, CN_A, p]
            z = 1.0/a - 1.0
            WB[0, zl, p] = radial_weights._W_gal_nb(a, zl, cn[zl, CN_HOVERH0, p], nz_args)
            WB[1, zl, p] = radial_weights._W_mag_nb(a, cn[zl, CN_FK, p], zl, Omega_m, gl_args)
            WB[2, zl, p] = bias._gb1_nb(z, zl, b_args)
            WB[3, zl, p] = bias._gbmag_nb(z, zl, b_args)
    return True


@accel.njit
def _limber_source_weights_nb(npts, a_, fK_, hoh0_, gf_, nsrc, WC, Omega_m, nz_args, gt_args, ia_args):
    """Numba kernel of the Limber functions' loop over one node set and the source bins (C_ss_tomo_limber_work;
    C_gs_tomo_limber_work per lens bin): WC[0..4][b][p] = W_kappa, W_source, IA_A1_Z1, IA_A2_Z1, IA_BTA_Z1, through
    their twins, in the plain loops' operations.

    Parameters: npts; a_, fK_, hoh0_, gf_ [>=npts]: the nodes' CN_A, CN_FK, CN_HOVERH0, CN_GROWFAC rows; nsrc, the
        source bins; WC [>=5][nsrc][>=npts], written; Omega_m; nz_args, gt_args, ia_args: the twins' arguments
        (redshift_spline.nz_source_photoz_args, g_tomo_args, IA.IA_args).
    Returns: True, or False (nothing written) when a scale factor is outside (0, 1), the plain functions' fatal error.
    """
    for p in range(npts):
        a = a_[p]
        if not (a > 0) or not (a < 1):
            return False
    for p in range(npts):
        a = a_[p]
        fK = fK_[p]
        hoh0 = hoh0_[p]
        gf = gf_[p]
        for b in range(nsrc):
            WC[0, b, p] = radial_weights._W_kappa_nb(a, fK, b, Omega_m, gt_args)
            WC[1, b, p] = radial_weights._W_source_nb(a, b, hoh0, nz_args)
            WC[2, b, p] = IA._IA_A1_Z1_nb(a, gf, b, ia_args)
            WC[3, b, p] = IA._IA_A2_Z1_nb(a, gf, b, ia_args)
            WC[4, b, p] = IA._IA_BTA_Z1_nb(a, gf, b, ia_args)
    return True


@accel.njit
def _limber_p_nodes_nb(nbin, npts, cn, lx, nell, pivot, apiv, invgf2, args, out):
    """Numba kernel of the Limber functions' loops over the nodes that read P(k, a) at the node's Limber wavenumbers
    k = (l + 1/2)/f_K (C_gg_tomo_limber_work, C_gs_tomo_limber_work, C_ss_tomo_limber_work): out[zl][i][p] =
    P((lx[i] + 0.5)/f_K, a) with a the node's scale factor, or, with pivot, gf^2 invgf2[zl] P(k, apiv[zl]) (the
    separable linear term), through the twins of p_lin_at_a and p_nonlin_at_a, in the plain loops' operations.

    Parameters: nbin; npts, cn: the nodes (cosmo_nodes_stack); lx [nell]; pivot (bool); apiv, invgf2 [nbin] (read
        with pivot); args: cosmo3D.p_at_a_args; out [nbin][>=nell][>=npts_max], written.
    Returns: nothing.
    """
    # A node's multipoles in passes (the logarithms; the cells and the table's entries into work rows; the bilinear
    # reads as a plain loop; the exponentials), each value by the operations of p_lin_at_a's and p_nonlin_at_a's read.
    table, nk, nz, log10k_min, inv_dx, coverH0, nseg, seg_start, seg_xmin, seg_inv_dx = args
    c3 = coverH0 * coverH0 * coverH0
    lk = np.empty(nell)
    x0 = np.empty(nell)
    x1 = np.empty(nell)
    t00 = np.empty(nell)
    t01 = np.empty(nell)
    t10 = np.empty(nell)
    t11 = np.empty(nell)
    ln = np.empty(nell)
    for zl in range(nbin):
        for p in range(npts[zl]):
            fK = cn[zl, CN_FK, p]
            if pivot:
                j, dy = cosmo3D._p_zcell_nb(apiv[zl], args)
            else:
                j, dy = cosmo3D._p_zcell_nb(cn[zl, CN_A, p], args)
            for i in range(nell):
                lk[i] = math.log10((lx[i] + 0.5)/fK / coverH0)
            for i in range(nell):
                c = int((lk[i] - log10k_min) * inv_dx)
                if c < 0:
                    c = 0
                if c > nk - 2:
                    c = nk - 2
                x0[i] = table[c, nz]
                x1[i] = table[c+1, nz]
                t00[i] = table[c, j]
                t01[i] = table[c, j+1]
                t10[i] = table[c+1, j]
                t11[i] = table[c+1, j+1]
            for i in range(nell):
                dx = (lk[i] - x0[i]) / (x1[i] - x0[i])
                ln[i] = ((1-dx)*(1-dy) * t00[i]
                         + (1-dx)*dy * t01[i]
                         + dx*(1-dy) * t10[i]
                         + dx*dy * t11[i])
            if pivot:
                gf = cn[zl, CN_GROWFAC, p]
                f = gf*gf*invgf2[zl]
                for i in range(nell):
                    out[zl, i, p] = f*(math.exp(ln[i]) / c3)
            else:
                for i in range(nell):
                    out[zl, i, p] = math.exp(ln[i]) / c3


def limber_p_nodes_numba(cn_stack: np.ndarray, npts_all: np.ndarray, nbin: int, lx: np.ndarray, nell: int,
                         linear: bool, pivot: bool, apiv: np.ndarray, invgf2: np.ndarray, out: np.ndarray) -> bool:
    """Not in the C: out through _limber_p_nodes_nb, P = p_lin (linear) or Pdelta (its run-mode dispatch), or False
    (nothing written) when p_nonlin_at_a has the baryonic ratio on (no twin); the caller then runs its plain loop."""
    args = cosmo3D.p_at_a_args(linear or cosmo3D.pdelta_dispatch() == 3)
    if args is None:
        return False
    _limber_p_nodes_nb(nbin, npts_all, cn_stack, lx, nell, pivot, apiv, invgf2, args, out)
    return True


@accel.njit
def _limber_coarse_to_dense_nb(nrow, ncoarse, nell, hc, inv_hc, qidx, qdel, tabc, cspl, table):
    """Numba kernel of C_ss_tomo_limber's and C_gs_tomo_limber's loops that read their coarse tables onto the dense
    grid: per row, the natural spline's coefficients (basics._spline_coeffs_uniform_nb, spline_coeffs_uniform's
    twin), then the cubic at every dense node, in the plain loops' operations.

    Parameters: nrow, ncoarse, nell; hc, inv_hc: the coarse spacing in ln l and its inverse; qidx, qdel [nell]: each
        dense node's coarse cell and offset; tabc [nrow][ncoarse]; cspl [nrow][ncoarse], written; table
        [nrow][>=nell], written.
    Returns: nothing.
    """
    scratch = np.empty(ncoarse)
    for nz in range(nrow):
        basics._spline_coeffs_uniform_nb(tabc[nz], ncoarse, hc, cspl[nz], scratch)
    for nz in range(nrow):
        for i in range(nell):
            j = qidx[i]
            b = ((tabc[nz, j+1] - tabc[nz, j])*inv_hc
                 - hc*(cspl[nz, j+1] + 2.0*cspl[nz, j])/3.0)
            d = (cspl[nz, j+1] - cspl[nz, j])/(3.0*hc)
            table[nz, i] = tabc[nz, j] + qdel[i]*(b + qdel[i]*(cspl[nz, j] + qdel[i]*d))


def limber_lens_weights_numba(cn_stack: np.ndarray, npts_all: np.ndarray, nbin: int, WB: np.ndarray) -> bool:
    """Not in the C: WB[0..3] of the Limber lens nodes through _limber_lens_weights_nb, or False (nothing written)
    when the twins do not cover the models (the Akima n(z), a bias model other than b1 per bin or as a power law) or a
    scale factor is out of range; the caller then runs its plain loop."""
    nz_args = redshift_spline.nz_lens_photoz_args()
    b_args = bias.bias_args()
    if nz_args is None or b_args is None:
        return False
    return _limber_lens_weights_nb(nbin, npts_all, cn_stack, WB, float(structs.cosmology.Omega_m), nz_args,
                                   redshift_spline.g_lens_args(), b_args)


def limber_source_args() -> tuple | None:
    """Not in the C: the twins' arguments of _limber_source_weights_nb (Omega_m, nz_args, gt_args, ia_args), or None
    when they do not cover the models (the Akima n(z), the IA_NLA_LF amplitude)."""
    nz_args = redshift_spline.nz_source_photoz_args()
    ia_args = IA.IA_args()
    if nz_args is None or ia_args is None:
        return None
    return (float(structs.cosmology.Omega_m), nz_args, redshift_spline.g_tomo_args(), ia_args)


@accel.njit
def _C_gg_tomo_limber_rsd_nb(nbin, nell, npts, cn, lx, rsd, chi_a_min, WRSD, mask, nlens, a_args, nz_args,
                             chi_args, g_args):
    """Numba kernel of C_gg_tomo_limber_work's loop over (zl, i, p) without HOD and one-loop bias: the RSD kernel
    (a_chi and W_RSD through their twins) and its mask, in the plain loop's operations; the values at the first point
    are reused across multipoles when chi_0 repeats exactly (see below).

    Parameters: nbin, nell; npts [nbin] and cn [nbin][CN_NPARAMS][npts_max]: the nodes (cosmo_nodes_stack); lx
        [nell]; rsd (0 or 1); chi_a_min; WRSD, mask: KG[1], KG[2] [nbin][nell][>=npts_max], written; nlens,
        redshift.clustering_nbin (W_RSD's bin check); a_args, nz_args, chi_args, g_args: the twins' arguments
        (cosmo3D.a_chi_args, redshift_spline.nz_lens_photoz_args, cosmo3D.chi_args, cosmo3D.f_growth_args).
    Returns: True, or False when a scale factor or the bin is outside W_RSD's range (its fatal error; the caller then
        runs the plain loop, which reports it).
    """
    if rsd == 1 and nbin > nlens:
        return False
    # The first point's values (a_0 and W_RSD's n, H/H0, f there) depend on chi_0 = ell/(ell/f_K) alone, which takes
    # a few values per node (f_K or a rounding step from it): kept per node in three slots (below, at, above f_K),
    # each reused only when chi_0 is the same double, so that every value is the one the plain loop computes.
    npts_max = 0
    for zl in range(nbin):
        npts_max = max(npts_max, npts[zl])
    m_chi = np.zeros((npts_max, 3))
    m_val = np.zeros((npts_max, 3, 4))  # a_0, n0, h0, f0
    m_ok = np.zeros((npts_max, 3), dtype=np.bool_)
    # The second point's values (a_1 and W_RSD's n, H/H0, f there) are formed in stages over the nodes of one
    # multipole: for each table, the brackets node by node, its entries copied into a work row, then the
    # interpolation as a plain loop over the row, which the compiler can vectorize. Each value is formed by the
    # twins' own operations (a_chi, f_growth, nz_lens_photoz's midpoint path, hoverh0 through chi_all), written out.
    a_tab, a_nz, a_coverH0, bucket, bucket_min, bucket_inv_dx, nbucket, a_dc1 = a_args
    fine, zmin_fine, inv_dz_fine, nzbins_fine, shift, stretch, zmean = nz_args
    chi_tab, c_nseg, c_start, c_xmin, c_inv_dx, chi_nz, coverH0, c_dc1 = chi_args
    G, g_nseg, g_start, g_xmin, g_inv_dx, G_nz = g_args
    idx = np.empty(npts_max, dtype=np.int64)  # The nodes of this multipole inside the reach.
    v0 = np.empty((3, npts_max))  # n0, h0, f0 of those nodes
    x = np.empty(npts_max)  # chi_1 in the table's units, then z_1
    t = np.empty((8, npts_max))  # A table's entries at the brackets.
    a1 = np.empty(npts_max)
    f1 = np.empty(npts_max)
    n1 = np.empty(npts_max)
    h1 = np.empty(npts_max)
    for zl in range(nbin):
        m_ok[:, :] = False
        st = stretch[zl]
        sh = shift[zl]
        zm = zmean[zl]
        for i in range(nell):
            ell = lx[i] + 0.5
            n = 0
            for p in range(npts[zl]):
                fK = cn[zl, CN_FK, p]
                k = ell/fK
                WRSD[zl, i, p] = 0.0
                mask[zl, i, p] = 1.0
                if rsd == 1:
                    chi_0 = ell/k
                    chi_1 = (ell + 1.0)/k
                    if chi_1 > chi_a_min:
                        mask[zl, i, p] = 0.0
                    else:
                        slot = 1 if chi_0 == fK else (0 if chi_0 < fK else 2)
                        if not (m_ok[p, slot] and m_chi[p, slot] == chi_0):
                            a_0 = cosmo3D._a_chi_nb(chi_0, a_args)
                            if not (a_0 > 0) or not (a_0 < 1):
                                return False
                            n0, h0, f0 = radial_weights._W_RSD_point_nb(a_0, zl, nz_args, chi_args, g_args)
                            m_chi[p, slot] = chi_0
                            m_val[p, slot, 0] = a_0
                            m_val[p, slot, 1] = n0
                            m_val[p, slot, 2] = h0
                            m_val[p, slot, 3] = f0
                            m_ok[p, slot] = True
                        v0[0, n] = m_val[p, slot, 1]
                        v0[1, n] = m_val[p, slot, 2]
                        v0[2, n] = m_val[p, slot, 3]
                        idx[n] = p
                        x[n] = chi_1
                        n += 1
            if n == 0:
                continue
            # a_1 = a_chi(chi_1).
            for q in range(n):
                chi = x[q]*a_coverH0
                x[q] = chi
                j = 0
                if a_dc1:
                    j = cosmo3D._bisect_index_nb(a_tab[1], a_nz, chi)
                elif chi >= a_tab[1, 0] and chi < a_tab[1, a_nz-1]:
                    b = int((chi - bucket_min)*bucket_inv_dx)
                    if b > nbucket - 1:
                        b = nbucket - 1
                    j = int(bucket[b])
                    while j > 0 and a_tab[1, j] > chi:
                        j -= 1
                    while j < a_nz-2 and a_tab[1, j+1] <= chi:
                        j += 1
                else:
                    j = 0 if (chi < a_tab[1, 0]) else a_nz-2
                t[0, q] = a_tab[1, j]
                t[1, q] = a_tab[1, j+1]
                t[2, q] = a_tab[0, j]
                t[3, q] = a_tab[0, j+1]
            bad = False
            for q in range(n):
                dy = ((x[q] - t[0, q]) /
                      (t[1, q] - t[0, q]))
                z = t[2, q] + dy*(t[3, q]-t[2, q])
                a = 1.0/(1.0+z)
                a1[q] = a
                x[q] = 1.0/a - 1.0
                if not (a > 0) or not (a < 1):
                    bad = True
            if bad:
                return False
            # f_growth(z_1).
            for q in range(n):
                j = cosmo3D._piecewise_index_nb(x[q], g_nseg, g_start, g_xmin, g_inv_dx, G_nz)
                t[0, q] = G[0, j]
                t[1, q] = G[0, j+1]
                t[2, q] = G[2, j]
                t[3, q] = G[2, j+1]
            for q in range(n):
                dy = (x[q] - t[0, q]) / (t[1, q] - t[0, q])
                f1[q] = t[2, q] + dy * (t[3, q] - t[2, q])
            # nz_lens_photoz(z_1, zl), the midpoint path; zero outside the fine grid.
            zhi = zmin_fine + (nzbins_fine - 1) / inv_dz_fine
            dx = 1.0 / inv_dz_fine
            for q in range(n):
                zz = (x[q] - sh - zm) / st + zm
                if zz <= zmin_fine or zz >= zhi:
                    t[0, q] = 0.0
                    t[1, q] = 0.0
                    t[2, q] = 0.0
                    t[3, q] = 0.0
                    t[4, q] = 0.0
                    t[5, q] = -1.0
                else:
                    r = (zz - zmin_fine) * inv_dz_fine
                    index = int(r)
                    t[0, q] = fine[0, zl+1, index]
                    t[1, q] = fine[0, zl+1, index+1]
                    t[2, q] = fine[1, zl+1, index]
                    t[3, q] = fine[1, zl+1, index+1]
                    t[4, q] = (r - index) * dx
                    t[5, q] = 1.0
            for q in range(n):
                delx = t[4, q]
                dy = t[1, q] - t[0, q]
                c_i = t[2, q]
                c_i1 = t[3, q]
                b = (dy * inv_dz_fine) - dx * (c_i1 + 2.0 * c_i) / 3.0
                d = (c_i1 - c_i) / (3.0 * dx)
                res = t[0, q] + delx * (b + delx * (c_i + delx * d))
                res = res / st
                n1[q] = res if t[5, q] > 0.0 else 0.0
            # hoverh0(a_1), from chi_all's derivative.
            for q in range(n):
                z = 1.0/a1[q] - 1.0
                if c_dc1:
                    j = cosmo3D._bisect_index_nb(chi_tab[0], chi_nz, z)
                else:
                    j = cosmo3D._piecewise_index_nb(z, c_nseg, c_start, c_xmin, c_inv_dx, chi_nz)
                jc = chi_nz - 3 if (j > chi_nz - 3) else j
                t[0, q] = chi_tab[0, jc]
                t[1, q] = chi_tab[0, jc+1]
                t[2, q] = chi_tab[0, jc+2]
                t[3, q] = chi_tab[1, jc]
                t[4, q] = chi_tab[1, jc+1]
                t[5, q] = chi_tab[1, jc+2]
                if jc > 0:
                    t[6, q] = chi_tab[0, jc-1]
                    t[7, q] = chi_tab[1, jc-1]
                else:  # chi_all's one-sided slope, (cj1 - cj)/(zj1 - zj): the same expression with the node itself.
                    t[6, q] = chi_tab[0, jc]
                    t[7, q] = chi_tab[1, jc]
            for q in range(n):
                a = a1[q]
                z = 1.0/a - 1.0
                dy = (z - t[0, q]) / (t[1, q] - t[0, q])
                up = (t[5, q] - t[3, q]) / (t[2, q] - t[0, q])
                down = (t[4, q] - t[7, q]) / (t[1, q] - t[6, q])
                dchidz = down + dy * (up - down)
                dchida = dchidz / coverH0 / (a * a)
                h1[q] = 1.0/((a*a)*dchida)
            # W_RSD's two terms (_W_RSD_combine_nb's operations).
            for q in range(n):
                w = (1 + 8. * ell) / ((2. * ell + 1.) * (2. * ell + 1.)) * v0[0, q] * v0[1, q] * v0[2, q]
                w -= 4. / (2 * ell + 3.) * math.sqrt((2 * ell + 1.) / (2 * ell + 3.)) * n1[q] * h1[q] * f1[q]
                WRSD[zl, i, idx[q]] = w
    return True


@accel.njit
def _C_gg_tomo_limber_sum_nb(nbin, nell, npts, cn, ell_prefactor, WB, KG, table, table_lin, do_table, do_lin):
    """Numba kernel of C_gg_tomo_limber_work's main loop, its last branch (no HOD, no one-loop bias): the Limber
    sums over the nodes, in increasing p, as the plain loop adds them. Each sum in two passes: the nodes' terms into
    a work row by the plain loop's operations, then added in increasing p.

    Parameters: nbin, nell; npts, cn: the nodes (cosmo_nodes_stack); ell_prefactor [nell]; WB [4][nbin][>=npts_max];
        KG [3 or 4][nbin][nell][>=npts_max]; table, table_lin [nbin][nell], written when do_table, do_lin.
    Returns: nothing.
    """
    term = np.empty(cn.shape[2])
    for zl in range(nbin):
        for i in range(nell):
            ep = ell_prefactor[i]
            for o in range(2):
                if (o == 0 and not do_table) or (o == 1 and not do_lin):
                    continue
                kg = 0 if o == 0 else 3
                for p in range(npts[zl]):
                    W = WB[0, zl, p]*WB[2, zl, p] + WB[1, zl, p]*ep*WB[3, zl, p] + KG[1, zl, i, p]
                    fK = cn[zl, CN_FK, p]
                    term[p] = KG[2, zl, i, p]*((W*W*KG[kg, zl, i, p])*cn[zl, CN_DCHIDA, p]/(fK*fK))*cn[zl, CN_WT, p]
                sum = 0.0
                for p in range(npts[zl]):
                    sum += term[p]
                if o == 0:
                    table[zl, i] = sum
                else:
                    table_lin[zl, i] = sum


# ---------------------------------------------------------------------------
# Batch galaxy-clustering Limber C_l^gg (auto spectra) at arbitrary
# multipole values: the entry point of C_gg_tomo_limber_work.
#
# Builds the Gauss-Legendre nodes of each lens bin on [amin_lens,
# amax_lens], with resolution selected by Ntable.high_def_integration.
# Magnification extends the support: those bins get a separate rule on
# the foreground (see create_cosmo_nodes_lens). Also builds the prefactor
# l (l+1)/(l + 1/2)^2, then calls C_gg_tomo_limber_work.
#
# With both outputs, one pass shares the nodes, the radial weights and the
# RSD kernel between them (see C_gg_tomo_limber_work), bitwise two separate
# calls.
#
# Example: C_cl_tomo calls it once with ells = 0, 1, ..., 149 to get both
# Limber terms of the non-Limber split for every lens bin at once.
#
# Cache invalidation:
# the static Gauss-Legendre table w, whose size is selected by
# abs(Ntable.high_def_integration), rebuilds when
# Ntable.random changes; the per-lens-bin cosmo_nodes are rebuilt on
# every call (they depend on the current cosmology).
# (C lines 5720-5758)
# ---------------------------------------------------------------------------
_C_gg_tomo_limber_nl_lin_nointerp_ells_w = None
_C_gg_tomo_limber_nl_lin_nointerp_ells_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)


def C_gg_tomo_limber_nl_lin_nointerp_ells(ells: np.ndarray, nell: int, NSIZE: int, out: np.ndarray,
                                          out_lin: np.ndarray) -> None:
    """Limber C_l^gg of every lens bin at a list of multipoles: the full model, the linear term of the non-Limber
    split, or both in one pass.

    Translates: cosmolike/cosmo2D.c#C_gg_tomo_limber_nl_lin_nointerp_ells (3ab49b0)

    ells: multipole values, length nell (need not be integers); nell: number of multipole values; NSIZE: number of gg
    power spectra, must equal redshift.clustering_nbin (auto spectra only); out: output [NSIZE][nell], the full model
    (P_delta, one-loop galaxy bias), indexed out[nz][i] (None: not computed); out_lin: output [NSIZE][nell], the
    linear term that the non-Limber C_cl_tomo subtracts, (D(a)/D(a_piv))^2 * P_lin(k, a_piv) per lens bin, b1 only
    (None: not computed).
    Returns nothing; the results are written into out and out_lin.
    """
    global _C_gg_tomo_limber_nl_lin_nointerp_ells_w
    cache = _C_gg_tomo_limber_nl_lin_nointerp_ells_cache

    # The Gauss-Legendre table, rebuilt on Ntable.random (C lines 5767-5780).
    if _C_gg_tomo_limber_nl_lin_nointerp_ells_w is None or basics.fdiff2(cache[0], structs.Ntable.random):
        hdi = abs(structs.Ntable.high_def_integration)
        szint = (60 + 50*structs.Ntable.high_def_integration if settings.is_dc1() else 128 if 0 == hdi else
                 256 if 1 == hdi else
                 512 if 2 == hdi else
                 1024 if hdi <= 4 else
                 2048 if 5 == hdi else
                 4096 if 6 == hdi else 8192)
        if _C_gg_tomo_limber_nl_lin_nointerp_ells_w is not None:
            gsl.gsl_integration_glfixed_table_free(_C_gg_tomo_limber_nl_lin_nointerp_ells_w)
        _C_gg_tomo_limber_nl_lin_nointerp_ells_w = basics.malloc_gslint_glfixed(szint)
        cache[0] = structs.Ntable.random
    w = _C_gg_tomo_limber_nl_lin_nointerp_ells_w

    # The checks (C lines 5781-5791).
    if NSIZE != structs.redshift.clustering_nbin:
        log.log_fatal("NSIZE = %d != clustering_nbin = %d (auto spectra only)",
                      NSIZE, structs.redshift.clustering_nbin)
        raise SystemExit(1)
    if nell <= 0:
        log.log_fatal("nell = %d <= 0", nell)
        raise SystemExit(1)
    if out is None and out_lin is None:
        log.log_fatal("no output requested")
        raise SystemExit(1)

    # The nodes of each lens bin (C lines 5793-5804).
    cn_all = [None] * structs.redshift.clustering_nbin  # cosmo_nodes cn_all[redshift.clustering_nbin]
    for zl in range(structs.redshift.clustering_nbin):
        amin = redshift_spline.amin_lens(zl)
        amax = redshift_spline.amax_lens(zl)
        if not (amin > 0) or not (amin < 1) or not (amax > 0) or not (amax < 1):
            log.log_fatal("0 < amin/amax < 1 not true")
            raise SystemExit(1)
        if not (amin < amax):
            log.log_fatal("amin < amax not true")
            raise SystemExit(1)
        cn_all[zl] = create_cosmo_nodes_lens(zl, w)

    # The prefactor l (l+1)/(l + 1/2)^2 (C lines 5806-5809).
    ep = basics.malloc1d(nell)
    for i in range(nell):
        ep[i] = ells[i]*(ells[i] + 1.)/((ells[i] + 0.5)*(ells[i] + 0.5))

    # The engine (C line 5811).
    C_gg_tomo_limber_work(cn_all, ells, ep, nell, out, out_lin)

    # (C lines 5813-5816)
    # free(ep): nothing in Python
    ep = None
    for zl in range(structs.redshift.clustering_nbin):
        free_cosmo_nodes(cn_all[zl])


# ---------------------------------------------------------------------------
# One of the two outputs of C_gg_tomo_limber_nl_lin_nointerp_ells:
# use_linear_ps = 0 the full model, 1 the linear term of the non-Limber
# split.
# (C lines 5819-5833)
# ---------------------------------------------------------------------------
def C_gg_tomo_limber_linpsopt_nointerp_ells(ells: np.ndarray, nell: int, NSIZE: int, use_linear_ps: int,
                                            out: np.ndarray) -> None:
    """One output of C_gg_tomo_limber_nl_lin_nointerp_ells: the full model or the linear term.

    Translates: cosmolike/cosmo2D.c#C_gg_tomo_limber_linpsopt_nointerp_ells (3ab49b0)

    ells: multipole values, length nell (need not be integers); nell: number of multipole values; NSIZE: number of gg
    power spectra (= redshift.clustering_nbin); use_linear_ps: 1 = linear term of the non-Limber split (P_lin, no
    one-loop bias), 0 = full model; out: output [NSIZE][nell], indexed out[nz][i].
    Returns nothing; the result is written into out.
    """
    # (C lines 5842-5847)
    if 0 == use_linear_ps:
        C_gg_tomo_limber_nl_lin_nointerp_ells(ells, nell, NSIZE, out, None)
    else:
        C_gg_tomo_limber_nl_lin_nointerp_ells(ells, nell, NSIZE, None, out)


# ---------------------------------------------------------------------------
# Batch galaxy-clustering Limber C_l^gg (full model) at arbitrary multipole
# values: C_gg_tomo_limber_linpsopt_nointerp_ells with use_linear_ps = 0.
# Used by the interpolation table of C_gg_tomo_limber, the Fourier-space
# data vectors, the notebook wrapper C_gg_tomo_limber_cpp, and
# C_gg_tomo_limber_nointerp_batch.
# (C lines 5850-5865)
# ---------------------------------------------------------------------------
def C_gg_tomo_limber_nointerp_ells(ells: np.ndarray, nell: int, NSIZE: int, out: np.ndarray) -> None:
    """The full Limber model of C_l^gg at a list of multipoles, every lens bin.

    Translates: cosmolike/cosmo2D.c#C_gg_tomo_limber_nointerp_ells (3ab49b0)

    ells: multipole values, length nell (need not be integers); nell: number of multipole values; NSIZE: number of gg
    power spectra (= redshift.clustering_nbin); out: output [NSIZE][nell], indexed out[nz][i].
    Returns nothing; the result is written into out.
    """
    # (C line 5873)
    C_gg_tomo_limber_linpsopt_nointerp_ells(ells, nell, NSIZE, 0, out)


# ---------------------------------------------------------------------------
# Batch galaxy-clustering Limber C_l^gg at the integer multipoles
# l = lmin, ..., lmax-1, written at their own index: Cl[nz][l].
# Thin wrapper around C_gg_tomo_limber_nointerp_ells.
#
# Example: w_gg_tomo (like.adopt_limber[LIMBER_GG] = 1) calls it with lmin = 1 and
# lmax = limits.LMIN_tab = 20 for the multipoles below the interpolation
# table; Cl[nz][0] is left untouched.
# (C lines 5876-5893)
# ---------------------------------------------------------------------------
def C_gg_tomo_limber_nointerp_batch(lmin: int, lmax: int, NSIZE: int, Cl: np.ndarray) -> None:
    """The full Limber C_l^gg at l = lmin..lmax-1, written at index l.

    Translates: cosmolike/cosmo2D.c#C_gg_tomo_limber_nointerp_batch (3ab49b0)

    lmin: first multipole (inclusive); lmax: last multipole (exclusive); NSIZE: number of gg power spectra
    (= redshift.clustering_nbin); Cl: output [NSIZE][>= lmax], indexed Cl[nz][l].
    Returns nothing; the result is written into Cl.
    """
    # The integer multipoles (C lines 5901-5910).
    nell = lmax - lmin
    if nell <= 0:
        log.log_fatal("lmax = %d <= lmin = %d", lmax, lmin)
        raise SystemExit(1)
    lx = basics.malloc1d(nell)
    for i in range(nell):
        lx[i] = float(lmin + i)
    tmp = basics.malloc2d(NSIZE, nell)

    # One batch, scattered to index l (C lines 5912-5919).
    C_gg_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp)

    for k in range(NSIZE):
        for i in range(nell):
            Cl[k][lmin + i] = tmp[k][i]
    # free(tmp); free(lx): nothing in Python
    tmp = None
    lx = None


# ---------------------------------------------------------------------------
# Shared state between C_gg_tomo_limber (which builds the interpolation table)
# and C_gg_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
# values for real-space correlation functions).
#
#   tab     - pointer to the cached table[clustering_nbin][nell]
#             (owned by C_gg_tomo_limber's static, auto-correlations only)
#   lim[0]  - log(l_min) of the interpolation grid
#   lim[1]  - log(l_max) of the interpolation grid
#   lim[2]  - uniform spacing in log(l): (lim[1] - lim[0]) / (nell - 1)
#   nell    - number of grid points in the interpolation table
# (C lines 5922-5934)
# ---------------------------------------------------------------------------
class gg_struct:
    """The file-level struct gg_ (an anonymous static struct in the C), zero as its "= {0}" gives.

    Translates: cosmolike/cosmo2D.c#gg_ (3ab49b0)
    """

    def __init__(self) -> None:
        self.tab = None                  # double**: the cached table[clustering_nbin][nell]
        self.lim: np.ndarray = np.zeros(3)  # ln(l_min), ln(l_max), spacing in ln(l)
        self.nell: int = 0               # number of grid points


gg_ = gg_struct()


# ---------------------------------------------------------------------------
# Galaxy clustering angular power spectrum C_l^gg with interpolation
# (auto spectra only: ni must equal nj).
#
# Builds the (lens bin, log ell) table with one
# C_gg_tomo_limber_nointerp_ells call (log-spaced grid,
# Ntable.N_ell[NODES_DENSE] points covering l = LMIN_tab..LMAX), then
# caches it for subsequent lookups. Returns the interpolated value at
# the requested l via interpol1d.
#
# Why the table is shared through the gg_ static struct: the
# real-space projection (w_gg_tomo) needs C_l at every integer
# multipole up to Ntable.LMAX ~ 1e5, for every tomographic pair,
# inside its Legendre/Hankel sums - millions of table reads per
# likelihood evaluation. Only the vectorized batch reader
# (C_gg_tomo_limber_fill, which runs the interpol1d linear read four
# multipoles at a time through AVX2 gathers) sustains that rate;
# calling this function one multipole at a time would dominate the
# whole evaluation.
#
# The struct is how the table travels between the two functions.
# The builder (this function) and the reader (the _fill) never call
# each other - the real-space projection calls the builder once to
# refresh the table and then the reader, the C_ell paths call only the
# builder - so no argument list connects them. Instead the
# builder publishes the table pointer and the grid geometry (the
# ln(ell) limits, spacing and node count) in the file-scope struct,
# and the reader picks them up there.
#
# The table keeps the exact per-node quadrature at every one of its
# N_ell nodes: do not apply the internal coarse-grid upsampling of the
# ss/gs tables here (Ntable.N_ell[NODES_COARSE]) - the clustering auto
# spectra carry BAO wiggles in exactly the ell range the spline would
# smooth over.
#
# Cache invalidation:
# the static table and grid limits rebuild when the
# table is NULL or Ntable.random changes; the values refill when any of
# cosmology.random, nuisance.random_photoz_clustering,
# redshift.random_clustering, Ntable.random,
# nuisance.random_galaxy_bias, include_HOD_GX, or redshift.random_shear
# (with magnification the source n(z) sets the lens range) change.
# (C lines 5936-5987)
# ---------------------------------------------------------------------------
_C_gg_tomo_limber_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_C_gg_tomo_limber_table = None
_C_gg_tomo_limber_nell = 0
_C_gg_tomo_limber_NSIZE = 0
_C_gg_tomo_limber_lim = np.zeros(3)


def C_gg_tomo_limber(l: float, ni: int, nj: int) -> float:
    """C_l^gg of lens bin ni (auto spectrum) from the cached log-ell table, by linear interpolation in ln l.

    Translates: cosmolike/cosmo2D.c#C_gg_tomo_limber (3ab49b0)

    l: multipole moment (continuous; outside the grid the lookup warns and extrapolates); ni: first lens redshift bin;
    nj: second lens redshift bin (must equal ni).
    Returns C_l^gg of lens bin ni (auto spectrum).
    """
    # cross redshift bin not supported
    global _C_gg_tomo_limber_table, _C_gg_tomo_limber_nell, _C_gg_tomo_limber_NSIZE
    cache = _C_gg_tomo_limber_cache
    lim = _C_gg_tomo_limber_lim

    # The geometry tier: grid limits and the table (C lines 6000-6014).
    # `cosmolike/cosmo2D.c`, suspected bug 1: the table is sized by redshift.clustering_nbin but rebuilt only when
    # Ntable.random changes.
    if _C_gg_tomo_limber_table is None or basics.fdiff2(cache[3], structs.Ntable.random):
        _C_gg_tomo_limber_nell = int(structs.Ntable.N_ell[structs.NODES_DENSE])
        _C_gg_tomo_limber_NSIZE = structs.redshift.clustering_nbin
        lim[0] = math.log(max(structs.limits.LMIN_tab, 1.0))
        lim[1] = math.log(structs.Ntable.LMAX + 1)
        lim[2] = (lim[1] - lim[0]) / (float(_C_gg_tomo_limber_nell) - 1.0)
        if _C_gg_tomo_limber_table is not None:
            # free(table): nothing in Python
            _C_gg_tomo_limber_table = None
        _C_gg_tomo_limber_table = basics.malloc2d(_C_gg_tomo_limber_NSIZE, _C_gg_tomo_limber_nell)

        gg_.tab = _C_gg_tomo_limber_table
        gg_.lim[0] = lim[0]
        gg_.lim[1] = lim[1]
        gg_.lim[2] = lim[2]
        gg_.nell = _C_gg_tomo_limber_nell
    table = _C_gg_tomo_limber_table
    nell = _C_gg_tomo_limber_nell
    NSIZE = _C_gg_tomo_limber_NSIZE

    # The physics tier: the table's values (C lines 6016-6040).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_clustering) or
            basics.fdiff2(cache[2], structs.redshift.random_clustering) or
            basics.fdiff2(cache[3], structs.Ntable.random) or
            basics.fdiff2(cache[4], structs.nuisance.random_galaxy_bias) or
            basics.fdiff2(cache[5], int(include_HOD_GX)) or
            # redshift.random_shear: with magnification bias on, amax_lens
            # (redshift_spline.c) ends the lens range at the source z_min,
            # so a new source n(z) alone moves these integrals
            basics.fdiff2(cache[6], structs.redshift.random_shear)):
        lx = basics.malloc1d(nell)
        for i in range(nell):
            lx[i] = math.exp(lim[0] + i*lim[2])
        C_gg_tomo_limber_nointerp_ells(lx, nell, NSIZE, table)
        # free(lx): nothing in Python
        lx = None
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_clustering
        cache[2] = structs.redshift.random_clustering
        cache[3] = structs.Ntable.random
        cache[4] = structs.nuisance.random_galaxy_bias
        cache[5] = int(include_HOD_GX)
        cache[6] = structs.redshift.random_shear

    # The checks and the read (C lines 6042-6061).
    if (ni < 0 or ni > structs.redshift.clustering_nbin - 1 or
            nj < 0 or nj > structs.redshift.clustering_nbin - 1):
        log.log_fatal("error in selecting bin number (ni,nj) = [%d,%d]", ni, nj)
        raise SystemExit(1)
    if ni != nj:
        log.log_fatal("cross-tomography not supported")
        raise SystemExit(1)
    lnl = math.log(l)
    if lnl < lim[0]:
        log.log_warn("l = %e < lmin = %e. Extrapolation adopted", l, math.exp(lim[0]))
    if lnl > lim[1]:
        log.log_warn("l = %e > lmax = %e. Extrapolation adopted", l, math.exp(lim[1]))
    q = ni  # cross redshift bin not supported; not using N_CL(ni, nj)
    if q < 0 or q > NSIZE - 1:
        log.log_fatal("internal logic error in selecting bin number")
        raise SystemExit(1)
    return basics.interpol1d(table[q], nell, lim[0], lim[1], lim[2], lnl)


# ---------------------------------------------------------------------------
# Fast batch interpolation of the galaxy clustering C_l table at integer
# multipoles. Called by w_gg_tomo to fill ~100k ell values for the Hankel
# transform C_l -> w(theta). Uses limber_fill_interp which processes 4 ells
# per iteration via AVX2 gather instructions (i32gather_pd).
#
# Requires C_gg_tomo_limber to have been called first to populate gg_.tab.
# (C lines 6064-6082)
# ---------------------------------------------------------------------------
def C_gg_tomo_limber_fill(nz: int, lmin: int, lmax: int, ln_ell: np.ndarray, out: np.ndarray) -> None:
    """Read the gg_ table at every integer l in [lmin, lmax) by linear interpolation in ln l.

    Translates: cosmolike/cosmo2D.c#C_gg_tomo_limber_fill (3ab49b0)

    nz: lens bin index (0..clustering_nbin-1); lmin: first multipole to fill (inclusive); lmax: last multipole to fill
    (exclusive); ln_ell: precomputed log(l) array, indexed by l; out: output C_l array, indexed by l.
    Returns nothing; the interpolated C_l are written into out at indices lmin..lmax-1.
    """
    # (C lines 6091-6094)
    tab = [gg_.tab[nz]]  # const double* tab[1]
    dst = [out]          # double* dst[1]
    limber_fill_interp(1, tab, dst, lmin, lmax, ln_ell,
                       gg_.lim[0], 1.0/gg_.lim[2], gg_.nell)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# GK = GALAXY x CMB LENSING (C lines 6097-6108)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Core workhorse for all galaxy x CMB-lensing C_l computations (the interp
# table in C_gk_tomo_limber and the low-ell batch in
# C_gk_tomo_limber_nointerp_batch).
#
# Same design as C_gg_tomo_limber_work with one galaxy leg replaced by the
# CMB convergence kernel: precompute all expensive quantities on a fixed
# grid of quadrature points, then evaluate the Limber integral for every
# (ell, lens bin) combination with SIMD-vectorized inner loops.
#
# Computes, per lens bin and multipole l, with ep = l(l+1)/(l+0.5)^2 and
# k = (l + 1/2)/fK(a):
#
#   C_l^gk = ep * int da (dchida/fK^2) W_k *
#            [ (W_gal b1 + W_mag ep bmag + W_RSD) P_delta
#              + W_gal (D^4 (b2/2 P_d1d2 + bs2/2 P_d1s2 + b3/2 P_d1p3)
#                       + bK k^2 P_delta) ]
#
# The one-loop bias terms (second line) enter only when has_b2_galaxies()
# and read the FPTbias tables (zero outside their k range, as in the gg
# batch). RSD is gated on the file-scope include_RSD_GK with the same
# reach mask as the gg batch. HOD is not implemented here (log_fatal),
# unlike the gg batch, which has an HOD branch.
#
# Memory layout (npts = npts_max, the largest node count over the lens
# bins, as in the gg batch: each bin's sum runs over its own nodes):
#   WB[5][clustering_nbin][npts]        W_gal, W_mag, b1, bmag, W_k
#   WO[4][clustering_nbin][npts]        b2, bs2, b3, bK    (one-loop only)
#   KG[3][clustering_nbin][nell][npts]  PK, W_RSD, mask
#   KB[3][clustering_nbin][nell][npts]  P_d1d2, P_d1s2, P_d1p3
#                                       (one-loop only; zero outside the
#                                       FPTbias k range)
#
# Cache invalidation:
# none here - every input arrives precomputed; the
# warm-up prelude initializes the lazily-built statics of the kernel and
# power-spectrum functions single-threaded before the parallel regions.
# (C lines 6110-6158)
# ---------------------------------------------------------------------------
def C_gk_tomo_limber_work(cn_all: list, lx: np.ndarray, ell_prefactor: np.ndarray, nell: int,
                          table: np.ndarray) -> None:
    """The engine of the Limber galaxy x CMB-lensing C_l: precomputes kernels, biases, and P per node, then sums the
    Gauss-Legendre quadrature of every (lens bin, multipole).

    Translates: cosmolike/cosmo2D.c#C_gk_tomo_limber_work (3ab49b0)

    cn_all: quadrature nodes per lens bin [clustering_nbin]; lx: multipole values (length nell); ell_prefactor:
    l*(l+1)/(l+0.5)^2 per multipole (length nell); nell: number of multipole values; table: output
    [clustering_nbin][nell].
    Returns nothing; the result is written into table.
    """
    # The HOD check and the sizes (C lines 6167-6179).
    if 1 == include_HOD_GX:
        log.log_fatal("HOD not implemented in the batched gk path")
        raise SystemExit(1)
    nbin = structs.redshift.clustering_nbin
    nonlinear_bias = has_b2_galaxies()

    # per-node arrays are padded to the largest node count over the bins
    npts_max = 0
    for zl in range(nbin):
        if cn_all[zl].npts > npts_max:
            npts_max = cn_all[zl].npts
    # -----------------------------------------------------------------------
    # Warm up all functions that lazily initialize internal static tables.
    # Must be called single-threaded before any parallel region touches them.
    # (C lines 6180-6210)
    # -----------------------------------------------------------------------
    cn = cn_all[0]
    a = cn.data[CN_A][0]
    fK = cn.data[CN_FK][0]
    hoh0 = cn.data[CN_HOVERH0][0]
    ell = lx[0] + 0.5
    radial_weights.W_gal(a, 0, hoh0)
    radial_weights.W_mag(a, fK, 0)
    radial_weights.W_k(a, fK)
    cosmo3D.Pdelta(ell/fK, a)
    bias.gb1(0.1, 0)
    bias.gbmag(0.1, 0)
    if 1 == include_RSD_GK:
        cosmo3D.chi(structs.limits.a_min)
        cosmo3D.a_chi(0.9)
        radial_weights.W_RSD(100, 0.9, 0.95, 0)
    if 1 == nonlinear_bias:
        bias.gb2(0.1, 0)
        bias.gbs2(0.1, 0)
        bias.gb3(0.1, 0)
        bias.gbK(0.1, 0)
        if 0 == structs.nuisance.IA_code:
            pt_cfastpt.get_FPT_bias()

    # The RSD reach and the FPTbias ln k range (C lines 6211-6217).
    chi_a_min = cosmo3D.chi(structs.limits.a_min) if 1 == include_RSD_GK else 0.0
    limbias = np.array([0.0, 0.0, 0.0])
    if 1 == nonlinear_bias:
        limbias[0] = math.log(structs.FPTbias.krange[structs.RANGE_MIN])
        limbias[1] = math.log(structs.FPTbias.krange[structs.RANGE_MAX])
        limbias[2] = (limbias[1] - limbias[0])/structs.FPTbias.N

    # -----------------------------------------------------------------------
    # Allocate precomputed arrays (padded to npts_max)
    # (C lines 6219-6229)
    # -----------------------------------------------------------------------
    WB = basics.malloc3d(5, nbin, npts_max)
    KG = basics.malloc4d(3, nbin, nell, npts_max)
    WO = None
    KB = None
    if 1 == nonlinear_bias:
        WO = basics.malloc3d(4, nbin, npts_max)
        KB = basics.malloc4d(3, nbin, nell, npts_max)

    # per-thread scratch of the batched P reads (Pdelta_at_a: one call per
    # node, the z half of the table read once per node instead of once per
    # multipole): KPN[2t] = the node's Limber wavenumbers, KPN[2t+1] = P
    # (C lines 6231-6234)
    KPN = basics.malloc2d(2*omp.omp_get_max_threads(), nell)
    # OpenMP: parallel region over the three precompute loops (C line 6235)

    # ---------------------------------------------------------------------
    # Precompute: lens weights, galaxy biases, CMB convergence kernel
    # (C lines 6237-6262)
    # ---------------------------------------------------------------------
    # OpenMP: for collapse(2) over (zl, p), schedule(static) nowait (C line 6240)
    for zl in range(nbin):
        for p in range(npts_max):
            cn = cn_all[zl]
            if p >= cn.npts:
                continue  # padding node: bin zl has fewer nodes
            a = cn.data[CN_A][p]
            fK = cn.data[CN_FK][p]
            z = 1.0/a - 1.0
            WB[0][zl][p] = radial_weights.W_gal(a, zl, cn.data[CN_HOVERH0][p])
            WB[1][zl][p] = radial_weights.W_mag(a, fK, zl)
            WB[2][zl][p] = bias.gb1(z, zl)
            WB[3][zl][p] = bias.gbmag(z, zl)
            WB[4][zl][p] = radial_weights.W_k(a, fK)
            if 1 == nonlinear_bias:
                WO[0][zl][p] = bias.gb2(z, zl)
                WO[1][zl][p] = bias.gbs2(z, zl)
                WO[2][zl][p] = bias.gb3(z, zl)
                WO[3][zl][p] = bias.gbK(z, zl)
    # ---------------------------------------------------------------------
    # Precompute: P_delta of every node at every multipole, one batched
    # read per node (see KPN). Its own loop over (bin, node), since the
    # fill below runs over (bin, ell, node); nowait, because the two write
    # disjoint slots.
    # (C lines 6263-6286)
    # ---------------------------------------------------------------------
    # OpenMP: for collapse(2) over (zl, p), schedule(static) nowait (C line 6269)
    for zl in range(nbin):
        for p in range(npts_max):
            cn = cn_all[zl]
            if p >= cn.npts:
                continue  # padding node: bin zl has fewer nodes
            kn = KPN[2*omp.omp_get_thread_num()]
            pn = KPN[2*omp.omp_get_thread_num() + 1]
            for i in range(nell):
                kn[i] = (lx[i] + 0.5)/cn.data[CN_FK][p]
            cosmo3D.Pdelta_at_a(cn.data[CN_A][p], kn, nell, pn)
            for i in range(nell):
                KG[0][zl][i][p] = pn[i]
    # ---------------------------------------------------------------------
    # Precompute: RSD kernel and its support, one-loop kernels
    # (C lines 6287-6330)
    # ---------------------------------------------------------------------
    # OpenMP: for collapse(3) over (zl, i, p), schedule(static) (C line 6290)
    for zl in range(nbin):
        for i in range(nell):
            for p in range(npts_max):
                cn = cn_all[zl]
                if p >= cn.npts:
                    continue  # padding node: bin zl has fewer nodes
                fK = cn.data[CN_FK][p]
                ell = lx[i] + 0.5
                k = ell/fK
                KG[1][zl][i][p] = 0.0
                KG[2][zl][i][p] = 1.0
                if 1 == include_RSD_GK:
                    chi_0 = ell/k
                    chi_1 = (ell + 1.0)/k
                    if chi_1 > chi_a_min:
                        # The reach mask drops the whole node (see the page, Tests to run 2).
                        KG[2][zl][i][p] = 0.0
                    else:
                        a_0 = cosmo3D.a_chi(chi_0)
                        a_1 = cosmo3D.a_chi(chi_1)
                        KG[1][zl][i][p] = radial_weights.W_RSD(ell, a_0, a_1, zl)
                if 1 == nonlinear_bias:
                    lnk = math.log(k)
                    in_ = (lnk >= limbias[0] and lnk <= limbias[1])
                    lb = limbias
                    N = structs.FPTbias.N
                    KB[0][zl][i][p] = (basics.interpol1d(structs.FPTbias.tab[0], N, lb[0], lb[1], lb[2], lnk)
                                       if in_ else 0.0)
                    KB[1][zl][i][p] = (basics.interpol1d(structs.FPTbias.tab[2], N, lb[0], lb[1], lb[2], lnk)
                                       if in_ else 0.0)
                    KB[2][zl][i][p] = (basics.interpol1d(structs.FPTbias.tab[5], N, lb[0], lb[1], lb[2], lnk)
                                       if in_ else 0.0)

    # -----------------------------------------------------------------------
    # Main integration loop. restrict pointers hoisted for contiguous loads.
    # (C lines 6332-6385)
    # -----------------------------------------------------------------------
    # OpenMP: parallel for collapse(2) over (zl, i), schedule(static) (C line 6335)
    for zl in range(nbin):
        for i in range(nell):
            cn = cn_all[zl]
            npts = cn.npts  # the nodes of bin zl
            ell = lx[i] + 0.5
            ep = ell_prefactor[i]

            fK = cn.data[CN_FK]
            dchida = cn.data[CN_DCHIDA]
            wt = cn.data[CN_WT]
            WGAL = WB[0][zl]
            WMAG = WB[1][zl]
            b1 = WB[2][zl]
            bmag = WB[3][zl]
            WKC = WB[4][zl]
            PK = KG[0][zl][i]
            WRSD = KG[1][zl][i]
            mask = KG[2][zl][i]

            sum = 0.0
            if 1 == nonlinear_bias:
                growfac = cn.data[CN_GROWFAC]
                b2 = WO[0][zl]
                bs2 = WO[1][zl]
                b3 = WO[2][zl]
                bk = WO[3][zl]
                d1d2 = KB[0][zl][i]
                d1s2 = KB[1][zl][i]
                d1p3 = KB[2][zl][i]
                # OpenMP: simd reduction(+:sum) (C line 6365); the sum runs in order here
                for p in range(npts):
                    W = WGAL[p]*b1[p] + WMAG[p]*ep*bmag[p] + WRSD[p]
                    k = ell/fK[p]
                    g4 = growfac[p]*growfac[p]*growfac[p]*growfac[p]
                    oneloop = WGAL[p]*(g4*(0.5*b2[p]*d1d2[p] + 0.5*bs2[p]*d1s2[p] + 0.5*b3[p]*d1p3[p]) +
                                       (bk[p]*k*k*PK[p]))
                    sum += mask[p]*WKC[p]*((W*PK[p] + oneloop)*dchida[p]/(fK[p]*fK[p]))*wt[p]
            else:
                # OpenMP: simd reduction(+:sum) (C line 6377); the sum runs in order here
                for p in range(npts):
                    W = WGAL[p]*b1[p] + WMAG[p]*ep*bmag[p] + WRSD[p]
                    sum += mask[p]*WKC[p]*((W*PK[p])*dchida[p]/(fK[p]*fK[p]))*wt[p]
            table[zl][i] = sum*ep
    # free(WB); free(KG); free(KPN); free(WO); free(KB): nothing in Python (C lines 6386-6388)
    WB = None
    KG = None
    KPN = None
    if WO is not None:
        WO = None
    if KB is not None:
        KB = None


# ---------------------------------------------------------------------------
# Batch computation of galaxy x CMB-lensing C_l at arbitrary multipole
# values: the entry point of C_gk_tomo_limber_work.
#
# Builds the Gauss-Legendre nodes of each lens bin on [amin_lens,
# amax_lens], with resolution selected by Ntable.high_def_integration.
# Magnification extends the support: those bins get a separate rule on
# the foreground (see create_cosmo_nodes_lens). Also builds the spin-0 factor
# l*(l+1)/(l + 1/2)^2 per multipole, then calls C_gk_tomo_limber_work.
#
# Cache invalidation:
# the static Gauss-Legendre table rebuilds when
# Ntable.random changes; the quadrature nodes are rebuilt on every call
# (they depend on the current cosmology through create_cosmo_nodes_lens).
# (C lines 6391-6416)
# ---------------------------------------------------------------------------
_C_gk_tomo_limber_nointerp_ells_w = None
_C_gk_tomo_limber_nointerp_ells_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)


def C_gk_tomo_limber_nointerp_ells(ells: np.ndarray, nell: int, NSIZE: int, out: np.ndarray) -> None:
    """Limber C_l^gk of every lens bin at a list of multipoles.

    Translates: cosmolike/cosmo2D.c#C_gk_tomo_limber_nointerp_ells (3ab49b0)

    ells: multipole values, length nell (need not be integers); nell: number of multipole values; NSIZE: number of
    lens tomographic bins, must equal redshift.clustering_nbin (one spectrum per lens bin - the CMB is a single source
    plane); out: output [NSIZE][nell], indexed as out[nz][i].
    Returns nothing; the result is written into out.
    """
    global _C_gk_tomo_limber_nointerp_ells_w
    cache = _C_gk_tomo_limber_nointerp_ells_cache

    # The Gauss-Legendre table, rebuilt on Ntable.random (C lines 6424-6438).
    if _C_gk_tomo_limber_nointerp_ells_w is None or basics.fdiff2(cache[0], structs.Ntable.random):
        hdi = abs(structs.Ntable.high_def_integration)
        szint = (64 if 0 == hdi else
                 128 if 1 == hdi else
                 256 if 2 == hdi else
                 512 if 3 == hdi else
                 1024 if 4 == hdi else
                 2048 if 5 == hdi else
                 4096 if 6 == hdi else 8192)
        if _C_gk_tomo_limber_nointerp_ells_w is not None:
            gsl.gsl_integration_glfixed_table_free(_C_gk_tomo_limber_nointerp_ells_w)
        _C_gk_tomo_limber_nointerp_ells_w = basics.malloc_gslint_glfixed(szint)
        cache[0] = structs.Ntable.random
    w = _C_gk_tomo_limber_nointerp_ells_w

    # The checks (C lines 6440-6447).
    if NSIZE != structs.redshift.clustering_nbin:
        log.log_fatal("NSIZE = %d != clustering_nbin = %d", NSIZE,
                      structs.redshift.clustering_nbin)
        raise SystemExit(1)
    if nell <= 0:
        log.log_fatal("nell = %d <= 0", nell)
        raise SystemExit(1)

    # The nodes of each lens bin (C lines 6449-6457).
    cn_all = [None] * structs.redshift.clustering_nbin  # cosmo_nodes cn_all[redshift.clustering_nbin]
    for b in range(structs.redshift.clustering_nbin):
        amin = redshift_spline.amin_lens(b)
        amax = redshift_spline.amax_lens(b)
        if not (amin > 0) or not (amin < 1) or not (amax > 0) or not (amax < 1):
            log.log_fatal("0 < amin/amax < 1 not true")
            raise SystemExit(1)
        cn_all[b] = create_cosmo_nodes_lens(b, w)

    # The spin-0 factor l*(l+1)/(l + 1/2)^2 (C lines 6459-6464).
    epf = basics.malloc1d(nell)
    for i in range(nell):
        l = ells[i]
        ell = l + 0.5
        epf[i] = l*(l + 1.0)/(ell*ell)

    # The engine (C line 6466).
    C_gk_tomo_limber_work(cn_all, ells, epf, nell, out)

    # (C lines 6468-6471)
    # free(epf): nothing in Python
    epf = None
    for b in range(structs.redshift.clustering_nbin):
        free_cosmo_nodes(cn_all[b])


# ---------------------------------------------------------------------------
# Batch computation of galaxy x CMB-lensing C_l at the integer multipoles
# lmin..lmax-1: a thin wrapper around C_gk_tomo_limber_nointerp_ells.
#
# Builds the integer multipole list, runs one batch call, and scatters the
# results into Cl at their own multipole indices (Cl[nz][l], not packed
# from zero) - the layout the low-ell loop of w_gk_tomo consumes.
# (C lines 6474-6490)
# ---------------------------------------------------------------------------
def C_gk_tomo_limber_nointerp_batch(lmin: int, lmax: int, NSIZE: int, Cl: np.ndarray) -> None:
    """Limber C_l^gk at l = lmin..lmax-1, written at index l.

    Translates: cosmolike/cosmo2D.c#C_gk_tomo_limber_nointerp_batch (3ab49b0)

    lmin: first multipole (inclusive); lmax: last multipole (exclusive); NSIZE: number of lens tomographic bins
    (= redshift.clustering_nbin); Cl: output [NSIZE][>=lmax], written at indices lmin..lmax-1.
    Returns nothing; the result is written into Cl.
    """
    # The integer multipoles (C lines 6498-6508).
    nell = lmax - lmin
    if nell <= 0:
        log.log_fatal("lmax = %d <= lmin = %d", lmax, lmin)
        raise SystemExit(1)
    lx = basics.malloc1d(nell)
    for i in range(nell):
        lx[i] = float(lmin + i)

    tmp = basics.malloc2d(NSIZE, nell)

    # One batch, scattered to index l (C lines 6510-6518).
    C_gk_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp)

    for k in range(NSIZE):
        for i in range(nell):
            Cl[k][lmin + i] = tmp[k][i]

    # free(tmp); free(lx): nothing in Python
    tmp = None
    lx = None


# ---------------------------------------------------------------------------
# Single-ell galaxy x CMB-lensing C_l: a point diagnostic on the batch
# engine.
#
# Runs one C_gk_tomo_limber_nointerp_ells call at a single multipole and
# reads one entry, so it pays the whole-tomography batch cost per call
# (every lens bin is computed even though one number is returned). Never
# loop this over (l, ni): call C_gk_tomo_limber_nointerp_ells once and
# index the result instead.
#
# Kept in the API as the exact per-multipole entry point of the probe (the
# C_ss_tomo_limber_nointerp pattern): notebooks evaluate single points
# here, and a per-integer-multipole Limber value is what a non-Limber
# pipeline consumes.
# (C lines 6521-6543)
# ---------------------------------------------------------------------------
def C_gk_tomo_limber_nointerp(l: float, ni: int) -> float:
    """One C_l^gk at one multipole, computing every lens bin (slow: use the batch version).

    Translates: cosmolike/cosmo2D.c#C_gk_tomo_limber_nointerp (3ab49b0)

    l: multipole moment; ni: lens redshift bin index (0..redshift.clustering_nbin-1).
    Returns C_l^gk of lens bin ni with the full Limber model (nonlinear P_delta, one-loop bias when enabled).
    """
    # slow (whole-tomography batch per call) - use the batch version
    # (C lines 6549-6560)
    if ni < 0 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)
    NSIZE = structs.redshift.clustering_nbin
    tmp = basics.malloc2d(NSIZE, 1)
    ell = l

    C_gk_tomo_limber_nointerp_ells(np.array([ell]), 1, NSIZE, tmp)  # &ell: a one-element array

    res = tmp[ni][0]
    # free(tmp): nothing in Python
    tmp = None
    return res


# ---------------------------------------------------------------------------
# Shared state between C_gk_tomo_limber (which builds the interpolation table)
# and C_gk_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
# values for real-space correlation functions).
#
#   tab     - pointer to the cached table[clustering_nbin][nell]
#             (owned by C_gk_tomo_limber's static)
#   lim[0]  - log(l_min) of the interpolation grid
#   lim[1]  - log(l_max) of the interpolation grid
#   lim[2]  - uniform spacing in log(l): (lim[1] - lim[0]) / (nell - 1)
#   nell    - number of grid points in the interpolation table
# (C lines 6563-6575)
# ---------------------------------------------------------------------------
class gk_struct:
    """The file-level struct gk_ (an anonymous static struct in the C), zero as its "= {0}" gives.

    Translates: cosmolike/cosmo2D.c#gk_ (3ab49b0)
    """

    def __init__(self) -> None:
        self.tab = None                  # double**: the cached table[clustering_nbin][nell]
        self.lim: np.ndarray = np.zeros(3)  # ln(l_min), ln(l_max), spacing in ln(l)
        self.nell: int = 0               # number of grid points


gk_ = gk_struct()


# ---------------------------------------------------------------------------
# Galaxy x CMB-lensing angular power spectrum C_l^gk with interpolation.
#
# Builds the (lens bin, log ell) table with one
# C_gk_tomo_limber_nointerp_ells call (log-spaced grid,
# Ntable.N_ell[NODES_DENSE] points covering l = LMIN_tab..LMAX), then
# caches it for subsequent lookups. Returns the interpolated value at
# the requested l via interpol1d.
#
# Why the table is shared through the gk_ static struct: the
# real-space projection (w_gk_tomo) needs C_l at every integer
# multipole up to Ntable.LMAX ~ 1e5, for every tomographic pair,
# inside its Legendre/Hankel sums - millions of table reads per
# likelihood evaluation. Only the vectorized batch reader
# (C_gk_tomo_limber_fill, which runs the interpol1d linear read four
# multipoles at a time through AVX2 gathers) sustains that rate;
# calling this function one multipole at a time would dominate the
# whole evaluation.
#
# The struct is how the table travels between the two functions.
# The builder (this function) and the reader (the _fill) never call
# each other - the real-space projection calls the builder once to
# refresh the table and then the reader, the C_ell paths call only the
# builder - so no argument list connects them. Instead the
# builder publishes the table pointer and the grid geometry (the
# ln(ell) limits, spacing and node count) in the file-scope struct,
# and the reader picks them up there.
#
# Stored values carry no CMB beam or pixel window; w_gk_tomo
# multiplies its own copy by the beam_cmb/w_pixel filter.
#
# When Ntable.N_ell[NODES_COARSE] is active, the exact quadrature instead
# runs on the internal coarse grid and the house cubic spline
# upsamples onto the unchanged N_ell nodes (the strategy block inside
# explains why this wins).
#
# Cache invalidation:
# the static table and grid limits rebuild when the
# table is NULL or Ntable.random changes; the values refill when any of
# cosmology.random, nuisance.random_photoz_clustering,
# redshift.random_clustering, Ntable.random,
# nuisance.random_galaxy_bias, or redshift.random_shear (with
# magnification the source n(z) sets the lens range) change.
# (C lines 6577-6629)
# ---------------------------------------------------------------------------
_C_gk_tomo_limber_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_C_gk_tomo_limber_table = None
_C_gk_tomo_limber_nell = 0
_C_gk_tomo_limber_lim = np.zeros(3)
_C_gk_tomo_limber_lx = None
_C_gk_tomo_limber_ncoarse = 0   # active internal coarse grid size (0 = off)
_C_gk_tomo_limber_dlnc = 0.     # coarse grid spacing in ln(ell)
_C_gk_tomo_limber_lxc = None    # coarse ell nodes
_C_gk_tomo_limber_qidx = None   # fine node -> coarse interval (uniform
_C_gk_tomo_limber_qdel = None   #   grids: precomputed, no search)
_C_gk_tomo_limber_tabc = None   # coarse C_ell values
_C_gk_tomo_limber_cspl = None   # natural-cubic-spline c coefficients


def C_gk_tomo_limber(l: float, ni: int) -> float:
    """C_l^gk of lens bin ni from the cached log-ell table (exact, or upsampled from a coarse grid by a cubic spline),
    by linear interpolation in ln l.

    Translates: cosmolike/cosmo2D.c#C_gk_tomo_limber (3ab49b0)

    l: multipole moment (continuous; outside the grid the lookup warns and extrapolates); ni: lens redshift bin (the
    CMB is a single source plane, so there is no second bin index).
    Returns C_l^gk of lens bin ni.
    """
    global _C_gk_tomo_limber_table, _C_gk_tomo_limber_nell, _C_gk_tomo_limber_lx, _C_gk_tomo_limber_ncoarse
    global _C_gk_tomo_limber_dlnc, _C_gk_tomo_limber_lxc, _C_gk_tomo_limber_qidx, _C_gk_tomo_limber_qdel
    global _C_gk_tomo_limber_tabc, _C_gk_tomo_limber_cspl
    cache = _C_gk_tomo_limber_cache
    lim = _C_gk_tomo_limber_lim

    # The geometry tier: grid limits, the table, and the fine ell nodes (C lines 6645-6664).
    # `cosmolike/cosmo2D.c`, suspected bug 1: the tables are sized by redshift.clustering_nbin but rebuilt only when
    # Ntable.random changes.
    if _C_gk_tomo_limber_table is None or basics.fdiff2(cache[3], structs.Ntable.random):
        _C_gk_tomo_limber_nell = int(structs.Ntable.N_ell[structs.NODES_DENSE])
        nell = _C_gk_tomo_limber_nell
        lim[0] = math.log(max(structs.limits.LMIN_tab, 1.0))
        lim[1] = math.log(structs.Ntable.LMAX + 1)
        lim[2] = (lim[1] - lim[0])/(float(structs.Ntable.N_ell[structs.NODES_DENSE]) - 1.0)
        if _C_gk_tomo_limber_table is not None:
            # free(table): nothing in Python
            _C_gk_tomo_limber_table = None
        _C_gk_tomo_limber_table = basics.malloc2d(structs.redshift.clustering_nbin,
                                                  int(structs.Ntable.N_ell[structs.NODES_DENSE]))

        gk_.tab = _C_gk_tomo_limber_table
        gk_.lim[0] = lim[0]
        gk_.lim[1] = lim[1]
        gk_.lim[2] = lim[2]
        gk_.nell = nell

        if _C_gk_tomo_limber_lx is not None:
            # free(lx): nothing in Python
            _C_gk_tomo_limber_lx = None
        _C_gk_tomo_limber_lx = basics.malloc1d(nell)
        lx = _C_gk_tomo_limber_lx
        for i in range(nell):
            lx[i] = math.exp(lim[0] + i*lim[2])

        # Coarse-grid workspace (the strategy is explained where the grid
        # is used, in the refill block below): every allocation lives
        # here, in the Ntable rebuild block; the per-cosmology refill only
        # fills. The pieces are:
        #   lxc        - the ncoarse ell nodes, log-spaced over the same
        #                [lim[0], lim[1]] range as the fine table
        #   tabc, cspl - the coarse C_ell values and their cubic-spline
        #                coefficients, one row per lens (clustering) bin
        #   qidx, qdel - for each fine node, the coarse interval it falls
        #                in and its ln(ell) offset from that interval's
        #                left node: both grids are uniform in ln(ell) with
        #                shared endpoints, so this is pure grid geometry,
        #                computed once - no search of any kind at refill
        # (C lines 6666-6724)
        # free(lxc), free(qidx), free(qdel), free(tabc), free(cspl): nothing in Python
        if _C_gk_tomo_limber_lxc is not None:
            _C_gk_tomo_limber_lxc = None
        if _C_gk_tomo_limber_qidx is not None:
            _C_gk_tomo_limber_qidx = None
        if _C_gk_tomo_limber_qdel is not None:
            _C_gk_tomo_limber_qdel = None
        if _C_gk_tomo_limber_tabc is not None:
            _C_gk_tomo_limber_tabc = None
        if _C_gk_tomo_limber_cspl is not None:
            _C_gk_tomo_limber_cspl = None
        nc = int(structs.Ntable.N_ell[structs.NODES_COARSE])
        _C_gk_tomo_limber_ncoarse = nc if (nc > 3 and nc < nell) else 0
        ncoarse = _C_gk_tomo_limber_ncoarse
        if ncoarse > 0:
            _C_gk_tomo_limber_dlnc = (lim[1] - lim[0]) / (float(ncoarse) - 1.0)
            dlnc = _C_gk_tomo_limber_dlnc
            _C_gk_tomo_limber_lxc = basics.malloc1d(ncoarse)
            lxc = _C_gk_tomo_limber_lxc
            for i in range(ncoarse):
                lxc[i] = math.exp(lim[0] + i*dlnc)
            _C_gk_tomo_limber_qidx = np.empty(nell, dtype=np.int32)  # malloc(sizeof(int) * nell)
            qidx = _C_gk_tomo_limber_qidx
            _C_gk_tomo_limber_qdel = basics.malloc1d(nell)
            qdel = _C_gk_tomo_limber_qdel
            for i in range(nell):
                # Where does fine node i sit on the coarse grid? Both grids
                # run over the same [lim[0], lim[1]] in ln(ell), so the map
                # is pure arithmetic:
                #
                #   fine node i -> ln(ell) = lim[0] + i*lim[2]
                #               -> r = i*lim[2]/dlnc   (coarse spacings in)
                #               -> j = (int) r         (interval's left node)
                #               -> qdel = (r - j)*dlnc (offset inside it)
                #
                # The spline evaluates on interval [j, j+1], so the largest
                # legal j is ncoarse-2, the left node of the last interval.
                #
                # Why the clamp: at the shared top endpoint, i*lim[2] and
                # (ncoarse-1)*dlnc are two floating-point roundings of the
                # same length lim[1] - lim[0]. r can therefore land one ulp
                # above ncoarse-1 and truncate to j = ncoarse-1 - one past
                # the last interval. The clamp moves that node back onto the
                # last interval, where it evaluates at (at most one ulp
                # past) the interval's right endpoint.
                r = float(i) * lim[2] / dlnc
                j = int(r)
                if j > ncoarse - 2:
                    j = ncoarse - 2
                qidx[i] = j
                qdel[i] = (r - j) * dlnc  # offset from node j, in ln(ell)
            _C_gk_tomo_limber_tabc = basics.malloc2d(structs.redshift.clustering_nbin, ncoarse)
            _C_gk_tomo_limber_cspl = basics.malloc2d(structs.redshift.clustering_nbin, ncoarse)
    table = _C_gk_tomo_limber_table
    nell = _C_gk_tomo_limber_nell
    lx = _C_gk_tomo_limber_lx
    ncoarse = _C_gk_tomo_limber_ncoarse
    dlnc = _C_gk_tomo_limber_dlnc
    lxc = _C_gk_tomo_limber_lxc
    qidx = _C_gk_tomo_limber_qidx
    qdel = _C_gk_tomo_limber_qdel
    tabc = _C_gk_tomo_limber_tabc
    cspl = _C_gk_tomo_limber_cspl

    # The physics tier: the table's values (C lines 6726-6815).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_clustering) or
            basics.fdiff2(cache[2], structs.redshift.random_clustering) or
            basics.fdiff2(cache[3], structs.Ntable.random) or
            basics.fdiff2(cache[4], structs.nuisance.random_galaxy_bias) or
            # redshift.random_shear: with magnification bias on, amax_lens
            # (redshift_spline.c) ends the lens range at the source z_min,
            # so a new source n(z) alone moves these integrals
            basics.fdiff2(cache[5], structs.redshift.random_shear)):
        if ncoarse > 0:
            # ---------------------------------------------------------------
            # The internal coarse grid: general strategy.
            #
            # The real-space projection (w_gk_tomo, via the shared gk_
            # struct and C_gk_tomo_limber_fill) reads this table at every
            # integer ell up to Ntable.LMAX inside its Legendre
            # sums. At that call rate only the optimized, vectorized linear
            # read is affordable: a cubic-spline lookup per ell would
            # dominate the whole evaluation.
            #
            # A linear read, however, is only accurate on a dense table -
            # and each dense-table node costs one exact Limber
            # quadrature, which is the expensive part.
            #
            # The coarse grid splits the difference: a cubic spline carries
            # far more accuracy per node than a linear segment, so the
            # expensive quadratures run on few nodes and a cheap cubic
            # upsampling fills the dense table:
            #
            #   exact Limber quadrature on ncoarse nodes
            #     -> spline_coeffs_uniform: one tridiagonal solve per row
            #     -> Horner evaluation at the precomputed fine offsets
            #     -> the unchanged dense table
            #     -> the same fast linear reads by every consumer
            #
            # This is safe because the cross-spectrum's BAO features are
            # mild; C_gg - the auto-spectrum, where the wiggles are
            # strongest - keeps the exact grid (see its header).
            # (C lines 6737-6766)
            # ---------------------------------------------------------------
            C_gk_tomo_limber_nointerp_ells(lxc, ncoarse, structs.redshift.clustering_nbin, tabc)

            # The spline coefficients (C lines 6768-6773).
            hc = dlnc
            inv_hc = 1.0/dlnc
            # OpenMP: parallel for over nz, schedule(static) (C line 6770)
            for nz in range(structs.redshift.clustering_nbin):
                basics.spline_coeffs_uniform(tabc[nz], ncoarse, hc, cspl[nz])
            # Upsampling. On interval [x_j, x_j + h] the house spline
            # (spline_coeffs_uniform) is the cubic
            #
            #   S(x_j + dx) = y_j + b dx + c_j dx^2 + d dx^3
            #
            # where c is the coefficient array the tridiagonal solve above
            # produced: the spline's second derivative / 2, with natural
            # boundaries c_0 = c_{n-1} = 0.
            #
            # The other two coefficients follow from two conditions:
            #
            #   S'' runs linearly from 2 c_j to 2 c_{j+1}
            #     -> d = (c_{j+1} - c_j) / (3 h)
            #
            #   S(x_{j+1}) = y_{j+1}, interpolate the right node
            #     -> b = (y_{j+1} - y_j)/h - h (c_{j+1} + 2 c_j)/3
            #
            # The polynomial is evaluated in Horner form; qidx/qdel hold
            # each fine node's precomputed interval j and offset dx.
            # (C lines 6774-6805)
            # OpenMP: parallel for collapse(2) over (nz, i), schedule(static) (C line 6793)
            for nz in range(structs.redshift.clustering_nbin):
                for i in range(nell):
                    y = tabc[nz]
                    cc = cspl[nz]
                    j = int(qidx[i])
                    b = ((y[j + 1] - y[j])*inv_hc
                         - hc*(cc[j + 1] + 2.0*cc[j])/3.0)
                    d = (cc[j + 1] - cc[j])/(3.0*hc)
                    table[nz][i] = y[j] + qdel[i]*(b + qdel[i]*(cc[j] + qdel[i]*d))
        else:
            # The exact table (C lines 6806-6808).
            C_gk_tomo_limber_nointerp_ells(lx, nell, structs.redshift.clustering_nbin, table)
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_clustering
        cache[2] = structs.redshift.random_clustering
        cache[3] = structs.Ntable.random
        cache[4] = structs.nuisance.random_galaxy_bias
        cache[5] = structs.redshift.random_shear

    # The checks and the read (C lines 6817-6833).
    if ni < 0 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("error in selecting bin number ni = %d", ni)
        raise SystemExit(1)
    lnl = math.log(l)
    if lnl < lim[0]:
        log.log_warn("l = %e < lmin = %e. Extrapolation adopted", l, math.exp(lim[0]))
    if lnl > lim[1]:
        log.log_warn("l = %e > lmax = %e. Extrapolation adopted", l, math.exp(lim[1]))
    q = ni
    if q < 0 or q > structs.redshift.clustering_nbin - 1:
        log.log_fatal("internal logic error in selecting bin number")
        raise SystemExit(1)
    return basics.interpol1d(table[q], nell, lim[0], lim[1], lim[2], lnl)


# ---------------------------------------------------------------------------
# Fast batch interpolation of the galaxy x CMB-lensing C_l table at
# integer multipoles. Called by w_gk_tomo to fill ~100k ell values for the
# Hankel transform C_l -> w_gk(theta): the vectorized fill is faster than
# per-ell lookups, and GCC cannot auto-vectorize the indirect (gather)
# table access, so limber_fill_interp provides the explicit AVX2 path
# (i32gather_pd, 4 ells per iteration).
#
# Requires C_gk_tomo_limber to have been called first to populate gk_.tab.
# The output carries no CMB beam or pixel window (w_gk_tomo applies it).
# (C lines 6836-6857)
# ---------------------------------------------------------------------------
def C_gk_tomo_limber_fill(nz: int, lmin: int, lmax: int, ln_ell: np.ndarray, out: np.ndarray) -> None:
    """Read the gk_ table at every integer l in [lmin, lmax) by linear interpolation in ln l.

    Translates: cosmolike/cosmo2D.c#C_gk_tomo_limber_fill (3ab49b0)

    nz: lens bin index (0..clustering_nbin-1); lmin: first multipole to fill (inclusive); lmax: last multipole to fill
    (exclusive); ln_ell: precomputed log(l) array, indexed by l; out: output C_l array, indexed by l.
    Returns nothing; the interpolated C_l are written into out at indices lmin..lmax-1.
    """
    # (C lines 6862-6865)
    tab = [gk_.tab[nz]]  # const double* tab[1]
    dst = [out]          # double* dst[1]
    limber_fill_interp(1, tab, dst, lmin, lmax, ln_ell,
                       gk_.lim[0], 1.0/gk_.lim[2], gk_.nell)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# KS = CMB LENSING x SHEAR (C lines 6868-6879)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# CMB-lensing x shear integrand core.
# Pure arithmetic on preloaded scalars - no branches, no table lookups -
# so GCC can vectorize the calling loop with #pragma omp simd.
#
# The IA contribution is the linear alignment term only (C1 of the
# source bin) under every IA model: the TATT one-loop terms, which
# C_gs_tomo_limber_work includes for the galaxy density leg, are not
# implemented for the CMB convergence leg.
#
# Computes: (WK1 - WS1) * WKC * PK
# (C lines 6881-6904)
# ---------------------------------------------------------------------------
def int_for_C_ks_tomo_limber_core(PK: float, WK1: float, WKC: float, WS1: float) -> float:
    """The CMB lensing x shear integrand at one node, (WK1 - WS1)*WKC*PK, NLA alignments only.

    Translates: cosmolike/cosmo2D.c#int_for_C_ks_tomo_limber_core (3ab49b0)

    PK: P_delta(k, a), the nonlinear matter power spectrum; WK1: W_kappa(a, fK, ni), the lensing convergence kernel of
    the source bin; WKC: W_k(a, fK), the CMB lensing convergence kernel; WS1: W_source(a, ni, h/h0) * IA_A1(a, D, ni),
    the IA-weighted source distribution.
    Returns the integrand value at one quadrature node (no dchida/fK^2 amplitude and no quadrature weight - the caller
    applies both).
    """
    # inline necessary for vectorization
    # Question (see the page, question 2): NLA under every IA model, TATT terms not implemented for ks.
    # (C line 6912)
    return (WK1 - WS1)*WKC*PK


# ---------------------------------------------------------------------------
# Single-ell CMB-lensing x shear C_l: a point diagnostic on the batch
# engine.
#
# Runs one C_ks_tomo_limber_nointerp_ells call at a single multipole and
# reads one entry, so it pays the whole-tomography batch cost per call
# (every source bin is computed even though one number is returned). Never
# loop this over (l, ns): call C_ks_tomo_limber_nointerp_ells once and
# index the result instead.
#
# Kept in the API as the exact per-multipole entry point of the probe (the
# C_ss_tomo_limber_nointerp pattern): notebooks evaluate single points
# here, and a per-integer-multipole Limber value is what a non-Limber
# pipeline consumes.
# (C lines 6915-6937)
# ---------------------------------------------------------------------------
def C_ks_tomo_limber_nointerp(l: float, ns: int) -> float:
    """One C_l^ks at one multipole, computing every source bin (slow: use the batch version).

    Translates: cosmolike/cosmo2D.c#C_ks_tomo_limber_nointerp (3ab49b0)

    l: multipole moment; ns: source redshift bin index (0..redshift.shear_nbin-1).
    Returns C_l^ks of source bin ns with the full Limber model (nonlinear P_delta; the NLA intrinsic-alignment term
    under every IA model).
    """
    # slow (whole-tomography batch per call) - use the batch version
    # (C lines 6943-6954)
    if ns < 0 or ns > structs.redshift.shear_nbin - 1:
        log.log_fatal("invalid bin input ns = %d", ns)
        raise SystemExit(1)
    NSIZE = structs.redshift.shear_nbin
    tmp = basics.malloc2d(NSIZE, 1)
    ell = l

    C_ks_tomo_limber_nointerp_ells(np.array([ell]), 1, NSIZE, tmp)  # &ell: a one-element array

    res = tmp[ns][0]
    # free(tmp): nothing in Python
    tmp = None
    return res


# ---------------------------------------------------------------------------
# Core workhorse for all CMB-lensing x shear C_l computations (the interp
# table in C_ks_tomo_limber and the low-ell batch in
# C_ks_tomo_limber_nointerp_batch).
#
# Same design as C_ss_tomo_limber_work: precompute all expensive quantities
# (radial weights, IA amplitude, matter power spectrum) on a fixed grid of
# quadrature points, then evaluate the Limber integral for every
# (ell, source bin) combination with SIMD-vectorized inner loops.
#
# Key difference from SS (shared with GS): the integration limits differ
# per source bin (amin_source, amax_source vary with ni), so cosmo_nodes
# are created per source bin (cn_all[shear_nbin]) rather than a single
# global cn.
#
# Memory layout:
#   WC[3][shear_nbin][npts]: radial weights at each bin's quadrature nodes
#     WC[0] = W_kappa           (lensing convergence kernel, source bin)
#     WC[1] = W_source * IA_A1  (IA-weighted source galaxy distribution;
#                                only this product enters the ks integrand,
#                                see int_for_C_ks_tomo_limber_core)
#     WC[2] = W_k               (CMB lensing convergence kernel)
#   KP[shear_nbin][nell][npts]: P_delta(k, a) at k = (l + 1/2)/chi(a)
#
# Ell prefactor: [l*(l+1)/(l+0.5)^2] * [sqrt((l-1)*l*(l+1)*(l+2))/(l+0.5)^2]
#   = product of the convergence (spin-0) and shear (spin-2) field
#     prefactors (1812.05995 eqs 74-79)
#
# Cache invalidation:
# none here - every input arrives precomputed; the
# warm-up prelude initializes the lazily-built statics of the kernel and
# power-spectrum functions single-threaded before the parallel regions.
# (C lines 6957-6999)
# ---------------------------------------------------------------------------
def C_ks_tomo_limber_work(cn_all: list, lx: np.ndarray, nell: int, table: np.ndarray) -> None:
    """The engine of the Limber CMB lensing x shear C_l: precomputes kernels, the NLA amplitude, and P per node, then
    sums the Gauss-Legendre quadrature of every (multipole, source bin).

    Translates: cosmolike/cosmo2D.c#C_ks_tomo_limber_work (3ab49b0)

    cn_all: quadrature nodes per source bin [shear_nbin] with precomputed cosmological quantities (scale factor, chi,
    D, H/H0, dchi/da); lx: array of multipole values, length nell; nell: number of multipole values; table: output
    array [shear_nbin][nell].
    Returns nothing; the result is written into table.
    """
    # (C line 7007)
    halo_IA_unsupported("C_ks_tomo_limber_work")
    # -----------------------------------------------------------------------
    # Warm up all functions that lazily initialize internal static tables.
    # Must be called single-threaded before any parallel region touches them.
    # (C lines 7008-7024)
    # -----------------------------------------------------------------------
    cn = cn_all[0]
    a = cn.data[CN_A][0]
    fK = cn.data[CN_FK][0]
    hoh0 = cn.data[CN_HOVERH0][0]
    gf = cn.data[CN_GROWFAC][0]
    ell = lx[0] + 0.5
    radial_weights.W_kappa(a, fK, 0)
    radial_weights.W_source(a, 0, hoh0)
    IA.IA_A1_Z1(a, gf, 0)
    radial_weights.W_k(a, fK)
    cosmo3D.Pdelta(ell/fK, a)

    # The arrays (C lines 7026-7029).
    npts = cn_all[0].npts

    WC = basics.malloc3d(3, structs.redshift.shear_nbin, npts)
    KP = basics.malloc3d(structs.redshift.shear_nbin, nell, npts)

    # OpenMP: parallel region over the two precompute loops (C line 7031)
    # -----------------------------------------------------------------------
    # Precompute: radial weights and IA amplitude per (bin, quadrature point)
    # (C lines 7033-7048)
    # -----------------------------------------------------------------------
    # OpenMP: for collapse(2) over (b, p), schedule(static) nowait (C line 7036)
    for b in range(structs.redshift.shear_nbin):
        for p in range(npts):
            cn = cn_all[b]
            a = cn.data[CN_A][p]
            fK = cn.data[CN_FK][p]
            hoh0 = cn.data[CN_HOVERH0][p]
            gf = cn.data[CN_GROWFAC][p]
            WC[0][b][p] = radial_weights.W_kappa(a, fK, b)
            WC[1][b][p] = radial_weights.W_source(a, b, hoh0)*IA.IA_A1_Z1(a, gf, b)
            WC[2][b][p] = radial_weights.W_k(a, fK)
    # -----------------------------------------------------------------------
    # Precompute: P(k, a) per (bin, ell, quadrature point). The bin index
    # matters because each bin has its own quadrature nodes.
    # (C lines 7049-7064)
    # -----------------------------------------------------------------------
    # OpenMP: for collapse(3) over (b, i, p), schedule(static) (C line 7053)
    for b in range(structs.redshift.shear_nbin):
        for i in range(nell):
            for p in range(npts):
                cn = cn_all[b]
                a = cn.data[CN_A][p]
                fK = cn.data[CN_FK][p]
                ell = lx[i] + 0.5
                KP[b][i][p] = cosmo3D.Pdelta(ell/fK, a)

    # -----------------------------------------------------------------------
    # Main integration loop.
    # The restrict pointers are hoisted before the p-loop to eliminate
    # gather instructions and enable contiguous AVX2 vector loads.
    # (C lines 7067-7100)
    # -----------------------------------------------------------------------
    # OpenMP: parallel for collapse(2) over (i, b), schedule(static) (C line 7072)
    for i in range(nell):
        for b in range(structs.redshift.shear_nbin):
            fK = cn_all[b].data[CN_FK]
            dchida = cn_all[b].data[CN_DCHIDA]
            wt = cn_all[b].data[CN_WT]
            PK = KP[b][i]
            WK1 = WC[0][b]
            WS1 = WC[1][b]
            WKC = WC[2][b]
            l = lx[i]
            ell = l + 0.5
            ell2 = ell*ell
            ell_pf1 = l*(l + 1.)/ell2
            tmp = (l - 1.)*l*(l + 1.)*(l + 2.)
            ell_pf2 = math.sqrt(tmp)/ell2 if (tmp > 0) else 0.0
            ell_pf = ell_pf1*ell_pf2
            sum = 0.0
            # OpenMP: simd reduction(+:sum) (C line 7090); the sum runs in order here
            for p in range(npts):
                amp = (dchida[p]/(fK[p]*fK[p]))*ell_pf
                sum += int_for_C_ks_tomo_limber_core(PK[p],
                                                     WK1[p],
                                                     WKC[p],
                                                     WS1[p]) * amp * wt[p]
            table[b][i] = sum
    # free(WC); free(KP): nothing in Python (C lines 7101-7102)
    WC = None
    KP = None


# ---------------------------------------------------------------------------
# Batch computation of CMB-lensing x shear C_l at arbitrary multipole
# values. Same design as C_ss_tomo_limber_nointerp_ells: takes an
# arbitrary array of ell values and writes results indexed 0..nell-1.
#
# Cache invalidation:
# the static Gauss-Legendre table w, whose size is selected by
# abs(Ntable.high_def_integration), rebuilds when
# Ntable.random changes; the per-bin cosmo_nodes are rebuilt on every
# call (they depend on the current cosmology).
# (C lines 7105-7125)
# ---------------------------------------------------------------------------
_C_ks_tomo_limber_nointerp_ells_w = None
_C_ks_tomo_limber_nointerp_ells_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)


def C_ks_tomo_limber_nointerp_ells(ells: np.ndarray, nell: int, NSIZE: int, out: np.ndarray) -> None:
    """Limber C_l^ks of every source bin at a list of multipoles.

    Translates: cosmolike/cosmo2D.c#C_ks_tomo_limber_nointerp_ells (3ab49b0)

    ells: array of multipole values, length nell (need not be integers); nell: number of multipole values; NSIZE:
    number of source tomographic bins (= redshift.shear_nbin; the CMB is a single source plane, so one spectrum per
    bin); out: output array [NSIZE][nell], indexed as out[nz][i].
    Returns nothing; the result is written into out.
    """
    global _C_ks_tomo_limber_nointerp_ells_w
    cache = _C_ks_tomo_limber_nointerp_ells_cache

    # The Gauss-Legendre table, rebuilt on Ntable.random (C lines 7133-7147).
    if _C_ks_tomo_limber_nointerp_ells_w is None or basics.fdiff2(cache[0], structs.Ntable.random):
        hdi = abs(structs.Ntable.high_def_integration)
        szint = (64 if 0 == hdi else
                 128 if 1 == hdi else
                 256 if 2 == hdi else
                 512 if 3 == hdi else
                 1024 if 4 == hdi else
                 2048 if 5 == hdi else
                 4096 if 6 == hdi else 8192)
        if _C_ks_tomo_limber_nointerp_ells_w is not None:
            gsl.gsl_integration_glfixed_table_free(_C_ks_tomo_limber_nointerp_ells_w)
        _C_ks_tomo_limber_nointerp_ells_w = basics.malloc_gslint_glfixed(szint)
        cache[0] = structs.Ntable.random
    w = _C_ks_tomo_limber_nointerp_ells_w

    # The checks (C lines 7149-7155).
    if NSIZE != structs.redshift.shear_nbin:
        log.log_fatal("NSIZE = %d != shear_nbin = %d", NSIZE, structs.redshift.shear_nbin)
        raise SystemExit(1)
    if nell <= 0:
        log.log_fatal("nell = %d <= 0", nell)
        raise SystemExit(1)

    # The nodes of each source bin (C lines 7157-7170).
    # Tests to run (see the page, 3): amin_source and amax_source return the same range for every bin, so the node
    # sets are identical copies.
    cn_all = [None] * structs.redshift.shear_nbin  # cosmo_nodes cn_all[redshift.shear_nbin]
    for b in range(structs.redshift.shear_nbin):
        amin = redshift_spline.amin_source(b)
        amax = redshift_spline.amax_source(b)
        if not (amin > 0) or not (amin < 1) or not (amax > 0) or not (amax < 1):
            log.log_fatal("0 < amin/amax < 1 not true")
            raise SystemExit(1)
        cn_all[b] = create_cosmo_nodes(amin, amax, w)
    for q in range(1, structs.redshift.shear_nbin):
        if cn_all[q].npts != cn_all[0].npts:
            log.log_fatal("inconsistent quadrature size")
            raise SystemExit(1)

    # The engine (C line 7172).
    C_ks_tomo_limber_work(cn_all, ells, nell, out)

    # (C lines 7174-7176)
    for b in range(structs.redshift.shear_nbin):
        free_cosmo_nodes(cn_all[b])


# ---------------------------------------------------------------------------
# Batch CMB-lensing x shear Limber C_l at the integer multipoles
# l = lmin..lmax-1, written at their own index: Cl[nz][l]. Thin wrapper
# around C_ks_tomo_limber_nointerp_ells.
#
# Example: w_ks_tomo calls it with lmin = 1 and lmax = limits.LMIN_tab
# for the multipoles below the interpolation table; Cl[nz][0] is left
# untouched. The output carries no CMB beam or pixel window (w_ks_tomo
# applies it).
# (C lines 7179-7197)
# ---------------------------------------------------------------------------
def C_ks_tomo_limber_nointerp_batch(lmin: int, lmax: int, NSIZE: int, Cl: np.ndarray) -> None:
    """Limber C_l^ks at l = lmin..lmax-1, written at index l.

    Translates: cosmolike/cosmo2D.c#C_ks_tomo_limber_nointerp_batch (3ab49b0)

    lmin: first multipole (inclusive); lmax: last multipole (exclusive); NSIZE: number of source tomographic bins
    (= shear_nbin); Cl: output [NSIZE][>= lmax], indexed Cl[nz][l].
    Returns nothing; the result is written into Cl.
    """
    # The integer multipoles (C lines 7205-7215).
    nell = lmax - lmin
    if nell <= 0:
        log.log_fatal("lmax = %d <= lmin = %d", lmax, lmin)
        raise SystemExit(1)
    lx = basics.malloc1d(nell)
    for i in range(nell):
        lx[i] = float(lmin + i)

    tmp = basics.malloc2d(NSIZE, nell)

    # One batch, scattered to index l (C lines 7217-7225).
    C_ks_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp)

    for k in range(NSIZE):
        for i in range(nell):
            Cl[k][lmin + i] = tmp[k][i]

    # free(tmp); free(lx): nothing in Python
    tmp = None
    lx = None


# ---------------------------------------------------------------------------
# Batch computation of the scale-cut derivative dC_ks/dlnk on a
# (ln k, ell) grid (2011.06469 eq 17).
#
# In the Limber integral each scale factor maps one-to-one onto
# k = (l + 1/2)/chi(a), so dC_ks/dlnk at a given (k, ell) is the per-chi
# C_ks integrand core/fK^2 evaluated at the single node with
# chi(a) = (l + 1/2)/k, times |dchi/dlnk| = chi: the per-node amplitude
# is 1/fK. Equivalently, it is the quadrature's per-a amplitude
# dchida/fK^2 times |da/dlnk| = fK/dchida - the dchida cancels. There is
# no quadrature sum here - every (k, ell, source bin) output is one core
# evaluation.
#
# Same integrand as C_ks_tomo_limber_work: (W_kappa - W_source*IA_A1) *
# W_k * P_delta with the spin-0 x spin-2 ell prefactor pf1*pf2
# (1812.05995 eqs 74-79). The ks cross keeps the NLA term under every IA
# model, so there is no EE/BB split and no TATT kernel table - one
# component per source bin. Unlike ss, the source support differs per
# bin (amin_source, amax_source vary with b), so the kernels are gated
# per (bin, node): a node whose scale factor falls outside bin b's
# support keeps that bin's kernels zero, and its output is exactly 0.
#
# With normalize = 0 the output is dC_ks/dlnk itself - what the
# real-space dlnw_ks machinery needs, since it Legendre-sums dC over ell
# before normalizing by w_ks(theta). With normalize = 1 the function
# also computes C_ks(ell, bin) - the same per-bin Gauss-Legendre
# quadrature as C_ks_tomo_limber_work - and writes dlnC_ks/dlnk = dC/C:
# one thread team computes the C_ks rows and then fills the dC rows,
# dividing each one right after filling it, while it is still cache-hot.
#
# Cache invalidation:
# none - no static state; every call recomputes
# from its arguments after its own single-threaded warm-up.
# (C lines 7228-7273)
# ---------------------------------------------------------------------------
def dC_ks_dlnk_tomo_limber_work(lnkx: np.ndarray, nlnk: int, lx: np.ndarray, nell: int, NSIZE: int,
                                normalize: int, table: np.ndarray) -> None:
    """The scale-cut response dC_l^ks/dln k (or dln C/dln k with normalize = 1) on a (ln k, l) grid, one Limber node
    per (k, l).

    Translates: cosmolike/cosmo2D.c#dC_ks_dlnk_tomo_limber_work (3ab49b0)

    lnkx: ln k grid values (length nlnk), k in (Mpc/h)^-1; nlnk: number of ln k grid values; lx: multipole values
    (length nell); nell: number of multipole values; NSIZE: number of source tomographic bins (= shear_nbin);
    normalize: 1: write dlnC = dC/C_ks; 0: write dC; table: output [NSIZE][nlnk][nell].
    Returns nothing; the result is written into table.
    """
    # The checks (C lines 7284-7292).
    halo_IA_unsupported("dC_ks_dlnk_tomo_limber_work")
    if NSIZE != structs.redshift.shear_nbin:
        log.log_fatal("NSIZE = %d != shear_nbin = %d", NSIZE, structs.redshift.shear_nbin)
        raise SystemExit(1)
    if nlnk <= 0 or nell <= 0:
        log.log_fatal("nlnk = %d and nell = %d must be positive", nlnk, nell)
        raise SystemExit(1)

    # per-bin source support, plus the union window that gates whether a
    # node is worth computing at all (outside it no bin contributes)
    # (C lines 7294-7308)
    aminb = np.empty(structs.redshift.shear_nbin)  # double aminb[redshift.shear_nbin]
    amaxb = np.empty(structs.redshift.shear_nbin)  # double amaxb[redshift.shear_nbin]
    aminw = 1.0
    amaxw = 0.0
    for b in range(structs.redshift.shear_nbin):
        aminb[b] = redshift_spline.amin_source(b)
        amaxb[b] = redshift_spline.amax_source(b)
        if not (aminb[b] > 0) or not (aminb[b] < 1) or not (amaxb[b] > 0) or not (amaxb[b] < 1):
            log.log_fatal("0 < amin/amax < 1 not true")
            raise SystemExit(1)
        aminw = min(aminw, aminb[b])
        amaxw = max(amaxw, amaxb[b])

    # -----------------------------------------------------------------------
    # Warm up all functions that lazily initialize internal static tables.
    # Must be called single-threaded before any parallel region touches them.
    # (C lines 7310-7328)
    # -----------------------------------------------------------------------
    a = 0.5*(aminw + amaxw)  # inside the source support
    chidchi = cosmo3D.chi_all(a)
    fK = chidchi.chi
    hoh0 = cosmo3D.hoverh0v2(a, chidchi.dchida)
    gf = cosmo3D.growfac(a)
    ell = lx[0] + 0.5
    cosmo3D.a_chi(fK)
    cosmo3D.f_K(fK)
    radial_weights.W_kappa(a, fK, 0)
    radial_weights.W_source(a, 0, hoh0)
    IA.IA_A1_Z1(a, gf, 0)
    radial_weights.W_k(a, fK)
    cosmo3D.Pdelta(ell/fK, a)

    # -----------------------------------------------------------------------
    # Allocate precomputed arrays (one entry per node p = f*nell + i)
    # (C lines 7330-7338)
    # -----------------------------------------------------------------------
    npts = nlnk*nell

    AMP = basics.malloc1d(npts)
    PKn = basics.malloc1d(npts)
    WC = basics.malloc3d(3, structs.redshift.shear_nbin, npts)
    basics.zero3d(WC, 3, structs.redshift.shear_nbin, npts)

    # -----------------------------------------------------------------------
    # Quadrature-side precompute (only when normalizing): C_ks needs its own
    # Gauss-Legendre node set along the line of sight, because the C_ell sum
    # runs over quadrature nodes, not (k, ell) grid nodes. Same machinery
    # and layouts as C_ks_tomo_limber_work: per-bin cosmo_nodes (the
    # integration limits differ per source bin), radial weights per
    # (source bin, node) in WCq, P_delta per (bin, ell, node) in KPq
    # (there k = (l + 1/2)/chi varies with ell at fixed node, so KPq keeps
    # the ell dimension the grid-side PKn does not need)
    # (C lines 7340-7406)
    # -----------------------------------------------------------------------
    w = None
    cn_all = [None] * structs.redshift.shear_nbin  # cosmo_nodes cn_all[redshift.shear_nbin]
    cnpts = 0
    WCq = None
    KPq = None
    CKS = None
    if 1 == normalize:
        hdi = abs(structs.Ntable.high_def_integration)
        szint = (64 if 0 == hdi else
                 128 if 1 == hdi else
                 256 if 2 == hdi else
                 512 if 3 == hdi else
                 1024 if 4 == hdi else
                 2048 if 5 == hdi else
                 4096 if 6 == hdi else 8192)
        w = basics.malloc_gslint_glfixed(szint)
        # Tests to run (see the page, 3): the per-bin node sets are identical copies when the source ranges agree.
        for b in range(structs.redshift.shear_nbin):
            cn_all[b] = create_cosmo_nodes(aminb[b], amaxb[b], w)
        for q in range(1, structs.redshift.shear_nbin):
            if cn_all[q].npts != cn_all[0].npts:
                log.log_fatal("inconsistent quadrature size")
                raise SystemExit(1)
        cnpts = cn_all[0].npts
        WCq = basics.malloc3d(3, structs.redshift.shear_nbin, cnpts)
        KPq = basics.malloc3d(structs.redshift.shear_nbin, nell, cnpts)
        CKS = basics.malloc2d(NSIZE, nell)
        # OpenMP: parallel region over the two loops below (C line 7378)
        # OpenMP: for collapse(2) over (b, p), schedule(static) nowait (C line 7380)
        for b in range(structs.redshift.shear_nbin):
            for p in range(cnpts):
                cn = cn_all[b]
                a = cn.data[CN_A][p]
                fK = cn.data[CN_FK][p]
                hoh0 = cn.data[CN_HOVERH0][p]
                gf = cn.data[CN_GROWFAC][p]
                WCq[0][b][p] = radial_weights.W_kappa(a, fK, b)
                WCq[1][b][p] = radial_weights.W_source(a, b, hoh0)*IA.IA_A1_Z1(a, gf, b)
                WCq[2][b][p] = radial_weights.W_k(a, fK)
        # OpenMP: for collapse(3) over (b, i, p), schedule(static) (C line 7393)
        for b in range(structs.redshift.shear_nbin):
            for i in range(nell):
                for p in range(cnpts):
                    cn = cn_all[b]
                    a = cn.data[CN_A][p]
                    fK = cn.data[CN_FK][p]
                    ell = lx[i] + 0.5
                    KPq[b][i][p] = cosmo3D.Pdelta(ell/fK, a)

    # -----------------------------------------------------------------------
    # Precompute per node: the dlnk amplitude, P_delta, and the radial
    # weights per source bin (WC, same layout as C_ks_tomo_limber_work;
    # each node has a single k, so P_delta needs no separate ell dimension
    # here). WC entries stay zero for the bins whose source support does
    # not contain the node's scale factor.
    # (C lines 7408-7450)
    # -----------------------------------------------------------------------
    # OpenMP: parallel for collapse(2) over (f, i), schedule(static) (C line 7415)
    for f in range(nlnk):
        for i in range(nell):
            p = f*nell + i
            l = lx[i]
            ell = l + 0.5
            # the (k, ell) pair selects one Limber node: chi(a) = ell/k, with k
            # converted from h/Mpc to the code's units of H0/c (times
            # cosmology.coverH0 = c/H0 in Mpc/h)
            a = cosmo3D.a_chi(cosmo3D.f_K(ell/(math.exp(lnkx[f])*structs.cosmology.coverH0)))
            if not (a > aminw and a < amaxw):
                AMP[p] = 0.0
                PKn[p] = 0.0
                continue
            chidchi = cosmo3D.chi_all(a)
            growfac_a = cosmo3D.growfac(a)
            hoverh0 = cosmo3D.hoverh0v2(a, chidchi.dchida)
            fK = chidchi.chi
            k = ell/fK
            ell2 = ell*ell
            ell_pf1 = l*(l + 1.)/ell2
            tmp = (l - 1.)*l*(l + 1.)*(l + 2.)
            ell_pf2 = math.sqrt(tmp)/ell2 if (tmp > 0) else 0.0
            AMP[p] = (ell_pf1*ell_pf2)/fK
            for b in range(structs.redshift.shear_nbin):
                if not (a > aminb[b] and a < amaxb[b]):
                    continue  # outside bin b's source support: kernels stay 0
                WC[0][b][p] = radial_weights.W_kappa(a, fK, b)
                WC[1][b][p] = radial_weights.W_source(a, b, hoverh0)*IA.IA_A1_Z1(a, growfac_a, b)
                WC[2][b][p] = radial_weights.W_k(a, fK)
            PKn[p] = cosmo3D.Pdelta(k, a)

    # -----------------------------------------------------------------------
    # Main fill loop.
    #
    # Where the derivative differs from C_ks: in C_ks_tomo_limber_work each
    # output is a quadrature sum over the line of sight,
    #
    #   C_ks(l) = sum_p core(p) * (dchida[p]/fK[p]^2) * ell_prefactor * wt[p],
    #
    # because every scale factor contributes to one C_ell. Here each output
    # is one core evaluation with no reduction,
    #
    #   dC_ks/dlnk(k, l) = core(p(k, l)) * ell_prefactor / fK,
    #
    # because at fixed ell the Limber relation k = (l + 1/2)/chi picks a
    # single node p(k, l), and changing variables from a to ln k multiplies
    # the per-a integrand core * (dchida/fK^2) by |da/dlnk| = fK/dchida:
    # the dchida cancels and one power of 1/fK survives (2011.06469 eq 17).
    # AMP carries that per-node amplitude,
    # with AMP = 0 marking nodes outside every bin's source support and
    # zeroed WC kernels marking the per-bin exclusions. The core function
    # and its inputs (WC, PKn) are exactly the ones the C_ell sum uses:
    # only the amplitude and the absence of the sum differ.
    #
    # When normalizing, one thread team does everything: its first loop
    # computes the C_ks rows (the quadrature sum below, one row per source
    # bin - C_ks does not depend on k, so each row serves every f), and
    # after the loop's implicit barrier the same team fills the dC rows and
    # divides each one to dlnC = dC/C while it is still cache-hot. No
    # intermediate dC table exists and no pass re-reads the output.
    # The restrict pointers are hoisted before the inner loops to eliminate
    # gather instructions and enable contiguous vector loads.
    # (C lines 7452-7485)
    # -----------------------------------------------------------------------
    # OpenMP: parallel region over the two loops below (C line 7484)
    # The C_ks rows (C lines 7486-7516).
    if 1 == normalize:  # C_ks rows first: the division below reads them
        # OpenMP: for collapse(2) over (b, i), schedule(static) (C line 7487)
        for b in range(NSIZE):
            for i in range(nell):
                fKq = cn_all[b].data[CN_FK]
                dchida = cn_all[b].data[CN_DCHIDA]
                wtq = cn_all[b].data[CN_WT]
                PKq = KPq[b][i]
                WK1q = WCq[0][b]
                WS1q = WCq[1][b]
                WKCq = WCq[2][b]
                l = lx[i]
                ell = l + 0.5
                ell2 = ell*ell
                ell_pf1 = l*(l + 1.)/ell2
                tmp = (l - 1.)*l*(l + 1.)*(l + 2.)
                ell_pf2 = math.sqrt(tmp)/ell2 if (tmp > 0) else 0.0
                ell_pf = ell_pf1*ell_pf2
                sum = 0.0
                # OpenMP: simd reduction(+:sum) (C line 7505); the sum runs in order here
                for p in range(cnpts):
                    ampq = (dchida[p]/(fKq[p]*fKq[p]))*ell_pf
                    sum += int_for_C_ks_tomo_limber_core(PKq[p],
                                                         WK1q[p],
                                                         WKCq[p],
                                                         WS1q[p]) * ampq * wtq[p]
                CKS[b][i] = sum
        # implicit barrier: C_ks rows complete before any division below
    # The dC rows, divided by C_ks when normalizing (C lines 7517-7546).
    # OpenMP: for collapse(2) over (b, f), schedule(static) (C line 7517)
    for b in range(NSIZE):
        for f in range(nlnk):
            amp = AMP[f*nell:]     # &AMP[f*nell]
            PK = PKn[f*nell:]      # &PKn[f*nell]
            WK1 = WC[0][b][f*nell:]  # &WC[0][b][f*nell]
            WS1 = WC[1][b][f*nell:]  # &WC[1][b][f*nell]
            WKC = WC[2][b][f*nell:]  # &WC[2][b][f*nell]
            out = table[b][f]
            # OpenMP: simd (C line 7526)
            for i in range(nell):
                out[i] = int_for_C_ks_tomo_limber_core(PK[i],
                                                       WK1[i],
                                                       WKC[i],
                                                       WS1[i]) * amp[i]
            if 1 == normalize:  # dlnC = dC/C, dividing while the row is
                # cache-hot; a near-zero dC passes through and a near-zero C gives
                # 0, so the ratio never blows up where the spectrum vanishes
                cks = CKS[b]
                # OpenMP: simd (C line 7537)
                for i in range(nell):
                    dCKS = out[i]
                    CKSv = cks[i] if (abs(dCKS) > 1e-30) else 1.0
                    out[i] = dCKS/CKSv if (abs(CKSv) > 1e-30) else 0.0
    # end of the parallel region

    # (C lines 7547-7558)
    # free(AMP); free(PKn); free(WC): nothing in Python
    AMP = None
    PKn = None
    WC = None
    if 1 == normalize:
        # free(CKS); free(WCq); free(KPq): nothing in Python
        CKS = None
        WCq = None
        KPq = None
        for b in range(structs.redshift.shear_nbin):
            free_cosmo_nodes(cn_all[b])
        gsl.gsl_integration_glfixed_table_free(w)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Shared state between C_ks_tomo_limber (which builds the interpolation table)
# and C_ks_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
# values for real-space correlation functions).
#
#   tab     - pointer to the cached table[shear_nbin][nell]
#             (owned by C_ks_tomo_limber's static)
#   lim[0]  - log(l_min) of the interpolation grid
#   lim[1]  - log(l_max) of the interpolation grid
#   lim[2]  - uniform spacing in log(l): (lim[1] - lim[0]) / (nell - 1)
#   nell    - number of grid points in the interpolation table
# ---------------------------------------------------------------------------
class ks_struct:
    """The anonymous static struct of ks_ (C line 7577)."""

    def __init__(self) -> None:
        self.tab: np.ndarray | None = None
        self.lim: np.ndarray = np.zeros(3)
        self.nell: int = 0


ks_ = ks_struct()  # = {0}


# ---------------------------------------------------------------------------
# CMB-lensing x shear angular power spectrum C_l with interpolation.
# Builds the (source bin, log ell) table with one
# C_ks_tomo_limber_nointerp_ells call, then caches it for subsequent
# lookups. Returns the interpolated value at the requested l via
# interpol1d.
#
# Why the table is shared through the ks_ static struct: the
# real-space projection (w_ks_tomo) needs C_l at every integer
# multipole up to Ntable.LMAX ~ 1e5, for every tomographic pair,
# inside its Legendre/Hankel sums - millions of table reads per
# likelihood evaluation. Only the vectorized batch reader
# (C_ks_tomo_limber_fill, which runs the interpol1d linear read four
# multipoles at a time through AVX2 gathers) sustains that rate;
# calling this function one multipole at a time would dominate the
# whole evaluation.
#
# The struct is how the table travels between the two functions.
# The builder (this function) and the reader (the _fill) never call
# each other - the real-space projection calls the builder once to
# refresh the table and then the reader, the C_ell paths call only the
# builder - so no argument list connects them. Instead the
# builder publishes the table pointer and the grid geometry (the
# ln(ell) limits, spacing and node count) in the file-scope struct,
# and the reader picks them up there.
#
# When Ntable.N_ell[NODES_COARSE] is active, the exact quadrature instead
# runs on the internal coarse grid and the house cubic spline
# upsamples onto the unchanged N_ell nodes (the strategy block inside
# explains why this wins).
#
# Cache invalidation:
# recomputes when any of these change:
#   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
#   redshift.random_shear, Ntable.random
# Stored values carry no CMB beam or pixel window; w_ks_tomo multiplies
# its own copy by the beam_cmb/w_pixel filter.
# ---------------------------------------------------------------------------

# Static locals of C_ks_tomo_limber (C lines 7631-7642).
_C_ks_tomo_limber_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_C_ks_tomo_limber_table = None
_C_ks_tomo_limber_nell = 0
_C_ks_tomo_limber_lim = np.zeros(3)
_C_ks_tomo_limber_lx = None
_C_ks_tomo_limber_ncoarse = 0   # active internal coarse grid size (0 = off)
_C_ks_tomo_limber_dlnc = 0.     # coarse grid spacing in ln(ell)
_C_ks_tomo_limber_lxc = None    # coarse ell nodes
_C_ks_tomo_limber_qidx = None   # fine node -> coarse interval (uniform
_C_ks_tomo_limber_qdel = None   #   grids: precomputed, no search)
_C_ks_tomo_limber_tabc = None   # coarse C_ell values
_C_ks_tomo_limber_cspl = None   # natural-cubic-spline c coefficients


def C_ks_tomo_limber(l: float, ni: int) -> float:
    """The cached, interpolated C_l^ks of source bin ni, the table rebuilt when its inputs change.

    Translates: cosmolike/cosmo2D.c#C_ks_tomo_limber (3ab49b0)

    Parameters:
      l  - multipole moment (continuous; outside the grid the lookup warns
           and extrapolates)
      ni - source redshift bin (the CMB is a single source plane, so there
           is no second bin index)

    Returns:
      C_l^ks of source bin ni
    """
    global _C_ks_tomo_limber_table, _C_ks_tomo_limber_nell, _C_ks_tomo_limber_lx, _C_ks_tomo_limber_ncoarse
    global _C_ks_tomo_limber_dlnc, _C_ks_tomo_limber_lxc, _C_ks_tomo_limber_qidx, _C_ks_tomo_limber_qdel
    global _C_ks_tomo_limber_tabc, _C_ks_tomo_limber_cspl
    cache = _C_ks_tomo_limber_cache
    lim = _C_ks_tomo_limber_lim

    # The allocation tier, keyed on Ntable.random alone (C lines 7644-7724).
    # `cosmolike/cosmo2D.c`, suspected bug 1: the table is sized by redshift.shear_nbin but rebuilt only when
    # Ntable.random changes.
    if None is _C_ks_tomo_limber_table or basics.fdiff2(cache[4], structs.Ntable.random):
        _C_ks_tomo_limber_nell = int(structs.Ntable.N_ell[structs.NODES_DENSE])
        nell = _C_ks_tomo_limber_nell
        lim[0] = math.log(max(structs.limits.LMIN_tab, 1.0))
        lim[1] = math.log(structs.Ntable.LMAX + 1)
        lim[2] = (lim[1] - lim[0])/(float(structs.Ntable.N_ell[structs.NODES_DENSE]) - 1.0)

        if _C_ks_tomo_limber_table is not None: _C_ks_tomo_limber_table = None  # free(table): nothing in Python
        _C_ks_tomo_limber_table = basics.malloc2d(structs.redshift.shear_nbin,
                                                  int(structs.Ntable.N_ell[structs.NODES_DENSE]))
        table = _C_ks_tomo_limber_table

        # The table published for C_ks_tomo_limber_fill (C lines 7653-7657).
        ks_.tab = table
        ks_.lim[0] = lim[0]
        ks_.lim[1] = lim[1]
        ks_.lim[2] = lim[2]
        ks_.nell = nell

        # The dense ell nodes (C lines 7659-7663).
        if _C_ks_tomo_limber_lx is not None: _C_ks_tomo_limber_lx = None  # free(lx): nothing in Python
        _C_ks_tomo_limber_lx = basics.malloc1d(nell)
        for i in range(nell):
            _C_ks_tomo_limber_lx[i] = math.exp(lim[0] + i*lim[2])

        # Coarse-grid workspace (the strategy is explained where the grid
        # is used, in the refill block below): every allocation lives
        # here, in the Ntable rebuild block; the per-cosmology refill only
        # fills. The pieces are:
        #   lxc        - the ncoarse ell nodes, log-spaced over the same
        #                [lim[0], lim[1]] range as the fine table
        #   tabc, cspl - the coarse C_ell values and their cubic-spline
        #                coefficients, one row per source bin
        #   qidx, qdel - for each fine node, the coarse interval it falls
        #                in and its ln(ell) offset from that interval's
        #                left node: both grids are uniform in ln(ell) with
        #                shared endpoints, so this is pure grid geometry,
        #                computed once - no search of any kind at refill
        # (C lines 7665-7723)
        if _C_ks_tomo_limber_lxc is not None: _C_ks_tomo_limber_lxc = None    # free(lxc); lxc = NULL
        if _C_ks_tomo_limber_qidx is not None: _C_ks_tomo_limber_qidx = None  # free(qidx); qidx = NULL
        if _C_ks_tomo_limber_qdel is not None: _C_ks_tomo_limber_qdel = None  # free(qdel); qdel = NULL
        if _C_ks_tomo_limber_tabc is not None: _C_ks_tomo_limber_tabc = None  # free(tabc); tabc = NULL
        if _C_ks_tomo_limber_cspl is not None: _C_ks_tomo_limber_cspl = None  # free(cspl); cspl = NULL
        nc = int(structs.Ntable.N_ell[structs.NODES_COARSE])
        _C_ks_tomo_limber_ncoarse = nc if (nc > 3 and nc < nell) else 0
        ncoarse = _C_ks_tomo_limber_ncoarse
        if ncoarse > 0:
            _C_ks_tomo_limber_dlnc = (lim[1] - lim[0]) / (float(ncoarse) - 1.0)
            dlnc = _C_ks_tomo_limber_dlnc
            _C_ks_tomo_limber_lxc = basics.malloc1d(ncoarse)
            for i in range(ncoarse):
                _C_ks_tomo_limber_lxc[i] = math.exp(lim[0] + i*dlnc)
            _C_ks_tomo_limber_qidx = np.empty(nell, dtype=np.int32)  # malloc(sizeof(int) * nell)
            _C_ks_tomo_limber_qdel = basics.malloc1d(nell)
            for i in range(nell):
                # Where does fine node i sit on the coarse grid? Both grids
                # run over the same [lim[0], lim[1]] in ln(ell), so the map
                # is pure arithmetic:
                #
                #   fine node i -> ln(ell) = lim[0] + i*lim[2]
                #               -> r = i*lim[2]/dlnc   (coarse spacings in)
                #               -> j = (int) r         (interval's left node)
                #               -> qdel = (r - j)*dlnc (offset inside it)
                #
                # The spline evaluates on interval [j, j+1], so the largest
                # legal j is ncoarse-2, the left node of the last interval.
                #
                # Why the clamp: at the shared top endpoint, i*lim[2] and
                # (ncoarse-1)*dlnc are two floating-point roundings of the
                # same length lim[1] - lim[0]. r can therefore land one ulp
                # above ncoarse-1 and truncate to j = ncoarse-1 - one past
                # the last interval. The clamp moves that node back onto the
                # last interval, where it evaluates at (at most one ulp
                # past) the interval's right endpoint.
                r = float(i) * lim[2] / dlnc
                j = int(r)
                if j > ncoarse - 2:
                    j = ncoarse - 2
                _C_ks_tomo_limber_qidx[i] = j
                _C_ks_tomo_limber_qdel[i] = (r - j) * dlnc  # offset from node j, in ln(ell)
            _C_ks_tomo_limber_tabc = basics.malloc2d(structs.redshift.shear_nbin, ncoarse)
            _C_ks_tomo_limber_cspl = basics.malloc2d(structs.redshift.shear_nbin, ncoarse)

    table = _C_ks_tomo_limber_table
    nell = _C_ks_tomo_limber_nell
    lx = _C_ks_tomo_limber_lx
    ncoarse = _C_ks_tomo_limber_ncoarse
    dlnc = _C_ks_tomo_limber_dlnc
    lxc = _C_ks_tomo_limber_lxc
    qidx = _C_ks_tomo_limber_qidx
    qdel = _C_ks_tomo_limber_qdel
    tabc = _C_ks_tomo_limber_tabc
    cspl = _C_ks_tomo_limber_cspl

    # The refill, on every input's tag (C lines 7726-7731).
    if (basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.nuisance.random_photoz_shear) or
            basics.fdiff2(cache[2], structs.nuisance.random_ia) or
            basics.fdiff2(cache[3], structs.redshift.random_shear) or
            basics.fdiff2(cache[4], structs.Ntable.random)):
        if ncoarse > 0:
            # ---------------------------------------------------------------
            # The internal coarse grid: general strategy.
            #
            # The real-space projection (w_ks_tomo, via the shared ks_
            # struct and C_ks_tomo_limber_fill) reads this table at every
            # integer ell up to Ntable.LMAX inside its Legendre
            # sums. At that call rate only the optimized, vectorized linear
            # read is affordable: a cubic-spline lookup per ell would
            # dominate the whole evaluation.
            #
            # A linear read, however, is only accurate on a dense table -
            # and each dense-table node costs one exact Limber
            # quadrature, which is the expensive part.
            #
            # The coarse grid splits the difference: a cubic spline carries
            # far more accuracy per node than a linear segment, so the
            # expensive quadratures run on few nodes and a cheap cubic
            # upsampling fills the dense table:
            #
            #   exact Limber quadrature on ncoarse nodes
            #     -> spline_coeffs_uniform: one tridiagonal solve per row
            #     -> Horner evaluation at the precomputed fine offsets
            #     -> the unchanged dense table
            #     -> the same fast linear reads by every consumer
            #
            # This is safe because C_ks is smooth in ln(ell) - both
            # fields are lensing kernels, no galaxy density enters; C_gg
            # keeps the exact grid (see its header).
            # (C lines 7733-7762)
            # ---------------------------------------------------------------
            C_ks_tomo_limber_nointerp_ells(lxc, ncoarse, structs.redshift.shear_nbin, tabc)

            hc = dlnc
            inv_hc = 1.0/dlnc
            # OpenMP: parallel for schedule(static) over nz (C line 7766)
            for nz in range(structs.redshift.shear_nbin):
                basics.spline_coeffs_uniform(tabc[nz], ncoarse, hc, cspl[nz])
            # Upsampling. On interval [x_j, x_j + h] the house spline
            # (spline_coeffs_uniform) is the cubic
            #
            #   S(x_j + dx) = y_j + b dx + c_j dx^2 + d dx^3
            #
            # where c is the coefficient array the tridiagonal solve above
            # produced: the spline's second derivative / 2, with natural
            # boundaries c_0 = c_{n-1} = 0.
            #
            # The other two coefficients follow from two conditions:
            #
            #   S'' runs linearly from 2 c_j to 2 c_{j+1}
            #     -> d = (c_{j+1} - c_j) / (3 h)
            #
            #   S(x_{j+1}) = y_{j+1}, interpolate the right node
            #     -> b = (y_{j+1} - y_j)/h - h (c_{j+1} + 2 c_j)/3
            #
            # The polynomial is evaluated in Horner form; qidx/qdel hold
            # each fine node's precomputed interval j and offset dx.
            # (C lines 7770-7800)
            # OpenMP: parallel for collapse(2) schedule(static) over (nz, i) (C line 7789)
            for nz in range(structs.redshift.shear_nbin):
                for i in range(nell):
                    y = tabc[nz]
                    cc = cspl[nz]
                    j = int(qidx[i])
                    b = ((y[j+1] - y[j])*inv_hc
                         - hc*(cc[j+1] + 2.0*cc[j])/3.0)
                    d = (cc[j+1] - cc[j])/(3.0*hc)
                    table[nz, i] = y[j] + qdel[i]*(b + qdel[i]*(cc[j] + qdel[i]*d))
        else:
            # The exact quadrature at every dense node (C lines 7802-7804).
            C_ks_tomo_limber_nointerp_ells(lx, nell, structs.redshift.shear_nbin, table)

        # The tags (C lines 7806-7810).
        cache[0] = structs.cosmology.random
        cache[1] = structs.nuisance.random_photoz_shear
        cache[2] = structs.nuisance.random_ia
        cache[3] = structs.redshift.random_shear
        cache[4] = structs.Ntable.random

    # The bin check, the range warnings, and the read (C lines 7813-7828).
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.log_fatal("error in selecting bin number ni = %d", ni); raise SystemExit(1)
    lnl = math.log(l)
    if lnl < lim[0]:
        log.log_warn("l = %e < lmin = %e. Extrapolation adopted", l, math.exp(lim[0]))
    if lnl > lim[1]:
        log.log_warn("l = %e > lmax = %e. Extrapolation adopted", l, math.exp(lim[1]))
    q = ni
    if q < 0 or q > structs.redshift.shear_nbin - 1:
        log.log_fatal("internal logic error in selecting bin number")
        raise SystemExit(1)
    return basics.interpol1d(table[q], int(structs.Ntable.N_ell[structs.NODES_DENSE]), lim[0], lim[1], lim[2], lnl)


# ---------------------------------------------------------------------------
# Fast batch interpolation of the CMB-lensing x shear C_l table at
# integer multipoles. Called by w_ks_tomo to fill ~100k ell values for the
# Hankel transform C_l -> w_ks(theta): the vectorized fill is faster than
# per-ell lookups, and GCC cannot auto-vectorize the indirect (gather)
# table access, so limber_fill_interp provides the explicit AVX2 path
# (i32gather_pd, 4 ells per iteration).
#
# Requires C_ks_tomo_limber to have been called first to populate ks_.tab.
# The output carries no CMB beam or pixel window (w_ks_tomo applies it).
# ---------------------------------------------------------------------------
def C_ks_tomo_limber_fill(nz: int, lmin: int, lmax: int, ln_ell: np.ndarray, out: np.ndarray) -> None:
    """Fill out[lmin..lmax-1] with the C_l^ks of source bin nz, read from the ks_ table at each integer l.

    Translates: cosmolike/cosmo2D.c#C_ks_tomo_limber_fill (3ab49b0)

    Parameters:
      nz     - source bin index (0..shear_nbin-1)
      lmin   - first multipole to fill (inclusive)
      lmax   - last multipole to fill (exclusive)
      ln_ell - precomputed log(l) array, indexed by l
      out    - output C_l array, indexed by l

    Returns:
      nothing; the interpolated C_l are written into out at indices
      lmin..lmax-1
    """
    # One table, one destination, and the shared read (C lines 7857-7860).
    tab = [ks_.tab[nz]]
    dst = [out]
    limber_fill_interp(1, tab, dst, lmin, lmax, ln_ell,
                       ks_.lim[0], 1.0/ks_.lim[2], ks_.nell)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# KK = CMB LENSING AUTO
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Scalar integrand for C_kk (CMB lensing convergence auto spectrum).
#
# At the Limber wavenumber k = (l + 1/2)/fK:
#
#   integrand(a) = W_k(a, fK)^2 * P_delta(k, a) * (dchi/da / fK^2)
#                  * [l*(l+1)/(l+0.5)^2]^2
#
# with two powers of the spin-0 convergence ell prefactor, one per
# convergence field (1812.05995 eqs 74-79). The CMB is a single source
# plane, so there is no tomographic bin index, and no CMB beam or pixel
# window enters here.
# ---------------------------------------------------------------------------
def int_for_C_kk_limber(a: float, params: np.ndarray) -> float:
    """The Limber integrand of C_l^kk at scale factor a, for GSL.

    Translates: cosmolike/cosmo2D.c#int_for_C_kk_limber (3ab49b0)

    Parameters:
      a      - scale factor (integration variable; must satisfy 0 < a < 1)
      params - double[1]: ar[0] = l, the multipole moment

    Returns:
      the Limber integrand at scale factor a (GSL integrand interface)
    """
    # The range check (C lines 7899-7901).
    if not (a > 0) or not (a < 1):
        log.log_fatal("a>0 and a<1 not true"); raise SystemExit(1)

    # The multipole, the distance, the kernel, and the spectrum (C lines 7903-7913).
    ar = params
    l = ar[0]

    chidchi = cosmo3D.chi_all(a)
    ell = l + 0.5
    fK = chidchi.chi
    k = ell/fK
    WK = radial_weights.W_k(a, fK)
    PK = cosmo3D.Pdelta(k, a)

    ell_prefactor = l*(l + 1.0)/(ell*ell)  # 1812.05995 eqs 74-79

    # The integrand (C line 7915).
    return WK*WK*PK*(chidchi.dchida/(fK*fK))*ell_prefactor*ell_prefactor


# ---------------------------------------------------------------------------
# Single-ell CMB lensing convergence auto C_l via GSL fixed-order
# Gauss-Legendre quadrature of int_for_C_kk_limber over the scale factor
# range [limits.a_min*(1 + 1e-5), 0.99999]: the full line of sight, since
# the CMB is a single source plane with no per-bin integration range.
#
# With init = 1 the integrand is evaluated once at amin instead, warming
# the statics inside the distance, lensing kernel and power spectrum
# functions so later calls can run inside parallel regions (C_kk_limber
# does this before its parallel table fill).
#
# Cache invalidation:
# the static GSL table w, whose size is selected by
# abs(Ntable.high_def_integration), rebuilds when Ntable.random
# changes.
# ---------------------------------------------------------------------------

# Static locals of C_kk_limber_nointerp (C lines 7944-7945).
_C_kk_limber_nointerp_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_C_kk_limber_nointerp_w = None


def C_kk_limber_nointerp(l: float, init: int) -> float:
    """C_l^kk at one multipole by fixed Gauss-Legendre quadrature over the line of sight (or, with init = 1, the
    integrand at amin only, to build the callees' static tables).

    Translates: cosmolike/cosmo2D.c#C_kk_limber_nointerp (3ab49b0)

    Parameters:
      l    - multipole moment
      init - 1 = warm up statics only, 0 = compute

    Returns:
      C_l^kk (integrand value at amin when init = 1); no CMB beam or pixel
      window is applied
    """
    global _C_kk_limber_nointerp_w
    cache = _C_kk_limber_nointerp_cache

    # The Gauss-Legendre rule, rebuilt on Ntable.random (C lines 7947-7961).
    if None is _C_kk_limber_nointerp_w or basics.fdiff2(cache[0], structs.Ntable.random):
        hdi = abs(structs.Ntable.high_def_integration)
        szint = (64 if (0 == hdi) else
                 128 if (1 == hdi) else
                 256 if (2 == hdi) else
                 512 if (3 == hdi) else
                 1024 if (4 == hdi) else
                 2048 if (5 == hdi) else
                 4096 if (6 == hdi) else 8192)
        if _C_kk_limber_nointerp_w is not None:
            gsl.gsl_integration_glfixed_table_free(_C_kk_limber_nointerp_w)
        _C_kk_limber_nointerp_w = basics.malloc_gslint_glfixed(szint)
        cache[0] = structs.Ntable.random
    w = _C_kk_limber_nointerp_w

    ar = np.array([l])
    # Endpoints nudged off the exact limits: the distance/growth tables
    # cover [limits.a_min, 1] and the integrand requires a strictly
    # inside (0, 1) - at a = 1, chi -> 0 and the Limber wavenumber
    # k = (l + 1/2)/chi diverges. The relative 1e-5 and the 0.99999 keep
    # every quadrature node inside both domains.
    # (C lines 7964-7970)
    amin = structs.limits.a_min*(1. + 1.e-5)
    amax = 0.99999

    # The warm-up or the quadrature (C lines 7972-7982).
    res = 0.0
    if init == 1:
        res = int_for_C_kk_limber(amin, ar)
    else:
        F = gsl.gsl_function()
        F.params = ar
        F.function = int_for_C_kk_limber
        res = gsl.gsl_integration_glfixed(F, amin, amax, w)
    return res


# ---------------------------------------------------------------------------
# CMB lensing convergence auto power spectrum C_l^kk with interpolation.
#
# Builds a single log-spaced table (Ntable.N_ell[NODES_DENSE] points covering
# l = LMIN_tab..LMAX) filled per ell by C_kk_limber_nointerp inside an
# OpenMP loop, after one single-threaded init call warms the statics.
# There is no tomography, so the table is one-dimensional.
#
# Cache invalidation:
# the table allocation and grid limits rebuild when
# the table is NULL or Ntable.random changes; the values refill when
# cosmology.random or Ntable.random change.
# ---------------------------------------------------------------------------

# Static locals of C_kk_limber (C lines 8008-8010).
_C_kk_limber_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_C_kk_limber_table = None
_C_kk_limber_lim = np.zeros(3)


def C_kk_limber(l: float) -> float:
    """The cached, interpolated C_l^kk, the table rebuilt when its inputs change.

    Translates: cosmolike/cosmo2D.c#C_kk_limber (3ab49b0)

    Parameters:
      l - multipole moment (continuous; outside the grid the lookup warns
          and extrapolates)

    Returns:
      C_l^kk, interpolated from the cached table via interpol1d; no CMB
      beam or pixel window is applied
    """
    global _C_kk_limber_table
    cache = _C_kk_limber_cache
    lim = _C_kk_limber_lim

    # The allocation tier and the grid limits (C lines 8012-8018).
    if None is _C_kk_limber_table or basics.fdiff2(cache[1], structs.Ntable.random):
        lim[0] = math.log(max(structs.limits.LMIN_tab, 1.0))
        lim[1] = math.log(structs.Ntable.LMAX + 1)
        lim[2] = (lim[1] - lim[0])/(float(structs.Ntable.N_ell[structs.NODES_DENSE]) - 1.0)
        if _C_kk_limber_table is not None: _C_kk_limber_table = None  # free(table): nothing in Python
        _C_kk_limber_table = basics.malloc1d(int(structs.Ntable.N_ell[structs.NODES_DENSE]))
    table = _C_kk_limber_table

    # The refill, after one warm-up call (C lines 8019-8028).
    if basics.fdiff2(cache[0], structs.cosmology.random) or basics.fdiff2(cache[1], structs.Ntable.random):
        _ = C_kk_limber_nointerp(math.exp(lim[0]), 1)  # init static vars
        # OpenMP: parallel for schedule(static) over i (C line 8021)
        for i in range(int(structs.Ntable.N_ell[structs.NODES_DENSE])):
            lx = math.exp(lim[0] + i*lim[2])
            table[i] = C_kk_limber_nointerp(lx, 0)
        cache[0] = structs.cosmology.random
        cache[1] = structs.Ntable.random

    # The range warnings and the read (C lines 8030-8037).
    lnl = math.log(l)
    if lnl < lim[0]:
        log.log_warn("l = %e < lmin = %e. Extrapolation adopted", l, math.exp(lim[0]))
    if lnl > lim[1]:
        log.log_warn("l = %e > lmax = %e. Extrapolation adopted", l, math.exp(lim[1]))
    return basics.interpol1d(table, int(structs.Ntable.N_ell[structs.NODES_DENSE]), lim[0], lim[1], lim[2], lnl)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Non-Limber (Angular Power Spectrum)
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# The non-Limber pipeline (C_cl_tomo for gg, C_gs_tomo for gs):
#
#   radial kernels fx on the log-chi grid
#     -> cfftlog_ells_p1   ell-independent forward FFT of every active
#                          (bin, component) row, done once per call
#     -> cfftlog_ells_p2   ell-dependent inverse transform, blocks of
#                          16 multipoles: Gamma kernel x forward
#                          coefficients -> inverse FFT -> Fy
#     -> assemble          per pair: sum_q F_1 F_2 k^3 P_lin dlnk
#                          gives C^fftlog(P_lin)
#     -> combine           C_l = C^fftlog(P_lin) + C^Limber(P_NL)
#                                - C^Limber(P_lin)  (FKEM split)
#     -> converge          after each block, a bin/pair whose C_l
#                          matches its Limber value within tol freezes;
#                          its remaining multipoles take the
#                          Limber-path values
# ----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# next_fft_size: Round up n to the next "FFT-friendly" number whose only
# prime factors are 2, 3, 5, or 7.
#
# The FFT algorithm works by recursively splitting a size-N transform into
# smaller sub-transforms based on N's prime factorization. FFTW has
# highly optimized, SIMD-vectorized "codelets" for small prime factors
# (2, 3, 5, 7), making these splits very fast.
#
# When N has a large prime factor p, FFTW cannot split it efficiently and
# must fall back to generic algorithms, which are slower.
#
# For example:
#   N = 10240 = 2^11 x 5  -> 11 radix-2 stages + 1 radix-5 stage, all fast
#   N = 10201 = 101 x 101 -> two levels of prime-101 sub-transforms, slow
#
# Padding to a slightly larger FFT-friendly size does not affect the
# convolution result: the extra elements are zeros, and the code reads
# the same output indices regardless of the padded size.
# ---------------------------------------------------------------------------
def next_fft_size(n: int) -> int:
    """The smallest m >= n whose only prime factors are 2, 3, 5, and 7.

    Translates: cosmolike/cosmo2D.c#next_fft_size (3ab49b0)

    Parameters:
      n - minimum acceptable transform size

    Returns:
      the smallest m >= n whose prime factorization contains only 2, 3, 5
      and 7
    """
    # Divide out the small primes; step n until nothing else is left (C lines 8112-8121).
    # (m is positive here, so C's truncating division is Python's //.)
    while True:
        m = n
        while m % 2 == 0: m //= 2
        while m % 3 == 0: m //= 3
        while m % 5 == 0: m //= 5
        while m % 7 == 0: m //= 7
        if m == 1: return n
        n += 1
    return n


# The FFTLog configuration of one radial component (cosmo2D.h,
# cfftlog_config); config is this file's short name for it.
# typedef cfftlog_config config (C line 8126).
config = cfftlog_config


# ---------------------------------------------------------------------------
# Non-Limber projection via FFTLog: Phase 1 (ell-independent forward
# transform). Shared by C_cl_tomo (gg) and C_gs_tomo (gs).
#
# The non-Limber angular power spectra use the FFTLog algorithm
# to evaluate the Hankel-like integral that replaces the Limber approximation
# at low multipoles (l < LMAX_NOLIMBER). The computation is split into two
# phases to avoid redundant work:
#
#   Phase 1 (this function): forward FFT of the radial weight functions.
#     The input functions fx[i][j][q] - galaxy density (j=0), RSD velocity
#     (j=1), and optionally magnification (j=2) - are biased by x^(-nu),
#     zero-padded to an FFT-friendly size N[j][2], and forward-transformed.
#     None of this depends on multipole l, so it is done once.
#
#   Phase 2 (cfftlog_ells_p2): ell-dependent inverse transform.
#     For each multipole l, computes the Gamma-function kernel g_l(z),
#     multiplies it against the forward-transformed data, and inverse-FFTs
#     to obtain the projected functions Fy[i][j][k][q]. This is called
#     repeatedly in blocks of BLOCK ells with early termination when the
#     non-Limber result converges to the Limber result.
#
# The split saves ~30-50% of total FFTLog time because the forward FFT
# (dominated by FFTW + windowing) is O(nbins * SIZE2 * N*logN), while
# the inverse transform is O(nbins * SIZE2 * BLOCK * N*logN) and runs
# many times as ells are processed in blocks.
#
# Memory layout:
#   fx[SIZE1][SIZE2][Nx]:  input radial weight functions on the chi grid
#     fx[i][0] = chi * n(z) * D(a) * (H/H0) * b1(z)    (galaxy density)
#     fx[i][1] = -chi * n(z) * D(a) * (H/H0) * f(a)    (RSD velocity)
#     fx[i][2] = (W_mag / fK / real_coverH0^2) * D(a)   (magnification,
#                optional; real_coverH0 = c/H0 in Mpc)
#     (rows are lens bins in C_cl_tomo; C_gs_tomo appends source rows
#     whose slot 2 carries the lensing + IA kernel instead)
#   toutfwd[SIZE1*SIZE2][Nmax/2+1]: output forward FFT coefficients
#     indexed as toutfwd[i*SIZE2+j] for bin i, component j
#   eta_m[SIZE2][Nmax/2+1]: output Fourier-space frequencies
#     eta_m[j][q] = 2*pi*q / (dlnx * N[j][2])
#
# The c-window - a C^1 smoothed-step taper in Fourier space,
# W(t) = t - sin(2 pi t)/(2 pi), the normalized integral of a raised
# cosine - is applied after the forward FFT to suppress ringing from
# the finite chi range (the formula and its properties are derived at
# the taper table below). The width of the tapered band is controlled
# by cfg[j].c_window_width (typically 0.25).
#
# Cache invalidation:
# the static FFTW forward plans (planf) and the
# c-window tables (W_table, W_kmax) rebuild only when SIZE2 or any
# N[j][2] changes (i.e., when Ntable settings change, not on every
# cosmology evaluation).
# ---------------------------------------------------------------------------

# Static locals of cfftlog_ells_p1 (C lines 8215-8219).
_cfftlog_ells_p1_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.int32)
_cfftlog_ells_p1_cached_N2 = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.int32)
_cfftlog_ells_p1_planf = None
_cfftlog_ells_p1_W_table = None
_cfftlog_ells_p1_W_kmax = None


@accel.njit
def _cfftlog_ells_p1_bias_nb(SIZE1, SIZE2, N, x, fx, nus, act, fb):
    """Numba kernel of cfftlog_ells_p1's first loop, in its operations: fb[i][j] = fx[i][j]/x^nu between N[j][0]
    zeros in front and zeros up to N[j][2], for the active slots.

    Parameters: SIZE1, SIZE2; N [SIZE2][3] (int64); x, fx: as cfftlog_ells_p1's; nus [SIZE2]: cfg[j].nu;
        act [SIZE1][SIZE2] (int64): 1 for an active slot; fb [SIZE1][SIZE2][Nmax], written.
    Returns: nothing.
    """
    for i in range(SIZE1):
        for j in range(SIZE2):
            if act[i, j] == 0:
                continue
            for k in range(0, N[j, 0]):
                fb[i, j, k] = 0.
            for k in range(N[j, 0], N[j, 0] + N[j, 1]):
                q = k - N[j, 0]
                fb[i, j, k] = fx[i, j, q] / math.pow(x[q], nus[j])
            for k in range(N[j, 0] + N[j, 1], N[j, 2]):
                fb[i, j, k] = 0.


def cfftlog_ells_p1(x: np.ndarray, fx: np.ndarray, Nx: int, cfg: list, toutfwd: np.ndarray, eta_m: np.ndarray,
                    N: np.ndarray, Nmax: int, active: np.ndarray | None, SIZE1: int, SIZE2: int) -> None:
    """FFTLog phase 1: bias each active row fx[i][j] by x^-nu, zero-pad it, forward-transform it, and taper the top of
    its spectrum; also the Fourier frequencies eta_m.

    Translates: cosmolike/cosmo2D.c#cfftlog_ells_p1 (3ab49b0)

    Parameters:
      x       - chi grid values, length Nx (log-spaced)
      fx      - input functions fx[SIZE1][SIZE2][Nx]
      Nx      - number of chi grid points
      cfg     - FFTLog config per component (nu, c_window_width, N_pad)
      toutfwd - output forward FFT coefficients [SIZE1*SIZE2][Nmax/2+1]
                (complex128: fftw_complex is double complex here)
      eta_m   - output Fourier frequencies [SIZE2][Nmax/2+1]
      N       - per-component sizes: N[j][0] = N_pad, N[j][1] = Nx,
                N[j][2] = FFT size
      Nmax    - max(N[j][2]) across all components
      active  - per-(row, component) activity mask [SIZE1][SIZE2], or NULL
                (None) for all active: an inactive (i, j) slot skips its forward
                FFT and writes zero coefficients (callers whose slots hold
                identically zero kernels save the transform)
      SIZE1   - number of radial rows (bins)
      SIZE2   - number of radial components per row (2 or 3)

    Returns:
      nothing; toutfwd and eta_m are filled
    """
    global _cfftlog_ells_p1_planf, _cfftlog_ells_p1_W_table, _cfftlog_ells_p1_W_kmax
    cache = _cfftlog_ells_p1_cache
    cached_N2 = _cfftlog_ells_p1_cached_N2

    # Whether the plans and the taper table are stale (C lines 8221-8224).
    rebuild = 1 if (_cfftlog_ells_p1_planf is None or SIZE2 != cache[0]) else 0
    j = 0
    while j < SIZE2 and not rebuild:
        if cached_N2[j] != N[j, 2]: rebuild = 1
        j += 1

    # Bias each active row by x^-nu and zero-pad it into fb: N[j][0]
    # guard zeros, the Nx biased samples, then zeros up to the FFT size.
    # (C lines 8226-8248)
    fb = basics.malloc3d(SIZE1, SIZE2, Nmax)  # biased input func
    # OpenMP: parallel for collapse(2) schedule(static) over (i, j) (C line 8229)
    # On the Numba path the kernel of the loop below, when no row is longer than Nx (the loop's fatal error).
    fill_nb = accel.USE_NUMBA and all(0 <= int(N[j, 1]) <= Nx for j in range(SIZE2))
    if fill_nb:
        if active is None:
            act = np.ones((SIZE1, SIZE2), dtype=np.int64)
        else:
            act = np.array([[1 if active[i][j] else 0 for j in range(SIZE2)] for i in range(SIZE1)], dtype=np.int64)
        _cfftlog_ells_p1_bias_nb(SIZE1, SIZE2, np.asarray(N, dtype=np.int64), np.asarray(x, dtype=np.float64),
                                 np.asarray(fx, dtype=np.float64), np.array([float(cfg[j].nu) for j in range(SIZE2)]),
                                 act, fb)
    for i in range(0 if fill_nb else SIZE1):
        for j in range(SIZE2):
            if active is not None and not active[i][j]:
                continue  # slot skipped: fb never read (the FFT below skips too)
            for k in range(0, int(N[j, 0])):
                fb[i, j, k] = 0.  # padding
            for k in range(int(N[j, 0]), int(N[j, 0]) + int(N[j, 1])):
                q = k - int(N[j, 0])
                if q < 0 or q > Nx-1:
                    log.log_fatal("logical error on the array indexes"); raise SystemExit(1)
                fb[i, j, k] = fx[i, j, q] / math.pow(x[q], cfg[j].nu)
            for k in range(int(N[j, 0]) + int(N[j, 1]), int(N[j, 2])):
                fb[i, j, k] = 0.  # padding

    # FFTW forward plans and the c-window taper table: rebuilt only when
    # SIZE2 or an FFT size changed, never per cosmology.
    # (C lines 8251-8305)
    if rebuild:
        if _cfftlog_ells_p1_planf is not None:
            for j in range(int(cache[0])):
                fftw.fftw_destroy_plan(_cfftlog_ells_p1_planf[j])
            _cfftlog_ells_p1_planf = None  # free(planf): nothing in Python
        _cfftlog_ells_p1_planf = [None] * SIZE2  # malloc(sizeof(fftw_plan) * SIZE2)
        for j in range(SIZE2):
            _cfftlog_ells_p1_planf[j] = fftw.fftw_plan_dft_r2c_1d(int(N[j, 2]),
                                                                  fb[0, j],
                                                                  toutfwd[0*SIZE2+j],
                                                                  fftw.FFTW_ESTIMATE)
            cached_N2[j] = N[j, 2]
        cache[0] = SIZE2

        if _cfftlog_ells_p1_W_table is not None:
            _cfftlog_ells_p1_W_table = None  # free(W_table): nothing in Python
        _cfftlog_ells_p1_W_table = basics.malloc2d(SIZE2, Nmax//2 + 1)
        if _cfftlog_ells_p1_W_kmax is not None:
            _cfftlog_ells_p1_W_kmax = None  # free(W_kmax): nothing in Python
        _cfftlog_ells_p1_W_kmax = np.empty(SIZE2, dtype=np.int32)  # malloc(sizeof(int) * SIZE2)

        # The taper table. With t = k/kmax in [0, 1],
        #
        #   W(t) = t - sin(2 pi t)/(2 pi)
        #
        # is the normalized integral of the raised cosine 1 - cos(2 pi t):
        # W(0) = 0, W(1) = 1, and W'(0) = W'(1) = 0, so the taper joins
        # both ends with continuous slope (C^1) and adds no ringing of its
        # own. It is applied below from the Nyquist entry downward over
        # the top c_window_width fraction of the stored spectrum, running
        # from W = 1 (interior untouched) to W = 0 at Nyquist.
        # (C lines 8279-8304)
        inv_2pi = 1.0 / (2.0 * math.pi)
        for j in range(SIZE2):
            cww = cfg[j].c_window_width
            if not (cww > 0) or not (cww < 1):
                log.log_fatal("improper window width"); raise SystemExit(1)
            halfN = int(N[j, 2]) // 2
            kmax = int(halfN * cww)
            if kmax <= 0:
                log.log_fatal("kmax <= 0 in c-window"); raise SystemExit(1)
            _cfftlog_ells_p1_W_kmax[j] = kmax
            for k in range(0, kmax + 1):
                _cfftlog_ells_p1_W_table[j, k] = float(k) / kmax - math.sin(2.0 * math.pi * k / kmax) * inv_2pi

    planf = _cfftlog_ells_p1_planf
    W_table = _cfftlog_ells_p1_W_table
    W_kmax = _cfftlog_ells_p1_W_kmax

    # The forward transforms and the taper (C lines 8307-8330).
    # OpenMP: parallel for collapse(2) schedule(static) over (i, j) (C line 8307)
    # Not in the C: on the Numba path each component's active rows in one batched transform
    # (fftw.fftw_execute_dft_r2c_rows, each row's values those of fftw_execute_dft_r2c on it), then the taper on the
    # batch as one array operation, element by element the loop's; inactive slots zero-filled as below.
    for j in range(SIZE2 if accel.USE_NUMBA else 0):
        halfN = int(N[j, 2])//2
        kmax = int(W_kmax[j])
        rows = [i for i in range(SIZE1) if active is None or active[i][j]]
        idle = [i*SIZE2 + j for i in range(SIZE1) if not (active is None or active[i][j])]
        if idle:
            toutfwd[idle, :Nmax//2+1] = 0.0
        if rows:
            out = np.empty((len(rows), halfN + 1), dtype=np.complex128)
            fftw.fftw_execute_dft_r2c_rows(planf[j], fb[rows, j], out)
            out[:, halfN-kmax:halfN+1] *= np.asarray(W_table[j])[kmax::-1]
            toutfwd[[i*SIZE2 + j for i in rows], :halfN+1] = out
    for i in range(0 if accel.USE_NUMBA else SIZE1):
        for j in range(SIZE2):
            if active is not None and not active[i][j]:  # zero coefficients, no FFT
                for q in range(0, Nmax//2+1):
                    toutfwd[i*SIZE2+j, q] = 0.0
                continue
            fftw.fftw_execute_dft_r2c(planf[j], fb[i, j], toutfwd[i*SIZE2+j])
            # Apply the c-window taper: entry halfN - k is scaled by W[k],
            # so the highest |m| modes - the ones carrying the finite-range
            # ringing - are suppressed down to zero at Nyquist, while the
            # low-|m| modes, which hold the smooth physical kernel, pass
            # untouched. The r2c layout stores only m = 0..N/2 of the real
            # input, so this top-of-spectrum sweep is the whole taper.
            halfN = int(N[j, 2])//2
            kmax = int(W_kmax[j])
            W = W_table[j]
            for k in range(0, kmax+1):  # window for right-side
                toutfwd[i*SIZE2+j, halfN-k] *= W[k]

    # Fourier-space frequencies of the log grid, per component:
    # eta_m[j][q] = 2 pi q / (dlnx * N[j][2]).
    # (C lines 8332-8340)
    dlnx = math.log(x[1]/x[0])
    for j in range(SIZE2):
        scale = (2.0*math.pi/(dlnx * int(N[j, 2])))
        if accel.USE_NUMBA:  # the loop below as one array operation, element by element the same
            eta_m[j, :int(N[j, 2])//2+1] = scale * np.arange(int(N[j, 2])//2+1)
            continue
        for q in range(0, int(N[j, 2])//2+1):
            eta_m[j, q] = scale * q

    # free((void*) fb): nothing in Python (C line 8342)
    fb = None


# ---------------------------------------------------------------------------
# Non-Limber projection via FFTLog: Phase 2 (ell-dependent inverse
# transform). Shared by C_cl_tomo (gg) and C_gs_tomo (gs).
#
# Processes a block of multipoles l = ks..ke-1, computing the projected
# radial functions Fy[i][j][k][q] and wavenumber grid y[i][k][q] for each
# radial row i, radial component j, multipole k, and chi-node q.
#
# Called from C_cl_tomo_core and C_gs_tomo_core in a loop over runs of
# at most BLOCK = 16 multipoles, with early termination when the
# non-Limber result converges to the Limber result (rows whose spectra
# have all converged are skipped via the converged array).
#
# Algorithmic steps for each block:
#
#   1. Wavenumber grid: y[i][k][q] = (k+1) / x[Nx-1-q]
#      The output wavenumber at each chi-node, reversed relative to x.
#
#   2. Gamma-function kernel gl[j][k][q]:
#      The Bessel-function transform kernel in Fourier space, computed via
#      the Lanczos approximation to ln(Gamma). Depends on cfg[j].derivative:
#        case 0: gl = exp(z*ln2) * Gamma((k+z)/2) / Gamma((3+k-z)/2)
#        case 1: gl = -(z-1) * exp((z-1)*ln2) * Gamma((k+z-1)/2) / Gamma((4+k-z)/2)
#        case 2: gl = (z-1)(z-2) * exp((z-2)*ln2) * Gamma((k+z-2)/2) / Gamma((5+k-z)/2)
#      where z = nu + i*eta_m[j][q] is the complex biasing parameter.
#
#      Optimization: only the first two ells (ks, ks+1) are computed from
#      the full Lanczos formula. Subsequent ells use the Gamma recurrence
#      relation Gamma(a+1) = a*Gamma(a), which gives:
#        gl[k+2] = gl[k] * (k + z - d) / (k + 3 - z + d)
#      with d = cfg[j].derivative (the case blocks below spell out each).
#      This reduces O(BLOCK * N/2) Lanczos evaluations to O(2 * N/2)
#      plus O(BLOCK * N/2) complex multiplies - a major speedup since
#      each lnGamma costs 8 complex divisions and 2 clog (plus a csin and
#      a clog on the reflection branch), and each gl two lnGamma and a
#      cexp.
#
#   3. Inverse FFT: for each (bin i, component j, multipole k):
#      - Multiply forward FFT coefficients (from p1) by the phase shift
#        exp(-i * eta_m[q] * ln(base_j * y[i][k][0])) and by gl[j][k][q]
#      - Conjugate the result
#      - Inverse FFT via FFTW (c2r) using per-thread buffers
#      - Extract the unpadded region and normalize:
#        Fy[i][j][k][q] = outbcw[N_pad + q] * sqrt(pi) / (4*N * y^nu)
#
#      Phase rotation optimization: instead of computing
#      cos/sin per q, uses a rotating phasor (complex multiply per step)
#      with periodic exact recomputation every 1024 steps to prevent drift.
#
#      SIMD optimization for Fy normalization: the y^(-nu) factor is
#      rewritten using y = (k+1)/x[Nx-1-q], precomputing x^nu once in
#      x_pow_nu[j][q]. The inner loop then uses AVX2 vector multiply
#      instead of per-element pow().
#
# Thread safety: each OpenMP thread uses its own outfwd[id] and outbcw[id]
# buffers with fftw_execute_dft_c2r (new-array interface), avoiding races
# on shared FFTW arrays.
#
# Cache invalidation:
# the static FFTW inverse plans (planb), the gl
# kernel array, the per-thread outfwd/outbcw buffers and base_j rebuild
# when NTHREADS, Nmax or SIZE2 change, when any N[j][2] changes, or when
# the block size ke - ks exceeds the cached one - not on every cosmology
# evaluation (the base_j values themselves are recomputed every call:
# x depends on the cosmology through chi_min/chi_max).
# ---------------------------------------------------------------------------

# Static locals of cfftlog_ells_p2 (C lines 8455-8461).
_cfftlog_ells_p2_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.int32)
_cfftlog_ells_p2_cached_N2 = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.int32)  # track N[j][2] for FFTW plan
#                                                                                  validity
_cfftlog_ells_p2_outfwd = None
_cfftlog_ells_p2_outbcw = None
_cfftlog_ells_p2_gl = None
_cfftlog_ells_p2_planb = None
_cfftlog_ells_p2_base_j = None
# Lanczos approximation to lnGamma, the standard g = 7, n = 9
# coefficient set: with t = a + 6.5, i.e. t = (a-1) + g + 1/2,
#
#   lnGamma(a) = ln sqrt(2 pi) + (a - 1/2)*ln(t) - t
#                + ln[ pfac[0] + sum_{w=1..8} pfac[w]/((a-1) + w) ]
#
# accurate to ~1e-15 for Re(a) >= 1/2; arguments left of that strip
# go through the reflection formula instead (see the branch pair in
# the cases below).
# (C lines 8462-8479)
_cfftlog_ells_p2_pfac = np.array([0.99999999999980993227684700473478,
                                  676.520368121885098567009190444019,
                                  -1259.13921672240287047156078755283,
                                  771.3234287776530788486528258894,
                                  -176.61502916214059906584551354,
                                  12.507343278686904814458936853,
                                  -0.13857109526572011689554707,
                                  9.984369578019570859563e-6,
                                  1.50563273514931155834e-7])


def cfftlog_ells_p2(x: np.ndarray, Nx: int, cfg: list, LMAX: int, y: np.ndarray, Fy: np.ndarray, toutfwd: np.ndarray,
                    eta_m: np.ndarray, N: np.ndarray, Nmax: int, ks: int, ke: int, converged: np.ndarray,
                    active: np.ndarray | None, SIZE1: int, SIZE2: int) -> None:
    """FFTLog phase 2 for the multipoles ks..ke-1: the wavenumber grid y and the projected functions Fy, by the
    Gamma-function kernel times the forward coefficients of phase 1, inverse-transformed.

    Translates: cosmolike/cosmo2D.c#cfftlog_ells_p2 (3ab49b0)

    Parameters:
      x         - chi grid values, length Nx (log-spaced, as passed to p1)
      Nx        - number of chi grid points
      cfg       - FFTLog config per component (nu, derivative, N_pad)
      LMAX      - highest multipole the y/Fy arrays hold (clips ke)
      y         - output wavenumber grid y[SIZE1][LMAX][Nx]
      Fy        - output projected functions Fy[SIZE1][SIZE2][LMAX][Nx]
      toutfwd   - forward FFT coefficients from p1 [SIZE1*SIZE2][Nmax/2+1]
                  (complex128: fftw_complex is double complex here)
      eta_m     - Fourier frequencies from p1 [SIZE2][Nmax/2+1]
      N         - per-component sizes: N[j][0] = N_pad, N[j][1] = Nx,
                  N[j][2] = FFT size
      Nmax      - max(N[j][2]) across all components
      ks        - first multipole in this block (inclusive)
      ke        - last multipole in this block (exclusive)
      converged - per-row skip flags [SIZE1]: row i is skipped when
                  converged[i] = 1
      active    - per-(row, component) activity mask [SIZE1][SIZE2], or
                  NULL (None) for all active: an inactive (i, j) slot skips its
                  inverse FFTs and zero-fills Fy[i][j] for the block
      SIZE1     - number of radial rows (bins)
      SIZE2     - number of radial components per row (2 or 3)

    Returns:
      nothing; y and Fy are filled for the block's multipoles
    """
    global _cfftlog_ells_p2_outfwd, _cfftlog_ells_p2_outbcw, _cfftlog_ells_p2_gl, _cfftlog_ells_p2_planb
    global _cfftlog_ells_p2_base_j
    cache = _cfftlog_ells_p2_cache
    cached_N2 = _cfftlog_ells_p2_cached_N2
    pfac = _cfftlog_ells_p2_pfac

    # The sizes check (C lines 8481-8483).
    if SIZE1 < 1 or SIZE2 < 1:
        log.log_fatal("SIZE1 and SIZE2 must be >= 1"); raise SystemExit(1)

    # The block, the thread count, and the constants (C lines 8485-8497).
    kmax = ke if (ke < LMAX) else LMAX
    BLOCK = ke - ks
    NTHREADS = omp.omp_get_max_threads()  # #ifdef _OPENMP (the build's -fopenmp defines it); else 1
    sqrtpi = math.sqrt(math.pi)
    ln2 = math.log(2.)
    x0 = x[0]
    dlnx = math.log(x[1]/x[0])
    clogpi = cmath.log(math.pi)
    ln2pio2 = 0.5*math.log(2*math.pi)

    # Whether the buffers and plans are stale (C lines 8499-8506).
    rebuild = 1 if (_cfftlog_ells_p2_outfwd is None or
                    NTHREADS != cache[0] or
                    Nmax != cache[1] or
                    BLOCK > cache[2] or
                    SIZE2 != cache[3]) else 0
    j = 0
    while j < SIZE2 and not rebuild:
        if cached_N2[j] != N[j, 2]: rebuild = 1
        j += 1

    # The kernel array, the per-thread buffers, the inverse plans, and base_j (C lines 8508-8541).
    if rebuild:
        if _cfftlog_ells_p2_gl is not None: _cfftlog_ells_p2_gl = None  # free(gl): nothing in Python
        _cfftlog_ells_p2_gl = basics.malloc3d_complex(SIZE2, BLOCK, Nmax//2+1)

        if _cfftlog_ells_p2_outfwd is not None: _cfftlog_ells_p2_outfwd = None  # free(outfwd): nothing in Python
        # fftw_complex is double complex here: the complex view of the (n, m, 2) block.
        _cfftlog_ells_p2_outfwd = basics.malloc2d_fftwc(NTHREADS, Nmax//2+1).view(np.complex128)[:, :, 0]

        if _cfftlog_ells_p2_outbcw is not None: _cfftlog_ells_p2_outbcw = None  # free(outbcw): nothing in Python
        _cfftlog_ells_p2_outbcw = basics.malloc2d(NTHREADS, Nmax)

        if _cfftlog_ells_p2_planb is not None:
            for j in range(int(cache[3])): fftw.fftw_destroy_plan(_cfftlog_ells_p2_planb[j])
            _cfftlog_ells_p2_planb = None  # free(planb): nothing in Python
        _cfftlog_ells_p2_planb = [None] * SIZE2  # malloc(sizeof(fftw_plan)*SIZE2)
        for j in range(SIZE2):
            _cfftlog_ells_p2_planb[j] = fftw.fftw_plan_dft_c2r_1d(int(N[j, 2]),
                                                                  _cfftlog_ells_p2_outfwd[0],
                                                                  _cfftlog_ells_p2_outbcw[0],
                                                                  fftw.FFTW_ESTIMATE)

        if _cfftlog_ells_p2_base_j is not None: _cfftlog_ells_p2_base_j = None  # free(base_j): nothing in Python
        _cfftlog_ells_p2_base_j = np.empty(SIZE2)  # malloc(sizeof(double) * SIZE2)

        cache[0] = NTHREADS
        cache[1] = Nmax
        cache[2] = BLOCK
        cache[3] = SIZE2
        for j in range(SIZE2):
            cached_N2[j] = N[j, 2]

    gl = _cfftlog_ells_p2_gl
    outfwd = _cfftlog_ells_p2_outfwd
    outbcw = _cfftlog_ells_p2_outbcw
    planb = _cfftlog_ells_p2_planb
    base_j = _cfftlog_ells_p2_base_j

    # base_j = the log-grid origin shifted down by the two N_pad guard
    # bands: x0 * exp(-2 * N_pad * dlnx). It enters only through the
    # phase exp(-i * eta_m * ln(base_j * y0)) applied to the forward
    # coefficients below, which rotates the circular convolution so the
    # physical (unpadded) window of the output lands at indices
    # N_pad..N_pad+Nx-1, where Fy is read. Recomputed every call: x
    # depends on the cosmology through chi_min/chi_max.
    # (C lines 8543-8552)
    for j in range(SIZE2):
        base_j[j] = x0 / math.exp(2 * int(N[j, 0]) * dlnx)  # x depends on cosmo (chi_min/max)

    # Output wavenumber grid, log-spaced like x but reversed relative to
    # it: y[i][k][q] = (k+1)/x[Nx-1-q], so q runs from
    # (k+1)/x_max up to (k+1)/x_min. The FFTLog convolution naturally
    # produces the transform on this reciprocal grid; (k+1) rescales it
    # per multipole.
    # (C lines 8554-8566)
    # OpenMP: parallel for collapse(2) schedule(static) over (i, q) (C line 8559)
    if accel.USE_NUMBA:  # the Numba kernel of the loop below (accel.py)
        _cfftlog_ells_p2_y_nb(SIZE1, Nx, ks, kmax, x, y)
    else:
        for i in range(SIZE1):
            for q in range(Nx):  # q < Nx
                for k in range(ks, kmax):
                    y[i, k, q] = (k + 1.) / x[Nx - 1 - q]

    # ---------------------------------------------------------------------------
    # Gamma function recurrence Gamma(a+1) = a*Gamma(a)
    #   For case 0:
    #     gl[k] = exp(z*ln2) * Gamma((k+z)/2) / Gamma((3+k-z)/2)
    #     When k -> k+2, both arguments shift by 1:
    #     Gamma((k+2+z)/2) = Gamma((k+z)/2 + 1) = (k+z)/2 * Gamma((k+z)/2)
    #     Gamma((5+k-z)/2) = Gamma((3+k-z)/2 + 1) = (3+k-z)/2 * Gamma((3+k-z)/2)
    #   So:
    #     gl[k+2] / gl[k] = ((k+z)/2) / ((3+k-z)/2) = (k+z) / (k+3-z)
    # (C lines 8568-8765)
    nq = np.array([int(N[j, 2])//2 + 1 for j in range(SIZE2)], dtype=np.int64)
    deriv = np.array([cfg[j].derivative for j in range(SIZE2)], dtype=np.int64)
    nus = np.array([cfg[j].nu for j in range(SIZE2)])
    gl_done = False
    if accel.USE_NUMBA and np.all((deriv >= 0) & (deriv <= 2)):
        # gl depends on the block and the configuration only (not on the cosmology): the kernel's table is kept
        # and copied back at the next call with the same inputs (not in the C, which computes it at every call).
        gl_key = _cfftlog_ells_p2_gl_key(SIZE2, BLOCK, Nmax, ks, ke, nq, deriv, nus, eta_m)
        gl_kept = _CFFTLOG_ELLS_P2_GL_KEPT.get(gl_key)
        if gl_kept is not None:
            gl[:SIZE2, :BLOCK, :Nmax//2+1] = gl_kept
            gl_done = True
        elif _cfftlog_ells_p2_gl_nb(SIZE2, ks, ke, nq, deriv, nus, eta_m, pfac, clogpi, ln2pio2, ln2, gl):
            if len(_CFFTLOG_ELLS_P2_GL_KEPT) >= _CFFTLOG_ELLS_P2_GL_KEPT_MAX:
                _CFFTLOG_ELLS_P2_GL_KEPT.clear()
            _CFFTLOG_ELLS_P2_GL_KEPT[gl_key] = np.array(gl[:SIZE2, :BLOCK, :Nmax//2+1])
            gl_done = True
    if gl_done:
        pass  # gl filled by the Numba kernel of the loop below (accel.py); a non-finite argument leaves it to the loop
    else:
        for j in range(SIZE2):
            nu = cfg[j].nu
            if cfg[j].derivative == 0:
                # Case 0: the kernel of j_l (C lines 8581-8646).
                ks2 = (ks + 2) if (ks + 2 < ke) else ke

                # OpenMP: parallel for collapse(2) schedule(static) over (k, q) (C line 8585)
                for k in range(ks, ks2):
                    for q in range(0, int(N[j, 2])//2+1):
                        z = nu + 1j*eta_m[j, q]
                        # part1 = lnGamma((k+z)/2)
                        a = 0.5*(k + z)
                        # Re(a) < 1/2: reflection Gamma(a)*Gamma(1-a) =
                        # pi/sin(pi a) in log form,
                        #   lnGamma(a) = ln(pi) - ln(sin(pi a)) - lnGamma(1-a),
                        # with lnGamma(1-a) from the direct Lanczos expression
                        # below at argument 1-a (so (a-1) -> -a, t = -a + 7.5).
                        if a.real < 0.5:
                            tmp = complex(pfac[0])
                            for w in range(1, 9): tmp += pfac[w] / ((-a) + w)
                            t = (-a) + 7.5
                            part1 = clogpi - cmath.log(basics.csin_sincos(math.pi*a)) - \
                                (ln2pio2 + ((-a) + 0.5)*cmath.log(t) - t + cmath.log(tmp))
                        # Re(a) >= 1/2: direct Lanczos,
                        #   lnGamma(a) = ln sqrt(2 pi) + (a-1/2)*ln(t) - t
                        #                + ln(series), t = (a-1) + 7.5
                        # (the coefficient set is documented at pfac above; the
                        # same two branches repeat for every part1/part2 pair in
                        # the cases below).
                        else:
                            tmp = complex(pfac[0])
                            for w in range(1, 9): tmp += pfac[w] / ((a-1) + w)
                            t = (a-1) + 7.5
                            part1 = ln2pio2 + ((a-1) + 0.5)*cmath.log(t) - t + cmath.log(tmp)
                        # part2 = lnGamma((3+k-z)/2), same branches
                        a = 0.5*(3 + k - z)
                        if a.real < 0.5:
                            tmp = complex(pfac[0])
                            for w in range(1, 9): tmp += pfac[w] / ((-a) + w)
                            t = (-a) + 7.5
                            part2 = clogpi - cmath.log(basics.csin_sincos(math.pi*a)) - \
                                (ln2pio2 + ((-a) + 0.5)*cmath.log(t) - t + cmath.log(tmp))
                        else:
                            tmp = complex(pfac[0])
                            for w in range(1, 9): tmp += pfac[w] / ((a-1) + w)
                            t = (a-1) + 7.5
                            part2 = ln2pio2 + ((a-1) + 0.5)*cmath.log(t) - t + cmath.log(tmp)
                        gl[j, k-ks, q] = basics.cexp_sincos(z*ln2 + part1 - part2)
                # OpenMP: parallel for schedule(static) over q (C line 8638)
                for q in range(0, int(N[j, 2])//2+1):
                    z = nu + 1j*eta_m[j, q]
                    for k in range(ks+2, ke):
                        gl[j, k-ks, q] = gl[j, k-ks-2, q] * (k-2+z) / (k + 1 - z)
            elif cfg[j].derivative == 1:
                # Case 1: the kernel of j_l' (C lines 8647-8702).
                ks2 = (ks + 2) if (ks + 2 < ke) else ke
                # OpenMP: parallel for collapse(2) schedule(static) over (k, q) (C line 8650)
                for k in range(ks, ks2):
                    for q in range(0, int(N[j, 2])//2+1):
                        z = nu + 1j*eta_m[j, q]
                        a = 0.5*(k + z - 1.)
                        if a.real < 0.5:
                            tmp = complex(pfac[0])
                            for w in range(1, 9): tmp += pfac[w] / ((-a) + w)
                            t = (-a) + 7.5
                            part1 = clogpi - cmath.log(basics.csin_sincos(math.pi*a)) - \
                                (ln2pio2 + ((-a) + 0.5)*cmath.log(t) - t + cmath.log(tmp))
                        else:
                            tmp = complex(pfac[0])
                            for w in range(1, 9): tmp += pfac[w] / ((a-1) + w)
                            t = (a-1) + 7.5
                            part1 = ln2pio2 + ((a-1) + 0.5)*cmath.log(t) - t + cmath.log(tmp)
                        a = 0.5*(4 + k - z)
                        if a.real < 0.5:
                            tmp = complex(pfac[0])
                            for w in range(1, 9): tmp += pfac[w] / ((-a) + w)
                            t = (-a) + 7.5
                            part2 = clogpi - cmath.log(basics.csin_sincos(math.pi*a)) - \
                                (ln2pio2 + ((-a) + 0.5)*cmath.log(t) - t + cmath.log(tmp))
                        else:
                            tmp = complex(pfac[0])
                            for w in range(1, 9): tmp += pfac[w] / ((a-1) + w)
                            t = (a-1) + 7.5
                            part2 = ln2pio2 + ((a-1) + 0.5)*cmath.log(t) - t + cmath.log(tmp)
                        gl[j, k-ks, q] = -(z-1)*basics.cexp_sincos((z-1)*ln2 + part1 - part2)
                # the case-0 kernel with z -> z-1, so the same
                # Gamma(a+1) = a*Gamma(a) step gives
                # gl[k]/gl[k-2] = (k-3+z)/(k+2-z)
                # OpenMP: parallel for schedule(static) over q (C line 8694)
                for q in range(0, int(N[j, 2])//2+1):
                    for k in range(ks + 2, ke):
                        z = nu + 1j*eta_m[j, q]
                        gl[j, k-ks, q] = gl[j, k-ks-2, q] * (k - 3 + z) / (k + 2 - z)
            elif cfg[j].derivative == 2:
                # Case 2: the kernel of j_l'' (C lines 8703-8758).
                ks2 = (ks + 2) if (ks + 2 < ke) else ke
                # OpenMP: parallel for collapse(2) schedule(static) over (k, q) (C line 8706)
                for k in range(ks, ks2):
                    for q in range(0, int(N[j, 2])//2+1):
                        z = nu + 1j*eta_m[j, q]
                        a = 0.5*(k + z - 2)
                        if a.real < 0.5:
                            tmp = complex(pfac[0])
                            for w in range(1, 9): tmp += pfac[w] / ((-a) + w)
                            t = (-a) + 7.5
                            part1 = clogpi - cmath.log(basics.csin_sincos(math.pi*a)) - \
                                (ln2pio2 + ((-a) + 0.5)*cmath.log(t) - t + cmath.log(tmp))
                        else:
                            tmp = complex(pfac[0])
                            for w in range(1, 9): tmp += pfac[w] / ((a-1) + w)
                            t = (a-1) + 7.5
                            part1 = ln2pio2 + ((a-1) + 0.5)*cmath.log(t) - t + cmath.log(tmp)
                        a = 0.5*(5 + k - z)
                        if a.real < 0.5:
                            tmp = complex(pfac[0])
                            for w in range(1, 9): tmp += pfac[w] / ((-a) + w)
                            t = (-a) + 7.5
                            part2 = clogpi - cmath.log(basics.csin_sincos(math.pi*a)) - \
                                (ln2pio2 + ((-a) + 0.5)*cmath.log(t) - t + cmath.log(tmp))
                        else:
                            tmp = complex(pfac[0])
                            for w in range(1, 9): tmp += pfac[w] / ((a-1) + w)
                            t = (a-1) + 7.5
                            part2 = ln2pio2 + ((a-1) + 0.5)*cmath.log(t) - t + cmath.log(tmp)
                        gl[j, k-ks, q] = (z-1)*(z-2)*basics.cexp_sincos((z-2)*ln2+part1-part2)
                # the case-0 kernel with z -> z-2, so the same
                # Gamma(a+1) = a*Gamma(a) step gives
                # gl[k]/gl[k-2] = (k-4+z)/(k+3-z)
                # OpenMP: parallel for schedule(static) over q (C line 8750)
                for q in range(0, int(N[j, 2])//2+1):
                    for k in range(ks + 2, ke):
                        z = nu + 1j*eta_m[j, q]
                        gl[j, k-ks, q] = gl[j, k-ks-2, q] * (k - 4 + z) / (k + 3 - z)
            else:
                # default (C lines 8759-8763)
                log.log_fatal("unsupported derivative = %d", cfg[j].derivative)
                raise SystemExit(1)

    # Per-component table of x^nu on the reversed grid, precomputed so
    # the SIMD normalization below multiplies instead of calling pow()
    # per element (y^-nu = x^nu / (k+1)^nu on this grid).
    # (C lines 8766-8776)
    x_pow_nu = basics.malloc2d(SIZE2, Nx)
    # OpenMP: parallel for collapse(2) schedule(static) over (j, q) (C line 8770)
    if accel.USE_NUMBA:  # the Numba kernel of the loop below (accel.py)
        _cfftlog_ells_p2_xpow_nb(SIZE2, Nx, np.asarray(x, dtype=np.float64), nus, x_pow_nu)
    else:
        for j in range(SIZE2):
            for q in range(Nx):
                xr = x[Nx - 1 - q]
                x_pow_nu[j, q] = xr if (cfg[j].nu == 1.0) else math.pow(xr, cfg[j].nu)

    if accel.USE_NUMBA:  # the Numba kernels of the loop below (accel.py), the inverse FFTs as there
        _cfftlog_ells_p2_rows(Nx, cfg, y, Fy, toutfwd, eta_m, N, ks, kmax, converged, active, SIZE1, SIZE2, gl, outfwd,
                              outbcw, planb, base_j, x_pow_nu, sqrtpi)
        x_pow_nu = None
        return

    # The inverse transforms per row, component, and multipole (C lines 8778-8884).
    for i in range(SIZE1):
        if converged[i]: continue
        # OpenMP: parallel for collapse(2) schedule(static) over (j, k) (C line 8780)
        for j in range(SIZE2):
            for k in range(ks, kmax):
                if active is not None and not active[i][j]:  # zero kernel: no inverse FFT
                    for q in range(Nx):
                        Fy[i, j, k, q] = 0.0
                    continue
                id = omp.omp_get_thread_num()  # #ifdef _OPENMP; else 0
                lnbase = math.log(base_j[j] * y[i, k, 0])
                # Exploit the fact that the phase eta_m[j][q] is linear in q
                delta_phase = -eta_m[j, 1] * lnbase
                step_re = 0.0  # declared without a value in C; written by cosmo_sincos
                step_im = 0.0
                step_im, step_re = basics.cosmo_sincos(delta_phase, step_im, step_re)
                phasor_re = 1.0  # Phasor starts at exp(i * 0) = 1 + 0i.
                phasor_im = 0.0  # Phasor starts at exp(i * 0) = 1 + 0i.
                for q in range(0, (int(N[j, 2])//2+1)):
                    val = toutfwd[i*SIZE2+j, q]
                    if q > 0 and (q % 1024) == 0:
                        # recompute the phasor exactly every 1024 steps, bounding the
                        # rounding drift of the repeated complex multiply; at the
                        # default grid sizes N/2 + 1 < 1024, so only boosted grids
                        # reach this branch
                        exact_phase = -eta_m[j, q] * lnbase
                        phasor_im, phasor_re = basics.cosmo_sincos(exact_phase, phasor_im, phasor_re)
                    val *= phasor_re + 1j * phasor_im
                    # Rotate phasor by one step: phasor *= step.
                    new_re = phasor_re*step_re - phasor_im*step_im
                    new_im = phasor_re*step_im + phasor_im*step_re
                    phasor_re = new_re
                    phasor_im = new_im
                    val *= gl[j, k-ks, q]
                    outfwd[id, q] = np.conj(val)

                # FFTW's new-array execute interface: The plan was created with
                # outfwd[0]/outbcw[0], but each OpenMP thread executes it on its
                # own buffers outfwd[id]/outbcw[id]. Do not replace this with
                # fftw_execute(planb[j]), which would use the plan's original arrays.
                fftw.fftw_execute_dft_c2r(planb[j], outfwd[id], outbcw[id])

                # Normalization sqrt(pi)/4: the Mellin transform of the
                # spherical Bessel kernel is
                #
                #   integral_0^inf t^(z-1) j_l(t) dt
                #     = (sqrt(pi)/4) * 2^z * Gamma((l+z)/2) / Gamma((l+3-z)/2)
                #
                # (check l = 0, z = 1: integral j_0 = pi/2 = (sqrt(pi)/4)*2*
                # Gamma(1/2)). The 2^z * Gamma/Gamma part is carried by gl
                # above; the constant sqrt(pi)/4 is applied here. The
                # 1/N[j][2] normalizes FFTW's unnormalized c2r, and y^-nu
                # undoes the x^nu bias applied in p1. The output is read at
                # offset N[j][0], past the front guard band (see base_j).
                # Using the fact that y[i][k][q] = (k + 1.) / x[Nx -1 -q];
                # (C lines 8827-8841)
                prefactor = \
                    sqrtpi / (4.0 * int(N[j, 2]) * math.pow(float(k + 1), cfg[j].nu))

                Fy_ijk = Fy[i, j, k]
                ob = outbcw[id][int(N[j, 0]):]
                xnu = x_pow_nu[j]

                # scalar:
                #   for (int q = 0; q < Nx; q++) {
                #     Fy_ijk[q] = ob[q] * prefactor * xnu[q];
                #   }
                # ob[q] is the unnormalized inverse transform at chi node q (past
                # the front guard band) and xnu[q] = x[Nx-1-q]^nu, so
                # prefactor*xnu[q] = sqrt(pi)/(4 N[j][2]) y^-nu. The vector loop
                # takes nodes q..q+3 per pass (lane m holds node q + m) and
                # multiplies in the scalar order, (ob*prefactor)*xnu, so every
                # lane equals the scalar result bitwise; the scalar tail finishes
                # the last Nx % 4 nodes.
                #
                # prefactor in all four lanes (set1 copies one scalar into every
                # lane)
                # (C lines 8843-8881)
                vpre = simde.simde_mm256_set1_pd(prefactor)  # [pf | pf | pf | pf]

                q = 0
                while q <= Nx - 4:
                    # ob[q..q+3]: the transform at chi nodes q..q+3 (loadu reads
                    # four consecutive doubles; no vector-aligned address needed)
                    vob = simde.simde_mm256_loadu_pd(ob[q:])  # ob[q..q+3]
                    # xnu[q..q+3]: x^nu at the same four chi nodes
                    vxnu = simde.simde_mm256_loadu_pd(xnu[q:])  # xnu[q..q+3]
                    # first multiply, lane m = ob[q+m]*prefactor:
                    #   vtmp = [ ob[q]*pf | ob[q+1]*pf | ob[q+2]*pf | ob[q+3]*pf ]
                    vtmp = simde.simde_mm256_mul_pd(vob, vpre)
                    # second multiply, lane m = (ob[q+m]*prefactor)*xnu[q+m]:
                    #   vres = [ vtmp[0]*xnu[q] | ... | vtmp[3]*xnu[q+3] ]
                    vres = simde.simde_mm256_mul_pd(vtmp, vxnu)
                    # Store 4 results back to Fy_ijk[q..q+3]
                    simde.simde_mm256_storeu_pd(Fy_ijk[q:], vres)
                    q += 4
                while q < Nx:  # Scalar tail
                    Fy_ijk[q] = ob[q] * prefactor * xnu[q]
                    q += 1

    # free((void*) x_pow_nu): nothing in Python (C line 8885)
    x_pow_nu = None
    return


@accel.njit
def _cfftlog_ells_p2_xpow_nb(SIZE2, Nx, x, nus, x_pow_nu):
    """Numba kernel of cfftlog_ells_p2's table x_pow_nu[j][q] = x[Nx-1-q]^nu_j (x itself where nu_j = 1)."""
    for j in range(SIZE2):
        for q in range(Nx):
            xr = x[Nx - 1 - q]
            x_pow_nu[j, q] = xr if (nus[j] == 1.0) else math.pow(xr, nus[j])


_CFFTLOG_ELLS_P2_GL_KEPT: dict = {}  # The Gamma-function tables kept between calls, by every input their kernel reads.
# Emptied when it holds this many tables (a run uses one per block of multipoles and engine).
_CFFTLOG_ELLS_P2_GL_KEPT_MAX = 256


def _cfftlog_ells_p2_gl_key(SIZE2, BLOCK, Nmax, ks, ke, nq, deriv, nus, eta_m) -> tuple:
    """The key of a kept gl: the sizes, the block, and the bytes of nq, the derivatives, nu, and the frequencies
    eta_m[j][:nq[j]] (all that the kernel reads)."""
    return (SIZE2, BLOCK, Nmax, ks, ke, nq.tobytes(), deriv.tobytes(), nus.tobytes(),
            tuple(np.ascontiguousarray(eta_m[j][:nq[j]], dtype=np.float64).tobytes() for j in range(SIZE2)))


@accel.njit
def _cfftlog_ells_p2_y_nb(SIZE1, Nx, ks, kmax, x, y):
    """Numba kernel of cfftlog_ells_p2's loop that fills y[i][k][q] = (k + 1)/x[Nx-1-q]: the first row by the loop's
    division, the samples innermost, and the other rows as copies of it (the value does not depend on the row).

    Parameters: SIZE1, Nx, ks, kmax: as there; x [Nx]; y [SIZE1][LMAX][>=Nx], written for k = ks..kmax-1.
    Returns: nothing.
    """
    if SIZE1 <= 0:
        return
    for k in range(ks, kmax):
        kk = k + 1.
        for q in range(Nx):
            y[0, k, q] = kk / x[Nx - 1 - q]
    for i in range(1, SIZE1):
        for k in range(ks, kmax):
            for q in range(Nx):
                y[i, k, q] = y[0, k, q]


@accel.njit_inline
def _cfftlog_lngamma_part_nb(a, pfac, clogpi, ln2pio2):
    """The ln Gamma(a) of cfftlog_ells_p2's gl loop (Lanczos, with the reflection for Re a < 1/2), in its complex
    operations: cmath's log and sin through accel's twins, and the division of the NumPy float pfac[w] as NumPy
    divides (accel.cdiv_np). Returns (value, False), or (0, True) when an argument of log or sin is not finite. A
    sine that overflows to infinity is kept, as the plain loop keeps it (basics.csin_sincos): The value's real part is
    then minus infinity."""
    if a.real < 0.5:
        tmp = complex(pfac[0], 0.0)
        for w in range(1, 9): tmp += accel.cdiv_np(complex(pfac[w], 0.0), (-a) + w)
        t = (-a) + 7.5
        s = math.pi*a
        if not (math.isfinite(s.real) and math.isfinite(s.imag) and math.isfinite(t.real) and math.isfinite(t.imag)
                and math.isfinite(tmp.real) and math.isfinite(tmp.imag)):
            return 0j, True
        sn = accel.csin(s)
        if math.isnan(sn.real) or math.isnan(sn.imag):
            return 0j, True
        if math.isinf(sn.real) or math.isinf(sn.imag):  # The sine overflowed: cmath.log's value of an infinity.
            lsn = complex(math.inf, math.atan2(sn.imag, sn.real))
        else:
            lsn = accel.clog(sn)
        return clogpi - lsn - (ln2pio2 + ((-a) + 0.5)*accel.clog(t) - t + accel.clog(tmp)), False
    tmp = complex(pfac[0], 0.0)
    for w in range(1, 9): tmp += accel.cdiv_np(complex(pfac[w], 0.0), (a-1) + w)
    t = (a-1) + 7.5
    if not (math.isfinite(t.real) and math.isfinite(t.imag) and math.isfinite(tmp.real) and math.isfinite(tmp.imag)):
        return 0j, True
    return ln2pio2 + ((a-1) + 0.5)*accel.clog(t) - t + accel.clog(tmp), False


@accel.njit
def _cfftlog_ells_p2_gl_nb(SIZE2, ks, ke, nq, deriv, nus, eta_m, pfac, clogpi, ln2pio2, ln2, gl):
    """Numba kernel of cfftlog_ells_p2's loop over the components that fills gl: the Gamma-function ratio at the
    block's first two multipoles, then the recurrence, for derivative 0, 1, or 2, in the plain loop's complex
    operations and order, cmath through accel's twins; the recurrence divides a NumPy complex (an entry of gl), so
    as NumPy divides (accel.cdiv_np).

    Parameters: SIZE2, ks, ke; nq [SIZE2]: N[j][2]/2 + 1; deriv, nus [SIZE2]: cfg[j].derivative (0, 1, or 2) and
        cfg[j].nu; eta_m; pfac [9]; clogpi, ln2pio2, ln2: as there; gl [SIZE2][BLOCK][>=nq] (complex), written.
    Returns: True, or False when an argument of cmath's log, sin, or exp is not finite (the caller then runs the
        plain loop, which gives cmath's special values).
    """
    for j in range(SIZE2):
        nu = nus[j]
        d = deriv[j]
        ks2 = (ks + 2) if (ks + 2 < ke) else ke
        for k in range(ks, ks2):
            for q in range(0, nq[j]):
                z = nu + 1j*eta_m[j, q]
                if d == 0:
                    a1 = 0.5*(k + z)
                    a2 = 0.5*(3 + k - z)
                elif d == 1:
                    a1 = 0.5*(k + z - 1.)
                    a2 = 0.5*(4 + k - z)
                else:
                    a1 = 0.5*(k + z - 2)
                    a2 = 0.5*(5 + k - z)
                part1, bad1 = _cfftlog_lngamma_part_nb(a1, pfac, clogpi, ln2pio2)
                part2, bad2 = _cfftlog_lngamma_part_nb(a2, pfac, clogpi, ln2pio2)
                if bad1 or bad2:
                    return False
                if d == 0:
                    e = z*ln2 + part1 - part2
                elif d == 1:
                    e = (z-1)*ln2 + part1 - part2
                else:
                    e = (z-2)*ln2+part1-part2
                if not (math.isfinite(e.imag) and (math.isfinite(e.real) or e.real == -math.inf)):
                    return False  # (An exponent of minus infinity, from an overflowed sine, gives a zero below.)
                if d == 0:
                    gl[j, k-ks, q] = accel.cexp(e)
                elif d == 1:
                    gl[j, k-ks, q] = -(z-1)*accel.cexp(e)
                else:
                    gl[j, k-ks, q] = (z-1)*(z-2)*accel.cexp(e)
        for q in range(0, nq[j]):
            for k in range(ks + 2, ke):
                z = nu + 1j*eta_m[j, q]
                if d == 0:
                    gl[j, k-ks, q] = accel.cdiv_np(gl[j, k-ks-2, q] * (k-2+z), k + 1 - z)
                elif d == 1:
                    gl[j, k-ks, q] = accel.cdiv_np(gl[j, k-ks-2, q] * (k - 3 + z), k + 2 - z)
                else:
                    gl[j, k-ks, q] = accel.cdiv_np(gl[j, k-ks-2, q] * (k - 4 + z), k + 3 - z)
    return True


@accel.njit
def _cfftlog_ells_p2_list_nb(SIZE1, SIZE2, ks, kmax, Nx, done, act, Fy, idx):
    """Numba kernel that lists the rows (i, j, k) _cfftlog_ells_p2_rows transforms, in the plain loop's order: every
    row i not done, component j, and multipole k = ks..kmax-1 whose slot is active; an inactive slot's
    Fy[i][j][k][:Nx] is set to zero instead.

    Parameters: SIZE1, SIZE2, ks, kmax, Nx; done [SIZE1], act [SIZE1][SIZE2] (int64); Fy: as cfftlog_ells_p2's;
        idx [>= SIZE1*SIZE2*(kmax-ks)][3] (int64), written.
    Returns: the number of rows listed.
    """
    n = 0
    for i in range(SIZE1):
        if done[i] != 0:
            continue
        for j in range(SIZE2):
            for k in range(ks, kmax):
                if act[i, j] == 0:
                    for q in range(Nx):
                        Fy[i, j, k, q] = 0.0
                    continue
                idx[n, 0] = i
                idx[n, 1] = j
                idx[n, 2] = k
                n += 1
    return n


def _cfftlog_ells_p2_rows(Nx: int, cfg: list, y: np.ndarray, Fy: np.ndarray, toutfwd: np.ndarray, eta_m: np.ndarray,
                          N: np.ndarray, ks: int, kmax: int, converged: np.ndarray, active: np.ndarray | None,
                          SIZE1: int, SIZE2: int, gl: np.ndarray, outfwd: np.ndarray, outbcw: np.ndarray, planb: list,
                          base_j: np.ndarray, x_pow_nu: np.ndarray, sqrtpi: float) -> None:
    """Not in the C: cfftlog_ells_p2's loop over (row, component, multipole) on the Numba path. The rows to
    transform are listed in the loop's order; one kernel forms every row's phased input (the plain loop's phasor
    recurrence), the inverse FFTs run row by row through fftw.py as there, and a second kernel applies the
    normalization; inactive slots are zero-filled. The values are the plain loop's (tests/test_kernels.py). The
    inverse FFTs run in one batched call per component (fftw.fftw_execute_dft_c2r_rows), with the row-by-row values.
    """
    if active is None:
        act = np.ones((SIZE1, SIZE2), dtype=np.int64)
    else:
        act = np.array([[1 if active[i][j] else 0 for j in range(SIZE2)] for i in range(SIZE1)], dtype=np.int64)
    done = np.array([1 if converged[i] else 0 for i in range(SIZE1)], dtype=np.int64)
    idx = np.empty((SIZE1*SIZE2*max(kmax - ks, 0), 3), dtype=np.int64)
    nrows = _cfftlog_ells_p2_list_nb(SIZE1, SIZE2, ks, kmax, Nx, done, act, Fy, idx)
    if nrows == 0:
        return
    idx = idx[:nrows]
    rows = idx
    nq = np.array([int(N[j, 2])//2 + 1 for j in range(SIZE2)], dtype=np.int64)
    spec = np.empty((len(rows), int(np.max(nq))), dtype=np.complex128)
    _cfftlog_ells_p2_phase_nb(idx, SIZE2, ks, nq, y, toutfwd, eta_m, gl, base_j, spec)
    nfft = np.array([int(N[j, 2]) for j in range(SIZE2)], dtype=np.int64)
    npad = np.array([int(N[j, 0]) for j in range(SIZE2)], dtype=np.int64)
    nu = np.array([cfg[j].nu for j in range(SIZE2)])
    obs = np.empty((len(rows), int(np.max(nfft))))
    # The inverse FFTs, the rows of each component in one batched call (the values of the row-by-row calls); the
    # scratch rows outfwd[0] and outbcw[0] are left as the row-by-row calls leave them (the last row's).
    comp = idx[:, 1]
    for j in range(SIZE2):
        sel = np.nonzero(comp == j)[0]
        if sel.size == 0:
            continue
        out_j = np.empty((sel.size, int(nfft[j])))
        fftw.fftw_execute_dft_c2r_rows(planb[j], spec[sel, :nq[j]], out_j)
        obs[sel, :nfft[j]] = out_j
    j = int(rows[-1][1])
    outfwd[0, :nq[j]] = spec[len(rows) - 1, :nq[j]]
    outbcw[0, :nfft[j]] = obs[len(rows) - 1, :nfft[j]]
    _cfftlog_ells_p2_scale_nb(idx, Nx, nfft, npad, nu, sqrtpi, obs, x_pow_nu, Fy)


@accel.njit
def _cfftlog_ells_p2_phase_nb(idx, SIZE2, ks, nq, y, toutfwd, eta_m, gl, base_j, spec):
    """Numba kernel of the phase loop of cfftlog_ells_p2 for the listed rows: spec[r][q] = conj(toutfwd * phasor *
    gl), the phasor by the plain loop's recurrence, refreshed exactly every 1024 steps, in its operations.

    Parameters: idx [nrows][3]: (i, j, k) of each row; SIZE2, ks; nq [SIZE2]: N[j][2]/2 + 1; y, toutfwd, eta_m, gl,
        base_j: as cfftlog_ells_p2's; spec [nrows][>=max nq] (complex), written.
    Returns: nothing.
    """
    for r in range(idx.shape[0]):
        i = idx[r, 0]
        j = idx[r, 1]
        k = idx[r, 2]
        lnbase = math.log(base_j[j] * y[i, k, 0])
        delta_phase = -eta_m[j, 1] * lnbase
        step_im = math.sin(delta_phase)
        step_re = math.cos(delta_phase)
        phasor_re = 1.0
        phasor_im = 0.0
        for q in range(nq[j]):
            val = toutfwd[i*SIZE2+j, q]
            if q > 0 and (q % 1024) == 0:
                exact_phase = -eta_m[j, q] * lnbase
                phasor_im = math.sin(exact_phase)
                phasor_re = math.cos(exact_phase)
            val *= phasor_re + 1j * phasor_im
            new_re = phasor_re*step_re - phasor_im*step_im
            new_im = phasor_re*step_im + phasor_im*step_re
            phasor_re = new_re
            phasor_im = new_im
            val *= gl[j, k-ks, q]
            spec[r, q] = np.conj(val)


@accel.njit
def _cfftlog_ells_p2_scale_nb(idx, Nx, nfft, npad, nu, sqrtpi, obs, x_pow_nu, Fy):
    """Numba kernel of cfftlog_ells_p2's normalization for the listed rows: Fy[i][j][k][q] = (ob[q]*prefactor)*
    xnu[q], ob the inverse transform past the front guard band, in the plain loop's operations (its vector lanes and
    scalar tail compute the same products).

    Parameters: idx [nrows][3]; Nx; nfft, npad, nu [SIZE2]: N[j][2], N[j][0], cfg[j].nu; sqrtpi; obs [nrows][>=nfft]:
        the transforms; x_pow_nu [SIZE2][>=Nx]; Fy, written.
    Returns: nothing.
    """
    for r in range(idx.shape[0]):
        i = idx[r, 0]
        j = idx[r, 1]
        k = idx[r, 2]
        prefactor = sqrtpi / (4.0 * nfft[j] * math.pow(float(k + 1), nu[j]))
        for q in range(Nx):
            Fy[i, j, k, q] = obs[r, npad[j] + q] * prefactor * x_pow_nu[j, q]


# ---------------------------------------------------------------------------
# Non-Limber galaxy clustering C_l via the FFTLog algorithm: C_cl_tomo,
# defined after its worker C_cl_tomo_core (whose header follows this one).
#
# At low multipoles (l < LMAX_NOLIMBER), the Limber approximation breaks
# down for galaxy clustering because the lens galaxy redshift distributions
# are narrow and the radial kernels oscillate on scales comparable to the
# kernel width. This function computes the exact (non-Limber) projection
# integral using FFTLog, which recasts the double-Bessel integral as a
# convolution evaluable via FFT.
#
# The result is combined with the Limber C_l to give the full answer:
#   Cl[i][l] = Cl_fftlog(P_lin) + Cl_limber(P_delta) - Cl_limber(P_lin)
# The last two terms correct for the difference between the linear power
# spectrum used in FFTLog and the nonlinear power spectrum used in the
# Limber integral. Both come from one batched call
# (C_gg_tomo_limber_nl_lin_nointerp_ells at l = 0..LMAX_NOLIMBER-1).
#
# The FFTLog term needs separable growth, P(k; z1, z2) = D(z1)*D(z2)*
# P_lin(k, a_piv)/D(a_piv)^2 anchored per lens bin at
# a_piv = 1/(1 + zmean(bin)), so the subtracted Limber term uses the
# identical separable form; with P_lin(k, a) in the subtracted term the
# pair never cancels at high l. The scale-dependent part of the growth
# is carried by the Limber P_delta term.
#
# Size of the non-separability: CAMB's P_lin(k, a) has scale-dependent
# growth (massive neutrinos), and D^2 ratios differ from
# P_lin(k, a)/P_lin(k, a_piv) by 0.7% to 1.6% at z = 0.3 to 1 for the
# wavenumbers of l ~ 100.
#
# Algorithm overview:
#   1. Build the log-spaced chi grid (chi_min..chi_max, in Mpc)
#   2. Evaluate the three radial weight functions per lens bin:
#        fx[i][0] = chi * n(z) * D(a) * (H/H0) * b1   (galaxy density)
#        fx[i][1] = -chi * n(z) * D(a) * (H/H0) * f    (RSD velocity)
#        fx[i][2] = (W_mag / fK / real_coverH0^2) * D   (magnification)
#      The magnification component is skipped when bmag = 0 for all bins.
#      The RSD component is zero unless include_RSD_GG = 1 and the HOD is
#      off, the gate of the Limber terms it is paired with.
#      All three are nonzero on the Limber integration range of the lens
#      bin, z in [1/amax_lens - 1, 1/amin_lens - 1], the range of the two
#      Limber terms of step 6. With bmag != 0 that range reaches down to
#      the lowest source redshift, because W_mag has support in front of
#      the lens galaxies. On the n(z) support alone the FFTLog term would
#      miss the foreground magnification x magnification power that the
#      linear Limber term keeps, and the pair would not cancel at high l
#      (C_gs_tomo uses the same range for its lens rows).
#   3. Phase 1 (cfftlog_ells_p1): forward FFT of the radial functions
#      (ell-independent, done once)
#   4. Phase 2 (cfftlog_ells_p2): ell-dependent inverse transform,
#      called in blocks of BLOCK=16 multipoles with early termination
#   5. For each block, assemble the integrand:
#        F = Fy_density + Fy_RSD + bmag * l*(l+1) * Fy_mag / y^2
#      and integrate:
#        Cl_fftlog = (2/pi) * dlnk * sum_q[ F^2 * (k*c/H0)^3 * P_lin(k) ]
#   6. Combine: Cl = Cl_fftlog + Cl_limber(P_NL) - Cl_limber(P_lin)
#   7. Convergence: after each block, check |Cl_nolimber/Cl_limber - 1| < tol
#      at the block's last multipole. Once converged, fill the remaining
#      multipoles below LMAX_NOLIMBER with the Limber values (the batch
#      below LMIN_tab, the table C_gg_tomo_limber above).
#
# Only auto-correlations (ni = nj) are supported.
#
# Cache invalidation:
# the static work arrays of C_cl_tomo_core (x, fx, y, Fy, vres,
# CLnl, CLlin, lx) and the FFTLog configuration cfg rebuild when any of
# them is NULL or Ntable.random changes. Kernels and transforms are
# recomputed at every call (the caller caches the output instead).
#
# Parameters:
#   Cl  - output array Cl[nbins][LMAX_NOLIMBER]: non-Limber C_l per lens bin
#   tol - convergence tolerance for switching to Limber (w_gg_tomo: 0.002)
#
# Returns:
#   nothing; the result is written into Cl
# (C lines 8888-8964; this is the comment of C_cl_tomo, in the next part.)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# The FFTLog machinery of C_cl_tomo on runs of integer multipoles: run r
# covers l = runs[2r] .. runs[2r+1] - 1, the runs ascend, and none is longer
# than the block of 16. The early-exit test runs at the last multipole of
# each run, per lens bin, and the loop stops once every bin has converged.
#
# C_cl_tomo hands it blocks of 16 from 0 to LMAX_NOLIMBER - 1; the
# Fourier-space C_gg_tomo_ells only the integers next to its band centers,
# so the Limber terms, the inverse transforms and the y-sums run at those
# few multipoles instead of all of them.
# ---------------------------------------------------------------------------

# Static locals of C_cl_tomo_core (C lines 8998-9007).
_C_cl_tomo_core_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_C_cl_tomo_core_x = None
_C_cl_tomo_core_fx = None
_C_cl_tomo_core_y = None
_C_cl_tomo_core_Fy = None
_C_cl_tomo_core_vres = None
_C_cl_tomo_core_CLnl = None
_C_cl_tomo_core_CLlin = None
_C_cl_tomo_core_lx = None
_C_cl_tomo_core_cfg = [config() for _ in range(3)]


def C_cl_tomo_core(Cl: np.ndarray, LMAX: np.ndarray, tol: float, runs: np.ndarray, nruns: int) -> np.ndarray:
    """The non-Limber C_l^gg of every lens bin (auto spectra) on runs of integer multipoles: FFTLog of the linear
    spectrum plus the Limber difference C^Limber(P_delta) - C^Limber(P_lin), each bin frozen once it agrees with
    Limber within tol.

    Translates: cosmolike/cosmo2D.c#C_cl_tomo_core (3ab49b0)

    Parameters:
      Cl    - output [clustering_nbin][>= LMAX_NOLIMBER]: the non-Limber C_l
              at the run multipoles a bin reached before converging
      LMAX  - output [clustering_nbin]: the end of the run in which the bin
              converged (its freeze point), LMAX_NOLIMBER if it never did
      tol   - early-exit tolerance on |C_l / C_l^limber(P_delta) - 1|;
              tol <= 0 disables the exit (every run is computed)
      runs  - the runs, [2*nruns] (see above)
      nruns - number of runs

    Returns:
      CLnl, the Limber C_l(P_delta) at the run multipoles, indexed
      CLnl[i][l] (static: valid until the next call)
    """
    global _C_cl_tomo_core_x, _C_cl_tomo_core_fx, _C_cl_tomo_core_y, _C_cl_tomo_core_Fy, _C_cl_tomo_core_vres
    global _C_cl_tomo_core_CLnl, _C_cl_tomo_core_CLlin, _C_cl_tomo_core_lx
    cache = _C_cl_tomo_core_cache
    cfg = _C_cl_tomo_core_cfg

    # The sizes (C lines 9009-9010).
    nbins = structs.redshift.clustering_nbin
    nchi = structs.Ntable.NL_Nchi

    # The work arrays and the FFTLog configuration, on Ntable.random (C lines 9012-9062).
    # `cosmolike/cosmo2D.c`, suspected bug 1: the arrays are sized by redshift.clustering_nbin but rebuilt only when
    # Ntable.random changes.
    if (None is _C_cl_tomo_core_x or
            None is _C_cl_tomo_core_y or
            None is _C_cl_tomo_core_Fy or
            None is _C_cl_tomo_core_fx or
            basics.fdiff2(cache[0], structs.Ntable.random)):
        if _C_cl_tomo_core_x is not None: _C_cl_tomo_core_x = None  # free(x): nothing in Python
        _C_cl_tomo_core_x = basics.malloc1d(nchi)
        if _C_cl_tomo_core_y is not None: _C_cl_tomo_core_y = None  # free(y): nothing in Python
        _C_cl_tomo_core_y = basics.malloc3d(nbins, structs.limits.LMAX_NOLIMBER, nchi)
        if _C_cl_tomo_core_Fy is not None: _C_cl_tomo_core_Fy = None  # free(Fy): nothing in Python
        _C_cl_tomo_core_Fy = basics.malloc4d(nbins, 3, structs.limits.LMAX_NOLIMBER, nchi)
        if _C_cl_tomo_core_fx is not None: _C_cl_tomo_core_fx = None  # free(fx): nothing in Python
        _C_cl_tomo_core_fx = basics.malloc3d(nbins, 3, nchi)
        if _C_cl_tomo_core_vres is not None: _C_cl_tomo_core_vres = None  # free(vres): nothing in Python
        _C_cl_tomo_core_vres = basics.malloc3d(nbins, structs.limits.LMAX_NOLIMBER, nchi)
        if _C_cl_tomo_core_CLnl is not None: _C_cl_tomo_core_CLnl = None  # free(CLnl): nothing in Python
        _C_cl_tomo_core_CLnl = basics.malloc2d(nbins, structs.limits.LMAX_NOLIMBER)
        if _C_cl_tomo_core_CLlin is not None: _C_cl_tomo_core_CLlin = None  # free(CLlin): nothing in Python
        _C_cl_tomo_core_CLlin = basics.malloc2d(nbins, structs.limits.LMAX_NOLIMBER)
        if _C_cl_tomo_core_lx is not None: _C_cl_tomo_core_lx = None  # free(lx): nothing in Python
        _C_cl_tomo_core_lx = basics.malloc1d(structs.limits.LMAX_NOLIMBER)
        # FFTLog computes the Bessel convolution of these integrals with a
        # circular FFT, and a circular FFT is periodic: whatever leaks past
        # one end of the chi array re-enters at the other (wrap-around
        # aliasing). The zero-padding N_pad is the guard band that absorbs
        # that leakage. What protects the integral is the guard band's
        # log-length N_pad*dlnchi, not its point count: the chi range is
        # fixed, so dlnchi shrinks like 1/nchi when the accuracy boost
        # raises nchi = Ntable.NL_Nchi, and a constant N_pad would shrink
        # the guard band until the long low-ell kernel tails wrap into the
        # non-Limber C_gg (measured on a 6x2pt data vector: chi2 shifts of
        # +27 at accuracy boost 5). Scaling N_pad with nchi keeps the guard
        # band at the log-length these constants give at the unboosted
        # grid, nchi = 512, where the formulas return exactly 200 and 500.
        # (C lines 9034-9060)
        cfg[0].nu = 1.
        cfg[0].c_window_width = 0.25
        cfg[0].derivative = 0
        cfg[0].N_pad = int(math.ceil(200.0*nchi/512.0))
        # RSD
        cfg[1].nu = 1.01
        cfg[1].c_window_width = 0.25
        cfg[1].derivative = 2
        cfg[1].N_pad = int(math.ceil(500.0*nchi/512.0))
        # MAG
        cfg[2].nu = 1.
        cfg[2].c_window_width = 0.25
        cfg[2].derivative = 0
        cfg[2].N_pad = int(math.ceil(500.0*nchi/512.0))
        cache[0] = structs.Ntable.random
    x = _C_cl_tomo_core_x
    fx = _C_cl_tomo_core_fx
    y = _C_cl_tomo_core_y
    Fy = _C_cl_tomo_core_Fy
    vres = _C_cl_tomo_core_vres
    CLnl = _C_cl_tomo_core_CLnl
    CLlin = _C_cl_tomo_core_CLlin
    lx = _C_cl_tomo_core_lx

    # chi() returns comoving distance in c/H0 units and real_coverH0 =
    # coverH0/h0 = 2997.92458/h0 is c/H0 in Mpc, so chi_min/chi_max are
    # in Mpc (matching the [Mpc^-2] kernels below). The fixed
    # z = 0.002..4.0 window defines the log-spaced FFTLog chi grid; it
    # covers the radial kernels' support from z ~ 0 up to the highest
    # lens redshifts.
    # (C lines 9063-9073)
    real_coverH0 = structs.cosmology.coverH0/structs.cosmology.h0
    chi_min = cosmo3D.chi(1./(1.0 + 0.002))*real_coverH0  # Mpc
    chi_max = cosmo3D.chi(1./(1.0 + 4.0))*real_coverH0    # Mpc
    dlnchi = math.log(chi_max/chi_min) / (float(nchi) - 1.0)
    dlnk = dlnchi
    # INIT: make sure static init variables inside the funcs are defined
    # (C lines 9074-9087)
    chi = chi_min/real_coverH0
    a = cosmo3D.a_chi(chi)
    z = 1. / a - 1.
    fK = chi
    _ = cosmo3D.growfac_all(a)
    _ = cosmo3D.hoverh0(a)
    for i in range(nbins):
        _ = redshift_spline.nz_lens_photoz(z, i)
        _ = radial_weights.W_mag(a, fK, i)
        _ = bias.gb1(z, i)
    _ = bias.gbmag(0., 0); _ = cosmo3D.p_lin(0.1, 1.0)

    # Limber terms at the multipoles of the runs, batched in one pass: full
    # model (P_delta) and the linear counterpart of the FFTLog term. They
    # share the nodes, the radial weights and the RSD kernel (the a_chi and
    # W_RSD lookups that dominate the cost), which one call computes once
    # for both. Indexed CLnl[i][l], CLlin[i][l] (entries of other l are not
    # written).
    # (C lines 9089-9114)
    nlx = 0
    for r in range(nruns):
        for l in range(int(runs[2*r]), int(runs[2*r+1])):
            lx[nlx] = float(l)
            nlx += 1
    tnl = basics.malloc2d(nbins, nlx)
    tlin = basics.malloc2d(nbins, nlx)
    C_gg_tomo_limber_nl_lin_nointerp_ells(lx, nlx, nbins, tnl, tlin)
    for i in range(nbins):
        for m in range(nlx):
            l = int(lx[m])
            CLnl[i, l] = tnl[i, m]
            CLlin[i, l] = tlin[i, m]
    # free((void*) tnl), free((void*) tlin): nothing in Python
    tnl = None
    tlin = None

    # The Limber lens range of each bin (C lines 9116-9121).
    zlo = np.empty(nbins)  # Limber lens range (see the header comment)
    zhi = np.empty(nbins)
    for i in range(nbins):
        zlo[i] = 1./redshift_spline.amax_lens(i) - 1.
        zhi[i] = 1./redshift_spline.amin_lens(i) - 1.
    # The RSD slot follows the gate of the two Limber terms it is paired
    # with (C_gg_tomo_limber_linpsopt_nointerp_ells: include_RSD_GG and no
    # HOD); an RSD row the Limber terms lack would not cancel at high l
    # (C lines 9122-9125)
    rsd = 1 if (1 == include_RSD_GG and 0 == include_HOD_GX) else 0

    # The chi grid and the radial kernels (C lines 9127-9152).
    # OpenMP: parallel for schedule(static) over j (C line 9127)
    rows_nb = accel.USE_NUMBA and nonlimber_radial_rows_numba(  # the Numba kernel of the loop below (accel.py)
        nchi, nbins, 0, chi_min, dlnchi, real_coverH0, zlo, zhi, rsd, x, fx)
    for j in range(0 if rows_nb else nchi):
        x[j] = chi_min * math.exp(dlnchi * j)
        chi = x[j]/real_coverH0
        a = cosmo3D.a_chi(chi)
        z = 1. / a - 1.
        hoverh0_a = cosmo3D.hoverh0(a)
        fK = chi
        growfac_a = cosmo3D.growfac_all(a)
        D = growfac_a.D
        f = growfac_a.f
        for i in range(nbins):
            if z < zlo[i] or z > zhi[i]:
                fx[i, 0, j] = 0.
                fx[i, 1, j] = 0.
                fx[i, 2, j] = 0.
            else:
                pf = redshift_spline.nz_lens_photoz(z, i)
                WM = radial_weights.W_mag(a, fK, i)
                fx[i, 0, j] = chi*pf*D*hoverh0_a*bias.gb1(z, i)
                fx[i, 1, j] = -chi*pf*D*hoverh0_a*f if (1 == rsd) else 0.0
                fx[i, 2, j] = (WM/fK/(real_coverH0*real_coverH0))*D  # [Mpc^-2]

    # Whether every magnification bias vanishes (C lines 9154-9159).
    is_bmag_zero = 1
    for i in range(nbins):
        if abs(bias.gbmag(0., i)) > 1.e-12:
            is_bmag_zero = 0

    # The FFT sizes per component (C lines 9161-9180).
    SIZE2 = 3 if (is_bmag_zero == 0) else 2
    Nmax = 0
    N = np.empty((SIZE2, 3), dtype=np.int32)  # int N[SIZE2][3]
    for j in range(SIZE2):
        N[j, 0] = cfg[j].N_pad
        N[j, 1] = nchi
        # -------------------------------------------------------------------------
        # Round up to the next FFT-friendly even size whose only prime factors
        # are 2, 3, 5, or 7.  The extra elements are zero-padded in cfftlog_ells_p1
        # and do not affect the convolution result.
        # -------------------------------------------------------------------------
        raw = 2*int(N[j, 0]) + int(N[j, 1])
        if raw % 2: raw += 1
        N[j, 2] = int(next_fft_size(raw))
        if N[j, 2] % 2:
            N[j, 2] = int(next_fft_size(int(N[j, 2]) + 1))
        if N[j, 2] > Nmax:
            Nmax = int(N[j, 2])

    # The transform buffers (C lines 9182-9184); fftw_complex is double complex here: the complex view of the
    # (n, m, 2) block.
    toutfwd = basics.malloc2d_fftwc(nbins*SIZE2, Nmax//2+1).view(np.complex128)[:, :, 0]

    eta_m = basics.malloc2d(SIZE2, Nmax//2+1)

    # FKEM pivot: the separable linear spectrum is anchored per lens bin at
    # a_piv = 1/(1 + zmean(bin)), where the separable form is exact; the
    # residual of the separable-growth approximation then grows only across
    # the bin width instead of from z = 0 (it matters when growth is scale
    # dependent: massive neutrinos). growfac(1) = 1, so the
    # COSMO2D_FKEM_PIVOT_Z0 fallback reproduces the z = 0 anchor exactly.
    # (C lines 9186-9202)
    apiv = np.empty(nbins)
    invgf2piv = np.empty(nbins)
    for i in range(nbins):
        # Not in the C: settings.cosmolike_version "dc1" keeps the z = 0 anchor of the June 2025 code (before core
        # 3c9ed69, "cosmo2D: per-lens-bin pivot for the FKEM separable spectrum," Sep 28, 2026).
        if COSMO2D_FKEM_PIVOT_Z0 or settings.is_dc1():  # #ifdef COSMO2D_FKEM_PIVOT_Z0
            apiv[i] = 1.0
        else:
            apiv[i] = 1.0/(1.0 + redshift_spline.zmean(i))
        gfp = cosmo3D.growfac(apiv[i])
        invgf2piv[i] = 1.0/(gfp*gfp)

    # Phase 1 (C lines 9204-9214).
    cfftlog_ells_p1(x,
                    fx,
                    nchi,
                    cfg,
                    toutfwd,
                    eta_m,
                    N,
                    Nmax,
                    None,  # SIZE2 already drops the mag slot when bmag = 0
                    nbins,
                    SIZE2)

    # The runs' check (C lines 9216-9223).
    BLOCK = 16
    for r in range(nruns):
        if (runs[2*r] < 0 or runs[2*r+1] > structs.limits.LMAX_NOLIMBER or
                runs[2*r+1] <= runs[2*r] or runs[2*r+1] - runs[2*r] > BLOCK or
                (r > 0 and runs[2*r] < runs[2*r-1])):
            log.log_fatal("bad multipole run %d: [%d, %d)", r, runs[2*r], runs[2*r+1])
            raise SystemExit(1)
    # The convergence flags and the freeze points (C lines 9224-9230).
    converged = np.empty(nbins, dtype=np.int32)  # int converged[nbins]
    for i in range(nbins):
        converged[i] = 0
        LMAX[i] = structs.limits.LMAX_NOLIMBER
    all_done = 0

    # The runs (C lines 9232-9311).
    r = 0
    while r < nruns and not all_done:
        ks = int(runs[2*r])
        ke = int(runs[2*r+1])

        # Phase 2 (C lines 9237-9252).
        cfftlog_ells_p2(x,
                        nchi,
                        cfg,
                        structs.limits.LMAX_NOLIMBER,
                        y,
                        Fy,
                        toutfwd,
                        eta_m,
                        N,
                        Nmax,
                        ks,
                        ke,
                        converged,
                        None,  # all slots active (see the p1 call)
                        nbins,
                        SIZE2)
        # With SIZE2 = 2 (every |gbmag| below the 1e-12 threshold) p2
        # never writes the magnification slot, so the static Fy[i][2]
        # still holds a previous SIZE2 = 3 call's values or
        # fresh-allocation garbage. The assembly below reads Fy[i][2]
        # unconditionally, and bmag can be tiny but nonzero, so the slot
        # is zeroed explicitly.
        # (C lines 9253-9267)
        if 0 != is_bmag_zero:
            for i in range(nbins):
                kk = ke if (ke < LMAX[i]) else int(LMAX[i])
                for k in range(ks, kk):
                    if accel.USE_NUMBA:  # the loop below as one array operation
                        Fy[i, 2, k, :nchi] = 0.0
                        continue
                    for q in range(nchi):
                        Fy[i, 2, k, q] = 0.0

        # The FFTLog sum, the Limber difference, and the convergence test per bin (C lines 9269-9303).
        for i in range(nbins):
            if converged[i] or ks >= LMAX[i]: continue
            kk = ke if (ke < LMAX[i]) else int(LMAX[i])

            # OpenMP: parallel for collapse(2) schedule(static) over (k, q) (C line 9273)
            if accel.USE_NUMBA:  # the Numba kernel of the two loops below (accel.py)
                _C_cl_tomo_core_rows_nb(i, ks, kk, nchi, y, Fy, real_coverH0, bias.gbmag(0., i), apiv[i], invgf2piv[i],
                                        cosmo3D.p_lin_args(), vres, dlnk, CLnl, CLlin, Cl)
            else:
                for k in range(ks, kk):
                    for q in range(nchi):
                        ell_prefactor = k * (k + 1.)
                        ty = y[i, k, q]
                        k1cH0 = ty*real_coverH0
                        # bmag is per-bin only (BMAG_PER_BIN is the one supported
                        # model, and gbmag ignores its z argument there), so the
                        # z = 0 evaluation is exact at every chi node
                        bmag = bias.gbmag(0., i)
                        F = Fy[i, 0, k, q] + Fy[i, 1, k, q] + \
                            bmag*ell_prefactor*Fy[i, 2, k, q]/(ty*ty)
                        vres[i, k, q] = F*F*(k1cH0*k1cH0*k1cH0) * \
                            cosmo3D.p_lin(k1cH0, apiv[i])*invgf2piv[i]
                # OpenMP: parallel for over k (C line 9290)
                for k in range(ks, kk):
                    tcl = basics.simd_array_sum(vres[i, k], nchi)
                    Cl[i, k] = tcl * dlnk * 2. / math.pi + CLnl[i, k] - CLlin[i, k]
            L = kk - 1  # check convergeence

            denom = CLnl[i, L]
            if abs(denom) > 1e-300:
                dev = Cl[i, L] / denom - 1.0
                if math.isfinite(dev) and abs(dev) < tol:
                    converged[i] = 1
                    LMAX[i] = kk

        all_done = 1
        for i in range(nbins):
            if not converged[i]: all_done = 0
        r += 1

    # free((void*) toutfwd), free((void*) eta_m): nothing in Python (C lines 9313-9314)
    toutfwd = None
    eta_m = None
    return CLnl


@accel.njit
def _C_cl_tomo_core_rows_nb(i, ks, kk, nchi, y, Fy, real_coverH0, bmag, apiv, invgf2piv, plin_args, vres, dlnk, CLnl,
                            CLlin, Cl):
    """Numba kernel of C_cl_tomo_core's two loops over the block's multipoles of lens bin i: the FFTLog integrand
    (P_lin through its twin) and its sum (basics.simd_array_sum's lanes), plus the two Limber terms, in the plain
    loops' operations.

    Parameters: i; ks, kk: the multipoles; nchi; y, Fy: as there; real_coverH0; bmag: gbmag(0, i); apiv,
        invgf2piv: bin i's pivot and 1/D(a_piv)^2; plin_args: cosmo3D.p_lin_args(); vres [nbins][LNL][>=nchi]
        (row i written); dlnk; CLnl, CLlin [nbins][LNL]; Cl [nbins][>=LNL] (row i written).
    Returns: nothing.
    """
    # The z cell of p_lin's read is the same for the whole call: found once. A multipole's nodes go in passes (the
    # logarithms; the cells and the table's entries into work rows; the bilinear reads as a plain loop; the
    # exponentials; the integrand's factors as a plain loop), each value by the plain loop's and p_lin's operations.
    lnPL, nk, nz, log10k_min, log10k_inv_dx, nseg, seg_start, seg_xmin, seg_inv_dx, coverH0 = plin_args
    c3 = coverH0 * coverH0 * coverH0
    z = 1.0 / apiv - 1.0
    j = cosmo3D._piecewise_index_nb(z, nseg, seg_start, seg_xmin, seg_inv_dx, nz)
    zj = lnPL[nk, j]
    zj1 = lnPL[nk, j+1]
    dy = (z - zj) / (zj1 - zj)
    lk = np.empty(nchi)
    x0 = np.empty(nchi)
    x1 = np.empty(nchi)
    t00 = np.empty(nchi)
    t01 = np.empty(nchi)
    t10 = np.empty(nchi)
    t11 = np.empty(nchi)
    pl = np.empty(nchi)
    for k in range(ks, kk):
        ell_prefactor = k * (k + 1.)
        for q in range(nchi):
            lk[q] = math.log10(y[i, k, q]*real_coverH0 / coverH0)
        for q in range(nchi):
            c = int((lk[q] - log10k_min) * log10k_inv_dx)
            if c < 0:
                c = 0
            if c > nk - 2:
                c = nk - 2
            x0[q] = lnPL[c, nz]
            x1[q] = lnPL[c+1, nz]
            t00[q] = lnPL[c, j]
            t01[q] = lnPL[c, j+1]
            t10[q] = lnPL[c+1, j]
            t11[q] = lnPL[c+1, j+1]
        for q in range(nchi):
            dx = (lk[q] - x0[q]) / (x1[q] - x0[q])
            pl[q] = ((1-dx)*(1-dy) * t00[q]
                     + (1-dx)*dy * t01[q]
                     + dx*(1-dy) * t10[q]
                     + dx*dy * t11[q])
        for q in range(nchi):
            pl[q] = math.exp(pl[q])
        for q in range(nchi):
            ty = y[i, k, q]
            k1cH0 = ty*real_coverH0
            F = Fy[i, 0, k, q] + Fy[i, 1, k, q] + \
                bmag*ell_prefactor*Fy[i, 2, k, q]/(ty*ty)
            vres[i, k, q] = F*F*(k1cH0*k1cH0*k1cH0) * \
                (pl[q] / c3)*invgf2piv
    for k in range(ks, kk):
        tcl = basics._simd_array_sum_nb(vres[i, k], nchi)
        Cl[i, k] = tcl * dlnk * 2. / math.pi + CLnl[i, k] - CLlin[i, k]


# ---------------------------------------------------------------------------
# (C line 9319)
# ---------------------------------------------------------------------------
def C_cl_tomo(Cl: np.ndarray, tol: float) -> None:
    """The non-Limber C_l^gg of every clustering bin at l = 0..LMAX_NOLIMBER-1, in blocks of 16, with the Limber
    values from each bin's freeze point on.

    Translates: cosmolike/cosmo2D.c#C_cl_tomo (3ab49b0)

    Parameters:
      Cl  - output [clustering_nbin][>= LMAX_NOLIMBER], indexed Cl[i][l]
      tol - early-exit tolerance, handed to C_cl_tomo_core (w_gg_tomo
            passes 0.002, C_gg_tomo_cpp 0.01)

    Returns:
      nothing; the result is written into Cl
    """
    # The runs: blocks of 16 multipoles from 0 to LMAX_NOLIMBER - 1 (C lines 9325-9335).
    LNL = structs.limits.LMAX_NOLIMBER
    nbins = structs.redshift.clustering_nbin
    BLOCK = 16  # C_cl_tomo_core's per-block arrays
    nruns = int((LNL + BLOCK - 1)/BLOCK)  # C's int division (both operands positive)
    runs = np.empty(2*nruns, dtype=np.int32)  # uninitialized in C
    for r in range(nruns):
        runs[2*r] = r*BLOCK
        runs[2*r+1] = (r + 1)*BLOCK if ((r + 1)*BLOCK < LNL) else LNL
    LMAX = np.empty(nbins, dtype=np.int32)  # uninitialized in C; C_cl_tomo_core writes it
    CLnl = C_cl_tomo_core(Cl, LMAX, tol, runs, nruns)

    # Limber continuation of converged bins: the Limber-path values (the
    # batch up to LMIN_tab, the interpolation table above)
    # (C lines 9337-9343)
    for i in range(nbins):
        for k in range(int(LMAX[i]), LNL):
            Cl[i, k] = (C_gg_tomo_limber(float(k), i, i) if (k > structs.limits.LMIN_tab) else
                        CLnl[i, k])


# ---------------------------------------------------------------------------
# Galaxy clustering C_l^gg (auto spectra) at arbitrary multipoles, with the
# non-Limber correction below limits.LMAX_NOLIMBER. The Fourier-space data
# vectors call it (generic_interface.hpp, like.adopt_limber[LIMBER_GG] = 0):
# their multipoles like.ell are band centers, not integers. The gg
# counterpart of C_gs_tomo_ells.
#
# At a band center l this function returns the exact Limber value at l
# plus the non-Limber correction interpolated linearly between the two
# integers around l:
#
#   C(l)  = C^limber(l) + (1 - t)*dC(l0) + t*dC(l0 + 1)
#   dC(n) = C^nonlimber(n) - C^limber(n),   l0 = floor(l),  t = l - l0
#
# Everything is computed at the multipoles it is needed, never tabulated:
# C^limber at the band centers (C_gg_tomo_limber_nointerp_ells), and
# C^nonlimber and C^limber at the integers l0, l0 + 1 only, through
# C_cl_tomo_core (its Limber P_delta values there are exact too).
#
# No early exit: the core runs with tol = 0, so every bin gets its exact
# dC at every needed integer. The real-space early exit (freeze a bin once
# |dC/C^limber| < tol and take Limber from there) is a truncation error of
# that size, and at the band centers it is visible: with tol = 0.01 it
# moved the roman_kl 3x2pt chi2 by 1.9 and roman_fourier's by 0.10
# (delta^T C^-1 delta). With ~2 integers per band
# center below LMAX_NOLIMBER, computing them all costs little.
#
# Band centers with l < 1 or l >= LMAX_NOLIMBER - 1 keep the Limber value.
# (C lines 9346-9383)
# ---------------------------------------------------------------------------
def C_gg_tomo_ells(ells: np.ndarray, nell: int, NSIZE: int, out: np.ndarray) -> None:
    """C_l^gg at band centers: the Limber value at l plus the non-Limber correction interpolated linearly between
    floor(l) and floor(l) + 1.

    Translates: cosmolike/cosmo2D.c#C_gg_tomo_ells (3ab49b0)

    Parameters:
      ells  - multipole values, length nell (band centers; need not be integers)
      nell  - number of multipole values
      NSIZE - number of gg power spectra (= clustering_nbin)
      out   - output [NSIZE][nell], indexed out[nz][i]

    Returns:
      nothing; the result is written into out
    """
    # The Limber values at the band centers (C lines 9391-9393).
    LNL = structs.limits.LMAX_NOLIMBER
    BLOCK = 16  # C_cl_tomo_core's per-block arrays
    C_gg_tomo_limber_nointerp_ells(ells, nell, NSIZE, out)

    # the integers next to every corrected band center, as runs of
    # consecutive multipoles no longer than a block
    # (C lines 9395-9424)
    need = np.empty(LNL, dtype=np.int32)  # uninitialized in C
    for l in range(LNL):
        need[l] = 0
    for i in range(nell):
        if ells[i] >= 1.0 and ells[i] < LNL - 1.0:
            l0 = int(math.floor(ells[i]))
            need[l0] = 1
            need[l0 + 1] = 1
    runs = np.empty(2*LNL, dtype=np.int32)  # uninitialized in C
    nruns = 0
    for l in range(LNL):
        if not need[l]: continue
        if (nruns > 0 and runs[2*nruns-1] == l and
                runs[2*nruns-1] - runs[2*nruns-2] < BLOCK):
            runs[2*nruns-1] = l + 1  # extends the open run
        else:
            runs[2*nruns] = l
            runs[2*nruns+1] = l + 1
            nruns += 1
    if 0 == nruns:
        return

    # The non-Limber and Limber C_l at those integers, no early exit (C lines 9426-9428).
    Cnl = basics.malloc2d(NSIZE, LNL)
    LMAX = np.empty(NSIZE, dtype=np.int32)  # uninitialized in C; C_cl_tomo_core writes it
    CLnl = C_cl_tomo_core(Cnl, LMAX, 0.0, runs, nruns)

    # The correction, interpolated between the two integers (C lines 9430-9444).
    for nz in range(NSIZE):
        for i in range(nell):
            if ells[i] >= 1.0 and ells[i] < LNL - 1.0:
                l0 = int(math.floor(ells[i]))
                t = ells[i] - l0
                # (tol = 0: no bin freezes, LMAX[nz] = LMAX_NOLIMBER)
                d0 = (Cnl[nz, l0] - CLnl[nz, l0]) if (l0 < LMAX[nz]) else 0.0
                d1 = (Cnl[nz, l0 + 1] - CLnl[nz, l0 + 1]) if (l0 + 1 < LMAX[nz]) else 0.0
                out[nz, i] += (1.0 - t)*d0 + t*d1
    # free(Cnl): nothing in Python
    Cnl = None


# ---------------------------------------------------------------------------
# Non-Limber galaxy-galaxy lensing angular power spectrum C_l^gs at every
# integer multipole l < limits.LMAX_NOLIMBER, for every lens-source pair.
#
# The Limber approximation replaces the product of two spherical Bessel
# functions in the exact projection by a delta function at k*chi = l + 1/2.
# It fails at low l when the lens and source kernels overlap in redshift:
# the pairs with lens bin = source bin, and the pairs whose source bin lies
# in front of the lens bin (their signal is the intrinsic alignment of the
# sources times the lens density, two narrow kernels, as in C_gg). The
# exact projection uses the split of Fang, Krause, Eifler & MacCrann
# (arXiv:1911.11947, Sec. 4.2):
#
#   C_l = C_l^fftlog(P_lin) + C_l^limber(P_delta) - C_l^limber(P_lin)
#
# The first term is the exact projection of the linear power spectrum with
# separable growth, P(k; z1, z2) = D(z1)*D(z2)/D(z_piv)^2 *
# P_lin(k, z_piv) anchored per lens bin at z_piv = zmean(bin). The last two
# terms add in Limber what linear theory misses (nonlinear P_delta, one-loop
# galaxy bias, TATT terms beyond the linear amplitude C1). The third term
# uses the same separable spectrum as the first, so at high l the two
# converge to the same number and cancel, and C_l returns to the Limber
# C_l^limber(P_delta).
#
# EXACT (FFTLOG) TERM:
#
#   C_l^fftlog = (2/pi) * INT dlnk k^3 P_lin(k, a_piv)/D(a_piv)^2 *
#                F_lens(k) * F_src(k)
#
#   F_lens(k) = INT dlnchi fx_dens(chi) j_l(k chi)
#             + INT dlnchi fx_rsd(chi) j_l''(k chi)
#             + bmag * l(l+1)/k^2 * INT dlnchi fx_mag(chi) j_l(k chi)
#   F_src(k)  = sqrt((l-1) l (l+1) (l+2))/k^2
#               * INT dlnchi fx_src(chi) j_l(k chi)
#
#   with the radial kernels (chi in c/H0 units, W_* from radial_weights.c;
#   k in 1/Mpc on the FFTLog grid, so fx_mag and fx_src carry
#   1/real_coverH0^2, real_coverH0 = c/H0 in Mpc, and are in Mpc^-2)
#     fx_dens =  chi * n_lens(z) * D * (H/H0) * b1
#     fx_rsd  = -chi * n_lens(z) * D * (H/H0) * f
#               (zero unless include_RSD_GS)
#     fx_mag  = (W_mag / chi) * D / real_coverH0^2
#     fx_src  = ((W_kappa - W_source*C1) / chi) * D / real_coverH0^2
#
#   Lensing and the linear (NLA) intrinsic alignment share the spin-2 radial
#   structure j_l(k chi)/(k chi)^2, so one source kernel carries both: the
#   exact counterpart of the (WK - WS*C1) factor of the NLA integrand core.
#   The IA piece does not grow with D because C1 carries 1/D. Replacing j_l
#   in F_src by the Limber delta function gives back the Limber prefactor
#   sqrt((l-1) l (l+1) (l+2))/(l + 1/2)^2.
#
# ALGORITHM:
#   1. Radial kernels on a log-spaced chi grid (z = 0.002 to 4, Ntable.NL_Nchi
#      points). Rows 0..nlens-1 are the lens bins (slots density, RSD,
#      magnification, as in C_cl_tomo); rows nlens..nlens+nsrc-1 are the
#      source bins (slot 2 only; slots 0 and 1 stay zero).
#   2. The two Limber terms at l = 0..LMAX_NOLIMBER-1 with the batched
#      integrator of the Limber path, one pass for both
#      (C_gs_tomo_limber_nl_lin_nointerp_ells: P_delta and the separable
#      linear spectrum). The P_delta term is therefore bit-identical to what
#      w_gammat_tomo uses when like.adopt_limber[LIMBER_GS] = 1.
#   3. cfftlog_ells_p1: forward FFT of every row (independent of l, done once).
#   4. Blocks of BLOCK = 16 multipoles: cfftlog_ells_p2 computes the Hankel
#      transforms of every active row; k^3 P_lin(k) and 1/y^2 are tabulated
#      once per (l, y) and shared by all pairs (y is the same for every row);
#      each pair sums F_lens*F_src*k^3*P_lin over the y grid.
#   5. Early exit: at the last multipole L of each block, a pair with
#      |C_L / C_L^limber(P_delta) - 1| < tol is frozen. A radial row is
#      skipped in later blocks once every pair that uses it is frozen.
#   6. The multipoles of a frozen pair, from its freeze point up to
#      LMAX_NOLIMBER - 1, take the Limber-path values: the batch below
#      LMIN_tab, the interpolation table (C_gs_tomo_limber_fill) above.
#
#   Steps 1-5 live in C_gs_tomo_core, which works on runs of integer
#   multipoles: C_gs_tomo (defined after it, below) hands it blocks of
#   16 from 0 to LMAX_NOLIMBER - 1, the Fourier-space C_gs_tomo_ells
#   only the integers next to its band centers.
#
#   Example (lsst_y1 3x2pt fiducial, 25 pairs, tol = 0.01): the 10 pairs with
#   the lens bin in front of the source bin freeze at l = 16 or 32; the 5
#   pairs with lens bin = source bin freeze between l = 32 and l = 128; 8 of
#   the 10 pairs with the source bin in front never freeze and run to
#   l = 149.
#
# DIFFERENCES FROM C_cl_tomo (the galaxy clustering counterpart):
#   - Lens rows are nonzero on the Limber integration range of the lens bin,
#     z in [1/amax_lens - 1, 1/amin_lens - 1], as in C_cl_tomo. With
#     bmag != 0 this range reaches down to the lowest source redshift. On
#     the n(z) support alone the magnification row would miss the
#     foreground that the Limber terms keep, and the pair would never
#     cancel.
#   - Convergence is tested per lens-source pair, not per bin.
#   - SIZE2 = 3 always: the broad source kernel uses slot 2, which has the
#     wide N_pad guard band. When C_cl_tomo runs in the same evaluation with
#     SIZE2 = 2 (all bmag = 0), the FFTW plans cached inside
#     cfftlog_ells_p1/p2 are rebuilt at each switch between the two calls.
#
# The projects' data-vector tests (tests/data_vector/test_nonlimber_ggl.py;
# test_nonlimber.py in des_y6) compare the data vectors with and without
# this function.
#
# Cache invalidation:
# the chi grid, work arrays and FFT configuration are
# static and rebuilt when Ntable.random, the number of radial rows
# (nlens + nsrc), or tomo.ggl_Npowerspectra change. Kernels and transforms
# are recomputed at every call (the caller, w_gammat_tomo, caches its
# output instead).
#
# Parameters (of C_gs_tomo):
#   Cl  - output [ggl_Npowerspectra][>= LMAX_NOLIMBER], indexed Cl[nz][l];
#         pair nz is (ZL(nz), ZS(nz)); Cl[nz][0] = Cl[nz][1] = 0 (spin 2)
#   tol - early-exit tolerance (w_gammat_tomo passes 0.01); tol <= 0
#         disables the exit, so every pair runs through LMAX_NOLIMBER - 1
#         (the reference path for debugging)
#
# Returns:
#   nothing; the result is written into Cl
# (C lines 9447-9564)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# The FFTLog machinery of C_gs_tomo (steps 1-5 of its header) on runs of
# integer multipoles: run r covers l = runs[2r] .. runs[2r+1] - 1, the runs
# ascend, and none is longer than the block of 16 the per-block arrays
# hold. The early-exit test runs at the last multipole of each run, and the
# loop stops once every pair has converged.
#
# C_gs_tomo hands it blocks of 16 from 0 to LMAX_NOLIMBER - 1; the
# Fourier-space C_gs_tomo_ells only the integers next to its band centers,
# so the Limber terms, the inverse transforms and the y-sums run at those
# few multipoles instead of all of them.
# (C lines 9565-9590)
# ---------------------------------------------------------------------------

# Static locals (C lines 9600-9608).
_C_gs_tomo_core_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_C_gs_tomo_core_x = None
_C_gs_tomo_core_fx = None
_C_gs_tomo_core_y = None
_C_gs_tomo_core_Fy = None
_C_gs_tomo_core_CLnl = None
_C_gs_tomo_core_CLlin = None
_C_gs_tomo_core_lx = None
_C_gs_tomo_core_cfg = [config() for _ in range(3)]  # static config cfg[3] (config: the typedef of cfftlog_config)


def C_gs_tomo_core(Cl: np.ndarray, LMAX: np.ndarray, tol: float, runs: np.ndarray, nruns: int) -> np.ndarray:
    """The non-Limber C_l^gs of every lens-source pair on runs of integer multipoles (FFTLog term of the linear
    spectrum plus the Limber P_delta term minus the Limber linear term), freezing each pair once it agrees with
    Limber within tol.

    Translates: cosmolike/cosmo2D.c#C_gs_tomo_core (3ab49b0)

    Parameters:
      Cl    - output [ggl_Npowerspectra][>= LMAX_NOLIMBER]: the non-Limber C_l
              at the run multipoles a pair reached before converging
      LMAX  - output [ggl_Npowerspectra]: the end of the run in which the pair
              converged (its freeze point), LMAX_NOLIMBER if it never did
      tol   - early-exit tolerance on |C_l / C_l^limber(P_delta) - 1|;
              tol <= 0 disables the exit (every run is computed)
      runs  - the runs, [2*nruns] (see above)
      nruns - number of runs

    Returns:
      CLnl, the Limber C_l(P_delta) at the run multipoles, indexed
      CLnl[nz][l] (static: valid until the next call)
    """
    global _C_gs_tomo_core_x, _C_gs_tomo_core_fx, _C_gs_tomo_core_y, _C_gs_tomo_core_Fy
    global _C_gs_tomo_core_CLnl, _C_gs_tomo_core_CLlin, _C_gs_tomo_core_lx
    cache = _C_gs_tomo_core_cache
    cfg = _C_gs_tomo_core_cfg

    # (C lines 9599, 9610-9616)
    halo_IA_unsupported("C_gs_tomo")
    nlens = structs.redshift.clustering_nbin
    nsrc = structs.redshift.shear_nbin
    SIZE1 = nlens + nsrc
    SIZE2 = 3
    NSIZE = structs.tomo.ggl_Npowerspectra
    nchi = structs.Ntable.NL_Nchi
    LNL = structs.limits.LMAX_NOLIMBER

    # (C lines 9618-9621)
    if NSIZE <= 0:
        log.log_fatal("ggl requested but tomo.ggl_Npowerspectra == %d", NSIZE)
        raise SystemExit(1)

    # The rebuild: on Ntable.random, the number of radial rows, or the number of pairs (C lines 9622-9670).
    if (_C_gs_tomo_core_x is None or
            _C_gs_tomo_core_y is None or
            _C_gs_tomo_core_Fy is None or
            _C_gs_tomo_core_fx is None or
            basics.fdiff2(cache[0], structs.Ntable.random) or
            cache[1] != SIZE1 or
            cache[2] != NSIZE):
        # free of each array before its malloc: nothing in Python
        _C_gs_tomo_core_x = basics.malloc1d(nchi)
        _C_gs_tomo_core_y = basics.malloc3d(SIZE1, LNL, nchi)
        _C_gs_tomo_core_Fy = basics.malloc4d(SIZE1, SIZE2, LNL, nchi)
        _C_gs_tomo_core_fx = basics.malloc3d(SIZE1, SIZE2, nchi)
        _C_gs_tomo_core_CLnl = basics.malloc2d(NSIZE, LNL)
        _C_gs_tomo_core_CLlin = basics.malloc2d(NSIZE, LNL)
        _C_gs_tomo_core_lx = basics.malloc1d(LNL)
        # The same three configurations as C_cl_tomo, so the p1/p2 plan
        # caches are shared with the gg calls. N_pad scales with nchi because
        # the circular FFT is periodic and the zero-padded guard band absorbs
        # its wrap-around leakage; what protects the integral is the band's
        # log-length N_pad*dlnchi. The chi range is fixed, so dlnchi shrinks
        # like 1/nchi when the accuracy boost raises nchi = Ntable.NL_Nchi,
        # and a constant N_pad would shrink the band until the long low-ell
        # kernel tails wrap into the output. These constants reproduce the
        # guard band of the unboosted grid, nchi = 512.
        cfg[0].nu = 1.
        cfg[0].c_window_width = 0.25
        cfg[0].derivative = 0
        cfg[0].N_pad = int(math.ceil(200.0*nchi/512.0))
        # RSD
        cfg[1].nu = 1.01
        cfg[1].c_window_width = 0.25
        cfg[1].derivative = 2
        cfg[1].N_pad = int(math.ceil(500.0*nchi/512.0))
        # MAG (lens rows) and lensing + IA (source rows)
        cfg[2].nu = 1.
        cfg[2].c_window_width = 0.25
        cfg[2].derivative = 0
        cfg[2].N_pad = int(math.ceil(500.0*nchi/512.0))
        cache[0] = structs.Ntable.random
        cache[1] = SIZE1
        cache[2] = NSIZE
    x = _C_gs_tomo_core_x
    fx = _C_gs_tomo_core_fx
    y = _C_gs_tomo_core_y
    Fy = _C_gs_tomo_core_Fy
    CLnl = _C_gs_tomo_core_CLnl
    CLlin = _C_gs_tomo_core_CLlin
    lx = _C_gs_tomo_core_lx

    # chi in c/H0 units times real_coverH0 = c/H0 in Mpc gives Mpc; the
    # z = 0.002..4.0 window is the same FFTLog chi grid as C_cl_tomo
    # (the units note lives there).
    # (C lines 9671-9678)
    real_coverH0 = structs.cosmology.coverH0/structs.cosmology.h0
    chi_min = cosmo3D.chi(1./(1.0 + 0.002))*real_coverH0  # Mpc
    chi_max = cosmo3D.chi(1./(1.0 + 4.0))*real_coverH0    # Mpc
    dlnchi = math.log(chi_max/chi_min) / (float(nchi) - 1.0)
    dlnk = dlnchi

    # INIT: make sure static init variables inside the funcs are defined
    # (C lines 9679-9700)
    if True:  # the C's block scope
        chi = chi_min/real_coverH0
        a = cosmo3D.a_chi(chi)
        z = 1. / a - 1.
        fK = chi
        hoh0 = cosmo3D.hoverh0(a)
        D = cosmo3D.growfac_all(a).D
        for i in range(nlens):
            redshift_spline.nz_lens_photoz(z, i)  # (void)
            radial_weights.W_mag(a, fK, i)  # (void)
            bias.gb1(z, i)  # (void)
            bias.gbmag(0., i)  # (void)
        for j in range(nsrc):
            radial_weights.W_kappa(a, fK, j)  # (void)
            radial_weights.W_source(a, j, hoh0)  # (void)
            IA.IA_A1_Z1(a, D, j)  # (void)
        cosmo3D.p_lin(0.1, 1.0)  # (void)
        redshift_spline.ZL(0)  # (void)
        redshift_spline.ZS(0)  # (void)

    # Limber terms at the multipoles of the runs, in one pass: full model
    # (P_delta) and the linear counterpart of the FFTLog term (P_lin), which
    # share the nodes, the weights and the RSD kernel. Indexed CLnl[nz][l],
    # CLlin[nz][l] (entries of other l are not written).
    # (C lines 9702-9725)
    nlx = 0
    for r in range(nruns):
        for l in range(int(runs[2*r]), int(runs[2*r+1])):
            lx[nlx] = float(l)
            nlx += 1
    if True:  # the C's block scope
        tnl = basics.malloc2d(NSIZE, nlx)
        tlin = basics.malloc2d(NSIZE, nlx)
        C_gs_tomo_limber_nl_lin_nointerp_ells(lx, nlx, NSIZE, tnl, tlin)
        for nz in range(NSIZE):
            for m in range(nlx):
                l = int(lx[m])
                CLnl[nz, l] = tnl[nz, m]
                CLlin[nz, l] = tlin[nz, m]
        # free(tnl), free(tlin): nothing in Python
        tnl = None
        tlin = None

    # The Limber lens ranges (C lines 9727-9732).
    zlo = np.empty(nlens)  # Limber lens range (see the header comment)
    zhi = np.empty(nlens)
    for i in range(nlens):
        zlo[i] = 1./redshift_spline.amax_lens(i) - 1.
        zhi[i] = 1./redshift_spline.amin_lens(i) - 1.

    # The radial kernels on the chi grid: lens rows (density, RSD, magnification), then source rows (slot 2)
    # (C lines 9734-9768).
    # OpenMP: parallel for schedule(static) over j (C line 9734)
    rows_nb = accel.USE_NUMBA and nonlimber_radial_rows_numba(  # the Numba kernel of the loop below (accel.py)
        nchi, nlens, nsrc, chi_min, dlnchi, real_coverH0, zlo, zhi, int(1 == include_RSD_GS), x, fx)
    for j in range(0 if rows_nb else nchi):
        x[j] = chi_min * math.exp(dlnchi * j)
        chi = x[j]/real_coverH0
        a = cosmo3D.a_chi(chi)
        z = 1. / a - 1.
        hoverh0_a = cosmo3D.hoverh0(a)
        fK = chi
        growfac_a = cosmo3D.growfac_all(a)
        D = growfac_a.D
        f = growfac_a.f
        for i in range(nlens):
            if z < zlo[i] or z > zhi[i]:
                fx[i, 0, j] = 0.
                fx[i, 1, j] = 0.
                fx[i, 2, j] = 0.
            else:
                pf = redshift_spline.nz_lens_photoz(z, i)
                WM = radial_weights.W_mag(a, fK, i)
                fx[i, 0, j] = chi*pf*D*hoverh0_a*bias.gb1(z, i)
                fx[i, 1, j] = -chi*pf*D*hoverh0_a*f if (1 == include_RSD_GS) else 0.0
                fx[i, 2, j] = (WM/fK/(real_coverH0*real_coverH0))*D  # [Mpc^-2]
        for js in range(nsrc):
            i = nlens + js
            WK = radial_weights.W_kappa(a, fK, js)
            WS = radial_weights.W_source(a, js, hoverh0_a)
            C1 = IA.IA_A1_Z1(a, D, js)
            fx[i, 0, j] = 0.
            fx[i, 1, j] = 0.
            fx[i, 2, j] = ((WK - WS*C1)/fK/(real_coverH0*real_coverH0))*D  # [Mpc^-2]

    # The FFT sizes per slot (C lines 9770-9786).
    Nmax = 0
    N = np.empty((SIZE2, 3), dtype=np.int32)  # uninitialized in C
    for j in range(SIZE2):
        N[j, 0] = cfg[j].N_pad
        N[j, 1] = nchi
        # FFT-friendly even size: only prime factors 2, 3, 5, 7, so FFTW
        # uses its fast small-radix codelets; the extra elements are
        # zero-padded in cfftlog_ells_p1 and do not affect the result
        raw = 2*int(N[j, 0]) + int(N[j, 1])  # long
        if raw % 2: raw += 1
        N[j, 2] = int(next_fft_size(raw))
        if N[j, 2] % 2:
            N[j, 2] = int(next_fft_size(int(N[j, 2]) + 1))
        if N[j, 2] > Nmax:
            Nmax = int(N[j, 2])

    # Per-(row, slot) activity mask: most slots hold identically zero
    # kernels (see the fx assembly above), and cfftlog would transform
    # zeros. Lens rows: density always; RSD only when include_RSD_GS;
    # magnification only when some gbmag != 0 (the kernel is nonzero
    # either way, but the Cl sum multiplies it by bmag). Source rows:
    # the combined lensing + IA kernel lives in slot 2 alone.
    # (C lines 9788-9810)
    gs_bmag_zero = 1
    for i in range(nlens):
        if bias.gbmag(0., i) != 0:
            gs_bmag_zero = 0
    active = basics.malloc2d_int(SIZE1, SIZE2)
    for i in range(nlens):
        active[i, 0] = 1
        active[i, 1] = 1 if (1 == include_RSD_GS) else 0
        active[i, 2] = 1 if (0 == gs_bmag_zero) else 0
    for js in range(nsrc):
        active[nlens + js, 0] = 0
        active[nlens + js, 1] = 0
        active[nlens + js, 2] = 1

    # The forward transforms, once (C lines 9812-9826).
    # The buffer as complex numbers, as C_cl_tomo_core allocates it (complex.h comes before fftw3.h).
    toutfwd = basics.malloc2d_fftwc(SIZE1*SIZE2, Nmax//2+1).view(np.complex128)[:, :, 0]

    eta_m = basics.malloc2d(SIZE2, Nmax//2+1)

    cfftlog_ells_p1(x,
                    fx,
                    nchi,
                    cfg,
                    toutfwd,
                    eta_m,
                    N,
                    Nmax,
                    active,
                    SIZE1,
                    SIZE2)

    # The runs checked (C lines 9828-9836).
    BLOCK = 16
    for r in range(nruns):
        if (runs[2*r] < 0 or runs[2*r+1] > LNL or runs[2*r+1] <= runs[2*r] or
                runs[2*r+1] - runs[2*r] > BLOCK or
                (r > 0 and runs[2*r] < runs[2*r-1])):
            log.log_fatal("bad multipole run %d: [%d, %d)", r, runs[2*r], runs[2*r+1])
            raise SystemExit(1)

    # The per-block tables, the pivots, and the convergence flags (C lines 9837-9859).
    PK = basics.malloc3d(structs.redshift.clustering_nbin, BLOCK,
                         nchi)  # per lens bin (pivot spectrum)
    # FKEM pivot per lens bin, as in C_cl_tomo (see the note there);
    # COSMO2D_FKEM_PIVOT_Z0 selects the z = 0 anchor instead.
    apivL = np.empty(structs.redshift.clustering_nbin)    # uninitialized in C
    invgf2L = np.empty(structs.redshift.clustering_nbin)  # uninitialized in C
    for i in range(structs.redshift.clustering_nbin):
        if COSMO2D_FKEM_PIVOT_Z0:  # #ifdef COSMO2D_FKEM_PIVOT_Z0 (not defined in the build)
            apivL[i] = 1.0
        else:
            apivL[i] = 1.0/(1.0 + redshift_spline.zmean(i))
        gfp = cosmo3D.growfac(apivL[i])
        invgf2L[i] = 1.0/(gfp*gfp)
    IY2 = basics.malloc2d(BLOCK, nchi)  # 1/y^2
    converged = np.empty(NSIZE, dtype=np.int32)  # per lens-source pair
    row_done = np.empty(SIZE1, dtype=np.int32)   # per radial row: every pair using it converged
    for nz in range(NSIZE):
        converged[nz] = 0
        LMAX[nz] = LNL
    all_done = 0
    if accel.USE_NUMBA:  # the pairs' bins and the lens bins' magnification bias, for the kernels below
        zl_of = np.array([redshift_spline.ZL(nz) for nz in range(NSIZE)], dtype=np.int64)
        zs_of = np.array([redshift_spline.ZS(nz) for nz in range(NSIZE)], dtype=np.int64)
        bmag_of = np.array([bias.gbmag(0., zl) for zl in range(nlens)])

    # The runs (C lines 9861-9960).
    r = 0
    while r < nruns and not all_done:
        ks = int(runs[2*r])
        ke = int(runs[2*r+1])

        # The rows still in use (C lines 9866-9874).
        for i in range(SIZE1):
            row_done[i] = 1
        for nz in range(NSIZE):
            if not converged[nz]:
                row_done[redshift_spline.ZL(nz)] = 0
                row_done[nlens + redshift_spline.ZS(nz)] = 0

        # The inverse transforms of the run (C lines 9876-9891).
        cfftlog_ells_p2(x,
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
                        SIZE1,
                        SIZE2)

        if accel.USE_NUMBA:  # the Numba kernels of the three loops below (accel.py)
            _C_gs_tomo_core_pk_nb(structs.redshift.clustering_nbin, ks, ke, nchi, y[0], real_coverH0, apivL, invgf2L,
                                  PK, IY2, cosmo3D.p_lin_args())
            _C_gs_tomo_core_sum_nb(NSIZE, ks, ke, nchi, nlens, zl_of, zs_of, bmag_of, converged, Fy, PK, IY2, dlnk,
                                   CLnl, CLlin, Cl)
        else:
            # y does not depend on the row, so P_lin is evaluated once per
            # (lens bin, l, q) and shared by every source pair of that lens bin
            # (the pivot spectrum differs per lens bin).
            # (C lines 9893-9912)
            # OpenMP: parallel for collapse(2) schedule(static) over (k, q) (C line 9896)
            for k in range(ks, ke):
                for q in range(nchi):
                    ty = y[0, k, q]
                    IY2[k-ks, q] = 1.0/(ty*ty)
            # OpenMP: parallel for collapse(3) schedule(static) over (zl, k, q) (C line 9903)
            for zl in range(structs.redshift.clustering_nbin):
                for k in range(ks, ke):
                    for q in range(nchi):
                        k1cH0 = y[0, k, q]*real_coverH0
                        PK[zl, k-ks, q] = ((k1cH0*k1cH0*k1cH0) *
                                           cosmo3D.p_lin(k1cH0, apivL[zl])*invgf2L[zl])

            # The FFTLog term of each pair, plus the two Limber terms (C lines 9914-9941).
            # OpenMP: parallel for collapse(2) schedule(static) over (nz, k) (C line 9914)
            for nz in range(NSIZE):
                for k in range(ks, ke):
                    if converged[nz]: continue
                    if k < 2:  # spin-2: C_gs(l < 2) = 0
                        Cl[nz, k] = 0.0
                        continue
                    zl = redshift_spline.ZL(nz)
                    zs = redshift_spline.ZS(nz)
                    bmag = bias.gbmag(0., zl)
                    lp = k*(k + 1.)
                    ep2x = math.sqrt((k - 1.)*k*(k + 1.)*(k + 2.))
                    fd = Fy[zl, 0, k]   # restrict
                    fr = Fy[zl, 1, k]   # restrict
                    fm = Fy[zl, 2, k]   # restrict
                    fs = Fy[nlens + zs, 2, k]  # restrict
                    pk = PK[zl, k-ks]   # restrict
                    iy2 = IY2[k-ks]     # restrict
                    sum = 0.0
                    # OpenMP: simd reduction(+:sum) (C line 9934); the C may add in vector lanes, the Python adds in
                    # order, so the last bits may differ
                    for q in range(nchi):
                        FL = fd[q] + fr[q] + bmag*lp*fm[q]*iy2[q]
                        sum += FL*fs[q]*iy2[q]*pk[q]
                    Cl[nz, k] = ep2x*sum*dlnk*2./math.pi + CLnl[nz, k] - CLlin[nz, k]

        # check convergence (C lines 9943-9955)
        for nz in range(NSIZE):
            if converged[nz]: continue
            L = ke - 1
            denom = CLnl[nz, L]
            if abs(denom) > 1e-300:
                dev = Cl[nz, L] / denom - 1.0
                if math.isfinite(dev) and abs(dev) < tol:
                    converged[nz] = 1
                    LMAX[nz] = ke

        # (C lines 9956-9959)
        all_done = 1
        for nz in range(NSIZE):
            if not converged[nz]: all_done = 0
        r += 1

    # (C lines 9962-9967)
    # free(active), free(toutfwd), free(eta_m), free(PK), free(IY2): nothing in Python
    active = None
    toutfwd = None
    eta_m = None
    PK = None
    IY2 = None
    return CLnl


@accel.njit_inline
def _nonlimber_lens_rows_nb(j, nlens, chi, a, z, fK, D, f, hoverh0_a, real_coverH0, zlo, zhi, rsd, fx, Omega_m,
                            nzl_args, gl_args, b_args):
    """The lens rows of C_gs_tomo_core's and C_cl_tomo_core's radial kernels at chi node j (density, RSD,
    magnification), through the twins, in the plain loops' operations; inlined into the kernels below."""
    for i in range(nlens):
        if z < zlo[i] or z > zhi[i]:
            fx[i, 0, j] = 0.
            fx[i, 1, j] = 0.
            fx[i, 2, j] = 0.
        else:
            pf = redshift_spline._nz_lens_photoz_nb(z, i, nzl_args)
            WM = radial_weights._W_mag_nb(a, fK, i, Omega_m, gl_args)
            fx[i, 0, j] = chi*pf*D*hoverh0_a*bias._gb1_nb(z, i, b_args)
            fx[i, 1, j] = -chi*pf*D*hoverh0_a*f if (1 == rsd) else 0.0
            fx[i, 2, j] = (WM/fK/(real_coverH0*real_coverH0))*D  # [Mpc^-2]


@accel.njit
def _nonlimber_radial_rows_nb(nchi, nlens, nsrc, chi_min, dlnchi, real_coverH0, zlo, zhi, rsd, x, fx, Omega_m,
                              a_args, chi_args, g_args, nzl_args, gl_args, b_args, nzs_args, gt_args, ia_args,
                              with_sources):
    """Numba kernel of the loop over the chi grid that fills x and the radial kernels fx of C_gs_tomo_core (lens and
    source rows; with_sources) and C_cl_tomo_core (lens rows; nsrc 0), with a_chi, hoverh0, growfac_all, and the
    radial weights through their twins, in the plain loops' operations.

    Parameters: nchi, nlens, nsrc; chi_min, dlnchi, real_coverH0; zlo, zhi [nlens]: the Limber lens ranges; rsd (0
        or 1); x [nchi], fx [nlens+nsrc][3][nchi], written; Omega_m; the twins' arguments (cosmo3D.a_chi_args,
        chi_args, f_growth_args; redshift_spline.nz_lens_photoz_args, g_lens_args; bias.bias_args; for the source
        rows nz_source_photoz_args, g_tomo_args, IA.IA_args, else any tuples of those types, unused).
    Returns: True, or False when a scale factor is outside (0, 1), the radial weights' fatal error (the caller then
        runs the plain loop, which reports it).
    """
    for j in range(nchi):
        x[j] = chi_min * math.exp(dlnchi * j)
        chi = x[j]/real_coverH0
        a = cosmo3D._a_chi_nb(chi, a_args)
        if not (a > 0) or not (a < 1):
            return False
        z = 1. / a - 1.
        hoverh0_a = cosmo3D._hoverh0_nb(a, chi_args)
        fK = chi
        D, f = cosmo3D._norm_growfac_all_nb(a, True, g_args)
        _nonlimber_lens_rows_nb(j, nlens, chi, a, z, fK, D, f, hoverh0_a, real_coverH0, zlo, zhi, rsd, fx, Omega_m,
                                nzl_args, gl_args, b_args)
        if with_sources:
            for js in range(nsrc):
                i = nlens + js
                WK = radial_weights._W_kappa_nb(a, fK, js, Omega_m, gt_args)
                WS = radial_weights._W_source_nb(a, js, hoverh0_a, nzs_args)
                C1 = IA._IA_A1_Z1_nb(a, D, js, ia_args)
                fx[i, 0, j] = 0.
                fx[i, 1, j] = 0.
                fx[i, 2, j] = ((WK - WS*C1)/fK/(real_coverH0*real_coverH0))*D  # [Mpc^-2]
    return True


def nonlimber_radial_rows_numba(nchi: int, nlens: int, nsrc: int, chi_min: float, dlnchi: float, real_coverH0: float,
                                zlo: np.ndarray, zhi: np.ndarray, rsd: int, x: np.ndarray, fx: np.ndarray) -> bool:
    """Not in the C: x and fx of C_gs_tomo_core (nsrc > 0) or C_cl_tomo_core (nsrc = 0) through
    _nonlimber_radial_rows_nb, or False when the twins do not cover the models (the Akima n(z), a bias model other
    than b1 per bin or as a power law, the IA_NLA_LF amplitude) or a scale factor is out of range; the caller then runs
    its plain loop. The source tables are not touched when nsrc = 0 (the lens tables' arguments stand in, unused)."""
    nzl_args = redshift_spline.nz_lens_photoz_args()
    b_args = bias.bias_args()
    if nzl_args is None or b_args is None:
        return False
    gl_args = redshift_spline.g_lens_args()
    if nsrc > 0:
        nzs_args = redshift_spline.nz_source_photoz_args()
        ia_args = IA.IA_args()
        if nzs_args is None or ia_args is None:
            return False
        gt_args = redshift_spline.g_tomo_args()
    else:  # placeholders of the right types, never read
        nzs_args = (nzl_args[0], nzl_args[1], nzl_args[2], nzl_args[3], nzl_args[4])
        gt_args = gl_args
        ia_args = (0, np.zeros((1, 1)), 1.0, 0.0, 0.0)
    return _nonlimber_radial_rows_nb(nchi, nlens, nsrc, chi_min, dlnchi, real_coverH0, zlo, zhi, rsd, x, fx,
                                     float(structs.cosmology.Omega_m), cosmo3D.a_chi_args(), cosmo3D.chi_args(),
                                     cosmo3D.f_growth_args(), nzl_args, gl_args, b_args, nzs_args, gt_args, ia_args,
                                     nsrc > 0)


@accel.njit
def _C_gs_tomo_core_pk_nb(nlens, ks, ke, nchi, y0, real_coverH0, apivL, invgf2L, PK, IY2, plin_args):
    """Numba kernel of C_gs_tomo_core's loops over the block's multipoles that fill 1/y^2 and the pivot spectrum
    times k^3 (P_lin through its twin), in their operations.

    Parameters: nlens; ks, ke: the block; nchi; y0 [LNL][nchi], y of row 0; real_coverH0; apivL, invgf2L [nlens];
        PK [nlens][BLOCK][>=nchi], IY2 [BLOCK][>=nchi], written; plin_args: cosmo3D.p_lin_args().
    Returns: nothing.
    """
    # The wavenumber half of p_lin's read (the logarithm, the cell, the fraction) and k^3 are the same for every
    # lens bin: computed once per (multipole, node); each bin then does its bilinear read and exponential, in
    # p_lin's operations.
    lnPL, nk, nz, log10k_min, log10k_inv_dx, nseg, seg_start, seg_xmin, seg_inv_dx, coverH0 = plin_args
    c3 = coverH0 * coverH0 * coverH0
    for k in range(ks, ke):
        for q in range(nchi):
            ty = y0[k, q]
            IY2[k-ks, q] = 1.0/(ty*ty)
    k3 = np.empty(nchi)
    dxs = np.empty(nchi)
    cell = np.empty(nchi, dtype=np.int64)
    for k in range(ks, ke):
        for q in range(nchi):
            k1cH0 = y0[k, q]*real_coverH0
            k3[q] = k1cH0*k1cH0*k1cH0
            log10k = math.log10(k1cH0 / coverH0)
            i = int((log10k - log10k_min) * log10k_inv_dx)
            if i < 0:
                i = 0
            if i > nk - 2:
                i = nk - 2
            xi = lnPL[i, nz]
            xi1 = lnPL[i+1, nz]
            dxs[q] = (log10k - xi) / (xi1 - xi)
            cell[q] = i
        for zl in range(nlens):
            z = 1.0 / apivL[zl] - 1.0
            j = cosmo3D._piecewise_index_nb(z, nseg, seg_start, seg_xmin, seg_inv_dx, nz)
            zj = lnPL[nk, j]
            zj1 = lnPL[nk, j+1]
            dy = (z - zj) / (zj1 - zj)
            g = invgf2L[zl]
            for q in range(nchi):
                i = cell[q]
                dx = dxs[q]
                out_lnP = ((1-dx)*(1-dy) * lnPL[i, j]
                           + (1-dx)*dy * lnPL[i, j+1]
                           + dx*(1-dy) * lnPL[i+1, j]
                           + dx*dy * lnPL[i+1, j+1])
                PK[zl, k-ks, q] = (k3[q] * (math.exp(out_lnP) / c3))*g


@accel.njit
def _C_gs_tomo_core_sum_nb(NSIZE, ks, ke, nchi, nlens, zl_of, zs_of, bmag_of, converged, Fy, PK, IY2, dlnk, CLnl,
                           CLlin, Cl):
    """Numba kernel of C_gs_tomo_core's loop over (pair, multipole) of the block: the FFTLog sum over q in increasing
    q, plus the two Limber terms, in the plain loop's operations. Each sum in two passes: the terms into a work row by
    the plain loop's operations, then added in increasing q.

    Parameters: NSIZE, ks, ke, nchi, nlens; zl_of, zs_of [NSIZE]: ZL and ZS of each pair; bmag_of [nlens]:
        gbmag(0, zl); converged [NSIZE]; Fy [SIZE1][3][LNL][>=nchi]; PK, IY2: from _C_gs_tomo_core_pk_nb; dlnk;
        CLnl, CLlin [NSIZE][LNL]; Cl [NSIZE][>=LNL], written for the pairs not converged.
    Returns: nothing.
    """
    term = np.empty(max(nchi, 1))
    for nz in range(NSIZE):
        for k in range(ks, ke):
            if converged[nz]:
                continue
            if k < 2:
                Cl[nz, k] = 0.0
                continue
            zl = zl_of[nz]
            zs = zs_of[nz]
            bmag = bmag_of[zl]
            lp = k*(k + 1.)
            ep2x = math.sqrt((k - 1.)*k*(k + 1.)*(k + 2.))
            for q in range(nchi):
                iy2 = IY2[k-ks, q]
                FL = Fy[zl, 0, k, q] + Fy[zl, 1, k, q] + bmag*lp*Fy[zl, 2, k, q]*iy2
                term[q] = FL*Fy[nlens + zs, 2, k, q]*iy2*PK[zl, k-ks, q]
            sum = 0.0
            for q in range(nchi):
                sum += term[q]
            Cl[nz, k] = ep2x*sum*dlnk*2./math.pi + CLnl[nz, k] - CLlin[nz, k]


# ---------------------------------------------------------------------------
# (C lines 9969-9970)
# ---------------------------------------------------------------------------

# Static locals (C lines 9979-9980).
_C_gs_tomo_lnell = None
_C_gs_tomo_lnell_n = 0


def C_gs_tomo(Cl: np.ndarray, tol: float) -> None:
    """The non-Limber C_l^gs of every lens-source pair at l = 0..LMAX_NOLIMBER-1, in blocks of 16, with the Limber
    values from each pair's freeze point on.

    Translates: cosmolike/cosmo2D.c#C_gs_tomo (3ab49b0)

    Parameters:
      Cl  - output [ggl_Npowerspectra][>= LMAX_NOLIMBER], indexed Cl[nz][l];
            pair nz is (ZL(nz), ZS(nz)); Cl[nz][0] = Cl[nz][1] = 0 (spin 2)
      tol - early-exit tolerance (w_gammat_tomo passes 0.01); tol <= 0
            disables the exit, so every pair runs through LMAX_NOLIMBER - 1
            (the reference path for debugging)

    Returns:
      nothing; the result is written into Cl
    """
    global _C_gs_tomo_lnell, _C_gs_tomo_lnell_n

    # The ln(l) table of the Limber continuation (C lines 9976-9988).
    LNL = structs.limits.LMAX_NOLIMBER
    NSIZE = structs.tomo.ggl_Npowerspectra
    BLOCK = 16  # C_gs_tomo_core's per-block arrays
    if _C_gs_tomo_lnell is None or _C_gs_tomo_lnell_n != LNL:
        # free(lnell): nothing in Python
        _C_gs_tomo_lnell = basics.malloc1d(LNL)
        for l in range(LNL):
            _C_gs_tomo_lnell[l] = math.log(float(l)) if (l > 0) else 0.0
        _C_gs_tomo_lnell_n = LNL
    lnell = _C_gs_tomo_lnell

    # The runs: blocks of 16 multipoles from 0 to LMAX_NOLIMBER - 1 (C lines 9989-9996).
    nruns = int((LNL + BLOCK - 1)/BLOCK)  # C's int division (both operands positive)
    runs = np.empty(2*nruns, dtype=np.int32)  # uninitialized in C
    for r in range(nruns):
        runs[2*r] = r*BLOCK
        runs[2*r+1] = (r + 1)*BLOCK if ((r + 1)*BLOCK < LNL) else LNL
    LMAX = np.empty(NSIZE, dtype=np.int32)  # uninitialized in C; C_gs_tomo_core writes it
    CLnl = C_gs_tomo_core(Cl, LMAX, tol, runs, nruns)

    # Limber continuation of converged pairs: the same values the Limber path
    # of w_gammat_tomo writes (batch below LMIN_tab, table above). The
    # table is built here, single-threaded, before the parallel region reads
    # it.
    # (C lines 9998-10012)
    C_gs_tomo_limber(float(structs.limits.LMIN_tab) + 1, redshift_spline.ZL(0), redshift_spline.ZS(0))  # (void)
    # OpenMP: parallel for schedule(static) over nz (C line 10003)
    for nz in range(NSIZE):
        lo = int(LMAX[nz]) if (LMAX[nz] > structs.limits.LMIN_tab) else structs.limits.LMIN_tab
        k = int(LMAX[nz])
        while k < lo and k < LNL:
            Cl[nz, k] = CLnl[nz, k]
            k += 1
        if lo < LNL:
            C_gs_tomo_limber_fill(nz, lo, LNL, lnell, Cl[nz])


# ---------------------------------------------------------------------------
# Galaxy-galaxy lensing C_l^gs at arbitrary multipoles, with the non-Limber
# correction below limits.LMAX_NOLIMBER. The Fourier-space data vectors call
# it (generic_interface.hpp, like.adopt_limber[LIMBER_GS] = 0): their
# multipoles like.ell are band centers, not integers.
#
# At a band center l this function returns the exact Limber value at l plus
# the non-Limber correction interpolated linearly between the two integers
# around l:
#
#   C(l)  = C^limber(l) + (1 - t)*dC(l0) + t*dC(l0 + 1)
#   dC(n) = C^nonlimber(n) - C^limber(n),   l0 = floor(l),  t = l - l0
#
# Everything is computed at the multipoles it is needed, never tabulated:
# C^limber at the band centers (C_gs_tomo_limber_nointerp_ells), and
# C^nonlimber and C^limber at the integers l0, l0 + 1 only, through
# C_gs_tomo_core (its Limber P_delta values there are exact too).
#
# No early exit: the core runs with tol = 0, so every pair gets its exact
# dC at every needed integer (see C_gg_tomo_ells for why: the real-space
# early exit is a truncation error that the band centers see).
#
# Example: l = 35.4 gives l0 = 35, t = 0.4 and
#   C(35.4) = C^limber(35.4) + 0.6*dC(35) + 0.4*dC(36).
#
# Band centers with l < 2 (C^gs vanishes at l = 0, 1 for a spin-2 field)
# or l >= LMAX_NOLIMBER - 1 keep the Limber value.
# (C lines 10015-10051)
# ---------------------------------------------------------------------------
def C_gs_tomo_ells(ells: np.ndarray, nell: int, NSIZE: int, out: np.ndarray) -> None:
    """C_l^gs at band centers: the Limber value at l plus the non-Limber correction interpolated linearly between
    floor(l) and floor(l) + 1.

    Translates: cosmolike/cosmo2D.c#C_gs_tomo_ells (3ab49b0)

    Parameters:
      ells  - multipole values, length nell (band centers; need not be integers)
      nell  - number of multipole values
      NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
      out   - output [NSIZE][nell], indexed out[nz][i]; pair nz is (ZL(nz), ZS(nz))

    Returns:
      nothing; the result is written into out
    """
    # The Limber values at the band centers (C lines 10059-10061).
    LNL = structs.limits.LMAX_NOLIMBER
    BLOCK = 16  # C_gs_tomo_core's per-block arrays
    C_gs_tomo_limber_nointerp_ells(ells, nell, NSIZE, out)

    # the integers next to every corrected band center, as runs of
    # consecutive multipoles no longer than a block
    # (C lines 10063-10092)
    need = np.empty(LNL, dtype=np.int32)  # uninitialized in C
    for l in range(LNL):
        need[l] = 0
    for i in range(nell):
        if ells[i] >= 2.0 and ells[i] < LNL - 1.0:
            l0 = int(math.floor(ells[i]))
            need[l0] = 1
            need[l0 + 1] = 1
    runs = np.empty(2*LNL, dtype=np.int32)  # uninitialized in C
    nruns = 0
    for l in range(LNL):
        if not need[l]: continue
        if (nruns > 0 and runs[2*nruns-1] == l and
                runs[2*nruns-1] - runs[2*nruns-2] < BLOCK):
            runs[2*nruns-1] = l + 1  # extends the open run
        else:
            runs[2*nruns] = l
            runs[2*nruns+1] = l + 1
            nruns += 1
    if 0 == nruns:
        return

    # The non-Limber and Limber C_l at those integers, no early exit (C lines 10094-10096).
    Cnl = basics.malloc2d(NSIZE, LNL)
    LMAX = np.empty(NSIZE, dtype=np.int32)  # uninitialized in C; C_gs_tomo_core writes it
    CLnl = C_gs_tomo_core(Cnl, LMAX, 0.0, runs, nruns)

    # The correction, interpolated between the two integers (C lines 10098-10112).
    for nz in range(NSIZE):
        for i in range(nell):
            if ells[i] >= 2.0 and ells[i] < LNL - 1.0:
                l0 = int(math.floor(ells[i]))
                t = ells[i] - l0
                # (tol = 0: no pair freezes, LMAX[nz] = LMAX_NOLIMBER)
                d0 = (Cnl[nz, l0] - CLnl[nz, l0]) if (l0 < LMAX[nz]) else 0.0
                d1 = (Cnl[nz, l0 + 1] - CLnl[nz, l0 + 1]) if (l0 + 1 < LMAX[nz]) else 0.0
                out[nz, i] += (1.0 - t)*d0 + t*d1
    # free(Cnl): nothing in Python
    Cnl = None
