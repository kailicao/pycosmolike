"""The radial ingredients of the covariance and the Limber angular spectra of every pair of catalog fields: readers of
the matter power for rows of wavenumbers at one scale factor; the lensing efficiency and the field windows; the
radial snapshot (`radial_cov`) on Gauss-Legendre nodes for Limber or on uniform ln(chi) samples for FFTLog; and the
all-pairs Limber spectra.

Translates cosmolike/covariances/spectra_cov.c and its header spectra_cov.h (cocoa-cosmolike-core, 3ab49b0). The
header's one definition, the struct `radial_cov`, is a class first in the module; the contracts of the public
functions (header lines 21-117) are in the docstrings. The SIMDe vectors (v2d, two doubles) go through `simde.py`
by the C names; the OpenMP pragmas are comments, and the loops run in order. C's pointer tables (`const double*
const* k`, `double*** window`) are 2D and 3D arrays or lists of rows; `log10s+start` is the slice of rows
`log10s[start:]`, `k[0]+start` the view `k[0][start:]`, `slice + 2*i` the view `slice[2*i:]`; a `restrict` pointer
is a plain row reference. GSL goes through `gsl.py` by the C names.
"""

import math

import numpy as np

from pycosmolike.legacy import accel, gsl, log, simde
from pycosmolike.legacy.cosmolike import IA, basics, bias, cosmo3D, radial_weights, redshift_spline, structs
from pycosmolike.legacy.cosmolike.covariances import perturbation_cov


# ---------------------------------------------------------------------------
# The header's content (header lines 8-19)
# ---------------------------------------------------------------------------

class radial_cov:
    """A snapshot of the radial inputs to a covariance calculation. Distances and the dchi quadrature weights are in
    c/H0; every window is in (c/H0)^-1. Field order is lenses, then sources. No data-vector exclusion or scale cut is
    applied to these fields. Window roles a field does not use stay zero: lens window[2] always, source window[2]
    without IA.

    Translates: cosmolike/covariances/spectra_cov.h#radial_cov (3ab49b0)
    """

    def __init__(self) -> None:
        self.nnode: int = 0                         # number of common radial samples (nodes)
        self.nlens: int = 0                         # number of lens fields
        self.nsource: int = 0                       # number of source fields
        self.geometry: np.ndarray | None = None     # double** [4][node]: a, chi, f_K, positive dchi weight
        self.window: np.ndarray | None = None       # double*** [3][field][node]: density, lensing/magnification, NLA


# ---------------------------------------------------------------------------
# SIMD vocabulary for the vector loops below.
#
# SIMD (single instruction, multiple data) applies one operation to several
# numbers at once. A v2d holds two doubles side by side; each position is a
# lane, numbered 0 and 1. Every call below acts on lane 0 and on lane 1
# separately: no call in this file moves a value from one lane to the
# other. The efficiency loop puts the two cumulative integrals A and B in
# the lanes; the spectrum loop puts two independent field-pair spectra
# there. Vector variables carry a v prefix.
#
# simde_mm_setzero_pd() sets both lanes to 0.0; simde_mm_set1_pd(x) copies
# x into both lanes; simde_mm_set_pd(high, low) puts its last argument in
# lane 0 and its first in lane 1. simde_mm_add_pd and simde_mm_mul_pd add
# or multiply lane by lane, rounding each result once.
# simde_mm_storeu_pd(p, v) writes lane 0 to p[0] and lane 1 to p[1]; the
# u (unaligned) form accepts any address, not only multiples of 16 bytes,
# but p[0] and p[1] must both exist.
#
# simde_mm_fmadd_pd(a, b, c) returns a*b + c in each lane. On arm64 (NEON)
# and on x86 builds with FMA enabled it is one fused instruction: the exact
# product is added to c and the sum is rounded once. Without such an
# instruction SIMDe multiplies and then adds, rounding twice. The scalar
# examples below write this step as fma(a, b, c).
# typedef simde__m128d v2d (C lines 45-70): an alias of a 2-element array, for hints.
# ---------------------------------------------------------------------------
v2d = np.ndarray


# ============================================================================
# [SECTION] MATTER POWER FOR INDEPENDENT WAVENUMBER ROWS
# ============================================================================


# ---------------------------------------------------------------------------
# Read matter power for independent rows of wavenumbers at one scale factor.
#
# In a trispectrum integral, each row represents a pair K,Q. Its columns
# contain |K+Q| at the sampled relative angles. Every sample has the same
# redshift, so the core reader (p_lin_at_a or Pdelta_at_a) locates the
# redshift interpolation bracket once per row and repeats only the
# wavenumber half of its bilinear interpolation for each sample. Different
# rows only read the initialized cosmology tables and write separate
# outputs; they can therefore be assigned to different workers.
#
# The existing reader still performs every interpolation. This changes
# neither the power model nor its arithmetic, and introduces no cache or
# reduction.
#
# Call outside an OpenMP region, after initializing the core power tables.
# (C lines 79-104)
# ---------------------------------------------------------------------------
def power_rows_cov(a: float, nrow: int, ncol: int, k: np.ndarray, linear: int, power: np.ndarray) -> None:
    """Read matter power for independent rows of wavenumbers at one scale factor: power[row][m] = P(k[row][m], a),
    linear (p_lin_at_a) or the core's run-mode nonlinear power (Pdelta_at_a). Inputs and outputs have shape
    [nrow][ncol], in core c/H0 units, and cannot overlap; no table is changed. Call outside an OpenMP region.

    Translates: cosmolike/covariances/spectra_cov.c#power_rows_cov (3ab49b0)

    Parameters:
        a: scale factor shared by every sample.
        nrow: number of independent rows, at least 1.
        ncol: samples per row, at least 1.
        k: [nrow][ncol] positive wavenumbers in (c/H0)^-1 (a 2D array or a list of rows).
        linear: nonzero: linear p_lin(k,a); zero: the core's run-mode Pdelta(k,a), nonlinear unless the run mode is
            "linear".
        power: [nrow][ncol], written: caller-owned output in (c/H0)^3, not overlapping k.
    Returns: nothing; the result is written into power.
    """
    # Invalid sizes stop the program (C lines 114-118).
    if (nrow < 1
            or ncol < 1):
        log.log_fatal("power_rows_cov needs positive row and column counts")
        raise SystemExit(1)

    # The nonlinear reader shares the core's run-mode latch (cosmo3D.c,
    # pdelta_dispatch): a static that the first Pdelta-family call writes
    # when the run mode is "linear". On the production path this function
    # can be that first call, so touch the dispatch serially here; the
    # workers below then only read it. The linear reader is stateless, and
    # one extra sample costs nothing.
    # (C lines 120-130; (void) discards the values)
    if linear:
        cosmo3D.p_lin(k[0][0], a)
    else:
        cosmo3D.Pdelta(k[0][0], a)

    # One iteration fills one complete output row at the common redshift.
    # A row depends on no other row, so no synchronization is needed and no
    # value depends on the number of workers; the static schedule gives each
    # worker a contiguous block of rows.
    # (C lines 132-135)
    # OpenMP: parallel for over row, schedule(static) (C line 136)
    for row in range(nrow):
        if linear:
            cosmo3D.p_lin_at_a(a, k[row], ncol, power[row])
        else:
            cosmo3D.Pdelta_at_a(a, k[row], ncol, power[row])


# ---------------------------------------------------------------------------
# Locate the z bracket on the core's piecewise-uniform redshift grid.
#
# Verbatim copy of the core's piecewise_index (cosmo3D.c): that helper is
# file-local (static) there, so it cannot be linked from this module.
# Keep the two copies identical.
# (C lines 147-157)
# ---------------------------------------------------------------------------
def piecewise_index(q: float, nseg: int, start: np.ndarray, len: np.ndarray, xmin: np.ndarray, inv_dx: np.ndarray,
                    n_total: int) -> int:
    """The bracket j with grid[j] <= q < grid[j+1] on the core's piecewise-uniform redshift grid, clamped to
    [0, n_total-2] (static inline in C; a copy of cosmo3D.c's piecewise_index).

    Translates: cosmolike/covariances/spectra_cov.c#piecewise_index (3ab49b0)

    Parameters:
        q: query value on the grid axis.
        nseg: number of piecewise-uniform segments.
        start: first grid index of each segment (length nseg).
        len: number of grid points of each segment (not read by the lookup).
        xmin: first grid value of each segment.
        inv_dx: inverse grid spacing of each segment.
        n_total: total number of grid points.
    Returns: the bracket index j, clamped to [0, n_total-2].
    """
    # Pick the segment: q is in segment s if q is in [xmin[s], xmin[s+1]).
    # Linear scan is fine for nseg <= ~10 (branch-predicted, all in L1).
    # (C lines 166-169)
    s = 0
    while s < nseg - 1 and q >= xmin[s+1]: s += 1

    # Direct index within segment s (C lines 171-172).
    j = int(start[s]) + int((q - xmin[s]) * inv_dx[s])

    # Clamp to valid bilinear bracket range (C lines 174-177).
    if j < 0:             j = 0
    if j > n_total - 2:   j = n_total - 2
    return j


# ---------------------------------------------------------------------------
# Read linear matter power for rows of base-10 LOG wavenumbers plus a shift.
#
# The connected-covariance angle integrals read P_lin at the internal
# momentum |K+Q| for every (pair, angle) sample. Under Limber that grid is
# the same at every radial shell up to one overall factor: the wavenumber
# of sample m at a shell with transverse distance f_K is
# k[m] = magnitude[m]/f_K, with magnitude fixed in multipole units. The
# standard reader (p_lin_at_a, cosmo3D.c) computes log10(k/coverH0) for
# every sample, and that logarithm heads each sample's dependency chain:
# its result is the table index, so the four table loads and everything
# after them wait on it. On the shared grid the logarithm is
# shift-invariant,
#
#   log10(magnitude/f_K/coverH0) = log10(magnitude)
#                                  - log10(f_K) - log10(coverH0),
#
# so the caller takes log10(magnitude) once for the whole run and this
# reader adds one scalar per call. Removing the per-sample log10 roughly
# halves the read on the production |K+Q| grid. The exp that restores P
# from the stored lnP stays: its latency hides under the next sample's
# table loads, so removing it buys about one percent.
#
# The z half of the bilinear read is also a call constant: one bracket j
# and one weight dy serve every sample. Collapsing it once per call into
# a slice, lnP_a[i] = (1-dy) lnPL[i][j] + dy lnPL[i][j+1], turns each
# sample's read from six loads spread over two rows of the large lnPL
# table (four lnP corners plus the two stored axis values) into four
# loads of 32 contiguous bytes of a small array: the slice interleaves
# each column's axis value and z-interpolated lnP, holds
# 2 * lnPL_nk doubles (about 190 KB at the production refinement), and
# stays cache resident across the millions of samples of one call.
#
# Two deviations from p_lin_at_a's arithmetic, neither bitwise:
# 1. the sum log10k + shift is not the single rounded log10(k/coverH0),
#    so the weight dx (and, within one ulp of a cell edge, the index i)
#    can differ in the last bits;
# 2. the slice regroups the bilinear combination,
#    (1-dx)[(1-dy) t00 + dy t01] + dx[(1-dy) t10 + dy t11] instead of
#    the four-term sum, which rounds differently in the last bits.
# A caller that requires bitwise agreement with p_lin_at_a keeps the
# standard reader. The clamp, the exp and the unit factor are
# p_lin_at_a's. The linear table is stateless (no lazy first-call
# build), so the parallel rows only read initialized memory.
#
# Call outside an OpenMP region, after initializing the linear power
# table. Rows are divided among OpenMP workers; samples within a row are
# read in order by one worker.
# (C lines 181-240)
# ---------------------------------------------------------------------------
def linear_power_logk_rows_cov(a: float, nrow: int, ncol: int, log10k: np.ndarray, shift: float,
                               power: np.ndarray) -> None:
    """Read LINEAR power for rows of base-10 log wavenumbers plus one scalar shift: the physical wavenumber of sample
    m is 10^(log10k[m]+shift) in (c/H0)^-1. Not bitwise the standard reader: the shifted sum and the regrouped
    bilinear differ from power_rows_cov with linear=1 in the last bits. Shapes, units, ownership and the OpenMP
    contract match power_rows_cov.

    Translates: cosmolike/covariances/spectra_cov.c#linear_power_logk_rows_cov (3ab49b0)

    Parameters:
        a: scale factor shared by every sample.
        nrow: number of independent rows, at least 1.
        ncol: samples per row, at least 1.
        log10k: [nrow][ncol] base-10 log wavenumbers before the shift (a 2D array or a list of rows).
        shift: common addend; a caller holding log10(magnitude) passes -log10(f_K).
        power: [nrow][ncol], written: caller-owned output in (c/H0)^3, not overlapping log10k.
    Returns: nothing; the result is written into power.
    """
    # Invalid sizes stop the program (C lines 250-255).
    if (nrow < 1
            or ncol < 1):
        log.log_fatal("linear_power_logk_rows_cov needs positive row and column "
                      "counts")
        raise SystemExit(1)

    # One scalar completes the shift: the standard reader's logarithm is
    # log10(k/coverH0) = log10k + shift - log10(coverH0).
    # (C lines 257-259)
    total_shift = shift - math.log10(structs.cosmology.coverH0)

    # The z half of the bilinear read depends only on a: one bracket and
    # one weight serve every sample, exactly as in p_lin_at_a.
    # (C lines 261-272)
    z = 1.0 / a - 1.0
    j = piecewise_index(z, structs.cosmology.lnPL_z_nseg,
                        structs.cosmology.lnPL_z_seg_start,
                        structs.cosmology.lnPL_z_seg_len,
                        structs.cosmology.lnPL_z_seg_xmin,
                        structs.cosmology.lnPL_z_seg_inv_dx,
                        structs.cosmology.lnPL_nz)
    zj = structs.cosmology.lnPL[structs.cosmology.lnPL_nk][j]
    zj1 = structs.cosmology.lnPL[structs.cosmology.lnPL_nk][j+1]
    dy = (z - zj) / (zj1 - zj)

    # Collapse the z half once per call (the header explains the layout):
    # slice[2i] is column i's stored log10 k axis value and slice[2i+1] its
    # z-interpolated lnP, so one sample's bracket occupies one cache line.
    # The slice is built serially before the team starts and freed after
    # it ends; the workers only read it.
    if accel.USE_NUMBA:  # the Numba kernel of the slice and row loops below (accel.py)
        out = np.empty((nrow, ncol))
        _linear_power_logk_rows_cov_nb(structs.cosmology.lnPL, structs.cosmology.lnPL_nk, structs.cosmology.lnPL_nz,
                                       j, dy, accel.rows_2d(log10k, nrow, ncol), total_shift,
                                       structs.cosmology.lnPL_log10k_min, structs.cosmology.lnPL_log10k_inv_dx,
                                       structs.cosmology.coverH0, out)
        for row in range(nrow):
            power[row][:ncol] = out[row]
        return

    # (C lines 274-288; malloc is uninitialized: np.empty)
    slice = np.empty(2 * structs.cosmology.lnPL_nk)
    if slice is None:
        log.log_fatal("linear_power_logk_rows_cov: cannot allocate the z slice")
        raise SystemExit(1)
    for i in range(structs.cosmology.lnPL_nk):
        slice[2*i] = structs.cosmology.lnPL[i][structs.cosmology.lnPL_nz]
        slice[2*i+1] = ((1.0-dy) * structs.cosmology.lnPL[i][j]
                        + dy * structs.cosmology.lnPL[i][j+1])

    # One iteration fills one complete output row. A row depends on no
    # other row and the slice is read-only here, so no value depends on the
    # number of workers; the static schedule gives each worker a contiguous
    # block of rows.
    # (C lines 290-293)
    # OpenMP: parallel for over row, schedule(static) (C line 294)
    for row in range(nrow):
        for m in range(ncol):
            # (C lines 297-301)
            lg = log10k[row][m] + total_shift
            i = int((lg - structs.cosmology.lnPL_log10k_min)
                    * structs.cosmology.lnPL_log10k_inv_dx)
            if i < 0:                                 i = 0
            if i > structs.cosmology.lnPL_nk - 2:     i = structs.cosmology.lnPL_nk - 2
            # node[0], node[2]: the bracketing axis values; node[1], node[3]:
            # their z-interpolated lnP. The 1D form of the bilinear read.
            # (C lines 302-311)
            node = slice[2*i:]
            dx = (lg - node[0]) / (node[2] - node[0])
            out_lnP = ((1.0-dx) * node[1]
                       + dx * node[3])
            power[row][m] = (math.exp(out_lnP)
                             / (structs.cosmology.coverH0
                                * structs.cosmology.coverH0
                                * structs.cosmology.coverH0))
    # free(slice): nothing in Python (C line 314).
    slice = None


@accel.njit
def _linear_power_logk_rows_cov_nb(lnPL, nk, nz, j, dy, log10k, total_shift, log10k_min, inv_dx, coverH0, power):
    """Numba kernel of linear_power_logk_rows_cov's z slice and row loops, in the plain loops' operations, each
    row in two passes (the interpolated ln P, then its exponential with the unit factor).

    Parameters: lnPL [nk+1][nz+1], cosmology.lnPL; nk, nz, its sizes; j, dy, the z bracket and weight; log10k
        [nrow][ncol]; total_shift; log10k_min, inv_dx, the table's log10 k axis; coverH0; power [nrow][ncol], written.
    Returns: nothing.
    """
    slice = np.empty(2 * nk)
    for i in range(nk):
        slice[2*i] = lnPL[i, nz]
        slice[2*i+1] = ((1.0-dy) * lnPL[i, j]
                        + dy * lnPL[i, j+1])
    nrow = log10k.shape[0]
    ncol = log10k.shape[1]
    for row in range(nrow):
        for m in range(ncol):
            lg = log10k[row, m] + total_shift
            i = int((lg - log10k_min) * inv_dx)
            if i < 0:
                i = 0
            if i > nk - 2:
                i = nk - 2
            dx = (lg - slice[2*i]) / (slice[2*i+2] - slice[2*i])
            power[row, m] = ((1.0-dx) * slice[2*i+1]
                             + dx * slice[2*i+3])
        for m in range(ncol):  # a second pass over the row (faster than one loop): ln P to P, in place
            power[row, m] = (math.exp(power[row, m])
                             / (coverH0
                                * coverH0
                                * coverH0))


@accel.njit_parallel
def _tree_averages_logk_cov_nb(lnPL, nk, nz, j, dy, log10s, total_shift, log10k_min, inv_dx, coverH0, k0, k1, pk0,
                               pk1, corner, weight, pair_block, nchunk, average):
    """Parallel Numba kernel of tree_averages_logk_cov's loop over blocks of pair_block pairs: each block's power
    rows (_linear_power_logk_rows_cov_nb) into its thread's buffer, then its averages (perturbation_cov's
    _tree_averages_cov_nb, which takes the pairs four at a time), the blocks split into nchunk contiguous chunks
    spread over the threads (accel.threads), each with one buffer. Each pair's values depend only on its own row, so
    they are the serial loop's on any number of threads.

    Parameters: lnPL, nk, nz, j, dy, total_shift, log10k_min, inv_dx, coverH0: as _linear_power_logk_rows_cov_nb's;
        log10s [npair][nangle]; k0, k1, pk0, pk1 [npair], corner, weight [nangle]: as _tree_averages_cov_nb's;
        pair_block; nchunk; average [3][npair], written.
    Returns: nothing.
    """
    npair = log10s.shape[0]
    nangle = log10s.shape[1]
    nblock = (npair + pair_block - 1) // pair_block
    for chunk in accel.prange(nchunk):
        buffer = np.empty((pair_block, nangle))
        for block in range(chunk*nblock//nchunk, (chunk+1)*nblock//nchunk):
            start = block * pair_block
            stop = min(start + pair_block, npair)
            ps = buffer[:stop-start]
            _linear_power_logk_rows_cov_nb(lnPL, nk, nz, j, dy, log10s[start:stop], total_shift, log10k_min, inv_dx,
                                           coverH0, ps)
            perturbation_cov._tree_averages_cov_nb(k0[start:stop], k1[start:stop], pk0[start:stop],
                                                   pk1[start:stop], corner, weight, ps, average[:, start:stop])


# ---------------------------------------------------------------------------
# Tree-level averages fed by the log-domain reader, one block at a time.
#
# WHY THIS FUNCTION EXISTS - THE MEMORY-TRAFFIC ARGUMENT
# The cNG angle integrals need P_lin(|K+Q|) at every (pair, angle)
# sample: npair*nangle values, about 127 MB per radial shell at the
# production grids (8256 pairs x 1920 angles x 8 bytes). Computed as two
# separate stages, that table is written once by the power reader and
# read once by tree_averages_cov, and the reader also reads the equally
# large log-wavenumber table: three full passes over main memory per
# shell, roughly 380 MB, repeated for more than a thousand shells.
# tree_averages_cov itself is limited by that stream, not by arithmetic:
# adding workers speeds it little, because every worker waits on the
# same memory bus.
#
# The two stages do not need the whole table at once. Each pair's angle
# integral uses only its own row. So this driver walks the pairs in
# blocks: it evaluates the power for one block of rows into a small
# buffer, hands that block straight to the kernel, and reuses the buffer
# for the next block. A block of 128 pairs is 128 x nangle doubles,
# about 2 MB at the production angle rule - small enough to still sit in
# the processor's cache when the kernel reads back what the reader just
# wrote. The buffer is "hot": its second pass costs almost nothing. The
# only full pass over main memory that remains is the one unavoidable
# read of the log-wavenumber table. Three passes become one, and the
# 127 MB intermediate never exists.
#
# WHY THE RESULTS ARE BIT-FOR-BIT UNCHANGED
# Nothing here computes: both stages run unmodified.
#
# 1. The power values are produced by the same linear_power_logk_rows_cov
#    call as before, just for count rows at a time instead of npair. That
#    function treats every row independently, so splitting the rows into
#    calls cannot change any value. (Its small z slice is rebuilt per
#    block - about 12,000 multiply-adds against ten million per block -
#    and is identical every time, because it depends only on a.)
#
# 2. tree_averages_cov is lane safe under any split of the pair list,
#    because of how its SIMD lanes work. A v2d register holds two
#    doubles, called lanes 0 and 1, and the kernel gives each lane one
#    COMPLETE (K,Q) pair: at every angle node it broadcasts the shared
#    node values to both lanes (set1_pd), packs the two pairs' own
#    values side by side (set_pd), and updates two separate running
#    sums with one fused multiply-add,
#
#        lane 0:  sum_A = fma(P_A(node) * weight(node), G_A, sum_A)
#        lane 1:  sum_B = fma(P_B(node) * weight(node), G_B, sum_B)
#
#    No instruction ever adds lane 0 to lane 1, so a pair's angle sum
#    depends only on its own row - never on which pair happens to ride
#    in the neighboring lane. Worked example with six pairs, 0..5:
#
#        one whole call:        registers carry (0,1) (2,3) (4,5)
#        blocks of four:        call A carries (0,1) (2,3)
#                               call B carries (4,5)
#        blocks of three (odd): call A carries (0,1) (2,2*)
#                               call B carries (3,4) (5,5*)
#
#    The starred lane duplicates the block's last pair so the register
#    reads stay valid; the kernel computes it and throws it away. In
#    all three layouts pair 2's sum adds the same numbers in the same
#    order, so every layout returns identical doubles. The EVEN block
#    size below is therefore not a correctness requirement but an
#    efficiency one: with an odd size every block would pay one wasted
#    duplicate lane, with an even size only an odd npair's final block
#    can.
#
# The kernel also keeps its charter: tree_averages_cov still reads no
# core table and allocates nothing; every table read stays in this file.
#
# The block buffer is allocated once per call, outside both stages'
# OpenMP regions, and freed before returning. Call serially; the two
# stages parallelize themselves inside each block.
# (C lines 318-402)
# ---------------------------------------------------------------------------
def tree_averages_logk_cov(npair: int, nangle: int, k: list | np.ndarray, pk: list | np.ndarray, corner: np.ndarray,
                           weight: np.ndarray, a: float, log10s: np.ndarray, shift: float,
                           average: np.ndarray) -> None:
    """tree_averages_cov (perturbation_cov.c) fed by linear_power_logk_rows_cov one even block of 128 pairs at a
    time, so the npair x nangle power table never exists in full. Results are bit-for-bit those of the two separate
    stages. Call serially.

    Translates: cosmolike/covariances/spectra_cov.c#tree_averages_logk_cov (3ab49b0)

    Parameters:
        npair: number of (K,Q) pairs, at least 1.
        nangle: number of angular nodes, at least 1.
        k: [2][npair] positive K and Q (a 2D array or a list of two rows).
        pk: [2][npair] their matching linear power (a 2D array or a list of two rows).
        corner: [nangle] stable 1+cos(theta).
        weight: [nangle] normalized dtheta/pi weights.
        a: scale factor of the shell.
        log10s: [npair][nangle] base-10 logs of the internal momenta before the shift (the run-constant magnitude
            table; a 2D array or a list of rows).
        shift: common addend, -log10(f_K) for this shell.
        average: [3][npair], written: caller-owned output rows AvgP, AvgB, AvgT.
    Returns: nothing; the result is written into average.
    """
    # Invalid counts stop the program (C lines 416-420).
    if (npair < 1
            or nangle < 1):
        log.log_fatal("tree_averages_logk_cov needs positive pair and angle counts")
        raise SystemExit(1)

    # 128 pairs x nangle doubles is about 2 MB at the production angle
    # rule: large enough to occupy the OpenMP team in both stages, small
    # enough to stay cache resident between them. EVEN, so only an odd
    # npair's final block pays the kernel's duplicated tail lane (the
    # header's worked example shows the lanes; results are identical for
    # any block size).
    # (C lines 422-429)
    pair_block = 128

    if accel.USE_NUMBA:  # one parallel Numba kernel over the blocks of pairs (accel.py), the z bracket as below
        total_shift = shift - math.log10(structs.cosmology.coverH0)
        z = 1.0 / a - 1.0
        j = piecewise_index(z, structs.cosmology.lnPL_z_nseg,
                            structs.cosmology.lnPL_z_seg_start,
                            structs.cosmology.lnPL_z_seg_len,
                            structs.cosmology.lnPL_z_seg_xmin,
                            structs.cosmology.lnPL_z_seg_inv_dx,
                            structs.cosmology.lnPL_nz)
        zj = structs.cosmology.lnPL[structs.cosmology.lnPL_nk][j]
        zj1 = structs.cosmology.lnPL[structs.cosmology.lnPL_nk][j+1]
        dy = (z - zj) / (zj1 - zj)
        out = np.empty((3, npair))
        f64 = np.float64
        _tree_averages_logk_cov_nb(structs.cosmology.lnPL, structs.cosmology.lnPL_nk, structs.cosmology.lnPL_nz, j, dy,
                                   accel.rows_2d(log10s, npair, nangle), total_shift,
                                   structs.cosmology.lnPL_log10k_min, structs.cosmology.lnPL_log10k_inv_dx,
                                   structs.cosmology.coverH0, np.asarray(k[0][:npair], dtype=f64),
                                   np.asarray(k[1][:npair], dtype=f64), np.asarray(pk[0][:npair], dtype=f64),
                                   np.asarray(pk[1][:npair], dtype=f64), np.asarray(corner[:nangle], dtype=f64),
                                   np.asarray(weight[:nangle], dtype=f64), pair_block, accel.threads(), out)
        for role in range(3):
            average[role][:npair] = out[role]
        return

    ps_block = basics.malloc2d(pair_block, nangle)

    # (C lines 431-432)
    for start in range(0, npair, pair_block):
        count = npair-start if npair-start < pair_block else pair_block

        # Stage 1: the log-domain reader fills this block's power rows.
        # log10s+start passes the block's row pointers; values and rounding
        # are those of a whole-table call, row for row.
        # (C lines 434-438)
        linear_power_logk_rows_cov(a, count, nangle, log10s[start:], shift,
                                   ps_block)

        # Stage 2: the unmodified kernel consumes the block while it is
        # still cache resident. Column views select the block's pairs; the
        # angle rule is the full one, revalidated by the kernel per block.
        # (C lines 440-448)
        k_block = [k[0][start:], k[1][start:]]
        pk_block = [pk[0][start:], pk[1][start:]]
        average_block = [average[0][start:], average[1][start:],
                         average[2][start:]]
        perturbation_cov.tree_averages_cov(count, nangle, k_block, pk_block, corner, weight,
                                           ps_block, average_block)
    # free(ps_block): nothing in Python (C line 450).
    ps_block = None


# ============================================================================
# [SECTION] RADIAL SNAPSHOT: LENSING EFFICIENCY AND FIELD WINDOWS
# ============================================================================


# ---------------------------------------------------------------------------
# Integrate each catalog's lensing efficiency on a covariance-owned grid.
#
# In a flat universe a foreground shell at chi lenses a source at chi'
# with efficiency (1-chi/chi'). Average over the normalized source density:
#
#   g(chi) = integral_chi^infinity dchi' n_chi(chi') (1-chi/chi')
#          = A(chi) - chi B(chi),
#   A = integral_amin^a da' n_z(z(a'))/a'^2,
#   B = integral_amin^a da' n_z(z(a'))/[a'^2 chi(a')].
#
# Here n_chi dchi' = n_z dz' and |dz'/da'| = 1/a'^2. A source behind the
# shell (chi' > chi) has a' < a, so "behind" becomes the interval from the
# far end amin up to the shell's own a. The two cumulative integrals
# avoid a separate nested integral for every foreground shell. This is the
# same factorization as g_tomo/g_lens in redshift_spline.c, with a
# covariance-owned grid and no foreground cut. Sources beyond amin are not
# counted, so amin must enclose every catalog's redshift support.
#
# The upper endpoint is the observer, a=1, where chi=0 and the B integrand
# n_z/(a^2 chi) is undefined. This implementation assumes n_z/chi tends to
# zero at the observer, as for a catalog with a positive lower-redshift
# cutoff. It assigns that limit explicitly. Checking n_z(0)=0 below is a
# necessary endpoint check; it does not establish the limiting behavior.
# Assigning a finite value avoids the NaN that 0/0 would produce. That
# value enters only B at the final node, where B is multiplied by chi=0,
# so g at the observer is A(a=1) whatever finite value is assigned.
#
# Linear interpolation of g uses direct arithmetic on this uniform grid.
# The two SIMD lanes are A and B, not parts of one sum: cumulative order
# is preserved. Each worker owns one field. No core table is changed.
# (C lines 460-499)
# ---------------------------------------------------------------------------
def lensing_efficiency_cov(amin: float, nwindow: int, nlens: int, nfield: int) -> np.ndarray:
    """The cumulative lensing efficiency g = A - chi B of every catalog on nwindow uniform-a points from amin to 1
    (static in C).

    Translates: cosmolike/covariances/spectra_cov.c#lensing_efficiency_cov (3ab49b0)

    Parameters:
        amin: far end of the integration volume, 0 < amin < 1.
        nwindow: number of uniform-a samples from amin to 1, at least 2.
        nlens: number of lens catalogs; fields 0..nlens-1 use the lens n(z).
        nfield: total number of catalogs, lenses followed by sources.
    Returns: [field][nwindow] g (dimensionless) on the uniform grid a = amin + node*da, allocated by malloc2d; the
        caller frees it.
    """
    # (C line 507)
    da = (1.0-amin)/(nwindow-1)

    if accel.USE_NUMBA:  # the Numba kernels of the loops below (accel.py), n(z) and chi through their twins
        lens_args = redshift_spline.nz_lens_photoz_args()
        source_args = redshift_spline.nz_source_photoz_args()
        if lens_args is not None and source_args is not None:
            distance = np.empty(nwindow)
            density = np.empty((nfield, nwindow))
            _lensing_efficiency_cov_density_nb(amin, da, nlens, cosmo3D.chi_args(), lens_args, source_args,
                                               distance, density)
            for field in range(nfield):
                if density[field, nwindow-1] != 0.0:
                    log.log_fatal("lensing_efficiency_cov needs n(z=0)=0; field %d "
                                  "has density %g", field, density[field, nwindow-1])
                    raise SystemExit(1)
            efficiency = basics.malloc2d(nfield, nwindow)
            _lensing_efficiency_cov_nb(distance, density, da, np.asarray(efficiency))
            return efficiency

    # geometry[0][node] and geometry[1][node] hold a and chi(a) on the
    # uniform grid; they are shared across fields. Each efficiency row
    # belongs to one field.
    # (C lines 509-513)
    geometry = basics.malloc2d(2, nwindow)
    efficiency = basics.malloc2d(nfield, nwindow)

    # Sample a uniformly from the far end to the observer. The last sample is
    # set to a=1 exactly, because amin+(nwindow-1)*da can miss 1 by rounding.
    # chi(a) is read from the core distance table, in c/H0.
    # (C lines 515-522)
    for node in range(nwindow):
        a = 1.0 if node == nwindow-1 else amin+node*da
        geometry[0][node] = a
        geometry[1][node] = cosmo3D.chi(a)

    # The observer's distance is set to exactly 0, rather than the table's
    # interpolated value. It is never used as a divisor below.
    # (C lines 524-526)
    geometry[1][nwindow-1] = 0.0

    if accel.USE_NUMBA:  # the Numba kernel of the trapezoid sums below (accel.py); n(z) read in Python
        density = np.empty((nfield, nwindow))
        for field in range(nfield):
            for node in range(nwindow):
                a = geometry[0][node]
                z = 1.0/a-1.0
                if field < nlens:
                    density[field, node] = redshift_spline.nz_lens_photoz(z, field)/(a*a)
                else:
                    density[field, node] = redshift_spline.nz_source_photoz(z, field-nlens)/(a*a)
                if node == nwindow-1 and density[field, node] != 0.0:
                    log.log_fatal("lensing_efficiency_cov needs n(z=0)=0; field %d "
                                  "has density %g", field, density[field, node])
                    raise SystemExit(1)
        _lensing_efficiency_cov_nb(np.asarray(geometry[1]), density, da, np.asarray(efficiency))
        geometry = None
        return efficiency


    # Matter at distance chi lenses only galaxies farther away, at chi'>chi.
    # Each such galaxy contributes the geometric factor 1-chi/chi'. Averaging
    # this factor over a catalog gives two simpler integrals: A is the
    # fraction of galaxies behind chi; B is that same fraction weighted by
    # 1/chi'. Their combination A-chi*B is the lensing efficiency g(chi).
    #
    # The grid begins at the far boundary and moves toward the observer as a
    # increases. Each step includes another slice of galaxies in A and B.
    # Keeping the accumulated values avoids reintegrating all the farther
    # slices at every distance. One loop iteration constructs this whole g
    # row for one catalog, so different OpenMP workers can own different
    # catalogs independently. SIMD lane 0 accumulates A and lane 1
    # accumulates B: both use the same integration steps, but their
    # integrands differ by the factor 1/chi'.
    # (C lines 528-541)
    # OpenMP: parallel for over field, schedule(static) (C line 542)
    for field in range(nfield):
        # row is this catalog's output. restrict promises the compiler that no
        # other pointer used in this loop writes the same memory.
        # (C lines 544-546)
        row = efficiency[field]

        # scalar: the same row with ordinary doubles, starting from
        # A = B = previous_A = previous_B = 0,
        #
        #   for (int node=0; node<nwindow; node++) {
        #     current_A = density;                   // n_z/a^2
        #     current_B = density*inverse_distance;  // n_z/(a^2 chi)
        #     if (node > 0) {
        #       A = fma(da/2, previous_A+current_A, A);
        #       B = fma(da/2, previous_B+current_B, B);
        #     }
        #     row[node] = A-distance*B;
        #     previous_A = current_A;
        #     previous_B = current_B;
        #   }
        #
        # density, inverse_distance and distance are the per-node values formed
        # at the top of the loop below. A counts the sources behind the shell;
        # B weights the same sources by 1/chi'. In the vector code lane 0 holds
        # every A quantity and lane 1 the matching B quantity: the lanes share
        # da/2 and the node order but are never added together.

        # vprevious = [previous_A, previous_B] = [0, 0] (setzero sets both lanes
        # to 0.0). These are the integrands n_z/a^2 and n_z/(a^2 chi) at the
        # preceding node; node 0 has no preceding node and does not use them.
        # (C lines 548-572)
        vprevious = simde.simde_mm_setzero_pd()

        # vintegral = [A, B] = [0, 0]: both cumulative integrals start at zero
        # at the far boundary a = amin, where no source has been counted yet.
        # (C lines 574-576)
        vintegral = simde.simde_mm_setzero_pd()

        # vhalf_step = [da/2, da/2]: set1 copies the scalar da/2 into both
        # lanes. A trapezoid is half the step size times the sum of the
        # integrand at its two endpoints.
        # (C lines 578-581)
        vhalf_step = simde.simde_mm_set1_pd(da/2.0)

        # Moving to the next a sample adds the galaxies in one new radial slice.
        # Its contribution to A is the integral of n_z/a^2 across that interval;
        # for B the integrand is n_z/(a^2*chi). The 1/a^2 converts the catalog's
        # density per unit redshift into a density per unit scale factor.
        #
        # Each integrand is approximated as a straight line between its two
        # endpoint samples. The area below that line is the interval width da
        # times the mean endpoint value: da*(previous+current)/2. This is the
        # trapezoidal rule. The first node has no preceding interval, so both
        # integrals remain zero there. Later nodes add one such area per lane.
        # SIMD applies this same rule to A and B together without mixing them.
        # At each node, A-chi*B then gives g for matter at that node's distance.
        # (C lines 583-595)
        for node in range(nwindow):
            # (C lines 596-599)
            a = geometry[0][node]
            distance = geometry[1][node]
            z = 1.0/a-1.0
            density = 0.0  # declared without a value in C; set in both branches below

            # n_z is the catalog's normalized redshift distribution, read through
            # the core photo-z reader. Change variables from redshift to scale
            # factor: |dz/da| = 1/a^2.
            # (C lines 601-608)
            if field < nlens:
                density = redshift_spline.nz_lens_photoz(z, field)/(a*a)
            else:
                density = redshift_spline.nz_source_photoz(z, field-nlens)/(a*a)

            # At the observer chi=0, direct division would give 0/0 (or x/0 for a
            # catalog with sources at z=0). Use the assumed zero limit of n_z/chi
            # there, and reject a nonzero endpoint density (see the header).
            # (C lines 610-620)
            inverse_distance = 0.0
            if node < nwindow-1:
                inverse_distance = 1.0/distance
            elif density != 0.0:
                log.log_fatal("lensing_efficiency_cov needs n(z=0)=0; field %d "
                              "has density %g", field, density)
                raise SystemExit(1)

            # vcurrent = [current_A, current_B] = [n_z/a^2, n_z/(a^2 chi)], i.e.
            # [density, density*inverse_distance]. set_pd takes lane 1 first and
            # lane 0 last, so density lands in lane 0.
            # (C lines 622-626)
            vcurrent = simde.simde_mm_set_pd(density*inverse_distance,
                                             density)

            # (C lines 628-641)
            if node > 0:
                # scalar: previous_A+current_A and previous_B+current_B.
                # vendpoints = vprevious + vcurrent lane by lane (add): the
                # trapezoid's endpoint sum in each integral, not an addition of A
                # to B.
                vendpoints = simde.simde_mm_add_pd(vprevious, vcurrent)

                # scalar: A = fma(da/2, previous_A+current_A, A), and likewise B.
                # fmadd computes vhalf_step*vendpoints + vintegral in each lane,
                # appending one trapezoid area to each cumulative integral, with
                # one rounding per lane where the processor has a fused
                # instruction.
                vintegral = simde.simde_mm_fmadd_pd(vhalf_step, vendpoints, vintegral)

            # (C line 643)
            integral = np.zeros(2)

            # integral[0..1] = [A, B]: storeu writes lane 0 to integral[0] and
            # lane 1 to integral[1]. This ordinary stack array needs no special
            # vector alignment.
            # (C lines 645-648)
            simde.simde_mm_storeu_pd(integral, vintegral)

            # scalar: row[node] = A-distance*B, the lensing efficiency g for
            # matter at this node's distance.
            # (C lines 650-652)
            row[node] = integral[0]-distance*integral[1]

            # The current integrands become the next trapezoid's old endpoints.
            # (C lines 654-655)
            vprevious = vcurrent

    # geometry was scratch for this function; efficiency belongs to the
    # caller.
    # free(geometry): nothing in Python (C lines 659-661).
    geometry = None
    return efficiency


# ---------------------------------------------------------------------------
# Fill the distances and field windows of a snapshot at its radial samples.
#
# Both radial builders call this helper: radial_inputs_cov with
# Gauss-Legendre nodes for Limber quadrature, radial_logchi_cov with
# uniform ln(chi) samples for FFTLog. Their sample positions differ, but
# the efficiency interpolation and catalog conventions must not differ, so
# one function forms every window.
#
# On entry geometry[0] holds each sample's scale factor a and geometry[3]
# its quadrature weight in a (zero for the FFTLog samples, which carry no
# weight). The helper then writes, in c/H0 units,
#
#   geometry[1] = chi(a),  geometry[2] = f_K(chi),  geometry[3] *= |dchi/da|,
#
# so the last row becomes a positive distance weight. For each catalog it
# writes the windows, all in (c/H0)^-1:
#
#   lens:    window[0] = b1(z) n_l(z) H/H0                  galaxy density
#            window[1] = b_mag (3/2) Omega_m (f_K/a) g_l    magnification
#   source:  window[0] = n_s(z) H/H0                        source density
#            window[1] = (3/2) Omega_m (f_K/a) g_s          lensing W_kappa
#            window[2] = -C1(z) n_s(z) H/H0                 signed NLA
#
# H/H0 = dz/dchi in these units converts a density per unit redshift into
# a density per unit distance, and g is the efficiency of
# lensing_efficiency_cov. C1 = IA_A1_Z1 = A1(z) Omega_m c1rhocrit_ia/D(a)
# is positive for a positive alignment amplitude; with the minus sign in
# the window, a positive amplitude gives a negative GI correlation.
# Source window[2] stays zero unless include_ia is 1; lens window[2] is
# always zero.
#
# The efficiency table is a temporary owned and freed here. Lazy core
# readers are warmed serially before the OpenMP loops.
# (C lines 666-708)
# ---------------------------------------------------------------------------
def fill_radial_cov(radial: radial_cov, amin: float, nwindow: int, include_ia: int) -> None:
    """Fill a snapshot's distances (chi, f_K), convert its weights from da to dchi, and fill the window table at
    every sample (static in C).

    Translates: cosmolike/covariances/spectra_cov.c#fill_radial_cov (3ab49b0)

    Parameters:
        radial: snapshot with nnode, nlens, nsource, geometry[0] and geometry[3] set; its other rows are overwritten.
        amin: far end of the efficiency grid; amin <= a < 1 at every sample.
        nwindow: uniform-a samples of the cumulative efficiencies.
        include_ia: 1 adds the signed NLA window; 0 leaves window[2] zero.
    Returns: nothing; radial is filled in place.
    """
    # (C line 716)
    nfield = radial.nlens+radial.nsource

    # --- 1. WARM THE CORE READERS BEFORE PARALLEL SAMPLING ---

    # Some core readers build lazy tables on their first call (the photo-z
    # n(z) readers, for example). Call each one once here, serially, before
    # OpenMP workers read them. This is setup work, so an explicit serial
    # pass is preferable to locks around individual table reads in the
    # integration loops. The first sample's distance, H/H0 and growth only
    # supply arguments for those calls: chi_all, hoverh0v2 and growfac keep
    # no static state.
    # (C lines 718-730)
    a_first = radial.geometry[0][0]
    distance = cosmo3D.chi_all(a_first)
    hubble_first = cosmo3D.hoverh0v2(a_first, distance.dchida)
    growth_first = cosmo3D.growfac(a_first)

    # Visit each catalog once to trigger any lazy core table construction.
    # This serial pass prepares the density, bias and IA readers for the
    # parallel loops: the n(z) readers behind W_gal and W_source are also the
    # ones that lensing_efficiency_cov calls from its workers. It does not
    # compute the covariance windows yet.
    # (C lines 732-749; (void) discards the values)
    for field in range(nfield):
        if field < radial.nlens:
            radial_weights.W_gal(a_first, field, hubble_first)
            bias.gb1(1.0/a_first-1.0, field)
            bias.gbmag(0.0, field)
        else:
            source = field-radial.nlens
            radial_weights.W_source(a_first, source, hubble_first)
            if include_ia:
                IA.IA_A1_Z1(a_first, growth_first, source)

    # --- 2. TABULATE THE LENSING EFFICIENCY ON A UNIFORM a GRID ---

    # g(chi) is needed at every radial sample, but its cumulative integrals
    # are cheapest on their own uniform grid in a: one ordered pass builds a
    # whole row, and the two grid points that bracket any a follow from one
    # multiplication by inv_da, with no search. The samples themselves are
    # the caller's (Gauss-Legendre nodes or uniform ln(chi) points).
    # (C lines 751-760)
    efficiency = lensing_efficiency_cov(amin, nwindow,
                                        radial.nlens, nfield)
    inv_da = (nwindow-1)/(1.0-amin)

    # --- 3. CONVERT THE MEASURE AND SAMPLE EACH FIELD WINDOW ---

    # Projected correlations add contributions along the line of sight,
    # weighted by how strongly each catalog responds at that distance.
    # These windows include local galaxy density, lensing by foreground
    # matter, and intrinsic alignment. They must refer to the same shells
    # so their products later describe correlations of the same matter.
    # One iteration is one radial sample: its worker fills the geometry and
    # every catalog's windows there, so no two workers write the same entry.
    # Convert the sample's da weight with |dchi/da|: increasing a moves
    # toward the observer, but the physical integration measure must remain
    # a positive distance interval.
    # (C lines 762-773)
    # OpenMP: parallel for over node, schedule(static) (C line 774)
    if accel.USE_NUMBA and not include_ia:  # the Numba kernel of the loop below (accel.py), through the twins
        lens_args = redshift_spline.nz_lens_photoz_args()
        source_args = redshift_spline.nz_source_photoz_args()
        bias_args = bias.bias_args()
        scale = np.asarray(radial.geometry[0][:radial.nnode])
        curvature = structs.cosmology.Omega_m+structs.cosmology.Omega_v-1.
        if (lens_args is not None and source_args is not None and bias_args is not None
                and -1e-6 <= curvature <= 1e-6 and bool(np.all((scale > 0) & (scale < 1)))):
            bad = _fill_radial_cov_nb(radial.nnode, radial.nlens, amin, inv_da, 1.5*structs.cosmology.Omega_m,
                                      cosmo3D.chi_args(), lens_args, source_args, bias_args,
                                      np.asarray(efficiency), radial.geometry, radial.window)
            if bad >= 0:
                log.log_fatal("radial_inputs_cov: nonpositive distance or measure at "
                              "a=%g; check the distance table and panel endpoints", radial.geometry[0][bad])
                raise SystemExit(1)
            efficiency = None
            return

    for node in range(radial.nnode):
        # (C lines 776-779)
        a = radial.geometry[0][node]
        z = 1.0/a-1.0
        distance = cosmo3D.chi_all(a)
        fk = cosmo3D.f_K(distance.chi)

        # f_K must be positive (a sample at the observer would give 0), and so
        # must |dchi/da| (a nonpositive value means a broken distance table).
        # The negated comparisons !(x > 0) also reject NaN, for which every
        # comparison is false.
        # (C lines 781-790)
        if (not (fk > 0.0)
                or not (distance.dchida > 0.0)):
            log.log_fatal("radial_inputs_cov: nonpositive distance or measure at "
                          "a=%g; check the distance table and panel endpoints", a)
            raise SystemExit(1)

        # H/H0 = 1/(a^2 |dchi/da|) from the same table lookup, and the growth
        # factor D(a), normalized to D(1)=1, for the NLA amplitude.
        # (C lines 792-795)
        hubble = cosmo3D.hoverh0v2(a, distance.dchida)
        growth = cosmo3D.growfac(a)

        # chi_all returns the positive magnitude |dchi/da|. Thus multiplying
        # the positive Gaussian da weight gives a positive dchi measure (an
        # FFTLog sample's zero weight stays zero).
        # (C lines 797-802)
        radial.geometry[1][node] = distance.chi
        radial.geometry[2][node] = fk
        radial.geometry[3][node] *= distance.dchida

        # Direct indexing on the uniform efficiency grid: position counts grid
        # steps from amin, its integer part selects the left grid point and the
        # fraction blends the two neighbours. (int) truncates toward zero; for
        # amin <= a < 1, left and left+1 stay inside the table.
        # prefactor = 1.5 Omega_m f_K/a is the lensing-kernel factor
        # (3/2) Omega_m (H0/c)^2 f_K/a in c/H0 units; times g it gives a
        # lensing window in (c/H0)^-1.
        # (C lines 804-814)
        position = (a-amin)*inv_da
        left = int(position)
        fraction = position-left
        prefactor = 1.5*structs.cosmology.Omega_m*fk/a

        # At this fixed distance, interpolate each catalog's efficiency and
        # form its physical windows (table in the header). Store contributions
        # separately because their ell-dependent factors are supplied later, by
        # limber_spectra_cov or by the FFTLog kernels.
        # (C lines 816-820)
        for field in range(nfield):
            # Interpolate g between its two bracketing uniform-a samples.
            # (C lines 821-823)
            g = ((1.0-fraction)*efficiency[field][left]
                 + fraction*efficiency[field][left+1])

            # (C lines 825-845)
            if field < radial.nlens:
                # Galaxy density b1 n_l H/H0 and magnification b_mag W_mag have
                # different ell factors; keep their radial windows separate until
                # the spectrum stage.
                radial.window[0][field][node] = (bias.gb1(z, field)
                                                 * radial_weights.W_gal(a, field, hubble))
                radial.window[1][field][node] = (bias.gbmag(z, field)
                                                 * prefactor*g)
            else:
                # Store the source density n_s H/H0 (the radial weight of the TATT
                # terms in ia_cov.c, also exported for audits), the lensing window
                # W_kappa, and the signed NLA term -C1 n_s H/H0 in its own role.
                source = field-radial.nlens
                radial.window[0][field][node] = radial_weights.W_source(a, source, hubble)
                radial.window[1][field][node] = prefactor*g
                if include_ia:
                    radial.window[2][field][node] = (-radial_weights.W_source(a, source, hubble)
                                                     * IA.IA_A1_Z1(a, growth, source))

    # free(efficiency): nothing in Python (C line 848).
    efficiency = None


# ---------------------------------------------------------------------------
# Sample the radial windows on a common, positive quadrature rule.
#
# A projected field is A(n) = integral dchi W_A(chi) delta(chi*n).
# In the Limber approximation its cross spectrum with B is
#
#   C_AB(ell) = integral dchi W_A W_B P((ell+1/2)/f_K, a)/f_K^2.
#
# See Krause & Eifler, arXiv:1601.05779, Eqs. 4-7. Their flat-sky
# expression uses k = ell/chi; the core and this file use the extended
# Limber wavenumber (ell+1/2)/f_K (LoVerde & Afshordi, arXiv:0809.5112),
# and limber_spectra_cov below adds the core's spin and magnification
# transfer factors.
#
# Use the same chi nodes for every pair, including pairs absent from the
# measured data vector. At each node W_A W_B is an outer product. With
# positive integration weights and P >= 0, their sum is a positive
# semidefinite field matrix. A negative cross spectrum is allowed: two
# windows can have opposite signs because of magnification or alignment.
#
# The input intervals are in scale factor, which runs in the opposite
# direction to distance. geometry[3] stores da * |dchi/da|, a positive
# distance measure. It does not contain f_K^-2: SSC and cNG need different
# distance powers and reuse this same geometry.
#
# Separate window contributions have distinct multipole dependence:
#   lens:   window[0] = b1 n_l(z) H/H0; window[1] = b_mag W_mag;
#   source: window[1] = W_kappa; window[2] = -C1 n_s(z) H/H0.
# Source window[0] stores the unbiased source density n_s(z) H/H0. It does
# not enter the Limber shear spectrum, whose NLA part already carries it in
# window[2]; ia_cov.c uses it as the radial weight of the higher-order TATT
# terms, and the interfaces export it for audits. All windows have units
# of inverse distance. This builder supplies the linear/NLA part of IA;
# higher-order TATT correlations are added separately by ia_cov.c. They
# are quadratic in the tidal and density fields, so a single deterministic
# field window cannot represent them. This function deliberately uses
# linear galaxy bias.
#
# There is no persistent covariance cache. Recreate the snapshot after a
# cosmology, photo-z, bias, IA or redshift-distribution change. Some core
# readers build lazy tables on first use; fill_radial_cov calls them
# serially before its parallel loops. Call this entry outside any OpenMP
# region.
# (C lines 852-903)
# ---------------------------------------------------------------------------
def radial_inputs_cov(npanel: int, a_edges: np.ndarray, nquad: int, nwindow: int, include_ia: int) -> radial_cov:
    """Construct the Limber snapshot from the current core cosmology and nuisance state: an nquad-node
    Gauss-Legendre rule mapped onto each scale-factor panel, nnode = npanel*nquad. Recreate it after changing that
    state. Edges ascend in a, strictly inside (0,1); the caller must include the foreground and the complete
    redshift support. Release the snapshot with free_radial_cov.

    Translates: cosmolike/covariances/spectra_cov.c#radial_inputs_cov (3ab49b0)

    Parameters:
        npanel: number of integration intervals.
        a_edges: [npanel+1] increasing scale factors, strictly inside (0,1).
        nquad: Gauss-Legendre nodes per panel, one of 64, 96, 128, 256, 512, 1024, 2048, 4096, 8192.
        nwindow: number of uniform-a samples for cumulative efficiencies.
        include_ia: 0 ignores IA; 1 includes the core NLA amplitude.
    Returns: a heap-owned snapshot (radial_cov); release it with free_radial_cov.
    """
    # Reject unsupported inputs before allocating anything. The efficiency
    # factor 1-chi/chi' holds only in flat space; Gauss-Legendre rules exist
    # only at the tabulated sizes; the IA window here is the linear (NLA)
    # part shared by NLA and TATT; and the panel edges must increase
    # strictly inside (0,1), so that every node lies between the far end and
    # the observer.
    # (C lines 912-927)
    if (npanel < 1
            or nwindow < 2
            or structs.redshift.clustering_nbin < 1
            or structs.redshift.shear_nbin < 1
            or (include_ia != 0
                and include_ia != 1)):
        log.log_fatal("radial_inputs_cov needs panels, nwindow >= 2, bins, "
                      "and include_ia = 0 or 1")
        raise SystemExit(1)
    # (C lines 928-931)
    if abs(structs.cosmology.Omega_m+structs.cosmology.Omega_v-1.0) > 1.e-10:
        log.log_fatal("radial_inputs_cov lensing efficiency requires flat geometry")
        raise SystemExit(1)
    # (C lines 932-944)
    if (nquad != 64
            and nquad != 96
            and nquad != 128
            and nquad != 256
            and nquad != 512
            and nquad != 1024
            and nquad != 2048
            and nquad != 4096
            and nquad != 8192):
        log.log_fatal("radial_inputs_cov: nquad=%d is not a supported "
                      "fixed rule (64,96,128,256,512,1024,2048,4096,8192)", nquad)
        raise SystemExit(1)
    # (C lines 945-951)
    if (include_ia
            and structs.nuisance.IA_MODEL != IA.IA_MODEL_NLA
            and structs.nuisance.IA_MODEL != IA.IA_MODEL_TATT):
        log.log_fatal("radial_inputs_cov supports NLA/TATT linear windows; IA_MODEL=%d",
                      structs.nuisance.IA_MODEL)
        raise SystemExit(1)
    # (C lines 952-963)
    for edge in range(npanel+1):
        if (not math.isfinite(a_edges[edge])
                or a_edges[edge] <= 0.0
                or a_edges[edge] >= 1.0
                or (edge > 0
                    and a_edges[edge] <= a_edges[edge-1])):
            log.log_fatal("radial_inputs_cov: edge %d = %g; supply strictly "
                          "increasing scale factors inside (0,1)",
                          edge, a_edges[edge])
            raise SystemExit(1)

    # --- 1. ALLOCATE THE SHARED RADIAL SNAPSHOT ---

    # Allocate by physical role, rather than one allocation per field.
    # malloc2d/malloc3d (basics.c) return one block whose rows are padded to
    # 64-byte boundaries: free each parent once, and never treat the block
    # as one flat array for memset or memcpy (zero3d skips the padding).
    # (C lines 965-975; the NULL check after malloc is always false here)
    radial = radial_cov()
    if radial is None:
        log.log_fatal("radial_inputs_cov: cannot allocate the snapshot")
        raise SystemExit(1)

    # (C lines 977-980)
    radial.nnode = npanel*nquad
    radial.nlens = structs.redshift.clustering_nbin
    radial.nsource = structs.redshift.shear_nbin
    nfield = radial.nlens + radial.nsource

    # geometry[4][node]: a, chi, f_K and dchi weight. window[3][field][node]:
    # density, lensing/magnification and signed intrinsic alignment. Roles a
    # field does not use (lens window[2], and source window[2] without IA)
    # stay zero.
    # (C lines 982-988)
    radial.geometry = basics.malloc2d(4, radial.nnode)
    radial.window = basics.malloc3d(3, nfield, radial.nnode)
    basics.zero3d(radial.window, 3, nfield, radial.nnode)

    # --- 2. MAP THE GAUSS-LEGENDRE RULE ONTO EVERY PANEL ---

    # An n-node Gauss-Legendre rule integrates polynomials of degree 2n-1
    # exactly on one interval. Mapping the tabulated rule onto each panel
    # [a_edges[p], a_edges[p+1]] gives nodes strictly inside the panel and
    # positive weights that already include the panel half-width.
    # (C lines 990-996)
    rule = basics.malloc_gslint_glfixed(nquad)

    # Map the Gaussian rule onto each scale-factor panel, then concatenate
    # its samples into geometry's common a and da-weight rows.
    # (C lines 998-1000)
    for panel in range(npanel):
        # One node supplies an a value and its positive integration weight;
        # its global index identifies the same shell in every field window.
        # (C lines 1001-1006)
        for node in range(nquad):
            index = panel*nquad+node
            a = 0.0       # quadrature abscissa in this scale-factor interval (declared without a value in C)
            weight = 0.0  # positive quadrature weight, including interval width (declared without a value in C)

            # (C lines 1008-1009)
            _, a, weight = gsl.gsl_integration_glfixed_point(a_edges[panel], a_edges[panel+1],
                                                             node, a, weight, rule)

            # Retain the da weight here; the next stage multiplies by |dchi/da|.
            # (C lines 1011-1013)
            radial.geometry[0][index] = a
            radial.geometry[3][index] = weight

    # (C line 1017)
    gsl.gsl_integration_glfixed_table_free(rule)

    # --- 3. CONVERT THE WEIGHTS AND FILL THE FIELD WINDOWS ---

    # a_edges[0] is the far end of the volume, so it also starts the
    # cumulative efficiency grid.
    # (C lines 1019-1024)
    fill_radial_cov(radial, a_edges[0], nwindow, include_ia)
    return radial


# ---------------------------------------------------------------------------
# Sample the same field windows uniformly in ln(chi) for FFTLog.
#
# FFTLog transforms a function sampled at equal steps in ln(chi):
#
#   chi_n = chi_min exp(n*step),  step = ln(chi_max/chi_min)/(nchi-1),
#
# with chi_max = chi(amin) and n = 0..nchi-1. The lower distance is
# positive because ln(0) is undefined. Its omitted foreground must be
# tested by lowering chi_min; it is not the zero guard of the FFT. The far
# distance corresponds to amin, which must enclose every catalog.
# Multiplying the number of intervals nchi-1 by an integer keeps every
# old node. The shared fill keeps the Limber and non-Limber window models
# identical.
#
# These samples carry no quadrature weight: FFTLog supplies its own
# dln(chi) measure, so geometry[3] is zero.
#
# Call outside OpenMP, after radial_inputs_cov has validated the cosmology
# and catalog setup; this builder checks only its own grid.
# (C lines 1028-1055)
# ---------------------------------------------------------------------------
def radial_logchi_cov(amin: float, chi_min: float, nchi: int, nwindow: int, include_ia: int) -> radial_cov:
    """The FFTLog snapshot: nchi samples uniform in ln(chi) from chi_min to chi(amin), the last set to amin exactly,
    with zero weights and the same windows as radial_inputs_cov. Release the snapshot with free_radial_cov.

    Translates: cosmolike/covariances/spectra_cov.c#radial_logchi_cov (3ab49b0)

    Parameters:
        amin: scale factor at the far radial boundary.
        chi_min: near distance in c/H0, 0 < chi_min < chi(amin).
        nchi: samples including both endpoints, at least 3.
        nwindow: uniform-a samples of the cumulative efficiencies, >= 2.
        include_ia: 1 adds the signed NLA source window.
    Returns: a heap-owned snapshot (radial_cov); release it with free_radial_cov.
    """
    # The page's test 2: this builder relies on its caller's checks of the cosmology and catalogs.

    # The far boundary sets the largest distance. Reject fewer than 3
    # samples, a nonpositive near distance (ln(0) is undefined), a near
    # distance at or beyond the far one, and fewer than 2 efficiency samples.
    # (C lines 1064-1074)
    chi_max = cosmo3D.chi(amin)
    if (nchi < 3
            or chi_min <= 0.0
            or chi_min >= chi_max
            or nwindow < 2):
        log.log_fatal("radial_logchi_cov: invalid distance or window grid")
        raise SystemExit(1)

    # This discarded call only evaluates a(chi_min); a_chi keeps no static
    # state (cosmo3D.c), so it prepares nothing for the serial loop below.
    # (C lines 1076-1078)
    cosmo3D.a_chi(chi_min)

    # Same grouped layout as radial_inputs_cov: geometry[4][node] and
    # window[3][field][node], with unused roles left at zero.
    # (C lines 1080-1093; the NULL check after malloc is always false here)
    radial = radial_cov()
    if radial is None:
        log.log_fatal("radial_logchi_cov: workspace allocation failed")
        raise SystemExit(1)
    radial.nnode = nchi
    radial.nlens = structs.redshift.clustering_nbin
    radial.nsource = structs.redshift.shear_nbin
    nfield = radial.nlens+radial.nsource
    radial.geometry = basics.malloc2d(4, nchi)
    radial.window = basics.malloc3d(3, nfield, nchi)
    basics.zero3d(radial.window, 3, nfield, nchi)

    # Logarithmic step between neighbouring samples (C lines 1095-1096).
    step = math.log(chi_max/chi_min)/(nchi-1)

    # FFTLog integrates in log distance itself, so these samples carry no
    # Gaussian da measure. Store zero in that unused row explicitly.
    # The far node takes amin exactly, rather than the a_chi inversion of
    # chi_min*exp((nchi-1)*step), which can differ from amin by rounding;
    # the far sample then coincides with the first efficiency grid point.
    # (C lines 1098-1107)
    for node in range(nchi):
        distance = chi_min*math.exp(node*step)
        radial.geometry[0][node] = amin if node == nchi-1 else cosmo3D.a_chi(distance)
        radial.geometry[3][node] = 0.0

    # Distances, measure conversion and windows, as for the Limber nodes.
    # (C lines 1109-1111)
    fill_radial_cov(radial, amin, nwindow, include_ia)
    return radial


# Release the grouped arrays and their owner. Each grouped array is one
# malloc2d/malloc3d block, so one free releases all its rows; no other
# object owns a row.
# (C lines 1115-1117)
def free_radial_cov(radial: radial_cov) -> None:
    """Release this snapshot: its two grouped arrays and the struct.

    Translates: cosmolike/covariances/spectra_cov.c#free_radial_cov (3ab49b0)

    Parameters:
        radial: the snapshot from radial_inputs_cov or radial_logchi_cov.
    Returns: nothing.
    """
    # free(radial->window), free(radial->geometry), free(radial): nothing in Python (C lines 1120-1122).
    radial.window = None
    radial.geometry = None
    radial = None


# ============================================================================
# [SECTION] ALL-PAIRS LIMBER SPECTRA
# ============================================================================


# ---------------------------------------------------------------------------
# Build all Limber field spectra, with common windows and radial nodes.
#
# For fields A and B with complete windows W_A, W_B at multipole ell,
#
#   C_AB(ell) = integral dchi W_A W_B P(k,a)/f_K^2,  k = (ell+1/2)/f_K,
#
# which on the snapshot's radial rule becomes, for each output,
#
#   C_AB = sum_p [dchi_p P_p/f_K,p^2] W_A,p W_B,p,
#
# with p the radial node and dchi_p = geometry[3][p].
#
# First precompute the spectrum and complete field windows. This hoists
# power-spectrum reads and RSD evaluations out of the field-pair loop.
# Then integrate pairs in groups of two. The two SIMD lanes accumulate
# two different spectra, each in increasing radial-node order. Threads
# own different (ell, pair-group) outputs; there is no cross-thread sum.
#
# The complete windows multiply the base windows by angular factors:
#
#   lens:   W = b1 n_l H/H0 + [ell(ell+1)/(ell+1/2)^2] b_mag W_mag
#               (+ the RSD window when requested)
#   source: W = [sqrt((ell-1) ell (ell+1) (ell+2))/(ell+1/2)^2]
#               (W_kappa - C1 n_s H/H0)
#
# Magnification and shear come from angular derivatives of the lensing
# potential. W_kappa assumes the flat-sky value (k f_K)^2 = (ell+1/2)^2
# for those derivatives, which cancels the 1/k^2 of the Poisson equation.
# On the sphere the convergence that magnifies lens counts carries the
# Laplacian eigenvalue ell(ell+1), and the shear carries the spin-2 factor
# sqrt((ell+2)!/(ell-2)!); the ratios above restore them and tend to 1 at
# high ell. The core applies the shear factor to the NLA term too, since
# the alignment is also a spin-2 field.
#
# If requested, the same RSD window is added to each lens wherever that
# field appears, including lens-source pairs. Using RSD for gg but not
# gs would describe two different random fields with the same name and
# would lose the positive-semidefinite construction.
# These are the core C_ell conventions. Converting to observed shear
# spectra for unit-normalized spin kernels is a separate per-field
# rescaling; never apply that signal rescaling to white shape noise.
#
# Output and inputs must not overlap. Array entries are overwritten.
# Scratch is grouped by role and released before return. This function
# reads the current core P tables, so the snapshot and core must describe
# the same cosmology. There is no covariance cache or hidden boost.
# (C lines 1132-1189)
# ---------------------------------------------------------------------------
def limber_spectra_cov(radial: radial_cov, nell: int, ell: np.ndarray, linear: int, include_rsd: int,
                       spectra: np.ndarray) -> None:
    """Evaluate every field pair's Limber spectrum on the snapshot's common radial rule. Output rows use i-major
    triangular order (0,0),(0,1),...,(1,1),...; spectra are in the core harmonic convention, before the extra spin
    conversion in the real-space data-vector kernels; noise is not included. No cache: the caller owns the ell grid
    and output, and calls serially.

    Translates: cosmolike/covariances/spectra_cov.c#limber_spectra_cov (3ab49b0)

    Parameters:
        radial: current (immutable) snapshot from radial_inputs_cov.
        nell: number of supplied ell nodes.
        ell: [nell] finite multipoles >= 1 (does not alter Ntable).
        linear: power model: 0 = the core's run-mode Pdelta(k,a); 1 = p_lin(k,a); 2 = D(a)^2 p_lin(k,1), the
            separable linear field that the non-Limber correction subtracts.
        include_rsd: one common lens-field RSD choice, 0 or 1.
        spectra: [nfield*(nfield+1)/2][nell], written: caller-owned triangular pair rows.
    Returns: nothing; the result is written into spectra.
    """
    # Question (see the page, question 1): the C accepts ell >= 1, where the shear factor is zero.
    # Question (see radial_weights.c's page, question 1): W_RSD is called with ell+1/2 in place of the paper's ell.

    # Reject an empty grid, an unknown power or RSD mode, and multipoles
    # below 1, where the spin-2 factor would take the square root of a
    # negative number.
    # (C lines 1199-1210)
    if (nell < 1
            or (linear != 0
                and linear != 1
                and linear != 2)
            or (include_rsd != 0
                and include_rsd != 1)):
        log.log_fatal("limber_spectra_cov needs nell > 0, power mode 0..2 and RSD 0/1")
        raise SystemExit(1)
    # (C lines 1211-1218)
    for index in range(nell):
        if (not math.isfinite(ell[index])
                or ell[index] < 1.0):
            log.log_fatal("limber_spectra_cov: ell[%d]=%g; need finite ell >= 1",
                          index, ell[index])
            raise SystemExit(1)

    # nnode radial nodes; nfield fields, lenses first; npair unordered pairs
    # (A,B) with A <= B, the triangle of the symmetric field matrix.
    # (C lines 1220-1224)
    nnode = radial.nnode
    nfield = radial.nlens+radial.nsource
    npair = nfield*(nfield+1)//2

    # --- 1. ENUMERATE ALL FIELD PAIRS AND PREPARE SHARED READERS ---

    # Include pairs excluded from the data vector: the Wick contractions
    # of retained observables can still need those cross spectra. pairs[0]
    # and pairs[1] hold the two field indices of each output row, in the
    # i-major order (0,0),(0,1),...,(0,n-1),(1,1),... of the header.
    # (C lines 1226-1233)
    pairs = basics.malloc2d_int(2, npair)
    pair = 0

    # (C lines 1235-1241)
    for first in range(nfield):
        for second in range(first, nfield):
            pairs[0][pair] = first
            pairs[1][pair] = second
            pair += 1

    # The two power roles share an allocation, power[2][nnode][nell]. Role 0
    # holds k during the batched P(k,a) read, then becomes dchi*P/f_K^2;
    # role 1 stores P. Node-major rows let Pdelta_at_a locate the redshift
    # bracket once per row. Windows, window[nell][nfield][nnode], are
    # ell-major for contiguous integration over distance.
    # (C lines 1243-1249)
    power = basics.malloc3d(2, nnode, nell)
    window = basics.malloc3d(nell, nfield, nnode)

    # Touch shared core state serially before the workers read it. The
    # Pdelta call writes the run-mode latch when the run mode is "linear"
    # (see power_rows_cov); p_lin keeps no state, so its call is only a
    # harmless read. W_RSD reads the lens n(z), whose reader can build lazy
    # tables on first use; a_chi keeps no static state.
    # (C lines 1251-1265; (void) discards the values)
    if linear:
        cosmo3D.p_lin(1.0, radial.geometry[0][0])
    else:
        cosmo3D.Pdelta(1.0, radial.geometry[0][0])
    if include_rsd:
        a = radial.geometry[0][0]
        cosmo3D.a_chi(radial.geometry[1][0])
        radial_weights.W_RSD(ell[0]+0.5, a, a, 0)

    # Largest tabulated distance, converted from Mpc/h to c/H0. The shifted
    # RSD shell below must stay inside the table.
    # (C lines 1267-1270)
    chi_max = (structs.cosmology.chi[1][structs.cosmology.chi_nz-1]
               / structs.cosmology.coverH0)

    # --- 2. READ POWER ONCE PER NODE AND FORM COMPLETE FIELD WINDOWS ---

    # Under Limber, an angular mode ell samples the matter spectrum near
    # k=(ell+1/2)/f_K. At a fixed distance this P(k,a) is common to every
    # catalog pair; only their windows differ. Read all these powers once
    # per distance, and attach the projection weight dchi/f_K^2.
    # The spin, magnification and RSD factors then turn the base windows
    # into complete fields at each ell. One iteration is one distance
    # (node): it writes only that node's power and window entries, and the
    # next loop reuses its results across every catalog pairing.
    # (C lines 1272-1281)
    # OpenMP: parallel for over node, schedule(static) (C line 1282)
    power_args = None
    if accel.USE_NUMBA:  # ell+0.5 once, by NumPy's elementwise sums (the plain loop's values)
        ell_half = np.asarray(ell[:nell], dtype=np.float64)+0.5
        if not include_rsd:
            power_args = cosmo3D.p_at_a_args(bool(linear) or cosmo3D.pdelta_dispatch() == 3)
    if power_args is not None:
        # The Numba kernel of the node loop below (accel.py): the power and the radial measure of every node. For
        # linear == 2 the read is at a = 1, times the node's growth squared, formed here as the loop forms it.
        growth = np.ones(nnode)
        if linear == 2:
            for node in range(nnode):
                growth[node] = cosmo3D.growfac(radial.geometry[0][node])
        _limber_spectra_cov_power_nb(nell, ell_half, radial.geometry, linear == 2, growth, power_args,
                                     accel.threads(), power)
    else:
        for node in range(nnode):
            # (C lines 1284-1285)
            a = radial.geometry[0][node]
            fk = radial.geometry[2][node]

            # This node's rows of the two power roles. restrict promises that they
            # do not overlap, so a store to one never forces a reload of the other.
            # (C lines 1287-1290)
            k = power[0][node]
            pk = power[1][node]

            # Limber wavenumbers k = (ell+1/2)/f_K of every multipole at this
            # node, in (c/H0)^-1. All share one redshift bracket in the power
            # reader.
            # (C lines 1292-1297)
            if accel.USE_NUMBA:  # the same values by NumPy's elementwise arithmetic
                k[:nell] = ell_half/fk
            else:
                for index in range(nell):
                    k[index] = (ell[index]+0.5)/fk

            # (C lines 1299-1313)
            if linear == 2:
                # Subtract precisely the separable field used by FFTLog: its
                # anchor spectrum at a=1 times the same supplied growth squared,
                # with growfac normalized to D(1)=1. Using p_lin(k,a) instead would
                # leave a scale-dependent residual.
                cosmo3D.p_lin_at_a(1.0, k, nell, pk)
                growth = cosmo3D.growfac(a)
                for index in range(nell):
                    pk[index] *= growth*growth
            elif linear:
                cosmo3D.p_lin_at_a(a, k, nell, pk)
            else:
                cosmo3D.Pdelta_at_a(a, k, nell, pk)

            if accel.USE_NUMBA and not include_rsd:
                # The radial measure of the loop below by NumPy's elementwise arithmetic (the plain loop's values); the
                # windows, which do not depend on the power, are filled for all nodes after this loop.
                k[:nell] = radial.geometry[3][node]*pk[:nell]/(fk*fk)
                continue

            # For each ell at this distance, combine its angular factors (see the
            # header) with the base windows and optional RSD. Retain dchi*P/f_K^2
            # once per ell, instead of recomputing it for every pair of catalogs.
            # (C lines 1315-1318)
            for index in range(nell):
                # l is the multipole and ell_shift = l+1/2. The angular factors are
                # magnification = l(l+1)/(l+1/2)^2 and
                # shear = sqrt((l-1) l (l+1) (l+2))/(l+1/2)^2; l >= 1 keeps the
                # square root real.
                # (C lines 1319-1327)
                l = ell[index]
                ell_shift = l+0.5
                magnification = l*(l+1.0)/(ell_shift*ell_shift)
                shear = (math.sqrt((l-1.0)*l*(l+1.0)*(l+2.0))
                         / (ell_shift*ell_shift))

                # The k row has served the power read. Reuse it for the common
                # positive integration factor dchi*P/f_K^2 at each multipole.
                # (C lines 1329-1331)
                k[index] = radial.geometry[3][node]*pk[index]/(fk*fk)

                # The Limber form of the RSD window (W_RSD, radial_weights.c)
                # combines the lens density at chi and at a second shell
                # chi*(ell+3/2)/(ell+1/2). If that shell is beyond the supplied
                # distance table, stop rather than silently discarding its
                # contribution or extrapolating a_chi.
                # (C lines 1333-1348)
                a_shift = a
                if include_rsd:
                    chi_shift = (radial.geometry[1][node]
                                 * (ell_shift+1.0)/ell_shift)
                    if chi_shift > chi_max:
                        log.log_fatal("limber_spectra_cov: RSD distance %g exceeds %g; "
                                      "extend the distance table", chi_shift, chi_max)
                        raise SystemExit(1)
                    a_shift = cosmo3D.a_chi(chi_shift)

                # Combine contributions to one observed field before pairing fields.
                # This retains density-magnification and lensing-IA cross terms.
                # (C lines 1350-1365)
                for field in range(nfield):
                    if field < radial.nlens:
                        value = (radial.window[0][field][node]
                                 + magnification*radial.window[1][field][node])
                        if include_rsd:
                            value += radial_weights.W_RSD(ell_shift, a, a_shift, field)
                        window[index][field][node] = value
                    else:
                        window[index][field][node] = (shear
                                                      * (radial.window[1][field][node]
                                                         + radial.window[2][field][node]))

    if accel.USE_NUMBA and not include_rsd:  # the Numba kernel of the window loop above, for all nodes (accel.py)
        _limber_spectra_cov_windows_nb(np.asarray(ell[:nell], dtype=np.float64), np.asarray(radial.window),
                                       radial.nlens, accel.threads(), window)

    # --- 3. INTEGRATE EACH FIELD PAIR ON THE SAME RADIAL RULE ---

    # In Limber, a shared shell contributes W_A*W_B*P*dchi/f_K^2 to C_AB.
    # Multiplying the two windows selects matter to which both fields
    # respond; summing over shells gives their projected cross spectrum.
    # Use the same positive integration rule for every pair so this remains
    # a consistent matrix of field correlations, including unmeasured pairs
    # needed by the covariance. collapse(2) lets OpenMP divide the combined
    # (ell, pair-group) iterations among workers; one iteration is one ell
    # and two pairs. SIMD shares the matter power and radial weight, but
    # each lane keeps its own pair of windows and its own complete spectrum
    # through storage.
    # (C lines 1369-1380)
    # OpenMP: parallel for collapse(2) over (index, first_pair), schedule(static) (C line 1381)
    if accel.USE_NUMBA:
        # The Numba kernel of the same loop, the same operations in the same order (accel.py).
        out = np.empty((npair, nell))
        _limber_spectra_cov_sum_nb(window, power[0], pairs, accel.threads(), out)
        for pair in range(npair):
            if isinstance(spectra[pair], np.ndarray):  # the same copy by NumPy
                spectra[pair][:nell] = out[pair]
                continue
            for index in range(nell):
                spectra[pair][index] = out[pair, index]
    else:
        for index in range(nell):
            # At this ell, process two catalog pairs together using the prepared
            # windows. Lane 0 and lane 1 each produce one independent spectrum.
            # (C lines 1383-1385)
            for first_pair in range(0, npair, 2):
                # Repeat the last valid pair in an unused lane of an odd-sized
                # block. Only valid outputs are stored, so no padding is required.
                # (C lines 1386-1388)
                next_pair = first_pair+1 if first_pair+1 < npair else npair-1

                # Windows of the two fields of each pair at this ell: left0/right0
                # for first_pair, left1/right1 for next_pair. restrict promises the
                # compiler that no store in this loop changes these rows; two of
                # them may be the same row, which is allowed because none is written.
                # (C lines 1390-1397)
                left0 = window[index][pairs[0][first_pair]]
                right0 = window[index][pairs[1][first_pair]]
                left1 = window[index][pairs[0][next_pair]]
                right1 = window[index][pairs[1][next_pair]]

                # scalar: for each catalog pair p = first_pair (lane 0) and
                # p = next_pair (lane 1),
                #   sum = 0;
                #   for (int node=0; node<nnode; node++) {
                #     product = window[index][pairs[0][p]][node]
                #               *window[index][pairs[1][p]][node];
                #     sum = fma(product, power[0][node][index], sum);
                #   }
                #   spectra[p][index] = sum;
                # power[0][node][index] already holds dchi P/f_K^2, so the sum is the
                # radial quadrature of C_AB. SIMD carries the two pairs' sums in
                # separate lanes; it never adds one pair's sum to the other's.

                # vtotal = [C(first_pair), C(next_pair)] = [0, 0] (setzero sets both
                # lanes to 0.0). Neither lane is part of the other's sum.
                # (C lines 1399-1414)
                vtotal = simde.simde_mm_setzero_pd()

                # Walk all radial nodes in increasing order. SIMD updates the two
                # spectra together using the same dchi*P/f_K^2, but their own W_A W_B.
                # (C lines 1416-1418)
                for node in range(nnode):
                    # vleft = [left0[node], left1[node]]: the first field's window of
                    # first_pair (lane 0) and of next_pair (lane 1) at this node.
                    # set_pd takes lane 1 first and lane 0 last.
                    # (C lines 1419-1422)
                    vleft = simde.simde_mm_set_pd(left1[node], left0[node])

                    # vright = [right0[node], right1[node]]: the second field's window
                    # of each pair, in the same lane order as vleft.
                    # (C lines 1424-1426)
                    vright = simde.simde_mm_set_pd(right1[node], right0[node])

                    # vmeasure = [w, w] with w = power[0][node][index] = dchi P/f_K^2
                    # at this node and ell: set1 copies the shared weight into both
                    # lanes.
                    # (C lines 1428-1431)
                    vmeasure = simde.simde_mm_set1_pd(power[0][node][index])

                    # scalar: product = window of field A times window of field B.
                    # mul multiplies lane by lane: vproduct = [W_A W_B of first_pair,
                    # W_A W_B of next_pair], each rounded once, with no cross-lane
                    # products.
                    # (C lines 1433-1437)
                    vproduct = simde.simde_mm_mul_pd(vleft, vright)

                    # scalar: sum = fma(product, power[0][node][index], sum) per pair.
                    # fmadd computes vproduct*vmeasure + vtotal in each lane, adding
                    # this node's W_A W_B dchi P/f_K^2 to that pair's own radial sum,
                    # with one rounding per lane where the processor has a fused
                    # instruction.
                    # (C lines 1439-1444)
                    vtotal = simde.simde_mm_fmadd_pd(vproduct, vmeasure, vtotal)

                # (C line 1447)
                result = np.zeros(2)

                # result[0..1] = [C(first_pair), C(next_pair)]: storeu writes lane 0
                # to result[0] and lane 1 to result[1]. This ordinary two-double
                # array needs no special vector alignment.
                # (C lines 1449-1452)
                simde.simde_mm_storeu_pd(result, vtotal)

                # scalar: spectra[p][index] = sum. Store only real pairs: for an odd
                # pair count the last group's lane 1 repeats first_pair and is
                # discarded, so each output row is written once.
                # (C lines 1454-1460)
                spectra[first_pair][index] = result[0]
                if first_pair+1 < npair:
                    spectra[first_pair+1][index] = result[1]

    # Release the scratch: one free per grouped array.
    # free(window), free(power), free(pairs): nothing in Python (C lines 1464-1467).
    window = None
    power = None
    pairs = None


@accel.njit_parallel
def _limber_spectra_cov_sum_nb(window, measure, pairs, nchunk, out):
    """Numba kernel of limber_spectra_cov's radial sums: out[p][index] = the sum over nodes, in order, of
    fma(window[index][A_p][node]*window[index][B_p][node], measure[node][index], total), the arithmetic of one lane
    of the C's two-lane SIMD loop (each pair's own total; one product, then one fused multiply-add per node).

    At each multipole four pairs' sums advance together along the nodes (each still its own chain, in node order,
    its total in a local variable), so that the independent chains overlap in the processor's pipelines; the
    multipoles are split into nchunk contiguous chunks spread over the threads (accel.prange), each chunk with its
    own row for the measure of one multipole.

    Parameters: window [nell][nfield][nnode]; measure [nnode][nell] (dchi P/f_K^2); pairs [2][npair] (int);
        nchunk; out [npair][nell], written.
    Returns: nothing.
    """
    nell = window.shape[0]
    nnode = window.shape[2]
    npair = pairs.shape[1]
    for chunk in accel.prange(nchunk):
        weights = np.empty(nnode)
        for index in range(chunk*nell//nchunk, (chunk+1)*nell//nchunk):
            for node in range(nnode):
                weights[node] = measure[node, index]
            rows = window[index]
            pair = 0
            while pair+4 <= npair:
                left0 = rows[pairs[0, pair]]
                right0 = rows[pairs[1, pair]]
                left1 = rows[pairs[0, pair+1]]
                right1 = rows[pairs[1, pair+1]]
                left2 = rows[pairs[0, pair+2]]
                right2 = rows[pairs[1, pair+2]]
                left3 = rows[pairs[0, pair+3]]
                right3 = rows[pairs[1, pair+3]]
                total0 = 0.0
                total1 = 0.0
                total2 = 0.0
                total3 = 0.0
                for node in range(nnode):
                    weight = weights[node]
                    total0 = accel.fma(left0[node]*right0[node], weight, total0)
                    total1 = accel.fma(left1[node]*right1[node], weight, total1)
                    total2 = accel.fma(left2[node]*right2[node], weight, total2)
                    total3 = accel.fma(left3[node]*right3[node], weight, total3)
                out[pair, index] = total0
                out[pair+1, index] = total1
                out[pair+2, index] = total2
                out[pair+3, index] = total3
                pair += 4
            while pair < npair:  # the last one to three pairs, one chain at a time
                left0 = rows[pairs[0, pair]]
                right0 = rows[pairs[1, pair]]
                total0 = 0.0
                for node in range(nnode):
                    total0 = accel.fma(left0[node]*right0[node], weights[node], total0)
                out[pair, index] = total0
                pair += 1


@accel.njit_parallel
def _limber_spectra_cov_power_nb(nell, ell_half, geometry, anchored, growth, power_args, nchunk, power):
    """Parallel Numba kernel of limber_spectra_cov's loop over the distance nodes without RSD, the power half: at
    each node the Limber wavenumbers k = (ell+1/2)/f_K, the power there (p_lin_at_a or p_nonlin_at_a through
    their twins, the z cell once per node), and the radial measure dchi P/f_K^2, in the plain loop's operations;
    the nodes are split into nchunk contiguous chunks spread over the threads (accel.prange), each node writing
    only its own rows.

    Parameters: nell; ell_half [nell], ell+1/2; geometry [4][nnode] (a, chi, f_K, dchi); anchored: true for
        linear == 2, the read at a = 1 times growth[node]^2; growth [nnode], D(a) (read only if anchored);
        power_args, the tuple of cosmo3D.p_at_a_args; nchunk; power [2][nnode][nell], written: [0] the measure,
        [1] the power.
    Returns: nothing.
    """
    nnode = geometry.shape[1]
    for chunk in accel.prange(nchunk):
        for node in range(chunk*nnode//nchunk, (chunk+1)*nnode//nchunk):
            a = geometry[0, node]
            fk = geometry[2, node]
            cell, dy = cosmo3D._p_zcell_nb(1.0 if anchored else a, power_args)
            for index in range(nell):
                pk = cosmo3D._p_read_nb(ell_half[index]/fk, cell, dy, power_args)
                if anchored:
                    pk *= growth[node]*growth[node]
                power[1, node, index] = pk
                power[0, node, index] = geometry[3, node]*pk/(fk*fk)


@accel.njit_parallel
def _limber_spectra_cov_windows_nb(ell, base, nlens, nchunk, window):
    """Numba kernel of limber_spectra_cov's window loop without RSD, for all nodes: each field's complete window at
    each multipole, density plus magnification for lens fields, the spin factor times (lensing + NLA) for source
    fields, each value by the plain loop's operations, filled in the array's order (multipole, field, node).

    Parameters: ell [nell]; base [3][nfield][nnode], the snapshot's windows; nlens; nchunk, the contiguous chunks
        of multipoles spread over the threads (accel.prange); window [nell][nfield][nnode], written.
    Returns: nothing.
    """
    nell = ell.shape[0]
    nfield = base.shape[1]
    nnode = window.shape[2]
    for chunk in accel.prange(nchunk):
        for index in range(chunk*nell//nchunk, (chunk+1)*nell//nchunk):
            l = ell[index]
            ell_shift = l+0.5
            magnification = l*(l+1.0)/(ell_shift*ell_shift)
            shear = (math.sqrt((l-1.0)*l*(l+1.0)*(l+2.0))
                     / (ell_shift*ell_shift))
            for field in range(nfield):
                if field < nlens:
                    for node in range(nnode):
                        window[index, field, node] = (base[0, field, node]
                                                      + magnification*base[1, field, node])
                else:
                    for node in range(nnode):
                        window[index, field, node] = (shear
                                                      * (base[1, field, node]
                                                         + base[2, field, node]))


@accel.njit
def _fill_radial_cov_nb(nnode, nlens, amin, inv_da, lensing_front, chi_args, lens_args, source_args, bias_args,
                        efficiency, geometry, window):
    """Numba kernel of fill_radial_cov's loop over the samples, for a flat cosmology (f_K = chi) and without the
    NLA window: each sample's distances, measure, and base windows, with chi_all, nz_lens_photoz, nz_source_photoz,
    gb1, and gbmag through their twins, in the plain loop's operations and order.

    Parameters: nnode, nlens, amin: as there; inv_da, (nwindow-1)/(1-amin); lensing_front, 1.5 Omega_m; chi_args,
        lens_args, source_args, bias_args: the twins' arguments; efficiency [nfield][nwindow]; geometry [4][nnode],
        rows 1 and 2 written, row 3 multiplied by dchi/da; window [3][nfield][nnode], rows 0 and 1 written.
    Returns: -1, or the first sample with a nonpositive distance or measure (the samples before it are filled).
    """
    nfield = window.shape[1]
    for node in range(nnode):
        a = geometry[0, node]
        z = 1.0/a-1.0
        chi, dchida = cosmo3D._chi_all_nb(a, chi_args)
        fk = chi
        if (not (fk > 0.0)
                or not (dchida > 0.0)):
            return node
        hubble = 1.0/((a*a)*dchida)
        geometry[1, node] = chi
        geometry[2, node] = fk
        geometry[3, node] *= dchida
        position = (a-amin)*inv_da
        left = int(position)
        fraction = position-left
        prefactor = lensing_front*fk/a
        for field in range(nfield):
            g = ((1.0-fraction)*efficiency[field, left]
                 + fraction*efficiency[field, left+1])
            if field < nlens:
                window[0, field, node] = (bias._gb1_nb(z, field, bias_args)
                                          * (redshift_spline._nz_lens_photoz_nb(1./a-1, field, lens_args)*hubble))
                window[1, field, node] = (bias._gbmag_nb(z, field, bias_args)
                                          * prefactor*g)
            else:
                source = field-nlens
                window[0, field, node] = redshift_spline._nz_source_photoz_nb(1.0/a-1.0, source, source_args)*hubble
                window[1, field, node] = prefactor*g
    return -1


@accel.njit
def _lensing_efficiency_cov_density_nb(amin, da, nlens, chi_args, lens_args, source_args, distance, density):
    """Numba kernel of lensing_efficiency_cov's grid and n(z) loops: chi(a) on the uniform-a grid (0 at a = 1) and
    n(z)/a^2 of every field, with chi, nz_lens_photoz, and nz_source_photoz through their twins, in the plain loops'
    operations (the midpoint path of the photo-z functions).

    Parameters: amin, da, nlens: as lensing_efficiency_cov's; chi_args, lens_args, source_args: the twins'
        arguments; distance [nwindow] and density [nfield][nwindow], written.
    Returns: nothing.
    """
    nfield = density.shape[0]
    nwindow = density.shape[1]
    for node in range(nwindow):
        a = 1.0 if node == nwindow-1 else amin+node*da
        distance[node] = cosmo3D._chi_all_nb(a, chi_args)[0]
    distance[nwindow-1] = 0.0
    for field in range(nfield):
        for node in range(nwindow):
            a = 1.0 if node == nwindow-1 else amin+node*da
            z = 1.0/a-1.0
            if field < nlens:
                density[field, node] = redshift_spline._nz_lens_photoz_nb(z, field, lens_args)/(a*a)
            else:
                density[field, node] = redshift_spline._nz_source_photoz_nb(z, field-nlens, source_args)/(a*a)


@accel.njit
def _lensing_efficiency_cov_nb(distance, density, da, efficiency):
    """Numba kernel of lensing_efficiency_cov's cumulative trapezoid sums, one SIMD lane per integral (lane 0 the
    density, lane 1 the density over the distance, 0 at the last node), in the plain loop's operations and order.

    Parameters: distance [nwindow] (chi, 0 at a = 1); density [nfield][nwindow], n(z)/a^2; da;
        efficiency [nfield][nwindow], written: A - chi B.
    Returns: nothing.
    """
    nfield = density.shape[0]
    nwindow = density.shape[1]
    half = da/2.0
    for field in range(nfield):
        previous0 = 0.0
        previous1 = 0.0
        integral0 = 0.0
        integral1 = 0.0
        for node in range(nwindow):
            current0 = density[field, node]
            inverse_distance = 0.0
            if node < nwindow-1:
                inverse_distance = 1.0/distance[node]
            current1 = density[field, node]*inverse_distance
            if node > 0:
                integral0 = accel.fma(half, previous0 + current0, integral0)
                integral1 = accel.fma(half, previous1 + current1, integral1)
            efficiency[field, node] = integral0-distance[node]*integral1
            previous0 = current0
            previous1 = current1
