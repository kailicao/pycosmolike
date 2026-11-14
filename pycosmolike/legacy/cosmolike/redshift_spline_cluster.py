"""Redshift distributions of the cluster sample and the tomographic pair maps of the cluster two-point blocks: the
selection kernels <phi_i|z> resampled on a uniform fine z grid, the normalized cluster n(z) (volume or abundance
kernel), its lensing efficiency g(a), the integration limits, and the maps between a flat pair index and the bins of
a cs, cg, or cc pair. The cluster analog of redshift_spline.py.

Translates cosmolike/redshift_spline_cluster.h and cosmolike/redshift_spline_cluster.c (cocoa-cosmolike-core
3ab49b0). The header holds declarations only (its comments are quoted below as "header lines"); the three anonymous
static structs of the C (`phi_`, `kernel_`, `pairs_`) are module-level instances of the classes `phi_struct`,
`kernel_struct`, `pairs_struct`. CosmoLike's logging goes through `log.py` by the C names.

Header (lines 7-15):

  CLUSTER REDSHIFT DISTRIBUTIONS

  Inputs: cluster.zdist_table (selection kernels <phi_i|z_true>, set from
  Python) and their support cluster.zdist_z, the nominal z_lambda edges
  cluster.zbin, cluster.kernel_mode (structs_cluster.h).
  Index names: ni = cluster redshift bin, nl = richness bin, ns = source
  bin, ng = lens bin.

File comment (C lines 1-49):

  Redshift distributions of the cluster sample and the tomographic pair
  maps of the cluster two-point blocks, for the 4x2pt + N analysis
  (DES Y6 methods paper, arXiv 2503.13631; Y1 choices: arXiv 2008.10757).
  The cluster analog of redshift_spline.c.

  Data flow:

    Python selection kernels <phi_i|z>          (cluster.zdist_table)
      -> uniform fine z grid, one per bin       (phi_cluster)
      -> n(z) = dV/dz <phi_i|z> [n_A(z)] / norm on the same grid
                                                (nz_cluster)
      -> lensing efficiency g(a) of that n(z), for cluster magnification,
         by the factored cumulative trapezoid   (g_cluster)
      -> radial weights W_cluster, W_mag_cluster (radial_weights_cluster.c)
      -> Limber integrals                       (cosmo2D_cluster.c)

  These inputs are selection probabilities at specified true-redshift
  points, not histogram densities. Their integral over z need not be one.
  The galaxy-histogram option photoz_histogram_akima therefore belongs to
  redshift_spline.c, including the source/lens samples of a cluster analysis.
  Here the normalized cluster n(z) is constructed AFTER multiplying the
  selection by the volume element and, optionally, the predicted abundance.

  In a DES cluster run, both files therefore matter, for different reasons:
    - galaxy source/lens histograms use the chosen cubic or Akima reader;
    - cluster selection probabilities keep their linear interpolation here.
  Applying histogram normalization or 3/5/7 repetition to a selection
  probability would change the meaning of the supplied cluster model.

  Units (the library's): z dimensionless, comoving distance chi in c/H0,
  dV/dz per steradian in (c/H0)^3, n(z) per unit z (integrates to 1).

  Caching idiom (the one of redshift_spline.c and halo.c): each table
  stores the uint64 keys it was built with (cosmology.random,
  Ntable.random, cluster.random_*) and refills when fdiff2 sees a
  different one. A refill is not thread-safe: the first call after any
  key change must run outside OpenMP regions. cluster_warmup (halo_cluster.c)
  does that for the kernel tables: one call of phi_cluster, nz_cluster
  and g_cluster fills every bin and every richness row, because each
  builder below fills all of them at once. The pair maps are warmed by
  the interface (any accessor call, see the pair-map banner).

  Nothing in this file writes the nominal bin edges cluster.zbin or the
  kernel support cluster.zdist_z (both [RANGE_MIN|RANGE_MAX][bin]): the
  tables copy them.

Question (see the page, question 1): the factorization g = P - chi Q and dV/dz = chi^2/(H/H0) assume f_K = chi (a
flat universe); W_mag_cluster takes f_K.
"""

import math

import numpy as np

from pycosmolike.legacy import log
from pycosmolike.legacy.cosmolike import basics, cosmo3D, halo_cluster, structs, structs_cluster


# ============================================================================
# [SECTION] INTEGRATION LIMITS AND NOMINAL BIN CENTERS
# ============================================================================


# ---------------------------------------------------------------------------
# Lower scale-factor bound of line-of-sight integrals over cluster bin ni:
# the far edge of the support of <phi_ni|z>,
#
#   a_min = 1/(1 + zdist_zmax[ni]).
#
# The support (not the nominal z_lambda edges zbin_min/max) is the right
# range: a Gaussian photo-z kernel leaks beyond the nominal edges.
# ---------------------------------------------------------------------------
def amin_cluster(ni: int) -> float:
    """The smallest scale factor where <phi_ni|z> can be nonzero, 1/(1 + zdist_zmax[ni]).

    Translates: cosmolike/redshift_spline_cluster.c#amin_cluster (3ab49b0)

    Parameters:
        ni: cluster redshift bin (0 .. cluster.zdist_nbin - 1)
    Returns:
        smallest scale factor where <phi_ni|z> can be nonzero
    """
    # Range check, then the bound (C lines 89-94).
    if ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1:
        log.log_fatal("invalid bin input ni = %d (zdist_nbin = %d)", ni,
                      structs_cluster.cluster.zdist_nbin)
        raise SystemExit(1)
    return 1.0/(1.0 + structs_cluster.cluster.zdist_z[structs.RANGE_MAX][ni])


# ---------------------------------------------------------------------------
# Upper scale-factor bound of line-of-sight integrals over cluster bin ni:
# the near edge of the support of <phi_ni|z>,
#
#   a_max = 1/(1 + zdist_zmin[ni]).
#
# The cluster density kernel vanishes in front of it; the magnification
# kernel does not (g_cluster is nonzero up to a = 1), so the Limber
# integrals of magnification terms extend beyond a_max.
# ---------------------------------------------------------------------------
def amax_cluster(ni: int) -> float:
    """The largest scale factor where <phi_ni|z> can be nonzero, 1/(1 + zdist_zmin[ni]).

    Translates: cosmolike/redshift_spline_cluster.c#amax_cluster (3ab49b0)

    Parameters:
        ni: cluster redshift bin (0 .. cluster.zdist_nbin - 1)
    Returns:
        largest scale factor where <phi_ni|z> can be nonzero
    """
    # Range check, then the bound (C lines 116-121).
    if ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1:
        log.log_fatal("invalid bin input ni = %d (zdist_nbin = %d)", ni,
                      structs_cluster.cluster.zdist_nbin)
        raise SystemExit(1)
    return 1.0/(1.0 + structs_cluster.cluster.zdist_z[structs.RANGE_MIN][ni])


# ---------------------------------------------------------------------------
# Nominal midpoint of the z_lambda bin ni,
#
#   zbar = (zbin_min[ni] + zbin_max[ni])/2,
#
# the zbar of the selection bias (eq 23 of 2503.13631) and of the physical
# scale cuts. Read from the nominal edges, never from the kernel support.
# ---------------------------------------------------------------------------
def zmid_cluster(ni: int) -> float:
    """The nominal midpoint (zbin_min[ni] + zbin_max[ni])/2 of the z_lambda bin ni.

    Translates: cosmolike/redshift_spline_cluster.c#zmid_cluster (3ab49b0)

    Parameters:
        ni: cluster redshift bin (0 .. cluster.zdist_nbin - 1)
    Returns:
        nominal bin midpoint (aborts if the nominal edges were never set)
    """
    # Range check (C lines 141-145).
    if ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1:
        log.log_fatal("invalid bin input ni = %d (zdist_nbin = %d)", ni,
                      structs_cluster.cluster.zdist_nbin)
        raise SystemExit(1)

    # The nominal edges must be set, then their midpoint (C lines 146-152).
    if not (structs_cluster.cluster.zbin[structs.RANGE_MAX][ni] > structs_cluster.cluster.zbin[structs.RANGE_MIN][ni]):
        log.log_fatal("nominal z_lambda edges of cluster bin %d not set "
                      "(zbin_min = %e, zbin_max = %e)", ni, structs_cluster.cluster.zbin[structs.RANGE_MIN][ni],
                      structs_cluster.cluster.zbin[structs.RANGE_MAX][ni])
        raise SystemExit(1)
    return 0.5*(structs_cluster.cluster.zbin[structs.RANGE_MIN][ni]
                + structs_cluster.cluster.zbin[structs.RANGE_MAX][ni])


# ============================================================================
# [SECTION] SELECTION KERNEL <phi_i|z> ON A UNIFORM FINE z GRID
# ============================================================================
#
# <phi_i|z> is the probability that a cluster at true redshift z has its
# photometric redshift z_lambda in bin i (Y1 eq 6). Python passes it as a
# table (cluster.zdist_table, layout in structs_cluster.h): a top-hat, the
# erf edges of a Gaussian photo-z kernel, or a kernel measured from
# randoms. The z column holds sample points: table[i][j] is <phi_i|z_j>.
#
# Model: <phi_i|z> is the piecewise-linear interpolant of that table on
# the support [zdist_zmin[i], zdist_zmax[i]] and exactly 0 outside it.
# (The Python reference reproduces it with numpy.interp plus the cut.)
#
# Support convention (set by the interface): the zero nodes that bracket
# the nonzero values of the column, so the cut removes nothing of the
# interpolant. It matters for kernels whose edges are ramps: a top-hat
# tabulated with 0.5 on its edge nodes has the area of a sharp edge at
# that node only if both half-cells of the ramp are kept; a support
# starting at the first nonzero node (the lens n(z) loader's rule) drops
# dz/4 at each edge. A top-hat tabulated with 1 on its edge nodes and a
# support starting there instead gets a sharp edge at the node.
#
# As in the galaxy readers, a cached uniform grid avoids a search at each
# query. The interpolation differs: this selection model stays linear.
# Each cluster bin has its own grid ending exactly on its support edges.
# (C lines 157-182)


# ---------------------------------------------------------------------------
# Reference step of the fine grid: its step is at most
# DZ_FINE_REFERENCE/Ntable.nz_fine_sampling_factor. The narrowest feature
# of a cluster kernel is the erf edge of a Gaussian photo-z,
# sigma_z = 0.006 (1 + z) for redMaPPer; at the baseline sampling factor
# (5) this bound is the 5e-4 that puts more than ten nodes per sigma_z,
# and every accuracy boost refines it.
# (C lines 185-193)
# ---------------------------------------------------------------------------
DZ_FINE_REFERENCE = 2.5e-3

# ---------------------------------------------------------------------------
# Round-off guard, in units of one step, for the ceil() that counts
# steps: a support spanning a whole number of input steps keeps its fine
# nodes on the input nodes instead of gaining one extra, shifted step.
# (C lines 195-200)
# ---------------------------------------------------------------------------
ALIGNMENT_SLACK = 1.0e-6


# ---------------------------------------------------------------------------
# The fine-grid tables of <phi_i|z>, built by selection_kernel_table (its
# header); zero at program start, so the first call builds. The grid
# geometry is shared with the n(z) tables of the next section.
# ---------------------------------------------------------------------------
class phi_struct:
    """The fine-grid tables of <phi_i|z> (an anonymous static struct in the C), zero at program start.

    Translates: cosmolike/redshift_spline_cluster.c#phi_ (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields, zero as C's static storage gives (C lines 208-217).
        self.cache: np.ndarray = np.zeros(2, dtype=np.uint64)  # [0] Ntable.random, [1] cluster.random_zdist
        self.nbin: int = 0  # cluster redshift bins of the allocation
        self.n: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.int32)  # fine z nodes of bin ni, both edges
        #                                                                         included
        self.zmin: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS)  # support of bin ni = first fine node
        self.zmax: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS)  # support of bin ni = last fine node
        self.dz: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS)  # fine z step of bin ni
        self.inv_dz: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS)  # 1/dz: the direct index is one multiply
        self.phi: np.ndarray | None = None  # double**: [nbin][max n] <phi_i|z_k> at the nodes


# The table, a file-level static (C line 217).
phi_ = phi_struct()


# ---------------------------------------------------------------------------
# Redshift of fine node k of bin ni. The last node is the support edge
# itself (not zmin + (n - 1) dz, which can differ from it by round-off).
# ---------------------------------------------------------------------------
def fine_z_node(ni: int, k: int) -> float:
    """The redshift of fine node k of bin ni; the last node is the support edge zmax itself.

    Translates: cosmolike/redshift_spline_cluster.c#fine_z_node (3ab49b0)

    Parameters:
        ni: cluster redshift bin
        k: fine node (0 .. phi_.n[ni] - 1)
    Returns:
        the redshift of the node
    """
    # The last node, then the others (C lines 226-229).
    if k == phi_.n[ni] - 1:
        return phi_.zmax[ni]
    return phi_.zmin[ni] + k*phi_.dz[ni]


# ---------------------------------------------------------------------------
# Linear read, at z inside the support of bin ni, of a table sampled on
# the fine z grid of bin ni (phi_.phi[ni] or an n(z) row).
#
#   r = (z - zmin)/dz   fractional node index (one multiply, no search)
#   k = floor(r)        left node of the bracketing cell (clamped so the
#                       support edge z = zmax reads the last cell)
#   f(z) = f_k + (r - k) (f_{k+1} - f_k)
# ---------------------------------------------------------------------------
def fine_z_read(table: np.ndarray, ni: int, z: float) -> float:
    """The linear read at z of a table sampled on the fine z grid of bin ni, by direct index.

    Translates: cosmolike/redshift_spline_cluster.c#fine_z_read (3ab49b0)

    Parameters:
        table: values at the fine nodes of bin ni (phi_.phi[ni] or an n(z) row)
        ni: cluster redshift bin
        z: redshift inside the support of bin ni
    Returns:
        the linearly interpolated value at z
    """
    # The fractional node index (C line 245).
    r = (z - phi_.zmin[ni])*phi_.inv_dz[ni]

    # The left node, clamped to the first and last cells (C lines 247-253).
    k = int(r)  # (int) r: truncation toward zero
    if k > phi_.n[ni] - 2:
        k = phi_.n[ni] - 2
    if k < 0:
        k = 0

    # The linear read (C lines 255-256).
    t = r - float(k)
    return table[k] + t*(table[k+1] - table[k])


# ---------------------------------------------------------------------------
# Builds phi_: <phi_i|z> of every cluster bin on its own uniform fine z
# grid spanning exactly the support [zdist_zmin[i], zdist_zmax[i]].
#
# Fine step: dz_input/r, with dz_input the smallest step of the input z
# column and r the smallest integer that brings the step below
# DZ_FINE_REFERENCE/Ntable.nz_fine_sampling_factor. Because r is an
# integer, when the support edges sit on input nodes of a uniform table
# (they do under the support convention of the section banner) every
# input node is a fine node, and the linear read of the fine table
# reproduces the input interpolant exactly.
#
# Why a linear read and not the house cubic spline (the nz_lens_photoz
# read): a top-hat kernel, or any kernel with a sharp edge, has a jump.
# An interpolating cubic spline through a unit step overshoots by about
# 11% on both sides and rings with alternating sign, decaying only by
# 2 - sqrt(3) per node: <phi|z> would be negative just outside the bin
# and above 1 just inside, i.e. a negative cluster density. The linear
# read is monotone between nodes, so it never leaves the range of the
# input values; for a smooth erf edge its error is phi'' dz^2/8, small at
# the fine step above, and it integrates to second order (the kernel
# enters the observables only through integrals).
#
# Aborts: no table loaded, bin counts out of range, z column not strictly
# increasing, support not inside the table or not above z = 0 (g_cluster
# divides by chi(z) on the support), negative or non-finite kernel value.
#
# Cache invalidation: Ntable.random (nz_fine_sampling_factor) or
# cluster.random_zdist (the kernels, their z column and support).
# ---------------------------------------------------------------------------
def selection_kernel_table() -> None:
    """Build phi_, the selection kernels <phi_i|z> of every cluster bin on its uniform fine z grid, when a cache key
    changed.

    Translates: cosmolike/redshift_spline_cluster.c#selection_kernel_table (3ab49b0)
    """
    cluster = structs_cluster.cluster

    if (phi_.phi is None
            or basics.fdiff2(phi_.cache[0], structs.Ntable.random)
            or basics.fdiff2(phi_.cache[1], cluster.random_zdist)):
        # --- 1. INPUT CHECKS ---
        # Resampling needs ordered z coordinates and nonempty support inside
        # the supplied table. Establish those ranges before allocating grids.
        # (C lines 296-321)
        nbin = cluster.zdist_nbin
        nz_input = cluster.zdist_nz

        if cluster.zdist_table is None:
            log.log_fatal("cluster selection kernels <phi_i|z> not loaded")
            raise SystemExit(1)

        if nbin < 1 or nbin > structs.MAX_SIZE_ARRAYS:
            log.log_fatal("invalid number of cluster redshift bins = %d", nbin)
            raise SystemExit(1)

        if nz_input < 2:
            log.log_fatal("cluster kernel table needs >= 2 z rows (got %d)", nz_input)
            raise SystemExit(1)

        if structs.Ntable.nz_fine_sampling_factor < 1:
            log.log_fatal("invalid Ntable.nz_fine_sampling_factor = %d",
                          structs.Ntable.nz_fine_sampling_factor)
            raise SystemExit(1)

        # The smallest step of the z column, which must increase strictly (C lines 323-336).
        z_input = cluster.zdist_table[nbin]  # z column

        dz_input = z_input[1] - z_input[0]
        for j in range(nz_input-1):
            step = z_input[j+1] - z_input[j]

            if not (step > 0.0):
                log.log_fatal("cluster kernel z column not strictly increasing at "
                              "row %d", j)
                raise SystemExit(1)

            dz_input = min(dz_input, step)  # fmin

        # Each bin's support: above z = 0 and inside the table (C lines 338-353).
        for ni in range(nbin):
            zmin = cluster.zdist_z[structs.RANGE_MIN][ni]
            zmax = cluster.zdist_z[structs.RANGE_MAX][ni]

            if not (zmin > 0.0) or not (zmax > zmin):
                log.log_fatal("invalid support of cluster bin %d: [%e, %e] (need "
                              "0 < zmin < zmax)", ni, zmin, zmax)
                raise SystemExit(1)

            if zmin < z_input[0] or zmax > z_input[nz_input-1]:
                log.log_fatal("support of cluster bin %d, [%e, %e], leaves the kernel "
                              "table [%e, %e]", ni, zmin, zmax, z_input[0], z_input[nz_input-1])
                raise SystemExit(1)

        # --- 2. FINE STEP: AN INTEGER SUBDIVISION OF THE INPUT STEP ---
        # Resolve the kernel's narrow edges while retaining the original knots
        # for uniform inputs. Integer subdivision avoids shifting every kink
        # relative to the lookup grid when the accuracy setting changes.
        # (C lines 355-367)
        dz_bound = \
            DZ_FINE_REFERENCE/(float(structs.Ntable.nz_fine_sampling_factor))

        refinement = int(math.ceil(dz_input/dz_bound - ALIGNMENT_SLACK))
        if refinement < 1:
            refinement = 1

        dz_target = dz_input/(float(refinement))

        # --- 3. ONE UNIFORM GRID PER BIN, ENDS ON THE SUPPORT EDGES ---
        # Fix both endpoints and adjust the step within this bin. This keeps
        # the boundary ramps inside the integration range and gives a direct
        # arithmetic index for subsequent queries.
        # (C lines 369-392)
        n_max = 0
        for ni in range(nbin):
            width = \
                cluster.zdist_z[structs.RANGE_MAX][ni] - cluster.zdist_z[structs.RANGE_MIN][ni]

            n_steps = int(math.ceil(width/dz_target - ALIGNMENT_SLACK))
            if n_steps < 1:
                n_steps = 1

            phi_.n[ni] = n_steps + 1
            phi_.zmin[ni] = cluster.zdist_z[structs.RANGE_MIN][ni]
            phi_.zmax[ni] = cluster.zdist_z[structs.RANGE_MAX][ni]
            phi_.dz[ni] = width/(float(n_steps))
            phi_.inv_dz[ni] = 1.0/phi_.dz[ni]

            if phi_.n[ni] > n_max:
                n_max = int(phi_.n[ni])

        # --- 4. ALLOCATION ---
        # A common row capacity accommodates the largest grid; phi_.n records
        # how many entries are valid in each bin. Discard the previous table
        # only after the new grid dimensions have been determined.
        # (C lines 394-403)
        if phi_.phi is not None:
            # free(phi_.phi): nothing in Python
            phi_.phi = None

        phi_.nbin = nbin
        phi_.phi = basics.malloc2d(nbin, n_max)

        # --- 5. LINEAR RESAMPLING OF THE INPUT ONTO THE FINE NODES ---
        # This step preserves straight segments when the fine grid contains
        # their original endpoints. It does not infer a smooth galaxy n(z):
        # phi is a selection probability, before volume/abundance weighting.
        # Fine and input nodes are both sorted, so the input cell holding
        # node k is found by walking one index forward (no search).
        # (C lines 405-433)
        for ni in range(nbin):
            phi_input = cluster.zdist_table[ni]

            j = 0  # input cell [z_j, z_{j+1}] holding the current node
            for k in range(phi_.n[ni]):
                z = fine_z_node(ni, k)

                while j < nz_input - 2 and z_input[j+1] <= z:
                    j += 1

                t = (z - z_input[j])/(z_input[j+1] - z_input[j])
                phi = phi_input[j] + t*(phi_input[j+1] - phi_input[j])

                if not math.isfinite(phi) or phi < 0.0:
                    log.log_fatal("cluster kernel <phi_%d|z = %e> = %e: must be finite "
                                  "and >= 0", ni, z, phi)
                    raise SystemExit(1)

                phi_.phi[ni][k] = phi

        # --- 6. CACHE TAGS: THE INPUTS THE TABLE NOW HOLDS ---
        # (C lines 435-437)
        phi_.cache[0] = structs.Ntable.random
        phi_.cache[1] = cluster.random_zdist


# ---------------------------------------------------------------------------
# Selection kernel <phi_ni|z> at true redshift z: the piecewise-linear
# interpolant of the Python table inside the support [zdist_zmin[ni],
# zdist_zmax[ni]] (edges included), 0 outside. Read linearly from the
# fine grid of selection_kernel_table (its header explains why linear).
#
# Header (lines 23-27): Selection kernel <phi_ni|z> at true redshift z (0
# outside the support), read from a uniform fine-z table (the
# nz_lens_photoz design).
# ---------------------------------------------------------------------------
def phi_cluster(z: float, ni: int) -> float:
    """The selection kernel <phi_ni|z> at true redshift z, read linearly from the fine grid; 0 outside the support.

    Translates: cosmolike/redshift_spline_cluster.c#phi_cluster (3ab49b0)

    Parameters:
        z: true redshift
        ni: cluster redshift bin (0 .. cluster.zdist_nbin - 1)
    Returns:
        <phi_ni|z>, dimensionless probability
    """
    # The table, then the range check (C lines 457-463).
    selection_kernel_table()

    if ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1:
        log.log_fatal("invalid bin input ni = %d (zdist_nbin = %d)", ni,
                      structs_cluster.cluster.zdist_nbin)
        raise SystemExit(1)

    # Zero outside the support, else the linear read (C lines 465-468).
    if z < phi_.zmin[ni] or z > phi_.zmax[ni]:
        return 0.0
    return fine_z_read(phi_.phi[ni], ni, z)


# ============================================================================
# [SECTION] CLUSTER n(z) AND ITS LENSING EFFICIENCY g(a)
# ============================================================================
#
# Radial distribution of clusters of redshift bin i (and richness bin A),
# per unit z:
#
#   CLUSTER_KERNEL_VOLUME     n_i(z)  = dV/dz <phi_i|z>        / norm_i
#                                       (Y1 eq 15; what DES ran)
#   CLUSTER_KERNEL_ABUNDANCE  n_iA(z) = dV/dz <phi_i|z> n_A(z) / norm_iA
#                                       (the integrand of the counts, eq 16)
#
# with dV/dz = chi^2/(H/H0) per steradian and n_A(z) = ncl_richness
# (halo_cluster.c). Both are tabulated on the fine z grid of phi_, so the
# Limber integrals read them with one multiply and one linear read per
# node, never re-evaluating dV/dz. The volume kernel does not depend on
# the richness bin: its table has one row, shared by every nl.
# (C lines 473-489)


# ---------------------------------------------------------------------------
# The n(z) and g(a) tables, built and refilled by cluster_kernel_tables
# (its header); zero at program start, so the first call builds.
# ---------------------------------------------------------------------------
class kernel_struct:
    """The n(z) and g(a) tables (an anonymous static struct in the C), zero at program start.

    Translates: cosmolike/redshift_spline_cluster.c#kernel_ (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields, zero as C's static storage gives (C lines 496-513).
        self.cache: np.ndarray = np.zeros(5, dtype=np.uint64)  # [0] Ntable.random, [1] cosmology.random,
        #                                                        [2] cluster.random_zdist,
        #                                                        [3] cluster.random_model,
        #                                                        [4] cluster.random_mor (abundance
        #                                                            kernel only; 0 otherwise)
        self.nbin: int = 0  # cluster redshift bins of the allocation
        self.nrows: int = 0  # kernel rows per bin: 1 (volume) or cluster.richness_nbin (abundance)
        self.n_a: int = 0  # nodes of the a grid of g (every bin)
        self.amin: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS)  # a grid of bin ni: first node a(zmax),
        self.da: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS)  # step, and 1/step; the last node is
        self.inv_da: np.ndarray = np.zeros(structs.MAX_SIZE_ARRAYS)  # a = 1 (today)
        self.nz: np.ndarray | None = None  # double***: [nbin][nrows][max n] normalized n(z) at the fine z nodes of
        #                                    phi_
        self.g: np.ndarray | None = None  # double***: [nbin][nrows][n_a] lensing efficiency at the a nodes


# The tables, a file-level static (C line 513).
kernel_ = kernel_struct()


# ---------------------------------------------------------------------------
# Number of kernel rows per cluster redshift bin under the current model:
# 1 for the volume kernel (no richness dependence), one per richness bin
# for the abundance kernel. Aborts on an unknown cluster.kernel_mode.
# ---------------------------------------------------------------------------
def kernel_nrows() -> int:
    """The number of n(z) rows per cluster bin: 1 (volume kernel) or cluster.richness_nbin (abundance kernel).

    Translates: cosmolike/redshift_spline_cluster.c#kernel_nrows (3ab49b0)

    Returns the number of kernel rows per bin.
    """
    # Volume kernel (C lines 523-525).
    if structs_cluster.CLUSTER_KERNEL_VOLUME == structs_cluster.cluster.kernel_mode:
        return 1

    # Abundance kernel (C lines 526-534).
    if structs_cluster.CLUSTER_KERNEL_ABUNDANCE == structs_cluster.cluster.kernel_mode:
        if (structs_cluster.cluster.richness_nbin < 1
                or structs_cluster.cluster.richness_nbin > structs.MAX_SIZE_ARRAYS):
            log.log_fatal("abundance kernel needs richness bins (richness_nbin = %d)",
                          structs_cluster.cluster.richness_nbin)
            raise SystemExit(1)
        return structs_cluster.cluster.richness_nbin

    # Unknown mode (C lines 535-536).
    log.log_fatal("unknown cluster.kernel_mode = %d", structs_cluster.cluster.kernel_mode)
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# Table row of richness bin nl: nl itself for the abundance kernel; row 0
# for the volume kernel, where every richness bin shares one kernel.
# Aborts on an invalid nl.
# ---------------------------------------------------------------------------
def kernel_row(nl: int) -> int:
    """The n(z) table row of richness bin nl: nl (abundance kernel) or 0 (volume kernel).

    Translates: cosmolike/redshift_spline_cluster.c#kernel_row (3ab49b0)

    Parameters:
        nl: richness bin
    Returns:
        the table row
    """
    # Abundance kernel: the row is nl (C lines 547-554).
    if structs_cluster.CLUSTER_KERNEL_ABUNDANCE == structs_cluster.cluster.kernel_mode:
        if nl < 0 or nl > structs_cluster.cluster.richness_nbin - 1:
            log.log_fatal("invalid richness bin nl = %d (richness_nbin = %d)", nl,
                          structs_cluster.cluster.richness_nbin)
            raise SystemExit(1)
        return nl

    # volume kernel: nl is not used, only checked when bins exist
    # (C lines 556-563)
    richness_bins_set = int(structs_cluster.cluster.richness_nbin > 0)
    if nl < 0 or (richness_bins_set and nl > structs_cluster.cluster.richness_nbin - 1):
        log.log_fatal("invalid richness bin nl = %d (richness_nbin = %d)", nl,
                      structs_cluster.cluster.richness_nbin)
        raise SystemExit(1)
    return 0


# ---------------------------------------------------------------------------
# Fills kernel_: the normalized cluster n(z) on the fine z grid of every
# bin (nz_cluster) and its lensing efficiency on a fine a grid over
# [a(zmax), 1] (g_cluster), for every kernel row, in one pass.
#
#   dV/dz = chi^2 dchi/dz = chi^2/(H/H0)          per steradian, (c/H0)^3
#   u(z)  = dV/dz <phi_i|z>          [x n_A(z)]   unnormalized weight
#   norm  = int_{zmin}^{zmax} dz u(z)
#   n(z)  = u(z)/norm
#
#   g(a)  = int_{z(a)}^{zmax} dz' n(z') [1 - chi(a)/chi(z')]
#         = P(z(a)) - chi(a) Q(z(a))
#   P(z)  = int_z^{zmax} dz' n(z'),   Q(z) = int_z^{zmax} dz' n(z')/chi(z')
#
# This is g_lens of redshift_spline.c (the same integral written in z
# instead of a: n(z) dz = n(z(a')) da'/a'^2) with the factorization
# g = P - chi Q, valid for flat space (the library is flat:
# set_cosmological_parameters sets Omega_v = 1 - Omega_m, so f_K = chi;
# also why dV/dz uses chi^2).
#
# Numerics:
#   - dV/dz, n(z): exact at the fine z nodes of phi_; read linearly.
#   - norm: trapezoid over the fine z nodes, the exact integral of the
#     linear read of u, so the tabulated n(z) integrates to 1 up to
#     round-off. The fine nodes contain both support edges and, for the
#     interface's uniform tables, every input node: every kink of the
#     piecewise-linear <phi_i|z>. The trapezoid error is then only the
#     curvature of dV/dz inside a fine cell. A Gauss-Legendre rule over
#     the support would straddle those kinks and converge only
#     algebraically, and not monotonically in its size, for a sampled
#     erf kernel.
#   - P, Q: cumulative trapezoid over the same fine z nodes, from the far
#     edge zmax toward the observer; a top-hat edge sits on a node and is
#     integrated exactly (a grid uniform in a would cut through it).
#   - g at an a node inside the support: the running sums at the next
#     fine node plus the partial cell up to z(a), with the same trapezoid
#     and the linear read of n, so g is the exact continuation of the
#     fine sums; in front of the support P and Q are complete and
#     g = P(zmin) - chi(a) Q(zmin), with P(zmin) = 1.
#   - a grid: nz_fine_sampling_factor (N_a - 1) + 1 nodes per bin, from
#     the far edge a(zmax) (g = 0: no clusters behind it) to a = 1, read
#     linearly. g is continuous with a continuous slope
#     (dg/da = -Q dchi/da), so the linear read converges as da^2.
#   - Abundance kernel with norm <= 0 (no cluster predicted in that
#     richness bin anywhere in the bin, e.g. at an extreme MOR point): the
#     row is set to 0 with a warning, so a sampler rejects the point
#     instead of the process aborting. For the volume kernel it aborts:
#     the input kernel is empty.
#
# Serial by design: a refill evaluates a few thousand nodes, too little
# work to amortize an OpenMP region, and running serially lets its first
# call build the lazy tables it reads (ncl_richness in halo_cluster.c).
# Each table value is one serial sum: deterministic.
#
# Cache invalidation:
#   rebuild (sizes, allocations, a grids): Ntable.random,
#     cluster.random_zdist or cluster.random_model
#   refill: those three, cosmology.random, and cluster.random_mor for the
#     abundance kernel
# ---------------------------------------------------------------------------
def cluster_kernel_tables() -> None:
    """Build (on a grid change) and refill (on any key change) kernel_: the normalized cluster n(z) on the fine z
    grid and its lensing efficiency g(a) on a uniform a grid, for every bin and kernel row.

    Translates: cosmolike/redshift_spline_cluster.c#cluster_kernel_tables (3ab49b0)
    """
    cluster = structs_cluster.cluster

    # n_A(z) depends on the MOR only through the abundance kernel: the
    # volume kernel ignores MOR changes (key slot held at 0)
    # (C lines 629-634)
    mor_key = 0
    if structs_cluster.CLUSTER_KERNEL_ABUNDANCE == cluster.kernel_mode:
        mor_key = cluster.random_mor

    # --- 1. REBUILD: SIZES, ALLOCATIONS, a GRIDS ---
    # Kernel or accuracy changes can alter grid sizes and richness rows.
    # A cosmology change alone only requires refilling these allocations.
    # (C lines 636-650)
    rebuilt = 0  # a rebuild leaves the new tables empty: refill below
    if (kernel_.nz is None
            or basics.fdiff2(kernel_.cache[0], structs.Ntable.random)
            or basics.fdiff2(kernel_.cache[2], cluster.random_zdist)
            or basics.fdiff2(kernel_.cache[3], cluster.random_model)):
        selection_kernel_table()  # the fine z grids the tables live on

        if structs.Ntable.N_a < 2:
            log.log_fatal("invalid Ntable.N_a = %d", structs.Ntable.N_a)
            raise SystemExit(1)

        # The previous tables (C lines 652-655).
        if kernel_.nz is not None:
            # free(kernel_.nz), free(kernel_.g): nothing in Python
            kernel_.nz = None
            kernel_.g = None

        # Sizes (C lines 657-666).
        kernel_.nbin = phi_.nbin
        kernel_.nrows = kernel_nrows()
        kernel_.n_a = structs.Ntable.nz_fine_sampling_factor*(structs.Ntable.N_a - 1) + 1

        n_max = 0
        for ni in range(kernel_.nbin):
            if phi_.n[ni] > n_max:
                n_max = int(phi_.n[ni])

        # Allocations (C lines 668-670).
        kernel_.nz = basics.malloc3d(kernel_.nbin, kernel_.nrows, n_max)
        kernel_.g = basics.malloc3d(kernel_.nbin, kernel_.nrows,
                                    kernel_.n_a)

        # a grid of bin ni: from the far edge of its support to a = 1
        # (C lines 672-679)
        for ni in range(kernel_.nbin):
            n_steps = float(kernel_.n_a) - 1.0

            kernel_.amin[ni] = 1.0/(1.0 + phi_.zmax[ni])
            kernel_.da[ni] = (1.0 - kernel_.amin[ni])/n_steps
            kernel_.inv_da[ni] = 1.0/kernel_.da[ni]

        rebuilt = 1

    # --- REFILL: COSMOLOGY, KERNELS, MODEL OR MOR CHANGED ---
    # (C lines 684-691)
    if (rebuilt
            or basics.fdiff2(kernel_.cache[0], structs.Ntable.random)
            or basics.fdiff2(kernel_.cache[1], structs.cosmology.random)
            or basics.fdiff2(kernel_.cache[2], cluster.random_zdist)
            or basics.fdiff2(kernel_.cache[3], cluster.random_model)
            or basics.fdiff2(kernel_.cache[4], mor_key)):
        # PHYSICAL DERIVATION & LOGIC FLOW
        #    2. geometry at the fine z nodes: chi_k, dV/dz_k = chi_k^2/(H/H0)_k
        #    3. unnormalized weights u_k = dV/dz_k <phi|z_k> [n_A(a_k)]
        #    4. norm = sum_k (z_{k+1} - z_k)(u_k + u_{k+1})/2; n_k = u_k/norm
        #    5. running sums from the far edge: P_k = int_{z_k}^{zmax} n dz,
        #       Q_k = int_{z_k}^{zmax} n/chi dz (same trapezoid)
        #    6. g(a_j) = P(z_j) - chi(a_j) Q(z_j) on the a grid, a_j in
        #       [a(zmax), 1]
        # (C lines 692-699)

        # Sizes of the refill (C lines 701-710).
        nbin = kernel_.nbin
        nrows = kernel_.nrows
        abundance = int(structs_cluster.CLUSTER_KERNEL_ABUNDANCE == cluster.kernel_mode)

        n_max = 0
        for ni in range(nbin):
            if phi_.n[ni] > n_max:
                n_max = int(phi_.n[ni])

        # per-refill work arrays (freed at the end of the refill)
        # (C lines 712-717)
        chi_node = basics.malloc1d(n_max)        # chi(z_k)
        volume_node = basics.malloc1d(n_max)     # dV/dz <phi>
        cumulative_P = basics.malloc1d(n_max)
        cumulative_Q = basics.malloc1d(n_max)
        chi_a = basics.malloc1d(kernel_.n_a)     # chi(a_j)

        # the abundance kernel reads ncl_richness: build its tables here,
        # serially, before any loop reads them
        # (C lines 719-723)
        if abundance:
            halo_cluster.ncl_richness(1.0/(1.0 + 0.5*(phi_.zmin[0] + phi_.zmax[0])), 0)  # (void): value discarded

        for ni in range(nbin):
            n_fine = int(phi_.n[ni])

            # --- 2. GEOMETRY AT THE FINE z NODES ---
            # The selection is a probability for an individual cluster. Multiply
            # by the comoving volume per redshift to obtain a population weight;
            # richness-dependent abundance is added separately for each row.
            # (C lines 728-742)
            for k in range(n_fine):
                z = fine_z_node(ni, k)
                a = 1.0/(1.0 + z)

                chidchi = cosmo3D.chi_all(a)
                hoverh0 = cosmo3D.hoverh0v2(a, chidchi.dchida)
                dV_dz = chidchi.chi*chidchi.chi/hoverh0

                chi_node[k] = chidchi.chi
                volume_node[k] = dV_dz*phi_.phi[ni][k]

            # chi at the a nodes of this bin (shared by every row); the last
            # node is exactly a = 1, where chi = 0
            # (C lines 744-752)
            for j in range(kernel_.n_a):
                a = kernel_.amin[ni] + j*kernel_.da[ni]
                if j == kernel_.n_a - 1:
                    a = 1.0
                chi_a[j] = cosmo3D.chi_all(a).chi

            for row in range(nrows):
                n_z = kernel_.nz[ni][row]  # a view: written in place

                # --- 3. UNNORMALIZED WEIGHTS u_k ---
                # Volume mode uses the selected volume alone. Abundance mode also
                # weights it by the predicted number density in this richness bin.
                # Neither weight is a probability density until normalized below.
                # (C lines 757-770)
                for k in range(n_fine):
                    weight = volume_node[k]

                    if abundance:
                        a = 1.0/(1.0 + fine_z_node(ni, k))
                        weight *= halo_cluster.ncl_richness(a, row)

                    n_z[k] = weight

                # --- 4. NORMALIZATION: TRAPEZOID OVER THE FINE NODES ---
                # The runtime reader joins adjacent values by straight lines.
                # Each trapezoid is therefore the exact area of one stored segment;
                # dividing by their sum normalizes the curve actually being read.
                # (C lines 772-780)
                norm = 0.0
                for k in range(n_fine-1):
                    dz = fine_z_node(ni, k+1) - fine_z_node(ni, k)
                    norm += 0.5*dz*(n_z[k] + n_z[k+1])

                # The inverse norm, or the warning (abundance) or the abort (volume) (C lines 782-794).
                inv_norm = 0.0
                if norm > 0.0:
                    inv_norm = 1.0/norm
                elif abundance:
                    log.log_warn("cluster bin %d, richness bin %d: no clusters predicted "
                                 "(norm = %e); kernel set to 0", ni, row, norm)
                else:
                    log.log_fatal("cluster bin %d: dV/dz <phi|z> integrates to %e "
                                  "(empty selection kernel)", ni, norm)
                    raise SystemExit(1)

                # (C lines 796-798)
                for k in range(n_fine):
                    n_z[k] *= inv_norm

                # --- 5. RUNNING SUMS P, Q FROM THE FAR EDGE ---
                # P_k = int_{z_k}^{zmax} n dz,  Q_k = int_{z_k}^{zmax} n/chi dz
                # Start with zero probability beyond the far edge and accumulate
                # towards the observer. Later efficiency queries reuse these sums
                # instead of integrating the whole distribution at every a node.
                # (C lines 800-814)
                cumulative_P[n_fine - 1] = 0.0
                cumulative_Q[n_fine - 1] = 0.0
                for k in range(n_fine-2, -1, -1):
                    dz = fine_z_node(ni, k+1) - fine_z_node(ni, k)
                    cumulative_P[k] = (cumulative_P[k+1]
                                       + 0.5*dz*(n_z[k] + n_z[k+1]))
                    cumulative_Q[k] = (cumulative_Q[k+1]
                                       + 0.5*dz*(n_z[k]/chi_node[k]
                                                 + n_z[k+1]/chi_node[k+1]))

                # --- 6. g = P - chi Q ON THE a GRID ---
                # Only clusters behind the queried distance contribute to lensing.
                # Outside the sample use zero or the complete sums; inside it add
                # the remaining partial cell to the sums at the next fine node.
                # (C lines 816-826)
                for j in range(kernel_.n_a):
                    a = kernel_.amin[ni] + j*kernel_.da[ni]
                    if j == kernel_.n_a - 1:
                        a = 1.0
                    z = 1.0/a - 1.0

                    g = 0.0
                    if z >= phi_.zmax[ni]:
                        # at (or behind) the far edge: no clusters behind
                        # (C lines 828-830)
                        g = 0.0
                    elif z <= phi_.zmin[ni]:
                        # in front of the support: complete integrals
                        # (C lines 832-834)
                        g = cumulative_P[0] - chi_a[j]*cumulative_Q[0]
                    else:
                        # inside the support: fine cell k holds z; add the partial
                        # cell [z, z_{k+1}] to the running sums at node k + 1, with
                        # the same trapezoid and the linear read n(z)
                        # (C lines 836-856)
                        r = (z - phi_.zmin[ni])*phi_.inv_dz[ni]
                        k = int(r)  # (int) r: truncation toward zero
                        if k > n_fine - 2:
                            k = n_fine - 2
                        t = r - float(k)

                        n_at_z = n_z[k] + t*(n_z[k+1] - n_z[k])
                        partial = fine_z_node(ni, k+1) - z

                        P = (cumulative_P[k+1]
                             + 0.5*partial*(n_at_z + n_z[k+1]))
                        Q = (cumulative_Q[k+1]
                             + 0.5*partial*(n_at_z/chi_a[j]
                                            + n_z[k+1]/chi_node[k+1]))
                        g = P - chi_a[j]*Q
                    kernel_.g[ni][row][j] = g

        # (C lines 862-866)
        # free(chi_node): nothing in Python
        chi_node = None
        # free(volume_node): nothing in Python
        volume_node = None
        # free(cumulative_P): nothing in Python
        cumulative_P = None
        # free(cumulative_Q): nothing in Python
        cumulative_Q = None
        # free(chi_a): nothing in Python
        chi_a = None

        # --- 7. CACHE TAGS: THE INPUTS THE TABLES NOW HOLD ---
        # (C lines 868-873)
        kernel_.cache[0] = structs.Ntable.random
        kernel_.cache[1] = structs.cosmology.random
        kernel_.cache[2] = cluster.random_zdist
        kernel_.cache[3] = cluster.random_model
        kernel_.cache[4] = mor_key


# ---------------------------------------------------------------------------
# Normalized true-redshift distribution of the clusters of redshift bin
# ni (and richness bin nl for the abundance kernel), per unit z:
#
#   CLUSTER_KERNEL_VOLUME:    n(z) = dV/dz <phi_ni|z>       / norm
#   CLUSTER_KERNEL_ABUNDANCE: n(z) = dV/dz <phi_ni|z> n_nl(z) / norm
#
# dV/dz = chi^2/(H/H0) per steradian. Tabulated by cluster_kernel_tables
# (its header) on the fine z grid of the selection kernel and read
# linearly: cheap enough for every Limber node.
#
# Header (lines 29-38): Normalized true-redshift distribution of clusters
# in bin ni and richness bin nl, per unit z (integrates to 1 over z):
#   CLUSTER_KERNEL_VOLUME:    n(z) = dV/dz <phi_ni|z> / int dz (same)
#                             (Y1 eq 15; nl is unused)
#   CLUSTER_KERNEL_ABUNDANCE: n(z) = dV/dz <phi_ni|z> n_nl(z) / int (same)
# dV/dz = chi^2/(H/H0) per steradian. Cosmology dependent (through dV/dz),
# so its cache keys include cosmology.random.
# ---------------------------------------------------------------------------
def nz_cluster(z: float, ni: int, nl: int) -> float:
    """The normalized n(z) per unit z of the clusters of bin ni (and richness bin nl for the abundance kernel), read
    linearly from the fine grid; 0 outside the support.

    Translates: cosmolike/redshift_spline_cluster.c#nz_cluster (3ab49b0)

    Parameters:
        z: true redshift
        ni: cluster redshift bin (0 .. cluster.zdist_nbin - 1)
        nl: richness bin (0 .. cluster.richness_nbin - 1; unused by the volume kernel)
    Returns:
        n(z) per unit z; 0 outside the support [zdist_zmin[ni], zdist_zmax[ni]]
    """
    # The tables, the range checks, and the row (C lines 900-907).
    cluster_kernel_tables()

    if ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1:
        log.log_fatal("invalid bin input ni = %d (zdist_nbin = %d)", ni,
                      structs_cluster.cluster.zdist_nbin)
        raise SystemExit(1)
    row = kernel_row(nl)

    # Zero outside the support, else the linear read (C lines 909-912).
    if z < phi_.zmin[ni] or z > phi_.zmax[ni]:
        return 0.0
    return fine_z_read(kernel_.nz[ni][row], ni, z)


# ---------------------------------------------------------------------------
# Lensing efficiency of the clusters of redshift bin ni (richness bin nl
# for the abundance kernel), the g_lens convention:
#
#   g(a) = int_{z(a)}^{zmax} dz' n(z') [1 - chi(a)/chi(z')],
#
# n = nz_cluster. Tabulated by cluster_kernel_tables (its header) on a
# uniform a grid over [a(zmax), 1] and read linearly: nonzero over the
# whole foreground of the bin, up to a = 1 (unlike g_lens, which is 0 in
# its last cell), and 0 behind the far edge of the support.
#
# Header (lines 44-50): Lensing efficiency of the cluster distribution (for
# cluster magnification): g(a) = int_{a' < a} da' n(z(a')) dz/da'
# f_K(chi(a) - chi(a')) / f_K(chi(a')), the g_lens convention. Nonzero at
# every a in front of the bin's far edge.
# ---------------------------------------------------------------------------
def g_cluster(a: float, ni: int, nl: int) -> float:
    """The lensing efficiency g(a) of the clusters of bin ni (richness bin nl for the abundance kernel), read
    linearly from the uniform a grid; 0 for a <= a(zmax).

    Translates: cosmolike/redshift_spline_cluster.c#g_cluster (3ab49b0)

    Parameters:
        a: scale factor, 0 < a <= 1
        ni: cluster redshift bin (0 .. cluster.zdist_nbin - 1)
        nl: richness bin (unused by the volume kernel)
    Returns:
        g(a), dimensionless; 0 for a <= a(zmax)
    """
    # The tables, the range checks, and the row (C lines 937-944).
    cluster_kernel_tables()

    if ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1:
        log.log_fatal("invalid bin input ni = %d (zdist_nbin = %d)", ni,
                      structs_cluster.cluster.zdist_nbin)
        raise SystemExit(1)
    row = kernel_row(nl)

    # The domain of a, and zero behind the far edge (C lines 946-952).
    if not (a > 0.0) or a > 1.0:
        log.log_fatal("a = %e: need 0 < a <= 1", a)
        raise SystemExit(1)
    if a <= kernel_.amin[ni]:
        return 0.0

    # direct index on the uniform a grid, linear read
    # (C lines 954-963)
    r = (a - kernel_.amin[ni])*kernel_.inv_da[ni]
    j = int(r)  # (int) r: truncation toward zero
    if j > kernel_.n_a - 2:
        j = kernel_.n_a - 2
    t = r - float(j)

    g = kernel_.g[ni][row]
    return g[j] + t*(g[j+1] - g[j])


# ============================================================================
# [SECTION] TOMOGRAPHIC PAIR MAPS
# ============================================================================
#
# Every cluster two-point block runs over a flat pair index n; these maps
# convert between n and the bins of the pair:
#
#   cluster lensing (cs):   every (cluster bin ni, source bin ns) pair,
#                           cluster-major: n = ni*shear_nbin + ns
#                           (lighthouse order; unwanted pairs are masked,
#                           not removed)
#   cluster-galaxy (cg):    cluster bin ni with lens bin
#                           cluster.cg_lens_bin[ni], for every ni whose
#                           entry is a valid lens bin (>= 0 and
#                           < redshift.clustering_nbin), in ni order
#   cluster-cluster (cc):   auto z bin; richness pairs nl1 <= nl2,
#                           row-major (0,0), (0,1), ..., (1,1), ...;
#                           N_cc_richness is symmetric in (nl1, nl2)
#
# The maps own the pair counts: their builder writes
#   cluster.cs_npowerspectra = zdist_nbin*shear_nbin
#   cluster.cg_npowerspectra = number of valid cg_lens_bin entries
#   cluster.cc_npowerspectra = zdist_nbin  (cluster bins with an auto w_cc)
# so the rule that defines a pair lives in one place. The interface sets
# the bin counts and cg_lens_bin, draws a new cluster.random_pairs, then
# calls any accessor below once, serially (the warm-up), and only then
# reads the counts. The richness pairs per z bin, R(R+1)/2 with
# R = richness_nbin, have no struct field.
#
# Cache invalidation: the maps rebuild when cluster.random_pairs or any
# bin count (cluster, source, lens, richness) differs from the ones they
# were built with. Zero at program start: empty maps until the first call
# that sees a nonzero bin count. The range checks use the counts of the
# maps themselves.
# (C lines 968-1001)
#
# Header (lines 52-72):
#
#   TOMOGRAPHIC PAIR MAPS
#
#   Rebuilt when cluster.random_pairs changes; warmed single-threaded by the
#   interface before any threaded loop reads them.
#
#   cluster lensing: every (cluster bin, source bin) pair, cluster-major
#     (lighthouse order); unwanted pairs are masked, not removed
#   int N_cs(const int ni, const int ns); // pair index, -1 if not a pair
#   int ZC_cs(const int n);               // cluster bin of pair n
#   int ZS_cs(const int n);               // source bin of pair n
#   cluster-galaxy clustering: cluster bin ni with lens bin
#     cluster.cg_lens_bin[ni]
#   int N_cg(const int ni, const int ng);
#   int ZC_cg(const int n);
#   int ZG_cg(const int n);
#   cluster-cluster clustering: auto z bin, all richness pairs nl1 <= nl2
#   int N_cc_richness(const int nl1, const int nl2);
#   int NL1_cc(const int n);
#   int NL2_cc(const int n);


# ---------------------------------------------------------------------------
# The pair maps, built by cluster_pair_maps.
# ---------------------------------------------------------------------------
class pairs_struct:
    """The pair maps (an anonymous static struct in the C), zero at program start.

    Translates: cosmolike/redshift_spline_cluster.c#pairs_ (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields, zero as C's static storage gives (C lines 1007-1025).
        MAX = structs.MAX_SIZE_ARRAYS
        self.cache: int = 0  # uint64_t: cluster.random_pairs of the maps
        self.nbin_cluster: int = 0  # bin counts of the maps
        self.nbin_source: int = 0
        self.nbin_lens: int = 0
        self.nbin_richness: int = 0
        self.n_cs: int = 0  # number of pairs of each block
        self.n_cg: int = 0
        self.n_cc: int = 0
        self.cs_index: np.ndarray = np.zeros((MAX, MAX), dtype=np.int32)  # [ni][ns] -> n
        self.cs_cluster_bin: np.ndarray = np.zeros(MAX*MAX, dtype=np.int32)  # n -> ni
        self.cs_source_bin: np.ndarray = np.zeros(MAX*MAX, dtype=np.int32)  # n -> ns
        self.cg_index: np.ndarray = np.zeros((MAX, MAX), dtype=np.int32)  # [ni][ng] -> n or -1
        self.cg_cluster_bin: np.ndarray = np.zeros(MAX, dtype=np.int32)  # n -> ni
        self.cg_lens_bin: np.ndarray = np.zeros(MAX, dtype=np.int32)  # n -> ng
        self.cc_index: np.ndarray = np.zeros((MAX, MAX), dtype=np.int32)  # [nl1][nl2] -> n
        self.cc_richness1: np.ndarray = np.zeros(MAX*MAX, dtype=np.int32)  # n -> nl1
        self.cc_richness2: np.ndarray = np.zeros(MAX*MAX, dtype=np.int32)  # n -> nl2 (>= nl1)


# The maps, a file-level static (C line 1025).
pairs_ = pairs_struct()


# ---------------------------------------------------------------------------
# Builds pairs_ and writes the pair counts into cluster (section banner).
# Aborts on a bin count outside [0, MAX_SIZE_ARRAYS].
# ---------------------------------------------------------------------------
def cluster_pair_maps() -> None:
    """Build pairs_, the cs, cg, and cc pair maps, and write the pair counts into cluster, when cluster.random_pairs
    or a bin count changed.

    Translates: cosmolike/redshift_spline_cluster.c#cluster_pair_maps (3ab49b0)
    """
    cluster = structs_cluster.cluster

    # The cache test and the bin counts (C lines 1034-1043).
    if (basics.fdiff2(pairs_.cache, cluster.random_pairs)
            or pairs_.nbin_cluster != cluster.zdist_nbin
            or pairs_.nbin_source != structs.redshift.shear_nbin
            or pairs_.nbin_lens != structs.redshift.clustering_nbin
            or pairs_.nbin_richness != cluster.richness_nbin):
        nbin_cluster = cluster.zdist_nbin
        nbin_source = structs.redshift.shear_nbin
        nbin_lens = structs.redshift.clustering_nbin
        nbin_richness = cluster.richness_nbin

        # (C lines 1045-1054)
        if (nbin_cluster < 0 or nbin_cluster > structs.MAX_SIZE_ARRAYS
                or nbin_source < 0 or nbin_source > structs.MAX_SIZE_ARRAYS
                or nbin_lens < 0 or nbin_lens > structs.MAX_SIZE_ARRAYS
                or nbin_richness < 0 or nbin_richness > structs.MAX_SIZE_ARRAYS):
            log.log_fatal("invalid bin counts (cluster, source, lens, richness) = "
                          "(%d, %d, %d, %d)", nbin_cluster, nbin_source, nbin_lens,
                          nbin_richness)
            raise SystemExit(1)

        # --- 1. CLUSTER LENSING: EVERY PAIR, CLUSTER-MAJOR ---
        # (C lines 1056-1066)
        n = 0
        for ni in range(nbin_cluster):
            for ns in range(nbin_source):
                pairs_.cs_index[ni][ns] = n
                pairs_.cs_cluster_bin[n] = ni
                pairs_.cs_source_bin[n] = ns
                n += 1
        pairs_.n_cs = n

        # --- 2. CLUSTER-GALAXY: ONE LENS BIN PER CLUSTER BIN ---
        # (C lines 1068-1084)
        n = 0
        for ni in range(nbin_cluster):
            for ng in range(nbin_lens):
                pairs_.cg_index[ni][ng] = -1

            ng = int(cluster.cg_lens_bin[ni])
            valid_lens_bin = int(ng >= 0 and ng < nbin_lens)
            if valid_lens_bin:
                pairs_.cg_index[ni][ng] = n
                pairs_.cg_cluster_bin[n] = ni
                pairs_.cg_lens_bin[n] = ng
                n += 1
        pairs_.n_cg = n

        # --- 3. CLUSTER-CLUSTER: RICHNESS PAIRS nl1 <= nl2, ROW-MAJOR ---
        # (C lines 1086-1097)
        n = 0
        for nl1 in range(nbin_richness):
            for nl2 in range(nl1, nbin_richness):
                pairs_.cc_index[nl1][nl2] = n
                pairs_.cc_index[nl2][nl1] = n
                pairs_.cc_richness1[n] = nl1
                pairs_.cc_richness2[n] = nl2
                n += 1
        pairs_.n_cc = n

        # --- 4. THE COUNTS THE REST OF THE CODE READS ---
        # (C lines 1099-1102)
        cluster.cs_npowerspectra = pairs_.n_cs
        cluster.cg_npowerspectra = pairs_.n_cg
        cluster.cc_npowerspectra = nbin_cluster

        # --- 5. CACHE TAGS ---
        # (C lines 1104-1109)
        pairs_.cache = cluster.random_pairs
        pairs_.nbin_cluster = nbin_cluster
        pairs_.nbin_source = nbin_source
        pairs_.nbin_lens = nbin_lens
        pairs_.nbin_richness = nbin_richness


# ---------------------------------------------------------------------------
# Cluster-lensing pair index of cluster bin ni and source bin ns
# (ni*shear_nbin + ns: every pair exists).
# ---------------------------------------------------------------------------
def N_cs(ni: int, ns: int) -> int:
    """The cluster-lensing pair index of cluster bin ni and source bin ns, ni*shear_nbin + ns.

    Translates: cosmolike/redshift_spline_cluster.c#N_cs (3ab49b0)

    Parameters:
        ni: cluster redshift bin (0 .. cluster.zdist_nbin - 1)
        ns: source bin (0 .. redshift.shear_nbin - 1)
    Returns:
        pair index (0 .. cluster.cs_npowerspectra - 1)
    """
    # The maps, the range check, the index (C lines 1127-1136).
    # The header's comment says "-1 if not a pair"; the C never returns -1 (every pair exists).
    cluster_pair_maps()

    if (ni < 0 or ni > pairs_.nbin_cluster - 1
            or ns < 0 or ns > pairs_.nbin_source - 1):
        log.log_fatal("invalid bin input (ni, ns) = (%d, %d) (max = (%d, %d))",
                      ni, ns, pairs_.nbin_cluster, pairs_.nbin_source)
        raise SystemExit(1)
    return int(pairs_.cs_index[ni][ns])


# ---------------------------------------------------------------------------
# Cluster redshift bin of cluster-lensing pair n.
# ---------------------------------------------------------------------------
def ZC_cs(n: int) -> int:
    """The cluster redshift bin of cluster-lensing pair n.

    Translates: cosmolike/redshift_spline_cluster.c#ZC_cs (3ab49b0)

    Parameters:
        n: pair index (0 .. cluster.cs_npowerspectra - 1)
    Returns:
        cluster redshift bin ni of that pair
    """
    # The maps, the range check, the bin (C lines 1151-1157).
    cluster_pair_maps()

    if n < 0 or n > pairs_.n_cs - 1:
        log.log_fatal("invalid pair input n = %d (cs pairs = %d)", n, pairs_.n_cs)
        raise SystemExit(1)
    return int(pairs_.cs_cluster_bin[n])


# ---------------------------------------------------------------------------
# Source bin of cluster-lensing pair n.
# ---------------------------------------------------------------------------
def ZS_cs(n: int) -> int:
    """The source bin of cluster-lensing pair n.

    Translates: cosmolike/redshift_spline_cluster.c#ZS_cs (3ab49b0)

    Parameters:
        n: pair index (0 .. cluster.cs_npowerspectra - 1)
    Returns:
        source bin ns of that pair
    """
    # The maps, the range check, the bin (C lines 1172-1178).
    cluster_pair_maps()

    if n < 0 or n > pairs_.n_cs - 1:
        log.log_fatal("invalid pair input n = %d (cs pairs = %d)", n, pairs_.n_cs)
        raise SystemExit(1)
    return int(pairs_.cs_source_bin[n])


# ---------------------------------------------------------------------------
# Cluster-galaxy pair index of cluster bin ni and lens bin ng.
# ---------------------------------------------------------------------------
def N_cg(ni: int, ng: int) -> int:
    """The cluster-galaxy pair index of cluster bin ni and lens bin ng, -1 when ng is not cluster.cg_lens_bin[ni].

    Translates: cosmolike/redshift_spline_cluster.c#N_cg (3ab49b0)

    Parameters:
        ni: cluster redshift bin (0 .. cluster.zdist_nbin - 1)
        ng: lens bin (0 .. redshift.clustering_nbin - 1)
    Returns:
        pair index (0 .. cluster.cg_npowerspectra - 1), or -1 when ng is not the lens bin cluster.cg_lens_bin[ni]
    """
    # The maps, the range check, the index (C lines 1195-1204).
    cluster_pair_maps()

    if (ni < 0 or ni > pairs_.nbin_cluster - 1
            or ng < 0 or ng > pairs_.nbin_lens - 1):
        log.log_fatal("invalid bin input (ni, ng) = (%d, %d) (max = (%d, %d))",
                      ni, ng, pairs_.nbin_cluster, pairs_.nbin_lens)
        raise SystemExit(1)
    return int(pairs_.cg_index[ni][ng])


# ---------------------------------------------------------------------------
# Cluster redshift bin of cluster-galaxy pair n.
# ---------------------------------------------------------------------------
def ZC_cg(n: int) -> int:
    """The cluster redshift bin of cluster-galaxy pair n.

    Translates: cosmolike/redshift_spline_cluster.c#ZC_cg (3ab49b0)

    Parameters:
        n: pair index (0 .. cluster.cg_npowerspectra - 1)
    Returns:
        cluster redshift bin ni of that pair
    """
    # The maps, the range check, the bin (C lines 1219-1225).
    cluster_pair_maps()

    if n < 0 or n > pairs_.n_cg - 1:
        log.log_fatal("invalid pair input n = %d (cg pairs = %d)", n, pairs_.n_cg)
        raise SystemExit(1)
    return int(pairs_.cg_cluster_bin[n])


# ---------------------------------------------------------------------------
# Lens bin of cluster-galaxy pair n.
# ---------------------------------------------------------------------------
def ZG_cg(n: int) -> int:
    """The lens bin of cluster-galaxy pair n.

    Translates: cosmolike/redshift_spline_cluster.c#ZG_cg (3ab49b0)

    Parameters:
        n: pair index (0 .. cluster.cg_npowerspectra - 1)
    Returns:
        lens bin ng of that pair
    """
    # The maps, the range check, the bin (C lines 1240-1246).
    cluster_pair_maps()

    if n < 0 or n > pairs_.n_cg - 1:
        log.log_fatal("invalid pair input n = %d (cg pairs = %d)", n, pairs_.n_cg)
        raise SystemExit(1)
    return int(pairs_.cg_lens_bin[n])


# ---------------------------------------------------------------------------
# Richness-pair index of (nl1, nl2) in the w_cc block of a cluster z bin.
# Symmetric (the N_shear convention): (nl1, nl2) and (nl2, nl1) give the
# index of the ordered pair (min, max).
# ---------------------------------------------------------------------------
def N_cc_richness(nl1: int, nl2: int) -> int:
    """The richness-pair index of (nl1, nl2) in the w_cc block of a cluster z bin, symmetric in its arguments.

    Translates: cosmolike/redshift_spline_cluster.c#N_cc_richness (3ab49b0)

    Parameters:
        nl1, nl2: richness bins (0 .. cluster.richness_nbin - 1)
    Returns:
        pair index (0 .. R(R+1)/2 - 1, R = cluster.richness_nbin)
    """
    # The maps, the range check, the index (C lines 1263-1272).
    cluster_pair_maps()

    if (nl1 < 0 or nl1 > pairs_.nbin_richness - 1
            or nl2 < 0 or nl2 > pairs_.nbin_richness - 1):
        log.log_fatal("invalid bin input (nl1, nl2) = (%d, %d) (max = %d)",
                      nl1, nl2, pairs_.nbin_richness)
        raise SystemExit(1)
    return int(pairs_.cc_index[nl1][nl2])


# ---------------------------------------------------------------------------
# First (smaller) richness bin of w_cc richness pair n.
# ---------------------------------------------------------------------------
def NL1_cc(n: int) -> int:
    """The first (smaller) richness bin of w_cc richness pair n.

    Translates: cosmolike/redshift_spline_cluster.c#NL1_cc (3ab49b0)

    Parameters:
        n: pair index (0 .. R(R+1)/2 - 1, R = cluster.richness_nbin)
    Returns:
        richness bin nl1 of that pair
    """
    # The maps, the range check, the bin (C lines 1287-1294).
    cluster_pair_maps()

    if n < 0 or n > pairs_.n_cc - 1:
        log.log_fatal("invalid pair input n = %d (cc richness pairs = %d)", n,
                      pairs_.n_cc)
        raise SystemExit(1)
    return int(pairs_.cc_richness1[n])


# ---------------------------------------------------------------------------
# Second (larger or equal) richness bin of w_cc richness pair n.
# ---------------------------------------------------------------------------
def NL2_cc(n: int) -> int:
    """The second (larger or equal) richness bin of w_cc richness pair n.

    Translates: cosmolike/redshift_spline_cluster.c#NL2_cc (3ab49b0)

    Parameters:
        n: pair index (0 .. R(R+1)/2 - 1, R = cluster.richness_nbin)
    Returns:
        richness bin nl2 of that pair
    """
    # The maps, the range check, the bin (C lines 1309-1316).
    cluster_pair_maps()

    if n < 0 or n > pairs_.n_cc - 1:
        log.log_fatal("invalid pair input n = %d (cc richness pairs = %d)", n,
                      pairs_.n_cc)
        raise SystemExit(1)
    return int(pairs_.cc_richness2[n])
