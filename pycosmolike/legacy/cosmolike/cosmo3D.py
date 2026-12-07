"""CosmoLike's three-dimensional cosmology: the background (chi, H/H0, f_K), the linear growth factor and rate, the
linear and nonlinear matter power spectra read from the CAMB-fed tables, and the variance sigma^2(M, a) of the
smoothed linear density field (by FFTLog) for the halo model.

Translates cosmolike/cosmo3D.h and cosmolike/cosmo3D.c (cocoa-cosmolike-core 3ab49b0). The header's two structs come
first (header lines 9-17); its declaration of set_run_mode (header line 61), defined nowhere, has no Python, and
PkRatio_baryons, declared twice (header lines 56-59 and 86), is defined once below.

cosmo3D.c: background, growth and P(k) lookup functions over CAMB-fed tables (C lines 22-55).

Data flow:

  CAMB (via the C-interface setters)
    set_distances                 -> cosmology.chi  (z, chi(z) in Mpc/h)
    set_growth                    -> cosmology.G    (z, G(z), f(z);
                                     D = G*a, f = dlnD/dlna)
    set_linear_power_spectrum     -> cosmology.lnPL (ln P on log10k x z)
    set_linear_power_spectrum_cb  -> cosmology.lnPL_cb (ln P_cb, cold
                                     dark matter + baryons, on the
                                     lnPL grid; optional)
    set_non_linear_power_spectrum -> cosmology.lnP  (same layout)
  -> the lookup functions below (chi_all, norm_growfac*, f_growth, p_lin,
     p_lin_cb, p_nonlin, ...) interpolate those tables
  -> radial weights and Limber integrands (cosmo2D.c) consume them.

Unit conventions, once for the whole file (cosmology.coverH0 = c/H0 in Mpc/h = 2997.92458):

  distances = c/H0 units        (table Mpc/h, divided by coverH0)
  k         = (c/H0)^-1 units   (k[h/Mpc]*coverH0)
  P(k)      = (c/H0)^3 units    (table (Mpc/h)^3, divided by coverH0^3)

Grid contract: redshift axes consist of at most MAX_GRID_SEGMENTS uniform segments; the power spectra also have a
uniform log10 k axis. The setters check this structure and record each segment's start and inverse spacing. All builds
use that metadata for direct indexing. A caller must install tables through those setters so the grid and its
metadata remain consistent. The inverse distance reader a_chi uses its separate bucket index because chi itself is
not uniform.
"""

import math

import numpy as np

from pycosmolike import settings
from pycosmolike.legacy import accel, fftw, gsl, log, omp
from pycosmolike.legacy.cosmolike import basics, baryons, halo, structs


# ----------------------------------------------------------------------------
# The return structs of the fused lookups (header lines 9-17).
# ----------------------------------------------------------------------------
class chis:
    """chi(a) in c/H0 units and |dchi/da|, returned together by chi_all.

    Translates: cosmolike/cosmo3D.h#chis (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (header lines 9-12).
        self.chi: float = 0.0
        self.dchida: float = 0.0


class growths:
    """The growth factor D(a) and the growth rate f = dlnD/dlna, returned together by growfac_all.

    Translates: cosmolike/cosmo3D.h#growths (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (header lines 14-17).
        self.D: float = 0.0
        self.f: float = 0.0


# ----------------------------------------------------------------------------
# aux funtions
# ----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Direct-index lookup for a piecewise-uniform 1D grid.
#
# Given a query value q and segment metadata (start[], len[], xmin[],
# inv_dx[]) for nseg piecewise-uniform segments of an underlying grid of
# total length n_total, returns the bracket index j such that
# grid[j] <= q < grid[j+1].
#
# The result is clamped to [0, n_total - 2] so the caller can safely
# access grid[j] and grid[j+1] without bounds checks.
# ---------------------------------------------------------------------------
def piecewise_index(q: float, nseg: int, start: np.ndarray, len: np.ndarray, xmin: np.ndarray, inv_dx: np.ndarray,
                    n_total: int) -> int:
    """The bracket j with grid[j] <= q < grid[j+1] on a piecewise-uniform grid, clamped to [0, n_total-2].

    Translates: cosmolike/cosmo3D.c#piecewise_index (3ab49b0)

    q: query value on the grid axis; nseg: number of piecewise-uniform segments; start: first grid index of each
    segment (length nseg); len: number of grid points of each segment (length nseg; carried with the other segment
    metadata, not read by the lookup); xmin: first grid value of each segment (length nseg); inv_dx: inverse grid
    spacing of each segment (length nseg); n_total: total number of grid points.
    Returns the bracket index j with grid[j] <= q < grid[j+1], clamped to [0, n_total-2].
    """
    # Pick the segment: q is in segment s if q is in [xmin[s], xmin[s+1]).
    # Linear scan is fine for nseg <= ~10 (branch-predicted, all in L1) (C lines 97-100).
    s = 0
    while s < nseg - 1 and q >= xmin[s+1]: s += 1

    # Direct index within segment s (C lines 102-103).
    j = int(start[s]) + int((q - xmin[s]) * inv_dx[s])

    # Clamp to valid bilinear bracket range (C lines 105-108).
    if j < 0:             j = 0
    if j > n_total - 2:   j = n_total - 2
    return j


@accel.njit_inline
def _piecewise_index_nb(q, nseg, start, xmin, inv_dx, n_total):
    """Twin of piecewise_index for the Numba kernels (accel.py), in its operations: the same bracket.

    Parameters: as piecewise_index's, without len (not read). Returns: the bracket j.
    """
    s = 0
    while s < nseg - 1 and q >= xmin[s+1]:
        s += 1
    j = int(start[s]) + int((q - xmin[s]) * inv_dx[s])
    if j < 0:
        j = 0
    if j > n_total - 2:
        j = n_total - 2
    return j


def bisect_index(x: np.ndarray, n: int, q: float) -> int:
    """Not in 3ab49b0: the June 2025 code's bracket lookup of chi_all and a_chi, used under cosmolike_version "dc1".

    Translates: cosmolike/cosmo3D.c#chi_all, the bisection (CoCoA aa1530b2)

    x: the grid (non-decreasing; a repeated node allowed), length n; q: the query value.
    Returns the bracket j of "ihi = mid if x[mid] > q, else ilo = mid": the last j <= n-2 with x[j] <= q (0 below
    x[0], n-2 at or above x[n-1]), so that a repeated node x[j] = x[j+1] is never a bracket.
    """
    ilo = 0
    ihi = n - 1
    while ihi > ilo + 1:
        ll = (ihi + ilo)//2
        if x[ll] > q:
            ihi = ll
        else:
            ilo = ll
    return ilo


@accel.njit_inline
def _bisect_index_nb(x, n, q):
    """Twin of bisect_index for the Numba kernels (accel.py), in its operations: the same bracket."""
    ilo = 0
    ihi = n - 1
    while ihi > ilo + 1:
        ll = (ihi + ilo)//2
        if x[ll] > q:
            ihi = ll
        else:
            ilo = ll
    return ilo


# ----------------------------------------------------------------------------
# Background
# ----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Comoving distance chi(a) in c/H0 units. Thin wrapper returning the chi
# field of chi_all (see chi_all for the table, units and interpolation);
# callers that also need dchi/da should call chi_all once instead.
# ---------------------------------------------------------------------------
def chi(a: float) -> float:
    """The comoving distance chi(a) in c/H0 units, the chi field of chi_all.

    Translates: cosmolike/cosmo3D.c#chi (3ab49b0)

    a: scale factor (a = 1/(1+z)).
    Returns chi(a) in c/H0 units (cosmology.coverH0 = c/H0 in Mpc/h).
    """
    # One fused lookup (C lines 131-132).
    r = chi_all(a)
    return r.chi


# ---------------------------------------------------------------------------
# Distance derivative |dchi/da| = (1/a^2) dchi/dz in c/H0 units. Thin
# wrapper returning the dchida field of chi_all; positive by the sign
# convention documented there (the minus sign of dz/da is dropped).
# ---------------------------------------------------------------------------
def dchi_da(a: float) -> float:
    """|dchi/da| = (1/a^2) dchi/dz in c/H0 units, the dchida field of chi_all.

    Translates: cosmolike/cosmo3D.c#dchi_da (3ab49b0)

    a: scale factor.
    Returns (1/a^2) dchi/dz at a, in c/H0 units.
    """
    # One fused lookup (C lines 148-149).
    r = chi_all(a)
    return r.dchida


# ---------------------------------------------------------------------------
# Comoving distance chi(a) and its derivative in one table lookup.
#
# Reads the CAMB-fed table cosmology.chi (chi[0][j] = z_j, chi[1][j] =
# chi(z_j) in Mpc/h, loaded by set_distances in the C interface). With
# z = 1/a - 1 and dy = (z - z_j)/(z_{j+1} - z_j) in the bracket [j, j+1]:
#
#   chi(z)  = chi_j + dy*(chi_{j+1} - chi_j)
#   dchi/dz = down + dy*(up - down)
#     up   = (chi_{j+2} - chi_j)/(z_{j+2} - z_j)         (centered at j+1)
#     down = (chi_{j+1} - chi_{j-1})/(z_{j+1} - z_{j-1}) (centered at j;
#            one-sided slope over [j, j+1] when j = 0)
#
# Unit conventions: the table stores chi in Mpc/h; the result divides by
# cosmology.coverH0 = c/H0 in Mpc/h (2997.92458), so cosmolike distances
# are in c/H0 units. The derivative is returned per unit a,
#
#   result.dchida = (dchi/dz)/coverH0/a^2,
#
# i.e. |dchi/da|: only the magnitude |dz/da| = 1/a^2 of the Jacobian is
# applied, so dchida is positive although chi decreases with a.
#
# A direct-index lookup uses the piecewise-uniform z grid metadata
# populated by set_distances. Clamp j so the j+2 read of the "up" slope
# stays within the table.
#
# Cache invalidation:
# no static state. The cosmology.chi table and its
# grid metadata are replaced by set_distances, which also bumps
# cosmology.random so downstream caches rebuild.
# ---------------------------------------------------------------------------
def chi_all(a: float) -> chis:
    """chi(a) and |dchi/da| from one bracket of cosmology.chi, in c/H0 units.

    Translates: cosmolike/cosmo3D.c#chi_all (3ab49b0)

    a: scale factor (a = 1/(1+z)).
    Returns chis with chi = chi(a) in c/H0 units, dchida = (1/a^2) dchi/dz.
    """
    z = 1.0/a - 1.0

    # Direct-index lookup on the piecewise-uniform z grid (cosmology.chi_z_*
    # metadata, populated by whichever function fills cosmology.chi) (C lines 193-201).
    if settings.is_dc1():
        # Not in 3ab49b0: the June 2025 code's bisection, which accepts the repeated node z = 3.0 of the 2025
        # likelihoods' grid (set_distances); away from the table's last interval it reads the same nodes as below.
        j = bisect_index(structs.cosmology.chi[0], structs.cosmology.chi_nz, z)
    else:
        j = piecewise_index(z,
                            structs.cosmology.chi_z_nseg,
                            structs.cosmology.chi_z_seg_start,
                            structs.cosmology.chi_z_seg_len,
                            structs.cosmology.chi_z_seg_xmin,
                            structs.cosmology.chi_z_seg_inv_dx,
                            structs.cosmology.chi_nz)

    # Pre-load the grid points and chi values used by both the chi(z)
    # interpolation and the dchi/dz finite-difference derivative.
    # The j+2 access requires j <= chi_nz - 3; piecewise_index already
    # clamps to chi_nz - 2, so jc clamps once more for the j+2 read. In the
    # last interval, [z_{nz-2}, z_{nz-1}], jc is the previous bracket nz-3:
    # there dy >= 1, so chi and dchi/dz are linear extrapolations from that
    # bracket rather than interpolations (C lines 203-220).
    jc = structs.cosmology.chi_nz - 3 if (j > structs.cosmology.chi_nz - 3) else j

    zjm1 = structs.cosmology.chi[0, jc-1] if (jc > 0) else 0.0  # unused if jc==0
    zj   = structs.cosmology.chi[0, jc  ]
    zj1  = structs.cosmology.chi[0, jc+1]
    zj2  = structs.cosmology.chi[0, jc+2]

    cjm1 = structs.cosmology.chi[1, jc-1] if (jc > 0) else 0.0  # unused if jc==0
    cj   = structs.cosmology.chi[1, jc  ]
    cj1  = structs.cosmology.chi[1, jc+1]
    cj2  = structs.cosmology.chi[1, jc+2]

    dy = (z - zj) / (zj1 - zj)

    # chi(z) by linear interpolation between j and j+1 (C lines 224-225).
    chi_interp = cj + dy * (cj1 - cj)

    # dchi/dz by linear interpolation of two centered finite differences:
    #   "up"   = slope between (j, j+2)
    #   "down" = slope between (j-1, j+1)   (or (j, j+1) at the boundary j=0) (C lines 227-234).
    up = (cj2 - cj) / (zj2 - zj)
    down = ((cj1 - cjm1) / (zj1 - zjm1)
            if (jc > 0) else
            (cj1 - cj  ) / (zj1 - zj  ))
    dchidz = down + dy * (up - down)

    # convert Mpc/h -> c/H0 units (divide by coverH0 = c/H0 in Mpc/h =
    # 2997.92458), and d(chi)/dz -> d(chi)/da via |dz/da| = 1/a^2 (C lines 236-241).
    result = chis()
    result.chi    = chi_interp / structs.cosmology.coverH0
    result.dchida = dchidz / structs.cosmology.coverH0 / (a * a)
    return result


@accel.njit_inline
def _chi_all_nb(a, args):
    """Twin of chi_all for the Numba kernels (accel.py), in its operations.

    Parameters: a; args, the tuple of chi_args (the distance table cosmology.chi [2][chi_nz], the cosmology.chi_z_*
        grid metadata, chi_nz, coverH0, and dc1, true under cosmolike_version "dc1"). Returns: (chi, dchida), as
        chi_all's fields.
    """
    chi_tab, nseg, seg_start, seg_xmin, seg_inv_dx, chi_nz, coverH0, dc1 = args
    z = 1.0/a - 1.0
    if dc1:
        j = _bisect_index_nb(chi_tab[0], chi_nz, z)
    else:
        j = _piecewise_index_nb(z, nseg, seg_start, seg_xmin, seg_inv_dx, chi_nz)
    jc = chi_nz - 3 if (j > chi_nz - 3) else j
    zjm1 = chi_tab[0, jc-1] if (jc > 0) else 0.0
    zj = chi_tab[0, jc]
    zj1 = chi_tab[0, jc+1]
    zj2 = chi_tab[0, jc+2]
    cjm1 = chi_tab[1, jc-1] if (jc > 0) else 0.0
    cj = chi_tab[1, jc]
    cj1 = chi_tab[1, jc+1]
    cj2 = chi_tab[1, jc+2]
    dy = (z - zj) / (zj1 - zj)
    chi_interp = cj + dy * (cj1 - cj)
    up = (cj2 - cj) / (zj2 - zj)
    down = ((cj1 - cjm1) / (zj1 - zjm1)
            if (jc > 0) else
            (cj1 - cj) / (zj1 - zj))
    dchidz = down + dy * (up - down)
    return chi_interp / coverH0, dchidz / coverH0 / (a * a)


@accel.njit_inline
def _hoverh0_nb(a, args):
    """Twin of hoverh0 (1/dchi_dz(a), dchi_dz(a) = a^2 dchi_da(a)) for the Numba kernels, in its operations.

    Parameters: as _chi_all_nb's. Returns: H(a)/H0.
    """
    dchida = _chi_all_nb(a, args)[1]
    return 1.0/((a*a)*dchida)


def chi_args() -> tuple:
    """Not in the C: the arguments of _chi_all_nb and _hoverh0_nb (the tuple args), from the current cosmology (the
    distance table and its grid metadata), for the Numba kernels."""
    c = structs.cosmology
    return (c.chi, c.chi_z_nseg, c.chi_z_seg_start, c.chi_z_seg_xmin, c.chi_z_seg_inv_dx, c.chi_nz, c.coverH0,
            settings.is_dc1())


# ---------------------------------------------------------------------------
# dchi/dz = a^2 * dchi_da(a) in c/H0 units. Equals c/H(z) in units of
# c/H0, i.e. H0/H(z): the inverse of hoverh0.
# ---------------------------------------------------------------------------
def dchi_dz(a: float) -> float:
    """dchi/dz = a^2 |dchi/da| = H0/H(z), in c/H0 units.

    Translates: cosmolike/cosmo3D.c#dchi_dz (3ab49b0)

    a: scale factor.
    Returns dchi/dz at a, in c/H0 units.
    """
    # (C line 256.)
    return (a*a)*dchi_da(a)


# ---------------------------------------------------------------------------
# Dimensionless Hubble rate H(a)/H0 = 1/(dchi/dz), read off the tabulated
# distances (one chi_all lookup), so the expansion history is consistent
# with the chi table by construction.
# ---------------------------------------------------------------------------
def hoverh0(a: float) -> float:
    """H(a)/H0 = 1/(dchi/dz), from one chi_all lookup.

    Translates: cosmolike/cosmo3D.c#hoverh0 (3ab49b0)

    a: scale factor.
    Returns H(a)/H0.
    """
    # (C line 272.)
    return 1.0/dchi_dz(a)


# ---------------------------------------------------------------------------
# H(a)/H0 = 1/(a^2 * dchida) from a dchi/da value the caller already
# holds. Node-precompute loops (see create_cosmo_nodes in cosmo2D.c)
# fetch chi and dchida in one chi_all call and use this to avoid
# hoverh0's second table lookup.
# ---------------------------------------------------------------------------
def hoverh0v2(a: float, dchida: float) -> float:
    """H(a)/H0 = 1/(a^2 dchida), from a dchi/da the caller already holds.

    Translates: cosmolike/cosmo3D.c#hoverh0v2 (3ab49b0)

    a: scale factor; dchida: (1/a^2) dchi/dz at a, as returned by chi_all.
    Returns H(a)/H0.
    """
    # (C line 290.)
    return 1.0/((a*a)*dchida)


# ---------------------------------------------------------------------------
# Bucket index of the chi column for a_chi.
#
# Why it exists: a_chi runs millions of times per likelihood evaluation
# (the two-radius RSD kernel of the Limber C_gg calls it twice per lens
# bin, multipole and node), and a binary search, with branches the CPU
# cannot predict, made it ~8% of all cycles of a des_cluster 6x2pt+N
# evaluation in a perf profile. The chi column is not uniform, so
# the direct-index trick of the z axes does not apply; instead the chi
# range is cut into equal buckets, and each bucket stores the bracket of
# its lower edge:
#
#   chi_bucket[b] = largest j <= chi_nz-2 with chi_j <= chi_min + b*dx
#
# a_chi then starts at chi_bucket[b] and walks the few nodes to the
# bracket (see the exactness note there). Two buckets per node keep the
# walk at a step or two.
#
# A chi column that is not strictly increasing has no unique bracket (and
# a zero-width interval would divide by zero in a_chi): abort.
#
# Cache invalidation:
# set_distances calls this after every refill of cosmology.chi (always
# serially, from Python, before any parallel region reads a_chi).
# ---------------------------------------------------------------------------
@accel.njit
def _set_chi_bucket_index_nb(x, nz, idx):
    """Numba kernel of set_chi_bucket_index's two loops, in their operations: the check that chi(z) increases, then
    the bracket of each bucket's lower edge, written into idx [2 nz]. Returns (True, dx), or (False, 0) where chi(z)
    does not increase (the caller then runs the plain loop, which reports it)."""
    for j in range(nz-1):
        if not (x[j] < x[j+1]):
            return False, 0.0
    nb = 2*nz
    dx = (x[nz-1] - x[0])/(float(nb))
    j = 0
    for b in range(nb):
        lo = x[0] + b*dx
        while j < nz-2 and x[j+1] <= lo:
            j += 1
        idx[b] = j
    return True, dx


def set_chi_bucket_index() -> None:
    """Builds a_chi's bucket index of the chi column (2 chi_nz equal buckets); stops if chi(z) does not increase.

    Translates: cosmolike/cosmo3D.c#set_chi_bucket_index (3ab49b0)

    Returns nothing; fills the chi_bucket fields of cosmology.
    """
    # Drop the old index (C lines 323-325).
    # free(cosmology.chi_bucket): nothing in Python
    structs.cosmology.chi_bucket = None
    structs.cosmology.chi_nbucket = 0

    # Check that chi(z) increases strictly (C lines 326-334).
    nz = structs.cosmology.chi_nz
    x = structs.cosmology.chi[1]
    if accel.USE_NUMBA and isinstance(x, np.ndarray):  # the Numba kernel of the two loops below (accel.py)
        idx = np.empty(2*nz, dtype=np.int32)
        ok, dx = _set_chi_bucket_index_nb(x, nz, idx)
        if ok:
            structs.cosmology.chi_bucket = idx
            structs.cosmology.chi_bucket_min = x[0]
            structs.cosmology.chi_bucket_inv_dx = 1.0/dx
            structs.cosmology.chi_nbucket = 2*nz
            return
    for j in range(nz-1):
        if not (x[j] < x[j+1]):
            log.log_fatal("chi(z) is not strictly increasing at z = %g",
                          structs.cosmology.chi[0, j])
            raise SystemExit(1)

    # Allocate the index (C lines 335-339).
    nb = 2*nz
    idx = np.empty(nb, dtype=np.int32)  # malloc(nb*sizeof(int))
    if idx is None:
        log.log_fatal("array allocation failed"); raise SystemExit(1)

    # The bracket of each bucket's lower edge (C lines 340-348).
    dx = (x[nz-1] - x[0])/(float(nb))
    j = 0
    for b in range(nb):
        lo = x[0] + b*dx
        while j < nz-2 and x[j+1] <= lo:
            j += 1
        idx[b] = j

    # Store the index (C lines 349-352).
    structs.cosmology.chi_bucket = idx
    structs.cosmology.chi_bucket_min = x[0]
    structs.cosmology.chi_bucket_inv_dx = 1.0/dx
    structs.cosmology.chi_nbucket = nb


# ---------------------------------------------------------------------------
# Inverse distance lookup a(chi): the bracket j of chi on the chi column
# of cosmology.chi, then linear inverse interpolation of z in it,
#
#   z = z_j + dy*(z_{j+1} - z_j),  dy = (chi - chi_j)/(chi_{j+1} - chi_j),
#
# and a = 1/(1+z). The input is converted from c/H0 units to the table's
# Mpc/h (io_chi * coverH0).
#
# The bracket comes from the bucket index (set_chi_bucket_index) and is
# exactly the one of the bisection "ihi = mid if chi_mid > chi, else
# ilo = mid": inside [chi_0, chi_{nz-1}) the unique j with
# chi_j <= chi < chi_{j+1}; 0 below chi_0; nz-2 at or above chi_{nz-1},
# and for NaN (every comparison with NaN is false, so ihi never moves).
# With the same interpolation, a_chi is bitwise equal to that bisection.
#
# Cache invalidation:
# no static state; the table and its bucket index are maintained by
# set_distances (see chi_all).
# ---------------------------------------------------------------------------
def a_chi(io_chi: float) -> float:
    """The scale factor a(chi), by the bucket index and linear inverse interpolation of z in chi.

    Translates: cosmolike/cosmo3D.c#a_chi (3ab49b0)

    io_chi: comoving distance in c/H0 units.
    Returns the scale factor a with chi(a) = io_chi.
    """
    # convert c/H0 units -> the table's Mpc/h (multiply by coverH0 =
    # c/H0 in Mpc/h = 2997.92458) (C lines 383-385).
    chi = io_chi*structs.cosmology.coverH0

    # The bracket: bucket, then a short walk; the edge brackets outside (C lines 387-409).
    x = structs.cosmology.chi[1]
    nz = structs.cosmology.chi_nz
    j = 0
    if settings.is_dc1():
        # Not in 3ab49b0: the June 2025 code's bisection (no bucket index under "dc1"; set_distances). The same
        # bracket, a repeated node never one.
        j = bisect_index(x, nz, chi)
    elif chi >= x[0] and chi < x[nz-1]:  # false for NaN
        b = int((chi - structs.cosmology.chi_bucket_min)*
                structs.cosmology.chi_bucket_inv_dx)
        if b > structs.cosmology.chi_nbucket - 1:
            b = structs.cosmology.chi_nbucket - 1
        j = int(structs.cosmology.chi_bucket[b])
        # b can be one bucket off where chi sits on a bucket edge (the
        # product above rounds), so walk both ways to the bracket
        while j > 0 and x[j] > chi:
            j -= 1
        while j < nz-2 and x[j+1] <= chi:
            j += 1
    else:
        j = 0 if (chi < x[0]) else nz-2

    # Linear inverse interpolation of z (C lines 411-414).
    dy = ((chi                             - structs.cosmology.chi[1, j])/
          (structs.cosmology.chi[1, j+1] - structs.cosmology.chi[1, j]))
    z = structs.cosmology.chi[0, j] + dy*(structs.cosmology.chi[0, j+1]-structs.cosmology.chi[0, j])
    return 1.0/(1.0+z)


# ----------------------------------------------------------------------------
# Growth Factor
# ----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Linear growth factor D(a) normalized to D(a=1) = 1: shorthand for
# norm_growfac(a, true) = G(z)*a/G(0) (see norm_growfac).
# ---------------------------------------------------------------------------
def growfac(a: float) -> float:
    """The linear growth factor D(a) normalized to D(1) = 1: norm_growfac(a, True).

    Translates: cosmolike/cosmo3D.c#growfac (3ab49b0)

    a: scale factor.
    Returns D(a) with D(1) = 1.
    """
    # (C line 436.)
    return norm_growfac(a, True)


# ---------------------------------------------------------------------------
# Linear growth factor D(a) = G(z)*a from the CAMB-fed table cosmology.G
# (G[0][j] = z_j, G[1][j] = G(z_j) with D = G*a, loaded by set_growth in
# the C interface). With z = 1/a - 1 and linear interpolation in the
# bracket [j, j+1]:
#
#   G(z) = G_j + dy*(G_{j+1} - G_j),  dy = (z - z_j)/(z_{j+1} - z_j)
#   D(a) = G(z)*a          (normalize_z0 = false)
#   D(a) = G(z)*a/G(0)     (normalize_z0 = true: then D(a=1) = 1,
#                           since a = 1 at z = 0)
#
# G(0) comes from bracket j = 0 because the grid starts at z = 0.
# The query-z bracket comes from a direct-index lookup on the
# piecewise-uniform z grid (cosmology.G_z_* metadata).
#
# Cache invalidation:
# no static state. The cosmology.G table and its
# grid metadata are replaced by set_growth, which also bumps
# cosmology.random.
# ---------------------------------------------------------------------------
def norm_growfac(a: float, normalize_z0: bool) -> float:
    """The linear growth factor D(a) = G(z) a, divided by G(0) when normalize_z0 is true.

    Translates: cosmolike/cosmo3D.c#norm_growfac (3ab49b0)

    a: scale factor; normalize_z0: True divides by G(0) so that D(a=1) = 1.
    Returns D(a), normalized per normalize_z0.
    """
    # ---------------------------------------------------------------
    # First lookup: G(z=0), used as the z=0 normalization. Skipped
    # entirely if normalize_z0 == false (the value is unused) (C lines 468-479).
    # ---------------------------------------------------------------
    # Question (see the page, Tests to run 4): G(0) assumes the growth grid starts at z = 0.
    growfact1 = 0.0
    if normalize_z0:
        # z=0 always falls in the first bracket of a grid that starts at 0.
        j = 0
        dy = ((0.0                         - structs.cosmology.G[0, j]) /
              (structs.cosmology.G[0, j+1] - structs.cosmology.G[0, j]))
        growfact1 = structs.cosmology.G[1, j] + dy * (structs.cosmology.G[1, j+1] - structs.cosmology.G[1, j])

    # ---------------------------------------------------------------
    # Second lookup: G at the query redshift. Direct-index lookup on
    # the piecewise-uniform z grid (cosmology.G_z_* metadata) (C lines 481-500).
    # ---------------------------------------------------------------
    z = 1.0/a - 1.0

    j = piecewise_index(z,
                        structs.cosmology.G_z_nseg,
                        structs.cosmology.G_z_seg_start,
                        structs.cosmology.G_z_seg_len,
                        structs.cosmology.G_z_seg_xmin,
                        structs.cosmology.G_z_seg_inv_dx,
                        structs.cosmology.G_nz)

    dy = ((z                           - structs.cosmology.G[0, j])/
          (structs.cosmology.G[0, j+1] - structs.cosmology.G[0, j]))

    G = structs.cosmology.G[1, j] + dy*(structs.cosmology.G[1, j+1] - structs.cosmology.G[1, j])

    return (G*a)/growfact1 if normalize_z0 else G*a


@accel.njit_inline
def _a_chi_nb(io_chi, args):
    """Twin of a_chi for the Numba kernels (accel.py), in its operations: the same bracket, the same interpolation.

    Parameters: io_chi; args, the tuple of a_chi_args (cosmology.chi [2][chi_nz], chi_nz, coverH0, the
        cosmology.chi_bucket* index, and dc1, true under cosmolike_version "dc1"). Returns: a.
    """
    chi_tab, chi_nz, coverH0, bucket, bucket_min, bucket_inv_dx, nbucket, dc1 = args
    chi = io_chi*coverH0
    nz = chi_nz
    j = 0
    if dc1:
        j = _bisect_index_nb(chi_tab[1], nz, chi)
    elif chi >= chi_tab[1, 0] and chi < chi_tab[1, nz-1]:
        b = int((chi - bucket_min)*bucket_inv_dx)
        if b > nbucket - 1:
            b = nbucket - 1
        j = int(bucket[b])
        while j > 0 and chi_tab[1, j] > chi:
            j -= 1
        while j < nz-2 and chi_tab[1, j+1] <= chi:
            j += 1
    else:
        j = 0 if (chi < chi_tab[1, 0]) else nz-2
    dy = ((chi - chi_tab[1, j]) /
          (chi_tab[1, j+1] - chi_tab[1, j]))
    z = chi_tab[0, j] + dy*(chi_tab[0, j+1]-chi_tab[0, j])
    return 1.0/(1.0+z)


def a_chi_args() -> tuple:
    """Not in the C: the arguments of _a_chi_nb (the tuple args), from the current cosmology, for the Numba kernels."""
    c = structs.cosmology
    bucket = c.chi_bucket if c.chi_bucket is not None else np.zeros(1, dtype=np.int32)  # none under "dc1"
    return (c.chi, c.chi_nz, c.coverH0, bucket, c.chi_bucket_min, c.chi_bucket_inv_dx, c.chi_nbucket,
            settings.is_dc1())


# ---------------------------------------------------------------------------
# Logarithmic growth rate f(z) = dlnD/dlna for D = G*a (note the argument
# is z, not a), by linear interpolation of row 2 of the cosmology.G table:
#
#   f(z) = f_j + dy*(f_{j+1} - f_j),  dy = (z - z_j)/(z_{j+1} - z_j)
#
# set_growth fills that row at every node, f = 1 - (1+z)(dG/dz)/G, with
# dG/dz from a five-point stencil of G (the derivation and the measured
# errors are in set_growth's comment). The bracket is found by direct
# indexing on the piecewise-uniform z grid, as in norm_growfac.
#
# Cache invalidation:
# no static state; the table is maintained by
# set_growth.
# ---------------------------------------------------------------------------
def f_growth(z: float) -> float:
    """The growth rate f(z) = dlnD/dlna (argument z, not a), interpolated linearly in row 2 of cosmology.G.

    Translates: cosmolike/cosmo3D.c#f_growth (3ab49b0)

    z: redshift.
    Returns f(z) = dlnD/dlna.
    """
    # Direct-index lookup on the piecewise-uniform z grid; metadata
    # populated by whichever function fills cosmology.G (C lines 526-531).
    j = piecewise_index(z, structs.cosmology.G_z_nseg,
                        structs.cosmology.G_z_seg_start, structs.cosmology.G_z_seg_len,
                        structs.cosmology.G_z_seg_xmin,  structs.cosmology.G_z_seg_inv_dx,
                        structs.cosmology.G_nz)

    # Linear interpolation of f (C lines 533-539).
    zj  = structs.cosmology.G[0, j]
    zj1 = structs.cosmology.G[0, j+1]
    fj  = structs.cosmology.G[2, j]
    fj1 = structs.cosmology.G[2, j+1]

    dy = (z - zj) / (zj1 - zj)
    return fj + dy * (fj1 - fj)


@accel.njit_inline
def _f_growth_nb(z, args):
    """Twin of f_growth for the Numba kernels (accel.py), in its operations.

    Parameters: z; args, the tuple of f_growth_args (cosmology.G [3][G_nz], the cosmology.G_z_* grid metadata,
        G_nz). Returns: f(z).
    """
    G, nseg, seg_start, seg_xmin, seg_inv_dx, G_nz = args
    j = _piecewise_index_nb(z, nseg, seg_start, seg_xmin, seg_inv_dx, G_nz)
    zj = G[0, j]
    zj1 = G[0, j+1]
    fj = G[2, j]
    fj1 = G[2, j+1]
    dy = (z - zj) / (zj1 - zj)
    return fj + dy * (fj1 - fj)


def f_growth_args() -> tuple:
    """Not in the C: the arguments of _f_growth_nb (the tuple args), from the current cosmology, for the kernels."""
    c = structs.cosmology
    return (c.G, c.G_z_nseg, c.G_z_seg_start, c.G_z_seg_xmin, c.G_z_seg_inv_dx, c.G_nz)


# ---------------------------------------------------------------------------
# Growth factor D(a) and growth rate f(a) fused in one bracket lookup:
# the formulas of norm_growfac and f_growth (see those headers) evaluated
# in a single bracket of the cosmology.G table at z = 1/a - 1 (row 1 for
# G, row 2 for f), plus the j = 0 lookup of the G(0) normalization.
#
# Cache invalidation:
# no static state; the table is maintained by
# set_growth.
# ---------------------------------------------------------------------------
def norm_growfac_all(a: float, normalize_z0: bool) -> growths:
    """D(a) and f(a) from one bracket of cosmology.G; G(0) is always computed.

    Translates: cosmolike/cosmo3D.c#norm_growfac_all (3ab49b0)

    a: scale factor; normalize_z0: True divides D by G(0) so that D(a=1) = 1.
    Returns growths with D = D(a), f = dlnD/dlna at a.
    """
    # ---------------------------------------------------------------
    # First lookup: G(z=0), used as the z=0 normalization. With z=0
    # and a piecewise-uniform grid that starts at z=0, the bracket is
    # always j=0; we pick that explicitly to skip the search entirely (C lines 561-573).
    # ---------------------------------------------------------------
    growfact1 = 0.0  # double growfact1; (set in the C's { } block below, whose z, j, dy are local to it)
    z = 0.0
    j = 0
    dy = ((z                           - structs.cosmology.G[0, j]) /
          (structs.cosmology.G[0, j+1] - structs.cosmology.G[0, j]))
    growfact1 = structs.cosmology.G[1, j] + dy * (structs.cosmology.G[1, j+1] - structs.cosmology.G[1, j])

    # ---------------------------------------------------------------
    # Second lookup: G at the query redshift. Direct-index lookup on
    # the piecewise-uniform z grid; metadata populated by set_growth,
    # the setter that fills cosmology.G (C lines 575-585).
    # ---------------------------------------------------------------
    z = 1.0/a - 1.0

    j = piecewise_index(z, structs.cosmology.G_z_nseg,
                        structs.cosmology.G_z_seg_start, structs.cosmology.G_z_seg_len,
                        structs.cosmology.G_z_seg_xmin,  structs.cosmology.G_z_seg_inv_dx,
                        structs.cosmology.G_nz)

    # Interpolate G and f in the bracket (C lines 587-600).
    zj  = structs.cosmology.G[0, j  ]
    zj1 = structs.cosmology.G[0, j+1]
    Gj  = structs.cosmology.G[1, j  ]
    Gj1 = structs.cosmology.G[1, j+1]
    fj  = structs.cosmology.G[2, j  ]
    fj1 = structs.cosmology.G[2, j+1]

    dy = (z - zj) / (zj1 - zj)
    G  = Gj + dy * (Gj1 - Gj)

    Gf = growths()
    Gf.f = fj + dy * (fj1 - fj)
    Gf.D = (G*a)/growfact1 if normalize_z0 else (G*a)
    return Gf


# ---------------------------------------------------------------------------
# D(a) normalized to D(1) = 1 and f(a) in one lookup: shorthand for
# norm_growfac_all(a, true).
# ---------------------------------------------------------------------------
@accel.njit_inline
def _norm_growfac_all_nb(a, normalize_z0, args):
    """Twin of norm_growfac_all for the Numba kernels (accel.py), in its operations.

    Parameters: a, normalize_z0: as norm_growfac_all's; args, the tuple of f_growth_args (cosmology.G [3][G_nz] and
        its grid metadata). Returns: (D, f), as the growths' fields.
    """
    G, nseg, seg_start, seg_xmin, seg_inv_dx, G_nz = args
    z = 0.0
    j = 0
    dy = ((z - G[0, j]) /
          (G[0, j+1] - G[0, j]))
    growfact1 = G[1, j] + dy * (G[1, j+1] - G[1, j])
    z = 1.0/a - 1.0
    j = _piecewise_index_nb(z, nseg, seg_start, seg_xmin, seg_inv_dx, G_nz)
    zj = G[0, j]
    zj1 = G[0, j+1]
    Gj = G[1, j]
    Gj1 = G[1, j+1]
    fj = G[2, j]
    fj1 = G[2, j+1]
    dy = (z - zj) / (zj1 - zj)
    Gz = Gj + dy * (Gj1 - Gj)
    f = fj + dy * (fj1 - fj)
    D = (Gz*a)/growfact1 if normalize_z0 else (Gz*a)
    return D, f


def growfac_all(a: float) -> growths:
    """D(a) with D(1) = 1, and f(a), in one lookup: norm_growfac_all(a, True).

    Translates: cosmolike/cosmo3D.c#growfac_all (3ab49b0)

    a: scale factor.
    Returns growths with D and f.
    """
    # (C line 615.)
    return norm_growfac_all(a, True)


# ----------------------------------------------------------------------------
# Power Spectrum (LINEAR)
# ----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Linear matter power spectrum P_lin(k, a) by bilinear interpolation of
# ln P on the CAMB-fed (log10 k, z) table cosmology.lnPL (loaded by
# set_linear_power_spectrum in the C interface). Table layout:
#
#   lnPL[i][j]       = ln P at (log10k_i, z_j), P in (Mpc/h)^3
#   lnPL[i][lnPL_nz] = log10k_i  (k axis, k in h/Mpc)
#   lnPL[lnPL_nk][j] = z_j       (z axis)
#
# Unit conventions: the input k is in (c/H0)^-1 units, i.e.
# k = k[h/Mpc]*coverH0, so the query point is (log10(k/coverH0),
# z = 1/a - 1); the result exp(lnP)/coverH0^3 converts (Mpc/h)^3 to
# (c/H0)^3 units. A query outside the grid keeps the nearest edge
# bracket, so ln P is linearly extrapolated from that bracket.
#
# Bracket selection uses direct indexing: one uniform segment in
# log10 k and piecewise-uniform z segments, via cosmology.lnPL_* metadata.
#
# Cache invalidation:
# no static state. The cosmology.lnPL table and its
# grid metadata are replaced by set_linear_power_spectrum, which also
# bumps cosmology.random.
# ---------------------------------------------------------------------------
def p_lin(k: float, a: float) -> float:
    """P_lin(k, a) in (c/H0)^3, bilinear in ln P on (log10 k, z); power-law extrapolation outside the table.

    Translates: cosmolike/cosmo3D.c#p_lin (3ab49b0)

    k: wavenumber in (c/H0)^-1 units (k = k[h/Mpc]*coverH0); a: scale factor.
    Returns P_lin(k, a) in (c/H0)^3 units.
    """
    # k is in (c/H0)^-1 units; dividing by coverH0 = c/H0 in Mpc/h gives
    # h/Mpc, whose log10 is the table's k axis (C lines 657-663).
    log10k = math.log10(k / structs.cosmology.coverH0)
    z      = 1.0 / a - 1.0

    # logk = cosmology.lnPL[0:nk, cosmology.lnPL_nz]
    # z    = cosmology.lnPL[cosmology.lnPL_nk, 0:nz]

    # -----------------------------------------------------------------
    # Direct-index lookup on log10k axis (single uniform segment) and
    # z axis (piecewise-uniform): one multiply and one cast per axis (on z
    # after a short scan over the few segments) in place of a binary search
    # and its unpredictable branches.
    #
    # Index is clamped so [i, i+1] and [j, j+1] are always valid;
    # out-of-range queries keep the nearest edge bracket, from which ln P
    # is extrapolated linearly (dx or dy outside [0, 1]) (C lines 665-682).
    # -----------------------------------------------------------------
    i = int((log10k - structs.cosmology.lnPL_log10k_min) * structs.cosmology.lnPL_log10k_inv_dx)
    if i < 0:                               i = 0
    if i > structs.cosmology.lnPL_nk - 2:   i = structs.cosmology.lnPL_nk - 2

    j = piecewise_index(z, structs.cosmology.lnPL_z_nseg,
                        structs.cosmology.lnPL_z_seg_start, structs.cosmology.lnPL_z_seg_len,
                        structs.cosmology.lnPL_z_seg_xmin,  structs.cosmology.lnPL_z_seg_inv_dx,
                        structs.cosmology.lnPL_nz)

    # Compute interpolation fractions from the grid points stored in the table (C lines 684-691).
    xi  = structs.cosmology.lnPL[i  , structs.cosmology.lnPL_nz]
    xi1 = structs.cosmology.lnPL[i+1, structs.cosmology.lnPL_nz]
    zj  = structs.cosmology.lnPL[structs.cosmology.lnPL_nk, j  ]
    zj1 = structs.cosmology.lnPL[structs.cosmology.lnPL_nk, j+1]

    dx = (log10k - xi) / (xi1 - xi)
    dy = (z      - zj) / (zj1 - zj)

    # Bilinear ln P (C lines 693-696).
    out_lnP = (  (1-dx)*(1-dy) * structs.cosmology.lnPL[i  , j  ]
               + (1-dx)*   dy  * structs.cosmology.lnPL[i  , j+1]
               +    dx *(1-dy) * structs.cosmology.lnPL[i+1, j  ]
               +    dx *   dy  * structs.cosmology.lnPL[i+1, j+1])

    # (Mpc/h)^3 -> (c/H0)^3 units: divide by coverH0^3, with coverH0 =
    # c/H0 = 2997.92458 Mpc/h (C lines 698-700).
    return math.exp(out_lnP) / (structs.cosmology.coverH0 * structs.cosmology.coverH0 * structs.cosmology.coverH0)


@accel.njit_inline
def _p_lin_nb(k, a, args):
    """Twin of p_lin for the Numba kernels (accel.py), in its operations.

    Parameters: k, a; args, the tuple of p_lin_args (cosmology.lnPL and its grid metadata, coverH0).
    Returns: P_lin(k, a) in (c/H0)^3 units.
    """
    lnPL, nk, nz, log10k_min, log10k_inv_dx, nseg, seg_start, seg_xmin, seg_inv_dx, coverH0 = args
    log10k = math.log10(k / coverH0)
    z = 1.0 / a - 1.0
    i = int((log10k - log10k_min) * log10k_inv_dx)
    if i < 0:
        i = 0
    if i > nk - 2:
        i = nk - 2
    j = _piecewise_index_nb(z, nseg, seg_start, seg_xmin, seg_inv_dx, nz)
    xi = lnPL[i, nz]
    xi1 = lnPL[i+1, nz]
    zj = lnPL[nk, j]
    zj1 = lnPL[nk, j+1]
    dx = (log10k - xi) / (xi1 - xi)
    dy = (z - zj) / (zj1 - zj)
    out_lnP = ((1-dx)*(1-dy) * lnPL[i, j]
               + (1-dx)*dy * lnPL[i, j+1]
               + dx*(1-dy) * lnPL[i+1, j]
               + dx*dy * lnPL[i+1, j+1])
    return math.exp(out_lnP) / (coverH0 * coverH0 * coverH0)


def p_lin_args() -> tuple:
    """Not in the C: the arguments of _p_lin_nb (the tuple args), from the current cosmology, for the kernels."""
    c = structs.cosmology
    return (c.lnPL, c.lnPL_nk, c.lnPL_nz, c.lnPL_log10k_min, c.lnPL_log10k_inv_dx, c.lnPL_z_nseg,
            c.lnPL_z_seg_start, c.lnPL_z_seg_xmin, c.lnPL_z_seg_inv_dx, c.coverH0)


# ---------------------------------------------------------------------------
# Linear power spectrum of cold dark matter plus baryons, P_cb(k, a): the
# matter field without the massive neutrinos, which free-stream out of
# halos. Its evolving variance is used by every halo statistic.
#
# Table: cosmology.lnPL_cb[i][j] = ln P_cb at (log10k_i, z_j), installed
# by set_linear_power_spectrum_cb on the grid of cosmology.lnPL; the axes
# and the direct-index metadata are read from lnPL. The function below is
# p_lin with lnPL_cb in place of lnPL in the four value reads: the same
# brackets, fractions and arithmetic, so a P_cb table equal to P_lin
# returns p_lin's values bit for bit.
#
# Precondition: cosmology.lnPL_cb installed. This reader does not check
# it (a NULL table is dereferenced), so the caller must. The halo
# variance does not call it: sigma2_fields_build reads lnPL_cb directly,
# and the cb variance reader aborts when the table is missing.
#
# Cache invalidation:
# no static state. set_linear_power_spectrum_cb bumps cosmology.random
# when it installs a new table.
# ---------------------------------------------------------------------------
def p_lin_cb(k: float, a: float) -> float:
    """P_cb(k, a) in (c/H0)^3: p_lin with the values of cosmology.lnPL_cb on lnPL's grid (no caller).

    Translates: cosmolike/cosmo3D.c#p_lin_cb (3ab49b0)

    k: wavenumber in (c/H0)^-1 units (k = k[h/Mpc]*coverH0); a: scale factor.
    Returns P_cb(k, a) in (c/H0)^3 units.
    """
    # k is in (c/H0)^-1 units; dividing by coverH0 = c/H0 in Mpc/h gives
    # h/Mpc, whose log10 is the table's k axis (C lines 735-738).
    log10k = math.log10(k / structs.cosmology.coverH0)
    z      = 1.0 / a - 1.0

    # brackets by direct index on lnPL's axes (see p_lin) (C lines 740-748).
    i = int((log10k - structs.cosmology.lnPL_log10k_min) * structs.cosmology.lnPL_log10k_inv_dx)
    if i < 0:                               i = 0
    if i > structs.cosmology.lnPL_nk - 2:   i = structs.cosmology.lnPL_nk - 2

    j = piecewise_index(z, structs.cosmology.lnPL_z_nseg,
                        structs.cosmology.lnPL_z_seg_start, structs.cosmology.lnPL_z_seg_len,
                        structs.cosmology.lnPL_z_seg_xmin,  structs.cosmology.lnPL_z_seg_inv_dx,
                        structs.cosmology.lnPL_nz)

    # interpolation fractions from lnPL's grid points (C lines 750-757).
    xi  = structs.cosmology.lnPL[i  , structs.cosmology.lnPL_nz]
    xi1 = structs.cosmology.lnPL[i+1, structs.cosmology.lnPL_nz]
    zj  = structs.cosmology.lnPL[structs.cosmology.lnPL_nk, j  ]
    zj1 = structs.cosmology.lnPL[structs.cosmology.lnPL_nk, j+1]

    dx = (log10k - xi) / (xi1 - xi)
    dy = (z      - zj) / (zj1 - zj)

    # bilinear ln P_cb on the [i, i+1] x [j, j+1] cell (C lines 759-763).
    out_lnP = (  (1-dx)*(1-dy) * structs.cosmology.lnPL_cb[i  , j  ]
               + (1-dx)*   dy  * structs.cosmology.lnPL_cb[i  , j+1]
               +    dx *(1-dy) * structs.cosmology.lnPL_cb[i+1, j  ]
               +    dx *   dy  * structs.cosmology.lnPL_cb[i+1, j+1])

    # (Mpc/h)^3 -> (c/H0)^3 units: divide by coverH0^3, with coverH0 =
    # c/H0 = 2997.92458 Mpc/h (C lines 765-767).
    return math.exp(out_lnP) / (structs.cosmology.coverH0 * structs.cosmology.coverH0 * structs.cosmology.coverH0)


# ---------------------------------------------------------------------------
# Omega_cb = Omega_m - Omega_nu, the density parameter of cold dark
# matter plus baryons, the matter that makes up halos. rho_crit Omega_cb
# is the rho/M factor of the mass function dn/dlnM (the callers in
# halo.c, halo_cluster.c and covariances/halo_cov.c), and the same
# density sets the Lagrangian radius of the cb variance (formed directly
# in sigma2_fields_build). Free-streaming neutrinos contribute to the
# background and to lensing, but not to the mass in these halos. The
# overdensity radius r_200m and the lensing weight M/rho_m keep total
# matter.
# ---------------------------------------------------------------------------
def omega_halo_field() -> float:
    """Omega_cb = Omega_m - Omega_nu, the density of the matter that forms halos.

    Translates: cosmolike/cosmo3D.c#omega_halo_field (3ab49b0)

    Returns Omega_m - Omega_nu.
    """
    # (C line 785.)
    return structs.cosmology.Omega_m - structs.cosmology.Omega_nu


# ----------------------------------------------------------------------------
# Power Spectrum (NON-LINEAR)
# ----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Non-linear matter power spectrum P_nl(k, a): the same bilinear ln P
# interpolation, unit conventions, edge-bracket extrapolation and
# direct-index lookups as p_lin (see p_lin), reading the
# cosmology.lnP table loaded by set_non_linear_power_spectrum. When
# bary.is_Pk_bary == 1 the result is multiplied by the hydro-sim
# suppression PkRatio_baryons(k, a).
#
# Cache invalidation:
# no static state. The cosmology.lnP table and its
# grid metadata are replaced by set_non_linear_power_spectrum, which
# also bumps cosmology.random.
# ---------------------------------------------------------------------------
def p_nonlin(k: float, a: float) -> float:
    """P_NL(k, a) in (c/H0)^3 from cosmology.lnP, as p_lin, times PkRatio_baryons when bary.is_Pk_bary is 1.

    Translates: cosmolike/cosmo3D.c#p_nonlin (3ab49b0)

    k: wavenumber in (c/H0)^-1 units (k = k[h/Mpc]*coverH0); a: scale factor.
    Returns P_nl(k, a) in (c/H0)^3 units, times the baryonic ratio when enabled.
    """
    coverH0 = structs.cosmology.coverH0
    # k is in (c/H0)^-1 units; dividing by coverH0 = c/H0 in Mpc/h gives
    # h/Mpc, whose log10 is the table's k axis (C lines 817-824).
    log10k = math.log10(k / coverH0)
    z      = 1.0 / a - 1.0

    # logk = cosmology.lnP[0:nk, cosmology.lnP_nz]
    # z    = cosmology.lnP[cosmology.lnP_nk, 0:nz]

    # -----------------------------------------------------------------
    # Direct-index lookup, as in p_lin: single uniform segment in
    # log10 k, piecewise-uniform z, with the same clamping (an
    # out-of-range query snaps to the nearest interior bracket). The
    # lnP_* metadata fields are set in set_non_linear_power_spectrum (C lines 826-839).
    # -----------------------------------------------------------------
    i = int((log10k - structs.cosmology.lnP_log10k_min) * structs.cosmology.lnP_log10k_inv_dx)
    if i < 0:                              i = 0
    if i > structs.cosmology.lnP_nk - 2:   i = structs.cosmology.lnP_nk - 2

    j = piecewise_index(z, structs.cosmology.lnP_z_nseg,
                        structs.cosmology.lnP_z_seg_start, structs.cosmology.lnP_z_seg_len,
                        structs.cosmology.lnP_z_seg_xmin,  structs.cosmology.lnP_z_seg_inv_dx,
                        structs.cosmology.lnP_nz)

    # Interpolation fractions (C lines 841-847).
    xi  = structs.cosmology.lnP[i  , structs.cosmology.lnP_nz]
    xi1 = structs.cosmology.lnP[i+1, structs.cosmology.lnP_nz]
    zj  = structs.cosmology.lnP[structs.cosmology.lnP_nk, j  ]
    zj1 = structs.cosmology.lnP[structs.cosmology.lnP_nk, j+1]

    dx = (log10k - xi) / (xi1 - xi)
    dy = (z      - zj) / (zj1 - zj)

    # Bilinear ln P, then the baryonic ratio (C lines 849-856).
    out_lnP = (  (1-dx)*(1-dy) * structs.cosmology.lnP[i  , j  ]
               + (1-dx)*   dy  * structs.cosmology.lnP[i  , j+1]
               +    dx *(1-dy) * structs.cosmology.lnP[i+1, j  ]
               +    dx *   dy  * structs.cosmology.lnP[i+1, j+1])

    ans = math.exp(out_lnP) / (coverH0 * coverH0 * coverH0)

    return ans * PkRatio_baryons(k, a) if (baryons.bary.is_Pk_bary == 1) else ans


# ----------------------------------------------------------------------
# P at one scale factor and many wavenumbers
# ----------------------------------------------------------------------

# ---------------------------------------------------------------------------
# P_lin at ONE scale factor and n wavenumbers: out[m] = p_lin(k[m], a).
#
# Why it exists: the Limber fills evaluate P on a (node, multipole) grid,
# and a node fixes a. p_lin recomputes the z half of its bilinear read
# (z = 1/a - 1, the z bracket j, the weight dy) at every call; here that
# half runs once per node and only the k half (log10 k, its bracket i,
# dx, the four table reads, exp) runs per wavenumber.
#
# Every out[m] is bitwise p_lin(k[m], a): the k half and the bilinear
# combination are p_lin's expressions verbatim, and the hoisted z half
# computes the same values from the same a.
# ---------------------------------------------------------------------------
@accel.njit
def _p_at_a_nb(table, nk, nz, j, dy, log10k_min, inv_dx, coverH0, k, n, out):
    """Numba kernel of the loops of p_lin_at_a and p_nonlin_at_a (without baryons), which are the same: the
    bilinear read of ln P in (log10 k, z) at the fixed z cell j, dy, for n wavenumbers, in the plain loop's
    operations and order.

    Parameters: table, the ln P table [nk+1][nz+1] (its last row the z nodes, last column the log10 k nodes);
        nk, nz; j, dy: the z cell and its fraction; log10k_min, inv_dx: the uniform log10 k grid; coverH0;
        k [n] in (c/H0)^-1; n; out [n], written.
    Returns: nothing.
    """
    for m in range(n):
        log10k = math.log10(k[m] / coverH0)
        i = int((log10k - log10k_min) * inv_dx)
        if i < 0:
            i = 0
        if i > nk - 2:
            i = nk - 2
        xi = table[i, nz]
        xi1 = table[i+1, nz]
        dx = (log10k - xi) / (xi1 - xi)
        out_lnP = ((1-dx)*(1-dy) * table[i, j]
                   + (1-dx)*dy * table[i, j+1]
                   + dx*(1-dy) * table[i+1, j]
                   + dx*dy * table[i+1, j+1])
        out[m] = math.exp(out_lnP) / (coverH0 * coverH0 * coverH0)


def p_lin_at_a(a: float, k: np.ndarray, n: int, out: np.ndarray) -> None:
    """out[m] = p_lin(k[m], a) for n wavenumbers at one scale factor; the z half of the read runs once.

    Translates: cosmolike/cosmo3D.c#p_lin_at_a (3ab49b0)

    a: scale factor; k: wavenumbers in (c/H0)^-1 units, length n; n: number of wavenumbers; out: output, length n.
    Returns nothing; P_lin(k[m], a) in (c/H0)^3 units into out[m].
    """
    # The z half, once (C lines 888-895).
    z = 1.0 / a - 1.0
    j = piecewise_index(z, structs.cosmology.lnPL_z_nseg,
                        structs.cosmology.lnPL_z_seg_start, structs.cosmology.lnPL_z_seg_len,
                        structs.cosmology.lnPL_z_seg_xmin,  structs.cosmology.lnPL_z_seg_inv_dx,
                        structs.cosmology.lnPL_nz)
    zj  = structs.cosmology.lnPL[structs.cosmology.lnPL_nk, j  ]
    zj1 = structs.cosmology.lnPL[structs.cosmology.lnPL_nk, j+1]
    dy = (z      - zj) / (zj1 - zj)

    if accel.USE_NUMBA:  # the Numba kernel of the loop below (accel.py)
        _p_at_a_nb(structs.cosmology.lnPL, structs.cosmology.lnPL_nk, structs.cosmology.lnPL_nz, j, dy,
                   structs.cosmology.lnPL_log10k_min, structs.cosmology.lnPL_log10k_inv_dx,
                   structs.cosmology.coverH0, k, n, out)
        return

    # The k half, per wavenumber (C lines 896-909).
    for m in range(n):
        log10k = math.log10(k[m] / structs.cosmology.coverH0)
        i = int((log10k - structs.cosmology.lnPL_log10k_min) * structs.cosmology.lnPL_log10k_inv_dx)
        if i < 0:                               i = 0
        if i > structs.cosmology.lnPL_nk - 2:   i = structs.cosmology.lnPL_nk - 2
        xi  = structs.cosmology.lnPL[i  , structs.cosmology.lnPL_nz]
        xi1 = structs.cosmology.lnPL[i+1, structs.cosmology.lnPL_nz]
        dx = (log10k - xi) / (xi1 - xi)
        out_lnP = (  (1-dx)*(1-dy) * structs.cosmology.lnPL[i  , j  ]
                   + (1-dx)*   dy  * structs.cosmology.lnPL[i  , j+1]
                   +    dx *(1-dy) * structs.cosmology.lnPL[i+1, j  ]
                   +    dx *   dy  * structs.cosmology.lnPL[i+1, j+1])
        out[m] = math.exp(out_lnP) / (structs.cosmology.coverH0 * structs.cosmology.coverH0
                                      * structs.cosmology.coverH0)


# ---------------------------------------------------------------------------
# P_nl at ONE scale factor and n wavenumbers: out[m] = p_nonlin(k[m], a).
# The z half of the bilinear read runs once, the k half per wavenumber,
# with p_nonlin's expressions verbatim: every out[m] is bitwise
# p_nonlin(k[m], a) (see p_lin_at_a for the reasoning).
# ---------------------------------------------------------------------------
def p_nonlin_at_a(a: float, k: np.ndarray, n: int, out: np.ndarray) -> None:
    """out[m] = p_nonlin(k[m], a) for n wavenumbers at one scale factor; the z half of the read runs once.

    Translates: cosmolike/cosmo3D.c#p_nonlin_at_a (3ab49b0)

    a: scale factor; k: wavenumbers in (c/H0)^-1 units, length n; n: number of wavenumbers; out: output, length n.
    Returns nothing; P_nl(k[m], a) in (c/H0)^3 units (times the baryonic ratio when enabled) into out[m].
    """
    # The z half, once (C lines 930-938).
    coverH0 = structs.cosmology.coverH0
    z      = 1.0 / a - 1.0
    j = piecewise_index(z, structs.cosmology.lnP_z_nseg,
                        structs.cosmology.lnP_z_seg_start, structs.cosmology.lnP_z_seg_len,
                        structs.cosmology.lnP_z_seg_xmin,  structs.cosmology.lnP_z_seg_inv_dx,
                        structs.cosmology.lnP_nz)
    zj  = structs.cosmology.lnP[structs.cosmology.lnP_nk, j  ]
    zj1 = structs.cosmology.lnP[structs.cosmology.lnP_nk, j+1]
    dy = (z      - zj) / (zj1 - zj)

    if accel.USE_NUMBA and baryons.bary.is_Pk_bary != 1:  # the Numba kernel of the loop below (accel.py)
        _p_at_a_nb(structs.cosmology.lnP, structs.cosmology.lnP_nk, structs.cosmology.lnP_nz, j, dy,
                   structs.cosmology.lnP_log10k_min, structs.cosmology.lnP_log10k_inv_dx, coverH0, k, n, out)
        return

    # The k half, per wavenumber (C lines 939-953).
    for m in range(n):
        log10k = math.log10(k[m] / coverH0)
        i = int((log10k - structs.cosmology.lnP_log10k_min) * structs.cosmology.lnP_log10k_inv_dx)
        if i < 0:                              i = 0
        if i > structs.cosmology.lnP_nk - 2:   i = structs.cosmology.lnP_nk - 2
        xi  = structs.cosmology.lnP[i  , structs.cosmology.lnP_nz]
        xi1 = structs.cosmology.lnP[i+1, structs.cosmology.lnP_nz]
        dx = (log10k - xi) / (xi1 - xi)
        out_lnP = (  (1-dx)*(1-dy) * structs.cosmology.lnP[i  , j  ]
                   + (1-dx)*   dy  * structs.cosmology.lnP[i  , j+1]
                   +    dx *(1-dy) * structs.cosmology.lnP[i+1, j  ]
                   +    dx *   dy  * structs.cosmology.lnP[i+1, j+1])
        ans = math.exp(out_lnP) / (coverH0 * coverH0 * coverH0)
        out[m] = ans * PkRatio_baryons(k[m], a) if (baryons.bary.is_Pk_bary == 1) else ans


# ---------------------------------------------------------------------------
# The dispatch of Pdelta, shared with Pdelta_at_a so the two can never
# disagree. pdelta_type is the run-mode latch: -1 selects p_nonlin, 3
# selects p_lin.
#
# The only write of the static is pdelta_type = 3 below. It happens in
# the first call of Pdelta or Pdelta_at_a that finds pdeltaparams.runmode
# equal to "linear". While the run mode is anything else, no call writes
# it: each call compares the string again and returns -1. The latch never
# returns to -1, so a later change of the run mode away from "linear"
# (init_cosmo_runmode(false) or initial_setup, generic_interface.cpp) is
# not seen in this process.
#
# That first "linear" call could run inside an OpenMP loop, where
# several threads writing the static would race. Every threaded consumer
# therefore calls Pdelta once serially before its parallel region (the
# warm-up calls in cosmo2D.c, cosmo2D_cluster.c and
# covariances/spectra_cov.c, and halo_warmup in halo.c); the workers
# then only read the latch.
# ---------------------------------------------------------------------------
# The run-mode latch, a file-level static (C line 976).
@accel.njit_inline
def _p_zcell_nb(a, args):
    """The z half of p_lin_at_a's and p_nonlin_at_a's read (the z cell j and its fraction dy at scale factor a), for
    the Numba kernels (accel.py), in their operations. Parameters: a; args, the tuple of p_at_a_args. Returns:
    (j, dy)."""
    table, nk, nz, log10k_min, inv_dx, coverH0, nseg, seg_start, seg_xmin, seg_inv_dx = args
    z = 1.0 / a - 1.0
    j = _piecewise_index_nb(z, nseg, seg_start, seg_xmin, seg_inv_dx, nz)
    zj = table[nk, j]
    zj1 = table[nk, j+1]
    dy = (z - zj) / (zj1 - zj)
    return j, dy


@accel.njit_inline
def _p_read_nb(k, j, dy, args):
    """One element of _p_at_a_nb's loop (the bilinear read of ln P at wavenumber k in the z cell j, dy), for the Numba
    kernels, in its operations. Parameters: k; j, dy: from _p_zcell_nb; args, the tuple of p_at_a_args. Returns:
    P(k, a) in (c/H0)^3 units."""
    table, nk, nz, log10k_min, inv_dx, coverH0, nseg, seg_start, seg_xmin, seg_inv_dx = args
    log10k = math.log10(k / coverH0)
    i = int((log10k - log10k_min) * inv_dx)
    if i < 0:
        i = 0
    if i > nk - 2:
        i = nk - 2
    xi = table[i, nz]
    xi1 = table[i+1, nz]
    dx = (log10k - xi) / (xi1 - xi)
    out_lnP = ((1-dx)*(1-dy) * table[i, j]
               + (1-dx)*dy * table[i, j+1]
               + dx*(1-dy) * table[i+1, j]
               + dx*dy * table[i+1, j+1])
    return math.exp(out_lnP) / (coverH0 * coverH0 * coverH0)


def p_at_a_args(linear: bool) -> tuple | None:
    """Not in the C: the arguments of _p_zcell_nb and _p_read_nb (the tuple args) for p_lin_at_a (linear) or
    p_nonlin_at_a, from the current cosmology; None for p_nonlin_at_a with the baryonic ratio on, which has no
    twin."""
    c = structs.cosmology
    if linear:
        return (c.lnPL, int(c.lnPL_nk), int(c.lnPL_nz), c.lnPL_log10k_min, c.lnPL_log10k_inv_dx, c.coverH0,
                c.lnPL_z_nseg, c.lnPL_z_seg_start, c.lnPL_z_seg_xmin, c.lnPL_z_seg_inv_dx)
    if baryons.bary.is_Pk_bary == 1:
        return None
    return (c.lnP, int(c.lnP_nk), int(c.lnP_nz), c.lnP_log10k_min, c.lnP_log10k_inv_dx, c.coverH0,
            c.lnP_z_nseg, c.lnP_z_seg_start, c.lnP_z_seg_xmin, c.lnP_z_seg_inv_dx)


pdelta_type = -1


def pdelta_dispatch() -> int:
    """The run-mode latch shared by Pdelta and Pdelta_at_a: 3 (linear) once the run mode has read "linear", else -1.

    Translates: cosmolike/cosmo3D.c#pdelta_dispatch (3ab49b0)

    Returns 3 (p_lin) or -1 (p_nonlin).
    """
    global pdelta_type

    # Suspected bug (see the page): once set to 3 the latch never returns to -1, so a later change of
    # pdeltaparams.runmode away from "linear" is ignored for the rest of the process (C lines 980-987).
    if pdelta_type == -1:
        if structs.pdeltaparams.runmode == "linear":  # strcmp(pdeltaparams.runmode,"linear") == 0
            pdelta_type = 3
    return pdelta_type


# ---------------------------------------------------------------------------
# Matter power spectrum dispatch: p_lin when pdeltaparams.runmode is
# "linear", p_nonlin otherwise. The linear choice is latched in a static
# (pdelta_dispatch, shared with Pdelta_at_a) the first time the run mode
# reads "linear" and reused for the rest of the process, so the run mode
# must be set before the first evaluation.
#
# Cache invalidation:
# none. The static latch never rebuilds; only
# the tables read by p_lin/p_nonlin refresh (see those headers).
# ---------------------------------------------------------------------------
def Pdelta(io_kNL: float, io_a: float) -> float:
    """The matter power spectrum of the whole code: p_lin in a linear run, p_nonlin otherwise.

    Translates: cosmolike/cosmo3D.c#Pdelta (3ab49b0)

    io_kNL: wavenumber in (c/H0)^-1 units (k = k[h/Mpc]*coverH0); io_a: scale factor.
    Returns P(io_kNL, io_a) in (c/H0)^3 units from the selected branch.
    """
    out_PK = 0.0  # double out_PK; (set in every branch below)
    P_type = pdelta_dispatch()
    # P_type encoding: 3 = linear (latched above when runmode is
    # "linear"); every other value - including the -1 "unset" latch -
    # falls through to p_nonlin (C lines 1010-1024).
    if P_type == 3:
        out_PK = p_lin(io_kNL, io_a)
    else:
        out_PK = p_nonlin(io_kNL, io_a)
    return out_PK


# ---------------------------------------------------------------------------
# Pdelta at ONE scale factor and n wavenumbers: out[m] = Pdelta(k[m], a),
# bitwise (Pdelta's dispatch, then p_lin_at_a or p_nonlin_at_a). The
# Limber fills call it once per quadrature node with the node's Limber
# wavenumbers k = (l + 1/2)/f_K of every multipole.
# ---------------------------------------------------------------------------
def Pdelta_at_a(a: float, k: np.ndarray, n: int, out: np.ndarray) -> None:
    """out[m] = Pdelta(k[m], a) for n wavenumbers at one scale factor (Pdelta's dispatch, then the _at_a reader).

    Translates: cosmolike/cosmo3D.c#Pdelta_at_a (3ab49b0)

    a: scale factor; k: wavenumbers in (c/H0)^-1 units, length n; n: number of wavenumbers; out: output, length n.
    Returns nothing; P(k[m], a) in (c/H0)^3 units into out[m].
    """
    # The dispatch (C lines 1044-1052).
    if pdelta_dispatch() == 3:
        p_lin_at_a(a, k, n, out)
    else:
        p_nonlin_at_a(a, k, n, out)


# ----------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Comoving angular diameter distance f_K(chi). Bartelmann & Schneider
# 2001 (BS01) eqs 2.4, 2.30: f_K is a trigonometric, linear, or
# hyperbolic function of chi, depending on the curvature of the
# Universe.
#
# With K = Omega_m + Omega_v - 1 in (H0/c)^2 units (so the K_h =
# sqrt(|K|) of the code below is in H0/c units) and chi in c/H0
# units:
#
#   K >  1e-6:  f_K = sin(sqrt(K)*chi)/sqrt(K)
#   K < -1e-6:  f_K = sinh(sqrt(-K)*chi)/sqrt(-K)
#   else:       f_K = chi                          (flat)
#
# The 1e-6 threshold: at K = 0 the closed forms are 0/0, and their
# K -> 0 limit is chi. Treating |K| <= 1e-6 as flat drops the leading
# curvature term -K*chi^3/6, a fractional error |K|*chi^2/6 of at
# most a few times 1e-6 over the tabulated chi range.
# ---------------------------------------------------------------------------
def f_K(chi: float) -> float:
    """The comoving angular diameter distance f_K(chi), flat for |K| <= 1e-6.

    Translates: cosmolike/cosmo3D.c#f_K (3ab49b0)

    chi: comoving distance in c/H0 units.
    Returns f_K(chi) in c/H0 units.
    """
    # Question (see the page, question 1): set_cosmological_parameters sets Omega_v = 1 - Omega_m, so K = 0 always and
    # only the flat branch runs (C lines 1087-1101).
    K = (structs.cosmology.Omega_m + structs.cosmology.Omega_v - 1.)
    if K > 1e-6:
        # closed
        K_h = math.sqrt(K)  # K in units H0/c see BS eq. 2.30
        f = 1. / K_h * math.sin(K_h * chi)
    elif K < -1e-6:
        # open
        K_h = math.sqrt(-K)
        f = 1. / K_h * math.sinh(K_h * chi)
    else:
        # flat
        f = chi
    return f


# ------------------------------------------------------------------------
# Baryons
# ------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Baryonic feedback ratio P(k)_bary/P(k)_DMO from hydro sims.
#
# Returns 1 when bary.is_Pk_bary == 0. Otherwise evaluates the GSL
# bilinear interpolator bary.interp2d of log10(P_bary/P_DMO) on the
# (log10 k, a) grid (bary.logk_bins, bary.a_bins; k in h/Mpc, so the
# input is converted with k_NL/coverH0), extending the edge cell's
# bilinear form outside the grid, and returns 10^result. Aborts on GSL
# error.
#
# Cache invalidation:
# no static state; the bary tables are maintained by
# the baryons module (baryons.c).
# ---------------------------------------------------------------------------
def PkRatio_baryons(k_NL: float, a: float) -> float:
    """P_bary/P_DMO at (k, a) by GSL's bilinear interpolation of log10 of the ratio; 1 when baryons are off.

    Translates: cosmolike/cosmo3D.c#PkRatio_baryons (3ab49b0)

    k_NL: wavenumber in (c/H0)^-1 units (k = k[h/Mpc]*coverH0); a: scale factor.
    Returns P_bary/P_DMO at (k_NL, a), or 1 when baryonic feedback is off.
    """
    # (C lines 1133-1148.)
    if baryons.bary.is_Pk_bary == 0:
        return 1.
    else:
        kintern = k_NL/structs.cosmology.coverH0
        result = 0.0  # double result; (written by GSL)
        status, result = gsl.gsl_interp2d_eval_extrap_e(baryons.bary.interp2d, baryons.bary.logk_bins,
                                                        baryons.bary.a_bins, baryons.bary.log_PkR,
                                                        math.log10(kintern), a, None, None, result)
        if status:
            log.log_fatal(gsl.gsl_strerror(status))
            raise SystemExit(1)
        return math.pow(10.0, result)


# ------------------------------------------------------------------------
# MODIFIED GRAVITY
# ------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Modified-gravity Sigma(a) hook (lensing-amplitude modification). This
# implementation is GR-only: it returns 0 for every a.
# ---------------------------------------------------------------------------
def MG_Sigma(a: float) -> float:
    """The modified-gravity lensing hook Sigma(a); returns 0 (GR only; no caller).

    Translates: cosmolike/cosmo3D.c#MG_Sigma (3ab49b0)

    a: scale factor (unused).
    Returns 0.0.
    """
    # (C line 1168.)
    return 0.0


# ---------------------------------------------------------------------------
# ============================================================================
# [SECTION] MASS VARIANCE OF TOTAL MATTER AND COLD MATTER
# ============================================================================
#
# PHYSICAL DERIVATION & LOGIC FLOW
#
# 1. Associate a smoothing radius with the halo mass.
#
#    Imagine spreading the halo's mass uniformly at the mean cosmic
#    density of the chosen field. The radius of that sphere is R:
#
#      M = (4 pi/3) rho_field R^3,
#      R = [3 M / (4 pi rho_field)]^(1/3).
#
#    Total matter uses rho_field = rho_crit Omega_m. Cold dark matter
#    plus baryons (cb) uses rho_field = rho_crit (Omega_m - Omega_nu).
#    R is a Lagrangian smoothing radius, not the smaller radius r_200m
#    of the collapsed halo used in its NFW profile.
#
# 2. Smooth the linear density field and calculate its variance.
#
#    A uniform sphere in real space has the Fourier-space window
#
#      W(x) = 3 (sin x - x cos x) / x^3,       x = k R.
#
#    Squaring the smoothed density and averaging gives
#
#      sigma^2(R,a) = integral dlnk Delta^2(k,a) W(kR)^2,
#      Delta^2(k,a) = k^3 P(k,a) / (2 pi^2).
#
#    Delta^2 is the variance per logarithmic interval in wavenumber.
#    For cb we integrate P_cb at this a, rather than growing a z=0
#    variance with a single growth factor. Massive neutrinos make the
#    growth depend on k, hence on the mass scale being smoothed.
#
# 3. Replace a separate integral at every R by a Fourier transform.
#
#    Put u = ln k. Divide Delta^2 by a smooth power law k^b before
#    taking its Fourier transform:
#
#      g(u,a) = exp(-b u) Delta^2(exp(u),a).
#
#    This division reduces the difference between the two ends of the
#    finite input interval. The number b is called the FFTLog bias;
#    it is a numerical choice, unrelated to the physical halo bias.
#    The power k^b is restored analytically below.
#
#    On an evenly spaced u grid the FFT writes g as a sum of modes
#    exp(i eta u). Restoring k^b turns each mode into k^s, where
#
#      s = b + i eta.
#
#    The variance integral of this one mode can be done analytically.
#    Substituting x = kR gives dlnk = dx/x and k^s = x^s R^(-s):
#
#      integral dlnk k^s W(kR)^2
#        = R^(-s) integral_0^infinity dx x^(s-1) W(x)^2
#        = R^(-s) Mellin(s).
#
#    The last integral defines the Mellin transform of W^2. Its closed
#    form is a ratio of Gamma functions (valid for 0 < Re(s) < 4):
#
#                      (9 pi/2) Gamma(4-s) Gamma(s/2)
#      Mellin(s) = ------------------------------------------------- .
#                  2^(4-s) Gamma((5-s)/2)^2 Gamma(4-s/2)
#
#    Thus we need not integrate each oscillatory mode numerically.
#    Multiply each FFT coefficient by Mellin(s), then sum the modes
#    at every lnR with an inverse FFT. The factor R^(-b) restores the
#    real power removed before the forward transform.
#
# 4. Obtain the mass slope from the same Fourier coefficients.
#
#    The only R dependence of a mode is R^(-s). Therefore
#
#      d[R^(-s)]/dlnR = -s R^(-s).
#
#    A second inverse FFT, with Mellin(s) replaced by -s Mellin(s),
#    gives d sigma^2/dlnR. No finite difference in mass is required.
#    Since M is proportional to R^3 and sigma is sqrt(sigma^2),
#
#      dln sigma/dlnM = (1 / (6 sigma^2)) d sigma^2/dlnR.
#
# 5. Store the result on the grids used by the halo integrals.
#
#    FFTLog returns values uniformly spaced in lnR. A cubic spline
#    evaluates them at the desired lnM nodes. Repeat this calculation
#    for each scale factor and each field. The public readers then
#    interpolate these tables in lnM and a.
#
# Units throughout this calculation:
#   k: h/Mpc; R: Mpc/h; M: M_sun/h; P: (Mpc/h)^3.
#   The variance and its logarithmic slope are dimensionless.
#
# The work arrays below live between calls. Arrays of the same shape
# share one allocation, with a documented extra index for their role.
# All rows use the aligned allocators in basics.c, including the FFTW
# complex rows. Each thread writes only its own work rows.
# ---------------------------------------------------------------------------
class sigma_fields_struct:
    """The file-level cache of sigma2_fields_build (an anonymous static struct in the C): grids, the variance and
    mass-slope tables, work arrays, Mellin factors, kernels, and FFTW plans.

    Translates: cosmolike/cosmo3D.c#sigma_fields_ (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields, zero as the C's "= {0}" gives (C lines 1277-1317).
        self.cosmology_tag: int = 0  # uint64_t; cosmology generation represented by the tables
        self.ntable_tag: int = 0     # uint64_t; numerical-settings generation used for the grids

        self.nfft: int = 0           # transform length, including appended zeros
        self.ninput: int = 0         # k nodes containing the continued power spectrum
        self.nradial: int = 0        # radius nodes used by the spline, including end margins
        self.nthreads: int = 0       # number of threads with allocated work buffers
        self.nmass: int = 0          # mass nodes in each output row
        self.na: int = 0             # scale-factor nodes in each output table
        self.nk: int = 0             # k nodes in the supplied power-spectrum table

        self.lnk0: float = 0.0       # natural logarithm of the first supplied k in h/Mpc
        self.dlnk: float = 0.0       # spacing in lnk, also the FFT output spacing in lnR
        self.lnm0: float = 0.0       # natural logarithm of the minimum halo mass in M_sun/h
        self.lnm1: float = 0.0       # natural logarithm of the maximum halo mass in M_sun/h
        self.dlnm: float = 0.0       # spacing between output mass nodes in lnM
        self.amin: float = 0.0       # smallest tabulated scale factor
        self.da: float = 0.0         # spacing between scale-factor nodes

        # [quantity][field][a][mass]: quantity 0 = ln(sigma^2/a^2),
        # quantity 1 = dln sigma/dlnM; field 0 = matter, field 1 = cb.
        self.table: np.ndarray | None = None        # double****; cached variance and mass slope for both fields

        # [thread][role][FFT node]: role 0 = input g, role 1 = variance,
        # role 2 = its lnR derivative (before normalization and splining).
        self.fft_real: np.ndarray | None = None     # double***; each thread's real input and two inverse-FFT outputs

        # [thread][role][radial node]: role 0 = cubic coefficients,
        # role 1 = temporary values for the tridiagonal spline solve.
        self.spline_work: np.ndarray | None = None  # double***; each thread's coefficients and spline-solve workspace

        # [2*thread+role][frequency]: role 0 = forward FFT of g,
        # role 1 = forward coefficients multiplied by the integration kernel.
        self.fft_complex: np.ndarray | None = None  # fftw_complex**; each thread's forward FFT and kernel product

        self.mellin: np.ndarray | None = None       # double**; [amplitude/phase][frequency], grid-only kernel
        self.kernel: np.ndarray | None = None       # fftw_complex**; [2*field+derivative][frequency], shifted kernel
        self.plan_forward = None                    # fftw_plan; cached instructions for the real-to-complex FFT
        self.plan_inverse = None                    # fftw_plan; cached instructions for the complex-to-real FFT


# The cache, a file-level static (C line 1317).
sigma_fields_ = sigma_fields_struct()


# ---------------------------------------------------------------------------
# Choose an even transform length that FFTW can factor efficiently.
#
# A direct discrete Fourier transform of N samples evaluates N sums,
# each containing N terms: its work grows as N^2. An FFT reduces that
# work by splitting the transform into smaller transforms and combining
# their results. If N = r*m, one such step splits the problem into r
# transforms of length m. The number r is the radix of that step.
#
# Small radices mean each combination step handles only a few values.
# FFTW has efficient routines for these short transforms, particularly
# lengths 2, 3, 5 and 7. When N is a product of those factors, FFTW can
# repeatedly split it into these small pieces. For example, 1024 = 2^10
# permits repeated radix-2 splits. A large prime length cannot be split
# this way and needs a different, potentially more expensive algorithm.
# FFTW supports such lengths too; they are not invalid.
#
# We therefore append zeros until the length has only the chosen prime
# factors, as in the non-Limber calculation. We also require an even N
# so our real-FFT indexing has a Nyquist coefficient at N/2. The even
# requirement is this implementation's convention, not an FFTW limit.
#
# Algorithm:
#   Start at the first even integer >= length. Divide out every factor
#   of 2, then 3, 5 and 7. A remainder of 1 means all prime factors were
#   in that list. Otherwise test the next even integer.
# ---------------------------------------------------------------------------
def sigma2_fft_size(length: int) -> int:
    """The smallest even length >= length whose prime factors are only 2, 3, 5, and 7.

    Translates: cosmolike/cosmo3D.c#sigma2_fft_size (3ab49b0)

    length: minimum transform length (number of physical input samples; must be at least two).
    Returns the smallest qualifying even length >= length. The caller fills the added entries with zeros after
    continuing the physical spectrum across the chosen k range; the helper changes no sampling interval.
    """
    # At least two samples (C lines 1359-1362).
    if length < 2:
        log.log_fatal("sigma2_fft_size: at least two input samples are required")
        raise SystemExit(1)

    # Start even (C lines 1364-1366).
    if length % 2 != 0:
        length += 1
    # Try successive even lengths without changing the spacing in lnk (C lines 1367-1380).
    while True:  # for (;;)
        remaining = length
        primes = (2, 3, 5, 7)  # const int primes[4]
        for prime in range(4):
            while remaining % primes[prime] == 0:
                remaining //= primes[prime]
        if remaining == 1:
            return length
        length += 2


# ---------------------------------------------------------------------------
# Natural cubic spline on the evenly spaced lnR grid.
#
# Why a spline is needed:
#   the inverse FFT gives sigma^2 at its own radii, while halo integrals
#   ask for values at a different set of mass nodes. We interpolate
#   ln(sigma^2/a^2) and dln sigma/dlnM, which vary smoothly with lnR.
#
# Write the polynomial in interval j as
#
#   S(x_j + t) = y_j + B_j t + C_j t^2 + E_j t^3,    0 <= t <= h,
#
# where x = lnR, h is the grid spacing, and y_j is the supplied value.
# Matching S and its first two derivatives at neighboring nodes gives
#
#   C_(j-1) + 4 C_j + C_(j+1) = 3 (y_(j-1) - 2 y_j + y_(j+1)) / h^2.
#
# This linear system has only three nonzero diagonals. The first loop
# eliminates the lower diagonal; the second substitutes backward to
# obtain every C_j. The caller then constructs
#
#   B_j = (y_(j+1)-y_j)/h - h (C_(j+1)+2 C_j)/3,
#   E_j = (C_(j+1)-C_j)/(3 h).
#
# The natural boundary condition sets C=0 at both ends (S''=0).
# The physical variance need not have zero curvature there, so the
# caller supplies extra radius nodes beyond both ends of the requested
# mass range. This moves that artificial boundary away from all queried
# masses; its effect decays rapidly through the tridiagonal equations.
# ---------------------------------------------------------------------------
def sigma2_spline_coeffs(values: np.ndarray, count: int, spacing: float, coeff: np.ndarray,
                         scratch: np.ndarray) -> None:
    """The natural cubic spline's C_j = S''(x_j)/2 on a uniform grid, by forward elimination and back substitution.

    Translates: cosmolike/cosmo3D.c#sigma2_spline_coeffs (3ab49b0)

    values: y_j on the uniform lnR grid, including extra end nodes (function on a uniform grid); count: number of
    radial nodes; spacing: h = delta lnR; coeff: output C_j = S''(x_j)/2 (half the second derivative), length count;
    scratch: temporary reciprocal diagonal entries (elimination multipliers), length count.
    Returns nothing; fills coeff and overwrites scratch. Both arrays are supplied by the caller, so this function
    allocates no memory. Parallel callers must provide a separate pair for each thread.
    """
    rhs_scale = 3.0/(spacing*spacing)

    # Left natural boundary and forward elimination of the lower diagonal (C lines 1436-1444).
    coeff[0] = 0.0
    scratch[0] = 0.0
    for node in range(1, count-1):
        rhs = rhs_scale*(values[node-1] - 2.0*values[node]
                         + values[node+1])
        scratch[node] = 1.0/(4.0 - scratch[node-1])
        coeff[node] = (rhs - coeff[node-1])*scratch[node]

    # Right natural boundary, then solve for the remaining coefficients (C lines 1446-1451).
    coeff[count-1] = 0.0

    for node in range(count-2, 0, -1):
        coeff[node] -= scratch[node]*coeff[node+1]


# ---------------------------------------------------------------------------
# Build both fields' variance and mass-slope tables at all scale factors.
#
# The derivation above explains the integral; this function implements
# it in three stages:
#
#   1. Set the grids and allocate work arrays. Cache two FFTW plans and
#      the Mellin transform of W^2. These depend on grid geometry, not
#      on the amplitudes of the power spectra.
#
#   2. Map mass to radius for this cosmology. The two mean densities
#      give different radius origins. Shift the cached Mellin kernel
#      to each origin and form the derivative kernel once per field.
#
#   3. For each (field, a) row, read P(k,a), take one forward FFT and
#      two inverse FFTs, then interpolate from lnR to the mass grid.
#
# Input range and padding are different operations:
#   The supplied spectrum is continued to lower and higher k with its
#   edge power laws, just as p_lin does. This retains high-k power that
#   contributes to small halos. Only after that physical continuation
#   do we append zeros, if necessary, to reach a transform length that
#   FFTW can factor efficiently. The two operations must not be swapped.
#
# Threading and plan reuse follow cfftlog_ells_p1/p2 in cosmo2D.c:
#   FFTW planning is done here, outside OpenMP, only when the workspace
#   is rebuilt. Cosmology changes reuse those plans. Parallel workers
#   execute a shared plan on their own arrays through FFTW's new-array
#   interface. Each worker completes an entire (field, a) row, so no
#   sum or temporary array is shared between workers.
#
# Cache invalidation:
#   geometry/workspace: Ntable.random, k grid, mass/a limits, threads
#   table values:      cosmology.random, or any geometry rebuild
#   Mellin factors:    only a geometry rebuild; shared by both fields
#
# Call once outside any consumer's OpenMP loop to build the lazy cache.
# Subsequent reads of the unchanged cache return immediately.
# ---------------------------------------------------------------------------
def sigma2_fields_build() -> None:
    """Builds ln(sigma^2/a^2) and dln sigma/dlnM for both fields (matter, and cb when lnPL_cb exists) at every scale
    factor, by FFTLog, unless the cache already holds them.

    Translates: cosmolike/cosmo3D.c#sigma2_fields_build (3ab49b0)

    Parameters: none. Reads cosmology.lnPL and lnPL_cb, the mean densities, limits, and Ntable. The spectrum axes are
    lnPL[i][nz] = log10 k_i and lnPL[nk][j] = z_j; lnPL[i][j] contains ln P(k_i,z_j).
    Returns nothing; fills sigma_fields_.table. If P_cb is absent, only the total-matter table is filled; a cb request
    is rejected by the reader.
    """
    # Fast path: return when the tables hold this cosmology, these
    # numerical settings and this thread count. The k grid changes only
    # together with cosmology.random, and limits are fixed at start-up
    # (structs.c), so neither needs a test here; block 1b compares them
    # before it reuses the workspace.
    #
    # The thread test assumes a single-valued OMP_NUM_THREADS, such as "8".
    # omp_get_max_threads() then returns the same count inside a consumer's
    # parallel region as in the serial warm-up, so every worker returns
    # here and writes nothing. A list value such as "8,1" gives each nested
    # level its own count: inside a parallel region omp_get_max_threads()
    # returns 1, the test fails, and every worker would rebuild the shared
    # tables, work arrays and FFTW plans at the same time (C lines 1505-1523).
    if (sigma_fields_.table is not None
            and not basics.fdiff2(sigma_fields_.cosmology_tag, structs.cosmology.random)
            and not basics.fdiff2(sigma_fields_.ntable_tag, structs.Ntable.random)
            and sigma_fields_.nthreads == omp.omp_get_max_threads()):
        return

    # --- 1a. CHOOSE THE INPUT k GRID AND OUTPUT MASS/a GRIDS ---

    # FFTLog divides Delta^2 by k^bias before transforming, then restores
    # that power analytically. The weighting must balance two errors:
    # a large bias amplifies roundoff through R^-bias at tiny radii,
    # whereas a small bias leaves more power in periodic FFT images.
    # Bias 0.8 agrees with a doubled FFT interval at both ends of this
    # mass range. This changes numerical weighting, not P(k) or the window (C lines 1527-1541).
    bias = 0.8        # power divided out before the FFT
    kmin = 1.e-7      # h/Mpc: low-k continuation
    kmax = 1.e25      # h/Mpc: log-log continuation for tiny M
    padding = 16      # radial spline boundary margin
    nk = structs.cosmology.lnPL_nk
    nz = structs.cosmology.lnPL_nz
    threads = omp.omp_get_max_threads()

    # A linear power table is required (C lines 1543-1547).
    if structs.cosmology.lnPL is None or nk < 2 or nz < 2:
        log.log_fatal("sigma2_field needs a linear power table with at least two "
                      "k and z nodes; call set_linear_power_spectrum first")
        raise SystemExit(1)

    # The likelihood supplies uniform log10 k nodes. Convert the origin
    # and spacing to natural logarithms, the coordinate used by FFTLog (C lines 1549-1558).
    lnk0 = math.log(10.0)*structs.cosmology.lnPL[0, nz]
    dlnk = math.log(10.0)*(structs.cosmology.lnPL[nk-1, nz]
                           - structs.cosmology.lnPL[0, nz])/(nk-1)

    if not (dlnk > 0.0):
        log.log_fatal("sigma2_field: the input k grid must be increasing")
        raise SystemExit(1)

    # Continue on the same grid until both integration bounds are covered.
    # first/last are integer offsets relative to the first supplied k node;
    # first may be negative when the continuation reaches lower k (C lines 1560-1566).
    first = int(math.floor((math.log(kmin)-lnk0)/dlnk))
    last  = int(math.ceil((math.log(kmax)-lnk0)/dlnk))
    ninput = last-first+1
    nfft = sigma2_fft_size(ninput)

    # The conjugate FFT grid has spacing delta lnR = delta lnk.
    # Since lnM = 3 lnR + constant, the required radius interval spans
    # one third of the mass interval in logarithmic coordinates.
    # Extra radius nodes on each side protect the cubic spline from its
    # artificial zero-curvature boundary condition.
    # Append low-mass nodes at the existing lnM spacing. Stretching the
    # same number of nodes over the wider interval would coarsen all HOD
    # lookups. Anchoring at the upper mass keeps the original nodes (C lines 1568-1590).
    dlnm = (math.log(structs.limits.halo_m[structs.RANGE_MAX]
                     /structs.limits.halo_m[structs.RANGE_MIN])
            /(structs.Ntable.N_M[structs.NODES_DENSE]-1))
    extra = int(math.ceil(math.log(structs.limits.halo_m[structs.RANGE_MIN]
                                   /structs.limits.halo_sigma_min)/dlnm))
    nmass = int(structs.Ntable.N_M[structs.NODES_DENSE])+extra
    na = structs.Ntable.N_a
    lnm0 = math.log(structs.limits.halo_m[structs.RANGE_MIN])-extra*dlnm
    lnm1 = math.log(structs.limits.halo_m[structs.RANGE_MAX])
    nradial = int(math.ceil((lnm1-lnm0)/(3.0*dlnk)))+2*padding+1
    if nradial > nfft or nmass < 2 or na < 2:
        log.log_fatal("sigma2_field: incompatible FFT/mass/a grid; use finer "
                      "logarithmic k sampling and at least two mass and a nodes")
        raise SystemExit(1)

    # --- 1b. REUSE THE WORKSPACE, OR REBUILD IT IF ITS SHAPE CHANGED --- (C lines 1594-1648)

    if (sigma_fields_.table is None
            or basics.fdiff2(sigma_fields_.ntable_tag, structs.Ntable.random)
            or sigma_fields_.nk != nk
            or sigma_fields_.lnk0 != lnk0
            or sigma_fields_.dlnk != dlnk
            or sigma_fields_.nthreads != threads
            or sigma_fields_.lnm0 != lnm0
            or sigma_fields_.lnm1 != lnm1
            or sigma_fields_.amin != structs.limits.a_min):
        # Each multidimensional allocator returns one owned block. Free it
        # once, including its row pointers; never free the individual rows.
        if sigma_fields_.table is not None:
            fftw.fftw_destroy_plan(sigma_fields_.plan_forward)
            fftw.fftw_destroy_plan(sigma_fields_.plan_inverse)
            # free(sigma_fields_.table): nothing in Python
            # free(sigma_fields_.fft_real): nothing in Python
            # free(sigma_fields_.spline_work): nothing in Python
            # free(sigma_fields_.fft_complex): nothing in Python
            # free(sigma_fields_.kernel): nothing in Python
            # free(sigma_fields_.mellin): nothing in Python

        sigma_fields_.table = basics.malloc4d(2, 2, na, nmass)
        sigma_fields_.fft_real = basics.malloc3d(threads, 3, nfft)
        sigma_fields_.spline_work = basics.malloc3d(threads, 2, nradial)
        sigma_fields_.fft_complex = basics.malloc2d_fftwc(2*threads, nfft//2+1)
        sigma_fields_.kernel = basics.malloc2d_fftwc(4, nfft//2+1)
        sigma_fields_.mellin = basics.malloc2d(2, nfft//2+1)

        # The plans describe transforms of length nfft, not a cosmology.
        # Plan against thread zero's aligned arrays. During execution each
        # thread supplies its own equally aligned rows to the same plan.
        # FFTW_ESTIMATE chooses the transform recipe without timing trial
        # transforms; later execute calls apply that recipe to new data.
        sigma_fields_.plan_forward = fftw.fftw_plan_dft_r2c_1d(nfft,
            sigma_fields_.fft_real[0, 0], sigma_fields_.fft_complex[0], fftw.FFTW_ESTIMATE)
        sigma_fields_.plan_inverse = fftw.fftw_plan_dft_c2r_1d(nfft,
            sigma_fields_.fft_complex[1], sigma_fields_.fft_real[0, 1], fftw.FFTW_ESTIMATE)

        sigma_fields_.nfft = nfft
        sigma_fields_.ninput = ninput
        sigma_fields_.nradial = nradial
        sigma_fields_.nthreads = threads
        sigma_fields_.nmass = nmass
        sigma_fields_.na = na
        sigma_fields_.nk = nk
        sigma_fields_.lnk0 = lnk0
        sigma_fields_.dlnk = dlnk
        sigma_fields_.lnm0 = lnm0
        sigma_fields_.lnm1 = lnm1
        sigma_fields_.dlnm = (lnm1-lnm0)/(nmass-1)
        sigma_fields_.amin = structs.limits.a_min
        sigma_fields_.da = (1.0-structs.limits.a_min)/(na-1)

        # --- 1c. INTEGRATE EACH FOURIER MODE ANALYTICALLY ---

        # Like the non-Limber c-window cache, the Mellin factors depend on
        # the FFT grid, not the cosmology. Evaluate the Gamma functions
        # once here; both fields and every a row reuse them below (C lines 1652-1694).
        for mode in range(nfft//2 + 1):
            eta = 2.0*math.pi*mode/(nfft*dlnk)

            # GSL returns ln|Gamma| and arg(Gamma), so products and ratios
            # of potentially enormous Gamma values become sums of logarithms.
            # With s = bias + i eta, the four entries are the Gamma factors
            # in Mellin(s), in the order written in the derivation above.
            amplitude = [gsl.gsl_sf_result() for _ in range(4)]  # logarithms of the four Gamma magnitudes
            phase = [gsl.gsl_sf_result() for _ in range(4)]      # complex arguments of the four Gamma factors
            _, amplitude[0], phase[0] = gsl.gsl_sf_lngamma_complex_e(4.0-bias, -eta, amplitude[0], phase[0])
            _, amplitude[1], phase[1] = gsl.gsl_sf_lngamma_complex_e(bias/2.0, eta/2.0, amplitude[1], phase[1])
            _, amplitude[2], phase[2] = gsl.gsl_sf_lngamma_complex_e((5.0-bias)/2.0, -eta/2.0,
                                                                     amplitude[2], phase[2])
            _, amplitude[3], phase[3] = gsl.gsl_sf_lngamma_complex_e(4.0-bias/2.0, -eta/2.0,
                                                                     amplitude[3], phase[3])

            # Numerator factors add; denominator factors subtract. Gamma
            # ((5-s)/2) is squared, hence its coefficient of two below.
            lnamp = (math.log(4.5*math.pi) + amplitude[0].val + amplitude[1].val
                     - (4.0-bias)*math.log(2.0)-2.0*amplitude[2].val-amplitude[3].val)
            angle = (phase[0].val+phase[1].val+eta*math.log(2.0)
                     - 2.0*phase[2].val-phase[3].val)

            # A finite FFT treats its input as periodically repeating. The
            # meeting of the two distant k endpoints can create oscillations
            # in the result. Reduce the highest-frequency coefficients with
            # a smooth window, leaving the lower-frequency modes untouched.
            # The window t-sin(2 pi t)/(2 pi) joins 0 and 1 with zero slope.
            fraction = 2.0*mode/nfft
            window = 1.0
            if fraction > 0.75:
                taper = (1.0-fraction)/0.25
                window = taper-math.sin(2.0*math.pi*taper)/(2.0*math.pi)

            sigma_fields_.mellin[0, mode] = math.exp(lnamp)*window
            sigma_fields_.mellin[1, mode] = angle

    # --- 2. THIS COSMOLOGY: MASS-RADIUS MAPS AND THE TWO KERNELS --- (C lines 1699-1707)

    nfields = 1 if (structs.cosmology.lnPL_cb is None) else 2
    lnR0 = np.zeros(2)  # double lnR0[2]
    lnkin = lnk0+first*dlnk

    # rho_crit is stored per (c/H0)^3. Convert to the Mpc/h volume unit
    # before solving M = (4 pi/3) rho_field R^3 for the smoothing radius.
    rho_unit = structs.cosmology.rho_crit/math.pow(structs.cosmology.coverH0, 3.0)

    # The radius origin and the two kernels of each field (C lines 1709-1746).
    for field in range(nfields):
        omega = structs.cosmology.Omega_m
        if field == halo.HALO_FIELD_CB:
            omega -= structs.cosmology.Omega_nu

        if omega <= 0.0:
            log.log_fatal("sigma2_field: Omega_field = %g must be positive", omega)
            raise SystemExit(1)

        # Radius of the minimum tabulated mass, then move left by the
        # extra spline nodes. Different mean densities shift this origin.
        lnR0[field] = (lnm0-math.log(4.0*math.pi*rho_unit*omega/3.0))/3.0-padding*dlnk

        # Fourier coefficients refer to samples starting at lnkin, whereas
        # the output must start at lnR0. Account for both nonzero origins
        # with exp[-i eta (lnkin+lnR0)] multiplying Mellin(s).
        for mode in range(nfft//2 + 1):
            eta = 2.0*math.pi*mode/(nfft*dlnk)
            angle = (sigma_fields_.mellin[1, mode]
                     - eta*(lnkin+lnR0[field]))
            amplitude = sigma_fields_.mellin[0, mode]

            # FFTW's inverse uses exp(+i eta lnR), while the integrated mode
            # varies as exp(-i eta lnR). Conjugate both the kernel here and
            # the forward coefficient below to obtain the required real sum.
            real_kernel = amplitude*math.cos(angle)
            imag_kernel = -amplitude*math.sin(angle)
            sigma_fields_.kernel[2*field, mode, 0] = real_kernel
            sigma_fields_.kernel[2*field, mode, 1] = imag_kernel

            # Differentiating R^(-bias-i*eta) gives -(bias+i*eta).
            # Conjugation reverses that sign of i in the inverse-FFT kernel.
            sigma_fields_.kernel[2*field+1, mode, 0] = -bias*real_kernel-eta*imag_kernel
            sigma_fields_.kernel[2*field+1, mode, 1] = -bias*imag_kernel+eta*real_kernel

    # --- 3. TRANSFORM EACH (FIELD, a) ROW INDEPENDENTLY ---

    # collapse(2) treats the (field,row) pairs as one list of independent
    # jobs. schedule(static) divides that list among the workers. A worker
    # finishes a row before reusing its scratch arrays for the next one.
    # OpenMP: parallel for collapse(2) over (field, row), schedule(static) (C line 1755)
    for field in range(nfields):
        for row in range(na):
            thread = omp.omp_get_thread_num()

            # Each work/output row occupies a separate region of memory.
            # restrict promises that stores through one local pointer cannot
            # change values read through another, so the compiler need not
            # reload them to account for possible overlap. The calculations
            # below use these local pointers to make that promise effective.
            # The thread index also gives each worker its own scratch rows;
            # workers share no writable data during the row calculation (C lines 1760-1778).
            input = sigma_fields_.fft_real[thread, 0]
            radial = sigma_fields_.fft_real[thread, 1]
            derivative = sigma_fields_.fft_real[thread, 2]

            coeff = sigma_fields_.spline_work[thread, 0]
            scratch = sigma_fields_.spline_work[thread, 1]

            variance = sigma_fields_.table[0, field, row]
            slope = sigma_fields_.table[1, field, row]

            forward = sigma_fields_.fft_complex[2*thread]
            product = sigma_fields_.fft_complex[2*thread+1]

            # --- 3a. READ THE POWER SPECTRUM AT THIS SCALE FACTOR --- (C lines 1781-1784)

            a = structs.limits.a_min+row*sigma_fields_.da
            redshift = 1.0/a-1.0

            # Locate the two input redshifts surrounding this scale factor.
            # The setter records the few uniform segments of the z grid.
            # Within one segment, (z-z_start)/dz gives the node directly;
            # piecewise_index adds the segment's starting index and keeps
            # the result in [0,nz-2], so both lower and lower+1 exist.
            # Both fields share this grid and its metadata, as in p_lin_cb (C lines 1786-1794).
            lower = piecewise_index(redshift, structs.cosmology.lnPL_z_nseg,
                                    structs.cosmology.lnPL_z_seg_start, structs.cosmology.lnPL_z_seg_len,
                                    structs.cosmology.lnPL_z_seg_xmin, structs.cosmology.lnPL_z_seg_inv_dx, nz)

            # Keep the edge bracket for z outside the supplied range. The
            # fraction can then lie outside [0,1]: this continues lnP linearly
            # in z, matching the power-spectrum readers' edge behavior (C lines 1796-1805).
            fraction_z = ((redshift-structs.cosmology.lnPL[nk, lower])
                          / (structs.cosmology.lnPL[nk, lower+1]-structs.cosmology.lnPL[nk, lower]))

            power = structs.cosmology.lnPL
            if field == halo.HALO_FIELD_CB:
                power = structs.cosmology.lnPL_cb

            if accel.USE_NUMBA:  # the loops of 3a-3d below in three Numba kernels (accel.py), the FFTs in between
                _sigma2_fields_input_nb(power, nk, lower, fraction_z, first, ninput, lnkin, dlnk, bias, input)
                fftw.fftw_execute_dft_r2c(sigma_fields_.plan_forward, input, forward)
                for derivative_order in range(2):
                    _sigma2_fields_product_nb(forward, sigma_fields_.kernel[2*field+derivative_order], nfft//2 + 1,
                                              product)
                    fftw.fftw_execute_dft_c2r(sigma_fields_.plan_inverse, product,
                                              radial if derivative_order == 0 else derivative)
                if not _sigma2_fields_rows_nb(radial, derivative, nradial, lnR0[field], dlnk, nfft, bias, a, padding,
                                              nmass, sigma_fields_.dlnm, coeff, scratch, variance, slope):
                    log.log_fatal("sigma2_field: nonpositive FFTLog variance at field=%d a=%g", field, a)
                    raise SystemExit(1)
                continue

            # Each extended k node is an integer step from the supplied grid.
            # Use its two neighboring k nodes, or the first/last pair outside
            # the input range. Continuing lnP linearly in lnk is a power-law
            # continuation of P, not a constant or a zero beyond the table (C lines 1807-1826).
            for node in range(ninput):
                source = node+first
                bracket = int(min(max(float(source), 0.0), float(nk-2)))  # (int) fmin(fmax(source, 0), nk-2)

                # Interpolate lnP in redshift at each end of the k interval.
                left = (power[bracket, lower]
                        + fraction_z*(power[bracket, lower+1]-power[bracket, lower]))
                right = (power[bracket+1, lower]
                         + fraction_z*(power[bracket+1, lower+1]-power[bracket+1, lower]))

                # Then interpolate (or continue) along lnk, and form
                # g = k^(-bias) Delta^2 = k^(3-bias) P / (2 pi^2).
                lnP = left+(source-bracket)*(right-left)
                lnk = lnkin+node*dlnk
                input[node] = math.exp(lnP+(3.0-bias)*lnk)/(2.0*math.pi*math.pi)

            # ninput covers the entire chosen physical k range. nfft may be
            # slightly larger because FFTW is faster at lengths whose prime
            # factors are small. The remaining entries are numerical padding:
            # set them to zero so they add no power to the integral. They lie
            # after the high-k power-law continuation, never inside it (C lines 1828-1835).
            for node in range(ninput, nfft):
                input[node] = 0.0

            # --- 3b. ONE FORWARD FFT, TWO INVERSE FFTS --- (C lines 1838-1840)

            fftw.fftw_execute_dft_r2c(sigma_fields_.plan_forward, input, forward)

            # Reuse the one forward FFT for sigma^2 and its mass derivative.
            # Only the inverse FFT differs, just as non-Limber p2 reuses p1 (C lines 1842-1870).
            for derivative_order in range(2):
                kernel = sigma_fields_.kernel[2*field+derivative_order]

                for mode in range(nfft//2 + 1):
                    real_kernel = kernel[mode, 0]
                    imag_kernel = kernel[mode, 1]

                    # conj(forward) times the conjugated Mellin/phase kernel.
                    real_product = (forward[mode, 0]*real_kernel
                                    + forward[mode, 1]*imag_kernel)
                    imag_product = (forward[mode, 0]*imag_kernel
                                    - forward[mode, 1]*real_kernel)

                    product[mode, 0] = real_product
                    product[mode, 1] = imag_product

                output = radial
                if derivative_order == 1:
                    output = derivative

                # The shared plan is executed on this thread's arrays. The
                # forward coefficients remain intact for the second inverse.
                fftw.fftw_execute_dft_c2r(sigma_fields_.plan_inverse, product, output)

            # --- 3c. RESTORE NORMALIZATION AND FORM THE MASS SLOPE ---

            # FFTW leaves its inverse transform unnormalized. Divide by nfft
            # and multiply by R^(-bias) to recover sigma^2. Those two factors
            # cancel in the derivative/variance ratio; the factor 1/6 converts
            # d sigma^2/dlnR into dln sigma/dlnM (derivation above) (C lines 1873-1892).
            for node in range(nradial):
                lnR = lnR0[field]+node*dlnk
                if not (radial[node] > 0.0):
                    log.log_fatal("sigma2_field: nonpositive FFTLog variance at field=%d a=%g", field, a)
                    raise SystemExit(1)

                derivative[node] /= 6.0*radial[node]

                # Divide out a^2 before the linear a interpolation: in matter
                # domination sigma^2 is nearly proportional to a^2. Removing
                # that curvature keeps the early-time interpolation accurate.
                radial[node] = math.log(radial[node]/nfft)-bias*lnR-2.0*math.log(a)

            # --- 3d. FROM FFT RADIUS NODES TO THE HALO MASS NODES --- (C lines 1895-1923)

            for quantity in range(2):
                values = radial
                output = variance
                if quantity == 1:
                    values = derivative
                    output = slope

                sigma2_spline_coeffs(values, nradial, dlnk, coeff, scratch)

                # lnR-lnR0 = padding*dlnk + (lnM-lnMmin)/3. This directly
                # locates each requested mass in the uniform radial grid.
                for mass in range(nmass):
                    position = padding+mass*sigma_fields_.dlnm/(3.0*dlnk)
                    node = int(math.floor(position))
                    offset = (position-node)*dlnk

                    # S(t) = y + B t + C t^2 + E t^3 in this interval. The spline
                    # solve supplied C; form B and E from the two end values.
                    linear = ((values[node+1]-values[node])/dlnk
                              - dlnk*(coeff[node+1]+2.0*coeff[node])/3.0)
                    cubic = (coeff[node+1]-coeff[node])/(3.0*dlnk)

                    output[mass] = values[node]+offset*(linear
                                                        + offset*(coeff[node]+offset*cubic))

    # Publish the cache tags only after every parallel row is complete (C lines 1927-1929).
    sigma_fields_.cosmology_tag = structs.cosmology.random
    sigma_fields_.ntable_tag = structs.Ntable.random


_sigma2_spline_coeffs_nb = accel.njit_inline(sigma2_spline_coeffs)


@accel.njit
def _sigma2_fields_input_nb(power, nk, lower, fraction_z, first, ninput, lnkin, dlnk, bias, input):
    """Numba kernel of sigma2_fields_build's step 3a (the FFT input at one scale factor, zero-padded), in the plain
    loop's operations.

    Parameters: power, the ln P table [nk+1][nz+1]; nk, lower, fraction_z, first, ninput, lnkin, dlnk, bias: as
        there; input [nfft], written.
    Returns: nothing.
    """
    for node in range(ninput):
        source = node+first
        bracket = int(min(max(float(source), 0.0), float(nk-2)))
        left = (power[bracket, lower]
                + fraction_z*(power[bracket, lower+1]-power[bracket, lower]))
        right = (power[bracket+1, lower]
                 + fraction_z*(power[bracket+1, lower+1]-power[bracket+1, lower]))
        lnP = left+(source-bracket)*(right-left)
        lnk = lnkin+node*dlnk
        input[node] = math.exp(lnP+(3.0-bias)*lnk)/(2.0*math.pi*math.pi)
    for node in range(ninput, input.shape[0]):
        input[node] = 0.0


@accel.njit
def _sigma2_fields_product_nb(forward, kernel, nmode, product):
    """Numba kernel of sigma2_fields_build's product of the forward FFT and one Mellin kernel (step 3b), in the
    plain loop's operations.

    Parameters: forward, kernel [>=nmode][2] (real, imaginary); nmode = nfft/2+1; product [>=nmode][2], written.
    Returns: nothing.
    """
    for mode in range(nmode):
        real_kernel = kernel[mode, 0]
        imag_kernel = kernel[mode, 1]
        real_product = (forward[mode, 0]*real_kernel
                        + forward[mode, 1]*imag_kernel)
        imag_product = (forward[mode, 0]*imag_kernel
                        - forward[mode, 1]*real_kernel)
        product[mode, 0] = real_product
        product[mode, 1] = imag_product


@accel.njit
def _sigma2_fields_rows_nb(radial, derivative, nradial, lnR0, dlnk, nfft, bias, a, padding, nmass, dlnm, coeff,
                           scratch, variance, slope):
    """Numba kernel of sigma2_fields_build's steps 3c-3d at one scale factor (normalization, the mass slope, and
    the splines resampled at the mass nodes), with sigma2_spline_coeffs compiled in, in the plain loops' operations.

    Parameters: radial, derivative [>=nradial], the inverse FFTs, overwritten; nradial, lnR0 (this field's), dlnk,
        nfft, bias, a, padding, nmass, dlnm: as there; coeff, scratch [nradial], work; variance, slope [nmass],
        written.
    Returns: True, or False on a nonpositive variance (the plain loop's fatal error).
    """
    for node in range(nradial):
        lnR = lnR0+node*dlnk
        if not (radial[node] > 0.0):
            return False
        derivative[node] /= 6.0*radial[node]
        radial[node] = math.log(radial[node]/nfft)-bias*lnR-2.0*math.log(a)
    for quantity in range(2):
        values = radial
        output = variance
        if quantity == 1:
            values = derivative
            output = slope
        _sigma2_spline_coeffs_nb(values, nradial, dlnk, coeff, scratch)
        for mass in range(nmass):
            position = padding+mass*dlnm/(3.0*dlnk)
            node = int(math.floor(position))
            offset = (position-node)*dlnk
            linear = ((values[node+1]-values[node])/dlnk
                      - dlnk*(coeff[node+1]+2.0*coeff[node])/3.0)
            cubic = (coeff[node+1]-coeff[node])/(3.0*dlnk)
            output[mass] = values[node]+offset*(linear
                                                + offset*(coeff[node]+offset*cubic))
    return True


# ---------------------------------------------------------------------------
# Read a variance or slope from the cached (lnM, a) table.
#
# First interpolate between neighboring masses in each of the two
# neighboring a rows, then interpolate between those two results in a.
# The variance table stores ln(sigma^2/a^2); sigma2_field restores a^2
# after this interpolation. The mass-slope table needs no rescaling.
# ---------------------------------------------------------------------------
def sigma2_field_read(M: float, a: float, field: int, derivative: int) -> float:
    """One of the two sigma^2 tables at (M, a), bilinear in (ln M, a), after sigma2_fields_build.

    Translates: cosmolike/cosmo3D.c#sigma2_field_read (3ab49b0)

    M: positive halo mass in M_sun/h; a: scale factor in [limits.a_min, 1]; field: HALO_FIELD_MATTER or
    HALO_FIELD_CB; derivative: 0 reads ln(sigma^2/a^2), 1 reads dln sigma/dlnM.
    Returns the requested dimensionless table value. Masses outside the halo interval use the nearest mass endpoint.
    Invalid scale factors and a missing cb spectrum are errors; neither has an implicit substitute.
    """
    # Checks of the arguments and of the cb table (C lines 1959-1969).
    if (not math.isfinite(M) or M <= 0.0 or not math.isfinite(a) or a < structs.limits.a_min or a > 1.0
            or (field != halo.HALO_FIELD_MATTER and field != halo.HALO_FIELD_CB)):
        log.log_fatal("sigma2_field: M=%g a=%g field=%d; require positive M, "
                      "a in [%g,1], field 0 or 1", M, a, field, structs.limits.a_min)
        raise SystemExit(1)
    if field == halo.HALO_FIELD_CB and structs.cosmology.lnPL_cb is None:
        log.log_fatal("sigma2_field: cb variance needs P_cb; request delta_nonu "
                      "and call set_linear_power_spectrum_cb")
        raise SystemExit(1)

    sigma2_fields_build()

    # --- 1. LOCATE THE MASS AND SCALE FACTOR IN THE TABLE ---

    # The table is uniform in lnM, not M: neighboring nodes have a fixed
    # mass ratio, rather than a fixed mass difference. Convert M to lnM
    # and keep out-of-range queries at the nearest tabulated endpoint (C lines 1975-1983).
    lnM = math.log(M)
    if lnM < sigma_fields_.lnm0:
        lnM = sigma_fields_.lnm0
    elif lnM > sigma_fields_.lnm1:
        lnM = sigma_fields_.lnm1

    # Subtract the grid origin and divide by the spacing to measure the
    # location in units of table intervals. For example, position 12.25
    # lies one quarter of the way from node 12 to node 13. The same rule
    # applies to a, whose valid range was checked above (C lines 1985-1990).
    mass_position = (lnM-sigma_fields_.lnm0)/sigma_fields_.dlnm
    a_position = (a-sigma_fields_.amin)/sigma_fields_.da

    # Both positions are nonnegative, so conversion to int takes their
    # integer part: the node on the left of the interpolation interval (C lines 1992-1995).
    mass_node = int(mass_position)
    a_node = int(a_position)

    # A table with N nodes has intervals starting at 0,...,N-2. At the
    # final node, position N-1 must use interval [N-2,N-1]; there is no
    # node N to read. Moving the left index back makes the fraction below
    # equal to 1, which returns the final node's value exactly (C lines 1997-2006).
    if mass_node >= sigma_fields_.nmass-1:
        mass_node = sigma_fields_.nmass-2
    if a_node >= sigma_fields_.na-1:
        a_node = sigma_fields_.na-2

    # These are distances from the left nodes, measured as fractions of
    # one interval: 0 selects the left endpoint, 1 the right endpoint (C lines 2008-2011).
    mass_fraction = mass_position-mass_node
    a_fraction = a_position-a_node

    # --- 2. SELECT THE PHYSICAL QUANTITY AND DENSITY FIELD ---

    # The first two indices of table select quantity and field. Fixing
    # them leaves a two-dimensional view values[a_node][mass_node]:
    #   quantity 0: ln(sigma_field^2/a^2), for the variance reader;
    #   quantity 1: dln sigma_field/dlnM, for the mass-slope reader.
    # field 0 selects total matter; field 1 selects cold matter+baryons.
    # Only the view changes here; no table is copied or allocated (C lines 2014-2025).
    values = sigma_fields_.table[0, field]
    if derivative:
        values = sigma_fields_.table[1, field]

    # --- 3. INTERPOLATE BETWEEN THE FOUR SURROUNDING VALUES ---

    # For one interval, linear interpolation is y = y_left + f*(y_right
    # - y_left). Apply it in mass at each of the two bounding a values:
    # lower is the mass-interpolated value at a_node; upper is the same
    # at a_node+1. Finally interpolate these two numbers to the requested
    # a. These two linear steps are called bilinear interpolation (C lines 2028-2040).
    lower = (values[a_node, mass_node]+mass_fraction
             * (values[a_node, mass_node+1]-values[a_node, mass_node]))
    upper = (values[a_node+1, mass_node]+mass_fraction
             * (values[a_node+1, mass_node+1]-values[a_node+1, mass_node]))

    return lower+a_fraction*(upper-lower)


@accel.njit
def _sigma2_field_read_nb(values, lnm0, lnm1, dlnm, amin, da, nmass, na, M, a):
    """Numba twin of sigma2_field_read's bilinear read (sections 1 and 3), for kernels that read the sigma tables:
    the same clamps and operations in the same order, so the same value. The caller has checked M and a, built the
    tables (sigma2_fields_build), and passes the selected view.

    Parameters: values [na][nmass], sigma_fields_.table[quantity, field]; lnm0, lnm1, dlnm, amin, da, nmass, na,
        the cache's grid fields; M, the mass in M_sun/h; a, the scale factor.
    Returns: the interpolated table value.
    """
    lnM = math.log(M)
    if lnM < lnm0:
        lnM = lnm0
    elif lnM > lnm1:
        lnM = lnm1
    mass_position = (lnM-lnm0)/dlnm
    a_position = (a-amin)/da
    mass_node = int(mass_position)
    a_node = int(a_position)
    if mass_node >= nmass-1:
        mass_node = nmass-2
    if a_node >= na-1:
        a_node = na-2
    mass_fraction = mass_position-mass_node
    a_fraction = a_position-a_node
    lower = (values[a_node, mass_node]+mass_fraction
             * (values[a_node, mass_node+1]-values[a_node, mass_node]))
    upper = (values[a_node+1, mass_node]+mass_fraction
             * (values[a_node+1, mass_node+1]-values[a_node+1, mass_node]))
    return lower+a_fraction*(upper-lower)


# ---------------------------------------------------------------------------
# Variance of the smoothed linear matter or cb density at (M,a).
# ---------------------------------------------------------------------------
def sigma2_field(M: float, a: float, field: int) -> float:
    """sigma_field^2(M, a) = a^2 exp[ln(sigma^2/a^2)] for the given field.

    Translates: cosmolike/cosmo3D.c#sigma2_field (3ab49b0)

    M: halo mass in M_sun/h; a: scale factor; field: HALO_FIELD_MATTER or HALO_FIELD_CB.
    Returns sigma_field^2(M,a), dimensionless.
    """
    # (C line 2055.)
    return math.exp(sigma2_field_read(M, a, field, 0))*a*a


# ---------------------------------------------------------------------------
# Logarithmic mass slope of the linear rms density fluctuation.
# ---------------------------------------------------------------------------
def dlnsigma_dlnm_field(M: float, a: float, field: int) -> float:
    """dln sigma/dlnM at (M, a) for the given field.

    Translates: cosmolike/cosmo3D.c#dlnsigma_dlnm_field (3ab49b0)

    M: halo mass in M_sun/h; a: scale factor; field: HALO_FIELD_MATTER or HALO_FIELD_CB.
    Returns dln sigma_field(M,a)/dlnM, dimensionless (usually negative).
    """
    # (C line 2070.)
    return sigma2_field_read(M, a, field, 1)


# Halo consumers use the cold variance at the requested scale factor.
# The separate sigma2_field reader also exposes total-matter variance.
def sigma2(M: float, a: float) -> float:
    """sigma_cb^2(M, a), the variance every halo statistic uses.

    Translates: cosmolike/cosmo3D.c#sigma2 (3ab49b0)

    M: halo mass in M_sun/h; a: scale factor.
    Returns sigma_cb^2(M, a), dimensionless.
    """
    # (C line 2081.)
    return sigma2_field(M, a, halo.HALO_FIELD_CB)
