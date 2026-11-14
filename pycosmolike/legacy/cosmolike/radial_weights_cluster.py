"""The radial weights of the cluster sample in the Limber integrals of the cluster two-point functions.

Translates cosmolike/radial_weights_cluster.h and cosmolike/radial_weights_cluster.c (cocoa-cosmolike-core 3ab49b0).

radial_weights_cluster.c (C lines 1-12):
Radial weights of the cluster sample in the Limber integrals of the cluster two-point functions (cosmo2D_cluster.c),
with the conventions of radial_weights.c: W_cluster is the W_gal analog (a density per unit comoving distance chi, in
c/H0 units), W_mag_cluster the W_mag analog. Neither applies a bias or an amplitude: the callers multiply W_cluster by
the richness-weighted bias b_nl(a) (eq 21 of 2503.13631) and W_mag_cluster by the magnification coefficient
cluster.magnification (C_c, eq 28).
"""

from pycosmolike.legacy.cosmolike import structs, structs_cluster
from pycosmolike.legacy.cosmolike import redshift_spline_cluster
from pycosmolike.legacy import log

# ============================================================================
# [SECTION] CLUSTER RADIAL WEIGHTS
# ============================================================================


# ---------------------------------------------------------------------------
# Radial density kernel of the clusters of redshift bin ni (richness bin
# nl for the abundance kernel):
#
#   W_cluster(a) = n(z(a)) dz/dchi = nz_cluster(1/a - 1, ni, nl) H(a)/H0
#
# (chi in c/H0 units gives dz/dchi = H/H0). nz_cluster integrates to 1
# over z, so W_cluster integrates to 1 over chi. Zero outside the support
# of the bin's selection kernel.
# ---------------------------------------------------------------------------
def W_cluster(a: float, ni: int, nl: int, hoverh0: float) -> float:
    """The density of the clusters of bin ni per unit comoving distance, nz_cluster(1/a - 1, ni, nl) H/H0.

    Translates: cosmolike/radial_weights_cluster.c#W_cluster (3ab49b0)

    a: scale factor, 0 < a < 1; ni: cluster redshift bin (0 .. cluster.zdist_nbin - 1); nl: richness bin (unused by
    the volume kernel); hoverh0: H(a)/H0, supplied by the caller (cosmo_nodes holds it).
    Returns the cluster density per unit comoving distance.
    """
    # Range checks (C lines 54-61).
    if not (a > 0) or not (a < 1):
        log.log_fatal("a>0 and a<1 not true (a = %e)", a)
        raise SystemExit(1)
    if ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)

    # The kernel (C lines 63-64).
    z = 1.0/a - 1.0
    return redshift_spline_cluster.nz_cluster(z, ni, nl)*hoverh0


# ---------------------------------------------------------------------------
# Magnification kernel of the clusters of redshift bin ni (richness bin
# nl for the abundance kernel): the convergence kernel with the lensing
# efficiency of the cluster n(z),
#
#   W_mag_cluster(a) = 1.5 Omega_m f_K(chi(a))/a g_cluster(a, ni, nl)
#
# (distances in c/H0, so the (H0/c)^2 prefactor is 1). g_cluster is
# nonzero over the whole foreground of the bin, so this weight is valid
# (and nonzero) for every a in front of the bin's far edge, up to just
# below a = 1; it falls to 0 there only through f_K -> 0. The callers
# multiply it by cluster.magnification (C_c = -2 in eq 28).
# ---------------------------------------------------------------------------
def W_mag_cluster(a: float, fK: float, ni: int, nl: int) -> float:
    """The magnification kernel of the clusters of bin ni, 1.5 Omega_m fK/a g_cluster(a, ni, nl), without C_c.

    Translates: cosmolike/radial_weights_cluster.c#W_mag_cluster (3ab49b0)

    a: scale factor, 0 < a < 1; fK: f_K(chi(a)) in c/H0 units; ni: cluster redshift bin (0 .. cluster.zdist_nbin - 1);
    nl: richness bin (unused by the volume kernel). Returns the magnification kernel at a.
    """
    # Range checks (C lines 93-100).
    if not (a > 0) or not (a < 1):
        log.log_fatal("a>0 and a<1 not true (a = %e)", a)
        raise SystemExit(1)
    if ni < 0 or ni > structs_cluster.cluster.zdist_nbin - 1:
        log.log_fatal("invalid bin input ni = %d", ni)
        raise SystemExit(1)

    # The kernel (C line 102).
    return (1.5*structs.cosmology.Omega_m*fK/a)*redshift_spline_cluster.g_cluster(a, ni, nl)
