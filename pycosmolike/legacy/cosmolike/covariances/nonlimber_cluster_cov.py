"""The non-Limber correction of the joint cluster forecast: the selected cluster catalogs enter the separable linear
projection of nonlimber_cov.py as further lens-type density fields, so that every pair with a galaxy or cluster leg
gets the correction exact minus matched Limber (Fang et al. 2020a), optionally with the Kaiser term.

Translates cosmolike/covariances/nonlimber_cluster_cov.c and its header nonlimber_cluster_cov.h
(cocoa-cosmolike-core, 3ab49b0). The header declares only cluster_nonlimber_cov (with C linkage) and includes
spectra_cov.h for the snapshot `radial_cov` (spectra_cov.radial_cov); its contract (header lines 10-25) is in the
docstring. C's pointer tables (`double* const*`) are 2D arrays; `NULL` is None.
"""

import math

import numpy as np

from pycosmolike.legacy import log
from pycosmolike.legacy.cosmolike import (
    basics,
    cosmo3D,
    halo_cluster,
    radial_weights,
    redshift_spline_cluster,
    structs,
    structs_cluster,
)
from pycosmolike.legacy.cosmolike.covariances import nonlimber_cov, spectra_cov


# -----------------------------------------------------------------------
# Selected comoving abundance of one cluster category at scale factor a:
# the probability <phi_i|z> that a cluster at true redshift z lands in
# cluster redshift bin i, times the abundance n_A(a) of richness bin A,
# with category = i*nrichness+A. Units (c/H0)^-3; zero outside the
# selection support and the cluster scale-factor tables.
# (C lines 15-21)
# -----------------------------------------------------------------------
def selected_density(a: float, category: int) -> float:
    """The selected comoving abundance <phi_i|z> n_A(a) of cluster category i*nrichness+A, in (c/H0)^-3.

    Translates: cosmolike/covariances/nonlimber_cluster_cov.c#selected_density (3ab49b0)

    Parameters:
        a: the scale factor.
        category: the cluster category, cluster redshift bin major, richness bin minor.
    Returns: the selected abundance.
    """
    # (C lines 24-26; both operands are non-negative, so // and % are C's / and %)
    nrichness = structs_cluster.cluster.richness_nbin
    return (redshift_spline_cluster.phi_cluster(1.0/a-1.0, category//nrichness)
            * halo_cluster.ncl_richness(a, category % nrichness))


# -----------------------------------------------------------------------
# Copy a galaxy/source snapshot and insert the cluster catalogs after the
# lenses, as lens-type fields:
#   window[0] = q_c b_c,  q_c = f_K^2 n_c/nbar_c,
# window[1] (magnification) and window[2] (alignment) zero. q_c is the
# normalized window of survey_cluster.selected_windows: integral q_c dchi
# = 1 on the quadrature snapshot, whose number per steradian nbar_c the
# caller passes for both snapshots, so the exact and matched terms see
# the same windows. b_c is the selected bias of richness bin A.
# Returns a heap-owned snapshot; release it with free_radial_cov.
# (C lines 30-40)
# -----------------------------------------------------------------------
def insert_clusters(base: "spectra_cov.radial_cov", ncount: int,
                    number_per_sr: np.ndarray) -> "spectra_cov.radial_cov":
    """A copy of a galaxy/source snapshot with the cluster categories inserted after the lenses, as lens-type fields
    of density window q_c b_c.

    Translates: cosmolike/covariances/nonlimber_cluster_cov.c#insert_clusters (3ab49b0)

    Parameters:
        base: the galaxy/source snapshot.
        ncount: the number of cluster categories.
        number_per_sr: [ncount], nbar_c of the quadrature snapshot.
    Returns: the joint snapshot (lenses, clusters, sources).
    """
    # (C lines 47-51; the NULL check after malloc is always false here)
    joint = spectra_cov.radial_cov()
    if joint is None:
        log.log_fatal("cluster_nonlimber_cov: snapshot allocation failed")
        raise SystemExit(1)

    # (C lines 52-59)
    nnode = base.nnode
    joint.nnode = nnode
    joint.nlens = base.nlens+ncount
    joint.nsource = base.nsource
    nfield = joint.nlens+joint.nsource
    joint.geometry = basics.malloc2d(4, nnode)
    joint.window = basics.malloc3d(3, nfield, nnode)
    basics.zero3d(joint.window, 3, nfield, nnode)

    # Geometry rows a, chi, f_K, dchi are shared. Galaxy fields keep their
    # positions; source s moves from base->nlens+s to joint->nlens+s.
    # (C lines 61-75)
    for row in range(4):
        for node in range(nnode):
            joint.geometry[row][node] = base.geometry[row][node]
    for role in range(3):
        for field in range(base.nlens+base.nsource):
            target = field if field < base.nlens else field+ncount
            for node in range(nnode):
                joint.window[role][target][node] = base.window[role][field][node]

    # Cluster density windows, one category at a time (serial: the cluster
    # readers were warmed by the caller and are read on this thread only).
    # (C lines 77-89)
    for category in range(ncount):
        field = base.nlens+category
        for node in range(nnode):
            a = joint.geometry[0][node]
            fk = joint.geometry[2][node]
            q = (fk*fk*selected_density(a, category)
                 / number_per_sr[category])
            joint.window[0][field][node] = (q
                                            * halo_cluster.bcl_richness(
                                                a, category % structs_cluster.cluster.richness_nbin))
    return joint


# -----------------------------------------------------------------------
# Non-Limber correction of every pair of the joint cluster forecast.
#
# The selected clusters are density tracers like the lens galaxies, so
# they enter the separable linear projection of nonlimber_pairs_cov as
# further lens-type fields: an exact spherical-Bessel transfer
#   F_c(l,k) = integral dchi q_c b_c D j_l(k chi)
#              [- integral dchi q_c f D j_l''(k chi), with include_rsd],
# and the matched Limber term of the same windows. The galaxy fields get
# the same Kaiser term with their unbiased n(z) when include_rsd is 1.
# The correction exact - matched is added by the caller to the nonlinear
# Limber spectra below lmax (the FKEM split, Fang et al.
# arXiv:1911.11947), as the likelihood does for w_gg, w_cc and w_cg
# (cosmo2D.c C_cl_tomo; cosmo2D_cluster.c, section NON-LIMBER).
#
# Steps:
#   1. nbar_c = sum_nodes f_K^2 n_c dchi on the quadrature snapshot, the
#      normalization of survey_cluster.selected_windows;
#   2. the joint quadrature and ln(chi) snapshots (insert_clusters);
#   3. with include_rsd, the unbiased densities on the ln(chi) nodes:
#      n_l H/H0 (W_gal) for lens l, q_c for cluster c;
#   4. nonlimber_pairs_cov, then exact - matched in the rows that contain
#      a lens or cluster, zero in the source-source rows.
# Output rows use the i-major triangular order of the joint fields.
# (C lines 94-118)
# -----------------------------------------------------------------------
def cluster_nonlimber_cov(radial: "spectra_cov.radial_cov", amin: float, nwindow: int, include_rsd: int, lmax: int,
                          nchi: int, chi_min: float, correction: np.ndarray) -> None:
    """The non-Limber correction, exact minus matched Limber, of every field pair of the joint cluster forecast
    (lenses, then the selected clusters, cluster redshift bin major and richness bin minor, then sources), at
    l = 2..lmax; rows of two sources are zero, since shear-shear stays Limber, as in apply_nonlimber_cov.

    Translates: cosmolike/covariances/nonlimber_cluster_cov.c#cluster_nonlimber_cov (3ab49b0)

    Header (lines 10-25): the caller adds the rows to its nonlinear Limber spectra of the same fields and windows
    (cosmolike_notebook_utils.covariance.survey_cluster.all_pairs_spectra). radial is the galaxy/source quadrature
    snapshot of radial_inputs_cov without IA, built from a_edges with amin = a_edges[0] and nwindow. The cluster model
    must be initialized without magnification; the cosmology must be flat with massless neutrinos. Call outside
    OpenMP regions.

    Parameters:
        radial: the galaxy/source quadrature snapshot.
        amin: the far boundary, a_edges[0] of radial.
        nwindow: the efficiency samples used for radial.
        include_rsd: 1 adds the Kaiser term, 0 omits it.
        lmax: the last corrected integer multipole.
        nchi: the log-distance samples, 2^n+1 >= 65.
        chi_min: the positive near distance in c/H0.
        correction: [joint triangular pair][lmax-1], written.
    Returns: nothing; the rows are written into correction.
    """
    # The model checks of nonlimber_spectra_cov, plus the cluster setup:
    # initialized bins, no cluster magnification (the forecast's cluster
    # fields carry none) and a snapshot without the alignment window.
    # (C lines 130-146)
    intervals = nchi-1
    if (lmax < 2
            or intervals < 64
            or (intervals & (intervals-1)) != 0
            or not math.isfinite(chi_min)
            or chi_min <= 0.0
            or (include_rsd != 0
                and include_rsd != 1)
            or structs.cosmology.Omega_nu != 0.0
            or abs(structs.cosmology.Omega_m+structs.cosmology.Omega_v-1.0) > 1.e-10):
        log.log_fatal("cluster_nonlimber_cov needs flat massless cosmology, "
                      "lmax >= 2, nchi=2^n+1 >= 65, chi_min > 0 and RSD 0/1")
        raise SystemExit(1)
    # (C lines 147-153)
    if (structs_cluster.cluster.zdist_nbin < 1
            or structs_cluster.cluster.richness_nbin < 1
            or structs_cluster.cluster.magnification != 0.0):
        log.log_fatal("cluster_nonlimber_cov: initialize the cluster bins, "
                      "with cluster magnification 0")
        raise SystemExit(1)
    # (C lines 154-161)
    for source in range(radial.nsource):
        for node in range(radial.nnode):
            if radial.window[2][radial.nlens+source][node] != 0.0:
                log.log_fatal("cluster_nonlimber_cov: build the snapshot without IA")
                raise SystemExit(1)

    # --- 1. CATALOG NORMALIZATIONS ON THE QUADRATURE NODES ---

    # Warm the lazy cluster tables on this thread (ncl/bcl through
    # cluster_warmup, phi through its first read).
    # (C lines 165-168; the (void) discards the value)
    halo_cluster.cluster_warmup()
    redshift_spline_cluster.phi_cluster(1.0/radial.geometry[0][0]-1.0, 0)

    # (C lines 170-184)
    ncount = structs_cluster.cluster.zdist_nbin*structs_cluster.cluster.richness_nbin
    number_per_sr = basics.malloc1d(ncount)
    for category in range(ncount):
        sum = 0.0
        for node in range(radial.nnode):
            fk = radial.geometry[2][node]
            sum += (selected_density(radial.geometry[0][node], category)
                    * fk*fk*radial.geometry[3][node])
        if not (sum > 0.0):
            log.log_fatal("cluster_nonlimber_cov: cluster category %d is empty", category)
            raise SystemExit(1)
        number_per_sr[category] = sum

    # --- 2. JOINT SNAPSHOTS: LENSES, CLUSTERS, SOURCES ---

    # (C lines 188-193)
    joint = insert_clusters(radial, ncount, number_per_sr)
    logarithmic_base = spectra_cov.radial_logchi_cov(
        amin, chi_min, nchi, nwindow, 0)
    logarithmic = insert_clusters(logarithmic_base, ncount,
                                  number_per_sr)
    spectra_cov.free_radial_cov(logarithmic_base)

    # --- 3. UNBIASED DENSITIES FOR THE KAISER TERM ---

    # (C lines 197-214)
    rsd = None
    if include_rsd:
        rsd = basics.malloc2d(joint.nlens, nchi)
        for node in range(nchi):
            a = logarithmic.geometry[0][node]
            hubble = cosmo3D.hoverh0v2(a, cosmo3D.chi_all(a).dchida)
            fk = logarithmic.geometry[2][node]
            for field in range(joint.nlens):
                if field < radial.nlens:
                    rsd[field][node] = radial_weights.W_gal(a, field, hubble)
                else:
                    category = field-radial.nlens
                    rsd[field][node] = (fk*fk*selected_density(a, category)
                                        / number_per_sr[category])

    # --- 4. EXACT AND MATCHED SPECTRA, AND THEIR DIFFERENCE ---

    # (C lines 218-222)
    nfield = joint.nlens+joint.nsource
    npair = nfield*(nfield+1)//2
    terms = basics.malloc3d(2, npair, lmax-1)
    nonlimber_cov.nonlimber_pairs_cov(joint, logarithmic, rsd, amin,
                                      lmax, nchi, chi_min, terms[0], terms[1])

    # A pair holds a lens or cluster exactly when its first field does
    # (lens-type fields come first in the triangular order).
    # (C lines 224-236)
    pair = 0
    for first in range(nfield):
        for second in range(first, nfield):
            for index in range(lmax-1):
                correction[pair][index] = (terms[0][pair][index]-terms[1][pair][index]
                                           if first < joint.nlens
                                           else 0.0)
            pair += 1

    # (C lines 238-242)
    # free(terms): nothing in Python
    terms = None
    # free(rsd): nothing in Python
    rsd = None
    spectra_cov.free_radial_cov(logarithmic)
    spectra_cov.free_radial_cov(joint)
    # free(number_per_sr): nothing in Python
    number_per_sr = None
