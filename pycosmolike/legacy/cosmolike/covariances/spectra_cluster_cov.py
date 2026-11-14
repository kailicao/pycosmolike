"""The Limber projection of every angular spectrum with a cluster leg: each cluster category with each galaxy and
source field, and every pair of cluster categories, from supplied radial tables, for the Gaussian covariance of a
joint cluster and 3x2pt analysis.

Translates cosmolike/covariances/spectra_cluster_cov.c and its header spectra_cluster_cov.h (cocoa-cosmolike-core,
3ab49b0). The header declares only limber_cluster_cov (with C linkage); its contract (header lines 8-12, 31-33) is in
the docstring. The SIMDe vectors (v2d, two doubles) go through `simde.py` by the C names, `q+node` the view
`q[node:]`; the OpenMP pragmas are comments, and the loops run in order. C's pointer tables (`double* const*`) are 2D
arrays or lists of rows; `NULL` is None.

File comment (C lines 10-21):

  SIMD (single instruction, multiple data) applies one instruction to
  several numbers at once. A v2d, SIMDe's simde__m128d, holds two
  doubles; each position is called a lane, lane 0 the low and lane 1 the
  high double. In the q_c b_c loop the lanes hold two adjacent radial
  shells. In the projection loop they hold two different field pairs:
  each lane is a complete radial sum, visiting the nodes in order.

  simde_mm_fmadd_pd(a, b, c) returns a*b + c in each lane. With an FMA
  instruction (x86 built with FMA support, or arm64 NEON) the product is
  kept exact and only the sum is rounded, like the C function fma(a, b,
  c). Without one, SIMDe's portable code rounds the product and the sum
  separately.
"""

import math

import numpy as np

from pycosmolike.legacy import log, simde
from pycosmolike.legacy.cosmolike import basics

# typedef simde__m128d v2d (C line 22): a 2-element array, for hints.
v2d = np.ndarray


# ---------------------------------------------------------------------------
# Add all cluster spectra to a galaxy/shear covariance calculation.
#
# A normalized cluster window q_c obeys integral q_c dchi = 1. For an
# abundance-selected catalog, q_c is proportional to f_K^2 phi_c n_c:
# shell volume times selection probability times comoving abundance.
# It does not include the cluster bias b_c. Keeping those factors
# separate is essential because a cluster's own mass profile is not
# multiplied by its large-scale bias.
#
# The supported three-dimensional mean model is
#   P_cc' = b_c b_c' P_NL,
#   P_cg  = b_c b_g P_NL,
#   P_cm  = b_c P_NL + P_cm^1h.
# P_cm^1h is the matter of the selected halos themselves: the mean of
# (M/rho_m) u(k|M) over the halos selected into one richness category,
# J01/n in moments_cluster_cov.c. It is the cluster's own mass, not
# matter correlated with it through large-scale structure, so it carries
# no halo bias. See To et al. (2021), arXiv:2008.10757, Secs.
# 4.1.2--4.1.3 and Eqs. 20--21.
# The galaxy model is linear bias on these scales; it has no additional
# cluster-galaxy one-halo term. No claim of a complete joint halo model
# follows from using this mean-spectrum approximation.
#
# Limber projection converts these spectra into angular correlations.
# Only structures at the same distance correlate, and the shell at chi
# supplies each P at k = (ell+1/2)/f_K(chi) and that shell's redshift:
#   C_cc' = integral dchi q_c q_c' b_c b_c' P_NL / f_K^2,
#   C_cg  = integral dchi q_c b_c W_g P_NL / f_K^2,
#   C_cs  = F_ell integral dchi q_c W_s (b_c P_NL + P_cm^1h)/f_K^2.
# Here W_g already contains galaxy bias, W_s is the lensing window,
# and F_ell = sqrt[(ell-1)ell(ell+1)(ell+2)]/(ell+1/2)^2 is the core
# harmonic shear convention: the spin-2 factor that turns the lensing
# potential into shear, divided by the (ell+1/2)^2 with which the Limber
# window W_s turns that potential into convergence. F_ell tends to 1 at
# large ell. Real-space operators need the same extra source conversion
# as the galaxy/shear covariance. Noise is separate.
#
# This boundary takes supplied arrays so selection and numerical tables
# are explicit. It assumes zero IA, magnification and RSD; adding any
# of them requires separate field contributions, not merely changing W_s.
# No data-vector pair cut is imposed. Gaussian covariance can require
# cross-redshift and crossed cluster-source spectra absent from the mean.
# Two exclusive observed categories c != c' still have a nonzero signal
# C_cc' wherever their true-redshift windows overlap, because both trace
# the same matter. Their catalog noise, added elsewhere, is diagonal:
# 1/nbar_c per steradian for c = c' only, since no cluster carries two
# labels. The caller must check the noise-inclusive field matrix and
# final total covariance for positivity; this routine never repairs a
# negative mode.
#
# The calculation has two stages. First enumerate pairs and combine
# q_c with b_c once per shell. Then distribute (ell,pair-group) outputs
# over OpenMP workers. SIMDe integrates two different spectra together,
# sharing matter power and radial measure without changing either sum's
# order. Scratch is grouped, caller inputs are immutable, and no global
# state or lazy table is accessed. Calls at this entry point are serial.
# (C lines 24-80; the Parameters and Output, C lines 82-102, are in the docstring)
# ---------------------------------------------------------------------------
def limber_cluster_cov(nell: int, ell: np.ndarray, nnode: int, distance: np.ndarray, dchi: np.ndarray, nbase: int,
                       nlens: int, base: np.ndarray, ncluster: int, window: np.ndarray, bias: np.ndarray,
                       power: np.ndarray, p1h: np.ndarray, richness: np.ndarray, spectra: np.ndarray) -> None:
    """Project every cluster-base and cluster-cluster pair, including pairs absent from the measured vector. This
    supplied-table boundary reads no global state. Distances use one unit L; windows use L^-1 and power/profile use
    L^3. Inputs and writable output must occupy disjoint memory (header lines 8-12).

    Translates: cosmolike/covariances/spectra_cluster_cov.c#limber_cluster_cov (3ab49b0)

    Parameters (length unit L throughout):
        nell: number of multipoles, >= 1.
        ell: [nell] multipoles, ell >= 2 so that F_ell is real.
        nnode: number of common radial nodes chi_j, >= 1.
        distance: [nnode] f_K(chi_j) in L, positive.
        dchi: [nnode] radial quadrature weights in L, positive.
        nbase: number of galaxy plus source fields.
        nlens: base fields 0..nlens-1 are galaxies, the rest sources.
        base: [nbase][nnode] W_g (bias included) or W_s, in L^-1.
        ncluster: number of observed cluster categories c.
        window: [ncluster][nnode] normalized q_c, in L^-1.
        bias: [ncluster][nnode] selected cluster bias b_c.
        power: [nell][nnode] P_NL at ((ell+1/2)/f_K, z(chi_j)), in L^3.
        p1h: [nrichness][nell][nnode] P_cm^1h at the same points, L^3.
        richness: [ncluster] p1h row of each cluster category.
        spectra: [npair][nell], written (every entry; no catalog noise is included): dimensionless C_ell. Rows
            0..ncluster*nbase-1 hold (cluster, base) pairs, cluster-major. The remaining ncluster*(ncluster+1)/2
            rows hold the cluster upper triangle (0,0),(0,1),...,(1,1),... (header lines 31-33).
    Returns: nothing; the spectra are written into spectra.
    """
    # (C lines 122-131)
    if (nell < 1
            or nnode < 1
            or nbase < 1
            or ncluster < 1
            or nlens < 0
            or nlens > nbase):
        log.log_fatal("limber_cluster_cov needs positive sizes and "
                      "0 <= nlens <= nbase")
        raise SystemExit(1)

    # --- 1. PAIR MAP AND BIASED CLUSTER WINDOWS ---

    # (C lines 135-138)
    ncross = ncluster*nbase
    npair = ncross+ncluster*(ncluster+1)//2
    pairs = basics.malloc2d_int(2, npair)
    weighted = basics.malloc2d(ncluster+1, nnode)

    # The last row holds dchi/f_K^2, common to every spectrum. The other
    # rows hold q_c b_c. These arrays have different physical roles but
    # the same node axis, so one allocation owns their scratch storage.
    # (C lines 140-146)
    measure = weighted[ncluster]
    for node in range(nnode):
        measure[node] = dchi[node]/(distance[node]*distance[node])

    # A matter perturbation delta_m changes the selected cluster density
    # by b_c delta_m, so the large-scale cluster window is q_c b_c.
    # Precompute it because every multipole and every partner field reuses
    # it. One iteration forms q_c b_c of one category at two adjacent
    # shells: SIMD lane 0 holds node and lane 1 node+1, never added. node
    # advances by two; an odd final node takes the scalar branch. Every
    # (cluster, node pair) writes its own entries, so the work is
    # independent across workers.
    # (C lines 148-155)
    # OpenMP: parallel for collapse(2) over (cluster, node), schedule(static) (C line 156)
    for cluster in range(ncluster):
        for node in range(0, nnode, 2):
            # (C lines 159-161)
            q = window[cluster]
            b = bias[cluster]
            qb = weighted[cluster]

            # scalar: for the two shells j = node and j = node+1,
            #   qb[j] = q[j]*b[j];
            # The radial probability q places the catalog in distance; bias b
            # sets its response to matter. SIMD retains one shell in each lane
            # and performs the same single rounded product, so each lane equals
            # the scalar result bitwise.
            # (C lines 163-169)
            if node+1 < nnode:
                # loadu puts q[node] = q_c(chi_node) in lane 0 and q[node+1] in
                # lane 1. It requires no vector-aligned address, but both
                # elements must exist, which node+1 < nnode guarantees.
                # (C lines 170-173)
                vwindow = simde.simde_mm_loadu_pd(q[node:])

                # loadu puts b[node] = b_c(chi_node) in lane 0 and b[node+1] in
                # lane 1: the bias at the same shells, in the same lane order.
                # (C lines 175-177)
                vbias = simde.simde_mm_loadu_pd(b[node:])

                # mul_pd multiplies lane by lane: q_c b_c at shell node (lane 0)
                # and at node+1 (lane 1). No product mixes two shells.
                # (C lines 179-181)
                vweighted = simde.simde_mm_mul_pd(vwindow, vbias)

                # storeu writes lane 0 to qb[node] and lane 1 to qb[node+1] in
                # the scratch row weighted[cluster]; no alignment is required.
                # (C lines 183-185)
                simde.simde_mm_storeu_pd(qb[node:], vweighted)
            else:
                # The unmatched final shell (node = nnode-1) uses the same one
                # multiplication.
                # (C lines 186-190)
                qb[node] = q[node]*b[node]

    # Every cluster is paired with every galaxy and source. Indexing the
    # right side by nbase+cluster distinguishes cluster-cluster pairs.
    # pairs[0][p] is the left cluster category of output row p, and
    # pairs[1][p] its partner: a base field below nbase, or nbase plus a
    # cluster category. The order is the output row order of the header.
    # (C lines 194-213)
    pair = 0
    for cluster in range(ncluster):
        for field in range(nbase):
            pairs[0][pair] = cluster
            pairs[1][pair] = field
            pair += 1
    for first in range(ncluster):
        for second in range(first, ncluster):
            pairs[0][pair] = first
            pairs[1][pair] = nbase+second
            pair += 1

    # --- 2. COMMON-SHELL INTEGRALS FOR EVERY PAIR AND MULTIPOLE ---

    # In Limber's approximation each shell supplies correlations of
    # structures at the same distance: the shell at chi contributes its
    # two field windows times the 3D power at k = (ell+1/2)/f_K(chi),
    # weighted by the measure dchi/f_K^2. The large-scale term uses
    # q_c b_c P for every pair. Only a source partner receives the
    # cluster's own mass-profile term q_c P_cm^1h.
    #
    # One iteration computes the spectra of two consecutive pairs at one
    # multipole: first_pair in SIMD lane 0 and next_pair in lane 1. Each
    # lane is a complete radial sum over all nodes in increasing order;
    # the two lanes are never added. first_pair advances by two. When npair
    # is odd, the last iteration repeats pair npair-1 in lane 1, and that
    # duplicate is discarded when storing. Collapse both output indices so
    # a short multipole array still offers enough independent spectra for
    # eight workers. Neither threads nor lanes share a reduction, so the
    # result does not depend on the thread count.
    # (C lines 217-232)
    # OpenMP: parallel for collapse(2) over (index, first_pair), schedule(static) (C line 233)
    for index in range(nell):
        for first_pair in range(0, npair, 2):
            # Lane 1's pair: the next row, or a repeat of the last row when
            # first_pair is already the final pair of an odd npair.
            # (C lines 236-245)
            next_pair = first_pair+1 if first_pair+1 < npair else npair-1
            pair_id = [first_pair, next_pair]
            q = [None, None]          # unbiased left cluster windows
            qb = [None, None]         # biased left cluster windows
            right = [None, None]      # partner windows, including its bias
            own = [None, None]        # one-halo profile, or NULL for density
            factor = np.zeros(2)      # shear transfer, or unity for density
            pk = power[index]

            # Fix each lane's physical role before visiting shells. A cluster
            # partner (field >= nbase) reads q_c' b_c'; a galaxy reads its
            # biased W_g; a source (nlens <= field < nbase) reads W_s and
            # additionally receives the selected halo's profile P_cm^1h of the
            # left cluster's richness row and the shear factor F_ell.
            # (C lines 247-271)
            for lane in range(2):
                left = pairs[0][pair_id[lane]]
                field = pairs[1][pair_id[lane]]
                q[lane] = window[left]
                qb[lane] = weighted[left]
                own[lane] = None
                factor[lane] = 1.0
                if field >= nbase:
                    right[lane] = weighted[field-nbase]
                else:
                    right[lane] = base[field]
                    if field >= nlens:
                        l = ell[index]
                        shifted = l+0.5
                        own[lane] = p1h[richness[left]][index]
                        factor[lane] = (math.sqrt((l-1.0)*l*(l+1.0)*(l+2.0))
                                        / (shifted*shifted))

            # Explicit row pointers keep the node loop free of pointer-array
            # lookups. restrict promises that no pointer used in this iteration
            # modifies these rows. The node loop only reads them; the single
            # write per lane, to the output after the loop, touches disjoint
            # memory.
            # (C lines 273-285)
            q0 = q[0]
            q1 = q[1]
            qb0 = qb[0]
            qb1 = qb[1]
            right0 = right[0]
            right1 = right[1]
            own0 = own[0]
            own1 = own[1]

            # scalar: for either pair lane s = 0, 1 (each line rounds once;
            # only the fma is fused),
            #   total = 0;
            #   for (int node=0; node<nnode; node++) {
            #     halo = own[s] == NULL ? 0 : own[s][node];
            #     large = qb[s][node]*pk[node];
            #     one_halo = q[s][node]*halo;
            #     left = large+one_halo;
            #     product = left*right[s][node];
            #     total = fma(product, measure[node], total);
            #   }
            #   spectra[pair_id[s]][index] = factor[s]*total;
            # The halo's own mass contributes only for source partners. Its
            # weight is q, while the correlated matter term has weight q*b.
            # SIMD carries the two projected spectra in distinct lanes; the
            # shear conversion factor is applied when storing the results.
            # setzero sets both lanes to 0.0: lane 0 starts the integral of
            # first_pair and lane 1 that of next_pair. It does not mix lanes.
            # (C lines 287-305)
            vtotal = simde.simde_mm_setzero_pd()

            # One node adds one shell's contribution, multiplied by its measure
            # dchi/f_K^2, to each lane's sum. Radial order is fixed for each
            # sum, so changing the thread count cannot change the order of
            # floating-point additions.
            # (C lines 307-311)
            for node in range(nnode):
                # scalar: halo = own[s] == NULL ? 0 : own[s][node]. A density
                # partner has no own-profile term; a source partner reads
                # P_cm^1h of its lane's cluster category at this shell.
                # (C lines 312-316)
                halo0 = 0.0 if own0 is None else own0[node]
                halo1 = 0.0 if own1 is None else own1[node]

                # scalar: large = qb[s][node]*pk[node]

                # set_pd(high, low) takes the high lane first: lane 0 gets
                # qb0[node], the q_c b_c of first_pair's cluster at this shell,
                # and lane 1 gets qb1[node], that of next_pair's cluster.
                # (C lines 318-323)
                vbiased = simde.simde_mm_set_pd(qb1[node], qb0[node])

                # set1 copies pk[node] = P_NL((ell+1/2)/f_K, z) of this shell
                # into both lanes: both pairs sample the same matter power.
                # (C lines 325-327)
                vpower = simde.simde_mm_set1_pd(pk[node])

                # mul_pd, lane by lane: q_c b_c P_NL, the large-scale cluster
                # amplitude of each pair, rounded once.
                # (C lines 329-331)
                vlarge = simde.simde_mm_mul_pd(vbiased, vpower)

                # scalar: one_halo = q[s][node]*halo

                # set_pd(high, low): lane 0 gets q0[node] and lane 1 q1[node],
                # the unbiased windows q_c of the two pairs' clusters.
                # (C lines 333-337)
                vwindow = simde.simde_mm_set_pd(q1[node], q0[node])

                # set_pd(high, low): lane 0 gets halo0 and lane 1 halo1. Density
                # partners have zero here. Source partners receive their selected
                # richness profile, which can differ between the lanes.
                # (C lines 339-342)
                vprofile = simde.simde_mm_set_pd(halo1, halo0)

                # mul_pd, lane by lane: q_c P_cm^1h. The cluster's own mass is
                # weighted by q_c, without b_c; it is zero for density partners.
                # (C lines 344-346)
                vhalo = simde.simde_mm_mul_pd(vwindow, vprofile)

                # scalar: left = large+one_halo

                # add_pd, lane by lane: q_c (b_c P_NL + P_cm^1h), the one-halo
                # and biased matter terms of each pair added within that pair
                # only, rounded once.
                # (C lines 348-353)
                vleft = simde.simde_mm_add_pd(vlarge, vhalo)

                # scalar: product = left*right[s][node]

                # set_pd(high, low): lane 0 gets right0[node] and lane 1
                # right1[node], each pair's partner window at this shell:
                # q_c' b_c' for a cluster, W_g for a galaxy, W_s for a source.
                # There is no product between different field pairs or
                # different distances.
                # (C lines 355-362)
                vright = simde.simde_mm_set_pd(right1[node], right0[node])

                # mul_pd: each cluster amplitude times its own partner window,
                # rounded once.
                # (C lines 364-366)
                vproduct = simde.simde_mm_mul_pd(vleft, vright)

                # scalar: total = fma(product, measure[node], total)

                # set1 copies measure[node] = dchi/f_K^2 of this shell into both
                # lanes; the two pairs share this positive Limber measure.
                # (C lines 368-372)
                vmeasure = simde.simde_mm_set1_pd(measure[node])

                # fmadd_pd(a, b, c) = a*b + c: lane s becomes total_s =
                # fma(product_s, measure[node], total_s). Each lane adds this
                # shell to its own pair's integral, rounded once with an FMA
                # instruction (see the note at v2d). Radial summation order is
                # unchanged.
                # (C lines 374-379)
                vtotal = simde.simde_mm_fmadd_pd(vproduct, vmeasure, vtotal)

            # one integrated scalar per lane (C line 382)
            result = np.zeros(2)

            # storeu copies lane 0, the integral of first_pair, to result[0]
            # and lane 1, that of next_pair, to result[1]. It accepts an
            # ordinary stack array without a vector-alignment requirement.
            # (C lines 384-387)
            simde.simde_mm_storeu_pd(result, vtotal)

            # Apply each pair's transfer factor, F_ell for a source partner and
            # 1 otherwise, and store. When npair is odd the final group has
            # next_pair = first_pair; skipping lane 1 then discards that
            # duplicate instead of writing a nonexistent row.
            # (C lines 389-396)
            spectra[first_pair][index] = factor[0]*result[0]
            if first_pair+1 < npair:
                spectra[first_pair+1][index] = factor[1]*result[1]

    # free(weighted), free(pairs): nothing in Python (C lines 400-401).
    weighted = None
    pairs = None
