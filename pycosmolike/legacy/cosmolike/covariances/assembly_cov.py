"""The assembly of whole covariance matrices from the building blocks of gaussian_cov: the Gaussian matrix of every
measured pair of catalogs, in angular bins or Fourier bands, and the connected (trispectrum) matrix, projected from
radial nodes with the catalogs' windows.

Translates cosmolike/covariances/assembly_cov.c and its header assembly_cov.h (cocoa-cosmolike-core, 3ab49b0). The
header declares only the two functions (with C linkage); its shared contract (header lines 8-17, 35-37) is in the
docstrings. The SIMDe vectors (simde__m128d, two doubles) go through `simde.py` by the C names; the OpenMP pragmas
are comments, and the loops run in order, each "worker's private scratch" allocated once. C's pointer tables
(`const double* const*`) are 2D arrays or lists of rows; `kernels+p*nbin` is the view `kernels[p*nbin:]`.
"""

import math

import numpy as np

from pycosmolike.legacy import log, simde
from pycosmolike.legacy.cosmolike import basics
from pycosmolike.legacy.cosmolike.covariances import gaussian_cov


# ---------------------------------------------------------------------------
# Assemble the Gaussian covariance of every measured pair of catalogs.
#
# PHYSICAL DERIVATION & LOGIC FLOW
# A measured spectrum AB correlates with CD through two Wick contractions:
# C_AC*C_BD + C_AD*C_BC. The internal spectra include every catalog pair,
# even a pair excluded from the measured data vector. Independent catalog
# noise enters a crossed spectrum only when its two field IDs coincide.
# For observables r = AB and s = CD, gaussian_wick_cov returns
#
#   G_rs(ell) = [(C_AC+N_AC)(C_BD+N_BD) + (C_AD+N_AD)(C_BC+N_BC)]
#               / [(2 ell+1) fsky],       fsky = area_sr/(4 pi),
#
# diagonal in ell: in this approximation different multipoles do not
# couple. A measured row is linear in its spectrum,
# x_(r,i) = sum_ell K_(p_r,i)(ell) C_AB(ell), with K the bin operator of
# the probe p_r of observable r. The covariance is therefore the
# both-sides contraction (gaussian_project_cov)
#
#   Cov[(r,i),(s,j)] = sum_ell K_(p_r,i)(ell) G_rs(ell) K_(p_s,j)(ell),
#
# which is O_r G_rs O_s^T with a diagonal G_rs.
#
# Each bin operator averages the harmonic covariance into an angular bin
# or a Fourier band. In real space the white-noise tail extends beyond any
# finite ell_max: integrate signal and mixed noise here, then add the exact
# pure-noise pair-count expression on equal bins (gaussian_noise_pair_cov).
# A Fourier band has finite support and includes all three terms in its
# harmonic integral. For xi+ and xi- the B-mode Wick term is added with
# sign +1 for equal probes and -1 for xi+ with xi-.
#
# WORK OWNERSHIP AND THREADS
# A task owns an observable block (r <= s) and its transpose. One OpenMP
# team shares the flat task list; each worker reuses private scratch.
# Inside that active team the helpers find omp_in_parallel() true and
# start no nested team, so the calling worker computes its whole block.
# The C projection retains its SIMD arithmetic and ordered multipole sums,
# irrespective of the team size. With one observable the if clause leaves
# the region inactive (one thread); omp_in_parallel() is then false and
# the helpers distribute multipoles and bins themselves. No kernel,
# covariance formula or task loop lives in the interfaces.
#
# Inputs use the units and row shapes in assembly_cov.h. The output has
# observable first, bin second (row r*nbin + i), and is overwritten in
# full. Both triangles receive the same number, without averaging or
# repairing eigenvalues.
# ---------------------------------------------------------------------------
def gaussian_matrix_cov(nell: int, nfield: int, nobs: int, nbin: int, rows: np.ndarray, spectra: np.ndarray,
                        b_spectra: np.ndarray | None, noise: np.ndarray, kernels: np.ndarray, ell_min: int,
                        area_sr: float, pair_area: np.ndarray | None, realspace: int,
                        output: np.ndarray) -> None:
    """The Gaussian covariance matrix of all measured catalog pairs: for each observable block (r <= s), the Wick
    covariance G_rs(ell) projected on both sides by the bin operators, plus, in real space, the exact pair-count
    pure noise on equal bins and, for xi+-, the signed B-mode Wick term.

    Translates: cosmolike/covariances/assembly_cov.c#gaussian_matrix_cov (3ab49b0)

    Header (lines 14-17): Cov[(r,i),(s,j)] = sum_ell K_(p_r,i)(ell) G_rs(ell) K_(p_s,j)(ell), plus exact pair-count
    pure noise on equal real-space bins; realspace = 1 selects that split, 0 means Fourier bands, which keep all
    noise in the harmonic sum; fsky = area_sr/(4 pi).

    Parameters:
        nell: the number of consecutive integer multipoles.
        nfield: the number of lens plus source catalogs.
        nobs: the number of measured catalog pairs.
        nbin: the number of angular or Fourier bins.
        rows: int, flat [nobs*3], (probe, A, B) of each observable.
        spectra: [nfield*nfield][nell], the signal spectra of every catalog pair.
        b_spectra: [nfield*nfield][nell], the optional BB rows; None for E only.
        noise: [nfield], the white-noise powers.
        kernels: [4*nbin][nell] (real space) or [nbin][nell] (Fourier), the bin operators.
        ell_min: the first input multipole.
        area_sr: the common footprint area, in sr.
        pair_area: [nbin], the pair areas in sr^2; None for Fourier.
        realspace: 1 for the exact real-space pure noise, 0 for Fourier bands.
        output: [nobs*nbin][nobs*nbin], written in full.
    Returns: nothing; the matrix is written into output.
    """
    # Invalid sizes stop the program (C lines 74-80).
    if (nell < 1
            or nfield < 1
            or nobs < 1
            or nbin < 1):
        log.log_fatal("gaussian_matrix_cov needs positive axis lengths")
        raise SystemExit(1)

    # --- 1. ENUMERATE DISTINCT OBSERVABLE BLOCKS ---

    # Cov(AB,CD)=Cov(CD,AB), so only blocks with first <= second are
    # computed. The flat list holds (first, second) in tasks[2*task] and
    # tasks[2*task+1]. A flat triangle gives each worker similar numbers of
    # blocks; a loop over triangular rows would be unbalanced.
    # The task list (C lines 82-90).
    ntask = nobs*(nobs+1)//2  # distinct observable pairs
    tasks = np.empty(2*ntask, dtype=np.int32)  # two row IDs per task
    task = 0  # next unfilled task

    # The upper triangle of observable pairs, in row order (C lines 92-98).
    for first in range(nobs):
        for second in range(first, nobs):
            tasks[2*task] = first
            tasks[2*task+1] = second
            task += 1

    # --- 2. PROJECT COMPLETE BLOCKS WITH PRIVATE SCRATCH ---

    # Every task reads the same spectra/operators but writes disjoint cells:
    # its block and that block's transpose. Keeping a complete ell sum on one
    # worker makes results independent of thread count. For a single
    # observable the if clause leaves this region inactive, and C
    # parallelizes its bins instead. Each worker's private scratch, reused by
    # all its tasks: harmonics[0] (alias harmonic) holds the E-mode, later
    # combined, G(ell), and harmonics[1] the B-mode G(ell); weighted holds
    # K_left*G of one block; block holds the projected nbin-by-nbin result.
    # OpenMP: parallel if(nobs > 1) (C line 110); the scratch below is each worker's private copy.
    # The worker's scratch (C lines 112-115).
    harmonics = basics.malloc2d(2, nell)  # E and B Wick power
    harmonic = harmonics[0]  # combined angular covariance
    weighted = basics.malloc2d(nbin, nell)  # left times power
    block = basics.malloc2d(nbin, nbin)  # one projected block

    # OpenMP: for over index, schedule(static) (C line 117)
    for index in range(ntask):
        # The block's two observables, their catalogs, their operators, and the noise of the Wick pairings
        # (C lines 119-140).
        first = int(tasks[2*index])  # left observable
        second = int(tasks[2*index+1])  # right observable
        a = int(rows[3*first+1])  # first field of AB
        b = int(rows[3*first+2])  # second field of AB
        c = int(rows[3*second+1])  # first field of CD
        d = int(rows[3*second+2])  # second field of CD
        left_probe = int(rows[3*first]) if realspace else 0  # operator role
        right_probe = int(rows[3*second]) if realspace else 0  # role for CD
        fields = np.array([a, b, c, d], dtype=np.int32)  # pure-noise catalog IDs
        noise_ab = np.array([noise[a], noise[b]])  # AB white powers
        cross_noise = np.array([  # AC,BD,AD,BC in Wick order
            noise[a] if a == c else 0.0,
            noise[b] if b == d else 0.0,
            noise[a] if a == d else 0.0,
            noise[b] if b == c else 0.0
        ])
        cross = [  # contiguous ell rows, without copying
            spectra[a*nfield+c],
            spectra[b*nfield+d],
            spectra[a*nfield+d],
            spectra[b*nfield+c]
        ]

        # G_rs(ell) of the E modes (or scalar fields) into harmonic, with
        # fsky = area_sr/(4 pi). The flag !realspace keeps the pure-noise
        # product NN only for Fourier bands; real space adds it below from
        # pair counts.
        # The E-mode Wick covariance (C lines 142-147).
        gaussian_cov.gaussian_wick_cov(ell_min, nell, area_sr/(4.0*math.pi), cross,
                                       cross_noise, int(not realspace), harmonic)
        if (realspace
                and b_spectra is not None
                and left_probe <= gaussian_cov.XI_MINUS_COV
                and right_probe <= gaussian_cov.XI_MINUS_COV):
            # xi+ measures EE+BB; xi- measures EE-BB. With parity-symmetric
            # fields EB vanishes, so their Gaussian covariances add with the
            # product of these signs: G^EE + sign*G^BB, with sign = +1 for
            # equal probes and -1 for xi+ with xi-. Shape-noise BB*BB is
            # already included in the analytic pair term below: add only BB
            # signal and B-noise, the C^BB C^BB and mixed C^BB N terms (flag 0
            # omits NN). Shape noise is the same for E and B modes, so
            # cross_noise serves both calls.
            # Question (see the page, question 1): the B-mode term is added only in real space, not for Fourier
            # bands of C^ee.
            # The B-mode Wick covariance and its sign (C lines 148-168).
            cross_b = [
                b_spectra[a*nfield+c],
                b_spectra[b*nfield+d],
                b_spectra[a*nfield+d],
                b_spectra[b*nfield+c]
            ]
            gaussian_cov.gaussian_wick_cov(ell_min, nell, area_sr/(4.0*math.pi), cross_b,
                                           cross_noise, 0, harmonics[1])
            sign = 1.0 if left_probe == right_probe else -1.0

            # scalar: for (int ell=0; ell<nell; ell++) {
            #           harmonic[ell] += sign*harmonics[1][ell];
            #         }
            # Here ell is a column index: column ell holds multipole
            # ell_min+ell. sign is +1 or -1, so sign*G^BB is exact and the
            # addition is the only rounding; fused or not, the scalar tail gives
            # the same double as the vector lanes. SIMD handles adjacent
            # multipoles, without changing either Wick contraction: lane 0 and
            # lane 1 are separate columns, never added to each other.

            # vsign = [sign, sign]: set1 copies the xi sign product into both
            # lanes.
            # The sign in both lanes (C lines 170-182).
            vsign = simde.simde_mm_set1_pd(sign)

            # Two adjacent columns per step while both exist (ell+1 < nell);
            # an odd nell leaves one column for the scalar remainder below.
            # The signed sum, two columns at a time; ell carries on past the loop (C lines 184-208).
            ell = 0
            while ell+1 < nell:
                # ve = [G^EE at column ell, at column ell+1]: loadu reads
                # harmonic[ell] and harmonic[ell+1] from ordinary storage.
                ve = simde.simde_mm_loadu_pd(harmonic[ell:])

                # vb = [G^BB at column ell, at ell+1]: load harmonics[1][ell] and
                # harmonics[1][ell+1] into matching lanes (loadu).
                vb = simde.simde_mm_loadu_pd(harmonics[1][ell:])

                # vchange = sign*G^BB: mul applies the xi sign to each B
                # contribution independently; a product with +1 or -1 is exact.
                vchange = simde.simde_mm_mul_pd(vsign, vb)

                # vtotal = G^EE + sign*G^BB: add combines E and signed B without
                # mixing the two multipoles, one rounding per lane.
                vtotal = simde.simde_mm_add_pd(ve, vchange)

                # storeu writes lane 0 to harmonic[ell] and lane 1 to
                # harmonic[ell+1], the harmonic projection input; no vector
                # alignment is needed.
                simde.simde_mm_storeu_pd(harmonic[ell:], vtotal)
                ell += 2

            # scalar remainder: the last column of an odd nell.
            # (C lines 210-213)
            if ell < nell:
                harmonic[ell] += sign*harmonics[1][ell]

        # Both-sides contraction of this block (gaussian_project_cov):
        # block[i][j] = sum_ell K_left[i][ell] G(ell) K_right[j][ell], with K
        # the operator rows of each observable's probe (kernels+probe*nbin;
        # probe 0 for Fourier bands). weighted is this worker's K_left*G
        # scratch. Inside the team the helper runs on this worker alone and
        # sums each entry in increasing ell.
        # The projection (C lines 216-223).
        gaussian_cov.gaussian_project_cov(nbin, nbin, nell, kernels[left_probe*nbin:],
                                          kernels[right_probe*nbin:], harmonic, weighted, block)

        if realspace:
            # Distinct angular bins do not share pure pair noise. Its diagonal
            # includes the entire white tail, rather than truncating at ell_max.
            # gaussian_noise_pair_cov returns the exact pair-count value, zero
            # unless the probes and catalogs match.
            # The pure pair noise on the block's diagonal (C lines 225-234).
            for bin in range(nbin):
                block[bin, bin] += gaussian_cov.gaussian_noise_pair_cov(
                    left_probe, right_probe, fields, noise_ab, pair_area[bin])

        # Copy the block to rows first*nbin+left and columns
        # second*nbin+right, and mirror it into the transpose. A diagonal
        # observable block needs only its bin triangle: it is symmetric
        # mathematically, but block[left][right] and block[right][left] round
        # their products differently. Choose that triangle explicitly, so
        # reversed products never overwrite it. Only this task writes these
        # cells.
        # The block and its mirror into the output (C lines 236-251).
        for left in range(nbin):
            start = left if first == second else 0  # distinct bin pair
            for right in range(start, nbin):
                i = first*nbin+left  # complete matrix row
                j = second*nbin+right  # complete matrix column
                output[i][j] = block[left, right]
                output[j][i] = block[left, right]

    # The worker's scratch released, then the task list (C lines 253-257).
    # free(harmonics): nothing in Python
    harmonics = None
    # free(weighted): nothing in Python
    weighted = None
    # free(block): nothing in Python
    block = None
    # free(tasks): nothing in Python
    tasks = None


# ---------------------------------------------------------------------------
# Add catalog windows to the angularly projected matter trispectrum.
#
# Observable r measures fields A,B and carries W_r=W_A*W_B in each radial
# shell. The connected covariance after the angular transforms is
#
#   C[(r,i),(s,j)] = sum_node W_r W_s T[p_r*nbin+i,p_s*nbin+j] measure.
#
# T is common to all catalog pairs with the same probe IDs and angular
# bins. Compute measure*T once for that angular block, then integrate all
# its catalog combinations using the existing SIMD projection. The measure
# contains dchi/(area*f_K^6). No abundance or bias approximation is added;
# the windows carry any linear bias. For one angular block this is
# W_p diag(measure*T) W_q^T: the same both-sides contraction as the
# Gaussian case, with radial nodes in place of multipoles and catalog
# windows in place of bin operators.
#
# Only blocks with left probe <= right probe, and left bin <= right bin
# for equal probes, are computed; their transposes fill the rest. The
# projected table is read only in those blocks, so it must be symmetric
# under exchanging its two transform indices, as T(k1,k2) is.
#
# Probe groups preserve input catalog order. Each task owns its block and
# transpose; round-robin static scheduling balances groups of unequal size
# over the OpenMP team. Inside the team the projection helper starts no
# nested team (omp_in_parallel), so every radial sum stays on one worker
# and retains the C kernel's order. With a single task the region is
# inactive and the helper parallelizes itself. Signed trispectra remain
# signed. Inputs are read-only and output is fully overwritten, with the
# row shapes and physical units in assembly_cov.h.
# ---------------------------------------------------------------------------
def connected_matrix_cov(nobs: int, nbin: int, nnode: int, probes: np.ndarray, pair_window: np.ndarray,
                         projected: np.ndarray, measure: np.ndarray, output: np.ndarray) -> None:
    """The connected (trispectrum) covariance matrix: for each pair of probes and angular bins, measure*T at the
    radial nodes, contracted on both sides with the pair windows W_A*W_B of all catalog pairs of the two probes.

    Translates: cosmolike/covariances/assembly_cov.c#connected_matrix_cov (3ab49b0)

    Header (lines 35-37): C[(r,i),(s,j)] = sum_node W_r W_s T[p_r*nbin+i][p_s*nbin+j] measure, with W_r = W_A*W_B of
    observable r and T the angularly projected matter trispectrum, read only where p_r <= p_s (i <= j if
    p_r = p_s).

    Parameters:
        nobs: the number of measured catalog pairs.
        nbin: the number of bins for each observable.
        nnode: the number of radial integration nodes.
        probes: int [nobs], the statistic IDs 0..3.
        pair_window: [nobs][nnode], W_A*W_B.
        projected: [(4*nbin)^2][nnode], the matter T.
        measure: [nnode], dchi/(area*f_K^6).
        output: [nobs*nbin][nobs*nbin], written in full.
    Returns: nothing; the matrix is written into output.
    """
    # Invalid sizes stop the program (C lines 302-307).
    if (nobs < 1
            or nbin < 1
            or nnode < 1):
        log.log_fatal("connected_matrix_cov needs positive axis lengths")
        raise SystemExit(1)

    # --- 1. GROUP CATALOG PAIRS BY THEIR MEASUREMENT OPERATOR ---

    # The four probes have different spin kernels. Within a probe, all
    # catalogs share one transformed matter function. Store their row IDs
    # and borrow their radial windows; no numerical table is duplicated.
    # Slot probe*nobs+k holds the k-th observable of that probe, in input
    # order: groups[] has its row ID and windows[] its W_A*W_B row.
    # The group tables (C lines 309-319).
    counts = np.zeros(4, dtype=np.int32)  # number of catalog pairs in each probe
    groups = np.empty(4*nobs, dtype=np.int32)  # IDs within groups
    windows = np.full(4*nobs, None, dtype=object)
    largest = 0  # maximum number of catalog pairs in one group

    # Each observable into its probe's group (C lines 321-333).
    for row in range(nobs):
        probe = int(probes[row])  # statistic assigned to this catalog pair
        if (probe < gaussian_cov.XI_PLUS_COV
                or probe > gaussian_cov.W_THETA_COV):
            log.log_fatal("connected_matrix_cov: probe %d is outside 0..3", probe)
            raise SystemExit(1)
        slot = probe*nobs+int(counts[probe])  # next entry in its group
        groups[slot] = row
        windows[slot] = pair_window[row]
        counts[probe] += 1
        if counts[probe] > largest: largest = int(counts[probe])

    # --- 2. ENUMERATE DISTINCT PAIRS OF ANGULAR BINS AND PROBES ---

    # Equal probes need only the bin triangle. Different probes need every
    # bin pairing; swapping both observables supplies the transpose later.
    # At most 10 probe pairs times nbin*nbin bin pairs, four ints each,
    # bound the allocation. Probes without catalogs produce no tasks.
    # The task list (C lines 335-358).
    tasks = np.empty(40*nbin*nbin, dtype=np.int32)  # p,q,i,j per task
    ntask = 0  # filled entries of this upper-bound allocation
    for left in range(4):
        if counts[left] == 0: continue
        for right in range(left, 4):
            if counts[right] == 0: continue
            for first in range(nbin):
                start = first if left == right else 0  # first distinct bin
                for second in range(start, nbin):
                    tasks[4*ntask] = left
                    tasks[4*ntask+1] = right
                    tasks[4*ntask+2] = first
                    tasks[4*ntask+3] = second
                    ntask += 1

    # --- 3. INTEGRATE EACH ANGULAR BLOCK OVER ALL ITS CATALOG PAIRS ---

    # A worker receives whole blocks with private radial weights and matrix
    # scratch: weight holds measure*T at each node, weighted the left
    # windows times weight, and block one catalog block. One team serves all
    # blocks instead of one parallel region per small projection.
    # schedule(static, 1) deals tasks round-robin, task k to worker k modulo
    # the team size, spreading probe groups of very different catalog counts
    # over all workers. SIMD prepares two independent shells; the projection
    # still sums them in the established order and never divides a sum
    # among workers.
    # OpenMP: parallel if(ntask > 1) (C line 371); the scratch below is each worker's private copy.
    # The worker's scratch (C lines 373-375).
    weight = np.empty(nnode)  # measure*T
    weighted = basics.malloc2d(largest, nnode)  # weighted W
    block = basics.malloc2d(largest, largest)  # catalog block

    # OpenMP: for over task, schedule(static, 1) (C line 377)
    for task in range(ntask):
        # The block's probes, bins, and matter row (C lines 379-385).
        left = int(tasks[4*task])  # left probe
        right = int(tasks[4*task+1])  # right probe
        first = int(tasks[4*task+2])  # left angular bin
        second = int(tasks[4*task+3])  # right angular bin
        i = left*nbin+first  # combined left transform index
        j = right*nbin+second  # combined right transform index
        matter = projected[i*(4*nbin)+j]  # T at radial nodes

        # scalar: for (int n=0; n<nnode; n++) {
        #           weight[n] = measure[n]*matter[n];
        #         }
        # weight[n] is the radial integrand shared by every catalog pair of
        # this angular block. SIMD puts shells n and n+1 in separate lanes
        # (positions) of one two-double register while both exist; an odd
        # nnode leaves one shell for the scalar remainder. These products
        # prepare the radial integrand, each rounded once as in the scalar
        # line; they do not add the shells or change their later summation
        # order.
        # The radial weights, two shells at a time; node carries on past the loop (C lines 387-416).
        node = 0  # first shell not yet weighted
        while node+1 < nnode:
            # vm = [measure[node], measure[node+1]], the radial measures of the
            # two shells in low/high lanes. loadu accepts an ordinary double
            # address without requiring 16-byte alignment.
            vm = simde.simde_mm_loadu_pd(measure[node:])

            # vt = [matter[node], matter[node+1]]: T of this angular block at
            # the same two shells, preserving lane correspondence (loadu).
            vt = simde.simde_mm_loadu_pd(matter[node:])

            # Multiply within each lane, one rounding per product:
            # vw = [measure[n]*T[n], measure[n+1]*T[n+1]] with n = node.
            vw = simde.simde_mm_mul_pd(vm, vt)

            # Write lane 0 to weight[node] and lane 1 to weight[node+1], this
            # worker's integrand row. storeu has the same relaxed alignment
            # rule and preserves lane order.
            simde.simde_mm_storeu_pd(weight[node:], vw)
            node += 2

        # scalar remainder: the last shell of an odd nnode.
        # (C lines 418-421)
        if node < nnode:
            weight[node] = measure[node]*matter[node]

        # Both-sides contraction over catalogs (gaussian_project_cov):
        # block[a][b] = sum_node W_a weight W_b for left catalog pair a of
        # probe left and right pair b of probe right, that is
        # W_p diag(weight) W_q^T. Inside the team the helper runs on this
        # worker alone and sums the nodes in increasing order.
        # The projection (C lines 423-429).
        gaussian_cov.gaussian_project_cov(int(counts[left]), int(counts[right]), nnode,
                                          windows[left*nobs:], windows[right*nobs:], weight, weighted, block)

        # On a diagonal angular block only one catalog triangle is distinct.
        # Other blocks retain all pairings. Mirror rather than averaging:
        # row groups[left*nobs+a]*nbin+first and column
        # groups[right*nobs+b]*nbin+second receive block[a][b], and so does
        # the transposed cell. Each cell belongs to exactly one task.
        # The block and its mirror into the output (C lines 431-446).
        diagonal = (left == right
                    and first == second)  # same statistic and bin
        for a in range(counts[left]):
            start = a if diagonal else 0  # first distinct catalog partner
            for b in range(start, counts[right]):
                row = int(groups[left*nobs+a])*nbin+first  # matrix row
                col = int(groups[right*nobs+b])*nbin+second  # matrix column
                output[row][col] = block[a, b]
                output[col][row] = block[a, b]

    # The worker's scratch released, then the tables (C lines 448-454).
    # free(weight): nothing in Python
    weight = None
    # free(weighted): nothing in Python
    weighted = None
    # free(block): nothing in Python
    block = None
    # free(tasks): nothing in Python
    tasks = None
    # free(groups): nothing in Python
    groups = None
    # free(windows): nothing in Python
    windows = None
