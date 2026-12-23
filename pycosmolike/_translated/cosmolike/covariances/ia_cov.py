"""The TATT completion of the Gaussian covariance's Limber spectra: the intrinsic-alignment terms beyond NLA, added
to the E spectra of every source-source and lens-source pair, and the B spectra of the source pairs, from the core's
FAST-PT one-loop table.

Translates cosmolike/covariances/ia_cov.c and its header ia_cov.h (cocoa-cosmolike-core, 3ab49b0). The header
declares only the one function (with C linkage) and includes spectra_cov.h for `struct radial_cov` (in
`spectra_cov.py`); its contract (header lines 8-13) is in the docstring. The SIMDe vectors (v2d, two doubles) go
through `simde.py` by the C names; the OpenMP pragmas are comments, and the loops run in order. C's pointer tables
(`double* const* ee`) are 2D arrays or lists of rows.
"""

import math

import numpy as np

from pycosmolike._translated.lib import log
from pycosmolike._translated.cosmolike import IA
from pycosmolike._translated.cosmolike import basics
from pycosmolike._translated.cosmolike import cosmo3D
from pycosmolike._translated.cosmolike import pt_cfastpt
from pycosmolike._translated.cosmolike import structs
from pycosmolike.kernels.covariance import _tatt_loop_rows_nb, _tatt_spectra_cov_nb
from pycosmolike.support import accel


# SIMD vocabulary. A v2d holds two doubles side by side, in positions
# called lanes 0 and 1, and every call below acts on each lane separately.
# Here lane 0 carries the E-mode integral of one field pair and lane 1 its
# B-mode integral. simde_mm_setzero_pd() sets both lanes to 0.0;
# simde_mm_set1_pd(x) copies x into both; simde_mm_set_pd(high, low) puts
# low in lane 0 and high in lane 1. simde_mm_fmadd_pd(a, b, c) returns
# a*b + c in each lane, rounded once where the processor has a fused
# instruction (NEON on arm64, FMA-enabled x86) and twice otherwise.
# simde_mm_storeu_pd(p, v) writes lane 0 to p[0] and lane 1 to p[1]; the
# address p need not be a multiple of 16 bytes.
# typedef simde__m128d v2d (C line 24): an alias of a 2-element array, for hints.
v2d = np.ndarray


# ---------------------------------------------------------------------------
# Complete the Gaussian spectra with tidal alignment and tidal torquing.
#
# The tidal alignment and tidal torquing model (TATT; Blazek et al.,
# arXiv:1708.09247) expands the intrinsic shape of a source in the tidal
# field s_ij, the matter density delta and their products. With the core's
# positive amplitudes (IA.c)
#
#   C1   = IA_A1_Z1  = A1(z) Omega_m c1rhocrit_ia/D(a),
#   C2   = IA_A2_Z1  = A2(z) Omega_m c1rhocrit_ia/D(a)^2,
#   b_TA = IA_BTA_Z1,
#
# the intrinsic shape field correlated here is
#
#   I = -[C1 s + C1 b_TA (delta s) - 5 C2 (s s)],
#
# where (delta s) is the density-weighted tidal field and (s s) the
# trace-free quadratic tidal field; their E and B projections on the sky
# enter the spectra. C1 is positive for a positive A1, so the overall
# minus sign enters every matter-intrinsic correlation once and cancels in
# II. C2 here omits the conventional factor 5 of Blazek et al., supplied
# explicitly below (25 where two quadratic fields meet).
#
# NLA already contributes GG, GI+IG and II through the signed source
# window W_kappa - C1 n_s H/H0 of spectra_cov.c. Here add only the
# higher-order pieces, using the core FAST-PT kernels and amplitude
# convention also used in cosmo2D.c. Their auto/cross powers create both
# E and B modes. Parity forbids gB and EB, so only source-source pairs
# have nonzero BB. Shot/shape noise is not part of these spectra and must
# not receive an IA or spin factor.
#
# FAST-PT one-loop rows (FPTIA.tab at z=0, in (c/H0)^3):
#   0/1: (s s) auto power, E/B        2+3: delta with (delta s), E
#   4/5: (delta s) auto power, E/B    6+7: delta with (s s), E
#   8/9: (delta s) with (s s), E/B
# The E part of the linear tidal field is proportional to delta in
# Fourier space, so rows 2+3 and 6+7 also give the s x (delta s) and
# s x (s s) terms of II.
#
# Limber associates k=(ell+1/2)/f_K with a radial shell; f_K = chi in the
# flat geometry the radial builder requires. Compute the ten one-loop
# kernels once per (ell,shell), then reuse them for all pairs. By default
# the core fills its table by cubic-spline upsampling from a coarser
# convolution grid (pt_cfastpt.c, fpt_regrid); the hot lookup here is
# direct-index linear interpolation in ln k on that table, as in
# cosmo2D.c. Its z=0 kernels evolve with D^4, because each loop contains
# two linear powers. The growth growfac(a), with D(1)=1, is the one used
# for the amplitudes and by the data-vector TATT path. Outside the table's
# k support the one-loop terms are zero, as in the core; the NLA matter
# power remains.
#
# The lens leg is density plus magnification with linear bias. RSD is not
# included, and both C++ entries reject TATT with RSD before calling this
# function. Call serially: FAST-PT is prepared before the OpenMP loops,
# and each (ell, pair) output belongs to one worker, with no cross-thread
# sum. No SSC/cNG response or halo approximation is changed by this
# function.
# ---------------------------------------------------------------------------
def tatt_spectra_cov(radial: object, nell: int, ell: np.ndarray, ee: np.ndarray, bb: np.ndarray) -> None:
    """Add the TATT terms beyond NLA to the supplied E spectra and fill the B spectra from zero, both in the
    triangular all-field pair order of spectra_cov.

    Translates: cosmolike/covariances/ia_cov.c#tatt_spectra_cov (3ab49b0)

    Header (lines 8-13): ee must come from limber_spectra_cov on the same snapshot, built with include_ia = 1 and
    without RSD. B modes enter the real-space estimators with opposite signs: xi+ measures EE+BB and xi- measures
    EE-BB (assembly_cov.c applies the signs). Call outside an OpenMP region.

    Parameters:
        radial: a spectra_cov.radial_cov, the snapshot from radial_inputs_cov: lens windows, source density
            window[0], lensing window[1], f_K and dchi weights (the common rule and NLA window snapshot).
        nell: the number of multipoles, at least 1.
        ell: [nell], multipoles >= 1, the grid limber_spectra_cov already checked.
        ee: [npair][nell], the E spectra from limber_spectra_cov on the same snapshot with include_ia = 1; the
            corrections are added in place (NLA E input, TATT E output).
        bb: [npair][nell], the B spectra, overwritten; zero for every pair with a lens field.
    Returns: nothing; the results are written into ee and bb.
    """
    # Only TATT has terms beyond NLA; reject any other model, and an empty
    # multipole grid.
    # (C lines 103-109.)
    if (structs.nuisance.IA_MODEL != IA.IA_MODEL_TATT
            or nell < 1):
        log.log_fatal("tatt_spectra_cov requires TATT and at least one multipole")
        raise SystemExit(1)

    # The sizes (C lines 110-114).
    nlens = radial.nlens
    nsource = radial.nsource
    nfield = nlens+nsource
    npair = nfield*(nfield+1)//2
    nnode = radial.nnode

    # amplitude[0/1/2][source][node] = C1, C2 and b_TA of each source catalog
    # at each radial node (dimensionless). loop[index][node][role] = D^4
    # times one-loop row number role at that node's k = (ell+1/2)/f_K, in
    # (c/H0)^3. Stage 1 fills both; stage 2 reads them.
    # (C lines 116-121.)
    amplitude = basics.malloc3d(3, nsource, nnode)
    loop = basics.malloc3d(nell, nnode, 10)

    # Store each unordered field pair once. Symmetric spectra need the
    # same physical integral for (A,B) and (B,A), including unmeasured pairs.
    # The i-major order matches the ee and bb rows of limber_spectra_cov.
    # (C lines 123-134.)
    pairs = basics.malloc2d_int(2, npair)
    pair = 0
    for first in range(nfield):
        for second in range(first, nfield):
            pairs[0, pair] = first
            pairs[1, pair] = second
            pair += 1

    # --- 1. SHARE THE AMPLITUDES AND ONE-LOOP POWER AT EACH SHELL ---

    # FAST-PT has persistent core state, including FFTW plans. Build it
    # outside OpenMP before workers perform read-only interpolation.
    # get_FPT_IA computes the C-FAST-PT table, or reuses it while cosmology
    # and settings are unchanged. Unlike cosmo2D.c, this call does not test
    # nuisance.IA_code: a table installed from Python (IA_code = 1) is
    # replaced by the C-FAST-PT one.
    # (C lines 138-144.)
    pt_cfastpt.get_FPT_IA()

    # The table samples ln k uniformly: sample i (0 <= i < N) sits at
    # lnk_min + i*(lnk_max-lnk_min)/N, so lnk_max lies one step beyond the
    # last sample. inv_step converts a distance in ln k into table steps.
    # (C lines 146-151.)
    lnk_min = math.log(structs.FPTIA.krange[structs.RANGE_MIN])
    lnk_max = math.log(structs.FPTIA.krange[structs.RANGE_MAX])
    inv_step = structs.FPTIA.N/(lnk_max-lnk_min)

    # One iteration is one radial node (shell). It evaluates every source's
    # TATT amplitudes there and interpolates the ten one-loop rows at each
    # multipole's Limber wavenumber. Neither depends on the catalog pair, so
    # the pair loop of stage 2 reuses them instead of repeating table reads.
    # Each worker writes only its own node's entries.
    # (C lines 153-157.)
    # OpenMP: parallel for over node, schedule(static) (C line 158)
    growth4 = np.empty(nnode)
    for node in range(nnode):
        a = radial.geometry[0][node]

        # growfac(a) is D(a) with D(1)=1. The table was computed from
        # p_lin(k, a=1); each one-loop term is quadratic in the linear power,
        # so it scales as D^4.
        # (C lines 162-166.)
        growth = cosmo3D.growfac(a)
        growth4[node] = growth*growth*growth*growth

        # C1, C2 and b_TA of every source catalog at this shell (IA.c).
        # (C lines 168-173.)
        for source in range(nsource):
            amplitude[0, source, node] = IA.IA_A1_Z1(a, growth, source)
            amplitude[1, source, node] = IA.IA_A2_Z1(a, growth, source)
            amplitude[2, source, node] = IA.IA_BTA_Z1(a, growth, source)

    # For each multipole, interpolate the ten rows at k = (ell+1/2)/f_K (C lines 175-213): the Numba kernel of that
    # loop, with the C's finite support in ln k and its last cell (accel.py; tests/cov_tatt.py has the loop).
    # Question (see the page, test 2): the penultimate sample, not the last, is read in the last cell.
    ell = np.asarray(ell[:nell], dtype=np.float64)
    _tatt_loop_rows_nb(ell, np.asarray(radial.geometry, dtype=np.float64),
                       np.asarray([structs.FPTIA.tab[role][:structs.FPTIA.N] for role in range(10)]),
                       growth4, lnk_min, lnk_max, inv_step, accel.threads(), loop)

    # --- 2. PROJECT gI, GI/IG AND II CORRECTIONS FOR EVERY FIELD PAIR ---

    # PHYSICAL DERIVATION & LOGIC FLOW
    #   1. Observed fields: a lens is b1 delta plus magnification; a source
    #      E mode is the lensing shear G plus the alignment I of the header;
    #      a source B mode is I alone, since lensing makes no B mode here.
    #   2. At one shell a Limber spectrum adds W_X W_Y P_XY dchi/f_K^2. Lens
    #      and lensing windows respond to delta; the alignment of a source
    #      enters through its density window n_s and its amplitudes. With
    #      gi = C1 b_TA (rows 2+3) - 5 C2 (rows 6+7), the delta-I power
    #      beyond NLA is -gi.
    #   3. Corrections beyond NLA at one shell, before dchi/f_K^2:
    #        lens-source    dE = -spin W_g n_s2 gi_2
    #        source-source  dE = spin^2 (-n_s1 W_kappa2 gi_1
    #                                    -n_s2 W_kappa1 gi_2 + n_s1 n_s2 ii_E)
    #                       dB = spin^2 n_s1 n_s2 ii_B
    #      with W_g = b1 n_l H/H0 + [ell(ell+1)/(ell+1/2)^2] b_mag W_mag and
    #      spin = sqrt((ell-1) ell (ell+1) (ell+2))/(ell+1/2)^2, one factor
    #      per source leg.
    #   4. Sum over shells, add E to the NLA input and store B. Lens-lens
    #      pairs receive nothing.
    #
    # Retain all crosses, even if a data-vector pair map excludes them.
    # collapse(2) lets OpenMP divide the combined (ell, pair) iterations
    # among workers; each iteration owns one complete output pair at one
    # ell. SIMD lanes keep E and B integrals separate while sharing their
    # shell weight; neither parity channel can leak into the other.
    # (C lines 218-242.)
    # OpenMP: parallel for collapse(2) over (index, pair), schedule(static) (C line 243)
    # The Numba kernel of this loop (accel.py; the plain loop, with the C's lines, is in tests/cov_tatt.py).
    # Question (see the page, question 1): the spin factor vanishes at ell = 1.
    e_modes, b_modes = np.empty((npair, nell)), np.empty((npair, nell))
    _tatt_spectra_cov_nb(ell, np.asarray(radial.geometry, dtype=np.float64), np.asarray(radial.window), nlens,
                         amplitude, loop, pairs, accel.threads(), e_modes, b_modes)
    for pair in range(npair):
        ee[pair][:nell] += e_modes[pair]
        bb[pair][:nell] = b_modes[pair]

    # Release the scratch: one free per grouped array.
    # (C lines 388-391.)
    # free(pairs): nothing in Python
    pairs = None
    # free(loop): nothing in Python
    loop = None
    # free(amplitude): nothing in Python
    amplitude = None
