"""CosmoLike's two tables of one-loop perturbation-theory spectra, computed with the C version of FAST-PT: FPTbias.tab,
the nonlinear galaxy-bias spectra, and FPTIA.tab, the TATT intrinsic-alignment spectra, both from the linear matter
power spectrum at a = 1.

Translates cosmolike/pt_cfastpt.h and cosmolike/pt_cfastpt.c (cocoa-cosmolike-core 3ab49b0). The header's fixed table
tab_d1d3 (800 values, header lines 16-150) is generated into pt_cfastpt_data.py by
pycosmolike/dev/extract_pt_cfastpt_data.py; its grid constants (header lines 152-155) come first below.
"""

import math

import numpy as np

from pycosmolike._translated.lib import log
from pycosmolike._translated.cfastpt import cfastpt
from pycosmolike._translated.cfastpt import utils_cfastpt
from pycosmolike._translated.cfastpt import utils_complex_cfastpt
from pycosmolike._translated.cosmolike import structs
from pycosmolike._translated.cosmolike import basics
from pycosmolike._translated.cosmolike import cosmo3D
from pycosmolike._translated.cosmolike import pt_cfastpt_data


# ---------------------------------------------------------------------------
# Header: Pd1p3(k), the one-loop correlator of the density with the third-order
# bias operator (row 5 of FPTbias.tab, filled by get_FPT_bias). A fixed
# table: it does not change with cosmology. The consumers use it as the
# a = 1 spectrum, in the units of the other rows ((c/H0)^3), and scale
# it by D(a)^4. get_FPT_bias reads it as 800 samples uniform in ln k,
# sample i at tab_d1d3_lnkmin + i*tab_d1d3_dlnk: steps of 0.01 dex from
# k = 1e-5 h/Mpc, with ln k taken in H0/c units, so tab_d1d3_lnkmax
# (1e3 h/Mpc) lies one step past the last sample. Outside
# [tab_d1d3_lnkmin, tab_d1d3_lnkmax] the row is set to zero.
# ---------------------------------------------------------------------------

# The table and its grid (header lines 16-150, 152-155).
tab_d1d3 = pt_cfastpt_data.tab_d1d3
tab_d1d3_lnkmin = -3.5072499433953035  # kmin = 1e-5 h/Mpc
tab_d1d3_lnkmax = 14.890404949627046  # kmax = 1e3 h/Mpc
tab_d1d3_Nk = 800
tab_d1d3_dlnk = (14.890404949627046 + 3.5072499433953035) / 800.0


# ---------------------------------------------------------------------------
# fpt_regrid: move FFTLog outputs from the internal convolution grid onto
# the output table.
#
# Ntable.FPT_internal_accuracy_boost sets the internal (convolution) grid
# as a fraction of the output grid. The FFTLog convolutions are smooth in
# ln k, so their cost can shrink while the output table - whose density is
# what the likelihood's linear interpolation actually resolves - keeps the
# validated point count (same split as the python FAST-PT theory block and
# bfmt: coarse internal grid, dense output table).
#
# Both grids are uniform in ln k with the same lower endpoint
# (k[i] = kmin * exp(i * dlnk)), so the source interval of an output point
# is one divide - no binary search: r = j*ddst/dsrc. Natural cubic
# coefficients come from spline_coeffs_uniform and are evaluated in Horner
# form, the same scheme as the n(z) fine-grid upsampling in
# redshift_spline.c. The VALUE is splined, not its log: several FPT
# spectra cross zero. The internal grid stops one internal spacing below
# k_max, so the few output points past its last node evaluate clamped at
# that node (nothing physical is read that close to k_max).
# ---------------------------------------------------------------------------
def fpt_regrid(src: np.ndarray, Nsrc: int, dst: np.ndarray, Ndst: int, rows: np.ndarray, nrows: int,
               coeff: np.ndarray, lnk_span: float) -> None:
    """Move rows of the internal tables onto the output grid by a natural cubic spline in ln k, in Horner form.

    Translates: cosmolike/pt_cfastpt.c#fpt_regrid (3ab49b0)

    Parameters:
        src: spectra on the internal grid [.][Nsrc].
        Nsrc: internal (convolution) grid points.
        dst: output tables [.][Ndst], written in the rows named by rows.
        Ndst: output grid points.
        rows: which table rows to move.
        nrows: number of entries in rows (5 or 10).
        coeff: caller-owned spline scratch [nrows][Nsrc], written.
        lnk_span: ln(k_max / k_min), shared by both grids.
    Returns nothing.
    """
    # The two spacings (C lines 50-51).
    dsrc = lnk_span / Nsrc
    ddst = lnk_span / Ndst

    # phase 1, serial: the tridiagonal solves (nrows is 5 or 10; the work
    # is microseconds and each row's solve is a sequential recursion) (C lines 53-57).
    for m in range(nrows):
        basics.spline_coeffs_uniform(src[rows[m]], int(Nsrc), dsrc, coeff[m])

    # phase 2: Horner evaluation. nrows alone (5 or 10) underfills the
    # thread team, so collapse(2) spreads nrows * Ndst iterations.
    # Local restrict pointers: without them the compiler cannot prove
    # that the rows reached through the double indirection never overlap,
    # so it re-reads y[] and c[] from memory after every write to out[]
    # instead of keeping them in registers (C lines 59-80).
    # OpenMP: parallel for collapse(2) over m and j (C line 65)
    for m in range(nrows):
        for j in range(Ndst):
            y = src[rows[m]]
            c = coeff[m]
            out = dst[rows[m]]
            r = j * ddst / dsrc
            if r > Nsrc - 1: r = Nsrc - 1  # top clamp (see above)
            i = int(r) if (r < Nsrc - 2) else Nsrc - 2
            delx = (r - i) * dsrc
            dy = y[i+1] - y[i]
            b = dy/dsrc - dsrc*(c[i+1] + 2.0*c[i])/3.0
            d = (c[i+1] - c[i])/(3.0*dsrc)
            out[j] = y[i] + delx*(b + delx*(c[i] + delx*d))


# ---------------------------------------------------------------------------
# get_FPT_bias: compute all 5 nonlinear galaxy bias spectra
# ---------------------------------------------------------------------------
#
# Computes the one-loop bias power spectra needed for nonlinear galaxy
# bias modeling: Pd1d2, Pd2d2, Pd1s2, Pd2s2, Ps2s2. These are the
# correlators between the density field (d), its square (d2), the tidal
# field squared (s2), and the third-order bias operator (p3).
#
# One J_abl call evaluates all 13 FFTLog terms, and the coefficients of
# the table at the top of the function combine them into the spectra:
#   Pd1d2(k) = sum_{terms 0,1,2} coeff[i] * Fy[i](k)
#   Pd2d2(k) = coeff[3] * Fy[3](k)
#   Pd1s2(k) = sum_{terms 4..8} coeff[i] * Fy[i](k)
#   ...etc
#
# FPTbias.tab layout (8 rows x FPTbias.N columns; k in H0/c, spectra in
# (c/H0)^3 at a = 1, which the Limber integrands of cosmo2D.c scale by
# D(a)^4):
#   [0] Pd1d2   - density * density-squared correlator
#   [1] Pd2d2   - density-squared auto-correlator
#   [2] Pd1s2   - density * tidal-squared correlator
#   [3] Pd2s2   - density-squared * tidal-squared correlator
#   [4] Ps2s2   - tidal-squared auto-correlator
#   [5] Pd1p3   - density * third-order (from precomputed table, not FAST-PT)
#   [6] k       - wavenumber grid (log-spaced from k_min to k_max)
#   [7] P_lin   - linear power spectrum at z=0 (a=1)
#
# Caching: rows 0-4 depend only on P_lin(k, a = 1), but they are
# recomputed whenever cosmology.random changes (each cosmology setter of
# generic_interface.cpp draws a new value when its input changes), when
# Ntable.random changes (grid and accuracy settings), and when
# FPTbias.tab is not the table this function allocated. Row 5 comes from
# the fixed table tab_d1d3 of pt_cfastpt.h: it does not change with
# cosmology.
#
# Two producers share FPTbias.tab. With nuisance.IA_code = 1, set_bias_PS
# (generic_interface.cpp) frees this function's table and installs the
# Python FAST-PT one (its own k grid and size), and cosmo2D.c stops
# calling this function. When it runs again (IA_code = 0), it finds the
# foreign table, frees it and rebuilds its own grid and spectra.
# ---------------------------------------------------------------------------

# Static locals of get_FPT_bias (C lines 128-130, 165, 170).
_get_FPT_bias_Fy = None  # per-term FFTLog outputs [NTERMS][N_int]
_get_FPT_bias_regrid_coeff = None  # fpt_regrid spline scratch [5][N_int]
_get_FPT_bias_config = cfastpt.fastpt_config()  # FFTLog padding/window setup
_get_FPT_bias_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_get_FPT_bias_owned_tab = None  # FPTbias.tab as allocated here


def get_FPT_bias() -> None:
    """Build FPTbias: the k grid, P_lin at a = 1, the five one-loop bias spectra from one J_abl call, sigma4, the
    regridding onto the output grid, and Pd1p3 from tab_d1d3; cached on cosmology.random and Ntable.random.

    Translates: cosmolike/pt_cfastpt.c#get_FPT_bias (3ab49b0)

    Parameters: none (reads cosmology, Ntable; writes the global FPTbias).
    Returns nothing.
    """
    global _get_FPT_bias_Fy, _get_FPT_bias_regrid_coeff, _get_FPT_bias_owned_tab

    # The constants (C lines 127, 131-164): 13 terms -> 5 output spectra
    # ---------------------------------------------------------------
    # idx | alpha | beta | ell | output     | coeff
    # ----|-------|------|-----|------------|------------------
    #  0  |   0   |   0  |  0  | Pd1d2 [0]  | 2*(17/21)
    #  1  |   0   |   0  |  2  | Pd1d2 [0]  | 2*(4/21)
    #  2  |   1   |  -1  |  1  | Pd1d2 [0]  | 2
    #  3  |   0   |   0  |  0  | Pd2d2 [1]  | 2
    #  4  |   0   |   0  |  0  | Pd1s2 [2]  | 2*(8/315)
    #  5  |   0   |   0  |  2  | Pd1s2 [2]  | 2*(254/441)
    #  6  |   0   |   0  |  4  | Pd1s2 [2]  | 2*(16/245)
    #  7  |   1   |  -1  |  1  | Pd1s2 [2]  | 2*(4/15)
    #  8  |   1   |  -1  |  3  | Pd1s2 [2]  | 2*(2/5)
    #  9  |   0   |   0  |  2  | Pd2s2 [3]  | 2*(2/3)
    # 10  |   0   |   0  |  0  | Ps2s2 [4]  | 2*(4/45)
    # 11  |   0   |   0  |  2  | Ps2s2 [4]  | 2*(8/63)
    # 12  |   0   |   0  |  4  | Ps2s2 [4]  | 2*(8/35)
    # ---------------------------------------------------------------
    NTAB = 8  # FPTbias.tab rows: 5 spectra, Pd1p3, k, P_lin
    NTERMS = 13
    NOUT = 5
    OUT_D2D2 = 1  # used for sigma4 below

    alpha_tab = np.array([0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0], dtype=np.int32)
    beta_tab = np.array([0, 0, -1, 0, 0, 0, 0, -1, -1, 0, 0, 0, 0], dtype=np.int32)
    ell_tab = np.array([0, 2, 1, 0, 0, 2, 4, 1, 3, 2, 0, 2, 4], dtype=np.int32)
    out_idx = np.array([0, 0, 0, 1, 2, 2, 2, 2, 2, 3, 4, 4, 4], dtype=np.int32)

    coeff = np.array([
        2.*(17./21.), 2.*(4./21.), 2.,
        2.,
        2.*(8./315.), 2.*(254./441.), 2.*(16./245.), 2.*(4./15.), 2.*(2./5.),
        2.*(2./3.),
        2.*(4./45.), 2.*(8./63.), 2.*(8./35.)
    ])

    # Whether the tables must be rebuilt (C lines 165-172).
    # FPTbias.tab as allocated here. set_bias_PS (python FAST-PT, IA_code = 1)
    # replaces the table with its own grid; the next call from this function
    # must then rebuild the grid and recompute, even if Ntable.random and
    # cosmology.random did not change.
    cache = _get_FPT_bias_cache
    # C compares pointers (a freed table's reused address can pass for its own); Python compares identity, so a
    # new array always differs and the table is rebuilt where the C may keep the foreign one.
    new_tables = int(basics.fdiff2(cache[1], structs.Ntable.random) or
                     structs.FPTbias.tab is not _get_FPT_bias_owned_tab)

    # The grid's settings and the allocations (C lines 174-203).
    if new_tables:
        structs.FPTbias.krange[structs.RANGE_MIN] = 0.05
        structs.FPTbias.krange[structs.RANGE_MAX] = 1.0e+6
        structs.FPTbias.k_cutoff = 1.0e+4
        structs.FPTbias.N = 1100 + 200 * structs.Ntable.FPTboost
        # internal (convolution) grid, rounded up to even (the FFTLog engine
        # requires it); == N makes tab_int alias tab (the C's exact single-grid path)
        structs.FPTbias.N_int = (int(math.ceil(structs.FPTbias.N
                                               * structs.Ntable.FPT_internal_accuracy_boost)) + 1) & ~1
        structs.FPTbias.sigma4 = 0.0
        if structs.FPTbias.tab_int is not None and structs.FPTbias.tab_int is not structs.FPTbias.tab:
            # free(FPTbias.tab_int): nothing in Python
            structs.FPTbias.tab_int = None
        if structs.FPTbias.tab is not None:
            # free(FPTbias.tab): nothing in Python
            structs.FPTbias.tab = None
        structs.FPTbias.tab = basics.malloc2d(NTAB, structs.FPTbias.N)
        structs.FPTbias.tab_int = (structs.FPTbias.tab if (structs.FPTbias.N_int == structs.FPTbias.N)
                                   else basics.malloc2d(NTAB, structs.FPTbias.N_int))
        _get_FPT_bias_owned_tab = structs.FPTbias.tab
        if _get_FPT_bias_regrid_coeff is not None:
            # free(regrid_coeff): nothing in Python
            _get_FPT_bias_regrid_coeff = None
        _get_FPT_bias_regrid_coeff = (None if (structs.FPTbias.N_int == structs.FPTbias.N)
                                      else basics.malloc2d(5, structs.FPTbias.N_int))  # one row per regridded spectrum

    if (new_tables or
            basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.Ntable.random)):
        # The grids' sizes and spacing (C lines 209-220).
        # Internal (convolution) grid: FPT_internal_accuracy_boost = 1 keeps
        # it equal to the output grid, tab_int aliases the output tables and this is
        # the C's exact single-grid path; any other value runs the convolutions on
        # ceil(boost * N) points and fpt_regrid moves the results onto the
        # output grid, whose density is what the likelihood's interpolation
        # resolves (see fpt_regrid above).
        Nout = structs.FPTbias.N
        Nk = structs.FPTbias.N_int
        tab_int = structs.FPTbias.tab_int  # aliases FPTbias.tab when Nk == Nout
        lnkmin = math.log(structs.FPTbias.krange[structs.RANGE_MIN])
        lnspan = math.log(structs.FPTbias.krange[structs.RANGE_MAX]) - lnkmin
        dlogk = lnspan / Nk

        # --- build k grid and linear P(k) --- (C lines 222-227)
        # OpenMP: parallel for over i (C line 223)
        for i in range(Nk):
            tab_int[6][i] = math.exp(lnkmin + i * dlogk)
            tab_int[7][i] = cosmo3D.p_lin(tab_int[6][i], 1.0)

        # single J_abl call with all 13 bias terms; the work array and the
        # FFTLog configuration depend only on the grids, so they persist
        # across cosmologies and rebuild only when Ntable changes
        # (the cache[1] stamp below still holds the pre-rebuild value here) (C lines 229-252)
        config = _get_FPT_bias_config
        if None is _get_FPT_bias_Fy or basics.fdiff2(cache[1], structs.Ntable.random):
            if _get_FPT_bias_Fy is not None:
                # free(Fy): nothing in Python
                _get_FPT_bias_Fy = None
            _get_FPT_bias_Fy = basics.malloc2d(NTERMS, Nk)
            config.nu = -2.
            config.c_window_width = 0.65
            # N_pad and N_extrap are point counts, but what they protect is a
            # LENGTH in ln k (span = count * dlnk). The FFTLog convolution is
            # circular: N_pad zero-pads so the slowly decaying kernel tails do
            # not wrap around and alias into the physical k range, and N_extrap
            # extends P(k) as power laws so the array does not end in a sharp
            # step whose Gibbs ringing (only partly damped by c_window_width)
            # would contaminate the spectra near the k-range edges. Scaling the
            # counts with Nk/Nout keeps all three spans exactly as validated on
            # the C's own single grid, for any internal-grid density.
            config.N_pad = int(math.ceil(1500. * Nk / float(Nout)))
            config.N_extrap_low = int(math.ceil(500. * Nk / float(Nout)))
            config.N_extrap_high = int(math.ceil(500. * Nk / float(Nout)))
        Fy = _get_FPT_bias_Fy

        # The terms' arrays (C lines 254-263).
        alpha_ar = np.empty(13, dtype=np.int32)
        beta_ar = np.empty(13, dtype=np.int32)
        ell_ar = np.empty(13, dtype=np.int32)
        isP13type_ar = np.empty(13, dtype=np.int32)
        for i in range(NTERMS):
            alpha_ar[i] = alpha_tab[i]
            beta_ar[i] = beta_tab[i]
            ell_ar[i] = ell_tab[i]
            isP13type_ar[i] = 0

        # The FFTLog terms (C lines 265-266).
        cfastpt.J_abl(tab_int[6], tab_int[7], Nk, alpha_ar, beta_ar, ell_ar, isP13type_ar,
                      NTERMS, config, Fy)

        # --- accumulate 13 Fy terms into 5 bias spectra ---
        # parallel over the outputs, like get_FPT_IA's group accumulation:
        # each thread owns its output row (no reduction needed), and the
        # per-term parallel regions of the C's earlier code collapse into one (C lines 268-284)
        # OpenMP: parallel for over out (C line 272)
        for out in range(NOUT):
            tab_int[out][:Nk] = 0.0  # memset
            for i in range(NTERMS):
                if out_idx[i] != out:
                    continue
                c = coeff[i]
                for j in range(Nk):
                    tab_int[out][j] += c * Fy[i][j]

        # sigma4 (C line 286).
        structs.FPTbias.sigma4 = tab_int[OUT_D2D2][0] / 2.  # both grids share k[0] = k_min

        # The output grid, P_lin on it, and the regridding (C lines 288-297).
        if tab_int is not structs.FPTbias.tab:
            dl = lnspan / Nout
            # OpenMP: parallel for over i (C line 290)
            for i in range(Nout):
                structs.FPTbias.tab[6][i] = math.exp(lnkmin + i * dl)
                structs.FPTbias.tab[7][i] = cosmo3D.p_lin(structs.FPTbias.tab[6][i], 1.0)
            rows = np.array([0, 1, 2, 3, 4], dtype=np.int32)
            fpt_regrid(tab_int, Nk, structs.FPTbias.tab, Nout, rows, 5, _get_FPT_bias_regrid_coeff, lnspan)

        # Pd1p3: interpolated from a precomputed (grid-independent) table, so
        # it is filled directly on the output grid (C lines 299-309)
        # OpenMP: parallel for over i (C line 301)
        for i in range(Nout):
            lnk = math.log(structs.FPTbias.tab[6][i])
            structs.FPTbias.tab[5][i] = (
                0.0 if (lnk < tab_d1d3_lnkmin or lnk > tab_d1d3_lnkmax) else
                basics.interpol1d(tab_d1d3, tab_d1d3_Nk, tab_d1d3_lnkmin,
                                  tab_d1d3_lnkmax, tab_d1d3_dlnk, lnk))

        # The cache stamps (C lines 311-312).
        cache[0] = structs.cosmology.random
        cache[1] = structs.Ntable.random


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# INTRINSIC ALIGNMENT
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# The columns of a term {alpha, beta, l1, l2, l} (an anonymous enum, C lines 325-332).
COL_ID_ALPHA = 0
COL_ID_BETA = 1
COL_ID_L1 = 2
COL_ID_L2 = 3
COL_ID_L = 4
NCOLS = 5


# ---------------------------------------------------------------------------
# Nmax_from_terms: Upper bound on J_table output rows.
#
# Each input term (l1, l2, l) expands into a triple loop over (J1, J2, Jk),
# where each index is constrained by the triangle inequality for angular
# momentum coupling:
#   J1 ranges over |l  - l2| .. l  + l2  (couples l  and l2)
#   J2 ranges over |l1 - l|  .. l1 + l   (couples l1 and l)
#   Jk ranges over |l1 - l2| .. l1 + l2  (couples l1 and l2)
#
# The number of allowed values for each is (max - min + 1). Their product
# bounds how many (J1, J2, Jk) combinations each term can produce.
# Summing over all input terms gives the total upper bound.
# ---------------------------------------------------------------------------
def Nmax_from_terms(N: int, terms: np.ndarray) -> int:
    """An upper bound on the rows J_table writes for a group of N terms: the sum over terms of the product of the
    numbers of integers in the three triangle ranges of J1, J2, Jk.

    Translates: cosmolike/pt_cfastpt.c#Nmax_from_terms (3ab49b0)

    Parameters:
        N: the number of input terms.
        terms: int array [N][NCOLS], the terms {alpha, beta, l1, l2, l}.
    Returns: the bound.
    """
    # The sum over terms (C lines 349-362).
    Nmax = 0
    for i in range(N):
        # assumed terms layout: {alpha, beta, l1, l2, l} → columns 0..4
        l1 = int(terms[i][COL_ID_L1])
        l2 = int(terms[i][COL_ID_L2])
        l = int(terms[i][COL_ID_L])

        nJ1 = l + l2 - abs(l - l2) + 1  # count of allowed J1
        nJ2 = l1 + l - abs(l1 - l) + 1  # count of allowed J2
        nJk = l1 + l2 - abs(l1 - l2) + 1  # count of allowed Jk

        Nmax += nJ1 * nJ2 * nJk
    return Nmax


# ---------------------------------------------------------------------------
# get_FPT_IA: compute the ten one-loop TATT spectra of FPTIA.tab
# ---------------------------------------------------------------------------
#
# The one-loop intrinsic-alignment power spectra of the TATT model
# (Blazek et al. 2019, arXiv:1708.09247), evaluated with FAST-PT from the
# linear power spectrum at a = 1. The 184 FFTLog terms of eight J_table
# expansions go through one J_abJ1J2Jk call; two P_13-like terms are
# direct convolutions.
#
# FPTIA.tab layout (12 rows x FPTIA.N columns; k in H0/c, spectra in
# (c/H0)^3 at a = 1, which cosmo2D.c and covariances/ia_cov.c scale by
# D(a)^4, each term being quadratic in P_lin):
#   [0] tt_E,    [1] tt_B     - (s s) auto power, E and B
#   [2] ta_dE1,  [3] ta_dE2   - delta with (delta s): A_{0|0E}, C_{0|0E}
#   [4] ta_0E0E, [5] ta_0B0B  - (delta s) auto power, E and B
#   [6] mix_A,   [7] mix_B    - delta with (s s): A_{0|E2}, B_{0|E2}
#   [8] mix_DEE, [9] mix_DBB  - (delta s) with (s s), E and B
#   [10] k                    - wavenumber grid, uniform in ln k
#   [11] P_lin                - linear power spectrum at a = 1
# with s the tidal field, (s s) its trace-free square and (delta s) the
# density-weighted tidal field (term names of Blazek et al. 2019).
#
# Cache invalidation: the spectra depend only on P_lin(k, a = 1), but
# they are recomputed whenever cosmology.random changes (each cosmology
# setter of generic_interface.cpp draws a new value when its input
# changes: parameters, distances, growth, linear or nonlinear power),
# when Ntable.random changes (grids, FAST-PT accuracy boosts), and when
# FPTIA.tab is not the table this function allocated.
#
# Two producers share FPTIA.tab. With nuisance.IA_code = 1, set_IA_PS
# (generic_interface.cpp) frees the table and installs the Python
# FAST-PT one, with its own k grid and size; cosmo2D.c then stops
# calling this function. When it runs again (cosmo2D.c with IA_code = 0,
# or covariances/ia_cov.c, which calls it whatever IA_code says), it
# finds the foreign table, frees it and rebuilds its own grid and
# spectra.
# ---------------------------------------------------------------------------

# Static locals of get_FPT_IA (C lines 406-410, 414).
_get_FPT_IA_Fy_flat = None  # contiguous per-term FFTLog outputs
_get_FPT_IA_Fy_ptrs = None  # row pointers into Fy_flat
_get_FPT_IA_regrid_coeff = None  # fpt_regrid spline scratch [10][N_int]
_get_FPT_IA_fpt_config = cfastpt.fastpt_config()  # FFTLog padding/window setup (nu = 0)
_get_FPT_IA_cache = np.zeros(structs.MAX_SIZE_ARRAYS, dtype=np.uint64)
_get_FPT_IA_owned_tab = None  # FPTIA.tab as allocated here


def get_FPT_IA() -> None:
    """Build FPTIA: the k grid, P_lin at a = 1, eight TATT spectra from one J_abJ1J2Jk call over the J_table expansions
    of their tensor terms, two spectra by direct convolution, and the regridding onto the output grid; cached on
    cosmology.random and Ntable.random.

    Translates: cosmolike/pt_cfastpt.c#get_FPT_IA (3ab49b0)

    Parameters: none (reads cosmology, Ntable; writes the global FPTIA).
    Returns nothing.
    """
    global _get_FPT_IA_Fy_flat, _get_FPT_IA_Fy_ptrs, _get_FPT_IA_regrid_coeff, _get_FPT_IA_owned_tab

    # Whether the tables must be rebuilt (C lines 405, 410-416).
    # FPTIA.tab as allocated here. set_IA_PS (python FAST-PT, IA_code = 1)
    # replaces the table with its own grid; the next call from this function
    # must then rebuild the grid and recompute (see get_FPT_bias).
    NTAB = 12  # FPTIA.tab rows: 10 spectra, k, P_lin
    cache = _get_FPT_IA_cache
    # C compares pointers (a freed table's reused address can pass for its own); Python compares identity, so a
    # new array always differs and the table is rebuilt where the C may keep the foreign one.
    new_tables = int(basics.fdiff2(cache[1], structs.Ntable.random) or
                     structs.FPTIA.tab is not _get_FPT_IA_owned_tab)

    # The grid's settings and the allocations (C lines 417-443).
    if new_tables:
        structs.FPTIA.krange[structs.RANGE_MIN] = 0.05
        structs.FPTIA.krange[structs.RANGE_MAX] = 1.0e+6
        structs.FPTIA.k_cutoff = 1.0e+4
        structs.FPTIA.sigma4 = 0.0
        structs.FPTIA.N = 1100 + 200 * structs.Ntable.FPTboost
        # internal (convolution) grid, rounded up to even (the FFTLog engine
        # requires it); == N makes tab_int alias tab (the C's exact single-grid path)
        structs.FPTIA.N_int = (int(math.ceil(structs.FPTIA.N
                                             * structs.Ntable.FPT_internal_accuracy_boost)) + 1) & ~1
        if structs.FPTIA.tab_int is not None and structs.FPTIA.tab_int is not structs.FPTIA.tab:
            # free(FPTIA.tab_int): nothing in Python
            structs.FPTIA.tab_int = None
        if structs.FPTIA.tab is not None:
            # free(FPTIA.tab): nothing in Python
            structs.FPTIA.tab = None
        structs.FPTIA.tab = basics.malloc2d(NTAB, structs.FPTIA.N)
        structs.FPTIA.tab_int = (structs.FPTIA.tab if (structs.FPTIA.N_int == structs.FPTIA.N)
                                 else basics.malloc2d(NTAB, structs.FPTIA.N_int))
        _get_FPT_IA_owned_tab = structs.FPTIA.tab
        if _get_FPT_IA_regrid_coeff is not None:
            # free(regrid_coeff): nothing in Python
            _get_FPT_IA_regrid_coeff = None
        _get_FPT_IA_regrid_coeff = (None if (structs.FPTIA.N_int == structs.FPTIA.N)
                                    else basics.malloc2d(10, structs.FPTIA.N_int))  # one row per regridded spectrum
    if (new_tables or
            basics.fdiff2(cache[0], structs.cosmology.random) or
            basics.fdiff2(cache[1], structs.Ntable.random)):
        # The grids' sizes and spacing (C lines 448-461).
        # Internal (convolution) grid - same scheme as get_FPT_bias: boost = 1
        # aliases the output tables (the C's exact single-grid path); otherwise the ~184
        # FFTLog terms and the two direct convolutions run on ceil(boost * N)
        # points and fpt_regrid moves the ten spectra onto the output grid.
        Nout = structs.FPTIA.N
        Nk = structs.FPTIA.N_int
        tab_int = structs.FPTIA.tab_int  # aliases FPTIA.tab when Nk == Nout
        k = tab_int[10]
        Pin = tab_int[11]

        lim = np.zeros(3)
        lim[0] = math.log(structs.FPTIA.krange[structs.RANGE_MIN])
        lim[1] = math.log(structs.FPTIA.krange[structs.RANGE_MAX])
        lim[2] = (lim[1] - lim[0]) / Nk

        # The k grid and P_lin (C lines 463-467).
        # OpenMP: parallel for over i (C line 463)
        for i in range(Nk):
            k[i] = math.exp(lim[0] + i*lim[2])
            Pin[i] = cosmo3D.p_lin(k[i], 1.0)

        # -------------------------------------------------------------------------
        # -------------------------------------------------------------------------
        # Instead of calling IA_tt, IA_ta, IA_mix separately (3 calls to
        # J_abJ1J2Jk with 3 separate extrapolation setups, 3 separate
        # alpha/beta FFT precomputations, and 3 separate OpenMP regions),
        # this function expands all J_tables here, concatenates them into one
        # big array, and makes a single call. OpenMP then gets ~184 terms in
        # one parallel region for much better load balancing.
        #
        # Output mapping (8 groups → 8 output arrays):
        #   Group 0: IA_tt  E-mode   → FPTIA.tab[0]
        #   Group 1: IA_tt  B-mode   → FPTIA.tab[1]
        #   Group 2: IA_ta  deltaE1  → FPTIA.tab[2]
        #   Group 3: IA_ta  0E0E     → FPTIA.tab[4]
        #   Group 4: IA_ta  0B0B     → FPTIA.tab[5]
        #   Group 5: IA_mix A        → FPTIA.tab[6]
        #   Group 6: IA_mix D_EE     → FPTIA.tab[8]
        #   Group 7: IA_mix D_BB     → FPTIA.tab[9]
        #
        # The two direct convolution terms (IA_ta deltaE2, IA_mix B) don't
        # use J_abJ1J2Jk and are computed separately below.
        # -------------------------------------------------------------------------
        # -------------------------------------------------------------------------

        # -------------------------------------------------------------------------
        # Group 0: IA_tt E-mode, remind: {alpha, beta, l1, l2, l} (C lines 493-515)
        # -------------------------------------------------------------------------
        terms_tt_E = np.array([
            [0, 0, 0, 0, 0],
            [0, 0, 2, 0, 0],
            [0, 0, 4, 0, 0],
            [0, 0, 2, 2, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 3, 1, 1],
            [0, 0, 0, 0, 2],
            [0, 0, 2, 0, 2],
            [0, 0, 2, 2, 2],
            [0, 0, 1, 1, 3],
            [0, 0, 0, 0, 4],
        ], dtype=np.int32)

        coeff_tt_E = np.array([
            2*(16./81.),   2*(713./1134.), 2*(38./315.),
            2*(95./162.),  2*(-107./60.),  2*(-19./15.),
            2*(239./756.), 2*(11./9.),     2*(19./27.),
            2*(-7./10.),   2*(3./35.)
        ])

        # -------------------------------------------------------------------------
        # Group 1: IA_tt B-mode, remind:  {alpha, beta, l1, l2, l} (C lines 517-538)
        # -------------------------------------------------------------------------
        terms_tt_B = np.array([
            [0, 0, 0, 0, 0],
            [0, 0, 2, 0, 0],
            [0, 0, 4, 0, 0],
            [0, 0, 2, 2, 0],
            [0, 0, 1, 1, 1],
            [0, 0, 3, 1, 1],
            [0, 0, 0, 0, 2],
            [0, 0, 2, 0, 2],
            [0, 0, 2, 2, 2],
            [0, 0, 1, 1, 3],
        ], dtype=np.int32)

        coeff_tt_B = np.array([
            2*(-41./405.), 2*(-298./567.), 2*(-32./315.),
            2*(-40./81.),  2*(59./45.),    2*(16./15.),
            2*(-2./9.),    2*(-20./27.),   2*(-16./27.),
            2*(2./5.)
        ])

        # -------------------------------------------------------------------------
        # Group 2: IA_ta deltaE1, remind:  {alpha, beta, l1, l2, l} (C lines 540-550)
        # -------------------------------------------------------------------------
        terms_ta_dE1 = np.array([
            [0,  0, 0, 2, 0],
            [0,  0, 0, 2, 2],
            [1, -1, 0, 2, 1],
            [-1, 1, 0, 2, 1],
        ], dtype=np.int32)

        coeff_ta_dE1 = np.array([2*(17./21.), 2*(4./21.), 1., 1.])

        # -------------------------------------------------------------------------
        # Group 3: IA_ta 0E0E, remind:  {alpha, beta, l1, l2, l} (C lines 552-562)
        # -------------------------------------------------------------------------
        terms_ta_0E0E = np.array([
            [0, 0, 0, 0, 0],
            [0, 0, 2, 0, 0],
            [0, 0, 2, 2, 0],
            [0, 0, 0, 4, 0],
        ], dtype=np.int32)

        coeff_ta_0E0E = np.array([29./90., 5./63., 19./18., 19./35.])

        # -------------------------------------------------------------------------
        # Group 4: IA_ta 0B0B, remind:  {alpha, beta, l1, l2, l} (C lines 564-575)
        # -------------------------------------------------------------------------
        terms_ta_0B0B = np.array([
            [0, 0, 0, 0, 0],
            [0, 0, 2, 0, 0],
            [0, 0, 2, 2, 0],
            [0, 0, 0, 4, 0],
            [0, 0, 1, 1, 1],
        ], dtype=np.int32)

        coeff_ta_0B0B = np.array([2./45., -44./63., -8./9., -16./35., 2.])

        # -------------------------------------------------------------------------
        # Group 5: IA_mix A, remind:  {alpha, beta, l1, l2, l} (C lines 577-601)
        # -------------------------------------------------------------------------
        terms_mix_A = np.array([
            [0,  0, 0, 0, 0],
            [0,  0, 2, 0, 0],
            [0,  0, 0, 0, 2],
            [0,  0, 2, 0, 2],
            [0,  0, 1, 1, 1],
            [0,  0, 1, 1, 3],
            [0,  0, 0, 0, 4],
            [1, -1, 0, 0, 1],
            [1, -1, 2, 0, 1],
            [1, -1, 1, 1, 0],
            [1, -1, 1, 1, 2],
            [1, -1, 0, 2, 1],
            [1, -1, 0, 0, 3],
        ], dtype=np.int32)

        coeff_mix_A = np.array([
            2*(-31./210.), 2*(-34./63.), 2*(-47./147.), 2*(-8./63.),
            2*(93./70.),   2*(6./35.),   2*(-8./245.),
            2*(-3./10.),   2*(-1./3.),   2*(1./2.),
            2*(1.),        2*(-1./3.),   2*(-1./5.)
        ])

        # -------------------------------------------------------------------------
        # Group 6: IA_mix D_EE, remind:  {alpha, beta, l1, l2, l} (C lines 603-620)
        # -------------------------------------------------------------------------
        terms_mix_DEE = np.array([
            [0, 0, 0, 0, 0],
            [0, 0, 2, 0, 0],
            [0, 0, 4, 0, 0],
            [0, 0, 0, 0, 2],
            [0, 0, 2, 0, 2],
            [0, 0, 1, 1, 1],
            [0, 0, 3, 1, 1],
            [0, 0, 2, 2, 0],
        ], dtype=np.int32)

        coeff_mix_DEE = np.array([
            2*(-43./540.), 2*(-167./756.), 2*(-19./105.), 2*(1./18.),
            2*(-7./18.),   2*(11./20.),    2*(19./20.),   2*(-19./54.)
        ])

        # -------------------------------------------------------------------------
        # Group 7: IA_mix D_BB, remind:  {alpha, beta, l1, l2, l} (C lines 622-639)
        # -------------------------------------------------------------------------
        terms_mix_DBB = np.array([
            [0, 0, 0, 0, 0],
            [0, 0, 2, 0, 0],
            [0, 0, 4, 0, 0],
            [0, 0, 0, 0, 2],
            [0, 0, 2, 0, 2],
            [0, 0, 1, 1, 1],
            [0, 0, 3, 1, 1],
            [0, 0, 2, 2, 0],
        ], dtype=np.int32)

        coeff_mix_DBB = np.array([
            2*(13./135.), 2*(86./189.), 2*(16./105.), 2*(2./9.),
            2*(4./9.),    2*(-13./15.), 2*(-4./5.),   2*(8./27.)
        ])

        # -------------------------------------------------------------------------
        # Number of input terms (rows) in each group's terms table (C lines 641-664);
        # the anonymous enum of the group IDs (C lines 644-654) as local constants.
        # -------------------------------------------------------------------------
        ID_TT_E = 0
        ID_TT_B = 1
        ID_TA_DE1 = 2
        ID_TA_0E0E = 3
        ID_TA_0B0B = 4
        ID_MIX_A = 5
        ID_MIX_DEE = 6
        ID_MIX_DBB = 7
        NGROUPS = 8

        Nrows = np.empty(NGROUPS, dtype=np.int32)
        Nrows[ID_TT_E] = len(terms_tt_E)  # sizeof(terms_tt_E) / sizeof(terms_tt_E[0])
        Nrows[ID_TT_B] = len(terms_tt_B)
        Nrows[ID_TA_DE1] = len(terms_ta_dE1)
        Nrows[ID_TA_0E0E] = len(terms_ta_0E0E)
        Nrows[ID_TA_0B0B] = len(terms_ta_0B0B)
        Nrows[ID_MIX_A] = len(terms_mix_A)
        Nrows[ID_MIX_DEE] = len(terms_mix_DEE)
        Nrows[ID_MIX_DBB] = len(terms_mix_DBB)

        # -------------------------------------------------------------------------
        # Upper bound on J_table output rows per input term. Each term has three
        # angular momentum couplings (J1, J2, Jk) constrained by the triangle
        # inequality: e.g., J1 ranges from |l-l2| to l+l2, giving l+l2-|l-l2|+1
        # allowed values. The product of the three ranges bounds the output count.
        # (C lines 666-680)
        # -------------------------------------------------------------------------
        Nmax = np.empty(NGROUPS, dtype=np.int32)
        Nmax[ID_TT_E] = Nmax_from_terms(int(Nrows[ID_TT_E]), terms_tt_E)
        Nmax[ID_TT_B] = Nmax_from_terms(int(Nrows[ID_TT_B]), terms_tt_B)
        Nmax[ID_TA_DE1] = Nmax_from_terms(int(Nrows[ID_TA_DE1]), terms_ta_dE1)
        Nmax[ID_TA_0E0E] = Nmax_from_terms(int(Nrows[ID_TA_0E0E]), terms_ta_0E0E)
        Nmax[ID_TA_0B0B] = Nmax_from_terms(int(Nrows[ID_TA_0B0B]), terms_ta_0B0B)
        Nmax[ID_MIX_A] = Nmax_from_terms(int(Nrows[ID_MIX_A]), terms_mix_A)
        Nmax[ID_MIX_DEE] = Nmax_from_terms(int(Nrows[ID_MIX_DEE]), terms_mix_DEE)
        Nmax[ID_MIX_DBB] = Nmax_from_terms(int(Nrows[ID_MIX_DBB]), terms_mix_DBB)

        # -------------------------------------------------------------------------
        # VLAs for J_table outputs (C lines 682-701)
        # -------------------------------------------------------------------------
        jterms_tt_E = np.empty((Nmax[ID_TT_E], NCOLS), dtype=np.int32)
        jterms_tt_B = np.empty((Nmax[ID_TT_B], NCOLS), dtype=np.int32)
        jterms_ta_dE1 = np.empty((Nmax[ID_TA_DE1], NCOLS), dtype=np.int32)
        jterms_ta_0E0E = np.empty((Nmax[ID_TA_0E0E], NCOLS), dtype=np.int32)
        jterms_ta_0B0B = np.empty((Nmax[ID_TA_0B0B], NCOLS), dtype=np.int32)
        jterms_mix_A = np.empty((Nmax[ID_MIX_A], NCOLS), dtype=np.int32)
        jterms_mix_DEE = np.empty((Nmax[ID_MIX_DEE], NCOLS), dtype=np.int32)
        jterms_mix_DBB = np.empty((Nmax[ID_MIX_DBB], NCOLS), dtype=np.int32)

        jcoeff_tt_E = np.empty(Nmax[ID_TT_E])
        jcoeff_tt_B = np.empty(Nmax[ID_TT_B])
        jcoeff_ta_dE1 = np.empty(Nmax[ID_TA_DE1])
        jcoeff_ta_0E0E = np.empty(Nmax[ID_TA_0E0E])
        jcoeff_ta_0B0B = np.empty(Nmax[ID_TA_0B0B])
        jcoeff_mix_A = np.empty(Nmax[ID_MIX_A])
        jcoeff_mix_DEE = np.empty(Nmax[ID_MIX_DEE])
        jcoeff_mix_DBB = np.empty(Nmax[ID_MIX_DBB])

        # -------------------------------------------------------------------------
        # Expand each group's input terms via J_table into (alpha, beta, J1, J2, Jk) rows.
        # Njterms[g] is the actual number of output rows for group g (≤ Nmax[g]). (C lines 703-715)
        # -------------------------------------------------------------------------
        Njterms = np.empty(NGROUPS, dtype=np.int32)
        Njterms[ID_TT_E] = utils_cfastpt.J_table(NCOLS, int(Nrows[ID_TT_E]), terms_tt_E, coeff_tt_E,
                                                 jterms_tt_E, jcoeff_tt_E)
        Njterms[ID_TT_B] = utils_cfastpt.J_table(NCOLS, int(Nrows[ID_TT_B]), terms_tt_B, coeff_tt_B,
                                                 jterms_tt_B, jcoeff_tt_B)
        Njterms[ID_TA_DE1] = utils_cfastpt.J_table(NCOLS, int(Nrows[ID_TA_DE1]), terms_ta_dE1, coeff_ta_dE1,
                                                   jterms_ta_dE1, jcoeff_ta_dE1)
        Njterms[ID_TA_0E0E] = utils_cfastpt.J_table(NCOLS, int(Nrows[ID_TA_0E0E]), terms_ta_0E0E, coeff_ta_0E0E,
                                                    jterms_ta_0E0E, jcoeff_ta_0E0E)
        Njterms[ID_TA_0B0B] = utils_cfastpt.J_table(NCOLS, int(Nrows[ID_TA_0B0B]), terms_ta_0B0B, coeff_ta_0B0B,
                                                    jterms_ta_0B0B, jcoeff_ta_0B0B)
        Njterms[ID_MIX_A] = utils_cfastpt.J_table(NCOLS, int(Nrows[ID_MIX_A]), terms_mix_A, coeff_mix_A,
                                                  jterms_mix_A, jcoeff_mix_A)
        Njterms[ID_MIX_DEE] = utils_cfastpt.J_table(NCOLS, int(Nrows[ID_MIX_DEE]), terms_mix_DEE, coeff_mix_DEE,
                                                    jterms_mix_DEE, jcoeff_mix_DEE)
        Njterms[ID_MIX_DBB] = utils_cfastpt.J_table(NCOLS, int(Nrows[ID_MIX_DBB]), terms_mix_DBB, coeff_mix_DBB,
                                                    jterms_mix_DBB, jcoeff_mix_DBB)

        # -------------------------------------------------------------------------
        # -------------------------------------------------------------------------
        # Concatenate all groups into single arrays
        # -------------------------------------------------------------------------
        # -------------------------------------------------------------------------

        # Pointers to the per-group J_table output arrays (C lines 723-743)
        jterms_ptrs = [
            jterms_tt_E,
            jterms_tt_B,
            jterms_ta_dE1,
            jterms_ta_0E0E,
            jterms_ta_0B0B,
            jterms_mix_A,
            jterms_mix_DEE,
            jterms_mix_DBB
        ]
        jcoeff_ptrs = [
            jcoeff_tt_E,
            jcoeff_tt_B,
            jcoeff_ta_dE1,
            jcoeff_ta_0E0E,
            jcoeff_ta_0B0B,
            jcoeff_mix_A,
            jcoeff_mix_DEE,
            jcoeff_mix_DBB
        ]

        # -----------------------------------------------------------------------
        # Concatenate all NGROUPS J_table outputs into flat arrays for a single
        # J_abJ1J2Jk call. Each group g contributes Njterms[g] rows starting
        # at offset starts[g]. The flat arrays (alpha_all, beta_all, J1_all,
        # J2_all, Jk_all, coeff_all) are indexed from 0 to Ntotal-1.
        #
        # Note: after J_table expansion, the column meaning changed from the
        # input layout {alpha, beta, l1, l2, l} to {alpha, beta, J1, J2, Jk}.
        # Columns 0-1 (alpha, beta) are copied through unchanged by J_table.
        # Columns 2-4 were overwritten: l1->J1, l2->J2, l->Jk.
        # (C lines 745-787)
        # -----------------------------------------------------------------------
        Ntotal = 0
        starts = np.empty(NGROUPS, dtype=np.int32)
        for g in range(NGROUPS):
            starts[g] = Ntotal
            Ntotal += int(Njterms[g])

        # The anonymous enum of the expanded columns (C lines 763-769), as local constants.
        JCOL_ID_ALPHA = 0
        JCOL_ID_BETA = 1
        JCOL_ID_J1 = 2
        JCOL_ID_J2 = 3
        JCOL_ID_JK = 4

        alpha_all = np.empty(Ntotal, dtype=np.int32)
        beta_all = np.empty(Ntotal, dtype=np.int32)
        J1_all = np.empty(Ntotal, dtype=np.int32)
        J2_all = np.empty(Ntotal, dtype=np.int32)
        Jk_all = np.empty(Ntotal, dtype=np.int32)
        coeff_all = np.empty(Ntotal)
        for g in range(NGROUPS):
            off = int(starts[g])
            for i in range(Njterms[g]):
                alpha_all[off+i] = jterms_ptrs[g][i][JCOL_ID_ALPHA]
                beta_all[off+i] = jterms_ptrs[g][i][JCOL_ID_BETA]
                J1_all[off+i] = jterms_ptrs[g][i][JCOL_ID_J1]
                J2_all[off+i] = jterms_ptrs[g][i][JCOL_ID_J2]
                Jk_all[off+i] = jterms_ptrs[g][i][JCOL_ID_JK]
                coeff_all[off+i] = jcoeff_ptrs[g][i]

        # -----------------------------------------------------------------------
        # Single J_abJ1J2Jk call with all ~184 terms.
        #
        # J_abJ1J2Jk expects double **Fy where Fy[i] points to an array of
        # Nk doubles for term i's output. We allocate one contiguous block
        # (Fy_flat) and set up an array of pointers (Fy_ptrs) into it:
        #
        #   Fy_flat:  [--- term 0 ---][--- term 1 ---]...[--- term Ntotal-1 ---]
        #              ^               ^                   ^
        #   Fy_ptrs:  [0]             [1]                 [Ntotal-1]
        #
        # After the J_abJ1J2Jk call, Fy_ptrs[i][j] = result for term i at
        # k-point j.
        # -----------------------------------------------------------------------
        # the work arrays and the FFTLog configuration depend only on the
        # grids (Ntotal is fixed by the hardcoded term tables), so they
        # persist across cosmologies and rebuild only when Ntable changes
        # (the cache[1] stamp below still holds the pre-rebuild value here)
        # (C lines 789-838)
        fpt_config = _get_FPT_IA_fpt_config
        if None is _get_FPT_IA_Fy_flat or basics.fdiff2(cache[1], structs.Ntable.random):
            if _get_FPT_IA_Fy_flat is not None:
                # free(Fy_ptrs), free(Fy_flat): nothing in Python
                _get_FPT_IA_Fy_ptrs = None
                _get_FPT_IA_Fy_flat = None
            _get_FPT_IA_Fy_flat = np.empty(Ntotal * Nk)
            if None is _get_FPT_IA_Fy_flat:
                log.log_fatal("malloc failed")
                raise SystemExit(1)
            _get_FPT_IA_Fy_ptrs = np.full(Ntotal, None, dtype=object)
            if None is _get_FPT_IA_Fy_ptrs:
                log.log_fatal("malloc failed")
                raise SystemExit(1)
            for i in range(Ntotal):
                _get_FPT_IA_Fy_ptrs[i] = _get_FPT_IA_Fy_flat[i * Nk:]  # Fy_flat + i * Nk
            fpt_config.c_window_width = 0.65
            # N_pad and N_extrap are point counts, but what they protect is a
            # LENGTH in ln k (span = count * dlnk). The FFTLog convolution is
            # circular: N_pad zero-pads so the slowly decaying kernel tails do
            # not wrap around and alias into the physical k range, and N_extrap
            # extends P(k) as power laws so the array does not end in a sharp
            # step whose Gibbs ringing (only partly damped by c_window_width)
            # would contaminate the spectra near the k-range edges. Scaling the
            # counts with Nk/Nout keeps all three spans exactly as validated on
            # the C's own single grid, for any internal-grid density.
            fpt_config.N_pad = int(math.ceil(1500. * Nk / float(Nout)))
            fpt_config.N_extrap_low = int(math.ceil(500. * Nk / float(Nout)))
            fpt_config.N_extrap_high = int(math.ceil(500. * Nk / float(Nout)))
        Fy_flat = _get_FPT_IA_Fy_flat
        Fy_ptrs = _get_FPT_IA_Fy_ptrs

        # The FFTLog terms (C lines 840-850).
        cfastpt.J_abJ1J2Jk(k,           # input k grid, length N
                           Pin,         # input power spectrum P(k)
                           Nk,          # number of input k points (before padding)
                           alpha_all,   # biasing exponent 1 per term: nu1 = -2 - alpha[i]
                           beta_all,    # biasing exponent 2 per term: nu2 = -2 - beta[i]
                           J1_all,      # angular momentum coupling 1 per term (indexes g_m cache)
                           J2_all,      # angular momentum coupling 2 per term (indexes g_m cache)
                           Jk_all,      # angular momentum coupling 3 per term (indexes g_m cache)
                           Ntotal,      # number of terms to compute
                           fpt_config,  # padding/windowing config (N_pad, c_window_width, etc.)
                           Fy_ptrs)     # output: Fy[i][j] = result for term i at k-point j

        # -----------------------------------------------------------------------
        # Accumulate J_abJ1J2Jk results into the 8 FPTIA output arrays.
        #
        # Each group's result is a weighted sum over its terms:
        #   output[j] = sum_i  coeff_all[i] * Fy[i][j]
        #
        # The mapping from group ID to FPTIA.tab index:
        #   ID_TT_E    → FPTIA.tab[0]   (IA_tt E-mode)
        #   ID_TT_B    → FPTIA.tab[1]   (IA_tt B-mode)
        #   ID_TA_DE1  → FPTIA.tab[2]   (IA_ta deltaE1)
        #   ID_TA_0E0E → FPTIA.tab[4]   (IA_ta 0E0E)
        #   ID_TA_0B0B → FPTIA.tab[5]   (IA_ta 0B0B)
        #   ID_MIX_A   → FPTIA.tab[6]   (IA_mix A)
        #   ID_MIX_DEE → FPTIA.tab[8]   (IA_mix D_EE)
        #   ID_MIX_DBB → FPTIA.tab[9]   (IA_mix D_BB)
        #
        # Note: FPTIA.tab[3] (deltaE2) and FPTIA.tab[7] (mix B) are computed
        # separately below via direct convolution, not J_abJ1J2Jk.
        # (C lines 853-893)
        # -----------------------------------------------------------------------
        outputs = [None] * NGROUPS
        outputs[ID_TT_E] = tab_int[0]
        outputs[ID_TT_B] = tab_int[1]
        outputs[ID_TA_DE1] = tab_int[2]
        outputs[ID_TA_0E0E] = tab_int[4]
        outputs[ID_TA_0B0B] = tab_int[5]
        outputs[ID_MIX_A] = tab_int[6]
        outputs[ID_MIX_DEE] = tab_int[8]
        outputs[ID_MIX_DBB] = tab_int[9]

        # OpenMP: parallel for over g (C line 882)
        for g in range(NGROUPS):
            # Zero the output array, then accumulate the weighted sum of all
            # terms belonging to this group (indices starts[g] .. starts[g]+Njterms[g]-1)
            outputs[g][:Nk] = 0.0  # memset
            for i in range(starts[g], starts[g] + Njterms[g]):
                c = coeff_all[i]                # combined coefficient A*B
                row = Fy_flat[i * Nk:]          # term i's result array
                for j in range(Nk):
                    outputs[g][j] += c * row[j]

        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # Next section is gonna need the following definitions (C lines 900-911)
        dL = math.log(k[1] / k[0])  # log-spacing of k grid
        Ncut = int(math.floor(3. / dL))  # transition index from exact to asymptotic

        exps = np.empty(2*Nk - 1)
        if None is exps:
            log.log_fatal("malloc failed"); raise SystemExit(1)
        for i in range(2*Nk-1):
            # Precompute r = k'/k ratios for all convolution offsets
            exps[i] = math.exp(-dL * (i - Nk + 1))

        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # IA_ta deltaE2 term: direct convolution (not via J_abJ1J2Jk).
        #
        # Computes P_deltaE2(k) = 2 * k^3 / (896 * pi^2) * Pin(k) * [Pin ⊛ f](k) * dL
        #
        # This is C_{0|0E} of Blazek et al. 2019 (arXiv:1708.09247), the
        # density-weighted tidal-alignment part of the density-shape (GI)
        # correlator: a P_13-like integral, Pin(k) times a convolution of Pin
        # with an angular kernel. The leading 2 is its prefactor, which
        # FAST-PT's IA_ta also applies; the 1/(896 pi^2) comes from the
        # angular integration of the kernel.
        #
        # Array index i of f stands for s = dL*(i - Nk + 1) and for the ratio
        # r = exp(-s) = k'/k, so low indices hold r >> 1 and high indices
        # r << 1. The convolution kernel f(r) has three regimes:
        #   r >> 1 (index far below the midpoint): asymptotic expansion in
        #          negative powers of r
        #   r ~ 1  (near the midpoint): exact closed form with the
        #          log(|r-1|/(r+1)) term
        #   r << 1 (index far above the midpoint): asymptotic expansion in
        #          positive powers of r
        #
        # The cutoff Ncut = floor(3/dL) switches between the exact formula and
        # the asymptotic expansions near |s| = 3, as FAST-PT does. The exact
        # formula has a log singularity at r=1, so the midpoint f[Nk-1] is set
        # analytically. (C lines 913-1006; a C block scope)
        # Question (see the page, Tests to run 3): the switch is asymmetric, Region 1 ends at Nk-1-Ncut and
        # Region 3 at Nk-1+Ncut, so the exact form covers Ncut points below the midpoint and Ncut-1 above it.
        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        f = np.empty(2*Nk - 1)
        if None is f:
            log.log_fatal("malloc failed"); raise SystemExit(1)

        # Region 1: r >> 1 (asymptotic expansion for large r) (C lines 954-960)
        i = 0
        while i < Nk-1-Ncut:
            r = exps[i]
            r2 = r*r; r4 = r2*r2; r6 = r4*r2; r8 = r4*r4; r10 = r8*r2
            f[i] = r * (768./7 - 256/(7293.*r10) - 256/(3003.*r8)
                        - 256/(1001.*r6) - 256/(231.*r4) - 256/(21.*r2))
            i += 1

        # Region 2: r ~ 1, below midpoint (exact closed-form with log term) (C lines 962-968)
        while i < Nk-1:
            r = exps[i]
            r2 = r*r; r3 = r2*r; r4 = r2*r2; r5 = r4*r; r6 = r4*r2; r7 = r6*r
            f[i] = r * (30. + 146*r2 - 110*r4 + 30*r6
                        + math.log(math.fabs(r-1.)/(r+1.)) * (15./r - 60.*r + 90*r3 - 60*r5 + 15*r7))
            i += 1

        # Region 3: r ~ 1, above midpoint (same exact formula, mirrored) (C lines 970-976)
        i = Nk
        while i < Nk-1+Ncut:
            r = exps[i]
            r2 = r*r; r3 = r2*r; r4 = r2*r2; r5 = r4*r; r6 = r4*r2; r7 = r6*r
            f[i] = r * (30. + 146*r2 - 110*r4 + 30*r6
                        + math.log(math.fabs(r-1.)/(r+1.)) * (15./r - 60.*r + 90*r3 - 60*r5 + 15*r7))
            i += 1

        # Region 4: r << 1 (asymptotic expansion for small r) (C lines 978-985)
        while i < 2*Nk-1:
            r = exps[i]
            r2 = r*r; r4 = r2*r2; r6 = r4*r2; r8 = r4*r4; r10 = r8*r2; r12 = r6*r6; r14 = r8*r6
            f[i] = r * (256*r2 - 256*r4 + (768*r6)/7.
                        - (256*r8)/21. - (256*r10)/231.
                        - (256*r12)/1001. - (256*r14)/3003.)
            i += 1

        # Midpoint: r = 1 exactly (analytic limit of the closed-form expression) (C lines 987-988)
        f[Nk-1] = 96.

        # Convolve Pin with the kernel f, then extract and normalize (C lines 990-996)
        g = np.empty(3*Nk - 2)
        if None is g:
            log.log_fatal("malloc failed"); raise SystemExit(1)

        utils_complex_cfastpt.fftconvolve_real(Pin, f, Nk, 2*Nk-1, g)

        # P_deltaE2(k) = 2 * k^3 / (896 * pi^2) * Pin(k) * [Pin ⊛ f](k) * dL (C lines 998-1002)
        for i in range(Nk):
            ki3 = k[i] * k[i] * k[i]
            tab_int[3][i] = 2. * ki3 / (896.*math.pi*math.pi) * Pin[i] * g[Nk-1+i] * dL

        # free(g), free(f): nothing in Python (C lines 1004-1005)
        g = None
        f = None

        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # IA_mix B term: direct convolution (not via J_abJ1J2Jk).
        #
        # Computes P_B(k) = 4 * k^3 / (2 * pi^2) * Pin(k) * [Pin ⊛ f](k) * dL
        #
        # This is B_{0|E2} of Blazek et al. 2019 (arXiv:1708.09247), the
        # tidal-torquing part of the density-shape (GI) correlator. "B" names
        # the term: it is an E-mode contribution, not a B mode. Like deltaE2
        # it is a P_13-like integral, Pin(k) times a convolution of Pin with
        # an angular kernel; the 4 is its prefactor, which FAST-PT's IA_mix
        # also applies to this output (P_Btype2).
        #
        # Same structure as the deltaE2 kernel but with a different convolution
        # kernel f(r), the same index-to-r map (low indices hold r >> 1, high
        # indices r << 1) and three regimes:
        #   r >> 1 (index far below the midpoint): asymptotic expansion in
        #          negative powers of r
        #   r ~ 1  (near the midpoint): exact closed form with the
        #          log(|r-1|/(r+1)) term and the (r^2-1)^4 factor from the
        #          angular integral
        #   r << 1 (index far above the midpoint): asymptotic expansion in
        #          positive powers of r
        #
        # The overall /2 factor in each region is part of the kernel normalization.
        #
        # r = exp(-dL*(i - Nk + 1)) maps array index i to the ratio k'/k.
        # Ncut = floor(3/dL) sets the transition between exact and asymptotic forms.
        # (C lines 1008-1112; a C block scope)
        # Question (see the page, Tests to run 3): the same asymmetric switch as for deltaE2.
        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        # -----------------------------------------------------------------------
        f = np.empty(2*Nk - 1)
        if None is f:
            log.log_fatal("malloc failed"); raise SystemExit(1)

        # Region 1: r >> 1 (asymptotic expansion for large r) (C lines 1051-1057)
        i = 0
        while i < Nk-1-Ncut:
            r = exps[i]
            r2 = r*r; r4 = r2*r2; r6 = r4*r2; r8 = r4*r4; r10 = r8*r2; r12 = r6*r6
            f[i] = r * (-16./147 - 16/(415701.*r12) - 32/(357357.*r10) - 16/(63063.*r8)
                        - 64/(63063.*r6) - 16/(1617.*r4) + 32/(441.*r2)) / 2.
            i += 1

        # Region 2: r ~ 1, below midpoint (exact closed-form with log term)
        # The (r^2-1)^4 factor arises from the angular integration of the
        # IA_mix kernel; rm1_4 = (r^2 - 1)^4 is precomputed to avoid pow(). (C lines 1059-1070)
        while i < Nk-1:
            r = exps[i]
            r2 = r*r; r3 = r2*r; r4 = r2*r2; r6 = r4*r2; r8 = r4*r4
            rm1 = r2 - 1.
            rm1_2 = rm1*rm1; rm1_4 = rm1_2*rm1_2
            f[i] = r * ((2. * r * (225. - 600.*r2 + 1198.*r4 - 600.*r6 + 225.*r8)
                         + 225. * rm1_4 * (r2 + 1.) * math.log(math.fabs(r-1.)/(r+1.))) / (20160.*r3)
                        - 29./315.*r2) / 2.
            i += 1

        # Region 3: r ~ 1, above midpoint (same exact formula, mirrored) (C lines 1072-1081)
        i = Nk
        while i < Nk-1+Ncut:
            r = exps[i]
            r2 = r*r; r3 = r2*r; r4 = r2*r2; r6 = r4*r2; r8 = r4*r4
            rm1 = r2 - 1.
            rm1_2 = rm1*rm1; rm1_4 = rm1_2*rm1_2
            f[i] = r * ((2. * r * (225. - 600.*r2 + 1198.*r4 - 600.*r6 + 225.*r8)
                         + 225. * rm1_4 * (r2 + 1.) * math.log(math.fabs(r-1.)/(r+1.))) / (20160.*r3)
                        - 29./315.*r2) / 2.
            i += 1

        # Region 4: r << 1 (asymptotic expansion for small r) (C lines 1083-1090)
        while i < 2*Nk-1:
            r = exps[i]
            r2 = r*r; r4 = r2*r2; r6 = r4*r2; r8 = r4*r4; r10 = r8*r2; r12 = r6*r6; r14 = r8*r6; r16 = r8*r8
            f[i] = r * ((-16*r4)/147. + (32*r6)/441. - (16*r8)/1617.
                        - (64*r10)/63063. - (16*r12)/63063. - (32*r14)/357357.
                        - (16*r16)/415701.) / 2.
            i += 1

        # Midpoint: r = 1 exactly (analytic limit of the closed-form expression) (C lines 1092-1093)
        f[Nk-1] = -1./42.

        # Convolve Pin with the kernel f, then extract and normalize (C lines 1095-1101)
        g = np.empty(3*Nk - 2)
        if None is g:
            log.log_fatal("malloc failed"); raise SystemExit(1)

        utils_complex_cfastpt.fftconvolve_real(Pin, f, Nk, 2*Nk-1, g)

        # P_B(k) = 4 * k^3 / (2 * pi^2) * Pin(k) * [Pin ⊛ f](k) * dL
        # The 4 is the prefactor of B_{0|E2} (see the block header above). (C lines 1103-1108)
        for i in range(Nk):
            ki3 = k[i] * k[i] * k[i]
            tab_int[7][i] = 4. * ki3 / (2.*math.pi*math.pi) * Pin[i] * g[Nk-1+i] * dL

        # free(g), free(f), free(exps): nothing in Python (C lines 1110-1114)
        g = None
        f = None
        exps = None

        # The output grid, P_lin on it, and the regridding (C lines 1116-1126).
        if tab_int is not structs.FPTIA.tab:
            dl = (lim[1] - lim[0]) / Nout
            # OpenMP: parallel for over i (C line 1118)
            for i in range(Nout):
                structs.FPTIA.tab[10][i] = math.exp(lim[0] + i*dl)
                structs.FPTIA.tab[11][i] = cosmo3D.p_lin(structs.FPTIA.tab[10][i], 1.0)
            rows = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int32)
            fpt_regrid(tab_int, Nk, structs.FPTIA.tab, Nout, rows, 10, _get_FPT_IA_regrid_coeff,
                       lim[1] - lim[0])

        # The cache stamps (C lines 1128-1129).
        cache[0] = structs.cosmology.random
        cache[1] = structs.Ntable.random
