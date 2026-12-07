"""The redshift-dependent amplitudes of the intrinsic-alignment model: C1 (NLA), C2 (tidal torquing), and b_TA, with
the older luminosity-function model of the NLA amplitude.

Translates cosmolike/IA.h and cosmolike/IA.c (cocoa-cosmolike-core 3ab49b0).

Layout of the IA nuisance array nuisance.ia[row][column] for each redshift model nuisance.IA (IA.h) (C lines 12-38).

IA_NLA_LF: the luminosity- and redshift-dependent NLA amplitude of Joachimi et al. 2011 (arXiv:1008.3491), averaged
over the red-galaxy luminosity function and multiplied by the red fraction f_red, with the high-redshift slope and the
six luminosity-function nuisance parameters of Krause, Eifler & Blazek 2016 (arXiv:1506.08730, Secs. 2.1, 4.1 and
5.1); see A_IA_Joachimi below.
  ia[0][0] = A_ia          (also IA_REDSHIFT_EVOLUTION)
  ia[0][1] = eta_ia        (also IA_REDSHIFT_EVOLUTION)
  ia[0][2] = eta_ia_highz
  ia[0][3] = beta_ia
  ia[0][4] = LF_alpha
  ia[0][5] = LF_P
  ia[0][6] = LF_Q
  ia[0][7] = LF_red_alpha
  ia[0][8] = LF_red_P
  ia[0][9] = LF_red_Q
IA_REDSHIFT_EVOLUTION: one power law in (1+z)/(1+z0), shared by all source bins (1+z0 = nuisance.oneplusz0_ia)
  ia[0][0] = A1 (A_ia), ia[0][1] = eta1 (eta_ia)
  ia[1][0] = A2,        ia[1][1] = eta2   (tidal torquing)
  ia[2][0] = b_TA                          (density weighting)
IA_REDSHIFT_BINNING: one value per source bin n
  ia[0][n] = A1, ia[1][n] = A2, ia[2][n] = b_TA
A2 and b_TA multiply only the TATT one-loop terms.
"""

import math

import numpy as np

from pycosmolike._cosmolike.cosmolike import structs
from pycosmolike.numerics import log

# Model codes (C lines 7-13 of IA.h): nuisance.IA_MODEL, then nuisance.IA.
IA_MODEL_NLA = 0
IA_MODEL_TATT = 1

NO_IA = 0
IA_NLA_LF = 1
IA_REDSHIFT_BINNING = 2
IA_REDSHIFT_EVOLUTION = 3

# Luminosity-function coefficients, file-level statics (C lines 40-56).
LF_coefficients = np.array([
    [-1., 0., 0., 0., 0.],
    [-1., 0., 0., 0., 0.]
])  # { Phistat, alpha, Mstar, Q, P} [0][] = red, [1][] = all

LF_coefficients_GAMA = np.array([
    [1.11e-3, -0.57, -20.34, 1.8, -1.2],
    [0.94e-3, -1.23, -20.70, 0.7, 1.8]
])  # from GAMA survey http://arxiv.org/pdf/1111.0166v2.pdf

LF_coefficients_DEEP2 = np.array([
    [1.11e-3, -0.57, -20.34, 1.20, -1.15],
    [0.94e-3, -1.23, -20.70, 1.23, -.3]
])  # P,Q from DEEP2 (B-band), otherwise GAMA

# ---------------------------------------------------------------------------
# k+e corrections for early types, restframe r band at
# z = 0.,0.1,..,3.0; interpolated from
# http://vizier.u-strasbg.fr/viz-bin/VizieR?-source=J/A%2BAS/122/399
# (C lines 58-70)
# ---------------------------------------------------------------------------
KE = np.array([
    0.,    -0.018,  0.013,  0.043,  0.091,  0.236,  0.449,
    0.667,  0.827,  0.907,  0.916,  0.91,   0.932,  0.901,
    0.835,  0.735,  0.594,  0.427,  0.179, -0.025, -0.226,
    -0.423, -0.591, -0.754, -0.913, -1.061, -1.181, -1.301,
    -1.421, -1.541, -1.661
])

# Static local of M_abs (C line 92): the lazy copy of KE; NULL until the first call.
_M_abs_table = None


def A_IA_Joachimi(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("A_IA_Joachimi: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/IA.py, A_IA_Joachimi)")


# ---------------------------------------------------------------------------
# Linear (tidal alignment, NLA) IA amplitude of source bins n1 and n2 at
# scale factor a:
#
#   res[i] = A1(z, n_i) * Omega_m * c1rhocrit_ia / D(a),   i = 0, 1
#
# with D(a) = growfac_a, the linear growth factor normalized to D(1) = 1,
# and c1rhocrit_ia the dimensionless product Cbar1 rho_crit of the
# SuperCOSMOS normalization (Bridle & King 2007). A1 by nuisance.IA, with
# the parameters listed at the top of this file:
#
#   NO_IA                   0
#   IA_NLA_LF               A_IA_Joachimi(a), the same for both bins
#   IA_REDSHIFT_BINNING     ia[0][n_i]
#   IA_REDSHIFT_EVOLUTION   ia[0][0] * ((1+z)/(1+z0))^ia[0][1]
#
# The 1/D(a) keeps the alignment at its formation value: the shapes
# respond to the tidal field at formation, while the density field they
# are correlated with keeps growing as D(a).
#
# The returned amplitude is positive for A1 > 0. Blazek et al. 2019
# (arXiv:1708.09247) write the coefficient of the tidal field as
# C1 = -A1 Cbar1 rho_crit Omega_m / D: galaxies align radially towards
# overdensities, opposite to the tangential lensing shear. The callers
# apply that minus sign: they subtract W_source * IA_A1_Z1 from the
# lensing kernel (cosmo2D.c, cosmo2D_cluster.c, covariances/). The
# COCOA warnings in the body compare with C1_TA of the original CosmoLike
# TATT code (cosmo2D_fullsky_TATT.c, not part of this library), which
# carried the sign itself.
# ---------------------------------------------------------------------------
def IA_A1_Z1Z2(a: float, growfac_a: float, n1: int, n2: int, res: np.ndarray) -> None:
    """The NLA amplitude C1 of source bins n1 and n2, A1 Omega_m c1rhocrit_ia / D(a), without the minus sign.

    Translates: cosmolike/IA.c#IA_A1_Z1Z2 (3ab49b0)

    a: scale factor, a > 0; growfac_a: D(a), normalized to D(1) = 1; n1, n2: source bins; res: output array of 2,
    written in place (res[0] for bin n1, res[1] for bin n2). Returns nothing.
    """
    # COCOA (WARNING): THERE IS MINUS SIGN DIFFERENCE COMPARED TO C1_TA
    # COCOA (WARNING): IN ORIGINAL COSMOLIKE (SEE: cosmo2D_fullsky_TATT.c)

    # Range check (C lines 305-309).
    if not (a > 0):
        log.log_fatal("a>0 not true")
        raise SystemExit(1)

    # A1 by the redshift model (C lines 311-347).
    A_Z1 = 0.0
    A_Z2 = 0.0

    if structs.nuisance.IA == NO_IA:
        A_Z1 = 0.0
        A_Z2 = 0.0
    elif structs.nuisance.IA == IA_NLA_LF:
        A_Z1 = A_IA_Joachimi(a)
        A_Z2 = A_Z1
    elif structs.nuisance.IA == IA_REDSHIFT_BINNING:
        A_Z1 = structs.nuisance.ia[0, n1]
        A_Z2 = structs.nuisance.ia[0, n2]
    elif structs.nuisance.IA == IA_REDSHIFT_EVOLUTION:
        A_IA = structs.nuisance.ia[0, 0]
        eta = structs.nuisance.ia[0, 1]
        A_Z1 = A_IA*math.pow((1.0/a)/structs.nuisance.oneplusz0_ia, eta)
        A_Z2 = A_Z1
    else:
        log.log_fatal("nuisance.IA = %d not supported", structs.nuisance.IA)
        raise SystemExit(1)

    # The amplitudes (C lines 349-351).
    # Question (see the page, question 1; structs.c, question 1): c1rhocrit_ia is 0.01389, not 0.0134.
    x = structs.cosmology.Omega_m*structs.nuisance.c1rhocrit_ia/growfac_a
    res[0] = A_Z1 * x
    res[1] = A_Z2 * x


def IA_A1_Z1(a: float, growfac_a: float, n1: int) -> float:
    """The NLA amplitude C1 of one source bin (IA_A1_Z1Z2 for one bin).

    Translates: cosmolike/IA.c#IA_A1_Z1 (3ab49b0)

    a: scale factor; growfac_a: D(a); n1: source bin. Returns C1.
    """
    # One bin (C lines 356-358).
    res = np.zeros(2)
    IA_A1_Z1Z2(a, growfac_a, n1, n1, res)
    return res[0]


# ---------------------------------------------------------------------------
# Tidal-torquing (TATT) IA amplitude of source bins n1 and n2 at scale
# factor a:
#
#   res[i] = A2(z, n_i) * Omega_m * c1rhocrit_ia / D(a)^2,   i = 0, 1
#
# with one 1/D per power of the tidal field in the quadratic term. A2 by
# nuisance.IA: 0 (NO_IA), ia[1][n_i] (IA_REDSHIFT_BINNING),
# ia[1][0] * ((1+z)/(1+z0))^ia[1][1] (IA_REDSHIFT_EVOLUTION); IA_NLA_LF
# has no torquing amplitude and stops with an error.
#
# Blazek et al. 2019 (arXiv:1708.09247) write the coefficient of the
# quadratic tidal field as C2 = 5 A2 Cbar1 rho_crit Omega_m^2
# / (Omega_m,fid D^2), positive for A2 > 0 (no minus sign, unlike C1).
# This amplitude leaves out the 5, which the callers apply (5 C2 in the
# terms linear in C2, 25 in the C2^2 term; cosmo2D.c,
# covariances/ia_cov.c), and carries one power of Omega_m, the scaling
# the DES Y1 cosmic-shear analysis adopted for C1 and C2 alike (Troxel et
# al. 2018, as noted by Blazek et al. 2019). The COCOA warning in the
# body compares with C2_TT of the original CosmoLike TATT code, which
# included the 5.
# ---------------------------------------------------------------------------
def IA_A2_Z1Z2(a: float, growfac_a: float, n1: int, n2: int, res: np.ndarray) -> None:
    """The tidal-torquing amplitude C2 of source bins n1 and n2, A2 Omega_m c1rhocrit_ia / D(a)^2, without the 5.

    Translates: cosmolike/IA.c#IA_A2_Z1Z2 (3ab49b0)

    Parameters as IA_A1_Z1Z2: res is written in place. Returns nothing.
    """
    # COCOA (WARNING): THERE IS factor x5 DIFFERENCE COMPARED TO C2_TT
    # COCOA (WARNING): IN ORIGINAL COSMOLIKE (SEE: cosmo2D_fullsky_TATT.c)

    # Range check (C lines 394-398).
    if not (a > 0):
        log.log_fatal("a>0 not true")
        raise SystemExit(1)

    # A2 by the redshift model (C lines 400-436).
    A2_Z1 = 0.0
    A2_Z2 = 0.0

    if structs.nuisance.IA == NO_IA:
        A2_Z1 = 0.0
        A2_Z2 = 0.0
    elif structs.nuisance.IA == IA_NLA_LF:
        log.log_fatal("IA_NLA_LF TT not supported")
        raise SystemExit(1)
    elif structs.nuisance.IA == IA_REDSHIFT_BINNING:
        A2_Z1 = structs.nuisance.ia[1, n1]
        A2_Z2 = structs.nuisance.ia[1, n2]
    elif structs.nuisance.IA == IA_REDSHIFT_EVOLUTION:
        A_IA = structs.nuisance.ia[1, 0]
        eta = structs.nuisance.ia[1, 1]
        # Question (see the page, question 4): written 1/(a (1+z0)) here, (1/a)/(1+z0) for A1; the same number.
        A2_Z1 = A_IA*math.pow(1.0/(a*structs.nuisance.oneplusz0_ia), eta)
        A2_Z2 = A2_Z1
    else:
        log.log_fatal("nuissance.IA = %d not supported", structs.nuisance.IA)
        raise SystemExit(1)

    # The amplitudes (C lines 438-440).
    x = structs.cosmology.Omega_m*structs.nuisance.c1rhocrit_ia/(growfac_a*growfac_a)
    res[0] = A2_Z1 * x
    res[1] = A2_Z2 * x


def IA_A2_Z1(a: float, growfac_a: float, n1: int) -> float:
    """The tidal-torquing amplitude C2 of one source bin (IA_A2_Z1Z2 for one bin).

    Translates: cosmolike/IA.c#IA_A2_Z1 (3ab49b0)

    a: scale factor; growfac_a: D(a); n1: source bin. Returns C2.
    """
    # One bin (C lines 445-447).
    res = np.zeros(2)
    IA_A2_Z1Z2(a, growfac_a, n1, n1, res)
    return res[0]


# ---------------------------------------------------------------------------
# Density-weighting coefficient b_TA of source bins n1 and n2 (TATT). The
# tidal-alignment term weighted by the local density, C1delta (delta s),
# has C1delta = b_TA C1 (Blazek et al. 2019, arXiv:1708.09247; b_TA = 1
# is pure density weighting of sources with linear bias 1). b_TA by
# nuisance.IA: 1 (NO_IA, where C1 = 0 anyway), ia[2][n_i]
# (IA_REDSHIFT_BINNING), ia[2][0] for every bin and redshift
# (IA_REDSHIFT_EVOLUTION); IA_NLA_LF stops with an error. a and
# growfac_a are unused.
# ---------------------------------------------------------------------------
def IA_BTA_Z1Z2(a: float, growfac_a: float, n1: int, n2: int, res: np.ndarray) -> None:
    """The density-weighting coefficient b_TA of source bins n1 and n2 (TATT); a and growfac_a are unused.

    Translates: cosmolike/IA.c#IA_BTA_Z1Z2 (3ab49b0)

    Parameters as IA_A1_Z1Z2: res is written in place. Returns nothing.
    """
    # b_TA by the redshift model (C lines 466-499).
    BTA_Z1 = 0.0
    BTA_Z2 = 0.0

    if structs.nuisance.IA == NO_IA:
        BTA_Z1 = 1.0
        BTA_Z2 = 1.0
    elif structs.nuisance.IA == IA_NLA_LF:
        log.log_fatal("IA_NLA_LF BTA not supported")
        raise SystemExit(1)
    elif structs.nuisance.IA == IA_REDSHIFT_BINNING:
        BTA_Z1 = structs.nuisance.ia[2, n1]
        BTA_Z2 = structs.nuisance.ia[2, n2]
    elif structs.nuisance.IA == IA_REDSHIFT_EVOLUTION:
        BTA_Z1 = structs.nuisance.ia[2, 0]
        BTA_Z2 = BTA_Z1
    else:
        log.log_fatal("nuisance.IA = %d not supported", structs.nuisance.IA)
        raise SystemExit(1)

    # The coefficients (C lines 501-504).
    res[0] = BTA_Z1
    res[1] = BTA_Z2

    return


def IA_BTA_Z1(a: float, growfac_a: float, n1: int) -> float:
    """The density-weighting coefficient b_TA of one source bin (IA_BTA_Z1Z2 for one bin).

    Translates: cosmolike/IA.c#IA_BTA_Z1 (3ab49b0)

    a: scale factor; growfac_a: D(a); n1: source bin. Returns b_TA.
    """
    # One bin (C lines 509-511).
    res = np.zeros(2)
    IA_BTA_Z1Z2(a, growfac_a, n1, n1, res)
    return res[0]


def IA_args() -> tuple | None:
    """Not in the C: the arguments of the IA twins (the tuple args: nuisance.IA, nuisance.ia, oneplusz0_ia,
    c1rhocrit_ia, cosmology.Omega_m), or None for a model the twins do not cover (IA_NLA_LF, or an unknown code,
    whose errors the plain functions report)."""
    n = structs.nuisance
    if n.IA not in (NO_IA, IA_REDSHIFT_BINNING, IA_REDSHIFT_EVOLUTION):
        return None
    return (int(n.IA), np.ascontiguousarray(n.ia, dtype=np.float64), float(n.oneplusz0_ia), float(n.c1rhocrit_ia),
            float(structs.cosmology.Omega_m))
