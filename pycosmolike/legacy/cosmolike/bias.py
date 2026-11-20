"""The galaxy-bias coefficients b1, b2, bs2, b3, bmag, and bK of a lens bin at redshift z, under the model codes.

Translates cosmolike/bias.h and cosmolike/bias.c (cocoa-cosmolike-core 3ab49b0).
"""

import math

import numpy as np

from pycosmolike.legacy.cosmolike import structs
from pycosmolike.legacy.cosmolike import cosmo3D
from pycosmolike.legacy.cosmolike import redshift_spline
from pycosmolike.legacy import accel, log

# Model codes of like.galaxy_bias_model[], one group per slot (C lines 7-24 of bias.h).
B1_PER_BIN = 0
B1_PER_BIN_EVOLV = 1
B1_PER_BIN_PASS_EVOLV = 2
B1_GROWTH_SCALING = 3
B1_POWER_LAW = 4

B2_PER_BIN = 0
B2_FROM_B1 = 1

BS2_PER_BIN = 0
BS2_FROM_B1 = 1

B3_PER_BIN = 0
B3_FROM_B1 = 1

BMAG_PER_BIN = 0

BK_PER_BIN = 0

# `cosmolike/bias.c`, suspected bug 1, in all six functions: the bin check lets ni = -1 through. The C then reads
# nuisance.gb[k][-1], memory before the row; Python's gb[k, -1] reads the row's last element instead, so the two
# differ there (no caller passes -1).


def gb1(z: float, ni: int) -> float:
    """The linear galaxy bias b1(z) of lens bin ni, under the model like.galaxy_bias_model[0].

    Translates: cosmolike/bias.c#gb1 (3ab49b0)

    z: redshift; ni: lens bin. Returns b1.
    """
    # Bin check; g = galaxy, b1 = linear galaxy bias (C lines 18-23).
    # `cosmolike/bias.c`, suspected bug 1: ni = -1 passes the check.
    if ni < -1 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("error in selecting bin number ni = %d", ni)
        raise SystemExit(1)

    # The model (C lines 25-65).
    if structs.like.galaxy_bias_model[0] == B1_PER_BIN:
        ans = structs.nuisance.gb[0, ni]
    elif structs.like.galaxy_bias_model[0] == B1_PER_BIN_EVOLV:
        # Question (see the page, question 2): the pivot is the bin's mean here, the midpoint of its range below.
        ans = structs.nuisance.gb[0, ni] * math.pow((1.0 + z) / (1. + redshift_spline.zmean(ni)), 1.0)
    elif structs.like.galaxy_bias_model[0] == B1_PER_BIN_PASS_EVOLV:
        z_evolv_passiv = cosmo3D.growfac(1. / (z + 1.)) / \
            cosmo3D.growfac(1. / (1. + 0.5 * (structs.redshift.clustering_zdist_z[structs.RANGE_MIN, ni] +
                                      structs.redshift.clustering_zdist_z[structs.RANGE_MAX, ni])))

        ans = (structs.nuisance.gb[0, ni] - 1.) / z_evolv_passiv + 1.
    elif structs.like.galaxy_bias_model[0] == B1_GROWTH_SCALING:
        ans = structs.nuisance.gb[0, 0] / cosmo3D.growfac(1. / (z + 1.))
    elif structs.like.galaxy_bias_model[0] == B1_POWER_LAW:
        ans = structs.nuisance.gb[0, 0] * math.pow(1 + z, structs.nuisance.gb[0, 1])
    else:
        log.log_fatal("like.galaxy_bias_model[0] = %d not supported",
                  structs.like.galaxy_bias_model[0])
        raise SystemExit(1)
    return ans


def gb2(z: float, ni: int) -> float:
    """The quadratic galaxy bias b2 of lens bin ni: per bin, or Lazeyras et al.'s fit in b1.

    Translates: cosmolike/bias.c#gb2 (3ab49b0)

    z: redshift; ni: lens bin. Returns b2.
    """
    # Bin check; g = galaxy, b2 = non-linear galaxy bias (C lines 69-74).
    # `cosmolike/bias.c`, suspected bug 1: ni = -1 passes the check.
    if ni < -1 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("error in selecting bin number ni = %d", ni)
        raise SystemExit(1)

    # The model (C lines 76-99).
    if structs.like.galaxy_bias_model[1] == B2_PER_BIN:
        ans = structs.nuisance.gb[1, ni]
    elif structs.like.galaxy_bias_model[1] == B2_FROM_B1:
        # fitting formula from Lazeyras et al. 2016 (Eq. 5.2) - 1511.01096
        b1 = gb1(z, ni)
        ans = 0.412 - 2.143 * b1 + 0.929 * b1 * b1 + 0.008 * b1 * b1 * b1
    else:
        log.log_fatal("like.galaxy_bias_model[1] = %d not supported",
                  structs.like.galaxy_bias_model[1])
        raise SystemExit(1)
    return ans


def gbs2(z: float, ni: int) -> float:
    """The tidal galaxy bias bs2 of lens bin ni: per bin, or -4/7 (b1 - 1).

    Translates: cosmolike/bias.c#gbs2 (3ab49b0)

    z: redshift; ni: lens bin. Returns bs2.
    """
    # Bin check (C lines 103-108).
    # `cosmolike/bias.c`, suspected bug 1: ni = -1 passes the check.
    if ni < -1 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("error in selecting bin number ni = %d", ni)
        raise SystemExit(1)

    # The model (C lines 110-131).
    if structs.like.galaxy_bias_model[2] == BS2_PER_BIN:
        ans = structs.nuisance.gb[2, ni]
    elif structs.like.galaxy_bias_model[2] == BS2_FROM_B1:
        ans = -4. / 7. * (gb1(z, ni) - 1.0)  # 1405.1447v4.pdf
    else:
        log.log_fatal("like.galaxy_bias_model[2] = %d not supported",
                  structs.like.galaxy_bias_model[2])
        raise SystemExit(1)
    return ans


def gb3(z: float, ni: int) -> float:
    """The third-order galaxy bias b3 of lens bin ni: per bin, or b1 - 1.

    Translates: cosmolike/bias.c#gb3 (3ab49b0)

    z: redshift; ni: lens bin. Returns b3.
    """
    # Bin check (C lines 135-140).
    # `cosmolike/bias.c`, suspected bug 1: ni = -1 passes the check.
    if ni < -1 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("error in selecting bin number ni = %d", ni)
        raise SystemExit(1)

    # The model (C lines 142-163).
    if structs.like.galaxy_bias_model[3] == B3_PER_BIN:
        ans = structs.nuisance.gb[3, ni]
    elif structs.like.galaxy_bias_model[3] == B3_FROM_B1:
        # Question (see the page, question 1): b3 = b1 - 1, without the coevolution factor 32/315?
        ans = (gb1(z, ni) - 1.0)
    else:
        log.log_fatal("like.galaxy_bias_model[3] = %d not supported",
                  structs.like.galaxy_bias_model[3])
        raise SystemExit(1)
    return ans


def gbmag(z: float, ni: int) -> float:
    """The magnification bias bmag of lens bin ni (per bin only).

    Translates: cosmolike/bias.c#gbmag (3ab49b0)

    z: redshift (unused); ni: lens bin. Returns bmag.
    """
    # Bin check (C lines 168-170).
    # `cosmolike/bias.c`, suspected bug 1: ni = -1 passes the check.
    if ni < -1 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("error in selecting bin number ni = %d", ni); raise SystemExit(1)

    # The model (C lines 171-186).
    if structs.like.galaxy_bias_model[4] == BMAG_PER_BIN:
        ans = structs.nuisance.gb[4, ni]
    else:
        log.log_fatal("like.galaxy_bias_model[4] = %d not supported",
                  structs.like.galaxy_bias_model[4])
        raise SystemExit(1)
    return ans


@accel.njit_inline
def _gb1_nb(z, ni, args):
    """Twin of gb1 for the Numba kernels (accel.py), in its operations; the models B1_PER_BIN and B1_POWER_LAW
    (bias_args gives None for the others), the bin checked by the caller.

    Parameters: z, ni: as gb1's; args, the tuple of bias_args. Returns: b1.
    """
    gb, model_b1 = args
    if model_b1 == B1_PER_BIN:
        return gb[0, ni]
    return gb[0, 0] * math.pow(1 + z, gb[0, 1])


@accel.njit_inline
def _gbmag_nb(z, ni, args):
    """Twin of gbmag for the Numba kernels (accel.py): bmag per bin. Parameters: as _gb1_nb's. Returns: bmag."""
    gb, model_b1 = args
    return gb[4, ni]


def bias_args() -> tuple | None:
    """Not in the C: the arguments of _gb1_nb and _gbmag_nb (nuisance.gb, like.galaxy_bias_model[0]), or None when
    the models are not those the twins cover (b1 per bin or as a power law, bmag per bin)."""
    m = structs.like.galaxy_bias_model
    if m[0] not in (B1_PER_BIN, B1_POWER_LAW) or m[4] != BMAG_PER_BIN:
        return None
    return (np.ascontiguousarray(structs.nuisance.gb, dtype=np.float64), int(m[0]))


def gbK(z: float, ni: int) -> float:
    """The higher-derivative (nonlocal) galaxy bias bK of lens bin ni (per bin only).

    Translates: cosmolike/bias.c#gbK (3ab49b0)

    z: redshift (unused); ni: lens bin. Returns bK.
    """
    # Bin check (C lines 191-193).
    # `cosmolike/bias.c`, suspected bug 1: ni = -1 passes the check.
    if ni < -1 or ni > structs.redshift.clustering_nbin - 1:
        log.log_fatal("error in selecting bin number ni = %d", ni); raise SystemExit(1)

    # The model (C lines 194-209).
    if structs.like.galaxy_bias_model[5] == BK_PER_BIN:
        ans = structs.nuisance.gb[5, ni]
    else:
        log.log_fatal("like.galaxy_bias_model[5] = %d not supported",
                  structs.like.galaxy_bias_model[5])
        raise SystemExit(1)
    return ans
