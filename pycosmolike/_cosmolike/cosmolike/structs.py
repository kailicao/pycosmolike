"""CosmoLike's global state: the structures of structs.h, their global instances, and the reset functions of structs.c.

Translates cosmolike/structs.h and cosmolike/structs.c (cocoa-cosmolike-core 3ab49b0). Each `typedef struct` is a
plain class whose fields start at the zero values of C's static storage (NULL pointers are None, char arrays ""); the
twelve global variables are module-level instances, written by the other modules as `structs.cosmology.Omega_m`.
`malloc` and `free` become NumPy allocation and nothing: a freed pointer is set to None. The structures, their
instances, and their reset functions are in the families that own them (`config.py`, `cosmology/state.py`,
`survey/state.py`, `tracers/state.py`, and `layout.py`), imported here under their names; the CMB-lensing structure,
which no family on `main` uses, stays here.
"""

import numpy as np

# The macros of structs.h (C lines 10-29, 52-65) are in pycosmolike/constants.py, imported here under their names.
from pycosmolike.constants import (CHAR_MAX_SIZE, MAX_GRID_SEGMENTS, MAX_SIZE_ARRAYS, NODES_COARSE, NODES_DENSE, NUKS_M, NUKS_N, RANGE_MAX, RANGE_MIN, UKS_M_LNC1D, UKS_M_LNC2D, UKS_M_LNY, UKS_M_LNZ, UKS_M_W, UKS_N_LNC, UKS_N_LNZ, ZDIST_MEAN)  # noqa: E402,F401


# The structures lim and Ntab, their instances limits and Ntable, and reset_Ntable_struct are in pycosmolike/config.py
# (the Config family), imported here under their names.
from pycosmolike.config import Ntab, Ntable, lim, limits, reset_Ntable_struct  # noqa: E402,F401

# The other structures, their instances, and their reset functions are in the families that own them, imported
# here under their names.
from pycosmolike.cosmology.state import (cosmopara, FPT, pdeltapara, FPTIA, FPTbias, cosmology, pdeltaparams,
                                         reset_cosmology_struct)  # noqa: E402,F401
from pycosmolike.survey.state import (sur, tomopara, redshiftparams, tomo, redshift, survey, reset_tomo_struct,
                                      reset_redshift_struct)  # noqa: E402,F401
from pycosmolike.tracers.state import (nuisanceparams, nuisance, reset_nuisance_struct)  # noqa: E402,F401
from pycosmolike.layout import (PROBE_SS, PROBE_GS, PROBE_GG, PROBE_GK, PROBE_KK, PROBE_KS, PROBE_GY, PROBE_SY,
                                PROBE_KY, PROBE_YY, NPROBES, LIMBER_GG, LIMBER_GS, NLIMBER, likepara, like,
                                reset_like_struct)  # noqa: E402,F401


class CMBparams:
    """The CMB-lensing settings: beam, HEALPix window, multipole ranges, and the kk band powers.

    Translates: cosmolike/structs.h#CMBparams (3ab49b0)
    """

    def __init__(self) -> None:
        # CACHE VARIABLES (C lines 483-488).
        self.random: int = 0  # uint64_t

        # To be applied on w_xk (real space cross-corr w/ cmb lensing) (C lines 489-500).
        # Why? cross-correlations are measured by projecting the CMB lensing potential into healpix map, then smoothed
        # by a Gaussian beam then cross-correlating with galaxy catalog using TreeCorr.
        self.fwhm: float = 0.0  # beam fwhm in rad (smoothed by a Gaussian beam)
        self.healpixwin_ncls: int = 0  # Precomputed HealPix window function
        self.healpixwin: np.ndarray | None = None  # double*
        self.lk_wxk: np.ndarray = np.zeros(2, dtype=np.int32)  # multipole range [RANGE_MIN, RANGE_MAX] of the w_xk sums

        # auto-correlation kk bandpower (C lines 501-510).
        self.nbp_kk: int = 0
        self.lbp_kk: np.ndarray = np.zeros(2, dtype=np.int32)  # multipole range [RANGE_MIN, RANGE_MAX] of the kk bands
        self.alpha_Hartlap_cov_kkkk: float = 0.0
        self.theory_offset_kk: np.ndarray | None = None  # double*
        self.binning_matrix_kk: np.ndarray | None = None  # double**


# =====================================================================================================================
# structs.c: the global structures (C lines 8-49; declared extern in structs.h, C lines 570-592).
# =====================================================================================================================


# cmb, with its static initializer (C lines 23-35).
cmb = CMBparams()
cmb.random = 0  # 0.0 in C, stored as uint64_t
cmb.fwhm = 0.0
cmb.healpixwin_ncls = 0
cmb.healpixwin = None
cmb.lk_wxk[:] = [0, 0]
cmb.alpha_Hartlap_cov_kkkk = 1.0
cmb.nbp_kk = 0
cmb.lbp_kk[:] = [0, 0]
cmb.binning_matrix_kk = None
cmb.theory_offset_kk = None

# limits, with its static initializer (C lines 37-47); a_min_hm is not initialized (0).

# structs.h also declares reset_bary_struct (C line 604), which is defined in baryons.c (pycosmolike/cosmology/baryons.py).


# =====================================================================================================================
# structs.c: the reset functions (C lines 51-307).
# =====================================================================================================================


def reset_cmb_struct() -> None:
    """Free the CMB-lensing arrays and zero the beam and band-power settings.

    Translates: cosmolike/structs.c#reset_cmb_struct (3ab49b0)

    No parameters; returns nothing.
    """
    # Beam and HEALPix window (C lines 231-237).
    cmb.random = 0  # 0.0 in C, stored as uint64_t
    cmb.fwhm = 0.0
    cmb.healpixwin_ncls = 0
    if cmb.healpixwin is not None:
        # free(cmb.healpixwin): nothing in Python
        cmb.healpixwin = None

    # Band powers (C lines 238-249).
    cmb.alpha_Hartlap_cov_kkkk = 1.0
    cmb.nbp_kk = 0
    cmb.lbp_kk[RANGE_MIN] = 0
    cmb.lbp_kk[RANGE_MAX] = 0
    if cmb.theory_offset_kk is not None:
        # free(cmb.theory_offset_kk): nothing in Python
        cmb.theory_offset_kk = None
    if cmb.binning_matrix_kk is not None:
        # free(cmb.binning_matrix_kk): nothing in Python
        cmb.binning_matrix_kk = None
