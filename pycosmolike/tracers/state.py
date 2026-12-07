"""The tracers's share of CosmoLike's global state: the tracers' nuisance parameters (nuisanceparams, nuisance).

Moved unchanged from `_cosmolike/cosmolike/structs.py` (cosmolike/structs.h and cosmolike/structs.c,
cocoa-cosmolike-core 3ab49b0), which imports these names, so that every `structs.<name>` is the same object. A module of
its own, which imports only NumPy and the constants, so that it shadows none of the package's modules (`survey.redshift`
is a module) and closes no import cycle.
"""
import numpy as np
from pycosmolike.constants import MAX_SIZE_ARRAYS


class nuisanceparams:
    """The nuisance parameters: photo-z, shear calibration, galaxy bias, IA, HOD, and gas.

    Translates: cosmolike/structs.h#nuisanceparams (3ab49b0)
    """

    def __init__(self) -> None:
        # CACHE VARIABLES (C lines 307-317).
        self.random_photoz_shear: int = 0  # uint64_t
        self.random_photoz_clustering: int = 0
        self.random_ia: int = 0
        self.random_galaxy_bias: int = 0
        self.random_gas: int = 0  # gas parameters (u_KS, not compiled)
        self.random_ia_halo: int = 0  # halo-model IA parameters (below)

        # INTRINSIC ALIGMENT (C lines 318-343).
        # ia[0][0] = A_ia          if(IA_NLA_LF || IA_REDSHIFT_EVOLUTION)
        # ia[0][1] = eta_ia        if(IA_NLA_LF || IA_REDSHIFT_EVOLUTION)
        # ia[0][2] = eta_ia_highz  if(IA_NLA_LF, Joachimi2012)
        # ia[0][3] = beta_ia       if(IA_NLA_LF, Joachimi2012)
        # ia[0][4] = LF_alpha      if(IA_NLA_LF, Joachimi2012)
        # ia[0][5] = LF_P          if(IA_NLA_LF, Joachimi2012)
        # ia[0][6] = LF_Q          if(IA_NLA_LF, Joachimi2012)
        # ia[0][7] = LF_red_alpha  if(IA_NLA_LF, Joachimi2012)
        # ia[0][8] = LF_red_P      if(IA_NLA_LF, Joachimi2012)
        # ia[0][9] = LF_red_Q      if(IA_NLA_LF, Joachimi2012)
        # ------------------
        # ia[1][0] = A2_ia        if IA_REDSHIFT_EVOLUTION
        # ia[1][1] = eta_ia_tt    if IA_REDSHIFT_EVOLUTION
        # ------------------
        # ia[2][MAX_SIZE_ARRAYS] = b_ta_z[MAX_SIZE_ARRAYS]
        # Question (see the page, structs.h question 2): under IA_REDSHIFT_BINNING the row ia[0][n] holds one A_1 per
        # source bin, which this comment does not list.
        self.IA: int = 0
        self.IA_MODEL: int = 0
        self.IA_code: int = 0  # 0 = CFASTPT; 1 = PyFASTPT;
        self.ia: np.ndarray = np.zeros((MAX_SIZE_ARRAYS, MAX_SIZE_ARRAYS))
        self.oneplusz0_ia: float = 0.0
        self.c1rhocrit_ia: float = 0.0

        # PHOTOZ (C lines 344-351).
        # 1st index: photoz[0][:][:] = SHEAR; photoz[1][:][:] = CLUSTERING
        # 2nd index: photoz[:][0][:] = bias; photoz[:][1][:] = stretch
        self.photoz: np.ndarray = np.zeros((MAX_SIZE_ARRAYS, MAX_SIZE_ARRAYS, MAX_SIZE_ARRAYS))

        # SHEAR CALIBRATION (C lines 352-357).
        self.shear_calibration_m: np.ndarray = np.zeros(MAX_SIZE_ARRAYS)

        # GALAXY BIAS (C lines 358-375).
        # 1st index: b[0][i]: linear galaxy bias in clustering bin i
        #            b[1][i]: nonlinear b2 galaxy bias in clustering bin i
        #            b[2][i]: leading order tidal bs2 galaxy bias in clustering bin i
        #            b[3][i]: nonlinear b3 galaxy bias in clustering bin i
        #            b[4][i]: amplitude of magnification bias in clustering bin i
        #            b[5][i]: nonlocal bK galaxy bias in clustering bin i
        self.gb: np.ndarray = np.zeros((MAX_SIZE_ARRAYS, MAX_SIZE_ARRAYS))  # galaxy bias
        # hod[i][0..5]: HOD of the galaxies in clustering bin i, the five parameters of Zehavi et al. 2011 (log10 M_min,
        # sigma_lgM, log10 M_1, log10 M_0, alpha; masses in M_sun/h) and the central fraction f_c (0 = unset, read as
        # 1). The concentration modification is gc[i].
        self.hod: np.ndarray = np.zeros((MAX_SIZE_ARRAYS, MAX_SIZE_ARRAYS))
        self.gc: np.ndarray = np.zeros(MAX_SIZE_ARRAYS)  # galaxy concentration parameter

        # GAS (C lines 376-393).
        # gas[0] = gas_Gamma_KS; // Gamma in K-S profile
        # gas[1] = gas_beta;     // beta: mass scaling index in bound gas fraction
        # gas[2] = gas_lgM0;     // critical halo mass, below which gas ejection is significant
        # gas[3] = gas_eps1;
        # gas[4] = gas_eps2;
        # gas[5] = gas_alpha;
        # gas[6] = gas_A_star;
        # gas[7] = gas_lgM_star;
        # gas[8] = gas_sigma_star;
        # gas[9] = gas_lgT_w;
        # gas[10] = gas_f_H;
        self.gas: np.ndarray = np.zeros(MAX_SIZE_ARRAYS)  # Compton-Y related variables (read only by
        #                                                   future_port_unfinished/halo_tsz.c, not compiled)

        # HALO-MODEL INTRINSIC ALIGNMENT (Fortuna et al. 2021; halo.c) (C lines 394-406).
        # ia_halo[0] = a_1h (satellite radial alignment amplitude)
        # ia_halo[1] = eta_1h (a_1h (1+z)^eta_1h / (1+z_pivot)^eta_1h)
        # ia_halo[2] = z_pivot
        self.ia_halo: np.ndarray = np.zeros(MAX_SIZE_ARRAYS)
        # red fractions of centrals and satellites (sigmoids in log10 M):
        # [0] lg M_c,cen [1] width_cen [2] lg M_c,sat [3] width_sat
        self.ia_red: np.ndarray = np.zeros(MAX_SIZE_ARRAYS)
        # HOD of the IA (source) population, {lg M_min, sigma_lgM, lg M_1, lg M_0, alpha, f_c} (the Zheng07 form of
        # HOD_nc, HOD_ns)
        self.ia_hod: np.ndarray = np.zeros(MAX_SIZE_ARRAYS)


nuisance = nuisanceparams()


def reset_nuisance_struct() -> None:
    """Zero every nuisance array, set the photo-z stretches to 1, c1rhocrit_ia to 0.01389, and the IA model to none.

    Translates: cosmolike/structs.c#reset_nuisance_struct (3ab49b0)

    No parameters; returns nothing.
    """
    # Cache keys; random_galaxy_bias and random_gas are not reset (C lines 195-198).
    nuisance.random_ia = 0  # 0.0 in C, stored as uint64_t
    nuisance.random_ia_halo = 0
    nuisance.random_photoz_shear = 0
    nuisance.random_photoz_clustering = 0

    # Arrays; photo-z stretches to 1 (C lines 199-221).
    for i in range(MAX_SIZE_ARRAYS):
        nuisance.shear_calibration_m[i] = 0.0
        nuisance.gc[i] = 0.0
        nuisance.gas[i] = 0.0
        nuisance.ia_halo[i] = 0.0
        nuisance.ia_red[i] = 0.0
        nuisance.ia_hod[i] = 0.0
        for j in range(MAX_SIZE_ARRAYS):
            nuisance.ia[i, j] = 0.0
            nuisance.ia[i, j] = 0.0
            nuisance.ia[i, j] = 0.0
            nuisance.gb[i, j] = 0.0
            nuisance.hod[i, j] = 0.0
            for k in range(MAX_SIZE_ARRAYS):
                if j == 1:
                    nuisance.photoz[i, j, k] = 1.0
                # photo-z stretch params
                else:
                    nuisance.photoz[i, j, k] = 0.0

    # IA settings (C lines 222-226).
    # Question (see the page, question 1): 0.01389 differs from the C_1 rho_crit ~ 0.0134 of Fang et al. (2020a).
    nuisance.oneplusz0_ia = 0.0
    nuisance.c1rhocrit_ia = 0.01389
    nuisance.IA = 0
    nuisance.IA_MODEL = 0
    nuisance.IA_code = 0  # 0 = CFASTPT; 1 = PyFASTPT
