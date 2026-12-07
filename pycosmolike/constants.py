"""The macros of CosmoLike's structs.h: the sizes and slot indices that the global structures and the code share.

Translates the macros of cosmolike/structs.h (cocoa-cosmolike-core 3ab49b0).
"""

# =====================================================================================================================
# structs.h: macros (C lines 10-29).
# =====================================================================================================================

# Maximum number of piecewise-uniform segments tracked for grid metadata (C line 11).
MAX_GRID_SEGMENTS = 10

CHAR_MAX_SIZE = 1024
MAX_SIZE_ARRAYS = 20

# Slots of every [min, max] range array (limits.halo_m[], limits.k_cH0[], Ntable.vt[], redshift.shear_zdist_z[][],
# cmb.lk_wxk[], ...) (C lines 16-21).
RANGE_MIN = 0
RANGE_MAX = 1
# third slot of redshift.clustering_zdist_z[][]: the fiducial mean
ZDIST_MEAN = 2

# Slots of every two-entry node-count array of Ntable whose table is computed exactly on coarse nodes and
# spline-upsampled to dense ones (Ntable.N_ell[], dCX_dlnk_nlnk[], halo_hmf_n[][]; N_M[] keeps the two slots, but no
# table reads its coarse entry) (C lines 23-29).
NODES_DENSE = 0    # the nodes the table is read on
NODES_COARSE = 1   # the exact-quadrature nodes; 0 = exact on every dense node


# Slots of Ntable.halo_uks_n[]: coarse node counts of the u_KS tables (both scaled by init_accuracy_boost; u_KS is in
# future_port_unfinished/halo_tsz.c, not compiled) (C lines 52-57).
UKS_N_LNC = 0     # ln c axis
UKS_N_LNZ = 1     # ln z axis
NUKS_N = 2
# Slots of Ntable.halo_uks_m[]: dense refinement factors of the u_KS coarse -> dense splines
# (future_port_unfinished/halo_tsz.c) (C lines 58-65).
UKS_M_LNC2D = 0   # ln c axis of the 2D table
UKS_M_W = 1       # w axis
UKS_M_LNZ = 2     # ln z axis
UKS_M_LNY = 3     # ln y axis
UKS_M_LNC1D = 4   # ln c axis of the 1D table
NUKS_M = 5
