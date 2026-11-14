"""The C++ functions behind the scale-cut bindings: for each observable X (xi_pm and w_ks in real space, C_ss and
C_ks in Fourier space), dlnX/dlnk (where in wavenumber the signal comes from) and the response function RF(kmax)
(what fraction of it comes from below kmax), 2011.06469 Eq. 17, as arrays for every bin at once.

Translates cosmolike/cosmo2D_scuts_wrapper.hpp and cosmolike/cosmo2D_scuts_wrapper.cpp (cocoa-cosmolike-core,
3ab49b0), namespace cosmolike_interface. The header only declares this file's functions (no inline content); its
comment is kept below. Armadillo's matrices and cubes are NumPy arrays of the same shape and indices (`XP(i,z1,z2)`
is `XP[i, z1, z2]`; Armadillo's size constructors with `fill::zeros` are `np.zeros`); an `arma::field` is a list;
CARMA's conversions to NumPy (`carma::cube_to_arr`, `carma::mat_to_arr`, Fortran-ordered) are `np.asfortranarray`.
Overloads are numbered in the order of the .cpp, as the site numbers them: the scalar overload first, the array
overload `_2`, for every pair. `&x` passed where an array is expected is a one-element array.
"""
import math

import numpy as np

from pycosmolike.legacy import log
from pycosmolike.legacy.cosmolike import basics, cosmo2D, cosmo2D_scuts, cosmo2D_wrapper, redshift_spline, structs


# ---------------------------------------------------------------------------
# The header's comment (header lines 18-29)
# ---------------------------------------------------------------------------
# Scale-cut diagnostics (2011.06469 eq 17), implemented in
# cosmo2D_scuts_wrapper.cpp. Per observable X in {xi_pm, w_ks (real
# space); C_ss, C_ks (fourier space)}:
#
#   dlnX/dlnk  = (dX/dlnk)/X, the log-response of X to the power at
#                wavenumber k - where the signal comes from
#   RF(kmax)   = int_{-inf}^{ln kmax} |dlnX/dlnk| dlnk over the full
#                integral (RF = response function): the fraction of
#                the response below kmax - the scale-cut statistic
#
# Scalar overloads = point diagnostics (full batch cost per call);
# array overloads = the batch tools.

# ---------------------------------------------------------------------------
# The .cpp's preamble (C lines 47-57)
# ---------------------------------------------------------------------------
# Pybind wrappers of the scale-cut ("scuts") diagnostics: two tool
# families over each observable X in {xi_pm, w_ks (real space); C_ss,
# C_ks (fourier space)},
#
#   dlnX/dlnk  - where in wavenumber the signal comes from
#   RF_X(kmax) - what fraction of it comes from below kmax
#
# (definitions restated at the family banners below; engines in
# cosmo2D_scuts.c). Same batching and layout conventions as
# cosmo2D_wrapper.cpp: array overloads are the batch tools, scalar
# overloads are point diagnostics that pay the full batch cost.


# ---------------------------------------------------------------------------
# Stack a field of equally shaped matrices into a (n, rows, cols) numpy
# array: the 3d analogue of cosmo2D_wrapper.hpp's to_np4d, used by the
# ks diagnostics, whose single component (no EE/BB or xi+/xi- split, one
# source bin instead of a pair) drops one dimension from the ss outputs.
# ---------------------------------------------------------------------------
def to_np3d(f: list) -> np.ndarray:
    """Stack a field of equally shaped matrices into a Fortran-ordered 3D array (n_elem, rows, cols).

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::to_np3d (3ab49b0)

    Parameters:
        f: list of equally shaped (rows, cols) matrices; a shape mismatch aborts (spdlog::critical + exit).
    Returns: Fortran-ordered array of shape (n_elem, rows, cols); an empty field gives a (0, 0, 0) array.
    """
    # An empty field (C lines 80-82).
    if 0 == len(f):
        return np.zeros((0, 0, 0), order="F")

    # The shape of the first matrix, and the count (C lines 83-86).
    m0 = f[0]
    n1 = int(m0.shape[0])
    n2 = int(m0.shape[1])
    n3 = int(len(f))

    # we need all matrices to have the same shape (C lines 88-95)
    for k in range(1, n3):
        mk = f[k]
        m1 = int(mk.shape[0])
        m2 = int(mk.shape[1])
        if m1 != n1 or m2 != n2:
            log.spdlog_critical("{}: incompatible array structure", "to_np3d"); raise SystemExit(1)

    # first: do a list of matrices (C lines 97-99)
    t = []
    for k in range(n3): t.append(np.asfortranarray(f[k]))

    # second: stack the list of matrices into 3d np tensor (C lines 101-103)
    tmp = np.stack(t, axis=0)

    # last: ensure Fortran-contiguous output to match the return type (f_style) (C lines 105-107).
    fA = np.asfortranarray(tmp)
    return np.asarray(fA, dtype=np.float64, order="F")


# ---------------------------------------------------------------------------
# DERIVATIVE dlnX/dlnk (2011.06469 eq 17) - REAL SPACE (C lines 113-127)
#
# The Limber projections are integrals over the matter power spectrum;
# rewritten per log-wavenumber, X = int dlnk (dX/dlnk). The quantity
#
#   dlnX/dlnk = (dX/dlnk) / X
#
# is the observable's log-response: the fractional contribution to X
# per unit ln k. It says which wavenumbers a given data point actually
# measures - the raw material of the scale cuts. The RESPONSE FUNCTION
# banners below integrate |dlnX/dlnk| in ln k to decide how much of a
# point rides on untrusted small-scale power.
#
# This family: X = xi_pm(theta) and w_ks(theta), Legendre sums of the
# dC/dlnk rows (engines in cosmo2D_scuts.c).
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Shared engine of the two dlnxi_dlnk_pm_tomo_limber_cpp overloads: one
# dlnxi_dlnk_pm_tomo_nointerp call at wavenumber k (which computes every
# tomographic pair and angular bin at once), scattered into the
# (theta, ni, nj) cubes with both bin orderings filled (xi is symmetric).
# ---------------------------------------------------------------------------
def dlnxi_dlnk_cubes(k: float, XP: np.ndarray, XM: np.ndarray) -> None:
    """One dlnxi_dlnk_pm_tomo_nointerp call at k, scattered into the xi+ and xi- cubes, both orderings filled.

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::dlnxi_dlnk_cubes (3ab49b0)

    Parameters:
        k: wavenumber in (Mpc/h)^-1.
        XP: (Ntheta, shear_nbin, shear_nbin), written: output xi+.
        XM: (Ntheta, shear_nbin, shear_nbin), written: output xi-.
    Returns: nothing; the result is written into XP and XM.
    """
    # The engine's rows [0] (xi+) and [1] (xi-), indexed nz*Ntheta + i (C lines 152-153).
    NSIZE = structs.tomo.shear_Npowerspectra
    tmp = cosmo2D_scuts.dlnxi_dlnk_pm_tomo_nointerp(k)

    # Scattered into both orderings of each pair (C lines 154-164).
    for nz in range(NSIZE):
        z1 = redshift_spline.Z1(nz)
        z2 = redshift_spline.Z2(nz)
        for i in range(structs.Ntable.Ntheta):
            q = nz * structs.Ntable.Ntheta + i
            XP[i, z1, z2] = tmp[0][q]
            XP[i, z2, z1] = tmp[0][q]
            XM[i, z1, z2] = tmp[1][q]
            XM[i, z2, z1] = tmp[1][q]
    # free(tmp): nothing in Python (C line 165)
    tmp = None


# ---------------------------------------------------------------------------
# dlnxi_pm/dlnk at one wavenumber, every tomographic pair and angular bin
# (one wavenumber is already a full batch: dlnxi_dlnk_cubes computes all
# pairs and bins in one call).
# ---------------------------------------------------------------------------
def dlnxi_dlnk_pm_tomo_limber_cpp(k: float) -> tuple:
    """dlnxi_pm/dlnk at one wavenumber, every tomographic pair and angular bin (the scalar overload).

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::dlnxi_dlnk_pm_tomo_limber_cpp (3ab49b0)

    Parameters: k, wavenumber in (Mpc/h)^-1 (not checked).
    Returns: (xi+, xi-), two arrays (Ntheta, shear_nbin, shear_nbin): rows = angular bin, both bin orderings
    filled (xi is symmetric).
    """
    # The two cubes, filled by the shared engine (C lines 188-198).
    dlnxp_dlnk = np.zeros((structs.Ntable.Ntheta,
                           structs.redshift.shear_nbin,
                           structs.redshift.shear_nbin))
    dlnxm_dlnk = np.zeros((structs.Ntable.Ntheta,
                           structs.redshift.shear_nbin,
                           structs.redshift.shear_nbin))
    dlnxi_dlnk_cubes(k, dlnxp_dlnk, dlnxm_dlnk)
    return (np.asfortranarray(dlnxp_dlnk),
            np.asfortranarray(dlnxm_dlnk))


# ---------------------------------------------------------------------------
# dlnxi_pm/dlnk at many wavenumbers, stacked by to_np4d from one
# dlnxi_dlnk_cubes call per k (serial loop; each call is already a full
# batch over pairs and bins).
# ---------------------------------------------------------------------------
def dlnxi_dlnk_pm_tomo_limber_cpp_2(k: np.ndarray) -> tuple:
    """dlnxi_pm/dlnk at many wavenumbers (the array overload), one engine call per k.

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::dlnxi_dlnk_pm_tomo_limber_cpp (2)
    (3ab49b0)

    Parameters: k, wavenumbers in (Mpc/h)^-1; an empty array aborts (spdlog::critical + exit).
    Returns: (xi+, xi-), two arrays (nk, Ntheta, shear_nbin, shear_nbin): leading axis = wavenumber, both bin
    orderings filled (xi is symmetric).
    """
    # An empty array stops the program (C lines 224-229).
    nk = int(k.size)
    if not (nk > 0):
        log.spdlog_critical("{}: k array size = {}",
                            "dlnxi_dlnk_pm_tomo_limber_cpp", nk)
        raise SystemExit(1)

    # One pair of cubes per k (C lines 230-244).
    dlnxp_dlnk = [None] * nk
    dlnxm_dlnk = [None] * nk
    for m in range(nk):
        tdlnxp_dlnk = np.zeros((structs.Ntable.Ntheta,
                                structs.redshift.shear_nbin,
                                structs.redshift.shear_nbin))
        tdlnxm_dlnk = np.zeros((structs.Ntable.Ntheta,
                                structs.redshift.shear_nbin,
                                structs.redshift.shear_nbin))
        dlnxi_dlnk_cubes(k[m], tdlnxp_dlnk, tdlnxm_dlnk)
        dlnxp_dlnk[m] = tdlnxp_dlnk
        dlnxm_dlnk[m] = tdlnxm_dlnk
    return (cosmo2D_wrapper.to_np4d(dlnxp_dlnk), cosmo2D_wrapper.to_np4d(dlnxm_dlnk))


# ---------------------------------------------------------------------------
# Shared engine of the two dlnw_ks_dlnk_tomo_cpp overloads: one
# dlnw_ks_dlnk_tomo_nointerp call at wavenumber k (which computes every
# source bin and angular bin at once), scattered into the (theta, ni)
# matrix (one source bin per column: CMB lensing has a single source
# plane, the last-scattering surface, so kappa carries no bin index).
# ---------------------------------------------------------------------------
def dlnw_ks_dlnk_mat(k: float, WK: np.ndarray) -> None:
    """One dlnw_ks_dlnk_tomo_nointerp call at k, scattered into the (Ntheta, shear_nbin) matrix.

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::dlnw_ks_dlnk_mat (3ab49b0)

    Parameters:
        k: wavenumber in (Mpc/h)^-1.
        WK: (Ntheta, shear_nbin), written: the output matrix.
    Returns: nothing; the result is written into WK.
    """
    # The engine's row, indexed nz*Ntheta + i, scattered (C lines 272-278).
    NSIZE = structs.redshift.shear_nbin
    tmp = cosmo2D_scuts.dlnw_ks_dlnk_tomo_nointerp(k)
    for nz in range(NSIZE):
        for i in range(structs.Ntable.Ntheta):
            WK[i, nz] = tmp[nz * structs.Ntable.Ntheta + i]
    # free(tmp): nothing in Python (C line 279)
    tmp = None


# ---------------------------------------------------------------------------
# dlnw_ks/dlnk at one wavenumber, every source bin and angular bin (one
# wavenumber is already a full batch: dlnw_ks_dlnk_mat computes all bins
# in one call).
# ---------------------------------------------------------------------------
def dlnw_ks_dlnk_tomo_cpp(k: float) -> np.ndarray:
    """dlnw_ks/dlnk at one wavenumber, every source bin and angular bin (the scalar overload).

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::dlnw_ks_dlnk_tomo_cpp (3ab49b0)

    Parameters: k, wavenumber in (Mpc/h)^-1 (not checked).
    Returns: (Ntheta, shear_nbin) matrix: rows = angular bin, columns = source bin.
    """
    # (C lines 301-305.)
    dlnwks_dlnk = np.zeros((structs.Ntable.Ntheta,
                            structs.redshift.shear_nbin))
    dlnw_ks_dlnk_mat(k, dlnwks_dlnk)
    return dlnwks_dlnk


# ---------------------------------------------------------------------------
# dlnw_ks/dlnk at many wavenumbers, stacked by to_np3d from one
# dlnw_ks_dlnk_mat call per k (serial loop; each call is already a full
# batch over bins).
# ---------------------------------------------------------------------------
def dlnw_ks_dlnk_tomo_cpp_2(k: np.ndarray) -> np.ndarray:
    """dlnw_ks/dlnk at many wavenumbers (the array overload), one engine call per k.

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::dlnw_ks_dlnk_tomo_cpp (2) (3ab49b0)

    Parameters: k, wavenumbers in (Mpc/h)^-1; an empty array aborts (spdlog::critical + exit).
    Returns: array (nk, Ntheta, shear_nbin): leading axis = wavenumber, then angular bin, then source bin.
    """
    # An empty array stops the program (C lines 330-335).
    nk = int(k.size)
    if not (nk > 0):
        log.spdlog_critical("{}: k array size = {}",
                            "dlnw_ks_dlnk_tomo_cpp", nk)
        raise SystemExit(1)

    # One matrix per k, stacked (C lines 336-344).
    dlnwks_dlnk = [None] * nk
    for m in range(nk):
        tdlnwks_dlnk = np.zeros((structs.Ntable.Ntheta,
                                 structs.redshift.shear_nbin))
        dlnw_ks_dlnk_mat(k[m], tdlnwks_dlnk)
        dlnwks_dlnk[m] = tdlnwks_dlnk
    return to_np3d(dlnwks_dlnk)


# ---------------------------------------------------------------------------
# DERIVATIVE dlnX/dlnk (2011.06469 eq 17) - FOURIER SPACE (C lines 350-357)
#
# The same log-response dlnX/dlnk = (dX/dlnk)/X as the REAL SPACE
# banner above, now for X = C_l^ss and C_l^ks. In Limber each (k, l)
# pair maps onto one line-of-sight node chi = (l + 1/2)/k, so dC/dlnk
# is a single evaluation of the C_l integrand at that node (see
# dC_ss_dlnk_tomo_limber in cosmo2D_scuts.c); the value is 0 when the
# node falls outside the source support.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Shared batch engine of the two dlnC_ss_dlnk_tomo_limber_cpp overloads:
# dlnC = dC/C computed exactly on the (ln k, ell) grid by the normalized
# mode of dC_ss_dlnk_tomo_limber_work, indexed [2][NSIZE][nk][nl] with
# row nz the pair (Z1(nz), Z2(nz)). The caller owns (and frees) the
# returned array.
# ---------------------------------------------------------------------------
def dlnC_ss_dlnk_grid(lnkx: np.ndarray, nk: int, lx: np.ndarray, nl: int, NSIZE: int) -> np.ndarray:
    """dlnC_ss/dlnk on the (ln k, ell) grid, from the normalized mode of dC_ss_dlnk_tomo_limber_work.

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::dlnC_ss_dlnk_grid (3ab49b0)

    Parameters:
        lnkx: ln k grid values (length nk), k in (Mpc/h)^-1; nk: number of k values.
        lx: multipole values (length nl); nl: number of multipole values.
        NSIZE: number of tomo shear power spectra.
    Returns: malloc4d array [2][NSIZE][nk][nl] ([0] = EE, [1] = BB).
    """
    # (C lines 387-389.)
    dlnC = basics.malloc4d(2, NSIZE, nk, nl)
    cosmo2D.dC_ss_dlnk_tomo_limber_work(lnkx, nk, lx, nl, NSIZE, 1, dlnC)
    return dlnC


# ---------------------------------------------------------------------------
# dlnC_ss/dlnk at one (k, l) for the (ni, nj) source pair in either
# ordering; 0 when the Limber node chi = (l + 1/2)/k falls outside the
# source support.
#
# Point diagnostic: runs the full batch of dlnC_ss_dlnk_grid at a
# single (k, l) and reads one entry, so it pays the whole-tomography
# batch cost per call. Loops over (k, l, ni, nj) should call the array
# overload once and index the returned arrays instead.
# ---------------------------------------------------------------------------
def dlnC_ss_dlnk_tomo_limber_cpp(k: float, l: float, ni: int, nj: int) -> tuple:
    """dlnC_ss/dlnk (EE, BB) at one (k, l) for the (ni, nj) source pair in either ordering (the scalar overload).

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::dlnC_ss_dlnk_tomo_limber_cpp (3ab49b0)

    Parameters:
        k: wavenumber in (Mpc/h)^-1; k <= 0 aborts (spdlog::critical + exit).
        l: multipole.
        ni, nj: the source redshift bins; outside [0, shear_nbin) aborts.
    Returns: (EE, BB), two doubles.
    """
    # The checks (C lines 422-432).
    if not (k > 0):
        log.spdlog_critical("{}: k = {} not positive",
                            "dlnC_ss_dlnk_tomo_limber_cpp", k)
        raise SystemExit(1)
    if (ni < 0 or ni > structs.redshift.shear_nbin - 1 or
            nj < 0 or nj > structs.redshift.shear_nbin - 1):
        log.spdlog_critical("{}: invalid bin input (ni, nj) = ({}, {})",
                            "dlnC_ss_dlnk_tomo_limber_cpp", ni, nj)
        raise SystemExit(1)

    # The batch on a 1 x 1 grid, read at the pair's row (C lines 433-441).
    NSIZE = structs.tomo.shear_Npowerspectra
    lnkx = math.log(k)
    lx = l
    dlnC = dlnC_ss_dlnk_grid(np.array([lnkx]), 1, np.array([lx]), 1, NSIZE)
    q = redshift_spline.N_shear(ni, nj)  # symmetric: any (ni, nj) ordering works
    CEE = dlnC[0][q][0][0]
    CBB = dlnC[1][q][0][0]
    # free(dlnC): nothing in Python
    dlnC = None
    return (CEE, CBB)


# ---------------------------------------------------------------------------
# dlnC_ss/dlnk on a (k, l) grid, scattered from one dlnC_ss_dlnk_grid
# call; only the enumerated Z1 <= Z2 ordering is filled, the reversed
# entries stay zero.
# ---------------------------------------------------------------------------
def dlnC_ss_dlnk_tomo_limber_cpp_2(k: np.ndarray, l: np.ndarray) -> tuple:
    """dlnC_ss/dlnk (EE, BB) on a (k, l) grid (the array overload); only Z1 <= Z2 is filled.

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::dlnC_ss_dlnk_tomo_limber_cpp (2)
    (3ab49b0)

    Parameters:
        k: wavenumbers in (Mpc/h)^-1; an empty array or any k(m) <= 0 aborts (spdlog::critical + exit).
        l: multipoles; an empty array aborts.
    Returns: (EE, BB), two arrays (nk, nl, shear_nbin, shear_nbin): leading axis = wavenumber, then multipole,
    then the source bin pair.
    """
    # Empty arrays stop the program (C lines 469-478). `cosmolike/cosmo2D_scuts_wrapper.cpp`, suspected bug 1: the
    # messages name dlnw_ks_dlnk_tomo_cpp, not this function.
    nl = int(l.size)
    nk = int(k.size)
    if not (nl > 0):
        log.spdlog_critical("{}: l array size = {}", "dlnw_ks_dlnk_tomo_cpp", nl)
        raise SystemExit(1)
    if not (nk > 0):
        log.spdlog_critical("{}: k array size = {}", "dlnw_ks_dlnk_tomo_cpp", nk)
        raise SystemExit(1)

    # ln k, each k checked (C lines 479-488).
    NSIZE = structs.tomo.shear_Npowerspectra
    lnkx = basics.malloc1d(nk)
    for m in range(nk):
        if not (k[m] > 0):
            log.spdlog_critical("{}: k({}) = {} not positive",
                                "dlnC_ss_dlnk_tomo_limber_cpp", m, k[m])
            raise SystemExit(1)
        lnkx[m] = math.log(k[m])

    # The multipoles (C lines 489-492).
    lx = basics.malloc1d(nl)
    for i in range(nl):
        lx[i] = l[i]

    # One batch, scattered into one (l, i, j) cube per k (C lines 493-513).
    dlnC = dlnC_ss_dlnk_grid(lnkx, nk, lx, nl, NSIZE)
    dlnCEEdlnk = [None] * nk
    dlnCBBdlnk = [None] * nk
    for m in range(nk):
        EE = np.zeros((l.size,
                       structs.redshift.shear_nbin,
                       structs.redshift.shear_nbin))
        BB = np.zeros((l.size,
                       structs.redshift.shear_nbin,
                       structs.redshift.shear_nbin))
        for nz in range(NSIZE):
            for i in range(nl):
                EE[i, redshift_spline.Z1(nz), redshift_spline.Z2(nz)] = dlnC[0][nz][m][i]
                BB[i, redshift_spline.Z1(nz), redshift_spline.Z2(nz)] = dlnC[1][nz][m][i]
        dlnCEEdlnk[m] = EE
        dlnCBBdlnk[m] = BB

    # free(dlnC), free(lnkx), free(lx): nothing in Python (C lines 514-517).
    dlnC = None
    lnkx = None
    lx = None
    return (cosmo2D_wrapper.to_np4d(dlnCEEdlnk), cosmo2D_wrapper.to_np4d(dlnCBBdlnk))


# ---------------------------------------------------------------------------
# Shared batch engine of the two dlnC_ks_dlnk_tomo_limber_cpp overloads:
# dlnC = dC/C computed exactly on the (ln k, ell) grid by the normalized
# mode of dC_ks_dlnk_tomo_limber_work, indexed [NSIZE][nk][nl] with row
# nz the source bin (one component per bin: CMB lensing has a single
# source plane, so kappa carries no bin index). The caller owns (and
# frees) the returned array.
# ---------------------------------------------------------------------------
def dlnC_ks_dlnk_grid(lnkx: np.ndarray, nk: int, lx: np.ndarray, nl: int, NSIZE: int) -> np.ndarray:
    """dlnC_ks/dlnk on the (ln k, ell) grid, from the normalized mode of dC_ks_dlnk_tomo_limber_work.

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::dlnC_ks_dlnk_grid (3ab49b0)

    Parameters:
        lnkx: ln k grid values (length nk), k in (Mpc/h)^-1; nk: number of k values.
        lx: multipole values (length nl); nl: number of multipole values.
        NSIZE: number of source tomographic bins (= shear_nbin).
    Returns: malloc3d array [NSIZE][nk][nl].
    """
    # (C lines 551-553.)
    dlnC = basics.malloc3d(NSIZE, nk, nl)
    cosmo2D.dC_ks_dlnk_tomo_limber_work(lnkx, nk, lx, nl, NSIZE, 1, dlnC)
    return dlnC


# ---------------------------------------------------------------------------
# dlnC_ks/dlnk at one (k, l) for source bin ni; 0 when the Limber node
# chi = (l + 1/2)/k falls outside the bin's source support.
#
# Point diagnostic: runs the full batch of dlnC_ks_dlnk_grid at a
# single (k, l) and reads one entry, so it pays the whole-tomography
# batch cost per call. Loops over (k, l, ni) should call the array
# overload once and index the returned array instead.
# ---------------------------------------------------------------------------
def dlnC_ks_dlnk_tomo_limber_cpp(k: float, l: float, ni: int) -> float:
    """dlnC_ks/dlnk at one (k, l) for source bin ni (the scalar overload).

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::dlnC_ks_dlnk_tomo_limber_cpp (3ab49b0)

    Parameters:
        k: wavenumber in (Mpc/h)^-1; k <= 0 aborts (spdlog::critical + exit).
        l: multipole.
        ni: source redshift bin; outside [0, shear_nbin) aborts.
    Returns: dlnC_ks/dlnk as a double.
    """
    # The checks (C lines 583-592).
    if not (k > 0):
        log.spdlog_critical("{}: k = {} not positive",
                            "dlnC_ks_dlnk_tomo_limber_cpp", k)
        raise SystemExit(1)
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.spdlog_critical("{}: invalid bin input ni = {}",
                            "dlnC_ks_dlnk_tomo_limber_cpp", ni)
        raise SystemExit(1)

    # The batch on a 1 x 1 grid, read at bin ni (C lines 593-599).
    NSIZE = structs.redshift.shear_nbin
    lnkx = math.log(k)
    lx = l
    dlnC = dlnC_ks_dlnk_grid(np.array([lnkx]), 1, np.array([lx]), 1, NSIZE)
    CKS = dlnC[ni][0][0]
    # free(dlnC): nothing in Python
    dlnC = None
    return CKS


# ---------------------------------------------------------------------------
# dlnC_ks/dlnk on a (k, l) grid, scattered from one dlnC_ks_dlnk_grid
# call (one column per source bin).
# ---------------------------------------------------------------------------
def dlnC_ks_dlnk_tomo_limber_cpp_2(k: np.ndarray, l: np.ndarray) -> np.ndarray:
    """dlnC_ks/dlnk on a (k, l) grid (the array overload).

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::dlnC_ks_dlnk_tomo_limber_cpp (2)
    (3ab49b0)

    Parameters:
        k: wavenumbers in (Mpc/h)^-1; an empty array or any k(m) <= 0 aborts (spdlog::critical + exit).
        l: multipoles; an empty array aborts.
    Returns: array (nk, nl, shear_nbin): leading axis = wavenumber, then multipole, then source bin.
    """
    # Empty arrays stop the program (C lines 625-634).
    nl = int(l.size)
    nk = int(k.size)
    if not (nl > 0):
        log.spdlog_critical("{}: l array size = {}", "dlnC_ks_dlnk_tomo_limber_cpp", nl)
        raise SystemExit(1)
    if not (nk > 0):
        log.spdlog_critical("{}: k array size = {}", "dlnC_ks_dlnk_tomo_limber_cpp", nk)
        raise SystemExit(1)

    # ln k, each k checked (C lines 635-644).
    NSIZE = structs.redshift.shear_nbin
    lnkx = basics.malloc1d(nk)
    for m in range(nk):
        if not (k[m] > 0):
            log.spdlog_critical("{}: k({}) = {} not positive",
                                "dlnC_ks_dlnk_tomo_limber_cpp", m, k[m])
            raise SystemExit(1)
        lnkx[m] = math.log(k[m])

    # The multipoles (C lines 645-648).
    lx = basics.malloc1d(nl)
    for i in range(nl):
        lx[i] = l[i]

    # One batch, scattered into one (l, bin) matrix per k (C lines 649-659).
    dlnC = dlnC_ks_dlnk_grid(lnkx, nk, lx, nl, NSIZE)
    dlnCKSdlnk = [None] * nk
    for m in range(nk):
        KS = np.zeros((l.size, structs.redshift.shear_nbin))
        for nz in range(NSIZE):
            for i in range(nl):
                KS[i, nz] = dlnC[nz][m][i]
        dlnCKSdlnk[m] = KS

    # free(dlnC), free(lnkx), free(lx): nothing in Python (C lines 660-663).
    dlnC = None
    lnkx = None
    lx = None
    return to_np3d(dlnCKSdlnk)


# ---------------------------------------------------------------------------
# RESPONSE FUNCTION RF (2011.06469 eq 17) - REAL SPACE (C lines 669-685)
#
# The scale-cut statistic. For a data point of observable X,
#
#   RF(kmax) = int_{-inf}^{ln kmax} dlnk |dlnX/dlnk|
#              / int_{-inf}^{+inf} dlnk |dlnX/dlnk|
#
# is the fraction of the point's total log-k response accumulated
# below kmax; 1 - RF(kmax) is the share riding on scales above kmax,
# where the power-spectrum modeling (nonlinearity, baryons) is not
# trusted. Per-point cuts come from solving RF(kk) = alpha downstream
# of these exports (neither this file nor cosmo2D_scuts.c root-finds;
# see the cosmo2D_scuts.c preamble): kk is the wavenumber below which
# the point has accumulated fraction alpha of its response, and
# 2011.06469 keeps the point when kk <= kmax.
#
# This family: X = xi_pm(theta) and w_ks(theta).
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Shared batch engine of the two RF_xi_tomo_limber_cpp overloads:
# RF computed by RF_xi_tomo_limber_work on the ln kmax grid, indexed
# [2][NSIZE][nk][Ntheta] with row nz the pair (Z1(nz), Z2(nz)). The
# caller owns (and frees) the returned array.
# ---------------------------------------------------------------------------
def RF_xi_grid(lnkmaxx: np.ndarray, nk: int, NSIZE: int) -> np.ndarray:
    """RF of xi_pm on the ln kmax grid, from RF_xi_tomo_limber_work.

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::RF_xi_grid (3ab49b0)

    Parameters:
        lnkmaxx: ln kmax values (length nk), k in (Mpc/h)^-1; nk: number of kmax values.
        NSIZE: number of tomo shear power spectra.
    Returns: malloc4d array [2][NSIZE][nk][Ntheta] ([0] = xi+, [1] = xi-).
    """
    # (C lines 710-712.)
    RF = basics.malloc4d(2, NSIZE, nk, structs.Ntable.Ntheta)
    cosmo2D_scuts.RF_xi_tomo_limber_work(lnkmaxx, nk, NSIZE, RF)
    return RF


# ---------------------------------------------------------------------------
# Real-space response function RF(kmax, theta_nt) (2011.06469 eq 17)
# for the (ni, nj) source pair in either ordering.
#
# Point diagnostic: runs the full batch of RF_xi_grid at a single kmax
# and reads one entry, so it pays the whole-tomography batch cost per
# call. Loops over (kmax, nt, ni, nj) should call the array overload
# once and index the returned arrays instead.
# ---------------------------------------------------------------------------
def RF_xi_tomo_limber_cpp(k: float, nt: int, ni: int, nj: int) -> tuple:
    """RF of xi+ and xi- at one kmax, angular bin nt, and the (ni, nj) pair in either ordering (the scalar
    overload).

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::RF_xi_tomo_limber_cpp (3ab49b0)

    Parameters:
        k: cutoff wavenumber kmax in (Mpc/h)^-1; k <= 0 aborts (spdlog::critical + exit).
        nt: angular bin index (0..Ntheta-1); outside [0, Ntheta) aborts.
        ni, nj: the source redshift bins; outside [0, shear_nbin) aborts.
    Returns: (RF for xi+, RF for xi-), two doubles.
    """
    # The checks (C lines 744-759).
    if not (k > 0):
        log.spdlog_critical("{}: k = {} not positive",
                            "RF_xi_tomo_limber_cpp", k)
        raise SystemExit(1)
    if nt < 0 or nt > structs.Ntable.Ntheta - 1:
        log.spdlog_critical("{}: invalid angular bin input nt = {}",
                            "RF_xi_tomo_limber_cpp", nt)
        raise SystemExit(1)
    if (ni < 0 or ni > structs.redshift.shear_nbin - 1 or
            nj < 0 or nj > structs.redshift.shear_nbin - 1):
        log.spdlog_critical("{}: invalid bin input (ni, nj) = ({}, {})",
                            "RF_xi_tomo_limber_cpp", ni, nj)
        raise SystemExit(1)

    # The batch at one kmax, read at one entry (C lines 760-767).
    NSIZE = structs.tomo.shear_Npowerspectra
    lnkmax = math.log(k)
    RF = RF_xi_grid(np.array([lnkmax]), 1, NSIZE)
    q = redshift_spline.N_shear(ni, nj)  # symmetric: any (ni, nj) ordering works
    RFXIP = RF[0][q][0][nt]
    RFXIM = RF[1][q][0][nt]
    # free(RF): nothing in Python
    RF = None
    return (RFXIP, RFXIM)


# ---------------------------------------------------------------------------
# Real-space response function RF(kmax, theta) (2011.06469 eq 17) on a
# kmax grid, scattered from one RF_xi_grid call with both bin orderings
# filled (xi is symmetric).
# ---------------------------------------------------------------------------
def RF_xi_tomo_limber_cpp_2(k: np.ndarray) -> tuple:
    """RF of xi+ and xi- on a kmax grid (the array overload), both bin orderings filled.

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::RF_xi_tomo_limber_cpp (2) (3ab49b0)

    Parameters: k, cutoff wavenumbers kmax in (Mpc/h)^-1; an empty array or any k(m) <= 0 aborts
    (spdlog::critical + exit).
    Returns: (xi+, xi-), two arrays (nk, Ntheta, shear_nbin, shear_nbin): leading axis = kmax, then angular bin,
    then the source bin pair.
    """
    # An empty array stops the program (C lines 793-797).
    nk = int(k.size)
    if not (nk > 0):
        log.spdlog_critical("{}: k array size = {}", "RF_xi_tomo_limber_cpp", nk)
        raise SystemExit(1)

    # ln kmax, each k checked (C lines 798-807).
    NSIZE = structs.tomo.shear_Npowerspectra
    lnkmaxx = basics.malloc1d(nk)
    for m in range(nk):
        if not (k[m] > 0):
            log.spdlog_critical("{}: k({}) = {} not positive",
                                "RF_xi_tomo_limber_cpp", m, k[m])
            raise SystemExit(1)
        lnkmaxx[m] = math.log(k[m])

    # One batch, scattered into both orderings, one pair of cubes per kmax (C lines 808-832).
    RF = RF_xi_grid(lnkmaxx, nk, NSIZE)
    RFXIP = [None] * nk
    RFXIM = [None] * nk
    for m in range(nk):
        XP = np.zeros((structs.Ntable.Ntheta,
                       structs.redshift.shear_nbin,
                       structs.redshift.shear_nbin))
        XM = np.zeros((structs.Ntable.Ntheta,
                       structs.redshift.shear_nbin,
                       structs.redshift.shear_nbin))
        for nz in range(NSIZE):
            z1 = redshift_spline.Z1(nz)
            z2 = redshift_spline.Z2(nz)
            for i in range(structs.Ntable.Ntheta):
                XP[i, z1, z2] = RF[0][nz][m][i]
                XP[i, z2, z1] = XP[i, z1, z2]
                XM[i, z1, z2] = RF[1][nz][m][i]
                XM[i, z2, z1] = XM[i, z1, z2]
        RFXIP[m] = XP
        RFXIM[m] = XM

    # free(RF), free(lnkmaxx): nothing in Python (C lines 833-835).
    RF = None
    lnkmaxx = None
    return (cosmo2D_wrapper.to_np4d(RFXIP), cosmo2D_wrapper.to_np4d(RFXIM))


# ---------------------------------------------------------------------------
# Shared batch engine of the two RF_w_ks_tomo_cpp overloads: RF computed
# by RF_w_ks_tomo_limber_work on the ln kmax grid, indexed
# [NSIZE][nk][Ntheta] with row nz the source bin. The caller owns (and
# frees) the returned array.
# ---------------------------------------------------------------------------
def RF_w_ks_grid(lnkmaxx: np.ndarray, nk: int, NSIZE: int) -> np.ndarray:
    """RF of w_ks on the ln kmax grid, from RF_w_ks_tomo_limber_work.

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::RF_w_ks_grid (3ab49b0)

    Parameters:
        lnkmaxx: ln kmax values (length nk), k in (Mpc/h)^-1; nk: number of kmax values.
        NSIZE: number of source tomographic bins (= shear_nbin).
    Returns: malloc3d array [NSIZE][nk][Ntheta].
    """
    # (C lines 863-865.)
    RF = basics.malloc3d(NSIZE, nk, structs.Ntable.Ntheta)
    cosmo2D_scuts.RF_w_ks_tomo_limber_work(lnkmaxx, nk, NSIZE, RF)
    return RF


# ---------------------------------------------------------------------------
# CMB-lensing x shear response function RF(kmax, theta_nt) (2011.06469
# eq 17) for source bin ni.
#
# Point diagnostic: runs the full batch of RF_w_ks_grid at a single
# kmax and reads one entry, so it pays the whole-tomography batch cost
# per call. Loops over (kmax, nt, ni) should call the array overload
# once and index the returned array instead.
# ---------------------------------------------------------------------------
def RF_w_ks_tomo_cpp(k: float, nt: int, ni: int) -> float:
    """RF of w_ks at one kmax, angular bin nt, and source bin ni (the scalar overload).

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::RF_w_ks_tomo_cpp (3ab49b0)

    Parameters:
        k: cutoff wavenumber kmax in (Mpc/h)^-1; k <= 0 aborts (spdlog::critical + exit).
        nt: angular bin index (0..Ntheta-1); outside [0, Ntheta) aborts.
        ni: source redshift bin; outside [0, shear_nbin) aborts.
    Returns: RF as a double.
    """
    # The checks (C lines 895-909).
    if not (k > 0):
        log.spdlog_critical("{}: k = {} not positive",
                            "RF_w_ks_tomo_cpp", k)
        raise SystemExit(1)
    if nt < 0 or nt > structs.Ntable.Ntheta - 1:
        log.spdlog_critical("{}: invalid angular bin input nt = {}",
                            "RF_w_ks_tomo_cpp", nt)
        raise SystemExit(1)
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.spdlog_critical("{}: invalid bin input ni = {}",
                            "RF_w_ks_tomo_cpp", ni)
        raise SystemExit(1)

    # The batch at one kmax, read at one entry (C lines 910-915).
    NSIZE = structs.redshift.shear_nbin
    lnkmax = math.log(k)
    RF = RF_w_ks_grid(np.array([lnkmax]), 1, NSIZE)
    RFWKS = RF[ni][0][nt]
    # free(RF): nothing in Python
    RF = None
    return RFWKS


# ---------------------------------------------------------------------------
# CMB-lensing x shear response function RF(kmax, theta) (2011.06469
# eq 17) on a kmax grid, scattered from one RF_w_ks_grid call (one
# column per source bin).
# ---------------------------------------------------------------------------
def RF_w_ks_tomo_cpp_2(k: np.ndarray) -> np.ndarray:
    """RF of w_ks on a kmax grid (the array overload).

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::RF_w_ks_tomo_cpp (2) (3ab49b0)

    Parameters: k, cutoff wavenumbers kmax in (Mpc/h)^-1; an empty array or any k(m) <= 0 aborts
    (spdlog::critical + exit).
    Returns: array (nk, Ntheta, shear_nbin): leading axis = kmax, then angular bin, then source bin.
    """
    # An empty array stops the program (C lines 940-944).
    nk = int(k.size)
    if not (nk > 0):
        log.spdlog_critical("{}: k array size = {}", "RF_w_ks_tomo_cpp", nk)
        raise SystemExit(1)

    # ln kmax, each k checked (C lines 945-954).
    NSIZE = structs.redshift.shear_nbin
    lnkmaxx = basics.malloc1d(nk)
    for m in range(nk):
        if not (k[m] > 0):
            log.spdlog_critical("{}: k({}) = {} not positive",
                                "RF_w_ks_tomo_cpp", m, k[m])
            raise SystemExit(1)
        lnkmaxx[m] = math.log(k[m])

    # One batch, scattered into one (theta, bin) matrix per kmax (C lines 955-966).
    RF = RF_w_ks_grid(lnkmaxx, nk, NSIZE)
    RFWKS = [None] * nk
    for m in range(nk):
        WK = np.zeros((structs.Ntable.Ntheta, structs.redshift.shear_nbin))
        for nz in range(NSIZE):
            for i in range(structs.Ntable.Ntheta):
                WK[i, nz] = RF[nz][m][i]
        RFWKS[m] = WK

    # free(RF), free(lnkmaxx): nothing in Python (C lines 967-969).
    RF = None
    lnkmaxx = None
    return to_np3d(RFWKS)


# ---------------------------------------------------------------------------
# RESPONSE FUNCTION RF (2011.06469 eq 17) - FOURIER SPACE (C lines 975-979)
#
# The same statistic as the REAL SPACE banner above - RF(kmax) =
# (response below kmax) / (total response), from integrating
# |dlnX/dlnk| in ln k - now for X = C_l^ss and C_l^ks per multipole.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Shared batch engine of the two RF_C_ss_tomo_limber_cpp overloads:
# RF computed by RF_C_ss_tomo_limber_work on the (ln kmax, ell) grid,
# indexed [2][NSIZE][nk][nl] with row nz the pair (Z1(nz), Z2(nz)).
# The caller owns (and frees) the returned array.
# ---------------------------------------------------------------------------
def RF_C_ss_grid(lnkmaxx: np.ndarray, nk: int, lx: np.ndarray, nl: int, NSIZE: int) -> np.ndarray:
    """RF of C_ss (EE, BB) on the (ln kmax, ell) grid, from RF_C_ss_tomo_limber_work.

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::RF_C_ss_grid (3ab49b0)

    Parameters:
        lnkmaxx: ln kmax values (length nk), k in (Mpc/h)^-1; nk: number of kmax values.
        lx: multipole values (length nl); nl: number of multipole values.
        NSIZE: number of tomo shear power spectra.
    Returns: malloc4d array [2][NSIZE][nk][nl] ([0] = EE, [1] = BB).
    """
    # (C lines 1008-1010.)
    RF = basics.malloc4d(2, NSIZE, nk, nl)
    cosmo2D_scuts.RF_C_ss_tomo_limber_work(lnkmaxx, nk, lx, nl, NSIZE, RF)
    return RF


# ---------------------------------------------------------------------------
# Fourier-space response function RF(kmax, l) (2011.06469 eq 17) for
# the (ni, nj) source pair in either ordering.
#
# Point diagnostic: runs the full batch of RF_C_ss_grid at a single
# (kmax, l) and reads one entry, so it pays the whole-tomography batch
# cost per call. Loops over (kmax, l, ni, nj) should call the array
# overload once and index the returned arrays instead.
# ---------------------------------------------------------------------------
def RF_C_ss_tomo_limber_cpp(k: float, l: float, ni: int, nj: int) -> tuple:
    """RF of C_EE and C_BB at one (kmax, l) for the (ni, nj) pair in either ordering (the scalar overload).

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::RF_C_ss_tomo_limber_cpp (3ab49b0)

    Parameters:
        k: cutoff wavenumber kmax in (Mpc/h)^-1; k <= 0 aborts (spdlog::critical + exit).
        l: multipole.
        ni, nj: the source redshift bins; outside [0, shear_nbin) aborts.
    Returns: (RF for EE, RF for BB), two doubles.
    """
    # The checks (C lines 1042-1052).
    if not (k > 0):
        log.spdlog_critical("{}: k = {} not positive",
                            "RF_C_ss_tomo_limber_cpp", k)
        raise SystemExit(1)
    if (ni < 0 or ni > structs.redshift.shear_nbin - 1 or
            nj < 0 or nj > structs.redshift.shear_nbin - 1):
        log.spdlog_critical("{}: invalid bin input (ni, nj) = ({}, {})",
                            "RF_C_ss_tomo_limber_cpp", ni, nj)
        raise SystemExit(1)

    # The batch on a 1 x 1 grid, read at the pair's row (C lines 1053-1061).
    NSIZE = structs.tomo.shear_Npowerspectra
    lnkmax = math.log(k)
    lx = l
    RF = RF_C_ss_grid(np.array([lnkmax]), 1, np.array([lx]), 1, NSIZE)
    q = redshift_spline.N_shear(ni, nj)  # symmetric: any (ni, nj) ordering works
    RFEE = RF[0][q][0][0]
    RFBB = RF[1][q][0][0]
    # free(RF): nothing in Python
    RF = None
    return (RFEE, RFBB)


# ---------------------------------------------------------------------------
# Fourier-space response function RF(kmax, l) (2011.06469 eq 17) on a
# (kmax, l) grid, scattered from one RF_C_ss_grid call; only the
# enumerated Z1 <= Z2 ordering is filled, the reversed entries stay
# zero.
# ---------------------------------------------------------------------------
def RF_C_ss_tomo_limber_cpp_2(k: np.ndarray, l: np.ndarray) -> tuple:
    """RF of C_EE and C_BB on a (kmax, l) grid (the array overload); only Z1 <= Z2 is filled.

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::RF_C_ss_tomo_limber_cpp (2) (3ab49b0)

    Parameters:
        k: cutoff wavenumbers kmax in (Mpc/h)^-1; an empty array or any k(m) <= 0 aborts (spdlog::critical + exit).
        l: multipoles; an empty array aborts.
    Returns: (EE, BB), two arrays (nk, nl, shear_nbin, shear_nbin): leading axis = kmax, then multipole, then the
    source bin pair.
    """
    # Empty arrays stop the program (C lines 1090-1099). `cosmolike/cosmo2D_scuts_wrapper.cpp`, suspected bug 1: the
    # messages name RF_w_ks_tomo_cpp, not this function.
    nl = int(l.size)
    nk = int(k.size)
    if not (nl > 0):
        log.spdlog_critical("{}: l array size = {}", "RF_w_ks_tomo_cpp", nl)
        raise SystemExit(1)
    if not (nk > 0):
        log.spdlog_critical("{}: k array size = {}", "RF_w_ks_tomo_cpp", nk)
        raise SystemExit(1)

    # ln kmax, each k checked (C lines 1100-1109).
    NSIZE = structs.tomo.shear_Npowerspectra
    lnkmaxx = basics.malloc1d(nk)
    for m in range(nk):
        if not (k[m] > 0):
            log.spdlog_critical("{}: k({}) = {} not positive",
                                "RF_C_ss_tomo_limber_cpp", m, k[m])
            raise SystemExit(1)
        lnkmaxx[m] = math.log(k[m])

    # The multipoles (C lines 1110-1113).
    lx = basics.malloc1d(nl)
    for i in range(nl):
        lx[i] = l[i]

    # One batch, scattered into one (l, i, j) cube per kmax (C lines 1114-1134).
    RF = RF_C_ss_grid(lnkmaxx, nk, lx, nl, NSIZE)
    RFEE = [None] * nk
    RFBB = [None] * nk
    for m in range(nk):
        EE = np.zeros((l.size,
                       structs.redshift.shear_nbin,
                       structs.redshift.shear_nbin))
        BB = np.zeros((l.size,
                       structs.redshift.shear_nbin,
                       structs.redshift.shear_nbin))
        for nz in range(NSIZE):
            for i in range(nl):
                EE[i, redshift_spline.Z1(nz), redshift_spline.Z2(nz)] = RF[0][nz][m][i]
                BB[i, redshift_spline.Z1(nz), redshift_spline.Z2(nz)] = RF[1][nz][m][i]
        RFEE[m] = EE
        RFBB[m] = BB

    # free(RF), free(lnkmaxx), free(lx): nothing in Python (C lines 1135-1138).
    RF = None
    lnkmaxx = None
    lx = None
    return (cosmo2D_wrapper.to_np4d(RFEE), cosmo2D_wrapper.to_np4d(RFBB))


# ---------------------------------------------------------------------------
# Shared batch engine of the two RF_C_ks_tomo_limber_cpp overloads:
# RF computed by RF_C_ks_tomo_limber_work on the (ln kmax, ell) grid,
# indexed [NSIZE][nk][nl] with row nz the source bin. The caller owns
# (and frees) the returned array.
# ---------------------------------------------------------------------------
def RF_C_ks_grid(lnkmaxx: np.ndarray, nk: int, lx: np.ndarray, nl: int, NSIZE: int) -> np.ndarray:
    """RF of C_ks on the (ln kmax, ell) grid, from RF_C_ks_tomo_limber_work.

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::RF_C_ks_grid (3ab49b0)

    Parameters:
        lnkmaxx: ln kmax values (length nk), k in (Mpc/h)^-1; nk: number of kmax values.
        lx: multipole values (length nl); nl: number of multipole values.
        NSIZE: number of source tomographic bins (= shear_nbin).
    Returns: malloc3d array [NSIZE][nk][nl].
    """
    # (C lines 1170-1172.)
    RF = basics.malloc3d(NSIZE, nk, nl)
    cosmo2D_scuts.RF_C_ks_tomo_limber_work(lnkmaxx, nk, lx, nl, NSIZE, RF)
    return RF


# ---------------------------------------------------------------------------
# CMB-lensing x shear fourier-space response function RF(kmax, l)
# (2011.06469 eq 17) for source bin ni.
#
# Point diagnostic: runs the full batch of RF_C_ks_grid at a single
# (kmax, l) and reads one entry, so it pays the whole-tomography batch
# cost per call. Loops over (kmax, l, ni) should call the array
# overload once and index the returned array instead.
# ---------------------------------------------------------------------------
def RF_C_ks_tomo_limber_cpp(k: float, l: float, ni: int) -> float:
    """RF of C_ks at one (kmax, l) and source bin ni (the scalar overload).

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::RF_C_ks_tomo_limber_cpp (3ab49b0)

    Parameters:
        k: cutoff wavenumber kmax in (Mpc/h)^-1; k <= 0 aborts (spdlog::critical + exit).
        l: multipole.
        ni: source redshift bin; outside [0, shear_nbin) aborts.
    Returns: RF as a double.
    """
    # The checks (C lines 1202-1211).
    if not (k > 0):
        log.spdlog_critical("{}: k = {} not positive",
                            "RF_C_ks_tomo_limber_cpp", k)
        raise SystemExit(1)
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.spdlog_critical("{}: invalid bin input ni = {}",
                            "RF_C_ks_tomo_limber_cpp", ni)
        raise SystemExit(1)

    # The batch on a 1 x 1 grid, read at bin ni (C lines 1212-1218).
    NSIZE = structs.redshift.shear_nbin
    lnkmax = math.log(k)
    lx = l
    RF = RF_C_ks_grid(np.array([lnkmax]), 1, np.array([lx]), 1, NSIZE)
    RFKS = RF[ni][0][0]
    # free(RF): nothing in Python
    RF = None
    return RFKS


# ---------------------------------------------------------------------------
# CMB-lensing x shear fourier-space response function RF(kmax, l)
# (2011.06469 eq 17) on a (kmax, l) grid, scattered from one
# RF_C_ks_grid call (one column per source bin).
# ---------------------------------------------------------------------------
def RF_C_ks_tomo_limber_cpp_2(k: np.ndarray, l: np.ndarray) -> np.ndarray:
    """RF of C_ks on a (kmax, l) grid (the array overload).

    Translates: cosmolike/cosmo2D_scuts_wrapper.cpp#cosmolike_interface::RF_C_ks_tomo_limber_cpp (2) (3ab49b0)

    Parameters:
        k: cutoff wavenumbers kmax in (Mpc/h)^-1; an empty array or any k(m) <= 0 aborts (spdlog::critical + exit).
        l: multipoles; an empty array aborts.
    Returns: array (nk, nl, shear_nbin): leading axis = kmax, then multipole, then source bin.
    """
    # Empty arrays stop the program (C lines 1245-1254).
    nl = int(l.size)
    nk = int(k.size)
    if not (nl > 0):
        log.spdlog_critical("{}: l array size = {}", "RF_C_ks_tomo_limber_cpp", nl)
        raise SystemExit(1)
    if not (nk > 0):
        log.spdlog_critical("{}: k array size = {}", "RF_C_ks_tomo_limber_cpp", nk)
        raise SystemExit(1)

    # ln kmax, each k checked (C lines 1255-1264).
    NSIZE = structs.redshift.shear_nbin
    lnkmaxx = basics.malloc1d(nk)
    for m in range(nk):
        if not (k[m] > 0):
            log.spdlog_critical("{}: k({}) = {} not positive",
                                "RF_C_ks_tomo_limber_cpp", m, k[m])
            raise SystemExit(1)
        lnkmaxx[m] = math.log(k[m])

    # The multipoles (C lines 1265-1268).
    lx = basics.malloc1d(nl)
    for i in range(nl):
        lx[i] = l[i]

    # One batch, scattered into one (l, bin) matrix per kmax (C lines 1269-1279).
    RF = RF_C_ks_grid(lnkmaxx, nk, lx, nl, NSIZE)
    RFKS = [None] * nk
    for m in range(nk):
        KS = np.zeros((l.size, structs.redshift.shear_nbin))
        for nz in range(NSIZE):
            for i in range(nl):
                KS[i, nz] = RF[nz][m][i]
        RFKS[m] = KS

    # free(RF), free(lnkmaxx), free(lx): nothing in Python (C lines 1280-1283).
    RF = None
    lnkmaxx = None
    lx = None
    return to_np3d(RFKS)
