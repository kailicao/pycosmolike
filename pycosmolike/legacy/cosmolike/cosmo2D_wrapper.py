"""The batch evaluators behind the theory bindings: the two-point functions of cosmo2D.c for every tomographic bin
at once, as arrays (angle or multipole, bin, bin).

Translates cosmolike/cosmo2D_wrapper.cpp and its header cosmo2D_wrapper.hpp (cocoa-cosmolike-core, 3ab49b0),
namespace cosmolike_interface. Armadillo's columns, matrices, and cubes are NumPy arrays of the same shape and
indices (`xp(i,z1,z2)` is `xp[i, z1, z2]`; Armadillo's size constructors zero-fill, as `np.zeros`, and
`arma::fill::none` is `np.empty`); an `arma::field` of cubes is a list of arrays; CARMA's conversion to NumPy
(`carma::cube_to_arr`, Fortran-ordered) is `np.asfortranarray`. Overloads are numbered in the order of the .cpp,
as the site numbers them: the vector overload first for C_ss, C_gs, C_gg, the scalar one first for C_gk, C_ks, C_kk.
"""

import math

import numpy as np

from pycosmolike.legacy import log
from pycosmolike.legacy.cosmolike import structs
from pycosmolike.legacy.cosmolike import basics
from pycosmolike.legacy.cosmolike import cosmo2D
from pycosmolike.legacy.cosmolike import redshift_spline


# ---------------------------------------------------------------------------
# The header's inline helper
# ---------------------------------------------------------------------------

def to_np4d(f: list) -> np.ndarray:
    """Stack a field of equally shaped cubes into a Fortran-ordered 4D array (n_elem, rows, cols, slices).

    Translates: cosmolike/cosmo2D_wrapper.hpp#cosmolike_interface::to_np4d (3ab49b0)

    Parameters: f, a list of equally shaped 3D arrays (a mismatch stops the program).
    Returns: the stacked array; an empty field gives a (0, 0, 0, 0) array.
    """
    # An empty field (header lines 40-42).
    if 0 == len(f):
        return np.zeros((0, 0, 0, 0), order="F")

    # The shape of the first cube, and the count (header lines 43-47).
    c0 = f[0]
    n1 = int(c0.shape[0])
    n2 = int(c0.shape[1])
    n3 = int(c0.shape[2])
    n4 = int(len(f))

    # Every cube must have the same shape (header lines 49-57).
    for k in range(1, n4):
        ck = f[k]
        m1 = int(ck.shape[0])
        m2 = int(ck.shape[1])
        m3 = int(ck.shape[2])
        if m1 != n1 or m2 != n2 or m3 != n3:
            log.spdlog_critical("{}: incompatible array structure", "to_np4d"); raise SystemExit(1)

    # First, a list of the converted cubes (header lines 59-61).
    t = []
    for k in range(n4): t.append(np.asfortranarray(f[k]))

    # Second, the list stacked into a 4D array (header lines 63-65).
    tmp = np.stack(t, axis=0)

    # Last, Fortran order, as the declared return type (f_style) (header lines 67-69).
    fA = np.asfortranarray(tmp)
    return np.asarray(fA, dtype=np.float64, order="F")


# ---------------------------------------------------------------------------
# Bin centers and real-space (theta-binned) projections
# ---------------------------------------------------------------------------

def get_binning_real_space() -> np.ndarray:
    """The area-weighted bin-center angles (arcmin) of the Ntable.Ntheta angular bins, log-spaced between
    Ntable.vt[RANGE_MIN] and Ntable.vt[RANGE_MAX].

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::get_binning_real_space (3ab49b0)

    Parameters: none (reads Ntable.Ntheta and Ntable.vt).
    Returns: an array of length Ntable.Ntheta, the bin centers in arcmin.
    """
    # The log-spaced edges, each center the mean angle of its annulus, in arcmin (C lines 90-99).
    result = np.empty(structs.Ntable.Ntheta)
    logdt = ((math.log(structs.Ntable.vt[structs.RANGE_MAX]) - math.log(structs.Ntable.vt[structs.RANGE_MIN]))
             / structs.Ntable.Ntheta)
    for i in range(structs.Ntable.Ntheta):
        thetamin = math.exp(math.log(structs.Ntable.vt[structs.RANGE_MIN]) + (i + 0.0) * logdt)
        thetamax = math.exp(math.log(structs.Ntable.vt[structs.RANGE_MIN]) + (i + 1.0) * logdt)
        theta = ((2. / 3.) * (math.pow(thetamax, 3) - math.pow(thetamin, 3)) /
                 (thetamax*thetamax - thetamin*thetamin))
        result[i] = theta / 2.90888208665721580e-4
    return result


def get_binning_fourier_space() -> np.ndarray:
    """The log-spaced bin-center multipoles (geometric centers) of the like.Ncl Fourier-space bins.

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::get_binning_fourier_space (3ab49b0)

    Parameters: none (reads like.Ncl and like.lrange).
    Returns: an array of length like.Ncl, the bin-center multipoles.
    """
    # The geometric center of each logarithmic bin (C lines 122-128).
    result = np.empty(structs.like.Ncl)
    logdl = ((math.log(structs.like.lrange[structs.RANGE_MAX]) -
              math.log(structs.like.lrange[structs.RANGE_MIN]))/structs.like.Ncl)
    for i in range(structs.like.Ncl):
        result[i] = math.exp(math.log(structs.like.lrange[structs.RANGE_MIN]) + (i + 0.5)*logdl)
    return result


def xi_pm_tomo_cpp() -> tuple:
    """Cosmic shear xi+ and xi- at every angular bin and source-bin pair, both orderings filled (Limber).

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::xi_pm_tomo_cpp (3ab49b0)

    Parameters: none (reads Ntable.Ntheta, redshift.shear_nbin, tomo.shear_Npowerspectra).
    Returns: (xi+, xi-), two arrays (Ntheta, shear_nbin, shear_nbin).
    """
    # The two cubes, zero-filled (C lines 155-162).
    xp = np.zeros((structs.Ntable.Ntheta,
                   structs.redshift.shear_nbin,
                   structs.redshift.shear_nbin))
    xm = np.zeros((structs.Ntable.Ntheta,
                   structs.redshift.shear_nbin,
                   structs.redshift.shear_nbin))

    # Each enumerated pair at each angle, copied to both orderings; pm = -1 selects xi- (C lines 163-172).
    for nz in range(structs.tomo.shear_Npowerspectra):
        for i in range(structs.Ntable.Ntheta):
            z1 = redshift_spline.Z1(nz)
            z2 = redshift_spline.Z2(nz)
            xp[i, z1, z2] = cosmo2D.xi_pm_tomo(1, i, z1, z2, 1)
            xm[i, z1, z2] = cosmo2D.xi_pm_tomo(-1, i, z1, z2, 1)
            xp[i, z2, z1] = xp[i, z1, z2]
            xm[i, z2, z1] = xm[i, z1, z2]
    return (np.asfortranarray(xp), np.asfortranarray(xm))


def w_gammat_tomo_cpp() -> np.ndarray:
    """Galaxy-galaxy lensing gamma_t at every angular bin and enumerated (lens, source) pair, Limber or not as
    like.adopt_limber[LIMBER_GS] says.

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::w_gammat_tomo_cpp (3ab49b0)

    Parameters: none (reads Ntable.Ntheta, tomo.ggl_Npowerspectra, the bin counts, like.adopt_limber).
    Returns: an array (Ntheta, clustering_nbin, shear_nbin), zero outside the enumerated pairs.
    """
    # The enumerated pairs at each angle (C lines 199-209).
    result = np.zeros((structs.Ntable.Ntheta,
                       structs.redshift.clustering_nbin,
                       structs.redshift.shear_nbin))
    for nz in range(structs.tomo.ggl_Npowerspectra):
        for i in range(structs.Ntable.Ntheta):
            result[i, redshift_spline.ZL(nz), redshift_spline.ZS(nz)] = cosmo2D.w_gammat_tomo(
                i, redshift_spline.ZL(nz), redshift_spline.ZS(nz), structs.like.adopt_limber[structs.LIMBER_GS])
    return result


def w_gg_tomo_cpp() -> np.ndarray:
    """Galaxy clustering w(theta) at every angular bin, auto pairs only, Limber or not as
    like.adopt_limber[LIMBER_GG] says.

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::w_gg_tomo_cpp (3ab49b0)

    Parameters: none (reads Ntable.Ntheta, tomo.clustering_Npowerspectra, redshift.clustering_nbin,
        like.adopt_limber).
    Returns: an array (Ntheta, clustering_nbin, clustering_nbin), the diagonal filled.
    """
    # The auto pairs at each angle (C lines 235-244).
    result = np.zeros((structs.Ntable.Ntheta,
                       structs.redshift.clustering_nbin,
                       structs.redshift.clustering_nbin))
    for nz in range(structs.tomo.clustering_Npowerspectra):
        for i in range(structs.Ntable.Ntheta):
            result[i, nz, nz] = cosmo2D.w_gg_tomo(i, nz, nz, structs.like.adopt_limber[structs.LIMBER_GG])
    return result


def w_ks_tomo_cpp() -> np.ndarray:
    """CMB lensing x shear w_ks at every angular bin and source bin (Limber; not bound by any module).

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::w_ks_tomo_cpp (3ab49b0)

    Parameters: none (reads Ntable.Ntheta, redshift.shear_nbin).
    Returns: an array (Ntheta, shear_nbin).
    """
    # Every source bin at each angle (C lines 268-276).
    result = np.zeros((structs.Ntable.Ntheta,
                       structs.redshift.shear_nbin))
    for nz in range(structs.redshift.shear_nbin):
        for i in range(structs.Ntable.Ntheta):
            result[i, nz] = cosmo2D.w_ks_tomo(i, nz, 1)
    return result


# ---------------------------------------------------------------------------
# Fourier-space C_l: shear-shear (EE, BB tuple)
# ---------------------------------------------------------------------------

def C_ss_tomo_limber_cubes(l: np.ndarray, EE: np.ndarray, BB: np.ndarray) -> None:
    """The shared engine of the two C_ss_tomo_limber_cpp overloads: one batched C_ss_tomo_limber_nointerp_ells
    call, scattered into the (ell, ni, nj) cubes with ni <= nj; the reversed entries stay zero.

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::C_ss_tomo_limber_cubes (3ab49b0)

    Parameters:
        l: the multipoles.
        EE: (nell, shear_nbin, shear_nbin), written: the EE cube.
        BB: (nell, shear_nbin, shear_nbin), written: the BB cube.
    Returns: nothing; the result is written into EE and BB.
    """
    # One batched call for every pair and multipole (C lines 304-308).
    nell = int(l.size)
    NSIZE = structs.tomo.shear_Npowerspectra
    tmp_EE = basics.malloc2d(NSIZE, nell)
    tmp_BB = basics.malloc2d(NSIZE, nell)
    cosmo2D.C_ss_tomo_limber_nointerp_ells(l, nell, NSIZE, tmp_EE, tmp_BB)

    # The rows scattered into the cubes at (Z1, Z2) (C lines 309-314).
    for nz in range(NSIZE):
        for i in range(nell):
            EE[i, redshift_spline.Z1(nz), redshift_spline.Z2(nz)] = tmp_EE[nz, i]
            BB[i, redshift_spline.Z1(nz), redshift_spline.Z2(nz)] = tmp_BB[nz, i]
    # free(tmp_EE), free(tmp_BB): nothing in Python (C lines 315-316).


def C_ss_tomo_limber_cpp(l: np.ndarray) -> tuple:
    """Shear-shear Limber C_l at many multipoles (the vector overload); only the enumerated Z1 <= Z2 ordering
    is filled.

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::C_ss_tomo_limber_cpp (3ab49b0)

    Parameters: l, the multipoles (need not be integers; an empty array stops the program).
    Returns: (EE, BB), two arrays (nell, shear_nbin, shear_nbin).
    """
    # An empty array stops the program (C lines 341-344).
    if not (l.size > 0):
        log.spdlog_critical("{}: l array size = {}", "C_ss_tomo_limber_cpp", l.size)
        raise SystemExit(1)

    # The two cubes, filled by the shared engine (C lines 345-354).
    EE = np.zeros((l.size,
                   structs.redshift.shear_nbin,
                   structs.redshift.shear_nbin))
    BB = np.zeros((l.size,
                   structs.redshift.shear_nbin,
                   structs.redshift.shear_nbin))
    C_ss_tomo_limber_cubes(l, EE, BB)
    return (np.asfortranarray(EE), np.asfortranarray(BB))


def C_ss_tomo_limber_cpp_2(l: float, ni: int, nj: int) -> tuple:
    """Shear-shear Limber C_l at one multipole for the (ni, nj) source pair in either ordering (the scalar
    overload; it runs the whole batch at one multipole).

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::C_ss_tomo_limber_cpp (2) (3ab49b0)

    Parameters:
        l: the multipole.
        ni, nj: the source bins (outside [0, shear_nbin) stops the program).
    Returns: (EE, BB), two doubles.
    """
    # Invalid bins stop the program (C lines 384-389).
    if (ni < 0 or ni > structs.redshift.shear_nbin - 1 or
            nj < 0 or nj > structs.redshift.shear_nbin - 1):
        log.spdlog_critical("{}: invalid bin input (ni, nj) = ({}, {})",
                            "C_ss_tomo_limber_cpp", ni, nj)
        raise SystemExit(1)

    # The batch at the one multipole (C lines 390-400).
    ell = np.zeros(1)
    ell[0] = l
    EE = np.zeros((1,
                   structs.redshift.shear_nbin,
                   structs.redshift.shear_nbin))
    BB = np.zeros((1,
                   structs.redshift.shear_nbin,
                   structs.redshift.shear_nbin))
    C_ss_tomo_limber_cubes(ell, EE, BB)

    # The ordered entry, the only one filled (C lines 401-405).
    zmin = ni if (ni < nj) else nj
    zmax = nj if (ni < nj) else ni
    return (EE[0, zmin, zmax], BB[0, zmin, zmax])


# ---------------------------------------------------------------------------
# Fourier-space C_l: galaxy-galaxy lensing
# ---------------------------------------------------------------------------

def gs_bins() -> np.ndarray:
    """The (lens, source) bins of every enumerated ggl pair, as doubles.

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::gs_bins (3ab49b0)

    Parameters: none (reads tomo.ggl_Npowerspectra and the ZL/ZS enumeration).
    Returns: an array (ggl_Npowerspectra, 2), row nz = (ZL(nz), ZS(nz)).
    """
    # One row per pair (C lines 424-429).
    result = np.zeros((structs.tomo.ggl_Npowerspectra, 2))
    for nz in range(structs.tomo.ggl_Npowerspectra):
        result[nz, 0] = redshift_spline.ZL(nz)
        result[nz, 1] = redshift_spline.ZS(nz)
    return result


def C_gs_tomo_limber_cpp(l: np.ndarray) -> np.ndarray:
    """Galaxy-galaxy lensing Limber C_l at many multipoles (the vector overload): one batched call for every
    enumerated ggl pair; the other pairs stay zero.

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::C_gs_tomo_limber_cpp (3ab49b0)

    Parameters: l, the multipoles (need not be integers; an empty array stops the program).
    Returns: an array (nell, clustering_nbin, shear_nbin).
    """
    # An empty array stops the program (C lines 454-459).
    if not (l.size > 0):
        log.spdlog_critical("{}: l array size = {}",
                            "C_gs_tomo_limber_cpp",
                            l.size)
        raise SystemExit(1)

    # One batched call, the rows scattered at (ZL, ZS) (C lines 460-474).
    result = np.zeros((l.size,
                       structs.redshift.clustering_nbin,
                       structs.redshift.shear_nbin))
    nell = int(l.size)
    NSIZE = structs.tomo.ggl_Npowerspectra
    tmp = basics.malloc2d(NSIZE, nell)
    cosmo2D.C_gs_tomo_limber_nointerp_ells(l, nell, NSIZE, tmp)
    for nz in range(NSIZE):
        for i in range(nell):
            result[i, redshift_spline.ZL(nz), redshift_spline.ZS(nz)] = tmp[nz, i]
    # free(tmp): nothing in Python (C line 473).
    return result


def C_gs_tomo_limber_cpp_2(l: float, ni: int, nj: int) -> float:
    """Galaxy-galaxy lensing Limber C_l at one multipole for the (lens ni, source nj) pair (the scalar overload,
    through the vector one); 0 for a pair outside the enumeration.

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::C_gs_tomo_limber_cpp (2) (3ab49b0)

    Parameters:
        l: the multipole.
        ni: the lens bin (outside [0, clustering_nbin) stops the program).
        nj: the source bin (outside [0, shear_nbin) stops the program).
    Returns: C_l^gs of the pair.
    """
    # Invalid bins stop the program (C lines 505-510).
    if (ni < 0 or ni > structs.redshift.clustering_nbin - 1 or
            nj < 0 or nj > structs.redshift.shear_nbin - 1):
        log.spdlog_critical("{}: invalid bin input (ni, nj) = ({}, {})",
                            "C_gs_tomo_limber_cpp", ni, nj)
        raise SystemExit(1)

    # The vector overload at the one multipole (C lines 511-514).
    ell = np.zeros(1)
    ell[0] = l
    res = C_gs_tomo_limber_cpp(ell)
    return res[0, ni, nj]


# ---------------------------------------------------------------------------
# Fourier-space C_l: galaxy clustering (auto pairs)
# ---------------------------------------------------------------------------

def C_gg_tomo_limber_cpp(l: np.ndarray) -> np.ndarray:
    """Galaxy-clustering Limber C_l at every auto pair and many multipoles (the vector overload): one batched call.

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::C_gg_tomo_limber_cpp (3ab49b0)

    Parameters: l, the multipoles (need not be integers; an empty array stops the program).
    Returns: an array (nell, clustering_nbin, clustering_nbin), the diagonal filled.
    """
    # An empty array stops the program (C lines 539-544).
    if l.size == 0:
        log.spdlog_critical("{}: l array size = {}",
                            "C_gg_tomo_limber_cpp",
                            l.size)
        raise SystemExit(1)

    # One batched call, the rows on the diagonal (C lines 545-559).
    result = np.zeros((l.size,
                       structs.redshift.clustering_nbin,
                       structs.redshift.clustering_nbin))
    nell = int(l.size)
    NSIZE = structs.redshift.clustering_nbin
    tmp = basics.malloc2d(NSIZE, nell)
    cosmo2D.C_gg_tomo_limber_nointerp_ells(l, nell, NSIZE, tmp)
    for nz in range(NSIZE):
        for i in range(nell):
            result[i, nz, nz] = tmp[nz, i]
    # free(tmp): nothing in Python (C line 558).
    return result


def C_gg_tomo_limber_cpp_2(l: float, nz: int) -> float:
    """Galaxy-clustering Limber C_l at one multipole and one auto pair (the scalar overload, through the vector
    one; not bound by any module).

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::C_gg_tomo_limber_cpp (2) (3ab49b0)

    Parameters:
        l: the multipole.
        nz: the lens bin (outside [0, clustering_nbin) stops the program).
    Returns: C_l^gg of the (nz, nz) pair.
    """
    # An invalid bin stops the program (C lines 586-590).
    if nz < 0 or nz > structs.redshift.clustering_nbin - 1:
        log.spdlog_critical("{}: invalid bin input nz = {}",
                            "C_gg_tomo_limber_cpp", nz)
        raise SystemExit(1)

    # The vector overload at the one multipole (C lines 591-594).
    ell = np.zeros(1)
    ell[0] = l
    res = C_gg_tomo_limber_cpp(ell)
    return res[0, nz, nz]


def C_gg_tomo_cpp(l: np.ndarray) -> np.ndarray:
    """Galaxy-clustering C_l with the non-Limber low multipoles: the Limber cube, with every l < LMAX_NOLIMBER
    overwritten by C_cl_tomo's value at the integer (int)(l + 1e-13).

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::C_gg_tomo_cpp (3ab49b0)

    Parameters: l, the multipoles (an empty array stops the program).
    Returns: an array (nell, clustering_nbin, clustering_nbin), the diagonal filled.
    """
    # An empty array stops the program (C lines 621-626).
    if l.size == 0:
        log.spdlog_critical("{}: l array size = {}",
                            "C_gg_tomo_cpp",
                            l.size)
        raise SystemExit(1)

    # The Limber cube, and the multipoles below the non-Limber cutoff (C lines 627-628).
    result = C_gg_tomo_limber_cpp(l)
    idxs = np.flatnonzero(l < structs.limits.LMAX_NOLIMBER)
    if idxs.size > 0:
        # The non-Limber spectra at every integer below the cutoff (C lines 630-635).
        tolerance = 0.01

        Cl = basics.malloc2d(structs.redshift.clustering_nbin,
                      structs.limits.LMAX_NOLIMBER + 1)

        cosmo2D.C_cl_tomo(Cl, tolerance)

        # Each low multipole overwritten with the value at its truncated integer (C lines 637-641).
        # `cosmolike/cosmo2D_wrapper.cpp`, suspected bug 1: the index is not checked against 0; for l <= -1 the C reads
        # before the row, where Python's negative index reads from the row's end instead.
        for nz in range(structs.redshift.clustering_nbin):
            for i in range(int(idxs.size)):
                result[idxs[i], nz, nz] = Cl[nz, int(l[idxs[i]] + 1e-13)]

        # free((void*) Cl): nothing in Python (C line 643).
    return result


# ---------------------------------------------------------------------------
# Fourier-space C_l: galaxy x CMB lensing
# ---------------------------------------------------------------------------

def C_gk_tomo_limber_cpp(l: float, ni: int) -> float:
    """Galaxy x CMB-lensing Limber C_l at one multipole and lens bin (the scalar overload; not bound by any
    module): a direct C_gk_tomo_limber_nointerp call, which validates the bin.

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::C_gk_tomo_limber_cpp (3ab49b0)

    Parameters:
        l: the multipole.
        ni: the lens bin.
    Returns: C_l^gk of lens bin ni.
    """
    # The core's point function (C line 675).
    return cosmo2D.C_gk_tomo_limber_nointerp(l, ni)


def C_gk_tomo_limber_cpp_2(l: np.ndarray) -> np.ndarray:
    """Galaxy x CMB-lensing Limber C_l at every lens bin and many multipoles (the vector overload; not bound by
    any module): one batched call.

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::C_gk_tomo_limber_cpp (2) (3ab49b0)

    Parameters: l, the multipoles (need not be integers; an empty array stops the program).
    Returns: an array (nell, clustering_nbin).
    """
    # An empty array stops the program (C lines 696-701).
    if l.size == 0:
        log.spdlog_critical("{}: l array size = {}",
                            "C_gk_tomo_limber_cpp",
                            l.size)
        raise SystemExit(1)

    # One batched call, one column per lens bin (C lines 702-713).
    result = np.zeros((l.size, structs.redshift.clustering_nbin))
    nell = int(l.size)
    NSIZE = structs.redshift.clustering_nbin
    tmp = basics.malloc2d(NSIZE, nell)
    cosmo2D.C_gk_tomo_limber_nointerp_ells(l, nell, NSIZE, tmp)
    for nz in range(NSIZE):
        for i in range(nell):
            result[i, nz] = tmp[nz, i]
    # free(tmp): nothing in Python (C line 712).
    return result


# ---------------------------------------------------------------------------
# Fourier-space C_l: CMB lensing x shear
# ---------------------------------------------------------------------------

def C_ks_tomo_limber_cpp(l: float, ni: int) -> float:
    """CMB-lensing x shear Limber C_l at one multipole and source bin (the scalar overload; not bound by any
    module): the batch at one multipole, read at bin ni.

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::C_ks_tomo_limber_cpp (3ab49b0)

    Parameters:
        l: the multipole.
        ni: the source bin (outside [0, shear_nbin) stops the program).
    Returns: C_l^ks of source bin ni.
    """
    # An invalid bin stops the program (C lines 742-746).
    if ni < 0 or ni > structs.redshift.shear_nbin - 1:
        log.spdlog_critical("{}: invalid bin input ni = {}",
                            "C_ks_tomo_limber_cpp", ni)
        raise SystemExit(1)

    # The batch at the one multipole, read at bin ni (C lines 747-753).
    NSIZE = structs.redshift.shear_nbin
    tmp = basics.malloc2d(NSIZE, 1)
    ell = np.array([l])
    cosmo2D.C_ks_tomo_limber_nointerp_ells(ell, 1, NSIZE, tmp)
    res = tmp[ni, 0]
    # free(tmp): nothing in Python (C line 752).
    return res


def C_ks_tomo_limber_cpp_2(l: np.ndarray) -> np.ndarray:
    """CMB-lensing x shear Limber C_l at every source bin and many multipoles (the vector overload; not bound by
    any module): one batched call.

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::C_ks_tomo_limber_cpp (2) (3ab49b0)

    Parameters: l, the multipoles (need not be integers; an empty array stops the program).
    Returns: an array (nell, shear_nbin).
    """
    # An empty array stops the program (C lines 777-782).
    if not (l.size > 0):
        log.spdlog_critical("{}: l array size = {}",
                            "C_ks_tomo_limber_cpp",
                            l.size)
        raise SystemExit(1)

    # One batched call, one column per source bin (C lines 783-794).
    result = np.zeros((l.size, structs.redshift.shear_nbin))
    nell = int(l.size)
    NSIZE = structs.redshift.shear_nbin
    tmp = basics.malloc2d(NSIZE, nell)
    cosmo2D.C_ks_tomo_limber_nointerp_ells(l, nell, NSIZE, tmp)
    for nz in range(NSIZE):
        for i in range(nell):
            result[i, nz] = tmp[nz, i]
    # free(tmp): nothing in Python (C line 793).
    return result


# ---------------------------------------------------------------------------
# Fourier-space C_l: CMB lensing auto
# ---------------------------------------------------------------------------

def C_kk_limber_cpp(l: float) -> float:
    """CMB-lensing auto Limber C_l at one multipole (the scalar overload; not bound by any module):
    C_kk_limber_nointerp(l, init = 0).

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::C_kk_limber_cpp (3ab49b0)

    Parameters: l, the multipole.
    Returns: C_l^kk at l.
    """
    # The core's point function (C line 815).
    return cosmo2D.C_kk_limber_nointerp(l, 0)


def C_kk_limber_cpp_2(l: np.ndarray) -> np.ndarray:
    """CMB-lensing auto Limber C_l at many multipoles (the vector overload; not bound by any module): one init = 1
    call, then init = 0 calls.

    Translates: cosmolike/cosmo2D_wrapper.cpp#cosmolike_interface::C_kk_limber_cpp (2) (3ab49b0)

    Parameters: l, the multipoles (an empty array stops the program).
    Returns: an array of length nell.
    """
    # An empty array stops the program (C lines 837-842).
    if l.size == 0:
        log.spdlog_critical("{}: l array size = {}",
                            "C_kk_limber_cpp",
                            l.size)
        raise SystemExit(1)

    # The warm-up call with init = 1, then each multipole (C lines 843-849).
    result = np.zeros(l.size)
    cosmo2D.C_kk_limber_nointerp(l[0], 1)  # init static vars
    # OpenMP: parallel for over i (C line 845)
    for i in range(int(l.size)):
        result[i] = cosmo2D.C_kk_limber_nointerp(l[i], 0)
    return result
