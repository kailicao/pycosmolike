"""The Python-facing wrappers of the cluster halo model (halo_cluster.c), the cluster redshift distributions
(redshift_spline_cluster.c), and the cluster radial weights (radial_weights_cluster.c): each checks its input, warms
the cluster tables on the calling thread where they depend on the cosmology, and calls one C function, in a serial
loop over the arrays and every bin for the array overloads; the cluster counterpart of halo_wrapper.py.

Translates cosmolike/halo_wrapper_cluster.hpp and cosmolike/halo_wrapper_cluster.cpp (cocoa-cosmolike-core 3ab49b0),
namespace cosmolike_interface. The header holds only declarations and comments (kept below, as header lines).
Armadillo's columns are 1D NumPy arrays (`a(i)` is `a[i]`, `n_elem` is `.size`); `arma::Mat<double> result(n, m,
arma::fill::zeros)` is `np.zeros((n, m))` and an `arma::Cube` of the same constructor `np.zeros((n, m, p))`, indexed
`result(i, j, nl)` as `result[i, j, nl]`; CARMA's conversion at the pybind11 boundary is not part of these functions.
Overloads are numbered in the order of the .cpp, as the site numbers them: the scalar overload first
(`ncl_richness_cpp`), the array one second (`ncl_richness_cpp_2`). spdlog goes through `log.py`, by the C names
(`spdlog::critical` is `log.spdlog_critical`, its `{}` format kept).

Header comments (header lines 15-86):

  Cluster halo-model and radial-kernel bindings (halo_cluster.c, redshift_spline_cluster.c,
  radial_weights_cluster.c), implemented in halo_wrapper_cluster.cpp: the cluster analog of halo_wrapper.hpp.

  Those files compute the ingredients of every cluster statistic: the probability that a halo lands in a richness
  bin (the mass-observable relation), the number density, bias and one-halo spectrum of the clusters of a richness
  bin, the redshift selection of a cluster bin and the radial kernels built from it. This layer makes them callable
  from Python one number at a time (tests) or on whole arrays (notebooks).

  One Python call travels

    ci.ncl_richness(a)                    (Python; a = numpy array)
      -> m.def("ncl_richness", ...)       (project interface.cpp)
      -> ncl_richness_cpp(a)              (this layer: warms the tables
                                           on one thread, loops)
      -> ncl_richness(a, nl)              (halo_cluster.c: reads a
                                           cached table)

  Names: each function below is the C function's name plus _cpp, and its Python name is the C name itself:
  halo_cluster.c ncl_richness -> ncl_richness_cpp -> ci.ncl_richness.

  Overloads: the scalar overload takes the C function's arguments (one bin, one point) and returns one number; the
  array overload takes the continuous arguments as arrays and returns every bin at once, with the axes in the order
  of the C function's arguments:

    prob_richness_bin_given_m(lnM, z, nl) -> (nlnM, nz, richness_nbin)
    ncl_richness(a, nl), bcl_richness     -> (na, richness_nbin)
    pcm_1h_richness(k, a, nl)             -> (nk, na, richness_nbin)
    phi_cluster(z, ni)                    -> (nz, zdist_nbin)
    nz_cluster(z, ni, nl)                 -> (nz, zdist_nbin, richness_nbin)
    g_cluster, W_cluster, W_mag_cluster(a, ni, nl)
                                          -> (na, zdist_nbin, richness_nbin)

  Index names: nl = richness bin, ni = cluster redshift bin.

  Units: the C files work in cosmolike code units and this layer passes them through unconverted:

    lnM = natural log of the halo mass in M_sun/h (M200m)
    k   = wavenumber in (c/H0)^-1: k = k[h/Mpc] * coverH0, with
          coverH0 = c/H0 = 2997.92458 Mpc/h
    P   = power spectra in (c/H0)^3: P = P[(Mpc/h)^3] / coverH0^3
    n   = comoving cluster number density in (c/H0)^-3
    a   = scale factor, z = redshift

  Dimensionless: prob_richness_bin_given_m, bcl_richness, phi_cluster, g_cluster; nz_cluster is per unit z,
  W_cluster per unit comoving distance (c/H0).

  Warm-up and threading: the cluster tables are filled lazily and a refill is not thread-safe, so every wrapper of a
  cosmology-dependent function calls cluster_warmup() (halo_cluster.h) on the calling thread and then loops serially
  over its inputs. phi_cluster and prob_richness_bin_given_m need no cosmology and skip the warm-up (the
  selection-kernel table is built by the first, serial, read).

Source comments (C lines 43-68):

  Pybind wrappers of the cluster halo model (halo_cluster.c), the cluster redshift distributions
  (redshift_spline_cluster.c) and the cluster radial kernels (radial_weights_cluster.c). The header
  (halo_wrapper_cluster.hpp) documents the call chain, the units and the warm-up once; each function below says
  which C function it calls and what comes back.

  Conventions shared by every wrapper here:

    scalar overload = the C function's arguments (one point, one bin),
                      one C call, one number back
    array overload  = the continuous arguments as arrays; the same C
                      call in a serial loop over the arrays and over
                      every bin, returned as arma::Mat or arma::Cube
                      with the axes in the C argument order
    bad input       = spdlog::critical + exit(1), the same way the C
                      code itself fails (it validates the bins; the
                      array overloads validate what would otherwise
                      take log(0) or size an array with zero bins)

  carma converts at the pybind11 boundary: a numpy array handed to an arma::Col<double> parameter arrives as an
  armadillo column (a copy), and a returned arma::Mat / arma::Cube reaches Python as a numpy array of the same
  shape, (rows, cols) or (rows, cols, slices).
"""

import numpy as np

from pycosmolike.legacy import log
from pycosmolike.legacy.cosmolike import (cosmo3D, halo_cluster, radial_weights_cluster, redshift_spline_cluster,
                                          structs_cluster)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# INPUT CHECKS (PRIVATE)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Abort unless the richness bins are set.
#
# The array overloads size their output with cluster.richness_nbin
# before any C function (and its own bin check) runs.
# (C lines 80-99)
# ---------------------------------------------------------------------------
def check_richness_bins(fname: str) -> None:
    """Stop the program unless cluster.richness_nbin > 0.

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::check_richness_bins (3ab49b0)

    Parameters:
      fname - name of the calling wrapper, for the message

    Returns:
      nothing; no richness bins abort (spdlog::critical + exit)
    """
    # The richness bins (C lines 94-98).
    if not (structs_cluster.cluster.richness_nbin > 0):
        log.spdlog_critical("{}: richness bins not set (call "
                            "init_cluster_richness_bins first)", fname)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Abort unless the cluster redshift bins (the selection kernels
# <phi_i|z>) are set.
# (C lines 104-121)
# ---------------------------------------------------------------------------
def check_cluster_redshift_bins(fname: str) -> None:
    """Stop the program unless cluster.zdist_nbin > 0 and cluster.zdist_table is set.

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::check_cluster_redshift_bins (3ab49b0)

    Parameters:
      fname - name of the calling wrapper, for the message

    Returns:
      nothing; no cluster bins abort (spdlog::critical + exit)
    """
    # The cluster selection kernels (C lines 116-120).
    if not (structs_cluster.cluster.zdist_nbin > 0) or None is structs_cluster.cluster.zdist_table:
        log.spdlog_critical("{}: cluster selection kernels not set (call "
                            "set_cluster_zdist first)", fname)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Abort unless the input array is non-empty.
# (C lines 126-147)
# ---------------------------------------------------------------------------
def check_not_empty(fname: str, name: str, x: np.ndarray) -> None:
    """Stop the program on an empty input array.

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::check_not_empty (3ab49b0)

    Parameters:
      fname - name of the calling wrapper, for the message
      name  - name of the argument, for the message
      x     - the array

    Returns:
      nothing; an empty array aborts (spdlog::critical + exit)
    """
    # An empty array (C lines 143-146).
    if 0 == x.size:
        log.spdlog_critical("{}: {} array size = 0", fname, name)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Abort unless k is a positive wavenumber (the one-halo table is read
# at ln k).
# (C lines 152-169)
# ---------------------------------------------------------------------------
def check_wavenumber(fname: str, k: float) -> None:
    """Stop the program unless k > 0 (a NaN fails too).

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::check_wavenumber (3ab49b0)

    Parameters:
      fname - name of the calling wrapper, for the message
      k     - wavenumber in (c/H0)^-1

    Returns:
      nothing; k <= 0 (or NaN) aborts (spdlog::critical + exit)
    """
    # k > 0, written so that a NaN fails (C lines 165-168).
    if not (k > 0):
        log.spdlog_critical("{}: k = {} not positive", fname, k)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Abort unless a is a scale factor strictly inside (0, 1).
#
# The radial kernels are defined there: W_cluster and W_mag_cluster
# abort on anything else, and H(a)/H0 and chi(a) are table reads at
# z = 1/a - 1.
# (C lines 174-194)
# ---------------------------------------------------------------------------
def check_scale_factor(fname: str, a: float) -> None:
    """Stop the program unless 0 < a < 1 (a NaN fails too).

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::check_scale_factor (3ab49b0)

    Parameters:
      fname - name of the calling wrapper, for the message
      a     - scale factor

    Returns:
      nothing; a outside (0, 1) (or NaN) aborts (spdlog::critical + exit)
    """
    # 0 < a < 1, written so that a NaN fails (C lines 190-193).
    if not (a > 0 and a < 1):
        log.spdlog_critical("{}: a = {} outside (0, 1)", fname, a)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# MASS-OBSERVABLE RELATION
#
# A cluster is a halo of mass M (M200m) whose observed richness lambda
# scatters around a mean set by M and z, the lognormal relation of eqs
# (18)-(19) of arXiv 2503.13631:
#
#   <ln lambda|M, z> = mor[0] + mor[1] ln(M/M_piv)
#                      + mor[3] ln((1 + z)/(1 + z_piv))
#   sigma^2          = mor[2]^2 + (e^<ln lambda> - 1)/e^(2 <ln lambda>)
#
# with cluster.mor = {ln lambda_0, A_lambda, sigma_int, B_lambda}
# (set_nuisance_cluster_mor) and the pivots cluster.mor_pivot_mass,
# cluster.mor_pivot_1pz. The probability that the halo lands in the
# richness bin [lambda_min, lambda_max) is a difference of two error
# functions.
# (C lines 196-216; header lines 88-94)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Probability that a halo of mass M at redshift z has observed richness
# in bin nl.
#
# Calls halo_cluster.c prob_richness_bin_given_m: a closed form, no
# table and no cosmology (so no warm-up).
# (C lines 218-241; header lines 96-102: probability that a halo of mass
# M at redshift z has observed richness in bin nl (closed-form erf
# difference))
# ---------------------------------------------------------------------------
def prob_richness_bin_given_m_cpp(lnM: float, z: float, nl: int) -> float:
    """Probability P(nl|M, z) that a halo of mass M at redshift z has observed richness in bin nl.

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::prob_richness_bin_given_m_cpp (3ab49b0)

    Parameters:
      lnM - natural log of the halo mass in M_sun/h
      z   - redshift
      nl  - richness bin (the C function aborts outside [0, richness_nbin))

    Returns:
      P(nl|M, z), in [0, 1]
    """
    # The C call (C line 240).
    return halo_cluster.prob_richness_bin_given_m(lnM, z, nl)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# P(nl|M, z) of every richness bin on a grid of masses and redshifts:
# the scalar overload in a serial loop.
# (C lines 246-280; header lines 104-107)
# ---------------------------------------------------------------------------
def prob_richness_bin_given_m_cpp_2(lnM: np.ndarray, z: np.ndarray) -> np.ndarray:
    """P(nl|M, z) of every richness bin on a grid of masses and redshifts (a serial loop).

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::prob_richness_bin_given_m_cpp (2) (3ab49b0)

    Parameters:
      lnM - natural logs of the halo masses in M_sun/h; an empty array aborts (spdlog::critical + exit)
      z   - redshifts; an empty array aborts

    Returns:
      arma::Cube (nlnM, nz, richness_nbin), a 3D array: entry (i, j, nl) = P(nl|M_i, z_j); the sum over nl is the
      probability of any bin
    """
    # The checks (C lines 264-266).
    check_richness_bins("prob_richness_bin_given_m_cpp")
    check_not_empty("prob_richness_bin_given_m_cpp", "lnM", lnM)
    check_not_empty("prob_richness_bin_given_m_cpp", "z", z)

    # The serial loop over bins, z, and lnM (C lines 268-279).
    result = np.zeros((lnM.size,
                       z.size,
                       structs_cluster.cluster.richness_nbin))
    for nl in range(structs_cluster.cluster.richness_nbin):
        for j in range(z.size):
            for i in range(lnM.size):
                result[i, j, nl] = halo_cluster.prob_richness_bin_given_m(lnM[i], z[j], nl)
    return result


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# HALO-MODEL TABLES OF A RICHNESS BIN
#
# Weighting the halo mass function dn/dlnM (Tinker et al. 2010, M200m)
# with P(nl|M, z) gives the three quantities every cluster statistic is
# built from (eqs 16, 21, 22 of arXiv 2503.13631):
#
#   n_nl(a)      = int dlnM dn/dlnM P(nl|M)               (number density)
#   b_nl(a)      = int dlnM dn/dlnM P(nl|M) b_h / n_nl    (linear bias)
#   P1h_nl(k, a) = int dlnM dn/dlnM P(nl|M) (M/rho_m) u_NFW(k|M) / n_nl
#                                            (one-halo cluster-matter)
#
# over [cluster.m[RANGE_MIN], cluster.m[RANGE_MAX]]. halo_cluster.c
# tabulates them on an a grid that covers the support of every cluster
# redshift bin and returns 0 outside it; the tables refill when the
# cosmology, the precision settings (Ntable), the cluster model, the
# selection kernels, the mass-observable relation or, under
# CLUSTER_SELECTION_Y1, the selection-bias parameters change.
# (C lines 282-304; header lines 109-115: HALO-MODEL TABLES OF A
# RICHNESS BIN (cached tables in a))
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Comoving number density of the clusters of richness bin nl.
#
# Calls halo_cluster.c ncl_richness (cached table in a, spline in a)
# after cluster_warmup on the calling thread.
# (C lines 306-328; header lines 117-118)
# ---------------------------------------------------------------------------
def ncl_richness_cpp(a: float, nl: int) -> float:
    """Comoving number density n_nl(a) of the clusters of richness bin nl, after the warm-up.

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::ncl_richness_cpp (3ab49b0)

    Parameters:
      a  - scale factor
      nl - richness bin (the C function aborts outside [0, richness_nbin))

    Returns:
      n_nl(a) in (c/H0)^-3 (multiply by coverH0^-3 for (h/Mpc)^3); 0 outside the a grid of the cluster bins
    """
    # The warm-up, then the C call (C lines 326-327).
    halo_cluster.cluster_warmup()
    return halo_cluster.ncl_richness(a, nl)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# n_nl(a) of every richness bin at many scale factors: one warm-up,
# then halo_cluster.c ncl_richness in a serial loop.
# (C lines 333-359; header line 120)
# ---------------------------------------------------------------------------
def ncl_richness_cpp_2(a: np.ndarray) -> np.ndarray:
    """n_nl(a) of every richness bin at many scale factors (one warm-up, then a serial loop).

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::ncl_richness_cpp (2) (3ab49b0)

    Parameters:
      a - scale factors; an empty array aborts (spdlog::critical + exit)

    Returns:
      arma::Mat (na, richness_nbin), a 2D array: rows = scale factor, columns = richness bin, in (c/H0)^-3; 0
      outside the a grid of the cluster bins
    """
    # The checks and the warm-up (C lines 348-350).
    check_richness_bins("ncl_richness_cpp")
    check_not_empty("ncl_richness_cpp", "a", a)
    halo_cluster.cluster_warmup()

    # The serial loop over bins and a (C lines 352-358).
    result = np.zeros((a.size, structs_cluster.cluster.richness_nbin))
    for nl in range(structs_cluster.cluster.richness_nbin):
        for i in range(a.size):
            result[i, nl] = halo_cluster.ncl_richness(a[i], nl)
    return result


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Richness-weighted linear bias of the clusters of richness bin nl
# (with the Y1 mass-dependent selection bias inside the integral when
# cluster.selection_model = CLUSTER_SELECTION_Y1).
#
# Calls halo_cluster.c bcl_richness (cached table in a, spline in a)
# after cluster_warmup on the calling thread.
# (C lines 366-389; header lines 124-125)
# ---------------------------------------------------------------------------
def bcl_richness_cpp(a: float, nl: int) -> float:
    """Richness-weighted linear bias b_nl(a) of the clusters of richness bin nl, after the warm-up.

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::bcl_richness_cpp (3ab49b0)

    Parameters:
      a  - scale factor
      nl - richness bin (the C function aborts outside [0, richness_nbin))

    Returns:
      b_nl(a), dimensionless; 0 outside the a grid of the cluster bins
    """
    # The warm-up, then the C call (C lines 387-388).
    halo_cluster.cluster_warmup()
    return halo_cluster.bcl_richness(a, nl)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# b_nl(a) of every richness bin at many scale factors: one warm-up,
# then halo_cluster.c bcl_richness in a serial loop.
# (C lines 394-420; header line 127)
# ---------------------------------------------------------------------------
def bcl_richness_cpp_2(a: np.ndarray) -> np.ndarray:
    """b_nl(a) of every richness bin at many scale factors (one warm-up, then a serial loop).

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::bcl_richness_cpp (2) (3ab49b0)

    Parameters:
      a - scale factors; an empty array aborts (spdlog::critical + exit)

    Returns:
      arma::Mat (na, richness_nbin), a 2D array: rows = scale factor, columns = richness bin; 0 outside the a grid
      of the cluster bins
    """
    # The checks and the warm-up (C lines 409-411).
    check_richness_bins("bcl_richness_cpp")
    check_not_empty("bcl_richness_cpp", "a", a)
    halo_cluster.cluster_warmup()

    # The serial loop over bins and a (C lines 413-419).
    result = np.zeros((a.size, structs_cluster.cluster.richness_nbin))
    for nl in range(structs_cluster.cluster.richness_nbin):
        for i in range(a.size):
            result[i, nl] = halo_cluster.bcl_richness(a[i], nl)
    return result


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# One-halo cluster-matter power spectrum of richness bin nl: the NFW
# profile of the clusters' own halos, the small-scale part of cluster
# lensing (no bias, no magnification).
#
# Calls halo_cluster.c pcm_1h_richness (cached table in (a, ln k):
# spline in ln k, linear in a, flat below the lowest tabulated k and a
# power law above the highest) after cluster_warmup on the calling
# thread. cluster_warmup builds this table only when cluster lensing is
# on (cluster.probe[CLUSTER_PROBE_CS]); otherwise the first read builds
# it, here, on the calling thread.
# (C lines 427-456; header lines 131-132)
# ---------------------------------------------------------------------------
def pcm_1h_richness_cpp(k: float, a: float, nl: int) -> float:
    """One-halo cluster-matter power spectrum P1h_nl(k, a) of richness bin nl, after the warm-up.

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::pcm_1h_richness_cpp (3ab49b0)

    Parameters:
      k  - wavenumber in (c/H0)^-1
      a  - scale factor
      nl - richness bin (the C function aborts outside [0, richness_nbin))

    Returns:
      P1h_nl(k, a) in (c/H0)^3; 0 outside the a grid of the cluster bins
    """
    # The warm-up, then the C call (C lines 454-455).
    halo_cluster.cluster_warmup()
    return halo_cluster.pcm_1h_richness(k, a, nl)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# P1h_nl(k, a) of every richness bin on a grid of wavenumbers and scale
# factors: one warm-up, then halo_cluster.c pcm_1h_richness in a serial
# loop.
# (C lines 461-501; header lines 134-137)
# ---------------------------------------------------------------------------
def pcm_1h_richness_cpp_2(k: np.ndarray, a: np.ndarray) -> np.ndarray:
    """P1h_nl(k, a) of every richness bin on a grid of k and a (one warm-up, then a serial loop).

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::pcm_1h_richness_cpp (2) (3ab49b0)

    Parameters:
      k - wavenumbers in (c/H0)^-1; an empty array or any k(i) <= 0 aborts (spdlog::critical + exit)
      a - scale factors; an empty array aborts

    Returns:
      arma::Cube (nk, na, richness_nbin), a 3D array: entry (i, j, nl) = P1h_nl(k_i, a_j) in (c/H0)^3; 0 outside
      the a grid of the cluster bins
    """
    # The checks, each k(i) included, and the warm-up (C lines 481-487).
    check_richness_bins("pcm_1h_richness_cpp")
    check_not_empty("pcm_1h_richness_cpp", "k", k)
    check_not_empty("pcm_1h_richness_cpp", "a", a)
    for i in range(k.size):
        check_wavenumber("pcm_1h_richness_cpp", k[i])
    halo_cluster.cluster_warmup()

    # The serial loop over bins, a, and k (C lines 489-500).
    result = np.zeros((k.size,
                       a.size,
                       structs_cluster.cluster.richness_nbin))
    for nl in range(structs_cluster.cluster.richness_nbin):
        for j in range(a.size):
            for i in range(k.size):
                result[i, j, nl] = halo_cluster.pcm_1h_richness(k[i], a[j], nl)
    return result


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# REDSHIFT SELECTION AND RADIAL KERNELS OF A CLUSTER BIN
#
# A cluster redshift bin is a bin in the photometric redshift z_lambda.
# Its selection kernel <phi_ni|z> is the probability that a cluster at
# true redshift z lands in the bin (a table from Python,
# set_cluster_zdist). The normalized true-redshift distribution follows
# as
#
#   n(z) = dV/dz <phi_ni|z> [n_nl(z)] / norm
#
# (the n_nl factor only for cluster.kernel_mode =
# CLUSTER_KERNEL_ABUNDANCE; the volume kernel is the same for every
# richness bin), and from it the radial kernels of the Limber
# integrals:
#
#   W_cluster(a)     = n(z(a)) H(a)/H0          (density, per unit chi)
#   g_cluster(a)     = int_{z(a)}^{zmax} dz' n(z') [1 - chi(a)/chi(z')]
#   W_mag_cluster(a) = 1.5 Omega_m f_K(chi(a))/a g_cluster(a)
#
# W_mag_cluster enters the spectra times the coefficient
# cluster.magnification (C_c = -2).
# (C lines 503-529; header lines 139-145)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Selection kernel <phi_ni|z> of cluster bin ni at true redshift z.
#
# Calls redshift_spline_cluster.c phi_cluster: the piecewise-linear
# interpolant of the Python table inside the bin's support, read from a
# fine z grid that the first call builds (on the calling thread). No
# cosmology enters, so no warm-up.
# (C lines 531-553; header lines 147-148)
# ---------------------------------------------------------------------------
def phi_cluster_cpp(z: float, ni: int) -> float:
    """Selection kernel <phi_ni|z> of cluster bin ni at true redshift z (no warm-up).

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::phi_cluster_cpp (3ab49b0)

    Parameters:
      z  - true redshift
      ni - cluster redshift bin (the C function aborts outside [0, zdist_nbin))

    Returns:
      <phi_ni|z>, a probability; 0 outside the bin's support
    """
    # The C call (C line 552).
    return redshift_spline_cluster.phi_cluster(z, ni)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# <phi_ni|z> of every cluster bin at many redshifts:
# redshift_spline_cluster.c phi_cluster in a serial loop.
# (C lines 558-583; header line 150)
# ---------------------------------------------------------------------------
def phi_cluster_cpp_2(z: np.ndarray) -> np.ndarray:
    """<phi_ni|z> of every cluster bin at many redshifts (a serial loop, no warm-up).

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::phi_cluster_cpp (2) (3ab49b0)

    Parameters:
      z - true redshifts; an empty array aborts (spdlog::critical + exit)

    Returns:
      arma::Mat (nz, zdist_nbin), a 2D array: rows = redshift, columns = cluster redshift bin; 0 outside each bin's
      support
    """
    # The checks (C lines 573-574).
    check_cluster_redshift_bins("phi_cluster_cpp")
    check_not_empty("phi_cluster_cpp", "z", z)

    # The serial loop over bins and z (C lines 576-582).
    result = np.zeros((z.size, structs_cluster.cluster.zdist_nbin))
    for ni in range(structs_cluster.cluster.zdist_nbin):
        for i in range(z.size):
            result[i, ni] = redshift_spline_cluster.phi_cluster(z[i], ni)
    return result


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Normalized true-redshift distribution of the clusters of redshift bin
# ni (and richness bin nl for the abundance-weighted kernel).
#
# Calls redshift_spline_cluster.c nz_cluster (cached table on the fine
# z grid of the selection kernel; cosmology dependent through dV/dz)
# after cluster_warmup on the calling thread.
# (C lines 590-617; header lines 154-156)
# ---------------------------------------------------------------------------
def nz_cluster_cpp(z: float, ni: int, nl: int) -> float:
    """Normalized true-redshift distribution n(z) of cluster bin ni (richness bin nl), after the warm-up.

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::nz_cluster_cpp (3ab49b0)

    Parameters:
      z  - true redshift
      ni - cluster redshift bin (the C function aborts outside [0, zdist_nbin))
      nl - richness bin (validated by the C function; unused by the volume kernel)

    Returns:
      n(z) per unit z (integrates to 1 over z); 0 outside the bin's support
    """
    # The warm-up, then the C call (C lines 615-616).
    halo_cluster.cluster_warmup()
    return redshift_spline_cluster.nz_cluster(z, ni, nl)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# n(z) of every cluster bin and richness bin at many redshifts: one
# warm-up, then redshift_spline_cluster.c nz_cluster in a serial loop.
# (C lines 622-655; header line 158)
# ---------------------------------------------------------------------------
def nz_cluster_cpp_2(z: np.ndarray) -> np.ndarray:
    """n(z) of every cluster bin and richness bin at many redshifts (one warm-up, then a serial loop).

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::nz_cluster_cpp (2) (3ab49b0)

    Parameters:
      z - true redshifts; an empty array aborts (spdlog::critical + exit)

    Returns:
      arma::Cube (nz, zdist_nbin, richness_nbin), a 3D array: entry (i, ni, nl) = n(z_i) of cluster bin ni and
      richness bin nl (the same for every nl with the volume kernel); 0 outside each bin's support
    """
    # The checks and the warm-up (C lines 638-641).
    check_cluster_redshift_bins("nz_cluster_cpp")
    check_richness_bins("nz_cluster_cpp")
    check_not_empty("nz_cluster_cpp", "z", z)
    halo_cluster.cluster_warmup()

    # The serial loop over richness bins, cluster bins, and z (C lines 643-654).
    result = np.zeros((z.size,
                       structs_cluster.cluster.zdist_nbin,
                       structs_cluster.cluster.richness_nbin))
    for nl in range(structs_cluster.cluster.richness_nbin):
        for ni in range(structs_cluster.cluster.zdist_nbin):
            for i in range(z.size):
                result[i, ni, nl] = redshift_spline_cluster.nz_cluster(z[i], ni, nl)
    return result


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Lensing efficiency of the clusters of redshift bin ni (the g_lens
# convention): the kernel of cluster magnification.
#
# Calls redshift_spline_cluster.c g_cluster (cached table on a uniform
# a grid, read linearly) after cluster_warmup on the calling thread.
# (C lines 662-688; header lines 162-163)
# ---------------------------------------------------------------------------
def g_cluster_cpp(a: float, ni: int, nl: int) -> float:
    """Lensing efficiency g(a) of cluster bin ni (richness bin nl), after the warm-up.

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::g_cluster_cpp (3ab49b0)

    Parameters:
      a  - scale factor, 0 < a <= 1 (the C function aborts otherwise)
      ni - cluster redshift bin (the C function aborts outside [0, zdist_nbin))
      nl - richness bin (validated by the C function; unused by the volume kernel)

    Returns:
      g(a), dimensionless: nonzero over the whole foreground of the bin, 0 behind the far edge of its support
    """
    # The warm-up, then the C call (C lines 686-687).
    halo_cluster.cluster_warmup()
    return redshift_spline_cluster.g_cluster(a, ni, nl)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# g(a) of every cluster bin and richness bin at many scale factors: one
# warm-up, then redshift_spline_cluster.c g_cluster in a serial loop.
# (C lines 693-726; header line 165)
# ---------------------------------------------------------------------------
def g_cluster_cpp_2(a: np.ndarray) -> np.ndarray:
    """g(a) of every cluster bin and richness bin at many scale factors (one warm-up, then a serial loop).

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::g_cluster_cpp (2) (3ab49b0)

    Parameters:
      a - scale factors, 0 < a <= 1 (the C function aborts otherwise); an empty array aborts
          (spdlog::critical + exit)

    Returns:
      arma::Cube (na, zdist_nbin, richness_nbin), a 3D array: entry (i, ni, nl) = g(a_i) of cluster bin ni and
      richness bin nl
    """
    # The checks and the warm-up (C lines 709-712).
    check_cluster_redshift_bins("g_cluster_cpp")
    check_richness_bins("g_cluster_cpp")
    check_not_empty("g_cluster_cpp", "a", a)
    halo_cluster.cluster_warmup()

    # The serial loop over richness bins, cluster bins, and a (C lines 714-725).
    result = np.zeros((a.size,
                       structs_cluster.cluster.zdist_nbin,
                       structs_cluster.cluster.richness_nbin))
    for nl in range(structs_cluster.cluster.richness_nbin):
        for ni in range(structs_cluster.cluster.zdist_nbin):
            for i in range(a.size):
                result[i, ni, nl] = redshift_spline_cluster.g_cluster(a[i], ni, nl)
    return result


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Radial density kernel of the clusters of redshift bin ni,
# W_cluster(a) = n(z(a)) H(a)/H0 (it integrates to 1 over chi).
#
# Calls radial_weights_cluster.c W_cluster with H(a)/H0 = hoverh0(a)
# (the C signature takes it from the caller, whose Limber nodes hold
# it) after cluster_warmup on the calling thread.
# (C lines 733-760; header lines 169-170)
# ---------------------------------------------------------------------------
def W_cluster_cpp(a: float, ni: int, nl: int) -> float:
    """Radial density kernel W_cluster(a) of cluster bin ni (richness bin nl), after the warm-up.

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::W_cluster_cpp (3ab49b0)

    Parameters:
      a  - scale factor, 0 < a < 1 (the C function aborts otherwise)
      ni - cluster redshift bin (the C function aborts outside [0, zdist_nbin))
      nl - richness bin (validated by the C function; unused by the volume kernel)

    Returns:
      W_cluster(a) per unit comoving distance (chi in c/H0); 0 outside the bin's support
    """
    # The warm-up, then the C call with H(a)/H0 (C lines 758-759).
    halo_cluster.cluster_warmup()
    return radial_weights_cluster.W_cluster(a, ni, nl, cosmo3D.hoverh0(a))


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# W_cluster(a) of every cluster bin and richness bin at many scale
# factors: one warm-up, then radial_weights_cluster.c W_cluster in a
# serial loop, with H(a)/H0 = hoverh0(a) computed once per a.
# (C lines 765-803; header line 172)
# ---------------------------------------------------------------------------
def W_cluster_cpp_2(a: np.ndarray) -> np.ndarray:
    """W_cluster(a) of every cluster bin and richness bin at many scale factors (one warm-up, then a serial loop).

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::W_cluster_cpp (2) (3ab49b0)

    Parameters:
      a - scale factors, each inside (0, 1); an empty array or an entry outside (0, 1) aborts
          (spdlog::critical + exit)

    Returns:
      arma::Cube (na, zdist_nbin, richness_nbin), a 3D array: entry (i, ni, nl) = W_cluster(a_i) of cluster bin ni
      and richness bin nl
    """
    # The checks, each a(i) included, and the warm-up (C lines 782-788).
    check_cluster_redshift_bins("W_cluster_cpp")
    check_richness_bins("W_cluster_cpp")
    check_not_empty("W_cluster_cpp", "a", a)
    for i in range(a.size):
        check_scale_factor("W_cluster_cpp", a[i])
    halo_cluster.cluster_warmup()

    # The serial loop over a (H(a)/H0 once per a), richness bins, and cluster bins (C lines 790-802).
    result = np.zeros((a.size,
                       structs_cluster.cluster.zdist_nbin,
                       structs_cluster.cluster.richness_nbin))
    for i in range(a.size):
        hoverh0_a = cosmo3D.hoverh0(a[i])
        for nl in range(structs_cluster.cluster.richness_nbin):
            for ni in range(structs_cluster.cluster.zdist_nbin):
                result[i, ni, nl] = radial_weights_cluster.W_cluster(a[i], ni, nl, hoverh0_a)
    return result


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Magnification kernel of the clusters of redshift bin ni,
# W_mag_cluster(a) = 1.5 Omega_m f_K(chi(a))/a g_cluster(a), without
# the coefficient cluster.magnification the spectra multiply it by.
#
# Calls radial_weights_cluster.c W_mag_cluster with fK = f_K(chi(a))
# (the C signature takes it from the caller, whose Limber nodes hold
# it) after cluster_warmup on the calling thread.
# (C lines 810-837; header lines 176-178)
# ---------------------------------------------------------------------------
def W_mag_cluster_cpp(a: float, ni: int, nl: int) -> float:
    """Magnification kernel W_mag_cluster(a) of cluster bin ni (richness bin nl), after the warm-up.

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::W_mag_cluster_cpp (3ab49b0)

    Parameters:
      a  - scale factor, 0 < a < 1 (the C function aborts otherwise)
      ni - cluster redshift bin (the C function aborts outside [0, zdist_nbin))
      nl - richness bin (validated by the C function; unused by the volume kernel)

    Returns:
      W_mag_cluster(a): nonzero over the whole foreground of the bin
    """
    # The warm-up, then the C call with f_K(chi(a)) (C lines 835-836).
    halo_cluster.cluster_warmup()
    return radial_weights_cluster.W_mag_cluster(a, cosmo3D.f_K(cosmo3D.chi(a)), ni, nl)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# W_mag_cluster(a) of every cluster bin and richness bin at many scale
# factors: one warm-up, then radial_weights_cluster.c W_mag_cluster in
# a serial loop, with fK = f_K(chi(a)) computed once per a.
# (C lines 842-880; header line 180)
# ---------------------------------------------------------------------------
def W_mag_cluster_cpp_2(a: np.ndarray) -> np.ndarray:
    """W_mag_cluster(a) of every cluster bin and richness bin at many scale factors (one warm-up, then a loop).

    Translates: cosmolike/halo_wrapper_cluster.cpp#cosmolike_interface::W_mag_cluster_cpp (2) (3ab49b0)

    Parameters:
      a - scale factors, each inside (0, 1); an empty array or an entry outside (0, 1) aborts
          (spdlog::critical + exit)

    Returns:
      arma::Cube (na, zdist_nbin, richness_nbin), a 3D array: entry (i, ni, nl) = W_mag_cluster(a_i) of cluster
      bin ni and richness bin nl
    """
    # The checks, each a(i) included, and the warm-up (C lines 859-865).
    check_cluster_redshift_bins("W_mag_cluster_cpp")
    check_richness_bins("W_mag_cluster_cpp")
    check_not_empty("W_mag_cluster_cpp", "a", a)
    for i in range(a.size):
        check_scale_factor("W_mag_cluster_cpp", a[i])
    halo_cluster.cluster_warmup()

    # The serial loop over a (f_K(chi(a)) once per a), richness bins, and cluster bins (C lines 867-879).
    result = np.zeros((a.size,
                       structs_cluster.cluster.zdist_nbin,
                       structs_cluster.cluster.richness_nbin))
    for i in range(a.size):
        fK = cosmo3D.f_K(cosmo3D.chi(a[i]))
        for nl in range(structs_cluster.cluster.richness_nbin):
            for ni in range(structs_cluster.cluster.zdist_nbin):
                result[i, ni, nl] = radial_weights_cluster.W_mag_cluster(a[i], fK, ni, nl)
    return result
