"""The notebook (Armadillo) layer of the matrix assemblers: three entry points that check their inputs, copy them
into the row layout of assembly_cov.c, call it, and copy the result back.

Translates cosmolike/covariances/covariance_wrapper_cov.cpp and its header covariance_wrapper_cov.hpp
(cocoa-cosmolike-core, 3ab49b0), namespace cosmolike_interface. The header only declares functions: the component
wrappers (defined, and translated, in components_wrapper_cov.py), the three matrices below, and
bind_covariance_wrappers (python_components_cov.py); its shared conventions (header lines 9-32) are quoted below.
Armadillo's cubes, matrices, and columns are NumPy arrays of the same shape and indices (`spectra(ell, A, B)` is
`spectra[ell, A, B]`; the size constructors zero-fill, as `np.zeros`; `arma::Mat<int>` is an int32 array); an empty
Armadillo object is an array of size 0. `memptr()` of a matrix is its column-major storage, a flat view. spdlog's
`critical` is `log.spdlog_critical`, and `exit(1)` is `raise SystemExit(1)`.
"""

import math

import numpy as np

from pycosmolike.legacy import log
from pycosmolike.legacy.cosmolike import basics
from pycosmolike.legacy.cosmolike.covariances import assembly_cov, gaussian_cov


# ---------------------------------------------------------------------------
# Armadillo notebook wrappers of the covariance components and matrices.
#
# The notebook bindings, python_components_cov.cpp and
# generic_interface_cov.cpp, copy each NumPy argument with
# notebook_input_cov: C-order, Fortran-order and sliced arrays are all
# accepted, and the caller's array is never modified. The wrappers in
# components_wrapper_cov.cpp and covariance_wrapper_cov.cpp check shapes
# and physical domains, copy into row-major C workspaces and call the
# shared covariance C routines, which own every integral, SIMD loop and
# OpenMP team. Results return as owning Armadillo objects that CARMA
# exports to NumPy; a dict or tuple groups several named results.
# The production interface (production_interface_cov.cpp,
# components_interface_cov.cpp, matrix_interface_cov.cpp) calls the same
# C routines on borrowed contiguous NumPy arrays instead.
#
# Axes are listed [first,second,...] in Armadillo index order, which is
# also the NumPy shape. Core units: distances and f_K in c/H0, wavenumbers
# in (c/H0)^-1, matter power in (c/H0)^3, angles in radians, solid angles
# in sr. White-noise powers are in steradians: 1/n for galaxy counts and
# sigma_e^2/n for shear, with n per steradian and sigma_e per ellipticity
# component. A steradian is dimensionless, so this noise adds directly to
# the dimensionless C_ell; n per arcmin^2 would be a unit error.
# (Header lines 9-32.)
# Question (see the page, question 1): sigma_e here must be the per-component value, as gaussian_cov.c requires.
# ---------------------------------------------------------------------------


def _is_finite(x: np.ndarray) -> bool:
    """Armadillo's `.is_finite()`: true when every element is finite (an empty object is finite).

    Not a translation of a C++ function: Armadillo's member, written once for its uses below.
    """
    return bool(np.all(np.isfinite(x)))


# ---------------------------------------------------------------------------
# Assemble Cov(AB,CD) from the Wick pairings AC*BD and AD*BC.
#
# spectra(ell,A,B) includes all internal field crosses, even those absent
# from the observable list. Each observable specifies the fields measured
# together. A bin operator converts its harmonic spectrum into the chosen
# angular statistic or Fourier bandpower. For observables r=AB and s=CD
# in bins i and j, the shared C assembler gaussian_matrix_cov computes
#
#   Cov[(r,i),(s,j)] = sum_ell K_i(ell) G_AB,CD(ell) K_j(ell),
#   G_AB,CD(ell)     = [(C_AC+N_AC)(C_BD+N_BD) + (C_AD+N_AD)(C_BC+N_BC)]
#                      / [(2 ell+1) fsky],   fsky = area_sr/(4 pi).
#
# N_AC equals noise(A) only when A and C are the same catalog: different
# catalogs have independent white noise. K_i is the bin-i row of the
# observable's probe operator; Fourier bands have a single probe row.
# Real-space spectra must use the convention of the spin operators: each
# source leg of a core C_ell carries sqrt((ell-1)(ell+2)/(ell(ell+1))),
# as observed_spectra applies in Python. Fourier bands average the core
# C_ell directly, and white noise never takes this factor.
#
# Real-space noise has an infinite multipole tail: integrate the signal
# and mixed terms, then add the exact pure-noise pair-count expression.
# Fourier bands instead keep all noise terms in their finite harmonic sum.
# With b_spectra, xi+/xi- blocks also add the BB Wick term (signal and
# mixed noise), with sign +1 for equal and -1 for different xi estimators:
# xi+ measures EE+BB and xi- measures EE-BB.
#
# The result is an arma::Mat [nobs*nbin,nobs*nbin], bin varying fastest
# inside each observable; C writes both triangles from one number. The
# estimators are dimensionless, and so is their covariance. All inputs
# are const Armadillo copies made by the binding, so the caller's NumPy
# arrays, in any memory order or slice, are never modified.
#
# Public arrays use Armadillo axes. The short C workspace copies below
# follow cosmo2D_wrapper.cpp: C requires contiguous multipole rows, whereas
# Armadillo stores columns contiguously. No pointer vectors describe user
# arrays. The shared C assembler retains SIMD arithmetic and sum order;
# complete independent observable blocks share an OpenMP team.
# ---------------------------------------------------------------------------
def gaussian_matrix_cpp(spectra: np.ndarray, noise: np.ndarray, rows: np.ndarray, operators: np.ndarray,
                        ell_min: int, area_sr: float, pair_area: np.ndarray, realspace: bool,
                        b_spectra: np.ndarray) -> np.ndarray:
    """The Gaussian matrix of every measured catalog pair, real space or Fourier bands: the checks, the copies into
    C's row layout, one call of gaussian_matrix_cov, and the copy back.

    Translates: cosmolike/covariances/covariance_wrapper_cov.cpp#cosmolike_interface::gaussian_matrix_cpp (3ab49b0)

    Parameters:
        spectra: (ell, field, field), signal only.
        noise: (field), the white-noise powers, sr.
        rows: int, real space (probe, A, B), Fourier (A, B), one row per observable.
        operators: (probe, bin, ell).
        ell_min: the first consecutive multipole.
        area_sr: the survey solid angle, sr.
        pair_area: (bin), the real-space pair areas, sr^2.
        realspace: True adds the pair-count pure noise.
        b_spectra: the optional BB spectra; an empty array omits them.
    Returns: the matrix [nobs*nbin, nobs*nbin].
    """
    # --- 1. CHECK THE PHYSICAL AXES BEFORE ENTERING C ---

    # The C assembler trusts its sizes and row pointers: a wrong field ID
    # would read outside the spectra. These checks catch that first, print
    # through the shared logger and end the process, like every validation
    # in this module.
    # The axes (C lines 76-91).
    if (spectra.size == 0
            or spectra.shape[1] != spectra.shape[2]
            or noise.size != spectra.shape[1]
            or rows.shape[0] < 1
            or rows.shape[1] != (3 if realspace else 2)
            or operators.shape[0] != (4 if realspace else 1)
            or operators.shape[1] < 1
            or operators.shape[2] != spectra.shape[0]):
        log.spdlog_critical("{}: inconsistent spectra, fields or bin axes",
                            "gaussian_matrix_cpp")
        raise SystemExit(1)

    # The first multipole and the area (C lines 92-98).
    if (ell_min < (2 if realspace else 0)
            or not math.isfinite(area_sr)
            or area_sr <= 0.0
            or area_sr > 4.0*math.pi):
        log.spdlog_critical("{}: invalid ell_min or survey area", "gaussian_matrix_cpp")
        raise SystemExit(1)

    # Finite inputs, nonnegative noise (C lines 99-107).
    if (not _is_finite(spectra)
            or not _is_finite(noise)
            or not _is_finite(operators)
            or not _is_finite(pair_area)
            or np.any(noise < 0.0)):
        log.spdlog_critical("{}: need finite inputs and nonnegative noise",
                            "gaussian_matrix_cpp")
        raise SystemExit(1)

    # One positive pair area per real-space bin (C lines 108-114).
    if (realspace
            and (pair_area.size != operators.shape[1]
                 or np.any(pair_area <= 0.0))):
        log.spdlog_critical("{}: need one positive pair area per angular bin",
                            "gaussian_matrix_cpp")
        raise SystemExit(1)

    # The sizes (C lines 116-120).
    nell = int(spectra.shape[0])    # integer multipoles
    nobs = int(rows.shape[0])       # measured field pairs
    nbin = int(operators.shape[1])  # bins within each observable
    offset = 1 if realspace else 0  # first field column in rows
    ndata = nobs*nbin               # dimension of the covariance

    # Each observable names its probe (real space only) and two fields. An
    # ID outside the field axis would select a spectrum row that is absent.
    # The probe and field IDs (C lines 122-141).
    for observable in range(nobs):
        if (realspace
                and (rows[observable, 0] < gaussian_cov.XI_PLUS_COV
                     or rows[observable, 0] > gaussian_cov.W_THETA_COV)):
            log.spdlog_critical("{}: real-space probe IDs must lie in 0..3",
                                "gaussian_matrix_cpp")
            raise SystemExit(1)
        for leg in range(2):
            field = int(rows[observable, offset+leg])
            if (field < 0
                    or field >= int(noise.size)):
                log.spdlog_critical("{}: observable field ID exceeds spectra",
                                    "gaussian_matrix_cpp")
                raise SystemExit(1)

    # The optional BB spectra match the E spectra (C lines 143-151).
    if (not b_spectra.size == 0
            and (b_spectra.shape[0] != spectra.shape[0]
                 or b_spectra.shape[1] != spectra.shape[1]
                 or b_spectra.shape[2] != spectra.shape[2]
                 or not _is_finite(b_spectra))):
        log.spdlog_critical("{}: b_spectra must be finite and match spectra",
                            "gaussian_matrix_cpp")
        raise SystemExit(1)

    # --- 2. COPY NOTEBOOK AXES TO THE SHARED C ROW LAYOUT ---

    # Armadillo stores columns contiguously; C sums contiguous ell rows.
    # These copies preserve physical axes and keep pointer bookkeeping out
    # of the notebook API. The C assembler owns every mathematical loop.
    # malloc2d returns one padded block holding its row pointers and rows,
    # so one free releases each workspace.
    # The workspaces (C lines 155-169).
    output = np.zeros((ndata, ndata))
    nfield = int(noise.size)       # catalogs in each spectrum axis
    nprobe = 4 if realspace else 1  # operator roles
    power = basics.malloc2d(nfield*nfield, nell)
    b_power = None
    if not b_spectra.size == 0:
        b_power = basics.malloc2d(nfield*nfield, nell)
    kernels = basics.malloc2d(nprobe*nbin, nell)
    result = basics.malloc2d(ndata, ndata)

    # C reads the observables as one flat int array [nobs][3]. Armadillo
    # stores a 3 x nobs matrix column by column, so each observable's
    # (probe,A,B) triple is contiguous and layout.memptr() is that array.
    # (C lines 171-174.)
    layout = np.zeros((3, nobs), dtype=np.int32, order="F")  # column-major triples, flat (probe,A,B)

    # Row A*nfield+B of power holds C_AB at every multipole; the optional
    # BB rows use the same field-pair index.
    # (C lines 176-187.)
    for first in range(nfield):
        for second in range(nfield):
            for ell in range(nell):
                power[first*nfield+second][ell] = spectra[ell, first, second]
                if b_power is not None:
                    b_power[first*nfield+second][ell] = b_spectra[ell, first, second]

    # Row probe*nbin+bin of kernels holds that operator row at every ell.
    # (C lines 189-196.)
    for probe in range(nprobe):
        for bin in range(nbin):
            for ell in range(nell):
                kernels[probe*nbin+bin][ell] = operators[probe, bin, ell]

    # Fourier rows carry no probe column; their single operator role is 0.
    # (C lines 198-203.)
    for row in range(nobs):
        layout[0, row] = rows[row, 0] if realspace else 0
        layout[1, row] = rows[row, offset]
        layout[2, row] = rows[row, offset+1]

    # One call projects every observable block, adds real-space pure noise
    # and overwrites both triangles of result. Fourier needs no pair areas.
    # (C lines 205-209); layout.memptr() is the column-major storage, a flat view; realspace passes as int.
    assembly_cov.gaussian_matrix_cov(nell, nfield, nobs, nbin, layout.reshape(-1, order="F"), power,
                                     b_power, noise, kernels, ell_min, area_sr,
                                     pair_area if realspace else None, int(realspace), result)

    # Copy back by (row, column).
    # (C lines 211-216.)
    for row in range(ndata):
        for col in range(ndata):
            output[row, col] = result[row][col]

    # free(nullptr) does nothing, so the optional BB workspace needs no test.
    # (C lines 218-223.)
    # free(power): nothing in Python
    power = None
    # free(b_power): nothing in Python
    b_power = None
    # free(kernels): nothing in Python
    kernels = None
    # free(result): nothing in Python
    result = None
    return output


# Separate typed entry points keep the notebook's real-space cube and
# Fourier band matrix distinct. The Fourier helper adds a single common
# operator role solely for the shared Gaussian calculation above.
def covariance_gaussian_real_cpp(spectra: np.ndarray, noise: np.ndarray, rows: np.ndarray, operators: np.ndarray,
                                 ell_min: int, area_sr: float, pair_area_sr2: np.ndarray,
                                 b_spectra: np.ndarray) -> np.ndarray:
    """The complete real-space Gaussian matrix, with pair-count pure noise and optional B modes.

    Translates: cosmolike/covariances/covariance_wrapper_cov.cpp#cosmolike_interface::covariance_gaussian_real_cpp
    (3ab49b0)

    Header (lines 209-211): arma::Mat [nobs*nbin,nobs*nbin], bin inside observable, both triangles filled; spectra
    carry the spin-operator convention on source legs; noise does not.

    Parameters:
        spectra: [nell, nfield, nfield], signal.
        noise: [nfield], white noise, sr.
        rows: int [nobs, 3], (probe, A, B).
        operators: [4, nbin, nell], the probe kernels.
        ell_min: the first multipole, >= 2.
        area_sr: the survey solid angle, sr.
        pair_area_sr2: [nbin], the ordered pairs, sr^2.
        b_spectra: like spectra, BB; empty: E only.
    Returns: the matrix [nobs*nbin, nobs*nbin].
    """
    # (C lines 240-241.)
    return gaussian_matrix_cpp(spectra, noise, rows, operators, ell_min,
                               area_sr, pair_area_sr2, True, b_spectra)


def covariance_gaussian_fourier_cpp(spectra: np.ndarray, noise: np.ndarray, pairs: np.ndarray, operators: np.ndarray,
                                    ell_min: int, area_sr: float) -> np.ndarray:
    """The complete Fourier-band Gaussian matrix, all noise in the harmonic sum.

    Translates: cosmolike/covariances/covariance_wrapper_cov.cpp#cosmolike_interface::covariance_gaussian_fourier_cpp
    (3ab49b0)

    Header (lines 223-225): arma::Mat [nobs*nband,nobs*nband], band inside observable; bands average the core
    C_ell directly.

    Parameters:
        spectra: [nell, nfield, nfield], signal.
        noise: [nfield], white noise, sr.
        pairs: int [nobs, 2], (A, B).
        operators: [nband, nell], the band weights.
        ell_min: the first multipole, >= 0.
        area_sr: the survey solid angle, sr.
    Returns: the matrix [nobs*nband, nobs*nband].
    """
    # Add a probe axis of length one, kernels(0,band,ell) =
    # operators(band,ell): every Fourier observable uses the same bands.
    # (C lines 253-260.)
    kernels = np.zeros((1, operators.shape[0], operators.shape[1]))
    for bin in range(operators.shape[0]):
        for ell in range(operators.shape[1]):
            kernels[0, bin, ell] = operators[bin, ell]

    # Fourier noise stays in the harmonic sum, so no pair areas are needed.
    # (C lines 262-265); empty Armadillo objects are arrays of size 0.
    unused = np.zeros(0)
    return gaussian_matrix_cpp(spectra, noise, pairs, kernels, ell_min,
                               area_sr, unused, False, np.zeros((0, 0, 0)))


# ---------------------------------------------------------------------------
# Project the connected matter trispectrum through catalog windows.
#
# For an observable r measuring fields A,B, pair_window(r,node)=W_A W_B.
# projected(p*nbin+i,q*nbin+j,node) already contains both angular transforms
# of the matter trispectrum. The remaining integral is
#
#   C[(r,i),(s,j)] = sum_node W_r W_s projected measure.
#
# Group observables by probe because catalog pairs with the same probes
# share this transformed matter function. A task handles one pair of
# angular bins and all its catalog pairs. The C projection retains its
# ordered radial sum and SIMD arithmetic; Armadillo gives the notebook
# explicit observable, angular-bin and radial-node axes.
#
# Units: W_A W_B in (c/H0)^-2, the transformed trispectrum in (c/H0)^9
# and measure = dchi/(area f_K^6) in (c/H0)^-5 per sr, so the result, an
# arma::Mat [nobs*nbin,nobs*nbin] with bin inside observable, is
# dimensionless. C reads only the upper triangle i <= j of the combined
# (probe,bin) index of projected and writes both triangles of the result.
# Inputs are const Armadillo copies; the caller's arrays are untouched.
# ---------------------------------------------------------------------------
def covariance_project_connected_cpp(probes: np.ndarray, pair_window: np.ndarray, projected: np.ndarray,
                                     measure: np.ndarray) -> np.ndarray:
    """The connected (cNG) matrix from angularly transformed matter trispectra: the checks, the copies into C's
    row layout, one call of connected_matrix_cov, and the copy back.

    Translates: cosmolike/covariances/covariance_wrapper_cov.cpp#cosmolike_interface::covariance_project_connected_cpp
    (3ab49b0)

    Parameters:
        probes: int (observable), xi+, xi-, gamma_t, w as 0..3.
        pair_window: (observable, node), W_A W_B.
        projected: (4*bin, 4*bin, node), the transformed T.
        measure: (node), dchi/(area*f_K^6).
    Returns: the dimensionless matrix [nobs*nbin, nobs*nbin].
    """
    # The axes and finite values (C lines 297-311).
    if (probes.size == 0
            or measure.size == 0
            or pair_window.shape[0] != probes.size
            or pair_window.shape[1] != measure.size
            or projected.shape[0] < 4
            or projected.shape[0] % 4 != 0
            or projected.shape[1] != projected.shape[0]
            or projected.shape[2] != measure.size
            or not _is_finite(pair_window)
            or not _is_finite(projected)
            or not _is_finite(measure)):
        log.spdlog_critical("{}: inconsistent connected projection axes",
                            "covariance_project_connected_cpp")
        raise SystemExit(1)
    # The probe IDs (C lines 312-317).
    if (np.any(probes < gaussian_cov.XI_PLUS_COV)
            or np.any(probes > gaussian_cov.W_THETA_COV)):
        log.spdlog_critical("{}: connected probe IDs must lie in 0..3",
                            "covariance_project_connected_cpp")
        raise SystemExit(1)

    # The sizes and the workspaces (C lines 319-326).
    nobs = int(probes.size)              # measured catalog pairs
    nnode = int(measure.size)            # common radial quadrature
    nbin = int(projected.shape[0])//4    # angular bins per statistic
    output = np.zeros((nobs*nbin, nobs*nbin))
    ntransform = 4*nbin  # combined probe and angular-bin axis
    windows = basics.malloc2d(nobs, nnode)
    matter = basics.malloc2d(ntransform*ntransform, nnode)
    result = basics.malloc2d(nobs*nbin, nobs*nbin)

    # Copy by physical indices. C expects the radial node to vary fastest;
    # its assembler supplies probe grouping, integration and parallel work.
    # (C lines 328-341.)
    for row in range(nobs):
        for node in range(nnode):
            windows[row][node] = pair_window[row, node]
    for first in range(ntransform):
        for second in range(ntransform):
            for node in range(nnode):
                matter[first*ntransform+second][node] = projected[first, second, node]

    # One call groups the observables by probe, integrates every angular
    # block over the radial nodes and overwrites both triangles of result.
    # (C lines 343-346.)
    assembly_cov.connected_matrix_cov(nobs, nbin, nnode, probes, windows,
                                      matter, measure, result)

    # Copy back by (row, column) and release the C workspaces.
    # (C lines 348-357.)
    for row in range(nobs*nbin):
        for col in range(nobs*nbin):
            output[row, col] = result[row][col]
    # free(windows): nothing in Python
    windows = None
    # free(matter): nothing in Python
    matter = None
    # free(result): nothing in Python
    result = None
    return output
