"""The production layer's bindings of the two covariance matrix assemblers: the complete Gaussian matrix, in real
space or in Fourier bands, and the connected (cNG) matrix from an angularly projected trispectrum. Each checks the
NumPy arrays, borrows their memory, and calls the shared C assembler of assembly_cov; the matrices come back as new
arrays.

Translates cosmolike/covariances/matrix_interface_cov.cpp (cocoa-cosmolike-core, 3ab49b0), namespace
cosmolike_interface; bind_production_matrices_cov is declared in production_interface_cov.hpp. A pybind11 module
is a dictionary of the names it exposes; `module.def(name, f, doc, py::arg...)` becomes a nested function of that
name, with the binding's docstring and defaults, stored in the dictionary. pybind11's `py::array_t<T,
py::array::c_style>` is a C-contiguous NumPy array: `.ndim()` is `.ndim`, `.shape(i)` is `.shape[i]`, `.size()` is
`.size`, `.data()[i]` the flat element `.reshape(-1)[i]`, `.at(i, j)` is `[i, j]`, and a row pointer
(`.data(row, 0)`, `.mutable_data(row, 0)`, `.data()+row*n`) a view. A `std::vector` of row pointers is a list of
views. spdlog goes through `log.py` by the C names (`critical` is `log.spdlog_critical`, its `{}` format kept);
`std::exit(1)` is `raise SystemExit(1)`.
"""

import math

import numpy as np

from pycosmolike.legacy import accel, log
from pycosmolike.legacy.cosmolike.covariances import assembly_cov, gaussian_cov


# Abort on invalid input like the data-vector layer: print through
# the shared logger, then end the process. No C++ exceptions.
# (C lines 6-9: using spdlog::critical; using std::exit.)

# Every array argument below is registered with noconvert(): pybind11
# accepts only C-contiguous float64 (matrix_array_cov) or int32
# (index_array_cov) arrays, and the C assemblers read the caller's memory
# directly. Each returned matrix is a new NumPy array owned by Python.
# (C lines 20-25: the two aliases are NumPy arrays, float64 and int32.)
matrix_array_cov = np.ndarray
index_array_cov = np.ndarray


# ---------------------------------------------------------------------------
# Assemble a Gaussian matrix from supplied field spectra and bin operators.
#
# An observable AB fluctuates with CD through the Wick pairings AC*BD and
# AD*BC. Each pairing needs the internal crossed field spectrum, including
# pairs absent from the observable list. The input therefore contains the
# complete field matrix at every consecutive integer multipole.
#
# Real-space white noise has an infinite multipole tail. The harmonic sum
# keeps signal and mixed noise, while the exact pair-area expression adds
# pure noise. Fourier bandpowers instead retain noise in the harmonic sum.
# The existing C primitives perform both calculations, including their
# SIMDe contractions. The shared C assembler distributes observable blocks
# across OpenMP workers; each worker retains the same ordered ell sums.
#
# This boundary validates the inputs once and transposes the spectra once
# into contiguous field-pair rows. gaussian_matrix_cov then allocates its
# scratch once per worker. NumPy owns the returned matrix, so later calls
# or cosmology changes cannot alter it. No cosmology or likelihood state
# is read or changed in this calculation.
# ---------------------------------------------------------------------------
def gaussian_matrix_cpp(spectra: matrix_array_cov, noise: matrix_array_cov, rows: index_array_cov,
                        operators: matrix_array_cov, ell_min: int, area_sr: float, pair_area: matrix_array_cov,
                        realspace: bool, b_spectra: matrix_array_cov) -> matrix_array_cov:
    """Check the arrays of a Gaussian matrix, transpose the spectra once into contiguous field-pair rows, and call
    the shared assembler gaussian_matrix_cov (static in C).

    Translates: cosmolike/covariances/matrix_interface_cov.cpp#cosmolike_interface::gaussian_matrix_cpp (3ab49b0)

    Arrays crossing the boundary (C lines 48-66):
      spectra[nell,nfield,nfield]  signal C_AB at ell_min..ell_min+nell-1,
                                   with shear legs in the observed-shear
                                   convention; dimensionless
      noise[nfield]                white noise 1/n or sigma_component^2/n,
                                   n per steradian; nonnegative
      rows[nobs,3] or [nobs,2]     int32 (probe,A,B) in real space, (A,B)
                                   for Fourier bands; probe 0..3 is xi+,
                                   xi-, gamma_t, w
      operators[4,nbin,nell]       real-space bin operators, or
      operators[nbin,nell]         Fourier band weights
      pair_area[nbin]              real space: ordered-pair area in sr^2
      b_spectra                    empty, or [nell,nfield,nfield] BB
                                   signal (real space only)
      output[nobs*nbin,nobs*nbin]  owned matrix, bin inside observable
    Validation: ranks and shapes, finite values, ell_min >= 0 (>= 2 in real
    space), 0 < area_sr <= 4 pi, nonnegative noise, probe IDs in 0..3,
    field IDs below nfield and positive pair areas. No lazy core table is
    read, so no warm-up is needed; the conversion calls no BLAS routine.

    Parameters:
        spectra: [ell][field][field], the observed signal.
        noise: [field], the nonnegative white powers.
        rows: int32, real: [probe,A,B]; Fourier: [A,B].
        operators: real [4,bin,ell], Fourier [bin,ell].
        ell_min: the first consecutive input multipole.
        area_sr: the common footprint area, in steradians.
        pair_area: real: [bin], the ordered-pair area in sr^2.
        realspace: selects the stated noise convention.
        b_spectra: empty or [ell,field,field], the BB spectra.
    Returns: the owned matrix [nobs*nbin, nobs*nbin], bin inside observable.
    """
    # --- 1. CHECK THE ARRAY CONTRACT BEFORE ALLOCATION OR C CALLS ---

    # Ranks and shapes of spectra, noise and rows (C lines 82-94).
    if (spectra.ndim != 3
            or spectra.shape[0] < 1
            or spectra.shape[1] < 1
            or spectra.shape[1] != spectra.shape[2]
            or noise.ndim != 1
            or noise.size != spectra.shape[1]
            or rows.ndim != 2
            or rows.shape[0] < 1
            or rows.shape[1] != (3 if realspace else 2)):
        log.spdlog_critical("{}: need spectra[ell,field,field], "
                            "noise[field] and observable rows", "gaussian_matrix_cpp")
        raise SystemExit(1)
    # The first multipole and the area (C lines 95-101).
    if (ell_min < 0
            or not math.isfinite(area_sr)
            or area_sr <= 0.0
            or area_sr > 4.0*math.pi):
        log.spdlog_critical("{}: need ell_min>=0 and 0<area_sr<=4*pi", "gaussian_matrix_cpp")
        raise SystemExit(1)
    # The operators and pair areas of each mode (C lines 102-120).
    if realspace:
        if (operators.ndim != 3
                or operators.shape[0] != 4
                or operators.shape[1] < 1
                or operators.shape[2] != spectra.shape[0]
                or pair_area.ndim != 1
                or pair_area.size != operators.shape[1]
                or ell_min < 2):
            log.spdlog_critical("{}: real-space needs operators[4,bin,ell], "
                                "pair_area[bin], ell_min>=2", "gaussian_matrix_cpp")
            raise SystemExit(1)
    elif (operators.ndim != 2
          or operators.shape[0] < 1
          or operators.shape[1] != spectra.shape[0]):
        log.spdlog_critical("{}: Fourier operators must have shape [bin,ell]",
                            "gaussian_matrix_cpp")
        raise SystemExit(1)

    # The sizes (C lines 122-127).
    nell = spectra.shape[0]  # shared integer-multipole count
    nfield = noise.size  # number of catalogs/observed fields
    nobs = rows.shape[0]  # number of measured field pairs
    nbin = operators.shape[1 if realspace else 0]  # bins per observable
    offset = 1 if realspace else 0  # first field column in the row map
    ndata = nobs*nbin  # dimension of the returned covariance

    # These four numeric arrays enter arithmetic directly. Reject NaN/Inf
    # here so the production caller gets an exception before a C primitive
    # runs. The outer loop visits each array once; the inner loop scans its
    # flat C-order storage.
    # (C lines 129-141.)
    # `cosmolike/covariances/production_interface_cov.cpp`, suspected bug 1: the comment promises an exception, but
    # spdlog's critical and exit(1) end the process.
    for array in (spectra, noise, operators, pair_area):
        if accel.USE_NUMBA:  # the same test by NumPy
            if not np.all(np.isfinite(array)):
                log.spdlog_critical("{}: Gaussian matrix inputs must be finite",
                                    "gaussian_matrix_cpp")
                raise SystemExit(1)
            continue
        for index in range(array.size):
            if not math.isfinite(array.reshape(-1)[index]):
                log.spdlog_critical("{}: Gaussian matrix inputs must be finite",
                                    "gaussian_matrix_cpp")
                raise SystemExit(1)
    # Nonnegative noise (C lines 142-148).
    for field in range(nfield):
        if noise.reshape(-1)[field] < 0.0:
            log.spdlog_critical("{}: white noise powers must be nonnegative",
                                "gaussian_matrix_cpp")
            raise SystemExit(1)

    # C indexes spectra[A*nfield+B] and the operator role by probe, so an
    # out-of-range ID would read outside the supplied arrays.
    # (C lines 150-169.)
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
                    or field >= nfield):
                log.spdlog_critical("{}: observable field ID exceeds spectra",
                                    "gaussian_matrix_cpp")
                raise SystemExit(1)
    # Positive pair areas in real space (C lines 170-178).
    if realspace:
        for bin in range(nbin):
            if pair_area.reshape(-1)[bin] <= 0.0:
                log.spdlog_critical("{}: ordered-pair areas must be positive",
                                    "gaussian_matrix_cpp")
                raise SystemExit(1)

    # The optional B spectra: their shape and finite values (C lines 180-194).
    if b_spectra.size != 0:
        if (b_spectra.ndim != 3
                or b_spectra.shape[0] != nell
                or b_spectra.shape[1] != nfield
                or b_spectra.shape[2] != nfield):
            log.spdlog_critical("{}: b_spectra must match spectra", "gaussian_matrix_cpp")
            raise SystemExit(1)
        if accel.USE_NUMBA:  # the same test by NumPy
            if not np.all(np.isfinite(b_spectra)):
                log.spdlog_critical("{}: b_spectra must be finite", "gaussian_matrix_cpp")
                raise SystemExit(1)
        else:
            for index in range(b_spectra.size):
                if not math.isfinite(b_spectra.reshape(-1)[index]):
                    log.spdlog_critical("{}: b_spectra must be finite", "gaussian_matrix_cpp")
                    raise SystemExit(1)

    # --- 2. PREPARE CONTIGUOUS SPECTRA AND REUSABLE BLOCK SCRATCH ---

    # C integrates along ell. In the input, adjacent values instead belong
    # to different fields. This one transpose gives each Wick input a full
    # contiguous ell row, reused by every observable that needs that pair.
    # The transposed copies are temporary vectors owned by this call; row
    # A*nfield+B of power holds C_AB(ell) for every ell (B modes likewise).
    # (C lines 198-209; a std::vector of n doubles is zero-filled, an empty one has size 0.)
    power = np.zeros(nfield*nfield*nell)
    b_power = np.zeros(0)
    b_rows = []
    if b_spectra.size != 0:
        b_power = np.zeros(power.size)
        b_rows = [None]*(nfield*nfield)
    # The transpose (C lines 210-221).
    if accel.USE_NUMBA:  # the same copies by NumPy
        power.reshape(nfield, nfield, nell)[:] = np.transpose(spectra[:nell, :nfield, :nfield], (1, 2, 0))
        if b_power.size != 0:
            b_power.reshape(nfield, nfield, nell)[:] = np.transpose(b_spectra[:nell, :nfield, :nfield], (1, 2, 0))
    else:
        for first in range(nfield):
            for second in range(nfield):
                row = power[(first*nfield+second)*nell:]
                for ell in range(nell):
                    row[ell] = spectra[ell, first, second]
                    if b_power.size != 0:
                        b_power[(first*nfield+second)*nell+ell] = \
                            b_spectra[ell, first, second]

    # Row maps borrow the contiguous values above. Kernel rows already
    # have ell as their last axis, so only their addresses are collected.
    # (C lines 223-235.)
    power_rows = [None]*(nfield*nfield)
    kernel_rows = [None]*((4 if realspace else 1)*nbin)
    layout = np.zeros(3*nobs, dtype=np.int32)
    output = np.empty((ndata, ndata))
    output_rows = [None]*ndata
    for pair in range(nfield*nfield):
        power_rows[pair] = power[pair*nell:]
        if len(b_rows) != 0:
            b_rows[pair] = b_power[pair*nell:]
    # The operator rows, from the flat storage (C lines 236-238).
    for row in range(len(kernel_rows)):
        kernel_rows[row] = operators.reshape(-1)[row*nell:]

    # C reads one flat [nobs,3] (probe,A,B) map in both modes. Fourier rows
    # carry no probe column, so their probe slot is 0: the single operator
    # role [nbin,nell].
    # (C lines 240-247.)
    for row in range(nobs):
        layout[3*row] = rows[row, 0] if realspace else 0
        layout[3*row+1] = rows[row, offset]
        layout[3*row+2] = rows[row, offset+1]
    # The output rows (C lines 248-250).
    for row in range(ndata):
        output_rows[row] = output[row]

    # The shared assembler (C lines 252-257).
    assembly_cov.gaussian_matrix_cov(nell, nfield, nobs, nbin, layout,
                                     power_rows, None if len(b_rows) == 0 else b_rows,
                                     noise, kernel_rows, ell_min,
                                     area_sr, pair_area if realspace else None, int(realspace),
                                     output_rows)
    return output


# ---------------------------------------------------------------------------
# Add catalog windows to an already angularly projected matter trispectrum.
#
# Observable r measures a pair of fields A,B. At radial shell alpha it
# carries the product W_r = W_A W_B. The connected covariance is therefore
#
#   C[(r,i),(s,j)] = sum_alpha W_r(alpha) W_s(alpha)
#                   T[t(r,i),t(s,j),alpha] measure(alpha).
#
# The combined index t(r,i) = p_r*nbin+i places bin inside probe.
# T already contains both angular/band transforms; measure contains
# dchi/(survey_area*f_K^6). A different catalog pair changes W, while
# every pair with the same two probes and angular bins shares T.
#
# The shared connected_matrix_cov C routine owns grouping, parallel work
# and SIMD radial sums. This boundary only checks the arrays and borrows
# their rows. NumPy owns the result; neither interface changes the input.
# ---------------------------------------------------------------------------
def connected_matrix_cpp(probes: index_array_cov, pair_window: matrix_array_cov, projected: matrix_array_cov,
                         measure: matrix_array_cov) -> matrix_array_cov:
    """Check the arrays of the connected matrix, borrow their radial rows, and call the shared assembler
    connected_matrix_cov (static in C).

    Translates: cosmolike/covariances/matrix_interface_cov.cpp#cosmolike_interface::connected_matrix_cpp (3ab49b0)

    Arrays crossing the boundary (C lines 278-290):
      probes[nobs]                    int32 probe of each observable, 0..3
      pair_window[nobs,nnode]         W_A W_B, in (c/H0)^-2
      projected[4*nbin,4*nbin,nnode]  T after both angular/band transforms,
                                      in (c/H0)^9; C reads only entries whose
                                      combined row index t <= column index
      measure[nnode]                  dchi/(area*f_K^6), in (c/H0)^-5
      output[nobs*nbin,nobs*nbin]     dimensionless, bin inside observable;
                                      each computed entry is mirrored
    Validation: ranks and shapes (projected square with a multiple of four
    rows), probe IDs in 0..3 and finite values. C runs one OpenMP team over
    (probe,bin) blocks with private scratch and reads no core table; the
    conversion calls no BLAS routine.

    Parameters:
        probes: int32 [observable], the probe IDs 0..3.
        pair_window: [observable,node], W_A W_B.
        projected: [4*bin,4*bin,node], the transformed T.
        measure: [node], dchi/(area*f_K^6).
    Returns: the owned matrix [nobs*nbin, nobs*nbin], bin inside observable.
    """
    # --- 1. CHECK SHAPES AND VALUES BEFORE ALLOCATION OR PARALLEL WORK ---

    # Ranks and shapes (C lines 301-316).
    if (probes.ndim != 1
            or probes.size < 1
            or measure.ndim != 1
            or measure.size < 1
            or pair_window.ndim != 2
            or pair_window.shape[0] != probes.size
            or pair_window.shape[1] != measure.size
            or projected.ndim != 3
            or projected.shape[0] < 4
            or projected.shape[0] % 4 != 0
            or projected.shape[1] != projected.shape[0]
            or projected.shape[2] != measure.size):
        log.spdlog_critical("{}: need probes[observable], "
                            "pair_window[observable,node], projected[4*bin,4*bin,node] and measure[node]",
                            "connected_matrix_cpp")
        raise SystemExit(1)
    # The probe IDs (C lines 317-324).
    for row in range(probes.size):
        if (probes.reshape(-1)[row] < gaussian_cov.XI_PLUS_COV
                or probes.reshape(-1)[row] > gaussian_cov.W_THETA_COV):
            log.spdlog_critical("{}: connected probe IDs must lie in 0..3",
                                "connected_matrix_cpp")
            raise SystemExit(1)
    # Finite values (C lines 325-333).
    for array in (pair_window, projected, measure):
        if accel.USE_NUMBA:  # the same test by NumPy
            if not np.all(np.isfinite(array)):
                log.spdlog_critical("{}: connected projection inputs must be finite",
                                    "connected_matrix_cpp")
                raise SystemExit(1)
            continue
        for index in range(array.size):
            if not math.isfinite(array.reshape(-1)[index]):
                log.spdlog_critical("{}: connected projection inputs must be finite",
                                    "connected_matrix_cpp")
                raise SystemExit(1)

    # The sizes (C lines 335-339).
    nobs = probes.size  # measured field-pair count
    nnode = measure.size  # common radial sample count
    ntransform = projected.shape[0]  # four probes times bin count
    nbin = ntransform//4  # bins within each observable
    ndata = nobs*nbin  # complete covariance dimension

    # Borrow radial rows in their original order. Grouping catalogs and
    # assigning blocks to workers belong to C, shared with the notebook API.
    # Row t*ntransform+u of matter is the radial T row of the combined
    # indices (t,u), which is how C addresses projected.
    # (C lines 341-357.)
    windows = [None]*nobs
    matter = [None]*(ntransform*ntransform)
    output = np.empty((ndata, ndata))
    result = [None]*ndata
    for row in range(nobs):
        windows[row] = pair_window[row]
    for row in range(ntransform*ntransform):
        matter[row] = projected.reshape(-1)[row*nnode:]
    for row in range(ndata):
        result[row] = output[row]
    # The shared assembler (C lines 358-360).
    assembly_cov.connected_matrix_cov(nobs, nbin, nnode, probes, windows,
                                      matter, measure, result)
    return output


# Register the connected projection and the two Gaussian assemblers on the
# production submodule. The real-space lambda selects the pair-count pure
# noise and optional BB spectra; the default b_spectra is an empty array,
# meaning E modes only. The Fourier lambda passes empty arrays for the
# unused pair areas and B modes. Every array argument is noconvert().
def bind_production_matrices_cov(module: dict) -> None:
    """Register covariance_project_connected, covariance_gaussian_real and covariance_gaussian_fourier on the
    production submodule.

    Translates: cosmolike/covariances/matrix_interface_cov.cpp#cosmolike_interface::bind_production_matrices_cov
    (3ab49b0)

    Parameters: module, the production submodule (a dictionary), changed in place.
    Returns: nothing.
    """
    # covariance_project_connected, bound to connected_matrix_cpp; every argument noconvert() (C lines 370-388).
    def covariance_project_connected(probes: index_array_cov, pair_window: matrix_array_cov,
                                     projected: matrix_array_cov, measure: matrix_array_cov) -> matrix_array_cov:
        """Project a connected matter table through every catalog pair.

probes[observable] is contiguous int32: 0 xi+, 1 xi-, 2 gamma_t, 3 w.
pair_window[observable,node] contains W_A*W_B in (c/H0)^-2.
projected[4*nbin,4*nbin,node] contains the already angularly/band-projected
matter trispectrum in (c/H0)^9, with bin inside probe on both axes.
Only its probe/bin upper triangle is consumed and mirrored in the result.
measure[node] supplies dchi/(area*f_K^6), in (c/H0)^-5. These three arrays
are contiguous float64 and share their radial nodes. Signed inputs are
retained. The common matter model and its approximations belong to the
caller; this operation does not compute halo physics or add SSC/noise.

Returns an owned symmetric [nobservable*nbin,nobservable*nbin] matrix,
with bin inside observable. Every entry retains increasing radial-node
sum order. No input or cosmology/likelihood state is changed.
"""
        return connected_matrix_cpp(probes, pair_window, projected, measure)

    module["covariance_project_connected"] = covariance_project_connected

    # covariance_gaussian_real: the lambda selects realspace = true; every array argument noconvert(); b_spectra
    # defaults to matrix_array_cov(0), an empty array (C lines 390-423).
    def covariance_gaussian_real(spectra: matrix_array_cov, noise: matrix_array_cov, rows: index_array_cov,
                                 operators: matrix_array_cov, ell_min: int, area_sr: float,
                                 pair_area_sr2: matrix_array_cov,
                                 b_spectra: matrix_array_cov = np.empty(0)) -> matrix_array_cov:
        """Compute a real-space Gaussian matrix from supplied field spectra.

spectra[ell,field,field] contains signal in the observed-shear convention;
noise[field] gives independent white shot/shape powers per steradian.
Optional b_spectra has the same axes and units as spectra and contains
source-source BB signals, with galaxy rows/columns zero. EB and gB vanish
by parity. The xi+/xi- BB signs are applied in C; pure noise is not doubled.
rows[observable,3] contains (probe,A,B), with probe=0 xi+, 1 xi-,
2 gamma_t, 3 w. operators[4,bin,ell] covers the same consecutive ell
values as spectra, starting at ell_min>=2. Supply angular-bin-averaged
kernels and positive ordered-pair areas pair_area_sr2[bin]. area_sr is
survey area in steradians. All numeric arrays are contiguous float64;
rows is contiguous int32. Every internal crossed field pair is required.

Returns an owned symmetric [nobservable*nbin,nobservable*nbin] matrix,
with bins inside each observable. Pure noise is added analytically;
the multipole sum contains signal and mixed noise only. No likelihood
state is changed and no input is modified. This is a Gaussian fsky
calculation, not exact cut-sky mode coupling or non-Gaussian covariance.
"""
        return gaussian_matrix_cpp(spectra, noise, rows, operators, ell_min,
                                   area_sr, pair_area_sr2, True, b_spectra)

    module["covariance_gaussian_real"] = covariance_gaussian_real

    # covariance_gaussian_fourier: the lambda selects realspace = false and passes one empty array for the unused
    # pair areas and B modes; every array argument noconvert() (C lines 425-450).
    def covariance_gaussian_fourier(spectra: matrix_array_cov, noise: matrix_array_cov, pairs: index_array_cov,
                                    operators: matrix_array_cov, ell_min: int,
                                    area_sr: float) -> matrix_array_cov:
        """Compute a Gaussian bandpower matrix from supplied field spectra.

spectra[ell,field,field] contains observed signal on consecutive integer
multipoles starting at ell_min>=0. noise[field] is independent white
shot/shape power. pairs[observable,2] contains field IDs (A,B).
operators[band,ell] supplies normalized band weights; the supplied bands
may overlap. area_sr is the common survey area in steradians.
Use contiguous float64 arrays and int32 pairs. Internal crossed spectra
are required even when excluded from the measured bandpower vector.

Returns an owned symmetric [nobservable*nband,nobservable*nband] matrix,
with bands inside each observable. The harmonic Wick sum includes pure
noise. No state or input is changed. This fsky Gaussian calculation does
not include SSC, cNG or exact cut-sky mode coupling.
"""
        unused = np.empty(0)
        return gaussian_matrix_cpp(spectra, noise, pairs, operators, ell_min,
                                   area_sr, unused, False, unused)

    module["covariance_gaussian_fourier"] = covariance_gaussian_fourier
