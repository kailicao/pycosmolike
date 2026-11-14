"""The notebook (Armadillo) layer of the covariance components: one *_cpp wrapper for each production binding of
components_interface_cov.cpp, plus the notebook's spectrum builder, covariance_limber_spectra_cpp. Each wrapper
checks its inputs, copies them into padded C workspaces (malloc2d, malloc3d) with contiguous rows, calls the same C
routine as the production layer, and copies the result back.

Translates cosmolike/covariances/components_wrapper_cov.cpp (cocoa-cosmolike-core, 3ab49b0), namespace
cosmolike_interface. Its declarations are in covariance_wrapper_cov.hpp, translated with covariance_wrapper_cov.cpp.
Armadillo's columns, matrices, and cubes are NumPy arrays of the same shape and indices (`spectra(node, first,
second)` is `spectra[node, first, second]`; the size constructors zero-fill, as `np.zeros`; `set_size` leaves the
values unset, as `np.empty`; `n_elem` is `.size`, `n_rows` and `n_cols` are `.shape[0]` and `.shape[1]`;
`memptr()` is the array itself); an `arma::Col<int>` is an `np.int32` array. CARMA's conversions
(`carma::cube_to_arr`, `carma::mat_to_arr`) are `np.asfortranarray`; a result returned as an Armadillo object is
converted by CARMA at the pybind11 boundary, which is not part of these functions. A `py::dict` is a dict, a
`py::tuple` a tuple, `py::none()` is None. spdlog's `critical` goes through `log.py` by the C name
(`log.spdlog_critical`, its `{}` format kept); `exit(1)` is `raise SystemExit(1)`. `free` is a comment, the
workspace set to None.

File comment (C lines 36-59):

  Armadillo notebook wrappers of the covariance components.

  Each function below exposes one step of the covariance calculation:

    NumPy argument (C order, Fortran order, a sliced view or read-only)
      -> notebook_input_cov, called by the binding: a private copy in an
         owning arma::Col, arma::Mat or arma::Cube; the caller's array is
         never written or aliased
      -> wrapper here: shape and physical-domain checks, then a short copy
         into a padded malloc2d/malloc3d C workspace with contiguous rows
      -> shared C routine: every integral, SIMD loop and OpenMP team, the
         same routine that the production interface calls
      -> copy back into Armadillo; CARMA exports the result to NumPy,
         where it owns its memory independently of later calls.

  Checks print through the shared logger and end the process (critical
  and exit), exactly as the C routines do on the inputs they check
  themselves; the wrappers test shapes, physical domains and
  initialization first, so the C routines can trust the rest. Core
  units: distances
  in c/H0, wavenumbers in (c/H0)^-1, matter power in (c/H0)^3 and white
  noise in steradians.
"""

import math

import numpy as np

from pycosmolike.legacy import gsl, log
from pycosmolike.legacy.cosmolike import IA, basics, halo, structs
from pycosmolike.legacy.cosmolike.covariances import (gaussian_cov, halo_cov, ia_cov, mask_cov, non_gaussian_cov,
                                                      nonlimber_cov, operators_cov, perturbation_cov, spectra_cov,
                                                      ssc_cov)


# ---------------------------------------------------------------------------
# Inspect covariance spectra and their radial inputs in a notebook.
#
# PHYSICAL QUANTITY
# A Gaussian covariance pairs the fields of two measured spectra AB and
# CD as AC*BD + AD*BC, so it needs the angular power spectrum of every
# pair of catalogs, including pairs absent from the data vector. In the
# Limber approximation each one is a radial integral,
#
#   C_AB(ell) = integral dchi W_A W_B P((ell+1/2)/f_K, a) / f_K^2,
#
# evaluated on one common Gauss-Legendre rule over the supplied panels in
# scale factor (radial_inputs_cov, limber_spectra_cov). include_rsd adds
# one common RSD window to each lens wherever it appears. include_ia adds
# the signed NLA window or, for TATT, its further E terms and B spectra
# (tatt_spectra_cov). nonlimber_lmax > 0 adds the exact-minus-matched
# separable linear spectra to every row containing a lens field, at
# integer ell in [2,nonlimber_lmax] (apply_nonlimber_cov). The fields are
# the lens samples followed by the source samples.
#
# OWNERSHIP AND STATE
# Armadillo vectors describe the requested grids. CARMA converts the
# resulting matrices and cubes at the Python boundary. A later call or
# cosmology change cannot alter an earlier result. The C snapshot is
# temporary and its unique_ptr releases it even if Python allocation fails.
# No Ntable field, data-vector mask, covariance or likelihood state changes;
# only lazily built core tables are filled.
#
# The C routine stores one row per unordered field pair. Python receives
# a full symmetric [ell][field][field] array, plus copies of the radial
# geometry and window tables so it can audit the integration inputs.
# (C lines 62-103)
# ---------------------------------------------------------------------------
def covariance_limber_spectra_cpp(ell: np.ndarray, a_edges: np.ndarray, nquad: int, nwindow: int, include_ia: bool,
                                  include_rsd: bool, linear: bool, nonlimber_lmax: int, nonlimber_nchi: int,
                                  nonlimber_chi_min: float) -> dict:
    """Every Limber cross-spectrum of the lens and source fields for the Gaussian covariance, with the radial
    geometry and windows it was integrated on.

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_limber_spectra_cpp
    (3ab49b0)

    Parameters:
        ell: [nell], multipoles >= 1.
        a_edges: [npanel+1], scale-factor panel edges.
        nquad: Gauss-Legendre nodes per scale-factor panel.
        nwindow: uniform-a lensing-efficiency samples.
        include_ia: NLA window; with TATT also its E and B terms.
        include_rsd: include the lens redshift-distortion window.
        linear: 1: linear p_lin(k,a); 0: run-mode Pdelta(k,a).
        nonlimber_lmax: gg/gs correction through this ell; 0 disables.
        nonlimber_nchi: logarithmic radial samples, 2^n+1.
        nonlimber_chi_min: positive near distance in c/H0.
    Returns: a dict (C lines 82-90):
        spectra    arma::Cube [nell,nfield,nfield], dimensionless E spectra
                   in the core C_ell convention, no noise, exactly symmetric
        b_spectra  the same axes for TATT B modes; None for NLA or no IA
        geometry   arma::Mat [4,nnode]: a, chi, f_K and the dchi weight, the
                   last three in c/H0
        windows    arma::Cube [3,nfield,nnode]: density, lensing/magnification
                   and signed NLA windows, in (c/H0)^-1
        nlens, nsource  field counts; nnode = npanel*nquad radial nodes
    """
    # Check the inputs before any allocation or C call. A C fatal check
    # would stop the whole Python process; an exception here only reports
    # the mistake to the caller. Flat geometry is not tested here:
    # radial_inputs_cov itself stops the process for a curved cosmology.
    # `cosmolike/covariances/production_interface_cov.cpp`, suspected bug 1: the comment says an exception reports the
    # mistake, but the checks below call exit(1), which stops the process just the same.

    # The array sizes (C lines 121-126).
    if (ell.size < 1
            or a_edges.size < 2):
        log.spdlog_critical("{}: covariance_limber_spectra needs 1D ell "
                            "and a_edges arrays, with at least one multipole and two scale-factor edges",
                            "covariance_limber_spectra_cpp")
        raise SystemExit(1)

    # The window grid (C lines 127-131).
    if nwindow < 2:
        log.spdlog_critical("{}: nwindow must be at least 2",
                            "covariance_limber_spectra_cpp")
        raise SystemExit(1)

    # The cosmology tables and both samples initialized (C lines 132-142).
    if (structs.cosmology.chi is None
            or structs.cosmology.G is None
            or structs.cosmology.lnPL is None
            or (not linear
                and structs.cosmology.lnP is None)
            or structs.redshift.clustering_nbin < 1
            or structs.redshift.shear_nbin < 1):
        log.spdlog_critical("{}: initialize lens/source samples and "
                            "set_cosmology before spectra", "covariance_limber_spectra_cpp")
        raise SystemExit(1)

    # An IA model of NLA or TATT (C lines 143-149).
    if (include_ia
            and structs.nuisance.IA_MODEL != IA.IA_MODEL_NLA
            and structs.nuisance.IA_MODEL != IA.IA_MODEL_TATT):
        log.spdlog_critical("{}: covariance_spectra supports NLA or "
                            "TATT; initialize IA model 0 or 1", "covariance_limber_spectra_cpp")
        raise SystemExit(1)

    # Limber reads P at k=(ell+1/2)/f_K, and the shear spin factor
    # sqrt[(ell-1)ell(ell+1)(ell+2)] is real only for ell >= 1.
    # (C lines 151-160)
    for index in range(ell.size):
        if (not math.isfinite(ell[index])
                or ell[index] < 1.0):
            log.spdlog_critical("{}: ell must contain finite values >= 1",
                                "covariance_limber_spectra_cpp")
            raise SystemExit(1)

    # Each consecutive pair of edges is one Gauss-Legendre panel in scale
    # factor. Strictly increasing edges inside (0,1) give panels of positive
    # width between the far boundary and the observer at a=1.
    # (C lines 162-175)
    for edge in range(a_edges.size):
        if (not math.isfinite(a_edges[edge])
                or a_edges[edge] <= 0.0
                or a_edges[edge] >= 1.0
                or (edge > 0
                    and a_edges[edge] <= a_edges[edge-1])):
            log.spdlog_critical("{}: a_edges must increase strictly inside (0,1)",
                                "covariance_limber_spectra_cpp")
            raise SystemExit(1)

    # Only GSL's precomputed Gauss-Legendre tables are accepted (C lines 177-190).
    if (nquad != 64
            and nquad != 96
            and nquad != 128
            and nquad != 256
            and nquad != 512
            and nquad != 1024
            and nquad != 2048
            and nquad != 4096
            and nquad != 8192):
        log.spdlog_critical("{}: unsupported quadrature rule",
                            "covariance_limber_spectra_cpp")
        raise SystemExit(1)

    # The hybrid non-Limber correction starts at ell=2, so lmax is either 0
    # (disabled) or at least 2. FFTLog needs a power-of-two number of
    # log-distance intervals, m = nchi-1 = 2^n >= 64. A power of two has a
    # single set bit; subtracting one clears it and sets every lower bit, so
    # the bit test m&(m-1) is zero exactly when m is a power of two.
    # (C lines 192-206)
    if (nonlimber_lmax < 0
            or nonlimber_lmax == 1
            or nonlimber_nchi < 65
            or ((nonlimber_nchi-1) & (nonlimber_nchi-2)) != 0
            or not math.isfinite(nonlimber_chi_min)
            or nonlimber_chi_min <= 0.0):
        log.spdlog_critical("{}: non-Limber requires lmax=0 or >=2, "
                            "nchi=2^n+1 >=65, chi_min>0", "covariance_limber_spectra_cpp")
        raise SystemExit(1)

    if nonlimber_lmax > 0:
        # The non-Limber transfers have no RSD term, and the separable field
        # D(a) delta(k,1) does not describe the scale-dependent growth that
        # massive neutrinos introduce.
        # Question (see the page, question 1): is a galaxy correction with RSD planned, given that include_rsd
        # is true by default?
        # (C lines 207-216)
        if (include_rsd
                or structs.cosmology.Omega_nu != 0.0):
            log.spdlog_critical("{}: non-Limber covariance currently requires no RSD and mnu=0",
                                "covariance_limber_spectra_cpp")
            raise SystemExit(1)

        # The correction is tabulated at integer multipoles 2..lmax and C
        # reads the entry (int) ell - 2. A fractional ell in that range would
        # silently receive the correction of a neighboring integer.
        # (C lines 218-230)
        for index in range(ell.size):
            value = ell[index]
            if (value <= nonlimber_lmax
                    and value >= 2.0
                    and value != math.floor(value)):
                log.spdlog_critical("{}: non-Limber correction requires integer "
                                    "ell below its cutoff", "covariance_limber_spectra_cpp")
                raise SystemExit(1)

    # The TATT galaxy-alignment terms use only the lens density and
    # magnification windows, so they cannot be combined with lens RSD.
    # (C lines 233-241)
    if (include_ia
            and structs.nuisance.IA_MODEL == IA.IA_MODEL_TATT
            and include_rsd):
        log.spdlog_critical("{}: Gaussian TATT currently requires no RSD",
                            "covariance_limber_spectra_cpp")
        raise SystemExit(1)

    # --- 1. ALLOCATE ONE SPECTRUM PER UNORDERED FIELD PAIR --- (C lines 243-247)

    nfield = structs.redshift.clustering_nbin+structs.redshift.shear_nbin
    npair = nfield*(nfield+1)//2
    nell = ell.size

    # The C batch returns one contiguous row per unordered field pair.
    # Keep this temporary C workspace separate from the public Armadillo
    # cube, whose axes are (multipole, first field, second field).
    # (C lines 249-253)
    spectra = np.zeros((nell, nfield, nfield))
    triangular = basics.malloc2d(npair, nell)

    # --- 2. BUILD THE RADIAL SNAPSHOT AND INTEGRATE ALL SPECTRA ---

    # unique_ptr is the sole owner of this temporary C snapshot. Its
    # specified cleanup function, free_radial_cov, runs when the owner
    # leaves scope, including if a later Python array allocation fails.
    # (C lines 255-262; the cleanup is the call before the return below)
    radial = spectra_cov.radial_inputs_cov(a_edges.size-1, a_edges, nquad,
                                           nwindow, include_ia)

    # radial_inputs_cov samples a, chi, f_K, the dchi weight and every field
    # window on npanel*nquad Gauss-Legendre nodes. limber_spectra_cov then
    # integrates C_AB for all pairs into triangular, in the i-major order
    # (0,0),(0,1),...,(1,1),... of the field indices.
    # (C lines 264-269)
    spectra_cov.limber_spectra_cov(radial, nell, ell, linear, include_rsd,
                                   triangular)

    # TATT: add the E-mode terms beyond NLA to triangular in place, and fill
    # the B modes from zero. Parity gives B only to source-source pairs;
    # other rows stay zero. NLA has no B mode, so b_triangular stays null.
    # (C lines 271-279)
    b_triangular = None
    if (include_ia
            and structs.nuisance.IA_MODEL == IA.IA_MODEL_TATT):
        b_triangular = basics.malloc2d(npair, nell)
        ia_cov.tatt_spectra_cov(radial, nell, ell, triangular, b_triangular)

    # Non-Limber: add exact-minus-matched separable linear spectra to every
    # row containing a lens field, at integer ell in [2,lmax]. Source-source
    # rows stay Limber. a_edges(0) is the far radial boundary of FFTLog.
    # (C lines 281-288)
    if nonlimber_lmax > 0:
        nonlimber_cov.apply_nonlimber_cov(radial, a_edges[0], nwindow, include_ia,
                                          nonlimber_lmax, nonlimber_nchi, nonlimber_chi_min,
                                          nell, ell, triangular)

    # --- 3. EXPAND THE FIELD-PAIR TRIANGLE FOR PYTHON ---

    # Store both triangles from the same computed number. This makes the
    # returned field matrix exactly symmetric, independent of thread count.
    # A default-constructed b_spectra is empty; without TATT it stays empty
    # and is returned as None below.
    # (C lines 290-300)
    b_spectra = np.zeros((0, 0, 0))
    if b_triangular is not None:
        b_spectra = np.empty((nell, nfield, nfield))  # set_size
    pair = 0

    # Visit the field pairs in the same i-major order that C used, so
    # triangular[pair] holds the spectrum of (first,second). The innermost
    # loop copies each multipole to (first,second) and to its mirror.
    # (C lines 302-317)
    for first in range(nfield):
        for second in range(first, nfield):
            for node in range(nell):
                spectra[node, first, second] = triangular[pair][node]
                spectra[node, second, first] = triangular[pair][node]
                if b_triangular is not None:
                    b_spectra[node, first, second] = b_triangular[pair][node]
                    b_spectra[node, second, first] = b_triangular[pair][node]
            pair += 1

    # free(triangular): nothing in Python (C line 319).
    triangular = None

    # Without TATT b_triangular is null, and free(nullptr) does nothing.
    # free(b_triangular): nothing in Python (C lines 321-322).
    b_triangular = None

    # --- 4. COPY THE INTEGRATION INPUTS BEFORE RELEASING THE SNAPSHOT ---

    # Geometry uses roles a, chi, f_K, dchi weight. Windows use density,
    # lensing/magnification and signed NLA roles, then field and radial node.
    # Distances and the dchi weight are in c/H0; windows are in (c/H0)^-1.
    # (C lines 324-342)
    geometry = np.zeros((4, radial.nnode))
    windows = np.zeros((3, nfield, radial.nnode))

    for node in range(radial.nnode):
        for role in range(4):
            geometry[role, node] = radial.geometry[role][node]
        for role in range(3):
            for field in range(nfield):
                windows[role, field, node] = \
                    radial.window[role][field][node]

    # All returned arrays now own their values independently of the C state.
    # These local Armadillo objects are not const, so CARMA moves their
    # storage into a heap object that the NumPy array owns through a
    # capsule, without copying the elements.
    # (C lines 344-357)
    result = {}
    result["spectra"] = np.asfortranarray(spectra)
    result["b_spectra"] = None
    if not b_spectra.size == 0:
        result["b_spectra"] = np.asfortranarray(b_spectra)
    result["geometry"] = np.asfortranarray(geometry)
    result["windows"] = np.asfortranarray(windows)
    result["nlens"] = radial.nlens
    result["nsource"] = radial.nsource

    # unique_ptr's cleanup as radial leaves scope (C lines 260-262, 358).
    spectra_cov.free_radial_cov(radial)
    radial = None
    return result


# Numeric notebook arguments have fixed ranks: columns for grids and
# matrices for tabulated functions. notebook_input_cov has already copied
# each NumPy argument into Armadillo; CARMA only exports the results. The
# calculations below use ordinary Armadillo indexing and ownership. These
# two helpers reject empty arrays and NaN or infinite entries.
# (C lines 362-366)
def vector_cov(values: np.ndarray, name: str) -> None:
    """Stop the program unless values is a nonempty column of finite numbers.

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::vector_cov (3ab49b0)

    Parameters:
        values: the column to check.
        name: the argument's name, for the message.
    Returns: nothing; an invalid column stops the program.
    """
    # `cosmolike/covariances/components_wrapper_cov.cpp`, suspected bug 1: the message names
    # covariance_limber_spectra_cpp, whichever wrapper called this helper.
    # The check (C lines 369-374).
    if (values.size == 0
            or not np.all(np.isfinite(values))):
        log.spdlog_critical("{}: {} must be a nonempty finite vector",
                            "covariance_limber_spectra_cpp", name)
        raise SystemExit(1)


def matrix_cov(values: np.ndarray, name: str) -> None:
    """Stop the program unless values is a nonempty matrix of finite numbers.

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::matrix_cov (3ab49b0)

    Parameters:
        values: the matrix to check.
        name: the argument's name, for the message.
    Returns: nothing; an invalid matrix stops the program.
    """
    # `cosmolike/covariances/components_wrapper_cov.cpp`, suspected bug 1: the message names
    # covariance_limber_spectra_cpp, whichever wrapper called this helper.
    # The check (C lines 379-384).
    if (values.size == 0
            or not np.all(np.isfinite(values))):
        log.spdlog_critical("{}: {} must be a nonempty finite matrix",
                            "covariance_limber_spectra_cpp", name)
        raise SystemExit(1)


# Supported GSL rules, stored or generated at preparation time, are
# accepted: 64 for low-level tests and the public accuracy ladder.
# (C lines 387-388)
def quadrature_cov(nquad: int) -> None:
    """Stop the program unless nquad is one of the tabulated Gauss-Legendre sizes (64, 96, 128, 256, ..., 8192).

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::quadrature_cov (3ab49b0)

    Parameters:
        nquad: the number of nodes.
    Returns: nothing; an unsupported size stops the program.
    """
    # `cosmolike/covariances/components_wrapper_cov.cpp`, suspected bug 1: the message names
    # covariance_limber_spectra_cpp, whichever wrapper called this helper.
    # The check (C lines 391-403).
    if (nquad != 64
            and nquad != 96
            and nquad != 128
            and nquad != 256
            and nquad != 512
            and nquad != 1024
            and nquad != 2048
            and nquad != 4096
            and nquad != 8192):
        log.spdlog_critical("{}: unsupported quadrature rule",
                            "covariance_limber_spectra_cpp")
        raise SystemExit(1)


# Angular-bin edges in radians: at least one bin, strictly increasing,
# inside [0,pi].
# (C lines 406-407)
def angles_cov(edges: np.ndarray) -> None:
    """Stop the program unless edges holds at least two angles inside [0, pi], strictly increasing.

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::angles_cov (3ab49b0)

    Parameters:
        edges: [nbin+1], the angular-bin edges in radians.
    Returns: nothing; invalid edges stop the program.
    """
    # `cosmolike/covariances/components_wrapper_cov.cpp`, suspected bug 1: the messages name
    # covariance_limber_spectra_cpp, whichever wrapper called this helper.
    # A finite column, at least two edges, inside [0,pi] (C lines 410-417).
    vector_cov(edges, "edges_rad")
    if (edges.size < 2
            or edges[0] < 0.0
            or edges[edges.size-1] > math.pi):
        log.spdlog_critical("{}: need at least two angle edges inside [0,pi]",
                            "covariance_limber_spectra_cpp")
        raise SystemExit(1)

    # Strictly increasing (C lines 418-424).
    for edge in range(1, edges.size):
        if edges[edge] <= edges[edge-1]:
            log.spdlog_critical("{}: angle edges must increase strictly",
                                "covariance_limber_spectra_cpp")
            raise SystemExit(1)


# Supply the same precomputed GSL rule to Python-prepared integrals as to
# the C radial, mass and angular kernels. Row 0 contains nodes on [-1,1];
# row 1 contains positive weights for integration over that interval.
# Python maps these onto its physical panels without generating another
# rule: on [lo,hi] the node x becomes (hi+lo)/2 + (hi-lo)/2 x and its
# weight is multiplied by (hi-lo)/2. The supported sizes all have at least
# 64 nodes. The arma::Mat [2,nquad] owns the copy, so releasing GSL's
# descriptor cannot invalidate the returned data.
# (C lines 427-434)
def covariance_integration_rule_cpp(nquad: int) -> np.ndarray:
    """Gauss-Legendre nodes and weights on [-1,1].

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_integration_rule_cpp
    (3ab49b0)

    Parameters:
        nquad: supported GSL rule size.
    Returns: [2, nquad], row 0 the nodes, row 1 the weights.
    """
    # The rule's size checked, its table built (C lines 439-441).
    quadrature_cov(nquad)
    output = np.zeros((2, nquad))
    rule = basics.malloc_gslint_glfixed(nquad)

    # Node and weight belong to the same column. They integrate a function
    # on [-1,1]; the caller supplies the map to its physical interval.
    # (C lines 443-450)
    for node in range(nquad):
        _, output[0, node], output[1, node] = gsl.gsl_integration_glfixed_point(
            -1.0, 1.0, node, output[0, node], output[1, node], rule)
    gsl.gsl_integration_glfixed_table_free(rule)
    return output


# ---------------------------------------------------------------------------
# Project supplied rows through a shared weighted sum.
#
# Every output is sum_node left[i,node]*weight[node]*right[j,node].
# For Gaussian covariance the nodes are multipoles. For density SSC they
# can instead be radial shells. In the latter case, using the same
# responses on both sides and positive weights preserves nonnegative
# variance. The caller can request a rectangular matrix subblock without
# changing the summation order. All parallel work remains in the C code.
#
# The C routine
# gaussian_project_cov forms left*weight once, then one dot product with
# each right row, always summing the nodes in increasing order.
# (C lines 453-468)
# ---------------------------------------------------------------------------
def covariance_project_cpp(left: np.ndarray, right: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """sum_n left[i,n] weight[n] right[j,n], through gaussian_project_cov.

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_project_cpp
    (3ab49b0)

    Parameters:
        left: [nleft,nnode], left operators.
        right: [nright,nnode], right rows.
        weight: [nnode], common integration weights.
    Returns: [nleft,nright], whose units are the product of the three inputs' units.
    """
    # The inputs checked (C lines 475-483).
    matrix_cov(left, "left")
    matrix_cov(right, "right")
    vector_cov(weight, "weight")
    if (left.shape[1] != weight.size
            or right.shape[1] != weight.size):
        log.spdlog_critical("{}: left/right columns must match weight length",
                            "covariance_project_cpp")
        raise SystemExit(1)

    # The output and the C workspaces (C lines 485-489).
    output = np.zeros((left.shape[0], right.shape[0]))
    left_c = basics.malloc2d(left.shape[0], weight.size)
    right_c = basics.malloc2d(right.shape[0], weight.size)
    scratch = basics.malloc2d(left.shape[0], weight.size)
    result = basics.malloc2d(left.shape[0], right.shape[0])

    # C sums along contiguous node rows. Copy by physical indices because
    # Armadillo stores columns contiguously; reinterpreting its memory
    # would silently interchange observables and integration nodes.
    # (C lines 491-503)
    for row in range(left.shape[0]):
        for node in range(weight.size):
            left_c[row][node] = left[row, node]
    for row in range(right.shape[0]):
        for node in range(weight.size):
            right_c[row][node] = right[row, node]

    # scratch receives left*weight once; C reuses it for every right row.
    # (C lines 505-507)
    gaussian_cov.gaussian_project_cov(left.shape[0], right.shape[0], weight.size,
                                      left_c, right_c, weight, scratch, result)

    # The result copied back (C lines 509-518).
    for row in range(left.shape[0]):
        for col in range(right.shape[0]):
            output[row, col] = result[row][col]
    # free(left_c), free(right_c), free(scratch), free(result): nothing in Python.
    left_c = None
    right_c = None
    scratch = None
    result = None
    return output


# ---------------------------------------------------------------------------
# Gaussian covariance of two spectra C_AB and C_CD at each multipole.
#
# The four rows are the AC, BD, AD and BC pairings of an AB-by-CD block.
# Noise is supplied separately so real-space calculations can replace the
# pure noise product by the analytic number of available galaxy pairs.
# The C routine gaussian_wick_cov evaluates, at ell = ell_min+index,
#
#   G(ell) = [(C_AC+N_AC)(C_BD+N_BD) + (C_AD+N_AD)(C_BC+N_BC)]
#            / [(2 ell+1) fsky],
#
# counting the 2 ell+1 modes of each multipole within the fraction fsky
# of the sky. include_noise_noise=false omits the N*N products. N is in
# steradians: 1/n or sigma_e^2/n, with n per steradian.
# (C lines 521-536)
# ---------------------------------------------------------------------------
def covariance_gaussian_wick_cpp(cross_spectra: np.ndarray, cross_noise: np.ndarray, ell_min: int, fsky: float,
                                 include_noise_noise: bool) -> np.ndarray:
    """G(ell) of one AB, CD block through gaussian_wick_cov.

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_gaussian_wick_cpp
    (3ab49b0)

    Parameters:
        cross_spectra: [4,nell], signal only.
        cross_noise: [4], matching white noise, sr.
        ell_min: first consecutive integer multipole.
        fsky: survey area / (4*pi).
        include_noise_noise: retain the pure noise product.
    Returns: [nell], in the squared units of the spectra.
    """
    # The inputs checked (C lines 545-556).
    matrix_cov(cross_spectra, "cross_spectra")
    vector_cov(cross_noise, "cross_noise")
    if (cross_spectra.shape[0] != 4
            or cross_noise.size != 4
            or ell_min < 0
            or not math.isfinite(fsky)
            or fsky <= 0.0
            or fsky > 1.0):
        log.spdlog_critical("{}: need four pairings, ell_min>=0 and 0<fsky<=1",
                            "covariance_gaussian_wick_cpp")
        raise SystemExit(1)

    # The output and the C workspace (C lines 558-559).
    output = np.zeros(cross_spectra.shape[1])
    spectra = basics.malloc2d(4, output.size)

    # Each C row is one Wick pairing, with multipole varying within it.
    # (C lines 561-570)
    for pair in range(4):
        for ell in range(output.size):
            spectra[pair][ell] = cross_spectra[pair, ell]
    gaussian_cov.gaussian_wick_cov(ell_min, output.size, fsky, spectra,
                                   cross_noise, include_noise_noise, output)
    # free(spectra): nothing in Python.
    spectra = None
    return output


# ---------------------------------------------------------------------------
# Bin-averaged full-sky operators of the four real-space estimators.
#
# A correlation is X(theta) = sum_ell (2 ell+1)/(4 pi) d_ell(theta) C_ell,
# with spin kernels d^ell_(2,2), d^ell_(2,-2), d^ell_(2,0) and d^ell_(0,0)
# for xi+, xi-, gamma_t and w. realspace_operator_cov averages each kernel
# over the area of every angular bin, using Gauss-Legendre panels and the
# Jacobi-polynomial recursion, and builds all four estimators together.
# The notebook cube exposes probe, angular bin and multipole as separate
# axes: a dimensionless arma::Cube [4,nbin,ell_max+1] for xi+, xi-,
# gamma_t, w and ell = 0..ell_max; spin rows vanish for ell < 2. These
# operators act on unit-normalized observed-shear spectra; operators_cov.c
# gives the conversion of each source leg from the core C_ell convention.
# (C lines 573-586)
# ---------------------------------------------------------------------------
def covariance_realspace_operator_cpp(edges_rad: np.ndarray, ell_max: int, nquad: int) -> np.ndarray:
    """The [4, nbin, ell_max+1] real-space operators through realspace_operator_cov.

    Translates:
    cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_realspace_operator_cpp (3ab49b0)

    Parameters:
        edges_rad: angular-bin boundaries in radians.
        ell_max: last integer multipole, inclusive.
        nquad: integration nodes per angular bin.
    Returns: [4, nbin, ell_max+1], dimensionless: xi+, xi-, gamma_t, w.
    """
    # The inputs checked (C lines 593-599).
    angles_cov(edges_rad)
    quadrature_cov(nquad)
    if ell_max < 2:
        log.spdlog_critical("{}: ell_max must be at least 2",
                            "covariance_realspace_operator_cpp")
        raise SystemExit(1)

    # The operators, in C's combined rows (C lines 600-603).
    nbin = edges_rad.size-1
    output = np.zeros((4, nbin, ell_max+1))
    kernels = basics.malloc2d(4*nbin, ell_max+1)
    operators_cov.realspace_operator_cov(nbin, edges_rad, ell_max, nquad, kernels)

    # The C batch combines probe and angular bin into one row index.
    # Expose them as separate notebook axes so each spin kernel is visible.
    # (C lines 605-615)
    for probe in range(4):
        for bin in range(nbin):
            for ell in range(ell_max+1):
                output[probe, bin, ell] = kernels[probe*nbin+bin][ell]
    # free(kernels): nothing in Python.
    kernels = None
    return output


# ---------------------------------------------------------------------------
# Mode-weighted Fourier band operator.
#
# Each integer multipole carries 2 ell+1 modes, so an unbiased band average
# is C_band = sum_(ell=first)^last (2 ell+1) C_ell / N_band with
# N_band = (last+1)^2 - first^2. bandpower_operator_cov writes these
# weights; the result is a dimensionless arma::Mat [nband,nell] whose
# column c is the multipole ell_min+c, zero outside each band. Bounds are
# inclusive absolute multipoles; bands may overlap.
# (C lines 618-627)
# ---------------------------------------------------------------------------
def covariance_bandpower_operator_cpp(first: np.ndarray, last: np.ndarray, ell_min: int, nell: int) -> np.ndarray:
    """The [nband, nell] band weights through bandpower_operator_cov.

    Translates:
    cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_bandpower_operator_cpp (3ab49b0)

    Parameters:
        first: [nband] (int32), inclusive lower multipole of each band.
        last: [nband] (int32), inclusive upper multipole.
        ell_min: first multipole of the shared output grid.
        nell: number of consecutive output multipoles.
    Returns: [nband, nell], dimensionless.
    """
    # The inputs checked (C lines 635-651).
    if (first.size < 1
            or first.size != last.size
            or ell_min < 0
            or nell < 1):
        log.spdlog_critical("{}: need equal 1D band bounds and a valid ell grid",
                            "covariance_bandpower_operator_cpp")
        raise SystemExit(1)
    for band in range(first.size):
        if (first[band] < ell_min
                or last[band] < first[band]
                or last[band] >= ell_min+nell):
            log.spdlog_critical("{}: band bounds must lie inside the ell grid",
                                "covariance_bandpower_operator_cpp")
            raise SystemExit(1)

    # The weights (C lines 653-656).
    output = np.zeros((first.size, nell))
    kernels = basics.malloc2d(first.size, nell)
    operators_cov.bandpower_operator_cov(first.size, ell_min, nell, first,
                                         last, kernels)

    # Rows label measured bands; columns retain the shared integer ell grid.
    # (C lines 658-665)
    for band in range(first.size):
        for ell in range(nell):
            output[band, ell] = kernels[band][ell]
    # free(kernels): nothing in Python.
    kernels = None
    return output


# ---------------------------------------------------------------------------
# Pure real-space noise of two estimators in the same angular bin.
#
# White noise correlates only repeated catalogs. For w_AB and w_CD the C
# routine gaussian_noise_pair_cov returns
#
#   (delta_AC delta_BD + delta_AD delta_BC) N_A N_B / pair_area.
#
# xi+ with xi+, or xi- with xi-, doubles this (two shear components);
# gamma_t with gamma_t keeps only the direct term delta_AC delta_BD; and
# different estimators, including xi+ with xi-, share no pure noise. N_A
# and N_B are in steradians and pair_area_sr2, the ordered-pair area of
# the bin, is in sr^2, so the returned covariance entry is dimensionless.
# (C lines 668-681)
# ---------------------------------------------------------------------------
def covariance_noise_pair_cpp(probe_left: int, probe_right: int, fields: np.ndarray, noise_ab: np.ndarray,
                              pair_area_sr2: float) -> float:
    """One pure-noise entry through gaussian_noise_pair_cov.

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_noise_pair_cpp
    (3ab49b0)

    Parameters:
        probe_left: xi+, xi-, gamma_t, w: 0,1,2,3.
        probe_right: right estimator in the same convention.
        fields: [4] (int32), A,B,C,D global catalog indices.
        noise_ab: [2], white noise of A and B, sr.
        pair_area_sr2: ordered-pair area of the bin, sr^2.
    Returns: the covariance entry, dimensionless.
    """
    # The inputs checked (C lines 690-715).
    vector_cov(noise_ab, "noise_ab")
    if (fields.size != 4
            or noise_ab.size != 2
            or probe_left < 0
            or probe_left > 3
            or probe_right < 0
            or probe_right > 3
            or not math.isfinite(pair_area_sr2)
            or pair_area_sr2 <= 0.0):
        log.spdlog_critical("{}: invalid estimator, catalog or pair-area input",
                            "covariance_noise_pair_cpp")
        raise SystemExit(1)
    for index in range(4):
        if fields[index] < 0:
            log.spdlog_critical("{}: catalog indices must be nonnegative",
                                "covariance_noise_pair_cpp")
            raise SystemExit(1)
    if (noise_ab[0] < 0.0
            or noise_ab[1] < 0.0):
        log.spdlog_critical("{}: noise powers must be nonnegative",
                            "covariance_noise_pair_cpp")
        raise SystemExit(1)

    # The noise entry (C lines 716-718).
    return gaussian_cov.gaussian_noise_pair_cov(gaussian_cov.probe_cov(probe_left),
                                                gaussian_cov.probe_cov(probe_right), fields, noise_ab,
                                                pair_area_sr2)


# A raw mask power is nonnegative and keeps C0=area^2/(4*pi). Checking
# that convention here, to a relative tolerance of 1e-8, prevents
# interpreting a normalized mask as raw.
# (C lines 722-724)
def raw_mask_cov(mask: np.ndarray, area: float) -> None:
    """Stop the program unless mask is a raw mask power, nonnegative with C0 = area^2/(4 pi), and area is in
    (0, 4 pi].

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::raw_mask_cov (3ab49b0)

    Parameters:
        mask: [nmask], the raw mask power from L=0.
        area: the footprint area, sr.
    Returns: nothing; an invalid mask or area stops the program.
    """
    # `cosmolike/covariances/components_wrapper_cov.cpp`, suspected bug 1: the messages name covariance_noise_pair_cpp,
    # also when the mask pair area or the SSC variance called this helper.
    # A finite column, an area in (0,4*pi], nonnegative powers (C lines 727-739).
    vector_cov(mask, "mask_cl")
    if (not math.isfinite(area)
            or area <= 0.0
            or area > 4.0*math.pi):
        log.spdlog_critical("{}: area_sr must lie in (0,4*pi]", "covariance_noise_pair_cpp")
        raise SystemExit(1)
    for ell in range(mask.size):
        if mask[ell] < 0.0:
            log.spdlog_critical("{}: mask_cl must be nonnegative", "covariance_noise_pair_cpp")
            raise SystemExit(1)

    # The monopole's convention (C lines 740-745).
    monopole = area*area/(4.0*math.pi)
    if abs(mask[0]/monopole-1.0) > 1.e-8:
        log.spdlog_critical("{}: raw mask C0 must equal area_sr^2/(4*pi)",
                            "covariance_noise_pair_cpp")
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Ordered-pair area of each angular bin inside one common binary footprint.
#
# n_A n_B A_pair is the expected number of ordered pairs in a bin, which
# sets the pure real-space noise. With the raw mask spectrum C_L^W, the C
# routine mask_pair_area_cov evaluates
#
#   A_pair = 8 pi^2 Delta_x sum_L C_L^W K_bin,L,
#
# where Delta_x = cos(theta_low) - cos(theta_high) and K_bin,L are the w
# operator rows of covariance_realspace_operator_cpp with ell_max =
# nmask-1, including (2L+1)/(4 pi). The mask monopole and dipole are kept:
# they describe the footprint, not the signal.
# (C lines 748-762)
# ---------------------------------------------------------------------------
def covariance_mask_pair_area_cpp(edges_rad: np.ndarray, mask_cl: np.ndarray, area_sr: float,
                                  scalar_kernel: np.ndarray) -> np.ndarray:
    """Pair areas per angular bin through mask_pair_area_cov.

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_mask_pair_area_cpp
    (3ab49b0)

    Parameters:
        edges_rad: [nbin+1], angular-bin edges in radians.
        mask_cl: raw footprint spectrum, L=0 onward.
        area_sr: footprint area, sr.
        scalar_kernel: [nbin,nmask], w operator rows.
    Returns: [nbin], in sr^2.
    """
    # The inputs checked (C lines 770-778).
    angles_cov(edges_rad)
    raw_mask_cov(mask_cl, area_sr)
    matrix_cov(scalar_kernel, "scalar_kernel")
    if (scalar_kernel.shape[0] != edges_rad.size-1
            or scalar_kernel.shape[1] != mask_cl.size):
        log.spdlog_critical("{}: scalar_kernel must have shape [nbin,nmask]",
                            "covariance_mask_pair_area_cpp")
        raise SystemExit(1)

    # C reads one contiguous row of mask multipoles per angular bin.
    # (C lines 780-791)
    output = np.zeros(edges_rad.size-1)
    kernels = basics.malloc2d(output.size, mask_cl.size)
    for bin in range(output.size):
        for ell in range(mask_cl.size):
            kernels[bin][ell] = scalar_kernel[bin, ell]
    mask_cov.mask_pair_area_cov(output.size, mask_cl.size, area_sr,
                                edges_rad, mask_cl, kernels, output)
    # free(kernels): nothing in Python.
    kernels = None
    return output


# ---------------------------------------------------------------------------
# Long-mode background strength of each radial shell for SSC.
#
# The output describes the background power of a radial shell in the
# long-mode Limber approximation. It has units of length; the radial
# quadrature weight is applied later when the observable responses meet.
# The C routine ssc_mask_variance_cov sums the footprint's angular modes,
#
#   sigma_b^2(chi) = sum_L (2L+1) C_L^W P_lin((L+1/2)/f_K, a)
#                    / (area_sr^2 f_K^2),
#
# with mask_cl an arma::Col [nmask] of raw C_L^W from L=0, distance an
# arma::Col [nnode] of f_K, and power an arma::Mat [nnode,nmask] of P_lin
# at k=(L+1/2)/f_K and the shell's a. The result is an arma::Col [nnode]
# in the length unit of distance (c/H0), not a dimensionless variance.
# (C lines 794-809)
# ---------------------------------------------------------------------------
def covariance_ssc_mask_variance_cpp(mask_cl: np.ndarray, area_sr: float, distance: np.ndarray,
                                     power: np.ndarray) -> np.ndarray:
    """sigma_b^2(chi) through ssc_mask_variance_cov.

    Translates:
    cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_ssc_mask_variance_cpp (3ab49b0)

    Parameters:
        mask_cl: raw footprint spectrum.
        area_sr: footprint area in steradians.
        distance: positive transverse distances, c/H0.
        power: [nnode,nmask], linear power, (c/H0)^3.
    Returns: [nnode], in c/H0.
    """
    # The inputs checked (C lines 817-832).
    raw_mask_cov(mask_cl, area_sr)
    vector_cov(distance, "distance")
    matrix_cov(power, "power")
    if (power.shape[0] != distance.size
            or power.shape[1] != mask_cl.size):
        log.spdlog_critical("{}: power must have shape [nnode,nmask]",
                            "covariance_ssc_mask_variance_cpp")
        raise SystemExit(1)
    for node in range(distance.size):
        if distance[node] <= 0.0:
            log.spdlog_critical("{}: distance must be positive",
                                "covariance_ssc_mask_variance_cpp")
            raise SystemExit(1)

    # C reads one contiguous row of mask multipoles per radial shell.
    # (C lines 834-845)
    output = np.zeros(distance.size)
    powers = basics.malloc2d(distance.size, mask_cl.size)
    for node in range(distance.size):
        for ell in range(mask_cl.size):
            powers[node][ell] = power[node, ell]
    ssc_cov.ssc_mask_variance_cov(distance.size, mask_cl.size, area_sr,
                                  mask_cl, distance, powers, output)
    # free(powers): nothing in Python.
    powers = None
    return output


# ---------------------------------------------------------------------------
# Radial SSC response of projected spectra.
#
# Each row describes one observable at one multipole. Its shell response
# includes the change of matter clustering and, when present, the change
# in the catalog mean used to define observed galaxy density. With
# D = dP/d(delta_b), the C routine ssc_shell_response_cov returns
#
#   Phi(row,chi) = W_A W_B D((ell+1/2)/f_K)/f_K^2 - (U_A+U_B) C_AB(ell),
#
# so that delta C_AB = integral dchi Phi delta_b(chi). Inputs: distance
# arma::Col [nnode] (f_K, c/H0); signal arma::Col [nrow], the full C_AB
# of each row; pair_window, mean_window and power_response arma::Mat
# [nrow,nnode] in (c/H0)^-2, (c/H0)^-1 and (c/H0)^3. pair_window includes
# the spin convention of the spectra; mean_window is zero for a field not
# normalized by its catalog mean. The result is an arma::Mat [nrow,nnode]
# in (c/H0)^-1.
# (C lines 848-865)
# ---------------------------------------------------------------------------
def covariance_ssc_shell_response_cpp(distance: np.ndarray, signal: np.ndarray, pair_window: np.ndarray,
                                      mean_window: np.ndarray, power_response: np.ndarray) -> np.ndarray:
    """Phi(chi) through ssc_shell_response_cov.

    Translates:
    cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_ssc_shell_response_cpp (3ab49b0)

    Parameters:
        distance: [nnode], transverse distances.
        signal: [nrow], full projected spectra.
        pair_window: [nrow,nnode], W_A*W_B.
        mean_window: [nrow,nnode], U_A+U_B.
        power_response: [nrow,nnode], dP/d(delta_b).
    Returns: [nrow,nnode], in (c/H0)^-1.
    """
    # The inputs checked (C lines 874-898).
    vector_cov(distance, "distance")
    vector_cov(signal, "signal")
    matrix_cov(pair_window, "pair_window")
    matrix_cov(mean_window, "mean_window")
    matrix_cov(power_response, "power_response")
    nrow = signal.size
    nnode = distance.size

    if (pair_window.shape[0] != nrow
            or mean_window.shape[0] != nrow
            or power_response.shape[0] != nrow
            or pair_window.shape[1] != nnode
            or mean_window.shape[1] != nnode
            or power_response.shape[1] != nnode):
        log.spdlog_critical("{}: response inputs must have shape [nrow,nnode]",
                            "covariance_ssc_shell_response_cpp")
        raise SystemExit(1)
    for node in range(nnode):
        if distance[node] <= 0.0:
            log.spdlog_critical("{}: distance must be positive",
                                "covariance_ssc_shell_response_cpp")
            raise SystemExit(1)

    # The output and the C workspace (C lines 900-901).
    output = np.zeros((nrow, nnode))
    work = basics.malloc3d(4, nrow, nnode)

    # Group the three supplied functions and the C result in one workspace.
    # Their rows refer to the same observable and radial shell throughout.
    # (C lines 903-913)
    for row in range(nrow):
        for node in range(nnode):
            work[0][row][node] = pair_window[row, node]
            work[1][row][node] = mean_window[row, node]
            work[2][row][node] = power_response[row, node]
    ssc_cov.ssc_shell_response_cov(nrow, nnode, distance, signal,
                                   work[0], work[1], work[2], work[3])

    # The result copied back (C lines 915-921).
    for row in range(nrow):
        for node in range(nnode):
            output[row, node] = work[3][row][node]
    # free(work): nothing in Python.
    work = None
    return output


# ---------------------------------------------------------------------------
# Halo-model mass moments of the cold-matter-plus-baryon (cb) field.
#
# The C routine halo_moments_cov integrates, on the supplied mass panels,
#
#   I_mu^beta(k1..k_mu; a) = integral dlnM (dn/dlnM) b_beta
#                            (M/rho_cb)^mu u(k1|M) ... u(k_mu|M),
#
# with b_0 = 1 and b_1 the linear halo bias; halo_cov.c derives it and
# cites its sources. I11 receives the low-mass completion that gives
# I11(k->0) = 1.
#
# Return the one-profile moment and the five pair moments as a matrix and
# a cube. A response slope may need I11 alone; pair_moments=false omits
# the pair integration and returns None as the second tuple member.
# (C lines 924-939)
# ---------------------------------------------------------------------------
def covariance_halo_moments_cpp(a: np.ndarray, k: np.ndarray, lnm_edges: np.ndarray, nquad: int,
                                pair_moments: bool) -> tuple:
    """I11 and the five pair moments through halo_moments_cov.

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_halo_moments_cpp
    (3ab49b0)

    Parameters:
        a: [na], scale factors.
        k: [na,nk], inverse c/H0.
        lnm_edges: ln(M/[Msun/h]) mass-panel edges.
        nquad: Gauss-Legendre mass nodes per panel.
        pair_moments: also compute the five pair-moment roles.
    Returns (C lines 940-943):
        Tuple: I11 arma::Mat [na,nk], dimensionless; moments arma::Cube
        [5,na,nk(nk+1)/2] with roles I02(K,Q), I12(K,Q), I13(K,Q,Q),
        I13(K,K,Q) and I04(K,K,Q,Q), in (c/H0)^3, ^3, ^6, ^6, ^9. Its last axis
        lists the k pairs (0,0),(0,1),...,(1,1),... of each row of k.
        The moments are None when pair_moments is false.
    """
    # The shapes checked (C lines 953-962).
    vector_cov(a, "a")
    matrix_cov(k, "k")
    vector_cov(lnm_edges, "lnm_edges")
    quadrature_cov(nquad)
    if (k.shape[0] != a.size
            or lnm_edges.size < 2):
        log.spdlog_critical("{}: k needs na rows and lnm_edges needs two edges",
                            "covariance_halo_moments_cpp")
        raise SystemExit(1)

    # The C routine reads the linear power, growth, sigma(M) and NFW
    # profile tables: a must lie in their initialized range [a_min,1), k is
    # nonnegative (k=0 is the large-scale limit, u=1), and the mass panels
    # increase inside [halo_sigma_min, halo_m[RANGE_MAX]].
    # (C lines 964-999)
    if (structs.cosmology.lnPL is None
            or structs.cosmology.G is None
            or structs.like.halo_model[3] != halo.HALO_PROFILE_NFW):
        log.spdlog_critical("{}: initialize cosmology and NFW halo profiles",
                            "covariance_halo_moments_cpp")
        raise SystemExit(1)
    for row in range(a.size):
        if (a[row] < structs.limits.a_min
                or a[row] >= 1.0):
            log.spdlog_critical("{}: a must lie in the initialized halo range",
                                "covariance_halo_moments_cpp")
            raise SystemExit(1)
    for index in range(k.size):
        # k(index) is Armadillo's linear (column-major) index.
        if k.ravel(order="F")[index] < 0.0:
            log.spdlog_critical("{}: halo wavenumbers must be nonnegative",
                                "covariance_halo_moments_cpp")
            raise SystemExit(1)
    for edge in range(lnm_edges.size):
        if (lnm_edges[edge] < math.log(structs.limits.halo_sigma_min)
                or lnm_edges[edge] > math.log(structs.limits.halo_m[structs.RANGE_MAX])
                or (edge > 0
                    and lnm_edges[edge] <= lnm_edges[edge-1])):
            log.spdlog_critical("{}: mass edges must increase inside halo limits",
                                "covariance_halo_moments_cpp")
            raise SystemExit(1)

    # The outputs and the C workspaces (C lines 1001-1011).
    na = a.size
    nk = k.shape[1]
    npair = nk*(nk+1)//2
    i11 = np.zeros((na, nk))
    moments = np.zeros((0, 0, 0))
    pairs = None  # omitted when only I11 is requested
    if pair_moments:
        moments = np.empty((5, na, npair))  # set_size
        pairs = basics.malloc3d(5, na, npair)
    work = basics.malloc3d(2, na, nk)

    # Work role 0 contains the requested k values; role 1 receives I11.
    # The five pair moments use a separate triangular k-pair axis.
    # (C lines 1013-1021)
    for row in range(na):
        for mode in range(nk):
            work[0][row][mode] = k[row, mode]
    halo_cov.halo_moments_cov(na, a, nk, work[0], lnm_edges.size-1,
                              lnm_edges, nquad, work[1], pairs)

    # The results copied back (C lines 1023-1038).
    for row in range(na):
        for mode in range(nk):
            i11[row, mode] = work[1][row][mode]
    if pair_moments:
        for role in range(5):
            for row in range(na):
                for pair in range(npair):
                    moments[role, row, pair] = pairs[role][row][pair]
        # free(pairs): nothing in Python.
        pairs = None
    # free(work): nothing in Python.
    work = None

    # make_tuple builds the Python tuple (I11, moments), with None in place
    # of the moments when only I11 was requested.
    # (C lines 1040-1045)
    if not pair_moments:
        return (np.asfortranarray(i11), None)
    return (np.asfortranarray(i11), np.asfortranarray(moments))


# ---------------------------------------------------------------------------
# Matter power spectrum at one scale factor on a caller-chosen k grid.
#
# Read one vector or a matrix of physical wavenumbers at a shared a.
# Matrix rows are independent integration batches distributed by C over
# OpenMP workers; a vector is a single row, read in order by one worker.
# The C routine power_rows_cov calls the core readers: linear selects the
# linear total-matter p_lin(k,a), otherwise the configured nonlinear
# Pdelta(k,a). k is an arma::Mat in (c/H0)^-1; the result is an arma::Mat
# of the same shape in (c/H0)^3. The k grid belongs to the caller; no
# Ntable setting changes.
# (C lines 1048-1059)
# ---------------------------------------------------------------------------
def covariance_power_cpp(a: float, k: np.ndarray, linear: bool) -> np.ndarray:
    """P(k,a) for a matrix of k through power_rows_cov, rows in parallel.

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_power_cpp (3ab49b0)

    Parameters:
        a: scale factor inside the initialized range.
        k: physical wavenumbers in inverse c/H0.
        linear: linear total-matter P or the configured Pdelta.
    Returns: P, the shape of k, in (c/H0)^3.
    """
    # The inputs checked (C lines 1066-1083).
    matrix_cov(k, "k")
    if (not math.isfinite(a)
            or a < structs.limits.a_min
            or a >= 1.0
            or structs.cosmology.lnPL is None
            or (not linear
                and structs.cosmology.lnP is None)):
        log.spdlog_critical("{}: initialize power tables and use a_min<=a<1",
                            "covariance_power_cpp")
        raise SystemExit(1)
    for index in range(k.size):
        # k(index) is Armadillo's linear (column-major) index.
        if k.ravel(order="F")[index] <= 0.0:
            log.spdlog_critical("{}: power wavenumbers must be positive",
                                "covariance_power_cpp")
            raise SystemExit(1)

    # Workspace role 0 holds the wavenumbers and role 1 receives the power;
    # each row is contiguous, as the C reader requires.
    # (C lines 1085-1101)
    output = np.zeros((k.shape[0], k.shape[1]))
    work = basics.malloc3d(2, k.shape[0], k.shape[1])
    for row in range(k.shape[0]):
        for col in range(k.shape[1]):
            work[0][row][col] = k[row, col]
    spectra_cov.power_rows_cov(a, k.shape[0], k.shape[1], work[0], linear, work[1])
    for row in range(k.shape[0]):
        for col in range(k.shape[1]):
            output[row, col] = work[1][row][col]
    # free(work): nothing in Python.
    work = None
    return output


# A column vector is one requested k grid. Transpose it into a one-row
# matrix, reuse the same validation and core batch as the matrix
# overload, then return that single row as an arma::Col [nk], (c/H0)^3.
# (C lines 1105-1107)
def covariance_power_vector_cpp(a: float, k: np.ndarray, linear: bool) -> np.ndarray:
    """P(k,a) for a k vector, as a one-row matrix through covariance_power_cpp.

    Translates:
    cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_power_vector_cpp (3ab49b0)

    Parameters:
        a: scale factor.
        k: wavenumbers in inverse c/H0.
        linear: linear or configured nonlinear power.
    Returns: [nk], in (c/H0)^3.
    """
    # The column as a one-row matrix, and its row back as a column (C lines 1114-1116).
    grid = k.reshape(1, k.size).copy()  # k.t()
    power = covariance_power_cpp(a, grid, linear)
    return power[0, :].copy()  # power.row(0).t()


# ---------------------------------------------------------------------------
# Linear power for a matrix of base-10 log wavenumbers plus one shift.
#
# The connected-covariance angle grid keeps the same log wavenumbers at
# every radial shell; only the scalar shift -log10(f_K) changes with the
# shell. This wrapper reaches linear_power_logk_rows_cov, which skips the
# per-sample log10 of the standard reader (spectra_cov.h documents the
# mechanism). The result is NOT bitwise the standard reader at
# k = 10^(log10k+shift): the shifted sum rounds differently in the last
# bits. log10k is an arma::Mat of finite values of either sign; the
# result has its shape, in (c/H0)^3.
# (C lines 1120-1131)
# ---------------------------------------------------------------------------
def covariance_power_logk_cpp(a: float, log10k: np.ndarray, shift: float) -> np.ndarray:
    """Linear power at k = 10^(log10k + shift) through linear_power_logk_rows_cov.

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_power_logk_cpp
    (3ab49b0)

    Parameters:
        a: scale factor.
        log10k: base-10 logs before the shift.
        shift: common addend to every sample.
    Returns: P, the shape of log10k, in (c/H0)^3.
    """
    # The inputs checked (C lines 1138-1147).
    matrix_cov(log10k, "log10k")
    if (not math.isfinite(a)
            or a < structs.limits.a_min
            or a >= 1.0
            or not math.isfinite(shift)
            or structs.cosmology.lnPL is None):
        log.spdlog_critical("{}: initialize power tables and use a_min<=a<1",
                            "covariance_power_logk_cpp")
        raise SystemExit(1)

    # Workspace role 0 holds the log wavenumbers and role 1 receives the
    # power; each row is contiguous, as the C reader requires.
    # (C lines 1149-1166)
    output = np.zeros((log10k.shape[0], log10k.shape[1]))
    work = basics.malloc3d(2, log10k.shape[0], log10k.shape[1])
    for row in range(log10k.shape[0]):
        for col in range(log10k.shape[1]):
            work[0][row][col] = log10k[row, col]
    spectra_cov.linear_power_logk_rows_cov(a, log10k.shape[0], log10k.shape[1], work[0],
                                           shift, work[1])
    for row in range(log10k.shape[0]):
        for col in range(log10k.shape[1]):
            output[row, col] = work[1][row][col]
    # free(work): nothing in Python.
    work = None
    return output


# ---------------------------------------------------------------------------
# Tree-level averages fed by the log-domain reader, block by block.
#
# Bit-for-bit covariance_power_logk_cpp followed by
# covariance_tree_averages_cpp, but the npair x nangle power table never
# exists in full: tree_averages_logk_cov (spectra_cov.c, whose header
# carries the full argument) evaluates one even block of pairs at a time
# into a cache-resident buffer. log10s is the run-constant [npair,nangle]
# base-10 log of the internal momenta and shift is -log10(f_K); the
# result is an arma::Mat [3,npair] with rows AvgP, AvgB, AvgT.
# (C lines 1170-1180)
# ---------------------------------------------------------------------------
def covariance_tree_averages_logk_cpp(k: np.ndarray, pk: np.ndarray, corner: np.ndarray, weight: np.ndarray,
                                      a: float, log10s: np.ndarray, shift: float) -> np.ndarray:
    """The tree-level angular averages with the power read in the log domain, through tree_averages_logk_cov.

    Translates:
    cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_tree_averages_logk_cpp
    (3ab49b0)

    Parameters:
        k: [2,npair], positive K and Q.
        pk: [2,npair], matching linear power.
        corner: [nangle], stable 1+cos(theta).
        weight: [nangle], normalized dtheta/pi weights.
        a: scale factor of the shell.
        log10s: [npair,nangle], logs before shift.
        shift: common addend to every sample.
    Returns: [3,npair], rows AvgP, AvgB, AvgT.
    """
    # The shapes checked (C lines 1191-1205).
    matrix_cov(k, "k")
    matrix_cov(pk, "pk")
    matrix_cov(log10s, "log10s")
    vector_cov(corner, "corner")
    vector_cov(weight, "weight")
    if (k.shape[0] != 2
            or pk.shape[0] != 2
            or pk.shape[1] != k.shape[1]
            or log10s.shape[0] != k.shape[1]
            or log10s.shape[1] != corner.size
            or corner.size != weight.size):
        log.spdlog_critical("{}: tree input pair and angle dimensions disagree",
                            "covariance_tree_averages_logk_cpp")
        raise SystemExit(1)

    # The scale factor, the shift, and the power tables (C lines 1206-1214).
    if (not math.isfinite(a)
            or a < structs.limits.a_min
            or a >= 1.0
            or not math.isfinite(shift)
            or structs.cosmology.lnPL is None):
        log.spdlog_critical("{}: initialize power tables and use a_min<=a<1",
                            "covariance_tree_averages_logk_cpp")
        raise SystemExit(1)

    # Positive wavenumbers (C lines 1215-1221).
    for point in range(k.size):
        # k(point) is Armadillo's linear (column-major) index.
        if k.ravel(order="F")[point] <= 0.0:
            log.spdlog_critical("{}: tree wavenumbers must be positive",
                                "covariance_tree_averages_logk_cpp")
            raise SystemExit(1)

    # The angular nodes and weights, the weights summing to one (C lines 1222-1237).
    normalization = 0.0
    for node in range(corner.size):
        if (corner[node] <= 0.0
                or corner[node] > 2.0
                or weight[node] <= 0.0):
            log.spdlog_critical("{}: need 0<corner<=2 and positive weights",
                                "covariance_tree_averages_logk_cpp")
            raise SystemExit(1)
        normalization += weight[node]
    if abs(normalization-1.0) > 1.e-10:
        log.spdlog_critical("{}: angular weights must sum to one",
                            "covariance_tree_averages_logk_cpp")
        raise SystemExit(1)

    # Contiguous copies for the C driver: pair inputs, the log table and
    # the three output rows. The copies are the notebook wrapper's known
    # exploration overhead; the production binding borrows instead.
    # (C lines 1239-1260)
    npair = k.shape[1]
    nangle = corner.size
    pair_inputs = basics.malloc2d(4, npair)
    logs = basics.malloc2d(npair, nangle)
    averages = basics.malloc2d(3, npair)
    for pair in range(npair):
        pair_inputs[0][pair] = k[0, pair]
        pair_inputs[1][pair] = k[1, pair]
        pair_inputs[2][pair] = pk[0, pair]
        pair_inputs[3][pair] = pk[1, pair]
        for node in range(nangle):
            logs[pair][node] = log10s[pair, node]
    k_rows = [pair_inputs[0], pair_inputs[1]]
    pk_rows = [pair_inputs[2], pair_inputs[3]]
    spectra_cov.tree_averages_logk_cov(npair, nangle, k_rows, pk_rows,
                                       corner, weight, a,
                                       logs, shift, averages)

    # The averages copied back (C lines 1262-1271).
    output = np.zeros((3, npair))
    for role in range(3):
        for pair in range(npair):
            output[role, pair] = averages[role][pair]
    # free(pair_inputs), free(logs), free(averages): nothing in Python.
    pair_inputs = None
    logs = None
    averages = None
    return output


# ---------------------------------------------------------------------------
# Planar tree-level averages used by the halo trispectrum.
#
# For each pair of wavenumber magnitudes K and Q, the C routine
# tree_averages_cov averages over the angle theta between k and q, with
# weights for integral dtheta/pi, the tree-level quantities
# AvgP = <P_lin(|k+q|)>, AvgB and AvgT built from the F2 and F3 kernels.
# corner = 1+cos(theta) avoids cancellation near theta = pi.
# The angular rule and its power samples are supplied together. The
# arrays must describe the same K,Q pairs and the same angular nodes;
# otherwise the cancellations between perturbation diagrams are lost.
#
# Arrays: k and pk arma::Mat [2,npair] (K,Q in (c/H0)^-1; P_lin(K),
# P_lin(Q) in (c/H0)^3); corner and weight arma::Col [nangle]; ps
# arma::Mat [npair,nangle], P_lin(|k+q|).
# (C lines 1274-1290)
# ---------------------------------------------------------------------------
def covariance_tree_averages_cpp(k: np.ndarray, pk: np.ndarray, corner: np.ndarray, weight: np.ndarray,
                                 ps: np.ndarray) -> np.ndarray:
    """The tree-level angular averages <P>, <B>, <T> through tree_averages_cov.

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_tree_averages_cpp
    (3ab49b0)

    Parameters:
        k: [2,npair], positive K and Q.
        pk: [2,npair], matching linear power.
        corner: [nangle], stable 1+cos(theta).
        weight: [nangle], normalized dtheta/pi weights.
        ps: [npair,nangle], P(|K+Q|).
    Returns: [3,npair], rows AvgP, AvgB, AvgT in (c/H0)^3, ^6, ^9.
    """
    # The shapes checked (C lines 1299-1313).
    matrix_cov(k, "k")
    matrix_cov(pk, "pk")
    matrix_cov(ps, "ps")
    vector_cov(corner, "corner")
    vector_cov(weight, "weight")
    if (k.shape[0] != 2
            or pk.shape[0] != 2
            or pk.shape[1] != k.shape[1]
            or ps.shape[0] != k.shape[1]
            or ps.shape[1] != corner.size
            or corner.size != weight.size):
        log.spdlog_critical("{}: tree input pair and angle dimensions disagree",
                            "covariance_tree_averages_cpp")
        raise SystemExit(1)

    # Positive wavenumbers (C lines 1314-1320).
    for point in range(k.size):
        # k(point) is Armadillo's linear (column-major) index.
        if k.ravel(order="F")[point] <= 0.0:
            log.spdlog_critical("{}: tree wavenumbers must be positive",
                                "covariance_tree_averages_cpp")
            raise SystemExit(1)

    # The weights integrate dtheta/pi over [0,pi], so they must sum to one
    # (to 1e-10). corner=0 (theta=pi) is excluded: |k+q| vanishes there
    # when K=Q, and the tree kernels divide by |k+q|^2.
    # (C lines 1322-1340)
    normalization = 0.0
    for node in range(corner.size):
        if (corner[node] <= 0.0
                or corner[node] > 2.0
                or weight[node] <= 0.0):
            log.spdlog_critical("{}: need 0<corner<=2 and positive weights",
                                "covariance_tree_averages_cpp")
            raise SystemExit(1)
        normalization += weight[node]
    if abs(normalization-1.0) > 1.e-10:
        log.spdlog_critical("{}: angular weights must sum to one",
                            "covariance_tree_averages_cpp")
        raise SystemExit(1)

    # The output and the C workspaces (C lines 1342-1345).
    output = np.zeros((3, k.shape[1]))
    pair_inputs = basics.malloc3d(2, 2, k.shape[1])
    angular_power = basics.malloc2d(ps.shape[0], ps.shape[1])
    averages = basics.malloc2d(3, k.shape[1])

    # K and Q label the two external modes, while ps samples their vector
    # sum as its relative angle changes. These are different physical axes.
    # (C lines 1347-1360)
    for pair in range(k.shape[1]):
        for role in range(2):
            pair_inputs[0][role][pair] = k[role, pair]
            pair_inputs[1][role][pair] = pk[role, pair]
        for node in range(corner.size):
            angular_power[pair][node] = ps[pair, node]
    perturbation_cov.tree_averages_cov(k.shape[1], corner.size, pair_inputs[0],
                                       pair_inputs[1], corner, weight, angular_power,
                                       averages)

    # The averages copied back (C lines 1362-1370).
    for role in range(3):
        for pair in range(k.shape[1]):
            output[role, pair] = averages[role][pair]
    # free(pair_inputs), free(angular_power), free(averages): nothing in Python.
    pair_inputs = None
    angular_power = None
    averages = None
    return output


# ---------------------------------------------------------------------------
# The five halo-model contributions to the angle-averaged trispectrum.
#
# Four density legs k,-k,q,-q can sit in one to four halos. The C routine
# halo_trispectrum_cov returns, at each point (K,Q,a),
#
#   T_1h = I04(K,K,Q,Q),
#   T_13 = 2 [P_K I11(K) I13(K,Q,Q) + P_Q I11(Q) I13(K,K,Q)],
#   T_22 = 2 I12(K,Q)^2 AvgP,
#   T_3h = 4 I12(K,Q) I11(K) I11(Q) AvgB,
#   T_4h = [I11(K) I11(Q)]^2 AvgT.
#
# Keep the five halo contributions separate in the returned array so
# callers can examine their scale dependence before projecting their sum.
# All supplied moments and powers must refer to the same density field.
# (C lines 1373-1392)
# ---------------------------------------------------------------------------
def covariance_halo_trispectrum_cpp(pk: np.ndarray, i11: np.ndarray, moments: np.ndarray,
                                    tree: np.ndarray) -> np.ndarray:
    """The five halo trispectrum terms through halo_trispectrum_cov.

    Translates:
    cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_halo_trispectrum_cpp (3ab49b0)

    Parameters:
        pk: [2,npoint], linear power at K,Q.
        i11: [2,npoint], one-profile moments.
        moments: [5,npoint], halo pair moments, in the roles of covariance_halo_moments_cpp.
        tree: [3,npoint], angular P/B/T averages.
    Returns: [5,npoint], rows 1h, 2h(1+3), 2h(2+2), 3h, 4h, each in (c/H0)^9.
    """
    # The shapes checked (C lines 1400-1415).
    matrix_cov(pk, "pk")
    matrix_cov(i11, "i11")
    matrix_cov(moments, "moments")
    matrix_cov(tree, "tree")
    npoint = pk.shape[1]
    if (pk.shape[0] != 2
            or i11.shape[0] != 2
            or moments.shape[0] != 5
            or tree.shape[0] != 3
            or i11.shape[1] != npoint
            or moments.shape[1] != npoint
            or tree.shape[1] != npoint):
        log.spdlog_critical("{}: trispectrum inputs need 2,2,5,3 matching rows",
                            "covariance_halo_trispectrum_cpp")
        raise SystemExit(1)

    # The output and the C workspace (C lines 1417-1418).
    output = np.zeros((5, npoint))
    work = basics.malloc3d(5, 5, npoint)

    # The C kernel consumes four tables with 2, 2, 5 and 3 physical roles.
    # Group their workspace with the five output terms; unused rows are
    # neither read nor included in the halo sums.
    # (C lines 1420-1435)
    for point in range(npoint):
        for role in range(2):
            work[0][role][point] = pk[role, point]
            work[1][role][point] = i11[role, point]
        for role in range(5):
            work[2][role][point] = moments[role, point]
        for role in range(3):
            work[3][role][point] = tree[role, point]
    non_gaussian_cov.halo_trispectrum_cov(npoint, work[0], work[1], work[2], work[3], work[4])

    # The terms copied back (C lines 1436-1442).
    for role in range(5):
        for point in range(npoint):
            output[role, point] = work[4][role][point]
    # free(work): nothing in Python.
    work = None
    return output


# ---------------------------------------------------------------------------
# Halo-model power and its response to a background density mode.
#
# The C routine halo_response_cov evaluates, with P_2h = I11^2 P_lin,
#
#   P_halo = P_2h + I02,
#   D_halo = (growth_coefficient - dilation_coefficient * slope) P_2h + I12,
#
# where slope = dlnP_X/dlnk of the spectrum the caller chose. fractional
# returns D = (D_halo/P_halo) P_target instead of D_halo.
# The two coefficients and the differentiated spectrum are explicit:
# the Python workflow selects a response prescription, not the binding.
# Row 0 returns halo power; row 1 returns its dimensional response or
# the fractional response transferred to the supplied target power.
# (C lines 1445-1463)
# ---------------------------------------------------------------------------
def covariance_halo_response_cpp(inputs: np.ndarray, growth_coefficient: float, dilation_coefficient: float,
                                 fractional: bool) -> np.ndarray:
    """P_halo and its response D through halo_response_cov, after checking P_halo > 0 at every point.

    Translates: cosmolike/covariances/components_wrapper_cov.cpp#cosmolike_interface::covariance_halo_response_cpp
    (3ab49b0)

    Parameters:
        inputs: [6,npoint], halo inputs: rows P_lin, P_target, I11, I02(k,k), I12(k,k) and slope.
        growth_coefficient: constant growth contribution.
        dilation_coefficient: coefficient of logarithmic slope.
        fractional: transfer D_halo/P_halo to P_target.
    Returns: [2,npoint], P_halo and D, in (c/H0)^3.
    """
    # The inputs checked (C lines 1471-1478).
    matrix_cov(inputs, "inputs")
    if (inputs.shape[0] != 6
            or not math.isfinite(growth_coefficient)
            or not math.isfinite(dilation_coefficient)):
        log.spdlog_critical("{}: need six response rows and finite coefficients",
                            "covariance_halo_response_cpp")
        raise SystemExit(1)

    # halo_response_cov requires a positive P_halo = I11^2 P_lin + I02 (the
    # fractional response divides by it), so check that here first.
    # (C lines 1480-1492)
    for point in range(inputs.shape[1]):
        i11 = inputs[2, point]
        phalo = (i11*i11*(inputs[0, point])
                 + inputs[3, point])
        if (not math.isfinite(phalo)
                or phalo <= 0.0):
            log.spdlog_critical("{}: supplied moments must give positive halo P",
                                "covariance_halo_response_cpp")
            raise SystemExit(1)

    # Workspace plane 0 holds the six input rows; rows 0 and 1 of plane 1
    # receive P_halo and D.
    # (C lines 1494-1511)
    output = np.zeros((2, inputs.shape[1]))
    work = basics.malloc3d(2, 6, inputs.shape[1])
    for role in range(6):
        for point in range(inputs.shape[1]):
            work[0][role][point] = inputs[role, point]
    non_gaussian_cov.halo_response_cov(inputs.shape[1], growth_coefficient,
                                       dilation_coefficient, fractional, work[0], work[1])
    for role in range(2):
        for point in range(inputs.shape[1]):
            output[role, point] = work[1][role][point]
    # free(work): nothing in Python.
    work = None
    return output
