"""The production submodule `covariance` of a project's Python module: its creation, the registration of the
component and matrix bindings, and the one production binding defined here, the all-pairs spectrum builder
covariance_limber_spectra (alias covariance_spectra).

Translates cosmolike/covariances/production_interface_cov.cpp and its header production_interface_cov.hpp
(cocoa-cosmolike-core, 3ab49b0), namespace cosmolike_interface. The header declares four registration functions:
bind_covariance_production (here), bind_production_components_cov (components_interface_cov.py),
bind_production_matrices_cov (matrix_interface_cov.py), and bind_production_cluster_cov (cluster_interface_cov.py,
to be called after bind_covariance_production). A `py::array_t<double, c_style>` is a C-contiguous float64 NumPy
array; `size()`, `ndim()` are `.size`, `.ndim`; `data()` is the flat storage (`.reshape(-1)`); `mutable_data(i, 0)`
is the row view `values[i]`, and `*mutable_data(i, j, k) = x` is `values[i, j, k] = x`; a new
`py::array_t<double>(shape)` is uninitialized (`np.empty`), a default-constructed one has size zero. spdlog's
`critical` is `log.spdlog_critical`, `exit(1)` is `raise SystemExit(1)`.

A pybind11 module is a dictionary of the names it exposes. `parent.def_submodule(name, doc)` becomes a new
dictionary, its docstring under "__doc__", stored as `parent[name]`; `module.def(name, &f, doc, py::arg...)` is a
nested function of that name, with the binding's docstring and defaults, calling f through this module, imported
by its own name, since the bound function has the Python name itself. pybind11's `.noconvert()` is kept as a
comment.

Header lines 7-25, the contract shared by every production binding:

Production bindings for command-line covariance runs, registered in the
submodule `covariance` of a project's Python module.

Array contract shared by every binding:
- Inputs are borrowed. Each array argument must already be C-contiguous
  float64 (int32 for integer maps); noconvert() makes pybind11 reject
  any other dtype or layout instead of silently copying it. The C code
  reads the caller's memory and never writes to it.
- Outputs are new NumPy arrays that own their memory. A later call or a
  cosmology change cannot modify an earlier result.
- Each binding checks the shapes, values and initialized state listed
  in its comment before any C call, so those mistakes raise a Python
  exception. The C routines keep their own fatal checks, which stop the
  process (for example flat geometry, or a computed pair area <= 0).

Numerical work stays in the shared C routines, also called by the
Armadillo notebook wrappers. The conversions call no BLAS routine; the
C routines run their own OpenMP loops, with the team size chosen by the
module's set_omp_threads (which also keeps OpenBLAS at one thread).

`cosmolike/covariances/production_interface_cov.cpp`, suspected bug 1: the header says the checks "raise a Python
exception"; every check here logs and exits the process.
"""

import math

import numpy as np

from pycosmolike.legacy import accel, log
from pycosmolike.legacy.cosmolike import IA, basics, structs
from pycosmolike.legacy.cosmolike.covariances import (
    components_interface_cov,
    ia_cov,
    matrix_interface_cov,
    nonlimber_cov,
    production_interface_cov,
    spectra_cov,
)

# Abort on invalid input like the data-vector layer: print through
# the shared logger, then end the process. No C++ exceptions (C lines 7-10:
# using spdlog::critical; using std::exit).


@accel.njit
def _spectra_matrix_cov_nb(triangular, nfield, spectra):
    """Numba kernel of covariance_limber_spectra's copy of the pairs' spectra into the [ell][field][field] layout:
    spectra[node][first][second] = spectra[node][second][first] = triangular[pair][node], the pairs in the upper
    triangle's order (first, then second >= first), one multipole after another, so that the writes run through
    the output's memory in order.

    Parameters: triangular [npair][nell]; nfield; spectra [nell][nfield][nfield], written.
    Returns: nothing.
    """
    for node in range(spectra.shape[0]):
        pair = 0
        for first in range(nfield):
            for second in range(first, nfield):
                value = triangular[pair, node]
                spectra[node, first, second] = value
                spectra[node, second, first] = value
                pair += 1


# ---------------------------------------------------------------------------
# Expose covariance-owned spectra and their radial inputs as NumPy arrays.
#
# PHYSICAL QUANTITY
# A Gaussian covariance pairs the fields of two measured spectra AB and
# CD as AC*BD + AD*BC. It therefore needs the angular power spectrum of
# every pair of catalogs, including pairs absent from the data vector.
# In the Limber approximation each one is a radial integral,
#
#   C_AB(ell) = integral dchi W_A W_B P((ell+1/2)/f_K, a) / f_K^2,
#
# evaluated here on one common Gauss-Legendre rule over the supplied
# scale-factor panels. The fields are the lens samples followed by the
# source samples of the initialized redshift setup.
#
# VALIDATION BEFORE C
# Array ranks and sizes; finite ell >= 1; a_edges strictly increasing
# inside (0,1); a tabulated nquad and nwindow >= 2; distance, growth and
# linear-power tables set (nonlinear too unless linear); at least one
# lens and one source bin; IA model NLA or TATT when include_ia; lmax 0
# or >= 2, nchi=2^n+1 >= 65 and finite chi_min > 0. With lmax > 0 the
# ell in [2,lmax] must be integers, with no RSD and massless neutrinos.
# TATT spectra (include_ia with the TATT model) also require no RSD.
# Flat geometry is not checked here: radial_inputs_cov stops the process
# for a non-flat cosmology.
#
# C WORK AND THREADS
# radial_inputs_cov samples the windows, limber_spectra_cov integrates
# all field pairs, tatt_spectra_cov adds the TATT terms beyond NLA, and
# apply_nonlimber_cov replaces the linear Limber part of gg/gs spectra.
# Each routine prepares its lazy core tables on the calling thread before
# its own OpenMP loops: radial_inputs_cov the distance, window and NLA
# readers, limber_spectra_cov the power and RSD tables, tatt_spectra_cov
# FAST-PT, apply_nonlimber_cov its logarithmic snapshot and power reader.
# Call this binding outside any OpenMP region, as Python does. The C++
# conversion itself calls no BLAS routine.
#
# OWNERSHIP AND STATE
# The C snapshot is temporary and its unique_ptr releases it even if
# Python allocation fails. No Ntable field, data-vector mask, covariance
# or likelihood state changes; only lazily built core tables are filled.
#
# The C routine stores one row per unordered field pair. Python receives
# a full symmetric [ell][field][field] array, plus copies of the radial
# geometry and window tables so it can audit the integration inputs.
# ---------------------------------------------------------------------------
def covariance_limber_spectra(ell: np.ndarray, a_edges: np.ndarray, nquad: int, nwindow: int, include_ia: bool,
                              include_rsd: bool, linear: bool, nonlimber_lmax: int, nonlimber_nchi: int,
                              nonlimber_chi_min: float) -> dict:
    """All lens/source Limber spectra C_AB(ell) on one common Gauss-Legendre rule over the scale-factor panels,
    optionally with the TATT terms and a non-Limber gg/gs correction, with copies of the radial geometry and windows.

    Translates: cosmolike/covariances/production_interface_cov.cpp#cosmolike_interface::covariance_limber_spectra
    (3ab49b0)

    Parameters:
        ell: [nell] finite multipoles >= 1 (borrowed C-contiguous float64).
        a_edges: [npanel+1] scale-factor panel edges, increasing in (0,1).
        nquad: Gaussian nodes per scale-factor panel.
        nwindow: uniform-a lensing-efficiency samples.
        include_ia: NLA window; with TATT also its E and B terms.
        include_rsd: include the lens redshift-distortion window.
        linear: 1: linear p_lin(k,a); 0: run-mode Pdelta(k,a).
        nonlimber_lmax: gg/gs correction through this ell; 0 disables.
        nonlimber_nchi: logarithmic radial samples, 2^n+1.
        nonlimber_chi_min: positive near distance in c/H0.
    Returns: a dict of newly allocated arrays: spectra[nell,nfield,nfield], dimensionless signal spectra (E modes
    for shear) in the core C_ell convention, without noise; b_spectra, TATT B modes with the same axes, or None for
    NLA or disabled IA; geometry[4,nnode], a, chi, f_K (c/H0), dchi weight (c/H0); windows[3,nfield,nnode],
    density, lensing/magnification and signed NLA windows, in (c/H0)^-1; nlens, nsource, the field counts (nfield
    is their sum). nnode = npanel*nquad is the number of common radial nodes.
    """
    # Check the inputs and initialized state before any allocation or C
    # call. A C fatal check would stop the whole Python process; an
    # exception here only reports the mistake to the caller (C lines 100-110).
    # `cosmolike/covariances/production_interface_cov.cpp`, suspected bug 1: no exception is raised; every check below
    # exits the process.
    if (ell.ndim != 1
            or ell.size < 1
            or a_edges.ndim != 1
            or a_edges.size < 2):
        log.spdlog_critical("{}: covariance_limber_spectra needs 1D ell "
                            "and a_edges arrays, with at least one multipole and two scale-factor edges",
                            "covariance_limber_spectra")
        raise SystemExit(1)
    # (C lines 111-114.)
    if nwindow < 2:
        log.spdlog_critical("{}: nwindow must be at least 2", "covariance_limber_spectra")
        raise SystemExit(1)
    # (C lines 115-125.)
    if (structs.cosmology.chi is None
            or structs.cosmology.G is None
            or structs.cosmology.lnPL is None
            or (not linear
                and structs.cosmology.lnP is None)
            or structs.redshift.clustering_nbin < 1
            or structs.redshift.shear_nbin < 1):
        log.spdlog_critical("{}: initialize lens/source samples and "
                            "set_cosmology before spectra", "covariance_limber_spectra")
        raise SystemExit(1)
    # (C lines 126-132.)
    if (include_ia
            and structs.nuisance.IA_MODEL != IA.IA_MODEL_NLA
            and structs.nuisance.IA_MODEL != IA.IA_MODEL_TATT):
        log.spdlog_critical("{}: covariance_spectra supports NLA or "
                            "TATT; initialize IA model 0 or 1", "covariance_limber_spectra")
        raise SystemExit(1)

    # C accepts only finite ell >= 1, where the shear spin factor
    # sqrt[(ell-1)ell(ell+1)(ell+2)] is real; check every entry here (C lines 134-143).
    if accel.USE_NUMBA and ell.dtype == np.float64:  # the loop below as one test of the whole array
        if np.any(~np.isfinite(ell) | (ell < 1.0)):
            log.spdlog_critical("{}: ell must contain finite values >= 1",
                                "covariance_limber_spectra")
            raise SystemExit(1)
    for index in range(0 if accel.USE_NUMBA and ell.dtype == np.float64 else ell.size):
        if (not math.isfinite(ell.reshape(-1)[index])
                or ell.reshape(-1)[index] < 1.0):
            log.spdlog_critical("{}: ell must contain finite values >= 1",
                                "covariance_limber_spectra")
            raise SystemExit(1)

    # Each consecutive pair of edges is one Gauss-Legendre panel in scale
    # factor. Strictly increasing edges inside (0,1) give panels of positive
    # width between the far boundary and the observer at a=1 (C lines 145-158).
    for edge in range(a_edges.size):
        if (not math.isfinite(a_edges.reshape(-1)[edge])
                or a_edges.reshape(-1)[edge] <= 0.0
                or a_edges.reshape(-1)[edge] >= 1.0
                or (edge > 0
                    and a_edges.reshape(-1)[edge] <= a_edges.reshape(-1)[edge-1])):
            log.spdlog_critical("{}: a_edges must increase strictly inside (0,1)",
                                "covariance_limber_spectra")
            raise SystemExit(1)
    # (C lines 159-171.)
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
                            "covariance_limber_spectra")
        raise SystemExit(1)

    # The hybrid non-Limber correction starts at ell=2, so lmax is either 0
    # (disabled) or at least 2. FFTLog needs a power-of-two number of
    # log-distance intervals, nchi-1 = 2^n >= 64: for m=nchi-1 the bit test
    # m&(m-1) is zero exactly when m is a power of two (C lines 173-186).
    if (nonlimber_lmax < 0
            or nonlimber_lmax == 1
            or nonlimber_nchi < 65
            or ((nonlimber_nchi-1) & (nonlimber_nchi-2)) != 0
            or not math.isfinite(nonlimber_chi_min)
            or nonlimber_chi_min <= 0.0):
        log.spdlog_critical("{}: non-Limber requires lmax=0 or >=2, "
                            "nchi=2^n+1 >=65, chi_min>0", "covariance_limber_spectra")
        raise SystemExit(1)
    # (C lines 187-193.)
    if nonlimber_lmax > 0:
        if (include_rsd
                or structs.cosmology.Omega_nu != 0.0):
            log.spdlog_critical("{}: non-Limber covariance currently requires no RSD and mnu=0",
                                "covariance_limber_spectra")
            raise SystemExit(1)

        # The correction is tabulated at integer multipoles 2..lmax and C
        # reads the entry (int) ell - 2. A fractional ell in that range would
        # silently receive the correction of a neighboring integer (C lines 195-207).
        if accel.USE_NUMBA and ell.dtype == np.float64:  # the loop below as one test of the whole array
            if np.any((ell <= nonlimber_lmax) & (ell >= 2.0) & (ell != np.floor(ell))):
                log.spdlog_critical("{}: non-Limber correction requires integer "
                                    "ell below its cutoff", "covariance_limber_spectra")
                raise SystemExit(1)
        for index in range(0 if accel.USE_NUMBA and ell.dtype == np.float64 else ell.size):
            value = ell.reshape(-1)[index]
            if (value <= nonlimber_lmax
                    and value >= 2.0
                    and value != math.floor(value)):
                log.spdlog_critical("{}: non-Limber correction requires integer "
                                    "ell below its cutoff", "covariance_limber_spectra")
                raise SystemExit(1)

    # (C lines 210-216.)
    if (include_ia
            and structs.nuisance.IA_MODEL == IA.IA_MODEL_TATT
            and include_rsd):
        log.spdlog_critical("{}: Gaussian TATT currently requires no RSD",
                            "covariance_limber_spectra")
        raise SystemExit(1)

    # --- 1. ALLOCATE ONE SPECTRUM PER UNORDERED FIELD PAIR ---

    # (C lines 220-222.)
    nfield = structs.redshift.clustering_nbin+structs.redshift.shear_nbin
    npair = nfield*(nfield+1)//2
    nell = ell.size

    # NumPy owns the values; rows only points to their starting addresses
    # for the C interface. The array stays alive throughout the calculation
    # (C lines 224-231).
    triangular = np.empty((npair, nell))
    rows = [None]*npair

    for pair in range(npair):
        rows[pair] = triangular[pair]

    # --- 2. BUILD THE RADIAL SNAPSHOT AND INTEGRATE ALL SPECTRA ---

    # radial_inputs_cov samples a, chi, f_K, the dchi weight and every field
    # window on npanel*nquad Gauss-Legendre nodes. limber_spectra_cov then
    # integrates C_AB for all pairs into rows, in the i-major triangular
    # order (0,0),(0,1),...,(1,1),... of the field indices.
    #
    # unique_ptr is the sole owner of this temporary C snapshot. Its
    # specified cleanup function, free_radial_cov, runs when the owner
    # leaves scope, including if a later Python array allocation fails
    # (C lines 233-245): the try/finally below, which ends at the return.
    radial = spectra_cov.radial_inputs_cov(a_edges.size-1, a_edges.reshape(-1), nquad,
                                           nwindow, include_ia)
    try:
        # (C lines 247-248.)
        spectra_cov.limber_spectra_cov(radial, nell, ell.reshape(-1), linear, include_rsd,
                                       rows)

        # TATT: add the E-mode terms beyond NLA to rows in place, and fill the
        # B modes from zero. Parity gives B only to source-source pairs; other
        # rows stay zero. b_triangular is one house malloc2d block [npair][nell]
        # (row pointers and values together), so a single free releases it
        # (C lines 250-259).
        b_triangular = None
        if (include_ia
                and structs.nuisance.IA_MODEL == IA.IA_MODEL_TATT):
            b_triangular = basics.malloc2d(npair, nell)
            ia_cov.tatt_spectra_cov(radial, nell, ell.reshape(-1), rows, b_triangular)

        # Non-Limber: add exact-minus-matched separable linear spectra to every
        # row containing a lens field, at integer ell in [2,lmax]. Source-source
        # rows stay Limber. a_edges[0] is the far radial boundary of FFTLog
        # (C lines 261-268).
        if nonlimber_lmax > 0:
            nonlimber_cov.apply_nonlimber_cov(radial, a_edges.reshape(-1)[0], nwindow, include_ia,
                                              nonlimber_lmax, nonlimber_nchi, nonlimber_chi_min,
                                              nell, ell.reshape(-1), rows)

        # --- 3. EXPAND THE FIELD-PAIR TRIANGLE FOR PYTHON ---

        # Store both triangles from the same computed number. This makes the
        # returned field matrix exactly symmetric, independent of thread count.
        # A default-constructed b_spectra has size zero; it stays empty without
        # TATT and is returned as None below (C lines 272-281).
        spectra = np.empty((nell, nfield, nfield))
        b_spectra = np.empty(0)
        if b_triangular is not None:
            b_spectra = np.empty((nell, nfield, nfield))
        pair = 0

        # Visit the field pairs in the same i-major order that C used for its
        # rows, so rows[pair] holds the spectrum of (first,second). One
        # iteration of the inner loop copies one multipole of that pair into
        # the [ell][field][field] layout, at both (first,second) and its mirror
        # (C lines 283-299).
        if accel.USE_NUMBA:  # the same copies by a kernel, multipole by multipole (accel.py)
            _spectra_matrix_cov_nb(accel.rows_2d(rows, npair, nell), nfield, spectra)
            if b_triangular is not None:
                _spectra_matrix_cov_nb(accel.rows_2d(b_triangular, npair, nell), nfield, b_spectra)
        for first in range(0 if accel.USE_NUMBA else nfield):
            for second in range(first, nfield):
                for node in range(nell):
                    spectra[node, first, second] = rows[pair][node]
                    spectra[node, second, first] = rows[pair][node]
                    if b_triangular is not None:
                        b_spectra[node, first, second] = b_triangular[pair][node]
                        b_spectra[node, second, first] = b_triangular[pair][node]
                pair += 1

        # free(b_triangular): nothing in Python (C line 301).
        b_triangular = None

        # --- 4. COPY THE INTEGRATION INPUTS BEFORE RELEASING THE SNAPSHOT ---

        # Geometry uses roles a, chi, f_K, dchi weight. Windows use density,
        # lensing/magnification and signed NLA roles, then field and radial node.
        # Distances and the dchi weight are in c/H0; windows are in (c/H0)^-1.
        # The signed NLA role is zero for lenses and whenever include_ia is off
        # (C lines 305-310).
        geometry = np.empty((4, radial.nnode))
        windows = np.empty((3, nfield, radial.nnode))

        # Each iteration copies every geometry and window role at one radial
        # node from the C snapshot, which free_radial_cov releases at return
        # (C lines 312-324).
        if accel.USE_NUMBA:  # the copies below, role by role (the same values)
            for role in range(4):
                geometry[role, :] = radial.geometry[role][:radial.nnode]
            for role in range(3):
                for field in range(nfield):
                    windows[role, field, :] = radial.window[role][field][:radial.nnode]
        for node in range(0 if accel.USE_NUMBA else radial.nnode):
            for role in range(4):
                geometry[role, node] = radial.geometry[role][node]
            for role in range(3):
                for field in range(nfield):
                    windows[role, field, node] = \
                        radial.window[role][field][node]

        # All returned arrays now own their values independently of the C state
        # (C lines 326-337).
        result = {}
        result["spectra"] = spectra
        result["b_spectra"] = None
        if b_spectra.size > 0:
            result["b_spectra"] = b_spectra
        result["geometry"] = geometry
        result["windows"] = windows
        result["nlens"] = radial.nlens
        result["nsource"] = radial.nsource
        return result
    finally:
        # The unique_ptr's deleter, run as radial leaves scope (C line 245).
        spectra_cov.free_radial_cov(radial)


# ---------------------------------------------------------------------------
# Create the production submodule parent.covariance and fill it.
#
# The component and matrix bindings come from components_interface_cov.cpp
# and matrix_interface_cov.cpp. The spectrum builder above is registered
# here under covariance_limber_spectra, with covariance_spectra as a second
# name for the same Python function object. Every array argument is
# noconvert(): only C-contiguous float64 arrays (int32 for index maps)
# are accepted, and they are borrowed rather than copied. bind_covariance
# (generic_interface_cov.cpp) calls this function first, then registers
# the Armadillo notebook functions with the same names on parent itself.
# ---------------------------------------------------------------------------
def bind_covariance_production(parent: dict) -> None:
    """Create parent.covariance (parent["covariance"]); register the components, the matrix assemblers and
    covariance_limber_spectra (alias covariance_spectra) (header lines 27-29).

    Translates: cosmolike/covariances/production_interface_cov.cpp#cosmolike_interface::bind_covariance_production
    (3ab49b0)

    Parameters: parent, the project's module (a dictionary), changed in place.
    Returns: nothing.
    """
    # The submodule, a new dictionary stored in parent (C lines 355-358).
    module = {"__doc__": "Contiguous-array production bindings to the shared covariance C code."}
    parent["covariance"] = module
    components_interface_cov.bind_production_components_cov(module)
    matrix_interface_cov.bind_production_matrices_cov(module)

    # covariance_limber_spectra; ell and a_edges noconvert() (C lines 360-402).
    def covariance_limber_spectra(
            ell: np.ndarray,
            a_edges: np.ndarray,
            nquad: int,
            nwindow: int = 4097,
            include_ia: bool = True,
            include_rsd: bool = True,
            linear: bool = False,
            nonlimber_lmax: int = 0,
            nonlimber_nchi: int = 4097,
            nonlimber_chi_min: float = 1.e-6) -> dict:
        """Build all lens/source spectra, optionally correcting Gaussian gg/gs.

Arguments:
    ell: float64 1D multipoles >= 1; integer below a non-Limber cutoff.
    a_edges: float64 increasing panel edges inside (0,1). Include the
        full source/lens support and the foreground to a close to 1.
    nquad: nodes per panel from 64,96,128,256,512,1024,2048,4096,8192.
    nwindow: uniform-a nodes for covariance-owned lensing efficiencies.
    include_ia: include the configured NLA or TATT Gaussian spectra.
    include_rsd: use the same lens RSD window in every spectrum.
    linear: use linear total-matter P instead of the current Pdelta mode.
    nonlimber_lmax: 0 keeps Limber; >=2 corrects all gg/gs pairs through
        that integer multipole. Shear-shear remains Limber.
    nonlimber_nchi: 2^n+1 log-distance samples, default 4097.
    nonlimber_chi_min: positive near distance in c/H0, default 1e-6.
        The far edge is a_edges[0]. Refine support and resolution separately.
        Non-Limber currently requires massless neutrinos and no RSD.

Returns a dict of owned arrays:
    spectra [nell,nfield,nfield], dimensionless E, core C_ell convention;
    b_spectra: same axes for TATT B; None for NLA or disabled IA;
    geometry [4,nnode]: a, chi, f_K, positive dchi quadrature weights;
    windows [3,nfield,nnode]: density, lensing, signed NLA contributions;
    nlens, nsource: field counts. Lenses precede sources in nfield.
Distances use c/H0 and windows its inverse. Spectra contain no noise,
mask or pair exclusions. Bias is linear. The radial panels and node count
belong to covariance and do not modify the data-vector accuracy settings.
The non-Limber correction adds exact separable linear minus its matched
Limber approximation. Both use D(a)^2*P(k,1). Nonlinear residuals remain
Limber. covariance_spectra is the preferred name; covariance_limber_spectra
is retained for existing callers. This function does not compute SSC/cNG.
"""
        return production_interface_cov.covariance_limber_spectra(
            ell, a_edges, nquad, nwindow, include_ia, include_rsd, linear,
            nonlimber_lmax, nonlimber_nchi, nonlimber_chi_min)

    module["covariance_limber_spectra"] = covariance_limber_spectra

    # The second name, the same function object (C line 403).
    module["covariance_spectra"] = module["covariance_limber_spectra"]
