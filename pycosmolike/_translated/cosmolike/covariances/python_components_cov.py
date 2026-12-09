"""The notebook (Armadillo) bindings of the covariance components and matrix assemblers, registered on a project's
Python module itself, beside the production functions of the same names in its `covariance` submodule.

Translates cosmolike/covariances/python_components_cov.cpp (cocoa-cosmolike-core, 3ab49b0), namespace
cosmolike_interface; bind_covariance_components and bind_covariance_wrappers are declared in
generic_interface_cov.hpp. A pybind11 module is a dictionary of the names it exposes; `module.def(name, lambda,
doc, py::arg...)` becomes a nested function of that name, with the docstring and the defaults of the binding,
stored as `module[name]`. Template arguments of notebook_input_cov are a leading string with the C++ type
(`notebook_input_cov("arma::Col<double>", x, 1)`). CARMA's conversions to NumPy (`carma::col_to_arr`, and the
implicit conversion of a returned Armadillo object by pybind11's CARMA caster, Fortran-ordered) are
`np.asfortranarray`; `.attr("reshape")(-1)` is `.reshape(-1)`; `py::cast` of an Armadillo result is the same
conversion; `py::cast<int>(k.attr("ndim"))` is `int(k.ndim)`.
"""

import numpy as np

from pycosmolike._translated.cosmolike.covariances import (
    components_wrapper_cov,
    covariance_wrapper_cov,
    notebook_bindings_cov,
)


# ---------------------------------------------------------------------------
# Notebook bindings of the covariance components and matrix assemblers.
#
# Python conversion is kept here, apart from the Armadillo calculations.
# Each binding checks rank and copies its arguments before calling C++.
#
# These functions are registered on the module that bind_covariance
# receives (generic_interface_cov.cpp). Its covariance submodule holds the
# production functions of the same names (components_interface_cov.cpp,
# matrix_interface_cov.cpp), which borrow C-contiguous float64 or int32
# NumPy arrays without copying and reject any other array. Both layers
# call the same C routines.
#
# Every lambda below follows the same three steps:
#   1. notebook_input_cov checks the rank of each array argument and
#      copies it into a private, owning arma::Col (rank 1), arma::Mat
#      (rank 2) or arma::Cube (rank 3), as float64 for physical values and
#      int32 for IDs. C-order, Fortran-order, sliced and read-only NumPy
#      arrays are all accepted, and the caller's array is never modified.
#   2. The *_cpp wrapper (components_wrapper_cov.cpp or
#      covariance_wrapper_cov.cpp) checks shapes and domains and calls C.
#   3. CARMA exports the returned Armadillo object as a NumPy array whose
#      memory belongs to a capsule, a small Python object that frees the
#      Armadillo storage when the last array using it disappears. The
#      result therefore stays valid after later calls. Its shape is the
#      Armadillo shape, for example [n_rows,n_cols], and it keeps
#      Armadillo's column-major (Fortran) memory order. Indexing is
#      unaffected, but the C-order production functions need
#      np.ascontiguousarray of a 2D or 3D result.
# CARMA exports an arma::Col as a 2D [n,1] array; reshape(-1) returns the
# 1D [n] view of it that Python callers expect. pybind11 converts scalar
# arguments itself, and py::arg("name") = value sets a keyword default.
# The comment above each binding lists its shapes; the docstrings, which
# Python's help() shows, add units and scope.
# ---------------------------------------------------------------------------
def bind_covariance_components(module: dict) -> None:
    """Register the sixteen notebook component bindings, with their docstrings and defaults, on the project's module.

    Translates: cosmolike/covariances/python_components_cov.cpp#cosmolike_interface::bind_covariance_components
    (3ab49b0)

    Parameters: module, the project's module (a dictionary), changed in place.
    Returns: nothing.
    """
    # nquad -> [2,nquad]: Gauss-Legendre nodes (row 0) and weights (row 1) (C lines 47-56).
    def covariance_integration_rule(
            nquad: int) -> np.ndarray:
        """Precomputed GSL nodes and weights [2,nquad] on [-1,1]. Supported stored/generated rules only; see covariance_accuracy_profile."""  # noqa: E501

        # The returned Armadillo matrix, exported by CARMA's caster.
        return np.asfortranarray(components_wrapper_cov.covariance_integration_rule_cpp(
            nquad))

    module["covariance_integration_rule"] = covariance_integration_rule

    # edges_rad [nbin+1] in radians, mask_cl [nmask] (raw C_L^W from L=0),
    # scalar_kernel [nbin,nmask] (w operator rows) -> [nbin] in sr^2 (C lines 58-78).
    def covariance_mask_pair_area(
            edges_rad: object,
            mask_cl: object,
            area_sr: float,
            scalar_kernel: object) -> np.ndarray:
        """Ordered-pair area [nbin] in sr^2 from a raw mask and bin kernel."""
        edges_rad_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", edges_rad, 1)
        mask_cl_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", mask_cl, 1)
        scalar_kernel_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", scalar_kernel, 2)
        result: np.ndarray = components_wrapper_cov.covariance_mask_pair_area_cpp(
            edges_rad_input,
            mask_cl_input, area_sr, scalar_kernel_input)
        return np.asfortranarray(result).reshape(-1)

    module["covariance_mask_pair_area"] = covariance_mask_pair_area

    # mask_cl [nmask], distance [nnode], power [nnode,nmask] -> [nnode] (C lines 80-99).
    def covariance_ssc_mask_variance(
            mask_cl: object,
            area_sr: float,
            distance: object,
            power: object) -> np.ndarray:
        """Long-mode Limber background strength [nnode], in c/H0 length units."""
        mask_cl_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", mask_cl, 1)
        distance_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", distance, 1)
        power_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", power, 2)
        result: np.ndarray = components_wrapper_cov.covariance_ssc_mask_variance_cpp(
            mask_cl_input,
            area_sr, distance_input, power_input)
        return np.asfortranarray(result).reshape(-1)

    module["covariance_ssc_mask_variance"] = covariance_ssc_mask_variance

    # distance [nnode], signal [nrow], and pair_window, mean_window and
    # power_response [nrow,nnode] -> response [nrow,nnode] (C lines 101-127).
    def covariance_ssc_shell_response(
            distance: object,
            signal: object,
            pair_window: object,
            mean_window: object,
            power_response: object) -> np.ndarray:
        """Observable response [nrow,nnode], including projected mean subtraction."""
        distance_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", distance, 1)
        signal_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", signal, 1)
        pair_window_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", pair_window, 2)
        mean_window_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", mean_window, 2)
        power_response_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", power_response, 2)
        # The returned Armadillo matrix, exported by CARMA's caster.
        return np.asfortranarray(components_wrapper_cov.covariance_ssc_shell_response_cpp(
            distance_input,
            signal_input, pair_window_input, mean_window_input,
            power_response_input))

    module["covariance_ssc_shell_response"] = covariance_ssc_shell_response

    # a [na], k [na,nk], lnm_edges [npanel+1] -> tuple (I11 [na,nk],
    # moments [5,na,nk*(nk+1)/2] or None) (C lines 129-152).
    def covariance_halo_moments(
            a: object,
            k: object,
            lnm_edges: object,
            nquad: int,
            pair_moments: bool = True) -> tuple:
        """Return I11 [na,nk] and moments [5,na,nk*(nk+1)/2]. pair_moments=False omits pair sums and returns (I11, None). Both use the cb halo convention."""  # noqa: E501
        a_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", a, 1)
        k_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", k, 2)
        lnm_edges_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", lnm_edges, 1)
        # The wrapper returns the Python tuple itself.
        return components_wrapper_cov.covariance_halo_moments_cpp(
            a_input, k_input,
            lnm_edges_input, nquad, pair_moments)

    module["covariance_halo_moments"] = covariance_halo_moments

    # k [nk] -> power [nk]; k [nrow,ncol] -> power [nrow,ncol]. The
    # trailing return type -> py::object lets one lambda return either rank;
    # py::cast converts the matrix result with CARMA (C lines 154-172).
    def covariance_power(
            a: float,
            k: object,
            linear: bool = True) -> object:
        """Read a k vector or matrix at one a; preserve its physical axes."""
        if int(k.ndim) == 1:
            grid: np.ndarray = \
                notebook_bindings_cov.notebook_input_cov("arma::Col<double>", k, 1)
            result: np.ndarray = \
                components_wrapper_cov.covariance_power_vector_cpp(a, grid, linear)
            return np.asfortranarray(result).reshape(-1)
        grid = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", k, 2)
        return np.asfortranarray(components_wrapper_cov.covariance_power_cpp(a, grid, linear))

    module["covariance_power"] = covariance_power

    # log10k [nrow,ncol] -> linear power [nrow,ncol]; the scalar shift
    # carries the per-shell factor: k = 10^(log10k+shift). Same contract as
    # the production binding of the same name (C lines 174-185).
    def covariance_power_logk(
            a: float,
            log10k: object,
            shift: float) -> object:
        """Linear power for a base-10 log-wavenumber matrix plus one shift."""
        grid: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", log10k, 2)
        return np.asfortranarray(components_wrapper_cov.covariance_power_logk_cpp(a, grid, shift))

    module["covariance_power_logk"] = covariance_power_logk

    # Fused form: P(|K+Q|) evaluated block by block from the log table;
    # bit-for-bit covariance_power_logk + covariance_tree_averages (C lines 187-205).
    def covariance_tree_averages_logk(
            k: object,
            pk: object,
            corner: object,
            weight: object,
            a: float,
            log10s: object,
            shift: float) -> object:
        """Planar P/B/T averages [3,npair] from the log table plus one shift."""
        return np.asfortranarray(components_wrapper_cov.covariance_tree_averages_logk_cpp(
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", k, 2),
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", pk, 2),
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", corner, 1),
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", weight, 1),
            a,
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", log10s, 2),
            shift))

    module["covariance_tree_averages_logk"] = covariance_tree_averages_logk

    # k and pk [2,npair], corner and weight [nangle], ps [npair,nangle]
    # -> averages [3,npair]: <P>, <B_tree>, <T_tree> (C lines 207-232).
    def covariance_tree_averages(
            k: object,
            pk: object,
            corner: object,
            weight: object,
            ps: object) -> np.ndarray:
        """Planar P/B/T averages [3,npair] from supplied linear-power inputs."""
        k_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", k, 2)
        pk_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", pk, 2)
        corner_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", corner, 1)
        weight_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", weight, 1)
        ps_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", ps, 2)
        # The returned Armadillo matrix, exported by CARMA's caster.
        return np.asfortranarray(components_wrapper_cov.covariance_tree_averages_cpp(
            k_input, pk_input,
            corner_input, weight_input, ps_input))

    module["covariance_tree_averages"] = covariance_tree_averages

    # pk and i11 [2,npoint], moments [5,npoint], tree [3,npoint]
    # -> terms [5,npoint] (C lines 234-255).
    def covariance_halo_trispectrum(
            pk: object,
            i11: object,
            moments: object,
            tree: object) -> np.ndarray:
        """Return five halo terms [5,npoint]: 1h,2h(13),2h(22),3h,4h."""
        pk_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", pk, 2)
        i11_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", i11, 2)
        moments_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", moments, 2)
        tree_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", tree, 2)
        # The returned Armadillo matrix, exported by CARMA's caster.
        return np.asfortranarray(components_wrapper_cov.covariance_halo_trispectrum_cpp(
            pk_input,
            i11_input, moments_input, tree_input))

    module["covariance_halo_trispectrum"] = covariance_halo_trispectrum

    # inputs [6,npoint] -> [2,npoint]: P_halo and dP/d(delta_b) (C lines 257-271).
    def covariance_halo_response(
            inputs: object,
            growth_coefficient: float,
            dilation_coefficient: float,
            fractional: bool = True) -> np.ndarray:
        """Return halo power and dimensional response [2,npoint]."""
        inputs_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", inputs, 2)
        # The returned Armadillo matrix, exported by CARMA's caster.
        return np.asfortranarray(components_wrapper_cov.covariance_halo_response_cpp(
            inputs_input,
            growth_coefficient, dilation_coefficient, fractional))

    module["covariance_halo_response"] = covariance_halo_response

    # left [nleft,nnode], right [nright,nnode], weight [nnode]
    # -> [nleft,nright] (C lines 273-291).
    def covariance_project(
            left: object,
            right: object,
            weight: object) -> np.ndarray:
        """Contract rows through common weights; return an owned matrix."""
        left_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", left, 2)
        right_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", right, 2)
        weight_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", weight, 1)
        # The returned Armadillo matrix, exported by CARMA's caster.
        return np.asfortranarray(components_wrapper_cov.covariance_project_cpp(
            left_input, right_input,
            weight_input))

    module["covariance_project"] = covariance_project

    # cross_spectra [4,nell], cross_noise [4] in steradians -> [nell], one
    # value per multipole ell_min, ell_min+1, ... (C lines 293-313).
    def covariance_gaussian_wick(
            cross_spectra: object,
            cross_noise: object,
            ell_min: int,
            fsky: float,
            include_noise_noise: bool = False) -> np.ndarray:
        """Gaussian AB,CD covariance from AC,BD,AD,BC rows on consecutive ell."""
        cross_spectra_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", cross_spectra, 2)
        cross_noise_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", cross_noise, 1)
        result: np.ndarray = components_wrapper_cov.covariance_gaussian_wick_cpp(
            cross_spectra_input,
            cross_noise_input, ell_min, fsky, include_noise_noise)
        return np.asfortranarray(result).reshape(-1)

    module["covariance_gaussian_wick"] = covariance_gaussian_wick

    # edges_rad [nbin+1] in radians -> operators [4,nbin,ell_max+1] (C lines 315-327).
    def covariance_realspace_operator(
            edges_rad: object,
            ell_max: int,
            nquad: int) -> np.ndarray:
        """Return [4,nbin,ell_max+1] full-sky xi+,xi-,gamma_t,w operators."""
        edges_rad_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", edges_rad, 1)
        # The returned Armadillo cube, exported by CARMA's caster.
        return np.asfortranarray(components_wrapper_cov.covariance_realspace_operator_cpp(
            edges_rad_input,
            ell_max, nquad))

    module["covariance_realspace_operator"] = covariance_realspace_operator

    # first and last [nband], int32 -> weights [nband,nell] (C lines 329-345).
    def covariance_bandpower_operator(
            first: object,
            last: object,
            ell_min: int,
            nell: int) -> np.ndarray:
        """Return normalized integer-mode weights [nband,nell]; bounds inclusive."""
        first_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<int>", first, 1)
        last_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<int>", last, 1)
        # The returned Armadillo matrix, exported by CARMA's caster.
        return np.asfortranarray(components_wrapper_cov.covariance_bandpower_operator_cpp(
            first_input,
            last_input, ell_min, nell))

    module["covariance_bandpower_operator"] = covariance_bandpower_operator

    # fields [4] int32, noise_ab [2] in steradians, pair_area_sr2 in sr^2
    # -> one dimensionless covariance entry (a Python float) (C lines 347-366).
    def covariance_noise_pair(
            probe_left: int,
            probe_right: int,
            fields: object,
            noise_ab: object,
            pair_area_sr2: float) -> float:
        """Pure real-space count/shape noise for one angular-bin pair area."""
        fields_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<int>", fields, 1)
        noise_ab_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", noise_ab, 1)
        return components_wrapper_cov.covariance_noise_pair_cpp(
            probe_left, probe_right,
            fields_input, noise_ab_input, pair_area_sr2)

    module["covariance_noise_pair"] = covariance_noise_pair


# Matrix assemblers: the connected projection and the real-space and
# Fourier Gaussian matrices, declared in covariance_wrapper_cov.hpp. They
# follow the same copy, check and export steps as the components above.
def bind_covariance_wrappers(module: dict) -> None:
    """Register the three notebook matrix assemblers, covariance_project_connected, covariance_gaussian_real and
    covariance_gaussian_fourier, with their docstrings and defaults, on the project's module.

    Translates: cosmolike/covariances/python_components_cov.cpp#cosmolike_interface::bind_covariance_wrappers
    (3ab49b0)

    Parameters: module, the project's module (a dictionary), changed in place.
    Returns: nothing.
    """
    # probes [nobs] int32, pair_window [nobs,nnode], projected
    # [4*nbin,4*nbin,nnode], measure [nnode] -> [nobs*nbin,nobs*nbin] (C lines 374-410).
    def covariance_project_connected(
            probes: object,
            pair_window: object,
            projected: object,
            measure: object) -> np.ndarray:
        """Project a connected matter table through every catalog pair.

probes[observable] is int32: 0 xi+, 1 xi-, 2 gamma_t, 3 w.
pair_window[observable,node] contains W_A*W_B in (c/H0)^-2.
projected[4*nbin,4*nbin,node] contains the already angularly/band-projected
matter trispectrum in (c/H0)^9, with bin inside probe on both axes.
Only its probe/bin upper triangle is consumed and mirrored in the result.
measure[node] supplies dchi/(area*f_K^6), in (c/H0)^-5. These three arrays
are float64 and share their radial nodes. Signed inputs are
retained. The common matter model and its approximations belong to the
caller; this operation does not compute halo physics or add SSC/noise.

Returns an owned symmetric [nobservable*nbin,nobservable*nbin] matrix,
with bin inside observable. Every entry retains increasing radial-node
sum order. No input or cosmology/likelihood state is changed.
"""
        probes_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<int>", probes, 1)
        pair_window_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", pair_window, 2)
        projected_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Cube<double>", projected, 3)
        measure_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", measure, 1)
        # The returned Armadillo matrix, exported by CARMA's caster.
        return np.asfortranarray(covariance_wrapper_cov.covariance_project_connected_cpp(
            probes_input,
            pair_window_input, projected_input, measure_input))

    module["covariance_project_connected"] = covariance_project_connected

    # spectra [nell,nfield,nfield], noise [nfield], rows [nobs,3] int32,
    # operators [4,nbin,nell], pair_area_sr2 [nbin], optional b_spectra
    # like spectra -> [nobs*nbin,nobs*nbin]. noise holds white-noise powers
    # in steradians: 1/n and sigma_e^2/n, with n per steradian (C lines 412-469).
    # Question (see the page, question 1): the shape noise is sigma_e^2/n here, the per-component sigma_comp^2/n
    # in gaussian_cov.c.
    def covariance_gaussian_real(
            spectra: object,
            noise: object,
            rows: object,
            operators: object,
            ell_min: int,
            area_sr: float,
            pair_area_sr2: object,
            b_spectra: object = None) -> np.ndarray:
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
survey area in steradians. All numeric arrays are float64;
rows is int32. Every internal crossed field pair is required.

Returns an owned symmetric [nobservable*nbin,nobservable*nbin] matrix,
with bins inside each observable. Pure noise is added analytically;
the multipole sum contains signal and mixed noise only. No likelihood
state is changed and no input is modified. This is a Gaussian fsky
calculation, not exact cut-sky mode coupling or non-Gaussian covariance.
"""
        # Question (see the page, question 2): the observed-shear convention, against the core convention that
        # covariance_limber_spectra returns.
        spectra_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Cube<double>", spectra, 3)
        noise_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", noise, 1)
        rows_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<int>", rows, 2)
        operators_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Cube<double>", operators, 3)
        pair_area_sr2_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", pair_area_sr2, 1)
        # None leaves b_input empty, which the wrapper reads as E only (C lines 436-440).
        b_input = np.empty((0, 0, 0))
        if b_spectra is not None:
            b_input = notebook_bindings_cov.notebook_input_cov("arma::Cube<double>", b_spectra, 3)
        # The returned Armadillo matrix, exported by CARMA's caster (C lines 441-444).
        return np.asfortranarray(covariance_wrapper_cov.covariance_gaussian_real_cpp(
            spectra_input,
            noise_input, rows_input, operators_input, ell_min, area_sr,
            pair_area_sr2_input, b_input))

    module["covariance_gaussian_real"] = covariance_gaussian_real

    # spectra [nell,nfield,nfield], noise [nfield] in steradians, pairs
    # [nobs,2] int32, operators [nband,nell] -> [nobs*nband,nobs*nband] (C lines 471-510).
    def covariance_gaussian_fourier(
            spectra: object,
            noise: object,
            pairs: object,
            operators: object,
            ell_min: int,
            area_sr: float) -> np.ndarray:
        """Compute a Gaussian bandpower matrix from supplied field spectra.

spectra[ell,field,field] contains observed signal on consecutive integer
multipoles starting at ell_min>=0. noise[field] is independent white
shot/shape power. pairs[observable,2] contains field IDs (A,B).
operators[band,ell] supplies normalized band weights; the supplied bands
may overlap. area_sr is the common survey area in steradians.
Use float64 arrays and int32 pairs. Internal crossed spectra
are required even when excluded from the measured bandpower vector.

Returns an owned symmetric [nobservable*nband,nobservable*nband] matrix,
with bands inside each observable. The harmonic Wick sum includes pure
noise. No state or input is changed. This fsky Gaussian calculation does
not include SSC, cNG or exact cut-sky mode coupling.
"""
        spectra_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Cube<double>", spectra, 3)
        noise_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", noise, 1)
        pairs_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<int>", pairs, 2)
        operators_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", operators, 2)
        # The returned Armadillo matrix, exported by CARMA's caster.
        return np.asfortranarray(covariance_wrapper_cov.covariance_gaussian_fourier_cpp(
            spectra_input,
            noise_input, pairs_input, operators_input, ell_min, area_sr))

    module["covariance_gaussian_fourier"] = covariance_gaussian_fourier
