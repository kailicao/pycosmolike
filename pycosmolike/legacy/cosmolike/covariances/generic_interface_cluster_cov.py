"""The registration of the cluster covariance bindings on a cluster project's module: the production layer on the
submodule `module.covariance`, then five notebook bindings with the same Python names on the module itself.

Translates cosmolike/covariances/generic_interface_cluster_cov.cpp and its header generic_interface_cluster_cov.hpp
(cocoa-cosmolike-core, 3ab49b0), namespace cosmolike_interface. The header declares only bind_covariance_cluster
(header lines 7-10: call bind_covariance(module) first; it creates the submodule). A pybind11 module is a dictionary
of the names it exposes; `module.def(name, lambda, doc, py::arg...)` becomes a nested function of that name, with
the docstring and the defaults of the binding, stored in the dictionary. Template arguments are a leading string
with the C++ type (`notebook_input_cov("arma::Col<double>", a, 1)`).
"""

import numpy as np

from pycosmolike.legacy.cosmolike.covariances import (
    cluster_interface_cov,
    cluster_wrapper_cov,
    notebook_bindings_cov,
)


# ---------------------------------------------------------------------------
# Register the cluster covariance layers on a cluster project's module.
#
# bind_production_cluster_cov adds the production bindings, which borrow
# C-contiguous NumPy inputs, to the submodule module.covariance created
# earlier by bind_covariance. These include production versions of the
# catalog readers phi_cluster, ncl_richness, bcl_richness and
# pcm_1h_richness; the project interface binds its own data-vector
# versions of those readers on module itself.
#
# The four notebook bindings below share the production names; their
# docstrings drop only the contiguity requirement. Each lambda checks the
# rank of every array argument and copies it with notebook_input_cov into
# an owning Armadillo container (float64, or int32 for richness),
# whatever the dtype and memory layout of the NumPy input. It forwards
# the scalars unchanged and calls the *_cpp wrapper of
# cluster_wrapper_cov.cpp. That wrapper repeats the production
# validation, calls the same C routine, and exports owned NumPy arrays
# through CARMA, so the axes and units in each docstring hold for both
# layers. Threading is that of the shared C routine:
# halo_samples_cluster_cov warms its core readers on the calling thread,
# and every C routine runs its own OpenMP loops.
# Question (see the page, question 1): the comment says four notebook
# bindings; the function registers five.
# ---------------------------------------------------------------------------
def bind_covariance_cluster(module: dict) -> None:
    """Register the cluster covariance bindings: production functions in the existing submodule
    module["covariance"], notebook functions on module. Call bind_covariance(module) first; it creates that
    submodule (header lines 7-9).

    Translates: cosmolike/covariances/generic_interface_cluster_cov.cpp#cosmolike_interface::bind_covariance_cluster
    (3ab49b0)

    Parameters: module, the project's module (a dictionary), changed in place.
    Returns: nothing.
    """
    # The production layer (C line 35).
    cluster_interface_cov.bind_production_cluster_cov(module)

    # The notebook covariance_cluster_halo_samples: the arrays copied, the wrapper called (C lines 37-75).
    def covariance_cluster_halo_samples(
            a: object,
            k: object,
            lnm: object,
            dlnm: object) -> dict:
        """Sample the initialized halo/richness model on covariance nodes.

Arguments (float64):
    a: [state], limits.a_min <= a < 1.
    k: [state,k], nonnegative wavenumbers in inverse c/H0.
    lnm: [mass], ln(M/[Msun/h]) inside the core sigma mass range.
    dlnm: [mass], positive quadrature weights for dlnM.
Returns:
    Owned weight[state,richness,mass], selected dn in (c/H0)^-3;
    bias[state,mass], dimensionless linear halo bias;
    profile[state,k,mass], (M/rho_m)*u_NFW in (c/H0)^3.
    Pass these arrays to covariance_cluster_moments for mass integration.
Scope:
    Requires initialized massless cosmology, NFW, lognormal richness
    selection and selection_model=0. The HMF amplitude follows the
    initialized cluster hmf_alpha_mode. No redshift-bin selection, low-mass
    completion, catalog normalization or environmental response is added.
    Core reader tables are warmed serially; model settings are not changed.
"""
        a_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", a, 1)
        k_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", k, 2)
        lnm_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", lnm, 1)
        dlnm_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", dlnm, 1)
        return cluster_wrapper_cov.covariance_cluster_halo_samples_cpp(
            a_input,
            k_input, lnm_input, dlnm_input)

    module["covariance_cluster_halo_samples"] = covariance_cluster_halo_samples

    # The notebook covariance_cluster_moments (C lines 77-118).
    def covariance_cluster_moments(
            weight: object,
            bias: object,
            profile: object) -> dict:
        """Integrate selected halo moments with supplied mass quadrature.

Arguments (float64; one consistent length unit L):
    weight: [state,selection,mass], dlnM*(dn/dlnM)*S_i, in L^-3.
        S_i is the membership probability, included ONCE, even for a
        same-halo correlation with multiple cluster legs. Weight >= 0.
    bias: [state,mass], finite linear halo bias, dimensionless.
    profile: [state,k,mass], finite (M/rho)*u(k|M), in L^3.
Returns:
    density[state,selection]: n_i; biased_density[state,selection]:
        integral dn S_i b. Both have units L^-3.
    J01[state,selection,k] and J11[state,selection,k], dimensionless.
    J02[state,selection,kpair], J03_KKQ[state,selection,kpair] and
        J03_KQQ[state,selection,kpair], with units L^3,L^6,L^6.
        Each named array owns its values. Pair order is the k-grid's
        upper triangle: (0,0),(0,1),...,(1,1),... .
    J_beta_mu = integral dn S_i b_beta product(profile), b_0=1, b_1=b.
Scope:
    These are unnormalized ingredients, not a covariance. No mass function,
    low-mass completion, survey mask, shot noise or catalog normalization is
    chosen. The fixed-selection interpretation requires S_i not to respond
    to the background overdensity; an environmental derivative is separate.
    Distinct exclusive observed categories share no same-halo term, even
    when their true-mass distributions overlap. Their different-halo and
    super-sample correlations must still be computed.
"""
        weight_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Cube<double>", weight, 3)
        bias_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", bias, 2)
        profile_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Cube<double>", profile, 3)
        return cluster_wrapper_cov.covariance_cluster_moments_cpp(
            weight_input,
            bias_input, profile_input)

    module["covariance_cluster_moments"] = covariance_cluster_moments

    # The notebook covariance_cluster_spectra; richness copied as int32 (C lines 120-182).
    def covariance_cluster_spectra(
            ell: object,
            distance: object,
            dchi: object,
            base: object,
            window: object,
            bias: object,
            power: object,
            profile: object,
            richness: object,
            nlens: int) -> dict:
        """Project every cluster-galaxy, cluster-source and cluster pair.

Arguments (float64, except richness as int32):
    ell: [nell], multipoles >= 2.
    distance, dchi: [nnode], positive transverse distances/radial weights.
    base: [nbase,nnode], biased galaxy windows followed by lensing windows.
    window, bias: [ncluster,nnode], normalized q_c and selected bias b_c.
    power: [nell,nnode], nonlinear matter P at k=(ell+1/2)/f_K.
    profile: [nrichness,nell,nnode], selected P_cm^1h on the same grid.
    richness: [ncluster], index of each category's selected profile.
    nlens: number of leading galaxy fields in base, from 0 to nbase.
Units:
    One length unit L for distance/dchi; windows L^-1; power/profile L^3.
    Bias and the returned angular spectra are dimensionless.
Returns:
    Owned arrays cluster_base[nell,ncluster,nbase] and
    cluster_cluster[nell,ncluster,ncluster], the latter exactly symmetric.
Model:
    cc and cg use biased nonlinear matter power. Only cluster lensing
    adds the selected halo's own mass profile. Source spectra include the
    core harmonic spin factor. No noise, IA, magnification, RSD, non-Limber
    correction or estimator transform is included. No global state changes.
    Validate field positivity with catalog noise before Gaussian assembly.
"""
        ell_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", ell, 1)
        distance_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", distance, 1)
        dchi_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", dchi, 1)
        base_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", base, 2)
        window_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", window, 2)
        bias_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", bias, 2)
        power_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", power, 2)
        profile_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Cube<double>", profile, 3)
        richness_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<int>", richness, 1)
        return cluster_wrapper_cov.covariance_cluster_spectra_cpp(
            ell_input,
            distance_input, dchi_input, base_input, window_input, bias_input,
            power_input, profile_input, richness_input, nlens)

    module["covariance_cluster_spectra"] = covariance_cluster_spectra

    # The notebook covariance_cluster_nonlimber; its docstring is the macro CLUSTER_NONLIMBER_DOC of
    # cluster_wrapper_cov.hpp, its defaults the binding's (C lines 184-202).
    def covariance_cluster_nonlimber(
            a_edges: object,
            nquad: int,
            nwindow: int,
            include_rsd: bool,
            nonlimber_lmax: int,
            nonlimber_nchi: int = 4097,
            nonlimber_chi_min: float = 1.0e-6) -> dict:
        edges_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", a_edges, 1)
        return cluster_wrapper_cov.covariance_cluster_nonlimber_cpp(
            edges_input, nquad, nwindow, include_rsd, nonlimber_lmax,
            nonlimber_nchi, nonlimber_chi_min)

    covariance_cluster_nonlimber.__doc__ = cluster_wrapper_cov.CLUSTER_NONLIMBER_DOC
    module["covariance_cluster_nonlimber"] = covariance_cluster_nonlimber

    # The notebook covariance_counts_shell (C lines 204-241).
    def covariance_counts_shell(
            distance: object,
            density: object,
            derivative: object,
            area_sr: float) -> dict:
        """Convert selected abundances into count densities and responses.

Arguments:
    distance: float64 [nnode], positive f_K in one chosen length unit L.
    density: float64 [ncount,nnode], selected abundance in L^-3,
        including richness probability, completeness and redshift selection.
    derivative: same shape, d(density)/d(delta_b), in L^-3. For a fixed
        selection this is the selected, bias-weighted halo abundance.
    area_sr: angular area, in steradians, inside (0,4*pi].
Returns:
    Dict with owned shell_density and shell_response arrays, both
    [ncount,nnode] in L^-1. Neither contains radial quadrature weights.
    Integrating shell_density over dchi gives the expected counts.
    Use shell_response with the same background kernel and two-point
    responses to assemble count-count and count-two-point SSC.
Scope:
    No mass-selection model, Poisson noise, non-SSC cross term or radial
    integration is added. No global interface state is changed.
"""
        distance_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", distance, 1)
        density_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", density, 2)
        derivative_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Mat<double>", derivative, 2)
        return cluster_wrapper_cov.covariance_counts_shell_cpp(
            distance_input,
            density_input, derivative_input, area_sr)

    module["covariance_counts_shell"] = covariance_counts_shell
