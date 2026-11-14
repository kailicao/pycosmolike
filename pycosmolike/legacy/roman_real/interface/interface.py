"""The Roman real-space project's pybind11 module, cosmolike_roman_real_interface: about 90 Python names, each
bound to a function of the core's C++ interface, directly or through a short lambda.

Translates roman_real/interface/interface.cpp (cocoa_roman_real, 0559522). The module holds no physics; what is
specific to Roman is the data vector: real space (N = 0), three probes (M = 3), in the order {0, 1, 2} (xi_pm,
gamma_t, w).

A pybind11 module is a dictionary of the names it exposes (README, Conventions: Outside libraries): `m.def(name, f, doc,
py::arg...)` becomes a nested function of that name, with the binding's docstring and defaults, stored as
`m[name]`, calling the bound function through its module; `m.attr(a) = ...` is `m[a] = ...`, `m.doc() = ...` is
`m["__doc__"] = ...`. pybind11's argument checks (`.none(false)` refuses None, `.noconvert()` refuses a value of
another type) and its return-value policies are not reproduced; each binding's comment keeps them. pybind11's
`stl.h` casts a returned `std::vector` to a Python list, hence `.tolist()` where a lambda returns
`arma::conv_to<std::vector<...>>::from(...)`; a returned Armadillo object (through CARMA) is a NumPy array, as the
callee returns it. A name bound twice is pybind11's overload chain, reproduced by `def_overload` below.

Template calls (`init_data_Mx2pt_N<0,3>(...)`) pass the template's integer arguments first
(`generic_interface.init_data_Mx2pt_N(0, 3, ...)`); the brace list `{0, 1, 2}` (an `arma::Col<int>::fixed<3>`) is
an int32 array. Overloads are numbered as the site numbers them, in the order of the .cpp (or of the header, for a
class's inline members): `init_baryons_contamination_2` is the two-string overload, `C_ss_tomo_limber_cpp_2` the
scalar one, `dlnC_ss_dlnk_tomo_limber_cpp_2` the vector one, `BaryonScenario.set_scenarios_2` the two-string one,
`IP.get_mask_2` (and `get_dv_masked_2`, `get_inv_cov_masked_2`) the one without an index.
"""

import inspect

import numpy as np

from pycosmolike.legacy import log
from pycosmolike.legacy import omp
from pycosmolike.legacy.cosmolike import baryons
from pycosmolike.legacy.cosmolike import cosmo2D_scuts_wrapper
from pycosmolike.legacy.cosmolike import cosmo2D_wrapper
from pycosmolike.legacy.cosmolike import generic_interface
from pycosmolike.legacy.cosmolike import halo_wrapper
from pycosmolike.legacy.cosmolike.covariances import generic_interface_cov


# The build switch of the covariance bindings (C lines 46-48, 53-58): the Makefile defines COSMOLIKE_NO_COVARIANCE
# only when IGNORE_COSMOLIKE_ROMAN_REAL_COVARIANCE is set (MakefileCosmolike, lines 250-259); the default build
# leaves it undefined, so the covariance bindings are included.
COSMOLIKE_NO_COVARIANCE = False


# ---------------------------------------------------------------------------
# pybind11's overload chain (not in the C++: pybind11's own behavior)
# ---------------------------------------------------------------------------

def def_overload(m: dict, name: str, f: object, kinds: tuple) -> None:
    """Register f under name; a name already registered becomes a chain of overloads, tried in registration order,
    as pybind11 does when `m.def` is called twice with one name.

    Not a translation of a C++ function: pybind11's dispatch, simplified. An overload is taken when the arguments
    bind to its parameters and each is a scalar or an array as its C++ type says (`kinds`, one of "scalar" or
    "array" per parameter); pybind11 also tries a pass without conversions first, and refuses a non-float for a
    `noconvert` double, which this does not reproduce. Every overloaded name in this module differs by the count or
    the scalar/array kind of its arguments.

    Parameters: m, the module's dictionary (changed in place); name, the Python name; f, the overload; kinds, the
        kind of each of f's parameters, in order.
    Returns: nothing.
    """
    f.kinds = dict(zip(inspect.signature(f).parameters, kinds))
    if name not in m:
        m[name] = f
        return
    overloads = list(getattr(m[name], "overloads", [m[name]])) + [f]

    def dispatch(*args, **kwargs):
        for g in overloads:
            try:
                bound = inspect.signature(g).bind(*args, **kwargs)
            except TypeError:
                continue
            if all((np.ndim(v) == 0) == (g.kinds[p] == "scalar") for p, v in bound.arguments.items()):
                return g(*args, **kwargs)
        raise TypeError("%s(): incompatible function arguments" % name)

    dispatch.overloads = overloads
    dispatch.__name__ = name
    dispatch.__doc__ = "\n".join("%s. %s" % (i + 1, g.__doc__) for i, g in enumerate(overloads))
    m[name] = dispatch


# ---------------------------------------------------------------------------
# The module definition
# ---------------------------------------------------------------------------

def PYBIND11_MODULE(m: dict) -> None:
    """Fill the module cosmolike_roman_real_interface: BLAS made single-threaded, the covariance bindings, then every
    binding of the Roman real-space project, in the file's order. Importing the extension runs it once, on the
    module's dictionary.

    Translates: roman_real/interface/interface.cpp#PYBIND11_MODULE (0559522)

    Parameters: m, the module's dictionary (the C++'s `m`, named cosmolike_roman_real_interface), changed in place.
    Returns: nothing.
    """
    # BLAS single-threaded, so that it does not compete with CosmoLike's OpenMP threads (C line 52).
    generic_interface.set_blas_single_threaded()

    # The covariance bindings, unless the build leaves them out (C lines 53-58).
    if not COSMOLIKE_NO_COVARIANCE:
        generic_interface_cov.bind_covariance(m)
        m["has_covariance"] = True
    else:
        m["has_covariance"] = False

    # The module's docstring (C line 59).
    m["__doc__"] = "CosmoLike Interface for roman-Y1 3x2pt Module"

    # --------------------------------------------------------------------
    # INIT FUNCTIONS
    # --------------------------------------------------------------------

    # init_ntable_lmax; lmax refuses None (C lines 64-68).
    def init_ntable_lmax(lmax: int = 75000) -> None:
        """Init accuracy and sampling Boost (may slow down Cosmolike a lot)"""
        # Question 1 (see the page): the docstring describes another function (this one sets Ntable.LMAX).
        generic_interface.init_ntable_lmax(lmax)

    m["init_ntable_lmax"] = init_ntable_lmax

    # init_ntable_ell_internal; nell_internal refuses None (C lines 70-76).
    def init_ntable_ell_internal(nell_internal: int = 192) -> None:
        """Coarse exact-quadrature ell nodes of the C_ss/C_gs/C_gk/C_ks tables and of the scale-cut tables' ell axis, cubic-spline upsampled to N_ell; 0 = exact per-node quadrature"""  # noqa: E501
        generic_interface.init_ntable_ell_internal(nell_internal)

    m["init_ntable_ell_internal"] = init_ntable_ell_internal

    # init_ntable_dcx_dlnk_nlnk_internal; nlnk_internal refuses None (C lines 78-85).
    def init_ntable_dcx_dlnk_nlnk_internal(nlnk_internal: int = 128) -> None:
        """Coarse exact ln k nodes of the scale-cut machinery (the dC tables and the dlnxi/dlnw caches), cubic upsampled; the ell axis follows N_ell_internal; default 128 of the 256 grid, 0 = exact"""  # noqa: E501
        generic_interface.init_ntable_dcx_dlnk_nlnk_internal(nlnk_internal)

    m["init_ntable_dcx_dlnk_nlnk_internal"] = init_ntable_dcx_dlnk_nlnk_internal

    # init_ntable_nm_internal; nm_internal refuses None (C lines 87-92).
    def init_ntable_nm_internal(nm_internal: int = 192) -> None:
        """Coarse exact nodes of the sigma^2(M) halo-model table, cubic-spline upsampled to N_M in ln sigma^2; 0 = exact"""  # noqa: E501
        generic_interface.init_ntable_nm_internal(nm_internal)

    m["init_ntable_nm_internal"] = init_ntable_nm_internal

    # init_ntable_halo_ia_lmax; halo_ia_lmax refuses None (C lines 94-99).
    def init_ntable_halo_ia_lmax(halo_ia_lmax: int = 6) -> None:
        """Highest multipole of the halo-model IA satellite profile: 2, 4 or 6 (Fortuna et al. 2021: 6)"""
        generic_interface.init_ntable_halo_ia_lmax(halo_ia_lmax)

    m["init_ntable_halo_ia_lmax"] = init_ntable_halo_ia_lmax

    # sigma2 binds compute_sigma2; M refuses None (C lines 101-108).
    def sigma2(M: float, a: float = 1.0, field: int = 0) -> float:
        """Mass variance sigma^2(M,a) from FFTLog; M in M_sun/h, field 0 = total matter, 1 = cold dark matter + baryons"""  # noqa: E501
        return generic_interface.compute_sigma2(M, a, field)

    m["sigma2"] = sigma2

    # init_accuracy_boost; both arguments refuse None (C lines 110-115).
    def init_accuracy_boost(accuracy_boost: float = 1.0, integration_accuracy: int = 0) -> None:
        """Init accuracy and sampling Boost (may slow down Cosmolike a lot)"""
        generic_interface.init_accuracy_boost(accuracy_boost, integration_accuracy)

    m["init_accuracy_boost"] = init_accuracy_boost

    # init_photoz_histogram_akima; both arguments refuse None (C lines 117-122).
    def init_photoz_histogram_akima(enabled: int = 0, preparation_factor: int = 3) -> None:
        """Select n(z): 0 original midpoint curve, 1 histogram + Akima"""
        generic_interface.init_photoz_histogram_akima(enabled, preparation_factor)

    m["init_photoz_histogram_akima"] = init_photoz_histogram_akima

    # init_photoz_conventions; both arguments refuse None (C lines 124-130).
    def init_photoz_conventions(interpolation_type: int = 0, zmid_convention: int = 0) -> None:
        """Set the n(z) interpolation type (0: cspline, 1: linear, 2+: steffen) and the n(z) file z-column convention (0: Z_LOW, 1: Z_MID)"""  # noqa: E501
        generic_interface.init_photoz_conventions(interpolation_type, zmid_convention)

    m["init_photoz_conventions"] = init_photoz_conventions

    # init_fpt_internal_boost; internal_boost refuses None (C lines 132-137).
    def init_fpt_internal_boost(internal_boost: float = 1.0) -> None:
        """Set the C-FAST-PT internal (convolution) grid as a fraction of the output table (1.0 = grids equal, the exact legacy path)"""  # noqa: E501
        # Test 1 (see the page): the binding's default 1.0 against the core's 0.5.
        generic_interface.init_fpt_internal_boost(internal_boost)

    m["init_fpt_internal_boost"] = init_fpt_internal_boost

    # init_nonlimber_accuracy_boost; nonlimber_boost refuses None (C lines 139-144).
    def init_nonlimber_accuracy_boost(nonlimber_boost: float = 1.0) -> None:
        """Refine the non-Limber FFTLog chi grid (Ntable.NL_Nchi) on top of the accuracy boost (1.0 = the accuracy boost alone)"""  # noqa: E501
        generic_interface.init_nonlimber_accuracy_boost(nonlimber_boost)

    m["init_nonlimber_accuracy_boost"] = init_nonlimber_accuracy_boost

    # init_adopt_limber_gs; adopt_limber_gs refuses None (C lines 146-151).
    def init_adopt_limber_gs(adopt_limber_gs: int = 0) -> None:
        """Galaxy-galaxy lensing: 0 = non-Limber below limits.LMAX_NOLIMBER (default), 1 = Limber at every multipole"""  # noqa: E501
        # Question 2 (see the page): "(default)" is only this argument's; initial_setup leaves ggl Limber (1).
        generic_interface.init_adopt_limber_gs(adopt_limber_gs)

    m["init_adopt_limber_gs"] = init_adopt_limber_gs

    # init_adopt_limber_gg; adopt_limber_gg refuses None (C lines 153-158).
    def init_adopt_limber_gg(adopt_limber_gg: int = 0) -> None:
        """Galaxy clustering: 0 = non-Limber below limits.LMAX_NOLIMBER, 1 = Limber at every multipole"""
        generic_interface.init_adopt_limber_gg(adopt_limber_gg)

    m["init_adopt_limber_gg"] = init_adopt_limber_gg

    # init_include_HOD_GX; include_HOD_GX refuses None (C lines 160-165).
    def init_include_HOD_GX(include_HOD_GX: int = 0) -> None:
        """Galaxy probes: 0 = perturbative galaxy bias (default), 1 = halo-model (HOD) galaxy power from halo.c (needs adopt_limber_gg = 1)"""  # noqa: E501
        # Question 2 (see the page): the yaml files say both adopt_limber_gg and adopt_limber_gs must be 1.
        generic_interface.init_include_HOD_GX(include_HOD_GX)

    m["init_include_HOD_GX"] = init_include_HOD_GX

    # init_include_halo_IA; include_halo_IA refuses None (C lines 167-172).
    def init_include_halo_IA(include_halo_IA: int = 0) -> None:
        """Cosmic shear and ggl: 0 = the init_IA model (default), 1 = halo-model IA (Fortuna et al. 2021; NLA, Limber gs, no HOD)"""  # noqa: E501
        generic_interface.init_include_halo_IA(include_halo_IA)

    m["init_include_halo_IA"] = init_include_halo_IA

    # init_baryons_contamination, the two-string overload (py::overload_cast<std::string, std::string>); both
    # arguments refuse None (C lines 175-181).
    def init_baryons_contamination(sim: str, allsims: str) -> None:
        """Init data vector contamination (on the matter power spectrum) with baryons"""
        generic_interface.init_baryons_contamination_2(sim, allsims)

    m["init_baryons_contamination"] = init_baryons_contamination

    # init_bias; bias_model refuses None; return_value_policy::move (C lines 183-188).
    def init_bias(bias_model: np.ndarray) -> None:
        """Set the bias modeling choices"""
        generic_interface.init_bias(bias_model)

    m["init_bias"] = init_bias

    # init_binning binds init_binning_real_space; ntheta_bins refuses None and non-integers, the others None
    # (C lines 190-196).
    def init_binning(ntheta_bins: int, theta_min_arcmin: float, theta_max_arcmin: float) -> None:
        """Init Bining related variables"""
        generic_interface.init_binning_real_space(ntheta_bins, theta_min_arcmin, theta_max_arcmin)

    m["init_binning"] = init_binning

    # init_cosmo_runmode; is_linear refuses None (C lines 198-202).
    def init_cosmo_runmode(is_linear: bool) -> None:
        """Init Run Mode (should we force the matter power spectrum to be linear)"""
        generic_interface.init_cosmo_runmode(is_linear)

    m["init_cosmo_runmode"] = init_cosmo_runmode

    # init_data_real: the lambda calls the template init_data_Mx2pt_N<0,3> with the order {0, 1, 2}; the three
    # arguments refuse None (C lines 204-213).
    def init_data_real(COV: str, MASK: str, DATA: str) -> None:
        """Load covariance matrix, mask (vec of 0/1s) and data vector"""
        cov = COV; mask = MASK; data = DATA  # the lambda's parameter names
        generic_interface.init_data_Mx2pt_N(0, 3, cov, mask, data, np.array([0, 1, 2], dtype=np.int32))

    m["init_data_real"] = init_data_real

    # init_ggl_exclude; ggl_exclude refuses None (C lines 215-219).
    def init_ggl_exclude(ggl_exclude: np.ndarray) -> None:
        """Set lens-source tomo bin pairs excluded in galaxy-galaxy lensing"""
        generic_interface.init_ggl_exclude(ggl_exclude)

    m["init_ggl_exclude"] = init_ggl_exclude

    # init_IA binds init_IA_fastpt; the three arguments refuse None and non-integers (C lines 221-227).
    def init_IA(ia_model: int, ia_redshift_evolution: int, ia_code: int) -> None:
        """Init IA related options"""
        generic_interface.init_IA_fastpt(ia_model, ia_redshift_evolution, ia_code)

    m["init_IA"] = init_IA

    # init_probes; possible_probes refuses None (C lines 229-233).
    def init_probes(possible_probes: str) -> None:
        """Init Probes (cosmic shear or 2x2pt or 3x2pt...)"""
        generic_interface.init_probes(possible_probes)

    m["init_probes"] = init_probes

    # initial_setup (C lines 235-238).
    def initial_setup() -> None:
        """Initialize Cosmolike Variables to their Default Values"""
        generic_interface.initial_setup()

    m["initial_setup"] = initial_setup

    # init_redshift_distributions_from_files; the files refuse None, the counts None and non-integers
    # (C lines 240-247).
    def init_redshift_distributions_from_files(
            lens_multihisto_file: str,
            lens_ntomo: int,
            source_multihisto_file: str,
            source_ntomo: int) -> None:
        """Init lens and source n(z) from files"""
        generic_interface.init_redshift_distributions_from_files(
            lens_multihisto_file, lens_ntomo, source_multihisto_file, source_ntomo)

    m["init_redshift_distributions_from_files"] = init_redshift_distributions_from_files

    # init_survey_parameters binds init_survey; the three arguments refuse None (C lines 249-255).
    def init_survey_parameters(surveyname: str, area: float, sigma_e: float) -> None:
        """Init Survey Parameters"""
        generic_interface.init_survey(surveyname, area, sigma_e)

    m["init_survey_parameters"] = init_survey_parameters

    # read_redshift_distributions binds read_redshift_distributions_from_files; the files refuse None, the counts
    # None and non-integers; return_value_policy::move (C lines 257-265).
    def read_redshift_distributions(
            lens_multihisto_file: str,
            lens_ntomo: int,
            source_multihisto_file: str,
            source_ntomo: int) -> tuple:
        """Read n(z) lens and source from files (same way as old cosmolike)"""
        return generic_interface.read_redshift_distributions_from_files(
            lens_multihisto_file, lens_ntomo, source_multihisto_file, source_ntomo)

    m["read_redshift_distributions"] = read_redshift_distributions

    # set_IA_PS; every argument refuses None (C lines 267-275).
    def set_IA_PS(PS: np.ndarray, kmin: float, kmax: float, cutoff: float, N: int) -> None:
        """Set FPTIA if FASTPT is called"""
        generic_interface.set_IA_PS(PS, kmin, kmax, cutoff, N)

    m["set_IA_PS"] = set_IA_PS

    # set_bias_PS; every argument refuses None (C lines 277-286).
    def set_bias_PS(PS: np.ndarray, kmin: float, kmax: float, cutoff: float, sigma4: float, N: int) -> None:
        """Set FPTbias if FASTPT is called"""
        generic_interface.set_bias_PS(PS, kmin, kmax, cutoff, sigma4, N)

    m["set_bias_PS"] = set_bias_PS

    # init_lens_sample_size binds set_lens_sample_size; Ntomo refuses None and non-integers (C lines 288-292).
    def init_lens_sample_size(Ntomo: int) -> None:
        """Set the lens number of tomo bins"""
        generic_interface.set_lens_sample_size(Ntomo)

    m["init_lens_sample_size"] = init_lens_sample_size

    # init_source_sample_size binds set_source_sample_size; Ntomo refuses None and non-integers (C lines 294-298).
    def init_source_sample_size(Ntomo: int) -> None:
        """Set the source number of tomo bins"""
        generic_interface.set_source_sample_size(Ntomo)

    m["init_source_sample_size"] = init_source_sample_size

    # init_ntomo_powerspectra (C lines 300-303).
    def init_ntomo_powerspectra() -> None:
        """Set the number of power spectra"""
        generic_interface.init_ntomo_powerspectra()

    m["init_ntomo_powerspectra"] = init_ntomo_powerspectra

    # --------------------------------------------------------------------
    # SET FUNCTIONS
    # --------------------------------------------------------------------

    # set_omp_threads: the OpenMP thread count (the #ifdef _OPENMP branch, which the build takes), then BLAS made
    # single-threaded again (C lines 308-320).
    def set_omp_threads(n: int) -> None:
        """Set the OpenMP thread count for cosmolike's internal parallel regions. Must be called before any compute_* function if you've set because some Python libraries silently call omp_set_num_threads(1)"""  # noqa: E501
        # Question 1 (see the page): the docstring's sentence is unfinished ("if you've set because ...").
        if n > 0: omp.omp_set_num_threads(n)
        generic_interface.set_blas_single_threaded()

    m["set_omp_threads"] = set_omp_threads

    # set_distances: the lambda logs, calls set_distances, logs; both arguments refuse None;
    # return_value_policy::move (C lines 322-335).
    def set_distances(z: np.ndarray, chi: np.ndarray) -> None:
        """Set Distance (Cosmology)"""
        log.spdlog_debug("\x1b[90m{}\x1b[0m: Begins", "set_distances")
        generic_interface.set_distances(z, chi)
        log.spdlog_debug("\x1b[90m{}\x1b[0m: Ends", "set_distances")

    m["set_distances"] = set_distances

    # set_cosmology: the one binding with logic of its own; the first nine arguments refuse None;
    # return_value_policy::move (C lines 337-402). The defaults: omegab 0.0, z_G an empty list (pybind11 casts the
    # default std::vector<double>() to []), omegan2 0.0 (Omega_nu h^2 of the massive neutrinos, CAMB's omnuh2),
    # lnP_linear_cb an empty list (ln P_cb [(Mpc/h)^3], flattened as lnP_linear; empty = none).
    def set_cosmology(
            omegam: float,
            H0: float,
            log10k_2D: np.ndarray,
            z_2D: np.ndarray,
            lnP_linear: np.ndarray,
            lnP_nonlinear: np.ndarray,
            G: np.ndarray,
            z_1D: np.ndarray,
            chi: np.ndarray,
            omegab: float = 0.0,
            z_G: list = [],  # pybind11's default object, shared between calls, never changed
            omegan2: float = 0.0,
            lnP_linear_cb: list = []) -> None:
        """Set Cosmological Parameters, Distance, Matter Power Spectrum, Growth Factor, and the massive-neutrino density and linear P_cb of the halo model"""  # noqa: E501
        # The lambda's parameter names (C lines 338-350).
        omega_matter = omegam
        hubble = H0
        io_log10k_2D = log10k_2D
        io_z_2D = z_2D
        io_lnP_linear = lnP_linear
        io_lnP_nonlinear = lnP_nonlinear
        io_G = G
        io_z_1D = z_1D
        io_chi = chi
        omega_baryon = omegab
        io_z_G = z_G
        omega_nu_h2 = omegan2
        io_lnP_linear_cb = lnP_linear_cb

        # The parameters, then the linear power spectrum (C lines 352-356).
        log.spdlog_debug("\x1b[90m{}\x1b[0m: Begins", "set_cosmology")
        generic_interface.set_cosmological_parameters(omega_matter, omega_baryon, hubble,
                                                      omega_nu_h2)
        generic_interface.set_linear_power_spectrum(io_log10k_2D, io_z_2D, io_lnP_linear)

        # the linear P_cb (cold dark matter + baryons) on the grid of
        # lnP_linear, after it: sigma_cb^2(M,a) supplies
        # all halo statistics. An empty list removes the table of
        # the previous call, so a stale P_cb is never read.
        # (C lines 357-367; arma::Col<double>(io_lnP_linear_cb) is a float64 copy.)
        if len(io_lnP_linear_cb) == 0:
            generic_interface.clear_linear_power_spectrum_cb()
        else:
            generic_interface.set_linear_power_spectrum_cb(io_log10k_2D, io_z_2D,
                                                           np.array(io_lnP_linear_cb, dtype=np.float64))

        # The nonlinear power spectrum (C line 368).
        generic_interface.set_non_linear_power_spectrum(io_log10k_2D, io_z_2D, io_lnP_nonlinear)

        # growfac reads G linearly in z: the likelihood samples G on its
        # dense 1D grid (z_G) instead of the coarse z_2D grid of the power
        # spectra (whose size CAMB's transfer redshifts cap), because the
        # halo model, the IA amplitudes and f_growth inherit the error of
        # that linear read. Without z_G, G is sampled on z_2D.
        # (C lines 369-379.)
        if len(io_z_G) == 0:
            generic_interface.set_growth(io_z_2D, io_G)
        else:
            generic_interface.set_growth(np.array(io_z_G, dtype=np.float64), io_G)

        # The distances (C lines 380-381).
        generic_interface.set_distances(io_z_1D, io_chi)
        log.spdlog_debug("\x1b[90m{}\x1b[0m: Ends", "set_cosmology")

    m["set_cosmology"] = set_cosmology

    # set_baryon_pcs: the lambda loads the components into the BaryonScenario singleton; eigenvectors refuses None
    # (C lines 404-412).
    def set_baryon_pcs(eigenvectors: np.ndarray) -> None:
        """Load baryonic principal components from numpy array"""
        log.spdlog_debug("\x1b[90m{}\x1b[0m: Begins", "set_baryon_pcs")
        generic_interface.BaryonScenario.get_instance().set_pcs(eigenvectors)
        log.spdlog_debug("\x1b[90m{}\x1b[0m: Ends", "set_baryon_pcs")

    m["set_baryon_pcs"] = set_baryon_pcs

    # set_nuisance_ia binds set_nuisance_IA; the three arguments refuse None; return_value_policy::move
    # (C lines 414-421).
    def set_nuisance_ia(A1: np.ndarray, A2: np.ndarray, B_TA: np.ndarray) -> None:
        """Set nuisance Intrinsic Aligment (IA) amplitudes"""
        generic_interface.set_nuisance_IA(A1, A2, B_TA)

    m["set_nuisance_ia"] = set_nuisance_ia

    # set_nuisance_bias binds set_nuisance_bias_fastpt; the five arguments refuse None; return_value_policy::move
    # (C lines 423-432).
    def set_nuisance_bias(
            B1: np.ndarray,
            B2: np.ndarray,
            B_MAG: np.ndarray,
            B3nl: np.ndarray,
            BK: np.ndarray) -> None:
        """Set nuisance Bias Parameters"""
        generic_interface.set_nuisance_bias_fastpt(B1, B2, B_MAG, B3nl, BK)

    m["set_nuisance_bias"] = set_nuisance_bias

    # set_nuisance_shear_calib; M refuses None; return_value_policy::move (C lines 434-439).
    def set_nuisance_shear_calib(M: np.ndarray) -> None:
        """Set nuisance shear calibration amplitudes"""
        generic_interface.set_nuisance_shear_calib(M)

    m["set_nuisance_shear_calib"] = set_nuisance_shear_calib

    # set_nuisance_shear_photoz; bias refuses None; return_value_policy::move (C lines 441-446).
    def set_nuisance_shear_photoz(bias: np.ndarray) -> None:
        """Set nuisance shear photo-z bias amplitudes"""
        generic_interface.set_nuisance_shear_photoz(bias)

    m["set_nuisance_shear_photoz"] = set_nuisance_shear_photoz

    # set_nuisance_clustering_photoz; bias has no .none(false), unlike its neighbors (pybind11 still refuses None
    # for an arma::Col); return_value_policy::move (C lines 448-453).
    def set_nuisance_clustering_photoz(bias: np.ndarray) -> None:
        """Set nuisance clustering shear photo-z bias amplitudes"""
        generic_interface.set_nuisance_clustering_photoz(bias)

    m["set_nuisance_clustering_photoz"] = set_nuisance_clustering_photoz

    # set_point_mass: the lambda loads the amplitudes into the PointMass singleton; PMV refuses None
    # (C lines 455-461).
    def set_point_mass(PMV: np.ndarray) -> None:
        """Set the point mass amplitudes"""
        PM = PMV  # the lambda's parameter name
        generic_interface.PointMass.get_instance().set_pm_vector(PM)

    m["set_point_mass"] = set_point_mass

    # set_log_level_debug (C lines 463-468).
    def set_log_level_debug() -> None:
        """Set the SPDLOG level to debug"""
        log.spdlog_set_level(log.spdlog_level_debug)

    m["set_log_level_debug"] = set_log_level_debug

    # set_log_level_info (C lines 470-475).
    def set_log_level_info() -> None:
        """Set the SPDLOG level to info"""
        log.spdlog_set_level(log.spdlog_level_info)

    m["set_log_level_info"] = set_log_level_info

    # set_lens_sample; nofz refuses None (C lines 477-481).
    def set_lens_sample(nofz: np.ndarray) -> None:
        """Set the lens n(z) from a numpy n(z) histogram"""
        generic_interface.set_lens_sample(nofz)

    m["set_lens_sample"] = set_lens_sample

    # set_source_sample; nofz refuses None (C lines 483-487).
    def set_source_sample(nofz: np.ndarray) -> None:
        """Set the source n(z) from a numpy n(z) histogram"""
        generic_interface.set_source_sample(nofz)

    m["set_source_sample"] = set_source_sample

    # --------------------------------------------------------------------
    # reset FUNCTIONS
    # --------------------------------------------------------------------

    # reset_bary_struct, a C function of baryons.c (C lines 493-496).
    def reset_bary_struct() -> None:
        """Set the Baryon Functions to not contaminate the MPS w/ Baryon effects"""
        baryons.reset_bary_struct()

    m["reset_bary_struct"] = reset_bary_struct

    # --------------------------------------------------------------------
    # COMPUTE FUNCTIONS (relevant for emulators)
    # --------------------------------------------------------------------

    # compute_add_fpm_3x2pt_real_any_order: shear calibration and point mass (P = 1) or calibration alone (P = 0)
    # added to a theory vector computed elsewhere, masked rows zeroed; both arguments refuse None;
    # return_value_policy::move (C lines 501-519).
    def compute_add_fpm_3x2pt_real_any_order(datavector: np.ndarray, force_exclude_pm: int) -> list:
        """Add fast shear calibration parameters to the theoretical data vector."""
        # Question 1 (see the page): it also adds the point mass and zeroes masked rows.
        dv = datavector  # the lambda's parameter name
        res = None  # arma::Col<double> res, empty
        if force_exclude_pm == 1:
            res = generic_interface.compute_add_calib_and_set_mask_Mx2pt_N(
                0, 3, 0, dv, np.array([0, 1, 2], dtype=np.int32))
        else:
            res = generic_interface.compute_add_calib_and_set_mask_Mx2pt_N(
                0, 3, 1, dv, np.array([0, 1, 2], dtype=np.int32))
        return res.tolist()

    m["compute_add_fpm_3x2pt_real_any_order"] = compute_add_fpm_3x2pt_real_any_order

    # compute_add_fpm_3x2pt_real_any_order_with_pcs: the same, then the baryonic principal components with
    # amplitudes Q; the three arguments refuse None; return_value_policy::move (C lines 521-542).
    def compute_add_fpm_3x2pt_real_any_order_with_pcs(
            datavector: np.ndarray,
            Q: np.ndarray,
            force_exclude_pm: int) -> list:
        """Add fast shear calibration parameters to the theoretical data vector."""
        dv = datavector  # the lambda's parameter name
        res = None  # arma::Col<double> res, empty
        if force_exclude_pm == 1:
            res = generic_interface.compute_add_calib_and_set_mask_Mx2pt_N(
                0, 3, 0, dv, np.array([0, 1, 2], dtype=np.int32))
        else:
            res = generic_interface.compute_add_calib_and_set_mask_Mx2pt_N(
                0, 3, 1, dv, np.array([0, 1, 2], dtype=np.int32))
        return generic_interface.compute_add_baryons_pcs(Q, res).tolist()

    m["compute_add_fpm_3x2pt_real_any_order_with_pcs"] = compute_add_fpm_3x2pt_real_any_order_with_pcs

    # compute_data_vector_3x2pt_real_sizes: the three block sizes, from the template
    # compute_data_vector_Mx2pt_N_sizes<0,3>; return_value_policy::move (C lines 544-553).
    def compute_data_vector_3x2pt_real_sizes() -> list:
        """Returns the data vector sizes of each 2pt correlation function"""
        return generic_interface.compute_data_vector_Mx2pt_N_sizes(0, 3).tolist()

    m["compute_data_vector_3x2pt_real_sizes"] = compute_data_vector_3x2pt_real_sizes

    # --------------------------------------------------------------------
    # COMPUTE FUNCTIONS
    # --------------------------------------------------------------------

    # compute_data_vector_masked: the template compute_Mx2pt_N_masked<0,3> with the order {0, 1, 2};
    # return_value_policy::move (C lines 558-566).
    def compute_data_vector_masked() -> list:
        """Compute theoretical data vector. Masked dimensions are filled w/ zeros"""
        return generic_interface.compute_Mx2pt_N_masked(0, 3, np.array([0, 1, 2], dtype=np.int32)).tolist()

    m["compute_data_vector_masked"] = compute_data_vector_masked

    # compute_data_vector_masked_with_baryon_pcs: the same, then the baryonic principal components (Q, a
    # std::vector, becomes the arma::Col<double> the callee takes); Q refuses None; return_value_policy::move
    # (C lines 568-579).
    def compute_data_vector_masked_with_baryon_pcs(Q: list) -> list:
        """Compute theoretical data vector, including contributions from baryonic principal components. Masked dimensions are filled w/ zeros"""  # noqa: E501
        res = generic_interface.compute_Mx2pt_N_masked(0, 3, np.array([0, 1, 2], dtype=np.int32))
        return generic_interface.compute_add_baryons_pcs(np.array(Q, dtype=np.float64), res).tolist()

    m["compute_data_vector_masked_with_baryon_pcs"] = compute_data_vector_masked_with_baryon_pcs

    # compute_chi2: the IP singleton's get_chi2; datavector refuses None; return_value_policy::move
    # (C lines 581-588).
    def compute_chi2(datavector: np.ndarray) -> float:
        """Compute $\\chi^2$ given a theory data vector input"""
        return generic_interface.IP.get_instance().get_chi2(datavector)

    m["compute_chi2"] = compute_chi2

    # compute_baryon_pcas: the scenarios set on the BaryonScenario singleton (the two-string overload), then the
    # template compute_baryon_pcas_Mx2pt_N<0,3>; both arguments refuse None; return_value_policy::move
    # (C lines 590-601). The docstring's two pieces join without a space ("scenariosthat"), as in the C++.
    def compute_baryon_pcas(scenarios: str, allsims: str) -> np.ndarray:
        """Compute baryonic principal components given a list of scenariosthat contaminate the matter power spectrum"""  # noqa: E501
        generic_interface.BaryonScenario.get_instance().set_scenarios_2(allsims, scenarios)
        return generic_interface.compute_baryon_pcas_Mx2pt_N(0, 3, np.array([0, 1, 2], dtype=np.int32))

    m["compute_baryon_pcas"] = compute_baryon_pcas

    # --------------------------------------------------------------------
    # Theoretical Cosmolike Functions
    # --------------------------------------------------------------------

    # get_binning_real_space (C lines 606-615).
    # Why return an STL vector?
    # The conversion between STL vector and python np array is cleaner
    # arma:Col is cast to 2D np array with 1 column (not as nice!)
    def get_binning_real_space() -> list:
        """Get real space binning (theta bins)"""
        res = cosmo2D_wrapper.get_binning_real_space()
        return res.tolist()

    m["get_binning_real_space"] = get_binning_real_space

    # get_gs_redshift_bins binds gs_bins (C lines 617-620).
    def get_gs_redshift_bins() -> np.ndarray:
        """Get galaxy-galaxy lensing redshift binning"""
        return cosmo2D_wrapper.gs_bins()

    m["get_gs_redshift_bins"] = get_gs_redshift_bins

    # xi_pm_tomo binds xi_pm_tomo_cpp (C lines 622-626).
    def xi_pm_tomo() -> tuple:
        """Compute cosmic shear (real space) data vector at all tomographic and theta bins"""
        return cosmo2D_wrapper.xi_pm_tomo_cpp()

    m["xi_pm_tomo"] = xi_pm_tomo

    # w_gammat_tomo binds w_gammat_tomo_cpp; return_value_policy::move (C lines 628-633).
    def w_gammat_tomo() -> np.ndarray:
        """Compute galaxy-galaxy lensing (real space) data vector at all tomographic and theta bins"""
        return cosmo2D_wrapper.w_gammat_tomo_cpp()

    m["w_gammat_tomo"] = w_gammat_tomo

    # w_gg_tomo binds w_gg_tomo_cpp; return_value_policy::move (C lines 635-640).
    def w_gg_tomo() -> np.ndarray:
        """Compute galaxy-galaxy clustering (real space) data vector at all tomographic and theta bins"""
        return cosmo2D_wrapper.w_gg_tomo_cpp()

    m["w_gg_tomo"] = w_gg_tomo

    # C_ss_tomo_limber, the scalar overload (C_ss_tomo_limber_cpp (2)); the three arguments refuse None and other
    # types (C lines 642-651).
    def C_ss_tomo_limber(l: float, ni: int, nj: int) -> tuple:
        """Compute shear-shear (fourier - limber) data vector at a single tomographic bin and ell value"""
        return cosmo2D_wrapper.C_ss_tomo_limber_cpp_2(l, ni, nj)

    def_overload(m, "C_ss_tomo_limber", C_ss_tomo_limber, ("scalar", "scalar", "scalar"))

    # C_ss_tomo_limber, the vector overload; l refuses None; return_value_policy::move (C lines 653-660).
    def C_ss_tomo_limber_2(l: np.ndarray) -> tuple:
        """Compute shear-shear (fourier - limber) data vector at all tomographic bins and many ell (vectorized)"""
        return cosmo2D_wrapper.C_ss_tomo_limber_cpp(l)

    def_overload(m, "C_ss_tomo_limber", C_ss_tomo_limber_2, ("array",))

    # C_gs_tomo_limber, the scalar overload (C_gs_tomo_limber_cpp (2)); the three arguments refuse None and other
    # types (C lines 662-670).
    def C_gs_tomo_limber(l: float, nl: int, ns: int) -> float:
        """Compute shear-position (fourier - limber) data vector at a single tomographic bin and ell value"""
        return cosmo2D_wrapper.C_gs_tomo_limber_cpp_2(l, nl, ns)

    def_overload(m, "C_gs_tomo_limber", C_gs_tomo_limber, ("scalar", "scalar", "scalar"))

    # C_gs_tomo_limber, the vector overload; l refuses None; return_value_policy::move (C lines 672-679).
    def C_gs_tomo_limber_2(l: np.ndarray) -> np.ndarray:
        """Compute shear-position (fourier - limber) data vector at all tomographic bins and many ell (vectorized)"""  # noqa: E501
        return cosmo2D_wrapper.C_gs_tomo_limber_cpp(l)

    def_overload(m, "C_gs_tomo_limber", C_gs_tomo_limber_2, ("array",))

    # C_gg_tomo_limber, the vector overload only; l refuses None; return_value_policy::move (C lines 681-688).
    def C_gg_tomo_limber(l: np.ndarray) -> np.ndarray:
        """Compute position-position (fourier - limber) data vector at all tomographic bins and many ell (vectorized)"""  # noqa: E501
        return cosmo2D_wrapper.C_gg_tomo_limber_cpp(l)

    m["C_gg_tomo_limber"] = C_gg_tomo_limber

    # C_gg_tomo, the vector overload; l refuses None; return_value_policy::move (C lines 690-696).
    def C_gg_tomo(l: np.ndarray) -> np.ndarray:
        """Compute position-position (fourier - non-limber/limber) data vector at all tomographic bins and many ell (vectorized)"""  # noqa: E501
        return cosmo2D_wrapper.C_gg_tomo_cpp(l)

    m["C_gg_tomo"] = C_gg_tomo

    # --------------------------------------------------------------------
    # Derivative
    # --------------------------------------------------------------------

    # dlnC_ss_dlnk_tomo_limber, the scalar overload; the four arguments refuse None and other types;
    # return_value_policy::move (C lines 702-712).
    def dlnC_ss_dlnk_tomo_limber(k: float, l: float, ni: int, nj: int) -> tuple:
        """Compute dlnC_ss_dlnk (fourier - limber) derivative of the data vector"""
        return cosmo2D_scuts_wrapper.dlnC_ss_dlnk_tomo_limber_cpp(k, l, ni, nj)

    def_overload(m, "dlnC_ss_dlnk_tomo_limber", dlnC_ss_dlnk_tomo_limber, ("scalar", "scalar", "scalar", "scalar"))

    # dlnC_ss_dlnk_tomo_limber, the vector overload (dlnC_ss_dlnk_tomo_limber_cpp (2)); both arguments refuse None;
    # return_value_policy::move (C lines 714-722).
    def dlnC_ss_dlnk_tomo_limber_2(k: np.ndarray, l: np.ndarray) -> tuple:
        """Compute dlnC_ss_dlnk (fourier - limber) derivative of the data vector"""
        return cosmo2D_scuts_wrapper.dlnC_ss_dlnk_tomo_limber_cpp_2(k, l)

    def_overload(m, "dlnC_ss_dlnk_tomo_limber", dlnC_ss_dlnk_tomo_limber_2, ("array", "array"))

    # rf_C_ss_tomo_limber, the scalar overload of RF_C_ss_tomo_limber_cpp; the four arguments refuse None and other
    # types; return_value_policy::move (C lines 724-734).
    def rf_C_ss_tomo_limber(k: float, l: float, ni: int, nj: int) -> tuple:
        """Compute int from -infty to k of |dlnC_ss_dlnk| (fourier - limber)"""
        # Question 1 (see the page): the engine also divides by the integral over the whole range.
        return cosmo2D_scuts_wrapper.RF_C_ss_tomo_limber_cpp(k, l, ni, nj)

    def_overload(m, "rf_C_ss_tomo_limber", rf_C_ss_tomo_limber, ("scalar", "scalar", "scalar", "scalar"))

    # rf_C_ss_tomo_limber, the vector overload (RF_C_ss_tomo_limber_cpp (2)); both arguments refuse None;
    # return_value_policy::move (C lines 736-744).
    def rf_C_ss_tomo_limber_2(k: np.ndarray, l: np.ndarray) -> tuple:
        """Compute int from -infty to k of |dlnC_ss_dlnk| (fourier - limber)"""
        # Question 1 (see the page): the engine also divides by the integral over the whole range.
        return cosmo2D_scuts_wrapper.RF_C_ss_tomo_limber_cpp_2(k, l)

    def_overload(m, "rf_C_ss_tomo_limber", rf_C_ss_tomo_limber_2, ("array", "array"))

    # dlnxi_dlnk_pm_tomo_limber, the scalar overload; k refuses None; return_value_policy::move (C lines 746-753).
    def dlnxi_dlnk_pm_tomo_limber(k: float) -> tuple:
        """Compute dlnxi_dlnk (real - limber) derivative of the data vector"""
        return cosmo2D_scuts_wrapper.dlnxi_dlnk_pm_tomo_limber_cpp(k)

    def_overload(m, "dlnxi_dlnk_pm_tomo_limber", dlnxi_dlnk_pm_tomo_limber, ("scalar",))

    # dlnxi_dlnk_pm_tomo_limber, the vector overload (dlnxi_dlnk_pm_tomo_limber_cpp (2)); k refuses None;
    # return_value_policy::move (C lines 755-762).
    def dlnxi_dlnk_pm_tomo_limber_2(k: np.ndarray) -> tuple:
        """Compute dlnxi_dlnk (real - limber) derivative of the data vector"""
        return cosmo2D_scuts_wrapper.dlnxi_dlnk_pm_tomo_limber_cpp_2(k)

    def_overload(m, "dlnxi_dlnk_pm_tomo_limber", dlnxi_dlnk_pm_tomo_limber_2, ("array",))

    # rf_xi_tomo_limber, the scalar overload of RF_xi_tomo_limber_cpp; k refuses None, the indices None and other
    # types; return_value_policy::move (C lines 764-774).
    def rf_xi_tomo_limber(k: float, nt: int, ni: int, nj: int) -> tuple:
        """Compute int from -infty to k of |dlnxi_dlnk| (fourier - limber)"""
        # Question 1 (see the page): the engine also divides by the full integral, and xi is real space.
        return cosmo2D_scuts_wrapper.RF_xi_tomo_limber_cpp(k, nt, ni, nj)

    def_overload(m, "rf_xi_tomo_limber", rf_xi_tomo_limber, ("scalar", "scalar", "scalar", "scalar"))

    # rf_xi_tomo_limber, the vector overload (RF_xi_tomo_limber_cpp (2)); k refuses None;
    # return_value_policy::move (C lines 776-783).
    def rf_xi_tomo_limber_2(k: np.ndarray) -> tuple:
        """Compute int from -infty to k of |dlnxi_dlnk| (fourier - limber)"""
        # Question 1 (see the page): the engine also divides by the full integral, and xi is real space.
        return cosmo2D_scuts_wrapper.RF_xi_tomo_limber_cpp_2(k)

    def_overload(m, "rf_xi_tomo_limber", rf_xi_tomo_limber_2, ("array",))

    # --------------------------------------------------------------------
    # Halo model (halo.c)
    # --------------------------------------------------------------------

    # hb1nu binds hb1nu_cpp; both arguments refuse None (C lines 788-794).
    def hb1nu(nu: float, a: float) -> float:
        """Tinker et al. 2010 halo bias b(nu) at peak height nu = delta_c/sigma(M, a)"""
        return halo_wrapper.hb1nu_cpp(nu, a)

    m["hb1nu"] = hb1nu

    # fnu binds fnu_cpp; both arguments refuse None (C lines 796-802).
    def fnu(nu: float, a: float) -> float:
        """Tinker et al. 2010 multiplicity function f(nu) of the halo mass function at peak height nu (0 < a < 1)"""  # noqa: E501
        return halo_wrapper.fnu_cpp(nu, a)

    m["fnu"] = fnu

    # conc binds conc_cpp; both arguments refuse None (C lines 804-810).
    def conc(m: float, a: float) -> float:
        """Halo concentration c(m) (Bhattacharya et al. 2013, Delta = 200 mean); m in M_sun/h, a = scale factor; cold variance and growth"""  # noqa: E501
        # m, the mass, shadows the module's dictionary inside this function only.
        return halo_wrapper.conc_cpp(m, a)

    m["conc"] = conc

    # dlognudlogm binds dlognudlogm_cpp; M refuses None (C lines 812-818).
    def dlognudlogm(M: float, a: float = 1.0) -> float:
        """Slope dln nu/dln M of the peak height (cold field, at scale factor a); M in M_sun/h"""
        return halo_wrapper.dlognudlogm_cpp(M, a)

    m["dlognudlogm"] = dlognudlogm

    # bias_norm binds bias_norm_cpp; a refuses None (C lines 820-825).
    def bias_norm(a: float) -> float:
        """Halo-bias normalization int b(nu) f(nu) dnu over the tabulated mass range (cached table in a)"""
        return halo_wrapper.bias_norm_cpp(a)

    m["bias_norm"] = bias_norm

    # u_nfw_c binds u_nfw_c_cpp; the four arguments refuse None (C lines 827-835).
    def u_nfw_c(c: float, k: float, m: float, a: float) -> float:
        """Fourier transform of the NFW profile, normalized to 1 at k = 0; k in (c/H0)^-1, m in M_sun/h"""
        # m, the mass, shadows the module's dictionary inside this function only.
        return halo_wrapper.u_nfw_c_cpp(c, k, m, a)

    m["u_nfw_c"] = u_nfw_c

    # ngal binds ngal_cpp; ni refuses None and non-integers, a None (C lines 837-843).
    def ngal(ni: int, a: float) -> float:
        """HOD galaxy number density of lens bin ni in (c/H0)^-3 (cached table)"""
        return halo_wrapper.ngal_cpp(ni, a)

    m["ngal"] = ngal

    # bgal binds bgal_cpp; ni refuses None and non-integers, a None (C lines 845-850).
    def bgal(ni: int, a: float) -> float:
        """HOD bias-weighted integral of lens bin ni (cached table)"""
        # Question 1 (see the page): bgal_cpp returns the number-weighted mean galaxy bias (divided by ngal).
        return halo_wrapper.bgal_cpp(ni, a)

    m["bgal"] = bgal

    # p_gm, the scalar overload; the three arguments refuse None and other types (C lines 852-861).
    def p_gm(k: float, a: float, ni: int) -> float:
        """Halo-model galaxy-matter power spectrum of lens bin ni at one (k, a); k in (c/H0)^-1, P in (c/H0)^3"""
        return halo_wrapper.p_gm_cpp(k, a, ni)

    def_overload(m, "p_gm", p_gm, ("scalar", "scalar", "scalar"))

    # p_gm, the vector overload (p_gm_cpp (2)); k and a refuse None, ni None and non-integers;
    # return_value_policy::move (C lines 863-873).
    def p_gm_2(k: np.ndarray, a: float, ni: int) -> np.ndarray:
        """Halo-model galaxy-matter power spectrum of lens bin ni at many k, one a (vectorized)"""
        return halo_wrapper.p_gm_cpp_2(k, a, ni)

    def_overload(m, "p_gm", p_gm_2, ("array", "scalar", "scalar"))

    # p_gg, the scalar overload; the four arguments refuse None and other types (C lines 875-885).
    def p_gg(k: float, a: float, ni: int, nj: int) -> float:
        """Halo-model galaxy-galaxy power spectrum of lens bin ni (nj = ni) at one (k, a); k in (c/H0)^-1, P in (c/H0)^3"""  # noqa: E501
        return halo_wrapper.p_gg_cpp(k, a, ni, nj)

    def_overload(m, "p_gg", p_gg, ("scalar", "scalar", "scalar", "scalar"))

    # p_gg, the vector overload (p_gg_cpp (2)); k and a refuse None, ni and nj None and non-integers;
    # return_value_policy::move (C lines 887-899).
    def p_gg_2(k: np.ndarray, a: float, ni: int, nj: int) -> np.ndarray:
        """Halo-model galaxy-galaxy power spectrum of lens bin ni (nj = ni) at many k, one a (vectorized)"""
        return halo_wrapper.p_gg_cpp_2(k, a, ni, nj)

    def_overload(m, "p_gg", p_gg_2, ("array", "scalar", "scalar", "scalar"))

    # ia_f_red_central binds ia_f_red_central_cpp; a refuses None (C lines 901-906).
    def ia_f_red_central(a: float) -> float:
        """Halo-model IA red-central fraction f_rc(a) of the source sample (cached table; 0 outside the source a range)"""  # noqa: E501
        return halo_wrapper.ia_f_red_central_cpp(a)

    m["ia_f_red_central"] = ia_f_red_central

    # ia_window_2h, the scalar overload; k refuses None and other types (C lines 908-915).
    def ia_window_2h(k: float) -> float:
        """Halo-model IA window of the NLA 2-halo term, f_2h(k) = exp[-(k/k_2h)^2], at one k; k in (c/H0)^-1"""
        return halo_wrapper.ia_window_2h_cpp(k)

    def_overload(m, "ia_window_2h", ia_window_2h, ("scalar",))

    # ia_window_2h, the vector overload (ia_window_2h_cpp (2)); k refuses None; return_value_policy::move
    # (C lines 917-924).
    def ia_window_2h_2(k: np.ndarray) -> np.ndarray:
        """Halo-model IA window of the NLA 2-halo term at many k (vectorized)"""
        return halo_wrapper.ia_window_2h_cpp_2(k)

    def_overload(m, "ia_window_2h", ia_window_2h_2, ("array",))

    # ia_p1h_dI, the scalar overload; both arguments refuse None and other types (C lines 926-935).
    def ia_p1h_dI(k: float, a: float) -> float:
        """Halo-model IA 1-halo matter-intrinsic spectrum at one (k, a), signed with a_1h (the C_l cores subtract it); k in (c/H0)^-1, P in (c/H0)^3"""  # noqa: E501
        return halo_wrapper.ia_p1h_dI_cpp(k, a)

    def_overload(m, "ia_p1h_dI", ia_p1h_dI, ("scalar", "scalar"))

    # ia_p1h_dI, the vector overload (ia_p1h_dI_cpp (2)); both arguments refuse None; return_value_policy::move
    # (C lines 937-946).
    def ia_p1h_dI_2(k: np.ndarray, a: float) -> np.ndarray:
        """Halo-model IA 1-halo matter-intrinsic spectrum at many k, one a (vectorized)"""
        return halo_wrapper.ia_p1h_dI_cpp_2(k, a)

    def_overload(m, "ia_p1h_dI", ia_p1h_dI_2, ("array", "scalar"))

    # ia_p1h_II, the scalar overload; both arguments refuse None and other types (C lines 948-956).
    def ia_p1h_II(k: float, a: float) -> float:
        """Halo-model IA 1-halo intrinsic-intrinsic spectrum at one (k, a); k in (c/H0)^-1, P in (c/H0)^3"""
        return halo_wrapper.ia_p1h_II_cpp(k, a)

    def_overload(m, "ia_p1h_II", ia_p1h_II, ("scalar", "scalar"))

    # ia_p1h_II, the vector overload (ia_p1h_II_cpp (2)); both arguments refuse None; return_value_policy::move
    # (C lines 958-967).
    def ia_p1h_II_2(k: np.ndarray, a: float) -> np.ndarray:
        """Halo-model IA 1-halo intrinsic-intrinsic spectrum at many k, one a (vectorized)"""
        return halo_wrapper.ia_p1h_II_cpp_2(k, a)

    def_overload(m, "ia_p1h_II", ia_p1h_II_2, ("array", "scalar"))

    # growfac binds growfac_cpp; a refuses None (C lines 969-973).
    def growfac(a: float) -> float:
        """Linear growth factor D(a), D(1) = 1 (halo-model input)"""
        return halo_wrapper.growfac_cpp(a)

    m["growfac"] = growfac

    # p_lin binds p_lin_cpp; both arguments refuse None (C lines 975-981).
    def p_lin(k: float, a: float) -> float:
        """Linear matter power spectrum at one (k, a); k in (c/H0)^-1, P in (c/H0)^3 (halo-model input)"""
        return halo_wrapper.p_lin_cpp(k, a)

    m["p_lin"] = p_lin

    # Pdelta binds Pdelta_cpp; both arguments refuse None (C lines 983-989).
    def Pdelta(k: float, a: float) -> float:
        """Run-mode (nonlinear) matter power spectrum at one (k, a); k in (c/H0)^-1, P in (c/H0)^3 (halo-model input)"""  # noqa: E501
        return halo_wrapper.Pdelta_cpp(k, a)

    m["Pdelta"] = Pdelta

    # set_HOD binds set_HOD_cpp; ni refuses None and non-integers (C lines 991-995).
    def set_HOD(ni: int) -> None:
        """Load halo.c's built-in Coupon et al. 2012 HOD for lens bin ni"""
        halo_wrapper.set_HOD_cpp(ni)

    m["set_HOD"] = set_HOD

    # set_nuisance_hod binds set_nuisance_hod_cpp; ni refuses None and non-integers, hod and gc None
    # (C lines 997-1004).
    def set_nuisance_hod(ni: int, hod: np.ndarray, gc: float) -> None:
        """Set the HOD {lgMmin, sigma_lgM, lgM1, lgM0, alpha, f_c} and the galaxy concentration factor gc of lens bin ni"""  # noqa: E501
        halo_wrapper.set_nuisance_hod_cpp(ni, hod, gc)

    m["set_nuisance_hod"] = set_nuisance_hod

    # set_nuisance_ia_halo binds set_nuisance_ia_halo_cpp; the three arguments refuse None (C lines 1006-1014).
    def set_nuisance_ia_halo(ia_halo: np.ndarray, ia_red: np.ndarray, ia_hod: np.ndarray) -> None:
        """Set the halo-model IA parameters: ia_halo = {a_1h, eta_1h, z_pivot}, ia_red = the four red-fraction sigmoid parameters, ia_hod = the six IA-population HOD parameters"""  # noqa: E501
        halo_wrapper.set_nuisance_ia_halo_cpp(ia_halo, ia_red, ia_hod)

    m["set_nuisance_ia_halo"] = set_nuisance_ia_halo

    # --------------------------------------------------------------------
    # Miscellaneous
    # --------------------------------------------------------------------

    # get_mask: the IP singleton's mask, the overload without an index (IP::get_mask (2));
    # return_value_policy::move (C lines 1019-1030).
    # Why return an STL vector?
    # The conversion between STL vector and python np array is cleaner
    # arma:Col is cast to 2D np array with 1 column (not as nice!)
    def get_mask() -> list:
        """Get Mask Vector"""
        res = generic_interface.IP.get_instance().get_mask_2()
        return res.tolist()

    m["get_mask"] = get_mask

    # get_dv_masked: the IP singleton's data vector, the overload without an index; return_value_policy::move
    # (C lines 1032-1043).
    # Why return an STL vector?
    # The conversion between STL vector and python np array is cleaner
    # arma:Col is cast to 2D np array with 1 column (not as nice!)
    def get_dv_masked() -> list:
        """Get Mask Data Vector"""
        res = generic_interface.IP.get_instance().get_dv_masked_2()
        return res.tolist()

    m["get_dv_masked"] = get_dv_masked

    # get_cov_masked: the IP singleton's covariance; return_value_policy::move (C lines 1045-1051).
    def get_cov_masked() -> np.ndarray:
        """Get Mask Covariance Matrix"""
        return generic_interface.IP.get_instance().get_cov_masked()

    m["get_cov_masked"] = get_cov_masked

    # get_inv_cov_masked: the IP singleton's inverse covariance, the overload without indices;
    # return_value_policy::move (C lines 1053-1059).
    def get_inv_cov_masked() -> np.ndarray:
        """Get Mask Covariance Matrix"""
        # Question 1 (see the page): the docstring describes the covariance, not its inverse.
        return generic_interface.IP.get_instance().get_inv_cov_masked_2()

    m["get_inv_cov_masked"] = get_inv_cov_masked


# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------

def main() -> int:
    """Print GOODBYE and exit with status 1; never run by an import of the module.

    Translates: roman_real/interface/interface.cpp#main (0559522)

    Parameters: none.
    Returns: nothing (it exits).
    """
    # (C lines 1066-1070.)
    print("GOODBYE")
    raise SystemExit(1)
