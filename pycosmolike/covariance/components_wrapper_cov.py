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





def covariance_limber_spectra_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_limber_spectra_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_limber_spectra_cpp)")


def covariance_integration_rule_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_integration_rule_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_integration_rule_cpp)")


def covariance_project_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_project_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_project_cpp)")


def covariance_gaussian_wick_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_gaussian_wick_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_gaussian_wick_cpp)")


def covariance_realspace_operator_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_realspace_operator_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_realspace_operator_cpp)")


def covariance_bandpower_operator_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_bandpower_operator_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_bandpower_operator_cpp)")


def covariance_noise_pair_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_noise_pair_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_noise_pair_cpp)")


def covariance_mask_pair_area_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_mask_pair_area_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_mask_pair_area_cpp)")


def covariance_ssc_mask_variance_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_ssc_mask_variance_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_ssc_mask_variance_cpp)")


def covariance_ssc_shell_response_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_ssc_shell_response_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_ssc_shell_response_cpp)")


def covariance_halo_moments_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_halo_moments_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_halo_moments_cpp)")


def covariance_power_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_power_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_power_cpp)")


def covariance_power_vector_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_power_vector_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_power_vector_cpp)")


def covariance_power_logk_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_power_logk_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_power_logk_cpp)")


def covariance_tree_averages_logk_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_tree_averages_logk_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_tree_averages_logk_cpp)")


def covariance_tree_averages_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_tree_averages_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_tree_averages_cpp)")


def covariance_halo_trispectrum_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_halo_trispectrum_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_halo_trispectrum_cpp)")


def covariance_halo_response_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_halo_response_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/components_wrapper_cov.py, covariance_halo_response_cpp)")
