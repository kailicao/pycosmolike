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





def covariance_gaussian_real_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_gaussian_real_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/covariance_wrapper_cov.py, covariance_gaussian_real_cpp)")


def covariance_gaussian_fourier_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_gaussian_fourier_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/covariance_wrapper_cov.py, covariance_gaussian_fourier_cpp)")


def covariance_project_connected_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("covariance_project_connected_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/covariance_wrapper_cov.py, covariance_project_connected_cpp)")
