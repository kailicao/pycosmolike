"""The copy of one NumPy argument of a notebook covariance binding into an owning Armadillo container (a NumPy array
here): a rank check, a private Fortran-ordered copy with the container's element type, and a copy of its elements.

Translates cosmolike/covariances/notebook_bindings_cov.hpp (cocoa-cosmolike-core, 3ab49b0), namespace
cosmolike_interface: a header with no source file, its own module. Its one inline template, notebook_input_cov, takes
its template argument as a leading string with the C++ type (`notebook_input_cov("arma::Col<double>", ell, 1)`).
Armadillo's containers are NumPy arrays of the same shape: `arma::Col` 1D, `arma::Mat` 2D, `arma::Cube` 3D, all in
Fortran (column-major) order, Armadillo's own storage order; `double` is float64 and `int` int32. pybind11's
`input.attr("ndim")` is `input.ndim`, its buffer request the Python buffer protocol (`memoryview`), and `memptr()`
the array itself. spdlog's `critical` is `log.spdlog_critical`, and `std::exit(1)` is `raise SystemExit(1)`.

Header comment (header lines 11-12):

  Abort on invalid input like the data-vector layer: print through
  the shared logger, then end the process. No C++ exceptions.
"""





def notebook_input_cov(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("notebook_input_cov: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/covariances/notebook_bindings_cov.py, notebook_input_cov)")
