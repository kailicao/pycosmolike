"""The C++ functions behind the scale-cut bindings: for each observable X (xi_pm and w_ks in real space, C_ss and
C_ks in Fourier space), dlnX/dlnk (where in wavenumber the signal comes from) and the response function RF(kmax)
(what fraction of it comes from below kmax), 2011.06469 Eq. 17, as arrays for every bin at once.

Translates cosmolike/cosmo2D_scuts_wrapper.hpp and cosmolike/cosmo2D_scuts_wrapper.cpp (cocoa-cosmolike-core,
3ab49b0), namespace cosmolike_interface. The header only declares this file's functions (no inline content); its
comment is kept below. Armadillo's matrices and cubes are NumPy arrays of the same shape and indices (`XP(i,z1,z2)`
is `XP[i, z1, z2]`; Armadillo's size constructors with `fill::zeros` are `np.zeros`); an `arma::field` is a list;
CARMA's conversions to NumPy (`carma::cube_to_arr`, `carma::mat_to_arr`, Fortran-ordered) are `np.asfortranarray`.
Overloads are numbered in the order of the .cpp, as the site numbers them: the scalar overload first, the array
overload `_2`, for every pair. `&x` passed where an array is expected is a one-element array.
"""




def dlnxi_dlnk_pm_tomo_limber_cpp(*args, **kwargs):
    """Stub: the package does not compute this (see the error)."""
    raise NotImplementedError("dlnxi_dlnk_pm_tomo_limber_cpp: not part of this package, which covers the paths of the Roman data challenge DC1")


def dlnxi_dlnk_pm_tomo_limber_cpp_2(*args, **kwargs):
    """Stub: the package does not compute this (see the error)."""
    raise NotImplementedError("dlnxi_dlnk_pm_tomo_limber_cpp_2: not part of this package, which covers the paths of the Roman data challenge DC1")


def dlnC_ss_dlnk_tomo_limber_cpp(*args, **kwargs):
    """Stub: the package does not compute this (see the error)."""
    raise NotImplementedError("dlnC_ss_dlnk_tomo_limber_cpp: not part of this package, which covers the paths of the Roman data challenge DC1")


def dlnC_ss_dlnk_tomo_limber_cpp_2(*args, **kwargs):
    """Stub: the package does not compute this (see the error)."""
    raise NotImplementedError("dlnC_ss_dlnk_tomo_limber_cpp_2: not part of this package, which covers the paths of the Roman data challenge DC1")


def RF_xi_tomo_limber_cpp(*args, **kwargs):
    """Stub: the package does not compute this (see the error)."""
    raise NotImplementedError("RF_xi_tomo_limber_cpp: not part of this package, which covers the paths of the Roman data challenge DC1")


def RF_xi_tomo_limber_cpp_2(*args, **kwargs):
    """Stub: the package does not compute this (see the error)."""
    raise NotImplementedError("RF_xi_tomo_limber_cpp_2: not part of this package, which covers the paths of the Roman data challenge DC1")


def RF_C_ss_tomo_limber_cpp(*args, **kwargs):
    """Stub: the package does not compute this (see the error)."""
    raise NotImplementedError("RF_C_ss_tomo_limber_cpp: not part of this package, which covers the paths of the Roman data challenge DC1")


def RF_C_ss_tomo_limber_cpp_2(*args, **kwargs):
    """Stub: the package does not compute this (see the error)."""
    raise NotImplementedError("RF_C_ss_tomo_limber_cpp_2: not part of this package, which covers the paths of the Roman data challenge DC1")
