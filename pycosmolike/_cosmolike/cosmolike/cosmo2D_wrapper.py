"""The batch evaluators behind the theory bindings: the two-point functions of cosmo2D.c for every tomographic bin
at once, as arrays (angle or multipole, bin, bin).

Translates cosmolike/cosmo2D_wrapper.cpp and its header cosmo2D_wrapper.hpp (cocoa-cosmolike-core, 3ab49b0),
namespace cosmolike_interface. Armadillo's columns, matrices, and cubes are NumPy arrays of the same shape and
indices (`xp(i,z1,z2)` is `xp[i, z1, z2]`; Armadillo's size constructors zero-fill, as `np.zeros`, and
`arma::fill::none` is `np.empty`); an `arma::field` of cubes is a list of arrays; CARMA's conversion to NumPy
(`carma::cube_to_arr`, Fortran-ordered) is `np.asfortranarray`. Overloads are numbered in the order of the .cpp,
as the site numbers them: the vector overload first for C_ss, C_gs, C_gg, the scalar one first for C_gk, C_ks, C_kk.
"""





def get_binning_real_space(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("get_binning_real_space: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/cosmo2D_wrapper.py, get_binning_real_space)")


def xi_pm_tomo_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("xi_pm_tomo_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/cosmo2D_wrapper.py, xi_pm_tomo_cpp)")


def w_gammat_tomo_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("w_gammat_tomo_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/cosmo2D_wrapper.py, w_gammat_tomo_cpp)")


def w_gg_tomo_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("w_gg_tomo_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/cosmo2D_wrapper.py, w_gg_tomo_cpp)")
    # free(tmp_EE), free(tmp_BB): nothing in Python (C lines 315-316).


def C_ss_tomo_limber_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("C_ss_tomo_limber_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/cosmo2D_wrapper.py, C_ss_tomo_limber_cpp)")


def C_ss_tomo_limber_cpp_2(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("C_ss_tomo_limber_cpp_2: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/cosmo2D_wrapper.py, C_ss_tomo_limber_cpp_2)")


def gs_bins(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("gs_bins: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/cosmo2D_wrapper.py, gs_bins)")


def C_gs_tomo_limber_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("C_gs_tomo_limber_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/cosmo2D_wrapper.py, C_gs_tomo_limber_cpp)")


def C_gs_tomo_limber_cpp_2(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("C_gs_tomo_limber_cpp_2: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/cosmo2D_wrapper.py, C_gs_tomo_limber_cpp_2)")


def C_gg_tomo_limber_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("C_gg_tomo_limber_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/cosmo2D_wrapper.py, C_gg_tomo_limber_cpp)")


def C_gg_tomo_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("C_gg_tomo_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/cosmo2D_wrapper.py, C_gg_tomo_cpp)")
