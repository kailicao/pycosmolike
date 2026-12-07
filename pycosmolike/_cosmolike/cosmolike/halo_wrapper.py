"""The Python-facing wrappers of the halo model (halo.c), and three inputs of it from cosmo3D.c: each checks its
input, calls one C function (in a serial loop over k for the array overloads), and returns the result; four
setters write the HOD and halo-model intrinsic-alignment parameters into `structs.nuisance` and draw the cache keys.

Translates cosmolike/halo_wrapper.hpp and cosmolike/halo_wrapper.cpp (cocoa-cosmolike-core 3ab49b0), namespace
cosmolike_interface. The header holds only declarations and comments (kept below, as header lines). Armadillo's
columns are 1D NumPy arrays (`k(i)` is `k[i]`, `n_elem` is `.size`, `arma::Col<double> res(n, arma::fill::zeros)`
is `np.zeros(n)`); CARMA turns a returned column into a NumPy array of shape (n, 1) at the pybind11 boundary, which
is not part of these functions. Overloads are numbered in the order of the .cpp, as the site numbers them: the
scalar overload first (`p_gm_cpp`), the array one second (`p_gm_cpp_2`). spdlog goes through `log.py`, by the C
names (`spdlog::critical` is `log.spdlog_critical`, its `{}` format kept).

Header comments (header lines 15-73):

  Halo-model bindings (halo.c), implemented in halo_wrapper.cpp.

  halo.c computes the halo model: the halo mass function and halo bias (Tinker et al. 2010 fits by default;
  like.halo_model selects the alternatives), the halo concentration and density profile (NFW), the HOD galaxy
  counts, and the power spectra assembled from them. Its functions are plain C. This layer makes them callable from
  Python, so the unit tests (projects/roman_real/tests/data_vector/test_halo.py) and notebooks can evaluate them one
  number at a time.

  One Python call travels

    ci.p_gm(k, a, ni)                     (Python)
      -> m.def("p_gm", ...)               (project interface.cpp)
      -> p_gm_cpp(k, a, ni)               (this layer: checks the input, loops over arrays)
      -> p_gm(k, a, ni)                   (halo.c: reads a cached table)
      -> on first use, or after a cache key changed: the table is refilled (the halo-model mass integrals at
         every (a, ln k) node)

  Names: each function below is the C function's name plus _cpp, and its Python name is the C name itself (as for
  the sigma2 and scale-cut bindings): halo.c p_gm -> p_gm_cpp -> ci.p_gm.

  Units: halo.c works in cosmolike code units and this layer passes them through unconverted (unlike the scale-cut
  wrappers, whose k is in (Mpc/h)^-1):

    k      = wavenumber in (c/H0)^-1: k = k[h/Mpc] * coverH0, with coverH0 = c/H0 = 2997.92458 Mpc/h
    P      = power spectra in (c/H0)^3: P = P[(Mpc/h)^3] / coverH0^3
    m, M   = halo mass in M_sun/h
    rv     = halo radius in c/H0
    ngal   = comoving galaxy number density in (c/H0)^-3
    a      = scale factor; wherever the mass function (fnu) or the HOD enter, halo.c requires 0 < a < 1
             (a = 1 aborts)
    ni, nj = lens (clustering) tomographic bins, counted from 0

  Dimensionless: u_nfw_c, conc, hb1nu, fnu, dlognudlogm, bias_norm, bgal, ia_f_red_central, ia_window_2h.

  Warm-up: halo.c's spectrum builders call halo_warmup before their OpenMP loops, so every lazily built table is
  built on one thread. Python calls arrive one at a time, so any lazy build a wrapper triggers is serial already.

  Threading: the array overloads loop serially over their inputs. The parallelism lives inside halo.c, in the table
  builders a first call triggers.

Source comments (C lines 41-60):

  Pybind wrappers of the halo model (halo.c). The header (halo_wrapper.hpp) documents the call chain, the units and
  the warm-up once; each function below says which C function it calls and what comes back.

  Conventions shared by every wrapper here:

    scalar overload = one C call, one number back
    array overload  = the same C call in a serial loop over the k array, one number per k, returned as
                      arma::Col<double>
    bad input       = spdlog::critical + exit(1), the same way the C code itself fails (a bad bin or k <= 0
                      would otherwise index a table out of bounds or take log(0))

  carma converts at the pybind11 boundary: a numpy array handed to an arma::Col<double> parameter arrives as an
  armadillo column (a copy), and a returned arma::Col<double> reaches Python as a numpy array of shape (n, 1) -
  np.ravel gives the flat (n,) array.
"""





def hb1nu_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("hb1nu_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, hb1nu_cpp)")


def fnu_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("fnu_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, fnu_cpp)")


def conc_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("conc_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, conc_cpp)")


def dlognudlogm_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("dlognudlogm_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, dlognudlogm_cpp)")


def bias_norm_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("bias_norm_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, bias_norm_cpp)")


def u_nfw_c_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("u_nfw_c_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, u_nfw_c_cpp)")


def ngal_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("ngal_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, ngal_cpp)")


def bgal_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("bgal_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, bgal_cpp)")


def p_gm_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("p_gm_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, p_gm_cpp)")


def p_gm_cpp_2(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("p_gm_cpp_2: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, p_gm_cpp_2)")


def p_gg_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("p_gg_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, p_gg_cpp)")


def p_gg_cpp_2(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("p_gg_cpp_2: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, p_gg_cpp_2)")


def growfac_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("growfac_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, growfac_cpp)")


def p_lin_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("p_lin_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, p_lin_cpp)")


def Pdelta_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("Pdelta_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, Pdelta_cpp)")


def set_HOD_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("set_HOD_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, set_HOD_cpp)")


def set_nuisance_hod_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("set_nuisance_hod_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, set_nuisance_hod_cpp)")


def ia_f_red_central_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("ia_f_red_central_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, ia_f_red_central_cpp)")


def ia_window_2h_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("ia_window_2h_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, ia_window_2h_cpp)")


def ia_window_2h_cpp_2(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("ia_window_2h_cpp_2: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, ia_window_2h_cpp_2)")


def ia_p1h_dI_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("ia_p1h_dI_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, ia_p1h_dI_cpp)")


def ia_p1h_dI_cpp_2(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("ia_p1h_dI_cpp_2: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, ia_p1h_dI_cpp_2)")


def ia_p1h_II_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("ia_p1h_II_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, ia_p1h_II_cpp)")


def ia_p1h_II_cpp_2(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("ia_p1h_II_cpp_2: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, ia_p1h_II_cpp_2)")


def set_nuisance_ia_halo_cpp(*args, **kwargs):
    """Not in main (see the error)."""
    raise NotImplementedError("set_nuisance_ia_halo_cpp: not part of main, which covers the paths of the Roman data challenge DC1; the legacy branch has it (pycosmolike/legacy/cosmolike/halo_wrapper.py, set_nuisance_ia_halo_cpp)")
