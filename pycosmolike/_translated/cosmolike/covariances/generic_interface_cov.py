"""The registration of every galaxy and shear covariance binding on a project's module.

Translates cosmolike/covariances/generic_interface_cov.cpp and its header generic_interface_cov.hpp
(cocoa-cosmolike-core, 3ab49b0), namespace cosmolike_interface. A pybind11 module is a dictionary of the names it
exposes; `module.def(name, lambda, doc, py::arg...)` becomes a nested function of that name, with the docstring
and the defaults of the binding, stored in the dictionary. The header also declares bind_covariance_components,
defined (and translated) in python_components_cov.py.
"""

import numpy as np

from pycosmolike._translated.cosmolike.covariances import components_wrapper_cov
from pycosmolike._translated.cosmolike.covariances import notebook_bindings_cov
from pycosmolike._translated.cosmolike.covariances import production_interface_cov
from pycosmolike._translated.cosmolike.covariances import python_components_cov


def bind_covariance(module: dict) -> None:
    """Register the two covariance layers on a project's module: the production layer (module["covariance"]),
    then the notebook layer on the module itself, then the notebook spectrum builder and its second name.

    Translates: cosmolike/covariances/generic_interface_cov.cpp#cosmolike_interface::bind_covariance (3ab49b0)

    Parameters: module, the project's module (a dictionary), changed in place.
    Returns: nothing.
    """
    # The production layer, then the notebook layer (C lines 38-41).
    production_interface_cov.bind_covariance_production(module)

    python_components_cov.bind_covariance_components(module)
    python_components_cov.bind_covariance_wrappers(module)

    # The notebook covariance_limber_spectra: the lambda copies the arrays and forwards every scalar; the docstring
    # and the defaults are the binding's (C lines 43-108).
    def covariance_limber_spectra(
            ell: object,
            a_edges: object,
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
        # The arrays copied into arma::Col<double> (C lines 58-61); the template argument is passed as its C++ name.
        ell_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", ell, 1)
        a_edges_input: np.ndarray = \
            notebook_bindings_cov.notebook_input_cov("arma::Col<double>", a_edges, 1)
        # Every scalar forwarded unchanged (C lines 62-65).
        return components_wrapper_cov.covariance_limber_spectra_cpp(
            ell_input,
            a_edges_input, nquad, nwindow, include_ia, include_rsd, linear,
            nonlimber_lmax, nonlimber_nchi, nonlimber_chi_min)

    module["covariance_limber_spectra"] = covariance_limber_spectra

    # The second name, the same function object (C line 109).
    module["covariance_spectra"] = module["covariance_limber_spectra"]
