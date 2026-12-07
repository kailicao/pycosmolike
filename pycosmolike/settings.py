"""Package-wide settings: which version of CosmoLike's code the translation reproduces.

`cosmolike_version` selects the code whose outputs pycosmolike gives:

- `"3ab49b0"` (the default): the core translated here, cocoa-cosmolike-core at 3ab49b0 with cocoa_roman_real at
  0559522, as written.
- `"dc1"`: the June 2025 code used for the Roman data challenge DC1 and its Fisher paper (CoCoA aa1530b2,
  cocoa_roman_real 8a13be5, cocoa_roman_fourier 407a35a), as far as eight known differences reach:
  1. galaxy-galaxy lensing in Limber at every multipole (`init_adopt_limber_gs` stores 1, whatever the likelihood
     passes; non-Limber galaxy-galaxy lensing came with core 7ce8a79 and became the Roman default in
     cocoa_roman_real f75cc69);
  2. the non-Limber clustering of w(theta) switching to Limber at a tolerance of 0.01, not 0.002 (core 8b3ec5a,
     `cosmo2D.c` line 1556; `cosmo2D.w_gg_tomo` here);
  3. the P(k, z) grids and growth factor of the 2025 likelihoods (`_cosmolike_prototype_base.py`,
     `set_cosmo_related`): outside the translated code, in the harness that calls CAMB (`tests/camb_inputs.py`);
  4. CAMB 1.5.9, CoCoA's 2025 version, instead of 2.0.5: CAMB is outside pycosmolike; `tests/camb_inputs.py`
     warns once if the CAMB it imports is not 1.5.9.
  In Fourier space the 2025 code had Limber C_gs and C_gg; `generic_interface.compute_X_N_masked` takes the Limber
  C_gg there under `"dc1"` (C_gs through point 1).
  Four more, found by bisecting the core's history (`tests/results.md`, Nov 14, 2026: the bisection):
  5. the linear Limber term that the non-Limber clustering split subtracts uses P_lin(k, a), not the separable
     D(a)^2 P_lin(k, z=0) (core 0082374; `cosmo2D.C_gg_tomo_limber_work`);
  6. the separable spectrum of that split is anchored at z = 0, not per lens bin (core 3c9ed69;
     `cosmo2D.C_cl_tomo_core` and `C_gg_tomo_limber_work`);
  7. the June 2025 table sizes, 300 scale factors and 350 ell nodes, every ell node exact (cores dad0eed, 279910e,
     a3d19e2; `structs.reset_Ntable_struct`);
  8. the Fourier-space C_l read from the interpolated tables at each multipole, not computed exactly there (core
     05937ea; `generic_interface.compute_X_N_masked`).

Set it before the interface is initialized, either in Python,

    from pycosmolike import settings
    settings.set_cosmolike_version("dc1")

or, for scripts run as separate processes, through the environment (`PYCOSMOLIKE_VERSION=dc1`), which is read when
this module is first imported. The translated code reads the setting when it runs, not when it is imported, but its
caches are not keyed on it: Changing it after a data vector has been computed in the same process is not supported.
The object-oriented classes take the version from their configuration (`Config.accuracy.cosmolike_version`, by
default this setting when the configuration is made); `Model`'s setup writes it here, and the model raises if it is
changed afterwards.
"""
import os

VERSIONS = ("3ab49b0", "dc1")


def _check(version: str) -> str:
    if version not in VERSIONS:
        raise ValueError(f"cosmolike_version must be one of {VERSIONS}, not {version!r}")
    return version


cosmolike_version: str = _check(os.environ.get("PYCOSMOLIKE_VERSION", "3ab49b0"))


def set_cosmolike_version(version: str) -> None:
    """Select the code reproduced: "3ab49b0" (the default) or "dc1" (the June 2025 code); see the module's docstring."""
    global cosmolike_version
    cosmolike_version = _check(version)


def is_dc1() -> bool:
    """True when the June 2025 code (DC1) is selected."""
    return cosmolike_version == "dc1"
