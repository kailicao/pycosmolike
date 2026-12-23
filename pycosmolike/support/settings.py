"""Package-wide settings: which version of CosmoLike's code the translation reproduces.

`cosmolike_version` selects the code whose outputs pycosmolike gives:

- `"3ab49b0"` (the default): the core translated here, cocoa-cosmolike-core at 3ab49b0 with cocoa_roman_real at
  0559522, as written.
- `"dc1"`: the June 2025 code used for the Roman data challenge DC1 and its Fisher paper (CoCoA aa1530b2,
  cocoa_roman_real 8a13be5, cocoa_roman_fourier 407a35a), as far as ten known differences reach (`docs/versions.md`
  gives the evidence for each):
  1. galaxy-galaxy lensing in Limber at every multipole (`init_adopt_limber_gs` stores 1, whatever the likelihood
     passes; non-Limber galaxy-galaxy lensing came with core 7ce8a79 and became the Roman default in
     cocoa_roman_real f75cc69);
  2. the non-Limber clustering of w(theta) switching to Limber at a tolerance of 0.01, not 0.002 (core 8b3ec5a,
     `cosmo2D.c` line 1556; here `TwoPoint.GG_NONLIMBER_TOLERANCE_DC1`, `twopoint/two_point.py`);
  3. the P(k, z) grids and growth factor of the 2025 likelihoods (`_cosmolike_prototype_base.py`,
     `set_cosmo_related`): outside the translated code, in the function that calls CAMB
     (`cosmology/camb_run.py`, `likelihood_tables`);
  4. CAMB 1.5.9, CoCoA's 2025 version, instead of 2.0.5: CAMB is outside pycosmolike; `tests/camb_inputs.py`
     warns once if the CAMB it imports is not 1.5.9.
  In Fourier space the 2025 code had Limber C_gs and C_gg; `TwoPoint.C_gg_ells` takes the Limber C_gg there under
  `"dc1"` (C_gs through point 1).
  Four more, found by bisecting the core's history:
  5. the linear Limber term that the non-Limber clustering split subtracts uses P_lin(k, a), not the separable
     D(a)^2 P_lin(k, z=0) (core 0082374; `cosmo2D.C_gg_tomo_limber_work`);
  6. the separable spectrum of that split is anchored at z = 0, not per lens bin (core 3c9ed69;
     `cosmo2D.C_cl_tomo_core` and `C_gg_tomo_limber_work`);
  7. the June 2025 table sizes, 300 scale factors and 350 ell nodes, every ell node exact (cores dad0eed, 279910e,
     a3d19e2; `structs.reset_Ntable_struct`);
  8. the Fourier-space C_l read from the interpolated tables at each multipole, not computed exactly there (core
     05937ea; `TwoPoint.C_ss_ells`, `C_gs_ells`, and `C_gg_ells`).
  Two more, found in the highest lens bin's C_gg:
  9. the 2025 distance grid, with the node z = 3.0 twice: `cosmo3D.chi_all` and `a_chi` find the bracket by
     bisection, which accepts the repeat, and `generic_interface.set_distances` accepts it (no segments, no bucket
     index); `cosmology/camb_run.py`'s `likelihood_tables` keeps it;
  10. the 2025 Limber integration rules: `cosmo2D.create_cosmo_nodes_lens` takes one Gauss-Legendre rule per lens
     bin, and the five Limber rules of C_ss, C_gs, and C_gg take `60 + 50*high_def_integration` nodes (core dad0eed
     and later commits, and 7e8f5d6, which split a lens range widened by magnification into two rules); the rules of
     the derivative and CMB-lensing spectra, not in the DC1 vectors, are 3ab49b0's.

One option beside the version, `source_edge`, the far edge of the source line-of-sight integrals
(`zmax_source_photoz`, CosmoLike's `cosmolike/redshift_spline.c`, lines 89-96 at 3ab49b0):

- `"shifted"` (the default): the table's top plus the largest positive source photo-z shift, zmax_all +
  max(0, max_j dz_j), as 3ab49b0 has it, so that every bin's integrals move with the largest shift;
- `"fixed"`: the table's top, zmax_all, as the June 2025 code had it (CoCoA aa1530b2's `redshift_spline.c`, its
  `amin_source`). Under `"dc1"` it reproduces the 2025 code's derivative in the largest shift, which the shifted edge
  couples to every source bin; it is not one of the ten differences above, so `"dc1"` keeps the shifted edge unless
  it is set (`docs/versions.md`). The classes take it from `Config.accuracy.source_edge`;
- a redshift: every bin's integrals end there, at most at zmax_all. Where a bin's n(z) is cut off by the table's top,
  the cut moves over the integrals' nodes with the bin's shift, and the vector jumps; an edge below the table's top by
  more than any negative shift leaves the cut out of the integrals, so that the vector is smooth in the shifts.

Set it before the interface is initialized, either in Python,

    from pycosmolike.support import settings
    settings.set_cosmolike_version("dc1")

or, for scripts run as separate processes, through the environment (`PYCOSMOLIKE_VERSION=dc1`), which is read when
this module is first imported. The translated code reads the setting when it runs, not when it is imported, but its
caches are not keyed on it: Changing it after a data vector has been computed in the same process is not supported.
The classes take the version from their configuration (`Config.accuracy.cosmolike_version`, by
default this setting when the configuration is made); `Model`'s setup writes it here, and the model raises if it is
changed afterwards.
"""
import os

VERSIONS = ("3ab49b0", "dc1")
EDGES = ("shifted", "fixed")


def _check(version: str) -> str:
    if version not in VERSIONS:
        raise ValueError(f"cosmolike_version must be one of {VERSIONS}, not {version!r}")
    return version


cosmolike_version: str = _check(os.environ.get("PYCOSMOLIKE_VERSION", "3ab49b0"))


def set_cosmolike_version(version: str) -> None:
    """Select the code reproduced: "3ab49b0" (the default) or "dc1" (the June 2025 code); see the module's docstring."""
    global cosmolike_version
    cosmolike_version = _check(version)


source_edge: "str | float" = "shifted"


def check_source_edge(edge: "str | float") -> None:
    """Raise a ValueError unless `edge` is one of `EDGES` or a redshift above 0."""
    number = isinstance(edge, (int, float)) and not isinstance(edge, bool)
    if not (number and 0 < edge < float("inf")) and edge not in EDGES:
        raise ValueError(f"source_edge: {edge!r} (expected one of {EDGES}, or a redshift above 0)")


def source_edge_at(edge: "str | float", zmax_all: float, max_shift: float) -> float:
    """The far edge in redshift under the option's value `edge`, for the n(z) table's top and the largest
    positive shift of a source bin."""
    if edge == "shifted":
        return zmax_all + max_shift
    return zmax_all if edge == "fixed" else min(float(edge), zmax_all)


def set_source_edge(edge: "str | float") -> None:
    """Select the far edge of the source integrals: "shifted" (the default), "fixed" (zmax_all, the June 2025
    code's), or a redshift; see the module's docstring."""
    global source_edge
    check_source_edge(edge)
    source_edge = edge


def is_dc1() -> bool:
    """True when the June 2025 code (DC1) is selected."""
    return cosmolike_version == "dc1"
