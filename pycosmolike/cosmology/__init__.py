"""The cosmology: the background, the growth, and the matter power spectra, from a pluggable provider.

Classes
-------
Provider : Base class of the providers of the cosmology's tables.
TablesProvider : The tables as the likelihood hands them over (CAMB through Cobaya today).
Baryons : The baryonic ratio P_hydro / P_DMO (none for DC1).
OneLoop : The FAST-PT one-loop tables of the galaxy bias and the alignments.
Cosmology : The parameters, the provider's tables in CosmoLike's layout, and their evaluation.

Notes
-----
CosmoLike's internal units are kept: distances in c/H0, wavenumbers in (c/H0)^-1, power in (c/H0)^3, converted
only where the tables are read (cosmolike/cosmo3D.c). The tables are stored as the provider gives them (chi in
Mpc/h, k in h/Mpc, P in (Mpc/h)^3), in the layout of `cosmology` of cosmolike/structs.h, which the legacy readers
(`cosmo3D.chi`, `growfac`, `p_lin`, `Pdelta`) interpolate; while the two-point functions run on the legacy
translation, `Cosmology` writes them into that global structure.

"""

import numpy as np

from pycosmolike import kernels
from pycosmolike.config import Config
from pycosmolike.numerics.helpers import RandomNumber


def changed(old: np.array, new: np.array) -> bool:
    """Whether a table changed: a new size, or any entry differing by more than CosmoLike's tolerance (`fdiff`,
    cosmolike/basics.h: a relative 1e-13 and an absolute 2e-38), so that a change below it keeps the products."""
    if old is None or old.shape != new.shape:
        return True
    d = np.abs(old - new)
    return bool(np.any((d >= Cosmology.RTOL_CHANGE*np.abs(old + new)) & (d >= Cosmology.ATOL_CHANGE)))


class Provider:
    """Base class of the providers: each gives the cosmology's parameters and tables at a point.

    Methods
    -------
    tables : The parameters and tables at the current point.

    """

    def tables(self) -> dict:
        """The parameters and tables (the keys of `TablesProvider`). This is a hook for derived classes."""
        raise NotImplementedError


class TablesProvider(Provider):
    """The tables as the caller hands them over, in the likelihood's grids and units.

    Attributes
    ----------
    data : dict
        `omegam`, `omegab`, `omegan2` (omega_nu h^2), `H0` (km/s/Mpc); `log10k_2D` (k in h/Mpc), `z_2D`,
        `lnP_linear`, `lnP_linear_cb` (empty when none), `lnP_nonlinear` (flattened, `[i_k*nz + i_z]`, P in
        (Mpc/h)^3); `G` and `z_G` (G with D = G a; `z_G` empty for `z_2D`); `z_1D`, `chi` (chi in Mpc/h).
        With `tracers.IA_code` 1, also `IA_PS` and `bias_PS`, the one-loop tables of Python's FAST-PT as its theory
        block gives them (`OneLoop.set_python_tables`).

    """

    def __init__(self, data: dict) -> None:
        self.data = data

    def tables(self) -> dict:
        return self.data


class Baryons:
    """The baryonic ratio P_hydro / P_DMO applied to the nonlinear power, or none.

    Attributes
    ----------
    scenario : str or None
        The simulation of CosmoLike's library (`init_baryons_contamination`); None for none (DC1).

    """

    def __init__(self, scenario: str | None = None) -> None:
        if scenario is not None:
            raise ValueError("cosmology.baryons: only None is supported in this version (DC1)")
        self.scenario = scenario


class OneLoop:
    """The FAST-PT one-loop tables: the galaxy bias terms (`FPTbias`) and the alignment terms (`FPTIA`).

    The tables are computed when the two-point functions first need them after the power spectrum changed (the
    legacy `pt_cfastpt.c`, keyed on `cosmology.random`); this class holds their setting and gives them to readers.

    Attributes
    ----------
    internal_boost : float
        The FAST-PT internal grid as a fraction of the output grid, times the accuracy boost (the config's
        `accuracy.fpt_internal_boost`).

    Methods
    -------
    bias_tables : The bias terms' table (`FPTbias.tab`), computed if needed.
    ia_tables : The alignment terms' table (`FPTIA.tab`), computed if needed.
    set_python_tables : Install a point's tables from Python's FAST-PT (`tracers.IA_code` 1).

    """

    def __init__(self, cfg: Config) -> None:
        self.internal_boost = float(cfg.accuracy.fpt_internal_boost)

    def bias_tables(self) -> np.array:
        from pycosmolike._cosmolike.cosmolike import structs
        from pycosmolike.cosmology import oneloop as pt_cfastpt
        pt_cfastpt.get_FPT_bias()
        return structs.FPTbias.tab

    def ia_tables(self) -> np.array:
        from pycosmolike._cosmolike.cosmolike import structs
        from pycosmolike.cosmology import oneloop as pt_cfastpt
        pt_cfastpt.get_FPT_IA()
        return structs.FPTIA.tab

    def set_python_tables(self, ia: tuple, bias: tuple) -> None:
        """Install a point's one-loop tables from Python's FAST-PT (`tracers.IA_code` 1), as cocoa_roman_real's
        likelihood passes them: `ia` = (FPTIA, k_cut), a 12 x N array with k in h/Mpc in row -2; `bias` = (FPTbias,
        sigma4), an 8 x N array on the same k grid.

        Replaces: cosmolike/generic_interface.cpp#cosmolike_interface::set_IA_PS,
        cosmolike/generic_interface.cpp#cosmolike_interface::set_bias_PS.
        """
        from pycosmolike._cosmolike.cosmolike import generic_interface as gi
        (fptia, kcut), (fptbias, sigma4) = ia, bias
        fptia, fptbias = np.asarray(fptia, dtype=float), np.asarray(fptbias, dtype=float)
        if (fptia.ndim != 2 or fptbias.ndim != 2 or fptia.shape[0] != 12 or fptbias.shape[0] != 8
                or fptbias.shape[1] != fptia.shape[1]):
            raise ValueError(f"OneLoop.set_python_tables: tables of shapes {fptia.shape} and {fptbias.shape} (expected "
                             "12 x N and 8 x N)")
        kmin, kmax, n = float(fptia[-2, 0]), float(fptia[-2, -1]), len(fptia[0])
        gi.set_IA_PS(fptia.flatten(order="C"), kmin, kmax, float(kcut), n)
        gi.set_bias_PS(fptbias.flatten(order="C"), kmin, kmax, float(kcut), float(sigma4), n)


class Cosmology:
    """The cosmological parameters and the provider's tables, in CosmoLike's layout.

    Attributes
    ----------
    cfg : Config
    linear : bool
        P_delta is the linear spectrum (True) or the provider's nonlinear table (False, "Halofit").
    provider : Provider or None
        The provider of the current point.
    baryons : Baryons
    one_loop : OneLoop
    Omega_m, Omega_b, Omega_nu, h0 : float
        The parameters of the current point (Omega_m includes the massive neutrinos).
    chi_table : np.array, shape: `(2, nz)`, dtype: ``float``
        z and chi(z) in Mpc/h.
    G_table : np.array, shape: `(3, nz)`, dtype: ``float``
        z, G(z) with D = G a, and the growth rate f from a five-point Lagrange stencil of G.
    lnPL_table, lnP_table : np.array, shape: `(nk+1, nz+1)`, dtype: ``float``
        ln P_lin and ln P_NL, with log10 k in the last column and z in the last row.
    lnPL_cb_table : np.array, shape: `(nk, nz)`, dtype: ``float``, or None
        ln P_cb on the grid of P_lin.
    version : int
        Raised whenever a parameter or a table changes.

    Methods
    -------
    apply_runmode : Write the run mode into `pdeltaparams`.
    update : Move to a new point: the parameters and the tables, each written where it changed.
    chi, growfac, f_growth, p_lin, Pdelta : The legacy readers of the tables (for inspection and tests).

    """

    COVER_H0 = 2997.92458  # c/H0 in Mpc/h: the unit of distances (cosmolike/structs.c, cosmology.coverH0).
    RTOL_CHANGE = 1.0e-13  # A table changed if an entry differs by more than this, relatively (fdiff).
    ATOL_CHANGE = 2.0e-38  # ... and by more than this, absolutely.
    STENCIL_WIDTH = 5  # Nodes of the growth rate's stencil.
    SEGMENT_RTOL = 1e-9  # Tolerance of the uniform segments of the tables' axes.

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.linear = bool(cfg.cosmology.linear)
        self.provider = None
        self.last_tables = None  # The tables of the current point, as the provider gave them.
        self.baryons = Baryons()
        self.one_loop = OneLoop(cfg)
        self.Omega_m = self.Omega_b = self.Omega_nu = self.h0 = None
        self.chi_table = self.G_table = self.lnPL_table = self.lnP_table = self.lnPL_cb_table = None
        self.version = 0  # Raised whenever a part changes: the two-point functions recompute what reads it.
        self._p_args = {}  # The interpolators' arguments of each P table (p_args).

    def apply_runmode(self) -> None:
        """Write the run mode into `pdeltaparams.runmode`.

        Replaces: cosmolike/generic_interface.cpp#cosmolike_interface::init_cosmo_runmode.
        """
        from pycosmolike._cosmolike.cosmolike import structs
        structs.pdeltaparams.runmode = "linear" if self.linear else "Halofit"

    def update(self, provider: Provider, force: bool = False) -> None:
        """Move to the provider's point: each part is installed (and written into `cosmology`, with a new cache
        key) only if it changed, or always with `force`.

        Replaces: cosmolike/generic_interface.cpp#cosmolike_interface::set_cosmological_parameters,
        cosmolike/generic_interface.cpp#cosmolike_interface::set_linear_power_spectrum,
        cosmolike/generic_interface.cpp#cosmolike_interface::set_linear_power_spectrum_cb,
        cosmolike/generic_interface.cpp#cosmolike_interface::clear_linear_power_spectrum_cb,
        cosmolike/generic_interface.cpp#cosmolike_interface::set_non_linear_power_spectrum,
        cosmolike/generic_interface.cpp#cosmolike_interface::set_growth,
        cosmolike/generic_interface.cpp#cosmolike_interface::set_distances.

        The order is the likelihood's (`set_cosmo_related` in CoCoA's likelihood class, outside the mapped code).
        """
        self.provider = provider
        c = provider.tables()
        self.last_tables = c  # Read once per point; Model.update takes the one-loop tables from it.
        self._set_parameters(float(c["omegam"]), float(c["omegab"]), float(c["H0"]), float(c["omegan2"]), force)
        log10k = np.asarray(c["log10k_2D"], dtype=float)
        z2d = np.asarray(c["z_2D"], dtype=float)
        self._set_lnP("lnPL", log10k, z2d, np.asarray(c["lnP_linear"], dtype=float), force)
        if len(c["lnP_linear_cb"]) == 0:
            self._clear_lnPL_cb()
        else:
            self._set_lnPL_cb(log10k, z2d, np.asarray(c["lnP_linear_cb"], dtype=float), force)
        self._set_lnP("lnP", log10k, z2d, np.asarray(c["lnP_nonlinear"], dtype=float), force)
        zG = z2d if len(c["z_G"]) == 0 else np.asarray(c["z_G"], dtype=float)
        self._set_growth(zG, np.asarray(c["G"], dtype=float), force)
        self._set_distances(np.asarray(c["z_1D"], dtype=float), np.asarray(c["chi"], dtype=float), force)

    def _new_key(self) -> None:
        """A part changed: a new version for the families that read the cosmology, and a new cache key for the
        legacy tables."""
        from pycosmolike._cosmolike.cosmolike import structs
        self.version += 1
        structs.cosmology.random = RandomNumber.get_instance().get()

    def _set_parameters(self, omega_m: float, omega_b: float, H0: float, omega_nu_h2: float, force: bool) -> None:
        """Omega_m, Omega_b, Omega_nu = omega_nu h^2/h^2, and h = H0/100 (flat: Omega_v = 1 - Omega_m)."""
        from pycosmolike._cosmolike.cosmolike import structs
        if not H0 > 0.0:
            raise ValueError(f"cosmology H0 = {H0} km/s/Mpc must be > 0")
        if not omega_nu_h2 >= 0.0:
            raise ValueError(f"cosmology omega_nu h^2 = {omega_nu_h2} must be >= 0")
        h = H0/100.0
        omega_nu = omega_nu_h2/(h*h)
        if not omega_nu < omega_m:
            raise ValueError(f"cosmology Omega_nu = {omega_nu} must be < Omega_m = {omega_m} (Omega_m includes the "
                             "massive neutrinos)")
        new = np.array([omega_m, omega_b, omega_nu, H0/100.0])
        old = None if self.Omega_m is None else np.array([self.Omega_m, self.Omega_b, self.Omega_nu, self.h0])
        if force or changed(old, new):
            self.Omega_m, self.Omega_b, self.Omega_nu, self.h0 = omega_m, omega_b, omega_nu, H0/100.0
            c = structs.cosmology
            c.Omega_m = omega_m
            c.Omega_v = 1.0 - omega_m
            c.Omega_b = omega_b
            c.Omega_nu = omega_nu
            c.h0 = H0/100.0
            c.MGSigma = 0.0
            c.MGmu = 0.0
            self._new_key()

    def _segments(self, x: np.array, name: str) -> tuple:
        """The uniform segments of an axis (cosmolike/basics.c, detect_uniform_segments): (nseg, start, len, xmin,
        inv_dx), the arrays of length MAX_GRID_SEGMENTS."""
        from pycosmolike._cosmolike.cosmolike import structs
        from pycosmolike.numerics import basics
        n = structs.MAX_GRID_SEGMENTS
        start, length = np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32)
        xmin, inv_dx = np.zeros(n), np.zeros(n)
        nseg = basics.detect_uniform_segments(x, x.size, self.SEGMENT_RTOL, n, start, length, xmin, inv_dx, name)
        return nseg, start, length, xmin, inv_dx

    def _set_lnP(self, which: str, log10k: np.array, z: np.array, lnP: np.array, force: bool) -> None:
        """ln P_lin ("lnPL") or ln P_NL ("lnP"): the table with its axes, the log10 k axis one uniform segment."""
        from pycosmolike._cosmolike.cosmolike import structs
        nk, nz = log10k.size, z.size
        if nk*nz != lnP.size:
            raise ValueError(f"cosmology {which}: {lnP.size} values for a {nk} x {nz} grid")
        if np.any(np.isnan(log10k)) or np.any(np.isnan(z)) or np.any(np.isnan(lnP)):
            raise ValueError(f"cosmology {which}: NaN in the table")
        table = np.empty((nk + 1, nz + 1))
        table[:nk, nz] = log10k
        table[nk, :nz] = z
        table[:nk, :nz] = lnP.reshape(nk, nz)
        table[nk, nz] = 0.0  # Unread corner.
        old = getattr(self, which + "_table")
        if not (force or old is None or changed(old[:nk, :nz] if old.shape == table.shape else old, table[:nk, :nz])
                or changed(old[:, nz], table[:, nz]) or changed(old[nk, :], table[nk, :])):
            return
        nseg, _, _, xmin, inv_dx = self._segments(log10k, which + " log10k")
        if nseg != 1:
            raise ValueError(f"cosmology {which}: the log10 k axis must be one uniform segment, not {nseg}")
        c = structs.cosmology
        setattr(c, which + "_nk", nk)
        setattr(c, which + "_nz", nz)
        setattr(c, which + "_log10k_min", xmin[0])
        setattr(c, which + "_log10k_inv_dx", inv_dx[0])
        zseg = self._segments(z, which + " z")
        setattr(c, which + "_z_nseg", zseg[0])
        for k, v in zip(("start", "len", "xmin", "inv_dx"), zseg[1:]):
            getattr(c, f"{which}_z_seg_{k}")[:] = v
        setattr(self, which + "_table", table)
        setattr(c, which, table)
        start = np.zeros(structs.MAX_GRID_SEGMENTS, dtype=np.int32)
        start[:] = zseg[1]
        self._p_args[which] = (table, int(nk), int(nz), xmin[0], inv_dx[0], self.COVER_H0, zseg[0], start,
                               np.array(zseg[3]), np.array(zseg[4]))
        if which == "lnPL":  # The P_cb table belongs to the replaced spectrum.
            self.lnPL_cb_table = None
            c.lnPL_cb = None
        self._new_key()

    def _set_lnPL_cb(self, log10k: np.array, z: np.array, lnP: np.array, force: bool) -> None:
        """ln P_cb on exactly the grid of P_lin, installed after it."""
        from pycosmolike._cosmolike.cosmolike import structs
        L = self.lnPL_table
        if L is None:
            raise ValueError("cosmology lnPL_cb: no linear P(k) installed (the P_cb table lives on its grid)")
        nk, nz = L.shape[0] - 1, L.shape[1] - 1
        if (nk, nz) != (log10k.size, z.size) or nk*nz != lnP.size:
            raise ValueError(f"cosmology lnPL_cb: grid {log10k.size} x {z.size} differs from P_lin's {nk} x {nz}")
        if changed(L[:nk, nz], log10k) or changed(L[nk, :nz], z):
            raise ValueError("cosmology lnPL_cb: an axis node differs from P_lin's")
        if np.any(np.isnan(lnP)):
            raise ValueError("cosmology lnPL_cb: NaN in the table")
        table = np.array(lnP.reshape(nk, nz))
        if force or changed(self.lnPL_cb_table, table):
            self.lnPL_cb_table = table
            structs.cosmology.lnPL_cb = table
            self._new_key()

    def _clear_lnPL_cb(self) -> None:
        from pycosmolike._cosmolike.cosmolike import structs
        if self.lnPL_cb_table is not None or structs.cosmology.lnPL_cb is not None:
            self.lnPL_cb_table = None
            structs.cosmology.lnPL_cb = None
            self._new_key()

    def _set_growth(self, z: np.array, G: np.array, force: bool) -> None:
        """G(z), with D = G a, and the growth rate f = 1 - (1+z) (dG/dz)/G from the five-point Lagrange derivative
        of G at each node (the window slid inward at the ends of the table)."""
        from pycosmolike._cosmolike.cosmolike import structs
        if z.size != G.size:
            raise ValueError(f"cosmology G: {z.size} redshifts for {G.size} values")
        if z.size < self.STENCIL_WIDTH:
            raise ValueError(f"cosmology G: {z.size} nodes; the growth rate's stencil needs {self.STENCIL_WIDTH}")
        if np.any(np.isnan(z)) or np.any(np.isnan(G)):
            raise ValueError("cosmology G: NaN in the table")
        old = self.G_table
        if not (force or old is None or changed(old[0], z) or changed(old[1], G)):
            return
        c = structs.cosmology
        nseg, start, length, xmin, inv_dx = self._segments(z, "G z")
        c.G_nz = z.size
        c.G_z_nseg = nseg
        c.G_z_seg_start[:], c.G_z_seg_len[:], c.G_z_seg_xmin[:], c.G_z_seg_inv_dx[:] = start, length, xmin, inv_dx
        table = np.empty((3, z.size))
        table[0], table[1] = z, G
        kernels.background._set_growth_rate_nb(z.size, self.STENCIL_WIDTH, table[0], table[1], table[2])
        self.G_table = table
        c.G = table
        self._f_growth_args = (table, nseg, start.astype(np.int32), xmin, inv_dx, z.size)
        self._new_key()

    def _set_distances(self, z: np.array, chi: np.array, force: bool) -> None:
        """chi(z) in Mpc/h, with the segments of its z axis and the bucket index of a(chi)."""
        from pycosmolike._cosmolike.cosmolike import structs
        from pycosmolike.cosmology import background as cosmo3D
        if z.size != chi.size or z.size == 0:
            raise ValueError(f"cosmology chi: {z.size} redshifts for {chi.size} distances")
        if z.size < 5:
            raise ValueError(f"cosmology chi: {z.size} nodes (at least 5 needed)")
        old = self.chi_table
        table = np.array([z, chi])
        if not (force or changed(old, table)):
            return
        if np.any(np.isnan(table)):
            raise ValueError("cosmology chi: NaN in the table")
        c = structs.cosmology
        c.chi_nz = z.size
        # Under cosmolike_version "dc1", no segments and no bucket index: chi_all and a_chi bisect as the June 2025
        # code did, which accepts its grid with z = 3.0 repeated (pycosmolike's README, The version toggle).
        if not self.cfg.is_dc1():
            nseg, start, length, xmin, inv_dx = self._segments(z, "chi z")
            c.chi_z_nseg = nseg
            c.chi_z_seg_start[:], c.chi_z_seg_len[:] = start, length
            c.chi_z_seg_xmin[:], c.chi_z_seg_inv_dx[:] = xmin, inv_dx
        self.chi_table = table
        c.chi = table
        if self.cfg.is_dc1():
            c.chi_bucket = None
            c.chi_nbucket = 0
        else:
            cosmo3D.set_chi_bucket_index()
        # The interpolators' arguments (as cosmo3D's chi_args and a_chi_args give them): the table, the segments of
        # its z axis (none under "dc1"), and a(chi)'s bucket index.
        segs = (c.chi_z_nseg, np.array(c.chi_z_seg_start), np.array(c.chi_z_seg_xmin), np.array(c.chi_z_seg_inv_dx))
        dc1 = self.cfg.is_dc1()
        self._chi_args = (table, segs[0], segs[1], segs[2], segs[3], z.size, self.COVER_H0, dc1)
        bucket = c.chi_bucket if c.chi_bucket is not None else np.zeros(1, dtype=np.int32)
        self._a_chi_args = (table, z.size, self.COVER_H0, bucket, c.chi_bucket_min, c.chi_bucket_inv_dx,
                            c.chi_nbucket, dc1)
        self._new_key()

    def nodes(self, amin: float, amax: float, w: "object") -> "object":
        """The cosmology at the nodes of a Gauss-Legendre rule in a on [amin, amax]: a, the weights, chi, D, H/H0,
        and dchi/da (a `cosmo2D.cosmo_nodes`, `data[CN_NPARAMS][npts]`), for the Limber integrals.

        Replaces: cosmolike/cosmo2D.c#create_cosmo_nodes (from the cosmology's own tables, by the kernel
        `kernels.background._nodes_nb`; the plain loops run the legacy function, the kernel's reference).
        """
        return self.nodes_panels(np.array([amin]), np.array([amax]), w)

    def nodes_panels(self, lower: np.array, upper: np.array, w: "object") -> "object":
        """The cosmology at the nodes of the rule w on each panel [lower[q], upper[q]], the panels concatenated
        (`w.n` nodes each), as `nodes`.

        Replaces: cosmolike/cosmo2D.c#create_cosmo_nodes_lens (the nodes; its panels; the range and the split are the
        lens tracer's, `GalaxyDensity.limber_panels`).
        """
        from pycosmolike.numerics import basics
        from pycosmolike.twopoint import angular as cosmo2D
        lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        n = int(w.n)
        cn = cosmo2D.cosmo_nodes()
        cn.npts = n*lower.size
        cn.data = basics.malloc2d(cosmo2D.CN_NPARAMS, cn.npts)
        kernels.background._nodes_nb(lower, upper, n, np.asarray(w.x), np.asarray(w.w), self.chi_args(),
                                     self.f_growth_args(), cn.data)
        return cn

    def p_args(self, linear: bool) -> tuple:
        """The arguments of the P(k, a) twins (`kernels.background._p_zcell_nb`, `_p_read_nb`) for P_lin (linear)
        or P_NL: the table, its sizes, the log10 k axis's start and inverse step, c/H0, and the z axis's uniform
        segments.

        Replaces: cosmolike/cosmo3D.c (the translation's p_at_a_args; from the cosmology's own tables, not the global
        structure).
        """
        return self._p_args["lnPL" if linear else "lnP"]

    def p_lin_args(self) -> tuple:
        """The arguments of P_lin(k, a)'s twin (`kernels.background._p_lin_nb`): the table, its sizes, the log10 k
        axis's start and inverse step, the z axis's uniform segments, and c/H0. Replaces: cosmo3D's p_lin_args."""
        t, nk, nz, xmin, inv_dx, coverH0, nseg, start, seg_xmin, seg_inv_dx = self._p_args["lnPL"]
        return (t, nk, nz, xmin, inv_dx, nseg, start, seg_xmin, seg_inv_dx, coverH0)

    def chi_args(self) -> tuple:
        """The arguments of chi(a)'s twins (`kernels.background._chi_all_nb`, `_hoverh0_nb`). Replaces: cosmo3D's
        chi_args."""
        return self._chi_args

    def a_chi_args(self) -> tuple:
        """The arguments of a(chi)'s twin (`kernels.background._a_chi_nb`). Replaces: cosmo3D's a_chi_args."""
        return self._a_chi_args

    def f_growth_args(self) -> tuple:
        """The arguments of f(z)'s twin (`kernels.background._f_growth_nb`). Replaces: cosmo3D's f_growth_args."""
        return self._f_growth_args

    def limber_p(self, cn_stack: np.array, npts: np.array, nbin: int, lx: np.array, nell: int, linear: bool,
                 pivot: bool, apiv: np.array, invgf2: np.array, out: np.array) -> None:
        """P((l + 1/2)/f_K, a) at every Limber node and multipole (or, with pivot, the separable linear term
        D^2/D(a_piv)^2 P_lin(k, a_piv)), into out[bin][l][node]: P_lin if `linear` or the run mode is linear,
        else P_NL.

        Replaces: cosmolike/cosmo2D.c (the translation's limber_p_nodes_numba; the kernel `_limber_p_nodes_nb`,
        unchanged).
        """
        kernels.limber._limber_p_nodes_nb(nbin, npts, cn_stack, lx, nell, pivot, apiv, invgf2,
                                          self.p_args(linear or self.linear), out)

    # The legacy readers, for inspection and tests (the two-point functions call them directly).

    @staticmethod
    def chi(a: float) -> float:
        """The comoving distance at scale factor a, in c/H0."""
        from pycosmolike.cosmology import background as cosmo3D
        return cosmo3D.chi(a)

    @staticmethod
    def growfac(a: float) -> float:
        """The growth factor D(a), normalized to 1 today."""
        from pycosmolike.cosmology import background as cosmo3D
        return cosmo3D.growfac(a)

    @staticmethod
    def f_growth(z: float) -> float:
        """The growth rate f = dln D/dln a at redshift z."""
        from pycosmolike.cosmology import background as cosmo3D
        return cosmo3D.f_growth(z)

    @staticmethod
    def p_lin(k: float, a: float) -> float:
        """The linear power at k in (c/H0)^-1, in (c/H0)^3."""
        from pycosmolike.cosmology import background as cosmo3D
        return cosmo3D.p_lin(k, a)

    @staticmethod
    def Pdelta(k: float, a: float) -> float:
        """The matter power of the run mode at k in (c/H0)^-1, in (c/H0)^3."""
        from pycosmolike.cosmology import background as cosmo3D
        return cosmo3D.Pdelta(k, a)
