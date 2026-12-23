"""The two-point functions: C_l of any pair of fields, and their bin-averaged transforms to real space.

Classes
-------
TwoPoint : C_l (Limber and non-Limber) and the real-space estimators xi_pm, gamma_t, and w of the layout's pairs.

Notes
-----
The real-space estimators are sums over every integer multipole of C_l against bin-averaged Legendre operators,

    xi_pm^ij(theta_a) = sum_l G_l^pm(a) C_l^EE,ij (+/- C_l^BB),   gamma_t^ij(theta_a) = sum_l P_l^gs(a) C_l^gs,ij,
    w^i(theta_a) = sum_l P_l^gg(a) C_l^gg,ii,

for l from 1 to LMAX - 1, with C_l computed exactly below LMIN_TAB, read from a Limber table (uniform in ln l)
above it, and, for gamma_t and w unless Limber is adopted, from the non-Limber engines below LMAX_NOLIMBER, each
pair switching to Limber once the two agree to a tolerance. The operators and the tables' grids depend only on the
angular bins and the accuracy: `TwoPoint` builds them once per run (`setup`). The Limber tables and the sums of
each probe are kept with the versions of the families they read, and recomputed only when one of them changed (the
cosmology and the shear's photo-z and alignments for xi_pm; those and the lenses' bias and photo-z for gamma_t; the
cosmology and the lenses for w): caches by dependency, not by CosmoLike's random keys. The integrals are
`TwoPoint`'s own (the Limber engines at the quadrature nodes, the non-Limber engines with their FFTLog transforms),
calling the array-in, array-out kernels of `pycosmolike.kernels` with the arguments the families hand over (the
tracers' n(z), windows, efficiencies, and nuisance; the cosmology's tables and its values at the nodes), and
reading the accuracy settings and the Limber switches from the configuration. The models the kernels do not cover
(TATT, halo-model alignments, the HOD, the one-loop bias, RSD in galaxy-galaxy lensing) and the plain loops run the
engines of the translation (cosmolike/cosmo2D.c), which read CosmoLike's global structures; each such
fallback is logged once per process. The C_l of one pair at one multipole (`C_ss`, `C_gs`, `C_gg`) and the Fourier
reads under "dc1" come from the translation's tables.

"""

import math

from typing import TYPE_CHECKING

import numpy as np

from pycosmolike import kernels
from pycosmolike.config import Config

if TYPE_CHECKING:  # Type hints only: these modules sit at or below this one's layer.
    from pycosmolike.cosmology import Cosmology
    from pycosmolike.layout import Layout
    from pycosmolike.tracers import GalaxyDensity, Shear


_FALLBACKS_LOGGED = set()  # The translation's engines a fallback has been logged for, in this process.


def _fallback(engine: str, reason: str) -> None:
    """Log, once per engine and process at the info level, that an engine of the translation runs instead of the
    kernels."""
    if engine in _FALLBACKS_LOGGED:
        return
    _FALLBACKS_LOGGED.add(engine)
    from pycosmolike._translated.lib import log
    log.spdlog_info("{}: the translation's engine {} runs ({}); logged once per process", "TwoPoint", engine, reason)


def _read_only(result: "np.array | tuple") -> None:
    """Mark a cached result (an array, or a tuple of arrays) read-only."""
    for a in (result if isinstance(result, tuple) else (result,)):
        a.setflags(write=False)


class LimberTable:
    """A Limber C_l table on a grid uniform in ln l: `tab` [..][npairs][nell], `lim` = (ln l_min, ln l_max, step)."""

    def __init__(self, nell: int, lim: np.array) -> None:
        self.nell = nell
        self.lim = lim
        self.tab = None


class FFTLogWork:
    """The work arrays of a non-Limber engine, kept across calls for one shape (the translation's engines' statics): the
    chi grid `x` [nchi], the radial kernels `fx` [rows][3][nchi], the wavenumbers `y` [rows][LNL][nchi], their
    transforms `Fy` [rows][3][LNL][nchi], the Limber terms `CLnl`, `CLlin` [npairs][LNL], the run multipoles `lx` [LNL],
    clustering's integrand `vres` [rows][LNL][nchi], and the three FFTLog configurations `cfg` (density, RSD,
    magnification or lensing)."""

    NU = (1., 1.01, 1.)  # The FFTLog bias exponent of each slot.
    DERIVATIVE = (0, 2, 0)  # The derivative order of each slot's kernel (RSD: 2).
    C_WINDOW_WIDTH = 0.25
    N_PAD = (200.0, 500.0, 500.0)  # Each slot's zero padding at 512 chi nodes, scaled with nchi.
    NCHI_PAD_REF = 512.0

    def __init__(self, nchi: int, rows: int, npairs: int, LNL: int, vres: bool) -> None:
        from pycosmolike._translated.cosmolike import basics
        from pycosmolike._translated.cosmolike import cosmo2D
        self.shape = (nchi, rows, npairs, LNL, vres)
        self.x = basics.malloc1d(nchi)
        self.y = basics.malloc3d(rows, LNL, nchi)
        self.Fy = basics.malloc4d(rows, 3, LNL, nchi)
        self.fx = basics.malloc3d(rows, 3, nchi)
        self.vres = basics.malloc3d(rows, LNL, nchi) if vres else None
        self.CLnl = basics.malloc2d(npairs, LNL)
        self.CLlin = basics.malloc2d(npairs, LNL)
        self.lx = basics.malloc1d(LNL)
        self.cfg = [cosmo2D.config() for _ in range(3)]
        for j, c in enumerate(self.cfg):
            c.nu = self.NU[j]
            c.c_window_width = self.C_WINDOW_WIDTH
            c.derivative = self.DERIVATIVE[j]
            c.N_pad = int(math.ceil(self.N_PAD[j]*nchi/self.NCHI_PAD_REF))

    def sizes(self, SIZE2: int, nchi: int) -> tuple:
        """The FFT sizes of the slots, N [SIZE2][3] (padding, nchi, an even size with prime factors 2, 3, 5, 7 only),
        and their largest, Nmax."""
        from pycosmolike._translated.cosmolike import cosmo2D
        Nmax = 0
        N = np.empty((SIZE2, 3), dtype=np.int32)
        for j in range(SIZE2):
            N[j, 0] = self.cfg[j].N_pad
            N[j, 1] = nchi
            raw = 2*int(N[j, 0]) + int(N[j, 1])
            if raw % 2: raw += 1
            N[j, 2] = int(cosmo2D.next_fft_size(raw))
            if N[j, 2] % 2:
                N[j, 2] = int(cosmo2D.next_fft_size(int(N[j, 2]) + 1))
            if N[j, 2] > Nmax:
                Nmax = int(N[j, 2])
        return N, Nmax


class TwoPoint:
    """The two-point functions of the model's fields.

    Attributes
    ----------
    cfg : Config
    adopt_limber_gs, adopt_limber_gg : int
        1: Limber at every multipole; 0: non-Limber below `LMAX_NOLIMBER` (galaxy-galaxy lensing, clustering).
    lmax : int
        The real-space sums run over l < lmax (`Ntable.LMAX`, the config's `accuracy.lmax`).
    lnell : np.array, shape: `(lmax+1,)`, dtype: ``float``
        ln l, for the reads of the C_l tables.
    G_pm : np.array, shape: `(2, ntheta, lmax)`, dtype: ``float``
        The bin-averaged operators of xi_+ and xi_-.
    P_gs, P_gg : np.array, shape: `(ntheta, lmax)`, dtype: ``float``
        The bin-averaged operators of gamma_t and w.

    Methods
    -------
    apply_switches : Write the Limber switches into `like.adopt_limber`, and the multipole limits into `limits`.
    setup : Build the real-space operators (once per run, after the layout and the accuracy are applied).
    xi_pm : xi_+ and xi_- of every shear pair, in the layout's pair order.
    gamma_t : gamma_t of every lens-source pair kept.
    w : w(theta) of every lens bin.
    limber_ss, limber_gs, limber_gg : The Limber tables of the three probes, kept by dependency.
    C_ss, C_gs, C_gg : The Limber C_l of one pair at a multipole, from the translation's tables.
    C_ss_ells, C_gs_ells, C_gg_ells : C_l of every pair at a list of multipoles (Fourier space).

    """

    LMAX_NOLIMBER = 150  # The non-Limber multipoles end here (limits.LMAX_NOLIMBER, cosmolike/structs.c).
    LMIN_TAB = 20  # The C_l tables start here; below it each l is computed (limits.LMIN_tab).

    LMIN = 1  # The real-space sums start here (the C_l and operators below it are 0).
    GS_NONLIMBER_TOLERANCE = 0.01  # gamma_t's switch from non-Limber to Limber (cosmolike/cosmo2D.c, w_gammat_tomo).
    GG_NONLIMBER_TOLERANCE = 0.002  # w's (core 8b3ec5a); 0.01 under "dc1", the June 2025 value.
    GG_NONLIMBER_TOLERANCE_DC1 = 0.01

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        for key in ("adopt_limber_gs", "adopt_limber_gg"):
            if getattr(cfg.twopoint, key) not in (0, 1):
                raise ValueError(f"twopoint.{key}: {getattr(cfg.twopoint, key)} (expected 0 or 1)")
        self.adopt_limber_gs = int(cfg.twopoint.adopt_limber_gs)
        self.adopt_limber_gg = int(cfg.twopoint.adopt_limber_gg)
        if self.cfg.is_dc1() and self.adopt_limber_gs != 1:
            # The June 2025 code had galaxy-galaxy lensing in Limber only (pycosmolike's README, the version toggle).
            from pycosmolike._translated.lib import log
            log.spdlog_info("{}: cosmolike_version dc1: adopt_limber_gs = 1 (Limber), not {}", "TwoPoint",
                            self.adopt_limber_gs)
            self.adopt_limber_gs = 1
        from pycosmolike.layout import Layout
        gs = Layout.PROBE_SETS.get(cfg.layout.probes, (0, 0))[1]
        if (1 == int(cfg.tracers.include_halo_IA) and gs
                and (1 == int(cfg.tracers.include_HOD_GX) or self.adopt_limber_gs != 1)):
            raise ValueError("tracers.include_halo_IA 1 needs tracers.include_HOD_GX 0 and twopoint.adopt_limber_gs 1 "
                             "(cosmolike/cosmo2D.c stops: \"include_halo_IA: needs include_HOD_GX = 0 and the Limber "
                             "gs (adopt_limber_gs = 1)\")")
        # The accuracy settings this family reads: the values `Config.apply_accuracy` writes into `Ntable`, taken
        # from the configuration, not read back from the globals.
        from pycosmolike._translated.cosmolike import structs
        acc = cfg.ntable()
        self.lmax_table = int(acc["LMAX"])
        self.n_ell = (int(acc[("N_ell", structs.NODES_DENSE)]), int(acc[("N_ell", structs.NODES_COARSE)]))
        self.high_def_integration = int(acc["high_def_integration"])
        self.nl_nchi = int(acc["NL_Nchi"])
        self.lmax = None
        self.lnell = self.G_pm = self.P_gs = self.P_gg = self._G_stacked = None
        self._xi = self._gt = self._w = None  # (key, result) of each probe's last sums.
        self._nodes_cache = {}  # The Limber nodes, by the versions they read and the rule's order.
        self._fftlog = {}  # The non-Limber engines' work arrays ("gs", "gg").
        self._kept = {}  # The real-space sums' C_l work arrays ("xi", "gt", "w"), kept between vectors.

    def _work_array(self, name: str, *shape: int) -> np.array:
        """The work array `name` of this shape, allocated at its first use and kept: a vector's caller writes every
        entry it reads (the values of the last vector are still in it), and fresh memory is not touched again for
        every vector."""
        from pycosmolike._translated.cosmolike import basics
        buf = self._kept.get(name)
        if buf is None or buf.shape != shape:
            buf = basics.malloc3d(*shape) if len(shape) == 3 else basics.malloc2d(*shape)
            self._kept[name] = buf
        return buf

    def apply_switches(self) -> None:
        """Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::init_adopt_limber_gs,
        cosmolike/generic_interface.cpp#cosmolike_interface::init_adopt_limber_gg."""
        from pycosmolike._translated.cosmolike import structs
        structs.like.adopt_limber[structs.LIMBER_GS] = self.adopt_limber_gs
        structs.like.adopt_limber[structs.LIMBER_GG] = self.adopt_limber_gg
        structs.limits.LMIN_tab = self.LMIN_TAB
        structs.limits.LMAX_NOLIMBER = self.LMAX_NOLIMBER

    def setup(self, layout: "Layout", cosmology: "Cosmology", sources: "Shear", lenses: "GalaxyDensity") -> None:
        """Build the real-space operators: ln l, and G_l^pm, P_l^gs, P_l^gg of each angular bin from the Legendre
        polynomials at the bins' edges (cosmolike/basics.c, set_bin_average), once per run.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#xi_pm_tomo (the geometry tiers), cosmolike/cosmo2D.c#w_gammat_tomo (the
        geometry tiers), cosmolike/cosmo2D.c#w_gg_tomo (the geometry tiers).
        """
        from pycosmolike._translated.cosmolike import basics
        self.layout, self.cosmology, self.sources, self.lenses = layout, cosmology, sources, lenses
        if layout.space != "real":  # Fourier space: the Limber engines' rules only.
            self._setup_limber_ss()
            self._setup_limber_gs()
            self._setup_limber_gg()
            return
        nt, L = layout.ntheta, self.lmax_table
        self.lmax = L
        lnell = basics.malloc1d(L + 1)
        for l in range(1, L + 1):
            lnell[l] = math.log(float(l))
        self.lnell = lnell

        # P_l and P_l' at the bins' edges, x = cos(theta).
        P = basics.malloc3d(4, nt, L + 1)
        Pmin, Pmax, dPmin, dPmax = P[0], P[1], P[2], P[3]
        xmin, xmax = np.empty(nt), np.empty(nt)
        for i in range(nt):
            r = basics.set_bin_average(i, 0)
            xmin[i], xmax[i] = r.xmin, r.xmax
        basics._set_bin_average_rows(nt, L, Pmin, Pmax, dPmin, dPmax)

        G = basics.malloc3d(2, nt, L)
        Pgs, Pgg = basics.malloc2d(nt, L), basics.malloc2d(nt, L)
        for i in range(nt):
            for l in range(self.LMIN):
                G[0][i][l] = G[1][i][l] = Pgs[i][l] = Pgg[i][l] = 0.0
        kernels.legendre._xi_pm_tomo_kernels_nb(nt, self.LMIN, L, xmin, xmax, Pmin, Pmax, dPmin, dPmax, G[0], G[1])
        kernels.legendre._w_gammat_tomo_kernel_nb(nt, self.LMIN, L, xmin, xmax, Pmin, Pmax, Pgs)
        kernels.legendre._w_gg_tomo_kernel_nb(nt, self.LMIN, L, xmin, xmax, Pmin, Pmax, Pgg)
        if (layout.angular_bins, layout.sky) != ("averages", "curved"):
            self._other_operators(G, Pgs, Pgg)
        self.G_pm, self.P_gs, self.P_gg = G, Pgs, Pgg
        self._G_stacked = G.reshape(2*nt, L)  # [G_l^+; G_l^-], for xi_pm's product (a view where the rows allow)
        self._xi = self._gt = self._w = None
        self._setup_limber_ss()
        self._setup_limber_gs()
        self._setup_limber_gg()

    SOURCE_Z_FLOOR = 1e-6  # The sources' Limber range starts at least at this redshift (cosmolike/cosmo2D.c).
    def _other_operators(self, G: np.array, Pgs: np.array, Pgg: np.array) -> None:
        """The operators of `layout.angular_bins` "centers" or `layout.sky` "flat" (`twopoint/angular.py`), written over
        the averages on the curved sky, with the vector's factor on each source leg."""
        from pycosmolike.twopoint.angular import center_operators, flat_sky_operators, taper
        layout, L = self.layout, self.lmax
        if layout.angular_bins == "centers":
            kernels_ = center_operators(layout.theta, L - 1, layout.sky)*taper(L - 1)
        else:
            kernels_ = flat_sky_operators(np.geomspace(*layout.vt, layout.ntheta + 1), L - 1)
        l = np.arange(self.LMIN, L, dtype=float)
        leg = np.sqrt((l - 1)*(l + 2)/(l*(l + 1)))
        for out, kernel, legs in ((G[0], kernels_[0], 2), (G[1], kernels_[1], 2), (Pgs, kernels_[2], 1),
                                  (Pgg, kernels_[3], 0)):
            out[:, self.LMIN:L] = kernel[:, self.LMIN:]*leg**legs

    GL_ORDER_SS_0 = 96  # The Gauss-Legendre order of the shear Limber integral at integration accuracy 0.
    GL_ORDER_GS_0 = 64  # ... of galaxy-galaxy lensing's (per lens bin).
    GL_ORDERS = {1: 128, 2: 256, 3: 512, 4: 1024, 5: 2048, 6: 4096}  # Both, at accuracies 1 to 6; 8192 above.

    def _gl_order(self, order0: int) -> int:
        """The Gauss-Legendre order of a Limber integral: order0 at integration accuracy 0, then 128 doubling up to
        8192; under "dc1", 60 + 50 times the accuracy (the June 2025 rule)."""
        hdi = abs(self.high_def_integration)
        if self.cfg.is_dc1():
            return 60 + 50*self.high_def_integration
        return order0 if hdi == 0 else self.GL_ORDERS.get(hdi, 8192)

    GL_ORDERS_GG = {0: 128, 1: 256, 2: 512, 3: 1024, 4: 1024, 5: 2048, 6: 4096}  # Clustering's, by accuracy.

    def _gl_order_gg(self) -> int:
        """The Gauss-Legendre order of clustering's Limber integral (per lens bin): 128 at integration accuracy 0,
        then 256, 512, 1024 (at 3 and 4), 2048, 4096, and 8192 above; under "dc1", 60 + 50 times the accuracy."""
        hdi = abs(self.high_def_integration)
        if self.cfg.is_dc1():
            return 60 + 50*self.high_def_integration
        return self.GL_ORDERS_GG.get(hdi, 8192)

    @staticmethod
    def _coarse_map(tab: LimberTable, lmin_ln: float, nc: int) -> None:
        """The coarse grid of a Limber table (nc nodes, N_ell[NODES_COARSE]; 0 or too many: none) and each dense
        node's coarse cell and offset in ln l."""
        from pycosmolike._translated.cosmolike import basics
        nell, lim = tab.nell, tab.lim
        tab.ncoarse = nc if (nc > 3 and nc < nell) else 0
        if tab.ncoarse == 0:
            return
        tab.dlnc = (lim[1] - lim[0]) / (float(tab.ncoarse) - 1.0)
        tab.lxc = basics.malloc1d(tab.ncoarse)
        for i in range(tab.ncoarse):
            tab.lxc[i] = math.exp(lim[0] + i*tab.dlnc)
        tab.qidx = np.empty(nell, dtype=np.int32)
        tab.qdel = basics.malloc1d(nell)
        for i in range(nell):
            r = float(i) * lim[2] / tab.dlnc
            j = min(int(r), tab.ncoarse - 2)
            tab.qidx[i] = j
            tab.qdel[i] = (r - j) * tab.dlnc

    @staticmethod
    def _coarse_to_dense(tab: LimberTable, nrow: int, tabc: np.array, table: np.array) -> None:
        """The dense table from the coarse one, by a natural cubic spline in ln l per row."""
        from pycosmolike._translated.cosmolike import basics
        nc, nell, hc = tab.ncoarse, tab.nell, tab.dlnc
        inv_hc = 1.0/hc
        cspl = basics.malloc2d(nrow, nc)
        kernels.limber._limber_coarse_to_dense_nb(nrow, nc, nell, hc, inv_hc, tab.qidx, tab.qdel, tabc, cspl, table)
        return

    def _setup_limber_ss(self) -> None:
        """The shear Limber table's grids: N_ell dense nodes uniform in ln l from max(LMIN_TAB - 1, 1) to LMAX + 1,
        computed exactly on a coarse grid of N_ell[NODES_COARSE] nodes (0: on every dense node) and read onto the
        dense one by a natural cubic spline; the Gauss-Legendre rule in a.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_ss_tomo_limber (the geometry tier).
        """
        from pycosmolike._translated.cosmolike import basics
        nell = self.n_ell[0]
        lim = np.zeros(3)
        lim[0] = math.log(max(self.LMIN_TAB - 1., 1.0))
        lim[1] = math.log(self.lmax_table + 1)
        lim[2] = (lim[1] - lim[0]) / (float(nell) - 1.)
        ss = LimberTable(nell, lim)
        ss.w = basics.malloc_gslint_glfixed(self._gl_order(self.GL_ORDER_SS_0))
        ss.lx = basics.malloc1d(nell)
        for i in range(nell):
            ss.lx[i] = math.exp(lim[0] + i * lim[2])
        self._coarse_map(ss, lim[0], self.n_ell[1])
        self._ss, self._ss_key = ss, None

    @staticmethod
    def _ell_prefactors(lx: np.array) -> tuple:
        """The spin prefactors of galaxy-galaxy lensing at the nodes: l(l+1)/(l+1/2)^2 (magnification) and
        sqrt((l-1)l(l+1)(l+2))/(l+1/2)^2 (shear; 0 where the product is not positive)."""
        from pycosmolike._translated.cosmolike import basics
        ep, ep2 = basics.malloc1d(lx.size), basics.malloc1d(lx.size)
        for i in range(lx.size):
            ell = lx[i] + 0.5
            ep[i] = lx[i]*(lx[i]+1.)/(ell*ell)
            tmp = (lx[i]-1.)*lx[i]*(lx[i]+1.)*(lx[i]+2.)
            ep2[i] = math.sqrt(tmp)/(ell*ell) if (tmp > 0) else 0.0
        return ep, ep2

    def _setup_limber_gs(self) -> None:
        """Galaxy-galaxy lensing's Limber table grids: N_ell dense nodes in ln l from max(LMIN_TAB, 1) to LMAX + 1,
        with the coarse grid, the spin prefactors, and the Gauss-Legendre rule of each lens bin's range.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_gs_tomo_limber (the geometry tier).
        """
        from pycosmolike._translated.cosmolike import basics
        nell = self.n_ell[0]
        lim = np.zeros(3)
        lim[0] = math.log(max(self.LMIN_TAB, 1.0))
        lim[1] = math.log(self.lmax_table + 1)
        lim[2] = (lim[1] - lim[0]) / (float(nell) - 1.0)
        gs = LimberTable(nell, lim)
        gs.w = basics.malloc_gslint_glfixed(self._gl_order(self.GL_ORDER_GS_0))
        gs.lx = basics.malloc1d(nell)
        for i in range(nell):
            gs.lx[i] = math.exp(lim[0] + i * lim[2])
        gs.ep, gs.ep2 = self._ell_prefactors(gs.lx)
        self._coarse_map(gs, lim[0], self.n_ell[1])
        if gs.ncoarse > 0:
            gs.epc, gs.ep2c = self._ell_prefactors(gs.lxc)
        self._gs, self._gs_key = gs, None

    def _setup_limber_gg(self) -> None:
        """Clustering's Limber table grid: N_ell nodes in ln l from max(LMIN_TAB, 1) to LMAX + 1, every one exact.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_gg_tomo_limber (the geometry tier).
        """
        from pycosmolike._translated.cosmolike import basics
        nell = self.n_ell[0]
        lim = np.zeros(3)
        lim[0] = math.log(max(self.LMIN_TAB, 1.0))
        lim[1] = math.log(self.lmax_table + 1)
        lim[2] = (lim[1] - lim[0]) / (float(nell) - 1.0)
        gg = LimberTable(nell, lim)
        gg.w = basics.malloc_gslint_glfixed(self._gl_order_gg())
        gg.lx = basics.malloc1d(nell)
        for i in range(nell):
            gg.lx[i] = math.exp(lim[0] + i*lim[2])
        self._gg, self._gg_key = gg, None

    def limber_ss(self) -> LimberTable:
        """The shear Limber table, C_l^EE and C_l^BB of every pair (`tab` [2][npairs][nell]), recomputed when the
        cosmology or the shear's nuisance changed.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_ss_tomo_limber (the physics tier; the integrals by `_ss_work`, at the
        nodes from `Cosmology.nodes`, kept by `_source_nodes`).
        """
        from pycosmolike._translated.cosmolike import basics
        ss = self._ss
        key = self._key(self.cosmology, self.sources)
        if self._ss_key == key:
            return ss
        NSIZE, nell = len(self.layout.shear_pairs), ss.nell
        table = basics.malloc3d(2, NSIZE, nell)
        basics.zero3d(table, 2, NSIZE, nell)
        cn = self._source_nodes(ss.w)
        if ss.ncoarse > 0:
            tabc = basics.malloc3d(2, NSIZE, ss.ncoarse)
            basics.zero3d(tabc, 2, NSIZE, ss.ncoarse)
            self._ss_work(cn, ss.lxc, ss.ncoarse, NSIZE, tabc)
            for c in range(2):
                self._coarse_to_dense(ss, NSIZE, tabc[c], table[c])
        else:
            self._ss_work(cn, ss.lx, nell, NSIZE, table)
        ss.tab = table
        self._ss_key = key
        return ss

    def _source_nodes(self, w: "object") -> "object":
        """The cosmology at the shear integrals' nodes, the rule w on the sources' support shifted by the photo-z,
        kept while the cosmology and the shear's nuisance do not change (the caller must not release them)."""
        key = (self._key(self.cosmology, self.sources), int(w.n))
        cn = self._nodes_cache.get(("ss",) + key)
        if cn is None:
            amin = 1./(self.sources.zmax_photoz() + 1.)  # The support shifted by the photo-z.
            amax = 1./(1.+max(self.sources.sample.zall[0], self.SOURCE_Z_FLOOR))
            cn = self.cosmology.nodes(amin, amax, w)
            self._nodes_cache = {k: v for k, v in self._nodes_cache.items() if k[0] != "ss" or k[1] == key[0]}
            self._nodes_cache[("ss",) + key] = cn
        return cn

    def _lens_nodes(self, w: "object") -> list:
        """The cosmology at each lens bin's Limber nodes (the rule w on the panels of `GalaxyDensity.limber_panels`),
        kept while the cosmology and the lenses' nuisance do not change (the caller must not release them).

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#create_cosmo_nodes_lens (the calls).
        """
        key = (self._key(self.cosmology, self.lenses), int(w.n))
        cn_all = self._nodes_cache.get(("lens",) + key)
        if cn_all is None:
            cn_all = []
            for zl in range(self.lenses.nbin):
                lower, upper = self.lenses.limber_panels(zl)
                cn_all.append(self.cosmology.nodes_panels(lower, upper, w))
            self._nodes_cache = {k: v for k, v in self._nodes_cache.items() if k[0] != "lens" or k[1] == key[0]}
            self._nodes_cache[("lens",) + key] = cn_all
        return cn_all

    def _key(self, *families) -> tuple:
        """The versions of the families a probe reads (their products change only with them)."""
        return tuple(f.version for f in families)

    def _ss_work(self, cn: "object", lx: np.array, nell: int, NSIZE: int, table: np.array) -> None:
        """The shear Limber integrals at the multipoles lx, every pair, EE and BB:

            C_l^EE,ij = sum_p w_p (dchi/da)/f_K^2 l(l-1)(l+1)(l+2)/(l+1/2)^4 {W_k^i W_k^j - W_k^i W_s^j C_1^j
                - W_s^i C_1^i W_k^j + W_s^i C_1^i W_s^j C_1^j} P,

        at the nodes p of `cn`, with the windows and alignment amplitudes of the sources (`Shear.window_args`) and
        P(k, a) at k = (l + 1/2)/f_K (`Cosmology.limber_p`), the EE spectrum under NLA, whose BB is 0; the sum by the
        translation's kernel `_C_ss_tomo_limber_sum_nb`. NLA (or no alignments) only; TATT, halo-model alignments, and
        the plain loops run the translation's engine.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_ss_tomo_limber_work (its compiled path).
        """
        from pycosmolike._translated.cosmolike import basics
        from pycosmolike._translated.cosmolike import cosmo2D
        from pycosmolike._translated.cosmolike import IA
        CN_A, CN_FK, CN_HOVERH0, CN_GROWFAC = cosmo2D.CN_A, cosmo2D.CN_FK, cosmo2D.CN_HOVERH0, cosmo2D.CN_GROWFAC
        if (1 == cosmo2D.include_halo_IA or self.sources.IA_model == IA.IA_MODEL_TATT):
            _fallback("C_ss_tomo_limber_work", "the plain loops, TATT, or halo-model alignments")
            cosmo2D.C_ss_tomo_limber_work(cn, lx, nell, NSIZE, table)
            return
        args = self.sources.window_args(self.cosmology)
        nsrc = self.sources.nbin
        WC = basics.malloc3d(5, nsrc, cn.npts)
        KIA = basics.malloc3d(11, nell, cn.npts)
        basics.zero3d(KIA, 11, nell, cn.npts)
        if args is None or not kernels.limber._limber_source_weights_nb(cn.npts, cn.data[CN_A], cn.data[CN_FK],
                                                                        cn.data[CN_HOVERH0], cn.data[CN_GROWFAC], nsrc,
                                                                        WC, *args):
            _fallback("C_ss_tomo_limber_work", "a model outside the kernels' cover")
            cosmo2D.C_ss_tomo_limber_work(cn, lx, nell, NSIZE, table)  # Outside the twins' cover: the translation.
            return
        cn_one, npts_one = cosmo2D.cosmo_nodes_stack([cn], 1, cn.npts)
        self.cosmology.limber_p(cn_one, npts_one, 1, lx, nell, False, False, np.zeros(1), np.zeros(1), KIA[10][None])
        z1_of = self.layout.shear_pairs[:, 0].astype(np.int64)
        z2_of = self.layout.shear_pairs[:, 1].astype(np.int64)
        kernels.limber._C_ss_tomo_limber_sum_nb(nell, NSIZE, z1_of, z2_of, cn.npts, cn.data, lx, WC, KIA, table)

    def _lens_inputs(self, cn_all: list) -> tuple:
        """The lens nodes stacked, and the lens windows and bias at them through the twins: (npts_max, cn_stack,
        npts, WB [10][bins][npts_max], ok); ok False when the twins do not cover the models."""
        from pycosmolike._translated.cosmolike import basics
        from pycosmolike._translated.cosmolike import cosmo2D
        nlens = len(cn_all)
        npts_max = max(cn.npts for cn in cn_all)
        cn_stack, npts = cosmo2D.cosmo_nodes_stack(cn_all, nlens, npts_max)
        WB = basics.malloc3d(10, nlens, npts_max)
        basics.zero3d(WB, 10, nlens, npts_max)
        args = self.lenses.window_args(self.cosmology)
        ok = args is not None and kernels.limber._limber_lens_weights_nb(nlens, npts, cn_stack, WB, *args)
        return npts_max, cn_stack, npts, WB, ok

    def _gs_runs_translation(self) -> bool:
        """Whether galaxy-galaxy lensing's integrals run the translation's engines: the plain loops, or a model the
        twins do not cover (the HOD, halo-model alignments, RSD in galaxy-galaxy lensing, TATT, the one-loop bias)."""
        from pycosmolike._translated.cosmolike import cosmo2D
        from pycosmolike._translated.cosmolike import IA
        return (1 == cosmo2D.include_HOD_GX or 1 == cosmo2D.include_halo_IA
                or 1 == cosmo2D.include_RSD_GS or self.sources.IA_model == IA.IA_MODEL_TATT
                or 1 == cosmo2D.has_b2_galaxies())

    def _gg_runs_translation(self) -> bool:
        """Whether clustering's integrals run the translation's engines: the plain loops, the HOD, or the one-loop
        bias."""
        from pycosmolike._translated.cosmolike import cosmo2D
        return 1 == cosmo2D.include_HOD_GX or 1 == cosmo2D.has_b2_galaxies()

    def _pivots(self, unit: bool) -> tuple:
        """The pivot of each lens bin's linear term, a_piv = 1/(1 + its fiducial mean redshift) (1 with `unit`), and
        1/D(a_piv)^2: (apiv, invgf2), arrays over the lens bins."""
        zm = self.lenses.sample.zmean()
        n = self.lenses.nbin
        apiv, invgf2 = np.empty(n), np.empty(n)
        for i in range(n):
            apiv[i] = 1.0 if unit else 1.0/(1.0 + zm[i])
            gfp = self.cosmology.growfac(apiv[i])
            invgf2[i] = 1.0/(gfp*gfp)
        return apiv, invgf2

    def _gs_work(self, cn_all: list, lx: np.array, ep: np.array, ep2: np.array, nell: int, table: np.array,
                 table_lin: np.array = None) -> None:
        """Galaxy-galaxy lensing's Limber integrals at the multipoles lx, every pair kept: at each lens bin's nodes,
        the lens windows and bias (`GalaxyDensity.window_args`), the source windows and alignment amplitudes
        (`Shear.window_args`), and P(k, a) (`Cosmology.limber_p`), summed by the translation's kernel
        `_C_gs_tomo_limber_sum_nb`. Linear bias with NLA; the HOD, halo-model alignments, TATT, the one-loop bias,
        RSD in galaxy-galaxy lensing, and the plain loops run the translation's engine.

        With `table_lin`, also the linear term the non-Limber correction subtracts, (D/D(a_piv))^2 P_lin(k, a_piv)
        with b_1 and C_1 only, in the same pass (`_pivots`).

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_gs_tomo_limber_work (its compiled path, the full model and the linear
        term).
        """
        from pycosmolike._translated.cosmolike import structs
        from pycosmolike._translated.cosmolike import basics
        from pycosmolike._translated.cosmolike import cosmo2D
        CN_A, CN_FK, CN_HOVERH0, CN_GROWFAC = cosmo2D.CN_A, cosmo2D.CN_FK, cosmo2D.CN_HOVERH0, cosmo2D.CN_GROWFAC
        if self._gs_runs_translation():
            _fallback("C_gs_tomo_limber_work", "the plain loops or a model outside the kernels' cover")
            cosmo2D.C_gs_tomo_limber_work(cn_all, lx, ep, ep2, nell, table, table_lin)
            return
        nlens, nsrc = len(cn_all), self.sources.nbin
        npts_max, cn_stack, npts, WB, ok = self._lens_inputs(cn_all)
        WC = basics.malloc4d(5, nlens, nsrc, npts_max)
        basics.zero4d(WC, 5, nlens, nsrc, npts_max)
        src = self.sources.window_args(self.cosmology)
        ok = ok and src is not None
        for zl in range(nlens if ok else 0):
            ok = ok and kernels.limber._limber_source_weights_nb(npts[zl], cn_stack[zl, CN_A], cn_stack[zl, CN_FK],
                                                                 cn_stack[zl, CN_HOVERH0], cn_stack[zl, CN_GROWFAC],
                                                                 nsrc, WC[:, zl], *src)
        if not ok:  # Outside the twins' cover: the translation's engine.
            _fallback("C_gs_tomo_limber_work", "a model outside the kernels' cover")
            cosmo2D.C_gs_tomo_limber_work(cn_all, lx, ep, ep2, nell, table, table_lin)
            return
        KIA = basics.malloc4d(10, nlens, nell, npts_max)
        basics.zero4d(KIA, 10, nlens, nell, npts_max)
        unused = np.empty(structs.MAX_SIZE_ARRAYS)  # The pivot's arguments, not read without it.
        self.cosmology.limber_p(cn_stack, npts, nlens, lx, nell, False, False, unused, unused, KIA[0])
        lin = table_lin is not None
        if lin:
            apiv, invgf2 = self._pivots(cosmo2D.COSMO2D_FKEM_PIVOT_Z0)
            self.cosmology.limber_p(cn_stack, npts, nlens, lx, nell, True, True, apiv, invgf2, KIA[9])
        pairs = self.layout.ggl_pairs
        kernels.limber._C_gs_tomo_limber_sum_nb(len(pairs), nell, pairs[:, 0].astype(np.int64),
                                                pairs[:, 1].astype(np.int64), npts, cn_stack, lx, ep, ep2, WB, WC, KIA,
                                                table, table_lin if lin else np.empty((0, 0)), True, lin)

    def _gg_ells(self, lx: np.array, nell: int, NSIZE: int, table: np.array, table_lin: np.array = None) -> None:
        """Clustering's Limber integrals at the multipoles lx, every lens bin (auto spectra), with RSD:

            C_l^gg,ii = sum_p w_p (dchi/da)/f_K^2 [(b_1 W_g + W_RSD) + l(l+1)/(l+1/2)^2 b_mag W_mag]^2 P,

        at each lens bin's nodes, with the windows and bias (`GalaxyDensity.window_args`), W_RSD at the shells
        chi_0 = (l + 1/2)/k and chi_1 = (l + 3/2)/k (the translation's kernel `_C_gg_tomo_limber_rsd_nb`, with the
        cosmology's a(chi), chi(a), and f arguments), and P(k, a) (`Cosmology.limber_p`), summed by the translation's
        kernel `_C_gg_tomo_limber_sum_nb`. Linear bias; the HOD, the one-loop bias, and the plain loops run the
        translation's engine.

        With `table_lin`, also the linear term the non-Limber correction subtracts, (D/D(a_piv))^2 P_lin(k, a_piv)
        with b_1 only (under "dc1", P_lin(k, a) unpivoted), in the same pass.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_gg_tomo_limber_nointerp_ells,
        cosmolike/cosmo2D.c#C_gg_tomo_limber_nl_lin_nointerp_ells, cosmolike/cosmo2D.c#C_gg_tomo_limber_work (its
        compiled path, the full model and the linear term).
        """
        from pycosmolike._translated.cosmolike import structs
        from pycosmolike._translated.cosmolike import basics
        from pycosmolike._translated.cosmolike import cosmo2D
        gg = self._gg
        nbin = len(self.layout.clustering_pairs)
        if NSIZE != nbin or nell <= 0:
            raise ValueError(f"TwoPoint._gg_ells: {NSIZE} spectra for {nbin} lens bins, {nell} multipoles")
        for zl in range(nbin):
            amin, amax, _ = self.lenses.limber_range(zl)
            if not (0 < amin < 1 and 0 < amax < 1 and amin < amax):
                raise ValueError(f"TwoPoint._gg_ells: lens bin {zl}'s range a = [{amin}, {amax}]")
        cn_all = self._lens_nodes(gg.w)
        ep = basics.malloc1d(nell)
        for i in range(nell):
            ep[i] = lx[i]*(lx[i] + 1.)/((lx[i] + 0.5)*(lx[i] + 0.5))
        runs_translation = self._gg_runs_translation()
        lin = table_lin is not None
        if not runs_translation:
            rsd = 1 if 1 == cosmo2D.include_RSD_GG else 0
            chi_a_min = self.cosmology.chi(structs.limits.a_min) if rsd else 0.0
            npts_max, cn_stack, npts, WB, ok = self._lens_inputs(cn_all)
            nz_args = self.lenses.nz_args() if ok else None
            if nz_args is not None:
                KG = basics.malloc4d(4 if lin else 3, nbin, nell, npts_max)
                unused = np.empty(structs.MAX_SIZE_ARRAYS)
                self.cosmology.limber_p(cn_stack, npts, nbin, lx, nell, False, False, unused, unused, KG[0])
                if lin:
                    dc1 = self.cfg.is_dc1()
                    apiv, invgf2 = self._pivots(cosmo2D.COSMO2D_FKEM_PIVOT_Z0 or dc1)
                    self.cosmology.limber_p(cn_stack, npts, nbin, lx, nell, True, not dc1, apiv, invgf2, KG[3])
                ok = kernels.limber._C_gg_tomo_limber_rsd_nb(nbin, nell, npts, cn_stack, lx, rsd, chi_a_min, KG[1],
                                                             KG[2], self.lenses.nbin,
                                                             self.cosmology.a_chi_args(), nz_args,
                                                             self.cosmology.chi_args(), self.cosmology.f_growth_args())
                if ok:
                    kernels.limber._C_gg_tomo_limber_sum_nb(nbin, nell, npts, cn_stack, ep, WB, KG, table,
                                                            table_lin if lin else np.empty((0, 0)), True, lin)
            runs_translation = not ok or nz_args is None
        if runs_translation:
            _fallback("C_gg_tomo_limber_work", "the plain loops, the HOD, the one-loop bias, or another model")
            cosmo2D.C_gg_tomo_limber_work(cn_all, lx, ep, nell, table, table_lin)

    def _batch_ss(self, lmin: int, lmax: int, NSIZE: int, Cl: np.array) -> None:
        """C_l^EE and C_l^BB of every shear pair at the integers lmin..lmax-1, by the shear engine at the table's
        nodes, written at Cl[0/1][pair][l].

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_ss_tomo_limber_nointerp_batch,
        cosmolike/cosmo2D.c#C_ss_tomo_limber_nointerp_ells.
        """
        from pycosmolike._translated.cosmolike import basics
        nell = lmax - lmin
        if nell <= 0:
            raise ValueError(f"TwoPoint._batch_ss: lmax = {lmax} <= lmin = {lmin}")
        lx = basics.malloc1d(nell)
        for i in range(nell):
            lx[i] = float(lmin + i)
        cn = self._source_nodes(self._ss.w)
        tmp = basics.malloc3d(2, NSIZE, nell)
        basics.zero3d(tmp, 2, NSIZE, nell)
        self._ss_work(cn, lx, nell, NSIZE, tmp)
        Cl[0][:NSIZE, lmin:lmax] = tmp[0]
        Cl[1][:NSIZE, lmin:lmax] = tmp[1]

    def _batch_gs(self, lmin: int, lmax: int, NSIZE: int, Cl: np.array) -> None:
        """C_l^gs of every pair kept at the integers lmin..lmax-1, by the galaxy-galaxy lensing engine at the
        table's nodes, written at Cl[pair][l].

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_gs_tomo_limber_nointerp_batch (and the full model of
        #C_gs_tomo_limber_nl_lin_nointerp_ells).
        """
        from pycosmolike._translated.cosmolike import basics
        nell = lmax - lmin
        if nell <= 0:
            raise ValueError(f"TwoPoint._batch_gs: lmax = {lmax} <= lmin = {lmin}")
        lx = basics.malloc1d(nell)
        for i in range(nell):
            lx[i] = float(lmin + i)
        cn_all = self._lens_nodes(self._gs.w)
        tmp = basics.malloc2d(NSIZE, nell)
        basics.zero2d(tmp, NSIZE, nell)
        ep, ep2 = self._ell_prefactors(lx)
        self._gs_work(cn_all, lx, ep, ep2, nell, tmp)
        Cl[:NSIZE, lmin:lmax] = tmp

    def _batch_gg(self, lmin: int, lmax: int, NSIZE: int, Cl: np.array) -> None:
        """C_l^gg of every lens bin at the integers lmin..lmax-1, written at Cl[bin][l].

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_gg_tomo_limber_nointerp_batch.
        """
        from pycosmolike._translated.cosmolike import basics
        nell = lmax - lmin
        if nell <= 0:
            raise ValueError(f"TwoPoint._batch_gg: lmax = {lmax} <= lmin = {lmin}")
        lx = basics.malloc1d(nell)
        for i in range(nell):
            lx[i] = float(lmin + i)
        tmp = basics.malloc2d(NSIZE, nell)
        self._gg_ells(lx, nell, NSIZE, tmp)
        Cl[:NSIZE, lmin:lmax] = tmp

    def limber_gs(self) -> LimberTable:
        """Galaxy-galaxy lensing's Limber table, C_l^gs of every pair kept (`tab` [npairs][nell]), recomputed when the
        cosmology, the shear's nuisance, or the lenses' changed.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_gs_tomo_limber (the physics tier; the integrals by `_gs_work`, at each
        lens bin's nodes, `_lens_nodes`).
        """
        from pycosmolike._translated.cosmolike import basics
        gs = self._gs
        key = self._key(self.cosmology, self.sources, self.lenses)
        if self._gs_key == key:
            return gs
        NSIZE, nell = len(self.layout.ggl_pairs), gs.nell
        table = basics.malloc2d(NSIZE, nell)
        basics.zero2d(table, NSIZE, nell)
        cn_all = self._lens_nodes(gs.w)
        if gs.ncoarse > 0:
            tabc = basics.malloc2d(NSIZE, gs.ncoarse)
            basics.zero2d(tabc, NSIZE, gs.ncoarse)
            self._gs_work(cn_all, gs.lxc, gs.epc, gs.ep2c, gs.ncoarse, tabc)
            self._coarse_to_dense(gs, NSIZE, tabc, table)
        else:
            self._gs_work(cn_all, gs.lx, gs.ep, gs.ep2, nell, table)
        gs.tab = table
        self._gs_key = key
        return gs

    def limber_gg(self) -> LimberTable:
        """Clustering's Limber table, C_l^gg of every lens bin (`tab` [nbin][nell]), recomputed when the cosmology or
        the lenses changed.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_gg_tomo_limber (the physics tier; the integrals by `_gg_ells`).
        """
        from pycosmolike._translated.cosmolike import basics
        gg = self._gg
        key = self._key(self.cosmology, self.lenses)
        if self._gg_key == key:
            return gg
        NSIZE = len(self.layout.clustering_pairs)
        table = basics.malloc2d(NSIZE, gg.nell)
        self._gg_ells(gg.lx, gg.nell, NSIZE, table)
        gg.tab = table
        self._gg_key = key
        return gg

    def _nonlimber_tolerance(self, default: float) -> float:
        given = self.cfg.accuracy.nonlimber_tolerance
        return default if given is None else float(given)

    def _nonlimber_gs(self, Cl: np.array, tol: float) -> None:
        """C_l^gs of every pair at l < LMAX_NOLIMBER: the non-Limber engine in blocks of 16 multipoles, each pair
        frozen once it agrees with Limber to `tol`, then the Limber table from the freeze point on.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_gs_tomo (the engine by `_gs_core`).
        """
        from pycosmolike._translated.cosmolike import basics
        from pycosmolike._translated.cosmolike import cosmo2D
        LNL, LT = self.LMAX_NOLIMBER, self.LMIN_TAB
        NSIZE = len(self.layout.ggl_pairs)
        lnell = basics.malloc1d(LNL)
        for l in range(LNL):
            lnell[l] = math.log(float(l)) if (l > 0) else 0.0
        runs, nruns = self._runs(LNL)
        LMAX = np.empty(NSIZE, dtype=np.int32)
        CLnl = self._gs_core(Cl, LMAX, tol, runs, nruns)
        gs = self.limber_gs()
        for nz in range(NSIZE):
            lo = int(LMAX[nz]) if (LMAX[nz] > LT) else LT
            k = int(LMAX[nz])
            while k < lo and k < LNL:
                Cl[nz, k] = CLnl[nz, k]
                k += 1
            if lo < LNL:
                cosmo2D.limber_fill_interp(1, [gs.tab[nz]], [Cl[nz]], lo, LNL, lnell, gs.lim[0], 1.0/gs.lim[2],
                                           gs.nell)

    def _nonlimber_gg(self, Cl: np.array, tol: float) -> None:
        """C_l^gg of every lens bin at l < LMAX_NOLIMBER: the non-Limber engine in blocks of 16 multipoles, each bin
        frozen once it agrees with Limber to `tol`, then Limber (the table above LMIN_TAB) from the freeze point on.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_cl_tomo (the engine by `_gg_core`).
        """
        from pycosmolike._translated.cosmolike import basics
        LNL, LT = self.LMAX_NOLIMBER, self.LMIN_TAB
        nbins = len(self.layout.clustering_pairs)
        runs, nruns = self._runs(LNL)
        LMAX = np.empty(nbins, dtype=np.int32)
        CLnl = self._gg_core(Cl, LMAX, tol, runs, nruns)
        gg = self.limber_gg()
        for i in range(nbins):
            for k in range(int(LMAX[i]), LNL):
                Cl[i, k] = (basics.interpol1d(gg.tab[i], gg.nell, gg.lim[0], gg.lim[1], gg.lim[2], math.log(float(k)))
                            if (k > LT) else CLnl[i, k])

    NONLIMBER_BLOCK = 16  # The non-Limber engines' multipoles per block.
    NONLIMBER_Z_RANGE = (0.002, 4.0)  # The FFTLog chi grid spans these redshifts.

    def _work(self, probe: str, nchi: int, rows: int, npairs: int, LNL: int) -> FFTLogWork:
        """The work arrays of a non-Limber engine ("gs" or "gg"), rebuilt when their shape changes."""
        shape = (nchi, rows, npairs, LNL, probe == "gg")
        w = self._fftlog.get(probe)
        if w is None or w.shape != shape:
            w = self._fftlog[probe] = FFTLogWork(*shape)
        return w

    def _chi_grid(self, nchi: int) -> tuple:
        """The FFTLog chi grid's ends in Mpc and its log step: (real_coverH0, chi_min, dlnchi), with c/H0 in Mpc."""
        real_coverH0 = self.cosmology.COVER_H0/self.cosmology.h0
        chi_min = self.cosmology.chi(1./(1.0 + self.NONLIMBER_Z_RANGE[0]))*real_coverH0  # Mpc
        chi_max = self.cosmology.chi(1./(1.0 + self.NONLIMBER_Z_RANGE[1]))*real_coverH0  # Mpc
        return real_coverH0, chi_min, math.log(chi_max/chi_min) / (float(nchi) - 1.0)

    def _lens_ranges(self) -> tuple:
        """The lens bins' Limber ranges in z: (zlo, zhi), from the panels of `GalaxyDensity.limber_panels`."""
        n = self.lenses.nbin
        zlo, zhi = np.empty(n), np.empty(n)
        for i in range(n):
            lower, upper = self.lenses.limber_panels(i)
            zlo[i] = 1./upper[-1] - 1.
            zhi[i] = 1./lower[0] - 1.
        return zlo, zhi

    @staticmethod
    def _check_runs(runs: np.array, nruns: int, LNL: int, block: int) -> None:
        for r in range(nruns):
            if (runs[2*r] < 0 or runs[2*r+1] > LNL or runs[2*r+1] <= runs[2*r] or runs[2*r+1] - runs[2*r] > block
                    or (r > 0 and runs[2*r] < runs[2*r-1])):
                raise ValueError(f"TwoPoint: bad multipole run {r}: [{runs[2*r]}, {runs[2*r+1]})")

    def _gs_core(self, Cl: np.array, LMAX: np.array, tol: float, runs: np.array, nruns: int) -> np.array:
        """Galaxy-galaxy lensing's non-Limber C_l of every pair on runs of integer multipoles (each at most
        NONLIMBER_BLOCK long, ascending):

            C_l^gs = (2/pi) sqrt((l-1)l(l+1)(l+2)) dlnk sum_q F_lens F_src k^3 P_lin(k, a_piv)/D(a_piv)^2 / y^2
                     + C_l^Limber(P_delta) - C_l^Limber(lin),

        the radial kernels' FFTLog transforms (the translation's `cfftlog_ells_p1`, `p2`) with the lens and source
        windows through the tracers' arguments and the cosmology at the chi grid through its own, the two Limber terms
        by `_gs_work` at the lens nodes; each pair frozen at the end of the run where |C_l/C_l^Limber - 1| < tol
        (LMAX[pair], its freeze point). Writes Cl at the multipoles a pair reached; returns the Limber C_l(P_delta),
        CLnl [pair][l] at the runs' multipoles. Models outside the twins' cover run the translation's engine.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_gs_tomo_core.
        """
        from pycosmolike._translated.cosmolike import basics
        from pycosmolike._translated.cosmolike import cosmo2D
        lw = sw = None
        if not self._gs_runs_translation():
            lw, sw = self.lenses.window_args(self.cosmology), self.sources.window_args(self.cosmology)
        if lw is None or sw is None:
            _fallback("C_gs_tomo_core", "the plain loops or a model outside the kernels' cover")
            return cosmo2D.C_gs_tomo_core(Cl, LMAX, tol, runs, nruns)
        nlens, nsrc = self.lenses.nbin, self.sources.nbin
        SIZE1, SIZE2 = nlens + nsrc, 3
        pairs = self.layout.ggl_pairs
        NSIZE, nchi, LNL, BLOCK = len(pairs), self.nl_nchi, self.LMAX_NOLIMBER, self.NONLIMBER_BLOCK
        if NSIZE <= 0:
            raise ValueError("TwoPoint._gs_core: no lens-source pairs")
        wk = self._work("gs", nchi, SIZE1, NSIZE, LNL)
        x, fx, y, Fy, CLnl, CLlin, lx = wk.x, wk.fx, wk.y, wk.Fy, wk.CLnl, wk.CLlin, wk.lx
        real_coverH0, chi_min, dlnchi = self._chi_grid(nchi)
        dlnk = dlnchi

        # The Limber terms at the runs' multipoles, full model and linear, in one pass at the lens nodes.
        nlx = 0
        for r in range(nruns):
            for l in range(int(runs[2*r]), int(runs[2*r+1])):
                lx[nlx] = float(l)
                nlx += 1
        ells = np.array(lx[:nlx])
        tnl, tlin = basics.malloc2d(NSIZE, nlx), basics.malloc2d(NSIZE, nlx)
        basics.zero2d(tnl, NSIZE, nlx)
        basics.zero2d(tlin, NSIZE, nlx)
        ep, ep2 = self._ell_prefactors(ells)
        self._gs_work(self._lens_nodes(self._gs.w), ells, ep, ep2, nlx, tnl, tlin)
        for nz in range(NSIZE):
            for m in range(nlx):
                l = int(ells[m])
                CLnl[nz, l] = tnl[nz, m]
                CLlin[nz, l] = tlin[nz, m]

        # The radial kernels on the chi grid: lens rows (density, RSD, magnification), then source rows (slot 2).
        zlo, zhi = self._lens_ranges()
        c = self.cosmology
        ok = kernels.nonlimber._nonlimber_radial_rows_nb(nchi, nlens, nsrc, chi_min, dlnchi, real_coverH0, zlo, zhi,
                                                         int(1 == cosmo2D.include_RSD_GS), x, fx, float(lw[0]),
                                                         c.a_chi_args(), c.chi_args(), c.f_growth_args(), lw[1], lw[2],
                                                         lw[3], sw[1], sw[2], sw[3], True)
        if not ok:  # A scale factor out of range: the translation's engine reports it.
            _fallback("C_gs_tomo_core", "a scale factor out of the tables' range")
            return cosmo2D.C_gs_tomo_core(Cl, LMAX, tol, runs, nruns)

        N, Nmax = wk.sizes(SIZE2, nchi)
        bmag_of = self.lenses.bmag_at_zero()
        bmag_zero = 1
        for i in range(nlens):
            if bmag_of[i] != 0:
                bmag_zero = 0
        active = basics.malloc2d_int(SIZE1, SIZE2)  # The slots holding nonzero kernels.
        for i in range(nlens):
            active[i, 0] = 1
            active[i, 1] = 1 if (1 == cosmo2D.include_RSD_GS) else 0
            active[i, 2] = 1 if (0 == bmag_zero) else 0
        for js in range(nsrc):
            active[nlens + js, 0] = active[nlens + js, 1] = 0
            active[nlens + js, 2] = 1
        toutfwd = basics.malloc2d_fftwc(SIZE1*SIZE2, Nmax//2+1).view(np.complex128)[:, :, 0]
        eta_m = basics.malloc2d(SIZE2, Nmax//2+1)
        kernels.fftlog.forward(x, fx, nchi, wk.cfg, toutfwd, eta_m, N, Nmax, active, SIZE1, SIZE2)

        self._check_runs(runs, nruns, LNL, BLOCK)
        PK = basics.malloc3d(nlens, BLOCK, nchi)
        apivL, invgf2L = self._pivots(cosmo2D.COSMO2D_FKEM_PIVOT_Z0)
        IY2 = basics.malloc2d(BLOCK, nchi)
        converged = np.zeros(NSIZE, dtype=np.int32)
        row_done = np.empty(SIZE1, dtype=np.int32)
        LMAX[:NSIZE] = LNL
        zl_of, zs_of = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
        plin_args = c.p_lin_args()
        r, all_done = 0, False
        while r < nruns and not all_done:
            ks, ke = int(runs[2*r]), int(runs[2*r+1])
            row_done[:] = 1  # The rows every pair of which converged are not transformed.
            for nz in range(NSIZE):
                if not converged[nz]:
                    row_done[zl_of[nz]] = 0
                    row_done[nlens + zs_of[nz]] = 0
            self._fftlog_inverse(x, nchi, wk.cfg, LNL, y, Fy, toutfwd, eta_m, N, Nmax, ks, ke, row_done, active,
                                 SIZE1, SIZE2)
            kernels.nonlimber._C_gs_tomo_core_pk_nb(nlens, ks, ke, nchi, y[0], real_coverH0, apivL, invgf2L, PK, IY2,
                                                    plin_args)
            kernels.nonlimber._C_gs_tomo_core_sum_nb(NSIZE, ks, ke, nchi, nlens, zl_of, zs_of, bmag_of, converged, Fy,
                                                     PK, IY2, dlnk, CLnl, CLlin, Cl)
            for nz in range(NSIZE):  # The convergence at the run's last multipole.
                if converged[nz]: continue
                L = ke - 1
                denom = CLnl[nz, L]
                if abs(denom) > 1e-300:
                    dev = Cl[nz, L] / denom - 1.0
                    if math.isfinite(dev) and abs(dev) < tol:
                        converged[nz] = 1
                        LMAX[nz] = ke
            all_done = bool(np.all(converged[:NSIZE]))
            r += 1
        return CLnl

    def _gg_core(self, Cl: np.array, LMAX: np.array, tol: float, runs: np.array, nruns: int) -> np.array:
        """Clustering's non-Limber C_l of every lens bin on runs of integer multipoles:

            C_l^gg = (2/pi) dlnk sum_q [F_d + F_RSD + b_mag l(l+1) F_mag/y^2]^2 k^3 P_lin(k, a_piv)/D(a_piv)^2
                     + C_l^Limber(P_delta) - C_l^Limber(lin),

        as `_gs_core` (the pivot a = 1 under "dc1"; the magnification slot only where some b_mag differs from 0).

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_cl_tomo_core.
        """
        from pycosmolike._translated.cosmolike import basics
        from pycosmolike._translated.cosmolike import cosmo2D
        lw = None
        if not self._gg_runs_translation():
            lw = self.lenses.window_args(self.cosmology)
        nz_range = self.cfg.accuracy.nonlimber_magnification == "nz_range"
        if lw is None and nz_range:
            raise ValueError("accuracy.nonlimber_magnification 'nz_range' needs the kernels' own path")
        if lw is None:
            _fallback("C_cl_tomo_core", "the plain loops or a model outside the kernels' cover")
            return cosmo2D.C_cl_tomo_core(Cl, LMAX, tol, runs, nruns)
        nbins = self.lenses.nbin
        nchi, LNL, BLOCK = self.nl_nchi, self.LMAX_NOLIMBER, self.NONLIMBER_BLOCK
        wk = self._work("gg", nchi, nbins, nbins, LNL)
        x, fx, y, Fy, vres, CLnl, CLlin, lx = wk.x, wk.fx, wk.y, wk.Fy, wk.vres, wk.CLnl, wk.CLlin, wk.lx
        real_coverH0, chi_min, dlnchi = self._chi_grid(nchi)
        dlnk = dlnchi

        nlx = 0
        for r in range(nruns):
            for l in range(int(runs[2*r]), int(runs[2*r+1])):
                lx[nlx] = float(l)
                nlx += 1
        ells = np.array(lx[:nlx])
        tnl, tlin = basics.malloc2d(nbins, nlx), basics.malloc2d(nbins, nlx)
        self._gg_ells(ells, nlx, nbins, tnl, tlin)
        for i in range(nbins):
            for m in range(nlx):
                l = int(ells[m])
                CLnl[i, l] = tnl[i, m]
                CLlin[i, l] = tlin[i, m]

        zlo, zhi = self._lens_ranges()
        if nz_range:  # The kernel rows end at the n(z) table's support, as in the core before ad317e3.
            zlo, zhi = (np.array(edge[:nbins], dtype=float) for edge in (self.lenses.sample.zmin,
                                                                         self.lenses.sample.zmax))
        rsd = 1 if (1 == cosmo2D.include_RSD_GG and 0 == cosmo2D.include_HOD_GX) else 0
        c = self.cosmology
        nzs = (lw[1][0], lw[1][1], lw[1][2], lw[1][3], lw[1][4])  # Placeholders of the source rows' types, unused.
        ia = (0, np.zeros((1, 1)), 1.0, 0.0, 0.0)
        ok = kernels.nonlimber._nonlimber_radial_rows_nb(nchi, nbins, 0, chi_min, dlnchi, real_coverH0, zlo, zhi, rsd,
                                                         x, fx, float(lw[0]), c.a_chi_args(), c.chi_args(),
                                                         c.f_growth_args(), lw[1], lw[2], lw[3], nzs, lw[2], ia, False)
        if not ok:
            _fallback("C_cl_tomo_core", "a scale factor out of the tables' range")
            return cosmo2D.C_cl_tomo_core(Cl, LMAX, tol, runs, nruns)

        bmag_of = self.lenses.bmag_at_zero()
        bmag_zero = 1
        for i in range(nbins):
            if abs(bmag_of[i]) > 1.e-12:
                bmag_zero = 0
        SIZE2 = 3 if (bmag_zero == 0) else 2
        N, Nmax = wk.sizes(SIZE2, nchi)
        toutfwd = basics.malloc2d_fftwc(nbins*SIZE2, Nmax//2+1).view(np.complex128)[:, :, 0]
        eta_m = basics.malloc2d(SIZE2, Nmax//2+1)
        apiv, invgf2piv = self._pivots(cosmo2D.COSMO2D_FKEM_PIVOT_Z0 or self.cfg.is_dc1())
        kernels.fftlog.forward(x, fx, nchi, wk.cfg, toutfwd, eta_m, N, Nmax, None, nbins, SIZE2)

        self._check_runs(runs, nruns, LNL, BLOCK)
        converged = np.zeros(nbins, dtype=np.int32)
        LMAX[:nbins] = LNL
        plin_args = c.p_lin_args()
        r, all_done = 0, False
        while r < nruns and not all_done:
            ks, ke = int(runs[2*r]), int(runs[2*r+1])
            self._fftlog_inverse(x, nchi, wk.cfg, LNL, y, Fy, toutfwd, eta_m, N, Nmax, ks, ke, converged, None,
                                 nbins, SIZE2)
            if 0 != bmag_zero:  # No magnification slot: its transforms are zero.
                for i in range(nbins):
                    kk = ke if (ke < LMAX[i]) else int(LMAX[i])
                    for k in range(ks, kk):
                        Fy[i, 2, k, :nchi] = 0.0
            for i in range(nbins):
                if converged[i] or ks >= LMAX[i]: continue
                kk = ke if (ke < LMAX[i]) else int(LMAX[i])
                kernels.nonlimber._C_cl_tomo_core_rows_nb(i, ks, kk, nchi, y, Fy, real_coverH0, bmag_of[i], apiv[i],
                                                          invgf2piv[i], plin_args, vres, dlnk, CLnl, CLlin, Cl)
                L = kk - 1
                denom = CLnl[i, L]
                if abs(denom) > 1e-300:
                    dev = Cl[i, L] / denom - 1.0
                    if math.isfinite(dev) and abs(dev) < tol:
                        converged[i] = 1
                        LMAX[i] = kk
            all_done = bool(np.all(converged[:nbins]))
            r += 1
        return CLnl

    @staticmethod
    def _fftlog_inverse(*args) -> None:
        """FFTLog's phase 2 by `kernels.fftlog.inverse`, or by the translation's `cfftlog_ells_p2` where an argument of
        the Gamma function is not finite (its plain loop gives cmath's special values)."""
        from pycosmolike._translated.cosmolike import cosmo2D
        if not kernels.fftlog.inverse(*args):
            _fallback("cfftlog_ells_p2", "a Gamma function argument that is not finite")
            cosmo2D.cfftlog_ells_p2(*args)

    def _ells_runs(self, ell: np.array, lmin: float) -> tuple:
        """The runs of integer multipoles next to the band centers ell (floor and floor + 1, for lmin <= ell <
        LMAX_NOLIMBER - 1), each at most NONLIMBER_BLOCK long: (runs, nruns)."""
        LNL, B = self.LMAX_NOLIMBER, self.NONLIMBER_BLOCK
        need = np.zeros(LNL, dtype=np.int32)
        for i in range(ell.size):
            if ell[i] >= lmin and ell[i] < LNL - 1.0:
                l0 = int(math.floor(ell[i]))
                need[l0] = need[l0 + 1] = 1
        runs = np.empty(2*LNL, dtype=np.int32)
        nruns = 0
        for l in range(LNL):
            if not need[l]: continue
            if nruns > 0 and runs[2*nruns-1] == l and runs[2*nruns-1] - runs[2*nruns-2] < B:
                runs[2*nruns-1] = l + 1  # Extends the open run.
            else:
                runs[2*nruns] = l
                runs[2*nruns+1] = l + 1
                nruns += 1
        return runs, nruns

    def _add_nonlimber(self, core, ell: np.array, lmin: float, NSIZE: int, out: np.array) -> None:
        """Add the non-Limber correction at the band centers ell to the Limber values in out: C_l - C_l^Limber of the
        engine `core` at floor(l) and floor(l) + 1, interpolated linearly in l (0 past a pair's freeze point)."""
        from pycosmolike._translated.cosmolike import basics
        runs, nruns = self._ells_runs(ell, lmin)
        if 0 == nruns:
            return
        LNL = self.LMAX_NOLIMBER
        Cnl = basics.malloc2d(NSIZE, LNL)
        LMAX = np.empty(NSIZE, dtype=np.int32)
        CLnl = core(Cnl, LMAX, 0.0, runs, nruns)
        for nz in range(NSIZE):
            for i in range(ell.size):
                if ell[i] >= lmin and ell[i] < LNL - 1.0:
                    l0 = int(math.floor(ell[i]))
                    t = ell[i] - l0
                    d0 = (Cnl[nz, l0] - CLnl[nz, l0]) if (l0 < LMAX[nz]) else 0.0
                    d1 = (Cnl[nz, l0 + 1] - CLnl[nz, l0 + 1]) if (l0 + 1 < LMAX[nz]) else 0.0
                    out[nz, i] += (1.0 - t)*d0 + t*d1

    def _runs(self, LNL: int) -> tuple:
        """The blocks of the non-Limber engines: [start, end) pairs of NONLIMBER_BLOCK multipoles up to LNL."""
        B = self.NONLIMBER_BLOCK
        nruns = int((LNL + B - 1)/B)
        runs = np.empty(2*nruns, dtype=np.int32)
        for r in range(nruns):
            runs[2*r] = r*B
            runs[2*r+1] = (r + 1)*B if ((r + 1)*B < LNL) else LNL
        return runs, nruns

    def xi_pm(self) -> tuple:
        """xi_+ and xi_- of every shear pair (Z1, Z2 order) in every angular bin.

        Returns
        -------
        tuple of two np.array, shape: `(npairs, ntheta)`, dtype: ``float``
            Read-only: the cached arrays themselves.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#xi_pm_tomo (its physics tier: C_l^EE and C_l^BB at every l < lmax, below
        `LMIN_TAB` by quadrature and above it from the Limber table, then the sums against G_l^pm).
        """
        from pycosmolike.support import accel
        from pycosmolike._translated.cosmolike import cosmo2D
        key = self._key(self.cosmology, self.sources)
        if self._xi is not None and self._xi[0] == key:
            return self._xi[1]
        layout, L, LT = self.layout, self.lmax, self.LMIN_TAB
        NSIZE, nt = len(layout.shear_pairs), layout.ntheta
        if NSIZE <= 0:
            raise ValueError("TwoPoint.xi_pm: no shear pairs")
        Cl = self._work_array("xi", 2, NSIZE, L)
        for i in range(NSIZE):
            for l in range(self.LMIN):
                Cl[0][i][l] = Cl[1][i][l] = 0.0
        ss = self.limber_ss()  # The table built here, single-threaded.
        self._batch_ss(self.LMIN, LT, NSIZE, Cl)
        # C_l^BB is zero (no B-modes, as under NLA) exactly when its table and its part below LMIN_TAB are: The fill
        # interpolates the table linearly, so it would write zeros, and its fill and sums are skipped.
        with_bb = bool(accel.rows_2d(ss.tab[1], NSIZE, ss.nell).any() or accel.rows_2d(Cl[1], NSIZE, LT).any())
        if isinstance(Cl, np.ndarray):
            for c in range(2 if with_bb else 1):
                kernels.limber._limber_fill_interp_rows_nb(NSIZE, accel.rows_2d(ss.tab[c], NSIZE, ss.nell), Cl[c], LT,
                                                           L, self.lnell, ss.lim[0], 1.0/ss.lim[2], ss.nell)
        else:
            for nz in range(NSIZE):
                cosmo2D.limber_fill_interp(2, [ss.tab[0][nz], ss.tab[1][nz]], [Cl[0][nz], Cl[1][nz]], LT, L,
                                           self.lnell, ss.lim[0], 1.0/ss.lim[2], ss.nell)
        # The sums over l as products of matrices against [G_l^+; G_l^-] (BLAS): xi_+ = EE G^+ + BB G^+ and
        # xi_- = EE G^- - BB G^-, in place of the C's (EE + BB) G^+ and (EE - BB) G^-, each sum in BLAS's order.
        # Within the tolerance (docs/speed.md, Dec 17, 2026).
        G = self._G_stacked[:, self.LMIN:L]
        ee = accel.rows_2d(Cl[0], NSIZE, L)[:, self.LMIN:] @ G.T
        if with_bb:
            bb = accel.rows_2d(Cl[1], NSIZE, L)[:, self.LMIN:] @ G.T
            result = (ee[:, :nt] + bb[:, :nt], ee[:, nt:] - bb[:, nt:])
        else:
            result = (np.ascontiguousarray(ee[:, :nt]), np.ascontiguousarray(ee[:, nt:]))
        _read_only(result)  # Cached and returned as it is: a caller cannot change later vectors.
        self._xi = (key, result)
        return result

    def gamma_t(self) -> np.array:
        """gamma_t of every lens-source pair kept (ZL, ZS order) in every angular bin.

        Returns
        -------
        np.array, shape: `(npairs, ntheta)`, dtype: ``float``
            Read-only: the cached arrays themselves.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#w_gammat_tomo (its physics tier: C_l^gs at every l < lmax, Limber, or the
        non-Limber C_gs_tomo below `LMAX_NOLIMBER` with its early switch to Limber at `GS_NONLIMBER_TOLERANCE`;
        then the sums against P_l^gs).
        """
        from pycosmolike.support import accel
        from pycosmolike._translated.cosmolike import basics
        from pycosmolike._translated.cosmolike import cosmo2D
        key = self._key(self.cosmology, self.sources, self.lenses) + (self.adopt_limber_gs,)
        if self._gt is not None and self._gt[0] == key:
            return self._gt[1]
        layout, L, LT = self.layout, self.lmax, self.LMIN_TAB
        NSIZE, nt = len(layout.ggl_pairs), layout.ntheta
        if NSIZE <= 0:
            raise ValueError("TwoPoint.gamma_t: no lens-source pairs")
        Cl = self._work_array("gt", NSIZE, L)
        for i in range(NSIZE):
            for l in range(self.LMIN):
                Cl[i][l] = 0.0
        gs = self.limber_gs()  # The table built here, single-threaded.
        if 1 == self.adopt_limber_gs:
            self._batch_gs(self.LMIN, LT, NSIZE, Cl)
            first = LT
        else:
            self._nonlimber_gs(Cl, self._nonlimber_tolerance(self.GS_NONLIMBER_TOLERANCE))
            first = self.LMAX_NOLIMBER
        if isinstance(Cl, np.ndarray):
            kernels.limber._limber_fill_interp_rows_nb(NSIZE, accel.rows_2d(gs.tab, NSIZE, gs.nell), Cl, first, L,
                                                       self.lnell, gs.lim[0], 1.0/gs.lim[2], gs.nell)
        else:
            for nz in range(NSIZE):
                cosmo2D.limber_fill_interp(1, [gs.tab[nz]], [Cl[nz]], first, L, self.lnell, gs.lim[0],
                                           1.0/gs.lim[2], gs.nell)
        w_vec = basics.calloc1d(NSIZE*nt)
        self._legendre_sums(NSIZE, nt, L, self.P_gs, Cl, w_vec)
        result = np.array(w_vec[:NSIZE*nt]).reshape(NSIZE, nt)
        _read_only(result)  # Cached and returned as it is: a caller cannot change later vectors.
        self._gt = (key, result)
        return result

    def w(self) -> np.array:
        """w(theta) of every lens bin (auto pairs) in every angular bin.

        Returns
        -------
        np.array, shape: `(nbin, ntheta)`, dtype: ``float``
            Read-only: the cached arrays themselves.

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#w_gg_tomo (its physics tier: C_l^gg at every l < lmax, Limber, or the
        non-Limber C_cl_tomo below `LMAX_NOLIMBER` with its early switch to Limber at `GG_NONLIMBER_TOLERANCE`;
        then the sums against P_l^gg).
        """
        from pycosmolike.support import accel
        from pycosmolike._translated.cosmolike import basics
        from pycosmolike._translated.cosmolike import cosmo2D
        key = self._key(self.cosmology, self.lenses) + (self.adopt_limber_gg,)
        if self._w is not None and self._w[0] == key:
            return self._w[1]
        layout, L, LT = self.layout, self.lmax, self.LMIN_TAB
        NSIZE, nt = len(layout.clustering_pairs), layout.ntheta
        if NSIZE <= 0:
            raise ValueError("TwoPoint.w: no lens bins")
        Cl = self._work_array("w", NSIZE, L)
        for i in range(NSIZE):
            for l in range(self.LMIN):
                Cl[i][l] = 0.0
        gg = self.limber_gg()  # The table built here, single-threaded.
        if 1 == self.adopt_limber_gg:
            self._batch_gg(self.LMIN, LT, NSIZE, Cl)
            first = LT
        else:
            tolerance = self.GG_NONLIMBER_TOLERANCE_DC1 if self.cfg.is_dc1() else self.GG_NONLIMBER_TOLERANCE
            self._nonlimber_gg(Cl, self._nonlimber_tolerance(tolerance))
            first = self.LMAX_NOLIMBER
        if isinstance(Cl, np.ndarray):
            kernels.limber._limber_fill_interp_rows_nb(NSIZE, accel.rows_2d(gg.tab, NSIZE, gg.nell), Cl, first, L,
                                                       self.lnell, gg.lim[0], 1.0/gg.lim[2], gg.nell)
        else:
            for nz in range(NSIZE):
                cosmo2D.limber_fill_interp(1, [gg.tab[nz]], [Cl[nz]], first, L, self.lnell, gg.lim[0],
                                           1.0/gg.lim[2], gg.nell)
        w_vec = basics.calloc1d(NSIZE*nt)
        self._legendre_sums(NSIZE, nt, L, self.P_gg, Cl, w_vec)
        result = np.array(w_vec[:NSIZE*nt]).reshape(NSIZE, nt)
        _read_only(result)  # Cached and returned as it is: a caller cannot change later vectors.
        self._w = (key, result)
        return result

    def _legendre_sums(self, NSIZE: int, nt: int, L: int, Pl: np.array, Cl: np.array, w_vec: np.array) -> None:
        """w_vec[pair*nt + i] = sum over LMIN <= l < L of Pl[i][l] Cl[pair][l], as one product of matrices (BLAS), each
        sum in BLAS's order where the C's adds in increasing l: within the tolerance (docs/speed.md, Dec 17, 2026).
        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#legendre_sums."""
        from pycosmolike.support import accel
        w_vec[:NSIZE*nt] = (accel.rows_2d(Cl, NSIZE, L)[:, self.LMIN:] @ accel.rows_2d(Pl, nt, L)[:, self.LMIN:].T
                            ).ravel()

    @staticmethod
    def C_ss(l: float, ni: int, nj: int, EE: int = 1) -> float:
        """The Limber C_l^EE (EE = 1) or C_l^BB (0) of source bins (ni, nj), from the table."""
        from pycosmolike._translated.cosmolike import cosmo2D
        return cosmo2D.C_ss_tomo_limber(l, ni, nj, EE)

    @staticmethod
    def C_gs(l: float, ni: int, nj: int) -> float:
        """The Limber C_l^gs of lens bin ni and source bin nj, from the table."""
        from pycosmolike._translated.cosmolike import cosmo2D
        return cosmo2D.C_gs_tomo_limber(l, ni, nj)

    @staticmethod
    def C_gg(l: float, ni: int, nj: int) -> float:
        """The Limber C_l^gg of lens bin ni (ni = nj), from the table."""
        from pycosmolike._translated.cosmolike import cosmo2D
        return cosmo2D.C_gg_tomo_limber(l, ni, nj)

    # Fourier space: every pair at a list of multipoles.

    def C_ss_ells(self, ell: np.array, npairs: int) -> tuple:
        """The Limber C_l^EE and C_l^BB of every shear pair at the multipoles `ell`, by exact quadrature.

        Returns
        -------
        tuple of two np.array, shape: `(npairs, nell)`, dtype: ``float``

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_ss_tomo_limber_nointerp_ells (by `_ss_work`; under `cosmolike_version`
        "dc1", the tables read at each multipole, as the June 2025 Fourier assembly did).
        """
        from pycosmolike._translated.cosmolike import basics
        from pycosmolike._translated.cosmolike import cosmo2D
        from pycosmolike._translated.cosmolike import redshift_spline
        ell = np.asarray(ell, dtype=float)
        EE, BB = basics.malloc2d(npairs, ell.size), basics.malloc2d(npairs, ell.size)
        cn = self._source_nodes(self._ss.w)
        tmp = basics.malloc3d(2, npairs, ell.size)
        basics.zero3d(tmp, 2, npairs, ell.size)
        self._ss_work(cn, ell, ell.size, npairs, tmp)
        EE[:, :], BB[:, :] = tmp[0], tmp[1]
        if self.cfg.is_dc1():
            for p in range(npairs):
                for i in range(ell.size):
                    EE[p, i] = cosmo2D.C_ss_tomo_limber(ell[i], redshift_spline.Z1(p), redshift_spline.Z2(p), 1)
        return np.array(EE), np.array(BB)

    def C_gs_ells(self, ell: np.array, npairs: int) -> np.array:
        """C_l^gs of every lens-source pair kept at the multipoles `ell`: Limber, or with the non-Limber correction
        below `LMAX_NOLIMBER` (`adopt_limber_gs`).

        Returns
        -------
        np.array, shape: `(npairs, nell)`, dtype: ``float``

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_gs_tomo_limber_nointerp_ells (by `_gs_work`) and #C_gs_tomo_ells (by
        `_gs_core`; "dc1" as above).
        """
        from pycosmolike._translated.cosmolike import basics
        from pycosmolike._translated.cosmolike import cosmo2D
        from pycosmolike._translated.cosmolike import redshift_spline
        ell = np.asarray(ell, dtype=float)
        out = basics.malloc2d(npairs, ell.size)
        if 1 == self.adopt_limber_gs:
            cn_all = self._lens_nodes(self._gs.w)
            basics.zero2d(out, npairs, ell.size)
            ep, ep2 = self._ell_prefactors(ell)
            self._gs_work(cn_all, ell, ep, ep2, ell.size, out)
            if self.cfg.is_dc1():
                for p in range(npairs):
                    for i in range(ell.size):
                        out[p, i] = cosmo2D.C_gs_tomo_limber(ell[i], redshift_spline.ZL(p), redshift_spline.ZS(p))
        else:
            basics.zero2d(out, npairs, ell.size)
            ep, ep2 = self._ell_prefactors(ell)
            self._gs_work(self._lens_nodes(self._gs.w), ell, ep, ep2, ell.size, out)
            self._add_nonlimber(self._gs_core, ell, 2.0, npairs, out)
        return np.array(out)

    def C_gg_ells(self, ell: np.array, npairs: int) -> np.array:
        """C_l^gg of every lens bin at the multipoles `ell`: Limber (always under "dc1"), or with the non-Limber
        correction below `LMAX_NOLIMBER` (`adopt_limber_gg`).

        Returns
        -------
        np.array, shape: `(nbin, nell)`, dtype: ``float``

        Explained in: pycosmolike/twopoint/two_point.py#TwoPoint.
        Corresponds to: cosmolike/cosmo2D.c#C_gg_tomo_limber_nointerp_ells (by `_gg_ells`) and #C_gg_tomo_ells (by
        `_gg_core`).
        """
        from pycosmolike._translated.cosmolike import basics
        from pycosmolike._translated.cosmolike import cosmo2D
        ell = np.asarray(ell, dtype=float)
        out = basics.malloc2d(npairs, ell.size)
        if 1 == self.adopt_limber_gg or self.cfg.is_dc1():
            self._gg_ells(ell, ell.size, npairs, out)
            if self.cfg.is_dc1():
                for p in range(npairs):
                    for i in range(ell.size):
                        out[p, i] = cosmo2D.C_gg_tomo_limber(ell[i], p, p)
        else:
            self._gg_ells(ell, ell.size, npairs, out)
            self._add_nonlimber(self._gg_core, ell, 1.0, npairs, out)
        return np.array(out)
