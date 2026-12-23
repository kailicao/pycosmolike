"""The layout: what is measured, and in which order the data vector holds it.

Classes
-------
Layout : The probes, the angular bins, the bin pairs of each probe, and the block of each probe in the vector.

Notes
-----
The layout is fixed before anything is computed, and is read by the two-point functions, the data vector, the
covariance, and the likelihood. Real space (N = 0 of CosmoLike's templates: angular bins, the blocks {xi_pm,
gamma_t, w}) or Fourier space (N = 1: band powers, the blocks {C_EE, C_gs, C_gg}), in CosmoLike's order {0, 1, 2};
the CMB-lensing probes are placed by the design page but not written. While the two-point functions run on the
translation, `Layout` writes its probes, binning, and pair counts into CosmoLike's global structures (`like`,
`Ntable`, `tomo`).

"""

import math

import numpy as np

from pycosmolike.config import Config
from pycosmolike.survey import Survey
from pycosmolike._translated.cosmolike.generic_interface_helpers import RandomNumber


class Layout:
    """What is measured and its order.

    Attributes
    ----------
    cfg : Config
    probes : str
        The probe set ("3x2pt", ...).
    flags : dict
        probe name ("ss", "gs", "gg", "gk", "ks", "kk") -> 0 or 1.
    space : str
        "real" or "fourier".
    ntheta, ncl : int
        The number of angular bins (real space), or of bands (Fourier space).
    nbins : int
        The entries of each pair: angular bins or band powers.
    vt : np.array, shape: `(2,)`, dtype: ``float``
        The angular range in radians.
    theta : np.array, shape: `(ntheta,)`, dtype: ``float``
        The area-weighted center of each angular bin, in radians (real space).
    angular_bins, sky : str
        "averages" or "centers", and "curved" or "flat": how each angular bin's correlation is taken (real space).
    ell : np.array, shape: `(ncl,)`, dtype: ``float``
        The log-centered multipole of each band (Fourier space).
    fourier_bands : str
        "centers" or "averages": the bands' spectra at their centers, or averaged over their multipoles (Fourier
        space; `band_limits`, `band_weights`).
    lrange : tuple of int
        The bands' lowest and highest multipoles; `lmax_shear` the shear's highest (Fourier space).
    ggl_exclude : np.array, shape: `(nexclude, 2)`, dtype: ``int``
        The lens-source pairs left out of galaxy-galaxy lensing.
    shear_pairs : np.array, shape: `(nss, 2)`, dtype: ``int``
        The source pairs (z1 <= z2), row-major: the order of xi_pm's rows.
    ggl_pairs : np.array, shape: `(ngs, 2)`, dtype: ``int``
        The lens-source pairs kept, row-major: the order of gamma_t's rows.
    clustering_pairs : np.array, shape: `(ngg, 2)`, dtype: ``int``
        The lens auto pairs: the order of w's rows.
    sizes, starts : np.array, shape: `(3,)`, dtype: ``int``
        Each probe block's length and offset in the vector (xi_pm: xi_+ then xi_-, pair by pair, or C_EE; gamma_t
        or C_gs; w or C_gg).
    ndata : int
        The vector's length.

    Methods
    -------
    apply : Write the probes, the binning, and the excluded pairs into the translation's globals.
    set_pairs : The pairs of each probe and the blocks, once the survey's samples are known.
    apply_pairs : Write the pair counts into `tomo`.

    """

    PROBE_SETS = {
        "xi": (1, 0, 0, 0, 0, 0), "gammat": (0, 1, 0, 0, 0, 0), "wtheta": (0, 0, 1, 0, 0, 0),
        "2x2pt": (0, 1, 1, 0, 0, 0), "3x2pt": (1, 1, 1, 0, 0, 0), "5x2pt": (1, 1, 1, 1, 1, 0),
        "6x2pt": (1, 1, 1, 1, 1, 1), "3x2pt_ks_gk_kk": (0, 0, 0, 1, 1, 1), "3x2pt_ss_sk_sk": (1, 0, 0, 0, 1, 1),
        "xi_ggl": (1, 1, 0, 0, 0, 0), "xi_gg": (1, 0, 1, 0, 0, 0), "2x2pt_ss_sg": (1, 1, 0, 0, 0, 0),
        "2x2pt_ss_gg": (1, 0, 1, 0, 0, 0), "2x2pt_ss_sk": (1, 0, 0, 0, 1, 0), "2x2pt_ss_gk": (1, 0, 0, 1, 0, 0),
        "2x2pt_ss_kk": (1, 0, 0, 0, 0, 1),
    }  # The flags of (ss, gs, gg, gk, ks, kk) of each probe set (init_probes, cosmolike/generic_interface.cpp).
    PROBE_NAMES = ("ss", "gs", "gg", "gk", "ks", "kk")
    ARCMIN = 2.90888208665721580e-4  # One arcminute in radians.
    THETA_CENTER_FACTOR = 2./3.  # The area-weighted center: (2/3)(t_max^3 - t_min^3)/(t_max^2 - t_min^2).

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        lay = cfg.layout
        key = lay.probes.strip("\t ").lower()
        if key not in self.PROBE_SETS:
            raise ValueError(f"layout.probes: {lay.probes!r} (known: {', '.join(self.PROBE_SETS)})")
        if lay.space not in ("real", "fourier"):
            raise ValueError(f"layout.space: {lay.space!r} (expected 'real' or 'fourier')")
        if any(self.PROBE_SETS[key][3:]):
            raise ValueError(f"layout.probes: {lay.probes!r} (the CMB-lensing probes are not in this version)")
        self.probes = key
        self.flags = dict(zip(self.PROBE_NAMES, self.PROBE_SETS[key]))
        self.space = lay.space
        self.theta = self.ell = self.vt = self.ntheta = None
        if self.space == "real":
            if not int(lay.n_theta) > 0:
                raise ValueError(f"layout.n_theta: {lay.n_theta} (expected > 0)")
            self.ntheta = int(lay.n_theta)
            self.vt = np.array([float(lay.theta_min_arcmin)*self.ARCMIN, float(lay.theta_max_arcmin)*self.ARCMIN])
            if not self.vt[1] > self.vt[0]:
                raise ValueError(f"layout.theta_min_arcmin, theta_max_arcmin: {lay.theta_min_arcmin}, "
                                 f"{lay.theta_max_arcmin} (expected min < max)")
            self.theta = self.theta_centers()
            self.angular_bins, self.sky = str(lay.angular_bins), str(lay.sky)
            if self.angular_bins not in ("averages", "centers"):
                raise ValueError(f"layout.angular_bins: {self.angular_bins!r} (expected 'averages' or 'centers')")
            if self.sky not in ("curved", "flat"):
                raise ValueError(f"layout.sky: {self.sky!r} (expected 'curved' or 'flat')")
            self.nbins = self.ntheta
        else:
            if not int(lay.n_cl) > 0:
                raise ValueError(f"layout.n_cl: {lay.n_cl} (expected > 0)")
            if not 0 < int(lay.l_min) < int(lay.l_max):
                raise ValueError(f"layout.l_min, l_max: {lay.l_min}, {lay.l_max} (expected 0 < l_min < l_max)")
            self.ncl = self.nbins = int(lay.n_cl)
            self.lrange = (int(lay.l_min), int(lay.l_max))
            self.lmax_shear = int(lay.l_max_shear)
            self.ell = self.band_centers()
            self.fourier_bands = str(lay.fourier_bands)
            if self.fourier_bands not in ("centers", "averages"):
                raise ValueError(f"layout.fourier_bands: {self.fourier_bands!r} (expected 'centers' or 'averages')")
        self.ggl_exclude = np.array(lay.ggl_exclude, dtype=np.int32).reshape(-1, 2)
        self.shear_pairs = self.ggl_pairs = self.clustering_pairs = None
        self.sizes = self.starts = None
        self.ndata = 0

    def theta_centers(self) -> np.array:
        """The area-weighted center of each log-spaced angular bin, in radians.

        Explained in: pycosmolike/layout.py#Layout.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::compute_binning_real_space.
        """
        logvtmin, logvtmax = math.log(self.vt[0]), math.log(self.vt[1])
        logdt = (logvtmax - logvtmin)/self.ntheta
        theta = np.zeros(self.ntheta)
        for i in range(self.ntheta):
            tmin = math.exp(logvtmin + (i + 0.)*logdt)
            tmax = math.exp(logvtmin + (i + 1.)*logdt)
            theta[i] = self.THETA_CENTER_FACTOR*(math.pow(tmax, 3) - math.pow(tmin, 3))/(tmax*tmax - tmin*tmin)
        return theta

    def band_centers(self) -> np.array:
        """The log-centered multipole of each band: exp(ln l_min + (i + 1/2) ln(l_max/l_min)/n_cl).

        Explained in: pycosmolike/layout.py#Layout.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::init_binning_fourier (the band centers).
        """
        return band_centers(self.lrange[0], self.lrange[1], self.ncl)

    def band_limits(self) -> tuple:
        """The bands' integer limits, inclusive: the edges rint(geomspace(l_min, l_max + 1, n_cl + 1)), each band from
        an edge to the next one less 1, as the covariance's bands (`pycosmolike.forecast`)."""
        return band_limits(self.lrange[0], self.lrange[1], self.ncl)

    def band_weights(self) -> tuple:
        """The integer multipoles of the bands, and the (2l + 1)-weighted average of each band over them.

        Returns
        -------
        tuple
            `ell`, shape `(nell,)`, from the first band's lowest multipole to the last one's highest; `weights`,
            shape `(ncl, nell)`, each row (2l + 1)/N_band inside its band and 0 outside, N_band = sum of 2l + 1
            (in the C's operations: (2l + 1) times the rounded 1/N_band, the last of an odd count divided).

        Explained in: pycosmolike/layout.py#Layout.
        Corresponds to: cosmolike/covariances/operators_cov.c#bandpower_operator_cov (its weights).
        """
        first, last = self.band_limits()
        if np.any(last < first):  # Edges that round to the same multipole: a band with none.
            raise ValueError(f"band_weights: {int(np.sum(last < first))} of the {self.ncl} bands from l = "
                             f"{self.lrange[0]} to {self.lrange[1]} hold no integer multipole; use fewer bands")
        ell = np.arange(int(first[0]), int(last[-1]) + 1, dtype=float)
        weights = np.zeros((self.ncl, ell.size))
        for b in range(self.ncl):
            inside = (ell >= first[b]) & (ell <= last[b])
            modes = (last[b] - first[b] + 1.0)*(last[b] + first[b] + 1.0)
            weights[b, inside] = (2.0*ell[inside] + 1.0)*(1.0/modes)  # The C's pairs: the rounded reciprocal.
            if (last[b] - first[b] + 1) % 2:  # The C's odd remainder, the band's last multipole, divided directly.
                j = int(last[b]) - int(first[0])
                weights[b, j] = (2.0*ell[j] + 1.0)/modes
        return ell, weights

    def apply(self) -> None:
        """Write the probes (`like.probe`), the binning (`Ntable.Ntheta`, `Ntable.vt`), and the excluded pairs
        (`tomo.ggl_exclude`) into the translation's globals, each with a new cache key where CosmoLike draws one.

        Explained in: pycosmolike/layout.py#Layout.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::init_probes,
        cosmolike/generic_interface.cpp#cosmolike_interface::init_binning_real_space (or `init_binning_fourier`),
        cosmolike/generic_interface.cpp#cosmolike_interface::init_ggl_exclude.
        """
        from pycosmolike._translated.cosmolike import structs
        from pycosmolike._translated.cosmolike import basics
        like, t = structs.like, structs.Ntable
        for name, probe in zip(self.PROBE_NAMES, (structs.PROBE_SS, structs.PROBE_GS, structs.PROBE_GG,
                                                  structs.PROBE_GK, structs.PROBE_KS, structs.PROBE_KK)):
            like.probe[probe] = self.flags[name]
        if self.space == "fourier":
            like.Ncl = self.ncl
            like.lrange[structs.RANGE_MIN], like.lrange[structs.RANGE_MAX] = self.lrange
            like.lmax_shear = self.lmax_shear
            like.ell = self.ell.copy()
        elif (t.Ntheta != self.ntheta or basics.fdiff(t.vt[structs.RANGE_MIN], self.vt[0])
                or basics.fdiff(t.vt[structs.RANGE_MAX], self.vt[1])):
            t.Ntheta = self.ntheta
            t.vt[structs.RANGE_MIN], t.vt[structs.RANGE_MAX] = self.vt
            t.random = RandomNumber.get_instance().get()
        structs.tomo.ggl_exclude = self.ggl_exclude.flatten()
        structs.tomo.N_ggl_exclude = int(self.ggl_exclude.shape[0])
        structs.tomo.random_ggl = RandomNumber.get_instance().get()

    def set_pairs(self, survey: Survey) -> None:
        """The pairs of each probe, in CosmoLike's row-major order, and each block's size and offset.

        Explained in: pycosmolike/layout.py#Layout.
        Corresponds to: cosmolike/redshift_spline.c#test_zoverlap (the pair maps), cosmolike/redshift_spline.c#ZL,
        cosmolike/redshift_spline.c#ZS, cosmolike/redshift_spline.c#Z1, cosmolike/redshift_spline.c#Z2,
        cosmolike/generic_interface.cpp#cosmolike_interface::init_ntomo_powerspectra (the counts),
        cosmolike/generic_interface.hpp#cosmolike_interface::compute_data_vector_Mx2pt_N_sizes (3x2pt, the order {0, 1,
        2}), cosmolike/generic_interface.hpp#cosmolike_interface::compute_data_vector_Mx2pt_N_starts (3x2pt, the order
        {0, 1, 2}).
        """
        ns, nl = survey.sources.ntomo, survey.lenses.ntomo
        for lens, source in self.ggl_exclude:
            if not (0 <= lens < nl and 0 <= source < ns):
                raise ValueError(f"layout.ggl_exclude: pair ({lens}, {source}) outside {nl} lens and {ns} source bins")
        excluded = {(int(lens), int(source)) for lens, source in self.ggl_exclude}
        self.shear_pairs = np.array([(i, j) for i in range(ns) for j in range(i, ns)], dtype=np.int32)
        self.ggl_pairs = np.array([(i, j) for i in range(nl) for j in range(ns) if (i, j) not in excluded],
                                  dtype=np.int32).reshape(-1, 2)
        self.clustering_pairs = np.array([(i, i) for i in range(nl)], dtype=np.int32)
        nt = self.nbins
        nss = 2 if self.space == "real" else 1  # xi_+ and xi_-, or C_EE alone.
        self.sizes = np.array([nss*nt*len(self.shear_pairs), nt*len(self.ggl_pairs), nt*len(self.clustering_pairs)],
                              dtype=np.int32)
        self.starts = np.array([0, self.sizes[0], self.sizes[0] + self.sizes[1]], dtype=np.int32)
        self.ndata = int(self.sizes.sum())

    def apply_pairs(self) -> None:
        """Write the pair counts into `tomo`, with a new `tomo.random_ggl`, and build the translation's pair maps here.

        Explained in: pycosmolike/layout.py#Layout.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::init_ntomo_powerspectra.
        """
        from pycosmolike._translated.lib import log
        from pycosmolike._translated.cosmolike import structs
        from pycosmolike._translated.cosmolike import redshift_spline
        tomo = structs.tomo
        tomo.shear_Npowerspectra = len(self.shear_pairs)
        tomo.random_ggl = RandomNumber.get_instance().get()
        for lens, source in self.ggl_exclude:
            log.spdlog_info("{}: GGL pair L{:d}-S{:d} is excluded", "Layout.apply_pairs", int(lens), int(source))
        tomo.ggl_Npowerspectra = len(self.ggl_pairs)
        tomo.clustering_Npowerspectra = len(self.clustering_pairs)
        if len(self.ggl_pairs) > 0:  # The translation's maps, built here, single-threaded.
            redshift_spline.N_ggl(redshift_spline.ZL(0), redshift_spline.ZS(0))


def band_centers(l_min: float, l_max: float, n_cl: int) -> np.array:
    """The log-centered multipole of each of n_cl bands from l_min to l_max:
    exp(ln l_min + (i + 1/2) ln(l_max/l_min)/n_cl).

    Explained in: pycosmolike/layout.py.
    Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::init_binning_fourier (the band centers).
    """
    logdl = (math.log(l_max) - math.log(l_min))/float(n_cl)
    return np.array([math.exp(math.log(l_min) + (i + 0.5)*logdl) for i in range(int(n_cl))])


def band_limits(l_min: int, l_max: int, n_cl: int) -> tuple:
    """The integer limits, inclusive, of n_cl log-spaced bands from l_min to l_max: the edges
    rint(geomspace(l_min, l_max + 1, n_cl + 1)), each band from an edge to the next one less 1."""
    edges = np.rint(np.geomspace(int(l_min), int(l_max) + 1, int(n_cl) + 1)).astype(np.int32)
    return edges[:-1], edges[1:] - 1
