"""The survey: its footprint and its galaxy samples, fixed for a run.

Classes
-------
Footprint : The survey's area (and, for the covariance, its mask).
Sample : One galaxy sample: its fiducial n(z) per tomographic bin, and its reconstruction settings.
Survey : The footprint and the lens and source samples.

Notes
-----
The n(z) of each bin is the fiducial one from the survey's files; the photo-z shift and stretch are nuisance parameters
of the tracers, applied when n(z) is evaluated (the design page, Tracer). While the tracers, the two-point functions,
and the covariance run on the translation, a `Sample` writes its table into CosmoLike's global structure `redshift`,
with the support of each bin it finds itself (the translation's n(z) evaluation, which belongs to the tracers,
reconstructs the histogram and gives each bin's fiducial mean).

"""

import numpy as np

from pycosmolike.support import npyio
from pycosmolike.config import Config
from pycosmolike._translated.cosmolike.generic_interface_helpers import RandomNumber


class Footprint:
    """The survey's footprint.

    Attributes
    ----------
    area : float or None
        The area in square degrees (CosmoLike's `survey.area`); None when the run does not need it (the data vector).

    """

    def __init__(self, area: float | None = None) -> None:
        self.area = area


class Sample:
    """One galaxy sample: the fiducial n(z) of each tomographic bin.

    Attributes
    ----------
    kind : str
        "lens" or "source".
    nz_file : str
        The n(z) file: column 0 the redshift grid, then one column per bin.
    ntomo : int
        The number of tomographic bins (at most `MAX_BINS`).
    table : np.array, shape: `(nz, ntomo+1)`, dtype: ``float``
        The file's table, as read (column 0 the z grid).

    Methods
    -------
    read : Read the n(z) file.
    apply : Write the sample into the translation's globals (`redshift`).
    z_range : The support of each bin, `(zmin, zmax)` arrays, as the translation's reconstruction found it.
    zmean : The fiducial mean redshift of each bin.

    """

    MAX_BINS = 20  # MAX_SIZE_ARRAYS of cosmolike/structs.h.

    def __init__(self, kind: str, nz_file: str, ntomo: int) -> None:
        if kind not in ("lens", "source"):
            raise ValueError(f"Sample.kind: {kind!r} is neither 'lens' nor 'source'")
        if not 0 < ntomo <= self.MAX_BINS:
            raise ValueError(f"survey.{kind}_ntomo: {ntomo} not in 1..{self.MAX_BINS}")
        self.kind = kind
        self.nz_file = nz_file
        self.ntomo = int(ntomo)
        self.table = None

    SUPPORT_THRESHOLD = 0.999e-8  # A bin's support: where n(z) exceeds this fraction of its maximum.
    ZMIN_TABLE = 1.e-5  # The table's lower end is at least this redshift.
    ZMIN_SOURCE = 1.001e-5  # A source bin's support starts at least here.

    def read(self) -> None:
        """Read the n(z) file and check that its z column increases (idempotent).

        Explained in: pycosmolike/survey/survey.py#Sample.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::read_nz_sample.
        """
        if self.table is not None: return
        if not self.nz_file:
            raise ValueError(f"survey.{self.kind}_nz_file: empty")
        table = npyio.read_table(self.nz_file)  # The tables' reader: text or its binary copy (npyio).
        z = table[:, 0]
        if np.any(z[:-1] > z[1:]):
            raise ValueError(f"survey.{self.kind}_nz_file: {self.nz_file}: the z column is not monotonic")
        self.table = table

    def prepare(self) -> None:
        """The sample's fixed products: the z grid, each bin's n(z), the whole range, and each bin's support.

        Attributes
        ----------
        z : np.array, shape: `(nz,)`, dtype: ``float``
            The z column of the file.
        nz : np.array, shape: `(ntomo, nz)`, dtype: ``float``
            The n(z) of each bin (the stored layout of `redshift.*_zdist_table`, without its z row).
        zall : np.array, shape: `(2,)`, dtype: ``float``
            The whole range: at least `ZMIN_TABLE`, and one grid spacing beyond the last z.
        zmin, zmax : np.array, shape: `(ntomo,)`, dtype: ``float``
            Each bin's support (sources: from at least `ZMIN_SOURCE`).

        Explained in: pycosmolike/survey/survey.py#Sample.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::set_lens_sample (the table and support
        parts), cosmolike/generic_interface.cpp#cosmolike_interface::set_source_sample (the table and support parts).
        """
        self.read()
        table, ntomo = self.table, self.ntomo
        nzbins = int(table.shape[0])
        self.z = np.array(table[:, 0])
        self.nz = np.array(table[:, 1:ntomo+1].T)
        z = self.z
        self.zall = np.array([max(z[0], self.ZMIN_TABLE), z[nzbins-1] + (z[nzbins-1] - z[0])/(float(nzbins) - 1.)])
        self.zmin = np.zeros(ntomo)
        self.zmax = np.zeros(ntomo)
        for k in range(ntomo):
            col = table[:, k+1]
            nzmax = col[0]
            for i in range(1, nzbins):
                nzmax = max(nzmax, col[i])
            above = np.flatnonzero(col > self.SUPPORT_THRESHOLD*nzmax)
            if above.size == 0:
                raise ValueError(f"survey.{self.kind}_nz_file: n(z) of bin {k} has no positive entry")
            self.zmin[k] = max(z[above[0]], self.ZMIN_SOURCE) if self.kind == "source" else z[above[0]]
            self.zmax[k] = z[above[-1]]
        if self.kind == "source" and (self.zall[1] < self.zmax[ntomo-1] or self.zall[0] > self.zmin[0]):
            raise ValueError(f"survey.source_nz_file: the bins' support [{self.zmin[0]}, {self.zmax[ntomo-1]}] "
                             f"leaves the table's range [{self.zall[0]}, {self.zall[1]}]")

    def apply(self) -> None:
        """Write the sample into `redshift` (its table, range, support, cache key, and, for the lenses, the
        fiducial means).

        Explained in: pycosmolike/survey/survey.py#Sample.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::set_lens_sample_size,
        cosmolike/generic_interface.cpp#cosmolike_interface::set_lens_sample,
        cosmolike/generic_interface.cpp#cosmolike_interface::set_source_sample_size,
        cosmolike/generic_interface.cpp#cosmolike_interface::set_source_sample.

        The fiducial means come from the translation's n(z) evaluation (cosmolike/redshift_spline.c#zmean_all, with no
        photo-z shift or stretch), which belongs to the tracers.
        """
        from pycosmolike._translated.cosmolike import structs
        from pycosmolike._translated.cosmolike import redshift_spline
        self.prepare()
        r, ntomo, nzbins = structs.redshift, self.ntomo, self.z.size
        table = np.zeros((ntomo + 1, nzbins))
        table[:ntomo] = self.nz
        table[ntomo] = self.z
        if self.kind == "lens":
            r.clustering_photoz = 4  # The (unread) photo-z mode flag.
            r.clustering_nbin = ntomo
            r.clustering_nzbins = nzbins
            r.clustering_zdist_table = table
            r.clustering_zdist_zall[:] = self.zall
            r.clustering_zdist_z[structs.RANGE_MIN, :ntomo] = self.zmin
            r.clustering_zdist_z[structs.RANGE_MAX, :ntomo] = self.zmax
            r.random_clustering = RandomNumber.get_instance().get()
            redshift_spline.nz_lens_photoz(0.1, 0)  # Build the interpolant here, single-threaded.
            self._read_back(r.clustering_zdist_zall, r.clustering_zdist_z)

            # The fiducial means: no photo-z shift or stretch, the nuisance restored after.
            p = structs.nuisance.photoz
            saved = np.array(p[1, :2, :ntomo])
            p[1, 0, :ntomo] = 0.0
            p[1, 1, :ntomo] = 1.0
            zm = np.zeros(structs.MAX_SIZE_ARRAYS)
            redshift_spline.zmean_all(zm)
            p[1, :2, :ntomo] = saved
            r.clustering_zdist_z[structs.ZDIST_MEAN, :ntomo] = zm[:ntomo]
            self.zmean_fid = np.array(zm[:ntomo])
        else:
            r.shear_photoz = 4
            r.shear_nbin = ntomo
            r.shear_nzbins = nzbins
            r.shear_zdist_table = table
            r.shear_zdist_zall[:] = self.zall
            r.shear_zdist_z[structs.RANGE_MIN, :ntomo] = self.zmin
            r.shear_zdist_z[structs.RANGE_MAX, :ntomo] = self.zmax
            r.random_shear = RandomNumber.get_instance().get()
            redshift_spline.nz_source_photoz(0.1, 0)
            self._read_back(r.shear_zdist_zall, r.shear_zdist_z)

    def _read_back(self, zall: np.array, z: np.array) -> None:
        """The whole range and each bin's support as the n(z) interpolant left them in `redshift`: the Akima
        reconstruction (`survey.photoz_histogram_akima`) rewrites both to the retained cells' edges, and the C's
        readers take them from there; without it they are the values written above."""
        from pycosmolike._translated.cosmolike import structs
        self.zall = np.array(zall[:2])
        self.zmin = np.array(z[structs.RANGE_MIN, :self.ntomo])
        self.zmax = np.array(z[structs.RANGE_MAX, :self.ntomo])

    def z_range(self) -> tuple:
        """The support of each bin: `(zmin, zmax)`, two arrays of `ntomo` floats."""
        return (self.zmin.copy(), self.zmax.copy())

    def zmean(self) -> np.array:
        """The fiducial mean redshift of each bin (no photo-z shift or stretch), `ntomo` floats."""
        from pycosmolike._translated.cosmolike import redshift_spline
        if self.kind == "lens":
            return self.zmean_fid.copy()  # Set by `apply`.
        return np.array([redshift_spline.zmean_source(k) for k in range(self.ntomo)])


class Survey:
    """The footprint and the two samples, fixed for a run.

    Attributes
    ----------
    cfg : Config
        The run's settings (its `survey` section).
    footprint : Footprint
    lenses : Sample
    sources : Sample

    Methods
    -------
    apply : Write the reconstruction settings and both samples into the translation's globals.

    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        s = cfg.survey
        if s.photoz_histogram_akima not in (0, 1):
            raise ValueError(f"survey.photoz_histogram_akima: {s.photoz_histogram_akima} (expected 0 or 1)")
        if s.photoz_histogram_akima_factor not in (3, 5, 7):
            raise ValueError(f"survey.photoz_histogram_akima_factor: {s.photoz_histogram_akima_factor} "
                             "(expected 3, 5, or 7)")
        if s.photoz_interpolation_type < 0:
            raise ValueError(f"survey.photoz_interpolation_type: {s.photoz_interpolation_type} (expected >= 0)")
        if s.photoz_zmid_convention not in (0, 1):
            raise ValueError(f"survey.photoz_zmid_convention: {s.photoz_zmid_convention} (expected 0 or 1)")
        self.footprint = Footprint()
        self.lenses = Sample("lens", s.lens_nz_file, s.lens_ntomo)
        self.sources = Sample("source", s.source_nz_file, s.source_ntomo)

    def apply_reconstruction(self) -> None:
        """Write the n(z) reconstruction settings into `Ntable` (before the samples are loaded, so that nothing
        is reloaded: the survey is fixed for a run).

        Explained in: pycosmolike/survey/survey.py#Survey.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::init_photoz_histogram_akima,
        cosmolike/generic_interface.cpp#cosmolike_interface::init_photoz_conventions.
        """
        from pycosmolike._translated.cosmolike import structs
        s, t = self.cfg.survey, structs.Ntable
        new = (int(s.photoz_histogram_akima), int(s.photoz_histogram_akima_factor), int(s.photoz_interpolation_type),
               int(s.photoz_zmid_convention))
        old = (t.photoz_histogram_akima, t.photoz_histogram_akima_factor, t.photoz_interpolation_type,
               t.photoz_zmid_convention)
        if new != old:
            (t.photoz_histogram_akima, t.photoz_histogram_akima_factor, t.photoz_interpolation_type,
             t.photoz_zmid_convention) = new
            t.random = RandomNumber.get_instance().get()

    def apply(self) -> None:
        """Write both samples into `redshift`, the lenses first, as `init_redshift_distributions_from_files`."""
        self.lenses.apply()
        self.sources.apply()
