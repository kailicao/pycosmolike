"""The survey's share of CosmoLike's global state: the survey (sur, survey), the bin pairs (tomopara, tomo), and the
samples' redshift distributions (redshiftparams, redshift).

Moved unchanged from `_cosmolike/cosmolike/structs.py` (cosmolike/structs.h and cosmolike/structs.c,
cocoa-cosmolike-core 3ab49b0), which imports these names, so that every `structs.<name>` is the same object. A module of
its own, which imports only NumPy and the constants, so that it shadows none of the package's modules (`survey.redshift`
is a module) and closes no import cycle.
"""
import numpy as np
from pycosmolike.constants import MAX_SIZE_ARRAYS, RANGE_MAX, RANGE_MIN, ZDIST_MEAN


class sur:
    """The survey: area, galaxy densities, shape noise, unit conversions, and name.

    Translates: cosmolike/structs.h#sur (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (C lines 464-474).
        self.area: float = 0.0  # survey_area in deg^2.
        self.n_gal: float = 0.0  # galaxy density per arcmin^2
        self.sigma_e: float = 0.0  # rms inrinsic ellipticity noise
        self.area_conversion_factor: float = 0.0  # factor from deg^2 to radian^2:
        self.n_gal_conversion_factor: float = 0.0  # factor from n_gal/arcmin^2 to n_gal/radian^2:
        self.n_lens: float = 0.0  # lens galaxy density per arcmin^2
        self.m_lim: float = 0.0
        self.name: str = ""  # char[CHAR_MAX_SIZE]


class tomopara:
    """The tomographic bin pairs of each probe, and the excluded lens-source pairs.

    Translates: cosmolike/structs.h#tomopara (3ab49b0)
    """

    def __init__(self) -> None:
        # Fields (C lines 513-523).
        self.shear_Npowerspectra: int = 0  # num shear-shear tomo power combinations
        self.ggl_Npowerspectra: int = 0  # num galaxy-galaxy lensing tomo combinations
        self.clustering_Npowerspectra: int = 0  # num galaxy-galaxy clustering tomo combinations
        self.ggl_exclude: np.ndarray | None = None  # int*: l-s pairs that are excluded in ggl
        self.N_ggl_exclude: int = 0  # number of l-s ggl pairs excluded
        self.random_ggl: int = 0  # uint64_t: new value whenever the ggl pair list can change (bins, ggl_exclude): the
        #                           pair maps test_zoverlap/ZL/ZS/N_ggl rebuild on it


class redshiftparams:
    """The source and lens redshift distributions.

    Translates: cosmolike/structs.h#redshiftparams (3ab49b0)
    """

    def __init__(self) -> None:
        # CACHE VARIABLES (C lines 527-533).
        self.random_shear: int = 0  # uint64_t
        self.random_clustering: int = 0  # uint64_t

        # SOURCE n(Z) (C lines 534-545).
        self.shear_nbin: int = 0  # number of source tomography bins
        self.shear_photoz: int = 0
        self.shear_nzbins: int = 0
        self.shear_zdist_table: np.ndarray | None = None  # double**
        self.shear_zdist_zall: np.ndarray = np.zeros(2)  # [RANGE_MIN, RANGE_MAX] of the whole table
        self.shear_zdist_z: np.ndarray = np.zeros((2, MAX_SIZE_ARRAYS))  # [RANGE_MIN|RANGE_MAX][bin]: each bin's n(z)
        #                                                                  support

        # CLUSTERING n(z) (C lines 546-559).
        self.clustering_nbin: int = 0  # number of lens galaxy bins
        self.clustering_photoz: int = 0
        self.clustering_nzbins: int = 0
        self.clustering_zdist_table: np.ndarray | None = None  # double**
        self.clustering_zdist_zall: np.ndarray = np.zeros(2)  # [RANGE_MIN, RANGE_MAX] of the table
        self.clustering_zdist_z: np.ndarray = np.zeros((3, MAX_SIZE_ARRAYS))  # [RANGE_MIN|RANGE_MAX][bin]: each bin's
        #                                         n(z) support; [ZDIST_MEAN][bin]: its fiducial mean (zmean())


tomo = tomopara()
redshift = redshiftparams()


survey = sur()


def reset_tomo_struct() -> None:
    """Zero the pair counts, free tomo.ggl_exclude, and reset tomo.random_ggl.

    Translates: cosmolike/structs.c#reset_tomo_struct (3ab49b0)

    No parameters; returns nothing.
    """
    # Pair counts and excluded pairs (C lines 129-137).
    tomo.shear_Npowerspectra = 0
    tomo.clustering_Npowerspectra = 0
    tomo.ggl_Npowerspectra = 0
    if tomo.ggl_exclude is not None:
        # free(tomo.ggl_exclude): nothing in Python
        tomo.ggl_exclude = None
    tomo.N_ggl_exclude = 0
    tomo.random_ggl = 0


def reset_redshift_struct() -> None:
    """Free the source and lens n(z) tables and zero the bin counts, ranges, and cache keys.

    Translates: cosmolike/structs.c#reset_redshift_struct (3ab49b0)

    No parameters; returns nothing.
    """
    # Cache keys (C lines 142-143).
    redshift.random_shear = 0  # 0.0 in C, stored as uint64_t
    redshift.random_clustering = 0  # 0.0 in C, stored as uint64_t

    # Sources (C lines 145-153).
    redshift.shear_nbin = 0
    redshift.shear_photoz = 0
    if redshift.shear_zdist_table is not None:
        # free(redshift.shear_zdist_table): nothing in Python
        redshift.shear_zdist_table = None
    redshift.shear_nzbins = 0
    redshift.shear_zdist_zall[RANGE_MIN] = 0.0
    redshift.shear_zdist_zall[RANGE_MAX] = 0.0

    # Lenses (C lines 155-163).
    redshift.clustering_nbin = 0
    redshift.clustering_nzbins = 0
    if redshift.clustering_zdist_table is not None:
        # free(redshift.clustering_zdist_table): nothing in Python
        redshift.clustering_zdist_table = None
    redshift.clustering_photoz = 0
    redshift.clustering_zdist_zall[RANGE_MIN] = 0.0
    redshift.clustering_zdist_zall[RANGE_MAX] = 0.0

    # Each bin's support and mean (C lines 165-171).
    for i in range(MAX_SIZE_ARRAYS):
        redshift.shear_zdist_z[RANGE_MIN, i] = 0.0
        redshift.shear_zdist_z[RANGE_MAX, i] = 0.0
        redshift.clustering_zdist_z[RANGE_MIN, i] = 0.0
        redshift.clustering_zdist_z[RANGE_MAX, i] = 0.0
        redshift.clustering_zdist_z[ZDIST_MEAN, i] = 0.0
