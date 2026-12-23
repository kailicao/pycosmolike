"""The cosmology's one-loop tables.

Classes
-------
OneLoop : The FAST-PT one-loop tables of the galaxy bias and the alignments.

"""

import numpy as np

from pycosmolike.config import Config


class OneLoop:
    """The FAST-PT one-loop tables: the galaxy bias terms (`FPTbias`) and the alignment terms (`FPTIA`).

    The tables are computed when the two-point functions first need them after the power spectrum changed (the
    translation of `pt_cfastpt.c`, keyed on `cosmology.random`); this class holds their setting and gives them to
    readers.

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
        from pycosmolike._translated.cosmolike import structs
        from pycosmolike._translated.cosmolike import pt_cfastpt
        pt_cfastpt.get_FPT_bias()
        return structs.FPTbias.tab

    def ia_tables(self) -> np.array:
        from pycosmolike._translated.cosmolike import structs
        from pycosmolike._translated.cosmolike import pt_cfastpt
        pt_cfastpt.get_FPT_IA()
        return structs.FPTIA.tab

    def set_python_tables(self, ia: tuple, bias: tuple) -> None:
        """Install a point's one-loop tables from Python's FAST-PT (`tracers.IA_code` 1), as cocoa_roman_real's
        likelihood passes them: `ia` = (FPTIA, k_cut), a 12 x N array with k in h/Mpc in row -2; `bias` = (FPTbias,
        sigma4), an 8 x N array on the same k grid.

        Explained in: pycosmolike/cosmology/one_loop.py#OneLoop.
        Corresponds to: cosmolike/generic_interface.cpp#cosmolike_interface::set_IA_PS,
        cosmolike/generic_interface.cpp#cosmolike_interface::set_bias_PS.
        """
        from pycosmolike._translated.cosmolike import generic_interface as gi
        (fptia, kcut), (fptbias, sigma4) = ia, bias
        fptia, fptbias = np.asarray(fptia, dtype=float), np.asarray(fptbias, dtype=float)
        if (fptia.ndim != 2 or fptbias.ndim != 2 or fptia.shape[0] != 12 or fptbias.shape[0] != 8
                or fptbias.shape[1] != fptia.shape[1]):
            raise ValueError(f"OneLoop.set_python_tables: tables of shapes {fptia.shape} and {fptbias.shape} (expected "
                             "12 x N and 8 x N)")
        kmin, kmax, n = float(fptia[-2, 0]), float(fptia[-2, -1]), len(fptia[0])
        gi.set_IA_PS(fptia.flatten(order="C"), kmin, kmax, float(kcut), n)
        gi.set_bias_PS(fptbias.flatten(order="C"), kmin, kmax, float(kcut), float(sigma4), n)
