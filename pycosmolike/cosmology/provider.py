"""The providers of the cosmology's tables.

Classes
-------
Provider : Base class of the providers of the cosmology's tables.
TablesProvider : The tables as the likelihood hands them over (from CAMB through Cobaya).

"""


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
