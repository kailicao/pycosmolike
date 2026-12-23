"""The deflection of light beyond general relativity: a factor Sigma(z) on every lensing efficiency.

Functions
---------
factor : Sigma at scale factors, or None in general relativity.
apply : A table of lensing efficiencies on a uniform grid of scale factors, multiplied by Sigma in place.

Notes
-----
The factor is part of the cosmology (`cosmology.light_deflection`, set by `Cosmology.update` from a provider's table
`light_deflection`, as `cosmology.gravity.GravityProvider` gives it; None by default). Every lensing window,
magnification included, reads an efficiency g(a) from a table that is linear in a, so the factor enters there once.
"""

import numpy as np


def factor(a: np.array) -> "np.array | None":
    """Sigma at the scale factors `a`, linear in a between the table's nodes and held outside; None without one."""
    from pycosmolike._translated.cosmolike import structs
    table = structs.cosmology.light_deflection
    return None if table is None else np.interp(a, table[0], table[1])


def apply(table: np.array, a_first: float, a_last: float) -> None:
    """Multiply `table` [nbin][na], on a uniform grid from a_first to a_last, by Sigma, in place."""
    sigma = factor(np.linspace(a_first, a_last, np.shape(table)[-1]))
    if sigma is not None:
        table *= sigma
