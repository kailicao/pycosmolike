"""The covariance's numerical accuracy, resolved from a project's base controls and one overall boost, and the
halo-mass panels of its integrals.

Functions
---------
covariance_accuracy : The resolved accuracy settings: multipole cutoffs, table grids, and quadrature rules.
halo_mass_edges : The default panels of the matter-halo integrals in ln M.

Notes
-----
Outside the mapped code, these correspond to `covariance_accuracy` (`cosmolike_notebook_utils/covariance/accuracy.py`)
and `halo_mass_edges` (`cosmolike_notebook_utils/covariance/halo.py`) of cocoa-cosmolike-core, whose docstrings give
each control's meaning; the operations are the same, so that the settings are the same bit for bit
(tests/roman_configuration.py).

"""

import numpy as np


def covariance_accuracy(accuracy_boost=1, *, ell_max=100000, mask_ell_max=32768, ng_ell_intervals=127,
                        non_gaussian_accuracyboost=1, window_accuracyboost=1, response_step=0.00005,
                        core_accuracyboost=1, power_accuracyboost=8, integration_accuracy=0, nonlimber_lmax=1000,
                        nonlimber_accuracyboost=1) -> dict:
    """Resolve a project's base accuracy controls and one overall refinement.

    Parameters
    ----------
    accuracy_boost : int, default: 1
        1, 2, 4, or 8: refines the tables and the multipole cutoffs, never the measured bins or the quadrature rules.
    ell_max, mask_ell_max, ng_ell_intervals, nonlimber_lmax
        The base cutoffs of the real-space signal, the footprint's spectrum, and the non-Limber correction, and the
        intervals in ln(ell + 1/2) of the non-Gaussian table.
    non_gaussian_accuracyboost, window_accuracyboost, core_accuracyboost, power_accuracyboost, nonlimber_accuracyboost
        Positive integers multiplying the boost for one table each (the last one 1, 2, 4, or 8).
    integration_accuracy : int, default: 0
        0 to 7: the GSL rule of 96 to 8192 nodes per panel.
    response_step : float, default: 0.00005
        The half-width in ln k of the centered derivative, divided by the boost.

    Returns
    -------
    dict
        The resolved settings, with `accuracy_boost` as an int and `accuracy_parameters`, the unboosted inputs.

    Raises
    ------
    ValueError
        A boost, a factor, a count, or a level outside its range, `ell_max` below 3, or a step that is not positive.
    """
    if isinstance(accuracy_boost, (bool, np.bool_)) or not isinstance(
        accuracy_boost, (int, float, np.integer, np.floating)
    ) or accuracy_boost not in (1, 2, 4, 8):
        raise ValueError("accuracy_boost must be one of the integers 1, 2, 4, 8")
    internal = {
        "non_gaussian_accuracyboost": non_gaussian_accuracyboost,
        "window_accuracyboost": window_accuracyboost,
        "core_accuracyboost": core_accuracyboost,
        "power_accuracyboost": power_accuracyboost,
        "nonlimber_accuracyboost": nonlimber_accuracyboost,
    }
    for name, value in internal.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ) or not np.isfinite(value) or value < 1 or value != int(value):
            raise ValueError(f"{name} must be a positive integer")
        internal[name] = int(value)
    if nonlimber_accuracyboost not in (1, 2, 4, 8):
        raise ValueError("nonlimber_accuracyboost must be 1, 2, 4 or 8")
    if (isinstance(nonlimber_lmax, (bool, np.bool_))
            or not isinstance(nonlimber_lmax, (int, np.integer))
            or nonlimber_lmax < 2):
        raise ValueError("nonlimber_lmax must be an integer >= 2")
    if isinstance(integration_accuracy, (bool, np.bool_)) or not isinstance(
        integration_accuracy, (int, np.integer)
    ) or integration_accuracy not in (0, 1, 2, 3, 4, 5, 6, 7):
        raise ValueError("integration_accuracy must be an integer from 0 to 7")
    for name, value in (("ell_max", ell_max), ("mask_ell_max", mask_ell_max), ("ng_ell_intervals", ng_ell_intervals)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if ell_max < 3 or not np.isfinite(response_step) or response_step <= 0:
        raise ValueError("ell_max must exceed two and response_step must be positive")

    boost = int(accuracy_boost)
    intervals = int(ng_ell_intervals*non_gaussian_accuracyboost)
    # One grid in ln(ell + 1/2) anchored at ell = 2 and the base ell_max (both set exactly): a doubled boost inserts
    # midpoints, and the boosted cutoff appends whole cells.
    span = np.log(ell_max+0.5)-np.log(2.5)
    required_span = np.log(ell_max*boost+0.5)-np.log(2.5)
    base_intervals = int(np.ceil(intervals*required_span/span))
    position = np.arange(base_intervals*boost+1)/(intervals*boost)
    ng_ell = np.exp(np.log(2.5)+span*position)-0.5
    ng_ell[0] = 2.0
    ng_ell[intervals*boost] = float(ell_max)

    parameters = dict(internal)
    parameters.update({
        "ell_max": int(ell_max),
        "mask_ell_max": int(mask_ell_max),
        "ng_ell_intervals": int(ng_ell_intervals),
        "response_step": float(response_step),
        "nonlimber_lmax": int(nonlimber_lmax),
        "integration_accuracy": int(integration_accuracy),
    })
    result = {
        "accuracy_boost": boost,
        "accuracy_parameters": parameters,
        "ell_max": int(ell_max*boost),
        "nonlimber_lmax": int(nonlimber_lmax*boost),
        "nonlimber_nchi": int(4096*nonlimber_accuracyboost*boost+1),
        "mask_ell_max": int(mask_ell_max*boost),
        "ng_ell": ng_ell,
        "nwindow": int(16384*window_accuracyboost*boost+1),
        "tree_npanel": 20+int(integration_accuracy),
        "response_step": response_step/boost,
        "core_accuracyboost": int(core_accuracyboost*boost),
        "power_refinement": int(power_accuracyboost*boost),
        "integration_accuracy": int(integration_accuracy),
    }
    nodes = (96, 128, 256, 512, 1024, 2048, 4096, 8192)[integration_accuracy]
    for name in ("radial_nquad", "angle_nquad", "halo_mass_nquad", "tree_nquad"):
        result[name] = nodes
    return result


def halo_mass_edges() -> np.array:
    """The default panels of the matter-halo integrals: 22 edges in ln(M/[Msun/h]) for 21 panels, from 10^-40 to 10^17
    (eleven four-decade panels below 10^4 for the Wynn extrapolation of I11, two one-decade panels to 10^6, and eight
    equal panels in ln M to 10^17)."""
    tail = np.arange(start=-40.0, stop=4.0, step=4.0)
    lower = np.log(10.0)*np.concatenate((tail, [4.0, 5.0]))
    lower[0] = np.log(1.e-40)  # the C reader's lower boundary
    upper = np.linspace(start=np.log(1.e6), stop=np.log(1.e17), num=9)
    return np.concatenate((lower, upper))
