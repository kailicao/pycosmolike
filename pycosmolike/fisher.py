"""Fisher forecasts: derivatives of the data vector and of the covariance, the Fisher matrix, and figures of merit.

Functions
---------
derivative : One parameter's derivative of a function of the point (a vector or a matrix), by a scheme.
tune_step : The step search of Cao et al. (2026): the five-point derivative at steps ref.scale/2^s, the best kept.
second_derivatives : The second derivatives of a function of the point, mixed ones included.
planned_derivatives : Every parameter's derivative by a plan of steps (as `tests/params/fisher_dc1_real.json` holds).
forecast_steps : The plan's steps with the galaxy biases' brought into the range where their derivatives are stable.
fisher_matrix : The Fisher matrix of a Gaussian likelihood on the kept entries, with the trace term optional.
invert : The inverse of a symmetric positive matrix through its correlation matrix.
to_sigma8 : Derivatives in A_s turned into derivatives in sigma_8, the others holding sigma_8 fixed.
parameter_shifts : The shift of the best fit caused by a residual of the data vector.
fit_scatter : The scatter of a fit made with one covariance when the data follow another.
best_fit : The parameters that fit a data vector best, priors included, the covariance fixed or updated at each fit.
coordinate_descent : The minimum of any function of the point, one direction at a time, without derivatives.
profile : One parameter's profile, the others fitted at each of its values, and its interval at a level.
dali_chi2 : The chi^2 around the point with the data vector taken to second order (DALI's doublet).
dali_samples : Samples of the posterior with that chi^2.
figures_of_merit : FoM1 and FoM2 of Cao et al. (2026), with Gaussian priors optional.
read_covariance : A covariance file (3, 4, or 10 columns), the Gaussian and non-Gaussian parts apart where it has them.

Classes
-------
DataVectorFunction : The data vector as a function of the point: a `Model` and a provider of tables.
CovarianceFunction : The covariance as a function of the point: a covariance of the data vector's model.
CovarianceExpansion : The covariance, or its inverse, expanded around a point to first or second order.

Notes
-----
For a Gaussian likelihood with mean mu(p) and covariance C(p), the Fisher matrix is
F_ij = d_i mu^T C^-1 d_j mu + (1/2) tr(C^-1 d_i C C^-1 d_j C) (Tegmark, Taylor & Heavens 1997, Eq. 15); the second
term, the trace term, needs the covariance's derivatives (`CovarianceFunction`), and is left out when none are given,
as in Cao et al. (2026), whose Section "Fisher Information Analysis" takes the covariance as fixed.

The derivatives' schemes (`derivative`): "five-point", the stencil (f(-2h) - 8 f(-h) + 8 f(h) - f(2h))/(12 h);
"regression", the least-squares slope over the five points 0, +-h, +-2h (the scheme Cao et al. 2026 used for the
cosmological parameters, in their published code `cocoa_dvviz.py`, `DVDeriv.five_point_derivative`); and "fit", the
least-squares slope over `npoints` equally spaced points across +-h, which reproduces the paper's derivatives in A_s
and n_s with 17 points and h = the challenge's `ref.scale` (the reproduction of Nov 20, 2026; the paper: "a linear fit
to each element ... within a relatively large domain of A_s or n_s").

The figures of merit follow the paper's code (`cocoa_fisher.py`, `FisherCase.explore_subcase`): with sigma_8 in place
of A_s, FoM1 = 1/sigma^2(sigma_8) and FoM2 = 1/sqrt(det Cov(sigma_8, Omega_m)), each marginalized over the other
parameters, the inverse taken through the correlation matrix (`invert`).
"""

import re

import numpy as np

from pycosmolike.cosmology import gravity

SCHEMES = ("five-point", "regression", "fit")


def _evaluate(f, params: dict, name: str, offsets: np.array, h: float) -> list:
    """f at the point with `name` moved by each offset times h."""
    out = []
    for k in offsets:
        p = dict(params)
        p[name] = params[name] + k*h
        out.append(np.asarray(f(p), dtype=float))
    return out


def derivative(f, params: dict, name: str, h: float, scheme: str = "five-point", npoints: int = 17,
               center: np.array = None) -> np.array:
    """The derivative of f (a function of the point that returns an array) in one parameter.

    Parameters
    ----------
    f : callable
        f(params) -> array (a data vector, a covariance).
    params : dict
        The point.
    name : str
        The parameter.
    h : float
        The step (for "fit", the half-width of the points' range).
    scheme : str, default: "five-point"
        "five-point", "regression", or "fit" (`SCHEMES`; the module's Notes).
    npoints : int, default: 17
        The points of "fit" (odd, so that the point itself is one).
    center : np.array, optional
        f at the point, if already computed ("regression" and "fit" use it; it is computed otherwise).

    Returns
    -------
    np.array
        The derivative, of f's shape.
    """
    if not h > 0:
        raise ValueError(f"derivative: the step must be positive ({h})")
    if scheme == "five-point":
        m2, m1, p1, p2 = _evaluate(f, params, name, (-2, -1, 1, 2), h)
        return (m2 - 8*m1 + 8*p1 - p2)/(12*h)
    if scheme == "regression":
        offsets = np.arange(-2, 3)
    elif scheme == "fit":
        if npoints < 3 or npoints % 2 == 0:
            raise ValueError("derivative: 'fit' needs an odd number of points, at least 3")
        offsets = np.linspace(-1.0, 1.0, npoints)
    else:
        raise ValueError(f"derivative: scheme {scheme!r} (known: {', '.join(SCHEMES)})")
    others = [k for k in offsets if k != 0]
    values = dict(zip(others, _evaluate(f, params, name, others, h)))
    values[0.0] = np.asarray(f(params) if center is None else center, dtype=float)
    x = offsets*h
    y = np.array([values[0.0 if k == 0 else k] for k in offsets])
    xm = x - x.mean()
    return np.tensordot(xm, y - y.mean(axis=0), axes=(0, 0))/np.sum(xm*xm)


def second_derivatives(f, params: dict, steps: dict, center: np.array = None) -> dict:
    """The second derivatives of f (a function of the point that returns an array) in every pair of parameters.

    Parameters
    ----------
    f : callable
        f(params) -> array (a data vector, a covariance).
    params : dict
        The point.
    steps : dict
        Parameter -> step. A second derivative divides by the step squared, so it calls for a wider step than the
        first derivative does.
    center : np.array, optional
        f at the point, if already computed.

    Returns
    -------
    dict
        (name, other) -> the second derivative, one entry per pair, in the order of `steps`.

    Notes
    -----
    In one parameter, the five-point stencil (-f(-2h) + 16 f(-h) - 30 f(0) + 16 f(h) - f(2h))/(12 h^2), with an error
    of order h^4; in two, the four corners (f(+,+) - f(+,-) - f(-,+) + f(-,-))/(4 h k), with one of order h^2 and k^2.
    For n parameters, 4n + 2n(n - 1) evaluations, and one at the point.
    """
    for name, h in steps.items():
        if not h > 0:
            raise ValueError(f"steps: {name}'s must be positive ({h})")
    f0 = np.asarray(f(params) if center is None else center, dtype=float)
    names, out = list(steps), {}
    for i, a in enumerate(names):
        h = steps[a]
        m2, m1, p1, p2 = _evaluate(f, params, a, (-2, -1, 1, 2), h)
        out[a, a] = (-m2 + 16*m1 - 30*f0 + 16*p1 - p2)/(12*h*h)
        for b in names[i + 1:]:
            lower, upper = (_evaluate(f, dict(params, **{a: params[a] + side*h}), b, (-1, 1), steps[b])
                            for side in (-1, 1))
            out[a, b] = (upper[1] - upper[0] - lower[1] + lower[0])/(4*h*steps[b])
    return out


def tune_step(f, params: dict, name: str, scale: float, scheme: str = "five-point", tolerance: float = 1e-6,
              shrinks=range(2, 32, 2)) -> tuple:
    """The step search of Cao et al. (2026) (their published code `cocoa_dvviz.py`, `DVDeriv.compute_derivatives`):
    the derivative at h = scale, and, if its quality |d - d'|/|d| (d' the mean of the four successive differences of
    the five points, per step) exceeds the tolerance, at h = scale/2^s for each s of `shrinks`, the best kept.

    Returns
    -------
    tuple
        (derivative, h, quality, {s: quality}).

    Notes
    -----
    The reproduction of Nov 20, 2026 found that this search picks steps of 3e-9 and 6e-10 of the parameter for A_s
    and n_s in real space, where the quality test passes on rounding noise, and that the paper's own derivatives in
    A_s and n_s were not made by it but by a 17-point fit (`derivative`'s "fit"): the search is kept for the other
    parameters and as an option, not as the default for the cosmological ones.
    """
    def at(s):
        h = scale/2.0**s
        v = _evaluate(f, params, name, (-2, -1, 0, 1, 2), h)
        if scheme == "five-point":
            d = (v[0] - 8*v[1] + 8*v[3] - v[4])/12
        else:
            k = np.arange(-2, 3, dtype=float)
            d = np.tensordot(k, np.array(v) - np.mean(v, axis=0), axes=(0, 0))/np.sum(k*k)
        mean_difference = np.mean(np.diff(np.array(v), axis=0), axis=0)
        return d/h, h, float(np.linalg.norm(d - mean_difference)/np.linalg.norm(d))

    d, h, q = at(0)
    qualities = {0: q}
    if q > tolerance:
        for s in shrinks:
            d2, h2, q2 = at(s)
            qualities[s] = q2
            if q2 < q:
                d, h, q = d2, h2, q2
    return d, h, q, qualities


def invert(matrix: np.array) -> np.array:
    """The inverse of a symmetric positive matrix through its correlation matrix (`cocoa_fisher.py`'s
    `invert_matrix`): C^-1 = S^-1 R^-1 S^-1 with S the standard deviations and R the correlation matrix."""
    std = np.sqrt(np.diag(matrix))
    return np.linalg.inv(matrix/np.outer(std, std))/np.outer(std, std)


def fisher_matrix(derivatives: dict, covariance: np.array, names: list = None, keep: np.array = None,
                  covariance_derivatives: dict = None) -> tuple:
    """The Fisher matrix of a Gaussian likelihood on the kept entries.

    Parameters
    ----------
    derivatives : dict
        Parameter -> the data vector's derivative (the full vector).
    covariance : np.array
        The covariance of the full vector (a fixed input: the challenge's file through `read_covariance`, or
        `Covariance.compute`'s total).
    names : list, optional
        The parameters, in the matrix's order; by default `derivatives`' order.
    keep : np.array, optional
        The kept entries (a boolean mask or indices; DC1's mask, say); all by default.
    covariance_derivatives : dict, optional
        Parameter -> the covariance's derivative (full); with it, the trace term
        (1/2) tr(C^-1 d_i C C^-1 d_j C) is added for every pair of parameters it holds (0 for the others).

    Returns
    -------
    tuple
        (F, names): the Fisher matrix, and its parameters' names.
    """
    names = list(derivatives) if names is None else list(names)
    n = len(covariance)
    sel = _kept(keep, n)
    C = covariance[np.ix_(sel, sel)]
    inv = invert(C)
    D = np.array([np.asarray(derivatives[p])[sel] for p in names])
    F = D @ inv @ D.T
    if covariance_derivatives:
        M = {p: inv @ np.asarray(covariance_derivatives[p])[np.ix_(sel, sel)] for p in names
             if p in covariance_derivatives}
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if a in M and b in M and j >= i:
                    t = 0.5*np.sum(M[a]*M[b].T)
                    F[i, j] += t
                    if i != j:
                        F[j, i] += t
    return 0.5*(F + F.T), names


BIAS_NAME = re.compile(r".*B1_\d+")  # The linear galaxy biases' names, <prefix>B1_<i>.
BIAS_STEP_RANGE = (1e-4, 5e-3)  # Where the biases' five-point derivatives are stable (docs/checks/fisher.md).


def forecast_steps(plan: dict) -> dict:
    """The plan's steps (`plan["steps"]`, s for the step ref_scale/2^s) for pycosmolike's own forecasts: each
    galaxy bias's step halved until it lies in BIAS_STEP_RANGE, where the derivatives are stable to 1e-8 of an error
    bar (`dev/step_stability.py`). The paper's steps for biases 2 to 5 (0.0375 to 0.15) lie where the non-Limber
    early stop of `C_cl_tomo` moves the derivatives by up to 0.025 error bars per `ref_scale`; those of biases 7 and 8
    (0.025 and 0.1), stable at DC1's point, are brought into the range too, so that one rule holds at every point.
    The other parameters keep the plan's steps; a reproduction of Cao et al. (2026) takes `plan["steps"]` as it is.

    Parameters
    ----------
    plan : dict
        A plan with `ref_scale` and `steps` (as `tests/params/fisher_dc1_real.json`).

    Returns
    -------
    dict
        Name -> s, for a step of ref_scale/2^s, or "fit17", as `planned_derivatives` takes them, in the plan's order.

    """

    low, high = BIAS_STEP_RANGE
    steps = dict(plan["steps"])
    for name, step in steps.items():
        if not BIAS_NAME.fullmatch(name) or step == "fit17":
            continue
        shrink = int(step)
        while plan["ref_scale"][name]/2.0**shrink > high:
            shrink += 1
        if plan["ref_scale"][name]/2.0**shrink < low:
            raise ValueError(f"ref_scale: {name}'s admits no step in {BIAS_STEP_RANGE} (forecast_steps)")
        steps[name] = shrink
    return steps


def planned_derivatives(f, point: dict, ref_scale: dict, steps: dict, regression: tuple = (),
                        center: np.array = None) -> dict:
    """Every parameter's derivative by a plan of steps, as Cao et al. (2026) took them: a step "fit17" is the 17-point
    fit across +-`ref_scale` (scheme "fit"); an integer s, the step ref_scale/2^s, by "regression" for the names in
    `regression` (the paper's cosmological parameters) and by "five-point" for the others.

    Parameters
    ----------
    f : callable
        f(params) -> array.
    point : dict
    ref_scale, steps : dict
        Per parameter, in the order the derivatives are wanted.
    regression : tuple of str, default: ()
    center : np.array, optional
        f(point), if already computed.

    Returns
    -------
    dict
        Name -> derivative.
    """
    center = f(point) if center is None else center
    out = {}
    for name, step in steps.items():
        scale = ref_scale[name]
        if step == "fit17":
            out[name] = derivative(f, point, name, scale, scheme="fit", npoints=17, center=center)
        elif name in regression:
            out[name] = derivative(f, point, name, scale/2.0**int(step), scheme="regression", center=center)
        else:
            out[name] = derivative(f, point, name, scale/2.0**int(step), scheme="five-point")
    return out


def to_sigma8(derivatives: dict, dsigma8: dict, amplitude: str = "As_1e9") -> dict:
    """Derivatives with sigma_8 in place of A_s (`cocoa_fisher.py`'s `switch_to_sigma8`): d/dsigma_8 =
    (d/dA_s)/(dsigma_8/dA_s), and every other cosmological parameter's derivative taken at fixed sigma_8,
    d/dp - d/dsigma_8 dsigma_8/dp.

    Parameters
    ----------
    derivatives : dict
        Parameter -> derivative (A_s's under `amplitude`).
    dsigma8 : dict
        dsigma_8/dp for A_s and each cosmological parameter it depends on (the paper: a linear regression of CAMB's
        sigma_8 over 17 points across +-ref.scale).
    amplitude : str, default: "As_1e9"

    Returns
    -------
    dict
        The derivatives, with "sigma8" first in place of `amplitude`.
    """
    out = {"sigma8": np.asarray(derivatives[amplitude])/dsigma8[amplitude]}
    for p, d in derivatives.items():
        if p == amplitude:
            continue
        out[p] = np.asarray(d) - out["sigma8"]*dsigma8[p] if p in dsigma8 else d
    return out


def _kept(keep: np.array, n: int) -> np.array:
    """The kept entries' indices: all of them, those of a mask (booleans, or n zeros and ones, as a likelihood's
    `mask`), or the indices given."""
    if keep is None:
        return np.arange(n)
    keep = np.asarray(keep)
    if keep.dtype == bool and keep.shape != (n,):
        raise ValueError(f"keep: a mask of shape {keep.shape} for {n} entries")
    if keep.dtype == bool or (keep.shape == (n,) and n > 1 and np.all((keep == 0) | (keep == 1))):
        if keep.dtype != bool and n == 2 and keep[0] != keep[1]:
            raise ValueError("keep: a mask or two indices? Give a mask of two entries as booleans")
        return np.flatnonzero(keep)
    if np.unique(keep).size != keep.size:
        raise ValueError("keep: an index given twice (a mask has one value per entry)")
    return keep


def _estimator(derivatives: dict, covariance: np.array, names: list, keep: np.array, priors: np.array) -> tuple:
    """The linear fit under a covariance: (A, G^-1) with A = G^-1 M^T C^-1 [nparam][nkept], which takes a residual to
    the best fit's shift, and G = M^T C^-1 M + priors."""
    sel = _kept(keep, len(covariance))
    M = np.array([np.asarray(derivatives[p])[sel] for p in names])
    weighted = M @ invert(np.asarray(covariance)[np.ix_(sel, sel)])
    F = weighted @ M.T
    inverse = invert(0.5*(F + F.T) + (0.0 if priors is None else priors))
    return inverse @ weighted, inverse


def parameter_shifts(derivatives: dict, covariance: np.array, residual: np.array, names: list = None,
                     keep: np.array = None, priors: np.array = None) -> dict:
    """The shift of the best fit caused by a residual of the data vector the model does not hold, to first order:
    dp = (M^T C^-1 M + P)^-1 M^T C^-1 r, with M the derivatives, C the covariance the fit uses, P the priors' Fisher
    matrix (their centers at the point), and r the residual (data minus model at the point).

    Parameters
    ----------
    derivatives : dict
        Parameter -> the data vector's derivative (the full vector).
    covariance : np.array
        The covariance the fit uses (full).
    residual : np.array
        The residual (the full vector): a systematic effect, or another model's vector minus this one's.
    names : list, optional
        The parameters fitted; by default `derivatives`' order.
    keep : np.array, optional
        The kept entries (a boolean mask or indices); all by default.
    priors : np.array, optional
        The priors' Fisher matrix, in `names`' order.

    Returns
    -------
    dict
        `shift` and `error` (parameter -> value: the shift, and the 1-sigma error the fit reports), `chi2` (the
        residual's chi^2 at the point), and `chi2_left` (what the best fit leaves of it, the priors' term included).
    """
    names = list(derivatives) if names is None else list(names)
    A, inverse = _estimator(derivatives, covariance, names, keep, priors)
    sel = _kept(keep, len(covariance))
    r = np.asarray(residual)[sel]
    shift = A @ r
    inv = invert(np.asarray(covariance)[np.ix_(sel, sel)])
    left = r - np.array([np.asarray(derivatives[p])[sel] for p in names]).T @ shift
    prior_term = 0.0 if priors is None else shift @ priors @ shift
    return {"shift": dict(zip(names, shift)), "error": dict(zip(names, np.sqrt(np.diag(inverse)))),
            "chi2": float(r @ inv @ r), "chi2_left": float(left @ inv @ left + prior_term)}


def fit_scatter(derivatives: dict, used: np.array, true: np.array, names: list = None, keep: np.array = None,
                priors: np.array = None) -> dict:
    """What a fit loses by using one covariance (`used`, C0) when the data's scatter is another (`true`, Ct).

    With A0 and At the two fits' linear estimators (`_estimator`), the best fit under C0 scatters about the one under
    Ct, the same data and the same priors, with the covariance (A0 - At) Ct (A0 - At)^T, plus the priors' own part,
    (G0^-1 - Gt^-1) P (G0^-1 - Gt^-1). Since the fit under Ct has the least variance, that equals the variance of the
    fit under C0 less Gt^-1: without priors, F0^-1 M^T C0^-1 Ct C0^-1 M F0^-1 - Ft^-1.

    Parameters
    ----------
    derivatives, names, keep, priors
        As `parameter_shifts` takes them.
    used, true : np.array
        The covariance the fit uses, and the data's (full).

    Returns
    -------
    dict
        `scatter` (the covariance matrix of the difference of the two best fits), and, parameter -> value: `error_true`
        (the 1-sigma error under Ct), `error_reported` (the error a fit under C0 reports), `error_actual` (the scatter
        a fit under C0 has), and `scatter_over_error` (the square root of `scatter`'s diagonal over `error_true`).
    """
    names = list(derivatives) if names is None else list(names)
    A0, G0 = _estimator(derivatives, used, names, keep, priors)
    At, Gt = _estimator(derivatives, true, names, keep, priors)
    sel = _kept(keep, len(true))
    difference = A0 - At
    scatter = difference @ np.asarray(true)[np.ix_(sel, sel)] @ difference.T
    if priors is not None:
        scatter = scatter + (G0 - Gt) @ priors @ (G0 - Gt)
    error = np.sqrt(np.diag(Gt))
    spread = np.sqrt(np.diag(scatter))
    return {"scatter": scatter, "error_true": dict(zip(names, error)),
            "error_reported": dict(zip(names, np.sqrt(np.diag(G0)))),
            "error_actual": dict(zip(names, np.sqrt(np.diag(Gt) + np.diag(scatter)))),
            "scatter_over_error": dict(zip(names, spread/error))}


def best_fit(f, start: dict, steps: dict, data: np.array, covariance, keep: np.array = None, priors: dict = None,
             tolerance: float = 1e-2, max_iterations: int = 20, derivatives: dict = None,
             log_determinant: bool = False, covariance_steps: dict = None, decrease: float = 0.0) -> dict:
    """The parameters that minimize chi^2 = (d - f(p))^T C^-1 (d - f(p)) + sum ((p - c)/s)^2, the priors' term, by
    Gauss-Newton steps, each halved while it raises the chi^2.

    Parameters
    ----------
    f : callable
        f(params) -> the data vector (`DataVectorFunction`).
    start : dict
        The point to start from; the parameters not in `steps` stay there.
    steps : dict
        Parameter fitted -> the step of its derivative (`derivative`, five points).
    data : np.array
        The measured vector (full).
    covariance : np.array or callable
        A fixed covariance; or covariance(params) -> the covariance, taken at each iteration's point: the iterated
        treatment, whose fixed point uses the covariance at the best fit itself. No ln det C is added, unless
        `log_determinant` asks for it.
    keep : np.array, optional
        The kept entries (a boolean mask or indices); all by default.
    priors : dict, optional
        Parameter -> (center, width) of a Gaussian prior, among those fitted.
    tolerance : float, default: 1e-2
        Stop when a whole step moves every parameter by less than this fraction of its error.
    max_iterations : int, default: 20
    derivatives : dict, optional
        Parameter -> the data vector's derivative, held on the way (fewer vectors); once the steps with them are
        small, the derivatives are taken at each point as by default, since held ones stop beside the minimum.
    log_determinant : bool, default: False
        With a covariance that is a function of the point: minimize chi^2 + ln det C(p), C(p) followed on the way, the
        likelihood of `VaryingCovarianceLikelihood`, by steps of the expected curvature, the trace term included.
    covariance_steps : dict, optional
        With `log_determinant`, parameter -> the step of the covariance's derivative, for the fitted parameters that
        the covariance depends on; by default, `steps`.
    decrease : float, default: 0
        Stop also when a whole step is expected to lower the sum by less than this, however far it moves the
        parameters: The vector's numerical noise can hide such a step (Notes).

    Returns
    -------
    dict
        `params` (the whole point), `error` (parameter -> its marginalized 1-sigma error there), `chi2` (the data's
        term), `chi2_priors`, and `log_determinant` (0 where it is not asked for), whose sum is the least value found,
        `iterations`, `converged`, `last_step` (the largest move of the last whole step, in
        errors: how near a fit that stopped without converging is, when the vector's numerical noise hides a further
        descent), `expected_decrease` (how much that step was to lower the sum), and `history` (the points visited, the
        start first).

    Notes
    -----
    The minimum is a local one, and the errors are the linear model's: a likelihood far from Gaussian needs a sampler.

    The data vector jumps a little as the parameters move, by up to 0.04 in the root of the chi^2 for DC1's real-space
    vector, where its non-Limber sums go over to Limber and where the n(z) table cuts off a source bin. The settings
    `accuracy.nonlimber_tolerance: 0` and an `accuracy.source_edge` a little below the table's top (3.99 for DC1)
    make it smooth (docs/checks/fisher.md); without them, a `decrease` of 0.01 ends a fit that has nothing left to gain.
    """
    names = list(steps)
    priors = {} if priors is None else dict(priors)
    if set(priors) - set(names):
        raise ValueError(f"priors: {sorted(set(priors) - set(names))} are not fitted")
    if derivatives is not None and set(names) - set(derivatives):
        raise ValueError(f"derivatives: {sorted(set(names) - set(derivatives))} missing")
    data = np.asarray(data, dtype=float)
    sel = _kept(keep, len(data))
    width = np.array([1.0/priors[p][1]**2 if p in priors else 0.0 for p in names])
    center = np.array([priors[p][0] if p in priors else 0.0 for p in names])

    if log_determinant and not callable(covariance):
        raise ValueError("log_determinant: the covariance is fixed; give it as a function of the point")
    if covariance_steps is not None and not log_determinant:
        raise ValueError("covariance_steps: for log_determinant only")
    moving = [p for p in (steps if covariance_steps is None else covariance_steps) if p in names]
    widths = steps if covariance_steps is None else covariance_steps

    def at(x):
        return dict(start, **dict(zip(names, x)))

    def matrices(point):
        """The precision, and ln det C where it is asked for."""
        kept = np.asarray(covariance(point) if callable(covariance) else covariance)[np.ix_(sel, sel)]
        if not log_determinant:
            return invert(kept), 0.0
        sign, logdet = np.linalg.slogdet(kept/np.sqrt(np.outer(np.diag(kept), np.diag(kept))))
        return invert(kept), logdet + float(np.sum(np.log(np.diag(kept)))) if sign > 0 else np.nan

    def terms(x, given):
        """The residual, the terms of the sum that is minimized, and the matrices they were taken with."""
        used = matrices(at(x)) if log_determinant or given is None else given
        residual = data[sel] - np.asarray(f(at(x)))[sel]
        return residual, float(residual @ used[0] @ residual), float(width @ (x - center)**2), used

    x = np.array([float(start[p]) for p in names])
    if not names:  # Nothing to fit: the terms at the point (a one-parameter `profile`).
        now = terms(x, None)
        return {"params": at(x), "error": {}, "chi2": now[1], "chi2_priors": 0.0, "log_determinant": now[3][1],
                "iterations": 0, "converged": True, "last_step": 0.0, "expected_decrease": 0.0, "history": [{}]}
    history, now = [dict(zip(names, x))], None
    converged = False
    for iteration in range(1, max_iterations + 1):
        point = at(x)
        if now is None or (callable(covariance) and not log_determinant):
            now = terms(x, None)
        residual, data_term, prior_term, used = now
        precision, logdet = used
        slopes = derivatives if derivatives is not None else {p: derivative(f, point, p, steps[p]) for p in names}
        M = np.array([np.asarray(slopes[p])[sel] for p in names])
        curvature = M @ precision @ M.T + np.diag(width)
        weighted = precision @ residual
        gradient = M @ weighted - width*(x - center)
        if log_determinant:
            change = {p: derivative(covariance, point, p, widths[p])[np.ix_(sel, sel)] for p in moving}
            half = {p: precision @ change[p] for p in moving}
            for p in moving:
                gradient[names.index(p)] += 0.5*(weighted @ change[p] @ weighted - np.trace(half[p]))
                for q in moving:
                    curvature[names.index(p), names.index(q)] += 0.5*np.sum(half[p]*half[q].T)
        inverse = invert(0.5*(curvature + curvature.T))
        error = np.sqrt(np.diag(inverse))
        step = inverse @ gradient
        last_step = float(np.max(np.abs(step)/error))
        expected = float(step @ gradient)
        small = last_step < tolerance or expected < decrease
        scale, moved = 1.0, terms(x + step, used)
        least = data_term + prior_term + logdet
        # The rounding allowed is that of the terms, whose sum may be near zero. A NaN is halved too.
        slack = 1e-12*(data_term + prior_term + abs(logdet))
        while not moved[1] + moved[2] + moved[3][1] <= least + slack:
            scale *= 0.5
            if scale < 1e-3:
                break
            moved = terms(x + scale*step, used)
        if scale >= 1e-3:
            x, now = x + scale*step, moved
            history.append(dict(zip(names, x)))
        if derivatives is not None and (small or scale < 1e-3):
            derivatives = None
            continue
        if small or scale < 1e-3:
            converged = small
            break
    return {"params": at(x), "error": dict(zip(names, error)), "chi2": now[1], "chi2_priors": now[2],
            "log_determinant": now[3][1], "iterations": iteration, "converged": converged, "last_step": last_step,
            "expected_decrease": expected, "history": history}


def coordinate_descent(objective, start: dict, widths: dict, components: np.array = None, bounds: dict = None,
                       tolerance: float = 1e-3, max_sweeps: int = 50, smallest: float = 1e-3) -> dict:
    """The parameters that minimize a function of the point, one direction at a time: each parameter in turn, then,
    where `components` is given, the principal components of the parameters' covariance, along which a likelihood with
    strong degeneracies is not a narrow valley. Unlike `best_fit`, it needs no derivatives and no form of the
    likelihood.

    Along each direction, the function is taken at the point and at one width on both sides; a parabola through the
    three gives the next try, at most two widths away, and the least of the four is kept. The width of a direction then
    follows its last move, growing or shrinking by at most a factor of 4.

    Parameters
    ----------
    objective : callable
        objective(params) -> the value to minimize, such as chi^2 with the priors' terms; a value that is not finite
        counts as infinitely high.
    start : dict
        The point to start from; the parameters not in `widths` stay there.
    widths : dict
        Parameter -> its first width, about its 1-sigma error; the order is that of the sweep, so that parameters that
        are cheap to move may come first.
    components : np.array, shape: `(nparam, nparam)`, optional
        A covariance of the parameters in `widths`' order, such as the inverse of a Fisher matrix with its priors.
    bounds : dict, optional
        Parameter -> (lowest, highest); points outside are not computed.
    tolerance : float, default: 1e-3
        Stop when two sweeps in a row each lower the value by less than this.
    max_sweeps : int, default: 50
    smallest : float, default: 1e-3
        The least width of a direction, over its first.

    Returns
    -------
    dict
        `params` (the whole point), `value`, `sweeps`, `evaluations`, `converged`, and `history` (the value after each
        sweep, the start's first).

    Notes
    -----
    The minimum is a local one. Between correlated parameters the sweeps over the parameters alone creep, and a small
    change in a sweep is then not a small distance to the minimum: `components` is the remedy.
    """
    names = list(widths)
    first = np.array([float(widths[p]) for p in names])
    if not names or np.any(first <= 0) or not np.all(np.isfinite(first)):
        raise ValueError("coordinate_descent: a positive width for each parameter")
    bounds = {} if bounds is None else dict(bounds)
    if set(bounds) - set(names):
        raise ValueError(f"bounds: {sorted(set(bounds) - set(names))} are not moved")
    low, high = (np.array([float(bounds[p][side]) if p in bounds else sign*np.inf for p in names])
                 for side, sign in ((0, -1), (1, 1)))
    directions = np.diag(first)
    if components is not None:
        components = np.asarray(components, dtype=float)
        if components.shape != (len(names), len(names)):
            raise ValueError(f"components: a covariance of the {len(names)} parameters, in widths' order")
        scale = np.sqrt(np.diag(components))
        values, vectors = np.linalg.eigh(components/np.outer(scale, scale))
        if values[0] <= 0:
            raise ValueError("components: not positive definite")
        directions = np.vstack((directions, (vectors*np.sqrt(values)).T*scale))
    count = 0

    def at(x):
        nonlocal count
        if np.any(x < low) or np.any(x > high):
            return np.inf
        count += 1
        value = float(objective(dict(start, **dict(zip(names, map(float, x))))))
        return value if np.isfinite(value) else np.inf

    x = np.array([float(start[p]) for p in names])
    value = at(x)
    if not np.isfinite(value):
        raise ValueError("coordinate_descent: the function is not finite at the start")
    width, history, small = np.ones(len(directions)), [value], 0
    for sweep in range(1, max_sweeps + 1):
        for row, direction in enumerate(directions):
            step = width[row]
            down, up = at(x - step*direction), at(x + step*direction)
            tries = [(value, 0.0), (down, -step), (up, step)]
            bend = down + up - 2*value
            if np.isfinite(bend) and bend > 0:
                move = float(np.clip(0.5*step*(down - up)/bend, -2*step, 2*step))
            else:  # No minimum between the three: on, past the lower side.
                move = 2*step*np.sign(down - up) if down != up else 0.0
            if move != 0.0 and min(abs(move - s) for _, s in tries) > 1e-3*step:
                tries.append((at(x + move*direction), move))
            value, move = min(tries, key=lambda pair: pair[0])
            x = x + move*direction
            width[row] = max(np.clip(2*abs(move), 0.25*step, 4*step), smallest)
        history.append(value)
        small = small + 1 if history[-2] - value < tolerance else 0
        if small == 2:
            break
    return {"params": dict(start, **dict(zip(names, map(float, x)))), "value": value, "sweeps": sweep,
            "evaluations": count, "converged": small == 2, "history": history}


def profile(f, name: str, start: dict, steps: dict, data: np.array, covariance, values: np.array = None,
            level: float = None, accuracy: float = 0.02, fit: dict = None, **options) -> dict:
    """One parameter's profile: at each of its values, the least chi^2 (with the priors' term, and ln det C with
    `log_determinant`) over the other parameters, each a `best_fit` of its own; and the interval where the profile
    lies within `level` of its least value.

    Parameters
    ----------
    f, start, steps, data, covariance
        As `best_fit`'s; `name` is among `steps`.
    name : str
        The parameter profiled.
    values : np.array, optional
        Its values at which the profile is computed.
    level : float, optional
        The rise that bounds the interval: 1 for 68.3% and 3.84 for 95% of one parameter, where the likelihood is
        close to Gaussian (Wilks's theorem). Each end is a search of a few fits.
    accuracy : float, default: 0.02
        An end is found when the root of the rise is within this of the root of `level` (in errors).
    fit : dict, optional
        The `best_fit` of every parameter, where it is already made (with the same options).
    **options
        `best_fit`'s: keep, priors, tolerance, max_iterations, derivatives, log_determinant, covariance_steps, decrease.

    Returns
    -------
    dict
        `fit` (the `best_fit` of every parameter), `values`, `rise` (the least value at each, over the fit's), and
        `fits` (parameter's value -> the fit of the others there); with `level`, `interval` (lower, upper).

    Notes
    -----
    A value lies in the interval exactly when its rise is at most `level`, so that a test of coverage needs the rise at
    the truth alone, not the ends. A prior on `name` itself is kept in the profile.
    """
    if name not in steps:
        raise ValueError(f"profile: {name} is not among the steps")
    fit = best_fit(f, start, steps, data, covariance, **options) if fit is None else fit
    priors = dict(options.get("priors") or {})
    own = priors.pop(name, None)
    others = {p: h for p, h in steps.items() if p != name}
    held = dict(options, priors=priors)
    if held.get("covariance_steps"):
        held["covariance_steps"] = {p: h for p, h in held["covariance_steps"].items() if p != name}

    def total(result, value):
        prior = 0.0 if own is None else ((value - own[0])/own[1])**2
        return result["chi2"] + result["chi2_priors"] + result["log_determinant"] + prior

    best = float(fit["params"][name])
    least = fit["chi2"] + fit["chi2_priors"] + fit["log_determinant"]
    fits = {}

    def rise(value):
        value = float(value)
        if value not in fits:
            near = min(fits, key=lambda v: abs(v - value), default=None)  # From the nearest value's fit.
            begin = fit["params"] if near is None or abs(near - value) > abs(best - value) else fits[near]["params"]
            fits[value] = best_fit(f, dict(begin, **{name: value}), others, data, covariance, **held)
        return total(fits[value], value) - least

    values = np.array([] if values is None else values, dtype=float)
    out = {"fit": fit, "values": values, "rise": np.array([rise(v) for v in values]), "fits": fits}
    if level is None:
        return out
    ends = []
    for side in (-1, 1):
        target, inside, x = np.sqrt(level), (best, 0.0), best + side*np.sqrt(level)*fit["error"][name]
        outside = None
        for _ in range(12):
            root = np.sqrt(max(rise(x), 0.0))
            if abs(root - target) < accuracy:
                break
            if root < target:
                inside = (x, root)
            else:
                outside = (x, root)
            if outside is None:  # The root of the rise is close to linear: from the best fit through this point.
                x = best + (x - best)*min(target/max(root, 0.1*target), 2.0)
            else:
                x = inside[0] + (outside[0] - inside[0])*(target - inside[1])/(outside[1] - inside[1])
        else:
            x = np.nan  # Not bounded within the search.
        ends.append(float(x))
    out["interval"] = tuple(ends)
    return out


def _second_order(derivatives: dict, second: dict, covariance: np.array, kept: np.array) -> tuple:
    """The indices i and j of the pairs of `second`, and the matrix R with |R q| = |C^-1/2 change of the vector| for
    q the offsets x followed by the products x_i x_j."""
    index = {name: i for i, name in enumerate(derivatives)}
    rows = [np.asarray(d)[kept] for d in derivatives.values()]
    rows += [np.asarray(d)[kept]*(0.5 if a == b else 1.0) for (a, b), d in second.items()]
    factor = np.linalg.cholesky(np.asarray(covariance)[np.ix_(kept, kept)])
    small = np.linalg.qr(np.linalg.solve(factor, np.array(rows).T), mode="r")
    return (np.array([index[a] for a, _ in second], dtype=int), np.array([index[b] for _, b in second], dtype=int),
            small)


def dali_chi2(offsets: np.array, derivatives: dict, second: dict, covariance: np.array, keep: np.array = None,
              priors: np.array = None) -> np.array:
    """The chi^2 around the point, for data equal to the point's own vector and a fixed covariance, with the data
    vector taken to second order: chi^2 = |sum_i d_i mu x_i + (1/2) sum_ij d_i d_j mu x_i x_j|^2 in C^-1. It is the
    "doublet" of DALI, the derivative approximation for likelihoods of Sellentin, Quartin & Amendola (2014,
    arXiv:1401.6892); without the second derivatives, it is the Fisher matrix's x^T F x.

    Parameters
    ----------
    offsets : np.array
        The parameters' offsets from the point, `(..., nparam)`, in the order of `derivatives`.
    derivatives : dict
        Parameter -> the data vector's derivative.
    second : dict
        (name, other) -> its second derivative (`second_derivatives`); a pair left out counts as 0.
    covariance : np.array
        The data vector's covariance.
    keep : np.array, optional
        The entries used: a boolean mask or indices (all, by default).
    priors : np.array, optional
        A matrix added to F, `(nparam, nparam)`: the priors' chi^2, x^T priors x.

    Returns
    -------
    np.array
        The chi^2 at each offset, `(...)`. It is never negative, whatever the offsets.
    """
    names = list(derivatives)
    x = np.asarray(offsets, dtype=float)
    if x.shape[-1] != len(names):
        raise ValueError(f"offsets: {x.shape[-1]} parameters, where the derivatives have {len(names)}")
    stray = [pair for pair in second if not set(pair) <= set(names)]
    if stray:
        raise ValueError(f"second: {stray[0]} is not a pair of the derivatives' parameters")
    if len({frozenset(pair) for pair in second}) != len(second):
        raise ValueError("second: a pair is given twice, in both orders")
    kept = _kept(keep, np.asarray(derivatives[names[0]]).size)
    first, other, small = _second_order(derivatives, second, covariance, kept)
    change = np.concatenate((x, x[..., first]*x[..., other]), axis=-1) @ small.T
    chi2 = np.sum(change*change, axis=-1)
    return chi2 if priors is None else chi2 + np.einsum("...i,ij,...j->...", x, priors, x)


def dali_samples(derivatives: dict, second: dict, covariance: np.array, keep: np.array = None,
                 priors: np.array = None, walkers: int = 512, steps: int = 6000, burn: float = 0.25, thin: int = 10,
                 seed: int = 0) -> dict:
    """Samples of the posterior exp(-chi^2/2) of `dali_chi2`: what the Fisher matrix's errors become with the data
    vector taken to second order. Where two parameters are degenerate along a curve, as H0 and Omega_b for a 3x2pt
    vector, steps drawn from the inverse Fisher matrix hardly move along it; the walkers move by differences of other
    walkers instead (differential evolution, ter Braak 2006, Statistics and Computing 16, 239), each half by the other
    half's.

    Parameters
    ----------
    derivatives, second, covariance, keep, priors :
        `dali_chi2`'s.
    walkers : int, default: 512
        An even number, well above the number of parameters.
    steps : int, default: 6000
        Of each walker.
    burn : float, default: 0.25
        The fraction of the steps left out at the start.
    thin : int, default: 10
        Every `thin`-th step is kept.
    seed : int, default: 0
        Of the random numbers.

    Returns
    -------
    dict
        `names`; `samples`, the offsets from the point, `(nsample, nparam)`; `chi2` of each; `acceptance`; and
        `halves`, the largest change between the first and the second half of the samples in a mean (in units of the
        parameter's standard deviation) and in a standard deviation (relative): Both are to be small beside what is
        read from the samples.
    """
    names, half = list(derivatives), walkers//2
    count = len(names)
    if walkers % 2 or half <= count:
        raise ValueError(f"walkers: an even number above {2*count} ({walkers})")
    kept = _kept(keep, np.asarray(derivatives[names[0]]).size)
    first, other, small = _second_order(derivatives, second, covariance, kept)
    prior = np.zeros((count, count)) if priors is None else np.asarray(priors, dtype=float)

    def chi2(x):
        change = np.concatenate((x, x[:, first]*x[:, other]), axis=1) @ small.T
        return np.sum(change*change, axis=1) + np.sum((x @ prior)*x, axis=1)

    spread = np.linalg.cholesky(invert(small[:, :count].T @ small[:, :count] + prior))
    rng = np.random.default_rng(seed)
    x = 0.5*rng.normal(size=(walkers, count)) @ spread.T
    now, out, values, accepted = chi2(x), [], [], 0
    sides = (slice(0, half), slice(half, walkers))
    for step in range(steps):
        for side, away in (sides, sides[::-1]):
            a = rng.integers(half, size=half)
            b = (a + rng.integers(1, half, size=half)) % half
            # Most moves are a part of ter Braak's 2.38/sqrt(2 d); one in ten is a whole difference.
            size = np.where(rng.random(half) < 0.1, 1.0, 2.38/np.sqrt(2*count)*rng.choice((0.3, 0.6, 1.0), size=half))
            tried = (x[side] + size[:, None]*(x[away][a] - x[away][b])
                     + 1e-3*rng.normal(size=(half, count)) @ spread.T)
            value = chi2(tried)
            taken = np.log(rng.random(half)) < 0.5*(now[side] - value)
            x[side] = np.where(taken[:, None], tried, x[side])
            now[side] = np.where(taken, value, now[side])
            accepted += np.count_nonzero(taken)
        if step >= burn*steps and step % thin == 0:
            out.append(x.copy())
            values.append(now.copy())
    if len(out) < 2:
        raise ValueError(f"steps: {steps} leave fewer than two kept steps")
    early, late = np.concatenate(out[:len(out)//2]), np.concatenate(out[len(out)//2:])
    samples = np.concatenate(out)
    width = np.std(samples, axis=0)
    return {"names": names, "samples": samples, "chi2": np.concatenate(values), "acceptance": accepted/(steps*walkers),
            "halves": (float(np.max(np.abs(np.mean(early, axis=0) - np.mean(late, axis=0))/width)),
                       float(np.max(np.abs(np.std(early, axis=0) - np.std(late, axis=0))/width)))}


def figures_of_merit(F: np.array, names: list, priors: np.array = None, first: str = "sigma8",
                     second: str = "omegam") -> dict:
    """FoM1 = 1/sigma^2(first) and FoM2 = 1/sqrt(det Cov(first, second)), marginalized over every other parameter of
    F (Cao et al. 2026, `cocoa_fisher.py`'s `explore_subcase`), with Gaussian priors added to F when given.

    Parameters
    ----------
    F : np.array
        The Fisher matrix.
    names : list
        Its parameters.
    priors : np.array, optional
        The priors' Fisher matrix (inverse variances on the diagonal, say), of F's shape.
    first, second : str
        The parameters of the figures of merit (by default sigma_8 and Omega_m).

    Returns
    -------
    dict
        `FoM1`, `FoM2`, and `errors` (the marginalized 1-sigma errors by name).
    """
    G = F if priors is None else F + priors
    inv = invert(G)
    i, j = names.index(first), names.index(second)
    sub = inv[np.ix_([i, j], [i, j])]
    return {"FoM1": 1.0/inv[i, i], "FoM2": 1.0/np.sqrt(np.linalg.det(sub)),
            "errors": dict(zip(names, np.sqrt(np.diag(inv))))}


def read_covariance(path: str, n: int = None) -> dict:
    """A covariance file as dense matrices: rows (i, j, ...) with the covariance in the last columns, 3 columns (the
    total), 4 (Gaussian and non-Gaussian), or 10 (CosmoCov's: Gaussian and non-Gaussian in columns 8 and 9), each
    entry mirrored.

    Returns
    -------
    dict
        `total`, and `gaussian` and `non_gaussian` where the file has them apart.
    """
    from pycosmolike.support import npyio
    table = npyio.read_table(path)
    columns = {3: (2,), 4: (2, 3), 10: (8, 9)}.get(table.shape[1])
    if columns is None:
        raise ValueError(f"read_covariance: {path}: {table.shape[1]} columns (expected 3, 4, or 10)")
    i, j = table[:, 0].astype(int), table[:, 1].astype(int)
    n = int(max(i.max(), j.max())) + 1 if n is None else n
    parts = []
    for c in columns:
        m = np.zeros((n, n))
        m[i, j] = table[:, c]
        m[j, i] = table[:, c]
        parts.append(m)
    if len(parts) == 1:
        return {"total": parts[0]}
    return {"gaussian": parts[0], "non_gaussian": parts[1], "total": parts[0] + parts[1]}


class DataVectorFunction:
    """The data vector as a function of the point: f(params) moves a `Model` to the point and computes its vector.

    The provider's tables are recomputed only when a cosmological parameter changes (`cosmology`), and reused for the
    nuisance parameters; the tables of the last few cosmologies are kept.

    Parameters
    ----------
    model : Model
        Set up (`Model.from_config`).
    tables : callable
        tables(params) -> the provider's tables at the cosmology (`likelihood_tables`, say).
    cosmology : tuple of str
        The parameters `tables` reads.
    keep : int, default: 8
        How many cosmologies' tables to keep.
    """

    COSMOLOGY = ("omegam", "omegab", "H0", "ns", "As_1e9", "mnu", "w", "wa", "tau") + gravity.PARAMETERS

    def __init__(self, model, tables, cosmology: tuple = COSMOLOGY, keep: int = 8) -> None:
        self.model = model
        self.tables = tables
        self.cosmology = tuple(cosmology)
        self.keep = keep
        self._cache = {}

    def tables_at(self, params: dict) -> dict:
        key = tuple((k, float(params[k])) for k in self.cosmology if k in params)
        if key not in self._cache:
            if len(self._cache) >= self.keep:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = self.tables(params)
        return self._cache[key]

    def __call__(self, params: dict) -> np.array:
        self.model.activate()
        self.model.update(params, self.tables_at(params))
        return self.model.compute_data_vector()


class CovarianceFunction:
    """The covariance as a function of the point (`covariance_at` and `compute`), one part or the total.

    Parameters
    ----------
    cov : Covariance
        Made by `pycosmolike.forecast.covariance_from_model`.
    tables : callable, optional
        tables(params) -> the provider's tables; by default `covariance_at`'s.
    part : str, default: "total"
        "gaussian", "ssc", "cng", or "total".

    Under the choice `super_sample` "response_held", the responses held are those of the first point computed: Call it
    at the point to hold them at before any derivative, whose first point is off the center.
    """

    def __init__(self, cov, tables=None, part: str = "total") -> None:
        self.cov = cov
        self.tables = tables
        self.part = part

    def __call__(self, params: dict) -> np.array:
        from pycosmolike.forecast import covariance_at
        covariance_at(self.cov, params, None if self.tables is None else self.tables(params))
        return self.cov.compute(space=str(self.cov.model.cfg.layout.space))[self.part]


class CovarianceExpansion:
    """The covariance C(p), or its inverse, as a polynomial around a point, from its derivatives: a function of the
    point, for `VaryingCovarianceLikelihood` in place of a covariance computed at each step. The expansion of the
    inverse goes with the likelihood's `precision=True` and the same mask as `keep`, which the likelihood checks: the
    kept rows' inverse is not a block of the whole inverse.

    Parameters
    ----------
    point : dict
        The point the derivatives were taken at (the expansion's parameters at least).
    center : np.array, shape: `(ndata, ndata)`
        The covariance there.
    first : dict
        Parameter -> the covariance's derivative (`derivative` of a `CovarianceFunction`).
    second : dict, optional
        (name, other) -> its second derivative, one entry per pair (`second_derivatives`); with them, the expansion is
        to second order.
    inverse : bool, default: False
        Expand C^-1 in place of C: the kept rows' inverse, zero elsewhere (the likelihood's `precision`), with
        d_a C^-1 = -P C_a P and d_a d_b C^-1 = P (C_a P C_b + C_b P C_a - C_ab) P, P = C^-1.
    keep : np.array, optional
        The rows kept (a boolean mask or their numbers), for the inverse; every row by default.

    Attributes
    ----------
    center, first, second : np.array and dict
        The expansion's coefficients: of the covariance, or of its inverse.
    inverse : bool
    kept : np.array
        The numbers of the rows that the inverse was taken on (every row for the covariance).

    Notes
    -----
    Neither form is positive definite at every distance: the covariance to first order fails where a direction's
    variance falls to zero, and so does the inverse's. The likelihood raises there, and records the smallest
    eigenvalue on the way.
    """

    def __init__(self, point: dict, center: np.array, first: dict, second: dict = None, inverse: bool = False,
                 keep: np.array = None) -> None:
        self.names = list(first)
        self.point = {name: float(point[name]) for name in self.names}
        second = {} if second is None else second
        if second:
            missing = [(a, b) for i, a in enumerate(self.names) for b in self.names[i:]
                       if len({(a, b), (b, a)} & set(second)) != 1]
            if missing or len(second) != len(self.names)*(len(self.names) + 1)//2:
                raise ValueError(f"second: one entry per pair of {self.names} (missing or given twice: {missing})")
        center = np.asarray(center, dtype=float)
        self.inverse = bool(inverse)
        self.kept = np.sort(_kept(keep if inverse else None, center.shape[0]))
        if not inverse:
            self.center, self.first, self.second = center, dict(first), dict(second)
            return
        kept = np.ix_(self.kept, self.kept)
        precision = invert(center[kept])
        half = {name: np.asarray(first[name])[kept] @ precision for name in self.names}  # C_a P.

        def whole(block):
            out = np.zeros_like(center)
            out[kept] = 0.5*(block + block.T)
            return out

        self.center = whole(precision)
        self.first = {name: whole(-precision @ half[name]) for name in self.names}
        self.second = {(a, b): whole(precision @ (half[a] @ half[b] + half[b] @ half[a]
                                                  - np.asarray(block)[kept] @ precision))
                       for (a, b), block in second.items()}

    def __call__(self, params: dict) -> np.array:
        """The expansion at the point `params`: the covariance, or its inverse on the kept rows and zero elsewhere."""
        offset = {name: params[name] - self.point[name] for name in self.names}
        out = self.center.copy()
        for name, block in self.first.items():
            out += offset[name]*block
        for (a, b), block in self.second.items():
            out += (0.5 if a == b else 1.0)*offset[a]*offset[b]*block
        return out
