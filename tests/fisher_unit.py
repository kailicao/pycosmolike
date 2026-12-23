"""The Fisher module's pieces on cases with known answers (no inputs; a few seconds).

1. The schemes: the five-point stencil is exact for a polynomial of degree 4, the regression and the fit for a line.
2. `invert` against NumPy's inverse, on a matrix with entries over many decades.
3. The trace term: for C(p) = (1 + p) C0 and a fixed mean, F = n/(2 (1 + p)^2).
4. `to_sigma8`: the chain rule on a made-up sigma_8(A_s, Omega_m).
5. `figures_of_merit` on a diagonal Fisher matrix, with and without priors.
6. `tune_step` keeps the first step when its quality passes.
7. `forecast_steps`: on the Fisher paper's plan (params/fisher_dc1_real.json), every bias's step in BIAS_STEP_RANGE
   and the other parameters' as the plan's; a reference scale with no step in the range refused.
8. `parameter_shifts` returns the parameters of a residual the model holds; `fit_scatter` against the closed form
   without priors, and with one, against 200,000 draws of the data and the prior's center.
9. `second_derivatives` and `dali_chi2`: exact for a vector quadratic in its parameters; without second derivatives,
   the Fisher matrix's chi^2; a pair given twice and an unknown parameter refused.
10. `CovarianceExpansion`: exact for a quadratic covariance; the inverse's coefficients against the derivatives of the
   inverse, on the kept rows; an error of third order away from the point; a missing pair refused; through
   `VaryingCovarianceLikelihood` with a mask, the direct chi^2 and ln det C, and an expansion on other rows refused.
11. `best_fit`: `parameter_shifts`' answer for a linear vector, with a prior; a curved vector against SciPy's minimum,
   far from the start; the iterated covariance's fixed point; a prior on a parameter not fitted refused.
12. `best_fit` with ln det C, and `profile`: against SciPy's minimum of -2 ln L with a covariance that follows two
   parameters; a linear vector's profile, x^2 over the marginalized variance, and its interval; a coverage of 68% on
   draws, with a fixed covariance and with one that follows the point.
13. `coordinate_descent`: a degenerate valley, with and without the principal components; `best_fit`'s minimum with
   ln det C; a function that is not finite everywhere, within bounds.
14. `dali_samples`: a curved valley's means and errors on a grid; the Fisher matrix's without second derivatives.
15. `best_fit` with `decrease`: a vector whose numerical noise hides the last steps.

Usage: python fisher_unit.py
"""
import json
import os
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

from pycosmolike.fisher import (BIAS_NAME, BIAS_STEP_RANGE, CovarianceExpansion, best_fit, coordinate_descent,
                                dali_chi2, dali_samples, derivative, figures_of_merit, fisher_matrix, fit_scatter,
                                forecast_steps, invert, parameter_shifts,
                                profile, second_derivatives, to_sigma8, tune_step)
from pycosmolike.likelihood import VaryingCovarianceLikelihood

fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}")
    if not ok:
        fails.append(what)


x0 = {"a": 0.7, "b": -1.3}
quartic = lambda p: np.array([3 + 2*p["a"] - p["a"]**2 + 0.5*p["a"]**3 - 0.25*p["a"]**4, p["b"]])  # noqa: E731
exact = np.array([2 - 2*0.7 + 1.5*0.7**2 - 0.7**3, 0.0])
check("five-point, a quartic", np.allclose(derivative(quartic, x0, "a", 0.1), exact, rtol=1e-11, atol=1e-12))
line = lambda p: np.array([1.5*p["a"] - 2.0, 4.0*p["a"]])  # noqa: E731
check("regression, a line", np.allclose(derivative(line, x0, "a", 0.05, scheme="regression"), [1.5, 4.0], rtol=1e-12))
check("fit (17 points), a line", np.allclose(derivative(line, x0, "a", 0.3, scheme="fit"), [1.5, 4.0], rtol=1e-12))

rng = np.random.default_rng(1)
A = rng.normal(size=(40, 40))
S = np.diag(10.0**rng.uniform(-6, 6, 40))
C = S @ (A @ A.T + 40*np.eye(40)) @ S
inv, ref = invert(C), np.linalg.inv(C)
scale = np.sqrt(np.outer(np.diag(ref), np.diag(ref)))
check("invert, entries over twelve decades", np.max(np.abs(inv - ref)/scale) < 1e-10)

n = 30
C0 = A[:n, :n] @ A[:n, :n].T + n*np.eye(n)
p = 0.4
F, names = fisher_matrix({"p": np.zeros(n)}, (1 + p)*C0, covariance_derivatives={"p": C0})
check("the trace term", np.isclose(F[0, 0], n/(2*(1 + p)**2), rtol=1e-12))
F, names = fisher_matrix({"p": np.ones(n)}, C0)
check("the mean term", np.isclose(F[0, 0], np.ones(n) @ np.linalg.solve(C0, np.ones(n)), rtol=1e-12))

# sigma8 = s(A, m) = A^0.5 m^0.3: d/dA at fixed m, and d/dm at fixed sigma8.
A0, m0 = 2.1, 0.3
mu = lambda A, m: np.array([A*m, A + m**2])  # noqa: E731
dA, dm = np.array([m0, 1.0]), np.array([A0, 2*m0])
ds = {"As_1e9": 0.5*A0**-0.5*m0**0.3, "omegam": 0.3*A0**0.5*m0**-0.7}
D = to_sigma8({"As_1e9": dA, "omegam": dm}, ds)
dA_dm_fixed_s = -ds["omegam"]/ds["As_1e9"]  # How A moves with m at fixed sigma8.
check("to_sigma8", np.allclose(D["sigma8"], dA/ds["As_1e9"]) and np.allclose(D["omegam"], dm + dA*dA_dm_fixed_s))

F = np.diag([4.0, 9.0, 1.0])
r = figures_of_merit(F, ["sigma8", "x", "omegam"])
check("figures of merit, diagonal", np.isclose(r["FoM1"], 4.0) and np.isclose(r["FoM2"], np.sqrt(4.0*1.0)))
r = figures_of_merit(F, ["sigma8", "x", "omegam"], priors=np.diag([0.0, 0.0, 3.0]))
check("figures of merit, with a prior", np.isclose(r["FoM2"], np.sqrt(4.0*4.0)))

d, h, q, qs = tune_step(line, x0, "a", 0.1)
check("tune_step keeps the first step on a line", h == 0.1 and list(qs) == [0] and np.allclose(d, [1.5, 4.0]))

plan = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "params", "fisher_dc1_real.json")))
steps = forecast_steps(plan)
size = {k: plan["ref_scale"][k]/2.0**v for k, v in steps.items() if v != "fit17"}
biases = [k for k in steps if BIAS_NAME.fullmatch(k)]
check("forecast_steps: every bias's step in BIAS_STEP_RANGE",
      len(biases) == 8 and all(BIAS_STEP_RANGE[0] <= size[k] <= BIAS_STEP_RANGE[1] for k in biases))
check("forecast_steps: the other parameters' steps the plan's",
      all(steps[k] == plan["steps"][k] for k in steps if k not in biases) and list(steps) == list(plan["steps"]))
renamed = {part: {k.replace("roman_", "survey_"): v for k, v in plan[part].items()} for part in ("ref_scale", "steps")}
check("forecast_steps: the same steps under another prefix",
      list(forecast_steps(renamed).values()) == list(steps.values()))
tight = dict(plan, ref_scale=dict(plan["ref_scale"], **{biases[0]: 1e-5}))
try:
    forecast_steps(tight)
    check("forecast_steps: a reference scale with no step in the range refused", False)
except ValueError:
    check("forecast_steps: a reference scale with no step in the range refused", True)
# The shift of a fit and the scatter of one made with another covariance, against draws and against the closed form.
M = {q: rng.normal(size=n) for q in ("a", "b", "c")}
D = np.array(list(M.values()))
wave = 1 + 0.4*np.sin(np.arange(n))
Ct = C0*np.outer(wave, wave)
P = np.diag([0.0, 3.0, 0.0])
kept = np.arange(n) % 7 != 0
truth = np.array([0.3, -0.2, 0.1])
shift = parameter_shifts(M, C0, truth @ D, keep=kept)
check("parameter_shifts returns a residual the model holds",
      np.allclose(list(shift["shift"].values()), truth, rtol=1e-10) and abs(shift["chi2_left"]) < 1e-10*shift["chi2"])
k = np.flatnonzero(kept)
sub0, subt = C0[np.ix_(k, k)], Ct[np.ix_(k, k)]
i0 = np.linalg.inv(sub0)
G0i = np.linalg.inv(D[:, k] @ i0 @ D[:, k].T)
Gti = np.linalg.inv(D[:, k] @ np.linalg.inv(subt) @ D[:, k].T)
closed = G0i @ D[:, k] @ i0 @ subt @ i0 @ D[:, k].T @ G0i - Gti
out = fit_scatter(M, C0, Ct, keep=kept)
check("fit_scatter, the closed form", np.allclose(out["scatter"], closed, rtol=1e-8, atol=1e-10*np.max(np.abs(Gti))))
same = fit_scatter(M, C0, C0, keep=kept, priors=P)
check("fit_scatter, one covariance: no scatter", np.max(np.abs(same["scatter"])) < 1e-12)
draws = 200000
noise = rng.normal(size=(draws, len(k))) @ np.linalg.cholesky(subt).T
centers = np.zeros((draws, 3))
centers[:, 1] = rng.normal(size=draws)/np.sqrt(P[1, 1])
best = []
for c in (sub0, subt):
    ic = np.linalg.inv(c)
    G = D[:, k] @ ic @ D[:, k].T + P
    best.append(np.linalg.solve(G, D[:, k] @ ic @ noise.T + P @ centers.T))
drawn = np.cov(best[0] - best[1])
out = fit_scatter(M, C0, Ct, keep=kept, priors=P)
scale = np.sqrt(np.outer(np.diag(drawn), np.diag(drawn)))
check("fit_scatter with priors, against 200,000 draws", np.max(np.abs(out["scatter"] - drawn)/scale) < 0.015)
# Second derivatives, and the chi^2 to second order, exact for a vector quadratic in its parameters.
linear = {q: rng.normal(size=n) for q in ("a", "b", "c")}
pairs = [("a", "a"), ("a", "b"), ("a", "c"), ("b", "b"), ("b", "c"), ("c", "c")]
curved = {q: rng.normal(size=n) for q in pairs}
origin = {"a": 0.7, "b": -0.4, "c": 1.1}


def quadratic(p):
    """A vector with the first derivatives `linear` and the second ones `curved` at `origin`."""
    x = {q: p[q] - origin[q] for q in origin}
    return 1 + sum(linear[q]*x[q] for q in x) + sum((0.5 if u == v else 1)*curved[u, v]*x[u]*x[v] for u, v in pairs)


second = second_derivatives(quadratic, origin, {"a": 0.1, "b": 0.2, "c": 0.05})
check("second_derivatives of a quadratic vector", list(second) == pairs
      and all(np.allclose(second[q], curved[q], rtol=0.0, atol=1e-10) for q in pairs))
quartic = second_derivatives(lambda p: np.array([p["a"]**4*p["b"]**2]), origin, {"a": 1e-2, "b": 1e-2})
check("second_derivatives of a^4 b^2, the mixed one included",
      np.allclose(quartic["a", "a"], 12*0.7**2*0.4**2, rtol=1e-6)
      and np.allclose(quartic["a", "b"], -8*0.7**3*0.4, rtol=1e-3))
x = rng.normal(size=(5, 3))
moved = np.array([quadratic({q: origin[q] + v for q, v in zip(origin, row)}) - quadratic(origin) for row in x])[:, k]
exact = np.einsum("ri,ij,rj->r", moved, i0, moved)
check("dali_chi2 of a quadratic vector is its chi^2", np.allclose(dali_chi2(x, linear, curved, C0, keep=kept), exact))
F, _ = fisher_matrix(linear, C0, keep=kept)
check("dali_chi2 without second derivatives, with priors: x^T (F + P) x",
      np.allclose(dali_chi2(x, linear, {}, C0, keep=kept, priors=P), np.einsum("ri,ij,rj->r", x, F + P, x)))
for name, given in (("a pair in both orders", {("a", "b"): linear["a"], ("b", "a"): linear["a"]}),
                    ("an unknown parameter", {("a", "z"): linear["a"]})):
    try:
        dali_chi2(x, linear, given, C0)
        check(f"dali_chi2: {name} refused", False)
    except ValueError:
        check(f"dali_chi2: {name} refused", True)
# The covariance's expansion: exact for a quadratic covariance; the inverse's coefficients against the derivatives of
# the inverse itself, on the kept rows alone; and an error of the third order away from the point.
rng_cov = np.random.default_rng(5)
raw = {q: rng_cov.normal(size=(6, 6)) for q in ("0", "a", "b", "aa", "ab", "bb")}
sym = {q: 0.05*(m + m.T) for q, m in raw.items()}
sym["0"] = raw["0"] @ raw["0"].T + 3*np.eye(6)
at = {"a": 0.3, "b": -0.7}


def matrix(p):
    x, y = p["a"] - at["a"], p["b"] - at["b"]
    return sym["0"] + x*sym["a"] + y*sym["b"] + 0.5*x*x*sym["aa"] + x*y*sym["ab"] + 0.5*y*y*sym["bb"]


pair_steps = {"a": 0.02, "b": 0.02}
C1 = {name: sym[name] for name in at}
C2 = {("a", "a"): sym["aa"], ("a", "b"): sym["ab"], ("b", "b"): sym["bb"]}
there = {"a": 0.8, "b": 0.1}
check("a quadratic covariance's expansion, exact",
      np.allclose(CovarianceExpansion(at, matrix(at), C1, C2)(there), matrix(there), rtol=1e-13, atol=1e-13))
rows_kept = np.array([True, True, False, True, True, True])


def inverse_of(p):
    out = np.zeros((6, 6))
    out[np.ix_(rows_kept, rows_kept)] = np.linalg.inv(matrix(p)[np.ix_(rows_kept, rows_kept)])
    return out


inverse = CovarianceExpansion(at, matrix(at), C1, C2, inverse=True, keep=rows_kept)
numeric = second_derivatives(inverse_of, at, pair_steps)
check("the inverse's first derivatives", all(np.allclose(inverse.first[q], derivative(inverse_of, at, q, 0.01),
                                                         rtol=0, atol=1e-8) for q in at))
check("the inverse's second derivatives", all(np.allclose(inverse.second[q], numeric[q], rtol=0, atol=1e-5)
                                              for q in C2))
errors = [np.abs(inverse(p) - inverse_of(p)).max() for p in ({"a": 0.3 + h, "b": -0.7 + h} for h in (0.1, 0.05))]
check(f"the inverse's expansion, an error of third order (ratio {errors[0]/errors[1]:.2f} for half the offset)",
      6.5 < errors[0]/errors[1] < 9.5)
try:
    CovarianceExpansion(at, matrix(at), C1, {("a", "a"): sym["aa"]})
    check("a missing pair refused", False)
except ValueError:
    check("a missing pair refused", True)

# Through the likelihood, under a mask: the kept rows' chi^2 and ln det C, and the mismatches that would give others
# refused by name.
likes = {}
data6, mask6 = rng_cov.normal(size=6), rows_kept.astype(int)
whole = CovarianceExpansion(at, matrix(at), C1, C2)
for label, expansion, precision in (("C", whole, False), ("inverse", inverse, True)):
    likes[label] = VaryingCovarianceLikelihood(data6, expansion, SimpleNamespace(ndata=6), mask6, precision=precision)
    likes[label].update(at)
block = matrix(at)[np.ix_(rows_kept, rows_kept)]
direct = data6[rows_kept] @ np.linalg.solve(block, data6[rows_kept]), np.linalg.slogdet(block)[1]
check("both expansions through the likelihood, with a mask: the direct chi^2 and ln det C", all(
      np.allclose((like.chi2(np.zeros(6)), like.logdet), direct, rtol=1e-12) for like in likes.values()))
check("a mask of zeros and ones as `keep`: the boolean mask's result", np.array_equal(
      CovarianceExpansion(at, matrix(at), C1, C2, inverse=True, keep=mask6).center, inverse.center))
for label, expansion, precision in (
        ("the inverse on every row", CovarianceExpansion(at, matrix(at), C1, C2, inverse=True), True),
        ("the inverse without precision", inverse, False), ("the covariance as a precision", whole, True)):
    try:
        VaryingCovarianceLikelihood(data6, expansion, SimpleNamespace(ndata=6), mask6, precision=precision)
        check(f"{label} refused", False)
    except ValueError:
        check(f"{label} refused", True)

# The best fit.
rng_fit = np.random.default_rng(11)
slopes = {name: rng_fit.normal(size=12) for name in ("a", "b")}
start = {"a": 0.2, "b": -0.4, "fixed": 3.0}
spread = rng_fit.normal(size=(12, 12))
C_fit = spread @ spread.T/12 + np.eye(12)


def line(p):
    return p["a"]*slopes["a"] + p["b"]*slopes["b"] + p["fixed"]


residual = rng_fit.normal(size=12)
widths = {"a": (start["a"], 0.3)}
fitted = best_fit(line, start, {"a": 0.1, "b": 0.1}, line(start) + residual, C_fit, keep=np.arange(10), priors=widths)
closed = parameter_shifts(slopes, C_fit, residual, keep=np.arange(10), priors=np.diag([1/0.3**2, 0.0]))
check("best_fit of a linear vector: parameter_shifts' answer",
      fitted["converged"] and fitted["last_step"] < 1e-2 and fitted["params"]["fixed"] == 3.0
      and all(abs(fitted["params"][q] - start[q] - closed["shift"][q]) < 1e-9 for q in slopes)
      and all(abs(fitted["error"][q]/closed["error"][q] - 1) < 1e-9 for q in slopes)
      and abs(fitted["chi2"] + fitted["chi2_priors"] - closed["chi2_left"]) < 1e-9)


def curved_vector(p):
    return np.exp(p["a"]*slopes["a"]/2) + p["b"]**3*slopes["b"] + p["b"]*slopes["a"]


target = curved_vector({"a": 1.7, "b": 1.1}) + 0.05*rng_fit.normal(size=12)
far = best_fit(curved_vector, {"a": -0.5, "b": 0.3}, {"a": 1e-3, "b": 1e-3}, target, 0.01*C_fit, tolerance=1e-6)
P_fit = np.linalg.inv(0.01*C_fit)


def objective(x):
    left = target - curved_vector({"a": x[0], "b": x[1]})
    return left @ P_fit @ left


by_scipy = minimize(objective, [1.7, 1.1], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12})
check(f"best_fit of a curved vector, {far['iterations']} iterations: SciPy's minimum", far["converged"]
      and np.allclose([far["params"]["a"], far["params"]["b"]], by_scipy.x, atol=1e-6)
      and abs(far["chi2"] - by_scipy.fun) < 1e-8)


truth = {"a": 0.9, "b": 0.6}
held = {name: derivative(curved_vector, dict(truth, a=0.7), name, 1e-3) for name in truth}
noisy_data = curved_vector(truth) + rng_fit.multivariate_normal(np.zeros(12), 0.1*C_fit)
prior = {"a": (0.8, 0.1)}
by_default, from_held = (best_fit(curved_vector, truth, {"a": 1e-3, "b": 1e-3}, noisy_data, 0.1*C_fit, priors=prior,
                                  tolerance=1e-6, max_iterations=60, derivatives=slopes_) for slopes_ in (None, held))
P_noisy = np.linalg.inv(0.1*C_fit)


def with_prior(x):
    left = noisy_data - curved_vector({"a": x[0], "b": x[1]})
    return left @ P_noisy @ left + ((x[0] - 0.8)/0.1)**2


lowest = minimize(with_prior, [0.9, 0.6], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12})
check("best_fit with a prior on a curved vector, and with derivatives held on the way: SciPy's minimum",
      all(fit["converged"] and np.allclose([fit["params"]["a"], fit["params"]["b"]], lowest.x, atol=1e-6)
          for fit in (by_default, from_held)))
for wrong in ([1, 1, 0], [0, 1]):
    try:
        best_fit(line, start, {"a": 0.1}, line(start)[:2 if len(wrong) == 2 else None], C_fit, keep=wrong)
        check(f"keep = {wrong} refused", False)
    except ValueError as error:
        check(f"keep = {wrong} refused", "keep" in str(error))


# 12.
plain_fit = best_fit(line, start, {"a": 0.1, "b": 0.1}, line(start) + residual, C_fit, priors={"b": (0.3, 0.5)})
lined = profile(line, "a", start, {"a": 0.1, "b": 0.1}, line(start) + residual, C_fit, level=1.0, accuracy=1e-6,
                values=[plain_fit["params"]["a"] + 0.7*plain_fit["error"]["a"]], priors={"b": (0.3, 0.5)})
check("profile of a linear vector: x^2 over the marginalized variance", abs(lined["rise"][0] - 0.49) < 1e-8)
check("and its interval: one error on each side", np.allclose(
    lined["interval"], plain_fit["params"]["a"] + np.array([-1, 1])*plain_fit["error"]["a"], rtol=1e-6))


def following(p):
    """A covariance that depends on both parameters, positive definite at every point."""
    return C_fit*np.exp(0.8*p["a"]) + np.exp(0.6*p["b"])*np.diag(np.arange(1.0, 13.0))/12


def minus_two_lnl(x):
    p = {"a": x[0], "b": x[1]}
    left, matrix = noisy_data - curved_vector(p), following(p)
    return left @ np.linalg.solve(matrix, left) + np.linalg.slogdet(matrix)[1]


least = minimize(minus_two_lnl, [0.9, 0.6], method="Nelder-Mead",
                 options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 4000})
fitted = best_fit(curved_vector, truth, {"a": 1e-3, "b": 1e-3}, noisy_data, following, tolerance=1e-7,
                  max_iterations=200, log_determinant=True)
check(f"best_fit with ln det C ({fitted['iterations']} iterations): SciPy's minimum", fitted["converged"]
      and np.allclose([fitted["params"]["a"], fitted["params"]["b"]], least.x, atol=1e-5)
      and abs(fitted["chi2"] + fitted["log_determinant"] - least.fun) < 1e-8)
at_a = least.x[0] + 0.5
sliced = minimize(lambda b: minus_two_lnl([at_a, b[0]]), [least.x[1]], method="Nelder-Mead",
                  options={"xatol": 1e-10, "fatol": 1e-13})
curve = profile(curved_vector, "a", truth, {"a": 1e-3, "b": 1e-3}, noisy_data, following, values=[at_a],
                tolerance=1e-7, max_iterations=200, log_determinant=True)
check("and its profile: SciPy's minimum over the other parameter",
      abs(curve["rise"][0] - (sliced.fun - least.fun)) < 1e-7)
try:
    best_fit(line, start, {"a": 0.1}, line(start), C_fit, log_determinant=True)
    check("ln det C of a fixed covariance refused", False)
except ValueError as error:
    check("ln det C of a fixed covariance refused", "log_determinant" in str(error))
narrow = {"a": 1.2, "b": 0.4}
inside = {}
for label, covariance, noise in (("fixed", 0.01*C_fit, 0.01*C_fit),
                                 ("following", lambda p: 0.01*following(p), 0.01*following(narrow))):
    rises = [profile(curved_vector, "a", narrow, {"a": 1e-3, "b": 1e-3},
                     curved_vector(narrow) + rng_fit.multivariate_normal(np.zeros(12), noise), covariance,
                     values=[narrow["a"]], tolerance=1e-3, log_determinant=label == "following")["rise"][0]
             for _ in range(400)]
    inside[label] = np.mean(np.array(rises) <= 1.0)
# The binomial error of 400 draws is 0.023.
check(f"coverage of the profile's 68.3% interval: {inside}", all(abs(v - 0.683) < 0.08 for v in inside.values()))


def moving(p):
    return C_fit*(1 + p["a"]**2) + np.diag(np.arange(12)*p["b"]**2)


iterated = best_fit(line, start, {"a": 0.1, "b": 0.1}, line(start) + residual, moving, tolerance=1e-8,
                    max_iterations=60)
there_again = best_fit(line, start, {"a": 0.1, "b": 0.1}, line(start) + residual, moving(iterated["params"]))
check(f"best_fit, the covariance iterated ({iterated['iterations']} updates): its own fixed point",
      iterated["converged"] and all(abs(iterated["params"][q] - there_again["params"][q]) < 1e-6 for q in slopes))
try:
    best_fit(line, start, {"a": 0.1}, line(start), C_fit, priors={"b": (0.0, 1.0)})
    check("a prior on a parameter not fitted refused", False)
except ValueError:
    check("a prior on a parameter not fitted refused", True)

# 13. Coordinate descent.
rng_cd = np.random.default_rng(13)
axes = np.linalg.qr(rng_cd.standard_normal((6, 6)))[0]
spread = axes*np.geomspace(1, 0.01, 6) @ axes.T  # A covariance with a condition number of 100.
bowl, bottom = np.linalg.inv(spread), rng_cd.standard_normal(6)
six = [f"p{i}" for i in range(6)]


def valley(p):
    away = np.array([p[q] for q in six]) - bottom
    return away @ bowl @ away


errors = dict(zip(six, np.sqrt(np.diag(spread))))
alone, along = (coordinate_descent(valley, dict.fromkeys(six, 0.0), errors, components=c, tolerance=1e-6,
                                   max_sweeps=400) for c in (None, spread))
check(f"coordinate_descent in a degenerate valley: {along['value']:.1e} in {along['evaluations']} evaluations with the "
      f"components, {alone['value']:.1e} in {alone['evaluations']} without", along["converged"] and alone["converged"]
      and along["value"] < 1e-6 and alone["value"] < 1e-3 and along["evaluations"] < 0.5*alone["evaluations"])


def chi2_of(p):
    away = noisy_data - curved_vector(p)
    covariance = following(p)
    return away @ np.linalg.solve(covariance, away) + np.linalg.slogdet(covariance)[1]


descended = coordinate_descent(chi2_of, truth, {"a": 0.1, "b": 0.1}, tolerance=1e-8, max_sweeps=200)
steps_fit = best_fit(curved_vector, truth, {"a": 1e-3, "b": 1e-3}, noisy_data, following, tolerance=1e-7,
                     log_determinant=True)
check("coordinate_descent with ln det C: best_fit's minimum",
      abs(descended["value"] - steps_fit["chi2"] - steps_fit["log_determinant"]) < 1e-6
      and all(abs(descended["params"][q] - steps_fit["params"][q]) < 1e-3*steps_fit["error"][q] for q in ("a", "b")))
walled = coordinate_descent(lambda p: (p["a"] - 2)**2 if p["a"] < 1.7 else np.nan, {"a": 0.0, "c": 5.0}, {"a": 0.3},
                            bounds={"a": (-1.0, 1.5)}, tolerance=1e-9)
check(f"coordinate_descent within bounds: {walled['params']}", 1.499 < walled["params"]["a"] <= 1.5
      and walled["params"]["c"] == 5.0)

# 14. Samples of the second-order posterior.
bend = {"u": np.array([1.0, 0.0, 0.2]), "v": np.array([0.0, 0.05, 0.1])}
bent = {("u", "v"): np.array([0.05, 0.0, 0.0]), ("v", "v"): np.array([0.3, 0.0, 0.0])}
wall = np.diag([0.0, 0.02])
got = dali_samples(bend, bent, np.eye(3), priors=wall, walkers=200, steps=4000, seed=14)
u, v = np.meshgrid(np.linspace(-60, 40, 2001), np.linspace(-30, 30, 1201), indexing="ij")
grid = np.stack((u, v), axis=-1)
weight = np.exp(-0.5*dali_chi2(grid, bend, bent, np.eye(3), priors=wall))
exact_mean = [np.sum(weight*q)/weight.sum() for q in (u, v)]
exact_std = [np.sqrt(np.sum(weight*(q - m)**2)/weight.sum()) for q, m in zip((u, v), exact_mean)]
straight = np.sqrt(np.diag(np.linalg.inv(np.array([[1.04, 0.02], [0.02, 0.0125]]) + wall)))
mean, std = got["samples"].mean(axis=0), got["samples"].std(axis=0)
check(f"dali_samples of a curved valley: means {np.round(mean, 2)} (on a grid {np.round(exact_mean, 2)}), errors "
      f"{np.round(std, 2)} ({np.round(exact_std, 2)}; the Fisher matrix's {np.round(straight, 2)})",
      np.max(np.abs(mean - exact_mean)/exact_std) < 0.05 and np.max(np.abs(std/exact_std - 1)) < 0.03)
check("dali_samples: each sample's chi^2 is dali_chi2's", np.allclose(
    got["chi2"][::500], dali_chi2(got["samples"][::500], bend, bent, np.eye(3), priors=wall)))
flat = dali_samples(bend, {}, np.eye(3), priors=wall, walkers=200, steps=3000, seed=15)["samples"].std(axis=0)
check("dali_samples without second derivatives: the Fisher matrix's errors", np.max(np.abs(flat/straight - 1)) < 0.03)

# 15. A vector with numerical noise.
rough_slope = np.random.default_rng(15).normal(size=(40, 2))


def rough_vector(p):
    x = np.array([p["a"], p["b"]])
    return rough_slope @ x + 3e-3*np.sin(1e6*x.sum() + np.arange(40))


rough_data = rough_vector({"a": 0.2, "b": -0.1}) + np.random.default_rng(16).normal(size=40)
rough = {stop: best_fit(rough_vector, {"a": 0.0, "b": 0.0}, {"a": 0.01, "b": 0.01}, rough_data, np.eye(40),
                        tolerance=1e-5, decrease=stop) for stop in (0.0, 0.01)}
check(f"best_fit with a noisy vector: converged {rough[0.0]['converged']}, and with `decrease` "
      f"{rough[0.01]['converged']} (expected {rough[0.01]['expected_decrease']:.1e})",
      not rough[0.0]["converged"] and rough[0.01]["converged"] and rough[0.01]["expected_decrease"] < 0.01
      and abs(rough[0.01]["chi2"] - rough[0.0]["chi2"]) < 0.05)

print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
