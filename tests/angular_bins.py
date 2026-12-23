"""The angular bins' options: averages or centers (`layout.angular_bins`), on the curved or the flat sky (`layout.sky`),
in the data vector and in the covariance (the choice `sky`), at DC1's maximum-likelihood point.

  1. The flat sky's operators, averaged, against Gauss-Legendre quadrature of J_n over each bin.
  2. The centers' operators against averages over bins a hundredth as wide, on both skies.
  3. The vector's operators are the covariance's times the source legs' factor, on both skies.
  4. The flat sky approaches the curved one: the operators' differences grow as theta^2, and the data vector's are small
     against the errors (Delta chi^2 printed); the centers' shift falls by 4 with bins half as wide.
  5. The default is unchanged, bit for bit, where the options are named; unknown values are refused.
  6. The covariance on the flat sky (low accuracy): each part's variances within 1% of the total
     (3% for the super-sample part) of the curved sky's, positive definite; the
     choice "model" follows the vector's `layout.sky`.

Usage: python angular_bins.py [vector|covariance]   (both by default; about 1 minute each)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from scipy.special import jv

from pycosmolike import Config, Likelihood, Model
from pycosmolike._translated.cosmolike.covariances.components_interface_cov import covariance_realspace_operator
from pycosmolike.forecast import covariance_from_model
from pycosmolike.twopoint.angular import ORDERS, center_operators, flat_sky_operators, taper

B = os.environ["PYCOSMOLIKE_DATA"]
PART = sys.argv[1] if len(sys.argv) > 1 else "all"
with open(os.path.join(HERE, "params", "dc1_real_ml.json")) as file:
    point = json.load(file)
tables = dict(np.load(os.path.join(B, "camb_dc1_real_ml.npz")))
edges = np.radians(np.geomspace(2.5, 250, 16)/60)
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


def distance(one, two):
    """The largest difference of two sets of operators [4][nbin][nell], over each row's largest value, by bin."""
    return np.max(np.max(np.abs(one - two), axis=2)/np.max(np.abs(two), axis=2), axis=0)


def made(**layout):
    model = Model.from_config(Config.from_dataset(os.path.join(B, "dc1_real"), "dc1.dataset", layout=layout))
    model.update(point, tables)
    return model


if PART in ("all", "vector"):
    LMAX = 3000
    x = np.arange(LMAX + 1) + 0.5
    node, weight = np.polynomial.legendre.leggauss(200)
    flat = flat_sky_operators(edges, LMAX)
    want = np.empty_like(flat)
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        t = 0.5*(hi - lo)*node + 0.5*(hi + lo)
        w = 0.5*(hi - lo)*weight*t*2/(hi**2 - lo**2)
        for q, n in enumerate(ORDERS):
            want[q, b] = x/(2*np.pi)*(jv(n, t[:, None]*x).T @ w)
    far = np.max(distance(flat[:, :, 2:], want[:, :, 2:]))
    # The covariance's Gaussian sums weigh the low multipoles most: each entry's own relative difference there.
    low = np.max(np.abs(flat[:, :, 2:30]/want[:, :, 2:30] - 1)[np.abs(want[:, :, 2:30]) > 1e-6*x[2:30]])
    check(f"the flat averages against quadrature: {far:.1e}; below l = 30, entry by entry, {low:.1e}",
          far < 1e-9 and low < 1e-6)

    theta = (2/3)*(edges[1:]**3 - edges[:-1]**3)/(edges[1:]**2 - edges[:-1]**2)
    for sky in ("curved", "flat"):
        at = center_operators(theta, 500, sky)
        near = []
        for t in theta:
            pair = t*np.array([1 - 5e-4, 1 + 5e-4])
            near.append(flat_sky_operators(pair, 500) if sky == "flat"
                        else covariance_realspace_operator(pair, 500, 64))
        far = np.max(distance(at[:, :, 2:], np.concatenate(near, axis=1)[:, :, 2:]))
        check(f"the centers, {sky} sky, against narrow averages: {far:.1e}", far < 1e-4)

    curved = covariance_realspace_operator(edges, LMAX, 256)
    gap = distance(flat[:, :, 2:], curved[:, :, 2:])
    rate = np.polyfit(np.log(edges[8:-1]), np.log(gap[8:]), 1)[0]
    check(f"flat against curved: {gap[0]:.1e} to {gap[-1]:.1e}, as theta^{rate:.2f}",
          gap[-1] < 5e-3 and 1.8 < rate < 2.2)

    plain = made()
    like = Likelihood.from_config(plain.cfg, plain.layout)
    keep = like.mask != 0
    base = plain.compute_data_vector(like.mask)
    precision = np.linalg.inv(like.cov[np.ix_(keep, keep)])
    named = made(angular_bins="averages", sky="curved")
    check("the default, named: bit for bit", np.array_equal(named.compute_data_vector(like.mask), base))
    l = np.arange(2, LMAX, dtype=float)
    leg = np.sqrt((l - 1)*(l + 2)/(l*(l + 1)))
    sizes = plain.layout.sizes
    print(f"entries of each probe: {sizes}", flush=True)
    for options in ({"sky": "flat"}, {"angular_bins": "centers"}, {"angular_bins": "centers", "sky": "flat"}):
        model = made(**options)
        two = model.two_point
        own = np.array([two.G_pm[0], two.G_pm[1], two.P_gs, two.P_gg])[:, :, 2:LMAX]
        sky = options.get("sky", "curved")
        other = center_operators(model.layout.theta, LMAX, sky) if "angular_bins" in options else flat
        if "angular_bins" in options:
            other = other*taper(two.lmax - 1)[:LMAX + 1]
        other = other[:, :, 2:LMAX]*np.array([leg**2, leg**2, leg, leg**0])[:, None, :]
        r = (model.compute_data_vector(like.mask) - base)[keep]
        total = r @ precision @ r
        errors = np.max(np.abs(r)/np.sqrt(np.diag(like.cov)[keep]))
        probe = np.repeat(np.arange(3), sizes)[keep]
        alone = [r[probe == q] @ np.linalg.solve(like.cov[np.ix_(keep, keep)][np.ix_(probe == q, probe == q)],
                                                 r[probe == q]) for q in range(3)]
        print("  Delta chi^2 of xi, gamma_t, w alone: " + ", ".join(f"{v:.3f}" for v in alone), flush=True)
        check(f"{options}: the operators {np.max(distance(own, other)):.1e} from `angular`'s; Delta chi^2 {total:.3f}, "
              f"the largest shift {errors:.3f} sigma",
              np.max(distance(own, other)) < 1e-12 and 0 < total < (0.1 if options == {"sky": "flat"} else 60))
    shifts = []  # The mean angle stands for the average to second order in the bin's width.
    for number in (15, 30):
        pair = [made(n_theta=number, angular_bins=kind) for kind in ("averages", "centers")]
        vectors = [m.compute_data_vector(np.ones(m.layout.ndata)) for m in pair if m.activate() is None]
        shifts.append(np.median(np.abs(vectors[1]/vectors[0] - 1)))
    check(f"centers against averages, bins half as wide: {shifts[0]:.5f} to {shifts[1]:.5f}",
          3.5 < shifts[0]/shifts[1] < 4.5)
    for bad in ({"sky": "round"}, {"angular_bins": "edges"}):
        try:
            made(**bad)
            check(f"{bad} refused", False)
        except ValueError as error:
            check(f"{bad} refused", next(iter(bad)) in str(error))

if PART in ("all", "covariance"):
    model = made()
    curved = covariance_from_model(model, point, tables, low=True, choices={"neutrinos": "cb"}).compute()
    flat = covariance_from_model(model, point, tables, low=True, choices={"neutrinos": "cb", "sky": "flat"}).compute()
    for part in ("gaussian", "ssc", "cng", "total"):
        ratio = np.diag(flat[part])/np.diag(curved[part])
        check(f"{part}: the variances' ratio, flat over curved, {ratio.min():.4f} to {ratio.max():.4f}",
              np.any(ratio != 1) and np.all(np.abs(np.diag(flat[part] - curved[part]))
                                            < (0.03 if part == "ssc" else 0.01)*np.diag(curved["total"])))
    check("the flat sky's covariance is positive definite", np.linalg.eigvalsh(
        flat["total"]/np.sqrt(np.outer(np.diag(flat["total"]), np.diag(flat["total"])))).min() > 0)
    follow = covariance_from_model(made(sky="flat"), point, tables, low=True, choices={"neutrinos": "cb"}).compute()
    check("the choice model follows layout.sky, bit for bit", np.array_equal(follow["total"], flat["total"]))
print("PASS" if not fails else f"FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
