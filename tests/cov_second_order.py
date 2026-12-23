"""Nonlinear galaxy bias and TATT in the covariance's super-sample and connected parts, at tree level
(`pycosmolike/covariance/nonlinear.py`; the choices `nonlinear_bias` "tree_level" and `alignments` "tatt").

kernels
  1. The tables' matter terms against the core's tree-level averages (`covariance_tree_averages_logk`), without F_3.
  2. The whole tree-level trispectrum of four different fields, assembled from the tables, against every Wick
     contraction written out at (k1, -k1, k2, -k2), the third order from the second-order kernels, averaged over angle.
  3. The responses: twice each kernel at p -> 0, averaged over directions in the plane.
  4. The alignment kernels: their one-loop cross-spectra with the density, 2 int F_2 K P P in three dimensions, against
     FAST-PT's rows that the data vector uses.
covariance (at low accuracy, massless neutrinos)
  5. With every second-order amplitude zero, the choices give the linear covariance, bit for bit.
  6. With b2 = 0.5, and with A2 = 0.5 and b_TA = 1: the Gaussian part untouched, the parts symmetric, the total positive
     definite; the sizes of the changes are printed. The change of the shells' responses is the one written out here
     from delta_g = b1 delta + b2 delta^2/2 and I = I_1 (1 + b_TA delta) under a long mode: 2 b1 b2 n^2 P for w,
     b2 n W_kappa P for gamma_t, and b_TA (I_i W_j + W_i I_j) P for xi+.
  7. The same for b2 and for `survey_mean` "local" with a bias that evolves as (1 + z) within the bin
     (`tracers.bias_model` 1), whose b1(z) is written out here.

Usage: python cov_second_order.py [kernels|zero|b2|TATT|evolving]   (the inputs' folder in PYCOSMOLIKE_DATA; about a
minute each)
"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Model
from pycosmolike.covariance import angular_rule
from pycosmolike.covariance.nonlinear import (DENSITY_RESPONSE, OPERATORS, TIDAL_RESPONSE, operator_kernels,
                                              pair_coefficients, tree_tables)
from pycosmolike.forecast import covariance_from_model

B = os.environ["PYCOSMOLIKE_DATA"]
PART = sys.argv[1] if len(sys.argv) > 1 else "all"
with open(os.path.join(HERE, "params", "dc1_real_ml.json")) as file:
    point = dict(json.load(file), mnu=0.0)
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


def made(tables, more=None, ia_model=1, **tracers):
    model = Model.from_config(Config.from_dataset(os.path.join(B, "dc1_real"), "dc1.dataset",
                                                  tracers={"IA_model": ia_model, **tracers}))
    model.update(dict(point, **(more or {})), tables)
    return model


def massless():
    from pycosmolike.cosmology.camb_run import likelihood_tables
    return likelihood_tables(point)


def power(k):
    """A smooth linear power with a turnover, for the tests of the algebra."""
    return k/(1 + (k/0.3)**2)**1.3


def third_order(kernel, one, two, three, frame):
    """The symmetrized third-order kernel of an operator from its second order: (2/3) sum K(q_ab, q_c) F_2(q_a, q_b)."""
    total = 0.0
    for a, b, c in ((one, two, three), (one, three, two), (two, three, one)):
        inner = operator_kernels(a, b, frame)[0]
        total += operator_kernels(a + b, c, frame)[kernel]*inner
    return 2*total/3


def enumerated(k1, k2, cosine, fields):
    """The tree-level trispectrum of fields (coefficients of OPERATORS, the first the linear one) at (k1,-k1,k2,-k2) by
    every contraction, but the pure matter's (every coefficient but F2 zero is subtracted by the caller)."""
    a, b = np.array([k1, 0.0]), k2*np.array([cosine, np.sqrt(1 - cosine**2)])
    legs = [a, -a, b, -b]
    size = [np.hypot(*leg) for leg in legs]
    total = 0.0
    for x, y in itertools.combinations(range(4), 2):
        u, v = [leg for leg in range(4) if leg not in (x, y)]
        for s, t in ((u, v), (v, u)):
            inner = legs[x] + legs[s]
            if np.hypot(*inner) < 1e-9:
                continue
            total += (4*fields[x] @ operator_kernels(-legs[s], inner, legs[x])
                      * (fields[y] @ operator_kernels(-legs[t], legs[y] + legs[t], legs[y]))
                      * fields[u][0]*fields[v][0]*power(size[u])*power(size[v])*power(np.hypot(*inner)))
    for x in range(4):
        others = [leg for leg in range(4) if leg != x]
        moved = [-legs[leg].copy() for leg in others]
        moved[1] = moved[1]*(1 + 1e-6)  # Two of the three cancel: a hair from it, where the kernels are finite.
        for kernel in range(1, len(OPERATORS)):
            total += (6*fields[x][kernel]*third_order(kernel, *moved, legs[x])
                      * np.prod([fields[leg][0]*power(size[leg]) for leg in others]))
    return total


def kernels():
    model = made(massless(), {"roman_A2_1": 0.5, "roman_BTA_1": 1.0})
    cov = covariance_from_model(model, dict(point), massless(), low=True)
    cov.model.activate()
    interface = cov._covariance_bindings()
    unused, weight, corner = angular_rule(nquad=128, npanel=20, interface=interface)

    # 1.
    k = np.geomspace(0.02, 5, 9)
    x, y, r = tree_tables(k, np.ones(1), lambda shell, q: power(q), corner, weight, ["F2"])
    ours = (x[0, 0] + x[0, 0].transpose(1, 0, 2) + 4*y[0, 0])[..., 0]
    first, second = np.triu_indices(9)
    pk = np.array([power(k[first]), power(k[second])])
    ps = power(np.sqrt((k[first] - k[second])[:, None]**2 + 2*(k[first]*k[second])[:, None]*corner))
    average = np.empty((3, first.size))
    from pycosmolike.kernels.covariance import _paired_f3_cov_nb, _tree_averages_cov_nb
    _tree_averages_cov_nb(k[first], k[second], pk[0], pk[1], corner, weight, ps, average)
    f3 = np.array([12*_paired_f3_cov_nb(a, b)*p*p*q + 12*_paired_f3_cov_nb(b, a)*q*q*p
                   for a, b, p, q in zip(k[first], k[second], *pk)])
    away = np.max(np.abs(ours[first, second]/(average[2] - f3) - 1))
    # P is read linearly at steps of 0.01 in ln q, which leaves about 1e-5.
    check(f"the matter's terms against the core's averages: {away:.1e}", away < 5e-5)

    # 2. Two fields with a galaxy's operators and two with an alignment's, in every order of the pairs.
    rng = np.random.default_rng(2)
    fields = rng.uniform(0.5, 1.5, (4, 5))
    k = np.array([0.4, 1.1])
    tables = [table[..., 0] for table in tree_tables(k, np.ones(1), lambda shell, q: power(q), corner, weight,
                                                     list(OPERATORS))]
    coefficients = {name: fields[:, a, None] for a, name in enumerate(OPERATORS)}  # [nfield][one shell]
    linear, both, single = pair_coefficients(coefficients, np.array([[0, 0, 1], [0, 2, 3]]))
    x, y, r = tables
    i, j = 0, 1
    total = 0.0
    for a in range(5):
        if a:
            total += single[a, 0]*linear[1]*r[a, i, j] + linear[0]*single[a, 1]*r[a, j, i]
        for b in range(5):
            total += both[a, b, 0]*linear[1]*x[a, b, i, j] + linear[0]*both[a, b, 1]*x[a, b, j, i]
            total += single[a, 0]*single[b, 1]*y[a, b, i, j]
    total = total[0]
    keep = np.flatnonzero(corner > 1e-9)
    brute = sum(weight[t]*enumerated(k[0], k[1], corner[t] - 1, fields) for t in keep)
    check(f"the trispectrum of four fields: {total:.6e} against every contraction {brute:.6e}, "
          f"{abs(total/brute - 1):.1e}", abs(total/brute - 1) < 1e-4)

    # 3.
    angle = 2*np.pi*(np.arange(720) + 0.5)/720
    k0 = np.array([1.0, 0.0])
    soft = 1e-7*np.array([np.cos(angle), np.sin(angle)]).T
    mean = np.mean([2*operator_kernels(p, k0 - p, k0) for p in soft], axis=0)
    want = [DENSITY_RESPONSE[name] + TIDAL_RESPONSE[name] for name in OPERATORS[1:]]
    check(f"the responses: {np.max(np.abs(mean[1:] - want)):.1e}", np.allclose(mean[1:], want, atol=1e-5))

    # 4.
    from pycosmolike._translated.cosmolike import pt_cfastpt, structs
    pt_cfastpt.get_FPT_IA()
    table = structs.FPTIA
    lnk = np.log(table.krange[0]) + np.arange(table.N)*np.log(table.krange[1]/table.krange[0])/table.N
    knots = np.geomspace(table.krange[0], table.krange[1], 3000)
    from pycosmolike._translated.cosmolike.cosmo3D import p_lin
    lnp = np.log([p_lin(float(q), 1.0) for q in knots])

    def p_of(q):
        return np.exp(np.interp(np.log(q), np.log(knots), lnp, left=-700, right=-700))

    ct, wt = np.polynomial.legendre.leggauss(120)
    phi = 2*np.pi*(np.arange(48) + 0.5)/48
    for target in (100.0, 1000.0):
        q = np.geomspace(knots[0]*1.01, knots[-1]*0.99, 1200)
        # One of the two momenta is the smaller: twice that half, so that the soft region sits at q -> 0 alone.
        qv = np.stack([q[:, None, None]*np.sqrt(1 - ct[None, :, None]**2)*np.sin(phi),
                       q[:, None, None]*np.sqrt(1 - ct[None, :, None]**2)*np.cos(phi)], -1)
        along = q[:, None, None]*ct[None, :, None]*np.ones(phi.size)
        # k along x; y in the plane of the sky, z the line of sight.
        p1 = np.stack([along, qv[..., 0], qv[..., 1]], -1)
        p2 = np.array([target, 0.0, 0.0]) - p1
        n1, n2 = np.sqrt(np.sum(p1**2, -1)), np.sqrt(np.sum(p2**2, -1))
        mu = np.sum(p1*p2, -1)/(n1*n2)
        f2 = 5/7 + 0.5*mu*(n1/n2 + n2/n1) + 2/7*mu**2
        u, v = p1/n1[..., None], p2/n2[..., None]
        fu, fv = u[..., 0]**2 - u[..., 1]**2, v[..., 0]**2 - v[..., 1]**2
        kernel = {"bta": 0.5*(fu + fv), "c2": mu*(u[..., 0]*v[..., 0] - u[..., 1]*v[..., 1]) - (fu + fv)/3}
        half = (n1 <= n2)*2.0
        measure = (np.gradient(np.log(q))*q**3)[:, None, None]*wt[None, :, None]*(2*np.pi/phi.size)/(2*np.pi)**3
        row = np.array([np.interp(np.log(target), lnk, table.tab[role][:table.N]) for role in range(10)])
        for name, slots in (("bta", (2, 3)), ("c2", (6, 7))):
            value = np.sum(half*measure*2*f2*kernel[name]*p_of(n1)*p_of(n2))
            print(f"  k = {target:g} H0/c, {name}: 22 term {value:.5e}; FAST-PT's rows {row[slots[0]]:.5e}, "
                  f"{row[slots[1]]:.5e}", flush=True)
            check(f"{name} at k = {target:g}: ratio {value/row[slots[0]]:.4f}", abs(value/row[slots[0]] - 1) < 0.02)


def response_by_hand(name, on, off, made_windows, more, bias=None):
    """The change of a shell's response against the one written out from the fields; `bias` is b1(z) of the third lens
    bin, by default the point's constant."""
    cov, lensing = made_windows
    geometry, rows = on["geometry"], on["rows"]
    modes = np.asarray(on["coarse_ell"]) + 0.5
    ns = cov._covariance_bindings()
    for label, row in (("w", (3, 2, 2)), ("gamma_t", (2, 2, 8 + 3)), ("xi+", (0, 2 + 8, 5 + 8))):
        row = int(np.flatnonzero((rows == row).all(axis=1))[0])
        entry, (probe, first, second) = 15*row + 7, rows[row]
        change = on["ssc_shell"][entry] - off["ssc_shell"][entry]
        wanted = np.zeros_like(change)
        for node in range(change.size):
            a, distance = geometry[0, node], geometry[2, node]
            power = ns.covariance_power(a=float(a), k=modes/distance, linear=False)
            power = cov._operators["compressed"].reshape(4, 15, -1)[probe, 7] @ power/distance**2
            one, two = cov.windows[first, node], cov.windows[second, node]
            b1 = more.get("roman_B1_3", point["roman_B1_3"]) if bias is None else bias(1/a - 1)
            if name == "b2":  # b2 = 0.5 in place of b1 in one leg.
                wanted[node] = 0.5/b1*{"w": 2*one*two, "gamma_t": one*two, "xi+": 0.0}[label]*power
            else:  # b_TA = 1: the alignments' window, the part of the sum that is not lensing's.
                aligned = [window - lensing[field, node] for field, window in ((first, one), (second, two))]
                wanted[node] = {"w": 0.0, "gamma_t": one*aligned[1],
                                "xi+": aligned[0]*two + one*aligned[1]}[label]*power
        size = np.max(np.abs(on["ssc_shell"][entry]))
        check(f"{name}, {label}: the shells' response made here, to {np.max(np.abs(change - wanted))/size:.1e} of the "
              f"largest, a change of {np.max(np.abs(wanted))/size:.1e}",
              np.max(np.abs(change - wanted)) < 1e-9*size and (np.max(np.abs(wanted)) > 1e-4*size) == (
                  label == "gamma_t" or (label == "w") == (name == "b2")))


def evolving():
    from pycosmolike._translated.cosmolike import redshift_spline
    tables, more = massless(), {f"roman_B2_{i+1}": 0.5 for i in range(8)}

    def run(**choices):
        cov = covariance_from_model(made(tables, more, bias_model=[1, 0, 0, 1, 0, 0]), dict(point, **more), tables,
                                    low=True, choices=choices)
        return cov, cov.compute()

    without, off = run()
    mean = redshift_spline.zmean(2)

    def b1(z):
        return point["roman_B1_3"]*(1 + z)/(1 + mean)

    response_by_hand("b2", run(nonlinear_bias="tree_level")[1], off, (without, without.windows), more, bias=b1)
    local = run(survey_mean="local")[1]
    row = int(np.flatnonzero((off["rows"] == (3, 2, 2)).all(axis=1))[0])
    entry, ns = 15*row + 7, without._covariance_bindings()
    modes, geometry = np.asarray(off["coarse_ell"]) + 0.5, off["geometry"]
    n = int(np.argmax(np.abs(without.windows[2])))
    totals = []
    for node in (n, n + 2):  # The response without any mean, from the two results: it is the same in both.
        a, distance = geometry[0, node], geometry[2, node]
        power = (without._operators["compressed"].reshape(4, 15, -1)[3, 7]
                 @ ns.covariance_power(a=float(a), k=modes/distance, linear=False))
        window = without.windows[2, node]
        whole = local["ssc_shell"][entry, node] + 2*b1(1/a - 1)*window**2*power/distance**2
        totals.append((off["ssc_shell"][entry, node] - whole)/window)  # -2 C_gg, the same on every shell.
    check(f"survey_mean local with an evolving bias: the projected mean left over, {totals[0]/totals[1] - 1:.1e} apart "
          "on two shells", abs(totals[0]/totals[1] - 1) < 1e-9)


def covariance(which="all"):
    tables = massless()
    options = {"alignments": "linear"}

    def run(m, more, **choices):
        return covariance_from_model(m, dict(point, **more), tables, low=True, choices=choices)

    if which in ("all", "zero"):
        plain = run(made(tables), {}, **options).compute()
        same = run(made(tables), {}, alignments="tatt", nonlinear_bias="tree_level").compute()
        check("zero amplitudes: the linear covariance, bit for bit",
              all(np.array_equal(plain[part], same[part]) for part in ("gaussian", "ssc", "cng")))
    for name, more in (("b2", {f"roman_B2_{i+1}": 0.5 for i in range(8)}),
                       ("TATT", {"roman_A2_1": 0.5, "roman_BTA_1": 1.0})):
        if which not in ("all", name):
            continue
        model = made(tables, more)
        without = run(model, more, **options)
        off = without.compute()
        lensing = run(made(tables, more), more)  # The windows without alignments: the sources' lensing alone.
        lensing.compute()
        made_windows = (without, lensing.windows)
        model = made(tables, more)
        on = run(model, more, alignments="tatt", nonlinear_bias="tree_level").compute()
        print(f"  {name}: {on['stages_s']['matter_trispectrum_connected']:.0f} s for the connected part's tables, "
              f"{off['stages_s']['matter_trispectrum_connected']:.0f} s without", flush=True)
        check(f"{name}: the Gaussian part untouched", np.array_equal(on["gaussian"], off["gaussian"]))
        response_by_hand(name, on, off, made_windows, more)
        size = np.sqrt(np.diag(on["total"]))
        ends = np.cumsum([0, 36*15, 36*15, 61*15, 8*15])
        for part in ("ssc", "cng"):
            moved = np.max(np.abs(on[part] - off[part])/np.outer(size, size))
            check(f"{name}, {part}: the largest change {moved:.1e} of sqrt(C_ii C_jj)", moved > 0)
            ratio = np.diag(on[part])/np.diag(off[part])
            print(f"  {name}, {part}: median ratio of the variances in xi+, xi-, gamma_t, w "
                  + ", ".join(f"{np.median(ratio[a:b]):.3f}" for a, b in zip(ends[:-1], ends[1:])), flush=True)
        low = np.linalg.eigvalsh(on["total"]/np.outer(size, size)).min()
        check(f"{name}: positive definite, least eigenvalue {low:.1e}", low > 0)
        check(f"{name}: symmetric", all(np.array_equal(on[part], on[part].T) for part in ("ssc", "cng")))


if PART in ("all", "kernels"):
    kernels()
if PART in ("all", "evolving"):
    evolving()
if PART not in ("kernels", "evolving"):
    covariance(PART)
print("PASS" if not fails else f"FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
