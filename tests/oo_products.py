"""The families' products against the legacy functions on the same inputs (after the setup and the ML point).

Usage: python oo_products.py <repo>
"""
import json
import os
import sys

import numpy as np

repo = sys.argv[1]
sys.path.insert(0, repo)
from pycosmolike.config import Config  # noqa: E402
from pycosmolike.model import Model  # noqa: E402
from pycosmolike.legacy.cosmolike import generic_interface as gi, structs  # noqa: E402

B = os.environ["PYCOSMOLIKE_BUILD"]
params = json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json")))
params.update({f"roman_PM{i}": 0.1*i for i in range(1, 9)})
m = Model.from_config(Config.from_dataset(os.path.join(B, "dc1_real"), "dc1.dataset"))
m.update(params, dict(np.load(os.path.join(B, "camb_dc1_real_ml.npz"))))
ok = True


def check(name, a, b):
    global ok
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    same = a.shape == b.shape and np.array_equal(a.view(np.uint64), b.view(np.uint64))
    ok &= same
    print(f"{name}: {a.shape} {'identical' if same else 'DIFFERENT'}")


# Tracers: the point mass against PointMass::get_pm.
theta = gi.compute_binning_real_space()
pm = gi.PointMass.get_instance()
nl, ns = structs.redshift.clustering_nbin, structs.redshift.shear_nbin
check("GalaxyDensity.point_mass",
      [[[m.lenses.point_mass(l, s, t) for t in theta] for s in range(ns)] for l in range(nl)],
      [[[pm.get_pm(l, s, t) for t in theta] for s in range(ns)] for l in range(nl)])
if hasattr(m, "two_point"):
    from pycosmolike.legacy.cosmolike import cosmo2D, redshift_spline as rs
    from pycosmolike.legacy.cosmolike import structs as st
    T, nt = m.two_point, st.Ntable.Ntheta
    xp, xm = T.xi_pm()
    npairs = st.tomo.shear_Npowerspectra
    check("TwoPoint.xi_pm +", xp, [[cosmo2D.xi_pm_tomo(1, i, rs.Z1(p), rs.Z2(p), 1) for i in range(nt)]
                                   for p in range(npairs)])
    check("TwoPoint.xi_pm -", xm, [[cosmo2D.xi_pm_tomo(-1, i, rs.Z1(p), rs.Z2(p), 1) for i in range(nt)]
                                   for p in range(npairs)])
    lg, lgg = int(st.like.adopt_limber[st.LIMBER_GS]), int(st.like.adopt_limber[st.LIMBER_GG])
    check("TwoPoint.gamma_t", T.gamma_t(), [[cosmo2D.w_gammat_tomo(i, rs.ZL(p), rs.ZS(p), lg) for i in range(nt)]
                                            for p in range(st.tomo.ggl_Npowerspectra)])
    check("TwoPoint.w", T.w(), [[cosmo2D.w_gg_tomo(i, p, p, lgg) for i in range(nt)]
                                for p in range(st.tomo.clustering_Npowerspectra)])
if hasattr(m, "layout"):
    from pycosmolike.legacy.cosmolike import redshift_spline as rs
    L = m.layout
    check("Layout.theta", L.theta, theta)
    check("Layout.sizes", L.sizes, gi.compute_data_vector_Mx2pt_N_sizes(0, 3))
    check("Layout.starts", L.starts, gi.compute_data_vector_Mx2pt_N_starts(0, 3, np.array([0, 1, 2], np.int32)))
    check("Layout.shear_pairs", L.shear_pairs, [[rs.Z1(i), rs.Z2(i)] for i in range(structs.tomo.shear_Npowerspectra)])
    check("Layout.ggl_pairs", L.ggl_pairs, [[rs.ZL(i), rs.ZS(i)] for i in range(structs.tomo.ggl_Npowerspectra)])
print("ALL IDENTICAL" if ok else "SOME DIFFER")
