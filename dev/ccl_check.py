"""An independent check of the real-space 3x2pt data vector: pycosmolike against the Core Cosmology Library (CCL).

The same survey (n(z), photo-z shifts, linear galaxy bias, NLA alignments, shear calibration), the same angular bins,
and the same point, computed by CCL's own tracers, Limber (and non-Limber) projection, and Hankel transforms, then
averaged over each angular bin as CosmoLike's bin-averaged Legendre sums are. Two levels:

  provider   CCL reads the provider's nonlinear matter power spectrum (the camb.npz tables pycosmolike reads), so
             the difference is that of the projections, the kernels, and the background (CCL's own distances and
             growth from the same parameters);
  camb       CCL runs CAMB itself (Halofit, Takahashi's version), so the difference is the whole chain's.

What cannot be matched is named in the output (docs/checks/independent.md): CosmoLike's non-Limber w(theta) and
gamma_t at low multipoles, w(theta) with redshift-space distortions (CCL's FKEM non-Limber is used below
`--l-limber`; RSD in clustering alone, as CosmoLike has them),
the details of the n(z) histogram's reconstruction, and CosmoLike's own growth table in the alignment amplitude.

CCL (pyccl, BSD-3-Clause) is used here only as an outside reference; nothing of it enters the package.

Usage (from the repository's top folder, in an environment with pyccl):
  python dev/ccl_check.py <dataset folder> <dataset file> <params.json> <camb.npz> <out folder> [options]
Options: --level provider|camb|both (default both), --l-limber L (default 200; 0 for Limber only),
         --nell N (log-spaced multipoles beyond 100, default 400), --method mixed|fftlog|Bessel (default mixed:
         CCL's flat-sky FFTLog for xi+- (CCL has no full-sky xi+-) and gamma_t (its full-sky Legendre sum takes about
         9 minutes a spectrum), its full-sky Legendre sum for w).
Writes <out folder>/ccl_<level>.npy (CCL's vector), pycosmolike.npy, and ccl_check.json (the comparison).
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # this repository
from pycosmolike import Config, Likelihood, Model  # noqa: E402

C1_RHOCRIT = 0.01389  # CosmoLike's C_1 rho_crit (pycosmolike.tracers.shear); CCL's is 5e-14 RHO_CRITICAL.
ONEPLUSZ0 = 1.62  # The pivot 1 + z0 of IA_REDSHIFT_EVOLUTION (CosmoLike's set_nuisance_IA).


def pycosmolike_vector(folder, dataset, params, camb):
    cfg = Config.from_dataset(folder, dataset)
    model = Model.from_config(cfg)
    like = Likelihood.from_config(cfg, model.layout)
    like.apply()
    t0 = time.perf_counter()
    model.update(params, camb)
    dv = model.compute_data_vector(like.mask)
    return cfg, model, like, dv, time.perf_counter() - t0


def nz_table(folder, name):
    t = np.loadtxt(os.path.join(folder, name))
    return t[:, 0], t[:, 1:]


def shifted(z, n, dz):
    """n(z - dz) on the grid z, zero outside the table (CosmoLike's shift; the table normalized afterwards)."""
    out = np.interp(z - dz, z, n, left=0.0, right=0.0)
    norm = np.trapezoid(out, z)
    return out/norm if norm > 0 else out


def ccl_cosmology(ccl, p, camb, level, kmax=5.0):
    h = p["H0"]/100.0
    mnu = p.get("mnu", 0.06)
    omch2 = (p["omegam"] - p["omegab"])*h**2 - (mnu*(3.046/3)**0.75)/94.0708
    kw = dict(Omega_c=omch2/h**2, Omega_b=p["omegab"], h=h, n_s=p["ns"], A_s=1e-9*p["As_1e9"], m_nu=mnu,
              mass_split="single", Neff=3.046, T_CMB=2.7255)
    if level == "camb":
        return ccl.Cosmology(**kw, transfer_function="boltzmann_camb", matter_power_spectrum="camb",
                             extra_parameters={"camb": {"halofit_version": "takahashi", "kmax": kmax,
                                                        "dark_energy_model": "ppf"}}), (None, None)
    cosmo = ccl.Cosmology(**kw, transfer_function="eisenstein_hu", matter_power_spectrum="linear")
    # The provider's tables: lnP in (Mpc/h)^3 on k in h/Mpc, flattened with z fastest.
    lk = np.asarray(camb["log10k_2D"]); z2 = np.asarray(camb["z_2D"])
    lnp = np.asarray(camb["lnP_nonlinear"]).reshape(lk.size, z2.size)  # [k, z]
    a = 1.0/(1.0 + z2[::-1])
    k_mpc = 10.0**lk*h
    pk = np.exp(lnp[:, ::-1].T)/h**3  # [a, k], Mpc^3
    pk2d = ccl.Pk2D(a_arr=a, lk_arr=np.log(k_mpc), pk_arr=np.log(pk), is_logp=True, extrap_order_lok=1,
                    extrap_order_hik=2)
    lnpl = np.asarray(camb["lnP_linear"]).reshape(lk.size, z2.size)
    pk2d_lin = ccl.Pk2D(a_arr=a, lk_arr=np.log(k_mpc), pk_arr=np.log(np.exp(lnpl[:, ::-1].T)/h**3), is_logp=True,
                        extrap_order_lok=1, extrap_order_hik=2)
    return cosmo, (pk2d, pk2d_lin)


def ccl_vector(ccl, cfg, model, p, camb, folder, level, l_limber, nell, method):
    layout = model.layout
    cosmo, pk = ccl_cosmology(ccl, p, camb, level)
    zs, ns = nz_table(folder, cfg.survey.source_nz_file)
    zl, nl = nz_table(folder, cfg.survey.lens_nz_file)
    pre = cfg.tracers.param_prefix
    nsrc, nlens = ns.shape[1], nl.shape[1]
    dzs = [p.get(f"{pre}DZ_S{i+1}", 0.0) for i in range(nsrc)]
    dzl = [p.get(f"{pre}{cfg.tracers.lens_photoz_param}{i+1}", 0.0) for i in range(nlens)]
    m = [p.get(f"{pre}M{i+1}", 0.0) for i in range(nsrc)]
    b1 = [p.get(f"{pre}B1_{i+1}", 1.0) for i in range(nlens)]
    a1, eta = p.get(f"{pre}A1_1", 0.0), p.get(f"{pre}A1_2", 0.0)
    zz = np.linspace(0.0, 4.0, 801)
    a_ia = a1*((1.0 + zz)/ONEPLUSZ0)**eta*C1_RHOCRIT/(5e-14*ccl.physical_constants.RHO_CRITICAL)
    # No alignment tracer at A1 = 0: CCL's FKEM refuses a transfer function that is zero everywhere.
    ia = dict(ia_bias=(zz, a_ia), use_A_ia=True) if a1 != 0.0 else {}
    src = [ccl.WeakLensingTracer(cosmo, dndz=(zs, shifted(zs, ns[:, i], dzs[i])), **ia) for i in range(nsrc)]
    # RSD in clustering alone, as CosmoLike's (include_RSD_GG; its gamma_t has none): two sets of lens tracers.
    lens, lens_gs = ([ccl.NumberCountsTracer(cosmo, has_rsd=rsd, dndz=(zl, shifted(zl, nl[:, i], dzl[i])),
                                             bias=(zl, np.full(zl.size, b1[i])), mag_bias=None)
                      for i in range(nlens)] for rsd in (True, False))
    ell = np.unique(np.concatenate([np.arange(2, 101), np.geomspace(101, 1e5, nell).astype(int)])).astype(float)

    def cl(t1, t2, nonlimber):
        # The provider's nonlinear and linear spectra (FKEM's non-Limber part reads the linear one), or CCL's own.
        kw = dict(p_of_k_a=pk[0], p_of_k_a_lin=pk[1]) if pk[0] is not None else {}
        if nonlimber and l_limber > 0:
            kw.update(l_limber=int(l_limber), non_limber_integration_method="FKEM")
        return ccl.angular_cl(cosmo, t1, t2, ell, **kw)

    # Fine angular grids inside each bin, averaged with the area weight sin(theta), as the bin-averaged sums are.
    edges = np.exp(np.linspace(math.log(layout.vt[0]), math.log(layout.vt[1]), layout.ntheta + 1))
    nsub = 20
    fine = [np.linspace(edges[i], edges[i+1], nsub) for i in range(layout.ntheta)]
    tdeg = np.degrees(np.concatenate(fine))

    fallbacks = []

    def binned(cls, kind):
        meth = method if method != "mixed" else ("Legendre" if kind == "NN" else "fftlog")
        try:
            xi = ccl.correlation(cosmo, ell=ell, C_ell=cls, theta=tdeg, type=kind, method=meth)
        except Exception:
            # FFTLog splines ln C, so a spectrum that changes sign fails: the transform is linear, so transform
            # C + D and D, both positive (D = |C| + 1e-3 max|C|), and subtract.
            if meth != "fftlog":
                raise
            d = np.abs(cls) + 1e-3*np.max(np.abs(cls))
            xi = (ccl.correlation(cosmo, ell=ell, C_ell=cls + d, theta=tdeg, type=kind, method=meth)
                  - ccl.correlation(cosmo, ell=ell, C_ell=d, theta=tdeg, type=kind, method=meth))
            fallbacks.append(kind)
        out = np.empty(layout.ntheta)
        for i, t in enumerate(fine):
            w = np.sin(t)
            out[i] = np.trapezoid(xi[i*nsub:(i+1)*nsub]*w, t)/np.trapezoid(w, t)
        return out

    xip, xim, gt, ww = [], [], [], []
    for (i, j) in layout.shear_pairs:
        c = cl(src[i], src[j], False)
        f = (1 + m[i])*(1 + m[j])
        xip.append(f*binned(c, "GG+")); xim.append(f*binned(c, "GG-"))
    for (l, s) in layout.ggl_pairs:
        c = cl(lens_gs[l], src[s], True)
        gt.append((1 + m[s])*binned(c, "NG"))
    for (i, j) in layout.clustering_pairs:
        c = cl(lens[i], lens[j], True)
        ww.append(binned(c, "NN"))
    dv = np.concatenate([np.concatenate(xip), np.concatenate(xim), np.concatenate(gt), np.concatenate(ww)])
    assert dv.size == layout.ndata, (dv.size, layout.ndata)
    # Background: CCL's comoving distance against the provider's table (both in Mpc/h).
    z1, chi = np.asarray(camb["z_1D"]), np.asarray(camb["chi"])
    sel = (z1 > 0.05) & (z1 < 4.0)
    chi_ccl = ccl.comoving_radial_distance(cosmo, 1.0/(1.0 + z1[sel]))*p["H0"]/100.0
    return dv, float(np.max(np.abs(chi_ccl/chi[sel] - 1.0))), len(fallbacks)


def compare(layout, like, a, b):
    """Per block: max and median |a/b - 1| over the kept entries; Delta chi^2 under the challenge's covariance."""
    mask = like.mask > 0
    names = ["xi+", "xi-", "gammat", "w"]
    n_xi = layout.sizes[0]//2
    starts = [layout.starts[0], layout.starts[0] + n_xi, layout.starts[1], layout.starts[2]]
    sizes = [n_xi, n_xi, layout.sizes[1], layout.sizes[2]]
    out = {}
    d = (a - b)[mask]
    out["dchi2"] = float(d @ like.inv_cov_sqzd @ d)
    sig = np.sqrt(np.diag(like.cov_sqzd))
    out["max_sigma"] = float(np.max(np.abs(d)/sig))
    idx = np.flatnonzero(mask)
    for name, s, n in zip(names, starts, sizes):
        k = (idx >= s) & (idx < s + n)
        r = np.abs(a[idx[k]]/b[idx[k]] - 1.0)
        dk = d[k]
        sub = like.cov_sqzd[np.ix_(k, k)]
        out[name] = dict(kept=int(k.sum()), max_frac=float(r.max()), median_frac=float(np.median(r)),
                         dchi2_block=float(dk @ np.linalg.solve(sub, dk)), max_sigma=float(np.max(np.abs(dk)/sig[k])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("dataset"); ap.add_argument("params"); ap.add_argument("camb")
    ap.add_argument("out")
    ap.add_argument("--level", default="both", choices=["provider", "camb", "both"])
    ap.add_argument("--l-limber", type=float, default=200.0)
    ap.add_argument("--nell", type=int, default=400)
    ap.add_argument("--method", default="mixed")
    a = ap.parse_args()
    import pyccl as ccl
    os.makedirs(a.out, exist_ok=True)
    p = json.load(open(a.params))
    camb = dict(np.load(a.camb))
    cfg, model, like, dv, t_py = pycosmolike_vector(a.folder, a.dataset, p, camb)
    np.save(os.path.join(a.out, "pycosmolike.npy"), dv)
    res = dict(ccl_version=ccl.__version__, params=os.path.basename(a.params), l_limber=a.l_limber, nell=a.nell,
               method=a.method, time_pycosmolike=t_py,
               chi2_pycosmolike=float(like.chi2(dv)))
    levels = ["provider", "camb"] if a.level == "both" else [a.level]
    for lev in levels:
        t0 = time.perf_counter()
        v, dchi, nfall = ccl_vector(ccl, cfg, model, p, camb, a.folder, lev, a.l_limber, a.nell, a.method)
        t = time.perf_counter() - t0
        np.save(os.path.join(a.out, f"ccl_{lev}.npy"), v)
        res[lev] = dict(time=t, chi_max_frac=dchi, sign_changing_spectra=nfall, chi2_ccl=float(like.chi2(v)),
                        against_pycosmolike=compare(model.layout, like, v, dv))
        print(lev, json.dumps(res[lev], indent=1), flush=True)
    json.dump(res, open(os.path.join(a.out, "ccl_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
