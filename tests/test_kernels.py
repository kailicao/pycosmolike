"""Each Numba kernel against the plain Python loop it replaces, on the DC1 setup (accel.py).

The covariance's cases: the forecast is initialized once on the Python module (as cov_run.py does, at the
real-space ML point). The data vector's cases: the likelihood's setup (driver.py) at the same point, with the
multipoles cut to LMAX = 3000 so that the plain loops run in about a minute. Then each public function that uses
a kernel is called twice on the same inputs, with accel.USE_NUMBA False (the plain loop, the reference) and True,
and the outputs are compared bit for bit (their 64-bit patterns): the kernels keep the plain loops' operations
and order, so they should agree to the last bit, and any difference is printed in units of the output's largest
value. The data vector's functions keep caches keyed on Ntable.random, which each run redraws, so that both runs
compute everything.

Usage: python test_kernels.py  (ONLY=word1,word2 runs only the cases whose names contain one of the words)
"""
import json
import os
import random
import sys

import numpy as np

import cov_run
import driver

sys.path.insert(0, driver.REPO)
from pycosmolike.legacy import accel  # noqa: E402


THREADS = [int(n) for n in os.environ.get("THREADS", "1,4,8").split(",")]


def both(f):
    """f() with the plain loops, then with the kernels on each number of threads in THREADS (the parallel kernels'
    results must not depend on it): [plain, [(threads, kernels' result), ...]]."""
    accel.USE_NUMBA = False
    ref = f()
    accel.USE_NUMBA = True
    new = []
    for n in THREADS:
        accel.set_threads(n)
        new.append((n, f()))
    accel.set_threads(int(os.environ.get("PYCOSMOLIKE_THREADS", accel.DEFAULT_THREADS)))
    return ref, new


def report(name, ref, new):
    ok = True
    for key in ref:
        a, b = np.asarray(ref[key], dtype=float), np.asarray(new[key], dtype=float)
        same = a.shape == b.shape and np.array_equal(np.ascontiguousarray(a).view(np.uint64),
                                                     np.ascontiguousarray(b).view(np.uint64))
        scale = np.max(np.abs(a)) or 1.0
        with np.errstate(invalid="ignore"):
            diff = np.max(np.abs(a - b))/scale if a.shape == b.shape else np.inf
        ok &= same
        print(f"{name}\t{key}\t{a.shape}\t{'identical' if same else f'max |diff|/scale {diff:.2e}'}", flush=True)
    return ok


def data_vector_cases(ci):
    """The data vector's cases (their setup is done by the caller, after the covariance's cases)."""
    from pycosmolike.legacy.cosmolike import basics, cosmo2D, generic_interface, structs
    rng = np.random.default_rng(2)

    # Tables of 50 nodes from ln 20 in steps of 0.05; multipoles 3..2998, below and beyond the grid (the clamped edge
    # segments), in vector passes and a scalar tail.
    tab = rng.normal(size=(2, 50))
    ln_ell = np.zeros(3001)
    ln_ell[1:] = np.log(np.arange(1, 3001))

    def interp():
        out = {}
        for ntab in (1, 2):
            o = np.zeros((2, 3001))
            cosmo2D.limber_fill_interp(ntab, [tab[0], tab[1]][:ntab], [o[0], o[1]][:ntab], 3, 2999, ln_ell,
                                       np.log(20.0), 1.0/0.05, 50)
            out[f"ntab {ntab}"] = o
        return out

    pl, cl = rng.normal(size=(15, 3001)), rng.normal(size=(2, 7, 3001))

    def sums():
        w = np.zeros(7*15)
        cosmo2D.legendre_sums(7, 15, 1, 3001, pl, cl[0], w)
        xp, xm = np.zeros(7*15), np.zeros(7*15)
        cosmo2D.legendre_sums_xipm(7, 15, 1, 3001, pl, -pl, cl[0], cl[1], xp, xm)
        return {"w": w, "xi+": xp, "xi-": xm}

    filt = rng.normal(size=3001)

    def sums_filtered():
        from pycosmolike.legacy.cosmolike import cosmo2D_scuts
        w = np.zeros(7*15)
        cosmo2D_scuts.legendre_sums_filtered(7, 15, 1, 3001, pl, filt, cl[0], w)
        w2 = np.zeros(8*4)
        cosmo2D_scuts.legendre_sums_filtered(8, 4, 2, 2999, pl[:4], filt, [cl[1, j] for j in range(7)] + [cl[0, 0]],
                                             w2)
        return {"7 x 15": w, "8 x 4, rows as a list": w2}

    # Coarse tables of 13 x 17 and 128 x 48 nodes (strided views, as malloc4d's planes are) onto fine grids with a
    # scalar tail of 3 columns, none, and an unchanged size.
    grids = [(nxc, nyc, nxf, nyf, rng.normal(size=(nxc, nyc + 5))[:, :nyc])
             for nxc, nyc, nxf, nyf in ((13, 17, 50, 63), (128, 48, 256, 512), (9, 8, 9, 8))]

    def spline2d():
        out = {}
        for nxc, nyc, nxf, nyf, zc in grids:
            zf = np.zeros((nxf, nyf + 3))
            basics.spline2d_upsample_uniform(zc, nxc, nyc, 0.07, 0.11, zf[:, :nyf], nxf, nyf)
            out[f"{nxc}x{nyc} -> {nxf}x{nyf}"] = zf
        return out

    def realspace():
        # Every cache keyed on Ntable.random is rebuilt: the bin averages, the Limber tables of all three probes,
        # the lensing efficiencies, and the non-Limber gamma_t and w (FFTLog), as the likelihood's setup selects
        # (adopt_limber_gs = adopt_limber_gg = 0).
        structs.Ntable.random = np.uint64(random.getrandbits(64))
        xp, xm = ci.xi_pm_tomo()
        return {"xi+": xp, "xi-": xm, "gammat": ci.w_gammat_tomo(), "w": ci.w_gg_tomo()}

    def radial_twins():
        # The twins of the radial weights and their links (W_kappa, W_source, W_mag, W_gal, g_tomo, g_lens, the IA
        # amplitudes, gb1, gbmag), called one value at a time from Python, against the plain functions: 600 scale
        # factors over (0, 1), both ends of the efficiency tables included, every bin.
        from pycosmolike.legacy.cosmolike import IA, bias, radial_weights, redshift_spline
        structs.Ntable.random = np.uint64(random.getrandbits(64))
        gt, gl = redshift_spline.g_tomo_args(), redshift_spline.g_lens_args()
        aa = np.concatenate([np.linspace(1e-3, 0.999, 590), [gt[2], gt[2]*(1 + 1e-15), gl[2], 1 - gt[4], 0.9999995,
                                                               gt[3], gl[2]*(1 - 1e-15), 0.5, 0.25, 0.99]])
        ns, nl = structs.redshift.shear_nbin, structs.redshift.clustering_nbin
        out = {k: np.zeros((aa.size, 8)) for k in ("W_kappa", "W_source", "W_mag", "W_gal", "C1", "C2", "BTA",
                                                    "gb1", "gbmag")}
        if accel.USE_NUMBA:
            om = float(structs.cosmology.Omega_m)
            nzs, nzl = redshift_spline.nz_source_photoz_args(), redshift_spline.nz_lens_photoz_args()
            ia, b = IA.IA_args(), bias.bias_args()
        for i, a in enumerate(aa):
            fK, h, gf, z = 0.3 + a, 1.0 + 0.5*a, 0.4 + 0.6*a, 1.0/a - 1.0
            for b_ in range(ns):
                if accel.USE_NUMBA:
                    vals = (radial_weights._W_kappa_nb(a, fK, b_, om, gt), radial_weights._W_source_nb(a, b_, h, nzs),
                            IA._IA_A1_Z1_nb(a, gf, b_, ia), IA._IA_A2_Z1_nb(a, gf, b_, ia),
                            IA._IA_BTA_Z1_nb(a, gf, b_, ia))
                else:
                    vals = (radial_weights.W_kappa(a, fK, b_), radial_weights.W_source(a, b_, h),
                            IA.IA_A1_Z1(a, gf, b_), IA.IA_A2_Z1(a, gf, b_), IA.IA_BTA_Z1(a, gf, b_))
                for k, v in zip(("W_kappa", "W_source", "C1", "C2", "BTA"), vals):
                    out[k][i, b_] = v
            for b_ in range(nl):
                if accel.USE_NUMBA:
                    vals = (radial_weights._W_mag_nb(a, fK, b_, om, gl), radial_weights._W_gal_nb(a, b_, h, nzl),
                            bias._gb1_nb(z, b_, b), bias._gbmag_nb(z, b_, b))
                else:
                    vals = (radial_weights.W_mag(a, fK, b_), radial_weights.W_gal(a, b_, h), bias.gb1(z, b_),
                            bias.gbmag(z, b_))
                for k, v in zip(("W_mag", "W_gal", "gb1", "gbmag"), vals):
                    out[k][i, b_] = v
        return out

    def growth():
        # set_growth's growth rate (row 2 of cosmology.G) from the challenge's G(z), recomputed on each call.
        from pycosmolike.legacy.cosmolike import generic_interface as gi
        c = np.load(os.path.join(driver.BUILD, "camb_dc1_real_ml.npz"))
        forced = gi.force_cache_update_test
        gi.force_cache_update_test = 1
        gi.set_growth(np.asarray(c["z_G"], dtype=float), np.asarray(c["G"], dtype=float))
        gi.force_cache_update_test = forced
        return {"G": structs.cosmology.G.copy()}

    def nodes():
        # create_cosmo_nodes on four ranges of the scale factor (rules of 96, 64, 33, and 7 points; one to a = 1).
        from pycosmolike.legacy import gsl
        out = {}
        for amin, amax, n in ((0.2, 0.999, 96), (0.3, 0.7, 64), (0.25, 1.0, 33), (0.5, 0.5001, 7)):
            cn = cosmo2D.create_cosmo_nodes(amin, amax, gsl.gsl_integration_glfixed_table_alloc(n))
            out[f"nodes [{amin}, {amax}], {n} points"] = np.array(cn.data)
        return out

    def finite():
        # finite_cov's scan: small and large arrays (the large ones in chunks), clean or with one NaN or infinity.
        from pycosmolike.legacy.cosmolike.covariances import components_interface_cov as cic
        out = {}
        for n in (1, 7, 4097, cic.FINITE_COV_PARALLEL_MIN - 1, cic.FINITE_COV_PARALLEL_MIN, 200001):
            answers = []
            for bad, where in ((None, 0), (np.nan, 0), (np.inf, n//2), (-np.inf, n - 1), (np.nan, n - 1)):
                y = np.linspace(-3.0, 3.0, n)
                if bad is not None:
                    y[where] = bad
                try:
                    cic.finite_cov(y, "y")
                    answers.append(1.0)
                except SystemExit:
                    answers.append(0.0)
            out[f"finite_cov, {n} elements"] = np.array(answers)
        return out

    def remainder():
        # gsl._remainder_array against math.remainder: random values, exact multiples, ties, zeros of both signs.
        from pycosmolike.legacy import gsl
        import math
        two_pi = 2.0 * math.pi
        r = np.random.default_rng(5)
        x = np.concatenate([r.uniform(-4000.0, 4000.0, 20000), r.normal(0.0, 1e-3, 2000),
                            two_pi * np.arange(-40, 41), two_pi * (np.arange(-40, 41) + 0.5),
                            np.pi * np.arange(-9, 10), [0.0, -0.0, 5e-324, -5e-324, 1e300, -1e300]])
        return {"math.remainder": np.array([math.remainder(v, two_pi) for v in x.tolist()]) if not accel.USE_NUMBA
                else gsl._remainder_array(x, two_pi)}

    def fft_rows():
        # fftw_execute_dft_c2r_rows: batches below and above the size given to threads, against row-by-row calls.
        from pycosmolike.legacy import fftw
        r = np.random.default_rng(11)
        out = {}
        for rows, n in ((3, 1024), (16, 1512), (24, 4096), (7, 32768), (400, 1512), (1, 131072)):
            spec = r.standard_normal((rows, n//2 + 1)) + 1j*r.standard_normal((rows, n//2 + 1))
            spec *= np.exp(r.uniform(-30.0, 30.0, spec.shape))
            plan = fftw.fftw_plan_dft_c2r_1d(n, None, None, fftw.FFTW_ESTIMATE)
            got = np.empty((rows, n))
            if accel.USE_NUMBA:
                fftw.fftw_execute_dft_c2r_rows(plan, spec, got)
            else:
                for i in range(rows):
                    fftw.fftw_execute_dft_c2r(plan, spec[i], got[i])
            out[f"c2r, {rows} rows of {n}"] = got
            x = r.standard_normal((rows, n))*np.exp(r.uniform(-30.0, 30.0, (rows, n)))
            plan = fftw.fftw_plan_dft_r2c_1d(n, None, None, fftw.FFTW_ESTIMATE)
            got = np.empty((rows, n//2 + 1), dtype=np.complex128)
            if accel.USE_NUMBA:
                fftw.fftw_execute_dft_r2c_rows(plan, x, got)
            else:
                for i in range(rows):
                    fftw.fftw_execute_dft_r2c(plan, x[i], got[i])
            out[f"r2c, {rows} rows of {n}"] = got
        return out

    def scale_cuts():
        # The scale cuts' first calls (LMAX 3000): dlnxi_pm/dlnk (its bin-averaged kernels and the dC_ss/dlnk table,
        # upsampled by spline2d_upsample_uniform) and RF of C_ss (the dlnC_ss/dlnk table, upsampled the same way).
        from pycosmolike.legacy.cosmolike import cosmo2D_scuts
        structs.Ntable.random = np.uint64(random.getrandbits(64))
        return {"dlnxi_pm/dlnk": cosmo2D_scuts.dlnxi_dlnk_pm_tomo_nointerp(1.0),
                "dC_ss/dlnk table": np.array(cosmo2D_scuts.dCss_.tab),
                "RF C_ss": np.array(ci.rf_C_ss_tomo_limber(1.0, 300.0, 2, 5))}

    ells = np.exp(np.log(30) + (np.arange(15) + 0.5)*(np.log(4000) - np.log(30))/15)

    def fourier():
        structs.Ntable.random = np.uint64(random.getrandbits(64))
        return {"EE": ci.C_ss_tomo_limber(ells)[0], "BB": ci.C_ss_tomo_limber(ells)[1],
                "gs": ci.C_gs_tomo_limber(ells), "gg": ci.C_gg_tomo_limber(ells), "gg non-Limber": ci.C_gg_tomo(ells)}

    tables = [os.path.join(driver.BUILD, "dc1_real", f) for f in ("dc1.mask", "challenge1.nz", "challenge1.modelvector",
                                                                     "cov_dc1")]
    tables += [os.path.join(driver.BUILD, "fourier", "dc1_fourier", f) for f in ("dc1.mask", "challenge1.modelvector",
                                                                                 "cov_dc1")]

    def read_table():
        return {os.path.relpath(f, driver.BUILD): generic_interface.read_table(f) for f in tables}

    # Texts the fast path must hand to the plain path or read as it does: comments (at line starts and indented),
    # tabs, blank lines, a line of spaces only, a ragged row, a number with garbage after it (strtod reads its
    # prefix), an infinity and an overflow, Windows line ends, signs and forms of the decimal literals.
    edge_texts = ["# c\n1 2\n\n3 4\n# d\n", "1\t2\n 3 4 \n\n\n5 6", "1 2\n   \n3 4\n", "1 2\n3\n", "1 2\n3e 4\n",
                  "1 inf\n", "1 1e999\n", "1 2\r\n3 4\r\n", "+1. -.5e-3\n2E+2 -0\n", " # c\n1 2\n", "1 2 # c\n",
                  "1 2\n3-4 5\n", "1 2\n- 5\n", "1 2\n.e1 5\n", "1 2\n1e5e3 4\n", "1 2\n3 4e\n", "1 2\n3. 4",
                  "1e-400 4.9e-324\n2.4703282292062328e-324 2.2250738585072011e-308\n"]

    def edge_cases():
        import tempfile
        out = {}
        with tempfile.TemporaryDirectory() as folder:
            for n, text in enumerate(edge_texts):
                f = os.path.join(folder, f"t{n}.txt")
                with open(f, "w", newline="") as handle:
                    handle.write(text)
                try:
                    out[repr(text)] = generic_interface.read_table(f)
                except (RuntimeError, SystemExit, IndexError, ValueError) as error:
                    out[repr(text)] = np.array([float(len(type(error).__name__))])  # the same kind of failure
        return out

    def inv_cov():
        ip = generic_interface.IP.get_instance()
        ip.set_inv_cov(os.path.join(driver.BUILD, "dc1_real", "cov_dc1"))
        return {"cov": ip.cov_masked_.copy(), "inv": ip.inv_cov_masked_.copy(),
                "cov sqzd": ip.cov_masked_sqzd_.copy(), "inv sqzd": ip.inv_cov_masked_sqzd_.copy()}
    hod = np.array([12.0, 0.3, 13.3, 12.5, 1.0, 1.0])  # lgMmin, sigma_lgM, lgM1, lgM0, alpha, f_c

    def halo_spectra():
        # p_gm's and p_gg's whole ln P tables, on 3 a rows per lens bin (Ntable.halo_na_lens) and 66 mass nodes (a
        # scalar tail of 2 after the four-node steps), with gc = 1 in the even bins (p_gm's same_conc) and 1.3 in the
        # odd ones; the coarse k rows reach both branches of nfw_um (table and asymptotic series).
        from pycosmolike.legacy.cosmolike import halo
        saved = structs.Ntable.halo_na_lens, structs.Ntable.halo_nm
        structs.Ntable.halo_na_lens, structs.Ntable.halo_nm = 3, 66
        try:
            for i in range(structs.redshift.clustering_nbin):
                ci.set_nuisance_hod(i, hod, 1.0 if i % 2 == 0 else 1.3)
            structs.Ntable.random = np.uint64(random.getrandbits(64))
            halo.p_gm(1.0, 0.7, 0)
            halo.p_gg(1.0, 0.7, 0, 0)
            return {"p_gm table": np.array(halo._p_gm_table), "p_gg table": np.array(halo._p_gg_table)}
        finally:
            structs.Ntable.halo_na_lens, structs.Ntable.halo_nm = saved
            structs.Ntable.random = np.uint64(random.getrandbits(64))

    def nfw_lanes():
        # nfw_um4 on 4096 random four-node sets (x from 1e-12 to 1e3, so below NFW_TMIN, in the table, and past
        # NFW_TASY, lanes mixed; xu = 50 and x = 50 exactly in a few), against the kernel's lane function.
        from pycosmolike.legacy.cosmolike import halo
        halo.nfw_table()
        r = np.random.default_rng(3)
        c = np.exp(r.uniform(np.log(0.05), np.log(100.0), size=(4096, 4)))
        x = np.exp(r.uniform(np.log(1e-12), np.log(1e3), size=(4096, 4)))
        x[:16, 0] = 50.0
        x[16:32, 1] = 50.0/(1.0 + c[16:32, 1])
        lnx, ln1c = np.log(x), np.log1p(c)
        out = np.empty((4096, 4))
        if accel.USE_NUMBA:
            n = halo.nfw_
            for s in range(4096):
                for lane in range(4):
                    out[s, lane] = halo._nfw_um4_lane_nb(n.tab[0], n.tab[1], n.lim[0], n.inv_spacing,
                                                         float(n.n_nodes - 2), c[s, lane], x[s, lane], lnx[s, lane],
                                                         ln1c[s, lane])
        else:
            for s in range(4096):
                out[s] = halo.nfw_um4(c[s], x[s], lnx[s], ln1c[s])
        return {"u m(c)": out}

    return [("limber_fill_interp", interp), ("legendre_sums, legendre_sums_xipm", sums),
            ("legendre_sums_filtered", sums_filtered), ("spline2d_upsample_uniform", spline2d),
            ("radial weight twins (W_kappa, W_source, W_mag, W_gal, IA, gb1, gbmag)", radial_twins),
            ("set_growth (the growth rate)", growth), ("create_cosmo_nodes", nodes),
            ("finite_cov", finite), ("gsl._remainder_array", remainder),
            ("fftw_execute_dft_c2r_rows, fftw_execute_dft_r2c_rows", fft_rows),
            ("xi_pm_tomo, w_gammat_tomo, w_gg_tomo (LMAX 3000)", realspace),
            ("C_ss_tomo_limber, C_gs_tomo_limber, C_gg_tomo_limber, C_gg_tomo (15 multipoles)", fourier),
            ("dlnxi_dlnk_pm_tomo_nointerp, rf_C_ss_tomo_limber (LMAX 3000)", scale_cuts),
            ("read_table (the challenge's tables)", read_table), ("read_table (edge cases)", edge_cases),
            ("IP_set_inv_cov", inv_cov), ("nfw_um4 lanes (_nfw_um4_lane_nb)", nfw_lanes),
            ("p_gm, p_gg tables (_halo_1h_coarse_nb; 3 a rows, 66 mass nodes)", halo_spectra)]


def main():
    ci = driver.load("py")
    res = True
    only = os.environ.get("ONLY")

    def selected(name):
        return not only or any(word in name for word in only.split(","))
    s = cov_run.settings_dc1(json.load(open(os.path.join(driver.HERE, "params", "dc1_real_ml.json"))))
    ell = np.array([2.0, 3.0, 10.0, 99.5, 1000.0, 31622.0])

    def spectra():
        d = ci.covariance.covariance_limber_spectra(ell=ell, a_edges=np.asarray(s["a_edges"], dtype=float),
                                                    nquad=int(s["radial_nquad"]), nwindow=int(s["nwindow"]),
                                                    include_ia=False, include_rsd=False, linear=False)
        return {k: v for k, v in d.items() if isinstance(v, np.ndarray)}
    rng = np.random.default_rng(1)
    nl = 5000
    cross = np.ascontiguousarray(rng.uniform(1e-10, 1e-8, (4, nl)))
    left, right = rng.normal(size=(15, nl)), rng.normal(size=(15, nl))

    def efficiency():
        from pycosmolike.legacy.cosmolike.covariances import spectra_cov
        amin = float(np.min(s["a_edges"]))
        return {"efficiency": np.array(spectra_cov.lensing_efficiency_cov(amin, int(s["nwindow"]), 8, 16))}

    nfield = 16
    gnell = 300
    spectra_g = rng.uniform(1e-10, 1e-8, (gnell, nfield, nfield))
    spectra_g = np.ascontiguousarray(spectra_g + spectra_g.transpose(0, 2, 1))
    b_g = np.ascontiguousarray(0.1*spectra_g[:, ::-1, ::-1])
    noise_g = rng.uniform(1e-9, 3e-9, nfield)
    rows_g = cov_run.observable_rows(nlens=8, nsource=8, excluded_gammat=s["excluded_gammat"])
    rows_g = np.ascontiguousarray(np.concatenate((rows_g[:2], rows_g[40:42], rows_g[80:82], rows_g[-2:])),
                                  dtype=np.int32)
    operators_g = np.ascontiguousarray(rng.normal(size=(4, 5, gnell)))
    pair_area_g = rng.uniform(1e-8, 1e-6, 5)

    def gaussian_matrix():
        out = {}
        for b_spectra in (np.empty(0), b_g):
            out[f"real, B {b_spectra.size > 0}"] = ci.covariance.covariance_gaussian_real(
                spectra=spectra_g, noise=noise_g, rows=rows_g, operators=operators_g, ell_min=2, area_sr=0.7,
                pair_area_sr2=pair_area_g, b_spectra=b_spectra)
        out["fourier"] = ci.covariance.covariance_gaussian_fourier(
            spectra=spectra_g, noise=noise_g, pairs=np.ascontiguousarray(rows_g[:, 1:]), operators=operators_g[0],
            ell_min=2, area_sr=0.7)
        return out

    def sigma2_tables():
        # The FFTLog tables of sigma^2 and its mass slope, rebuilt (the cache dropped) on each run.
        from pycosmolike.legacy.cosmolike import cosmo3D
        cosmo3D.sigma_fields_.table = None
        cosmo3D.sigma2_fields_build()
        return {"sigma2 tables": np.array(cosmo3D.sigma_fields_.table)}

    probes_c = np.array([0, 0, 1, 2, 2, 2, 3, 0, 3, 1], dtype=np.int32)
    window_c = rng.uniform(0.0, 1.0, (10, 300))
    projected_c = np.ascontiguousarray(rng.normal(size=(12, 12, 300)))
    measure_c = rng.uniform(0.5, 1.5, 300)

    def connected():
        return {"connected": ci.covariance.covariance_project_connected(probes=probes_c, pair_window=window_c,
                                                                        projected=projected_c, measure=measure_c)}

    def wick():
        return {"wick": ci.covariance.covariance_gaussian_wick(cross_spectra=cross, cross_noise=np.array(
            [3e-9, 0.0, 1e-9, 0.0]), ell_min=2, fsky=0.0585, include_noise_noise=False)}

    def project():
        return {"block": ci.covariance.covariance_project(left=left, right=right, weight=cross[0])}
    def nonlimber():
        d = ci.covariance.covariance_spectra(ell=np.arange(2.0, 40.0), a_edges=np.asarray(s["a_edges"], dtype=float),
                                             nquad=int(s["radial_nquad"]), nwindow=int(s["nwindow"]),
                                             include_ia=True, include_rsd=False, linear=False, nonlimber_lmax=39,
                                             nonlimber_nchi=int(s["nonlimber_nchi"]))
        return {k: v for k, v in d.items() if isinstance(v, np.ndarray)}

    def operators():
        edges = np.geomspace(2.5, 250.0, 16)*np.pi/(180*60)
        return {"operators": ci.covariance.covariance_realspace_operator(edges_rad=edges, ell_max=3000, nquad=64)}
    lnm_edges = np.asarray(s["lnm_edges"], dtype=float)
    halo_k = np.array([[0.0, 3.0, 30.0, 300.0, 3000.0], [1.0, 10.0, 100.0, 1000.0, 1.e5]])

    def halo_moments():
        i11, moments = ci.covariance.covariance_halo_moments(a=np.array([0.5, 0.71]), k=halo_k, lnm_edges=lnm_edges,
                                                             nquad=int(s["halo_mass_nquad"]), pair_moments=True)
        single, unused = ci.covariance.covariance_halo_moments(a=np.array([0.3]), k=halo_k[1:, 1:], lnm_edges=lnm_edges,
                                                               nquad=int(s["halo_mass_nquad"]), pair_moments=False)
        return {"i11": i11, "moments": moments, "i11 only": single}

    def halo_models():
        # The other fits' branches of the kernels: Sheth-Mo-Tormen bias (halo._hb1nu_core_nb) and Duffy
        # concentration (halo._conc_nb), set in like.halo_model and restored after.
        from pycosmolike.legacy.cosmolike import halo, structs
        saved = (int(structs.like.halo_model[1]), int(structs.like.halo_model[2]))
        structs.like.halo_model[1] = halo.HALO_BIAS_SHETH_MO_TORMEN_2001
        structs.like.halo_model[2] = halo.CONCENTRATION_DUFFY_2008
        try:
            return halo_moments()
        finally:
            structs.like.halo_model[1], structs.like.halo_model[2] = saved
    x, w = np.polynomial.legendre.leggauss(40)
    theta = 0.5*np.pi*(x+1.0)
    corner = 2.0*np.sin(0.5*(np.pi-theta))**2
    angle_weight = 0.5*w
    tk = np.array([[3.0, 30.0, 300.0, 3000.0, 30.0], [3.0, 40.0, 250.0, 9000.0, 30.0]])
    tpk = np.array([[1.e4, 3.e3, 2.e2, 1.0, 3.e3], [1.e4, 2.e3, 3.e2, 0.1, 3.e3]])
    log_mag = np.log10(rng.uniform(1.0, 1.e4, (5, 40)))

    big_k = rng.uniform(3.0, 3000.0, (2, 1000))
    big_pk = rng.uniform(0.1, 1.e4, (2, 1000))
    big_mag = np.log10(rng.uniform(1.0, 1.e4, (1000, 40)))

    def tree_many():
        return {"tree_logk": ci.covariance.covariance_tree_averages_logk(k=big_k, pk=big_pk, corner=corner,
                                                                         weight=angle_weight, a=0.6, log10s=big_mag,
                                                                         shift=-3.1)}

    def tree():
        ps = ci.covariance.covariance_power_logk(a=0.6, log10k=log_mag, shift=-3.1)
        return {"power_logk": ps,
                "tree": ci.covariance.covariance_tree_averages(k=tk, pk=tpk, corner=corner, weight=angle_weight, ps=ps),
                "tree_logk": ci.covariance.covariance_tree_averages_logk(k=tk, pk=tpk, corner=corner,
                                                                         weight=angle_weight, a=0.6, log10s=log_mag,
                                                                         shift=-3.1)}

    i11 = rng.uniform(0.5, 1.5, (2, 5))
    moments = rng.uniform(1.e-3, 1.0, (5, 5))
    averages = rng.uniform(0.1, 2.0, (3, 5))
    inputs = np.array([tpk[0], 1.1*tpk[0], i11[0], moments[0], moments[1], rng.uniform(-3.0, 0.0, 5)])

    def halo_terms():
        terms = ci.covariance.covariance_halo_trispectrum(pk=tpk, i11=i11, moments=moments, tree=averages)
        out = {"terms": terms}
        for fractional in (False, True):
            out[f"response {fractional}"] = ci.covariance.covariance_halo_response(
                inputs=inputs, growth_coefficient=47.0/21.0, dilation_coefficient=1.0/3.0, fractional=fractional)
        return out
    area = 0.7
    mask_cl = rng.uniform(0.0, 1.e-3, 300)
    mask_cl[0] = area*area/(4.0*np.pi)

    long_power = rng.uniform(0.0, 1.e4, (3, 300))

    def ssc_variance():
        return {"variance": ci.covariance.covariance_ssc_mask_variance(
            mask_cl=mask_cl, area_sr=area, distance=np.array([100.0, 2000.0, 3000.0]), power=long_power)}
    cases = [("covariance_realspace_operator", operators), ("covariance_limber_spectra", spectra),
             ("lensing_efficiency_cov", efficiency), ("sigma2_fields_build", sigma2_tables),
             ("covariance_gaussian_wick", wick),
             ("covariance_project", project),
             ("covariance_project_connected", connected),
             ("covariance_gaussian_real, covariance_gaussian_fourier", gaussian_matrix),
             ("covariance_spectra (non-Limber, FFTLog)", nonlimber),
             ("covariance_halo_moments", halo_moments),
             ("covariance_halo_moments (Sheth-Mo-Tormen bias, Duffy concentration)", halo_models),
             ("covariance_tree_averages(_logk), power_logk", tree),
             ("covariance_tree_averages_logk (1000 pairs, 8 blocks)", tree_many),
             ("covariance_halo_trispectrum, covariance_halo_response", halo_terms),
             ("covariance_ssc_mask_variance", ssc_variance)]
    cases = [case for case in cases if selected(case[0])]
    if cases:
        cov_run.initialize_forecast(interface=ci, settings=s, project=driver.BUILD)
    for name, f in cases:
        ref, new = both(f)
        for n, out in new:
            res &= report(f"{name} [{n} thread{'s' if n > 1 else ''}]", ref, out)

    cases = [case for case in data_vector_cases(ci) if selected(case[0])]
    if cases:
        ds = driver.read_dataset(os.path.join(driver.BUILD, "dc1_real"), "dc1.dataset")
        driver.initialize(ci, ds, lmax=3000)
        driver.set_params(ci, os.path.join(driver.BUILD, "camb_dc1_real_ml.npz"),
                          json.load(open(os.path.join(driver.HERE, "params", "dc1_real_ml.json"))))
    for name, f in cases:
        ref, new = both(f)
        for n, out in new:
            res &= report(f"{name} [{n} thread{'s' if n > 1 else ''}]", ref, out)
    print("ALL IDENTICAL" if res else "DIFFERENCES FOUND", flush=True)
    os._exit(0 if res else 1)


if __name__ == "__main__":
    main()
