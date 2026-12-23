"""The frozen references of the package: the DC1 data vectors and covariance from the classes, in two checks.

1. Bit for bit (their 64-bit patterns) against the package's own results (tests/references/), so that any change to the
   numbers shows. The bits are those of the platform the references were frozen on: the kernels call the C library's
   math functions, and the real-space sums over multipoles are BLAS products (OpenBLAS 0.3.34 there, the same bits on
   1, 4, and 16 threads), so another C library, BLAS, or CPU may give other bits, within the second check's tolerance.
2. Within the tolerance against the translation's results (tests/references/translation/: those of a tree where the
   classes and the translation gave the same bits). The package's kernels may reorder the C's arithmetic where the
   result stays within the C's own spread across compilers (docs/checks/real-space.md): a data vector passes if its
   Delta chi^2 against the translation's, under DC1's covariance on the mask's kept entries, is at most 1e-18, and
   its largest difference at most 1e-9 of an error bar.

The data vectors are stored as NPY: real space at the Fisher paper's maximum-likelihood point and at a second point
with the nuisance parameters moved, Fourier space with non-Limber and with Limber gs and gg, and both again under the
version toggle's "dc1". `hod-gx` checks the real-space vector at the maximum-likelihood point with the halo model's
galaxy spectra (`tracers.include_HOD_GX` 1, Limber gs and gg as CosmoLike requires there) and the HOD of
params/hod_gx.json: the Coupon et al. (2012) fits that CosmoLike's set_HOD holds for lens bins 1 to 5 (arXiv:1107.0616,
Table B.1, with f_c = 1 and gc = 1 as set_HOD sets them), the fifth bin's row repeated for bins 6 to 8, for which
set_HOD has none. The covariance (143 MB an archive) is stored as the SHA-256 of each array's bytes
(tests/references/covariance.json), at low accuracy (COV_LOW=1) and at full accuracy, and in Fourier space (the E-mode
bands) at low accuracy, so only the first check applies to it; its differences from the translation's and the C's are
measured in docs/checks/covariance.md.

The halo model's intrinsic alignments (tracers.include_halo_IA 1, Fortuna et al. 2021) have a real-space vector of
their own at the maximum-likelihood point, with galaxy-galaxy lensing in Limber as the option requires and the Roman
project's test values of its parameters (HALO_IA), checked as the other vectors. So do TATT alignments (tracers.IA_model
1, with the parameters of TATT), the one vector here whose shear correlations have nonzero B-modes, which the classes
sum on a path of their own; its translation reference is the run of the branch `legacy` (tests/sweep_translation.py,
case real-tatt).

The halo model's shared functions (the halo occupation, ngal and its tables, bias_norm, the warm-up of the spectra's
tables, and the ln k spline), which the classes' halo options call through the translation, are checked apart: their
values at a few scale factors, masses, and lens bins, on DC1's real-space setup at the maximum-likelihood point with
the C's built-in HOD (set_HOD) in every lens bin, against the translation's (tests/references/translation/
halo_shared.npy), bit for bit.

After a change that is meant to move the numbers (and stays within the tolerance), REFREEZE=1 writes the package's
references from the run (the vectors' NPY files, the covariance's hashes at the level run), then checks them as usual.

Usage, from this folder (the inputs as tests/README.md describes; one process for each run):
    python test_references.py vectors          # "3ab49b0": real space at two points, Fourier space 0 0 and 1 1
    PYCOSMOLIKE_VERSION=dc1 python test_references.py vectors-dc1   # the same under "dc1", with CAMB 1.5.9
    COV_LOW=1 python test_references.py covariance   # or without COV_LOW, at full accuracy (about 4 minutes)
    COV_LOW=1 python test_references.py covariance-fourier   # the covariance of the E-mode bands, at low accuracy
    python test_references.py real-halo-ia  # real space with the halo model's intrinsic alignments
    python test_references.py real-tatt     # real space with TATT alignments, whose B-modes are nonzero
    python test_references.py hod-gx           # real space with the HOD galaxy spectra (tracers.include_HOD_GX 1)
    python test_references.py halo-shared   # the halo model's shared functions against the translation's
Each run prints one line per check and ends with PASS, or exits with status 1.
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

REF = os.path.join(HERE, "references")
TRANSLATION = os.path.join(REF, "translation")
DCHI2_MAX, SIGMA_MAX = 1e-18, 1e-9
REFREEZE = bool(os.environ.get("REFREEZE"))
B = os.environ["PYCOSMOLIKE_DATA"]
bad = []


def same(name, a, ref_file, like):
    if REFREEZE:
        np.save(os.path.join(REF, ref_file), a)
    r = np.load(os.path.join(REF, ref_file))
    ok = r.shape == a.shape and r.dtype == a.dtype and np.array_equal(r.view(np.uint64), a.view(np.uint64))
    t = np.load(os.path.join(TRANSLATION, ref_file))
    d = (a - t)[like.mask > 0]
    dchi2 = float(d @ like.inv_cov_sqzd @ d)
    sig = float(np.max(np.abs(d) / np.sqrt(np.diag(like.cov_sqzd)))) if d.size else 0.0
    within = dchi2 <= DCHI2_MAX and sig <= SIGMA_MAX
    print(f"{name}: {'identical' if ok else 'DIFFERENT'}; against the translation's, Delta chi2 {dchi2:.2e}, "
          f"largest difference {sig:.2e} of an error bar: {'within' if within else 'BEYOND'} the tolerance",
          flush=True)
    if not ok:
        bad.append(name)
    if not within:
        bad.append(name + " (tolerance)")


def real(camb, ref, ref2):
    from pycosmolike.config import Config
    from pycosmolike.likelihood import Likelihood
    from pycosmolike.model import Model
    params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
    # The second point: the same CAMB tables, nuisance parameters moved (the update path in the same process).
    params2 = {k: (v*1.02 if k.startswith(("roman_B1_", "roman_A1_"))
                   else v + 1e-3 if k.startswith(("roman_M", "roman_DZ_S")) else v) for k, v in params.items()}
    params2.update({f"roman_PM{i}": 0.1*i for i in range(1, 9)})
    cfg = Config.from_dataset(os.path.join(B, "dc1_real"), "dc1.dataset")
    model = Model.from_config(cfg)
    like = Likelihood.from_config(cfg, model.layout)
    like.apply()
    tables = dict(np.load(camb))
    model.update(params, tables)
    same(f"real space, {os.path.basename(ref)}", model.compute_data_vector(like.mask), ref, like)
    model.update(params2, tables)
    same(f"real space, second point, {os.path.basename(ref2)}", model.compute_data_vector(like.mask), ref2, like)


# The halo model's intrinsic alignments: the parameters at the Roman project's test values (cocoa_roman_real's
# tests/data_vector/test_halo_ia_cache_consistency.py): a_1h = 0.001 (Fortuna et al. 2021's red galaxies), no redshift
# evolution, z_pivot = 0.62; the red fractions' sigmoids (lg M, width) 13.0, 0.5 for the centrals and 12.5, 0.7 for the
# satellites; the shape sample's HOD that of Coupon et al. (2012)'s red galaxies.
HALO_IA = {"IA_HALO_A1H": 0.001, "IA_HALO_ETA1H": 0.0, "IA_HALO_ZPIVOT": 0.62,
           **{f"IA_RED_{i + 1}": v for i, v in enumerate((13.0, 0.5, 12.5, 0.7))},
           **{f"IA_HOD_{i + 1}": v for i, v in enumerate((13.17, 0.39, 14.53, 11.09, 1.27, 1.00))}}


def real_halo_ia(camb, ref):
    from pycosmolike.config import Config
    from pycosmolike.likelihood import Likelihood
    from pycosmolike.model import Model
    params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
    params.update({f"roman_{k}": v for k, v in HALO_IA.items()})
    cfg = Config.from_dataset(os.path.join(B, "dc1_real"), "dc1.dataset", tracers={"include_halo_IA": 1},
                              twopoint={"adopt_limber_gs": 1})
    model = Model.from_config(cfg)
    like = Likelihood.from_config(cfg, model.layout)
    like.apply()
    model.update(params, dict(np.load(camb)))
    same(f"real space, halo-model alignments, {ref}", model.compute_data_vector(like.mask), ref, like)


# TATT (tracers.IA_model 1) with the tidal-torquing amplitude and the density weighting set, so that the shear
# correlations' B-modes are nonzero (the option sweep's case real-tatt, dev/sweep.py): A2 0.4 and its redshift slope
# -0.8, b_TA 0.6.
TATT = {"roman_A2_1": 0.4, "roman_A2_2": -0.8, "roman_BTA_1": 0.6}


def real_tatt(camb, ref):
    from pycosmolike.config import Config
    from pycosmolike.likelihood import Likelihood
    from pycosmolike.model import Model
    params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
    params.update(TATT)
    cfg = Config.from_dataset(os.path.join(B, "dc1_real"), "dc1.dataset", tracers={"IA_model": 1})
    model = Model.from_config(cfg)
    like = Likelihood.from_config(cfg, model.layout)
    like.apply()
    model.update(params, dict(np.load(camb)))
    same(f"real space, TATT, {ref}", model.compute_data_vector(like.mask), ref, like)


def fourier(camb, lgs, lgg, ref):
    from pycosmolike.config import Config
    from pycosmolike.likelihood import Likelihood
    from pycosmolike.model import Model
    params = json.load(open(os.path.join(HERE, "params", "dc1_fourier_ml.json")))
    cfg = Config.from_dataset(os.path.join(B, "fourier", "dc1_fourier"), "dc1.dataset",
                              layout={"ggl_exclude": [[7, 0], [7, 1]], "fourier_bands": "centers"},
                              twopoint={"adopt_limber_gs": lgs, "adopt_limber_gg": lgg})
    model = Model.from_config(cfg)
    like = Likelihood.from_config(cfg, model.layout)
    like.apply()
    model.update(params, dict(np.load(camb)))
    same(f"Fourier space {lgs} {lgg}, {ref}", model.compute_data_vector(like.mask), ref, like)


# The HOD of each lens bin, nuisance.hod[i][0..5] = lg M_min, sigma_lgM, lg M_1, lg M_0, alpha, f_c: the C's built-in
# values (set_HOD: Coupon et al. 2012, Table B.1) for the first five bins, and the fifth bin's for the others, which
# set_HOD does not cover; gc = 1, as set_HOD sets it.
HOD = [[13.17, 0.39, 14.53, 11.09, 1.27, 1.00], [13.18, 0.30, 14.47, 10.93, 1.36, 1.00],
       [12.96, 0.38, 14.10, 12.47, 1.28, 1.00], [12.80, 0.33, 13.94, 12.15, 1.52, 1.00],
       [12.62, 0.30, 13.79, 8.67, 1.50, 1.00]]


def halo_shared_values(halo, structs):
    """The halo model's shared functions at a few inputs, in a fixed order, after the HOD is set in every lens bin."""
    nbin = structs.redshift.clustering_nbin
    for i in range(nbin):
        structs.nuisance.hod[i, :6] = HOD[min(i, len(HOD) - 1)]
        structs.nuisance.gc[i] = 1.0
    out = {}
    halo.halo_warmup(0.6, 300.0, 0, 0)  # the tables of the I11 spectra (bias_norm)
    halo.halo_warmup(0.6, 300.0, 0, 1)  # those of the galaxy spectra (hod_tables, Pdelta)
    out["hod_tables: the a grid"] = halo.hod_.lim
    out["hod_tables: ngal and bgal"] = halo.hod_.tab
    a = [0.45, 0.6, 0.75, 0.9]
    m = [1e11, 3e12, 1e14, 1e15]
    out["HOD_fc"] = [halo.HOD_fc(i) for i in range(nbin)]
    out["HOD_nc"] = [[[halo.HOD_nc(x, y, i) for x in m] for y in a] for i in range(nbin)]
    out["HOD_ns"] = [[[halo.HOD_ns(x, y, i) for x in m] for y in a] for i in range(nbin)]
    out["ngal"] = [[halo.ngal(i, y) for y in a] for i in range(nbin)]
    out["bias_norm"] = [halo.bias_norm(y) for y in [0.3] + a]
    n_coarse, k_step, pad, dlnk = 12, 4, 2, 0.1
    n_dense = (n_coarse - 2*pad)*k_step + 1
    lnk = (np.arange(n_coarse) - pad)*k_step*dlnk
    ln_coarse = -np.log1p(np.exp(2.0*lnk)) + 0.5*lnk
    mult, curv, ln_dense = np.empty(n_coarse), np.empty(n_coarse), np.empty(n_dense)
    halo.ln_k_spline_multipliers(n_coarse, mult)
    halo.ln_k_spline_upsample(ln_coarse, n_coarse, k_step, pad, dlnk, n_dense, mult, curv, ln_dense)
    out["ln_k_spline_multipliers"] = mult
    out["ln_k_spline_upsample"] = ln_dense
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def halo_shared():
    from pycosmolike.config import Config
    from pycosmolike.model import Model
    from pycosmolike._translated.cosmolike import halo, structs
    params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
    cfg = Config.from_dataset(os.path.join(B, "dc1_real"), "dc1.dataset")
    model = Model.from_config(cfg)
    model.update(params, dict(np.load(os.path.join(B, "camb_dc1_real_ml.npz"))))
    # The reference holds the values one after the other, in halo_shared_values's order, flattened.
    t = np.load(os.path.join(TRANSLATION, "halo_shared.npy"))
    try:
        values = halo_shared_values(halo, structs)
    except (AttributeError, NotImplementedError) as e:
        print(f"halo model's shared functions: FAILED ({e!r})", flush=True)
        bad.append("halo-shared")
        return
    start = 0
    for k, v in values.items():
        r = t[start:start + v.size]
        start += v.size
        ok = r.size == v.size and np.array_equal(v.ravel().view(np.uint64), r.view(np.uint64))
        print(f"halo model's shared functions, {k}: {'identical' if ok else 'DIFFERENT'}", flush=True)
        if not ok:
            bad.append(k)
    if start != t.size:
        print(f"halo model's shared functions: {t.size} reference values, {start} computed", flush=True)
        bad.append("halo-shared (size)")


def hod_gx(camb, ref):
    from pycosmolike.config import Config
    from pycosmolike.likelihood import Likelihood
    from pycosmolike.model import Model
    params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
    params.update(json.load(open(os.path.join(HERE, "params", "hod_gx.json"))))
    cfg = Config.from_dataset(os.path.join(B, "dc1_real"), "dc1.dataset", tracers={"include_HOD_GX": 1},
                              twopoint={"adopt_limber_gs": 1, "adopt_limber_gg": 1})
    model = Model.from_config(cfg)
    like = Likelihood.from_config(cfg, model.layout)
    like.apply()
    model.update(params, dict(np.load(camb)))
    same(f"real space with the HOD, {ref}", model.compute_data_vector(like.mask), ref, like)


what = sys.argv[1] if len(sys.argv) > 1 else "vectors"
if what == "vectors":
    real(os.path.join(B, "camb_dc1_real_ml.npz"), "real_ml.npy", "real_ml_p2.npy")
    fourier(os.path.join(B, "fourier", "camb_ml_zref2.npz"), 0, 0, "fourier00.npy")
    fourier(os.path.join(B, "camb_dc1_fourier_ml.npz"), 1, 1, "fourier11.npy")
elif what == "vectors-dc1":
    from pycosmolike.support import settings
    assert settings.cosmolike_version == "dc1", "run with PYCOSMOLIKE_VERSION=dc1"
    real(os.path.join(B, "out", "toggle", "camb_dc1_real_ml_dc1.npz"), "dc1_real_ml.npy", "dc1_real_ml_p2.npy")
    fourier(os.path.join(B, "out", "toggle", "camb_dc1_fourier_ml_dc1.npz"), 0, 0, "dc1_fourier00.npy")
elif what == "real-halo-ia":
    real_halo_ia(os.path.join(B, "camb_dc1_real_ml.npz"), "real_halo_ia.npy")
elif what == "real-tatt":
    real_tatt(os.path.join(B, "camb_dc1_real_ml.npz"), "real_tatt.npy")
elif what == "halo-shared":
    halo_shared()
elif what == "hod-gx":
    hod_gx(os.path.join(B, "camb_dc1_real_ml.npz"), "real_hod_gx.npy")
elif what in ("covariance", "covariance-fourier"):
    from pycosmolike.covariance import Covariance
    from pycosmolike.forecast import roman_dc1_settings
    s = roman_dc1_settings(json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json"))),
                           low=bool(os.environ.get("COV_LOW")))
    space = "fourier" if what == "covariance-fourier" else "real"
    res = Covariance(s, B).compute(space=space)
    arrays = {k: np.ascontiguousarray(v) for k, v in res.items() if isinstance(v, np.ndarray)}
    level = ("low" if os.environ.get("COV_LOW") else "full") + ("-fourier" if space == "fourier" else "")
    hashes = {k: hashlib.sha256(v.tobytes()).hexdigest() + f" {v.dtype} {list(v.shape)}" for k, v in arrays.items()}
    if REFREEZE:
        refs = json.load(open(os.path.join(REF, "covariance.json")))
        refs[level] = hashes
        json.dump(refs, open(os.path.join(REF, "covariance.json"), "w"), indent=1, sort_keys=True)
    ref = json.load(open(os.path.join(REF, "covariance.json")))[level]
    for k in sorted(set(arrays) | set(ref)):
        ok = hashes.get(k) == ref.get(k)
        print(f"covariance ({level}), {k}: {'identical' if ok else 'DIFFERENT'}", flush=True)
        if not ok:
            bad.append(k)
else:
    sys.exit(f"unknown check: {what}")
print("PASS" if not bad else f"FAILED: {bad}", flush=True)
os._exit(1 if bad else 0)
