"""An independent check of the real-space 3x2pt covariance: pycosmolike against OneCovariance (Reischke et al. 2025).

The forecast's covariance (`pycosmolike.forecast.covariance_from_forecast`, the C's own survey and model: no photo-z
shifts, shear calibration, or alignments; linear bias; Limber galaxy-galaxy lensing) at a parameter point, against
OneCovariance's for the same survey (DC1's n(z), area, densities, and shape noise), cosmology, linear biases (given to
OneCovariance as a redshift-independent bias per bin, which replaces its halo occupation), and angular bins
(bin-averaged). Two levels:

  spectra   OneCovariance reads pycosmolike's own angular spectra (the covariance's `field_spectra`), so its Gaussian
            part checks the projection to angular bins and the noise terms alone;
  model     OneCovariance computes its own spectra and its own non-Gaussian parts (its halo model, Takahashi's Halofit),
            so the difference is the whole chain's.

What cannot be matched is named in docs/checks/independent.md (the halo models behind the super-sample and connected
parts, the survey window's variance, the non-Limber clustering). OneCovariance (its repository states no license at
its commit 1eb8175 of Nov 4, 2026) runs in an environment of its own and only as an outside reference; nothing of it
enters the package, and its outputs are compared, never kept in the repository.

Usage (from the repository's top folder):
  python dev/onecov_check.py prepare <inputs folder> <params.json> <work folder> [--full]
      pycosmolike's covariance at the point (low accuracy unless --full), saved as pycosmolike.npz, with
      OneCovariance's inputs and two configurations (config_spectra.ini, config_model.ini) in the work folder.
  <OneCovariance's python> <OneCovariance>/covariance.py <work folder>/config_<level>.ini
  python dev/onecov_check.py compare <work folder> [<level> ...]
      reads OneCovariance's list output and writes compare_<level>.json, a summary, and OneCovariance's matrices in
      pycosmolike's order (onecov_<level>.npz).
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # this repository

PROBES = ["xi+", "xi-", "gammat", "w"]


def prepare(inputs, par_file, work, full):
    from pycosmolike.cosmology.camb_run import likelihood_tables
    from pycosmolike.forecast import covariance_from_forecast, roman_dc1_settings
    os.makedirs(work, exist_ok=True)
    params = json.load(open(par_file))
    s = roman_dc1_settings(params, low=not full)
    cov = covariance_from_forecast(s, inputs)
    r = cov.compute()
    keep = {k: r[k] for k in ("gaussian", "ssc", "cng", "total", "rows", "field_spectra", "spectra_ell", "noise",
                              "nlens") if k in r}
    tables = likelihood_tables(dict(params, mnu=0.0))
    np.savez(os.path.join(work, "pycosmolike.npz"), sigma8=tables["sigma8"], **keep)
    nlens = int(r["nlens"])
    ell, fs = np.asarray(r["spectra_ell"], dtype=float), np.asarray(r["field_spectra"])
    nsrc = fs.shape[1] - nlens

    # The angular spectra, in OneCovariance's tabulated form (bins counted from 1).
    def table(name, a_off, na, b_off, nb, sym):
        with open(os.path.join(work, name), "w") as f:
            for il, l in enumerate(ell):
                for i in range(na):
                    for j in range(nb):
                        f.write(f"{l:.10g} {i+1} {j+1} {fs[il, a_off+i, b_off+j]:.12e}\n")
    table("Cell_gg.ascii", 0, nlens, 0, nlens, True)
    table("Cell_gm.ascii", 0, nlens, nlens, nsrc, False)
    table("Cell_mm.ascii", nlens, nsrc, nlens, nsrc, True)
    # The n(z) table and the biases.
    nz = np.loadtxt(os.path.join(inputs, s["lens_file"]))
    np.savetxt(os.path.join(work, "nz.ascii"), nz)
    zb = np.linspace(0.0, 6.0, 61)
    np.savetxt(os.path.join(work, "bias.ascii"), np.column_stack([zb] + [np.full(zb.size, b) for b in s["bias"]]))
    c = s["cosmology"]
    h = c["H0"]/100.0
    survey = dict(area=s["area_deg2"], nlens=s["lens_density_arcmin2"], nsrc=s["source_density_arcmin2"],
                  sige=s["sigma_e_component"])
    edges = np.asarray(s["theta_edges_arcmin"])
    for level in ("spectra", "model"):
        write_ini(os.path.join(work, f"config_{level}.ini"), work, level, c, h, float(tables["sigma8"]), survey,
                  edges, nlens, nsrc)
    json.dump(dict(params=os.path.basename(par_file), full=full, sigma8=float(tables["sigma8"]),
                   bias=list(s["bias"]), theta_edges=list(edges), stages_s=r.get("stages_s")),
              open(os.path.join(work, "prepare.json"), "w"), indent=1, default=float)
    print("prepared", work)


def write_ini(path, work, level, c, h, sigma8, survey, edges, nlens, nsrc):
    lst = lambda v: ", ".join(f"{x:.10g}" for x in v)  # noqa: E731
    tab = ""
    if level == "spectra":
        tab = (f"Cell_directory = {work}\nCgg_file = Cell_gg.ascii\nCgm_file = Cell_gm.ascii\n"
               "Cmm_file = Cell_mm.ascii\n")
    ini = f"""[covariance terms]
gauss = True
split_gauss = True
nongauss = {level == "model"}
ssc = {level == "model"}

[observables]
cosmic_shear = True
est_shear = xi_pm
ggl = True
est_ggl = gamma_t
clustering = True
est_clust = w
cstellar_mf = False
cross_terms = True
unbiased_clustering = False

[output settings]
directory = {work}/out_{level}/
file = covariance_list.dat, covariance_matrix.mat
style = list, matrix
save_as_binary = False
list_style_spatial_first = False
save_Cells = True
save_alms = False

[covELLspace settings]
ell_min = 2
ell_max = 100000
ell_bins = 300
ell_type = log
delta_z = 0.08
tri_delta_z = 0.5
integration_steps = 1000
nz_interpolation_polynom_order = 1
mult_shear_bias = {lst([0.0]*nsrc)}
limber = True
pixelised_cell = False

[covTHETAspace settings]
theta_min = {edges[0]:.10g}
theta_max = {edges[-1]:.10g}
theta_bins = {len(edges) - 1}
theta_type = log
xi_pp = True
xi_mm = True
theta_accuracy = 1e-5
bin_averaging = True
integration_intervals = 50

[survey specs]
survey_area_clust_in_deg2 = {survey['area']:.10g}
survey_area_ggl_in_deg2 = {survey['area']:.10g}
survey_area_lensing_in_deg2 = {survey['area']:.10g}
n_eff_clust = {lst(survey['nlens'])}
n_eff_lensing = {lst(survey['nsrc'])}
ellipticity_dispersion = {lst(survey['sige'])}

[redshift]
zclust_directory = {work}
zclust_file = nz.ascii
value_loc_in_clustbin = left
zlens_directory = {work}
zlens_file = nz.ascii
value_loc_in_lensbin = left

[cosmo]
sigma8 = {sigma8:.10g}
h = {h:.10g}
omega_m = {c['omegam']:.10g}
omega_b = {c['omegab']:.10g}
omega_de = {1.0 - c['omegam']:.10g}
w0 = -1.0
wa = 0.0
ns = {c['ns']:.10g}
neff = 3.046
m_nu = {c.get('mnu', 0.0):.10g}
tcmb0 = 2.7255

[bias]
model = Tinker10
bias_2h = 1.0
mc_relation_cen = duffy08
mc_relation_sat = duffy08
norm_mc_relation_cen = 1.0
norm_mc_relation_sat = 1.0
bias_files = {work}/bias.ascii

[IA]
A_IA = 0.0
eta_IA = 0.0
z_pivot_IA = 0.3

[hod]
model_mor_cen = double_powerlaw
model_mor_sat = double_powerlaw
dpow_logm0_cen = 10.51
dpow_logm1_cen = 11.38
dpow_a_cen = 7.096
dpow_b_cen = 0.2
dpow_norm_cen = 1.0
dpow_norm_sat = 0.56
model_scatter_cen = lognormal
model_scatter_sat = modschechter
logn_sigma_c_cen = 0.35
modsch_logmref_sat = 13.0
modsch_alpha_s_sat = -0.858
modsch_b_sat = -0.024, 1.149

[halomodel evaluation]
m_bins = 900
log10m_min = 6
log10m_max = 18
hmf_model = Tinker10
mdef_model = SOMean
mdef_params = overdensity, 200
disable_mass_conversion = True
delta_c = 1.686
transfer_model = CAMB
small_k_damping_for1h = damped

[powspec evaluation]
non_linear_model = takahashi
log10k_bins = 300
log10k_min = -3.49
log10k_max = 3.15

[trispec evaluation]
log10k_bins = 100
log10k_min = -3.49
log10k_max = 2
matter_klim = 0.001
matter_mulim = 0.001
small_k_damping_for1h = damped
lower_calc_limit = 1e-200

[tabulated inputs files]
{tab}
[misc]
num_cores = 8
cache_directory = {work}/cache_{level}/
"""
    open(path, "w").write(ini)


def pycosmolike_order(rows, nbin):
    """(probe, a, b, theta) of every entry of pycosmolike's covariance: rows are (probe, field A, field B)."""
    out = []
    for (p, a, b) in rows:
        for t in range(nbin):
            out.append((int(p), int(a), int(b), t))
    return out


def compare(work, levels):
    py = np.load(os.path.join(work, "pycosmolike.npz"))
    rows, nlens = py["rows"], int(py["nlens"])
    nbin = py["gaussian"].shape[0]//rows.shape[0]
    res = {}
    for level in levels:
        parts = load_onecov(os.path.join(work, f"out_{level}"), rows, nlens, nbin)
        print(level, "parts:", sorted(parts))
        r = {}
        for part, key in (("gaussian", "gauss"), ("ssc", "ssc"), ("cng", "nongauss"), ("total", "cov")):
            if key not in parts:
                continue
            # At the level "spectra", OneCovariance computes the Gaussian part alone: its total is compared with
            # pycosmolike's Gaussian part.
            mine = "gaussian" if part == "total" and level == "spectra" else part
            a, b = parts[key], py[mine]
            r[part if mine == part else "total (OneCovariance's Gaussian alone, against pycosmolike's Gaussian)"] = \
                blockwise(a, b, rows, nbin, py["total"])
        res[level] = r
        np.savez(os.path.join(work, f"onecov_{level}.npz"), **parts)  # in pycosmolike's order, for other checks
        json.dump(r, open(os.path.join(work, f"compare_{level}.json"), "w"), indent=1)
        print(level, json.dumps(r, indent=1))
    return res


def onecov_index(rows, nlens, nbin):
    """The position in OneCovariance's matrix of each entry of pycosmolike's order. OneCovariance's order: w over
    every lens pair i <= j, gamma_t over every lens-source pair (lens outer), xi+ and xi- over the source pairs
    i <= j, each pair's angular bins in a row (its matrix output's header)."""
    nsrc = None
    gg = [(i, j) for i in range(nlens) for j in range(i, nlens)]
    pos, off = {}, 0
    for (i, j) in gg:
        pos[(3, i, j)] = off; off += nbin
    nsrc = int(max(r[2] for r in rows)) - nlens + 1
    for i in range(nlens):
        for j in range(nsrc):
            pos[(2, i, nlens + j)] = off; off += nbin
    for p in (0, 1):
        for i in range(nsrc):
            for j in range(i, nsrc):
                pos[(p, nlens + i, nlens + j)] = off; off += nbin
    idx = np.concatenate([np.arange(pos[(int(p), int(a), int(b))], pos[(int(p), int(a), int(b))] + nbin)
                          for (p, a, b) in rows])
    return idx, off


def load_onecov(folder, rows, nlens, nbin):
    """OneCovariance's matrix outputs (seven digits; the list output keeps four) in pycosmolike's order: the total
    (`covariance_matrix.mat`) and each part it wrote (`covariance_matrix_<part>.mat`)."""
    idx, n = onecov_index(rows, nlens, nbin)
    out = {}
    for key, name in (("cov", "covariance_matrix.mat"), ("gauss", "covariance_matrix_gauss.mat"),
                      ("ssc", "covariance_matrix_SSC.mat"), ("nongauss", "covariance_matrix_nongauss.mat")):
        f = os.path.join(folder, name)
        if os.path.exists(f):
            m = np.loadtxt(f)
            assert m.shape == (n, n), (name, m.shape, n)
            out[key] = m[np.ix_(idx, idx)]
    return out


def blockwise(a, b, rows, nbin, total):
    """Per block of probes: the largest relative difference on the diagonal, and the largest |a - b| over
    sqrt(C_ii C_jj) of the reference total; over the whole matrix as well."""
    probe = np.repeat(rows[:, 0], nbin)
    sig = np.sqrt(np.diag(total))
    norm = np.outer(sig, sig)
    out = {}
    for p in range(4):
        for q in range(p, 4):
            i, j = np.flatnonzero(probe == p), np.flatnonzero(probe == q)
            da, db = a[np.ix_(i, j)], b[np.ix_(i, j)]
            key = f"{PROBES[p]} x {PROBES[q]}"
            o = dict(max_in_sigma=float(np.max(np.abs(da - db)/norm[np.ix_(i, j)])))
            if p == q:
                dd = np.diag(da)/np.diag(db) - 1.0
                o.update(diag_max=float(np.max(np.abs(dd))), diag_median=float(np.median(np.abs(dd))))
            out[key] = o
    d = np.diag(a)/np.diag(b) - 1.0
    out["all"] = dict(diag_max=float(np.max(np.abs(d))), diag_median=float(np.median(np.abs(d))),
                      max_in_sigma=float(np.max(np.abs(a - b)/norm)))
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare")
    p1.add_argument("inputs"); p1.add_argument("params"); p1.add_argument("work")
    p1.add_argument("--full", action="store_true")
    p2 = sub.add_parser("compare")
    p2.add_argument("work"); p2.add_argument("levels", nargs="*", default=["spectra", "model"])
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.inputs, a.params, a.work, a.full)
    else:
        compare(a.work, a.levels)


if __name__ == "__main__":
    main()
