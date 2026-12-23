"""The super-sample part's galaxy-count term: CosmoLike's form against the local form OneCovariance uses.

CosmoLike's super-sample factor of an entry (`cosmolike/covariances/ssc_cov.c`, `ssc_shell_response_cov`) is

    Phi_AB(l, chi) = W_A W_B D(l/f_K, chi)/f_K^2 - [U_A(chi) + U_B(chi)] C_AB(l),

the matter response less the count term: the response of each galaxy catalog's mean count over the whole bin, U,
times the whole projected spectrum. OneCovariance (with a redshift-dependent bias, `cov_ell_space.py`: response_gm =
R_mm P - b(chi) P_gm) subtracts the count term locally, with the matter term's radial weight:

    Phi_AB^local(l, chi) = W_A W_B [D - (b_A + b_B) P](l/f_K, chi)/f_K^2.

Both give the same response to a uniform long mode (the first integrates U to b), and differ shell by shell. Since
the super-sample part integrates sigma_b^2(chi) Phi_i Phi_j over chi, shell by shell, the two forms part where the
uniform response nearly cancels (b close to the matter response). Three computations of pycosmolike's covariance (the
forecast's survey, `covariance_from_forecast`): as it is; with the halo response D set to 0 (the count term alone);
with D replaced by P (the local term's radial weight). Per block and lens bin, the diagonal's medians: CosmoLike's form
and the local form against OneCovariance's super-sample part, and, for the galaxy blocks, the count term's integral
over chi against the matter term's (a uniform long mode's: near 1, the two nearly cancel).

OneCovariance's matrix comes from `dev/onecov_check.py` (its prepare, OneCovariance's run at the level "model", and
its compare, which writes `onecov_model.npz`, at the same point and accuracy); OneCovariance serves the check only.

Usage, from the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA:
    python dev/ssc_count_term.py <onecov work folder> <params.json> <out.json> [--full]
Writes the medians to <out.json>, and the three diagonals entry by entry, with the rows, to <out>.npz.

Functions
---------
run : The covariance and its super-sample factor and weight, with the halo response as it is, zero, or the power.
main : The three computations and the comparison with OneCovariance's matrix.

"""

import json
import os
import sys

import numpy as np

from pycosmolike.forecast import covariance_from_forecast, roman_dc1_settings

NAMES = ("xi+", "xi-", "gammat", "w")
SHELL_ROWS = 100  # Fewer than the super-sample factor's rows (one per data entry), more than other projections'.
REPRODUCE_TOLERANCE = 1e-10  # The captured factors' super-sample part against the package's (measured: 1.8e-16).


def run(settings: dict, mode: str) -> tuple:
    """The covariance's result and its super-sample factor [ndata][nshell] and weight [nshell], with the halo
    response as it is ("as is"), 0 ("zero"), or the nonlinear power ("power").

    """

    cov = covariance_from_forecast(settings, os.environ["PYCOSMOLIKE_DATA"])
    ns = cov._covariance_bindings()
    captured = {}
    project, response = ns.covariance_project, ns.covariance_halo_response

    def capture(left: np.ndarray, right: np.ndarray, weight: np.ndarray) -> np.ndarray:
        if left is right and left.shape[0] > SHELL_ROWS:  # The super-sample projection (the factor with itself).
            captured["shell"], captured["weight"] = np.array(left), np.array(weight)
        return project(left=left, right=right, weight=weight)

    def replaced(*args: object, **kwargs: object) -> np.ndarray:
        r = np.array(response(*args, **kwargs))
        r[1] = 0.0 if mode == "zero" else np.asarray(kwargs["inputs"])[1]  # inputs[1]: the nonlinear power
        return r

    ns.covariance_project = capture
    if mode != "as is":
        ns.covariance_halo_response = replaced
    try:
        result = cov.compute()
    finally:
        ns.covariance_project, ns.covariance_halo_response = project, response
    return result, captured["shell"], captured["weight"]


def main(work: str, par_file: str, out: str, full: bool) -> None:
    """The three computations at the point of `par_file`, compared with OneCovariance's matrix in `work`; writes
    `out` and its NPZ.

    """

    prepared = json.load(open(os.path.join(work, "prepare.json")))
    if prepared["params"] != os.path.basename(par_file) or bool(prepared["full"]) != full:
        raise ValueError(f"{work}: OneCovariance's run is at {prepared['params']} (full {prepared['full']}), "
                         f"not at {os.path.basename(par_file)} (full {full})")
    params = json.load(open(par_file))
    settings = roman_dc1_settings(params, low=not full)
    result, shell, weight = run(settings, "as is")
    count = -run(settings, "zero")[1]  # Phi = M - C
    matter = shell + count
    power = run(settings, "power")[1] + count  # W_A W_B P / f_K^2
    rows = np.asarray(result["rows"])
    nbin = shell.shape[0]//rows.shape[0]
    bias = np.asarray(settings["bias"])
    nlens = len(bias)
    legs = np.array([(bias[a] if a < nlens else 0.0) + (bias[b] if b < nlens else 0.0) for _, a, b in rows])
    local = power*np.repeat(legs, nbin)[:, None]
    onecov = np.diag(np.load(os.path.join(work, "onecov_model.npz"))["ssc"])

    def diag(f: np.ndarray) -> np.ndarray:
        return np.einsum("in,n,in->i", f, weight, f)

    cosmolike, localized = diag(matter - count), diag(matter - local)
    reproduced = float(np.abs(cosmolike - np.diag(result["ssc"])).max()/np.abs(np.diag(result["ssc"])).max())
    if reproduced > REPRODUCE_TOLERANCE:
        raise RuntimeError(f"the captured factors give the super-sample part within {reproduced:.1e} only, above "
                           f"{REPRODUCE_TOLERANCE:.0e}: a call other than the super-sample projection was captured")
    dchi = np.asarray(result["geometry"])[3]
    probe, lens = np.repeat(rows[:, 0], nbin), np.repeat(rows[:, 1], nbin)
    out_dict = {"params": os.path.basename(par_file), "full": full, "factor_reproduces_ssc": reproduced,
                "bias": bias.tolist()}
    for i_probe, name in enumerate(NAMES):
        groups = [("all", probe == i_probe)] if i_probe < 2 else \
            [(str(i + 1), (probe == i_probe) & (lens == i)) for i in range(nlens)]
        block = {}
        for label, s in groups:
            if not s.any():
                continue
            mm = matter[s] @ dchi
            cc = count[s] @ dchi
            block[label] = {
                "CosmoLike's form / OneCovariance": float(np.median(cosmolike[s]/onecov[s])),
                "local form / OneCovariance": float(np.median(localized[s]/onecov[s])),
                "uniform long mode: count over matter": float(np.median(cc/mm)) if i_probe >= 2 else 0.0}
        out_dict[name] = block
        print(name, json.dumps(block), flush=True)
    json.dump(out_dict, open(out, "w"), indent=1)
    np.savez(os.path.splitext(out)[0] + ".npz", rows=rows, cosmolike_form=cosmolike, local_form=localized,
             onecov=onecov)


if __name__ == "__main__":
    main(*sys.argv[1:4], "--full" in sys.argv)
