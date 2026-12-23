"""An HOD fitted to DC1's lens densities: each lens bin's HOD mass scales shifted until its own shot noise is the
survey's.

The HOD of `tests/params/hod_gx.json` (Coupon et al. (2012)'s form, its parameters per lens bin) holds far fewer
galaxies than DC1's lens catalog: its shot noise is 21 to 340 times the survey's 1/n, n = 41.3/8 galaxies per
arcmin^2 per bin (`docs/checks/covariance.md`). Here each bin's log M_min, log M_1, and log M_0 move by one shift
Delta_i, the HOD's shape (sigma_logM, alpha, f_c, g_c) kept, until the HOD's own noise (`Covariance._hod_lens_noise`,
int dz n_i^2 (H/H0)/(chi^2 ngal_i)) equals the survey's, by secant steps in ln N, every bin at once. The fitted HOD's
large-scale bias at each bin's mean redshift is reported beside DC1's linear biases, which it is not fitted to (with a
fixed shape, an HOD's density sets its bias).

Usage, from the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA (`dc1_real/`):
    python dev/hod_fit.py <out.json>
Writes the fitted HOD's parameters (in `hod_gx.json`'s form) to <out.json>, and the fit's record beside it
(<out>_fit.json).

Functions
---------
hod_state : The HOD's noise and large-scale biases with each bin's mass scales shifted.
main : The fit, by secant steps in ln N.

"""

import json
import os
import sys

import numpy as np

from pycosmolike.config import Config
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.covariance import Covariance
from pycosmolike.covariance.covariance import noise_powers
from pycosmolike.forecast import DC1_SURVEY
from pycosmolike.model import Model

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = os.path.join(HERE, "..", "tests", "params")
SHIFTED = ("roman_HOD_LGMMIN_", "roman_HOD_LGM1_", "roman_HOD_LGM0_")
FIRST_STEP = 0.5  # The secant's second point, in dex below the start: more galaxies with lower masses.
TOLERANCE = 1e-4  # |ln N_HOD - ln N_survey| at which a bin's fit stops
MAX_STEPS = 30


def hod_state(model: Model, base: dict, hod: dict, tables: dict, shift: np.ndarray) -> tuple:
    """The point's parameters, the HOD's noise [nlens], and its large-scale biases [nlens], with each bin's mass
    scales shifted by shift[i].

    """

    from pycosmolike._translated.cosmolike import halo, redshift_spline
    p = {**base, **hod}
    for i, d in enumerate(shift):
        for prefix in SHIFTED:
            p[f"{prefix}{i + 1}"] = hod[f"{prefix}{i + 1}"] + d
    model.update(p, tables)
    nlens = len(shift)
    noise = Covariance._hod_lens_noise(nlens)
    bias = np.array([halo.bgal(i, 1.0/(1.0 + redshift_spline.zmean(i))) for i in range(nlens)])
    return p, noise, bias


def main(out: str) -> None:
    """The fit, every bin at once; writes the fitted HOD to `out` and the fit's record beside it.

    """

    data = os.environ["PYCOSMOLIKE_DATA"]
    with open(os.path.join(PARAMS, "dc1_real_ml.json")) as f:
        base = json.load(f)
    with open(os.path.join(PARAMS, "hod_gx.json")) as f:
        hod = json.load(f)
    base["mnu"] = 0.0  # The HOD's halo model takes massless neutrinos, as the covariance's.
    cfg = Config.from_dataset(os.path.join(data, "dc1_real"), "dc1.dataset", tracers={"include_HOD_GX": 1},
                              twopoint={"adopt_limber_gs": 1, "adopt_limber_gg": 1})
    model = Model.from_config(cfg)
    tables = likelihood_tables({**base, **hod}, kmax=5.0)
    nlens = len(DC1_SURVEY["lens_density_arcmin2"])
    target = np.log(noise_powers(DC1_SURVEY["lens_density_arcmin2"], DC1_SURVEY["source_density_arcmin2"],
                                 DC1_SURVEY["sigma_e_component"])[:nlens])
    record = []
    shift = np.zeros(nlens, dtype=float)
    _, noise, bias = hod_state(model, base, hod, tables, shift)
    record.append({"shift": shift.tolist(), "noise": noise.tolist(), "bias": bias.tolist()})
    start = {"noise": noise.tolist(), "bias": bias.tolist()}
    previous, f_previous = shift.copy(), np.log(noise) - target
    shift = shift - FIRST_STEP
    for step in range(MAX_STEPS):
        p, noise, bias = hod_state(model, base, hod, tables, shift)
        f = np.log(noise) - target
        record.append({"shift": shift.tolist(), "noise": noise.tolist(), "bias": bias.tolist()})
        print(f"step {step}: shifts {np.round(shift, 4).tolist()}, ln(N_HOD/N_survey) {np.round(f, 5).tolist()}",
              flush=True)
        if np.all(np.abs(f) < TOLERANCE):
            break
        slope = np.where(shift != previous, (f - f_previous)/np.where(shift != previous, shift - previous, 1.0), 1.0)
        step_size = np.clip(-f/slope, -1.0, 1.0)
        previous, f_previous = shift.copy(), f
        shift = np.where(np.abs(f) < TOLERANCE, shift, shift + step_size)
    else:
        raise RuntimeError("the fit did not converge")
    fitted = {name: p[name] for name in hod}
    with open(out, "w") as f:
        json.dump(fitted, f, indent=2)
    fit = {"shift": shift.tolist(), "noise_survey": np.exp(target).tolist(), "noise_fitted": noise.tolist(),
           "bias_fitted": bias.tolist(), "noise_start": start["noise"], "bias_start": start["bias"],
           "bias_dc1": [base[f"roman_B1_{i + 1}"] for i in range(nlens)], "steps": record}
    with open(os.path.splitext(out)[0] + "_fit.json", "w") as f:
        json.dump(fit, f, indent=1)
    for i in range(nlens):
        print(f"lens bin {i + 1}: shift {shift[i]:+.4f}; noise {start['noise'][i]:.3e} -> {noise[i]:.3e} "
              f"(survey {np.exp(target[i]):.3e}); bias {start['bias'][i]:.3f} -> {bias[i]:.3f} "
              f"(DC1 {fit['bias_dc1'][i]:.2f})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
