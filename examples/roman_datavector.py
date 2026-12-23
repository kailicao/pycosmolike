# Usage: python examples/roman_datavector.py <dataset folder> <dataset file> <params.json> <camb.npz> <out.npy>
# The dataset folder holds the files its .dataset file names (n(z), mask, data, covariance): real space with
# n_theta, Fourier space with n_cl (cocoa_roman_fourier's dataset; ggl_exclude [[7, 0], [7, 1]] and the band centers
# there, as in the challenge).
# The params file gives the nuisance parameters by name (roman_M1, roman_B1_1, ...); camb.npz the provider's
# tables (tests/camb_inputs.py writes them). Prints the setup and vector times and chi^2 against the data.
"""One theory data vector of Roman's 3x2pt analysis at given parameters, from the classes."""

import json
import sys
import time

import numpy as np

from pycosmolike import Config, Likelihood, Model


def main(folder: str, dataset: str, par_file: str, camb_npz: str, out: str) -> None:
    t0 = time.perf_counter()
    cfg = Config.from_dataset(folder, dataset)
    if cfg.layout.space == "fourier":
        cfg.layout.ggl_exclude = [[7, 0], [7, 1]]  # The Fourier challenge's (EXAMPLE_MCMC.yaml).
        cfg.layout.fourier_bands = "centers"  # The challenge's vector, at the band centers as its data are.
    model = Model.from_config(cfg)
    like = Likelihood.from_config(cfg, model.layout)
    like.apply()
    t1 = time.perf_counter()
    model.update(json.load(open(par_file)), dict(np.load(camb_npz)))
    dv = model.compute_data_vector(like.mask)
    t2 = time.perf_counter()
    np.save(out, dv)
    print(f"setup {t1-t0:.2f} s, data vector {t2-t1:.2f} s, {dv.size} entries, chi2 {like.chi2(dv):.6g} -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:6])
