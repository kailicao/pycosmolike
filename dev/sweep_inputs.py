"""The option sweep's own inputs (dev/sweep.py), made once; each file is skipped if it exists, never overwritten.

Usage: python dev/sweep_inputs.py [out folder]   (default: sweep_inputs/ in the inputs' folder, PYCOSMOLIKE_DATA)

From the repository's top folder, with CAMB on PYTHONPATH (tests/README.md, What they need) and DC1's CAMB tables
(camb_dc1_real_ml.npz) in PYCOSMOLIKE_DATA. The CAMB runs are those of tests/camb_inputs.py and
tests/fourier_project.py, loaded from their files. What it writes:

  params_cosmo2.json        the DC1 ML point with every cosmological parameter moved (mnu 0.10 eV)
  params_cosmo2_mnu0.json   the same with massless neutrinos
  camb_cosmo2.npz           camb_inputs.py's real-space grids (kmax 5), at params_cosmo2.json
  camb_cosmo2_mnu0.npz      the same at params_cosmo2_mnu0.json
  camb_cosmo2_w0wa.npz      the same at params_cosmo2.json with w0 = -0.9, wa = -0.3 (camb_inputs.py fixes w = -1,
                            wa = 0; here CAMBparams.set_dark_energy is wrapped to pass these instead)
  camb_cosmo2_fourier.npz   fourier_project.py's Fourier grids (kmax 20, pk_z_refinement 2), at params_cosmo2.json
  camb_ml_nocb.npz          camb_dc1_real_ml.npz with lnP_linear_cb emptied (the provider gives no P_cb)
  baryon_pcs.txt            4 deterministic "principal components" for the 2115 entries of DC1's real vector
"""
import importlib.util
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(REPO, "tests")


def script(name):
    """One of tests/'s input scripts, loaded from its file and registered under its name (fourier_project imports
    camb_inputs)."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(TESTS, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv):
    data = os.environ["PYCOSMOLIKE_DATA"]
    out = os.path.abspath(argv[0] if argv else os.path.join(data, "sweep_inputs"))
    os.makedirs(out, exist_ok=True)
    ml = json.load(open(os.path.join(TESTS, "params", "dc1_real_ml.json")))
    p2 = dict(ml, As_1e9=2.1, ns=0.955, H0=67.5, omegab=0.046, omegam=0.31, mnu=0.10)
    p0 = dict(p2, mnu=0.0)

    def write_json(name, d):
        path = os.path.join(out, name)
        if not os.path.exists(path):
            json.dump(d, open(path, "w"), indent=1)
        return path

    f2, f0 = write_json("params_cosmo2.json", p2), write_json("params_cosmo2_mnu0.json", p0)

    import camb
    camb_inputs = script("camb_inputs")
    fourier_project = script("fourier_project")

    def once(name, fn):
        path = os.path.join(out, name)
        if os.path.exists(path):
            print("exists:", path)
            return
        fn(path)

    once("camb_cosmo2.npz", lambda p: camb_inputs.main(f2, p, 5.0))
    once("camb_cosmo2_mnu0.npz", lambda p: camb_inputs.main(f0, p, 5.0))

    def w0wa(path):
        orig = camb.CAMBparams.set_dark_energy

        def patched(self, w=-1.0, cs2=1.0, wa=0, dark_energy_model="fluid"):
            return orig(self, w=-0.9, cs2=cs2, wa=-0.3, dark_energy_model=dark_energy_model)
        camb.CAMBparams.set_dark_energy = patched
        try:
            camb_inputs.main(f2, path, 5.0)
        finally:
            camb.CAMBparams.set_dark_energy = orig

    once("camb_cosmo2_w0wa.npz", w0wa)
    once("camb_cosmo2_fourier.npz", lambda p: fourier_project.camb_main(f2, p, 20.0, 2))

    def nocb(path):
        t = dict(np.load(os.path.join(data, "camb_dc1_real_ml.npz")))
        t["lnP_linear_cb"] = np.zeros(0)
        np.savez(path, **t)

    once("camb_ml_nocb.npz", nocb)

    def pcs(path):
        n, k = 2115, 4
        i = np.arange(n)[:, None]
        j = np.arange(1, k + 1)[None, :]
        a = 1e-7*np.sin(0.01*j*i + j)*np.exp(-i/(400.0*j))
        np.savetxt(path, a, fmt="%.17g")

    once("baryon_pcs.txt", pcs)
    print("inputs in", out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
