"""The Numba warm-up from signatures alone: every kernel a run compiles, compiled ahead into the cache, in parallel.

The first vector of a process on an empty Numba cache spends about 20 s compiling the kernels it calls (docs/speed.md,
Dec 8, 2026). Numba compiles a kernel for the argument types it is called with, not their values, so the kernels can
be compiled without inputs once their signatures are known. `record` runs one DC1 vector and saves every dispatcher's
signatures (as Numba's type objects, pickled: their text form does not compile to the same types); `warm` compiles
them into the cache (NUMBA_CACHE_DIR, else Numba's default), split over processes; `first` times a fresh process's
setup and first vector. The signatures file holds Numba's types and is tied to the Numba version that wrote it.

  python dev/numba_warm.py record <repo> <sigs.pkl> [fourier]
  python dev/numba_warm.py warm <repo> <sigs.pkl> <nproc>
  python dev/numba_warm.py first <repo> [fourier]

The inputs' folder in PYCOSMOLIKE_DATA, as tests/README.md says.
"""
import importlib
import json
import os
import pickle
import pkgutil
import sys
import time


def dispatchers(repo):
    """Every Numba dispatcher defined in the package's modules: (module, name) -> dispatcher."""
    sys.path.insert(0, repo)
    import numba.core.registry
    import pycosmolike
    out = {}
    for m in pkgutil.walk_packages(pycosmolike.__path__, "pycosmolike."):
        if m.name.endswith(".cobaya"):
            continue
        mod = importlib.import_module(m.name)
        for k, v in vars(mod).items():
            if isinstance(v, numba.core.registry.CPUDispatcher) and getattr(v, "__module__", None) == m.name:
                out[(m.name, k)] = v
    return out


def vector(repo, fourier):
    sys.path.insert(0, repo)
    import numpy as np
    from pycosmolike import Config, Likelihood, Model
    B = os.environ["PYCOSMOLIKE_DATA"]
    t0 = time.perf_counter()
    if fourier:
        cfg = Config.from_dataset(os.path.join(B, "fourier", "dc1_fourier"), "dc1.dataset",
                                  layout={"ggl_exclude": [[7, 0], [7, 1]], "fourier_bands": "centers"},
                                  twopoint={"adopt_limber_gs": 1, "adopt_limber_gg": 1})
        camb, par = os.path.join(B, "camb_dc1_fourier_ml.npz"), "dc1_fourier_ml.json"
    else:
        cfg = Config.from_dataset(os.path.join(B, "dc1_real"), "dc1.dataset")
        camb, par = os.path.join(B, "camb_dc1_real_ml.npz"), "dc1_real_ml.json"
    model = Model.from_config(cfg)
    like = Likelihood.from_config(cfg, model.layout)
    params = json.load(open(os.path.join(repo, "tests", "params", par)))
    t1 = time.perf_counter()
    model.update(params, dict(np.load(camb)))
    dv = model.compute_data_vector(like.mask)
    t2 = time.perf_counter()
    print(f"setup {t1 - t0:.2f} s, first vector {t2 - t1:.2f} s, chi2 {like.chi2(dv)!r}", flush=True)


def main():
    what, repo = sys.argv[1], sys.argv[2]
    if what == "record":
        vector(repo, len(sys.argv) > 4)
        sigs = [[m, k, list(d.signatures)] for (m, k), d in sorted(dispatchers(repo).items()) if d.signatures]
        pickle.dump(sigs, open(sys.argv[3], "wb"))  # the type objects themselves: text does not round-trip
        print(f"{len(sigs)} dispatchers with signatures, {sum(len(s[2]) for s in sigs)} signatures")
    elif what == "warm":
        sigs, nproc = pickle.load(open(sys.argv[3], "rb")), int(sys.argv[4])
        if len(sys.argv) > 5:  # a worker: its share
            i = int(sys.argv[5])
            ds = dispatchers(repo)
            for m, k, ss in sigs[i::nproc]:
                for s in ss:
                    ds[(m, k)].compile(s)
            return
        import subprocess
        t0 = time.perf_counter()
        ps = [subprocess.Popen([sys.executable, __file__, "warm", repo, sys.argv[3], str(nproc), str(i)])
              for i in range(nproc)]
        rc = [p.wait() for p in ps]
        print(f"warm-up in {nproc} processes: {time.perf_counter() - t0:.1f} s, return codes {rc}")
    elif what == "first":
        vector(repo, len(sys.argv) > 3)


if __name__ == "__main__":
    main()
