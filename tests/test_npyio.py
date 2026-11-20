"""The NPY path (pycosmolike/npyio.py) against the text path: the binary copies and the vectors, bit for bit.

1. The tables: each table of DC1's real-space and Fourier-space datasets read by generic_interface.read_table on the
   text path and on the NPY path, in a fresh tables folder (the copy written, then loaded), compared bit for bit
   (dtype, shape, and bytes); then the errors: a missing file and a malformed text give the text path's error on the
   NPY path too, and leave no copy.
2. The inverses: DC1's real-space covariance inverted by IP_set_inv_cov in this process, on the text path and on the
   NPY path in a fresh tables folder: the inverse kept by the first NPY setup equal bit for bit to the one computed
   from the same masked covariance; a miss computes and writes the copy, a hit loads it without solving; the
   setup's matrices (the masked and squeezed covariance and inverse) equal bit for bit on the text path, the miss,
   and the hit; a changed mask or covariance misses; a copy cut short, altered, or missing is computed again (and
   rewritten), with the same matrices.
3. The vectors: the real-space vector (driver.py), the Fourier vectors of fourier_dv.py (Limber and non-Limber
   clustering) and of fourier_project.py, each run with PYCOSMOLIKE_IO=text and =npy in its own process, compared bit
   for bit, with the setup times the scripts print. The NPY runs use the tables folder of the environment
   (`PYCOSMOLIKE_TABLES`, else ~/.cache/pycosmolike/tables), whose copies they write when missing.

Usage: python test_npyio.py   (INVERSES=0 skips part 2, VECTORS=0 part 3; OUT=<folder> keeps the vectors, else a
       temporary folder)
"""
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import driver

sys.path.insert(0, driver.REPO)
from pycosmolike import npyio  # noqa: E402
from pycosmolike.legacy.cosmolike import generic_interface as gi  # noqa: E402

REAL = os.path.join(driver.BUILD, "dc1_real")
FOURIER = os.path.join(driver.BUILD, "fourier", "dc1_fourier")
TABLES = [os.path.join(REAL, f) for f in ("challenge1.nz", "dc1.mask", "challenge1.modelvector", "cov_dc1")]
TABLES += [os.path.join(FOURIER, f) for f in ("dc1.mask", "challenge1.modelvector", "cov_dc1")]
HERE = os.path.dirname(os.path.abspath(__file__))


def same(a, b):
    """Equal bit for bit: dtype, shape, and bytes."""
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def tables_part(failures):
    """Part 1: each table on both paths in a fresh tables folder, then the errors."""
    keep = os.environ.get(npyio.TABLES_ENV)
    with tempfile.TemporaryDirectory(prefix="pycosmolike-npyio-") as tmp:
        os.environ[npyio.TABLES_ENV] = os.path.join(tmp, "tables")
        for path in TABLES:
            npyio.set_io_mode("text")
            t = time.perf_counter(); ref = gi.read_table(path); t_text = time.perf_counter() - t
            npyio.set_io_mode("npy")
            t = time.perf_counter(); first = gi.read_table(path); t_first = time.perf_counter() - t
            t = time.perf_counter(); again = gi.read_table(path); t_npy = time.perf_counter() - t
            ok = same(ref, first) and same(ref, again) and npyio.used[-1][3] == "loaded" and again.flags.writeable
            failures += [] if ok else [path]
            print(f"{'equal ' if ok else 'DIFFER'} {os.path.relpath(path, driver.BUILD):40s} {str(ref.shape):15s}"
                  f" text {t_text*1e3:8.1f} ms, copy written {t_first*1e3:8.1f} ms, loaded {t_npy*1e3:7.1f} ms",
                  flush=True)

        # The errors: the text path's, and no copy.
        bad = os.path.join(tmp, "bad.txt")
        with open(bad, "w") as f:
            f.write("1 2 3\n4 5\n")
        for name, path in (("missing file", os.path.join(tmp, "none.txt")), ("malformed text", bad)):
            seen = []
            for io_mode in ("text", "npy"):
                npyio.set_io_mode(io_mode)
                try:
                    gi.read_table(path)
                    seen.append("no error")
                except SystemExit as e:
                    seen.append(f"SystemExit({e.code})")
            copies = [f for f in os.listdir(os.environ[npyio.TABLES_ENV]) if f.endswith(".npy")]
            ok = seen[0] == seen[1] != "no error" and len(copies) == len(TABLES)
            failures += [] if ok else [name]
            print(f"{'equal ' if ok else 'DIFFER'} {name}: text {seen[0]}, npy {seen[1]}, {len(copies)} copies",
                  flush=True)
    npyio.set_io_mode("text")
    if keep is None:
        os.environ.pop(npyio.TABLES_ENV, None)
    else:
        os.environ[npyio.TABLES_ENV] = keep


INV_MATRICES = ("cov_masked_", "inv_cov_masked_", "cov_masked_sqzd_", "inv_cov_masked_sqzd_")


def inverses_part(failures):
    """Part 2: IP_set_inv_cov's cached inverse on DC1's real-space covariance, in a fresh tables folder."""
    keep = os.environ.get(npyio.TABLES_ENV)
    ci = driver.load("py")
    ds = driver.read_dataset(REAL, "dc1.dataset")
    npyio.set_io_mode("text")
    driver.initialize(ci, ds)  # the text path: mask, data, and covariance set once
    ip = gi.IP.get_instance()
    order = np.array([0, 1, 2], dtype=np.int32)  # init_data_real's block order (real space, 3x2pt)
    solves = [0]
    solve = np.linalg.solve

    def counted_solve(*a, **k):
        solves[0] += 1
        return solve(*a, **k)

    def setup(io_mode, mask=ds["mask_file"], cov=ds["cov_file"]):
        """set_mask, set_data, and set_inv_cov again on the given path; the matrices, solves, and copies used."""
        npyio.set_io_mode(io_mode)
        n_used, solves[0] = len(npyio.used), 0
        ip.set_mask(0, 3, mask, order)
        ip.set_data(ds["data_file"])
        ip.set_inv_cov(cov)
        events = [u[3] for u in npyio.used[n_used:] if u[0] == "set_inv_cov"]
        return {k: getattr(ip, k).copy() for k in INV_MATRICES}, solves[0], events

    def check(name, ok, detail=""):
        failures.extend([] if ok else [name])
        print(f"{'equal ' if ok else 'DIFFER'} {name}{': ' + detail if detail else ''}", flush=True)

    def same_all(a, b):
        return all(same(a[k], b[k]) for k in INV_MATRICES)

    np.linalg.solve = counted_solve
    try:
        with tempfile.TemporaryDirectory(prefix="pycosmolike-npyio-inv-") as tmp:
            os.environ[npyio.TABLES_ENV] = os.path.join(tmp, "tables")
            ref, n_text, ev_text = setup("text")
            check("text path: solved, no copy", n_text == 1 and ev_text == [], f"{n_text} solve, events {ev_text}")

            # The computed inverse, as IP_set_inv_cov computes it before its masking loops (the same operations).
            cov = ref["cov_masked_"]
            sigma = np.sqrt(np.diag(cov))
            sigma_pair = np.outer(sigma, sigma)
            computed = solve(cov/sigma_pair, np.eye(cov.shape[0]))/sigma_pair

            miss, n_miss, ev_miss = setup("npy")
            check("npy, first setup: solved, copy written", n_miss == 1 and ev_miss == ["written"],
                  f"{n_miss} solve, events {ev_miss}")
            copies = [f for f in os.listdir(os.environ[npyio.TABLES_ENV]) if f.startswith("set_inv_cov-")]
            copy = os.path.join(os.environ[npyio.TABLES_ENV], copies[0]) if len(copies) == 1 else None
            kept = npyio.load_inverse(Path(copy), cov.shape) if copy else None
            check("the kept inverse equals the computed one", kept is not None and same(kept, computed),
                  f"{len(copies)} copy, shape {None if kept is None else kept.shape}")
            hit, n_hit, ev_hit = setup("npy")
            check("npy, second setup: loaded, no solve", n_hit == 0 and ev_hit == ["loaded"],
                  f"{n_hit} solve, events {ev_hit}")
            check("matrices: text = npy miss = npy hit", same_all(ref, miss) and same_all(ref, hit))

            # A changed mask: one more entry masked (the first one kept).
            mask_file = os.path.join(tmp, "changed.mask")
            table = np.loadtxt(ds["mask_file"])
            first = int(np.flatnonzero(table[:, 1] > 0.99)[0])
            with open(mask_file, "w") as f:
                f.writelines(f"{int(i)} {m if int(i) != first else 0.0}\n" for i, m in table)
            changed, n_mask, ev_mask = setup("npy", mask=mask_file)
            check("npy, changed mask: a miss", n_mask == 1 and ev_mask == ["written"]
                  and not same(changed["inv_cov_masked_"], ref["inv_cov_masked_"]), f"events {ev_mask}")

            # A changed covariance: one diagonal entry raised by 1%, through read_table (the file is 159 MB).
            read_table = gi.read_table

            def changed_table(path):
                t = read_table(path)
                if path == ds["cov_file"]:
                    t = t.copy()
                    row = int(np.flatnonzero((t[:, 0] == first) & (t[:, 1] == first))[0])
                    t[row, 8] *= 1.01
                return t

            gi.read_table = changed_table
            try:
                changed, n_cov, ev_cov = setup("npy")
            finally:
                gi.read_table = read_table
            check("npy, changed covariance: a miss", n_cov == 1 and ev_cov == ["written"]
                  and not same(changed["inv_cov_masked_"], ref["inv_cov_masked_"]), f"events {ev_cov}")

            # A copy cut short, then one with an altered byte, then none: each computed again, the same matrices.
            size = os.path.getsize(copy)
            with open(copy, "r+b") as f:
                f.truncate(size//2)
            again, n1, ev1 = setup("npy")
            check("npy, copy cut short: computed and rewritten", n1 == 1 and ev1 == ["rejected", "written"]
                  and same_all(ref, again), f"events {ev1}")
            with open(copy, "r+b") as f:
                f.seek(size//2)
                byte = f.read(1)
                f.seek(size//2)
                f.write(bytes([byte[0] ^ 1]))
            again, n2, ev2 = setup("npy")
            check("npy, copy altered: computed and rewritten", n2 == 1 and ev2 == ["rejected", "written"]
                  and same_all(ref, again), f"events {ev2}")
            os.remove(copy)
            again, n3, ev3 = setup("npy")
            check("npy, copy missing: computed and written", n3 == 1 and ev3 == ["written"]
                  and same_all(ref, again), f"events {ev3}")
            again, n4, ev4 = setup("npy")
            check("npy, after the rewrite: loaded", n4 == 0 and ev4 == ["loaded"] and same_all(ref, again),
                  f"events {ev4}")
    finally:
        np.linalg.solve = solve
        npyio.set_io_mode("text")
        if keep is None:
            os.environ.pop(npyio.TABLES_ENV, None)
        else:
            os.environ[npyio.TABLES_ENV] = keep


RUNS = [  # (name, script and arguments with {out}, output's suffix)
    ("real", ["driver.py", "py", REAL, "dc1.dataset", "params/dc1_real_ml.json",
              os.path.join(driver.BUILD, "camb_dc1_real_ml.npz"), "{out}"], ".npy"),
    ("fourier_dv", ["fourier_dv.py", "py", "params/dc1_fourier_ml.json",
                    os.path.join(driver.BUILD, "camb_dc1_fourier_ml.npz"), "{out}"], ".npz"),
    ("fourier_project", ["fourier_project.py", "dv", "py", "params/dc1_fourier_ml.json",
                         os.path.join(driver.BUILD, "fourier", "camb_ml_zref2.npz"), "{out}"], ".npy"),
]


def vectors_part(failures, out):
    """Part 3: each vector on both paths, in its own process, compared bit for bit."""
    for name, args, suffix in RUNS:
        got = {}
        for io_mode in ("text", "npy"):
            path = os.path.join(out, f"{name}_{io_mode}{suffix}")
            env = dict(os.environ, PYCOSMOLIKE_IO=io_mode, OMP_NUM_THREADS="1")
            t = time.perf_counter()
            run = subprocess.run([sys.executable] + [a.format(out=path) for a in args], cwd=HERE, env=env,
                                 capture_output=True, text=True)
            wall = time.perf_counter() - t
            last = (run.stdout.strip().splitlines() or [""])[-1]
            if run.returncode != 0:
                failures.append(f"{name} {io_mode}")
                print(f"FAILED {name} {io_mode}:\n{run.stdout[-2000:]}\n{run.stderr[-2000:]}", flush=True)
                continue
            init = re.search(r"init ([0-9.]+) s", last)
            print(f"       {name} {io_mode}: {wall:.1f} s in all{', setup ' + init.group(1) + ' s' if init else ''}"
                  f"  ({last})", flush=True)
            data = np.load(path)
            got[io_mode] = {k: data[k] for k in data.files} if suffix == ".npz" else {"dv": data}
        if len(got) == 2:
            ok = got["text"].keys() == got["npy"].keys() and all(same(got["text"][k], got["npy"][k])
                                                                  for k in got["text"])
            failures += [] if ok else [name]
            shapes = ", ".join(f"{k} {v.shape}" for k, v in got["text"].items())
            print(f"{'equal ' if ok else 'DIFFER'} {name}: {shapes}", flush=True)


def main():
    failures = []
    tables_part(failures)
    if os.environ.get("INVERSES", "1") != "0":
        inverses_part(failures)
    if os.environ.get("VECTORS", "1") != "0":
        out = os.environ.get("OUT")
        if out:
            os.makedirs(out, exist_ok=True)
            vectors_part(failures, out)
        else:
            with tempfile.TemporaryDirectory(prefix="pycosmolike-npyio-out-") as tmp:
                vectors_part(failures, tmp)
    print("all equal" if not failures else f"FAILURES: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
