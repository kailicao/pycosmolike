"""Two or more traces of cov_trace.py compared call by call: for each shell, function, call, and array of the
reference, the largest relative difference of each other trace (max |a - b| / max |a| over the array).

Usage: python cov_trace_compare.py <ref.npz> <other.npz> [<other.npz> ...]"""
import sys
from collections import defaultdict

import numpy as np


def main(ref_file, other_files):
    ref = np.load(ref_file, allow_pickle=True)
    others = {p: np.load(p, allow_pickle=True) for p in other_files}
    rows = defaultdict(dict)
    for k in ref.files:
        a = ref[k]
        if a.dtype.kind not in "fc" or a.size == 0:
            continue
        for p, o in others.items():
            if k not in o.files:
                rows[k][p] = "missing"
            elif o[k].shape != a.shape:
                rows[k][p] = f"shape {o[k].shape} vs {a.shape}"
            else:
                scale = np.max(np.abs(a))
                rows[k][p] = 0.0 if scale == 0 else float(np.max(np.abs(a - o[k])) / scale)
    print("array | " + " | ".join(p.split("/")[-1] for p in others))

    def order(key):
        shell = key.split("/")[0]
        return (int(shell) if shell.isdigit() else -1, key)
    for k in sorted(rows, key=order):
        print(k, "|", " | ".join(f"{v:.1e}" if isinstance(v, float) else v for v in rows[k].values()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
