"""Two outputs of one case of the option sweep (dev/sweep.py's, or the translation's from the branch `legacy`), their
vectors entry by entry: how many entries differ; the entry with the largest |difference|, its value and the difference
relative to it; the difference relative to the vector's largest |entry|; the largest relative difference over the
nonzero entries and where; and the differing entries in units in the last place of the second vector's value.

Usage: python dev/sweep_entries.py <a.npz> <b.npz> [label] [key]   (key: the array, default "dv"; b is the reference)
"""
import sys

import numpy as np


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    label = argv[2] if len(argv) > 2 else ""
    key = argv[3] if len(argv) > 3 else "dv"
    a, b = np.load(argv[0])[key], np.load(argv[1])[key]
    d = a - b
    i = int(np.argmax(np.abs(d)))
    nz = b != 0
    rel = np.zeros_like(d)
    rel[nz] = np.abs(d[nz]/b[nz])
    j = int(np.argmax(rel))
    print(f"{label}: {int(np.sum(d != 0))} of {d.size} entries differ; largest |difference| {abs(d[i]):.3e} at entry "
          f"{i}, where b gives {b[i]:.6g} (relative {abs(d[i]/b[i]):.2e}); over the vector's largest "
          f"|entry| {np.abs(d).max()/np.abs(b).max():.2e}; largest relative difference {rel[j]:.2e} at entry {j} "
          f"(value {b[j]:.6g})")
    ulp = np.abs(d[d != 0])/np.spacing(np.abs(b[d != 0]))
    print(f"   the differing entries, in units in the last place of b's value: median "
          f"{np.median(ulp):.1f}, max {ulp.max():.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
