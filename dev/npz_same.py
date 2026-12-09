"""Two NPZ files, array by array, bit for bit. Usage: python npz_same.py a.npz b.npz"""
import sys

import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
bad = [k for k in sorted(set(a.files) | set(b.files))
       if k not in a.files or k not in b.files
       or not (a[k].shape == b[k].shape and np.array_equal(a[k], b[k], equal_nan=True))]
print(f"{len(a.files)} and {len(b.files)} arrays:", "ALL IDENTICAL" if not bad else f"DIFFERENT: {bad}")
sys.exit(1 if bad else 0)
