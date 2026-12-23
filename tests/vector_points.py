"""The real-space data vector at points spread over the prior, from a C build or the translation: the other side of
the `main` branch's tests/vector_points.py, whose folder of points (parameters and CAMB tables) this reads.

One process computes every point in order, as a chain does, through driver.py's calls.

Usage, from this folder: python vector_points.py <c:VARIANT|py> <dataset folder> <dataset file> <points> <out.npy>
"""
import json
import os
import sys

import numpy as np

import driver


def main(which, folder, dataset, points, out):
    ci = driver.load(which)
    driver.initialize(ci, driver.read_dataset(folder, dataset))
    names = sorted(f[:-5] for f in os.listdir(points)
                   if f.endswith(".json") and os.path.exists(os.path.join(points, f[:-5] + ".npz")))
    vectors = []
    for name in names:
        with open(os.path.join(points, name + ".json")) as f:
            driver.set_params(ci, os.path.join(points, name + ".npz"), json.load(f))
        vectors.append(np.array(ci.compute_data_vector_masked()))
    np.save(out, np.array(vectors))
    print(f"{which}: {len(vectors)} vectors -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:6])
