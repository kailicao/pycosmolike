"""The option source_edge (pycosmolike/settings.py) on the function that reads it, zmax_source_photoz, with the n(z)
table's top at z = 4: "shifted", the default, adds the largest positive photo-z shift of the source bins; "fixed", the
June 2025 code's, does not; and the two agree when no shift is positive. Another value is refused.

Usage: python source_edge_switch.py   (no inputs; a few seconds)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pycosmolike import settings
from pycosmolike.legacy.cosmolike import redshift_spline, structs

TOP = 4.0
SHIFT = 0.02
failures = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}")
    if not ok:
        failures.append(what)


def edge(name, shifts):
    """zmax_source_photoz under source_edge `name`, for the photo-z shifts given to the source bins."""
    settings.set_source_edge(name)
    structs.redshift.shear_nbin = len(shifts)
    structs.redshift.shear_zdist_zall[structs.RANGE_MAX] = TOP
    for j, shift in enumerate(shifts):
        structs.nuisance.photoz[0, 0, j] = shift
    return redshift_spline.zmax_source_photoz()


check("the default is the shifted edge", settings.source_edge == "shifted")
moved = [0.01, SHIFT, -0.03]
check("shifted: the largest positive shift added", edge("shifted", moved) == TOP + SHIFT)
check("fixed: the table's top", edge("fixed", moved) == TOP)
still = [-0.01, 0.0, -0.03]
check("no positive shift: the two agree", edge("shifted", still) == edge("fixed", still) == TOP)
try:
    settings.set_source_edge("nearest")
    check("another value refused", False)
except ValueError:
    check("another value refused", settings.source_edge == "fixed")
print("FAIL: " + ", ".join(failures) if failures else "PASS")
sys.exit(1 if failures else 0)
