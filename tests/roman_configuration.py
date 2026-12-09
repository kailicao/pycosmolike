"""The Roman real-space project's forecast configuration in the package (`pycosmolike.forecast.roman_real_configuration`)
against the project's own (`configuration` of cocoa_roman_real's `covariance/roman_real_covariance.py`, which reads
its base accuracy from `covariance/default.yaml`): every setting identical, arrays bit for bit with their types, at
the base accuracy, the tests' coarse one, a boost of 2, a level of integration, and a Gaussian model; and the same
error for a boost outside 1, 2, 4, 8.

Usage: python roman_configuration.py <repo>   (needs cocoa_roman_real's covariance/ folder and the core's checkout on
PYTHONPATH; prints PASS or the failures; exit status 1 on a failure)
"""
import sys

import numpy as np

repo = sys.argv[1]
sys.path.insert(0, repo)
from pycosmolike.forecast import LOW_ACCURACY, roman_real_configuration  # noqa: E402
import roman_real_covariance  # noqa: E402


def differences(a, b, path=""):
    """The paths at which two settings differ: keys, types, shapes, dtypes, or bytes."""
    if type(a) is not type(b):
        return [f"{path}: {type(a).__name__} vs {type(b).__name__}"]
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return [f"{path}: keys {sorted(set(a) ^ set(b))}"]
        return [d for k in a for d in differences(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}: length"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}[{i}]")]
    if isinstance(a, np.ndarray):
        same = a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        return [] if same else [f"{path}: array"]
    return [] if a == b or (a != a and b != b) else [f"{path}: {a!r} vs {b!r}"]


CASES = {"the base accuracy": {}, "the tests' coarse accuracy": LOW_ACCURACY, "a boost of 2": {"accuracy_boost": 2},
         "integration level 2": {"integration_accuracy": 2},
         "a Gaussian model": {"gaussian": {"nonlimber": True, "ia": "NLA", "A1": [0.5]*8}}}
failures = []
for case, kw in CASES.items():
    try:
        d = differences(roman_real_configuration(**kw), roman_real_covariance.configuration(**kw))
    except Exception as e:
        d = [f"raised {e!r}"]
    print(f"{case}: " + ("identical" if not d else f"DIFFERENT: {d[:5]}"), flush=True)
    failures += [f"{case}: {x}" for x in d]
errors = []
for f in (roman_real_configuration, roman_real_covariance.configuration):
    try:
        f(accuracy_boost=3)
        errors.append(None)
    except ValueError as e:
        errors.append(str(e))
ok = errors[0] is not None and errors[0] == errors[1]
print("a boost of 3 refused with the same message:", "ok" if ok else f"FAILED {errors}", flush=True)
if not ok:
    failures.append("a boost of 3")
print("PASS" if not failures else f"FAILED: {failures}", flush=True)
sys.exit(1 if failures else 0)
