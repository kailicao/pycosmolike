"""The names a user imports from the package's top (`from pycosmolike import Model`): each is the object of the module
that defines it; `import pycosmolike` alone imports none of the package's modules, so that the settings read from the
environment (PYCOSMOLIKE_VERSION, PYCOSMOLIKE_THREADS) are read when a module that needs them is first imported, as
without the top-level names; and an unknown name raises AttributeError.

Usage: python top_names.py <repo>   (needs no inputs; prints PASS or the failures; exit status 1 on a failure)
"""
import importlib
import os
import sys

repo = sys.argv[1]
sys.path.insert(0, repo)
failures = []


def check(name: str, ok: bool) -> None:
    print(f"{name}: {'ok' if ok else 'FAILED'}", flush=True)
    if not ok:
        failures.append(name)


NAMES = {"Config": "config", "Model": "model", "Likelihood": "likelihood", "Covariance": "covariance",
         "covariance_from_forecast": "forecast", "roman_dc1_settings": "forecast",
         "covariance_from_model": "forecast", "covariance_at": "forecast"}

import pycosmolike  # noqa: E402
loaded = sorted(m for m in sys.modules if m.startswith("pycosmolike."))
check("import pycosmolike imports none of its modules", not loaded)
os.environ["PYCOSMOLIKE_VERSION"] = "dc1"  # set after the package's import, before its first module
try:
    from pycosmolike import Model  # noqa: E402, F401
    from pycosmolike.support import settings  # noqa: E402
    check("a setting given after `import pycosmolike` is read", settings.cosmolike_version == "dc1")
except ImportError as e:
    check(f"from pycosmolike import Model ({e})", False)
for name, module in NAMES.items():
    try:
        ok = getattr(pycosmolike, name) is getattr(importlib.import_module(f"pycosmolike.{module}"), name)
    except AttributeError:
        ok = False
    check(f"pycosmolike.{name} is pycosmolike.{module}.{name}", ok)
check("__all__ lists the names", sorted(getattr(pycosmolike, "__all__", [])) == sorted(NAMES))
try:
    pycosmolike.NoSuchName
    check("an unknown name raises AttributeError", False)
except AttributeError:
    check("an unknown name raises AttributeError", True)
print("PASS" if not failures else f"FAILED: {failures}", flush=True)
sys.exit(1 if failures else 0)
