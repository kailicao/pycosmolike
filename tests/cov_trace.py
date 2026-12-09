"""The Fourier covariance's matter tables, call by call, on a few radial shells, from the C or the Python.

Runs cov_run.py's setup and the forecast in Fourier space (full accuracy unless COV_LOW=1) with the module's
covariance functions wrapped (covariance_halo_moments, covariance_power, covariance_tree_averages_logk,
covariance_halo_trispectrum, covariance_halo_response): for the shells named in SHELLS (comma-separated indices of the
radial grid; by default 0,5,100,335,600), each call's array inputs and outputs are saved under
"<shell>/<function>/<n>/<in|out>/<name>" (the outputs by index; the halo moments, computed for a batch of eight
shells, under the batch's first shell). The run stops at the first call of the shell after the last one traced, so
every traced shell's calls, its response included, are kept. With CONNECTED=1, only the inputs and the output of
covariance_project_connected are saved, from a whole run. cov_trace_compare.py compares two such archives.

Usage: python cov_trace.py <c:VARIANT|py> <params.json> <out.npz>
"""
import functools
import json
import os
import sys

import numpy as np

import cov_run as R

SHELLS = [int(x) for x in os.environ.get("SHELLS", "0,5,100,335,600").split(",")]
FUNCTIONS = ("covariance_halo_moments", "covariance_power", "covariance_tree_averages_logk",
             "covariance_halo_trispectrum", "covariance_halo_response")
POWER_CALLS = 4  # the forecast's loop calls covariance_power four times per shell, the first before any other call
saved, state = {}, {"power": 0, "calls": {}}


class Stop(Exception):
    """Raised at the first call after the last traced shell's, to end the forecast there."""


def keep(node, fname, args, kwargs, out):
    """Save one call's arrays under its shell, function, and count."""
    n = state["calls"].setdefault((node, fname), 0)
    state["calls"][(node, fname)] += 1
    for i, a in enumerate(args):
        kwargs = dict(kwargs, **{f"arg{i}": a})
    for k, v in kwargs.items():
        try:
            saved[f"{node}/{fname}/{n}/in/{k}"] = np.array(v)
        except Exception:  # noqa: BLE001  (an input that is not an array is not kept)
            pass
    for i, o in enumerate(out if isinstance(out, tuple) else (out,)):
        saved[f"{node}/{fname}/{n}/out/{i}"] = np.array(o)


def wrap(obj, fname):
    """Replace obj.fname by a function that calls it and keeps the call when its shell is traced. A call's shell is
    the number of covariance_power calls before it, divided by POWER_CALLS: Each shell's first call is its linear
    power, and its three other calls of covariance_power (the shifted, the nonlinear, and the long-mode power) come
    after its trispectrum. covariance_halo_moments is called twice per batch of shells (the size of its argument
    `a`), for the central and the shifted wavenumbers, before the batch's first shell; both calls are kept, under
    that shell, when the batch holds a traced shell."""
    f = getattr(obj, fname)

    @functools.wraps(f)
    def g(*args, **kwargs):
        node = state["power"] // POWER_CALLS
        if SHELLS and node > max(SHELLS):
            raise Stop()
        if fname == "covariance_power":
            state["power"] += 1
        out = f(*args, **kwargs)
        if fname == "covariance_halo_moments":
            batch = np.asarray(kwargs.get("a", args[0] if args else [])).size
            if any(node <= s < node + batch for s in SHELLS):
                keep(node, fname, args, kwargs, out)
        elif node in SHELLS:
            keep(node, fname, args, kwargs, out)
        return out
    setattr(obj, fname, g)


def wrap_connected(obj):
    """Keep the inputs and the output of obj.covariance_project_connected."""
    f = obj.covariance_project_connected

    def g(*args, **kwargs):
        out = f(*args, **kwargs)
        keep("all", "covariance_project_connected", args, kwargs, out)
        return out
    obj.covariance_project_connected = g


def main(which, par_file, out):
    ci = R.driver.load(which)
    s = R.settings_dc1(json.load(open(par_file)))
    R.initialize_forecast(interface=ci, settings=s, project=R.driver.BUILD)
    backend = getattr(ci, "covariance", None)
    objects = [o for o in (ci, backend) if o is not None]
    if os.environ.get("CONNECTED"):
        SHELLS.clear()
        for obj in objects:
            if hasattr(obj, "covariance_project_connected"):
                wrap_connected(obj)
    else:
        for obj in objects:
            for fname in FUNCTIONS:
                if hasattr(obj, fname):
                    wrap(obj, fname)
    try:
        R.compute_forecast(interface=ci, settings=s, space="fourier", backend=backend)
    except Stop:
        pass
    np.savez(out, **saved)
    print(which, "saved", len(saved), "arrays for shells", SHELLS or "all (the connected projection)", "->", out,
          flush=True)
    os._exit(0)  # the C module crashes at exit after its file is saved; leave before its destructors run


if __name__ == "__main__":
    main(*sys.argv[1:4])
