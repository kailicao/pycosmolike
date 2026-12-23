"""Each `Model`'s own copy of the translation's module-level state, swapped in when the model is activated.

Functions
---------
set_mode : "setup" (the default: a model that lost the globals is set up again) or "swap" (each model keeps its own
    state, and activating it rebinds the translation's module-level names to that state).
fresh : A new state: the translation's module-level values as they were when the package was imported, deep-copied.
install : Make a state the one the translation reads; the outgoing state keeps the values its names were rebound to.
new_owner : The state for a new owner of the globals (a model's setup, or a covariance made without a model).

Notes
-----
While the families run on the translation (`pycosmolike._translated`), CosmoLike's global structures and the
translated files' static variables live in the modules (`structs.cosmology`, a cache key, a table), so one setup per
process owns them (`support/ownership.py`). In "swap" mode each model owns its own copy of every module-level value of
the translation (the 12 structures, the caches, the singletons' instances), made from the values at import before the
model's setup, and `Model.activate` installs that copy instead of setting the model up again: A switch between models
costs a rebinding of about 600 names, and each model's caches survive the switch. This works because the translation
reads the globals by module attribute at call time (`structs.cosmology`, never a module-level alias), so a rebinding
reaches every reader; `tests/model_state.py` checks alternating models bit for bit against single ones. Kept per
process: the cache keys' generator (`RandomNumber`, so that keys stay unique across models) and the pure caches of
`lib/gsl.py`. The package's own classes keep their state on their instances. The package settings that a model writes
at its setup (`settings.cosmolike_version`, `settings.source_edge`) are written again at each activation.

"""
import copy
import importlib
import pkgutil
import types

MODES = ("setup", "swap")
mode = "setup"
KEEP = {("pycosmolike._translated.cosmolike.generic_interface_helpers",
         "_RandomNumber_get_instance_instance")}  # Per process: the cache keys stay unique across models.

_modules = None  # The translation's modules, all imported (name -> module).
_pristine = None  # Their module-level values at import, deep-copied once.
_current = None  # The installed state (module name -> {name: value}), or None before the first install.


def set_mode(new: str) -> None:
    """Select "setup" (the default) or "swap"; a model takes the mode in force at its setup."""
    global mode
    if new not in MODES:
        raise ValueError(f"state mode must be one of {MODES}, not {new!r}")
    mode = new


def _is_data(value: object) -> bool:
    """A module-level value that is state (not a module, function, class, or compiled function)."""
    if isinstance(value, (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)):
        return False
    return not callable(value)


def _translation() -> dict:
    global _modules
    if _modules is None:
        import pycosmolike._translated as tr
        _modules = {m.name: importlib.import_module(m.name)
                    for m in pkgutil.walk_packages(tr.__path__, tr.__name__ + ".")}
    return _modules


def _snapshot() -> dict:
    return {name: {k: v for k, v in vars(module).items()
                   if not (k.startswith("__") and k.endswith("__")) and (name, k) not in KEEP and _is_data(v)}
            for name, module in _translation().items()}


def init() -> None:
    """Take the import-time snapshot (once; before any setup: `pycosmolike.model` calls it when it is imported)."""
    global _pristine
    if _pristine is None:
        _pristine = copy.deepcopy(_snapshot())  # One deep copy: values shared between modules stay shared.


def fresh() -> dict:
    """A new state, the import-time values deep-copied (about 1 ms)."""
    init()
    return copy.deepcopy(_pristine)


def install(state: dict) -> None:
    """Make `state` the translation's: first the installed state takes back the values its names now hold (a static
    rebound by `global` is kept by its owner), then every name is rebound to `state`'s value."""
    global _current
    modules = _translation()
    if state is _current:
        return
    if _current is not None:
        for name, values in _current.items():
            module = modules[name]
            for k in values:
                values[k] = getattr(module, k)
    for name, values in state.items():
        module = modules[name]
        for k, v in values.items():
            setattr(module, k, v)
    _current = state


def new_owner() -> dict:
    """The state a new owner of the globals (a `Model`'s setup, or a covariance made without a model) works in. In
    "swap" mode, a fresh state, installed, which the owner keeps. In the default mode, a fresh state too, installed but
    kept by no one, once any state is installed (a "swap" model's, which the setup would otherwise write into, and which
    that model's `activate` would then take for its own, unchanged); before that, None: the module values as they are,
    the default mode's behavior when no "swap" model was ever set up."""
    if mode == "swap" or _current is not None:
        state = fresh()
        install(state)
        return state if mode == "swap" else None
    return None
