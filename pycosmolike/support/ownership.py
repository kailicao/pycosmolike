"""Who set up CosmoLike's global structures last: one active owner per process.

Functions
---------
claim : Take the globals for a new owner (a `Model`'s setup, or a covariance made without a model); returns its token.
holds : Whether a token is still the active owner's.

Notes
-----
While the families run on the translation (`pycosmolike._translated`), every `Model` writes its state into the
same global structures, and `Model.from_config` resets them (`initial_setup`), so a second setup in a process silently
changes what the first model's next vector reads (one active `Model` per process; docs/status.md, Several models in
one process). Each setup claims the globals here; a model whose token is not the active one raises instead of computing
(`Model.activate` sets it up again). Code of the translation's that resets the globals by itself (its driver,
`initial_setup` called directly) is not seen here.

"""

_active = None  # The token of the owner that set up the globals last (None before any setup).


def claim() -> object:
    """Take the globals for a new owner; every earlier token stops holding them.

    Returns
    -------
    object
        The new owner's token.

    """
    global _active
    _active = object()
    return _active


def holds(token: object) -> bool:
    """Whether `token` is the active owner's (False for None)."""
    return token is not None and token is _active
