"""Who set up CosmoLike's global structures last: one active owner per process.

Functions
---------
claim : Take the globals for a new owner (a `Model`'s setup, or a covariance made without a model); returns its token.
holds : Whether a token is still the active owner's.

Notes
-----
While the families run on the legacy translation (`pycosmolike._cosmolike`), every `Model` writes its state into the
same global structures, and `Model.from_config` resets them (`initial_setup`), so a second setup in a process silently
changes what the first model's next vector reads (one active `Model` per process; README, The object-oriented
package). Each setup claims the globals here; a model whose token is no longer the active one raises instead of
computing (`Model.activate` sets it up again). Legacy code that resets the globals by itself (the legacy driver,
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
