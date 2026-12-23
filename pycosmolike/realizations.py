"""Realizations: Gaussian draws of the data vector around a model, and sample covariances from simulated draws.

Functions
---------
draw : Realizations of the data vector, mean + L z with C = L L^T (Cholesky), z ~ N(0, I).
draw_parts : Realizations from a computed covariance's parts: the Gaussian and connected parts by Cholesky, the
    super-sample part through its factors (one draw of the long mode per shell), so that each draw can also be read
    as its parts.
sample_covariance : The sample covariance of draws, with the Hartlap factor of its inverse.

Notes
-----
These draws are Gaussian in the data vector: they reproduce its mean and covariance, not the non-Gaussian
distribution of a measured correlation function (no field is simulated; such a generator, a map of each field with
its own masks, needs a package for the sphere's harmonics and is left for later). For a test of an inference
pipeline's coverage, or of the noise of an inverse covariance estimated from simulations, they are what is needed.
The draws are reproducible: each takes a seed (NumPy's default generator, PCG64).

"""

import numpy as np


def _rng(seed) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _cholesky(cov: np.array, name: str) -> np.array:
    cov = np.asarray(cov, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"realizations: {name} of shape {cov.shape}, not square")
    try:
        return np.linalg.cholesky(0.5*(cov + cov.T))
    except np.linalg.LinAlgError:
        sigma = np.sqrt(np.abs(np.diag(cov)))
        smallest = np.linalg.eigvalsh(cov/np.outer(sigma, sigma))[0]
        raise ValueError(f"realizations: {name} is not positive definite (smallest eigenvalue of its correlation "
                         f"matrix {smallest})") from None


def draw(mean: np.array, cov: np.array, n: int, seed=None, mask: np.array = None) -> np.array:
    """Realizations of the data vector, mean + L z, with C = L L^T and z ~ N(0, I).

    Parameters
    ----------
    mean : np.array, shape: `(ndata,)`, dtype: ``float``
        The model's data vector.
    cov : np.array, shape: `(ndata, ndata)`, dtype: ``float``
    n : int
        The number of draws.
    seed : int, np.random.Generator, or None
    mask : np.array, shape: `(ndata,)`, dtype: ``int``, optional
        1 for a row kept: the draws are made on the kept rows alone (the masked rows' variances need not be
        positive) and the masked rows set to the mean.

    Returns
    -------
    np.array, shape: `(n, ndata)`, dtype: ``float``
    """
    mean = np.asarray(mean, dtype=float)
    keep = np.arange(mean.size) if mask is None else np.flatnonzero(np.asarray(mask))
    factor = _cholesky(np.asarray(cov, dtype=float)[np.ix_(keep, keep)], "the covariance")
    z = _rng(seed).standard_normal((int(n), keep.size))
    out = np.tile(mean, (int(n), 1))
    out[:, keep] += z @ factor.T
    return out


def draw_parts(mean: np.array, result: dict, n: int, seed=None, mask: np.array = None) -> dict:
    """Realizations from a computed covariance's parts (`Covariance.compute`'s result): the Gaussian and connected
    parts drawn together by Cholesky, the super-sample part as `ssc_shell @ g` with one long-mode amplitude per radial
    shell, g_n ~ N(0, ssc_weight_n), so that the draws' covariance is `total` and each draw's super-sample part is the
    response to a long mode that can be read or held fixed.

    Parameters
    ----------
    mean : np.array, shape: `(ndata,)`, dtype: ``float``
    result : dict
        With `gaussian`, `cng`, `ssc_shell`, and `ssc_weight` (as `Covariance.compute` returns them).
    n : int
    seed : int, np.random.Generator, or None
    mask : np.array, shape: `(ndata,)`, dtype: ``int``, optional
        As `draw`'s.

    Returns
    -------
    dict
        `draws` `(n, ndata)`; `long_mode` `(n, nshell)`, each draw's g; `super_sample` `(n, ndata)`, its part of the
        draws.
    """
    mean = np.asarray(mean, dtype=float)
    keep = np.arange(mean.size) if mask is None else np.flatnonzero(np.asarray(mask))
    rng = _rng(seed)
    local = np.asarray(result["gaussian"]) + np.asarray(result["cng"])
    factor = _cholesky(local[np.ix_(keep, keep)], "the Gaussian and connected parts")
    shell = np.asarray(result["ssc_shell"], dtype=float)
    weight = np.asarray(result["ssc_weight"], dtype=float)
    if shell.shape != (mean.size, weight.size) or np.any(weight < 0):
        raise ValueError("realizations: ssc_shell and ssc_weight do not match the vector, or a weight is negative")
    n = int(n)
    g = rng.standard_normal((n, weight.size))*np.sqrt(weight)
    z = rng.standard_normal((n, keep.size))
    super_sample = np.zeros((n, mean.size))
    super_sample[:, keep] = g @ shell[keep].T
    draws = np.tile(mean, (n, 1))
    draws[:, keep] += z @ factor.T + super_sample[:, keep]
    return {"draws": draws, "long_mode": g, "super_sample": super_sample}


def sample_covariance(draws: np.array) -> dict:
    """The sample covariance of draws and the Hartlap et al. (2007) factor of its inverse.

    Parameters
    ----------
    draws : np.array, shape: `(nsim, ndata)`, dtype: ``float``

    Returns
    -------
    dict
        `cov` `(ndata, ndata)`, the unbiased sample covariance; `hartlap`, (nsim - ndata - 2)/(nsim - 1), the factor
        that makes its inverse unbiased (defined for nsim > ndata + 2, else NaN); `nsim`.
    """
    draws = np.asarray(draws, dtype=float)
    nsim, ndata = draws.shape
    if nsim < 2:
        raise ValueError("realizations.sample_covariance: at least two draws")
    cov = np.cov(draws, rowvar=False)
    hartlap = (nsim - ndata - 2)/(nsim - 1) if nsim > ndata + 2 else float("nan")
    return {"cov": cov, "hartlap": hartlap, "nsim": nsim}
