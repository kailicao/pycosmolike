"""Fast mock data vectors: at the multipoles where few modes make the statistics non-Gaussian, the spectra of every pair
of fields drawn as a sample covariance of Gaussian modes and measured with the covariance's own operators; the rest of
the Gaussian part drawn as a Gaussian; and the super-sample mode added.

Functions
---------
mode_weights : The weights of a non-integer number of modes, below the number of fields.

Classes
-------
MockGenerator : Mocks of a covariance's data vector, from the parts `Covariance.compute` returns.

Notes
-----
Where `pycosmolike.realizations` draws data vectors from a Gaussian with the covariance, the mocks here draw the
fields' spectra at l <= `l_split`: At each such l, the measured spectra of all fields (the lens bins, and the source
bins' E and B modes) form the sample covariance of nu_l = f_sky (2l + 1) Gaussian modes of the fields' joint power T_l
(the signal `field_spectra`, the sources' B modes `b_spectra` if the alignments give any, and the white `noise` on the
diagonal), drawn exactly, at any real nu at least the number of joint fields p, by the Bartlett decomposition (a cost
per multipole independent of nu), and below p as ceil(nu) explicit modes whose weights sum to 1 and whose squares sum
to 1/nu (one mode, of weight 1, where nu < 1, l <= 8 at DC1's area: its variance T^2 in place of T^2/nu). The noise
bias is subtracted, and each data entry is the operator-weighted sum over l of its pair's measured spectrum (xi+ from E
+ B, xi- from E - B, gamma_t from the lens-E pair, w from the lens pair; in Fourier space each band from E).

The covariance of that low-l part is known in closed form, sum_l O_r(l) O_s(l) q_l (T_ac T_bd + T_ad T_bc) over the
pairs (a, b) and (c, d) of the two entries, q_l the draw's 1/nu (or the weights' squares' sum); the rest of the
covariance's Gaussian part, the Gaussian part minus it, is drawn as a Gaussian (its few negative eigenvalues, from the
f_sky form against the mask's pair areas, set to zero and reported as `remainder_clipped`). So the mocks' covariance
is the Gaussian part, and the multipoles with few modes keep the Wishart statistics of the measured spectra, which a
Gaussian draw of the vector does not: the skewness of each entry and of the chi^2, the kind of test a likelihood's form
needs at a survey's area. The super-sample part enters as `ssc_shell @ g`, g_n ~ N(0, `ssc_weight_n`), a long mode
per radial shell (as `realizations.draw_parts`); the connected part is not drawn.
"""

import math

import numpy as np


def mode_weights(nu: float) -> np.array:
    """The weights of ceil(nu) modes: they sum to 1, and their squares to 1/nu (one mode, weight 1, for nu <= 1)."""
    n = max(1, math.ceil(nu - 1e-12))
    if n == 1:
        return np.ones(1)
    k = n - 1  # k modes of weight a and one of weight b = 1 - k a, with k a^2 + b^2 = 1/nu.
    disc = k*k - k*n*(1.0 - 1.0/nu)
    a = (k + math.sqrt(max(disc, 0.0)))/(k*n)
    b = 1.0 - k*a
    if b < 0.0:
        a = (k - math.sqrt(max(disc, 0.0)))/(k*n)
        b = 1.0 - k*a
    return np.concatenate((np.full(k, a), [b]))


class MockGenerator:
    """Mock data vectors of a covariance's rows.

    Parameters
    ----------
    result : dict
        `Covariance.compute`'s result (its `field_spectra`, `b_spectra`, `noise`, `operators`, `ell`, `nlens`,
        `rows`, `signal`, `gaussian`, `ssc_shell`, `ssc_weight`, and the settings' `area_sr`).
    space : str, optional
        The space the result was computed in; by default as the result's settings say ("real" where they do not).
    l_split : int, default: 300
        The highest multipole whose spectra are drawn as measured spectra; 0 makes the mocks Gaussian draws.

    Attributes
    ----------
    mean : np.array, shape: `(ndata,)`
        The mocks' expectation, the covariance's mean signal (`signal`).
    fsky : float
        The footprint's fraction of the sky.
    low_covariance : np.array, shape: `(ndata, ndata)`
        The closed-form covariance of the multipoles drawn as measured spectra.
    remainder_clipped : float
        The negative eigenvalues of the Gaussian remainder set to zero, as a fraction of the sum of its eigenvalues'
        magnitudes.

    Methods
    -------
    draw : Mock vectors, with or without the super-sample mode.
    """

    def __init__(self, result: dict, space: str = None, l_split: int = 300) -> None:
        made_in = result["settings"].get("space")
        if space is not None and made_in is not None and space != made_in:
            raise ValueError(f"MockGenerator: the result was computed in {made_in} space, not {space}")
        self.space = space = space or made_in or "real"
        self.rows = np.asarray(result["rows"])
        ell = np.asarray(result["ell"], dtype=float)
        low = ell <= l_split
        self.ell = ell[low]
        self.operators = np.asarray(result["operators"])[:, :, low]
        self.nlens = int(result["nlens"])
        self.fsky = float(result["settings"]["area_sr"])/(4.0*math.pi)
        self.shell, self.weight = result["ssc_shell"], result["ssc_weight"]
        self.mean = np.asarray(result["signal"], dtype=float).ravel()
        spectra_ell = np.asarray(result.get("spectra_ell", ell), dtype=float)
        if not np.array_equal(spectra_ell[spectra_ell <= l_split], self.ell):
            raise ValueError("MockGenerator needs the spectra at every multipole up to l_split (a covariance made "
                             "with gaussian_nodes needs exact_lmax >= l_split)")
        S = np.asarray(result["field_spectra"])[spectra_ell <= l_split]
        noise = np.asarray(result["noise"])
        nfield = S.shape[1]
        nsource = nfield - self.nlens
        self.nfield, self.nsource = nfield, nsource
        p = nfield + nsource
        # The joint fields: the lenses and the sources' E modes (the given spectra), then the sources' B modes.
        joint = np.zeros((self.ell.size, p, p))
        joint[:, :nfield, :nfield] = S
        B = result.get("b_spectra")
        if B is not None and space == "real":
            joint[:, nfield:, nfield:] = np.asarray(B)[spectra_ell <= l_split][:, self.nlens:, self.nlens:]
        self.noise = np.concatenate((noise, noise[self.nlens:]))
        joint[:, range(p), range(p)] += self.noise[None, :]
        self.nu = self.fsky*(2.0*self.ell + 1.0)
        self.weights = [mode_weights(v) for v in self.nu]
        q = np.where(self.nu >= p, 1.0/self.nu, [float((w**2).sum()) for w in self.weights])
        self.chol = np.linalg.cholesky(joint) if self.ell.size else np.zeros((0, p, p))
        self.low_mean = self._measure(joint - np.diag(self.noise)[None, :, :])
        # The Gaussian remainder: the Gaussian part minus the low multipoles' covariance.
        self.low_covariance = self._low_covariance(joint, q)
        remainder = np.asarray(result["gaussian"], dtype=float) - self.low_covariance
        remainder = 0.5*(remainder + remainder.T)
        values, vectors = np.linalg.eigh(remainder)
        self.remainder_clipped = float(np.clip(-values, 0.0, None).sum()/np.abs(values).sum())
        self.factor = vectors*np.sqrt(np.clip(values, 0.0, None))

    def _terms(self):
        """Each row's measured spectra as (coefficient, joint field a, joint field b), two terms per row."""
        nrow = len(self.rows)
        coef, a, b = np.zeros((nrow, 2)), np.zeros((nrow, 2), dtype=int), np.zeros((nrow, 2), dtype=int)
        for r, (probe, i, j) in enumerate(self.rows):
            coef[r, 0], a[r, 0], b[r, 0] = 1.0, i, j
            a[r, 1], b[r, 1] = i, j
            if self.space == "real" and probe in (0, 1):
                coef[r, 1] = 1.0 if probe == 0 else -1.0
                a[r, 1], b[r, 1] = self.nfield + i - self.nlens, self.nfield + j - self.nlens
        return coef, a, b

    def _low_covariance(self, joint: np.array, q: np.array) -> np.array:
        """The covariance of the low multipoles' measured vector: sum_l O_r O_s q_l (T_ac T_bd + T_ad T_bc)."""
        coef, a, b = self._terms()
        nrow, nbin = len(self.rows), self.operators.shape[1]
        weight = np.zeros((self.ell.size, nrow, nrow))
        for t in range(2):
            for u in range(2):
                c = coef[:, t][:, None]*coef[:, u][None, :]
                if not np.any(c):
                    continue
                at, bt, au, bu = a[:, t], b[:, t], a[:, u], b[:, u]
                weight += c[None]*(joint[:, at[:, None], au[None, :]]*joint[:, bt[:, None], bu[None, :]]
                                   + joint[:, at[:, None], bu[None, :]]*joint[:, bt[:, None], au[None, :]])
        weight *= q[:, None, None]
        ops = self.operators[self.rows[:, 0]]  # (nrow, nbin, nell)
        cov = np.einsum("rbl,lrs,scl->rbsc", ops, weight, ops, optimize=True)
        return cov.reshape(nrow*nbin, nrow*nbin)

    def _measure(self, spectra: np.array) -> np.array:
        """The low multipoles' data vector of measured joint spectra [nell][njoint][njoint] (the noise bias removed)."""
        coef, a, b = self._terms()
        out = np.empty((len(self.rows), self.operators.shape[1]))
        for r in range(len(self.rows)):
            c = coef[r, 0]*spectra[:, a[r, 0], b[r, 0]] + coef[r, 1]*spectra[:, a[r, 1], b[r, 1]]
            out[r] = self.operators[self.rows[r, 0]] @ c
        return out.ravel()

    def _measured(self, rng) -> np.array:
        """One draw of the low multipoles' measured joint spectra [nell][njoint][njoint], the noise bias removed."""
        p = self.chol.shape[1]
        out = np.empty((self.ell.size, p, p))
        big = self.nu >= p
        for i in np.flatnonzero(~big):  # Explicit modes, weighted.
            w = self.weights[i]
            x = rng.standard_normal((w.size, p)) @ self.chol[i].T
            out[i] = (x.T*w) @ x
        lower = np.tril_indices(p, -1)
        index = np.flatnonzero(big)
        for chunk in np.array_split(index, max(1, index.size//2048)):
            if chunk.size == 0:
                continue
            # Bartlett: A lower triangular, A_kk^2 ~ chi^2(nu - k), A_jk ~ N(0, 1) below; W = L A A^T L^T / nu.
            A = np.zeros((chunk.size, p, p))
            A[:, range(p), range(p)] = np.sqrt(rng.chisquare(self.nu[chunk, None] - np.arange(p)[None, :]))
            A[:, lower[0], lower[1]] = rng.standard_normal((chunk.size, lower[0].size))
            M = self.chol[chunk] @ A
            out[chunk] = (M @ M.transpose(0, 2, 1))/self.nu[chunk, None, None]
        out -= np.diag(self.noise)[None, :, :]
        return out

    def draw(self, n: int, seed: int = 0, ssc: bool = True, remainder: bool = True) -> np.array:
        """`n` mock vectors (each row the measured vector, the noise bias removed; its expectation `mean`).

        Parameters
        ----------
        n : int
        seed : int, default: 0
        ssc : bool, default: True
            Add the super-sample mode (`ssc_shell @ g`), drawn from a generator of its own (seeded by (seed, 1)), so
            that the same seed gives the same mocks with and without it.
        remainder : bool, default: True
            Add the Gaussian remainder; without it, the mocks hold only the low multipoles' part (whose covariance is
            `low_covariance`).

        Returns
        -------
        np.array, shape: `(n, ndata)`
        """
        rng, long_modes = np.random.default_rng(seed), np.random.default_rng([seed, 1])
        out = np.empty((n, len(self.mean)))
        for m in range(n):
            out[m] = self.mean
            if remainder:
                out[m] += self.factor @ rng.standard_normal(self.factor.shape[1])
            if self.ell.size:
                out[m] += self._measure(self._measured(rng)) - self.low_mean
            if ssc:
                out[m] += self.shell @ (long_modes.standard_normal(self.weight.size)*np.sqrt(self.weight))
        return out
