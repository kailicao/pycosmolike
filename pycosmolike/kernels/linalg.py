"""The inverse covariance's masks and fill.

From the translation's Numba kernels (the `legacy` branch's pycosmolike/legacy/cosmolike/, the module named above each),
in their operations: array-in, array-out functions with no state, the twins each kernel inlines included. The
translation's modules in `_cosmolike/` import them from here; the `legacy` branch keeps its own copies beside their
plain loops, the reference.

"""

from pycosmolike.kernels import _accel as accel


# From pycosmolike/legacy/cosmolike/generic_interface.py
@accel.njit
def _set_inv_cov_masks_nb(ndata, mask, index_sqzd, cov, inv_cov, cov_sqzd, inv_cov_sqzd):
    """Numba kernel of IP_set_inv_cov's last two loops: the mask applied again to the inverse (mirrored), then the
    squeezed copies of the covariance and the inverse, in the plain loops' order and operations.

    Parameters: ndata; mask [ndata] (int); index_sqzd [ndata] (int); cov, inv_cov [ndata][ndata] (inv_cov
        written); cov_sqzd, inv_cov_sqzd [ndata_sqzd][ndata_sqzd], written.
    Returns: True, or False when a kept entry has a negative squeezed index (the plain loop's fatal error).
    """
    for i in range(ndata):
        inv_cov[i, i] *= mask[i]*mask[i]
        for j in range(i):
            inv_cov[i, j] *= mask[i]*mask[j]
            inv_cov[j, i] = inv_cov[i, j]
    for i in range(ndata):
        for j in range(ndata):
            if mask[i] > 0.99 and mask[j] > 0.99:
                if index_sqzd[i] < 0 or index_sqzd[j] < 0:
                    return False
                cov_sqzd[index_sqzd[i], index_sqzd[j]] = cov[i, j]
                inv_cov_sqzd[index_sqzd[i], index_sqzd[j]] = inv_cov[i, j]
    return True


# From pycosmolike/legacy/cosmolike/generic_interface.py
@accel.njit
def _set_inv_cov_fill_nb(table, ncols, mask, Ndata, cov):
    """Numba kernel of IP_set_inv_cov's loops over the file's rows (3, 4, or 10 columns), in their order and
    operations: the entry (j, k), masked by get_mask(j) and get_mask(k) off the diagonal, mirrored to (k, j).

    Parameters: table [nrows][ncols], the file; ncols; mask [ndata] (int); Ndata, like.Ndata, get_mask's bound;
        cov [ndata][ndata], written.
    Returns: True, or False before writing anything when an index is out of the range the plain loop accepts (the
        caller then runs the plain loop, which reports it).
    """
    n = cov.shape[0]
    for i in range(table.shape[0]):
        j = int(table[i, 0])
        k = int(table[i, 1])
        if j < 0 or k < 0 or j >= n or k >= n or j > Ndata or k > Ndata:
            return False
    for i in range(table.shape[0]):
        j = int(table[i, 0])
        k = int(table[i, 1])
        if ncols == 3:
            cov[j, k] = table[i, 2]
        elif ncols == 4:
            cov[j, k] = table[i, 2] + table[i, 3]
        else:
            cov[j, k] = table[i, 8] + table[i, 9]
        if j != k:
            cov[j, k] *= mask[j]
            cov[j, k] *= mask[k]
            cov[k, j] = cov[j, k]
    return True
