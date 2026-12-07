"""The cosmology's interpolators (chi, a(chi), D and f, P(k, a)), the growth rate, the Limber nodes.

Copied from the legacy translation's Numba kernels (pycosmolike/legacy/cosmolike/, the module named above each), in
their operations: array-in, array-out functions with no state, the twins each kernel inlines included. The legacy
modules keep their own copies, the translation's reference.

"""

import math

from pycosmolike.kernels import _accel as accel


# From pycosmolike/legacy/cosmolike/cosmo3D.py
@accel.njit_inline
def _bisect_index_nb(x, n, q):
    """Twin of bisect_index for the Numba kernels (accel.py), in its operations: the same bracket."""
    ilo = 0
    ihi = n - 1
    while ihi > ilo + 1:
        ll = (ihi + ilo)//2
        if x[ll] > q:
            ihi = ll
        else:
            ilo = ll
    return ilo


# From pycosmolike/legacy/cosmolike/cosmo3D.py
@accel.njit_inline
def _a_chi_nb(io_chi, args):
    """Twin of a_chi for the Numba kernels (accel.py), in its operations: the same bracket, the same interpolation.

    Parameters: io_chi; args, the tuple of a_chi_args (cosmology.chi [2][chi_nz], chi_nz, coverH0, the
        cosmology.chi_bucket* index, and dc1, true under cosmolike_version "dc1"). Returns: a.
    """
    chi_tab, chi_nz, coverH0, bucket, bucket_min, bucket_inv_dx, nbucket, dc1 = args
    chi = io_chi*coverH0
    nz = chi_nz
    j = 0
    if dc1:
        j = _bisect_index_nb(chi_tab[1], nz, chi)
    elif chi >= chi_tab[1, 0] and chi < chi_tab[1, nz-1]:
        b = int((chi - bucket_min)*bucket_inv_dx)
        if b > nbucket - 1:
            b = nbucket - 1
        j = int(bucket[b])
        while j > 0 and chi_tab[1, j] > chi:
            j -= 1
        while j < nz-2 and chi_tab[1, j+1] <= chi:
            j += 1
    else:
        j = 0 if (chi < chi_tab[1, 0]) else nz-2
    dy = ((chi - chi_tab[1, j]) /
          (chi_tab[1, j+1] - chi_tab[1, j]))
    z = chi_tab[0, j] + dy*(chi_tab[0, j+1]-chi_tab[0, j])
    return 1.0/(1.0+z)


# From pycosmolike/legacy/cosmolike/cosmo3D.py
@accel.njit_inline
def _piecewise_index_nb(q, nseg, start, xmin, inv_dx, n_total):
    """Twin of piecewise_index for the Numba kernels (accel.py), in its operations: the same bracket.

    Parameters: as piecewise_index's, without len (not read). Returns: the bracket j.
    """
    s = 0
    while s < nseg - 1 and q >= xmin[s+1]:
        s += 1
    j = int(start[s]) + int((q - xmin[s]) * inv_dx[s])
    if j < 0:
        j = 0
    if j > n_total - 2:
        j = n_total - 2
    return j


# From pycosmolike/legacy/cosmolike/cosmo3D.py
@accel.njit_inline
def _chi_all_nb(a, args):
    """Twin of chi_all for the Numba kernels (accel.py), in its operations.

    Parameters: a; args, the tuple of chi_args (the distance table cosmology.chi [2][chi_nz], the cosmology.chi_z_*
        grid metadata, chi_nz, coverH0, and dc1, true under cosmolike_version "dc1"). Returns: (chi, dchida), as
        chi_all's fields.
    """
    chi_tab, nseg, seg_start, seg_xmin, seg_inv_dx, chi_nz, coverH0, dc1 = args
    z = 1.0/a - 1.0
    if dc1:
        j = _bisect_index_nb(chi_tab[0], chi_nz, z)
    else:
        j = _piecewise_index_nb(z, nseg, seg_start, seg_xmin, seg_inv_dx, chi_nz)
    jc = chi_nz - 3 if (j > chi_nz - 3) else j
    zjm1 = chi_tab[0, jc-1] if (jc > 0) else 0.0
    zj = chi_tab[0, jc]
    zj1 = chi_tab[0, jc+1]
    zj2 = chi_tab[0, jc+2]
    cjm1 = chi_tab[1, jc-1] if (jc > 0) else 0.0
    cj = chi_tab[1, jc]
    cj1 = chi_tab[1, jc+1]
    cj2 = chi_tab[1, jc+2]
    dy = (z - zj) / (zj1 - zj)
    chi_interp = cj + dy * (cj1 - cj)
    up = (cj2 - cj) / (zj2 - zj)
    down = ((cj1 - cjm1) / (zj1 - zjm1)
            if (jc > 0) else
            (cj1 - cj) / (zj1 - zj))
    dchidz = down + dy * (up - down)
    return chi_interp / coverH0, dchidz / coverH0 / (a * a)


# From pycosmolike/legacy/cosmolike/cosmo3D.py
@accel.njit_inline
def _hoverh0_nb(a, args):
    """Twin of hoverh0 (1/dchi_dz(a), dchi_dz(a) = a^2 dchi_da(a)) for the Numba kernels, in its operations.

    Parameters: as _chi_all_nb's. Returns: H(a)/H0.
    """
    dchida = _chi_all_nb(a, args)[1]
    return 1.0/((a*a)*dchida)


# From pycosmolike/legacy/cosmolike/cosmo3D.py
@accel.njit_inline
def _norm_growfac_all_nb(a, normalize_z0, args):
    """Twin of norm_growfac_all for the Numba kernels (accel.py), in its operations.

    Parameters: a, normalize_z0: as norm_growfac_all's; args, the tuple of f_growth_args (cosmology.G [3][G_nz] and
        its grid metadata). Returns: (D, f), as the growths' fields.
    """
    G, nseg, seg_start, seg_xmin, seg_inv_dx, G_nz = args
    z = 0.0
    j = 0
    dy = ((z - G[0, j]) /
          (G[0, j+1] - G[0, j]))
    growfact1 = G[1, j] + dy * (G[1, j+1] - G[1, j])
    z = 1.0/a - 1.0
    j = _piecewise_index_nb(z, nseg, seg_start, seg_xmin, seg_inv_dx, G_nz)
    zj = G[0, j]
    zj1 = G[0, j+1]
    Gj = G[1, j]
    Gj1 = G[1, j+1]
    fj = G[2, j]
    fj1 = G[2, j+1]
    dy = (z - zj) / (zj1 - zj)
    Gz = Gj + dy * (Gj1 - Gj)
    f = fj + dy * (fj1 - fj)
    D = (Gz*a)/growfact1 if normalize_z0 else (Gz*a)
    return D, f


# From pycosmolike/legacy/cosmolike/generic_interface.py
@accel.njit
def _set_growth_rate_nb(G_nz, stencil_width, zgrid, ggrid, f):
    """Numba kernel of set_growth's loop that fills the growth rate f = 1 - (1 + z) dG/dz / G at each node from the
    five-point Lagrange derivative of G, in the plain loop's operations and order.

    Parameters: G_nz, stencil_width; zgrid, ggrid [G_nz]: rows 0 and 1 of cosmology.G; f [G_nz]: row 2, written.
    Returns: nothing.
    """
    for i in range(G_nz):
        first = i - 2
        if first < 0:
            first = 0
        if first > G_nz - stencil_width:
            first = G_nz - stencil_width
        zi = zgrid[i]
        dGdz = 0.0
        for node in range(first, first+stencil_width):
            weight = 0.0
            for skip in range(first, first+stencil_width):
                if skip == node:
                    continue
                term = 1.0/(zgrid[node] - zgrid[skip])
                for other in range(first, first+stencil_width):
                    if other == node:
                        continue
                    if other == skip:
                        continue
                    term *= (zi - zgrid[other])/(zgrid[node] - zgrid[other])
                weight += term
            dGdz += weight*ggrid[node]
        f[i] = 1.0 - (1.0 + zi)*dGdz/ggrid[i]


# From pycosmolike/legacy/cosmolike/cosmo3D.py
@accel.njit_inline
def _p_read_nb(k, j, dy, args):
    """One element of _p_at_a_nb's loop (the bilinear read of ln P at wavenumber k in the z cell j, dy), for the Numba
    kernels, in its operations. Parameters: k; j, dy: from _p_zcell_nb; args, the tuple of p_at_a_args. Returns:
    P(k, a) in (c/H0)^3 units."""
    table, nk, nz, log10k_min, inv_dx, coverH0, nseg, seg_start, seg_xmin, seg_inv_dx = args
    log10k = math.log10(k / coverH0)
    i = int((log10k - log10k_min) * inv_dx)
    if i < 0:
        i = 0
    if i > nk - 2:
        i = nk - 2
    xi = table[i, nz]
    xi1 = table[i+1, nz]
    dx = (log10k - xi) / (xi1 - xi)
    out_lnP = ((1-dx)*(1-dy) * table[i, j]
               + (1-dx)*dy * table[i, j+1]
               + dx*(1-dy) * table[i+1, j]
               + dx*dy * table[i+1, j+1])
    return math.exp(out_lnP) / (coverH0 * coverH0 * coverH0)


# From pycosmolike/legacy/cosmolike/cosmo3D.py
@accel.njit_inline
def _p_zcell_nb(a, args):
    """The z half of p_lin_at_a's and p_nonlin_at_a's read (the z cell j and its fraction dy at scale factor a), for
    the Numba kernels (accel.py), in their operations. Parameters: a; args, the tuple of p_at_a_args. Returns:
    (j, dy)."""
    table, nk, nz, log10k_min, inv_dx, coverH0, nseg, seg_start, seg_xmin, seg_inv_dx = args
    z = 1.0 / a - 1.0
    j = _piecewise_index_nb(z, nseg, seg_start, seg_xmin, seg_inv_dx, nz)
    zj = table[nk, j]
    zj1 = table[nk, j+1]
    dy = (z - zj) / (zj1 - zj)
    return j, dy


# From pycosmolike/legacy/cosmolike/cosmo3D.py
@accel.njit_inline
def _p_lin_nb(k, a, args):
    """Twin of p_lin for the Numba kernels (accel.py), in its operations.

    Parameters: k, a; args, the tuple of p_lin_args (cosmology.lnPL and its grid metadata, coverH0).
    Returns: P_lin(k, a) in (c/H0)^3 units.
    """
    lnPL, nk, nz, log10k_min, log10k_inv_dx, nseg, seg_start, seg_xmin, seg_inv_dx, coverH0 = args
    log10k = math.log10(k / coverH0)
    z = 1.0 / a - 1.0
    i = int((log10k - log10k_min) * log10k_inv_dx)
    if i < 0:
        i = 0
    if i > nk - 2:
        i = nk - 2
    j = _piecewise_index_nb(z, nseg, seg_start, seg_xmin, seg_inv_dx, nz)
    xi = lnPL[i, nz]
    xi1 = lnPL[i+1, nz]
    zj = lnPL[nk, j]
    zj1 = lnPL[nk, j+1]
    dx = (log10k - xi) / (xi1 - xi)
    dy = (z - zj) / (zj1 - zj)
    out_lnP = ((1-dx)*(1-dy) * lnPL[i, j]
               + (1-dx)*dy * lnPL[i, j+1]
               + dx*(1-dy) * lnPL[i+1, j]
               + dx*dy * lnPL[i+1, j+1])
    return math.exp(out_lnP) / (coverH0 * coverH0 * coverH0)


# From pycosmolike/legacy/cosmolike/cosmo3D.py
@accel.njit_inline
def _f_growth_nb(z, args):
    """Twin of f_growth for the Numba kernels (accel.py), in its operations.

    Parameters: z; args, the tuple of f_growth_args (cosmology.G [3][G_nz], the cosmology.G_z_* grid metadata,
        G_nz). Returns: f(z).
    """
    G, nseg, seg_start, seg_xmin, seg_inv_dx, G_nz = args
    j = _piecewise_index_nb(z, nseg, seg_start, seg_xmin, seg_inv_dx, G_nz)
    zj = G[0, j]
    zj1 = G[0, j+1]
    fj = G[2, j]
    fj1 = G[2, j+1]
    dy = (z - zj) / (zj1 - zj)
    return fj + dy * (fj1 - fj)


# Written for Cosmology.nodes (not in the legacy translation).
@accel.njit
def _nodes_nb(lower, upper, n, x, w, chi_args, G_args, out):
    """The cosmology at the nodes of an n-point Gauss-Legendre rule on each panel [lower[q], upper[q]], panel after
    panel, into out[CN_NPARAMS][npanels*n]: a, the weight, chi(a), D(a), H(a)/H0, and dchi/da (in the columns of
    `cosmo2D.cosmo_nodes`), in the operations of the plain loop (`gsl_integration_glfixed_point`, `chi_all`,
    `growfac`, `hoverh0v2`).

    Parameters: lower, upper [npanels]: the panels; n; x, w: the rule's non-negative half (the GSL table's x, w);
        chi_args, G_args: the twins' arguments (`Cosmology.chi_args`, `f_growth_args`); out, written.
    """
    m = (n + 1)//2
    half = n//2
    for q in range(lower.size):
        A = 0.5*(upper[q] - lower[q])
        B = 0.5*(upper[q] + lower[q])
        for i in range(n):
            if i < half:
                k = m - 1 - i
                node = -x[k]
            else:
                k = i - half
                node = x[k]
            p = q*n + i
            a = B + A*node
            out[0, p] = a
            out[1, p] = A*w[k]
            chi, dchida = _chi_all_nb(a, chi_args)
            out[2, p] = chi
            out[3, p] = _norm_growfac_all_nb(a, True, G_args)[0]
            out[4, p] = 1.0/((a*a)*dchida)
            out[5, p] = dchida
