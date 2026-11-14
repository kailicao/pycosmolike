"""The copy of one NumPy argument of a notebook covariance binding into an owning Armadillo container (a NumPy array
here): a rank check, a private Fortran-ordered copy with the container's element type, and a copy of its elements.

Translates cosmolike/covariances/notebook_bindings_cov.hpp (cocoa-cosmolike-core, 3ab49b0), namespace
cosmolike_interface: a header with no source file, its own module. Its one inline template, notebook_input_cov, takes
its template argument as a leading string with the C++ type (`notebook_input_cov("arma::Col<double>", ell, 1)`).
Armadillo's containers are NumPy arrays of the same shape: `arma::Col` 1D, `arma::Mat` 2D, `arma::Cube` 3D, all in
Fortran (column-major) order, Armadillo's own storage order; `double` is float64 and `int` int32. pybind11's
`input.attr("ndim")` is `input.ndim`, its buffer request the Python buffer protocol (`memoryview`), and `memptr()`
the array itself. spdlog's `critical` is `log.spdlog_critical`, and `std::exit(1)` is `raise SystemExit(1)`.

Header comment (header lines 11-12):

  Abort on invalid input like the data-vector layer: print through
  the shared logger, then end the process. No C++ exceptions.
"""

import math

import numpy as np

from pycosmolike.legacy import log

# using spdlog::critical; using std::exit (header lines 13-14): the calls below go through log and SystemExit.


# Armadillo's type traits on the template string (header lines 61, 71, 73): `typename Array::elem_type`, the element
# type between the angle brackets, as a NumPy dtype (pybind11::dtype::of), and arma::is_Cube / arma::is_Col.
def _elem_type(Array: str) -> np.dtype:
    """The NumPy dtype of the container's element type: float64 for `double`, int32 for `int`."""
    elem_type = Array[Array.index("<")+1:Array.rindex(">")]
    return np.dtype({"double": np.float64, "int": np.int32}[elem_type])


def _is_Cube(Array: str) -> bool:
    """arma::is_Cube<Array>::value."""
    return Array.startswith("arma::Cube<")


def _is_Col(Array: str) -> bool:
    """arma::is_Col<Array>::value."""
    return Array.startswith("arma::Col<")


# ---------------------------------------------------------------------------
# Copy one NumPy argument into an owning Armadillo container.
#
# Every notebook binding passes its array arguments through this function
# before it calls an Armadillo *_cpp wrapper. Array selects the container:
# rank 1 gives arma::Col, rank 2 arma::Mat and rank 3 arma::Cube. This is
# conversion only: notebook calculations never see Python buffer details.
#
# 1. rank is the number of axes (NumPy ndim) that the wrapper expects;
#    another rank raises ValueError. The argument must be a NumPy array:
#    a Python list has neither ndim nor astype.
# 2. astype(dtype, order="F", copy=True) makes a new, private NumPy array
#    with the container's element type: float64 for double, int32 for int.
#    NumPy's default unsafe casting applies, so an integer argument given
#    as 2.7 silently becomes 2: pass catalog and probe IDs as integers.
#    Fortran order stores the first index fastest, exactly as Armadillo
#    does: matrix entry (i,j) sits at offset i + n_rows*j and cube entry
#    (i,j,k) at i + n_rows*j + n_rows*n_cols*k. copy=True always copies,
#    so the caller's array is never written or aliased, whether it is
#    C-order, Fortran-order, a sliced (strided) view or read-only.
# 3. reinterpret_borrow views that same Python object as a pybind11
#    buffer, without copying. request() then returns its description
#    (data pointer, shape, element count) through the Python buffer
#    protocol. The copy is contiguous, so its elements are adjacent in
#    storage order; owned keeps it alive until this function returns.
# 4. std::copy_n copies those elements into an owning Armadillo object.
#
# CARMA's own input caster is deliberately not used. It can rearrange
# user arrays or keep a pointer into a temporary. Armadillo also stores
# small objects inside the object itself: up to 16 elements for a matrix
# and 64 for a cube. The caster applies the matrix limit to cubes too, so
# a cube of 17 to 64 elements would get inconsistent memory ownership.
# A plain copy into an owning container avoids both problems; the extra
# copy is an accepted notebook cost.
# (header lines 17-51)
# ---------------------------------------------------------------------------
def notebook_input_cov(Array: str, input: object, rank: int) -> np.ndarray:
    """Copy one NumPy argument into a new array of the container's element type, shape, and Fortran order, after
    checking its rank; the caller's array is never written or aliased.

    Translates: cosmolike/covariances/notebook_bindings_cov.hpp#cosmolike_interface::notebook_input_cov (3ab49b0)

    Parameters:
        Array: the template argument, the C++ container type ("arma::Col<double>", "arma::Col<int>",
            "arma::Mat<double>", "arma::Mat<int>", "arma::Cube<double>").
        input: the binding's argument, a NumPy array (anything without ndim fails with AttributeError, as
            pybind11's attribute lookup does).
        rank: the number of axes the wrapper expects: 1 (Col), 2 (Mat), or 3 (Cube).
    Returns: the owning copy, a Fortran-ordered float64 or int32 array of the input's shape.
    """
    # The rank check ends the process (header lines 55-59).
    # Suspected bug (see the page): the comment above says another rank "raises ValueError"; the code logs a
    # critical message and exits, which ends the Python process.
    if int(input.ndim) != rank:
        log.spdlog_critical("{}: covariance input has the wrong array rank",
                            "notebook_input_cov")
        raise SystemExit(1)

    # A private Fortran-ordered copy with the container's element type, viewed through the buffer protocol
    # (header lines 60-64).
    owned = input.astype(_elem_type(Array), order="F", copy=True)
    buffer = memoryview(owned)

    # Keep the physical axes unchanged. Storage order alone changes: a
    # matrix entry (i,j) or cube entry (i,j,k) retains its original meaning.
    # if constexpr chooses the set_size call at compile time: each template
    # instantiation keeps only the branch valid for its container type.
    # (header lines 66-77; set_size leaves the elements uninitialized, as np.empty)
    if _is_Cube(Array):
        output = np.empty((buffer.shape[0], buffer.shape[1], buffer.shape[2]), dtype=_elem_type(Array), order="F")
    elif _is_Col(Array):
        output = np.empty(buffer.shape[0], dtype=_elem_type(Array), order="F")
    else:
        output = np.empty((buffer.shape[0], buffer.shape[1]), dtype=_elem_type(Array), order="F")

    # std::copy_n of buffer.size elements, in storage (Fortran) order, from buffer.ptr into output.memptr()
    # (header lines 78-80): both sides are flat views of their column-major storage.
    size = math.prod(buffer.shape)
    output.reshape(-1, order="F")[:size] = np.asarray(buffer).reshape(-1, order="F")[:size]
    return output
