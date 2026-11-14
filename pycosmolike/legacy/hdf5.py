"""HDF5's C library as CosmoLike calls it: open a file read-only, open a dataset and an attribute, read them, and close
them.

Stands for HDF5's C interface by its C names (README, Conventions: Outside libraries), through h5py, imported only
when a file is opened, so that the package imports without it. An identifier (hid_t) is a positive int that names
an open object here; a failed open returns H5I_INVALID_HID (-1), and a failed read or close a negative herr_t. A read
into a scalar returns (status, value); a read into an array fills it in place and returns the status. The memory
types are NumPy dtypes (H5T_NATIVE_FLOAT is float32, H5T_NATIVE_INT32 int32, ...), and the values are converted to
them as HDF5 converts them.

Not reproduced: HDF5's error stack, which the C library prints to stderr on a failed call ("HDF5-DIAG: Error
detected in HDF5 ..."); here a failed call prints nothing. Selections other than H5S_ALL, and property lists other
than H5P_DEFAULT, are not supported.
"""

import numpy as np


H5I_INVALID_HID = -1
H5P_DEFAULT = 0
H5S_ALL = 0
H5F_ACC_RDONLY = 0x0000
H5F_ACC_RDWR = 0x0001

H5T_NATIVE_CHAR = np.dtype(np.int8)
H5T_NATIVE_INT = np.dtype(np.int32)
H5T_NATIVE_INT32 = np.dtype(np.int32)
H5T_NATIVE_INT64 = np.dtype(np.int64)
H5T_NATIVE_LONG = np.dtype(np.int64)
H5T_NATIVE_FLOAT = np.dtype(np.float32)
H5T_NATIVE_DOUBLE = np.dtype(np.float64)

# The open objects, by identifier: an h5py File or Dataset, or (object, attribute name) for an attribute.
_H5_objects: dict[int, object] = {}
_H5_next_id = [1]


def _H5_register(obj: object) -> int:
    """A new identifier for an open object."""
    hid = _H5_next_id[0]
    _H5_next_id[0] += 1
    _H5_objects[hid] = obj
    return hid


def _H5_close(hid: int, kind: str) -> int:
    """Close the object hid of the kind given ("file", "dataset", "attribute"): 0, or -1 if hid is not one open."""
    obj = _H5_objects.get(hid)
    if obj is None: return -1
    if kind == "attribute" and not isinstance(obj, tuple): return -1
    if kind != "attribute" and isinstance(obj, tuple): return -1
    if kind == "file":
        import h5py
        if not isinstance(obj, h5py.File): return -1
        del _H5_objects[hid]
        obj.close()
        return 0
    del _H5_objects[hid]
    return 0


def H5Fopen(name: str, flags: int, fapl_id: int) -> int:
    """Open the HDF5 file name: read-only for H5F_ACC_RDONLY, read-write for H5F_ACC_RDWR.

    fapl_id: the file access property list (H5P_DEFAULT). Returns the file's identifier, or H5I_INVALID_HID if the
    file cannot be opened.
    """
    import h5py
    try:
        f = h5py.File(name, "r+" if flags & H5F_ACC_RDWR else "r")
    except (OSError, ValueError):
        return H5I_INVALID_HID
    return _H5_register(f)


def H5Fclose(file_id: int) -> int:
    """Close a file. Returns 0, or a negative value if file_id is not an open file."""
    return _H5_close(file_id, "file")


def H5Dopen2(loc_id: int, name: str, dapl_id: int) -> int:
    """Open the dataset name (a path) in the file or group loc_id.

    dapl_id: the dataset access property list (H5P_DEFAULT). Returns the dataset's identifier, or H5I_INVALID_HID if
    there is no such dataset.
    """
    import h5py
    loc = _H5_objects.get(loc_id)
    if loc is None or isinstance(loc, tuple): return H5I_INVALID_HID
    try:
        dset = loc[name]
    except (KeyError, ValueError, TypeError):
        return H5I_INVALID_HID
    if not isinstance(dset, h5py.Dataset): return H5I_INVALID_HID
    return _H5_register(dset)


def H5Dclose(dset_id: int) -> int:
    """Close a dataset. Returns 0, or a negative value if dset_id is not an open dataset."""
    return _H5_close(dset_id, "dataset")


def H5Dread(dset_id: int, mem_type_id: np.dtype, mem_space_id: int, file_space_id: int, dxpl_id: int,
            buf: np.ndarray) -> int:
    """Read the whole dataset (H5S_ALL for both spaces) into buf, in place, its values converted to mem_type_id, in
    the dataset's row-major order.

    buf: a NumPy array of mem_type_id. Returns 0, or -1 if dset_id is not an open dataset or the read fails. Where
    the dataset holds more elements than buf, the C writes past the buffer's end (undefined); here only buf.size
    elements are written, the first ones.
    """
    dset = _H5_objects.get(dset_id)
    if dset is None or isinstance(dset, tuple) or not hasattr(dset, "shape"): return -1
    try:
        data = np.asarray(dset[()]).astype(mem_type_id).reshape(-1)
    except (OSError, ValueError, TypeError):
        return -1
    m = min(buf.size, data.size)
    buf.flat[:m] = data[:m]
    return 0


def H5Aopen(obj_id: int, attr_name: str, aapl_id: int) -> int:
    """Open the attribute attr_name of the object obj_id (a file, group, or dataset).

    aapl_id: the attribute access property list (H5P_DEFAULT). Returns the attribute's identifier, or
    H5I_INVALID_HID if there is no such attribute.
    """
    obj = _H5_objects.get(obj_id)
    if obj is None or isinstance(obj, tuple): return H5I_INVALID_HID
    if attr_name not in obj.attrs: return H5I_INVALID_HID
    return _H5_register((obj, attr_name))


def H5Aclose(attr_id: int) -> int:
    """Close an attribute. Returns 0, or a negative value if attr_id is not an open attribute."""
    return _H5_close(attr_id, "attribute")


def H5Aread(attr_id: int, mem_type_id: np.dtype, buf: object) -> int | tuple[int, object]:
    """Read an attribute, its values converted to mem_type_id.

    buf: a NumPy array, filled in place (the first elements, as H5Dread), or a scalar (the C's pointer to one
    variable, its value unused). Returns the status for an array, (status, value) for a scalar: status 0, or -1 if
    attr_id is not an open attribute (the scalar then returned unchanged); the value is a Python int or float.
    """
    entry = _H5_objects.get(attr_id)
    if not isinstance(entry, tuple):
        return -1 if isinstance(buf, np.ndarray) else (-1, buf)
    obj, attr_name = entry
    data = np.asarray(obj.attrs[attr_name]).astype(mem_type_id).reshape(-1)
    if isinstance(buf, np.ndarray):
        m = min(buf.size, data.size)
        buf.flat[:m] = data[:m]
        return 0
    return 0, data[0].item()
