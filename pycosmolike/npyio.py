"""Binary copies of the input tables: the NPY path (not in CosmoLike; new machinery, Nov 18, 2026).

A process chooses how its tables are read: `PYCOSMOLIKE_IO=text` (the default) parses CosmoLike's text tables as the
C++ does; `PYCOSMOLIKE_IO=npy` reads binary copies of them instead, so that a setup does not parse text (DC1's
real-space covariance, a 159 MB text file read at every setup, takes about 5 s to parse and 0.05 s to load). The
variable is read when this module is first imported, as `settings` reads `PYCOSMOLIKE_VERSION`; set_io_mode()
changes it in Python. The mode is read only by plain Python (read_table, at the end of this module), never inside a
Numba kernel.

Inputs: Every table of the interface (the redshift distributions, the mask, the data vector, the covariance, and the
other files the bindings take) goes through read_table, which on the NPY path calls cached_table()
with the file and its own parsing. When a binary copy exists in the tables folder (`PYCOSMOLIKE_TABLES`, default
``~/.cache/pycosmolike/tables``, outside the repository), the table is loaded from it (an NPY file holding exactly
the array read_table returns); when it does not, the text is parsed as on the text path and the copy written. A copy
is named by the reader, its table version (raised when the parsing changes), and the SHA-256 of the text; the hash of
a file is found through an index of (path, size, mtime) in the same folder (`index.json`), so that a setup hashes a
table only when the file is new or has changed. A file that cannot be opened, or a text the parsing rejects, gives
the text path's error, and no copy. The `check` mode (scripts/tables_to_npy.py --check) parses the text and
compares it with the copy bit for bit.

Inverses: On the NPY path, IP_set_inv_cov keeps the inverse of the masked covariance it computes (after its
eigenvalue and residual checks pass) in the same folder, and a later setup with the same masked covariance loads it
instead of checking and inverting again (inverse_path(), load_inverse(), save_inverse()). A copy is keyed on the
matrix's bytes, the reader's version, and the linear algebra that computed it (algebra_signature(): NumPy, its BLAS
and LAPACK, their thread settings, and the processor), since the solve's last bits depend on them (with MKL, one
thread and two differ by up to 2.3e-10 in the entries of DC1's inverse correlation matrix). The copy holds the
inverse's own SHA-256, so that a copy that is cut short, unreadable, or changed is computed again and rewritten.

Outputs: The interface writes no files; the drivers in tests/ save their vectors and matrices as NPY or NPZ already
(driver.py, fourier_dv.py, fourier_project.py, cov_run.py), so there is no output to convert.

Functions
---------
io_mode_from_env : The I/O mode from `PYCOSMOLIKE_IO`.
set_io_mode : Set the I/O mode.
active : Whether a table reader should go through cached_table() (the NPY path or the check, outside a parse).
tables_dir : The binary tables' folder.
file_hash : A file's SHA-256, through the (path, size, mtime) index.
copy_path : The binary copy of a text table (its name from the reader, the version, and the text's hash).
cached_table : Load a table from its binary copy, or parse the text and write the copy.
algebra_signature : What a computed inverse's bits depend on, beside the matrix.
inverse_path : The copy of a matrix's inverse (its name from the reader, the version, the matrix, and the algebra).
load_inverse : A matrix's inverse from its copy, or None.
save_inverse : Write a matrix's inverse to its copy.

Constants
---------
IO_ENV, TABLES_ENV : The environment variables: the mode and the tables' folder.
IO_MODES : The modes, `text` and `npy` (and `check`, set by scripts/tables_to_npy.py).
DEFAULT_TABLES : The folder used when `PYCOSMOLIKE_TABLES` is not set.
INDEX_NAME : The index of the tables' hashes, in the tables' folder.
"""

import hashlib
import json
import os
import platform
import math
import re
import warnings
import zipfile
from errno import ERANGE
from pathlib import Path
from typing import Callable

import numpy as np

from pycosmolike.kernels.tables import _read_table_fields_nb
from pycosmolike.numerics import log

IO_ENV = "PYCOSMOLIKE_IO"
TABLES_ENV = "PYCOSMOLIKE_TABLES"
IO_MODES = ("text", "npy")
DEFAULT_TABLES = Path("~/.cache/pycosmolike/tables")
INDEX_NAME = "index.json"
THREAD_ENVS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_CBWR", "MKL_ENABLE_INSTRUCTIONS",
               "MKL_THREADING_LAYER")  # The settings a BLAS reads at startup that can change a solve's bits.

checked = []   # (reader, file, copy, result) of each table checked in the `check` mode
used = []      # (reader, file, copy, "loaded" or "written") of each binary copy used on the NPY path
                # (for an inverse: reader, "", copy, "loaded", "written", or "rejected")
_parsing = 0   # > 0 while cached_table() runs a parse: the reader then takes its text path


def io_mode_from_env() -> str:
    """The I/O mode from the environment variable `PYCOSMOLIKE_IO` (`text` when unset or empty).

    Returns
    -------
    str
        `text` or `npy`.

    """
    value = os.environ.get(IO_ENV, "text").strip().lower() or "text"
    if value not in IO_MODES:
        raise ValueError(f"pycosmolike: {IO_ENV}={value!r}: expected one of {', '.join(IO_MODES)}")
    return value


mode: str = io_mode_from_env()


def set_io_mode(io_mode: str) -> None:
    """Set the I/O mode: `text`, `npy`, or `check` (parse the text and compare it with the copy; the converter's)."""
    global mode
    if io_mode not in IO_MODES + ("check",):
        raise ValueError(f"unknown I/O mode {io_mode!r}")
    mode = io_mode


def active() -> bool:
    """Whether a table reader goes through cached_table(): the NPY path or the check, and not inside its parse."""
    return mode != "text" and _parsing == 0


def tables_dir() -> Path:
    """The binary tables' folder: `PYCOSMOLIKE_TABLES`, else DEFAULT_TABLES."""
    return Path(os.environ.get(TABLES_ENV) or DEFAULT_TABLES).expanduser()


def _read_index(folder: Path) -> dict:
    """The (path, size, mtime) index of the tables' hashes; empty if missing or unreadable."""
    try:
        return json.loads((folder / INDEX_NAME).read_text())
    except (OSError, ValueError):
        return {}


def file_hash(path: str, index: dict | None = None) -> tuple[str, bool]:
    """A file's SHA-256, taken from the index when its size and mtime are unchanged, else computed.

    Parameters
    ----------
    path : str
        The file (a link is followed: the index is keyed on the file it points to).
    index : dict or None
        The index ({absolute path: [size, mtime_ns, sha256]}), updated in place when the hash is computed.

    Returns
    -------
    sha : str
        The hex digest.
    computed : bool
        Whether the file was read (the index had no valid entry).

    """
    full = str(Path(path).resolve())
    st = os.stat(full)
    entry = None if index is None else index.get(full)
    if entry is not None and entry[0] == st.st_size and entry[1] == st.st_mtime_ns:
        return entry[2], False
    with open(full, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if index is not None:
        index[full] = [st.st_size, st.st_mtime_ns, sha]
    return sha, True


def _write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    """Write a file through a temporary name in its folder, then rename it (safe when processes share the folder)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp{path.suffix}")
    write(tmp)
    os.replace(tmp, path)


def copy_path(reader: str, version: int, path: str) -> Path:
    """The binary copy of a text table: `<reader>-v<version>-<24 hex digits of the key>.npy` in the tables' folder.

    The key is the SHA-256 of the reader's name and version and of the text's own SHA-256. The index is brought up
    to date (and saved) when the file had to be hashed.

    Parameters
    ----------
    reader : str
        The reader's name.
    version : int
        The reader's table version.
    path : str
        The text file.

    Returns
    -------
    Path
        The copy's path (which may not exist).

    """
    folder = tables_dir()
    folder.mkdir(parents=True, exist_ok=True)
    index = _read_index(folder)
    sha, computed = file_hash(path, index)
    if computed:
        _write_atomic(folder / INDEX_NAME, lambda p: p.write_text(json.dumps(index, indent=0)))
    key = hashlib.sha256(f"{reader}:{version}:{sha}".encode()).hexdigest()[:24]
    return folder / f"{reader}-v{version}-{key}.npy"


def _parse(parse: Callable[[str], np.ndarray], path: str) -> np.ndarray:
    """The text path's parsing, with the reader told to take it (not cached_table() again)."""
    global _parsing
    _parsing += 1
    try:
        return parse(path)
    finally:
        _parsing -= 1


def cached_table(reader: str, version: int, path: str, parse: Callable[[str], np.ndarray]) -> np.ndarray:
    """A text table from its binary copy, or parsed from the text with the copy written (the NPY path).

    Parameters
    ----------
    reader : str
        The reader's name (the copy's name starts with it).
    version : int
        The reader's table version, raised when its parsing changes.
    path : str
        The text file.
    parse : callable
        The parsing, as on the text path: parse(path) returns the table (or raises as the text path does).

    Returns
    -------
    np.ndarray
        The table, equal bit for bit to parse(path)'s.

    """
    # A file that is not there, or cannot be read, gets the text path's error (no copy).
    if not os.path.isfile(path) or not os.access(path, os.R_OK):
        return _parse(parse, path)
    copy = copy_path(reader, version, path)

    # The check (scripts/tables_to_npy.py --check): the text parsed, compared with the copy bit for bit.
    if mode == "check":
        table = _parse(parse, path)
        if not copy.exists():
            result = "missing"
        else:
            saved = np.load(copy)
            result = ("equal" if saved.dtype == table.dtype and saved.shape == table.shape
                      and saved.tobytes() == table.tobytes() else "differs")
        checked.append((reader, path, copy, result))
        return table

    # A binary copy: loaded whole (a writable array, as the parse gives).
    if copy.exists():
        try:
            table = np.load(copy)
        except (OSError, ValueError):  # a copy cut short or unreadable: parsed again and rewritten below
            table = None
        if table is not None:
            used.append((reader, path, copy, "loaded"))
            return table

    # No copy: the text parsed, then the copy written.
    table = _parse(parse, path)
    _write_atomic(copy, lambda p: np.save(p, table))
    used.append((reader, path, copy, "written"))
    return table


_algebra_signature: str | None = None  # computed once per process


def algebra_signature() -> str:
    """What a computed inverse's bits depend on, beside the matrix: the linear algebra and the machine.

    NumPy's version, the BLAS and LAPACK it was built with, the thread settings of the environment (THREAD_ENVS) and,
    when threadpoolctl is installed, the libraries' actual thread counts, then the processor (its architecture and,
    on Linux, its model). Computed once per process.

    Returns
    -------
    str
        A JSON text of these items.

    """
    global _algebra_signature
    if _algebra_signature is not None:
        return _algebra_signature
    items: dict = {"numpy": np.__version__}
    try:
        deps = np.show_config(mode="dicts")["Build Dependencies"]
        items["libs"] = {k: [deps[k].get("name"), deps[k].get("version")] for k in ("blas", "lapack") if k in deps}
    except Exception:  # older NumPy, or a build without this information
        items["libs"] = None
    items["env"] = {k: os.environ.get(k) for k in THREAD_ENVS}
    try:
        from threadpoolctl import threadpool_info
        items["pools"] = sorted([p.get("internal_api"), p.get("version"), p.get("num_threads")]
                                for p in threadpool_info() if p.get("user_api") == "blas")
    except Exception:  # threadpoolctl is optional; the environment's settings above then stand for the counts
        items["pools"] = None
    model = None
    try:
        with open("/proc/cpuinfo") as f:
            model = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), None)
    except OSError:
        pass
    items["cpu"] = [platform.machine(), model]
    _algebra_signature = json.dumps(items, sort_keys=True)
    return _algebra_signature


def _sha256_array(a: np.ndarray) -> str:
    """The SHA-256 of an array's bytes in C order."""
    return hashlib.sha256(np.ascontiguousarray(a).data).hexdigest()


def inverse_path(reader: str, version: int, matrix: np.ndarray) -> Path:
    """The copy of a matrix's inverse: `<reader>-v<version>-<24 hex digits of the key>.npz` in the tables' folder.

    The key is the SHA-256 of the reader's name and version, the algebra's signature (algebra_signature()), and the
    matrix's dtype, shape, and bytes, so that a changed covariance, mask, or Hartlap factor (each of which changes the
    masked covariance) gives another copy.

    Parameters
    ----------
    reader : str
        The reader's name.
    version : int
        The reader's version, raised when its inversion or its checks change.
    matrix : np.ndarray, shape: `(n, n)`, dtype: ``float64``
        The matrix inverted.

    Returns
    -------
    Path
        The copy's path (which may not exist).

    """
    folder = tables_dir()
    folder.mkdir(parents=True, exist_ok=True)
    head = f"{reader}:{version}:{algebra_signature()}:{matrix.dtype.str}:{matrix.shape}:".encode()
    key = hashlib.sha256(head + bytes.fromhex(_sha256_array(matrix))).hexdigest()[:24]
    return folder / f"{reader}-v{version}-{key}.npz"


def load_inverse(copy: Path, shape: tuple[int, int], reader: str = "") -> np.ndarray | None:
    """A matrix's inverse from its copy, or None when the copy is missing, unreadable, or not what was written.

    Parameters
    ----------
    copy : Path
        The copy (inverse_path()).
    shape : tuple of int
        The inverse's shape.
    reader : str
        The reader's name, for `used`.

    Returns
    -------
    np.ndarray, shape: `shape`, dtype: ``float64``, or None
        The inverse (a writable array), equal bit for bit to the one saved.

    """
    if not copy.exists():
        return None
    try:
        with np.load(copy) as f:
            inverse = f["inverse"]
            sha = str(f["sha256"])
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):  # cut short, unreadable, or a bad CRC
        inverse = None
    if (inverse is None or inverse.dtype != np.float64 or inverse.shape != tuple(shape)
            or _sha256_array(inverse) != sha):
        used.append((reader, "", copy, "rejected"))
        return None
    used.append((reader, "", copy, "loaded"))
    return inverse


def save_inverse(copy: Path, inverse: np.ndarray, reader: str = "") -> None:
    """Write a matrix's inverse to its copy (atomically), with the inverse's SHA-256.

    Parameters
    ----------
    copy : Path
        The copy (inverse_path()).
    inverse : np.ndarray, shape: `(n, n)`, dtype: ``float64``
        The inverse, as computed and checked.
    reader : str
        The reader's name, for `used`.

    """
    sha = _sha256_array(inverse)
    _write_atomic(copy, lambda p: np.savez(p, inverse=inverse, sha256=np.array(sha)))
    used.append((reader, "", copy, "written"))


# ---------------------------------------------------------------------------
# read_table and its parsing (generic_interface.cpp), moved unchanged from _cosmolike/cosmolike/generic_interface.py,
# which imports read_table under the same name
# ---------------------------------------------------------------------------
# The C library's strtod, as parse_double_or_throw uses it: leading whitespace, then the longest prefix that is a
# decimal or hexadecimal float, an infinity, or a NaN (case-insensitive). A private helper for C's library call.
_strtod_re = re.compile(
    r"[ \t\n\v\f\r]*"
    r"([+-]?(?:"
    r"0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)(?:[pP][+-]?[0-9]+)?"
    r"|(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
    r"|[iI][nN][fF](?:[iI][nN][iI][tT][yY])?"
    r"|[nN][aA][nN](?:\([0-9A-Za-z_]*\))?"
    r"))")


def _strtod(s: str) -> tuple:
    """C's strtod: (value, number of characters consumed, errno), with errno = ERANGE on overflow (a finite literal
    whose value is infinite). C's strtod also sets ERANGE on underflow; that case is not modeled, since its only
    reader here tests ERANGE together with a non-finite value.
    """
    m = _strtod_re.match(s)
    if m is None:
        return (0.0, 0, 0)
    text = m.group(1)
    body = text.lstrip("+-")
    if body[:2] in ("0x", "0X"):
        v = float.fromhex(text)
    elif body[:1] in ("n", "N"):
        v = float("-nan") if text.startswith("-") else float("nan")
    else:
        v = float(text)
    err = 0
    if math.isinf(v) and body[:1] not in ("i", "I"):
        err = ERANGE
    return (v, m.end(1), err)


# ---------------------------------------------------------------------------
# Parse one whitespace-trimmed token as a double, accepting underflow and
# rejecting overflow.
#
# Cosmolike covariance and data-vector tables routinely contain entries
# well below DBL_MIN (~2.2e-308), e.g. deep-tail covariance off-diagonals
# or noise-model entries pre-multiplied by tiny prefactors. Such values are
# numerically fine: they round to a subnormal or to 0.0, which is exactly
# what the downstream Cholesky / matrix-vector code expects. std::stod and
# std::stold throw std::out_of_range on any ERANGE, with no distinction
# between
#
#     (a) overflow  -> result is +/-HUGE_VAL, truly unusable, rejected here;
#     (b) underflow -> result is a finite subnormal or 0.0, perfectly safe;
#
# under which a table holding a legitimate 1e-320 aborts the run before a
# single likelihood is evaluated. std::strtod keeps the two cases apart:
# errno is set on either range error, and std::isfinite(v) is false for
# +/-HUGE_VAL and NaN but true for every normal, subnormal and zero value,
# so only the non-finite branch is treated as fatal.
#
# Implementation notes:
#   - errno must be cleared before the call. strtod sets errno on range
#     errors but never clears it, so a stale ERANGE from elsewhere would
#     otherwise be misattributed to this parse.
#   - end == tok.c_str() is the canonical "no digits consumed" check;
#     this catches empty tokens, pure whitespace, and garbage like "abc".
#   - Tokens like "nan" and "inf" parse without a range error, so they
#     come back as NaN or +/-inf rather than being rejected; a caller
#     that must exclude them needs its own isfinite check.
#
# Error behavior: throws std::runtime_error when the token contains no
# numeric prefix (strtod consumes zero characters) or on overflow
# (errno == ERANGE with a non-finite result).
# ---------------------------------------------------------------------------
def parse_double_or_throw(tok: str) -> float:
    """Parse one token as a double, accepting underflow and rejecting overflow; raises RuntimeError (C++'s
    std::runtime_error) when no number can be read or on overflow.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::parse_double_or_throw (3ab49b0)

    Parameters: tok, the token to parse.
    Returns: the parsed double; underflowed input comes back as subnormal or 0.0.
    """
    # strtod with errno cleared first; end is the number of characters consumed (C lines 149-151).
    errno = 0
    v, end, errno = _strtod(tok)

    # No numeric prefix, or overflow (C lines 153-161).
    if end == 0:
        raise RuntimeError(
            "read_table: cannot parse '{}' as double".format(tok))
    if errno == ERANGE and not math.isfinite(v):
        raise RuntimeError(
            "read_table: range error parsing '{}' (non-finite)".format(tok))
    return v


# ---------------------------------------------------------------------------
# Read a whitespace-delimited numeric ASCII table into an arma matrix.
#
# Stages:
#   1. Slurp the whole file into one string (single read).
#   2. Split into lines; drop lines starting with "#".
#   3. Tokenize the first line to fix the column count, then parse the
#      remaining lines in parallel (OpenMP) with parse_double_or_throw.
#
# Validation / error behavior: critical() + exit(1) when the file cannot be
# opened, is empty, or a row disagrees with the first-row column count;
# parse_double_or_throw throws std::runtime_error on unparsable or
# overflowing tokens (underflow to subnormal/zero is accepted). Only a
# first-row error reaches the caller as an exception: later rows parse
# inside the OpenMP loop, where an uncaught throw terminates the process.
# ---------------------------------------------------------------------------
_read_table_space = " \t\n\v\f\r"  # boost::trim's whitespace (std::isspace in the C locale)


_READ_TABLE_VERSION = 1  # not in the C: the version of read_table's binary copies (pycosmolike/npyio.py),
#                         raised when its parsing changes


def read_table(file_name: str) -> np.ndarray:
    """Read a whitespace-delimited numeric ASCII table (lines starting with # skipped) into a matrix.

    Translates: cosmolike/generic_interface.cpp#cosmolike_interface::read_table (3ab49b0)

    The file is read as bytes (Latin-1, no newline translation), as the C++ reads it. boost::split with
    token_compress_on is a split on runs of the delimiters.

    Parameters: file_name, the path of the ASCII table.
    Returns: an (nrows x ncols) array of the parsed values.
    """
    if active():  # the NPY path (not in the C): the table from its binary copy, or parsed below and copied
        return cached_table("read_table", _READ_TABLE_VERSION, file_name, read_table)

    # The file opened (C lines 188-192).
    try:
        input_file = open(file_name, "r", encoding="latin-1", newline="")
    except OSError:
        log.spdlog_critical("{}: file {} cannot be opened", "read_table", file_name)
        raise SystemExit(1)

    # --------------------------------------------------------
    # Read the entire file into memory
    # --------------------------------------------------------
    # (C lines 198-214)
    tmp = input_file.read()

    input_file.close()

    if len(tmp) == 0:
        log.spdlog_critical("{}: file {} is empty", "read_table", file_name)
        raise SystemExit(1)

    result = _read_table_fast(tmp)
    if result is not None:
        return result

    # --------------------------------------------------------
    # Second: Split file into lines
    # --------------------------------------------------------
    # (C lines 220-227; lines.reserve(50000) needs nothing)
    lines = []

    tmp = tmp.strip("\t ")

    tmp = tmp.strip("\n")

    lines = re.split("[\n]+", tmp)

    # Erase comment/blank lines
    # (C lines 229-234)
    # `cosmolike/generic_interface.cpp`, suspected bug 3: a comment line indented by a space is not recognized.
    def check(mystr: str) -> bool:
        return mystr.startswith("#")
    lines = [s for s in lines if not check(s)]

    # --------------------------------------------------------
    # Third: Split line into words
    # --------------------------------------------------------
    # (C lines 240-241)
    result = np.zeros((0, 0))
    ncols = 0

    # first line (C lines 243-262)
    # Suspected bug (see the page): a file of comment lines only leaves `lines` empty, and lines[0] is read anyway;
    # undefined in C++, an IndexError here (`cosmolike/generic_interface.cpp`, suspected bug 3).
    words = []

    lines[0] = lines[0].lstrip(_read_table_space)
    lines[0] = lines[0].rstrip(_read_table_space)

    words = re.split("[ \t]+", lines[0])

    ncols = len(words)

    result = np.empty((len(lines), ncols))

    for j in range(ncols):
        result[0, j] = parse_double_or_throw(words[j])

    # OpenMP: parallel for schedule(static) over i (C line 264); the loop runs in order.
    # `cosmolike/generic_interface.cpp`, known limitation 1: in the C++, a parse error here is thrown inside the OpenMP
    # loop and ends the process without the message; here the RuntimeError reaches the caller.
    for i in range(1, len(lines)):
        words = []

        lines[i] = lines[i].lstrip(_read_table_space)
        lines[i] = lines[i].rstrip(_read_table_space)

        words = re.split("[ \t]+", lines[i])

        if len(words) != ncols:
            log.spdlog_critical("{}: file {} is not well formatted"
                                " (regular table required)",
                                "read_table",
                                file_name
                                )
            raise SystemExit(1)

        for j in range(ncols):
            result[i, j] = parse_double_or_throw(words[j])

    return result


_read_table_fast_chars = b"0123456789.eE+- \t\n"


def _read_table_fast(text: str) -> np.ndarray | None:
    """Not in the C: read_table's result for a plain numeric table, parsed by NumPy in one call instead of token by
    token, or None when the text is not one, and read_table then parses it as the C++ does.

    Taken only when every line that is not a comment (a line whose first character is #) holds nothing but decimal
    numbers ([0-9.eE+-]) separated by spaces and tabs, no line is blank but for spaces and tabs, and every line has
    the first line's number of fields; NumPy's parser (np.fromstring) must then read exactly that many values, all
    finite. For such a text read_table's tokens are the same, each one a whole decimal literal that strtod consumes
    entirely, and both parsers round correctly, so the values are the same (checked value by value on the data
    challenge's tables, tests/test_kernels.py); anything else (garbage after a number, overflow, NaN, other
    whitespace) goes to the plain path, which reads or rejects it as the C++ does.

    text: the file's contents, as read_table reads them. Returns the (nrows x ncols) table, or None.
    """
    # The comment lines (a # at the start of a line, after read_table's strip of tabs and spaces) cut out; a # anywhere
    # else is left to the plain path.
    text = text.strip("\t ").strip("\n")
    if "#" in text:
        pieces = []
        pos = 0  # start of the text not yet kept
        hit = text.find("#")
        while hit >= 0:
            if hit > 0 and text[hit - 1] != "\n":
                return None
            end = text.find("\n", hit)
            pieces.append(text[pos:hit])
            pos = len(text) if end < 0 else end + 1
            hit = text.find("#", pos)
        pieces.append(text[pos:])
        text = "".join(pieces)
    data = text.encode("latin-1")
    del text
    if len(data) == 0 or data.translate(None, _read_table_fast_chars):
        return None

    # The fields of each line counted in one pass (a Numba kernel), then NumPy's parser over the whole text.
    nrows, ncols = _read_table_fields_nb(np.frombuffer(data, dtype=np.uint8))
    if nrows <= 0:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            values = np.fromstring(data, dtype=np.float64, sep=" ")
    except ValueError:  # NumPy stops at a field it cannot read whole (garbage after a number)
        return None
    if values.size != nrows*ncols or not np.all(np.isfinite(values)):
        return None
    return values.reshape(nrows, ncols)
