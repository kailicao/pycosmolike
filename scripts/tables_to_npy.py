"""Write the binary copies of the text tables a setup reads, or check them against the text (the NPY path's inputs;
pycosmolike/npyio.py).

A setup on the NPY path (PYCOSMOLIKE_IO=npy) reads each table from its binary copy in the tables folder
(`PYCOSMOLIKE_TABLES`, default ``~/.cache/pycosmolike/tables``), and writes the copy itself when it is missing, so
this script is optional: It does the conversion ahead of a timed run, or after a table or read_table has changed.
Each argument is a text table or a `.dataset` file, whose tables (data_file, cov_file, mask_file, nz_lens_file,
nz_source_file, beside it) are taken; each table is read by generic_interface.read_table, as a setup reads it.

  python scripts/tables_to_npy.py DC1/dc1.dataset           # write the copies that are missing
  python scripts/tables_to_npy.py DC1/dc1.dataset --check   # parse the text again; compare with the copies bit for bit

Functions
---------
tables : The text tables named by the arguments.
main : The command line.

"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATASET_KEYS = ("data_file", "cov_file", "mask_file", "nz_lens_file", "nz_source_file")


def tables(args: list) -> list:
    """The text tables named by the arguments: a `.dataset` file gives its tables (each once), any other file itself.

    Parameters
    ----------
    args : list of str
        Text tables and `.dataset` files.

    Returns
    -------
    list of str
        The tables, in order, without repeats.

    """
    out = []
    for arg in args:
        if arg.endswith(".dataset"):
            entries = {}
            for line in open(arg):
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = (s.strip() for s in line.split("=", 1))
                    entries[k] = v
            names = [os.path.join(os.path.dirname(arg), entries[k]) for k in DATASET_KEYS if k in entries]
        else:
            names = [arg]
        for name in names:
            if name not in out:
                out.append(name)
    return out


def main(argv: list[str] | None = None) -> None:
    """The command line: each table read on the NPY path (or checked), then the copies listed.

    Parameters
    ----------
    argv : list[str] or None
        The arguments (sys.argv[1:] when None).

    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", help="text tables or .dataset files")
    ap.add_argument("--check", action="store_true", help="parse the text tables and compare them with the copies")
    args = ap.parse_args(argv)

    from pycosmolike import npyio
    from pycosmolike.legacy.cosmolike import generic_interface
    npyio.set_io_mode("check" if args.check else "npy")
    for path in tables(args.files):
        generic_interface.read_table(path)

    print(f"tables folder: {npyio.tables_dir()}")
    if args.check:
        for _, path, copy, result in npyio.checked:
            print(f"{result:8s} {copy.name}  {path}")
        if any(result != "equal" for *_, result in npyio.checked):
            sys.exit(1)
    else:
        for _, path, copy, result in npyio.used:
            print(f"{'already there' if result == 'loaded' else 'written':14s} {copy.name}  {path}")


if __name__ == "__main__":
    main()
