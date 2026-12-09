"""Run notebooks from top to bottom without Jupyter, and store their outputs in them.

Each code cell runs in one namespace per notebook, in order, as a kernel would run it: its standard output and
error, its last expression's value (as text), and the figures it draws (matplotlib, saved as PNG) become the
cell's outputs, with an execution count. A cell that raises stops the notebook; the traceback is stored as the
cell's error output and the script exits with status 1. Use it where Jupyter is not installed; where it is,
`jupyter nbconvert --to notebook --execute --inplace <notebook>` does the same.

Usage: python dev/run_notebooks.py <notebook.ipynb> [...]   (each notebook in a process of its own, with its own folder
as the current folder, so that relative paths in it are its own)
"""

import ast
import base64
import contextlib
import io
import json
import os
import sys
import time
import traceback


def _figures() -> list:
    """The open matplotlib figures as PNG outputs, closed after saving (none if matplotlib was not imported)."""
    if "matplotlib.pyplot" not in sys.modules:
        return []
    plt = sys.modules["matplotlib.pyplot"]
    outs = []
    for num in plt.get_fignums():
        buf = io.BytesIO()
        plt.figure(num).savefig(buf, format="png", bbox_inches="tight", dpi=80)
        outs.append({"output_type": "display_data", "metadata": {},
                     "data": {"image/png": base64.b64encode(buf.getvalue()).decode("ascii"),
                              "text/plain": [f"<Figure {num}>"]}})
    plt.close("all")
    return outs


def _lines(text: str) -> list:
    return text.splitlines(keepends=True)


def run_cell(source: str, namespace: dict, count: int) -> tuple:
    """Run one cell's source; return its outputs and whether it raised."""
    out, err = io.StringIO(), io.StringIO()
    outputs, value, failed = [], None, False
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            tree = ast.parse(source)
            last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            if last is not None:
                tree.body = tree.body[:-1]
            exec(compile(tree, f"<cell {count}>", "exec"), namespace)
            if last is not None:
                value = eval(compile(ast.Expression(last.value), f"<cell {count}>", "eval"), namespace)
        except Exception as exc:  # The traceback goes into the notebook, as a kernel's would.
            failed = True
            tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
            outputs.append({"output_type": "error", "ename": type(exc).__name__, "evalue": str(exc),
                            "traceback": [line.rstrip("\n") for line in tb]})
    streams = []
    if out.getvalue():
        streams.append({"output_type": "stream", "name": "stdout", "text": _lines(out.getvalue())})
    if err.getvalue():
        streams.append({"output_type": "stream", "name": "stderr", "text": _lines(err.getvalue())})
    result = []
    if value is not None and not failed:
        result.append({"output_type": "execute_result", "execution_count": count, "metadata": {},
                       "data": {"text/plain": _lines(repr(value))}})
    return streams + _figures() + result + outputs, failed


def run_notebook(path: str) -> bool:
    """Run every code cell of one notebook in order and write the outputs back; True if none raised."""
    path = os.path.abspath(path)
    nb = json.load(open(path))
    os.environ.setdefault("MPLBACKEND", "Agg")
    here = os.getcwd()
    os.chdir(os.path.dirname(path))
    namespace = {"__name__": "__main__"}
    count, ok, t0 = 0, True, time.perf_counter()
    try:
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            if not ok:  # After an error, the later cells keep no stale outputs.
                cell["outputs"], cell["execution_count"] = [], None
                continue
            count += 1
            source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
            outputs, failed = run_cell(source, namespace, count)
            cell["outputs"], cell["execution_count"] = outputs, count
            ok = not failed
    finally:
        os.chdir(here)
    with open(path, "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{path}: {count} cells, {time.perf_counter() - t0:.1f} s, "
          f"{'ok' if ok else 'STOPPED at an error'}")
    return ok


if __name__ == "__main__":
    if len(sys.argv) == 2:
        sys.exit(0 if run_notebook(sys.argv[1]) else 1)
    # One process per notebook, as one kernel each: pycosmolike keeps one active model and one code version a process.
    import subprocess
    codes = [subprocess.run([sys.executable, os.path.abspath(__file__), p]).returncode for p in sys.argv[1:]]
    sys.exit(0 if not any(codes) else 1)
