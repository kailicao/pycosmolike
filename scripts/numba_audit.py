"""Count what Numba left in the compiled kernels: reference counting, error checks, calls, and vector instructions.

Runs a driver (a module, as `python -m` would, or a script) so that its kernels are compiled, then reads the LLVM IR
and the assembly of every compiled overload of every Numba dispatcher in the given package's modules, and counts:

  incref, decref : calls of NRT_incref and NRT_decref (Numba's reference counting), in the optimized IR.
  alloc : calls that allocate through Numba's runtime (NRT_MemInfo_alloc*, NRT_Allocate*).
  zerodiv : division-by-zero checks: the "division by zero" message constants (one per message, not per check;
    none under error_model='numpy').
  bounds : bounds checks: the "index is out of bounds" message constants (none with boundscheck=False).
  raises : exception exits of any kind (the excinfo stores that Numba writes before an error return).
  calls : calls of other compiled Numba functions left in the IR (not inlined), NRT and LLVM intrinsics excluded.

Numba's wrappers for calls from Python (unboxing the arguments, once per call) are left out of every count.
  fma : fused multiply-adds in the assembly (vfmadd/vfmsub/vfnmadd/vfnmsub).
  packed : packed double-precision arithmetic in the assembly on ymm or zmm registers (vectorized loops).
  sigs : the number of compiled signatures of the dispatcher.

The counts are of the function's whole compiled library: what it inlined is counted in it, and a callee compiled
apart is counted in its own row. Overloads loaded from Numba's disk cache carry no IR, so the driver should run with
an empty cache (NUMBA_CACHE_DIR pointing at a fresh folder, the default here: --fresh-cache).

  python scripts/numba_audit.py --package pyrec --out audit.md -m pyrec.main NML1 NML2
  python scripts/numba_audit.py --package pycosmolike --out audit.md --script drivers/roman_datavector.py ARGS

Functions
---------
counts : The counts for one overload's IR and assembly.
dispatchers : The Numba dispatchers in the loaded modules of a package, by qualified name.
audit : The rows (one per compiled overload).
report : The table, as Markdown text.
native_ir : The IR without the wrappers for calls from Python and C.
main : The command line.

"""

import argparse
import json
import os
import re
import runpy
import sys
import tempfile
import time
import warnings

PATTERNS_IR = {
    "incref": re.compile(r"call [^\n]*@NRT_incref"),
    "decref": re.compile(r"call [^\n]*@NRT_decref"),
    "alloc": re.compile(r"call [^\n]*@NRT_(?:MemInfo_alloc|Allocate)"),
    "zerodiv": re.compile(r"division by zero"),
    "bounds": re.compile(r"index is out of bounds"),
    "raises": re.compile(r"store [^\n]*excinfo"),
    "calls": re.compile(r"call [^\n]*@\"?_ZN"),
}
PATTERNS_ASM = {
    "fma": re.compile(r"^\s*vf(?:n?madd|n?msub)\w*", re.M),
    "packed": re.compile(r"^\s*v(?:add|sub|mul|div|fn?madd\w*|fn?msub\w*|sqrt)pd\s[^\n]*%[yz]mm", re.M),
}
COLUMNS = ["incref", "decref", "alloc", "zerodiv", "bounds", "raises", "calls", "fma", "packed"]


def counts(ir: str, asm: str) -> dict[str, int]:
    """The counts for one overload: the IR patterns in its optimized IR, the assembly patterns in its assembly.
    Each definition's text is counted once, whichever function it belongs to."""
    ir = native_ir(ir)
    out = {k: len(p.findall(ir)) for k, p in PATTERNS_IR.items()}
    out.update({k: len(p.findall(asm)) for k, p in PATTERNS_ASM.items()})
    return out


def native_ir(ir: str) -> str:
    """The IR without Numba's wrappers for calls from Python and C (functions whose names hold `cpython` or
    `cfunc`): Their reference counting (unboxing the arguments) runs once per call from Python, not in the kernel.
    Global definitions are kept."""
    keep, skip = [], False
    for line in ir.splitlines():
        if line.startswith("define "):
            name = line.split("@", 1)[1].split("(", 1)[0]
            skip = "cpython" in name or "cfunc" in name
        if not skip:
            keep.append(line)
        if line.startswith("}"):
            skip = False
    return "\n".join(keep)


def dispatchers(package: str) -> dict[str, object]:
    """The Numba dispatchers (CPUDispatcher objects) bound to names in the loaded modules of the package, by
    `module.name`; one dispatcher bound under several names is listed once, under its first name."""
    from numba.core.registry import CPUDispatcher

    seen, out = set(), {}
    for mname in sorted(m for m in sys.modules if m == package or m.startswith(package + ".")):
        mod = sys.modules[mname]
        for name, obj in sorted(vars(mod).items()):
            if isinstance(obj, CPUDispatcher) and id(obj) not in seen:
                seen.add(id(obj))
                out[f"{mname}.{name}"] = obj
    return out


def audit(package: str) -> list[dict]:
    """One row per compiled overload of each dispatcher: its name, signature, the counts, and the IR's size."""
    rows = []
    for qname, disp in dispatchers(package).items():
        sigs = list(disp.overloads)
        for sig in sigs:
            cres = disp.overloads[sig]
            row = {"kernel": qname, "sig": str(sig)[:60], "sigs": len(sigs)}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    ir, asm = cres.library.get_llvm_str(), cres.library.get_asm_str()
                except Exception as exc:
                    caught.append(exc)
            if caught:  # loaded from the disk cache: no IR kept ("Inspection disabled for cached code")
                row["error"] = "cached"
                rows.append(row)
                continue
            row.update(counts(ir, asm))
            row["ir_lines"] = ir.count("\n")
            rows.append(row)
    return rows


def report(rows: list[dict], seconds: float, top: int) -> str:
    """The table: totals, then the kernels with any reference counting, allocation, or check left, then the rest by
    the size of their IR (largest first, at most `top`)."""
    ok = [r for r in rows if "error" not in r]
    lines = [f"# Numba audit ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})", "",
             f"Driver ran {seconds:.1f} s. {len(rows)} compiled overloads, {len(ok)} with IR"
             f" ({len(rows) - len(ok)} from the disk cache, not inspected).", ""]
    tot = {c: sum(r[c] for r in ok) for c in COLUMNS}
    lines += ["Totals: " + ", ".join(f"{c} {tot[c]}" for c in COLUMNS), ""]
    head = "| Kernel | Sigs | " + " | ".join(COLUMNS) + " | IR lines |"
    sep = "| --- | ---: | " + " | ".join("---:" for _ in COLUMNS) + " | ---: |"

    def table(sel):
        return [head, sep] + [f"| `{r['kernel']}` | {r['sigs']} | " + " | ".join(str(r[c]) for c in COLUMNS)
                              + f" | {r['ir_lines']} |" for r in sel]

    flagged = [r for r in ok if any(r[c] for c in ("incref", "decref", "alloc", "zerodiv", "bounds"))]
    lines += ["## With reference counting, allocation, or checks left", ""]
    lines += table(sorted(flagged, key=lambda r: -(r["incref"] + r["decref"] + r["alloc"]))) if flagged else ["None."]
    lines += ["", f"## The largest kernels (top {top} by IR size)", ""]
    lines += table(sorted(ok, key=lambda r: -r["ir_lines"])[:top])
    multi = sorted({(r["kernel"], r["sigs"]) for r in rows if r["sigs"] > 1})
    lines += ["", "## Kernels with more than one signature", ""]
    lines += [f"- `{k}`: {n}" for k, n in multi] or ["None."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    """The command line: set a fresh cache unless told not to, run the driver, audit, write the table."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--package", required=True, help="the package whose modules are audited")
    ap.add_argument("--out", required=True, help="the Markdown table")
    ap.add_argument("--json", help="the rows, as JSON")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--keep-cache", action="store_true", help="use NUMBA_CACHE_DIR as set (cached overloads lack IR)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("-m", dest="module", help="run this module as `python -m` would")
    g.add_argument("--script", help="run this script")
    ap.add_argument("args", nargs=argparse.REMAINDER, help="the driver's arguments")
    a = ap.parse_args(argv)
    if not a.keep_cache:
        os.environ["NUMBA_CACHE_DIR"] = tempfile.mkdtemp(prefix="numba-audit-")
    target = a.module or a.script
    sys.argv = [target] + a.args
    t0 = time.perf_counter()
    try:
        if a.module:
            runpy.run_module(a.module, run_name="__main__", alter_sys=True)
        else:
            sys.path.insert(0, os.path.dirname(os.path.abspath(a.script)))
            runpy.run_path(a.script, run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            print(f"driver exited with {exc.code}; auditing what was compiled", file=sys.stderr)
    seconds = time.perf_counter() - t0
    rows = audit(a.package)
    with open(a.out, "w") as f:
        f.write(report(rows, seconds, a.top))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)
    print(f"{len(rows)} overloads audited -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
