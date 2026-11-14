#!/usr/bin/env python3
"""Check the legacy translation's calls against the functions they call: how many arguments each call passes against
the callee's signature, and how many names it unpacks against the tuples the callee returns.

    python3 scripts/check_calls.py [pycosmolike/legacy] [--outside] [--all]

Calls checked: `<module>.<func>(...)` where `<module>` is a legacy module the file imports (`from
pycosmolike.legacy.cosmolike import cosmo3D`, then `cosmo3D.Pdelta(k, a)`), and a bare `<func>(...)` of a function
defined at the top of the same module, unless a local name (a parameter, an assignment, a nested def) hides it. A
class is called through its `__init__` (an enum's call, a conversion, is not checked). Calls into the outside-library
modules (gsl, fftw, simde, omp, hdf5, log) are checked only with `--outside`. Calls with `*args` or `**kwargs` are
skipped.

Arguments: a call passes no more positional arguments than the callee takes (unless it has `*args`), names only
parameters it has (unless `**kwargs`), and covers every parameter without a default.

Returns: a function's returns are the sizes of its `return` statements (a tuple's length; 1 for any other value; 0 for
a bare `return` or none; `return g(...)` takes g's sizes when g is a function of the package; returns of nested
functions are their own). A call whose result is unpacked into a tuple (`a, b = f(...)`) is a mismatch when the
tuple's length is none of the callee's sizes. With `--all`, also listed: a callee whose sizes differ among themselves,
a bare call `f(...)` of a function that only returns tuples (its outputs dropped), and a single name assigned from a
function that only returns tuples (`x = f(...)`, right only if `x` is then used as the tuple).

Prints each mismatch as file:line. Nothing is run.
"""
import ast
import pathlib
import sys

OUTSIDE = {"gsl", "fftw", "simde", "omp", "hdf5", "log"}
SKIP_FILES = {"tinker_emulator"}  # its C does not compile against the current core; kept as written


def modname(root, path):
    """The dotted module name of a file under the package root (`pycosmolike.legacy.cosmolike.cosmo3D`)."""
    rel = path.relative_to(root.parent.parent).with_suffix("")
    return ".".join(rel.parts)


def signature(fn, method=False):
    a = fn.args
    params = [x.arg for x in a.posonlyargs + a.args]
    if method:
        params = params[1:]
    ndef = len(a.defaults)
    required = params[:len(params) - ndef] if ndef else params
    kwonly = [x.arg for x in a.kwonlyargs]
    kwreq = [x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is None]
    return {"params": params, "required": required, "kwonly": kwonly, "kwreq": kwreq,
            "vararg": a.vararg is not None, "kwarg": a.kwarg is not None, "posonly": len(a.posonlyargs)}


def raw_returns(fn):
    """The sizes of fn's own `return` statements; a `return g(...)` is kept as the call, resolved later."""
    out = []
    stack = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(node, ast.Return):
            v = node.value
            if v is None:
                out.append(0)
            elif isinstance(v, ast.Tuple):
                out.append(len(v.elts))
            elif isinstance(v, ast.Call):
                out.append(v)
            else:
                out.append(1)
        stack.extend(ast.iter_child_nodes(node))
    return out or [0]


class Module:
    def __init__(self, root, path):
        self.path = path
        self.name = modname(root, path)
        self.short = path.stem
        self.tree = ast.parse(path.read_text())
        self.funcs, self.classes, self.toplevel_assigned, self.enums = {}, {}, set(), set()
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef):
                self.funcs[node.name] = node
            elif isinstance(node, ast.ClassDef):
                if any("Enum" in ast.unparse(b) for b in node.bases):
                    self.enums.add(node.name)  # an enum called with a value is a conversion, not a constructor
                    continue
                init = next((b for b in node.body if isinstance(b, ast.FunctionDef) and b.name == "__init__"), None)
                self.classes[node.name] = init
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name):
                            self.toplevel_assigned.add(n.id)
        self.aliases = {}  # local name -> dotted module
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("pycosmolike"):
                for a in node.names:
                    self.aliases[a.asname or a.name] = node.module + "." + a.name
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith("pycosmolike"):
                        self.aliases[a.asname or a.name.split(".")[0]] = a.name


def local_names(fn):
    """Names a function binds itself: parameters, assignments, nested defs, imports, loop and with targets."""
    names = {x.arg for x in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
    if fn.args.vararg:
        names.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        names.add(fn.args.kwarg.arg)
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n is not fn:
            names.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            names |= {a.asname or a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.Lambda):
            names |= {x.arg for x in n.args.args}
    return names


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    here = pathlib.Path(__file__).resolve().parent.parent
    root = pathlib.Path(args[0]).resolve() if args else here / "pycosmolike" / "legacy"
    outside = "--outside" in sys.argv
    show_all = "--all" in sys.argv
    mods = {}
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts or p.stem == "__init__":
            continue
        try:
            m = Module(root, p)
        except SyntaxError as e:
            print(f"{p.relative_to(root)}: does not parse ({e})")
            continue
        mods[m.name] = m

    # Signatures and return sizes, by (module, name).
    sigs, raw = {}, {}
    for m in mods.values():
        for name, fn in m.funcs.items():
            sigs[(m.name, name)] = signature(fn)
            raw[(m.name, name)] = (m, raw_returns(fn))
        for name, init in m.classes.items():
            sigs[(m.name, name)] = signature(init, method=True) if init else {
                "params": [], "required": [], "kwonly": [], "kwreq": [], "vararg": False, "kwarg": False, "posonly": 0}

    def resolve(m, call, fn_locals=frozenset()):
        """The (module, name) a call goes to, or None if not a call into the package."""
        f = call.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id not in fn_locals:
            target = m.aliases.get(f.value.id)
            if target in mods or (target and target.rsplit(".", 1)[1] in OUTSIDE):
                return (target, f.attr)
        elif isinstance(f, ast.Name) and f.id not in fn_locals:
            if (f.id in m.funcs or f.id in m.classes) and f.id not in m.toplevel_assigned:
                return (m.name, f.id)
        return None

    sizes_cache = {}

    def sizes(key, seen=()):
        if key in sizes_cache:
            return sizes_cache[key]
        if key not in raw or key in seen:
            return None
        m, rs = raw[key]
        out = set()
        for r in rs:
            if isinstance(r, ast.Call):
                k = resolve(m, r)
                s = sizes(k, seen + (key,)) if k else None
                if s is None:
                    out.add(1)
                else:
                    out |= s
            else:
                out.add(r)
        sizes_cache[key] = out
        return out

    arg_bad, ret_bad, extra, missing = [], [], [], set()
    ncalls = 0
    for m in mods.values():
        if m.short in SKIP_FILES:
            continue
        # Each call with the names of its enclosing function.
        scopes = [(m.tree, frozenset())]
        for node in ast.walk(m.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scopes.append((node, None))
        parent = {}
        for node in ast.walk(m.tree):
            for c in ast.iter_child_nodes(node):
                parent[c] = node
        locals_of = {}

        def fn_locals(node):
            names = set()
            q = parent.get(node)
            while q is not None:
                if isinstance(q, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    if q not in locals_of:
                        locals_of[q] = local_names(q) if not isinstance(q, ast.Lambda) else {
                            x.arg for x in q.args.args}
                    names |= locals_of[q]
                q = parent.get(q)
            return frozenset(names)

        rel = m.path.relative_to(root)
        for node in ast.walk(m.tree):
            if not isinstance(node, ast.Call):
                continue
            key = resolve(m, node, fn_locals(node))
            if key is None:
                continue
            is_outside = key[0].rsplit(".", 1)[1] in OUTSIDE
            if is_outside and not outside:
                continue
            ncalls += 1
            short = f"{key[0].rsplit('.', 1)[1]}.{key[1]}"
            if key not in sigs:
                if key[0] in mods and key[1] in mods[key[0]].enums:
                    continue
                missing.add((str(rel), node.lineno, short))
                continue
            if any(isinstance(x, ast.Starred) for x in node.args) or any(k.arg is None for k in node.keywords):
                continue
            s = sigs[key]
            npos = len(node.args)
            kws = [k.arg for k in node.keywords]
            problems = []
            if npos > len(s["params"]) and not s["vararg"]:
                problems.append(f"{npos} positional, takes at most {len(s['params'])}")
            given = set(s["params"][:npos]) | set(kws)
            unknown = [k for k in kws if k not in s["params"][s["posonly"]:] + s["kwonly"]]
            if unknown and not s["kwarg"]:
                problems.append("unknown keyword " + ", ".join(unknown))
            lacking = [p for p in s["required"] + s["kwreq"] if p not in given]
            if lacking and not (npos > len(s["params"]) and s["vararg"]):
                problems.append("missing " + ", ".join(lacking))
            if problems:
                nreq, nall = len(s["required"]), len(s["params"])
                takes = f"{nreq}" if nreq == nall else f"{nreq} to {nall}"
                arg_bad.append((str(rel), node.lineno, short,
                                f"{npos + len(kws)} arguments, takes {takes}: " + "; ".join(problems)))
            # Unpacking.
            p = parent.get(node)
            sz = sizes(key) if not is_outside or key in raw else None
            if sz is None:
                continue
            if isinstance(p, ast.Assign) and p.value is node:
                t = p.targets[0]
                if isinstance(t, (ast.Tuple, ast.List)):
                    if any(isinstance(e, ast.Starred) for e in t.elts):
                        continue
                    if len(t.elts) not in sz:
                        ret_bad.append((str(rel), node.lineno, short,
                                        f"unpacks {len(t.elts)}, returns {'/'.join(map(str, sorted(sz)))}"))
                elif show_all and min(sz) >= 2:
                    extra.append((str(rel), node.lineno, short,
                                  f"one name takes the tuple of {'/'.join(map(str, sorted(sz)))}"))
            elif isinstance(p, ast.Expr) and show_all and min(sz) >= 2:
                extra.append((str(rel), node.lineno, short, f"bare call drops {'/'.join(map(str, sorted(sz)))}"))
    if show_all:
        for key in sorted(raw):
            s = sizes(key)
            if s and len(s) > 1:
                extra.append((str(mods[key[0]].path.relative_to(root)), mods[key[0]].funcs[key[1]].lineno,
                              f"{key[0].rsplit('.', 1)[1]}.{key[1]}",
                              "returns differ: " + "/".join(map(str, sorted(s)))))

    print(f"{len(mods)} modules, {len(sigs)} functions and classes, {ncalls} calls checked")
    print(f"\nArguments: {len(arg_bad)} mismatches")
    for r in sorted(arg_bad):
        print(f"  {r[0]}:{r[1]} {r[2]}: {r[3]}")
    print(f"\nUnpacking: {len(ret_bad)} mismatches")
    for r in sorted(ret_bad):
        print(f"  {r[0]}:{r[1]} {r[2]}: {r[3]}")
    print(f"\nNo such function in the callee's module: {len(missing)}")
    for r in sorted(missing):
        print(f"  {r[0]}:{r[1]} {r[2]}")
    if show_all:
        print(f"\nTo look at (--all): {len(extra)}")
        for r in sorted(extra):
            print(f"  {r[0]}:{r[1]} {r[2]}: {r[3]}")
    return 1 if arg_bad or ret_bad or missing else 0


if __name__ == "__main__":
    sys.exit(main())
