"""The scripts of tests/, examples/, and dev/ import only the package, so that they run against an installed copy of
it: every module they import is Python's own, a dependency (below), the package itself, or, in tests/, one of the
two scripts that make and compare its inputs (camb_inputs, fourier_project) or the code it is compared with (COMPARED),
or, in dev/, a package of the independent checks (INDEPENDENT);
and none puts tests/ on sys.path.
The package itself changes no sys.path (the code it borrows is found on Python's own path), and the package's
environment variables named anywhere are those of VARIABLES: one folder of inputs for the scripts, PYCOSMOLIKE_DATA.
A module the package imports under a name not its own (`import ... as`) shares that name with no other module, and
every `accel.<name>` written in the repository's code and documents is a name of `support/accel.py`, the one module
called `accel`. A folder's `__init__.py` gives (imports by name) only what that folder's own modules define, so that a
family's names are its classes and nothing of another folder. No stub (a function that only raises
NotImplementedError) of `_translated/` has the name of a kernel that `kernels/` defines, so that the translation's code
calls the kernel, not a stub in its place.

Usage: python dev/import_check.py <repo>   (prints PASS or each import found; exit status 1 on a failure)
"""
import ast
import os
import re
import sys

DEPENDENCIES = {"numpy", "scipy", "numba", "llvmlite", "yaml", "camb", "cobaya", "mpmath", "matplotlib", "getdist",
                "threadpoolctl"}
TEST_INPUTS = {"camb_inputs", "fourier_project"}  # tests/: the CAMB inputs and the Fourier comparison
# tests/: the code they compare the package with (the core's, the Roman project's, and a function's first form)
COMPARED = {"cosmolike_notebook_utils", "roman_real_covariance", "hod_one_halo_plain"}
# dev/: the packages of the independent checks (docs/checks/independent.md), never a dependency
INDEPENDENT = {"pyccl", "healpy", "healsparse"}
VARIABLES = {
    "PYCOSMOLIKE_DATA",  # the scripts: the folder with the survey's files and the CAMB tables they run on
    "PYCOSMOLIKE_TABLES",  # the package: the folder of the binary copies of the tables it reads
    "PYCOSMOLIKE_IO",  # the package: text or NPY tables
    "PYCOSMOLIKE_THREADS",  # the package: Numba's threads
    "PYCOSMOLIKE_VERSION",  # the package: the C version followed
}


def imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield node.lineno, a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.lineno, node.module.split(".")[0]


def path_changes(tree, word=""):
    """sys.path.insert(...) or sys.path.append(...) calls whose text holds `word`."""
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("insert", "append")
                and ast.unparse(node.func.value) == "sys.path" and word in ast.unparse(node)):
            yield node.lineno


def is_module(repo, dotted):
    p = os.path.join(repo, *dotted.split("."))
    return os.path.isfile(p + ".py") or os.path.isfile(os.path.join(p, "__init__.py"))


def shared_aliases(repo):
    """The names under which the package imports more than one of its modules, one of them by `as`."""
    names, renamed = {}, set()
    for root, _, files in os.walk(os.path.join(repo, "pycosmolike")):
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            path = os.path.join(root, f)
            for node in ast.walk(ast.parse(open(path).read(), path)):
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    pairs = [(a.asname or a.name, f"{node.module}.{a.name}", a.asname) for a in node.names]
                elif isinstance(node, ast.Import):
                    pairs = [(a.asname, a.name, a.asname) for a in node.names if a.asname]
                else:
                    continue
                for name, module, alias in pairs:
                    if module.startswith("pycosmolike") and is_module(repo, module):
                        names.setdefault(name, set()).add(module)
                        if alias:
                            renamed.add(name)
    return {name: sorted(m) for name, m in names.items() if len(m) > 1 and name in renamed}


def accel_names(repo):
    """The top-level names of support/accel.py."""
    tree = ast.parse(open(os.path.join(repo, "pycosmolike", "support", "accel.py")).read())
    out = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, ast.Assign):
            out |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).split(".")[0] for a in node.names}
    return out


def foreign_names(repo):
    """{path of an __init__.py: [the names it imports from modules outside its own folder]}, for the package's
    folders."""
    out = {}
    root = os.path.join(repo, "pycosmolike")
    for folder, _, files in os.walk(root):
        if "__init__.py" not in files or folder == root:
            continue
        own = "pycosmolike." + os.path.relpath(folder, root).replace(os.sep, ".")
        path = os.path.join(folder, "__init__.py")
        for node in ast.parse(open(path).read(), path).body:
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 \
                    and node.module.startswith("pycosmolike") \
                    and not (node.module == own or node.module.startswith(own + ".")):
                out.setdefault(os.path.relpath(path, repo), []).extend(a.asname or a.name for a in node.names)
    return out


def shadowing_stubs(repo):
    """[(path, name)] of the stubs of `_translated/` named as a function of `kernels/`."""
    kernels = set()
    for f in os.listdir(os.path.join(repo, "pycosmolike", "kernels")):
        if f.endswith(".py"):
            path = os.path.join(repo, "pycosmolike", "kernels", f)
            kernels |= {n.name for n in ast.parse(open(path).read(), path).body if isinstance(n, ast.FunctionDef)}
    out = []
    for root, _, files in os.walk(os.path.join(repo, "pycosmolike", "_translated")):
        for f in sorted(files):
            if f.endswith(".py"):
                path = os.path.join(root, f)
                for n in ast.parse(open(path).read(), path).body:
                    body = [b for b in getattr(n, "body", []) if not (isinstance(b, ast.Expr)
                                                                       and isinstance(b.value, ast.Constant))]
                    if isinstance(n, ast.FunctionDef) and n.name in kernels and len(body) == 1 \
                            and isinstance(body[0], ast.Raise) and "NotImplementedError" in ast.unparse(body[0]):
                        out.append((os.path.relpath(path, repo), n.name))
    return out


def main(repo):
    allowed = set(sys.stdlib_module_names) | DEPENDENCIES | {"pycosmolike"}
    bad = []
    n = 0
    for folder in ("tests", "examples", "dev"):
        for root, _, files in os.walk(os.path.join(repo, folder)):
            for f in sorted(files):
                if not f.endswith(".py"):
                    continue
                path = os.path.join(root, f)
                rel = os.path.relpath(path, repo)
                tree = ast.parse(open(path).read(), path)
                n += 1
                ok = allowed | {"tests": TEST_INPUTS | COMPARED, "dev": INDEPENDENT}.get(folder, set())
                bad += [f"{rel}:{line}: import {m}" for line, m in imports(tree) if m not in ok]
                bad += [f"{rel}:{line}: tests/ put on sys.path" for line in path_changes(tree, "tests")]
    for root, _, files in os.walk(os.path.join(repo, "pycosmolike")):
        for f in sorted(files):
            if f.endswith(".py"):
                path = os.path.join(root, f)
                bad += [f"{os.path.relpath(path, repo)}:{line}: the package changes sys.path"
                        for line in path_changes(ast.parse(open(path).read(), path))]
    texts = [os.path.join(repo, f) for f in ("README.md", "pyproject.toml")]
    for folder in ("pycosmolike", "tests", "examples", "dev", "docs"):
        for root, _, files in os.walk(os.path.join(repo, folder)):
            texts += [os.path.join(root, f) for f in sorted(files) if f.endswith((".py", ".sh", ".md"))]
    bad += [f"pycosmolike: {name} names {', '.join(modules)}"
            for name, modules in sorted(shared_aliases(repo).items())]
    bad += [f"{path}: gives {', '.join(names)}, defined outside its folder"
            for path, names in sorted(foreign_names(repo).items())]
    bad += [f"{path}: the stub {name} has the name of a kernel of kernels/" for path, name in shadowing_stubs(repo)]
    accel = accel_names(repo)
    for path in texts:
        for i, text in enumerate(open(path).read().split("\n"), 1):
            bad += [f"{os.path.relpath(path, repo)}:{i}: names {v}"
                    for v in sorted(set(re.findall(r"PYCOSMOLIKE_[A-Z_]+", text)) - VARIABLES)]
            bad += [f"{os.path.relpath(path, repo)}:{i}: accel.{v} is not a name of support/accel.py"
                    for v in sorted(set(re.findall(r"(?<![\w./])accel\.([A-Za-z_]\w*)", text)) - accel - {"py"})]
    print(f"{n} scripts read")
    for b in bad:
        print(" ", b)
    print("PASS" if not bad else f"FAILED: {len(bad)} imports, path changes, variables outside the list, or names of "
          "another module's")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
