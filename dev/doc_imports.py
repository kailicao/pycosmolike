"""Every import of the package written in the documents and the docstrings works, and every name of it written in
backticks (`pycosmolike.forecast.roman_dc1_settings`) exists, so that a reader who copies one is not stopped.

Reads README.md, the Markdown of docs/, tests/, and dev/, and the text of every .py file of pycosmolike/, tests/,
examples/, and dev/ (its comments and docstrings included). A name that needs an optional dependency missing here
is listed as skipped, not failed.
Usage: python dev/doc_imports.py <repo>   (needs no inputs; prints PASS or the failures; exit status 1 on a failure)"""
import importlib
import os
import re
import sys

repo = sys.argv[1]
sys.path.insert(0, repo)
FROM = re.compile(r"from (pycosmolike(?:\.\w+)*) import (\w+(?:, *\w+)*)")
DOTTED = re.compile(r"`(pycosmolike(?:\.\w+)+)[`(]")


def resolve(dotted: str):
    """The object a dotted name stands for: the longest prefix that imports as a module, then attributes."""
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ModuleNotFoundError as e:
            if e.name and not e.name.startswith("pycosmolike"):
                raise
            continue
        for p in parts[i:]:
            obj = getattr(obj, p)
        return obj
    raise ModuleNotFoundError(dotted)


texts = [os.path.join(repo, "README.md")]
for folder in ("pycosmolike", "tests", "examples", "dev", "docs"):
    for root, _, files in os.walk(os.path.join(repo, folder)):
        texts += [os.path.join(root, f) for f in sorted(files) if f.endswith((".py", ".md"))]
seen, bad, skipped = {}, [], set()
for path in texts:
    if not os.path.exists(path):
        continue
    for i, line in enumerate(open(path).read().split("\n"), 1):
        names = [f"{m.group(1)}.{n.strip()}" for m in FROM.finditer(line) for n in m.group(2).split(",")]
        names += DOTTED.findall(line)
        for name in names:
            seen.setdefault(name, f"{os.path.relpath(path, repo)}:{i}")
for name, where in sorted(seen.items(), key=lambda x: x[1]):
    try:
        resolve(name)
    except ModuleNotFoundError as e:
        if e.name and not e.name.startswith("pycosmolike"):
            skipped.add(f"{name} (needs {e.name})")
        else:
            bad.append(f"{where}: {name}: {e}")
    except (ImportError, AttributeError) as e:
        bad.append(f"{where}: {name}: {e}")
print(f"{len(seen)} names read in {len(texts)} files")
for s in sorted(skipped):
    print("  skipped:", s)
for b in bad:
    print(" ", b)
print("PASS" if not bad else f"FAILED: {len(bad)} names that do not import")
sys.exit(1 if bad else 0)
