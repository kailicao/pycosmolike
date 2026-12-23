"""Every relative link of the documents leads to a file or a folder of the repository, as GitHub resolves it.

Reads the Markdown files (code blocks aside), resolves each link's path from the folder of the file that holds it,
case included, against the files git tracks or would add (so a file git ignores fails; in an exported copy, against
every file there), and checks a `#heading` against the headings of the Markdown file it names. It also counts the
paths still written in backticks alone that are files of the repository, which `--strict` lists as failures.

Usage: python dev/doc_links.py <repo> [--strict]   (needs no inputs; prints PASS or the failures; exit status 1 on one)
"""
import os
import posixpath
import re
import subprocess
import sys

LINK = re.compile(r"\]\(([^)\s]+)\)")
FENCE = re.compile(r"^```.*?^```", re.M | re.S)
BARE = re.compile(r"(?<!\[)`([\w./-]+/[\w./-]*|[\w-]+\.(?:md|py|sh|ipynb|json|toml|cff))`(?!\])")


def anchor(heading: str) -> str:
    """The anchor GitHub gives a heading: lowercase, punctuation dropped, spaces to hyphens."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower().replace("`", "")).replace(" ", "-")


def repository_files(repo: str) -> set:
    """The files of the repository, or, where git does not know the folder (an exported copy), every file in it."""
    listed = subprocess.run(["git", "-C", repo, "ls-files", "--cached", "--others", "--exclude-standard"],
                            capture_output=True, text=True)
    files = {f for f in listed.stdout.split("\n") if f}
    if listed.returncode == 0 and "README.md" in files:
        return files
    return {posixpath.normpath(os.path.relpath(os.path.join(folder, name), repo))
            for folder, _, names in os.walk(repo) for name in names}


def main(repo: str, strict: bool) -> int:
    files = repository_files(repo)
    folders = {posixpath.dirname(f) for f in files}
    folders |= {"/".join(d.split("/")[:n]) for d in folders for n in range(1, d.count("/") + 1)}
    text = {f: FENCE.sub("", open(posixpath.join(repo, f), encoding="utf-8").read())
            for f in files if f.endswith(".md")}
    bad, bare, count = [], [], 0
    for f, body in sorted(text.items()):
        here = posixpath.dirname(f)
        for target in LINK.findall(body):
            if re.match(r"[a-z]+:", target):
                continue
            count += 1
            path, _, fragment = target.partition("#")
            full = posixpath.normpath(posixpath.join(here, path)) if path else f
            if full not in files and full not in folders and full != ".":
                bad.append(f"{f}: {target}")
            elif fragment and full in text:
                if fragment not in {anchor(h) for h in re.findall(r"^#+ (.*)$", text[full], re.M)}:
                    bad.append(f"{f}: {target} (no such heading)")
        for path in BARE.findall(body):
            if path in files or (path.strip("/") and path.rstrip("/") in folders):
                bare.append(f"{f}: {path}")
    print(f"{count} relative links in {len(text)} files; {len(bare)} paths of the repository in backticks alone")
    for line in bad:
        print("  BROKEN", line)
    if strict:
        print("\n".join("  NOT A LINK " + line for line in bare))
    fail = bool(bad) or (strict and bool(bare))
    print("FAIL" if fail else "PASS")
    return int(fail)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], "--strict" in sys.argv))
