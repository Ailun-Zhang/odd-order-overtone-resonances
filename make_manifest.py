"""Write or check MANIFEST.sha256: the SHA-256 of every file of this package (paths relative to this folder).

Usage:
  python -I make_manifest.py           write MANIFEST.sha256 (format of `sha256sum`: "<hash>  <path>")
  python -I make_manifest.py --check   verify the files against MANIFEST.sha256 and report missing or extra files

The manifest lists the files of the repository. It leaves out itself, Git metadata (.git/) and the local files that
.gitignore lists: virtual environments, caches, LaTeX build files, and files of operating systems and editors. A
folder that holds a pyvenv.cfg is a virtual environment whatever its name. The check therefore passes with a .venv/
in this folder, as created by the Quick start of the README; any other file that is not listed is reported as extra.
Equivalent check of the listed files with coreutils, from this folder:  sha256sum -c MANIFEST.sha256
"""
import fnmatch
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "MANIFEST.sha256"

# The patterns of .gitignore, plus .git itself. Keep the two files in step.
SKIP_DIRS = ("external_data", "generated", ".git", "__pycache__", ".pycache", ".venv", "venv", "env", ".ipynb_checkpoints", "*.egg-info",
             ".mplconfig", ".tmp", "$RECYCLE.BIN", ".vscode", ".idea")
SKIP_FILES = ("*.so", "*.dll", "*.py[cod]",
              "*.aux", "*.bbl", "*.bcf", "*.blg", "*.fdb_latexmk", "*.fls", "*.lof", "*.lot", "*.nav", "*.out",
              "*.run.xml", "*.snm", "*.synctex.gz", "*.synctex(busy)", "*.toc", "*.vrb", "*.xdv",
              ".DS_Store", "._*", "Thumbs.db", "ehthumbs.db", "desktop.ini", "*~", "*.swp")


def matches(name, patterns):
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def files():
    ignored = {line[1:] for line in (ROOT / ".gitignore").read_text(encoding="utf8").splitlines() if line.startswith("/")}
    found = []
    for folder, dirs, names in os.walk(ROOT):
        folder = Path(folder)
        dirs[:] = [d for d in dirs if not matches(d, SKIP_DIRS) and not (folder / d / "pyvenv.cfg").is_file()]
        for name in names:
            p = folder / name
            if p.relative_to(ROOT).as_posix() not in ignored and p.is_file() and p != MANIFEST and not matches(name, SKIP_FILES):
                found.append((p.relative_to(ROOT).as_posix(), p))
    return sorted(found)


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if "--check" in sys.argv:
        listed = {}
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            h, rel = line.split("  ", 1)
            listed[rel] = h
        present = dict(files())
        bad = [r for r, h in listed.items() if r in present and digest(present[r]) != h]
        missing = sorted(set(listed) - set(present))
        extra = sorted(set(present) - set(listed))
        print(f"{len(listed)} listed, {len(bad)} changed, {len(missing)} missing, {len(extra)} extra")
        for label, items in (("changed", bad), ("missing", missing), ("extra", extra)):
            for r in items:
                print(f"  {label}: {r}")
        sys.exit(0 if not (bad or missing or extra) else 1)
    lines = [f"{digest(p)}  {rel}" for rel, p in files()]
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {MANIFEST.name}: {len(lines)} files")


if __name__ == "__main__":
    main()
