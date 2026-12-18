"""Generate a ``git apply``-ready unified diff that fixes common readiness gaps.

Nothing is written to disk: files are only read, and the result is a patch the
caller can review, post on a pull request or pipe into ``git apply``.

Fixes are only proposed for Python projects, detected from ``pyproject.toml``,
``setup.py``, ``setup.cfg`` or ``requirements.txt`` at the root, or a root
``tests/`` directory.  They are generated in this fixed order:

- ``pytest-config``: when no pytest configuration exists (``pytest.ini``,
  ``.pytest.ini``, ``[tool.pytest]`` or ``[tool.pytest.ini_options]`` in
  ``pyproject.toml``, ``[pytest]`` in ``tox.ini`` or ``[tool:pytest]`` in
  ``setup.cfg``), append a ``[tool.pytest.ini_options]`` table to
  ``pyproject.toml``, or create ``pytest.ini`` when there is no ``pyproject.toml``.
- ``gitignore-cache``: append the cache entries of :data:`CACHE_PATTERNS` that
  ``.gitignore`` does not cover, creating the file when it is missing.  A line
  covers a pattern when equal after dropping a leading ``/`` or ``**/`` and an
  optional trailing ``/``; the last matching line wins, so ``!`` un-ignores.
- ``lockfile-pinning-notes``: in every root ``requirements*.txt``, insert
  :data:`PIN_NOTE` above each requirement that is not pinned with ``==`` or
  ``===``.  Already-annotated requirements are left alone.

Existing line endings (LF or CRLF) are preserved, a missing final newline is
reported with git's ``\\ No newline at end of file`` marker, and running the
generator on a patched tree yields an empty patch.  Only the Python standard
library is used and the output is fully deterministic.
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path

__all__ = [
    "CACHE_PATTERNS",
    "FIX_IDS",
    "GITIGNORE_HEADER",
    "PIN_NOTE",
    "build_autofix_patch",
    "render_file_diff",
]

FIX_IDS: tuple[str, ...] = ("pytest-config", "gitignore-cache", "lockfile-pinning-notes")

CACHE_PATTERNS: tuple[str, ...] = ("__pycache__/", "*.py[cod]", ".pytest_cache/", ".mypy_cache/", ".ruff_cache/")

GITIGNORE_HEADER = "# Python caches (added by repo-ready autofix)"

PIN_NOTE = "# repo-ready: pin this requirement with == (or use a hashed lockfile) for reproducible installs"

_PYTHON_MARKERS: tuple[str, ...] = ("pyproject.toml", "setup.py", "setup.cfg", "requirements.txt")

# File name -> section headers that hold pytest configuration (None: any content).
_PYTEST_CONFIGS: dict[str, tuple[str, ...] | None] = {
    "pytest.ini": None,
    ".pytest.ini": None,
    "pyproject.toml": ("[tool.pytest]", "[tool.pytest.ini_options]"),
    "tox.ini": ("[pytest]",),
    "setup.cfg": ("[tool:pytest]",),
}

_PINNED = re.compile(r"===?")
_NO_NEWLINE = "\\ No newline at end of file\n"


def render_file_diff(path: str, old: str | None, new: str) -> str:
    """Return a git-style unified diff turning ``old`` into ``new`` for ``path``.

    ``old`` is ``None`` for a file that does not exist yet.  Returns an empty
    string when nothing changes.
    """
    if old == new:
        return ""
    old_lines = [] if old is None else old.splitlines(keepends=True)
    new_lines = new.splitlines(keepends=True)
    header = [f"diff --git a/{path} b/{path}\n"]
    if old is None:
        header.append("new file mode 100644\n")
    hunks = difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile="/dev/null" if old is None else f"a/{path}",
        tofile=f"b/{path}",
        lineterm="\n",
    )
    body = [line if line.endswith("\n") else f"{line}\n{_NO_NEWLINE}" for line in hunks]
    return "".join(header + body)


def _read(path: Path) -> str | None:
    """Return the file text with line endings untouched, or ``None`` if unusable."""
    if not path.is_file():
        return None
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return None


def _newline(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def _append(text: str, lines: list[str]) -> str:
    """Append ``lines`` to ``text`` with its line ending, separated by a blank line."""
    eol = _newline(text)
    if text and not text.endswith("\n"):
        text += eol
    if text.strip():
        text += eol
    return text + "".join(line + eol for line in lines)


def _has_section(text: str, headers: tuple[str, ...]) -> bool:
    return any(line.strip() in headers for line in text.splitlines())


def _is_python_project(root: Path) -> bool:
    return any((root / marker).is_file() for marker in _PYTHON_MARKERS) or (root / "tests").is_dir()


def _pytest_config_fix(root: Path) -> tuple[str, str | None, str] | None:
    for name, headers in _PYTEST_CONFIGS.items():
        if headers is None and (root / name).exists():
            return None
        text = _read(root / name)
        if headers is not None and text is not None and _has_section(text, headers):
            return None
    has_tests = (root / "tests").is_dir()
    pyproject = _read(root / "pyproject.toml")
    if pyproject is not None:
        table = ["[tool.pytest.ini_options]", 'addopts = "-ra"']
        if has_tests:
            table.append('testpaths = ["tests"]')
        return "pyproject.toml", pyproject, _append(pyproject, table)
    if (root / "pyproject.toml").exists():
        return None  # present but unreadable: do not shadow it with pytest.ini
    ini = ["[pytest]", "addopts = -ra"]
    if has_tests:
        ini.append("testpaths = tests")
    return "pytest.ini", None, _append("", ini)


def _covers(rule: str, pattern: str) -> bool:
    for prefix in ("**/", "/"):
        if rule.startswith(prefix):
            rule = rule[len(prefix) :]
            break
    if rule.endswith("/") and not pattern.endswith("/"):
        return False  # a directory-only rule never covers a file pattern
    return rule.rstrip("/") == pattern.rstrip("/")


def _is_ignored(rules: list[str], pattern: str) -> bool:
    ignored = False
    for rule in rules:
        negated = rule.startswith("!")
        if _covers(rule[1:] if negated else rule, pattern):
            ignored = not negated
    return ignored


def _gitignore_fix(root: Path) -> tuple[str, str | None, str] | None:
    path = root / ".gitignore"
    text = _read(path)
    if text is None and path.exists():
        return None
    stripped = (line.strip() for line in (text or "").splitlines())
    rules = [line for line in stripped if line and not line.startswith("#")]
    missing = [pattern for pattern in CACHE_PATTERNS if not _is_ignored(rules, pattern)]
    if not missing:
        return None
    return ".gitignore", text, _append(text or "", [GITIGNORE_HEADER, *missing])


def _is_unpinned(line: str) -> bool:
    """Whether a requirements line names a requirement without an exact pin."""
    spec = line.split(" #", 1)[0].split(";", 1)[0].strip().rstrip("\\").strip()
    if not spec or spec.startswith(("#", "-")):
        return False
    return _PINNED.search(spec) is None


def _annotate_requirements(text: str) -> str:
    eol = _newline(text)
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    continued = False
    for line in lines:
        body = line.rstrip("\r\n")
        previous = out[-1].strip() if out else ""
        if not continued and _is_unpinned(body) and previous != PIN_NOTE:
            indent = body[: len(body) - len(body.lstrip())]
            out.append(indent + PIN_NOTE + eol)
        out.append(line)
        continued = body.rstrip().endswith("\\")
    return "".join(out)


def _requirements_fixes(root: Path) -> list[tuple[str, str | None, str]]:
    fixes = []
    for path in sorted(root.glob("requirements*.txt")):
        text = _read(path)
        if text is None:
            continue
        annotated = _annotate_requirements(text)
        if annotated != text:
            fixes.append((path.name, text, annotated))
    return fixes


def build_autofix_patch(root: str | Path) -> dict:
    """Build an autofix patch for the repository at ``root`` without writing to it.

    Returns a dict with:

    - ``fixes``: one entry per changed file, in :data:`FIX_IDS` order, with
      ``id``, ``path``, ``created`` (whether the file is new) and ``diff``
    - ``patch``: the concatenated diffs, ready for ``git apply`` (empty when
      nothing needs fixing)
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    changes: list[tuple[str, tuple[str, str | None, str]]] = []
    if _is_python_project(root):
        for fix_id, change in (
            ("pytest-config", _pytest_config_fix(root)),
            ("gitignore-cache", _gitignore_fix(root)),
        ):
            if change is not None:
                changes.append((fix_id, change))
        changes.extend(("lockfile-pinning-notes", change) for change in _requirements_fixes(root))

    fixes = [
        {"id": fix_id, "path": path, "created": old is None, "diff": render_file_diff(path, old, new)}
        for fix_id, (path, old, new) in changes
    ]
    return {"fixes": fixes, "patch": "".join(fix["diff"] for fix in fixes)}
