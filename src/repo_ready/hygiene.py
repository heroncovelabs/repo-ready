"""Deterministic repository hygiene scan for files that should not be committed.

``scan_repo_hygiene`` walks every file under a repository root (skipping any
``.git`` directory) and reports findings for:

- ``env_file``: a ``.env`` or ``.env.<name>`` file, other than templates such
  as ``.env.example``;
- ``private_key``: a line holding a ``-----BEGIN ... PRIVATE KEY-----``
  header;
- ``large_file``: a file larger than ``max_file_bytes``;
- ``missing_gitignore``: no ``.gitignore`` file at the repository root.

Symbolic links are never followed or read.  Oversized files are reported but
not scanned for key headers, so a scan reads at most ``max_file_bytes`` per
file.  Findings name only the path and line number, never the matched line,
so secrets are not echoed back.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

ENV_FILE = "env_file"
PRIVATE_KEY = "private_key"
LARGE_FILE = "large_file"
MISSING_GITIGNORE = "missing_gitignore"

DEFAULT_MAX_FILE_BYTES = 5_000_000

_ENV_TEMPLATE_SUFFIXES = frozenset({"example", "sample", "template", "dist"})
_PRIVATE_KEY_RE = re.compile(rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")


def scan_repo_hygiene(
    root: str | os.PathLike[str], *, max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
) -> dict:
    """Scan ``root`` and return ``{"passed": bool, "findings": list[dict]}``.

    Each finding is a dict with ``rule``, ``path`` (POSIX path relative to
    ``root``), ``line`` (1-based, or ``None`` for whole-file findings) and
    ``message``.  Findings are sorted by path, line and rule, and ``passed``
    is true only when there are none.  Raises ``ValueError`` for a negative
    or non-integer ``max_file_bytes`` and ``NotADirectoryError`` when
    ``root`` is not a directory.
    """
    if isinstance(max_file_bytes, bool) or not isinstance(max_file_bytes, int):
        raise ValueError("max_file_bytes must be an integer")
    if max_file_bytes < 0:
        raise ValueError("max_file_bytes must not be negative")
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError("root must be an existing directory")

    findings: list[dict] = []
    if not (base / ".gitignore").is_file():
        findings.append(
            _finding(MISSING_GITIGNORE, ".gitignore", None, "repository has no .gitignore")
        )

    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [name for name in dirnames if name != ".git"]
        for name in filenames:
            path = Path(dirpath, name)
            if path.is_symlink() or not path.is_file():
                continue
            relpath = path.relative_to(base).as_posix()
            if _is_env_file(name):
                findings.append(
                    _finding(ENV_FILE, relpath, None, "environment file should not be committed")
                )
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size > max_file_bytes:
                findings.append(
                    _finding(
                        LARGE_FILE,
                        relpath,
                        None,
                        f"file is {size} bytes, exceeding the {max_file_bytes} byte limit",
                    )
                )
                continue
            for line in _private_key_lines(path):
                findings.append(
                    _finding(PRIVATE_KEY, relpath, line, "private key header found")
                )

    findings.sort(key=lambda f: (f["path"], f["line"] or 0, f["rule"]))
    return {"passed": not findings, "findings": findings}


def _finding(rule: str, path: str, line: int | None, message: str) -> dict:
    return {"rule": rule, "path": path, "line": line, "message": message}


def _is_env_file(name: str) -> bool:
    if name == ".env":
        return True
    if not name.startswith(".env."):
        return False
    return name.rsplit(".", 1)[-1].lower() not in _ENV_TEMPLATE_SUFFIXES


def _private_key_lines(path: Path) -> list[int]:
    """Return the 1-based numbers of lines holding a private key header."""
    try:
        with path.open("rb") as handle:
            return [
                number
                for number, line in enumerate(handle, start=1)
                if _PRIVATE_KEY_RE.search(line)
            ]
    except OSError:
        return []
