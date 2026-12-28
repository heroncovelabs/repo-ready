"""Unified diff summary (variant d28b-195): added/removed counts per path and extension.

Stdlib only.  Input is validated strictly: anything that is not recognised as
valid unified-diff syntax raises :class:`DiffSummaryError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["DiffSummaryError", "FileStat", "ExtensionStat", "DiffSummary", "summarize_diff", "extension_of"]

_HUNK_RE = re.compile(r"^@@ -\d+(?:,(?P<old>\d+))? \+\d+(?:,(?P<new>\d+))? @@(?: .*)?$")
_DEV_NULL = "/dev/null"


class DiffSummaryError(ValueError):
    """Raised when the diff text is malformed."""


@dataclass(frozen=True)
class FileStat:
    path: str
    added: int
    removed: int


@dataclass(frozen=True)
class ExtensionStat:
    extension: str
    files: int
    added: int
    removed: int


@dataclass(frozen=True)
class DiffSummary:
    files: tuple[FileStat, ...]
    extensions: tuple[ExtensionStat, ...]
    total_added: int
    total_removed: int


def extension_of(path: str) -> str:
    """Lower-case extension including the dot, or '' (dotfiles have none)."""
    if not isinstance(path, str):
        raise TypeError("path must be a str")
    name = path.rsplit("/", 1)[-1]
    idx = name.rfind(".")
    if idx <= 0 or idx == len(name) - 1:
        return ""
    return name[idx:].lower()


def _clean_path(raw: str, lineno: int, strip_prefix: str) -> str | None:
    raw = raw.split("\t", 1)[0]
    if raw == _DEV_NULL:
        return None
    if not raw or raw != raw.strip():
        raise DiffSummaryError(f"line {lineno}: invalid path {raw!r}")
    if raw.startswith(strip_prefix):
        raw = raw[len(strip_prefix):]
    if not raw or raw.startswith("/") or "\\" in raw or "\0" in raw:
        raise DiffSummaryError(f"line {lineno}: invalid path {raw!r}")
    if any(part in ("", ".", "..") for part in raw.split("/")):
        raise DiffSummaryError(f"line {lineno}: invalid path {raw!r}")
    return raw


def summarize_diff(diff_text: str) -> DiffSummary:
    """Parse a unified diff and return deterministic per-path/extension counts."""
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a str")
    lines = diff_text.splitlines()
    stats: dict[str, list[int]] = {}
    current: list[int] | None = None
    old_left = new_left = 0
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        lineno = i + 1
        if old_left or new_left:
            if line.startswith("+"):
                new_left -= 1
                current[0] += 1  # type: ignore[index]
            elif line.startswith("-"):
                old_left -= 1
                current[1] += 1  # type: ignore[index]
            elif line.startswith(" ") or line == "":
                old_left -= 1
                new_left -= 1
            elif line.startswith("\\"):
                pass
            else:
                raise DiffSummaryError(f"line {lineno}: unexpected line inside hunk")
            if old_left < 0 or new_left < 0:
                raise DiffSummaryError(f"line {lineno}: hunk longer than its header")
            i += 1
            continue
        if line.startswith("\\"):
            i += 1
            continue
        if line.startswith("--- "):
            if i + 1 >= n or not lines[i + 1].startswith("+++ "):
                raise DiffSummaryError(f"line {lineno}: '---' header without '+++' header")
            old = _clean_path(line[4:], lineno, "a/")
            new = _clean_path(lines[i + 1][4:], lineno + 1, "b/")
            path = new if new is not None else old
            if path is None:
                raise DiffSummaryError(f"line {lineno}: both sides are /dev/null")
            current = stats.setdefault(path, [0, 0])
            i += 2
            continue
        if line.startswith("@@"):
            m = _HUNK_RE.match(line)
            if m is None:
                raise DiffSummaryError(f"line {lineno}: malformed hunk header")
            if current is None:
                raise DiffSummaryError(f"line {lineno}: hunk before file header")
            old_left = int(m.group("old") or 1) if m.group("old") != "0" else 0
            new_left = int(m.group("new") or 1) if m.group("new") != "0" else 0
            i += 1
            continue
        if line.startswith("+++ "):
            raise DiffSummaryError(f"line {lineno}: '+++' header without '---' header")
        # Other git metadata / free text between sections is only accepted
        # when it is a recognised header line.
        if line.startswith(("diff ", "index ", "old mode ", "new mode ", "new file mode ",
                            "deleted file mode ", "similarity index ", "rename from ",
                            "rename to ", "copy from ", "copy to ", "Binary files ")) or line == "":
            current = None if line.startswith("diff ") else current
            i += 1
            continue
        raise DiffSummaryError(f"line {lineno}: unrecognised line")
    if old_left or new_left:
        raise DiffSummaryError("diff ends inside a hunk")

    files = tuple(FileStat(p, a, r) for p, (a, r) in sorted(stats.items()))
    ext: dict[str, list[int]] = {}
    for f in files:
        e = ext.setdefault(extension_of(f.path), [0, 0, 0])
        e[0] += 1
        e[1] += f.added
        e[2] += f.removed
    extensions = tuple(ExtensionStat(k, v[0], v[1], v[2]) for k, v in sorted(ext.items()))
    return DiffSummary(
        files=files,
        extensions=extensions,
        total_added=sum(f.added for f in files),
        total_removed=sum(f.removed for f in files),
    )
