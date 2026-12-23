"""Count per-file added/deleted lines and renames from a unified git diff."""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["DiffParseError", "FileStat", "DiffTotals", "parse_diff", "totals"]


class DiffParseError(ValueError):
    """Raised when the diff text is invalid or malformed."""


@dataclass(frozen=True)
class FileStat:
    path: str
    old_path: str
    added: int
    deleted: int
    renamed: bool
    binary: bool = False


@dataclass(frozen=True)
class DiffTotals:
    files: int
    added: int
    deleted: int
    renamed: int


_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_META = (
    "index ",
    "old mode ",
    "new mode ",
    "deleted file mode ",
    "new file mode ",
    "similarity index ",
    "dissimilarity index ",
    "copy from ",
    "copy to ",
    "--- ",
    "+++ ",
)


def _split_header(rest: str) -> tuple[str, str]:
    if not rest.startswith("a/"):
        raise DiffParseError(f"malformed diff header: {rest!r}")
    body = rest[2:]
    candidates = [i for i in range(len(body)) if body.startswith(" b/", i)]
    if not candidates:
        raise DiffParseError(f"malformed diff header: {rest!r}")
    for i in candidates:
        if body[:i] == body[i + 3 :]:
            return body[:i], body[i + 3 :]
    i = candidates[0]
    old, new = body[:i], body[i + 3 :]
    if not old or not new:
        raise DiffParseError(f"malformed diff header: {rest!r}")
    return old, new


def parse_diff(text: str) -> list[FileStat]:
    """Parse a unified git diff into per-file stats, in diff order."""
    if not isinstance(text, str):
        raise DiffParseError("diff text must be a str")
    if not text.strip():
        raise DiffParseError("diff text is empty")
    lines = text.splitlines()
    result: list[FileStat] = []
    cur: dict | None = None
    old_left = new_left = 0
    in_binary_patch = False

    def close() -> None:
        nonlocal cur
        if cur is None:
            return
        if old_left or new_left:
            raise DiffParseError(f"truncated hunk in {cur['path']!r}")
        renamed = cur["rename_from"] is not None or cur["rename_to"] is not None
        if renamed and (cur["rename_from"] is None or cur["rename_to"] is None):
            raise DiffParseError(f"incomplete rename in {cur['path']!r}")
        old, new = cur["old"], cur["new"]
        if renamed:
            old, new = cur["rename_from"], cur["rename_to"]
        result.append(
            FileStat(new, old, cur["added"], cur["deleted"], renamed, cur["binary"])
        )
        cur = None

    for n, line in enumerate(lines, 1):
        if old_left > 0 or new_left > 0:
            if line.startswith("+") and new_left > 0:
                cur["added"] += 1
                new_left -= 1
            elif line.startswith("-") and old_left > 0:
                cur["deleted"] += 1
                old_left -= 1
            elif (line.startswith(" ") or line == "") and old_left > 0 and new_left > 0:
                old_left -= 1
                new_left -= 1
            elif line.startswith("\\"):
                pass
            else:
                raise DiffParseError(f"line {n}: unexpected line inside hunk")
            continue
        if line.startswith("\\"):
            continue
        if line.startswith("diff --git "):
            close()
            in_binary_patch = False
            old, new = _split_header(line[len("diff --git ") :])
            cur = {
                "path": new, "old": old, "new": new, "added": 0, "deleted": 0,
                "rename_from": None, "rename_to": None, "binary": False,
            }
            continue
        if cur is None:
            raise DiffParseError(f"line {n}: content before first 'diff --git'")
        if in_binary_patch:
            continue
        m = _HUNK.match(line)
        if m:
            old_left = int(m.group(1)) if m.group(1) is not None else 1
            new_left = int(m.group(2)) if m.group(2) is not None else 1
        elif line.startswith("rename from "):
            cur["rename_from"] = line[len("rename from ") :]
        elif line.startswith("rename to "):
            cur["rename_to"] = line[len("rename to ") :]
        elif line.startswith("Binary files ") and line.endswith(" differ"):
            cur["binary"] = True
        elif line == "GIT binary patch":
            cur["binary"] = True
            in_binary_patch = True
        elif line.startswith(_META):
            pass
        else:
            raise DiffParseError(f"line {n}: unrecognised line {line!r}")
    close()
    if not result:
        raise DiffParseError("no file diffs found")
    return result


def totals(stats: list[FileStat]) -> DiffTotals:
    """Aggregate per-file stats."""
    return DiffTotals(
        files=len(stats),
        added=sum(s.added for s in stats),
        deleted=sum(s.deleted for s in stats),
        renamed=sum(1 for s in stats if s.renamed),
    )
