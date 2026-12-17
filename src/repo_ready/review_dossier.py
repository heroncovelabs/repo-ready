"""Deterministic review dossier for a unified diff and a test-run summary.

``build_review_dossier`` condenses a Git-style unified diff and a mapping of
test counts into a JSON-friendly dict of changed files, line churn, risk flags,
and test counts.  ``render_dossier_markdown`` renders that dict as Markdown for
reviewers.

Only paths and counts are recorded: diff line contents and unrecognized
``test_summary`` keys never reach the dossier, so secrets in a patch or a test
report cannot leak through it.  Unsafe paths (absolute or escaping the
repository) are dropped.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .models import repo_path
from .pr_comment import escape_cell

DEFAULT_RISK_PATH_PREFIXES = ("deploy/", "auth/", "security/")
TEST_COUNT_KEYS = ("passed", "failed", "skipped", "errors")

FLAG_IMMUTABLE = "immutable_path"
FLAG_RISK_PATH = "risk_path"
FLAG_DELETED = "deleted_file"
FLAG_BINARY = "binary_file"
FLAG_TESTS_FAILING = "tests_failing"
FLAG_NO_TESTS = "no_tests"

_DIFF_GIT_PREFIX = "diff --git "
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -\d+(?:,(?P<old>\d+))? \+\d+(?:,(?P<new>\d+))? @@")
_QUOTED = r'"(?:[^"\\]|\\.)*"'
_QUOTED_RE = re.compile(_QUOTED)
_GIT_HEADER_RE = re.compile(rf"({_QUOTED}|\S+) ({_QUOTED}|\S+)")
_ESCAPE_RE = re.compile(rb"\\([0-7]{1,3}|.)", re.DOTALL)
_C_ESCAPES = {
    b"a": b"\a",
    b"b": b"\b",
    b"t": b"\t",
    b"n": b"\n",
    b"v": b"\v",
    b"f": b"\f",
    b"r": b"\r",
}


@dataclass
class _FileDiff:
    """Metadata and line counts for one file section of a diff."""

    old_path: str | None = None
    new_path: str | None = None
    added: bool = False
    deleted: bool = False
    copied: bool = False
    binary: bool = False
    saw_old_header: bool = False
    saw_hunk: bool = False
    additions: int = 0
    deletions: int = 0


def build_review_dossier(
    diff_text: str,
    test_summary: Mapping[str, Any],
    *,
    immutable_paths: Sequence[str] = (),
    risk_path_prefixes: Sequence[str] = DEFAULT_RISK_PATH_PREFIXES,
) -> dict:
    """Summarize ``diff_text`` and ``test_summary`` into a review dossier.

    The returned dict has four keys:

    * ``files``: one entry per changed path, sorted by path, with ``path``,
      ``old_path`` (``None`` unless renamed or copied), ``status``
      (``added``/``modified``/``deleted``/``renamed``/``copied``),
      ``additions``, ``deletions``, ``churn``, ``binary`` and sorted ``flags``.
    * ``totals``: ``files``, ``additions``, ``deletions`` and ``churn``.
    * ``risk_flags``: dicts with ``code``, ``path`` (``""`` for test-level
      flags) and ``message``, sorted by path then code.
    * ``tests``: non-negative ints for ``passed``, ``failed``, ``skipped``,
      ``errors`` and ``total``.

    A path is immutable when it equals an entry of ``immutable_paths`` or lies
    under it as a directory; it is risky when it starts with one of
    ``risk_path_prefixes``.  Malformed test counts (negative, non-numeric,
    booleans) count as zero and ``total`` is never below the sum of the parts.

    Raises ``TypeError`` when ``diff_text`` is not a string or
    ``test_summary`` is not a mapping.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")
    if not isinstance(test_summary, Mapping):
        raise TypeError("test_summary must be a mapping")

    immutable = _normalize_immutable(immutable_paths)
    prefixes = _normalize_prefixes(risk_path_prefixes)

    files: dict[str, dict[str, Any]] = {}
    for section in _parse_sections(diff_text):
        entry = _file_entry(section)
        if entry is None:
            continue
        previous = files.get(entry["path"])
        if previous is None:
            files[entry["path"]] = entry
        else:
            previous["additions"] += entry["additions"]
            previous["deletions"] += entry["deletions"]
            previous["binary"] = previous["binary"] or entry["binary"]

    risk_flags: list[dict[str, str]] = []
    for entry in files.values():
        entry["churn"] = entry["additions"] + entry["deletions"]
        flags = _file_flags(entry, immutable, prefixes)
        entry["flags"] = sorted(flags)
        risk_flags += [
            {"code": code, "path": entry["path"], "message": message}
            for code, message in flags.items()
        ]

    tests = _test_counts(test_summary)
    failing = tests["failed"] + tests["errors"]
    if failing:
        risk_flags.append(
            {
                "code": FLAG_TESTS_FAILING,
                "path": "",
                "message": f"{failing} failing or erroring test(s)",
            }
        )
    if tests["total"] == 0:
        risk_flags.append({"code": FLAG_NO_TESTS, "path": "", "message": "no tests were run"})

    ordered = [files[path] for path in sorted(files)]
    additions = sum(entry["additions"] for entry in ordered)
    deletions = sum(entry["deletions"] for entry in ordered)
    return {
        "files": ordered,
        "totals": {
            "files": len(ordered),
            "additions": additions,
            "deletions": deletions,
            "churn": additions + deletions,
        },
        "risk_flags": sorted(risk_flags, key=lambda flag: (flag["path"], flag["code"])),
        "tests": tests,
    }


def render_dossier_markdown(dossier: Mapping[str, Any]) -> str:
    """Render a dossier from :func:`build_review_dossier` as Markdown.

    Missing or malformed sections render as empty rather than failing, so a
    partially filled dossier still produces a readable report.  Raises
    ``TypeError`` when ``dossier`` is not a mapping.
    """
    if not isinstance(dossier, Mapping):
        raise TypeError("dossier must be a mapping")

    files = [entry for entry in _as_list(dossier.get("files")) if isinstance(entry, Mapping)]
    totals = _as_mapping(dossier.get("totals"))
    risk_flags = [
        flag for flag in _as_list(dossier.get("risk_flags")) if isinstance(flag, Mapping)
    ]
    tests = _as_mapping(dossier.get("tests"))

    lines = [
        "## Review dossier",
        "",
        f"**{_count(totals.get('files', len(files)))} file(s) changed**: "
        f"+{_count(totals.get('additions'))} / -{_count(totals.get('deletions'))} "
        f"(churn {_count(totals.get('churn'))})",
        "",
        "### Changed files",
        "",
    ]
    if files:
        lines += ["| File | Status | + | - | Flags |", "| --- | --- | --- | --- | --- |"]
        for entry in files:
            flags = ", ".join(escape_cell(str(flag)) for flag in _as_list(entry.get("flags")))
            additions = "binary" if entry.get("binary") else _count(entry.get("additions"))
            deletions = "binary" if entry.get("binary") else _count(entry.get("deletions"))
            lines.append(
                f"| `{escape_cell(str(entry.get('path', '')))}` "
                f"| {escape_cell(str(entry.get('status', '')))} "
                f"| {additions} | {deletions} | {flags or '-'} |"
            )
    else:
        lines.append("No files changed.")

    lines += ["", "### Risk flags", ""]
    if risk_flags:
        for flag in risk_flags:
            path = str(flag.get("path") or "")
            location = f" `{escape_cell(path)}`" if path else ""
            lines.append(
                f"- **{escape_cell(str(flag.get('code', '')))}**{location}: "
                f"{escape_cell(str(flag.get('message', '')))}"
            )
    else:
        lines.append("No risk flags.")

    header = [key.capitalize() for key in TEST_COUNT_KEYS] + ["Total"]
    counts = [str(_count(tests.get(key))) for key in (*TEST_COUNT_KEYS, "total")]
    lines += [
        "",
        "### Tests",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
        "| " + " | ".join(counts) + " |",
    ]
    return "\n".join(lines) + "\n"


def _parse_sections(diff_text: str) -> list[_FileDiff]:
    """Split ``diff_text`` into per-file sections with line counts."""
    sections: list[_FileDiff] = []
    current: _FileDiff | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1

        if line.startswith(_DIFF_GIT_PREFIX):
            old, new = _split_git_header(line[len(_DIFF_GIT_PREFIX) :])
            current = _FileDiff(old_path=_header_path(old), new_path=_header_path(new))
            sections.append(current)
        elif hunk := _HUNK_RE.match(line):
            if current is None:
                current = _FileDiff()
                sections.append(current)
            current.saw_hunk = True
            index = _count_hunk(lines, index, hunk, current)
        elif line.startswith("--- "):
            if current is None or current.saw_old_header or current.saw_hunk:
                current = _FileDiff()
                sections.append(current)
            current.saw_old_header = True
            current.old_path = _header_path(_header_token(line[4:]))
        elif line.startswith("+++ "):
            if current is None or current.saw_hunk:
                current = _FileDiff()
                sections.append(current)
            current.new_path = _header_path(_header_token(line[4:]))
        elif current is not None:
            _apply_metadata(current, line)
    return sections


def _count_hunk(lines: list[str], index: int, hunk: re.Match[str], section: _FileDiff) -> int:
    """Count hunk lines starting at ``index``; return the index past the hunk."""
    old_left = int(hunk.group("old") or 1)
    new_left = int(hunk.group("new") or 1)
    while index < len(lines) and (old_left > 0 or new_left > 0):
        line = lines[index]
        if line.startswith("+"):
            section.additions += 1
            new_left -= 1
        elif line.startswith("-"):
            section.deletions += 1
            old_left -= 1
        elif line.startswith(" ") or line == "":
            old_left -= 1
            new_left -= 1
        elif not line.startswith("\\"):
            # Truncated or malformed hunk: let the caller reparse this line.
            break
        index += 1
    return index


def _apply_metadata(section: _FileDiff, line: str) -> None:
    """Record Git extended-header metadata from ``line`` on ``section``."""
    if line.startswith("new file mode"):
        section.added = True
    elif line.startswith("deleted file mode"):
        section.deleted = True
    elif line.startswith(("rename from ", "copy from ")):
        section.old_path = _metadata_path(line.split(" ", 2)[2])
        section.copied = line.startswith("copy")
    elif line.startswith(("rename to ", "copy to ")):
        section.new_path = _metadata_path(line.split(" ", 2)[2])
    elif line.startswith("Binary files ") or line == "GIT binary patch":
        section.binary = True


def _file_entry(section: _FileDiff) -> dict[str, Any] | None:
    """Convert a parsed section into a dossier file entry, or ``None``."""
    added = section.added or section.old_path == _DEV_NULL
    deleted = section.deleted or section.new_path == _DEV_NULL
    old = None if section.old_path == _DEV_NULL else section.old_path
    new = None if section.new_path == _DEV_NULL else section.new_path
    path = old if deleted else new
    if path is None:
        return None
    if added:
        status = "added"
    elif deleted:
        status = "deleted"
    elif old is not None and old != new:
        status = "copied" if section.copied else "renamed"
    else:
        status = "modified"
    return {
        "path": path,
        "old_path": old if status in ("renamed", "copied") else None,
        "status": status,
        "additions": section.additions,
        "deletions": section.deletions,
        "binary": section.binary,
    }


def _file_flags(
    entry: Mapping[str, Any], immutable: tuple[str, ...], prefixes: tuple[str, ...]
) -> dict[str, str]:
    """Return ``{code: message}`` risk flags for one file entry."""
    paths = [path for path in (entry["path"], entry["old_path"]) if path is not None]
    flags: dict[str, str] = {}
    for protected in immutable:
        if any(path == protected or path.startswith(protected + "/") for path in paths):
            flags[FLAG_IMMUTABLE] = f"changes immutable path {protected!r}"
            break
    for prefix in prefixes:
        if any(path.startswith(prefix) for path in paths):
            flags[FLAG_RISK_PATH] = f"touches risk-sensitive prefix {prefix!r}"
            break
    if entry["status"] == "deleted":
        flags[FLAG_DELETED] = "file deleted"
    if entry["binary"]:
        flags[FLAG_BINARY] = "binary change; line churn not counted"
    return flags


def _test_counts(test_summary: Mapping[str, Any]) -> dict[str, int]:
    """Extract sanitized test counts; ``total`` covers at least the parts."""
    counts = {key: _count(test_summary.get(key)) for key in TEST_COUNT_KEYS}
    counts["total"] = max(_count(test_summary.get("total")), sum(counts.values()))
    return counts


def _count(value: object) -> int:
    """Coerce ``value`` to a non-negative int; anything malformed is 0."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, str) and value.strip().isdecimal():
        return int(value.strip())
    return 0


def _normalize_immutable(paths: Sequence[str]) -> tuple[str, ...]:
    """Normalize immutable paths, ignoring non-strings and unsafe entries."""
    if isinstance(paths, str):
        paths = (paths,)
    normalized = set()
    for path in paths:
        if isinstance(path, str):
            safe = _safe_path(path.rstrip("/\\"))
            if safe is not None:
                normalized.add(safe)
    return tuple(sorted(normalized))


def _normalize_prefixes(prefixes: Sequence[str]) -> tuple[str, ...]:
    """Normalize risk prefixes to POSIX form, ignoring blanks and non-strings."""
    if isinstance(prefixes, str):
        prefixes = (prefixes,)
    normalized = {
        prefix.replace("\\", "/").removeprefix("./")
        for prefix in prefixes
        if isinstance(prefix, str)
    }
    return tuple(sorted(prefix for prefix in normalized if prefix))


def _split_git_header(rest: str) -> tuple[str | None, str | None]:
    """Split the text after ``diff --git`` into its raw a/ and b/ tokens."""
    rest = rest.rstrip()
    match = _GIT_HEADER_RE.fullmatch(rest)
    if match:
        return match.group(1), match.group(2)
    # Unquoted paths containing spaces: prefer the split with identical halves.
    half = len(rest) // 2
    left, right = rest[:half], rest[half + 1 :]
    if len(rest) % 2 == 1 and rest[half] == " " and left[2:] == right[2:]:
        return left, right
    left, sep, right = rest.rpartition(" b/")
    return (left, "b/" + right) if sep else (None, None)


def _header_token(raw: str) -> str | None:
    """Extract the path token from a ``---``/``+++`` header remainder."""
    if raw.startswith('"'):
        match = _QUOTED_RE.match(raw)
        return match.group(0) if match else None
    # Git quotes tabs in paths, so a literal tab precedes a timestamp.
    return raw.split("\t", 1)[0].rstrip() or None


def _header_path(token: str | None) -> str | None:
    """Normalize an a/- or b/-prefixed header token; keep ``/dev/null``."""
    if token is None:
        return None
    path = _unquote(token)
    if path == _DEV_NULL:
        return _DEV_NULL
    return _safe_path(path[2:] if path.startswith(("a/", "b/")) else path)


def _metadata_path(raw: str) -> str | None:
    """Normalize the path of a ``rename``/``copy`` metadata line."""
    return _safe_path(_unquote(raw.rstrip()))


def _safe_path(path: str) -> str | None:
    """Return ``path`` as a repo-relative POSIX path, or ``None`` if unsafe."""
    if not path:
        return None
    try:
        normalized = repo_path(path)
    except ValueError:
        return None
    return None if normalized in ("", ".") else normalized


def _unquote(token: str) -> str:
    """Decode a Git C-style quoted path; unquoted tokens pass through."""
    if len(token) < 2 or not (token.startswith('"') and token.endswith('"')):
        return token

    def replace(match: re.Match[bytes]) -> bytes:
        escape = match.group(1)
        if escape[:1] in b"01234567":
            return bytes([int(escape, 8) & 0xFF])
        return _C_ESCAPES.get(escape, escape)

    body = token[1:-1].encode("utf-8")
    return _ESCAPE_RE.sub(replace, body).decode("utf-8", errors="replace")


def _as_list(value: object) -> list[Any]:
    """Return ``value`` as a list, or ``[]`` if it is not a list or tuple."""
    return list(value) if isinstance(value, (list, tuple)) else []


def _as_mapping(value: object) -> Mapping[str, Any]:
    """Return ``value`` if it is a mapping, else an empty mapping."""
    return value if isinstance(value, Mapping) else {}
