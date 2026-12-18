"""Audit a source tree for ``TODO``/``FIXME``/``HACK``/``XXX`` debt markers.

The audit walks a directory tree with :func:`os.walk` and inspects regular
files whose suffix matches a configurable extension set.  Directory symlinks
are never followed, ``.git`` directories are skipped, and symbolic links or
other non-regular files are ignored.  Traversal is deterministic: directory
and file names are sorted and every list in the result has a fixed order.

Marker detection
----------------
A marker is an upper-case ``TODO``, ``FIXME``, ``HACK`` or ``XXX`` that stands
as a whole word (``TODO:`` and ``# FIXME(bob)`` count; ``todo``, ``TODOS`` and
``XXXL`` do not).  Every occurrence is counted, so one line may contribute
several markers.

Credential safety
-----------------
Each finding carries the stripped source line (truncated to
``MAX_TEXT_LENGTH`` characters) so reviewers can see the note.  When a line
looks like it holds a credential -- a ``password``/``secret``/``token``/
``api_key``-style assignment, an AWS access key id, a private key header or a
GitHub/Slack token -- its text is replaced by ``REDACTED_TEXT`` and the
finding is flagged ``redacted``.  The original line is never returned.

Files are read as UTF-8 with ``errors="replace"``; unreadable files are
skipped.  Only the Python standard library is used.
"""

import os
import re
import stat

from .spdx_header_audit import _normalize_extensions

__all__ = [
    "DEFAULT_EXTENSIONS",
    "HOTSPOT_LIMIT",
    "MARKERS",
    "MAX_TEXT_LENGTH",
    "REDACTED_TEXT",
    "audit_todo_debt",
]

DEFAULT_EXTENSIONS = (".py", ".ts", ".go")
MARKERS = ("FIXME", "HACK", "TODO", "XXX")
HOTSPOT_LIMIT = 10
MAX_TEXT_LENGTH = 120
REDACTED_TEXT = "[redacted: possible credential]"

_MARKER_RE = re.compile(r"\b(" + "|".join(MARKERS) + r")\b")
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|private[_-]?key"
    r"|credential|authorization)\w*['\"]?\s*[:=]",
    re.IGNORECASE,
)
_SECRET_TOKEN_RE = re.compile(
    r"\bAKIA[0-9A-Z]{16}\b"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}"
    r"|\bxox[abprs]-[A-Za-z0-9-]{10,}"
)


def _is_sensitive(line: str) -> bool:
    """Return True when ``line`` looks like it contains a credential."""
    return bool(_SECRET_ASSIGNMENT_RE.search(line) or _SECRET_TOKEN_RE.search(line))


def _display_text(line: str) -> tuple[str, bool]:
    """Return the text to report for ``line`` and whether it was redacted."""
    if _is_sensitive(line):
        return REDACTED_TEXT, True
    return line.strip()[:MAX_TEXT_LENGTH], False


def _scan_file(path: str) -> list[dict] | None:
    """Return the marker findings in ``path``, or None if it cannot be read."""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError:
        return None

    findings: list[dict] = []
    for number, line in enumerate(text.splitlines(), start=1):
        markers = _MARKER_RE.findall(line)
        if not markers:
            continue
        display, redacted = _display_text(line)
        for marker in markers:
            findings.append(
                {"line": number, "marker": marker, "text": display, "redacted": redacted}
            )
    return findings


def audit_todo_debt(root, *, extensions=DEFAULT_EXTENSIONS) -> dict:
    """Count debt markers in files under ``root`` and rank the hotspots.

    Args:
        root: Directory to scan recursively; may be a string or path-like
            object.  Raises ``NotADirectoryError`` when it is not an existing
            directory.
        extensions: Suffix or iterable of suffixes to scan.  A single string
            counts as one extension; entries are stripped, prefixed with a
            dot when needed and deduplicated.  Non-string entries raise
            ``TypeError``.

    Returns:
        A dict with:

        - ``total_files``: number of files scanned;
        - ``files_with_debt``: number of files holding at least one marker;
        - ``total_markers``: number of marker occurrences;
        - ``marker_totals``: occurrences per marker (every marker present);
        - ``files``: one entry per file with markers, sorted by path, holding
          ``path``, ``total``, per-marker ``counts`` and ``findings`` (``line``,
          ``marker``, ``text``, ``redacted``) in source order;
        - ``hotspots``: up to ``HOTSPOT_LIMIT`` ``{"path", "total"}`` entries
          ordered by descending total, then path;
        - ``redacted_findings``: number of findings whose text was redacted.
    """
    root = os.fsdecode(os.fspath(root))
    if not os.path.isdir(root):
        raise NotADirectoryError(f"not a directory: {root}")

    wanted = _normalize_extensions(extensions)

    total_files = 0
    marker_totals = dict.fromkeys(MARKERS, 0)
    files: list[dict] = []

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name != ".git")
        for filename in sorted(filenames):
            if os.path.splitext(filename)[1] not in wanted:
                continue
            path = os.path.join(dirpath, filename)
            try:
                mode = os.stat(path, follow_symlinks=False).st_mode
            except OSError:
                continue
            if not stat.S_ISREG(mode):
                continue

            findings = _scan_file(path)
            if findings is None:
                continue
            total_files += 1
            if not findings:
                continue

            counts = dict.fromkeys(MARKERS, 0)
            for finding in findings:
                counts[finding["marker"]] += 1
                marker_totals[finding["marker"]] += 1
            files.append(
                {
                    "path": os.path.relpath(path, root).replace(os.sep, "/"),
                    "total": len(findings),
                    "counts": counts,
                    "findings": findings,
                }
            )

    files.sort(key=lambda entry: entry["path"])
    ranked = sorted(files, key=lambda entry: (-entry["total"], entry["path"]))
    return {
        "total_files": total_files,
        "files_with_debt": len(files),
        "total_markers": sum(marker_totals.values()),
        "marker_totals": marker_totals,
        "files": files,
        "hotspots": [
            {"path": entry["path"], "total": entry["total"]}
            for entry in ranked[:HOTSPOT_LIMIT]
        ],
        "redacted_findings": sum(
            finding["redacted"] for entry in files for finding in entry["findings"]
        ),
    }
