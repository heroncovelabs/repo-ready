"""Flag oversized files and binary blobs that would exceed Graded delivery limits.

The auditor is pure logic: it never touches the filesystem.  The caller
injects the file inventory it already collected, one entry per tracked file::

    entries = [
        FileEntry("src/app.py", 1_204),
        FileEntry("docs/diagram.png", 2_400_000),
        {"path": "data/dump.bin", "size": 10, "head": b"\\x00\\x01"},
    ]
    report = audit_repo_files(entries, visibility="public repo")

Each entry is a :class:`FileEntry` or a mapping with ``path`` and ``size``
keys and an optional ``head`` (the leading bytes of the file).  A file is a
binary blob when its suffix is in :data:`BINARY_SUFFIXES` or when the first
:data:`SNIFF_BYTES` bytes of ``head`` contain a null byte.

Rules, checked against :class:`DeliveryLimits`:

* ``oversized-file`` (error): any file larger than ``max_file_bytes``.
* ``oversized-binary`` (error): a binary blob larger than ``max_binary_bytes``.
* ``binary-blob`` (warning): a binary blob within the limits.  In a public
  repo every committed blob is visible to everyone, so it is reported as a
  warning; in a private repo it is reported as a notice.
* ``total-size`` (error): the sum of all file sizes exceeds
  ``max_total_bytes``.  This finding has an empty ``path``.

The report is ``ok`` when it holds no error findings.  Findings are sorted by
path, severity and rule, so the same inventory always yields the same report.  Only the
Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

__all__ = [
    "BINARY_SUFFIXES",
    "SIGNATURE",
    "SNIFF_BYTES",
    "VISIBILITIES",
    "AuditReport",
    "DeliveryLimits",
    "FileEntry",
    "Finding",
    "audit_repo_files",
    "is_binary_blob",
    "render_markdown",
]

SIGNATURE = "The Ormas team"

# Number of leading bytes inspected for a null byte (the heuristic git uses).
SNIFF_BYTES = 8192

VISIBILITIES = ("public repo", "private repo")

_VISIBILITY_ALIASES = {
    "public": "public repo",
    "public repo": "public repo",
    "private": "private repo",
    "private repo": "private repo",
}

BINARY_SUFFIXES = frozenset(
    {
        ".7z", ".a", ".avi", ".bin", ".bmp", ".class", ".dat", ".db", ".dll",
        ".dylib", ".exe", ".gif", ".gz", ".ico", ".jar", ".jpeg", ".jpg",
        ".mov", ".mp3", ".mp4", ".o", ".otf", ".parquet", ".pdf", ".pkl",
        ".png", ".pyc", ".so", ".sqlite", ".tar", ".tgz", ".ttf", ".wav",
        ".webp", ".whl", ".woff", ".woff2", ".xz", ".zip",
    }
)  # fmt: skip

_SEVERITY_ORDER = {"error": 0, "warning": 1, "notice": 2}


@dataclass(frozen=True)
class DeliveryLimits:
    """Size limits, in bytes, that a Graded delivery must stay within."""

    max_file_bytes: int = 5 * 1024 * 1024
    max_binary_bytes: int = 1024 * 1024
    max_total_bytes: int = 50 * 1024 * 1024

    def __post_init__(self) -> None:
        for name in ("max_file_bytes", "max_binary_bytes", "max_total_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class FileEntry:
    """One tracked file: relative POSIX path, size in bytes and leading bytes."""

    path: str
    size: int
    head: bytes = b""


@dataclass(frozen=True)
class Finding:
    """A single rule violation for one file (or the whole tree)."""

    rule: str
    severity: str
    path: str
    size: int
    limit: int | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "severity": self.severity,
            "path": self.path,
            "size": self.size,
            "limit": self.limit,
            "message": self.message,
        }


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_repo_files`."""

    visibility: str
    limits: DeliveryLimits
    files_scanned: int
    total_bytes: int
    binary_paths: tuple[str, ...]
    findings: tuple[Finding, ...] = field(default_factory=tuple)

    @property
    def errors(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.severity == "error")

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "visibility": self.visibility,
            "limits": {
                "max_file_bytes": self.limits.max_file_bytes,
                "max_binary_bytes": self.limits.max_binary_bytes,
                "max_total_bytes": self.limits.max_total_bytes,
            },
            "files_scanned": self.files_scanned,
            "total_bytes": self.total_bytes,
            "binary_paths": list(self.binary_paths),
            "findings": [f.to_dict() for f in self.findings],
            "ok": self.ok,
        }


def is_binary_blob(path: str, head: bytes = b"") -> bool:
    """Return true when ``path`` has a binary suffix or ``head`` holds a null byte."""
    if PurePosixPath(path).suffix.lower() in BINARY_SUFFIXES:
        return True
    return b"\x00" in head[:SNIFF_BYTES]


def _normalize_visibility(visibility: str) -> str:
    if not isinstance(visibility, str):
        raise ValueError("visibility must be 'public repo' or 'private repo'")
    key = " ".join(visibility.strip().lower().split())
    if key not in _VISIBILITY_ALIASES:
        raise ValueError("visibility must be 'public repo' or 'private repo'")
    return _VISIBILITY_ALIASES[key]


def _normalize_path(raw: object) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("file path must be a non-empty string")
    text = raw.strip().replace("\\", "/")
    if text.startswith("/") or (len(text) > 1 and text[1] == ":"):
        raise ValueError(f"file path must be relative: {raw!r}")
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if not parts:
        raise ValueError(f"file path must name a file: {raw!r}")
    if ".." in parts:
        raise ValueError(f"file path must not escape the repo: {raw!r}")
    return "/".join(parts)


def _coerce_entry(entry: FileEntry | Mapping[str, Any]) -> FileEntry:
    if isinstance(entry, FileEntry):
        path, size, head = entry.path, entry.size, entry.head
    elif isinstance(entry, Mapping):
        if "path" not in entry or "size" not in entry:
            raise ValueError("file entry mapping needs 'path' and 'size' keys")
        path, size, head = entry["path"], entry["size"], entry.get("head", b"")
    else:
        raise ValueError(f"unsupported file entry type: {type(entry).__name__}")
    normalized = _normalize_path(path)
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError(f"size must be a non-negative integer for {normalized!r}")
    if head is None:
        head = b""
    if not isinstance(head, (bytes, bytearray)):
        raise ValueError(f"head must be bytes for {normalized!r}")
    return FileEntry(normalized, size, bytes(head))


def audit_repo_files(
    entries: Iterable[FileEntry | Mapping[str, Any]],
    *,
    visibility: str = "public repo",
    limits: DeliveryLimits | None = None,
) -> AuditReport:
    """Audit an injected file inventory against Graded delivery limits.

    Raises ``ValueError`` for an unknown visibility, a malformed entry
    (empty, absolute or escaping path, negative or non-integer size,
    non-bytes head) or a path listed more than once.
    """
    resolved_visibility = _normalize_visibility(visibility)
    if limits is None:
        limits = DeliveryLimits()
    elif not isinstance(limits, DeliveryLimits):
        raise ValueError("limits must be a DeliveryLimits instance")
    if isinstance(entries, (str, bytes, Mapping)):
        raise ValueError("entries must be an iterable of file entries")

    files: dict[str, FileEntry] = {}
    for raw in entries:
        entry = _coerce_entry(raw)
        if entry.path in files:
            raise ValueError(f"duplicate file path: {entry.path!r}")
        files[entry.path] = entry

    findings: list[Finding] = []
    binary_paths: list[str] = []
    blob_severity = "warning" if resolved_visibility == "public repo" else "notice"
    for path in sorted(files):
        entry = files[path]
        binary = is_binary_blob(path, entry.head)
        if binary:
            binary_paths.append(path)
        if entry.size > limits.max_file_bytes:
            findings.append(
                Finding(
                    "oversized-file",
                    "error",
                    path,
                    entry.size,
                    limits.max_file_bytes,
                    f"{path} is {entry.size} bytes, over the Graded per-file "
                    f"limit of {limits.max_file_bytes} bytes",
                )
            )
        if binary and entry.size > limits.max_binary_bytes:
            findings.append(
                Finding(
                    "oversized-binary",
                    "error",
                    path,
                    entry.size,
                    limits.max_binary_bytes,
                    f"binary blob {path} is {entry.size} bytes, over the Graded "
                    f"binary limit of {limits.max_binary_bytes} bytes",
                )
            )
        elif binary and entry.size <= limits.max_file_bytes:
            findings.append(
                Finding(
                    "binary-blob",
                    blob_severity,
                    path,
                    entry.size,
                    None,
                    f"binary blob {path} is committed to the {resolved_visibility}",
                )
            )

    total = sum(e.size for e in files.values())
    if total > limits.max_total_bytes:
        findings.append(
            Finding(
                "total-size",
                "error",
                "",
                total,
                limits.max_total_bytes,
                f"files total {total} bytes, over the Graded delivery limit "
                f"of {limits.max_total_bytes} bytes",
            )
        )

    findings.sort(key=lambda f: (f.path, _SEVERITY_ORDER[f.severity], f.rule))
    return AuditReport(
        visibility=resolved_visibility,
        limits=limits,
        files_scanned=len(files),
        total_bytes=total,
        binary_paths=tuple(binary_paths),
        findings=tuple(findings),
    )


def render_markdown(report: AuditReport) -> str:
    """Render ``report`` as a Markdown summary signed by :data:`SIGNATURE`."""
    status = "PASS" if report.ok else "FAIL"
    lines = [
        "# Repo size and binary audit",
        "",
        f"- Visibility: {report.visibility}",
        f"- Graded delivery status: {status}",
        f"- Files scanned: {report.files_scanned}",
        f"- Total bytes: {report.total_bytes}",
        f"- Binary blobs: {len(report.binary_paths)}",
        "",
    ]
    if report.findings:
        lines += ["| Severity | Rule | Path | Size | Limit |", "| --- | --- | --- | --- | --- |"]
        for f in report.findings:
            limit = "-" if f.limit is None else str(f.limit)
            lines.append(
                f"| {f.severity} | {f.rule} | {f.path or '(total)'} | {f.size} | {limit} |"
            )
    else:
        lines.append("No findings: the delivery is within Graded limits.")
    lines += ["", f"-- {SIGNATURE}", ""]
    return "\n".join(lines)
