"""Scan exported text fields for values PostgreSQL will refuse to import.

PostgreSQL ``text`` / ``varchar`` columns reject the NUL character (``0x00``)
outright, and a ``UTF8`` database rejects byte sequences that are not valid
UTF-8.  Both failures abort a ``COPY`` mid-stream, so this module checks
exported rows up front and reports every offending field.

Each row is a mapping of column name to value:

* ``str`` values are checked for ``\\x00`` characters and for lone surrogates
  (``U+D800``..``U+DFFF``), which cannot be encoded as UTF-8.  Offsets are
  character indexes.
* ``bytes`` / ``bytearray`` values are checked for ``0x00`` bytes and for
  invalid UTF-8 sequences.  Offsets are byte indexes.
* ``None``, ``bool``, ``int`` and ``float`` values are not text and are
  skipped.  Any other value type raises :class:`TypeError`.

Only the Python standard library is used and results are deterministic:
findings are ordered by row index, then column name, then offset.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "INVALID_UTF8",
    "NUL_BYTE",
    "FieldFinding",
    "ScanReport",
    "format_report",
    "scan_field",
    "scan_rows",
]

NUL_BYTE = "nul_byte"
INVALID_UTF8 = "invalid_utf8"

_NON_TEXT_TYPES = (bool, int, float)


@dataclass(frozen=True)
class FieldFinding:
    """One problem found in a single field value."""

    row: int
    column: str
    kind: str
    offset: int
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "row": self.row,
            "column": self.column,
            "kind": self.kind,
            "offset": self.offset,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ScanReport:
    """Aggregate result of scanning a batch of exported rows."""

    rows_scanned: int
    fields_scanned: int
    findings: tuple[FieldFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def counts(self) -> dict[str, int]:
        """Return the number of findings per kind, with both kinds always present."""
        counts = {INVALID_UTF8: 0, NUL_BYTE: 0}
        for finding in self.findings:
            counts[finding.kind] += 1
        return counts

    def to_dict(self) -> dict[str, object]:
        return {
            "rows_scanned": self.rows_scanned,
            "fields_scanned": self.fields_scanned,
            "counts": self.counts(),
            "findings": [finding.to_dict() for finding in self.findings],
            "ok": self.ok,
        }


def _scan_bytes(data: bytes) -> list[tuple[str, int, str]]:
    issues: list[tuple[str, int, str]] = []
    offset = data.find(b"\x00")
    while offset != -1:
        issues.append((NUL_BYTE, offset, "NUL byte 0x00"))
        offset = data.find(b"\x00", offset + 1)

    pos = 0
    while pos < len(data):
        try:
            data[pos:].decode("utf-8")
        except UnicodeDecodeError as exc:
            start = pos + exc.start
            end = pos + exc.end
            issues.append((INVALID_UTF8, start, f"invalid UTF-8 bytes {data[start:end].hex()}"))
            pos = end
        else:
            break
    return issues


def _scan_str(text: str) -> list[tuple[str, int, str]]:
    issues: list[tuple[str, int, str]] = []
    for index, char in enumerate(text):
        code = ord(char)
        if code == 0:
            issues.append((NUL_BYTE, index, "NUL character U+0000"))
        elif 0xD800 <= code <= 0xDFFF:
            issues.append((INVALID_UTF8, index, f"lone surrogate U+{code:04X}"))
    return issues


def scan_field(value: str | bytes | bytearray) -> list[tuple[str, int, str]]:
    """Return ``(kind, offset, detail)`` issues for one text value, sorted by offset.

    Raises :class:`TypeError` when ``value`` is not ``str``, ``bytes`` or
    ``bytearray``.
    """
    if isinstance(value, str):
        issues = _scan_str(value)
    elif isinstance(value, (bytes, bytearray)):
        issues = _scan_bytes(bytes(value))
    else:
        raise TypeError(f"expected str, bytes or bytearray, got {type(value).__name__}")
    return sorted(issues, key=lambda issue: (issue[1], issue[0]))


def scan_rows(rows: Iterable[Mapping[str, object]]) -> ScanReport:
    """Scan every text field of ``rows`` and return a :class:`ScanReport`.

    Raises :class:`TypeError` when a row is not a mapping, a column name is not
    a string, or a value has an unsupported type.
    """
    if isinstance(rows, (str, bytes, bytearray, Mapping)):
        raise TypeError("rows must be an iterable of mappings, not a single value")

    findings: list[FieldFinding] = []
    rows_scanned = 0
    fields_scanned = 0
    for row_index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"row {row_index} must be a mapping, got {type(row).__name__}")
        rows_scanned += 1
        for column in row:
            if not isinstance(column, str):
                raise TypeError(
                    f"row {row_index} column names must be str, got {type(column).__name__}"
                )
        for column in sorted(row):
            value = row[column]
            if value is None or isinstance(value, _NON_TEXT_TYPES):
                continue
            if not isinstance(value, (str, bytes, bytearray)):
                raise TypeError(
                    f"row {row_index} column {column!r} has unsupported type {type(value).__name__}"
                )
            fields_scanned += 1
            for kind, offset, detail in scan_field(value):
                findings.append(FieldFinding(row_index, column, kind, offset, detail))

    return ScanReport(
        rows_scanned=rows_scanned,
        fields_scanned=fields_scanned,
        findings=tuple(findings),
    )


def format_report(report: ScanReport) -> str:
    """Render ``report`` as deterministic plain text, one finding per line."""
    counts = report.counts()
    status = "OK" if report.ok else "FAIL"
    lines = [
        f"PostgreSQL import text scan: {status}",
        f"rows scanned: {report.rows_scanned}, fields scanned: {report.fields_scanned}",
        f"NUL bytes: {counts[NUL_BYTE]}, invalid UTF-8: {counts[INVALID_UTF8]}",
    ]
    for finding in report.findings:
        lines.append(
            f"row {finding.row} column {finding.column} offset {finding.offset}: "
            f"{finding.kind} ({finding.detail})"
        )
    return "\n".join(lines) + "\n"
