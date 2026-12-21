"""Statically check an HTTP API error-code catalog for consistency.

Pure standard library.  :func:`check_error_code_catalog` compares two things
held in memory and never imports or executes code from a repository: the
error codes a codebase raises and the catalog that documents them.

A catalog maps each error code to its documentation: an :class:`ErrorCode`
instance, or a mapping with the same fields.  Every code the catalog declares
needs an HTTP status number from 100 to 599 and a stable string identifier
that matches :data:`IDENTIFIER_PATTERN`.  The identifier must be unique: when
two codes share one, the later code in sorted code order is reported.  A code
listed more than once is reported and documents nothing until the duplicate is
removed.  Only client error statuses (400-499) and server error statuses
(500-599) can answer a raised error code; any other documented status is
reported as ``invalid_http_status`` and does not count as a documented HTTP
status.

A raised code entry is a :class:`RaisedErrorCode` instance, a mapping with the
same fields, or a path string for a raise that names no code.  The fields are:

- ``path`` (required): a POSIX file path relative to the repository, for
  example ``src/api/orders.py``.  Backslashes become slashes, surrounding
  whitespace is stripped and repeated slashes collapse;
- ``code`` (optional): the code as raised, for example ``"order_not_found"``
  or ``"ORDER_NOT_FOUND"``.  ``None`` means the code could not be determined.

Raised codes are matched to catalog codes by identifier: ``order not found``,
``order.not.found`` and ``Order-Not-Found`` all mean ``ORDER_NOT_FOUND``.  A
code that normalises to no identifier is reported as ``invalid_error_code``;
an identifier the catalog does not document is reported once as
``undocumented_code`` and once per raise as ``invalid_http_status``, because
the raise has no documented status to answer with.

The report is a :class:`CatalogReport` whose frozen :class:`CatalogFinding`
instances are ordered by rule in :data:`RULES` order, then by path, code and
message.  They depend only on the inputs' contents, never on input order, and
hold no timestamps.  :func:`render_report` turns a report into a short
Markdown summary.

Approved terminology is used throughout: a repository is a *public repo* or a
*private repo*, and review-backed jobs are *Graded*.  The checker works the
same way for a public repo and a private repo.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CLIENT_ERROR_RANGE",
    "IDENTIFIER_PATTERN",
    "RULES",
    "SERVER_ERROR_RANGE",
    "SEVERITIES",
    "CatalogFinding",
    "CatalogReport",
    "ErrorCode",
    "RaisedErrorCode",
    "check_error_code_catalog",
    "http_status_code",
    "normalize_identifier",
    "render_report",
]

#: Rule identifiers, in the order findings are reported: the errors on
#: raised codes first, then the errors and warnings on the catalog, then the
#: informational notes on catalog entries that are never raised.
RULES = (
    "invalid_error_code",
    "undocumented_code",
    "invalid_http_status",
    "malformed_catalog_entry",
    "duplicate_identifier",
    "unused_catalog_code",
)
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

#: Finding severities, most severe first.
SEVERITIES = ("error", "warning", "info")
_SEVERITY_RANK = {severity: rank for rank, severity in enumerate(SEVERITIES)}

#: Inclusive HTTP status ranges a documented error code may declare.  Client
#: errors run from 400 to 499 and server errors from 500 to 599.
CLIENT_ERROR_RANGE = (400, 499)
SERVER_ERROR_RANGE = (500, 599)
_HTTP_STATUS_RANGE = (100, 599)

#: Stable string identifier: upper case letters, digits and underscores,
#: starting with a letter and at most 64 characters long.
IDENTIFIER_PATTERN = r"^[A-Z][A-Z0-9_]{0,63}$"
_IDENTIFIER = re.compile(IDENTIFIER_PATTERN)
#: Characters that separate the words of a spelled-out code, and an
#: underscore run that has to become a single separator.
_WORD_SEPARATORS = re.compile(r"[\s.\-]+")
_REPEATED_UNDERSCORE = re.compile(r"__+")
_REPEATED_SLASH = re.compile(r"/{2,}")
_DOUBLE_SEPARATOR = re.compile(r"([\s.\-])\1")
#: An underscore beside another separator, as in "order_ not.found".
_UNDERSCORE_BESIDE_SEPARATOR = re.compile(r"_[\s.\-]|[\s.\-]_")
#: A hyphen or dot beside whitespace, as in "order -not".
_HYPHEN_BESIDE_SPACE = re.compile(r"[\s][.\-]|[.\-][\s]")
#: A separator at the start or end of a code, as in "-order" or "order.".
_EDGE_SEPARATOR = re.compile(r"^[.\-]|[.\-]$")
_SURROUNDING_QUOTES = ('"', "'")
_UNDOCUMENTED = object()


@dataclass(frozen=True)
class ErrorCode:
    """One documented error code with the HTTP status it is returned with."""

    code: str
    http_status: int
    identifier: str


@dataclass(frozen=True)
class RaisedErrorCode:
    """One place in a repository that raises an error code.

    ``path`` is the file relative to the repository and ``code`` the code as
    written.  ``code=None`` marks a raise whose code could not be determined.
    """

    path: str
    code: str | None = None


@dataclass(frozen=True)
class CatalogFinding:
    """One problem found while checking the catalog.

    ``code`` is the catalog code or the raised spelling the finding is about,
    and ``identifier`` its normalised identifier; each is ``None`` when the
    finding could not determine one.
    """

    rule: str
    severity: str
    code: str | None
    identifier: str | None
    path: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CatalogReport:
    """The check result: the catalog, the raised codes and the findings."""

    #: Every catalog code, sorted.
    documented_codes: tuple[str, ...]
    #: Every identifier a raised code normalised to, sorted.
    raised_codes: tuple[str, ...]
    findings: tuple[CatalogFinding, ...]

    @property
    def total_findings(self) -> int:
        return len(self.findings)

    @property
    def rule_totals(self) -> dict[str, int]:
        """Number of findings per rule, in :data:`RULES` order."""
        return {rule: sum(f.rule == rule for f in self.findings) for rule in RULES}

    @property
    def severity_totals(self) -> dict[str, int]:
        """Number of findings per severity, in :data:`SEVERITIES` order."""
        return {
            severity: sum(f.severity == severity for f in self.findings)
            for severity in SEVERITIES
        }

    @property
    def ok(self) -> bool:
        """``True`` when there are no ``error`` or ``warning`` findings."""
        return not any(f.severity in ("error", "warning") for f in self.findings)

    @property
    def clean(self) -> bool:
        """``True`` when there are no findings at all."""
        return not self.findings

    def for_rule(self, rule: str) -> tuple[CatalogFinding, ...]:
        """Findings of ``rule``, in report order."""
        if rule not in _RULE_ORDER:
            raise ValueError(f"unknown rule: {rule!r}")
        return tuple(f for f in self.findings if f.rule == rule)

    def to_dict(self) -> dict[str, object]:
        return {
            "documented_codes": list(self.documented_codes),
            "raised_codes": list(self.raised_codes),
            "total_findings": self.total_findings,
            "rule_totals": self.rule_totals,
            "severity_totals": self.severity_totals,
            "clean": self.clean,
            "ok": self.ok,
            "findings": [finding.to_dict() for finding in self.findings],
        }


def normalize_identifier(raw: object) -> str | None:
    """Return the catalog identifier a raised code ``raw`` spells, or ``None``.

    ``order not found``, ``order.not.found``, ``order-not-found`` and
    ``order_not_found`` all normalise to ``ORDER_NOT_FOUND``.  Surrounding
    whitespace and one pair of matching quotes are ignored.  A value that is
    not a string, is blank, has repeated separators, keeps an underscore or
    hyphen next to another separator, starts or ends with a hyphen or dot, or
    does not spell a valid identifier returns ``None``.
    """
    text = _strip_code(raw)
    if text is None:
        return None
    if _REPEATED_UNDERSCORE.search(text) or _DOUBLE_SEPARATOR.search(text):
        return None
    if _UNDERSCORE_BESIDE_SEPARATOR.search(text) or _EDGE_SEPARATOR.search(text):
        return None
    if _HYPHEN_BESIDE_SPACE.search(text):
        return None
    words = [word for word in _WORD_SEPARATORS.split(text) if word]
    return _join_identifier(words)


def _documented_identifier(raw: object) -> str | None:
    """Return the identifier a catalog entry documents, or ``None``.

    A catalog entry spells the identifier directly, so ``INVALID_AMOUNT``,
    ``invalid_amount`` and ``Invalid Amount`` are accepted; only an unusable
    value such as a blank string, an empty word or a non-string is rejected.
    """
    text = _strip_code(raw)
    if text is None:
        return None
    if _DOUBLE_SEPARATOR.search(text):
        return None
    words = [word for word in _WORD_SEPARATORS.split(text) if word]
    return _join_identifier(words)


def _strip_code(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in _SURROUNDING_QUOTES:
        text = text[1:-1].strip()
    if not text or any(char in _SURROUNDING_QUOTES for char in text):
        return None
    return text


def _join_identifier(words: list[str]) -> str | None:
    if not words:
        return None
    normalized = "_".join(words).upper()
    return normalized if _IDENTIFIER.match(normalized) else None


def http_status_code(value: object) -> int | None:
    """Return ``value`` as an HTTP status number from 100 to 599, or ``None``.

    A status may be an integer such as ``404`` or three ASCII digits such as
    ``"404"``.  Booleans, floats and other values are rejected.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        number = value
    elif isinstance(value, str):
        digits = value.strip()
        if len(digits) != 3 or not (digits.isascii() and digits.isdigit()):
            return None
        number = int(digits)
    else:
        return None
    low, high = _HTTP_STATUS_RANGE
    return number if low <= number <= high else None


def check_error_code_catalog(
    catalog: Mapping[object, object] | Iterable[object] | None,
    raises: Iterable[object] | None,
    *,
    unused_is_warning: bool = False,
) -> CatalogReport:
    """Check that every raised error code is documented with a status and identifier.

    ``catalog`` documents the API's error codes, keyed by code, or is an
    iterable of :class:`ErrorCode` instances or mappings with the same fields.
    ``raises`` lists the raised codes as :class:`RaisedErrorCode` instances,
    mappings with the same fields, or plain path strings.  Input order does
    not affect the result.  ``unused_is_warning`` raises the severity of
    ``unused_catalog_code`` findings from ``info`` to ``warning``.

    Raises :class:`TypeError` when ``catalog`` or ``raises`` is not a mapping
    or an iterable of entries (a plain string is rejected), when an entry is
    neither a recognised object nor a mapping, or when ``unused_is_warning`` is
    not a boolean.  Invalid values inside an accepted entry become findings.
    """
    if not isinstance(unused_is_warning, bool):
        raise TypeError("unused_is_warning must be a boolean")
    findings: list[CatalogFinding] = []
    catalog_codes, identifiers, unused = _check_catalog(_catalog_entries(catalog), findings)

    raised: set[str] = set()
    for entry in _raise_entries(raises):
        identifier = _check_raise(entry, identifiers, findings)
        if identifier is not None:
            raised.add(identifier)

    unused_severity = "warning" if unused_is_warning else "info"
    for identifier, code in sorted(unused.items()):
        if identifier in raised:
            continue
        findings.append(
            CatalogFinding(
                rule="unused_catalog_code",
                severity=unused_severity,
                code=code,
                identifier=identifier,
                path=None,
                message=f"documented error code {code!r} ({identifier}) is never raised",
            )
        )

    return CatalogReport(
        documented_codes=tuple(sorted(catalog_codes)),
        raised_codes=tuple(sorted(raised)),
        findings=tuple(sorted(findings, key=_finding_sort_key)),
    )


def render_report(report: CatalogReport) -> str:
    """Render ``report`` as Markdown: a status block and one bullet per finding.

    The output depends only on ``report``.  A clean report ends with one
    ``clean:`` line instead of a findings list.
    """
    if not isinstance(report, CatalogReport):
        raise TypeError("report must be a CatalogReport")
    lines = [
        "API error-code catalog check",
        f"status: {'PASS' if report.ok else 'FAIL'}",
        f"documented codes: {len(report.documented_codes)}",
        f"raised codes: {len(report.raised_codes)}",
    ]
    if not report.findings:
        lines.append(
            "clean: every raised error code has a documented HTTP status and string identifier"
        )
        return "\n".join(lines) + "\n"
    lines.append("findings:")
    for finding in report.findings:
        location = f" ({finding.path})" if finding.path is not None else ""
        lines.append(f"- [{finding.rule}] {finding.severity}{location}: {finding.message}")
    return "\n".join(lines) + "\n"


def _catalog_entries(catalog: object) -> list[tuple[object, object]]:
    """Return catalog entries as ``(key, value)`` pairs."""
    if catalog is None:
        return []
    if isinstance(catalog, Mapping):
        entries: list[tuple[object, object]] = []
        for key, value in catalog.items():
            _require_catalog_value(value, key)
            entries.append((key, value))
        return entries
    if isinstance(catalog, (str, bytes, bytearray)):
        raise TypeError("catalog must be a mapping or an iterable of entries, not a string")
    entries = []
    for item in _as_list(catalog, "catalog"):
        _require_catalog_value(item, None)
        entries.append((None, item))
    return entries


def _require_catalog_value(value: object, key: object) -> None:
    if isinstance(value, (ErrorCode, Mapping)):
        return
    if key is None:
        raise TypeError(
            "catalog entries must be ErrorCode instances or mappings, "
            f"got {type(value).__name__}"
        )
    raise TypeError(
        f"catalog value for {key!r} must be an ErrorCode instance or a mapping, "
        f"got {type(value).__name__}"
    )


def _raise_entries(raises: object) -> list[object]:
    if raises is None:
        return []
    if isinstance(raises, (str, bytes, bytearray)):
        raise TypeError("raises must be an iterable of entries, not a string")
    items = _as_list(raises, "raises")
    for item in items:
        if not isinstance(item, (RaisedErrorCode, str, Mapping)):
            raise TypeError(
                "raised entries must be RaisedErrorCode instances, mappings or path strings, "
                f"got {type(item).__name__}"
            )
    return items


def _as_list(value: object, name: str) -> list[object]:
    try:
        return list(value)  # type: ignore[call-overload]
    except TypeError:
        raise TypeError(f"{name} must be a mapping or an iterable of entries") from None


def _check_catalog(
    entries: list[tuple[object, object]],
    findings: list[CatalogFinding],
) -> tuple[set[str], dict[str, str | None], dict[str, str]]:
    """Validate catalog entries.

    Returns every catalog code, a mapping of identifier to the catalog code
    that documents it (``None`` when that entry has no usable HTTP status) and
    a mapping of identifier to the primary documented code, the one
    ``unused_catalog_code`` reports for.
    """
    rows: dict[str, list[object]] = {}
    repeated: set[str] = set()
    for key, value in entries:
        raw_code = key if key is not None else _field(value, "code")
        code = _catalog_code(raw_code)
        if code is None:
            findings.append(
                CatalogFinding(
                    rule="malformed_catalog_entry",
                    severity="warning",
                    code=_display(raw_code),
                    identifier=None,
                    path=None,
                    message=f"catalog entry {raw_code!r} has no usable error code",
                )
            )
            continue
        if code in rows:
            repeated.add(code)
        rows.setdefault(code, [])
        rows[code].append(value)
    for code in sorted(repeated):
        findings.append(
            CatalogFinding(
                rule="malformed_catalog_entry",
                severity="warning",
                code=code,
                identifier=_documented_identifier(code),
                path=None,
                message=(
                    f"error code {code!r} is documented more than once; "
                    "keep one entry per code"
                ),
            )
        )

    identifiers: dict[str, str | None] = {}
    owner: dict[str, str] = {}
    unused: dict[str, str] = {}
    for code in sorted(rows):
        if code in repeated:
            # Which entry would win is a matter of input order, so a
            # duplicated code documents nothing until the duplicate is fixed.
            for value in rows[code]:
                identifier = _documented_identifier(_field(value, "identifier"))
                if identifier is not None:
                    identifiers.setdefault(identifier, None)
            continue
        value = rows[code][0]
        raw_identifier = _field(value, "identifier")
        raw_status = _field(value, "http_status")
        identifier = _documented_identifier(raw_identifier)
        status = http_status_code(raw_status)
        problems: list[str] = []
        if identifier is None:
            problems.append(
                f"a stable string identifier matching {IDENTIFIER_PATTERN!r} "
                f"(got {raw_identifier!r})"
            )
        if status is None:
            problems.append(f"an HTTP status between 100 and 599 (got {raw_status!r})")
        if problems:
            findings.append(
                CatalogFinding(
                    rule="malformed_catalog_entry",
                    severity="warning",
                    code=code,
                    identifier=identifier,
                    path=None,
                    message=f"catalog entry {code!r} needs " + " and ".join(problems),
                )
            )
            if identifier is not None:
                identifiers.setdefault(identifier, None)
            continue

        assert identifier is not None and status is not None
        if identifier in owner:
            findings.append(
                CatalogFinding(
                    rule="duplicate_identifier",
                    severity="error",
                    code=code,
                    identifier=identifier,
                    path=None,
                    message=(
                        f"error code {code!r} reuses identifier {identifier!r}, "
                        f"already documented for {owner[identifier]!r}"
                    ),
                )
            )
            identifiers.setdefault(identifier, None)
            continue
        owner[identifier] = code
        if _in_error_status_range(status):
            identifiers[identifier] = code
            unused.setdefault(identifier, code)
            continue
        findings.append(
            CatalogFinding(
                rule="invalid_http_status",
                severity="error",
                code=code,
                identifier=identifier,
                path=None,
                message=(
                    f"documented HTTP status {status} for error code {code!r} is outside "
                    f"{CLIENT_ERROR_RANGE[0]}-{SERVER_ERROR_RANGE[1]}"
                ),
            )
        )
        identifiers.setdefault(identifier, None)
    return set(rows), identifiers, unused


def _catalog_code(raw: object) -> str | None:
    text = _display(raw)
    if text is not None:
        return text
    if isinstance(raw, int) and not isinstance(raw, bool):
        return str(raw)
    return None


def _display(raw: object) -> str | None:
    """Return ``raw`` as a trimmed string for a finding, or ``None``."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    return text or None


def _field(value: object, name: str, default: object = None) -> object:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _in_error_status_range(status: int) -> bool:
    return CLIENT_ERROR_RANGE[0] <= status <= SERVER_ERROR_RANGE[1]


def _check_raise(
    entry: object,
    identifiers: dict[str, str | None],
    findings: list[CatalogFinding],
) -> str | None:
    """Check one raised entry, append its findings and return its identifier."""
    if isinstance(entry, str):
        path, raw = entry, None
    else:
        path, raw = _field(entry, "path"), _field(entry, "code")
    path = _normalize_path(path)
    identifier = normalize_identifier(raw)
    spelling = raw if isinstance(raw, str) else identifier
    if identifier is None:
        findings.append(
            CatalogFinding(
                rule="invalid_error_code",
                severity="error",
                code=spelling,
                identifier=None,
                path=path,
                message=(
                    f"raised error code {raw!r} is not a stable string identifier matching "
                    f"{IDENTIFIER_PATTERN!r}"
                ),
            )
        )
        return None
    documented_code = identifiers.get(identifier, _UNDOCUMENTED)
    if documented_code is _UNDOCUMENTED:
        findings.append(
            CatalogFinding(
                rule="undocumented_code",
                severity="error",
                code=spelling,
                identifier=identifier,
                path=path,
                message=(
                    f"raised error code {identifier!r} has no documented catalog entry "
                    "with an HTTP status"
                ),
            )
        )
        findings.append(
            CatalogFinding(
                rule="invalid_http_status",
                severity="error",
                code=spelling,
                identifier=identifier,
                path=path,
                message=(
                    f"raised error code {identifier!r} has no documented HTTP status "
                    f"between {CLIENT_ERROR_RANGE[0]} and {SERVER_ERROR_RANGE[1]}"
                ),
            )
        )
    elif documented_code is None:
        findings.append(
            CatalogFinding(
                rule="invalid_http_status",
                severity="error",
                code=spelling,
                identifier=identifier,
                path=path,
                message=(
                    f"raised error code {identifier!r} is documented without a usable HTTP "
                    f"status between {CLIENT_ERROR_RANGE[0]} and {SERVER_ERROR_RANGE[1]}"
                ),
            )
        )
    return identifier


def _normalize_path(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    return _REPEATED_SLASH.sub("/", raw.strip().replace("\\", "/")) or None


def _finding_sort_key(finding: CatalogFinding) -> tuple:
    return (
        _RULE_ORDER[finding.rule],
        _SEVERITY_RANK[finding.severity],
        finding.path is not None,
        finding.path or "",
        finding.code or "",
        finding.identifier or "",
        finding.message,
    )
