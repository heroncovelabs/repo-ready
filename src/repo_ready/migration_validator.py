"""Validate a numbered database schema migration sequence.

Pure standard library.  :func:`validate_migrations` (equivalently
``MigrationValidator().validate(migrations)``) accepts a sequence of migration
records -- mappings, :class:`Migration` instances or plain SQL strings -- and
checks the ordering and integrity rules that keep a migration history
replayable:

- ``invalid_version`` (error): a version that is not a positive integer
  (missing, ``0``, negative, ``bool``, ``float`` or non-numeric text);
- ``duplicate_version`` (error): two records share a version number; every
  later occurrence is reported, the first is canonical;
- ``contiguous_versions`` (error): the distinct valid versions, once sorted,
  must be consecutive.  The run must start at 1 when the earliest record is
  not marked applied, since an unapplied migration cannot sit behind history
  that is missing from the sequence; when the earliest record is applied the
  run may start at any version ``V >= 1`` (versions ``1..V-1`` were applied
  and pruned from the listing);
- ``applied_order`` (error): records are listed, and therefore applied, in
  order: applied records must form a prefix of the listing, version numbers
  must increase along it (strictly among applied records; an unapplied
  migration whose version is lower than an applied one is reported), and
  ``applied_at`` timestamps must never go backwards;
- ``rollback_missing`` (error when applied, warning otherwise): no rollback
  SQL was recorded for the migration.  An unapplied migration may still gain
  one before it ships, so the finding is only a warning;
- ``checksum_mismatch`` (error when applied, warning for an unapplied record
  with a wrong checksum): the recorded ``checksum`` differs from the digest
  the migration's identity and SQL produce (:func:`checksum_sql` over
  ``"<version:04d>_<name>\\n<sql>"``, see :func:`expected_checksum`), or it is
  absent or not hex on an applied migration.  An unapplied migration with no
  checksum is not flagged.  A recorded ``previous_checksum`` equal to the
  current checksum is reported (warning) because it names the same state
  twice instead of the one before the edit.

Record keys (every key is optional; missing values take the defaults below):

``version``
    Positive integer; a digit string such as ``"3"`` is read as ``3``.
``name``
    String, default ``"migration_<version>"``.
``sql``
    Forward SQL text, default ``""``; ``content`` and ``up_sql`` are accepted
    as aliases.  A plain string record is its own ``sql``.
``rollback_sql``
    Rollback SQL text; ``down_sql`` and ``rollback`` are aliases.  Needs
    non-whitespace content to count as present.
``checksum``
    Recorded checksum of the forward migration.  Case and surrounding
    whitespace are ignored while comparing.
``previous_checksum``
    Checksum recorded before the current SQL was applied.  It may differ
    from the current checksum; recording the current checksum again is
    reported as a warning because it names the same state twice.
``applied`` / ``status``
    ``applied`` is a boolean; ``status`` is one of :data:`STATUSES`
    (``applied``, ``pending``, ``failed``, ``rolled_back``) and is used when
    ``applied`` is omitted.  A migration is holding rows only when ``applied``
    is true; ``rolled_back`` and ``failed`` count as not applied.
``applied_at``
    Optional string timestamp; whitespace is collapsed, an empty value becomes
    ``None`` and an ISO date followed by a space and a time is normalized to
    the ``T`` form, so equal instants compare equal and ISO-8601 timestamps
    sort chronologically.  Timestamps on unapplied records are ignored.

Findings are :class:`MigrationFinding` values sorted by ``(position, rule
order in RULES, message)``.  Each carries the 1-based ``position`` of the
offending record and its version as text.  The report depends only on record
contents -- listing order included, because listing order is the application
order -- never on mapping insertion order, the clock or the environment.

A sequence is valid when it has no error findings; warnings do not affect
:attr:`MigrationReport.valid`.  :func:`render_migration_report` (also
``str(report)``, ``report.render_text()``, ``MigrationValidator.render_report``
and ``MigrationValidator.validate_report``) produces deterministic plain text
ending in a newline.

:func:`suggest_migrations` returns a corrected copy of the records: duplicates
collapsed to the last occurrence, applied records first and numbered ``1..N``
in that order, rollback SQL filled in where absent, checksums recomputed and
``previous_checksum`` set from the recorded one when it changed.

Malformed input raises ``TypeError`` when a record is not a mapping,
:class:`Migration` or string, or a recognized field has the wrong type (for
example a non-string ``sql``), and ``ValueError`` for an unknown ``status``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "APPLIED_STATUSES",
    "DEFAULT_ROLLBACK",
    "ERROR",
    "MIGRATION_KEYS",
    "RULES",
    "STATUSES",
    "WARNING",
    "Migration",
    "MigrationFinding",
    "MigrationReport",
    "MigrationValidator",
    "checksum_sql",
    "expected_checksum",
    "render_migration_report",
    "suggest_migrations",
    "validate_migrations",
]

#: Severity of a finding that makes the sequence invalid.
ERROR = "error"
#: Severity of a finding that is reported without invalidating the sequence.
WARNING = "warning"

#: Rule identifiers in the order findings on the same record are reported.
RULES = (
    "invalid_version",
    "duplicate_version",
    "contiguous_versions",
    "applied_order",
    "rollback_missing",
    "checksum_mismatch",
)

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

#: Lifecycle states accepted in a migration's ``status`` field.
STATUSES = ("applied", "pending", "failed", "rolled_back")

#: Statuses that mean the migration's changes are live in the database.
APPLIED_STATUSES = ("applied",)

#: Keys read from a migration mapping; any other keys are left untouched.
MIGRATION_KEYS = (
    "version",
    "name",
    "sql",
    "content",
    "up_sql",
    "rollback_sql",
    "down_sql",
    "rollback",
    "checksum",
    "previous_checksum",
    "applied",
    "applied_at",
    "status",
)

#: Rollback SQL inserted by :func:`suggest_migrations` when a migration has none.
DEFAULT_ROLLBACK = "SELECT 1;"

_HEX_RE = re.compile(r"^[0-9a-f]+$")
_WHITESPACE_RE = re.compile(r"\s+")
_NULL_CHECKSUMS = frozenset({"", "-", "none", "null", "nil", "n/a"})


def _normalize_sql(sql: str) -> str:
    return sql.replace("\r\n", "\n").replace("\r", "\n")


def checksum_sql(sql: str) -> str:
    """Return the lowercase SHA-256 hex digest of ``sql``.

    Line endings are normalized to ``\\n`` so the same SQL hashes identically
    across checkouts.  Raises ``TypeError`` for non-string input.
    """
    if not isinstance(sql, str):
        raise TypeError(f"sql must be a string, got {type(sql).__name__}")
    return hashlib.sha256(_normalize_sql(sql).encode("utf-8")).hexdigest()


def expected_checksum(version: int, name: str, sql: str) -> str:
    """Return the checksum an applied migration with this identity and SQL records.

    The digest covers the zero-padded 4-digit version, the name and the SQL
    content, so renaming, renumbering or editing a migration changes its
    checksum.  Raises ``TypeError`` for non-string ``name`` / ``sql`` and
    ``ValueError`` for a version that is not a positive integer.
    """
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError(f"version must be a positive integer: {version!r}")
    if not isinstance(name, str):
        raise TypeError(f"name must be a string, got {type(name).__name__}")
    if not isinstance(sql, str):
        raise TypeError(f"sql must be a string, got {type(sql).__name__}")
    return checksum_sql(f"{version:04d}_{name}\n{sql}")


def _parse_version(value: object) -> int | None:
    """Return ``value`` as a positive int, or ``None`` when it is not one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 1 else None
    if isinstance(value, str):
        text = value.strip()
        if text.isascii() and text.isdigit():
            number = int(text)
            return number if number >= 1 else None
    return None


def _parse_applied(applied: object, status: object) -> bool:
    """Resolve the ``applied`` flag from ``applied`` and/or ``status``."""
    if applied is not None:
        if not isinstance(applied, bool):
            raise TypeError(f"applied must be a boolean, got {type(applied).__name__}")
        return applied
    if status is None:
        return False
    if not isinstance(status, str):
        raise TypeError(f"status must be a string, got {type(status).__name__}")
    normalized = status.strip().lower()
    if normalized not in STATUSES:
        raise ValueError(f"unknown migration status: {status!r}; expected one of {', '.join(STATUSES)}")
    return normalized in APPLIED_STATUSES


def _parse_checksum(value: object, label: str) -> str | None:
    """Normalize a recorded checksum to lowercase hex, or ``None`` when absent/malformed."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string or None, got {type(value).__name__}")
    text = value.strip().lower()
    if text in _NULL_CHECKSUMS or not _HEX_RE.match(text):
        return None
    return text


def _first_present(entry: Mapping[str, Any], keys: Sequence[str]) -> object:
    for key in keys:
        if key in entry and entry[key] is not None:
            return entry[key]
    return None


def _normalize_timestamp(value: object, label: str) -> str | None:
    """Collapse whitespace and use ``T`` between a date and its time, if any.

    ``"2024-03-01 10:00:00Z"`` and ``"2024-03-01T10:00:00Z"`` name the same
    instant and compare equal; any other text is kept (whitespace collapsed)
    and compared as text.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string or None, got {type(value).__name__}")
    text = _WHITESPACE_RE.sub(" ", value.strip())
    if not text:
        return None
    return _DATE_SPACE_RE.sub("T", text, count=1)


_DATE_SPACE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}) (?=\d{2}:\d{2})")


def _version_text(value: object) -> str:
    if value is None:
        return "missing"
    if isinstance(value, str):
        return value
    return repr(value)


@dataclass(frozen=True)
class Migration:
    """One normalized migration record.

    ``version`` is the parsed positive integer when valid and the raw value
    otherwise (:attr:`is_valid_version` tells which).  ``sql`` is the forward
    SQL (``""`` when absent), ``rollback_sql`` the rollback SQL (``None`` when
    absent), ``checksum`` / ``previous_checksum`` the recorded checksums
    lower-cased (``None`` when absent or not hex), and ``applied`` says whether
    the migration's changes are live.  Any other key of the source mapping is
    preserved in :attr:`extra` and copied back by :meth:`to_dict`.
    """

    version: Any
    name: str = ""
    sql: str = ""
    rollback_sql: str | None = None
    checksum: str | None = None
    previous_checksum: str | None = None
    applied: bool = False
    applied_at: str | None = None
    status: str | None = None
    extra: dict[str, Any] | None = None

    @property
    def is_valid_version(self) -> bool:
        """True when ``version`` is a positive integer."""
        return isinstance(self.version, int) and not isinstance(self.version, bool) and self.version >= 1

    @property
    def rollback_present(self) -> bool:
        """True when rollback SQL with non-whitespace content is recorded."""
        return isinstance(self.rollback_sql, str) and bool(self.rollback_sql.strip())

    @property
    def computed_checksum(self) -> str | None:
        """The checksum the migration's current identity and SQL produce."""
        if not self.is_valid_version:
            return None
        return expected_checksum(self.version, self.name, self.sql)

    @property
    def checksum_matches(self) -> bool:
        """True when the recorded checksum matches :attr:`computed_checksum`."""
        computed = self.computed_checksum
        return computed is not None and self.checksum == computed

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable copy using the canonical mapping keys.

        Extra keys from the source mapping are copied in afterwards, so a
        record that already had a key such as ``checksum`` keeps its own value.
        """
        data: dict[str, Any] = dict(self.extra or {})
        data.update(
            {
                "version": self.version,
                "name": self.name,
                "sql": self.sql,
                "rollback_sql": self.rollback_sql,
                "checksum": self.checksum,
                "previous_checksum": self.previous_checksum,
                "applied": self.applied,
                "applied_at": self.applied_at,
                "status": self.status,
            }
        )
        return data


def _coerce_record(value: object, index: int) -> tuple[Mapping[str, Any], object]:
    """Return ``(mapping view, raw version)`` for a supported record type."""
    if isinstance(value, Migration):
        return value.to_dict(), value.version
    if isinstance(value, str):
        return {"sql": value, "version": index + 1}, index + 1
    if isinstance(value, Mapping):
        return value, value.get("version")
    raise TypeError(
        f"migration at position {index + 1} must be a mapping, Migration or string, "
        f"got {type(value).__name__}"
    )


def _build_migration(raw: Mapping[str, Any], version: Any) -> Migration:
    """Normalize a mapping into a :class:`Migration`; raises on wrong field types."""
    valid = _parse_version(version)
    stored_version: Any = valid if valid is not None else version

    name = raw.get("name")
    if name is None:
        name = f"migration_{valid}" if valid is not None else "unversioned"
    elif not isinstance(name, str):
        raise TypeError(f"migration name must be a string, got {type(name).__name__}")

    sql = _first_present(raw, ("sql", "content", "up_sql"))
    if sql is None:
        sql = ""
    elif not isinstance(sql, str):
        raise TypeError(f"migration {name!r} sql must be a string, got {type(sql).__name__}")

    rollback = _first_present(raw, ("rollback_sql", "down_sql", "rollback"))
    if rollback is not None and not isinstance(rollback, str):
        raise TypeError(
            f"migration {name!r} rollback_sql must be a string, got {type(rollback).__name__}"
        )

    status = raw.get("status")
    if status is not None and not isinstance(status, str):
        raise TypeError(f"migration {name!r} status must be a string, got {type(status).__name__}")
    applied = _parse_applied(raw.get("applied"), status)

    known = set(MIGRATION_KEYS)
    extra = {key: value for key, value in raw.items() if key not in known}
    return Migration(
        version=stored_version,
        name=name,
        sql=sql,
        rollback_sql=rollback,
        checksum=_parse_checksum(raw.get("checksum"), f"migration {name!r} checksum"),
        previous_checksum=_parse_checksum(
            raw.get("previous_checksum"), f"migration {name!r} previous_checksum"
        ),
        applied=applied,
        applied_at=_normalize_timestamp(raw.get("applied_at"), f"migration {name!r} applied_at"),
        status=status,
        extra=extra if extra else None,
    )


@dataclass(frozen=True)
class MigrationFinding:
    """One problem found in a migration sequence.

    ``position`` is the 1-based position of the offending record in the input
    and ``version`` its version as text.  ``severity`` is ``"error"`` or
    ``"warning"``.
    """

    rule: str
    severity: str
    position: int
    version: str
    message: str

    @property
    def is_error(self) -> bool:
        """True when the finding invalidates the sequence."""
        return self.severity == ERROR

    @property
    def record_index(self) -> int:
        """0-based index of the offending record."""
        return self.position - 1

    def sort_key(self) -> tuple[int, int, str]:
        return (self.position, _RULE_ORDER.get(self.rule, len(_RULE_ORDER)), self.message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "severity": self.severity,
            "position": self.position,
            "version": self.version,
            "message": self.message,
        }


@dataclass(frozen=True)
class MigrationReport:
    """Outcome of :func:`validate_migrations`.

    ``migrations`` holds the normalized records in input order -- the order
    they are applied -- and ``findings`` every problem sorted by position then
    rule.  :attr:`valid` is true when there is no error finding.
    """

    migrations: tuple[Migration, ...]
    findings: tuple[MigrationFinding, ...]

    @property
    def valid(self) -> bool:
        """True when the sequence has no error findings (warnings are allowed)."""
        return not any(finding.is_error for finding in self.findings)

    @property
    def errors(self) -> tuple[MigrationFinding, ...]:
        """Error findings, in report order."""
        return tuple(finding for finding in self.findings if finding.is_error)

    @property
    def warnings(self) -> tuple[MigrationFinding, ...]:
        """Warning findings, in report order."""
        return tuple(finding for finding in self.findings if not finding.is_error)

    @property
    def error_count(self) -> int:
        return len(self.errors)

    @property
    def warning_count(self) -> int:
        return len(self.warnings)

    @property
    def versions(self) -> tuple[int, ...]:
        """The valid version numbers in input order."""
        return tuple(m.version for m in self.migrations if m.is_valid_version)

    @property
    def applied_count(self) -> int:
        return sum(1 for migration in self.migrations if migration.applied)

    def rules(self) -> tuple[str, ...]:
        """Distinct rule names that fired, in report order."""
        seen: list[str] = []
        for finding in self.findings:
            if finding.rule not in seen:
                seen.append(finding.rule)
        return tuple(seen)

    def by_rule(self, rule: str) -> tuple[MigrationFinding, ...]:
        """Findings for one ``rule`` name, in report order."""
        return tuple(finding for finding in self.findings if finding.rule == rule)

    def render_text(self) -> str:
        """Render the deterministic plain-text report (see :func:`render_migration_report`)."""
        return render_migration_report(self)

    def __str__(self) -> str:
        return self.render_text()

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "migrations": [migration.to_dict() for migration in self.migrations],
            "findings": [finding.to_dict() for finding in self.findings],
            "errors": [finding.to_dict() for finding in self.errors],
            "warnings": [finding.to_dict() for finding in self.warnings],
        }


def render_migration_report(report: MigrationReport) -> str:
    """Render ``report`` as deterministic plain text ending in a newline.

    Layout::

        migration validation report
        status: PASS
        migrations: 3 (3 applied)
        errors: 0
        warnings: 0
        findings: none

    With findings, the last block is ``findings:`` followed by one indented
    line per finding,
    ``[<severity>] <rule> at migration <position> (v<version>): <message>``.
    """
    if not isinstance(report, MigrationReport):
        raise TypeError(f"report must be a MigrationReport, got {type(report).__name__}")
    lines = [
        "migration validation report",
        f"status: {'PASS' if report.valid else 'FAIL'}",
        f"migrations: {len(report.migrations)} ({report.applied_count} applied)",
        f"errors: {report.error_count}",
        f"warnings: {report.warning_count}",
    ]
    if report.findings:
        lines.append("findings:")
        for finding in report.findings:
            lines.append(
                f"  [{finding.severity}] {finding.rule} at migration {finding.position} "
                f"(v{finding.version}): {finding.message}"
            )
    else:
        lines.append("findings: none")
    return "\n".join(lines) + "\n"


class MigrationValidator:
    """Validate numbered migration sequences.  Stateless and reusable.

    ``MigrationValidator().validate(migrations)`` matches
    :func:`validate_migrations(migrations)`.  The instance adds
    :meth:`render_report` / :meth:`validate_report` (rendered text),
    :meth:`is_valid` and :meth:`checksum`.
    """

    def validate(
        self, migrations: Iterable[Mapping[str, Any] | Migration | str] | None
    ) -> MigrationReport:
        """Validate ``migrations`` and return a :class:`MigrationReport`.

        ``None`` is treated as an empty sequence.  Raises ``TypeError`` or
        ``ValueError`` for malformed records (see the module docstring).
        """
        return validate_migrations(migrations)

    def render_report(self, migrations: Iterable[Mapping[str, Any] | Migration | str] | None) -> str:
        """Validate ``migrations`` and render the plain-text report."""
        return render_migration_report(self.validate(migrations))

    def validate_report(self, migrations: Iterable[Mapping[str, Any] | Migration | str] | None) -> str:
        """Alias of :meth:`render_report` for callers that expect ``validate_report``."""
        return self.render_report(migrations)

    def is_valid(self, migrations: Iterable[Mapping[str, Any] | Migration | str] | None) -> bool:
        """True when ``migrations`` validates without errors."""
        return self.validate(migrations).valid

    def checksum(self, migration: Migration | Mapping[str, Any]) -> str:
        """Return the expected checksum of one migration record.

        Raises ``ValueError`` when the record has no valid positive version and
        ``TypeError`` for a wrong field type.
        """
        raw, version_raw = _coerce_record(migration, 0)
        record = _build_migration(raw, version_raw)
        computed = record.computed_checksum
        if computed is None:
            raise ValueError(f"migration version must be a positive integer: {version_raw!r}")
        return computed


def _parse_all(
    migrations: Iterable[Mapping[str, Any] | Migration | str] | None,
) -> list[Migration]:
    if migrations is None:
        return []
    if isinstance(migrations, (str, bytes, bytearray, Mapping)):
        raise TypeError(
            f"migrations must be an iterable of records, got {type(migrations).__name__}"
        )
    return [_build_migration(*_coerce_record(value, index)) for index, value in enumerate(migrations)]


def _finding(
    rule: str, severity: str, position: int, migration: Migration, message: str
) -> MigrationFinding:
    return MigrationFinding(
        rule=rule,
        severity=severity,
        position=position,
        version=_version_text(migration.version),
        message=message,
    )


def _version_findings(parsed: list[Migration]) -> tuple[list[MigrationFinding], dict[int, int]]:
    """Report invalid and duplicate versions; return first position per valid version."""
    findings: list[MigrationFinding] = []
    first_seen: dict[int, int] = {}
    for index, migration in enumerate(parsed):
        position = index + 1
        if not migration.is_valid_version:
            findings.append(
                _finding(
                    "invalid_version",
                    ERROR,
                    position,
                    migration,
                    f"migration at position {position} has invalid version {migration.version!r}; "
                    "versions must be positive integers",
                )
            )
            continue
        version = migration.version
        if version in first_seen:
            findings.append(
                _finding(
                    "duplicate_version",
                    ERROR,
                    position,
                    migration,
                    f"version {version} is used more than once; first seen at position "
                    f"{first_seen[version]}",
                )
            )
        else:
            first_seen[version] = position
    return findings, first_seen


def _contiguity_findings(parsed: list[Migration]) -> list[MigrationFinding]:
    """Report a gap in the version run, or a run that should start at 1.

    The finding is anchored on the first record that breaks the run: the
    record whose version is not the one its position should carry, or the
    first record after a missing version.
    """
    valid = [(index, migration) for index, migration in enumerate(parsed) if migration.is_valid_version]
    if not valid:
        return []
    distinct = sorted({migration.version for _, migration in valid})
    present = set(distinct)
    lowest, highest = distinct[0], distinct[-1]
    expected_start = lowest if parsed[valid[0][0]].applied else 1
    missing = sorted(set(range(expected_start, highest + 1)) - present)
    if not missing:
        return []
    anchor_index, anchor = valid[-1]
    for offset, (index, migration) in enumerate(valid):
        if migration.version != expected_start + offset:
            anchor_index, anchor = index, migration
            break
    detail = "missing version(s) " + ", ".join(str(version) for version in missing)
    shown = ", ".join(str(version) for version in distinct)
    return [
        _finding(
            "contiguous_versions",
            ERROR,
            anchor_index + 1,
            anchor,
            f"versions [{shown}] are not contiguous ({detail})",
        )
    ]


def _order_findings(parsed: list[Migration]) -> list[MigrationFinding]:
    """Check the prefix, monotonic version and monotonic timestamp rules."""
    findings: list[MigrationFinding] = []
    last_timestamp: str | None = None
    last_timestamp_position = 0
    last_applied_version: int | None = None
    last_applied_position = 0
    first_unapplied_position: int | None = None
    for index, migration in enumerate(parsed):
        position = index + 1
        if migration.applied:
            if first_unapplied_position is not None:
                findings.append(
                    _finding(
                        "applied_order",
                        ERROR,
                        position,
                        migration,
                        f"migration is applied but follows the unapplied migration at position "
                        f"{first_unapplied_position}; applied migrations must form a prefix",
                    )
                )
            if migration.is_valid_version:
                version = migration.version
                if last_applied_version is not None and version <= last_applied_version:
                    findings.append(
                        _finding(
                            "applied_order",
                            ERROR,
                            position,
                            migration,
                            f"version {version} is applied after version {last_applied_version} "
                            f"at position {last_applied_position}; applied versions must increase",
                        )
                    )
                last_applied_version = version
                last_applied_position = position
            if migration.applied_at is not None:
                if last_timestamp is not None and migration.applied_at < last_timestamp:
                    findings.append(
                        _finding(
                            "applied_order",
                            ERROR,
                            position,
                            migration,
                            f"applied_at {migration.applied_at!r} is earlier than {last_timestamp!r} "
                            f"at position {last_timestamp_position}",
                        )
                    )
                else:
                    last_timestamp = migration.applied_at
                    last_timestamp_position = position
        else:
            if first_unapplied_position is None:
                first_unapplied_position = position
            if last_applied_version is not None and migration.is_valid_version:
                if migration.version < last_applied_version:
                    findings.append(
                        _finding(
                            "applied_order",
                            ERROR,
                            position,
                            migration,
                            f"unapplied version {migration.version} sorts before applied version "
                            f"{last_applied_version} at position {last_applied_position}",
                        )
                    )
    return findings


def _rollback_findings(parsed: list[Migration]) -> list[MigrationFinding]:
    findings: list[MigrationFinding] = []
    for index, migration in enumerate(parsed):
        if migration.rollback_present:
            continue
        position = index + 1
        severity = ERROR if migration.applied else WARNING
        qualifier = "applied migration" if migration.applied else "unapplied migration"
        findings.append(
            _finding(
                "rollback_missing",
                severity,
                position,
                migration,
                f"{qualifier} has no rollback SQL",
            )
        )
    return findings


def _checksum_findings(parsed: list[Migration], first_position: dict[int, int]) -> list[MigrationFinding]:
    findings: list[MigrationFinding] = []
    for index, migration in enumerate(parsed):
        if not migration.is_valid_version:
            continue
        position = index + 1
        computed = migration.computed_checksum
        assert computed is not None
        recorded = migration.checksum
        is_canonical = first_position[migration.version] == position
        if migration.applied:
            if recorded is None:
                findings.append(
                    _finding(
                        "checksum_mismatch",
                        ERROR,
                        position,
                        migration,
                        f"applied migration has no valid checksum; expected {computed}",
                    )
                )
            elif recorded != computed:
                findings.append(
                    _finding(
                        "checksum_mismatch",
                        ERROR,
                        position,
                        migration,
                        f"recorded checksum {recorded} does not match SQL checksum {computed}",
                    )
                )
        elif recorded is not None and recorded != computed and is_canonical:
            findings.append(
                _finding(
                    "checksum_mismatch",
                    WARNING,
                    position,
                    migration,
                    f"recorded checksum {recorded} does not match SQL checksum {computed}",
                )
            )
        if migration.previous_checksum is not None and is_canonical:
            if migration.previous_checksum == computed:
                findings.append(
                    _finding(
                        "checksum_mismatch",
                        WARNING,
                        position,
                        migration,
                        f"previous_checksum equals the current checksum {computed}; "
                        "record the checksum from before the edit instead",
                    )
                )
    return findings


def validate_migrations(
    migrations: Iterable[Mapping[str, Any] | Migration | str] | None,
) -> MigrationReport:
    """Validate a numbered migration sequence and return a :class:`MigrationReport`.

    See the module docstring for the rules and the accepted record shapes.
    ``None`` is treated as an empty sequence, which is valid.  Raises
    ``TypeError`` or ``ValueError`` for malformed records.
    """
    parsed = _parse_all(migrations)
    findings, first_position = _version_findings(parsed)
    findings.extend(_contiguity_findings(parsed))
    findings.extend(_order_findings(parsed))
    findings.extend(_rollback_findings(parsed))
    findings.extend(_checksum_findings(parsed, first_position))
    findings.sort(key=MigrationFinding.sort_key)
    return MigrationReport(migrations=tuple(parsed), findings=tuple(findings))


def suggest_migrations(
    migrations: Iterable[Mapping[str, Any] | Migration | str] | None,
) -> list[dict[str, Any]]:
    """Return a corrected, JSON-serializable copy of ``migrations``.

    Each step addresses one rule:

    - records without a valid version are dropped (``invalid_version``);
    - duplicates by version collapse to the last occurrence, whose SQL is
      taken as the current one (``duplicate_version``);
    - records are sorted with applied records first, then by version
      (``applied_order``), and numbered ``1..N`` in that order so the result
      is contiguous and its applied records form the leading prefix
      (``contiguous_versions``);
    - a missing rollback is replaced by :data:`DEFAULT_ROLLBACK`
      (``rollback_missing``);
    - ``checksum`` is recomputed with :func:`expected_checksum`, and
      ``previous_checksum`` carries the formerly recorded checksum when the
      migration changed (``checksum_mismatch``).

    Every returned mapping has the canonical keys of :meth:`Migration.to_dict`,
    plus any extra keys the original record carried.
    """
    parsed = _parse_all(migrations)
    by_version: dict[int, Migration] = {}
    for migration in parsed:
        if migration.is_valid_version:
            by_version[migration.version] = migration
    ordered = sorted(by_version.values(), key=lambda m: (not m.applied, m.version))
    result: list[dict[str, Any]] = []
    for version_out, migration in enumerate(ordered, start=1):
        sql = migration.sql
        rollback = migration.rollback_sql if migration.rollback_present else DEFAULT_ROLLBACK
        checksum = expected_checksum(version_out, migration.name, sql)
        if migration.checksum is not None and migration.checksum != checksum:
            previous: str | None = migration.checksum
        elif migration.previous_checksum is not None and migration.previous_checksum != checksum:
            previous = migration.previous_checksum
        else:
            previous = None
        record: dict[str, Any] = {
            "version": version_out,
            "name": migration.name,
            "sql": sql,
            "rollback_sql": rollback,
            "checksum": checksum,
            "previous_checksum": previous,
            "applied": migration.applied,
            "applied_at": migration.applied_at,
            "status": migration.status,
        }
        record.update(migration.extra or {})
        result.append(record)
    return result
