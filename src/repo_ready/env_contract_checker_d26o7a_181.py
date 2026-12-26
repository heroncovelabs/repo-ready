"""Check a runtime environment mapping against an ``.env.example`` contract.

``parse_env_example(text)`` reads a dotenv-style template. Each ``KEY=VALUE``
line becomes an ``EnvEntry``:

- blank lines and ``#`` comment lines are skipped; an optional ``export``
  prefix is accepted;
- values may be bare, single-quoted or double-quoted; a bare value ends at an
  inline `` #`` comment;
- an inline comment of the form ``# type: int|bool|url|secret`` annotates the
  expected type (``str`` when absent);
- an entry with an empty value is *required*; a non-empty value is an optional
  key whose value is the documented default.

``check_env(contract, candidate)`` compares a mapping of runtime values with
the contract and reports missing required keys, extra undocumented keys and
values that do not match their annotated type.

Secret material never leaves this module unmasked: keys annotated
``type: secret`` or whose name looks sensitive (``*SECRET*``, ``*TOKEN*``,
``*PASSWORD*``, ...) are rendered as ``MASK`` in every diagnostic. Extra keys
are reported by name only. Only the standard library is used and output
is fully deterministic (sorted).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "ALLOWED_TYPES",
    "EnvContractError",
    "EnvEntry",
    "TypeIssue",
    "ContractReport",
    "parse_env_example",
    "is_sensitive_key",
    "mask_value",
    "check_env",
    "format_report",
]

MASK = "***"
ALLOWED_TYPES = frozenset({"str", "int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_ANNOTATION_RE = re.compile(r"(?<![A-Za-z_])type\s*:\s*([A-Za-z_]+)", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*$")

# Fragments of a compacted (upper-cased, alphanumeric-only) key name that mark it as sensitive.
_SENSITIVE_FRAGMENTS = ("ACCESSKEY", "APIKEY", "CREDENTIAL", "PASSWD", "PASSWORD", "PRIVATEKEY", "SECRET", "TOKEN")


class EnvContractError(ValueError):
    """Raised when an ``.env.example`` document is malformed."""


@dataclass(frozen=True)
class EnvEntry:
    """One documented variable from an ``.env.example`` file."""

    key: str
    default: str
    type: str = "str"
    line: int = 0

    @property
    def required(self) -> bool:
        return self.default == ""

    @property
    def secret(self) -> bool:
        return self.type == "secret" or is_sensitive_key(self.key)


@dataclass(frozen=True)
class TypeIssue:
    key: str
    expected: str
    detail: str
    shown: str = ""  # masked preview of the offending value


@dataclass(frozen=True)
class ContractReport:
    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    type_errors: tuple[TypeIssue, ...] = ()
    masked_keys: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.type_errors)


def is_sensitive_key(key: str) -> bool:
    """Return True when a variable name looks like it holds secret material."""
    compact = re.sub(r"[^A-Z0-9]", "", key.upper())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(key: str, value: str, annotated_type: str = "str") -> str:
    """Return ``value`` unless the key is secret, in which case return ``MASK``."""
    if annotated_type == "secret" or is_sensitive_key(key):
        return MASK
    return value


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, comment-text)."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise EnvContractError(f"line {line_no}: unterminated quoted value")
        value = rest[1:end]
        tail = rest[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise EnvContractError(f"line {line_no}: unexpected text after quoted value")
        return value, tail[1:] if tail else ""
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match:
        return rest[: match.start()].strip(), rest[match.start() + 1 :]
    return rest.strip(), ""


def parse_env_example(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env.example`` text into entries, in document order.

    Raises ``EnvContractError`` (with a line number, never a value) on malformed
    lines, duplicate keys, or unknown ``type:`` annotations.
    """
    entries: list[EnvEntry] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        if "=" not in stripped:
            raise EnvContractError(f"line {line_no}: expected KEY=VALUE")
        key, rest = stripped.split("=", 1)
        key = key.strip()
        if not _KEY_RE.match(key):
            raise EnvContractError(f"line {line_no}: invalid variable name")
        if key in seen:
            raise EnvContractError(f"line {line_no}: duplicate key {key}")
        seen.add(key)
        value, comment = _split_value(rest.lstrip(), line_no)
        annotated = "str"
        match = _TYPE_ANNOTATION_RE.search(comment)
        if match:
            annotated = match.group(1).lower()
            if annotated not in ALLOWED_TYPES:
                raise EnvContractError(f"line {line_no}: unknown type annotation")
        entries.append(EnvEntry(key=key, default=value, type=annotated, line=line_no))
    return tuple(entries)


def _type_problem(annotated: str, value: str) -> str | None:
    """Return a description of why ``value`` fails ``annotated``, or None if it passes."""
    if annotated == "int":
        return None if _INT_RE.match(value) else "not an integer"
    if annotated == "bool":
        return None if value.strip().lower() in _BOOL_VALUES else "not a boolean"
    if annotated == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return "not a valid URL"
        if not _URL_SCHEME_RE.match(parts.scheme) or not parts.netloc:
            return "not a valid URL"
        return None
    if annotated == "secret":
        return None if value.strip() else "empty secret"
    return None


def check_env(contract: tuple[EnvEntry, ...] | list[EnvEntry], candidate: Mapping[str, str]) -> ContractReport:
    """Compare runtime values with the contract.

    Required keys that are absent or empty are reported as missing. Keys absent
    from the contract are reported as extra (name only). Non-empty values of
    typed keys are checked against their annotation; type issues describe the
    problem without echoing the value. Secret keys are listed in ``masked_keys``.
    """
    documented = {entry.key: entry for entry in contract}
    missing: list[str] = []
    type_errors: list[TypeIssue] = []
    masked: set[str] = set()

    for entry in sorted(contract, key=lambda e: e.key):
        if entry.secret:
            masked.add(entry.key)
        value = candidate.get(entry.key, "")
        if value == "":
            if entry.required:
                missing.append(entry.key)
            continue
        problem = _type_problem(entry.type, value)
        if problem:
            shown = mask_value(entry.key, value, entry.type)
            type_errors.append(TypeIssue(key=entry.key, expected=entry.type, detail=problem, shown=shown))

    extra = sorted(key for key in candidate if key not in documented)
    return ContractReport(
        missing=tuple(missing),
        extra=tuple(extra),
        type_errors=tuple(type_errors),
        masked_keys=tuple(sorted(masked)),
    )


def format_report(report: ContractReport) -> str:
    """Render a report as deterministic text that never contains raw secret values."""
    if report.ok:
        return "env contract: OK"
    lines = ["env contract: FAILED"]
    for key in report.missing:
        lines.append(f"missing required: {key}")
    for key in report.extra:
        lines.append(f"extra undocumented: {key}")
    for issue in report.type_errors:
        lines.append(f"type error: {issue.key} expected {issue.expected} ({issue.detail}): {issue.shown!r}")
    return "\n".join(lines)
