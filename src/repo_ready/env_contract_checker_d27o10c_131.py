"""Deterministic ``.env.example`` versus runtime environment contract checker.

Pure standard library.  :func:`parse_env_example` reads the text of an
``.env.example`` file into :class:`EnvSpec` records and
:func:`check_env_contract` compares a candidate environment mapping with those
specs.  Nothing is read from the process environment or the filesystem.

Supported ``.env.example`` syntax
---------------------------------
* Full-line comments starting with ``#`` and blank lines are ignored.
* ``KEY=value``, an optional leading ``export `` and surrounding whitespace.
* Quoted values (``'...'`` or ``"..."``) keep ``#`` and spaces; the quotes are
  removed.  Unquoted values end at the first `` #`` (space then hash).
* An inline type annotation in the trailing comment:
  ``KEY=8080  # type: int``.  Supported types: ``int``, ``bool``, ``url``,
  ``secret``.  Without an annotation the value is an unconstrained string.

A key is *required* when its example value is empty; a key with a non-empty
example value is optional.

Masking
-------
Values of ``secret``-annotated keys and of sensitive-named keys (see
:data:`SENSITIVE_NAME_PATTERN`) are never rendered.  Every diagnostic shows
them as :data:`MASK`.  Parse errors cite line numbers only, never line content.

Deterministic output
--------------------
Specs, diagnostics and the rendered report are ordered by key and category.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvContractError",
    "EnvContractReport",
    "EnvSpec",
    "TypeIssue",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
    "render_report",
]

MASK = "********"
SUPPORTED_TYPES = ("int", "bool", "url", "secret")

SENSITIVE_NAME_PATTERN = re.compile(
    r"(PASSWORD|PASSWD|SECRET|TOKEN|API_?KEY|PRIVATE|CREDENTIAL|AUTH|COOKIE|SESSION|DSN|(?:^|_)KEY(?:$|_))",
    re.IGNORECASE,
)
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)\s*$", re.IGNORECASE)
_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
_FALSE_WORDS = frozenset({"0", "false", "no", "off"})
_INT_RE = re.compile(r"^[+-]?\d+$")


class EnvContractError(ValueError):
    """Raised when an ``.env.example`` file is malformed.

    Messages cite line numbers and key names only, never values.
    """


def is_sensitive_name(name: str) -> bool:
    """Return True when a variable name looks like it holds a secret."""
    return SENSITIVE_NAME_PATTERN.search(name) is not None


@dataclass(frozen=True)
class EnvSpec:
    """One variable documented in an ``.env.example`` file."""

    key: str
    example: str
    type: str | None
    required: bool
    line: int

    @property
    def is_secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class TypeIssue:
    """A candidate value that does not match its declared type."""

    key: str
    expected: str
    reason: str
    display: str  # rendered value: raw for ordinary keys, MASK for secrets


@dataclass(frozen=True)
class EnvContractReport:
    """Result of comparing a candidate mapping with the contract."""

    missing_required: tuple[str, ...] = ()
    extra_undocumented: tuple[str, ...] = ()
    type_errors: tuple[TypeIssue, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not (self.missing_required or self.extra_undocumented or self.type_errors)


def _strip_quotes_and_comment(raw: str, line_no: int) -> tuple[str, str | None]:
    """Split the right-hand side into (value, trailing comment or None)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise EnvContractError(f"line {line_no}: unterminated quoted value")
        value = raw[1:end]
        rest = raw[end + 1 :].strip()
        if rest == "":
            return value, None
        if rest.startswith("#"):
            return value, rest
        raise EnvContractError(f"line {line_no}: unexpected text after quoted value")
    idx = raw.find(" #")
    if idx == -1 and raw.startswith("#"):
        idx = 0
    if idx == -1:
        return raw, None
    value = raw[:idx].rstrip()
    comment = raw[idx:].strip()
    return value, comment


def parse_env_example(text: str) -> tuple[EnvSpec, ...]:
    """Parse ``.env.example`` text into specs ordered by key.

    Raises :class:`EnvContractError` on malformed lines, invalid key names,
    duplicate keys or unsupported ``# type:`` annotations.
    """
    specs: dict[str, EnvSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        body = stripped[len("export ") :].lstrip() if stripped.startswith("export ") else stripped
        if "=" not in body:
            raise EnvContractError(f"line {line_no}: expected KEY=value")
        key, _, raw_value = body.partition("=")
        key = key.strip()
        if not _KEY_RE.match(key):
            raise EnvContractError(f"line {line_no}: invalid variable name")
        if key in specs:
            raise EnvContractError(f"line {line_no}: duplicate key {key}")
        value, comment = _strip_quotes_and_comment(raw_value, line_no)
        type_name: str | None = None
        if comment is not None:
            match = _TYPE_RE.search(comment)
            if match:
                type_name = match.group(1).lower()
                if type_name not in SUPPORTED_TYPES:
                    raise EnvContractError(
                        f"line {line_no}: unsupported type annotation "
                        f"(expected one of {', '.join(SUPPORTED_TYPES)})"
                    )
        specs[key] = EnvSpec(
            key=key,
            example=value,
            type=type_name,
            required=value == "",
            line=line_no,
        )
    return tuple(specs[k] for k in sorted(specs))


def _check_type(expected: str, value: str) -> str | None:
    """Return a reason string when ``value`` violates ``expected``, else None."""
    if expected == "int":
        if not _INT_RE.match(value.strip()):
            return "not an integer"
        return None
    if expected == "bool":
        if value.strip().lower() in _TRUE_WORDS | _FALSE_WORDS:
            return None
        return "not a boolean"
    if expected == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return "malformed URL"
        if not parts.scheme:
            return "URL has no scheme"
        if not (parts.netloc or parts.path):
            return "URL has no host or path"
        return None
    if expected == "secret":
        return None  # any non-blank secret is accepted; content is never shown
    raise EnvContractError(f"unsupported type {expected}")


def check_env_contract(
    specs: tuple[EnvSpec, ...] | list[EnvSpec],
    candidate: Mapping[str, Any],
) -> EnvContractReport:
    """Compare ``candidate`` with ``specs``.

    ``None`` values count as absent.  Required keys with blank values are
    reported as missing.  Keys absent from ``specs`` are reported as extra.
    Type checks run on present, non-blank values of typed or sensitive keys.
    """
    documented = {s.key: s for s in specs}
    present: dict[str, str] = {}
    for k, v in candidate.items():
        if v is None:
            continue
        present[str(k)] = v if isinstance(v, str) else str(v)

    missing = sorted(
        s.key for s in documented.values() if s.required and present.get(s.key, "").strip() == ""
    )
    extra = sorted(k for k in present if k not in documented)

    issues: list[TypeIssue] = []
    for key in sorted(documented):
        spec = documented[key]
        if key not in present or present[key].strip() == "":
            continue
        value = present[key]
        expected = spec.type
        if expected is None:
            continue
        reason = _check_type(expected, value)
        if reason is not None:
            display = MASK if spec.is_secret else repr(value)
            issues.append(TypeIssue(key=key, expected=expected, reason=reason, display=display))
    return EnvContractReport(
        missing_required=tuple(missing),
        extra_undocumented=tuple(extra),
        type_errors=tuple(issues),
    )


def render_report(report: EnvContractReport) -> str:
    """Render a deterministic, value-free text summary of ``report``.

    Type errors use the already-masked ``display`` field.  Missing and extra
    entries show key names only, so no candidate value is ever rendered
    except ordinary (non-secret) values inside type errors.
    """
    lines: list[str] = []
    if report.ok:
        lines.append("env contract: OK")
        return "\n".join(lines) + "\n"
    lines.append("env contract: FAIL")
    for key in report.missing_required:
        lines.append(f"missing required: {key}")
    for key in report.extra_undocumented:
        lines.append(f"extra undocumented: {key}")
    for issue in sorted(report.type_errors, key=lambda i: i.key):
        lines.append(
            f"type error: {issue.key} expected {issue.expected} ({issue.reason}): {issue.display}"
        )
    return "\n".join(lines) + "\n"
