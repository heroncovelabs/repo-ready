"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same template and candidate
always produce the same report, with findings sorted by kind, then key.

Template format
---------------
:func:`parse_env_example` reads ``KEY=VALUE`` lines (optionally prefixed with
``export``).  Blank lines and ``#`` comment lines are skipped.  Values may be
single or double quoted; an unquoted value ends at an inline `` #`` comment.

An inline comment may carry a type annotation, ``# type: T`` where ``T`` is one
of :data:`TYPES` (``int``, ``bool``, ``url``, ``secret``).  Without an
annotation a variable is a plain string.  A variable whose template value is
empty is *required*; a variable with a non-empty template value is optional and
that value is its default.  Duplicate keys, malformed lines and unknown type
annotations raise :class:`EnvExampleError`.

Validation
----------
:func:`check_env_contract` compares a candidate mapping with the template and
reports:

- ``missing_required``: a required key is absent or empty;
- ``extra_undocumented``: a candidate key the template does not declare;
- ``type_mismatch``: a set value does not satisfy the declared type.

An empty candidate value counts as unset.

Masking
-------
Values of ``secret``-annotated variables and of *sensitive-named* variables
(see :data:`SENSITIVE_NAME_PATTERN`) are never printed.  Every diagnostic that
shows a value goes through :func:`mask_value`, which returns :data:`MASK` for
those keys, and redacts the password part of ``scheme://user:pass@host`` URLs
for everything else.  Messages for malformed template lines never include the
line text.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "EnvExampleEntry",
    "EnvExampleError",
    "EnvCheckFinding",
    "EnvCheckReport",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Annotation types accepted after ``# type:``.  Unannotated variables are strings.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Finding kinds, in the order reports list them.
KINDS: tuple[str, ...] = ("missing_required", "extra_undocumented", "type_mismatch")

#: Placeholder printed in place of any secret or sensitive value.
MASK = "********"

#: Case-insensitive pattern for variable names that are treated as sensitive.
SENSITIVE_NAME_PATTERN = re.compile(
    r"SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE|CREDENTIAL|AUTH|API_?KEY|ACCESS_?KEY|(^|_)KEY$",
    re.IGNORECASE,
)

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_LINE_RE = re.compile(r"\s*(?:export\s+)?([^=\s]+)\s*=\s*(.*)\Z")
_TYPE_RE = re.compile(r"#\s*type:\s*([A-Za-z_]*)\s*\Z")
_INT_RE = re.compile(r"[+-]?\d+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_USERINFO_RE = re.compile(r"(://[^/:@\s]*:)([^@\s]*)(@)")
_MAX_SHOWN = 80


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example`` template."""


@dataclass(frozen=True)
class EnvExampleEntry:
    """One variable declared by a template."""

    key: str
    value: str
    type: str
    line: int
    secret: bool

    @property
    def required(self) -> bool:
        return self.value == ""

    @property
    def masked(self) -> bool:
        """True when the value must never be printed."""
        return self.secret or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvCheckFinding:
    """A single contract violation.  ``message`` never contains a raw secret."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvCheckReport:
    """Result of :func:`check_env_contract`; findings are sorted deterministically."""

    findings: tuple[EnvCheckFinding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        """Return a human-readable, masked summary."""
        if self.ok:
            return "env contract: OK"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines += [f"  [{f.kind}] {f.key}: {f.message}" for f in self.findings]
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "findings": [
                {"kind": f.kind, "key": f.key, "message": f.message} for f in self.findings
            ],
        }


def is_sensitive_name(key: str) -> bool:
    """Return True when a variable name looks like it holds a secret."""
    return SENSITIVE_NAME_PATTERN.search(key) is not None


def mask_value(key: str, value: str, *, secret: bool = False) -> str:
    """Return a printable form of ``value`` for diagnostics.

    Secret-annotated (``secret=True``) or sensitive-named keys always yield
    :data:`MASK`.  Other values have URL passwords redacted and are truncated.
    """
    if secret or is_sensitive_name(key):
        return MASK
    shown = _USERINFO_RE.sub(lambda m: m.group(1) + MASK + m.group(3), value)
    if len(shown) > _MAX_SHOWN:
        shown = shown[: _MAX_SHOWN - 3] + "..."
    return repr(shown)


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, comment) honouring quotes."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise EnvExampleError(f"line {lineno}: unterminated quoted value")
        value = raw[1:end]
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {lineno}: unexpected text after quoted value")
        return value, rest
    if raw.startswith("#"):
        return "", raw
    match = re.search(r"\s#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.start() :].strip()


def parse_env_example(text: str) -> tuple[EnvExampleEntry, ...]:
    """Parse a ``.env.example`` template into entries in file order."""
    entries: list[EnvExampleEntry] = []
    seen: set[str] = set()
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if match is None:
            raise EnvExampleError(f"line {lineno}: expected KEY=VALUE")
        key, raw = match.group(1), match.group(2)
        if not _NAME_RE.match(key):
            raise EnvExampleError(f"line {lineno}: invalid variable name")
        if key in seen:
            raise EnvExampleError(f"line {lineno}: duplicate variable {key!r}")
        seen.add(key)
        value, comment = _split_value(raw, lineno)
        var_type = "string"
        if comment:
            type_match = _TYPE_RE.match(comment)
            if type_match is not None:
                declared = type_match.group(1)
                if declared not in TYPES:
                    raise EnvExampleError(f"line {lineno}: unknown type annotation")
                var_type = declared
        entries.append(
            EnvExampleEntry(
                key=key,
                value=value,
                type=var_type,
                line=lineno,
                secret=var_type == "secret",
            )
        )
    return tuple(entries)


def _check_value(entry: EnvExampleEntry, value: str) -> str | None:
    """Return a mismatch description for ``value`` or None when it conforms."""
    if entry.type == "int":
        return None if _INT_RE.match(value) else "expected an integer"
    if entry.type == "bool":
        return None if value.lower() in _BOOL_VALUES else "expected a boolean"
    if entry.type == "url":
        parts = urlsplit(value)
        ok = parts.scheme in ("http", "https", "postgres", "postgresql", "redis", "amqp") and bool(
            parts.netloc
        )
        return None if ok else "expected a URL with scheme and host"
    return None  # string and secret accept any non-empty value


def check_env_contract(template: str, candidate: Mapping[str, Any]) -> EnvCheckReport:
    """Compare ``candidate`` runtime values with the ``template`` contract."""
    entries = parse_env_example(template)
    declared = {e.key: e for e in entries}

    values: dict[str, str] = {}
    for key, raw in candidate.items():
        if raw is None:
            continue
        if isinstance(raw, bool):
            text = "true" if raw else "false"
        else:
            text = str(raw)
        if text != "":
            values[str(key)] = text

    findings: list[EnvCheckFinding] = []
    for entry in entries:
        if entry.key not in values:
            if entry.required:
                findings.append(
                    EnvCheckFinding(
                        "missing_required",
                        entry.key,
                        f"required variable is not set (expected {entry.type})",
                    )
                )
            continue
        value = values[entry.key]
        problem = _check_value(entry, value)
        if problem is not None:
            shown = mask_value(entry.key, value, secret=entry.secret)
            findings.append(
                EnvCheckFinding(
                    "type_mismatch",
                    entry.key,
                    f"{problem}, got {shown}",
                )
            )

    for key in sorted(values):
        if key not in declared:
            findings.append(
                EnvCheckFinding(
                    "extra_undocumented",
                    key,
                    "variable is not declared in the template",
                )
            )

    order = {kind: i for i, kind in enumerate(KINDS)}
    findings.sort(key=lambda f: (order[f.kind], f.key))
    return EnvCheckReport(findings=tuple(findings))
