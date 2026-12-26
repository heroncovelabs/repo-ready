"""Check a runtime environment mapping against an ``.env.example`` contract.

Pure standard library and fully deterministic.  Typical use::

    spec = parse_env_example(Path(".env.example").read_text())
    report = check_env_contract(spec, os.environ)
    print(report.format())

Contract rules
--------------
* ``KEY=value`` lines define keys; ``export KEY=value`` is accepted.  Blank
  lines and lines starting with ``#`` are comments.
* Values may be bare, ``'single quoted'`` (literal) or ``"double quoted"``
  (supports ``\\"`` and ``\\\\`` escapes).  A bare value ends at an inline
  ``#`` that is preceded by whitespace.
* An inline comment may carry a type annotation ``# type: T`` where ``T`` is
  one of ``int``, ``bool``, ``url`` or ``secret``.  Keys without one are
  untyped strings.
* A key whose example value is empty is **required**; a key with an example
  value is optional.  An empty candidate value counts as absent for required
  keys and as unset (no type check) for optional keys.
* Keys named like credentials (``PASSWORD``, ``TOKEN``, ``SECRET``, ``API_KEY``,
  ...) and every ``secret``-typed key are sensitive.

Diagnostics never contain runtime values: type mismatches name the expected
type only, and sensitive values are replaced by :data:`MASK`.  Parse errors
cite line numbers but never the line text.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "EnvContractError",
    "EnvContractReport",
    "EnvIssue",
    "EnvSpec",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "********"

EnvType = Literal["str", "int", "bool", "url", "secret"]
IssueKind = Literal["missing_required", "extra_undocumented", "type_mismatch"]

_VALID_TYPES: frozenset[str] = frozenset({"int", "bool", "url", "secret"})
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_TYPE_ANNOTATION_RE = re.compile(r"(?<![A-Za-z0-9_])type\s*:\s*([A-Za-z]+)\b", re.IGNORECASE)
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT_RE = re.compile(r"[+-]?\d+")

# Fragments of a compacted (lower-cased, alphanumeric-only) key name marking it sensitive.
_SENSITIVE_FRAGMENTS = (
    "accesskey",
    "apikey",
    "auth",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "sessionkey",
    "token",
)


class EnvContractError(ValueError):
    """Raised when an ``.env.example`` file cannot be parsed."""


@dataclass(frozen=True)
class EnvSpec:
    """One key documented in ``.env.example``."""

    name: str
    type: EnvType
    required: bool
    example: str
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvIssue:
    """A single contract violation.  ``detail`` never contains a raw value."""

    kind: IssueKind
    key: str
    detail: str


@dataclass(frozen=True)
class EnvContractReport:
    issues: tuple[EnvIssue, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues

    def by_kind(self, kind: IssueKind) -> tuple[EnvIssue, ...]:
        return tuple(issue for issue in self.issues if issue.kind == kind)

    def format(self) -> str:
        """Deterministic, masked, human-readable summary."""
        if self.ok:
            return "env contract: ok"
        lines = [f"env contract: {len(self.issues)} issue(s)"]
        for issue in self.issues:
            lines.append(f"- [{issue.kind}] {issue.key}: {issue.detail}")
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """True when an environment key name looks like it holds a credential."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(key: str, value: str, *, sensitive: bool = False) -> str:
    """Return ``value`` unless the key (or ``sensitive``) marks it secret, then :data:`MASK`."""
    if sensitive or is_sensitive_name(key):
        return MASK if value else ""
    return value


def _parse_value(raw: str, lineno: int) -> tuple[str, str | None]:
    """Split the right-hand side into (value, inline comment or None)."""
    stripped = raw.strip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        chars: list[str] = []
        i = 1
        closed = False
        while i < len(stripped):
            ch = stripped[i]
            if quote == '"' and ch == "\\" and i + 1 < len(stripped) and stripped[i + 1] in ('"', "\\"):
                chars.append(stripped[i + 1])
                i += 2
                continue
            if ch == quote:
                closed = True
                i += 1
                break
            chars.append(ch)
            i += 1
        if not closed:
            raise EnvContractError(f"line {lineno}: unterminated quoted value")
        rest = stripped[i:].strip()
        if rest and not rest.startswith("#"):
            raise EnvContractError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), (rest[1:].strip() if rest else None)

    match = re.search(r"\s#", raw)
    if match:
        return raw[: match.start()].strip(), raw[match.end() :].strip()
    return stripped, None


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvSpec] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            raise EnvContractError(f"line {lineno}: expected KEY=value")
        name, _, raw_value = line.partition("=")
        name = name.strip()
        if not _KEY_RE.match(name):
            raise EnvContractError(f"line {lineno}: invalid key name")
        if name in specs:
            raise EnvContractError(f"line {lineno}: duplicate key {name}")
        value, comment = _parse_value(raw_value, lineno)
        env_type: str = "str"
        if comment is not None:
            found = _TYPE_ANNOTATION_RE.search(comment)
            if found:
                env_type = found.group(1).lower()
                if env_type not in _VALID_TYPES:
                    raise EnvContractError(f"line {lineno}: unknown type annotation")
        specs[name] = EnvSpec(
            name=name,
            type=env_type,  # type: ignore[arg-type]
            required=value == "",
            example=value,
            line=lineno,
        )
    return specs


def _type_ok(env_type: str, value: str) -> bool:
    if env_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if env_type == "bool":
        return value.lower() in _BOOL_WORDS
    if env_type == "url":
        if not value or any(ch.isspace() for ch in value):
            return False
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(parts.scheme) and bool(parts.netloc)
    return True


_EXPECTED = {
    "int": "an integer",
    "bool": "a boolean (true/false/1/0/yes/no/on/off)",
    "url": "an absolute URL with scheme and host",
    "secret": "a non-empty secret",
}


def check_env_contract(
    spec: Mapping[str, EnvSpec] | str,
    candidate: Mapping[str, object],
) -> EnvContractReport:
    """Compare ``candidate`` runtime values with the contract.

    ``spec`` is either the mapping returned by :func:`parse_env_example` or the
    raw ``.env.example`` text.  Issues are ordered: missing required keys,
    then type mismatches, then extra undocumented keys, each sorted by name.
    """
    specs = parse_env_example(spec) if isinstance(spec, str) else dict(spec)
    values: dict[str, str] = {}
    for key, value in candidate.items():
        values[str(key)] = "" if value is None else str(value)

    issues: list[EnvIssue] = []
    for name in sorted(specs):
        s = specs[name]
        if s.required and values.get(name, "") == "":
            issues.append(EnvIssue("missing_required", name, "required key is missing or empty"))

    for name in sorted(specs):
        s = specs[name]
        value = values.get(name, "")
        if value == "" or s.type == "str":
            continue
        if not _type_ok(s.type, value):
            issues.append(
                EnvIssue(
                    "type_mismatch",
                    name,
                    f"expected {_EXPECTED[s.type]}",
                )
            )

    for name in sorted(values):
        if name not in specs:
            issues.append(EnvIssue("extra_undocumented", name, "key is not documented in .env.example"))

    return EnvContractReport(issues=tuple(issues))
