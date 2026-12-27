"""Check a runtime environment mapping against its ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvSpec` records;
:func:`check_env` validates a candidate mapping against them and returns an
:class:`EnvCheckReport` whose findings are sorted by key, then kind.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted; an unquoted value ends at a `` #`` inline comment.  The inline
comment may carry an annotation::

    PORT=8080            # type: int
    DEBUG="false"        # type: bool, optional
    DATABASE_URL=        # type: url
    API_TOKEN='changeme' # type: secret

``type:`` is one of :data:`TYPES` (default ``"str"``, accepting anything) and
the word ``optional`` marks a key that may be absent; every other key is
required.  Malformed lines, unknown types and duplicate keys raise
:class:`ValueError`, whose message never quotes the value.

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name matches
:data:`SENSITIVE_NAME`.  Sensitive values are rendered as :data:`MASK` in
every finding message and in :meth:`EnvCheckReport.format`, so raw secrets
never reach diagnostic output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "SENSITIVE_NAME",
    "TYPES",
    "EnvCheckReport",
    "EnvFinding",
    "EnvSpec",
    "check_env",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
]

#: Supported annotation types.
TYPES = ("str", "int", "bool", "url", "secret")

#: Finding kinds, in report order for a given key.
KINDS = ("missing", "extra", "type")

#: Fixed replacement for sensitive values; its length leaks nothing.
MASK = "********"

#: Key names treated as sensitive regardless of annotation.
SENSITIVE_NAME = re.compile(
    r"(SECRET|TOKEN|PASSWORD|PASSWD|PWD|CREDENTIAL|PRIVATE|API_?KEY|AUTH|SESSION|COOKIE|SALT)",
    re.IGNORECASE,
)

_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT = re.compile(r"[+-]?\d+")
_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from a ``.env.example`` file."""

    key: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive(self.key)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``message`` holds only masked values."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvCheckReport:
    """Sorted findings from :func:`check_env`."""

    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def by_kind(self, kind: str) -> tuple[EnvFinding, ...]:
        return tuple(f for f in self.findings if f.kind == kind)

    def format(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(f"{f.kind}: {f.key}: {f.message}" for f in self.findings)


def is_sensitive(key: str) -> bool:
    """Return whether ``key`` looks like it names a secret."""
    return SENSITIVE_NAME.search(key) is not None


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when sensitive."""
    return MASK if sensitive else repr(value)


def parse_env_example(text: str) -> tuple[EnvSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order."""
    specs: list[EnvSpec] = []
    seen: set[str] = set()
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {number}: expected KEY=VALUE")
        if key in seen:
            raise ValueError(f"line {number}: duplicate key {key}")
        seen.add(key)
        example, comment = _split_value(rest.strip(), number)
        specs.append(_build_spec(key, example, comment, number))
    return tuple(specs)


def _split_value(rest: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into its value and inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {number}: unterminated quoted value")
        value, tail = rest[1:end], rest[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return value, tail[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    value, _, comment = rest.partition(" #")
    return value.strip(), comment


def _build_spec(key: str, example: str, comment: str, number: int) -> EnvSpec:
    match = _TYPE_ANNOTATION.search(comment)
    kind = match.group(1).lower() if match else "str"
    if kind not in TYPES:
        raise ValueError(f"line {number}: unknown type {kind!r} for {key}")
    return EnvSpec(
        key=key,
        type=kind,
        required=_OPTIONAL.search(comment) is None,
        line=number,
        example=example,
    )


def _matches_type(value: str, kind: str) -> bool:
    if kind == "int":
        return _INT.fullmatch(value.strip()) is not None
    if kind == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if kind == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if kind == "secret":
        return value != ""
    return True


def check_env(specs: tuple[EnvSpec, ...] | list[EnvSpec], env: Mapping[str, str]) -> EnvCheckReport:
    """Validate ``env`` against ``specs`` for missing, extra and mistyped keys."""
    findings: list[EnvFinding] = []
    documented = {spec.key: spec for spec in specs}
    for spec in documented.values():
        if spec.key not in env:
            if spec.required:
                findings.append(EnvFinding("missing", spec.key, "required key is not set"))
            continue
        value = env[spec.key]
        if not _matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            findings.append(EnvFinding("type", spec.key, f"expected {spec.type}, got {shown}"))
    for key in env:
        if key not in documented:
            shown = mask_value(env[key], is_sensitive(key))
            findings.append(EnvFinding("extra", key, f"undocumented key (value {shown})"))
    findings.sort(key=lambda f: (f.key, KINDS.index(f.kind)))
    return EnvCheckReport(tuple(findings))
