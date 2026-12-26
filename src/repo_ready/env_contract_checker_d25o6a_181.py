"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file into a mapping of
:class:`EnvSpec` records. ``check_env_contract(example, candidate)`` compares a
candidate environment mapping with those specs and reports:

- ``missing``: a required key is absent or empty. A key is required when its
  example value is empty;
- ``extra``: a candidate key that the example does not document;
- ``type``: a non-empty value that does not match the key's annotated type.

Template syntax
---------------
Blank lines and ``#`` comment lines are skipped. Other lines read
``KEY=VALUE``, optionally prefixed with ``export``. Values may be single or
double quoted. An unquoted value ends at an inline `` #`` comment. An inline
comment may carry a type annotation, ``# type: int|bool|url|secret``.

Masking
-------
A key is sensitive when it is annotated ``type: secret`` or its name contains a
sensitive fragment such as ``SECRET``, ``TOKEN`` or ``PASSWORD``. Values of
sensitive keys never appear in any diagnostic; they are replaced by
:data:`MASK`. Diagnostics never include the raw value of a sensitive key, and
parse errors cite only line numbers, key names and type names.

Only the Python standard library is used, and results are deterministic:
findings are sorted by kind, then by key.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "MASK",
    "TYPES",
    "ContractReport",
    "EnvExampleError",
    "EnvSpec",
    "Finding",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "********"
TYPES = frozenset({"int", "bool", "url", "secret"})

FindingKind = Literal["missing", "extra", "type"]
_KIND_ORDER: dict[str, int] = {"missing": 0, "extra": 1, "type": 2}

# Fragments of a compacted (upper-cased, alphanumeric-only) key name marking it sensitive.
_SENSITIVE_FRAGMENTS = ("ACCESSKEY", "APIKEY", "CREDENTIAL", "PASSWD", "PASSWORD", "PRIVATEKEY", "PWD", "SECRET", "TOKEN")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
_TYPE_ANNOTATION_RE = re.compile(r"\btype:\s*([A-Za-z]+)\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s/?#]+\S*")


class EnvExampleError(ValueError):
    """Raised when a ``.env.example`` file cannot be parsed."""


@dataclass(frozen=True)
class EnvSpec:
    """A variable documented by a ``.env.example`` file."""

    name: str
    default: str
    type_name: str | None
    required: bool
    sensitive: bool
    line: int


@dataclass(frozen=True)
class Finding:
    """One contract violation. ``message`` never contains a raw sensitive value."""

    kind: FindingKind
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Sorted findings from :func:`check_env_contract`."""

    findings: tuple[Finding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        if self.ok:
            return "env contract: OK"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"- [{f.kind}] {f.key}: {f.message}" for f in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return True when a variable name looks like it holds a secret."""
    compact = re.sub(r"[^A-Za-z0-9]", "", name).upper()
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def _parse_value(raw: str, lineno: int) -> tuple[str, str | None]:
    """Split the raw text after ``=`` into (value, comment-or-None)."""
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        i = 1
        chars: list[str] = []
        while i < len(raw):
            ch = raw[i]
            if ch == "\\" and quote == '"' and i + 1 < len(raw):
                chars.append(raw[i + 1])
                i += 2
                continue
            if ch == quote:
                break
            chars.append(ch)
            i += 1
        else:
            raise EnvExampleError(f"line {lineno}: unterminated quoted value")
        rest = raw[i + 1 :].strip()
        if not rest:
            return "".join(chars), None
        if not rest.startswith("#"):
            raise EnvExampleError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), rest[1:]

    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), None
    value = raw[: match.start()].strip()
    comment = raw[match.end() :]
    return value, comment


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name.

    Raises :class:`EnvExampleError` on malformed lines, duplicate keys, or an
    unknown ``type:`` annotation.
    """
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export ") or stripped.startswith("export\t"):
            stripped = stripped[len("export") :].lstrip()
        if "=" not in stripped:
            raise EnvExampleError(f"line {lineno}: expected KEY=VALUE")
        key, _, raw = stripped.partition("=")
        key = key.strip()
        if not _KEY_RE.fullmatch(key):
            raise EnvExampleError(f"line {lineno}: invalid variable name")
        if key in specs:
            raise EnvExampleError(f"line {lineno}: duplicate key {key}")

        value, comment = _parse_value(raw.lstrip(), lineno)
        type_name: str | None = None
        if comment is not None:
            annotation = _TYPE_ANNOTATION_RE.search(comment)
            if annotation is not None:
                type_name = annotation.group(1).lower()
                if type_name not in TYPES:
                    raise EnvExampleError(f"line {lineno}: unknown type annotation {type_name}")

        sensitive = type_name == "secret" or is_sensitive_name(key)
        specs[key] = EnvSpec(
            name=key,
            default=value,
            type_name=type_name,
            required=value == "",
            sensitive=sensitive,
            line=lineno,
        )
    return specs


def _display(spec: EnvSpec | None, value: str) -> str:
    if spec is not None and spec.sensitive:
        return MASK
    return repr(value)


def _type_ok(type_name: str, value: str) -> bool:
    if type_name == "int":
        return _INT_RE.fullmatch(value) is not None
    if type_name == "bool":
        return value.lower() in _BOOL_VALUES
    if type_name == "url":
        return _URL_RE.fullmatch(value) is not None
    return True  # secret: any non-empty value is acceptable


def check_env_contract(example: str | Mapping[str, EnvSpec], candidate: Mapping[str, object]) -> ContractReport:
    """Compare a candidate environment mapping with an example contract.

    ``example`` is either ``.env.example`` text or the mapping returned by
    :func:`parse_env_example`. Empty candidate values count as unset.
    """
    specs = parse_env_example(example) if isinstance(example, str) else dict(example)
    findings: list[Finding] = []

    for name in sorted(specs):
        spec = specs[name]
        raw = candidate.get(name)
        value = "" if raw is None else str(raw)
        if value == "":
            if spec.required:
                findings.append(Finding("missing", name, "required key is missing or empty"))
            continue
        if spec.type_name is not None and not _type_ok(spec.type_name, value):
            findings.append(
                Finding(
                    "type",
                    name,
                    f"expected {spec.type_name}, got {_display(spec, value)}",
                )
            )

    for name in sorted(candidate):
        if name not in specs:
            findings.append(Finding("extra", name, "variable is not documented in the example"))

    findings.sort(key=lambda f: (_KIND_ORDER[f.kind], f.key))
    return ContractReport(tuple(findings))
