"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file and returns an
``EnvContract``. Supported syntax per line:

- blank lines and full-line comments (``#`` at the start, after optional
  whitespace) are ignored;
- ``KEY=VALUE`` (an optional leading ``export `` is accepted); values may be
  unquoted, ``"double quoted"`` or ``'single quoted'``; an unquoted ``#``
  preceded by whitespace starts an inline comment;
- inline type annotations written as a trailing comment, ``# type: T`` where
  ``T`` is one of ``int``, ``bool``, ``url`` or ``secret``.

A key with an empty value is required; a key with a non-empty value is optional
and that value is its documented default. A key is secret when it is annotated
``# type: secret`` or its name looks sensitive (``API_KEY``, ``DB_PASSWORD``,
``clientSecret``, ...).

``check_env_contract(contract, candidate)`` compares a mapping of runtime
values against the contract and returns an ``EnvContractReport`` listing
missing required keys, extra undocumented keys and type mismatches.

Diagnostics never contain raw values: type errors name the key and expected
type only, and secret values are rendered as ``MASK``. Output is deterministic
and only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "EnvContract",
    "EnvContractError",
    "EnvContractReport",
    "EnvVar",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "render_report",
]

MASK = "****"

_TYPES = frozenset({"int", "bool", "url", "secret"})
_SENSITIVE_FRAGMENTS = ("accesskey", "apikey", "credential", "passwd", "password", "privatekey", "secret", "token")
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_TYPE_ANNOTATION = re.compile(r"#\s*type:\s*([A-Za-z]+)\s*$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvContractError(ValueError):
    """Raised when a ``.env.example`` file cannot be parsed."""


@dataclass(frozen=True)
class EnvVar:
    """One documented variable. ``line`` is 1-based."""

    name: str
    type: str  # "str", "int", "bool", "url" or "secret"
    required: bool
    default: str | None
    secret: bool
    line: int


@dataclass(frozen=True)
class EnvContract:
    """Parsed ``.env.example``: variables keyed by name, in file order."""

    variables: tuple[EnvVar, ...]

    def get(self, name: str) -> EnvVar | None:
        for var in self.variables:
            if var.name == name:
                return var
        return None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(var.name for var in self.variables)


@dataclass(frozen=True)
class EnvContractReport:
    """Result of a check. Every entry is a deterministic, value-free message."""

    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    type_errors: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.type_errors)


def is_sensitive_name(name: str) -> bool:
    """True when a variable name looks like it holds a secret."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(name: str, value: str, *, secret: bool | None = None) -> str:
    """Return ``value`` unchanged for ordinary keys, or ``MASK`` for secret ones.

    ``secret`` defaults to ``is_sensitive_name(name)``. Empty values are shown as
    ``""`` because emptiness is not sensitive information.
    """
    is_secret = is_sensitive_name(name) if secret is None else secret
    if is_secret and value:
        return MASK
    return value


def _strip_comment_and_quotes(raw: str, lineno: int) -> tuple[str, str | None]:
    """Split the right-hand side into (value, trailing comment or None)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise EnvContractError(f"line {lineno}: unterminated quoted value")
        value = raw[1:end]
        rest = raw[end + 1 :].strip()
        if not rest:
            return value, None
        if not rest.startswith("#"):
            raise EnvContractError(f"line {lineno}: unexpected text after quoted value")
        return value, rest
    match = re.search(r"(?:^|\s)#", raw)
    if match:
        return raw[: match.start()].strip(), raw[match.start() :].strip()
    return raw, None


def parse_env_example(text: str) -> EnvContract:
    """Parse ``.env.example`` text into an ``EnvContract``.

    Raises ``EnvContractError`` on malformed lines, invalid key names, unknown
    ``# type:`` annotations or duplicate keys.
    """
    variables: list[EnvVar] = []
    seen: set[str] = set()
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        body = stripped[len("export ") :].lstrip() if stripped.startswith("export ") else stripped
        if "=" not in body:
            raise EnvContractError(f"line {lineno}: expected KEY=VALUE")
        name, _, raw_value = body.partition("=")
        name = name.strip()
        if not _KEY_RE.match(name):
            raise EnvContractError(f"line {lineno}: invalid variable name {name!r}")
        if name in seen:
            raise EnvContractError(f"line {lineno}: duplicate variable {name}")
        seen.add(name)

        value, comment = _strip_comment_and_quotes(raw_value, lineno)
        declared_type = "str"
        if comment is not None:
            annotation = _TYPE_ANNOTATION.search(comment)
            if annotation:
                declared_type = annotation.group(1).lower()
                if declared_type not in _TYPES:
                    raise EnvContractError(f"line {lineno}: unknown type annotation {annotation.group(1)!r}")
        secret = declared_type == "secret" or is_sensitive_name(name)
        variables.append(
            EnvVar(
                name=name,
                type=declared_type,
                required=value == "",
                default=None if value == "" else value,
                secret=secret,
                line=lineno,
            )
        )
    return EnvContract(tuple(variables))


def _type_ok(declared: str, value: str) -> bool:
    if declared == "int":
        return bool(_INT_RE.match(value))
    if declared == "bool":
        return value.lower() in _BOOL_VALUES
    if declared == "url":
        parts = urlsplit(value)
        return bool(parts.scheme) and bool(parts.netloc) and " " not in value
    if declared == "secret":
        return True
    return True


def check_env_contract(contract: EnvContract, candidate: Mapping[str, str]) -> EnvContractReport:
    """Compare runtime ``candidate`` values with ``contract``.

    - ``missing``: required variables absent from ``candidate`` or blank;
    - ``extra``: candidate keys the contract does not document;
    - ``type_errors``: present, non-blank values that do not match their type.

    Messages name keys and types only; values are never included.
    """
    missing: list[str] = []
    type_errors: list[str] = []
    for var in contract.variables:
        value = candidate.get(var.name)
        if value is None or value.strip() == "":
            if var.required:
                missing.append(var.name)
            continue
        if not _type_ok(var.type, value):
            type_errors.append(f"{var.name}: expected {var.type}")
    documented = set(contract.names)
    extra = sorted(key for key in candidate if key not in documented)
    return EnvContractReport(
        missing=tuple(missing),
        extra=tuple(extra),
        type_errors=tuple(type_errors),
    )


def render_report(contract: EnvContract, candidate: Mapping[str, str], report: EnvContractReport) -> str:
    """Human-readable, masked rendering of ``report`` (deterministic)."""
    lines: list[str] = []
    for name in report.missing:
        lines.append(f"missing: {name}")
    for name in report.extra:
        lines.append(f"extra: {name}")
    for entry in report.type_errors:
        name = entry.split(":", 1)[0]
        var = contract.get(name)
        shown = mask_value(name, candidate.get(name, ""), secret=var.secret if var else None)
        lines.append(f"type: {entry} (got {shown!r})")
    if not lines:
        lines.append("ok")
    return "\n".join(lines)
