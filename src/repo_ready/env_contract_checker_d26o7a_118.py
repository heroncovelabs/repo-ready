"""Check a runtime environment mapping against an ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file and returns one
``EnvSpec`` per documented key. Supported syntax:

- full-line comments (``# ...``) and blank lines;
- an optional ``export`` prefix, ``KEY=value`` assignments, and whitespace
  around ``=``;
- single- or double-quoted values (``#`` inside quotes is literal) and
  unquoted values with a trailing `` # comment``;
- inline type annotations in the trailing comment:
  ``# type: int | bool | url | secret``.

A key whose documented value is empty is *required*; a key with a non-empty
documented value is optional and that value is its default.

``check_env_contract(example_text, candidate)`` compares a candidate mapping
(for example ``os.environ``) with the contract and reports:

- ``missing-required``: a required key is absent or empty in the candidate;
- ``extra-undocumented``: a candidate key that the example does not document;
- ``type-mismatch``: a non-empty value that does not satisfy its annotated type.

Secret-annotated keys and keys with sensitive names (password, token, secret,
api key, ...) are masked: no diagnostic, message, or rendered report ever
contains their raw values. Diagnostics for other keys show the offending value
only when it is short and printable. Output is sorted, so reports are
deterministic. Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "ContractReport",
    "Diagnostic",
    "EnvExampleError",
    "EnvSpec",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "********"
SUPPORTED_TYPES = frozenset({"int", "bool", "url", "secret"})

# Lower-cased, alphanumeric-only fragments that mark a key name as sensitive.
_SENSITIVE_FRAGMENTS = (
    "accesskey",
    "apikey",
    "auth",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"#\s*type:\s*([A-Za-z]+)\s*$", re.IGNORECASE)
_INLINE_COMMENT = re.compile(r"\s#")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT = re.compile(r"[+-]?\d+")
_SHORT_DISPLAY_LIMIT = 32


class EnvExampleError(ValueError):
    """Raised when an ``.env.example`` file is malformed. Messages never echo values."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from an ``.env.example`` file."""

    key: str
    default: str
    type: str | None
    line: int

    @property
    def required(self) -> bool:
        return self.default == ""

    @property
    def secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation. ``value`` is already masked when the key is sensitive."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"[{self.kind}] {self.key}: {self.message}"


@dataclass(frozen=True)
class ContractReport:
    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def render(self) -> str:
        if self.ok:
            return "env contract: ok"
        lines = [f"env contract: {len(self.diagnostics)} problem(s)"]
        lines.extend(str(d) for d in self.diagnostics)
        return "\n".join(lines)


def is_sensitive_name(key: str) -> bool:
    """True when the key name looks like it holds a credential."""
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(key: str, value: str, *, secret: bool = False) -> str:
    """Return a display form of ``value`` that is safe for diagnostics."""
    if secret or is_sensitive_name(key):
        return MASK
    if value and len(value) <= _SHORT_DISPLAY_LIMIT and value.isprintable():
        return repr(value)
    return f"<{len(value)} chars>"


def _unquote(raw: str, line_no: int) -> tuple[str, str | None]:
    """Split the raw text after ``=`` into (value, trailing comment or None)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        i = 1
        chars: list[str] = []
        while i < len(raw):
            ch = raw[i]
            if quote == '"' and ch == "\\" and i + 1 < len(raw) and raw[i + 1] in ('"', "\\"):
                chars.append(raw[i + 1])
                i += 2
                continue
            if ch == quote:
                rest = raw[i + 1 :].strip()
                if rest and not rest.startswith("#"):
                    raise EnvExampleError(f"line {line_no}: unexpected text after closing quote")
                return "".join(chars), (rest or None)
            chars.append(ch)
            i += 1
        raise EnvExampleError(f"line {line_no}: unterminated quoted value")

    match = _INLINE_COMMENT.search(raw)
    if match:
        value = raw[: match.start()].strip()
        comment = raw[match.start() :].strip()
        return value, comment
    if raw.startswith("#"):
        return "", raw
    return raw, None


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into ``{key: EnvSpec}``.

    Raises ``EnvExampleError`` for malformed assignments, duplicate keys, or
    unsupported ``# type:`` annotations.
    """
    specs: dict[str, EnvSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        body = stripped[len("export ") :].lstrip() if stripped.startswith("export ") else stripped
        if "=" not in body:
            raise EnvExampleError(f"line {line_no}: expected KEY=value")
        name, _, raw_value = body.partition("=")
        key = name.strip()
        if not _KEY.fullmatch(key):
            raise EnvExampleError(f"line {line_no}: invalid key name")
        if key in specs:
            raise EnvExampleError(f"line {line_no}: duplicate key {key}")

        value, comment = _unquote(raw_value, line_no)
        type_name: str | None = None
        if comment is not None:
            annotation = _TYPE_ANNOTATION.search(comment)
            if annotation:
                type_name = annotation.group(1).lower()
                if type_name not in SUPPORTED_TYPES:
                    raise EnvExampleError(f"line {line_no}: unsupported type annotation")
        specs[key] = EnvSpec(key=key, default=value, type=type_name, line=line_no)
    return specs


def _type_error(spec: EnvSpec, value: str) -> str | None:
    """Return a message when ``value`` violates the spec's type, else None."""
    kind = spec.type
    if kind is None:
        return None
    if kind == "int":
        ok = bool(_INT.fullmatch(value))
    elif kind == "bool":
        ok = value.lower() in _BOOL_WORDS
    elif kind == "url":
        parts = urlsplit(value)
        ok = bool(parts.scheme) and bool(parts.netloc) and value.isprintable() and not any(c.isspace() for c in value)
    elif kind == "secret":
        ok = bool(value.strip())
    else:  # pragma: no cover - guarded by parse_env_example
        ok = True
    if ok:
        return None
    return f"expected {kind}, got {mask_value(spec.key, value, secret=spec.secret)}"


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare ``candidate`` with the contract documented in ``example_text``."""
    specs = parse_env_example(example_text)
    diagnostics: list[Diagnostic] = []

    for key in sorted(specs):
        spec = specs[key]
        value = candidate.get(key)
        if value is None or value == "":
            if spec.required:
                diagnostics.append(Diagnostic("missing-required", key, "required key is missing or empty"))
            continue
        message = _type_error(spec, value)
        if message is not None:
            diagnostics.append(Diagnostic("type-mismatch", key, message))

    for key in sorted(candidate):
        if key not in specs:
            shown = mask_value(key, str(candidate[key]))
            diagnostics.append(Diagnostic("extra-undocumented", key, f"key is not documented in .env.example (value {shown})"))

    diagnostics.sort(key=lambda d: (d.key, d.kind, d.message))
    return ContractReport(tuple(diagnostics))
