"""Check a runtime environment mapping against an ``.env.example`` contract.

``parse_env_example(text)`` reads an ``.env.example`` file and returns one
``EnvSpec`` per documented key. It understands full-line comments, inline
comments, single- and double-quoted values, an optional ``export`` prefix and
inline type annotations of the form ``# type: int|bool|url|secret``.

``check_env_contract(spec, candidate)`` compares a candidate mapping against
the parsed contract and reports:

- ``missing_required``: a required key is absent or empty;
- ``extra_undocumented``: the candidate defines a key the contract does not
  document;
- ``type_mismatch``: a non-empty value does not match the key's type.

Masking: a key is *sensitive* when it is annotated ``type: secret`` or its name
looks secret-like (``*_KEY``, ``*TOKEN*``, ``*PASSWORD*``, ...). Values of
sensitive keys, of ``url`` and ``secret`` typed keys, and of undocumented keys
are never copied into a ``Diagnostic``; only ``int`` and ``bool`` values of
non-sensitive keys are shown, so raw secret values never appear in any report.

Only the Python standard library is used and results are deterministic
(diagnostics are sorted by key, then kind).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "VALID_TYPES",
    "Diagnostic",
    "EnvContractError",
    "EnvSpec",
    "check_env_contract",
    "format_report",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "********"
VALID_TYPES = frozenset({"str", "int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_TYPE_ANNOTATION = re.compile(r"\btype:\s*([A-Za-z]+)")
_OPTIONAL_MARK = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*$", re.IGNORECASE)
# Compacted (lower-case alphanumeric) name fragments that mark a key as sensitive.
_SENSITIVE_FRAGMENTS = (
    "secret",
    "password",
    "passwd",
    "token",
    "credential",
    "privatekey",
    "accesskey",
    "apikey",
)


class EnvContractError(ValueError):
    """Raised when an ``.env.example`` file cannot be parsed."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from an ``.env.example`` file."""

    key: str
    type: str
    required: bool
    default: str
    line: int
    sensitive: bool


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation. ``shown`` is a masked or omitted value, never raw secrets."""

    kind: str
    key: str
    message: str
    shown: str | None = None


def is_sensitive_name(key: str) -> bool:
    """Return True when a key name looks like it holds a secret."""
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    if compact.endswith("key"):
        return True
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(key: str, value: str) -> str:
    """Return ``value`` unchanged for non-sensitive keys, or ``MASK`` for sensitive ones."""
    return MASK if is_sensitive_name(key) else value


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, comment-text)."""
    rest = raw.lstrip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        i = 1
        while i < len(rest):
            ch = rest[i]
            if quote == '"' and ch == "\\" and i + 1 < len(rest):
                chars.append(rest[i + 1])
                i += 2
                continue
            if ch == quote:
                tail = rest[i + 1 :].strip()
                if tail and not tail.startswith("#"):
                    raise EnvContractError(f"line {line_no}: unexpected text after quoted value")
                return "".join(chars), tail[1:].strip() if tail else ""
            chars.append(ch)
            i += 1
        raise EnvContractError(f"line {line_no}: unterminated quoted value")
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    value = rest[: match.start()].strip()
    comment = rest[match.end() :].strip()
    return value, comment


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into a mapping of key name to ``EnvSpec``.

    A key is required when its value is empty and its comment does not say
    ``optional``. A non-empty default makes a key optional. Type defaults to
    ``str``; an unknown ``type:`` annotation is an error.
    """
    specs: dict[str, EnvSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export ") or stripped.startswith("export\t"):
            stripped = stripped[len("export") :].lstrip()
        if "=" not in stripped:
            raise EnvContractError(f"line {line_no}: expected KEY=value")
        key, _, raw = stripped.partition("=")
        key = key.strip()
        if not _KEY_RE.match(key):
            raise EnvContractError(f"line {line_no}: invalid key {key!r}")
        if key in specs:
            raise EnvContractError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(raw, line_no)
        annotation = _TYPE_ANNOTATION.search(comment)
        kind = annotation.group(1).lower() if annotation else "str"
        if kind not in VALID_TYPES:
            raise EnvContractError(f"line {line_no}: unknown type {kind!r} for {key}")
        optional = _OPTIONAL_MARK.search(comment) is not None
        specs[key] = EnvSpec(
            key=key,
            type=kind,
            required=(value == "" and not optional),
            default=value,
            line=line_no,
            sensitive=kind == "secret" or is_sensitive_name(key),
        )
    return specs


def _type_error(spec: EnvSpec, value: str) -> str | None:
    """Return an error message when ``value`` does not match the spec type, else None."""
    if spec.type == "int":
        if not _INT_RE.match(value):
            return f"{spec.key}: expected int"
    elif spec.type == "bool":
        if value.lower() not in _BOOL_VALUES:
            return f"{spec.key}: expected bool (true/false/1/0/yes/no/on/off)"
    elif spec.type == "url":
        parts = urlsplit(value)
        if not (_SCHEME_RE.match(parts.scheme or "") and parts.netloc and not re.search(r"\s", value)):
            return f"{spec.key}: expected url with scheme and host"
    return None


def _shown(spec: EnvSpec, value: str) -> str | None:
    """Return the value to display, or None when it must not be shown."""
    if spec.sensitive or spec.type not in ("int", "bool"):
        return None
    return value


def check_env_contract(
    spec: Mapping[str, EnvSpec],
    candidate: Mapping[str, str],
) -> list[Diagnostic]:
    """Compare ``candidate`` with the parsed contract ``spec``.

    Returns diagnostics sorted by key then kind. Empty values of optional keys
    are treated as unset and skip the type check.
    """
    found: list[Diagnostic] = []
    for key in sorted(spec):
        item = spec[key]
        raw = candidate.get(key)
        value = "" if raw is None else str(raw).strip()
        if value == "":
            if item.required:
                found.append(
                    Diagnostic(
                        kind="missing_required",
                        key=key,
                        message=f"{key}: required key is missing or empty",
                    )
                )
            continue
        error = _type_error(item, value)
        if error is not None:
            found.append(
                Diagnostic(
                    kind="type_mismatch",
                    key=key,
                    message=error,
                    shown=_shown(item, value),
                )
            )
    for key in sorted(candidate):
        if key not in spec:
            found.append(
                Diagnostic(
                    kind="extra_undocumented",
                    key=key,
                    message=f"{key}: not documented in .env.example",
                )
            )
    found.sort(key=lambda d: (d.key, d.kind))
    return found


def format_report(diagnostics: list[Diagnostic]) -> str:
    """Render diagnostics as text. Only masked or omitted values can appear."""
    if not diagnostics:
        return "env contract: ok"
    lines = [f"env contract: {len(diagnostics)} problem(s)"]
    for diag in diagnostics:
        suffix = f" [value: {diag.shown}]" if diag.shown is not None else ""
        lines.append(f"- [{diag.kind}] {diag.message}{suffix}")
    return "\n".join(lines)
