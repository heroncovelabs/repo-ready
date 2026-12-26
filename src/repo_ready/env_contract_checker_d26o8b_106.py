"""Check a runtime environment mapping against a ``.env.example`` contract.

:func:`parse_env_example` reads ``.env.example`` text into ordered
:class:`EnvVarSpec` entries.  Supported syntax:

- blank lines and full-line ``#`` comments are ignored;
- ``KEY=value`` with an optional leading ``export``;
- double-quoted values (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes) and
  single-quoted values (literal); a ``#`` inside quotes is part of the value;
- an inline comment after the value (preceded by whitespace for unquoted
  values) may carry ``type: int|bool|url|secret|str`` and the word
  ``optional``, e.g. ``PORT=8080  # type: int`` or
  ``API_TOKEN=  # type: secret, optional``.

Keys without an annotation have type ``str``.  Every key is required unless its
comment says ``optional``.

:func:`check_env_contract` validates a candidate mapping and returns findings
sorted by kind (:data:`KINDS` order) then key: ``missing`` required keys,
``extra`` undocumented keys and ``type_mismatch`` values.  A value is masked in
every finding when its key is annotated ``secret`` or its name looks sensitive
(see :func:`is_sensitive_name`), so raw secrets never reach diagnostic output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Finding kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

TYPES: frozenset[str] = frozenset({"str", "int", "bool", "url", "secret"})
MASK = "****"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSW(?:OR)?D|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH|SALT|COOKIE|SESSION",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def secret(self) -> bool:
        """Whether values of this variable must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``value`` is already masked when sensitive."""

    kind: str
    key: str
    message: str
    value: str | None = None


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``*_TOKEN``, ``DB_PASSWORD``...)."""
    return bool(_SENSITIVE_NAME.search(name))


def mask_value(value: str) -> str:
    """Return a fixed mask that reveals neither the content nor the length of ``value``."""
    return MASK


def _parse_quoted(text: str, line_no: int) -> tuple[str, str]:
    """Split ``text`` (starting with a quote) into ``(value, rest_after_quote)``."""
    quote = text[0]
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == quote:
            return "".join(chars), text[index + 1 :]
        if quote == '"' and char == "\\" and index + 1 < len(text):
            following = text[index + 1]
            chars.append(_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated {quote} quoted value")


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        value, rest = _parse_quoted(raw, line_no)
        rest = rest.strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, rest[1:]
    if raw.startswith("#"):
        return "", raw[1:]
    match = re.search(r"\s#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name, in file order.

    Raises:
        ValueError: On a malformed line, an invalid or duplicate key, an
            unterminated quote or an unknown ``type:`` annotation.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(raw_value, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {key!r}")
        specs[key] = EnvVarSpec(
            name=key,
            default=value,
            type=var_type,
            required=not _OPTIONAL.search(comment),
            line=line_no,
        )
    return specs


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INT.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOLS
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return bool(value)
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[EnvFinding]:
    """Validate ``env`` against ``specs`` from :func:`parse_env_example`.

    Returns findings sorted by kind (missing, extra, type_mismatch) then key; an
    empty list means ``env`` satisfies the contract.
    """
    findings: list[EnvFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(EnvFinding(MISSING, name, f"required key {name!r} is missing"))
            continue
        value = env[name]
        if not _matches_type(value, spec.type):
            shown = mask_value(value) if spec.secret else repr(value)
            findings.append(
                EnvFinding(
                    TYPE_MISMATCH,
                    name,
                    f"key {name!r} expects {spec.type}, got {shown}",
                    shown,
                )
            )
    for name in env:
        if name not in specs:
            findings.append(
                EnvFinding(EXTRA, name, f"key {name!r} is not documented in .env.example")
            )
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings one per line as ``kind: message``; ``"ok"`` when empty."""
    if not findings:
        return "ok"
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
