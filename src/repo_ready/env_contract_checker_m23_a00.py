"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: nothing is read from ``os.environ``
or the file system.  :func:`parse_env_example` turns ``.env.example`` text into
an ordered contract of :class:`EnvVar` entries, and :func:`check_env_contract`
compares a candidate mapping with it, returning sorted :class:`EnvFinding`
diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=VALUE``, optionally prefixed with ``export``.
- ``VALUE`` may be unquoted (trailing whitespace and an inline ``# comment``
  preceded by whitespace are dropped), single-quoted (taken literally) or
  double-quoted (``\\n``, ``\\t``, ``\\"`` and ``\\\\`` escapes are decoded).
- An inline comment may annotate the type with ``type: int``, ``type: bool``,
  ``type: url`` or ``type: secret``; unannotated keys are ``str``.  The word
  ``optional`` in the inline comment marks the key as not required, e.g.
  ``PORT=8000  # type: int, optional``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number (and key, where known), never the value.

Diagnostics
-----------
Findings have a ``kind`` from :data:`KINDS`: ``missing_key`` (a required key
is absent), ``extra_key`` (a candidate key the contract does not document) and
``type_mismatch`` (a value does not match the annotated type).  They are sorted
by kind, then key.  A value is shown in a message only for a type mismatch, and
a value is masked as :data:`MASK` whenever its key is annotated ``secret`` or
has a sensitive name (see :func:`is_sensitive_name`).  Credentials embedded in
the userinfo of a URL are masked too.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPE_MISMATCH",
    "TYPES",
    "EnvFinding",
    "EnvVar",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types; ``str`` is the default for unannotated keys.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Fixed replacement for masked values, so not even their length leaks.
MASK = "****"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?[0-9]+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_USERINFO = re.compile(r"(://)[^/@\s]*@")
_DOUBLE_QUOTE_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "$": "$"}
#: Name parts (split on ``_``) that mark a key as holding a sensitive value.
_SENSITIVE_PARTS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CERT",
        "COOKIE",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "SESSION",
        "SIGNATURE",
        "TOKEN",
    }
)


@dataclass(frozen=True)
class EnvVar:
    """One documented key of a ``.env.example`` contract.

    ``example`` holds the example value and is left out of ``repr`` so a
    secret placeholder never leaks through logging of the contract.
    """

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One diagnostic of :func:`check_env_contract`; ``message`` is already masked."""

    kind: str
    key: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``DB_PASSWORD``, ``API_KEY``)."""
    return any(part in _SENSITIVE_PARTS for part in name.upper().split("_"))


def _parse_double_quoted(body: str, line_no: int) -> tuple[str, str]:
    """Decode a double-quoted value starting after the opening quote; return ``(value, rest)``."""
    chars: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            following = body[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == '"':
            return "".join(chars), body[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, inline_comment)`` for the text after ``=``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        if raw[0] == '"':
            value, rest = _parse_double_quoted(raw[1:], line_no)
        else:
            close = raw.find("'", 1)
            if close < 0:
                raise ValueError(f"line {line_no}: unterminated single-quoted value")
            value, rest = raw[1:close], raw[close + 1 :]
        rest = rest.strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, rest[1:].strip()
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :].strip()


def parse_env_example(text: str) -> dict[str, EnvVar]:
    """Parse ``.env.example`` text into a contract keyed by name, in file order.

    Raises:
        ValueError: For a line that is not ``KEY=VALUE``, an invalid key, an
            unterminated quote, an unknown ``type:`` or a duplicate key.  The
            message never includes the value.
    """
    contract: dict[str, EnvVar] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export ") or stripped.startswith("export\t"):
            stripped = stripped[len("export") :].lstrip()
        name, sep, raw_value = stripped.partition("=")
        name = name.strip()
        if not sep or not _KEY.fullmatch(name):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if name in contract:
            raise ValueError(f"line {line_no}: duplicate key {name!r}")
        value, comment = _split_value(raw_value, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for key {name!r}")
        contract[name] = EnvVar(
            name=name,
            type=var_type,
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
            example=value,
        )
    return contract


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOLS
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return bool(value)
    return True


def _display(value: str, sensitive: bool) -> str:
    """Return ``value`` as it may appear in a diagnostic."""
    if sensitive:
        return MASK
    return repr(_URL_USERINFO.sub(r"\1" + MASK + "@", value))


def check_env_contract(
    contract: Mapping[str, EnvVar] | str, env: Mapping[str, str]
) -> list[EnvFinding]:
    """Validate the candidate mapping ``env`` against ``contract``.

    Args:
        contract: The result of :func:`parse_env_example`, or ``.env.example``
            text to parse.
        env: The candidate environment, mapping names to string values.

    Returns:
        :class:`EnvFinding` diagnostics sorted by kind (:data:`KINDS` order),
        then key; an empty list means ``env`` satisfies the contract.

    Raises:
        TypeError: When a key or value of ``env`` is not a string.
        ValueError: When ``contract`` text cannot be parsed.
    """
    if isinstance(contract, str):
        contract = parse_env_example(contract)
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("environment keys and values must be strings")

    findings: list[EnvFinding] = []
    for name, var in contract.items():
        if name not in env:
            if var.required:
                findings.append(
                    EnvFinding(MISSING_KEY, name, f"required key {name!r} is missing")
                )
            continue
        value = env[name]
        if not _matches_type(value, var.type):
            shown = _display(value, var.sensitive)
            findings.append(
                EnvFinding(
                    TYPE_MISMATCH,
                    name,
                    f"key {name!r} expects type {var.type}, got {shown}",
                )
            )
    for name in env:
        if name not in contract:
            findings.append(
                EnvFinding(EXTRA_KEY, name, f"key {name!r} is not documented in .env.example")
            )
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings as one ``kind: message`` line each (``"ok"`` when there are none)."""
    if not findings:
        return "ok"
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
