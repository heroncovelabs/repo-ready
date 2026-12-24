"""Check a runtime environment mapping against a documented ``.env.example``.

Pure standard library and deterministic.  :func:`parse_env_example` turns
``.env.example`` text into an ordered mapping of :class:`EnvVarSpec`, and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a sorted list of :class:`EnvFinding`:

- ``missing``: a required documented key is absent from the candidate;
- ``extra``: the candidate holds a key the example does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` per line, optionally prefixed with ``export``.  Blank lines
and lines starting with ``#`` are ignored.  Values may be single- or
double-quoted (a ``#`` inside quotes is part of the value); for unquoted values
a ``#`` preceded by whitespace starts an inline comment.  An inline comment may
carry ``type: <name>`` with a name from :data:`TYPES` (default ``str``) and the
word ``optional`` to mark the key as not required::

    PORT=8000            # type: int
    DEBUG="false"        # type: bool, optional
    API_TOKEN=changeme   # type: secret

Masking
-------
A value is sensitive when its key is annotated ``type: secret`` or its name
contains a sensitive word such as ``PASSWORD``, ``TOKEN`` or ``SECRET``
(see :func:`is_sensitive_name`).  Sensitive values are rendered as
:data:`MASK` in every finding message, so raw values never reach diagnostics.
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
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported ``# type:`` annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every sensitive value; fixed length so nothing leaks.
MASK = "******"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_WORDS = frozenset(
    {"SECRET", "PASSWORD", "PASSWD", "PWD", "TOKEN", "CREDENTIAL", "CREDENTIALS", "PRIVATE", "APIKEY"}
)
_SENSITIVE_PAIRS = (("API", "KEY"), ("ACCESS", "KEY"), ("SECRET", "KEY"), ("PRIVATE", "KEY"))
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def secret(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``message`` never contains a sensitive value."""

    kind: str
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (e.g. ``DB_PASSWORD``)."""
    words = [word for word in name.upper().split("_") if word]
    if any(word in _SENSITIVE_WORDS for word in words):
        return True
    return any(pair in zip(words, words[1:]) for pair in _SENSITIVE_PAIRS)


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, inline_comment)`` for the text after ``=``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end < 0:
            raise ValueError(f"line {line_no}: unterminated {quote} quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return raw[1:end], rest[1:].strip()
    match = re.search(r"(^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :].strip()


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an invalid or duplicate key, an
            unterminated quote, or an unknown ``type:`` annotation.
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
        if not sep:
            raise ValueError(f"line {line_no}: expected KEY=value")
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: invalid key {key!r}")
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
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
        )
    return specs


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOLS
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def _show(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[EnvFinding]:
    """Compare ``env`` with ``specs`` from :func:`parse_env_example`.

    Returns findings sorted by kind (:data:`KINDS` order) and key.  Messages
    show sensitive values as :data:`MASK`.
    """
    findings: list[EnvFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    EnvFinding(MISSING, name, f"required key {name} is missing")
                )
            continue
        value = env[name]
        if not _matches_type(value, spec.type):
            findings.append(
                EnvFinding(
                    TYPE_MISMATCH,
                    name,
                    f"key {name} expects {spec.type}, got {_show(value, spec.secret)}",
                )
            )
    for name in env:
        if name not in specs:
            shown = _show(env[name], is_sensitive_name(name))
            findings.append(
                EnvFinding(EXTRA, name, f"key {name} is not documented (value {shown})")
            )
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings one per line as ``kind: message``; ``""`` when clean."""
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
