"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same, sorted findings.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=VALUE``, optionally prefixed with ``export``.  Keys must
  match ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- Values may be unquoted (an inline comment starts at a ``#`` preceded by
  whitespace), single-quoted (taken literally) or double-quoted (``\\"``,
  ``\\\\``, ``\\n`` and ``\\t`` escapes are decoded).
- An inline comment may carry a type annotation, ``# type: int``, where the
  type is one of ``str`` (the default), ``int``, ``bool``, ``url`` or
  ``secret``.  The word ``optional`` in the inline comment marks the key as not
  required, e.g. ``# type: url, optional``.

Validation
----------
:func:`check_env_contract` reports three kinds of :class:`EnvFinding`:

- ``missing_key``: a required key absent from the candidate mapping;
- ``extra_key``: a candidate key the contract does not document (names listed
  in ``allowed_extra`` are exempt); its value is never shown;
- ``type_mismatch``: a present value that does not parse as the declared type.
  ``secret`` values must be non-empty; ``str`` accepts anything.

Masking
-------
Values of keys annotated ``# type: secret`` or whose name looks sensitive (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` in every finding
message.  Parse errors never quote values, and :class:`EnvVarSpec` keeps its
example value out of its ``repr``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping
from urllib.parse import urlparse

MASK = "***"

VALID_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_MARKERS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "TOKEN",
    "KEY",
    "CREDENTIAL",
    "AUTH",
    "PRIVATE",
    "SALT",
    "SESSION",
    "COOKIE",
    "SIGNATURE",
    "DSN",
)
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """A single contract violation; ``message`` never holds a raw secret."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


@dataclass(frozen=True)
class EnvContractReport:
    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(str(finding) for finding in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Return True when ``name`` contains a marker such as TOKEN or PASSWORD."""
    upper = name.upper()
    return any(marker in upper for marker in _SENSITIVE_MARKERS)


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``repr(value)``, or ``repr(MASK)`` when the value is sensitive."""
    return repr(MASK if sensitive else value)


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises :class:`ValueError` (with the line number, never the value) for
    malformed lines, duplicate keys, unterminated quotes and unknown types.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        value, comment = _split_value(rest.strip(), line_no)
        var_type = "str"
        type_match = _TYPE_RE.search(comment)
        if type_match:
            var_type = type_match.group(1).lower()
            if var_type not in VALID_TYPES:
                raise ValueError(
                    f"line {line_no}: unknown type {type_match.group(1)!r} for {key}"
                )
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=line_no,
            example=value,
        )
    return specs


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                following = rest[index + 1]
                chars.append(_DOUBLE_QUOTE_ESCAPES.get(following, "\\" + following))
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        trailing = rest[index + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), trailing[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def value_matches_type(value: str, var_type: str) -> bool:
    """Return True when ``value`` is valid for the declared ``var_type``."""
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_WORDS
    if var_type == "url":
        parsed = urlparse(value.strip())
        return bool(_SCHEME_RE.fullmatch(parsed.scheme) and parsed.netloc)
    if var_type == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec] | str,
    candidate: Mapping[str, str],
    allowed_extra: Iterable[str] = (),
) -> EnvContractReport:
    """Validate ``candidate`` against ``specs`` (or raw ``.env.example`` text)."""
    if isinstance(specs, str):
        specs = parse_env_example(specs)
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    allowed = set(allowed_extra)

    findings: list[EnvFinding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(
                    EnvFinding("missing_key", name, f"{name}: required key is missing")
                )
            continue
        value = candidate[name]
        if not value_matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            findings.append(
                EnvFinding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown}",
                )
            )
    for name in candidate:
        if name not in specs and name not in allowed:
            findings.append(
                EnvFinding("extra_key", name, f"{name}: undocumented key")
            )
    findings.sort(key=lambda finding: (finding.key, finding.code))
    return EnvContractReport(tuple(findings))
