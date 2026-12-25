"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a sorted list of :class:`EnvFinding`:

- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate mapping holds a key the example does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be single-
or double-quoted; double-quoted values understand ``\\"``, ``\\\\``, ``\\n``
and ``\\t`` escapes.  An unquoted value ends at a ``#`` preceded by whitespace,
which starts the inline comment.  The inline comment may carry annotations:

- ``type: int|bool|url|secret`` sets the value type (default ``str``);
- ``optional`` marks the key as not required (keys are required by default).

For example ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url optional``.
Malformed lines, invalid key names, unknown types and duplicate keys raise
:class:`ValueError` naming the line number.

Masking
-------
Diagnostics never contain a raw value of a key that is annotated ``secret`` or
whose name looks sensitive (contains ``SECRET``, ``PASSWORD``, ``TOKEN``,
``API_KEY``, ``PRIVATE_KEY``, ``CREDENTIAL``, ...).  Such values are replaced
by :data:`MASK`, which does not reveal their length.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

MASK = "****"
VALID_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+\Z")
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|API_?KEY|PRIVATE_?KEY|"
    r"ACCESS_?KEY|CREDENTIAL|AUTH|COOKIE|SESSION_?KEY|SIGNING_?KEY",
    re.IGNORECASE,
)
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_KIND_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)

    def __repr__(self) -> str:
        default = MASK if self.sensitive else repr(self.default)
        return (
            f"EnvVarSpec(name={self.name!r}, default={default}, type={self.type!r}, "
            f"required={self.required!r}, line={self.line!r})"
        )


@dataclass(frozen=True)
class EnvFinding:
    """A single contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(name))


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {lineno}: expected KEY=value")
        if not _KEY_RE.match(key):
            raise ValueError(f"line {lineno}: invalid key name {key!r}")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(rest.strip(), lineno)
        var_type, required = _parse_annotations(comment, lineno)
        specs[key] = EnvVarSpec(key, value, var_type, required, lineno)
    return specs


def _split_value(rest: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into its value and inline comment."""
    if rest[:1] in ("'", '"'):
        value, end = _read_quoted(rest, lineno)
        trailing = rest[end:].strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, trailing[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _read_quoted(rest: str, lineno: int) -> Tuple[str, int]:
    """Read a quoted value starting at ``rest[0]``; return it and its end index."""
    quote = rest[0]
    chars: List[str] = []
    i = 1
    while i < len(rest):
        char = rest[i]
        if char == quote:
            return "".join(chars), i + 1
        if quote == '"' and char == "\\" and i + 1 < len(rest):
            nxt = rest[i + 1]
            chars.append(_ESCAPES.get(nxt, "\\" + nxt))
            i += 2
            continue
        chars.append(char)
        i += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _parse_annotations(comment: str, lineno: int) -> Tuple[str, bool]:
    match = _TYPE_RE.search(comment)
    var_type = match.group(1).lower() if match else "str"
    if var_type not in VALID_TYPES:
        raise ValueError(f"line {lineno}: unknown type {match.group(1)!r}")
    return var_type, not _OPTIONAL_RE.search(comment)


def _type_error(var_type: str, value: str) -> Optional[str]:
    """Return why ``value`` is not a valid ``var_type``, or ``None``."""
    if var_type == "int" and not _INT_RE.match(value.strip()):
        return "expected int"
    if var_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected bool (true/false/1/0/yes/no/on/off)"
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            parts = None
        if parts is None or not parts.scheme or not parts.netloc:
            return "expected url with scheme and host"
    if var_type == "secret" and not value:
        return "expected non-empty secret"
    return None


def display_value(spec: EnvVarSpec, value: str) -> str:
    """Render ``value`` for diagnostics, masking sensitive keys."""
    return MASK if spec.sensitive else repr(value)


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> List[EnvFinding]:
    """Validate ``env`` against ``specs``; findings are sorted by key then kind."""
    findings: List[EnvFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(EnvFinding("missing", name, "required key is not set"))
            continue
        value = env[name]
        reason = _type_error(spec.type, value)
        if reason is not None:
            message = f"{reason}, got {display_value(spec, value)}"
            findings.append(EnvFinding("type_mismatch", name, message))
    for name in env:
        if name not in specs:
            findings.append(
                EnvFinding("extra", name, "key is not documented in .env.example")
            )
    return sorted(findings, key=lambda f: (f.key, _KIND_ORDER[f.kind]))


def format_report(findings: List[EnvFinding]) -> str:
    """Render findings one per line; an empty list reports success."""
    if not findings:
        return "env contract OK"
    return "\n".join(str(finding) for finding in findings)
