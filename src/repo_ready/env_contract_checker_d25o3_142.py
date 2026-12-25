"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a sorted list of :class:`EnvFinding`:

- ``missing_key``: a required key that the candidate does not define;
- ``extra_key``: a candidate key that the contract does not document;
- ``type_mismatch``: a value that does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be wrapped
in single or double quotes, in which case ``#`` inside them is literal; for
unquoted values an inline comment starts at a ``#`` preceded by whitespace or
directly after ``=`` (so a value starting with ``#`` must be quoted).
The inline comment may carry annotations, separated by commas or whitespace:

- ``type: int|bool|url|secret`` sets the expected type (default ``str``);
- ``optional`` marks the key as not required (keys are required by default).

For example ``PORT=8080  # type: int`` or ``API_TOKEN=  # type: secret, optional``.
Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number only, so example values never leak into errors.

Masking
-------
Values of keys annotated ``type: secret`` or whose name contains a sensitive
token (``SECRET``, ``PASSWORD``, ``TOKEN``, ``KEY``, ...) are rendered as
:data:`MASK` in every diagnostic.  Findings never hold raw values: only the
already masked or quoted display text is stored in the message.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "***"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_SENSITIVE_TOKENS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "COOKIE",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "SESSION",
        "TOKEN",
    }
)
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT_RE = re.compile(r"[+-]?\d+")
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)")
_TYPE_RE = re.compile(r"type\s*:\s*(?P<type>[A-Za-z]+)")


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """A contract violation; ``message`` contains only masked values."""

    kind: str
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` contains a sensitive ``_``-separated token."""
    tokens = re.split(r"[^A-Z0-9]+", name.upper())
    return any(token in _SENSITIVE_TOKENS for token in tokens)


def _split_value(rest: str, line_no: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        value, tail = rest[1:end], rest[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, tail[1:].strip()
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :].strip()


def _parse_annotations(comment: str, line_no: int) -> Tuple[str, bool]:
    var_type = "str"
    match = _TYPE_RE.search(comment)
    if match is not None:
        var_type = match.group("type").lower()
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {line_no}: unsupported type {var_type!r}")
    optional = "optional" in re.split(r"[\s,]+", comment.lower())
    return var_type, not optional


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(line)
        if match is None or not _KEY_RE.fullmatch(match.group("key")):
            raise ValueError(f"line {line_no}: expected KEY=value")
        name = match.group("key")
        if name in specs:
            raise ValueError(f"line {line_no}: duplicate key {name!r}")
        value, comment = _split_value(match.group("rest"), line_no)
        var_type, required = _parse_annotations(comment, line_no)
        specs[name] = EnvVarSpec(name, value, var_type, required, line_no)
    return specs


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    spec: Mapping[str, EnvVarSpec],
    env: Mapping[str, str],
    *,
    allow_extra: bool = False,
) -> List[EnvFinding]:
    """Validate ``env`` against ``spec``; findings are sorted by key and kind.

    ``allow_extra=True`` suppresses ``extra_key`` findings, which is useful when
    checking a full process environment.  Non-string values raise
    :class:`TypeError` without echoing the value.
    """
    findings: List[EnvFinding] = []
    for name, value in env.items():
        if not isinstance(value, str):
            raise TypeError(f"value for {name!r} must be a string")
    for name, var in spec.items():
        value = env.get(name)
        if value is None:
            if var.required:
                findings.append(
                    EnvFinding("missing_key", name, f"{name}: required key is missing")
                )
            continue
        if not _matches_type(value, var.type):
            shown = _display(value, var.sensitive)
            findings.append(
                EnvFinding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {var.type}, got {shown}",
                )
            )
    if not allow_extra:
        for name in env:
            if name not in spec:
                findings.append(
                    EnvFinding("extra_key", name, f"{name}: undocumented key")
                )
    return sorted(findings, key=lambda f: (f.key, f.kind))


def format_findings(findings: List[EnvFinding]) -> str:
    """Render findings one per line, e.g. ``type_mismatch PORT: expected int, got 'x'``."""
    return "\n".join(f"{f.kind} {f.message}" for f in findings)
