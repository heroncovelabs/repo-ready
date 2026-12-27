"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvEntry`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a sorted list of :class:`EnvFinding`:

- ``missing``: a required key that the candidate does not define;
- ``extra``: a key the candidate defines but the example does not document;
- ``type_mismatch``: a value that does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``'single quoted'`` (taken literally) or ``"double quoted"`` (supporting
``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes).  A ``#`` preceded by
whitespace after a bare value, or anything after a closing quote, starts an
inline comment, which may carry annotations separated by commas or
semicolons:

- ``type: int|bool|url|secret`` sets the value type (default ``str``);
- ``optional`` marks the key as not required (keys are required by default).

For example ``PORT=8080  # type: int`` or ``API_TOKEN=  # type: secret, optional``.
Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
whose message names only the line number, never the line's content.

Masking
-------
A value is sensitive when its key is annotated ``type: secret`` or its name
contains a sensitive word (``SECRET``, ``PASSWORD``, ``TOKEN``, ``API_KEY``,
...).  Diagnostics never contain a sensitive value: it is rendered as
:data:`MASK`, which does not reveal the value's length.  Example values from
the ``.env.example`` file never appear in diagnostics at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Union
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvEntry",
    "EnvFinding",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "****"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_ASSIGNMENT_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_TYPE_ANNOTATION_RE = re.compile(r"type\s*:\s*(\S+)", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_WORDS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PASSPHRASE",
    "TOKEN",
    "API_KEY",
    "APIKEY",
    "ACCESS_KEY",
    "PRIVATE_KEY",
    "CREDENTIAL",
    "AUTH",
    "COOKIE",
    "SESSION",
    "SALT",
    "DSN",
)
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_KIND_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file.

    ``example`` is the parsed example value; it is left out of ``repr`` so it
    cannot leak into logs.
    """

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
    """One contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a secret."""
    upper = name.upper()
    return any(word in upper for word in _SENSITIVE_WORDS)


def _parse_double_quoted(rest: str, line_no: int) -> tuple[str, str]:
    chars: List[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == "\\" and index + 1 < len(rest):
            following = rest[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(following, "\\" + following))
            index += 2
        elif char == '"':
            return "".join(chars), rest[index + 1 :]
        else:
            chars.append(char)
            index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, trailing comment text)``."""
    if rest.startswith('"'):
        value, trailing = _parse_double_quoted(rest, line_no)
    elif rest.startswith("'"):
        end = rest.find("'", 1)
        if end == -1:
            raise ValueError(f"line {line_no}: unterminated single-quoted value")
        value, trailing = rest[1:end], rest[end + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", rest)
        if match is None:
            return rest.strip(), ""
        return rest[: match.start()].strip(), rest[match.end() :]
    trailing = trailing.strip()
    if trailing and not trailing.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value")
    return value, trailing[1:]


def _parse_annotations(comment: str, line_no: int) -> tuple[str, bool]:
    value_type, required = "str", True
    for part in re.split(r"[,;]", comment):
        part = part.strip()
        type_match = _TYPE_ANNOTATION_RE.fullmatch(part)
        if type_match:
            value_type = type_match.group(1).lower()
            if value_type not in SUPPORTED_TYPES:
                raise ValueError(f"line {line_no}: unknown type annotation {value_type!r}")
        elif part.lower() == "optional":
            required = False
    return value_type, required


def parse_env_example(text: str) -> Dict[str, EnvEntry]:
    """Parse ``.env.example`` text into an ordered ``{key: EnvEntry}`` mapping."""
    entries: Dict[str, EnvEntry] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT_RE.fullmatch(line)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=value")
        name, rest = match.groups()
        if name in entries:
            raise ValueError(f"line {line_no}: duplicate key {name!r}")
        value, comment = _split_value(rest, line_no)
        value_type, required = _parse_annotations(comment, line_no)
        entries[name] = EnvEntry(
            name=name, type=value_type, required=required, line=line_no, example=value
        )
    return entries


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    example: Union[str, Mapping[str, EnvEntry]],
    candidate: Mapping[str, str],
) -> List[EnvFinding]:
    """Validate ``candidate`` against ``example`` (text or parsed entries).

    Findings are sorted by key, then by kind, so output is deterministic.
    """
    entries = parse_env_example(example) if isinstance(example, str) else example
    findings: List[EnvFinding] = []
    for name, entry in entries.items():
        if name not in candidate:
            if entry.required:
                findings.append(EnvFinding("missing", name, "required key is not set"))
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value of {name!r} must be a string")
        if not _matches_type(value, entry.type):
            shown = _display(value, entry.sensitive)
            findings.append(
                EnvFinding("type_mismatch", name, f"expected {entry.type}, got {shown}")
            )
    for name in candidate:
        if name not in entries:
            findings.append(EnvFinding("extra", name, "key is not documented in .env.example"))
    findings.sort(key=lambda finding: (finding.key, _KIND_ORDER[finding.kind]))
    return findings


def format_findings(findings: List[EnvFinding]) -> str:
    """Render findings one per line; values in them are already masked."""
    return "\n".join(str(finding) for finding in findings)
