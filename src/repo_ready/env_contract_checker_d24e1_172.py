"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvEntry`,
and :func:`check_env_contract` validates a candidate mapping (``os.environ``
by default) against it, returning a :class:`ContractReport` whose findings are
sorted by key and kind:

- ``missing``: a required key that the candidate does not define;
- ``extra``: a candidate key that the example does not document;
- ``type_mismatch``: a value that does not match the key's annotated type.

The ``.env.example`` format
---------------------------
Each non-blank line that does not start with ``#`` is ``KEY=value``,
optionally prefixed with ``export``.  Values may be single- or double-quoted
(``#`` inside quotes is part of the value); an unquoted value ends at the
first `` #``, and a value starting with ``#`` is empty and all comment.  The
trailing comment may carry annotations:

- ``type: int|bool|url|secret`` (default: ``str``, which accepts anything);
- ``optional``: the key may be absent from the candidate.

For example ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url optional``.
Malformed lines, duplicate keys and unknown types raise :class:`ValueError`.

Masking
-------
Diagnostics never contain the raw value of a key annotated ``secret`` or
whose name looks sensitive (a ``_``-separated part such as ``PASSWORD``,
``TOKEN``, ``SECRET`` or ``KEY``); such values are rendered as
:data:`MASK`.  Values of extra keys are never rendered at all.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

MASK = "******"

TYPES = ("str", "int", "bool", "url", "secret")

SENSITIVE_PARTS = frozenset(
    {
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"^(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*(?P<type>\w+)")
_OPTIONAL_RE = re.compile(r"\boptional\b")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file."""

    key: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class Finding:
    """A single contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {"kind": self.kind, "key": self.key, "message": self.message}


@dataclass(frozen=True)
class ContractReport:
    findings: Tuple[Finding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def by_kind(self, kind: str) -> List[Finding]:
        return [finding for finding in self.findings if finding.kind == kind]

    def format(self) -> str:
        if self.ok:
            return "env contract: ok"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"- [{f.kind}] {f.key}: {f.message}" for f in self.findings)
        return "\n".join(lines)


def is_sensitive_name(key: str) -> bool:
    """Return whether ``key`` has a sensitive ``_``-separated part."""
    return any(part in SENSITIVE_PARTS for part in key.upper().split("_"))


def mask_value(entry: EnvEntry, value: str) -> str:
    """Render ``value`` for diagnostics, masking it when ``entry`` is sensitive."""
    return MASK if entry.sensitive else repr(value)


def _split_value(rest: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into its value and trailing comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated {quote} quote")
        value, tail = rest[1:end], rest[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, tail[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvEntry]:
    """Parse ``.env.example`` text into an ordered ``{key: EnvEntry}`` mapping."""
    entries: Dict[str, EnvEntry] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=value")
        key = match.group("key")
        if not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: invalid key {key!r}")
        if key in entries:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(match.group("rest").strip(), lineno)
        type_match = _TYPE_RE.search(comment)
        type_name = type_match.group("type").lower() if type_match else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {type_name!r} for {key}")
        entries[key] = EnvEntry(
            key=key,
            default=value,
            type=type_name,
            required=_OPTIONAL_RE.search(comment) is None,
            line=lineno,
        )
    return entries


def _matches_type(type_name: str, value: str) -> bool:
    if type_name == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme) and bool(parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def check_env_contract(
    example: Mapping[str, EnvEntry] | str,
    env: Optional[Mapping[str, str]] = None,
) -> ContractReport:
    """Validate ``env`` (default ``os.environ``) against ``example``.

    ``example`` is the result of :func:`parse_env_example` or the raw text of
    a ``.env.example`` file.
    """
    entries = parse_env_example(example) if isinstance(example, str) else example
    candidate = dict(os.environ if env is None else env)
    findings: List[Finding] = []
    for key, entry in entries.items():
        if key not in candidate:
            if entry.required:
                findings.append(Finding("missing", key, "required key is not set"))
            continue
        value = candidate[key]
        if not isinstance(value, str):
            raise TypeError(f"value for {key} must be a string")
        if not _matches_type(entry.type, value):
            shown = mask_value(entry, value)
            findings.append(
                Finding("type_mismatch", key, f"expected {entry.type}, got {shown}")
            )
    for key in candidate:
        if key not in entries:
            findings.append(Finding("extra", key, "key is not documented in .env.example"))
    findings.sort(key=lambda f: (f.key, f.kind))
    return ContractReport(tuple(findings))
