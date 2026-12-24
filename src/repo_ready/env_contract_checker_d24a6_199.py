"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`;
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with those specs and returns a sorted list of
:class:`EnvFinding`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=VALUE``, optionally prefixed with ``export``.
- ``VALUE`` may be unquoted, ``"double quoted"`` (``\\"`` and ``\\\\``
  escapes are honoured) or ``'single quoted'`` (taken literally).  A ``#``
  inside quotes is part of the value; outside quotes, ``#`` preceded by
  whitespace (or at the start of the value) starts an inline comment.
- An inline comment may carry an annotation: ``# type: int``, ``bool``,
  ``url``, ``secret`` or ``str`` (the default), and the word ``optional`` to
  mark the key as not required, e.g. ``PORT=8000  # type: int, optional``.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number.

Findings
--------
- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a value does not satisfy the documented type.

Findings are sorted by key, then kind.  Every message that shows a value masks
it as ``****`` when the key is annotated ``secret`` or its name looks
sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY``, ...), so raw secrets never
appear in diagnostics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional
from urllib.parse import urlsplit

__all__ = [
    "EnvFinding",
    "EnvVarSpec",
    "MASK",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "load_env_example",
    "mask_value",
    "parse_env_example",
]

MASK = "****"
VALID_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"^(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*(?P<type>[A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSW(?:OR)?D|PWD|TOKEN|CREDENTIAL|PRIVATE|AUTH|COOKIE|SESSION"
    r"|(?:^|_)(?:API)?KEY(?:$|_)",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable.  ``example`` is kept out of ``repr``."""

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
    kind: str
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Return True when ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(value: str, sensitive: bool) -> str:
    """Return a printable form of ``value``, fully masked when ``sensitive``."""
    return MASK if sensitive else repr(value)


def _split_value(rest: str, lineno: int) -> "tuple[str, str]":
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: List[str] = []
        i = 1
        while i < len(rest):
            ch = rest[i]
            if quote == '"' and ch == "\\" and i + 1 < len(rest) and rest[i + 1] in '"\\':
                chars.append(rest[i + 1])
                i += 2
                continue
            if ch == quote:
                break
            chars.append(ch)
            i += 1
        else:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        tail = rest[i + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), tail[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        key = match.group("key")
        if not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: invalid key {key!r}")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(match.group("rest"), lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group("type").lower() if type_match else "str"
        if var_type not in VALID_TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
            example=value,
        )
    return specs


def load_env_example(path: "str | Path") -> Dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _type_error(var_type: str, value: str) -> Optional[str]:
    """Return why ``value`` is not a valid ``var_type``, or None if it is."""
    if var_type == "int" and not _INT_RE.fullmatch(value.strip()):
        return "expected int"
    if var_type == "bool" and value.strip().lower() not in _BOOL_WORDS:
        return "expected bool (true/false/1/0/yes/no/on/off)"
    if var_type == "url":
        parts = urlsplit(value.strip())
        if not (parts.scheme and parts.netloc):
            return "expected url with scheme and host"
    if var_type == "secret" and not value:
        return "expected non-empty secret"
    return None


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> List[EnvFinding]:
    """Compare ``candidate`` with ``specs`` and return sorted findings."""
    findings: List[EnvFinding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(EnvFinding("missing", name, f"{name}: required key is missing"))
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be a string")
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = mask_value(value, spec.sensitive)
            findings.append(
                EnvFinding("type_mismatch", name, f"{name}: {reason}, got {shown}")
            )
    for name in candidate:
        if name not in specs:
            shown = mask_value(str(candidate[name]), is_sensitive_name(name))
            findings.append(
                EnvFinding("extra", name, f"{name}: undocumented key (value {shown})")
            )
    return sorted(findings, key=lambda f: (f.key, f.kind))


def format_findings(findings: List[EnvFinding]) -> str:
    """Render findings one per line, or a success line when there are none."""
    if not findings:
        return "env contract OK"
    return "\n".join(f"[{f.kind}] {f.message}" for f in findings)
