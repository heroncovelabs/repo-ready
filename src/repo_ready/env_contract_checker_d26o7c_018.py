"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`;
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it and returns a sorted list of :class:`EnvFinding`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value`` with an optional ``export`` prefix.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be double-quoted (``\\"``, ``\\\\`` and ``\\n`` escapes), single-quoted
  (literal) or unquoted.  An unquoted value ends at the first ``#`` preceded by
  whitespace.
- An inline comment may carry a type annotation, ``# type: int``, where the type
  is one of ``str`` (the default), ``int``, ``bool``, ``url`` or ``secret``, and
  the word ``optional`` to mark the key as not required.  Every other key is
  required.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number only, so example values never leak into errors.

Findings
--------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate mapping has a key the contract does not document;
- ``type_mismatch``: a value does not satisfy its declared type (an empty value
  of an optional key is accepted).

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name looks
sensitive (see :func:`is_sensitive_name`).  Sensitive values are replaced by
:data:`MASK` in every finding message, and ``extra`` findings never include a
value at all, so raw secrets never reach diagnostic output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Tuple
from urllib.parse import urlsplit

MASK = "****"

ENV_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSW(?:OR)?D|PWD|TOKEN|CREDENTIAL|PRIVATE|API_?KEY|ACCESS_?KEY"
    r"|AUTH|COOKIE|SESSION|SALT|SIGNING",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DQ_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(value: str, sensitive: bool) -> str:
    """Return a printable form of ``value``, or :data:`MASK` if sensitive."""
    return MASK if sensitive else repr(value)


def _parse_double_quoted(rest: str, lineno: int) -> Tuple[str, str]:
    chars: List[str] = []
    i = 1
    while i < len(rest):
        ch = rest[i]
        if ch == "\\" and i + 1 < len(rest):
            nxt = rest[i + 1]
            chars.append(_DQ_ESCAPES.get(nxt, "\\" + nxt))
            i += 2
            continue
        if ch == '"':
            return "".join(chars), rest[i + 1 :]
        chars.append(ch)
        i += 1
    raise ValueError(f"line {lineno}: unterminated double-quoted value")


def _parse_value(rest: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    rest = rest.lstrip()
    if rest[:1] in ('"', "'"):
        if rest[0] == '"':
            value, tail = _parse_double_quoted(rest, lineno)
        else:
            end = rest.find("'", 1)
            if end == -1:
                raise ValueError(f"line {lineno}: unterminated single-quoted value")
            value, tail = rest[1:end], rest[end + 1 :]
        tail = tail.strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, tail[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match:
        return rest[: match.start()].strip(), rest[match.end() :]
    return rest.strip(), ""


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _parse_value(rest, lineno)
        type_match = _TYPE_RE.search(comment)
        env_type = type_match.group(1).lower() if type_match else "str"
        if env_type not in ENV_TYPES:
            raise ValueError(f"line {lineno}: unknown type {env_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=env_type,
            required=not _OPTIONAL_RE.search(comment),
            default=value,
        )
    return specs


def _is_valid_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", parts.scheme)) and bool(
        parts.netloc
    )


def value_matches_type(value: str, env_type: str) -> bool:
    """Return whether ``value`` satisfies ``env_type``."""
    if env_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if env_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if env_type == "url":
        return _is_valid_url(value.strip())
    if env_type == "secret":
        return bool(value)
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> List[EnvFinding]:
    """Validate ``env`` against ``specs``; findings are sorted by key and kind."""
    findings: List[EnvFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    EnvFinding("missing", name, f"{name}: required key is missing")
                )
            continue
        value = env[name]
        if value == "" and not spec.required:
            continue
        if not value_matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            findings.append(
                EnvFinding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown}",
                )
            )
    for name in env:
        if name not in specs:
            findings.append(
                EnvFinding("extra", name, f"{name}: key is not documented")
            )
    return sorted(findings, key=lambda f: (f.key, f.kind))


def render_report(findings: List[EnvFinding]) -> str:
    """Render findings as one line each, or ``OK`` when there are none."""
    if not findings:
        return "OK"
    return "\n".join(f"[{f.kind}] {f.message}" for f in findings)
