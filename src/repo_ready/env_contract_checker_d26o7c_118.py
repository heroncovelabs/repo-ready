"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` compares a candidate mapping (for example a copy of
``os.environ``) with them, returning an :class:`EnvContractReport` whose
findings are sorted by key and kind.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=value``, optionally prefixed by ``export``.  Keys
  must match ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- Values may be double-quoted (``\\"``, ``\\\\`` and ``\\n`` escapes are
  understood), single-quoted (taken literally) or unquoted.  An unquoted value
  ends at the first ``#`` that starts the value or follows whitespace.
- An inline comment may carry a type annotation ``# type: NAME`` where
  ``NAME`` is one of ``str``, ``int``, ``bool``, ``url`` or ``secret``,
  optionally followed by ``, optional``: ``PORT=8000  # type: int, optional``.
  Keys without an annotation are untyped strings.  Every key is required
  unless its annotation marks it optional.

Malformed lines raise :class:`ValueError` naming only the line number, so a
secret on a broken line is never echoed.

Findings
--------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate holds a key the example does not document;
- ``type_mismatch``: a documented key holds a value that is not valid for its
  annotated type (``secret`` values must be non-empty).

Masking
-------
Values of keys annotated ``secret`` or whose name looks sensitive (see
:data:`SENSITIVE_NAME_PATTERN`) are replaced by :data:`MASK` in every message,
so raw secrets never reach diagnostic output.  Other mismatching values are
quoted with :func:`repr`.  Values of extra keys are never shown.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Tuple
from urllib.parse import urlsplit

MASK = "****"

SENSITIVE_NAME_PATTERN = re.compile(
    r"SECRET|PASSW(?:OR)?D|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIAL|AUTH|SESSION|SALT|COOKIE",
    re.IGNORECASE,
)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"^\s*(?:export\s+)?([^=\s]+)\s*=(.*)$")
_ANNOTATION_RE = re.compile(r"\btype:\s*([A-Za-z]+)\s*(,\s*optional\b)?", re.IGNORECASE)
_UNQUOTED_COMMENT_RE = re.compile(r"(?:^|\s)#")
_DOUBLE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}

_TRUE_FALSE = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


def _is_int(value: str) -> bool:
    return re.fullmatch(r"[+-]?\d+", value.strip()) is not None


def _is_bool(value: str) -> bool:
    return value.strip().lower() in _TRUE_FALSE


def _is_url(value: str) -> bool:
    if any(ch.isspace() for ch in value):
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", parts.scheme)) and bool(parts.netloc)


TYPE_VALIDATORS: Dict[str, Callable[[str], bool]] = {
    "str": lambda value: True,
    "int": _is_int,
    "bool": _is_bool,
    "url": _is_url,
    "secret": lambda value: value != "",
}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    example: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    findings: Tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        if self.ok:
            return "env contract: OK"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"- [{f.kind}] {f.message}" for f in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    return SENSITIVE_NAME_PATTERN.search(name) is not None


def _parse_double_quoted(rest: str, lineno: int) -> Tuple[str, str]:
    """Return the unescaped value and the text after the closing quote."""
    chars: List[str] = []
    i = 1
    while i < len(rest):
        ch = rest[i]
        if ch == "\\" and i + 1 < len(rest) and rest[i + 1] in _DOUBLE_ESCAPES:
            chars.append(_DOUBLE_ESCAPES[rest[i + 1]])
            i += 2
            continue
        if ch == '"':
            return "".join(chars), rest[i + 1 :]
        chars.append(ch)
        i += 1
    raise ValueError(f"line {lineno}: unterminated double-quoted value")


def _split_value(raw: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    rest = raw.strip()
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
    match = _UNQUOTED_COMMENT_RE.search(rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].strip(), rest[match.end() :]


def _parse_annotation(comment: str, lineno: int) -> Tuple[str, bool]:
    """Return ``(type, required)`` from an inline comment."""
    match = _ANNOTATION_RE.search(comment)
    if match is None:
        return "str", True
    type_name = match.group(1).lower()
    if type_name not in TYPE_VALIDATORS:
        raise ValueError(f"line {lineno}: unknown type annotation {type_name!r}")
    return type_name, match.group(2) is None


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=value")
        name = match.group(1)
        if not _KEY_RE.fullmatch(name):
            raise ValueError(f"line {lineno}: invalid key {name!r}")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name!r}")
        value, comment = _split_value(match.group(2), lineno)
        type_name, required = _parse_annotation(comment, lineno)
        specs[name] = EnvVarSpec(name, value, type_name, required, lineno)
    return specs


def _shown(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` against parsed ``specs``."""
    findings: List[EnvContractFinding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(
                    EnvContractFinding("missing", name, f"{name}: required key is missing")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"{name}: candidate values must be strings")
        if not TYPE_VALIDATORS[spec.type](value):
            findings.append(
                EnvContractFinding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {_shown(value, spec.sensitive)}",
                )
            )
    for name in candidate:
        if name not in specs:
            findings.append(
                EnvContractFinding("extra", name, f"{name}: key is not documented in .env.example")
            )
    findings.sort(key=lambda f: (f.key, f.kind))
    return EnvContractReport(tuple(findings))


def check_env_example(text: str, candidate: Mapping[str, str]) -> EnvContractReport:
    """Parse ``text`` and validate ``candidate`` against it."""
    return check_env_contract(parse_env_example(text), candidate)
