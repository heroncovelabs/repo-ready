"""Check a candidate environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvExampleEntry` records and
:func:`check_env` compares a candidate mapping with them, returning an
:class:`EnvCheckReport`.

Template syntax
---------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted
(double quotes honour ``\\"`` and ``\\\\``); an unquoted value ends at an inline
`` #`` comment.  A trailing comment of the form ``# type: T`` declares the
type of the variable, where ``T`` is one of :data:`TYPES`.  Every documented
variable is required.  A variable is secret when annotated ``# type: secret``
or when its name looks sensitive (see :func:`is_sensitive_name`).

Diagnostics
-----------
Findings have a ``kind`` (``"missing"``, ``"extra"`` or ``"type"``) and a
message.  Values of secret or sensitive variables are never shown; they are
rendered as :data:`MASK`.  Findings are sorted by kind, then variable name.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlsplit

TYPES = ("int", "bool", "url", "secret")
KINDS = ("missing", "extra", "type")
MASK = "***"

_NAME_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"\s*type:\s*(\S+)\s*$")
_INLINE_COMMENT_RE = re.compile(r"(^|\s)#")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset(("true", "false", "1", "0", "yes", "no", "on", "off"))
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|TOKEN|PRIVATE|CREDENTIAL|APIKEY|API_KEY|AUTH|(^|_)KEY($|_)"
)


@dataclass(frozen=True)
class EnvExampleEntry:
    """One variable documented in a ``.env.example`` file."""

    name: str
    type: str
    secret: bool
    line: int


@dataclass(frozen=True)
class EnvFinding:
    """A single contract violation.  ``message`` never shows secret values."""

    kind: str
    variable: str
    message: str


@dataclass(frozen=True)
class EnvCheckReport:
    """Result of :func:`check_env`; findings are sorted by kind then name."""

    findings: Tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    @property
    def missing(self) -> List[EnvFinding]:
        return [f for f in self.findings if f.kind == "missing"]

    @property
    def extra(self) -> List[EnvFinding]:
        return [f for f in self.findings if f.kind == "extra"]

    @property
    def type_errors(self) -> List[EnvFinding]:
        return [f for f in self.findings if f.kind == "type"]

    def format(self) -> str:
        """Return one line per finding, or ``"ok"`` when there are none."""
        if self.ok:
            return "ok"
        return "\n".join(f"{f.kind}: {f.message}" for f in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Return True when a variable name suggests a credential."""
    return bool(_SENSITIVE_RE.search(str(name).upper()))


def _unquote(rest: str, line_no: int) -> Tuple[str, str]:
    """Split a quoted value from the rest of the line into ``(value, comment)``."""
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
            after = rest[i + 1 :].strip()
            if after and not after.startswith("#"):
                raise ValueError(f"line {line_no}: unexpected text after quoted value")
            return "".join(chars), after[1:] if after else ""
        chars.append(ch)
        i += 1
    raise ValueError(f"line {line_no}: unterminated quoted value")


def parse_env_example(text: str) -> Dict[str, EnvExampleEntry]:
    """Parse ``.env.example`` text into a mapping of name to entry.

    Raises :class:`TypeError` for a non-string ``text`` and :class:`ValueError`
    for a malformed line, an unknown ``# type:`` annotation or a duplicate
    key.  Error messages name the line but never echo a value.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    entries: Dict[str, EnvExampleEntry] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        match = _NAME_RE.match(line)
        if match is None:
            raise ValueError(f"line {line_no}: malformed entry")
        name, rest = match.group(1), match.group(2).lstrip()
        if rest[:1] in ('"', "'"):
            _, comment = _unquote(rest, line_no)
        else:
            found = _INLINE_COMMENT_RE.search(rest)
            comment = rest[found.end() :] if found else ""
        type_match = _TYPE_RE.match(comment) if comment else None
        var_type = "string"
        if type_match is not None:
            var_type = type_match.group(1)
            if var_type not in TYPES:
                raise ValueError(f"line {line_no}: unknown type annotation")
        if name in entries:
            raise ValueError(f"line {line_no}: duplicate key {name}")
        secret = var_type == "secret" or is_sensitive_name(name)
        entries[name] = EnvExampleEntry(name, var_type, secret, line_no)
    return entries


def _coerce(value: object) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _matches(var_type: str, value: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOL_VALUES
    if var_type == "url":
        if any(ch.isspace() for ch in value):
            return False
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(parts.scheme) and bool(parts.netloc)
    return True  # "secret" and unannotated strings accept any non-empty value


def check_env(example: str, candidate: Mapping) -> EnvCheckReport:
    """Compare a candidate mapping with the contract in ``example``.

    A required variable is reported ``missing`` when absent, ``None`` or empty.
    Candidate keys not documented in ``example`` are reported ``extra``.
    Present values that fail their declared type are reported ``type``.
    Values of secret or sensitive variables are rendered as :data:`MASK`.
    Raises :class:`TypeError` if ``candidate`` is not a mapping.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping")
    entries = parse_env_example(example)
    values = {str(k): _coerce(v) for k, v in candidate.items()}

    missing: List[EnvFinding] = []
    type_errors: List[EnvFinding] = []
    for name in sorted(entries):
        entry = entries[name]
        value = values.get(name)
        if value is None or value == "":
            missing.append(
                EnvFinding("missing", name, f"{name}: required variable is not set")
            )
        elif not _matches(entry.type, value):
            shown = MASK if entry.secret else repr(value)
            type_errors.append(
                EnvFinding(
                    "type",
                    name,
                    f"{name}: expected {entry.type}, got {shown}",
                )
            )

    extra = [
        EnvFinding("extra", name, f"{name}: not documented in .env.example")
        for name in sorted(values)
        if name not in entries
    ]
    return EnvCheckReport(tuple(missing + extra + type_errors))
