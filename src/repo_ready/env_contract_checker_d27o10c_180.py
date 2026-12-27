"""Check a runtime environment against the contract in a ``.env.example``.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
template text into :class:`EnvEntry` records, and :func:`check_env_contract`
compares a candidate mapping (for example ``os.environ``) against them and
returns an :class:`EnvCheckReport`.

Template syntax
---------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted;
an unquoted value ends at an inline `` #`` comment.  An inline comment of the
form ``# type: int|bool|url|secret`` declares the expected type of the
variable.  Every documented variable is required.  The first definition of a
key wins.

Masking
-------
A value is masked when its variable is annotated ``type: secret`` or its name
looks sensitive (a ``_``-separated part such as ``SECRET``, ``TOKEN``,
``PASSWORD``, ``KEY``).  Masked values are rendered as :data:`MASK` in every
message, and messages never include values of secret variables.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "KINDS",
    "EnvEntry",
    "EnvFinding",
    "EnvCheckReport",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "check_env_contract",
]

#: Text shown in place of a masked value.
MASK = "***"

#: Annotation types accepted in ``# type:`` comments.
TYPES = ("int", "bool", "url", "secret")

#: Finding kinds, in the order they are reported.
KINDS = ("missing", "extra", "type_mismatch")

_ENTRY_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_TYPE_RE = re.compile(r"\btype:\s*(int|bool|url|secret)\b")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = frozenset({
    "SECRET", "SECRETS", "TOKEN", "TOKENS", "PASSWORD", "PASSWORDS", "PASSWD",
    "PWD", "PASS", "PRIVATE", "CREDENTIAL", "CREDENTIALS", "KEY", "APIKEY",
    "AUTH",
})


@dataclass(frozen=True)
class EnvEntry:
    """A variable documented in a ``.env.example`` template."""

    name: str
    value: str
    type: str | None
    line: int

    @property
    def secret(self) -> bool:
        """True when the value must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One difference between the template and the candidate environment."""

    kind: str
    variable: str
    message: str
    secret: bool = False


@dataclass(frozen=True)
class EnvCheckReport:
    """Result of :func:`check_env_contract`; findings are sorted."""

    findings: tuple[EnvFinding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """True when there are no findings."""
        return not self.findings

    def by_kind(self, kind: str) -> tuple[EnvFinding, ...]:
        """Return the findings of one kind."""
        return tuple(f for f in self.findings if f.kind == kind)

    def render(self) -> str:
        """Return one line per finding, or ``"ok"`` when there are none."""
        if self.ok:
            return "ok"
        return "\n".join(f"{f.kind}: {f.message}" for f in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Return True when a variable name looks like it holds a secret."""
    return any(part in _SENSITIVE_PARTS for part in name.upper().split("_"))


def mask_value(name: str, value: object, secret: bool = False) -> str:
    """Return the displayable form of ``value`` for variable ``name``."""
    if secret or is_sensitive_name(name):
        return MASK
    return str(value)


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, comment)."""
    if rest[:1] in ("'", '"'):
        close = rest.find(rest[0], 1)
        if close < 0:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        value = rest[1:close]
        after = rest[close + 1:].strip()
        if after and not after.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, after[1:] if after else ""
    match = re.search(r"(^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[:match.start()].strip(), rest[match.end():]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by variable name.

    Raises :class:`ValueError` for a malformed line, reporting its line
    number only, so values never leak into the error message.
    """
    entries: dict[str, EnvEntry] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export"):].lstrip()
        match = _ENTRY_RE.fullmatch(line)
        if match is None:
            raise ValueError(f"line {lineno}: malformed entry")
        name, rest = match.group(1), match.group(2)
        value, comment = _split_value(rest, lineno)
        type_match = _TYPE_RE.search(comment)
        kind = type_match.group(1) if type_match else None
        if name not in entries:
            entries[name] = EnvEntry(name, value, kind, lineno)
    return entries


def _as_text(value: object) -> str:
    """Render a candidate value as the text a process environment would hold."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _type_ok(typ: str | None, value: str) -> bool:
    """Return True when ``value`` satisfies the annotation ``typ``."""
    if typ == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if typ == "bool":
        return value.strip().lower() in _BOOL_WORDS
    if typ == "url":
        parts = urlsplit(value.strip())
        return (
            _SCHEME_RE.fullmatch(parts.scheme or "") is not None
            and bool(parts.netloc)
            and not any(ch.isspace() for ch in value.strip())
        )
    return True


def check_env_contract(template: str, candidate: Mapping[str, object]) -> EnvCheckReport:
    """Compare a candidate environment mapping with a ``.env.example`` template.

    Reports documented variables that are missing or ``None``, candidate keys
    the template does not document, and values that fail their declared type.
    Secret values are never printed.
    """
    entries = parse_env_example(template)
    missing: list[EnvFinding] = []
    mismatched: list[EnvFinding] = []
    for name in sorted(entries):
        entry = entries[name]
        if candidate.get(name) is None:
            missing.append(EnvFinding(
                "missing", name, f"{name} is required by the template but not set",
                entry.secret,
            ))
            continue
        text = _as_text(candidate[name])
        if not _type_ok(entry.type, text):
            shown = mask_value(name, text, entry.secret)
            mismatched.append(EnvFinding(
                "type_mismatch", name,
                f"{name} must be a valid {entry.type}; got {shown}",
                entry.secret,
            ))
    extra = [
        EnvFinding("extra", name, f"{name} is set but not documented in the template")
        for name in sorted(candidate)
        if name not in entries and candidate[name] is not None
    ]
    findings = tuple(missing + extra + mismatched)
    order = {kind: i for i, kind in enumerate(KINDS)}
    findings = tuple(sorted(findings, key=lambda f: (order[f.kind], f.variable)))
    return EnvCheckReport(findings)
