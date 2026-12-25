"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning diagnostics sorted by key and kind:

- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key the example does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``'single quoted'`` (taken literally) or ``"double quoted"`` (supporting the
``\\"``, ``\\\\`` and ``\\n`` escapes).  A ``#`` preceded by whitespace starts
an inline comment, except inside quotes.  The inline comment may carry:

- ``type: int|bool|url|secret`` to annotate the expected value type;
- the word ``optional`` to mark the key as not required.

Example::

    PORT=8080  # type: int
    DEBUG=false  # type: bool optional
    API_TOKEN="change-me"  # type: secret

Masking
-------
Diagnostics never carry raw values of sensitive keys: a key annotated
``type: secret`` or whose name contains a sensitive word (``SECRET``,
``PASSWORD``, ``TOKEN``, ``API_KEY`` ...) is shown as :data:`MASK`.  Passwords
embedded in URL values are masked as well.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"

TYPES = ("int", "bool", "url", "secret")
MASK = "***"

_ASSIGN_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_RE = re.compile(r"\btype:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|TOKEN|CREDENTIAL|PRIVATE_KEY|API_?KEY|ACCESS_KEY"
    r"|(?:^|_)(?:PWD|AUTH|KEY)(?:_|$)",
    re.IGNORECASE,
)
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    default: str
    type: str | None = None
    required: bool = True
    line: int = 0

    def __repr__(self) -> str:
        default = MASK if is_sensitive(self.name, self.type) else self.default
        return (
            f"EnvVarSpec(name={self.name!r}, default={default!r}, type={self.type!r}, "
            f"required={self.required!r}, line={self.line!r})"
        )


@dataclass(frozen=True, order=True)
class EnvDiagnostic:
    """A contract violation; ``value`` is already masked for display."""

    key: str
    kind: str
    message: str
    value: str | None = None

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive(name: str, type_: str | None = None) -> bool:
    """Return whether values of ``name`` must be masked in diagnostics."""
    return type_ == "secret" or bool(_SENSITIVE_RE.search(name))


def mask_value(name: str, value: str, type_: str | None = None) -> str:
    """Return a display form of ``value`` that never reveals secrets."""
    if is_sensitive(name, type_):
        return MASK
    return repr(_mask_url_password(value))


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises :class:`ValueError` for malformed lines, unknown types and duplicate
    keys; error messages name the line and key but never the value.
    """
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGN_RE.match(line)
        if not match:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        name, rest = match.groups()
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(rest, lineno, name)
        type_match = _TYPE_RE.search(comment)
        type_ = type_match.group(1).lower() if type_match else None
        if type_ is not None and type_ not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {type_!r} for {name}")
        specs[name] = EnvVarSpec(
            name=name,
            default=value,
            type=type_,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
        )
    return specs


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Validate ``candidate`` against ``specs``; return sorted diagnostics."""
    diagnostics = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic(name, MISSING, "required key is not set")
                )
            continue
        value = candidate[name]
        if not _matches_type(value, spec.type):
            shown = mask_value(name, value, spec.type)
            diagnostics.append(
                EnvDiagnostic(
                    name, TYPE_MISMATCH, f"expected {spec.type}, got {shown}", shown
                )
            )
    for name in candidate:
        if name not in specs:
            shown = mask_value(name, candidate[name])
            diagnostics.append(
                EnvDiagnostic(name, EXTRA, f"undocumented key (value {shown})", shown)
            )
    return sorted(diagnostics)


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line; values are already masked."""
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)


def _split_value(rest: str, lineno: int, name: str) -> tuple[str, str]:
    """Split the text after ``=`` into the unquoted value and inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                following = rest[index + 1]
                chars.append(_ESCAPES.get(following, char + following))
                index += 2
                continue
            if char == quote:
                tail = rest[index + 1 :].strip()
                if tail and not tail.startswith("#"):
                    raise ValueError(f"line {lineno}: text after quoted value of {name}")
                return "".join(chars), tail[1:]
            chars.append(char)
            index += 1
        raise ValueError(f"line {lineno}: unterminated quote in value of {name}")
    comment_at = re.search(r"(?:^|\s)#", rest)
    if comment_at is None:
        return rest.strip(), ""
    return rest[: comment_at.start()].strip(), rest[comment_at.end() :]


def _matches_type(value: str, type_: str | None) -> bool:
    if type_ == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if type_ == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_ == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return True


def _mask_url_password(value: str) -> str:
    """Replace the password of a ``scheme://user:password@host`` value."""
    return re.sub(r"(://[^/\s:@]*:)[^/\s@]*@", rf"\1{MASK}@", value)
