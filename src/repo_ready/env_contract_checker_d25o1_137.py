"""Check a runtime environment against the contract in a ``.env.example``.

Pure standard library and deterministic: nothing is read from disk or from
``os.environ``.  :func:`parse_env_example` turns template text into a contract
and :func:`check_env_contract` validates a candidate mapping against it.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Single-quoted values are
literal; double-quoted values understand ``\\"`` and ``\\\\``.  An unquoted
value ends at whitespace followed by ``#``.  A trailing comment may hold an
inline type annotation, ``# type: int|bool|url|secret``; without one a variable
accepts any string.  The first definition of a key supplies its value and line;
its type comes from the first annotated definition, and any ``secret``
annotation wins.

Every documented key is required.  Types are checked as follows:

- ``int``: optionally signed ASCII digits;
- ``bool``: one of ``true/false/1/0/yes/no/on/off``, in any case;
- ``url``: has both a scheme and a network location;
- ``secret``: any string.

Masking
-------
A value is replaced by :data:`MASK` in diagnostics when its variable is
annotated ``secret`` or has a sensitive name (:func:`is_sensitive_name`), when
it looks like a URL carrying credentials, or when it contains the value of
another such variable.  Parse errors never quote template content.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractDiagnostic",
    "EnvContractReport",
    "EnvExampleParseError",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Supported type annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Diagnostic kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)

#: Fixed-width replacement, so a masked value does not reveal its length.
MASK = "********"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_DOUBLE_QUOTED_RE = re.compile(r'"((?:\\.|[^"\\])*)"')
_SINGLE_QUOTED_RE = re.compile(r"'([^']*)'")
_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([^\s#]*)", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_FRAGMENT_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|CREDENTIAL|PRIVATE|APIKEY|ACCESSKEY"
)
_SENSITIVE_WORDS = frozenset(
    {"KEY", "KEYS", "PASS", "PWD", "AUTH", "DSN", "SALT", "COOKIE", "CERT", "SIGNATURE"}
)
_URL_CREDENTIALS_RE = re.compile(r"://[^/\s]*@")


class EnvExampleParseError(ValueError):
    """A ``.env.example`` line could not be parsed; ``line`` is 1-based."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable; ``type`` is ``None`` when not annotated."""

    name: str
    value: str
    type: str | None
    line: int

    def __repr__(self) -> str:
        secret = self.type == "secret" or _is_sensitive(self.name, self.type, self.value)
        shown = MASK if secret and self.value else self.value
        return (
            f"EnvVarSpec(name={self.name!r}, value={shown!r}, "
            f"type={self.type!r}, line={self.line})"
        )


@dataclass(frozen=True)
class EnvContractDiagnostic:
    """One contract violation; ``message`` is already masked."""

    kind: str
    variable: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Diagnostics sorted by kind in :data:`KINDS` order, then variable name."""

    diagnostics: tuple[EnvContractDiagnostic, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not self.diagnostics

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form of the report."""
        return {"ok": self.ok, "diagnostics": [asdict(item) for item in self.diagnostics]}

    def render(self) -> str:
        """Return one ``kind: message`` line per diagnostic, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` suggests that its value is a secret."""
    upper = name.upper()
    if _SENSITIVE_FRAGMENT_RE.search(upper):
        return True
    return any(word in _SENSITIVE_WORDS for word in re.split(r"[^A-Z0-9]+", upper))


def _is_sensitive(name: str, var_type: str | None, value: str) -> bool:
    if var_type == "secret" or is_sensitive_name(name):
        return True
    if var_type == "url" and "@" in value:
        return True
    return bool(_URL_CREDENTIALS_RE.search(value))


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into the unquoted value and trailing comment."""
    stripped = raw.lstrip()
    if stripped[:1] in ('"', "'"):
        pattern = _DOUBLE_QUOTED_RE if stripped[0] == '"' else _SINGLE_QUOTED_RE
        match = pattern.match(stripped)
        if match is None:
            raise EnvExampleParseError(line, "unterminated quoted value")
        comment = stripped[match.end() :].strip()
        if comment and not comment.startswith("#"):
            raise EnvExampleParseError(line, "unexpected text after quoted value")
        value = match.group(1)
        if stripped[0] == '"':
            value = re.sub(r'\\(["\\])', r"\1", value)
        return value, comment
    found = re.search(r"\s#", raw)
    if found is None:
        return raw.strip(), ""
    return raw[: found.start()].strip(), raw[found.start() :].strip()


def _annotation(comment: str, line: int) -> str | None:
    match = _ANNOTATION_RE.search(comment)
    if match is None:
        return None
    var_type = match.group(1).lower()
    if var_type not in TYPES:
        raise EnvExampleParseError(line, f"unknown type annotation, expected {'|'.join(TYPES)}")
    return var_type


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleParseError: When a line is not an assignment, a quoted value
            is malformed or a type annotation is unknown.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvVarSpec] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleParseError(number, "not a KEY=VALUE assignment")
        name = match.group(1)
        value, comment = _split_value(match.group(2), number)
        var_type = _annotation(comment, number)
        first = specs.get(name)
        if first is None:
            specs[name] = EnvVarSpec(name, value, var_type, number)
        elif var_type == "secret" or first.type is None:
            specs[name] = EnvVarSpec(name, first.value, var_type, first.line)
    return specs


def _matches_type(value: str, var_type: str | None) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value))
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return True


def _check_candidate(candidate: object) -> dict[str, str]:
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    checked: dict[str, str] = {}
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"candidate keys must be strings, got {type(name).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate values must be strings, got {type(value).__name__}")
        checked[name] = value
    return checked


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvContractReport:
    """Validate ``candidate`` against the contract in ``example_text``.

    Args:
        example_text: The content of a ``.env.example`` file.
        candidate: The runtime environment as a mapping of names to strings.

    Returns:
        An :class:`EnvContractReport` of missing keys, undocumented keys and
        type mismatches.

    Raises:
        TypeError: When ``example_text`` is not a string, or ``candidate`` is
            not a mapping of strings to strings.
        EnvExampleParseError: When the template cannot be parsed.
    """
    specs = parse_env_example(example_text)
    environment = _check_candidate(candidate)

    def type_of(name: str) -> str | None:
        spec = specs.get(name)
        return spec.type if spec else None

    pairs = [(spec.name, spec.value) for spec in specs.values()]
    pairs.extend(environment.items())
    secrets = {value for name, value in pairs if value and _is_sensitive(name, type_of(name), value)}

    def shown(name: str, value: str) -> str:
        if _is_sensitive(name, type_of(name), value) or any(item in value for item in secrets):
            return MASK
        return repr(value)

    diagnostics = [
        EnvContractDiagnostic(MISSING_KEY, name, f"{name} is required but not set")
        for name in sorted(specs.keys() - environment.keys())
    ]
    diagnostics.extend(
        EnvContractDiagnostic(
            EXTRA_KEY,
            name,
            f"{name} is set to {shown(name, environment[name])} but not documented",
        )
        for name in sorted(environment.keys() - specs.keys())
    )
    diagnostics.extend(
        EnvContractDiagnostic(
            TYPE_MISMATCH,
            name,
            f"{name} expects {specs[name].type}, got {shown(name, environment[name])}",
        )
        for name in sorted(specs.keys() & environment.keys())
        if not _matches_type(environment[name], specs[name].type)
    )
    return EnvContractReport(tuple(diagnostics))
