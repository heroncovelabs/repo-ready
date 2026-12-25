"""Check a runtime environment mapping against a ``.env.example`` contract.

:func:`parse_env_example` reads ``.env.example`` text into ordered
:class:`EnvVarSpec` entries.  Each non-blank, non-comment line is
``KEY=VALUE`` (an optional ``export`` prefix is allowed).  The value may be
unquoted, single-quoted (taken literally) or double-quoted (``\\"``, ``\\\\``
and ``\\n`` escapes).  An inline comment follows the value after whitespace
(or directly after a closing quote) and may carry annotations:

- ``# type: int|bool|url|secret`` sets the value type (default ``str``);
- the word ``optional`` marks the key as not required.

For example ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url, optional``.

:func:`check_env_contract` validates a candidate mapping (such as
``os.environ``) and returns deterministic :class:`EnvIssue` findings sorted by
kind (:data:`KINDS` order) and key: ``missing`` required keys, ``extra`` keys
the example does not document, and ``type_mismatch`` values.

Diagnostics never contain raw values of keys that are annotated ``secret`` or
whose name looks sensitive (see :func:`is_sensitive_name`); those are rendered
as :data:`MASK`.  Values of extra keys are never shown at all.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvIssue",
    "EnvVarSpec",
    "check_env_contract",
    "format_issues",
    "is_sensitive_name",
    "parse_env_example",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Issue kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types; ``str`` is the default for unannotated keys.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
#: Fixed-width replacement for masked values, so length is not leaked either.
MASK = "********"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT = re.compile(r"export\s+")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file.

    ``default`` is the example value; it is excluded from ``repr`` so a secret
    example never leaks through logging of the spec itself.
    """

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def secret(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvIssue:
    """One contract violation found by :func:`check_env_contract`."""

    kind: str
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``DB_PASSWORD``, ``API_KEY``...)."""
    return _SENSITIVE.search(name) is not None


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    text = raw.lstrip()
    if text[:1] in ('"', "'"):
        quote = text[0]
        chars: list[str] = []
        index = 1
        while index < len(text):
            char = text[index]
            if quote == '"' and char == "\\" and text[index + 1 : index + 2] in _ESCAPES:
                chars.append(_ESCAPES[text[index + 1]])
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        rest = text[index + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), rest[1:]
    if text.startswith("#"):
        return "", text[1:]
    match = re.search(r"\s#", text)
    if match is None:
        return text.rstrip(), ""
    return text[: match.start()].rstrip(), text[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an unterminated quote, an unknown
            ``type`` annotation or a duplicated key.  Messages cite the line
            number and key, never the value.
    """
    specs: dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        export = _EXPORT.match(stripped)
        if export:
            stripped = stripped[export.end() :]
        name, sep, raw_value = stripped.partition("=")
        name = name.strip()
        if not sep or not _KEY.fullmatch(name):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name!r}")
        value, comment = _split_value(raw_value, lineno)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {value_type!r} for key {name!r}")
        specs[name] = EnvVarSpec(
            name=name,
            type=value_type,
            required=_OPTIONAL.search(comment) is None,
            line=lineno,
            default=value,
        )
    return specs


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return value != ""
    return True


def _display(spec: EnvVarSpec, value: str) -> str:
    return MASK if spec.secret else repr(value)


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> list[EnvIssue]:
    """Validate ``candidate`` against ``specs`` from :func:`parse_env_example`.

    Returns issues sorted by kind (:data:`KINDS` order) then key, so the result
    never depends on mapping order.  An empty list means the candidate honours
    the contract.

    Raises:
        TypeError: When a candidate value is not a string.
    """
    issues: list[EnvIssue] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                issues.append(EnvIssue(MISSING, name, f"required key {name!r} is missing"))
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value of {name!r} must be a string, got {type(value).__name__}")
        if not _matches_type(value, spec.type):
            issues.append(
                EnvIssue(
                    TYPE_MISMATCH,
                    name,
                    f"key {name!r} expects {spec.type}, got {_display(spec, value)}",
                )
            )
    for name in candidate:
        if name not in specs:
            issues.append(EnvIssue(EXTRA, name, f"key {name!r} is not documented in .env.example"))
    return sorted(issues, key=lambda issue: (_KIND_ORDER[issue.kind], issue.key))


def format_issues(issues: list[EnvIssue]) -> str:
    """Render issues one per line as ``kind: message``; ``"ok"`` when there are none."""
    if not issues:
        return "ok"
    return "\n".join(f"{issue.kind}: {issue.message}" for issue in issues)
