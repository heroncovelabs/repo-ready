"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
template text into :class:`EnvVar` records; :func:`validate_env_contract`
compares a candidate mapping with them and returns an
:class:`EnvContractResult`.

The template
------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted;
an unquoted value ends at a `` #`` inline comment.  An inline comment of the
form ``# type: int|bool|url|secret`` annotates the variable's type.  Every
documented variable is required.  The first definition of a key wins.

Masking
-------
A variable is *sensitive* when its type is ``secret`` or its name matches
:data:`SENSITIVE_NAME_PATTERN`.  Diagnostics never contain the raw value of a
sensitive variable (it is shown as :data:`MASK`), and malformed template lines
are reported by line number only, so pasted secrets are not echoed.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SENSITIVE_NAME_PATTERN",
    "TYPES",
    "EnvContractResult",
    "EnvExampleError",
    "EnvVar",
    "is_sensitive_name",
    "parse_env_example",
    "validate_env_contract",
]

#: Types accepted in ``# type:`` annotations.  ``string`` is the implicit type.
TYPES = ("int", "bool", "url", "secret")

#: Replacement shown in place of a sensitive value.
MASK = "********"

#: Variable names matching this pattern are treated as sensitive.
SENSITIVE_NAME_PATTERN = (
    r"SECRET|TOKEN|PASSWORD|PASSWD|PASSPHRASE|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH"
)

_SENSITIVE_RE = re.compile(SENSITIVE_NAME_PATTERN, re.IGNORECASE)
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)\Z", re.DOTALL)
_TYPE_RE = re.compile(r"#\s*type:\s*(int|bool|url|secret)\b")
_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvExampleError(ValueError):
    """Raised when a ``.env.example`` line cannot be parsed."""


@dataclass(frozen=True)
class EnvVar:
    """A variable documented in a ``.env.example`` template.

    ``kind`` is one of :data:`TYPES` or ``"string"`` when unannotated.
    """

    name: str
    value: str
    line: int
    kind: str = "string"

    @property
    def secret(self) -> bool:
        """True when the value must be masked in diagnostics."""
        return self.kind == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractResult:
    """Outcome of validating a candidate mapping.

    ``missing`` and ``type_errors`` follow template order, ``extra`` is sorted.
    ``messages`` holds one masked diagnostic per finding.
    """

    missing: tuple[str, ...]
    extra: tuple[str, ...]
    type_errors: tuple[str, ...]
    messages: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """True when there are no missing, extra or mistyped variables."""
        return not (self.missing or self.extra or self.type_errors)


def is_sensitive_name(name: str) -> bool:
    """Return True when ``name`` looks like a credential variable."""
    return _SENSITIVE_RE.search(name) is not None


def _split_value(rest: str) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, trailing comment)``."""
    s = rest.strip()
    if s[:1] in ("'", '"'):
        end = s.find(s[0], 1)
        if end < 0:
            raise ValueError("unterminated quoted value")
        value, tail = s[1:end], s[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError("unexpected text after quoted value")
        return value, tail
    for i, ch in enumerate(s):
        if ch == "#" and (i == 0 or s[i - 1].isspace()):
            return s[:i].strip(), s[i:]
    return s, ""


def parse_env_example(text: str) -> dict[str, EnvVar]:
    """Parse ``.env.example`` text into variables keyed by name, in file order.

    Raises :class:`EnvExampleError` for a line that is not ``KEY=VALUE``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    entries: dict[str, EnvVar] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.match(stripped)
        if match is None:
            raise EnvExampleError(f"line {lineno}: expected KEY=VALUE")
        name = match.group(1)
        try:
            value, comment = _split_value(match.group(2))
        except ValueError as exc:
            raise EnvExampleError(f"line {lineno}: {exc}") from None
        if name in entries:
            continue
        annotation = _TYPE_RE.search(comment)
        kind = annotation.group(1) if annotation else "string"
        entries[name] = EnvVar(name, value, lineno, kind)
    return entries


def _type_ok(kind: str, value: str) -> bool:
    if kind == "int":
        return _INT_RE.match(value) is not None
    if kind == "bool":
        return value.lower() in _BOOL_VALUES
    if kind == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(parts.scheme) and bool(parts.netloc)
    if kind == "secret":
        return value != ""
    return True


def _display(var: EnvVar, value: str) -> str:
    return MASK if var.secret else repr(value)


def validate_env_contract(
    template: "str | Mapping[str, EnvVar]", candidate: Mapping[str, str]
) -> EnvContractResult:
    """Compare ``candidate`` with a template given as text or parsed variables.

    Reports missing documented variables, extra undocumented variables and
    values that do not satisfy their declared type.  Sensitive values are
    masked in ``messages``.
    """
    if isinstance(template, str):
        entries = parse_env_example(template)
    elif isinstance(template, Mapping):
        entries = dict(template)
    else:
        raise TypeError("template must be a str or a mapping of EnvVar")
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be str")

    missing = tuple(name for name in entries if name not in candidate)
    extra = tuple(sorted(key for key in candidate if key not in entries))
    type_errors: list[str] = []
    messages = [f"missing required variable {name}" for name in missing]
    messages += [f"extra undocumented variable {name}" for name in extra]
    for name, var in entries.items():
        if name not in candidate or var.kind == "string":
            continue
        value = candidate[name]
        if not _type_ok(var.kind, value):
            type_errors.append(name)
            messages.append(
                f"{name}: expected {var.kind}, got {_display(var, value)}"
            )
    return EnvContractResult(missing, extra, tuple(type_errors), tuple(messages))
