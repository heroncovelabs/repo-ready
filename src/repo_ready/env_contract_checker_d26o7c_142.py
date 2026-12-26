"""Deterministic ``.env.example`` vs runtime environment contract checker.

:func:`parse_env_example` turns a dotenv-style template into an
:class:`EnvContract`; :func:`check_env_contract` compares a candidate mapping
(for example ``os.environ``, passed in by the caller) with it.  Pure standard
library: nothing is executed, expanded or read from the process environment.

Template syntax
---------------
- blank lines and full-line ``#`` comments are ignored;
- ``KEY=value``, optionally prefixed with ``export``;
- single-quoted values are literal; double-quoted values understand the
  ``\\n``, ``\\r``, ``\\t``, ``\\"`` and ``\\\\`` escapes; both must close on
  the same line and may only be followed by a comment;
- in unquoted values ``#`` starts a comment only when preceded by whitespace;
- an inline comment may annotate the type: ``# type: int|bool|url|secret``.

A key declared twice keeps its last declaration, but stays secret if any of its
declarations was annotated ``secret``.

Validation
----------
Every documented key is required.  ``int`` is an optionally signed run of ASCII
digits; ``bool`` is one of ``true/false/1/0/yes/no/on/off`` (any case); ``url``
is ``scheme://...`` without whitespace, with a host for network schemes;
``secret`` and unannotated keys accept any string.

Masking
-------
Values of keys annotated ``secret`` or having a sensitive name are shown as
:data:`MASK`.  Any other value is masked too when it contains ``@`` (possible
URL credentials) or contains the text of a sensitive value.  Parse errors name
only the line number, never the line's content.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContract",
    "EnvContractError",
    "EnvContractReport",
    "EnvIssue",
    "EnvVariable",
    "check_env_contract",
    "is_sensitive_name",
    "load_env_example",
    "parse_env_example",
]

MASK = "********"
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Issue kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ASSIGNMENT_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([^\s#]*)")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_HOST_SCHEMES = frozenset({"http", "https", "ws", "wss", "ftp", "ftps"})
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}
#: Matched anywhere in a name.
_SENSITIVE_PARTS = (
    "secret",
    "token",
    "password",
    "passwd",
    "passphrase",
    "credential",
    "private",
    "apikey",
)
#: Matched only as a whole ``_``-separated word, so ``MONKEY`` is not a key.
_SENSITIVE_WORDS = frozenset(
    {"key", "pass", "pwd", "auth", "dsn", "salt", "cookie", "cert", "signature"}
)


class EnvContractError(ValueError):
    """A ``.env.example`` template could not be parsed."""


@dataclass(frozen=True)
class EnvVariable:
    """One documented variable.  ``default`` is kept out of ``repr``."""

    name: str
    type: str | None = None
    default: str = field(default="", repr=False)
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContract:
    """The documented variables, sorted by name."""

    variables: tuple[EnvVariable, ...]


@dataclass(frozen=True)
class EnvIssue:
    """One contract violation.

    ``value`` is already safe to display (masked where needed) and is ``None``
    for a missing key.  ``expected`` is the annotated type of a mismatch.
    """

    kind: str
    key: str
    message: str
    expected: str | None = None
    value: str | None = None


@dataclass(frozen=True)
class EnvContractReport:
    """Issues ordered by kind (in :data:`KINDS` order), then key."""

    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(issue.key for issue in self.issues if issue.kind == MISSING_KEY)

    @property
    def extra(self) -> tuple[str, ...]:
        return tuple(issue.key for issue in self.issues if issue.kind == EXTRA_KEY)

    @property
    def mismatched(self) -> tuple[str, ...]:
        return tuple(issue.key for issue in self.issues if issue.kind == TYPE_MISMATCH)

    def format(self) -> str:
        """Return one ``kind: message`` line per issue, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{issue.kind}: {issue.message}" for issue in self.issues)


def is_sensitive_name(name: str) -> bool:
    """Whether a variable name suggests that its value is confidential."""
    lowered = name.lower()
    if any(part in lowered for part in _SENSITIVE_PARTS):
        return True
    return not _SENSITIVE_WORDS.isdisjoint(lowered.split("_"))


def _quoted_value(text: str, number: int) -> tuple[str, str]:
    """Split ``text``, which starts with a quote, into ``(value, rest)``."""
    quote = text[0]
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == quote:
            return "".join(chars), text[index + 1 :]
        if quote == '"' and char == "\\" and index + 1 < len(text):
            following = text[index + 1]
            chars.append(_ESCAPES.get(following, char + following))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise EnvContractError(f"line {number}: unterminated quoted value")


def _split_value(raw: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    text = raw.strip()
    if text.startswith(('"', "'")):
        value, rest = _quoted_value(text, number)
        rest = rest.strip()
        if rest and not rest.startswith("#"):
            raise EnvContractError(f"line {number}: unexpected text after quoted value")
        return value, rest
    # Searching ``raw`` keeps the whitespace in ``KEY= # comment``.
    comment = re.search(r"\s#", raw)
    if comment is None:
        return text, ""
    return raw[: comment.start()].strip(), raw[comment.start() :].strip()


def parse_env_example(text: str) -> EnvContract:
    """Parse the content of a ``.env.example`` file.

    Raises:
        TypeError: If ``text`` is not a string.
        EnvContractError: On a line that is not an assignment, a badly quoted
            value or an unsupported type annotation.
    """
    if not isinstance(text, str):
        raise TypeError(f"template must be a string, got {type(text).__name__}")
    variables: dict[str, EnvVariable] = {}
    secrets: set[str] = set()
    for number, line in enumerate(text.removeprefix("\ufeff").split("\n"), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT_RE.fullmatch(stripped)
        if match is None:
            raise EnvContractError(f"line {number}: expected KEY=value")
        name = match.group(1)
        value, comment = _split_value(match.group(2), number)
        annotation = _ANNOTATION_RE.search(comment)
        kind = annotation.group(1) if annotation else None
        if kind is not None and kind not in TYPES:
            raise EnvContractError(
                f"line {number}: unsupported type annotation (use {'|'.join(TYPES)})"
            )
        if kind == "secret":
            secrets.add(name)
        variables[name] = EnvVariable(name, "secret" if name in secrets else kind, value, number)
    return EnvContract(tuple(variables[name] for name in sorted(variables)))


def load_env_example(path: str | os.PathLike[str]) -> EnvContract:
    """Read and parse a UTF-8 ``.env.example`` file.

    Raises:
        OSError: If the file cannot be read.
        EnvContractError: If it is not UTF-8 or cannot be parsed.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # The decode error carries the raw file bytes, so it is not chained.
        raise EnvContractError("template is not valid UTF-8") from None
    return parse_env_example(text)


def _matches(value: str, kind: str | None) -> bool:
    if kind == "int":
        return _INT_RE.fullmatch(value) is not None
    if kind == "bool":
        return value.lower() in _BOOL_VALUES
    if kind == "url":
        return _is_url(value)
    return True


def _is_url(value: str) -> bool:
    if "://" not in value or any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # Raises ValueError for a non-numeric or out-of-range port.
    except ValueError:
        return False
    if not parts.scheme:
        return False
    if parts.scheme in _HOST_SCHEMES:
        return bool(parts.hostname)
    return bool(parts.netloc or parts.path)


def _display(value: str, sensitive: bool, secrets: tuple[str, ...]) -> str:
    if sensitive or "@" in value or any(secret in value for secret in secrets):
        return MASK
    return value


def check_env_contract(
    contract: EnvContract | str, candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` against a contract or ``.env.example`` text.

    Raises:
        TypeError: If ``contract`` or ``candidate`` has the wrong type, or a
            candidate key or value is not a string.
        EnvContractError: If template text cannot be parsed.
    """
    if isinstance(contract, str):
        contract = parse_env_example(contract)
    elif not isinstance(contract, EnvContract):
        raise TypeError(f"contract must be EnvContract or str, got {type(contract).__name__}")
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str):
            raise TypeError(f"candidate keys must be strings, got {type(key).__name__}")
        if not isinstance(value, str):
            # A key that is not a plain name may itself be pasted secret text.
            label = key if _KEY_RE.fullmatch(key) else MASK
            raise TypeError(f"candidate value for {label} must be a string")

    documented = {variable.name: variable for variable in contract.variables}
    sensitive = {name for name, variable in documented.items() if variable.sensitive}
    sensitive.update(key for key in candidate if is_sensitive_name(key))
    secrets = tuple(
        value
        for name in sensitive
        for value in (
            candidate.get(name, ""),
            documented[name].default if name in documented else "",
        )
        if value
    )

    issues: list[EnvIssue] = []
    for name in sorted(documented.keys() - candidate.keys()):
        issues.append(EnvIssue(MISSING_KEY, name, f"required key {name} is missing"))
    for name in sorted(candidate.keys() - documented.keys()):
        shown = _display(candidate[name], name in sensitive, secrets)
        message = f"key {name} is not documented (value {shown!r})"
        issues.append(EnvIssue(EXTRA_KEY, name, message, value=shown))
    for name in sorted(documented.keys() & candidate.keys()):
        kind = documented[name].type
        if _matches(candidate[name], kind):
            continue
        shown = _display(candidate[name], name in sensitive, secrets)
        message = f"key {name} expects {kind}, got {shown!r}"
        issues.append(EnvIssue(TYPE_MISMATCH, name, message, kind, shown))
    return EnvContractReport(tuple(issues))
