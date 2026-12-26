"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library.  :func:`parse_env_example` reads the template text into
an ordered mapping of :class:`EnvVarSpec`; :func:`check_env_contract` compares a
candidate mapping (for example ``os.environ``) with that contract and returns a
:class:`ContractReport`.

The template
------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted; an
unquoted value ends at a `` #`` inline comment.  An inline comment may carry a
type annotation ``# type: int|bool|url|secret``; without one the variable is a
plain string.

- A key whose example value is empty is **required**; a key with a non-empty
  example value is optional.
- ``type: secret`` marks the value as secret.  Names containing ``SECRET``,
  ``PASSWORD``, ``PASSWD``, ``TOKEN``, ``APIKEY``, ``API_KEY``, ``PRIVATE_KEY``
  or ``CREDENTIAL`` are secret regardless of annotation.
- Example values are never stored, so a secret pasted into the template is not
  retained.

Malformed templates (bad lines, unterminated quotes, unknown annotations, and
duplicate keys) raise :class:`EnvExampleError`.

Checks
------
- ``missing_required``: a required key is absent or empty in the candidate.
- ``extra_key``: the candidate sets a key the template does not document.
- ``type_mismatch``: a non-empty candidate value is not valid for its type.

Diagnostics never contain the raw value of a secret or secret-named variable:
those values are replaced by :data:`MASK`.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "ANNOTATION_TYPES",
    "MASK",
    "MISSING_REQUIRED",
    "EXTRA_KEY",
    "TYPE_MISMATCH",
    "ISSUE_KINDS",
    "EnvExampleError",
    "EnvVarSpec",
    "ContractIssue",
    "ContractReport",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
    "check_env_contract",
]

#: Annotation words accepted after ``type:`` in an inline comment.
ANNOTATION_TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement shown instead of any secret or sensitive-named value.
MASK = "********"

MISSING_REQUIRED = "missing_required"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
ISSUE_KINDS: tuple[str, ...] = (MISSING_REQUIRED, EXTRA_KEY, TYPE_MISMATCH)

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_LINE_RE = re.compile(rf"(?:export\s+)?({_NAME})\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"(?:^|\s)type:\s*([A-Za-z]*)(?![A-Za-z])", re.IGNORECASE)
_INTEGER_RE = re.compile(r"[+-]?[0-9]+", re.ASCII)
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|TOKEN|APIKEY|API_KEY|PRIVATE_KEY|CREDENTIAL",
    re.IGNORECASE,
)
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvExampleError(ValueError):
    """Raised when a ``.env.example`` template is malformed.

    Messages cite line numbers and key names only, never values.
    """


@dataclass(frozen=True)
class EnvVarSpec:
    """One variable documented in a template.

    ``kind`` is ``"string"``, ``"int"``, ``"bool"`` or ``"url"``; ``secret`` is
    set for ``type: secret`` annotations and for sensitive names.
    """

    name: str
    line: int
    kind: str
    required: bool
    secret: bool


@dataclass(frozen=True)
class ContractIssue:
    """One contract violation with an already-masked message."""

    kind: str
    name: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`."""

    issues: tuple[ContractIssue, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no issues."""
        return not self.issues

    def render(self) -> str:
        """Return one masked line per issue, or an empty string when ok."""
        return "\n".join(f"{issue.kind} {issue.name}: {issue.message}" for issue in self.issues)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when a variable name looks like it holds a secret."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(name: str, value: str, secret: bool) -> str:
    """Return ``value`` for display, or :data:`MASK` for a secret variable."""
    if secret or is_sensitive_name(name):
        return MASK
    return repr(value)


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise EnvExampleError(f"line {line}: unterminated quoted value")
        value = raw[1:end]
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {line}: unexpected text after quoted value")
        return value, rest[1:].strip() if rest else ""
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.end() :].strip()


def _annotation(comment: str, line: int) -> str | None:
    match = _ANNOTATION_RE.search(comment)
    if match is None:
        return None
    word = match.group(1).lower()
    if word not in ANNOTATION_TYPES:
        raise EnvExampleError(f"line {line}: unknown type annotation {word!r}")
    return word


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    if not isinstance(text, str):
        raise TypeError(f"example text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvVarSpec] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(f"line {number}: not a KEY=VALUE assignment")
        name = match.group(1)
        if name in specs:
            raise EnvExampleError(f"line {number}: {name} already defined on line {specs[name].line}")
        value, comment = _split_value(match.group(2), number)
        annotation = _annotation(comment, number)
        secret = annotation == "secret" or is_sensitive_name(name)
        kind = "string" if annotation in (None, "secret") else annotation
        specs[name] = EnvVarSpec(name, number, kind, required=value == "", secret=secret)
    return specs


def parse_env_example_file(path: str | os.PathLike[str]) -> dict[str, EnvVarSpec]:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it.

    Raises :class:`OSError` when the file cannot be read and
    :class:`EnvExampleError` when its contents are malformed.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like, got {type(path).__name__}")
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _valid(kind: str, value: str) -> bool:
    if kind == "int":
        return bool(_INTEGER_RE.fullmatch(value))
    if kind == "bool":
        return value.lower() in _BOOLEANS
    if kind == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare ``candidate`` with the contract in ``example_text``.

    Issues are ordered: missing required keys and type mismatches in template
    order, then extra keys sorted by name.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    specs = parse_env_example(example_text)
    issues: list[ContractIssue] = []
    for spec in specs.values():
        value = candidate.get(spec.name, "")
        if value == "":
            if spec.required:
                issues.append(
                    ContractIssue(MISSING_REQUIRED, spec.name, f"{spec.name} is required but not set")
                )
            continue
        if not _valid(spec.kind, value):
            shown = mask_value(spec.name, value, spec.secret)
            issues.append(
                ContractIssue(
                    TYPE_MISMATCH,
                    spec.name,
                    f"{spec.name} must be a valid {spec.kind}, got {shown}",
                )
            )
    for name in sorted(set(candidate) - set(specs)):
        issues.append(
            ContractIssue(EXTRA_KEY, name, f"{name} is set but not documented in .env.example")
        )
    return ContractReport(tuple(issues))
