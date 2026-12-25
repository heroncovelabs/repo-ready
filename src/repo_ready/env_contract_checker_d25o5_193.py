"""Deterministic ``.env.example`` versus runtime environment contract checker.

Pure standard library.  :func:`check_env_contract` parses the text of a
``.env.example`` file, reads the optional inline type annotations written as
``# type: int|bool|url|secret`` and validates a candidate mapping (for example
``os.environ``) against the documented contract.

Template syntax
---------------
Blank lines and full-line ``#`` comments are skipped.  Other lines read
``KEY=VALUE`` (an optional ``export`` prefix is allowed).  Values may be single
or double quoted; an unquoted value ends at a `` #`` inline comment.  A
``# type: ...`` annotation in that inline comment declares the type of the
variable.  Recognised annotations are ``int``, ``bool``, ``url`` and
``secret``; any other annotation text is ignored.  Variables without an
annotation are untyped strings.  Variables annotated ``secret`` (or whose name
looks sensitive) are masked in every diagnostic.

Checks
------
- ``missing_required``: a required key is absent or empty in the candidate.
- ``extra_key``: a candidate key is not documented in the template.
- ``type_mismatch``: a present value does not match its declared type.

Masking
-------
Values of secret variables never appear in diagnostics.  A sensitive value is
replaced by :data:`MASK`.  The check ``is_sensitive_name`` is applied to every
variable name, so ``DB_PASSWORD`` is masked even without an annotation.
Diagnostics never quote candidate values of any variable.

Results are sorted by ``(kind order, variable)`` so output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "KIND_MISSING_REQUIRED",
    "KIND_EXTRA_KEY",
    "KIND_TYPE_MISMATCH",
    "KINDS",
    "TEMPLATE_TYPES",
    "TemplateVar",
    "Diagnostic",
    "ContractResult",
    "parse_env_example",
    "load_env_example",
    "is_sensitive_name",
    "mask_value",
    "check_env_contract",
]

#: Replacement text used in place of any sensitive value.
MASK = "********"

KIND_MISSING_REQUIRED = "missing_required"
KIND_EXTRA_KEY = "extra_key"
KIND_TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds in report order.
KINDS: tuple[str, ...] = (KIND_MISSING_REQUIRED, KIND_TYPE_MISMATCH, KIND_EXTRA_KEY)

#: Map of annotation keyword to the declared type name.
TEMPLATE_TYPES: Mapping[str, str] = {
    "int": "int",
    "bool": "bool",
    "url": "url",
    "secret": "secret",
}

_KEY_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION_RE = re.compile(r"#\s*type:\s*([A-Za-z]+)\s*$")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_MARKERS = ("PASSWORD", "PASSWD", "SECRET", "TOKEN", "API_KEY", "APIKEY", "PRIVATE_KEY", "CREDENTIAL")


@dataclass(frozen=True)
class TemplateVar:
    """One documented variable: its raw example value, type and line."""

    name: str
    value: str
    declared_type: str | None
    line: int
    required: bool
    secret: bool


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation.  ``value`` is already masked when sensitive."""

    kind: str
    variable: str
    message: str
    value: str | None = None


@dataclass(frozen=True)
class ContractResult:
    """Outcome of :func:`check_env_contract`."""

    diagnostics: tuple[Diagnostic, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no diagnostics."""
        return not self.diagnostics


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` looks like it holds a secret."""
    if not isinstance(name, str):
        raise TypeError(f"name must be a string, got {type(name).__name__}")
    upper = name.upper()
    return any(marker in upper for marker in _SENSITIVE_MARKERS)


def mask_value(name: str, value: str | None, secret: bool = False) -> str | None:
    """Return ``value`` masked when ``secret`` or the name is sensitive."""
    if value is None:
        return None
    if secret or is_sensitive_name(name):
        return MASK
    return value


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``.

    ``comment`` is the trailing inline comment, starting at ``#``, or ``""``.
    Malformed quoting raises :class:`ValueError` without echoing the value.
    """
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise ValueError(f"line {line_no}: unterminated quote")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after closing quote")
        return raw[1:end], rest
    # A comment starts at " #" or at a leading "#" followed by a space, so
    # "COLOR=#fff" keeps its value while "OPT= # type: bool" has no value.
    match = re.search(r"\s#|^#(?=\s|$)", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.start() :].strip()


def parse_env_example(text: str) -> tuple[TemplateVar, ...]:
    """Parse ``.env.example`` text into variables, in file order.

    A variable is *required* when its example value is non-empty; an empty
    example value marks it optional.  Its type comes from a ``# type:``
    annotation, and ``secret`` marks it sensitive.  Raises :class:`TypeError`
    for non-text input and :class:`ValueError` for malformed lines or a
    variable defined twice.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    variables: list[TemplateVar] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _KEY_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: not a KEY=VALUE assignment")
        name, raw_value = match.group(1), match.group(2)
        value, comment = _split_value(raw_value, line_no)
        if name in seen:
            raise ValueError(f"line {line_no}: {name} is defined more than once")
        seen.add(name)
        annotation = _TYPE_ANNOTATION_RE.search(comment)
        declared: str | None = None
        if annotation is not None:
            keyword = annotation.group(1).lower()
            # Unknown annotation words are ignored, leaving the variable untyped.
            declared = TEMPLATE_TYPES.get(keyword)
        variables.append(
            TemplateVar(
                name=name,
                value=value,
                declared_type=declared,
                line=line_no,
                required=value != "",
                secret=declared == "secret" or is_sensitive_name(name),
            )
        )
    return tuple(variables)


def load_env_example(path: str | Path) -> tuple[TemplateVar, ...]:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it.

    Raises :class:`TypeError` when ``path`` is not a ``str`` or ``Path``,
    :class:`ValueError` when it is empty, :class:`FileNotFoundError` when the
    file does not exist, and the parser's :class:`ValueError` for bad content.
    """
    if not isinstance(path, (str, Path)):
        raise TypeError(f"path must be a str or Path, got {type(path).__name__}")
    if str(path) == "":
        raise ValueError("path must not be empty")
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _type_ok(declared: str, value: str) -> bool:
    if declared == "int":
        return bool(_INT_RE.fullmatch(value))
    if declared == "bool":
        return value.lower() in _BOOL_VALUES
    if declared == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(envExampleText: str, candidate: Mapping[str, str]) -> ContractResult:
    """Check ``candidate`` against the contract in ``envExampleText``.

    Reports required variables that are absent or empty, candidate keys not
    documented in the template, and values that do not match their ``int``,
    ``bool`` or ``url`` annotation.  Secret values are masked in the ``value``
    field of each diagnostic, and messages never quote values.  Diagnostics
    are sorted by :data:`KINDS` order, then variable name.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    variables = parse_env_example(envExampleText)
    documented = {var.name for var in variables}
    diagnostics: list[Diagnostic] = []
    for var in variables:
        supplied = candidate.get(var.name, "")
        if var.required and supplied == "":
            diagnostics.append(
                Diagnostic(KIND_MISSING_REQUIRED, var.name, f"required variable {var.name} is missing or empty")
            )
            continue
        if supplied == "" or var.declared_type in (None, "secret"):
            continue
        if not _type_ok(var.declared_type, supplied):
            diagnostics.append(
                Diagnostic(
                    KIND_TYPE_MISMATCH,
                    var.name,
                    f"{var.name} does not match type {var.declared_type}",
                    mask_value(var.name, supplied, var.secret),
                )
            )
    for name in sorted(candidate):
        if name not in documented:
            diagnostics.append(Diagnostic(KIND_EXTRA_KEY, name, f"{name} is not documented in .env.example"))
    diagnostics.sort(key=lambda d: (KINDS.index(d.kind), d.variable))
    return ContractResult(tuple(diagnostics))
