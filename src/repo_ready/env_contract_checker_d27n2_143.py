"""Check a candidate environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
template text into :class:`EnvDecl` records and :func:`check_env_contract`
compares a candidate mapping with them, returning sorted :class:`EnvFinding`
records.

The template
------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted;
an unquoted value ends at a `` #`` inline comment.  An inline comment of the
form ``# type: int|bool|url|secret|string`` declares the type of the variable
(default ``string``).  The first definition of a key wins.  A malformed line
or unknown annotation raises :class:`ValueError` naming only the line number,
so template content is never echoed.

Findings
--------
Every documented key is required.  Kinds are ``missing`` (error, unset or
empty), ``type`` (error, value does not match the declared type) and
``extra`` (warning, candidate key not documented in the template).

Secrets
-------
A variable is secret when it is annotated ``type: secret`` or its name
contains a sensitive marker (see :data:`SENSITIVE_MARKERS`).  Its value is
never shown in a finding; :func:`mask_value` renders :data:`MASK` instead.
Messages never include values of ``extra`` keys.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit

TYPES = ("string", "int", "bool", "url", "secret")
KINDS = ("missing", "type", "extra")
MASK = "***"
SENSITIVE_MARKERS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "TOKEN",
    "API_KEY",
    "PRIVATE",
    "CREDENTIAL",
    "PASS",
    "KEY",
)

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_ANNOT = re.compile(r"#\s*type:\s*([A-Za-z]+)\s*\Z", re.IGNORECASE)
_INLINE_COMMENT = re.compile(r"(^|\s)#")
_INT = re.compile(r"[+-]?[0-9]+\Z")
_BOOL_WORDS = frozenset({"true", "false", "yes", "no", "1", "0"})


@dataclass(frozen=True)
class EnvDecl:
    """A variable documented in the template."""

    name: str
    type: str
    line: int
    secret: bool


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``variable`` is ``""`` for none."""

    kind: str
    severity: str
    variable: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Return True when ``name`` contains a sensitive marker."""
    upper = name.upper()
    return any(marker in upper for marker in SENSITIVE_MARKERS)


def mask_value(decl: EnvDecl, value: str) -> str:
    """Return ``value`` unless the declaration is secret, then :data:`MASK`."""
    return MASK if decl.secret else value


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end < 0:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        tail = rest[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return rest[1:end], tail
    match = _INLINE_COMMENT.search(rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].strip(), rest[match.start() :].strip()


def parse_env_example(text: str) -> dict[str, EnvDecl]:
    """Parse ``.env.example`` text into declarations keyed by variable name."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    decls: dict[str, EnvDecl] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep or not _NAME.match(name):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        _, comment = _split_value(rest, lineno)
        var_type = "string"
        if comment:
            match = _ANNOT.match(comment)
            if match is not None:
                var_type = match.group(1).lower()
                if var_type not in TYPES:
                    raise ValueError(f"line {lineno}: unknown type annotation")
        if name in decls:
            continue
        decls[name] = EnvDecl(
            name=name,
            type=var_type,
            line=lineno,
            secret=var_type == "secret" or is_sensitive_name(name),
        )
    return decls


def _matches_type(var_type: str, value: str) -> bool:
    if var_type in ("string", "secret"):
        return True
    if var_type == "int":
        return _INT.match(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_WORDS
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme) and bool(parts.netloc)
    return False


_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}


def check_env_contract(
    template: str, candidate: Mapping[str, str]
) -> list[EnvFinding]:
    """Compare ``candidate`` with the contract in ``template``.

    Returns findings sorted by kind (:data:`KINDS` order) then variable name.
    Raises :class:`TypeError` when ``candidate`` is not a mapping of strings.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be str")
    decls = parse_env_example(template)
    findings: list[EnvFinding] = []
    for name in sorted(decls):
        decl = decls[name]
        value = candidate.get(name, "")
        if value == "":
            findings.append(
                EnvFinding(
                    "missing", "error", name, f"{name} is required but not set"
                )
            )
        elif not _matches_type(decl.type, value):
            shown = mask_value(decl, value)
            findings.append(
                EnvFinding(
                    "type",
                    "error",
                    name,
                    f"{name} must be {decl.type}, got '{shown}'",
                )
            )
    for name in sorted(candidate):
        if name not in decls:
            findings.append(
                EnvFinding(
                    "extra",
                    "warning",
                    name,
                    f"{name} is not documented in .env.example",
                )
            )
    findings.sort(key=lambda f: (_KIND_ORDER[f.kind], f.variable))
    return findings
