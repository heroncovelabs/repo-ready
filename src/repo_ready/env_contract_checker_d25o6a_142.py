"""Check a candidate runtime environment against a ``.env.example`` contract.

Pure standard library and fully deterministic.  The public entry points are:

- :func:`parse_env_example` turns the text of a ``.env.example`` file into a
  mapping of :class:`EnvSpec` records;
- :func:`check_env_contract` compares a candidate mapping (for example a
  dictionary built from ``os.environ``) with those specs and returns an
  :class:`EnvContractResult`;
- :func:`render_result` formats a result as text.

Template format
---------------
Blank lines and ``#`` comment lines are skipped.  Every other line reads
``KEY=VALUE`` (an optional leading ``export`` is allowed).  Values may be
single- or double-quoted; an unquoted value ends at an inline `` #`` comment.
An inline comment may carry a type annotation ``# type: int|bool|url|secret``.
Without an annotation the type is ``str``.

A key with an empty value is *required*; a key with a non-empty value is
optional and that value is its documented default.  A key is *secret* when it
is annotated ``type: secret`` or when its name looks sensitive (for example
``DB_PASSWORD``, ``API_TOKEN``, ``PRIVATE_KEY``).

Validation
----------
:func:`check_env_contract` reports three kinds of problem:

- ``missing``: a required key is absent from the candidate or is empty;
- ``extra``: the candidate defines a key the template does not document;
- ``type``: a non-empty value does not satisfy its declared type.

Secret values never appear in any output.  Every diagnostic that involves a
secret-named or secret-typed key shows :data:`MASK` instead of the value, and
messages for type errors describe the expected type without quoting the value.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "EnvContractError",
    "EnvContractResult",
    "EnvIssue",
    "EnvSpec",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "render_result",
]

MASK = "********"
TYPES = frozenset({"str", "int", "bool", "url", "secret"})

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"(?:^|\s)type:\s*([A-Za-z]+)\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"pass(?:word|wd)?|secret|token|api[_-]?key|private[_-]?key|credential|auth",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOL_TEXT = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvContractError(ValueError):
    """Raised when a ``.env.example`` template is malformed."""


@dataclass(frozen=True)
class EnvSpec:
    """A variable documented by a ``.env.example`` template."""

    name: str
    type: str
    required: bool
    default: str
    secret: bool
    line: int


@dataclass(frozen=True)
class EnvIssue:
    """One problem found by :func:`check_env_contract`.

    ``kind`` is ``"missing"``, ``"extra"`` or ``"type"``.  ``display`` is the
    value as it may be shown: :data:`MASK` for secrets, otherwise the raw
    value for type errors and ``""`` where no value applies.
    """

    kind: str
    name: str
    message: str
    display: str = ""


@dataclass(frozen=True)
class EnvContractResult:
    """Outcome of checking a candidate environment against a contract."""

    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    issues: tuple[EnvIssue, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.missing and not self.extra and not self.issues


def is_sensitive_name(name: str) -> bool:
    """Return True when a variable name looks like it holds a secret."""
    return _SENSITIVE_NAME.search(name) is not None


def mask_value(name: str, value: str, specs: Mapping[str, EnvSpec] | None = None) -> str:
    """Return ``value`` unchanged unless ``name`` is secret, then :data:`MASK`."""
    spec = specs.get(name) if specs else None
    if (spec is not None and spec.secret) or is_sensitive_name(name):
        return MASK
    return value


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, comment-text)."""
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        i = 1
        while i < len(raw):
            ch = raw[i]
            if quote == '"' and ch == "\\" and i + 1 < len(raw):
                chars.append(raw[i + 1])
                i += 2
                continue
            if ch == quote:
                rest = raw[i + 1 :].strip()
                if rest and not rest.startswith("#"):
                    raise EnvContractError(f"line {line_no}: unexpected text after closing quote")
                return "".join(chars), rest
            chars.append(ch)
            i += 1
        raise EnvContractError(f"line {line_no}: unterminated quoted value")
    if raw.startswith("#"):
        return "", raw
    match = re.search(r"\s#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.start() :].strip()


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name.

    Raises :class:`EnvContractError` for malformed lines, unknown type
    annotations and duplicate keys.
    """
    specs: dict[str, EnvSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise EnvContractError(f"line {line_no}: expected KEY=VALUE")
        if key in specs:
            raise EnvContractError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(raw.lstrip(), line_no)
        var_type = "str"
        annotation = _TYPE_ANNOTATION.search(comment)
        if annotation is not None:
            declared = annotation.group(1).lower()
            if declared not in TYPES:
                raise EnvContractError(f"line {line_no}: unknown type {declared!r}")
            var_type = declared
        secret = var_type == "secret" or is_sensitive_name(key)
        specs[key] = EnvSpec(
            name=key,
            type=var_type,
            required=value == "",
            default=value,
            secret=secret,
            line=line_no,
        )
    return specs


def _type_error(var_type: str, value: str) -> str | None:
    """Return a description of why ``value`` fails ``var_type``, or None if it passes."""
    if var_type == "int":
        return None if _INT.fullmatch(value) else "expected an integer"
    if var_type == "bool":
        return None if value.lower() in _BOOL_TEXT else "expected a boolean (true/false/1/0/yes/no/on/off)"
    if var_type == "url":
        if any(ch.isspace() for ch in value):
            return "expected a URL"
        try:
            parts = urlsplit(value)
        except ValueError:
            return "expected a URL"
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", parts.scheme or "") and (parts.netloc or parts.path):
            return None
        return "expected a URL"
    return None


def check_env_contract(specs: Mapping[str, EnvSpec], candidate: Mapping[str, object]) -> EnvContractResult:
    """Compare ``candidate`` with ``specs`` and report every problem.

    Candidate values are converted with ``str``; ``None`` counts as empty.
    Output tuples are sorted by name so results are deterministic.
    """
    values = {str(k): "" if v is None else str(v) for k, v in candidate.items()}
    missing: list[str] = []
    issues: list[EnvIssue] = []

    for name in sorted(specs):
        spec = specs[name]
        value = values.get(name, "")
        if value == "":
            if spec.required:
                missing.append(name)
                issues.append(EnvIssue("missing", name, f"required variable {name} is not set"))
            continue
        if spec.type == "secret":
            continue  # any non-empty secret satisfies its declared type
        problem = _type_error(spec.type, value)
        if problem is not None:
            display = mask_value(name, value, specs)
            issues.append(EnvIssue("type", name, f"{name} must be type {spec.type}: {problem}", display))

    extra = sorted(name for name in values if name not in specs)
    for name in extra:
        issues.append(EnvIssue("extra", name, f"{name} is not documented in .env.example"))

    return EnvContractResult(
        missing=tuple(missing),
        extra=tuple(extra),
        issues=tuple(sorted(issues, key=lambda i: (i.kind, i.name))),
    )


def render_result(result: EnvContractResult) -> str:
    """Render a result as deterministic text; secret values are masked."""
    if result.ok:
        return "env contract: OK"
    lines = [f"env contract: {len(result.issues)} issue(s)"]
    for issue in result.issues:
        suffix = f" (value: {issue.display})" if issue.display else ""
        lines.append(f"- [{issue.kind}] {issue.message}{suffix}")
    return "\n".join(lines)
