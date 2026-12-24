"""Deterministic ``.env.example`` vs runtime environment contract checker.

``parse_env_example`` reads the text of a ``.env.example`` template:

- blank lines and ``#`` comment lines are ignored;
- ``KEY=value``, ``export KEY=value``, ``KEY="quoted"`` and ``KEY='quoted'``
  are supported; trailing ``# comments`` after a value are stripped;
- an inline ``# type: int|bool|url|secret`` annotation declares the expected
  type of a key (any other ``# type:`` name is rejected);
- a key whose value is empty is *required*; a key with a non-empty value is
  optional and carries that value as its default.

``validate_candidate`` compares a candidate mapping (e.g. ``os.environ``)
against the parsed template and reports missing required keys, extra
undocumented keys and type mismatches.  Empty candidate values are treated as
unset.

Secrets are never printed: keys annotated ``# type: secret`` and keys whose
name contains a sensitive marker (``SECRET``, ``PASSWORD``, ``TOKEN``, ...)
are rendered as :data:`MASK` in every diagnostic.  Malformed templates raise
:class:`EnvContractError` with a line number and no value content.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "ALLOWED_TYPES",
    "MASK",
    "ContractReport",
    "EnvContractError",
    "EnvSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
    "validate_candidate",
]

ALLOWED_TYPES = frozenset({"int", "bool", "url", "secret"})
MASK = "***"
SENSITIVE_MARKERS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "TOKEN",
    "KEY",
    "PRIVATE",
    "CREDENTIAL",
    "AUTH",
)

_KEY_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"#\s*type:\s*([A-Za-z]+)", re.IGNORECASE)
_UNQUOTED_RE = re.compile(r"^(.*?)(?:\s+(#.*))?$")
_INT_RE = re.compile(r"[+-]?\d+")
_URL_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_TRUE_VALUES = frozenset({"true", "1", "yes", "on"})
_FALSE_VALUES = frozenset({"false", "0", "no", "off"})


class EnvContractError(ValueError):
    """Raised when a ``.env.example`` template is malformed."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from ``.env.example``.

    ``default`` is the template value (empty for required keys), ``type`` is the
    annotated type or ``None``, and ``secret`` is ``True`` for ``# type: secret``.
    """

    name: str
    default: str
    required: bool
    type: str | None
    secret: bool


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`validate_candidate`.

    ``missing`` and ``extra`` hold key names; ``type_errors`` holds messages in
    which secret or sensitive values are replaced by :data:`MASK`.
    """

    missing: tuple[str, ...]
    extra: tuple[str, ...]
    type_errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not (self.missing or self.extra or self.type_errors)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when an env var name looks like it holds a secret."""
    upper = name.upper()
    return any(marker in upper for marker in SENSITIVE_MARKERS)


def _display(spec: EnvSpec, value: str) -> str:
    """Render a value for diagnostics, masking secrets and sensitive names."""
    if spec.secret or is_sensitive_name(spec.name):
        return MASK
    return repr(value)


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise EnvContractError(f"line {lineno}: unterminated quoted value")
        trailing = rest[end + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise EnvContractError(f"line {lineno}: unexpected text after quoted value")
        return rest[1:end], trailing
    if rest.startswith("#"):
        return "", rest
    match = _UNQUOTED_RE.match(rest)
    assert match is not None  # the pattern matches any single line
    return match.group(1).strip(), match.group(2) or ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvSpec] = {}
    for lineno, raw in enumerate(text.lstrip("\ufeff").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _KEY_RE.match(line)
        if match is None:
            raise EnvContractError(f"line {lineno}: not a KEY=value assignment")
        name = match.group(1)
        value, comment = _split_value(match.group(2).strip(), lineno)
        kind = None
        type_match = _TYPE_RE.search(comment)
        if type_match is not None:
            kind = type_match.group(1).lower()
            if kind not in ALLOWED_TYPES:
                raise EnvContractError(
                    f"line {lineno}: unknown type annotation {type_match.group(1)!r}"
                )
        if name in specs:
            raise EnvContractError(f"line {lineno}: duplicate key {name}")
        specs[name] = EnvSpec(
            name=name,
            default=value,
            required=value == "",
            type=kind,
            secret=kind == "secret",
        )
    return specs


def _is_int(value: str) -> bool:
    return _INT_RE.fullmatch(value) is not None


def _is_bool(value: str) -> bool:
    lowered = value.lower()
    return lowered in _TRUE_VALUES or lowered in _FALSE_VALUES


def _is_url(value: str) -> bool:
    if any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(parts.netloc) and _URL_SCHEME_RE.fullmatch(parts.scheme) is not None


_CHECKS = {
    "int": _is_int,
    "bool": _is_bool,
    "url": _is_url,
    "secret": lambda value: True,
}


def validate_candidate(
    specs: Mapping[str, EnvSpec], candidate: Mapping[str, str]
) -> ContractReport:
    """Compare a candidate environment mapping against parsed template specs."""
    missing: list[str] = []
    type_errors: list[str] = []
    for name, spec in specs.items():
        value = candidate.get(name)
        if value is None or value == "":
            if spec.required:
                missing.append(name)
            continue
        if spec.type is not None and not _CHECKS[spec.type](value):
            type_errors.append(
                f"{name}: expected {spec.type}, got {_display(spec, value)}"
            )
    extra = sorted(name for name in candidate if name not in specs)
    return ContractReport(
        missing=tuple(missing),
        extra=tuple(extra),
        type_errors=tuple(type_errors),
    )


def check_env_contract(template_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Parse ``template_text`` and validate ``candidate`` against it."""
    return validate_candidate(parse_env_example(template_text), candidate)
