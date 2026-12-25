"""Check a runtime environment against the contract in ``.env.example``.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` records and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning an :class:`EnvContractResult`.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted; an unquoted value ends at a `` #`` inline comment.  An inline
comment may carry a type annotation, ``# type: int``, where the type is one of
:data:`TYPES`; unannotated keys are ``string``.  A ``secret`` value must be
non-empty and differ from the example placeholder.  A key whose example value is
empty is required; a key with an example value is optional.  Malformed lines,
unknown types and duplicate keys raise :class:`ValueError` whose message names
the line number but never quotes the line.

Findings
--------
Each :class:`EnvContractFinding` has a ``kind`` (one of :data:`KINDS`), the
``key`` concerned, the offending ``value`` as displayed (``None`` when no
value is involved) and a ``message``.  Values of ``secret``-annotated keys and
of keys with a sensitive name (see :func:`is_sensitive_name`) are replaced by
:data:`MASK` everywhere, so raw secrets never reach diagnostic output.
Findings are sorted by kind in :data:`KINDS` order, then key.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractFinding",
    "EnvContractResult",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
    "render_report",
]

#: Supported type annotations.
TYPES: tuple[str, ...] = ("string", "int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
TYPE_MISMATCH = "type_mismatch"
EXTRA_KEY = "extra_key"
KINDS: tuple[str, ...] = (MISSING_KEY, TYPE_MISMATCH, EXTRA_KEY)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Replacement shown for every masked value; fixed length so nothing leaks.
MASK = "********"

_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_TYPE_RE = re.compile(r"\btype:\s*(\S+)", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_WORDS = frozenset(
    {"SECRET", "PASSWORD", "PASSWD", "PWD", "TOKEN", "KEY", "CREDENTIAL", "CREDENTIALS", "AUTH", "PRIVATE"}
)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable; ``line`` is its 1-based template line."""

    name: str
    type: str = "string"
    default: str = ""
    line: int = 0

    @property
    def required(self) -> bool:
        """Return ``True`` when the template gives no example value."""
        return self.default == ""


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; see the module docstring for the fields."""

    kind: str
    key: str
    value: str | None
    message: str


@dataclass(frozen=True)
class EnvContractResult:
    """Result of :func:`check_env_contract`."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not self.findings


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when an ``_``-separated word of ``name`` is sensitive.

    ``API_KEY`` and ``DB_PASSWORD`` are sensitive; ``MONKEY_COUNT`` is not.
    """
    return any(word in _SENSITIVE_WORDS for word in name.upper().split("_"))


def _split_value(raw: str, number: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the right-hand side of an assignment."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise ValueError(f"line {number}: unterminated quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return raw[1:end], rest[1:]
    if raw.startswith("#"):
        return "", raw[1:]
    match = re.search(r"\s#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def _annotated_type(comment: str, number: int) -> str:
    match = _TYPE_RE.search(comment)
    if match is None:
        return "string"
    var_type = match.group(1).lower()
    if var_type not in TYPES:
        raise ValueError(f"line {number}: unknown type annotation {var_type!r}")
    return var_type


def parse_env_example(text: str) -> tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs in template order."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvVarSpec] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {number}: expected a KEY=VALUE assignment")
        name = match.group(1)
        if name in specs:
            raise ValueError(f"line {number}: duplicate key {name} (first defined on line {specs[name].line})")
        value, comment = _split_value(match.group(2), number)
        specs[name] = EnvVarSpec(name, _annotated_type(comment, number), value, number)
    return tuple(specs.values())


def _matches_type(value: str, spec: EnvVarSpec) -> bool:
    if spec.type == "int":
        return bool(_INT_RE.fullmatch(value))
    if spec.type == "bool":
        return value.lower() in _BOOLEANS
    if spec.type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    if spec.type == "secret":
        return value != "" and value != spec.default
    return True


def _display(name: str, value: str, secret: bool) -> str:
    return MASK if secret or is_sensitive_name(name) else repr(value)


def check_env_contract(
    contract: str | Iterable[EnvVarSpec],
    candidate: Mapping[str, str],
) -> EnvContractResult:
    """Validate ``candidate`` against ``contract``; see the module docstring.

    ``contract`` is ``.env.example`` text or specs from :func:`parse_env_example`.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else tuple(contract)
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    findings: list[EnvContractFinding] = []
    documented = {spec.name for spec in specs}
    for spec in specs:
        if spec.name not in candidate:
            if spec.required:
                findings.append(
                    EnvContractFinding(MISSING_KEY, spec.name, None, f"{spec.name} is required but not set")
                )
            continue
        value = candidate[spec.name]
        if not isinstance(value, str):
            raise TypeError(f"value of {spec.name} must be a string, got {type(value).__name__}")
        if not _matches_type(value, spec):
            shown = _display(spec.name, value, spec.type == "secret")
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH, spec.name, shown, f"{spec.name} must be a valid {spec.type}, got {shown}"
                )
            )
    for name in candidate:
        if name not in documented:
            shown = _display(name, str(candidate[name]), secret=False)
            findings.append(
                EnvContractFinding(
                    EXTRA_KEY, name, shown, f"{name} is set to {shown} but not documented in .env.example"
                )
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return EnvContractResult(tuple(findings))


def render_report(result: EnvContractResult) -> str:
    """Render ``result`` as one ``kind: message`` line per finding."""
    if result.ok:
        return "env contract: ok\n"
    lines = [f"env contract: {len(result.findings)} problem(s)"]
    lines.extend(f"{finding.kind}: {finding.message}" for finding in result.findings)
    return "\n".join(lines) + "\n"
