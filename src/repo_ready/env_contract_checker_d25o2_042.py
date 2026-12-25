"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries, and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=VALUE``, optionally prefixed with ``export``.  ``KEY``
  must match ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- ``VALUE`` is unquoted, ``"double quoted"`` (``\\"``, ``\\\\`` and ``\\n``
  escapes) or ``'single quoted'`` (literal).  An unquoted value ends at a ``#``
  preceded by whitespace, so ``URL=http://host/#frag`` keeps its fragment.
- An inline comment may carry a type annotation, ``# type: int``, with one of
  :data:`TYPES`; the default type is ``str``.  The word ``optional`` in the
  same comment (``# type: int, optional``) marks the key as not required.

Findings
--------
A finding has a ``kind`` from :data:`KINDS`: ``missing`` (a required key is
absent from the candidate), ``extra`` (the candidate holds an undocumented key)
or ``type_mismatch`` (a value does not parse as its declared type).  Findings
are sorted by kind, then key, so the report never depends on input order.

Masking
-------
A value whose key is annotated ``secret`` or whose name looks sensitive (see
:func:`is_sensitive_name`) is replaced by :data:`MASK` before it is stored in
a finding, so raw secrets never reach messages, ``repr`` or rendered output.
Parse errors report only the line number, never the line content.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "load_env_example",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported type annotations; ``str`` is the default for unannotated keys.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown instead of a sensitive value; it never reveals length.
MASK = "********"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT = re.compile(r"export\s+")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|TOKEN|PASSWORD|PASSWD|PASSPHRASE|CREDENTIAL|PRIVATE|API_?KEY|ACCESS_?KEY"
    r"|AUTH|COOKIE|SESSION|SALT|SIGNATURE|DSN|(?:^|_)PWD(?:_|$)|(?:^|_)KEY(?:_|$)",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?[0-9]+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    example: str = ""
    line: int = 0

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; ``value`` is already masked when sensitive."""

    kind: str
    key: str
    message: str
    expected_type: str = ""
    value: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EnvContractReport:
    """The sorted findings of :func:`check_env_contract`."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def by_kind(self, kind: str) -> tuple[EnvContractFinding, ...]:
        return tuple(finding for finding in self.findings if finding.kind == kind)

    def render(self) -> str:
        """Return one ``kind: message`` line per finding, or an OK summary."""
        if self.ok:
            return "env contract OK"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "findings": [finding.to_dict() for finding in self.findings]}


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a secret (``DB_PASSWORD``, ``API_KEY`` ...)."""
    return bool(_SENSITIVE_NAME.search(name))


def _parse_double_quoted(body: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, rest)`` for ``body`` starting after an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body) and body[index + 1] in _ESCAPES:
            chars.append(_ESCAPES[body[index + 1]])
            index += 2
            continue
        if char == '"':
            return "".join(chars), body[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        if raw[0] == '"':
            value, rest = _parse_double_quoted(raw[1:], line_no)
        else:
            close = raw.find("'", 1)
            if close < 0:
                raise ValueError(f"line {line_no}: unterminated single-quoted value")
            value, rest = raw[1:close], raw[close + 1 :]
        rest = rest.strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, rest[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :]


def parse_env_example(text: str) -> tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order.

    Raises:
        ValueError: On a malformed line, an unknown type annotation or a
            duplicate key.  Messages name the line number only.
    """
    specs: list[EnvVarSpec] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        stripped = _EXPORT.sub("", stripped, count=1)
        name, sep, raw_value = stripped.partition("=")
        name = name.strip()
        if not sep or not _KEY.fullmatch(name):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if name in seen:
            raise ValueError(f"line {line_no}: duplicate key {name!r}")
        seen.add(name)
        value, comment = _split_value(raw_value, line_no)
        annotation = _TYPE_ANNOTATION.search(comment)
        var_type = annotation.group(1).lower() if annotation else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {name!r}")
        specs.append(
            EnvVarSpec(
                name=name,
                type=var_type,
                required=not _OPTIONAL.search(comment),
                example=value,
                line=line_no,
            )
        )
    return tuple(specs)


def load_env_example(path: str | Path) -> tuple[EnvVarSpec, ...]:
    """Read and parse a ``.env.example`` file as UTF-8."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INT.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOLS
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme) and bool(parts.netloc)
    if var_type == "secret":
        return bool(value)
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    specs: Sequence[EnvVarSpec],
    candidate: Mapping[str, str],
    *,
    ignore_extra: Iterable[str] = (),
) -> EnvContractReport:
    """Validate ``candidate`` against ``specs``.

    Args:
        specs: Documented keys, usually from :func:`parse_env_example`.
        candidate: The runtime mapping to check, such as ``os.environ``.
        ignore_extra: Undocumented keys that are not reported as ``extra``
            (for example ``PATH`` or ``HOME`` when checking ``os.environ``).

    Returns:
        A report whose findings are sorted by kind (:data:`KINDS` order) and
        key, with every sensitive value replaced by :data:`MASK`.
    """
    documented = {spec.name: spec for spec in specs}
    ignored = set(ignore_extra)
    findings: list[EnvContractFinding] = []
    for name, spec in documented.items():
        if name not in candidate:
            if spec.required:
                findings.append(
                    EnvContractFinding(MISSING, name, f"{name}: required key is missing", spec.type)
                )
            continue
        value = str(candidate[name])
        if not _matches_type(value, spec.type):
            shown = _display(value, spec.sensitive)
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH,
                    name,
                    f"{name}: expected {spec.type}, got {shown}",
                    spec.type,
                    shown,
                )
            )
    for name in candidate:
        if name not in documented and name not in ignored:
            findings.append(
                EnvContractFinding(EXTRA, name, f"{name}: key is not documented in .env.example")
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return EnvContractReport(tuple(findings))
