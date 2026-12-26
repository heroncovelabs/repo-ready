"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning a :class:`CheckResult` whose
diagnostics are sorted by key and then by code.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=VALUE`` with an optional ``export`` prefix.  Keys must match
  ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` are unescaped).
  An unquoted value ends at the first ``#`` preceded by whitespace.
- An inline comment may carry a type annotation ``# type: int|bool|url|secret``
  and the word ``optional``; entries are required unless marked optional.

Malformed lines, unknown types and unterminated quotes raise
:class:`ValueError` naming the line number.

Diagnostics
-----------
- ``missing_key``: a required key is absent from the candidate;
- ``extra_key``: the candidate holds a key the contract does not document
  (disable with ``report_extra=False`` when checking a full process
  environment);
- ``type_mismatch``: a value does not match the annotated type.

Values of ``secret``-annotated keys and of keys whose name looks sensitive
(``PASSWORD``, ``TOKEN``, ``API_KEY``...) are replaced by :data:`MASK` in every
message, so raw secrets never reach the output.  Extra keys are reported by
name only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "CheckResult",
    "Diagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
    "parse_env_example_file",
]

MASK = "****"
SUPPORTED_TYPES = frozenset({"int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = frozenset(
    {
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "TOKEN",
    }
)
_SENSITIVE_COMPOUNDS = ("APIKEY", "PASSWORD", "SECRET", "TOKEN")
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_CODE_ORDER = {"missing_key": 0, "extra_key": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    example: str = ""
    type: Optional[str] = None
    required: bool = True
    line: int = 0

    @property
    def secret(self) -> bool:
        """Whether values of this variable must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """A single contract violation; ``message`` is already masked."""

    code: str
    key: str
    message: str


@dataclass(frozen=True)
class CheckResult:
    """Sorted diagnostics produced by :func:`check_env_contract`."""

    diagnostics: Tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        """Render one ``code: message`` line per diagnostic."""
        return "\n".join(f"{d.code}: {d.message}" for d in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when a variable name suggests it holds a secret."""
    upper = name.upper()
    if any(part in _SENSITIVE_PARTS for part in upper.split("_")):
        return True
    return any(compound in upper for compound in _SENSITIVE_COMPOUNDS)


def parse_env_example(text: str) -> Tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order.

    A key declared twice keeps its last declaration, at the position of the
    first one.
    """
    specs: Dict[str, EnvVarSpec] = {}
    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            # The raw line is not echoed: it may contain a secret value.
            raise ValueError(f"line {number}: expected KEY=VALUE")
        value, comment = _split_value(rest.lstrip(), number)
        specs[key] = EnvVarSpec(
            name=key,
            example=value,
            type=_parse_type(comment, number),
            required=not _OPTIONAL_RE.search(comment),
            line=number,
        )
    return tuple(specs.values())


def parse_env_example_file(path: Union[str, Path]) -> Tuple[EnvVarSpec, ...]:
    """Read and parse a ``.env.example`` file as UTF-8."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def check_env_contract(
    contract: Union[str, Sequence[EnvVarSpec]],
    candidate: Mapping[str, str],
    *,
    report_extra: bool = True,
) -> CheckResult:
    """Validate ``candidate`` against a contract.

    ``contract`` is ``.env.example`` text or specs from
    :func:`parse_env_example`.  Candidate values must be strings.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    documented = {spec.name: spec for spec in specs}
    diagnostics = []

    for name, spec in documented.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing_key", name, f"{name}: required key is missing")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be a string")
        if spec.type is not None and not _matches_type(value, spec.type):
            shown = MASK if spec.secret else repr(value)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown}",
                )
            )

    if report_extra:
        for name in candidate:
            if name not in documented:
                diagnostics.append(
                    Diagnostic(
                        "extra_key",
                        name,
                        f"{name}: key is not documented in .env.example",
                    )
                )

    diagnostics.sort(key=lambda d: (d.key, _CODE_ORDER[d.code]))
    return CheckResult(tuple(diagnostics))


def _split_value(rest: str, number: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline comment)``."""
    if rest[:1] in ("'", '"'):
        value, end = _read_quoted(rest, number)
        trailing = rest[end:].strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return value, trailing[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def _read_quoted(rest: str, number: int) -> Tuple[str, int]:
    """Return the unquoted value and the index just past the closing quote."""
    quote = rest[0]
    chars = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == quote:
            return "".join(chars), index + 1
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            escaped = rest[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(escaped, "\\" + escaped))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {number}: unterminated quoted value")


def _parse_type(comment: str, number: int) -> Optional[str]:
    match = _TYPE_RE.search(comment)
    if match is None:
        return None
    type_name = match.group(1).lower()
    if type_name not in SUPPORTED_TYPES:
        raise ValueError(
            f"line {number}: unknown type {type_name!r}; "
            f"expected one of {', '.join(sorted(SUPPORTED_TYPES))}"
        )
    return type_name


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        return _is_url(value)
    return True  # "secret" accepts any string; it only controls masking.


def _is_url(value: str) -> bool:
    if not value or any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(_SCHEME_RE.fullmatch(parts.scheme)) and bool(parts.netloc)
