"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same, sorted diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=value``, optionally prefixed with ``export``.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- Values may be unquoted, ``"double quoted"`` (``\\"`` and ``\\\\`` escapes) or
  ``'single quoted'`` (literal).  For unquoted values an inline comment starts
  at a ``#`` preceded by whitespace (or at the start of the value).
- The inline comment may carry an annotation: ``# type: int`` where the type is
  one of ``str`` (the default), ``int``, ``bool``, ``url`` or ``secret``, and/or
  the word ``optional`` marking the key as not required, e.g.
  ``PORT=8080  # type: int, optional``.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the offending line number.

Diagnostics
-----------
:func:`check_env_contract` reports ``missing_key`` (a required key absent from
the candidate), ``extra_key`` (a candidate key the contract does not document)
and ``type_mismatch`` (a value that does not satisfy the annotated type).

Values of ``secret``-annotated keys and of keys whose name looks sensitive
(``PASSWORD``, ``TOKEN``, ``SECRET``, ``API_KEY``...) are replaced by
:data:`MASK` in every diagnostic, so raw values never reach the output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse

MASK = "****"

SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"(PASSWORD|PASSWD|PASSPHRASE|SECRET|TOKEN|CREDENTIAL|PRIVATE_?KEY"
    r"|API_?KEY|ACCESS_?KEY|AUTH|COOKIE|SESSION|DSN|SALT)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvSpec:
    """One documented key of a ``.env.example`` file."""

    key: str
    type: str = "str"
    required: bool = True
    line: int = 0
    # The example value may itself be a real secret pasted by mistake.
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class Diagnostic:
    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


@dataclass(frozen=True)
class CheckResult:
    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format_report(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(str(diagnostic) for diagnostic in self.diagnostics)


def is_sensitive_name(key: str) -> bool:
    return bool(_SENSITIVE_RE.search(key))


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvSpec] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=value, got {raw_line!r}")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(rest.strip(), line_no)
        type_name, required = _parse_annotation(comment, line_no)
        specs[key] = EnvSpec(key=key, type=type_name, required=required, line=line_no, default=value)
    return specs


def load_env_example(path: str | Path) -> dict[str, EnvSpec]:
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def check_env_contract(specs: Mapping[str, EnvSpec], candidate: Mapping[str, str]) -> CheckResult:
    """Validate ``candidate`` (e.g. ``os.environ``) against parsed ``specs``."""
    diagnostics: list[Diagnostic] = []
    for key, spec in specs.items():
        if key not in candidate:
            if spec.required:
                diagnostics.append(Diagnostic("missing_key", key, "required key is not set"))
            continue
        value = candidate[key]
        if not _matches_type(value, spec.type):
            shown = MASK if spec.sensitive else repr(value)
            diagnostics.append(Diagnostic("type_mismatch", key, f"expected {spec.type}, got {shown}"))
    for key in candidate:
        if key not in specs:
            diagnostics.append(Diagnostic("extra_key", key, "key is not documented in .env.example"))
    diagnostics.sort(key=lambda diagnostic: (diagnostic.key, diagnostic.code))
    return CheckResult(tuple(diagnostics))


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, inline_comment)`` for the text after ``=``."""
    if rest[:1] in ("'", '"'):
        value, tail = _read_quoted(rest, line_no)
        tail = tail.strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, tail[1:]
    match = re.search(r"(^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _read_quoted(rest: str, line_no: int) -> tuple[str, str]:
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == quote:
            return "".join(chars), rest[index + 1 :]
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            index += 1
            char = rest[index]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated quoted value")


def _parse_annotation(comment: str, line_no: int) -> tuple[str, bool]:
    match = _TYPE_RE.search(comment)
    type_name = match.group(1).lower() if match else "str"
    if type_name not in SUPPORTED_TYPES:
        raise ValueError(f"line {line_no}: unknown type {type_name!r}")
    return type_name, not _OPTIONAL_RE.search(comment)


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        parsed = urlparse(value.strip())
        return bool(parsed.scheme and parsed.netloc)
    if type_name == "secret":
        return bool(value)
    return True
