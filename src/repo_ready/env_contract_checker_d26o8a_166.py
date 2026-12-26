"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract and :func:`check_env` validates a candidate mapping against it,
returning a sorted list of :class:`Diagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=VALUE``, optionally prefixed with ``export``.
- ``VALUE`` may be single- or double-quoted; ``#`` inside quotes is literal and
  double quotes support ``\\"`` and ``\\\\`` escapes.
- An unquoted value ends at the first ``#`` preceded by whitespace.
- An inline comment may carry ``type: int``, ``type: bool``, ``type: url`` or
  ``type: secret`` and the word ``optional``.  Keys are required unless marked
  ``optional``.

Malformed lines and unknown types raise :class:`ValueError` naming the line
number; the line content is never echoed, so example values cannot leak.

Diagnostics
-----------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate mapping holds a key the contract does not document;
- ``type_mismatch``: a value does not match its annotated type.

Values of ``secret``-typed keys and of keys whose name looks sensitive (for
example ``DB_PASSWORD`` or ``API_KEY``) are replaced with :data:`MASK` in every
message.  Diagnostics never store raw values.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS = (MISSING, EXTRA, TYPE_MISMATCH)

TYPES = ("str", "int", "bool", "url", "secret")
MASK = "********"

_KEY = r"[A-Za-z_][A-Za-z0-9_]*"
_ENTRY_RE = re.compile(rf"^(?:export\s+)?(?P<key>{_KEY})\s*=\s*(?P<rest>.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*(?P<type>[A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|CREDENTIAL|PRIVATE|AUTH|COOKIE|SESSION|SALT|(?:^|_)KEY(?:$|_)|APIKEY",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """A contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return _SENSITIVE_RE.search(name) is not None


def parse_env_example(text: str) -> list[EnvVarSpec]:
    """Parse ``.env.example`` text into specs in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENTRY_RE.match(line)
        if match is None:
            raise ValueError(f"line {number}: expected KEY=VALUE")
        name = match.group("key")
        if name in specs:
            raise ValueError(f"line {number}: duplicate key {name}")
        value, comment = _split_value(match.group("rest"), number)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group("type").lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {number}: unknown type {value_type!r} for {name}")
        specs[name] = EnvVarSpec(
            name=name,
            default=value,
            type=value_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=number,
        )
    return list(specs.values())


def _split_value(rest: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into the value and its inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                chars.append(rest[index + 1])
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {number}: unterminated quoted value")
        tail = rest[index + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return "".join(chars), tail[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def check_env(specs: list[EnvVarSpec], env: Mapping[str, str]) -> list[Diagnostic]:
    """Validate ``env`` against ``specs``; results are sorted by kind then key."""
    documented = {spec.name: spec for spec in specs}
    diagnostics: list[Diagnostic] = []
    for name, spec in documented.items():
        if name not in env:
            if spec.required:
                diagnostics.append(Diagnostic(MISSING, name, "required key is not set"))
            continue
        problem = _type_problem(spec.type, env[name])
        if problem is not None:
            shown = MASK if spec.sensitive else repr(env[name])
            diagnostics.append(
                Diagnostic(TYPE_MISMATCH, name, f"value {shown} is not a valid {spec.type}: {problem}")
            )
    for name in env:
        if name not in documented:
            shown = MASK if is_sensitive_name(name) else repr(env[name])
            diagnostics.append(Diagnostic(EXTRA, name, f"undocumented key with value {shown}"))
    return sorted(diagnostics, key=lambda d: (KINDS.index(d.kind), d.key))


def check_env_example(text: str, env: Mapping[str, str]) -> list[Diagnostic]:
    """Parse ``.env.example`` text and validate ``env`` against it."""
    return check_env(parse_env_example(text), env)


def format_diagnostics(diagnostics: list[Diagnostic]) -> str:
    """Render diagnostics one per line, or ``"ok"`` when there are none."""
    if not diagnostics:
        return "ok"
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)


def _type_problem(value_type: str, value: str) -> str | None:
    """Return why ``value`` does not match ``value_type``, or ``None``."""
    if value_type == "int" and not _INT_RE.match(value.strip()):
        return "expected an integer"
    if value_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected one of " + ", ".join(sorted(_BOOL_VALUES))
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return "expected scheme://host"
        if not parts.scheme or not parts.netloc:
            return "expected scheme://host"
    if value_type == "secret" and not value:
        return "secret must not be empty"
    return None
