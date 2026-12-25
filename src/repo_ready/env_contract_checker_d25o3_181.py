"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`;
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it and returns a :class:`ContractReport` whose
diagnostics are sorted by key and code.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=value``, optionally prefixed with ``export``.  Keys
  match ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be single- or double-quoted.  Double-quoted values support the
  escapes ``\\"``, ``\\\\``, ``\\n`` and ``\\t``; single-quoted values are taken
  literally.  Unquoted values end at the first ``#`` preceded by whitespace, so
  ``URL=http://host/#frag`` keeps its fragment.
- An inline comment may annotate the key: ``type: int``, ``type: bool``,
  ``type: url``, ``type: secret`` or ``type: str`` (the default), and the word
  ``optional`` marks a key that may be absent.  Example::

      PORT=8080        # type: int
      DEBUG=false      # type: bool, optional
      API_TOKEN=       # type: secret

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number; the offending value is never included.

Validation
----------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate mapping holds a key the contract does not document
  (skipped with ``allow_extra=True``, useful for a full ``os.environ``);
- ``type``: a value does not match its declared type.

Masking
-------
A value is sensitive when its key is annotated ``type: secret`` or its name
contains a sensitive word (``SECRET``, ``PASSWORD``, ``TOKEN``, ``API_KEY``,
...).  Sensitive values are replaced by :data:`MASK` everywhere in diagnostic
output; ``missing`` and ``extra`` diagnostics never include values at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

MASK = "****"
TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"^(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*(?P<type>[A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSW(?:OR)?D|PWD|TOKEN|CREDENTIAL|PRIVATE_?KEY|API_?KEY|ACCESS_?KEY|AUTH",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"[+-]?\d+")
_URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str = ""
    type: str = "str"
    required: bool = True

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` is already masked."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


@dataclass(frozen=True)
class ContractReport:
    diagnostics: Tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        """Render the report as text, one diagnostic per line."""
        if self.ok:
            return "env contract OK"
        return "\n".join(str(diagnostic) for diagnostic in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a secret."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(spec: EnvVarSpec, value: str) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when sensitive."""
    return MASK if spec.sensitive else repr(value)


def _split_value(rest: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into its value and inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if char == quote:
                break
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                index += 1
                char = _ESCAPES.get(rest[index], "\\" + rest[index])
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        tail = rest[index + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), tail[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if match is None or not _KEY_RE.fullmatch(match.group("key")):
            raise ValueError(f"line {lineno}: expected KEY=value")
        key = match.group("key")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        default, comment = _split_value(match.group("rest"), lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group("type").lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            default=default,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
        )
    return specs


def _matches_type(var_type: str, value: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        return bool(_URL_RE.fullmatch(value.strip()))
    return True


def check_env_contract(
    contract: Mapping[str, EnvVarSpec] | str,
    env: Mapping[str, str],
    *,
    allow_extra: bool = False,
) -> ContractReport:
    """Validate ``env`` against ``contract`` (specs or ``.env.example`` text)."""
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    diagnostics = []
    for key, spec in specs.items():
        if key not in env:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", key, "required key is not set")
                )
            continue
        value = env[key]
        if not isinstance(value, str):
            raise TypeError(f"value for {key} must be a string")
        if not _matches_type(spec.type, value):
            diagnostics.append(
                Diagnostic(
                    "type",
                    key,
                    f"expected {spec.type}, got {mask_value(spec, value)}",
                )
            )
    if not allow_extra:
        for key in env:
            if key not in specs:
                diagnostics.append(
                    Diagnostic("extra", key, "key is not documented in .env.example")
                )
    diagnostics.sort(key=lambda diagnostic: (diagnostic.key, diagnostic.code))
    return ContractReport(tuple(diagnostics))
