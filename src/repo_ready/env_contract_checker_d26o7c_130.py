"""Check a runtime environment against the contract in its ``.env.example``.

Pure standard library.  :func:`check_env_contract` parses the text of a
``.env.example`` file, compares it with a candidate mapping (for example
``os.environ`` or a parsed ``.env``) and returns an :class:`EnvContractReport`
of sorted :class:`EnvContractFinding` records.  Nothing is read from the
process environment or from disk.

The ``.env.example`` format
---------------------------
Blank lines and lines starting with ``#`` are skipped; every other line must
read ``KEY=VALUE``, optionally prefixed with ``export``:

- unquoted values are trimmed and end at a ``#`` preceded by whitespace, so
  ``COLOR=a#b`` keeps its ``#``;
- single-quoted values are literal; double-quoted values support the escapes
  ``\\n``, ``\\r``, ``\\t``, ``\\"``, ``\\$`` and ``\\\\``.  Quoted values must
  close on the same line;
- a trailing comment may annotate the key: ``PORT=8080 # type: int``.  The type
  is one of :data:`TYPES` (case-insensitive); keys without one accept any text;
- every key is required unless its trailing comment says ``optional``, as in
  ``PORT=8080 # type: int, optional`` or ``REGION=eu # optional``.

A malformed line, a duplicate key or an unusable annotation raises
:class:`EnvExampleError`, which names the line but never quotes it.

Findings
--------
- ``missing_key``: a required key is absent from the candidate, or empty;
- ``extra_key``: the candidate has a key that ``.env.example`` does not document;
- ``type_mismatch``: a non-empty value does not match the annotated type.

Names are case-sensitive.  Findings are sorted by kind in :data:`KINDS` order,
then by variable, so they never depend on mapping order.

Masking
-------
Values of keys annotated ``secret`` or with a sensitive name (see
:func:`is_sensitive_name`) are always shown as :data:`MASK`, which does not even
reveal their length.  Any other value is described by its length only, because a
credential can be pasted into the wrong variable.  Raw values therefore never
reach a finding, a rendered report, a ``repr`` or an exception message.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from fnmatch import fnmatchcase
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvExampleError",
    "EnvKey",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Types accepted in a ``# type:`` annotation.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Replacement shown for every sensitive value, whatever its length.
MASK = "***"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_NEWLINE_RE = re.compile(r"\r\n|\r|\n")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_QUOTED_RE = re.compile(r"""\s*(?:'([^']*)'|"((?:[^"\\]|\\.)*)")\s*(#.*)?""")
_COMMENT_START_RE = re.compile(r"\s#|^#(?=\s)")
_ESCAPE_RE = re.compile(r"\\(.)")
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "$": "$", "\\": "\\"}
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([^\s,#]*)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"[#,]\s*optional\s*(?=$|[#,])", re.IGNORECASE)

_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SEPARATOR_RE = re.compile(r"[^A-Z0-9]+")
#: Markers that make a name sensitive wherever they appear in it.
_SENSITIVE_PARTS = ("SECRET", "PASSWORD", "PASSWD", "PASSPHRASE", "PASSCODE", "TOKEN", "CREDENTIAL", "APIKEY")
#: Markers that only count as a whole word, so ``MONKEY`` or ``AUTHOR`` stay plain.
_SENSITIVE_WORDS = frozenset(
    {"AUTH", "CERT", "COOKIE", "CREDS", "DSN", "JWT", "KEY", "KEYS", "PASS", "PAT", "PIN", "PRIVATE", "PWD", "SALT"}
)


class EnvExampleError(ValueError):
    """A ``.env.example`` line that cannot be used; ``line`` is 1-based."""

    def __init__(self, line: int, reason: str) -> None:
        """Build the message from the line number and a value-free ``reason``."""
        super().__init__(f"line {line}: {reason}")
        self.line = line


@dataclass(frozen=True)
class EnvKey:
    """One documented key; ``type`` is one of :data:`TYPES` or ``None``.

    ``example`` is the parsed example value.  It is left out of ``repr``
    because templates sometimes contain real credentials.
    """

    name: str
    line: int
    type: str | None = None
    required: bool = True
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be fully masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation.

    ``line`` is the ``.env.example`` line of the key, ``0`` for an extra key.
    ``value`` is the masked display form, ``""`` for a missing key.
    """

    kind: str
    variable: str
    line: int
    value: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`check_env_contract`."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Whether the candidate satisfies the contract."""
        return not self.findings

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable form of the report."""
        return {"ok": self.ok, "findings": [asdict(finding) for finding in self.findings]}

    def render(self) -> str:
        """Return the report as text, one line per finding after a status line."""
        if self.ok:
            return "env contract: ok"
        lines = [f"env contract: {len(self.findings)} violation(s)"]
        lines.extend(f"  [{finding.kind}] {finding.message}" for finding in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` suggests a credential.

    Matching ignores case and understands ``snake_case``, ``kebab-case`` and
    ``camelCase`` names.
    """
    normalized = _SEPARATOR_RE.sub("_", _CAMEL_RE.sub("_", name).upper())
    if any(part in normalized for part in _SENSITIVE_PARTS):
        return True
    # The unsplit name is checked too, for oddly cased words such as "passWord".
    if any(part in name.upper() for part in _SENSITIVE_PARTS):
        return True
    return not _SENSITIVE_WORDS.isdisjoint(normalized.split("_"))


def mask_value(value: str, *, sensitive: bool) -> str:
    """Return a display form of ``value`` that never contains the value itself."""
    if sensitive:
        return MASK
    return f"<{len(value)} character{'' if len(value) == 1 else 's'}>"


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into the parsed value and trailing comment."""
    if raw.lstrip()[:1] in ("'", '"'):
        quoted = _QUOTED_RE.fullmatch(raw)
        if quoted is None:
            raise EnvExampleError(line, "quoted value is unterminated or followed by unexpected text")
        single, double, comment = quoted.groups()
        if single is not None:
            return single, comment or ""
        return _ESCAPE_RE.sub(lambda match: _ESCAPES.get(match[1], match[0]), double), comment or ""
    start = _COMMENT_START_RE.search(raw)
    if start is None:
        return raw.strip(), ""
    return raw[: start.start()].strip(), raw[start.start() :].strip()


def _annotated_type(comment: str, line: int) -> str | None:
    """Return the type annotated in ``comment``, or ``None`` without annotation."""
    annotations = _TYPE_RE.findall(comment)
    if not annotations:
        return None
    if len(annotations) > 1:
        raise EnvExampleError(line, "more than one type annotation")
    name = annotations[0].lower()
    if name not in TYPES:
        raise EnvExampleError(line, f"unknown type annotation, expected one of {', '.join(TYPES)}")
    return name


def parse_env_example(text: str) -> tuple[EnvKey, ...]:
    """Parse ``.env.example`` text into its keys, in file order.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: When a line is malformed, repeats a key or carries an
            unusable type annotation.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example must be a string, got {type(text).__name__}")
    keys: dict[str, EnvKey] = {}
    for number, content in enumerate(_NEWLINE_RE.split(text.removeprefix(_BOM)), start=1):
        stripped = content.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(number, "not a KEY=VALUE assignment")
        name = match[1]
        if name in keys:
            raise EnvExampleError(number, f"{name} is already defined on line {keys[name].line}")
        value, comment = _split_value(match[2], number)
        keys[name] = EnvKey(
            name=name,
            line=number,
            type=_annotated_type(comment, number),
            required=_OPTIONAL_RE.search(comment) is None,
            example=value,
        )
    return tuple(keys.values())


def _is_url(value: str) -> bool:
    """Return whether ``value`` is an absolute URL with a scheme and a host."""
    if any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        # Reading ``port`` validates it.
        return bool(parts.scheme and parts.hostname) and parts.port != 0
    except ValueError:
        return False


def _matches_type(value: str, expected: str | None) -> bool:
    """Return whether a non-empty ``value`` is valid for the annotated type."""
    if expected == "int":
        return _INT_RE.fullmatch(value) is not None
    if expected == "bool":
        return value.lower() in _BOOLEANS
    if expected == "url":
        return _is_url(value)
    return True


def _validated_candidate(candidate: Mapping[str, str]) -> dict[str, str]:
    """Copy ``candidate``, rejecting unusable entries without quoting them."""
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    result: dict[str, str] = {}
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"candidate names must be strings, got {type(name).__name__}")
        if not name or "=" in name:
            # A name such as "TOKEN=abc" embeds a value, so it is not echoed.
            raise ValueError("candidate names must be non-empty and must not contain '='")
        if not isinstance(value, str):
            raise TypeError(f"candidate value of {name!r} must be a string, got {type(value).__name__}")
        result[name] = value
    return result


def _validated_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    """Return the ``ignore`` patterns as a tuple of strings."""
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise TypeError(f"ignore must be an iterable of patterns, got {type(ignore).__name__}")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise TypeError(f"ignore patterns must be strings, got {type(pattern).__name__}")
    return patterns


def _check_key(key: EnvKey, value: str | None) -> EnvContractFinding | None:
    """Return the violation of one documented key, if any."""
    if not value:
        if not key.required:
            return None
        state = "not set" if value is None else "empty"
        return EnvContractFinding(
            MISSING_KEY, key.name, key.line, "", f"{key.name!r} is required (line {key.line}) but {state}"
        )
    if _matches_type(value, key.type):
        return None
    shown = mask_value(value, sensitive=key.sensitive)
    message = f"{key.name!r} must be of type {key.type} (line {key.line}), got {shown}"
    return EnvContractFinding(TYPE_MISMATCH, key.name, key.line, shown, message)


def check_env_contract(
    example_text: str, candidate: Mapping[str, str], *, ignore: Iterable[str] = ()
) -> EnvContractReport:
    """Check ``candidate`` against the contract in ``example_text``.

    Args:
        example_text: The content of a ``.env.example`` file.
        candidate: Variable names mapped to their raw string values.
        ignore: Case-sensitive glob patterns of undocumented names to accept,
            such as ``("PATH", "LC_*")`` when checking a full process
            environment.  Documented keys are always checked.

    Returns:
        A deterministic report whose diagnostics never contain a raw value.

    Raises:
        TypeError: When an argument, or a name, value or pattern has the wrong type.
        ValueError: When a candidate name is empty or contains ``=``.
        EnvExampleError: When ``example_text`` is malformed.
    """
    keys = parse_env_example(example_text)
    values = _validated_candidate(candidate)
    patterns = _validated_patterns(ignore)
    findings = [finding for key in keys if (finding := _check_key(key, values.get(key.name))) is not None]
    for name in values.keys() - {key.name for key in keys}:
        if any(fnmatchcase(name, pattern) for pattern in patterns):
            continue
        shown = mask_value(values[name], sensitive=is_sensitive_name(name))
        message = f"{name!r} is not documented in .env.example, got {shown}"
        findings.append(EnvContractFinding(EXTRA_KEY, name, 0, shown, message))
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.variable))
    return EnvContractReport(tuple(findings))
