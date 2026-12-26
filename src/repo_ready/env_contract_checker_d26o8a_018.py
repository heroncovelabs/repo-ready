"""Check a runtime environment against the contract in its ``.env.example``.

Pure standard library.  :func:`parse_env_example` turns template text into
:class:`EnvKeySpec` records and :func:`check_env_contract` compares a candidate
mapping (for example a filtered ``dict(os.environ)``) with them, returning an
:class:`EnvContractReport`.  Nothing is read from the process environment.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``:

- single-quoted values are literal; double-quoted values understand the escapes
  ``\\n``, ``\\r``, ``\\t``, ``\\"``, ``\\\\`` and ``\\$``;
- an unquoted value ends at a ``#`` that starts the value or follows whitespace,
  so ``a#b`` is a value while ``COLOR=#fff`` must be quoted.

An inline comment may carry annotations, separated by ``,`` or ``#``:

- ``# type: int|bool|url|secret`` declares the type.  Text after the type name
  is free prose.  A key without an annotation is a plain string (``str``);
- ``# optional`` (or ``# type: int, optional``) allows the key to be absent or
  empty.  Every other key is required.

Malformed lines, duplicate keys and unknown or repeated type annotations raise
:class:`EnvExampleError`, which names the line but never quotes it.

Findings
--------
Findings are sorted by kind in :data:`KINDS` order, then by key, so the report
does not depend on the order of the template or the mapping.  Required
``int``, ``bool``, ``url`` and ``secret`` keys must not be empty; a plain string
may be.

Masking
-------
Only type mismatches show a value, and it is replaced by the fixed-length
:data:`MASK` when the key is annotated ``secret``, when its name looks sensitive
(:func:`is_sensitive_name`), when the value is a URL with embedded credentials,
or when it contains the value of any sensitive key in the same mapping.  Values
of undocumented keys are never shown.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvExampleError",
    "EnvKeySpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Types accepted in a ``# type:`` annotation.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")
_PLAIN_TYPE = "str"

#: Replacement for a hidden value; its length says nothing about the value.
MASK = "***"

MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
#: Finding kinds, in report order.
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_NEWLINE_RE = re.compile(r"\r\n|\r|\n")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_QUOTED_RE = re.compile(r"""(?:'([^']*)'|"((?:[^"\\]|\\.)*)")\s*(#.*)?""")
_COMMENT_START_RE = re.compile(r"(?:^|\s)#")
_GLUED_ANNOTATION_RE = re.compile(r"#\s*type\s*:", re.IGNORECASE)
_TYPE_RE = re.compile(r"type\s*:\s*(\S*)", re.IGNORECASE)
_ESCAPE_RE = re.compile(r"\\(.)")
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\", "$": "$"}

_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_HOSTLESS_SCHEMES = frozenset({"file", "sqlite"})
_URL_CREDENTIALS_RE = re.compile(r"//.*@", re.DOTALL)

_NAME_WORD_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
_SENSITIVE_WORDS = frozenset(
    {"auth", "bearer", "cookie", "dsn", "jwt", "key", "keys", "otp", "pat", "pin", "pw", "salt", "signature"}
)
_SENSITIVE_FRAGMENTS = ("secret", "password", "passwd", "passphrase", "token", "credential", "connectionstring")
_SENSITIVE_SUFFIXES = ("pass", "pwd", "key")


class EnvExampleError(ValueError):
    """A ``.env.example`` line that cannot be parsed; ``line`` is 1-based."""

    def __init__(self, line: int, reason: str) -> None:
        """Record the offending ``line`` and a ``reason`` free of file content."""
        super().__init__(f"line {line}: {reason}")
        self.line = line


@dataclass(frozen=True)
class EnvKeySpec:
    """One documented key.

    ``type`` is one of :data:`TYPES` or ``"str"``.  ``example`` is the unquoted
    template value; it is left out of ``repr()`` because it may be a secret.
    """

    key: str
    type: str
    required: bool
    line: int
    example: str = field(repr=False)

    @property
    def sensitive(self) -> bool:
        """Return ``True`` when values of this key must be masked."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation.

    ``kind`` is one of :data:`KINDS`, ``line`` the 1-based template line that
    documents ``key`` (``0`` for an undocumented key).  ``message`` is masked.
    """

    kind: str
    key: str
    line: int
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted, masked findings of :func:`check_env_contract`."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the environment satisfies the contract."""
        return not self.findings

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable form of the report."""
        return {"ok": self.ok, "findings": [asdict(finding) for finding in self.findings]}

    def render(self) -> str:
        """Return the report as text, one line per finding after a status line."""
        lines = [f"env contract: {'PASS' if self.ok else 'FAIL'} ({len(self.findings)} findings)"]
        lines.extend(f"[{finding.kind}] {finding.message}" for finding in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` suggests a credential.

    Case, separators, digits and camelCase are handled (``DB_PASSWORD``,
    ``apiKey``, ``PGPASS2``).  The match is deliberately broad: masking a
    harmless value is cheaper than leaking a secret one.
    """
    words = [word.lower() for word in _NAME_WORD_RE.findall(name)]
    joined = "".join(words)
    return (
        not _SENSITIVE_WORDS.isdisjoint(words)
        or any(fragment in joined for fragment in _SENSITIVE_FRAGMENTS)
        or any(word.endswith(_SENSITIVE_SUFFIXES) for word in words)
    )


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into its unquoted value and inline comment."""
    if raw.startswith(("'", '"')):
        match = _QUOTED_RE.fullmatch(raw)
        if match is None:
            raise EnvExampleError(line, "unterminated quote or text after the closing quote")
        literal, escaped, comment = match.groups()
        if literal is None:
            literal = _ESCAPE_RE.sub(lambda found: _ESCAPES.get(found[1], found[0]), escaped)
        return literal, comment or ""
    start = _COMMENT_START_RE.search(raw)
    value = raw[: start.start()] if start else raw
    if _GLUED_ANNOTATION_RE.search(value):
        # Read as part of the value, a glued "# type: secret" would go unmasked.
        raise EnvExampleError(line, "type annotation must be separated from the value by whitespace")
    return value.strip(), raw[start.start() :] if start else ""


def _parse_annotations(comment: str, line: int) -> tuple[str, bool]:
    """Return the ``(type, required)`` pair declared by an inline comment."""
    declared: list[str] = []
    required = True
    for part in re.split(r"[#,]", comment):
        note = part.strip()
        if note.lower() == "optional":
            required = False
        match = _TYPE_RE.match(note)
        if match:
            declared.append(match[1].lower())
    if len(declared) > 1:
        raise EnvExampleError(line, "more than one type annotation")
    if not declared:
        return _PLAIN_TYPE, required
    if declared[0] not in TYPES:
        raise EnvExampleError(line, f"unknown type annotation, expected one of {', '.join(TYPES)}")
    return declared[0], required


def parse_env_example(text: str) -> tuple[EnvKeySpec, ...]:
    """Parse ``.env.example`` text into key specifications, in file order.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: When a line is malformed, repeats a key, or has an
            invalid type annotation.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvKeySpec] = {}
    for number, raw_line in enumerate(_NEWLINE_RE.split(text.removeprefix(_BOM)), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(number, "not a KEY=VALUE assignment")
        key = match[1]
        if key in specs:
            raise EnvExampleError(number, f"duplicate key {key!r}, first defined on line {specs[key].line}")
        example, comment = _split_value(match[2], number)
        type_name, required = _parse_annotations(comment, number)
        specs[key] = EnvKeySpec(key, type_name, required, number, example)
    return tuple(specs.values())


def _is_url(value: str) -> bool:
    """Return ``True`` for an absolute URL with a host (or a file/sqlite path)."""
    if "://" not in value or any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        if "," not in parts.netloc:  # "h1:1,h2:2" host lists have no single port
            parts.port  # noqa: B018 - raises ValueError for an invalid port
    except ValueError:
        return False
    if parts.hostname:
        return bool(parts.scheme)
    return parts.scheme.split("+")[0] in _HOSTLESS_SCHEMES and len(parts.path) > 1


def _matches_type(value: str, type_name: str) -> bool:
    """Return ``True`` when ``value`` is valid for ``type_name``."""
    if type_name == "int":
        return _INT_RE.fullmatch(value) is not None
    if type_name == "bool":
        return value.lower() in _BOOLEANS
    if type_name == "url":
        return _is_url(value)
    if type_name == "secret":
        return bool(value.strip())
    return True


def _display(spec: EnvKeySpec, value: str, secrets: Iterable[str]) -> str:
    """Return ``value`` quoted for a message, or :data:`MASK` if it may leak."""
    if spec.sensitive or _URL_CREDENTIALS_RE.search(value) or any(secret in value for secret in secrets):
        return MASK
    return repr(value)


def _validate_environment(environment: Mapping[str, str]) -> None:
    """Raise :class:`TypeError` unless ``environment`` maps strings to strings."""
    if not isinstance(environment, Mapping):
        raise TypeError(f"environment must be a mapping, got {type(environment).__name__}")
    for key, value in environment.items():
        if not isinstance(key, str):
            raise TypeError(f"environment keys must be strings, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"environment value of {key!r} must be a string, got {type(value).__name__}")


def check_env_contract(example_text: str, environment: Mapping[str, str]) -> EnvContractReport:
    """Check ``environment`` against the contract documented in ``example_text``.

    Raises:
        TypeError: When ``example_text`` is not a string or ``environment`` is
            not a mapping of strings to strings.
        EnvExampleError: When the template cannot be parsed.
    """
    specs = {spec.key: spec for spec in parse_env_example(example_text)}
    _validate_environment(environment)
    secrets = [
        value.strip()
        for key, value in environment.items()
        if value.strip() and (specs[key].sensitive if key in specs else is_sensitive_name(key))
    ]
    findings = [
        EnvContractFinding(EXTRA_KEY, key, 0, f"{key!r} is set but not documented in .env.example")
        for key in environment
        if key not in specs
    ]
    for key, spec in specs.items():
        value = environment.get(key)
        if value is None:
            if spec.required:
                message = f"{key!r} is required (line {spec.line}) but not set"
                findings.append(EnvContractFinding(MISSING_KEY, key, spec.line, message))
        elif (value or spec.required) and not _matches_type(value, spec.type):
            expected = "a non-empty secret" if spec.type == "secret" else spec.type
            shown = _display(spec, value, secrets)
            message = f"{key!r} (line {spec.line}) expected {expected}, got {shown}"
            findings.append(EnvContractFinding(TYPE_MISMATCH, key, spec.line, message))
    findings.sort(key=lambda finding: (KINDS.index(finding.kind), finding.key))
    return EnvContractReport(tuple(findings))
