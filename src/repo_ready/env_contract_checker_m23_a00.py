"""Check a runtime environment mapping against a ``.env.example`` contract.

Every key in the template is required; keys only found in the candidate mapping
are reported as undocumented.  A key may carry an inline type annotation::

    PORT=8080            # type: int
    DEBUG="false"        # type: bool
    SERVICE_URL=         # type: url
    SIGNING_SEED=''      # type: secret

``int`` is an optionally signed decimal, ``bool`` is one of
``true/false/1/0/yes/no/on/off`` (any case), ``url`` needs a scheme and a host,
and ``secret`` must be non-empty.  Keys without an annotation accept any value.

Pure standard library.  Nothing is read from disk or from the process
environment: callers pass the template text and the mapping to check (for
example ``os.environ``).  Diagnostics are sorted and never contain the raw value
of a secret-annotated or sensitive-named key, including when that value also
appears under another key.  Template lines are referred to by number only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

MASK = "********"
INVALID_NAME = "<invalid-name>"
TYPES = ("int", "bool", "url", "secret")

_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)", re.DOTALL)
_SENSITIVE_RE = re.compile(
    r"SECRET|TOKEN|PASSW|PASSPHRASE|PWD|KEY|CREDENTIAL|PRIVATE|AUTH|DSN|COOKIE|"
    r"SESSION|SALT|CERT|SIGNATURE|WEBHOOK|DATABASE_URL|CONNECTION|CONN_STR",
    re.IGNORECASE,
)
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}
_MAX_SHOWN = 80


@dataclass(frozen=True)
class EnvEntry:
    """One documented key.  The example value is kept out of ``repr``."""

    name: str
    line: int
    type: str | None = None
    value: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Return ``True`` when the value of this key must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True, order=True)
class Diagnostic:
    """A single finding.

    ``kind`` is ``missing``, ``extra``, ``type_mismatch`` or ``template``.
    ``key`` is empty for template lines that declare no key, and ``line`` is the
    template line number (``0`` for undocumented keys).
    """

    key: str
    kind: str
    line: int
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted result of :func:`check_env_contract`."""

    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there is nothing to report."""
        return not self.diagnostics

    def keys(self, kind: str) -> tuple[str, ...]:
        """Return the keys of the diagnostics of the given ``kind``."""
        return tuple(d.key for d in self.diagnostics if d.kind == kind)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable form of the report."""
        return {
            "ok": self.ok,
            "diagnostics": [
                {"key": d.key, "kind": d.kind, "line": d.line, "message": d.message}
                for d in self.diagnostics
            ],
        }

    def render(self) -> str:
        """Return the report as text, one diagnostic per line."""
        if self.ok:
            return "env contract: OK"
        lines = [f"env contract: {len(self.diagnostics)} problem(s)"]
        for d in self.diagnostics:
            subject = d.key or f"line {d.line}"
            lines.append(f"  [{d.kind}] {subject}: {d.message}")
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when a key name suggests that its value is secret."""
    return _SENSITIVE_RE.search(name) is not None


def parse_env_example(text: str) -> tuple[dict[str, EnvEntry], tuple[Diagnostic, ...]]:
    """Parse ``.env.example`` text into entries and template diagnostics.

    Quoted values may span lines; double quotes honor backslash escapes.  An
    unquoted value ends at a ``#`` preceded by whitespace.  For a repeated key
    the last declaration wins, but a ``secret`` annotation is never dropped.
    """
    entries: dict[str, EnvEntry] = {}
    problems: list[Diagnostic] = []
    lines = text.removeprefix("\ufeff").replace("\r\n", "\n").split("\n")
    index = 0
    while index < len(lines):
        raw, number = lines[index], index + 1
        index += 1
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        match = _LINE_RE.fullmatch(raw)
        if match is None:
            problems.append(Diagnostic("", "template", number, "line is not KEY=value"))
            continue
        name, rest = match.group(1), match.group(2).lstrip()

        if rest.startswith(("'", '"')):
            quote = rest[0]
            body = rest[1:]
            end = _closing_quote(body, quote)
            while end < 0 and index < len(lines):
                body += "\n" + lines[index]
                index += 1
                end = _closing_quote(body, quote)
            if end < 0:
                value, comment = body, ""
                problems.append(Diagnostic(name, "template", number, "unterminated quote"))
            else:
                value, tail = body[:end], body[end + 1 :].strip()
                comment = tail if tail.startswith("#") else ""
                if tail and not comment:
                    problems.append(
                        Diagnostic(name, "template", number, "text after closing quote")
                    )
            if quote == '"':
                value = re.sub(
                    r"\\(.)", lambda m: _ESCAPES.get(m.group(1), m.group(0)), value
                )
        else:
            found = re.search(r"(?:^|\s)#", match.group(2)) if rest else None
            if rest.startswith("#"):
                value, comment = "", rest
            elif found:
                value = match.group(2)[: found.start()].strip()
                comment = match.group(2)[found.start() :].strip()
            else:
                value, comment = rest.rstrip(), ""

        kind = _annotation(comment)
        if kind is not None and kind not in TYPES:
            problems.append(
                Diagnostic(name, "template", number, "unknown type annotation")
            )
            kind = None
        previous = entries.get(name)
        if previous is not None:
            problems.append(Diagnostic(name, "template", number, "duplicate key"))
            if previous.type == "secret":
                kind = "secret"
        entries[name] = EnvEntry(name, number, kind, value)
    return entries, tuple(sorted(problems))


def check_env_contract(example_text: str, env: Mapping[str, str]) -> EnvContractReport:
    """Validate ``env`` against the contract in ``example_text``.

    Raises :class:`TypeError` if a name or value in ``env`` is not a string.
    """
    if any(not isinstance(k, str) or not isinstance(v, str) for k, v in env.items()):
        raise TypeError("environment names and values must be strings")

    entries, problems = parse_env_example(example_text)
    secrets = {e.value for e in entries.values() if e.sensitive}
    secrets |= {
        value
        for name, value in env.items()
        if is_sensitive_name(name) or (name in entries and entries[name].sensitive)
    }
    secrets.discard("")

    found = list(problems)
    for name, entry in entries.items():
        if name not in env:
            found.append(
                Diagnostic(name, "missing", entry.line, "required key is not set")
            )
        elif entry.type is not None and not _matches(env[name], entry.type):
            shown = _display(env[name], entry.sensitive, secrets)
            expected = "a non-empty secret" if entry.type == "secret" else entry.type
            found.append(
                Diagnostic(
                    name,
                    "type_mismatch",
                    entry.line,
                    f"expected {expected}, got {shown}",
                )
            )
    for name in env:
        if name not in entries:
            safe = _NAME_RE.fullmatch(name) and not any(
                len(secret) >= 4 and secret in name for secret in secrets
            )
            found.append(
                Diagnostic(
                    name if safe else INVALID_NAME,
                    "extra",
                    0,
                    "key is not documented in .env.example",
                )
            )
    return EnvContractReport(tuple(sorted(found)))


def _closing_quote(body: str, quote: str) -> int:
    """Return the index of the unescaped closing ``quote`` in ``body``, or -1."""
    if quote == "'":
        return body.find(quote)
    match = re.match(r'(?:[^"\\]|\\.)*"', body, re.DOTALL)
    return match.end() - 1 if match else -1


def _annotation(comment: str) -> str | None:
    """Return the lowercased type word of a ``# type: ...`` comment, if any."""
    for part in comment.split("#"):
        match = re.match(r"\s*type\s*:\s*(\S*)", part, re.IGNORECASE)
        if match:
            return match.group(1).lower()
    return None


def _matches(value: str, kind: str) -> bool:
    if kind == "int":
        return re.fullmatch(r"[+-]?[0-9]+", value) is not None
    if kind == "bool":
        return value.lower() in _BOOLS
    if kind == "secret":
        return bool(value.strip())
    if any(ch.isspace() for ch in value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # raises ValueError for a malformed port
    except ValueError:
        return False
    return bool(parts.scheme and parts.hostname)


def _display(value: str, sensitive: bool, secrets: set[str]) -> str:
    """Return ``value`` as it may appear in a diagnostic."""
    if not value:
        return "an empty value"
    # "@", "?" and "=" can carry URL credentials, tokens or connection passwords.
    if (
        sensitive
        or any(ch in value for ch in "@?=")
        or any(s in value or (len(value) >= 4 and value in s) for s in secrets)
    ):
        return MASK
    # Truncate only after masking checks, which need the whole value.
    return repr(value if len(value) <= _MAX_SHOWN else value[:_MAX_SHOWN] + "...")
