"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and fully deterministic.

- :func:`parse_env_example` reads ``.env.example`` text into
  :class:`EnvExampleEntry` records.
- :func:`validate_env_candidate` compares a candidate mapping (for example
  ``os.environ``) with those entries and reports missing required keys, extra
  undocumented keys and type mismatches.
- :func:`render_report` turns a :class:`ContractCheckReport` into text.

Template syntax
---------------
Blank lines and ``#`` comment lines are skipped.  Other lines read
``KEY=VALUE`` with an optional ``export `` prefix.  Values may be single or
double quoted; an unquoted value ends at a `` #`` inline comment.  Inline
comments may carry annotations:

``# type: int|bool|url|secret``
    the declared type of the variable.  Without it the variable is an
    untyped string.  ``secret`` marks the value as sensitive.
``# optional``
    the variable may be absent.  Every other documented key is required.

Sensitive values
----------------
A variable is sensitive when it is annotated ``type: secret`` or when its
name contains a sensitive word (``SECRET``, ``PASSWORD``, ``TOKEN``,
``API_KEY``, ``PRIVATE_KEY``, ``CREDENTIAL``, ...).  Raw values of sensitive
variables never appear in any finding, message or rendered report: they are
replaced by :data:`MASK`.  Diagnostics never echo template lines either, so a
malformed line is reported by line number only.  Other values are shown
after :func:`mask_value`, which hides URL credentials.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "ContractCheckFinding",
    "ContractCheckReport",
    "EnvExampleEntry",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "render_report",
    "validate_env_candidate",
]

#: Declared types accepted in ``# type:`` annotations.
TYPES = ("int", "bool", "url", "secret")

#: Finding kinds, in the order used for sorting.
KINDS = ("missing", "extra", "type_mismatch")

#: Replacement shown in place of sensitive values.
MASK = "********"

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH|COOKIE"
)
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL_ANNOTATION = re.compile(r"\boptional\b", re.IGNORECASE)
_INLINE_COMMENT = re.compile(r"(^|\s)#")
_INT = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*")
_URL_USERINFO = re.compile(r"(://)[^/\s@]*@")
_DISPLAY_LIMIT = 60


@dataclass(frozen=True)
class EnvExampleEntry:
    """A variable documented in a ``.env.example`` template."""

    name: str
    example_value: str
    line: int
    type: str | None = None
    optional: bool = False

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class ContractCheckFinding:
    """One contract violation.  ``display`` is already masked."""

    kind: str
    variable: str
    message: str
    display: str = ""


@dataclass(frozen=True)
class ContractCheckReport:
    """Sorted findings of one candidate check."""

    findings: tuple[ContractCheckFinding, ...] = ()
    checked: int = 0

    @property
    def ok(self) -> bool:
        return not self.findings


def is_sensitive_name(name: str) -> bool:
    """Return True when a variable name looks like it holds a secret."""
    return _SENSITIVE_NAME.search(name.upper()) is not None


def mask_value(name: str, value: str, sensitive: bool = False) -> str:
    """Return a diagnostic-safe rendering of ``value`` for variable ``name``.

    Sensitive variables (by annotation or name) render as :data:`MASK`.
    Other values are shown with URL credentials hidden and truncated.
    """
    if sensitive or is_sensitive_name(name):
        return MASK
    if value == "":
        return '""'
    shown = _URL_USERINFO.sub(r"\1***@", value)
    if len(shown) > _DISPLAY_LIMIT:
        shown = shown[: _DISPLAY_LIMIT - 3] + "..."
    return repr(shown)


def parse_env_example(text: str) -> dict[str, EnvExampleEntry]:
    """Parse ``.env.example`` text into entries keyed by variable name.

    Raises :class:`ValueError` for malformed lines, unknown ``type``
    annotations and duplicate keys.  Messages cite line numbers only.
    """
    entries: dict[str, EnvExampleEntry] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        body = stripped[len("export ") :].lstrip() if stripped.startswith("export ") else stripped
        key, sep, rest = body.partition("=")
        key = key.strip()
        if not sep or not _IDENT.fullmatch(key):
            raise ValueError(f"line {number}: expected KEY=VALUE")
        value, comment = _split_value(rest.lstrip(" \t"), number)
        type_name, optional = None, False
        if comment is not None:
            found = _TYPE_ANNOTATION.search(comment)
            if found:
                type_name = found.group(1).lower()
                if type_name not in TYPES:
                    raise ValueError(f"line {number}: unknown type annotation")
            optional = _OPTIONAL_ANNOTATION.search(comment) is not None
        if key in entries:
            raise ValueError(f"line {number}: duplicate key {key}")
        entries[key] = EnvExampleEntry(
            name=key, example_value=value, line=number, type=type_name, optional=optional
        )
    return entries


def _split_value(text: str, number: int) -> tuple[str, str | None]:
    """Split the text after ``=`` into (value, inline comment or None)."""
    if text[:1] in ("'", '"'):
        quote = text[0]
        end = text.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {number}: unterminated quoted value")
        value = text[1:end]
        tail = text[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return value, tail[1:] if tail else None
    found = _INLINE_COMMENT.search(text)
    if found is None:
        return text.strip(), None
    return text[: found.start()].strip(), text[found.end() :]


def validate_env_candidate(
    entries: Mapping[str, EnvExampleEntry], candidate: Mapping[str, str]
) -> ContractCheckReport:
    """Compare ``candidate`` values with the documented ``entries``.

    A required key that is absent or empty is ``missing``.  A candidate key
    with no documented entry is ``extra``.  A non-empty value that does not
    fit its declared type is ``type_mismatch``.  Values must be strings.
    """
    for name, value in candidate.items():
        if not isinstance(value, str):
            raise TypeError(f"candidate value for {name} must be a str")
    findings: list[ContractCheckFinding] = []
    checked = 0
    for name in sorted(entries):
        entry = entries[name]
        value = candidate.get(name, "")
        if value == "":
            if not entry.optional:
                findings.append(
                    ContractCheckFinding(
                        "missing", name, f"required variable {name} is not set"
                    )
                )
            continue
        checked += 1
        if entry.type is None:
            continue
        if not _matches_type(entry.type, value):
            display = mask_value(name, value, entry.sensitive)
            findings.append(
                ContractCheckFinding(
                    "type_mismatch",
                    name,
                    f"variable {name} is not a valid {entry.type}",
                    display,
                )
            )
    for name in sorted(candidate):
        if name not in entries:
            entry_display = mask_value(name, candidate[name])
            findings.append(
                ContractCheckFinding(
                    "extra",
                    name,
                    f"variable {name} is not documented in the template",
                    entry_display,
                )
            )
    findings.sort(key=lambda f: (KINDS.index(f.kind), f.variable))
    return ContractCheckReport(findings=tuple(findings), checked=checked)


def _matches_type(type_name: str, value: str) -> bool:
    if type_name == "int":
        return _INT.fullmatch(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOL_WORDS
    if type_name == "url":
        if any(ch.isspace() for ch in value):
            return False
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return _URL_SCHEME.fullmatch(parts.scheme or "") is not None and bool(parts.netloc)
    # "secret": any non-empty value is acceptable; the value is only masked.
    return True


def render_report(report: ContractCheckReport) -> str:
    """Render a report as text.  Sensitive values are already masked."""
    if report.ok:
        return f"env contract OK ({report.checked} values checked)\n"
    lines = [f"env contract: {len(report.findings)} problem(s)"]
    for finding in report.findings:
        suffix = f" [value: {finding.display}]" if finding.display else ""
        lines.append(f"  {finding.kind}: {finding.message}{suffix}")
    return "\n".join(lines) + "\n"
