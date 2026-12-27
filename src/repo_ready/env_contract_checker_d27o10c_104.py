"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same template and candidate
always produce the same :class:`ContractReport`.

Template syntax
---------------
- Blank lines and ``#`` comment lines are skipped.
- Each entry reads ``KEY=VALUE`` (an optional leading ``export`` is allowed).
- Values may be single or double quoted; an unquoted value ends at an inline
  `` #`` comment.
- A type annotation ``# type: int|bool|url|secret`` may appear in an inline
  comment on the entry, or in a comment line directly above it.  Entries
  without an annotation are untyped strings.
- A key whose template value is empty is *required*.  A key with a non-empty
  template value is optional and that value acts as its documented default.
- Duplicate keys, malformed lines and unknown annotations raise
  :class:`ValueError` with the 1-based line number.

Validation
----------
:func:`check_env_contract` returns findings of three kinds:

- ``missing_required`` (error): a required key is absent or empty;
- ``extra_key`` (warning): the candidate defines a key the template does not
  document;
- ``type_mismatch`` (error): a non-empty candidate value does not satisfy the
  key's ``int``, ``bool`` or ``url`` annotation.

Masking
-------
A variable is *sensitive* when it is annotated ``secret`` or its name contains
a credential-like word (``PASSWORD``, ``SECRET``, ``TOKEN``, ``API_KEY`` ...).
The value of a sensitive variable never appears in any finding message or in
:meth:`ContractReport.render`; it is shown as :data:`MASK` instead.  Messages
about other variables may quote the offending value.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "ANNOTATIONS",
    "KINDS",
    "MASK",
    "ContractEntry",
    "ContractFinding",
    "ContractReport",
    "check_env_contract",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
]

#: Accepted ``# type:`` annotations.
ANNOTATIONS = ("int", "bool", "url", "secret")

#: Finding kinds, in the order reports list them.
KINDS = ("missing_required", "extra_key", "type_mismatch")

#: Replacement shown in place of a sensitive value.
MASK = "****"

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ANNOTATION_RE = re.compile(r"\btype:\s*([A-Za-z]+)")
_INLINE_COMMENT_RE = re.compile(r"\s#")
_INT_RE = re.compile(r"[+-]?\d+")
_URL_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*")
_SENSITIVE_NAME_RE = re.compile(
    r"(PASSWORD|PASSWD|SECRET|TOKEN|CREDENTIAL|PRIVATE|API_?KEY|AUTH)",
    re.IGNORECASE,
)
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SEVERITY = {"missing_required": "error", "extra_key": "warning", "type_mismatch": "error"}


@dataclass(frozen=True)
class ContractEntry:
    """One ``KEY=VALUE`` entry of a ``.env.example`` template."""

    name: str
    value: str
    line: int
    annotation: str | None = None

    @property
    def required(self) -> bool:
        return self.value == ""

    @property
    def sensitive(self) -> bool:
        return is_sensitive(self.name, self.annotation)


@dataclass(frozen=True)
class ContractFinding:
    """A single contract violation.  ``message`` never reveals sensitive values."""

    kind: str
    severity: str
    variable: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """The result of checking a candidate mapping against a template."""

    findings: tuple[ContractFinding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)

    def render(self) -> str:
        """Return a human-readable, masked summary of the findings."""
        if not self.findings:
            return "env contract: ok"
        lines = [f"env contract: {len(self.findings)} finding(s)"]
        for f in self.findings:
            lines.append(f"{f.severity.upper()} [{f.kind}] {f.variable}: {f.message}")
        return "\n".join(lines)


def is_sensitive(name: str, annotation: str | None = None) -> bool:
    """Return True when a variable's value must be masked in diagnostics."""
    return annotation == "secret" or bool(_SENSITIVE_NAME_RE.search(name))


def mask_value(name: str, value: str, annotation: str | None = None) -> str:
    """Return ``value`` for display, or :data:`MASK` if the variable is sensitive."""
    return MASK if is_sensitive(name, annotation) else value


def parse_env_example(text: str) -> tuple[ContractEntry, ...]:
    """Parse ``.env.example`` text into entries in template order."""
    entries: list[ContractEntry] = []
    seen: set[str] = set()
    pending: str | None = None  # annotation from a comment line above the entry
    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            pending = None
            continue
        if stripped.startswith("#"):
            match = _ANNOTATION_RE.search(stripped)
            if match:
                pending = _check_annotation(match.group(1), lineno)
            continue
        entry = _parse_entry(stripped, lineno)
        if entry.name in seen:
            raise ValueError(f"line {lineno}: duplicate key {entry.name!r}")
        seen.add(entry.name)
        if entry.annotation is None and pending is not None:
            entry = ContractEntry(entry.name, entry.value, entry.line, pending)
        pending = None
        entries.append(entry)
    return tuple(entries)


def _check_annotation(word: str, lineno: int) -> str:
    if word not in ANNOTATIONS:
        raise ValueError(
            f"line {lineno}: unknown type annotation {word!r}; "
            f"expected one of {', '.join(ANNOTATIONS)}"
        )
    return word


def _parse_entry(stripped: str, lineno: int) -> ContractEntry:
    body = stripped[len("export "):].lstrip() if stripped.startswith("export ") else stripped
    if "=" not in body:
        raise ValueError(f"line {lineno}: expected KEY=VALUE")
    name, rest = body.split("=", 1)
    name = name.strip()
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"line {lineno}: invalid variable name {name!r}")
    rest = rest.lstrip()
    comment: str | None = None
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        value = rest[1:end]
        after = rest[end + 1:].strip()
        if after:
            if not after.startswith("#"):
                raise ValueError(f"line {lineno}: unexpected text after quoted value")
            comment = after[1:]
    else:
        match = _INLINE_COMMENT_RE.search(rest)
        if match:
            value = rest[:match.start()].strip()
            comment = rest[match.end():]
        elif rest.startswith("#"):
            value = ""
            comment = rest[1:]
        else:
            value = rest.strip()
    annotation = None
    if comment is not None:
        match = _ANNOTATION_RE.search(comment)
        if match:
            annotation = _check_annotation(match.group(1), lineno)
    return ContractEntry(name, value, lineno, annotation)


def _satisfies(annotation: str, value: str) -> bool:
    if annotation == "int":
        return _INT_RE.fullmatch(value) is not None
    if annotation == "bool":
        return value.lower() in _BOOL_WORDS
    if annotation == "url":
        parts = urlsplit(value)
        return (
            parts.scheme != ""
            and _URL_SCHEME_RE.fullmatch(parts.scheme) is not None
            and parts.netloc != ""
        )
    return True  # "secret" only marks sensitivity; any non-empty value passes


def check_env_contract(
    template: str | tuple[ContractEntry, ...],
    candidate: Mapping[str, str],
) -> ContractReport:
    """Check ``candidate`` (runtime environment) against a ``.env.example`` template.

    ``template`` is either the template text or entries already parsed by
    :func:`parse_env_example`.  Findings are sorted by kind (in :data:`KINDS`
    order), then variable name.
    """
    entries = parse_env_example(template) if isinstance(template, str) else tuple(template)
    documented = {e.name: e for e in entries}
    findings: list[ContractFinding] = []

    for entry in entries:
        raw = candidate.get(entry.name)
        if raw is not None and not isinstance(raw, str):
            raise TypeError(f"candidate value for {entry.name!r} must be a str")
        if raw is None or raw == "":
            if entry.required:
                findings.append(_finding(
                    "missing_required", entry.name,
                    "required variable is missing or empty",
                ))
            continue
        if entry.annotation in ("int", "bool", "url") and not _satisfies(entry.annotation, raw):
            shown = mask_value(entry.name, raw, entry.annotation)
            findings.append(_finding(
                "type_mismatch", entry.name,
                f"expected {entry.annotation}, got {shown!r}",
            ))

    for name in sorted(candidate):
        if name not in documented:
            findings.append(_finding(
                "extra_key", name, "variable is not documented in the template",
            ))

    order = {kind: i for i, kind in enumerate(KINDS)}
    findings.sort(key=lambda f: (order[f.kind], f.variable))
    return ContractReport(tuple(findings))


def _finding(kind: str, variable: str, message: str) -> ContractFinding:
    return ContractFinding(kind, _SEVERITY[kind], variable, message)
