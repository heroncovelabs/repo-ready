"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same findings in the same order.

Template format
---------------
:func:`parse_env_example` reads ``.env.example`` text:

- blank lines and lines starting with ``#`` are skipped;
- other lines read ``KEY=VALUE`` (optionally prefixed with ``export``);
- values may be single- or double-quoted; an unquoted value ends at an
  inline `` #`` comment;
- an inline comment of the form ``# type: int|bool|url|secret`` annotates the
  variable's type.  Unannotated variables are plain strings.

Every key declared in the template is required.  The first definition of a
key wins; later duplicates are reported as problems.  Template values are
placeholders and are never stored or echoed.

Validation
----------
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with a parsed template and returns a :class:`ContractReport`
with these finding kinds (see :data:`KINDS`):

- ``missing_required``: a declared key is absent from the candidate;
- ``extra_undocumented``: the candidate sets a key the template does not declare;
- ``type_mismatch``: a value does not satisfy its declared type;
- ``template_problem``: a malformed template line or duplicate definition.

Masking
-------
A variable is *sensitive* when its template type is ``secret`` or its name
contains a sensitive word (see :data:`SENSITIVE_NAME_PATTERN`).  Values of
sensitive variables are replaced by :data:`MASK` everywhere: in messages, in
:meth:`ContractReport.to_dict` and in :func:`render_report`.  Values of
undocumented keys are never shown.  Non-sensitive values that fail a type
check are shown, truncated to :data:`MAX_SHOWN_VALUE` characters.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "ContractFinding",
    "ContractReport",
    "EnvExample",
    "EnvSpec",
    "TemplateProblem",
    "check_env_contract",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
    "render_report",
]

#: Declared types accepted in ``# type:`` annotations.  ``string`` is implicit.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING_REQUIRED = "missing_required"
EXTRA_UNDOCUMENTED = "extra_undocumented"
TYPE_MISMATCH = "type_mismatch"
TEMPLATE_PROBLEM = "template_problem"
KINDS: tuple[str, ...] = (
    TEMPLATE_PROBLEM,
    MISSING_REQUIRED,
    TYPE_MISMATCH,
    EXTRA_UNDOCUMENTED,
)

#: Replacement shown in place of any sensitive value.
MASK = "********"

#: Longest non-sensitive value echoed in a diagnostic.
MAX_SHOWN_VALUE = 40

#: Names containing one of these words (case-insensitive) are sensitive.
SENSITIVE_NAME_PATTERN = re.compile(
    r"PASS|PWD|SECRET|TOKEN|KEY|CREDENTIAL|PRIVATE|AUTH|COOKIE|SESSION",
    re.IGNORECASE,
)

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_TRUE_FALSE = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_TYPE_ANNOTATION_RE = re.compile(r"#\s*type:\s*([A-Za-z]+)\s*$")
_URL_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_HOSTLESS_SCHEMES = frozenset({"file", "sqlite"})


@dataclass(frozen=True)
class EnvSpec:
    """A variable declared by the template.

    ``type`` is ``"string"`` or one of :data:`TYPES`; ``line`` is 1-based.
    """

    name: str
    type: str
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive(self.name)


@dataclass(frozen=True)
class TemplateProblem:
    """A template line that could not be used.  ``line`` is 1-based."""

    line: int
    message: str


@dataclass(frozen=True)
class EnvExample:
    """Parsed ``.env.example``: declared variables by name, plus problems."""

    specs: Mapping[str, EnvSpec]
    problems: tuple[TemplateProblem, ...] = ()


@dataclass(frozen=True)
class ContractFinding:
    """One diagnostic.  ``value`` is already masked when shown."""

    kind: str
    variable: str
    line: int
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Findings sorted by :data:`KINDS` order, then line, then variable."""

    findings: tuple[ContractFinding, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.findings

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "findings": [
                {
                    "kind": f.kind,
                    "variable": f.variable,
                    "line": f.line,
                    "message": f.message,
                }
                for f in self.findings
            ],
        }


def is_sensitive(name: str) -> bool:
    """Return True when a variable name looks like it holds a secret."""
    return SENSITIVE_NAME_PATTERN.search(name) is not None


def mask_value(name: str, value: str, type_: str = "string") -> str:
    """Return ``value`` as it may be shown in a diagnostic.

    Sensitive names and ``secret`` types are always masked.  Other values are
    truncated to :data:`MAX_SHOWN_VALUE` characters.
    """
    if type_ == "secret" or is_sensitive(name):
        return MASK
    if len(value) > MAX_SHOWN_VALUE:
        return value[:MAX_SHOWN_VALUE] + "..."
    return value


def _split_value(raw: str) -> tuple[str, str]:
    """Split the text after ``=`` into (value, trailing comment or '')."""
    stripped = raw.strip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        end = stripped.find(quote, 1)
        if end == -1:
            raise ValueError("unterminated quoted value")
        value = stripped[1:end]
        rest = stripped[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError("unexpected text after quoted value")
        return value, rest
    match = re.search(r"(^|\s)#", stripped)
    if match:
        return stripped[: match.start()].rstrip(), stripped[match.start() :].strip()
    return stripped, ""


def parse_env_example(text: str) -> EnvExample:
    """Parse ``.env.example`` text into an :class:`EnvExample`."""
    specs: dict[str, EnvSpec] = {}
    problems: list[TemplateProblem] = []
    for number, line in enumerate(text.splitlines(), start=1):
        body = line.strip()
        if not body or body.startswith("#"):
            continue
        if body.startswith("export ") or body.startswith("export\t"):
            body = body[len("export") :].lstrip()
        key, sep, raw = body.partition("=")
        key = key.strip()
        if not sep or not _NAME_RE.fullmatch(key):
            problems.append(TemplateProblem(number, "malformed line: expected KEY=VALUE"))
            continue
        try:
            _, comment = _split_value(raw)
        except ValueError as exc:
            problems.append(TemplateProblem(number, f"malformed value: {exc}"))
            continue
        type_ = "string"
        if comment:
            annotation = _TYPE_ANNOTATION_RE.search(comment)
            if annotation:
                declared = annotation.group(1).lower()
                if declared not in TYPES:
                    problems.append(
                        TemplateProblem(number, f"unknown type annotation: {declared}")
                    )
                    continue
                type_ = declared
        if key in specs:
            problems.append(
                TemplateProblem(
                    number,
                    f"duplicate key {key} (first defined on line {specs[key].line})",
                )
            )
            continue
        specs[key] = EnvSpec(name=key, type=type_, line=number)
    return EnvExample(specs=specs, problems=tuple(problems))


def _type_error(type_: str, value: str) -> bool:
    """Return True when ``value`` does not satisfy ``type_``."""
    if type_ == "int":
        return _INT_RE.fullmatch(value.strip()) is None
    if type_ == "bool":
        return value.strip().lower() not in _TRUE_FALSE
    if type_ == "url":
        text = value.strip()
        if not text or any(ch.isspace() for ch in text):
            return True
        try:
            parts = urlsplit(text)
        except ValueError:
            return True
        if _URL_SCHEME_RE.fullmatch(parts.scheme or "") is None:
            return True
        if parts.netloc:
            return False
        # Schemes such as sqlite:///path or file:///path have no host.
        return not (parts.scheme in _HOSTLESS_SCHEMES and parts.path)
    if type_ == "secret":
        return not value.strip()
    return False


_TYPE_HINTS = {
    "int": "an integer",
    "bool": "a boolean (true/false/1/0/yes/no/on/off)",
    "url": "a URL with a scheme",
    "secret": "a non-empty secret",
}


def check_env_contract(
    example: EnvExample, candidate: Mapping[str, str]
) -> ContractReport:
    """Compare ``candidate`` with ``example`` and report every contract breach."""
    findings: list[ContractFinding] = []
    for problem in example.problems:
        findings.append(
            ContractFinding(
                TEMPLATE_PROBLEM, "", problem.line, f"template: {problem.message}"
            )
        )
    for name in sorted(example.specs):
        spec = example.specs[name]
        if name not in candidate:
            findings.append(
                ContractFinding(
                    MISSING_REQUIRED,
                    name,
                    spec.line,
                    f"required variable {name} is not set",
                )
            )
            continue
        value = str(candidate[name])
        if spec.type != "string" and _type_error(spec.type, value):
            shown = mask_value(name, value, spec.type)
            findings.append(
                ContractFinding(
                    TYPE_MISMATCH,
                    name,
                    spec.line,
                    f"{name} must be {_TYPE_HINTS[spec.type]}; got {shown!r}",
                )
            )
    for name in sorted(candidate):
        if name not in example.specs:
            findings.append(
                ContractFinding(
                    EXTRA_UNDOCUMENTED,
                    name,
                    0,
                    f"variable {name} is not documented in the template",
                )
            )
    findings.sort(key=lambda f: (KINDS.index(f.kind), f.line, f.variable))
    return ContractReport(findings=tuple(findings))


def render_report(report: ContractReport) -> str:
    """Render a report as plain text, one finding per line."""
    if report.ok:
        return "env contract: ok"
    lines = [f"env contract: {len(report.findings)} finding(s)"]
    for f in report.findings:
        where = f"line {f.line}" if f.line else "candidate"
        lines.append(f"[{f.kind}] {where}: {f.message}")
    return "\n".join(lines)
