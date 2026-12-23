"""Audit pip requirements files for exact ``==`` pins and ``--hash`` digests.

:func:`parse_requirement_line` parses one logical requirements line into a
:class:`Requirement` (name, extras, version specifiers, environment marker and
``--hash`` values). :func:`audit_requirements` parses a whole requirements
file and reports every problem with one rule:

- ``invalid_line``: the line is not a parseable ``name[extras] specifiers
  ; marker --hash=...`` requirement (URL and path requirements included);
- ``unpinned``: the requirement is not pinned to exactly one version with a
  single ``==`` specifier (no wildcard), or it is an editable install;
- ``invalid_hash``: a ``--hash`` value is not ``sha256``, ``sha384`` or
  ``sha512`` followed by a hex digest of the matching length;
- ``missing_hash``: the requirement has no ``--hash`` while hash checking is
  on, either because ``require_hashes=True`` or because any other requirement
  in the file carries a hash (pip then demands hashes for all of them);
- ``duplicate``: the same normalized name and marker appear more than once.

Blank lines, ``#`` comments and global option lines (``--index-url``,
``-r other.txt`` and so on) are skipped; a trailing backslash continues a line.
Only the Python standard library is used and findings are sorted by line and
rule, so results are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "HASH_ALGORITHMS",
    "RULES",
    "AuditReport",
    "PinFinding",
    "Requirement",
    "audit_requirements",
    "canonicalize_name",
    "parse_requirement_line",
]

# Rule identifiers in the order findings on one line are reported.
RULES = ("invalid_line", "unpinned", "invalid_hash", "missing_hash", "duplicate")

# Hash algorithms pip accepts in hash-checking mode, mapped to hex digest length.
HASH_ALGORITHMS = {"sha256": 64, "sha384": 96, "sha512": 128}

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_COMMENT = re.compile(r"(?:^|\s+)#.*$")
_OPTIONS_START = re.compile(r"(?:^|\s)(?=--?[A-Za-z])")
_REQUIREMENT = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*"
    r"(?:\[(?P<extras>[^\]]*)\])?\s*"
    r"(?P<specifiers>[^;]*?)\s*"
    r"(?:;\s*(?P<marker>.*?))?\s*$"
)
_EXTRA = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_SPECIFIER = re.compile(r"^(?P<op>===|==|!=|~=|<=|>=|<|>)\s*(?P<version>[A-Za-z0-9][A-Za-z0-9.+!*_-]*)$")
_HASH_VALUE = re.compile(r"^(?P<algorithm>[A-Za-z0-9]+):(?P<digest>[0-9a-fA-F]+)$")
_EDITABLE = re.compile(r"^(?:-e|--editable)(?:\s|=|$)")


@dataclass(frozen=True)
class Requirement:
    """One parsed requirement; ``specifiers`` holds ``(operator, version)`` pairs."""

    name: str
    extras: tuple[str, ...]
    specifiers: tuple[tuple[str, str], ...]
    marker: str | None
    hashes: tuple[str, ...]

    @property
    def canonical_name(self) -> str:
        return canonicalize_name(self.name)

    @property
    def pinned_version(self) -> str | None:
        """The exact version when pinned with a single ``==``, else ``None``."""
        if len(self.specifiers) != 1:
            return None
        operator, version = self.specifiers[0]
        if operator != "==" or "*" in version:
            return None
        return version


@dataclass(frozen=True)
class PinFinding:
    """One problem found on a requirements line: ``line`` is 1-based."""

    line: int
    name: str | None
    rule: str
    message: str


@dataclass(frozen=True)
class AuditReport:
    """Parsed requirements with their 1-based line numbers, plus all findings."""

    requirements: tuple[tuple[int, Requirement], ...]
    findings: tuple[PinFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings


def canonicalize_name(name: str) -> str:
    """Normalize a project name as in PEP 503 (``Foo_Bar.baz`` -> ``foo-bar-baz``)."""
    if not isinstance(name, str):
        raise TypeError(f"name must be a str, got {type(name).__name__}")
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirement_line(line: str) -> Requirement | None:
    """Parse one logical requirements line.

    Returns ``None`` for blank lines, comments and option-only lines such as
    ``--index-url``. Raises :class:`TypeError` for non-string input and
    :class:`ValueError` for editable installs and lines that cannot be parsed.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be a str, got {type(line).__name__}")
    text = _COMMENT.sub("", line).strip()
    if not text:
        return None
    if _EDITABLE.match(text):
        raise ValueError("editable requirements cannot be pinned")
    if text.startswith("-"):
        return None

    options = _OPTIONS_START.search(text)
    split_at = options.start() if options else len(text)
    requirement_text, options_text = text[:split_at].strip(), text[split_at:]
    match = _REQUIREMENT.match(requirement_text)
    if match is None:
        raise ValueError(f"cannot parse requirement {requirement_text!r}")
    marker = match.group("marker")
    if marker is not None and not marker:
        raise ValueError("empty environment marker")
    return Requirement(
        name=match.group("name"),
        extras=_parse_extras(match.group("extras")),
        specifiers=_parse_specifiers(match.group("specifiers")),
        marker=marker,
        hashes=_parse_hashes(options_text),
    )


def audit_requirements(text: str, *, require_hashes: bool = False) -> AuditReport:
    """Audit the full text of a requirements file; see the module docstring for rules.

    Raises :class:`TypeError` when ``text`` is not a str or ``require_hashes``
    is not a bool. Problems inside the file are reported as findings.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if not isinstance(require_hashes, bool):
        raise TypeError(f"require_hashes must be a bool, got {type(require_hashes).__name__}")

    findings: list[PinFinding] = []
    requirements: list[tuple[int, Requirement]] = []
    for line_number, line in _logical_lines(text):
        try:
            requirement = parse_requirement_line(line)
        except ValueError as error:
            rule = "unpinned" if _EDITABLE.match(line.strip()) else "invalid_line"
            findings.append(PinFinding(line_number, None, rule, str(error)))
            continue
        if requirement is not None:
            requirements.append((line_number, requirement))

    hash_checking = require_hashes or any(req.hashes for _, req in requirements)
    seen: dict[tuple[str, str | None], int] = {}
    for line_number, requirement in requirements:
        findings.extend(_check_requirement(line_number, requirement, hash_checking))
        key = (requirement.canonical_name, requirement.marker)
        if key in seen:
            findings.append(
                PinFinding(
                    line_number,
                    requirement.name,
                    "duplicate",
                    f"{requirement.name} is already listed on line {seen[key]}",
                )
            )
        else:
            seen[key] = line_number

    findings.sort(key=lambda finding: (finding.line, _RULE_ORDER[finding.rule], finding.message))
    return AuditReport(requirements=tuple(requirements), findings=tuple(findings))


def _check_requirement(line: int, requirement: Requirement, hash_checking: bool) -> list[PinFinding]:
    name = requirement.name
    findings: list[PinFinding] = []
    if requirement.pinned_version is None:
        written = ",".join(op + version for op, version in requirement.specifiers) or "no version"
        findings.append(PinFinding(line, name, "unpinned", f"{name} is not pinned with == ({written})"))
    for value in requirement.hashes:
        problem = _hash_problem(value)
        if problem is not None:
            findings.append(PinFinding(line, name, "invalid_hash", f"{name} --hash={value}: {problem}"))
    if hash_checking and not requirement.hashes:
        findings.append(PinFinding(line, name, "missing_hash", f"{name} has no --hash digest"))
    return findings


def _hash_problem(value: str) -> str | None:
    match = _HASH_VALUE.match(value)
    if match is None:
        return "expected <algorithm>:<hex digest>"
    algorithm = match.group("algorithm").lower()
    expected_length = HASH_ALGORITHMS.get(algorithm)
    if expected_length is None:
        return f"unsupported algorithm {algorithm!r}"
    if len(match.group("digest")) != expected_length:
        return f"{algorithm} digest must have {expected_length} hex characters"
    return None


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations; each line keeps its first physical line number."""
    lines: list[tuple[int, str]] = []
    parts: list[str] = []
    start = 0
    for number, physical in enumerate(text.splitlines(), start=1):
        if not parts:
            start = number
        stripped = _COMMENT.sub("", physical).rstrip()
        if stripped.endswith("\\"):
            parts.append(stripped[:-1])
            continue
        parts.append(stripped)
        lines.append((start, " ".join(parts)))
        parts = []
    if parts:
        lines.append((start, " ".join(parts)))
    return lines


def _parse_extras(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return ()
    extras = [extra.strip() for extra in raw.split(",")]
    for extra in extras:
        if not _EXTRA.fullmatch(extra):
            raise ValueError(f"invalid extra {extra!r}")
    return tuple(extras)


def _parse_specifiers(raw: str) -> tuple[tuple[str, str], ...]:
    if not raw:
        return ()
    specifiers: list[tuple[str, str]] = []
    for part in raw.split(","):
        match = _SPECIFIER.match(part.strip())
        if match is None:
            raise ValueError(f"invalid version specifier {part.strip()!r}")
        specifiers.append((match.group("op"), match.group("version")))
    return tuple(specifiers)


def _parse_hashes(raw: str) -> tuple[str, ...]:
    tokens = raw.split()
    hashes: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("--hash="):
            value = token[len("--hash=") :]
        elif token == "--hash":
            index += 1
            value = tokens[index] if index < len(tokens) else ""
        else:
            raise ValueError(f"unsupported requirement option {token!r}")
        if not value:
            raise ValueError("--hash requires a value")
        hashes.append(value)
        index += 1
    return tuple(hashes)
