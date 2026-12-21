"""Audit a pip ``requirements.lock`` for reproducible, hash-pinned installs.

A lockfile is reproducible when every requirement it lists

* is pinned to one exact version with ``==`` (or ``===``), never a floating
  specifier such as ``>=``, ``~=``, ``!=``, a ``==X.*`` wildcard or a range;
* carries at least one ``--hash=sha256:<64 hex digits>`` option and no hash
  of any other algorithm;
* is a named index requirement rather than an editable install, a direct
  URL or path reference, or a nested ``-r``/``-c`` file that cannot be
  audited from this file alone.

The same rules apply to a public repo and a private repo lockfile, so a
Graded review can treat any finding as a blocking failure.  Parsing follows
pip's requirements-file conventions: ``#`` comments, backslash line
continuations, environment markers after ``;`` and per-requirement options
after the requirement itself.  Global options such as ``--index-url`` are
accepted and ignored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "Finding",
    "FindingCode",
    "LockedRequirement",
    "ReproducibilityReport",
    "audit_lockfile",
    "format_report",
]

FindingCode = Literal[
    "syntax-error",
    "unpinned",
    "floating-specifier",
    "invalid-version",
    "missing-hash",
    "unsupported-hash-algorithm",
    "malformed-hash",
    "duplicate-requirement",
    "editable-requirement",
    "direct-reference",
    "nested-requirements-file",
]

_COMMENT_RE = re.compile(r"(^|\s)#.*$")
_NAME_RE = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*"
    r"(?:\[(?P<extras>[^\]]*)\])?\s*(?P<rest>.*)",
    re.DOTALL,
)
_CLAUSE_RE = re.compile(r"(?P<op>~=|===|==|!=|<=|>=|<|>)\s*(?P<version>\S+)")
_VERSION_RE = re.compile(
    r"v?(?:\d+!)?\d+(?:\.\d+)*"
    r"(?:[-_.]?(?:a|b|c|rc|alpha|beta|pre|preview)[-_.]?\d*)?"
    r"(?:-\d+|[-_.]?(?:post|rev|r)[-_.]?\d*)?"
    r"(?:[-_.]?dev[-_.]?\d*)?"
    r"(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?",
    re.IGNORECASE,
)
_SHA256_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")
_EDITABLE_OPTIONS = frozenset({"-e", "--editable"})
_NESTED_FILE_OPTIONS = frozenset({"-r", "--requirement", "-c", "--constraint"})


@dataclass(frozen=True)
class LockedRequirement:
    """A named requirement parsed from the lockfile.

    ``version`` is the exact pinned version, or ``None`` when the requirement
    is not pinned with a single ``==``/``===`` clause.  ``hashes`` keeps every
    ``--hash`` value in file order, e.g. ``"sha256:<digest>"``.
    """

    line: int
    name: str
    version: str | None
    hashes: tuple[str, ...] = ()
    marker: str | None = None


@dataclass(frozen=True)
class Finding:
    """A reproducibility problem found on a (1-based) lockfile line."""

    line: int
    code: FindingCode
    message: str
    name: str | None = None


@dataclass(frozen=True)
class ReproducibilityReport:
    """Parsed requirements and findings, both ordered by line number."""

    requirements: tuple[LockedRequirement, ...] = ()
    findings: tuple[Finding, ...] = ()

    @property
    def is_reproducible(self) -> bool:
        return not self.findings


def audit_lockfile(text: str) -> ReproducibilityReport:
    """Audit the contents of a pip requirements lockfile.

    Raises :class:`TypeError` if ``text`` is not a string; every problem in
    the content itself is reported as a :class:`Finding`.
    """
    if not isinstance(text, str):
        raise TypeError(f"lockfile text must be str, not {type(text).__name__}")

    requirements: list[LockedRequirement] = []
    findings: list[Finding] = []
    seen: dict[tuple[str, str | None], int] = {}
    for line_no, logical in _logical_lines(text, findings):
        tokens = logical.split()
        if tokens[0].startswith("-"):
            findings.extend(_audit_option_line(line_no, tokens))
            continue
        requirement = _audit_requirement(line_no, tokens, findings)
        if requirement is None:
            continue
        key = (_normalize_name(requirement.name), requirement.marker)
        if key in seen:
            findings.append(
                Finding(
                    line_no,
                    "duplicate-requirement",
                    f"{requirement.name} is already pinned on line {seen[key]}",
                    requirement.name,
                )
            )
        else:
            seen[key] = line_no
        requirements.append(requirement)

    return ReproducibilityReport(
        requirements=tuple(requirements),
        findings=tuple(sorted(findings, key=lambda f: (f.line, f.code, f.message))),
    )


def format_report(report: ReproducibilityReport) -> str:
    """Render ``report`` as a Markdown summary suitable for a review comment."""
    verdict = "pass" if report.is_reproducible else "fail"
    lines = [
        "## Lockfile reproducibility audit",
        "",
        f"**Graded result:** {verdict}",
        f"Requirements audited: {len(report.requirements)}",
        f"Findings: {len(report.findings)}",
    ]
    if report.findings:
        lines.append("")
        for finding in report.findings:
            lines.append(f"- line {finding.line}: `{finding.code}` {finding.message}")
    lines.extend(["", "The Ormas team"])
    return "\n".join(lines) + "\n"


def _logical_lines(text: str, findings: list[Finding]) -> list[tuple[int, str]]:
    """Strip comments and join continuations into ``(start line, text)`` pairs."""
    logical: list[tuple[int, str]] = []
    parts: list[str] = []
    start = 0
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = _COMMENT_RE.sub("", raw).rstrip()
        if not parts:
            start = line_no
        continued = line.endswith("\\")
        parts.append(line[:-1] if continued else line)
        if continued:
            continue
        joined = " ".join(parts).strip()
        parts = []
        if joined:
            logical.append((start, joined))
    if parts:
        findings.append(
            Finding(start, "syntax-error", "line continuation runs past the end of the file")
        )
        joined = " ".join(parts).strip()
        if joined:
            logical.append((start, joined))
    return logical


def _audit_option_line(line_no: int, tokens: list[str]) -> list[Finding]:
    option, _, inline_value = tokens[0].partition("=")
    target = inline_value or " ".join(tokens[1:])
    if option in _EDITABLE_OPTIONS:
        return [
            Finding(
                line_no,
                "editable-requirement",
                f"editable install {target!r} is not reproducible",
            )
        ]
    if option in _NESTED_FILE_OPTIONS:
        return [
            Finding(
                line_no,
                "nested-requirements-file",
                f"nested file {target!r} cannot be audited from this lockfile",
            )
        ]
    return []


def _audit_requirement(
    line_no: int, tokens: list[str], findings: list[Finding]
) -> LockedRequirement | None:
    split = next((i for i, token in enumerate(tokens) if token.startswith("-")), len(tokens))
    spec = " ".join(tokens[:split])
    options = tokens[split:]

    if "://" in spec or spec.startswith((".", "/", "~")):
        findings.append(
            Finding(line_no, "direct-reference", f"{spec!r} is not an index requirement")
        )
        return None
    match = _NAME_RE.fullmatch(spec)
    if match is None:
        findings.append(Finding(line_no, "syntax-error", f"cannot parse requirement {spec!r}"))
        return None
    name = match.group("name")
    rest = match.group("rest")
    if rest.startswith("@"):
        findings.append(
            Finding(line_no, "direct-reference", f"{name} uses a direct reference", name)
        )
        return None

    specifier, _, marker_text = rest.partition(";")
    marker = marker_text.strip() or None
    version = _audit_specifier(line_no, name, specifier.strip(), findings)
    hashes = _audit_hashes(line_no, name, options, findings)
    return LockedRequirement(line_no, name, version, hashes, marker)


def _audit_specifier(
    line_no: int, name: str, specifier: str, findings: list[Finding]
) -> str | None:
    """Return the exact pinned version, recording a finding if there is none."""
    if specifier.startswith("(") and specifier.endswith(")"):
        specifier = specifier[1:-1].strip()
    if not specifier:
        findings.append(Finding(line_no, "unpinned", f"{name} has no version pin", name))
        return None
    clauses = [_CLAUSE_RE.fullmatch(clause.strip()) for clause in specifier.split(",")]
    if any(clause is None for clause in clauses):
        findings.append(
            Finding(line_no, "syntax-error", f"cannot parse specifier {specifier!r}", name)
        )
        return None
    if len(clauses) == 1:
        clause = clauses[0]
        assert clause is not None
        op, version = clause.group("op"), clause.group("version")
        if op == "===":
            return version
        if op == "==" and not version.endswith(".*"):
            if _VERSION_RE.fullmatch(version):
                return version
            findings.append(
                Finding(
                    line_no, "invalid-version", f"{name}=={version} is not a valid version", name
                )
            )
            return None
    findings.append(
        Finding(
            line_no,
            "floating-specifier",
            f"{name}{specifier} is not pinned to one exact version",
            name,
        )
    )
    return None


def _audit_hashes(
    line_no: int, name: str, options: list[str], findings: list[Finding]
) -> tuple[str, ...]:
    hashes: list[str] = []
    index = 0
    while index < len(options):
        option, has_value, value = options[index].partition("=")
        index += 1
        if option != "--hash":
            continue
        if not has_value:
            if index < len(options) and not options[index].startswith("-"):
                value = options[index]
                index += 1
            else:
                value = ""
        hashes.append(value)

    has_sha256 = False
    for value in hashes:
        algorithm, separator, digest = value.partition(":")
        if not separator or not digest:
            findings.append(
                Finding(line_no, "malformed-hash", f"{name} has malformed hash {value!r}", name)
            )
        elif algorithm != "sha256":
            findings.append(
                Finding(
                    line_no,
                    "unsupported-hash-algorithm",
                    f"{name} uses {algorithm} instead of sha256",
                    name,
                )
            )
        elif not _SHA256_DIGEST_RE.fullmatch(digest):
            findings.append(
                Finding(
                    line_no,
                    "malformed-hash",
                    f"{name} sha256 digest must be 64 lowercase hex digits",
                    name,
                )
            )
        else:
            has_sha256 = True
    if not has_sha256:
        findings.append(Finding(line_no, "missing-hash", f"{name} has no valid sha256 hash", name))
    return tuple(hashes)


def _normalize_name(name: str) -> str:
    return _NAME_SEPARATOR_RE.sub("-", name).lower()
