"""Audit pip requirements lines for exact ``==`` version pins and hashes.

:func:`auditRequirements` parses the text of a pip requirements file line by
line and reports every requirement that is not pinned to one exact version
with ``==``:

- ``unpinned`` (error): the requirement has no version specifier at all
  (``requests``), so any version may be installed;
- ``range_specifier`` (error): the requirement uses a non-exact specifier
  (``>=``, ``<=``, ``~=``, ``!=``, ``<``, ``>``, ``===``) or a wildcard
  version (``==1.*``), so more than one version may be installed;
- ``multiple_pins`` (error): the requirement pins more than one exact
  version (``==1.0,==2.0``), which can never be satisfied;
- ``invalid_requirement`` (error): the line cannot be parsed as a
  requirement at all (for example ``==1.0`` without a name);
- ``invalid_hash`` (error): a ``--hash`` option is not of the form
  ``--hash=sha256:<64 hex digits>``;
- ``missing_hash`` (warning): the requirement is pinned but carries no
  ``--hash`` digest, so the download is not verified.

Blank lines, comments (``#``) and pip options that are not requirements
(``-r``, ``-c``, ``-e``, ``--index-url``, ...) are skipped. Inline comments
and trailing ``\\`` line continuations are handled, and environment markers
(``; python_version < "3.11"``) and extras (``pkg[extra]``) are accepted.
Only the Python standard library is used and findings are sorted by line and
rule, so results are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = [
    "RULES",
    "SEVERITIES",
    "RequirementPinFinding",
    "auditRequirements",
    "parseRequirementLine",
]

ERROR = "error"
WARNING = "warning"

# Severities from most to least severe; findings are reported in this order.
SEVERITIES = (ERROR, WARNING)

# Rule identifiers in the order findings on the same line are reported.
RULES = (
    "invalid_requirement",
    "unpinned",
    "range_specifier",
    "multiple_pins",
    "invalid_hash",
    "missing_hash",
)

_SEVERITY_ORDER = {severity: index for index, severity in enumerate(SEVERITIES)}
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

# pip options that are not requirements; the value may follow or be attached.
_SKIPPED_OPTIONS = frozenset(
    {
        "-r",
        "--requirement",
        "-c",
        "--constraint",
        "-e",
        "--editable",
        "-i",
        "--index-url",
        "--extra-index-url",
        "-f",
        "--find-links",
        "--trusted-host",
        "--pre",
        "--prefer-binary",
        "--no-binary",
        "--only-binary",
        "--no-index",
        "--require-hashes",
        "--use-feature",
        "--no-deps",
        "--no-build-isolation",
        "--config-settings",
        "-C",
    }
)

_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_EXTRAS = re.compile(r"\[[^\]]*\]")
_SPECIFIER = re.compile(r"(===|==|~=|!=|<=|>=|<|>)\s*([^\s,;]+)")
_HASH = re.compile(r"sha256:[0-9a-f]{64}")
_HASH_OPTION = re.compile(r"--hash(?:=|\s+)(\S+)")
_WILDCARD = re.compile(r"[0-9][0-9A-Za-z.+!-]*\.\*")


@dataclass(frozen=True)
class RequirementPinFinding:
    """One requirement problem: ``line`` is the 1-based line it appears on."""

    line: int
    requirement: str
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ParsedRequirement:
    """A parsed requirement line: ``name``, ``extras``, ``specifiers``, ``hashes``."""

    name: str
    extras: tuple[str, ...]
    specifiers: tuple[tuple[str, str], ...]
    hashes: tuple[str, ...]
    marker: str

    @property
    def pinned(self) -> bool:
        """True when the requirement pins exactly one exact ``==`` version."""
        return len(self.specifiers) == 1 and self.specifiers[0][0] == "==" and not _WILDCARD.fullmatch(
            self.specifiers[0][1]
        )


def _strip_comment(line: str) -> str:
    """Drop an inline ``#`` comment that is not inside a quoted marker."""
    quote = ""
    for index, char in enumerate(line):
        if quote:
            if char == quote:
                quote = ""
        elif char in ("'", '"'):
            quote = char
        elif char == "#":
            return line[:index]
    return line


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join ``\\`` continuations, keeping the 1-based number of the first line."""
    logical: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        content = raw.rstrip()
        if not buffer:
            start = number
        if content.endswith("\\"):
            buffer.append(content[:-1])
            continue
        buffer.append(content)
        logical.append((start, " ".join(part.strip() for part in buffer).strip()))
        buffer = []
    if buffer:
        logical.append((start, " ".join(part.strip() for part in buffer).strip()))
    return logical


def _is_skipped(content: str) -> bool:
    """True for blank lines, comments and pip options that are not requirements."""
    if not content or content.startswith("#"):
        return True
    if not content.startswith("-"):
        return False
    option = content.split(None, 1)[0]
    if option in _SKIPPED_OPTIONS:
        return True
    return any(option.startswith(f"{known}=") for known in _SKIPPED_OPTIONS if known.startswith("--"))


def parseRequirementLine(content: str) -> ParsedRequirement:
    """Parse one requirement line (already stripped of comments and continuations).

    Raises:
        ValueError: When ``content`` is not a valid requirement.
    """
    text = content.strip()
    if not text:
        raise ValueError("empty requirement")
    name_match = _NAME.match(text)
    if not name_match:
        raise ValueError(f"missing requirement name in {content!r}")
    name = name_match.group(0)
    rest = text[name_match.end() :]
    extras: tuple[str, ...] = ()
    extras_match = _EXTRAS.match(rest)
    if extras_match:
        extras = tuple(
            extra.strip() for extra in extras_match.group(0)[1:-1].split(",") if extra.strip()
        )
        rest = rest[extras_match.end() :]
    if rest.startswith("@"):
        raise ValueError(f"direct URL requirement {content!r} is not a version pin")
    hashes: list[str] = []
    for hash_match in _HASH_OPTION.finditer(rest):
        hashes.append(hash_match.group(1))
    rest = _HASH_OPTION.sub(" ", rest)
    marker = ""
    if ";" in rest:
        rest, _, marker = rest.partition(";")
        marker = marker.strip()
    specifiers: list[tuple[str, str]] = []
    leftover = rest
    for spec_match in _SPECIFIER.finditer(rest):
        specifiers.append((spec_match.group(1), spec_match.group(2)))
        leftover = leftover.replace(spec_match.group(0), " ", 1)
    leftover = leftover.replace(",", " ")
    if leftover.strip():
        raise ValueError(f"unexpected text {leftover.strip()!r} in {content!r}")
    return ParsedRequirement(name, extras, tuple(specifiers), tuple(hashes), marker)


def _check_requirement(line: int, content: str) -> list[RequirementPinFinding]:
    try:
        parsed = parseRequirementLine(content)
    except ValueError as error:
        return [RequirementPinFinding(line, content, "invalid_requirement", ERROR, str(error))]
    findings: list[RequirementPinFinding] = []
    operators = [operator for operator, _ in parsed.specifiers]
    if not parsed.specifiers:
        findings.append(
            RequirementPinFinding(
                line, content, "unpinned", ERROR, f"requirement {parsed.name} has no version pin"
            )
        )
    elif len(parsed.specifiers) > 1:
        findings.append(
            RequirementPinFinding(
                line,
                content,
                "multiple_pins",
                ERROR,
                f"requirement {parsed.name} has {len(parsed.specifiers)} specifiers, expected one exact pin",
            )
        )
    elif not parsed.pinned:
        findings.append(
            RequirementPinFinding(
                line,
                content,
                "range_specifier",
                ERROR,
                f"requirement {parsed.name} uses {operators[0]}{parsed.specifiers[0][1]}, not an exact == pin",
            )
        )
    for digest in parsed.hashes:
        if not _HASH.fullmatch(digest):
            findings.append(
                RequirementPinFinding(
                    line, content, "invalid_hash", ERROR, f"hash {digest!r} is not sha256:<64 hex digits>"
                )
            )
    if parsed.pinned and not parsed.hashes:
        findings.append(
            RequirementPinFinding(
                line, content, "missing_hash", WARNING, f"requirement {parsed.name} is not verified by a hash"
            )
        )
    return findings


def auditRequirements(requirementsText: str) -> dict:
    """Audit the pip requirements in ``requirementsText``.

    Returns a dict with ``findings`` (:class:`RequirementPinFinding` records
    sorted by line, ``RULES`` order and requirement) and ``summary`` with
    ``requirements`` (requirement lines parsed), ``pinned`` (those pinned to
    one exact ``==`` version), ``hashed`` (pinned requirements carrying at
    least one valid ``--hash``), ``findings``, a count per severity and ``ok``
    (true when there is no error).

    Raises:
        TypeError: When ``requirementsText`` is not a string.
    """
    if not isinstance(requirementsText, str):
        raise TypeError("requirementsText must be a string")
    findings: list[RequirementPinFinding] = []
    requirements = 0
    pinned = 0
    hashed = 0
    for line, content in _logical_lines(requirementsText):
        content = _strip_comment(content).strip()
        if _is_skipped(content):
            continue
        requirements += 1
        line_findings = _check_requirement(line, content)
        findings.extend(line_findings)
        if not any(finding.rule == "invalid_requirement" for finding in line_findings):
            try:
                parsed = parseRequirementLine(content)
            except ValueError:  # pragma: no cover - already reported above
                continue
            if parsed.pinned:
                pinned += 1
                if parsed.hashes and all(_HASH.fullmatch(digest) for digest in parsed.hashes):
                    hashed += 1
    findings.sort(key=lambda f: (f.line, _RULE_ORDER[f.rule], f.requirement))
    summary: dict[str, object] = {
        "requirements": requirements,
        "pinned": pinned,
        "hashed": hashed,
        "findings": len(findings),
    }
    summary.update({severity: sum(f.severity == severity for f in findings) for severity in SEVERITIES})
    summary["ok"] = summary[ERROR] == 0
    return {"findings": findings, "summary": summary}
