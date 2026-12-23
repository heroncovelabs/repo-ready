"""Audit pip requirements text for exact ``==`` version pins and ``--hash`` digests.

:func:`auditRequirementsPins` parses the text of one pip requirements file and
reports every requirement that is not pinned exactly, with these rules:

- ``invalid_requirement`` (error): the line cannot be parsed as a requirement,
  or it carries an option other than ``--hash``;
- ``unpinned`` (error): the requirement has no version, uses an operator other
  than a single ``==`` clause (``>=``, ``~=``, ``!=``, ``===``, a range) or is a
  direct URL reference (``name @ url``);
- ``wildcard_pin`` (error): the pin is a prefix match such as ``==1.*``;
- ``invalid_hash`` (error): a ``--hash`` option is not ``sha256``, ``sha384`` or
  ``sha512`` followed by a hex digest of the matching length.

Hashes are optional, so a requirement without ``--hash`` is not reported; a
``--hash`` that is present is always checked. Comment lines, blank lines,
backslash continuations and environment markers (``; python_version < "3.8"``)
are handled. Option lines such as ``-r base.txt``, ``-e .`` or
``--index-url ...`` are not requirements and are skipped.

Only the Python standard library is used. Findings are sorted by line and rule,
so results are fully deterministic. A non-``str`` argument raises
:class:`TypeError`.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = ["RULES", "RequirementFinding", "auditRequirementsPins"]

INVALID_REQUIREMENT = "invalid_requirement"
UNPINNED = "unpinned"
WILDCARD_PIN = "wildcard_pin"
INVALID_HASH = "invalid_hash"

# Rule identifiers in the order findings on one line are reported.
RULES = (INVALID_REQUIREMENT, UNPINNED, WILDCARD_PIN, INVALID_HASH)

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

# Hex digest length expected for each supported hash algorithm.
_HASH_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}

_COMMENT = re.compile(r"(^|\s)#.*$")
_OPTIONS_START = re.compile(r"\s--")
_REQUIREMENT = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*(?P<spec>.*)"
)
_CLAUSE = re.compile(r"(?P<op>===|==|~=|!=|<=|>=|<|>)\s*(?P<version>\S+)")
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+!-]*")
_HASH = re.compile(r"--hash=(?P<algo>[A-Za-z0-9]+):(?P<digest>\S*)")


@dataclass(frozen=True)
class RequirementFinding:
    """One problem in a requirements line: ``line`` is 1-based."""

    line: int
    rule: str
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return the finding as a plain dictionary."""
        return asdict(self)


def auditRequirementsPins(text: str) -> list[RequirementFinding]:
    """Return findings for every requirement in ``text`` that is not exactly pinned.

    Raises :class:`TypeError` when ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    findings: list[RequirementFinding] = []
    for line, body in _logical_lines(text):
        if body.startswith("-") and not body.startswith("--hash"):
            continue  # option line such as -r, -e or --index-url: not a requirement
        findings.extend(_audit_requirement(line, body))
    findings.sort(key=lambda f: (f.line, _RULE_ORDER[f.rule], f.message))
    return findings


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Return ``(first_line_number, text)`` for each non-empty logical line."""
    lines: list[tuple[int, str]] = []
    pending: str | None = None
    start = 0
    for number, raw in enumerate(text.splitlines(), 1):
        stripped = _COMMENT.sub("", raw).rstrip()
        if pending is None:
            start = number
            pending = ""
        if stripped.endswith("\\"):
            pending += stripped[:-1] + " "
            continue
        pending += stripped
        if pending.strip():
            lines.append((start, pending.strip()))
        pending = None
    if pending is not None and pending.strip():
        lines.append((start, pending.strip()))
    return lines


def _audit_requirement(line: int, body: str) -> list[RequirementFinding]:
    """Check one logical requirement line and return its findings."""
    findings: list[RequirementFinding] = []
    head, options = _split_options(body)
    requirement = head.partition(";")[0].strip()

    for option in options:
        if not _HASH.fullmatch(option):
            findings.append(
                RequirementFinding(line, INVALID_REQUIREMENT, f"unsupported option {option!r}")
            )
            continue
        findings.extend(_check_hash(line, option))

    match = _REQUIREMENT.fullmatch(requirement)
    if not requirement or match is None:
        findings.append(
            RequirementFinding(line, INVALID_REQUIREMENT, f"cannot parse requirement {requirement!r}")
        )
        return findings

    name = match.group("name")
    spec = match.group("spec").strip()
    if spec.startswith("@"):
        findings.append(RequirementFinding(line, UNPINNED, f"{name} is a direct reference, not =="))
        return findings

    clauses = [clause.strip() for clause in spec.split(",")] if spec else []
    if not clauses:
        findings.append(RequirementFinding(line, UNPINNED, f"{name} has no version pin"))
        return findings

    parsed: list[re.Match[str]] = []
    for clause in clauses:
        found = _CLAUSE.fullmatch(clause)
        if found is None:
            findings.append(
                RequirementFinding(line, INVALID_REQUIREMENT, f"cannot parse specifier {clause!r}")
            )
            return findings
        parsed.append(found)

    if len(parsed) != 1 or parsed[0].group("op") != "==":
        findings.append(RequirementFinding(line, UNPINNED, f"{name} is not pinned with =="))
        return findings

    version = parsed[0].group("version")
    if "*" in version:
        findings.append(RequirementFinding(line, WILDCARD_PIN, f"{name}=={version} is a wildcard pin"))
    elif not _VERSION.fullmatch(version):
        findings.append(RequirementFinding(line, INVALID_REQUIREMENT, f"invalid version {version!r}"))
    return findings


def _split_options(body: str) -> tuple[str, list[str]]:
    """Split ``body`` into the requirement part and its trailing ``--`` options."""
    found = _OPTIONS_START.search(body)
    if found is None:
        return body, []
    return body[: found.start()], body[found.start() :].split()


def _check_hash(line: int, option: str) -> list[RequirementFinding]:
    """Check one ``--hash=algo:digest`` option."""
    match = _HASH.fullmatch(option)
    if match is None:  # pragma: no cover - callers pass only matching options
        return [RequirementFinding(line, INVALID_HASH, f"malformed hash {option!r}")]
    algo = match.group("algo").lower()
    digest = match.group("digest")
    expected = _HASH_LENGTHS.get(algo)
    if expected is None:
        return [RequirementFinding(line, INVALID_HASH, f"unsupported hash algorithm {algo!r}")]
    if len(digest) != expected or not re.fullmatch(r"[0-9a-fA-F]+", digest):
        return [RequirementFinding(line, INVALID_HASH, f"invalid {algo} digest length or characters")]
    return []
