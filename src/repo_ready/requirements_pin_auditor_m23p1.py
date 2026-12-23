"""Audit pip requirements files for exact ``==`` version pins and ``--hash`` digests.

:func:`parseRequirementLine` parses one requirement line into a
:class:`ParsedRequirement` (name, extras, version specifiers, environment
marker, ``--hash`` digests and whether it is a direct reference). Blank lines,
comments and pip option lines (``-r``, ``-c``, ``-e``, ``--index-url`` and so
on) are not requirements and yield ``None``.

:func:`auditRequirementsPins` checks every requirement of a whole file and
reports each one that is not an exact pin with one rule:

- ``unpinned``: there is no version specifier at all (``flask``);
- ``unpinned_specifier``: the specifier is a range or a single non-``==``
  clause (``django>=4.2``, ``x~=1.4``, ``z==1.0,<2``, ``w===1.0``);
- ``wildcard_pin``: the ``==`` version contains a wildcard (``y==1.*``);
- ``direct_reference``: the requirement names a URL or path instead of a
  version (``pkg @ https://...``, ``./local``);
- ``invalid_requirement``: the line is malformed, including an invalid name,
  an empty specifier or marker, or a malformed ``--hash`` digest;
- ``missing_hash``: an exact pin without any ``--hash`` digest, reported only
  when ``requireHashes`` is true (hashes are otherwise optional).

Continuation lines ending in a backslash are joined to the line that starts
them, and inline ``#`` comments are removed. Only the Python standard library
is used and findings are sorted by line and rule, so results are deterministic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = ["RULES", "ParsedRequirement", "PinFinding", "auditRequirementsPins", "parseRequirementLine"]

ERROR = "error"

# Rule identifiers in the order findings on one line are reported.
RULES = (
    "unpinned",
    "unpinned_specifier",
    "wildcard_pin",
    "direct_reference",
    "invalid_requirement",
    "missing_hash",
)

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_NAME_PREFIX = re.compile(r"[^\s\[<>=!~,]+")
_EXTRAS = re.compile(r"\[([A-Za-z0-9._-]+(?:\s*,\s*[A-Za-z0-9._-]+)*)\]")
_CLAUSE = re.compile(r"(===|==|!=|~=|>=|<=|>|<)\s*([^\s,]+)")
_VERSION = re.compile(r"[A-Za-z0-9*][A-Za-z0-9.+!_*-]*")
_HASH_OPTION = re.compile(r"(?:^|\s)--hash(?:=|\s+)")
_HASH_VALUE = re.compile(r"--hash(?:=|\s+)(\S+)")
_HEX = re.compile(r"[0-9a-fA-F]+")
_COMMENT = re.compile(r"(?:^|\s)#.*$")

# Digest algorithms pip accepts, with the hex length each one must have.
_HASH_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}


@dataclass(frozen=True)
class ParsedRequirement:
    """One parsed requirement line.

    ``specifiers`` holds ``(operator, version)`` pairs; ``hashes`` holds the
    validated ``algorithm:hexdigest`` strings in the order written.
    """

    name: str
    extras: tuple[str, ...]
    specifiers: tuple[tuple[str, str], ...]
    marker: str
    hashes: tuple[str, ...]
    direct: bool

    def is_exact_pin(self) -> bool:
        """Return true for a single ``==`` specifier without a wildcard."""
        if self.direct or len(self.specifiers) != 1:
            return False
        operator, version = self.specifiers[0]
        return operator == "==" and "*" not in version


@dataclass(frozen=True)
class PinFinding:
    """One requirement that is not an exact pin or is otherwise rejected: ``line`` is 1-based."""

    line: int
    requirement: str
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_hash(token: str) -> str:
    algorithm, _, digest = token.partition(":")
    length = _HASH_LENGTHS.get(algorithm)
    if length is None or len(digest) != length or not _HEX.fullmatch(digest):
        raise ValueError(f"malformed --hash digest {token!r}")
    return token


def _parse_specifiers(rest: str) -> tuple[tuple[str, str], ...]:
    specifiers = []
    for clause in rest.split(","):
        match = _CLAUSE.fullmatch(clause.strip())
        if not match:
            raise ValueError(f"malformed version specifier {clause.strip()!r}")
        operator, version = match.group(1), match.group(2)
        if not _VERSION.fullmatch(version):
            raise ValueError(f"malformed version {version!r}")
        specifiers.append((operator, version))
    return tuple(specifiers)


def parseRequirementLine(line: str) -> ParsedRequirement | None:
    """Parse one pip requirements line.

    Returns ``None`` for blank lines, comments and option lines (anything
    starting with ``-``). Raises:
        TypeError: When ``line`` is not a string.
        ValueError: When the requirement, its specifiers, its marker or its
            ``--hash`` digests are malformed.
    """
    if not isinstance(line, str):
        raise TypeError("line must be a string")
    body = _COMMENT.sub("", line).strip()
    if not body or body.startswith("-"):
        return None

    hashes: tuple[str, ...] = ()
    hash_start = _HASH_OPTION.search(body)
    if hash_start:
        hashes = tuple(_validate_hash(token) for token in _HASH_VALUE.findall(body[hash_start.start():]))
        body = body[: hash_start.start()].strip()

    marker = ""
    if ";" in body:
        body, marker = (part.strip() for part in body.split(";", 1))
        if not marker:
            raise ValueError("empty environment marker after ';'")
    if not body:
        raise ValueError("requirement has no name")

    if "@" in body:
        name = body.split("@", 1)[0].strip()
        if not _NAME.fullmatch(name):
            raise ValueError(f"invalid package name before '@' in {body!r}")
        return ParsedRequirement(name, (), (), marker, hashes, direct=True)
    if "/" in body or "\\" in body:
        return ParsedRequirement(body, (), (), marker, hashes, direct=True)

    prefix = _NAME_PREFIX.match(body)
    if not prefix or not _NAME.fullmatch(prefix.group(0)):
        raise ValueError(f"invalid package name in {body!r}")
    name = prefix.group(0)
    rest = body[prefix.end():].strip()

    extras: tuple[str, ...] = ()
    if rest.startswith("["):
        extras_match = _EXTRAS.match(rest)
        if not extras_match:
            raise ValueError(f"malformed extras in {body!r}")
        extras = tuple(part.strip() for part in extras_match.group(1).split(","))
        rest = rest[extras_match.end():].strip()

    specifiers = _parse_specifiers(rest) if rest else ()
    return ParsedRequirement(name, extras, specifiers, marker, hashes, direct=False)


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations; return ``(first_line_number, text)`` pairs."""
    lines: list[tuple[int, str]] = []
    pending: list[str] = []
    start = 0
    for number, physical in enumerate(text.splitlines(), start=1):
        if not pending:
            start = number
        stripped = physical.rstrip()
        if stripped.endswith("\\"):
            pending.append(stripped[:-1])
            continue
        pending.append(physical)
        lines.append((start, " ".join(pending)))
        pending = []
    if pending:
        lines.append((start, " ".join(pending)))
    return lines


def _classify(parsed: ParsedRequirement, requireHashes: bool) -> tuple[str | None, str]:
    """Return ``(rule, message)`` for a parsed requirement; ``rule`` is None when it passes."""
    if parsed.direct:
        return "direct_reference", f"{parsed.name} is a direct reference, not an exact == pin"
    if not parsed.specifiers:
        return "unpinned", f"{parsed.name} has no version specifier"
    if len(parsed.specifiers) == 1 and parsed.specifiers[0][0] == "==":
        version = parsed.specifiers[0][1]
        if "*" in version:
            return "wildcard_pin", f"{parsed.name} pins the wildcard version =={version}"
    elif not parsed.is_exact_pin():
        spec = ",".join(f"{operator}{version}" for operator, version in parsed.specifiers)
        return "unpinned_specifier", f"{parsed.name} uses the range specifier {spec!r}, not =="
    if requireHashes and not parsed.hashes:
        return "missing_hash", f"{parsed.name}=={parsed.specifiers[0][1]} has no --hash digest"
    return None, ""


def auditRequirementsPins(requirementsText: str, requireHashes: bool = False) -> dict:
    """Audit the pip requirements in ``requirementsText``.

    Returns a dict with ``findings`` (:class:`PinFinding` records sorted by
    line and ``RULES`` order) and ``summary`` with ``requirements`` (lines
    that are requirements), ``pinned`` (exact ``==`` pins without wildcard),
    ``hashed`` (requirements carrying at least one ``--hash``), ``findings``
    and ``ok`` (true when there are no findings).

    Raises:
        TypeError: When ``requirementsText`` is not a string or
            ``requireHashes`` is not a bool.
    """
    if not isinstance(requirementsText, str):
        raise TypeError("requirementsText must be a string")
    if not isinstance(requireHashes, bool):
        raise TypeError("requireHashes must be a bool")

    findings: list[PinFinding] = []
    requirements = pinned = hashed = 0
    for number, raw in _logical_lines(requirementsText):
        text = _COMMENT.sub("", raw).strip()
        try:
            parsed = parseRequirementLine(raw)
        except ValueError as exc:
            requirements += 1
            findings.append(PinFinding(number, text, "invalid_requirement", ERROR, str(exc)))
            continue
        if parsed is None:
            continue
        requirements += 1
        if parsed.hashes:
            hashed += 1
        if parsed.is_exact_pin():
            pinned += 1
        rule, message = _classify(parsed, requireHashes)
        if rule is not None:
            findings.append(PinFinding(number, text, rule, ERROR, message))

    findings.sort(key=lambda f: (f.line, _RULE_ORDER[f.rule]))
    summary: dict[str, object] = {
        "requirements": requirements,
        "pinned": pinned,
        "hashed": hashed,
        "findings": len(findings),
        "ok": not findings,
    }
    return {"findings": findings, "summary": summary}
