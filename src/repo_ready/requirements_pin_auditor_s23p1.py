"""Audit pip requirements files for exact ``==`` pins and ``--hash`` digests.

:func:`parseRequirementLine` parses one logical requirements line into a
:class:`Requirement` (or ``None`` for blank, comment and global option lines)
and raises :class:`ValueError` for malformed input.

:func:`auditRequirementPins` scans a whole requirements file and reports one
finding per problem with one rule:

- ``invalid_requirement``: the line cannot be parsed;
- ``unpinned``: there is no version specifier at all, or the requirement is
  an editable install or direct URL reference that cannot be pinned;
- ``inexact_pin``: the specifier is not a single exact ``==`` pin (ranges,
  ``~=``, ``===``, wildcards such as ``==1.*`` or several specifiers);
- ``invalid_hash``: a ``--hash`` value is not ``sha256``, ``sha384`` or
  ``sha512`` followed by a hex digest of the matching length;
- ``missing_hash``: hash-checking mode is on but the requirement has no
  ``--hash``. Like pip, the mode is on when ``requireHashes`` is true, the
  file contains ``--require-hashes`` or any requirement carries a hash.

Backslash continuations, ``#`` comments, extras and environment markers are
handled. Only the Python standard library is used and findings are sorted by
line and rule, so results are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = ["HASH_LENGTHS", "RULES", "PinFinding", "Requirement", "auditRequirementPins", "parseRequirementLine"]

# Rule identifiers in the order findings on one line are reported.
RULES = ("invalid_requirement", "unpinned", "inexact_pin", "invalid_hash", "missing_hash")

# Hash algorithms pip accepts and the hex digest length of each.
HASH_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

# Global options that apply to the whole file rather than one requirement.
_GLOBAL_OPTIONS = frozenset(
    {
        "-r", "--requirement", "-c", "--constraint", "-i", "--index-url", "--extra-index-url",
        "--no-index", "-f", "--find-links", "--pre", "--prefer-binary", "--trusted-host",
        "--no-binary", "--only-binary", "--use-feature", "--require-hashes",
    }
)  # fmt: skip
_EDITABLE_OPTIONS = ("-e", "--editable")

_COMMENT = re.compile(r"(^|\s+)#.*$")
_HASH_OPTION = re.compile(r"(?:^|\s)--hash(?:=|\s+)(\S*)")
_REQUIREMENT = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*"
    r"(?:\[(?P<extras>[^\]]*)\])?\s*(?P<rest>.*)"
)
_EXTRA = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_SPECIFIER = re.compile(r"(?P<op>===|==|!=|~=|<=|>=|<|>)\s*(?P<version>[A-Za-z0-9.*+!_-]+)")
_HASH_VALUE = re.compile(r"(?P<algorithm>[A-Za-z0-9]+):(?P<digest>[0-9A-Fa-f]+)")


@dataclass(frozen=True)
class Requirement:
    """One parsed requirement: ``specifiers`` holds ``(operator, version)`` pairs."""

    name: str
    extras: tuple[str, ...] = ()
    specifiers: tuple[tuple[str, str], ...] = ()
    hashes: tuple[str, ...] = ()
    marker: str = ""
    url: str = ""
    editable: bool = False

    @property
    def pinned_version(self) -> str | None:
        """Return the version of a single exact ``==`` pin, else ``None``."""
        if len(self.specifiers) != 1:
            return None
        operator, version = self.specifiers[0]
        return version if operator == "==" and "*" not in version else None


@dataclass(frozen=True)
class PinFinding:
    """One problem with a requirement: ``line`` is the 1-based first physical line."""

    line: int
    requirement: str
    rule: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_specifiers(text: str) -> tuple[tuple[str, str], ...]:
    text = text.strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    if not text:
        return ()
    specifiers = []
    for part in text.split(","):
        match = _SPECIFIER.fullmatch(part.strip())
        if not match:
            raise ValueError(f"invalid version specifier {part.strip()!r}")
        specifiers.append((match.group("op"), match.group("version")))
    return tuple(specifiers)


def parseRequirementLine(line: str) -> Requirement | None:
    """Parse one logical requirements line (continuations already joined).

    Returns ``None`` for blank lines, comments and global option lines such as
    ``-r other.txt`` or ``--index-url``.

    Raises:
        TypeError: When ``line`` is not a string.
        ValueError: When the line is not a valid requirement.
    """
    if not isinstance(line, str):
        raise TypeError("line must be a string")
    text = _COMMENT.sub("", line).strip()
    if not text:
        return None
    first = text.split(None, 1)[0].split("=", 1)[0]
    if first in _GLOBAL_OPTIONS:
        return None
    if first in _EDITABLE_OPTIONS:
        target = text[len(first) :].lstrip(" =")
        if not target:
            raise ValueError("editable requirement has no target")
        return Requirement(name=target, url=target, editable=True)

    hashes = tuple(_HASH_OPTION.findall(text))
    text = _HASH_OPTION.sub("", text).strip()
    if text.startswith("-") or re.search(r"\s--?[A-Za-z]", text):
        raise ValueError(f"unsupported option in requirement {text!r}")
    if any(not value for value in hashes):
        raise ValueError("--hash option has no value")

    spec, _, marker = text.partition(";")
    match = _REQUIREMENT.fullmatch(spec.strip())
    if not match:
        raise ValueError(f"invalid requirement {spec.strip()!r}")
    extras_text = match.group("extras")
    extras = tuple(extra.strip() for extra in extras_text.split(",")) if extras_text is not None else ()
    if any(not _EXTRA.fullmatch(extra) for extra in extras):
        raise ValueError(f"invalid extras [{extras_text}]")
    rest = match.group("rest")
    url = ""
    specifiers: tuple[tuple[str, str], ...] = ()
    if rest.startswith("@"):
        url = rest[1:].strip()
        if not url:
            raise ValueError("direct reference has no URL")
    else:
        specifiers = _parse_specifiers(rest)
    return Requirement(match.group("name"), extras, specifiers, hashes, marker.strip(), url)


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations, keeping the first physical line number."""
    lines: list[tuple[int, str]] = []
    start, parts = 0, []
    for number, content in enumerate(text.splitlines(), start=1):
        if not parts:
            start = number
        if content.endswith("\\"):
            parts.append(content[:-1])
            continue
        parts.append(content)
        lines.append((start, " ".join(parts)))
        parts = []
    if parts:
        lines.append((start, " ".join(parts)))
    return lines


def _check_requirement(line: int, requirement: Requirement, hashMode: bool) -> list[PinFinding]:
    name = requirement.name
    findings = []
    if requirement.editable or requirement.url:
        kind = "editable install" if requirement.editable else "direct URL reference"
        findings.append(PinFinding(line, name, "unpinned", f"{name} is an {kind} and cannot be pinned with =="))
    elif not requirement.specifiers:
        findings.append(PinFinding(line, name, "unpinned", f"{name} has no version specifier"))
    elif requirement.pinned_version is None:
        spec = ",".join(op + version for op, version in requirement.specifiers)
        findings.append(PinFinding(line, name, "inexact_pin", f"{name}{spec} is not an exact == pin"))
    for value in requirement.hashes:
        match = _HASH_VALUE.fullmatch(value)
        algorithm = match.group("algorithm").lower() if match else ""
        if not match or HASH_LENGTHS.get(algorithm) != len(match.group("digest")):
            findings.append(PinFinding(line, name, "invalid_hash", f"{name} has an invalid hash {value!r}"))
    if hashMode and not requirement.hashes:
        findings.append(PinFinding(line, name, "missing_hash", f"{name} has no --hash digest"))
    return findings


def auditRequirementPins(requirementsText: str, *, requireHashes: bool = False) -> dict:
    """Audit every requirement in the requirements file ``requirementsText``.

    Returns a dict with ``findings`` (:class:`PinFinding` records sorted by
    line, ``RULES`` order and message) and ``summary`` with ``requirements``
    (requirements parsed), ``pinned`` (exact ``==`` pins), ``hashed`` (those
    carrying at least one ``--hash``), ``hash_mode``, ``findings`` and ``ok``
    (true when there is no finding).

    Raises:
        TypeError: When ``requirementsText`` is not a string or
            ``requireHashes`` is not a bool.
    """
    if not isinstance(requirementsText, str):
        raise TypeError("requirementsText must be a string")
    if not isinstance(requireHashes, bool):
        raise TypeError("requireHashes must be a bool")
    parsed: list[tuple[int, Requirement]] = []
    findings: list[PinFinding] = []
    hashMode = requireHashes
    for line, content in _logical_lines(requirementsText):
        if _COMMENT.sub("", content).split()[:1] == ["--require-hashes"]:
            hashMode = True
        try:
            requirement = parseRequirementLine(content)
        except ValueError as error:
            findings.append(PinFinding(line, content.strip(), "invalid_requirement", str(error)))
            continue
        if requirement is not None:
            parsed.append((line, requirement))
    hashMode = hashMode or any(requirement.hashes for _, requirement in parsed)
    for line, requirement in parsed:
        findings.extend(_check_requirement(line, requirement, hashMode))
    findings.sort(key=lambda f: (f.line, _RULE_ORDER[f.rule], f.message))
    summary = {
        "requirements": len(parsed),
        "pinned": sum(requirement.pinned_version is not None for _, requirement in parsed),
        "hashed": sum(bool(requirement.hashes) for _, requirement in parsed),
        "hash_mode": hashMode,
        "findings": len(findings),
        "ok": not findings,
    }
    return {"findings": findings, "summary": summary}
