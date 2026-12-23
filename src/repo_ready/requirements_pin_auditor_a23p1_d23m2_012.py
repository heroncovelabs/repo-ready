"""Audit pip requirements text for exact ``==`` pins and well-formed hashes.

:func:`audit_requirement_pins` parses the text of one requirements file and
reports every line that is not pinned to one exact version, with these rules:

- ``unpinned``: no version, any operator other than ``==`` (including
  ``===``), a wildcard, several clauses, an editable, a URL, a path or a
  ``name @ url`` direct reference;
- ``invalid_version``: the ``==`` pin is not a PEP 440 version;
- ``invalid_hash``: a ``--hash`` is not ``sha256``, ``sha384`` or ``sha512``
  followed by ``:`` and a hex digest of the matching length;
- ``invalid_requirement``: the name, extras or environment marker cannot be
  parsed;
- ``invalid_option``: an unknown or malformed option;
- ``unverified_include``: ``-r``/``-c`` pulls in a file that is not audited here.

``--hash`` is optional: digests are only checked when present, and are not
compared with any artifact. Environment markers are recorded, not evaluated.
Continuations and comments are handled the way pip handles them. Messages name
packages but never echo raw lines, URLs or option values, which may carry
credentials. No file, subprocess or network access is performed.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import asdict, dataclass

__all__ = ["RULES", "PinFinding", "PinnedRequirement", "audit_requirement_pins"]

UNPINNED = "unpinned"
INVALID_VERSION = "invalid_version"
INVALID_HASH = "invalid_hash"
INVALID_REQUIREMENT = "invalid_requirement"
INVALID_OPTION = "invalid_option"
UNVERIFIED_INCLUDE = "unverified_include"

# Rule identifiers in the order findings on one line are reported.
RULES = (INVALID_REQUIREMENT, UNPINNED, INVALID_VERSION, INVALID_HASH, INVALID_OPTION, UNVERIFIED_INCLUDE)

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_DIGEST_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}

# Options pip accepts on their own line that do not add requirements.
_GLOBAL_FLAGS = frozenset({"--no-index", "--prefer-binary", "--require-hashes", "--pre"})
_GLOBAL_VALUE_OPTIONS = frozenset(
    {
        "-i",
        "--index-url",
        "--extra-index-url",
        "-f",
        "--find-links",
        "--no-binary",
        "--only-binary",
        "--trusted-host",
        "--use-feature",
    }
)
_INCLUDE_OPTIONS = frozenset({"-r", "--requirement", "-c", "--constraint"})
_EDITABLE_OPTIONS = frozenset({"-e", "--editable"})
# Options pip accepts after a requirement, besides ``--hash``.
_REQUIREMENT_VALUE_OPTIONS = frozenset({"-C", "--config-settings", "--global-option"})

_COMMENT = re.compile(r"(^|\s+)#.*$")
_IDENTIFIER = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_NAME = re.compile(_IDENTIFIER)
_EXTRAS = re.compile(rf"\s*\[\s*(?:{_IDENTIFIER}(?:\s*,\s*{_IDENTIFIER})*\s*)?\]")
_PIN = re.compile(r"==(?!=)\s*([^\s,*;<>=~()]+)")
_VERSION = re.compile(
    r"v?(?:\d+!)?\d+(?:\.\d+)*"
    r"(?:[-_.]?(?:alpha|beta|preview|pre|rc|a|b|c)[-_.]?\d*)?"
    r"(?:-\d+|[-_.]?(?:post|rev|r)[-_.]?\d*)?"
    r"(?:[-_.]?dev[-_.]?\d*)?"
    r"(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PinnedRequirement:
    """A requirement pinned with ``==``.

    ``line`` is the 1-based first physical line, ``name`` is PEP 503 normalized
    and ``hashes`` holds only the well-formed ``algorithm:digest`` values, with
    the digest lowercased.
    """

    line: int
    name: str
    version: str
    extras: tuple[str, ...]
    marker: str
    hashes: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PinFinding:
    """One problem: ``line`` is 1-based and ``name`` is empty when unknown."""

    line: int
    name: str
    rule: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join continuations like pip, strip comments and keep each start line."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = number
        is_comment = _COMMENT.match(raw) is not None
        if raw.endswith("\\") and not is_comment:
            buffer.append(raw.strip("\\"))
            continue
        # A comment line ends a continuation; the space keeps it a comment.
        buffer.append(f" {raw}" if is_comment else raw)
        lines.append((start, "".join(buffer)))
        buffer = []
    if buffer:
        lines.append((start, "".join(buffer)))
    stripped = ((number, _COMMENT.sub("", line).strip()) for number, line in lines)
    return [(number, line) for number, line in stripped if line]


def _split_option(token: str) -> tuple[str, str | None]:
    """Split ``--name=value`` or ``-xvalue`` into the option and attached value."""
    if token.startswith("--"):
        name, separator, value = token.partition("=")
        return name, value if separator else None
    return token[:2], token[2:] or None


def _option_line(number: int, line: str) -> PinFinding | None:
    """Check a line that starts with an option."""
    tokens = line.split()
    name, value = _split_option(tokens[0])
    if name in _EDITABLE_OPTIONS:
        return PinFinding(number, "", UNPINNED, "editable requirement is not pinned")
    if name in _INCLUDE_OPTIONS:
        return PinFinding(number, "", UNVERIFIED_INCLUDE, "included requirements file is not audited")
    index = 0
    while index < len(tokens):
        name, value = _split_option(tokens[index])
        index += 1
        if name in _GLOBAL_FLAGS and value is None:
            continue
        if name in _GLOBAL_VALUE_OPTIONS:
            if value is None and index < len(tokens) and not tokens[index].startswith("-"):
                index += 1
                continue
            if value:
                continue
        return PinFinding(number, "", INVALID_OPTION, "unknown or malformed option line")
    return None


def _parse_options(number: int, name: str, text: str) -> tuple[list[str], list[PinFinding]]:
    """Return the valid hashes and the problems in the options after a requirement."""
    hashes: list[str] = []
    findings: list[PinFinding] = []
    try:
        tokens = shlex.split(text)
    except ValueError:
        return hashes, [PinFinding(number, name, INVALID_OPTION, f"{name} has unbalanced quoting in its options")]
    index = 0
    while index < len(tokens):
        option, value = _split_option(tokens[index])
        index += 1
        if value is None and index < len(tokens) and not tokens[index].startswith("-"):
            value = tokens[index]
            index += 1
        if option == "--hash":
            algorithm, _, digest = (value or "").partition(":")
            length = _DIGEST_LENGTHS.get(algorithm)
            if length and len(digest) == length and re.fullmatch(r"[0-9a-fA-F]+", digest):
                hashes.append(f"{algorithm}:{digest.lower()}")
            else:
                findings.append(PinFinding(number, name, INVALID_HASH, f"{name} has a malformed --hash digest"))
        elif option not in _REQUIREMENT_VALUE_OPTIONS or not value:
            findings.append(PinFinding(number, name, INVALID_OPTION, f"{name} has an unknown or malformed option"))
    return hashes, findings


def _requirement_line(number: int, line: str) -> tuple[PinnedRequirement | None, list[PinFinding]]:
    """Parse one requirement and its trailing options."""
    option = re.search(r"\s-", line)
    requirement = line[: option.start()].strip() if option else line
    options = line[option.start() :] if option else ""

    first = requirement.split()[0]
    if "://" in first or first.startswith((".", "/")):
        return None, [PinFinding(number, "", UNPINNED, "URL or path requirement is not pinned")]
    match = _NAME.match(requirement)
    if not match:
        return None, [PinFinding(number, "", INVALID_REQUIREMENT, "requirement has no valid package name")]
    name = re.sub(r"[-_.]+", "-", match.group()).lower()
    hashes, findings = _parse_options(number, name, options)

    rest, separator, marker = requirement[match.end() :].partition(";")
    extras: tuple[str, ...] = ()
    extras_match = _EXTRAS.match(rest)
    if extras_match:
        found = _NAME.findall(extras_match.group())
        extras = tuple(sorted({re.sub(r"[-_.]+", "-", extra).lower() for extra in found}))
        rest = rest[extras_match.end() :]
    spec = rest.strip()
    if spec.startswith("(") and spec.endswith(")"):
        spec = spec[1:-1].strip()

    def reject(rule: str, message: str) -> tuple[None, list[PinFinding]]:
        return None, [*findings, PinFinding(number, name, rule, f"{name} {message}")]

    if spec.startswith("@"):
        return reject(UNPINNED, "is a direct reference, not an == pin")
    if spec and not spec.startswith(("=", "<", ">", "!", "~")):
        return reject(INVALID_REQUIREMENT, "has text that is not a version specifier")
    if separator and not marker.strip():
        return reject(INVALID_REQUIREMENT, "has an empty environment marker")
    pin = _PIN.fullmatch(spec)
    if not pin:
        return reject(UNPINNED, "is not pinned to one exact version with ==")
    version = pin.group(1)
    if not _VERSION.fullmatch(version):
        return reject(INVALID_VERSION, "is pinned to an invalid version")
    pinned = PinnedRequirement(number, name, version, extras, marker.strip(), tuple(hashes))
    return pinned, findings


def audit_requirement_pins(requirements_text: str) -> dict:
    """Audit the pins and hashes in the requirements file ``requirements_text``.

    Returns a dict with ``requirements`` (:class:`PinnedRequirement` records in
    file order, including ones with a bad hash or option), ``findings``
    (:class:`PinFinding` records sorted by line, ``RULES`` order and message)
    and ``summary`` with ``pinned``, ``hashed`` (pinned with at least one valid
    hash), ``findings`` and ``ok`` (true when there is no finding).

    Raises:
        TypeError: When ``requirements_text`` is not a string.
    """
    if not isinstance(requirements_text, str):
        raise TypeError("requirements_text must be a string")
    requirements: list[PinnedRequirement] = []
    findings: list[PinFinding] = []
    for number, line in _logical_lines(requirements_text.removeprefix("\ufeff")):
        if line.startswith("-"):
            finding = _option_line(number, line)
            if finding:
                findings.append(finding)
            continue
        pinned, problems = _requirement_line(number, line)
        if pinned:
            requirements.append(pinned)
        findings.extend(problems)
    findings.sort(key=lambda f: (f.line, _RULE_ORDER[f.rule], f.message))
    summary = {
        "pinned": len(requirements),
        "hashed": sum(bool(item.hashes) for item in requirements),
        "findings": len(findings),
        "ok": not findings,
    }
    return {"requirements": requirements, "findings": findings, "summary": summary}
