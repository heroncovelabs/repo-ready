"""Audit pip requirements files for exact ``==`` pins and well-formed hashes.

:func:`parse_requirement_line` parses one logical requirements line
(``name[extras] specifiers ; marker --hash=algo:digest ...``) into a
:class:`Requirement`, returning ``None`` for blank, comment and global option
lines and raising :class:`RequirementParseError` for malformed input.

:func:`audit_requirements` parses the text of a whole requirements file
(joining ``\\`` continuations and stripping ``#`` comments like pip does) and
reports each problem as a :class:`PinFinding` with one rule:

- ``malformed``: the line cannot be parsed;
- ``editable``: an ``-e``/``--editable`` install, which cannot be pinned;
- ``direct_reference``: a ``name @ url`` requirement instead of a version pin;
- ``unpinned``: no version specifier at all;
- ``inexact_pin``: anything other than a single ``==`` specifier
  (``>=``, ``~=``, ``===``, ranges, ...);
- ``wildcard_pin``: an ``==`` pin with a wildcard such as ``==1.2.*``;
- ``invalid_version``: the pinned version is not a PEP 440 version;
- ``invalid_hash``: a ``--hash`` value is not ``sha256``/``sha384``/``sha512``
  followed by a hex digest of the matching length;
- ``missing_hash``: hash-checking mode is active but the requirement has no
  ``--hash``;
- ``duplicate_requirement``: the same (PEP 503 normalized) project appears
  more than once under the same environment marker.

Hash-checking mode is active, as in pip, when ``require_hashes=True`` is
passed, the file contains ``--require-hashes``, or any requirement carries a
``--hash``. Only the Python standard library is used and findings are sorted
by line and rule, so results are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = [
    "HASH_ALGORITHMS",
    "RULES",
    "AuditReport",
    "PinFinding",
    "Requirement",
    "RequirementParseError",
    "audit_requirements",
    "normalize_name",
    "parse_requirement_line",
]

# Rule identifiers in the order findings on one line are reported.
RULES = (
    "malformed",
    "editable",
    "direct_reference",
    "unpinned",
    "inexact_pin",
    "wildcard_pin",
    "invalid_version",
    "invalid_hash",
    "missing_hash",
    "duplicate_requirement",
)

# Hash algorithms pip accepts, mapped to their hex digest length.
HASH_ALGORITHMS = {"sha256": 64, "sha384": 96, "sha512": 128}

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

# Global options that may appear on their own line and do not affect pinning.
_GLOBAL_OPTIONS = frozenset(
    {
        "-r",
        "--requirement",
        "-c",
        "--constraint",
        "-i",
        "--index-url",
        "--extra-index-url",
        "--no-index",
        "-f",
        "--find-links",
        "--trusted-host",
        "--no-binary",
        "--only-binary",
        "--prefer-binary",
        "--pre",
        "--use-feature",
    }
)
_REQUIRE_HASHES = "--require-hashes"
_EDITABLE_OPTIONS = frozenset({"-e", "--editable"})
# Per-requirement options other than ``--hash`` that pip accepts.
_PER_REQUIREMENT_OPTIONS = frozenset({"--global-option", "--config-settings"})

_COMMENT = re.compile(r"(^|\s+)#.*$")
_OPTION_START = re.compile(r"\s--?[A-Za-z]")
_NAME = re.compile(r"([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[([^\]]*)\])?\s*(.*)", re.DOTALL)
_EXTRA = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_SPECIFIER = re.compile(r"(===|==|~=|!=|<=|>=|<|>)\s*([^\s,;]+)")
_VERSION = re.compile(
    r"""
    v?(?:\d+!)?\d+(?:\.\d+)*
    (?:[-_.]?(?:a|b|c|rc|alpha|beta|pre|preview)[-_.]?\d*)?
    (?:-\d+|[-_.]?(?:post|rev|r)[-_.]?\d*)?
    (?:[-_.]?dev[-_.]?\d*)?
    (?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?
    """,
    re.VERBOSE | re.IGNORECASE,
)
_HEX = re.compile(r"[0-9a-fA-F]+")


class RequirementParseError(ValueError):
    """Raised when a requirements line cannot be parsed."""


@dataclass(frozen=True)
class Requirement:
    """One parsed requirement; ``specifiers`` holds ``(operator, version)`` pairs."""

    name: str
    normalized_name: str
    extras: tuple[str, ...] = ()
    specifiers: tuple[tuple[str, str], ...] = ()
    url: str | None = None
    marker: str | None = None
    hashes: tuple[str, ...] = ()

    @property
    def pinned_version(self) -> str | None:
        """Return the version of a single ``==`` specifier, else ``None``."""
        if len(self.specifiers) == 1 and self.specifiers[0][0] == "==":
            return self.specifiers[0][1]
        return None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PinFinding:
    """One problem found in a requirements file: ``line`` is 1-based."""

    line: int
    rule: str
    requirement: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AuditReport:
    """Parsed requirements with their 1-based line numbers and sorted findings."""

    requirements: tuple[tuple[int, Requirement], ...]
    findings: tuple[PinFinding, ...]
    hashes_required: bool

    @property
    def ok(self) -> bool:
        return not self.findings

    def to_dict(self) -> dict:
        return {
            "requirements": [{"line": line, **req.to_dict()} for line, req in self.requirements],
            "findings": [finding.to_dict() for finding in self.findings],
            "hashes_required": self.hashes_required,
            "ok": self.ok,
        }


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a project name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _strip_comment(line: str) -> str:
    return _COMMENT.sub("", line).strip()


def _parse_options(text: str) -> tuple[str, ...]:
    """Return the ``--hash`` values from per-requirement options."""
    tokens = text.split()
    hashes: list[str] = []
    index = 0
    while index < len(tokens):
        option, sep, value = tokens[index].partition("=")
        index += 1
        if option not in _PER_REQUIREMENT_OPTIONS and option != "--hash":
            raise RequirementParseError(f"unsupported per-requirement option {option!r}")
        if not sep:
            if index >= len(tokens) or tokens[index].startswith("-"):
                raise RequirementParseError(f"option {option!r} requires a value")
            value = tokens[index]
            index += 1
        if not value:
            raise RequirementParseError(f"option {option!r} requires a value")
        if option == "--hash":
            hashes.append(value)
    return tuple(hashes)


def _parse_specifiers(text: str) -> tuple[tuple[str, str], ...]:
    if not text:
        return ()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    specifiers = []
    for part in text.split(","):
        match = _SPECIFIER.fullmatch(part.strip())
        if match is None:
            raise RequirementParseError(f"invalid version specifier {part.strip()!r}")
        specifiers.append((match.group(1), match.group(2)))
    return tuple(specifiers)


def parse_requirement_line(line: str) -> Requirement | None:
    """Parse one logical requirements line.

    Returns ``None`` for blank lines, comments and global option lines such
    as ``-r other.txt`` or ``--require-hashes``. Raises :class:`TypeError` if
    ``line`` is not a string and :class:`RequirementParseError` if it is not a
    valid requirement. Editable (``-e``) lines are rejected with
    :class:`RequirementParseError` because they are not requirement specifiers.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be a str, got {type(line).__name__}")
    text = _strip_comment(line)
    if not text:
        return None
    if text.startswith("-"):
        option = text.split(None, 1)[0].split("=", 1)[0]
        if option in _GLOBAL_OPTIONS or option == _REQUIRE_HASHES:
            return None
        if option in _EDITABLE_OPTIONS:
            raise RequirementParseError("editable requirements are not requirement specifiers")
        raise RequirementParseError(f"unknown option {option!r}")

    option_match = _OPTION_START.search(text)
    hashes: tuple[str, ...] = ()
    if option_match is not None:
        hashes = _parse_options(text[option_match.start() :])
        text = text[: option_match.start()].strip()

    text, sep, marker_text = text.partition(";")
    marker = marker_text.strip() or None
    if sep and marker is None:
        raise RequirementParseError("empty environment marker after ';'")

    match = _NAME.fullmatch(text.strip())
    if match is None:
        raise RequirementParseError(f"invalid requirement {text.strip()!r}")
    name, extras_text, rest = match.group(1), match.group(2), match.group(3).strip()

    extras: tuple[str, ...] = ()
    if extras_text is not None:
        extras = tuple(sorted({extra.strip() for extra in extras_text.split(",") if extra.strip()}))
        if any(_EXTRA.fullmatch(extra) is None for extra in extras):
            raise RequirementParseError(f"invalid extras [{extras_text}]")

    url = None
    specifiers: tuple[tuple[str, str], ...] = ()
    if rest.startswith("@"):
        url = rest[1:].strip()
        if not url:
            raise RequirementParseError(f"missing URL after '@' for {name!r}")
    else:
        specifiers = _parse_specifiers(rest)

    return Requirement(
        name=name,
        normalized_name=normalize_name(name),
        extras=extras,
        specifiers=specifiers,
        url=url,
        marker=marker,
        hashes=hashes,
    )


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join ``\\`` continuations, returning ``(first_line_number, text)`` pairs."""
    lines: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = number
        if raw.endswith("\\"):
            buffer.append(raw[:-1])
            continue
        buffer.append(raw)
        lines.append((start, " ".join(buffer)))
        buffer = []
    if buffer:
        lines.append((start, " ".join(buffer)))
    return lines


def _invalid_hash_reason(value: str) -> str | None:
    algorithm, sep, digest = value.partition(":")
    if not sep:
        return "is not in 'algorithm:digest' form"
    if algorithm not in HASH_ALGORITHMS:
        return f"uses unsupported algorithm {algorithm!r}"
    if _HEX.fullmatch(digest) is None or len(digest) != HASH_ALGORITHMS[algorithm]:
        return f"is not a {HASH_ALGORITHMS[algorithm]}-character hex {algorithm} digest"
    return None


def _pin_findings(line: int, req: Requirement) -> list[PinFinding]:
    if req.url is not None:
        return [PinFinding(line, "direct_reference", req.name, f"{req.name} uses a direct reference instead of '=='")]
    if not req.specifiers:
        return [PinFinding(line, "unpinned", req.name, f"{req.name} has no version pin")]
    version = req.pinned_version
    if version is None:
        return [PinFinding(line, "inexact_pin", req.name, f"{req.name} must be pinned with a single '=='")]
    if version.endswith(".*"):
        return [PinFinding(line, "wildcard_pin", req.name, f"{req.name}=={version} is a wildcard, not an exact pin")]
    if _VERSION.fullmatch(version) is None:
        return [PinFinding(line, "invalid_version", req.name, f"{req.name}=={version} is not a valid PEP 440 version")]
    return []


def audit_requirements(text: str, *, require_hashes: bool = False) -> AuditReport:
    """Audit the text of a requirements file for exact pins and valid hashes.

    Raises :class:`TypeError` if ``text`` is not a string or
    ``require_hashes`` is not a bool. Malformed lines are reported as
    ``malformed`` findings rather than raised.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if not isinstance(require_hashes, bool):
        raise TypeError(f"require_hashes must be a bool, got {type(require_hashes).__name__}")

    findings: list[PinFinding] = []
    requirements: list[tuple[int, Requirement]] = []
    hashes_required = require_hashes
    for line, logical in _logical_lines(text):
        stripped = _strip_comment(logical)
        first_token = stripped.split(None, 1)[0].split("=", 1)[0] if stripped else ""
        if first_token == _REQUIRE_HASHES:
            hashes_required = True
        if first_token in _EDITABLE_OPTIONS:
            findings.append(PinFinding(line, "editable", stripped, "editable installs cannot be pinned"))
            continue
        try:
            req = parse_requirement_line(logical)
        except RequirementParseError as exc:
            findings.append(PinFinding(line, "malformed", stripped, str(exc)))
            continue
        if req is not None:
            requirements.append((line, req))
            hashes_required = hashes_required or bool(req.hashes)

    # Requirements for one project under different markers are legitimate.
    first_seen: dict[tuple[str, str | None], int] = {}
    for line, req in requirements:
        findings.extend(_pin_findings(line, req))
        for value in req.hashes:
            reason = _invalid_hash_reason(value)
            if reason is not None:
                findings.append(PinFinding(line, "invalid_hash", req.name, f"hash {value!r} {reason}"))
        if hashes_required and not req.hashes:
            findings.append(PinFinding(line, "missing_hash", req.name, f"{req.name} has no --hash in hash-checking mode"))
        key = (req.normalized_name, req.marker)
        if key in first_seen:
            message = f"{req.name} is already required on line {first_seen[key]}"
            findings.append(PinFinding(line, "duplicate_requirement", req.name, message))
        else:
            first_seen[key] = line

    findings.sort(key=lambda f: (f.line, _RULE_ORDER[f.rule], f.message))
    return AuditReport(tuple(requirements), tuple(findings), hashes_required)
