"""Pure, stdlib-only audit of ``requirements.lock`` lines (variant d28a-173).

``parse_lock_lines`` turns lock-file lines into ``LockEntry`` records and
``audit_lock_lines`` summarises them as a ``LockAuditReport`` with:

- unpinned packages (no single exact ``==``/``===`` version);
- duplicate packages (the same normalised name on more than one requirement);
- hash coverage (the ratio of requirements carrying at least one ``--hash=``).

Blank lines and ``#`` comments are ignored and backslash continuations are
joined. Any other line that is not a well-formed requirement raises
``LockfileParseError`` naming its 1-based line number. Nothing is read from or
written to disk; all output ordering is deterministic.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

HASH_HEX_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}

_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")
_REQUIREMENT_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"\s*(?:\[(?P<extras>[^\]]*)\])?"
    r"\s*(?P<spec>[^;]*?)\s*(?:;(?P<marker>.*))?$"
)
_EXTRA_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_CLAUSE_RE = re.compile(r"^(?P<op>===|==|!=|<=|>=|~=|<|>)\s*(?P<version>[A-Za-z0-9][A-Za-z0-9.*+!_-]*)$")
_HASH_RE = re.compile(r"^--hash=(?P<algo>[a-z0-9]+):(?P<digest>[0-9a-fA-F]+)$")
_NAME_SEPARATORS_RE = re.compile(r"[-_.]+")


class LockfileParseError(ValueError):
    """Raised when a lock-file line is not a well-formed hashed requirement."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line
        self.reason = reason


@dataclass(frozen=True)
class LockEntry:
    """One requirement from a lock file.

    ``name`` is normalised per PEP 503, ``version`` is the exact pinned version
    or ``None`` when unpinned, and ``line`` is the 1-based starting line.
    """

    name: str
    specifier: str
    version: str | None
    hashes: tuple[str, ...]
    line: int

    @property
    def pinned(self) -> bool:
        return self.version is not None

    @property
    def hashed(self) -> bool:
        return bool(self.hashes)


@dataclass(frozen=True)
class LockAuditReport:
    """Summary of a parsed lock file.

    ``unpinned`` and ``duplicates`` hold sorted, unique normalised names.
    ``hash_coverage`` is ``hashed / total`` and ``1.0`` when there are no
    requirements, since nothing is left uncovered.
    """

    total: int
    hashed: int
    unpinned: tuple[str, ...]
    duplicates: tuple[str, ...]

    @property
    def hash_coverage(self) -> float:
        return 1.0 if self.total == 0 else self.hashed / self.total

    @property
    def ok(self) -> bool:
        return not self.unpinned and not self.duplicates and self.hashed == self.total


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a package name."""
    if not isinstance(name, str):
        raise TypeError(f"name must be a str, got {type(name).__name__}")
    if not name.strip():
        raise ValueError("name must not be empty")
    return _NAME_SEPARATORS_RE.sub("-", name.strip()).lower()


def parse_lock_line(text: str, line: int = 1) -> LockEntry | None:
    """Parse one logical lock-file line, returning ``None`` for blanks and comments."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if isinstance(line, bool) or not isinstance(line, int):
        raise TypeError(f"line must be an int, got {type(line).__name__}")
    if line < 1:
        raise ValueError(f"line must be >= 1, got {line}")

    stripped = _COMMENT_RE.sub("", text).strip()
    if not stripped:
        return None

    tokens = stripped.split()
    split_at = next((i for i, token in enumerate(tokens) if token.startswith("-")), len(tokens))
    requirement = " ".join(tokens[:split_at])
    if not requirement:
        raise LockfileParseError(line, f"expected a requirement before option {tokens[0].split('=')[0]!r}")

    match = _REQUIREMENT_RE.match(requirement)
    if match is None:
        raise LockfileParseError(line, "invalid package name")
    _validate_extras(match.group("extras"), line)
    specifier, version = _parse_specifier(match.group("spec"), line)
    hashes = tuple(_parse_hash(token, line) for token in tokens[split_at:])
    return LockEntry(normalize_name(match.group("name")), specifier, version, hashes, line)


def parse_lock_lines(lines: Iterable[str]) -> tuple[LockEntry, ...]:
    """Parse lock-file lines in order, joining backslash continuations."""
    if isinstance(lines, (str, bytes)):
        raise TypeError("lines must be an iterable of str, not a single string")
    entries: list[LockEntry] = []
    buffer: list[str] = []
    start = 1
    for lineno, raw in enumerate(lines, start=1):
        if not isinstance(raw, str):
            raise TypeError(f"line {lineno}: expected str, got {type(raw).__name__}")
        if not buffer:
            start = lineno
        content = _COMMENT_RE.sub("", raw).rstrip()
        if content.endswith("\\"):
            buffer.append(content[:-1])
            continue
        buffer.append(content)
        entry = parse_lock_line(" ".join(buffer), start)
        buffer = []
        if entry is not None:
            entries.append(entry)
    if buffer:
        raise LockfileParseError(start, "unterminated line continuation")
    return tuple(entries)


def audit_entries(entries: Iterable[LockEntry]) -> LockAuditReport:
    """Summarise parsed entries into a ``LockAuditReport``."""
    items = tuple(entries)
    for item in items:
        if not isinstance(item, LockEntry):
            raise TypeError(f"entries must be LockEntry instances, got {type(item).__name__}")
    counts = Counter(item.name for item in items)
    return LockAuditReport(
        total=len(items),
        hashed=sum(1 for item in items if item.hashed),
        unpinned=tuple(sorted({item.name for item in items if not item.pinned})),
        duplicates=tuple(sorted(name for name, count in counts.items() if count > 1)),
    )


def audit_lock_lines(lines: Iterable[str]) -> LockAuditReport:
    """Parse and audit lock-file lines in one step."""
    return audit_entries(parse_lock_lines(lines))


def _validate_extras(extras: str | None, line: int) -> None:
    if extras is None:
        return
    for extra in extras.split(","):
        if not _EXTRA_RE.match(extra.strip()):
            raise LockfileParseError(line, f"invalid extra {extra.strip()!r}")


def _parse_specifier(spec: str, line: int) -> tuple[str, str | None]:
    """Return the normalised specifier and the exact pinned version, if any."""
    if not spec:
        return "", None
    clauses: list[tuple[str, str]] = []
    for clause in spec.split(","):
        match = _CLAUSE_RE.match(clause.strip())
        if match is None:
            raise LockfileParseError(line, f"invalid version specifier {clause.strip()!r}")
        clauses.append((match.group("op"), match.group("version")))
    specifier = ",".join(op + version for op, version in clauses)
    if len(clauses) == 1:
        op, version = clauses[0]
        if op in ("==", "===") and "*" not in version:
            return specifier, version
    return specifier, None


def _parse_hash(token: str, line: int) -> str:
    match = _HASH_RE.match(token)
    if match is None:
        option = token.split("=", 1)[0]
        if option != "--hash":
            raise LockfileParseError(line, f"unsupported option {option!r}")
        raise LockfileParseError(line, "malformed --hash value, expected --hash=<algorithm>:<hex digest>")
    algo, digest = match.group("algo"), match.group("digest")
    expected = HASH_HEX_LENGTHS.get(algo)
    if expected is None:
        raise LockfileParseError(line, f"unsupported hash algorithm {algo!r}")
    if len(digest) != expected:
        raise LockfileParseError(line, f"{algo} digest must have {expected} hex characters, got {len(digest)}")
    return f"{algo}:{digest.lower()}"
