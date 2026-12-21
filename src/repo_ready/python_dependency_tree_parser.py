"""Parse Python dependency specifiers and classify how tightly each is pinned.

Two manifest formats are supported, whether they come from a public repo or a
private repo checkout:

- ``requirements.txt`` text via :func:`parse_requirements_txt`. Blank lines,
  ``#`` comments and option lines (``-r``, ``-c``, ``-e``, ``--index-url``,
  ...) are skipped, ``\\`` line continuations are joined and trailing per-line
  options such as ``--hash=...`` are dropped;
- ``pyproject.toml`` text via :func:`parse_pyproject_toml`, reading
  ``[project].dependencies``, ``[project.optional-dependencies]`` and the
  PEP 735 ``[dependency-groups]`` table (``include-group`` entries are
  skipped because they name other groups, not packages).

Each requirement is parsed with :func:`parse_requirement`, which accepts the
PEP 508 subset used in practice (name, extras, version clauses or a direct
``@ url`` reference, and an environment marker) and classifies it as:

- ``pinned``: an exact ``==`` (without a ``.*`` wildcard) or ``===`` clause,
  or a direct ``@ url`` reference to a single artifact;
- ``ranged``: any other version clauses, such as ``>=1.0,<2`` or ``~=1.4``;
- ``unpinned``: no version constraint at all.

Malformed input raises :class:`ValueError` with the offending line or table
path in the message. Only the Python standard library is used and output order
follows the input (pyproject groups in a fixed, sorted order), so results are
fully deterministic.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CLASSIFICATIONS",
    "PINNED",
    "RANGED",
    "UNPINNED",
    "DependencySpec",
    "count_by_classification",
    "parse_pyproject_toml",
    "parse_requirement",
    "parse_requirements_txt",
]

PINNED = "pinned"
RANGED = "ranged"
UNPINNED = "unpinned"

CLASSIFICATIONS = (PINNED, RANGED, UNPINNED)

REQUIREMENTS_SOURCE = "requirements.txt"
PYPROJECT_SOURCE = "pyproject.toml"

_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_HEAD = re.compile(r"\s*(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[(?P<extras>[^\]]*)\])?\s*")
_CLAUSE = re.compile(r"\s*(?P<op>===|~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)\s*")
_VERSION = re.compile(
    r"v?(?:\d+!)?\d+(?:\.\d+)*"
    r"(?:[._-]?(?:a|b|c|rc|alpha|beta|pre|preview)[._-]?\d*)?"
    r"(?:-\d+|[._-]?(?:post|rev|r)[._-]?\d*)?"
    r"(?:[._-]?dev[._-]?\d*)?"
    r"(?:\+[a-z0-9]+(?:[._-][a-z0-9]+)*)?",
    re.IGNORECASE,
)
_WILDCARD_VERSION = re.compile(r"v?(?:\d+!)?\d+(?:\.\d+)*\.\*", re.IGNORECASE)
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+|file:\S+")
_URL_MARKER_SPLIT = re.compile(r"\s+;")
_COMMENT = re.compile(r"(?:^|\s+)#.*$")
_TRAILING_OPTIONS = re.compile(r"\s+(?=--?[A-Za-z])")


@dataclass(frozen=True)
class DependencySpec:
    """One parsed requirement.

    ``name`` is the PEP 503 normalised project name and ``extras`` the sorted,
    normalised extras. ``specifier`` joins the version clauses with ``,`` and
    is empty for unpinned or direct-reference requirements. ``line`` is the
    1-based line a ``requirements.txt`` entry starts on and ``None`` for
    ``pyproject.toml`` entries, whose ``group`` names the table they came from.
    """

    source: str
    group: str
    line: int | None
    raw: str
    name: str
    extras: tuple[str, ...]
    specifier: str
    url: str
    marker: str
    classification: str

    def to_dict(self) -> dict:
        return asdict(self)


def _normalise_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_extras(raw: str | None) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return ()
    extras = []
    for extra in raw.split(","):
        extra = extra.strip()
        if not _NAME.fullmatch(extra):
            raise ValueError(f"invalid extra {extra!r}")
        extras.append(_normalise_name(extra))
    return tuple(sorted(set(extras)))


def _parse_clauses(raw: str) -> list[tuple[str, str]]:
    text = raw.strip()
    if text.startswith("("):
        if not text.endswith(")"):
            raise ValueError("unbalanced parentheses in version specifier")
        text = text[1:-1].strip()
    if not text:
        return []
    clauses = []
    for part in text.split(","):
        match = _CLAUSE.fullmatch(part)
        if not match:
            raise ValueError(f"invalid version clause {part.strip()!r}")
        op, version = match.group("op"), match.group("version")
        if op == "===":
            pass
        elif version.endswith(".*"):
            if op not in ("==", "!="):
                raise ValueError(f"wildcard version {version!r} is only allowed with == or !=")
            if not _WILDCARD_VERSION.fullmatch(version):
                raise ValueError(f"invalid version {version!r}")
        elif not _VERSION.fullmatch(version):
            raise ValueError(f"invalid version {version!r}")
        clauses.append((op, version))
    return clauses


def _classify(clauses: list[tuple[str, str]], url: str) -> str:
    if url or any(op == "===" or (op == "==" and not version.endswith(".*")) for op, version in clauses):
        return PINNED
    return RANGED if clauses else UNPINNED


def parse_requirement(
    text: str, *, source: str = "", group: str = "", line: int | None = None
) -> DependencySpec:
    """Parse one PEP 508 requirement string and classify its pinning.

    ``source``, ``group`` and ``line`` are copied onto the result unchanged.

    Raises:
        TypeError: When ``text`` is not a string.
        ValueError: When ``text`` is empty or not a valid requirement.
    """
    if not isinstance(text, str):
        raise TypeError("requirement must be a string")
    raw = text.strip()
    if not raw:
        raise ValueError("requirement is empty")
    head = _HEAD.match(raw)
    if not head:
        raise ValueError(f"invalid project name in {raw!r}")
    rest = raw[head.end() :]
    if rest.startswith("["):
        raise ValueError(f"unbalanced extras in {raw!r}")
    extras = _parse_extras(head.group("extras"))

    url = ""
    clauses: list[tuple[str, str]] = []
    if rest.startswith("@"):
        parts = _URL_MARKER_SPLIT.split(rest[1:], maxsplit=1)
        url = parts[0].strip()
        if not _URL.fullmatch(url):
            raise ValueError(f"invalid direct reference URL {url!r}")
        has_marker, marker = len(parts) == 2, parts[1] if len(parts) == 2 else ""
    else:
        specifier, separator, marker = rest.partition(";")
        has_marker = bool(separator)
        clauses = _parse_clauses(specifier)
    marker = marker.strip()
    if has_marker and not marker:
        raise ValueError(f"empty environment marker in {raw!r}")

    return DependencySpec(
        source=source,
        group=group,
        line=line,
        raw=raw,
        name=_normalise_name(head.group("name")),
        extras=extras,
        specifier=",".join(op + version for op, version in clauses),
        url=url,
        marker=marker,
        classification=_classify(clauses, url),
    )


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join ``\\`` continuations, returning ``(first line number, text)`` pairs."""
    lines = []
    buffer: list[str] = []
    start = 0
    for number, content in enumerate(text.splitlines(), start=1):
        if not buffer:
            start = number
        if content.endswith("\\"):
            buffer.append(content[:-1])
            continue
        buffer.append(content)
        lines.append((start, " ".join(buffer)))
        buffer = []
    if buffer:
        lines.append((start, " ".join(buffer)))
    return lines


def parse_requirements_txt(text: str) -> list[DependencySpec]:
    """Parse ``requirements.txt`` text into specs in file order.

    Raises:
        TypeError: When ``text`` is not a string.
        ValueError: When a requirement line is malformed; the message starts
            with ``line N:``.
    """
    if not isinstance(text, str):
        raise TypeError("requirements text must be a string")
    specs = []
    for number, content in _logical_lines(text):
        content = _COMMENT.sub("", content).strip()
        if not content or content.startswith("-"):
            continue
        content = _TRAILING_OPTIONS.split(content, maxsplit=1)[0]
        try:
            specs.append(parse_requirement(content, source=REQUIREMENTS_SOURCE, line=number))
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from None
    return specs


def _table(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a table")
    return value


def _parse_group(entries: object, where: str, group: str, *, allow_includes: bool = False) -> list[DependencySpec]:
    """Parse an array of requirement strings, skipping PEP 735 includes when allowed."""
    if not isinstance(entries, list):
        raise ValueError(f"{where} must be an array")
    specs = []
    for index, entry in enumerate(entries):
        if allow_includes and isinstance(entry, dict) and set(entry) == {"include-group"}:
            continue
        if not isinstance(entry, str):
            raise ValueError(f"{where}[{index}] must be a requirement string")
        try:
            specs.append(parse_requirement(entry, source=PYPROJECT_SOURCE, group=group))
        except ValueError as error:
            raise ValueError(f"{where}[{index}]: {error}") from None
    return specs


def parse_pyproject_toml(text: str) -> list[DependencySpec]:
    """Parse the dependency tables of ``pyproject.toml`` text.

    Groups are reported as ``dependencies`` first, then ``optional:<extra>``
    and ``group:<name>`` entries, each sorted by name; entries keep their
    order within a group.

    Raises:
        TypeError: When ``text`` is not a string.
        ValueError: When the TOML is invalid, a dependency table has the wrong
            shape or a requirement is malformed.
    """
    if not isinstance(text, str):
        raise TypeError("pyproject text must be a string")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"invalid TOML: {error}") from None

    project = _table(data.get("project", {}), "project")
    specs = _parse_group(project.get("dependencies", []), "project.dependencies", "dependencies")

    optional = _table(project.get("optional-dependencies", {}), "project.optional-dependencies")
    for extra in sorted(optional):
        specs.extend(_parse_group(optional[extra], f"project.optional-dependencies.{extra}", f"optional:{extra}"))

    groups = _table(data.get("dependency-groups", {}), "dependency-groups")
    for name in sorted(groups):
        specs.extend(_parse_group(groups[name], f"dependency-groups.{name}", f"group:{name}", allow_includes=True))
    return specs


def count_by_classification(specs: Iterable[DependencySpec]) -> dict[str, int]:
    """Count ``specs`` per classification, always including all three keys."""
    counts = dict.fromkeys(CLASSIFICATIONS, 0)
    for spec in specs:
        counts[spec.classification] += 1
    return counts
