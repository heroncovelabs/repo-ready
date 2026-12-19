"""Compare a declared CI matrix against required support targets.

Pure standard library.  :func:`check_ci_matrix_coverage` takes

* ``matrix_entries`` -- the declared CI jobs, either as mappings with
  combination axes (``{"os": "ubuntu-latest", "python": "3.12"}``) or as
  :class:`MatrixEntry` instances, and
* ``required_targets`` -- the support targets that must be covered, either as
  mappings (``{"os": "ubuntu-latest", "python": "3.12"}``) or as
  :class:`RequiredTarget` instances.

Axis names are matched case-insensitively, and the common spellings
``python-version`` / ``python_version`` and ``node-version`` / ``node_version``
alias the ``python`` and ``node`` axes.  Values are normalised before
comparison, so ``"v20.11.0"``, ``"20"`` and the integer ``20`` all name Node
20, ``"3.12.1"`` and ``"3.12"`` name the same Python line, and
``"ubuntu-22.04"`` and ``"ubuntu-latest"`` are distinct operating systems.
Aliases such as ``latest``, ``lts/*`` and GitHub expressions (``${{ ... }}``)
are kept verbatim and compare only equal to themselves.

The returned :class:`MatrixCoverageReport` flags three kinds of problems:

* ``uncovered`` (error): a required target for which no matrix entry provides
  every requested axis.  An entry covers a target when each required axis
  matches exactly or the entry is less specific (``3.x`` covers ``3.12``,
  ``3`` covers ``3.12``, ``20.x`` covers ``20.11``).  Version prefix and
  wildcard rules apply to the ``python`` and ``node`` axes; every other axis
  matches by canonicalised equality;
* ``duplicate`` (warning): two or more matrix entries that expand to the same
  normalised combination.  Aliases, version spellings and differing axis name
  spellings do not make entries distinct.  The first occurrence is canonical
  and every later one is reported;
* ``deprecated`` (warning): a matrix entry still uses a deprecated runtime
  version -- either one listed in ``deprecated_versions`` or one at or below
  :data:`DEPRECATED_VERSIONS` (Python 3.8, Node 18).

``exclude`` keys inside an entry are ignored when comparing combinations.
The report is deterministic: uncovered targets follow the required-target
order and duplicates / deprecated usages follow matrix-entry order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_AXES",
    "DEPRECATED_VERSIONS",
    "DuplicateEntry",
    "MatrixCoverageReport",
    "MatrixEntry",
    "RequiredTarget",
    "UncoveredTarget",
    "check_ci_matrix_coverage",
    "expand_matrix",
    "watch_ci_matrix_coverage",
]

#: Axes a support target may constrain.
DEFAULT_AXES: tuple[str, ...] = ("os", "python", "node")

#: Newest deprecated release per runtime; anything at or below it is flagged
#: unless the caller passes an explicit ``deprecated_versions`` mapping.
DEPRECATED_VERSIONS: dict[str, tuple[int, ...]] = {"python": (3, 8), "node": (18,)}

_AXIS_ALIASES = {
    "os": "os",
    "runs-on": "os",
    "platform": "os",
    "python": "python",
    "python-version": "python",
    "python_version": "python",
    "node": "node",
    "node-version": "node",
    "node_version": "node",
    "node_js": "node",
    "language": "language",
    "lang": "language",
}
_IGNORED_KEYS = frozenset({"exclude"})
_ALIASES = frozenset({"latest", "stable", "oldstable", "current", "node", "lts", "lts/*"})
_OS_VALUE_RE = re.compile(r"^[a-z]+-\d+(?:\.\d+)*$")
_SUFFIX_RE = re.compile(r"(?:[-+_]\d[\w.-]*|(?:[-+_~].*)|(?:a|b|rc|alpha|beta|pre|preview|dev|post)\d*)$")
_PREFIX_RE = re.compile(r"^(?:cpython-|pypy-?|node-|v(?=\d))")
_PRE_RELEASE_RE = re.compile(r"[-+_~]|\d(?:a|b|rc|alpha|beta|pre|preview|dev|post)")


def _normalise_axes(
    mapping: Mapping[str, object] | None,
    kwargs: Mapping[str, object],
    *,
    skip_exclude: bool,
) -> tuple[tuple[str, str], ...]:
    if mapping is not None and not isinstance(mapping, Mapping):
        raise TypeError(f"axes must be a mapping, got {type(mapping).__name__}")
    merged: dict[str, object] = dict(mapping or {})
    merged.update(kwargs)
    normalised: list[tuple[str, str]] = []
    for key, value in merged.items():
        if skip_exclude and str(key).strip().lower() in _IGNORED_KEYS:
            continue
        axis = _normalise_axis_name(key)
        if not axis:
            continue
        normalised.append((axis, _normalise_value(axis, value)))
    return tuple(sorted(normalised))


@dataclass(frozen=True)
class RequiredTarget:
    """A support target that the CI matrix must cover.

    ``axes`` maps normalised axis names (``os``, ``python``, ``node``) to the
    requested values, sorted by axis name.  The target may also be built with
    keyword axes: ``RequiredTarget(os="ubuntu-latest", python="3.12")``.
    """

    axes: tuple[tuple[str, str], ...] = ()

    def __init__(self, axes: Mapping[str, object] | None = None, **kwargs: object) -> None:
        object.__setattr__(self, "axes", _normalise_axes(axes, kwargs, skip_exclude=False))

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> "RequiredTarget":
        if not isinstance(mapping, Mapping):
            raise TypeError(f"required target must be a mapping, got {type(mapping).__name__}")
        return cls(mapping)

    def as_dict(self) -> dict[str, str]:
        return dict(self.axes)

    def get(self, axis: str) -> str | None:
        """Return the normalised value for ``axis``, or ``None`` when absent."""
        name = _normalise_axis_name(axis)
        if not name:
            return None
        for key, value in self.axes:
            if key == name:
                return value
        return None

    @property
    def label(self) -> str:
        """Render the target as ``os=..., python=...`` for messages."""
        if not self.axes:
            return "<empty target>"
        return ", ".join(f"{axis}={value}" for axis, value in self.axes)

    def __or__(self, other: object) -> "RequiredTarget":
        """Combine two targets; the right-hand side wins on conflicting axes."""
        if not isinstance(other, RequiredTarget):
            return NotImplemented
        return RequiredTarget({**self.as_dict(), **other.as_dict()})


@dataclass(frozen=True)
class MatrixEntry:
    """One declared CI matrix combination.

    ``exclude`` keys are dropped because they do not form part of a job's
    combination.  Entries may also be built with keyword axes:
    ``MatrixEntry(os="ubuntu-latest", python="3.12")``.
    """

    axes: tuple[tuple[str, str], ...] = ()

    def __init__(self, axes: Mapping[str, object] | None = None, **kwargs: object) -> None:
        object.__setattr__(self, "axes", _normalise_axes(axes, kwargs, skip_exclude=True))

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> "MatrixEntry":
        if not isinstance(mapping, Mapping):
            raise TypeError(f"matrix entry must be a mapping, got {type(mapping).__name__}")
        return cls(mapping)

    def as_dict(self) -> dict[str, str]:
        return dict(self.axes)

    def get(self, axis: str) -> str | None:
        """Return the normalised value for ``axis``, or ``None`` when absent."""
        name = _normalise_axis_name(axis)
        if not name:
            return None
        for key, value in self.axes:
            if key == name:
                return value
        return None


@dataclass(frozen=True)
class UncoveredTarget:
    """A required target no matrix entry covers."""

    target: RequiredTarget
    missing_axes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "target": self.target.as_dict(),
            "label": self.target.label,
            "missing_axes": list(self.missing_axes),
        }


@dataclass(frozen=True)
class DuplicateEntry:
    """A matrix entry repeating an earlier combination."""

    index: int
    first_index: int
    combo: MatrixEntry

    @property
    def axes(self) -> dict[str, str]:
        """Normalised axes of the repeated combination."""
        return self.combo.as_dict()

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "first_index": self.first_index,
            "combo": self.combo.as_dict(),
        }


@dataclass(frozen=True)
class DeprecatedUsage:
    """A matrix entry that pins a deprecated runtime version."""

    index: int
    axis: str
    version: str
    threshold: str

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "axis": self.axis,
            "version": self.version,
            "threshold": self.threshold,
        }


@dataclass
class MatrixCoverageReport:
    """Outcome of :func:`check_ci_matrix_coverage`.

    ``entries`` is the normalised list of declared combinations, ``covered``
    lists the required targets that were satisfied, ``uncovered`` the ones
    that were not, ``duplicates`` every redundant matrix entry, and
    ``deprecated`` every matrix usage of a deprecated runtime version.
    """

    entries: list[MatrixEntry] = field(default_factory=list)
    covered: list[RequiredTarget] = field(default_factory=list)
    uncovered: list[UncoveredTarget] = field(default_factory=list)
    duplicates: list[DuplicateEntry] = field(default_factory=list)
    deprecated: list[DeprecatedUsage] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when every required target is covered and nothing is redundant or deprecated."""
        return not self.uncovered and not self.duplicates and not self.deprecated

    @property
    def uncovered_targets(self) -> list[RequiredTarget]:
        return [item.target for item in self.uncovered]

    @property
    def duplicate_indices(self) -> list[int]:
        """Indices of matrix entries that repeat an earlier combination."""
        return [item.index for item in self.duplicates]

    @property
    def deprecated_versions(self) -> list[str]:
        """Runtime versions (strings) still pinned by deprecated matrix entries."""
        return [item.version for item in self.deprecated]

    @property
    def messages(self) -> list[str]:
        """Human-readable findings, sorted by severity group (uncovered, duplicate, deprecated)."""
        lines = [
            f"uncovered target: {item.target.label}"
            + (f" (missing {', '.join(item.missing_axes)})" if item.missing_axes else "")
            for item in self.uncovered
        ]
        lines.extend(
            f"duplicate matrix entry at index {item.index} repeats index {item.first_index}"
            for item in self.duplicates
        )
        lines.extend(
            f"deprecated {item.axis} {item.version} at index {item.index} (deprecated <= {item.threshold})"
            for item in self.deprecated
        )
        return lines

    @property
    def summary(self) -> dict[str, int]:
        return {
            "entries": len(self.entries),
            "required": len(self.covered) + len(self.uncovered),
            "covered": len(self.covered),
            "uncovered": len(self.uncovered),
            "duplicates": len(self.duplicates),
            "deprecated": len(self.deprecated),
        }

    @property
    def covered_pairs(self) -> list[tuple[RequiredTarget, int]]:
        """``(target, entry_index)`` for each covered target and its first matching entry."""
        entry_index = {entry.axes: index for index, entry in enumerate(self.entries)}
        result: list[tuple[RequiredTarget, int]] = []
        for target in self.covered:
            for entry in self.entries:
                if _entry_covers(entry, target)[0]:
                    result.append((target, entry_index[entry.axes]))
                    break
        return result

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "entries": [entry.as_dict() for entry in self.entries],
            "covered": [target.as_dict() for target in self.covered],
            "uncovered": [item.to_dict() for item in self.uncovered],
            "duplicates": [item.to_dict() for item in self.duplicates],
            "deprecated": [item.to_dict() for item in self.deprecated],
            "messages": self.messages,
            "summary": self.summary,
        }


def _normalise_axis_name(key: object) -> str:
    """Return the canonical axis name (``os``, ``python``, ``node``, ...).

    Known spellings map to their axis; any other non-empty key is kept
    lowercased as a custom axis so callers can track additional dimensions.
    """
    text = str(key).strip().lower()
    if text in _AXIS_ALIASES:
        return _AXIS_ALIASES[text]
    return text


def _normalise_value(axis: str, value: object) -> str:
    """Return a canonical string for an axis value.

    ``None`` becomes the empty string; an empty or whitespace-only value is
    treated as "axis not declared" by :func:`check_ci_matrix_coverage`.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        text = str(value)
    elif isinstance(value, float):
        text = format(value, "g")
    elif isinstance(value, str):
        text = " ".join(value.split())
    else:
        text = str(value)
    lowered = text.lower()
    if not text or "${{" in text or lowered in _ALIASES or lowered.startswith("lts/"):
        return text
    if axis in ("python", "node"):
        return _normalise_version(text)
    if axis == "os":
        return _normalise_os(lowered)
    return " ".join(text.split())


def _normalise_version(text: str) -> str:
    """Canonicalise a Python/Node version.

    ``v3.12.1`` becomes ``3.12.1``, ``pypy3.11`` becomes ``3.11`` and a
    trailing ``.0`` is dropped (``3.12.0`` -> ``3.12``) so ``20`` and ``20.0``
    agree.  Wildcards mark a whole line: ``3.x`` and ``20.*`` normalise to
    ``3.x`` / ``20.x`` and cover every release they admit.  Pre-release and
    build suffixes are kept so ``3.14.0rc1`` is not mistaken for ``3.14.0``.
    """
    lowered = text.strip().lower()
    prefix_match = _PREFIX_RE.match(lowered)
    consumed = prefix_match.group(0) if prefix_match else ""
    # Prefixes (``v``, ``pypy``, ``cpython``, ``node``) name an implementation
    # or tool, never the release line, so they are dropped from the value.
    rest = lowered[len(consumed):]
    match = _SUFFIX_RE.search(rest)
    suffix = ""
    if match is not None and match.start() > 0:
        suffix = match.group(0)
        rest = rest[: match.start()]
    body = rest
    wildcard = False
    if body.endswith(".x") and body[:-2]:
        body = body[:-2]
        wildcard = True
    elif body.endswith(".*") and body[:-2]:
        body = body[:-2]
        wildcard = True
    elif body.endswith("x") and "." not in body and body[:-1].isdigit():
        body = body[:-1]
        wildcard = True
    if not body or any(not part.isdigit() for part in body.split(".")):
        return text.strip()
    parts = [str(int(part)) for part in body.split(".")]
    joined = ".".join(parts)
    if wildcard:
        return joined + ".x" + suffix
    while len(parts) > 1 and parts[-1] == "0":
        parts.pop()
    return ".".join(parts) + suffix


def _normalise_os(text: str) -> str:
    """Lowercase a runner label and drop trailing ``.0`` zeros from its digits."""
    lowered = text.lower()
    if _OS_VALUE_RE.match(lowered):
        prefix, _, numbers = lowered.partition("-")
        parts = numbers.split(".")
        while len(parts) > 1 and parts[-1] == "0":
            parts.pop()
        return f"{prefix}-{'.'.join(parts)}"
    return lowered


def _version_tuple(text: str) -> tuple[int, ...] | None:
    """Return the release tuple of a dotted numeric string, else ``None``."""
    match = re.match(r"^(\d+(?:\.\d+)*)$", text.strip().lower())
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _pad(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    width = max(len(a), len(b))
    return a + (0,) * (width - len(a)), b + (0,) * (width - len(b))


def _value_covers(entry_value: str, required_value: str, axis: str = "") -> bool:
    """Whether a matrix value satisfies a required value on the same axis.

    Non-runtime axes (``os`` and custom axes) only match by equality; version
    prefix, wildcard, and alias rules apply to ``python`` and ``node``.
    """
    if not entry_value or not required_value:
        return False
    if entry_value == required_value:
        return True
    if axis and axis not in ("python", "node"):
        return False
    left = entry_value.lower()
    right = required_value.lower()
    if right in _ALIASES or "${{" in right:
        return False
    # Pre-releases only satisfy an identical target (handled by equality above).
    if _PRE_RELEASE_RE.search(left) or _PRE_RELEASE_RE.search(right):
        return False
    wildcard = left.endswith(".x")
    left_body = _PREFIX_RE.sub("", left)
    right_body = _PREFIX_RE.sub("", right)
    if wildcard:
        left_body = left_body[:-2]
    left_parts = _version_tuple(left_body)
    right_parts = _version_tuple(right_body)
    if left_parts is None or right_parts is None:
        return False
    if wildcard or len(left_parts) < len(right_parts):
        # ``3.x`` and ``3`` both cover ``3.12``; ``3.12.x`` covers ``3.12.4``.
        return len(left_parts) <= len(right_parts) and right_parts[: len(left_parts)] == left_parts
    return False


def _entry_covers(entry: MatrixEntry, target: RequiredTarget) -> tuple[bool, tuple[str, ...]]:
    """Return ``(covered, missing_axes)`` for one matrix entry and target.

    A required axis is missing when the entry does not declare it (absent or
    empty) or when the declared value is incompatible with the target's.
    """
    value = dict(entry.axes)
    missing = [
        axis
        for axis, wanted in target.axes
        if not value.get(axis) or not _value_covers(value[axis], wanted, axis)
    ]
    return (not missing, tuple(missing))


def _coerce_entry(item: object, index: int) -> MatrixEntry:
    if isinstance(item, MatrixEntry):
        return item
    if isinstance(item, Mapping):
        return MatrixEntry.from_mapping(item)
    raise TypeError(f"matrix entry at index {index} must be a mapping, got {type(item).__name__}")


def _coerce_target(item: object, index: int) -> RequiredTarget:
    if isinstance(item, RequiredTarget):
        return item
    if isinstance(item, Mapping):
        return RequiredTarget.from_mapping(item)
    raise TypeError(f"required target at index {index} must be a mapping, got {type(item).__name__}")


def _deprecated_thresholds(overrides: Mapping[str, object] | None) -> dict[str, tuple[int, ...]]:
    """Return the deprecated cutoff per runtime axis, with caller overrides."""
    thresholds = dict(DEPRECATED_VERSIONS)
    if overrides is None:
        return thresholds
    if not isinstance(overrides, Mapping):
        raise TypeError(f"deprecated_versions must be a mapping, got {type(overrides).__name__}")
    for axis, value in overrides.items():
        name = _normalise_axis_name(axis) or str(axis).strip().lower()
        if isinstance(value, bool):
            continue
        if isinstance(value, (list, tuple)):
            try:
                parts = tuple(int(part) for part in value)
            except (TypeError, ValueError):
                continue
        else:
            normalised = _normalise_value("python", value)
            if normalised.endswith(".x"):
                normalised = normalised[:-2]
            parsed = _version_tuple(normalised)
            if parsed is None:
                continue
            parts = parsed
        if parts:
            thresholds[name] = parts
    return thresholds


def _is_deprecated(version: str, threshold: tuple[int, ...]) -> bool:
    """True when ``version`` is at or below the deprecated release ``threshold``.

    A concrete version is flagged when its release tuple up to the cutoff's
    precision is at or below the cutoff (``3.8.1`` against Python 3.8 is
    flagged, ``3.9`` is not).  A wildcard line such as ``3.x`` names every
    release it admits, so it is flagged only when all of them are deprecated:
    ``2.x`` against ``3.8`` is flagged while ``3.x`` (which admits 3.9+) is
    not.
    """
    lowered = version.lower()
    wildcard = lowered.endswith(".x") and len(lowered) > 2
    if wildcard:
        lowered = lowered[:-2]
    parsed = _version_tuple(_PREFIX_RE.sub("", lowered))
    if parsed is None:
        return False
    left, right = _pad(parsed, threshold)
    if wildcard:
        # The line is deprecated only when every release it admits is at or
        # below the cutoff; a coarser line (fewer parts than the cutoff)
        # qualifies once its named prefix is strictly smaller.
        if len(parsed) >= len(threshold):
            return left[: len(threshold)] < right[: len(threshold)]
        return left[: len(parsed)] < right[: len(parsed)]
    return left[: len(threshold)] <= right[: len(threshold)]


def check_ci_matrix_coverage(
    matrix_entries: Iterable[object],
    required_targets: Iterable[object],
    *,
    deprecated_versions: Mapping[str, object] | None = None,
) -> MatrixCoverageReport:
    """Compare declared CI combinations against required support targets.

    Raises :class:`TypeError` when ``matrix_entries`` or ``required_targets``
    is not iterable or contains a non-mapping item.
    """
    if isinstance(matrix_entries, (str, bytes, Mapping)) or isinstance(
        required_targets, (str, bytes, Mapping)
    ):
        raise TypeError(
            "matrix_entries and required_targets must be iterables of mappings, "
            "not a string or mapping"
        )
    try:
        raw_entries = list(matrix_entries)
    except TypeError as exc:
        raise TypeError("matrix_entries must be an iterable of mappings") from exc
    try:
        raw_targets = list(required_targets)
    except TypeError as exc:
        raise TypeError("required_targets must be an iterable of mappings") from exc

    entries = [_coerce_entry(item, index) for index, item in enumerate(raw_entries)]
    targets = [_coerce_target(item, index) for index, item in enumerate(raw_targets)]
    thresholds = _deprecated_thresholds(deprecated_versions)

    seen: dict[tuple[tuple[str, str], ...], int] = {}
    duplicates: list[DuplicateEntry] = []
    deprecated: list[DeprecatedUsage] = []
    for index, entry in enumerate(entries):
        key = entry.axes
        if key in seen:
            duplicates.append(DuplicateEntry(index=index, first_index=seen[key], combo=entry))
        else:
            seen[key] = index
        for axis, version in entry.axes:
            threshold = thresholds.get(axis)
            if threshold is not None and _is_deprecated(version, threshold):
                deprecated.append(
                    DeprecatedUsage(
                        index=index,
                        axis=axis,
                        version=version,
                        threshold=".".join(str(part) for part in threshold),
                    )
                )

    covered: list[RequiredTarget] = []
    uncovered: list[UncoveredTarget] = []
    for target in targets:
        matched = False
        best_missing: tuple[str, ...] | None = None
        for entry in entries:
            is_covered, missing = _entry_covers(entry, target)
            if is_covered:
                matched = True
                break
            if best_missing is None or len(missing) < len(best_missing):
                best_missing = missing
        if matched:
            covered.append(target)
            continue
        # No entry matched: report the axes of the closest entry.  When no
        # entry exists, every requested axis is simply absent.
        if best_missing is None:
            best_missing = tuple(axis for axis, _ in target.axes)
        uncovered.append(UncoveredTarget(target=target, missing_axes=best_missing))

    return MatrixCoverageReport(
        entries=entries,
        covered=covered,
        uncovered=uncovered,
        duplicates=duplicates,
        deprecated=deprecated,
    )


# Alias kept for callers that discover checkers through the ``watch_*`` name.
watch_ci_matrix_coverage = check_ci_matrix_coverage


def expand_matrix(matrix: Mapping[str, object]) -> list[MatrixEntry]:
    """Expand a GitHub Actions style ``strategy.matrix`` mapping into entries.

    Axis lists (``{"os": ["ubuntu-latest"], "python": ["3.11", "3.12"]}``) are
    combined as a cartesian product.  ``exclude`` rows are removed after
    expansion and ``include`` rows are appended.  Scalar axes count as a
    one-item list.  This helper raises :class:`TypeError` when ``matrix`` is
    not a mapping.
    """
    if not isinstance(matrix, Mapping):
        raise TypeError(f"matrix must be a mapping, got {type(matrix).__name__}")
    axes: list[tuple[str, list[object]]] = []
    for key, values in matrix.items():
        name = str(key).strip().lower()
        if name in ("include", "exclude"):
            continue
        items = list(values) if isinstance(values, (list, tuple)) else [values]
        axes.append((str(key), items))
    if not axes:
        rows: list[dict[str, object]] = []
    else:
        rows = [{}]
        for key, values in axes:
            rows = [{**row, key: value} for row in rows for value in values]
    excluded = _as_rows(matrix.get("exclude"))
    entries: list[MatrixEntry] = []
    for row in rows:
        normalised = MatrixEntry.from_mapping(row)
        if any(_row_matches(excluded_row, normalised) for excluded_row in excluded):
            continue
        entries.append(normalised)
    for row in _as_rows(matrix.get("include")):
        # GitHub applies excludes only to the expanded product, never to
        # explicit include rows.
        entries.append(MatrixEntry.from_mapping(row))
    return entries


def _as_rows(value: object) -> list[Mapping[str, object]]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        return [value]
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        return [item for item in value if isinstance(item, Mapping)]
    return []


def _row_matches(excluded: Mapping[str, object], entry: MatrixEntry) -> bool:
    axes = dict(entry.axes)
    for key, value in excluded.items():
        axis = _normalise_axis_name(key)
        if not axis:
            continue
        normalised = _normalise_value(axis, value)
        if axes.get(axis) != normalised:
            return False
    return True
