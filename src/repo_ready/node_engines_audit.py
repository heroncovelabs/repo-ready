"""Audit the Node.js version pins of a repository for gaps and contradictions.

Three sources are compared:

- ``engines.node`` in ``root/package.json`` (a semver range such as ``>=18 <21``);
- the first non-comment line of ``root/.nvmrc`` (``v20.11.0``, ``20``, ``lts/iron``);
- ``node-version:`` entries in ``root/.github/workflows/*.yml|*.yaml``, written as a
  scalar, a flow list (``[18.x, 20.x]``) or a block list. ``${{ ... }}`` expressions
  are skipped; ``node-version-file:`` entries are recorded and must name an
  existing file.

Every pin is turned into a set of half-open version intervals. Partial versions
cover everything they name (``20`` is ``>=20.0.0 <21.0.0``), so two pins agree when
their intervals overlap. Supported range syntax: ``||``, hyphen ranges,
``>= > <= < =``, ``^``, ``~`` and ``x``/``*`` wildcards; pre-release and build
suffixes are ignored. Aliases such as ``lts/*`` or ``node`` cannot be resolved
offline and are reported without being compared.

Only the Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

__all__ = ["NVMRC", "PACKAGE_JSON", "WORKFLOWS_DIR", "audit_node_engines", "parse_node_range", "ranges_overlap"]

PACKAGE_JSON = "package.json"
NVMRC = ".nvmrc"
WORKFLOWS_DIR = ".github/workflows"

Version = tuple[float, float, float]
Interval = tuple[Version, Version]

_INFINITY: Version = (float("inf"), 0, 0)
_ZERO: Version = (0, 0, 0)

_PARTIAL = re.compile(r"^[vV]?(\d+|[xX*])(?:\.(\d+|[xX*]))?(?:\.(\d+|[xX*]))?(?:[-+][0-9A-Za-z.+-]*)?$")
_OPERATOR_GAP = re.compile(r"(>=|<=|>|<|=|\^|~>?)\s+")
_COMPARATOR = re.compile(r"^(>=|<=|>|<|=|\^|~>?)?(.*)$")
_HYPHEN = re.compile(r"^(\S+)\s+-\s+(\S+)$")
_ALIAS = re.compile(r"^(?:lts/[\w*-]+|node|latest|current|stable|system|iojs)$", re.IGNORECASE)
_YAML_KEY = re.compile(r"^(\s*)(?:-\s+)?(node-version(?:-file)?)\s*:\s*(.*)$")
_YAML_ITEM = re.compile(r"^(\s*)-\s+(.*)$")


def _parse_partial(text: str) -> list[int] | None:
    """Return the numeric parts of a (possibly partial) version, stopping at a wildcard."""
    match = _PARTIAL.match(text)
    if not match:
        return None
    parts: list[int] = []
    for group in match.groups():
        if group is None or not group.isdigit():
            break
        parts.append(int(group))
    return parts


def _low(parts: list[int]) -> Version:
    return tuple(parts + [0] * (3 - len(parts)))  # type: ignore[return-value]


def _high(parts: list[int]) -> Version:
    """Exclusive upper bound of everything a partial version names."""
    if not parts:
        return _INFINITY
    bumped = parts[:-1] + [parts[-1] + 1]
    return _low(bumped)


def _caret_high(parts: list[int]) -> Version:
    major, minor = _low(parts)[:2]
    if major > 0 or len(parts) == 1:
        return _high(parts[:1])
    if minor > 0 or len(parts) == 2:
        return _high(parts[:2])
    return _high(parts)


def _comparator(token: str) -> Interval | None:
    match = _COMPARATOR.match(token)
    assert match is not None  # the pattern accepts any string
    operator, version = match.group(1) or "=", match.group(2)
    parts = _parse_partial(version)
    if parts is None:
        return None
    if operator == "=":
        return _low(parts), _high(parts)
    if operator == ">=":
        return _low(parts), _INFINITY
    if operator == ">":
        return _high(parts), _INFINITY
    if operator == "<":
        return _ZERO, _low(parts)
    if operator == "<=":
        return _ZERO, _high(parts)
    if operator == "^":
        return _low(parts), _caret_high(parts)
    # ``~`` and ``~>``: patch-level changes, or minor-level when only the major is given.
    return _low(parts), _high(parts[:2])


def _alternative(text: str) -> Interval | None:
    hyphen = _HYPHEN.match(text)
    if hyphen:
        low, high = _parse_partial(hyphen.group(1)), _parse_partial(hyphen.group(2))
        if low is None or high is None:
            return None
        return _low(low), _high(high)
    lower, upper = _ZERO, _INFINITY
    for token in _OPERATOR_GAP.sub(r"\1", text).split():
        bounds = _comparator(token)
        if bounds is None:
            return None
        lower, upper = max(lower, bounds[0]), min(upper, bounds[1])
    return lower, upper


def parse_node_range(text: str) -> list[Interval] | None:
    """Return the non-empty ``[low, high)`` intervals matched by ``text``, or ``None`` if unparseable."""
    intervals: list[Interval] = []
    for alternative in text.split("||"):
        bounds = _alternative(alternative.strip())
        if bounds is None:
            return None
        if bounds[0] < bounds[1]:
            intervals.append(bounds)
    return intervals


def ranges_overlap(first: list[Interval], second: list[Interval]) -> bool:
    """Whether some version lies in both interval lists."""
    return any(a_low < b_high and b_low < a_high for a_low, a_high in first for b_low, b_high in second)


def _unquote(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] in "'\"" and value[-1] == value[0]:
        return value[1:-1].strip()
    return re.sub(r"\s+#.*$", "", value).strip()


def _scalar_values(raw: str) -> list[str]:
    value = re.sub(r"\s+#.*$", "", raw.strip())
    if value.startswith("[") and value.endswith("]"):
        return [item for item in (_unquote(part) for part in value[1:-1].split(",")) if item]
    value = _unquote(value)
    return [value] if value else []


def _workflow_entries(text: str) -> list[tuple[int, str, str]]:
    """Return ``(line, key, value)`` for every ``node-version``/``node-version-file`` value."""
    lines = text.splitlines()
    entries: list[tuple[int, str, str]] = []
    for index, line in enumerate(lines):
        match = _YAML_KEY.match(line)
        if not match:
            continue
        indent, key, raw = len(match.group(1)), match.group(2), match.group(3)
        if raw.strip() and not raw.strip().startswith("#"):
            entries.extend((index + 1, key, value) for value in _scalar_values(raw))
            continue
        for number in range(index + 1, len(lines)):
            following = lines[number]
            if not following.strip() or following.strip().startswith("#"):
                continue
            item = _YAML_ITEM.match(following)
            if not item or len(item.group(1)) < indent:
                break
            entries.extend((number + 1, key, value) for value in _scalar_values(item.group(2)))
    return entries


def _read_engines(root: Path, invalid: list[dict]) -> str | None:
    path = root / PACKAGE_JSON
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError:
        invalid.append({"source": PACKAGE_JSON, "value": None, "reason": "invalid JSON"})
        return None
    engines = data.get("engines") if isinstance(data, dict) else None
    node = engines.get("node") if isinstance(engines, dict) else None
    if node is None:
        return None
    if not isinstance(node, str):
        invalid.append({"source": f"{PACKAGE_JSON} engines.node", "value": node, "reason": "not a string"})
        return None
    return node.strip()


def _read_nvmrc(root: Path) -> str | None:
    path = root / NVMRC
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        value = re.sub(r"\s+#.*$", "", line).strip()
        if value and not value.startswith("#"):
            return value
    return ""


def _workflow_files(root: Path) -> list[Path]:
    directory = root / WORKFLOWS_DIR
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix in (".yml", ".yaml"))


def _classify(source: str, value: str, invalid: list[dict], unresolved: list[dict]) -> list[Interval] | None:
    """Parse a pin, recording aliases and unparseable values; ``None`` means "not comparable"."""
    if _ALIAS.match(value):
        unresolved.append({"source": source, "value": value})
        return None
    intervals = parse_node_range(value) if value else None
    if intervals is None:
        invalid.append({"source": source, "value": value, "reason": "unparseable version"})
    return intervals


def audit_node_engines(root: str | Path) -> dict:
    """Compare the Node.js version pins of ``root``.

    Returns a dict with:

    - ``engines_node``: ``engines.node`` from ``package.json`` or ``None``
    - ``nvmrc``: the ``.nvmrc`` version or ``None`` (``""`` when the file is blank)
    - ``ci_node_versions``: ``{"file", "line", "value"}`` per CI ``node-version`` value
    - ``ci_node_version_files``: ``{"file", "line", "value"}`` per CI ``node-version-file``
    - ``missing``: sorted names among ``"engines"``, ``"nvmrc"`` and ``"ci"`` that pin
      nothing; empty when the repository has no Node pin or ``package.json`` at all
    - ``invalid``: ``{"source", "value", "reason"}`` for unusable pins
    - ``unresolved``: ``{"source", "value"}`` for aliases such as ``lts/*``
    - ``inconsistent``: ``{"source", "value", "conflicts_with", "expected"}`` for each
      pin that cannot be satisfied together with ``engines.node`` or, for ``.nvmrc``,
      with any of the CI versions
    - ``ok``: true when nothing is missing, invalid or inconsistent
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    invalid: list[dict] = []
    unresolved: list[dict] = []
    inconsistent: list[dict] = []

    engines = _read_engines(root, invalid)
    nvmrc = _read_nvmrc(root)
    ci_versions: list[dict] = []
    ci_files: list[dict] = []
    for path in _workflow_files(root):
        relative = path.relative_to(root).as_posix()
        for line, key, value in _workflow_entries(path.read_text(encoding="utf-8", errors="replace")):
            entry = {"file": relative, "line": line, "value": value}
            if key == "node-version-file":
                ci_files.append(entry)
            elif not value.startswith("${{"):
                ci_versions.append(entry)

    engines_ranges = _classify(f"{PACKAGE_JSON} engines.node", engines, invalid, unresolved) if engines is not None else None
    nvmrc_ranges = _classify(NVMRC, nvmrc, invalid, unresolved) if nvmrc is not None else None
    ci_ranges = []
    for entry in ci_versions:
        source = f"{entry['file']}:{entry['line']}"
        ranges = _classify(source, entry["value"], invalid, unresolved)
        if ranges is not None:
            ci_ranges.append(ranges)
        if ranges is not None and engines_ranges is not None and not ranges_overlap(ranges, engines_ranges):
            inconsistent.append(
                {"source": source, "value": entry["value"], "conflicts_with": "engines.node", "expected": engines}
            )
    for entry in ci_files:
        if not (root / entry["value"]).is_file():
            invalid.append({"source": f"{entry['file']}:{entry['line']}", "value": entry["value"], "reason": "file not found"})

    if nvmrc_ranges is not None:
        if engines_ranges is not None and not ranges_overlap(nvmrc_ranges, engines_ranges):
            inconsistent.append({"source": NVMRC, "value": nvmrc, "conflicts_with": "engines.node", "expected": engines})
        if ci_ranges and not any(ranges_overlap(nvmrc_ranges, ranges) for ranges in ci_ranges):
            inconsistent.append(
                {"source": NVMRC, "value": nvmrc, "conflicts_with": "ci", "expected": [e["value"] for e in ci_versions]}
            )

    pinned = {"engines": engines is not None, "nvmrc": nvmrc is not None, "ci": bool(ci_versions or ci_files)}
    is_node_project = (root / PACKAGE_JSON).is_file() or any(pinned.values())
    missing = sorted(name for name, present in pinned.items() if not present) if is_node_project else []

    return {
        "engines_node": engines,
        "nvmrc": nvmrc,
        "ci_node_versions": ci_versions,
        "ci_node_version_files": ci_files,
        "missing": missing,
        "invalid": invalid,
        "unresolved": unresolved,
        "inconsistent": inconsistent,
        "ok": not (missing or invalid or inconsistent),
    }
