"""Check declared Python and Node runtime versions against an EOL schedule.

Pure standard library and purely static: manifests, container images and CI
configuration are read as text and never imported or executed.
:func:`checkRuntimeEndOfLife` takes a mapping of repository-relative paths to
file contents and a caller-supplied end-of-life ``schedule``, and returns one
:class:`RuntimeEolFinding` per declared runtime version that is past or near
end of life.

Files
-----
``files`` is a mapping of repository-relative POSIX path to file content: the
file text, bytes, a sequence of lines (joined with ``"\\n"``), or ``None`` to
read the file at the key's path on disk (missing and unreadable files are
skipped).  Backslashes are accepted as separators and a leading ``./`` is
dropped.  A directory path (``str`` or ``Path``) may be given instead, in
which case the candidate files below it are walked in sorted order.

Only Python and Node declarations are inspected:

- ``pyproject.toml``: ``project.requires-python`` and the ``python`` key of
  ``tool.poetry.dependencies``;
- ``package.json``: ``engines.node``; ``engines.pnpm`` and other fields are
  ignored;
- ``.python-version`` and ``.nvmrc``: one pinned version per line, with
  blank lines and ``#`` comments ignored;
- Dockerfiles (``Dockerfile``, ``Dockerfile.*`` and ``*.Dockerfile`` in any
  directory): the tag of ``FROM`` images named ``python`` or ``node``;
- CI configuration (``.github/workflows/*.yml``/``*.yaml``, ``.gitlab-ci.yml``,
  ``.circleci/config.yml``, ``.travis.yml``): ``python-version`` and
  ``node-version`` keys (scalar, flow list or block list values), Travis
  ``python`` and ``node_js`` keys, and ``image:``/``container:`` images.
  YAML is scanned as plain text, so no YAML dependency is needed.

Other files in ``files`` are ignored.  GitHub expressions (``${{ ... }}``),
``$VARIABLES`` and image tags without a version (``latest``, ``lts-alpine``)
are skipped silently.

Declared versions
-----------------
A declaration is resolved to the lowest version it admits, since that is the
oldest runtime the project claims to support: ``>=3.9,<4`` is ``3.9``,
``^18 || ^20`` is ``18``, ``~=3.11.0`` is ``3.11``, ``3.12.x`` is ``3.12``
and ``go1.21.0`` is ``1.21.0``.  Upper bounds and exclusions (``<``, ``<=``,
``!=``) are ignored, and so are the upper bounds implied by ``~=`` and
wildcard equality.  Release cycles are ``major.minor`` for Python (``3.12``)
and the major for Node (``18``), so ``18.17.0`` is cycle ``18``.  A Node
version with a minor (``18.17``) uses the narrower cycle when the schedule
lists it and the major is not listed.  A declaration that names no cycle
(``3.x``, ``lts/*``, ``latest``) is skipped, as are declarations starting
with a calendar date such as a ``node_modules/<pkg>: 2026-01-01`` entry.

The schedule
------------
``schedule`` is a mapping naming the supported runtimes, case-insensitively,
as ``python`` and ``node`` (``nodejs`` and ``node.js`` are also accepted).
Each runtime maps release cycles to their end-of-life date: an ISO date
string, a :class:`datetime.date` or :class:`datetime.datetime`, a mapping
with an ``eol``, ``end_of_life``, ``eol_date``, ``date``, ``end``,
``end_date`` or ``until`` key (optionally with a non-negative integer
``warn_days`` replacing the default for that cycle), or a sequence of
per-cycle mappings carrying a ``cycle`` or ``version`` key.  Cycles may be
written as strings (``"3.12"``), numbers (``18``, ``3.12``) or ``v3.12``.  An
end-of-life value of ``None`` or an empty string means no end of life is
announced, so the cycle is supported.  A malformed schedule, date or
``warn_days`` raises :class:`ValueError`; a ``schedule`` or ``files`` of the
wrong type raises :class:`TypeError`.  A runtime missing from the schedule
or a cycle missing from its runtime is treated as unlisted.

Classification
--------------
Each declaration is judged against ``today`` (a :class:`datetime.date`,
:class:`datetime.datetime` or ISO date string, defaulting to today's date)
and ``warn_days`` (default :data:`DEFAULT_WARN_DAYS`, 180):

- ``eol``: the end-of-life date is today or already passed;
- ``near_eol``: fewer than ``warn_days`` days remain;
- ``supported``: ``warn_days`` or more days remain, or no end of life is
  announced;
- ``unknown``: the cycle is not listed in the schedule, so it cannot be
  shown to be supported.

Only ``eol`` and ``near_eol`` statuses are reported.  Findings are sorted by
runtime in :data:`RUNTIMES` order, then by cycle, path, source and declared
version, so results never depend on input order or the filesystem.  A finding
holds ``runtime``, ``cycle``, ``version`` (the resolved lowest version),
``declared``, ``status``, ``eol`` (ISO date or ``None``), ``days_remaining``
(``None`` when no end of life is announced), ``warn_days``, ``path``,
``source`` and ``message``.
"""

from __future__ import annotations

import json
import os
import re
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_WARN_DAYS",
    "EOL",
    "NEAR_EOL",
    "RUNTIMES",
    "STATUSES",
    "SUPPORTED",
    "UNKNOWN",
    "RuntimeEolFinding",
    "checkRuntimeEndOfLife",
    "check_runtime_end_of_life",
    "lowestVersion",
    "lowest_version",
]

#: Days before end of life that count as near end of life unless overridden.
DEFAULT_WARN_DAYS = 180

#: Finding statuses, in report order.
EOL = "eol"
NEAR_EOL = "near_eol"
SUPPORTED = "supported"
UNKNOWN = "unknown"
STATUSES: tuple[str, ...] = (EOL, NEAR_EOL, SUPPORTED, UNKNOWN)

#: Runtimes that are checked, in report order.
RUNTIMES: tuple[str, ...] = ("python", "node")

#: Version components that identify a release cycle.
_CYCLE_PARTS = {"python": 2, "node": 1}

#: Runtime names accepted in a schedule, lower-cased, to their canonical name.
_RUNTIME_ALIASES = {"python": "python", "node": "node", "nodejs": "node", "node.js": "node"}

#: Keys that may hold the end-of-life date of a cycle entry.
_EOL_KEYS = ("eol", "end_of_life", "eol_date", "date", "end", "end_date", "until")

#: Container image name (last path component) to runtime.
_IMAGE_RUNTIMES = {"python": "python", "node": "node"}

#: Tag prefixes that name an image variant before the version (``alpine3.18``).
_IMAGE_VARIANTS = ("alpine", "bookworm", "bullseye", "buster", "slim", "trixie")

_WORKFLOW_KEYS = {"python-version": "python", "node-version": "node"}
_TRAVIS_KEYS = {"python": "python", "node_js": "node"}
_CI_FILES = (".gitlab-ci.yml", ".circleci/config.yml", ".travis.yml")
_VERSION_FILES = {".python-version": "python", ".nvmrc": "node"}

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)*")
_OPERATOR_SPACE_RE = re.compile(r"([<>=!~^])\s+")
_RANGE_BOUNDARY_RE = re.compile(r"(?<=\d)\s*-\s*(?=\d)")
_FROM_RE = re.compile(r"^FROM\s+(?:--\S+\s+)*(\S+)", re.IGNORECASE)
_IMAGE_KEY_RE = re.compile(r"^(?:-\s+)?(?:image|container)\s*:\s*(\S.*)$")
_DOCKERFILE_NAME_RE = re.compile(r"^(?:Dockerfile(?:\..*)?|.*\.Dockerfile)$")
#: BuildKit-style file names: ``Dockerfile-jvm``, ``.Dockerfile``, ``docs.dockerfile``.
_IMAGE_TAG_RE = re.compile(r"^(?:Dockerfile[-_].+|.*\.dockerfile|\.Dockerfile)$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TEMPLATE_RE = re.compile(r"\${{.*?}}|\$\{[^}]*}|\$[A-Za-z_][A-Za-z0-9_]*|\$[0-9]")
_OS_TAG_RE = re.compile(r"[a-z][a-z0-9_]*")
#: Tokens that name a distribution rather than a version.
_QUALIFIERS = frozenset(
    {"pypy", "cpython", "jython", "graalpy", "ironpython", "python", "go", "node", "nodejs", "v"}
)

Release = tuple[int, ...]
Pin = tuple[str, str, str, str]  # (path, source, runtime, declared spec)
CycleEntry = tuple[date | None, int | None]  # (end of life, warn_days override)
CycleKey = tuple[str, Release]  # (cycle as written, numeric release)


def _release(text: str) -> Release:
    return tuple(int(part) for part in text.split("."))


def _is_templated(text: str) -> bool:
    """Whether ``text`` holds a ``${{ ... }}`` expression or a ``$VARIABLE``."""
    return "$" in text


def _clauses(spec: str) -> Iterable[str]:
    """Yield the clauses of ``spec``: split at ``||``, commas and whitespace."""
    for alternative in spec.split("||"):
        alternative = _OPERATOR_SPACE_RE.sub(r"\1", alternative)
        yield from re.split(r"[,\s]+", alternative)


def _requirement(clause: str, runtime: str | None = None) -> str | None:
    """Return the version a single ``clause`` requires at minimum, if any.

    Upper-bound and exclusion clauses (``<``, ``<=``, ``!=``) name no lower
    bound.  The upper bounds implied by ``~=`` and wildcard equality
    (``==3.12.*``, ``!=3.12.*``) are dropped so only the lower bound of the
    admitted range remains.
    """
    if clause.startswith(("<", "!~", "!=")):
        return None
    if clause.startswith("~="):
        # ``~=X.Y.Z`` admits ``X.Y.*``; ``~=X.Y`` admits ``X.*`` (Python), while a
        # Node major ``~=18.0`` admits ``18.*``.
        match = _NUMBER_RE.search(clause)
        parts = match.group(0).split(".") if match else []
        if len(parts) == 2 and runtime == "node":
            return parts[0]
        return ".".join(parts[:-1]) if len(parts) >= 3 else None
    match = _NUMBER_RE.search(clause)
    if not match:
        return None
    # A wildcard (``3.12.x``, ``18.*``), a wildcard equality (``==18.x``) and a
    # plain version all start with the same numeric prefix; the prefix is the
    # lowest admitted version.  Extra components after the number are ignored.
    return match.group(0)


def lowest_version(spec: str) -> str | None:
    """Return the lowest version admitted by ``spec``, or ``None`` if it names none.

    Understands PEP 440 and npm/Poetry styles: ``>=3.8,<4``, ``^16.0.0``,
    ``~=3.11``, ``18.x``, ``^14 || ^16``, ``go1.21.0`` and ``openjdk8``.
    Upper-bound and exclusion clauses (``<``, ``<=``, ``!=``) are ignored.
    """
    candidates: list[str] = []
    for clause in _clauses(spec):
        candidate = _requirement(clause)
        if candidate:
            candidates.append(candidate)
    if not candidates:
        return None
    return min(candidates, key=_release)


lowestVersion = lowest_version


def _lowest_for(runtime: str, spec: str) -> str | None:
    """``lowest_version`` with runtime-specific ``~=`` compat-operator bounds."""
    candidates: list[str] = []
    for clause in _clauses(spec):
        candidate = _requirement(clause, runtime)
        if candidate:
            candidates.append(candidate)
    if not candidates:
        return None
    return min(candidates, key=_release)


# ---------------------------------------------------------------------------
# Schedule


def _parse_date(value: object, context: str) -> date | None:
    """Return the date named by ``value``; ``None`` or empty text means undated."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return date.fromisoformat(text)
        except ValueError:
            pass
    raise ValueError(f"{context}: not an ISO date: {value!r}")


def _format_cycle(value: object, context: str) -> CycleKey:
    """Return ``(cycle as written, numeric release)`` for a schedule key."""
    if isinstance(value, bool):
        raise ValueError(f"{context}: invalid release cycle {value!r}")
    if isinstance(value, int) and value >= 0:
        return str(value), (value,)
    if isinstance(value, float) and value == value and value >= 0:
        text = repr(int(value)) if value.is_integer() else repr(value)
        return text, _release(text)
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in ("v", "V"):
            text = text[1:]
        if text.endswith(".x") or text.endswith(".*"):
            # A cycle may be written in range form: ``"3.x"`` is major 3,
            # ``"3.12.x"`` is 3.12 and ``"18.x"`` is 18.
            text = text[:-2]
        parts = text.split(".")
        allowed = text.lower() == "x" or all(part.isdigit() for part in parts)
        if allowed and text and len(parts) <= 3:
            release = tuple(0 if part.lower() == "x" else int(part) for part in parts)
            return ".".join(map(str, release)), release
    raise ValueError(f"{context}: invalid release cycle {value!r}")


def _warn_days(value: object, context: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{context}: warn_days must be a non-negative integer, got {value!r}")
    return value


def _entry(value: object, context: str) -> CycleEntry:
    if isinstance(value, Mapping):
        present = [key for key in _EOL_KEYS if key in value]
        if not present:
            raise ValueError(f"{context}: cycle entry has no end-of-life date")
        eol = _parse_date(value[present[0]], f"{context} {present[0]}")
        return eol, _warn_days(value.get("warn_days"), context)
    if isinstance(value, (list, tuple, set, frozenset)):
        # A list such as ``[2024, 10, 7]`` is not a date.
        raise ValueError(f"{context}: cycle entry must be a date or a mapping, got {value!r}")
    return _parse_date(value, context), None


def _cycle_entries(raw: object, context: str) -> dict[CycleKey, CycleEntry]:
    entries: dict[CycleKey, CycleEntry] = {}
    if isinstance(raw, Mapping):
        items: Iterable[tuple[object, object]] = raw.items()
    elif isinstance(raw, Iterable) and not isinstance(raw, (str, bytes, bytearray)):
        pairs: list[tuple[object, object]] = []
        for item in raw:
            if not isinstance(item, Mapping):
                raise ValueError(f"{context}: cycle entries must be mappings, got {item!r}")
            cycle = next((item[key] for key in ("cycle", "version") if key in item), None)
            if cycle is None:
                raise ValueError(f"{context}: cycle entry has no 'cycle' or 'version' key")
            pairs.append((cycle, item))
        items = pairs
    else:
        raise ValueError(
            f"{context}: expected a mapping of cycle to end-of-life date, got {raw!r}"
        )
    for raw_cycle, value in items:
        key = _format_cycle(raw_cycle, context)
        entries[key] = _entry(value, f"{context} {key[0]}")
    return entries


def _schedule(schedule: object) -> dict[str, dict[CycleKey, CycleEntry]]:
    """Return ``{runtime: {cycle: (end of life, warn_days)}}`` for the checked runtimes."""
    if not isinstance(schedule, Mapping):
        raise TypeError(f"schedule must be a mapping, got {type(schedule).__name__}")
    resolved: dict[str, dict[CycleKey, CycleEntry]] = {}
    for raw_runtime, raw_cycles in schedule.items():
        if not isinstance(raw_runtime, str):
            raise ValueError(f"runtime names must be strings, got {raw_runtime!r}")
        runtime = _RUNTIME_ALIASES.get(raw_runtime.strip().lower())
        if runtime is None:
            continue
        entries = _cycle_entries(raw_cycles, raw_runtime)
        resolved.setdefault(runtime, {}).update(entries)
    return resolved


# ---------------------------------------------------------------------------
# File contents


def _read_regular(key: str) -> str | None:
    """Read ``key`` as UTF-8 text if it is a regular file, else ``None``."""
    if not key:
        return None
    try:
        if not os.path.isfile(key):
            return None
        with open(key, "rb") as handle:
            data = handle.read()
    except OSError:
        return None
    return data.decode("utf-8", errors="replace")


def _lines_text(lines: Sequence[object]) -> str:
    parts: list[str] = []
    for line in lines:
        if isinstance(line, (bytes, bytearray, memoryview)):
            parts.append(bytes(line).decode("utf-8", errors="replace"))
        elif isinstance(line, str):
            parts.append(line)
        else:
            raise TypeError(f"file lines must be strings, got {type(line).__name__}")
    return "\n".join(parts)


def _file_text(key: str, source: object) -> str | None:
    """Return the text for one entry of ``files``."""
    if source is None:
        return _read_regular(key)
    if isinstance(source, str):
        return source
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source).decode("utf-8", errors="replace")
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes, bytearray)):
        return _lines_text(source)
    raise TypeError(
        f"file content must be text, bytes or a sequence of lines, got {type(source).__name__}"
    )


def _report_path(raw: str) -> str:
    """Return a file key in report form: POSIX separators, no leading ``./``."""
    path = raw.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def _image_tag(path: str) -> bool:
    """Whether ``path`` is a Dockerfile-like file.

    Besides ``Dockerfile``, ``Dockerfile.*`` and ``*.Dockerfile`` in any
    directory, the BuildKit spellings ``Dockerfile-<tag>``, ``Dockerfile_<tag>``,
    ``*.dockerfile`` and ``.Dockerfile`` are recognised.
    """
    name = path.rsplit("/", 1)[-1]
    return bool(_DOCKERFILE_NAME_RE.match(name) or _IMAGE_TAG_RE.match(name))


def _is_candidate(path: str) -> bool:
    """Whether a repository-relative path is a file this checker reads."""
    name = path.rsplit("/", 1)[-1]
    if name in ("pyproject.toml", "package.json") or name in _VERSION_FILES:
        return True
    if path in _CI_FILES or _image_tag(path):
        return True
    parts = path.split("/")
    return (
        len(parts) == 3
        and parts[0] == ".github"
        and parts[1] == "workflows"
        and name.endswith((".yml", ".yaml"))
    )


def _walk_directory(root: Path) -> list[str]:
    """Return the sorted POSIX paths of the files below ``root``."""
    root_str = str(root)
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(dirnames)
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            if os.path.isfile(full):
                found.append(Path(full).relative_to(root_str).as_posix())
    return found


def _iter_files(files: object) -> list[tuple[str, str]]:
    """Return ``(reported path, text)`` for every candidate file in ``files``."""
    if isinstance(files, (str, os.PathLike)):
        root = Path(files)
        if not root.is_dir():
            return []
        pairs: list[tuple[str, str]] = []
        for rel in _walk_directory(root):
            if not _is_candidate(rel):
                continue
            text = _read_regular(os.path.join(str(root), *rel.split("/")))
            if text is not None:
                pairs.append((rel, text))
        return pairs
    if isinstance(files, Mapping):
        entries: list[tuple[str, str]] = []
        for raw_key, source in files.items():
            if not isinstance(raw_key, str):
                raise TypeError(f"file paths must be strings, got {type(raw_key).__name__}")
            path = _report_path(raw_key)
            if not _is_candidate(path):
                continue
            text = _file_text(raw_key, source)
            if text is not None:
                entries.append((path, text))
        return entries
    raise TypeError(f"files must be a mapping or a directory path, got {type(files).__name__}")


# ---------------------------------------------------------------------------
# Declarations


def _pyproject_pins(path: str, text: str) -> list[Pin]:
    try:
        data = tomllib.loads(text)
    except (ValueError, tomllib.TOMLDecodeError):
        return []
    project = data.get("project") if isinstance(data.get("project"), dict) else {}
    requires_python = project.get("requires-python")
    pins: list[Pin] = []
    if isinstance(requires_python, str):
        pins.append((path, "project.requires-python", "python", requires_python))
    tool = data.get("tool") if isinstance(data.get("tool"), dict) else {}
    poetry = tool.get("poetry") if isinstance(tool.get("poetry"), dict) else {}
    dependencies = poetry.get("dependencies")
    if isinstance(dependencies, dict):
        for name, value in sorted(dependencies.items()):
            spec = value.get("version") if isinstance(value, dict) else value
            if isinstance(name, str) and name.lower() == "python" and isinstance(spec, str):
                pins.append((path, f"tool.poetry.dependencies.{name}", "python", spec))
    return pins


def _package_json_pins(path: str, text: str) -> list[Pin]:
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return []
    engines = data.get("engines") if isinstance(data, dict) else None
    spec = engines.get("node") if isinstance(engines, dict) else None
    if isinstance(spec, str):
        return [(path, "engines.node", "node", spec)]
    return []


def _version_file_pins(path: str, text: str, runtime: str) -> list[Pin]:
    pins: list[Pin] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        value = raw.split("#", 1)[0].strip()
        if value:
            pins.append((path, str(lineno), runtime, value))
    return pins


def _image_pin(path: str, lineno: int, image: str) -> Pin | None:
    """Return a pin for a container image such as ``python:3.9-slim``.

    Only tags that start with a version count; ``latest``, ``lts-alpine``,
    untagged images and templated values are skipped.
    """
    image = image.strip()
    if not image or _is_templated(image):
        return None
    image = image.split("@", 1)[0]
    tail = image.rsplit("/", 1)[-1]
    name, _, tag = tail.partition(":") if ":" in tail else (tail, "", "")
    runtime = _IMAGE_RUNTIMES.get(name.lower())
    if runtime is None:
        return None
    tag = tag.lower()
    changed = True
    while changed:
        changed = False
        for variant in _IMAGE_VARIANTS:
            if tag.startswith(variant):
                tag = tag[len(variant) :].lstrip("-_.+")
                changed = True
                break
    version = _NUMBER_RE.match(tag)
    if version is None:
        return None
    return (path, str(lineno), runtime, version.group(0))


def _dockerfile_pins(path: str, text: str) -> list[Pin]:
    pins: list[Pin] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        match = _FROM_RE.match(raw.strip())
        pin = _image_pin(path, lineno, match.group(1)) if match else None
        if pin:
            pins.append(pin)
    return pins


def _strip_comment(line: str) -> str:
    quote = None
    for index, char in enumerate(line):
        if quote:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == "#" and (index == 0 or line[index - 1].isspace()):
            return line[:index]
    return line


def _unquote(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1].strip()
    return text


def _yaml_values(lines: list[str], index: int, value: str) -> list[tuple[int, str]]:
    """Return ``(lineno, value)`` for a key's scalar, flow list or block list."""
    if value.startswith("[") and value.endswith("]"):
        return [(index + 1, _unquote(item)) for item in value[1:-1].split(",") if item.strip()]
    if value:
        return [(index + 1, _unquote(value))]
    line = lines[index]
    key_indent = len(line) - len(line.lstrip(" "))
    found: list[tuple[int, str]] = []
    for offset, item in enumerate(lines[index + 1 :], start=index + 2):
        stripped = item.strip()
        if not stripped:
            continue
        indent = len(item) - len(item.lstrip(" "))
        if indent < key_indent or not stripped.startswith("-"):
            break
        found.append((offset, _unquote(stripped[1:])))
    return found


def _quote_image_values(lines: list[str]) -> list[str]:
    """Quote unquoted ``image:``/``container:`` values that carry a tag.

    ``image: cimg/node:16.20`` is valid YAML only when quoted: unquoted, the
    value reads as a nested mapping (and the second ``:`` would otherwise
    match the ``node:`` runtime key).  Quoting it lets the regular image
    handling see it; lines that are already quoted or templated are unchanged.
    """
    fixed: list[str] = []
    for line in lines:
        match = _IMAGE_KEY_RE.match(line.strip())
        if match is None:
            fixed.append(line)
            continue
        value = match.group(1).strip()
        head = line[: line.index(":") + 1]
        if value[:1] in "\"'" or _is_templated(value):
            fixed.append(line)
            continue
        fixed.append(f"{head} \"{value}\"")
    return fixed


def _ci_pins(path: str, text: str, keys: Mapping[str, str]) -> list[Pin]:
    lines = _quote_image_values([_strip_comment(raw).rstrip() for raw in text.splitlines()])
    key_re = re.compile(r"^(?:-\s+)?(" + "|".join(map(re.escape, keys)) + r")\s*:(.*)$")
    pins: list[Pin] = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        image = _IMAGE_KEY_RE.match(stripped)
        if image:
            pin = _image_pin(path, index + 1, _unquote(image.group(1)))
            if pin:
                pins.append(pin)
            continue
        match = key_re.match(stripped)
        if not match:
            continue
        for lineno, value in _yaml_values(lines, index, match.group(2).strip()):
            if value and not _is_templated(value):
                pins.append((path, str(lineno), keys[match.group(1)], value))
    return pins


def _pins_for(path: str, text: str) -> list[Pin]:
    """Return every runtime pin declared in the candidate file ``path``."""
    name = path.rsplit("/", 1)[-1]
    if name == "pyproject.toml":
        return _pyproject_pins(path, text)
    if name == "package.json":
        return _package_json_pins(path, text)
    if name in _VERSION_FILES:
        return _version_file_pins(path, text, _VERSION_FILES[name])
    if _image_tag(path):
        return _dockerfile_pins(path, text)
    return _ci_pins(path, text, _TRAVIS_KEYS if name == ".travis.yml" else _WORKFLOW_KEYS)


# ---------------------------------------------------------------------------
# Classification


def _dated(text: str) -> bool:
    """Whether ``text`` is an ISO date such as a ``node_modules`` release date."""
    return bool(_ISO_DATE_RE.match(text))


def _variant(token: str) -> bool:
    """Whether ``token`` names a container variant, not a runtime qualifier."""
    text = token.lower()
    return bool(_OS_TAG_RE.fullmatch(text)) and text not in _QUALIFIERS


def _cycle_key(schedule: Mapping[CycleKey, CycleEntry], cycle_text: str) -> CycleKey | None:
    """Return the schedule key written as ``cycle_text``, else the numeric match."""
    key = _format_cycle(cycle_text, "version")
    if key in schedule:
        return key
    return next((known for known in schedule if known[1] == key[1]), None)


def _resolve_cycle(
    runtime: str, version: str, schedule: Mapping[CycleKey, CycleEntry]
) -> tuple[str, CycleKey | None]:
    """Return ``(cycle, schedule key)`` for ``version``, or ``("", None)``."""
    parts = version.split(".")
    width = _CYCLE_PARTS[runtime]
    if len(parts) < width:
        return "", None
    if runtime == "node" and len(parts) > width:
        narrower = ".".join(str(int(part)) for part in parts[: width + 1])
        key = _cycle_key(schedule, narrower)
        if key is not None:
            return key[0], key
    cycle = ".".join(str(int(part)) for part in parts[:width])
    return cycle, _cycle_key(schedule, cycle)


def _require_date(today: object) -> date:
    if isinstance(today, datetime):
        return today.date()
    if isinstance(today, date):
        return today
    if isinstance(today, str):
        try:
            return date.fromisoformat(today)
        except ValueError:
            pass
    raise ValueError(f"today must be a date or an ISO date string, got {today!r}")


def _require_warn_days(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"warn_days must be a non-negative integer, got {value!r}")
    return value


@dataclass(frozen=True)
class RuntimeEolFinding:
    """One Python or Node runtime past or near end of life.

    ``status`` is :data:`EOL` (the end-of-life date is today or already
    passed) or :data:`NEAR_EOL` (fewer than ``warn_days`` days remain);
    :func:`checkRuntimeEndOfLife` reports only those two.  ``eol`` is the
    release cycle's ISO end-of-life date, ``days_remaining`` the days from
    the as-of date to ``eol`` (negative once passed), ``warn_days`` the
    near-EOL threshold that applied, ``path`` the repository-relative POSIX
    path, ``source`` the field, line number or CI key, ``declared`` the
    declared range and ``version`` the lowest version it admits.
    """

    runtime: str
    cycle: str
    version: str | None
    declared: str
    status: str
    eol: str | None
    days_remaining: int | None
    warn_days: int
    path: str
    source: str
    message: str

    @property
    def is_finding(self) -> bool:
        """Whether the runtime is past or near end of life."""
        return self.status in (EOL, NEAR_EOL)

    @property
    def severity(self) -> str:
        """``"error"`` for end of life, ``"warning"`` for near end of life."""
        return "error" if self.status == EOL else "warning"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _message(runtime: str, cycle: str, declared: str, status: str, eol: date | None, remaining: int | None) -> str:
    label = f"{runtime.capitalize()} {cycle}"
    if status == UNKNOWN:
        return f"{label} (declared {declared!r}) is not listed in the EOL schedule"
    if status == EOL:
        when = "today" if remaining == 0 else "already passed"
        return f"{label} reached end of life on {eol.isoformat()} ({when}; declared {declared!r})"
    if remaining is None:
        return f"{label} is near end of life (declared {declared!r})"
    return (
        f"{label} reaches end of life on {eol.isoformat()} in {remaining} days "
        f"(declared {declared!r})"
    )


def _classify(
    runtime: str,
    declared: str,
    schedule: Mapping[CycleKey, CycleEntry],
    as_of: date,
    warn_days: int,
) -> RuntimeEolFinding | None:
    """Classify one declaration; ``None`` when it names no runtime cycle."""
    declared = declared.strip()
    if _dated(declared):
        # ``node_modules/<pkg>: 2026-01-01`` dependency entries share the key shape.
        return None
    raw = declared
    for match in _TEMPLATE_RE.finditer(declared):
        declared = declared[: match.start()] + declared[match.end() :]
    declared = " ".join(_RANGE_BOUNDARY_RE.sub(" ", declared).split())
    if not declared:
        return None
    tokens = list(_clauses(declared))
    if not tokens or all(token.startswith(("<", "!")) for token in tokens):
        return None
    if _variant(tokens[0]):
        # A container tag variant such as ``alpine3.18`` or ``bookworm-slim``.
        return None
    version = _lowest_for(runtime, declared)
    if version is None:
        return None
    cycle, key = _resolve_cycle(runtime, version, schedule)
    if not cycle or key is None:
        return None
    eol, per_cycle_warn = schedule[key]
    threshold = warn_days if per_cycle_warn is None else per_cycle_warn
    remaining = (eol - as_of).days if eol is not None else None
    if remaining is None or remaining >= threshold:
        return None
    status = EOL if remaining <= 0 else NEAR_EOL
    return RuntimeEolFinding(
        runtime=runtime,
        cycle=cycle,
        version=version,
        declared=raw,
        status=status,
        eol=eol.isoformat() if eol is not None else None,
        days_remaining=remaining,
        warn_days=threshold,
        path="",
        source="",
        message=_message(runtime, cycle, raw, status, eol, remaining),
    )


def checkRuntimeEndOfLife(
    files: object,
    schedule: object,
    *,
    today: object = None,
    warn_days: int = DEFAULT_WARN_DAYS,
) -> list[RuntimeEolFinding]:
    """Return EOL and near-EOL findings for runtimes declared in ``files``.

    Args:
        files: A mapping of repository-relative path to file text (bytes, a
            sequence of lines, or ``None`` to read the key's path on disk),
            or a repository directory path to walk.  See the module
            docstring for the files that are read and the declarations
            recognised.
        schedule: Mapping of runtime name (``python``, ``node``) to a mapping
            (or sequence of mappings) of release cycle to end-of-life date.
        today: Date to judge the schedule against, as a :class:`datetime.date`
            or ISO string.  Defaults to :func:`datetime.date.today`.
        warn_days: Days before end of life that count as :data:`NEAR_EOL`.
            A cycle entry in ``schedule`` may override it with ``warn_days``.

    Returns:
        A list of :class:`RuntimeEolFinding` with status :data:`EOL` or
        :data:`NEAR_EOL`, sorted by runtime in :data:`RUNTIMES` order, then
        cycle, path, source and declared version.  Duplicate declarations in
        the same field are reported once.

    Raises:
        TypeError: When ``files`` is not a mapping or path, a file path key
            or file content has an unsupported type, or ``schedule`` is not
            a mapping.
        ValueError: When ``schedule``, one of its dates or ``warn_days`` is
            malformed, or ``today`` is not a date.
    """
    as_of = date.today() if today is None else _require_date(today)
    threshold = _require_warn_days(warn_days)
    tables = _schedule(schedule)
    found: dict[tuple[str, str, str, str, str], RuntimeEolFinding] = {}
    for path, text in _iter_files(files):
        for pin_path, source, runtime, declared in _pins_for(path, text):
            finding = _classify(
                runtime, declared, tables.get(runtime, {}), as_of, threshold
            )
            if finding is None:
                continue
            finding = RuntimeEolFinding(
                **{**finding.to_dict(), "path": pin_path, "source": source}
            )
            key = (runtime, finding.cycle, pin_path, source, finding.declared)
            found[key] = finding
    return sorted(
        found.values(),
        key=lambda f: (
            RUNTIMES.index(f.runtime),
            _release(f.cycle),
            f.cycle,
            f.path,
            f.source,
            _release(f.version) if f.version and f.version[0].isdigit() else (),
            f.declared,
        ),
    )


# Snake-case alias for call sites that do not use the advertised camelCase name.
check_runtime_end_of_life = checkRuntimeEndOfLife
