"""Deterministic, offline drift check of declared toolchain versions.

``check_toolchain_matrix`` collects the Python, Node, Go and Rust versions a
repository declares in its root manifests and CI workflows:

- ``pyproject.toml``: ``[project] requires-python`` and
  ``[tool.poetry.dependencies] python`` (constraints);
- ``.python-version``: one pinned version per line;
- ``package.json``: ``engines.node`` (constraint);
- ``.nvmrc``: pinned Node version;
- ``go.mod``: ``go`` directive (minimum) and ``toolchain`` directive (pin);
- ``rust-toolchain.toml``: ``[toolchain] channel`` (pin);
- ``.github/workflows/*.yml``/``*.yaml``: ``python-version``, ``node-version``,
  ``go-version`` and ``toolchain`` (Rust) values, including matrix lists (pins).

Declarations are compared per tool and reported as:

- ``ENV001`` (``warn``): two sources pin versions with no common prefix, e.g.
  ``.nvmrc`` says ``20`` while every CI job uses ``18``;
- ``ENV002`` (``error``): a pinned version cannot satisfy a declared
  constraint, e.g. CI tests ``3.10`` while ``requires-python = ">=3.11"``;
- ``ENV003`` (``warn``): a source file could not be read or parsed.

Values that are not plain versions or simple constraints (``stable``,
``lts/*``, ``${{ matrix.python }}``) are recorded when safe but never compared.
Values containing characters outside a small version alphabet, longer than 64
characters, or holding a 16+ character word run (token-like) are dropped so
that no secret-like text reaches the report.
"""

from __future__ import annotations

import json
import re
import stat
import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

WARN = "warn"
ERROR = "error"

ENV001 = "ENV001"
ENV002 = "ENV002"
ENV003 = "ENV003"

PIN = "pin"
CONSTRAINT = "constraint"
MINIMUM = "minimum"

MAX_FILE_BYTES = 1_048_576

_SAFE_VALUE = re.compile(r"[A-Za-z0-9.*^~<>=!|, /_+-]{1,64}")
_TOKEN_LIKE = re.compile(r"\w{16,}")
_CLAUSE = re.compile(r"(~=|===|==|!=|<=|>=|<|>|=|\^|~)?\s*([^\s,|<>=!~^]+)")
_HYPHEN_RANGE = re.compile(r"(\S+)\s+-\s+(\S+)")
_WILDCARDS = frozenset({"x", "X", "*"})
_GO_DIRECTIVE = re.compile(r"^\s*(go|toolchain)\s+(\S+)\s*(?://.*)?$")
_WORKFLOW_KEY = re.compile(
    r"^(\s*)(?:-\s+)?(python-version|node-version|go-version|toolchain)\s*:\s*(.*)$"
)
_WORKFLOW_TOOLS = {
    "python-version": "python",
    "node-version": "node",
    "go-version": "go",
    "toolchain": "rust",
}

Version = tuple[int, ...]
Clause = tuple[str, Version]


@dataclass(frozen=True)
class VersionDeclaration:
    """One version value declared for ``tool`` at ``source:line``.

    ``kind`` is ``"pin"`` (a concrete version to run), ``"constraint"`` (a
    range such as ``>=3.11``) or ``"minimum"`` (a bare lower bound, as in the
    ``go.mod`` ``go`` directive). ``line`` is 1-based, or 0 when unknown.
    """

    tool: str
    source: str
    line: int
    value: str
    kind: str


@dataclass(frozen=True)
class DriftFinding:
    """A drift or readability problem between declared toolchain versions."""

    rule_id: str
    severity: str
    tool: str
    sources: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class MatrixReport:
    """Sorted declarations and findings produced by ``check_toolchain_matrix``."""

    declarations: tuple[VersionDeclaration, ...]
    findings: tuple[DriftFinding, ...]

    @property
    def has_drift(self) -> bool:
        """Whether any ``ENV001``/``ENV002`` version drift was found."""
        return any(f.rule_id in (ENV001, ENV002) for f in self.findings)

    @property
    def tools(self) -> tuple[str, ...]:
        """Sorted names of the tools with at least one declaration."""
        return tuple(sorted({d.tool for d in self.declarations}))


class _Unreadable(Exception):
    """Raised by source readers when a file cannot be parsed."""


Reader = Callable[[str, str], list[VersionDeclaration]]


def check_toolchain_matrix(repo_root: Path) -> MatrixReport:
    """Compare toolchain versions declared under ``repo_root`` and flag drift.

    Only files directly at the documented locations are read; nothing is
    executed and no network access is made. A missing or non-directory root
    yields an empty report. Declarations are sorted by
    ``(tool, source, line, value, kind)`` and findings by
    ``(tool, rule_id, sources, message)``, so equal inputs give equal reports.
    """
    root = Path(repo_root).resolve()
    if not root.is_dir():
        return MatrixReport((), ())

    declarations: list[VersionDeclaration] = []
    findings: list[DriftFinding] = []
    for relpath, tool, reader in _sources(root):
        try:
            text = _read_text(root, relpath)
            if text is not None:
                declarations.extend(reader(relpath, text))
        except _Unreadable as exc:
            findings.append(
                DriftFinding(ENV003, WARN, tool, (relpath,), f"{relpath}: {exc}")
            )

    for tool in sorted({d.tool for d in declarations}):
        findings.extend(_compare([d for d in declarations if d.tool == tool]))

    declarations.sort(key=lambda d: (d.tool, d.source, d.line, d.value, d.kind))
    findings.sort(key=lambda f: (f.tool, f.rule_id, f.sources, f.message))
    return MatrixReport(tuple(declarations), tuple(dict.fromkeys(findings)))


def _sources(root: Path) -> list[tuple[str, str, Reader]]:
    sources: list[tuple[str, str, Reader]] = [
        ("pyproject.toml", "python", _read_pyproject),
        (".python-version", "python", _read_python_version),
        ("package.json", "node", _read_package_json),
        (".nvmrc", "node", _read_nvmrc),
        ("go.mod", "go", _read_go_mod),
        ("rust-toolchain.toml", "rust", _read_rust_toolchain),
    ]
    workflows = root / ".github" / "workflows"
    if workflows.is_dir() and not workflows.is_symlink():
        names = sorted(
            p.name for p in workflows.iterdir() if p.suffix in (".yml", ".yaml")
        )
        sources.extend((f".github/workflows/{n}", "ci", _read_workflow) for n in names)
    return sources


def _read_text(root: Path, relpath: str) -> str | None:
    """Return the file's text, ``None`` when absent, or raise ``_Unreadable``."""
    path = root / relpath
    try:
        info = path.lstat()
    except OSError:
        return None
    if stat.S_ISLNK(info.st_mode):
        try:
            path.resolve(strict=True).relative_to(root)
        except (OSError, ValueError):
            raise _Unreadable("symlink resolves outside the repository") from None
        info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise _Unreadable("not a regular file")
    if info.st_size > MAX_FILE_BYTES:
        raise _Unreadable(f"larger than {MAX_FILE_BYTES} bytes")
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise _Unreadable(f"could not be read ({type(exc).__name__})") from None


def _declaration(
    tool: str, source: str, line: int, raw: object, kind: str
) -> list[VersionDeclaration]:
    """Build a one-item list for a safe string value, else an empty list."""
    if not isinstance(raw, str):
        return []
    value = raw.strip().strip("'\"").strip()
    if not _SAFE_VALUE.fullmatch(value) or _TOKEN_LIKE.search(value):
        return []
    return [VersionDeclaration(tool, source, line, value, kind)]


def _line_of(text: str, needle: str, start: int = 0) -> int:
    """Return the first 1-based line after ``start`` containing ``needle``, or 0."""
    for number, line in enumerate(text.splitlines(), 1):
        if number > start and needle in line:
            return number
    return 0


def _load_toml(text: str) -> dict[str, Any]:
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        raise _Unreadable("invalid TOML") from None


def _table(data: Any, *keys: str) -> dict[str, Any]:
    """Follow ``keys`` through nested dicts, returning ``{}`` on any mismatch."""
    for key in keys:
        data = data.get(key) if isinstance(data, dict) else None
    return data if isinstance(data, dict) else {}


def _read_pyproject(relpath: str, text: str) -> list[VersionDeclaration]:
    data = _load_toml(text)
    found = _declaration(
        "python",
        relpath,
        _line_of(text, "requires-python"),
        _table(data, "project").get("requires-python"),
        CONSTRAINT,
    )
    poetry = _table(data, "tool", "poetry", "dependencies")
    found += _declaration(
        "python",
        relpath,
        _line_of(text, "python", _line_of(text, "[tool.poetry.dependencies]")),
        poetry.get("python"),
        CONSTRAINT,
    )
    return found


def _content_lines(text: str) -> Iterable[tuple[int, str]]:
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.split("#", 1)[0].strip()
        if stripped:
            yield number, stripped


def _read_python_version(relpath: str, text: str) -> list[VersionDeclaration]:
    found: list[VersionDeclaration] = []
    for number, line in _content_lines(text):
        found += _declaration("python", relpath, number, line, PIN)
    return found


def _read_nvmrc(relpath: str, text: str) -> list[VersionDeclaration]:
    for number, line in _content_lines(text):
        return _declaration("node", relpath, number, line, PIN)
    return []


def _read_package_json(relpath: str, text: str) -> list[VersionDeclaration]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise _Unreadable("invalid JSON") from None
    line = _line_of(text, '"node"', _line_of(text, '"engines"') - 1)
    return _declaration("node", relpath, line, _table(data, "engines").get("node"), CONSTRAINT)


def _read_go_mod(relpath: str, text: str) -> list[VersionDeclaration]:
    found: list[VersionDeclaration] = []
    for number, line in enumerate(text.splitlines(), 1):
        match = _GO_DIRECTIVE.match(line)
        if match:
            kind = MINIMUM if match.group(1) == "go" else PIN
            found += _declaration("go", relpath, number, match.group(2), kind)
    return found


def _read_rust_toolchain(relpath: str, text: str) -> list[VersionDeclaration]:
    data = _load_toml(text)
    channel = _table(data, "toolchain").get("channel")
    return _declaration("rust", relpath, _line_of(text, "channel"), channel, PIN)


def _read_workflow(relpath: str, text: str) -> list[VersionDeclaration]:
    """Extract version keys line by line; YAML flow and block lists are expanded."""
    lines = text.splitlines()
    found: list[VersionDeclaration] = []
    for index, line in enumerate(lines):
        match = _WORKFLOW_KEY.match(line)
        if not match:
            continue
        indent, key, value = match.groups()
        tool = _WORKFLOW_TOOLS[key]
        value = re.sub(r"\s+#.*$", "", value).strip()
        if value.startswith("[") and value.endswith("]"):
            for item in value[1:-1].split(","):
                found += _declaration(tool, relpath, index + 1, item, PIN)
        elif value:
            found += _declaration(tool, relpath, index + 1, value, PIN)
        else:
            for offset, item in _block_items(lines[index + 1 :], len(indent)):
                found += _declaration(tool, relpath, index + 2 + offset, item, PIN)
    return found


def _block_items(lines: list[str], key_indent: int) -> Iterable[tuple[int, str]]:
    """Yield ``(offset, value)`` for ``- value`` items indented under a key."""
    for offset, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if len(line) - len(line.lstrip()) < key_indent or not stripped.startswith("- "):
            return
        yield offset, re.sub(r"\s+#.*$", "", stripped[2:])


def _parse_version(raw: str) -> tuple[Version, bool] | None:
    """Parse ``3.12``, ``v20.x``, ``go1.22.3`` or ``*`` into ``(parts, wildcard)``."""
    text = raw.strip()
    for prefix in ("go", "v"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    pieces = text.split(".") if text else []
    parts: list[int] = []
    wildcard = False
    for piece in pieces:
        if piece in _WILDCARDS:
            wildcard = True
        elif piece.isdigit() and piece.isascii() and not wildcard:
            parts.append(int(piece))
        else:
            return None
    if not pieces:
        return None
    return tuple(parts), wildcard


def _bump(parts: Version) -> Version:
    return parts[:-1] + (parts[-1] + 1,)


def _expand(op: str, parts: Version, wildcard: bool) -> list[Clause] | None:
    """Translate one operator/version pair into primitive comparison clauses."""
    if not parts:
        return [] if op in ("", "=", "==", ">=") else None
    if op in ("", "=") or (op in ("==", "===") and wildcard):
        return [(">=", parts), ("<", _bump(parts))]
    if op in ("==", "==="):
        return [("==", parts)]
    if op == "^":
        head = next((i for i, part in enumerate(parts) if part), len(parts) - 1)
        return [(">=", parts), ("<", _bump(parts[: head + 1]))]
    if op == "~":
        return [(">=", parts), ("<", _bump(parts[:2]))]
    if op == "~=":
        return [(">=", parts), ("<", _bump(parts[:-1]))] if len(parts) > 1 else None
    return [(op, parts)]


def _parse_constraint(text: str) -> list[list[Clause]] | None:
    """Parse PEP 440 or npm-style ranges into OR-ed lists of AND-ed clauses."""
    alternatives: list[list[Clause]] = []
    for alternative in text.split("||"):
        alternative = alternative.strip()
        hyphen = _HYPHEN_RANGE.fullmatch(alternative)
        if hyphen:
            low, high = _parse_version(hyphen.group(1)), _parse_version(hyphen.group(2))
            if not low or not high or not low[0] or not high[0]:
                return None
            upper = ("<", _bump(high[0])) if len(high[0]) < 3 or high[1] else ("<=", high[0])
            alternatives.append([(">=", low[0]), upper])
            continue
        if not alternative or _CLAUSE.sub("", alternative).replace(",", "").strip():
            return None
        clauses: list[Clause] = []
        for op, raw in _CLAUSE.findall(alternative):
            parsed = _parse_version(raw)
            expanded = _expand(op, *parsed) if parsed else None
            if expanded is None:
                return None
            clauses.extend(expanded)
        alternatives.append(clauses)
    return alternatives


def _pad(parts: Version, width: int = 6) -> Version:
    return parts + (0,) * (width - len(parts))


def _allows(pin: Version, exact: bool, op: str, version: Version) -> bool:
    """Whether some version matching ``pin`` satisfies ``op version``."""
    low, high, bound = _pad(pin), _pad(_bump(pin)), _pad(version)
    if exact:
        checks = {
            ">=": low >= bound,
            ">": low > bound,
            "<=": low <= bound,
            "<": low < bound,
            "==": low == bound,
            "!=": low != bound,
        }
    else:
        checks = {
            ">=": high > bound,
            ">": high > bound,
            "<=": low <= bound,
            "<": low < bound,
            "==": low <= bound < high,
            "!=": True,
        }
    return checks[op]


def _satisfiable(pin: tuple[Version, bool], constraint: list[list[Clause]]) -> bool:
    parts, wildcard = pin
    exact = len(parts) >= 3 and not wildcard
    return any(
        all(_allows(parts, exact, op, version) for op, version in clauses)
        for clauses in constraint
    )


def _where(declaration: VersionDeclaration) -> str:
    if declaration.line:
        return f"{declaration.source}:{declaration.line}"
    return declaration.source


def _compare(declarations: list[VersionDeclaration]) -> list[DriftFinding]:
    """Return ``ENV001``/``ENV002`` findings for one tool's declarations."""
    pins: dict[str, list[tuple[VersionDeclaration, tuple[Version, bool]]]] = {}
    constraints: list[tuple[VersionDeclaration, list[list[Clause]]]] = []
    for declaration in declarations:
        if declaration.kind == PIN:
            parsed = _parse_version(declaration.value)
            if parsed and parsed[0]:
                pins.setdefault(declaration.source, []).append((declaration, parsed))
        else:
            text = declaration.value
            if declaration.kind == MINIMUM:
                text = f">={text}"
            parsed_constraint = _parse_constraint(text)
            if parsed_constraint is not None:
                constraints.append((declaration, parsed_constraint))

    findings: list[DriftFinding] = []
    for pin_list in pins.values():
        for pin, parsed in pin_list:
            for limit, constraint in constraints:
                if not _satisfiable(parsed, constraint):
                    findings.append(
                        DriftFinding(
                            ENV002,
                            ERROR,
                            pin.tool,
                            tuple(sorted({pin.source, limit.source})),
                            f"{pin.tool} {pin.value} at {_where(pin)} does not satisfy "
                            f"{limit.value!r} at {_where(limit)}",
                        )
                    )

    for first, second in combinations(sorted(pins), 2):
        if not any(
            _compatible(a[0], b[0]) for _, a in pins[first] for _, b in pins[second]
        ):
            left = ", ".join(d.value for d, _ in pins[first])
            right = ", ".join(d.value for d, _ in pins[second])
            findings.append(
                DriftFinding(
                    ENV001,
                    WARN,
                    pins[first][0][0].tool,
                    (first, second),
                    f"{first} pins {left} but {second} pins {right}",
                )
            )
    return findings


def _compatible(a: Version, b: Version) -> bool:
    size = min(len(a), len(b))
    return a[:size] == b[:size]
