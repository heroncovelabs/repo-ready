"""Check Python imports across monorepo packages against boundary rules.

``checkMonorepoBoundaries(files, rules)`` parses sources with :mod:`ast`
(nothing is imported or executed, and the filesystem is not read).

``files``
    Maps repository-relative paths to source text.  Only ``*.py`` files that
    lie under a declared package path are checked.

``rules``
    Maps each package name to its declaration::

        {
            "core": {"path": "packages/core", "allow": []},
            "api": {
                "path": "packages/api",
                "modules": ["acme.api"],
                "allow": ["core"],
                "forbid": ["web"],
            },
        }

    ``path`` (required) is the package directory; a file belongs to the
    package with the longest matching path.  ``modules`` lists the dotted
    import names the package provides (default: the package name with ``-``
    folded to ``_``, when that is a valid dotted name).  When ``allow`` is
    given, every dependency not listed in it is forbidden; when omitted, all
    are allowed.  ``forbid`` lists forbidden dependencies and wins over
    ``allow``.

Violations
    ``forbidden-edge`` marks an import of a package the rules disallow.
    ``cross-package-relative-import`` marks a relative import that resolves,
    by directory, into another declared package; it is reported whether or not
    the edge is allowed, so a forbidden one yields both records.  Every import
    statement counts, including function-level and ``TYPE_CHECKING`` ones.
    Dynamic imports (``importlib``, ``__import__``) are not analysed.  Records
    are unique and sorted by ``(path, line, kind, target_package, imported)``.

Errors
    Malformed rules, unsafe or duplicate paths, non-text contents and invalid
    syntax raise ``ValueError``.  File contents never appear in the message.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

__all__ = ["BoundaryViolation", "checkMonorepoBoundaries"]

FORBIDDEN_EDGE = "forbidden-edge"
RELATIVE_IMPORT = "cross-package-relative-import"

_RULE_KEYS = frozenset({"path", "modules", "allow", "forbid"})


@dataclass(frozen=True)
class BoundaryViolation:
    """One offending import.

    ``path`` is the normalized POSIX path of the importing file and ``line``
    the line of the import statement.  ``imported`` is the name as written,
    joined to the imported member (``core.models`` or ``..core.models``).
    """

    path: str
    line: int
    kind: str
    source_package: str
    target_package: str
    imported: str


@dataclass(frozen=True)
class _Package:
    path: str
    modules: tuple[str, ...]
    allow: frozenset[str] | None
    forbid: frozenset[str]


def checkMonorepoBoundaries(
    files: Mapping[str, str], rules: Mapping[str, Mapping[str, object]]
) -> list[BoundaryViolation]:
    """Return the sorted boundary violations in ``files`` under ``rules``."""
    packages = _parse_rules(rules)
    path_owners = {package.path: name for name, package in packages.items()}
    module_owners = {m: name for name, p in packages.items() for m in p.modules}

    found: set[BoundaryViolation] = set()
    for path, text in _normalize_files(files).items():
        source = _owner(path, path_owners, "/")
        if source is None or not path.endswith(".py"):
            continue
        for node in ast.walk(_parse(text, path)):
            for imported, target, relative in _targets(node, path, path_owners, module_owners):
                if target is None or target == source:
                    continue
                package = packages[source]
                kinds = [RELATIVE_IMPORT] if relative else []
                if target in package.forbid or (
                    package.allow is not None and target not in package.allow
                ):
                    kinds.append(FORBIDDEN_EDGE)
                found.update(
                    BoundaryViolation(path, node.lineno, kind, source, target, imported)
                    for kind in kinds
                )
    return sorted(
        found, key=lambda v: (v.path, v.line, v.kind, v.target_package, v.imported)
    )


def _targets(
    node: ast.AST,
    path: str,
    path_owners: Mapping[str, str],
    module_owners: Mapping[str, str],
) -> list[tuple[str, str | None, bool]]:
    """Return ``(imported, target package, is relative)`` for an import node."""
    if isinstance(node, ast.Import):
        return [
            (alias.name, _owner(alias.name, module_owners, "."), False)
            for alias in node.names
        ]
    if not isinstance(node, ast.ImportFrom):
        return []

    module = node.module.split(".") if node.module else []
    names = [[] if alias.name == "*" else [alias.name] for alias in node.names]
    if not node.level:
        dotted = [".".join(module + name) for name in names]
        return [(item, _owner(item, module_owners, "."), False) for item in dotted]

    directory = PurePosixPath(path).parts[:-1]
    climb = node.level - 1
    if climb > len(directory):
        return []  # Climbs above the repository root.
    base = list(directory[: len(directory) - climb])
    return [
        (
            "." * node.level + ".".join(module + name),
            _owner("/".join(base + module + name), path_owners, "/"),
            True,
        )
        for name in names
    ]


def _owner(name: str, owners: Mapping[str, str], separator: str) -> str | None:
    """Return the owner of the longest declared prefix of ``name``."""
    parts = name.split(separator)
    for size in range(len(parts), 0, -1):
        owner = owners.get(separator.join(parts[:size]))
        if owner is not None:
            return owner
    return None


def _parse_rules(rules: Mapping[str, Mapping[str, object]]) -> dict[str, _Package]:
    if not isinstance(rules, Mapping):
        raise ValueError("rules must be a mapping of package name to declaration")
    packages: dict[str, _Package] = {}
    paths: set[str] = set()
    modules: set[str] = set()
    for name, rule in rules.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"invalid package name: {name!r}")
        if not isinstance(rule, Mapping) or not set(rule) <= _RULE_KEYS:
            raise ValueError(
                f"rule for {name!r} must be a mapping with keys from {sorted(_RULE_KEYS)}"
            )
        path = _normalize_path(rule.get("path"))
        if path in paths:
            raise ValueError(f"package path declared twice: {path!r}")
        paths.add(path)

        if "modules" in rule:
            declared = _names(rule["modules"], name, "modules")
            if not all(_is_dotted(module) for module in declared):
                raise ValueError(f"invalid module name in rule for {name!r}")
        else:
            default = name.replace("-", "_")
            declared = frozenset({default} if _is_dotted(default) else ())
        if declared & modules:
            raise ValueError(f"module declared by two packages: {sorted(declared & modules)}")
        modules |= declared

        edges: dict[str, frozenset[str]] = {}
        for key in ("allow", "forbid"):
            if key in rule:
                edges[key] = _names(rule[key], name, key)
                unknown = sorted(edges[key] - set(rules))
                if unknown:
                    raise ValueError(f"{key} of {name!r} names unknown packages: {unknown}")
        packages[name] = _Package(
            path=path,
            modules=tuple(sorted(declared)),
            allow=edges.get("allow"),
            forbid=edges.get("forbid", frozenset()),
        )
    return packages


def _names(value: object, package: str, key: str) -> frozenset[str]:
    if not isinstance(value, (list, tuple, set, frozenset)) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError(f"{key} of {package!r} must be a list of strings")
    return frozenset(value)


def _is_dotted(name: str) -> bool:
    return all(part.isidentifier() for part in name.split("."))


def _normalize_path(value: object) -> str:
    """Return ``value`` as a clean repository-relative POSIX path."""
    if isinstance(value, str):
        path = PurePosixPath(value.replace("\\", "/"))
        if path.parts and not path.is_absolute() and ".." not in path.parts:
            if not path.parts[0].endswith(":"):
                return path.as_posix()
    raise ValueError(f"not a repository-relative path: {value!r}")


def _normalize_files(files: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(files, Mapping):
        raise ValueError("files must be a mapping of path to source text")
    normalized: dict[str, str] = {}
    for raw, text in files.items():
        path = _normalize_path(raw)
        if path in normalized:
            raise ValueError(f"file supplied twice: {path!r}")
        if not isinstance(text, str):
            raise ValueError(f"contents of {path!r} must be text")
        normalized[path] = text
    return normalized


def _parse(text: str, path: str) -> ast.Module:
    try:
        return ast.parse(text.removeprefix("\ufeff"))
    except (SyntaxError, ValueError, RecursionError):
        # ``from None``: the chained error would carry the offending source line.
        raise ValueError(f"cannot parse Python source: {path!r}") from None
