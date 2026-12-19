"""Audit ``package.json`` / ``package-lock.json`` for deprecated Node packages.

Pure standard library.  :func:`audit_node_packages` takes the already parsed
JSON objects (plain dicts) and reports:

- ``deprecated``: a package from :data:`DEPRECATED_PACKAGES` declared in
  ``dependencies``, ``devDependencies``, ``optionalDependencies`` or
  ``peerDependencies`` of ``package.json``, or installed anywhere in the
  lockfile.  ``mkdirp`` is only reported below ``1.0.0``.  npm aliases
  (``"request": "npm:@cypress/request@^3"``) are judged by their target;
- ``eol_engine``: an ``engines.node`` range whose lowest admitted major is end
  of life (below :data:`MIN_SUPPORTED_NODE_MAJOR` or listed in
  :data:`EOL_NON_LTS_NODE_MAJORS`), since that is the oldest runtime the
  project claims to support.

Lockfiles v2/v3 are read from ``packages`` (``node_modules/...`` keys); v1
lockfiles are read from the nested ``dependencies`` tree and reported with
the equivalent ``node_modules/...`` path.  Aliased lock entries are judged by
their target package.  The EOL policy is a fixed table,
not the current date, so the result only depends on the input.  Findings are
ordered engine first, then by package, source and version.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

from repo_ready.eol_runtime_detector import lowest_version

__all__ = [
    "DEPRECATED_PACKAGES",
    "EOL_NON_LTS_NODE_MAJORS",
    "MIN_SUPPORTED_NODE_MAJOR",
    "NodePackageFinding",
    "audit_node_packages",
]

#: Oldest Node major still maintained; every older major is end of life.
MIN_SUPPORTED_NODE_MAJOR = 22

#: Odd (non-LTS) majors newer than :data:`MIN_SUPPORTED_NODE_MAJOR` that are end of life.
EOL_NON_LTS_NODE_MAJORS = frozenset({23, 25})

#: Package name to ``(reason, recommendation)``.
DEPRECATED_PACKAGES: dict[str, tuple[str, str]] = {
    "babel-eslint": (
        "babel-eslint is deprecated and no longer maintained",
        "replace babel-eslint with @babel/eslint-parser",
    ),
    "enzyme": (
        "enzyme is unmaintained and has no adapter for React 17+",
        "migrate tests from enzyme to @testing-library/react",
    ),
    "mkdirp": (
        "mkdirp below 1.0.0 is unmaintained and has known vulnerabilities in its minimist dependency",
        "use fs.mkdir(path, { recursive: true }) or upgrade mkdirp to >=1.0.0",
    ),
    "moment": (
        "moment is in maintenance mode and no longer recommended for new code",
        "replace moment with date-fns, dayjs, luxon or the Intl/Temporal APIs",
    ),
    "node-sass": (
        "node-sass (LibSass) is deprecated and no longer maintained",
        "replace node-sass with sass (Dart Sass)",
    ),
    "querystring": (
        "the querystring npm package is deprecated",
        "use the built-in URLSearchParams API instead of querystring",
    ),
    "request": (
        "request is deprecated and no longer maintained",
        "replace request with the built-in fetch API, undici, axios or got",
    ),
    "tslint": (
        "tslint is deprecated in favour of ESLint",
        "migrate from tslint to eslint with typescript-eslint",
    ),
}

_DEPENDENCY_FIELDS = ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies")
_KIND_ORDER = {"eol_engine": 0, "deprecated": 1}
_NODE_MODULES = "node_modules/"


@dataclass(frozen=True)
class NodePackageFinding:
    """One audit result.

    ``kind`` is ``deprecated`` or ``eol_engine``; ``source`` names the
    manifest location (``package.json:dependencies.request`` or
    ``package-lock.json:node_modules/a/node_modules/mkdirp``); ``version`` is
    the declared range or the installed version (empty when unknown).
    """

    kind: str
    package: str
    source: str
    version: str
    reason: str
    recommendation: str


def _major(spec: str) -> int | None:
    version = lowest_version(spec)
    return int(version.split(".")[0]) if version else None


def _resolve_alias(name: str, spec: str) -> tuple[str, str]:
    """Return ``(package, range)`` for ``npm:target@range`` aliases."""
    if not spec.startswith("npm:"):
        return name, spec
    target = spec[len("npm:") :]
    at = target.rfind("@")
    if at > 0:
        return target[:at], target[at + 1 :]
    return target, ""


def _package_finding(name: str, source: str, version: str) -> NodePackageFinding | None:
    entry = DEPRECATED_PACKAGES.get(name)
    if entry is None:
        return None
    if name == "mkdirp":
        major = _major(version)
        if major is None or major >= 1:
            return None
    reason, recommendation = entry
    return NodePackageFinding("deprecated", name, source, version, reason, recommendation)


def _engine_finding(engines: object) -> NodePackageFinding | None:
    spec = engines.get("node") if isinstance(engines, Mapping) else None
    if not isinstance(spec, str):
        return None
    major = _major(spec)
    if major is None or (major >= MIN_SUPPORTED_NODE_MAJOR and major not in EOL_NON_LTS_NODE_MAJORS):
        return None
    return NodePackageFinding(
        "eol_engine",
        "node",
        "package.json:engines.node",
        spec,
        f"engines.node admits Node {major}, which is end of life",
        f"raise engines.node to >={MIN_SUPPORTED_NODE_MAJOR} and test on a maintained LTS release",
    )


def _lock_v1_entries(dependencies: object, prefix: str) -> Iterator[tuple[str, str, object]]:
    if not isinstance(dependencies, Mapping):
        return
    for name, entry in dependencies.items():
        path = f"{prefix}{_NODE_MODULES}{name}"
        yield path, name, entry
        if isinstance(entry, Mapping):
            yield from _lock_v1_entries(entry.get("dependencies"), f"{path}/")


def _lock_entries(lock_json: Mapping[str, object]) -> Iterator[tuple[str, str, object]]:
    """Yield ``(node_modules path, package name, entry)`` for each lock entry."""
    packages = lock_json.get("packages")
    if isinstance(packages, Mapping):
        for path, entry in packages.items():
            if _NODE_MODULES in path:
                yield path, path.rsplit(_NODE_MODULES, 1)[1], entry
        return
    yield from _lock_v1_entries(lock_json.get("dependencies"), "")


def audit_node_packages(
    pkg_json: Mapping[str, object], *, lock_json: Mapping[str, object] | None = None
) -> list[NodePackageFinding]:
    """Return findings for ``pkg_json`` and, when given, ``lock_json``.

    Raises :class:`TypeError` when either argument is not a JSON object.
    Malformed sections (a non-object ``dependencies``, a non-string range)
    are ignored.
    """
    if not isinstance(pkg_json, Mapping):
        raise TypeError(f"pkg_json must be a mapping, got {type(pkg_json).__name__}")
    if lock_json is not None and not isinstance(lock_json, Mapping):
        raise TypeError(f"lock_json must be a mapping, got {type(lock_json).__name__}")

    findings: set[NodePackageFinding] = set()
    engine = _engine_finding(pkg_json.get("engines"))
    if engine:
        findings.add(engine)

    for field in _DEPENDENCY_FIELDS:
        section = pkg_json.get(field)
        for name, spec in section.items() if isinstance(section, Mapping) else ():
            if isinstance(spec, str):
                package, version = _resolve_alias(name, spec)
                finding = _package_finding(package, f"package.json:{field}.{name}", version)
                if finding:
                    findings.add(finding)

    for path, name, entry in _lock_entries(lock_json) if lock_json is not None else ():
        entry = entry if isinstance(entry, Mapping) else {}
        version = entry.get("version") if isinstance(entry.get("version"), str) else ""
        # v2/v3 lockfiles record an alias target as "name"; v1 as an "npm:" version.
        package = entry.get("name") if isinstance(entry.get("name"), str) else name
        package, version = _resolve_alias(package, version)
        finding = _package_finding(package, f"package-lock.json:{path}", version)
        if finding:
            findings.add(finding)

    return sorted(findings, key=lambda f: (_KIND_ORDER[f.kind], f.package, f.source, f.version))
