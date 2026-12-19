"""Lint declared HTTP routes for API versioning consistency.

Pure standard library.  :func:`lint_api_versions` checks three things about
an inventory of declared HTTP routes: that the routes share one version
prefix, that none still uses a deprecated version, and that nothing breaks
between the inventory and a previous one.

A route is a :class:`RouteSpec`, a mapping with the same fields or a path
string.  A path string is shorthand for ``RouteSpec(path)``: method ``GET``
and not deprecated.  The fields are:

- ``path`` (required): the URL path, for example ``/v2/users/{id}``.  A query
  string or fragment is ignored, surrounding whitespace is stripped, a
  missing leading slash is added, repeated slashes are collapsed and a
  trailing slash is dropped;
- ``method`` (optional): the HTTP method, case-insensitive, defaulting to
  ``GET``;
- ``deprecated`` (optional): truthy when the route is marked deprecated,
  defaulting to ``False``.  The flag is kept on the normalised route and
  does not produce a finding of its own; use ``deprecated_versions`` to
  report deprecated versions.

Routes are identified by method and path.  A ``{name}`` segment has the same
meaning whatever its name, so ``/v1/users/{id}`` and ``/v1/users/{user_id}``
are the same route; ``/v1/users/me`` does not collide with it.  An empty or
malformed path raises :class:`ValueError`, as does an unknown HTTP method;
a non-string path or method raises :class:`TypeError`.  Duplicate routes are
counted once.

The version prefix is the first path segment, optionally behind an ``api``
segment: ``/v2/users`` and ``/api/v2/users`` both use version ``2``, and a
dotted version such as ``v2.1`` compares on its parts so ``2.10`` follows
``2.9``.  A path with no version segment is unversioned.

The report is a :class:`VersionLintReport` holding sorted, deterministic
findings, at most one per rule and route:

``deprecated_version_reference`` (warning)
    A route whose version is in ``deprecated_versions``.
``mixed_version_prefixes`` (warning)
    A route that uses an older version than the newest version the inventory
    declares.  Consistency is judged between routes: the newest version is
    the reference and is never flagged itself, and an inventory that uses a
    single version is consistent however old that version is
    (``deprecated_versions`` reports old versions separately).  ``version``
    and ``latest_version`` on the finding give both versions.
``unversioned_route`` (warning)
    A route with no version prefix while some route is versioned; not
    reported when ``require_version_prefix`` is false.
``method_removed`` (error)
    A method and path that ``previous`` declares and ``routes`` does not.
    Removing a method from a path that is kept is reported the same way.
``path_parameter_renamed`` (error)
    A method and path that both inventories declare with different
    parameter names; reported once on the current route, including when a
    parameter was added or dropped.
``method_added`` (info)
    A method and path that ``routes`` declares and ``previous`` does not.

Deprecated versions are given as ``/v1`` or ``/api/v1``, as a route path
under one such as ``/api/v1/users`` (a trailing slash is allowed), or as
plain numbers (``1``, ``"1"``, ``"v1"``).  The value names one version, so
``/v1`` deprecates every ``/v1/...`` and ``/api/v1/...`` route.  When
``deprecated_versions`` is ``None`` and ``previous`` is given, every version
that ``previous`` uses and ``routes`` no longer uses is deprecated in this
release; passing ``deprecated_versions`` explicitly replaces that implied
set, even with an empty iterable.  Versions given as input must otherwise
be numbers with optional dots, so ``"latest"``, ``"2024-01-01"`` and ``"v"``
are rejected with :class:`ValueError`.

Findings are ordered by rule in :data:`RULES` order, then by path and
method.  They depend only on the inventories' contents, never on input
order, and hold no timestamps.

The report's ``routes_checked`` counts the distinct routes of ``routes``,
``versions`` lists the versions it uses in ascending order, ``latest_version``
is the newest of them (``None`` when no route is versioned) and
``deprecated_versions`` is the sorted set of deprecated versions.  Findings
carry the route's own version as ``version`` regardless of the inventory they
were matched in, together with the inventory's ``latest_version``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "DEFAULT_METHOD",
    "HTTP_METHODS",
    "RULES",
    "SEVERITIES",
    "RouteSpec",
    "VersionLintFinding",
    "VersionLintReport",
    "lint_api_versions",
]

#: Rule identifiers, in the order findings are reported: the checks on one
#: inventory first, then the changes between two inventories.
RULES = (
    "deprecated_version_reference",
    "mixed_version_prefixes",
    "unversioned_route",
    "method_removed",
    "path_parameter_renamed",
    "method_added",
)
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

#: Finding severities, most severe first.
SEVERITIES = ("error", "warning", "info")
_SEVERITY_RANK = {severity: rank for rank, severity in enumerate(SEVERITIES)}

#: HTTP methods a route may declare, and the one used when none is given.
HTTP_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "TRACE")
DEFAULT_METHOD = "GET"

#: Version segment of a route path: ``/v2/...`` or ``/api/v2/...``.
_VERSION_IN_PATH = re.compile(r"^/(?:api/)?v(\d+(?:\.\d+)*)(?:/|$)", re.IGNORECASE)
#: A deprecated version as input: ``1``, ``1.2``, ``v1``, ``/v1``, ``/api/v1`` or a
#: route path under one, such as ``/api/v1/users``.  A path always needs the
#: ``v`` before its number; a bare number may carry one.
_VERSION_PATH_INPUT = re.compile(r"^/?(?:api/)?v(\d+(?:\.\d+)*)(?:/.*)?$", re.IGNORECASE)
_VERSION_BARE_INPUT = re.compile(r"^v?(\d+(?:\.\d+)*)$", re.IGNORECASE)
_PARAMETER = re.compile(r"\{([^{}]*)\}")
_REPEATED_SLASH = re.compile(r"/{2,}")
_PRINTABLE = re.compile(r"^[\x21-\x7e]+$")
_ROUTE_FIELDS = ("path", "method", "deprecated")


@dataclass(frozen=True)
class RouteSpec:
    """One declared HTTP route: its path, method and deprecation flag."""

    path: str
    method: str = DEFAULT_METHOD
    deprecated: bool = False


@dataclass(frozen=True)
class VersionLintFinding:
    """One problem found on one route.

    ``path`` is the normalised route path and ``method`` its upper-case HTTP
    method.  ``version`` is the route's version and ``latest_version`` the
    newest version in the inventory, both bare numbers such as ``"2"`` or
    ``"2.1"``.  ``rule`` is one of :data:`RULES` and ``severity`` one of
    :data:`SEVERITIES`.
    """

    rule: str
    severity: str
    method: str
    path: str
    version: str | None
    latest_version: str | None
    message: str

    @property
    def route(self) -> str:
        """The finding's route as ``METHOD path``."""
        return f"{self.method} {self.path}"

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "route": self.route}


@dataclass(frozen=True)
class VersionLintReport:
    """The lint result: the inventory's versions and its sorted findings."""

    routes_checked: int
    versions: tuple[str, ...]
    latest_version: str | None
    deprecated_versions: tuple[str, ...]
    findings: tuple[VersionLintFinding, ...]

    @property
    def total_findings(self) -> int:
        return len(self.findings)

    @property
    def rule_totals(self) -> dict[str, int]:
        """Number of findings per rule, in :data:`RULES` order."""
        return {rule: sum(f.rule == rule for f in self.findings) for rule in RULES}

    @property
    def severity_totals(self) -> dict[str, int]:
        """Number of findings per severity, in :data:`SEVERITIES` order."""
        return {
            severity: sum(f.severity == severity for f in self.findings)
            for severity in SEVERITIES
        }

    @property
    def ok(self) -> bool:
        """``True`` when there are no ``error`` or ``warning`` findings."""
        return not any(f.severity in ("error", "warning") for f in self.findings)

    @property
    def clean(self) -> bool:
        """``True`` when there are no findings at all."""
        return not self.findings

    def for_rule(self, rule: str) -> tuple[VersionLintFinding, ...]:
        """Findings of ``rule``, in report order."""
        if rule not in _RULE_ORDER:
            raise ValueError(f"unknown rule: {rule!r}")
        return tuple(f for f in self.findings if f.rule == rule)

    def to_dict(self) -> dict[str, object]:
        return {
            "routes_checked": self.routes_checked,
            "versions": list(self.versions),
            "latest_version": self.latest_version,
            "deprecated_versions": list(self.deprecated_versions),
            "total_findings": self.total_findings,
            "rule_totals": self.rule_totals,
            "severity_totals": self.severity_totals,
            "clean": self.clean,
            "ok": self.ok,
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _version_key(version: str) -> tuple[int, ...]:
    """Sort key for a dotted version, so ``2.10`` follows ``2.9``."""
    return tuple(int(part) for part in version.split("."))


def _sort_versions(versions: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(set(versions), key=_version_key))


def _path_version(path: str) -> str | None:
    match = _VERSION_IN_PATH.match(path)
    return match.group(1) if match else None


def _parse_version(text: object) -> str:
    if isinstance(text, bool) or not isinstance(text, (str, int)):
        raise ValueError(f"deprecated version must name a version, got {text!r}")
    raw = str(text).strip()
    match = _VERSION_PATH_INPUT.fullmatch(raw) or _VERSION_BARE_INPUT.fullmatch(raw)
    if not match:
        raise ValueError(
            "deprecated version must look like 1, 1.2, v1, /v1, /api/v1 or a path "
            f"under one, got {text!r}"
        )
    return match.group(1)


def _normalize_path(raw: object) -> str:
    """Return the canonical form of route path ``raw``.

    The fragment and query are dropped, surrounding whitespace stripped, a
    leading slash ensured, repeated slashes collapsed and a trailing slash
    removed.  The path is then validated: it must be printable, and every
    ``{parameter}`` must have a non-empty name without braces or slashes.
    """
    if not isinstance(raw, str):
        raise TypeError(f"route path must be a string, got {raw!r}")
    path = raw.split("#", 1)[0].split("?", 1)[0].strip()
    if not path:
        raise ValueError(f"route path must not be empty, got {raw!r}")
    path = _REPEATED_SLASH.sub("/", "/" + path.lstrip("/"))
    if path != "/":
        path = path.rstrip("/") or "/"
    if not _PRINTABLE.match(path):
        raise ValueError(f"route path contains whitespace or control characters: {raw!r}")
    for match in _PARAMETER.finditer(path):
        name = match.group(1)
        if not name.strip() or name != name.strip() or "/" in name:
            raise ValueError(f"malformed path parameter in route path: {raw!r}")
    if path.count("{") != path.count("}") or path.count("{") != len(_PARAMETER.findall(path)):
        raise ValueError(f"unbalanced path parameter braces in route path: {raw!r}")
    return path


def _coerce_method(raw: object) -> str:
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise TypeError(f"route method must be a string, got {raw!r}")
    method = raw.strip().upper()
    if method not in HTTP_METHODS:
        raise ValueError(f"unknown HTTP method: {raw!r}")
    return method


def _coerce_route(route: object, index: int) -> RouteSpec:
    if isinstance(route, RouteSpec):
        path, method, deprecated = route.path, route.method, route.deprecated
    elif isinstance(route, str):
        path, method, deprecated = route, DEFAULT_METHOD, False
    elif isinstance(route, Mapping):
        unknown = sorted(str(key) for key in route if key not in _ROUTE_FIELDS)
        if unknown:
            raise ValueError(
                f"route {index}: unknown fields {unknown}; a route has {list(_ROUTE_FIELDS)}"
            )
        if route.get("path") is None:
            raise TypeError(f"route {index} has no path: {dict(route)!r}")
        unset = [key for key in ("method", "deprecated") if key in route and route[key] is None]
        if unset:
            raise TypeError(f"route {index}: {', '.join(unset)} must not be None")
        path = route["path"]
        method = route.get("method", DEFAULT_METHOD)
        deprecated = route.get("deprecated", False)
    else:
        raise TypeError(
            f"route {index}: expected a RouteSpec, mapping or path string, "
            f"got {type(route).__name__}"
        )
    return RouteSpec(
        path=_normalize_path(path),
        method=_coerce_method(method),
        deprecated=bool(deprecated),
    )


def _inventory(routes: Iterable[object], label: str) -> list[RouteSpec]:
    if routes is None or isinstance(routes, (str, bytes, Mapping)):
        raise TypeError(f"{label} must be an iterable of routes, got {type(routes).__name__}")
    by_key: dict[tuple[str, str], RouteSpec] = {}
    for index, route in enumerate(routes):
        spec = _coerce_route(route, index)
        by_key.setdefault((spec.path, spec.method), spec)
    return [by_key[key] for key in sorted(by_key)]


def _deprecated_set(raw: object) -> frozenset[str]:
    if raw is None or isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, Iterable):
        raise TypeError("deprecated_versions must be an iterable of versions")
    return frozenset(_parse_version(item) for item in raw)


def _identity(path: str) -> str:
    """``path`` with every parameter name blanked, for route matching.

    A parameter is matched as a placeholder token in its own right, so a
    literal segment such as ``me`` can never stand in for ``{id}``.
    """
    return _PARAMETER.sub("\x00", path)


def _parameter_names(path: str) -> tuple[str, ...]:
    return tuple(match.group(1) for match in _PARAMETER.finditer(path))


def _finding(
    rule: str,
    severity: str,
    spec: RouteSpec,
    latest: str | None,
    message: str,
) -> VersionLintFinding:
    return VersionLintFinding(
        rule=rule,
        severity=severity,
        method=spec.method,
        path=spec.path,
        version=_path_version(spec.path),
        latest_version=latest,
        message=message,
    )


def _version_findings(
    routes: list[RouteSpec],
    latest: str | None,
    deprecated: tuple[str, ...],
    require_version_prefix: bool,
) -> list[VersionLintFinding]:
    """Findings about the versions the inventory declares.

    ``mixed_version_prefixes`` is a consistency rule between routes: when
    the inventory declares more than one version, every route on an older
    version than the newest is flagged.  The newest version is the reference
    and is never flagged itself, and an inventory with a single version is
    consistent however old that version is; ``deprecated_versions`` reports
    old versions separately.
    """
    deprecated_set = set(deprecated)
    declared = {_path_version(spec.path) for spec in routes} - {None}
    findings: list[VersionLintFinding] = []
    for spec in routes:
        version = _path_version(spec.path)
        if version is None:
            if require_version_prefix and latest is not None:
                findings.append(
                    _finding(
                        "unversioned_route",
                        "warning",
                        spec,
                        latest,
                        f"{spec.method} {spec.path} has no version prefix; "
                        f"the newest version is v{latest}",
                    )
                )
            continue
        if version in deprecated_set:
            findings.append(
                _finding(
                    "deprecated_version_reference",
                    "warning",
                    spec,
                    latest,
                    f"{spec.method} {spec.path} uses deprecated version v{version}",
                )
            )
        if len(declared) > 1 and version != latest:
            findings.append(
                _finding(
                    "mixed_version_prefixes",
                    "warning",
                    spec,
                    latest,
                    f"{spec.method} {spec.path} uses v{version} "
                    f"while the newest version is v{latest}",
                )
            )
    return findings


def _change_findings(
    current: list[RouteSpec],
    previous: list[RouteSpec],
    latest: str | None,
) -> list[VersionLintFinding]:
    """Breaking and additive changes from ``previous`` to ``current``.

    Routes match on method and path with parameter names blanked.  A
    previous route with no counterpart is ``method_removed``; a current
    route with no counterpart is ``method_added``; a matched path whose
    parameter names were renamed is one ``path_parameter_renamed`` finding
    per current route.
    """
    def grouped(routes: list[RouteSpec]) -> dict[str, dict[str, RouteSpec]]:
        groups: dict[str, dict[str, RouteSpec]] = {}
        for spec in routes:
            groups.setdefault(_identity(spec.path), {})[spec.method] = spec
        return groups

    before = grouped(previous)
    after = grouped(current)
    findings: list[VersionLintFinding] = []

    for ident, previous_routes in before.items():
        current_routes = after.get(ident, {})
        removed = [previous_routes[m] for m in sorted(set(previous_routes) - set(current_routes))]
        for spec in removed:
            findings.append(
                _finding(
                    "method_removed",
                    "error",
                    spec,
                    latest,
                    f"{spec.method} {spec.path} was declared previously and is no longer declared",
                )
            )
        for method in sorted(set(previous_routes) & set(current_routes)):
            was = previous_routes[method]
            now = current_routes[method]
            old_names = _parameter_names(was.path)
            new_names = _parameter_names(now.path)
            if old_names != new_names:
                findings.append(
                    _finding(
                        "path_parameter_renamed",
                        "error",
                        now,
                        latest,
                        f"{now.method} {now.path} renamed path parameters "
                        f"{_parameter_list(old_names)} to {_parameter_list(new_names)}",
                    )
                )

    for ident, current_routes in after.items():
        previous_routes = before.get(ident, {})
        for method in sorted(set(current_routes) - set(previous_routes)):
            spec = current_routes[method]
            findings.append(
                _finding(
                    "method_added",
                    "info",
                    spec,
                    latest,
                    f"{spec.method} {spec.path} is new relative to the previous inventory",
                )
            )
    return findings


def _parameter_list(names: tuple[str, ...]) -> str:
    if not names:
        return "none"
    return ", ".join(f"{{{name}}}" for name in names)


def _sort_key(finding: VersionLintFinding) -> tuple:
    return (
        _RULE_ORDER[finding.rule],
        _SEVERITY_RANK[finding.severity],
        finding.path,
        finding.method,
        finding.version or "",
        finding.message,
    )


def lint_api_versions(
    routes: Iterable[RouteSpec | Mapping[str, object] | str],
    *,
    previous: Iterable[RouteSpec | Mapping[str, object] | str] | None = None,
    deprecated_versions: Iterable[str | int] | None = None,
    require_version_prefix: bool = True,
) -> VersionLintReport:
    """Lint ``routes`` for versioning problems and breaking changes.

    Args:
        routes: The declared routes, as :class:`RouteSpec` objects, mappings
            with ``path``, optional ``method`` (default ``GET``) and optional
            ``deprecated`` (default ``False``), or bare path strings for
            ``GET`` routes.
        previous: The route inventory of the previous release, or ``None``
            for a first inventory.  When given, removed routes and renamed
            path parameters are breaking changes and new routes are
            reported as ``info``.
        deprecated_versions: Versions that must no longer be referenced, as
            ``/v1``, ``/api/v1``, ``1``, ``"1"`` or ``"v1"``.  When ``None``
            and ``previous`` is given, versions that ``previous`` uses and
            ``routes`` no longer uses are deprecated in this release.
        require_version_prefix: Report routes without a version prefix when
            the inventory contains at least one versioned route (default
            ``True``).

    Returns:
        A :class:`VersionLintReport` whose findings are ordered by rule, then
        path and method, and do not depend on input order.

    Raises:
        TypeError: When ``routes`` or ``previous`` is not an iterable of
            routes, a route is not a :class:`RouteSpec`, mapping or path
            string, a mapping has no ``path`` or a field is ``None``, a path
            or method is not a string, or ``deprecated_versions`` is not an
            iterable.
        ValueError: When a route mapping has an unknown field, a path is
            empty or malformed, an HTTP method is unknown, or a deprecated
            version is not a version.
    """
    current = _inventory(routes, "routes")
    previous_specs = None if previous is None else _inventory(previous, "previous")
    explicit = None if deprecated_versions is None else _deprecated_set(deprecated_versions)

    declared = {_path_version(spec.path) for spec in current}
    inventory_versions = _sort_versions(v for v in declared if v is not None)
    latest = inventory_versions[-1] if inventory_versions else None

    deprecated = explicit
    if deprecated is None and previous_specs is not None:
        before = {_path_version(spec.path) for spec in previous_specs}
        deprecated = frozenset(v for v in before if v is not None) - declared
    if deprecated is None:
        deprecated = frozenset()

    findings = _version_findings(current, latest, deprecated, bool(require_version_prefix))
    if previous_specs is not None:
        findings += _change_findings(current, previous_specs, latest)

    return VersionLintReport(
        routes_checked=len(current),
        versions=inventory_versions,
        latest_version=latest,
        deprecated_versions=_sort_versions(deprecated),
        findings=tuple(sorted(findings, key=_sort_key)),
    )
