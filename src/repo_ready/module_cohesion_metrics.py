"""Fan-in, fan-out and instability metrics for software modules and packages.

A module that many other modules depend on (high fan-in) while itself
depending on many modules (high fan-out) is a hub: every change to it ripples
outward, and every dependency it takes on pulls its dependents toward it.
``analyze_module_cohesion`` measures that coupling for a dependency graph the
caller already has and ranks the modules that are the best candidates for
decomposition.

Inputs
------
``dependencies`` maps every module name to the modules it directly depends
on, for example ``{"app.cli": ["app.core", "app.util"], "app.core": []}``.
Module names are non-empty strings with surrounding whitespace stripped;
dependency lists may be any iterable and are de-duplicated.  A dependency on
a module that is not a key of ``dependencies`` is recorded as an external
dependency: it counts toward fan-out but is not part of the analysed graph.
Dependencies on the module itself are ignored.

Metrics
-------
Every module gets a :class:`ModuleMetrics` record:

- ``fan_in``: number of distinct analysed modules that depend on it;
- ``fan_out``: number of distinct modules it depends on, including external
  ones;
- ``instability``: ``fan_out / (fan_in + fan_out)``, or ``0.0`` for a module
  with no coupling at all.  ``0.0`` marks a stable module that dependents can
  rely on; ``1.0`` marks an unstable module that depends on everything else;
- ``hub_score``: ``fan_in * fan_out``.  It is zero for anything that is not
  coupled in both directions, so a module scores highly only when many
  modules depend on it and it depends on many modules itself.

Packages
--------
Every module belongs to the package named after itself and to each dotted
ancestor, so ``"app.core"`` belongs to packages ``"app.core"`` and ``"app"``.
Optional ``packages`` adds further members (``{"shared": ["app.core"]}``);
explicit package names are reported even when they list no members.  Each
:class:`PackageMetrics` rolls up the metrics of its distinct member modules
the same way, with ``fan_in`` counting distinct dependent modules outside the
package and ``fan_out`` counting distinct targets outside it; a dependency on
a sibling in the same package is internal coupling and is left out of both
counts.

Hubs
----
A module is a hub when it has at least ``min_fan_in`` dependents and at least
``min_fan_out`` dependencies (:data:`DEFAULT_MIN_FAN_IN` and
:data:`DEFAULT_MIN_FAN_OUT` by default).  Hubs are ordered by descending
``hub_score``, then descending ``fan_in``, then module name, so the busiest
module in both directions comes first.  The ranking depends only on the graph,
never on the order of the input, and thresholds above every observed count
simply yield no hubs.

Errors
------
``TypeError`` when ``dependencies`` or ``packages`` is not a mapping, when a
dependency or package member list is a bare string or not iterable, or when a
module, dependency, package or member name is not a string.  ``ValueError``
for a blank name, a module listed twice under spellings that differ only in
whitespace, a package that lists itself as a member, a package member that
names no analysed module, or a threshold that is not a positive integer.

The module uses only the Python standard library, and every result is sorted,
so identical inputs always yield identical output.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MIN_FAN_IN",
    "DEFAULT_MIN_FAN_OUT",
    "DEFAULT_TOP_N",
    "CohesionReport",
    "ModuleMetrics",
    "PackageMetrics",
    "analyze_module_cohesion",
    "find_coupling_hubs",
    "rank_coupling_hubs",
]

DEFAULT_MIN_FAN_IN = 3
DEFAULT_MIN_FAN_OUT = 3
DEFAULT_TOP_N = 10


@dataclass(frozen=True)
class ModuleMetrics:
    """Coupling metrics for one module.

    ``instability`` is ``fan_out / (fan_in + fan_out)`` (``0.0`` when the
    module has no coupling); see the module docstring for the full definition.
    """

    module: str
    fan_in: int
    fan_out: int
    instability: float
    hub_score: int

    def to_dict(self) -> dict[str, Any]:
        """Return the metrics as a JSON-serialisable dictionary."""
        return {
            "module": self.module,
            "fan_in": self.fan_in,
            "fan_out": self.fan_out,
            "instability": self.instability,
            "hub_score": self.hub_score,
        }


@dataclass(frozen=True)
class PackageMetrics:
    """Coupling metrics rolled up over the modules of one package.

    Only dependencies that cross the package boundary are counted, so
    ``fan_in`` is the number of distinct modules outside the package that
    depend on a member and ``fan_out`` the number of distinct modules outside
    it that a member depends on.
    """

    package: str
    modules: tuple[str, ...]
    fan_in: int
    fan_out: int
    instability: float
    hub_score: int

    def to_dict(self) -> dict[str, Any]:
        """Return the metrics as a JSON-serialisable dictionary."""
        return {
            "package": self.package,
            "modules": list(self.modules),
            "fan_in": self.fan_in,
            "fan_out": self.fan_out,
            "instability": self.instability,
            "hub_score": self.hub_score,
        }


@dataclass(frozen=True)
class CohesionReport:
    """Result of :func:`analyze_module_cohesion`.

    ``modules`` and ``packages`` are ordered by name, and ``hubs`` is the
    output of :func:`find_coupling_hubs` for the thresholds the report was
    built with.
    """

    modules: tuple[ModuleMetrics, ...]
    packages: tuple[PackageMetrics, ...]
    hubs: tuple[ModuleMetrics, ...]
    edges: int
    external_dependencies: tuple[str, ...]
    min_fan_in: int = DEFAULT_MIN_FAN_IN
    min_fan_out: int = DEFAULT_MIN_FAN_OUT

    def module(self, name: str) -> ModuleMetrics:
        """Return the metrics record for module ``name``.

        Raises ``KeyError`` when ``name`` is not an analysed module.
        """
        for metrics in self.modules:
            if metrics.module == name:
                return metrics
        raise KeyError(name)

    def package(self, name: str) -> PackageMetrics:
        """Return the metrics record for package ``name``.

        Raises ``KeyError`` when no package of that name was reported.
        """
        for metrics in self.packages:
            if metrics.package == name:
                return metrics
        raise KeyError(name)

    def to_dict(self, *, limit: int | None = None) -> dict[str, Any]:
        """Return the report as a JSON-serialisable dictionary.

        ``hubs`` is truncated to the first ``limit`` entries when ``limit``
        is given; the full ranking is always available in :func:`find_coupling_hubs`.
        """
        if limit is not None:
            _check_count(limit, "limit", allow_zero=True)
        hubs = self.hubs if limit is None else self.hubs[:limit]
        return {
            "edges": self.edges,
            "external_dependencies": list(self.external_dependencies),
            "modules": [metrics.to_dict() for metrics in self.modules],
            "packages": [metrics.to_dict() for metrics in self.packages],
            "hubs": [metrics.to_dict() for metrics in hubs],
        }


def analyze_module_cohesion(
    dependencies: Mapping[str, Iterable[str]],
    *,
    packages: Mapping[str, Iterable[str]] | None = None,
    min_fan_in: int = DEFAULT_MIN_FAN_IN,
    min_fan_out: int = DEFAULT_MIN_FAN_OUT,
) -> CohesionReport:
    """Return the coupling metrics of every module in ``dependencies``.

    Args:
        dependencies: Module name -> modules it directly depends on.  Test
            files, for example, are ordinary modules of the graph.
        packages: Optional package name -> module names in that package.
            Every module belongs to the package named after itself and to
            its dotted ancestors, so packages can also be left out and still
            be derived from module names.
        min_fan_in: Minimum number of dependents for a module to count as a
            hub; must be a positive integer.
        min_fan_out: Minimum number of dependencies for a module to count as
            a hub; must be a positive integer.

    Returns:
        A :class:`CohesionReport` with one :class:`ModuleMetrics` per module
        (ordered by name), one :class:`PackageMetrics` per package (ordered
        by name), the hub ranking, the number of distinct internal edges, and
        the sorted names of external modules that are depended on.

    Raises:
        TypeError: for a non-mapping ``dependencies`` or ``packages``, a
            dependency or member list that is a bare string or not iterable,
            or a non-string module, dependency, package or member name.
        ValueError: for a blank name, a module listed twice, a package that
            lists itself as a member, a package member that is not an analysed
            module, or a ``min_fan_in`` / ``min_fan_out`` that is not a
            positive integer.
    """
    _check_count(min_fan_in, "min_fan_in")
    _check_count(min_fan_out, "min_fan_out")
    graph, external = _normalize_graph(dependencies)
    members = _normalize_packages(packages, graph)

    fan_in = {module: 0 for module in graph}
    for targets in graph.values():
        for target in targets:
            if target in fan_in:
                fan_in[target] += 1

    module_metrics = tuple(
        ModuleMetrics(
            module=module,
            fan_in=fan_in[module],
            fan_out=len(graph[module]),
            instability=_instability(fan_in[module], len(graph[module])),
            hub_score=fan_in[module] * len(graph[module]),
        )
        for module in sorted(graph)
    )

    package_metrics = tuple(
        _package_metrics(package, tuple(sorted(group)), members, graph)
        for package, group in sorted(members.items())
    )

    return CohesionReport(
        modules=module_metrics,
        packages=package_metrics,
        hubs=rank_coupling_hubs(module_metrics, min_fan_in=min_fan_in, min_fan_out=min_fan_out),
        edges=sum(len(targets) for targets in graph.values()),
        external_dependencies=tuple(sorted(external)),
        min_fan_in=min_fan_in,
        min_fan_out=min_fan_out,
    )


def find_coupling_hubs(
    report: CohesionReport,
    *,
    min_fan_in: int | None = None,
    min_fan_out: int | None = None,
) -> tuple[ModuleMetrics, ...]:
    """Return the hub modules of ``report``, strongest first.

    A hub has ``fan_in >= min_fan_in`` and ``fan_out >= min_fan_out``.  Hubs
    are ordered by descending ``hub_score``, then descending ``fan_in``, then
    module name.  ``min_fan_in`` and ``min_fan_out`` default to the thresholds
    the report was built with.  Raises ``TypeError`` when ``report`` is not a
    :class:`CohesionReport` and ``ValueError`` for a threshold that is not a
    positive integer.
    """
    if not isinstance(report, CohesionReport):
        raise TypeError("report must be a CohesionReport")
    if min_fan_in is None:
        min_fan_in = report.min_fan_in
    if min_fan_out is None:
        min_fan_out = report.min_fan_out
    return rank_coupling_hubs(report.modules, min_fan_in=min_fan_in, min_fan_out=min_fan_out)


def rank_coupling_hubs(
    modules: Iterable[ModuleMetrics],
    *,
    min_fan_in: int = DEFAULT_MIN_FAN_IN,
    min_fan_out: int = DEFAULT_MIN_FAN_OUT,
) -> tuple[ModuleMetrics, ...]:
    """Return the ``modules`` that qualify as hubs, strongest first.

    Used by :func:`analyze_module_cohesion` and :func:`find_coupling_hubs`;
    the returned tuple is deduplicated by module name.  Raises ``TypeError``
    when an item is not a :class:`ModuleMetrics` and ``ValueError`` for a
    threshold that is not a positive integer.
    """
    _check_count(min_fan_in, "min_fan_in")
    _check_count(min_fan_out, "min_fan_out")
    unique: dict[str, ModuleMetrics] = {}
    for metrics in modules:
        if not isinstance(metrics, ModuleMetrics):
            raise TypeError("modules must contain ModuleMetrics records")
        unique[metrics.module] = metrics
    hubs = [
        metrics
        for metrics in unique.values()
        if metrics.fan_in >= min_fan_in and metrics.fan_out >= min_fan_out
    ]
    hubs.sort(key=lambda metrics: (-metrics.hub_score, -metrics.fan_in, metrics.module))
    return tuple(hubs)


def _check_count(value: object, field: str, *, allow_zero: bool = False) -> int:
    """Return ``value`` after checking it is an integer (a positive one unless ``allow_zero``)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if allow_zero else 1):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{field} must be a {qualifier} integer")
    return value


def _check_name(name: object, field: str) -> str:
    """Return ``name`` stripped of surrounding whitespace, checking it is a non-blank string."""
    if not isinstance(name, str):
        raise TypeError(f"{field} name must be a string")
    stripped = name.strip()
    if not stripped:
        raise ValueError(f"{field} name must be a non-empty string")
    return stripped


def _normalize_graph(
    dependencies: Mapping[str, Iterable[str]],
) -> tuple[dict[str, tuple[str, ...]], set[str]]:
    """Return the de-duplicated graph and the external modules it depends on.

    Keys are stripped module names; each value is the sorted tuple of distinct
    targets, with self-dependencies removed.  Targets that are not keys are
    collected as external names.
    """
    if not isinstance(dependencies, Mapping):
        raise TypeError("dependencies must be a mapping of module names to iterables")
    entries: list[tuple[str, Iterable[str]]] = []
    names: set[str] = set()
    for raw_name, targets in dependencies.items():
        name = _check_name(raw_name, "module")
        if name in names:
            raise ValueError(f"duplicate module name {name!r}")
        names.add(name)
        entries.append((name, _normalize_targets(targets, name)))

    graph: dict[str, tuple[str, ...]] = {}
    external: set[str] = set()
    for name, targets in entries:
        graph[name] = tuple(sorted(target for target in targets if target != name))
        external.update(target for target in targets if target not in names)
    return {name: graph[name] for name in sorted(graph)}, external


def _normalize_targets(targets: Iterable[str] | str, module: str) -> set[str]:
    """Return the distinct stripped names in ``targets``.

    A bare string, bytes or non-iterable value is rejected, as is a blank or
    non-string target name.
    """
    if isinstance(targets, (str, bytes)) or not isinstance(targets, Iterable):
        raise TypeError(f"dependencies of module {module!r} must be an iterable of module names")
    return {_check_name(target, "dependency") for target in targets}


def _normalize_packages(
    packages: Mapping[str, Iterable[str]] | None,
    graph: Mapping[str, tuple[str, ...]],
) -> dict[str, set[str]]:
    """Return package name -> set of member modules, ancestors merged in.

    Every module implicitly belongs to the package named after itself and to
    each dotted ancestor, so ``"app.core"`` belongs to ``"app"`` and
    ``"app.core"``.  Explicit entries add further members after checking that
    the package name is a non-blank string, the member list is an iterable of
    non-blank module names, a package never lists itself as a member, and
    every member is an analysed module.
    """
    members: dict[str, set[str]] = {}
    for module in sorted(graph):
        parts = module.split(".")
        for end in range(1, len(parts) + 1):
            members.setdefault(".".join(parts[:end]), set()).add(module)

    if packages is None:
        return members
    if not isinstance(packages, Mapping):
        raise TypeError("packages must be a mapping of package names to iterables")
    for raw_package, raw_members in packages.items():
        package = _check_name(raw_package, "package")
        if isinstance(raw_members, (str, bytes)) or not isinstance(raw_members, Iterable):
            raise TypeError(f"members of package {package!r} must be an iterable of module names")
        for raw_member in raw_members:
            member = _check_name(raw_member, "package member")
            if member == package:
                raise ValueError(f"package {package!r} cannot list itself as a member")
            if member not in graph:
                raise ValueError(f"package {package!r} lists unknown module {member!r}")
            members.setdefault(package, set()).add(member)
        members.setdefault(package, set())
    return members


def _package_metrics(
    package: str,
    modules: tuple[str, ...],
    members: Mapping[str, set[str]],
    graph: Mapping[str, tuple[str, ...]],
) -> PackageMetrics:
    """Return the cross-boundary coupling metrics of ``package``.

    ``fan_in`` counts the distinct modules outside the package that depend on
    a member; ``fan_out`` counts the distinct modules outside the package
    (including external ones) that a member depends on.
    """
    group = members[package]
    fan_in: set[str] = set()
    fan_out: set[str] = set()
    for module in modules:
        for target in graph[module]:
            if target not in group:
                fan_out.add(target)
    for other in sorted(graph):
        if other in group:
            continue
        if any(target in group for target in graph[other]):
            fan_in.add(other)
    return PackageMetrics(
        package=package,
        modules=modules,
        fan_in=len(fan_in),
        fan_out=len(fan_out),
        instability=_instability(len(fan_in), len(fan_out)),
        hub_score=len(fan_in) * len(fan_out),
    )


def _instability(fan_in: int, fan_out: int) -> float:
    """Return ``fan_out / (fan_in + fan_out)``, or ``0.0`` when both are zero."""
    total = fan_in + fan_out
    if total == 0:
        return 0.0
    return fan_out / total
