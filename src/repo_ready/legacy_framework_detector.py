"""Detect legacy framework and runtime footprints in dependency manifests.

Pure standard library.  :func:`detect_legacy_frameworks` takes a mapping of
manifest path to manifest content and reads, by file name:

- ``pyproject.toml``: ``project.requires-python``, ``project.dependencies``,
  ``project.optional-dependencies`` and ``tool.poetry.dependencies``
  (Python, Django, Flask);
- ``requirements*.txt``: Django and Flask requirement lines;
- ``package.json``: ``dependencies``, ``devDependencies`` and
  ``peerDependencies`` (React, AngularJS as the ``angular`` package, Express);
- ``pom.xml``: ``java.version`` / ``maven.compiler.*`` properties and the
  ``maven-compiler-plugin`` ``source`` / ``target`` / ``release`` settings;
- ``Gemfile``: the ``rails`` gem.

Manifests may be nested (``backend/requirements.txt``); other files are
ignored.  ``pyproject.toml`` and ``package.json`` may also be given already
parsed as dicts.  Unparseable manifests yield no findings.

Version ranges resolve to their lowest admitted version (``>=3.8`` is
``3.8``), because that is the oldest release the project claims to support.
Each version maps to a release cycle (``3.8`` for Python, the major version
otherwise, with Java ``1.8`` meaning ``8``) which is looked up in
:data:`LEGACY_RULES`; only listed cycles are reported.  Severity, target and
effort band come straight from that table, so results are deterministic.
"""

from __future__ import annotations

import json
import re
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import PurePosixPath

from .eol_runtime_detector import lowest_version

__all__ = [
    "EFFORT_BANDS",
    "LEGACY_RULES",
    "SEVERITIES",
    "TARGETS",
    "FrameworkFinding",
    "detect_legacy_frameworks",
    "summarize_legacy_risk",
]

#: Severities from most to least urgent.
SEVERITIES = ("critical", "high", "medium")

#: Migration effort bands from smallest to largest.
EFFORT_BANDS = ("small", "medium", "large", "xlarge")

#: Legacy release cycle per framework mapped to ``(severity, effort band)``.
LEGACY_RULES: dict[str, dict[str, tuple[str, str]]] = {
    "django": {"2": ("critical", "large"), "3": ("high", "medium")},
    "flask": {"1": ("high", "medium")},
    "react": {"16": ("high", "large"), "17": ("medium", "medium")},
    "angularjs": {"1": ("critical", "xlarge")},
    "express": {"3": ("critical", "large")},
    "rails": {"5": ("critical", "xlarge"), "6": ("high", "large")},
    "java": {"8": ("high", "large"), "11": ("medium", "medium")},
    "python": {"3.8": ("critical", "medium"), "3.9": ("high", "small")},
}

#: Recommended long-term-support (or current stable) target per framework.
TARGETS = {
    "django": "Django 5.2 LTS",
    "flask": "Flask 3.1",
    "react": "React 19",
    "angularjs": "Angular 21 LTS",
    "express": "Express 5",
    "rails": "Rails 8.1",
    "java": "Java 25 LTS",
    "python": "Python 3.13",
}

_PYTHON_PACKAGES = {"django": "django", "flask": "flask"}
_NPM_PACKAGES = {"react": "react", "angular": "angularjs", "express": "express"}
_POM_PROPERTIES = ("java.version", "maven.compiler.source", "maven.compiler.target", "maven.compiler.release")
_COMPILER_SETTINGS = ("source", "target", "release")

_REQUIREMENT_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*([^;]*)")
_GEM_RE = re.compile(r"""^gem\s+(["'])rails\1((?:\s*,\s*(["'])[^"']*\3)*)""")
_QUOTED_RE = re.compile(r"""["']([^"']*)["']""")

Pin = tuple[str, str]  # (framework, version spec)


@dataclass(frozen=True)
class FrameworkFinding:
    """A legacy framework or runtime release found in one manifest."""

    framework: str
    version: str
    cycle: str
    source: str
    severity: str
    target: str
    effort: str


def _package(name: str, table: Mapping[str, str]) -> str | None:
    return table.get(name.strip().lower().replace("_", "-"))


def _requirement_pin(line: str) -> Pin | None:
    match = _REQUIREMENT_RE.match(line.strip())
    framework = _package(match.group(1), _PYTHON_PACKAGES) if match else None
    if framework and match.group(2).strip():
        return (framework, match.group(2).strip())
    return None


def _load(content: object, parse) -> Mapping | None:
    if isinstance(content, Mapping):
        return content
    try:
        data = parse(content)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, Mapping) else None


def _pyproject_pins(content: object) -> list[Pin]:
    data = _load(content, tomllib.loads)
    if data is None:
        return []
    pins: list[Pin] = []
    project = data.get("project") if isinstance(data.get("project"), Mapping) else {}
    if isinstance(project.get("requires-python"), str):
        pins.append(("python", project["requires-python"]))
    groups = [project.get("dependencies")]
    optional = project.get("optional-dependencies")
    if isinstance(optional, Mapping):
        groups.extend(optional[extra] for extra in sorted(optional))
    for requirements in groups:
        for requirement in requirements if isinstance(requirements, list) else []:
            pin = _requirement_pin(str(requirement))
            if pin:
                pins.append(pin)

    tool = data.get("tool") if isinstance(data.get("tool"), Mapping) else {}
    poetry = tool.get("poetry") if isinstance(tool.get("poetry"), Mapping) else {}
    dependencies = poetry.get("dependencies")
    for name, value in sorted(dependencies.items()) if isinstance(dependencies, Mapping) else []:
        spec = value.get("version") if isinstance(value, Mapping) else value
        framework = "python" if name == "python" else _package(name, _PYTHON_PACKAGES)
        if framework and isinstance(spec, str):
            pins.append((framework, spec))
    return pins


def _requirements_pins(content: object) -> list[Pin]:
    if not isinstance(content, str):
        return []
    pins: list[Pin] = []
    for line in content.splitlines():
        line = line.split(" #", 1)[0].strip()
        if line and not line.startswith(("#", "-")):
            pin = _requirement_pin(line)
            if pin:
                pins.append(pin)
    return pins


def _package_json_pins(content: object) -> list[Pin]:
    data = _load(content, json.loads)
    if data is None:
        return []
    pins: list[Pin] = []
    for field in ("dependencies", "devDependencies", "peerDependencies"):
        section = data.get(field)
        for name, spec in sorted(section.items()) if isinstance(section, Mapping) else []:
            framework = _package(name, _NPM_PACKAGES)
            if framework and isinstance(spec, str):
                pins.append((framework, spec))
    return pins


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _pom_pins(content: object) -> list[Pin]:
    if not isinstance(content, str):
        return []
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return []
    pins: list[Pin] = []
    for element in root.iter():
        name = _local(element.tag)
        children = {_local(child.tag): (child.text or "").strip() for child in element}
        if name == "properties":
            pins.extend(("java", children[key]) for key in _POM_PROPERTIES if children.get(key))
        elif name == "plugin" and children.get("artifactId") == "maven-compiler-plugin":
            for child in element:
                if _local(child.tag) == "configuration":
                    settings = {_local(item.tag): (item.text or "").strip() for item in child}
                    pins.extend(("java", settings[key]) for key in _COMPILER_SETTINGS if settings.get(key))
    return pins


def _gemfile_pins(content: object) -> list[Pin]:
    if not isinstance(content, str):
        return []
    pins: list[Pin] = []
    for line in content.splitlines():
        match = _GEM_RE.match(line.strip())
        constraints = _QUOTED_RE.findall(match.group(2)) if match else []
        if constraints:
            pins.append(("rails", ",".join(constraints)))
    return pins


def _parser(path: str):
    name = PurePosixPath(path.replace("\\", "/")).name
    if name == "pyproject.toml":
        return _pyproject_pins
    if fnmatch(name, "requirements*.txt"):
        return _requirements_pins
    if name == "package.json":
        return _package_json_pins
    if name == "pom.xml":
        return _pom_pins
    if name == "Gemfile":
        return _gemfile_pins
    return None


def _cycle(framework: str, version: str) -> str:
    parts = version.split(".")
    if framework == "java" and parts[0] == "1" and len(parts) > 1:
        parts = parts[1:]
    width = 2 if framework == "python" else 1
    return ".".join(str(int(part)) for part in parts[:width])


def _sort_key(finding: FrameworkFinding) -> tuple:
    cycle = tuple(int(part) for part in finding.cycle.split("."))
    return (SEVERITIES.index(finding.severity), finding.framework, cycle, finding.source)


def detect_legacy_frameworks(manifests: Mapping[str, object]) -> list[FrameworkFinding]:
    """Return legacy framework findings for ``manifests`` (path -> content).

    Findings are deduplicated per framework, cycle and manifest, and sorted by
    severity (most urgent first), framework, cycle and manifest path.
    """
    findings: dict[tuple[str, str, str], FrameworkFinding] = {}
    for source in sorted(manifests):
        parser = _parser(source)
        for framework, spec in parser(manifests[source]) if parser else []:
            version = lowest_version(spec)
            cycle = _cycle(framework, version) if version else ""
            rule = LEGACY_RULES[framework].get(cycle)
            if rule is None or (framework, cycle, source) in findings:
                continue
            severity, effort = rule
            findings[(framework, cycle, source)] = FrameworkFinding(
                framework=framework,
                version=version,
                cycle=cycle,
                source=source,
                severity=severity,
                target=TARGETS[framework],
                effort=effort,
            )
    return sorted(findings.values(), key=_sort_key)


def summarize_legacy_risk(findings: Iterable[FrameworkFinding]) -> dict[str, object]:
    """Aggregate ``findings`` into a JSON-serializable risk summary.

    Returns ``total``, ``by_severity`` (count per severity), ``highest_severity``
    and ``overall_effort`` (the largest effort band, ``none`` without
    findings), ``frameworks`` (sorted unique names) and ``targets``
    (framework -> recommended target).
    """
    findings = list(findings)
    by_severity = {severity: sum(f.severity == severity for f in findings) for severity in SEVERITIES}
    highest = next((severity for severity in SEVERITIES if by_severity[severity]), None)
    efforts = [EFFORT_BANDS.index(f.effort) for f in findings]
    frameworks = sorted({f.framework for f in findings})
    return {
        "total": len(findings),
        "by_severity": by_severity,
        "highest_severity": highest,
        "overall_effort": EFFORT_BANDS[max(efforts)] if efforts else "none",
        "frameworks": frameworks,
        "targets": {framework: TARGETS[framework] for framework in frameworks},
    }
