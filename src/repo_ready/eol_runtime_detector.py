"""Detect end-of-life runtimes and frameworks pinned across a repository.

Pure standard library.  :func:`detect_eol_runtimes` reads, under ``root``:

- ``pyproject.toml``: ``project.requires-python``, ``tool.poetry.dependencies``
  (including its ``python`` key) and ``project.dependencies`` /
  ``project.optional-dependencies`` entries naming a tracked framework;
- ``package.json``: ``engines.node`` and tracked frameworks in
  ``dependencies`` / ``devDependencies``;
- ``go.mod``: the ``go`` and ``toolchain`` directives;
- ``Dockerfile``, ``Dockerfile.*`` and ``*.Dockerfile``: ``FROM`` images of
  Python, Node, Go and Java (OpenJDK, Temurin, Corretto, Semeru);
- CI configs (``.github/workflows/*.yml``/``*.yaml``, ``.gitlab-ci.yml``,
  ``.circleci/config.yml``, ``.travis.yml``): ``python-version``,
  ``node-version``, ``go-version`` and ``java-version`` keys, Travis
  ``python``/``node_js``/``go``/``jdk`` keys, and ``image:``/``container:``
  values.  YAML is scanned as plain text, so no YAML dependency is needed.

Version ranges resolve to their lowest admitted version (``>=3.8,<4`` is
``3.8``; ``^14 || ^16`` is ``14``), since that is the oldest runtime the
project claims to support.  Each pin is mapped to a release cycle (``3.8``
for Python and Go, ``18`` for Node and Java, where ``1.8`` means ``8``) and
classified against :data:`EOL_DATES` as of ``today``:

- ``eol``: the cycle's end-of-life date has passed;
- ``unsupported``: the cycle is older than the newest tracked cycle but not
  listed at all (for example Python 3.5 or Node 11);
- ``near_eol``: end of life falls within ``warn_days``;
- ``supported``: end of life is further away, or none is announced;
- ``unknown``: the cycle is newer than every tracked cycle.

Values that name no version (``lts/*``, ``latest``, ``3.x``) become warnings;
GitHub expressions (``${{ ... }}``), ``$VARIABLES`` and images without a
version tag (``python:latest``, ``node:lts-alpine``) are skipped silently.
The result is a JSON-serializable dict with deterministic ordering.
"""

from __future__ import annotations

import json
import re
import tomllib
from datetime import date
from pathlib import Path

__all__ = ["EOL_DATES", "classify", "detect_eol_runtimes", "lowest_version"]

#: End-of-life date per release cycle; ``None`` means no EOL is announced.
EOL_DATES: dict[str, dict[str, str | None]] = {
    "python": {
        "2.7": "2020-01-01",
        "3.6": "2021-12-23",
        "3.7": "2023-06-27",
        "3.8": "2024-10-07",
        "3.9": "2025-10-31",
        "3.10": "2026-10-31",
        "3.11": "2027-10-31",
        "3.12": "2028-10-31",
        "3.13": "2029-10-31",
        "3.14": "2030-10-31",
    },
    "node": {
        "10": "2021-04-30",
        "12": "2022-04-30",
        "14": "2023-04-30",
        "15": "2021-06-01",
        "16": "2023-09-11",
        "17": "2022-06-01",
        "18": "2025-04-30",
        "19": "2023-06-01",
        "20": "2026-04-30",
        "21": "2024-06-01",
        "22": "2027-04-30",
        "23": "2025-06-01",
        "24": "2028-04-30",
    },
    "go": {
        "1.18": "2023-02-01",
        "1.19": "2023-09-06",
        "1.20": "2024-02-06",
        "1.21": "2024-08-13",
        "1.22": "2025-02-11",
        "1.23": "2025-08-12",
        "1.24": "2026-02-10",
        "1.25": "2026-08-11",
        "1.26": "2027-02-09",
    },
    "java": {
        "7": "2022-07-19",
        "8": "2030-12-31",
        "9": "2018-03-20",
        "10": "2018-09-25",
        "11": "2027-10-31",
        "12": "2019-09-17",
        "13": "2020-03-17",
        "14": "2020-09-15",
        "15": "2021-03-16",
        "16": "2021-09-14",
        "17": "2027-10-31",
        "18": "2022-09-20",
        "19": "2023-03-21",
        "20": "2023-09-19",
        "21": "2029-12-31",
        "22": "2024-09-17",
        "23": "2025-03-18",
        "24": "2025-09-16",
        "25": "2031-09-30",
    },
    "django": {
        "1.11": "2020-04-01",
        "2.2": "2022-04-11",
        "3.0": "2021-04-06",
        "3.1": "2021-12-07",
        "3.2": "2024-04-01",
        "4.0": "2023-04-01",
        "4.1": "2023-12-01",
        "4.2": "2026-04-30",
        "5.0": "2025-04-02",
        "5.1": "2025-12-31",
        "5.2": "2028-04-30",
        "6.0": "2027-04-30",
    },
    "vue": {
        "2": "2023-12-31",
        "3": None,
    },
    "angular": {
        "12": "2022-11-12",
        "13": "2023-05-04",
        "14": "2023-11-18",
        "15": "2024-05-18",
        "16": "2024-11-08",
        "17": "2025-05-15",
        "18": "2025-11-21",
        "19": "2026-05-19",
        "20": "2026-11-28",
        "21": "2027-05-19",
    },
}

RUNTIMES = ("python", "node", "go", "java")

#: Number of version components that identify a release cycle.
_CYCLE_PARTS = {"python": 2, "go": 2, "django": 2, "node": 1, "java": 1, "vue": 1, "angular": 1}

#: Package name (PyPI or npm) to tracked framework.
_FRAMEWORK_PACKAGES = {"django": "django", "vue": "vue", "@angular/core": "angular"}

#: Container image name (last path component) to runtime.
_IMAGE_RUNTIMES = {
    "python": "python",
    "node": "node",
    "golang": "go",
    "go": "go",
    "openjdk": "java",
    "eclipse-temurin": "java",
    "amazoncorretto": "java",
    "ibm-semeru-runtimes": "java",
}

_WORKFLOW_KEYS = {
    "python-version": "python",
    "node-version": "node",
    "go-version": "go",
    "java-version": "java",
}
_TRAVIS_KEYS = {"python": "python", "node_js": "node", "go": "go", "jdk": "java"}

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)*")
_OPERATOR_SPACE_RE = re.compile(r"([<>=!~^])\s+")
_REQUIREMENT_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*([^;]*)")
_GO_DIRECTIVE_RE = re.compile(r"^(go|toolchain)\s+(\S+)")
_FROM_RE = re.compile(r"^FROM\s+(?:--\S+\s+)*(\S+)", re.IGNORECASE)
_IMAGE_KEY_RE = re.compile(r"^(?:-\s+)?(?:image|container)\s*:\s*(\S.*)$")

Release = tuple[int, ...]
Pin = tuple[str, str, str]  # (source, subject, raw version)


def _release(text: str) -> Release:
    return tuple(int(part) for part in text.split("."))


def lowest_version(spec: str) -> str | None:
    """Return the lowest version admitted by ``spec``, or ``None`` if it names none.

    Understands PEP 440 and npm/Poetry styles: ``>=3.8,<4``, ``^16.0.0``,
    ``~=3.11``, ``14.x``, ``^14 || ^16``, ``go1.21.0``, ``openjdk8``.
    Upper-bound and exclusion clauses (``<``, ``<=``, ``!=``) are ignored.
    """
    candidates: list[str] = []
    for alternative in spec.split("||"):
        alternative = _OPERATOR_SPACE_RE.sub(r"\1", alternative)
        for clause in re.split(r"[,\s]+", alternative):
            if not clause or clause.startswith(("<", "!")):
                continue
            match = _NUMBER_RE.search(clause)
            if match:
                candidates.append(match.group(0))
                break
    if not candidates:
        return None
    return min(candidates, key=_release)


def _cycle(subject: str, version: str) -> str | None:
    parts = version.split(".")
    if subject == "java" and parts[0] == "1" and len(parts) > 1:
        parts = parts[1:]
    width = _CYCLE_PARTS[subject]
    if len(parts) < width:
        return None
    return ".".join(str(int(part)) for part in parts[:width])


def classify(subject: str, spec: str, today: date, warn_days: int = 180) -> dict[str, object] | None:
    """Classify a pinned ``spec`` of ``subject`` (a key of :data:`EOL_DATES`).

    Returns ``{"subject", "version", "cycle", "eol", "status"}``, or ``None``
    when ``spec`` does not resolve to a release cycle.
    """
    version = lowest_version(spec)
    cycle = _cycle(subject, version) if version else None
    if cycle is None:
        return None
    table = EOL_DATES[subject]
    eol = table.get(cycle)
    if cycle in table:
        if eol is None:
            status = "supported"
        else:
            remaining = (date.fromisoformat(eol) - today).days
            status = "eol" if remaining <= 0 else "near_eol" if remaining <= warn_days else "supported"
    elif _release(cycle) < max(_release(known) for known in table):
        status = "unsupported"
    else:
        status = "unknown"
    return {"subject": subject, "version": version, "cycle": cycle, "eol": eol, "status": status}


def _framework(name: str) -> str | None:
    return _FRAMEWORK_PACKAGES.get(name.lower().replace("_", "-"))


def _is_templated(value: str) -> bool:
    """Return whether ``value`` is a ``${{ ... }}`` expression or ``$VARIABLE``."""
    return "$" in value


def _pyproject_pins(root: Path, warnings: list[str]) -> list[Pin]:
    path = root / "pyproject.toml"
    if not path.is_file():
        return []
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        warnings.append("pyproject.toml could not be parsed")
        return []
    pins: list[Pin] = []
    project = data.get("project") if isinstance(data.get("project"), dict) else {}
    requires_python = project.get("requires-python")
    if isinstance(requires_python, str):
        pins.append(("pyproject.toml:project.requires-python", "python", requires_python))

    groups = {"project.dependencies": project.get("dependencies")}
    optional = project.get("optional-dependencies")
    if isinstance(optional, dict):
        for extra in sorted(optional):
            groups[f"project.optional-dependencies.{extra}"] = optional[extra]
    for field, requirements in groups.items():
        for requirement in requirements if isinstance(requirements, list) else []:
            match = _REQUIREMENT_RE.match(str(requirement).strip())
            framework = _framework(match.group(1)) if match else None
            if framework and match.group(2).strip():
                pins.append((f"pyproject.toml:{field}", framework, match.group(2).strip()))

    tool = data.get("tool") if isinstance(data.get("tool"), dict) else {}
    poetry = tool.get("poetry") if isinstance(tool.get("poetry"), dict) else {}
    dependencies = poetry.get("dependencies")
    for name, value in sorted(dependencies.items()) if isinstance(dependencies, dict) else []:
        spec = value.get("version") if isinstance(value, dict) else value
        subject = "python" if name == "python" else _framework(name)
        if subject and isinstance(spec, str):
            pins.append((f"pyproject.toml:tool.poetry.dependencies.{name}", subject, spec))
    return pins


def _package_json_pins(root: Path, warnings: list[str]) -> list[Pin]:
    path = root / "package.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        warnings.append("package.json could not be parsed")
        return []
    if not isinstance(data, dict):
        warnings.append("package.json is not a JSON object")
        return []
    pins: list[Pin] = []
    engines = data.get("engines")
    if isinstance(engines, dict) and isinstance(engines.get("node"), str):
        pins.append(("package.json:engines.node", "node", engines["node"]))
    for field in ("dependencies", "devDependencies"):
        section = data.get(field)
        for name, spec in sorted(section.items()) if isinstance(section, dict) else []:
            framework = _framework(name)
            if framework and isinstance(spec, str):
                pins.append((f"package.json:{field}.{name}", framework, spec))
    return pins


def _read_lines(root: Path, path: Path, warnings: list[str]) -> list[str]:
    rel = path.relative_to(root).as_posix()
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        warnings.append(f"{rel}: could not be read")
        return []


def _go_mod_pins(root: Path, warnings: list[str]) -> list[Pin]:
    path = root / "go.mod"
    if not path.is_file():
        return []
    pins: list[Pin] = []
    for lineno, line in enumerate(_read_lines(root, path, warnings), start=1):
        match = _GO_DIRECTIVE_RE.match(line.split("//", 1)[0].strip())
        if match:
            pins.append((f"go.mod:{lineno}", "go", match.group(2)))
    return pins


def _image_pin(source: str, image: str) -> Pin | None:
    """Return a pin for a container image such as ``python:3.8-slim``.

    Only tags starting with a version count; ``latest``, ``lts-alpine`` and
    untagged images say nothing about the runtime cycle and are skipped.
    """
    image = image.split("@", 1)[0]
    name, _, tag = image.rpartition(":") if ":" in image.rsplit("/", 1)[-1] else (image, "", "")
    runtime = _IMAGE_RUNTIMES.get(name.rsplit("/", 1)[-1].lower())
    version = _NUMBER_RE.match(tag)
    if runtime is None or version is None or _is_templated(image):
        return None
    return (source, runtime, version.group(0))


def _dockerfile_pins(root: Path, warnings: list[str]) -> list[Pin]:
    paths = {*root.glob("Dockerfile"), *root.glob("Dockerfile.*"), *root.glob("*.Dockerfile")}
    pins: list[Pin] = []
    for path in sorted(p for p in paths if p.is_file()):
        rel = path.relative_to(root).as_posix()
        for lineno, line in enumerate(_read_lines(root, path, warnings), start=1):
            match = _FROM_RE.match(line.strip())
            pin = _image_pin(f"{rel}:{lineno}", match.group(1)) if match else None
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


def _ci_pins(rel: str, raw_lines: list[str], keys: dict[str, str]) -> list[Pin]:
    lines = [_strip_comment(raw).rstrip() for raw in raw_lines]
    key_re = re.compile(r"^(?:-\s+)?(" + "|".join(map(re.escape, keys)) + r")\s*:(.*)$")
    pins: list[Pin] = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        image = _IMAGE_KEY_RE.match(stripped)
        if image:
            pin = _image_pin(f"{rel}:{index + 1}", _unquote(image.group(1)))
            if pin:
                pins.append(pin)
            continue
        match = key_re.match(stripped)
        if not match:
            continue
        for lineno, value in _yaml_values(lines, index, match.group(2).strip()):
            if not _is_templated(value):
                pins.append((f"{rel}:{lineno}", keys[match.group(1)], value))
    return pins


def _ci_files(root: Path) -> list[tuple[Path, dict[str, str]]]:
    workflows = root / ".github" / "workflows"
    files = [
        (path, _WORKFLOW_KEYS)
        for path in sorted([*workflows.glob("*.yml"), *workflows.glob("*.yaml")])
    ]
    files.append((root / ".gitlab-ci.yml", _WORKFLOW_KEYS))
    files.append((root / ".circleci" / "config.yml", _WORKFLOW_KEYS))
    files.append((root / ".travis.yml", _TRAVIS_KEYS))
    return [(path, keys) for path, keys in files if path.is_file()]


def detect_eol_runtimes(
    root: str | Path, today: date | None = None, warn_days: int = 180
) -> dict[str, object]:
    """Scan manifests, Dockerfiles and CI configs under ``root`` for EOL pins.

    ``today`` defaults to :func:`datetime.date.today`; pass it explicitly for
    reproducible output.  Returns a dict with keys ``today`` (ISO date),
    ``findings`` (``{"source", "kind", "subject", "pinned", "version",
    "cycle", "eol", "status"}`` per pin, ``kind`` being ``runtime`` or
    ``framework`` and ``source`` a ``path:line`` or ``path:field``),
    ``summary`` (count per status), ``warnings`` and ``ok`` (true when no
    finding is ``eol`` or ``unsupported``).
    """
    root = Path(root)
    today = today or date.today()
    warnings: list[str] = []

    pins = [
        *_pyproject_pins(root, warnings),
        *_package_json_pins(root, warnings),
        *_go_mod_pins(root, warnings),
        *_dockerfile_pins(root, warnings),
    ]
    for path, keys in _ci_files(root):
        rel = path.relative_to(root).as_posix()
        pins.extend(_ci_pins(rel, _read_lines(root, path, warnings), keys))

    findings: list[dict[str, object]] = []
    for source, subject, pinned in pins:
        result = classify(subject, pinned, today, warn_days)
        if result is None:
            warnings.append(f"{source}: cannot resolve {subject} version {pinned!r}")
            continue
        kind = "runtime" if subject in RUNTIMES else "framework"
        findings.append({"source": source, "kind": kind, "pinned": pinned, **result})

    statuses = ("eol", "unsupported", "near_eol", "supported", "unknown")
    summary = {status: sum(f["status"] == status for f in findings) for status in statuses}
    return {
        "today": today.isoformat(),
        "findings": findings,
        "summary": summary,
        "warnings": warnings,
        "ok": summary["eol"] == 0 and summary["unsupported"] == 0,
    }
