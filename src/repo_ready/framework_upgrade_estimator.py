"""Estimate effort bands and wave counts for major framework migrations.

Supported migrations: Django, FastAPI, React, Next.js and Pydantic v1 -> v2.

Signals
-------
- Manifest signals: the installed/declared version of each framework is read
  from ``requirements*.txt``, ``pyproject.toml`` (PEP 621 and Poetry tables)
  and ``package.json`` (dependencies, devDependencies, peerDependencies).
  When several manifests mention a framework the lowest version wins.
  Upper-bound-only specs such as ``pydantic<2`` are read as "just below the
  bound" (``1``).
- Code signals: Python files are parsed with :mod:`ast`; JavaScript and
  TypeScript files (no stdlib parser exists) are scanned lexically.  A file
  "uses" a framework when it imports it, and every match of a framework's
  breaking-change rule table counts as one breaking hit.

Estimation
----------
``major_hops`` is the number of breaking release boundaries (``MILESTONES``)
above the current version; an unknown version is conservatively assumed to
be one hop behind.  The effort score is::

    major_hops * 5 + breaking_hits * 3 + breaking_files * 2 + files_using

and maps to a band through ``BANDS`` (``none`` when nothing needs doing).
Waves are planned as one wave per hop (bump the dependency, fix what broke)
plus one extra remediation wave for every further ``FILES_PER_WAVE`` files
carrying breaking hits.

Traversal skips VCS, virtualenv, cache, build and ``node_modules``
directories, never follows symlinks and is deterministic.  Unparseable files
are listed under ``parse_errors``.  Only the Python standard library is used.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import stat
import tomllib
from collections import Counter
from dataclasses import dataclass, field

__all__ = [
    "BANDS",
    "FRAMEWORKS",
    "FrameworkEstimate",
    "MILESTONES",
    "effort_band",
    "estimate",
    "estimate_framework_upgrades",
    "parse_version_spec",
    "plan_waves",
    "scan_js_source",
    "scan_python_source",
]

DJANGO = "django"
FASTAPI = "fastapi"
REACT = "react"
NEXTJS = "nextjs"
PYDANTIC = "pydantic"
FRAMEWORKS = (DJANGO, FASTAPI, REACT, NEXTJS, PYDANTIC)

# Breaking release boundaries per framework, oldest first.  The last entry is
# the migration target.
MILESTONES: dict[str, tuple[tuple[int, ...], ...]] = {
    DJANGO: ((2,), (3,), (4,), (5,)),
    FASTAPI: ((0, 100),),
    REACT: ((16,), (17,), (18,), (19,)),
    NEXTJS: ((12,), (13,), (14,), (15,)),
    PYDANTIC: ((2,),),
}

# Upper score bound (inclusive) per band; anything above is "XL".
BANDS: tuple[tuple[str, int], ...] = (("S", 15), ("M", 40), ("L", 100))
FILES_PER_WAVE = 10

HOP_WEIGHT = 5
HIT_WEIGHT = 3
BREAKING_FILE_WEIGHT = 2
USING_FILE_WEIGHT = 1

# Manifest package name -> framework.
_PACKAGES = {
    "django": DJANGO,
    "fastapi": FASTAPI,
    "pydantic": PYDANTIC,
    "react": REACT,
    "next": NEXTJS,
}
_PYTHON_ROOTS = {"django": DJANGO, "fastapi": FASTAPI, "pydantic": PYDANTIC}
_PY_EXTENSIONS = (".py",)
_JS_EXTENSIONS = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")
SKIPPED_DIRS = frozenset(
    {".git", ".hg", ".tox", ".venv", "venv", "__pycache__", "node_modules",
     ".next", "build", "dist"}
)

# Python breaking-change rules.  Imported names are matched by their dotted
# origin; methods and decorators by attribute/name in files that import the
# framework; keywords by argument name on calls to the listed callables.
_PY_IMPORT_RULES: dict[str, dict[str, str]] = {
    DJANGO: {
        "django.conf.urls.url": "url-removed",
        "django.utils.six": "six-removed",
        "django.utils.encoding.force_text": "force-text-removed",
        "django.utils.encoding.smart_text": "smart-text-removed",
        "django.utils.encoding.python_2_unicode_compatible": "py2-compat-removed",
        "django.utils.translation.ugettext": "ugettext-removed",
        "django.utils.translation.ugettext_lazy": "ugettext-removed",
        "django.utils.translation.ungettext": "ugettext-removed",
        "django.contrib.postgres.fields.JSONField": "postgres-jsonfield-removed",
    },
    FASTAPI: {},
    PYDANTIC: {
        "pydantic.BaseSettings": "basesettings-moved",
        "pydantic.validator": "validator-renamed",
        "pydantic.root_validator": "root-validator-renamed",
        "pydantic.parse_obj_as": "parse-obj-as-removed",
        "pydantic.class_validators": "validator-renamed",
    },
}
_PY_METHOD_RULES: dict[str, dict[str, str]] = {
    DJANGO: {"is_ajax": "is-ajax-removed", "NullBooleanField": "nullbooleanfield-removed"},
    FASTAPI: {"on_event": "on-event-deprecated"},
    PYDANTIC: {
        "dict": "dict-renamed",
        "parse_obj": "parse-obj-renamed",
        "parse_raw": "parse-raw-renamed",
        "parse_file": "parse-file-removed",
        "schema_json": "schema-renamed",
        "update_forward_refs": "update-forward-refs-renamed",
        "from_orm": "from-orm-renamed",
    },
}
_PY_KEYWORD_RULES: dict[str, tuple[frozenset[str], str, str]] = {
    FASTAPI: (
        frozenset({"Query", "Path", "Body", "Header", "Cookie", "Form"}),
        "regex",
        "regex-to-pattern",
    ),
}
_PY_ASSIGN_RULES: dict[str, dict[str, str]] = {
    DJANGO: {"default_app_config": "default-app-config-removed"},
}

# JavaScript/TypeScript breaking-change rules: (signal, compiled pattern).
_JS_RULES: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    REACT: (
        ("reactdom-render", re.compile(r"\bReactDOM\.(?:render|hydrate)\s*\(")),
        ("unmount-component", re.compile(r"\bunmountComponentAtNode\s*\(")),
        ("find-dom-node", re.compile(r"\bfindDOMNode\s*\(")),
        ("legacy-lifecycle", re.compile(
            r"\b(?:UNSAFE_)?component(?:WillMount|WillReceiveProps|WillUpdate)\b")),
        ("default-props", re.compile(r"\.defaultProps\s*=")),
        ("legacy-context", re.compile(r"\b(?:childContextTypes|contextTypes)\b")),
        ("string-ref", re.compile(r"\bref\s*=\s*[\"']")),
        ("test-utils", re.compile(r"[\"']react-dom/test-utils[\"']")),
        ("create-factory", re.compile(r"\bcreateFactory\s*\(")),
    ),
    NEXTJS: (
        ("get-initial-props", re.compile(r"\bgetInitialProps\b")),
        ("pages-data-fetching", re.compile(
            r"\b(?:getServerSideProps|getStaticProps|getStaticPaths)\b")),
        ("next-router", re.compile(r"[\"']next/router[\"']")),
        ("next-head", re.compile(r"[\"']next/head[\"']")),
        ("legacy-image", re.compile(r"[\"']next/legacy/image[\"']")),
        ("runtime-config", re.compile(r"[\"']next/config[\"']")),
        ("next-amp", re.compile(r"[\"']next/amp[\"']")),
    ),
}
_JS_USE_PATTERNS = {
    REACT: re.compile(r"""(?:from\s+|require\s*\(\s*)["']react(?:-dom)?(?:/[^"']*)?["']"""),
    NEXTJS: re.compile(r"""(?:from\s+|require\s*\(\s*)["']next(?:/[^"']*)?["']"""),
}

_SPEC_CLAUSE = re.compile(r"(===|==|~=|>=|<=|!=|\^|~|>|<|=)?\s*v?(\d+(?:\.\d+)*)")
_REQUIREMENT = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(.*)$")


@dataclass(frozen=True)
class FrameworkEstimate:
    """Migration estimate for one detected framework."""

    framework: str
    current_version: str | None
    target_version: str
    major_hops: int
    files_using: int
    breaking_files: int
    breaking_hits: int
    signals: dict[str, int] = field(default_factory=dict)
    score: int = 0
    band: str = "none"
    waves: int = 0

    def to_dict(self) -> dict:
        return {
            "framework": self.framework,
            "current_version": self.current_version,
            "target_version": self.target_version,
            "major_hops": self.major_hops,
            "files_using": self.files_using,
            "breaking_files": self.breaking_files,
            "breaking_hits": self.breaking_hits,
            "signals": dict(sorted(self.signals.items())),
            "score": self.score,
            "band": self.band,
            "waves": self.waves,
        }


def _format_version(version: tuple[int, ...]) -> str:
    return ".".join(str(part) for part in version)


def _just_below(version: tuple[int, ...]) -> tuple[int, ...] | None:
    """Return the closest coarse version strictly below ``version``."""
    trimmed = list(version)
    while len(trimmed) > 1 and trimmed[-1] == 0:
        trimmed.pop()
    trimmed[-1] -= 1
    return tuple(trimmed) if trimmed[-1] >= 0 else None


def parse_version_spec(spec: str) -> tuple[int, ...] | None:
    """Return the lowest version a requirement/semver ``spec`` allows.

    Pins and lower bounds (``==3.2``, ``>=3.2,<4``, ``^17.0.2``, ``~12.3``,
    ``18.2.0``) yield that version; an upper bound alone (``<2``) yields the
    version just below it.  Exclusions (``!=``) are ignored.  Returns ``None``
    when nothing usable is found (``*``, ``latest``, URLs, empty specs).
    """
    lower: list[tuple[int, ...]] = []
    upper: list[tuple[int, ...]] = []
    for operator, number in _SPEC_CLAUSE.findall(spec):
        version = tuple(int(part) for part in number.split("."))
        if operator == "!=":
            continue
        if operator in ("<", "<="):
            below = _just_below(version) if operator == "<" else version
            if below is not None:
                upper.append(below)
        else:
            lower.append(version)
    if lower:
        return min(lower)
    if upper:
        return min(upper)
    return None


def _normalize_package(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _record(versions: dict[str, tuple[int, ...] | None], name: str, spec: str) -> None:
    framework = _PACKAGES.get(_normalize_package(name))
    if framework is None:
        return
    version = parse_version_spec(spec)
    if framework not in versions:
        versions[framework] = version
        return
    known = versions[framework]
    if version is not None and (known is None or version < known):
        versions[framework] = version


def _parse_requirement(line: str, versions: dict) -> None:
    line = line.split("#", 1)[0].split(";", 1)[0].strip()
    if not line or line.startswith("-"):
        return
    match = _REQUIREMENT.match(line)
    if match:
        _record(versions, match.group(1), match.group(2))


def _parse_requirements_txt(text: str, versions: dict) -> None:
    for line in text.splitlines():
        _parse_requirement(line, versions)


def _parse_pyproject(text: str, versions: dict) -> None:
    data = tomllib.loads(text)
    project = data.get("project", {})
    requirements = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        requirements.extend(extra)
    for requirement in requirements:
        if isinstance(requirement, str):
            _parse_requirement(requirement, versions)
    poetry = data.get("tool", {}).get("poetry", {})
    tables = [poetry.get("dependencies", {}), poetry.get("dev-dependencies", {})]
    tables.extend(group.get("dependencies", {}) for group in poetry.get("group", {}).values())
    for table in tables:
        for name, spec in table.items():
            if isinstance(spec, dict):
                spec = spec.get("version", "")
            if isinstance(spec, str):
                _record(versions, name, spec)


def _parse_package_json(text: str, versions: dict) -> None:
    data = json.loads(text)
    if not isinstance(data, dict):
        return
    for key in ("dependencies", "devDependencies", "peerDependencies"):
        table = data.get(key)
        if isinstance(table, dict):
            for name, spec in table.items():
                if isinstance(spec, str):
                    _record(versions, name, spec)


def _qualified(node: ast.AST, aliases: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _qualified(node.value, aliases)
        return f"{base}.{node.attr}" if base else None
    return None


def scan_python_source(source: str) -> dict[str, Counter]:
    """Return per-framework signal counters for one Python ``source``.

    Each counter holds ``"uses"`` (1 when the framework is imported) plus one
    entry per breaking-change signal.  Frameworks that are not imported are
    omitted.  Raises ``SyntaxError``/``ValueError`` for unparseable source.
    """
    tree = ast.parse(source)
    aliases: dict[str, str] = {}
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    head = alias.name.split(".")[0]
                    aliases[head] = head
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.append(node.module)
            for alias in node.names:
                if alias.name != "*":
                    origin = f"{node.module}.{alias.name}"
                    aliases[alias.asname or alias.name] = origin
                    imported.append(origin)

    results: dict[str, Counter] = {}
    for name in imported:
        framework = _PYTHON_ROOTS.get(name.split(".")[0])
        if framework is not None:
            results.setdefault(framework, Counter())["uses"] = 1
    for framework, counter in results.items():
        import_rules = _PY_IMPORT_RULES.get(framework, {})
        for name in imported:
            if name in import_rules:
                counter[import_rules[name]] += 1
        methods = _PY_METHOD_RULES.get(framework, {})
        keyword_rule = _PY_KEYWORD_RULES.get(framework)
        assigns = _PY_ASSIGN_RULES.get(framework, {})
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in methods:
                counter[methods[node.attr]] += 1
            elif isinstance(node, ast.Call) and keyword_rule is not None:
                callables, keyword, signal = keyword_rule
                func = _qualified(node.func, aliases) or ""
                if func.rsplit(".", 1)[-1] in callables and any(
                    kw.arg == keyword for kw in node.keywords
                ):
                    counter[signal] += 1
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in assigns:
                        counter[assigns[target.id]] += 1
            elif framework == PYDANTIC and isinstance(node, ast.ClassDef):
                if any(isinstance(item, ast.ClassDef) and item.name == "Config"
                       for item in node.body):
                    counter["class-config-renamed"] += 1
    return results


def scan_js_source(source: str) -> dict[str, Counter]:
    """Return per-framework signal counters for one JS/TS ``source``.

    Mirrors :func:`scan_python_source`; breaking rules only count in files
    that import the framework.
    """
    results: dict[str, Counter] = {}
    for framework, pattern in _JS_USE_PATTERNS.items():
        if not pattern.search(source):
            continue
        counter = Counter({"uses": 1})
        for signal, rule in _JS_RULES[framework]:
            hits = len(rule.findall(source))
            if hits:
                counter[signal] += hits
        results[framework] = counter
    return results


def effort_band(score: int) -> str:
    """Map an effort ``score`` to ``none``/``S``/``M``/``L``/``XL``."""
    if score <= 0:
        return "none"
    for band, upper in BANDS:
        if score <= upper:
            return band
    return "XL"


def plan_waves(major_hops: int, breaking_files: int) -> int:
    """Return the number of migration waves for the given workload."""
    if major_hops <= 0 and breaking_files <= 0:
        return 0
    extra = max(0, math.ceil(breaking_files / FILES_PER_WAVE) - 1)
    return max(1, major_hops) + extra


def estimate(
    framework: str,
    current_version: tuple[int, ...] | None,
    signals: dict[str, int] | None = None,
    files_using: int = 0,
    breaking_files: int = 0,
) -> FrameworkEstimate:
    """Build the estimate for ``framework`` from version and code signals.

    ``signals`` maps breaking-change signal ids to hit counts.  Raises
    ``ValueError`` for unknown frameworks.
    """
    if framework not in MILESTONES:
        raise ValueError(f"unknown framework: {framework}")
    milestones = MILESTONES[framework]
    signals = {key: value for key, value in (signals or {}).items() if value}
    if current_version is None:
        hops = 1
    else:
        hops = sum(1 for milestone in milestones if current_version < milestone)
    hits = sum(signals.values())
    score = (hops * HOP_WEIGHT + hits * HIT_WEIGHT
             + breaking_files * BREAKING_FILE_WEIGHT + files_using * USING_FILE_WEIGHT)
    if hops == 0 and hits == 0:
        score = 0
    return FrameworkEstimate(
        framework=framework,
        current_version=None if current_version is None else _format_version(current_version),
        target_version=_format_version(milestones[-1]),
        major_hops=hops,
        files_using=files_using,
        breaking_files=breaking_files,
        breaking_hits=hits,
        signals=signals,
        score=score,
        band=effort_band(score),
        waves=plan_waves(hops, breaking_files if hits else 0),
    )


def _iter_files(root: str):
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name not in SKIPPED_DIRS)
        for filename in sorted(filenames):
            path = os.path.join(dirpath, filename)
            try:
                mode = os.stat(path, follow_symlinks=False).st_mode
            except OSError:
                continue
            if stat.S_ISREG(mode):
                yield path, filename


def _manifest_parser(filename: str):
    if filename == "package.json":
        return _parse_package_json
    if filename == "pyproject.toml":
        return _parse_pyproject
    if filename.startswith("requirements") and filename.endswith(".txt"):
        return _parse_requirements_txt
    return None


def estimate_framework_upgrades(root) -> dict:
    """Scan ``root`` and estimate migration effort per detected framework.

    A framework is detected when a manifest declares it or a source file
    imports it.  Raises ``NotADirectoryError`` when ``root`` is not a
    directory.

    Returns:
        A dict with:

        - ``files_scanned``: source files parsed successfully;
        - ``frameworks``: :meth:`FrameworkEstimate.to_dict` entries in
          ``FRAMEWORKS`` order;
        - ``total_waves``: sum of waves across frameworks;
        - ``overall_band``: the largest band across frameworks;
        - ``parse_errors``: ``{"path", "message"}`` dicts sorted by path.
    """
    root = os.fsdecode(os.fspath(root))
    if not os.path.isdir(root):
        raise NotADirectoryError(f"not a directory: {root}")

    versions: dict[str, tuple[int, ...] | None] = {}
    totals: dict[str, Counter] = {}
    files_using: Counter = Counter()
    breaking_files: Counter = Counter()
    parse_errors: list[dict] = []
    files_scanned = 0
    for path, filename in _iter_files(root):
        manifest_parser = _manifest_parser(filename)
        if filename.endswith(_PY_EXTENSIONS):
            scanner = scan_python_source
        elif filename.endswith(_JS_EXTENSIONS):
            scanner = scan_js_source
        elif manifest_parser is None:
            continue
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        try:
            with open(path, "rb") as handle:
                text = handle.read().decode("utf-8")
            if manifest_parser is not None:
                manifest_parser(text, versions)
                continue
            found = scanner(text)
        except OSError:
            continue
        except UnicodeDecodeError:
            parse_errors.append({"path": rel, "message": "not valid UTF-8"})
            continue
        except (SyntaxError, ValueError, tomllib.TOMLDecodeError) as exc:
            message = exc.msg if isinstance(exc, SyntaxError) else str(exc)
            parse_errors.append({"path": rel, "message": message})
            continue
        files_scanned += 1
        for framework, counter in found.items():
            uses = counter.pop("uses", 0)
            files_using[framework] += uses
            if counter:
                breaking_files[framework] += 1
            totals.setdefault(framework, Counter()).update(counter)

    detected = [fw for fw in FRAMEWORKS if fw in versions or fw in totals or files_using[fw]]
    estimates = [
        estimate(
            framework,
            versions.get(framework),
            dict(totals.get(framework, {})),
            files_using=files_using[framework],
            breaking_files=breaking_files[framework],
        )
        for framework in detected
    ]
    band_order = ["none", *(band for band, _ in BANDS), "XL"]
    overall = max((item.band for item in estimates), key=band_order.index, default="none")
    return {
        "files_scanned": files_scanned,
        "frameworks": [item.to_dict() for item in estimates],
        "total_waves": sum(item.waves for item in estimates),
        "overall_band": overall,
        "parse_errors": sorted(parse_errors, key=lambda error: error["path"]),
    }
