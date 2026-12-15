"""Static dependency-lock presence and consistency checks.

The checks are bounded and read-only: they parse the lock files and manifests
of one project directory with the standard library only and never invoke a
subprocess, package manager, resolver, or network operation. Transitive
dependency completeness and registry freshness are out of scope.
"""

from __future__ import annotations

import json
import operator
import re
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path, PurePosixPath

from .models import FAIL, PASS, WARN, Finding, repo_path

MAX_FILE_BYTES = 8 * 1024 * 1024

LOCK_OK = "dependency.lock_ok"
LOCK_MISSING = "dependency.lock_missing"
LOCK_UNPINNED = "dependency.lock_unpinned"
LOCK_DUPLICATE = "dependency.lock_duplicate"
LOCK_CONFLICT = "dependency.lock_conflict"
LOCK_INCONSISTENT = "dependency.lock_inconsistent"
LOCK_UNSUPPORTED = "dependency.lock_unsupported"
MANIFEST_INVALID = "dependency.manifest_invalid"

NODE_SECTIONS = ("dependencies", "devDependencies")

_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")
_NAME = r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
_REQUIREMENT_RE = re.compile(_NAME + r"\s*(?:\[[^\]]*\])?\s*(?P<spec>.*)", re.DOTALL)
_EXACT_PIN_RE = re.compile(r"==\s*(?P<version>[^\s,*=<>!~;]+)")
_VCS_RE = re.compile(r"(?:git|hg|svn|bzr)\+")
_ARCHIVE_SUFFIXES = (".whl", ".tar.gz", ".tgz", ".zip")
_VERSION_RE = re.compile(
    r"v?(?P<release>\d+(?:\.\d+)*)"
    r"(?:[-_.]?(?P<pre>a|b|rc)[-_.]?(?P<pre_n>\d+))?"
    r"(?:[-_.]?post[-_.]?(?P<post>\d+))?"
    r"(?:[-_.]?dev[-_.]?(?P<dev>\d+))?",
    re.IGNORECASE,
)
_PRE_PHASES = {"a": 0, "b": 1, "rc": 2}
_CLAUSE_RE = re.compile(r"(?P<op>===|==|!=|~=|<=|>=|<|>)\s*(?P<target>\S+)")
_COMPARATORS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<=": operator.le,
    ">=": operator.ge,
    "<": operator.lt,
    ">": operator.gt,
}
_EXACT_NPM_VERSION_RE = re.compile(r"=?v?\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.+-]+)?")
_GO_REQUIRE_RE = re.compile(r"require\b\s*(?P<rest>.*)")
_GO_SUM_LINE_RE = re.compile(r"\S+ v\S+ h1:[A-Za-z0-9+/]+=*")


def check_locks(root: Path | str, project: str = ".") -> tuple[Finding, ...]:
    """Run the Python, Node, Go and Rust lock checks for ``project`` inside ``root``."""
    findings = (
        check_python_locks(root, project)
        + check_node_locks(root, project)
        + check_go_lock(root, project)
        + check_rust_lock(root, project)
    )
    return tuple(sorted(findings, key=Finding.sort_key))


def _project(root: Path | str, project: str) -> tuple[Path, Callable[[str], str]]:
    prefix = PurePosixPath(repo_path(project))
    return Path(root) / prefix, lambda name: (prefix / name).as_posix()


def _read(path: Path) -> str:
    """Read a bounded UTF-8 file; any failure is reported as ``ValueError``."""
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"file exceeds {MAX_FILE_BYTES} bytes")
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read file: {exc.__class__.__name__}") from None


def _finish(
    findings: list[Finding], ok_message: str, evidence: tuple[str, ...]
) -> tuple[Finding, ...]:
    if not findings:
        findings = [Finding(LOCK_OK, PASS, ok_message, evidence)]
    return tuple(sorted(findings, key=Finding.sort_key))


# --- Python -----------------------------------------------------------------


def normalize_name(name: str) -> str:
    """Normalize a distribution name per PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def check_python_locks(root: Path | str, project: str = ".") -> tuple[Finding, ...]:
    base, rel = _project(root, project)
    locks = sorted(path.name for path in base.glob("requirements*.lock") if path.is_file())
    has_pyproject = (base / "pyproject.toml").is_file()
    if not locks and not has_pyproject:
        return ()
    if not locks:
        message = "no requirements*.lock found for Python project"
        return (Finding(LOCK_MISSING, WARN, message, (rel("pyproject.toml"),)),)

    findings: list[Finding] = []
    pins: dict[str, list[tuple[str, int, str]]] = {}
    lock_rels = tuple(rel(name) for name in locks)
    for name, lock_rel in zip(locks, lock_rels):
        try:
            text = _read(base / name)
        except ValueError as exc:
            findings.append(Finding(LOCK_INCONSISTENT, FAIL, f"{lock_rel}: {exc}", (lock_rel,)))
            continue
        for lineno, line in _logical_lines(text):
            entry = _parse_lock_line(line)
            if isinstance(entry, str):
                message = f"{lock_rel}:{lineno}: {entry} is not an exact '==' pin"
                findings.append(Finding(LOCK_UNPINNED, FAIL, message, (lock_rel,)))
            elif entry is not None:
                pins.setdefault(entry[0], []).append((lock_rel, lineno, entry[1]))
    findings += _duplicate_pins(pins)
    evidence = lock_rels
    if has_pyproject:
        evidence = (rel("pyproject.toml"), *lock_rels)
        findings += _compare_pyproject(base / "pyproject.toml", evidence, pins)
    return _finish(findings, "requirements*.lock entries are exact pins", evidence)


def _logical_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(first line number, line)`` with comments and continuations resolved."""
    start, parts = 0, []
    for lineno, raw in enumerate([*text.splitlines(), ""], 1):
        if not parts:
            start = lineno
        line = _COMMENT_RE.sub("", raw)
        if line.endswith("\\"):
            parts.append(line[:-1].strip())
            continue
        parts.append(line.strip())
        joined = " ".join(part for part in parts if part)
        parts = []
        if joined:
            yield start, joined


def _parse_lock_line(line: str) -> tuple[str, str] | str | None:
    """Return a normalized ``(name, version)`` pin, a problem description,
    or ``None`` for a global pip option such as ``--index-url``."""
    if line.startswith(("-r", "--requirement", "-c", "--constraint")):
        return f"unresolved -r/-c reference '{line}'"
    if line.startswith(("-e", "--editable")):
        return f"editable install '{line}'"
    if line.startswith("-"):
        return None
    requirement = re.split(r"\s+-", line, maxsplit=1)[0]
    target = requirement.split(";", 1)[0].strip()
    if "://" in target or "@" in target or _VCS_RE.match(target):
        return f"direct URL or VCS reference '{requirement}'"
    if (
        target.startswith((".", "/", "~"))
        or "/" in target
        or "\\" in target
        or target.endswith(_ARCHIVE_SUFFIXES)
    ):
        return f"local path '{requirement}'"
    match = _REQUIREMENT_RE.fullmatch(target)
    if match is None:
        return f"unrecognized requirement '{requirement}'"
    pin = _EXACT_PIN_RE.fullmatch(match["spec"])
    if pin is not None:
        return normalize_name(match["name"]), pin["version"]
    if not match["spec"]:
        return f"unversioned requirement '{requirement}'"
    if "*" in match["spec"]:
        return f"wildcard version '{requirement}'"
    return f"open range '{requirement}'"


def _duplicate_pins(pins: dict[str, list[tuple[str, int, str]]]) -> list[Finding]:
    findings = []
    for name, entries in sorted(pins.items()):
        evidence = tuple(path for path, _, _ in entries)
        locations = ", ".join(f"{path}:{lineno}" for path, lineno, _ in entries)
        versions = sorted({version for _, _, version in entries})
        if len(versions) > 1:
            message = f"'{name}' is pinned to conflicting versions {', '.join(versions)} ({locations})"
            findings.append(Finding(LOCK_CONFLICT, FAIL, message, evidence))
        elif len(evidence) != len(set(evidence)):
            message = f"'{name}' is pinned more than once in one lock file ({locations})"
            findings.append(Finding(LOCK_DUPLICATE, WARN, message, evidence))
    return findings


def _compare_pyproject(
    path: Path, evidence: tuple[str, ...], pins: dict[str, list[tuple[str, int, str]]]
) -> list[Finding]:
    pyproject_rel = evidence[0]
    try:
        project = tomllib.loads(_read(path)).get("project", {})
        dependencies = project.get("dependencies", []) if isinstance(project, dict) else None
        if not isinstance(dependencies, list) or not all(
            isinstance(dependency, str) for dependency in dependencies
        ):
            raise ValueError("[project].dependencies must be a list of strings")
    except ValueError as exc:
        return [Finding(MANIFEST_INVALID, WARN, f"{pyproject_rel}: {exc}", (pyproject_rel,))]

    findings = []
    for dependency in dependencies:
        match = _REQUIREMENT_RE.match(dependency.strip())
        if match is None:
            message = f"{pyproject_rel}: unrecognized dependency '{dependency}'"
            findings.append(Finding(MANIFEST_INVALID, WARN, message, (pyproject_rel,)))
            continue
        name = normalize_name(match["name"])
        specifier = match["spec"].split(";", 1)[0].strip().strip("()").strip()
        locked = sorted({version for _, _, version in pins.get(name, [])})
        if not locked:
            message = f"direct dependency '{name}' is not pinned in any requirements*.lock"
            findings.append(Finding(LOCK_INCONSISTENT, FAIL, message, evidence))
        elif not specifier.startswith("@"):
            for version in locked:
                satisfied = _satisfies(version, specifier)
                if satisfied is None:
                    message = (
                        f"cannot statically verify locked '{name}=={version}' "
                        f"against '{specifier}'"
                    )
                    findings.append(Finding(LOCK_INCONSISTENT, WARN, message, evidence))
                elif not satisfied:
                    message = (
                        f"locked '{name}=={version}' conflicts with direct dependency "
                        f"'{dependency}'"
                    )
                    findings.append(Finding(LOCK_INCONSISTENT, FAIL, message, evidence))
    return findings


def _version_key(text: str) -> tuple | None:
    match = _VERSION_RE.fullmatch(text.strip())
    if match is None:
        return None
    release = tuple(int(part) for part in match["release"].split("."))
    while len(release) > 1 and release[-1] == 0:
        release = release[:-1]
    if match["pre"]:
        pre: tuple[int, ...] = (0, _PRE_PHASES[match["pre"].lower()], int(match["pre_n"]))
    elif match["dev"] and not match["post"]:
        pre = (-1,)
    else:
        pre = (1,)
    post = int(match["post"]) if match["post"] else -1
    dev = (0, int(match["dev"])) if match["dev"] else (1,)
    return release, pre, post, dev


def _satisfies(version: str, specifier: str) -> bool | None:
    """Evaluate a PEP 440 specifier set; ``None`` if it cannot be checked statically."""
    key = _version_key(version)
    if key is None:
        return None
    for clause in filter(None, (part.strip() for part in specifier.split(","))):
        match = _CLAUSE_RE.fullmatch(clause)
        if match is None:
            return None
        op, target = match["op"], match["target"]
        if op == "===":
            satisfied = version == target
        elif op in ("==", "!=") and target.endswith(".*"):
            prefix = target[:-2]
            matched = version == prefix or version.startswith(prefix + ".")
            satisfied = matched == (op == "==")
        elif op == "~=":
            parts = target.split(".")
            if len(parts) < 2 or not all(part.isdigit() for part in parts):
                return None
            satisfied = bool(
                _satisfies(version, f">={target}")
                and _satisfies(version, f"=={'.'.join(parts[:-1])}.*")
            )
        else:
            target_key = _version_key(target)
            if target_key is None:
                return None
            satisfied = _COMPARATORS[op](key, target_key)
        if not satisfied:
            return False
    return True


# --- Node -------------------------------------------------------------------


def check_node_locks(root: Path | str, project: str = ".") -> tuple[Finding, ...]:
    base, rel = _project(root, project)
    if not (base / "package.json").is_file():
        return ()
    manifest_rel = rel("package.json")
    locks = [name for name in ("package-lock.json", "pnpm-lock.yaml") if (base / name).is_file()]
    if not locks:
        message = "no package-lock.json or pnpm-lock.yaml found for Node project"
        return (Finding(LOCK_MISSING, WARN, message, (manifest_rel,)),)
    try:
        declared = _load_package_json(base / "package.json")
    except ValueError as exc:
        return (Finding(MANIFEST_INVALID, WARN, f"{manifest_rel}: {exc}", (manifest_rel,)),)

    findings: list[Finding] = []
    if "package-lock.json" in locks:
        evidence = (manifest_rel, rel("package-lock.json"))
        findings += _check_package_lock(base / "package-lock.json", evidence, declared)
    if "pnpm-lock.yaml" in locks:
        evidence = (manifest_rel, rel("pnpm-lock.yaml"))
        findings += _check_pnpm_lock(base / "pnpm-lock.yaml", evidence, declared)
    evidence = (manifest_rel, *(rel(name) for name in locks))
    return _finish(findings, "Node lock root matches package.json", evidence)


def _string_map(value: object, label: str) -> dict[str, str]:
    if not isinstance(value, dict) or not all(isinstance(spec, str) for spec in value.values()):
        raise ValueError(f"{label} must map package names to specifier strings")
    return value


def _load_package_json(path: Path) -> dict[str, dict[str, str]]:
    data = json.loads(_read(path))
    if not isinstance(data, dict):
        raise ValueError("top level must be a JSON object")
    return {section: _string_map(data.get(section, {}), section) for section in NODE_SECTIONS}


def _compare_node(
    declared: dict[str, dict[str, str]],
    locked: dict[str, dict[str, str]],
    evidence: tuple[str, str],
) -> list[Finding]:
    """Compare package.json specifiers with the specifiers recorded in the lock root."""
    findings = []
    for section in NODE_SECTIONS:
        want, have = declared[section], locked[section]
        for name in sorted(want.keys() | have.keys()):
            if name not in have:
                problem = f"declared as '{want[name]}' but missing from the lock root"
            elif name not in want:
                problem = f"locked as '{have[name]}' but not declared in package.json"
            elif want[name] != have[name]:
                problem = f"declared as '{want[name]}' but locked as '{have[name]}'"
            else:
                continue
            message = f"{evidence[1]}: {section} '{name}' {problem}"
            findings.append(Finding(LOCK_INCONSISTENT, FAIL, message, evidence))
    return findings


def _check_package_lock(
    path: Path, evidence: tuple[str, str], declared: dict[str, dict[str, str]]
) -> list[Finding]:
    lock_rel = evidence[1]
    try:
        data = json.loads(_read(path))
        if not isinstance(data, dict):
            raise ValueError("top level must be a JSON object")
        packages = data.get("packages")
        if isinstance(packages, dict) and "" in packages:
            root = packages[""]
            if not isinstance(root, dict):
                raise ValueError('packages[""] must be an object')
            locked = {
                section: _string_map(root.get(section, {}), f'packages[""].{section}')
                for section in NODE_SECTIONS
            }
            return _compare_node(declared, locked, evidence)
        dependencies = data.get("dependencies")
        if not isinstance(dependencies, dict):
            raise ValueError('no supported root package entry (packages[""] or dependencies)')
    except ValueError as exc:
        message = f"{lock_rel}: malformed lock: {exc}"
        return [Finding(LOCK_INCONSISTENT, FAIL, message, evidence)]
    return _compare_npm_v1(declared, dependencies, evidence)


def _compare_npm_v1(
    declared: dict[str, dict[str, str]], dependencies: dict, evidence: tuple[str, str]
) -> list[Finding]:
    """lockfileVersion 1 records resolved versions only, so ranges are checked by
    name and exact specifiers by version."""
    findings = []
    for section in NODE_SECTIONS:
        for name, spec in sorted(declared[section].items()):
            entry = dependencies.get(name)
            if entry is None:
                problem = f"declared as '{spec}' but missing from the lock dependencies"
            elif not isinstance(entry, dict) or not isinstance(entry.get("version"), str):
                problem = "has a malformed lock entry without a version"
            elif _EXACT_NPM_VERSION_RE.fullmatch(spec) and spec.lstrip("=v") != entry["version"]:
                problem = f"declared as '{spec}' but locked as '{entry['version']}'"
            else:
                continue
            message = f"{evidence[1]}: {section} '{name}' {problem}"
            findings.append(Finding(LOCK_INCONSISTENT, FAIL, message, evidence))
    return findings


def _check_pnpm_lock(
    path: Path, evidence: tuple[str, str], declared: dict[str, dict[str, str]]
) -> list[Finding]:
    lock_rel = evidence[1]

    def unsupported(reason: str) -> list[Finding]:
        message = f"{lock_rel}: unsupported or ambiguous pnpm lock shape: {reason}"
        return [Finding(LOCK_UNSUPPORTED, WARN, message, evidence)]

    try:
        top = _parse_pnpm_lock(_read(path))
    except ValueError as exc:
        return unsupported(str(exc))
    version = top.get("lockfileVersion")
    if not isinstance(version, str):
        return unsupported("missing lockfileVersion")
    major = version.split(".")[0]
    if not major.isdigit() or int(major) < 6:
        return unsupported(f"lockfileVersion '{version}' is not supported (need 6.0 or later)")
    importers = top.get("importers") or {}
    if not isinstance(importers, dict):
        return unsupported("importers must be a mapping")
    root = importers.get(".")
    if root is None:
        if not any(declared.values()):
            return []
        if any(key in top for key in (*NODE_SECTIONS, "specifiers")):
            return unsupported("root dependencies outside of importers")
        message = f"{lock_rel}: no root '.' importer although package.json declares dependencies"
        return [Finding(LOCK_INCONSISTENT, FAIL, message, evidence)]
    if not isinstance(root, dict):
        return unsupported("importers '.' must be a mapping")

    locked: dict[str, dict[str, str]] = {}
    for section in NODE_SECTIONS:
        entries = root.get(section, {})
        if not isinstance(entries, dict):
            return unsupported(f"importers '.' {section} must be a mapping")
        locked[section] = {}
        for name, entry in entries.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("specifier"), str):
                return unsupported(f"importers '.' {section} '{name}' has no specifier")
            locked[section][name] = entry["specifier"]
    return _compare_node(declared, locked, evidence)


class _UnsupportedYaml(ValueError):
    pass


def _parse_pnpm_lock(text: str) -> dict[str, object]:
    """Parse top-level keys and the ``importers`` block of a pnpm lock.

    This is a narrow parser for block mappings of plain or simply quoted
    scalars, the only shapes pnpm writes there. Content of other top-level
    sections is skipped; anything else raises ``_UnsupportedYaml``.
    """
    top: dict[str, object] = {}
    importer_lines: list[tuple[int, int, str]] = []
    section = None
    for lineno, raw in enumerate(text.splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if raw.startswith(("---", "...", "%")):
            raise _UnsupportedYaml(f"line {lineno}: YAML document markers or directives")
        body = raw.lstrip(" ")
        if body.startswith("\t"):
            raise _UnsupportedYaml(f"line {lineno}: tab indentation")
        indent = len(raw) - len(body)
        if indent == 0:
            section, value = _split_mapping(body, lineno)
            if section in top:
                raise _UnsupportedYaml(f"line {lineno}: duplicate key '{section}'")
            top[section] = value
        elif section is None:
            raise _UnsupportedYaml(f"line {lineno}: unexpected indentation")
        elif section == "importers":
            importer_lines.append((lineno, indent, body.rstrip()))
    if importer_lines:
        if top["importers"] is not None:
            raise _UnsupportedYaml("importers has both an inline value and a block")
        importers, end = _parse_block(importer_lines, 0, importer_lines[0][1])
        if end != len(importer_lines):
            raise _UnsupportedYaml(f"line {importer_lines[end][0]}: inconsistent indentation")
        top["importers"] = importers
    return top


def _parse_block(
    lines: list[tuple[int, int, str]], pos: int, indent: int
) -> tuple[dict[str, object], int]:
    mapping: dict[str, object] = {}
    while pos < len(lines):
        lineno, line_indent, body = lines[pos]
        if line_indent < indent:
            break
        if line_indent > indent:
            raise _UnsupportedYaml(f"line {lineno}: unexpected indentation")
        key, value = _split_mapping(body, lineno)
        if key in mapping:
            raise _UnsupportedYaml(f"line {lineno}: duplicate key '{key}'")
        pos += 1
        if pos < len(lines) and lines[pos][1] > indent:
            if value is not None:
                raise _UnsupportedYaml(f"line {lineno}: key '{key}' has a value and a block")
            value, pos = _parse_block(lines, pos, lines[pos][1])
        mapping[key] = value
    return mapping, pos


def _split_mapping(body: str, lineno: int) -> tuple[str, object]:
    if body[0] in "'\"":
        key, rest = _quoted(body, lineno)
        if not rest.startswith(":"):
            raise _UnsupportedYaml(f"line {lineno}: expected ':' after quoted key")
        rest = rest[1:]
    else:
        if ": " in body:
            key, rest = body.split(": ", 1)
        elif body.endswith(":"):
            key, rest = body[:-1], ""
        else:
            raise _UnsupportedYaml(f"line {lineno}: expected a 'key: value' mapping entry")
        if not key or key[0] in "-?{}[],&*!|>%@`#":
            raise _UnsupportedYaml(f"line {lineno}: unsupported key syntax")
    return key, _scalar(rest, lineno)


def _scalar(text: str, lineno: int) -> object:
    """Return ``None`` for an empty value, ``{}`` for an empty flow mapping, or a string."""
    text = text.strip()
    if text[:1] in ("'", '"'):
        value, rest = _quoted(text, lineno)
        if rest.strip() and not rest.strip().startswith("#"):
            raise _UnsupportedYaml(f"line {lineno}: trailing content after quoted scalar")
        return value
    text = _COMMENT_RE.sub("", text).strip()
    if not text:
        return None
    if text == "{}":
        return {}
    if text[0] in "{}[],&*!|>%@`" or text.startswith(("- ", "? ")) or text == "-":
        raise _UnsupportedYaml(f"line {lineno}: unsupported YAML value '{text}'")
    return text


def _quoted(text: str, lineno: int) -> tuple[str, str]:
    """Split a leading single- or escape-free double-quoted scalar from ``text``."""
    if text[0] == "'":
        match = re.match(r"'((?:[^']|'')*)'", text)
        value = match[1].replace("''", "'") if match else ""
    else:
        match = re.match(r'"([^"\\]*)"', text)
        value = match[1] if match else ""
    if match is None:
        raise _UnsupportedYaml(f"line {lineno}: unsupported quoted scalar")
    return value, text[match.end():]


# --- Go ---------------------------------------------------------------------


def check_go_lock(root: Path | str, project: str = ".") -> tuple[Finding, ...]:
    base, rel = _project(root, project)
    if not (base / "go.mod").is_file():
        return ()
    manifest_rel, sum_rel = rel("go.mod"), rel("go.sum")
    try:
        requires = _go_requires(_read(base / "go.mod"))
    except ValueError as exc:
        return (Finding(MANIFEST_INVALID, WARN, f"{manifest_rel}: {exc}", (manifest_rel,)),)
    if not (base / "go.sum").is_file():
        if not requires:
            return (Finding(LOCK_OK, PASS, "go.mod declares no requirements", (manifest_rel,)),)
        message = f"no go.sum found although go.mod requires {len(requires)} module(s)"
        return (Finding(LOCK_MISSING, FAIL, message, (manifest_rel,)),)

    evidence = (manifest_rel, sum_rel)
    try:
        text = _read(base / "go.sum")
    except ValueError as exc:
        return (Finding(LOCK_INCONSISTENT, FAIL, f"{sum_rel}: {exc}", evidence),)
    findings = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if line.strip() and not _GO_SUM_LINE_RE.fullmatch(line.strip()):
            message = f"{sum_rel}:{lineno}: malformed go.sum line '{line.strip()}'"
            findings.append(Finding(LOCK_INCONSISTENT, FAIL, message, evidence))
    return _finish(findings, "go.sum is present and well-formed", evidence)


def _go_requires(text: str) -> list[str]:
    """Return the module paths of the ``require`` directives in a go.mod file."""
    requires: list[str] = []
    in_block = False
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("//", 1)[0].strip()
        if in_block and line == ")":
            in_block = False
            continue
        if in_block:
            entry = line
        else:
            match = _GO_REQUIRE_RE.fullmatch(line)
            if match is None:
                continue
            entry = match["rest"]
            if entry == "(":
                in_block = True
                continue
        if not entry or entry == "()":
            continue
        fields = entry.split()
        if len(fields) != 2:
            raise ValueError(f"line {lineno}: malformed require entry '{entry}'")
        requires.append(fields[0])
    if in_block:
        raise ValueError("unterminated require block")
    return requires


# --- Rust -------------------------------------------------------------------


def check_rust_lock(root: Path | str, project: str = ".") -> tuple[Finding, ...]:
    base, rel = _project(root, project)
    if not (base / "Cargo.toml").is_file():
        return ()
    manifest_rel, lock_rel = rel("Cargo.toml"), rel("Cargo.lock")
    if not (base / "Cargo.lock").is_file():
        message = "no Cargo.lock found for Rust project"
        return (Finding(LOCK_MISSING, FAIL, message, (manifest_rel,)),)
    evidence = (manifest_rel, lock_rel)
    try:
        tomllib.loads(_read(base / "Cargo.lock"))
    except ValueError as exc:
        message = f"{lock_rel}: malformed lock: {exc}"
        return (Finding(LOCK_INCONSISTENT, FAIL, message, evidence),)
    return (Finding(LOCK_OK, PASS, "Cargo.lock is present and valid TOML", evidence),)
