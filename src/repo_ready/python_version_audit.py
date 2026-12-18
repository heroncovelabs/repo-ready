"""Flag drift between ``requires-python`` and the Python versions a repo pins.

Pure standard library.  :func:`audit_python_versions` reads, under ``root``:

- ``project.requires-python`` from ``pyproject.toml``;
- every non-blank, non-comment line of ``.python-version`` (pyenv allows
  several);
- every ``python-version:`` entry in ``.github/workflows/*.yml``/``*.yaml``,
  whether a scalar, a flow list (``["3.11", "3.12"]``) or a block list.
  Workflows are scanned as plain text, so no YAML dependency is needed.

Each pinned version is checked against the ``requires-python`` specifier set
(``==``, ``!=``, ``<``, ``<=``, ``>``, ``>=``, ``~=`` and ``==X.Y.*``).  Only
the release part is compared and missing components count as zero, so ``3.11``
is treated as ``3.11.0``.  Prefixes such as ``pypy``/``cpython-`` and suffixes
such as ``-dev``, ``rc1`` or ``t`` are ignored.  A version that does not
satisfy the specifier is reported as drift; values that cannot be checked
(``3.x``, ``system``, malformed specifiers, ...) become warnings.  GitHub
expressions (``${{ ... }}``) are skipped silently.  Unquoted YAML values such
as ``3.10`` also produce a warning, since YAML reads them as the float ``3.1``.

The result is a JSON-serializable dict with deterministic ordering.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

__all__ = ["audit_python_versions", "satisfies"]

PYPROJECT = "pyproject.toml"
PYTHON_VERSION_FILE = ".python-version"
WORKFLOWS_DIR = ".github/workflows"

_SPECIFIER_RE = re.compile(r"^(~=|==|!=|<=|>=|<|>)\s*(\d+(?:\.\d+)*)(\.\*)?$")
_VERSION_RE = re.compile(r"^(?:pypy-?|cpython-?)?(\d+(?:\.\d+)*)(.*)$", re.IGNORECASE)
_KEY_RE = re.compile(r"^(?:-\s+)?python-version\s*:(.*)$")
_FLOAT_LIKE_RE = re.compile(r"^\d+\.\d*0$")

Release = tuple[int, ...]
Clause = tuple[str, Release, bool]


def _pad(a: Release, b: Release) -> tuple[Release, Release]:
    width = max(len(a), len(b))
    return a + (0,) * (width - len(a)), b + (0,) * (width - len(b))


def _parse_specifier(text: str) -> list[Clause] | None:
    """Return ``(operator, release, wildcard)`` clauses, or ``None`` if invalid."""
    clauses: list[Clause] = []
    for part in text.split(","):
        match = _SPECIFIER_RE.match(part.strip())
        if not match:
            return None
        op, release, wildcard = match.group(1), match.group(2), bool(match.group(3))
        if wildcard and op not in ("==", "!="):
            return None
        if op == "~=" and "." not in release:
            return None
        clauses.append((op, tuple(int(n) for n in release.split(".")), wildcard))
    return clauses


def _clause_holds(version: Release, op: str, target: Release, wildcard: bool) -> bool:
    if op == "~=":
        return _clause_holds(version, ">=", target, False) and _clause_holds(
            version, "==", target[:-1], True
        )
    if wildcard:
        matches = _pad(version, target)[0][: len(target)] == target
        return matches if op == "==" else not matches
    left, right = _pad(version, target)
    return {
        "==": left == right,
        "!=": left != right,
        "<": left < right,
        "<=": left <= right,
        ">": left > right,
        ">=": left >= right,
    }[op]


def _parse_version(text: str) -> Release | None:
    """Return the release tuple of a pinned version, or ``None`` if unresolvable."""
    match = _VERSION_RE.match(text.strip())
    if not match or match.group(2).startswith("."):
        return None
    return tuple(int(n) for n in match.group(1).split("."))


def satisfies(version: str, specifier: str) -> bool | None:
    """Return whether ``version`` meets ``specifier``; ``None`` if either is unusable."""
    clauses = _parse_specifier(specifier)
    release = _parse_version(version)
    if clauses is None or release is None:
        return None
    return all(_clause_holds(release, *clause) for clause in clauses)


def _read_requires_python(root: Path, warnings: list[str]) -> str | None:
    path = root / PYPROJECT
    if not path.is_file():
        warnings.append(f"{PYPROJECT} not found")
        return None
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        warnings.append(f"{PYPROJECT} could not be parsed")
        return None
    project = data.get("project")
    value = project.get("requires-python") if isinstance(project, dict) else None
    if not isinstance(value, str) or not value.strip():
        warnings.append(f"{PYPROJECT} does not declare project.requires-python")
        return None
    return value.strip()


def _read_python_version_file(root: Path) -> list[tuple[int, str]]:
    path = root / PYTHON_VERSION_FILE
    if not path.is_file():
        return []
    pins: list[tuple[int, str]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        text = raw.split("#", 1)[0].strip()
        if text:
            pins.append((lineno, text))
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


def _scalar(text: str) -> tuple[str, bool]:
    """Return ``(value, was_quoted)`` for a YAML scalar."""
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1].strip(), True
    return text, False


def _workflow_versions(content: str) -> list[tuple[int, str, bool]]:
    """Return ``(lineno, value, was_quoted)`` for every ``python-version`` entry."""
    lines = [_strip_comment(raw).rstrip() for raw in content.splitlines()]
    found: list[tuple[int, str, bool]] = []
    for index, line in enumerate(lines):
        match = _KEY_RE.match(line.strip())
        if not match:
            continue
        value = match.group(1).strip()
        if value.startswith("[") and value.endswith("]"):
            items = [item for item in value[1:-1].split(",") if item.strip()]
            found.extend((index + 1, *_scalar(item)) for item in items)
        elif value:
            found.append((index + 1, *_scalar(value)))
        else:
            key_indent = len(line) - len(line.lstrip(" "))
            for offset, item in enumerate(lines[index + 1 :], start=index + 2):
                stripped = item.strip()
                if not stripped:
                    continue
                indent = len(item) - len(item.lstrip(" "))
                if indent < key_indent or not stripped.startswith("-"):
                    break
                found.append((offset, *_scalar(stripped[1:])))
    return found


def _check(
    source: str,
    version: str,
    specifier: str | None,
    drift: list[dict[str, str]],
    warnings: list[str],
) -> None:
    if specifier is None:
        return
    result = satisfies(version, specifier)
    if result is None:
        warnings.append(f"{source}: cannot resolve Python version {version!r}")
    elif not result:
        drift.append(
            {
                "source": source,
                "version": version,
                "message": f"{version} does not satisfy requires-python {specifier!r}",
            }
        )


def audit_python_versions(root: str | Path) -> dict[str, object]:
    """Compare ``requires-python`` against ``.python-version`` and CI pins under ``root``.

    Returns a dict with keys ``requires_python`` (str or ``None``),
    ``python_version_file`` and ``workflow_versions`` (lists of
    ``{"source", "version"}`` with ``source`` as ``path:line``), ``drift``
    (``{"source", "version", "message"}`` per mismatch), ``warnings`` and
    ``ok`` (true when no drift was found).
    """
    root = Path(root)
    warnings: list[str] = []
    drift: list[dict[str, str]] = []

    requires_python = _read_requires_python(root, warnings)
    requires_python_usable = requires_python
    if requires_python is not None and _parse_specifier(requires_python) is None:
        warnings.append(f"{PYPROJECT}: cannot parse requires-python {requires_python!r}")
        requires_python_usable = None

    file_pins = [
        {"source": f"{PYTHON_VERSION_FILE}:{lineno}", "version": version}
        for lineno, version in _read_python_version_file(root)
    ]
    for pin in file_pins:
        _check(pin["source"], pin["version"], requires_python_usable, drift, warnings)

    workflow_pins: list[dict[str, str]] = []
    workflows = root / WORKFLOWS_DIR
    for path in sorted([*workflows.glob("*.yml"), *workflows.glob("*.yaml")]):
        rel = path.relative_to(root).as_posix()
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            warnings.append(f"{rel}: could not be read")
            continue
        for lineno, version, quoted in _workflow_versions(content):
            source = f"{rel}:{lineno}"
            if "${{" in version:
                continue
            if not quoted and _FLOAT_LIKE_RE.match(version):
                warnings.append(
                    f"{source}: unquoted {version} is read by YAML as a float; quote it"
                )
            workflow_pins.append({"source": source, "version": version})
            _check(source, version, requires_python_usable, drift, warnings)

    return {
        "requires_python": requires_python,
        "python_version_file": file_pins,
        "workflow_versions": workflow_pins,
        "drift": drift,
        "warnings": warnings,
        "ok": not drift,
    }
