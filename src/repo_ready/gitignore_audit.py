"""Check that a repository's root ``.gitignore`` covers essential patterns.

Ecosystems are detected from marker files at the repository root only:

- ``python``: ``pyproject.toml``, ``setup.py``, ``setup.cfg``, ``requirements.txt``, ``Pipfile``
- ``node``: ``package.json``
- ``go``: ``go.mod``
- ``rust``: ``Cargo.toml``

Every repository must ignore ``.env``, ``.DS_Store`` and ``*.pem``; Python adds
``__pycache__/`` and ``dist/``, Node adds ``node_modules/`` and ``dist/``.

A ``.gitignore`` line covers a required pattern when it is equal after
dropping a leading ``/`` or ``**/``; a directory pattern such as ``dist/`` is
also covered by ``dist``, but a file pattern such as ``.env`` is not covered by
the directory-only ``.env/``. The last matching line wins, so a later ``!``
negation cancels the coverage.
Only the Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

__all__ = ["BASELINE_PATTERNS", "ECOSYSTEMS", "ECOSYSTEM_PATTERNS", "audit_gitignore"]

GITIGNORE = ".gitignore"

ECOSYSTEMS: tuple[str, ...] = ("python", "node", "go", "rust")

_MARKERS: dict[str, tuple[str, ...]] = {
    "python": ("pyproject.toml", "setup.py", "setup.cfg", "requirements.txt", "Pipfile"),
    "node": ("package.json",),
    "go": ("go.mod",),
    "rust": ("Cargo.toml",),
}

BASELINE_PATTERNS: tuple[str, ...] = (".env", ".DS_Store", "*.pem")

ECOSYSTEM_PATTERNS: dict[str, tuple[str, ...]] = {
    "python": ("__pycache__/", "dist/"),
    "node": ("node_modules/", "dist/"),
    "go": (),
    "rust": (),
}

# Canonical order used for ``required``, ``missing`` and the remediation snippet.
_PATTERN_ORDER: tuple[str, ...] = (".env", "__pycache__/", "node_modules/", ".DS_Store", "dist/", "*.pem")

REMEDIATION_HEADER = "# Added by repo-ready gitignore audit"


def _detect_ecosystems(root: Path) -> list[str]:
    return [name for name in ECOSYSTEMS if any((root / marker).is_file() for marker in _MARKERS[name])]


def _rules(text: str) -> list[str]:
    """Return the non-blank, non-comment lines of a ``.gitignore`` in order."""
    stripped = (raw.strip() for raw in text.splitlines())
    return [line for line in stripped if line and not line.startswith("#")]


def _matches(rule: str, pattern: str) -> bool:
    """Whether ``rule`` (without ``!``) targets the same paths as ``pattern``.

    A directory-only rule (trailing ``/``) never covers a file pattern.
    """
    if rule.startswith("**/"):
        rule = rule[3:]
    elif rule.startswith("/"):
        rule = rule[1:]
    return rule == pattern or (pattern.endswith("/") and rule == pattern[:-1])


def _is_covered(rules: list[str], pattern: str) -> bool:
    """Apply rules in order: the last matching rule decides, ``!`` un-ignores."""
    covered = False
    for rule in rules:
        negated = rule.startswith("!")
        if _matches(rule[1:] if negated else rule, pattern):
            covered = not negated
    return covered


def audit_gitignore(root: str | Path, *, ecosystems: Iterable[str] | None = None) -> dict:
    """Audit ``root/.gitignore`` for the essential patterns of its ecosystems.

    ``ecosystems`` overrides detection; unknown names raise ``ValueError``.
    Returns a dict with sorted-by-canonical-order lists:

    - ``ecosystems``: detected (or given) ecosystem names
    - ``gitignore_present``: whether ``.gitignore`` exists at the root
    - ``required`` / ``present`` / ``missing``: required patterns and their status
    - ``ok``: true when nothing is missing
    - ``remediation``: text to append to ``.gitignore`` (empty when ``ok``)
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    if ecosystems is None:
        selected = _detect_ecosystems(root)
    else:
        requested = set(ecosystems)
        unknown = sorted(requested - set(ECOSYSTEMS))
        if unknown:
            raise ValueError(f"unknown ecosystems: {', '.join(unknown)}")
        selected = [name for name in ECOSYSTEMS if name in requested]

    wanted = set(BASELINE_PATTERNS)
    for name in selected:
        wanted.update(ECOSYSTEM_PATTERNS[name])
    required = [pattern for pattern in _PATTERN_ORDER if pattern in wanted]

    path = root / GITIGNORE
    present_file = path.is_file()
    text = path.read_text(encoding="utf-8", errors="replace") if present_file else ""
    rules = _rules(text)

    present = [pattern for pattern in required if _is_covered(rules, pattern)]
    missing = [pattern for pattern in required if not _is_covered(rules, pattern)]
    remediation = "\n".join([REMEDIATION_HEADER, *missing]) + "\n" if missing else ""

    return {
        "ecosystems": selected,
        "gitignore_present": present_file,
        "required": required,
        "present": present,
        "missing": missing,
        "ok": not missing,
        "remediation": remediation,
    }
