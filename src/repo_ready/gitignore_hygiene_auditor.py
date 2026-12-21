"""Audit ``.gitignore`` text for cache, secret and build-artifact exclusion rules.

Pure standard library and fully deterministic: :func:`audit_gitignore_hygiene`
reads ``.gitignore`` *text* (no filesystem access) and evaluates it with a
small gitignore matcher -- comments, ``!`` negation, ``\\`` escapes,
directory-only rules (trailing ``/``), anchored rules (a ``/`` anywhere but at
the end), ``*``, ``?``, ``[...]`` classes and ``**`` -- where the last matching
rule wins and a file inside an ignored directory stays ignored.

Each check in :data:`CHECKS` names a representative path and whether it should
be ignored.  A check passes when the rules treat that path as expected, so
``*.py[cod]``, ``*.pyc`` and ``**/*.pyc`` all satisfy the compiled-file check.
Checks belong to one of three categories:

``cache``
    Python (``__pycache__/``, ``*.py[cod]``, ``.pytest_cache/``,
    ``.mypy_cache/``) and Node (``node_modules/``, ``.npm/``, ``.eslintcache``)
    caches.
``secret``
    ``.env`` at the root and in subdirectories plus ``.env.*`` variants, while
    the ``.env.example`` template must stay committable.
``build``
    ``dist/`` and ``build/`` for both ecosystems, ``*.egg-info/`` for Python
    and ``coverage/`` for Node.

Severity depends on the repository's visibility: a missing secret rule is an
``error`` in both a public repo and a private repo; a missing cache or build
rule is a ``warning`` in a public repo and ``info`` in a private repo; an
ignored ``.env.example`` template is always a ``warning``.  The Graded score is
100 minus :data:`SEVERITY_PENALTIES` per finding, never below 0, with a letter
grade ``A`` at 90, ``B`` at 80, ``C`` at 70, ``D`` at 60 and ``F`` below.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "CATEGORIES",
    "CHECKS",
    "ECOSYSTEMS",
    "REMEDIATION_HEADER",
    "SEVERITY_PENALTIES",
    "VISIBILITIES",
    "GitignoreFinding",
    "GitignoreHygieneReport",
    "HygieneCheck",
    "audit_gitignore_hygiene",
    "is_ignored",
    "letter_grade",
]

ECOSYSTEMS: tuple[str, ...] = ("python", "node")
VISIBILITIES: tuple[str, ...] = ("public repo", "private repo")
CATEGORIES: tuple[str, ...] = ("secret", "cache", "build")

#: Points taken off the Graded score of 100 for each finding, by severity.
SEVERITY_PENALTIES: dict[str, int] = {"error": 25, "warning": 10, "info": 5}

_CATEGORY_SEVERITY: dict[str, dict[str, str]] = {
    "public repo": {"secret": "error", "cache": "warning", "build": "warning"},
    "private repo": {"secret": "error", "cache": "info", "build": "info"},
}

REMEDIATION_HEADER = "# Added by repo-ready gitignore hygiene auditor"
SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class HygieneCheck:
    """One exclusion rule: ``path`` should (or should not) be ignored.

    ``ecosystems`` is empty for checks that apply to every repository.
    ``suggestion`` is the ``.gitignore`` line that fixes a failure.
    """

    id: str
    category: str
    ecosystems: tuple[str, ...]
    description: str
    path: str
    is_dir: bool
    suggestion: str
    expect_ignored: bool = True


CHECKS: tuple[HygieneCheck, ...] = (
    HygieneCheck("env-file", "secret", (), "root .env file", ".env", False, ".env"),
    HygieneCheck("env-nested", "secret", (), "nested .env file", "services/api/.env", False, "**/.env"),
    HygieneCheck("env-variant", "secret", (), ".env variant", ".env.local", False, ".env.*"),
    HygieneCheck(
        "env-template", "secret", (), ".env.example template", ".env.example", False, "!.env.example", False
    ),
    HygieneCheck("python-pycache", "cache", ("python",), "Python bytecode cache", "pkg/__pycache__", True, "__pycache__/"),
    HygieneCheck("python-compiled", "cache", ("python",), "compiled Python file", "pkg/module.pyc", False, "*.py[cod]"),
    HygieneCheck("python-pytest-cache", "cache", ("python",), "pytest cache", ".pytest_cache", True, ".pytest_cache/"),
    HygieneCheck("python-mypy-cache", "cache", ("python",), "mypy cache", ".mypy_cache", True, ".mypy_cache/"),
    HygieneCheck("node-modules", "cache", ("node",), "Node dependency directory", "node_modules", True, "node_modules/"),
    HygieneCheck("node-npm-cache", "cache", ("node",), "npm cache", ".npm", True, ".npm/"),
    HygieneCheck("node-eslint-cache", "cache", ("node",), "ESLint cache", ".eslintcache", False, ".eslintcache"),
    HygieneCheck("build-dist", "build", ("python", "node"), "distribution output", "dist", True, "dist/"),
    HygieneCheck("build-build", "build", ("python", "node"), "build output", "build", True, "build/"),
    HygieneCheck("python-egg-info", "build", ("python",), "egg-info metadata", "pkg.egg-info", True, "*.egg-info/"),
    HygieneCheck("node-coverage", "build", ("node",), "coverage report output", "coverage", True, "coverage/"),
)


@dataclass(frozen=True)
class GitignoreFinding:
    """One failed check."""

    check_id: str
    category: str
    severity: str
    message: str
    suggestion: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-serializable representation."""
        return {
            "check_id": self.check_id,
            "category": self.category,
            "severity": self.severity,
            "message": self.message,
            "suggestion": self.suggestion,
        }


@dataclass(frozen=True)
class GitignoreHygieneReport:
    """Outcome of :func:`audit_gitignore_hygiene`; findings follow :data:`CHECKS` order."""

    visibility: str
    ecosystems: tuple[str, ...]
    checks_run: tuple[str, ...]
    findings: tuple[GitignoreFinding, ...]

    @property
    def ok(self) -> bool:
        """``True`` when every check passed."""
        return not self.findings

    @property
    def score(self) -> int:
        """Graded score: 100 minus the severity penalties, never below 0."""
        return max(0, 100 - sum(SEVERITY_PENALTIES[f.severity] for f in self.findings))

    @property
    def grade(self) -> str:
        """Letter grade A-F for :attr:`score`."""
        return letter_grade(self.score)

    @property
    def remediation(self) -> str:
        """Lines to append to ``.gitignore`` (empty when :attr:`ok`)."""
        suggestions = list(dict.fromkeys(f.suggestion for f in self.findings))
        return "\n".join([REMEDIATION_HEADER, *suggestions]) + "\n" if suggestions else ""

    def summary(self) -> str:
        """Plain-text summary suitable for a pull request comment."""
        lines = [f"Graded .gitignore hygiene for a {self.visibility}: {self.grade} ({self.score}/100)"]
        if self.ok:
            lines.append("All cache, secret and build-artifact exclusion checks passed.")
        else:
            lines.extend(f"- [{f.severity}] {f.message}; suggested rule: {f.suggestion}" for f in self.findings)
        lines.append(f"-- {SIGNATURE}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "visibility": self.visibility,
            "ecosystems": list(self.ecosystems),
            "checks_run": list(self.checks_run),
            "ok": self.ok,
            "score": self.score,
            "grade": self.grade,
            "findings": [f.to_dict() for f in self.findings],
            "remediation": self.remediation,
        }


@dataclass(frozen=True)
class _Rule:
    regex: re.Pattern[str]
    negated: bool
    dir_only: bool


def _translate(pattern: str) -> str:
    """Translate a gitignore glob (without anchoring) into a regex body."""
    out: list[str] = []
    i, n = 0, len(pattern)
    while i < n:
        char = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif char == "*":
            out.append("[^/]*")
            i += 1
        elif char == "?":
            out.append("[^/]")
            i += 1
        elif char == "[":
            j = i + 1
            if j < n and pattern[j] in "!^":
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            close = pattern.find("]", j)
            if close == -1:
                out.append(re.escape(char))
                i += 1
                continue
            body = pattern[i + 1 : close].replace("\\", "\\\\")
            if body[:1] in ("!", "^"):
                body = "^" + body[1:]
            out.append(f"[{body}]")
            i = close + 1
        elif char == "\\" and i + 1 < n:
            out.append(re.escape(pattern[i + 1]))
            i += 2
        else:
            out.append(re.escape(char))
            i += 1
    return "".join(out)


def _parse_rule(line: str) -> _Rule | None:
    """Parse one ``.gitignore`` line, or return ``None`` for blanks and comments."""
    text = line.rstrip("\r\n")
    if text.endswith("\\ "):
        text = text.rstrip(" ") + " "
    else:
        text = text.rstrip(" \t")
    if not text or text.startswith("#"):
        return None
    negated = text.startswith("!")
    if negated:
        text = text[1:]
    dir_only = text.endswith("/") and not text.endswith("\\/")
    if dir_only:
        text = text.rstrip("/")
    anchored = "/" in text
    text = text.lstrip("/")
    if not text:
        return None
    body = _translate(text)
    prefix = "" if anchored else "(?:.*/)?"
    return _Rule(re.compile(f"^{prefix}{body}$"), negated, dir_only)


def _parse_rules(text: str) -> list[_Rule]:
    return [rule for line in text.splitlines() if (rule := _parse_rule(line)) is not None]


def _last_match(rules: list[_Rule], path: str, is_dir: bool) -> bool:
    ignored = False
    for rule in rules:
        if rule.dir_only and not is_dir:
            continue
        if rule.regex.match(path):
            ignored = not rule.negated
    return ignored


def _is_ignored(rules: list[_Rule], path: str, is_dir: bool) -> bool:
    parts = path.split("/")
    for depth in range(1, len(parts)):
        if _last_match(rules, "/".join(parts[:depth]), True):
            return True
    return _last_match(rules, path, is_dir)


def _require_text(gitignore_text: object) -> str:
    if not isinstance(gitignore_text, str):
        raise TypeError(f"gitignore_text must be a string, got {type(gitignore_text).__name__}")
    if "\x00" in gitignore_text:
        raise ValueError("gitignore_text must not contain NUL bytes")
    return gitignore_text


def is_ignored(gitignore_text: str, path: str, *, is_dir: bool = False) -> bool:
    """Whether ``gitignore_text`` ignores the repository-relative ``path``.

    Raises:
        TypeError: When ``gitignore_text`` or ``path`` is not a string.
        ValueError: When ``path`` is empty, absolute or contains ``..``/``.``
            segments, or either argument contains a NUL byte.
    """
    text = _require_text(gitignore_text)
    if not isinstance(path, str):
        raise TypeError(f"path must be a string, got {type(path).__name__}")
    normalised = path.replace("\\", "/").rstrip("/")
    if not normalised or normalised.startswith("/") or "\x00" in normalised:
        raise ValueError(f"path must be a non-empty relative path: {path!r}")
    if any(part in ("", ".", "..") for part in normalised.split("/")):
        raise ValueError(f"path must not contain empty, '.' or '..' segments: {path!r}")
    return _is_ignored(_parse_rules(text), normalised, is_dir)


def letter_grade(score: float) -> str:
    """Map a 0-100 ``score`` to a letter grade A-F."""
    for threshold, grade in ((90, "A"), (80, "B"), (70, "C"), (60, "D")):
        if score >= threshold:
            return grade
    return "F"


def _resolve_ecosystems(ecosystems: Iterable[str] | None) -> tuple[str, ...]:
    if ecosystems is None:
        return ECOSYSTEMS
    if isinstance(ecosystems, (str, bytes)) or not isinstance(ecosystems, Iterable):
        raise TypeError("ecosystems must be an iterable of ecosystem names")
    requested = list(ecosystems)
    if any(not isinstance(name, str) for name in requested):
        raise TypeError("ecosystem names must be strings")
    unknown = sorted(set(requested) - set(ECOSYSTEMS))
    if unknown:
        raise ValueError(f"unknown ecosystems: {', '.join(unknown)}")
    return tuple(name for name in ECOSYSTEMS if name in requested)


def audit_gitignore_hygiene(
    gitignore_text: str,
    *,
    ecosystems: Iterable[str] | None = None,
    visibility: str = "public repo",
) -> GitignoreHygieneReport:
    """Audit ``gitignore_text`` against the :data:`CHECKS` for ``ecosystems``.

    ``ecosystems`` defaults to every name in :data:`ECOSYSTEMS`; an empty
    iterable runs only the ecosystem-independent secret checks.
    ``visibility`` is ``"public repo"`` or ``"private repo"``.

    Raises:
        TypeError: When ``gitignore_text`` is not a string, ``ecosystems`` is
            not an iterable of strings, or ``visibility`` is not a string.
        ValueError: When ``gitignore_text`` contains a NUL byte, an ecosystem
            is unknown, or ``visibility`` is not one of :data:`VISIBILITIES`.
    """
    text = _require_text(gitignore_text)
    selected = _resolve_ecosystems(ecosystems)
    if not isinstance(visibility, str):
        raise TypeError(f"visibility must be a string, got {type(visibility).__name__}")
    if visibility not in VISIBILITIES:
        raise ValueError(f"visibility must be one of {', '.join(VISIBILITIES)}: {visibility!r}")

    rules = _parse_rules(text)
    severities = _CATEGORY_SEVERITY[visibility]
    checks = [c for c in CHECKS if not c.ecosystems or any(name in selected for name in c.ecosystems)]
    findings: list[GitignoreFinding] = []
    for check in checks:
        ignored = _is_ignored(rules, check.path, check.is_dir)
        if ignored == check.expect_ignored:
            continue
        if check.expect_ignored:
            severity = severities[check.category]
            message = f"{check.description} '{check.path}' is not ignored"
        else:
            severity = "warning"
            message = f"{check.description} '{check.path}' is ignored and cannot be committed"
        findings.append(GitignoreFinding(check.id, check.category, severity, message, check.suggestion))
    return GitignoreHygieneReport(
        visibility=visibility,
        ecosystems=selected,
        checks_run=tuple(c.id for c in checks),
        findings=tuple(findings),
    )
