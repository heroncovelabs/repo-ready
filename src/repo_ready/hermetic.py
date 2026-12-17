"""Deterministic container and hermeticity linter.

``lint_hermeticity`` walks the repository without following symlinks, skipping
``.git``, ``.venv`` and ``node_modules``, and reports four rules:

- ``HERM001``: a ``Dockerfile*`` ``FROM`` image without an ``@sha256:`` digest
  (``warn``), or one using the ``latest`` tag explicitly or implicitly (``error``);
- ``HERM002``: a regular file larger than ``max_blob_bytes`` (``warn``);
- ``HERM003``: a symlink resolving outside the repository root (``error``);
- ``HERM004``: a literal external ``http(s)://`` URL passed to a
  ``requests``/``urllib``/``httpx`` call in ``tests/**/*.py`` (``warn``).

Files are only read when they are regular files, never through a symlink.
"""

from __future__ import annotations

import ast
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

WARN = "warn"
ERROR = "error"

HERM001 = "HERM001"
HERM002 = "HERM002"
HERM003 = "HERM003"
HERM004 = "HERM004"

SKIPPED_DIRS = frozenset({".git", ".venv", "node_modules"})
NETWORK_MODULES = ("requests", "urllib", "httpx")
EXEMPT_HOSTS = ("localhost", "127.0.0.1", "example.com")

FROM_RE = re.compile(r"^\s*FROM\s+(.*)$", re.IGNORECASE)
URL_RE = re.compile(r"https?://[^\s'\"]+", re.IGNORECASE)


@dataclass(frozen=True)
class HermeticFinding:
    rule_id: str
    severity: str
    relpath: str
    line: int
    message: str


def lint_hermeticity(
    repo_root: Path, *, max_blob_bytes: int = 10_485_760
) -> list[HermeticFinding]:
    """Return deduplicated findings sorted by ``(relpath, line, rule_id)``."""
    root = Path(repo_root).resolve()
    findings: set[HermeticFinding] = set()

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS)
        base = Path(dirpath)
        # os.walk does not descend into symlinked directories; they are only checked here.
        for name in sorted(dirnames + filenames):
            path = base / name
            if path.is_symlink() and not _resolves_inside(path, root):
                findings.add(
                    HermeticFinding(
                        HERM003,
                        ERROR,
                        path.relative_to(root).as_posix(),
                        0,
                        "symlink points outside the repository root",
                    )
                )
        for name in sorted(filenames):
            path = base / name
            try:
                info = path.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            rel = path.relative_to(root).as_posix()
            if info.st_size > max_blob_bytes:
                findings.add(
                    HermeticFinding(
                        HERM002,
                        WARN,
                        rel,
                        0,
                        f"file is {info.st_size} bytes, exceeding {max_blob_bytes} bytes",
                    )
                )
            if name.startswith("Dockerfile"):
                findings.update(_lint_dockerfile(rel, _read_text(path)))
            if rel.startswith("tests/") and name.endswith(".py"):
                findings.update(_lint_test_file(rel, _read_text(path)))

    # ``message`` only breaks ties between distinct findings on the same line.
    return sorted(findings, key=lambda f: (f.relpath, f.line, f.rule_id, f.message))


def _resolves_inside(path: Path, root: Path) -> bool:
    try:
        target = Path(os.path.realpath(path))
    except OSError:
        return False
    return target.is_relative_to(root)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _lint_dockerfile(rel: str, text: str) -> list[HermeticFinding]:
    findings: list[HermeticFinding] = []
    stages: set[str] = set()
    for lineno, line in enumerate(text.splitlines(), start=1):
        match = FROM_RE.match(line)
        if not match:
            continue
        tokens = [t for t in match.group(1).split() if not t.startswith("--")]
        if not tokens:
            continue
        image = tokens[0]
        if len(tokens) >= 3 and tokens[1].lower() == "as":
            stages.add(tokens[2].lower())
        if image.lower() == "scratch" or image.lower() in stages:
            continue
        name, _, digest = image.partition("@")
        last_component = name.rsplit("/", 1)[-1]
        tag = last_component.partition(":")[2]
        if digest.startswith("sha256:"):
            continue
        if tag in ("", "latest"):
            findings.append(
                HermeticFinding(
                    HERM001, ERROR, rel, lineno, f"base image {image} uses the latest tag"
                )
            )
        else:
            findings.append(
                HermeticFinding(
                    HERM001, WARN, rel, lineno, f"base image {image} is not pinned by @sha256 digest"
                )
            )
    return findings


def _lint_test_file(rel: str, text: str) -> list[HermeticFinding]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    aliases = _network_aliases(tree)
    findings: list[HermeticFinding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _dotted(node.func)
        if name is None:
            continue
        head, _, rest = name.partition(".")
        resolved = aliases.get(head)
        if resolved is None:
            continue
        qualified = f"{resolved}.{rest}" if rest else resolved
        for url in _external_urls(node):
            findings.append(
                HermeticFinding(
                    HERM004, WARN, rel, node.lineno, f"external URL {url} in {qualified} call"
                )
            )
    return findings


def _network_aliases(tree: ast.AST) -> dict[str, str]:
    """Map local names bound by imports of network modules to their dotted origin."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_network_module(alias.name):
                    local = alias.asname or alias.name.split(".")[0]
                    aliases[local] = alias.name if alias.asname else local
        elif isinstance(node, ast.ImportFrom) and node.module and _is_network_module(node.module):
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


def _is_network_module(name: str) -> bool:
    return name.split(".")[0] in NETWORK_MODULES


def _dotted(node: ast.expr) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _external_urls(call: ast.Call) -> list[str]:
    urls: list[str] = []
    for arg in [*call.args, *(kw.value for kw in call.keywords)]:
        for node in ast.walk(arg):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                urls.extend(u for u in URL_RE.findall(node.value) if not _is_exempt(u))
    return urls


def _is_exempt(url: str) -> bool:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return False
    return any(host == exempt or host.endswith("." + exempt) for exempt in EXEMPT_HOSTS)
