"""Deterministic parity check between ``.env.example`` and Python env lookups.

``check_env_parity`` reads the ``.env.example`` template at the repository root
and statically walks every ``*.py`` file (via :mod:`ast`, never importing or
executing code) for environment variable lookups:

- ``os.environ["NAME"]``, ``os.environ.get("NAME")`` and ``os.getenv("NAME")``
  are *required* lookups because they provide no fallback value;
- ``os.environ.get("NAME", default)`` and ``os.getenv("NAME", default)`` with a
  non-``None`` default are *optional* lookups.

``import os as alias`` and ``from os import environ, getenv`` (with aliases) are
resolved.  Only string-literal names are considered.

Only the template's key names are kept; values are discarded so nothing secret
is ever reported.  Real ``.env`` files are never opened, the walk skips
``.git``, ``.venv``, ``venv`` and ``node_modules``, symlinks are never followed,
and unreadable or unparsable files are skipped rather than raised.
"""

from __future__ import annotations

import ast
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

TEMPLATE_NAME = ".env.example"
SKIPPED_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__"})

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_KEY_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")


@dataclass(frozen=True)
class EnvParityReport:
    """Sorted, de-duplicated result of :func:`check_env_parity`.

    ``documented`` holds the keys declared in ``.env.example``; ``required`` and
    ``optional`` hold names looked up in code without and with a fallback value
    (a name used both ways counts as required).  ``undocumented_required`` lists
    required names missing from the template and ``unused_template_keys`` lists
    template keys never looked up in code.
    """

    documented: tuple[str, ...]
    required: tuple[str, ...]
    optional: tuple[str, ...]
    undocumented_required: tuple[str, ...]
    unused_template_keys: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the template and the code are in parity."""
        return not self.undocumented_required and not self.unused_template_keys


def check_env_parity(repo_root: Path) -> EnvParityReport:
    """Compare ``.env.example`` keys with env lookups in the repository's Python.

    Raises :class:`NotADirectoryError` if ``repo_root`` is not a directory.
    A missing template is treated as documenting no keys.
    """
    root = Path(repo_root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"repository root is not a directory: {repo_root}")

    documented = parse_env_template(_read_regular_file(root / TEMPLATE_NAME) or "")

    required: set[str] = set()
    optional: set[str] = set()
    for path in _python_files(root):
        source = _read_regular_file(path)
        if source is None:
            continue
        file_required, file_optional = find_env_lookups(source)
        required |= file_required
        optional |= file_optional
    optional -= required

    referenced = required | optional
    return EnvParityReport(
        documented=tuple(sorted(documented)),
        required=tuple(sorted(required)),
        optional=tuple(sorted(optional)),
        undocumented_required=tuple(sorted(required - documented)),
        unused_template_keys=tuple(sorted(documented - referenced)),
    )


def parse_env_template(text: str) -> set[str]:
    """Return the key names declared in dotenv-style ``text``.

    Blank lines, ``#`` comments and lines that are not ``KEY=value`` (optionally
    prefixed with ``export``) are ignored.  Values are never retained.
    """
    keys: set[str] = set()
    for line in text.removeprefix(_BOM).splitlines():
        match = _KEY_RE.match(line.strip())
        if match:
            keys.add(match.group(1))
    return keys


def find_env_lookups(source: str) -> tuple[set[str], set[str]]:
    """Return ``(required, optional)`` env names looked up in Python ``source``.

    Source that cannot be parsed yields two empty sets.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set(), set()

    os_names, environ_names, getenv_names = _os_aliases(tree)
    required: set[str] = set()
    optional: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and _is_environ(node.value, os_names, environ_names):
            name = _literal_str(node.slice)
            if name is not None:
                required.add(name)
        elif isinstance(node, ast.Call):
            func = node.func
            is_get = (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and _is_environ(func.value, os_names, environ_names)
            )
            is_getenv = (
                isinstance(func, ast.Attribute)
                and func.attr == "getenv"
                and isinstance(func.value, ast.Name)
                and func.value.id in os_names
            ) or (isinstance(func, ast.Name) and func.id in getenv_names)
            if not (is_get or is_getenv):
                continue
            key_kw = "key" if is_getenv else None
            name = _literal_str(_argument(node, 0, key_kw))
            if name is None:
                continue
            default = _argument(node, 1, "default")
            if default is None or (isinstance(default, ast.Constant) and default.value is None):
                required.add(name)
            else:
                optional.add(name)
    return required, optional


def _os_aliases(tree: ast.AST) -> tuple[set[str], set[str], set[str]]:
    """Return local names bound to ``os``, ``os.environ`` and ``os.getenv``."""
    os_names: set[str] = set()
    environ_names: set[str] = set()
    getenv_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    os_names.add(alias.asname or "os")
        elif isinstance(node, ast.ImportFrom) and node.module == "os" and not node.level:
            for alias in node.names:
                if alias.name == "environ":
                    environ_names.add(alias.asname or alias.name)
                elif alias.name == "getenv":
                    getenv_names.add(alias.asname or alias.name)
    return os_names, environ_names, getenv_names


def _is_environ(node: ast.expr, os_names: set[str], environ_names: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in environ_names
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id in os_names
    )


def _argument(call: ast.Call, index: int, keyword: str | None) -> ast.expr | None:
    if len(call.args) > index:
        return call.args[index]
    if keyword is None:
        return None
    return next((kw.value for kw in call.keywords if kw.arg == keyword), None)


def _literal_str(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value:
        return node.value
    return None


def _python_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS)
        files.extend(Path(dirpath) / name for name in sorted(filenames) if name.endswith(".py"))
    return files


def _read_regular_file(path: Path) -> str | None:
    """Read ``path`` as text if it is a regular file (not a symlink), else ``None``."""
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
