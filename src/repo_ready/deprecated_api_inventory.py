"""Inventory deprecated stdlib/framework APIs and unsafe legacy patterns.

Every ``.py`` file under a root directory is parsed with :mod:`ast` and
checked against a fixed rule table.  Each finding cites the exact
``path:line`` (and column) of the offending code together with the
recommended upgrade target.

Name resolution
---------------
Imports are collected per file (``import a.b as x``, ``from a import b as
c``) and used to resolve ``Name``/``Attribute`` references to dotted names,
so ``from datetime import datetime as dt; dt.utcnow()`` is reported as
``datetime.datetime.utcnow``.  Resolution is flow-insensitive: the import
bindings of the whole file apply everywhere and later re-assignments are not
tracked.  Relative imports are never matched against stdlib rules.

Rule kinds
----------
- ``module``: importing a deprecated or removed module (or any submodule of
  it), reported at the ``import`` statement.
- ``symbol``: referencing a deprecated or unsafe function/attribute,
  reported at each use site.  Builtins (``eval``, ``exec``) only match when
  the name is not rebound by an import.
- ``method``: calling a deprecated method alias on any object, such as
  ``self.assertEquals``.
- ``call``: unsafe call shapes -- ``subprocess`` calls with ``shell=True``
  and ``yaml.load`` without an explicit ``Loader``.

Traversal skips ``.git``, ``__pycache__``, virtualenv and ``node_modules``
directories, never follows symlinks, and is deterministic.  Files that
cannot be decoded or parsed are listed under ``parse_errors`` instead of
aborting the scan.  Only the Python standard library is used.
"""

from __future__ import annotations

import ast
import os
import stat
from collections import Counter
from dataclasses import asdict, dataclass

__all__ = [
    "CATEGORIES",
    "RULES",
    "Finding",
    "Rule",
    "inventory_deprecated_apis",
    "scan_source",
]

DEPRECATED_STDLIB = "deprecated-stdlib"
DEPRECATED_FRAMEWORK = "deprecated-framework"
UNSAFE_PATTERN = "unsafe-pattern"
CATEGORIES = (DEPRECATED_STDLIB, DEPRECATED_FRAMEWORK, UNSAFE_PATTERN)

SKIPPED_DIRS = frozenset(
    {".git", ".hg", ".tox", ".venv", "venv", "__pycache__", "node_modules"}
)
_SUBPROCESS_CALLS = frozenset(
    {"subprocess.run", "subprocess.call", "subprocess.check_call",
     "subprocess.check_output", "subprocess.Popen"}
)


@dataclass(frozen=True)
class Rule:
    """One inventory rule: what to match and what to upgrade to."""

    rule_id: str
    category: str
    kind: str
    target: str
    message: str
    upgrade: str


@dataclass(frozen=True)
class Finding:
    """One rule hit at an exact source location (1-based line and column)."""

    path: str
    line: int
    column: int
    rule_id: str
    category: str
    symbol: str
    message: str
    upgrade: str

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.line}"

    def to_dict(self) -> dict:
        return {**asdict(self), "citation": self.citation}


def _rule(rule_id, category, kind, target, message, upgrade) -> Rule:
    return Rule(rule_id, category, kind, target, message, upgrade)


RULES: tuple[Rule, ...] = (
    # Deprecated or removed stdlib modules.
    _rule("DEP001", DEPRECATED_STDLIB, "module", "imp",
          "imp was removed in Python 3.12", "importlib"),
    _rule("DEP002", DEPRECATED_STDLIB, "module", "distutils",
          "distutils was removed in Python 3.12", "setuptools / sysconfig / shutil"),
    _rule("DEP003", DEPRECATED_STDLIB, "module", "asyncore",
          "asyncore was removed in Python 3.12", "asyncio"),
    _rule("DEP004", DEPRECATED_STDLIB, "module", "asynchat",
          "asynchat was removed in Python 3.12", "asyncio"),
    _rule("DEP005", DEPRECATED_STDLIB, "module", "smtpd",
          "smtpd was removed in Python 3.12", "aiosmtpd"),
    _rule("DEP006", DEPRECATED_STDLIB, "module", "cgi",
          "cgi was removed in Python 3.13", "email.message / urllib.parse"),
    _rule("DEP007", DEPRECATED_STDLIB, "module", "cgitb",
          "cgitb was removed in Python 3.13", "traceback / logging"),
    _rule("DEP008", DEPRECATED_STDLIB, "module", "pipes",
          "pipes was removed in Python 3.13", "shlex.quote / subprocess"),
    _rule("DEP009", DEPRECATED_STDLIB, "module", "telnetlib",
          "telnetlib was removed in Python 3.13", "telnetlib3 / asyncssh"),
    _rule("DEP010", DEPRECATED_STDLIB, "module", "imghdr",
          "imghdr was removed in Python 3.13", "filetype / Pillow"),
    _rule("DEP011", DEPRECATED_STDLIB, "module", "crypt",
          "crypt was removed in Python 3.13", "hashlib.scrypt / passlib"),
    _rule("DEP012", DEPRECATED_STDLIB, "module", "xml.etree.cElementTree",
          "xml.etree.cElementTree was removed in Python 3.9", "xml.etree.ElementTree"),
    _rule("DEP013", DEPRECATED_STDLIB, "module", "lib2to3",
          "lib2to3 was removed in Python 3.13", "ast / libcst"),
    # Deprecated or removed stdlib functions and attributes.
    _rule("DEP101", DEPRECATED_STDLIB, "symbol", "datetime.datetime.utcnow",
          "datetime.utcnow() is deprecated since Python 3.12",
          "datetime.datetime.now(datetime.UTC)"),
    _rule("DEP102", DEPRECATED_STDLIB, "symbol", "datetime.datetime.utcfromtimestamp",
          "datetime.utcfromtimestamp() is deprecated since Python 3.12",
          "datetime.datetime.fromtimestamp(ts, datetime.UTC)"),
    _rule("DEP103", DEPRECATED_STDLIB, "symbol", "asyncio.get_event_loop",
          "asyncio.get_event_loop() is deprecated without a running loop",
          "asyncio.run / asyncio.get_running_loop"),
    _rule("DEP104", DEPRECATED_STDLIB, "symbol", "asyncio.coroutine",
          "@asyncio.coroutine was removed in Python 3.11", "async def"),
    _rule("DEP105", DEPRECATED_STDLIB, "symbol", "inspect.getargspec",
          "inspect.getargspec() was removed in Python 3.11", "inspect.signature"),
    _rule("DEP106", DEPRECATED_STDLIB, "symbol", "logging.warn",
          "logging.warn() is deprecated", "logging.warning"),
    _rule("DEP107", DEPRECATED_STDLIB, "symbol", "ssl.wrap_socket",
          "ssl.wrap_socket() was removed in Python 3.12",
          "ssl.SSLContext.wrap_socket"),
    _rule("DEP108", DEPRECATED_STDLIB, "symbol", "locale.getdefaultlocale",
          "locale.getdefaultlocale() is deprecated since Python 3.11",
          "locale.getlocale / locale.getencoding"),
    _rule("DEP109", DEPRECATED_STDLIB, "symbol", "unittest.makeSuite",
          "unittest.makeSuite() was removed in Python 3.13",
          "unittest.TestLoader.loadTestsFromTestCase"),
    _rule("DEP110", DEPRECATED_STDLIB, "symbol", "collections.Mapping",
          "collections ABC aliases were removed in Python 3.10",
          "collections.abc.Mapping"),
    _rule("DEP111", DEPRECATED_STDLIB, "symbol", "collections.MutableMapping",
          "collections ABC aliases were removed in Python 3.10",
          "collections.abc.MutableMapping"),
    _rule("DEP112", DEPRECATED_STDLIB, "symbol", "collections.Sequence",
          "collections ABC aliases were removed in Python 3.10",
          "collections.abc.Sequence"),
    _rule("DEP113", DEPRECATED_STDLIB, "symbol", "collections.Iterable",
          "collections ABC aliases were removed in Python 3.10",
          "collections.abc.Iterable"),
    _rule("DEP114", DEPRECATED_STDLIB, "symbol", "base64.encodestring",
          "base64.encodestring() was removed in Python 3.9", "base64.encodebytes"),
    _rule("DEP115", DEPRECATED_STDLIB, "symbol", "base64.decodestring",
          "base64.decodestring() was removed in Python 3.9", "base64.decodebytes"),
    _rule("DEP116", DEPRECATED_STDLIB, "symbol", "ast.Str",
          "ast.Str was removed in Python 3.12", "ast.Constant"),
    _rule("DEP117", DEPRECATED_STDLIB, "symbol", "ast.Num",
          "ast.Num was removed in Python 3.12", "ast.Constant"),
    # Deprecated unittest method aliases (matched on any receiver).
    _rule("DEP201", DEPRECATED_STDLIB, "method", "assertEquals",
          "assertEquals is a removed unittest alias", "assertEqual"),
    _rule("DEP202", DEPRECATED_STDLIB, "method", "assertNotEquals",
          "assertNotEquals is a removed unittest alias", "assertNotEqual"),
    _rule("DEP203", DEPRECATED_STDLIB, "method", "assertAlmostEquals",
          "assertAlmostEquals is a removed unittest alias", "assertAlmostEqual"),
    _rule("DEP204", DEPRECATED_STDLIB, "method", "assertRegexpMatches",
          "assertRegexpMatches is a removed unittest alias", "assertRegex"),
    _rule("DEP205", DEPRECATED_STDLIB, "method", "assertRaisesRegexp",
          "assertRaisesRegexp is a removed unittest alias", "assertRaisesRegex"),
    _rule("DEP206", DEPRECATED_STDLIB, "method", "assert_",
          "assert_ is a removed unittest alias", "assertTrue"),
    _rule("DEP207", DEPRECATED_STDLIB, "method", "failUnless",
          "failUnless is a removed unittest alias", "assertTrue"),
    _rule("DEP208", DEPRECATED_STDLIB, "method", "failIf",
          "failIf is a removed unittest alias", "assertFalse"),
    # Deprecated framework and packaging APIs.
    _rule("FWK001", DEPRECATED_FRAMEWORK, "module", "pkg_resources",
          "pkg_resources is deprecated by setuptools",
          "importlib.metadata / importlib.resources"),
    _rule("FWK002", DEPRECATED_FRAMEWORK, "module", "django.utils.six",
          "django.utils.six was removed in Django 3.0", "native Python 3 syntax"),
    _rule("FWK003", DEPRECATED_FRAMEWORK, "module", "nose",
          "nose is unmaintained and broken on modern Python", "pytest"),
    _rule("FWK101", DEPRECATED_FRAMEWORK, "symbol", "django.conf.urls.url",
          "django.conf.urls.url() was removed in Django 4.0",
          "django.urls.re_path"),
    _rule("FWK102", DEPRECATED_FRAMEWORK, "symbol", "django.utils.encoding.force_text",
          "force_text() was removed in Django 4.0", "django.utils.encoding.force_str"),
    _rule("FWK103", DEPRECATED_FRAMEWORK, "symbol", "django.utils.encoding.smart_text",
          "smart_text() was removed in Django 4.0", "django.utils.encoding.smart_str"),
    _rule("FWK104", DEPRECATED_FRAMEWORK, "symbol", "django.utils.translation.ugettext",
          "ugettext() was removed in Django 4.0", "django.utils.translation.gettext"),
    _rule("FWK105", DEPRECATED_FRAMEWORK, "symbol",
          "django.utils.translation.ugettext_lazy",
          "ugettext_lazy() was removed in Django 4.0",
          "django.utils.translation.gettext_lazy"),
    _rule("FWK106", DEPRECATED_FRAMEWORK, "symbol", "flask._app_ctx_stack",
          "flask._app_ctx_stack was removed in Flask 2.3", "flask.g / flask.current_app"),
    _rule("FWK107", DEPRECATED_FRAMEWORK, "symbol", "flask._request_ctx_stack",
          "flask._request_ctx_stack was removed in Flask 2.3", "flask.g / flask.request"),
    # Unsafe legacy patterns.
    _rule("UNS001", UNSAFE_PATTERN, "symbol", "eval",
          "eval() executes arbitrary code", "ast.literal_eval / explicit parsing"),
    _rule("UNS002", UNSAFE_PATTERN, "symbol", "exec",
          "exec() executes arbitrary code", "explicit dispatch / importlib"),
    _rule("UNS003", UNSAFE_PATTERN, "symbol", "pickle.load",
          "unpickling untrusted data executes arbitrary code", "json.load"),
    _rule("UNS004", UNSAFE_PATTERN, "symbol", "pickle.loads",
          "unpickling untrusted data executes arbitrary code", "json.loads"),
    _rule("UNS005", UNSAFE_PATTERN, "symbol", "marshal.loads",
          "marshal is not safe against untrusted data", "json.loads"),
    _rule("UNS006", UNSAFE_PATTERN, "symbol", "os.system",
          "os.system() runs a shell command", "subprocess.run([...], check=True)"),
    _rule("UNS007", UNSAFE_PATTERN, "symbol", "tempfile.mktemp",
          "tempfile.mktemp() is race-prone and insecure",
          "tempfile.mkstemp / tempfile.NamedTemporaryFile"),
    _rule("UNS101", UNSAFE_PATTERN, "call", "subprocess(shell=True)",
          "subprocess call with shell=True enables shell injection",
          "pass an argument list with shell=False"),
    _rule("UNS102", UNSAFE_PATTERN, "call", "yaml.load",
          "yaml.load() without an explicit Loader can construct arbitrary objects",
          "yaml.safe_load"),
)

_BUILTIN_TARGETS = frozenset({"eval", "exec"})
_RULES_BY_KIND: dict[str, dict[str, Rule]] = {}
for _r in RULES:
    _RULES_BY_KIND.setdefault(_r.kind, {})[_r.target] = _r
del _r


def _module_rule(module: str) -> Rule | None:
    """Return the module rule covering ``module`` or one of its parents."""
    parts = module.split(".")
    for end in range(len(parts), 0, -1):
        rule = _RULES_BY_KIND["module"].get(".".join(parts[:end]))
        if rule is not None:
            return rule
    return None


def _collect_aliases(tree: ast.AST) -> dict[str, str]:
    """Map each name bound by an absolute import to its dotted origin."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    head = alias.name.split(".")[0]
                    aliases[head] = head
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                if alias.name != "*":
                    aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


class _Visitor(ast.NodeVisitor):
    def __init__(self, path: str, aliases: dict[str, str]) -> None:
        self.path = path
        self.aliases = aliases
        self.findings: list[Finding] = []

    def _add(self, node: ast.AST, rule: Rule, symbol: str) -> None:
        self.findings.append(
            Finding(
                path=self.path,
                line=node.lineno,
                column=node.col_offset + 1,
                rule_id=rule.rule_id,
                category=rule.category,
                symbol=symbol,
                message=rule.message,
                upgrade=rule.upgrade,
            )
        )

    def _qualified_name(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            base = self._qualified_name(node.value)
            return f"{base}.{node.attr}" if base else None
        return None

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            rule = _module_rule(alias.name)
            if rule is not None:
                self._add(node, rule, alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level or not node.module:
            return
        rule = _module_rule(node.module)
        if rule is not None:
            self._add(node, rule, node.module)
            return
        for alias in node.names:
            rule = _module_rule(f"{node.module}.{alias.name}")
            if rule is not None:
                self._add(node, rule, f"{node.module}.{alias.name}")

    def visit_Name(self, node: ast.Name) -> None:
        if not isinstance(node.ctx, ast.Load):
            return
        if node.id in _BUILTIN_TARGETS and node.id not in self.aliases:
            self._add(node, _RULES_BY_KIND["symbol"][node.id], node.id)
            return
        resolved = self.aliases.get(node.id)
        rule = _RULES_BY_KIND["symbol"].get(resolved) if resolved else None
        if rule is not None and resolved not in _BUILTIN_TARGETS:
            self._add(node, rule, resolved)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.ctx, ast.Load):
            resolved = self._qualified_name(node)
            rule = _RULES_BY_KIND["symbol"].get(resolved) if resolved else None
            if rule is not None:
                self._add(node, rule, resolved)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in _RULES_BY_KIND["method"]:
            self._add(node, _RULES_BY_KIND["method"][func.attr], func.attr)
        resolved = self._qualified_name(func)
        keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg}
        if resolved in _SUBPROCESS_CALLS:
            shell = keywords.get("shell")
            if isinstance(shell, ast.Constant) and shell.value is True:
                self._add(node, _RULES_BY_KIND["call"]["subprocess(shell=True)"], resolved)
        elif resolved == "yaml.load":
            if "Loader" not in keywords and len(node.args) < 2:
                self._add(node, _RULES_BY_KIND["call"]["yaml.load"], resolved)
        self.generic_visit(node)


def _sort_key(finding: Finding) -> tuple:
    return (finding.path, finding.line, finding.column, finding.rule_id)


def scan_source(source: str, path: str = "<string>") -> list[Finding]:
    """Return findings for Python ``source`` cited against ``path``.

    Raises ``SyntaxError`` (or ``ValueError`` for null bytes) when the source
    cannot be parsed.
    """
    tree = ast.parse(source, filename=path)
    visitor = _Visitor(path, _collect_aliases(tree))
    visitor.visit(tree)
    return sorted(visitor.findings, key=_sort_key)


def _iter_python_files(root: str):
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name not in SKIPPED_DIRS)
        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            path = os.path.join(dirpath, filename)
            try:
                mode = os.stat(path, follow_symlinks=False).st_mode
            except OSError:
                continue
            if stat.S_ISREG(mode):
                yield path


def inventory_deprecated_apis(root) -> dict:
    """Scan every Python file under ``root`` and inventory rule hits.

    Args:
        root: Directory to scan recursively (string or path-like).  Raises
            ``NotADirectoryError`` when it is not an existing directory.

    Returns:
        A dict with:

        - ``files_scanned``: number of Python files parsed successfully;
        - ``files_with_findings``: number of files with at least one hit;
        - ``total_findings``: number of findings;
        - ``category_totals``: hits per category (every category present);
        - ``rule_totals``: hits per rule id, sorted by rule id;
        - ``findings``: finding dicts (``path``, ``line``, ``column``,
          ``citation``, ``rule_id``, ``category``, ``symbol``, ``message``,
          ``upgrade``) sorted by path, line, column and rule id;
        - ``parse_errors``: ``{"path", "line", "message"}`` for files that
          could not be decoded or parsed, sorted by path.
    """
    root = os.fsdecode(os.fspath(root))
    if not os.path.isdir(root):
        raise NotADirectoryError(f"not a directory: {root}")

    findings: list[Finding] = []
    parse_errors: list[dict] = []
    files_scanned = 0
    for path in _iter_python_files(root):
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        try:
            with open(path, "rb") as handle:
                source = handle.read().decode("utf-8")
            findings.extend(scan_source(source, rel))
        except OSError:
            continue
        except UnicodeDecodeError:
            parse_errors.append({"path": rel, "line": None, "message": "not valid UTF-8"})
            continue
        except SyntaxError as exc:
            parse_errors.append({"path": rel, "line": exc.lineno, "message": exc.msg})
            continue
        except ValueError as exc:
            parse_errors.append({"path": rel, "line": None, "message": str(exc)})
            continue
        files_scanned += 1

    findings.sort(key=_sort_key)
    category_totals = dict.fromkeys(CATEGORIES, 0)
    category_totals.update(Counter(finding.category for finding in findings))
    rule_counts = Counter(finding.rule_id for finding in findings)
    return {
        "files_scanned": files_scanned,
        "files_with_findings": len({finding.path for finding in findings}),
        "total_findings": len(findings),
        "category_totals": category_totals,
        "rule_totals": dict(sorted(rule_counts.items())),
        "findings": [finding.to_dict() for finding in findings],
        "parse_errors": parse_errors,
    }
