"""Flag pytest tests that reach across the isolation boundary of the suite.

``check_test_isolation(sources)`` takes an injected mapping of
repository-relative path to Python source text -- data the caller already
read -- and never touches the filesystem, imports or executes anything.  Each
source is parsed with :mod:`ast`; every test function in it is scanned for
three kinds of dependency on the world outside the test:

:data:`NETWORK` -- live network calls: HTTP client requests (``requests``,
``httpx``, ``aiohttp``, ``urllib3``, ``urllib.request.urlopen``), raw
sockets (``socket.socket``, ``socket.create_connection``, host lookups) and
mail/FTP clients.
:data:`TMP_PATH` -- hardcoded temporary paths: string literals equal to or
under ``/tmp`` or ``/var/tmp``, including the literal head of an f-string.
Use the ``tmp_path`` fixture instead.
:data:`SLEEP` -- wall-clock sleep timers: ``time.sleep``, ``asyncio.sleep``,
``trio.sleep``, ``anyio.sleep`` and ``gevent.sleep``.  A sleep whose only
argument is the literal ``0`` is a cooperative yield and is not reported.

Call names are resolved through the module's imports, so ``from time import
sleep as nap`` followed by ``nap(1)`` is reported as ``time.sleep``.

A test is a module-level ``test*`` function or a ``test*`` method of a
``Test*`` class (or of any class deriving from ``*TestCase``).  Decorators
and default argument values count as part of the test; the docstring does
not.  Results depend only on the input: findings are sorted by path, line,
column and rule, so the same sources always yield the same list.

The same suite runs in a public repo CI job and in a private repo checkout;
a test that depends on the network, on a shared ``/tmp`` or on wall-clock
timing passes in one and fails in the other.  :func:`render_report` turns
the findings into a Markdown summary for a Graded review.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

__all__ = [
    "NETWORK",
    "RULES",
    "SLEEP",
    "TMP_PATH",
    "IsolationFinding",
    "check_test_isolation",
    "render_report",
]

NETWORK = "live-network"
TMP_PATH = "hardcoded-tmp-path"
SLEEP = "wall-clock-sleep"

# Every rule, in the order findings are reported for the same source position.
RULES = (NETWORK, TMP_PATH, SLEEP)

_SUGGESTED_FIX = {
    NETWORK: "stub the client or inject a fake transport",
    TMP_PATH: "use the tmp_path fixture instead of a shared temporary directory",
    SLEEP: "wait on an event or inject a fake clock instead of sleeping",
}

# Callables, keyed by module, that open a live network connection.
_NETWORK_CALLS: Mapping[str, frozenset[str]] = {
    "requests": frozenset(
        {"get", "post", "put", "patch", "delete", "head", "options", "request", "Session"}
    ),
    "httpx": frozenset(
        {
            "get", "post", "put", "patch", "delete", "head", "options", "request",
            "stream", "Client", "AsyncClient",
        }
    ),
    "aiohttp": frozenset({"ClientSession", "request"}),
    "urllib3": frozenset({"PoolManager", "HTTPConnectionPool", "HTTPSConnectionPool", "request"}),
    "urllib.request": frozenset({"urlopen", "urlretrieve"}),
    "http.client": frozenset({"HTTPConnection", "HTTPSConnection"}),
    "socket": frozenset(
        {"socket", "create_connection", "getaddrinfo", "gethostbyname", "gethostbyname_ex"}
    ),
    "smtplib": frozenset({"SMTP", "SMTP_SSL"}),
    "ftplib": frozenset({"FTP", "FTP_TLS"}),
}

_SLEEP_CALLS = frozenset(
    {"time.sleep", "asyncio.sleep", "trio.sleep", "anyio.sleep", "gevent.sleep"}
)

_TMP_ROOTS = ("/tmp", "/var/tmp")


@dataclass(frozen=True)
class IsolationFinding:
    """One isolation-boundary violation inside a test.

    ``path`` is the repository-relative file; ``test`` is the pytest node
    name (``path::test_x`` or ``path::TestClass::test_x``); ``rule`` is one
    of :data:`RULES`; ``line`` and ``column`` locate the offending node
    (1-based line, 0-based column); ``detail`` names what was found.
    """

    path: str
    test: str
    rule: str
    line: int
    column: int
    detail: str

    @property
    def suggested_fix(self) -> str:
        return _SUGGESTED_FIX[self.rule]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the finding."""
        return {
            "path": self.path,
            "test": self.test,
            "rule": self.rule,
            "line": self.line,
            "column": self.column,
            "detail": self.detail,
            "suggested_fix": self.suggested_fix,
        }


def check_test_isolation(sources: Mapping[str, str]) -> list[IsolationFinding]:
    """Return every isolation-boundary violation in the tests of ``sources``.

    ``sources`` maps repository-relative POSIX paths to Python source text.
    A clean or empty mapping yields ``[]``.

    Raises:
        TypeError: ``sources`` is not a mapping, or a key or value is not a
            string.
        ValueError: a path is blank, absolute or escapes the repository, two
            keys normalise to the same path, or a source cannot be parsed.
    """
    if not isinstance(sources, Mapping):
        raise TypeError("sources must be a mapping of path to source text, got " + type(sources).__name__)

    findings: list[IsolationFinding] = []
    seen: set[str] = set()
    for raw_path, text in sources.items():
        path = _normalize_path(raw_path)
        if path in seen:
            raise ValueError(f"duplicate path: {path!r}")
        seen.add(path)
        if not isinstance(text, str):
            raise TypeError(f"{path}: source must be a string, got {type(text).__name__}")
        findings.extend(_check_module(path, text))
    return sorted(
        findings,
        key=lambda f: (f.path, f.line, f.column, RULES.index(f.rule), f.test, f.detail),
    )


def render_report(findings: list[IsolationFinding]) -> str:
    """Render ``findings`` as a Markdown report for a Graded review."""
    lines = ["# Test isolation boundary report", ""]
    if not findings:
        lines.append("No test crosses the isolation boundary.")
    else:
        counts = {rule: sum(1 for f in findings if f.rule == rule) for rule in RULES}
        tests = {f.test for f in findings}
        lines.append(f"{len(findings)} finding(s) in {len(tests)} test(s):")
        lines.append("")
        lines.extend(f"- `{rule}`: {counts[rule]}" for rule in RULES)
        lines.append("")
        for finding in findings:
            lines.append(
                f"- `{finding.path}:{finding.line}` `{finding.test}` [{finding.rule}] "
                f"{finding.detail} -- {finding.suggested_fix}"
            )
    lines.extend(
        [
            "",
            "Isolated tests behave the same in a public repo CI run and in a private repo checkout.",
            "",
            "-- The Ormas team",
        ]
    )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# input validation


def _normalize_path(raw: object) -> str:
    if not isinstance(raw, str):
        raise TypeError("path must be a string, got " + type(raw).__name__)
    text = raw.strip().replace("\\", "/")
    if not text:
        raise ValueError("path must be a non-blank string")
    if text.startswith("/") or (len(text) > 1 and text[1] == ":"):
        raise ValueError(f"path must be repository-relative: {raw!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"path must stay inside the repository: {raw!r}")
    return "/".join(parts)


# ---------------------------------------------------------------------------
# scanning


def _check_module(path: str, text: str) -> list[IsolationFinding]:
    try:
        tree = ast.parse(text, filename=path)
    except SyntaxError as exc:
        raise ValueError(f"{path}: cannot parse source: {exc.msg} (line {exc.lineno})") from exc
    aliases = _import_aliases(tree)
    findings: list[IsolationFinding] = []
    for node_id, function in _test_functions(path, tree):
        findings.extend(_check_test(path, node_id, function, aliases))
    return findings


def _import_aliases(tree: ast.Module) -> dict[str, str]:
    """Map each name bound by an import to the dotted name it refers to."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    root = alias.name.split(".")[0]
                    aliases[root] = root
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def _test_functions(path: str, tree: ast.Module) -> Iterator[tuple[str, _FunctionNode]]:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            yield f"{path}::{node.name}", node
        elif isinstance(node, ast.ClassDef) and _is_test_class(node):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test"):
                    yield f"{path}::{node.name}::{item.name}", item


def _is_test_class(node: ast.ClassDef) -> bool:
    if node.name.startswith("Test"):
        return True
    return any(_dotted_name(base, {}).endswith("TestCase") for base in node.bases)


def _check_test(
    path: str, node_id: str, function: _FunctionNode, aliases: dict[str, str]
) -> Iterator[IsolationFinding]:
    docstring = _docstring_node(function)
    for node in ast.walk(function):
        if node is docstring:
            continue
        hit = _classify(node, aliases)
        if hit is not None:
            rule, detail = hit
            yield IsolationFinding(path, node_id, rule, node.lineno, node.col_offset, detail)


def _docstring_node(function: _FunctionNode) -> ast.AST | None:
    if function.body:
        first = function.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
            if isinstance(first.value.value, str):
                return first.value
    return None


def _classify(node: ast.AST, aliases: dict[str, str]) -> tuple[str, str] | None:
    if isinstance(node, ast.Call):
        name = _dotted_name(node.func, aliases)
        module, _, leaf = name.rpartition(".")
        if leaf in _NETWORK_CALLS.get(module, frozenset()):
            return NETWORK, f"live network call `{name}`"
        if name in _SLEEP_CALLS and not _is_zero_sleep(node):
            return SLEEP, f"wall-clock sleep `{name}`"
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
        if _is_tmp_path(node.value):
            return TMP_PATH, f"hardcoded temporary path `{node.value}`"
    return None


def _dotted_name(node: ast.AST, aliases: dict[str, str]) -> str:
    """Return the import-resolved dotted name of ``node``, or ``""``."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ""
    parts.append(aliases.get(node.id, node.id))
    return ".".join(reversed(parts))


def _is_zero_sleep(node: ast.Call) -> bool:
    if len(node.args) != 1 or node.keywords:
        return False
    arg = node.args[0]
    return isinstance(arg, ast.Constant) and not isinstance(arg.value, bool) and arg.value == 0


def _is_tmp_path(value: str) -> bool:
    return any(value == root or value.startswith(root + "/") for root in _TMP_ROOTS)


# ---------------------------------------------------------------------------
# self-checks


def test_check_test_isolation_flags_each_rule() -> None:
    source = (
        "import time, requests\n"
        "def test_x():\n"
        "    time.sleep(1)\n"
        "    requests.get('u')\n"
        "    open('/tmp/x')\n"
    )
    rules = [f.rule for f in check_test_isolation({"tests/test_a.py": source})]
    assert rules == [SLEEP, NETWORK, TMP_PATH]


def test_check_test_isolation_clean_source() -> None:
    assert check_test_isolation({"tests/test_a.py": "def test_ok(tmp_path):\n    assert tmp_path\n"}) == []
