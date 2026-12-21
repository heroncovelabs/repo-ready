"""Flag network HTTP and subprocess calls inside serializable transactions.

A serializable database transaction may be retried by the database after a
serialization failure, so any external side effect placed inside its callback
can run more than once.  ``lint_external_effects`` takes a mapping of
``path -> source text`` and returns one :class:`ExternalEffectFinding` per
offending call.

Transaction boundaries
----------------------
A call is a *serializable transaction opener* when its callee name (the last
dotted segment) is one of ``transaction``, ``transact``, ``run_transaction``,
``run_in_transaction``, ``atomic`` or ``begin``, and any argument or keyword
value mentions serializable isolation (a string such as ``"serializable"`` or
``"SERIALIZABLE"``, or a name or attribute such as ``Isolation.SERIALIZABLE``).

Three shapes are recognised:

- ``with db.transaction(isolation="serializable"): ...`` -- the ``with`` body.
- ``db.run_in_transaction(callback, isolation="serializable")`` where
  ``callback`` is a lambda or the name of a function defined in the same file.
- ``@db.transaction(isolation="serializable")`` decorating a function.

Nested functions defined inside a callback are scanned too.

External effects
----------------
Callees are resolved through the file's import bindings (flow-insensitive).
Reported: ``requests``, ``httpx``, ``aiohttp`` and ``urllib3`` request
helpers, ``urllib.request.urlopen``, ``http.client`` connections,
``subprocess`` process launchers, ``os.system`` and ``os.popen``.

Positions are 1-based lines and 1-based columns.  Sources that fail to parse
yield a single ``parse-error`` finding.  Output is sorted by path, position
and rule id, so results are deterministic.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass

RULE_NETWORK = "network-in-serializable-tx"
RULE_SUBPROCESS = "subprocess-in-serializable-tx"
RULE_PARSE_ERROR = "parse-error"

_OPENER_NAMES = frozenset(
    {"transaction", "transact", "run_transaction", "run_in_transaction", "atomic", "begin"}
)

_HTTP_VERBS = ("get", "post", "put", "patch", "delete", "head", "options", "request")

_NETWORK_CALLS = frozenset(
    {f"requests.{v}" for v in _HTTP_VERBS}
    | {f"httpx.{v}" for v in _HTTP_VERBS}
    | {"httpx.stream", "requests.Session", "httpx.Client", "httpx.AsyncClient"}
    | {"aiohttp.request", "aiohttp.ClientSession"}
    | {"urllib3.request", "urllib3.PoolManager"}
    | {"urllib.request.urlopen", "urllib.request.urlretrieve"}
    | {"http.client.HTTPConnection", "http.client.HTTPSConnection"}
)

_SUBPROCESS_CALLS = frozenset(
    {
        "subprocess.run",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
        "subprocess.Popen",
        "subprocess.getoutput",
        "subprocess.getstatusoutput",
        "os.system",
        "os.popen",
    }
)

_FuncNode = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True, order=True)
class ExternalEffectFinding:
    """One external effect found inside a serializable transaction."""

    path: str
    line: int
    column: int
    rule: str
    call: str
    message: str


def _dotted(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _bindings(tree: ast.AST) -> dict[str, str]:
    """Map local names to the fully-qualified dotted names they import."""
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    out[alias.asname] = alias.name
                else:
                    root = alias.name.split(".")[0]
                    out[root] = root
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                if alias.name != "*":
                    out[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return out


def _resolve(func: ast.AST, bindings: Mapping[str, str]) -> str | None:
    name = _dotted(func)
    if name is None:
        return None
    head, _, rest = name.partition(".")
    target = bindings.get(head)
    if target is None:
        return None
    return f"{target}.{rest}" if rest else target


def _mentions_serializable(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        text: str | None = None
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            text = sub.value
        elif isinstance(sub, ast.Name):
            text = sub.id
        elif isinstance(sub, ast.Attribute):
            text = sub.attr
        if text is not None and text.replace(" ", "_").replace("-", "_").lower() == "serializable":
            return True
    return False


def _is_opener(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute):
        name = func.attr
    elif isinstance(func, ast.Name):
        name = func.id
    else:
        return False
    if name not in _OPENER_NAMES:
        return False
    values = list(node.args) + [kw.value for kw in node.keywords]
    return any(_mentions_serializable(v) for v in values)


def _collect_regions(tree: ast.AST) -> list[ast.AST]:
    """Return AST nodes whose subtrees are serializable transaction bodies."""
    functions: dict[str, list[_FuncNode]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.setdefault(node.name, []).append(node)

    regions: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            if any(_is_opener(item.context_expr) for item in node.items):
                regions.extend(node.body)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(_is_opener(d) for d in node.decorator_list):
                regions.extend(node.body)
        elif isinstance(node, ast.Call) and _is_opener(node):
            for arg in list(node.args) + [kw.value for kw in node.keywords]:
                if isinstance(arg, ast.Lambda):
                    regions.append(arg.body)
                elif isinstance(arg, ast.Name):
                    for fn in functions.get(arg.id, []):
                        regions.extend(fn.body)
    return regions


def lint_source(source: str, path: str = "<string>") -> list[ExternalEffectFinding]:
    """Lint one source text; see the module docstring for the rules."""
    if not isinstance(source, str):
        raise TypeError("source must be a str")
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return [
            ExternalEffectFinding(
                path=path,
                line=exc.lineno or 1,
                column=exc.offset or 1,
                rule=RULE_PARSE_ERROR,
                call="",
                message=f"could not parse source: {exc.msg}",
            )
        ]
    bindings = _bindings(tree)
    seen: set[tuple[int, int]] = set()
    findings: list[ExternalEffectFinding] = []
    for region in _collect_regions(tree):
        for node in ast.walk(region):
            if not isinstance(node, ast.Call):
                continue
            resolved = _resolve(node.func, bindings)
            if resolved is None:
                continue
            if resolved in _NETWORK_CALLS:
                rule, kind = RULE_NETWORK, "network HTTP call"
            elif resolved in _SUBPROCESS_CALLS:
                rule, kind = RULE_SUBPROCESS, "subprocess call"
            else:
                continue
            pos = (node.lineno, node.col_offset + 1)
            if pos in seen:
                continue
            seen.add(pos)
            findings.append(
                ExternalEffectFinding(
                    path=path,
                    line=pos[0],
                    column=pos[1],
                    rule=rule,
                    call=resolved,
                    message=(
                        f"{kind} `{resolved}` inside a serializable transaction "
                        "may run more than once on retry; move it outside the "
                        "transaction boundary"
                    ),
                )
            )
    return sorted(findings)


def lint_external_effects(sources: Mapping[str, str]) -> list[ExternalEffectFinding]:
    """Lint a mapping of ``path -> source text``; results are sorted."""
    if not isinstance(sources, Mapping):
        raise TypeError("sources must be a mapping of path to source text")
    out: list[ExternalEffectFinding] = []
    for path, source in sources.items():
        if not isinstance(path, str):
            raise TypeError("source paths must be str")
        out.extend(lint_source(source, path))
    return sorted(out)
