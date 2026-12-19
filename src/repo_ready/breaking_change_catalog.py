"""Catalog of major-version breaking API changes for Python/Node/TypeScript.

:func:`scan_breaking_changes` takes an in-memory ``{path: source_text}`` map
and checks every line against a fixed table of :class:`BreakingRule` regexes.
Each hit cites the exact ``path:line`` (and 1-based column) together with a
codemod hint and a safe remediation snippet.

Languages are chosen by file extension:

- ``python``: ``.py``, ``.pyi``
- ``node``: ``.js``, ``.jsx``, ``.mjs``, ``.cjs``
- ``typescript``: ``.ts``, ``.tsx``, ``.mts``, ``.cts``

Files with any other extension are ignored.  Matching is line based and
textual: lines whose first non-blank characters start a comment (``#`` for
Python; ``//``, ``/*`` or ``*`` for Node/TypeScript) are skipped, but string
literals and trailing comments are not parsed.  Output is sorted by path,
line, column and rule id, so scans are deterministic.  Only the Python
standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_RULES",
    "LANGUAGES",
    "BreakingHit",
    "BreakingRule",
    "group_hits_by_rule",
    "language_for_path",
    "scan_breaking_changes",
]

PYTHON = "python"
NODE = "node"
TYPESCRIPT = "typescript"
LANGUAGES = (PYTHON, NODE, TYPESCRIPT)
_JS_FAMILY = (NODE, TYPESCRIPT)

_EXTENSIONS = {
    ".py": PYTHON,
    ".pyi": PYTHON,
    ".js": NODE,
    ".jsx": NODE,
    ".mjs": NODE,
    ".cjs": NODE,
    ".ts": TYPESCRIPT,
    ".tsx": TYPESCRIPT,
    ".mts": TYPESCRIPT,
    ".cts": TYPESCRIPT,
}
_COMMENT_PREFIXES = {
    PYTHON: ("#",),
    NODE: ("//", "/*", "*"),
    TYPESCRIPT: ("//", "/*", "*"),
}
_ABC_NAMES = (
    "Mapping|MutableMapping|Sequence|MutableSequence|Iterable|Iterator|"
    "Callable|Set|MutableSet|Hashable|Sized|Container|Awaitable|Coroutine"
)


@dataclass(frozen=True)
class BreakingRule:
    """One breaking change: the regex to match and how to migrate."""

    rule_id: str
    languages: tuple[str, ...]
    pattern: str
    message: str
    codemod_hint: str
    remediation: str

    def applies_to(self, language: str) -> bool:
        return language in self.languages


@dataclass(frozen=True)
class BreakingHit:
    """One rule match at an exact source location (1-based line and column)."""

    path: str
    line: int
    column: int
    rule_id: str
    language: str
    match: str
    message: str
    codemod_hint: str
    remediation: str

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.line}"

    def to_dict(self) -> dict:
        return {**asdict(self), "citation": self.citation}


BREAKING_RULES: tuple[BreakingRule, ...] = (
    BreakingRule(
        "PY001", (PYTHON,),
        rf"\bcollections\.(?:{_ABC_NAMES})\b",
        "collections ABC aliases were removed in Python 3.10",
        "pyupgrade --py310-plus (rewrites collections.X to collections.abc.X)",
        "import collections.abc\nisinstance(value, collections.abc.Mapping)",
    ),
    BreakingRule(
        "PY002", (PYTHON,),
        rf"^\s*from\s+collections\s+import\s+[^#]*\b(?:{_ABC_NAMES})\b",
        "importing ABCs from collections fails since Python 3.10",
        "pyupgrade --py310-plus",
        "from collections.abc import Mapping",
    ),
    BreakingRule(
        "PY003", (PYTHON,),
        r"\basyncio\.coroutine\b",
        "@asyncio.coroutine was removed in Python 3.11",
        "replace the decorator with 'async def' and 'yield from' with 'await'",
        "async def handler():\n    await asyncio.sleep(0)",
    ),
    BreakingRule(
        "PY004", (PYTHON,),
        r"\basyncio\.async\s*\(",
        "asyncio.async() was removed (async is a keyword since Python 3.7)",
        "sed -i 's/asyncio\\.async(/asyncio.ensure_future(/'",
        "task = asyncio.ensure_future(coro)",
    ),
    BreakingRule(
        "PY005", (PYTHON,),
        r"\binspect\.getargspec\s*\(",
        "inspect.getargspec() was removed in Python 3.11",
        "replace with inspect.signature() or inspect.getfullargspec()",
        "params = inspect.signature(func).parameters",
    ),
    BreakingRule(
        "PY101", (PYTHON,),
        r"@(?:pydantic\.)?validator\s*\(",
        "Pydantic v1 @validator is removed in Pydantic v2",
        "bump-pydantic (pip install bump-pydantic && bump-pydantic src)",
        "@field_validator('name')\n@classmethod\ndef check_name(cls, value):\n    return value",
    ),
    BreakingRule(
        "PY102", (PYTHON,),
        r"@(?:pydantic\.)?root_validator\b",
        "Pydantic v1 @root_validator is removed in Pydantic v2",
        "bump-pydantic src",
        "@model_validator(mode='after')\ndef check_model(self):\n    return self",
    ),
    BreakingRule(
        "PY103", (PYTHON,),
        r"\.parse_obj\s*\(",
        "Model.parse_obj() is deprecated in Pydantic v2",
        "bump-pydantic src",
        "instance = Model.model_validate(data)",
    ),
    BreakingRule(
        "JS001", _JS_FAMILY,
        r"\burl\.parse\s*\(",
        "url.parse() is deprecated in favour of the WHATWG URL API",
        "replace url.parse(input) with new URL(input, base)",
        "const parsed = new URL(input, 'http://localhost');",
    ),
    BreakingRule(
        "JS002", _JS_FAMILY,
        r"(?<![\w$.])(?:new\s+)?Buffer\s*\(",
        "the Buffer() constructor is deprecated (DEP0005) and unsafe",
        "replace with Buffer.from(), Buffer.alloc() or Buffer.allocUnsafe()",
        "const buf = Buffer.from(data);\nconst zeroed = Buffer.alloc(size);",
    ),
    BreakingRule(
        "JS003", _JS_FAMILY,
        r"\butil\.isArray\s*\(",
        "util.isArray() was removed in Node.js 23",
        "replace util.isArray(x) with Array.isArray(x)",
        "if (Array.isArray(value)) {",
    ),
    BreakingRule(
        "JS004", _JS_FAMILY,
        r"\bfs\.exists\s*\(",
        "fs.exists() is deprecated (DEP0034)",
        "replace with fs.existsSync() or fs.promises.access()",
        "const present = fs.existsSync(path);",
    ),
    BreakingRule(
        "JS101", _JS_FAMILY,
        r"\bReact\.createClass\s*\(",
        "React.createClass was removed in React 16",
        "npx react-codemod class",
        "class Widget extends React.Component {\n  render() { return null; }\n}",
    ),
    BreakingRule(
        "JS102", _JS_FAMILY,
        r"\bReactDOM\.render\s*\(",
        "ReactDOM.render was removed in React 19",
        "npx codemod react/19/replace-reactdom-render",
        "import { createRoot } from 'react-dom/client';\n"
        "createRoot(container).render(<App />);",
    ),
    BreakingRule(
        "JS103", _JS_FAMILY,
        r"(?<![\w$])(?:componentWillMount|componentWillReceiveProps|componentWillUpdate)\b",
        "legacy React lifecycles require the UNSAFE_ prefix since React 17",
        "npx react-codemod rename-unsafe-lifecycles",
        "componentDidMount() {\n  // move side effects here\n}",
    ),
    BreakingRule(
        "TS001", (TYPESCRIPT,),
        r"^\s*(?:export\s+)?(?:declare\s+)?module\s+[A-Za-z_$][\w$.]*\s*\{",
        "the 'module' keyword for namespaces is deprecated in TypeScript 5",
        "replace 'module Name {' with 'namespace Name {'",
        "namespace Shapes {\n  export const sides = 4;\n}",
    ),
)


def language_for_path(path: str) -> str | None:
    """Return the language scanned for ``path``, or ``None`` when unsupported."""
    name = path.rsplit("/", 1)[-1]
    dot = name.rfind(".")
    if dot <= 0:
        return None
    return _EXTENSIONS.get(name[dot:].lower())


def _sort_key(hit: BreakingHit) -> tuple:
    return (hit.path, hit.line, hit.column, hit.rule_id)


def scan_breaking_changes(
    file_map: Mapping[str, str],
    *,
    rules: Iterable[BreakingRule] | None = None,
) -> list[BreakingHit]:
    """Scan ``{path: source_text}`` for breaking API changes.

    Args:
        file_map: Source text keyed by repository-relative path.
        rules: Rules to apply; defaults to :data:`BREAKING_RULES`.  Raises
            ``re.error`` when a rule pattern is not a valid regex.

    Returns:
        Every hit, sorted by path, line, column and rule id.
    """
    active = tuple(BREAKING_RULES if rules is None else rules)
    compiled = [(rule, re.compile(rule.pattern)) for rule in active]
    hits: list[BreakingHit] = []
    for path, text in file_map.items():
        language = language_for_path(path)
        if language is None:
            continue
        file_rules = [(rule, regex) for rule, regex in compiled if rule.applies_to(language)]
        if not file_rules:
            continue
        comment_prefixes = _COMMENT_PREFIXES[language]
        for line_no, line in enumerate(text.splitlines(), start=1):
            if line.lstrip().startswith(comment_prefixes):
                continue
            for rule, regex in file_rules:
                for match in regex.finditer(line):
                    hits.append(
                        BreakingHit(
                            path=path,
                            line=line_no,
                            column=match.start() + 1,
                            rule_id=rule.rule_id,
                            language=language,
                            match=match.group(0).strip(),
                            message=rule.message,
                            codemod_hint=rule.codemod_hint,
                            remediation=rule.remediation,
                        )
                    )
    return sorted(hits, key=_sort_key)


def group_hits_by_rule(hits: Iterable[BreakingHit]) -> dict[str, list[BreakingHit]]:
    """Group ``hits`` by rule id; keys and each group's hits are sorted."""
    groups: dict[str, list[BreakingHit]] = {}
    for hit in sorted(hits, key=_sort_key):
        groups.setdefault(hit.rule_id, []).append(hit)
    return dict(sorted(groups.items()))
