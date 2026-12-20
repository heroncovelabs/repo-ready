"""Audit how effectively GitHub Actions workflows use dependency caches.

Pure standard library.  :func:`audit_ci_cache_effectiveness` accepts a single
workflow or an iterable of workflows.  A workflow is either a mapping
``{"name": "ci.yml", "content": "<workflow YAML>"}`` (``text``, ``yaml`` and
``source`` are accepted in place of ``content``, and ``path`` and ``file`` in
place of ``name``) or a bare workflow YAML string, named ``"workflow-1"``,
``"workflow-2"``, ... in the order given.  A mapping of workflow names to
YAML text (``{"ci.yml": "<workflow YAML>"}``) is accepted as a collection of
named workflows.  Each workflow is read with a small YAML-subset parser --
indentation-based mappings and sequences, quoted and plain scalars, block
scalars and comments -- so no YAML dependency is needed.  Only the ``jobs:``
block is interpreted.

Cache steps are ``actions/cache`` (a save unless ``with.action`` is
``restore``), ``actions/cache/save`` and ``actions/cache/restore``, written
with or without a version such as ``@v4``.  A non-empty ``cache:`` input on a
setup action (``actions/setup-python``, ``actions/setup-node``,
``actions/setup-java``, ``actions/setup-go``, ``actions/setup-ruby``) also
restores a cache.  Five problems are reported, one :class:`CacheFinding`
each:

``missing_cache_key`` (error)
    A cache step without a usable key.  A save step needs a non-empty
    ``key``; a restore step needs a non-empty ``key`` and a non-empty
    ``path``.  A key made only of a GitHub expression
    (``${{ hashFiles('**/package-lock.json') }}``) counts as present,
    because the expression supplies the value at run time.  Attached to
    the step's line.
``restore_without_save`` (warning)
    A restore step whose ``key`` no save step in the same job writes.  A
    restore key matches a save when it equals the save's ``key``, is one of
    the save's ``restore-keys`` prefixes, or is a literal prefix of the
    save's ``key`` (a restore keyed ``linux-npm-`` falls back to any cache
    saved under that prefix).  Saves are matched within the job because a
    save in another job cannot be restored here.  One finding is reported
    per job and missing key, attached to the job's first save step, or to
    the job line when the job never saves.
``overly_broad_cache_paths`` (error)
    A cache step whose ``path`` includes the repository root (``.``,
    ``./``, ``${{ github.workspace }}``), the home directory (``~``, ``~/``,
    ``${{ env.HOME }}``, ``/home/<user>``, ``/Users/<user>``, ``/root``), a
    whole CI workspace (``/home/<user>/work``, ``/home/<user>/work/<repo>``,
    ``/github/workspace``), a filesystem root (``/``, ``C:/``), or a whole
    heavy build-output directory (``node_modules``, ``.venv``, ``venv``,
    ``dist``, ``build``, ``target``, ``.tox``, ``.nox``,
    ``__pycache__``) at any depth.  A narrowed path such as ``~/.npm`` is
    fine, and so are more generous directories that are not known caches
    (``~/.cache``, ``packages``).  GitHub expressions are replaced by a
    placeholder before the path is judged.  One finding is reported per
    step, listing every broad path.
``excessive_cache_paths`` (warning)
    A cache step that lists more than :data:`MAX_CACHE_PATHS` paths, or the
    same path twice.  Attached to the step's ``path`` input.
``missing_cache_restore`` (warning)
    A job that runs dependency work (``npm ci``, ``pip install``,
    ``cargo build``, ``go test``, ...) while no restore step has run before
    its first such command.  When the workflow restores a cache somewhere
    else, each such job is reported at its first install step; a workflow
    that restores no cache anywhere is reported once, on its ``name:`` line
    (or line 1 when it has none).

Findings depend only on workflow contents: they are sorted by workflow name,
line, :data:`RULES` order and message, and each workflow scores 100 minus
:data:`DEFAULT_THRESHOLDS` points per finding, never below 0.  The report's
score is the mean over workflows rounded to one decimal (100.0 with no
workflows), graded ``A`` at 90, ``B`` at 80, ``C`` at 70, ``D`` at 60 and
``F`` below that.  ``ok`` is true only when no finding was reported.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_THRESHOLDS",
    "MAX_CACHE_PATHS",
    "RULES",
    "SEVERITIES",
    "CacheAuditReport",
    "CacheFinding",
    "auditCiCacheEffectiveness",
    "audit_ci_cache_effectiveness",
    "letter_grade",
]

#: Rule identifiers, in the order findings on the same line are reported.
RULES = (
    "missing_cache_key",
    "restore_without_save",
    "overly_broad_cache_paths",
    "excessive_cache_paths",
    "missing_cache_restore",
)
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

#: Finding severities, most severe first.
SEVERITIES = ("error", "warning")

#: Points taken off a workflow's score of 100 for each finding, by rule.
DEFAULT_THRESHOLDS: dict[str, int] = {
    "missing_cache_key": 25,
    "restore_without_save": 15,
    "overly_broad_cache_paths": 20,
    "excessive_cache_paths": 10,
    "missing_cache_restore": 15,
}

#: Most ``path`` lines a cache step may list before the list is excessive.
MAX_CACHE_PATHS = 4

_SAVE_ACTION = "actions/cache/save"
_RESTORE_ACTION = "actions/cache/restore"
_PLAIN_ACTION = "actions/cache"
_CACHE_ACTIONS = frozenset({_SAVE_ACTION, _RESTORE_ACTION, _PLAIN_ACTION})

#: Setup actions whose ``cache:`` input delegates caching to the action.
_CACHE_INPUT_ACTIONS = frozenset(
    {
        "actions/setup-python",
        "actions/setup-node",
        "actions/setup-java",
        "actions/setup-go",
        "actions/setup-ruby",
    }
)

#: Whole directory names too heavy to cache as one entry.
_BROAD_DIRS = frozenset(
    {"node_modules", ".venv", "venv", "dist", "build", "target", ".tox", ".nox", "__pycache__"}
)
#: A ``${{ ... }}`` expression, however its whitespace is laid out.
_EXPRESSION_RE = re.compile(r"\$\{\{.*?\}\}")
#: A scalar that starts a flow collection, alias or tag: never a mapping key.
_FLOW_START = ("[", "{", "&", "*", "!", "?")

#: Commands that install dependencies or build the project.
_DEPENDENCY_PATTERNS = (
    re.compile(r"\bnpm\s+(?:ci|install|i)\b"),
    re.compile(r"\byarn\s+(?:install|add)?\b"),
    re.compile(r"\bpnpm\s+(?:install|i)\b"),
    re.compile(r"\bpip3?\s+install\b"),
    re.compile(r"\bpython3?\s+-m\s+pip\s+install\b"),
    re.compile(r"\bpoetry\s+install\b"),
    re.compile(r"\buv\s+(?:pip\s+)?(?:sync|install)\b"),
    re.compile(r"\bbundle\s+(?:install|exec)\b"),
    re.compile(r"\bcargo\s+(?:fetch|build|test|check|clippy)\b"),
    re.compile(r"\bgo\s+(?:build|test|mod\s+download|get)\b"),
    re.compile(r"\bcomposer\s+install\b"),
    re.compile(r"\b(?:mvn|gradle|gradlew)\b"),
    re.compile(r"\bdotnet\s+(?:restore|build|test)\b"),
    re.compile(r"\bconda\s+env\s+(?:create|update)\b"),
)


@dataclass(frozen=True)
class CacheFinding:
    """One cache-effectiveness problem found in a workflow.

    ``workflow`` is the workflow's name, ``job`` the job id (empty when the
    finding covers no single job) and ``step`` the step name (empty when the
    finding sits on a job or workflow line).  ``line`` is the 1-based line of
    the step, job or workflow header the finding is reported on.  ``rule`` is
    one of :data:`RULES`, ``severity`` one of :data:`SEVERITIES` and
    ``message`` a human-readable description.
    """

    workflow: str
    job: str
    step: str
    line: int
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "workflow": self.workflow,
            "job": self.job,
            "step": self.step,
            "line": self.line,
            "rule": self.rule,
            "severity": self.severity,
            "message": self.message,
        }


@dataclass(frozen=True)
class CacheAuditReport:
    """Outcome of :func:`audit_ci_cache_effectiveness`.

    ``findings`` are sorted by workflow name, line, rule and message;
    ``workflow_scores`` holds ``(name, score)`` per workflow in name order.
    """

    findings: tuple[CacheFinding, ...]
    workflow_scores: tuple[tuple[str, float], ...]
    workflows_checked: int

    @property
    def ok(self) -> bool:
        """``True`` when no finding was reported."""
        return not self.findings

    @property
    def score(self) -> float:
        """Mean workflow score rounded to one decimal (``100.0`` with no workflows)."""
        if not self.workflow_scores:
            return 100.0
        return round(sum(score for _, score in self.workflow_scores) / len(self.workflow_scores), 1)

    @property
    def grade(self) -> str:
        """Letter grade A-F for :attr:`score`."""
        return letter_grade(self.score)

    @property
    def totals(self) -> dict[str, int]:
        """Number of findings per rule, in :data:`RULES` order."""
        return {rule: sum(f.rule == rule for f in self.findings) for rule in RULES}

    @property
    def severity_totals(self) -> dict[str, int]:
        """Number of findings per severity, in :data:`SEVERITIES` order."""
        return {severity: sum(f.severity == severity for f in self.findings) for severity in SEVERITIES}

    def for_workflow(self, name: str) -> tuple[CacheFinding, ...]:
        """Findings for the workflow called ``name``, in report order."""
        return tuple(f for f in self.findings if f.workflow == name)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "ok": self.ok,
            "score": self.score,
            "grade": self.grade,
            "workflows_checked": self.workflows_checked,
            "workflow_scores": dict(self.workflow_scores),
            "totals": self.totals,
            "severity_totals": self.severity_totals,
            "findings": [finding.to_dict() for finding in self.findings],
        }


@dataclass(frozen=True)
class _RawLine:
    """One non-blank, comment-free line: its indentation, ``-`` marker and text."""

    lineno: int
    indent: int
    marker: bool
    text: str


@dataclass
class _Node:
    """One block node: a mapping key or sequence item, with its nested children.

    ``key`` is ``None`` for a sequence item that is a bare scalar.  ``value``
    is the scalar on the key's line, the folded text of a block scalar, or
    the empty string when the key opens a block.
    """

    lineno: int
    key: str | None
    value: str
    children: list["_Node"]


@dataclass
class _Step:
    """One job step with the inputs the checks need."""

    lineno: int
    name: str
    uses: str
    with_: dict[str, tuple[int, str]]
    run: list[str]

    @property
    def action_name(self) -> str:
        return self.uses.partition("@")[0].strip().rstrip("/").lower()

    @property
    def label(self) -> str:
        """Step name for messages: ``name:``, else the action, else ``run``."""
        if self.name:
            return self.name
        if self.uses:
            return self.uses
        return "run"

    def input(self, key: str) -> str:
        """Trimmed value of the ``with:`` input ``key``, or ``""``."""
        return self.with_.get(key, (0, ""))[1].strip()

    @property
    def is_cache_step(self) -> bool:
        return bool(self.uses) and self.action_name in _CACHE_ACTIONS

    @property
    def is_cache_save(self) -> bool:
        if not self.is_cache_step:
            return False
        if self.action_name == _SAVE_ACTION:
            return True
        return self.action_name == _PLAIN_ACTION and self.input("action").lower() != "restore"

    @property
    def is_cache_restore(self) -> bool:
        if not self.is_cache_step:
            return False
        if self.action_name == _RESTORE_ACTION:
            return True
        return self.action_name == _PLAIN_ACTION and self.input("action").lower() == "restore"

    @property
    def caches_through_input(self) -> bool:
        return self.action_name in _CACHE_INPUT_ACTIONS and bool(self.input("cache"))

    @property
    def is_restore(self) -> bool:
        return self.is_cache_restore or self.caches_through_input

    @property
    def runs_dependency_work(self) -> bool:
        if not self.run:
            return False
        text = "\n".join(self.run)
        return any(pattern.search(text) for pattern in _DEPENDENCY_PATTERNS)


@dataclass(frozen=True)
class _Workflow:
    """A parsed workflow: its header line and ``(job id, line, steps)`` jobs."""

    header_line: int
    jobs: tuple[tuple[str, int, tuple[_Step, ...]], ...]


def _strip_comment(line: str) -> str:
    """Remove a ``#`` comment that is not inside a quoted string."""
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


def _unquote(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text


def _split_key(text: str) -> tuple[str, str] | None:
    """Split ``key: value`` at the first colon outside quotes.

    Returns ``None`` when ``text`` is not a mapping entry (a bare scalar, a
    flow collection, or text without a ``:`` followed by a space or the end).
    """
    if not text or text[0] in _FLOW_START:
        return None
    quote = None
    for index, char in enumerate(text):
        if quote:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == ":" and (index + 1 == len(text) or text[index + 1].isspace()):
            key = _unquote(text[:index])
            if not key:
                return None
            return key, text[index + 1 :].strip()
    return None


def _raw_lines(content: str) -> list[_RawLine]:
    """Split ``content`` into non-blank, comment-free lines.

    A leading ``- `` sequence marker is kept apart from the text it opens,
    so a mapping item's remaining keys can be attached to the same step.
    """
    raw_lines: list[_RawLine] = []
    for lineno, raw in enumerate(content.splitlines(), start=1):
        stripped = _strip_comment(raw).strip()
        if not stripped or stripped in ("---", "..."):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if stripped == "-":
            raw_lines.append(_RawLine(lineno, indent, True, ""))
        elif stripped.startswith("- "):
            rest = stripped[1:].lstrip(" ")
            raw_lines.append(_RawLine(lineno, indent + len(stripped) - len(rest), True, rest))
        else:
            raw_lines.append(_RawLine(lineno, indent, False, stripped))
    return raw_lines


def _parse_block(lines: list[_RawLine], start: int, indent: int) -> tuple[list[_Node], int]:
    """Parse the mapping block at ``indent`` starting at ``lines[start]``."""
    nodes: list[_Node] = []
    index = start
    while index < len(lines):
        line = lines[index]
        if line.indent < indent or (line.indent == indent and line.marker):
            break
        if line.indent > indent:
            index += 1
            continue
        pair = _split_key(line.text)
        if pair is None:
            index += 1
            continue
        key, value = pair
        index += 1
        children: list[_Node] = []
        if value[:1] in ("|", ">"):
            value, index = _block_scalar(lines, index, indent)
        elif not value and index < len(lines) and _nested(lines[index], indent):
            children, index = _parse_children(lines, index, indent)
        nodes.append(_Node(line.lineno, key, _unquote(value), children))
    return nodes, index


def _nested(line: _RawLine, parent_indent: int) -> bool:
    """Whether ``line`` starts a block nested under a key at ``parent_indent``."""
    return line.indent >= parent_indent if line.marker else line.indent > parent_indent


def _parse_children(lines: list[_RawLine], start: int, parent_indent: int) -> tuple[list[_Node], int]:
    """Parse the block nested under a key at ``parent_indent``.

    A sequence begins when the first nested line carries a ``-`` marker: each
    item is that line plus the lines at its column and deeper, so the item's
    other mapping keys stay part of the item.  A block with no marker is a
    mapping.
    """
    first = lines[start]
    if not first.marker:
        return _parse_block(lines, start, first.indent)
    item_indent = first.indent
    nodes: list[_Node] = []
    index = start
    while index < len(lines):
        line = lines[index]
        if not line.marker or line.indent != item_indent:
            break
        end = index + 1
        while end < len(lines):
            if lines[end].marker and lines[end].indent == item_indent:
                break
            if lines[end].indent < item_indent:
                break
            end += 1
        nodes.append(_build_item(line, lines[index:end]))
        index = end
    return nodes, index


def _build_item(marker: _RawLine, item: list[_RawLine]) -> _Node:
    """Build a sequence-item node from its marker line and nested lines."""
    pair = _split_key(marker.text)
    if pair is None:
        children: list[_Node] = []
        index = 1
        if index < len(item) and _nested(item[index], marker.indent):
            children, index = _parse_children(item, index, marker.indent)
        return _Node(marker.lineno, None, _unquote(marker.text), children)
    key, value = pair
    index = 1
    children: list[_Node] = []
    if value[:1] in ("|", ">"):
        parts: list[str] = []
        while index < len(item) and item[index].indent > item[0].indent:
            parts.append(item[index].text)
            index += 1
        value = "\n".join(parts)
    elif not value and index < len(item) and _nested(item[index], item[0].indent):
        children, index = _parse_children(item, index, item[0].indent)
    while index < len(item):
        entry = item[index]
        entry_pair = _split_key(entry.text)
        if entry_pair is None:
            index += 1
            continue
        entry_key, entry_value = entry_pair
        index += 1
        entry_children: list[_Node] = []
        if entry_value[:1] in ("|", ">"):
            parts = []
            while index < len(item) and item[index].indent > entry.indent:
                parts.append(item[index].text)
                index += 1
            entry_value = "\n".join(parts)
        elif not entry_value and index < len(item) and item[index].indent > entry.indent:
            entry_children, index = _parse_block(item, index, item[index].indent)
        children.append(_Node(entry.lineno, entry_key, _unquote(entry_value), entry_children))
    return _Node(marker.lineno, key, _unquote(value), children)


def _block_scalar(lines: list[_RawLine], start: int, parent_indent: int) -> tuple[str, int]:
    """Fold the body after a ``|`` or ``>`` key into newline-joined text."""
    parts: list[str] = []
    index = start
    while index < len(lines) and lines[index].indent > parent_indent:
        line = lines[index]
        parts.append(("- " if line.marker else "") + line.text)
        index += 1
    return "\n".join(parts), index


def _parse(content: str) -> list[_Node]:
    """Return the top-level nodes of a workflow document."""
    lines = _raw_lines(content)
    if not lines:
        return []
    nodes, _ = _parse_block(lines, 0, min(line.indent for line in lines))
    return nodes


def _fold_scalar(node: _Node) -> str:
    """Value of a scalar input: its inline text plus nested block text.

    A flow sequence (``[a, b]``) becomes one item per line, so a ``path``
    given in flow style splits like a block sequence does.
    """
    text = node.value
    if text.startswith("[") and text.endswith("]"):
        return "\n".join(_unquote(item) for item in _split_flow_sequence(text))
    if node.children:
        nested = [child.value for child in node.children if child.key is None]
        return "\n".join([text, *nested]).strip()
    return text


def _split_flow_sequence(text: str) -> list[str]:
    """Split ``[a, b, "c, d"]`` into its top-level items, stripped."""
    inner = text[1:-1]
    items: list[str] = []
    quote = None
    current: list[str] = []
    depth = 0
    for char in inner:
        if quote:
            current.append(char)
            if char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        if char == "," and depth == 0:
            items.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    if current:
        items.append("".join(current).strip())
    return [item for item in items if item]


def _split_flow_mapping(text: str) -> dict[str, str]:
    """Split ``{key: value, other: "x, y"}`` into its entries, values unquoted."""
    inner = text[1:-1]
    entries: dict[str, str] = {}
    for item in _split_flow_sequence("[" + inner + "]"):
        pair = _split_key(item)
        if pair is not None:
            entries[pair[0]] = _unquote(pair[1])
    return entries


def _mapping_entries(node: _Node) -> dict[str, _Node]:
    """A sequence item's mapping keys: the item's own key, then its children."""
    entries: dict[str, _Node] = {}
    if node.key is not None:
        entries[node.key] = node
    for child in node.children:
        if child.key is not None and child.key not in entries:
            entries[child.key] = child
    return entries


def _build_step(node: _Node) -> _Step:
    """Build a :class:`_Step` from a sequence item node."""
    mapping = _mapping_entries(node)
    with_: dict[str, tuple[int, str]] = {}
    with_node = mapping.get("with")
    if with_node is not None:
        if with_node.value.startswith("{") and with_node.value.endswith("}"):
            for key, value in _split_flow_mapping(with_node.value).items():
                with_[key] = (with_node.lineno, value)
        else:
            for child in with_node.children:
                if child.key is not None and child.key not in with_:
                    with_[child.key] = (child.lineno, _fold_scalar(child))
    uses = mapping.get("uses")
    name = mapping.get("name")
    run = mapping.get("run")
    return _Step(
        lineno=node.lineno,
        name=_unquote(name.value) if name is not None else "",
        uses=_unquote(uses.value) if uses is not None else "",
        with_=with_,
        run=[_fold_scalar(run)] if run is not None and _fold_scalar(run) else [],
    )


def _parse_workflow(content: str) -> _Workflow:
    """Parse ``content`` into a :class:`_Workflow`."""
    nodes = _parse(content)
    top: dict[str, _Node] = {}
    for node in nodes:
        if node.key is not None and node.key not in top:
            top[node.key] = node
    header_line = top["name"].lineno if "name" in top else 1
    jobs: list[tuple[str, int, tuple[_Step, ...]]] = []
    jobs_node = top.get("jobs")
    if jobs_node is not None:
        for job_node in jobs_node.children:
            if job_node.key is None:
                continue
            steps: tuple[_Step, ...] = ()
            for child in job_node.children:
                if child.key == "steps":
                    steps = tuple(_build_step(item) for item in child.children)
                    break
            jobs.append((job_node.key, job_node.lineno, steps))
    return _Workflow(header_line, tuple(jobs))


def _cache_paths(step: _Step) -> list[str]:
    return [line.strip() for line in step.input("path").splitlines() if line.strip()]


def _normalise_path(path: str) -> str:
    text = path.strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    text = re.sub(r"/{2,}", "/", text)
    return text.rstrip("/") or text


def _broad_path_reason(path: str) -> str | None:
    """Return why one cache ``path`` entry is too broad, else ``None``."""
    text = path.strip()
    if not text:
        return None
    raw = text.replace("\\", "/")
    lowered_raw = raw.lower()
    if raw in ("/", "/*", "/**", "\\", "//") or raw.rstrip("/") in ("", "/"):
        return "a filesystem root"
    if lowered_raw in ("c:/", "c:\\", "c:"):
        return "a filesystem root"
    collapsed = re.sub(r"/{2,}", "/", raw)
    if len(collapsed) > 1:
        collapsed = collapsed.rstrip("/")
    lowered = collapsed.lower()
    if lowered in ("${{ github.workspace }}", "${{github.workspace}}", "/github/workspace"):
        return "a whole workspace or home directory"
    if lowered in ("${{ env.home }}", "${{env.home}}", "$home", "~"):
        return "a whole workspace or home directory"
    if collapsed.startswith("~/") and collapsed[2:].strip("*") == "":
        return "a whole workspace or home directory"
    substituted = _EXPRESSION_RE.sub("expr", collapsed)
    if substituted == ".":
        return "a whole workspace or home directory"
    if substituted == "expr" and ("workspace" in lowered or "home" in lowered):
        return "a whole workspace or home directory"
    parts = [part for part in substituted.split("/") if part and part != "."]
    if not parts:
        return "a whole workspace or home directory"
    if _is_whole_home(parts):
        return "a whole workspace or home directory"
    if any(part.lower() in _BROAD_DIRS for part in parts):
        return "a whole build-output or dependency directory"
    return None


def _is_whole_home(parts: list[str]) -> bool:
    """Whether path ``parts`` name a whole home or CI workspace directory."""
    lowered = [part.lower() for part in parts]
    if lowered == ["root"]:
        return True
    if lowered[0] in ("home", "users"):
        if len(lowered) == 2:
            return True
        if len(lowered) >= 3 and lowered[2] in ("runner", "work", "workspace"):
            # ``/home/runner``, ``/home/runner/work`` and
            # ``/home/runner/work/<repo>`` are all whole workspaces.
            return len(lowered) <= 4
    if lowered in (["var", "jenkins"], ["var", "lib", "jenkins"]):
        return True
    return lowered == ["github", "workspace"]


def _check_cache_step(workflow: str, job_id: str, step: _Step) -> list[CacheFinding]:
    """Report a missing key, overly broad paths and excessive paths on one cache step."""
    findings: list[CacheFinding] = []
    if not step.is_cache_step:
        return findings
    if step.is_cache_save and not step.input("key"):
        findings.append(
            CacheFinding(
                workflow,
                job_id,
                step.label,
                step.lineno,
                "missing_cache_key",
                "error",
                f"cache save step '{step.label}' has no key",
            )
        )
    if step.is_cache_restore:
        missing = [name for name in ("key", "path") if not step.input(name)]
        if missing:
            findings.append(
                CacheFinding(
                    workflow,
                    job_id,
                    step.label,
                    step.lineno,
                    "missing_cache_key",
                    "error",
                    f"cache restore step '{step.label}' has no {' and no '.join(missing)}",
                )
            )

    paths = _cache_paths(step)
    path_line = step.with_.get("path", (step.lineno, ""))[0]
    broad = [(path, reason) for path in paths if (reason := _broad_path_reason(path))]
    if broad:
        listed = ", ".join(f"{path} ({reason})" for path, reason in broad)
        findings.append(
            CacheFinding(
                workflow,
                job_id,
                step.label,
                path_line,
                "overly_broad_cache_paths",
                "error",
                f"cache step '{step.label}' caches too broadly: {listed}",
            )
        )
    if len(paths) > MAX_CACHE_PATHS:
        findings.append(
            CacheFinding(
                workflow,
                job_id,
                step.label,
                path_line,
                "excessive_cache_paths",
                "warning",
                f"cache step '{step.label}' lists {len(paths)} paths, more than {MAX_CACHE_PATHS}",
            )
        )
    normalised = [_normalise_path(path) for path in paths]
    duplicates = sorted({path for path in normalised if normalised.count(path) > 1})
    if duplicates:
        findings.append(
            CacheFinding(
                workflow,
                job_id,
                step.label,
                path_line,
                "excessive_cache_paths",
                "warning",
                f"cache step '{step.label}' lists the same path more than once: {', '.join(duplicates)}",
            )
        )
    return findings


def _save_keys(step: _Step) -> tuple[str, tuple[str, ...]]:
    """Return a save step's ``(key, restore-keys)``."""
    restore_keys = tuple(
        part.strip() for part in step.input("restore-keys").splitlines() if part.strip()
    )
    return step.input("key"), restore_keys


def _restore_matches(restore_key: str, save_key: str, restore_keys: tuple[str, ...]) -> bool:
    """Whether a restore looking for ``restore_key`` can hit a save keyed ``save_key``.

    The keys are equal, the restore key is one of the save's fallback
    prefixes, or the restore key is a literal prefix of the save key.
    """
    if restore_key == save_key:
        return True
    if restore_key in restore_keys:
        return True
    return save_key.startswith(restore_key)


def _check_restore_without_save(
    workflow: str, job_id: str, job_line: int, steps: tuple[_Step, ...]
) -> list[CacheFinding]:
    """Report restores whose key no save in the same job writes.

    The finding is attached to the job's first save step, or to the job's
    own line when the job never saves anything.
    """
    saves = [step for step in steps if step.is_cache_save]
    saved: list[tuple[str, tuple[str, ...]]] = []
    for step in saves:
        key, restore_keys = _save_keys(step)
        if key:
            saved.append((key, restore_keys))
    first_save = saves[0] if saves else None
    anchor_line = first_save.lineno if first_save is not None else job_line
    anchor_step = first_save.label if first_save is not None else ""
    findings: list[CacheFinding] = []
    reported: set[str] = set()
    for step in steps:
        if not step.is_cache_restore:
            continue
        restore_key = step.input("key")
        if not restore_key or restore_key in reported:
            continue
        if any(_restore_matches(restore_key, save_key, restore_keys) for save_key, restore_keys in saved):
            continue
        reported.add(restore_key)
        findings.append(
            CacheFinding(
                workflow,
                job_id,
                anchor_step,
                anchor_line,
                "restore_without_save",
                "warning",
                f"cache restore '{step.label}' looks for key '{restore_key}', "
                f"but no save in job '{job_id}' writes a matching key",
            )
        )
    return findings


def _check_missing_restore(workflow: str, job_id: str, steps: tuple[_Step, ...]) -> CacheFinding | None:
    """Report a job whose first dependency command runs without a prior restore."""
    install_index = next((i for i, step in enumerate(steps) if step.runs_dependency_work), None)
    if install_index is None:
        return None
    install = steps[install_index]
    if any(step.is_restore for step in steps[:install_index]):
        return None
    return CacheFinding(
        workflow,
        job_id,
        install.label,
        install.lineno,
        "missing_cache_restore",
        "warning",
        f"job '{job_id}' runs '{install.label}' without restoring a cache first",
    )


def _audit_workflow(name: str, content: str) -> list[CacheFinding]:
    workflow = _parse_workflow(content)
    findings: list[CacheFinding] = []
    missing_restore: list[CacheFinding] = []
    for job_id, job_line, steps in workflow.jobs:
        for step in steps:
            findings.extend(_check_cache_step(name, job_id, step))
        findings.extend(_check_restore_without_save(name, job_id, job_line, steps))
        finding = _check_missing_restore(name, job_id, steps)
        if finding is not None:
            missing_restore.append(finding)
    if not missing_restore:
        return findings
    if any(step.is_restore for _, _, steps in workflow.jobs for step in steps):
        findings.extend(missing_restore)
    else:
        # A workflow that restores nothing is reported once, not once per job.
        first = min(missing_restore, key=lambda f: f.line)
        findings.append(
            CacheFinding(
                name,
                first.job,
                first.step,
                workflow.header_line,
                "missing_cache_restore",
                "warning",
                f"workflow '{name}' restores no cache before '{first.step}' in job '{first.job}' runs",
            )
        )
    return findings


def letter_grade(score: float) -> str:
    """Map a 0-100 ``score`` to a letter grade A-F."""
    for threshold, grade in ((90.0, "A"), (80.0, "B"), (70.0, "C"), (60.0, "D")):
        if score >= threshold:
            return grade
    return "F"


def _sort_key(finding: CacheFinding) -> tuple[object, ...]:
    return (
        finding.workflow,
        finding.line,
        _RULE_ORDER[finding.rule],
        finding.message,
        finding.job,
        finding.step,
    )


def _workflow_score(findings: list[CacheFinding], thresholds: Mapping[str, int]) -> float:
    penalty = sum(thresholds[finding.rule] for finding in findings)
    return float(max(0, 100 - penalty))


def _resolve_thresholds(thresholds: Mapping[str, int] | None) -> dict[str, int]:
    resolved = dict(DEFAULT_THRESHOLDS)
    if thresholds is None:
        return resolved
    if not isinstance(thresholds, Mapping):
        raise TypeError(f"thresholds must be a mapping, got {type(thresholds).__name__}")
    for rule, value in thresholds.items():
        if rule not in resolved:
            raise ValueError(f"unknown rule in thresholds: {rule!r}")
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"threshold for {rule!r} must be an integer")
        if value < 0:
            raise ValueError(f"threshold for {rule!r} must be non-negative")
        resolved[rule] = value
    return resolved


#: Mapping keys accepted for a workflow's YAML text and display name.
_CONTENT_KEYS = ("content", "text", "yaml", "source")
_NAME_KEYS = ("name", "path", "file")
_WORKFLOW_KEYS = _CONTENT_KEYS + _NAME_KEYS


def _coerce_one(item: object, index: int) -> tuple[str, str]:
    default_name = f"workflow-{index + 1}"
    if isinstance(item, str):
        return default_name, item
    if isinstance(item, Mapping):
        content = next((item[key] for key in _CONTENT_KEYS if key in item), None)
        if not isinstance(content, str):
            raise TypeError(f"workflow at index {index} must have a string 'content'")
        name = next((item[key] for key in _NAME_KEYS if key in item), default_name)
        if not isinstance(name, str) or not name.strip():
            raise TypeError(f"workflow at index {index} must have a non-empty string 'name'")
        return name.strip(), content
    raise TypeError(f"workflow at index {index} must be a mapping or a string, got {type(item).__name__}")


def _coerce_workflows(workflows: object) -> list[tuple[str, str]]:
    """Return ``(name, content)`` pairs from a mapping, a string or an iterable.

    A mapping is one workflow (``{"name": ..., "content": ...}``) unless it
    holds no content key and maps workflow names directly to their YAML text
    (``{"ci.yml": "<workflow YAML>", ...}``).
    """
    if isinstance(workflows, Mapping):
        if any(key in workflows for key in _WORKFLOW_KEYS):
            return [_coerce_one(workflows, 0)]
        named: list[tuple[str, str]] = []
        for key, value in workflows.items():
            if not isinstance(key, str) or not key.strip():
                raise TypeError("workflow names must be non-empty strings")
            if not isinstance(value, str):
                raise TypeError(f"workflow {key!r} must have a string 'content'")
            named.append((key.strip(), value))
        return named
    if isinstance(workflows, str):
        return [("workflow-1", workflows)]
    if isinstance(workflows, (bytes, bytearray)) or not isinstance(workflows, Iterable):
        raise TypeError("workflows must be a workflow mapping, a YAML string or an iterable of them")
    return [_coerce_one(item, index) for index, item in enumerate(workflows)]


def audit_ci_cache_effectiveness(
    workflows: object,
    *,
    thresholds: Mapping[str, int] | None = None,
) -> CacheAuditReport:
    """Audit one or more GitHub Actions workflows for cache effectiveness.

    ``workflows`` is a workflow mapping (``{"name": ..., "content": ...}``;
    ``text``, ``yaml`` and ``source`` also supply the content), a mapping of
    workflow names to YAML text, a bare workflow YAML string, or an iterable
    of any of these.  ``thresholds`` overrides :data:`DEFAULT_THRESHOLDS`
    per rule.

    Returns a :class:`CacheAuditReport` whose findings are sorted by workflow
    name, line, rule and message, and whose scores are per workflow in name
    order.  Workflows sharing a name are scored together; every finding of
    each is kept in the report.

    Raises:
        TypeError: When ``workflows`` or ``thresholds`` has the wrong shape,
            or a workflow mapping lacks a string content value.
        ValueError: When ``thresholds`` names an unknown rule or a negative
            amount.
    """
    resolved = _resolve_thresholds(thresholds)
    pairs = _coerce_workflows(workflows)
    findings: list[CacheFinding] = []
    for name, content in pairs:
        findings.extend(_audit_workflow(name, content))
    findings.sort(key=_sort_key)

    by_workflow: dict[str, list[CacheFinding]] = {}
    for finding in findings:
        by_workflow.setdefault(finding.workflow, []).append(finding)
    names = sorted({name for name, _ in pairs})
    scores = tuple((name, _workflow_score(by_workflow.get(name, []), resolved)) for name in names)
    return CacheAuditReport(
        findings=tuple(findings),
        workflow_scores=scores,
        workflows_checked=len(pairs),
    )


#: camelCase spelling of :func:`audit_ci_cache_effectiveness` for callers that
#: name the auditor after the task rather than PEP 8.
auditCiCacheEffectiveness = audit_ci_cache_effectiveness
