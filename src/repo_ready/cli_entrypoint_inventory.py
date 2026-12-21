"""Build an inventory of CLI entrypoints for a public repo or private repo.

Pure standard library.  The caller injects text, so nothing is imported,
executed or read from disk:

- :func:`parse_console_scripts` reads ``pyproject.toml`` text and extracts the
  script targets from ``[project.scripts]``, ``[project.gui-scripts]``,
  ``[project.entry-points.*]`` and ``[tool.poetry.scripts]``.
- :func:`scan_argparse` statically parses Python source (``ast`` only) and
  lists ``ArgumentParser`` definitions, their arguments and subcommands.
- :func:`build_cli_inventory` joins both: each script target ``module:attr``
  is resolved to a source file in the injected mapping
  ``{relative path: source text}`` and annotated with the argparse
  definitions found in that module.

Output ordering is deterministic (sorted), and problems are reported as
``issues`` instead of raising.
"""

from __future__ import annotations

import ast
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "ArgumentSpec",
    "CliInventory",
    "ParserSpec",
    "ScriptTarget",
    "build_cli_inventory",
    "module_candidates",
    "parse_console_scripts",
    "render_inventory_markdown",
    "scan_argparse",
]

_TARGET_RE = re.compile(
    r"^\s*(?P<module>[A-Za-z_][\w.]*)\s*(?::\s*(?P<attr>[A-Za-z_][\w.]*))?"
    r"\s*(?:\[(?P<extras>[^\]]*)\])?\s*$"
)


@dataclass(frozen=True)
class ScriptTarget:
    """One script or entry point declared in ``pyproject.toml``."""

    name: str
    target: str
    module: str
    attr: str
    group: str
    extras: tuple[str, ...] = ()


@dataclass(frozen=True)
class ArgumentSpec:
    """One ``add_argument`` call."""

    flags: tuple[str, ...]
    dest: str
    required: bool
    positional: bool
    line: int


@dataclass(frozen=True)
class ParserSpec:
    """One ``ArgumentParser`` or sub-parser definition."""

    name: str
    kind: str  # "parser" or "subcommand"
    description: str
    arguments: tuple[ArgumentSpec, ...]
    line: int


@dataclass(frozen=True)
class CliInventory:
    scripts: tuple[ScriptTarget, ...]
    resolved: dict[str, str] = field(default_factory=dict)  # "group:name" -> path
    parsers: dict[str, tuple[ParserSpec, ...]] = field(default_factory=dict)  # path -> parsers
    issues: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "scripts": [
                {
                    "name": s.name,
                    "target": s.target,
                    "module": s.module,
                    "attr": s.attr,
                    "group": s.group,
                    "extras": list(s.extras),
                    "path": self.resolved.get(f"{s.group}:{s.name}", ""),
                }
                for s in self.scripts
            ],
            "parsers": {
                path: [
                    {
                        "name": p.name,
                        "kind": p.kind,
                        "description": p.description,
                        "line": p.line,
                        "arguments": [
                            {
                                "flags": list(a.flags),
                                "dest": a.dest,
                                "required": a.required,
                                "positional": a.positional,
                                "line": a.line,
                            }
                            for a in p.arguments
                        ],
                    }
                    for p in specs
                ]
                for path, specs in sorted(self.parsers.items())
            },
            "issues": list(self.issues),
        }


def _parse_target(name: str, value: object, group: str, issues: list[str]) -> ScriptTarget | None:
    if not isinstance(value, str):
        issues.append(f"{group}.{name}: target must be a string")
        return None
    match = _TARGET_RE.match(value)
    if not match:
        issues.append(f"{group}.{name}: invalid target {value!r}")
        return None
    extras = tuple(sorted(e.strip() for e in (match["extras"] or "").split(",") if e.strip()))
    return ScriptTarget(
        name=str(name),
        target=value.strip(),
        module=match["module"],
        attr=match["attr"] or "",
        group=group,
        extras=extras,
    )


def parse_console_scripts(pyproject_text: str) -> tuple[tuple[ScriptTarget, ...], tuple[str, ...]]:
    """Return ``(scripts, issues)`` extracted from ``pyproject.toml`` text."""
    issues: list[str] = []
    try:
        data = tomllib.loads(pyproject_text)
    except tomllib.TOMLDecodeError as exc:
        return (), (f"pyproject.toml: invalid TOML: {exc}",)

    groups: list[tuple[str, object]] = []
    project = data.get("project")
    if isinstance(project, dict):
        groups.append(("console_scripts", project.get("scripts")))
        groups.append(("gui_scripts", project.get("gui-scripts")))
        eps = project.get("entry-points")
        if isinstance(eps, dict):
            for group_name, table in eps.items():
                groups.append((str(group_name), table))
    tool = data.get("tool")
    if isinstance(tool, dict) and isinstance(tool.get("poetry"), dict):
        groups.append(("console_scripts", tool["poetry"].get("scripts")))

    found: dict[tuple[str, str], ScriptTarget] = {}
    for group, table in groups:
        if table is None:
            continue
        if not isinstance(table, dict):
            issues.append(f"{group}: expected a table")
            continue
        for name, value in table.items():
            if isinstance(value, dict) and value.get("type") == "console":
                value = value.get("reference", "")  # extended form
            script = _parse_target(str(name), value, group, issues)
            if script is not None:
                found.setdefault((script.group, script.name), script)
    scripts = tuple(sorted(found.values(), key=lambda s: (s.group, s.name, s.target)))
    return scripts, tuple(issues)


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _kw(call: ast.Call, name: str) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _callee(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _receiver(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return func.value.id
    return None


def _argument(call: ast.Call) -> ArgumentSpec | None:
    flags = tuple(s for s in (_const_str(a) for a in call.args) if s)
    if not flags and _kw(call, "dest") is None:
        return None
    positional = bool(flags) and not flags[0].startswith("-")
    dest = _const_str(_kw(call, "dest")) or ""
    if not dest and flags:
        if positional:
            dest = flags[0]
        else:
            longs = [f for f in flags if f.startswith("--")]
            dest = (longs[0] if longs else flags[0]).lstrip("-").replace("-", "_")
    req_node = _kw(call, "required")
    if isinstance(req_node, ast.Constant):
        required = bool(req_node.value)
    else:
        required = positional and _const_str(_kw(call, "nargs")) not in {"?", "*"}
    return ArgumentSpec(flags=flags, dest=dest, required=required, positional=positional, line=call.lineno)


def scan_argparse(source: str) -> tuple[tuple[ParserSpec, ...], tuple[str, ...]]:
    """Statically list argparse parsers in ``source``; returns ``(parsers, issues)``."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        return (), (f"cannot parse source: {exc}",)

    names: dict[str, int] = {}  # variable name -> index into meta
    meta: list[dict] = []

    def new(name: str, kind: str, desc: str, line: int) -> int:
        meta.append({"name": name, "kind": kind, "description": desc, "line": line, "args": []})
        return len(meta) - 1

    items: list[tuple[ast.Call, str | None]] = []
    assigned: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            target = None
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                target = node.targets[0].id
            items.append((node.value, target))
            assigned.add(id(node.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and id(node) not in assigned:
            items.append((node, None))
    items.sort(key=lambda t: (t[0].lineno, t[0].col_offset))

    subparsers_of: dict[str, int] = {}
    for call, target in items:
        callee = _callee(call)
        receiver = _receiver(call)
        if callee == "ArgumentParser":
            idx = new(
                _const_str(_kw(call, "prog")) or "",
                "parser",
                _const_str(_kw(call, "description")) or "",
                call.lineno,
            )
            if target:
                names[target] = idx
        elif callee == "add_subparsers" and receiver in names and target:
            subparsers_of[target] = names[receiver]
        elif callee == "add_parser" and receiver in subparsers_of:
            sub = _const_str(call.args[0]) if call.args else None
            idx = new(sub or "", "subcommand", _const_str(_kw(call, "help")) or "", call.lineno)
            if target:
                names[target] = idx
        elif callee == "add_argument" and receiver in names:
            arg = _argument(call)
            if arg is not None:
                meta[names[receiver]]["args"].append(arg)

    parsers = tuple(
        ParserSpec(
            name=m["name"],
            kind=m["kind"],
            description=m["description"],
            arguments=tuple(sorted(m["args"], key=lambda a: (a.line, a.flags))),
            line=m["line"],
        )
        for m in sorted(meta, key=lambda m: (m["line"], m["name"]))
    )
    return parsers, ()


def module_candidates(module: str) -> tuple[str, ...]:
    """Relative paths a dotted module may live at, in lookup order."""
    base = module.replace(".", "/")
    out: list[str] = []
    for root in ("", "src/"):
        out.append(f"{root}{base}.py")
        out.append(f"{root}{base}/__init__.py")
        out.append(f"{root}{base}/__main__.py")
    return tuple(out)


def build_cli_inventory(pyproject_text: str, sources: Mapping[str, str] | None = None) -> CliInventory:
    """Join pyproject script targets with argparse definitions in ``sources``."""
    sources = sources or {}
    scripts, parse_issues = parse_console_scripts(pyproject_text)
    issues = list(parse_issues)
    resolved: dict[str, str] = {}
    parsers: dict[str, tuple[ParserSpec, ...]] = {}
    for script in scripts:
        path = next((c for c in module_candidates(script.module) if c in sources), None)
        if path is None:
            issues.append(f"{script.group}.{script.name}: module {script.module!r} not found in sources")
            continue
        resolved[f"{script.group}:{script.name}"] = path
        if path not in parsers:
            specs, scan_issues = scan_argparse(sources[path])
            parsers[path] = specs
            issues.extend(f"{path}: {i}" for i in scan_issues)
    return CliInventory(
        scripts=scripts,
        resolved=resolved,
        parsers=parsers,
        issues=tuple(sorted(set(issues))),
    )


def render_inventory_markdown(inventory: CliInventory) -> str:
    """Render a deterministic Markdown summary."""
    lines = ["# CLI entrypoint inventory", ""]
    if not inventory.scripts:
        lines.append("No console scripts declared.")
    else:
        lines += ["| Script | Group | Target | Source |", "| --- | --- | --- | --- |"]
        for s in inventory.scripts:
            path = inventory.resolved.get(f"{s.group}:{s.name}", "-")
            lines.append(f"| {s.name} | {s.group} | {s.target} | {path} |")
    for path, specs in sorted(inventory.parsers.items()):
        for p in specs:
            flags = ", ".join(a.flags[0] if a.flags else a.dest for a in p.arguments) or "none"
            lines.append("")
            lines.append(f"- `{path}` {p.kind} `{p.name or '(unnamed)'}`: {flags}")
    if inventory.issues:
        lines += ["", "## Issues", ""]
        lines += [f"- {i}" for i in inventory.issues]
    return "\n".join(lines) + "\n"
