"""Audit the text of a Makefile for common correctness and safety problems.

Three checks are made, each reported with a ``pass``, ``warn`` or ``fail`` status:

- ``phony_targets``: a standard target (``test``, ``lint``, ``build``,
  ``clean``) defined as a rule but not listed in any ``.PHONY`` declaration
  (warn). Standard targets that are not defined are not reported;
- ``recipe_indent``: a line inside a rule's recipe indented with spaces instead
  of a tab, which make rejects with "missing separator" (fail). Conditional
  directives and variable assignments may be indented with spaces and are
  skipped;
- ``dangerous_rm``: a recursive ``rm`` (or ``$(RM)``) in a recipe whose operand
  holds an unquoted variable expansion, which deletes from ``/`` when the
  variable is empty, or names ``/`` or ``~`` directly (fail).

Lines ending in a backslash continue onto the next line; continuation lines
may be indented freely. ``define``/``endef`` bodies are skipped and
``.RECIPEPREFIX`` is not supported. Only the Python standard library is used
and results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

__all__ = ["CHECKS", "FAIL", "PASS", "STANDARD_TARGETS", "WARN", "audit_makefile"]

PASS = "pass"
WARN = "warn"
FAIL = "fail"

# Check identifiers in the order their findings are reported.
CHECKS = ("phony_targets", "recipe_indent", "dangerous_rm")

STANDARD_TARGETS = ("test", "lint", "build", "clean")

_STATUS_RANK = {PASS: 0, WARN: 1, FAIL: 2}

_CONDITIONALS = frozenset({"ifeq", "ifneq", "ifdef", "ifndef", "else", "endif"})
_DEFINE_PREFIXES = frozenset({"override", "export", "private"})

# ``targets: prerequisites`` with ``:`` or ``::``, but not ``:=``/``::=`` assignments.
_RULE = re.compile(r"^(?P<targets>[^:=#]+?)\s*::?(?![:=])")
_ASSIGNMENT = re.compile(r"^[A-Za-z_.][\w.-]*\s*(?:::?|:::|[+?!])?=")
_SHELL_SEPARATOR = re.compile(r"&&|\|\||[;|&]")
_SHELL_WORD = re.compile(r"""(?:"[^"]*"|'[^']*'|[^\s"'])+""")
_QUOTED = re.compile(r"""("[^"]*"|'[^']*')""")
_RM_COMMANDS = frozenset({"rm", "$(RM)", "${RM}"})
_ROOT_PATHS = frozenset({"/", "/*", "~", "~/", "~/*"})


def _logical_lines(text: str) -> Iterator[tuple[int, str, str]]:
    """Yield ``(first_line_number, first_raw_line, joined_text)``, folding ``\\`` continuations."""
    start = 0
    first = ""
    parts: list[str] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        if not parts:
            start, first = number, raw
        if raw.endswith("\\"):
            parts.append(raw[:-1].strip())
            continue
        parts.append(raw.strip())
        yield start, first, " ".join(part for part in parts if part)
        parts = []
    if parts:
        yield start, first, " ".join(part for part in parts if part)


def _finding(check: str, status: str, line: int | None, message: str) -> dict:
    return {"check": check, "status": status, "line": line, "message": message}


def _parse(text: str) -> tuple[dict[str, int], set[str], list[tuple[int, str]], list[dict]]:
    """Return rule targets (first line), ``.PHONY`` names, recipe lines and indentation findings."""
    targets: dict[str, int] = {}
    phony: set[str] = set()
    recipes: list[tuple[int, str]] = []
    indent_findings: list[dict] = []
    in_rule = False
    in_define = False
    for line, raw, content in _logical_lines(text):
        words = content.split()
        if in_define:
            in_define = not (words and words[0] == "endef")
            continue
        if raw.startswith("\t"):
            if in_rule and content:
                recipes.append((line, content))
            continue
        if not words or words[0].startswith("#") or words[0] in _CONDITIONALS:
            continue
        if raw[0].isspace() and in_rule and not _ASSIGNMENT.match(content):
            indent_findings.append(
                _finding("recipe_indent", FAIL, line, "recipe line is indented with spaces instead of a tab")
            )
            continue
        if words[0] == "define" or (words[0] in _DEFINE_PREFIXES and words[1:2] == ["define"]):
            in_define, in_rule = True, False
            continue
        rule = _RULE.match(content)
        in_rule = rule is not None
        if rule is None:
            continue
        names = rule.group("targets").split()
        if names == [".PHONY"]:
            phony.update(content[rule.end() :].partition(";")[0].split())
            continue
        for name in names:
            targets.setdefault(name, line)
    return targets, phony, recipes, indent_findings


def _check_phony(targets: dict[str, int], phony: set[str]) -> list[dict]:
    missing = sorted((name for name in STANDARD_TARGETS if name in targets and name not in phony), key=targets.get)
    return [
        _finding("phony_targets", WARN, targets[name], f"standard target {name} is not declared .PHONY")
        for name in missing
    ]


def _dangerous_operands(command: str) -> list[str]:
    words = _SHELL_WORD.findall(command)
    if words and words[0] == "sudo":
        words = words[1:]
    if not words or (words[0] not in _RM_COMMANDS and words[0].rsplit("/", 1)[-1] != "rm"):
        return []
    flags: list[str] = []
    operands: list[str] = []
    end_of_options = False
    for word in words[1:]:
        if word == "--" and not end_of_options:
            end_of_options = True
        elif word.startswith("-") and len(word) > 1 and not end_of_options:
            flags.append(word)
        else:
            operands.append(word)
    recursive = any(
        flag == "--recursive" or (not flag.startswith("--") and {"r", "R"} & set(flag[1:])) for flag in flags
    )
    if not recursive:
        return []
    return [
        operand
        for operand in operands
        if "$" in _QUOTED.sub("", operand) or _QUOTED.sub(lambda m: m.group(0)[1:-1], operand) in _ROOT_PATHS
    ]


def _check_rm(recipes: list[tuple[int, str]]) -> list[dict]:
    findings = []
    for line, recipe in recipes:
        for command in _SHELL_SEPARATOR.split(recipe.lstrip("@-+ ")):
            dangerous = _dangerous_operands(command.strip())
            if dangerous:
                findings.append(
                    _finding("dangerous_rm", FAIL, line, f"recursive rm on unsafe operand {' '.join(dangerous)}")
                )
    return findings


def audit_makefile(text: str) -> dict:
    """Audit Makefile ``text``.

    Returns a dict with:

    - ``findings``: ``{"check", "status", "line", "message"}`` in ``CHECKS``
      order then line order; a check with no problem contributes one ``pass``
      finding with ``line`` ``None``
    - ``summary``: count of findings per status, ``{"pass", "warn", "fail"}``
    - ``status``: the worst status among the findings
    """
    targets, phony, recipes, indent_findings = _parse(text)
    problems = {
        "phony_targets": _check_phony(targets, phony),
        "recipe_indent": indent_findings,
        "dangerous_rm": _check_rm(recipes),
    }
    findings = []
    for check in CHECKS:
        findings.extend(problems[check] or [_finding(check, PASS, None, "no problems found")])

    summary = {status: sum(1 for f in findings if f["status"] == status) for status in (PASS, WARN, FAIL)}
    return {
        "findings": findings,
        "summary": summary,
        "status": max((f["status"] for f in findings), key=_STATUS_RANK.__getitem__),
    }
