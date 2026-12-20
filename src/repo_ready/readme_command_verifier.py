"""Verify README shell commands against the repository's known script targets.

``verifyReadmeCommands(readme_text, known_targets)`` reads an injected README
text -- nothing is read from disk or executed -- extracts the commands of its
fenced shell code blocks and returns a :class:`CommandFinding` for every
script target a command invokes that is not in ``known_targets``.

Extraction
----------
A fence is a line of at least three backticks or tildes, indented by at most
three spaces, whose info string names a shell language (``sh``, ``bash``,
``shell``, ``zsh``, ``console``, ``shell-session``, ``terminal``).  The block
ends at a closing fence of the same character that is at least as long, or at
the end of the text.  Within a block:

- blank lines and ``#`` comment lines are skipped;
- a leading ``$ `` prompt is removed;
- in ``console``, ``shell-session`` and ``terminal`` blocks only prompted
  lines are commands, the other lines are program output;
- a trailing ``\\`` joins the next line onto the command.

Each command is split on ``&&``, ``||``, ``;``, ``|`` and ``&``, leading
``NAME=value`` assignments are dropped and redirections are ignored.

Recognised targets
------------------
- ``make``/``gmake``: every positional argument that is not a variable
  assignment;
- ``just``: the first positional argument (the recipe);
- ``npm``/``pnpm``/``yarn``/``bun`` ``run``/``run-script``: the script name,
  plus npm's ``test``, ``start``, ``stop`` and ``restart`` shortcuts;
- a relative script path such as ``./scripts/setup.sh`` run directly or
  through ``bash``/``sh``/``zsh``; a leading ``./`` is ignored on both sides.

Other commands (``pip install``, ``cd``, absolute paths, ...) are not script
targets and are never reported.  Findings follow README order, so the result
depends only on the input.

Errors
------
``TypeError`` for wrongly typed inputs (including a bare string as
``known_targets``) and ``ValueError`` for a blank known target.
"""

from __future__ import annotations

import shlex
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "CommandFinding",
    "verifyReadmeCommands",
    "verify_readme_commands",
]

_SHELL_LANGUAGES = frozenset(
    {"sh", "bash", "shell", "zsh", "console", "shell-session", "terminal"}
)
_SESSION_LANGUAGES = frozenset({"console", "shell-session", "terminal"})
_CONTROL_OPERATORS = frozenset({"&&", "||", ";", ";;", "|", "&", "|&"})
_MAKE_RUNNERS = frozenset({"make", "gmake"})
_MAKE_VALUE_FLAGS = frozenset({"-C", "-f", "-I", "-o", "-W"})
_PACKAGE_RUNNERS = frozenset({"npm", "pnpm", "yarn", "bun"})
_RUN_SUBCOMMANDS = frozenset({"run", "run-script"})
_NPM_SHORTCUTS = frozenset({"test", "start", "stop", "restart"})
_SHELL_INTERPRETERS = frozenset({"bash", "sh", "zsh"})


@dataclass(frozen=True)
class CommandFinding:
    """A README command invoking a script target that is not known.

    ``line`` is the 1-based README line where the command starts.
    """

    line: int
    command: str
    runner: str
    target: str
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the finding."""
        return {
            "line": self.line,
            "command": self.command,
            "runner": self.runner,
            "target": self.target,
            "message": self.message,
        }


def verifyReadmeCommands(
    readme_text: str, known_targets: Iterable[str]
) -> list[CommandFinding]:
    """Return a finding for each unknown script target run in ``readme_text``.

    Raises ``TypeError`` for wrongly typed inputs and ``ValueError`` for a
    blank known target.
    """
    if not isinstance(readme_text, str):
        raise TypeError("readme_text must be a string")
    known = _normalize_known_targets(known_targets)

    findings: list[CommandFinding] = []
    for line, command in _extract_commands(readme_text):
        for runner, target in _script_targets(command):
            if _strip_dot_slash(target) not in known:
                findings.append(
                    CommandFinding(
                        line=line,
                        command=command,
                        runner=runner,
                        target=target,
                        message=f"{runner} target '{target}' is not a known script target",
                    )
                )
    return findings


#: Snake-case spelling of :func:`verifyReadmeCommands`.
verify_readme_commands = verifyReadmeCommands


def _normalize_known_targets(known_targets: object) -> frozenset[str]:
    if isinstance(known_targets, (str, bytes, bytearray)):
        raise TypeError("known_targets must be an iterable, not a string")
    if not isinstance(known_targets, Iterable):
        raise TypeError("known_targets must be an iterable")
    names: set[str] = set()
    for name in known_targets:
        if not isinstance(name, str):
            raise TypeError(f"known target must be a string, got {type(name).__name__}")
        if not name.strip():
            raise ValueError("known target must not be blank")
        names.add(_strip_dot_slash(name.strip()))
    return frozenset(names)


def _strip_dot_slash(target: str) -> str:
    return target[2:] if target.startswith("./") else target


def _extract_commands(text: str) -> list[tuple[int, str]]:
    """Return ``(line, command)`` pairs from the fenced shell blocks of ``text``."""
    commands: list[tuple[int, str]] = []
    fence: str | None = None
    language = ""
    pending: list[str] = []
    pending_line = 0

    for number, raw in enumerate(text.splitlines(), start=1):
        if fence is None:
            opened = _parse_fence(raw)
            if opened is not None:
                fence, info = opened
                language = info.split()[0].lower() if info.split() else ""
            continue
        closing = _parse_fence(raw)
        if closing is not None and closing[0].startswith(fence) and not closing[1]:
            fence = None
            pending = []
            continue
        if language not in _SHELL_LANGUAGES:
            continue

        if pending:
            line = raw.strip()
        else:
            line = _command_text(raw, language in _SESSION_LANGUAGES)
            if line is None:
                continue
            pending_line = number
        if line.endswith("\\"):
            pending.append(line[:-1].strip())
            continue
        pending.append(line)
        commands.append((pending_line, " ".join(part for part in pending if part)))
        pending = []
    return commands


def _parse_fence(line: str) -> tuple[str, str] | None:
    """Return ``(fence, info)`` when ``line`` is a code fence line."""
    indent = len(line) - len(line.lstrip(" "))
    if indent > 3:
        return None
    stripped = line.strip()
    for char in "`~":
        run = len(stripped) - len(stripped.lstrip(char))
        if run >= 3:
            info = stripped[run:].strip()
            if char == "`" and "`" in info:
                return None
            return char * run, info
    return None


def _command_text(raw: str, session: bool) -> str | None:
    """Return the command on a block line, or ``None`` when it holds none."""
    line = raw.strip()
    if line.startswith("$"):
        line = line[1:].strip()
    elif session:
        return None
    if not line or line.startswith("#"):
        return None
    return line


def _script_targets(command: str) -> list[tuple[str, str]]:
    """Return the ``(runner, target)`` pairs invoked by ``command``."""
    targets: list[tuple[str, str]] = []
    for words in _simple_commands(command):
        targets.extend(_targets_of(words))
    return targets


def _simple_commands(command: str) -> list[list[str]]:
    """Split ``command`` into its simple commands, without redirections."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        tokens = command.split()

    segments: list[list[str]] = [[]]
    skip_next = False
    for token in tokens:
        if skip_next:
            skip_next = False
        elif token in _CONTROL_OPERATORS:
            segments.append([])
        elif token in ("(", ")"):
            continue
        elif set(token) <= set("<>&"):
            if segments[-1] and segments[-1][-1].isdigit():
                segments[-1].pop()
            skip_next = True
        else:
            segments[-1].append(token)
    return [_drop_assignments(words) for words in segments if words]


def _drop_assignments(words: list[str]) -> list[str]:
    index = 0
    while index < len(words) and _is_assignment(words[index]):
        index += 1
    return words[index:]


def _is_assignment(word: str) -> bool:
    name, sep, _ = word.partition("=")
    return bool(sep) and name.replace("_", "a").isalnum() and not name[0].isdigit()


def _targets_of(words: list[str]) -> list[tuple[str, str]]:
    if not words:
        return []
    program, args = words[0], words[1:]
    if program in _MAKE_RUNNERS:
        return [(program, target) for target in _make_targets(args)]
    if program == "just":
        recipes = _positional(args)
        return [(program, recipes[0])] if recipes else []
    if program in _PACKAGE_RUNNERS:
        script = _package_script(program, _positional(args))
        return [(program, script)] if script else []
    if program in _SHELL_INTERPRETERS:
        if args and not args[0].startswith("-"):
            return [(program, args[0])]
        return []
    if _is_relative_path(program):
        return [("script", program)]
    return []


def _make_targets(args: list[str]) -> list[str]:
    targets: list[str] = []
    previous = ""
    for arg in args:
        if previous in _MAKE_VALUE_FLAGS or (previous == "-j" and arg.isdigit()):
            pass
        elif not arg.startswith("-") and not _is_assignment(arg):
            targets.append(arg)
        previous = arg
    return targets


def _package_script(program: str, positional: list[str]) -> str | None:
    if not positional:
        return None
    if positional[0] in _RUN_SUBCOMMANDS:
        return positional[1] if len(positional) > 1 else None
    if program == "npm" and positional[0] in _NPM_SHORTCUTS:
        return positional[0]
    return None


def _positional(args: list[str]) -> list[str]:
    return [arg for arg in args if not arg.startswith("-")]


def _is_relative_path(word: str) -> bool:
    return "/" in word and not word.startswith(("/", "~", "$"))
