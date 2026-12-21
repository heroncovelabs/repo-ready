"""Validate CLI arguments for thin Bot Bridge wrapper commands.

Pure standard library.  :func:`validate_cli_args` takes an ``argv`` list (the
command name followed by its options, without the program name) and returns a
:class:`ArgValidationReport` holding the parsed values and sorted
:class:`ArgDiagnostic` records.  :func:`format_diagnostics` renders a report as
plain text that tells the caller exactly what to fix.

Commands
--------
A command is a :class:`CommandSpec` listing :class:`OptionSpec` options.  The
default table, :data:`BOT_BRIDGE_COMMANDS`, describes the thin wrappers:

- ``submit --repo OWNER/NAME --visibility public|private [--branch NAME]
  [--graded] [--timeout-minutes N] [--dry-run]``: hand a public repo or private
  repo to Bot Bridge, optionally as a Graded job;
- ``status --job JOB_ID [--json]``: show the state of a job;
- ``cancel --job JOB_ID [--reason TEXT]``: stop a job.

Options are long-form only and accept ``--name value`` or ``--name=value``.
Flags take no value.  Positional arguments are not accepted.

Diagnostics
-----------
Each diagnostic has a ``code`` (one of :data:`CODES`), the ``option`` concerned
(``""`` when it applies to the command line as a whole), a ``message`` stating
the problem and a ``hint`` stating the fix.  Messages never quote option values
beyond a short prefix, so a secret pasted by mistake is not echoed in full.
Diagnostics are sorted by code in :data:`CODES` order, then by option.
Malformed specs raise :class:`ValueError`; an ``argv`` that is not a sequence
of strings, or a ``commands`` table that is not a mapping, raises
:class:`TypeError`.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

__all__ = [
    "BOT_BRIDGE_COMMANDS",
    "CODES",
    "KINDS",
    "SIGNATURE",
    "ArgDiagnostic",
    "ArgValidationReport",
    "CommandSpec",
    "OptionSpec",
    "format_diagnostics",
    "validate_cli_args",
]

#: Supported option kinds.
KINDS: tuple[str, ...] = ("text", "integer", "choice", "flag")

#: Diagnostic codes, in report order.
MISSING_COMMAND = "missing_command"
UNKNOWN_COMMAND = "unknown_command"
UNEXPECTED_POSITIONAL = "unexpected_positional"
UNKNOWN_OPTION = "unknown_option"
DUPLICATE_OPTION = "duplicate_option"
MISSING_VALUE = "missing_value"
FLAG_WITH_VALUE = "flag_with_value"
INVALID_VALUE = "invalid_value"
MISSING_REQUIRED = "missing_required"
CODES: tuple[str, ...] = (
    MISSING_COMMAND,
    UNKNOWN_COMMAND,
    UNEXPECTED_POSITIONAL,
    UNKNOWN_OPTION,
    DUPLICATE_OPTION,
    MISSING_VALUE,
    FLAG_WITH_VALUE,
    INVALID_VALUE,
    MISSING_REQUIRED,
)

#: Sign-off appended to rendered diagnostics.
SIGNATURE = "The Ormas team"

_OPTION_NAME = re.compile(r"[a-z][a-z0-9-]*")
_PREVIEW_LENGTH = 12


@dataclass(frozen=True)
class OptionSpec:
    """One ``--name`` option of a command."""

    name: str
    kind: str = "text"
    required: bool = False
    choices: tuple[str, ...] = ()
    pattern: str | None = None
    minimum: int | None = None
    help: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _OPTION_NAME.fullmatch(self.name):
            raise ValueError(f"option name must match [a-z][a-z0-9-]*: {self.name!r}")
        if self.kind not in KINDS:
            raise ValueError(f"option {self.name!r}: unknown kind {self.kind!r}")
        if self.kind == "choice" and not self.choices:
            raise ValueError(f"option {self.name!r}: choice options need choices")
        if self.kind != "choice" and self.choices:
            raise ValueError(f"option {self.name!r}: only choice options take choices")
        if self.kind == "flag" and self.required:
            raise ValueError(f"option {self.name!r}: a flag cannot be required")
        if self.pattern is not None and self.kind != "text":
            raise ValueError(f"option {self.name!r}: only text options take a pattern")
        if self.minimum is not None and self.kind != "integer":
            raise ValueError(f"option {self.name!r}: only integer options take a minimum")


@dataclass(frozen=True)
class CommandSpec:
    """A thin wrapper command and the options it accepts."""

    name: str
    options: tuple[OptionSpec, ...]
    summary: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _OPTION_NAME.fullmatch(self.name):
            raise ValueError(f"command name must match [a-z][a-z0-9-]*: {self.name!r}")
        names = [option.name for option in self.options]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"command {self.name!r}: duplicate options {duplicates}")

    def option(self, name: str) -> OptionSpec | None:
        """Return the option called ``name``, or ``None``."""
        for option in self.options:
            if option.name == name:
                return option
        return None


@dataclass(frozen=True)
class ArgDiagnostic:
    """One problem found on the command line, with the fix."""

    code: str
    option: str
    message: str
    hint: str


@dataclass(frozen=True)
class ArgValidationReport:
    """Outcome of validating one command line."""

    command: str
    values: Mapping[str, str | int | bool] = field(default_factory=dict)
    diagnostics: tuple[ArgDiagnostic, ...] = ()

    @property
    def ok(self) -> bool:
        """``True`` when the command line has no diagnostics."""
        return not self.diagnostics


_REPO = r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9._-]+"
_JOB = r"job_[0-9a-f]{12}"

#: Default table of Bot Bridge thin wrapper commands, keyed by name.
BOT_BRIDGE_COMMANDS: Mapping[str, CommandSpec] = {
    spec.name: spec
    for spec in (
        CommandSpec(
            "submit",
            (
                OptionSpec("repo", required=True, pattern=_REPO, help="OWNER/NAME"),
                OptionSpec(
                    "visibility",
                    kind="choice",
                    required=True,
                    choices=("public", "private"),
                    help="public for a public repo, private for a private repo",
                ),
                OptionSpec("branch", pattern=r"[A-Za-z0-9._/-]+", help="branch name"),
                OptionSpec("graded", kind="flag", help="submit as a Graded job"),
                OptionSpec(
                    "timeout-minutes", kind="integer", minimum=1, help="whole minutes"
                ),
                OptionSpec("dry-run", kind="flag", help="validate without submitting"),
            ),
            "Hand a public repo or private repo to Bot Bridge.",
        ),
        CommandSpec(
            "status",
            (
                OptionSpec("job", required=True, pattern=_JOB, help="job_ plus 12 hex"),
                OptionSpec("json", kind="flag", help="emit JSON"),
            ),
            "Show the state of a job.",
        ),
        CommandSpec(
            "cancel",
            (
                OptionSpec("job", required=True, pattern=_JOB, help="job_ plus 12 hex"),
                OptionSpec("reason", help="short note kept with the job"),
            ),
            "Stop a job.",
        ),
    )
}


def _preview(value: str) -> str:
    if len(value) <= _PREVIEW_LENGTH:
        return repr(value)
    return repr(value[:_PREVIEW_LENGTH] + "...")


def _suggest(word: str, candidates: Sequence[str]) -> str:
    matches = difflib.get_close_matches(word, sorted(candidates), n=1, cutoff=0.6)
    return matches[0] if matches else ""


def _usage(option: OptionSpec) -> str:
    if option.kind == "flag":
        return f"--{option.name}"
    if option.kind == "choice":
        return f"--{option.name} {'|'.join(option.choices)}"
    placeholder = "N" if option.kind == "integer" else (option.help or "VALUE")
    return f"--{option.name} {placeholder}"


def _check_value(option: OptionSpec, value: str) -> tuple[str | int | None, str, str]:
    """Return ``(parsed, message, hint)``; ``parsed`` is ``None`` when invalid."""
    flag = f"--{option.name}"
    if not value.strip():
        return None, f"{flag} is empty", f"pass a non-empty value: {_usage(option)}"
    if option.kind == "choice":
        if value in option.choices:
            return value, "", ""
        allowed = ", ".join(option.choices)
        suggestion = _suggest(value, option.choices)
        hint = f"use one of: {allowed}"
        if suggestion:
            hint = f"did you mean {suggestion!r}? {hint}"
        return None, f"{flag} got {_preview(value)}, not an allowed choice", hint
    if option.kind == "integer":
        if not re.fullmatch(r"[+-]?[0-9]+", value):
            return None, f"{flag} got {_preview(value)}, not a whole number", (
                f"pass digits only: {_usage(option)}"
            )
        number = int(value)
        if option.minimum is not None and number < option.minimum:
            return None, f"{flag} is {number}, below the minimum {option.minimum}", (
                f"pass a value of at least {option.minimum}"
            )
        return number, "", ""
    if option.pattern is not None and not re.fullmatch(option.pattern, value):
        return None, f"{flag} got {_preview(value)}, not in the expected form", (
            f"pass {_usage(option)}"
        )
    return value, "", ""


def validate_cli_args(
    argv: Sequence[str],
    commands: Mapping[str, CommandSpec] = BOT_BRIDGE_COMMANDS,
) -> ArgValidationReport:
    """Validate ``argv`` (command name first) against ``commands``.

    Returns a report whose ``values`` hold every option that parsed cleanly,
    with flags present as ``True`` and absent flags as ``False``.
    """
    if isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence):
        raise TypeError("argv must be a sequence of strings")
    for item in argv:
        if not isinstance(item, str):
            raise TypeError(f"argv items must be strings, got {type(item).__name__}")
    if not isinstance(commands, Mapping):
        raise TypeError("commands must be a mapping of names to CommandSpec")

    known = ", ".join(sorted(commands))
    if not argv:
        diagnostic = ArgDiagnostic(
            MISSING_COMMAND, "", "no command given", f"start with one of: {known}"
        )
        return ArgValidationReport("", {}, (diagnostic,))

    name, rest = argv[0], list(argv[1:])
    spec = commands.get(name)
    if spec is None:
        suggestion = _suggest(name, list(commands))
        hint = f"use one of: {known}"
        if suggestion:
            hint = f"did you mean {suggestion!r}? {hint}"
        diagnostic = ArgDiagnostic(
            UNKNOWN_COMMAND, "", f"unknown command {_preview(name)}", hint
        )
        return ArgValidationReport(name, {}, (diagnostic,))

    diagnostics: list[ArgDiagnostic] = []
    values: dict[str, str | int | bool] = {}
    seen: set[str] = set()
    option_names = [option.name for option in spec.options]
    index = 0
    while index < len(rest):
        token = rest[index]
        index += 1
        if not token.startswith("--") or token == "--":
            diagnostics.append(
                ArgDiagnostic(
                    UNEXPECTED_POSITIONAL,
                    "",
                    f"unexpected argument {_preview(token)}",
                    f"{name} takes only --options; quote values that contain spaces",
                )
            )
            continue
        key, has_inline, inline = token[2:].partition("=")
        option = spec.option(key)
        if option is None:
            suggestion = _suggest(key, option_names)
            hint = f"{name} accepts: " + ", ".join(f"--{o}" for o in option_names)
            if suggestion:
                hint = f"did you mean '--{suggestion}'? {hint}"
            diagnostics.append(
                ArgDiagnostic(
                    UNKNOWN_OPTION, key, f"unknown option --{key} for {name}", hint
                )
            )
            if not has_inline and index < len(rest) and not rest[index].startswith("--"):
                index += 1
            continue
        if key in seen:
            diagnostics.append(
                ArgDiagnostic(
                    DUPLICATE_OPTION,
                    key,
                    f"--{key} given more than once",
                    f"pass --{key} a single time",
                )
            )
            if option.kind != "flag" and not has_inline and index < len(rest):
                if not rest[index].startswith("--"):
                    index += 1
            continue
        seen.add(key)
        if option.kind == "flag":
            if has_inline:
                diagnostics.append(
                    ArgDiagnostic(
                        FLAG_WITH_VALUE,
                        key,
                        f"--{key} is a flag and takes no value",
                        f"pass --{key} alone, or omit it to turn it off",
                    )
                )
            else:
                values[key] = True
            continue
        if has_inline:
            value = inline
        elif index < len(rest) and not rest[index].startswith("--"):
            value = rest[index]
            index += 1
        else:
            diagnostics.append(
                ArgDiagnostic(
                    MISSING_VALUE, key, f"--{key} needs a value", f"pass {_usage(option)}"
                )
            )
            continue
        parsed, message, hint = _check_value(option, value)
        if parsed is None:
            diagnostics.append(ArgDiagnostic(INVALID_VALUE, key, message, hint))
        else:
            values[key] = parsed

    for option in spec.options:
        if option.kind == "flag":
            values.setdefault(option.name, False)
        elif option.required and option.name not in seen:
            diagnostics.append(
                ArgDiagnostic(
                    MISSING_REQUIRED,
                    option.name,
                    f"{name} requires --{option.name}",
                    f"add {_usage(option)}",
                )
            )

    diagnostics.sort(key=lambda d: (CODES.index(d.code), d.option, d.message))
    return ArgValidationReport(name, values, tuple(diagnostics))


def format_diagnostics(report: ArgValidationReport) -> str:
    """Render ``report`` as plain text, one problem and its fix per entry."""
    label = report.command or "bot bridge"
    if report.ok:
        lines = [f"{label}: arguments OK"]
    else:
        count = len(report.diagnostics)
        noun = "problem" if count == 1 else "problems"
        lines = [f"{label}: {count} argument {noun}"]
        for diagnostic in report.diagnostics:
            lines.append(f"- [{diagnostic.code}] {diagnostic.message}")
            lines.append(f"  fix: {diagnostic.hint}")
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines) + "\n"
