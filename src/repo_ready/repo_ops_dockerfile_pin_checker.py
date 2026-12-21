"""Check Dockerfiles for unpinned base image tags and unpinned ``pip install`` packages.

:func:`check_dockerfile` scans the text of one Dockerfile and
:func:`check_dockerfiles` scans a mapping of repository-relative path to text,
so the same audit runs over a public repo or a private repo checkout. Two
kinds of instruction are inspected:

- ``FROM``: ``$VAR`` and ``${VAR}`` are resolved from ``ARG`` defaults declared
  before the first ``FROM``; ``scratch`` and references to earlier build
  stages are skipped. An image pinned by ``@sha256:`` digest or by an explicit
  tag other than ``latest`` passes;
- ``RUN``: shell form is split with :mod:`shlex` into commands at ``&&``,
  ``||``, ``;`` and ``|``, exec form is read as a JSON array. Every
  ``pip``/``pip3``/``pipX.Y`` or ``python -m pip`` ``install`` command has its
  package arguments checked. Requirement files (``-r``), constraint files,
  editable installs, local paths, URLs and archives are not package
  specifiers and are skipped, as are names held in a variable.

Findings use one of these rules:

- ``base_image_untagged`` (error): no tag and no digest, so ``latest`` is used;
- ``base_image_latest`` (error): the tag is ``latest``;
- ``base_image_unresolved`` (warning): the image still holds a build argument
  without a default, so it cannot be checked;
- ``pip_unpinned`` (error): a package with no version specifier;
- ``pip_loose_version`` (warning): a package with a range or wildcard
  specifier such as ``>=1.0``, ``~=1.0`` or ``==1.*`` instead of ``==``;
- ``run_unparseable`` (warning): a ``RUN`` whose quoting cannot be parsed.

Only the Python standard library is used and findings are sorted by path,
line, rule and subject, so results are fully deterministic.
"""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Mapping
from dataclasses import asdict, dataclass

from repo_ready.dockerfile_audit import parse_instructions

__all__ = ["ERROR", "RULES", "WARNING", "PinFinding", "check_dockerfile", "check_dockerfiles", "render_markdown"]

ERROR = "error"
WARNING = "warning"

# Rule identifiers in the order findings on the same line are reported.
RULES = (
    "base_image_untagged",
    "base_image_latest",
    "base_image_unresolved",
    "run_unparseable",
    "pip_unpinned",
    "pip_loose_version",
)

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_SEVERITY = {
    "base_image_untagged": ERROR,
    "base_image_latest": ERROR,
    "base_image_unresolved": WARNING,
    "run_unparseable": WARNING,
    "pip_unpinned": ERROR,
    "pip_loose_version": WARNING,
}

# pip options whose value is a separate argument, not a package specifier.
_OPTIONS_WITH_VALUE = frozenset(
    {
        "-C",
        "-c",
        "-e",
        "-f",
        "-i",
        "-r",
        "-t",
        "--abi",
        "--cache-dir",
        "--config-settings",
        "--constraint",
        "--editable",
        "--extra-index-url",
        "--find-links",
        "--global-option",
        "--implementation",
        "--index-url",
        "--log",
        "--no-binary",
        "--only-binary",
        "--platform",
        "--prefix",
        "--progress-bar",
        "--proxy",
        "--python",
        "--python-version",
        "--requirement",
        "--retries",
        "--root",
        "--src",
        "--target",
        "--timeout",
        "--trusted-host",
        "--upgrade-strategy",
    }
)

_COMMAND_SEPARATORS = frozenset({"&&", "||", ";", "|", "&", "(", ")"})
_REDIRECTIONS = frozenset({">", ">>", "<", "<<", ">&", "<&", ">|", "&>"})
_ARCHIVE_SUFFIXES = (".whl", ".tar.gz", ".tgz", ".zip", ".tar.bz2")

_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_VARIABLE = re.compile(r"\$\{(\w+)\}|\$(\w+)")
_PIP_COMMAND = re.compile(r"pip(?:\d+(?:\.\d+)?)?")
_PYTHON_COMMAND = re.compile(r"python(?:\d+(?:\.\d+)?)?")
_REQUIREMENT = re.compile(r"([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(\[[^\]]*\])?\s*(.*)", re.DOTALL)


@dataclass(frozen=True)
class PinFinding:
    """One unpinned reference: ``line`` is the 1-based line its instruction starts on."""

    path: str
    line: int
    rule: str
    severity: str
    subject: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _finding(path: str, line: int, rule: str, subject: str, message: str) -> PinFinding:
    return PinFinding(path, line, rule, _SEVERITY[rule], subject, message)


def _check_image(path: str, line: int, image: str) -> list[PinFinding]:
    if "$" in image:
        return [_finding(path, line, "base_image_unresolved", image, f"base image {image} is set by a build argument")]
    name, _, digest = image.partition("@")
    if digest and _DIGEST.fullmatch(digest):
        return []
    slash = name.rfind("/")
    colon = name.rfind(":")
    tag = name[colon + 1 :] if colon > slash else ""
    if not tag:
        return [_finding(path, line, "base_image_untagged", image, f"base image {image} has no tag and floats on latest")]
    if tag.lower() == "latest":
        return [_finding(path, line, "base_image_latest", image, f"base image {image} uses the latest tag")]
    return []


def _check_from(path: str, item: dict, global_args: dict[str, str], stages: set[str]) -> list[PinFinding]:
    tokens = [token for token in item["args"].split() if not token.startswith("--")]
    if not tokens:
        return []
    image = _VARIABLE.sub(lambda m: global_args.get(m.group(1) or m.group(2), m.group(0)), tokens[0])
    known_stage = image.lower() in stages
    if len(tokens) >= 3 and tokens[1].lower() == "as":
        stages.add(tokens[2].lower())
    if known_stage or image.lower() == "scratch":
        return []
    return _check_image(path, item["line"], image)


def _shell_commands(args: str) -> list[list[str]]:
    """Split a shell-form ``RUN`` into commands; raises ``ValueError`` on bad quoting."""
    lexer = shlex.shlex(args, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    commands: list[list[str]] = [[]]
    skip_next = False
    for token in lexer:
        if skip_next:
            skip_next = False
        elif token in _COMMAND_SEPARATORS:
            commands.append([])
        elif token in _REDIRECTIONS:
            # Drop a file descriptor such as the 2 in ``2>&1`` and skip the target.
            if commands[-1] and commands[-1][-1].isdigit():
                commands[-1].pop()
            skip_next = True
        else:
            commands[-1].append(token)
    return [command for command in commands if command]


def _exec_form(args: str) -> list[str] | None:
    try:
        value = json.loads(args)
    except ValueError:
        return None
    if isinstance(value, list) and all(isinstance(token, str) for token in value):
        return value
    return None


def _skip_options(tokens: list[str], start: int) -> int:
    """Return the index of the first non-option token at or after ``start``."""
    index = start
    while index < len(tokens) and tokens[index].startswith("-"):
        index += 2 if tokens[index] in _OPTIONS_WITH_VALUE else 1
    return index


def _install_arguments(command: list[str]) -> list[str] | None:
    """Return the arguments after ``install`` when ``command`` runs ``pip install``."""
    for index, token in enumerate(command):
        program = token.rsplit("/", 1)[-1]
        if _PIP_COMMAND.fullmatch(program):
            after = index + 1
        elif (
            _PYTHON_COMMAND.fullmatch(program)
            and command[index + 1 : index + 2] == ["-m"]
            and command[index + 2 : index + 3] == ["pip"]
        ):
            after = index + 3
        else:
            continue
        subcommand = _skip_options(command, after)
        if command[subcommand : subcommand + 1] == ["install"]:
            return command[subcommand + 1 :]
        return None
    return None


def _package_specifiers(arguments: list[str]) -> list[str]:
    specifiers = []
    index = 0
    while index < len(arguments):
        token = arguments[index]
        if token.startswith("-"):
            index += 2 if token in _OPTIONS_WITH_VALUE else 1
            continue
        specifiers.append(token)
        index += 1
    return specifiers


def _check_specifier(path: str, line: int, specifier: str) -> list[PinFinding]:
    lowered = specifier.lower()
    if "/" in specifier or "\\" in specifier or specifier.startswith(".") or lowered.endswith(_ARCHIVE_SUFFIXES):
        return []
    match = _REQUIREMENT.fullmatch(specifier)
    if match is None:
        return []
    version = match.group(3).split(";", 1)[0].strip()
    if not version:
        return [_finding(path, line, "pip_unpinned", specifier, f"pip package {specifier} has no version pin")]
    exact = version.startswith("===") or (version.startswith("==") and "*" not in version and "," not in version)
    if exact:
        return []
    return [_finding(path, line, "pip_loose_version", specifier, f"pip package {specifier} uses a loose version {version}")]


def _check_run(path: str, item: dict) -> list[PinFinding]:
    args = item["args"]
    exec_tokens = _exec_form(args) if args.startswith("[") else None
    if exec_tokens is not None:
        commands = [exec_tokens]
    else:
        try:
            commands = _shell_commands(args)
        except ValueError:
            return [_finding(path, item["line"], "run_unparseable", args, "RUN instruction has unbalanced quoting")]
    findings = []
    for command in commands:
        arguments = _install_arguments(command)
        if arguments is None:
            continue
        for specifier in _package_specifiers(arguments):
            findings.extend(_check_specifier(path, item["line"], specifier))
    return findings


def _sort_key(finding: PinFinding) -> tuple[str, int, int, str]:
    return (finding.path, finding.line, _RULE_ORDER[finding.rule], finding.subject)


def check_dockerfile(text: str, path: str = "Dockerfile") -> list[PinFinding]:
    """Return the unpinned base images and pip packages in the Dockerfile ``text``.

    ``path`` is only used to label findings. Raises ``TypeError`` when ``text``
    or ``path`` is not a string and ``ValueError`` when ``path`` is blank.
    """
    if not isinstance(text, str):
        raise TypeError(f"Dockerfile text must be a string, not {type(text).__name__}")
    if not isinstance(path, str):
        raise TypeError(f"Dockerfile path must be a string, not {type(path).__name__}")
    if not path.strip():
        raise ValueError("Dockerfile path must not be blank")
    findings: list[PinFinding] = []
    global_args: dict[str, str] = {}
    stages: set[str] = set()
    seen_from = False
    for item in parse_instructions(text):
        if item["instruction"] == "ARG" and not seen_from:
            for token in item["args"].split():
                key, has_default, value = token.partition("=")
                if has_default:
                    global_args[key] = value.strip("\"'")
        elif item["instruction"] == "FROM":
            seen_from = True
            findings.extend(_check_from(path, item, global_args, stages))
        elif item["instruction"] == "RUN":
            findings.extend(_check_run(path, item))
    return sorted(findings, key=_sort_key)


def check_dockerfiles(files: Mapping[str, str]) -> list[PinFinding]:
    """Check every Dockerfile in ``files``, a mapping of repository-relative path to text."""
    if not isinstance(files, Mapping):
        raise TypeError(f"files must be a mapping of path to text, not {type(files).__name__}")
    findings: list[PinFinding] = []
    for path in sorted(files):
        findings.extend(check_dockerfile(files[path], path))
    return sorted(findings, key=_sort_key)


def render_markdown(findings: list[PinFinding]) -> str:
    """Render ``findings`` as a Markdown report signed by the Ormas team."""
    errors = sum(1 for finding in findings if finding.severity == ERROR)
    warnings = len(findings) - errors
    lines = ["# Dockerfile pin check", ""]
    if findings:
        lines.append(f"{len(findings)} finding(s): {errors} error(s), {warnings} warning(s).")
        lines.extend(["", "| Path | Line | Rule | Severity | Message |", "| --- | --- | --- | --- | --- |"])
        for finding in findings:
            message = finding.message.replace("|", "\\|")
            lines.append(f"| {finding.path} | {finding.line} | {finding.rule} | {finding.severity} | {message} |")
    else:
        lines.append("All base images and pip packages are pinned.")
    lines.extend(["", "The Ormas team", ""])
    return "\n".join(lines)
