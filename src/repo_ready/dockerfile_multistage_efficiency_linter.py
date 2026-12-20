"""Lint a multi-stage Dockerfile for redundant stages, missed cache reuse and a bloated build context.

Pure standard library.  :func:`lintDockerfileMultistage` takes the text of one
Dockerfile and returns a JSON-serializable result dict whose ``findings`` are
:class:`MultistageFinding` records sorted by line, rule and message, so the
same input always yields the same output.  An empty Dockerfile, a comment-only
Dockerfile and a Dockerfile without any ``FROM`` instruction are clean: there
is no stage to evaluate.  ``FROM scratch`` is a real stage; nothing is
reported about its base image.

Instructions are read the way Docker reads them: keywords are case-insensitive,
a line ending in ``\\`` continues on the next line (a leading ``# escape=``
directive changes the escape character), and blank or comment lines between
continued lines are ignored.  A backslash at the end of a line and the newline
that follows it are both removed and the next line is appended verbatim, so a
continuation after a blank keeps the words apart and a continuation inside a
word joins the two halves.  A finding reports the 1-based line on which its
instruction starts.

Stages
------
Every ``FROM`` opens a stage: ``FROM [--platform=...] image [AS name]``.  A
stage is named ``name`` (lower-cased) or ``stage-<n>`` (the 1-based stage
number) when unnamed.  ``ARG`` declarations before the first ``FROM`` are
global and in scope for every ``FROM`` and every stage; an ``ARG`` inside a
stage is in scope for the rest of that stage only.  ``$VAR``, ``${VAR}`` and
``${VAR:-default}`` in a ``--from`` reference or a ``COPY`` source are
resolved from the in-scope defaults; an unknown variable is left as written.

``COPY --from=X`` and ``RUN --mount=...from=X`` reference stage ``X`` when
``X`` is a previously declared stage name or a stage index (``0`` is the first
stage); any other reference is an external image and is not a stage.

A stage is used (``used`` in ``stages``) when the final stage reaches it by
following ``COPY --from`` and ``RUN --mount=...from=`` references backward; a
stage reachable only through another unused stage is redundant too.  A stage
that inherits an earlier stage with ``FROM <stage>`` starts out with that
stage's instructions, and the inherited instructions are analysed as part of
the inheriting stage.

Rules
-----
``redundant_stage`` (info)
    A non-final stage the final stage never uses directly or indirectly
    through ``COPY --from`` or ``RUN --mount=...from=``.  Reported on the
    stage's ``FROM`` line; the message names the stage.  A duplicate stage is
    not reported as redundant as well; the first stage of a duplicated run
    still is, when nothing uses it.
``duplicate_stage`` (warning)
    A stage (other than the first occurrence) whose instruction body --
    keywords and arguments after continuation folding, ``FROM`` excluded --
    is identical to an earlier stage.  Reported once, on the later stage's
    ``FROM`` line.
``missing_cache_mount`` (warning)
    A ``RUN`` that installs or downloads dependencies (``pip install``,
    ``npm ci``, ``apt-get install``, ``apk add``, ``go mod download``,
    ``cargo fetch``, ``bundle install``, ...) and has no ``--mount=type=cache``
    BuildKit cache mount.  One finding per such ``RUN``.
``install_before_manifest_copy`` (info)
    A stage runs an install without first copying a dependency manifest
    (``requirements.txt``, ``pyproject.toml``, ``package.json``, ``go.mod``,
    ``Cargo.toml``, ``Gemfile``, ``pom.xml``, ...) into the stage, or copies
    the manifest only after the first install.  Copying the manifest first
    lets the install layer be reused when source files change.  Reported once
    per stage on its first uncached install.
``missing_builder_cache_reuse`` (warning)
    The final stage installs dependencies in a ``RUN`` without a cache mount
    and does not reuse an installed tree through ``COPY --from=<builder>``
    (a copy whose sources name ``node_modules``, ``site-packages``,
    ``dist-packages``, ``.venv``, ``venv`` or ``vendor``), so the install
    work is not shared through a builder stage.  Reported once on the final
    stage's first uncached install line.
``unnecessary_copy_all`` (warning)
    A ``COPY`` or ``ADD`` copies the whole build context (source ``.``,
    ``./`` or ``*``) without a ``--from`` stage.  Reported once per such
    instruction, on its own line; duplicate stages do not repeat the finding
    their first occurrence already got.
``oversized_build_context`` (warning)
    The build context is large by construction: more than :data:`MAX_STAGES`
    stages, more than :data:`MAX_STAGE_COPY_SOURCES` distinct context sources
    across all ``COPY``/``ADD`` instructions, a supplied ``contextBytes``
    larger than ``maxContextBytes``, or a whole-context copy whose
    ``.dockerignore`` (when one is supplied) does not exclude every path in
    :data:`HEAVY_CONTEXT_PATHS`.  Reported once on the first whole-context
    copy line when one exists, otherwise on the final stage's ``FROM`` line
    (or line 1 when the Dockerfile has no stages but exceeds the size
    threshold).

The score starts at 100 and loses :data:`DEFAULT_THRESHOLDS` points per
finding, never below 0; ``ok`` is true only when there are no findings.  The
result dict has these keys:

``findings``
    ``MultistageFinding`` objects sorted by line, :data:`RULES` order, message.
``totals``
    Number of findings per rule in :data:`RULES` order.
``severity_totals``
    Number of findings per severity in :data:`SEVERITIES` order.
``total``
    Number of findings.
``score`` / ``ok``
    Efficiency score and whether the Dockerfile is clean.
``stages``
    ``{"name", "index", "line", "image", "used"}`` per stage, in file order;
    ``index`` is zero-based and ``used`` says whether the stage is the final
    stage or is reached from it through ``COPY --from`` / ``RUN --mount``.
``final_stage``
    Name of the final stage, or ``None``.
``context_sources``
    Sorted distinct non-root build-context sources referenced by ``COPY``/``ADD``.
``has_dockerignore``
    Whether a non-empty ``.dockerignore`` was supplied.  ``dockerignore=None``
    means none is available (unknown, not necessarily missing); pass ``""``
    or ``[]`` for an absent or empty ``.dockerignore``.
``summary``
    The same mapping without ``findings``: ``{"total", "totals",
    "severity_totals", "score", "ok", "stages", "final_stage",
    "context_sources", "has_dockerignore"}``.
"""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, field

__all__ = [
    "DEFAULT_EXCLUDES",
    "DEFAULT_THRESHOLDS",
    "HEAVY_CONTEXT_PATHS",
    "INFO",
    "MANIFEST_FILES",
    "MAX_STAGES",
    "MAX_STAGE_COPY_SOURCES",
    "ROOT_COPY_SOURCES",
    "RULE_SEVERITIES",
    "RULES",
    "SEVERITIES",
    "STAGE_PREFIX",
    "WARNING",
    "MultistageFinding",
    "lintDockerfileMultistage",
]

INFO = "info"
WARNING = "warning"

#: Finding severities, most severe first.
SEVERITIES = (WARNING, INFO)
_SEVERITY_ORDER = {severity: index for index, severity in enumerate(SEVERITIES)}

#: Rule identifiers, in the order findings on the same line are reported.
RULES = (
    "redundant_stage",
    "duplicate_stage",
    "missing_cache_mount",
    "install_before_manifest_copy",
    "missing_builder_cache_reuse",
    "unnecessary_copy_all",
    "oversized_build_context",
)
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

#: Severity reported for each rule.
RULE_SEVERITIES: dict[str, str] = {
    "redundant_stage": INFO,
    "duplicate_stage": WARNING,
    "missing_cache_mount": WARNING,
    "install_before_manifest_copy": INFO,
    "missing_builder_cache_reuse": WARNING,
    "unnecessary_copy_all": WARNING,
    "oversized_build_context": WARNING,
}

#: Points taken off a score of 100 per finding, by rule.
DEFAULT_THRESHOLDS: dict[str, int] = {
    "redundant_stage": 5,
    "duplicate_stage": 15,
    "missing_cache_mount": 10,
    "install_before_manifest_copy": 10,
    "missing_builder_cache_reuse": 10,
    "unnecessary_copy_all": 10,
    "oversized_build_context": 20,
}

#: Prefix of the generated name of an unnamed stage (``stage-1`` is the first).
STAGE_PREFIX = "stage-"

#: More stages than this in one Dockerfile makes the build graph oversized.
MAX_STAGES = 8

#: More distinct context sources than this across all COPY/ADD makes the context oversized.
MAX_STAGE_COPY_SOURCES = 16

#: Sources that mean "copy the whole build context".
ROOT_COPY_SOURCES = frozenset({".", "./", "*"})

#: Paths a ``.dockerignore`` should exclude from the build context.
HEAVY_CONTEXT_PATHS: tuple[str, ...] = (
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "target",
    "dist",
    "build",
    ".tox",
    ".nox",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    "coverage",
)

#: Recommended ``.dockerignore`` entries covering :data:`HEAVY_CONTEXT_PATHS`.
DEFAULT_EXCLUDES: tuple[str, ...] = (
    ".git",
    "**/__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "target",
    "dist",
    "build",
    ".tox",
    ".nox",
    ".mypy_cache",
    ".pytest_cache",
    "coverage",
)

#: Dependency manifests that should be copied before an install command.
MANIFEST_FILES: frozenset[str] = frozenset(
    {
        "requirements.txt",
        "requirements-dev.txt",
        "constraints.txt",
        "pyproject.toml",
        "poetry.lock",
        "uv.lock",
        "Pipfile",
        "Pipfile.lock",
        "package.json",
        "package-lock.json",
        "npm-shrinkwrap.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "go.mod",
        "go.sum",
        "Cargo.toml",
        "Cargo.lock",
        "Gemfile",
        "Gemfile.lock",
        "composer.json",
        "composer.lock",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "mix.exs",
        "mix.lock",
    }
)
_MANIFEST_SUFFIXES = (".csproj", ".fsproj", ".vbproj")

#: Commands that install or download dependencies.
_INSTALL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pattern, re.IGNORECASE))
    for label, pattern in (
        ("pip", r"\b(?:pip|pip3|python3?(?:\.\d+)?\s+-m\s+pip)\s+(?:install|download|wheel)\b"),
        ("uv", r"\buv\s+(?:pip\s+install|sync|add)\b"),
        ("poetry", r"\bpoetry\s+(?:install|sync)\b"),
        ("npm", r"\bnpm\s+(?:ci|install|i|add)\b"),
        ("yarn", r"\byarn\s+(?:install|add)\b"),
        ("pnpm", r"\bpnpm\s+(?:install|i|add)\b"),
        ("apt-get", r"\bapt-get\s+install\b"),
        ("apt", r"\bapt\s+install\b"),
        ("apk", r"\bapk\s+(?:add|upgrade)\b"),
        ("composer", r"\bcomposer\s+install\b"),
        ("bundle", r"\bbundle\s+install\b"),
        ("cargo", r"\bcargo\s+(?:build|fetch|install|test|check)\b"),
        ("go", r"\bgo\s+(?:get|mod\s+download)\b"),
        ("gem", r"\bgem\s+install\b"),
        ("maven", r"\bmvn\s+(?:package|install|compile|dependency:go-offline)\b"),
        ("gradle", r"\b(?:gradle|gradlew|\./gradlew)\s+(?:build|assemble|dependencies)\b"),
        ("dotnet", r"\bdotnet\s+(?:restore|build)\b"),
        ("conda", r"\bconda\s+(?:install|env\s+update|create)\b"),
    )
)

#: Shell operators that separate one command from the next inside a ``RUN``.
_SHELL_SEPARATORS = frozenset({"&&", "||", ";", "|", "&"})
_CACHE_MOUNT = re.compile(r"--mount=[^\s]*\btype=cache\b")
_FROM_FLAG = re.compile(r"--from=(?P<ref>[^\s,]+)")
_MOUNT_FROM = re.compile(r"--mount=[^\s]*\bfrom=(?P<ref>[^\s,]+)")
_DIGITS = re.compile(r"\d+")
_VARIABLE = re.compile(r"\$\{(\w+)(?:(:?-)([^}]*))?\}|\$(\w+)")


@dataclass(frozen=True)
class MultistageFinding:
    """One multi-stage efficiency problem found in a Dockerfile.

    ``line`` is the 1-based line on which the offending instruction starts,
    ``rule`` is one of :data:`RULES`, ``severity`` is one of
    :data:`SEVERITIES`, ``stage`` is the name of the stage the finding
    belongs to and ``message`` names the offending stage, command or path.
    """

    line: int
    rule: str
    severity: str
    stage: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return asdict(self)


@dataclass(frozen=True)
class _Instruction:
    keyword: str
    args: str
    line: int


@dataclass
class _Stage:
    name: str
    index: int
    from_line: int
    image: str
    instructions: list[_Instruction] = field(default_factory=list)
    used: bool = False


def _escape_character(text: str) -> str:
    """Return the escape character set by a leading ``# escape=`` parser directive."""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        if not stripped.startswith("#"):
            break
        match = re.match(r"^#\s*escape\s*=\s*(\S)\s*$", stripped, re.IGNORECASE)
        if match:
            return match.group(1)
    return "\\"


def _logical_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(first line, content)`` per logical line, folding line continuations.

    A backslash at the end of a line and the newline that follows it are both
    removed, and the continuation line is appended verbatim after the
    leading whitespace of the continued line is stripped: ``RUN pip install
    \\`` + ``flask`` reads ``RUN pip install flask`` and ``foo\\`` + ``bar``
    reads ``foobar``.  Blank and comment lines are ignored wherever they
    appear, so parser directives (``# escape=``, ``# syntax=``, ``# check=``)
    at the top of the file are never taken for instructions.
    """
    escape = _escape_character(text)
    start = 0
    parts: list[str] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            # Comment and blank lines are not instructions, whether they appear
            # between continued lines or are parser directives at the top.
            continue
        if not parts:
            start = number
        if stripped.endswith(escape) and not stripped.endswith(escape * 2):
            before = stripped[: -len(escape)]
            # Dockerfile reference: a backslash at the end of a line is replaced
            # by nothing; the following line is appended verbatim.  When the
            # backslash follows a blank, the blank itself separates the words.
            parts.append(before)
            continue
        parts.append(stripped)
        yield start, "".join(parts)
        parts = []
    if parts:
        yield start, " ".join(parts)


def _logical_instructions(text: str) -> Iterator[_Instruction]:
    """Yield one instruction per logical line."""
    for line, content in _logical_lines(text):
        keyword, _, args = content.partition(" ")
        yield _Instruction(keyword.upper(), args.strip(), line)


def _split_words(text: str) -> list[str]:
    """Split ``text`` on whitespace, honouring shell-like quotes when they are balanced."""
    try:
        return shlex.split(text, posix=True)
    except ValueError:
        return text.split()


def _normalise_source(source: str) -> str:
    """Return a comparable form of a COPY/ADD source path."""
    cleaned = source.strip().strip("\"'").replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.rstrip("/") or "."


def _is_root_source(source: str) -> bool:
    return source.strip().strip("\"'") in ROOT_COPY_SOURCES or _normalise_source(source) == "."


def _expand_variables(value: str, scope: Mapping[str, str]) -> str:
    """Substitute ``$NAME``, ``${NAME}`` and ``${NAME:-default}`` from ``scope``."""

    def replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(4)
        if name in scope:
            return scope[name]
        if match.group(2) is not None:
            return match.group(3)
        return match.group(0)

    return _VARIABLE.sub(replace, value)


def _arg_assignments(args: str) -> list[tuple[str, str | None]]:
    """Return ``(name, default)`` pairs from an ``ARG`` instruction."""
    pairs: list[tuple[str, str | None]] = []
    for token in _split_words(args):
        name, has_default, value = token.partition("=")
        name = name.strip()
        if name:
            pairs.append((name, value.strip("\"'") if has_default else None))
    return pairs


def _parse_from(args: str) -> tuple[str, str]:
    """Return ``(image, alias)`` from a ``FROM`` instruction's arguments, ignoring flags."""
    positional: list[str] = []
    for token in _split_words(args):
        if token.startswith("--") and not positional:
            continue
        positional.append(token)
    if not positional:
        return "", ""
    image = positional[0]
    alias = positional[2] if len(positional) >= 3 and positional[1].upper() == "AS" else ""
    return image, alias


def _copy_flags_and_positionals(args: str) -> tuple[list[str], list[str]]:
    """Return ``(flags, positionals)`` for a COPY/ADD instruction, expanding JSON arrays."""
    stripped = args.strip()
    if stripped.startswith("["):
        try:
            values = json.loads(stripped)
        except ValueError:
            values = None
        if isinstance(values, list) and all(isinstance(item, str) for item in values):
            return [], list(values)
        # JSON continuation of a Dockerfile is not valid JSON: treat as plain text.
    tokens = _split_words(stripped)
    flags: list[str] = []
    positionals: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("--"):
            if token == "--from" and index + 1 < len(tokens):
                flags.append(f"--from={tokens[index + 1]}")
                index += 2
                continue
            flags.append(token)
        else:
            positionals.append(token)
        index += 1
    return flags, positionals


def _copy_sources(positionals: list[str]) -> list[str]:
    sources = positionals[:-1] if len(positionals) > 1 else []
    return [source for source in sources if not source.startswith("<<")]


def _run_command_text(args: str) -> str:
    """Return the shell text of a ``RUN`` instruction with its leading ``--flags`` removed."""
    text = args.strip()
    while text.startswith("--"):
        token, _, rest = text.partition(" ")
        if not rest:
            return ""
        text = rest.lstrip()
    return text


def _split_shell(tokens: list[str]) -> list[list[str]]:
    """Group shell tokens into simple commands separated by control operators."""
    commands: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token in _SHELL_SEPARATORS:
            if current:
                commands.append(current)
                current = []
            continue
        current.append(token)
    if current:
        commands.append(current)
    return commands


def _run_command_argv(args: str) -> list[list[str]]:
    """Return the shell commands of a ``RUN`` instruction, each as its argv list.

    A ``RUN`` that carries a heredoc (``<<EOF`` ... ``EOF``) returns only the
    commands written before ``<<``: the body is script input and never treated
    as a package install.
    """
    command_text = _run_command_text(args)
    if "<<" in command_text:
        head = command_text.partition("<<")[0]
        if not head.strip():
            return []
        try:
            return _split_shell(shlex.split(head, posix=True))
        except ValueError:
            return _split_shell(head.split())
    try:
        tokens = shlex.split(command_text, posix=True)
    except ValueError:
        tokens = command_text.split()
    return _split_shell(tokens)


_SHELL_KEYWORDS = frozenset({"if", "then", "else", "elif", "do", "while", "until", "!", "{", "(", "time"})
_ENV_WRAPPER = frozenset({"env", "sudo", "exec", "command", "nohup"})
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def _command_argv(argv: list[str]) -> list[str]:
    """Return ``argv`` without leading shell keywords, ``env``/``sudo`` wrappers and assignments."""
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in _SHELL_KEYWORDS or _ASSIGNMENT.match(token):
            index += 1
            continue
        if token in _ENV_WRAPPER:
            index += 1
            while index < len(argv) and (_ASSIGNMENT.match(argv[index]) or argv[index].startswith("-")):
                index += 1
            continue
        break
    return argv[index:]


def _install_labels(args: str) -> list[str]:
    """Return the package managers of the install commands in a ``RUN``, in order.

    A command is judged by its argv with leading shell keywords, ``env`` and
    ``sudo`` wrappers and variable assignments removed, and an ``echo`` or
    ``printf`` that merely prints ``pip install`` is not mistaken for an
    install.
    """
    labels: list[str] = []
    for argv in _run_command_argv(args):
        argv = _command_argv(argv)
        if not argv or argv[0] in {"echo", "printf", ":"}:
            continue
        command = " ".join(argv)
        for label, pattern in _INSTALL_PATTERNS:
            if pattern.search(command):
                labels.append(label)
                break
    return labels


#: Last path components of installed dependency trees copied from a builder stage.
_DEPENDENCY_TREE_NAMES = frozenset(
    {
        "node_modules",
        "site-packages",
        "dist-packages",
        ".venv",
        "venv",
        "vendor",
    }
)


def _is_dependency_copy(positionals: list[str], scope: Mapping[str, str]) -> bool:
    """Whether a ``COPY --from=<builder>`` copies an installed dependency tree.

    The sources of a ``COPY`` (everything but the destination) are checked for
    a path component that names an installed dependency tree
    (:data:`_DEPENDENCY_TREE_NAMES`).  A plain ``COPY --from=build /src /app``
    of application files is not a dependency copy.
    """
    sources = [source for source in _copy_sources(positionals) if not source.startswith("<<")]
    for source in sources:
        expanded = _expand_variables(source, scope).replace("\\", "/")
        parts = [part for part in expanded.split("/") if part and part not in {".", ".."}]
        if any(part in _DEPENDENCY_TREE_NAMES for part in parts):
            return True
    return False


def _is_manifest_source(source: str) -> bool:
    name = source.replace("\\", "/").rsplit("/", 1)[-1]
    return name in MANIFEST_FILES or name.endswith(_MANIFEST_SUFFIXES)


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """Compile a path glob where ``*`` stays inside one segment and ``**`` spans segments."""
    segments = [segment for segment in pattern.split("/") if segment]
    body = ""
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == "**":
            body += ".*"
            if not last:
                body += "/?"
            continue
        for char in segment:
            if char == "*":
                body += "[^/]*"
            elif char == "?":
                body += "[^/]"
            else:
                body += re.escape(char)
        if not last:
            # ``**`` already allows the separating slash, so skip it after a ``**``.
            if segments[index + 1] == "**":
                body += "/?"
            else:
                body += "/"
    return re.compile("^" + body + "$")


def _parse_dockerignore(text: str) -> list[tuple[str, bool]]:
    """Return ``(pattern, negated)`` pairs from a ``.dockerignore`` text, with compiled matchers."""
    patterns: list[tuple[str, bool]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:].strip()
        if not line:
            continue
        cleaned = line.replace("\\", "/")
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        cleaned = cleaned.strip("/")
        if cleaned:
            patterns.append((cleaned, negated))
    return patterns


def _ignore_pattern_matches(pattern: str, path: str) -> bool:
    """Whether a ``.dockerignore`` pattern matches ``path`` or one of its ancestor directories."""
    if pattern in {"*", "**"}:
        return True
    regex = _glob_regex(pattern)
    parts = path.split("/")
    for length in range(1, len(parts) + 1):
        candidate = "/".join(parts[:length])
        if regex.match(candidate):
            return True
        if regex.match(candidate + "/"):
            return True
    return False


def _is_excluded(patterns: list[tuple[str, bool]], path: str) -> bool:
    """Evaluate ``.dockerignore`` semantics for ``path``: the last matching pattern wins."""
    excluded = False
    for pattern, negated in patterns:
        if _ignore_pattern_matches(pattern, path):
            excluded = not negated
    return excluded


def _coerce_dockerignore(dockerignore: object) -> list[list[tuple[str, bool]]] | None:
    """Return the parsed ``.dockerignore`` variants supplied, or ``None`` when none is known."""
    if dockerignore is None:
        return None
    if isinstance(dockerignore, str):
        return [_parse_dockerignore(dockerignore)]
    if isinstance(dockerignore, Mapping):
        return [_parse_dockerignore(str(value)) for value in dockerignore.values()]
    if isinstance(dockerignore, Iterable) and not isinstance(dockerignore, (bytes, bytearray)):
        return [_parse_dockerignore(str(item)) for item in dockerignore]
    raise TypeError("dockerignore must be None, a string, a mapping or an iterable of strings")


def _resolve_stage(ref: str, stages: list[_Stage], *, exclude: _Stage | None = None) -> _Stage | None:
    """Resolve a ``--from`` reference to a previously declared stage by name or index."""
    cleaned = ref.strip().strip("\"'").lower()
    if not cleaned:
        return None
    if _DIGITS.fullmatch(cleaned):
        index = int(cleaned)
        if 0 <= index < len(stages):
            stage = stages[index]
            return None if stage is exclude else stage
        return None
    for stage in stages:
        if stage.name == cleaned and stage is not exclude:
            return stage
    return None


def _finding(rule: str, line: int, stage: str | None, message: str) -> MultistageFinding:
    return MultistageFinding(line=line, rule=rule, severity=RULE_SEVERITIES[rule], stage=stage, message=message)


def _sort_key(finding: MultistageFinding) -> tuple[int, int, str]:
    return (finding.line, _RULE_ORDER.get(finding.rule, len(RULES)), finding.message)


def _stage_references(
    item: _Instruction,
    stages: list[_Stage],
    scope: Mapping[str, str],
    stage: _Stage,
) -> list[_Stage]:
    """Return the previously declared stages an instruction consumes."""
    targets: list[_Stage] = []
    if item.keyword == "COPY":
        flags, _positionals = _copy_flags_and_positionals(item.args)
        for flag in flags:
            match = _FROM_FLAG.fullmatch(flag)
            if match:
                target = _resolve_stage(_expand_variables(match.group("ref"), scope), stages, exclude=stage)
                if target is not None and target not in targets:
                    targets.append(target)
    elif item.keyword == "RUN":
        for match in _MOUNT_FROM.finditer(item.args):
            target = _resolve_stage(_expand_variables(match.group("ref"), scope), stages, exclude=stage)
            if target is not None and target not in targets:
                targets.append(target)
    return targets


def _lint_stage(
    stage: _Stage,
    stages: list[_Stage],
    global_args: Mapping[str, str],
    findings: list[MultistageFinding],
    context_sources: set[str],
    root_copy_lines: list[tuple[int, str]],
    edges: dict[str, list[str]],
    duplicates: set[int],
) -> list[_Instruction]:
    """Report the per-stage cache and layout findings; return the stage's install instructions."""
    scope = dict(global_args)
    manifest_line: int | None = None
    first_install_line: int | None = None
    manifest_issue = False
    installs: list[_Instruction] = []
    edges.setdefault(stage.name, [])
    for item in stage.instructions:
        if item.keyword == "ARG":
            for name, default in _arg_assignments(item.args):
                if default is not None:
                    scope[name] = default
                else:
                    # ``ARG NAME`` inside a stage shadows the global default:
                    # the value comes from the build, so it is unknown here.
                    scope.pop(name, None)
            continue
        for target in _stage_references(item, stages, scope, stage):
            if target.name not in edges[stage.name]:
                edges[stage.name].append(target.name)
        if item.keyword == "COPY":
            flags, positionals = _copy_flags_and_positionals(item.args)
            from_stage = any(_FROM_FLAG.fullmatch(flag) for flag in flags)
            sources = _copy_sources(positionals)
            expanded = [_expand_variables(source, scope) for source in sources]
            if from_stage and _is_dependency_copy(positionals, scope):
                # ``COPY --from=<builder> ...`` brings in an installed dependency
                # tree (site-packages, node_modules, a virtualenv): it is this
                # stage's cache-reuse step and counts as its install.
                installs.append(item)
                if first_install_line is None:
                    first_install_line = item.line
                continue
            if not from_stage:
                for _source, raw in zip(expanded, sources):
                    if "$" not in raw:
                        context_sources.add(_normalise_source(raw))
                if positionals and _is_root_source(positionals[0]):
                    root_copy_lines.append((item.line, stage.name))
                    if stage.index not in duplicates:
                        findings.append(
                            _finding(
                                "unnecessary_copy_all",
                                item.line,
                                stage.name,
                                f"stage {stage.name} copies the whole build context with {item.keyword} {positionals[0]}",
                            )
                        )
                if any(_is_manifest_source(source) for source in expanded):
                    if manifest_line is None:
                        manifest_line = item.line
            continue
        if item.keyword == "ADD":
            _flags, positionals = _copy_flags_and_positionals(item.args)
            sources = _copy_sources(positionals)
            expanded = [_expand_variables(source, scope) for source in sources]
            for _source, raw in zip(expanded, sources):
                if "$" not in raw:
                    context_sources.add(_normalise_source(raw))
            if positionals and _is_root_source(positionals[0]):
                root_copy_lines.append((item.line, stage.name))
                if stage.index not in duplicates:
                    findings.append(
                        _finding(
                            "unnecessary_copy_all",
                            item.line,
                            stage.name,
                            f"stage {stage.name} copies the whole build context with ADD {positionals[0]}",
                        )
                    )
            continue
        if item.keyword == "RUN":
            labels = _install_labels(item.args)
            if not labels:
                continue
            installs.append(item)
            if first_install_line is None:
                first_install_line = item.line
            if manifest_line is None or manifest_line > item.line:
                manifest_issue = True
            if _CACHE_MOUNT.search(item.args):
                continue
            unique_labels = list(dict.fromkeys(labels))
            findings.append(
                _finding(
                    "missing_cache_mount",
                    item.line,
                    stage.name,
                    f"stage {stage.name} runs {', '.join(unique_labels)} without --mount=type=cache",
                )
            )
    if manifest_issue and first_install_line is not None:
        findings.append(
            _finding(
                "install_before_manifest_copy",
                first_install_line,
                stage.name,
                f"stage {stage.name} installs dependencies before copying its manifest files",
            )
        )
    return installs


def _copies_from_builder(item: _Instruction, stages: list[_Stage], stage: _Stage) -> bool:
    """Whether ``item`` is a ``COPY --from=<stage>`` that reuses another stage's output."""
    if item.keyword != "COPY":
        return False
    flags, _positionals = _copy_flags_and_positionals(item.args)
    for flag in flags:
        match = _FROM_FLAG.fullmatch(flag)
        if match and _resolve_stage(match.group("ref"), stages, exclude=stage) is not None:
            return True
    return False


def _mark_used(stages: list[_Stage], edges: dict[str, list[str]]) -> None:
    """Mark the final stage and every stage it reaches through COPY --from / RUN --mount."""
    if not stages:
        return
    by_name = {stage.name: stage for stage in stages}
    stack = [stages[-1].name]
    while stack:
        name = stack.pop()
        stage = by_name.get(name)
        if stage is None or stage.used:
            continue
        stage.used = True
        stack.extend(edges.get(name, ()))
    stages[-1].used = True


def lintDockerfileMultistage(
    dockerfileText: str,
    *,
    dockerignore: object = None,
    contextBytes: int | None = None,
    maxContextBytes: int = 100 * 1024 * 1024,
    thresholds: Mapping[str, int] | None = None,
) -> dict[str, object]:
    """Lint a multi-stage Dockerfile for efficiency problems.

    ``dockerfileText`` is the Dockerfile text.  ``dockerignore`` optionally
    supplies the ``.dockerignore`` (one string, a mapping of variants, or an
    iterable of strings; ``None`` means none is known, ``""`` or ``[]`` means
    the file is absent or empty).  ``contextBytes`` is the build context size
    in bytes when it is known and ``maxContextBytes`` the size above which
    the context counts as oversized.  ``thresholds`` overrides
    :data:`DEFAULT_THRESHOLDS` per rule.

    Returns the result dict described in the module docstring.  Raises
    ``TypeError`` for a non-string Dockerfile or malformed ``dockerignore``,
    ``contextBytes`` or ``thresholds``, and ``ValueError`` for an unknown
    rule, a negative threshold, a negative ``contextBytes`` or a
    non-positive ``maxContextBytes``.
    """
    if not isinstance(dockerfileText, str):
        raise TypeError("dockerfileText must be a string")
    resolved = dict(DEFAULT_THRESHOLDS)
    if thresholds is not None:
        if not isinstance(thresholds, Mapping):
            raise TypeError("thresholds must be a mapping")
        for rule, points in thresholds.items():
            if rule not in resolved:
                raise ValueError(f"unknown rule: {rule}")
            if isinstance(points, bool) or not isinstance(points, int) or points < 0:
                raise ValueError(f"threshold for {rule} must be a non-negative integer")
            resolved[rule] = points
    if contextBytes is not None:
        if isinstance(contextBytes, bool) or not isinstance(contextBytes, int):
            raise TypeError("contextBytes must be an integer or None")
        if contextBytes < 0:
            raise ValueError("contextBytes must not be negative")
    if isinstance(maxContextBytes, bool) or not isinstance(maxContextBytes, int) or maxContextBytes <= 0:
        raise ValueError("maxContextBytes must be a positive integer")
    variants = _coerce_dockerignore(dockerignore)

    global_args: dict[str, str] = {}
    stages: list[_Stage] = []
    findings: list[MultistageFinding] = []
    for item in _logical_instructions(dockerfileText):
        if item.keyword == "FROM":
            image, alias = _parse_from(item.args)
            image = _expand_variables(image, global_args)
            index = len(stages)
            name = alias.lower() if alias else f"{STAGE_PREFIX}{index + 1}"
            stages.append(_Stage(name=name, index=index, from_line=item.line, image=image))
        elif not stages and item.keyword == "ARG":
            for name, default in _arg_assignments(item.args):
                if default is not None:
                    global_args[name] = default
        elif stages:
            stages[-1].instructions.append(item)

    # A stage that inherits another stage with ``FROM <stage>`` starts out
    # with the instructions of that stage, as Docker builds it.
    for stage in stages:
        inherited = _resolve_stage(stage.image, stages[: stage.index], exclude=stage) if stage.image else None
        if inherited is not None:
            stage.instructions = [*inherited.instructions, *stage.instructions]

    duplicates: set[int] = set()
    duplicate_messages: list[MultistageFinding] = []
    seen: dict[tuple[tuple[str, str], ...], str] = {}
    for stage in stages:
        form = tuple((item.keyword, item.args) for item in stage.instructions)
        if form in seen:
            duplicates.add(stage.index)
            duplicate_messages.append(
                _finding(
                    "duplicate_stage",
                    stage.from_line,
                    stage.name,
                    f"stage {stage.name} repeats the instructions of stage {seen[form]}",
                )
            )
        else:
            seen[form] = stage.name

    edges: dict[str, list[str]] = {}
    context_sources: set[str] = set()
    root_copy_lines: list[tuple[int, str]] = []
    stage_installs: list[list[_Instruction]] = []
    for stage in stages:
        stage_installs.append(
            _lint_stage(stage, stages, global_args, findings, context_sources, root_copy_lines, edges, duplicates)
        )
    _mark_used(stages, edges)
    findings.extend(duplicate_messages)

    # Final-stage builder reuse and duplicate / redundant stages.
    if stages:
        final = stages[-1]
        first_uncached = next(
            (
                item
                for item in stage_installs[-1]
                if not _CACHE_MOUNT.search(item.args) and not _copies_from_builder(item, stages, final)
            ),
            None,
        )
        if first_uncached is not None:
            findings.append(
                _finding(
                    "missing_builder_cache_reuse",
                    first_uncached.line,
                    final.name,
                    f"final stage {final.name} installs dependencies itself instead of copying them from a builder stage",
                )
            )

    for stage in stages:
        if stage.index in duplicates or stage.used:
            continue
        findings.append(
            _finding(
                "redundant_stage",
                stage.from_line,
                stage.name,
                f"stage {stage.name} is not used by the final stage and can be removed",
            )
        )

    # Oversized build context.
    reasons: list[str] = []
    if len(stages) > MAX_STAGES:
        reasons.append(f"{len(stages)} stages (more than {MAX_STAGES})")
    if len(context_sources) > MAX_STAGE_COPY_SOURCES:
        reasons.append(f"{len(context_sources)} context sources (more than {MAX_STAGE_COPY_SOURCES})")
    if contextBytes is not None and contextBytes > maxContextBytes:
        reasons.append(f"contextBytes {contextBytes} exceeds {maxContextBytes}")
    unexcluded: set[str] = set()
    for patterns in variants or ():
        for path in HEAVY_CONTEXT_PATHS:
            if not _is_excluded(patterns, path):
                unexcluded.add(path)
    if root_copy_lines and unexcluded:
        reasons.append("heavy paths are not excluded by .dockerignore: " + ", ".join(sorted(unexcluded)))
    if reasons:
        if root_copy_lines:
            line, stage_name = root_copy_lines[0]
        elif stages:
            line, stage_name = stages[-1].from_line, stages[-1].name
        else:
            line, stage_name = 1, None
        findings.append(_finding("oversized_build_context", line, stage_name, "oversized build context: " + "; ".join(reasons)))

    findings.sort(key=_sort_key)
    totals = {rule: sum(1 for f in findings if f.rule == rule) for rule in RULES}
    severity_totals = {severity: sum(1 for f in findings if f.severity == severity) for severity in SEVERITIES}
    score = max(0, 100 - sum(resolved[f.rule] for f in findings))
    ok = not findings
    summary: dict[str, object] = {
        "total": len(findings),
        "totals": totals,
        "severity_totals": severity_totals,
        "score": score,
        "ok": ok,
        "stages": [
            {"name": stage.name, "index": stage.index, "line": stage.from_line, "image": stage.image, "used": stage.used}
            for stage in stages
        ],
        "final_stage": stages[-1].name if stages else None,
        "context_sources": sorted(context_sources - {"."}),
        "has_dockerignore": bool(variants),
    }
    return {"findings": findings, **summary, "summary": summary}
