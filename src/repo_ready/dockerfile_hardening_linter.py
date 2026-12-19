"""Lint Dockerfile text for container hardening violations.

Pure standard library.  :func:`lintDockerfileHardening` takes the text of one
Dockerfile and returns its :class:`HardeningFinding` objects sorted by line and
rule, so the same text always yields the same output.  An empty Dockerfile, a
comment-only Dockerfile and a Dockerfile without any ``FROM`` instruction are
clean: there is no image to harden.  ``FROM scratch`` is a real stage and is
checked for ``USER`` and ``HEALTHCHECK``; its base image is skipped.

Instructions are read the way Docker reads them: keywords are case-insensitive,
a line ending in ``\\`` continues on the next line, and blank or comment lines
between continued lines are ignored.  A finding reports the 1-based line on
which its instruction starts.

Five rules are checked:

``unpinned_base_image`` (warning)
    A ``FROM`` image that is not pinned by a tag or digest, so a rebuild can
    silently pull different code: it has no tag (an implicit ``:latest``) or
    uses the ``:latest`` tag.  Any other tag (``python:3.12``,
    ``python:3.12-slim``, ``python:3``) or a digest reference
    (``image@sha256:...``) pins the image and passes.  Every stage is checked.
    ``scratch`` and references to an earlier build stage are skipped.  An
    image set through a build argument (``$BASE``, ``${BASE:-python:3.12}``)
    is resolved from the ``ARG`` defaults declared before the first ``FROM``;
    an image that still holds a variable cannot be checked and is skipped.

``secret_in_env`` (error)
    An ``ENV`` instruction that passes a secret to the image.  A key is
    secret-shaped when one of its words (split on ``_``, ``-`` and camelCase)
    is a word such as ``SECRET``, ``TOKEN`` or ``PASSWORD``, or when its name
    is a well-known compound such as ``APIKEY`` or ``PRIVATEKEY``.  Both
    Docker forms are read: the legacy ``ENV KEY value with spaces`` and the
    ``ENV KEY=value OTHER=x`` form with several assignments.  A value that is
    empty or an obvious placeholder is allowed: a value with a placeholder
    marker (``changeme``, ``dummy``, ``fill_me``, ``your``, ...), ``<...>``,
    a repeated character (``xxxx``) or a bare variable reference
    (``$OTHER``, ``${OTHER}``).

``secret_in_arg`` (error)
    An ``ARG`` instruction that declares a secret-shaped name with a default
    value (``ARG API_KEY=abc``), which records the default in the image
    history.  ``ARG API_KEY`` without a default is the recommended way to
    accept a build secret and passes, as does a placeholder default.

``missing_non_root_user`` (error)
    The final build stage has no ``USER`` instruction and so runs as root, or
    its last ``USER`` is ``root``, ``0`` or a ``root``/``0`` group such as
    ``root:root``.  Any other user passes, including a numeric uid such as
    ``10001`` and a group-qualified ``app:app``.

``missing_healthcheck`` (warning)
    The final build stage has no ``HEALTHCHECK`` instruction, or its last
    ``HEALTHCHECK`` is ``HEALTHCHECK NONE``, which disables the check.

A missing ``USER`` or missing ``HEALTHCHECK`` is reported on the line of the
``FROM`` instruction that starts the final stage, a root ``USER`` on the line
of that ``USER``, and a disabled ``HEALTHCHECK NONE`` on its own line.

Secret values are never echoed: the ``secret_in_env`` and ``secret_in_arg``
messages name the key only.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass

__all__ = [
    "ERROR",
    "RULES",
    "SECRET_NAME_PARTS",
    "SEVERITIES",
    "WARNING",
    "HardeningFinding",
    "lintDockerfileHardening",
]

ERROR = "error"
WARNING = "warning"

#: Finding severities, most severe first.
SEVERITIES = (ERROR, WARNING)

#: Rule identifiers, in the order findings on the same line are reported.
RULES = (
    "unpinned_base_image",
    "secret_in_env",
    "secret_in_arg",
    "missing_non_root_user",
    "missing_healthcheck",
)
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

#: Upper-cased words of a name that make it secret-shaped.  A name is split
#: on ``_``, ``-`` and camelCase boundaries, so ``API_KEY``, ``apiKey`` and
#: ``db-password`` are all recognised by the ``PASSWORD`` word.  ``PWD`` is
#: left out because an ``ARG PWD=/app`` names a directory, and ``KEY`` is left
#: out because ``ENV KEY=value`` is too common.
SECRET_NAME_PARTS: frozenset[str] = frozenset(
    {"CREDENTIAL", "CREDENTIALS", "PASSWD", "PASSWORD", "PASSWORDS", "SECRET", "SECRETS", "TOKEN", "TOKENS"}
)
#: Lower-cased compounds recognised without any word boundary (``APIKEY``,
#: ``PRIVATEKEY``); each contains a word from :data:`SECRET_NAME_PARTS`.
_SECRET_NAME_COMPOUNDS = frozenset({"apikey", "privatekey"})

#: Lower-cased substrings that mark a value as an obvious placeholder.
_PLACEHOLDER_MARKERS = (
    "change_me",
    "change-me",
    "changeme",
    "dummy",
    "fill_me",
    "fill-me",
    "placeholder",
    "redacted",
    "replace",
    "your",
)
_PLACEHOLDER_SHAPES = (
    re.compile(r"^<[^<>]*>$"),  # <api-token>
    re.compile(r"^\$\{[^{}]*\}$"),  # ${API_TOKEN}
    re.compile(r"^\$[A-Za-z_][A-Za-z0-9_]*$"),  # $API_TOKEN
    re.compile(r"^(.)\1*$"),  # xxxx, ****, ...
)

#: ``USER`` values that run as root: ``root`` and uid ``0``, optionally with a group.
_ROOT_USERS = frozenset({"", "root", "0"})

_ARG = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:=(.*))?$")
#: ``$NAME``, ``${NAME}``, ``${NAME:-default}``, ``${NAME-default}`` and the ``:+``/``+`` forms.
_VARIABLE = re.compile(r"\$\{(\w+)(?:(:-|:\+|-|\+)([^}]*))?\}|\$(\w+)")


@dataclass(frozen=True)
class HardeningFinding:
    """One hardening problem found in a Dockerfile.

    ``line`` is the 1-based line on which the offending instruction starts,
    ``rule`` is one of :data:`RULES`, ``severity`` is one of
    :data:`SEVERITIES` and ``message`` explains the problem.  The message
    names a key or an image and never the value of a secret.
    """

    line: int
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return asdict(self)


@dataclass(frozen=True)
class _Instruction:
    keyword: str
    args: str
    line: int


def _logical_instructions(text: str) -> Iterator[_Instruction]:
    """Yield one instruction per logical line, folding ``\\`` continuations."""
    start = 0
    parts: list[str] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not parts:
            start = number
        if stripped.endswith("\\"):
            parts.append(stripped[:-1].rstrip())
            continue
        parts.append(stripped)
        content = " ".join(part for part in parts if part)
        keyword, _, args = content.partition(" ")
        yield _Instruction(keyword.upper(), args.strip(), start)
        parts = []
    if parts:
        content = " ".join(part for part in parts if part)
        keyword, _, args = content.partition(" ")
        yield _Instruction(keyword.upper(), args.strip(), start)


def _word_tokens(name: str) -> set[str]:
    """Split a variable name into upper-cased words on ``_``, ``-`` and camelCase."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return {token for token in re.split(r"[_\-\s]+", spaced.upper()) if token}


def _is_secret_name(name: str) -> bool:
    """Whether ``name`` looks like a secret, judged by its words alone.

    The name is split into words (``API_KEY``, ``apiKey``, ``db-password``),
    and any secret word such as ``SECRET`` or ``PASSWORD`` marks it
    secret-shaped.  A name that is a well-known compound without a separator
    (``APIKEY``, ``PRIVATEKEY``) is secret-shaped too.  A plain ``KEY``
    (``ENV KEY=value``) is not secret-shaped.
    """
    if _word_tokens(name) & SECRET_NAME_PARTS:
        return True
    return name.lower().replace("_", "").replace("-", "") in _SECRET_NAME_COMPOUNDS


def _is_placeholder(value: str) -> bool:
    """Whether ``value`` is empty or an obvious placeholder rather than a secret."""
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1].strip()
    lowered = value.lower()
    if not lowered:
        return True
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return True
    return any(shape.match(lowered) for shape in _PLACEHOLDER_SHAPES)


def _leading_value(text: str) -> str:
    """Return the first possibly-quoted word of the legacy ``ENV KEY value`` form."""
    text = text.strip()
    if not text:
        return ""
    if text[0] in "\"'":
        end = text.find(text[0], 1)
        return text[1:end] if end != -1 else text[1:]
    return text.split()[0]


def _env_pairs(args: str) -> list[tuple[str, str]]:
    """Return the ``(key, value)`` pairs of an ``ENV`` instruction's arguments."""
    args = args.strip()
    if not args or args.startswith("["):
        return []
    tokens = args.split()
    if "=" not in tokens[0]:
        # Legacy form: ``ENV KEY value with spaces``.
        key, _, rest = args.partition(" ")
        key = key.strip().strip("\"'")
        return [(key, _leading_value(rest))] if key else []
    pairs: list[tuple[str, str]] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        key, sep, value = token.partition("=")
        if not sep:
            continue
        if value[:1] in ("'", '"') and not (len(value) >= 2 and value[-1] == value[0]):
            quote = value[0]
            value = value[1:]
            while index < len(tokens):
                part = tokens[index]
                index += 1
                if part.endswith(quote):
                    value += " " + part[:-1]
                    break
                value += " " + part
        elif len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        key = key.strip().strip("\"'")
        if key:
            pairs.append((key, value))
    return pairs


def _arg_pairs(args: str) -> list[tuple[str, str | None]]:
    """Return the ``(name, default)`` pairs of an ``ARG`` instruction."""
    pairs: list[tuple[str, str | None]] = []
    for token in args.split():
        match = _ARG.match(token)
        if not match:
            continue
        name, default = match.group(1), match.group(2)
        if default is not None:
            default = default.strip()
            if len(default) >= 2 and default[0] == default[-1] and default[0] in "\"'":
                default = default[1:-1]
        pairs.append((name, default))
    return pairs


def _resolve_variables(text: str, variables: dict[str, str]) -> str:
    """Substitute ``$NAME``, ``${NAME}``, ``${NAME:-default}`` and ``${NAME-default}``."""
    for _ in range(32):
        changed = False

        def substitute(match: re.Match[str]) -> str:
            nonlocal changed
            braced, operator, operand, bare = match.groups()
            name = braced or bare
            value = variables.get(name)
            if operator is None:
                if value is None:
                    return match.group(0)
                changed = True
                return value
            if operator.startswith(":"):
                is_set = value is not None and value != ""
            else:
                is_set = value is not None
            changed = True
            if operator.endswith("-"):
                return value if is_set else operand
            return operand if is_set else ""

        text = _VARIABLE.sub(substitute, text)
        if not changed:
            break
    return text


def _from_parts(args: str) -> tuple[str, str]:
    """Return ``(image, stage_name)`` from ``FROM`` arguments; the stage is empty when unnamed.

    Flags such as ``--platform=linux/amd64`` are skipped and the image is the
    first token that is not a flag.  The stage name follows the ``AS`` token.
    """
    tokens = [token for token in args.split() if not token.startswith("--")]
    if not tokens:
        return "", ""
    image = tokens[0]
    stage = ""
    for index, token in enumerate(tokens[1:], start=1):
        if token.lower() == "as" and index + 1 < len(tokens):
            stage = tokens[index + 1]
            break
    return image, stage


def _split_image(image: str) -> tuple[str, str, str]:
    """Return ``(repository, tag, digest)`` for an image reference.

    A colon separates a tag only in the last path component, so
    ``localhost:5000/team/app`` has no tag and ``localhost:5000/team/app:1.2``
    has tag ``1.2``.
    """
    name, _, digest = image.partition("@")
    repository, slash, last = name.rpartition("/")
    repository_name, colon, tag = last.partition(":")
    if not colon:
        return name, "", digest
    return repository + slash + repository_name, tag, digest


def _unpinned_reason(image: str) -> str | None:
    """Explain why ``image`` is not pinned by tag or digest, or return ``None``."""
    repository, tag, digest = _split_image(image)
    if digest:
        return None
    if not tag:
        return f"base image {repository} has no tag (implicit latest)"
    if tag.lower() == "latest":
        return f"base image {repository}:{tag} uses the latest tag"
    return None


def _base_image_findings(instructions: list[_Instruction]) -> list[HardeningFinding]:
    findings: list[HardeningFinding] = []
    global_args: dict[str, str] = {}
    stages: set[str] = set()
    seen_from = False
    for instruction in instructions:
        if instruction.keyword == "ARG" and not seen_from:
            for name, default in _arg_pairs(instruction.args):
                if default is not None:
                    global_args[name] = default
            continue
        if instruction.keyword != "FROM":
            continue
        seen_from = True
        raw_image, stage = _from_parts(instruction.args)
        if not raw_image:
            continue
        known_stage = raw_image.lower() in stages
        if stage:
            stages.add(stage.lower())
        image = _resolve_variables(raw_image, global_args).strip()
        if known_stage or image.lower() == "scratch":
            continue
        if "$" in image:
            # An unresolved build argument cannot be judged; skip it silently.
            continue
        reason = _unpinned_reason(image)
        if reason:
            findings.append(HardeningFinding(instruction.line, "unpinned_base_image", WARNING, reason))
    return findings


def _secret_findings(instructions: list[_Instruction]) -> list[HardeningFinding]:
    findings: list[HardeningFinding] = []
    for instruction in instructions:
        if instruction.keyword == "ENV":
            for key, value in _env_pairs(instruction.args):
                if _is_secret_name(key) and not _is_placeholder(value):
                    findings.append(
                        HardeningFinding(
                            instruction.line,
                            "secret_in_env",
                            ERROR,
                            f"ENV passes secret {key} to the image",
                        )
                    )
        elif instruction.keyword == "ARG":
            for name, default in _arg_pairs(instruction.args):
                if default is not None and _is_secret_name(name) and not _is_placeholder(default):
                    findings.append(
                        HardeningFinding(
                            instruction.line,
                            "secret_in_arg",
                            ERROR,
                            f"ARG declares secret {name} with a default value",
                        )
                    )
    return findings


def _final_stage(instructions: list[_Instruction]) -> list[_Instruction]:
    """Return the instructions of the last build stage, starting at its ``FROM``."""
    stage: list[_Instruction] = []
    for instruction in instructions:
        if instruction.keyword == "FROM":
            stage = [instruction]
        elif stage:
            stage.append(instruction)
    return stage


def _user_findings(stage: list[_Instruction]) -> list[HardeningFinding]:
    if not stage:
        return []
    users = [instruction for instruction in stage if instruction.keyword == "USER"]
    if not users:
        return [
            HardeningFinding(
                stage[0].line,
                "missing_non_root_user",
                ERROR,
                "final stage has no USER instruction and runs as root",
            )
        ]
    last = users[-1]
    user = last.args.split(":", 1)[0].strip().lower()
    if user in _ROOT_USERS:
        return [
            HardeningFinding(
                last.line,
                "missing_non_root_user",
                ERROR,
                f"final stage runs as root: USER {last.args.strip()}",
            )
        ]
    return []


def _healthcheck_findings(stage: list[_Instruction]) -> list[HardeningFinding]:
    if not stage:
        return []
    checks = [instruction for instruction in stage if instruction.keyword == "HEALTHCHECK"]
    if not checks:
        return [
            HardeningFinding(
                stage[0].line,
                "missing_healthcheck",
                WARNING,
                "final stage has no HEALTHCHECK instruction",
            )
        ]
    last = checks[-1]
    if last.args.upper() == "NONE":
        return [
            HardeningFinding(
                last.line,
                "missing_healthcheck",
                WARNING,
                "HEALTHCHECK is disabled with NONE",
            )
        ]
    return []


def _sort_key(finding: HardeningFinding) -> tuple[int, int, str]:
    return (finding.line, _RULE_ORDER[finding.rule], finding.message)


def lintDockerfileHardening(text: str) -> list[HardeningFinding]:
    """Lint the Dockerfile ``text`` for hardening violations.

    Returns a list of :class:`HardeningFinding` sorted by line and then by
    :data:`RULES` order.  An empty Dockerfile, or one without any ``FROM``
    instruction, yields no findings.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"Dockerfile text must be a str, got {type(text).__name__}")
    instructions = list(_logical_instructions(text))
    if not any(instruction.keyword == "FROM" for instruction in instructions):
        return []
    stage = _final_stage(instructions)
    findings = _base_image_findings(instructions)
    findings.extend(_secret_findings(instructions))
    findings.extend(_user_findings(stage))
    findings.extend(_healthcheck_findings(stage))
    return sorted(findings, key=_sort_key)
