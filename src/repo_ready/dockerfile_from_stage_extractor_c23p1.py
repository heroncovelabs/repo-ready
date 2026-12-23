"""Extract base image references, digests and named build stages from Dockerfile ``FROM`` lines.

Only ``FROM`` instructions are reported, in file order. Comment lines and blank
lines are ignored, including those inside a backslash-continued instruction.
Each result is a ``FromInstruction`` holding:

- ``reference``: the image reference exactly as written (without ``--platform``);
- ``repository``, ``tag`` and ``digest``: the reference split into its parts.
  ``tag`` and ``digest`` are ``None`` when absent. Colons inside ``${VAR:-x}``
  defaults are not treated as tag separators;
- ``stage``: the ``AS`` name, or ``None``;
- ``platform``: the value of ``--platform=``, or ``None``.

Malformed ``FROM`` instructions, invalid digests, invalid or duplicate stage
names raise ``DockerfileFromError`` (a ``ValueError``) with the line number.
A non-``str`` argument raises ``TypeError``. Only the Python standard library
is used and results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

__all__ = ["DockerfileFromError", "FromInstruction", "parse_from_instructions"]

_PLATFORM_FLAG = "--platform="
_STAGE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*")
# OCI digest: ``algorithm:hex`` such as ``sha256:<64 hex chars>``.
_DIGEST = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-_+.][A-Za-z][A-Za-z0-9]*)*:[0-9a-fA-F]{32,}")
_VARIABLE = re.compile(r"\$\{[^}]*\}")


class DockerfileFromError(ValueError):
    """Raised when a ``FROM`` instruction or its stage name is malformed."""


@dataclass(frozen=True)
class FromInstruction:
    """One parsed ``FROM`` instruction."""

    line: int
    reference: str
    repository: str
    tag: str | None
    digest: str | None
    stage: str | None
    platform: str | None


def parse_from_instructions(text: str) -> list[FromInstruction]:
    """Return every ``FROM`` instruction in ``text`` in file order.

    Raises ``TypeError`` if ``text`` is not a ``str`` and ``DockerfileFromError``
    if a ``FROM`` instruction is malformed or a stage name is repeated.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    instructions: list[FromInstruction] = []
    stage_lines: dict[str, int] = {}
    for line, content in _logical_lines(text):
        parts = content.split(None, 1)
        if not parts or parts[0].upper() != "FROM":
            continue
        item = _parse_from(line, parts[1] if len(parts) > 1 else "")
        if item.stage is not None:
            key = item.stage.lower()
            if key in stage_lines:
                raise DockerfileFromError(
                    f"line {line}: duplicate stage name {item.stage!r} "
                    f"(first defined on line {stage_lines[key]})"
                )
            stage_lines[key] = line
        instructions.append(item)
    return instructions


def _logical_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(first_line, content)`` per instruction, joining backslash continuations."""
    pending: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not pending:
            start = number
        if stripped.endswith("\\"):
            pending.append(stripped[:-1])
            continue
        pending.append(stripped)
        yield start, " ".join(pending)
        pending = []
    if pending:
        yield start, " ".join(pending)


def _parse_from(line: int, args: str) -> FromInstruction:
    tokens = args.split()
    platform: str | None = None
    while tokens and tokens[0].startswith("--"):
        flag = tokens.pop(0)
        if not flag.startswith(_PLATFORM_FLAG) or len(flag) == len(_PLATFORM_FLAG):
            raise DockerfileFromError(f"line {line}: unsupported FROM flag {flag!r}")
        if platform is not None:
            raise DockerfileFromError(f"line {line}: duplicate --platform flag")
        platform = flag[len(_PLATFORM_FLAG):]
    if not tokens:
        raise DockerfileFromError(f"line {line}: FROM requires an image reference")
    reference = tokens[0]
    rest = tokens[1:]
    stage: str | None = None
    if rest:
        if len(rest) != 2 or rest[0].upper() != "AS":
            raise DockerfileFromError(
                f"line {line}: unexpected tokens after FROM {reference}: {' '.join(rest)!r}"
            )
        stage = rest[1]
        if not _STAGE_NAME.fullmatch(stage):
            raise DockerfileFromError(f"line {line}: invalid stage name {stage!r}")
    repository, tag, digest = _split_reference(line, reference)
    return FromInstruction(line, reference, repository, tag, digest, stage, platform)


def _split_reference(line: int, reference: str) -> tuple[str, str | None, str | None]:
    name, at, digest = reference.partition("@")
    if at and not _DIGEST.fullmatch(digest):
        raise DockerfileFromError(f"line {line}: invalid digest in {reference!r}")
    # Blank out ${...} so colons inside build-arg defaults are not read as tags.
    masked = _VARIABLE.sub(lambda match: "_" * len(match.group()), name)
    colon = masked.rfind(":")
    tag: str | None = None
    repository = name
    if colon > masked.rfind("/"):
        repository, tag = name[:colon], name[colon + 1 :]
        if not tag:
            raise DockerfileFromError(f"line {line}: empty tag in {reference!r}")
    if not repository:
        raise DockerfileFromError(f"line {line}: empty image name in {reference!r}")
    return repository, tag, digest if at else None
