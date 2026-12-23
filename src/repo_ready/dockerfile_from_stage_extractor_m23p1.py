"""Extract ``FROM`` instructions and build stages from Dockerfile text.

:func:`extract_from_stages` scans Dockerfile text and returns one
:class:`FromStage` per ``FROM`` instruction, in file order. Each stage records
the base image reference split into name, tag and digest, the optional
``--platform`` flag, the optional ``AS <name>`` stage name and, when the base
is an earlier named stage, which stage it builds on.

Parsing follows Docker's rules for the parts that matter here:

- lines whose first non-blank character is ``#`` are comments and are ignored,
  also inside a backslash line continuation; ``#`` elsewhere is literal text;
- a trailing ``\\`` joins the next line onto the current instruction;
- the ``FROM`` and ``AS`` keywords are case-insensitive, and stage names are
  normalised to lower case because Docker treats them case-insensitively.

Malformed input raises :class:`TypeError` (non-string text) or
:class:`ValueError` (a ``FROM`` without an image, unexpected arguments, an
invalid stage name, a duplicate stage name, an unknown flag or a malformed
digest). Only the Python standard library is used and output depends solely
on the input text, so results are deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["FromStage", "ImageReference", "extract_from_stages", "parse_image_reference"]

_STAGE_NAME_RE = re.compile(r"^[a-z][a-z0-9_.-]*$")
_DIGEST_RE = re.compile(r"^[a-z0-9]+(?:[.+_-][a-z0-9]+)*:[0-9a-f]{32,}$")
_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_FLAG_RE = re.compile(r"^--([a-z][a-z-]*)=(.*)$")


@dataclass(frozen=True)
class ImageReference:
    """An image reference split into ``name``, optional ``tag`` and ``digest``."""

    name: str
    tag: str | None
    digest: str | None


@dataclass(frozen=True)
class FromStage:
    """One ``FROM`` instruction.

    ``index`` is the zero-based stage position and ``line`` the one-based line
    of the ``FROM`` keyword. ``base_stage`` is the (lower-cased) name of the
    earlier stage this one builds on, or ``None`` for an external image.
    """

    index: int
    line: int
    image: ImageReference
    stage_name: str | None
    platform: str | None
    base_stage: str | None


def parse_image_reference(reference: str) -> ImageReference:
    """Split ``reference`` such as ``host:5000/repo:tag@sha256:...`` into parts.

    The tag is the text after the last ``:`` that follows the last ``/``, so a
    registry port is never mistaken for a tag. A ``sha256`` digest must carry
    exactly 64 lower-case hex digits; other algorithms need at least 32.
    """
    if not isinstance(reference, str):
        raise TypeError(f"image reference must be a str, got {type(reference).__name__}")
    if not reference or reference != reference.strip() or any(c.isspace() for c in reference):
        raise ValueError(f"invalid image reference: {reference!r}")

    remainder, at, digest = reference.partition("@")
    if at:
        if not (_DIGEST_RE.match(digest) and (not digest.startswith("sha256:") or _SHA256_RE.match(digest))):
            raise ValueError(f"invalid digest in image reference: {reference!r}")
    if not remainder:
        raise ValueError(f"image reference has no name: {reference!r}")

    name, tag = remainder, None
    colon = remainder.rfind(":")
    if colon > remainder.rfind("/"):
        name, tag = remainder[:colon], remainder[colon + 1 :]
        if not name or not tag:
            raise ValueError(f"invalid tag in image reference: {reference!r}")
    return ImageReference(name=name, tag=tag, digest=digest if at else None)


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join continuation lines, drop comments and blanks; keep start line numbers."""
    instructions: list[tuple[int, str]] = []
    parts: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if stripped.startswith("#"):
            continue
        if not parts:
            if not stripped:
                continue
            start = number
        continued = stripped.endswith("\\")
        parts.append(stripped[:-1] if continued else stripped)
        if not continued:
            instructions.append((start, " ".join(parts)))
            parts = []
    if parts:
        instructions.append((start, " ".join(parts)))
    return instructions


def _parse_from(line: int, arguments: list[str], index: int, stages: set[str]) -> FromStage:
    platform: str | None = None
    while arguments and arguments[0].startswith("--"):
        flag = _FLAG_RE.match(arguments.pop(0))
        if not flag or flag.group(1) != "platform" or not flag.group(2):
            raise ValueError(f"line {line}: unsupported or malformed FROM flag")
        if platform is not None:
            raise ValueError(f"line {line}: duplicate --platform flag")
        platform = flag.group(2)

    if not arguments:
        raise ValueError(f"line {line}: FROM requires an image")

    stage_name: str | None = None
    if len(arguments) == 3 and arguments[1].lower() == "as":
        stage_name = arguments[2].lower()
        if not _STAGE_NAME_RE.match(stage_name):
            raise ValueError(f"line {line}: invalid stage name {arguments[2]!r}")
        if stage_name in stages:
            raise ValueError(f"line {line}: duplicate stage name {arguments[2]!r}")
    elif len(arguments) != 1:
        raise ValueError(f"line {line}: unexpected FROM arguments {' '.join(arguments[1:])!r}")

    try:
        image = parse_image_reference(arguments[0])
    except ValueError as error:
        raise ValueError(f"line {line}: {error}") from None

    base = arguments[0].lower()
    base_stage = base if base in stages else None
    return FromStage(
        index=index,
        line=line,
        image=image,
        stage_name=stage_name,
        platform=platform,
        base_stage=base_stage,
    )


def extract_from_stages(text: str) -> list[FromStage]:
    """Return every ``FROM`` instruction in ``text`` as a :class:`FromStage`."""
    if not isinstance(text, str):
        raise TypeError(f"Dockerfile text must be a str, got {type(text).__name__}")

    result: list[FromStage] = []
    stages: set[str] = set()
    for line, instruction in _logical_lines(text):
        keyword, *arguments = instruction.split()
        if keyword.upper() != "FROM":
            continue
        stage = _parse_from(line, arguments, len(result), stages)
        if stage.stage_name is not None:
            stages.add(stage.stage_name)
        result.append(stage)
    return result
