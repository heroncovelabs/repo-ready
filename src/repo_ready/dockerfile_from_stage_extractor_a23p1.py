"""Extract base image references, digests and named stages from Dockerfile ``FROM`` lines.

Each ``FROM`` instruction becomes one stage record with these keys:

- ``index``: 0-based position among the ``FROM`` instructions;
- ``line``: 1-based line the instruction starts on;
- ``image``: the image reference as written (``--platform`` flags removed);
- ``tag``: the tag after the last ``:`` of the repository path, or ``None``;
- ``digest``: the ``algorithm:hex`` digest after ``@``, or ``None``;
- ``stage``: the name given by ``AS``, or ``None``;
- ``refers_to_stage``: the ``index`` of the earlier stage named by ``image``
  when the image is a bare stage name, otherwise ``None``.

Comment lines (after stripping whitespace) are ignored, including inside
``\\`` continuations. Malformed input raises ``ValueError`` naming the line,
and a non-string ``text`` raises ``TypeError``. Only the standard library is
used and results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

__all__ = ["extract_from_stages"]

_STAGE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_DIGEST = re.compile(r"^[A-Za-z][A-Za-z0-9+._-]*:[0-9a-fA-F]+$")


def _logical_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(first_line_number, joined_text)`` per instruction, folding ``\\`` continuations."""
    start = 0
    parts: list[str] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not parts:
            start = number
        if stripped.endswith("\\"):
            parts.append(stripped[:-1].strip())
            continue
        parts.append(stripped)
        yield start, " ".join(part for part in parts if part)
        parts = []
    if parts:
        yield start, " ".join(part for part in parts if part)


def _split_image(image: str, line: int) -> tuple[str | None, str | None]:
    """Return ``(tag, digest)`` for ``image``, raising ``ValueError`` when malformed."""
    name, at, digest_text = image.partition("@")
    if not name:
        raise ValueError(f"line {line}: FROM image is empty")
    digest: str | None = None
    if at:
        if not digest_text:
            raise ValueError(f"line {line}: image {image} has an empty digest")
        if not _DIGEST.match(digest_text):
            raise ValueError(f"line {line}: image {image} has a malformed digest")
        digest = digest_text
    tag: str | None = None
    last_segment = name.rsplit("/", 1)[-1]
    if ":" in last_segment:
        tag = last_segment.partition(":")[2]
        if not tag:
            raise ValueError(f"line {line}: image {image} has an empty tag")
    return tag, digest


def extract_from_stages(text: str) -> list[dict]:
    """Return one stage record per ``FROM`` instruction in ``text``, in file order.

    Raises ``TypeError`` if ``text`` is not a string and ``ValueError`` for a
    malformed ``FROM`` (missing image, bad ``AS`` clause, invalid or duplicate
    stage name, empty or malformed tag or digest).
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    stages: list[dict] = []
    names: dict[str, int] = {}
    for line, content in _logical_lines(text):
        keyword, _, args = content.partition(" ")
        if keyword.upper() != "FROM":
            continue
        tokens = args.split()
        while tokens and tokens[0].startswith("--"):
            tokens.pop(0)
        if not tokens:
            raise ValueError(f"line {line}: FROM has no image")
        image = tokens[0]
        stage_name: str | None = None
        clause = tokens[1:]
        if clause:
            if len(clause) != 2 or clause[0].lower() != "as":
                raise ValueError(f"line {line}: malformed FROM clause {' '.join(clause)}")
            stage_name = clause[1]
            if not _STAGE_NAME.match(stage_name):
                raise ValueError(f"line {line}: invalid stage name {stage_name}")
            if stage_name.lower() in names:
                raise ValueError(f"line {line}: duplicate stage name {stage_name}")

        tag, digest = _split_image(image, line)
        refers_to: int | None = None
        if tag is None and digest is None:
            refers_to = names.get(image.lower())

        index = len(stages)
        stages.append(
            {
                "index": index,
                "line": line,
                "image": image,
                "tag": tag,
                "digest": digest,
                "stage": stage_name,
                "refers_to_stage": refers_to,
            }
        )
        if stage_name is not None:
            names[stage_name.lower()] = index
    return stages
