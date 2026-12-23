"""Extract ``FROM`` base image references and named build stages from a Dockerfile.

Each ``FROM`` instruction becomes one stage record, in file order, with keys:

- ``index``: 0-based position of the stage among the ``FROM`` instructions;
- ``image``: the image name without tag or digest (registry port kept);
- ``tag``: the tag after the last ``:`` of the final path segment, or ``None``;
- ``digest``: the ``algorithm:hex`` digest after ``@``, or ``None``;
- ``stage``: the name given with ``AS``, or ``None``;
- ``platform``: the value of ``--platform=``, or ``None``;
- ``line``: the 1-based line the instruction starts on.

Comment lines and blank lines are ignored and ``\\`` continuations are folded,
as Docker does. Malformed ``FROM`` instructions, unknown flags, invalid tags,
digests or stage names and duplicate stage names raise ``ValueError``. Only
the Python standard library and ``repo_ready.dockerfile_audit`` are used.
"""

from __future__ import annotations

import re

from repo_ready.dockerfile_audit import parse_instructions

__all__ = ["parse_from_stages"]

_TAG = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")
_DIGEST = re.compile(r"^[A-Za-z][A-Za-z0-9+._-]*:[0-9A-Fa-f]+$")
_STAGE_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")


def _parse_from(args: str, line: int, index: int) -> dict:
    tokens = args.split()
    platform = None
    while tokens and tokens[0].startswith("--"):
        flag = tokens.pop(0)
        name, equals, value = flag.partition("=")
        if name != "--platform" or not equals or not value:
            raise ValueError(f"line {line}: unsupported FROM flag {flag!r}")
        platform = value

    if not tokens:
        raise ValueError(f"line {line}: FROM requires a base image")
    stage = None
    if len(tokens) == 3 and tokens[1].lower() == "as":
        stage = tokens[2]
        if not _STAGE_NAME.match(stage):
            raise ValueError(f"line {line}: invalid stage name {stage!r}")
    elif len(tokens) != 1:
        raise ValueError(f"line {line}: malformed FROM instruction {args!r}")

    reference = tokens[0]
    name, at, digest = reference.partition("@")
    if at and not _DIGEST.match(digest):
        raise ValueError(f"line {line}: invalid digest {digest!r}")
    if not name:
        raise ValueError(f"line {line}: FROM has an empty image name")

    last_segment = name.rsplit("/", 1)[-1]
    image_part, colon, tag = last_segment.partition(":")
    image = name[: len(name) - len(last_segment)] + image_part
    if colon:
        if not tag:
            raise ValueError(f"line {line}: empty tag in {reference!r}")
        if "$" not in tag and not _TAG.match(tag):
            raise ValueError(f"line {line}: invalid tag {tag!r}")
    if not image_part:
        raise ValueError(f"line {line}: FROM has an empty image name")

    return {
        "index": index,
        "image": image,
        "tag": tag if colon else None,
        "digest": digest if at else None,
        "stage": stage,
        "platform": platform,
        "line": line,
    }


def parse_from_stages(text: str) -> list[dict]:
    """Return one stage record per ``FROM`` instruction in ``text``, in file order.

    Returns an empty list when there is no ``FROM`` instruction. Raises
    ``TypeError`` if ``text`` is not a string and ``ValueError`` for malformed
    instructions or duplicate stage names (compared case-insensitively).
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    stages: list[dict] = []
    seen_names: set[str] = set()
    for item in parse_instructions(text):
        if item["instruction"] != "FROM":
            continue
        stage = _parse_from(item["args"], item["line"], len(stages))
        if stage["stage"] is not None:
            key = stage["stage"].lower()
            if key in seen_names:
                raise ValueError(f"line {item['line']}: duplicate stage name {stage['stage']!r}")
            seen_names.add(key)
        stages.append(stage)
    return stages
