"""Extract FROM instructions (image, digest, stage name) from a Dockerfile.

Pure standard library. Comments and blank lines are ignored, backslash
continuations are folded, keywords are case-insensitive. Invalid input raises
:class:`DockerfileParseError`.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import List, Optional

__all__ = ["DockerfileParseError", "FromStage", "extract_from_stages"]


class DockerfileParseError(ValueError):
    """Raised when the input or a FROM instruction is invalid."""


@dataclass(frozen=True)
class FromStage:
    line: int
    index: int
    image: str
    tag: Optional[str]
    digest: Optional[str]
    name: Optional[str]
    platform: Optional[str]


_DIGEST_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*(?:[+._-][A-Za-z][A-Za-z0-9]*)*:[0-9a-fA-F]{32,}$")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_TAG_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")


def _logical_lines(text: str) -> List[tuple]:
    out = []
    buf: List[str] = []
    start = 0
    for no, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if stripped.startswith("#"):
            continue
        if not buf and not stripped:
            continue
        if not buf:
            start = no
        if not stripped:
            continue
        if stripped.endswith("\\"):
            buf.append(stripped[:-1].strip())
            continue
        buf.append(stripped)
        out.append((start, " ".join(p for p in buf if p)))
        buf = []
    if buf:
        out.append((start, " ".join(p for p in buf if p)))
    return out


def _split_image(ref: str, line: int) -> tuple:
    # Positions inside ${...} are masked so variable defaults ("${V:-x}")
    # are never mistaken for separators; variable values pass through as written.
    masked = re.sub(r"\$\{[^}]*\}", lambda m: "_" * len(m.group(0)), ref)
    digest = None
    at = masked.find("@")
    if at >= 0:
        ref, digest = ref[:at], ref[at + 1:]
        masked = masked[:at]
        if not digest or ("$" not in digest and not _DIGEST_RE.match(digest)):
            raise DockerfileParseError(f"line {line}: invalid digest {digest!r}")
    tag = None
    colon = masked.find(":", masked.rfind("/") + 1)
    if colon >= 0:
        ref, tag = ref[:colon], ref[colon + 1:]
        if not tag or ("$" not in tag and not _TAG_RE.match(tag)):
            raise DockerfileParseError(f"line {line}: invalid tag {tag!r}")
    if not ref or ref.startswith("/") or ref.endswith("/") or "//" in ref or " " in ref:
        raise DockerfileParseError(f"line {line}: invalid image reference")
    return ref, tag, digest


def extract_from_stages(text: str) -> List[FromStage]:
    """Return the FROM stages of ``text`` in order of appearance."""
    if not isinstance(text, str):
        raise DockerfileParseError("Dockerfile text must be a string")
    stages: List[FromStage] = []
    for line, logical in _logical_lines(text):
        parts = logical.split()
        if parts[0].upper() != "FROM":
            continue
        args = parts[1:]
        platform = None
        while args and args[0].startswith("--"):
            opt = args.pop(0)
            if not opt.startswith("--platform=") or not opt[len("--platform="):]:
                raise DockerfileParseError(f"line {line}: unknown FROM option {opt!r}")
            platform = opt[len("--platform="):]
        if not args:
            raise DockerfileParseError(f"line {line}: FROM requires an image")
        image, tag, digest = _split_image(args[0], line)
        name = None
        rest = args[1:]
        if rest:
            if len(rest) != 2 or rest[0].upper() != "AS":
                raise DockerfileParseError(f"line {line}: malformed FROM instruction")
            name = rest[1]
            if not _NAME_RE.match(name):
                raise DockerfileParseError(f"line {line}: invalid stage name {name!r}")
            if any(s.name is not None and s.name.lower() == name.lower() for s in stages):
                raise DockerfileParseError(f"line {line}: duplicate stage name {name!r}")
        stages.append(FromStage(line, len(stages), image, tag, digest, name, platform))
    return stages
