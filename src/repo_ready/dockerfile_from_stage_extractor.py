"""Extract the base image references, digests and named build stages of a Dockerfile.

Pure standard library.  :func:`extract_from_stages` reads the text of one
Dockerfile and returns a JSON-serializable result dict describing every
``FROM`` instruction, in file order, so the same input always yields the same
output.

Instructions are read the way Docker reads them: keywords are
case-insensitive, a line ending in ``\\`` continues on the next line, and blank
or comment lines are ignored -- including comment lines inside a
continuation.  A ``# escape=`` parser directive at the top of the file changes
the continuation character.  A ``#`` that is not at the start of a line is
part of the instruction, not a comment.

Stages
------
Every ``FROM`` opens a stage: ``FROM [--platform=...] image [AS name]``.  The
image reference is split into ``repository``, ``tag`` and ``digest``:

- ``python:3.12-slim@sha256:abc`` -> ``python``, ``3.12-slim``, ``sha256:abc``;
- ``python`` -> ``python``, ``None``, ``None`` (implicit ``latest``);
- ``localhost:5000/app`` -> ``localhost:5000/app``, ``None``, ``None`` (a
  colon before the last ``/`` belongs to the registry host, not a tag);
- ``scratch`` -> ``scratch``, ``None``, ``None``.

A stage is named ``name`` (lower-cased, as Docker does) or ``stage-<n>`` (the
1-based stage number) when unnamed.  ``base_stage`` is the name of the earlier
stage the ``FROM`` inherits from (``FROM builder AS final``), or ``None`` for
an external image.  ``scratch`` is never a stage.  ``ARG`` defaults declared
before the first ``FROM`` are substituted into ``$VAR`` / ``${VAR}``
references; an unknown variable is left as written and the reference is
reported in ``unresolved``.

The result dict has these keys:

``stages``
    One :class:`FromStage` per ``FROM``, in file order.
``images``
    Sorted distinct external image references (``scratch`` and stage
    references excluded).
``digests``
    Sorted distinct digests, without the ``@``.
``stage_names``
    Stage names in file order.
``named_stages``
    Stage names that were given explicitly with ``AS``, in file order.
``unresolved``
    Sorted distinct variable references that could not be resolved.
``total``
    Number of ``FROM`` instructions found.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = [
    "DEFAULT_ESCAPE",
    "SCRATCH",
    "STAGE_PREFIX",
    "FromStage",
    "extract_from_stages",
    "parse_image_reference",
]

#: The image reference that means "no base image".
SCRATCH = "scratch"

#: Prefix of the generated name of an unnamed stage (``stage-1`` is the first).
STAGE_PREFIX = "stage-"

#: The default continuation character.
DEFAULT_ESCAPE = "\\"

_ESCAPE_DIRECTIVE = re.compile(r"^#\s*escape\s*=\s*(\S+)\s*$", re.IGNORECASE)
_VARIABLE = re.compile(r"\$\{(\w+)\}|\$(\w+)")
_DIGEST = re.compile(r"^[A-Za-z][A-Za-z0-9]*(?:[+._-][A-Za-z0-9]+)*:[0-9a-fA-F]{32,}$")


@dataclass(frozen=True)
class FromStage:
    """One ``FROM`` instruction.

    ``line`` is the 1-based line the instruction starts on, ``index`` is the
    zero-based stage number, ``image`` is the reference as written (after
    variable substitution), ``repository``/``tag``/``digest`` are its parts,
    ``name`` is the stage name and ``base_stage`` the inherited stage name.
    """

    index: int
    line: int
    image: str
    repository: str
    tag: str | None
    digest: str | None
    name: str
    named: bool
    base_stage: str | None
    platform: str | None

    def to_dict(self) -> dict:
        return asdict(self)


def parse_image_reference(reference: str) -> tuple[str, str | None, str | None]:
    """Split ``reference`` into ``(repository, tag, digest)``.

    ``tag`` and ``digest`` are ``None`` when absent.  A colon before the last
    ``/`` is part of the registry host and is not a tag separator.
    """
    if not isinstance(reference, str):
        raise TypeError("reference must be a string")
    name, has_digest, digest = reference.partition("@")
    if has_digest and not digest:
        raise ValueError(f"empty digest in image reference: {reference!r}")
    if has_digest and not _DIGEST.match(digest):
        raise ValueError(f"malformed digest in image reference: {reference!r}")
    head, slash, last = name.rpartition("/")
    repository, has_tag, tag = last.partition(":")
    if has_tag and not tag:
        raise ValueError(f"empty tag in image reference: {reference!r}")
    repository = f"{head}{slash}{repository}"
    if not repository:
        raise ValueError(f"empty repository in image reference: {reference!r}")
    return repository, (tag if has_tag else None), (digest if has_digest else None)


def _escape_character(text: str) -> str:
    """Return the continuation character set by a leading ``# escape=`` directive."""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        if not stripped.startswith("#"):
            break
        match = _ESCAPE_DIRECTIVE.match(stripped)
        if match:
            return match.group(1)
    return DEFAULT_ESCAPE


def _logical_instructions(text: str) -> list[tuple[int, str]]:
    """Return ``(first_line_number, joined_text)`` per instruction, folding continuations."""
    escape = _escape_character(text)
    instructions: list[tuple[int, str]] = []
    start = 0
    parts: list[str] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not parts:
            start = number
        if stripped.endswith(escape):
            parts.append(stripped[: -len(escape)].strip())
            continue
        parts.append(stripped)
        instructions.append((start, " ".join(part for part in parts if part)))
        parts = []
    if parts:
        instructions.append((start, " ".join(part for part in parts if part)))
    return instructions


def _substitute(text: str, args: dict[str, str], unresolved: set[str]) -> str:
    """Replace ``$VAR`` / ``${VAR}`` from ``args``; unknown references are kept and recorded."""

    def replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        if name in args:
            return args[name]
        unresolved.add(match.group(0))
        return match.group(0)

    return _VARIABLE.sub(replace, text)


def _arg_defaults(args: str) -> dict[str, str]:
    defaults: dict[str, str] = {}
    for token in args.split():
        key, has_default, value = token.partition("=")
        if has_default and key:
            defaults[key] = value.strip("\"'")
    return defaults


def _parse_from(args: str) -> tuple[str | None, str | None, str | None]:
    """Return ``(platform, image, alias)`` from the arguments of a ``FROM`` instruction."""
    platform: str | None = None
    tokens: list[str] = []
    for token in args.split():
        if token.startswith("--") and not tokens:
            key, _, value = token[2:].partition("=")
            if key.lower() == "platform":
                platform = value
            continue
        tokens.append(token)
    if not tokens:
        return platform, None, None
    image = tokens[0]
    alias = tokens[2] if len(tokens) >= 3 and tokens[1].lower() == "as" else None
    return platform, image, alias


def extract_from_stages(dockerfileText: str) -> dict[str, object]:
    """Extract the ``FROM`` stages of ``dockerfileText``.

    Returns the result dict described in the module docstring.  Raises
    ``TypeError`` for a non-string Dockerfile and ``ValueError`` for a
    ``FROM`` instruction without an image or with a malformed image
    reference.
    """
    if not isinstance(dockerfileText, str):
        raise TypeError("dockerfileText must be a string")

    global_args: dict[str, str] = {}
    unresolved: set[str] = set()
    stages: list[FromStage] = []
    known: dict[str, str] = {}
    for line, content in _logical_instructions(dockerfileText):
        keyword, _, rest = content.partition(" ")
        keyword = keyword.upper()
        rest = rest.strip()
        if keyword == "ARG" and not stages:
            global_args.update(_arg_defaults(rest))
            continue
        if keyword != "FROM":
            continue
        platform, raw_image, alias = _parse_from(rest)
        if raw_image is None:
            raise ValueError(f"FROM instruction on line {line} has no image")
        image = _substitute(raw_image, global_args, unresolved)
        repository, tag, digest = parse_image_reference(image)
        index = len(stages)
        named = alias is not None
        name = alias.lower() if alias else f"{STAGE_PREFIX}{index + 1}"
        base_stage = known.get(image.lower()) if image.lower() != SCRATCH else None
        stages.append(
            FromStage(
                index=index,
                line=line,
                image=image,
                repository=repository,
                tag=tag,
                digest=digest,
                name=name,
                named=named,
                base_stage=base_stage,
                platform=platform,
            )
        )
        known.setdefault(name, name)

    external = [stage.image for stage in stages if stage.base_stage is None and stage.image.lower() != SCRATCH]
    digests = [stage.digest for stage in stages if stage.digest is not None]
    return {
        "stages": stages,
        "images": sorted(set(external)),
        "digests": sorted(set(digests)),
        "stage_names": [stage.name for stage in stages],
        "named_stages": [stage.name for stage in stages if stage.named],
        "unresolved": sorted(unresolved),
        "total": len(stages),
    }
