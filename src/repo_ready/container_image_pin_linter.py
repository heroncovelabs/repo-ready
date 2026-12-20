"""Lint container image references for unpinned or floating tags.

:func:`lintContainerImagePins` takes a mapping of repository-relative path to
file text and scans three kinds of file, chosen by path:

- Dockerfiles (``Dockerfile``, ``Dockerfile.*``, ``*.dockerfile``,
  ``Containerfile``): the image of every ``FROM`` instruction. ``$VAR`` and
  ``${VAR}`` are resolved from ``ARG`` defaults declared before the first
  ``FROM``; ``scratch`` and references to earlier build stages are skipped;
- compose files (``compose.yml``, ``docker-compose.yml``,
  ``docker-compose.*.yml`` and their ``.yaml`` forms): every ``image:`` value;
- GitHub workflows (``.github/workflows/*.yml``/``*.yaml``): every
  ``image:`` value (job containers and services), scalar ``container:``
  values and ``uses: docker://...`` steps.

YAML is scanned line by line rather than parsed, so quoted values and
trailing ``#`` comments are handled but multi-line scalars are not. Every
image that is not pinned by digest is reported with one rule:

- ``missing_tag`` (error): no tag at all, so the image implicitly floats on
  ``latest``;
- ``latest_tag`` (error): the tag is ``latest``;
- ``floating_tag`` (warning): the tag names a moving release: a channel such
  as ``stable`` or ``lts``, a tag without any digit such as ``alpine`` or
  ``bookworm``, or a major-only version such as ``3`` or ``18-alpine``;
- ``missing_digest`` (warning): the tag is a specific version but the image
  is not pinned with ``@sha256:<64 hex digits>``.

An image pinned with a malformed digest is reported as ``invalid_digest``
(error) instead. Images that still hold an unresolved variable (``$VAR``,
``${{ matrix.image }}``) cannot be checked and are skipped. Only the Python
standard library is used and findings are sorted by file, line and rule, so
results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass

from repo_ready.dockerfile_audit import parse_instructions

__all__ = ["RULES", "ContainerPinFinding", "lintContainerImagePins"]

ERROR = "error"
WARNING = "warning"

# Rule identifiers in the order findings on the same line are reported.
RULES = ("invalid_digest", "missing_tag", "latest_tag", "floating_tag", "missing_digest")

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_FLOATING_CHANNELS = frozenset(
    {
        "alpha",
        "beta",
        "canary",
        "current",
        "dev",
        "develop",
        "edge",
        "lts",
        "main",
        "mainline",
        "master",
        "nightly",
        "rolling",
        "stable",
        "testing",
        "unstable",
    }
)

_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_MAJOR_ONLY = re.compile(r"v?\d+")
_VARIABLE = re.compile(r"\$\{(\w+)\}|\$(\w+)")
_YAML_KEY = re.compile(r"^\s*(?:-\s+)?(image|container|uses)\s*:\s*(.*)$")
_COMPOSE_NAME = re.compile(r"(?:docker-)?compose(?:\.[\w.-]+)?\.ya?ml")
_WORKFLOW_PATH = re.compile(r"(?:.*/)?\.github/workflows/[^/]+\.ya?ml")


@dataclass(frozen=True)
class ContainerPinFinding:
    """One unpinned image reference: ``line`` is the 1-based line it appears on."""

    file: str
    line: int
    image: str
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _split_image(image: str) -> tuple[str, str, str]:
    """Split ``image`` into ``(name, tag, digest)``; a registry port is not a tag."""
    name, _, digest = image.partition("@")
    slash = name.rfind("/")
    colon = name.rfind(":")
    if colon > slash:
        return name[:colon], name[colon + 1 :], digest
    return name, "", digest


def _is_floating(tag: str) -> bool:
    lowered = tag.lower()
    if lowered in _FLOATING_CHANNELS or not any(char.isdigit() for char in lowered):
        return True
    return bool(_MAJOR_ONLY.fullmatch(lowered.split("-", 1)[0]))


def _check_image(path: str, line: int, image: str) -> list[ContainerPinFinding]:
    if not image or "$" in image:
        return []
    _, tag, digest = _split_image(image)
    if digest:
        if _DIGEST.fullmatch(digest):
            return []
        rule, severity, reason = "invalid_digest", ERROR, f"has a malformed digest {digest!r}"
    elif not tag:
        rule, severity, reason = "missing_tag", ERROR, "has no tag and floats on latest"
    elif tag.lower() == "latest":
        rule, severity, reason = "latest_tag", ERROR, "floats on the latest tag"
    elif _is_floating(tag):
        rule, severity, reason = "floating_tag", WARNING, f"uses the floating tag {tag!r}"
    else:
        rule, severity, reason = "missing_digest", WARNING, "is not pinned by digest"
    return [ContainerPinFinding(path, line, image, rule, severity, f"image {image} {reason}")]


def _dockerfile_images(text: str) -> list[tuple[int, str]]:
    images = []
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
            tokens = [token for token in item["args"].split() if not token.startswith("--")]
            if not tokens:
                continue
            image = _VARIABLE.sub(lambda m: global_args.get(m.group(1) or m.group(2), m.group(0)), tokens[0])
            known_stage = image.lower() in stages
            if len(tokens) >= 3 and tokens[1].lower() == "as":
                stages.add(tokens[2].lower())
            if not known_stage and image.lower() != "scratch":
                images.append((item["line"], image))
    return images


def _yaml_value(raw: str) -> str:
    """Return a YAML scalar without quotes or a trailing comment."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        return raw[1:end] if end > 0 else raw[1:]
    return raw.split(" #", 1)[0].strip()


def _yaml_images(text: str, keys: frozenset[str]) -> list[tuple[int, str]]:
    images = []
    for number, content in enumerate(text.splitlines(), start=1):
        match = _YAML_KEY.match(content)
        if not match or match.group(1) not in keys:
            continue
        value = _yaml_value(match.group(2))
        if match.group(1) == "uses":
            if not value.startswith("docker://"):
                continue
            value = value[len("docker://") :]
        if value and not value.startswith(("#", "{", "[", "|", ">")):
            images.append((number, value))
    return images


def _images_in(path: str, text: str) -> list[tuple[int, str]]:
    lowered = path.rsplit("/", 1)[-1].lower()
    if lowered in ("dockerfile", "containerfile") or lowered.startswith("dockerfile.") or lowered.endswith(
        ".dockerfile"
    ):
        return _dockerfile_images(text)
    if _WORKFLOW_PATH.fullmatch(path):
        return _yaml_images(text, frozenset({"image", "container", "uses"}))
    if _COMPOSE_NAME.fullmatch(lowered):
        return _yaml_images(text, frozenset({"image"}))
    return []


def lintContainerImagePins(files: Mapping[str, str]) -> list[ContainerPinFinding]:
    """Lint the container image references in ``files``.

    ``files`` maps a repository-relative path to its text; paths are reported
    with ``/`` separators and without a leading ``./``. Files of other kinds
    are ignored. Findings are sorted by file, line and ``RULES`` order.

    Raises:
        TypeError: When ``files`` is not a mapping of strings to strings.
    """
    if not isinstance(files, Mapping):
        raise TypeError("files must be a mapping of path to text")
    findings = []
    for path, text in files.items():
        if not isinstance(path, str) or not isinstance(text, str):
            raise TypeError("files must map str paths to str text")
        normalised = path.replace("\\", "/")
        while normalised.startswith("./"):
            normalised = normalised[2:]
        for line, image in _images_in(normalised, text):
            findings.extend(_check_image(normalised, line, image))
    return sorted(findings, key=lambda f: (f.file, f.line, _RULE_ORDER[f.rule], f.image))
