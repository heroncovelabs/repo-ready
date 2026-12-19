"""Audit Dockerfile base images for end-of-life releases, floating tags and root defaults.

Every external base image named by a ``FROM`` instruction is checked by:

- ``eol_base_image`` (error): the image is an end-of-life release: Debian
  buster/stretch (10/9), Ubuntu 18.04/20.04 (bionic/focal), Python 3.8/3.9,
  Node 14/16/18 or Alpine 3.14-3.17. Variant suffixes are checked too, so
  ``python:3.12-buster`` and ``node:20-alpine3.16`` are reported;
- ``latest_tag`` (warning): the image floats on the ``latest`` tag, explicitly
  or implicitly (no tag), and is not pinned by digest;
- ``missing_digest`` (warning): the image is not pinned with ``@sha256:...``.

The final build stage is then checked by:

- ``root_user``: its last ``USER`` is ``root`` or ``0`` (error), or it has no
  ``USER`` directive and so runs as root by default (warning).

Images are matched on the last component of their repository path, so mirrors
such as ``public.ecr.aws/docker/library/python`` are recognised. ``scratch``
and references to earlier build stages are skipped. ``$VAR`` and ``${VAR}``
are resolved from ``ARG`` defaults declared before the first ``FROM``; an
image that still holds an unresolved variable cannot be checked and is
skipped. Only the Python standard library is used and results are fully
deterministic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from repo_ready.dockerfile_audit import parse_instructions

__all__ = ["RULES", "DockerFinding", "audit_dockerfile"]

ERROR = "error"
WARNING = "warning"

# Rule identifiers in the order findings on the same line are reported.
RULES = ("eol_base_image", "latest_tag", "missing_digest", "root_user")

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

# A tag is end-of-life when its leading version components equal one of these.
_EOL_VERSIONS = {
    "debian": {(9,), (10,)},
    "ubuntu": {(18, 4), (20, 4)},
    "python": {(3, 8), (3, 9)},
    "node": {(14,), (16,), (18,)},
    "alpine": {(3, 14), (3, 15), (3, 16), (3, 17)},
}
_EOL_CODENAMES = {
    "stretch": "debian stretch",
    "buster": "debian buster",
    "bionic": "ubuntu 18.04 (bionic)",
    "focal": "ubuntu 20.04 (focal)",
}

_ROOT_USERS = frozenset({"", "root", "0"})

_VERSION = re.compile(r"\d+(?:\.\d+)*")
_ALPINE_VARIANT = re.compile(r"alpine(\d+(?:\.\d+)*)")
_VARIABLE = re.compile(r"\$\{(\w+)\}|\$(\w+)")


@dataclass(frozen=True)
class DockerFinding:
    """One problem found in a Dockerfile: ``line`` is the 1-based line the instruction starts on."""

    file: str
    line: int
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _version(text: str) -> tuple[int, ...] | None:
    if not _VERSION.fullmatch(text):
        return None
    return tuple(int(part) for part in text.split("."))


def _is_eol(repository: str, version: tuple[int, ...] | None) -> bool:
    return version is not None and any(
        version[: len(eol)] == eol for eol in _EOL_VERSIONS.get(repository, ())
    )


def _eol_reasons(repository: str, tag: str) -> list[str]:
    """Return why ``repository:tag`` is end-of-life, from its version and its variant suffixes."""
    tokens = tag.lower().split("-")
    reasons = []
    if _is_eol(repository, _version(tokens[0])):
        reasons.append(f"{repository} {tokens[0]}")
    for token in tokens:
        if token in _EOL_CODENAMES:
            reasons.append(_EOL_CODENAMES[token])
        elif (alpine := _ALPINE_VARIANT.fullmatch(token)) and _is_eol("alpine", _version(alpine.group(1))):
            reasons.append(f"alpine {alpine.group(1)}")
    return list(dict.fromkeys(reasons))


def _parse_image(image: str) -> tuple[str, str, str]:
    """Split ``image`` into ``(repository, tag, digest)``; ``repository`` is its lower-cased last path part."""
    name, _, digest = image.partition("@")
    repository, _, tag = name.rpartition("/")[2].partition(":")
    return repository.lower(), tag, digest


def _arg_defaults(args: str) -> dict[str, str]:
    defaults = {}
    for token in args.split():
        key, has_default, value = token.partition("=")
        if has_default:
            defaults[key] = value.strip("\"'")
    return defaults


def _audit_from(name: str, item: dict, global_args: dict[str, str], stages: set[str]) -> list[DockerFinding]:
    tokens = [token for token in item["args"].split() if not token.startswith("--")]
    if not tokens:
        return []
    image = _VARIABLE.sub(lambda m: global_args.get(m.group(1) or m.group(2), m.group(0)), tokens[0])
    known_stage = image.lower() in stages
    if len(tokens) >= 3 and tokens[1].lower() == "as":
        stages.add(tokens[2].lower())
    if known_stage or image.lower() == "scratch" or "$" in image:
        return []

    repository, tag, digest = _parse_image(image)
    line = item["line"]
    findings = []
    reasons = _eol_reasons(repository, tag)
    if reasons:
        message = f"base image {image} is end-of-life ({', '.join(reasons)})"
        findings.append(DockerFinding(name, line, "eol_base_image", ERROR, message))
    if not digest:
        if tag.lower() in ("", "latest"):
            message = f"base image {image} floats on the latest tag"
            findings.append(DockerFinding(name, line, "latest_tag", WARNING, message))
        message = f"base image {image} is not pinned by digest"
        findings.append(DockerFinding(name, line, "missing_digest", WARNING, message))
    return findings


def _audit_user(name: str, from_line: int, users: list[dict]) -> list[DockerFinding]:
    if not users:
        message = "final stage has no USER directive and runs as root by default"
        return [DockerFinding(name, from_line, "root_user", WARNING, message)]
    last = users[-1]
    if last["args"].split(":", 1)[0].strip().lower() in _ROOT_USERS:
        message = f"final stage runs as root (USER {last['args']})"
        return [DockerFinding(name, last["line"], "root_user", ERROR, message)]
    return []


def audit_dockerfile(name: str, text: str) -> list[DockerFinding]:
    """Audit Dockerfile ``text`` reported under file ``name``.

    Findings are ordered by line, then by ``RULES`` order. A missing ``USER``
    is reported on the line of the final ``FROM``; text without any ``FROM``
    has no findings.
    """
    findings: list[DockerFinding] = []
    global_args: dict[str, str] = {}
    stages: set[str] = set()
    final_from: int | None = None
    users: list[dict] = []
    for item in parse_instructions(text):
        keyword = item["instruction"]
        if keyword == "ARG" and final_from is None:
            global_args.update(_arg_defaults(item["args"]))
        elif keyword == "FROM":
            final_from = item["line"]
            users = []
            findings.extend(_audit_from(name, item, global_args, stages))
        elif keyword == "USER":
            users.append(item)
    if final_from is not None:
        findings.extend(_audit_user(name, final_from, users))
    return sorted(findings, key=lambda f: (f.line, _RULE_ORDER[f.rule]))
