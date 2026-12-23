"""Audit pip requirements text for exact ``==`` pins and ``--hash`` digests.

:func:`parse_requirements` turns requirements text into :class:`Requirement`
records (handling comments, blank lines, ``\\`` continuations, extras,
markers and ``--hash`` options). :func:`audit_requirements` reports findings:

- ``unpinned``: no specifier, or a specifier other than a single exact
  ``==<version>`` (ranges, ``~=``, ``!=``, ``===``, wildcards, multiple);
- ``invalid_hash``: a ``--hash`` that is not ``<algo>:<hex>`` with a known
  algorithm (sha256, sha384, sha512) and the matching digest length;
- ``missing_hash``: no ``--hash`` while ``require_hashes`` is true;
- ``non_registry``: editable, URL or path requirements that cannot be pinned.

Global pip option lines (``-r``, ``--index-url`` ...) are skipped; unknown
options and malformed lines raise :class:`RequirementsError`. Output is
sorted by line and rule, so results are deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "Finding",
    "Requirement",
    "RequirementsError",
    "audit_requirements",
    "parse_requirements",
]


class RequirementsError(ValueError):
    """Raised for invalid input or malformed requirement lines."""


@dataclass(frozen=True)
class Requirement:
    line: int
    name: str
    extras: tuple[str, ...]
    specifiers: tuple[str, ...]
    marker: str
    hashes: tuple[str, ...]
    kind: str  # "registry" or "non_registry"


@dataclass(frozen=True)
class Finding:
    line: int
    name: str
    rule: str
    message: str


_NAME = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_REQ_RE = re.compile(
    rf"^(?P<name>{_NAME})\s*(?:\[(?P<extras>[^\]]*)\])?\s*(?P<spec>[^;]*?)\s*"
    r"(?:;\s*(?P<marker>.*?))?\s*$"
)
_SPEC_RE = re.compile(r"^(===|==|~=|!=|<=|>=|<|>)\s*([A-Za-z0-9]\S*)$")
_VERSION_RE = re.compile(
    r"^\d+(?:\.\d+)*(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?"
    r"(?:\+[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)?$"
)
_HASH_RE = re.compile(r"\s--hash(?:=|\s+)(\S+)")
_HASH_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}
_GLOBAL_OPTS = {
    "-r", "--requirement", "-c", "--constraint", "-i", "--index-url",
    "--extra-index-url", "-f", "--find-links", "--no-index", "--pre",
    "--trusted-host", "--no-binary", "--only-binary", "--prefer-binary",
    "--require-hashes", "--use-feature", "--prefer-binary",
}


def _logical_lines(text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    buf = ""
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip()
        if not buf:
            start = number
        if line.endswith("\\"):
            buf += line[:-1] + " "
            continue
        buf += line
        out.append((start, buf))
        buf = ""
    if buf:
        out.append((start, buf))
    return out


def _strip_comment(line: str) -> str:
    line = line.strip()
    if line.startswith("#"):
        return ""
    return re.split(r"\s#", line, maxsplit=1)[0].strip()


def parse_requirements(text: str) -> list[Requirement]:
    """Parse requirements text; raise RequirementsError on malformed input."""
    if not isinstance(text, str):
        raise RequirementsError("requirements text must be a string")
    result: list[Requirement] = []
    for number, raw in _logical_lines(text):
        line = _strip_comment(raw)
        if not line:
            continue
        if line.startswith("-"):
            opt = re.split(r"[=\s]", line, maxsplit=1)[0]
            if opt in ("-e", "--editable"):
                result.append(Requirement(number, line, (), (), "", (), "non_registry"))
                continue
            if opt in _GLOBAL_OPTS:
                continue
            raise RequirementsError(f"line {number}: unknown option {opt!r}")
        hashes = tuple(_HASH_RE.findall(" " + line))
        body = _HASH_RE.sub("", " " + line).strip()
        if "--" in body.split(";")[0]:
            raise RequirementsError(f"line {number}: unsupported option in {body!r}")
        if "://" in body or body.startswith((".", "/")) or " @ " in body or "@" in body.split(";")[0]:
            result.append(Requirement(number, body, (), (), "", hashes, "non_registry"))
            continue
        m = _REQ_RE.match(body)
        if not m:
            raise RequirementsError(f"line {number}: malformed requirement {body!r}")
        extras: tuple[str, ...] = ()
        if m.group("extras") is not None:
            parts = [p.strip() for p in m.group("extras").split(",")]
            if any(not p or not re.fullmatch(_NAME, p) for p in parts) and m.group("extras").strip():
                raise RequirementsError(f"line {number}: malformed extras in {body!r}")
            extras = tuple(sorted(p for p in parts if p))
        spec_text = m.group("spec").strip()
        specs: list[str] = []
        if spec_text:
            for piece in spec_text.split(","):
                sm = _SPEC_RE.match(piece.strip())
                if not sm:
                    raise RequirementsError(
                        f"line {number}: malformed specifier {piece.strip()!r}"
                    )
                specs.append(f"{sm.group(1)}{sm.group(2)}")
        result.append(
            Requirement(
                number,
                m.group("name").lower().replace("_", "-"),
                extras,
                tuple(specs),
                (m.group("marker") or "").strip(),
                hashes,
                "registry",
            )
        )
    return result


def _hash_problem(value: str) -> str:
    algo, sep, digest = value.partition(":")
    if not sep or algo not in _HASH_LENGTHS:
        return f"unsupported hash {value!r}"
    if len(digest) != _HASH_LENGTHS[algo] or not re.fullmatch(r"[0-9a-f]+", digest):
        return f"invalid {algo} digest {value!r}"
    return ""


def audit_requirements(text: str, require_hashes: bool = False) -> list[Finding]:
    """Return sorted findings for requirements text."""
    findings: list[Finding] = []
    for req in parse_requirements(text):
        if req.kind == "non_registry":
            findings.append(
                Finding(req.line, req.name, "non_registry",
                        "editable, URL or path requirement cannot be pinned with ==")
            )
        else:
            exact = (
                len(req.specifiers) == 1
                and req.specifiers[0].startswith("==")
                and not req.specifiers[0].startswith("===")
                and _VERSION_RE.match(req.specifiers[0][2:]) is not None
            )
            if not exact:
                spec = ",".join(req.specifiers) or "no version"
                findings.append(
                    Finding(req.line, req.name, "unpinned",
                            f"requires exact == pin, found {spec}")
                )
        for h in req.hashes:
            problem = _hash_problem(h)
            if problem:
                findings.append(Finding(req.line, req.name, "invalid_hash", problem))
        if require_hashes and not req.hashes and req.kind == "registry":
            findings.append(
                Finding(req.line, req.name, "missing_hash", "no --hash digest given")
            )
    return sorted(findings, key=lambda f: (f.line, f.rule, f.message))
