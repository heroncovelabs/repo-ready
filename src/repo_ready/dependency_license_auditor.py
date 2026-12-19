"""Classify third-party dependency licenses against an organisation policy.

Pure standard library.  :func:`audit_dependency_licenses` takes package
records (mappings with ``name``, optional ``version`` and ``license``) whose
``license`` is an SPDX expression such as ``MIT``, ``Apache-2.0 OR MIT`` or
``GPL-2.0-only WITH Classpath-exception-2.0``.  Each license is classified as
one of :data:`CATEGORIES`:

- ``permissive``: MIT, Apache-2.0, BSD, ISC, ...;
- ``weak-copyleft``: LGPL, MPL, EPL, CDDL, ...;
- ``strong-copyleft``: GPL, AGPL, EUPL, ...;
- ``proprietary``: ``Proprietary``, ``Commercial``, npm's ``UNLICENSED``,
  source-available licenses such as BUSL-1.1;
- ``unknown``: missing, ``NOASSERTION``, unrecognised or malformed.

Expressions follow SPDX semantics: ``OR`` lets the consumer pick the least
restrictive option, ``AND`` imposes the most restrictive one, ``AND`` binds
tighter than ``OR`` and parentheses group.  A linking exception
(``Classpath-exception-2.0``, ``GCC-exception-3.1``) relaxes strong copyleft
to weak copyleft.  Identifiers match case-insensitively and a trailing ``+``
("or later") is accepted.

The policy decides which findings are violations; see :data:`DEFAULT_POLICY`.
Findings are sorted by package name and version, so both
:func:`render_license_report_md` and :func:`render_license_report_json`
produce byte-identical output for the same input.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CATEGORIES",
    "DEFAULT_POLICY",
    "LicenseFinding",
    "audit_dependency_licenses",
    "classify_license",
    "render_license_report_json",
    "render_license_report_md",
]

#: Categories ordered from least to most restrictive; ``unknown`` ranks last.
CATEGORIES = ("permissive", "weak-copyleft", "strong-copyleft", "proprietary", "unknown")

#: Policy used when ``policy`` is ``None``.  Keys:
#:
#: - ``allowed_categories``: categories that pass;
#: - ``allowed_licenses``: SPDX ids that always pass, whatever their category;
#: - ``denied_licenses``: SPDX ids that always fail, whatever their category;
#: - ``ignored_packages``: package names exempt from the policy;
#: - ``extra_licenses``: SPDX id (or ``LicenseRef-*``) to category, extending
#:   or overriding the built-in table.
DEFAULT_POLICY: dict[str, object] = {
    "allowed_categories": ("permissive", "weak-copyleft"),
    "allowed_licenses": (),
    "denied_licenses": (),
    "ignored_packages": (),
    "extra_licenses": {},
}

_KNOWN_LICENSES: dict[str, tuple[str, ...]] = {
    "permissive": (
        "0BSD", "Apache-1.1", "Apache-2.0", "BlueOak-1.0.0", "BSD-2-Clause",
        "BSD-3-Clause", "BSD-3-Clause-Clear", "BSL-1.0", "CC-BY-3.0", "CC-BY-4.0",
        "CC0-1.0", "HPND", "ISC", "MIT", "MIT-0", "NCSA", "PostgreSQL", "PSF-2.0",
        "Python-2.0", "Unlicense", "WTFPL", "X11", "Zlib",
    ),
    "weak-copyleft": (
        "CDDL-1.0", "CDDL-1.1", "CPL-1.0", "EPL-1.0", "EPL-2.0", "LGPL-2.0",
        "LGPL-2.0-only", "LGPL-2.0-or-later", "LGPL-2.1", "LGPL-2.1-only",
        "LGPL-2.1-or-later", "LGPL-3.0", "LGPL-3.0-only", "LGPL-3.0-or-later",
        "MPL-1.1", "MPL-2.0", "MS-RL",
    ),
    "strong-copyleft": (
        "AGPL-3.0", "AGPL-3.0-only", "AGPL-3.0-or-later", "CC-BY-SA-4.0",
        "EUPL-1.1", "EUPL-1.2", "GPL-2.0", "GPL-2.0-only", "GPL-2.0-or-later",
        "GPL-3.0", "GPL-3.0-only", "GPL-3.0-or-later", "OSL-3.0", "SSPL-1.0",
    ),
    "proprietary": (
        "BUSL-1.1", "Commercial", "Elastic-2.0", "LicenseRef-Proprietary",
        "Proprietary", "UNLICENSED",
    ),
    "unknown": ("NOASSERTION", "NONE"),
}

#: Common free-form license names mapped to their SPDX id.
_ALIASES = {
    "apache 2.0": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache software license": "Apache-2.0",
    "bsd license": "BSD-3-Clause",
    "mit license": "MIT",
    "mozilla public license 2.0": "MPL-2.0",
}

#: Exceptions that permit linking without the copyleft spreading.
_LINKING_EXCEPTIONS = frozenset({"classpath-exception-2.0", "gcc-exception-3.1"})

_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")

# Parsed expression: ("leaf", license id, exception or None) or ("and" | "or", children).
Node = tuple


class _ParseError(ValueError):
    pass


@dataclass(frozen=True)
class LicenseFinding:
    """The license classification and policy verdict for one dependency."""

    name: str
    version: str
    license: str
    licenses: tuple[str, ...]
    category: str
    allowed: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "version": self.version,
            "license": self.license,
            "licenses": list(self.licenses),
            "category": self.category,
            "allowed": self.allowed,
            "reason": self.reason,
        }


def _license_table(extra: Mapping[str, str]) -> dict[str, tuple[str, str]]:
    """Map lower-cased id to ``(canonical id, category)``."""
    table = {
        spdx.lower(): (spdx, category)
        for category, ids in _KNOWN_LICENSES.items()
        for spdx in ids
    }
    for spdx, category in extra.items():
        table[spdx.lower()] = (spdx, category)
    return table


def _parse(expression: str) -> Node:
    tokens = _TOKEN_RE.findall(expression)
    position = 0

    def peek() -> str | None:
        return tokens[position] if position < len(tokens) else None

    def take() -> str:
        nonlocal position
        if position >= len(tokens):
            raise _ParseError("unexpected end of expression")
        position += 1
        return tokens[position - 1]

    def keyword(token: str | None) -> str | None:
        upper = token.upper() if token else None
        return upper if upper in ("AND", "OR", "WITH") else None

    def operation(op: str, operand) -> Node:
        children = [operand()]
        while keyword(peek()) == op.upper():
            take()
            children.append(operand())
        return children[0] if len(children) == 1 else (op, children)

    def atom() -> Node:
        token = take()
        if token == "(":
            node = operation("or", conjunction)
            if take() != ")":
                raise _ParseError("expected ')'")
            return node
        if token == ")" or keyword(token):
            raise _ParseError(f"unexpected {token!r}")
        exception = None
        if keyword(peek()) == "WITH":
            take()
            exception = take()
            if exception in ("(", ")") or keyword(exception):
                raise _ParseError(f"unexpected {exception!r}")
        return ("leaf", token, exception)

    def conjunction() -> Node:
        return operation("and", atom)

    node = operation("or", conjunction)
    if peek() is not None:
        raise _ParseError(f"unexpected {peek()!r}")
    return node


def _leaf_category(
    spdx: str, exception: str | None, table: Mapping[str, tuple[str, str]]
) -> tuple[str, str]:
    """Return ``(canonical id, category)`` for one license identifier."""
    plus = "+" if spdx.endswith("+") and len(spdx) > 1 else ""
    canonical, category = table.get(spdx[: len(spdx) - len(plus)].lower(), (spdx, "unknown"))
    if category == "strong-copyleft" and exception and exception.lower() in _LINKING_EXCEPTIONS:
        category = "weak-copyleft"
    return canonical + plus, category


def _leaves(node: Node) -> list[Node]:
    if node[0] == "leaf":
        return [node]
    return [leaf for child in node[1] for leaf in _leaves(child)]


def _category(node: Node, table: Mapping[str, tuple[str, str]]) -> str:
    if node[0] == "leaf":
        return _leaf_category(node[1], node[2], table)[1]
    ranks = [CATEGORIES.index(_category(child, table)) for child in node[1]]
    return CATEGORIES[min(ranks) if node[0] == "or" else max(ranks)]


def _parse_license(raw: str) -> Node:
    text = raw.strip()
    alias = _ALIASES.get(text.lower())
    return ("leaf", alias, None) if alias else _parse(text)


def classify_license(expression: str | None, extra_licenses: Mapping[str, str] | None = None) -> str:
    """Return the category of an SPDX ``expression``; empty or malformed is ``unknown``."""
    if not expression or not expression.strip():
        return "unknown"
    try:
        node = _parse_license(expression)
    except _ParseError:
        return "unknown"
    return _category(node, _license_table(extra_licenses or {}))


@dataclass(frozen=True)
class _Policy:
    allowed_categories: frozenset[str]
    allowed_licenses: frozenset[str]
    denied_licenses: frozenset[str]
    ignored_packages: frozenset[str]
    table: Mapping[str, tuple[str, str]]


def _strings(policy: Mapping[str, object], key: str) -> frozenset[str]:
    value = policy[key]
    if isinstance(value, str) or not isinstance(value, Iterable):
        raise TypeError(f"policy[{key!r}] must be a collection of strings")
    items = list(value)
    if not all(isinstance(item, str) for item in items):
        raise TypeError(f"policy[{key!r}] must contain only strings")
    return frozenset(items)


def _build_policy(policy: Mapping[str, object] | None) -> _Policy:
    merged = {**DEFAULT_POLICY, **(policy or {})}
    unknown_keys = sorted(set(merged) - set(DEFAULT_POLICY))
    if unknown_keys:
        raise ValueError(f"unknown policy keys: {', '.join(unknown_keys)}")
    extra = merged["extra_licenses"]
    if not isinstance(extra, Mapping):
        raise TypeError("policy['extra_licenses'] must be a mapping")
    categories = _strings(merged, "allowed_categories")
    for category in sorted(categories | set(extra.values())):
        if category not in CATEGORIES:
            raise ValueError(f"unknown license category: {category!r}")
    table = _license_table(extra)
    return _Policy(
        allowed_categories=categories,
        allowed_licenses=frozenset(s.lower() for s in _strings(merged, "allowed_licenses")),
        denied_licenses=frozenset(s.lower() for s in _strings(merged, "denied_licenses")),
        ignored_packages=frozenset(_strings(merged, "ignored_packages")),
        table=table,
    )


def _verdict(node: Node, policy: _Policy) -> tuple[bool, list[str]]:
    """Return whether ``node`` satisfies ``policy`` and, if not, why."""
    if node[0] == "leaf":
        canonical, category = _leaf_category(node[1], node[2], policy.table)
        key = canonical.rstrip("+").lower()
        if key in policy.denied_licenses:
            return False, [f"{canonical} is denied by policy"]
        if key in policy.allowed_licenses or category in policy.allowed_categories:
            return True, []
        return False, [f"{canonical} is {category}, which policy does not allow"]
    results = [_verdict(child, policy) for child in node[1]]
    combine = any if node[0] == "or" else all
    if combine(ok for ok, _ in results):
        return True, []
    reasons = [reason for _, child_reasons in results for reason in child_reasons]
    return False, list(dict.fromkeys(reasons))


def _audit_one(package: object, policy: _Policy) -> LicenseFinding:
    if not isinstance(package, Mapping):
        raise TypeError(f"package must be a mapping, got {type(package).__name__}")
    name = package.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("package 'name' must be a non-empty string")
    version = package.get("version") or ""
    raw = package.get("license")
    if not isinstance(version, str) or not (raw is None or isinstance(raw, str)):
        raise TypeError(f"{name}: 'version' and 'license' must be strings")
    name, license_text = name.strip(), (raw or "").strip()

    if not license_text:
        finding = LicenseFinding(name, version, "", (), "unknown", False, "no license declared")
    else:
        try:
            node = _parse_license(license_text)
        except _ParseError as error:
            finding = LicenseFinding(
                name, version, license_text, (), "unknown", False,
                f"malformed license expression: {error}",
            )
        else:
            licenses = sorted({_leaf_category(leaf[1], leaf[2], policy.table)[0] for leaf in _leaves(node)})
            allowed, reasons = _verdict(node, policy)
            finding = LicenseFinding(
                name, version, license_text, tuple(licenses), _category(node, policy.table),
                allowed, "; ".join(reasons) or None,
            )
    if name in policy.ignored_packages:
        return LicenseFinding(
            finding.name, finding.version, finding.license, finding.licenses,
            finding.category, True, "exempted by policy",
        )
    return finding


def audit_dependency_licenses(
    packages: Iterable[Mapping[str, object]], *, policy: Mapping[str, object] | None = None
) -> list[LicenseFinding]:
    """Classify each package's license and check it against ``policy``.

    ``packages`` holds mappings with a ``name``, an optional ``version`` and
    an optional ``license`` SPDX expression.  ``policy`` entries override
    :data:`DEFAULT_POLICY`; unknown keys or categories raise ``ValueError``.
    Returns findings sorted by package name (case-insensitively) and version.
    """
    resolved = _build_policy(policy)
    findings = [_audit_one(package, resolved) for package in packages]
    return sorted(findings, key=lambda f: (f.name.lower(), f.name, f.version, f.license))


def _summary(findings: Iterable[LicenseFinding]) -> dict[str, object]:
    findings = list(findings)
    violations = sum(not finding.allowed for finding in findings)
    return {
        "total": len(findings),
        "violations": violations,
        "by_category": {c: sum(f.category == c for f in findings) for c in CATEGORIES},
        "ok": violations == 0,
    }


def render_license_report_json(findings: Iterable[LicenseFinding]) -> str:
    """Render ``findings`` as a deterministic JSON document ending in a newline."""
    findings = list(findings)
    report = {**_summary(findings), "findings": [finding.to_dict() for finding in findings]}
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ") or "-"


def render_license_report_md(findings: Iterable[LicenseFinding]) -> str:
    """Render ``findings`` as a deterministic Markdown compliance report."""
    findings = list(findings)
    summary = _summary(findings)
    status = "PASS" if summary["ok"] else "FAIL"
    lines = [
        "# Dependency License Report",
        "",
        f"**Status:** {status} ({summary['violations']} of {summary['total']} "
        "dependencies violate the license policy)",
        "",
        "| Category | Dependencies |",
        "| --- | ---: |",
        *(f"| {category} | {count} |" for category, count in summary["by_category"].items()),
        "",
        "## Violations",
        "",
    ]
    violations = [finding for finding in findings if not finding.allowed]
    if violations:
        lines += ["| Package | Version | License | Category | Reason |", "| --- | --- | --- | --- | --- |"]
        lines += [
            f"| {_cell(f.name)} | {_cell(f.version)} | {_cell(f.license)} | {f.category} "
            f"| {_cell(f.reason or '')} |"
            for f in violations
        ]
    else:
        lines.append("No policy violations.")
    lines += ["", "## Dependencies", ""]
    if findings:
        lines += ["| Package | Version | License | Category | Allowed |", "| --- | --- | --- | --- | --- |"]
        lines += [
            f"| {_cell(f.name)} | {_cell(f.version)} | {_cell(f.license)} | {f.category} "
            f"| {'yes' if f.allowed else 'no'} |"
            for f in findings
        ]
    else:
        lines.append("No dependencies audited.")
    return "\n".join(lines) + "\n"
