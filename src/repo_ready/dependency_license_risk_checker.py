"""Classify the declared licenses of manifest dependencies into risk tiers.

Pure standard library.  :func:`checkDependencyLicenseRisk` takes a dependency
manifest and returns a deterministic, JSON-ready risk report.  A manifest is
either:

- a sequence of package records, or
- a mapping with a ``dependencies`` sequence,

where each record declares a package ``name``, an optional ``version`` and an
optional ``license`` (``license``, ``license_expression`` or ``licenses``).
A missing, empty or ``NOASSERTION`` license, a non-string license, an
unrecognised identifier or a malformed SPDX expression is flagged as
``unknown`` -- never silently treated as safe.

Every declared license falls into one of the :data:`TIERS`:

- ``allowed``: permissive licenses that need no action (MIT, Apache-2.0,
  BSD-3-Clause, ISC, ...);
- ``review``: weak copyleft (LGPL, MPL, EPL, CDDL, ...), a GNU copyleft
  license paired with a linking exception (``Classpath-exception-2.0``,
  ``GCC-exception-3.1``) and anything the manifest marks unknown, which needs
  legal review before shipping;
- ``blocked``: strong copyleft (GPL, AGPL, EUPL, SSPL, ...) and proprietary
  or source-available licenses (``Proprietary``, npm's ``UNLICENSED``,
  ``BUSL-1.1``), which must not be shipped.

Findings :attr:`LicenseFinding.copyleft` when the license is strong or weak
copyleft and :attr:`LicenseFinding.unknown` when no license could be
classified.  Expressions follow SPDX semantics: ``OR`` lets the consumer pick
the least risky option and ``AND`` imposes the most risky one, ``AND`` binds
tighter than ``OR`` and parentheses group; the tier of an expression is the
``OR`` minimum or ``AND`` maximum of its operands in :data:`TIERS` order so
that ``blocked > review > allowed``.  Identifiers match case-insensitively,
a trailing ``+`` ("or later") is accepted and common aliases such as
``"MIT License"`` map to their SPDX id.

The report lists ``dependencies`` sorted by name, version and license, gives
``totals`` per tier (and for the copyleft and unknown flags), and a
``findings`` list with one entry per dependency that is not ``allowed``.
Unknown licenses and copyleft findings are emitted first, then the remaining
review and blocked findings, each group sorted by package.  The report holds
no timestamps, paths or environment values, so identical manifests always
yield identical reports.  :func:`renderRiskReportJson` renders the report as
ASCII JSON, which escapes non-ASCII characters instead of leaving them raw.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_POLICY",
    "TIERS",
    "LicenseFinding",
    "checkDependencyLicenseRisk",
    "classify_license",
    "renderRiskReportJson",
]

#: Tiers ordered from least to most risky; an SPDX expression combines them
#: with ``OR`` taking the minimum and ``AND`` the maximum.
TIERS: tuple[str, ...] = ("allowed", "review", "blocked")

_TIER_INDEX: dict[str, int] = {tier: index for index, tier in enumerate(TIERS)}

#: Policy used when ``policy`` is ``None``.  Keys:
#:
#: - ``tiers``: SPDX ids that always take the given tier, whatever their
#:   built-in tier (``"allowed"``, ``"review"`` or ``"blocked"``);
#: - ``ignored_packages``: package names exempt from findings;
#: - ``linking_exceptions``: exception ids that relax a strong copyleft
#:   license from ``blocked`` to ``review``.
DEFAULT_POLICY: dict[str, object] = {
    "tiers": {},
    "ignored_packages": (),
    "linking_exceptions": ("classpath-exception-2.0", "gcc-exception-3.1"),
}

#: License ids per built-in tier.  ``unknown`` lists ids that are recognised
#: but carry no usable license grant, so they classify as ``review``.
_BUILTIN_TIERS: dict[str, tuple[str, ...]] = {
    "allowed": (
        "0BSD",
        "Apache-1.1",
        "Apache-2.0",
        "BlueOak-1.0.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSD-3-Clause-Clear",
        "BSD-4-Clause",
        "BSL-1.0",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "CC-PDDC",
        "CC0-1.0",
        "HPND",
        "ISC",
        "MIT",
        "MIT-0",
        "NCSA",
        "PostgreSQL",
        "PSF-2.0",
        "Python-2.0",
        "Unlicense",
        "WTFPL",
        "X11",
        "Zlib",
    ),
    "review": (
        "Artistic-2.0",
        "CDDL-1.0",
        "CDDL-1.1",
        "CPL-1.0",
        "EPL-1.0",
        "EPL-2.0",
        "LGPL-2.0",
        "LGPL-2.0-only",
        "LGPL-2.0-or-later",
        "LGPL-2.1",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "MPL-1.1",
        "MPL-2.0",
        "MS-RL",
    ),
    "blocked": (
        "AGPL-1.0-only",
        "AGPL-1.0-or-later",
        "AGPL-3.0",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "BUSL-1.1",
        "CC-BY-SA-4.0",
        "Commercial",
        "Elastic-2.0",
        "EUPL-1.1",
        "EUPL-1.2",
        "GPL-1.0-only",
        "GPL-1.0-or-later",
        "GPL-2.0",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LicenseRef-Proprietary",
        "OSL-3.0",
        "Proprietary",
        "SSPL-1.0",
        "UNLICENSED",
    ),
    "unknown": ("NOASSERTION", "NONE", "UNKNOWN"),
}

#: Strong copyleft ids: the ``blocked`` tier without the proprietary,
#: source-available and non-license entries.  Weak copyleft ids are the
#: ``review`` tier.  A strong copyleft under a linking exception is relaxed to
#: ``review`` and stays copyleft; an id a policy forces to ``allowed`` is not
#: reported as copyleft.
_STRONG_COPYLEFT = frozenset(
    identifier
    for identifier in _BUILTIN_TIERS["blocked"]
    if not identifier.startswith(
        ("BUSL-", "Commercial", "Elastic-", "LicenseRef-", "Proprietary", "UNLICENSED")
    )
)
_COPYLEFT_IDS = frozenset(
    identifier.lower() for identifier in (*_BUILTIN_TIERS["review"], *_STRONG_COPYLEFT)
)

#: Ids that are recognised without granting a usable license.
_UNKNOWN_IDS = frozenset({"noassertion", "none", "unknown"})
#: npm's ``SEE LICENSE IN <file>`` form defers the license to a file.
_SEE_LICENSE_PREFIX = "see license in "

#: Reader-friendly license names mapped to their SPDX id.
_ALIASES = {
    "apache 2": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache software license": "Apache-2.0",
    "bsd": "BSD-3-Clause",
    "bsd license": "BSD-3-Clause",
    "gpl": "GPL-3.0-only",
    "gplv3": "GPL-3.0-only",
    "lgpl": "LGPL-3.0-only",
    "mit license": "MIT",
    "mozilla public license 2.0": "MPL-2.0",
    "public domain": "Unlicense",
    "the unlicense": "Unlicense",
    "unlicensed": "Proprietary",
}

#: Linking exceptions used unless ``policy["linking_exceptions"]`` overrides them.
_LINKING_EXCEPTIONS = DEFAULT_POLICY["linking_exceptions"]

_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")

# Parsed expression: ("leaf", license id, exception or None) or
# ("and" | "or", children).
Node = tuple


class _ParseError(ValueError):
    pass


class _LicenseFileReference(_ParseError):
    """The manifest points at a license file instead of naming a license id."""


@dataclass(frozen=True)
class LicenseFinding:
    """The license tier and risk verdict for one dependency.

    Attributes:
        name: Package name, stripped of surrounding whitespace.
        version: Declared version, or ``""`` when the manifest omits it.
        license: The declared license text (trimmed); ``""`` when missing.
        licenses: Canonical license ids the expression names, sorted.
        tier: One of :data:`TIERS`.
        copyleft: True when the classification involves a copyleft license.
        unknown: True when no license could be classified (missing, malformed
            or unrecognised).
        reason: Why the dependency is not ``allowed``; None when it is.
    """

    name: str
    version: str
    license: str
    licenses: tuple[str, ...]
    tier: str
    copyleft: bool
    unknown: bool
    reason: str | None = None

    @property
    def allowed(self) -> bool:
        """True when the dependency is in the ``allowed`` tier."""
        return self.tier == "allowed"

    @property
    def blocked(self) -> bool:
        """True when the dependency is in the ``blocked`` tier."""
        return self.tier == "blocked"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dict with a ``licenses`` list."""
        return {
            "name": self.name,
            "version": self.version,
            "license": self.license,
            "licenses": list(self.licenses),
            "tier": self.tier,
            "copyleft": self.copyleft,
            "unknown": self.unknown,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class _Policy:
    tiers: Mapping[str, tuple[str, str, bool, bool]]
    ignored_packages: frozenset[str]
    linking_exceptions: frozenset[str]


def _license_table(
    overrides: Mapping[str, str], linking_exceptions: frozenset[str]
) -> dict[str, tuple[str, str, bool, bool]]:
    """Map lower-cased id to ``(canonical id, tier, copyleft, unknown)``."""
    table: dict[str, tuple[str, str, bool, bool]] = {}
    for tier, ids in _BUILTIN_TIERS.items():
        for spdx in ids:
            copyleft = tier == "review" or spdx in _STRONG_COPYLEFT
            unknown = tier == "unknown" or spdx.lower() in _UNKNOWN_IDS
            table[spdx.lower()] = (spdx, "review" if tier == "unknown" else tier, copyleft, unknown)
    for spdx, tier in overrides.items():
        copyleft = spdx.lower() in _COPYLEFT_IDS and tier != "allowed"
        table[spdx.lower()] = (spdx, tier, copyleft, False)
    for exception in linking_exceptions:
        table[exception.lower()] = (exception, "allowed", False, False)
    return table


def _strings(namespace: Mapping[str, object], key: str) -> frozenset[str]:
    value = namespace[key]
    if isinstance(value, str) or not isinstance(value, Iterable):
        raise TypeError(f"policy[{key!r}] must be a collection of strings")
    items = list(value)
    if not all(isinstance(item, str) for item in items):
        raise TypeError(f"policy[{key!r}] must contain only strings")
    return frozenset(items)


def _build_policy(policy: Mapping[str, object] | None) -> _Policy:
    if policy is None:
        policy = {}
    if not isinstance(policy, Mapping):
        raise TypeError("policy must be a mapping")
    unknown_keys = sorted(set(policy) - set(DEFAULT_POLICY))
    if unknown_keys:
        raise ValueError(f"unknown policy keys: {', '.join(unknown_keys)}")
    tiers = policy.get("tiers", {})
    if not isinstance(tiers, Mapping):
        raise TypeError("policy['tiers'] must be a mapping")
    overrides: dict[str, str] = {}
    for spdx, tier in tiers.items():
        if not isinstance(spdx, str) or not spdx.strip():
            raise TypeError("policy['tiers'] keys must be non-empty strings")
        if tier not in TIERS:
            raise ValueError(f"unknown license tier: {tier!r}")
        overrides[spdx.strip()] = tier
    merged = {**DEFAULT_POLICY, **policy}
    ignored = _strings(merged, "ignored_packages")
    exceptions = _strings(merged, "linking_exceptions")
    return _Policy(
        tiers=_license_table(overrides, exceptions),
        ignored_packages=ignored,
        linking_exceptions=frozenset(identifier.lower() for identifier in exceptions),
    )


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


def _parse_license(raw: str) -> Node:
    text = raw.strip()
    alias = _ALIASES.get(text.lower())
    return ("leaf", alias, None) if alias else _parse(text)


def _parse_text(raw: str) -> Node:
    """Parse one declared license text into an expression node."""
    text = raw.strip()
    if text.lower().startswith(_SEE_LICENSE_PREFIX):
        # npm's "SEE LICENSE IN <file>" defers to a file, not an SPDX id.
        raise _LicenseFileReference(text)
    return _parse_license(text)


def _canonical_parts(identifier: str) -> tuple[str, str]:
    """Return ``(base id, "+" or "")`` for an identifier that may end in ``+``."""
    plus = "+" if identifier.endswith("+") and len(identifier) > 1 else ""
    return identifier[: len(identifier) - len(plus)], plus


def _leaf(
    spdx: str,
    exception: str | None,
    table: Mapping[str, tuple[str, str, bool, bool]],
    linking_exceptions: frozenset[str],
) -> tuple[str, str, bool, bool]:
    """Return ``(canonical id, tier, copyleft, unknown)`` for one identifier."""
    base, plus = _canonical_parts(spdx)
    lower = base.lower()
    if lower in table:
        canonical, tier, copyleft, unknown = table[lower]
    else:
        canonical, tier, copyleft, unknown = spdx, "review", lower in _COPYLEFT_IDS, True
    if exception and exception.lower() in linking_exceptions and tier == "blocked":
        # A linking exception lets the copyleft code be linked, so it is review.
        tier = "review"
    if tier == "allowed":
        copyleft = unknown = False
    return canonical + plus, tier, copyleft, unknown


def _leaves(node: Node) -> list[Node]:
    if node[0] == "leaf":
        return [node]
    return [leaf for child in node[1] for leaf in _leaves(child)]


def _evaluate(node: Node, policy: _Policy) -> tuple[str, bool, bool]:
    """Return the tier of ``node`` and whether it involves copyleft or unknowns."""
    if node[0] == "leaf":
        _, tier, copyleft, unknown = _leaf(
            node[1], node[2], policy.tiers, policy.linking_exceptions
        )
        return tier, copyleft, unknown
    results = [_evaluate(child, policy) for child in node[1]]
    ranks = [_TIER_INDEX[tier] for tier, _, _ in results]
    tier = TIERS[min(ranks) if node[0] == "or" else max(ranks)]
    selected = [result for result, rank in zip(results, ranks) if rank == _TIER_INDEX[tier]]
    copyleft = any(result[1] for result in selected)
    unknown = any(result[2] for result in selected)
    return tier, copyleft, unknown


def _classify(expression: str | None, policy: _Policy) -> tuple[str, tuple[str, ...], bool, bool]:
    """Return ``(tier, canonical ids, copyleft, unknown)`` for an expression."""
    text = (expression or "").strip()
    if not text:
        return "review", (), False, True
    if text.lower().startswith(_SEE_LICENSE_PREFIX):
        return "review", (), False, True
    try:
        node = _parse_text(text)
    except _ParseError:
        return "review", (), False, True
    tier, copyleft, unknown = _evaluate(node, policy)
    return tier, _names([node], policy), copyleft, unknown


def classify_license(
    expression: str | None,
    *,
    tiers: Mapping[str, str] | None = None,
    linking_exceptions: Iterable[str] | None = None,
) -> str:
    """Return the :data:`TIERS` tier of an SPDX ``expression``.

    A missing, empty or malformed expression is ``review``.  ``tiers`` maps
    license ids to a tier, overriding the built-in table, and
    ``linking_exceptions`` replaces the default set of linking exceptions.
    """
    policy = _build_policy(
        {
            "tiers": dict(tiers or {}),
            "linking_exceptions": tuple(linking_exceptions)
            if linking_exceptions is not None
            else _LINKING_EXCEPTIONS,
        }
    )
    return _classify(expression, policy)[0]


def _names(nodes: Iterable[Node], policy: _Policy) -> tuple[str, ...]:
    """Return the sorted canonical license ids an expression names."""
    return tuple(
        sorted(
            {
                _leaf(leaf[1], leaf[2], policy.tiers, policy.linking_exceptions)[0]
                for node in nodes
                for leaf in _leaves(node)
            }
        )
    )


def _license_parts(raw: object) -> list[str]:
    """Return the license strings a record's raw license value is made of."""
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw] if raw.strip() else []
    if isinstance(raw, Mapping):
        return _license_parts(raw.get("type") or raw.get("name") or raw.get("id"))
    if isinstance(raw, Sequence):
        return [part for item in raw for part in _license_parts(item)]
    return [str(raw)] if str(raw).strip() else []


def _license_text(parts: Sequence[str]) -> str:
    """Join declared license strings for display; ``;`` separates alternatives."""
    return "; ".join(part.strip() for part in parts if part.strip())


def _audit_one(record: object, policy: _Policy) -> LicenseFinding:
    if not isinstance(record, Mapping):
        raise TypeError(f"package must be a mapping, got {type(record).__name__}")
    name = record.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("package 'name' must be a non-empty string")
    name = name.strip()
    version = record.get("version")
    if version is None:
        version = ""
    elif not isinstance(version, str):
        raise TypeError(f"{name}: 'version' must be a string")
    version = version.strip()
    raw = next(
        (
            record[key]
            for key in ("license", "license_expression", "licenses")
            if record.get(key) is not None
        ),
        None,
    )
    if isinstance(raw, (bytes, bytearray)):
        raise TypeError(f"{name}: 'license' must be a string, sequence or mapping")
    parts = _license_parts(raw)
    license_text = _license_text(parts)

    if not parts:
        finding = LicenseFinding(
            name, version, "", (), "review", False, True, "no license declared"
        )
    else:
        try:
            nodes = [_parse_text(part) for part in parts]
        except _LicenseFileReference:
            finding = LicenseFinding(
                name,
                version,
                license_text,
                (),
                "review",
                False,
                True,
                f"unknown license: {license_text} names a license file rather than an SPDX id",
            )
        except _ParseError as error:
            finding = LicenseFinding(
                name,
                version,
                license_text,
                (),
                "review",
                False,
                True,
                f"malformed license expression: {error}",
            )
        else:
            # A list of declared licenses offers the consumer a choice.
            tier, copyleft, unknown = _evaluate(("or", nodes), policy)
            names = _names(nodes, policy)
            detail = "unknown license" if unknown else f"{'copyleft' if copyleft else tier} license"
            finding = LicenseFinding(
                name,
                version,
                license_text,
                names,
                tier,
                copyleft,
                unknown,
                None if tier == "allowed" else f"{detail}: {license_text}",
            )

    if name in policy.ignored_packages:
        return LicenseFinding(
            finding.name,
            finding.version,
            finding.license,
            finding.licenses,
            "allowed",
            finding.copyleft,
            finding.unknown,
            "exempted by policy",
        )
    return finding


def _records(manifest: object) -> list[object]:
    if isinstance(manifest, Mapping):
        dependencies = manifest.get("dependencies", ())
        if isinstance(dependencies, (str, bytes, bytearray)) or not isinstance(dependencies, Iterable):
            raise TypeError("manifest['dependencies'] must be a sequence of package mappings")
        manifest = list(dependencies)
    if isinstance(manifest, (str, bytes, bytearray)) or not isinstance(manifest, Iterable):
        raise TypeError(f"manifest must be a mapping or a sequence, got {type(manifest).__name__}")
    return list(manifest)


def checkDependencyLicenseRisk(
    manifest: object,
    *,
    policy: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Classify every dependency of ``manifest`` and return a risk report.

    ``manifest`` is a sequence of package mappings or a mapping holding a
    ``dependencies`` sequence.  ``policy`` entries override
    :data:`DEFAULT_POLICY`; unknown keys or tiers raise ``ValueError`` and
    wrongly typed values raise ``TypeError``.

    Returns a dict with ``ok`` (True when nothing is blocked or unknown),
    ``total``, ``totals`` (counts per tier plus ``copyleft`` and ``unknown``),
    ``dependencies`` (every :class:`LicenseFinding` as a dict, sorted by name,
    version and license) and ``findings`` (the non-allowed ones, unknown and
    copyleft findings first).
    """
    resolved = _build_policy(policy)
    findings = [_audit_one(record, resolved) for record in _records(manifest)]
    findings.sort(key=lambda f: (f.name.lower(), f.name, f.version, f.license))
    totals: dict[str, int] = {tier: 0 for tier in TIERS}
    for finding in findings:
        totals[finding.tier] += 1
    totals["copyleft"] = sum(finding.copyleft for finding in findings)
    totals["unknown"] = sum(finding.unknown for finding in findings)
    flagged = sorted(
        (finding for finding in findings if finding.tier != "allowed"),
        key=lambda f: (not (f.unknown or f.copyleft), f.name.lower(), f.name, f.version, f.license),
    )
    return {
        "ok": totals["blocked"] == 0 and totals["unknown"] == 0,
        "total": len(findings),
        "totals": totals,
        "dependencies": [finding.to_dict() for finding in findings],
        "findings": [finding.to_dict() for finding in flagged],
    }


def renderRiskReportJson(report: Mapping[str, object]) -> str:
    """Render a risk report as deterministic, ASCII-only JSON ending in a newline."""
    return json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
