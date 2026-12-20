"""Evaluate a normalized Dockerfile rule inventory against a named hardening ruleset.

Pure standard library.  :func:`evaluateHardeningRuleset` takes a rule
inventory -- a mapping of rule id to ``True`` when the Dockerfile satisfies
the rule and ``False`` when it does not -- and the name of one of the
:data:`RULESETS`.  It returns one :class:`HardeningRuleResult` per rule of the
ruleset, sorted by severity (errors first) and then by rule id, so the same
input always yields the same output.

Rule ids in the inventory are normalized before lookup: surrounding
whitespace is stripped, letters are lower-cased and ``-`` is read as ``_``,
so ``"Non-Root-User"`` names ``non_root_user``.  Inventory entries for rules
outside the chosen ruleset are ignored.  A ruleset rule that is missing from
the inventory fails: a check that was never run cannot vouch for the image.

Every result carries the rule's severity and a remediation hint.  The hint is
empty for a passing rule.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "ERROR",
    "RULES",
    "RULESETS",
    "SEVERITIES",
    "WARNING",
    "HardeningRuleResult",
    "evaluateHardeningRuleset",
]

ERROR = "error"
WARNING = "warning"

#: Result severities, most severe first.
SEVERITIES = (ERROR, WARNING)
_SEVERITY_ORDER = {severity: index for index, severity in enumerate(SEVERITIES)}

#: Known rules: rule id -> (severity, remediation hint).
RULES: Mapping[str, tuple[str, str]] = {
    "base_image_pinned": (
        WARNING,
        "Pin every FROM image to an explicit tag or, better, an @sha256 digest.",
    ),
    "healthcheck_defined": (
        WARNING,
        "Add a HEALTHCHECK instruction to the final stage instead of HEALTHCHECK NONE.",
    ),
    "no_add_instruction": (
        WARNING,
        "Use COPY instead of ADD; fetch remote files with a verified download in RUN.",
    ),
    "no_package_cache": (
        WARNING,
        "Remove package manager caches in the same RUN layer (e.g. rm -rf /var/lib/apt/lists/*).",
    ),
    "no_secrets_in_arg": (
        ERROR,
        "Declare secret build arguments without defaults or use RUN --mount=type=secret.",
    ),
    "no_secrets_in_env": (
        ERROR,
        "Do not bake secrets into ENV; inject them at runtime or use build secrets.",
    ),
    "non_root_user": (
        ERROR,
        "End the final stage with USER set to a non-root user or uid.",
    ),
}

#: Named rulesets: ruleset name -> rule ids it enforces.
RULESETS: Mapping[str, tuple[str, ...]] = {
    "baseline": ("no_secrets_in_arg", "no_secrets_in_env", "non_root_user"),
    "strict": tuple(sorted(RULES)),
}


@dataclass(frozen=True)
class HardeningRuleResult:
    """The outcome of one ruleset rule.

    ``rule_id`` is a key of :data:`RULES`, ``severity`` is one of
    :data:`SEVERITIES` and ``passed`` tells whether the inventory satisfies the
    rule.  ``remediation`` explains how to fix a failing rule and is empty
    when the rule passed.
    """

    rule_id: str
    severity: str
    passed: bool
    remediation: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return asdict(self)


def _normalize_rule_id(rule_id: object) -> str:
    if not isinstance(rule_id, str):
        raise TypeError(f"rule id must be a str, got {type(rule_id).__name__}")
    normalized = rule_id.strip().lower().replace("-", "_")
    if not normalized:
        raise ValueError("rule id must not be empty")
    return normalized


def _normalize_inventory(rules: Mapping[str, bool]) -> dict[str, bool]:
    """Return the inventory keyed by normalized rule id.

    Raises:
        TypeError: If a key is not a string or a value is not a bool.
        ValueError: If a key is empty or two keys normalize to the same id
            with different values.
    """
    inventory: dict[str, bool] = {}
    for rule_id, passed in rules.items():
        normalized = _normalize_rule_id(rule_id)
        if not isinstance(passed, bool):
            raise TypeError(f"rule {rule_id!r} must map to a bool, got {type(passed).__name__}")
        if inventory.get(normalized, passed) != passed:
            raise ValueError(f"rule {normalized!r} is listed with conflicting results")
        inventory[normalized] = passed
    return inventory


def _sort_key(result: HardeningRuleResult) -> tuple[int, str]:
    return (_SEVERITY_ORDER[result.severity], result.rule_id)


def evaluateHardeningRuleset(rules: Mapping[str, bool], ruleset: str) -> list[HardeningRuleResult]:
    """Evaluate the rule inventory ``rules`` against the ruleset named ``ruleset``.

    ``ruleset`` is a key of :data:`RULESETS`, matched case-insensitively.
    Returns one :class:`HardeningRuleResult` per rule of the ruleset, sorted
    by severity and then rule id.  A rule missing from ``rules`` fails.

    Raises:
        TypeError: If ``rules`` is not a mapping, ``ruleset`` is not a string,
            or the inventory holds a non-string key or non-bool value.
        ValueError: If ``ruleset`` is unknown, or the inventory holds an empty
            key or conflicting duplicate keys.
    """
    if not isinstance(rules, Mapping):
        raise TypeError(f"rules must be a mapping, got {type(rules).__name__}")
    if not isinstance(ruleset, str):
        raise TypeError(f"ruleset must be a str, got {type(ruleset).__name__}")
    name = ruleset.strip().lower()
    if name not in RULESETS:
        known = ", ".join(sorted(RULESETS))
        raise ValueError(f"unknown ruleset {ruleset!r}; expected one of: {known}")
    inventory = _normalize_inventory(rules)
    results = []
    for rule_id in RULESETS[name]:
        severity, hint = RULES[rule_id]
        passed = inventory.get(rule_id, False)
        results.append(HardeningRuleResult(rule_id, severity, passed, "" if passed else hint))
    return sorted(results, key=_sort_key)
