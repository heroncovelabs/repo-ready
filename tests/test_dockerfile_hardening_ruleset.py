import dataclasses
import json
import unittest

from repo_ready.dockerfile_hardening_ruleset import (
    ERROR,
    RULES,
    RULESETS,
    SEVERITIES,
    WARNING,
    HardeningRuleResult,
    evaluateHardeningRuleset,
)


def all_passing(ruleset: str) -> dict[str, bool]:
    return {rule_id: True for rule_id in RULESETS[ruleset]}


def summary(results: list[HardeningRuleResult]) -> list[tuple[str, str, bool]]:
    return [(result.rule_id, result.severity, result.passed) for result in results]


class TestCatalog(unittest.TestCase):
    def test_every_ruleset_rule_is_known(self) -> None:
        for name, rule_ids in RULESETS.items():
            with self.subTest(ruleset=name):
                self.assertTrue(rule_ids)
                self.assertEqual(len(rule_ids), len(set(rule_ids)))
                self.assertTrue(set(rule_ids) <= set(RULES))

    def test_every_rule_has_severity_and_hint(self) -> None:
        for rule_id, (severity, hint) in RULES.items():
            with self.subTest(rule=rule_id):
                self.assertIn(severity, SEVERITIES)
                self.assertTrue(hint.strip())

    def test_strict_covers_every_rule(self) -> None:
        self.assertEqual(set(RULESETS["strict"]), set(RULES))
        self.assertTrue(set(RULESETS["baseline"]) < set(RULESETS["strict"]))


class TestEvaluateHardeningRuleset(unittest.TestCase):
    def test_all_rules_pass(self) -> None:
        results = evaluateHardeningRuleset(all_passing("strict"), "strict")
        self.assertEqual(len(results), len(RULES))
        self.assertTrue(all(result.passed for result in results))
        self.assertTrue(all(result.remediation == "" for result in results))

    def test_baseline_results(self) -> None:
        rules = {"no_secrets_in_arg": True, "no_secrets_in_env": False, "non_root_user": True}
        self.assertEqual(
            summary(evaluateHardeningRuleset(rules, "baseline")),
            [
                ("no_secrets_in_arg", ERROR, True),
                ("no_secrets_in_env", ERROR, False),
                ("non_root_user", ERROR, True),
            ],
        )

    def test_failing_rule_carries_remediation(self) -> None:
        rules = all_passing("strict") | {"healthcheck_defined": False}
        results = {result.rule_id: result for result in evaluateHardeningRuleset(rules, "strict")}
        failed = results["healthcheck_defined"]
        self.assertFalse(failed.passed)
        self.assertEqual(failed.severity, WARNING)
        self.assertEqual(failed.remediation, RULES["healthcheck_defined"][1])
        self.assertIn("HEALTHCHECK", failed.remediation)

    def test_sorted_by_severity_then_rule_id(self) -> None:
        results = evaluateHardeningRuleset({}, "strict")
        self.assertEqual(
            [result.rule_id for result in results],
            [
                "no_secrets_in_arg",
                "no_secrets_in_env",
                "non_root_user",
                "base_image_pinned",
                "healthcheck_defined",
                "no_add_instruction",
                "no_package_cache",
            ],
        )
        severities = [result.severity for result in results]
        self.assertEqual(severities, sorted(severities, key=SEVERITIES.index))

    def test_missing_rule_fails(self) -> None:
        results = evaluateHardeningRuleset({}, "baseline")
        self.assertEqual(len(results), len(RULESETS["baseline"]))
        for result in results:
            self.assertFalse(result.passed)
            self.assertEqual(result.remediation, RULES[result.rule_id][1])

    def test_rules_outside_ruleset_are_ignored(self) -> None:
        rules = all_passing("baseline") | {"healthcheck_defined": False, "custom_check": False}
        results = evaluateHardeningRuleset(rules, "baseline")
        self.assertEqual([result.rule_id for result in results], sorted(RULESETS["baseline"]))
        self.assertTrue(all(result.passed for result in results))

    def test_rule_ids_are_normalized(self) -> None:
        rules = {" Non-Root-User ": True, "NO_SECRETS_IN_ENV": True, "no-secrets-in-arg": False}
        self.assertEqual(
            summary(evaluateHardeningRuleset(rules, "baseline")),
            [
                ("no_secrets_in_arg", ERROR, False),
                ("no_secrets_in_env", ERROR, True),
                ("non_root_user", ERROR, True),
            ],
        )

    def test_agreeing_duplicate_ids_are_accepted(self) -> None:
        rules = all_passing("baseline") | {"Non-Root-User": True}
        self.assertTrue(all(result.passed for result in evaluateHardeningRuleset(rules, "baseline")))

    def test_conflicting_duplicate_ids_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "conflicting"):
            evaluateHardeningRuleset({"non_root_user": True, "NON-ROOT-USER": False}, "baseline")

    def test_ruleset_name_is_case_insensitive(self) -> None:
        rules = all_passing("strict")
        self.assertEqual(
            evaluateHardeningRuleset(rules, "  STRICT "),
            evaluateHardeningRuleset(rules, "strict"),
        )

    def test_unknown_ruleset_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown ruleset 'paranoid'.*baseline, strict"):
            evaluateHardeningRuleset({}, "paranoid")

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(TypeError):
            evaluateHardeningRuleset([("non_root_user", True)], "baseline")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluateHardeningRuleset({}, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluateHardeningRuleset({1: True}, "baseline")  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            evaluateHardeningRuleset({"non_root_user": "yes"}, "baseline")  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            evaluateHardeningRuleset({"non_root_user": 1}, "baseline")  # type: ignore[dict-item]
        with self.assertRaisesRegex(ValueError, "empty"):
            evaluateHardeningRuleset({"   ": True}, "baseline")

    def test_input_is_not_mutated(self) -> None:
        rules = {"Non-Root-User": False}
        evaluateHardeningRuleset(rules, "strict")
        self.assertEqual(rules, {"Non-Root-User": False})

    def test_deterministic_regardless_of_inventory_order(self) -> None:
        rules = {rule_id: index % 2 == 0 for index, rule_id in enumerate(sorted(RULES))}
        reversed_rules = dict(reversed(list(rules.items())))
        first = evaluateHardeningRuleset(rules, "strict")
        self.assertEqual(first, evaluateHardeningRuleset(reversed_rules, "strict"))
        self.assertEqual(first, evaluateHardeningRuleset(rules, "strict"))


class TestHardeningRuleResult(unittest.TestCase):
    def test_is_frozen(self) -> None:
        result = HardeningRuleResult("non_root_user", ERROR, True, "")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.passed = False  # type: ignore[misc]

    def test_to_dict_is_json_serializable(self) -> None:
        result = evaluateHardeningRuleset({}, "baseline")[0]
        payload = result.to_dict()
        self.assertEqual(
            payload,
            {
                "rule_id": "no_secrets_in_arg",
                "severity": ERROR,
                "passed": False,
                "remediation": RULES["no_secrets_in_arg"][1],
            },
        )
        self.assertEqual(json.loads(json.dumps(payload)), payload)


if __name__ == "__main__":
    unittest.main()
