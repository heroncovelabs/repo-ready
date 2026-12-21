import itertools
import json
import unittest

from repo_ready.swarm_utils_acceptance_gate_aggregator import (
    ACCEPT,
    REJECT,
    SIGNATURE,
    AcceptanceGateError,
    CheckResult,
    CriterionVerdict,
    GateDecision,
    aggregate_acceptance,
)

PASSING_CHECKS = (
    CheckResult("acceptance", True, "pytest -q tests/test_smoke.py"),
    CheckResult("regression", True),
)
PASSING_VERDICTS = (
    CriterionVerdict("C1", "pass"),
    CriterionVerdict("C2", "pass"),
    CriterionVerdict("scope", "pass"),
)


class TestCheckResult(unittest.TestCase):
    def test_rejects_invalid_check_id(self) -> None:
        for check_id in ("", "  ", None, 7):
            with self.subTest(check_id=check_id), self.assertRaises(AcceptanceGateError):
                CheckResult(check_id, True)

    def test_rejects_non_bool_passed(self) -> None:
        for passed in (1, 0, "true", None):
            with self.subTest(passed=passed), self.assertRaises(AcceptanceGateError):
                CheckResult("acceptance", passed)

    def test_rejects_non_string_detail(self) -> None:
        with self.assertRaises(AcceptanceGateError):
            CheckResult("acceptance", True, detail=None)


class TestCriterionVerdict(unittest.TestCase):
    def test_passed_reflects_verdict(self) -> None:
        self.assertTrue(CriterionVerdict("C1", "pass").passed)
        self.assertFalse(CriterionVerdict("C1", "fail").passed)

    def test_rejects_unknown_verdict(self) -> None:
        for verdict in ("PASS", "skip", "", None, True):
            with self.subTest(verdict=verdict), self.assertRaises(AcceptanceGateError):
                CriterionVerdict("C1", verdict)

    def test_rejects_invalid_fields(self) -> None:
        with self.assertRaises(AcceptanceGateError):
            CriterionVerdict("", "pass")
        with self.assertRaises(AcceptanceGateError):
            CriterionVerdict("C1", "pass", must="yes")
        with self.assertRaises(AcceptanceGateError):
            CriterionVerdict("C1", "pass", note=3)


class TestAggregateAcceptance(unittest.TestCase):
    def test_accepts_when_all_evidence_passes(self) -> None:
        decision = aggregate_acceptance(
            PASSING_CHECKS, PASSING_VERDICTS, expected_criteria=["C1", "C2", "scope"]
        )
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.decision, ACCEPT)
        self.assertEqual(decision.reasons, ())
        self.assertEqual(decision.check_count, 2)
        self.assertEqual(decision.criterion_count, 3)

    def test_failed_check_rejects(self) -> None:
        checks = PASSING_CHECKS + (CheckResult("lint", False, "exit 1"),)
        decision = aggregate_acceptance(checks, PASSING_VERDICTS)
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.decision, REJECT)
        self.assertEqual(decision.failed_checks, ("lint",))
        self.assertEqual(decision.reasons, ("check failed: lint",))

    def test_failed_must_criterion_rejects(self) -> None:
        verdicts = PASSING_VERDICTS + (CriterionVerdict("C3", "fail"),)
        decision = aggregate_acceptance(PASSING_CHECKS, verdicts)
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.failed_criteria, ("C3",))
        self.assertEqual(decision.reasons, ("must criterion failed: C3",))

    def test_failed_non_must_criterion_is_advisory(self) -> None:
        verdicts = PASSING_VERDICTS + (CriterionVerdict("style", "fail", must=False),)
        decision = aggregate_acceptance(PASSING_CHECKS, verdicts)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.advisory_failures, ("style",))
        self.assertEqual(decision.failed_criteria, ())

    def test_missing_expected_criterion_rejects(self) -> None:
        decision = aggregate_acceptance(
            PASSING_CHECKS, PASSING_VERDICTS, expected_criteria=("C1", "C3", "C2")
        )
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.missing_criteria, ("C3",))
        self.assertEqual(decision.reasons, ("criterion has no verdict: C3",))

    def test_no_checks_fails_closed(self) -> None:
        decision = aggregate_acceptance([], PASSING_VERDICTS)
        self.assertFalse(decision.accepted)
        self.assertEqual(
            decision.reasons, ("no deterministic check results were provided",)
        )

    def test_checks_without_verdicts_accept(self) -> None:
        decision = aggregate_acceptance(PASSING_CHECKS, [])
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.criterion_count, 0)

    def test_reasons_are_grouped_and_sorted(self) -> None:
        checks = [CheckResult("z", False), CheckResult("a", False)]
        verdicts = [CriterionVerdict("C9", "fail"), CriterionVerdict("C2", "fail")]
        decision = aggregate_acceptance(checks, verdicts, expected_criteria=["C5", "C4"])
        self.assertEqual(
            decision.reasons,
            (
                "check failed: a",
                "check failed: z",
                "must criterion failed: C2",
                "must criterion failed: C9",
                "criterion has no verdict: C4",
                "criterion has no verdict: C5",
            ),
        )

    def test_result_is_independent_of_input_order(self) -> None:
        checks = [CheckResult("b", False), CheckResult("a", True), CheckResult("c", False)]
        verdicts = [
            CriterionVerdict("C2", "fail"),
            CriterionVerdict("C1", "pass"),
            CriterionVerdict("C3", "fail", must=False),
        ]
        expected = aggregate_acceptance(checks, verdicts)
        for check_order in itertools.permutations(checks):
            for verdict_order in itertools.permutations(verdicts):
                with self.subTest(checks=check_order, verdicts=verdict_order):
                    self.assertEqual(
                        aggregate_acceptance(iter(check_order), iter(verdict_order)),
                        expected,
                    )

    def test_accepts_generators(self) -> None:
        decision = aggregate_acceptance(
            (check for check in PASSING_CHECKS),
            (verdict for verdict in PASSING_VERDICTS),
            expected_criteria=(cid for cid in ("C1", "C2")),
        )
        self.assertTrue(decision.accepted)

    def test_repo_visibility(self) -> None:
        self.assertEqual(
            aggregate_acceptance(PASSING_CHECKS, []).repo_visibility, "private repo"
        )
        decision = aggregate_acceptance(PASSING_CHECKS, [], repo_visibility="public repo")
        self.assertEqual(decision.repo_visibility, "public repo")
        for visibility in ("public", "internal", "", None):
            with self.subTest(visibility=visibility), self.assertRaises(AcceptanceGateError):
                aggregate_acceptance(PASSING_CHECKS, [], repo_visibility=visibility)

    def test_rejects_duplicate_ids(self) -> None:
        with self.assertRaisesRegex(AcceptanceGateError, "duplicate check id"):
            aggregate_acceptance([CheckResult("a", True), CheckResult("a", False)], [])
        with self.assertRaisesRegex(AcceptanceGateError, "duplicate criterion id"):
            aggregate_acceptance(
                PASSING_CHECKS,
                [CriterionVerdict("C1", "pass"), CriterionVerdict("C1", "pass")],
            )

    def test_rejects_wrong_item_types(self) -> None:
        with self.assertRaises(AcceptanceGateError):
            aggregate_acceptance([{"check_id": "a", "passed": True}], [])
        with self.assertRaises(AcceptanceGateError):
            aggregate_acceptance(PASSING_CHECKS, [CheckResult("C1", True)])
        with self.assertRaises(AcceptanceGateError):
            aggregate_acceptance(PASSING_VERDICTS, [])

    def test_rejects_string_collections(self) -> None:
        with self.assertRaises(AcceptanceGateError):
            aggregate_acceptance("acceptance", [])
        with self.assertRaises(AcceptanceGateError):
            aggregate_acceptance(PASSING_CHECKS, "C1")
        with self.assertRaises(AcceptanceGateError):
            aggregate_acceptance(PASSING_CHECKS, [], expected_criteria="C1")

    def test_rejects_invalid_expected_ids(self) -> None:
        for criterion_id in ("", " ", None, 1):
            with self.subTest(criterion_id=criterion_id), self.assertRaises(
                AcceptanceGateError
            ):
                aggregate_acceptance(PASSING_CHECKS, [], expected_criteria=[criterion_id])

    def test_rejects_non_iterable_evidence(self) -> None:
        with self.assertRaises(AcceptanceGateError):
            aggregate_acceptance(None, [])
        with self.assertRaises(AcceptanceGateError):
            aggregate_acceptance(PASSING_CHECKS, 5)


class TestGateDecisionOutput(unittest.TestCase):
    def rejected(self) -> GateDecision:
        return aggregate_acceptance(
            [CheckResult("acceptance", False)],
            [CriterionVerdict("C1", "fail"), CriterionVerdict("style", "fail", must=False)],
            expected_criteria=["C1", "C2"],
            repo_visibility="public repo",
        )

    def test_to_dict_is_stable_json(self) -> None:
        payload = self.rejected().to_dict()
        self.assertEqual(
            payload,
            {
                "accepted": False,
                "advisory_failures": ["style"],
                "check_count": 1,
                "criterion_count": 2,
                "decision": "reject",
                "failed_checks": ["acceptance"],
                "failed_criteria": ["C1"],
                "missing_criteria": ["C2"],
                "reasons": [
                    "check failed: acceptance",
                    "must criterion failed: C1",
                    "criterion has no verdict: C2",
                ],
                "repo_visibility": "public repo",
            },
        )
        self.assertEqual(
            json.dumps(payload, sort_keys=True),
            json.dumps(self.rejected().to_dict(), sort_keys=True),
        )

    def test_render_markdown_reject(self) -> None:
        self.assertEqual(
            self.rejected().render_markdown(),
            "\n".join(
                [
                    "## Graded acceptance gate: REJECT",
                    "",
                    "- Scope: public repo",
                    "- Deterministic checks: 1",
                    "- Criterion verdicts: 2",
                    "",
                    "### Reasons",
                    "",
                    "- check failed: acceptance",
                    "- must criterion failed: C1",
                    "- criterion has no verdict: C2",
                    "",
                    "### Advisory",
                    "",
                    "- non-must criterion failed: style",
                    "",
                    "-- The Ormas team",
                    "",
                ]
            ),
        )

    def test_render_markdown_accept_is_signed(self) -> None:
        text = aggregate_acceptance(PASSING_CHECKS, PASSING_VERDICTS).render_markdown()
        self.assertTrue(text.startswith("## Graded acceptance gate: ACCEPT\n"))
        self.assertIn("- Scope: private repo", text)
        self.assertNotIn("### Reasons", text)
        self.assertTrue(text.endswith(f"-- {SIGNATURE}\n"))


if __name__ == "__main__":
    unittest.main()
