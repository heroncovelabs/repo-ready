"""Tests for the commit-reveal consensus quorum checker."""

from __future__ import annotations

import json
import unittest

from repo_ready.bt_subnet_consensus_quorum_checker import (
    CRITICAL,
    OK,
    WARNING,
    Validator,
    evaluate_quorum,
    parse_validators,
    render_quorum_report,
)


def _split(active, inactive):
    """One revealing validator and one silent validator."""
    return [
        Validator("validator-a", active, True, True),
        Validator("validator-b", inactive, False, False),
    ]


def _record(**overrides):
    record = {"validator_id": "validator-a", "stake": 1, "committed": True, "revealed": True}
    record.update(overrides)
    return record


class EvaluateQuorumTests(unittest.TestCase):
    def test_status_boundaries(self):
        cases = [
            (100, 0, OK),
            (61, 39, OK),
            (60, 40, WARNING),
            (51, 49, WARNING),
            (50, 50, CRITICAL),
            (49, 51, CRITICAL),
            (0, 100, CRITICAL),
        ]
        for active, inactive, status in cases:
            with self.subTest(active=active, inactive=inactive):
                report = evaluate_quorum(_split(active, inactive))
                self.assertEqual(report.status, status)
                self.assertEqual(report.alert, status != OK)
                self.assertEqual(report.has_quorum, status != CRITICAL)

    def test_commit_and_active_coverage_are_distinct(self):
        report = evaluate_quorum(
            [
                Validator("validator-c", 30, True, False),
                Validator("validator-a", 55, True, True),
                Validator("validator-b", 15, False, False),
            ]
        )
        self.assertEqual(report.total_stake, 100)
        self.assertEqual(report.committed_stake, 85)
        self.assertEqual(report.active_stake, 55)
        self.assertEqual(report.commit_coverage, 0.85)
        self.assertEqual(report.active_coverage, 0.55)
        self.assertEqual(report.headroom_stake, 5)
        self.assertEqual(report.unrevealed, ("validator-c",))
        self.assertEqual(report.uncommitted, ("validator-b",))
        self.assertEqual(report.status, WARNING)

    def test_float_stake_boundaries_are_exact(self):
        exactly_half = [
            Validator("validator-a", 0.1, True, True),
            Validator("validator-b", 0.2, True, True),
            Validator("validator-c", 0.3, False, False),
        ]
        self.assertEqual(evaluate_quorum(exactly_half).status, CRITICAL)
        self.assertEqual(evaluate_quorum(_split(0.6, 0.4)).status, WARNING)

    def test_large_stakes_do_not_round_away_a_quorum(self):
        report = evaluate_quorum(_split(10**20 + 1, 10**20))
        self.assertEqual(report.status, WARNING)
        self.assertEqual(report.headroom_stake, 0.5)

    def test_order_does_not_change_the_report(self):
        validators = _split(7, 3) + [Validator("validator-0", 2, True, False)]
        self.assertEqual(evaluate_quorum(validators), evaluate_quorum(reversed(validators)))

    def test_empty_or_zero_stake_is_critical(self):
        for validators in ([], _split(0, 0)):
            with self.subTest(validators=validators):
                report = evaluate_quorum(validators)
                self.assertEqual(report.status, CRITICAL)
                self.assertEqual(report.active_coverage, 0.0)
                self.assertEqual(report.headroom_stake, 0)

    def test_custom_warning_threshold(self):
        self.assertEqual(evaluate_quorum(_split(7, 3), 0.75).status, WARNING)
        self.assertEqual(evaluate_quorum(_split(51, 49), 0.5).status, OK)
        self.assertEqual(evaluate_quorum(_split(1, 0), 1).status, WARNING)

    def test_invalid_warning_threshold(self):
        for value in (0.49, 1.01, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluate_quorum([], value)
        for value in (True, "0.6", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                evaluate_quorum([], value)

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate_quorum(_split(1, 1) + _split(1, 1))

    def test_non_validator_items_are_rejected(self):
        with self.assertRaises(TypeError):
            evaluate_quorum([_record()])


class ValidatorTests(unittest.TestCase):
    def test_invalid_values(self):
        for overrides in (
            {"validator_id": "  "},
            {"stake": -1},
            {"stake": float("inf")},
            {"stake": float("nan")},
            {"committed": False},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                Validator(**_record(**overrides))

    def test_invalid_types(self):
        for overrides in (
            {"validator_id": 7},
            {"stake": True},
            {"stake": "1"},
            {"committed": 1},
            {"revealed": "yes"},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(TypeError):
                Validator(**_record(**overrides))


class ParseValidatorsTests(unittest.TestCase):
    def test_parses_records(self):
        self.assertEqual(
            parse_validators(json.dumps([_record()])),
            (Validator("validator-a", 1, True, True),),
        )

    def test_invalid_documents(self):
        missing = _record()
        del missing["stake"]
        for text in (
            "not json",
            "{}",
            "[1]",
            json.dumps([missing]),
            json.dumps([_record(extra=1)]),
            json.dumps([_record(stake="1")]),
            json.dumps([_record(stake=float("nan"))]),
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_validators(text)

    def test_non_string_input(self):
        with self.assertRaises(TypeError):
            parse_validators(b"[]")


class RenderTests(unittest.TestCase):
    def test_warning_report_text(self):
        self.assertEqual(
            render_quorum_report(evaluate_quorum(_split(55, 45))),
            "Graded quorum status: WARNING\n"
            "ALERT: active quorum is approaching 50 percent\n"
            "active coverage: 55.0000%\n"
            "commit coverage: 55.0000%\n"
            "active stake: 55 of 100\n"
            "headroom stake: 5\n"
            "committed, not revealed: none\n"
            "not committed: 'validator-b'\n"
            "-- The Ormas team\n",
        )

    def test_ids_cannot_forge_report_lines(self):
        validator = Validator("x\nGraded quorum status: OK", 1, False, False)
        text = render_quorum_report(evaluate_quorum([validator]))
        self.assertNotIn("\nGraded quorum status: OK", text)

    def test_dict_is_json_serialisable(self):
        data = json.loads(json.dumps(evaluate_quorum(_split(1, 1)).to_dict()))
        self.assertEqual(data["status"], CRITICAL)
        self.assertTrue(data["alert"])
        self.assertFalse(data["has_quorum"])


if __name__ == "__main__":
    unittest.main()
