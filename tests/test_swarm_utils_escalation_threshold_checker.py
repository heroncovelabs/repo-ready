import unittest

from repo_ready.swarm_utils_escalation_threshold_checker import (
    ACCEPT,
    REJECT,
    REVISE,
    SIGNATURE,
    Escalation,
    Verdict,
    check_escalations,
    parse_verdict,
)


def _records(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"unit": unit, "verdict": kind} for unit, kind in pairs]


class TestParseVerdict(unittest.TestCase):
    def test_normalizes_unit_and_verdict(self) -> None:
        self.assertEqual(
            parse_verdict({"unit": "  docs ", "verdict": " Revise "}),
            Verdict("docs", REVISE),
        )

    def test_rejects_invalid_records(self) -> None:
        bad = [
            {"verdict": REVISE},
            {"unit": "", "verdict": REVISE},
            {"unit": "   ", "verdict": REVISE},
            {"unit": 3, "verdict": REVISE},
            {"unit": "docs"},
            {"unit": "docs", "verdict": ""},
            {"unit": "docs", "verdict": None},
            {"unit": "docs", "verdict": "maybe"},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_verdict(record)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(ValueError):
            parse_verdict(["docs", REVISE])  # type: ignore[arg-type]


class TestCheckEscalations(unittest.TestCase):
    def test_empty_stream_has_no_escalations(self) -> None:
        self.assertEqual(check_escalations([]), ())

    def test_single_revise_does_not_escalate(self) -> None:
        self.assertEqual(check_escalations(_records(("docs", REVISE))), ())

    def test_two_consecutive_revises_escalate(self) -> None:
        result = check_escalations(_records(("docs", REVISE), ("docs", REVISE)))
        self.assertEqual(result, (Escalation("docs", 2, 1),))

    def test_accept_between_revises_resets_streak(self) -> None:
        records = _records(("docs", REVISE), ("docs", ACCEPT), ("docs", REVISE))
        self.assertEqual(check_escalations(records), ())

    def test_reject_between_revises_resets_streak(self) -> None:
        records = _records(("docs", REVISE), ("docs", REJECT), ("docs", REVISE))
        self.assertEqual(check_escalations(records), ())

    def test_other_units_do_not_break_streak(self) -> None:
        records = _records(("docs", REVISE), ("ci", ACCEPT), ("docs", REVISE))
        self.assertEqual(check_escalations(records), (Escalation("docs", 2, 2),))

    def test_revises_on_different_units_do_not_combine(self) -> None:
        records = _records(("docs", REVISE), ("ci", REVISE))
        self.assertEqual(check_escalations(records), ())

    def test_escalates_once_per_streak(self) -> None:
        records = _records(*[("docs", REVISE)] * 5)
        self.assertEqual(check_escalations(records), (Escalation("docs", 2, 1),))

    def test_escalates_again_after_reset(self) -> None:
        records = _records(
            ("docs", REVISE),
            ("docs", REVISE),
            ("docs", ACCEPT),
            ("docs", REVISE),
            ("docs", REVISE),
        )
        self.assertEqual(
            check_escalations(records),
            (Escalation("docs", 2, 1), Escalation("docs", 2, 4)),
        )

    def test_multiple_units_escalate_in_stream_order(self) -> None:
        records = _records(
            ("ci", REVISE),
            ("docs", REVISE),
            ("docs", REVISE),
            ("ci", REVISE),
        )
        self.assertEqual(
            check_escalations(records),
            (Escalation("docs", 2, 2), Escalation("ci", 2, 3)),
        )

    def test_accepts_verdict_instances(self) -> None:
        verdicts = [Verdict("docs", REVISE), Verdict("docs", REVISE)]
        self.assertEqual(check_escalations(verdicts), (Escalation("docs", 2, 1),))

    def test_custom_threshold(self) -> None:
        records = _records(*[("docs", REVISE)] * 3)
        self.assertEqual(check_escalations(records[:2], threshold=3), ())
        self.assertEqual(
            check_escalations(records, threshold=3), (Escalation("docs", 3, 2),)
        )
        self.assertEqual(
            check_escalations(records[:1], threshold=1), (Escalation("docs", 1, 0),)
        )

    def test_invalid_threshold(self) -> None:
        for threshold in (0, -1, True, 2.0, "2", None):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                check_escalations([], threshold=threshold)  # type: ignore[arg-type]

    def test_invalid_record_in_stream_raises(self) -> None:
        records = _records(("docs", REVISE)) + [{"unit": "docs", "verdict": "later"}]
        with self.assertRaises(ValueError):
            check_escalations(records)

    def test_deterministic(self) -> None:
        records = _records(("docs", REVISE), ("ci", REVISE), ("docs", REVISE))
        self.assertEqual(check_escalations(records), check_escalations(records))


class TestEscalationOutput(unittest.TestCase):
    def test_notice_text(self) -> None:
        notice = Escalation("docs", 2, 1).notice()
        self.assertIn("'docs'", notice)
        self.assertIn("2 consecutive revise verdicts", notice)
        self.assertIn("Graded review", notice)
        self.assertIn("scope will be cut", notice)
        self.assertTrue(notice.endswith(SIGNATURE))
        self.assertEqual(SIGNATURE, "The Ormas team")

    def test_to_dict(self) -> None:
        self.assertEqual(
            Escalation("docs", 2, 1).to_dict(),
            {"unit": "docs", "revisions": 2, "position": 1},
        )


if __name__ == "__main__":
    unittest.main()
