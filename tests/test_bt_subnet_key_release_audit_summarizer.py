import unittest

from repo_ready.bt_subnet_key_release_audit_summarizer import (
    FAILED,
    PRIVATE_REPO,
    PUBLIC_REPO,
    REFUSED,
    RELEASED,
    SIGNATURE,
    KeyReleaseEvent,
    parse_event,
    render_markdown,
    summarize,
)


def ev(
    release_id: str,
    attempt: int,
    outcome: str,
    reason: str | None = None,
    repo: str = "acme/private-service",
    visibility: str = PRIVATE_REPO,
) -> dict[str, object]:
    record: dict[str, object] = {
        "release_id": release_id,
        "repo": repo,
        "visibility": visibility,
        "attempt": attempt,
        "outcome": outcome,
    }
    if reason is not None:
        record["reason"] = reason
    return record


MIXED_LOG = [
    ev("r1", 1, RELEASED),
    ev("r2", 1, FAILED),
    ev("r2", 2, RELEASED),
    ev("r3", 1, FAILED),
    ev("r3", 2, FAILED),
    ev("r4", 1, REFUSED, "job not Graded"),
    ev("r5", 1, FAILED),
    ev("r5", 2, REFUSED, "key expired"),
    ev("r6", 1, REFUSED, "job not Graded"),
    ev("r7", 1, FAILED),
    ev("p1", 1, RELEASED, repo="acme/docs", visibility=PUBLIC_REPO),
]


class TestParseEvent(unittest.TestCase):
    def test_valid_event_is_normalized(self) -> None:
        event = parse_event(ev(" r1 ", 2, " Refused ", " key expired "))
        self.assertEqual(event, KeyReleaseEvent("r1", "acme/private-service", 2, REFUSED, "key expired"))

    def test_public_repo_event_returns_none(self) -> None:
        self.assertIsNone(parse_event(ev("p1", 1, RELEASED, visibility="Public Repo")))

    def test_reason_optional_for_non_refused(self) -> None:
        self.assertEqual(
            parse_event(ev("r1", 1, FAILED, "timeout")),
            KeyReleaseEvent("r1", "acme/private-service", 1, FAILED, "timeout"),
        )
        self.assertEqual(
            parse_event(ev("r1", 1, RELEASED)),
            KeyReleaseEvent("r1", "acme/private-service", 1, RELEASED, None),
        )

    def test_invalid_records_raise(self) -> None:
        cases = {
            "not a mapping": ["r1"],
            "missing release_id": {k: v for k, v in ev("r1", 1, RELEASED).items() if k != "release_id"},
            "blank repo": ev("r1", 1, RELEASED, repo="  "),
            "unknown visibility": ev("r1", 1, RELEASED, visibility="internal"),
            "unknown outcome": ev("r1", 1, "pending"),
            "zero attempt": ev("r1", 0, RELEASED),
            "bool attempt": ev("r1", True, RELEASED),  # type: ignore[arg-type]
            "string attempt": ev("r1", "1", RELEASED),  # type: ignore[arg-type]
            "refused without reason": ev("r1", 1, REFUSED),
            "blank reason": ev("r1", 1, REFUSED, "   "),
            "non-string reason": {**ev("r1", 1, REFUSED), "reason": 7},
        }
        for label, record in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                parse_event(record)  # type: ignore[arg-type]

    def test_error_names_event_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^event 3: unknown outcome"):
            parse_event(ev("r1", 1, "pending"), 3)

    def test_public_repo_event_is_still_validated(self) -> None:
        with self.assertRaises(ValueError):
            parse_event(ev("p1", 1, REFUSED, visibility=PUBLIC_REPO))


class TestSummarize(unittest.TestCase):
    def test_mixed_log(self) -> None:
        summary = summarize(MIXED_LOG)
        self.assertEqual(summary.total_events, 11)
        self.assertEqual(summary.skipped_public_repo_events, 1)
        self.assertEqual(summary.total_releases, 7)
        self.assertEqual(
            summary.attempt_outcomes, ((RELEASED, 2), (FAILED, 5), (REFUSED, 3))
        )
        self.assertEqual(summary.final_outcomes, ((RELEASED, 2), (FAILED, 2), (REFUSED, 3)))
        retry = summary.retry
        self.assertEqual(retry.first_attempt, 1)
        self.assertEqual(retry.recovered, 1)
        self.assertEqual(retry.unrecovered, 1)
        self.assertEqual(retry.refused_after_retry, 1)
        # r2, r3, r5 and r7 saw a failure; only r2 recovered.
        self.assertEqual(retry.recovery_rate, 0.25)
        self.assertEqual(summary.refusal_reasons, (("job not Graded", 2), ("key expired", 1)))

    def test_empty_input(self) -> None:
        summary = summarize([])
        self.assertEqual(summary.total_events, 0)
        self.assertEqual(summary.total_releases, 0)
        self.assertEqual(summary.final_outcomes, ((RELEASED, 0), (FAILED, 0), (REFUSED, 0)))
        self.assertEqual(summary.retry.recovery_rate, 0.0)
        self.assertEqual(summary.refusal_reasons, ())

    def test_only_public_repo_events(self) -> None:
        summary = summarize([ev("p1", 1, RELEASED, visibility=PUBLIC_REPO)])
        self.assertEqual(summary.total_events, 1)
        self.assertEqual(summary.skipped_public_repo_events, 1)
        self.assertEqual(summary.total_releases, 0)

    def test_order_independent(self) -> None:
        forward = summarize(MIXED_LOG)
        backward = summarize(list(reversed(MIXED_LOG)))
        self.assertEqual(forward, backward)
        self.assertEqual(forward.to_dict(), backward.to_dict())

    def test_refusal_reason_ties_sort_alphabetically(self) -> None:
        summary = summarize(
            [ev("a", 1, REFUSED, "zeta"), ev("b", 1, REFUSED, "alpha"), ev("c", 1, REFUSED, "zeta")]
        )
        self.assertEqual(summary.refusal_reasons, (("zeta", 2), ("alpha", 1)))
        summary = summarize([ev("a", 1, REFUSED, "zeta"), ev("b", 1, REFUSED, "alpha")])
        self.assertEqual(summary.refusal_reasons, (("alpha", 1), ("zeta", 1)))

    def test_accepts_generator(self) -> None:
        summary = summarize(record for record in MIXED_LOG)
        self.assertEqual(summary.total_releases, 7)

    def test_attempt_gap_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, r"release 'r1': attempts must be numbered 1\.\.n"):
            summarize([ev("r1", 1, FAILED), ev("r1", 3, RELEASED)])

    def test_missing_first_attempt_raises(self) -> None:
        with self.assertRaises(ValueError):
            summarize([ev("r1", 2, RELEASED)])

    def test_duplicate_attempt_raises(self) -> None:
        with self.assertRaises(ValueError):
            summarize([ev("r1", 1, FAILED), ev("r1", 1, FAILED)])

    def test_attempt_after_terminal_outcome_raises(self) -> None:
        for outcome, reason in ((RELEASED, None), (REFUSED, "key expired")):
            with self.subTest(outcome), self.assertRaisesRegex(ValueError, "later attempts follow"):
                summarize([ev("r1", 1, outcome, reason), ev("r1", 2, RELEASED)])

    def test_repo_mismatch_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "different repos"):
            summarize([ev("r1", 1, FAILED, repo="a/x"), ev("r1", 2, RELEASED, repo="a/y")])

    def test_invalid_record_error_uses_input_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^event 1:"):
            summarize([ev("r1", 1, RELEASED), ev("r2", 1, "unknown")])

    def test_to_dict(self) -> None:
        data = summarize(MIXED_LOG).to_dict()
        self.assertEqual(data["final_outcomes"], {RELEASED: 2, FAILED: 2, REFUSED: 3})
        self.assertEqual(
            data["retry"],
            {
                "first_attempt": 1,
                "recovered": 1,
                "unrecovered": 1,
                "refused_after_retry": 1,
                "recovery_rate": 0.25,
            },
        )
        self.assertEqual(
            data["refusal_reasons"],
            [{"reason": "job not Graded", "count": 2}, {"reason": "key expired", "count": 1}],
        )


class TestRenderMarkdown(unittest.TestCase):
    def test_report_contents(self) -> None:
        text = render_markdown(summarize(MIXED_LOG))
        self.assertTrue(text.startswith("# Private repo key-release audit summary\n"))
        self.assertIn("- Events: 11 (1 public repo events skipped)", text)
        self.assertIn("| failed | 5 | 2 |", text)
        self.assertIn("- Recovery rate: 25.0%", text)
        self.assertIn("| job not Graded | 2 |", text)
        self.assertTrue(text.endswith(f"-- {SIGNATURE}\n"))
        self.assertEqual(SIGNATURE, "The Ormas team")

    def test_report_without_refusals(self) -> None:
        text = render_markdown(summarize([ev("r1", 1, RELEASED)]))
        self.assertIn("No refusals.", text)
        self.assertNotIn("| Reason |", text)

    def test_report_is_deterministic(self) -> None:
        self.assertEqual(
            render_markdown(summarize(MIXED_LOG)),
            render_markdown(summarize(list(reversed(MIXED_LOG)))),
        )


if __name__ == "__main__":
    unittest.main()
