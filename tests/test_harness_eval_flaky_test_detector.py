import unittest

from repo_ready.harness_eval_flaky_test_detector import (
    FLAKY,
    INSUFFICIENT_DATA,
    SIGNATURE,
    STABLE_FAIL,
    STABLE_PASS,
    detect_flaky_tests,
    render_markdown,
)

RUNS = [
    {"t::stable": "pass", "t::broken": "fail", "t::flaky": "pass", "t::flip": "pass"},
    {"t::stable": "pass", "t::broken": "error", "t::flaky": "fail", "t::flip": "fail"},
    {"t::stable": "pass", "t::broken": "fail", "t::flaky": "pass", "t::flip": "pass"},
    {"t::stable": "pass", "t::broken": "fail", "t::flaky": "pass", "t::flip": "fail"},
]


class TestDetectFlakyTests(unittest.TestCase):
    def test_classifies_each_test(self) -> None:
        report = detect_flaky_tests(RUNS)
        statuses = {v.test_id: v.status for v in report.verdicts}
        self.assertEqual(
            statuses,
            {
                "t::stable": STABLE_PASS,
                "t::broken": STABLE_FAIL,
                "t::flaky": FLAKY,
                "t::flip": FLAKY,
            },
        )
        self.assertEqual(report.run_count, 4)
        self.assertTrue(report.has_flaky)

    def test_order_is_status_then_flips_then_id(self) -> None:
        report = detect_flaky_tests(RUNS)
        self.assertEqual(
            [v.test_id for v in report.verdicts],
            ["t::flip", "t::flaky", "t::broken", "t::stable"],
        )
        self.assertEqual(report.flaky_test_ids, ("t::flip", "t::flaky"))

    def test_counts_flips_and_failure_rate(self) -> None:
        verdict = detect_flaky_tests(RUNS).by_status(FLAKY)[0]
        self.assertEqual(verdict.test_id, "t::flip")
        self.assertEqual(verdict.outcomes, ("pass", "fail", "pass", "fail"))
        self.assertEqual((verdict.passes, verdict.failures, verdict.skips), (2, 2, 0))
        self.assertEqual(verdict.flips, 3)
        self.assertEqual(verdict.failure_rate, 0.5)

    def test_error_counts_as_failure(self) -> None:
        report = detect_flaky_tests([{"t": "pass"}, {"t": "error"}])
        self.assertEqual(report.flaky_test_ids, ("t",))

    def test_skips_and_missing_runs_are_not_observed(self) -> None:
        runs = [{"t": "pass", "u": "skip"}, {"t": "skip"}, {"t": "pass", "u": "pass"}, {}]
        report = detect_flaky_tests(runs)
        t, u = (next(v for v in report.verdicts if v.test_id == i) for i in ("t", "u"))
        self.assertEqual((t.status, t.observed, t.skips, t.flips), (STABLE_PASS, 2, 1, 0))
        self.assertEqual((u.status, u.observed), (INSUFFICIENT_DATA, 1))
        self.assertFalse(report.has_flaky)

    def test_skip_between_pass_and_fail_still_flips(self) -> None:
        verdict = detect_flaky_tests([{"t": "pass"}, {"t": "skip"}, {"t": "fail"}]).verdicts[0]
        self.assertEqual((verdict.status, verdict.flips), (FLAKY, 1))

    def test_min_runs_controls_stable_verdicts_only(self) -> None:
        runs = [{"a": "pass", "b": "pass"}, {"a": "pass", "b": "fail"}]
        report = detect_flaky_tests(runs, min_runs=5)
        statuses = {v.test_id: v.status for v in report.verdicts}
        self.assertEqual(statuses, {"a": INSUFFICIENT_DATA, "b": FLAKY})
        single = detect_flaky_tests([{"a": "fail"}], min_runs=1)
        self.assertEqual(single.verdicts[0].status, STABLE_FAIL)

    def test_outcomes_are_normalised(self) -> None:
        report = detect_flaky_tests([{"t": " PASS "}, {"t": "Fail"}])
        self.assertEqual(report.verdicts[0].outcomes, ("pass", "fail"))
        self.assertEqual(report.verdicts[0].status, FLAKY)

    def test_never_observed_test_has_zero_failure_rate(self) -> None:
        verdict = detect_flaky_tests([{"t": "skip"}, {"t": "skip"}]).verdicts[0]
        self.assertEqual(verdict.status, INSUFFICIENT_DATA)
        self.assertEqual(verdict.failure_rate, 0.0)

    def test_is_deterministic(self) -> None:
        reversed_keys = [dict(reversed(list(run.items()))) for run in RUNS]
        self.assertEqual(detect_flaky_tests(RUNS), detect_flaky_tests(reversed_keys))

    def test_by_status_rejects_unknown_status(self) -> None:
        with self.assertRaises(ValueError):
            detect_flaky_tests(RUNS).by_status("bogus")


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_sequence_runs(self) -> None:
        for bad in ("pass", b"pass", {"t": "pass"}, None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                detect_flaky_tests(bad)  # type: ignore[arg-type]

    def test_rejects_empty_runs(self) -> None:
        with self.assertRaises(ValueError):
            detect_flaky_tests([])
        with self.assertRaises(ValueError):
            detect_flaky_tests([{}, {}])

    def test_rejects_non_mapping_run(self) -> None:
        with self.assertRaises(TypeError):
            detect_flaky_tests([{"t": "pass"}, ["t", "pass"]])  # type: ignore[list-item]

    def test_rejects_bad_test_ids(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                detect_flaky_tests([{bad: "pass"}])
        with self.assertRaises(TypeError):
            detect_flaky_tests([{7: "pass"}])  # type: ignore[dict-item]

    def test_rejects_bad_outcomes(self) -> None:
        with self.assertRaises(ValueError):
            detect_flaky_tests([{"t": "flaky"}])
        with self.assertRaises(TypeError):
            detect_flaky_tests([{"t": True}])  # type: ignore[dict-item]

    def test_rejects_bad_min_runs(self) -> None:
        with self.assertRaises(ValueError):
            detect_flaky_tests(RUNS, min_runs=0)
        for bad in (True, 2.0, "2"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                detect_flaky_tests(RUNS, min_runs=bad)  # type: ignore[arg-type]


class TestRenderMarkdown(unittest.TestCase):
    def test_renders_flaky_table_and_signature(self) -> None:
        text = render_markdown(detect_flaky_tests(RUNS), repo_kind="private repo")
        self.assertIn("Graded analysis of 4 runs in this private repo", text)
        self.assertIn("| flaky | 2 |", text)
        self.assertIn("| `t::flip` | 50% | 3 | pass fail pass fail |", text)
        self.assertIn("| `t::flaky` | 25% | 2 | pass fail pass pass |", text)
        self.assertTrue(text.endswith(f"-- {SIGNATURE}\n"))
        self.assertEqual(SIGNATURE, "The Ormas team")

    def test_renders_no_flaky_message(self) -> None:
        text = render_markdown(detect_flaky_tests([{"t": "pass"}, {"t": "pass"}]))
        self.assertIn("in this public repo", text)
        self.assertIn("No flaky tests detected.", text)

    def test_rejects_unknown_repo_kind(self) -> None:
        with self.assertRaises(ValueError):
            render_markdown(detect_flaky_tests(RUNS), repo_kind="internal")


if __name__ == "__main__":
    unittest.main()
