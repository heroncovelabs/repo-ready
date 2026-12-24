import unittest

from repo_ready.cockpit_guardrails_report import build_guardrails_summary


class TestGuardrailsSummary(unittest.TestCase):
    def test_passing(self) -> None:
        r = build_guardrails_summary({"ok": True}, ["a"])
        self.assertTrue(r["passed"])
        self.assertEqual(r["issue_count"], 0)
        self.assertEqual(r["recent_events"], ["a"])
        self.assertIn("scope: ok", r["badges"])

    def test_failing_with_issues(self) -> None:
        r = build_guardrails_summary({"ok": False, "issues": ["x", "y"]}, [])
        self.assertFalse(r["passed"])
        self.assertEqual(r["issue_count"], 2)
        self.assertIn("scope: failing", r["badges"])

    def test_failing_without_issues_counts_one(self) -> None:
        self.assertEqual(build_guardrails_summary({"ok": False}, [])["issue_count"], 1)

    def test_truthy_non_true_fails(self) -> None:
        self.assertFalse(build_guardrails_summary({"ok": 1}, [])["passed"])
        self.assertFalse(build_guardrails_summary({}, [])["passed"])

    def test_empty_feed(self) -> None:
        self.assertEqual(build_guardrails_summary({"ok": True}, [])["recent_events"], [])

    def test_truncation_keeps_last_five(self) -> None:
        lines = [str(i) for i in range(8)]
        r = build_guardrails_summary({"ok": True}, lines)
        self.assertEqual(r["recent_events"], ["3", "4", "5", "6", "7"])
        self.assertEqual(len(lines), 8)

    def test_exactly_five(self) -> None:
        lines = list("abcde")
        self.assertEqual(build_guardrails_summary({"ok": True}, lines)["recent_events"], lines)

    def test_bad_types(self) -> None:
        with self.assertRaises(TypeError):
            build_guardrails_summary(None, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_guardrails_summary({}, "abc")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
