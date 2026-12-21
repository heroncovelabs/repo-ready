import unittest

from repo_ready.backlog_offload_readiness_scorer import (
    Issue,
    ScorerError,
    rank_issues,
    render_report,
    score_issue,
)


class TestScorer(unittest.TestCase):
    def test_best_issue(self) -> None:
        s = score_issue(Issue("a", ("x.py",), True, "low"))
        self.assertEqual(s.score, 100)
        self.assertTrue(s.ready)

    def test_no_tests_not_ready(self) -> None:
        s = score_issue(Issue("a", ("x.py",), False, "low"))
        self.assertFalse(s.ready)
        self.assertEqual(s.tests, 0)

    def test_broad_scope(self) -> None:
        self.assertEqual(score_issue(Issue("a", (".",), True, "low")).isolation, 0)
        self.assertEqual(score_issue(Issue("a", ("src/*",), True)).isolation, 0)
        self.assertEqual(score_issue(Issue("a", (), True)).isolation, 0)

    def test_critical_never_ready(self) -> None:
        self.assertFalse(score_issue(Issue("a", ("x.py",), True, "critical")).ready)

    def test_rank_order_and_ties(self) -> None:
        ranked = rank_issues(
            [
                Issue("b", ("x.py",), True, "low"),
                Issue("a", ("x.py",), True, "low"),
                Issue("c", ("x.py",), False, "high"),
            ]
        )
        self.assertEqual([r.issue_id for r in ranked], ["a", "b", "c"])

    def test_invalid(self) -> None:
        with self.assertRaises(ScorerError):
            Issue("", ())
        with self.assertRaises(ScorerError):
            Issue("a", "x.py")  # type: ignore[arg-type]
        with self.assertRaises(ScorerError):
            Issue("a", ("",))
        with self.assertRaises(ScorerError):
            Issue("a", (), risk_class="nope")
        with self.assertRaises(ScorerError):
            Issue("a", (), deterministic_tests=1)  # type: ignore[arg-type]
        with self.assertRaises(ScorerError):
            rank_issues([Issue("a"), Issue("a")])

    def test_report(self) -> None:
        text = render_report(rank_issues([Issue("a", ("x.py",), True, "low")]))
        self.assertIn("| a | 100 | yes |", text)
        self.assertIn("The Ormas team", text)


if __name__ == "__main__":
    unittest.main()
