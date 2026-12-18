import random
import unittest

from repo_ready.scorecard import compute_repo_scorecard, letter_grade, render_scorecard_markdown


def check(name: str, category: str, status: object, weight: object = None) -> dict:
    result = {"name": name, "category": category, "status": status}
    if weight is not None:
        result["weight"] = weight
    return result


CHECKS = [
    check("readme", "docs", "pass", 2),
    check("license", "docs", "warn"),
    check("changelog", "docs", "fail"),
    check("workflow", "ci", "pass"),
    check("lint", "ci", "PASS"),
    check("secrets", "security", "fail", 3),
    check("deps", "security", "pass"),
]


class TestComputeScorecard(unittest.TestCase):
    def setUp(self) -> None:
        self.card = compute_repo_scorecard(CHECKS)
        self.by_name = {category["name"]: category for category in self.card["categories"]}

    def test_overall_score_and_grade(self) -> None:
        self.assertEqual(self.card["score"], 55.0)
        self.assertEqual(self.card["grade"], "F")
        self.assertEqual(self.card["counts"], {"pass": 4, "warn": 1, "fail": 2})
        self.assertEqual(self.card["total_checks"], 7)
        self.assertEqual(self.card["skipped"], 0)

    def test_categories_sorted_and_weighted(self) -> None:
        self.assertEqual([c["name"] for c in self.card["categories"]], ["ci", "docs", "security"])
        self.assertEqual(
            self.by_name["docs"],
            {
                "name": "docs",
                "score": 62.5,
                "grade": "D",
                "weight": 4.0,
                "checks": 3,
                "pass": 1,
                "warn": 1,
                "fail": 1,
            },
        )
        self.assertEqual(self.by_name["ci"]["score"], 100.0)
        self.assertEqual(self.by_name["ci"]["grade"], "A")
        self.assertEqual(self.by_name["security"]["score"], 25.0)
        self.assertEqual(self.by_name["security"]["grade"], "F")

    def test_issues_failures_first(self) -> None:
        self.assertEqual(
            self.card["issues"],
            [
                {"category": "docs", "name": "changelog", "status": "fail"},
                {"category": "security", "name": "secrets", "status": "fail"},
                {"category": "docs", "name": "license", "status": "warn"},
            ],
        )

    def test_order_independent(self) -> None:
        shuffled = list(CHECKS)
        random.Random(7).shuffle(shuffled)
        self.assertEqual(compute_repo_scorecard(shuffled), self.card)

    def test_score_rounded_to_one_decimal(self) -> None:
        card = compute_repo_scorecard(
            [check("a", "x", "pass"), check("b", "x", "pass"), check("c", "x", "fail")]
        )
        self.assertEqual(card["score"], 66.7)
        self.assertEqual(card["grade"], "D")

    def test_status_and_text_normalised(self) -> None:
        card = compute_repo_scorecard([check("  a ", " docs ", " Warn ")])
        self.assertEqual(card["categories"][0]["name"], "docs")
        self.assertEqual(card["issues"], [{"category": "docs", "name": "a", "status": "warn"}])
        self.assertEqual(card["score"], 50.0)


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        card = compute_repo_scorecard([])
        self.assertEqual(card["score"], 0.0)
        self.assertEqual(card["grade"], "F")
        self.assertEqual(card["counts"], {"pass": 0, "warn": 0, "fail": 0})
        self.assertEqual(card["categories"], [])
        self.assertEqual(card["issues"], [])

    def test_malformed_results_skipped(self) -> None:
        bad = [
            "not a mapping",
            None,
            check("", "docs", "pass"),
            check("a", "  ", "pass"),
            check("a", "docs", "unknown"),
            check("a", "docs", 1),
            check("a", "docs", "pass", 0),
            check("a", "docs", "pass", -1),
            check("a", "docs", "pass", True),
            check("a", "docs", "pass", "2"),
            check("a", "docs", "pass", float("nan")),
            check("a", "docs", "pass", float("inf")),
        ]
        card = compute_repo_scorecard(bad + [check("ok", "docs", "pass")])
        self.assertEqual(card["skipped"], len(bad))
        self.assertEqual(card["total_checks"], 1)
        self.assertEqual(card["score"], 100.0)

    def test_rejects_non_sequence(self) -> None:
        for value in ("pass", b"pass", None, {"name": "a"}):
            with self.assertRaises(TypeError):
                compute_repo_scorecard(value)  # type: ignore[arg-type]

    def test_accepts_tuple(self) -> None:
        self.assertEqual(compute_repo_scorecard(tuple(CHECKS)), compute_repo_scorecard(CHECKS))

    def test_grade_boundaries(self) -> None:
        cases = [
            (100.0, "A"),
            (90.0, "A"),
            (89.9, "B"),
            (80.0, "B"),
            (79.9, "C"),
            (70.0, "C"),
            (69.9, "D"),
            (60.0, "D"),
            (59.9, "F"),
            (0.0, "F"),
        ]
        for score, grade in cases:
            with self.subTest(score=score):
                self.assertEqual(letter_grade(score), grade)


class TestRenderMarkdown(unittest.TestCase):
    def test_full_report(self) -> None:
        expected = (
            "# Repository scorecard\n"
            "\n"
            "**Overall: 55.0/100 (F)** - 4 pass, 1 warn, 2 fail\n"
            "\n"
            "## Categories\n"
            "\n"
            "| Category | Score | Grade | Pass | Warn | Fail |\n"
            "| --- | ---: | :---: | ---: | ---: | ---: |\n"
            "| ci | 100.0 | A | 2 | 0 | 0 |\n"
            "| docs | 62.5 | D | 1 | 1 | 1 |\n"
            "| security | 25.0 | F | 1 | 0 | 1 |\n"
            "\n"
            "## Issues\n"
            "\n"
            "| Status | Category | Check |\n"
            "| --- | --- | --- |\n"
            "| FAIL | docs | changelog |\n"
            "| FAIL | security | secrets |\n"
            "| WARN | docs | license |\n"
        )
        self.assertEqual(render_scorecard_markdown(compute_repo_scorecard(CHECKS)), expected)

    def test_deterministic(self) -> None:
        card = compute_repo_scorecard(CHECKS)
        self.assertEqual(render_scorecard_markdown(card), render_scorecard_markdown(card))

    def test_empty_report(self) -> None:
        expected = (
            "# Repository scorecard\n"
            "\n"
            "**Overall: 0.0/100 (F)** - 0 pass, 0 warn, 0 fail\n"
            "\n"
            "## Categories\n"
            "\n"
            "No checks recorded.\n"
            "\n"
            "## Issues\n"
            "\n"
            "No warnings or failures.\n"
        )
        self.assertEqual(render_scorecard_markdown(compute_repo_scorecard([])), expected)

    def test_all_passing_has_no_issue_table(self) -> None:
        text = render_scorecard_markdown(compute_repo_scorecard([check("a", "ci", "pass")]))
        self.assertIn("| ci | 100.0 | A | 1 | 0 | 0 |", text)
        self.assertIn("No warnings or failures.", text)
        self.assertNotIn("| Status |", text)

    def test_skipped_note(self) -> None:
        text = render_scorecard_markdown(compute_repo_scorecard([None, check("a", "ci", "pass")]))
        self.assertIn("_1 malformed check result(s) skipped._", text)

    def test_cells_escaped(self) -> None:
        card = compute_repo_scorecard([check("a|b\nc", "x|y", "fail")])
        text = render_scorecard_markdown(card)
        self.assertIn("| x\\|y | 0.0 | F | 0 | 0 | 1 |", text)
        self.assertIn("| FAIL | x\\|y | a\\|b c |", text)


if __name__ == "__main__":
    unittest.main()
