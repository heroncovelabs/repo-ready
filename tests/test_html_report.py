import re
import unittest
from html.parser import HTMLParser

from repo_ready.html_report import render_repo_ready_html
from repo_ready.scorecard import compute_repo_scorecard

CHECKS = [
    {"name": "readme", "category": "docs", "status": "pass", "weight": 2},
    {"name": "license", "category": "docs", "status": "warn"},
    {"name": "workflow", "category": "ci", "status": "pass"},
    {"name": "secrets", "category": "security", "status": "fail"},
]


def report_with_fixes() -> dict:
    report = compute_repo_scorecard(CHECKS)
    for issue in report["issues"]:
        if issue["name"] == "secrets":
            issue["message"] = "Credentials committed to the repository."
            issue["fix"] = ["Rotate the leaked key.", "Purge it from history."]
        else:
            issue["fix"] = "Add a LICENSE file."
    return report


class _TagCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict]] = []
        self.open: list[str] = []
        self.unbalanced = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        self.tags.append((tag, dict(attrs)))
        if tag not in ("meta", "br", "input", "link", "img"):
            self.open.append(tag)

    def handle_startendtag(self, tag: str, attrs: list) -> None:
        self.tags.append((tag, dict(attrs)))

    def handle_endtag(self, tag: str) -> None:
        if not self.open or self.open.pop() != tag:
            self.unbalanced = True


def parse(page: str) -> _TagCollector:
    parser = _TagCollector()
    parser.feed(page)
    parser.close()
    return parser


class TestRenderHappyPath(unittest.TestCase):
    def setUp(self) -> None:
        self.page = render_repo_ready_html(report_with_fixes(), repo_name="acme/widgets")
        self.parser = parse(self.page)

    def test_document_structure(self) -> None:
        self.assertTrue(self.page.startswith("<!DOCTYPE html>\n<html lang=\"en\">"))
        self.assertTrue(self.page.endswith("</html>\n"))
        self.assertIn('<meta name="viewport" content="width=device-width, initial-scale=1">', self.page)
        self.assertIn("<title>acme/widgets - repo-ready scorecard</title>", self.page)
        self.assertIn("<h1>acme/widgets</h1>", self.page)
        self.assertFalse(self.parser.unbalanced)
        self.assertEqual(self.parser.open, [])

    def test_self_contained_without_scripts_or_external_resources(self) -> None:
        tags = [tag for tag, _ in self.parser.tags]
        self.assertNotIn("script", tags)
        self.assertNotIn("link", tags)
        self.assertNotIn("img", tags)
        self.assertNotRegex(self.page, r"(?i)(src|href)\s*=")
        self.assertNotIn("@import", self.page)
        self.assertNotRegex(self.page, r"url\(")
        self.assertIn("<style>", self.page)
        self.assertIn("@media", self.page)

    def test_svg_grade_badge(self) -> None:
        report = report_with_fixes()
        match = re.search(r"<svg[^>]*>.*?</svg>", self.page, re.S)
        self.assertIsNotNone(match)
        badge = match.group(0)
        self.assertIn(f'aria-label="Grade {report["grade"]}, score {report["score"]:.1f} out of 100"', badge)
        self.assertIn(f">{report['grade']}</text>", badge)
        self.assertIn(f"<strong>{report['score']:.1f}/100</strong>", self.page)

    def test_summary_counts(self) -> None:
        self.assertIn(" - 2 pass, 1 warn, 1 fail</p>", self.page)

    def test_category_bars_in_order(self) -> None:
        names = re.findall(r'<div class="category"><span>([^<]*)</span>', self.page)
        self.assertEqual(names, ["ci", "docs", "security"])
        widths = re.findall(r'class="fill" style="width:([0-9.]+)%', self.page)
        self.assertEqual(widths, ["100.0", "83.3", "0.0"])
        self.assertIn('aria-valuenow="83.3"', self.page)
        self.assertIn('<span class="score">100.0 (A)</span>', self.page)

    def test_expandable_fix_steps(self) -> None:
        blocks = re.findall(r"<details>.*?</details>", self.page, re.S)
        self.assertEqual(len(blocks), 2)
        self.assertIn('<span class="status status-fail">FAIL</span>security / secrets', blocks[0])
        self.assertIn("<p>Credentials committed to the repository.</p>", blocks[0])
        self.assertIn("<ol>\n<li>Rotate the leaked key.</li>\n<li>Purge it from history.</li>\n</ol>", blocks[0])
        self.assertIn('<span class="status status-warn">WARN</span>docs / license', blocks[1])
        self.assertIn("<li>Add a LICENSE file.</li>", blocks[1])

    def test_deterministic(self) -> None:
        again = render_repo_ready_html(report_with_fixes(), repo_name="acme/widgets")
        self.assertEqual(self.page, again)


class TestEscaping(unittest.TestCase):
    def test_all_report_text_is_escaped(self) -> None:
        evil = '<script>alert("x")</script>'
        report = {
            "score": 50,
            "grade": '"><b>',
            "categories": [{"name": evil, "score": 50}],
            "issues": [
                {
                    "category": evil,
                    "name": "a & b",
                    "status": "fail",
                    "message": "<img onerror='x'>",
                    "fix": [evil],
                }
            ],
        }
        page = render_repo_ready_html(report, repo_name=evil)
        self.assertNotIn("<script>", page)
        self.assertNotIn("<img", page)
        self.assertNotIn('"><b>', page)
        self.assertIn("&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;", page)
        self.assertIn("a &amp; b", page)
        self.assertIn("&lt;img onerror=&#x27;x&#x27;&gt;", page)
        parser = parse(page)
        self.assertNotIn("script", [tag for tag, _ in parser.tags])
        self.assertFalse(parser.unbalanced)

    def test_unknown_status_cannot_inject_class(self) -> None:
        report = {"score": 10, "issues": [{"name": "x", "status": 'warn" onclick="y'}]}
        page = render_repo_ready_html(report, repo_name="r")
        self.assertIn('<span class="status status-info">INFO</span>x', page)
        self.assertNotIn("onclick", page)


class TestEdgeCases(unittest.TestCase):
    def test_empty_report(self) -> None:
        page = render_repo_ready_html({}, repo_name="empty")
        self.assertIn("<strong>0.0/100</strong> (grade F)</p>", page)
        self.assertIn('<p class="muted">No checks recorded.</p>', page)
        self.assertIn('<p class="muted">No warnings or failures.</p>', page)
        self.assertNotIn("<details>", page)

    def test_empty_scorecard(self) -> None:
        page = render_repo_ready_html(compute_repo_scorecard([]), repo_name="r")
        self.assertIn("(grade F) - 0 pass, 0 warn, 0 fail</p>", page)

    def test_blank_repo_name_falls_back(self) -> None:
        page = render_repo_ready_html({"score": 95}, repo_name="   ")
        self.assertIn("<h1>repository</h1>", page)

    def test_grade_derived_from_score_when_missing(self) -> None:
        page = render_repo_ready_html({"score": 85}, repo_name="r")
        self.assertIn("(grade B)", page)
        self.assertIn('stroke="#558b2f"', page)

    def test_scores_clamped_and_invalid_scores_zeroed(self) -> None:
        report = {
            "score": 150,
            "categories": [
                {"name": "high", "score": 250},
                {"name": "low", "score": -5},
                {"name": "nan", "score": float("nan")},
                {"name": "bool", "score": True},
                {"name": "text", "score": "90"},
            ],
        }
        page = render_repo_ready_html(report, repo_name="r")
        self.assertIn("<strong>100.0/100</strong> (grade A)", page)
        widths = re.findall(r'class="fill" style="width:([0-9.]+)%', page)
        self.assertEqual(widths, ["100.0", "0.0", "0.0", "0.0", "0.0"])

    def test_malformed_entries_skipped(self) -> None:
        report = {
            "score": 40,
            "counts": {"pass": True, "warn": "2", "fail": 3},
            "categories": "docs",
            "issues": [None, "oops", {"status": "warn", "fix": [None, "  ", 7, "Do it."]}],
        }
        page = render_repo_ready_html(report, repo_name="r")
        self.assertIn("(grade F) - 3 fail</p>", page)
        self.assertIn('<p class="muted">No checks recorded.</p>', page)
        self.assertEqual(page.count("<details>"), 1)
        self.assertIn("WARN</span>unnamed check</summary>", page)
        self.assertIn("<ol>\n<li>Do it.</li>\n</ol>", page)

    def test_issue_without_fix_steps(self) -> None:
        report = {"score": 70, "issues": [{"name": "n", "category": "c", "status": "fail", "fix": 3}]}
        page = render_repo_ready_html(report, repo_name="r")
        self.assertIn('<p class="muted">No fix steps provided.</p>', page)
        self.assertNotIn("<ol>", page)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            render_repo_ready_html([], repo_name="r")
        with self.assertRaises(TypeError):
            render_repo_ready_html({}, repo_name=None)
        with self.assertRaises(TypeError):
            render_repo_ready_html({}, "r")


if __name__ == "__main__":
    unittest.main()
