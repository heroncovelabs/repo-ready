import re
import unittest
from html.parser import HTMLParser

from repo_ready.multi_repo_dashboard import (
    SORT_KEYS,
    RepoRow,
    render_multi_repo_dashboard,
    summarize_repos,
)
from repo_ready.scorecard import compute_repo_scorecard

REPOS = [
    {"name": "api", "counts": {"pass": 8, "warn": 1, "fail": 2}, "score": 72.5},
    {"name": "web", "counts": {"pass": 10, "warn": 0, "fail": 0}, "score": 100},
    {"name": "cli", "counts": {"pass": 5, "warn": 3, "fail": 2}, "score": 60},
]


class _Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict]] = []
        self.open: list[str] = []
        self.unbalanced = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        self.tags.append((tag, dict(attrs)))
        if tag != "meta":
            self.open.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self.open or self.open.pop() != tag:
            self.unbalanced = True


def parse(page: str) -> _Collector:
    collector = _Collector()
    collector.feed(page)
    collector.close()
    return collector


def body_names(page: str) -> list[str]:
    body = page.split("<tbody>", 1)[1].split("</tbody>", 1)[0]
    return re.findall(r'<tr><td data-value="([^"]*)">', body)


class TestSummarizeRepos(unittest.TestCase):
    def test_default_sorts_by_fail_descending_with_name_tiebreak(self) -> None:
        rows = summarize_repos(REPOS)
        self.assertEqual([row.name for row in rows], ["api", "cli", "web"])
        self.assertEqual(rows[0], RepoRow("api", 8, 1, 2, 72.5))
        self.assertEqual(rows[1].total, 10)

    def test_sort_by_each_key(self) -> None:
        expected = {
            "name": ["api", "cli", "web"],
            "pass": ["cli", "api", "web"],
            "warn": ["web", "api", "cli"],
            "fail": ["web", "api", "cli"],
            "total": ["cli", "web", "api"],
            "score": ["cli", "api", "web"],
        }
        for key in SORT_KEYS:
            with self.subTest(key=key):
                rows = summarize_repos(REPOS, sort_by=key, descending=False)
                self.assertEqual([row.name for row in rows], expected[key])

    def test_name_descending(self) -> None:
        rows = summarize_repos(REPOS, sort_by="name")
        self.assertEqual([row.name for row in rows], ["web", "cli", "api"])

    def test_invalid_values_are_normalized(self) -> None:
        rows = summarize_repos(
            [
                {"name": "  padded  ", "counts": {"pass": True, "warn": -3, "fail": "2"},
                 "score": float("nan")},
                {"counts": "bogus", "score": 250},
                {"name": "", "score": -5},
                "not a mapping",
                None,
            ],
            sort_by="name",
            descending=False,
        )
        self.assertEqual(
            rows,
            [
                RepoRow("padded", 0, 0, 0, None),
                RepoRow("unnamed repository", 0, 0, 0, 100.0),
                RepoRow("unnamed repository", 0, 0, 0, 0.0),
            ],
        )

    def test_missing_score_sorts_last_when_descending(self) -> None:
        rows = summarize_repos(
            [{"name": "a"}, {"name": "b", "score": 0}], sort_by="score"
        )
        self.assertEqual([row.name for row in rows], ["b", "a"])

    def test_accepts_scorecard_output(self) -> None:
        report = compute_repo_scorecard(
            [
                {"name": "readme", "category": "docs", "status": "pass"},
                {"name": "license", "category": "docs", "status": "warn"},
                {"name": "secrets", "category": "security", "status": "fail"},
            ]
        )
        (row,) = summarize_repos([{"name": "svc", **report}])
        self.assertEqual((row.passed, row.warned, row.failed), (1, 1, 1))
        self.assertEqual(row.score, float(report["score"]))

    def test_rejects_bad_arguments(self) -> None:
        for bad in ("api", b"api", None, {"name": "api"}, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                summarize_repos(bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            summarize_repos(REPOS, sort_by="grade")

    def test_input_is_not_mutated(self) -> None:
        repos = [dict(repo) for repo in REPOS]
        summarize_repos(repos, sort_by="name")
        self.assertEqual(repos, REPOS)


class TestRenderDashboard(unittest.TestCase):
    def test_happy_path_structure(self) -> None:
        page = render_multi_repo_dashboard(REPOS, title="Acme org")
        self.assertTrue(page.startswith("<!DOCTYPE html>\n"))
        self.assertTrue(page.endswith("</html>\n"))
        self.assertIn("<title>Acme org</title>", page)
        self.assertIn("<h1>Acme org</h1>", page)
        self.assertIn("3 repositories - 23 pass, 4 warn, 4 fail", page)
        self.assertEqual(body_names(page), ["api", "cli", "web"])
        self.assertIn(
            '<tr><td data-value="api">api</td><td class="pass" data-value="8">8</td>'
            '<td class="warn" data-value="1">1</td><td class="fail" data-value="2">2</td>'
            '<td data-value="11">11</td><td data-value="72.5">72.5</td></tr>',
            page,
        )
        self.assertIn(
            '<tr><td>Total</td><td class="pass">23</td><td class="warn">4</td>'
            '<td class="fail">4</td><td>31</td><td></td></tr>',
            page,
        )
        collector = parse(page)
        self.assertFalse(collector.unbalanced)
        self.assertEqual(collector.open, [])

    def test_sortable_headers_mark_active_column(self) -> None:
        page = render_multi_repo_dashboard(REPOS, sort_by="score", descending=False)
        headers = [attrs for tag, attrs in parse(page).tags if tag == "th"]
        self.assertEqual([h["data-col"] for h in headers], ["0", "1", "2", "3", "4", "5"])
        sorted_headers = [h for h in headers if "aria-sort" in h]
        self.assertEqual(sorted_headers, [{"scope": "col", "data-col": "5",
                                           "aria-sort": "ascending"}])
        self.assertEqual(body_names(page), ["cli", "api", "web"])
        self.assertIn("<script>", page)

    def test_missing_score_rendered_as_dash(self) -> None:
        page = render_multi_repo_dashboard([{"name": "x", "counts": {"pass": 1}}])
        self.assertIn('<td data-value="-1">-</td>', page)
        self.assertIn("1 repository - 1 pass, 0 warn, 0 fail", page)

    def test_empty_input(self) -> None:
        page = render_multi_repo_dashboard([])
        self.assertIn("0 repositories - 0 pass, 0 warn, 0 fail", page)
        self.assertIn("No repositories reported.", page)
        self.assertNotIn("<table", page)
        self.assertNotIn("<script", page)

    def test_blank_title_falls_back(self) -> None:
        page = render_multi_repo_dashboard(REPOS, title="   ")
        self.assertIn("<h1>Org readiness dashboard</h1>", page)

    def test_strict_escaping(self) -> None:
        hostile = '<script>alert("x")</script>&\'"'
        page = render_multi_repo_dashboard(
            [{"name": hostile, "counts": {"pass": 1}}], title=hostile
        )
        escaped = "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;&amp;&#x27;&quot;"
        self.assertNotIn(hostile, page)
        self.assertNotIn("alert(\"x\")", page)
        self.assertEqual(page.count(escaped), 4)
        self.assertEqual(page.count("<script>"), 1)
        collector = parse(page)
        self.assertFalse(collector.unbalanced)
        name_cells = [attrs for tag, attrs in collector.tags if tag == "td" and attrs]
        self.assertEqual(name_cells[0]["data-value"], hostile)

    def test_self_contained(self) -> None:
        page = render_multi_repo_dashboard(REPOS)
        for marker in ("http://", "https://", "<link", " src=", "@import", "url("):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, page)

    def test_deterministic(self) -> None:
        self.assertEqual(
            render_multi_repo_dashboard(REPOS), render_multi_repo_dashboard(list(REPOS))
        )

    def test_rejects_bad_title_and_sort(self) -> None:
        with self.assertRaises(TypeError):
            render_multi_repo_dashboard(REPOS, title=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_multi_repo_dashboard(REPOS, sort_by="bogus")


if __name__ == "__main__":
    unittest.main()
