import tempfile
import unittest
from pathlib import Path

from repo_ready.executive_assessment_report import (
    BRIEF_TITLE,
    HTML_FILENAME,
    MARKDOWN_FILENAME,
    SEVERITY_ORDER,
    build_assessment,
    render_html,
    render_markdown,
    write_reports,
)

SAMPLE = {
    "repo_name": "acme/widgets",
    "visibility": "private",
    "graded": True,
    "score": 72.5,
    "categories": [
        {"name": "Tests", "score": 55},
        {"name": "Docs", "score": 91.0},
    ],
    "findings": [
        {
            "title": "No lockfile",
            "severity": "high",
            "impact": "Installs are not reproducible",
            "recommendation": "Commit a lockfile",
        },
        {"title": "Stale README", "severity": "low"},
    ],
    "next_steps": ["Add a lockfile", "Refresh the README"],
}


class TestBuildAssessment(unittest.TestCase):
    def test_defaults_for_empty_input(self) -> None:
        brief = build_assessment()
        self.assertEqual(brief["title"], BRIEF_TITLE)
        self.assertEqual(brief["repo_name"], "repository")
        self.assertEqual(brief["visibility"], "public repo")
        self.assertFalse(brief["graded"])
        self.assertEqual(brief["score"], 0.0)
        self.assertEqual(brief["grade"], "F")
        self.assertEqual(brief["categories"], [])
        self.assertEqual(brief["findings"], [])
        self.assertEqual(brief["next_steps"], [])
        self.assertEqual(brief["severity_counts"], {s: 0 for s in SEVERITY_ORDER})

    def test_visibility_labels(self) -> None:
        self.assertEqual(build_assessment({"visibility": "public"})["visibility"], "public repo")
        self.assertEqual(
            build_assessment({"visibility": "PRIVATE"})["visibility"], "private repo"
        )

    def test_invalid_visibility_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_assessment({"visibility": "internal"})

    def test_non_mapping_raises(self) -> None:
        with self.assertRaises(TypeError):
            build_assessment(["not", "a", "mapping"])  # type: ignore[arg-type]

    def test_overrides_win(self) -> None:
        brief = build_assessment({"score": 10}, score=95, repo_name="x/y")
        self.assertEqual(brief["score"], 95.0)
        self.assertEqual(brief["grade"], "A")
        self.assertEqual(brief["repo_name"], "x/y")

    def test_score_clamped_and_invalid_scores(self) -> None:
        self.assertEqual(build_assessment({"score": 250})["score"], 100.0)
        self.assertEqual(build_assessment({"score": -5})["score"], 0.0)
        self.assertEqual(build_assessment({"score": float("nan")})["score"], 0.0)
        self.assertEqual(build_assessment({"score": True})["score"], 0.0)
        self.assertEqual(build_assessment({"score": "88"})["score"], 0.0)

    def test_explicit_grade_is_kept(self) -> None:
        self.assertEqual(build_assessment({"score": 10, "grade": "b"})["grade"], "B")

    def test_grade_derived_from_score(self) -> None:
        for score, grade in ((95, "A"), (85, "B"), (75, "C"), (65, "D"), (10, "F")):
            self.assertEqual(build_assessment({"score": score})["grade"], grade)

    def test_categories_normalized(self) -> None:
        brief = build_assessment(
            {"categories": [{"name": " Tests ", "score": 120}, {"score": 50}, "junk"]}
        )
        self.assertEqual(
            brief["categories"],
            [
                {"name": "Tests", "score": 100.0, "grade": "A"},
                {"name": "uncategorized", "score": 50.0, "grade": "F"},
            ],
        )

    def test_findings_normalized_and_counted(self) -> None:
        brief = build_assessment(SAMPLE)
        self.assertEqual(len(brief["findings"]), 2)
        self.assertEqual(brief["findings"][0]["severity"], "high")
        self.assertEqual(brief["severity_counts"]["high"], 1)
        self.assertEqual(brief["severity_counts"]["low"], 1)
        self.assertEqual(brief["severity_counts"]["critical"], 0)

    def test_unknown_severity_defaults_to_medium(self) -> None:
        brief = build_assessment({"findings": [{"title": "x", "severity": "urgent"}]})
        self.assertEqual(brief["findings"][0]["severity"], "medium")

    def test_findings_without_title_are_dropped(self) -> None:
        brief = build_assessment({"findings": [{"severity": "high"}, {"title": "  "}]})
        self.assertEqual(brief["findings"], [])

    def test_next_steps_accepts_string_and_filters_blanks(self) -> None:
        self.assertEqual(build_assessment({"next_steps": "one"})["next_steps"], ["one"])
        self.assertEqual(
            build_assessment({"next_steps": ["a", "", "  ", 3, "b"]})["next_steps"],
            ["a", "b"],
        )

    def test_headline_mentions_blocking_findings(self) -> None:
        brief = build_assessment(
            {"score": 90, "findings": [{"title": "x", "severity": "critical"}]}
        )
        self.assertIn("1 high-priority", brief["headline"])

    def test_headline_for_healthy_repo(self) -> None:
        self.assertIn("good shape", build_assessment({"score": 95})["headline"])

    def test_headline_for_mid_score_without_findings(self) -> None:
        self.assertIn("follow-up work remains", build_assessment({"score": 50})["headline"])

    def test_deterministic(self) -> None:
        self.assertEqual(build_assessment(SAMPLE), build_assessment(SAMPLE))


class TestRenderMarkdown(unittest.TestCase):
    def test_contains_expected_sections(self) -> None:
        text = render_markdown(build_assessment(SAMPLE))
        self.assertTrue(text.startswith(f"# {BRIEF_TITLE}\n"))
        for heading in (
            "## Findings by severity",
            "## Category scores",
            "## Key findings",
            "## Recommended next steps",
        ):
            self.assertIn(heading, text)
        self.assertIn("acme/widgets (private repo)", text)
        self.assertIn("**Mode:** Graded", text)
        self.assertIn("**Grade:** C (72.5/100)", text)
        self.assertIn("| Tests | 55.0 | F |", text)
        self.assertIn("| Docs | 91.0 | A |", text)
        self.assertIn("- **High** - No lockfile", text)
        self.assertIn("  - Impact: Installs are not reproducible", text)
        self.assertIn("  - Recommendation: Commit a lockfile", text)
        self.assertIn("- Add a lockfile", text)
        self.assertTrue(text.endswith("\n"))

    def test_empty_brief_placeholders(self) -> None:
        text = render_markdown(build_assessment())
        self.assertIn("_No category scores recorded._", text)
        self.assertIn("- _No findings recorded._", text)
        self.assertIn("- _None recorded._", text)
        self.assertIn("**Mode:** Not Graded", text)

    def test_severity_table_rows_in_order(self) -> None:
        text = render_markdown(build_assessment(SAMPLE))
        positions = [text.index(f"| {label} |") for label in ("Critical", "High", "Medium", "Low")]
        self.assertEqual(positions, sorted(positions))

    def test_deterministic(self) -> None:
        brief = build_assessment(SAMPLE)
        self.assertEqual(render_markdown(brief), render_markdown(brief))


class TestRenderHtml(unittest.TestCase):
    def test_standalone_document(self) -> None:
        page = render_html(build_assessment(SAMPLE))
        self.assertTrue(page.startswith("<!DOCTYPE html>\n"))
        self.assertIn('<meta charset="utf-8">', page)
        self.assertIn("<style>", page)
        self.assertIn("</html>", page)
        self.assertNotIn("<script", page)
        self.assertNotIn("http://", page)
        self.assertNotIn("https://", page)

    def test_escapes_untrusted_text(self) -> None:
        brief = build_assessment(
            {
                "repo_name": "<script>alert(1)</script>",
                "findings": [
                    {
                        "title": "a & b",
                        "severity": "high",
                        "impact": '"quoted"',
                        "recommendation": "<b>bold</b>",
                    }
                ],
                "next_steps": ["<i>x</i>"],
                "categories": [{"name": "<c>", "score": 10}],
            }
        )
        page = render_html(brief)
        self.assertNotIn("<script>alert(1)</script>", page)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", page)
        self.assertIn("a &amp; b", page)
        self.assertIn("&quot;quoted&quot;", page)
        self.assertIn("&lt;b&gt;bold&lt;/b&gt;", page)
        self.assertIn("&lt;i&gt;x&lt;/i&gt;", page)
        self.assertIn("&lt;c&gt;", page)

    def test_grade_badge_and_summary(self) -> None:
        page = render_html(build_assessment(SAMPLE))
        self.assertIn('aria-label="Grade C, score 72.5 out of 100"', page)
        self.assertIn("grade C (72.5/100)", page)
        self.assertIn("private repo", page)
        self.assertIn("Graded", page)

    def test_severity_classes(self) -> None:
        page = render_html(build_assessment(SAMPLE))
        self.assertIn('class="sev sev-high"', page)
        self.assertIn('class="sev sev-low"', page)

    def test_empty_brief_placeholders(self) -> None:
        page = render_html(build_assessment())
        self.assertIn("No category scores recorded.", page)
        self.assertIn("No findings recorded.", page)
        self.assertIn("None recorded.", page)

    def test_deterministic(self) -> None:
        brief = build_assessment(SAMPLE)
        self.assertEqual(render_html(brief), render_html(brief))


class TestNoModelNames(unittest.TestCase):
    FORBIDDEN = ("gpt", "claude", "gemini", "llama", "openai", "anthropic", "model")

    def test_rendered_output_has_no_model_names(self) -> None:
        brief = build_assessment(SAMPLE)
        for text in (render_markdown(brief), render_html(brief)):
            lowered = text.lower()
            for word in self.FORBIDDEN:
                self.assertNotIn(word, lowered)


class TestWriteReports(unittest.TestCase):
    def test_writes_both_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = write_reports(SAMPLE, directory=tmp)
            markdown_path = Path(tmp) / MARKDOWN_FILENAME
            html_path = Path(tmp) / HTML_FILENAME
            self.assertEqual(result["markdown"], markdown_path)
            self.assertEqual(result["html"], html_path)
            self.assertEqual(
                markdown_path.read_text(encoding="utf-8"),
                render_markdown(result["brief"]),
            )
            self.assertEqual(
                html_path.read_text(encoding="utf-8"), render_html(result["brief"])
            )

    def test_creates_missing_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "nested" / "out"
            result = write_reports(directory=target)
            self.assertTrue(result["markdown"].is_file())
            self.assertTrue(result["html"].is_file())


if __name__ == "__main__":
    unittest.main()
