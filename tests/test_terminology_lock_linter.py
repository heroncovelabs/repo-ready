"""Tests for repo_ready.terminology_lock_linter."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from repo_ready.terminology_lock_linter import (
    RULES,
    lint_files,
    lint_terminology,
    render_report,
)


def problems(text: str) -> list[tuple[str, str]]:
    return [(f.found, f.expected) for f in lint_terminology(text).findings]


class RepoWordingTests(unittest.TestCase):
    def test_approved_wording_is_clean(self) -> None:
        text = "A public repo, a private repo, Public repos and Private Repos are Graded."
        self.assertTrue(lint_terminology(text).ok)

    def test_variants_are_reported_with_replacements(self) -> None:
        self.assertEqual(
            problems("Public repository; private repositories; a public-repo."),
            [
                ("Public repository", "Public repo"),
                ("private repositories", "private repos"),
                ("public-repo", "public repo"),
            ],
        )

    def test_rules_match_visibility(self) -> None:
        report = lint_terminology("public repository, private repository, graded")
        self.assertEqual(tuple(f.rule for f in report.findings), RULES)

    def test_wrapped_term_is_found_but_not_across_paragraphs(self) -> None:
        self.assertEqual(
            problems("a private\n  repository"), [("private repository", "private repo")]
        )
        self.assertEqual(problems("a public\nrepo"), [])
        self.assertEqual(problems("made public\n\nRepository settings"), [])

    def test_unrelated_words_are_ignored(self) -> None:
        self.assertEqual(problems("A republic repository, upgraded and degraded."), [])


class GradedTests(unittest.TestCase):
    def test_miscased_graded_is_reported(self) -> None:
        self.assertEqual(
            problems("graded jobs, GRADED work, non-graded runs, graded."),
            [("graded", "Graded"), ("GRADED", "Graded"), ("graded", "Graded"), ("graded", "Graded")],
        )


class WireEnumTests(unittest.TestCase):
    def test_wire_values_and_identifiers_are_preserved(self) -> None:
        samples = (
            "Send `graded` or `public repository`.",
            "Use ``a ` graded`` here.",
            '{"grade": "graded", "kind": "public-repo"}',
            "grade: graded",
            "  - graded: true",
            "visibility=public-repo",
            "Pass --graded or --public-repo to opt in.",
            "Fields public_repository, GRADED_ONLY and brief.graded.",
            "See https://example.test/graded/public-repository today.",
            "Read [the guide](docs/public-repository) or graded-report.json.",
        )
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(problems(sample), [])

    def test_fenced_blocks_are_preserved(self) -> None:
        text = "```json\ngraded public repository\n```\ngraded\n~~~\ngraded\n"
        report = lint_terminology(text)
        self.assertEqual([(f.line, f.column) for f in report.findings], [(4, 1)])

    def test_copy_around_wire_values_is_still_linted(self) -> None:
        self.assertEqual(
            problems("The `graded` flag marks a graded job."), [("graded", "Graded")]
        )
        self.assertEqual(
            problems('Say "public repository" here.'), [("public repository", "public repo")]
        )
        self.assertEqual(problems("Mode: graded"), [("graded", "Graded")])


class CitationTests(unittest.TestCase):
    def test_dated_quotation_is_preserved(self) -> None:
        for date in ("2024-03-01", "March 1, 2024", "1 Mar 2024"):
            with self.subTest(date=date):
                self.assertEqual(problems(f'On {date}: "graded public repository".'), [])

    def test_text_outside_dated_quotation_is_linted(self) -> None:
        self.assertEqual(
            problems('On 2024-03-01 a graded note said "public repository".'),
            [("graded", "Graded")],
        )

    def test_dated_blockquote_is_preserved(self) -> None:
        self.assertEqual(problems("> graded public repository\n> (2023-05-04)"), [])
        self.assertEqual(problems("> graded\n\n\u2014 Release notes, May 4, 2023"), [])

    def test_undated_quotes_are_linted(self) -> None:
        self.assertEqual(problems("> a graded job"), [("graded", "Graded")])
        self.assertEqual(problems('Said "a graded job".'), [("graded", "Graded")])
        self.assertEqual(problems("Updated 2024-03-01: graded jobs."), [("graded", "Graded")])


class ReportTests(unittest.TestCase):
    def test_locations_with_crlf(self) -> None:
        finding = lint_terminology("ok\r\n  graded", path="a.md").findings[0]
        self.assertEqual((finding.path, finding.line, finding.column), ("a.md", 2, 3))

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            lint_terminology(b"graded")  # type: ignore[arg-type]

    def test_to_dict_and_render(self) -> None:
        report = lint_terminology("graded")
        self.assertEqual(report.to_dict()["ok"], False)
        self.assertEqual(report.to_dict()["findings"][0]["expected"], "Graded")
        self.assertEqual(
            render_report(report),
            "Terminology check: 1 finding(s)\n"
            '<text>:1:1 graded_casing: use "Graded" instead of "graded"\n'
            "\nThe Ormas team\n",
        )

    def test_lint_files_sorts_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "b.md").write_text("graded", encoding="utf-8")
            Path(tmp, "a.md").write_text("\ufeffgraded", encoding="utf-8")
            report = lint_files(tmp, ["b.md", "a.md", "./b.md"])
        self.assertEqual([(f.path, f.column) for f in report.findings], [("a.md", 1), ("b.md", 1)])

    def test_lint_files_rejects_escaping_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            lint_files(tmp, ["../outside.md"])


if __name__ == "__main__":
    unittest.main()
