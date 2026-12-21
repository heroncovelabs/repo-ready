import json
import unittest

from repo_ready.ontology_utils_evidence_citation_extractor import (
    CitationReport,
    Mention,
    extract_citations,
    extract_from_notes,
    render_markdown,
)


def files(text: str) -> list[str]:
    return [f.citation for f in extract_citations(text).files]


def commits(text: str) -> list[str]:
    return [c.sha for c in extract_citations(text).commits]


class TestFileCitations(unittest.TestCase):
    def test_supported_forms(self) -> None:
        cases = {
            "see src/a.py:12 for details": "src/a.py:12",
            "(src/a.py:12:4)": "src/a.py:12:4",
            "`src/a.py:12-20`.": "src/a.py:12-20",
            "src/a.py:12\u201320": "src/a.py:12-20",
            "src/a.py#L12": "src/a.py:12",
            "src/a.py#L12-L20": "src/a.py:12-20",
            "src/a.py#L12C2-L20C8": "src/a.py:12-20",
            "**setup.cfg:3**": "setup.cfg:3",
            "Makefile:7: error": "Makefile:7",
            ".github/workflows/ci.yml:4,": ".github/workflows/ci.yml:4",
            "bin/run:2": "bin/run:2",
            "./src/a.py:5": "src/a.py:5",
            "src/a.py:5-5": "src/a.py:5",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(files(text), [expected])

    def test_structured_fields(self) -> None:
        (citation,) = extract_citations("pkg/mod.py:3-9", source="review.md").files
        self.assertEqual(
            (citation.path, citation.line, citation.end_line, citation.column),
            ("pkg/mod.py", 3, 9, None),
        )
        self.assertEqual(citation.mentions, (Mention("review.md", 1),))

    def test_non_citations_are_ignored(self) -> None:
        for text in (
            "meeting at 12:30",
            "ratio 1.5:3 and v1.2:3",
            "localhost:8080 and example.com:443",
            "http://host.example:8080/a.py:3",
            "Note:1 and step:2",
            "Python 3.11:1",
            "a.py:0",
            "a.py:9-3",
            "a.py:3:0",
            "a.py:3abc",
            "a.py without a line",
        ):
            with self.subTest(text=text):
                self.assertEqual(files(text), [])

    def test_paths_outside_the_repo_are_ignored(self) -> None:
        for text in (
            "/etc/app/conf.py:3",
            "~/notes/a.py:3",
            "../secret.py:3",
            "src/../../a.py:3",
            r"C:\work\a.py:3",
        ):
            with self.subTest(text=text):
                self.assertEqual(files(text), [])

    def test_multiple_per_line_sorted_numerically(self) -> None:
        self.assertEqual(
            files("b.py:2, a.py:10 and a.py:9"), ["a.py:9", "a.py:10", "b.py:2"]
        )


class TestCommitCitations(unittest.TestCase):
    def test_bare_and_full_shas(self) -> None:
        full = "0123456789abcdef0123456789abcdef01234567"
        self.assertEqual(commits(f"Fixed in ABC1234. Base {full}"), [full, "abc1234"])

    def test_range(self) -> None:
        self.assertEqual(commits("abc1234..def5678"), ["abc1234", "def5678"])
        self.assertEqual(commits("abc1234...def5678"), ["abc1234", "def5678"])

    def test_context_allows_single_class_tokens(self) -> None:
        self.assertEqual(commits("commit deadbeef"), ["deadbeef"])
        self.assertEqual(commits("SHA: `1234567`"), ["1234567"])
        self.assertEqual(commits("deadbeef ran 1234567 times"), [])

    def test_non_commit_hex_is_ignored(self) -> None:
        for text in (
            "abc123",
            "a" * 20 + "1" * 21,
            "550e8400-e29b-41d4-a716-446655440000",
            "color #a1b2c3d",
            "sha256:abc1234def",
            "0x1234abcd",
            "cache/abc1234f/file",
            "abc1234f.py",
            "version 1.abc1234",
        ):
            with self.subTest(text=text):
                self.assertEqual(commits(text), [])


class TestLinks(unittest.TestCase):
    def test_commit_link(self) -> None:
        report = extract_citations("see https://host.example/o/r/commit/ABCDEF0.")
        self.assertEqual([c.sha for c in report.commits], ["abcdef0"])
        self.assertEqual(report.files, ())

    def test_blob_permalink(self) -> None:
        text = "[proof](https://host.example/o/r/blob/abc1234/src/a.py?plain=1#L3-L5)"
        self.assertEqual(files(text), ["src/a.py:3-5"])
        self.assertEqual(commits(text), ["abc1234"])

    def test_branch_link_and_other_urls_are_ignored(self) -> None:
        report = extract_citations(
            "https://host.example/o/r/blob/main/a.py#L3 https://host.example/x/abc1234f"
        )
        self.assertEqual(report, CitationReport((), ()))


class TestReport(unittest.TestCase):
    def test_deduplicates_and_collects_mentions(self) -> None:
        report = extract_from_notes(
            {
                "verify.md": "a.py:1 a.py:1 at abc1234",
                "review.md": "intro\n./a.py:1\ncommit ABC1234",
            }
        )
        (citation,) = report.files
        (commit,) = report.commits
        self.assertEqual(
            citation.mentions, (Mention("review.md", 2), Mention("verify.md", 1))
        )
        self.assertEqual(commit.mentions, (Mention("review.md", 3), Mention("verify.md", 1)))

    def test_independent_of_note_order(self) -> None:
        notes = {"b": "z.py:2 abc1234", "a": "y.py:1 def5678"}
        reordered = dict(reversed(list(notes.items())))
        self.assertEqual(extract_from_notes(notes), extract_from_notes(reordered))

    def test_empty_input(self) -> None:
        self.assertEqual(extract_citations(""), CitationReport((), ()))
        self.assertEqual(extract_from_notes({}), CitationReport((), ()))

    def test_to_dict_is_json_serialisable(self) -> None:
        data = json.loads(
            json.dumps(extract_citations("a.py:1:2 abc1234", source="n").to_dict())
        )
        mentions = [{"source": "n", "note_line": 1}]
        self.assertEqual(
            data,
            {
                "files": [
                    {
                        "citation": "a.py:1:2",
                        "path": "a.py",
                        "line": 1,
                        "end_line": None,
                        "column": 2,
                        "mentions": mentions,
                    }
                ],
                "commits": [{"sha": "abc1234", "mentions": mentions}],
            },
        )

    def test_render_markdown(self) -> None:
        markdown = render_markdown(extract_citations("a.py:1 abc1234", source="x|y"))
        lines = markdown.splitlines()
        self.assertIn("| file | `a.py:1` | x\\|y line 1 |", lines)
        self.assertIn("| commit | `abc1234` | x\\|y line 1 |", lines)
        self.assertEqual(lines[-1], "— The Ormas team")
        self.assertTrue(markdown.endswith("\n"))

    def test_render_markdown_empty(self) -> None:
        markdown = render_markdown(extract_citations("nothing here"))
        self.assertIn("No evidence citations found.", markdown)
        self.assertIn("The Ormas team", markdown)


if __name__ == "__main__":
    unittest.main()
