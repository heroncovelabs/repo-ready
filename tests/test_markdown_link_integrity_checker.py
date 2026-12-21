import tempfile
import unittest
from pathlib import Path

from repo_ready.markdown_link_integrity_checker import (
    check_markdown_links,
    extract_anchors,
    extract_links,
    render_link_report,
    slugify_heading,
)


class TestHelpers(unittest.TestCase):
    def test_slugify(self) -> None:
        self.assertEqual(slugify_heading("Hello, World!"), "hello-world")
        self.assertEqual(slugify_heading("`code` and [link](x.md)"), "code-and-link")
        self.assertEqual(slugify_heading("Under_score - dash"), "under_score---dash")

    def test_anchors_duplicates_and_setext(self) -> None:
        text = "# Intro\n\n## Intro\n\nTitle\n=====\n\n<a name=\"Custom\"></a>\n"
        self.assertEqual(extract_anchors(text), {"intro", "intro-1", "title", "custom"})

    def test_anchors_ignore_fenced_code(self) -> None:
        text = "```\n# not a heading\n```\n# Real\n"
        self.assertEqual(extract_anchors(text), {"real"})

    def test_extract_links_skips_code(self) -> None:
        text = (
            "[a](one.md) and `[b](two.md)` ![i](img.png \"t\")\n"
            "```\n[c](three.md)\n```\n[ref]: four.md\n"
        )
        self.assertEqual(
            extract_links(text),
            [(1, "one.md"), (1, "img.png"), (5, "four.md")],
        )


class TestChecker(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def write(self, rel: str, text: str) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def kinds(self, **kw):
        return [(i.source, i.line, i.kind) for i in check_markdown_links(self.root, **kw)]

    def test_clean_repo(self) -> None:
        self.write("README.md", "# Top\n[doc](docs/a.md#setup) [self](#top) [dir](docs)\n")
        self.write("docs/a.md", "## Setup\n[up](../README.md#top) [root](/README.md)\n")
        self.assertEqual(self.kinds(), [])
        self.assertIn("OK", render_link_report([]))

    def test_missing_file_and_anchor(self) -> None:
        self.write("README.md", "[x](nope.md)\n[y](a.md#gone)\n[z](#absent)\n")
        self.write("a.md", "# Here\n")
        self.assertEqual(
            self.kinds(),
            [
                ("README.md", 1, "missing-file"),
                ("README.md", 2, "missing-anchor"),
                ("README.md", 3, "missing-anchor"),
            ],
        )

    def test_external_links_ignored(self) -> None:
        self.write("README.md", "[a](https://example.com/x.md#y) [b](mailto:a@b.c) [c](//cdn/x)\n")
        self.assertEqual(self.kinds(), [])

    def test_escape_root(self) -> None:
        self.write("sub/README.md", "[a](../../outside.md)\n")
        self.assertEqual(self.kinds(), [("sub/README.md", 1, "escapes-root")])

    def test_percent_encoding_and_case(self) -> None:
        self.write("my doc.md", "# Big Title\n")
        self.write("README.md", "[a](my%20doc.md#BIG-title)\n")
        self.assertEqual(self.kinds(), [])

    def test_non_markdown_anchor_not_checked(self) -> None:
        self.write("code.py", "x = 1\n")
        self.write("README.md", "[a](code.py#L10)\n")
        self.assertEqual(self.kinds(), [])

    def test_files_option_and_hidden_dirs(self) -> None:
        self.write("a.md", "[x](missing.md)\n")
        self.write(".hidden/b.md", "[x](missing.md)\n")
        self.write("c.md", "[x](missing.md)\n")
        self.assertEqual(
            self.kinds(), [("a.md", 1, "missing-file"), ("c.md", 1, "missing-file")]
        )
        self.assertEqual(self.kinds(files=["c.md"]), [("c.md", 1, "missing-file")])

    def test_deterministic_report(self) -> None:
        self.write("b.md", "[x](m.md)\n")
        self.write("a.md", "[x](m.md#q)\n")
        first = render_link_report(check_markdown_links(self.root))
        second = render_link_report(check_markdown_links(self.root))
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("Markdown link integrity: 2 issue(s)\na.md:1:"))


if __name__ == "__main__":
    unittest.main()
