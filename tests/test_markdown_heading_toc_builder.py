import unittest

from repo_ready.markdown_heading_toc_builder import build_toc, extract_headings, slugify


class TestSlugify(unittest.TestCase):
    def test_basic(self) -> None:
        self.assertEqual(slugify("Hello, World!"), "hello-world")
        self.assertEqual(slugify("a_b - c"), "a_b---c")

    def test_empty(self) -> None:
        self.assertEqual(slugify(""), "")

    def test_type_error(self) -> None:
        with self.assertRaises(TypeError):
            slugify(None)  # type: ignore[arg-type]


class TestExtract(unittest.TestCase):
    def test_levels_and_closing(self) -> None:
        hs = extract_headings("# Title ##\n\n## Sub\ntext\n")
        self.assertEqual([(h.level, h.text, h.slug, h.line) for h in hs],
                         [(1, "Title", "title", 1), (2, "Sub", "sub", 3)])

    def test_fences_ignored(self) -> None:
        md = "```\n# no\n```\n~~~py\n# no\n~~~\n# yes\n````\n```\n# no\n````\n## after\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["yes", "after"])

    def test_unclosed_fence(self) -> None:
        self.assertEqual(extract_headings("```\n# no\n"), [])

    def test_duplicates(self) -> None:
        hs = extract_headings("# A\n# A\n# A\n# A-1\n")
        self.assertEqual([h.slug for h in hs], ["a", "a-1", "a-2", "a-1-1"])

    def test_non_headings(self) -> None:
        self.assertEqual(extract_headings("#nospace\n    # indented\n####### seven\n"), [])

    def test_empty_heading(self) -> None:
        hs = extract_headings("#\n")
        self.assertEqual((hs[0].text, hs[0].slug), ("", ""))

    def test_deterministic(self) -> None:
        md = "# A\n## B\n# A\n"
        self.assertEqual(extract_headings(md), extract_headings(md))

    def test_type_error(self) -> None:
        with self.assertRaises(TypeError):
            extract_headings(5)  # type: ignore[arg-type]


class TestToc(unittest.TestCase):
    def test_toc(self) -> None:
        self.assertEqual(build_toc("# A\n## B c\n"), "- [A](#a)\n  - [B c](#b-c)")

    def test_range(self) -> None:
        self.assertEqual(build_toc("# A\n## B\n### C\n", 2, 3), "- [B](#b)\n  - [C](#c)")

    def test_invalid_levels(self) -> None:
        for args in ((0, 6), (1, 7), (3, 2), (True, 2)):
            with self.assertRaises(ValueError):
                build_toc("# A", *args)


if __name__ == "__main__":
    unittest.main()
