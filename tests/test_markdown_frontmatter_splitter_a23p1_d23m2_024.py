import dataclasses
import unittest

from repo_ready.markdown_frontmatter_splitter_a23p1_d23m2_024 import (
    FrontmatterResult,
    FrontmatterStatus,
    split_frontmatter,
)


class TestSplitFrontmatter(unittest.TestCase):
    def assert_not_present(self, text: str, status: FrontmatterStatus) -> None:
        self.assertEqual(split_frontmatter(text), FrontmatterResult(status, None, text, 1))

    def test_present(self) -> None:
        result = split_frontmatter("---\ntitle: A\ntags: [x]\n---\n# Body\n")
        self.assertEqual(result.status, FrontmatterStatus.PRESENT)
        self.assertEqual(result.frontmatter, "title: A\ntags: [x]\n")
        self.assertEqual(result.body, "# Body\n")
        self.assertEqual(result.body_line, 5)

    def test_empty_block_is_present(self) -> None:
        result = split_frontmatter("---\n---\nbody")
        self.assertEqual(result.status, FrontmatterStatus.PRESENT)
        self.assertEqual(result.frontmatter, "")
        self.assertEqual(result.body, "body")
        self.assertEqual(result.body_line, 3)

    def test_closing_fence_at_end_of_text(self) -> None:
        result = split_frontmatter("---\na: 1\n---")
        self.assertEqual(result.status, FrontmatterStatus.PRESENT)
        self.assertEqual(result.frontmatter, "a: 1\n")
        self.assertEqual(result.body, "")

    def test_only_first_closing_fence_is_used(self) -> None:
        result = split_frontmatter("---\na: 1\n---\n\n---\nmore\n---\n")
        self.assertEqual(result.frontmatter, "a: 1\n")
        self.assertEqual(result.body, "\n---\nmore\n---\n")

    def test_crlf_and_cr_endings_preserved(self) -> None:
        for newline in ("\r\n", "\r"):
            with self.subTest(newline=newline):
                text = newline.join(["---", "a: 1", "---", "x", "y"])
                result = split_frontmatter(text)
                self.assertEqual(result.frontmatter, "a: 1" + newline)
                self.assertEqual(result.body, "x" + newline + "y")
                self.assertEqual(result.body_line, 4)

    def test_other_unicode_separators_do_not_end_lines(self) -> None:
        for separator in ("\x0c", "\x85", "\u2028"):
            with self.subTest(separator=separator):
                self.assert_not_present(
                    f"---{separator}a: 1\n---\n", FrontmatterStatus.MISSING
                )
                self.assert_not_present(
                    f"---\na: 1{separator}---\n", FrontmatterStatus.UNCLOSED
                )

    def test_trailing_spaces_and_tabs_on_fences(self) -> None:
        result = split_frontmatter("--- \t\na: 1\n---  \nbody")
        self.assertEqual(result.status, FrontmatterStatus.PRESENT)
        self.assertEqual(result.body, "body")

    def test_leading_bom_is_ignored(self) -> None:
        result = split_frontmatter("\ufeff---\na: 1\n---\nbody")
        self.assertEqual(result.status, FrontmatterStatus.PRESENT)
        self.assertEqual(result.frontmatter, "a: 1\n")
        self.assertEqual(result.body, "body")

    def test_bom_kept_when_not_present(self) -> None:
        self.assert_not_present("\ufeff# Title\n", FrontmatterStatus.MISSING)
        self.assert_not_present("\ufeff---\na: 1\n", FrontmatterStatus.UNCLOSED)

    def test_missing(self) -> None:
        cases = (
            "",
            "# Title\n",
            "\n---\na: 1\n---\n",
            " ---\na: 1\n---\n",
            "----\na: 1\n---\n",
            "--- yaml\na: 1\n---\n",
            "--\n",
        )
        for text in cases:
            with self.subTest(text=text):
                self.assert_not_present(text, FrontmatterStatus.MISSING)

    def test_unclosed(self) -> None:
        cases = (
            "---",
            "---\n",
            "---\na: 1\n",
            "---\na: 1\n ---\n",
            "---\na: 1\n----\n",
            "---\na: 1\n...\n",
        )
        for text in cases:
            with self.subTest(text=text):
                self.assert_not_present(text, FrontmatterStatus.UNCLOSED)

    def test_non_string_raises(self) -> None:
        for value in (None, b"---\n---\n", 1):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    split_frontmatter(value)  # type: ignore[arg-type]

    def test_result_is_immutable(self) -> None:
        result = split_frontmatter("")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.body = "x"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
