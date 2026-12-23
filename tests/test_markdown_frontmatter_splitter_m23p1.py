import unittest
from dataclasses import FrozenInstanceError

from repo_ready.markdown_frontmatter_splitter_m23p1 import (
    STATUSES,
    FrontmatterSplit,
    split_frontmatter,
)


class TestPresentFrontmatter(unittest.TestCase):
    def test_basic_block_and_body(self) -> None:
        result = split_frontmatter("---\ntitle: x\n---\n# Body\n")
        self.assertEqual(
            result,
            FrontmatterSplit(status="present", frontmatter="title: x\n", body="# Body\n"),
        )

    def test_empty_frontmatter_block(self) -> None:
        result = split_frontmatter("---\n---\nbody")
        self.assertEqual(result, FrontmatterSplit("present", "", "body"))

    def test_closing_fence_at_end_without_newline(self) -> None:
        result = split_frontmatter("---\na: 1\n---")
        self.assertEqual(result, FrontmatterSplit("present", "a: 1\n", ""))

    def test_multiline_frontmatter_preserved(self) -> None:
        result = split_frontmatter("---\na: 1\nlist:\n  - x\n  - y\n---\n")
        self.assertEqual(result.frontmatter, "a: 1\nlist:\n  - x\n  - y\n")

    def test_only_first_closing_fence_is_used(self) -> None:
        result = split_frontmatter("---\na\n---\nb\n---\n")
        self.assertEqual(result, FrontmatterSplit("present", "a\n", "b\n---\n"))

    def test_crlf_line_endings(self) -> None:
        result = split_frontmatter("---\r\ntitle: x\r\n---\r\nbody")
        self.assertEqual(result, FrontmatterSplit("present", "title: x\r\n", "body"))

    def test_trailing_spaces_and_tabs_on_fences(self) -> None:
        result = split_frontmatter("--- \t\na: 1\n---  \nbody\n")
        self.assertEqual(result, FrontmatterSplit("present", "a: 1\n", "body\n"))

    def test_dashes_inside_frontmatter_are_not_fences(self) -> None:
        result = split_frontmatter("---\na: ---\n----\n---\nbody")
        self.assertEqual(result, FrontmatterSplit("present", "a: ---\n----\n", "body"))

    def test_body_may_contain_fences_and_blank_lines(self) -> None:
        result = split_frontmatter("---\nk: v\n---\n\n---\n\ntext")
        self.assertEqual(result.body, "\n---\n\ntext")


class TestMissingFrontmatter(unittest.TestCase):
    def test_empty_text_is_missing(self) -> None:
        self.assertEqual(split_frontmatter(""), FrontmatterSplit("missing", None, ""))

    def test_plain_markdown_is_missing(self) -> None:
        text = "# Title\n\nSome text.\n"
        self.assertEqual(split_frontmatter(text), FrontmatterSplit("missing", None, text))

    def test_fence_not_on_first_line_is_missing(self) -> None:
        text = "# Title\n---\na: 1\n---\n"
        result = split_frontmatter(text)
        self.assertEqual(result.status, "missing")
        self.assertIsNone(result.frontmatter)
        self.assertEqual(result.body, text)

    def test_leading_blank_line_is_missing(self) -> None:
        text = "\n---\na: 1\n---\n"
        self.assertEqual(split_frontmatter(text).status, "missing")

    def test_indented_fence_is_not_a_fence(self) -> None:
        text = " ---\na: 1\n---\nbody"
        self.assertEqual(split_frontmatter(text), FrontmatterSplit("missing", None, text))

    def test_four_dashes_is_not_a_fence(self) -> None:
        text = "----\na: 1\n----\nbody"
        self.assertEqual(split_frontmatter(text).status, "missing")

    def test_fence_with_trailing_text_is_not_a_fence(self) -> None:
        text = "--- yaml\na: 1\n---\n"
        self.assertEqual(split_frontmatter(text).status, "missing")


class TestUnclosedFrontmatter(unittest.TestCase):
    def test_open_fence_without_close(self) -> None:
        text = "---\ntitle: x\n"
        self.assertEqual(split_frontmatter(text), FrontmatterSplit("unclosed", None, text))

    def test_fence_only_with_newline(self) -> None:
        self.assertEqual(split_frontmatter("---\n"), FrontmatterSplit("unclosed", None, "---\n"))

    def test_fence_only_without_newline(self) -> None:
        self.assertEqual(split_frontmatter("---"), FrontmatterSplit("unclosed", None, "---"))

    def test_near_miss_closing_fence_is_unclosed(self) -> None:
        text = "---\na: 1\n----\n  ---\n--- x\n"
        self.assertEqual(split_frontmatter(text).status, "unclosed")

    def test_unclosed_keeps_full_text_as_body(self) -> None:
        text = "---\na: 1\n\n# Heading\n"
        self.assertEqual(split_frontmatter(text).body, text)


class TestInvalidInput(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, b"---\n---\n", 1, ["---"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                split_frontmatter(bad)  # type: ignore[arg-type]


class TestResultShape(unittest.TestCase):
    def test_statuses_constant(self) -> None:
        self.assertEqual(STATUSES, ("present", "missing", "unclosed"))

    def test_result_is_frozen(self) -> None:
        result = split_frontmatter("body")
        with self.assertRaises(FrozenInstanceError):
            result.status = "present"  # type: ignore[misc]

    def test_deterministic(self) -> None:
        text = "---\na: 1\n---\nbody"
        self.assertEqual(split_frontmatter(text), split_frontmatter(text))


if __name__ == "__main__":
    unittest.main()
