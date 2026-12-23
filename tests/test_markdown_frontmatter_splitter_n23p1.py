import unittest
from dataclasses import FrozenInstanceError

from repo_ready.markdown_frontmatter_splitter_n23p1 import (
    FrontmatterSplit,
    split_frontmatter,
)


class TestPresentFrontmatter(unittest.TestCase):
    def test_splits_frontmatter_and_body(self) -> None:
        result = split_frontmatter("---\ntitle: x\n---\n# Hi\n")
        self.assertEqual(
            result,
            FrontmatterSplit(status="present", frontmatter="title: x\n", body="# Hi\n"),
        )

    def test_empty_block_gives_empty_frontmatter(self) -> None:
        result = split_frontmatter("---\n---\nbody")
        self.assertEqual(result.status, "present")
        self.assertEqual(result.frontmatter, "")
        self.assertEqual(result.body, "body")

    def test_closing_fence_without_trailing_newline(self) -> None:
        result = split_frontmatter("---\na: 1\n---")
        self.assertEqual(result.status, "present")
        self.assertEqual(result.frontmatter, "a: 1\n")
        self.assertEqual(result.body, "")

    def test_fence_allows_trailing_whitespace(self) -> None:
        result = split_frontmatter("---  \na: 1\n---\t\n")
        self.assertEqual(result.status, "present")
        self.assertEqual(result.frontmatter, "a: 1\n")
        self.assertEqual(result.body, "")

    def test_crlf_line_endings_are_preserved(self) -> None:
        result = split_frontmatter("---\r\na: 1\r\n---\r\nbody")
        self.assertEqual(result.status, "present")
        self.assertEqual(result.frontmatter, "a: 1\r\n")
        self.assertEqual(result.body, "body")

    def test_later_fence_like_lines_stay_in_body(self) -> None:
        result = split_frontmatter("---\na\n---\nx\n---\ny")
        self.assertEqual(result.status, "present")
        self.assertEqual(result.frontmatter, "a\n")
        self.assertEqual(result.body, "x\n---\ny")

    def test_only_first_closing_fence_is_used_for_frontmatter(self) -> None:
        result = split_frontmatter("---\nk: v\n---\n---\nmore: 1\n")
        self.assertEqual(result.frontmatter, "k: v\n")
        self.assertEqual(result.body, "---\nmore: 1\n")

    def test_dashes_inside_frontmatter_are_content_not_fences(self) -> None:
        result = split_frontmatter("---\n----\n--- x\na: 1\n---\nbody")
        self.assertEqual(result.status, "present")
        self.assertEqual(result.frontmatter, "----\n--- x\na: 1\n")
        self.assertEqual(result.body, "body")


class TestMissingFrontmatter(unittest.TestCase):
    def test_plain_markdown_is_missing(self) -> None:
        text = "# Title\n\nSome text.\n"
        self.assertEqual(
            split_frontmatter(text),
            FrontmatterSplit(status="missing", frontmatter=None, body=text),
        )

    def test_empty_text_is_missing(self) -> None:
        self.assertEqual(
            split_frontmatter(""),
            FrontmatterSplit(status="missing", frontmatter=None, body=""),
        )

    def test_blank_line_before_fence_is_missing(self) -> None:
        text = "\n---\na: 1\n---\n"
        result = split_frontmatter(text)
        self.assertEqual(result.status, "missing")
        self.assertIsNone(result.frontmatter)
        self.assertEqual(result.body, text)

    def test_fence_with_extra_text_is_not_a_fence(self) -> None:
        text = "--- x\na: 1\n---\n"
        result = split_frontmatter(text)
        self.assertEqual(result.status, "missing")
        self.assertEqual(result.body, text)

    def test_four_dashes_is_not_a_fence(self) -> None:
        text = "----\na: 1\n----\n"
        self.assertEqual(split_frontmatter(text).status, "missing")

    def test_ellipsis_closer_is_not_a_fence(self) -> None:
        text = "---\na: 1\n...\n"
        self.assertEqual(split_frontmatter(text).status, "unclosed")


class TestUnclosedFrontmatter(unittest.TestCase):
    def test_opening_fence_without_closing_is_unclosed(self) -> None:
        text = "---\ntitle: x\n# Body\n"
        self.assertEqual(
            split_frontmatter(text),
            FrontmatterSplit(status="unclosed", frontmatter=None, body=text),
        )

    def test_lone_opening_fence_is_unclosed(self) -> None:
        self.assertEqual(
            split_frontmatter("---"),
            FrontmatterSplit(status="unclosed", frontmatter=None, body="---"),
        )

    def test_opening_fence_with_newline_is_unclosed(self) -> None:
        result = split_frontmatter("---\n")
        self.assertEqual(result.status, "unclosed")
        self.assertIsNone(result.frontmatter)
        self.assertEqual(result.body, "---\n")

    def test_unclosed_is_distinct_from_missing(self) -> None:
        self.assertNotEqual(
            split_frontmatter("---\na: 1\n").status,
            split_frontmatter("a: 1\n").status,
        )


class TestInvalidInput(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, b"---\n---\n", 3, ["---"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                split_frontmatter(bad)  # type: ignore[arg-type]


class TestResultObject(unittest.TestCase):
    def test_result_is_frozen(self) -> None:
        result = split_frontmatter("a")
        with self.assertRaises(FrozenInstanceError):
            result.status = "present"  # type: ignore[misc]

    def test_deterministic(self) -> None:
        text = "---\na: 1\n---\nbody\n"
        self.assertEqual(split_frontmatter(text), split_frontmatter(text))


if __name__ == "__main__":
    unittest.main()
