import unittest
from dataclasses import FrozenInstanceError

from repo_ready.markdown_frontmatter_splitter_a23p1 import (
    STATUSES,
    FrontmatterSplit,
    split_frontmatter,
)


class TestPresentFrontmatter(unittest.TestCase):
    def test_basic_block_and_body(self) -> None:
        result = split_frontmatter("---\ntitle: x\n---\nbody\n")
        self.assertEqual(result, FrontmatterSplit("present", "title: x\n", "body\n"))
        self.assertTrue(result.has_frontmatter)

    def test_empty_frontmatter(self) -> None:
        result = split_frontmatter("---\n---\nbody")
        self.assertEqual(result, FrontmatterSplit("present", "", "body"))

    def test_closing_fence_at_end_of_file(self) -> None:
        result = split_frontmatter("---\na: 1\n---")
        self.assertEqual(result, FrontmatterSplit("present", "a: 1\n", ""))

    def test_only_first_closing_fence_ends_block(self) -> None:
        result = split_frontmatter("---\na\n---\nb\n---\nc")
        self.assertEqual(result.frontmatter, "a\n")
        self.assertEqual(result.body, "b\n---\nc")

    def test_crlf_line_endings_are_kept(self) -> None:
        result = split_frontmatter("---\r\na: 1\r\n---\r\nbody")
        self.assertEqual(result, FrontmatterSplit("present", "a: 1\r\n", "body"))

    def test_trailing_whitespace_on_fences_is_allowed(self) -> None:
        result = split_frontmatter("---  \na\n---\t\nx")
        self.assertEqual(result, FrontmatterSplit("present", "a\n", "x"))

    def test_blank_lines_and_fence_like_text_inside_block(self) -> None:
        result = split_frontmatter("---\n\nkey: '---'\n  ---\n---\n# Title\n")
        self.assertEqual(result.frontmatter, "\nkey: '---'\n  ---\n")
        self.assertEqual(result.body, "# Title\n")


class TestMissingFrontmatter(unittest.TestCase):
    def test_empty_text_is_missing(self) -> None:
        result = split_frontmatter("")
        self.assertEqual(result, FrontmatterSplit("missing", None, ""))
        self.assertFalse(result.has_frontmatter)

    def test_heading_first_is_missing(self) -> None:
        text = "# Title\n---\nnot frontmatter\n---\n"
        result = split_frontmatter(text)
        self.assertEqual(result, FrontmatterSplit("missing", None, text))

    def test_indented_fence_is_not_a_fence(self) -> None:
        text = " ---\na: 1\n---\n"
        self.assertEqual(split_frontmatter(text), FrontmatterSplit("missing", None, text))

    def test_longer_dash_run_is_not_a_fence(self) -> None:
        text = "----\na: 1\n----\nbody"
        self.assertEqual(split_frontmatter(text), FrontmatterSplit("missing", None, text))

    def test_fence_text_with_suffix_is_not_a_fence(self) -> None:
        text = "--- x\na: 1\n---\n"
        self.assertEqual(split_frontmatter(text).status, "missing")


class TestUnclosedFrontmatter(unittest.TestCase):
    def test_no_closing_fence(self) -> None:
        text = "---\ntitle: x\nbody\n"
        result = split_frontmatter(text)
        self.assertEqual(result, FrontmatterSplit("unclosed", None, text))
        self.assertFalse(result.has_frontmatter)

    def test_lone_opening_fence(self) -> None:
        self.assertEqual(split_frontmatter("---"), FrontmatterSplit("unclosed", None, "---"))

    def test_opening_fence_with_newline_only(self) -> None:
        self.assertEqual(split_frontmatter("---\n"), FrontmatterSplit("unclosed", None, "---\n"))

    def test_indented_closing_fence_does_not_close(self) -> None:
        text = "---\na: 1\n  ---\n"
        self.assertEqual(split_frontmatter(text).status, "unclosed")


class TestInvalidInput(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, b"---\na\n---\n", 1, ["---"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                split_frontmatter(bad)  # type: ignore[arg-type]


class TestResultObject(unittest.TestCase):
    def test_statuses_constant(self) -> None:
        self.assertEqual(STATUSES, ("present", "missing", "unclosed"))

    def test_result_is_frozen(self) -> None:
        result = split_frontmatter("a")
        with self.assertRaises(FrozenInstanceError):
            result.status = "present"  # type: ignore[misc]

    def test_deterministic(self) -> None:
        text = "---\nk: v\n---\nbody"
        self.assertEqual(split_frontmatter(text), split_frontmatter(text))


if __name__ == "__main__":
    unittest.main()
