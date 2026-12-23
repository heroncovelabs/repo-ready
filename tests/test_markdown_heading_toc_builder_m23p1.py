import unittest

from repo_ready.markdown_heading_toc_builder_m23p1 import (
    Heading,
    build_toc,
    extract_headings,
    github_slug,
)

DOC = """# Project

Intro text.

## Install Guide

```bash
# not a heading
```

## Usage

### Options & flags

## Usage

~~~
## also not a heading
~~~

### Ünïcode Títle
"""


class TestGithubSlug(unittest.TestCase):
    def test_lowercases_and_hyphenates_spaces(self) -> None:
        self.assertEqual(github_slug("Hello World"), "hello-world")

    def test_drops_punctuation(self) -> None:
        self.assertEqual(github_slug("Options & flags!"), "options--flags")

    def test_keeps_hyphens_and_underscores(self) -> None:
        self.assertEqual(github_slug("snake_case-name"), "snake_case-name")

    def test_keeps_unicode_letters(self) -> None:
        self.assertEqual(github_slug("Ünïcode Títle"), "ünïcode-títle")

    def test_strips_surrounding_whitespace_before_hyphenating(self) -> None:
        self.assertEqual(github_slug("  Spaced  "), "spaced")

    def test_each_whitespace_becomes_one_hyphen(self) -> None:
        self.assertEqual(github_slug("a  b"), "a--b")

    def test_punctuation_only_gives_empty_slug(self) -> None:
        self.assertEqual(github_slug("!!!"), "")

    def test_empty_string(self) -> None:
        self.assertEqual(github_slug(""), "")

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            github_slug(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            github_slug(3)  # type: ignore[arg-type]


class TestExtractHeadings(unittest.TestCase):
    def test_extracts_headings_in_order(self) -> None:
        headings = extract_headings(DOC)
        self.assertEqual(
            [(h.level, h.text) for h in headings],
            [
                (1, "Project"),
                (2, "Install Guide"),
                (2, "Usage"),
                (3, "Options & flags"),
                (2, "Usage"),
                (3, "Ünïcode Títle"),
            ],
        )

    def test_line_numbers_are_one_based_source_lines(self) -> None:
        headings = extract_headings(DOC)
        self.assertEqual([h.line for h in headings], [1, 5, 11, 13, 15, 21])

    def test_fenced_code_lines_are_ignored(self) -> None:
        texts = [h.text for h in extract_headings(DOC)]
        self.assertNotIn("not a heading", texts)
        self.assertNotIn("also not a heading", texts)

    def test_duplicate_slugs_are_suffixed_in_order(self) -> None:
        slugs = [h.slug for h in extract_headings(DOC)]
        self.assertEqual(
            slugs,
            [
                "project",
                "install-guide",
                "usage",
                "options--flags",
                "usage-1",
                "ünïcode-títle",
            ],
        )

    def test_suffix_skips_slugs_already_taken(self) -> None:
        text = "# A\n\n# A\n\n# A-1\n\n# A\n"
        self.assertEqual(
            [h.slug for h in extract_headings(text)],
            ["a", "a-1", "a-1-1", "a-2"],
        )

    def test_empty_slugs_are_suffixed_too(self) -> None:
        text = "# !!!\n\n# ???\n"
        self.assertEqual([h.slug for h in extract_headings(text)], ["", "-1"])

    def test_closing_hashes_are_removed(self) -> None:
        headings = extract_headings("## Title ##\n### Keep#\n")
        self.assertEqual([h.text for h in headings], ["Title", "Keep#"])

    def test_empty_heading(self) -> None:
        headings = extract_headings("#\n\n## ##\n")
        self.assertEqual([(h.level, h.text, h.slug) for h in headings], [(1, "", ""), (2, "", "-1")])

    def test_up_to_three_leading_spaces_allowed(self) -> None:
        headings = extract_headings("   # Indented\n")
        self.assertEqual([h.text for h in headings], ["Indented"])

    def test_four_leading_spaces_is_not_a_heading(self) -> None:
        self.assertEqual(extract_headings("    # code\n"), [])

    def test_hash_without_space_is_not_a_heading(self) -> None:
        self.assertEqual(extract_headings("#NoSpace\n"), [])

    def test_seven_hashes_is_not_a_heading(self) -> None:
        self.assertEqual(extract_headings("####### Too deep\n"), [])

    def test_setext_headings_are_ignored(self) -> None:
        self.assertEqual(extract_headings("Title\n=====\n"), [])

    def test_unclosed_fence_hides_rest_of_document(self) -> None:
        self.assertEqual(extract_headings("```\n# hidden\n"), [])

    def test_fence_closes_only_with_same_character(self) -> None:
        text = "```\n# hidden\n~~~\n# still hidden\n```\n# shown\n"
        self.assertEqual([h.text for h in extract_headings(text)], ["shown"])

    def test_fence_closes_only_with_at_least_same_length(self) -> None:
        text = "````\n# hidden\n```\n# still hidden\n````\n# shown\n"
        self.assertEqual([h.text for h in extract_headings(text)], ["shown"])

    def test_closing_fence_with_info_string_does_not_close(self) -> None:
        text = "```\n# hidden\n```python\n# still hidden\n```\n# shown\n"
        self.assertEqual([h.text for h in extract_headings(text)], ["shown"])

    def test_backtick_info_string_cannot_open_fence(self) -> None:
        # A backtick fence whose info string contains a backtick is inline code, not a fence.
        self.assertEqual(
            [h.text for h in extract_headings("``` a`b\n# shown\n")],
            ["shown"],
        )

    def test_crlf_line_endings(self) -> None:
        headings = extract_headings("# One\r\n\r\n## Two\r\n")
        self.assertEqual([(h.text, h.line) for h in headings], [("One", 1), ("Two", 3)])

    def test_empty_document(self) -> None:
        self.assertEqual(extract_headings(""), [])

    def test_document_without_headings(self) -> None:
        self.assertEqual(extract_headings("just text\n\nmore text\n"), [])

    def test_returns_heading_instances(self) -> None:
        headings = extract_headings("## Hi\n")
        self.assertEqual(headings, [Heading(level=2, text="Hi", slug="hi", line=1)])

    def test_is_deterministic(self) -> None:
        self.assertEqual(extract_headings(DOC), extract_headings(DOC))

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            extract_headings(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            extract_headings(b"# bytes")  # type: ignore[arg-type]


class TestBuildToc(unittest.TestCase):
    def test_full_toc(self) -> None:
        self.assertEqual(
            build_toc("# Title\n\n## Setup\n\n### Details\n"),
            "- [Title](#title)\n  - [Setup](#setup)\n    - [Details](#details)\n",
        )

    def test_nesting_is_relative_to_min_level(self) -> None:
        text = "# Skip\n\n## Top\n\n### Child\n"
        self.assertEqual(
            build_toc(text, min_level=2),
            "- [Top](#top)\n  - [Child](#child)\n",
        )

    def test_max_level_filters_deeper_headings(self) -> None:
        text = "# Title\n\n## Setup\n\n### Details\n"
        self.assertEqual(
            build_toc(text, max_level=2),
            "- [Title](#title)\n  - [Setup](#setup)\n",
        )

    def test_min_equals_max_gives_flat_list(self) -> None:
        text = "## A\n\n### B\n\n## C\n"
        self.assertEqual(build_toc(text, min_level=2, max_level=2), "- [A](#a)\n- [C](#c)\n")

    def test_duplicate_headings_link_to_unique_anchors(self) -> None:
        self.assertEqual(
            build_toc("## Usage\n\n## Usage\n"),
            "  - [Usage](#usage)\n  - [Usage](#usage-1)\n",
        )

    def test_brackets_and_backslashes_in_text_are_escaped(self) -> None:
        self.assertEqual(
            build_toc("## Arr[0] \\ x\n"),
            "  - [Arr\\[0\\] \\\\ x](#arr0--x)\n",
        )

    def test_no_matching_headings_returns_empty_string(self) -> None:
        self.assertEqual(build_toc("plain text\n"), "")
        self.assertEqual(build_toc("# Only h1\n", min_level=2), "")

    def test_empty_document(self) -> None:
        self.assertEqual(build_toc(""), "")

    def test_fenced_headings_excluded(self) -> None:
        self.assertEqual(build_toc("```\n# no\n```\n## yes\n"), "  - [yes](#yes)\n")

    def test_is_deterministic(self) -> None:
        self.assertEqual(build_toc(DOC), build_toc(DOC))

    def test_levels_below_one_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_toc("# A\n", min_level=0)

    def test_levels_above_six_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_toc("# A\n", max_level=7)

    def test_min_greater_than_max_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_toc("# A\n", min_level=3, max_level=2)

    def test_non_int_level_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_toc("# A\n", min_level="1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_toc("# A\n", max_level=2.0)  # type: ignore[arg-type]

    def test_bool_level_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_toc("# A\n", min_level=True)  # type: ignore[arg-type]

    def test_non_string_document_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_toc(None)  # type: ignore[arg-type]
