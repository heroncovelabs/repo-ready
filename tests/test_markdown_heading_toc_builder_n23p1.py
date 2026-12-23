import unittest
from dataclasses import FrozenInstanceError

from repo_ready.markdown_heading_toc_builder_n23p1 import (
    Heading,
    extract_headings,
    github_slug,
    render_toc,
)


class TestGithubSlug(unittest.TestCase):
    def test_lowercases_and_hyphenates_spaces(self) -> None:
        self.assertEqual(github_slug("Hello World"), "hello-world")

    def test_drops_punctuation_keeps_hyphen_and_underscore(self) -> None:
        self.assertEqual(github_slug("Setup: Step_1 (v2.0) - done!"), "setup-step_1-v20---done")

    def test_keeps_unicode_letters(self) -> None:
        self.assertEqual(github_slug("Café Über"), "café-über")

    def test_empty_text_gives_empty_slug(self) -> None:
        self.assertEqual(github_slug(""), "")

    def test_non_string_raises(self) -> None:
        for bad in (None, 3, b"x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                github_slug(bad)  # type: ignore[arg-type]


class TestExtractHeadings(unittest.TestCase):
    def test_basic_headings_with_levels_and_lines(self) -> None:
        md = "# Title\n\ntext\n\n## Install guide\n### Sub-section\n"
        headings = extract_headings(md)
        self.assertEqual(
            headings,
            [
                Heading(level=1, text="Title", slug="title", line=1),
                Heading(level=2, text="Install guide", slug="install-guide", line=5),
                Heading(level=3, text="Sub-section", slug="sub-section", line=6),
            ],
        )

    def test_ignores_backtick_fenced_code(self) -> None:
        md = "# Real\n```\n# not a heading\n```\n## After\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["Real", "After"])
        self.assertEqual(extract_headings(md)[1].line, 5)

    def test_ignores_tilde_fence_with_info_string(self) -> None:
        md = "~~~python\n# hidden\n~~~\n# shown\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["shown"])

    def test_longer_closing_fence_required_to_match(self) -> None:
        md = "````\n```\n# still code\n````\n# out\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["out"])

    def test_closing_fence_must_use_same_character(self) -> None:
        md = "~~~\n# code\n```\n# more code\n~~~\n# out\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["out"])

    def test_unclosed_fence_runs_to_end(self) -> None:
        md = "# top\n```\n# hidden\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["top"])

    def test_backtick_in_info_string_is_not_a_fence(self) -> None:
        md = "```bad`info\n# heading\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["heading"])

    def test_indented_fence_of_four_spaces_is_not_a_fence(self) -> None:
        md = "    ```\n# heading\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["heading"])

    def test_hash_without_space_is_not_heading(self) -> None:
        self.assertEqual(extract_headings("#nospace\n#\n"), [Heading(1, "", "", 2)])

    def test_seven_hashes_is_not_heading(self) -> None:
        self.assertEqual(extract_headings("####### seven\n"), [])

    def test_up_to_three_leading_spaces_allowed(self) -> None:
        self.assertEqual(extract_headings("   ## indented\n")[0].level, 2)
        self.assertEqual(extract_headings("    ## code\n"), [])

    def test_closing_hashes_are_stripped(self) -> None:
        headings = extract_headings("## Usage ##\n### Keep#hash\n")
        self.assertEqual(headings[0].text, "Usage")
        self.assertEqual(headings[0].slug, "usage")
        self.assertEqual(headings[1].text, "Keep#hash")

    def test_empty_heading_text_has_empty_slug(self) -> None:
        (heading,) = extract_headings("# ##\n")
        self.assertEqual((heading.text, heading.slug), ("", ""))

    def test_duplicate_slugs_get_numeric_suffixes(self) -> None:
        md = "# Intro\n## Intro\n### Intro\n# Intro 1\n"
        self.assertEqual(
            [h.slug for h in extract_headings(md)],
            ["intro", "intro-1", "intro-2", "intro-1-1"],
        )

    def test_empty_and_heading_free_documents(self) -> None:
        self.assertEqual(extract_headings(""), [])
        self.assertEqual(extract_headings("just text\n\n- list\n"), [])

    def test_crlf_line_endings(self) -> None:
        headings = extract_headings("# A\r\n## B\r\n")
        self.assertEqual([(h.line, h.slug) for h in headings], [(1, "a"), (2, "b")])

    def test_is_deterministic(self) -> None:
        md = "# A\n## A\n```\n# x\n```\n"
        self.assertEqual(extract_headings(md), extract_headings(md))

    def test_non_string_raises(self) -> None:
        for bad in (None, 5, ["# a"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                extract_headings(bad)  # type: ignore[arg-type]

    def test_heading_is_frozen(self) -> None:
        (heading,) = extract_headings("# A\n")
        with self.assertRaises(FrozenInstanceError):
            heading.slug = "b"  # type: ignore[misc]


class TestRenderToc(unittest.TestCase):
    def test_nested_list_with_links(self) -> None:
        headings = extract_headings("# Title\n## Install Guide\n### Linux\n## Usage\n")
        self.assertEqual(
            render_toc(headings),
            "- [Title](#title)\n"
            "  - [Install Guide](#install-guide)\n"
            "    - [Linux](#linux)\n"
            "  - [Usage](#usage)\n",
        )

    def test_min_and_max_level_filter(self) -> None:
        headings = extract_headings("# A\n## B\n### C\n")
        self.assertEqual(
            render_toc(headings, min_level=2, max_level=2),
            "- [B](#b)\n",
        )

    def test_relative_indent_from_min_level(self) -> None:
        headings = extract_headings("## Top\n### Child\n")
        self.assertEqual(render_toc(headings, min_level=2), "- [Top](#top)\n  - [Child](#child)\n")

    def test_brackets_in_text_are_escaped(self) -> None:
        headings = extract_headings("# Array [0]\n")
        self.assertEqual(render_toc(headings), "- [Array \\[0\\]](#array-0)\n")

    def test_empty_when_nothing_in_range(self) -> None:
        self.assertEqual(render_toc([]), "")
        self.assertEqual(render_toc(extract_headings("# A\n"), min_level=2), "")

    def test_invalid_levels_raise(self) -> None:
        headings = extract_headings("# A\n")
        bad_pairs = [(0, 6), (1, 7), (True, 6), ("1", 6), (3, 2)]
        for low, high in bad_pairs:
            with self.subTest(low=low, high=high), self.assertRaises(ValueError):
                render_toc(headings, min_level=low, max_level=high)  # type: ignore[arg-type]

    def test_non_heading_items_raise(self) -> None:
        with self.assertRaises(ValueError):
            render_toc(["# A"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
