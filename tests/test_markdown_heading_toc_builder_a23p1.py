import unittest

from repo_ready.markdown_heading_toc_builder_a23p1 import (
    Heading,
    build_toc,
    extract_headings,
    github_slug,
)

GUIDE = """# Title

## Install

### Linux

## Usage
"""


class TestGithubSlug(unittest.TestCase):
    def test_lowercases_and_hyphenates_spaces(self) -> None:
        self.assertEqual(github_slug("Hello World"), "hello-world")

    def test_removes_punctuation(self) -> None:
        self.assertEqual(github_slug("Hello, World!"), "hello-world")
        self.assertEqual(github_slug("Version 2.0 (beta)"), "version-20-beta")

    def test_each_space_becomes_a_hyphen(self) -> None:
        self.assertEqual(github_slug("Hello  World"), "hello--world")
        self.assertEqual(github_slug("a - b"), "a---b")

    def test_symbol_surrounded_by_spaces_leaves_double_hyphen(self) -> None:
        self.assertEqual(github_slug("C# & Rust"), "c--rust")

    def test_keeps_underscores_and_digits(self) -> None:
        self.assertEqual(github_slug("snake_case 3rd"), "snake_case-3rd")

    def test_keeps_unicode_letters(self) -> None:
        self.assertEqual(github_slug("Café Été"), "café-été")
        self.assertEqual(github_slug("中文 标题"), "中文-标题")

    def test_keeps_combining_marks(self) -> None:
        self.assertEqual(github_slug("Cafe\u0301 Menu"), "cafe\u0301-menu")

    def test_drops_emoji_and_tabs(self) -> None:
        self.assertEqual(github_slug("🚀 Launch"), "-launch")
        self.assertEqual(github_slug("a\tb"), "ab")

    def test_empty_text_gives_empty_slug(self) -> None:
        self.assertEqual(github_slug(""), "")
        self.assertEqual(github_slug("!!!"), "")

    def test_is_deterministic(self) -> None:
        self.assertEqual(github_slug("Same Input"), github_slug("Same Input"))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            github_slug(1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            github_slug(None)  # type: ignore[arg-type]


class TestExtractHeadings(unittest.TestCase):
    def test_extracts_levels_text_lines_and_slugs(self) -> None:
        headings = extract_headings(GUIDE)
        self.assertEqual(
            headings,
            [
                Heading(level=1, text="Title", line=1, slug="title"),
                Heading(level=2, text="Install", line=3, slug="install"),
                Heading(level=3, text="Linux", line=5, slug="linux"),
                Heading(level=2, text="Usage", line=7, slug="usage"),
            ],
        )

    def test_empty_document_has_no_headings(self) -> None:
        self.assertEqual(extract_headings(""), [])

    def test_document_without_headings(self) -> None:
        self.assertEqual(extract_headings("just text\n\n- a list\n"), [])

    def test_is_deterministic(self) -> None:
        self.assertEqual(extract_headings(GUIDE), extract_headings(GUIDE))

    def test_backtick_fence_hides_headings(self) -> None:
        md = "# Top\n\n```python\n# not a heading\n```\n\n## Real\n"
        headings = extract_headings(md)
        self.assertEqual([(h.level, h.text, h.line) for h in headings], [(1, "Top", 1), (2, "Real", 7)])

    def test_tilde_fence_hides_headings(self) -> None:
        md = "# Top\n~~~\n## hidden\n~~~\n## Shown\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["Top", "Shown"])

    def test_fence_closes_only_with_same_character(self) -> None:
        md = "```\n# x\n~~~\n# y\n```\n# z\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["z"])

    def test_closing_fence_must_be_at_least_as_long(self) -> None:
        md = "````\n# x\n```\n# y\n````\n# z\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["z"])

    def test_closing_fence_cannot_have_info_string(self) -> None:
        md = "```\n# A\n```js\n# B\n```\n# C\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["C"])

    def test_unclosed_fence_runs_to_end_of_document(self) -> None:
        md = "# A\n```\n# B\n## C\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["A"])

    def test_indented_fence_still_opens_a_block(self) -> None:
        md = "   ```\n# x\n   ```\n# y\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["y"])

    def test_backtick_line_with_backtick_in_info_is_not_a_fence(self) -> None:
        md = "```a`b\n# X\n"
        self.assertEqual([h.text for h in extract_headings(md)], ["X"])

    def test_four_space_indent_is_not_a_heading(self) -> None:
        self.assertEqual(extract_headings("    # not a heading\n"), [])

    def test_hash_without_space_is_not_a_heading(self) -> None:
        self.assertEqual(extract_headings("#hashtag\n#5\n"), [])

    def test_seven_hashes_is_not_a_heading(self) -> None:
        self.assertEqual(extract_headings("####### seven\n"), [])

    def test_leading_indent_up_to_three_spaces_is_allowed(self) -> None:
        headings = extract_headings("   ## Indented\n")
        self.assertEqual([(h.level, h.text) for h in headings], [(2, "Indented")])

    def test_empty_heading_has_empty_text_and_slug(self) -> None:
        headings = extract_headings("#\n")
        self.assertEqual(headings, [Heading(level=1, text="", line=1, slug="")])

    def test_strips_closing_hashes(self) -> None:
        headings = extract_headings("## Title ##\n# C# ##\n# Trailing#\n")
        self.assertEqual([h.text for h in headings], ["Title", "C#", "Trailing#"])
        self.assertEqual([h.slug for h in headings], ["title", "c", "trailing"])

    def test_slug_ignores_link_targets(self) -> None:
        headings = extract_headings("## [Docs](https://example.com) guide\n")
        self.assertEqual(headings[0].text, "[Docs](https://example.com) guide")
        self.assertEqual(headings[0].slug, "docs-guide")

    def test_slug_ignores_image_syntax(self) -> None:
        headings = extract_headings("# ![logo](a.png) Title\n")
        self.assertEqual(headings[0].slug, "logo-title")

    def test_duplicate_slugs_get_numeric_suffixes(self) -> None:
        md = "## Intro\n## Intro\n## Intro\n# Intro\n"
        self.assertEqual(
            [h.slug for h in extract_headings(md)],
            ["intro", "intro-1", "intro-2", "intro-3"],
        )

    def test_suffix_skips_slugs_already_taken(self) -> None:
        md = "## Foo\n## Foo 1\n## Foo\n"
        self.assertEqual(
            [h.slug for h in extract_headings(md)],
            ["foo", "foo-1", "foo-2"],
        )

    def test_crlf_and_cr_line_endings(self) -> None:
        headings = extract_headings("# A\r\n## B\r## C\n")
        self.assertEqual([(h.text, h.line) for h in headings], [("A", 1), ("B", 2), ("C", 3)])

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            extract_headings(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            extract_headings(b"# bytes")  # type: ignore[arg-type]


class TestBuildToc(unittest.TestCase):
    def test_full_nested_toc(self) -> None:
        expected = (
            "- [Title](#title)\n"
            "  - [Install](#install)\n"
            "    - [Linux](#linux)\n"
            "  - [Usage](#usage)\n"
        )
        self.assertEqual(build_toc(GUIDE), expected)

    def test_toc_ignores_fenced_headings(self) -> None:
        md = "# Real\n```\n## fake\n```\n## Next\n"
        self.assertEqual(
            build_toc(md),
            "- [Real](#real)\n  - [Next](#next)\n",
        )

    def test_level_filter_limits_output_and_reindents(self) -> None:
        self.assertEqual(
            build_toc(GUIDE, min_level=2, max_level=2),
            "- [Install](#install)\n- [Usage](#usage)\n",
        )

    def test_level_filter_keeps_anchors_from_full_document(self) -> None:
        md = "# A\n## A\n"
        self.assertEqual(build_toc(md, min_level=2), "- [A](#a-1)\n")

    def test_max_level_only(self) -> None:
        self.assertEqual(
            build_toc(GUIDE, max_level=2),
            "- [Title](#title)\n  - [Install](#install)\n  - [Usage](#usage)\n",
        )

    def test_brackets_in_heading_are_escaped_in_link_text(self) -> None:
        self.assertEqual(build_toc("## Array [x]\n"), "- [Array \\[x\\]](#array-x)\n")

    def test_link_text_uses_rendered_text(self) -> None:
        self.assertEqual(
            build_toc("## [Docs](https://example.com) guide\n"),
            "- [Docs guide](#docs-guide)\n",
        )

    def test_empty_document_gives_empty_string(self) -> None:
        self.assertEqual(build_toc(""), "")

    def test_no_headings_in_range_gives_empty_string(self) -> None:
        self.assertEqual(build_toc(GUIDE, min_level=4, max_level=6), "")

    def test_is_deterministic(self) -> None:
        self.assertEqual(build_toc(GUIDE), build_toc(GUIDE))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            build_toc(None)  # type: ignore[arg-type]

    def test_rejects_non_int_levels(self) -> None:
        with self.assertRaises(TypeError):
            build_toc(GUIDE, min_level="1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_toc(GUIDE, max_level=2.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_toc(GUIDE, min_level=True)  # type: ignore[arg-type]

    def test_rejects_levels_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            build_toc(GUIDE, min_level=0)
        with self.assertRaises(ValueError):
            build_toc(GUIDE, max_level=7)

    def test_rejects_inverted_range(self) -> None:
        with self.assertRaises(ValueError):
            build_toc(GUIDE, min_level=3, max_level=2)


if __name__ == "__main__":
    unittest.main()
