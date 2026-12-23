import unittest

from repo_ready.markdown_heading_toc_builder_a23p1_d23m2_069 import (
    Heading,
    build_toc,
    extract_headings,
    github_slug,
)


def slugs(text: str) -> list[str]:
    return [heading.slug for heading in extract_headings(text)]


class TestGithubSlug(unittest.TestCase):
    def test_basic_rules(self) -> None:
        cases = {
            "Hello World": "hello-world",
            "What's new in v1.2?": "whats-new-in-v12",
            "A  -  B": "a-----b",
            "snake_case-and-kebab": "snake_case-and-kebab",
            "C++ & C#": "c--c",
            "Über Café 日本語": "über-café-日本語",
            "🎉 Party": "-party",
            "x² area": "x-area",
            "!!!": "",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(github_slug(source), expected)

    def test_inline_markdown(self) -> None:
        cases = {
            "The `__init__` method": "the-__init__-method",
            "`<T>` types": "t-types",
            "[Docs](https://example.com/a_(b)) here": "docs-here",
            "![logo](logo.png) Title": "-title",
            "[![ci](b.svg)](ci) Build": "-build",
            "**Bold** and _emphasis_": "bold-and-emphasis",
            "<em>Raw</em> HTML <!-- hidden -->": "raw-html-",
            "A &amp; B": "a--b",
            r"\_literal\_": "_literal_",
            "<https://example.com>": "httpsexamplecom",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(github_slug(source), expected)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            github_slug(None)  # type: ignore[arg-type]


class TestExtractHeadings(unittest.TestCase):
    def test_levels_text_and_lines(self) -> None:
        result = extract_headings("# One\n\n  ## Two ##\n###### Six\n####### no\n#no\n")
        self.assertEqual(
            result,
            [
                Heading(1, "One", 1, "one"),
                Heading(2, "Two", 3, "two"),
                Heading(6, "Six", 4, "six"),
            ],
        )

    def test_setext_headings(self) -> None:
        result = extract_headings("Title\n=====\n\nMulti\nline\n---\n")
        self.assertEqual(
            result,
            [Heading(1, "Title", 1, "title"), Heading(2, "Multi line", 4, "multi-line")],
        )

    def test_breaks_lists_quotes_and_tables_are_not_setext(self) -> None:
        text = "\n---\n- item\n---\n> quote\nlazy\n---\n| a |\n---\n* * *\n"
        self.assertEqual(extract_headings(text), [])

    def test_duplicates_and_collisions(self) -> None:
        text = "# A\n# A\n# A-1\n# A\n"
        self.assertEqual(slugs(text), ["a", "a-1", "a-1-1", "a-2"])

    def test_fenced_blocks_ignored(self) -> None:
        for text in (
            "```sh\n# no\n```\n# yes\n",
            "~~~\n```\n# no\n~~~\n# yes\n",
            "````\n```\n# no\n````\n# yes\n",
            "```\n``` python\n# no\n```\n# yes\n",
            "   ```\n# no\n   ```\n# yes\n",
            "- ```\n  # no\n  ```\n# yes\n",
            "1. a\n\n    ```\n    # no\n    ```\n# yes\n",
            "> ```\n> # no\n> ```\n# yes\n",
        ):
            with self.subTest(text=text):
                self.assertEqual(slugs(text), ["yes"])

    def test_unclosed_fence(self) -> None:
        self.assertEqual(slugs("# a\n```\n# no\n"), ["a"])

    def test_fence_ends_with_its_container(self) -> None:
        self.assertEqual(slugs("> ```\n> code\n\n# yes\n"), ["yes"])
        self.assertEqual(slugs("- ```\n  code\n# yes\n"), ["yes"])

    def test_inline_backticks_do_not_open_fence(self) -> None:
        self.assertEqual(slugs("```x``` inline\n\n# yes\n"), ["yes"])

    def test_indented_code_comments_and_front_matter_ignored(self) -> None:
        text = (
            "---\ntitle: x\n---\n    # no\n\n    no\n---\n"
            "<!--\n# no\n-->\n<!-- one line -->\n# yes\n"
        )
        self.assertEqual(extract_headings(text), [Heading(1, "yes", 12, "yes")])

    def test_line_endings_and_bom(self) -> None:
        self.assertEqual(slugs("\ufeff# A\r\n## B\r### C\n"), ["a", "b", "c"])

    def test_reference_links(self) -> None:
        text = "# [Guide][g] and [x][missing]\n\n[G]: https://example.com\n"
        self.assertEqual(slugs(text), ["guide-and-xmissing"])

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            extract_headings(b"# x")  # type: ignore[arg-type]


class TestBuildToc(unittest.TestCase):
    def test_nested_toc(self) -> None:
        self.assertEqual(
            build_toc("# A\n## B\n#### C\n## D\n# E\n"),
            "- [A](#a)\n  - [B](#b)\n    - [C](#c)\n  - [D](#d)\n- [E](#e)\n",
        )

    def test_deeper_first_heading_is_not_indented(self) -> None:
        self.assertEqual(build_toc("### A\n# B\n"), "- [A](#a)\n- [B](#b)\n")

    def test_level_filter_keeps_anchor_numbering(self) -> None:
        self.assertEqual(
            build_toc("# A\n## A\n### A\n", min_level=2, max_level=2),
            "- [A](#a-1)\n",
        )

    def test_labels_are_link_safe(self) -> None:
        self.assertEqual(
            build_toc("# [Docs](u) [beta] `a[0]`\n"),
            "- [Docs \\[beta\\] `a[0]`](#docs-beta-a0)\n",
        )
        self.assertEqual(build_toc("# end\\\n"), "- [end\\\\](#end)\n")

    def test_empty_results_and_entries(self) -> None:
        self.assertEqual(build_toc(""), "")
        self.assertEqual(build_toc("#\n"), "")
        self.assertEqual(build_toc("# !!!\n"), "")
        # Repeated empty anchors get a suffix, which makes them linkable.
        self.assertEqual(build_toc("# !!!\n# ???\n"), "- [???](#-1)\n")

    def test_deterministic(self) -> None:
        text = "# A\n## B\n## B\n"
        self.assertEqual(build_toc(text), build_toc(text))

    def test_invalid_levels(self) -> None:
        for low, high in ((0, 6), (1, 7), (3, 2)):
            with self.subTest(low=low, high=high), self.assertRaises(ValueError):
                build_toc("# A\n", min_level=low, max_level=high)


if __name__ == "__main__":
    unittest.main()
