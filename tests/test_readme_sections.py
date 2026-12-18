import unittest

from repo_ready.readme_sections import audit_readme_sections

GOOD = """# Project

## Installation

pip install x

## Usage

run it

## License

MIT
"""


class TestReadmeSections(unittest.TestCase):
    def test_good_readme_is_ok(self) -> None:
        result = audit_readme_sections(GOOD)
        self.assertTrue(result["ok"])
        self.assertEqual(result["heading_issues"], [])
        self.assertEqual(result["missing_sections"], [])
        self.assertTrue(result["code_blocks"]["balanced"])
        self.assertEqual(
            [h["text"] for h in result["headings"]],
            ["Project", "Installation", "Usage", "License"],
        )

    def test_empty_text_reports_all_missing(self) -> None:
        result = audit_readme_sections("")
        self.assertFalse(result["ok"])
        self.assertEqual(result["headings"], [])
        self.assertEqual(result["missing_sections"], ["install", "usage", "license"])

    def test_custom_required(self) -> None:
        result = audit_readme_sections("# A\n\n## Setup\n", required=("setup", "docker"))
        self.assertEqual(result["missing_sections"], ["docker"])
        self.assertFalse(result["ok"])

    def test_required_empty_tuple(self) -> None:
        result = audit_readme_sections("# A\n", required=())
        self.assertTrue(result["ok"])
        self.assertEqual(result["missing_sections"], [])

    def test_case_insensitive_match(self) -> None:
        result = audit_readme_sections("# A\n## USAGE\n## install\n## License\n")
        self.assertEqual(result["missing_sections"], [])

    def test_first_heading_not_h1(self) -> None:
        result = audit_readme_sections("## Install\n## Usage\n## License\n")
        self.assertFalse(result["ok"])
        self.assertEqual(result["heading_issues"][0]["line"], 1)
        self.assertIn("expected h1", result["heading_issues"][0]["message"])

    def test_skipped_level(self) -> None:
        result = audit_readme_sections("# A\n### Deep\n## Install\n## Usage\n## License\n")
        messages = [i["message"] for i in result["heading_issues"]]
        self.assertEqual(len(messages), 1)
        self.assertIn("skips from h1 to h3", messages[0])
        self.assertEqual(result["heading_issues"][0]["line"], 2)

    def test_going_back_up_is_fine(self) -> None:
        text = "# A\n## B\n### C\n## D\n# E\n"
        result = audit_readme_sections(text, required=())
        self.assertEqual(result["heading_issues"], [])

    def test_empty_heading_text(self) -> None:
        result = audit_readme_sections("# A\n##\n", required=())
        self.assertEqual(len(result["heading_issues"]), 1)
        self.assertEqual(result["heading_issues"][0]["message"], "empty heading text")

    def test_closing_hashes_stripped(self) -> None:
        result = audit_readme_sections("# Title ##\n## Usage ##\n", required=("usage",))
        self.assertEqual(result["headings"][0]["text"], "Title")
        self.assertEqual(result["headings"][1]["text"], "Usage")
        self.assertEqual(result["missing_sections"], [])

    def test_seven_hashes_is_not_heading(self) -> None:
        result = audit_readme_sections("# A\n####### Not\n", required=())
        self.assertEqual(len(result["headings"]), 1)

    def test_headings_inside_code_block_ignored(self) -> None:
        text = "# A\n\n```bash\n# install\n## usage\n```\n"
        result = audit_readme_sections(text)
        self.assertEqual(len(result["headings"]), 1)
        self.assertEqual(result["missing_sections"], ["install", "usage", "license"])
        self.assertTrue(result["code_blocks"]["balanced"])
        self.assertEqual(result["code_blocks"]["closed"], 1)

    def test_unclosed_backtick_fence(self) -> None:
        text = "# A\n\n```python\nprint(1)\n## Usage\n"
        result = audit_readme_sections(text, required=())
        self.assertFalse(result["code_blocks"]["balanced"])
        self.assertEqual(result["code_blocks"]["unclosed_line"], 3)
        self.assertFalse(result["ok"])
        self.assertEqual(len(result["headings"]), 1)

    def test_tilde_fence_closed_by_tilde(self) -> None:
        result = audit_readme_sections("# A\n~~~\ncode\n~~~\n", required=())
        self.assertTrue(result["code_blocks"]["balanced"])
        self.assertTrue(result["ok"])

    def test_mismatched_fence_char_does_not_close(self) -> None:
        result = audit_readme_sections("# A\n```\ncode\n~~~\n", required=())
        self.assertFalse(result["code_blocks"]["balanced"])
        self.assertEqual(result["code_blocks"]["unclosed_line"], 2)

    def test_shorter_closing_fence_does_not_close(self) -> None:
        result = audit_readme_sections("# A\n````\ncode\n```\n", required=())
        self.assertFalse(result["code_blocks"]["balanced"])

    def test_longer_closing_fence_closes(self) -> None:
        result = audit_readme_sections("# A\n```\ncode\n`````\n", required=())
        self.assertTrue(result["code_blocks"]["balanced"])

    def test_closing_fence_with_info_string_does_not_close(self) -> None:
        result = audit_readme_sections("# A\n```\ncode\n```python\n", required=())
        self.assertFalse(result["code_blocks"]["balanced"])

    def test_multiple_blocks_counted(self) -> None:
        text = "# A\n```\na\n```\n\n~~~\nb\n~~~\n"
        result = audit_readme_sections(text, required=())
        self.assertEqual(result["code_blocks"]["closed"], 2)
        self.assertTrue(result["code_blocks"]["balanced"])

    def test_inline_backticks_are_not_fences(self) -> None:
        result = audit_readme_sections("# A\n```code``` inline\n", required=())
        self.assertTrue(result["code_blocks"]["balanced"])
        self.assertEqual(result["code_blocks"]["closed"], 0)

    def test_indented_heading_allowed_up_to_three_spaces(self) -> None:
        result = audit_readme_sections("   # A\n", required=())
        self.assertEqual(len(result["headings"]), 1)
        result = audit_readme_sections("    # A\n", required=())
        self.assertEqual(len(result["headings"]), 0)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            audit_readme_sections(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
