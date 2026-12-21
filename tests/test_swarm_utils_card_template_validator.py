import json
import unittest

from repo_ready.swarm_utils_card_template_validator import (
    REQUIRED_SECTIONS,
    validate_card,
)

VALID = """# Graded card for a public repo

## Summary

Add a validator for card documents.

## Acceptance Criteria

- C1: Validator reports every missing section.
- C2: Output is deterministic and JSON friendly.

## Allowed Paths

- `src/repo_ready/example.py`
- tests/test_example.py

## Immutable Paths

- pyproject.toml

## Verification

pytest -q
"""


def replace(old: str, new: str) -> str:
    assert old in VALID
    return VALID.replace(old, new)


class TestValidateCard(unittest.TestCase):
    def test_valid_card(self) -> None:
        result = validate_card(VALID)
        self.assertEqual(result["errors"], [])
        self.assertTrue(result["valid"])
        self.assertEqual(result["sections"], list(REQUIRED_SECTIONS))
        self.assertEqual(len(result["criteria"]), 2)
        json.dumps(result)

    def test_deterministic(self) -> None:
        self.assertEqual(validate_card(VALID), validate_card(VALID))

    def test_non_string(self) -> None:
        for value in (None, 3, b"x", ["a"]):
            result = validate_card(value)
            self.assertFalse(result["valid"])
            self.assertEqual(result["errors"], ["card must be a string"])

    def test_empty(self) -> None:
        for value in ("", "  \n\n"):
            self.assertEqual(validate_card(value)["errors"], ["card is empty"])

    def test_missing_each_section(self) -> None:
        for name in REQUIRED_SECTIONS:
            text = VALID.replace(f"## {name}", f"## Other {name}")
            self.assertIn(f"missing section: {name}", validate_card(text)["errors"])

    def test_section_case_insensitive(self) -> None:
        self.assertTrue(validate_card(replace("## Summary", "## SUMMARY"))["valid"])

    def test_title_problems(self) -> None:
        text = replace("# Graded card for a public repo\n", "")
        self.assertIn("missing title heading", validate_card(text)["errors"])
        self.assertIn(
            "multiple title headings", validate_card(VALID + "\n# Again\n")["errors"]
        )

    def test_empty_section(self) -> None:
        text = replace("Add a validator for card documents.\n", "")
        self.assertIn("empty section: Summary", validate_card(text)["errors"])

    def test_duplicate_section(self) -> None:
        text = VALID + "\n## Summary\n\nMore.\n"
        self.assertIn("duplicate section: Summary", validate_card(text)["errors"])

    def test_vague_criterion(self) -> None:
        text = replace("- C2: Output is deterministic and JSON friendly.", "- C2: TBD")
        self.assertIn(
            "Acceptance Criteria: C2 is not concrete", validate_card(text)["errors"]
        )

    def test_short_unlabelled_criterion(self) -> None:
        text = replace("- C2: Output is deterministic and JSON friendly.", "- Works")
        self.assertIn(
            "Acceptance Criteria: item 2 is not concrete",
            validate_card(text)["errors"],
        )

    def test_duplicate_criterion_id(self) -> None:
        self.assertIn(
            "Acceptance Criteria: duplicate id C1",
            validate_card(replace("- C2:", "- C1:"))["errors"],
        )

    def test_no_criteria_items(self) -> None:
        text = replace(
            "- C1: Validator reports every missing section.\n"
            "- C2: Output is deterministic and JSON friendly.\n",
            "Just prose.\n",
        )
        self.assertIn(
            "Acceptance Criteria: no bullet or numbered items found",
            validate_card(text)["errors"],
        )

    def test_numbered_criteria(self) -> None:
        text = replace("- C1:", "1.").replace("- C2:", "2)")
        self.assertTrue(validate_card(text)["valid"])

    def test_bad_paths(self) -> None:
        for bad in ("/abs/file.py", "./file.py", "a\\b.py", "../x.py", "a/../b.py"):
            text = replace("- tests/test_example.py", f"- {bad}")
            errors = validate_card(text)["errors"]
            self.assertTrue(any("normalized relative path" in e for e in errors), bad)

    def test_duplicate_and_overlapping_paths(self) -> None:
        text = replace("- pyproject.toml", "- tests/test_example.py")
        self.assertIn(
            "path is both allowed and immutable: tests/test_example.py",
            validate_card(text)["errors"],
        )
        text = replace("- tests/test_example.py", "- `src/repo_ready/example.py`")
        self.assertIn(
            "Allowed Paths: duplicate path src/repo_ready/example.py",
            validate_card(text)["errors"],
        )

    def test_no_paths_listed(self) -> None:
        text = replace("- pyproject.toml", "nothing")
        self.assertIn("Immutable Paths: no paths listed", validate_card(text)["errors"])

    def test_fenced_headings_ignored(self) -> None:
        result = validate_card(replace("pytest -q", "```\n## Fake\n# Fake\n```"))
        self.assertTrue(result["valid"])
        self.assertNotIn("Fake", result["sections"])

    def test_bom_and_crlf(self) -> None:
        self.assertTrue(validate_card("\ufeff" + VALID.replace("\n", "\r\n"))["valid"])

    def test_errors_sorted(self) -> None:
        errors = validate_card("# T\n")["errors"]
        self.assertEqual(errors, sorted(errors))
        self.assertEqual(len(errors), len(REQUIRED_SECTIONS))


if __name__ == "__main__":
    unittest.main()
