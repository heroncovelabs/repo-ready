import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.ops_tools_runbook_step_validator import (
    ERROR,
    REQUIRED_SECTIONS,
    WARNING,
    RunbookParseError,
    detect_format,
    parse_runbook,
    render_markdown,
    validate_runbook,
    validate_runbook_file,
    validate_runbook_text,
)

VALID_YAML = """\
---
# Release runbook for a Graded delivery
name: Mirror private repo release to public repo
description: "Publish a Graded release tag"
prechecks:
  - id: tag-exists
    action: Confirm the private repo release tag exists
    command: git tag --list v1.2.0  # exact tag only
steps:
- id: push-tag
  action: Push the tag to the public repo
verification:
  - action: 'Check the public repo shows the tag'
    expect: tag v1.2.0 is listed
rollback:
  - Delete the tag from the public repo
"""


def valid_document() -> dict:
    return {
        "name": "Mirror private repo release to public repo",
        "prechecks": [{"id": "tag-exists", "action": "Confirm the private repo release tag exists"}],
        "steps": [{"id": "push-tag", "action": "Push the tag to the public repo"}],
        "verification": [{"action": "Check the public repo shows the tag", "expect": "tag is listed"}],
        "rollback": ["Delete the tag from the public repo"],
    }


def codes(report) -> list[tuple[str, str, str]]:
    return [(f.severity, f.code, f.path) for f in report.findings]


class DetectFormatTest(unittest.TestCase):
    def test_known_suffixes(self) -> None:
        self.assertEqual(detect_format("ops/release.json"), "json")
        self.assertEqual(detect_format("ops/release.YAML"), "yaml")
        self.assertEqual(detect_format(Path("release.yml")), "yaml")

    def test_rejects_unknown_suffix(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported runbook file type"):
            detect_format("release.toml")
        with self.assertRaisesRegex(ValueError, "none"):
            detect_format("RUNBOOK")


class ParseYamlTest(unittest.TestCase):
    def test_parses_valid_runbook(self) -> None:
        document = parse_runbook(VALID_YAML, "yaml")
        self.assertEqual(
            document,
            {
                "name": "Mirror private repo release to public repo",
                "description": "Publish a Graded release tag",
                "prechecks": [
                    {
                        "id": "tag-exists",
                        "action": "Confirm the private repo release tag exists",
                        "command": "git tag --list v1.2.0",
                    }
                ],
                "steps": [{"id": "push-tag", "action": "Push the tag to the public repo"}],
                "verification": [{"action": "Check the public repo shows the tag", "expect": "tag v1.2.0 is listed"}],
                "rollback": ["Delete the tag from the public repo"],
            },
        )

    def test_scalars(self) -> None:
        text = "a: true\nb: ~\nc: 42\nd: '#not a comment'\ne: []\nf: {}\ng: 'it''s'\nh: x#y\n"
        self.assertEqual(
            parse_runbook(text, "yaml"),
            {"a": True, "b": None, "c": 42, "d": "#not a comment", "e": [], "f": {}, "g": "it's", "h": "x#y"},
        )

    def test_empty_key_and_nested_item(self) -> None:
        text = "steps:\nrollback:\n  -\n    action: undo\n"
        self.assertEqual(parse_runbook(text, "yaml"), {"steps": None, "rollback": [{"action": "undo"}]})

    def test_blank_document_is_none(self) -> None:
        self.assertIsNone(parse_runbook("# only a comment\n\n", "yaml"))

    def test_rejects_bad_indentation(self) -> None:
        with self.assertRaisesRegex(RunbookParseError, "line 2: unexpected indentation"):
            parse_runbook("name: a\n    steps: b\n", "yaml")

    def test_rejects_tabs(self) -> None:
        with self.assertRaisesRegex(RunbookParseError, "tabs"):
            parse_runbook("name: a\n\tsteps: b\n", "yaml")

    def test_rejects_duplicate_key(self) -> None:
        with self.assertRaisesRegex(RunbookParseError, "duplicate key 'name'"):
            parse_runbook("name: a\nname: b\n", "yaml")

    def test_rejects_non_mapping_line(self) -> None:
        with self.assertRaisesRegex(RunbookParseError, "expected 'key: value'"):
            parse_runbook("name: a\njust text\n", "yaml")

    def test_rejects_unsupported_syntax(self) -> None:
        for raw in ("[a, b]", "|", "&anchor", "*alias"):
            with self.subTest(raw=raw), self.assertRaisesRegex(RunbookParseError, "unsupported YAML syntax"):
                parse_runbook(f"steps: {raw}\n", "yaml")

    def test_rejects_bad_quotes(self) -> None:
        with self.assertRaisesRegex(RunbookParseError, "double-quoted"):
            parse_runbook('name: "open\n', "yaml")
        with self.assertRaisesRegex(RunbookParseError, "single-quoted"):
            parse_runbook("name: 'open\n", "yaml")


class ParseJsonTest(unittest.TestCase):
    def test_parses_json(self) -> None:
        self.assertEqual(parse_runbook(json.dumps(valid_document()), "json"), valid_document())

    def test_rejects_invalid_json(self) -> None:
        with self.assertRaisesRegex(RunbookParseError, "invalid JSON at line 1"):
            parse_runbook("{", "json")

    def test_rejects_duplicate_keys(self) -> None:
        with self.assertRaisesRegex(RunbookParseError, "duplicate key"):
            parse_runbook('{"name": "a", "name": "b"}', "json")

    def test_rejects_non_finite_numbers(self) -> None:
        with self.assertRaisesRegex(RunbookParseError, "NaN"):
            parse_runbook('{"name": NaN}', "json")

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            parse_runbook(b"{}", "json")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "fmt must be"):
            parse_runbook("{}", "toml")


class ValidateRunbookTest(unittest.TestCase):
    def test_valid_runbook_has_no_findings(self) -> None:
        report = validate_runbook(valid_document(), "release.json")
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.step_counts, tuple((section, 1) for section in REQUIRED_SECTIONS))

    def test_non_mapping_document(self) -> None:
        for document in (None, [], "text", 3):
            with self.subTest(document=document):
                report = validate_runbook(document)
                self.assertFalse(report.ok)
                self.assertEqual(codes(report), [(ERROR, "invalid-document", "$")])

    def test_missing_name_and_sections(self) -> None:
        report = validate_runbook({"name": "  "})
        self.assertEqual(
            codes(report),
            [
                (ERROR, "missing-name", "name"),
                (ERROR, "missing-section", "prechecks"),
                (ERROR, "missing-section", "steps"),
                (ERROR, "missing-section", "verification"),
                (ERROR, "missing-section", "rollback"),
            ],
        )

    def test_empty_and_invalid_sections(self) -> None:
        document = valid_document()
        document["prechecks"] = []
        document["rollback"] = "undo everything"
        report = validate_runbook(document)
        self.assertEqual(
            codes(report), [(ERROR, "empty-section", "prechecks"), (ERROR, "invalid-section", "rollback")]
        )
        self.assertEqual(dict(report.step_counts)["rollback"], 0)

    def test_step_errors(self) -> None:
        document = valid_document()
        document["steps"] = [" ", 7, {"command": "make deploy"}, {"action": "deploy", "expect": ""}]
        report = validate_runbook(document)
        self.assertEqual(
            codes(report),
            [
                (ERROR, "empty-step", "steps[0]"),
                (ERROR, "invalid-step", "steps[1]"),
                (ERROR, "missing-action", "steps[2].action"),
                (ERROR, "invalid-step-field", "steps[3].expect"),
            ],
        )
        self.assertIn("got int", report.findings[1].message)

    def test_duplicate_step_id_across_sections(self) -> None:
        document = valid_document()
        document["rollback"] = [{"id": "push-tag", "action": "Delete the tag"}]
        report = validate_runbook(document)
        self.assertEqual(codes(report), [(ERROR, "duplicate-step-id", "rollback[0].id")])
        self.assertIn("steps[0]", report.findings[0].message)

    def test_warnings_do_not_fail(self) -> None:
        document = valid_document()
        document["owner"] = "release crew"
        document["verification"] = ["Check the public repo", {"action": "Check CI", "retries": 2}]
        report = validate_runbook(document)
        self.assertTrue(report.ok)
        self.assertEqual(
            codes(report),
            [
                (WARNING, "unknown-key", "owner"),
                (WARNING, "missing-expect", "verification[0]"),
                (WARNING, "unknown-step-key", "verification[1].retries"),
                (WARNING, "missing-expect", "verification[1]"),
            ],
        )
        self.assertEqual(len(report.warnings), 4)
        self.assertEqual(report.errors, ())

    def test_invalid_description(self) -> None:
        document = valid_document()
        document["description"] = ["not", "text"]
        self.assertEqual(codes(validate_runbook(document)), [(ERROR, "invalid-description", "description")])

    def test_is_deterministic(self) -> None:
        document = {"zeta": 1, "alpha": 2, "steps": [{"action": "x", "b": 1, "a": 2}]}
        first = validate_runbook(document)
        self.assertEqual(first, validate_runbook(dict(reversed(list(document.items())))))
        self.assertEqual([f.path for f in first.warnings], ["alpha", "zeta", "steps[0].a", "steps[0].b"])

    def test_to_dict(self) -> None:
        report = validate_runbook({"name": "Graded check"}, "graded.yml")
        data = report.to_dict()
        self.assertEqual(data["source"], "graded.yml")
        self.assertFalse(data["ok"])
        self.assertEqual(data["step_counts"], {section: 0 for section in REQUIRED_SECTIONS})
        self.assertEqual(
            data["findings"][0],
            {
                "severity": ERROR,
                "code": "missing-section",
                "path": "prechecks",
                "message": "runbook needs a prechecks section",
            },
        )
        json.dumps(data)


class ValidateTextAndFileTest(unittest.TestCase):
    def test_yaml_text(self) -> None:
        report = validate_runbook_text(VALID_YAML, "release.yaml")
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())

    def test_explicit_format_overrides_suffix(self) -> None:
        report = validate_runbook_text(json.dumps(valid_document()), "runbook.txt", fmt="json")
        self.assertTrue(report.ok)

    def test_parse_error_becomes_finding(self) -> None:
        report = validate_runbook_text("name: a\nname: b\n", "release.yml")
        self.assertFalse(report.ok)
        self.assertEqual(codes(report), [(ERROR, "parse-error", "$")])
        self.assertIn("duplicate key", report.findings[0].message)

    def test_empty_yaml_is_invalid_document(self) -> None:
        report = validate_runbook_text("", "release.yml")
        self.assertEqual(codes(report), [(ERROR, "invalid-document", "$")])

    def test_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp, "release.json")
            good.write_text(json.dumps(valid_document()), encoding="utf-8")
            binary = Path(tmp, "broken.yml")
            binary.write_bytes(b"name: \xff\n")
            self.assertTrue(validate_runbook_file(good).ok)
            report = validate_runbook_file(binary)
            self.assertEqual(report.source, str(binary))
            self.assertEqual(codes(report), [(ERROR, "parse-error", "$")])
            with self.assertRaises(FileNotFoundError):
                validate_runbook_file(Path(tmp, "missing.yaml"))
            with self.assertRaises(ValueError):
                validate_runbook_file(Path(tmp, "release.ini"))


class RenderMarkdownTest(unittest.TestCase):
    def test_renders_reports(self) -> None:
        good = validate_runbook(valid_document(), "public-repo.json")
        bad = validate_runbook({"name": "Private repo sync"}, "private-repo.yml")
        text = render_markdown([good, bad])
        self.assertTrue(text.startswith("# Runbook step validation\n"))
        self.assertIn("## public-repo.json - PASS", text)
        self.assertIn("Steps - prechecks: 1, steps: 1, verification: 1, rollback: 1", text)
        self.assertIn("## private-repo.yml - FAIL", text)
        self.assertIn("- **error** `missing-section` at `rollback`: runbook needs a rollback section", text)
        self.assertTrue(text.endswith("-- The Ormas team\n"))

    def test_renders_empty_list(self) -> None:
        self.assertEqual(render_markdown([]), "# Runbook step validation\n\n-- The Ormas team\n")


if __name__ == "__main__":
    unittest.main()
