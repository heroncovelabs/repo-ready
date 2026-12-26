import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.env_contract_checker_d25o6a_130 import (
    ANNOTATION_TYPES,
    ISSUE_KINDS,
    MASK,
    ContractIssue,
    ContractReport,
    check_env_contract,
    check_env_contract_file,
    is_sensitive,
    mask_value,
    parse_env_example,
    parse_env_example_file,
    render_report,
)

EXAMPLE = """\
# Service settings
PORT=8000 # type: int
DEBUG=false # type: bool optional
DATABASE_URL="postgres://db.internal:5432/app" # type: url
API_TOKEN= # type: secret
export NAME='Repo # Ready'
"""


def kinds(report: ContractReport) -> list[str]:
    return [issue.kind for issue in report.issues]


class TestSurface(unittest.TestCase):
    def test_exports_and_constants(self) -> None:
        self.assertEqual(ANNOTATION_TYPES, ("int", "bool", "url", "secret"))
        self.assertEqual(len(ISSUE_KINDS), len(set(ISSUE_KINDS)))
        self.assertEqual(MASK, "***")


class TestParsing(unittest.TestCase):
    def test_parses_values_annotations_and_requiredness(self) -> None:
        entries, issues = parse_env_example(EXAMPLE)
        self.assertEqual(issues, [])
        self.assertEqual(list(entries), ["PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "NAME"])
        self.assertEqual(entries["PORT"].example, "8000")
        self.assertEqual(entries["PORT"].annotation, "int")
        self.assertTrue(entries["PORT"].required)
        self.assertFalse(entries["DEBUG"].required)
        self.assertEqual(entries["DATABASE_URL"].example, "postgres://db.internal:5432/app")
        self.assertEqual(entries["API_TOKEN"].annotation, "secret")
        self.assertEqual(entries["API_TOKEN"].example, "")
        self.assertEqual(entries["NAME"].example, "Repo # Ready")
        self.assertIsNone(entries["NAME"].annotation)
        self.assertEqual(entries["NAME"].line, 6)

    def test_bom_crlf_and_blank_lines(self) -> None:
        entries, issues = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}\r\n\r\nA=1\r\n")
        self.assertEqual(issues, [])
        self.assertEqual(entries["A"].line, 3)

    def test_empty_template(self) -> None:
        entries, issues = parse_env_example("")
        self.assertEqual((entries, issues), ({}, []))

    def test_malformed_lines_reported(self) -> None:
        _, issues = parse_env_example("not valid\n1BAD=x\nQ=\"open\nT='a' b\nOK=1\n")
        self.assertEqual([i.kind for i in issues], ["malformed_line"] * 4)
        self.assertEqual([i.line for i in issues], [1, 2, 3, 4])
        self.assertEqual({i.variable for i in issues}, {""})

    def test_unknown_annotation_is_issue_and_untyped(self) -> None:
        entries, issues = parse_env_example("PORT=80 # type: integer\n")
        self.assertEqual([i.kind for i in issues], ["unknown_type"])
        self.assertEqual(issues[0].variable, "PORT")
        self.assertIsNone(entries["PORT"].annotation)

    def test_duplicate_key_first_wins(self) -> None:
        entries, issues = parse_env_example("PORT=80 # type: int\nPORT=abc\n")
        self.assertEqual([i.kind for i in issues], ["duplicate_key"])
        self.assertEqual(issues[0].line, 2)
        self.assertEqual(entries["PORT"].line, 1)
        self.assertEqual(entries["PORT"].example, "80")

    def test_hash_without_space_is_value(self) -> None:
        entries, _ = parse_env_example("PORT=80#http\n")
        self.assertEqual(entries["PORT"].example, "80#http")

    def test_non_string_template_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_has_no_issues(self) -> None:
        report = check_env_contract(
            EXAMPLE,
            {
                "PORT": "9000",
                "DATABASE_URL": "https://db.example.com",
                "API_TOKEN": "abc123",
                "NAME": "svc",
            },
        )
        self.assertEqual(report.issues, ())
        self.assertTrue(report.ok)
        self.assertEqual((report.documented, report.required), (5, 4))

    def test_optional_key_may_be_absent(self) -> None:
        report = check_env_contract("DEBUG=false # type: bool optional\n", {})
        self.assertTrue(report.ok)

    def test_empty_contract_and_candidate(self) -> None:
        report = check_env_contract("", {})
        self.assertEqual(report, ContractReport((), 0, 0))

    def test_extra_key_in_candidate_with_empty_template(self) -> None:
        report = check_env_contract("", {"A": "1"})
        self.assertEqual(kinds(report), ["extra_undocumented"])
        self.assertFalse(report.ok)


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        report = check_env_contract("PORT=80\nHOST=h\n", {"PORT": "80"})
        self.assertEqual(kinds(report), ["missing_required"])
        issue = report.issues[0]
        self.assertEqual((issue.variable, issue.line), ("HOST", 2))
        self.assertIsNone(issue.observed)

    def test_empty_required_value_counts_as_missing(self) -> None:
        report = check_env_contract("PORT=80\n", {"PORT": "   "})
        self.assertEqual(kinds(report), ["missing_required"])

    def test_missing_optional_key_is_not_reported(self) -> None:
        report = check_env_contract("LEVEL=info # optional\n", {})
        self.assertEqual(report.issues, ())

    def test_extra_undocumented_key_reported_with_value(self) -> None:
        report = check_env_contract("PORT=80\n", {"PORT": "80", "EXTRA": "x"})
        self.assertEqual(kinds(report), ["extra_undocumented"])
        issue = report.issues[0]
        self.assertEqual((issue.variable, issue.line, issue.observed), ("EXTRA", 0, "x"))

    def test_issue_order_is_by_kind_then_name(self) -> None:
        template = "B=1\nA=1\nN=x # type: int\n"
        report = check_env_contract(template, {"Z": "1", "N": "x", "C": "1"})
        self.assertEqual(
            [(i.kind, i.variable) for i in report.issues],
            [
                ("missing_required", "A"),
                ("missing_required", "B"),
                ("extra_undocumented", "C"),
                ("extra_undocumented", "Z"),
                ("type_mismatch", "N"),
            ],
        )


class TestTypeErrors(unittest.TestCase):
    def check(self, annotation: str, value: str) -> list[str]:
        return kinds(check_env_contract(f"V=1 # type: {annotation}\n", {"V": value}))

    def test_valid_values_per_type(self) -> None:
        cases = [
            ("int", "-42"),
            ("int", "+7"),
            ("bool", "YES"),
            ("bool", "0"),
            ("url", "https://example.com/x"),
            ("secret", "anything"),
        ]
        for annotation, value in cases:
            with self.subTest(annotation=annotation, value=value):
                self.assertEqual(self.check(annotation, value), [])

    def test_invalid_values_per_type(self) -> None:
        cases = [
            ("int", "4.2"),
            ("int", "eighty"),
            ("bool", "maybe"),
            ("url", "localhost"),
            ("url", "://nohost"),
        ]
        for annotation, value in cases:
            with self.subTest(annotation=annotation, value=value):
                self.assertEqual(self.check(annotation, value), ["type_mismatch"])

    def test_unannotated_key_is_not_type_checked(self) -> None:
        report = check_env_contract("NAME=x\n", {"NAME": "anything at all"})
        self.assertTrue(report.ok)

    def test_type_mismatch_reports_line_and_message(self) -> None:
        report = check_env_contract("PORT=80 # type: int\n", {"PORT": "abc"})
        issue = report.issues[0]
        self.assertEqual((issue.kind, issue.variable, issue.line), ("type_mismatch", "PORT", 1))
        self.assertEqual(issue.message, "PORT is not a valid int")
        self.assertEqual(issue.observed, "abc")


class TestSecretMasking(unittest.TestCase):
    RAW = "hunter2-do-not-show"

    def test_plain_extra_value_is_shown(self) -> None:
        report = check_env_contract("", {"SESSION": "visible"})
        self.assertEqual(report.issues[0].observed, "visible")

    def test_sensitive_name_masked_in_extra_issue(self) -> None:
        report = check_env_contract("", {"DB_PASSWORD": self.RAW})
        issue = report.issues[0]
        self.assertEqual(issue.observed, MASK)
        self.assertNotIn(self.RAW, render_report(report))

    def test_sensitive_name_masked_in_type_mismatch(self) -> None:
        report = check_env_contract("API_TOKEN_URL=x # type: url\n", {"API_TOKEN_URL": self.RAW})
        self.assertEqual(kinds(report), ["type_mismatch"])
        self.assertEqual(report.issues[0].observed, MASK)
        self.assertNotIn(self.RAW, render_report(report))

    def test_secret_annotation_masks_any_name(self) -> None:
        self.assertTrue(is_sensitive("PLAIN", "secret"))
        self.assertEqual(mask_value("PLAIN", self.RAW, "secret"), MASK)
        self.assertEqual(mask_value("PLAIN", self.RAW), self.RAW)

    def test_sensitive_name_markers(self) -> None:
        for name in ["client_secret", "GITHUB_TOKEN", "db_passwd", "PRIVATE_KEY", "AWS_CREDENTIAL", "STRIPE_API_KEY"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))
        self.assertFalse(is_sensitive("PORT"))

    def test_secret_value_never_in_rendered_output(self) -> None:
        template = "API_TOKEN= # type: secret\nPORT=80 # type: int\n"
        report = check_env_contract(template, {"API_TOKEN": self.RAW, "PORT": "80", "EXTRA_SECRET": self.RAW})
        text = render_report(report)
        self.assertNotIn(self.RAW, text)
        self.assertIn(MASK, text)

    def test_non_sensitive_value_is_shown(self) -> None:
        report = check_env_contract("PORT=80 # type: int\n", {"PORT": "abc"})
        self.assertIn("observed=abc", render_report(report))


class TestRenderAndValidation(unittest.TestCase):
    def test_render_empty_report(self) -> None:
        text = render_report(check_env_contract("", {}))
        self.assertEqual(text, "documented=0 required=0 issues=0\n")

    def test_render_issue_lines(self) -> None:
        report = check_env_contract("HOST=h\n", {"OTHER": "1"})
        self.assertEqual(
            render_report(report),
            "documented=1 required=1 issues=2\n"
            "[missing_required] HOST (line 1): HOST is required by .env.example but is missing or empty\n"
            "[extra_undocumented] OTHER (candidate): OTHER is set but not documented in .env.example observed=1\n",
        )

    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]

    def test_candidate_keys_and_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("", {1: "x"})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]

    def test_template_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(None, {})  # type: ignore[arg-type]

    def test_issue_record_is_frozen(self) -> None:
        issue = ContractIssue("missing_required", "A", 1, "m")
        with self.assertRaises(FrozenInstanceError):
            issue.kind = "x"  # type: ignore[misc]


class TestFileEntryPoints(unittest.TestCase):
    def write_example(self, directory: str, text: str) -> str:
        path = os.path.join(directory, ".env.example")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path

    def test_parse_file_reads_template(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_example(directory, "PORT=80 # type: int\nAPI_TOKEN= # type: secret\n")
            entries, issues = parse_env_example_file(path)
        self.assertEqual(issues, [])
        self.assertEqual(list(entries), ["PORT", "API_TOKEN"])
        self.assertEqual(entries["PORT"].annotation, "int")

    def test_check_file_reports_missing_and_type_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_example(directory, "PORT=80 # type: int\nHOST=h\n")
            report = check_env_contract_file(path, {"PORT": "abc"})
        self.assertEqual(kinds(report), ["missing_required", "type_mismatch"])
        self.assertEqual(report.issues[0].variable, "HOST")
        self.assertEqual(report.issues[1].observed, "abc")

    def test_file_path_must_be_a_path(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_env_contract_file(None, {})  # type: ignore[arg-type]

    def test_missing_file_raises_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(OSError):
                check_env_contract_file(os.path.join(directory, "absent"), {})


if __name__ == "__main__":
    unittest.main()
