import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d25o5_081 import (
    ANNOTATIONS,
    DUPLICATE_KEY,
    EXTRA_UNDOCUMENTED,
    KINDS,
    MALFORMED_LINE,
    MASK,
    MISSING_REQUIRED,
    TYPE_MISMATCH,
    CheckReport,
    check_env_contract,
    check_env_contract_file,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    read_env_example,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app # type: url
PORT=8000 # type: int
DEBUG=false # type: bool
export API_TOKEN="abc # def" # type: secret
LOG_LEVEL=info # optional
"""


def kinds(report: CheckReport) -> list[str]:
    return [finding.kind for finding in report.findings]


class TestConstants(unittest.TestCase):
    def test_kinds_unique_and_annotations(self) -> None:
        self.assertEqual(len(KINDS), len(set(KINDS)))
        self.assertEqual(ANNOTATIONS, ("int", "bool", "url", "secret"))


class TestParsing(unittest.TestCase):
    def test_parses_variables_with_annotations_and_required(self) -> None:
        variables, findings = parse_env_example(EXAMPLE)
        self.assertEqual(findings, ())
        by_name = {v.name: v for v in variables}
        self.assertEqual(by_name["DATABASE_URL"].annotation, "url")
        self.assertEqual(by_name["DATABASE_URL"].line, 2)
        self.assertEqual(by_name["PORT"].value, "8000")
        self.assertEqual(by_name["API_TOKEN"].value, MASK)
        self.assertEqual(by_name["DATABASE_URL"].value, "postgres://localhost:5432/app")
        self.assertEqual(by_name["API_TOKEN"].annotation, "secret")
        self.assertTrue(by_name["PORT"].required)
        self.assertFalse(by_name["LOG_LEVEL"].required)
        self.assertIsNone(by_name["LOG_LEVEL"].annotation)

    def test_empty_template_value_is_optional(self) -> None:
        variables, _ = parse_env_example("NOTE=\n")
        self.assertFalse(variables[0].required)

    def test_type_annotation_is_case_insensitive(self) -> None:
        variables, _ = parse_env_example("PORT=1 # TYPE: INT\n")
        self.assertEqual(variables[0].annotation, "int")

    def test_empty_and_comment_only_text(self) -> None:
        self.assertEqual(parse_env_example(""), ((), ()))
        self.assertEqual(parse_env_example("# only a comment\n\n"), ((), ()))

    def test_bom_and_crlf_tolerated(self) -> None:
        variables, findings = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=x\r\nB=y\r\n")
        self.assertEqual([v.name for v in variables], ["A", "B"])
        self.assertEqual(findings, ())

    def test_malformed_lines(self) -> None:
        _, findings = parse_env_example("not an assignment\n1BAD=x\nQUOTE=\"open\nOK=1\n")
        self.assertEqual([f.kind for f in findings], [MALFORMED_LINE] * 3)
        self.assertEqual([f.line for f in findings], [1, 2, 3])
        self.assertEqual({f.variable for f in findings}, {""})

    def test_unknown_annotation_is_malformed(self) -> None:
        variables, findings = parse_env_example("PORT=1 # type: float\n")
        self.assertEqual(variables, ())
        self.assertEqual([f.kind for f in findings], [MALFORMED_LINE])

    def test_duplicate_key_first_wins(self) -> None:
        variables, findings = parse_env_example("PORT=80\nPORT=90\n")
        self.assertEqual(variables[0].value, "80")
        self.assertEqual([f.kind for f in findings], [DUPLICATE_KEY])
        self.assertEqual(findings[0].line, 2)
        self.assertIn("line 1 wins", findings[0].message)

    def test_non_string_template_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestValidConfig(unittest.TestCase):
    def test_valid_runtime_mapping_has_no_findings(self) -> None:
        env = {
            "DATABASE_URL": "https://db.example.com/app",
            "PORT": "9000",
            "DEBUG": "YES",
            "API_TOKEN": "s3cr3t",
            "LOG_LEVEL": "debug",
        }
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual(len(report.variables), 5)

    def test_empty_template_and_empty_env_is_ok(self) -> None:
        report = check_env_contract("", {})
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())

    def test_negative_integer_and_optional_absent(self) -> None:
        report = check_env_contract("N=1 # type: int\nOPT=x # optional\n", {"N": "-7"})
        self.assertEqual(report.findings, ())


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        report = check_env_contract("PORT=8000 # type: int\n", {})
        self.assertEqual(kinds(report), [MISSING_REQUIRED])
        finding = report.findings[0]
        self.assertEqual((finding.variable, finding.line), ("PORT", 1))
        self.assertIsNone(finding.value)
        self.assertFalse(report.ok)

    def test_empty_required_value_counts_as_missing(self) -> None:
        report = check_env_contract("PORT=8000\n", {"PORT": ""})
        self.assertEqual(kinds(report), [MISSING_REQUIRED])

    def test_missing_optional_key_is_fine(self) -> None:
        report = check_env_contract("LOG=info # optional\n", {})
        self.assertEqual(report.findings, ())

    def test_extra_undocumented_key(self) -> None:
        report = check_env_contract("PORT=1\n", {"PORT": "1", "EXTRA": "hello"})
        self.assertEqual(kinds(report), [EXTRA_UNDOCUMENTED])
        finding = report.findings[0]
        self.assertEqual((finding.variable, finding.line, finding.value), ("EXTRA", 0, "hello"))

    def test_findings_sorted_by_kind_then_name(self) -> None:
        text = "B=1\nA=1\nN=1 # type: int\n"
        report = check_env_contract(text, {"N": "x", "Z": "1", "Y": "2"})
        self.assertEqual(
            [(f.kind, f.variable) for f in report.findings],
            [
                (MISSING_REQUIRED, "A"),
                (MISSING_REQUIRED, "B"),
                (TYPE_MISMATCH, "N"),
                (EXTRA_UNDOCUMENTED, "Y"),
                (EXTRA_UNDOCUMENTED, "Z"),
            ],
        )


class TestTypeErrors(unittest.TestCase):
    def check_one(self, annotation: str, value: str) -> list[str]:
        return kinds(check_env_contract(f"V=x # type: {annotation}\n", {"V": value}))

    def test_valid_values_per_annotation(self) -> None:
        self.assertEqual(self.check_one("int", "-42"), [])
        self.assertEqual(self.check_one("int", "+3"), [])
        self.assertEqual(self.check_one("bool", "No"), [])
        self.assertEqual(self.check_one("bool", "1"), [])
        self.assertEqual(self.check_one("url", "https://example.com/x"), [])

    def test_invalid_values_per_annotation(self) -> None:
        self.assertEqual(self.check_one("int", "4.2"), [TYPE_MISMATCH])
        self.assertEqual(self.check_one("int", "abc"), [TYPE_MISMATCH])
        self.assertEqual(self.check_one("bool", "maybe"), [TYPE_MISMATCH])
        self.assertEqual(self.check_one("url", "localhost"), [TYPE_MISMATCH])
        self.assertEqual(self.check_one("url", "://nohost"), [TYPE_MISMATCH])

    def test_untyped_accepts_anything(self) -> None:
        self.assertEqual(check_env_contract("V=x\n", {"V": "anything at all"}).findings, ())

    def test_type_mismatch_reports_line_and_message(self) -> None:
        report = check_env_contract("A=1\nPORT=1 # type: int\n", {"A": "1", "PORT": "eighty"})
        finding = report.findings[0]
        self.assertEqual((finding.kind, finding.variable, finding.line), (TYPE_MISMATCH, "PORT", 2))
        self.assertIn("int", finding.message)
        self.assertEqual(finding.value, "eighty")


class TestSecretMasking(unittest.TestCase):
    def test_int_mismatch_value_is_shown_when_not_sensitive(self) -> None:
        report = check_env_contract("PIN=x # type: int\n", {"PIN": "eighty"})
        self.assertEqual(report.findings[0].value, "eighty")

    def test_secret_annotation_value_masked_in_extra(self) -> None:
        raw = "hunter2"
        report = check_env_contract("API=1 # type: secret\n", {"API": "1", "STRAY_SECRET": raw})
        extra = report.findings[0]
        self.assertEqual(extra.kind, EXTRA_UNDOCUMENTED)
        self.assertEqual(extra.value, MASK)
        self.assertNotIn(raw, repr(report))

    def test_sensitive_name_masked_in_type_mismatch(self) -> None:
        raw = "not-a-url-but-secret"
        report = check_env_contract("DB_PASSWORD=x # type: url\n", {"DB_PASSWORD": raw})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertEqual(report.findings[0].value, MASK)
        self.assertNotIn(raw, repr(report))

    def test_no_raw_secret_in_any_output(self) -> None:
        raw_values = ["tok-123-abc", "pw-xyz-987", "plain-visible"]
        text = "API_TOKEN=x\nDB_PASSWORD=y # type: url\nPORT=1 # type: int\n"
        env = {"PORT": raw_values[2], "DB_PASSWORD": raw_values[1], "AUTH_KEY": raw_values[0]}
        report = check_env_contract(text, env)
        rendered = repr(report)
        self.assertNotIn(raw_values[0], rendered)
        self.assertNotIn(raw_values[1], rendered)
        self.assertIn(raw_values[2], rendered)

    def test_sensitive_name_detection(self) -> None:
        self.assertTrue(is_sensitive_name("github_token"))
        self.assertTrue(is_sensitive_name("PRIVATE_KEY_PATH"))
        self.assertTrue(is_sensitive_name("DB_PASSWD"))
        self.assertFalse(is_sensitive_name("PORT"))

    def test_mask_value_rules(self) -> None:
        self.assertEqual(mask_value("PORT", None, "80"), "80")
        self.assertEqual(mask_value("PORT", "secret", "80"), MASK)
        self.assertEqual(mask_value("API_TOKEN", None, "abc"), MASK)
        self.assertEqual(mask_value("API_TOKEN", None, ""), "")


class TestFileInput(unittest.TestCase):
    def test_check_file_reads_template_from_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text("PORT=1 # type: int\nHOST=x\n", encoding="utf-8")
            report = check_env_contract_file(str(path), {"PORT": "80", "HOST": "h"})
            self.assertEqual(report.findings, ())
            self.assertEqual(len(report.variables), 2)
            report = check_env_contract_file(Path(path), {"PORT": "abc"})
            self.assertEqual(kinds(report), [MISSING_REQUIRED, TYPE_MISMATCH])

    def test_read_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                read_env_example(Path(tmp) / "absent.env")

    def test_read_rejects_non_path(self) -> None:
        with self.assertRaises(TypeError):
            read_env_example(42)  # type: ignore[arg-type]


class TestInputValidation(unittest.TestCase):
    def test_env_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]

    def test_env_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]

    def test_text_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(None, {})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
