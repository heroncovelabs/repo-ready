import unittest

from repo_ready.env_contract_checker_d25o2_030 import (
    KINDS,
    MASK,
    ContractFinding,
    ContractReport,
    EnvExampleEntry,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    parse_env_example_file,
)
import os
import pathlib
import tempfile

EXAMPLE = """\
# Service configuration
APP_NAME="Repo Ready"  # shown in the UI
PORT=8000 # type: int
DEBUG=false # type: bool
DATABASE_URL=postgres://localhost:5432/app # type: url
API_TOKEN=
LOG_HINT=info # optional
"""


def kinds(report: ContractReport) -> list[str]:
    return [finding.kind for finding in report.findings]


class TestParse(unittest.TestCase):
    def test_entries_in_order_with_types_and_flags(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            [(e.name, e.type, e.required, e.secret, e.line) for e in entries],
            [
                ("APP_NAME", "str", True, False, 2),
                ("PORT", "int", True, False, 3),
                ("DEBUG", "bool", True, False, 4),
                ("DATABASE_URL", "url", True, False, 5),
                ("API_TOKEN", "str", True, True, 6),
                ("LOG_HINT", "str", False, False, 7),
            ],
        )

    def test_quoted_value_keeps_hash_and_strips_quotes(self) -> None:
        (entry,) = parse_env_example("NAME='a # b'\n")
        self.assertEqual(entry.value, "a # b")

    def test_double_quoted_value_with_annotation(self) -> None:
        (entry,) = parse_env_example('PORT="80" # type: int\n')
        self.assertEqual((entry.value, entry.type), ("80", "int"))

    def test_export_prefix_and_bom_and_crlf(self) -> None:
        entries = parse_env_example("\ufeffexport PORT=1\r\nHOST=h\r\n")
        self.assertEqual([e.name for e in entries], ["PORT", "HOST"])

    def test_hash_without_space_is_part_of_value(self) -> None:
        (entry,) = parse_env_example("PORT=80#x\n")
        self.assertEqual(entry.value, "80#x")

    def test_secret_annotation_marks_secret(self) -> None:
        (entry,) = parse_env_example("SIGNING=abc # type: secret\n")
        self.assertEqual((entry.type, entry.secret), ("secret", True))

    def test_empty_template(self) -> None:
        self.assertEqual(parse_env_example(""), ())

    def test_malformed_line_raises_with_line_number(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nnot an assignment\n")

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example('A="open\n')

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "A"):
            parse_env_example("A=1\nA=2\n")

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "float"):
            parse_env_example("A=1 # type: float\n")

    def test_non_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestParseFile(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = pathlib.Path(self._tmp.name)

    def test_reads_file_path_str_and_pathlike(self) -> None:
        path = self.dir / ".env.example"
        path.write_text("PORT=80 # type: int\nAPI_TOKEN=\n", encoding="utf-8")
        for target in (str(path), path):
            with self.subTest(target=type(target).__name__):
                entries = parse_env_example_file(target)
                self.assertEqual([(e.name, e.type, e.secret) for e in entries], [("PORT", "int", False), ("API_TOKEN", "str", True)])

    def test_empty_file(self) -> None:
        path = self.dir / "empty.env"
        path.write_text("", encoding="utf-8")
        self.assertEqual(parse_env_example_file(path), ())

    def test_missing_file_raises_oserror(self) -> None:
        with self.assertRaises(OSError):
            parse_env_example_file(os.path.join(self._tmp.name, "absent.env"))

    def test_malformed_file_raises_value_error(self) -> None:
        path = self.dir / "bad.env"
        path.write_text("nope\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example_file(path)

    def test_non_path_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]


class TestSensitiveNames(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["API_TOKEN", "db_password", "CLIENT_SECRET", "AWS_API_KEY", "PRIVATE_KEY_PATH", "PASSWD"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_non_sensitive_names(self) -> None:
        for name in ["PORT", "TOKENIZER_MODE", "SECRETARY", "APP_NAME"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            is_sensitive_name(None)  # type: ignore[arg-type]


class TestMask(unittest.TestCase):
    def test_secret_value_is_masked(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", "abc123"), MASK)

    def test_plain_value_is_shown(self) -> None:
        self.assertEqual(mask_value("PORT", "8000"), "8000")

    def test_explicit_secret_flag_overrides_name(self) -> None:
        self.assertEqual(mask_value("PORT", "8000", secret=True), MASK)
        self.assertEqual(mask_value("API_TOKEN", "abc", secret=False), "abc")

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            mask_value("PORT", 8000)  # type: ignore[arg-type]


class TestValidConfig(unittest.TestCase):
    def test_complete_valid_config_has_no_findings(self) -> None:
        candidate = {
            "APP_NAME": "Repo Ready",
            "PORT": "9000",
            "DEBUG": "yes",
            "DATABASE_URL": "https://db.example.com/app",
            "API_TOKEN": "s3cret",
        }
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual((report.documented, report.checked, report.errors, report.warnings), (6, 5, 0, 0))

    def test_empty_template_and_candidate(self) -> None:
        report = check_env_contract("", {})
        self.assertEqual(report.findings, ())
        self.assertEqual((report.documented, report.checked), (0, 0))

    def test_optional_key_may_be_absent(self) -> None:
        report = check_env_contract("LOG_HINT=info # optional\n", {})
        self.assertEqual(report.findings, ())

    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("", ["A"])  # type: ignore[arg-type]

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        report = check_env_contract("A=1\nB=2 # optional\n", {"B": "2"})
        self.assertEqual(
            report.findings,
            (ContractFinding("missing_required", "error", "A", "A is required but missing or empty"),),
        )
        self.assertFalse(report.ok)

    def test_empty_required_value_counts_as_missing(self) -> None:
        report = check_env_contract("A=1\n", {"A": ""})
        self.assertEqual(kinds(report), ["missing_required"])

    def test_extra_undocumented_key_is_warning(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1", "ZED": "x"})
        self.assertEqual(
            report.findings,
            (ContractFinding("extra_undocumented", "warning", "ZED", "ZED is set but not documented in .env.example"),),
        )
        self.assertTrue(report.ok)
        self.assertEqual((report.errors, report.warnings), (0, 1))

    def test_findings_sorted_by_kind_then_name(self) -> None:
        report = check_env_contract("N=1 # type: int\nB=1\n", {"N": "x", "Z": "1", "Y": "2"})
        self.assertEqual(
            [(f.kind, f.variable) for f in report.findings],
            [
                ("missing_required", "B"),
                ("type_mismatch", "N"),
                ("extra_undocumented", "Y"),
                ("extra_undocumented", "Z"),
            ],
        )
        self.assertEqual(list(KINDS), ["missing_required", "type_mismatch", "extra_undocumented"])


class TestTypeErrors(unittest.TestCase):
    def test_int_mismatch(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "80x"})
        self.assertEqual(
            report.findings,
            (ContractFinding("type_mismatch", "error", "PORT", "PORT=80x is not a valid int"),),
        )

    def test_bool_mismatch(self) -> None:
        report = check_env_contract("DEBUG=false # type: bool\n", {"DEBUG": "maybe"})
        self.assertEqual(kinds(report), ["type_mismatch"])

    def test_url_mismatch(self) -> None:
        report = check_env_contract("DB=x # type: url\n", {"DB": "localhost:5432"})
        self.assertEqual(kinds(report), ["type_mismatch"])

    def test_valid_types_pass(self) -> None:
        template = "I=1 # type: int\nB=1 # type: bool\nU=x # type: url\n"
        report = check_env_contract(template, {"I": "-7", "B": "Off", "U": "http://a.b"})
        self.assertEqual(report.findings, ())

    def test_invalid_int_is_rejected(self) -> None:
        for value in ["4.2", "1e3", " 3"]:
            with self.subTest(value=value):
                report = check_env_contract("I=1 # type: int\n", {"I": value})
                self.assertEqual(kinds(report), ["type_mismatch"])


class TestSecretMasking(unittest.TestCase):
    def test_secret_type_mismatch_never_shows_value(self) -> None:
        report = check_env_contract("API_TOKEN=x\n", {"API_TOKEN": "hunter2"})
        self.assertEqual(report.findings, ())

    def test_sensitive_int_value_is_masked_in_message(self) -> None:
        report = check_env_contract("DB_PASSWORD=x # type: int\n", {"DB_PASSWORD": "pw-value"})
        self.assertEqual(kinds(report), ["type_mismatch"])
        self.assertIn(MASK, report.findings[0].message)
        self.assertNotIn("pw-value", report.findings[0].message)

    def test_raw_secret_never_in_any_finding(self) -> None:
        secret = "tok-7731-raw"
        template = "CLIENT_SECRET=x # type: int\nPORT=1 # type: int\nAPI_TOKEN=y\n"
        report = check_env_contract(template, {"CLIENT_SECRET": secret, "PORT": "80x", "OTHER_SECRET": secret})
        self.assertTrue(report.findings)
        for finding in report.findings:
            self.assertNotIn(secret, finding.message)
            self.assertNotIn(secret, finding.variable)

    def test_extra_secret_name_not_echoed(self) -> None:
        report = check_env_contract("", {"LEAKED_PASSWORD": "pw-raw"})
        self.assertEqual(kinds(report), ["extra_undocumented"])
        self.assertNotIn("pw-raw", report.findings[0].message)


class TestRecords(unittest.TestCase):
    def test_entry_and_report_are_frozen(self) -> None:
        entry = EnvExampleEntry("A", "1", "str", True, False, 1)
        with self.assertRaises(AttributeError):
            entry.value = "2"  # type: ignore[misc]
        report = check_env_contract("A=1\n", {"A": "1"})
        with self.assertRaises(AttributeError):
            report.documented = 0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
