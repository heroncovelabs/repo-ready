import tempfile
import unittest
from pathlib import Path

from repo_ready import env_contract_checker_d25o4_193 as checker
from repo_ready.env_contract_checker_d25o4_193 import (
    MASK,
    CheckReport,
    check_env_contract,
    check_env_contract_file,
    is_sensitive,
    mask_value,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL="postgres://localhost:5432/app"  # type: url
PORT=8000 # type: int
DEBUG=false # type: bool optional
API_TOKEN=changeme # type: secret
DB_PASSWORD=hunter2
export NAME='Repo Ready'
"""


def kinds(report: CheckReport) -> list[str]:
    return [finding.kind for finding in report.findings]


def valid_env() -> dict[str, str]:
    return {
        "DATABASE_URL": "https://db.example.com/app",
        "PORT": "9000",
        "DEBUG": "yes",
        "API_TOKEN": "s3cr3t-value",
        "DB_PASSWORD": "pw-value-123",
        "NAME": "Other",
    }


class TestSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_constants(self) -> None:
        self.assertEqual(MASK, "********")
        self.assertEqual(len(checker.KINDS), len(set(checker.KINDS)))
        self.assertEqual(checker.ANNOTATION_TYPES, ("str", "int", "bool", "url", "secret"))


class TestParsing(unittest.TestCase):
    def test_entries_and_annotations(self) -> None:
        entries, findings = parse_env_example(EXAMPLE)
        self.assertEqual(findings, [])
        self.assertEqual(list(entries), ["DATABASE_URL", "PORT", "DEBUG", "API_TOKEN", "DB_PASSWORD", "NAME"])
        self.assertEqual(entries["DATABASE_URL"].value, "postgres://localhost:5432/app")
        self.assertEqual((entries["DATABASE_URL"].type, entries["DATABASE_URL"].line), ("url", 2))
        self.assertEqual((entries["PORT"].value, entries["PORT"].type), ("8000", "int"))
        self.assertEqual((entries["DEBUG"].type, entries["DEBUG"].optional, entries["DEBUG"].required), ("bool", True, False))
        self.assertEqual(entries["DB_PASSWORD"].type, "str")
        self.assertTrue(entries["DB_PASSWORD"].required)
        self.assertEqual(entries["NAME"].value, "Repo Ready")
        self.assertEqual(entries["NAME"].line, 7)

    def test_bom_and_crlf(self) -> None:
        entries, findings = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\nB=2\r\n")
        self.assertEqual(findings, [])
        self.assertEqual([entry.value for entry in entries.values()], ["1", "2"])

    def test_single_quote_keeps_hash_and_hash_without_space(self) -> None:
        entries, _ = parse_env_example("A='x # y'\nB=80#http\n")
        self.assertEqual(entries["A"].value, "x # y")
        self.assertEqual(entries["B"].value, "80#http")

    def test_malformed_lines(self) -> None:
        entries, findings = parse_env_example('not an assignment\n1BAD=x\nQ="open\nT=\'a\' b\nOK=1\n')
        self.assertEqual([f.kind for f in findings], ["malformed_line"] * 4)
        self.assertEqual([f.line for f in findings], [1, 2, 3, 4])
        self.assertEqual(list(entries), ["OK"])

    def test_bad_annotation_falls_back_to_str(self) -> None:
        entries, findings = parse_env_example("PORT=1 # type: float\n")
        self.assertEqual([f.kind for f in findings], ["bad_annotation"])
        self.assertEqual(entries["PORT"].type, "str")

    def test_duplicate_key_first_wins(self) -> None:
        entries, findings = parse_env_example("PORT=80 # type: int\nPORT=abc\n")
        self.assertEqual(entries["PORT"].value, "80")
        self.assertEqual([(f.kind, f.line) for f in findings], [("duplicate_key", 2)])
        self.assertIn("line 1 wins", findings[0].message)

    def test_empty_and_comment_only_text(self) -> None:
        self.assertEqual(parse_env_example(""), ({}, []))
        self.assertEqual(parse_env_example("# only\n\n"), ({}, []))

    def test_text_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")


class TestFileEntryPoints(unittest.TestCase):
    def write_example(self, directory: str, text: str) -> Path:
        path = Path(directory) / ".env.example"
        path.write_text(text, encoding="utf-8")
        return path

    def test_parse_file_matches_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_example(directory, EXAMPLE)
            self.assertEqual(parse_env_example_file(path), parse_env_example(EXAMPLE))
            self.assertEqual(parse_env_example_file(str(path)), parse_env_example(EXAMPLE))

    def test_check_file_valid_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_example(directory, EXAMPLE)
            report = check_env_contract_file(path, valid_env())
            self.assertEqual(report, check_env_contract(EXAMPLE, valid_env()))
            self.assertTrue(report.ok)

    def test_check_file_reports_missing_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_example(directory, EXAMPLE)
            env = valid_env()
            del env["API_TOKEN"]
            env["PORT"] = "eighty"
            report = check_env_contract_file(path, env)
            self.assertEqual(kinds(report), ["missing_required", "type_mismatch"])

    def test_missing_file_raises_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(OSError):
                check_env_contract_file(Path(directory) / "absent.env", {})

    def test_non_path_argument_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_env_contract_file(None, {})  # type: ignore[arg-type]


class TestSensitivity(unittest.TestCase):
    def test_secret_annotation_is_sensitive(self) -> None:
        self.assertTrue(is_sensitive("ANYTHING", "secret"))

    def test_sensitive_names(self) -> None:
        for name in ["API_TOKEN", "DB_PASSWORD", "client_secret", "PRIVATE_KEY", "apiKey", "CREDENTIALS"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))

    def test_plain_names_are_not_sensitive(self) -> None:
        for name in ["PORT", "DATABASE_URL", "MONKEY_COUNT", "KEYBOARD"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", "abc"), MASK)
        self.assertEqual(mask_value("PORT", "8000"), "8000")
        self.assertEqual(mask_value("PORT", "abc", "secret"), MASK)


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_is_ok(self) -> None:
        report = check_env_contract(EXAMPLE, valid_env())
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual((report.documented, report.checked), (6, 6))

    def test_optional_key_may_be_absent(self) -> None:
        env = valid_env()
        del env["DEBUG"]
        report = check_env_contract(EXAMPLE, env)
        self.assertTrue(report.ok)
        self.assertEqual(report.checked, 5)

    def test_booleans_and_numbers_in_candidate(self) -> None:
        env = valid_env()
        env["DEBUG"] = True
        env["PORT"] = 9000
        self.assertTrue(check_env_contract(EXAMPLE, env).ok)

    def test_empty_candidate_value_is_not_type_checked(self) -> None:
        env = valid_env()
        env["PORT"] = ""
        report = check_env_contract(EXAMPLE, env)
        self.assertTrue(report.ok)
        self.assertEqual(report.checked, 6)

    def test_empty_template_and_candidate(self) -> None:
        report = check_env_contract("", {})
        self.assertEqual(report.findings, ())
        self.assertEqual((report.documented, report.checked), (0, 0))


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        env = valid_env()
        del env["API_TOKEN"]
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(kinds(report), ["missing_required"])
        finding = report.findings[0]
        self.assertEqual((finding.variable, finding.line), ("API_TOKEN", 5))
        self.assertFalse(report.ok)

    def test_all_required_missing_sorted(self) -> None:
        report = check_env_contract(EXAMPLE, {})
        self.assertEqual(
            [(f.kind, f.variable) for f in report.findings],
            [
                ("missing_required", "API_TOKEN"),
                ("missing_required", "DATABASE_URL"),
                ("missing_required", "DB_PASSWORD"),
                ("missing_required", "NAME"),
                ("missing_required", "PORT"),
            ],
        )

    def test_extra_undocumented_key(self) -> None:
        env = valid_env()
        env["EXTRA_FLAG"] = "1"
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(kinds(report), ["extra_undocumented"])
        self.assertEqual((report.findings[0].variable, report.findings[0].line), ("EXTRA_FLAG", 0))
        self.assertFalse(report.ok)

    def test_candidate_must_be_mapping_with_string_keys(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, ["PORT"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {1: "x"})  # type: ignore[dict-item]

    def test_unsupported_candidate_value_type(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {"PORT": ["9000"]})


class TestTypeMismatch(unittest.TestCase):
    def test_int_mismatch(self) -> None:
        env = valid_env()
        env["PORT"] = "80.5"
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(kinds(report), ["type_mismatch"])
        self.assertEqual((report.findings[0].variable, report.findings[0].line), ("PORT", 3))

    def test_bool_mismatch(self) -> None:
        env = valid_env()
        env["DEBUG"] = "maybe"
        self.assertEqual(kinds(check_env_contract(EXAMPLE, env)), ["type_mismatch"])

    def test_url_mismatch(self) -> None:
        env = valid_env()
        env["DATABASE_URL"] = "localhost:5432"
        self.assertEqual(kinds(check_env_contract(EXAMPLE, env)), ["type_mismatch"])

    def test_mismatch_message_hides_value(self) -> None:
        env = valid_env()
        env["PORT"] = "hunter2x"
        report = check_env_contract(EXAMPLE, env)
        self.assertNotIn("hunter2x", report.findings[0].message)
        self.assertIn("int", report.findings[0].message)

    def test_findings_sorted_by_kind_then_variable(self) -> None:
        env = {"PORT": "x", "EXTRA": "1"}
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.variable) for f in report.findings],
            [
                ("missing_required", "API_TOKEN"),
                ("missing_required", "DATABASE_URL"),
                ("missing_required", "DB_PASSWORD"),
                ("missing_required", "NAME"),
                ("extra_undocumented", "EXTRA"),
                ("type_mismatch", "PORT"),
            ],
        )


class TestSecretMasking(unittest.TestCase):
    SECRET = "s3cr3t-value-XYZ"

    def test_secret_values_never_appear_in_output(self) -> None:
        env = valid_env()
        env["API_TOKEN"] = self.SECRET
        env["DB_PASSWORD"] = "pw-" + self.SECRET
        env["PORT"] = "bad-" + self.SECRET
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(kinds(report), ["type_mismatch"])
        self.assertNotIn(self.SECRET, repr(report))

    def test_sensitive_extra_key_value_not_echoed(self) -> None:
        report = check_env_contract("", {"SERVICE_PASSWORD": self.SECRET})
        self.assertEqual(kinds(report), ["extra_undocumented"])
        self.assertNotIn(self.SECRET, repr(report))

    def test_template_secret_values_not_echoed(self) -> None:
        text = "API_KEY=sk-live-ABCDEF # type: secret\nPORT=eighty # type: int\n"
        report = check_env_contract(text, {"API_KEY": "x", "PORT": "1"})
        self.assertNotIn("sk-live-ABCDEF", repr(report))
        self.assertNotIn("sk-live-ABCDEF", repr(parse_env_example(text)))


if __name__ == "__main__":
    unittest.main()
