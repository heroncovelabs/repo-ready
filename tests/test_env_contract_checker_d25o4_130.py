import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d25o4_130 import (
    MASK,
    ContractReport,
    EnvExampleError,
    TypeIssue,
    check_env_candidate,
    is_sensitive,
    parse_env_example,
    parse_env_example_file,
    render_report,
)

EXAMPLE = """\
# Service settings
DATABASE_URL=postgres://db.local/app  # type: url
PORT="8080"  # type: int
DEBUG=false # type: bool
export APP_NAME="Repo # Ready"
API_TOKEN=abc123  # type: secret
CACHE_TTL=60  # optional
"""


class TestParse(unittest.TestCase):
    def test_entries_and_types(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["DATABASE_URL", "PORT", "DEBUG", "APP_NAME", "API_TOKEN", "CACHE_TTL"],
        )
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["DATABASE_URL"].line, 2)
        self.assertEqual(entries["PORT"].value, "8080")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].value, "false")
        self.assertEqual(entries["DEBUG"].type, "bool")

    def test_quoted_hash_is_literal(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["APP_NAME"].value, "Repo # Ready")
        self.assertEqual(entries["APP_NAME"].type, "string")

    def test_optional_and_required(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertTrue(entries["PORT"].required)
        self.assertFalse(entries["CACHE_TTL"].required)

    def test_hash_without_space_is_value(self) -> None:
        entries = parse_env_example("A=x#y\n")
        self.assertEqual(entries["A"].value, "x#y")

    def test_empty_and_comment_only(self) -> None:
        self.assertEqual(parse_env_example(""), {})
        self.assertEqual(parse_env_example("# nothing\n\n   \n"), {})

    def test_bom_and_crlf(self) -> None:
        entries = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\nB=2\r\n")
        self.assertEqual(list(entries), ["A", "B"])
        self.assertEqual(entries["B"].line, 2)

    def test_empty_value_allowed(self) -> None:
        self.assertEqual(parse_env_example("A=\n")["A"].value, "")

    def test_type_annotation_is_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("A=1  # TYPE: INT\n")["A"].type, "int")

    def test_malformed_lines_raise(self) -> None:
        for text in ["not an assignment\n", "1BAD=x\n", 'Q="open\n', "T='a' b\n"]:
            with self.subTest(text=text):
                with self.assertRaises(EnvExampleError):
                    parse_env_example(text)

    def test_error_message_names_line_not_value(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example('A=1\nTOKEN="abc\n')
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn("abc", str(ctx.exception))

    def test_unknown_annotation_raises(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1  # type: float\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1\nA=2\n")

    def test_non_string_template_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]

    def test_parse_from_file_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(parse_env_example_file(path), parse_env_example(EXAMPLE))
            self.assertEqual(parse_env_example_file(str(path)), parse_env_example(EXAMPLE))

    def test_file_path_missing_raises_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                parse_env_example_file(Path(tmp) / "absent.env")

    def test_file_path_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]

    def test_file_with_malformed_line_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text("bad line\n", encoding="utf-8")
            with self.assertRaises(EnvExampleError):
                parse_env_example_file(path)


class TestValidConfig(unittest.TestCase):
    def test_full_valid_candidate(self) -> None:
        candidate = {
            "DATABASE_URL": "https://db.example.com/app",
            "PORT": "9000",
            "DEBUG": "YES",
            "APP_NAME": "Demo",
            "API_TOKEN": "tok",
            "CACHE_TTL": "10",
        }
        report = check_env_candidate(EXAMPLE, candidate)
        self.assertEqual(report, ContractReport((), (), ()))
        self.assertTrue(report.ok)

    def test_optional_may_be_absent(self) -> None:
        candidate = {
            "DATABASE_URL": "postgres://h/x",
            "PORT": "1",
            "DEBUG": "0",
            "APP_NAME": "x",
            "API_TOKEN": "t",
        }
        self.assertTrue(check_env_candidate(EXAMPLE, candidate).ok)

    def test_empty_template_and_candidate(self) -> None:
        self.assertTrue(check_env_candidate("", {}).ok)

    def test_string_type_accepts_empty_value(self) -> None:
        self.assertTrue(check_env_candidate("A=\n", {"A": ""}).ok)


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_sorted(self) -> None:
        report = check_env_candidate("B=1\nA=1\nC=1  # optional\n", {})
        self.assertEqual(report.missing, ("A", "B"))
        self.assertEqual(report.extra, ())
        self.assertFalse(report.ok)

    def test_extra_undocumented_sorted(self) -> None:
        report = check_env_candidate("A=1\n", {"A": "1", "Z": "1", "M": "2"})
        self.assertEqual(report.extra, ("M", "Z"))
        self.assertEqual(report.missing, ())
        self.assertFalse(report.ok)

    def test_missing_and_extra_together(self) -> None:
        report = check_env_candidate("A=1\n", {"Q": "x"})
        self.assertEqual((report.missing, report.extra), (("A",), ("Q",)))

    def test_empty_candidate_all_optional(self) -> None:
        report = check_env_candidate("A=1  # optional\n", {})
        self.assertTrue(report.ok)


class TestTypeErrors(unittest.TestCase):
    def test_int_mismatch(self) -> None:
        report = check_env_candidate("PORT=80  # type: int\n", {"PORT": "80.5"})
        self.assertEqual(report.type_errors, (TypeIssue("PORT", "int", "80.5"),))
        self.assertFalse(report.ok)

    def test_bool_mismatch(self) -> None:
        report = check_env_candidate("DEBUG=0  # type: bool\n", {"DEBUG": "maybe"})
        self.assertEqual(report.type_errors, (TypeIssue("DEBUG", "bool", "maybe"),))

    def test_url_mismatch(self) -> None:
        report = check_env_candidate("URL=http://x  # type: url\n", {"URL": "localhost"})
        self.assertEqual(report.type_errors, (TypeIssue("URL", "url", "localhost"),))

    def test_valid_boundary_values(self) -> None:
        template = "N=1  # type: int\nB=1  # type: bool\nU=http://a  # type: url\n"
        candidate = {"N": "-0", "B": "Off", "U": "ftp://host/file"}
        self.assertTrue(check_env_candidate(template, candidate).ok)

    def test_type_errors_sorted_by_name(self) -> None:
        template = "Z=1  # type: int\nA=1  # type: int\n"
        report = check_env_candidate(template, {"Z": "x", "A": "y"})
        self.assertEqual([issue.name for issue in report.type_errors], ["A", "Z"])

    def test_non_string_candidate_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_candidate("A=1\n", {"A": 1})  # type: ignore[dict-item]

    def test_non_mapping_candidate_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_candidate("A=1\n", ["A"])  # type: ignore[arg-type]


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotated_value_is_accepted_and_flagged_secret(self) -> None:
        report = check_env_candidate("API_KEY=x  # type: secret\n", {"API_KEY": "s3cr3t"})
        self.assertTrue(report.ok)
        self.assertTrue(is_sensitive("API_KEY", "secret"))

    def test_non_sensitive_type_error_shows_value(self) -> None:
        report = check_env_candidate("SESSION=x  # type: int\n", {"SESSION": "abc"})
        self.assertEqual(report.type_errors, (TypeIssue("SESSION", "int", "abc"),))
        bad = check_env_candidate("API_KEY=x  # type: int\n", {"API_KEY": "s3cr3t"})
        self.assertEqual(bad.type_errors, (TypeIssue("API_KEY", "int", MASK),))

    def test_sensitive_name_masked_on_type_error(self) -> None:
        report = check_env_candidate("DB_PASSWORD=x  # type: int\n", {"DB_PASSWORD": "hunter2"})
        self.assertEqual(report.type_errors, (TypeIssue("DB_PASSWORD", "int", MASK),))

    def test_sensitive_name_patterns(self) -> None:
        for name in ["db_password", "AUTH_TOKEN", "client_secret", "APIKEY", "API_KEY", "PRIVATE_URL", "CREDENTIALS"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))

    def test_non_sensitive_name(self) -> None:
        self.assertFalse(is_sensitive("PORT"))
        self.assertTrue(is_sensitive("PORT", "secret"))

    def test_plain_value_not_masked(self) -> None:
        report = check_env_candidate("PORT=1  # type: int\n", {"PORT": "abc"})
        self.assertEqual(report.type_errors, (TypeIssue("PORT", "int", "abc"),))

    def test_render_never_shows_secret(self) -> None:
        template = "DB_PASSWORD=x  # type: int\nPORT=1  # type: int\n"
        report = check_env_candidate(template, {"DB_PASSWORD": "hunter2", "PORT": "nope"})
        text = render_report(report)
        self.assertNotIn("hunter2", text)
        self.assertIn(MASK, text)
        self.assertIn("nope", text)


class TestRender(unittest.TestCase):
    def test_ok_report(self) -> None:
        self.assertEqual(render_report(ContractReport((), (), ())), "ok")

    def test_full_report(self) -> None:
        report = ContractReport(("A",), ("Z",), (TypeIssue("P", "int", "x"),))
        self.assertEqual(
            render_report(report),
            "missing required: A\nextra undocumented: Z\ntype error: P expected int, got x",
        )

    def test_rejects_non_report(self) -> None:
        with self.assertRaises(TypeError):
            render_report("ok")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
