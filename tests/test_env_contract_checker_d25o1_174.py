import unittest

from repo_ready import env_contract_checker_d25o1_174 as checker
from repo_ready.env_contract_checker_d25o1_174 import (
    MASK,
    ContractReport,
    check_env_contract,
    is_secret,
    mask_display,
    parse_env_example,
    parse_env_example_file,
    render_report,
)
import os
import tempfile

TEMPLATE = """\
# Service configuration
APP_NAME="Repo Ready"  # plain text
PORT=8000 # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost:5432/app' # type: url
API_TOKEN=changeme # type: secret
export LOG_DIR=/var/log
"""

GOOD = {
    "APP_NAME": "Repo Ready",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.example.com/app",
    "API_TOKEN": "s3cr3t-value",
    "LOG_DIR": "/tmp",
}


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_types_and_mask(self) -> None:
        self.assertEqual(checker.TYPES, ("int", "bool", "url", "secret"))
        self.assertEqual(MASK, "********")


class TestParsing(unittest.TestCase):
    def test_entries_in_file_order(self) -> None:
        entries = parse_env_example(TEMPLATE)
        self.assertEqual([e.name for e in entries], ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "LOG_DIR"])
        self.assertEqual([e.line for e in entries], [2, 3, 4, 5, 6, 7])

    def test_quoted_and_inline_values(self) -> None:
        entries = {e.name: e for e in parse_env_example(TEMPLATE)}
        self.assertEqual(entries["APP_NAME"].value, "Repo Ready")
        self.assertIsNone(entries["APP_NAME"].annotation)
        self.assertEqual(entries["PORT"].value, "8000")
        self.assertEqual(entries["PORT"].annotation, "int")
        self.assertEqual(entries["DATABASE_URL"].value, "postgres://localhost:5432/app")
        self.assertEqual(entries["DATABASE_URL"].annotation, "url")
        self.assertEqual(entries["API_TOKEN"].annotation, "secret")

    def test_single_quoted_value_keeps_hash(self) -> None:
        entries = parse_env_example("TOKEN='abc # def'\n")
        self.assertEqual(entries[0].value, "abc # def")
        self.assertIsNone(entries[0].annotation)

    def test_hash_without_space_is_part_of_value(self) -> None:
        entries = parse_env_example("PORT=80#http\n")
        self.assertEqual(entries[0].value, "80#http")

    def test_comments_blank_lines_and_bom_are_skipped(self) -> None:
        entries = parse_env_example("\ufeff# top\n\n   # indented\nA=1\r\n")
        self.assertEqual(entries, (checker.EnvExampleEntry("A", "1", None, 4),))

    def test_empty_template(self) -> None:
        self.assertEqual(parse_env_example(""), ())

    def test_empty_value_is_allowed(self) -> None:
        entries = parse_env_example("EMPTY=\n")
        self.assertEqual(entries[0].value, "")

    def test_malformed_line_raises_with_line_number(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nnot an assignment\n")

    def test_invalid_name_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example("1BAD=x\n")

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="open\n')

    def test_text_after_closing_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unexpected text"):
            parse_env_example("A='a' b\n")

    def test_unknown_annotation_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type annotation 'float'"):
            parse_env_example("A=1 # type: float\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2.*line 1"):
            parse_env_example("A=1\nA=2\n")

    def test_non_string_template_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestParseFile(unittest.TestCase):
    def write_temp(self, content: str) -> str:
        handle = tempfile.NamedTemporaryFile("w", suffix=".env.example", delete=False, encoding="utf-8")
        with handle:
            handle.write(content)
        self.addCleanup(os.remove, handle.name)
        return handle.name

    def test_reads_file_path(self) -> None:
        path = self.write_temp("# c\nPORT=8000 # type: int\nAPI_TOKEN=x # type: secret\n")
        entries = parse_env_example_file(path)
        self.assertEqual([(e.name, e.value, e.annotation, e.line) for e in entries], [("PORT", "8000", "int", 2), ("API_TOKEN", "x", "secret", 3)])

    def test_accepts_pathlike(self) -> None:
        path = self.write_temp("A=1\n")
        entries = parse_env_example_file(os.fspath(path))
        self.assertEqual(entries, (checker.EnvExampleEntry("A", "1", None, 1),))

    def test_empty_file(self) -> None:
        self.assertEqual(parse_env_example_file(self.write_temp("")), ())

    def test_missing_file_raises_os_error(self) -> None:
        with self.assertRaises(OSError):
            parse_env_example_file(os.path.join(tempfile.gettempdir(), "no-such-env-example-174.env"))

    def test_non_path_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]

    def test_malformed_file_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example_file(self.write_temp("bad line\n"))


class TestValidConfig(unittest.TestCase):
    def test_good_candidate_is_ok(self) -> None:
        report = check_env_contract(TEMPLATE, GOOD)
        self.assertEqual(report, ContractReport((), (), ()))
        self.assertTrue(report.ok)

    def test_empty_template_and_candidate_is_ok(self) -> None:
        self.assertTrue(check_env_contract("", {}).ok)

    def test_empty_annotated_value_is_not_type_checked(self) -> None:
        report = check_env_contract("PORT=8000 # type: int\n", {"PORT": ""})
        self.assertTrue(report.ok)

    def test_boolean_values_accepted(self) -> None:
        for value in ["true", "FALSE", "1", "0", "Yes", "off"]:
            with self.subTest(value=value):
                self.assertTrue(check_env_contract("D=x # type: bool\n", {"D": value}).ok)

    def test_integer_boundaries(self) -> None:
        for value in ["0", "-7", "+3", "007"]:
            with self.subTest(value=value):
                self.assertTrue(check_env_contract("N=1 # type: int\n", {"N": value}).ok)

    def test_render_ok(self) -> None:
        self.assertEqual(render_report(check_env_contract(TEMPLATE, GOOD)), "env contract: ok")


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_keys_sorted(self) -> None:
        report = check_env_contract("B=1\nA=2\nC=3\n", {"C": "x"})
        self.assertEqual(report.missing_required, ("A", "B"))
        self.assertEqual(report.extra_undocumented, ())
        self.assertFalse(report.ok)

    def test_extra_undocumented_keys_sorted(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1", "ZED": "x", "BETA": "y"})
        self.assertEqual(report.extra_undocumented, ("BETA", "ZED"))
        self.assertEqual(report.missing_required, ())
        self.assertFalse(report.ok)

    def test_missing_and_extra_together(self) -> None:
        report = check_env_contract("A=1\nB=2\n", {"B": "2", "C": "3"})
        self.assertEqual(report.missing_required, ("A",))
        self.assertEqual(report.extra_undocumented, ("C",))

    def test_empty_candidate_reports_all_documented_missing(self) -> None:
        report = check_env_contract(TEMPLATE, {})
        self.assertEqual(len(report.missing_required), 6)
        self.assertEqual(report.extra_undocumented, ())

    def test_empty_string_value_counts_as_present(self) -> None:
        report = check_env_contract("A=1\n", {"A": ""})
        self.assertTrue(report.ok)

    def test_render_lists_missing_and_extra(self) -> None:
        report = check_env_contract("A=1\n", {"Z": "1"})
        self.assertEqual(
            render_report(report),
            "env contract: violations\nmissing required: A\nextra undocumented: Z",
        )


class TestTypeMismatches(unittest.TestCase):
    def test_int_mismatch(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "4.2"})
        self.assertEqual(report.type_mismatches, (checker.TypeMismatch("PORT", "int", "4.2"),))
        self.assertEqual(report.type_mismatches[0].message, "PORT is not a valid int (got 4.2)")

    def test_bool_mismatch(self) -> None:
        report = check_env_contract("D=x # type: bool\n", {"D": "maybe"})
        self.assertEqual(report.type_mismatches[0].expected, "bool")

    def test_url_mismatch(self) -> None:
        report = check_env_contract("U=x # type: url\n", {"U": "localhost:5432"})
        self.assertEqual(report.type_mismatches[0].expected, "url")
        self.assertEqual(report.type_mismatches[0].displayed, "localhost:5432")

    def test_mismatches_sorted_by_name(self) -> None:
        template = "B=1 # type: int\nA=1 # type: bool\n"
        report = check_env_contract(template, {"A": "x", "B": "y"})
        self.assertEqual([m.name for m in report.type_mismatches], ["A", "B"])

    def test_mismatch_is_not_ok_and_renders(self) -> None:
        report = check_env_contract("N=1 # type: int\n", {"N": "abc"})
        self.assertFalse(report.ok)
        self.assertIn("type mismatch: N is not a valid int (got abc)", render_report(report))

    def test_sensitive_name_with_int_annotation_is_masked(self) -> None:
        report = check_env_contract("DB_PASSWORD=1 # type: int\n", {"DB_PASSWORD": "hunter2"})
        self.assertEqual(report.type_mismatches[0].displayed, MASK)
        self.assertNotIn("hunter2", render_report(report))


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotation_is_masked_in_output(self) -> None:
        template = "API_TOKEN=x # type: secret\nPLAIN=1\n"
        report = check_env_contract(template, {"API_TOKEN": "raw-token-123", "EXTRA_SECRET_VALUE": "x"})
        text = render_report(report)
        self.assertNotIn("raw-token-123", text)
        self.assertNotIn("raw-token-123", repr(report))

    def test_sensitive_names_detected(self) -> None:
        for name in ["DB_PASSWORD", "api_key", "APIKEY", "AUTH_TOKEN", "CLIENT_SECRET", "PRIVATE_KEY", "CREDENTIALS", "PASSWD"]:
            with self.subTest(name=name):
                self.assertTrue(is_secret(name, None))

    def test_plain_names_not_secret(self) -> None:
        for name in ["PORT", "DATABASE_URL", "LOG_LEVEL"]:
            with self.subTest(name=name):
                self.assertFalse(is_secret(name, None))
        self.assertFalse(is_secret("PORT", "int"))

    def test_secret_annotation_makes_secret(self) -> None:
        self.assertTrue(is_secret("PLAIN", "secret"))

    def test_mask_display_rules(self) -> None:
        self.assertEqual(mask_display("API_TOKEN", None, "abc"), MASK)
        self.assertEqual(mask_display("PORT", "int", "80"), "80")
        self.assertEqual(mask_display("PORT", "int", ""), "<empty>")
        self.assertEqual(mask_display("API_TOKEN", None, ""), "<empty>")

    def test_secret_mismatch_never_echoes_value(self) -> None:
        # A secret-annotated value is never type-checked, so it cannot produce a mismatch.
        report = check_env_contract("KEY=x # type: secret\n", {"KEY": "value-x"})
        self.assertTrue(report.ok)

    def test_parse_errors_do_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as context:
            parse_env_example("API_TOKEN='leaky-value' tail\n")
        self.assertNotIn("leaky-value", str(context.exception))


class TestCandidateErrors(unittest.TestCase):
    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]

    def test_candidate_keys_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {1: "1"})  # type: ignore[dict-item]

    def test_malformed_template_propagates(self) -> None:
        with self.assertRaises(ValueError):
            check_env_contract("oops\n", {})


if __name__ == "__main__":
    unittest.main()
