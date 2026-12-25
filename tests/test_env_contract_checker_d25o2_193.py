import os
import tempfile
import unittest

from repo_ready import env_contract_checker_d25o2_193 as checker
from repo_ready.env_contract_checker_d25o2_193 import (
    KINDS,
    MASK,
    TYPES,
    CheckReport,
    check_env_contract,
    is_sensitive,
    load_env_example,
    mask_value,
    parse_env_example,
    render_report,
)

EXAMPLE = """\
# Service configuration
APP_NAME=demo  # type: string
PORT=8000  # type: int
DEBUG=false  # type: bool
DATABASE_URL="postgres://localhost:5432/app"  # type: url
API_TOKEN=changeme  # type: secret
DB_PASSWORD=''
"""

GOOD_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.example.com/app",
    "API_TOKEN": "tok-123456",
    "DB_PASSWORD": "pw-987654",
}


def kinds(report: CheckReport) -> list[str]:
    return [finding.kind for finding in report.findings]


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_constants(self) -> None:
        self.assertEqual(TYPES, ("string", "int", "bool", "url", "secret"))
        self.assertEqual(KINDS, ("missing", "type_mismatch", "extra"))
        self.assertEqual(len(KINDS), len(set(KINDS)))


class TestParse(unittest.TestCase):
    def test_parses_types_values_and_lines(self) -> None:
        variables = parse_env_example(EXAMPLE)
        self.assertEqual(list(variables), ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "DB_PASSWORD"])
        port = variables["PORT"]
        self.assertEqual((port.type, port.example, port.line), ("int", "8000", 3))
        self.assertEqual(variables["DATABASE_URL"].example, "postgres://localhost:5432/app")
        self.assertEqual(variables["DATABASE_URL"].type, "url")
        self.assertEqual(variables["API_TOKEN"].type, "secret")
        self.assertEqual(variables["DB_PASSWORD"].type, "string")

    def test_untyped_inline_comment_is_string(self) -> None:
        variables = parse_env_example("NAME=x  # shown in UI\n")
        self.assertEqual(variables["NAME"].type, "string")
        self.assertEqual(variables["NAME"].example, "x")

    def test_export_prefix_and_blank_lines(self) -> None:
        variables = parse_env_example("\n\nexport PORT=1 # type: int\n")
        self.assertEqual((variables["PORT"].type, variables["PORT"].line), ("int", 3))

    def test_hash_without_space_is_part_of_value(self) -> None:
        self.assertEqual(parse_env_example("X=a#b\n")["X"].example, "a#b")

    def test_single_quoted_value_keeps_hash(self) -> None:
        self.assertEqual(parse_env_example("X='a # b'\n")["X"].example, "a # b")

    def test_empty_text(self) -> None:
        self.assertEqual(parse_env_example(""), {})

    def test_unknown_annotation_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("X=1  # type: float\n")

    def test_malformed_line_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("ok=1\nnot an assignment\n")

    def test_unterminated_quote_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example('X="open\n')

    def test_text_after_closing_quote_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("X='a' b\n")

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("X=1\nX=2\n")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"X=1")


class TestLoadFile(unittest.TestCase):
    def test_loads_file_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("PORT=8000  # type: int\n")
            variables = load_env_example(path)
            self.assertEqual((variables["PORT"].type, variables["PORT"].example), ("int", "8000"))

    def test_accepts_path_like(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("A=1\n")
            self.assertEqual(list(load_env_example(os.fspath(path))), ["A"])

    def test_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_env_example(os.path.join(directory, "absent.example"))

    def test_non_path_rejected(self) -> None:
        with self.assertRaises(TypeError):
            load_env_example(42)  # type: ignore[arg-type]

    def test_malformed_file_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("broken line\n")
            with self.assertRaises(ValueError):
                load_env_example(path)


class TestValidConfig(unittest.TestCase):
    def test_good_config_is_ok(self) -> None:
        report = check_env_contract(EXAMPLE, GOOD_ENV)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual((report.documented, report.provided), (6, 6))

    def test_empty_contract_and_environment(self) -> None:
        report = check_env_contract("", {})
        self.assertTrue(report.ok)
        self.assertEqual((report.documented, report.provided), (0, 0))

    def test_boolean_spellings_accepted(self) -> None:
        for value in ["true", "FALSE", "Yes", "off", "1", "0"]:
            with self.subTest(value=value):
                report = check_env_contract("D=x  # type: bool\n", {"D": value})
                self.assertTrue(report.ok)

    def test_int_and_url_boundaries(self) -> None:
        contract = "N=1  # type: int\nU=x  # type: url\n"
        self.assertTrue(check_env_contract(contract, {"N": "-0", "U": "http://a"}).ok)
        self.assertTrue(check_env_contract(contract, {"N": "+7", "U": "ftp://h/p"}).ok)


class TestMissingKeys(unittest.TestCase):
    def test_absent_variable_is_missing(self) -> None:
        report = check_env_contract("PORT=1  # type: int\n", {})
        self.assertEqual(kinds(report), ["missing"])
        self.assertEqual(report.findings[0].variable, "PORT")
        self.assertFalse(report.ok)

    def test_empty_value_counts_as_missing(self) -> None:
        report = check_env_contract("PORT=1  # type: int\n", {"PORT": ""})
        self.assertEqual(kinds(report), ["missing"])

    def test_missing_sorted_by_name(self) -> None:
        report = check_env_contract("B=1\nA=1\n", {})
        self.assertEqual([f.variable for f in report.findings], ["A", "B"])


class TestExtraKeys(unittest.TestCase):
    def test_undocumented_variable_is_extra(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1", "ZED": "x", "BETA": "y"})
        self.assertEqual(kinds(report), ["extra", "extra"])
        self.assertEqual([f.variable for f in report.findings], ["BETA", "ZED"])
        self.assertEqual(report.provided, 3)

    def test_extra_secret_is_masked(self) -> None:
        report = check_env_contract("", {"STRIPE_KEY": "sk-live-abc"})
        self.assertEqual(kinds(report), ["extra"])
        self.assertNotIn("sk-live-abc", render_report(report))
        self.assertIn(MASK, report.findings[0].message)


class TestTypeErrors(unittest.TestCase):
    def test_bad_int(self) -> None:
        report = check_env_contract("PORT=1  # type: int\n", {"PORT": "4.2"})
        self.assertEqual(kinds(report), ["type_mismatch"])
        self.assertEqual(report.findings[0].variable, "PORT")
        self.assertIn("4.2", report.findings[0].message)

    def test_bad_bool(self) -> None:
        report = check_env_contract("D=x  # type: bool\n", {"D": "maybe"})
        self.assertEqual(kinds(report), ["type_mismatch"])

    def test_bad_url(self) -> None:
        report = check_env_contract("U=x  # type: url\n", {"U": "localhost:5432"})
        self.assertEqual(kinds(report), ["type_mismatch"])

    def test_string_accepts_anything(self) -> None:
        self.assertTrue(check_env_contract("S=x\n", {"S": "anything at all"}).ok)

    def test_findings_sorted_by_kind_then_name(self) -> None:
        contract = "B=1  # type: int\nA=1\nC=x  # type: url\n"
        report = check_env_contract(contract, {"B": "x", "C": "nope", "Z": "1"})
        self.assertEqual(
            [(f.kind, f.variable) for f in report.findings],
            [("missing", "A"), ("type_mismatch", "B"), ("type_mismatch", "C"), ("extra", "Z")],
        )

    def test_environ_validation(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {1: "x"})  # type: ignore[dict-item]


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotation_is_sensitive(self) -> None:
        self.assertTrue(is_sensitive("PLAIN", "secret"))

    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "api_token", "CLIENT_SECRET", "PRIVATE_KEY", "AWS_CREDENTIAL_FILE"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name, "string"))

    def test_ordinary_names_not_sensitive(self) -> None:
        for name in ["PORT", "APP_NAME", "MONKEY_BUSINESS"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name, "string"))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("DB_PASSWORD", "string", "pw"), MASK)
        self.assertEqual(mask_value("PORT", "int", "80"), "80")

    def test_secret_value_never_in_findings(self) -> None:
        report = check_env_contract("API_TOKEN=x  # type: secret\nDB_PASSWORD=y\n", {"API_TOKEN": "tok-abc", "DB_PASSWORD": "pw-xyz"})
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())

    def test_secret_type_mismatch_is_masked(self) -> None:
        # Secrets are any non-empty value, so a type mismatch cannot occur, but
        # a sensitive int-typed name must still be masked in its message.
        report = check_env_contract("DB_PASSWORD=x  # type: int\n", {"DB_PASSWORD": "hunter2"})
        self.assertEqual(kinds(report), ["type_mismatch"])
        rendered = render_report(report)
        self.assertNotIn("hunter2", rendered)
        self.assertIn(MASK, rendered)

    def test_secret_extra_and_mismatch_never_leak(self) -> None:
        contract = "PORT=1  # type: int\n"
        environ = {"PORT": "oops-secret-1", "API_TOKEN": "leak-me-2"}
        rendered = render_report(check_env_contract(contract, environ))
        self.assertNotIn("leak-me-2", rendered)
        self.assertIn("API_TOKEN", rendered)
        self.assertIn(MASK, rendered)


class TestRender(unittest.TestCase):
    def test_ok_report(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1"})
        self.assertEqual(render_report(report), "documented=1 provided=1 status=ok\n")

    def test_failed_report_lists_findings(self) -> None:
        report = check_env_contract("A=1\nB=1  # type: int\n", {"B": "x"})
        self.assertEqual(
            render_report(report),
            "missing: A is documented in .env.example but not set\n"
            "type_mismatch: B value 'x' is not a valid int\n"
            "documented=2 provided=1 status=2 finding(s)\n",
        )


if __name__ == "__main__":
    unittest.main()
