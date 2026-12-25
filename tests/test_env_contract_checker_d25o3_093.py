import os
import pathlib
import tempfile
import unittest

from repo_ready.env_contract_checker_d25o3_093 import (
    MASK,
    EnvCheckReport,
    EnvContractError,
    ExampleEntry,
    check_env_contract,
    is_secret,
    is_sensitive_name,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# Service configuration
APP_NAME="Repo Ready"  # shown in the UI
PORT=8000 # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://db.internal/app' # type: url
export API_TOKEN=changeme # type: secret
LOG_LEVEL=info
"""

GOOD = {
    "APP_NAME": "Repo Ready",
    "PORT": "9000",
    "DEBUG": "YES",
    "DATABASE_URL": "https://example.com/x",
    "API_TOKEN": "s3cr3t-value",
    "LOG_LEVEL": "debug",
}


class TestParsing(unittest.TestCase):
    def test_entries_and_annotations(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            sorted(entries),
            ["API_TOKEN", "APP_NAME", "DATABASE_URL", "DEBUG", "LOG_LEVEL", "PORT"],
        )
        self.assertEqual(entries["PORT"], ExampleEntry("PORT", "8000", "int", 3))
        self.assertEqual(entries["APP_NAME"], ExampleEntry("APP_NAME", "Repo Ready", None, 2))
        self.assertEqual(entries["DATABASE_URL"].value, "postgres://db.internal/app")
        self.assertEqual(entries["DATABASE_URL"].annotation, "url")
        self.assertEqual(entries["API_TOKEN"].annotation, "secret")
        self.assertEqual(entries["API_TOKEN"].line, 6)

    def test_quoted_value_keeps_hash(self) -> None:
        entries = parse_env_example("NAME='a # b'\n")
        self.assertEqual(entries["NAME"].value, "a # b")
        self.assertIsNone(entries["NAME"].annotation)

    def test_hash_without_space_is_part_of_value(self) -> None:
        self.assertEqual(parse_env_example("PORT=80#x\n")["PORT"].value, "80#x")

    def test_empty_value_and_empty_text(self) -> None:
        self.assertEqual(parse_env_example("EMPTY=\n")["EMPTY"].value, "")
        self.assertEqual(parse_env_example(""), {})
        self.assertEqual(parse_env_example("# only a comment\n\n"), {})

    def test_bom_and_crlf_tolerated(self) -> None:
        entries = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\nB=2\r\n")
        self.assertEqual(sorted(entries), ["A", "B"])
        self.assertEqual(entries["B"].line, 2)

    def test_annotation_is_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("N=1 # type: INT\n")["N"].annotation, "int")

    def test_malformed_line_rejected(self) -> None:
        for text in ["not an assignment\n", "1BAD=x\n", 'Q="open\n', "T='a' b\n"]:
            with self.subTest(text=text):
                with self.assertRaises(EnvContractError):
                    parse_env_example(text)

    def test_unknown_annotation_rejected(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example("X=1 # type: list\n")

    def test_duplicate_key_rejected_with_line_number(self) -> None:
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example("A=1\nA=2\n")
        self.assertIn("line 2", str(ctx.exception))

    def test_non_text_template_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestParseFile(unittest.TestCase):
    def test_reads_example_file_from_str_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(EXAMPLE)
            entries = parse_env_example_file(path)
        self.assertEqual(entries, parse_env_example(EXAMPLE))

    def test_reads_example_file_from_pathlib_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / ".env.example"
            path.write_text("PORT=1 # type: int\n", encoding="utf-8")
            entries = parse_env_example_file(path)
        self.assertEqual(entries["PORT"].annotation, "int")

    def test_missing_file_raises_oserror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                parse_env_example_file(os.path.join(tmp, "absent.env"))

    def test_malformed_file_raises_contract_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("not valid\n")
            with self.assertRaises(EnvContractError):
                parse_env_example_file(path)

    def test_non_path_argument_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_is_ok(self) -> None:
        report = check_env_contract(EXAMPLE, GOOD)
        self.assertEqual(report, EnvCheckReport((), (), ()))
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics(), ())

    def test_valid_integer_negative_and_bool_forms(self) -> None:
        text = "N=1 # type: int\nB=0 # type: bool\n"
        report = check_env_contract(text, {"N": "-42", "B": "off"})
        self.assertTrue(report.ok)

    def test_empty_template_and_empty_candidate(self) -> None:
        report = check_env_contract("", {})
        self.assertEqual(report, EnvCheckReport((), (), ()))


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_keys_sorted(self) -> None:
        candidate = {k: v for k, v in GOOD.items() if k not in ("PORT", "APP_NAME")}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(report.missing_required, ("APP_NAME", "PORT"))
        self.assertEqual(report.extra_undocumented, ())
        self.assertEqual(report.type_errors, ())
        self.assertFalse(report.ok)

    def test_extra_undocumented_keys_sorted(self) -> None:
        candidate = dict(GOOD, ZED="1", ALPHA="2")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(report.extra_undocumented, ("ALPHA", "ZED"))
        self.assertEqual(report.missing_required, ())
        self.assertFalse(report.ok)

    def test_empty_candidate_reports_every_key_missing(self) -> None:
        report = check_env_contract(EXAMPLE, {})
        self.assertEqual(len(report.missing_required), 6)
        self.assertEqual(report.type_errors, ())

    def test_diagnostics_lines(self) -> None:
        report = check_env_contract("A=1\n", {"B": "x"})
        self.assertEqual(
            report.diagnostics(),
            ("missing required variable: A", "undocumented variable: B"),
        )


class TestTypeErrors(unittest.TestCase):
    def test_integer_mismatch(self) -> None:
        for value in ["4.2", "abc", "", " 1"]:
            with self.subTest(value=value):
                report = check_env_contract("PORT=1 # type: int\n", {"PORT": value})
                self.assertEqual([m.key for m in report.type_errors], ["PORT"])
                self.assertEqual(report.type_errors[0].expected, "int")
                self.assertFalse(report.type_errors[0].masked)

    def test_bool_mismatch(self) -> None:
        report = check_env_contract("DEBUG=false # type: bool\n", {"DEBUG": "maybe"})
        self.assertEqual(report.type_errors[0].shown, "'maybe'")
        self.assertEqual(report.type_errors[0].message, "DEBUG expects bool, got 'maybe'")

    def test_url_mismatch(self) -> None:
        for value in ["localhost", "", "://x"]:
            with self.subTest(value=value):
                report = check_env_contract("URL=http://a # type: url\n", {"URL": value})
                self.assertEqual([m.key for m in report.type_errors], ["URL"])

    def test_unannotated_and_secret_annotated_are_not_type_checked(self) -> None:
        report = check_env_contract("A=1\nB=2 # type: secret\n", {"A": "", "B": ""})
        self.assertEqual(report.type_errors, ())

    def test_type_errors_sorted_by_key(self) -> None:
        text = "Z=1 # type: int\nA=1 # type: int\n"
        report = check_env_contract(text, {"Z": "x", "A": "y"})
        self.assertEqual([m.key for m in report.type_errors], ["A", "Z"])


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_name_detection(self) -> None:
        self.assertTrue(is_sensitive_name("db_password"))
        self.assertTrue(is_sensitive_name("GITHUB_TOKEN"))
        self.assertTrue(is_sensitive_name("stripe_api_key_v2"))
        self.assertFalse(is_sensitive_name("PORT"))

    def test_is_secret_uses_annotation_or_name(self) -> None:
        self.assertTrue(is_secret("PLAIN", "secret"))
        self.assertTrue(is_secret("DB_PASSWORD", None))
        self.assertFalse(is_secret("PLAIN", None))
        self.assertFalse(is_secret("PLAIN", "int"))

    def test_secret_annotated_key_value_never_in_diagnostics(self) -> None:
        candidate = dict(GOOD, API_TOKEN="")
        report = check_env_contract(EXAMPLE, dict(candidate, EXTRA_SECRET_LEAK="x"))
        rendered = "\n".join(report.diagnostics())
        self.assertNotIn("s3cr3t-value", rendered)

    def test_secret_named_key_type_error_is_masked(self) -> None:
        raw = "leaky-value-123"
        report = check_env_contract("DB_PASSWORD=x # type: int\n", {"DB_PASSWORD": raw})
        self.assertEqual(len(report.type_errors), 1)
        mismatch = report.type_errors[0]
        self.assertTrue(mismatch.masked)
        self.assertEqual(mismatch.shown, MASK)
        self.assertNotIn(raw, mismatch.message)
        self.assertNotIn(raw, "\n".join(report.diagnostics()))

    def test_masked_mismatch_message_format(self) -> None:
        report = check_env_contract("API_TOKEN=x # type: int\n", {"API_TOKEN": "hunter"})
        self.assertEqual(report.type_errors[0].message, f"API_TOKEN expects int, got {MASK}")

    def test_secret_annotation_on_sensitive_name_only_masked_when_checked(self) -> None:
        report = check_env_contract("TOKEN_URL=x # type: url\n", {"TOKEN_URL": "nope"})
        self.assertTrue(report.type_errors[0].masked)
        self.assertEqual(report.type_errors[0].shown, MASK)

    def test_non_secret_values_are_shown(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertIn("'abc'", report.diagnostics()[0])

    def test_secret_value_absent_from_extra_and_missing_diagnostics(self) -> None:
        report = check_env_contract("A=1\n", {"SERVICE_SECRET": "top-value"})
        self.assertNotIn("top-value", "\n".join(report.diagnostics()))


class TestInputErrors(unittest.TestCase):
    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A=1"])  # type: ignore[arg-type]

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]

    def test_candidate_keys_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {1: "x"})  # type: ignore[dict-item]

    def test_malformed_template_propagates(self) -> None:
        with self.assertRaises(EnvContractError):
            check_env_contract("bad line\n", {})


if __name__ == "__main__":
    unittest.main()
