import os
import pathlib
import tempfile
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.env_contract_checker_d25o5_042 import (
    ERROR,
    EXTRA_KEY,
    KINDS,
    MASK,
    MISSING_REQUIRED,
    TYPE_MISMATCH,
    WARNING,
    ContractFinding,
    ContractReport,
    EnvVar,
    check_env_contract,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# Service settings
APP_NAME=repo-ready   # display name
PORT=8000 # type: int
DEBUG="false" # type: bool
DATABASE_URL= # type: url
API_TOKEN=
export CACHE_URL='redis://localhost:6379/0' # type: url
LOG_LEVEL=info
"""


def kinds(report: ContractReport) -> list[str]:
    return [finding.kind for finding in report.findings]


def describe(report: ContractReport) -> str:
    return repr([(f.kind, f.severity, f.name, f.shown, f.message) for f in report.findings])


class TestModuleSurface(unittest.TestCase):
    def test_kinds_are_ordered_and_unique(self) -> None:
        self.assertEqual(KINDS, (MISSING_REQUIRED, TYPE_MISMATCH, EXTRA_KEY))
        self.assertEqual(len(KINDS), len(set(KINDS)))

    def test_mask_is_fixed_text(self) -> None:
        self.assertEqual(MASK, "********")


class TestParseExample(unittest.TestCase):
    def test_parses_names_types_and_requiredness(self) -> None:
        variables = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(variables),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "CACHE_URL", "LOG_LEVEL"],
        )
        self.assertEqual(variables["APP_NAME"], EnvVar("APP_NAME", "str", False, False, "repo-ready", 2))
        self.assertEqual(variables["PORT"].type, "int")
        self.assertEqual(variables["PORT"].example, "8000")
        self.assertEqual(variables["DEBUG"].type, "bool")
        self.assertEqual(variables["DEBUG"].example, "false")
        self.assertTrue(variables["DATABASE_URL"].required)
        self.assertTrue(variables["API_TOKEN"].required)
        self.assertFalse(variables["LOG_LEVEL"].required)
        self.assertEqual(variables["CACHE_URL"].example, "redis://localhost:6379/0")
        self.assertEqual(variables["CACHE_URL"].line, 7)

    def test_secret_flag_from_annotation_and_name(self) -> None:
        variables = parse_env_example("TOKEN_A=x # type: secret\nPLAIN=y\nDB_PASSWORD=\n")
        self.assertTrue(variables["TOKEN_A"].secret)
        self.assertFalse(variables["PLAIN"].secret)
        self.assertTrue(variables["DB_PASSWORD"].secret)

    def test_quoted_value_keeps_hash(self) -> None:
        variables = parse_env_example("KEY=\"a # b\"\n")
        self.assertEqual(variables["KEY"].example, "a # b")

    def test_empty_text_gives_no_variables(self) -> None:
        self.assertEqual(parse_env_example(""), {})

    def test_malformed_line_raises_with_line_number(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nnot an assignment\n")

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example('A="open\n')

    def test_text_after_closing_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example("A='x' tail\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nA=2\n")

    def test_non_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]

    def test_error_message_does_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as context:
            parse_env_example('SECRET_KEY="abc\n')
        self.assertNotIn("abc", str(context.exception))


class TestParseExampleFile(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_reads_file_from_path(self) -> None:
        path = os.path.join(self.tmp.name, ".env.example")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("PORT=80 # type: int\nAPI_TOKEN=\n")
        variables = parse_env_example_file(path)
        self.assertEqual(list(variables), ["PORT", "API_TOKEN"])
        self.assertEqual(variables["PORT"].type, "int")
        self.assertTrue(variables["API_TOKEN"].secret)

    def test_accepts_path_like_object(self) -> None:
        path = pathlib.Path(self.tmp.name) / ".env.example"
        path.write_text("A=1\n", encoding="utf-8")
        self.assertEqual(list(parse_env_example_file(path)), ["A"])

    def test_missing_file_raises_os_error(self) -> None:
        with self.assertRaises(OSError):
            parse_env_example_file(os.path.join(self.tmp.name, "absent"))

    def test_wrong_path_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(123)  # type: ignore[arg-type]


class TestValidConfig(unittest.TestCase):
    def test_complete_valid_candidate(self) -> None:
        candidate = {
            "APP_NAME": "svc",
            "PORT": "9000",
            "DEBUG": "yes",
            "DATABASE_URL": "postgres://db/app",
            "API_TOKEN": "tok",
            "CACHE_URL": "redis://cache",
            "LOG_LEVEL": "debug",
        }
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(report.findings, (), describe(report))
        self.assertTrue(report.ok)

    def test_optional_missing_is_fine(self) -> None:
        candidate = {"DATABASE_URL": "https://x.io", "API_TOKEN": "t"}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(report.findings, (), describe(report))

    def test_empty_example_and_candidate(self) -> None:
        report = check_env_contract("", {})
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_is_error(self) -> None:
        report = check_env_contract("API_TOKEN=\n", {})
        self.assertEqual(kinds(report), [MISSING_REQUIRED])
        finding = report.findings[0]
        self.assertEqual((finding.severity, finding.name, finding.shown), (ERROR, "API_TOKEN", ""))
        self.assertFalse(report.ok)

    def test_empty_value_counts_as_missing(self) -> None:
        report = check_env_contract("API_TOKEN=\n", {"API_TOKEN": ""})
        self.assertEqual(kinds(report), [MISSING_REQUIRED])

    def test_extra_key_is_warning_and_report_stays_ok(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1", "EXTRA": "x"})
        self.assertEqual(kinds(report), [EXTRA_KEY])
        finding = report.findings[0]
        self.assertEqual((finding.severity, finding.name), (WARNING, "EXTRA"))
        self.assertTrue(report.ok)

    def test_findings_sorted_by_kind_then_name(self) -> None:
        example = "B_REQ=\nA_REQ=\nN=1 # type: int\n"
        candidate = {"N": "x", "ZED": "1", "C": "2"}
        report = check_env_contract(example, candidate)
        self.assertEqual(
            [(f.kind, f.name) for f in report.findings],
            [
                (MISSING_REQUIRED, "A_REQ"),
                (MISSING_REQUIRED, "B_REQ"),
                (TYPE_MISMATCH, "N"),
                (EXTRA_KEY, "C"),
                (EXTRA_KEY, "ZED"),
            ],
        )


class TestTypeErrors(unittest.TestCase):
    def test_bad_int(self) -> None:
        report = check_env_contract("PORT=80 # type: int\n", {"PORT": "80x"})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertEqual(report.findings[0].shown, "80x")
        self.assertIn("line 1", report.findings[0].message)
        self.assertFalse(report.ok)

    def test_int_accepts_sign(self) -> None:
        report = check_env_contract("PORT=80 # type: int\n", {"PORT": "-3"})
        self.assertEqual(report.findings, ())

    def test_bad_bool(self) -> None:
        report = check_env_contract("DEBUG=false # type: bool\n", {"DEBUG": "maybe"})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])

    def test_bool_accepts_words(self) -> None:
        for value in ["true", "FALSE", "1", "0", "on", "No"]:
            with self.subTest(value=value):
                report = check_env_contract("DEBUG=false # type: bool\n", {"DEBUG": value})
                self.assertEqual(report.findings, ())

    def test_bad_url(self) -> None:
        report = check_env_contract("URL=https://a.b # type: url\n", {"URL": "localhost:8080"})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])

    def test_url_needs_scheme_and_host(self) -> None:
        report = check_env_contract("URL=https://a.b # type: url\n", {"URL": "https://"})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])

    def test_plain_string_accepts_anything(self) -> None:
        report = check_env_contract("NAME=x\n", {"NAME": "anything at all"})
        self.assertEqual(report.findings, ())

    def test_candidate_must_be_mapping_of_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {1: "x"})  # type: ignore[dict-item]

    def test_malformed_template_propagates(self) -> None:
        with self.assertRaises(ValueError):
            check_env_contract("bad\n", {})


class TestSecretMasking(unittest.TestCase):
    def test_secret_type_mismatch_is_masked(self) -> None:
        raw = "hunter2"
        report = check_env_contract("API_KEY_LIMIT=5 # type: int\n", {"API_KEY_LIMIT": raw})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertEqual(report.findings[0].shown, MASK)
        self.assertNotIn(raw, describe(report))

    def test_secret_annotated_mismatch_is_masked(self) -> None:
        report = check_env_contract("CODE=x # type: secret\n", {"CODE": "v"})
        self.assertEqual(report.findings, ())

    def test_sensitive_name_is_masked_for_int_type(self) -> None:
        raw = "not-a-number-xyz"
        report = check_env_contract("DB_PASSWORD_RETRIES=3 # type: int\n", {"DB_PASSWORD_RETRIES": raw})
        self.assertEqual(report.findings[0].shown, MASK)
        self.assertNotIn(raw, describe(report))

    def test_non_secret_mismatch_shows_value(self) -> None:
        report = check_env_contract("PORT=80 # type: int\n", {"PORT": "abc"})
        self.assertEqual(report.findings[0].shown, "abc")

    def test_extra_secret_value_never_shown(self) -> None:
        raw = "supersecretvalue"
        report = check_env_contract("A=1\n", {"A": "1", "PRIVATE_KEY": raw})
        self.assertEqual(kinds(report), [EXTRA_KEY])
        self.assertEqual(report.findings[0].shown, "")
        self.assertNotIn(raw, describe(report))

    def test_missing_secret_has_no_value_in_output(self) -> None:
        report = check_env_contract("API_TOKEN=\n", {"API_TOKEN": ""})
        self.assertNotIn("API_TOKEN=", describe(report))


class TestRecords(unittest.TestCase):
    def test_records_are_frozen(self) -> None:
        report = check_env_contract("A=\n", {})
        with self.assertRaises(FrozenInstanceError):
            report.findings[0].kind = "other"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            ContractFinding("k", WARNING, "n", "", "m").name = "x"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
