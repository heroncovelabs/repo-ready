import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.env_contract_checker_d25o5_018 import (
    ANNOTATIONS,
    EXTRA,
    KINDS,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    ContractReport,
    EnvExample,
    check_runtime_env,
    format_report,
    is_sensitive,
    mask_value,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT=8000 # type: int
export DEBUG=false  # type: bool

APP_NAME="Repo Ready"
API_TOKEN="placeholder # not a comment"  # type: secret
"""

GOOD_ENV = {
    "DATABASE_URL": "https://db.example.com/app",
    "PORT": "9000",
    "DEBUG": "Yes",
    "APP_NAME": "Demo",
    "API_TOKEN": "s3cr3t-value",
}


def kinds(report: ContractReport) -> list[str]:
    return [finding.kind for finding in report.findings]


class TestSurface(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(ANNOTATIONS, ("int", "bool", "url", "secret"))
        self.assertEqual(KINDS, ("missing", "type_mismatch", "extra"))
        self.assertEqual(len(set(KINDS)), len(KINDS))


class TestParseEnvExample(unittest.TestCase):
    def test_entries_in_order_with_lines_and_annotations(self) -> None:
        example = parse_env_example(EXAMPLE)
        self.assertIsInstance(example, EnvExample)
        self.assertEqual(
            [(e.name, e.value, e.annotation, e.line) for e in example.entries],
            [
                ("DATABASE_URL", "postgres://localhost:5432/app", "url", 2),
                ("PORT", "8000", "int", 3),
                ("DEBUG", "false", "bool", 4),
                ("APP_NAME", "Repo Ready", "str", 6),
                ("API_TOKEN", "placeholder # not a comment", "secret", 7),
            ],
        )

    def test_get(self) -> None:
        example = parse_env_example(EXAMPLE)
        entry = example.get("PORT")
        self.assertIsNotNone(entry)
        self.assertEqual(entry.value, "8000")
        self.assertIsNone(example.get("MISSING_ONE"))

    def test_empty_template(self) -> None:
        self.assertEqual(parse_env_example("").entries, ())
        self.assertEqual(parse_env_example("# only a comment\n\n").entries, ())

    def test_single_quotes_and_empty_value(self) -> None:
        example = parse_env_example("A='x y'\nB=\n")
        self.assertEqual([(e.name, e.value) for e in example.entries], [("A", "x y"), ("B", "")])

    def test_annotation_with_empty_value(self) -> None:
        entry = parse_env_example("PORT= # type: int\n").entries[0]
        self.assertEqual((entry.value, entry.annotation), ("", "int"))

    def test_non_annotation_comment_is_ignored(self) -> None:
        entry = parse_env_example("NAME=abc # just a note\n").entries[0]
        self.assertEqual((entry.value, entry.annotation), ("abc", "str"))

    def test_bad_type_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("PORT=1  # type: float\n")

    def test_malformed_line_is_value_error_with_line(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("A=1\nnot an assignment\n")
        self.assertIn("line 2", str(ctx.exception))

    def test_unterminated_quote_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example('A="open\n')

    def test_text_after_quote_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A='a' b\n")

    def test_duplicate_key_is_value_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("A=1\nB=2\nA=3\n")
        self.assertIn("line 3", str(ctx.exception))
        self.assertIn("line 1", str(ctx.exception))

    def test_non_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]

    def test_records_are_frozen(self) -> None:
        entry = parse_env_example("A=1\n").entries[0]
        with self.assertRaises(FrozenInstanceError):
            entry.value = "2"  # type: ignore[misc]


class TestParseEnvExampleFile(unittest.TestCase):
    def test_reads_file_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("PORT=8000  # type: int\nAPI_TOKEN=x  # type: secret\n")
            example = parse_env_example_file(path)
            self.assertEqual(
                [(e.name, e.value, e.annotation, e.line) for e in example.entries],
                [("PORT", "8000", "int", 1), ("API_TOKEN", "x", "secret", 2)],
            )

    def test_accepts_path_like(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("A=1\n")
            self.assertEqual(parse_env_example_file(__import__("pathlib").Path(path)).entries[0].value, "1")

    def test_empty_file_has_no_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            open(path, "w", encoding="utf-8").close()
            self.assertEqual(parse_env_example_file(path).entries, ())

    def test_malformed_file_is_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("broken line\n")
            with self.assertRaises(ValueError):
                parse_env_example_file(path)

    def test_missing_file_is_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                parse_env_example_file(os.path.join(tmp, "absent.env"))

    def test_non_path_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]


class TestValidConfigs(unittest.TestCase):
    def test_valid_config_is_ok(self) -> None:
        report = check_runtime_env(parse_env_example(EXAMPLE), GOOD_ENV)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual(format_report(report), "OK")

    def test_extra_key_not_in_example_is_reported(self) -> None:
        env = dict(GOOD_ENV, LOG_LEVEL="debug")
        report = check_runtime_env(parse_env_example(EXAMPLE), env)
        self.assertEqual(kinds(report), [EXTRA])
        self.assertEqual(report.findings[0].variable, "LOG_LEVEL")
        self.assertEqual(report.findings[0].line, 0)
        self.assertEqual(report.findings[0].observed, "debug")
        self.assertFalse(report.ok)

    def test_empty_example_and_empty_env_is_ok(self) -> None:
        self.assertTrue(check_runtime_env(parse_env_example(""), {}).ok)

    def test_empty_example_reports_every_extra_sorted(self) -> None:
        report = check_runtime_env(parse_env_example(""), {"Z": "1", "A": "2"})
        self.assertEqual([f.variable for f in report.findings], ["A", "Z"])
        self.assertEqual(kinds(report), [EXTRA, EXTRA])


class TestMissingKeys(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        env = {k: v for k, v in GOOD_ENV.items() if k != "PORT"}
        report = check_runtime_env(parse_env_example(EXAMPLE), env)
        self.assertEqual(kinds(report), [MISSING])
        finding = report.findings[0]
        self.assertEqual((finding.variable, finding.line, finding.observed), ("PORT", 3, None))
        self.assertIn("PORT", finding.message)

    def test_empty_env_reports_all_documented_missing(self) -> None:
        report = check_runtime_env(parse_env_example(EXAMPLE), {})
        self.assertEqual(kinds(report), [MISSING] * 5)
        self.assertEqual([f.variable for f in report.findings], sorted(["DATABASE_URL", "PORT", "DEBUG", "APP_NAME", "API_TOKEN"]))

    def test_missing_and_extra_together_ordered_by_kind(self) -> None:
        env = {"DATABASE_URL": "https://x.io", "ZZZ": "1"}
        report = check_runtime_env(parse_env_example("DATABASE_URL=\nDEBUG=\n"), env)
        self.assertEqual([(f.kind, f.variable) for f in report.findings], [(MISSING, "DEBUG"), (EXTRA, "ZZZ")])


class TestTypeErrors(unittest.TestCase):
    def check(self, annotation: str, value: str) -> ContractReport:
        example = parse_env_example(f"V=x  # type: {annotation}\n")
        return check_runtime_env(example, {"V": value})

    def test_valid_values_per_type(self) -> None:
        cases = [("int", "-42"), ("int", "+7"), ("bool", "OFF"), ("bool", "1"), ("url", "http://a.b")]
        for annotation, value in cases:
            with self.subTest(annotation=annotation, value=value):
                self.assertTrue(self.check(annotation, value).ok)

    def test_invalid_int(self) -> None:
        for value in ["4.2", "", "abc", " 3"]:
            with self.subTest(value=value):
                self.assertEqual(kinds(self.check("int", value)), [TYPE_MISMATCH])

    def test_invalid_bool(self) -> None:
        self.assertEqual(kinds(self.check("bool", "maybe")), [TYPE_MISMATCH])

    def test_invalid_url(self) -> None:
        for value in ["localhost", "http://", "://x"]:
            with self.subTest(value=value):
                self.assertEqual(kinds(self.check("url", value)), [TYPE_MISMATCH])

    def test_type_mismatch_has_line_and_message(self) -> None:
        report = self.check("int", "oops")
        finding = report.findings[0]
        self.assertEqual((finding.variable, finding.line), ("V", 1))
        self.assertEqual(finding.message, "V is not a valid int")
        self.assertEqual(finding.observed, "oops")

    def test_string_type_accepts_anything(self) -> None:
        example = parse_env_example("V=x\n")
        self.assertTrue(check_runtime_env(example, {"V": "anything at all"}).ok)


class TestMasking(unittest.TestCase):
    RAW = "hunter2-very-secret"

    def test_secret_annotation_value_is_never_printed(self) -> None:
        example = parse_env_example("API_KEY_V2=x  # type: secret\nPORT=1  # type: int\n")
        report = check_runtime_env(example, {"API_KEY_V2": self.RAW, "PORT": "abc"})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertEqual(report.findings[0].variable, "PORT")
        self.assertNotIn(self.RAW, format_report(report))
        self.assertNotIn(self.RAW, repr(report))

    def test_sensitive_named_extra_is_masked(self) -> None:
        report = check_runtime_env(parse_env_example(""), {"DB_PASSWORD": self.RAW, "DEBUG_MODE": "x"})
        by_name = {f.variable: f for f in report.findings}
        self.assertEqual(by_name["DB_PASSWORD"].observed, MASK)
        self.assertEqual(by_name["DEBUG_MODE"].observed, "x")
        self.assertNotIn(self.RAW, format_report(report))

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        example = parse_env_example("AUTH_PORT=1  # type: int\n")
        report = check_runtime_env(example, {"AUTH_PORT": self.RAW})
        self.assertEqual(report.findings[0].observed, MASK)
        self.assertNotIn(self.RAW, format_report(report))

    def test_valid_secret_is_never_printed_even_without_findings(self) -> None:
        example = parse_env_example("API_TOKEN=x  # type: secret\n")
        report = check_runtime_env(example, {"API_TOKEN": self.RAW})
        self.assertTrue(report.ok)
        self.assertEqual(format_report(report), "OK")

    def test_is_sensitive(self) -> None:
        self.assertTrue(is_sensitive("API_TOKEN"))
        self.assertTrue(is_sensitive("db_password"))
        self.assertTrue(is_sensitive("PLAIN", "secret"))
        self.assertTrue(is_sensitive("SIGNING_KEY"))
        self.assertFalse(is_sensitive("PORT"))
        self.assertFalse(is_sensitive("KEYBOARD_LAYOUT"))
        self.assertFalse(is_sensitive("PORT", "int"))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("DB_PASSWORD", "abc"), MASK)
        self.assertEqual(mask_value("PORT", "8000"), "8000")
        self.assertEqual(mask_value("PORT", "abc", "secret"), MASK)


class TestInputValidation(unittest.TestCase):
    def test_example_must_be_env_example(self) -> None:
        with self.assertRaises(TypeError):
            check_runtime_env("A=1", {})  # type: ignore[arg-type]

    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_runtime_env(parse_env_example(""), ["A"])  # type: ignore[arg-type]

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_runtime_env(parse_env_example(""), {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_runtime_env(parse_env_example(""), {1: "a"})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
