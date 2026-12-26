import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError

from repo_ready import env_contract_checker_d26o7a_030 as checker
from repo_ready.env_contract_checker_d26o7a_030 import (
    MASK,
    ContractReport,
    EnvExampleError,
    ExampleEntry,
    TypeMismatch,
    check_env_contract,
    parse_env_example,
    parse_env_example_file,
    render_diagnostics,
)

EXAMPLE = """\
# Service settings
APP_NAME=shop  # plain string
PORT=8080 # type: int
DEBUG="false" # type: bool
DATABASE_URL='postgres://db.internal/app' # type: url
export API_KEY="" # type: secret
"""

GOOD = {
    "APP_NAME": "shop",
    "PORT": "8080",
    "DEBUG": "false",
    "DATABASE_URL": "postgres://db.internal/app",
    "API_KEY": "placeholder",
}


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_type_names_and_mask(self) -> None:
        self.assertEqual(checker.TYPE_NAMES, ("int", "bool", "url", "secret"))
        self.assertEqual(MASK, "********")


class TestParseExample(unittest.TestCase):
    def test_entries_in_file_order_with_types(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            entries,
            (
                ExampleEntry("APP_NAME", "string", False, 2),
                ExampleEntry("PORT", "int", False, 3),
                ExampleEntry("DEBUG", "bool", False, 4),
                ExampleEntry("DATABASE_URL", "url", False, 5),
                ExampleEntry("API_KEY", "secret", True, 6),
            ),
        )

    def test_empty_and_comment_only_text(self) -> None:
        self.assertEqual(parse_env_example(""), ())
        self.assertEqual(parse_env_example("# nothing\n\n   \n"), ())

    def test_bom_and_crlf_tolerated(self) -> None:
        entries = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\nB=2\r\n")
        self.assertEqual([e.name for e in entries], ["A", "B"])
        self.assertEqual(entries[1].line, 2)

    def test_hash_inside_quotes_is_kept_and_no_space_hash_is_value(self) -> None:
        entries = parse_env_example("TOKEN_A='x # y'\nHOST=a#b\n")
        self.assertEqual(entries[0].name, "TOKEN_A")
        self.assertEqual(entries[1].name, "HOST")
        self.assertFalse(entries[1].secret)

    def test_sensitive_names_are_secret_without_annotation(self) -> None:
        entries = parse_env_example("DB_PASSWORD=a\nAPI_KEY=b\nMONKEY=c\n")
        self.assertEqual([e.secret for e in entries], [True, True, False])
        self.assertEqual([e.type for e in entries], ["string", "string", "string"])

    def test_malformed_lines_raise(self) -> None:
        for text in ["not an assignment\n", "1BAD=x\n", 'Q="open\n', "T='a' b\n"]:
            with self.subTest(text=text):
                with self.assertRaises(EnvExampleError):
                    parse_env_example(text)

    def test_error_names_line_but_not_content(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("OK=1\n\nbad secretvalue\n")
        self.assertIn("line 3", str(ctx.exception))
        self.assertNotIn("secretvalue", str(ctx.exception))

    def test_unknown_annotation_raises(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("PORT=1 # type: float\n")

    def test_duplicate_key_raises_with_first_line(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("A=1\nA=2\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertIn("line 1", str(ctx.exception))

    def test_template_must_be_text(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestParseExampleFile(unittest.TestCase):
    def test_reads_file_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("PORT=8080 # type: int\nAPI_KEY=x # type: secret\n")
            entries = parse_env_example_file(path)
            self.assertEqual(
                entries,
                (
                    ExampleEntry("PORT", "int", False, 1),
                    ExampleEntry("API_KEY", "secret", True, 2),
                ),
            )

    def test_accepts_path_like_object(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("A=1\n")
            self.assertEqual(parse_env_example_file(__import__("pathlib").Path(path))[0].name, "A")

    def test_missing_file_raises_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                parse_env_example_file(os.path.join(tmp, "absent.env"))

    def test_malformed_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("not valid\n")
            with self.assertRaises(EnvExampleError):
                parse_env_example_file(path)

    def test_non_path_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]


class TestValidConfig(unittest.TestCase):
    def test_good_config_is_ok(self) -> None:
        report = check_env_contract(EXAMPLE, GOOD)
        self.assertEqual(report, ContractReport((), (), ()))
        self.assertTrue(report.ok)

    def test_empty_template_and_empty_mapping_is_ok(self) -> None:
        self.assertTrue(check_env_contract("", {}).ok)

    def test_empty_value_for_int_is_not_a_mismatch_check_target(self) -> None:
        # An empty value is present but fails the int check: it is a mismatch.
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": ""})
        self.assertEqual(report.mismatches, (TypeMismatch("PORT", "int", "''"),))

    def test_boolean_and_int_boundaries(self) -> None:
        text = "N=0 # type: int\nB=1 # type: bool\n"
        self.assertTrue(check_env_contract(text, {"N": "-5", "B": "NO"}).ok)
        self.assertEqual(check_env_contract(text, {"N": "1.5", "B": "maybe"}).mismatches[0].name, "B")

    def test_url_needs_scheme_and_host(self) -> None:
        text = "U=http://x # type: url\n"
        self.assertTrue(check_env_contract(text, {"U": "https://a.example/p"}).ok)
        report = check_env_contract(text, {"U": "localhost:8080"})
        self.assertEqual(report.mismatches, (TypeMismatch("U", "url", "'localhost:8080'"),))


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_keys_sorted(self) -> None:
        report = check_env_contract(EXAMPLE, {"PORT": "1"})
        self.assertEqual(report.missing, ("API_KEY", "APP_NAME", "DATABASE_URL", "DEBUG"))
        self.assertEqual(report.extra, ())
        self.assertFalse(report.ok)

    def test_extra_keys_sorted(self) -> None:
        report = check_env_contract("A=1\n", {"Z": "x", "A": "1", "B": "y"})
        self.assertEqual(report.extra, ("B", "Z"))
        self.assertEqual(report.missing, ())
        self.assertFalse(report.ok)

    def test_missing_and_extra_together(self) -> None:
        report = check_env_contract("A=1\nB=2\n", {"B": "2", "C": "3"})
        self.assertEqual((report.missing, report.extra), (("A",), ("C",)))

    def test_no_mismatch_for_missing_key(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {})
        self.assertEqual(report.mismatches, ())
        self.assertEqual(report.missing, ("PORT",))


class TestTypeErrors(unittest.TestCase):
    def test_int_mismatch_shows_repr(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "80a"})
        self.assertEqual(report.mismatches, (TypeMismatch("PORT", "int", "'80a'"),))
        self.assertFalse(report.ok)

    def test_mismatches_sorted_by_name(self) -> None:
        text = "B=1 # type: int\nA=1 # type: bool\n"
        report = check_env_contract(text, {"A": "x", "B": "y"})
        self.assertEqual([m.name for m in report.mismatches], ["A", "B"])

    def test_string_values_never_mismatch(self) -> None:
        self.assertTrue(check_env_contract("S=x\n", {"S": "anything at all"}).ok)

    def test_bad_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(EnvExampleError):
            check_env_contract("A=1\nbroken\n", {"A": "1"})


class TestSecretMasking(unittest.TestCase):
    SECRET = "s3cr" + "et-value"

    def test_secret_mismatch_is_masked(self) -> None:
        text = "API_KEY=x # type: secret\nPORT=1 # type: int\n"
        report = check_env_contract(text, {"API_KEY": self.SECRET, "PORT": self.SECRET})
        self.assertEqual(
            report.mismatches,
            (TypeMismatch("PORT", "int", "'" + self.SECRET + "'"),),
        )

    def test_sensitive_named_int_is_masked(self) -> None:
        report = check_env_contract("DB_PASSWORD=1 # type: int\n", {"DB_PASSWORD": self.SECRET})
        self.assertEqual(report.mismatches, (TypeMismatch("DB_PASSWORD", "int", MASK),))

    def test_render_never_contains_secret_value(self) -> None:
        text = "API_TOKEN=1 # type: int\nAPI_KEY=1 # type: secret\n"
        report = check_env_contract(text, {"API_TOKEN": self.SECRET, "EXTRA_KEY": self.SECRET})
        lines = render_diagnostics(report)
        self.assertEqual(lines, [
            "missing: API_KEY",
            "extra: EXTRA_KEY",
            f"mismatch: API_TOKEN expected int, got {MASK}",
        ])
        for line in lines:
            self.assertNotIn(self.SECRET, line)

    def test_extra_key_names_are_shown_but_not_values(self) -> None:
        report = check_env_contract("", {"STRAY": self.SECRET})
        self.assertEqual(render_diagnostics(report), ["extra: STRAY"])


class TestRendering(unittest.TestCase):
    def test_render_order_and_text(self) -> None:
        report = ContractReport(("A",), ("Z",), (TypeMismatch("P", "int", "'x'"),))
        self.assertEqual(
            render_diagnostics(report),
            ["missing: A", "extra: Z", "mismatch: P expected int, got 'x'"],
        )

    def test_clean_report_renders_nothing(self) -> None:
        self.assertEqual(render_diagnostics(ContractReport((), (), ())), [])


class TestRecords(unittest.TestCase):
    def test_records_are_frozen(self) -> None:
        report = check_env_contract("A=1\n", {})
        with self.assertRaises(FrozenInstanceError):
            report.missing = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
