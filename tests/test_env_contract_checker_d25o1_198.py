import os
import tempfile
import unittest

from repo_ready.env_contract_checker_d25o1_198 import (
    MASK,
    EnvContractCheck,
    EnvExampleEntry,
    TypeIssue,
    check_env_contract,
    is_sensitive,
    mask_value,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app # type: url
PORT=8000 # type: int
export DEBUG=false # type: bool
API_TOKEN= # type: secret
APP_NAME="Repo Ready"
"""


class TestParsing(unittest.TestCase):
    def test_entries_in_file_order(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual([e.name for e in entries], ["DATABASE_URL", "PORT", "DEBUG", "API_TOKEN", "APP_NAME"])

    def test_values_types_and_lines(self) -> None:
        entries = {e.name: e for e in parse_env_example(EXAMPLE)}
        self.assertEqual(entries["DATABASE_URL"], EnvExampleEntry("DATABASE_URL", "postgres://localhost:5432/app", "url", 2, False))
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].value, "false")
        self.assertEqual(entries["DEBUG"].line, 4)
        self.assertIsNone(entries["APP_NAME"].type)

    def test_empty_value_is_required(self) -> None:
        entries = {e.name: e for e in parse_env_example(EXAMPLE)}
        self.assertTrue(entries["API_TOKEN"].required)
        self.assertEqual(entries["API_TOKEN"].type, "secret")
        self.assertFalse(entries["PORT"].required)

    def test_quoted_value_keeps_hash_and_strips_quotes(self) -> None:
        entries = parse_env_example("TOKEN='abc # def'\nNAME=\"x # y\" # type: secret\n")
        self.assertEqual(entries[0].value, "abc # def")
        self.assertEqual(entries[1].value, "x # y")
        self.assertEqual(entries[1].type, "secret")

    def test_hash_without_space_is_part_of_value(self) -> None:
        entries = parse_env_example("PORT=80#http\n")
        self.assertEqual(entries[0].value, "80#http")

    def test_empty_and_comment_only_text(self) -> None:
        self.assertEqual(parse_env_example(""), ())
        self.assertEqual(parse_env_example("# only\n\n   \n"), ())

    def test_bom_and_crlf_tolerated(self) -> None:
        entries = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\nB=2\r\n")
        self.assertEqual([e.name for e in entries], ["A", "B"])

    def test_malformed_line_raises(self) -> None:
        for text in ["not an assignment\n", "1BAD=x\n", 'Q="open\n', "T='a' b\n"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A=1\nA=2\n")

    def test_unknown_annotation_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A=1 # type: float\n")

    def test_non_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestParsingFile(unittest.TestCase):
    def test_reads_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(EXAMPLE)
            self.assertEqual(parse_env_example_file(path), parse_env_example(EXAMPLE))

    def test_accepts_pathlike(self) -> None:
        import pathlib

        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / ".env.example"
            path.write_text("PORT=8000 # type: int\n", encoding="utf-8")
            entries = parse_env_example_file(path)
            self.assertEqual([e.name for e in entries], ["PORT"])

    def test_missing_file_raises_oserror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                parse_env_example_file(os.path.join(tmp, "absent.example"))


class TestResultOk(unittest.TestCase):
    def test_ok_false_when_missing(self) -> None:
        self.assertFalse(check_env_contract("A=\n", {}).ok)

    def test_ok_false_when_type_error(self) -> None:
        self.assertFalse(check_env_contract("A=1 # type: int\n", {"A": "x"}).ok)


class TestMasking(unittest.TestCase):
    def test_secret_type_is_sensitive(self) -> None:
        self.assertTrue(is_sensitive("ANYTHING", "secret"))

    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "api_token", "CLIENT_SECRET", "SSH_PRIVATE_KEY", "SESSION_COOKIE", "AUTH_HEADER"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name, None))

    def test_plain_names_not_sensitive(self) -> None:
        self.assertFalse(is_sensitive("PORT", "int"))
        self.assertFalse(is_sensitive("APP_NAME", None))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("API_TOKEN", "hunter2", None), MASK)
        self.assertEqual(mask_value("PORT", "8000", "int"), "'8000'")

    def test_secret_type_mismatch_never_shows_value(self) -> None:
        # A secret is never type-checked, so it cannot produce a type error;
        # but a sensitive integer that is wrong must be masked.
        result = check_env_contract("DB_PASSWORD_LEN=1 # type: int\n", {"DB_PASSWORD_LEN": "hunter2"})
        self.assertEqual(result.type_errors, (TypeIssue("DB_PASSWORD_LEN", "int", MASK),))
        for text in result.diagnostics:
            self.assertNotIn("hunter2", text)


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate(self) -> None:
        candidate = {
            "DATABASE_URL": "https://db.example.com/app",
            "PORT": "9000",
            "DEBUG": "yes",
            "API_TOKEN": "abc",
            "APP_NAME": "Demo",
        }
        result = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(result, EnvContractCheck((), (), (), ()))
        self.assertTrue(result.ok)

    def test_optional_may_be_absent(self) -> None:
        candidate = {"DATABASE_URL": "https://x.io", "API_TOKEN": "t"}
        result = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(result, EnvContractCheck((), (), (), ()))

    def test_empty_candidate_and_empty_contract(self) -> None:
        self.assertEqual(check_env_contract("", {}), EnvContractCheck((), (), (), ()))


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_keys(self) -> None:
        result = check_env_contract(EXAMPLE, {"PORT": "1"})
        self.assertEqual(result.missing_required, ("API_TOKEN",))
        self.assertFalse(result.ok)
        self.assertEqual(result.diagnostics, ("missing required variable API_TOKEN",))

    def test_empty_candidate_value_counts_as_missing(self) -> None:
        result = check_env_contract("A=\n", {"A": ""})
        self.assertEqual(result.missing_required, ("A",))

    def test_optional_empty_is_not_missing(self) -> None:
        result = check_env_contract("A=x\n", {})
        self.assertEqual(result.missing_required, ())
        self.assertTrue(result.ok)

    def test_extra_keys_sorted(self) -> None:
        result = check_env_contract("A=1\n", {"Z": "1", "A": "1", "B": "2"})
        self.assertEqual(result.extra_keys, ("B", "Z"))
        self.assertTrue(result.ok)
        self.assertIn("undocumented variable B='2'", result.diagnostics)

    def test_extra_sensitive_key_is_masked(self) -> None:
        result = check_env_contract("", {"GITHUB_TOKEN": "ghp_123"})
        self.assertEqual(result.extra_keys, ("GITHUB_TOKEN",))
        self.assertEqual(result.diagnostics, (f"undocumented variable GITHUB_TOKEN={MASK}",))
        self.assertNotIn("ghp_123", " ".join(result.diagnostics))


class TestTypeErrors(unittest.TestCase):
    def check(self, var_type: str, value: str) -> EnvContractCheck:
        return check_env_contract(f"V=x # type: {var_type}\n", {"V": value})

    def test_valid_values(self) -> None:
        for var_type, value in [
            ("int", "-42"),
            ("int", "+7"),
            ("bool", "YES"),
            ("bool", "0"),
            ("url", "https://example.com/x"),
        ]:
            with self.subTest(var_type=var_type, value=value):
                self.assertTrue(self.check(var_type, value).ok)

    def test_invalid_values(self) -> None:
        for var_type, value in [
            ("int", "4.2"),
            ("int", "eighty"),
            ("bool", "maybe"),
            ("url", "localhost"),
            ("url", "://nohost"),
        ]:
            with self.subTest(var_type=var_type, value=value):
                result = self.check(var_type, value)
                self.assertFalse(result.ok)
                self.assertEqual(result.type_errors, (TypeIssue("V", var_type, repr(value)),))

    def test_type_error_diagnostic_text(self) -> None:
        result = self.check("int", "abc")
        self.assertEqual(result.diagnostics, ("V expects int, got 'abc'",))

    def test_secret_typed_value_is_never_type_checked(self) -> None:
        result = check_env_contract("K= # type: secret\n", {"K": "anything at all"})
        self.assertEqual(result, EnvContractCheck((), (), (), ()))

    def test_sensitive_name_type_error_is_masked(self) -> None:
        result = check_env_contract("DB_PORT_TOKEN=1 # type: int\n", {"DB_PORT_TOKEN": "s3cr3t"})
        self.assertEqual(result.type_errors, (TypeIssue("DB_PORT_TOKEN", "int", MASK),))
        self.assertNotIn("s3cr3t", result.diagnostics[0])


class TestMaskingInDiagnostics(unittest.TestCase):
    def test_secret_values_never_appear(self) -> None:
        example = "API_TOKEN= # type: secret\nDB_PORT_PASS=8000 # type: int\nDATABASE_URL= # type: url\n"
        candidate = {
            "API_TOKEN": "tok-XYZ",
            "DB_PORT_PASS": "oops-PW",
            "DATABASE_URL": "https://ok.example",
            "EXTRA_PASSWORD": "pw-EXTRA",
        }
        result = check_env_contract(example, candidate)
        rendered = repr(result) + " ".join(result.diagnostics)
        for secret in ["tok-XYZ", "oops-PW", "pw-EXTRA"]:
            with self.subTest(secret=secret):
                self.assertNotIn(secret, rendered)
        self.assertEqual(result.type_errors, (TypeIssue("DB_PORT_PASS", "int", MASK),))
        self.assertEqual(result.extra_keys, ("EXTRA_PASSWORD",))


if __name__ == "__main__":
    unittest.main()
