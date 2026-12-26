import os
import tempfile
import unittest
from pathlib import Path

from repo_ready import env_contract_checker_d26o8a_081 as checker
from repo_ready.env_contract_checker_d26o8a_081 import (
    ANNOTATION_TYPES,
    EXTRA_KEY,
    ISSUE_KINDS,
    MASK,
    MISSING_REQUIRED,
    TYPE_MISMATCH,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="Repo Ready"  # plain name
DATABASE_URL= # type: url
PORT=8000 # type: int
DEBUG=false # type: bool
API_KEY=
SIGNING_SALT=abc # type: secret
DB_PASSWORD=https://db.example.com # type: url
"""


def kinds(report: checker.ContractReport) -> list[str]:
    return [issue.kind for issue in report.issues]


class TestModuleSurface(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(ANNOTATION_TYPES, ("int", "bool", "url", "secret"))
        self.assertEqual(ISSUE_KINDS, (MISSING_REQUIRED, EXTRA_KEY, TYPE_MISMATCH))
        self.assertEqual(MASK, "********")


class TestParseTemplate(unittest.TestCase):
    def test_parses_annotations_and_required_flags(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "DATABASE_URL", "PORT", "DEBUG", "API_KEY", "SIGNING_SALT", "DB_PASSWORD"],
        )
        self.assertEqual(specs["APP_NAME"], checker.EnvVarSpec("APP_NAME", 2, "string", False, False))
        self.assertEqual(specs["DATABASE_URL"], checker.EnvVarSpec("DATABASE_URL", 3, "url", True, False))
        self.assertEqual(specs["PORT"], checker.EnvVarSpec("PORT", 4, "int", False, False))
        self.assertEqual(specs["DEBUG"], checker.EnvVarSpec("DEBUG", 5, "bool", False, False))
        self.assertEqual(specs["API_KEY"], checker.EnvVarSpec("API_KEY", 6, "string", True, True))
        self.assertEqual(specs["SIGNING_SALT"], checker.EnvVarSpec("SIGNING_SALT", 7, "string", False, True))
        self.assertEqual(specs["DB_PASSWORD"], checker.EnvVarSpec("DB_PASSWORD", 8, "url", False, True))

    def test_empty_and_comment_only_text(self) -> None:
        self.assertEqual(parse_env_example(""), {})
        self.assertEqual(parse_env_example("# only a comment\n\n"), {})

    def test_quoted_value_keeps_hash_and_annotation_after_quotes(self) -> None:
        specs = parse_env_example('A="x # y"\nB=\'z\' # type: int\n')
        self.assertFalse(specs["A"].required)
        self.assertEqual(specs["B"].kind, "int")

    def test_inline_comment_without_annotation_is_string(self) -> None:
        specs = parse_env_example("NAME=abc # just a note\n")
        self.assertEqual(specs["NAME"].kind, "string")
        self.assertFalse(specs["NAME"].secret)

    def test_annotation_is_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("N=1 # TYPE: INT\n")["N"].kind, "int")

    def test_malformed_lines_raise(self) -> None:
        for text in [
            "not an assignment\n",
            "1BAD=x\n",
            'Q="open\n',
            "T='a' b\n",
            "A=1 # type: float\n",
        ]:
            with self.subTest(text=text):
                with self.assertRaises(EnvExampleError):
                    parse_env_example(text)

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("A=1\nA=2\n")
        self.assertIn("line 2", str(ctx.exception))

    def test_error_message_does_not_echo_value(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example('TOKEN="hunter2\n')
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_string_text_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestParseFile(unittest.TestCase):
    def test_parses_file_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text("PORT=8000 # type: int\nAPI_KEY=\n", encoding="utf-8")
            specs = parse_env_example_file(path)
            self.assertEqual(list(specs), ["PORT", "API_KEY"])
            self.assertEqual(specs["PORT"].kind, "int")
            self.assertTrue(specs["API_KEY"].required)
            self.assertTrue(specs["API_KEY"].secret)

    def test_accepts_string_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            Path(path).write_text("A=1\n", encoding="utf-8")
            self.assertEqual(list(parse_env_example_file(path)), ["A"])

    def test_missing_file_raises_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                parse_env_example_file(Path(tmp) / "absent.example")

    def test_malformed_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text("oops\n", encoding="utf-8")
            with self.assertRaises(EnvExampleError):
                parse_env_example_file(path)

    def test_path_must_be_string_or_path(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]


class TestSensitiveNames(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "api_token", "CLIENT_SECRET", "APIKEY", "MY_API_KEY", "PRIVATE_KEY", "AWS_CREDENTIAL"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_plain_names(self) -> None:
        for name in ["PORT", "DATABASE_URL", "DEBUG"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("API_KEY", "abc", False), MASK)
        self.assertEqual(mask_value("PORT", "abc", True), MASK)
        self.assertEqual(mask_value("PORT", "80x", False), "'80x'")


class TestValidConfig(unittest.TestCase):
    def test_full_valid_candidate(self) -> None:
        candidate = {
            "APP_NAME": "Demo",
            "DATABASE_URL": "postgres://localhost/app",
            "PORT": "-80",
            "DEBUG": "YES",
            "API_KEY": "k",
            "SIGNING_SALT": "s",
            "DB_PASSWORD": "https://x.example",
        }
        report = check_env_contract(EXAMPLE, candidate)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.render(), "")

    def test_optional_keys_may_be_absent(self) -> None:
        report = check_env_contract(EXAMPLE, {"DATABASE_URL": "https://a.b", "API_KEY": "k"})
        self.assertTrue(report.ok)

    def test_empty_candidate_value_counts_as_unset(self) -> None:
        report = check_env_contract("PORT=8000 # type: int\n", {"PORT": ""})
        self.assertTrue(report.ok)

    def test_empty_contract_and_candidate(self) -> None:
        self.assertTrue(check_env_contract("", {}).ok)


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        report = check_env_contract(EXAMPLE, {"DATABASE_URL": "https://a.b"})
        self.assertEqual(kinds(report), [MISSING_REQUIRED])
        self.assertEqual(report.issues[0].name, "API_KEY")
        self.assertEqual(report.issues[0].message, "API_KEY is required but not set")
        self.assertFalse(report.ok)

    def test_required_key_set_to_empty_is_missing(self) -> None:
        report = check_env_contract("A=\n", {"A": ""})
        self.assertEqual(kinds(report), [MISSING_REQUIRED])

    def test_extra_undocumented_key(self) -> None:
        report = check_env_contract("A=1\n", {"A": "1", "ZED": "x", "BETA": "y"})
        self.assertEqual([(i.kind, i.name) for i in report.issues], [(EXTRA_KEY, "BETA"), (EXTRA_KEY, "ZED")])
        self.assertEqual(report.issues[0].message, "BETA is set but not documented in .env.example")

    def test_extra_secret_value_is_not_echoed(self) -> None:
        report = check_env_contract("", {"STRAY_TOKEN": "hunter2"})
        self.assertEqual(kinds(report), [EXTRA_KEY])
        self.assertNotIn("hunter2", report.render())

    def test_issue_order_missing_then_type_then_extra(self) -> None:
        contract = "A=\nB=1 # type: int\nC=\n"
        report = check_env_contract(contract, {"B": "x", "Z": "1"})
        self.assertEqual(
            [(i.kind, i.name) for i in report.issues],
            [(MISSING_REQUIRED, "A"), (TYPE_MISMATCH, "B"), (MISSING_REQUIRED, "C"), (EXTRA_KEY, "Z")],
        )


class TestTypeMismatch(unittest.TestCase):
    def check(self, annotation: str, value: str) -> list[str]:
        return kinds(check_env_contract(f"V=1 # type: {annotation}\n", {"V": value}))

    def test_valid_values(self) -> None:
        for annotation, value in [
            ("int", "0"),
            ("int", "+12"),
            ("bool", "off"),
            ("bool", "False"),
            ("url", "https://example.com/path"),
            ("secret", "anything"),
        ]:
            with self.subTest(annotation=annotation, value=value):
                self.assertEqual(self.check(annotation, value), [])

    def test_invalid_values(self) -> None:
        for annotation, value in [
            ("int", "4.2"),
            ("int", "abc"),
            ("bool", "maybe"),
            ("url", "localhost"),
            ("url", "://missing-scheme"),
        ]:
            with self.subTest(annotation=annotation, value=value):
                self.assertEqual(self.check(annotation, value), [TYPE_MISMATCH])

    def test_message_shows_repr_for_plain_value(self) -> None:
        report = check_env_contract("PORT=8000 # type: int\n", {"PORT": "80x"})
        self.assertEqual(report.issues[0].message, "PORT must be a valid int, got '80x'")

    def test_sensitive_name_value_is_masked(self) -> None:
        report = check_env_contract("DB_PASSWORD=https://db # type: url\n", {"DB_PASSWORD": "localhost-pw"})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertIn(MASK, report.issues[0].message)
        self.assertNotIn("localhost-pw", report.render())

    def test_non_secret_mismatch_shows_value(self) -> None:
        report = check_env_contract("ENDPOINT=https://a.b # type: url\n", {"ENDPOINT": "nope"})
        self.assertEqual(report.issues[0].message, "ENDPOINT must be a valid url, got 'nope'")

    def test_secret_name_url_mismatch_is_masked(self) -> None:
        report = check_env_contract("CALLBACK_TOKEN=https://a.b # type: url\n", {"CALLBACK_TOKEN": "nope"})
        self.assertEqual(kinds(report), [TYPE_MISMATCH])
        self.assertEqual(report.issues[0].message, f"CALLBACK_TOKEN must be a valid url, got {MASK}")
        self.assertNotIn("nope", report.render())


class TestSecretMaskingEverywhere(unittest.TestCase):
    def test_secret_values_never_appear_in_render(self) -> None:
        secret_value = "s3cr3t-value-123"
        contract = "API_KEY=\nDB_PASSWORD=https://db # type: url\nSALT=a # type: secret\n"
        candidate = {"API_KEY": secret_value, "DB_PASSWORD": secret_value, "SALT": secret_value, "EXTRA_TOKEN": secret_value}
        report = check_env_contract(contract, candidate)
        self.assertNotIn(secret_value, report.render())
        for issue in report.issues:
            self.assertNotIn(secret_value, issue.message)

    def test_mask_value_hides_secret_annotation(self) -> None:
        self.assertEqual(mask_value("SALT", "plain", True), MASK)


class TestInputValidation(unittest.TestCase):
    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A=1"])  # type: ignore[arg-type]

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {1: "1"})  # type: ignore[dict-item]

    def test_example_text_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(None, {})  # type: ignore[arg-type]

    def test_malformed_template_propagates(self) -> None:
        with self.assertRaises(EnvExampleError):
            check_env_contract("bad line\n", {})


if __name__ == "__main__":
    unittest.main()
