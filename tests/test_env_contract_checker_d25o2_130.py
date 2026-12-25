import os
import tempfile
import unittest

from repo_ready.env_contract_checker_d25o2_130 import (
    MASK,
    TYPES,
    ContractResult,
    TypeIssue,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    mask_value,
    parse_env_example,
)

TEMPLATE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app  # type: url
export PORT=8000 # type: int
DEBUG=false # type: bool optional
APP_NAME="Repo Ready # v2"
API_TOKEN=placeholder # type: secret
LOG_LEVEL=info # optional
"""


class TestParseEnvExample(unittest.TestCase):
    def test_entries_in_file_order(self) -> None:
        entries = parse_env_example(TEMPLATE)
        self.assertEqual([entry.name for entry in entries], ["DATABASE_URL", "PORT", "DEBUG", "APP_NAME", "API_TOKEN", "LOG_LEVEL"])
        self.assertEqual([entry.line for entry in entries], [2, 3, 4, 5, 6, 7])

    def test_type_and_required_annotations(self) -> None:
        by_name = {entry.name: entry for entry in parse_env_example(TEMPLATE)}
        self.assertEqual((by_name["DATABASE_URL"].type, by_name["DATABASE_URL"].required), ("url", True))
        self.assertEqual((by_name["PORT"].type, by_name["PORT"].required), ("int", True))
        self.assertEqual((by_name["DEBUG"].type, by_name["DEBUG"].required), ("bool", False))
        self.assertEqual((by_name["APP_NAME"].type, by_name["APP_NAME"].required), (None, True))
        self.assertEqual((by_name["LOG_LEVEL"].type, by_name["LOG_LEVEL"].required), (None, False))

    def test_quoted_value_keeps_hash_and_strips_quotes(self) -> None:
        by_name = {entry.name: entry for entry in parse_env_example(TEMPLATE)}
        self.assertEqual(by_name["APP_NAME"].value, "Repo Ready # v2")

    def test_unquoted_value_drops_inline_comment(self) -> None:
        by_name = {entry.name: entry for entry in parse_env_example(TEMPLATE)}
        self.assertEqual(by_name["PORT"].value, "8000")
        self.assertEqual(by_name["DATABASE_URL"].value, "postgres://localhost:5432/app")

    def test_secret_detection(self) -> None:
        by_name = {entry.name: entry for entry in parse_env_example(TEMPLATE)}
        self.assertTrue(by_name["API_TOKEN"].secret)
        self.assertFalse(by_name["PORT"].secret)
        self.assertTrue(parse_env_example("DB_PASSWORD=x\n")[0].secret)

    def test_empty_and_comment_only_text(self) -> None:
        self.assertEqual(parse_env_example(""), ())
        self.assertEqual(parse_env_example("# nothing\n\n   \n"), ())

    def test_crlf_and_empty_value(self) -> None:
        entries = parse_env_example("A=\r\nB=1\r\n")
        self.assertEqual([(entry.name, entry.value) for entry in entries], [("A", ""), ("B", "1")])

    def test_malformed_line_raises(self) -> None:
        for text in ["not an assignment\n", "1BAD=x\n"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_env_example(text)

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example('A="open\n')

    def test_text_after_closing_quote_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A='a' b\n")

    def test_unknown_type_annotation_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A=1 # type: float\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaises(ValueError) as context:
            parse_env_example("A=1\nA=2\n")
        self.assertIn("line 1", str(context.exception))

    def test_non_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]

    def test_types_constant(self) -> None:
        self.assertEqual(TYPES, ("int", "bool", "url", "secret"))


class TestLoadEnvExample(unittest.TestCase):
    def write_temp(self, content: bytes) -> str:
        handle, path = tempfile.mkstemp(suffix=".env.example")
        with os.fdopen(handle, "wb") as file:
            file.write(content)
        self.addCleanup(os.remove, path)
        return path

    def test_reads_file_path(self) -> None:
        path = self.write_temp(b"PORT=8000 # type: int\nAPI_TOKEN=x # optional\n")
        entries = load_env_example(path)
        self.assertEqual([(e.name, e.value, e.type, e.required) for e in entries], [("PORT", "8000", "int", True), ("API_TOKEN", "x", None, False)])

    def test_accepts_pathlike(self) -> None:
        path = self.write_temp(b"A=1\n")
        self.assertEqual(load_env_example(os.fsdecode(path))[0].name, "A")

    def test_strips_utf8_bom(self) -> None:
        path = self.write_temp("\ufeffA=1\n".encode("utf-8"))
        self.assertEqual([e.name for e in load_env_example(path)], ["A"])

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_env_example(os.path.join(tempfile.gettempdir(), "no-such-env-example-d25o2.env"))

    def test_non_path_raises(self) -> None:
        with self.assertRaises(TypeError):
            load_env_example(42)  # type: ignore[arg-type]

    def test_malformed_file_raises(self) -> None:
        path = self.write_temp(b"bad line\n")
        with self.assertRaises(ValueError):
            load_env_example(path)


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "auth_token", "CLIENT_SECRET", "API_KEY", "APIKEY", "PRIVATE_KEY", "AWS_CREDENTIAL"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_ordinary_names(self) -> None:
        for name in ["PORT", "LOG_LEVEL", "DATABASE_URL"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("API_KEY", "abc123"), MASK)
        self.assertEqual(mask_value("PORT", "8000"), "8000")
        self.assertEqual(MASK, "********")


class TestCheckValid(unittest.TestCase):
    def test_valid_config(self) -> None:
        candidate = {
            "DATABASE_URL": "https://db.example.com/app",
            "PORT": "-8080",
            "DEBUG": "YES",
            "APP_NAME": "Demo",
            "API_TOKEN": "t0ken",
            "LOG_LEVEL": "debug",
        }
        result = check_env_contract(TEMPLATE, candidate)
        self.assertEqual(result, ContractResult((), (), (), ()))
        self.assertTrue(result.ok)

    def test_optional_keys_may_be_absent(self) -> None:
        candidate = {"DATABASE_URL": "https://x.io", "PORT": "1", "APP_NAME": "a", "API_TOKEN": "b"}
        result = check_env_contract(TEMPLATE, candidate)
        self.assertTrue(result.ok)
        self.assertEqual(result.missing, ())

    def test_empty_template_and_candidate(self) -> None:
        result = check_env_contract("", {})
        self.assertTrue(result.ok)
        self.assertEqual(result.diagnostics, ())


class TestCheckMissingAndExtra(unittest.TestCase):
    def test_missing_required_listed_in_template_order(self) -> None:
        result = check_env_contract(TEMPLATE, {"PORT": "1"})
        self.assertEqual(result.missing, ("DATABASE_URL", "APP_NAME", "API_TOKEN"))
        self.assertFalse(result.ok)
        self.assertIn("missing required variable DATABASE_URL", result.diagnostics)

    def test_extra_undocumented_sorted(self) -> None:
        candidate = {"DATABASE_URL": "https://x.io", "PORT": "1", "APP_NAME": "a", "API_TOKEN": "b", "ZED": "1", "ALPHA": "2"}
        result = check_env_contract(TEMPLATE, candidate)
        self.assertEqual(result.extra, ("ALPHA", "ZED"))
        self.assertFalse(result.ok)
        self.assertEqual(len(result.diagnostics), 2)

    def test_empty_value_for_required_key_is_present(self) -> None:
        result = check_env_contract("A=1\n", {"A": ""})
        self.assertEqual(result.missing, ())
        self.assertEqual(result.type_errors, ())


class TestCheckTypes(unittest.TestCase):
    def check_one(self, annotation: str, value: str) -> ContractResult:
        return check_env_contract(f"V=x # type: {annotation}\n", {"V": value})

    def test_valid_values_per_type(self) -> None:
        cases = [("int", "42"), ("int", "+7"), ("bool", "off"), ("bool", "False"), ("url", "http://a.b"), ("secret", "x")]
        for annotation, value in cases:
            with self.subTest(annotation=annotation, value=value):
                self.assertTrue(self.check_one(annotation, value).ok)

    def test_invalid_values_per_type(self) -> None:
        cases = [("int", "4.2"), ("int", ""), ("bool", "maybe"), ("url", "localhost"), ("url", "://x"), ("secret", "")]
        for annotation, value in cases:
            with self.subTest(annotation=annotation, value=value):
                result = self.check_one(annotation, value)
                shown = MASK if annotation == "secret" else value
                self.assertEqual(result.type_errors, (TypeIssue("V", annotation, shown),))
                self.assertFalse(result.ok)

    def test_type_error_message(self) -> None:
        result = check_env_contract("PORT=1 # type: int\n", {"PORT": "abc"})
        self.assertEqual(result.diagnostics, ("PORT is not a valid int (value abc)",))

    def test_wrong_type_is_masked_for_secret_name(self) -> None:
        raw = "hunter2-raw"
        result = check_env_contract("DB_PASSWORD=x # type: int\n", {"DB_PASSWORD": raw})
        self.assertEqual(result.type_errors, (TypeIssue("DB_PASSWORD", "int", MASK),))
        self.assertTrue(all(raw not in message for message in result.diagnostics))

    def test_wrong_type_is_masked_for_secret_annotation(self) -> None:
        raw = "plain-secret-value"
        result = check_env_contract("TOKEN_X=y # type: url\n", {"TOKEN_X": raw})
        self.assertEqual(result.type_errors, (TypeIssue("TOKEN_X", "url", MASK),))
        self.assertTrue(all(raw not in message for message in result.diagnostics))


class TestSecretMaskingOutput(unittest.TestCase):
    def test_extra_secret_value_never_printed(self) -> None:
        raw = "s3cr3t-value-xyz"
        result = check_env_contract("A=1\n", {"A": "1", "STRIPE_API_KEY": raw})
        self.assertEqual(result.extra, ("STRIPE_API_KEY",))
        self.assertTrue(all(raw not in message for message in result.diagnostics))

    def test_no_raw_secret_in_any_diagnostic(self) -> None:
        raw = "zz-raw-secret-99"
        result = check_env_contract("API_TOKEN=a # type: int\nDB_PASSWORD=b\n", {"API_TOKEN": raw, "DB_PASSWORD": raw})
        rendered = repr(result)
        self.assertNotIn(raw, rendered)


class TestCandidateValidation(unittest.TestCase):
    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", ["A"])  # type: ignore[arg-type]

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_env_contract("A=1\n", {1: "x"})  # type: ignore[dict-item]

    def test_malformed_template_propagates(self) -> None:
        with self.assertRaises(ValueError):
            check_env_contract("bad line\n", {})


if __name__ == "__main__":
    unittest.main()
