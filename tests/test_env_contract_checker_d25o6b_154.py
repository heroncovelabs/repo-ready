import os
import tempfile
import unittest

from repo_ready import env_contract_checker_d25o6b_154 as checker
from repo_ready.env_contract_checker_d25o6b_154 import (
    CODES,
    MASK,
    TYPES,
    EnvExampleError,
    check_candidate,
    format_diagnostics,
    is_sensitive,
    mask_value,
    parse_env_example,
    parse_env_example_file,
)

TEMPLATE = """\
# Service configuration
DATABASE_URL="postgres://localhost:5432/app" # type: url
PORT=8000 # type: int
DEBUG=false # type: bool
export APP_NAME='Repo # Ready'
API_TOKEN=abc123 # type: secret
"""

GOOD = {
    "DATABASE_URL": "https://db.example.com/app",
    "PORT": "8080",
    "DEBUG": "yes",
    "APP_NAME": "Repo Ready",
    "API_TOKEN": "s3cr3t-value",
}


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_constants(self) -> None:
        self.assertEqual(TYPES, ("str", "int", "bool", "url", "secret"))
        self.assertEqual(CODES, ("missing_key", "type_mismatch", "extra_key"))
        self.assertEqual(MASK, "********")


class TestParseTemplate(unittest.TestCase):
    def test_parses_values_and_types(self) -> None:
        entries = parse_env_example(TEMPLATE)
        self.assertEqual(list(entries), ["DATABASE_URL", "PORT", "DEBUG", "APP_NAME", "API_TOKEN"])
        self.assertEqual(entries["DATABASE_URL"].value, "postgres://localhost:5432/app")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["PORT"].value, "8000")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["APP_NAME"].value, "Repo # Ready")
        self.assertEqual(entries["APP_NAME"].type, "str")
        self.assertEqual(entries["API_TOKEN"].type, "secret")
        self.assertEqual(entries["API_TOKEN"].line, 6)

    def test_empty_template(self) -> None:
        self.assertEqual(parse_env_example(""), {})
        self.assertEqual(parse_env_example("# only a comment\n\n"), {})

    def test_hash_without_space_is_value_text(self) -> None:
        self.assertEqual(parse_env_example("A=x#y\n")["A"].value, "x#y")

    def test_empty_value(self) -> None:
        self.assertEqual(parse_env_example("A=\n")["A"].value, "")

    def test_template_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]

    def test_malformed_line(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("just words\n")
        with self.assertRaises(EnvExampleError):
            parse_env_example("1BAD=x\n")

    def test_unterminated_quote(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example('A="open\n')

    def test_text_after_closing_quote(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("A='a' b\n")

    def test_unknown_annotation(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("A=1 # type: float\n")

    def test_duplicate_key(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("A=1\nA=2\n")
        self.assertIn("line 1", str(ctx.exception))


class TestParseTemplateFile(unittest.TestCase):
    def test_reads_path_and_parses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("PORT=8000 # type: int\nAPI_TOKEN=x # type: secret\n")
            entries = parse_env_example_file(path)
            self.assertEqual(list(entries), ["PORT", "API_TOKEN"])
            self.assertEqual(entries["PORT"].type, "int")
            self.assertEqual(entries["API_TOKEN"].type, "secret")
            self.assertEqual(entries, parse_env_example_file(os.fsencode(path).decode()))

    def test_missing_file_raises_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(OSError):
                parse_env_example_file(os.path.join(directory, "absent.env"))

    def test_malformed_file_raises_template_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("not an assignment\n")
            with self.assertRaises(EnvExampleError):
                parse_env_example_file(path)

    def test_path_must_be_string_or_path(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example_file(42)  # type: ignore[arg-type]


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_has_no_diagnostics(self) -> None:
        result = check_candidate(TEMPLATE, GOOD)
        self.assertEqual(result.diagnostics, ())
        self.assertTrue(result.ok)
        self.assertEqual(format_diagnostics(result), [])

    def test_empty_template_accepts_empty_candidate(self) -> None:
        self.assertTrue(check_candidate("", {}).ok)

    def test_empty_template_flags_every_candidate_key_as_extra(self) -> None:
        result = check_candidate("", {"Z": "1"})
        self.assertEqual([d.code for d in result.diagnostics], ["extra_key"])
        self.assertFalse(result.ok)

    def test_boolean_values_accepted(self) -> None:
        for value in ["true", "FALSE", "1", "0", "Yes", "no", "on", "OFF"]:
            with self.subTest(value=value):
                self.assertTrue(check_candidate("F=x # type: bool\n", {"F": value}).ok)

    def test_integer_values_accepted(self) -> None:
        for value in ["0", "-7", "+12", "0042"]:
            with self.subTest(value=value):
                self.assertTrue(check_candidate("N=1 # type: int\n", {"N": value}).ok)

    def test_empty_string_candidate_for_str_type(self) -> None:
        self.assertTrue(check_candidate("A=x\n", {"A": ""}).ok)


class TestMissingAndExtraKeys(unittest.TestCase):
    def test_missing_key(self) -> None:
        result = check_candidate("A=1\nB=2\n", {"A": "1"})
        self.assertEqual(len(result.diagnostics), 1)
        diagnostic = result.diagnostics[0]
        self.assertEqual(diagnostic.code, "missing_key")
        self.assertEqual(diagnostic.key, "B")
        self.assertIsNone(diagnostic.shown)
        self.assertFalse(result.ok)

    def test_extra_key(self) -> None:
        result = check_candidate("A=1\n", {"A": "1", "EXTRA": "x"})
        self.assertEqual(len(result.diagnostics), 1)
        diagnostic = result.diagnostics[0]
        self.assertEqual((diagnostic.code, diagnostic.key), ("extra_key", "EXTRA"))
        self.assertEqual(diagnostic.shown, "x")

    def test_missing_and_extra_together_sorted(self) -> None:
        result = check_candidate("B=1\nA=1\n", {"Z": "1", "Y": "1"})
        self.assertEqual(
            [(d.code, d.key) for d in result.diagnostics],
            [("missing_key", "A"), ("missing_key", "B"), ("extra_key", "Y"), ("extra_key", "Z")],
        )

    def test_missing_secret_key_not_shown(self) -> None:
        result = check_candidate("API_TOKEN=x # type: secret\n", {})
        self.assertIsNone(result.diagnostics[0].shown)


class TestTypeMismatch(unittest.TestCase):
    def test_bad_integer(self) -> None:
        result = check_candidate("PORT=1 # type: int\n", {"PORT": "80a"})
        self.assertEqual([d.code for d in result.diagnostics], ["type_mismatch"])
        self.assertEqual(result.diagnostics[0].shown, "80a")

    def test_float_is_not_integer(self) -> None:
        result = check_candidate("PORT=1 # type: int\n", {"PORT": "4.2"})
        self.assertEqual([d.code for d in result.diagnostics], ["type_mismatch"])

    def test_bad_boolean(self) -> None:
        result = check_candidate("DEBUG=false # type: bool\n", {"DEBUG": "maybe"})
        self.assertEqual([d.code for d in result.diagnostics], ["type_mismatch"])

    def test_bad_url(self) -> None:
        for value in ["localhost:5432", "/relative/path", "https://"]:
            with self.subTest(value=value):
                result = check_candidate("U=http://a # type: url\n", {"U": value})
                self.assertEqual([d.code for d in result.diagnostics], ["type_mismatch"])

    def test_type_mismatch_message_has_no_raw_value(self) -> None:
        result = check_candidate("PORT=1 # type: int\n", {"PORT": "not-a-number"})
        self.assertNotIn("not-a-number", result.diagnostics[0].message)

    def test_str_type_accepts_anything(self) -> None:
        self.assertTrue(check_candidate("A=x\n", {"A": "!! anything @@"}).ok)


class TestSecretMasking(unittest.TestCase):
    def test_non_secret_bad_value_is_shown(self) -> None:
        result = check_candidate("K=x # type: int\n", {"K": "bad value 42"})
        self.assertEqual(result.diagnostics[0].shown, "bad value 42")

    def test_secret_annotated_value_accepts_any_text(self) -> None:
        raw = "leaked-value"
        result = check_candidate("A=1 # type: secret\n", {"A": raw})
        self.assertEqual(result.diagnostics, ())
        self.assertTrue(result.ok)

    def test_sensitive_name_masks_extra_value(self) -> None:
        raw = "leaked-value"
        result = check_candidate("", {"DB_PASSWORD": raw})
        self.assertEqual(result.diagnostics[0].shown, MASK)
        self.assertNotIn(raw, "\n".join(format_diagnostics(result)))

    def test_sensitive_name_masks_type_mismatch(self) -> None:
        raw = "not-an-int"
        result = check_candidate("SERVICE_TOKEN=1 # type: int\n", {"SERVICE_TOKEN": raw})
        self.assertEqual(result.diagnostics[0].shown, MASK)

    def test_raw_secret_never_in_formatted_output(self) -> None:
        raw = "super-secret-material"
        result = check_candidate(
            "API_TOKEN=x # type: secret\nPORT=1 # type: int\n",
            {"API_TOKEN": raw, "PORT": "x", "AUTH_HEADER": raw, "PRIVATE_KEY": raw},
        )
        text = "\n".join(format_diagnostics(result))
        shown = {d.key: d.shown for d in result.diagnostics}
        self.assertEqual(shown, {"PORT": "x", "AUTH_HEADER": MASK, "PRIVATE_KEY": MASK})
        self.assertNotIn(raw, text)
        self.assertIn(MASK, text)

    def test_non_sensitive_value_is_shown(self) -> None:
        result = check_candidate("", {"REGION": "eu-west"})
        self.assertEqual(result.diagnostics[0].shown, "eu-west")

    def test_is_sensitive_and_mask_value(self) -> None:
        self.assertTrue(is_sensitive("ANYTHING", "secret"))
        self.assertTrue(is_sensitive("client_secret", "str"))
        self.assertTrue(is_sensitive("OAUTH_API_KEY", "str"))
        self.assertFalse(is_sensitive("PORT", "int"))
        self.assertEqual(mask_value("PORT", "int", "80"), "80")
        self.assertEqual(mask_value("PORT", "secret", "80"), MASK)


class TestFormatting(unittest.TestCase):
    def test_format_lines(self) -> None:
        result = check_candidate("A=1\nPORT=1 # type: int\n", {"PORT": "x", "Z": "9"})
        self.assertEqual(
            format_diagnostics(result),
            [
                "missing_key: A: A is documented but missing from the environment",
                "type_mismatch: PORT: PORT is not a valid int (value: x)",
                "extra_key: Z: Z is set but not documented in .env.example (value: 9)",
            ],
        )


class TestCandidateErrors(unittest.TestCase):
    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_candidate("", ["A=1"])  # type: ignore[arg-type]

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_candidate("", {"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_candidate("", {1: "x"})  # type: ignore[dict-item]

    def test_template_error_propagates(self) -> None:
        with self.assertRaises(EnvExampleError):
            check_candidate("broken line\n", {})


class TestDeterminism(unittest.TestCase):
    def test_order_of_candidate_does_not_change_result(self) -> None:
        first = check_candidate(TEMPLATE, {"Z": "1", "PORT": "x", "Y": "2"})
        second = check_candidate(TEMPLATE, dict(reversed([("Z", "1"), ("PORT", "x"), ("Y", "2")])))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
