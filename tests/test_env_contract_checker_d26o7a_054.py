import os
import tempfile
import unittest

from repo_ready.env_contract_checker_d26o7a_054 import (
    MASK,
    TYPE_ANNOTATIONS,
    EnvCheckResult,
    EnvExampleError,
    EnvSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# Service configuration
DATABASE_URL=postgres://localhost:5432/app # type: url
export PORT="8000"  # type: int
DEBUG=false # type: bool
API_TOKEN=abc123 # type: secret
SESSION_KEY=zzz
NAME='Repo Ready # v2'
"""

VALID_ENV = {
    "DATABASE_URL": "https://db.example.com/app",
    "PORT": "9000",
    "DEBUG": "yes",
    "API_TOKEN": "s3cr3t-value",
    "SESSION_KEY": "hunter2-session",
    "NAME": "Repo Ready",
}


class TestParsing(unittest.TestCase):
    def test_parses_names_values_types_and_lines(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(list(specs), ["DATABASE_URL", "PORT", "DEBUG", "API_TOKEN", "SESSION_KEY", "NAME"])
        self.assertEqual(specs["DATABASE_URL"], EnvSpec("DATABASE_URL", "postgres://localhost:5432/app", "url", 2))
        self.assertEqual(specs["PORT"], EnvSpec("PORT", "8000", "int", 3))
        self.assertEqual(specs["DEBUG"], EnvSpec("DEBUG", "false", "bool", 4))
        self.assertEqual(specs["API_TOKEN"], EnvSpec("API_TOKEN", "abc123", "secret", 5))
        self.assertIsNone(specs["SESSION_KEY"].type)
        self.assertEqual(specs["SESSION_KEY"].line, 6)

    def test_quoted_value_keeps_hash_and_untyped(self) -> None:
        self.assertEqual(parse_env_example(EXAMPLE)["NAME"].value, "Repo Ready # v2")
        self.assertIsNone(parse_env_example(EXAMPLE)["NAME"].type)

    def test_blank_and_comment_lines_are_skipped(self) -> None:
        self.assertEqual(parse_env_example("\n# only a comment\n   \n"), {})

    def test_empty_text_gives_no_specs(self) -> None:
        self.assertEqual(parse_env_example(""), {})

    def test_hash_without_space_is_part_of_value(self) -> None:
        self.assertEqual(parse_env_example("A=80#x\n")["A"].value, "80#x")

    def test_unquoted_value_without_annotation(self) -> None:
        spec = parse_env_example("HOST=localhost # the host\n")["HOST"]
        self.assertEqual((spec.value, spec.type), ("localhost", None))

    def test_annotation_words_are_known(self) -> None:
        self.assertEqual(TYPE_ANNOTATIONS, ("int", "bool", "url", "secret"))

    def test_text_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")

    def test_malformed_line_raises(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("ok=1\nnot an assignment\n")
        self.assertIn("line 2", str(ctx.exception))

    def test_bad_name_raises(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("1BAD=x\n")

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example('TOKEN="open\n')

    def test_text_after_closing_quote_raises(self) -> None:
        with self.assertRaises(EnvExampleError):
            parse_env_example("A='x' y\n")

    def test_unknown_annotation_raises(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("PORT=1 # type: float\n")
        self.assertIn("float", str(ctx.exception))

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("A=1\nA=2\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertIn("line 1", str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(EnvExampleError, ValueError))


class TestParseFile(unittest.TestCase):
    def test_reads_path_and_parses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("PORT=8000 # type: int\nAPI_TOKEN=x # type: secret\n")
            specs = parse_env_example_file(path)
        self.assertEqual(specs["PORT"], EnvSpec("PORT", "8000", "int", 1))
        self.assertEqual(specs["API_TOKEN"], EnvSpec("API_TOKEN", "x", "secret", 2))

    def test_empty_file_gives_no_specs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".env.example")
            open(path, "w", encoding="utf-8").close()
            self.assertEqual(parse_env_example_file(path), {})

    def test_malformed_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("not an assignment\n")
            with self.assertRaises(EnvExampleError):
                parse_env_example_file(path)

    def test_missing_file_raises_os_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(OSError):
                parse_env_example_file(os.path.join(directory, "absent.env"))


class TestSensitiveNames(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "api_secret", "GITHUB_TOKEN", "PRIVATE_NOTE", "CREDENTIALS", "STRIPE_KEY"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_plain_names(self) -> None:
        for name in ["PORT", "DATABASE_URL", "KEYBOARD_LAYOUT_NAME", "DEBUG"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_property(self) -> None:
        self.assertTrue(EnvSpec("API_TOKEN", "", None, 1).secret)
        self.assertTrue(EnvSpec("X", "", "secret", 1).secret)
        self.assertFalse(EnvSpec("PORT", "", "int", 1).secret)


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_is_ok(self) -> None:
        result = check_env_contract(parse_env_example(EXAMPLE), VALID_ENV)
        self.assertEqual(result, EnvCheckResult((), (), (), ()))
        self.assertTrue(result.ok)

    def test_empty_spec_and_empty_candidate(self) -> None:
        result = check_env_contract({}, {})
        self.assertTrue(result.ok)
        self.assertEqual(result.diagnostics, ())

    def test_boolean_accepts_word_forms(self) -> None:
        specs = parse_env_example("DEBUG=false # type: bool\n")
        for value in ["TRUE", "off", "0"]:
            with self.subTest(value=value):
                self.assertTrue(check_env_contract(specs, {"DEBUG": value}).ok)


class TestMissingAndExtra(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_missing_keys_sorted(self) -> None:
        candidate = dict(VALID_ENV)
        del candidate["PORT"]
        del candidate["DATABASE_URL"]
        result = check_env_contract(self.specs, candidate)
        self.assertEqual(result.missing, ("DATABASE_URL", "PORT"))
        self.assertFalse(result.ok)
        self.assertIn("missing: PORT is documented in .env.example but not set", result.diagnostics)

    def test_extra_keys_sorted(self) -> None:
        candidate = dict(VALID_ENV, ZED="1", ALPHA="2")
        result = check_env_contract(self.specs, candidate)
        self.assertEqual(result.extra, ("ALPHA", "ZED"))
        self.assertFalse(result.ok)
        self.assertIn("extra: ZED is set but not documented in .env.example", result.diagnostics)

    def test_everything_missing_from_empty_candidate(self) -> None:
        result = check_env_contract(self.specs, {})
        self.assertEqual(result.missing, tuple(sorted(self.specs)))
        self.assertEqual(result.extra, ())
        self.assertFalse(result.ok)

    def test_empty_string_is_present_not_missing(self) -> None:
        result = check_env_contract({"A": EnvSpec("A", "x", None, 1)}, {"A": ""})
        self.assertEqual(result.missing, ())
        self.assertTrue(result.ok)


class TestTypeErrors(unittest.TestCase):
    def test_int_error(self) -> None:
        specs = parse_env_example("PORT=80 # type: int\n")
        result = check_env_contract(specs, {"PORT": "eighty"})
        self.assertEqual(result.type_errors, ("PORT",))
        self.assertEqual(result.diagnostics, ("type: PORT=eighty is not a valid int",))
        self.assertFalse(result.ok)

    def test_bool_error(self) -> None:
        specs = parse_env_example("DEBUG=false # type: bool\n")
        self.assertEqual(check_env_contract(specs, {"DEBUG": "maybe"}).type_errors, ("DEBUG",))

    def test_url_error(self) -> None:
        specs = parse_env_example("DATABASE_URL=x # type: url\n")
        self.assertEqual(check_env_contract(specs, {"DATABASE_URL": "localhost:5432"}).type_errors, ("DATABASE_URL",))

    def test_integer_rejects_decimal_and_empty(self) -> None:
        specs = parse_env_example("PORT=1 # type: int\n")
        self.assertEqual(check_env_contract(specs, {"PORT": "4.2"}).type_errors, ("PORT",))
        self.assertEqual(check_env_contract(specs, {"PORT": ""}).type_errors, ("PORT",))

    def test_plain_string_has_no_type_check(self) -> None:
        specs = parse_env_example("NAME=x\n")
        self.assertTrue(check_env_contract(specs, {"NAME": "anything at all"}).ok)

    def test_secret_annotation_is_not_type_checked(self) -> None:
        specs = parse_env_example("TOKEN=x # type: secret\n")
        self.assertTrue(check_env_contract(specs, {"TOKEN": "!!!"}).ok)

    def test_type_error_order_is_sorted(self) -> None:
        specs = parse_env_example("B=1 # type: int\nA=1 # type: int\n")
        result = check_env_contract(specs, {"A": "x", "B": "y"})
        self.assertEqual(result.type_errors, ("A", "B"))


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotated_value_never_in_diagnostics(self) -> None:
        raw = "s3cr3t-value"
        specs = parse_env_example("TOKEN=x # type: secret\nPORT=1 # type: int\n")
        result = check_env_contract(specs, {"TOKEN": raw, "PORT": "1", "EXTRA_OK": raw})
        self.assertNotIn(raw, " ".join(result.diagnostics))

    def test_sensitive_named_value_masked_in_type_error(self) -> None:
        raw = "not-a-number-xyz"
        specs = parse_env_example("DB_PASSWORD=x # type: int\n")
        result = check_env_contract(specs, {"DB_PASSWORD": raw})
        self.assertEqual(result.type_errors, ("DB_PASSWORD",))
        self.assertEqual(result.diagnostics, (f"type: DB_PASSWORD={MASK} is not a valid int",))
        self.assertNotIn(raw, " ".join(result.diagnostics))

    def test_plain_value_is_shown_in_type_error(self) -> None:
        specs = parse_env_example("PORT=1 # type: int\n")
        result = check_env_contract(specs, {"PORT": "nope"})
        self.assertEqual(result.diagnostics, ("type: PORT=nope is not a valid int",))

    def test_extra_secret_value_is_not_echoed(self) -> None:
        raw = "leaked-extra-value"
        result = check_env_contract({}, {"UNDOCUMENTED_TOKEN": raw})
        self.assertNotIn(raw, " ".join(result.diagnostics))

    def test_parse_error_does_not_echo_secret_value(self) -> None:
        raw = "abc-secret-quote"
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example(f'API_TOKEN="{raw}\n')
        self.assertNotIn(raw, str(ctx.exception))


class TestInputValidation(unittest.TestCase):
    def test_specs_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract([], {})

    def test_candidate_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract({}, [])

    def test_spec_values_must_be_env_spec(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract({"A": "x"}, {})

    def test_candidate_values_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract({}, {"A": 1})
        with self.assertRaises(TypeError):
            check_env_contract({}, {1: "x"})


if __name__ == "__main__":
    unittest.main()
