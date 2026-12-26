import unittest
from dataclasses import FrozenInstanceError

from repo_ready.env_contract_checker_d26o7c_030 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="repo ready"   # display name
PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/app'  # type: url
API_TOKEN=  # type: secret
SIGNING_KEY=changeme # type: secret
SENTRY_DSN=  # type: url, optional
DB_PASSWORD=placeholder
"""

VALID_ENV = {
    "APP_NAME": "repo ready",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "API_TOKEN": "hunter2",
    "SIGNING_KEY": "s3cr3t-value",
    "DB_PASSWORD": "correct-horse",
}


def kinds_and_keys(diagnostics: list[Diagnostic]) -> list[tuple[str, str]]:
    return [(item.kind, item.key) for item in diagnostics]


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_keys_in_file_order(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "API_TOKEN",
                "SIGNING_KEY",
                "SENTRY_DSN",
                "DB_PASSWORD",
            ],
        )

    def test_type_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertIsNone(specs["APP_NAME"].type)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertEqual(specs["SENTRY_DSN"].type, "url")

    def test_type_annotation_is_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("PORT=1 # type: INT")["PORT"].type, "int")

    def test_quoted_and_bare_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].example, "repo ready")
        self.assertEqual(specs["PORT"].example, "8080")
        self.assertEqual(specs["DATABASE_URL"].example, "postgres://localhost/app")
        self.assertEqual(specs["API_TOKEN"].example, "")

    def test_hash_inside_quotes_is_not_a_comment(self) -> None:
        specs = parse_env_example('COLOR="#fff # not a comment"  # type: secret\nTAG=a#b')
        self.assertEqual(specs["COLOR"].example, "#fff # not a comment")
        self.assertEqual(specs["COLOR"].type, "secret")
        self.assertEqual(specs["TAG"].example, "a#b")

    def test_double_quote_escapes_and_literal_single_quotes(self) -> None:
        specs = parse_env_example('A="say \\"hi\\"\\n"\nB=\'raw \\n\'')
        self.assertEqual(specs["A"].example, 'say "hi"\n')
        self.assertEqual(specs["B"].example, "raw \\n")

    def test_optional_marker(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertFalse(specs["SENTRY_DSN"].required)
        self.assertTrue(specs["PORT"].required)
        self.assertFalse(parse_env_example("X=1 # optional")["X"].required)

    def test_comments_and_blank_lines_are_ignored(self) -> None:
        self.assertEqual(parse_env_example("# only a comment\n\n   # indented\n"), {})

    def test_sensitive_property(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(specs["API_TOKEN"].sensitive)
        self.assertTrue(specs["DB_PASSWORD"].sensitive)
        self.assertFalse(specs["PORT"].sensitive)

    def test_example_value_is_not_in_repr(self) -> None:
        spec = parse_env_example("SIGNING_KEY=changeme # type: secret")["SIGNING_KEY"]
        self.assertNotIn("changeme", repr(spec))

    def test_spec_is_frozen(self) -> None:
        spec = EnvVarSpec("PORT")
        with self.assertRaises(FrozenInstanceError):
            spec.name = "OTHER"  # type: ignore[misc]

    def test_malformed_lines_raise(self) -> None:
        cases = {
            "NO_EQUALS_SIGN": "line 1",
            "1BAD=x": "line 1",
            "OK=1\nA='unterminated": "line 2",
            'A="x" trailing': "line 1",
            "A=1\nA=2": "duplicate",
            "A=1 # type: float": "unknown type",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn(fragment, str(ctx.exception))

    def test_error_does_not_echo_line_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("hunter2 is not an assignment")
        self.assertNotIn("hunter2", str(ctx.exception))


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])

    def test_accepts_parsed_specs(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV), [])

    def test_optional_key_may_be_absent_but_is_type_checked(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])
        env = dict(VALID_ENV, SENTRY_DSN="not a url")
        self.assertEqual(kinds_and_keys(check_env_contract(EXAMPLE, env)), [(TYPE_MISMATCH, "SENTRY_DSN")])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["API_TOKEN"]
        result = check_env_contract(EXAMPLE, env)
        self.assertEqual(kinds_and_keys(result), [(MISSING, "API_TOKEN"), (MISSING, "PORT")])
        self.assertIn("'PORT'", result[1].message)

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="two")
        result = check_env_contract(EXAMPLE, env)
        self.assertEqual(kinds_and_keys(result), [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])
        self.assertIn("'two'", result[0].message)

    def test_type_mismatches(self) -> None:
        env = dict(
            VALID_ENV,
            PORT="eighty",
            DEBUG="maybe",
            DATABASE_URL="localhost:5432",
            API_TOKEN="",
        )
        result = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            kinds_and_keys(result),
            [
                (TYPE_MISMATCH, "API_TOKEN"),
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )
        port = result[3]
        self.assertIn("int", port.message)
        self.assertIn("'eighty'", port.message)

    def test_accepted_type_spellings(self) -> None:
        contract = "N=0 # type: int\nB=no # type: bool\nU=http://x # type: url"
        for env in (
            {"N": "-12", "B": "YES", "U": "https://example.com/path"},
            {"N": "+3", "B": "0", "U": "redis://cache:6379/0"},
            {"N": " 7 ", "B": "Off", "U": "postgres://user@db/app"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(contract, env), [])

    def test_diagnostics_are_sorted_and_deterministic(self) -> None:
        env = {"UNKNOWN": "x", "PORT": "nope", "DEBUG": "true"}
        first = check_env_contract(EXAMPLE, env)
        reordered = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, reordered)
        kinds = [item.kind for item in first]
        self.assertEqual(kinds, sorted(kinds, key=[MISSING, EXTRA, TYPE_MISMATCH].index))

    def test_non_string_env_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {"PORT": 8080})  # type: ignore[dict-item]

    def test_diagnostic_is_frozen(self) -> None:
        item = Diagnostic(MISSING, "PORT", "msg")
        with self.assertRaises(FrozenInstanceError):
            item.key = "OTHER"  # type: ignore[misc]


class SecretMaskingTest(unittest.TestCase):
    # Assembled from parts so no credential-like literal appears in source.
    TOKEN = "ghp_" + "Ab1" * 12

    def assert_hidden(self, diagnostics: list[Diagnostic], *values: str) -> None:
        output = format_diagnostics(diagnostics) + repr(diagnostics)
        for value in values:
            self.assertNotIn(value, output)

    def test_sensitive_name_detection(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "DATABASE_HOST"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_typed_value_is_masked(self) -> None:
        result = check_env_contract("SESSION=  # type: secret", {"SESSION": ""})
        self.assertEqual(kinds_and_keys(result), [(TYPE_MISMATCH, "SESSION")])
        self.assertIn(MASK, result[0].message)
        self.assertNotIn("''", result[0].message)

    def test_sensitive_name_with_type_mismatch_is_masked(self) -> None:
        result = check_env_contract("AUTH_RETRIES=3 # type: int", {"AUTH_RETRIES": "hunter2"})
        self.assertEqual(kinds_and_keys(result), [(TYPE_MISMATCH, "AUTH_RETRIES")])
        self.assertIn(MASK, result[0].message)
        self.assert_hidden(result, "hunter2")

    def test_extra_sensitive_key_value_is_masked(self) -> None:
        result = check_env_contract(EXAMPLE, dict(VALID_ENV, GITHUB_TOKEN=self.TOKEN))
        self.assertEqual(kinds_and_keys(result), [(EXTRA, "GITHUB_TOKEN")])
        self.assertIn(MASK, result[0].message)
        self.assert_hidden(result, self.TOKEN)

    def test_secret_reused_under_harmless_key_is_masked(self) -> None:
        env = dict(VALID_ENV, PORT=VALID_ENV["API_TOKEN"], NOTES=VALID_ENV["DB_PASSWORD"])
        result = check_env_contract(EXAMPLE, env)
        self.assertEqual(kinds_and_keys(result), [(EXTRA, "NOTES"), (TYPE_MISMATCH, "PORT")])
        self.assert_hidden(result, VALID_ENV["API_TOKEN"], VALID_ENV["DB_PASSWORD"])

    def test_reused_secret_with_escapable_characters_is_masked(self) -> None:
        secret = "line1\\line2\nend"
        env = dict(VALID_ENV, DB_PASSWORD=secret, NOTES=secret)
        result = check_env_contract(EXAMPLE, env)
        self.assertEqual(kinds_and_keys(result), [(EXTRA, "NOTES")])
        self.assertIn(MASK, result[0].message)
        self.assert_hidden(result, secret, repr(secret)[1:-1], "line1", "line2")

    def test_example_secret_placeholder_is_masked(self) -> None:
        result = check_env_contract(EXAMPLE, dict(VALID_ENV, PORT="changeme"))
        self.assert_hidden(result, "changeme")

    def test_no_raw_secret_in_full_report(self) -> None:
        env = {
            "PORT": "x",
            "API_TOKEN": "",
            "SIGNING_KEY": self.TOKEN,
            "DB_PASSWORD": "hunter2",
            "PRIVATE_KEY": "hunter2-extra",
            "DEBUG": "hunter2",
        }
        result = check_env_contract(EXAMPLE, env)
        self.assertTrue(result)
        self.assert_hidden(result, self.TOKEN, "hunter2", "hunter2-extra")

    def test_format_diagnostics(self) -> None:
        self.assertEqual(format_diagnostics([]), "")
        result = check_env_contract("PORT=1 # type: int", {})
        self.assertEqual(format_diagnostics(result), "missing: required key 'PORT' is not set")


if __name__ == "__main__":
    unittest.main()
