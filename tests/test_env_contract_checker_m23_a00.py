import unittest

from repo_ready.env_contract_checker_m23_a00 import (
    MASK,
    EnvFinding,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
    value_matches_type,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # plain string
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db' # type: url
SIGNING_SECRET= # type: secret
SENTRY_DSN= # type: url, optional
GREETING="say \\"hi\\" # not a comment"
"""

RAW_SECRET = "hunter2-" + "s3cr3t"


def valid_env() -> dict:
    return {
        "APP_NAME": "demo",
        "PORT": "9000",
        "DEBUG": "yes",
        "DATABASE_URL": "postgres://db.internal:5432/app",
        "SIGNING_SECRET": RAW_SECRET,
        "GREETING": "hello",
    }


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments(self) -> None:
        self.assertEqual(
            list(self.specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SIGNING_SECRET",
                "SENTRY_DSN",
                "GREETING",
            ],
        )

    def test_quoted_values_and_inline_comments(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].example, "demo app")
        self.assertEqual(self.specs["PORT"].example, "8080")
        self.assertEqual(self.specs["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(self.specs["SIGNING_SECRET"].example, "")
        self.assertEqual(self.specs["GREETING"].example, 'say "hi" # not a comment')

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "SIGNING_SECRET": "secret",
                "SENTRY_DSN": "url",
                "GREETING": "str",
            },
        )

    def test_optional_marker(self) -> None:
        self.assertFalse(self.specs["SENTRY_DSN"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].line, 2)
        self.assertEqual(self.specs["GREETING"].line, 8)

    def test_hash_starts_comment_only_after_whitespace(self) -> None:
        specs = parse_env_example("COLOR=#fff\nANCHOR=page#top # type: str\n")
        self.assertEqual(specs["COLOR"].example, "")
        self.assertEqual(specs["ANCHOR"].example, "page#top")

    def test_single_quotes_are_literal(self) -> None:
        specs = parse_env_example("PATTERN='a\\nb'\n")
        self.assertEqual(specs["PATTERN"].example, "a\\nb")

    def test_repr_hides_example_value(self) -> None:
        specs = parse_env_example(f"API_TOKEN={RAW_SECRET}\n")
        self.assertNotIn(RAW_SECRET, repr(specs["API_TOKEN"]))

    def test_malformed_line_raises_without_value(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example("NOT AN ENTRY\n")
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example("1BAD=x\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key PORT"):
            parse_env_example("PORT=1\nPORT=2\n")

    def test_unterminated_quote_raises_without_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example(f'PASSWORD="{RAW_SECRET}\n')
        self.assertNotIn(RAW_SECRET, str(ctx.exception))

    def test_text_after_closing_quote_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example('NAME="a" b\n')

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type"):
            parse_env_example("PORT=1 # type: float\n")


class ValueTypeTests(unittest.TestCase):
    def test_int(self) -> None:
        self.assertTrue(value_matches_type("42", "int"))
        self.assertTrue(value_matches_type("-7", "int"))
        self.assertFalse(value_matches_type("4.2", "int"))
        self.assertFalse(value_matches_type("", "int"))

    def test_bool(self) -> None:
        for value in ("true", "False", "1", "0", "yes", "NO", "on", "off"):
            self.assertTrue(value_matches_type(value, "bool"), value)
        self.assertFalse(value_matches_type("maybe", "bool"))

    def test_url(self) -> None:
        self.assertTrue(value_matches_type("https://example.com/x", "url"))
        self.assertFalse(value_matches_type("example.com", "url"))
        self.assertFalse(value_matches_type("http://", "url"))

    def test_secret_and_str(self) -> None:
        self.assertTrue(value_matches_type("x", "secret"))
        self.assertFalse(value_matches_type("", "secret"))
        self.assertTrue(value_matches_type("", "str"))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        report = check_env_contract(EXAMPLE, valid_env())
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "env contract OK")

    def test_accepts_parsed_specs(self) -> None:
        report = check_env_contract(parse_env_example(EXAMPLE), valid_env())
        self.assertTrue(report.ok)

    def test_missing_required_key(self) -> None:
        env = valid_env()
        del env["PORT"]
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            report.findings,
            (EnvFinding("missing_key", "PORT", "PORT: required key is missing"),),
        )

    def test_missing_optional_key_is_fine(self) -> None:
        self.assertNotIn("SENTRY_DSN", valid_env())
        self.assertTrue(check_env_contract(EXAMPLE, valid_env()).ok)

    def test_present_optional_key_is_type_checked(self) -> None:
        env = dict(valid_env(), SENTRY_DSN="not-a-url")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual([f.code for f in report.findings], ["type_mismatch"])

    def test_extra_undocumented_key(self) -> None:
        env = dict(valid_env(), UNDOCUMENTED="x")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            report.findings,
            (EnvFinding("extra_key", "UNDOCUMENTED", "UNDOCUMENTED: undocumented key"),),
        )

    def test_allowed_extra_keys_are_ignored(self) -> None:
        env = dict(valid_env(), PATH="/usr/bin", HOME="/root")
        report = check_env_contract(EXAMPLE, env, allowed_extra=["PATH", "HOME"])
        self.assertTrue(report.ok)

    def test_type_mismatches_show_plain_values(self) -> None:
        env = dict(valid_env(), PORT="eighty", DEBUG="maybe", DATABASE_URL="nowhere")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [str(f) for f in report.findings],
            [
                "type_mismatch: DATABASE_URL: expected url, got 'nowhere'",
                "type_mismatch: DEBUG: expected bool, got 'maybe'",
                "type_mismatch: PORT: expected int, got 'eighty'",
            ],
        )

    def test_findings_are_sorted_and_deterministic(self) -> None:
        env = dict(valid_env(), ZZZ="1", AAA="2", PORT="x")
        del env["DEBUG"]
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(f.key, f.code) for f in first.findings],
            [
                ("AAA", "extra_key"),
                ("DEBUG", "missing_key"),
                ("PORT", "type_mismatch"),
                ("ZZZ", "extra_key"),
            ],
        )
        self.assertEqual(len(first.format().splitlines()), 4)

    def test_non_string_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, dict(valid_env(), PORT=8080))


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "db_password", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH_HEADER"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DEBUG", "APP_NAME"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_annotated_value_is_masked(self) -> None:
        example = "PIN=0000 # type: secret\nLIMIT=1 # type: int\n"
        report = check_env_contract(example, {"PIN": "", "LIMIT": "1"})
        self.assertEqual(
            [f.message for f in report.findings], [f"PIN: expected secret, got {MASK!r}"]
        )

    def test_sensitive_named_typed_value_is_masked(self) -> None:
        example = "TOKEN_TTL=60 # type: int\nPASSWORD_URL= # type: url\n"
        candidate = {"TOKEN_TTL": RAW_SECRET, "PASSWORD_URL": RAW_SECRET}
        report = check_env_contract(example, candidate)
        self.assertEqual(len(report.findings), 2)
        output = report.format() + repr(report)
        self.assertNotIn(RAW_SECRET, output)
        self.assertIn(MASK, output)

    def test_raw_secrets_never_appear_in_any_diagnostic(self) -> None:
        env = {
            "PORT": "x",
            "DEBUG": "x",
            "DATABASE_URL": "x",
            "SIGNING_SECRET": "",
            "SENTRY_DSN": "x",
            "STRIPE_API_KEY": RAW_SECRET,
            "EXTRA_PASSWORD": RAW_SECRET,
        }
        report = check_env_contract(EXAMPLE, env)
        output = "\n".join([report.format(), repr(report)] + [str(f) for f in report.findings])
        self.assertNotIn(RAW_SECRET, output)
        self.assertIn("STRIPE_API_KEY: undocumented key", output)
        self.assertIn("missing_key: APP_NAME", output)


if __name__ == "__main__":
    unittest.main()
