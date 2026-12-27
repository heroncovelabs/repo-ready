import unittest

from repo_ready.env_contract_checker_d27o9a_030 import (
    MASK,
    EnvContractError,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    validate_env_contract,
)

# Secret-shaped literals are assembled from parts so no full secret sits in the source.
SECRET = "hun" + "ter2-" + "s3cr3t"
TOKEN = "tok" + "en-" + "xyz987"
DB_URL_WITH_PASSWORD = "postgres://app:" + SECRET + "@db.internal:5432/app"

EXAMPLE = """\
# Application settings
APP_NAME=demo            # plain string with default
PORT=8080                # type: int
DEBUG=false              # type: bool
PUBLIC_URL=https://example.com  # type: url
API_TOKEN=               # type: secret
DATABASE_URL=            # type: url
QUOTED="hello # not a comment"
SINGLE='x y'  # type: str
export FEATURE_FLAG=on   # type: bool
"""


def contract(text: str = EXAMPLE):
    return parse_env_example(text)


def valid_env(**overrides: str) -> dict[str, str]:
    env = {
        "APP_NAME": "svc",
        "PORT": "9000",
        "DEBUG": "yes",
        "PUBLIC_URL": "https://api.example.com/v1",
        "API_TOKEN": TOKEN,
        "DATABASE_URL": DB_URL_WITH_PASSWORD,
        "QUOTED": "anything",
        "SINGLE": "ok",
        "FEATURE_FLAG": "0",
    }
    env.update(overrides)
    return env


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        parsed = parse_env_example("# header\n\n   # indented comment\nA=1\n")
        self.assertEqual(list(parsed.variables), ["A"])

    def test_quoted_value_keeps_hash_and_strips_quotes(self) -> None:
        parsed = contract('QUOTED="hello # not a comment"\n')
        self.assertEqual(parsed.variables["QUOTED"].type, "str")
        self.assertTrue(parsed.variables["QUOTED"].has_default)

    def test_inline_comment_after_quoted_value_is_allowed(self) -> None:
        parsed = contract("SINGLE='x y'  # type: int\n")
        self.assertEqual(parsed.variables["SINGLE"].type, "int")

    def test_export_prefix_is_accepted(self) -> None:
        self.assertIn("FEATURE_FLAG", contract().variables)

    def test_inline_type_annotations_are_read(self) -> None:
        variables = contract().variables
        self.assertEqual(variables["PORT"].type, "int")
        self.assertEqual(variables["DEBUG"].type, "bool")
        self.assertEqual(variables["PUBLIC_URL"].type, "url")
        self.assertEqual(variables["API_TOKEN"].type, "secret")
        self.assertEqual(variables["APP_NAME"].type, "str")

    def test_type_annotation_is_case_insensitive(self) -> None:
        self.assertEqual(contract("PORT=1  # TYPE: INT\n").variables["PORT"].type, "int")

    def test_empty_value_is_required_and_default_is_optional(self) -> None:
        variables = contract().variables
        self.assertTrue(variables["API_TOKEN"].required)
        self.assertFalse(variables["PORT"].required)
        self.assertTrue(variables["PORT"].has_default)

    def test_unknown_type_annotation_is_rejected(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example("PRICE=1  # type: float\n")

    def test_duplicate_key_is_rejected(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1\nA=2\n")

    def test_malformed_line_is_rejected_with_line_number(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "line 2"):
            parse_env_example("A=1\njust text\n")

    def test_unterminated_quote_is_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "unterminated"):
            parse_env_example('A="oops\n')

    def test_invalid_key_name_is_rejected(self) -> None:
        with self.assertRaises(EnvContractError):
            parse_env_example("1BAD=x\n")

    def test_sensitive_name_marks_variable_sensitive(self) -> None:
        variables = contract("DB_PASSWORD=\nPLAIN=1\n").variables
        self.assertTrue(variables["DB_PASSWORD"].sensitive)
        self.assertFalse(variables["PLAIN"].sensitive)


class TestValidConfig(unittest.TestCase):
    def test_complete_valid_config_passes(self) -> None:
        report = validate_env_contract(contract(), valid_env())
        self.assertTrue(report.ok)
        self.assertEqual(report.render(), "env contract: OK")

    def test_optional_keys_may_be_absent(self) -> None:
        env = valid_env()
        for name in ("APP_NAME", "DEBUG", "QUOTED", "SINGLE", "FEATURE_FLAG"):
            del env[name]
        self.assertTrue(validate_env_contract(contract(), env).ok)

    def test_empty_optional_value_skips_type_check(self) -> None:
        self.assertTrue(validate_env_contract(contract(), valid_env(PORT="")).ok)

    def test_int_accepts_signed_values(self) -> None:
        self.assertTrue(validate_env_contract(contract(), valid_env(PORT="+42")).ok)
        self.assertTrue(validate_env_contract(contract(), valid_env(PORT="-1")).ok)

    def test_bool_accepts_all_spellings(self) -> None:
        for spelling in ("true", "FALSE", "Yes", "no", "on", "off", "1", "0"):
            with self.subTest(spelling=spelling):
                self.assertTrue(validate_env_contract(contract(), valid_env(DEBUG=spelling)).ok)

    def test_url_with_scheme_and_host_passes(self) -> None:
        self.assertTrue(validate_env_contract(contract(), valid_env(PUBLIC_URL="http://localhost:8000")).ok)


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_key_is_reported(self) -> None:
        env = valid_env()
        del env["API_TOKEN"]
        report = validate_env_contract(contract(), env)
        self.assertEqual(report.missing, ("API_TOKEN",))
        self.assertFalse(report.ok)

    def test_empty_required_value_counts_as_missing(self) -> None:
        report = validate_env_contract(contract(), valid_env(DATABASE_URL=""))
        self.assertEqual(report.missing, ("DATABASE_URL",))

    def test_missing_keys_are_sorted(self) -> None:
        env = valid_env()
        del env["DATABASE_URL"]
        del env["API_TOKEN"]
        self.assertEqual(validate_env_contract(contract(), env).missing, ("API_TOKEN", "DATABASE_URL"))

    def test_extra_undocumented_key_is_reported(self) -> None:
        report = validate_env_contract(contract(), valid_env(ZZZ_UNDOCUMENTED="1", AAA="2"))
        self.assertEqual(report.extra, ("AAA", "ZZZ_UNDOCUMENTED"))
        self.assertEqual(report.missing, ())

    def test_extra_secret_like_key_value_is_not_rendered(self) -> None:
        report = validate_env_contract(contract(), valid_env(STRAY_PASSWORD=SECRET))
        self.assertEqual(report.extra, ("STRAY_PASSWORD",))
        self.assertNotIn(SECRET, report.render())


class TestTypeErrors(unittest.TestCase):
    def test_int_mismatch_is_reported(self) -> None:
        report = validate_env_contract(contract(), valid_env(PORT="80x"))
        self.assertEqual([err.name for err in report.type_errors], ["PORT"])
        self.assertEqual(report.type_errors[0].expected, "int")
        self.assertIn("(value withheld)", report.render())
        self.assertNotIn("80x", report.render())

    def test_bool_mismatch_is_reported(self) -> None:
        report = validate_env_contract(contract(), valid_env(DEBUG="maybe"))
        self.assertEqual([err.name for err in report.type_errors], ["DEBUG"])
        self.assertEqual(report.type_errors[0].expected, "bool")

    def test_url_without_host_is_reported(self) -> None:
        report = validate_env_contract(contract(), valid_env(PUBLIC_URL="not a url"))
        self.assertEqual([err.name for err in report.type_errors], ["PUBLIC_URL"])

    def test_url_mismatch_does_not_echo_value(self) -> None:
        bad = "postgres:/" + SECRET + "@"
        report = validate_env_contract(contract(), valid_env(PUBLIC_URL=bad))
        self.assertEqual(len(report.type_errors), 1)
        self.assertNotIn(SECRET, report.render())

    def test_type_errors_and_missing_are_reported_together(self) -> None:
        env = valid_env(PORT="x")
        del env["API_TOKEN"]
        report = validate_env_contract(contract(), env)
        self.assertEqual(report.missing, ("API_TOKEN",))
        self.assertEqual(len(report.type_errors), 1)
        self.assertIn("missing required: API_TOKEN", report.render())

    def test_render_lists_each_problem(self) -> None:
        text = validate_env_contract(contract(), valid_env(PORT="x", ZZ="1")).render()
        self.assertTrue(text.startswith("env contract: FAILED"))
        self.assertIn("extra undocumented: ZZ", text)
        self.assertIn("type error: PORT expected int", text)


class TestSecretMasking(unittest.TestCase):
    def test_secret_annotated_value_is_never_rendered(self) -> None:
        report = validate_env_contract(contract(), valid_env(API_TOKEN=TOKEN))
        self.assertTrue(report.ok)
        self.assertNotIn(TOKEN, report.render())

    def test_sensitive_named_int_mismatch_is_masked(self) -> None:
        text = "DB_PASSWORD=  # type: int\n"
        report = validate_env_contract(parse_env_example(text), {"DB_PASSWORD": SECRET})
        self.assertEqual([err.name for err in report.type_errors], ["DB_PASSWORD"])
        self.assertNotIn(SECRET, report.render())

    def test_sensitive_named_bool_mismatch_is_masked(self) -> None:
        text = "AUTH_TOKEN_ENABLED=  # type: bool\n"
        report = validate_env_contract(parse_env_example(text), {"AUTH_TOKEN_ENABLED": TOKEN})
        self.assertNotIn(TOKEN, report.render())

    def test_secret_value_in_url_field_is_not_rendered(self) -> None:
        report = validate_env_contract(contract(), valid_env(DATABASE_URL="app:" + SECRET))
        self.assertEqual([err.name for err in report.type_errors], ["DATABASE_URL"])
        self.assertNotIn(SECRET, report.render())

    def test_render_never_contains_any_secret_value(self) -> None:
        env = valid_env(API_TOKEN=TOKEN, DATABASE_URL="bad" + SECRET, PORT=SECRET, EXTRA_SECRET=TOKEN)
        report = validate_env_contract(contract(), env)
        rendered = report.render()
        self.assertNotIn(SECRET, rendered)
        self.assertNotIn(TOKEN, rendered)

    def test_sensitive_name_detection(self) -> None:
        for name in ("DB_PASSWORD", "clientSecret", "API_KEY", "github_token", "PRIVATE_KEY", "AWS_ACCESS_KEY_ID"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "APP_NAME", "PUBLIC_URL", "KEYBOARD_LAYOUT"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_shaped_value_under_plain_name_is_withheld(self) -> None:
        report = validate_env_contract(contract(), valid_env(PORT=SECRET))
        self.assertEqual([err.name for err in report.type_errors], ["PORT"])
        self.assertNotIn(SECRET, report.render())

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("API_KEY", SECRET), MASK)
        self.assertEqual(mask_value("PORT", "8080"), "8080")


if __name__ == "__main__":
    unittest.main()
