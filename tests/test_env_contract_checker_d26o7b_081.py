import dataclasses
import unittest

from repo_ready.env_contract_checker_d26o7b_081 import (
    MASK,
    Diagnostic,
    EnvContractError,
    check_env_contract,
    format_report,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo            # str by default
PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL= # type: url
API_KEY= # type: secret
export REGION="eu-west-1"
GREETING='hello there'  # optional greeting
EMPTY_OK= # optional
"""

SECRET_VALUE = "s3cr3t-do-not-leak"


def kinds(diags: list[Diagnostic]) -> list[tuple[str, str]]:
    return [(d.key, d.kind) for d in diags]


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_env_example(EXAMPLE)

    def test_comments_are_ignored_and_keys_are_found(self) -> None:
        self.assertEqual(
            sorted(self.spec),
            ["API_KEY", "APP_NAME", "DATABASE_URL", "DEBUG", "EMPTY_OK", "GREETING", "PORT", "REGION"],
        )

    def test_inline_comment_stripped_from_unquoted_value(self) -> None:
        self.assertEqual(self.spec["APP_NAME"].default, "demo")
        self.assertEqual(self.spec["PORT"].default, "8080")

    def test_inline_type_annotations_are_parsed(self) -> None:
        self.assertEqual(self.spec["PORT"].type, "int")
        self.assertEqual(self.spec["DEBUG"].type, "bool")
        self.assertEqual(self.spec["DATABASE_URL"].type, "url")
        self.assertEqual(self.spec["API_KEY"].type, "secret")

    def test_untyped_key_defaults_to_str(self) -> None:
        self.assertEqual(self.spec["APP_NAME"].type, "str")

    def test_double_quoted_value_with_export_prefix(self) -> None:
        self.assertEqual(self.spec["REGION"].default, "eu-west-1")

    def test_single_quoted_value_keeps_hash_and_spaces(self) -> None:
        spec = parse_env_example("MSG='a # not comment  b'\n")
        self.assertEqual(spec["MSG"].default, "a # not comment  b")

    def test_hash_inside_quotes_is_not_a_comment(self) -> None:
        spec = parse_env_example('COLOR="#ff00aa"  # type: str\n')
        self.assertEqual(spec["COLOR"].default, "#ff00aa")

    def test_escaped_quote_in_double_quotes(self) -> None:
        spec = parse_env_example('Q="say \\"hi\\""\n')
        self.assertEqual(spec["Q"].default, 'say "hi"')

    def test_required_means_empty_and_not_optional(self) -> None:
        self.assertTrue(self.spec["DATABASE_URL"].required)
        self.assertTrue(self.spec["API_KEY"].required)
        self.assertFalse(self.spec["APP_NAME"].required)
        self.assertFalse(self.spec["EMPTY_OK"].required)

    def test_secret_type_and_sensitive_names_are_marked_sensitive(self) -> None:
        self.assertTrue(self.spec["API_KEY"].sensitive)
        self.assertFalse(self.spec["PORT"].sensitive)

    def test_spec_is_frozen_and_records_line(self) -> None:
        self.assertEqual(self.spec["PORT"].line, 3)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.spec["PORT"].type = "str"  # type: ignore[misc]

    def test_unknown_type_annotation_is_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "unknown type 'float'"):
            parse_env_example("RATE=1  # type: float\n")

    def test_duplicate_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "duplicate key"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_is_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "unterminated"):
            parse_env_example('A="oops\n')

    def test_text_after_closing_quote_is_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "unexpected text"):
            parse_env_example('A="x" junk\n')

    def test_invalid_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "invalid key"):
            parse_env_example("1BAD=x\n")

    def test_line_without_equals_is_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "expected KEY=value"):
            parse_env_example("JUSTWORDS\n")


class TestValidConfig(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_env_example(EXAMPLE)

    def test_fully_valid_candidate_has_no_diagnostics(self) -> None:
        candidate = {
            "APP_NAME": "svc",
            "PORT": "9000",
            "DEBUG": "yes",
            "DATABASE_URL": "postgres://db.internal:5432/app",
            "API_KEY": SECRET_VALUE,
            "REGION": "us-east-1",
            "GREETING": "hi",
            "EMPTY_OK": "",
        }
        self.assertEqual(check_env_contract(self.spec, candidate), [])

    def test_optional_keys_may_be_absent(self) -> None:
        candidate = {"DATABASE_URL": "https://x.example", "API_KEY": SECRET_VALUE}
        self.assertEqual(check_env_contract(self.spec, candidate), [])

    def test_int_accepts_signed_numbers(self) -> None:
        candidate = {"DATABASE_URL": "https://x.example", "API_KEY": "k", "PORT": "-1"}
        self.assertEqual(check_env_contract(self.spec, candidate), [])

    def test_empty_optional_typed_value_skips_type_check(self) -> None:
        spec = parse_env_example("PORT=  # type: int optional\n")
        self.assertEqual(check_env_contract(spec, {"PORT": ""}), [])

    def test_empty_spec_and_empty_candidate(self) -> None:
        self.assertEqual(check_env_contract({}, {}), [])


class TestMissingAndExtraKeys(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_env_example(EXAMPLE)

    def test_missing_required_key_is_reported(self) -> None:
        diags = check_env_contract(self.spec, {"API_KEY": "k"})
        self.assertEqual(kinds(diags), [("DATABASE_URL", "missing_required")])

    def test_required_key_present_but_empty_is_missing(self) -> None:
        diags = check_env_contract(self.spec, {"DATABASE_URL": "https://x.example", "API_KEY": "   "})
        self.assertEqual(kinds(diags), [("API_KEY", "missing_required")])

    def test_missing_optional_key_is_not_reported(self) -> None:
        diags = check_env_contract(self.spec, {"DATABASE_URL": "https://x.example", "API_KEY": "k"})
        self.assertNotIn("PORT", [d.key for d in diags])

    def test_extra_undocumented_key_is_reported(self) -> None:
        candidate = {"DATABASE_URL": "https://x.example", "API_KEY": "k", "ROGUE_FLAG": "1"}
        diags = check_env_contract(self.spec, candidate)
        self.assertEqual(kinds(diags), [("ROGUE_FLAG", "extra_undocumented")])

    def test_extra_key_value_is_not_echoed(self) -> None:
        candidate = {"DATABASE_URL": "https://x.example", "API_KEY": "k", "ROGUE": "visible-value"}
        diags = check_env_contract(self.spec, candidate)
        self.assertIsNone(diags[0].shown)
        self.assertNotIn("visible-value", format_report(diags))

    def test_diagnostics_are_sorted_deterministically(self) -> None:
        candidate = {"ZED": "1", "ALPHA": "2", "PORT": "x"}
        diags = check_env_contract(self.spec, candidate)
        self.assertEqual(
            kinds(diags),
            [
                ("ALPHA", "extra_undocumented"),
                ("API_KEY", "missing_required"),
                ("DATABASE_URL", "missing_required"),
                ("PORT", "type_mismatch"),
                ("ZED", "extra_undocumented"),
            ],
        )


class TestTypeErrors(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_env_example(EXAMPLE)
        self.base = {"DATABASE_URL": "https://x.example", "API_KEY": "k"}

    def check(self, **overrides: str) -> list[Diagnostic]:
        return check_env_contract(self.spec, {**self.base, **overrides})

    def test_int_rejects_non_numeric(self) -> None:
        diags = self.check(PORT="80a")
        self.assertEqual(kinds(diags), [("PORT", "type_mismatch")])
        self.assertIn("expected int", diags[0].message)

    def test_int_rejects_float(self) -> None:
        self.assertEqual(kinds(self.check(PORT="1.5")), [("PORT", "type_mismatch")])

    def test_int_mismatch_shows_non_sensitive_value(self) -> None:
        self.assertEqual(self.check(PORT="80a")[0].shown, "80a")

    def test_bool_rejects_unknown_word(self) -> None:
        diags = self.check(DEBUG="maybe")
        self.assertEqual(kinds(diags), [("DEBUG", "type_mismatch")])

    def test_bool_accepts_all_documented_spellings(self) -> None:
        for word in ("true", "FALSE", "1", "0", "yes", "No", "on", "OFF"):
            with self.subTest(word=word):
                self.assertEqual(self.check(DEBUG=word), [])

    def test_url_requires_scheme_and_host(self) -> None:
        self.assertEqual(kinds(self.check(DATABASE_URL="just-a-word")), [("DATABASE_URL", "type_mismatch")])
        self.assertEqual(kinds(self.check(DATABASE_URL="http://")), [("DATABASE_URL", "type_mismatch")])

    def test_url_with_whitespace_is_rejected(self) -> None:
        self.assertEqual(kinds(self.check(DATABASE_URL="https://ex ample.com")), [("DATABASE_URL", "type_mismatch")])

    def test_url_mismatch_value_is_never_shown(self) -> None:
        diags = self.check(DATABASE_URL="postgres//user:pw@host")
        self.assertEqual(kinds(diags), [("DATABASE_URL", "type_mismatch")])
        self.assertIsNone(diags[0].shown)
        self.assertNotIn("pw@host", format_report(diags))

    def test_str_type_accepts_anything(self) -> None:
        self.assertEqual(self.check(APP_NAME="anything goes !@#"), [])

    def test_type_mismatch_and_missing_together(self) -> None:
        diags = check_env_contract(self.spec, {"PORT": "nope"})
        self.assertEqual(
            kinds(diags),
            [("API_KEY", "missing_required"), ("DATABASE_URL", "missing_required"), ("PORT", "type_mismatch")],
        )


class TestSecretMasking(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_env_example(
            "DATABASE_URL=  # type: url\n"
            "API_KEY= # type: secret\n"
            "SESSION_TOKEN=\n"
            "DB_PASSWORD= # type: int\n"
            "PORT=  # type: int\n"
            "DEBUG=false # type: bool\n"
        )

    def test_secret_key_empty_is_reported_as_missing_not_leaked(self) -> None:
        diags = check_env_contract(self.spec, {"DATABASE_URL": "https://x", "API_KEY": "", "SESSION_TOKEN": "t", "DB_PASSWORD": "1", "PORT": "1", "DEBUG": "false"})
        self.assertEqual(kinds(diags), [("API_KEY", "missing_required")])

    def test_secret_annotated_value_is_never_shown_in_diagnostics(self) -> None:
        candidate = {
            "DATABASE_URL": "https://x.example",
            "API_KEY": SECRET_VALUE,
            "SESSION_TOKEN": SECRET_VALUE,
            "DB_PASSWORD": SECRET_VALUE,
            "PORT": "80",
            "DEBUG": "false",
            "EXTRA": SECRET_VALUE,
        }
        diags = check_env_contract(self.spec, candidate)
        report = format_report(diags)
        self.assertNotIn(SECRET_VALUE, report)
        for diag in diags:
            self.assertNotIn(SECRET_VALUE, str(diag))

    def test_sensitive_named_int_mismatch_is_masked(self) -> None:
        diags = check_env_contract(self.spec, {"DATABASE_URL": "https://x.example", "API_KEY": "k", "SESSION_TOKEN": "t", "DB_PASSWORD": "pw-leak-check", "PORT": "1", "DEBUG": "false"})
        self.assertEqual(kinds(diags), [("DB_PASSWORD", "type_mismatch")])
        self.assertIsNone(diags[0].shown)
        self.assertNotIn("pw-leak-check", format_report(diags))

    def test_sensitive_name_mismatch_value_masked_via_mask_helper(self) -> None:
        self.assertEqual(mask_value("SESSION_TOKEN", SECRET_VALUE), MASK)
        self.assertEqual(mask_value("PORT", "8080"), "8080")

    def test_undocumented_sensitive_value_is_never_shown(self) -> None:
        # A secret-typed key has no type errors of its own, so verify the non-echo path
        # for a sensitive int key that is also undocumented.
        diags = check_env_contract(self.spec, {"DATABASE_URL": "https://x.example", "API_KEY": "k", "SESSION_TOKEN": "t", "DB_PASSWORD": "1", "PORT": "1", "DEBUG": "false", "MY_API_KEY": SECRET_VALUE})
        self.assertEqual(kinds(diags), [("MY_API_KEY", "extra_undocumented")])
        self.assertNotIn(SECRET_VALUE, format_report(diags))

    def test_is_sensitive_name_detects_common_secret_names(self) -> None:
        for name in ("API_KEY", "SECRET_KEY", "db_password", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "CLIENT_CREDENTIAL", "PRIVATE_KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_is_sensitive_name_ignores_plain_names(self) -> None:
        for name in ("PORT", "APP_NAME", "DEBUG", "LOG_LEVEL", "PWD"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_type_keys_are_sensitive_even_with_plain_names(self) -> None:
        spec = parse_env_example("CREDS= # type: secret\n")
        self.assertTrue(spec["CREDS"].sensitive)


class TestFormatReport(unittest.TestCase):
    def test_empty_report_is_ok(self) -> None:
        self.assertEqual(format_report([]), "env contract: ok")

    def test_report_lists_each_problem(self) -> None:
        spec = parse_env_example("A=  # type: int\n")
        text = format_report(check_env_contract(spec, {"A": "x", "B": "1"}))
        self.assertIn("env contract: 2 problem(s)", text)
        self.assertIn("[type_mismatch] A: expected int [value: x]", text)
        self.assertIn("[extra_undocumented] B: not documented in .env.example", text)


if __name__ == "__main__":
    unittest.main()
