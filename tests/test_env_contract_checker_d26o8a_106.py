import unittest

from repo_ready.env_contract_checker_d26o8a_106 import (
    MASK,
    Diagnostic,
    check_env_contract,
    format_report,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8080  # type: int
DEBUG=false # type: bool, optional
SITE_URL="https://example.com/#top"  # type: url
API_TOKEN=  # type: secret
DB_PASSWORD='change me'
GREETING="say \\"hi\\"\\n"   # a plain comment
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "SITE_URL": "https://example.org",
    "API_TOKEN": "hunter2",
    "DB_PASSWORD": "hunter3",
    "GREETING": "hello",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_file_order(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "API_TOKEN", "DB_PASSWORD", "GREETING"],
        )

    def test_comments_and_blank_lines_are_skipped(self) -> None:
        specs = parse_env_example("# only a comment\n\n   # indented\nA=1\n")
        self.assertEqual(list(specs), ["A"])
        self.assertEqual(specs["A"].line, 4)

    def test_inline_comment_is_stripped_from_bare_value(self) -> None:
        specs = parse_env_example("A=value # note\nB=a#b\n")
        self.assertEqual(specs["A"].default, "value")
        self.assertEqual(specs["B"].default, "a#b")

    def test_quoted_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["SITE_URL"].default, "https://example.com/#top")
        self.assertEqual(specs["DB_PASSWORD"].default, "change me")
        self.assertEqual(specs["GREETING"].default, 'say "hi"\n')

    def test_single_quotes_are_literal(self) -> None:
        specs = parse_env_example("A='x\\ny # z'  # type: secret\n")
        self.assertEqual(specs["A"].default, "x\\ny # z")
        self.assertEqual(specs["A"].type, "secret")

    def test_type_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["SITE_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertIsNone(specs["APP_NAME"].type)
        self.assertIsNone(specs["GREETING"].type)

    def test_optional_marker(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertFalse(specs["DEBUG"].required)
        self.assertTrue(specs["PORT"].required)

    def test_unknown_type_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("A=1 # type: float\n")

    def test_malformed_lines_are_rejected(self) -> None:
        cases = {
            "JUSTAKEY\n": "expected KEY=value",
            "1BAD=x\n": "invalid key",
            "A=1\nA=2\n": "duplicate key",
            'A="open\n': "unterminated",
            'A="x" trailing\n': "unexpected text",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])
        self.assertEqual(format_report([]), "OK")

    def test_optional_key_may_be_absent(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["API_TOKEN"]
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                Diagnostic("missing", "API_TOKEN", "required key is not set"),
                Diagnostic("missing", "PORT", "required key is not set"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZED="1", ALPHA="2")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual([(d.code, d.key) for d in diagnostics], [("extra", "ALPHA"), ("extra", "ZED")])

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="80a", DEBUG="maybe", SITE_URL="not a url")
        self.assertEqual(
            check_env_contract(self.specs, env),
            [
                Diagnostic("type_mismatch", "DEBUG", "expected bool, got 'maybe'"),
                Diagnostic("type_mismatch", "PORT", "expected int, got '80a'"),
                Diagnostic("type_mismatch", "SITE_URL", "expected url, got 'not a url'"),
            ],
        )

    def test_type_validators_accept_valid_forms(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=x # type: bool\nU=x # type: url\n")
        for env in (
            {"N": "-12", "B": "TRUE", "U": "postgres://db:5432/app"},
            {"N": "+3", "B": "off", "U": "http://localhost"},
        ):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])

    def test_url_requires_scheme_and_host(self) -> None:
        specs = parse_env_example("U=x # type: url\n")
        for value in ("example.com", "https://", ""):
            with self.subTest(value=value):
                self.assertEqual([d.code for d in check_env_contract(specs, {"U": value})], ["type_mismatch"])

    def test_empty_secret_is_a_type_mismatch(self) -> None:
        env = dict(VALID_ENV, API_TOKEN="")
        self.assertEqual(
            check_env_contract(self.specs, env),
            [Diagnostic("type_mismatch", "API_TOKEN", f"expected secret, got {MASK}")],
        )

    def test_mixed_diagnostics_are_sorted_deterministically(self) -> None:
        env = dict(VALID_ENV, PORT="x", EXTRA="1")
        del env["APP_NAME"]
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(d.code, d.key) for d in first],
            [("missing", "APP_NAME"), ("extra", "EXTRA"), ("type_mismatch", "PORT")],
        )

    def test_non_string_value_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(VALID_ENV, PORT=8080))


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_token", "AWS_SECRET_ACCESS_KEY", "AUTH", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY_COUNT", "KEYBOARD_LAYOUT", "PASSAGE"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("SERVICE_CRED=x  # type: secret\n")
        self.assertFalse(is_sensitive_name("SERVICE_CRED"))
        self.assertTrue(specs["SERVICE_CRED"].sensitive)
        diagnostics = check_env_contract(specs, {"SERVICE_CRED": ""})
        self.assertEqual(
            format_report(diagnostics),
            f"type_mismatch: SERVICE_CRED: expected secret, got {MASK}",
        )

    def test_sensitive_named_value_is_masked_in_type_mismatch(self) -> None:
        raw = "hunter2-" + "x" * 6
        specs = parse_env_example("DB_PASSWORD=1 # type: int\n")
        diagnostics = check_env_contract(specs, {"DB_PASSWORD": raw})
        self.assertEqual(diagnostics, [Diagnostic("type_mismatch", "DB_PASSWORD", f"expected int, got {MASK}")])
        report = format_report(diagnostics)
        self.assertNotIn(raw, report)
        self.assertNotIn(raw, repr(diagnostics))

    def test_raw_values_never_appear_in_any_output(self) -> None:
        secret_token = "tok" + "en-" + "abc123"
        secret_password = "hunter" + "2"
        extra_secret = "sh" + "hh-" + "quiet"
        specs = parse_env_example(EXAMPLE + "PIN=0 # type: secret\n")
        env = dict(
            VALID_ENV,
            API_TOKEN=secret_token,
            DB_PASSWORD=secret_password,
            PIN="",
            SIGNING_KEY=extra_secret,
        )
        diagnostics = check_env_contract(specs, env)
        output = format_report(diagnostics) + repr(diagnostics)
        for raw in (secret_token, secret_password, extra_secret):
            self.assertNotIn(raw, output)
        self.assertEqual(
            format_report(diagnostics),
            f"type_mismatch: PIN: expected secret, got {MASK}\n"
            "extra: SIGNING_KEY: key is not documented in .env.example",
        )

    def test_non_sensitive_values_are_shown(self) -> None:
        specs = parse_env_example("PORT=1 # type: int\n")
        report = format_report(check_env_contract(specs, {"PORT": "eighty"}))
        self.assertEqual(report, "type_mismatch: PORT: expected int, got 'eighty'")


if __name__ == "__main__":
    unittest.main()
