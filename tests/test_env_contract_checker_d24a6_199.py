import os
import tempfile
import unittest

from repo_ready.env_contract_checker_d24a6_199 import (
    MASK,
    EnvFinding,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
PORT=8000  # type: int
DEBUG=false # type: bool
DATABASE_URL="postgres://localhost/db"  # type: url
SIGNING_SALT='abc # not a comment'  # type: secret
export LOG_LEVEL=info  # type: str, optional
API_TOKEN=  # documented without type
"""

SECRET = "hunter2"


def valid_env():
    return {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "true",
        "DATABASE_URL": "https://db.example.com:5432/app",
        "SIGNING_SALT": SECRET,
        "API_TOKEN": SECRET,
    }


class TestParse(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self):
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_SALT", "LOG_LEVEL", "API_TOKEN"],
        )

    def test_type_annotations(self):
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(types["APP_NAME"], "str")
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["DATABASE_URL"], "url")
        self.assertEqual(types["SIGNING_SALT"], "secret")
        self.assertEqual(types["LOG_LEVEL"], "str")

    def test_quoted_and_unquoted_values(self):
        self.assertEqual(self.specs["APP_NAME"].example, "demo")
        self.assertEqual(self.specs["PORT"].example, "8000")
        self.assertEqual(self.specs["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(self.specs["SIGNING_SALT"].example, "abc # not a comment")
        self.assertEqual(self.specs["API_TOKEN"].example, "")

    def test_double_quote_escapes(self):
        specs = parse_env_example('GREETING="say \\"hi\\" \\\\ bye"\n')
        self.assertEqual(specs["GREETING"].example, 'say "hi" \\ bye')

    def test_hash_inside_unquoted_word_is_kept(self):
        specs = parse_env_example("COLOR=red#1\n")
        self.assertEqual(specs["COLOR"].example, "red#1")

    def test_optional_and_required(self):
        self.assertFalse(self.specs["LOG_LEVEL"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_example_value_not_in_repr(self):
        self.assertNotIn("not a comment", repr(self.specs["SIGNING_SALT"]))

    def test_errors(self):
        cases = {
            "NOEQUALS\n": "line 1",
            "1BAD=x\n": "invalid key",
            "A=1\nA=2\n": "duplicate key",
            "A=1  # type: float\n": "unknown type",
            'A="open\n': "unterminated",
            'A="x" trailing\n': "unexpected text",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)

    def test_load_from_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env.example")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(EXAMPLE)
            self.assertEqual(load_env_example(path), self.specs)


class TestCheck(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self):
        findings = check_env_contract(self.specs, valid_env())
        self.assertEqual(findings, [])
        self.assertEqual(format_findings(findings), "env contract OK")

    def test_bool_and_int_variants_accepted(self):
        for debug in ("1", "0", "YES", "no", "On", "off"):
            env = dict(valid_env(), DEBUG=debug, PORT="-3")
            with self.subTest(debug=debug):
                self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self):
        env = valid_env()
        del env["PORT"]
        del env["API_TOKEN"]
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            findings,
            [
                EnvFinding("missing", "API_TOKEN", "API_TOKEN: required key is missing"),
                EnvFinding("missing", "PORT", "PORT: required key is missing"),
            ],
        )

    def test_missing_optional_key_is_fine(self):
        self.assertNotIn("LOG_LEVEL", valid_env())
        self.assertEqual(check_env_contract(self.specs, valid_env()), [])

    def test_extra_keys(self):
        env = dict(valid_env(), ZZZ_FLAG="on", EXTRA_HOST="h")
        findings = check_env_contract(self.specs, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [("extra", "EXTRA_HOST"), ("extra", "ZZZ_FLAG")])
        self.assertEqual(findings[0].message, "EXTRA_HOST: undocumented key (value 'h')")

    def test_type_mismatches(self):
        env = dict(valid_env(), PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost", SIGNING_SALT="")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SIGNING_SALT"),
            ],
        )
        self.assertEqual(findings[2].message, "PORT: expected int, got 'eighty'")

    def test_non_string_value_rejected(self):
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(valid_env(), PORT=8080))

    def test_deterministic_regardless_of_input_order(self):
        env = dict(valid_env(), PORT="x", NEW="1")
        reordered = dict(reversed(list(env.items())))
        self.assertEqual(check_env_contract(self.specs, env), check_env_contract(self.specs, reordered))


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self):
        for name in ("DB_PASSWORD", "API_TOKEN", "API_KEY", "APIKEY", "CLIENT_SECRET", "AWS_ACCESS_KEY_ID", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY_COUNT", "KEYBOARD_LAYOUT", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_masked_on_type_error(self):
        specs = parse_env_example("SIGNING_SALT=x  # type: secret\nSALT_URL=  # type: secret\n")
        findings = check_env_contract(specs, {"SIGNING_SALT": SECRET, "SALT_URL": ""})
        self.assertEqual(findings[0].message, f"SALT_URL: expected non-empty secret, got {MASK}")

    def test_sensitive_named_value_masked_on_type_error(self):
        specs = parse_env_example("DB_PASSWORD=  # type: int\n")
        findings = check_env_contract(specs, {"DB_PASSWORD": SECRET})
        self.assertEqual(findings[0].message, f"DB_PASSWORD: expected int, got {MASK}")

    def test_secret_url_masked(self):
        specs = parse_env_example("CALLBACK=  # type: secret\nCALLBACK_TOKEN=  # type: url\n")
        findings = check_env_contract(specs, {"CALLBACK": SECRET, "CALLBACK_TOKEN": "not-a-url-" + SECRET})
        report = format_findings(findings)
        self.assertNotIn(SECRET, report)
        self.assertIn(MASK, report)

    def test_extra_sensitive_key_masked(self):
        findings = check_env_contract({}, {"STRIPE_API_KEY": "sk_" + "live_" + "x" * 8})
        self.assertEqual(findings[0].message, f"STRIPE_API_KEY: undocumented key (value {MASK})")

    def test_raw_secrets_never_in_report(self):
        specs = parse_env_example(EXAMPLE)
        env = dict(valid_env(), PORT="nope", API_TOKEN=SECRET, SESSION_COOKIE=SECRET)
        del env["DEBUG"]
        report = format_findings(check_env_contract(specs, env))
        self.assertIn("[type_mismatch] PORT: expected int, got 'nope'", report)
        self.assertIn("[missing] DEBUG: required key is missing", report)
        self.assertIn(f"[extra] SESSION_COOKIE: undocumented key (value {MASK})", report)
        self.assertNotIn(SECRET, report)


if __name__ == "__main__":
    unittest.main()
