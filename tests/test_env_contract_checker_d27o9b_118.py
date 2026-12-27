import unittest

from repo_ready.env_contract_checker_d27o9b_118 import (
    MASK,
    Diagnostic,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8080  # type: int
DEBUG="false"  # type: bool
API_URL='https://api.example.com/v1' # type: url
SESSION_SECRET=changeme # type: secret
DB_PASSWORD=
LOG_LEVEL=info # optional
"""

SECRET_VALUE = "hunter2-" + "s3cr3t"
PASSWORD_VALUE = "pass" + "w0rd-raw"


def valid_env():
    return {
        "APP_NAME": "demo",
        "PORT": "9000",
        "DEBUG": "yes",
        "API_URL": "http://localhost:8000",
        "SESSION_SECRET": SECRET_VALUE,
        "DB_PASSWORD": PASSWORD_VALUE,
    }


class TestParseEnvExample(unittest.TestCase):
    def setUp(self):
        self.contract = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments(self):
        self.assertEqual(
            list(self.contract),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "SESSION_SECRET", "DB_PASSWORD", "LOG_LEVEL"],
        )

    def test_values_and_types(self):
        self.assertEqual(self.contract["APP_NAME"].default, "demo")
        self.assertIsNone(self.contract["APP_NAME"].type)
        self.assertEqual(self.contract["PORT"].default, "8080")
        self.assertEqual(self.contract["PORT"].type, "int")
        self.assertEqual(self.contract["DEBUG"].default, "false")
        self.assertEqual(self.contract["DEBUG"].type, "bool")
        self.assertEqual(self.contract["API_URL"].default, "https://api.example.com/v1")
        self.assertEqual(self.contract["API_URL"].type, "url")
        self.assertEqual(self.contract["SESSION_SECRET"].type, "secret")
        self.assertEqual(self.contract["DB_PASSWORD"].default, "")
        self.assertEqual(self.contract["PORT"].line, 3)

    def test_optional_marker(self):
        self.assertFalse(self.contract["LOG_LEVEL"].required)
        self.assertTrue(self.contract["PORT"].required)
        entry = parse_env_example("WORKERS=4 # type: int, optional")["WORKERS"]
        self.assertEqual(entry.type, "int")
        self.assertFalse(entry.required)

    def test_quoted_values_keep_hash_and_escapes(self):
        contract = parse_env_example(
            'A="x # not a comment" # type: secret\n'
            "B='literal \\n' \n"
            'C="line\\nbreak \\"q\\""\n'
            "D=value#nospace\n"
        )
        self.assertEqual(contract["A"].default, "x # not a comment")
        self.assertEqual(contract["A"].type, "secret")
        self.assertEqual(contract["B"].default, "literal \\n")
        self.assertEqual(contract["C"].default, 'line\nbreak "q"')
        self.assertEqual(contract["D"].default, "value#nospace")

    def test_empty_value_with_comment(self):
        entry = parse_env_example("TIMEOUT= # type: int")["TIMEOUT"]
        self.assertEqual(entry.default, "")
        self.assertEqual(entry.type, "int")

    def test_unknown_type_rejected(self):
        with self.assertRaisesRegex(ValueError, "line 1: unsupported type 'float'"):
            parse_env_example("RATIO=0.5 # type: float")

    def test_malformed_lines_rejected_without_leaking_values(self):
        cases = {
            "not an assignment": "line 1: expected KEY=value",
            "1BAD=x": "line 1: expected KEY=value",
            'TOKEN="' + SECRET_VALUE: "line 1: unterminated quoted value",
            'TOKEN="a" ' + SECRET_VALUE: "line 1: unexpected text",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn(message, str(ctx.exception))
                self.assertNotIn(SECRET_VALUE, str(ctx.exception))

    def test_duplicate_key_rejected(self):
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key 'A'"):
            parse_env_example("A=1\nA=2\n")

    def test_entry_repr_masks_sensitive_defaults(self):
        contract = parse_env_example(f"SESSION_SECRET={SECRET_VALUE}\nPLAIN=visible # type: secret\nHOST=example\n")
        self.assertNotIn(SECRET_VALUE, repr(contract["SESSION_SECRET"]))
        self.assertNotIn("visible", repr(contract["PLAIN"]))
        self.assertIn("'example'", repr(contract["HOST"]))


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self):
        self.contract = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self):
        self.assertEqual(check_env_contract(self.contract, valid_env()), [])
        self.assertEqual(format_diagnostics([]), "OK")

    def test_optional_key_may_be_present(self):
        env = dict(valid_env(), LOG_LEVEL="debug")
        self.assertEqual(check_env_contract(self.contract, env), [])

    def test_missing_required_keys(self):
        env = valid_env()
        del env["PORT"]
        del env["APP_NAME"]
        self.assertEqual(
            check_env_contract(self.contract, env),
            [
                Diagnostic("missing_key", "APP_NAME", "required key is not set"),
                Diagnostic("missing_key", "PORT", "required key is not set"),
            ],
        )

    def test_extra_undocumented_keys_never_show_values(self):
        env = dict(valid_env(), ZETA="z-value", ALPHA_TOKEN=SECRET_VALUE)
        diagnostics = check_env_contract(self.contract, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [("extra_key", "ALPHA_TOKEN"), ("extra_key", "ZETA")])
        report = format_diagnostics(diagnostics)
        self.assertNotIn(SECRET_VALUE, report)
        self.assertNotIn("z-value", report)

    def test_type_mismatches(self):
        env = dict(valid_env(), PORT="80a", DEBUG="maybe", API_URL="not a url", SESSION_SECRET="")
        diagnostics = check_env_contract(self.contract, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                ("type_mismatch", "API_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SESSION_SECRET"),
            ],
        )
        by_key = {d.key: d.message for d in diagnostics}
        self.assertEqual(by_key["PORT"], "expected an integer (int), got '80a'")
        self.assertIn("expected a boolean", by_key["DEBUG"])
        self.assertIn("expected a URL", by_key["API_URL"])
        self.assertIn("non-empty secret", by_key["SESSION_SECRET"])

    def test_accepted_type_values(self):
        contract = parse_env_example("N=1 # type: int\nB=true # type: bool\nU=x # type: url\n")
        for n, b, u in [("-3", "TRUE", "postgres://db:5432/app"), ("+7", "off", "https://h")]:
            with self.subTest(n=n, b=b, u=u):
                self.assertEqual(check_env_contract(contract, {"N": n, "B": b, "U": u}), [])

    def test_secret_annotation_accepts_any_non_empty_value(self):
        contract = parse_env_example("PLAIN_NAME=1 # type: secret\n")
        self.assertTrue(contract["PLAIN_NAME"].sensitive)
        self.assertEqual(check_env_contract(contract, {"PLAIN_NAME": SECRET_VALUE}), [])
        self.assertEqual(
            check_env_contract(contract, {"PLAIN_NAME": ""}),
            [Diagnostic("type_mismatch", "PLAIN_NAME", "expected a non-empty secret (secret), got ****")],
        )

    def test_sensitive_named_value_masked_in_type_error(self):
        contract = parse_env_example("API_KEY=1 # type: int\nAUTH_TOKEN=1 # type: url\n")
        env = {"API_KEY": SECRET_VALUE, "AUTH_TOKEN": PASSWORD_VALUE}
        diagnostics = check_env_contract(contract, env)
        report = format_diagnostics(diagnostics)
        self.assertEqual(len(diagnostics), 2)
        self.assertNotIn(SECRET_VALUE, report)
        self.assertNotIn(PASSWORD_VALUE, report)
        self.assertEqual(report.count(MASK), 2)
        for diagnostic in diagnostics:
            self.assertNotIn(SECRET_VALUE, repr(diagnostic))
            self.assertNotIn(PASSWORD_VALUE, repr(diagnostic))

    def test_raw_values_never_appear_in_full_report(self):
        env = {
            "PORT": "x",
            "DEBUG": "x",
            "API_URL": "x",
            "SESSION_SECRET": "",
            "DB_PASSWORD": PASSWORD_VALUE,
            "GITHUB_TOKEN": SECRET_VALUE,
        }
        report = format_diagnostics(check_env_contract(self.contract, env))
        self.assertNotIn(SECRET_VALUE, report)
        self.assertNotIn(PASSWORD_VALUE, report)
        self.assertIn("missing_key: APP_NAME", report)
        self.assertIn("extra_key: GITHUB_TOKEN", report)

    def test_diagnostics_are_deterministic(self):
        env = dict(valid_env(), PORT="x", EXTRA="1")
        del env["APP_NAME"]
        first = check_env_contract(self.contract, env)
        reordered = dict(reversed(list(env.items())))
        self.assertEqual(first, check_env_contract(self.contract, reordered))
        self.assertEqual([d.kind for d in first], ["missing_key", "extra_key", "type_mismatch"])

    def test_non_string_values_rejected(self):
        with self.assertRaises(TypeError):
            check_env_contract(self.contract, {"PORT": 8080})


class TestSensitiveNames(unittest.TestCase):
    def test_detection(self):
        for name in ["DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "CLIENT_SECRET", "AWS_ACCESS_KEY_ID", "SENTRY_DSN"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "DEBUG", "MONKEY", "KEYBOARD_LAYOUT"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
