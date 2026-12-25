import unittest

from repo_ready.env_contract_checker_d25o3_181 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # the display name
PORT=8080                    # type: int
DEBUG=false                  # type: bool, optional
HOMEPAGE=https://example.test/#top  # type: url
API_TOKEN=                   # type: secret
DB_PASSWORD=changeme
SESSION_SALT='raw#value'     # type: secret
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "true",
    "HOMEPAGE": "https://example.test/",
    "API_TOKEN": "hunter2",
    "DB_PASSWORD": "hunter3",
    "SESSION_SALT": "pepper",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_order_with_types_and_defaults(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "HOMEPAGE", "API_TOKEN", "DB_PASSWORD", "SESSION_SALT"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "demo app"))
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "8080", "int"))
        self.assertEqual(specs["DEBUG"], EnvVarSpec("DEBUG", "false", "bool", required=False))
        self.assertEqual(specs["HOMEPAGE"].default, "https://example.test/#top")
        self.assertEqual(specs["HOMEPAGE"].type, "url")
        self.assertEqual(specs["API_TOKEN"], EnvVarSpec("API_TOKEN", "", "secret"))
        self.assertEqual(specs["SESSION_SALT"].default, "raw#value")

    def test_double_quoted_escapes_and_trailing_comment(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\"\\n" # type: str\n')
        self.assertEqual(specs["GREETING"].default, 'say "hi"\n')

    def test_ignores_blank_and_comment_lines(self) -> None:
        self.assertEqual(parse_env_example("\n# only comments\n   # indented\n"), {})

    def test_rejects_malformed_lines_without_echoing_values(self) -> None:
        cases = {
            "NOT A PAIR\n": "line 1: expected KEY=value",
            "1BAD=x\n": "line 1: expected KEY=value",
            'A="unterminated\n': "line 1: unterminated quoted value",
            'A="x" junk\n': "line 1: unexpected text after quoted value",
            "A=1\nA=2\n": "line 2: duplicate key A",
            "A=1 # type: float\n": "line 1: unknown type 'float' for A",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertEqual(str(caught.exception), message)


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "env contract OK")

    def test_optional_key_may_be_absent(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key != "DEBUG"}
        self.assertTrue(check_env_contract(EXAMPLE, env).ok)

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV).ok)

    def test_reports_missing_required_keys(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key not in ("PORT", "API_TOKEN")}
        report = check_env_contract(EXAMPLE, env)
        self.assertFalse(report.ok)
        self.assertEqual(
            [(d.code, d.key) for d in report.diagnostics],
            [("missing", "API_TOKEN"), ("missing", "PORT")],
        )

    def test_reports_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(d.code, d.key) for d in report.diagnostics],
            [("extra", "ALPHA"), ("extra", "ZETA")],
        )
        self.assertTrue(check_env_contract(EXAMPLE, env, allow_extra=True).ok)

    def test_reports_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", HOMEPAGE="example.test")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [str(d) for d in report.diagnostics],
            [
                "type: DEBUG: expected bool, got 'maybe'",
                "type: HOMEPAGE: expected url, got 'example.test'",
                "type: PORT: expected int, got 'eighty'",
            ],
        )

    def test_type_validators_accept_common_forms(self) -> None:
        contract = "N=0 # type: int\nB=0 # type: bool\nU=x # type: url\n"
        for n, b, u in [("-3", "YES", "sqlite:///app.db"), ("+12", "off", "redis://cache:6379/0")]:
            with self.subTest(n=n, b=b, u=u):
                self.assertTrue(check_env_contract(contract, {"N": n, "B": b, "U": u}).ok)

    def test_diagnostics_are_deterministic(self) -> None:
        env = {"PORT": "x", "EXTRA": "1", "DEBUG": "nope"}
        first = check_env_contract(EXAMPLE, env).format()
        reordered = dict(reversed(list(env.items())))
        self.assertEqual(check_env_contract(EXAMPLE, reordered).format(), first)

    def test_non_string_value_raises_without_value(self) -> None:
        with self.assertRaises(TypeError) as caught:
            check_env_contract("PORT=1 # type: int\n", {"PORT": 8080})
        self.assertNotIn("8080", str(caught.exception))


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "HOMEPAGE", "KEYBOARD_LAYOUT"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotation_marks_any_name_sensitive(self) -> None:
        specs = parse_env_example("SESSION_SALT= # type: secret\nPORT=1 # type: int\n")
        self.assertTrue(specs["SESSION_SALT"].sensitive)
        self.assertFalse(specs["PORT"].sensitive)

    def test_sensitive_named_values_never_appear_in_output(self) -> None:
        raw = "hunter2-not-a-number"
        report = check_env_contract(
            "DB_PASSWORD=0 # type: int\nSESSION_SALT= # type: secret\n",
            {"DB_PASSWORD": raw, "SESSION_SALT": raw, "UNKNOWN_TOKEN": raw},
        )
        output = report.format()
        self.assertIn(f"type: DB_PASSWORD: expected int, got {MASK}", output)
        self.assertIn("extra: UNKNOWN_TOKEN", output)
        self.assertNotIn(raw, output)
        for diagnostic in report.diagnostics:
            self.assertNotIn(raw, str(diagnostic))
            self.assertNotIn(raw, repr(diagnostic))

    def test_sensitive_named_url_is_masked(self) -> None:
        raw = "hunter2"
        report = check_env_contract("AUTH_URL=x # type: url\n", {"AUTH_URL": raw})
        self.assertEqual(report.format(), f"type: AUTH_URL: expected url, got {MASK}")
        self.assertNotIn("hunter2", report.format())

    def test_defaults_from_example_never_appear(self) -> None:
        report = check_env_contract(EXAMPLE, {})
        self.assertNotIn("changeme", report.format())
        self.assertNotIn("raw#value", report.format())


if __name__ == "__main__":
    unittest.main()
