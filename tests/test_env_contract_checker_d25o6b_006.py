import unittest

from repo_ready.env_contract_checker_d25o6b_006 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
PORT=8000  # type: int
DEBUG=false # type: bool, optional
export DATABASE_URL="postgres://localhost/app"  # type: url
SIGNING_KEY=  # type: secret
DB_PASSWORD='changeme'
GREETING="hello # not a comment"
APP_NAME=demo
"""

VALID_ENV = {
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_KEY": "hunter2",
    "DB_PASSWORD": "correct-horse",
    "GREETING": "hi",
    "APP_NAME": "demo",
}


class ParseEnvExampleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "DB_PASSWORD", "GREETING", "APP_NAME"],
        )

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["DATABASE_URL"], "url")
        self.assertEqual(types["SIGNING_KEY"], "secret")
        self.assertIsNone(types["APP_NAME"])

    def test_quoted_and_unquoted_values(self) -> None:
        self.assertEqual(self.specs["PORT"].default, "8000")
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost/app")
        self.assertEqual(self.specs["DB_PASSWORD"].default, "changeme")
        self.assertEqual(self.specs["GREETING"].default, "hello # not a comment")
        self.assertEqual(self.specs["SIGNING_KEY"].default, "")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('MOTD="say \\"hi\\"\\n"\n')
        self.assertEqual(specs["MOTD"].default, 'say "hi"\n')

    def test_hash_inside_unquoted_value_is_kept(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=a#b # trailing\n")
        self.assertEqual(specs["COLOR"].default, "#fff")
        self.assertEqual(specs["TAG"].default, "a#b")

    def test_required_and_optional(self) -> None:
        self.assertTrue(self.specs["PORT"].required)
        self.assertFalse(self.specs["DEBUG"].required)

    def test_spec_records_line(self) -> None:
        self.assertEqual(self.specs["PORT"], EnvVarSpec("PORT", "8000", "int", True, 2))

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_lines_rejected(self) -> None:
        for text in ("JUSTAKEY\n", "1BAD=x\n", 'Q="open\n', "Q='open\n", 'Q="a" b\n'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "line 1"):
                parse_env_example(text)

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key 'A'"):
            parse_env_example("A=1\nA=2\n")

    def test_errors_do_not_echo_line_content(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example('TOKEN="hunter2\n')
        self.assertNotIn("hunter2", str(caught.exception))


class CheckEnvContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        diagnostics = check_env_contract(self.specs, VALID_ENV)
        self.assertEqual(diagnostics, [])
        self.assertEqual(format_diagnostics(diagnostics), "ok")

    def test_optional_key_may_be_absent(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key != "DEBUG"}
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = {key: value for key, value in VALID_ENV.items() if key not in {"PORT", "APP_NAME"}}
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING, "APP_NAME"), (MISSING, "PORT")])

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])
        self.assertEqual(check_env_contract(self.specs, env, allow_extra=True), [])

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost", SIGNING_KEY="")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_KEY"),
            ],
        )
        port = next(d for d in diagnostics if d.key == "PORT")
        self.assertEqual(port.message, "key PORT has value 'eighty': expected an integer (int)")

    def test_accepted_type_forms(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        envs = (
            {"N": "-42", "B": "YES", "U": "https://example.com/path"},
            {"N": "+7", "B": "off", "U": "redis://cache:6379"},
        )
        for env in envs:
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])

    def test_diagnostics_are_sorted_by_kind_then_key(self) -> None:
        env = dict(VALID_ENV, PORT="x", EXTRA_KEY="1")
        del env["APP_NAME"]
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual([d.kind for d in diagnostics], [MISSING, EXTRA, TYPE_MISMATCH])
        self.assertEqual(diagnostics, check_env_contract(self.specs, dict(reversed(list(env.items())))))


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "API_KEY", "aws_secret_access_key", "AUTH_HEADER"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        self.assertFalse(is_sensitive_name("PORT"))

    def test_secret_annotation_marks_spec_secret(self) -> None:
        specs = parse_env_example("SIGNING_SEED=  # type: secret\nPORT=1 # type: int\n")
        self.assertTrue(specs["SIGNING_SEED"].is_secret)
        self.assertFalse(specs["PORT"].is_secret)

    def test_empty_secret_reports_masked_value(self) -> None:
        specs = parse_env_example("SIGNING_SEED=  # type: secret\n")
        diagnostics = check_env_contract(specs, {"SIGNING_SEED": ""})
        self.assertEqual(
            diagnostics[0].message,
            f"key SIGNING_SEED has value {MASK}: expected a non-empty secret (secret)",
        )

    def test_non_sensitive_value_is_shown(self) -> None:
        specs = parse_env_example("WEBHOOK=x # type: url\n")
        report = format_diagnostics(check_env_contract(specs, {"WEBHOOK": "not-a-url"}))
        self.assertIn("'not-a-url'", report)

    def test_sensitive_named_url_masked(self) -> None:
        raw = "sk" + "-live-" + "x9" * 8
        specs = parse_env_example("AUTH_URL=x # type: url\n")
        report = format_diagnostics(check_env_contract(specs, {"AUTH_URL": raw}))
        self.assertIn(MASK, report)
        self.assertNotIn(raw, report)

    def test_sensitive_named_value_masked_on_type_error(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("MAX_TOKEN_AGE=60 # type: int\n")
        diagnostics = check_env_contract(specs, {"MAX_TOKEN_AGE": raw})
        report = format_diagnostics(diagnostics)
        self.assertEqual(diagnostics[0].kind, TYPE_MISMATCH)
        self.assertIn(MASK, report)
        self.assertNotIn(raw, report)
        self.assertNotIn(raw, repr(diagnostics))

    def test_value_containing_a_secret_is_masked(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("API_KEY=  # type: secret\nRETRIES=3 # type: int\n")
        diagnostics = check_env_contract(specs, {"API_KEY": raw, "RETRIES": raw + "-copy"})
        report = format_diagnostics(diagnostics)
        self.assertIn("RETRIES", report)
        self.assertNotIn(raw, report)

    def test_no_raw_values_in_any_diagnostic(self) -> None:
        specs = parse_env_example(EXAMPLE)
        secret_values = ["hunter2", "pa" + "ss" + "w0rd!", "tok" + "_" + "ab12" * 4]
        env = {
            "PORT": "8000",
            "DATABASE_URL": "not a url",
            "SIGNING_KEY": secret_values[0],
            "DB_PASSWORD": secret_values[1],
            "GREETING": "hi",
            "SERVICE_TOKEN": secret_values[2],
        }
        diagnostics = check_env_contract(specs, env)
        self.assertEqual(
            {(d.kind, d.key) for d in diagnostics},
            {(MISSING, "APP_NAME"), (EXTRA, "SERVICE_TOKEN"), (TYPE_MISMATCH, "DATABASE_URL")},
        )
        rendered = format_diagnostics(diagnostics) + repr(diagnostics)
        for value in secret_values:
            self.assertNotIn(value, rendered)


if __name__ == "__main__":
    unittest.main()
