import unittest

from repo_ready.env_contract_checker_d26o7a_018 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo app"  # the display name
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db' # type: url
SESSION_SIGNER=changeme # type: secret
DB_PASSWORD=
LOG_LEVEL=info # optional

"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8000",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.internal:5432/app",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "hunter2",
}


def kinds(report):
    return [(finding.kind, finding.key) for finding in report.findings]


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_types_and_optional_flag(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_SIGNER", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)
        self.assertEqual(specs["PORT"].line, 3)

    def test_quoted_and_bare_values(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(specs["APP_NAME"].example, "demo app")
        self.assertEqual(specs["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(specs["PORT"].example, "8080")
        self.assertEqual(specs["DB_PASSWORD"].example, "")

    def test_hash_inside_quotes_or_bare_value_is_not_a_comment(self) -> None:
        text = 'A="x # y" # type: str\nB=http://host/#frag\nC="say \\"hi\\""\nD=#type: int\n'
        specs = {spec.name: spec for spec in parse_env_example(text)}
        self.assertEqual(specs["A"].example, "x # y")
        self.assertEqual(specs["B"].example, "http://host/#frag")
        self.assertEqual(specs["C"].example, 'say "hi"')
        self.assertEqual(specs["D"].example, "")
        self.assertEqual(specs["D"].type, "int")

    def test_single_quotes_are_literal(self) -> None:
        (spec,) = parse_env_example("A='a\\nb'\n")
        self.assertEqual(spec.example, "a\\nb")

    def test_malformed_lines_raise_without_echoing_content(self) -> None:
        cases = {
            "NO_EQUALS hunter2": "expected KEY=VALUE",
            "1BAD=hunter2": "invalid key name",
            'A="hunter2': "unterminated",
            'A="x" hunter2': "unexpected text",
            "A=x # type: float": "unknown type",
            "A=1\nA=hunter2": "duplicate key",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn(expected, str(ctx.exception))
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_spec_repr_hides_example_value(self) -> None:
        (spec,) = parse_env_example("SESSION_SIGNER=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(spec))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_is_ok(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.format(), "ok")
        self.assertEqual(report.to_dict(), {"ok": True, "findings": []})

    def test_accepts_parsed_specs(self) -> None:
        report = check_env_contract(parse_env_example(EXAMPLE), VALID_ENV)
        self.assertTrue(report.ok)

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["DB_PASSWORD"]
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(kinds(report), [(MISSING_KEY, "DB_PASSWORD"), (MISSING_KEY, "PORT")])
        self.assertIn("line 3", report.findings[1].message)

    def test_missing_optional_key_is_allowed(self) -> None:
        self.assertNotIn("LOG_LEVEL", VALID_ENV)
        self.assertTrue(check_env_contract(EXAMPLE, VALID_ENV).ok)

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(kinds(report), [(EXTRA_KEY, "ALPHA"), (EXTRA_KEY, "ZETA")])
        self.assertIsNone(report.findings[0].value)

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            kinds(report),
            [(TYPE_MISMATCH, "DATABASE_URL"), (TYPE_MISMATCH, "DEBUG"), (TYPE_MISMATCH, "PORT")],
        )
        port = report.findings[2]
        self.assertEqual(port.value, "'eighty'")
        self.assertIn("type int", port.message)

    def test_type_acceptance_rules(self) -> None:
        cases = [
            ("int", "-42", True),
            ("int", " 7 ", True),
            ("int", "4.2", False),
            ("bool", "YES", True),
            ("bool", "0", True),
            ("bool", "nope", False),
            ("url", "redis://cache:6379/0", True),
            ("url", "localhost:6379", False),
            ("url", "http://", False),
            ("secret", "", True),
            ("str", "anything", True),
        ]
        for value_type, value, ok in cases:
            with self.subTest(value_type=value_type, value=value):
                report = check_env_contract([EnvVarSpec("VALUE", value_type)], {"VALUE": value})
                self.assertEqual(report.ok, ok)

    def test_findings_are_sorted_by_kind_then_key(self) -> None:
        env = dict(VALID_ENV, PORT="x", EXTRA="1")
        del env["DEBUG"]
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            kinds(report), [(MISSING_KEY, "DEBUG"), (EXTRA_KEY, "EXTRA"), (TYPE_MISMATCH, "PORT")]
        )
        reversed_env = dict(reversed(list(env.items())))
        self.assertEqual(check_env_contract(EXAMPLE, reversed_env), report)

    def test_non_string_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, dict(VALID_ENV, PORT=8080))


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "CLIENT_SECRET", "SENTRY_DSN", "dbpassword"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "DATABASE_URL", "KEYBOARD_LAYOUT"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotation_marks_spec_sensitive(self) -> None:
        self.assertTrue(EnvVarSpec("SIGNER", "secret").sensitive)
        self.assertTrue(EnvVarSpec("DB_PASSWORD").sensitive)
        self.assertFalse(EnvVarSpec("PORT", "int").sensitive)

    def test_sensitive_named_mismatch_is_masked_and_others_are_not(self) -> None:
        raw_secret = "hunter" + "2-raw"
        contract = "AUTH_TOKEN_TTL=60 # type: int\nSIGNING_URL=https://x # type: url\n"
        env = {"AUTH_TOKEN_TTL": raw_secret, "SIGNING_URL": "plain"}
        report = check_env_contract(contract, env)
        self.assertEqual(kinds(report), [(TYPE_MISMATCH, "AUTH_TOKEN_TTL"), (TYPE_MISMATCH, "SIGNING_URL")])
        self.assertEqual(report.findings[0].value, MASK)
        self.assertNotIn(raw_secret, report.findings[0].message)
        self.assertEqual(report.findings[1].value, "'plain'")

    def test_secret_annotated_value_accepts_any_string_without_echoing_it(self) -> None:
        raw_secret = "hunter" + "2-raw"
        report = check_env_contract("SIGNER=x # type: secret\n", {"SIGNER": raw_secret})
        self.assertTrue(report.ok)
        self.assertNotIn(raw_secret, repr(report))

    def test_raw_secret_values_never_appear_in_any_output(self) -> None:
        raw_secret = "hunter" + "2-raw"
        contract = EXAMPLE + "API_KEY_VERSION=1 # type: int\n"
        env = dict(
            VALID_ENV,
            SESSION_SIGNER=raw_secret,
            DB_PASSWORD=raw_secret,
            API_KEY_VERSION=raw_secret,
            STRIPE_SECRET=raw_secret,
        )
        report = check_env_contract(contract, env)
        self.assertEqual(kinds(report), [(EXTRA_KEY, "STRIPE_SECRET"), (TYPE_MISMATCH, "API_KEY_VERSION")])
        outputs = [report.format(), repr(report), str(report.to_dict())]
        outputs.extend(repr(spec) for spec in parse_env_example(contract))
        for output in outputs:
            self.assertNotIn(raw_secret, output)
        self.assertIn(MASK, report.format())


if __name__ == "__main__":
    unittest.main()
