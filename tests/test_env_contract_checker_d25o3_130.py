import unittest

from repo_ready.env_contract_checker_d25o3_130 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    ContractFinding,
    EnvVarSpec,
    check_env_contract,
    format_findings,
    is_sensitive,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
PORT=8000            # type: int
DEBUG="false"        # type: bool
API_URL='https://api.example.com/v1'  # type: url
DB_PASSWORD=changeme # type: secret
export SENTRY_DSN=   # type: url optional

GREETING="hello # not a comment"
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "API_URL": "https://api.example.com",
    "DB_PASSWORD": "hunter2",
    "GREETING": "hi",
}


class TestParseEnvExample(unittest.TestCase):
    def test_parses_keys_in_order_with_types(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "DB_PASSWORD", "SENTRY_DSN", "GREETING"],
        )
        self.assertEqual(
            {name: spec.type for name, spec in specs.items()},
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "API_URL": "url",
                "DB_PASSWORD": "secret",
                "SENTRY_DSN": "url",
                "GREETING": "str",
            },
        )

    def test_quoted_values_and_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].example, "8000")
        self.assertEqual(specs["DEBUG"].example, "false")
        self.assertEqual(specs["API_URL"].example, "https://api.example.com/v1")
        self.assertEqual(specs["GREETING"].example, "hello # not a comment")
        self.assertEqual(specs["SENTRY_DSN"].example, "")
        self.assertEqual(specs["PORT"].line, 3)

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('A="say \\"hi\\"\\n"\nB=\'raw \\n\'\n')
        self.assertEqual(specs["A"].example, 'say "hi"\n')
        self.assertEqual(specs["B"].example, "raw \\n")

    def test_hash_starts_comment_only_at_value_start_or_after_space(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=a#b # type: str\n")
        self.assertEqual(specs["COLOR"].example, "")
        self.assertEqual(specs["TAG"].example, "a#b")

    def test_optional_marker(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertFalse(specs["SENTRY_DSN"].required)
        self.assertTrue(specs["PORT"].required)

    def test_type_annotation_is_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("N=1 # Type: INT\n")["N"].type, "int")

    def test_rejects_malformed_input(self) -> None:
        cases = {
            "NOEQUALS\n": "line 1",
            "1BAD=x\n": "line 1",
            "A=1\nA=2\n": "duplicate key A",
            'A="open\n': "unterminated",
            'A="x" trailing\n': "unexpected text",
            "A=1 # type: float\n": "unknown type",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)

    def test_example_value_not_in_repr(self) -> None:
        spec = parse_env_example(EXAMPLE)["DB_PASSWORD"]
        self.assertNotIn("changeme", repr(spec))


class TestCheckEnvContract(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])
        self.assertEqual(format_findings([]), "environment matches contract")

    def test_accepts_parsed_specs(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV), [])

    def test_missing_required_key(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        self.assertEqual(
            check_env_contract(EXAMPLE, env),
            [ContractFinding("PORT", MISSING, "missing required key PORT (type: int)")],
        )

    def test_missing_optional_key_is_fine(self) -> None:
        self.assertNotIn("SENTRY_DSN", VALID_ENV)
        self.assertEqual(check_env_contract(EXAMPLE, VALID_ENV), [])

    def test_extra_undocumented_key(self) -> None:
        env = dict(VALID_ENV, UNKNOWN="1")
        self.assertEqual(
            check_env_contract(EXAMPLE, env),
            [ContractFinding("UNKNOWN", EXTRA, "undocumented key UNKNOWN")],
        )

    def test_type_mismatches(self) -> None:
        env = dict(
            VALID_ENV,
            PORT="eighty",
            DEBUG="maybe",
            API_URL="not a url",
            SENTRY_DSN="example.com",
        )
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual([f.kind for f in findings], [TYPE_MISMATCH] * 4)
        self.assertEqual(
            [f.message for f in findings],
            [
                "API_URL: expected url, got 'not a url'",
                "DEBUG: expected bool, got 'maybe'",
                "PORT: expected int, got 'eighty'",
                "SENTRY_DSN: expected url, got " + MASK,
            ],
        )

    def test_accepted_type_values(self) -> None:
        contract = "N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n"
        for n, b, u in [("-3", "YES", "http://h"), ("+0", "off", "postgres://db:5432/x")]:
            with self.subTest(n=n, b=b, u=u):
                self.assertEqual(check_env_contract(contract, {"N": n, "B": b, "U": u}), [])

    def test_empty_values(self) -> None:
        env = dict(VALID_ENV, PORT="", DB_PASSWORD="", APP_NAME="", SENTRY_DSN="")
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.key, f.kind) for f in findings],
            [("DB_PASSWORD", TYPE_MISMATCH), ("PORT", TYPE_MISMATCH)],
        )

    def test_findings_are_sorted_and_deterministic(self) -> None:
        env = {"ZETA": "1", "PORT": "x", "ALPHA": "2"}
        first = check_env_contract(EXAMPLE, env)
        self.assertEqual(first, check_env_contract(EXAMPLE, dict(reversed(env.items()))))
        self.assertEqual(first, sorted(first))
        self.assertEqual(
            [(f.key, f.kind) for f in first],
            [
                ("ALPHA", EXTRA),
                ("API_URL", MISSING),
                ("APP_NAME", MISSING),
                ("DB_PASSWORD", MISSING),
                ("DEBUG", MISSING),
                ("GREETING", MISSING),
                ("PORT", TYPE_MISMATCH),
                ("ZETA", EXTRA),
            ],
        )

    def test_non_string_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract("PORT=1 # type: int\n", {"PORT": 8000})


class TestSecretMasking(unittest.TestCase):
    def test_is_sensitive(self) -> None:
        for name in ["DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "client_secret", "AWS_SECRET_ACCESS_KEY", "STRIPEAPIKEY"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))
        for name in ["PORT", "DEBUG", "MONKEY_COUNT", "TOKENIZER_MODE"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name))
        self.assertTrue(is_sensitive("PLAIN", "secret"))

    def test_secret_annotated_value_never_appears(self) -> None:
        raw = "hunter2"
        spec = parse_env_example("SIGNING=placeholder # type: secret\n")["SIGNING"]
        self.assertTrue(spec.sensitive)
        self.assertEqual(mask_value("SIGNING", raw, spec.type), MASK)
        self.assertEqual(mask_value("SIGNING", raw), repr(raw))
        findings = check_env_contract(
            {"SIGNING": spec, "PLAIN": EnvVarSpec("PLAIN", "int")},
            {"SIGNING": raw, "PLAIN": raw},
        )
        self.assertEqual(
            format_findings(findings), "type_mismatch: PLAIN: expected int, got 'hunter2'"
        )

    def test_secret_annotated_mismatch_is_masked(self) -> None:
        specs = {"SIGNING": EnvVarSpec("SIGNING", "secret")}
        findings = check_env_contract(specs, {"SIGNING": ""})
        self.assertEqual(
            findings,
            [ContractFinding("SIGNING", TYPE_MISMATCH, "SIGNING: expected secret, got " + MASK)],
        )

    def test_sensitive_named_value_masked_in_type_mismatch(self) -> None:
        raw = "hunter2"
        findings = check_env_contract(
            "DB_PASSWORD_LENGTH=12 # type: int\nAUTH_TOKEN=x # type: url\n",
            {"DB_PASSWORD_LENGTH": raw, "AUTH_TOKEN": raw},
        )
        output = format_findings(findings) + repr(findings)
        self.assertNotIn(raw, output)
        self.assertEqual(output.count(MASK), 4)

    def test_extra_and_missing_secrets_not_leaked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        findings = check_env_contract(EXAMPLE, {"AWS_ACCESS_KEY_ID": raw, "SESSION": raw})
        output = format_findings(findings) + repr(findings)
        self.assertNotIn(raw, output)
        self.assertNotIn("changeme", output)
        self.assertIn("extra: undocumented key AWS_ACCESS_KEY_ID", output)
        self.assertIn("missing: missing required key DB_PASSWORD (type: secret)", output)


if __name__ == "__main__":
    unittest.main()
