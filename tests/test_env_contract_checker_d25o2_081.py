import unittest

from repo_ready.env_contract_checker_d25o2_081 import (
    MASK,
    EnvFinding,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo # app"   # display name
PORT=8000            # type: int
DEBUG=false          # type: bool optional
API_URL='https://example.invalid/v1'  # type: url
SIGNING_SEED=        # type: secret
DB_PASSWORD=changeme
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "yes",
    "API_URL": "https://api.example.invalid",
    "SIGNING_SEED": "hunter2",
    "DB_PASSWORD": "hunter2",
}


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "SIGNING_SEED", "DB_PASSWORD"],
        )

    def test_quoted_values_keep_hash(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].example, "demo # app")
        self.assertEqual(self.specs["API_URL"].example, "https://example.invalid/v1")

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "API_URL": "url",
                "SIGNING_SEED": "secret",
                "DB_PASSWORD": "str",
            },
        )

    def test_unquoted_value_strips_inline_comment(self) -> None:
        self.assertEqual(self.specs["PORT"].example, "8000")
        self.assertEqual(self.specs["SIGNING_SEED"].example, "")

    def test_optional_marker(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_hash_without_space_is_part_of_bare_value(self) -> None:
        specs = parse_env_example("ANCHOR=page#top\nEMPTY=# type: int\n")
        self.assertEqual(specs["ANCHOR"].example, "page#top")
        self.assertEqual(specs["EMPTY"].example, "")
        self.assertEqual(specs["EMPTY"].type, "int")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\"\\nbye"\n')
        self.assertEqual(specs["GREETING"].example, 'say "hi"\nbye')

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_errors(self) -> None:
        cases = {
            "NOEQUALS\n": "line 1: expected KEY=value",
            "1BAD=x\n": "line 1: expected KEY=value",
            "A=1\nA=2\n": "line 2: duplicate key 'A'",
            "A=1 # type: float\n": "line 1: unknown type 'float'",
            'A="open\n': "line 1: unterminated quoted value",
            "A='x' junk\n": "line 1: unexpected text after quoted value",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        findings = check_env_contract(self.specs, VALID_ENV)
        self.assertEqual(findings, [])
        self.assertEqual(format_findings(findings), "ok")

    def test_optional_key_may_be_absent(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_key(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        self.assertEqual(
            check_env_contract(self.specs, env),
            [EnvFinding("missing", "PORT", "required int key is not set")],
        )

    def test_extra_undocumented_key(self) -> None:
        env = dict(VALID_ENV, LOG_LEVEL="info")
        self.assertEqual(
            check_env_contract(self.specs, env),
            [EnvFinding("extra", "LOG_LEVEL", "undocumented key (value 'info')")],
        )

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", API_URL="not a url")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                ("type_mismatch", "API_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )
        self.assertIn("expected an integer, got 'eighty'", findings[2].message)

    def test_valid_type_variants(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\n")
        for env in ({"N": "-3", "B": "ON"}, {"N": "+0", "B": "false"}):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])

    def test_findings_are_sorted_and_deterministic(self) -> None:
        env = {"ZETA": "1", "PORT": "x", "ALPHA": "2"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        keys = [(f.key, f.kind) for f in first]
        self.assertEqual(keys, sorted(keys))


class TestSecretMasking(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)
        self.raw = "s3cr3t-" + "value" * 3

    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_type_mismatch_is_masked(self) -> None:
        specs = parse_env_example("SIGNING_SEED= # type: secret\nCOUNT=1 # type: int\n")
        findings = check_env_contract(specs, {"SIGNING_SEED": "", "COUNT": "1"})
        self.assertEqual(
            findings,
            [EnvFinding("type_mismatch", "SIGNING_SEED", f"expected a non-empty secret, got {MASK}")],
        )

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        specs = parse_env_example("DB_PASSWORD=1 # type: int\n")
        findings = check_env_contract(specs, {"DB_PASSWORD": self.raw})
        self.assertEqual(len(findings), 1)
        self.assertIn(MASK, findings[0].message)
        self.assertNotIn(self.raw, format_findings(findings))

    def test_sensitive_extra_key_is_masked(self) -> None:
        env = dict(VALID_ENV, STRIPE_API_KEY=self.raw)
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            findings,
            [EnvFinding("extra", "STRIPE_API_KEY", f"undocumented key (value {MASK})")],
        )

    def test_raw_secrets_never_appear_in_any_output(self) -> None:
        specs = parse_env_example(
            "AUTH_URL= # type: url\nSESSION_SECRET= # type: int\nVAULT= # type: secret\n"
        )
        env = {
            "AUTH_URL": self.raw,
            "SESSION_SECRET": self.raw,
            "VAULT": self.raw,
            "MY_TOKEN": self.raw,
        }
        findings = check_env_contract(specs, env)
        self.assertEqual(len(findings), 3)
        output = format_findings(findings) + "".join(repr(f) for f in findings)
        self.assertNotIn(self.raw, output)
        self.assertNotIn("s3cr3t", output)


if __name__ == "__main__":
    unittest.main()
