import unittest

from repo_ready.env_contract_checker_d25o1_110 import (
    MASK,
    Diagnostic,
    EnvExampleError,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8080 # type: int
DEBUG='false' # type: bool, optional
DATABASE_URL=postgres://localhost/db # type: url
SIGNING_KEY= # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info#not-a-comment
"""


def _codes(diagnostics):
    return [(d.code, d.key) for d in diagnostics]


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "DB_PASSWORD", "LOG_LEVEL"],
        )

    def test_quoted_and_unquoted_values(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].example, "demo app")
        self.assertEqual(self.specs["DEBUG"].example, "false")
        self.assertEqual(self.specs["PORT"].example, "8080")
        self.assertEqual(self.specs["SIGNING_KEY"].example, "")
        self.assertEqual(self.specs["LOG_LEVEL"].example, "info#not-a-comment")

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": None,
                "PORT": "int",
                "DEBUG": "bool",
                "DATABASE_URL": "url",
                "SIGNING_KEY": "secret",
                "DB_PASSWORD": None,
                "LOG_LEVEL": None,
            },
        )

    def test_required_unless_optional(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].line, 2)
        self.assertEqual(self.specs["LOG_LEVEL"].line, 8)

    def test_hash_inside_quotes_is_value(self) -> None:
        specs = parse_env_example('COLOR="#fff" # type: secret\n')
        self.assertEqual(specs["COLOR"].example, "#fff")
        self.assertEqual(specs["COLOR"].type, "secret")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('MSG="say \\"hi\\"\\nbye"\nRAW=\'a\\nb\'\n')
        self.assertEqual(specs["MSG"].example, 'say "hi"\nbye')
        self.assertEqual(specs["RAW"].example, "a\\nb")

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_lines_rejected_without_value(self) -> None:
        cases = {
            "not an entry\n": "expected KEY=VALUE",
            'TOKEN="hunter2\n': "unterminated",
            'TOKEN="hunter2" trailing\n': "after closing quote",
            "A=1\nA=2\n": "line 2: duplicate key A",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(EnvExampleError, message) as ctx:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(ctx.exception))


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)
        self.valid = {
            "APP_NAME": "demo",
            "PORT": "443",
            "DEBUG": "Yes",
            "DATABASE_URL": "https://db.example.com:5432/app",
            "SIGNING_KEY": "hunter2",
            "DB_PASSWORD": "hunter2",
            "LOG_LEVEL": "debug",
        }

    def test_valid_config_has_no_diagnostics(self) -> None:
        result = check_env_contract(self.specs, self.valid)
        self.assertEqual(result, [])
        self.assertEqual(format_diagnostics(result), "ok")

    def test_optional_key_may_be_absent(self) -> None:
        del self.valid["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, self.valid), [])

    def test_missing_required_keys(self) -> None:
        del self.valid["PORT"]
        del self.valid["APP_NAME"]
        result = check_env_contract(self.specs, self.valid)
        self.assertEqual(_codes(result), [("missing", "APP_NAME"), ("missing", "PORT")])

    def test_extra_undocumented_keys(self) -> None:
        env = dict(self.valid, ZETA="1", ALPHA="2")
        result = check_env_contract(self.specs, env)
        self.assertEqual(_codes(result), [("extra", "ALPHA"), ("extra", "ZETA")])
        self.assertIn("'2'", result[0].message)

    def test_allowed_extra_keys_are_ignored(self) -> None:
        env = dict(self.valid, PATH="/usr/bin", HOME="/root")
        self.assertEqual(check_env_contract(self.specs, env, allowed_extra={"PATH", "HOME"}), [])

    def test_type_mismatches(self) -> None:
        env = dict(
            self.valid,
            PORT="80a",
            DEBUG="maybe",
            DATABASE_URL="not a url",
            SIGNING_KEY="",
        )
        result = check_env_contract(self.specs, env)
        self.assertEqual(
            _codes(result),
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SIGNING_KEY"),
            ],
        )
        by_key = {d.key: d.message for d in result}
        self.assertEqual(by_key["PORT"], "expected int, got '80a'")
        self.assertEqual(by_key["DEBUG"], "expected bool, got 'maybe'")
        self.assertEqual(by_key["SIGNING_KEY"], f"expected secret, got {MASK}")

    def test_type_checks_accept_valid_forms(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=0 # type: bool\nU=x # type: url\n")
        for env in ({"N": "-12", "B": "OFF", "U": "redis://cache:6379/0"}, {"N": "+3", "B": "true", "U": "http://h"}):
            with self.subTest(env=env):
                self.assertEqual(check_env_contract(specs, env), [])

    def test_untyped_accepts_any_string(self) -> None:
        env = dict(self.valid, APP_NAME="", LOG_LEVEL="anything at all")
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_results_are_deterministic(self) -> None:
        env = dict(self.valid, PORT="x", EXTRA="1")
        del env["APP_NAME"]
        reordered = dict(reversed(list(env.items())))
        first = check_env_contract(self.specs, env)
        self.assertEqual(first, check_env_contract(self.specs, reordered))
        self.assertEqual(
            format_diagnostics(first),
            "missing: APP_NAME: required key is not set\n"
            "extra: EXTRA: undocumented key (value '1')\n"
            "type_mismatch: PORT: expected int, got 'x'",
        )


class TestSecretMasking(unittest.TestCase):
    RAW = "hunter2-" + "s3cr3t"

    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "PRIVATEKEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "LOG_LEVEL", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_masked(self) -> None:
        # The name looks harmless, so only the annotation makes it sensitive.
        specs = parse_env_example("PLAIN=1 # type: secret\n")
        self.assertFalse(is_sensitive_name("PLAIN"))
        self.assertTrue(specs["PLAIN"].sensitive)
        result = check_env_contract(specs, {"PLAIN": ""})
        self.assertEqual(result, [Diagnostic("type_mismatch", "PLAIN", f"expected secret, got {MASK}")])

    def test_sensitive_named_typed_value_masked(self) -> None:
        specs = parse_env_example("API_TOKEN_TTL=60 # type: int\nAUTH_URL=x # type: url\n")
        env = {"API_TOKEN_TTL": self.RAW, "AUTH_URL": self.RAW}
        output = format_diagnostics(check_env_contract(specs, env))
        self.assertNotIn(self.RAW, output)
        self.assertIn(f"expected int, got {MASK}", output)
        self.assertIn(f"expected url, got {MASK}", output)

    def test_extra_sensitive_value_masked(self) -> None:
        result = check_env_contract({}, {"STRIPE_API_KEY": self.RAW, "REGION": "eu"})
        output = format_diagnostics(result)
        self.assertNotIn(self.RAW, output)
        self.assertIn(f"extra: STRIPE_API_KEY: undocumented key (value {MASK})", output)
        self.assertIn("extra: REGION: undocumented key (value 'eu')", output)

    def test_raw_values_never_in_any_diagnostic(self) -> None:
        specs = parse_env_example(EXAMPLE)
        env = {
            "PORT": "bad",
            "DEBUG": "bad",
            "DATABASE_URL": "bad",
            "SIGNING_KEY": "",
            "DB_PASSWORD": self.RAW,
            "SESSION_SECRET": self.RAW,
            "OAUTH_CLIENT_SECRET": self.RAW,
        }
        result = check_env_contract(specs, env)
        for diagnostic in result:
            with self.subTest(key=diagnostic.key):
                self.assertNotIn(self.RAW, str(diagnostic))
                self.assertNotIn(self.RAW, repr(diagnostic))


if __name__ == "__main__":
    unittest.main()
