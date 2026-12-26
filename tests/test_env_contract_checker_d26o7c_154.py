import unittest

from repo_ready.env_contract_checker_d26o7c_154 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # human readable name
PORT=8080  # type: int
DEBUG=false # type: bool, optional
DATABASE_URL='postgres://localhost/db' # type: url
SIGNING_SECRET=   # type: secret
GITHUB_TOKEN=changeme
GREETING="say \\"hi\\" # not a comment"
"""

# Built from parts so no credential-looking literal sits in the source.
RAW_SECRET = "s3cr3t" + "-value-" + "42"


def valid_env() -> dict[str, str]:
    return {
        "APP_NAME": "demo",
        "PORT": "9000",
        "DEBUG": "yes",
        "DATABASE_URL": "https://db.example.com:5432/app",
        "SIGNING_SECRET": RAW_SECRET,
        "GITHUB_TOKEN": RAW_SECRET,
        "GREETING": "hello",
    }


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_and_comments_skipped(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_SECRET", "GITHUB_TOKEN", "GREETING"],
        )

    def test_quoted_and_unquoted_values(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo app")
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(self.specs["SIGNING_SECRET"].default, "")
        self.assertEqual(self.specs["GREETING"].default, 'say "hi" # not a comment')

    def test_unquoted_hash_without_space_is_value(self) -> None:
        specs = parse_env_example("COLOR=#fff # type: secret\n")
        self.assertEqual(specs["COLOR"].default, "#fff")
        self.assertEqual(specs["COLOR"].type, "secret")

    def test_type_annotations_and_optional(self) -> None:
        types = {key: spec.type for key, spec in self.specs.items()}
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["DATABASE_URL"], "url")
        self.assertEqual(types["SIGNING_SECRET"], "secret")
        self.assertIsNone(types["APP_NAME"])
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_errors_name_line_but_not_value(self) -> None:
        cases = {
            f"A=1\nTOKEN='{RAW_SECRET}\n": "line 2: unterminated",
            "not a pair\n": "line 1: expected KEY=VALUE",
            "1BAD=x\n": "line 1: expected KEY=VALUE",
            f"A=1\nA={RAW_SECRET}\n": "line 2: duplicate key 'A'",
            f"A={RAW_SECRET} # type: float\n": "line 1: unknown type annotation 'float'",
            f"A='{RAW_SECRET}' trailing\n": "line 1: unexpected text",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertIn(expected, str(caught.exception))
                self.assertNotIn(RAW_SECRET, str(caught.exception))


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, valid_env()), [])

    def test_optional_key_may_be_absent(self) -> None:
        env = valid_env()
        del env["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = valid_env()
        del env["PORT"]
        del env["APP_NAME"]
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING, "APP_NAME"), (MISSING, "PORT")])
        self.assertEqual(diagnostics[0].value, "")

    def test_extra_undocumented_keys(self) -> None:
        env = valid_env()
        env["LOG_LEVEL"] = "info"
        env["PATH"] = "/usr/bin"
        diagnostics = check_env_contract(self.specs, env, allow_extra=["PATH"])
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(EXTRA, "LOG_LEVEL")])
        self.assertEqual(diagnostics[0].value, "'info'")

    def test_type_mismatches(self) -> None:
        env = valid_env()
        env.update(PORT="80a", DEBUG="maybe", DATABASE_URL="localhost/db", SIGNING_SECRET="")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_SECRET"),
            ],
        )
        self.assertIn("expects type int but got '80a'", diagnostics[2].message)

    def test_accepted_type_forms(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=x # type: bool\n")
        for number in ("-3", "+7", "0"):
            for flag in ("TRUE", "off", "1"):
                with self.subTest(number=number, flag=flag):
                    self.assertEqual(check_env_contract(specs, {"N": number, "B": flag}), [])

    def test_diagnostics_sorted_and_deterministic(self) -> None:
        env = valid_env()
        del env["PORT"]
        env["ZZZ"] = "1"
        env["AAA"] = "1"
        env["DEBUG"] = "nope"
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [(MISSING, "PORT"), (EXTRA, "AAA"), (EXTRA, "ZZZ"), (TYPE_MISMATCH, "DEBUG")],
        )
        reordered = dict(reversed(list(env.items())))
        self.assertEqual(check_env_contract(self.specs, reordered), diagnostics)


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for key in ("API_KEY", "db_password", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "SENTRY_DSN"):
            with self.subTest(key=key):
                self.assertTrue(is_sensitive_name(key))
        for key in ("PORT", "DEBUG", "KEYBOARD_LAYOUT", "APP_NAME"):
            with self.subTest(key=key):
                self.assertFalse(is_sensitive_name(key))

    def test_secret_annotated_value_masked(self) -> None:
        specs = parse_env_example("MY_VALUE=x # type: secret\n")
        self.assertTrue(specs["MY_VALUE"].sensitive)
        self.assertEqual(check_env_contract(specs, {"MY_VALUE": RAW_SECRET}), [])
        diagnostics = check_env_contract(specs, {"MY_VALUE": ""})
        self.assertEqual((diagnostics[0].kind, diagnostics[0].value), (TYPE_MISMATCH, MASK))
        self.assertIn(f"expects type secret but got {MASK}", diagnostics[0].message)

    def test_non_sensitive_value_shown(self) -> None:
        specs = parse_env_example("SERVICE_URL=x # type: url\n")
        diagnostics = check_env_contract(specs, {"SERVICE_URL": "nope"})
        self.assertEqual(diagnostics[0].value, "'nope'")

    def test_sensitive_name_masked_in_type_mismatch(self) -> None:
        specs = parse_env_example("AUTH_URL=x # type: url\n")
        diagnostics = check_env_contract(specs, {"AUTH_URL": RAW_SECRET})
        self.assertEqual(diagnostics[0].kind, TYPE_MISMATCH)
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertIn(MASK, diagnostics[0].message)

    def test_sensitive_extra_keys_masked(self) -> None:
        specs = parse_env_example("PORT=1 # type: int\n")
        env = {"PORT": "1", "STRIPE_API_KEY": RAW_SECRET, "DB_PASSWORD": RAW_SECRET}
        diagnostics = check_env_contract(specs, env)
        self.assertEqual([d.value for d in diagnostics], [MASK, MASK])

    def test_raw_secrets_never_appear_in_any_output(self) -> None:
        specs = parse_env_example(EXAMPLE + "RETRY_PASSWORD_COUNT=3 # type: int\n")
        env = valid_env()
        env.update(
            PORT="abc",
            SIGNING_SECRET="",
            RETRY_PASSWORD_COUNT=RAW_SECRET,
            SESSION_COOKIE=RAW_SECRET,
            PRIVATE_KEY_PEM=RAW_SECRET,
        )
        diagnostics = check_env_contract(specs, env)
        masked = {d.key: d.value for d in diagnostics}
        self.assertEqual(
            masked,
            {
                "PORT": "'abc'",
                "SIGNING_SECRET": MASK,
                "RETRY_PASSWORD_COUNT": MASK,
                "SESSION_COOKIE": MASK,
                "PRIVATE_KEY_PEM": MASK,
            },
        )
        rendered = format_diagnostics(diagnostics) + "".join(repr(d) for d in diagnostics)
        self.assertNotIn(RAW_SECRET, rendered)

    def test_format_diagnostics(self) -> None:
        specs = parse_env_example("PORT=1 # type: int\n")
        text = format_diagnostics(check_env_contract(specs, {"API_TOKEN": RAW_SECRET}))
        self.assertEqual(
            text.splitlines(),
            [
                "missing: required key 'PORT' is not set",
                f"extra: key 'API_TOKEN' is not documented in .env.example (value {MASK})",
            ],
        )


if __name__ == "__main__":
    unittest.main()
