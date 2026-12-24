import unittest

from repo_ready.env_contract_checker_d24a6_072 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8080  # type: int
DEBUG="false" # type: bool
DATABASE_URL='postgres://localhost/db' # type: url
SIGNING_SEED= # type: secret
API_TOKEN=changeme
LOG_LEVEL=info # optional
GREETING="hello # not a comment"
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_SEED": "hunter2",
    "API_TOKEN": "tok-hunter2",
    "GREETING": "hi",
}


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order(self) -> None:
        self.assertEqual(
            list(self.specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SIGNING_SEED",
                "API_TOKEN",
                "LOG_LEVEL",
                "GREETING",
            ],
        )

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(types["APP_NAME"], "str")
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["DATABASE_URL"], "url")
        self.assertEqual(types["SIGNING_SEED"], "secret")

    def test_quoted_and_unquoted_values(self) -> None:
        self.assertEqual(self.specs["PORT"].example, "8080")
        self.assertEqual(self.specs["DEBUG"].example, "false")
        self.assertEqual(self.specs["DATABASE_URL"].example, "postgres://localhost/db")
        self.assertEqual(self.specs["GREETING"].example, "hello # not a comment")
        self.assertEqual(self.specs["SIGNING_SEED"].example, "")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('MSG="a \\"b\\"\\nc" # type: str\n')
        self.assertEqual(specs["MSG"].example, 'a "b"\nc')

    def test_hash_inside_unquoted_value_is_kept(self) -> None:
        specs = parse_env_example("COLOR=abc#def\n")
        self.assertEqual(specs["COLOR"].example, "abc#def")

    def test_optional_marker_and_line_numbers(self) -> None:
        self.assertFalse(self.specs["LOG_LEVEL"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["APP_NAME"].line, 2)

    def test_invalid_lines_raise(self) -> None:
        for text in (
            "NOT A LINE\n",
            "1BAD=x\n",
            'X="unterminated\n',
            'X="a" trailing\n',
            "X=1 # type: float\n",
            "X=1\nX=2\n",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_example_values_not_in_repr(self) -> None:
        spec = parse_env_example("SIGNING_SEED=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(spec))


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID), [])

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        candidate["APP_NAME"] = ""
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.code, d.key) for d in diagnostics],
            [("missing", "APP_NAME"), ("missing", "PORT")],
        )

    def test_optional_key_may_be_absent(self) -> None:
        self.assertNotIn("LOG_LEVEL", VALID)
        self.assertEqual(check_env_contract(self.specs, VALID), [])

    def test_extra_keys(self) -> None:
        candidate = dict(VALID, ZZZ_UNKNOWN="1", AAA_UNKNOWN="2")
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.code, d.key, d.value) for d in diagnostics],
            [("extra", "AAA_UNKNOWN", "2"), ("extra", "ZZZ_UNKNOWN", "1")],
        )

    def test_type_mismatches(self) -> None:
        candidate = dict(
            VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url"
        )
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.code, d.key) for d in diagnostics],
            [
                ("type_mismatch", "DATABASE_URL"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )
        self.assertIn("expected int", diagnostics[2].message)

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\n")
        for n, b in (("-5", "YES"), ("+0", "off"), ("42", "False")):
            with self.subTest(n=n, b=b):
                self.assertEqual(check_env_contract(specs, {"N": n, "B": b}), [])

    def test_output_is_deterministic(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA="1")
        del candidate["DEBUG"]
        reordered = dict(reversed(list(candidate.items())))
        self.assertEqual(
            check_env_contract(self.specs, candidate),
            check_env_contract(self.specs, reordered),
        )


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("API_TOKEN", "DB_PASSWORD", "aws_secret_access_key", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY_COUNT", "KEYBOARD_LAYOUT", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("hunter2", sensitive=True), MASK)
        self.assertEqual(mask_value("plain", sensitive=False), "plain")
        self.assertEqual(
            mask_value("postgres://app:hunter2@db/x", sensitive=False),
            f"postgres://app:{MASK}@db/x",
        )

    def test_sensitive_named_value_masked_in_type_error(self) -> None:
        specs = {"MAX_TOKEN_AGE": EnvVarSpec("MAX_TOKEN_AGE", type="int")}
        diagnostics = check_env_contract(specs, {"MAX_TOKEN_AGE": "hunter2"})
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertNotIn("hunter2", format_diagnostics(diagnostics))

    def test_secret_type_masks_even_with_innocent_name(self) -> None:
        spec = EnvVarSpec("SEED", type="secret")
        self.assertTrue(spec.sensitive)
        self.assertEqual(mask_value("hunter2", sensitive=spec.sensitive), MASK)

    def test_extra_sensitive_values_masked(self) -> None:
        raw_token = "ghp_" + "Ab1" * 12
        candidate = {"GITHUB_TOKEN": raw_token, "STRIPE_SECRET": "hunter2"}
        diagnostics = check_env_contract({}, candidate)
        output = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertNotIn(raw_token, output)
        self.assertNotIn("hunter2", output)
        self.assertEqual({d.value for d in diagnostics}, {MASK})

    def test_url_password_redacted_in_type_error(self) -> None:
        specs = parse_env_example("PORT=8080 # type: int\n")
        diagnostics = check_env_contract(
            specs, {"PORT": "https://admin:hunter2@example.com"}
        )
        self.assertEqual(diagnostics[0].value, f"https://admin:{MASK}@example.com")
        self.assertNotIn("hunter2", format_diagnostics(diagnostics))

    def test_full_report_never_contains_raw_secrets(self) -> None:
        specs = parse_env_example(EXAMPLE)
        candidate = dict(
            VALID,
            PORT="not-int",
            DATABASE_URL="https://admin:hunter2@example.com",
            API_TOKEN="hunter2",
            CLIENT_SECRET="hunter2",
        )
        output = format_diagnostics(check_env_contract(specs, candidate))
        self.assertIn("extra: CLIENT_SECRET", output)
        self.assertNotIn("hunter2", output)


if __name__ == "__main__":
    unittest.main()
