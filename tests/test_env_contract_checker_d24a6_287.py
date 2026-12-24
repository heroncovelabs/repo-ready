import unittest

from repo_ready.env_contract_checker_d24a6_287 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo # app"  # plain string
PORT=8080 # type: int
DEBUG='false' # type: bool
SITE_URL=https://example.com # type: url
SIGNING_SALT= # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info # optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8000",
    "DEBUG": "true",
    "SITE_URL": "https://app.example.com/path",
    "SIGNING_SALT": "hunter2",
    "DB_PASSWORD": "hunter3",
}


class TestParse(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SIGNING_SALT", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(entries["APP_NAME"], EnvEntry("APP_NAME", "demo # app", "str", True, 2))
        self.assertEqual(entries["PORT"].default, "8080")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].default, "false")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["SITE_URL"].type, "url")
        self.assertEqual(entries["SIGNING_SALT"].type, "secret")
        self.assertEqual(entries["SIGNING_SALT"].default, "")
        self.assertEqual(entries["DB_PASSWORD"].type, "str")
        self.assertFalse(entries["LOG_LEVEL"].required)
        self.assertTrue(entries["PORT"].required)

    def test_hash_in_unquoted_value_starts_comment_only_after_space(self) -> None:
        entries = parse_env_example("COLOR=#fff\nTAG=a#b # type: str\n")
        self.assertEqual(entries["COLOR"].default, "")
        self.assertEqual(entries["TAG"].default, "a#b")

    def test_optional_with_type(self) -> None:
        entry = parse_env_example("WORKERS=4 # type: int, optional\n")["WORKERS"]
        self.assertEqual(entry.type, "int")
        self.assertFalse(entry.required)

    def test_rejects_malformed_lines(self) -> None:
        cases = {
            "NOT A LINE\n": "line 1: expected KEY=VALUE",
            "A=1\nA=2\n": "line 2: duplicate key 'A'",
            "A=1 # type: float\n": "line 1: unknown type 'float'",
            'A="open\n': "line 1: unterminated quoted value",
            'A="x" y\n': "line 1: unexpected text after quoted value",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)

    def test_parse_error_does_not_echo_line(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example("hunter2 is not a line\n")
        self.assertNotIn("hunter2", str(caught.exception))


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        result = check_env_contract(self.contract, VALID)
        self.assertTrue(result.ok)
        self.assertEqual(result.diagnostics, ())
        self.assertEqual(result.format(), "ok")

    def test_optional_key_may_be_absent_but_is_type_checked(self) -> None:
        contract = parse_env_example("WORKERS=4 # type: int, optional\n")
        self.assertTrue(check_env_contract(contract, {}).ok)
        result = check_env_contract(contract, {"WORKERS": "many"})
        self.assertEqual([d.kind for d in result.diagnostics], [TYPE_MISMATCH])

    def test_missing_and_extra_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["APP_NAME"]
        candidate["UNDOCUMENTED"] = "x"
        result = check_env_contract(self.contract, candidate)
        self.assertFalse(result.ok)
        self.assertEqual(
            [(d.kind, d.key) for d in result.diagnostics],
            [(MISSING, "APP_NAME"), (MISSING, "PORT"), (EXTRA, "UNDOCUMENTED")],
        )
        self.assertEqual(
            result.diagnostics[2].message, "key 'UNDOCUMENTED' is not documented in .env.example"
        )

    def test_type_errors(self) -> None:
        candidate = dict(VALID, PORT="80a", DEBUG="maybe", SITE_URL="example.com", SIGNING_SALT="")
        result = check_env_contract(self.contract, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in result.diagnostics],
            [
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_SALT"),
                (TYPE_MISMATCH, "SITE_URL"),
            ],
        )
        self.assertIn("key 'PORT' expected int, got '80a'", result.format())

    def test_accepted_type_values(self) -> None:
        contract = parse_env_example("N=1 # type: int\nB=1 # type: bool\n")
        for number in ("0", "-12", "+7"):
            for flag in ("TRUE", "no", "On", "0"):
                with self.subTest(number=number, flag=flag):
                    self.assertTrue(check_env_contract(contract, {"N": number, "B": flag}).ok)

    def test_deterministic_regardless_of_input_order(self) -> None:
        candidate = {"ZED": "1", "PORT": "x", "ALPHA": "2"}
        reordered = dict(reversed(list(candidate.items())))
        self.assertEqual(
            check_env_contract(self.contract, candidate),
            check_env_contract(self.contract, reordered),
        )


class TestMasking(unittest.TestCase):
    def test_secret_annotated_value_is_masked(self) -> None:
        contract = parse_env_example("SIGNING_SALT=x # type: secret\n")
        self.assertTrue(check_env_contract(contract, {"SIGNING_SALT": "hunter2"}).ok)
        result = check_env_contract(contract, {"SIGNING_SALT": ""})
        self.assertEqual(
            result.format(), f"type_mismatch: key 'SIGNING_SALT' expected secret, got {MASK!r}"
        )

    def test_credential_like_value_is_masked(self) -> None:
        contract = parse_env_example("AWS_ACCESS_KEY_ID= # type: int\n")
        raw = "AKIA" + "ABCD" * 4
        result = check_env_contract(contract, {"AWS_ACCESS_KEY_ID": raw})
        self.assertEqual([d.kind for d in result.diagnostics], [TYPE_MISMATCH])
        self.assertNotIn(raw, result.format() + repr(result))
        self.assertIn(MASK, result.format())

    def test_sensitive_named_value_is_masked_on_type_error(self) -> None:
        contract = parse_env_example(
            "DB_PASSWORD_ROTATION_DAYS=30 # type: int\n"
            "API_KEY_URL=https://x.example # type: url\n"
            "AUTH_ENABLED=true # type: bool\n"
        )
        candidate = {
            "DB_PASSWORD_ROTATION_DAYS": "hunter2",
            "API_KEY_URL": "hunter3",
            "AUTH_ENABLED": "hunter4",
        }
        result = check_env_contract(contract, candidate)
        self.assertEqual(len(result.diagnostics), 3)
        report = result.format() + repr(result)
        for raw in candidate.values():
            self.assertNotIn(raw, report)
        for diagnostic in result.diagnostics:
            self.assertIn(repr(MASK), diagnostic.message)

    def test_extra_key_values_never_appear(self) -> None:
        contract = parse_env_example("PORT=1 # type: int\n")
        result = check_env_contract(contract, {"PORT": "1", "GITHUB_TOKEN": "hunter2", "MISC": "plain"})
        report = result.format() + repr(result)
        self.assertNotIn("hunter2", report)
        self.assertNotIn("plain", report)

    def test_non_sensitive_value_is_shown(self) -> None:
        contract = parse_env_example("PORT=1 # type: int\n")
        result = check_env_contract(contract, {"PORT": "eighty"})
        self.assertIn("'eighty'", result.format())

    def test_sensitive_name_detection(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "OAUTH_CLIENT"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "SITE_URL", "KEYBOARD_LAYOUT"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))
        self.assertTrue(EnvEntry("DB_PASSWORD", "").secret)
        self.assertTrue(EnvEntry("SALT", "", "secret").secret)
        self.assertFalse(EnvEntry("PORT", "", "int").secret)


if __name__ == "__main__":
    unittest.main()
