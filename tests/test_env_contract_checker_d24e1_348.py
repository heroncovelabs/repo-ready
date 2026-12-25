import unittest

from repo_ready.env_contract_checker_d24e1_348 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8080  # type: int
DEBUG=false # type: bool, optional
SITE_URL='https://example.com/#home' # type: url
SESSION_SALT=  # type: secret
DB_PASSWORD=changeme
GREETING=hello # world

"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "TRUE",
    "SITE_URL": "https://example.org",
    "SESSION_SALT": "hunter2",
    "DB_PASSWORD": "hunter3",
    "GREETING": "hi",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        entries = {entry.key: entry for entry in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SESSION_SALT", "DB_PASSWORD", "GREETING"],
        )
        self.assertEqual(entries["APP_NAME"], EnvEntry("APP_NAME", "demo app", "str", True, 2))
        self.assertEqual(entries["PORT"], EnvEntry("PORT", "8080", "int", True, 3))
        self.assertEqual(entries["DEBUG"], EnvEntry("DEBUG", "false", "bool", False, 4))
        self.assertEqual(entries["SITE_URL"].default, "https://example.com/#home")
        self.assertEqual(entries["SITE_URL"].type, "url")
        self.assertEqual(entries["SESSION_SALT"].default, "")
        self.assertEqual(entries["SESSION_SALT"].type, "secret")
        self.assertEqual(entries["GREETING"].default, "hello")

    def test_double_quoted_escapes_and_hash_inside_value(self) -> None:
        (entry,) = parse_env_example('MOTD="say \\"hi\\" # not a comment\\n" # type: str\n')
        self.assertEqual(entry.default, 'say "hi" # not a comment\n')

    def test_hash_without_leading_space_is_part_of_unquoted_value(self) -> None:
        (entry,) = parse_env_example("COLOR=#fff\nANCHOR=page#top\n")[1:]
        self.assertEqual(entry.default, "page#top")
        self.assertEqual(parse_env_example("COLOR=#fff\n")[0].default, "")

    def test_sensitive_property(self) -> None:
        entries = {entry.key: entry for entry in parse_env_example(EXAMPLE)}
        self.assertTrue(entries["SESSION_SALT"].sensitive)
        self.assertTrue(entries["DB_PASSWORD"].sensitive)
        self.assertFalse(entries["PORT"].sensitive)

    def test_malformed_lines_raise_without_echoing_content(self) -> None:
        cases = {
            "NOT A PAIR hunter2\n": "expected KEY=value",
            "1BAD=hunter2\n": "expected KEY=value",
            'TOKEN="hunter2\n': "unterminated double-quoted",
            "TOKEN='hunter2\n": "unterminated single-quoted",
            "TOKEN='hunter2' trailing\n": "unexpected text",
            "PORT=1 # type: float\n": "unknown type",
            "A=1\nA=2\n": "duplicate key",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertIn(expected, str(caught.exception))
                self.assertNotIn("hunter2", str(caught.exception))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])
        self.assertEqual(format_diagnostics(check_env_contract(EXAMPLE, VALID)), "")

    def test_accepts_parsed_entries(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), [])

    def test_optional_key_may_be_absent(self) -> None:
        candidate = dict(VALID)
        del candidate["DEBUG"]
        self.assertEqual(check_env_contract(EXAMPLE, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["APP_NAME"]
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics], [(MISSING, "APP_NAME"), (MISSING, "PORT")]
        )
        self.assertEqual(diagnostics[1].message, "required key is missing (line 3)")

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, LOG_LEVEL="debug")
        (diagnostic,) = check_env_contract(EXAMPLE, candidate)
        self.assertEqual((diagnostic.kind, diagnostic.key), (EXTRA, "LOG_LEVEL"))
        self.assertEqual(diagnostic.value, "'debug'")

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="80a", DEBUG="maybe", SITE_URL="example.org")
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [(TYPE_MISMATCH, "DEBUG"), (TYPE_MISMATCH, "PORT"), (TYPE_MISMATCH, "SITE_URL")],
        )
        self.assertEqual(diagnostics[1].message, "expected int, got '80a'")

    def test_accepted_type_forms(self) -> None:
        contract = "N=0 # type: int\nB=x # type: bool\nU=x # type: url\n"
        for n, b in (("-3", "yes"), ("+7", "Off"), ("0", "1")):
            with self.subTest(n=n, b=b):
                candidate = {"N": n, "B": b, "U": "postgres://db.local:5432/app"}
                self.assertEqual(check_env_contract(contract, candidate), [])

    def test_diagnostics_are_sorted_and_deterministic(self) -> None:
        candidate = {"ZED": "1", "PORT": "x", "ALPHA": "2", "SITE_URL": "nope"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(d.kind, d.key) for d in first],
            [
                (MISSING, "APP_NAME"),
                (MISSING, "DB_PASSWORD"),
                (MISSING, "GREETING"),
                (MISSING, "SESSION_SALT"),
                (EXTRA, "ALPHA"),
                (EXTRA, "ZED"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SITE_URL"),
            ],
        )

    def test_non_string_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, dict(VALID, PORT=8080))


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "OAUTH_CLIENT"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "SITE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_values_never_appear_in_output(self) -> None:
        raw_secret = "sk_" + "live_" + "abc123" * 3
        raw_token = "tok-" + "9" * 12
        contract = (
            "SIGNING_SECRET=  # type: secret\n"
            "OPAQUE=  # type: secret\n"
            "RETRY_TOKEN_COUNT=3  # type: int\n"
        )
        candidate = {
            "OPAQUE": raw_secret,
            "RETRY_TOKEN_COUNT": raw_token,
            "STRIPE_API_KEY": raw_secret,
            "SESSION_COOKIE": raw_token,
        }
        diagnostics = check_env_contract(contract, candidate)
        rendered = format_diagnostics(diagnostics)
        self.assertEqual(
            [(d.kind, d.key, d.value) for d in diagnostics],
            [
                (MISSING, "SIGNING_SECRET", None),
                (EXTRA, "SESSION_COOKIE", MASK),
                (EXTRA, "STRIPE_API_KEY", MASK),
                (TYPE_MISMATCH, "RETRY_TOKEN_COUNT", MASK),
            ],
        )
        for diagnostic in diagnostics:
            for text in (str(diagnostic), repr(diagnostic), diagnostic.message):
                self.assertNotIn(raw_secret, text)
                self.assertNotIn(raw_token, text)
        self.assertNotIn(raw_secret, rendered)
        self.assertNotIn(raw_token, rendered)
        self.assertIn(f"expected int, got {MASK}", rendered)

    def test_non_sensitive_values_are_shown(self) -> None:
        (diagnostic,) = check_env_contract("PIN=0  # type: int\n", {"PIN": "12ab"})
        self.assertEqual(diagnostic.message, "expected int, got '12ab'")

    def test_mask_does_not_leak_length(self) -> None:
        short = check_env_contract("", {"API_TOKEN": "a"})[0]
        long = check_env_contract("", {"API_TOKEN": "a" * 40})[0]
        self.assertEqual(short.message, long.message)


if __name__ == "__main__":
    unittest.main()
