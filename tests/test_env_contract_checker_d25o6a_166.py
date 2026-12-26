import unittest

from repo_ready.env_contract_checker_d25o6a_166 import (
    MASK,
    EnvEntry,
    check_env_contract,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo app"   # display name
PORT=8080  # type: int
DEBUG='false' # type: bool
DATABASE_URL=postgres://localhost/db  # type: url
API_TOKEN=  # type: secret
SENTRY_DSN=  # type: url optional
GREETING="hello # not a comment"

"""

VALID = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "True",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "API_TOKEN": "hunter2",
    "GREETING": "hi",
}


class ParseTests(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        entries = {entry.key: entry for entry in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "SENTRY_DSN", "GREETING"],
        )
        self.assertEqual(entries["APP_NAME"], EnvEntry("APP_NAME", "demo app", None, True, 2))
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].default, "false")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(entries["API_TOKEN"].type, "secret")
        self.assertEqual(entries["API_TOKEN"].default, "")
        self.assertFalse(entries["SENTRY_DSN"].required)
        self.assertEqual(entries["SENTRY_DSN"].type, "url")
        self.assertEqual(entries["GREETING"].default, "hello # not a comment")

    def test_unquoted_hash_without_space_is_part_of_value(self) -> None:
        (entry,) = parse_env_example("COLOR=#fff # type: secret\n")
        self.assertEqual(entry.default, "#fff")
        self.assertEqual(entry.type, "secret")

    def test_rejects_unknown_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type"):
            parse_env_example("PORT=1 # type: float\n")

    def test_rejects_malformed_lines_without_echoing_them(self) -> None:
        for text in ("not a pair\n", "1BAD=x\n", 'TOKEN="hunter2\n', "A='x' y\n"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "line 1") as ctx:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_duplicate_keys(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key A"):
            parse_env_example("A=1\nA=2\n")


class CheckTests(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.format(), "env contract OK")

    def test_accepts_parsed_entries(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_missing_required_and_extra_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["API_TOKEN"]
        candidate["UNDOCUMENTED"] = "x"
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [("extra", "UNDOCUMENTED"), ("missing", "API_TOKEN"), ("missing", "PORT")],
        )

    def test_optional_key_may_be_missing(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertNotIn("SENTRY_DSN", [d.key for d in report.diagnostics])

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [str(d) for d in report.diagnostics],
            [
                "type_mismatch: DATABASE_URL: expected url, got 'localhost'",
                "type_mismatch: DEBUG: expected bool, got 'maybe'",
                "type_mismatch: PORT: expected int, got 'eighty'",
            ],
        )

    def test_valid_type_values(self) -> None:
        contract = "N=0 # type: int\nB=1 # type: bool\nU=x # type: url\n"
        for n, b in (("-5", "yes"), ("+7", "OFF"), ("12", "0")):
            with self.subTest(n=n, b=b):
                report = check_env_contract(contract, {"N": n, "B": b, "U": "https://e.com"})
                self.assertTrue(report.ok)

    def test_output_is_deterministic(self) -> None:
        candidate = {"Z": "1", "A": "2", "PORT": "x"}
        first = check_env_contract(EXAMPLE, candidate).format()
        reordered = dict(reversed(list(candidate.items())))
        self.assertEqual(first, check_env_contract(EXAMPLE, reordered).format())


class MaskingTests(unittest.TestCase):
    def test_sensitive_named_value_is_masked(self) -> None:
        secret = "s3cr3t-" + "value"
        report = check_env_contract("DB_PASSWORD_LEN=1 # type: int\n", {"DB_PASSWORD_LEN": secret})
        text = report.format()
        self.assertNotIn(secret, text)
        self.assertIn(MASK, text)

    def test_secret_annotated_value_is_masked(self) -> None:
        secret = "hunter2"
        entry = EnvEntry("SIGNING_SEED", "", "secret", True, 1)
        self.assertEqual(mask_value(entry.key, secret, entry.sensitive), MASK)

    def test_sensitive_names_detected(self) -> None:
        for key in ("API_KEY", "GITHUB_TOKEN", "client_secret", "AUTH_HEADER", "PRIVATE_KEY"):
            with self.subTest(key=key):
                self.assertEqual(mask_value(key, "hunter2"), MASK)
        self.assertEqual(mask_value("PORT", "8080"), "8080")

    def test_url_credentials_are_masked(self) -> None:
        password = "hun" + "ter2"
        contract = "CACHE_URL=x # type: url\nDATABASE_URL=x # type: url\n"
        candidate = {
            "CACHE_URL": "redis://user:" + password + "@",
            "DATABASE_URL": "postgres://db/app",
        }
        report = check_env_contract(contract, candidate)
        self.assertNotIn(password, report.format())
        self.assertEqual(mask_value("CACHE_URL", f"redis://u:{password}@h:1/0"), f"redis://{MASK}@h:1/0")

    def test_no_raw_values_in_any_diagnostic(self) -> None:
        secrets = {"API_TOKEN": "tok-" + "abc123", "EXTRA_SECRET": "xyz-" + "789"}
        report = check_env_contract(EXAMPLE, dict(VALID, **secrets))
        text = report.format() + repr(report)
        for value in secrets.values():
            self.assertNotIn(value, text)


if __name__ == "__main__":
    unittest.main()
