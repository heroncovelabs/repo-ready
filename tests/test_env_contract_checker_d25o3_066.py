import unittest
from dataclasses import FrozenInstanceError

from repo_ready.env_contract_checker_d25o3_066 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8000 # type: int
DEBUG='false'  # type: bool
DATABASE_URL=postgres://localhost/db # type: url
SENTRY_URL= # type: url?
API_TOKEN=changeme # type: secret
GREETING="say \\"hi\\"\\n" # type: str

"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "yes",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "API_TOKEN": "hunter2",
    "GREETING": "hello",
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_entries_in_file_order(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SENTRY_URL", "API_TOKEN", "GREETING"],
        )
        self.assertEqual(entries["PORT"], EnvEntry("PORT", "8000", "int", True, 3))

    def test_quoted_values_and_escapes(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["APP_NAME"].default, "demo app")
        self.assertEqual(entries["DEBUG"].default, "false")
        self.assertEqual(entries["GREETING"].default, 'say "hi"\n')

    def test_hash_inside_quotes_is_not_a_comment(self) -> None:
        entries = parse_env_example("COLOR=\"#fff\" # type: str\nTAG='a # b'\n")
        self.assertEqual(entries["COLOR"].default, "#fff")
        self.assertEqual(entries["TAG"].default, "a # b")

    def test_unquoted_hash_without_space_is_part_of_value(self) -> None:
        entries = parse_env_example("CHANNEL=room#1 # type: str\nEMPTY=#comment\n")
        self.assertEqual(entries["CHANNEL"].default, "room#1")
        self.assertEqual(entries["EMPTY"].default, "")

    def test_type_annotations_and_optional_suffix(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(entries["APP_NAME"].type, "str")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["API_TOKEN"].type, "secret")
        self.assertTrue(entries["DATABASE_URL"].required)
        self.assertFalse(entries["SENTRY_URL"].required)
        self.assertEqual(entries["SENTRY_URL"].type, "url")

    def test_comments_and_blank_lines_only(self) -> None:
        self.assertEqual(parse_env_example("# nothing\n\n   # indented\n"), {})

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key 'PORT'"):
            parse_env_example("PORT=1\nPORT=2\n")

    def test_malformed_lines_raise_without_echoing_value(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: expected KEY=VALUE"):
            parse_env_example("hunter2\n")
        with self.assertRaisesRegex(ValueError, "line 1: invalid key"):
            parse_env_example("1BAD=x\n")
        with self.assertRaises(ValueError) as caught:
            parse_env_example('API_TOKEN="hunter2\n')
        self.assertNotIn("hunter2", str(caught.exception))
        with self.assertRaisesRegex(ValueError, "unexpected text after quoted value"):
            parse_env_example("NAME='a' b\n")

    def test_entries_are_frozen(self) -> None:
        entry = parse_env_example("PORT=1\n")["PORT"]
        with self.assertRaises(FrozenInstanceError):
            entry.key = "OTHER"  # type: ignore[misc]


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.to_text(), "")

    def test_accepts_parsed_entries(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV).ok)

    def test_missing_required_key(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        report = check_env_contract(EXAMPLE, env)
        self.assertFalse(report.ok)
        self.assertEqual([(d.kind, d.key, d.value) for d in report.diagnostics], [(MISSING_KEY, "PORT", "")])
        self.assertEqual(report.diagnostics[0].message, "PORT is required but not set")

    def test_optional_key_may_be_missing_or_empty(self) -> None:
        self.assertTrue(check_env_contract(EXAMPLE, VALID_ENV).ok)
        self.assertTrue(check_env_contract(EXAMPLE, {**VALID_ENV, "SENTRY_URL": ""}).ok)
        report = check_env_contract(EXAMPLE, {**VALID_ENV, "SENTRY_URL": "nope"})
        self.assertEqual([d.kind for d in report.diagnostics], [TYPE_MISMATCH])

    def test_extra_undocumented_key(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID_ENV, "REGION": "eu-west-1"})
        self.assertEqual([(d.kind, d.key) for d in report.diagnostics], [(EXTRA_KEY, "REGION")])
        self.assertEqual(
            report.diagnostics[0].message, "REGION='eu-west-1' is not documented in .env.example"
        )

    def test_allowed_extra_keys_are_not_reported(self) -> None:
        env = {**VALID_ENV, "PATH": "/usr/bin", "HOME": "/root"}
        self.assertTrue(check_env_contract(EXAMPLE, env, allowed_extra=["PATH", "HOME"]).ok)

    def test_type_mismatches(self) -> None:
        env = {
            **VALID_ENV,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "localhost/db",
            "API_TOKEN": "",
        }
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [
                (TYPE_MISMATCH, "API_TOKEN"),
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )
        messages = {d.key: d.message for d in report.diagnostics}
        self.assertEqual(messages["PORT"], "PORT='eighty': expected an integer (int)")
        self.assertIn("expected a boolean", messages["DEBUG"])
        self.assertIn("expected a URL with scheme and host", messages["DATABASE_URL"])
        self.assertIn("expected a non-empty secret", messages["API_TOKEN"])

    def test_valid_typed_values(self) -> None:
        example = "N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n"
        for n, b, u in [("-3", "TRUE", "https://example.com"), ("+0", "off", "redis://h:6379/0")]:
            self.assertTrue(check_env_contract(example, {"N": n, "B": b, "U": u}).ok)

    def test_malformed_url_is_a_mismatch(self) -> None:
        report = check_env_contract("U=x # type: url\n", {"U": "http://[::1"})
        self.assertEqual([d.kind for d in report.diagnostics], [TYPE_MISMATCH])

    def test_diagnostics_are_sorted_and_deterministic(self) -> None:
        env = {"ZETA": "1", "PORT": "x", "ALPHA": "2", "APP_NAME": "a", "DEBUG": "no"}
        first = check_env_contract(EXAMPLE, env)
        reordered = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, reordered)
        self.assertEqual(
            [(d.kind, d.key) for d in first.diagnostics],
            [
                (MISSING_KEY, "API_TOKEN"),
                (MISSING_KEY, "DATABASE_URL"),
                (MISSING_KEY, "GREETING"),
                (EXTRA_KEY, "ALPHA"),
                (EXTRA_KEY, "ZETA"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )
        self.assertEqual(first.to_text().splitlines()[0], "missing_key: API_TOKEN is required but not set")


class MaskingTest(unittest.TestCase):
    def assert_never_shown(self, raw: str, report) -> None:
        self.assertNotIn(raw, report.to_text())
        for diagnostic in report.diagnostics:
            self.assertNotIn(raw, diagnostic.value)
            self.assertNotIn(raw, diagnostic.message)
            self.assertNotIn(raw, repr(diagnostic))

    def test_secret_annotated_value_is_masked(self) -> None:
        entries = parse_env_example("OPAQUE=x # type: secret\n")
        self.assertTrue(entries["OPAQUE"].sensitive)
        report = check_env_contract(entries, {"OPAQUE": ""})
        self.assertEqual(report.diagnostics[0].value, MASK)
        self.assertEqual(
            report.diagnostics[0].message, f"OPAQUE={MASK}: expected a non-empty secret (secret)"
        )
        self.assertEqual(mask_value("OPAQUE", "hunter2", entries["OPAQUE"].sensitive), MASK)

    def test_secret_annotated_valid_value_never_appears(self) -> None:
        raw = "hunter2"
        report = check_env_contract("OPAQUE=x # type: secret\n", {"OPAQUE": raw, "REGION": "eu"})
        self.assertEqual([d.key for d in report.diagnostics], ["REGION"])
        self.assert_never_shown(raw, report)

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        report = check_env_contract("DB_PASSWORD=x # type: int\n", {"DB_PASSWORD": raw})
        self.assertEqual(report.diagnostics[0].kind, TYPE_MISMATCH)
        self.assertEqual(report.diagnostics[0].message, f"DB_PASSWORD={MASK}: expected an integer (int)")
        self.assert_never_shown(raw, report)

    def test_sensitive_named_extra_key_is_masked(self) -> None:
        raw = "ghp_" + "Zy9" * 8
        env = {
            "GITHUB_TOKEN": raw,
            "STRIPE_API_KEY": raw,
            "aws_secret_access_key": raw,
            "SESSION_COOKIE": raw,
        }
        report = check_env_contract("", env)
        self.assertEqual(len(report.diagnostics), 4)
        self.assertTrue(all(d.kind == EXTRA_KEY and d.value == MASK for d in report.diagnostics))
        self.assert_never_shown(raw, report)

    def test_non_sensitive_values_are_shown(self) -> None:
        self.assertEqual(mask_value("REGION", "eu"), "'eu'")
        self.assertEqual(mask_value("REGION", "eu", sensitive=True), MASK)

    def test_is_sensitive_name(self) -> None:
        for key in ["API_KEY", "APIKEY", "db_password", "JWT_SECRET", "AUTH_HEADER", "SENTRY_DSN", "PWD"]:
            self.assertTrue(is_sensitive_name(key), key)
        for key in ["PORT", "DEBUG", "MONKEY", "DSNAME", "REGION"]:
            self.assertFalse(is_sensitive_name(key), key)


if __name__ == "__main__":
    unittest.main()
