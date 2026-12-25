import unittest

from repo_ready.env_contract_checker_d24e1_099 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvExampleEntry,
    EnvExampleError,
    check_env_contract,
    format_report,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # display name
PORT=8080  # type: int
DEBUG='false' # type: bool
DATABASE_URL=  # type: url
SIGNING_KEY=  # type: secret
WEBHOOK_HMAC=  # type: secret

LOG_LEVEL=info
"""

# Assembled so no credential-like literal appears whole in the source.
RAW_SECRET = "s3cr3t-" + "value-" * 3 + "xyz"


def valid_env() -> dict[str, str]:
    return {
        "APP_NAME": "prod",
        "PORT": "443",
        "DEBUG": "true",
        "DATABASE_URL": "postgres://db.internal:5432/app",
        "SIGNING_KEY": RAW_SECRET,
        "WEBHOOK_HMAC": "hunter2",
        "LOG_LEVEL": "warn",
    }


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        entries = {e.key: e for e in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_KEY", "WEBHOOK_HMAC", "LOG_LEVEL"],
        )
        self.assertEqual(entries["APP_NAME"], EnvExampleEntry("APP_NAME", "demo app", "str", 2))
        self.assertEqual(entries["PORT"], EnvExampleEntry("PORT", "8080", "int", 3))
        self.assertEqual(entries["DEBUG"].default, "false")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["SIGNING_KEY"].type, "secret")
        self.assertEqual(entries["LOG_LEVEL"].type, "str")

    def test_required_iff_no_default(self) -> None:
        entries = {e.key: e for e in parse_env_example(EXAMPLE)}
        self.assertTrue(entries["DATABASE_URL"].required)
        self.assertFalse(entries["PORT"].required)

    def test_hash_inside_quotes_is_kept(self) -> None:
        (entry,) = parse_env_example('COLOR="#fff # not a comment"  # type: str\n')
        self.assertEqual(entry.default, "#fff # not a comment")

    def test_hash_without_preceding_space_is_value(self) -> None:
        (entry,) = parse_env_example("ANCHOR=page#top\n")
        self.assertEqual(entry.default, "page#top")

    def test_type_annotation_is_case_insensitive(self) -> None:
        (entry,) = parse_env_example("WORKERS=4 # TYPE: Int\n")
        self.assertEqual(entry.type, "int")

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_line_raises_without_echoing_content(self) -> None:
        with self.assertRaises(EnvExampleError) as ctx:
            parse_env_example("OK=1\n" + RAW_SECRET + "\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn(RAW_SECRET, str(ctx.exception))

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "unterminated"):
            parse_env_example('NAME="oops\n')

    def test_text_after_quoted_value_raises(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "after quoted value"):
            parse_env_example('NAME="a" b\n')

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "line 2: duplicate key A"):
            parse_env_example("A=1\nA=2\n")


class CheckEnvContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = parse_env_example(EXAMPLE)

    def test_valid_config_passes(self) -> None:
        report = check_env_contract(self.entries, valid_env())
        self.assertTrue(report.ok)
        self.assertEqual(format_report(report), "env contract OK")

    def test_optional_keys_may_be_absent(self) -> None:
        env = valid_env()
        for key in ("APP_NAME", "PORT", "DEBUG", "LOG_LEVEL"):
            del env[key]
        self.assertTrue(check_env_contract(self.entries, env).ok)

    def test_missing_required_keys(self) -> None:
        env = valid_env()
        del env["DATABASE_URL"]
        env["SIGNING_KEY"] = ""
        report = check_env_contract(self.entries, env)
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [(MISSING_KEY, "DATABASE_URL"), (MISSING_KEY, "SIGNING_KEY")],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = valid_env()
        env["ZETA"] = "1"
        env["ALPHA"] = "visible"
        report = check_env_contract(self.entries, env)
        self.assertEqual([d.key for d in report.by_kind(EXTRA_KEY)], ["ALPHA", "ZETA"])
        self.assertIn("'visible'", report.diagnostics[0].message)

    def test_type_mismatches(self) -> None:
        env = valid_env()
        env.update(PORT="80a", DEBUG="maybe", DATABASE_URL="not a url")
        report = check_env_contract(self.entries, env)
        self.assertEqual(
            [(d.key, d.message) for d in report.by_kind(TYPE_MISMATCH)],
            [
                ("DATABASE_URL", "DATABASE_URL: expected url, got 'not a url'"),
                ("DEBUG", "DEBUG: expected bool, got 'maybe'"),
                ("PORT", "PORT: expected int, got '80a'"),
            ],
        )

    def test_accepted_type_spellings(self) -> None:
        env = valid_env()
        env.update(PORT="-1", DEBUG="YES", DATABASE_URL="https://example.com")
        self.assertTrue(check_env_contract(self.entries, env).ok)

    def test_diagnostics_are_deterministically_ordered(self) -> None:
        env = valid_env()
        del env["DATABASE_URL"]
        env.update(PORT="x", EXTRA="1")
        report = check_env_contract(self.entries, env)
        self.assertEqual(
            [d.kind for d in report.diagnostics], [MISSING_KEY, TYPE_MISMATCH, EXTRA_KEY]
        )
        reordered = dict(reversed(list(env.items())))
        self.assertEqual(check_env_contract(self.entries, reordered), report)


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "db_password", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "LOG_LEVEL"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_annotation_marks_entry_sensitive(self) -> None:
        entries = parse_env_example("PIN_CODE=  # type: secret\nRETRIES=  # type: int\n")
        self.assertTrue(entries[0].sensitive)
        self.assertFalse(entries[1].sensitive)
        report = check_env_contract(entries, {"PIN_CODE": RAW_SECRET, "RETRIES": "3"})
        self.assertTrue(report.ok)

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        entries = parse_env_example("SESSION_TTL=  # type: int\n")
        report = check_env_contract(entries, {"SESSION_TTL": RAW_SECRET})
        (diag,) = report.diagnostics
        self.assertEqual(diag.message, f"SESSION_TTL: expected int, got {MASK}")
        self.assertNotIn(RAW_SECRET, format_report(report))

    def test_sensitive_named_extra_key_is_masked(self) -> None:
        report = check_env_contract([], {"STRIPE_API_KEY": RAW_SECRET, "REGION": "eu"})
        output = format_report(report)
        self.assertNotIn(RAW_SECRET, output)
        self.assertIn(f"STRIPE_API_KEY: undocumented key (value {MASK})", output)
        self.assertIn("'eu'", output)

    def test_raw_secrets_never_appear_in_any_output(self) -> None:
        entries = parse_env_example(EXAMPLE + "DB_PASSWORD=  # type: int\n")
        env = valid_env()
        env.update(DB_PASSWORD=RAW_SECRET, OAUTH_TOKEN="hunter2", PORT="bad")
        report = check_env_contract(entries, env)
        rendered = format_report(report) + repr(report)
        for raw in (RAW_SECRET, "hunter2"):
            self.assertNotIn(raw, rendered)
        self.assertEqual(rendered.count(MASK), 4)  # two diagnostics, each in text and repr


if __name__ == "__main__":
    unittest.main()
