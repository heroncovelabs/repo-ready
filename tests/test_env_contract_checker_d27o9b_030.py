import unittest

from repo_ready.env_contract_checker_d27o9b_030 import (
    MASK,
    EnvSpec,
    check_env,
    is_sensitive,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo app"   # the display name
PORT=8080                    # type: int
DEBUG='false'                # type: bool, optional
DATABASE_URL=                # type: url
API_TOKEN=changeme           # type: secret
DB_PASSWORD=
NOTE=a#b
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.local:5432/app",
    "API_TOKEN": "hunter2",
    "DB_PASSWORD": "hunter3",
    "NOTE": "x",
}


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = {spec.key: spec for spec in parse_env_example(EXAMPLE)}

    def test_keys_in_file_order_skipping_comments(self) -> None:
        keys = [spec.key for spec in parse_env_example(EXAMPLE)]
        self.assertEqual(
            keys, ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "DB_PASSWORD", "NOTE"]
        )

    def test_quoted_values_and_inline_comments(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].example, "demo app")
        self.assertEqual(self.specs["DEBUG"].example, "false")
        self.assertEqual(self.specs["PORT"].example, "8080")
        self.assertEqual(self.specs["DATABASE_URL"].example, "")
        self.assertEqual(self.specs["NOTE"].example, "a#b")

    def test_quoted_value_keeps_hash(self) -> None:
        (spec,) = parse_env_example('GREETING="hi # there"  # type: str\n')
        self.assertEqual(spec.example, "hi # there")

    def test_type_annotations(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].type, "str")
        self.assertEqual(self.specs["PORT"].type, "int")
        self.assertEqual(self.specs["DEBUG"].type, "bool")
        self.assertEqual(self.specs["DATABASE_URL"].type, "url")
        self.assertEqual(self.specs["API_TOKEN"].type, "secret")

    def test_optional_marker(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type"):
            parse_env_example("PORT=1 # type: float\n")

    def test_malformed_line_rejected_without_echoing_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("just-hunter2-text\n")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_unterminated_quote_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('TOKEN="hunter2\n')

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key PORT"):
            parse_env_example("PORT=1\nPORT=2\n")

    def test_spec_repr_hides_example_value(self) -> None:
        self.assertNotIn("changeme", repr(self.specs["API_TOKEN"]))


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        report = check_env(self.specs, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.format(), "env contract OK")

    def test_optional_key_may_be_absent(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertTrue(check_env(self.specs, env).ok)

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["API_TOKEN"]
        report = check_env(self.specs, env)
        self.assertEqual([f.key for f in report.by_kind("missing")], ["API_TOKEN", "PORT"])
        self.assertFalse(report.ok)

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        report = check_env(self.specs, env)
        self.assertEqual([f.key for f in report.by_kind("extra")], ["ALPHA", "ZETA"])
        self.assertIn("'2'", report.by_kind("extra")[0].message)

    def test_type_mismatches(self) -> None:
        env = dict(
            VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="not a url", API_TOKEN=""
        )
        report = check_env(self.specs, env)
        self.assertEqual(
            [f.key for f in report.by_kind("type")], ["API_TOKEN", "DATABASE_URL", "DEBUG", "PORT"]
        )
        port = next(f for f in report.findings if f.key == "PORT")
        self.assertEqual(port.message, "expected int, got 'eighty'")

    def test_accepted_type_forms(self) -> None:
        specs = [EnvSpec("N", "int"), EnvSpec("B", "bool"), EnvSpec("U", "url")]
        for env in (
            {"N": "-3", "B": "YES", "U": "https://example.com"},
            {"N": "+0", "B": "off", "U": "redis://cache:6379"},
        ):
            self.assertTrue(check_env(specs, env).ok, env)

    def test_findings_sorted_deterministically(self) -> None:
        env = {"ZZ": "1", "PORT": "x", "AA": "2"}
        first = check_env(self.specs, env)
        second = check_env(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        keys = [f.key for f in first.findings]
        self.assertEqual(keys, sorted(keys))

    def test_format_lists_every_finding(self) -> None:
        report = check_env(self.specs, {"PORT": "x"})
        lines = report.format().splitlines()
        self.assertEqual(len(lines), len(report.findings))
        self.assertIn("type: PORT: expected int, got 'x'", lines)
        self.assertIn("missing: APP_NAME: required key is not set", lines)


class TestMasking(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_sensitive_names(self) -> None:
        for key in ("DB_PASSWORD", "github_token", "AWS_SECRET_ACCESS_KEY", "STRIPE_API_KEY"):
            self.assertTrue(is_sensitive(key), key)
        for key in ("PORT", "APP_NAME", "DATABASE_URL"):
            self.assertFalse(is_sensitive(key), key)

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("hunter2", True), MASK)
        self.assertEqual(mask_value("plain", False), "'plain'")

    def test_secret_annotated_value_masked_on_type_error(self) -> None:
        specs = parse_env_example("SIGNING_SEED=x # type: secret\n")
        report = check_env(specs, {"SIGNING_SEED": ""})
        self.assertEqual(report.format(), f"type: SIGNING_SEED: expected secret, got {MASK}")

    def test_sensitive_named_value_masked_on_type_error(self) -> None:
        raw = "hunter2"
        report = check_env([EnvSpec("DB_PASSWORD", "int")], {"DB_PASSWORD": raw})
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))
        self.assertIn(MASK, report.format())

    def test_extra_sensitive_keys_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        env = dict(VALID_ENV, AWS_SECRET_ACCESS_KEY=raw, GITHUB_TOKEN="hunter2", REGION="eu")
        report = check_env(self.specs, env)
        text = report.format()
        self.assertNotIn(raw, text)
        self.assertNotIn("hunter2", text)
        self.assertNotIn(raw, repr(report))
        self.assertEqual(text.count(MASK), 2)
        self.assertIn("'eu'", text)

    def test_valid_secrets_never_echoed(self) -> None:
        env = dict(VALID_ENV, PORT="bad")
        text = check_env(self.specs, env).format()
        self.assertNotIn("hunter2", text)
        self.assertNotIn("hunter3", text)


if __name__ == "__main__":
    unittest.main()
