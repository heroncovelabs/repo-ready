import unittest

from repo_ready.env_contract_checker_d26o8a_042 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo app"   # the display name
PORT=8080                    # type: int
DEBUG='false'                # type: bool
API_URL=https://api.test     # type: url
SESSION_SIGNING=             # type: secret
DB_PASSWORD=changeme
LOG_FILE=app.log             # optional
"""

VALID = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "true",
    "API_URL": "https://api.example.com/v1",
    "SESSION_SIGNING": "hunter2",
    "DB_PASSWORD": "hunter3",
}


class TestParse(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "SESSION_SIGNING", "DB_PASSWORD", "LOG_FILE"],
        )
        self.assertEqual(specs["APP_NAME"].default, "demo app")
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "int", True, 3, "8080"))
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNING"].type, "secret")
        self.assertEqual(specs["SESSION_SIGNING"].default, "")
        self.assertFalse(specs["LOG_FILE"].required)
        self.assertTrue(specs["DB_PASSWORD"].required)

    def test_hash_inside_quotes_is_kept(self) -> None:
        specs = parse_env_example('COLOR="#fff"  # type: str\nESC="a\\"b"\n')
        self.assertEqual(specs["COLOR"].default, "#fff")
        self.assertEqual(specs["ESC"].default, 'a"b')

    def test_unquoted_hash_without_space_is_value(self) -> None:
        specs = parse_env_example("ANCHOR=page#top\n")
        self.assertEqual(specs["ANCHOR"].default, "page#top")

    def test_errors_do_not_quote_line(self) -> None:
        cases = {
            "not a pair hunter2\n": "line 1: expected KEY=VALUE",
            "A=1\nA=2\n": "line 2: duplicate key A",
            "A=1 # type: float\n": "line 1: unknown type 'float' for A",
            'TOKEN="hunter2\n': "line 1: unterminated quoted value",
            'TOKEN="x" hunter2\n': "line 1: unexpected text after quoted value",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertEqual(str(ctx.exception), message)

    def test_spec_repr_hides_default(self) -> None:
        specs = parse_env_example("DB_PASSWORD=hunter2\n")
        self.assertNotIn("hunter2", repr(specs["DB_PASSWORD"]))


class TestCheck(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract OK")

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "APP_NAME")}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [("missing", "APP_NAME"), ("missing", "PORT")],
        )
        self.assertEqual(report.findings[0].message, "APP_NAME is required but not set")

    def test_optional_key_may_be_absent(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertNotIn("LOG_FILE", [f.key for f in report.findings])

    def test_extra_undocumented_keys(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "ZED": "1", "ALPHA": "2"})
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [("extra", "ALPHA"), ("extra", "ZED")],
        )
        self.assertEqual(
            report.findings[0].message, "ALPHA is set but not documented in .env.example"
        )

    def test_type_mismatches(self) -> None:
        bad = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "API_URL": "not-a-url",
        }
        report = check_env_contract(EXAMPLE, bad)
        self.assertEqual(
            [f.message for f in report.findings],
            [
                "API_URL expected url, got 'not-a-url'",
                "DEBUG expected bool, got 'maybe'",
                "PORT expected int, got 'eighty'",
            ],
        )

    def test_type_acceptance(self) -> None:
        good = {**VALID, "PORT": "-12", "DEBUG": "YES", "API_URL": "postgres://db:5432/x"}
        self.assertTrue(check_env_contract(EXAMPLE, good).ok)

    def test_empty_secret_is_type_mismatch(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "SESSION_SIGNING": ""})
        self.assertEqual(
            [f.message for f in report.findings],
            [f"SESSION_SIGNING expected secret, got {MASK}"],
        )

    def test_findings_are_ordered_and_deterministic(self) -> None:
        candidate = {"EXTRA": "1", "PORT": "x", **{k: VALID[k] for k in ("DEBUG", "API_URL")}}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [f.kind for f in first.findings],
            ["missing", "missing", "missing", "extra", "type_mismatch"],
        )


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "API_KEY", "STRIPE_APIKEY",
                     "CLIENT_SECRET", "PRIVATE_PEM", "AWS_ACCESS_KEY_ID", "KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "MONKEY", "KEYBOARD_LAYOUT", "API_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("PORT", "80"), "'80'")
        self.assertEqual(mask_value("DB_PASSWORD", "hunter2"), MASK)
        self.assertEqual(mask_value("SIGNING", "hunter2", EnvVarSpec("SIGNING", "secret")), MASK)

    def test_secret_values_never_in_output(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        example = (
            "SIGNING=  # type: secret\n"
            "API_TOKEN=  # type: int\n"
            "DB_PASSWORD=  # type: url\n"
            "PORT=  # type: int\n"
        )
        candidate = {
            "SIGNING": "",
            "API_TOKEN": raw,
            "DB_PASSWORD": raw,
            "PORT": "eighty",
            "UNDOCUMENTED_SECRET": raw,
        }
        report = check_env_contract(example, candidate)
        output = report.render() + repr(report)
        self.assertNotIn(raw, output)
        self.assertIn(f"API_TOKEN expected int, got {MASK}", output)
        self.assertIn(f"DB_PASSWORD expected url, got {MASK}", output)
        self.assertIn(f"SIGNING expected secret, got {MASK}", output)
        self.assertIn("PORT expected int, got 'eighty'", output)
        self.assertIn("UNDOCUMENTED_SECRET is set but not documented", output)

    def test_render_lists_findings(self) -> None:
        report = check_env_contract("PORT=1 # type: int\n", {"PORT": "x"})
        self.assertEqual(
            report.render(),
            "env contract: 1 problem(s)\n- [type_mismatch] PORT expected int, got 'x'",
        )


if __name__ == "__main__":
    unittest.main()
