import unittest

from repo_ready.env_contract_checker_d24a6_187 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    check_env_contract,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME="demo app"  # display name
export PORT=8000 # type: int
DEBUG='false' # type: bool, optional
DATABASE_URL=postgres://localhost/db # type: url
SESSION_KEY= # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info # optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/app",
    "SESSION_KEY": "hunter2",
    "DB_PASSWORD": "hunter3",
    "LOG_LEVEL": "debug",
}


class TestParse(unittest.TestCase):
    def test_parses_keys_in_order_skipping_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "DATABASE_URL",
                "SESSION_KEY",
                "DB_PASSWORD",
                "LOG_LEVEL",
            ],
        )

    def test_quoted_and_unquoted_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].default, "demo app")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["PORT"].default, "8000")
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/db")
        self.assertEqual(specs["SESSION_KEY"].default, "")

    def test_hash_inside_quotes_is_kept(self) -> None:
        specs = parse_env_example('A="x # y" # type: secret\nB=a#b\n')
        self.assertEqual(specs["A"].default, "x # y")
        self.assertEqual(specs["A"].type, "secret")
        self.assertEqual(specs["B"].default, "a#b")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('A="say \\"hi\\"\\n"\n')
        self.assertEqual(specs["A"].default, 'say "hi"\n')

    def test_type_annotations_and_optional(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SESSION_KEY"].type, "secret")
        self.assertIsNone(specs["APP_NAME"].type)
        self.assertTrue(specs["PORT"].required)
        self.assertFalse(specs["DEBUG"].required)
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertEqual(specs["PORT"].line, 3)

    def test_secret_flag(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertTrue(specs["SESSION_KEY"].secret)
        self.assertTrue(specs["DB_PASSWORD"].secret)
        self.assertFalse(specs["PORT"].secret)

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type"):
            parse_env_example("A=1 # type: float\n")

    def test_malformed_lines_rejected_without_echoing_content(self) -> None:
        for text in ("NOEQUALS hunter2\n", "1BAD=hunter2\n", 'A="hunter2\n', "A='hunter2' x\n"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn("line 1", str(ctx.exception))
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key A"):
            parse_env_example("A=1\nA=2\n")


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_passes(self) -> None:
        report = check_env_contract(self.specs, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "")

    def test_optional_keys_may_be_absent(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("DEBUG", "LOG_LEVEL")}
        self.assertTrue(check_env_contract(self.specs, candidate).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "APP_NAME")}
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(MISSING_KEY, "APP_NAME"), (MISSING_KEY, "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        report = check_env_contract(self.specs, {**VALID, "ZETA": "1", "ALPHA": "x"})
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(EXTRA_KEY, "ALPHA"), (EXTRA_KEY, "ZETA")],
        )
        self.assertIn("'x'", report.findings[0].message)

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "DATABASE_URL": "not a url",
        }
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )
        self.assertEqual(report.findings[2].message, "expected int, got 'eighty'")

    def test_accepted_type_spellings(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=x # type: bool\nU=x # type: url\n")
        for n, b in (("-3", "TRUE"), ("+0", "off"), ("42", "Yes")):
            with self.subTest(n=n, b=b):
                report = check_env_contract(specs, {"N": n, "B": b, "U": "http://h"})
                self.assertTrue(report.ok)

    def test_findings_ordered_by_kind_then_key(self) -> None:
        candidate = {**VALID, "PORT": "x", "EXTRA": "1"}
        del candidate["APP_NAME"]
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [f.kind for f in report.findings], [MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH]
        )
        self.assertFalse(report.ok)

    def test_deterministic(self) -> None:
        candidate = {"B_EXTRA": "1", "PORT": "x", "A_EXTRA": "2"}
        first = check_env_contract(self.specs, candidate)
        second = check_env_contract(self.specs, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "PRIVATE_KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))
        for name in ("PORT", "DATABASE_URL", "LOG_LEVEL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name))

    def test_secret_typed_value_masked_in_type_mismatch(self) -> None:
        specs = parse_env_example("SIGNING= # type: secret\n")
        self.assertTrue(check_env_contract(specs, {"SIGNING": "hunter2"}).ok)
        report = check_env_contract(specs, {"SIGNING": ""})
        self.assertEqual(
            [(f.kind, f.message) for f in report.findings],
            [(TYPE_MISMATCH, f"expected secret, got {MASK}")],
        )

    def test_sensitive_named_value_masked_in_type_mismatch(self) -> None:
        specs = parse_env_example("AUTH_TIMEOUT=30 # type: int\n")
        raw = "hunter2-not-an-int"
        report = check_env_contract(specs, {"AUTH_TIMEOUT": raw})
        self.assertEqual(report.findings[0].message, f"expected int, got {MASK}")
        self.assertNotIn(raw, report.render())

    def test_sensitive_extra_key_masked(self) -> None:
        specs = parse_env_example("PORT=1 # type: int\n")
        raw = "ghp_" + "a1B2" * 9
        report = check_env_contract(specs, {"PORT": "1", "GITHUB_TOKEN": raw})
        self.assertEqual(report.findings[0].kind, EXTRA_KEY)
        self.assertIn(MASK, report.findings[0].message)
        self.assertNotIn(raw, report.render())

    def test_no_raw_secret_in_any_diagnostic(self) -> None:
        raw = "hunter2"
        specs = parse_env_example(EXAMPLE)
        candidate = {
            "PORT": "x",
            "DB_PASSWORD": raw,
            "SESSION_KEY": raw,
            "STRIPE_API_KEY": raw,
            "CLIENT_SECRET": raw,
        }
        report = check_env_contract(specs, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                (MISSING_KEY, "APP_NAME"),
                (MISSING_KEY, "DATABASE_URL"),
                (EXTRA_KEY, "CLIENT_SECRET"),
                (EXTRA_KEY, "STRIPE_API_KEY"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )
        self.assertNotIn(raw, report.render())
        self.assertEqual(report.render().count(MASK), 2)


if __name__ == "__main__":
    unittest.main()
