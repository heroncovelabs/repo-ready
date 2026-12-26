import unittest

from repo_ready.env_contract_checker_d26o8b_018 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    is_sensitive_key,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
APP_NAME="Repo Ready"  # shown in the UI
PORT=8000  # type: int
export DEBUG=false  # type: bool optional
DATABASE_URL='postgres://localhost:5432/app'  # type: url
SIGNING_SEED=  # type: secret
API_TOKEN=
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/app",
    "SIGNING_SEED": "hunter2",
    "API_TOKEN": "hunter3",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        entries = {entry.key: entry for entry in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_SEED", "API_TOKEN"],
        )
        self.assertEqual(entries["APP_NAME"].default, "Repo Ready")
        self.assertEqual(entries["APP_NAME"].type, "string")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["PORT"].default, "8000")
        self.assertEqual(entries["PORT"].line, 3)
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertFalse(entries["DEBUG"].required)
        self.assertTrue(entries["PORT"].required)
        self.assertEqual(entries["DATABASE_URL"].default, "postgres://localhost:5432/app")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["SIGNING_SEED"].type, "secret")
        self.assertEqual(entries["SIGNING_SEED"].default, "")

    def test_hash_inside_quotes_is_kept(self) -> None:
        (entry,) = parse_env_example('COLOR="#fff # not a comment"  # type: string\n')
        self.assertEqual(entry.default, "#fff # not a comment")

    def test_hash_without_leading_space_is_part_of_value(self) -> None:
        (entry,) = parse_env_example("ANCHOR=page#top\n")
        self.assertEqual(entry.default, "page#top")

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=1.5  # type: float\n")

    def test_malformed_line_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: expected KEY=VALUE"):
            parse_env_example("OK=1\nnot a pair\n")

    def test_invalid_key_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("1BAD=x\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key PORT"):
            parse_env_example("PORT=1\nPORT=2\n")

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('NAME="open\n')

    def test_text_after_quoted_value_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unexpected text"):
            parse_env_example('NAME="a" b\n')

    def test_entry_repr_hides_default(self) -> None:
        (entry,) = parse_env_example("SIGNING_SEED=hunter2  # type: secret\n")
        self.assertNotIn("hunter2", repr(entry))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "")

    def test_optional_key_may_be_absent(self) -> None:
        env = {k: v for k, v in VALID_ENV.items() if k != "DEBUG"}
        self.assertTrue(check_env_contract(EXAMPLE, env).ok)

    def test_accepts_parsed_entries(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertTrue(check_env_contract(entries, VALID_ENV).ok)

    def test_missing_required_keys(self) -> None:
        env = {k: v for k, v in VALID_ENV.items() if k not in ("PORT", "API_TOKEN")}
        report = check_env_contract(EXAMPLE, env)
        self.assertFalse(report.ok)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(MISSING_KEY, "API_TOKEN"), (MISSING_KEY, "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(EXTRA_KEY, "ALPHA"), (EXTRA_KEY, "ZETA")],
        )

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )
        self.assertIn("PORT expected int, got 'eighty'", report.format())

    def test_type_checks_accept_valid_forms(self) -> None:
        example = "N=  # type: int\nB=  # type: bool\nU=  # type: url\n"
        for env in (
            {"N": "-42", "B": "YES", "U": "redis://cache:6379/0"},
            {"N": "+7", "B": "off", "U": "http://localhost"},
        ):
            self.assertTrue(check_env_contract(example, env).ok, env)
        for env in (
            {"N": "4.2", "B": "true", "U": "http://x"},
            {"N": "1", "B": "", "U": "http://x"},
            {"N": "1", "B": "true", "U": "http:///path"},
            {"N": "", "B": "true", "U": "http://x"},
        ):
            self.assertFalse(check_env_contract(example, env).ok, env)

    def test_findings_sorted_by_kind_then_key(self) -> None:
        env = dict(VALID_ENV, PORT="x", EXTRA="1")
        del env["APP_NAME"]
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [f.kind for f in report.findings], [MISSING_KEY, TYPE_MISMATCH, EXTRA_KEY]
        )

    def test_is_deterministic(self) -> None:
        env = dict(VALID_ENV, PORT="x", B_EXTRA="1", A_EXTRA="2")
        reversed_env = dict(reversed(list(env.items())))
        self.assertEqual(
            check_env_contract(EXAMPLE, env), check_env_contract(EXAMPLE, reversed_env)
        )


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for key in (
            "API_TOKEN",
            "DB_PASSWORD",
            "client_secret",
            "AWS_ACCESS_KEY",
            "PRIVATE_CERT",
            "SENTRY_DSN",
            "AUTH",
        ):
            self.assertTrue(is_sensitive_key(key), key)
        for key in ("PORT", "DEBUG", "KEYBOARD_LAYOUT", "MONKEY"):
            self.assertFalse(is_sensitive_key(key), key)

    def test_secret_annotated_value_is_masked(self) -> None:
        example = "SIGNING_SEED=  # type: secret\nPORT=  # type: int\n"
        raw = "x" + "9" * 6
        report = check_env_contract(example, {"SIGNING_SEED": raw, "PORT": raw})
        self.assertEqual([f.key for f in report.findings], ["PORT"])
        self.assertIn(f"PORT expected int, got {raw!r}", report.format())
        self.assertEqual(report.values, (("PORT", repr(raw)), ("SIGNING_SEED", MASK)))
        self.assertTrue(EnvEntry("SIGNING_SEED", type="secret").sensitive)

    def test_empty_secret_is_type_mismatch(self) -> None:
        report = check_env_contract("SIGNING_SEED=  # type: secret\n", {"SIGNING_SEED": ""})
        self.assertEqual(
            report.format(), f"{TYPE_MISMATCH}: SIGNING_SEED expected secret, got {MASK}"
        )

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        example = "API_TOKEN_TTL=  # type: int\nDB_PASSWORD=  # type: url\n"
        report = check_env_contract(
            example, {"API_TOKEN_TTL": raw, "DB_PASSWORD": raw}
        )
        self.assertEqual(len(report.findings), 2)
        text = report.format()
        self.assertNotIn(raw, text)
        self.assertNotIn(raw, repr(report))
        self.assertIn(f"API_TOKEN_TTL expected int, got {MASK}", text)
        self.assertIn(f"DB_PASSWORD expected url, got {MASK}", text)

    def test_extra_key_values_masked_by_name(self) -> None:
        raw = "hunter2"
        report = check_env_contract("API_TOKEN=hunter2\n", {"GITHUB_TOKEN": raw, "REGION": "eu"})
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(MISSING_KEY, "API_TOKEN"), (EXTRA_KEY, "GITHUB_TOKEN"), (EXTRA_KEY, "REGION")],
        )
        text = report.format()
        self.assertIn(f"GITHUB_TOKEN={MASK} is set", text)
        self.assertIn("REGION='eu' is set", text)
        self.assertNotIn(raw, text)
        self.assertNotIn(raw, repr(report))

    def test_valid_config_values_mask_secrets(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        values = dict(report.values)
        self.assertEqual(values["SIGNING_SEED"], MASK)
        self.assertEqual(values["API_TOKEN"], MASK)
        self.assertEqual(values["PORT"], "'8080'")
        self.assertNotIn("hunter", repr(report))


if __name__ == "__main__":
    unittest.main()
