import unittest

from repo_ready.env_contract_checker_d26o8a_093 import (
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
DEBUG=false # type: bool
DATABASE_URL='postgres://localhost/db#main'  # type: url
SIGNING_SALT=  # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info # optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SIGNING_SALT": "hunter2",
    "DB_PASSWORD": "correct-horse",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        entries = {entry.name: entry for entry in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(entries),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SIGNING_SALT", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(entries["APP_NAME"], EnvEntry("APP_NAME", "demo app", None, True, 2))
        self.assertEqual(entries["PORT"].default, "8080")
        self.assertEqual(entries["PORT"].type, "int")
        self.assertEqual(entries["DEBUG"].type, "bool")
        self.assertEqual(entries["DATABASE_URL"].default, "postgres://localhost/db#main")
        self.assertEqual(entries["DATABASE_URL"].type, "url")
        self.assertEqual(entries["SIGNING_SALT"].default, "")
        self.assertEqual(entries["SIGNING_SALT"].type, "secret")
        self.assertTrue(entries["SIGNING_SALT"].sensitive)
        self.assertTrue(entries["DB_PASSWORD"].sensitive)
        self.assertFalse(entries["LOG_LEVEL"].required)
        self.assertFalse(entries["PORT"].sensitive)

    def test_unquoted_hash_without_space_is_part_of_value(self) -> None:
        color, other = parse_env_example("COLOR=#fff\nX=a#b # type: int")
        self.assertEqual(color.default, "#fff")
        self.assertEqual((other.default, other.type), ("a#b", "int"))

    def test_single_quoted_value_keeps_spaces(self) -> None:
        (entry,) = parse_env_example("GREETING='  hi there '")
        self.assertEqual(entry.default, "  hi there ")

    def test_rejects_unknown_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float")

    def test_rejects_duplicate_keys(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key 'A'"):
            parse_env_example("A=1\nA=2")

    def test_rejects_malformed_lines_without_echoing_value(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example("not an assignment hunter2")
        self.assertNotIn("hunter2", str(caught.exception))
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="open')
        with self.assertRaisesRegex(ValueError, "unexpected text"):
            parse_env_example('A="x" trailing')


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])

    def test_accepts_parsed_entries(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), [])

    def test_missing_required_keys(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in ("PORT", "APP_NAME")}
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [(MISSING, "APP_NAME"), (MISSING, "PORT")])
        self.assertEqual(diagnostics[0].value, "")

    def test_optional_key_may_be_absent(self) -> None:
        self.assertNotIn("LOG_LEVEL", [d.key for d in check_env_contract(EXAMPLE, VALID)])

    def test_extra_undocumented_keys(self) -> None:
        diagnostics = check_env_contract(EXAMPLE, {**VALID, "ZETA": "z", "ALPHA": "a"})
        self.assertEqual([(d.kind, d.key, d.value) for d in diagnostics], [(EXTRA, "ALPHA", "a"), (EXTRA, "ZETA", "z")])
        self.assertIn("not documented", diagnostics[0].message)

    def test_type_mismatches(self) -> None:
        candidate = {**VALID, "PORT": "eighty", "DEBUG": "maybe", "DATABASE_URL": "localhost"}
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.kind, d.key, d.value) for d in diagnostics],
            [
                (TYPE_MISMATCH, "DATABASE_URL", "localhost"),
                (TYPE_MISMATCH, "DEBUG", "maybe"),
                (TYPE_MISMATCH, "PORT", "eighty"),
            ],
        )
        self.assertEqual(diagnostics[2].message, "key 'PORT' expects int, got 'eighty'")

    def test_valid_type_variants(self) -> None:
        contract = "N=0 # type: int\nB=0 # type: bool\nU=x # type: url"
        for n, b, u in (("-3", "TRUE", "https://example.com"), ("+7", "off", "redis://cache:6379/0")):
            self.assertEqual(check_env_contract(contract, {"N": n, "B": b, "U": u}), [])

    def test_diagnostics_are_sorted_deterministically(self) -> None:
        candidate = {"EXTRA_KEY": "x", **{k: v for k, v in VALID.items() if k != "DEBUG"}, "PORT": "x"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual([d.kind for d in first], [MISSING, EXTRA, TYPE_MISMATCH])


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_name_detection(self) -> None:
        for name in ("DB_PASSWORD", "github_token", "STRIPE_API_KEY", "AWS_SECRET_ACCESS_KEY", "AUTH_HEADER"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DEBUG", "DATABASE_URL"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_annotated_mismatch_is_masked(self) -> None:
        raw = "   "
        (diagnostic,) = check_env_contract("SIGNING_SALT=x # type: secret", {"SIGNING_SALT": raw})
        self.assertEqual((diagnostic.kind, diagnostic.value), (TYPE_MISMATCH, MASK))
        self.assertEqual(diagnostic.message, f"key 'SIGNING_SALT' expects secret, got {MASK!r}")

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "s3cr3t-" + "value" * 3
        (diagnostic,) = check_env_contract("TOKEN_TTL=60 # type: int", {"TOKEN_TTL": raw})
        self.assertEqual(diagnostic.value, MASK)
        self.assertNotIn(raw, diagnostic.message)
        self.assertIn(MASK, diagnostic.message)

    def test_extra_sensitive_keys_are_masked(self) -> None:
        raw = "ghp_" + "Ab1" * 8
        (diagnostic,) = check_env_contract(EXAMPLE, {**VALID, "GITHUB_TOKEN": raw})
        self.assertEqual((diagnostic.kind, diagnostic.value), (EXTRA, MASK))
        self.assertNotIn(raw, repr(diagnostic))

    def test_raw_secrets_never_appear_in_any_output(self) -> None:
        secrets = {"DB_PASSWORD": "hunter2", "SIGNING_SALT": "pepper-" + "x" * 6, "API_KEY": "k-" + "9" * 10}
        contract = EXAMPLE + "PASSWORD_MIN_LENGTH=12 # type: int\n"
        candidate = {**VALID, **secrets, "PORT": "nope", "PASSWORD_MIN_LENGTH": "hunter2-len"}
        diagnostics = check_env_contract(contract, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [(EXTRA, "API_KEY"), (TYPE_MISMATCH, "PASSWORD_MIN_LENGTH"), (TYPE_MISMATCH, "PORT")],
        )
        rendered = format_diagnostics(diagnostics) + repr(diagnostics)
        for raw in (*secrets.values(), "hunter2-len"):
            self.assertNotIn(raw, rendered)
        self.assertIn("nope", rendered)

    def test_format_diagnostics(self) -> None:
        diagnostics = check_env_contract("A=1 # type: int", {"A": "x"})
        self.assertEqual(format_diagnostics(diagnostics), "type_mismatch: key 'A' expects int, got 'x'")
        self.assertEqual(format_diagnostics([]), "")


if __name__ == "__main__":
    unittest.main()
