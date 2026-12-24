import unittest

from repo_ready.env_contract_checker_m23_a00 import (
    MASK,
    EnvSpec,
    check_env_contract,
    check_env_file,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
    value_matches_type,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app # not a comment"
PORT=8080 # type: int
DEBUG=false  # type: bool
SITE_URL='https://example.com' # type: url
SIGNING_SALT=changeme # type: secret
LOG_LEVEL=info # optional

# Credentials
DB_PASSWORD= # type: str
"""


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SIGNING_SALT", "LOG_LEVEL", "DB_PASSWORD"],
        )

    def test_quoted_values_keep_hash(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo app # not a comment")
        self.assertEqual(self.specs["SITE_URL"].default, "https://example.com")

    def test_inline_comment_stripped_from_unquoted_value(self) -> None:
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(self.specs["DB_PASSWORD"].default, "")

    def test_type_annotations(self) -> None:
        types = {key: spec.type for key, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "SITE_URL": "url",
                "SIGNING_SALT": "secret",
                "LOG_LEVEL": "str",
                "DB_PASSWORD": "str",
            },
        )

    def test_optional_marker(self) -> None:
        self.assertFalse(self.specs["LOG_LEVEL"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_default_hidden_from_repr(self) -> None:
        self.assertNotIn("changeme", repr(self.specs["SIGNING_SALT"]))

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type"):
            parse_env_example("X=1 # type: float\n")

    def test_malformed_line_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nnot a pair\n")

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            parse_env_example('A="open\n')


class TestValueTypes(unittest.TestCase):
    def test_int(self) -> None:
        self.assertTrue(value_matches_type("-42", "int"))
        self.assertFalse(value_matches_type("4.2", "int"))

    def test_bool(self) -> None:
        for value in ("true", "FALSE", "1", "0", "yes", "off"):
            self.assertTrue(value_matches_type(value, "bool"), value)
        self.assertFalse(value_matches_type("maybe", "bool"))

    def test_url(self) -> None:
        self.assertTrue(value_matches_type("postgres://db:5432/app", "url"))
        self.assertFalse(value_matches_type("example.com", "url"))
        self.assertFalse(value_matches_type("http://", "url"))

    def test_secret_requires_value(self) -> None:
        self.assertTrue(value_matches_type("hunter2", "secret"))
        self.assertFalse(value_matches_type("", "secret"))


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.valid = {
            "APP_NAME": "demo",
            "PORT": "8080",
            "DEBUG": "true",
            "SITE_URL": "https://example.com",
            "SIGNING_SALT": "hunter2",
            "DB_PASSWORD": "hunter2",
        }

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_file(EXAMPLE, self.valid), [])

    def test_missing_required_key(self) -> None:
        del self.valid["PORT"]
        diagnostics = check_env_file(EXAMPLE, self.valid)
        self.assertEqual([(d.code, d.key) for d in diagnostics], [("missing", "PORT")])

    def test_missing_optional_key_is_fine(self) -> None:
        self.assertNotIn("LOG_LEVEL", [d.key for d in check_env_file(EXAMPLE, self.valid)])

    def test_extra_key(self) -> None:
        self.valid["UNDOCUMENTED"] = "value"
        diagnostics = check_env_file(EXAMPLE, self.valid)
        self.assertEqual(len(diagnostics), 1)
        self.assertEqual(diagnostics[0].code, "extra")
        self.assertEqual(diagnostics[0].key, "UNDOCUMENTED")
        self.assertIn("'value'", diagnostics[0].message)

    def test_type_mismatches(self) -> None:
        self.valid.update(PORT="eighty", DEBUG="maybe", SITE_URL="nope")
        diagnostics = check_env_file(EXAMPLE, self.valid)
        self.assertEqual(
            [(d.code, d.key) for d in diagnostics],
            [("type_mismatch", "DEBUG"), ("type_mismatch", "PORT"), ("type_mismatch", "SITE_URL")],
        )
        self.assertIn("expected int, got 'eighty'", diagnostics[1].message)

    def test_diagnostics_sorted_deterministically(self) -> None:
        candidate = {"ZZZ": "1", "AAA": "2", "PORT": "x"}
        first = check_env_file(EXAMPLE, candidate)
        second = check_env_file(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        keys = [(d.key, d.code) for d in first]
        self.assertEqual(keys, sorted(keys))

    def test_accepts_prebuilt_specs(self) -> None:
        specs = {"PORT": EnvSpec(key="PORT", type="int")}
        self.assertEqual(check_env_contract(specs, {"PORT": "1"}), [])


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "GITHUB_TOKEN", "STRIPE_API_KEY", "AWS_SECRET_ACCESS_KEY"):
            self.assertTrue(is_sensitive_name(name), name)
        self.assertFalse(is_sensitive_name("PORT"))

    def test_secret_annotated_value_masked_on_type_error(self) -> None:
        specs = parse_env_example("SIGNING_SALT=x # type: secret\n")
        diagnostics = check_env_contract(specs, {"SIGNING_SALT": ""})
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertIn(MASK, diagnostics[0].message)

    def test_sensitive_named_value_masked_on_type_error(self) -> None:
        raw = "hunter2-not-an-int"
        specs = parse_env_example("AUTH_TOKEN_TTL=1 # type: int\n")
        diagnostics = check_env_contract(specs, {"AUTH_TOKEN_TTL": raw})
        output = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertNotIn(raw, output)
        self.assertIn(MASK, output)

    def test_extra_sensitive_value_masked(self) -> None:
        raw = "ghp_" + "Ab1" * 12
        diagnostics = check_env_file("PORT=1 # type: int\n", {"PORT": "1", "GITHUB_TOKEN": raw})
        output = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertEqual(diagnostics[0].code, "extra")
        self.assertNotIn(raw, output)
        self.assertIn(MASK, output)

    def test_no_raw_secret_anywhere_in_report(self) -> None:
        raw = "hunter2"
        candidate = {
            "PORT": raw,
            "SIGNING_SALT": raw,
            "DB_PASSWORD": raw,
            "SESSION_SECRET": raw,
        }
        example = "PORT=1 # type: int\nSIGNING_SALT=x # type: secret\nDB_PASSWORD=x # type: int\n"
        diagnostics = check_env_file(example, candidate)
        report = format_diagnostics(diagnostics)
        self.assertIn("[type_mismatch] PORT: expected int, got 'hunter2'", report)
        self.assertIn(f"[type_mismatch] DB_PASSWORD: expected int, got {MASK}", report)
        self.assertIn(f"[extra] SESSION_SECRET: undocumented key (value {MASK})", report)
        sensitive_lines = [line for line in report.splitlines() if "PORT" not in line]
        self.assertTrue(sensitive_lines)
        for line in sensitive_lines:
            self.assertNotIn(raw, line)

    def test_format_diagnostics_empty(self) -> None:
        self.assertEqual(format_diagnostics([]), "")


if __name__ == "__main__":
    unittest.main()
