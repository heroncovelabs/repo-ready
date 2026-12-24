import unittest

from repo_ready.env_contract_checker_d24e1_048 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo # app"   # the display name
PORT=8080  # type: int
DEBUG=false # type: bool
API_URL='https://api.example.com' # type: url
SESSION_SECRET=changeme # type: secret
DB_PASSWORD=
LOG_LEVEL=info # optional

"""

VALID = {
    "APP_NAME": "prod",
    "PORT": "443",
    "DEBUG": "True",
    "API_URL": "https://api.example.org/v1",
    "SESSION_SECRET": "hunter2",
    "DB_PASSWORD": "swordfish",
}


class TestParseEnvExample(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "API_URL", "SESSION_SECRET", "DB_PASSWORD", "LOG_LEVEL"],
        )

    def test_quoted_values_keep_hash(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo # app")
        self.assertEqual(self.specs["API_URL"].default, "https://api.example.com")
        self.assertIsNone(self.specs["APP_NAME"].type)

    def test_type_annotations(self) -> None:
        self.assertEqual(self.specs["PORT"], EnvVarSpec("PORT", "8080", "int"))
        self.assertEqual(self.specs["DEBUG"].type, "bool")
        self.assertEqual(self.specs["API_URL"].type, "url")
        self.assertEqual(self.specs["SESSION_SECRET"].type, "secret")
        self.assertTrue(self.specs["SESSION_SECRET"].secret)

    def test_empty_value_and_optional(self) -> None:
        self.assertEqual(self.specs["DB_PASSWORD"].default, "")
        self.assertTrue(self.specs["DB_PASSWORD"].required)
        self.assertFalse(self.specs["LOG_LEVEL"].required)

    def test_unquoted_hash_starts_comment_only_at_start_or_after_space(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=a#b # type: secret\n")
        self.assertEqual(specs["COLOR"].default, "")
        self.assertEqual(specs["TAG"].default, "a#b")
        self.assertEqual(specs["TAG"].type, "secret")

    def test_malformed_line(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nnot an assignment\n")

    def test_unknown_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type"):
            parse_env_example("A=1 # type: float\n")

    def test_duplicate_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_error_hides_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('TOKEN="hunter2\n')
        self.assertNotIn("hunter2", str(ctx.exception))


class TestCheckEnvContract(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID), [])

    def test_valid_bool_and_int_variants(self) -> None:
        for flag in ("1", "0", "yes", "NO", "on", "Off"):
            candidate = dict(VALID, DEBUG=flag, PORT="-1")
            self.assertEqual(check_env_contract(self.specs, candidate), [], flag)

    def test_missing_required_key(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "PORT"}
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [("missing_key", "PORT")])

    def test_missing_optional_key_is_fine(self) -> None:
        self.assertNotIn("LOG_LEVEL", VALID)
        self.assertEqual(check_env_contract(self.specs, VALID), [])

    def test_extra_key(self) -> None:
        candidate = dict(VALID, UNDOCUMENTED="value-xyz")
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [("extra_key", "UNDOCUMENTED")])
        self.assertNotIn("value-xyz", format_diagnostics(diagnostics))

    def test_type_errors(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", API_URL="not a url")
        diagnostics = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [(d.kind, d.key) for d in diagnostics],
            [("type_mismatch", "API_URL"), ("type_mismatch", "DEBUG"), ("type_mismatch", "PORT")],
        )
        self.assertEqual(diagnostics[2].message, "PORT: expected int, got 'eighty'")

    def test_url_requires_scheme_and_host(self) -> None:
        diagnostics = check_env_contract(self.specs, dict(VALID, API_URL="/relative/path"))
        self.assertEqual([d.key for d in diagnostics], ["API_URL"])

    def test_deterministic_sorted_output(self) -> None:
        candidate = dict(VALID, ZED="1", ALPHA="2", PORT="x")
        del candidate["DEBUG"]
        first = check_env_contract(self.specs, candidate)
        second = check_env_contract(self.specs, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(d.kind, d.key) for d in first],
            [
                ("extra_key", "ALPHA"),
                ("extra_key", "ZED"),
                ("missing_key", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )

    def test_non_string_value_rejected_without_leaking(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            check_env_contract(self.specs, dict(VALID, PORT=8080))
        self.assertNotIn("8080", str(ctx.exception))


class TestSecretMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "AUTH"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "KEYBOARD_LAYOUT", "DEBUG", "MONKEY"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("PORT", "abc"), "'abc'")
        self.assertEqual(mask_value("DB_PASSWORD", "hunter2"), MASK)
        self.assertEqual(mask_value("PLAIN", "hunter2", EnvVarSpec("PLAIN", "", "secret")), MASK)

    def test_sensitive_named_value_masked_in_type_error(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        specs = parse_env_example("API_TOKEN=0 # type: int\nRETRIES=3 # type: int\n")
        diagnostics = check_env_contract(specs, {"API_TOKEN": raw, "RETRIES": "many"})
        output = format_diagnostics(diagnostics)
        self.assertNotIn(raw, output)
        self.assertNotIn(raw, repr(diagnostics))
        self.assertIn(f"API_TOKEN: expected int, got {MASK}", output)
        self.assertIn("RETRIES: expected int, got 'many'", output)

    def test_secret_values_never_in_any_diagnostic(self) -> None:
        raw = "hunter2"
        specs = parse_env_example(EXAMPLE)
        candidate = dict(VALID, DB_PASSWORD=raw, SESSION_SECRET=raw, EXTRA_PASSWORD=raw)
        candidate["PORT"] = "not-a-port"
        del candidate["DEBUG"]
        diagnostics = check_env_contract(specs, candidate)
        self.assertEqual(
            {d.kind for d in diagnostics}, {"extra_key", "missing_key", "type_mismatch"}
        )
        self.assertNotIn(raw, format_diagnostics(diagnostics))
        self.assertNotIn(raw, repr(diagnostics))

    def test_secret_example_default_never_reported(self) -> None:
        specs = parse_env_example("SESSION_SECRET=changeme # type: secret\n")
        output = format_diagnostics(check_env_contract(specs, {}))
        self.assertEqual(output, "missing_key: SESSION_SECRET: required key is missing")
        self.assertNotIn("changeme", output)


if __name__ == "__main__":
    unittest.main()
