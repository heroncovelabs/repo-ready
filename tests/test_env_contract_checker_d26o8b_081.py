import unittest

from repo_ready.env_contract_checker_d26o8b_081 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # the display name
PORT=8080  # type: int
DEBUG=false # type: bool, optional
SERVICE_URL='https://example.com/api'  # type: url
SIGNING_SECRET=  # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info#not-a-comment
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8000",
    "SERVICE_URL": "https://api.example.com",
    "SIGNING_SECRET": "hunter2",
    "DB_PASSWORD": "hunter2",
    "LOG_LEVEL": "debug",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SERVICE_URL", "SIGNING_SECRET", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "str", True, 2, "demo app"))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].example, "8080")
        self.assertEqual((specs["DEBUG"].type, specs["DEBUG"].required), ("bool", False))
        self.assertEqual(specs["SERVICE_URL"].example, "https://example.com/api")
        self.assertEqual(specs["SERVICE_URL"].type, "url")
        self.assertEqual((specs["SIGNING_SECRET"].type, specs["SIGNING_SECRET"].example), ("secret", ""))
        self.assertEqual(specs["LOG_LEVEL"].example, "info#not-a-comment")

    def test_quoted_value_keeps_hash_and_escapes(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\" # here"  # type: str\nRAW=\'a # b\'\n')
        self.assertEqual(specs["GREETING"].example, 'say "hi" # here')
        self.assertEqual(specs["RAW"].example, "a # b")

    def test_spec_repr_hides_example_value(self) -> None:
        spec = parse_env_example("API_TOKEN=hunter2  # type: secret")["API_TOKEN"]
        self.assertNotIn("hunter2", repr(spec))
        self.assertTrue(spec.sensitive)

    def test_malformed_lines_raise_without_value(self) -> None:
        cases = {
            "NOT A LINE": "line 1: expected KEY=VALUE",
            "1BAD=x": "line 1: expected KEY=VALUE",
            'A="hunter2': "line 1: unterminated quoted value",
            'A="x" trailing': "line 1: unexpected text after quoted value",
            "A=1  # type: float": "line 1: unknown type annotation 'float'",
            "A=1\nA=2": "line 2: duplicate key 'A'",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertEqual(str(caught.exception), message)
                self.assertNotIn("hunter2", str(caught.exception))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])
        self.assertEqual(check_env_contract(EXAMPLE, {**VALID, "DEBUG": "Yes"}), [])

    def test_accepts_parsed_specs(self) -> None:
        self.assertEqual(check_env_contract(parse_env_example(EXAMPLE), VALID), [])

    def test_missing_required_keys(self) -> None:
        candidate = {key: value for key, value in VALID.items() if key not in ("PORT", "APP_NAME")}
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(d.kind, d.key, d.value) for d in diagnostics], [
            (MISSING, "APP_NAME", None),
            (MISSING, "PORT", None),
        ])
        self.assertEqual(diagnostics[1].message, "PORT is required by .env.example line 3 but not set")

    def test_optional_key_may_be_missing(self) -> None:
        self.assertNotIn("DEBUG", VALID)
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])

    def test_extra_undocumented_keys(self) -> None:
        diagnostics = check_env_contract(EXAMPLE, {**VALID, "ZONE": "eu", "EXTRA_FLAG": "on"})
        self.assertEqual([(d.kind, d.key, d.value) for d in diagnostics], [
            (EXTRA, "EXTRA_FLAG", "on"),
            (EXTRA, "ZONE", "eu"),
        ])
        self.assertEqual(diagnostics[1].message, "ZONE is set but not documented in .env.example")

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "eighty",
            "DEBUG": "maybe",
            "SERVICE_URL": "example.com",
            "SIGNING_SECRET": "",
        }
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(d.kind, d.key) for d in diagnostics], [
            (TYPE_MISMATCH, "DEBUG"),
            (TYPE_MISMATCH, "PORT"),
            (TYPE_MISMATCH, "SERVICE_URL"),
            (TYPE_MISMATCH, "SIGNING_SECRET"),
        ])
        self.assertEqual(diagnostics[1].message, "PORT (int): expected an integer, got 'eighty'")
        self.assertEqual(diagnostics[1].value, "eighty")

    def test_valid_typed_values(self) -> None:
        for port in ("0", "+1", "-5", " 42 "):
            with self.subTest(port=port):
                self.assertEqual(check_env_contract(EXAMPLE, {**VALID, "PORT": port}), [])

    def test_diagnostics_sorted_by_kind_then_key(self) -> None:
        candidate = {"ZZZ": "1", **{k: v for k, v in VALID.items() if k != "APP_NAME"}, "PORT": "x"}
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([d.kind for d in diagnostics], [MISSING, EXTRA, TYPE_MISMATCH])
        reversed_candidate = dict(reversed(list(candidate.items())))
        self.assertEqual(check_env_contract(EXAMPLE, reversed_candidate), diagnostics)

    def test_rejects_non_string_values(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {**VALID, "PORT": 8080})


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "OPENAIAPIKEY", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY_COUNT", "BYPASS_CACHE", "LOG_LEVEL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "hunter2"
        diagnostics = check_env_contract("SESSION_PASSWORD=  # type: int", {"SESSION_PASSWORD": raw})
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertEqual(diagnostics[0].message, f"SESSION_PASSWORD (int): expected an integer, got '{MASK}'")
        self.assertNotIn(raw, format_diagnostics(diagnostics))
        self.assertNotIn(raw, repr(diagnostics))

    def test_secret_annotated_value_is_masked_with_plain_name(self) -> None:
        diagnostics = check_env_contract("WEBHOOK=  # type: secret\n", {"WEBHOOK": ""})
        self.assertEqual([(d.kind, d.key, d.value) for d in diagnostics], [(TYPE_MISMATCH, "WEBHOOK", MASK)])
        self.assertIn(MASK, diagnostics[0].message)

    def test_plain_value_is_not_masked(self) -> None:
        diagnostics = check_env_contract("HOOK_URL=  # type: url\n", {"HOOK_URL": "not a url"})
        self.assertEqual(diagnostics[0].value, "not a url")

    def test_extra_sensitive_values_are_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        candidate = {**VALID, "STRIPE_API_KEY": raw, "ADMIN_PASSWORD": raw, "SERVICE_URL": "nope"}
        candidate["DB_PASSWORD"] = raw
        candidate["SIGNING_SECRET"] = ""
        diagnostics = check_env_contract(EXAMPLE, candidate)
        output = format_diagnostics(diagnostics)
        self.assertNotIn(raw, output)
        self.assertNotIn(raw, repr(diagnostics))
        masked = {d.key: d.value for d in diagnostics}
        self.assertEqual(masked["STRIPE_API_KEY"], MASK)
        self.assertEqual(masked["ADMIN_PASSWORD"], MASK)
        self.assertEqual(masked["SIGNING_SECRET"], MASK)
        self.assertEqual(masked["SERVICE_URL"], "nope")

    def test_format_diagnostics(self) -> None:
        diagnostics = check_env_contract("PORT=1  # type: int", {"PORT": "x"})
        self.assertEqual(format_diagnostics(diagnostics), "type_mismatch: PORT (int): expected an integer, got 'x'")
        self.assertEqual(format_diagnostics([]), "")


if __name__ == "__main__":
    unittest.main()
