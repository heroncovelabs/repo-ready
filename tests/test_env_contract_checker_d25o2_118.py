import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d25o2_118 import (
    MASK,
    EnvDiagnostic,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    load_env_example,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"  # display name

PORT=8080  # type: int
DEBUG=false # type: bool, optional
SITE_URL='https://example.com/#home'  # type: url
SIGNING_SALT=changeme  # type: secret
DB_PASSWORD=  # sensitive by name
NOTE=a#b  # hash without leading space stays in the value
"""

SECRET = "hunter2"


def valid_env() -> dict:
    return {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "true",
        "SITE_URL": "https://example.org",
        "SIGNING_SALT": SECRET,
        "DB_PASSWORD": SECRET,
        "NOTE": "x",
    }


class TestParse(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SIGNING_SALT", "DB_PASSWORD", "NOTE"],
        )

    def test_quoted_values_and_inline_comments(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo app")
        self.assertEqual(self.specs["SITE_URL"].default, "https://example.com/#home")
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(self.specs["DB_PASSWORD"].default, "")
        self.assertEqual(self.specs["NOTE"].default, "a#b")

    def test_double_quoted_escapes(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\"\\n"  # type: str\n')
        self.assertEqual(specs["GREETING"].default, 'say "hi"\n')

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": "str",
                "PORT": "int",
                "DEBUG": "bool",
                "SITE_URL": "url",
                "SIGNING_SALT": "secret",
                "DB_PASSWORD": "str",
                "NOTE": "str",
            },
        )

    def test_optional_flag(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].line, 2)
        self.assertEqual(self.specs["PORT"].line, 4)

    def test_spec_repr_hides_default(self) -> None:
        self.assertNotIn("changeme", repr(self.specs["SIGNING_SALT"]))

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5  # type: float\n")

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_malformed_lines_rejected(self) -> None:
        for text in ("JUST_A_WORD\n", "1BAD=x\n", "A='open\n", 'A="x" trailing\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_load_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), self.specs)


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        diagnostics = check_env_contract(self.specs, valid_env())
        self.assertEqual(diagnostics, [])
        self.assertEqual(format_diagnostics(diagnostics), "")

    def test_optional_key_may_be_absent(self) -> None:
        env = valid_env()
        del env["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, env), [])

    def test_missing_required_keys(self) -> None:
        env = valid_env()
        del env["PORT"]
        del env["APP_NAME"]
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.key, d.kind) for d in diagnostics],
            [("APP_NAME", "missing"), ("PORT", "missing")],
        )

    def test_extra_keys(self) -> None:
        env = valid_env()
        env["UNDOCUMENTED"] = "1"
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            diagnostics,
            [EnvDiagnostic("UNDOCUMENTED", "extra", "key is not documented in .env.example")],
        )
        self.assertEqual(check_env_contract(self.specs, env, allow_extra=True), [])

    def test_type_mismatches(self) -> None:
        env = valid_env()
        env.update(PORT="eighty", DEBUG="maybe", SITE_URL="not a url")
        diagnostics = check_env_contract(self.specs, env)
        self.assertEqual(
            [(d.key, d.kind, d.value) for d in diagnostics],
            [
                ("DEBUG", "type_mismatch", "maybe"),
                ("PORT", "type_mismatch", "eighty"),
                ("SITE_URL", "type_mismatch", "not a url"),
            ],
        )
        self.assertIn("expected int, got 'eighty'", diagnostics[1].message)

    def test_accepted_type_values(self) -> None:
        for port in ("0", "-1", "+42", " 7 "):
            for flag in ("TRUE", "no", "On", "0"):
                env = valid_env()
                env.update(PORT=port, DEBUG=flag)
                with self.subTest(port=port, flag=flag):
                    self.assertEqual(check_env_contract(self.specs, env), [])

    def test_non_string_value_rejected(self) -> None:
        env = valid_env()
        env["PORT"] = 8080
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, env)

    def test_deterministic_ordering(self) -> None:
        env = {"ZETA": "1", "PORT": "x", "ALPHA": "2"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual([d.key for d in first], sorted(d.key for d in first))


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "github_token", "AWS_SECRET_ACCESS_KEY"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "PASSAGE_COUNT"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_named_mismatch_is_masked(self) -> None:
        specs = parse_env_example("API_TOKEN_TTL=60  # type: int\nPORT=1  # type: int\n")
        diagnostics = check_env_contract(specs, {"API_TOKEN_TTL": SECRET, "PORT": "1"})
        self.assertEqual(len(diagnostics), 1)
        self.assertEqual(diagnostics[0].value, MASK)
        self.assertNotIn(SECRET, format_diagnostics(diagnostics))
        self.assertNotIn(SECRET, repr(diagnostics))

    def test_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("SIGNING_SALT=  # type: secret\nREGION=eu\n")
        self.assertTrue(specs["SIGNING_SALT"].sensitive)
        self.assertFalse(specs["REGION"].sensitive)
        self.assertEqual(mask_value("SIGNING_SALT", SECRET, specs["SIGNING_SALT"]), MASK)
        self.assertEqual(mask_value("REGION", "eu", specs["REGION"]), "eu")
        self.assertEqual(mask_value("DB_PASSWORD", SECRET), MASK)

    def test_no_raw_secret_in_any_diagnostic(self) -> None:
        specs = parse_env_example(EXAMPLE)
        env = {
            "DB_PASSWORD": SECRET,
            "SIGNING_SALT": SECRET,
            "PORT": "x",
            "STRIPE_KEY": SECRET,
            "SESSION_SECRET": SECRET,
        }
        diagnostics = check_env_contract(specs, env)
        text = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertNotIn(SECRET, text)
        self.assertIn("extra: STRIPE_KEY", text)
        self.assertIn("missing: APP_NAME", text)


if __name__ == "__main__":
    unittest.main()
