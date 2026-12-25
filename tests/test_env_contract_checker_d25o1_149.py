import unittest

from repo_ready.env_contract_checker_d25o1_149 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvDiagnostic,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME=demo
PORT=8080  # type: int
DEBUG=false  # type: bool optional
HOMEPAGE="https://example.com/#top"  # type: url
API_TOKEN='change-me'  # type: secret

GREETING="say \\"hi\\" # not a comment"
DB_PASSWORD=
"""

SECRET_VALUE = "hunter2"


class ParseEnvExampleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments_and_blanks(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["APP_NAME", "PORT", "DEBUG", "HOMEPAGE", "API_TOKEN", "GREETING", "DB_PASSWORD"],
        )

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(
            types,
            {
                "APP_NAME": None,
                "PORT": "int",
                "DEBUG": "bool",
                "HOMEPAGE": "url",
                "API_TOKEN": "secret",
                "GREETING": None,
                "DB_PASSWORD": None,
            },
        )

    def test_quoted_and_bare_values(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].default, "demo")
        self.assertEqual(self.specs["PORT"].default, "8080")
        self.assertEqual(self.specs["HOMEPAGE"].default, "https://example.com/#top")
        self.assertEqual(self.specs["API_TOKEN"].default, "change-me")
        self.assertEqual(self.specs["GREETING"].default, 'say "hi" # not a comment')
        self.assertEqual(self.specs["DB_PASSWORD"].default, "")

    def test_optional_marker_and_line_numbers(self) -> None:
        self.assertFalse(self.specs["DEBUG"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["PORT"].line, 3)

    def test_inline_comment_needs_leading_whitespace_or_empty_value(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=a#b # trailing\n")
        self.assertEqual(specs["COLOR"].default, "")
        self.assertEqual(specs["TAG"].default, "a#b")

    def test_single_quotes_are_literal(self) -> None:
        specs = parse_env_example("PATTERN='a\\nb'\n")
        self.assertEqual(specs["PATTERN"].default, "a\\nb")

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type 'float'"):
            parse_env_example("RATIO=1.5  # type: float\n")

    def test_malformed_lines_rejected_without_leaking_values(self) -> None:
        cases = {
            "not an assignment\n": "expected KEY=VALUE",
            "A=1\nA=2\n": "duplicate key A",
            f'TOKEN="{SECRET_VALUE}\n': "unterminated quote",
            f'TOKEN="{SECRET_VALUE}" trailing\n': "text after quoted value",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message) as caught:
                    parse_env_example(text)
                self.assertNotIn(SECRET_VALUE, str(caught.exception))

    def test_spec_repr_masks_secret_defaults(self) -> None:
        spec = EnvVarSpec("API_TOKEN", SECRET_VALUE, "secret")
        self.assertNotIn(SECRET_VALUE, repr(spec))
        self.assertIn(MASK, repr(spec))


class CheckEnvContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)
        self.valid = {
            "APP_NAME": "prod",
            "PORT": "443",
            "DEBUG": "TRUE",
            "HOMEPAGE": "https://example.org",
            "API_TOKEN": SECRET_VALUE,
            "GREETING": "hello",
            "DB_PASSWORD": SECRET_VALUE,
        }

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.specs, self.valid), [])

    def test_optional_key_may_be_absent(self) -> None:
        del self.valid["DEBUG"]
        self.assertEqual(check_env_contract(self.specs, self.valid), [])

    def test_missing_required_keys(self) -> None:
        del self.valid["PORT"]
        del self.valid["API_TOKEN"]
        diagnostics = check_env_contract(self.specs, self.valid)
        self.assertEqual(
            [(d.key, d.kind) for d in diagnostics],
            [("API_TOKEN", MISSING), ("PORT", MISSING)],
        )
        self.assertTrue(all(d.value is None for d in diagnostics))

    def test_extra_undocumented_keys(self) -> None:
        self.valid["LOG_LEVEL"] = "debug"
        diagnostics = check_env_contract(self.specs, self.valid)
        self.assertEqual(
            diagnostics,
            [EnvDiagnostic("LOG_LEVEL", EXTRA, "undocumented key (value 'debug')", "'debug'")],
        )

    def test_type_mismatches(self) -> None:
        self.valid.update(PORT="eighty", DEBUG="maybe", HOMEPAGE="example.org")
        diagnostics = check_env_contract(self.specs, self.valid)
        self.assertEqual(
            [(d.key, d.kind, d.message) for d in diagnostics],
            [
                ("DEBUG", TYPE_MISMATCH, "expected bool, got 'maybe'"),
                ("HOMEPAGE", TYPE_MISMATCH, "expected url, got 'example.org'"),
                ("PORT", TYPE_MISMATCH, "expected int, got 'eighty'"),
            ],
        )

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for value in ("-3", "+7", "42"):
            self.assertEqual(check_env_contract(specs, {"N": value, "B": "on", "U": "redis://h:6379"}), [])
        for value in ("yes", "No", "off", "0"):
            self.assertEqual(check_env_contract(specs, {"N": "1", "B": value, "U": "http://h"}), [])
        self.assertEqual(len(check_env_contract(specs, {"N": "", "B": "", "U": ""})), 3)

    def test_diagnostics_are_deterministic_and_sorted(self) -> None:
        candidate = {"ZED": "1", "PORT": "x", "AAA": "2"}
        first = check_env_contract(self.specs, candidate)
        second = check_env_contract(self.specs, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual([d.key for d in first], sorted(d.key for d in first))


class MaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in (
            "API_TOKEN",
            "DB_PASSWORD",
            "client_secret",
            "AWS_ACCESS_KEY_ID",
            "STRIPE_API_KEY",
            "APIKEY",
            "SSH_PRIVATE_KEY",
            "AUTH",
            "SIGNING_KEY",
            "GCP_CREDENTIALS",
        ):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "AUTHOR", "HOMEPAGE"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive(name))

    def test_secret_annotation_masks_any_name(self) -> None:
        self.assertTrue(is_sensitive("PLAIN", "secret"))
        self.assertEqual(mask_value("PLAIN", SECRET_VALUE, "secret"), MASK)

    def test_url_passwords_are_masked(self) -> None:
        shown = mask_value("DATABASE_URL", f"postgres://app:{SECRET_VALUE}@db:5432/app")
        self.assertNotIn(SECRET_VALUE, shown)
        self.assertEqual(shown, f"'postgres://app:{MASK}@db:5432/app'")

    def test_secret_values_never_appear_in_diagnostics(self) -> None:
        specs = parse_env_example(
            "SESSION=x  # type: secret\n"
            "DB_PASSWORD=x  # type: url\n"
        )
        candidate = {
            "SESSION": SECRET_VALUE,
            "DB_PASSWORD": SECRET_VALUE,
            "CALLBACK_URL": f"https://bot:{SECRET_VALUE}@hooks.example",
            "GITHUB_TOKEN": SECRET_VALUE,
            "EXTRA_PASSWORD": SECRET_VALUE,
        }
        diagnostics = check_env_contract(specs, candidate)
        self.assertEqual(
            [(d.key, d.kind) for d in diagnostics],
            [
                ("CALLBACK_URL", EXTRA),
                ("DB_PASSWORD", TYPE_MISMATCH),
                ("EXTRA_PASSWORD", EXTRA),
                ("GITHUB_TOKEN", EXTRA),
            ],
        )
        rendered = format_diagnostics(diagnostics) + repr(diagnostics)
        self.assertNotIn(SECRET_VALUE, rendered)
        self.assertEqual(diagnostics[0].value, f"'https://bot:{MASK}@hooks.example'")
        for diagnostic in diagnostics[1:]:
            self.assertEqual(diagnostic.value, MASK)

    def test_sensitive_name_type_mismatch_is_masked(self) -> None:
        specs = {"PIN_TOKEN": EnvVarSpec("PIN_TOKEN", "0", "int")}
        diagnostics = check_env_contract(specs, {"PIN_TOKEN": SECRET_VALUE})
        self.assertEqual(
            diagnostics,
            [EnvDiagnostic("PIN_TOKEN", TYPE_MISMATCH, f"expected int, got {MASK}", MASK)],
        )

    def test_format_diagnostics(self) -> None:
        diagnostics = [
            EnvDiagnostic("API_TOKEN", MISSING, "required key is not set"),
            EnvDiagnostic("X", EXTRA, f"undocumented key (value {MASK})", MASK),
        ]
        self.assertEqual(
            format_diagnostics(diagnostics),
            "missing: API_TOKEN: required key is not set\n"
            f"extra: X: undocumented key (value {MASK})",
        )


if __name__ == "__main__":
    unittest.main()
