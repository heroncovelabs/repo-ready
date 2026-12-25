import unittest

from repo_ready.env_contract_checker_d25o3_081 import (
    MASK,
    Diagnostic,
    EnvSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    mask_value,
    matches_type,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # display name
PORT=8080                    # type: int
DEBUG=false                  # type: bool, optional
SITE_URL=https://example.com # type: url
SESSION_SIGNER='changeme'    # type: secret
DB_PASSWORD=                 # required credential
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "SITE_URL": "https://app.example.org/path",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "hunter3",
}


def kinds(diagnostics):
    return [(d.kind, d.key) for d in diagnostics]


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_comments_quotes_and_types(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            specs,
            [
                EnvSpec("APP_NAME", "demo app", "str", True, 2),
                EnvSpec("PORT", "8080", "int", True, 3),
                EnvSpec("DEBUG", "false", "bool", False, 4),
                EnvSpec("SITE_URL", "https://example.com", "url", True, 5),
                EnvSpec("SESSION_SIGNER", "changeme", "secret", True, 6),
                EnvSpec("DB_PASSWORD", "", "str", True, 7),
            ],
        )

    def test_hash_inside_quotes_or_word_is_part_of_value(self) -> None:
        specs = parse_env_example(
            'COLOR="#fff" # type: str\nTAG=a#b\nESC="say \\"hi\\"\\n"\nRAW=\'a\\n\'\n'
        )
        self.assertEqual(
            [(s.name, s.default) for s in specs],
            [("COLOR", "#fff"), ("TAG", "a#b"), ("ESC", 'say "hi"\n'), ("RAW", "a\\n")],
        )

    def test_blank_lines_and_full_comments_are_skipped(self) -> None:
        self.assertEqual(parse_env_example("\n  # PORT=1\n\n"), [])

    def test_invalid_lines_raise(self) -> None:
        for text in (
            "NOT AN ASSIGNMENT",
            "1BAD=x",
            'OPEN="unterminated',
            'Q="a" trailing',
            "A=1\nA=2",
            "A=1 # type: float",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)


class MatchesTypeTests(unittest.TestCase):
    def test_type_rules(self) -> None:
        cases = [
            ("42", "int", True),
            ("-7", "int", True),
            ("4.2", "int", False),
            ("On", "bool", True),
            ("maybe", "bool", False),
            ("postgres://db:5432/app", "url", True),
            ("example.com", "url", False),
            ("x", "secret", True),
            ("", "secret", False),
            ("", "str", True),
        ]
        for value, var_type, expected in cases:
            with self.subTest(value=value, var_type=var_type):
                self.assertIs(matches_type(value, var_type), expected)


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(EXAMPLE, VALID), [])

    def test_optional_key_may_be_missing(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "DEBUG"}
        self.assertEqual(check_env_contract(EXAMPLE, candidate), [])

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "SITE_URL")}
        self.assertEqual(
            kinds(check_env_contract(EXAMPLE, candidate)),
            [("missing", "PORT"), ("missing", "SITE_URL")],
        )

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, EXTRA_FLAG="1", ZONE="eu")
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            kinds(diagnostics), [("undocumented", "EXTRA_FLAG"), ("undocumented", "ZONE")]
        )
        self.assertIn("'eu'", diagnostics[1].message)

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", SITE_URL="not a url")
        diagnostics = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            kinds(diagnostics),
            [
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SITE_URL"),
            ],
        )
        self.assertIn("PORT expected int, got 'eighty'", diagnostics[1].message)

    def test_accepts_parsed_specs(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(check_env_contract(specs, VALID), [])

    def test_output_is_deterministic(self) -> None:
        candidate = {"ZETA": "1", "PORT": "x", "ALPHA": "2"}
        reordered = dict(reversed(list(candidate.items())))
        first = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(first, check_env_contract(EXAMPLE, reordered))
        self.assertEqual([d.key for d in first], sorted(d.key for d in first))


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "github_token", "CLIENT_SECRET", "AUTH"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY_COUNT", "KEYBOARD_LAYOUT", "SITE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_spec_sensitivity(self) -> None:
        self.assertTrue(EnvSpec("SIGNER", "", "secret").sensitive)
        self.assertTrue(EnvSpec("DB_PASSWORD", "").sensitive)
        self.assertFalse(EnvSpec("PORT", "", "int").sensitive)

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("hunter2", True), MASK)
        self.assertEqual(mask_value("a-much-longer-hunter2", True), MASK)
        self.assertEqual(mask_value("8080", False), "'8080'")

    def test_sensitive_named_values_never_appear(self) -> None:
        raw_secret = "hunter2" + "-raw"
        raw_token = "tok" + "_value_123"
        contract = "API_TOKEN=x # type: int\nSESSION_SIGNER=x # type: secret\n"
        candidate = {
            "API_TOKEN": raw_token,
            "SESSION_SIGNER": "",
            "STRAY_PASSWORD": raw_secret,
        }
        diagnostics = check_env_contract(contract, candidate)
        self.assertEqual(
            kinds(diagnostics),
            [
                ("type_mismatch", "API_TOKEN"),
                ("type_mismatch", "SESSION_SIGNER"),
                ("undocumented", "STRAY_PASSWORD"),
            ],
        )
        report = format_diagnostics(diagnostics)
        self.assertNotIn(raw_secret, report)
        self.assertNotIn(raw_token, report)
        for diagnostic in diagnostics:
            self.assertIn(MASK, diagnostic.message)
            self.assertNotIn(raw_secret, repr(diagnostic))
            self.assertNotIn(raw_token, repr(diagnostic))

    def test_secret_type_masked_even_with_plain_name(self) -> None:
        specs = [EnvSpec("SIGNER", "", "secret")]
        diagnostics = check_env_contract(specs, {"SIGNER": ""})
        self.assertEqual(kinds(diagnostics), [("type_mismatch", "SIGNER")])
        self.assertEqual(diagnostics[0].message, f"SIGNER expected secret, got {MASK}")

    def test_contract_defaults_never_appear(self) -> None:
        contract = "SIGNER='hunter2-default' # type: secret\n"
        report = format_diagnostics(check_env_contract(contract, {}))
        self.assertEqual(report, "missing: SIGNER is required but not set")


class FormatTests(unittest.TestCase):
    def test_format_diagnostics(self) -> None:
        self.assertEqual(format_diagnostics([]), "")
        rendered = format_diagnostics(
            [Diagnostic("missing", "A", "A is required but not set")]
        )
        self.assertEqual(rendered, "missing: A is required but not set")


if __name__ == "__main__":
    unittest.main()
