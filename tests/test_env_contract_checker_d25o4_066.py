import unittest

from repo_ready.env_contract_checker_d25o4_066 import (
    MASK,
    EnvFinding,
    check_env,
    check_env_contract,
    format_findings,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo # app"   # the display name
PORT=8080  # type: int
DEBUG=false # type: bool, optional
SITE_URL='https://example.com' # type: url
SESSION_SIGNER=  # type: secret
DB_PASSWORD=
GREETING="say \\"hi\\""
EMPTY=
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "TRUE",
    "SITE_URL": "http://localhost:8000/path",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "correct-horse",
    "GREETING": "hello",
    "EMPTY": "",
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
                "SITE_URL",
                "SESSION_SIGNER",
                "DB_PASSWORD",
                "GREETING",
                "EMPTY",
            ],
        )
        self.assertEqual(specs["PORT"].line, 3)

    def test_quoted_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].default, "demo # app")
        self.assertEqual(specs["SITE_URL"].default, "https://example.com")
        self.assertEqual(specs["GREETING"].default, 'say "hi"')

    def test_single_quotes_are_literal(self) -> None:
        specs = parse_env_example("A='x\\ny'\n")
        self.assertEqual(specs["A"].default, "x\\ny")

    def test_inline_comment_requires_whitespace(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=v1 # note\n")
        self.assertEqual(specs["COLOR"].default, "#fff")
        self.assertEqual(specs["TAG"].default, "v1")

    def test_type_annotations_and_optional(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["SITE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNER"].type, "secret")
        self.assertIsNone(specs["APP_NAME"].type)
        self.assertFalse(specs["DEBUG"].required)
        self.assertTrue(specs["PORT"].required)

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_line_rejected_without_echoing_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example("# header\nhunter2\n")
        self.assertEqual(str(ctx.exception), "line 2: expected KEY=VALUE")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unterminated"):
            parse_env_example('A="open\n')

    def test_text_after_quoted_value_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unexpected text"):
            parse_env_example('A="x" y\n')


class TestCheck(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        findings = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertEqual(findings, [])
        self.assertEqual(format_findings(findings), "env contract OK")

    def test_optional_key_may_be_absent(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertEqual(check_env_contract(EXAMPLE, env), [])

    def test_missing_required_key(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        self.assertEqual(
            check_env_contract(EXAMPLE, env),
            [EnvFinding("missing", "PORT", "PORT: required key is missing")],
        )

    def test_extra_undocumented_key(self) -> None:
        env = dict(VALID_ENV, LOG_LEVEL="info")
        self.assertEqual(
            check_env_contract(EXAMPLE, env),
            [EnvFinding("extra", "LOG_LEVEL", "LOG_LEVEL: undocumented key (value 'info')")],
        )

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="80a", DEBUG="maybe", SITE_URL="not a url")
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
                ("type_mismatch", "SITE_URL"),
            ],
        )
        self.assertEqual(findings[1].message, "PORT: expected int, got '80a'")

    def test_valid_type_variants(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\n")
        for number, flag in (("-3", "yes"), ("+7", "Off"), ("0", "0")):
            self.assertEqual(check_env(specs, {"N": number, "B": flag}), [])

    def test_findings_sorted_deterministically(self) -> None:
        env = {"ZETA": "1", "PORT": "x", "ALPHA": "2"}
        findings = check_env_contract(EXAMPLE, env)
        self.assertEqual([f.key for f in findings], sorted(f.key for f in findings))
        self.assertEqual(findings, check_env_contract(EXAMPLE, dict(reversed(env.items()))))

    def test_format_findings(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        env["EXTRA"] = "x"
        self.assertEqual(
            format_findings(check_env_contract(EXAMPLE, env)),
            "[extra] EXTRA: undocumented key (value 'x')\n"
            "[missing] PORT: required key is missing",
        )


class TestMasking(unittest.TestCase):
    def test_is_sensitive_by_name(self) -> None:
        for key in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "client_secret", "AUTH"):
            self.assertTrue(is_sensitive(key), key)
        for key in ("PORT", "MONKEY_COUNT", "TOKENIZER_MODE"):
            self.assertFalse(is_sensitive(key), key)

    def test_secret_annotated_value_masked(self) -> None:
        # A secret-typed key with an innocuous name is still masked.
        specs = parse_env_example("SIGNER= # type: secret\n")
        self.assertTrue(is_sensitive("SIGNER", specs["SIGNER"]))
        self.assertFalse(is_sensitive("SIGNER"))
        raw = "   "
        findings = check_env(specs, {"SIGNER": raw})
        self.assertEqual(findings[0].message, f"SIGNER: expected secret, got {MASK}")
        self.assertNotIn(repr(raw), format_findings(findings))

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        raw = "hunter2"
        findings = check_env_contract("API_TOKEN= # type: url\n", {"API_TOKEN": raw})
        self.assertEqual(findings[0].message, f"API_TOKEN: expected url, got {MASK}")
        self.assertNotIn(raw, format_findings(findings))
        self.assertNotIn(raw, repr(findings))

    def test_extra_sensitive_key_masked(self) -> None:
        raw = "sk-" + "abcd" * 6
        findings = check_env_contract(EXAMPLE, dict(VALID_ENV, STRIPE_SECRET=raw))
        self.assertEqual(
            findings[0].message, f"STRIPE_SECRET: undocumented key (value {MASK})"
        )
        self.assertNotIn(raw, format_findings(findings))
        self.assertNotIn(raw, repr(findings))

    def test_raw_values_never_in_output_for_full_report(self) -> None:
        secrets = {
            "SESSION_SIGNER": "hunter2",
            "DB_PASSWORD": "correct-horse",
            "PRIVATE_KEY": "p" * 12,
        }
        env = dict(VALID_ENV, PORT="nope", **secrets)
        output = format_findings(check_env_contract(EXAMPLE, env))
        self.assertIn("[type_mismatch] PORT", output)
        self.assertIn(f"PRIVATE_KEY: undocumented key (value {MASK})", output)
        for value in secrets.values():
            self.assertNotIn(value, output)


if __name__ == "__main__":
    unittest.main()
