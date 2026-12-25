import unittest

from repo_ready.env_contract_checker_d25o5_030 import (
    MASK,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"   # plain string
PORT=8080                    # type: int
DEBUG='false'                # type: bool, optional
HOMEPAGE=https://example.com/#top  # type: url
SIGNING_KEY=                 # type: secret
DB_PASSWORD=changeme
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "true",
    "HOMEPAGE": "https://example.org",
    "SIGNING_KEY": "hunter2",
    "DB_PASSWORD": "hunter3",
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_comments_quotes_and_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "HOMEPAGE", "SIGNING_KEY", "DB_PASSWORD"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "demo app"))
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "8080", "int"))
        self.assertEqual(specs["DEBUG"], EnvVarSpec("DEBUG", "false", "bool", required=False))
        self.assertEqual(specs["HOMEPAGE"].example, "https://example.com/#top")
        self.assertEqual(specs["HOMEPAGE"].type, "url")
        self.assertEqual(specs["SIGNING_KEY"], EnvVarSpec("SIGNING_KEY", "", "secret"))
        self.assertEqual(specs["DB_PASSWORD"].type, "str")

    def test_hash_inside_quotes_is_part_of_value(self) -> None:
        specs = parse_env_example('GREETING="a # b"  # type: str\nESC="x\\"y"\n')
        self.assertEqual(specs["GREETING"].example, "a # b")
        self.assertEqual(specs["ESC"].example, 'x"y')

    def test_unknown_type_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_lines_are_rejected_without_echoing_value(self) -> None:
        cases = {
            "not an assignment\n": "expected KEY=VALUE",
            'TOKEN="hunter2\n': "unterminated",
            "TOKEN='hunter2' trailing\n": "unexpected text",
            "A=1\nA=2\n": "line 2: duplicate key A",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message) as ctx:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(ctx.exception))


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.render(), "env contract OK")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "DEBUG"}
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("PORT", "SIGNING_KEY")}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(d.code, d.key) for d in report.diagnostics],
            [("missing", "PORT"), ("missing", "SIGNING_KEY")],
        )
        self.assertFalse(report.ok)

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", ALPHA="2", PATH="/usr/bin")
        report = check_env_contract(EXAMPLE, candidate, ignore_extra=["PATH"])
        self.assertEqual(
            report.diagnostics,
            (
                Diagnostic("extra", "ALPHA", "variable is not documented in .env.example"),
                Diagnostic("extra", "ZETA", "variable is not documented in .env.example"),
            ),
        )

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", HOMEPAGE="example.org")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [str(d) for d in report.diagnostics],
            [
                "type_mismatch: DEBUG: expected bool, got 'maybe'",
                "type_mismatch: HOMEPAGE: expected url with scheme and host, got 'example.org'",
                "type_mismatch: PORT: expected int, got 'eighty'",
            ],
        )

    def test_type_checks_accept_valid_forms(self) -> None:
        contract = "N=1 # type: int\nB=no # type: bool\n"
        for n, b in (("-3", "ON"), ("+0", "1"), (" 42 ", "Yes")):
            with self.subTest(n=n, b=b):
                self.assertTrue(check_env_contract(contract, {"N": n, "B": b}).ok)

    def test_empty_secret_is_a_type_mismatch(self) -> None:
        report = check_env_contract(EXAMPLE, dict(VALID, SIGNING_KEY=""))
        self.assertEqual(
            [str(d) for d in report.diagnostics],
            [f"type_mismatch: SIGNING_KEY: expected non-empty secret, got {MASK}"],
        )

    def test_diagnostics_are_deterministic(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA="1")
        del candidate["APP_NAME"]
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(d.code, d.key) for d in first.diagnostics],
            [("missing", "APP_NAME"), ("extra", "EXTRA"), ("type_mismatch", "PORT")],
        )

    def test_non_string_value_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "PORT"):
            check_env_contract(EXAMPLE, dict(VALID, PORT=8080))


class MaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "HOMEPAGE"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        # The name is not sensitive, so only the annotation triggers masking.
        report = check_env_contract("SEED=  # type: secret\n", {"SEED": ""})
        self.assertEqual(
            report.render(), f"type_mismatch: SEED: expected non-empty secret, got {MASK}"
        )
        self.assertFalse(is_sensitive_name("SEED"))

    def test_sensitive_named_value_is_masked_in_type_mismatch(self) -> None:
        raw = "hunter2"
        report = check_env_contract("DB_PASSWORD=1 # type: int\n", {"DB_PASSWORD": raw})
        rendered = report.render()
        self.assertEqual(rendered, f"type_mismatch: DB_PASSWORD: expected int, got {MASK}")
        self.assertNotIn(raw, rendered)
        self.assertNotIn(raw, repr(report))

    def test_raw_secrets_never_appear_in_any_diagnostic(self) -> None:
        raw = "hunter2-" + "x" * 12
        contract = "AUTH_URL=  # type: url\nSESSION_SECRET=\nPORT=1 # type: int\n"
        candidate = {"AUTH_URL": raw, "SESSION_SECRET": raw, "API_TOKEN": raw}
        report = check_env_contract(contract, candidate)
        self.assertEqual(
            [(d.code, d.key) for d in report.diagnostics],
            [("extra", "API_TOKEN"), ("type_mismatch", "AUTH_URL"), ("missing", "PORT")],
        )
        output = report.render() + repr(report.diagnostics)
        self.assertNotIn(raw, output)
        self.assertIn(MASK, output)


if __name__ == "__main__":
    unittest.main()
