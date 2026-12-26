import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d25o6b_142 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080 # type: int
DEBUG="false" # type: bool
SITE_URL='https://example.test' # type: url
SIGNING_SECRET=changeme # type: secret
DB_PASSWORD=placeholder
GREETING="hello # not a comment"  # free text
LOG_LEVEL=info # type: str, optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "true",
    "SITE_URL": "https://prod.example.test/path",
    "SIGNING_SECRET": "hunter2",
    "DB_PASSWORD": "hunter2",
    "GREETING": "hi",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_in_file_order_and_skips_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SIGNING_SECRET", "DB_PASSWORD", "GREETING", "LOG_LEVEL"],
        )

    def test_type_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["SITE_URL"].type, "url")
        self.assertEqual(specs["SIGNING_SECRET"].type, "secret")

    def test_quoted_values_and_inline_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["SITE_URL"].default, "https://example.test")
        self.assertEqual(specs["GREETING"].default, "hello # not a comment")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('MSG="say \\"hi\\"\\nbye"\n')
        self.assertEqual(specs["MSG"].default, 'say "hi"\nbye')

    def test_hash_without_space_is_part_of_unquoted_value(self) -> None:
        self.assertEqual(parse_env_example("COLOR=#fff\nTAG=a#b\n")["TAG"].default, "a#b")
        self.assertEqual(parse_env_example("COLOR=#fff\n")["COLOR"].default, "")

    def test_empty_value_with_annotation(self) -> None:
        spec = parse_env_example("TIMEOUT= # type: int\n")["TIMEOUT"]
        self.assertEqual((spec.default, spec.type), ("", "int"))

    def test_optional_marker(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)

    def test_line_numbers(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["APP_NAME"].line, 2)
        self.assertEqual(specs["PORT"].line, 3)

    def test_malformed_lines_raise(self) -> None:
        for text in (
            "NO_EQUALS\n",
            "1BAD=x\n",
            "A=1\nA=2\n",
            'A="unterminated\n',
            'A="x" trailing\n',
            "A=1 # type: float\n",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_env_example(text)

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, ".env.example")
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_has_no_findings(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract: OK")

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_optional_key_may_be_present(self) -> None:
        self.assertTrue(check_env_contract(EXAMPLE, {**VALID, "LOG_LEVEL": "debug"}).ok)

    def test_missing_required_key(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        del candidate["APP_NAME"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(MISSING_KEY, "APP_NAME"), (MISSING_KEY, "PORT")])
        self.assertFalse(report.ok)

    def test_extra_undocumented_key(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "UNDOCUMENTED": "value"})
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(EXTRA_KEY, "UNDOCUMENTED")])
        self.assertIn("'value'", report.findings[0].message)

    def test_type_mismatches(self) -> None:
        candidate = {**VALID, "PORT": "eighty", "DEBUG": "maybe", "SITE_URL": "not a url", "SIGNING_SECRET": ""}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_SECRET"),
                (TYPE_MISMATCH, "SITE_URL"),
            ],
        )
        self.assertIn("expects int, got 'eighty'", report.findings[1].message)

    def test_valid_type_variants(self) -> None:
        for port, debug, url in (("-1", "YES", "postgres://db:5432/app"), ("+42", "off", "http://localhost")):
            candidate = {**VALID, "PORT": port, "DEBUG": debug, "SITE_URL": url}
            with self.subTest(port=port):
                self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_findings_are_sorted_and_deterministic(self) -> None:
        candidate = {"ZZZ": "1", "PORT": "x", "AAA": "2", **{k: v for k, v in VALID.items() if k != "PORT"}}
        del candidate["DEBUG"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(MISSING_KEY, "DEBUG"), (EXTRA_KEY, "AAA"), (EXTRA_KEY, "ZZZ"), (TYPE_MISMATCH, "PORT")],
        )
        reordered = dict(reversed(list(candidate.items())))
        self.assertEqual(check_env_contract(EXAMPLE, reordered), report)

    def test_render_lists_every_finding(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "PORT": "x", "EXTRA": "1"})
        lines = report.render().splitlines()
        self.assertEqual(lines[0], "env contract: 2 problem(s)")
        self.assertTrue(lines[1].startswith("- [extra_key]"))
        self.assertTrue(lines[2].startswith("- [type_mismatch]"))

    def test_non_string_candidate_values_raise(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {**VALID, "PORT": 8080})


class SecretMaskingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = "hunter2-" + "s3cr3t" * 3

    def assert_masked(self, report) -> None:
        output = report.render() + repr(report)
        self.assertNotIn(self.raw, output)
        self.assertIn(MASK, output)

    def test_secret_annotated_type_mismatch_is_masked(self) -> None:
        report = check_env_contract("UPSTREAM=x # type: secret\n", {"UPSTREAM": ""})
        self.assertEqual(report.findings[0].message, f"key 'UPSTREAM' expects secret, got {MASK}")

    def test_non_sensitive_value_is_shown(self) -> None:
        report = check_env_contract("ENDPOINT=x # type: url\n", {"ENDPOINT": "nope"})
        self.assertIn("'nope'", report.render())

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        report = check_env_contract("DB_PASSWORD_ROTATION=1 # type: int\n", {"DB_PASSWORD_ROTATION": self.raw})
        self.assertEqual(report.findings[0].kind, TYPE_MISMATCH)
        self.assert_masked(report)

    def test_sensitive_named_extra_key_is_masked(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "STRIPE_API_KEY": self.raw, "AUTH_TOKEN": self.raw})
        self.assertEqual([f.key for f in report.findings], ["AUTH_TOKEN", "STRIPE_API_KEY"])
        self.assert_masked(report)

    def test_spec_repr_hides_example_value(self) -> None:
        spec = parse_env_example(f"SIGNING_SECRET={self.raw} # type: secret\n")["SIGNING_SECRET"]
        self.assertTrue(spec.secret)
        self.assertNotIn(self.raw, repr(spec))

    def test_secret_values_never_leak_in_any_finding(self) -> None:
        candidate = {"SIGNING_SECRET": "", "DB_PASSWORD": self.raw, "PRIVATE_KEY": self.raw}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(report.ok)
        self.assert_masked(report)
        for finding in report.findings:
            self.assertNotIn(self.raw, finding.message)

    def test_is_sensitive_name(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "client_secret", "AWS_CREDENTIALS", "PWD"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value(self.raw, True), MASK)
        self.assertEqual(mask_value("8080", False), "'8080'")

    def test_secret_property_on_plain_spec(self) -> None:
        self.assertFalse(EnvVarSpec("PORT", "int").secret)
        self.assertTrue(EnvVarSpec("UPSTREAM", "secret").secret)


if __name__ == "__main__":
    unittest.main()
