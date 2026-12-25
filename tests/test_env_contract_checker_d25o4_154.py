import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d25o4_154 import (
    MASK,
    MISSING,
    TYPE_MISMATCH,
    UNDOCUMENTED,
    EnvVarSpec,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    load_env_example,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
PORT=8000  # type: int
export DEBUG=false # type: bool
DATABASE_URL="postgres://localhost:5432/app" # type: url
SESSION_SIGNER='change-me' # type: secret
DB_PASSWORD=
APP_NAME="Repo \\"Ready\\""  # shown in the UI
HOMEPAGE=https://example.com/#top
LOG_LEVEL=info # type: str?
"""

VALID_ENV = {
    "PORT": "8080",
    "DEBUG": "TRUE",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "correct-horse",
    "APP_NAME": "demo",
    "HOMEPAGE": "https://example.org",
}


class ParseEnvExampleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments_and_blanks(self) -> None:
        self.assertEqual(
            list(self.specs),
            ["PORT", "DEBUG", "DATABASE_URL", "SESSION_SIGNER", "DB_PASSWORD", "APP_NAME", "HOMEPAGE", "LOG_LEVEL"],
        )

    def test_type_annotations(self) -> None:
        types = {name: spec.type for name, spec in self.specs.items()}
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["DATABASE_URL"], "url")
        self.assertEqual(types["SESSION_SIGNER"], "secret")
        self.assertEqual(types["APP_NAME"], "str")

    def test_quoted_and_unquoted_values(self) -> None:
        self.assertEqual(self.specs["PORT"].default, "8000")
        self.assertEqual(self.specs["DATABASE_URL"].default, "postgres://localhost:5432/app")
        self.assertEqual(self.specs["SESSION_SIGNER"].default, "change-me")
        self.assertEqual(self.specs["APP_NAME"].default, 'Repo "Ready"')
        self.assertEqual(self.specs["DB_PASSWORD"].default, "")

    def test_hash_without_preceding_space_is_part_of_value(self) -> None:
        self.assertEqual(self.specs["HOMEPAGE"].default, "https://example.com/#top")

    def test_quoted_hash_is_part_of_value(self) -> None:
        specs = parse_env_example("GREETING='a # b' # type: str\n")
        self.assertEqual(specs["GREETING"].default, "a # b")

    def test_optional_marker_and_line_numbers(self) -> None:
        self.assertFalse(self.specs["LOG_LEVEL"].required)
        self.assertTrue(self.specs["PORT"].required)
        self.assertEqual(self.specs["PORT"].line, 2)
        self.assertEqual(self.specs["LOG_LEVEL"].line, 9)

    def test_annotation_inside_longer_comment(self) -> None:
        specs = parse_env_example("WORKERS=4 # number of workers; type: INT\n")
        self.assertEqual(specs["WORKERS"].type, "int")

    def test_spec_repr_hides_default(self) -> None:
        self.assertNotIn("change-me", repr(self.specs["SESSION_SIGNER"]))

    def test_malformed_lines_raise_without_leaking_values(self) -> None:
        cases = {
            "JUST_A_WORD hunter2\n": "expected KEY=value",
            "1BAD=hunter2\n": "invalid key",
            "A=1\nA=2\n": "duplicate key",
            'TOKEN="hunter2\n': "unterminated double-quoted",
            "TOKEN='hunter2\n": "unterminated single-quoted",
            "TOKEN='hunter2' trailing\n": "unexpected text",
            "PORT=1 # type: float\n": "unknown type",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_env_example(text)
                self.assertIn(expected, str(caught.exception))
                self.assertNotIn("hunter2", str(caught.exception))

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, ".env.example")
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), self.specs)


class CheckEnvContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])
        self.assertEqual(format_findings([]), "ok")

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        del env["SESSION_SIGNER"]
        findings = check_env_contract(self.specs, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [(MISSING, "PORT"), (MISSING, "SESSION_SIGNER")])

    def test_optional_key_may_be_absent(self) -> None:
        self.assertNotIn("LOG_LEVEL", VALID_ENV)
        self.assertEqual(check_env_contract(self.specs, VALID_ENV), [])

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA="2")
        findings = check_env_contract(self.specs, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [(UNDOCUMENTED, "ALPHA"), (UNDOCUMENTED, "ZETA")])

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="80a", DEBUG="maybe", DATABASE_URL="localhost", SESSION_SIGNER="")
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SESSION_SIGNER"),
            ],
        )
        port = next(f for f in findings if f.key == "PORT")
        self.assertIn("'80a'", port.message)
        self.assertIn("expected int", port.message)

    def test_valid_type_variants(self) -> None:
        for value in ("0", "-3", "+42"):
            with self.subTest(value=value):
                self.assertEqual(check_env_contract(self.specs, dict(VALID_ENV, PORT=value)), [])
        for value in ("yes", "Off", "1"):
            with self.subTest(value=value):
                self.assertEqual(check_env_contract(self.specs, dict(VALID_ENV, DEBUG=value)), [])

    def test_findings_sorted_by_kind_then_key_regardless_of_input_order(self) -> None:
        env = {"EXTRA": "x", "PORT": "nope", **{k: v for k, v in VALID_ENV.items() if k not in ("PORT", "DEBUG")}}
        findings = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [(MISSING, "DEBUG"), (UNDOCUMENTED, "EXTRA"), (TYPE_MISMATCH, "PORT")],
        )
        reversed_env = dict(reversed(list(env.items())))
        self.assertEqual(check_env_contract(self.specs, reversed_env), findings)


class MaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "client_secret", "AWS_ACCESS_KEY_ID"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("hunter2", True), MASK)
        self.assertEqual(mask_value("plain", False), "'plain'")

    def test_spec_sensitivity(self) -> None:
        self.assertTrue(EnvVarSpec("SIGNER", "", "secret").sensitive)
        self.assertTrue(EnvVarSpec("API_TOKEN", "", "str").sensitive)
        self.assertFalse(EnvVarSpec("SIGNER", "", "int").sensitive)

    def test_secret_annotated_value_is_masked(self) -> None:
        specs = parse_env_example("SIGNER=x # type: secret\n")
        findings = check_env_contract(specs, {"SIGNER": ""})
        self.assertEqual([(f.kind, f.key) for f in findings], [(TYPE_MISMATCH, "SIGNER")])
        self.assertIn(MASK, findings[0].message)
        self.assertNotIn("''", findings[0].message)

    def test_sensitive_named_value_is_masked_in_all_output(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("DB_PASSWORD=1 # type: int\nPORT=1 # type: int\n")
        findings = check_env_contract(specs, {"DB_PASSWORD": raw, "PORT": "eighty", "STRIPE_SECRET": raw})
        output = format_findings(findings) + repr(findings) + str(findings)
        self.assertNotIn(raw, output)
        self.assertIn(MASK, output)
        self.assertIn("'eighty'", output)

    def test_missing_and_undocumented_findings_never_include_values(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("SESSION_SIGNER=x # type: secret\n")
        findings = check_env_contract(specs, {"OTHER_SECRET": raw})
        self.assertEqual([(f.kind, f.key) for f in findings], [(MISSING, "SESSION_SIGNER"), (UNDOCUMENTED, "OTHER_SECRET")])
        self.assertNotIn(raw, format_findings(findings) + repr(findings))


if __name__ == "__main__":
    unittest.main()
