import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d27o9a_130 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvFinding,
    EnvVarSpec,
    check_env_contract,
    format_findings,
    is_sensitive_key,
    load_env_example,
    mask_value,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    export APP_NAME="demo app"   # the display name

    PORT=8080 # type: int
    DEBUG='false' # type: bool
    SITE_URL=https://example.com # type: url
    SIGNING_MATERIAL=changeme # type: secret
    DB_PASSWORD=
    LOG_LEVEL=info # type: str, optional
    COLOR=blue#green
    """
)


class ParseEnvExampleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_keys_in_file_order_skipping_comments_and_blanks(self) -> None:
        self.assertEqual(
            list(self.specs),
            [
                "APP_NAME",
                "PORT",
                "DEBUG",
                "SITE_URL",
                "SIGNING_MATERIAL",
                "DB_PASSWORD",
                "LOG_LEVEL",
                "COLOR",
            ],
        )

    def test_quoted_values_are_unwrapped(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].example, "demo app")
        self.assertEqual(self.specs["DEBUG"].example, "false")

    def test_quoted_value_keeps_hash(self) -> None:
        specs = parse_env_example('GREETING="hi # there" # type: str\n')
        self.assertEqual(specs["GREETING"].example, "hi # there")

    def test_inline_comment_stripped_but_embedded_hash_kept(self) -> None:
        self.assertEqual(self.specs["PORT"].example, "8080")
        self.assertEqual(self.specs["COLOR"].example, "blue#green")
        self.assertEqual(self.specs["DB_PASSWORD"].example, "")

    def test_type_annotations(self) -> None:
        types = {key: spec.type for key, spec in self.specs.items()}
        self.assertEqual(types["PORT"], "int")
        self.assertEqual(types["DEBUG"], "bool")
        self.assertEqual(types["SITE_URL"], "url")
        self.assertEqual(types["SIGNING_MATERIAL"], "secret")
        self.assertEqual(types["APP_NAME"], "str")
        self.assertEqual(types["LOG_LEVEL"], "str")

    def test_type_annotation_on_empty_value(self) -> None:
        spec = parse_env_example("WORKERS= # type: int\n")["WORKERS"]
        self.assertEqual((spec.example, spec.type), ("", "int"))

    def test_optional_marker(self) -> None:
        self.assertFalse(self.specs["LOG_LEVEL"].required)
        self.assertTrue(self.specs["PORT"].required)

    def test_line_numbers(self) -> None:
        self.assertEqual(self.specs["APP_NAME"].line, 2)
        self.assertEqual(self.specs["PORT"].line, 4)

    def test_example_value_not_in_repr(self) -> None:
        self.assertNotIn("changeme", repr(self.specs["SIGNING_MATERIAL"]))

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_malformed_lines_rejected_without_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1: expected KEY=VALUE"):
            parse_env_example("NOT AN ENTRY\n")
        with self.assertRaisesRegex(ValueError, "invalid variable name"):
            parse_env_example("1BAD=x\n")
        with self.assertRaisesRegex(ValueError, "line 2: duplicate variable 'A'"):
            parse_env_example("A=1\nA=2\n")
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('API_TOKEN="hunter2\n')
        self.assertIn("unterminated", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))
        with self.assertRaisesRegex(ValueError, "unexpected text after quoted value"):
            parse_env_example('A="x" y\n')

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, ".env.example")
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), self.specs)


class CheckEnvContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)
        self.valid = {
            "APP_NAME": "prod",
            "PORT": "443",
            "DEBUG": "TRUE",
            "SITE_URL": "https://prod.example.com/path",
            "SIGNING_MATERIAL": "hunter2",
            "DB_PASSWORD": "hunter3",
            "COLOR": "red",
        }

    def test_valid_config_has_no_findings(self) -> None:
        self.assertEqual(check_env_contract(self.contract, self.valid), [])
        self.assertEqual(format_findings([]), "OK")

    def test_optional_key_may_be_present(self) -> None:
        env = dict(self.valid, LOG_LEVEL="debug")
        self.assertEqual(check_env_contract(self.contract, env), [])

    def test_missing_required_keys(self) -> None:
        env = dict(self.valid)
        del env["PORT"]
        del env["APP_NAME"]
        findings = check_env_contract(self.contract, env)
        self.assertEqual(
            findings,
            [
                EnvFinding(MISSING, "APP_NAME", "required variable 'APP_NAME' is not set"),
                EnvFinding(MISSING, "PORT", "required variable 'PORT' is not set"),
            ],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = dict(self.valid, ZETA="1", ALPHA="2")
        findings = check_env_contract(self.contract, env)
        self.assertEqual([(f.kind, f.key) for f in findings], [(EXTRA, "ALPHA"), (EXTRA, "ZETA")])
        self.assertIn("not documented", findings[0].message)

    def test_type_mismatches(self) -> None:
        env = dict(
            self.valid,
            PORT="eighty",
            DEBUG="maybe",
            SITE_URL="not a url",
            SIGNING_MATERIAL="",
        )
        findings = check_env_contract(self.contract, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_MATERIAL"),
                (TYPE_MISMATCH, "SITE_URL"),
            ],
        )
        messages = {f.key: f.message for f in findings}
        self.assertEqual(messages["PORT"], "variable 'PORT' expected type int, got 'eighty'")
        self.assertIn("expected type bool, got 'maybe'", messages["DEBUG"])
        self.assertIn("expected type url", messages["SITE_URL"])

    def test_accepted_type_forms(self) -> None:
        contract = parse_env_example("N=0 # type: int\nB=no # type: bool\nU=x # type: url\n")
        for env in (
            {"N": "-12", "B": "on", "U": "postgres://db:5432/app"},
            {"N": "+7", "B": "0", "U": "http://localhost"},
        ):
            self.assertEqual(check_env_contract(contract, env), [])
        bad = check_env_contract(contract, {"N": "1.5", "B": "y", "U": "example.com"})
        self.assertEqual([f.key for f in bad], ["B", "N", "U"])

    def test_findings_are_sorted_by_kind_then_key(self) -> None:
        env = dict(self.valid, PORT="x", EXTRA_ONE="1")
        del env["APP_NAME"]
        findings = check_env_contract(self.contract, env)
        self.assertEqual(
            [(f.kind, f.key) for f in findings],
            [(MISSING, "APP_NAME"), (EXTRA, "EXTRA_ONE"), (TYPE_MISMATCH, "PORT")],
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        env = dict(self.valid, PORT="x", B_EXTRA="1", A_EXTRA="2")
        reversed_env = dict(reversed(list(env.items())))
        self.assertEqual(
            check_env_contract(self.contract, env),
            check_env_contract(self.contract, reversed_env),
        )


class SecretMaskingTests(unittest.TestCase):
    def test_sensitive_key_detection(self) -> None:
        for key in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "client_secret", "AUTH", "PRIVATE_PEM"):
            self.assertTrue(is_sensitive_key(key), key)
        for key in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "SITE_URL"):
            self.assertFalse(is_sensitive_key(key), key)

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("PORT", "80"), "'80'")
        self.assertEqual(mask_value("PORT", "80", secret=True), MASK)
        self.assertEqual(mask_value("API_TOKEN", "hunter2"), MASK)

    def test_secret_annotated_value_masked_in_type_mismatch(self) -> None:
        contract = parse_env_example("SESSION_BLOB=x # type: secret\n")
        self.assertEqual(check_env_contract(contract, {"SESSION_BLOB": "hunter2"}), [])
        findings = check_env_contract(contract, {"SESSION_BLOB": ""})
        self.assertEqual(
            findings[0].message, f"variable 'SESSION_BLOB' expected type secret, got {MASK}"
        )

    def test_sensitive_named_value_masked_in_type_mismatch(self) -> None:
        raw = "hunter2"
        contract = parse_env_example("DB_PASSWORD=0 # type: int\nAPI_KEY= # type: url\n")
        findings = check_env_contract(contract, {"DB_PASSWORD": raw, "API_KEY": raw})
        self.assertEqual(len(findings), 2)
        for finding in findings:
            self.assertIn(MASK, finding.message)
            self.assertNotIn(raw, finding.message)
            self.assertNotIn(raw, repr(finding))
        self.assertNotIn(raw, format_findings(findings))

    def test_secret_annotation_masks_non_sensitive_name(self) -> None:
        raw = "plain-" + "value" * 3
        contract = {"BLOB": EnvVarSpec("BLOB", type="secret")}
        spec = contract["BLOB"]
        self.assertTrue(spec.sensitive)
        self.assertEqual(mask_value("BLOB", raw, secret=spec.sensitive), MASK)

    def test_no_raw_values_in_full_report(self) -> None:
        secret_values = ["hunter2", "s3cr3t-" + "x" * 8, "ghp" + "_" + "Z" * 12]
        contract = parse_env_example(
            "DB_PASSWORD=0 # type: int\n"
            "CERT=x # type: secret\n"
            "WEBHOOK=x # type: url\n"
        )
        env = {
            "DB_PASSWORD": secret_values[0],
            "CERT": "",
            "WEBHOOK_TOKEN": secret_values[1],
            "GITHUB_TOKEN": secret_values[2],
        }
        report = format_findings(check_env_contract(contract, env))
        self.assertIn("missing: required variable 'WEBHOOK' is not set", report)
        self.assertIn("extra: variable 'GITHUB_TOKEN'", report)
        self.assertIn(f"type_mismatch: variable 'DB_PASSWORD' expected type int, got {MASK}", report)
        self.assertIn(f"type_mismatch: variable 'CERT' expected type secret, got {MASK}", report)
        for value in secret_values:
            self.assertNotIn(value, report)


if __name__ == "__main__":
    unittest.main()
