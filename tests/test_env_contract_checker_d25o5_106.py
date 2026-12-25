import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d25o5_106 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME=demo
    PORT=8080 # type: int
    DEBUG=false  # type: bool
    export SITE_URL="https://example.com/#home" # type: url
    SIGNING_MATERIAL='' # type: secret
    DB_PASSWORD=
    LOG_LEVEL=info # optional

    """
)

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "SITE_URL": "https://example.com",
    "SIGNING_MATERIAL": "hunter2",
    "DB_PASSWORD": "correct-horse",
}


class ParseEnvExampleTests(unittest.TestCase):
    def test_parses_keys_types_and_defaults_in_order(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            [(s.name, s.type, s.required) for s in specs],
            [
                ("APP_NAME", "str", True),
                ("PORT", "int", True),
                ("DEBUG", "bool", True),
                ("SITE_URL", "url", True),
                ("SIGNING_MATERIAL", "secret", True),
                ("DB_PASSWORD", "str", True),
                ("LOG_LEVEL", "str", False),
            ],
        )
        defaults = {s.name: s.default for s in specs}
        self.assertEqual(defaults["PORT"], "8080")
        self.assertEqual(defaults["SITE_URL"], "https://example.com/#home")
        self.assertEqual(defaults["SIGNING_MATERIAL"], "")
        self.assertEqual(defaults["DB_PASSWORD"], "")
        self.assertEqual(defaults["LOG_LEVEL"], "info")

    def test_quoted_values_keep_hashes_and_handle_escapes(self) -> None:
        specs = parse_env_example(
            'A="x # y" # type: str\n'
            "B='raw \\n # z'\n"
            'C="say \\"hi\\"\\n"\n'
            "D=plain#hash\n"
        )
        self.assertEqual(
            [s.default for s in specs], ["x # y", "raw \\n # z", 'say "hi"\n', "plain#hash"]
        )

    def test_type_annotation_with_optional_marker(self) -> None:
        (spec,) = parse_env_example("WORKERS=4 # type: int, optional\n")
        self.assertEqual((spec.type, spec.required), ("int", False))

    def test_comment_only_value(self) -> None:
        (spec,) = parse_env_example("TIMEOUT= # type: int\n")
        self.assertEqual((spec.default, spec.type), ("", "int"))

    def test_errors_name_line_number_without_content(self) -> None:
        cases = {
            "OK=1\nnot a pair\n": "line 2",
            "A=1\nA=2\n": "line 2: duplicate key A",
            'A="open\n': "line 1: unterminated",
            "A=1 # type: float\n": "line 1: unknown type",
            "A='x' trailing\n": "line 1: unexpected text",
            "1BAD=x\n": "line 1",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertIn(expected, str(ctx.exception))

    def test_repr_hides_default(self) -> None:
        (spec,) = parse_env_example("API_TOKEN=hunter2\n")
        self.assertNotIn("hunter2", repr(spec))

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))


class CheckEnvContractTests(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.format_text(), "env contract OK")
        self.assertEqual(report.to_dict(), {"ok": True, "diagnostics": []})

    def test_accepts_parsed_specs(self) -> None:
        specs = [EnvVarSpec("PORT", "int")]
        self.assertTrue(check_env_contract(specs, {"PORT": "-3"}).ok)

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        candidate["APP_NAME"] = ""
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([d.key for d in report.of_kind(MISSING)], ["APP_NAME", "PORT"])
        self.assertEqual(len(report.diagnostics), 2)

    def test_optional_key_may_be_absent_or_empty(self) -> None:
        self.assertTrue(check_env_contract(EXAMPLE, {**VALID, "LOG_LEVEL": ""}).ok)

    def test_extra_keys_reported_unless_ignored(self) -> None:
        candidate = {**VALID, "HOME": "/root", "PATH": "/bin"}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual([d.key for d in report.of_kind(EXTRA)], ["HOME", "PATH"])
        self.assertIn("'/root'", report.of_kind(EXTRA)[0].message)
        report = check_env_contract(EXAMPLE, candidate, ignore_extra=["HOME", "PATH"])
        self.assertTrue(report.ok)

    def test_type_mismatches(self) -> None:
        candidate = {
            **VALID,
            "PORT": "80a",
            "DEBUG": "maybe",
            "SITE_URL": "example.com",
            "LOG_LEVEL": "debug",
        }
        report = check_env_contract(EXAMPLE, candidate)
        mismatches = report.of_kind(TYPE_MISMATCH)
        self.assertEqual([d.key for d in mismatches], ["DEBUG", "PORT", "SITE_URL"])
        self.assertEqual(mismatches[1].message, "expected int, got '80a'")

    def test_accepted_type_values(self) -> None:
        specs = [EnvVarSpec("N", "int"), EnvVarSpec("B", "bool"), EnvVarSpec("U", "url")]
        for b in ("TRUE", "0", "yes", "Off"):
            with self.subTest(b=b):
                report = check_env_contract(specs, {"N": "+7", "B": b, "U": "redis://h:6379/0"})
                self.assertTrue(report.ok)

    def test_diagnostics_are_sorted_and_deterministic(self) -> None:
        candidate = {"ZED": "1", "PORT": "x", "AARDVARK": "2"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        keys = [d.key for d in first.diagnostics]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(
            first.format_text().splitlines()[0], "extra: AARDVARK: undocumented key (value '2')"
        )

    def test_rejects_non_string_values(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {"PORT": 8080})


class SecretMaskingTests(unittest.TestCase):
    RAW = "hunter2-" + "x9" * 6

    def assert_masked(self, report) -> None:
        texts = [report.format_text(), repr(report), str(report.to_dict())]
        texts += [str(d) for d in report.diagnostics]
        for text in texts:
            self.assertNotIn(self.RAW, text)
        self.assertIn(MASK, report.format_text())

    def test_secret_annotated_value_is_masked_where_reused(self) -> None:
        report = check_env_contract(
            "OPAQUE= # type: secret\nSITE_URL= # type: url\n",
            {"OPAQUE": self.RAW, "SITE_URL": "bad:" + self.RAW, "EXTRA_COPY": self.RAW},
        )
        self.assertEqual([d.key for d in report.diagnostics], ["EXTRA_COPY", "SITE_URL"])
        self.assertEqual(report.diagnostics[1].message, f"expected url, got 'bad:{MASK}'")
        self.assert_masked(report)
        self.assertTrue(EnvVarSpec("OPAQUE", "secret").secret)

    def test_sensitive_named_int_mismatch_is_masked(self) -> None:
        report = check_env_contract("PIN_TOKEN= # type: int\n", {"PIN_TOKEN": self.RAW})
        self.assertEqual(report.diagnostics[0].message, f"expected int, got {MASK}")
        self.assert_masked(report)

    def test_sensitive_named_extra_key_is_masked(self) -> None:
        report = check_env_contract("", {"STRIPE_API_KEY": self.RAW, "GITHUB_TOKEN": self.RAW})
        self.assertEqual(len(report.of_kind(EXTRA)), 2)
        self.assert_masked(report)

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        report = check_env_contract("DB_PASSWORD= # type: url\n", {"DB_PASSWORD": self.RAW})
        self.assertEqual(report.diagnostics[0].kind, TYPE_MISMATCH)
        self.assert_masked(report)

    def test_sensitive_name_detection(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "APIKEY", "AUTH_HEADER", "jwt_secret", "SESSION_SALT"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY_COUNT", "KEYBOARD", "DATABASE_URL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
