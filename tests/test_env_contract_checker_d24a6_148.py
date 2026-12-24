import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from repo_ready.env_contract_checker_d24a6_148 import (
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

EXAMPLE = """\
# Service configuration
export PORT=8080  # type: int
DEBUG="false"  # type: bool
API_URL='https://api.example.com'  # type: url
SIGNING_SEED=changeme  # type: secret
DB_PASSWORD=
LOG_LEVEL=info  # optional

"""

SECRET_VALUE = "hunter2-" + "s3cr" * 3


def valid_env() -> dict[str, str]:
    return {
        "PORT": "8080",
        "DEBUG": "true",
        "API_URL": "https://api.example.com/v1",
        "SIGNING_SEED": SECRET_VALUE,
        "DB_PASSWORD": "hunter2",
    }


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_types_defaults_and_order(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["PORT", "DEBUG", "API_URL", "SIGNING_SEED", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["PORT"], EnvVarSpec("PORT", "int", True, "8080", 2))
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["API_URL"].default, "https://api.example.com")
        self.assertEqual(specs["SIGNING_SEED"].type, "secret")
        self.assertEqual(specs["DB_PASSWORD"].type, "str")
        self.assertEqual(specs["DB_PASSWORD"].default, "")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)

    def test_quoted_values_keep_hashes_and_escapes(self) -> None:
        specs = parse_env_example(
            'A="x # not a comment"  # type: str\n'
            "B='literal \\n'\n"
            'C="say \\"hi\\"\\n"\n'
            "D=abc#def # trailing\n"
            "E=# just a comment\n"
        )
        self.assertEqual(specs["A"].default, "x # not a comment")
        self.assertEqual(specs["B"].default, "literal \\n")
        self.assertEqual(specs["C"].default, 'say "hi"\n')
        self.assertEqual(specs["D"].default, "abc#def")
        self.assertEqual(specs["E"].default, "")

    def test_annotation_is_case_insensitive_and_combines_with_optional(self) -> None:
        spec = parse_env_example("WORKERS=4 # Type: INT, optional\n")["WORKERS"]
        self.assertEqual(spec.type, "int")
        self.assertFalse(spec.required)

    def test_rejects_malformed_input(self) -> None:
        cases = {
            "NO_EQUALS\n": "line 1: expected KEY=VALUE",
            "1BAD=x\n": "line 1: expected KEY=VALUE",
            "A=1\nA=2\n": "line 2: duplicate key A",
            'A="open\n': "line 1: unterminated quoted value",
            "A='x' junk\n": "line 1: unexpected text after quoted value",
            "A=1 # type: float\n": "line 1: unknown type 'float'",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)

    def test_parse_errors_do_not_leak_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_env_example(f"TOKEN='{SECRET_VALUE}' junk\n")
        self.assertNotIn(SECRET_VALUE, str(caught.exception))

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))


class CheckEnvContractTest(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        report = check_env_contract(EXAMPLE, valid_env())
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.render(), "env contract OK")

    def test_accepts_parsed_specs(self) -> None:
        report = check_env_contract(parse_env_example(EXAMPLE), valid_env())
        self.assertTrue(report.ok)

    def test_missing_and_empty_required_keys(self) -> None:
        env = valid_env()
        del env["PORT"]
        env["DEBUG"] = ""
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [(d.kind, d.key, d.message) for d in report.diagnostics],
            [
                (MISSING, "DEBUG", "required key is empty"),
                (MISSING, "PORT", "required key is not set"),
            ],
        )

    def test_optional_key_may_be_absent(self) -> None:
        report = check_env_contract(EXAMPLE, valid_env())
        self.assertNotIn("LOG_LEVEL", [d.key for d in report.diagnostics])

    def test_extra_undocumented_keys(self) -> None:
        env = valid_env()
        env["UNDOCUMENTED"] = "1"
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(len(report.diagnostics), 1)
        diagnostic = report.diagnostics[0]
        self.assertEqual((diagnostic.kind, diagnostic.key), (EXTRA, "UNDOCUMENTED"))

    def test_type_mismatches(self) -> None:
        env = valid_env()
        env.update(PORT="eighty", DEBUG="maybe", API_URL="not a url")
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            [d.render() for d in report.diagnostics],
            [
                "type_mismatch: API_URL: expected url, got 'not a url'",
                "type_mismatch: DEBUG: expected bool, got 'maybe'",
                "type_mismatch: PORT: expected int, got 'eighty'",
            ],
        )

    def test_type_values_accepted(self) -> None:
        contract = "N=0 # type: int\nB=x # type: bool\nU=x # type: url\n"
        for n, b, u in [
            ("-3", "TRUE", "postgres://db:5432/app"),
            ("+42", "off", "http://localhost"),
            ("0", "Yes", "https://example.com/path?q=1"),
        ]:
            with self.subTest(n=n, b=b, u=u):
                self.assertTrue(check_env_contract(contract, {"N": n, "B": b, "U": u}).ok)

    def test_invalid_url_port_is_type_mismatch(self) -> None:
        report = check_env_contract("U= # type: url\n", {"U": "http://[::1"})
        self.assertEqual(report.diagnostics[0].kind, TYPE_MISMATCH)

    def test_diagnostics_are_sorted_deterministically(self) -> None:
        env = {"ZED": "1", "PORT": "x", "AAA": "1"}
        first = check_env_contract(EXAMPLE, env)
        second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        keys = [d.key for d in first.diagnostics]
        self.assertEqual(keys, sorted(keys))

    def test_defaults_to_os_environ(self) -> None:
        with mock.patch.dict(os.environ, valid_env(), clear=True):
            self.assertTrue(check_env_contract(EXAMPLE).ok)

    def test_rejects_non_string_values(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {"PORT": 8080})  # type: ignore[dict-item]


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "API_KEY", "github_token", "SECRET", "AUTH_HEADER"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "KEYBOARD_LAYOUT", "MONKEY", "LOG_LEVEL"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_value_is_masked(self) -> None:
        contract = "SIGNING_SEED= # type: secret\nSEED_COUNT=1 # type: int\n"
        bad = "seed-" + SECRET_VALUE
        report = check_env_contract(contract, {"SIGNING_SEED": bad, "SEED_COUNT": bad})
        rendered = report.render()
        self.assertNotIn(bad, rendered)
        self.assertNotIn(SECRET_VALUE, rendered)
        self.assertIn(f"SEED_COUNT: expected int, got '{MASK}'", rendered)

    def test_sensitive_named_type_mismatch_is_masked(self) -> None:
        report = check_env_contract("DB_PASSWORD=0 # type: int\n", {"DB_PASSWORD": SECRET_VALUE})
        self.assertEqual(
            report.render(), f"type_mismatch: DB_PASSWORD: expected int, got {MASK}"
        )

    def test_extra_sensitive_key_value_never_appears(self) -> None:
        env = valid_env()
        env["STRIPE_API_KEY"] = SECRET_VALUE
        env["PORT"] = SECRET_VALUE
        rendered = check_env_contract(EXAMPLE, env).render()
        self.assertIn("extra: STRIPE_API_KEY", rendered)
        self.assertIn(f"type_mismatch: PORT: expected int, got '{MASK}'", rendered)
        self.assertNotIn(SECRET_VALUE, rendered)

    def test_no_raw_secret_in_any_diagnostic_field(self) -> None:
        env = {"SIGNING_SEED": SECRET_VALUE, "DEBUG": SECRET_VALUE, "API_TOKEN": SECRET_VALUE}
        report = check_env_contract(EXAMPLE, env)
        self.assertFalse(report.ok)
        for diagnostic in report.diagnostics:
            self.assertNotIn(SECRET_VALUE, repr(diagnostic))
        self.assertNotIn(SECRET_VALUE, repr(report))


if __name__ == "__main__":
    unittest.main()
