import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d27o9b_181 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
    value_matches_type,
)

EXAMPLE = """\
# Application settings
export APP_NAME=demo
PORT=8080  # type: int
DEBUG=false # type: bool
API_BASE="https://api.example.com/v1#frag" # type: url
SESSION_KEY='' # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info # type: str?
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "API_BASE": "https://api.internal/v2",
    "SESSION_KEY": "hunter2",
    "DB_PASSWORD": "correct-horse",
}


class ParseTests(unittest.TestCase):
    def test_parses_entries_comments_quotes_and_annotations(self) -> None:
        specs = {spec.name: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "API_BASE", "SESSION_KEY", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"].example, "demo")
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual((specs["PORT"].type, specs["PORT"].example), ("int", "8080"))
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["API_BASE"].example, "https://api.example.com/v1#frag")
        self.assertEqual(specs["API_BASE"].type, "url")
        self.assertEqual((specs["SESSION_KEY"].type, specs["SESSION_KEY"].example), ("secret", ""))
        self.assertTrue(specs["PORT"].required)
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertEqual(specs["PORT"].line, 3)

    def test_double_quote_escapes_and_single_quotes_are_literal(self) -> None:
        specs = parse_env_example('A="x\\"y\\nz"\nB=\'a\\nb # not comment\'\nC=v#w\n')
        self.assertEqual([spec.example for spec in specs], ['x"y\nz', "a\\nb # not comment", "v#w"])

    def test_plain_comment_without_annotation_defaults_to_str(self) -> None:
        (spec,) = parse_env_example("HOST=localhost # the host name\n")
        self.assertEqual((spec.example, spec.type, spec.required), ("localhost", "str", True))

    def test_annotation_type_is_case_insensitive(self) -> None:
        (spec,) = parse_env_example("N=1 # Type: INT\n")
        self.assertEqual(spec.type, "int")

    def test_rejects_malformed_input(self) -> None:
        cases = {
            "not an entry\n": "line 1",
            "A=1\nA=2\n": "duplicate key A",
            "A=1 # type: float\n": "unknown type",
            'A="open\n': "unterminated",
            'A="x" trailing\n': "unexpected text",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    parse_env_example(text)

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text("PORT=1 # type: int\n", encoding="utf-8")
            self.assertEqual(load_env_example(path), [EnvVarSpec("PORT", "int", True, 1, "1")])

    def test_spec_repr_hides_example_value(self) -> None:
        (spec,) = parse_env_example("DB_PASSWORD=hunter2\n")
        self.assertNotIn("hunter2", repr(spec))


class TypeTests(unittest.TestCase):
    def test_value_matches_type(self) -> None:
        good = [("int", "-12"), ("bool", "On"), ("url", "postgres://db:5432/app"), ("secret", "x"), ("str", "")]
        bad = [("int", "1.5"), ("bool", "maybe"), ("url", "example.com"), ("secret", "")]
        for type_name, value in good:
            with self.subTest(type_name=type_name, value=value):
                self.assertTrue(value_matches_type(type_name, value))
        for type_name, value in bad:
            with self.subTest(type_name=type_name, value=value):
                self.assertFalse(value_matches_type(type_name, value))

    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "apikey", "CLIENT_SECRET", "AUTH"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "DEBUG", "APP_NAME", "KEYBOARD_LAYOUT"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


class CheckTests(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        report = check_env_contract(EXAMPLE, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.format(), "env contract OK")

    def test_optional_key_may_be_present(self) -> None:
        self.assertTrue(check_env_contract(EXAMPLE, {**VALID_ENV, "LOG_LEVEL": "debug"}).ok)

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID_ENV).ok)

    def test_missing_required_keys(self) -> None:
        env = {k: v for k, v in VALID_ENV.items() if k not in ("PORT", "SESSION_KEY")}
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual([(d.code, d.key) for d in report.diagnostics], [("missing", "PORT"), ("missing", "SESSION_KEY")])
        self.assertFalse(report.ok)

    def test_extra_undocumented_keys(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID_ENV, "ZED": "1", "EXTRA_TOKEN": "hunter2"})
        self.assertEqual([(d.code, d.key) for d in report.diagnostics], [("extra", "EXTRA_TOKEN"), ("extra", "ZED")])
        self.assertNotIn("hunter2", report.format())

    def test_type_mismatches_show_non_sensitive_values(self) -> None:
        env = {**VALID_ENV, "PORT": "eighty", "DEBUG": "maybe", "API_BASE": "not a url"}
        report = check_env_contract(EXAMPLE, env)
        self.assertEqual(
            report.format(),
            "type_mismatch: API_BASE: expected url, got 'not a url'\n"
            "type_mismatch: DEBUG: expected bool, got 'maybe'\n"
            "type_mismatch: PORT: expected int, got 'eighty'",
        )

    def test_secret_values_are_masked_in_all_output(self) -> None:
        example = "SESSION_KEY= # type: secret\nDB_PASSWORD= # type: int\nPLAIN=1 # type: secret\n"
        raw = "AKIA" + "ABCD" * 4
        env = {"SESSION_KEY": "", "DB_PASSWORD": raw, "PLAIN": "", "NEW_SECRET": raw}
        report = check_env_contract(example, env)
        self.assertEqual(
            [(d.code, d.key) for d in report.diagnostics],
            [("type_mismatch", "DB_PASSWORD"), ("extra", "NEW_SECRET"), ("type_mismatch", "PLAIN"), ("type_mismatch", "SESSION_KEY")],
        )
        output = report.format() + repr(report)
        self.assertNotIn(raw, output)
        self.assertIn(f"expected int, got '{MASK}'", output)
        for diagnostic in report.diagnostics:
            self.assertNotIn(raw, diagnostic.message)

    def test_output_is_deterministic(self) -> None:
        env = {"B_EXTRA": "1", "A_EXTRA": "2", "PORT": "x"}
        first = check_env_contract(EXAMPLE, env).format()
        reordered = dict(reversed(list(env.items())))
        self.assertEqual(first, check_env_contract(EXAMPLE, reordered).format())


if __name__ == "__main__":
    unittest.main()
