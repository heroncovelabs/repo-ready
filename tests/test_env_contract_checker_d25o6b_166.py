import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d25o6b_166 import (
    MASK,
    Diagnostic,
    check_env_contract,
    format_report,
    is_sensitive_name,
    load_env_example,
    mask_value,
    matches_type,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
PORT=8080  # type: int
DEBUG="false" # type: bool
export SITE_URL='https://example.com/#home'  # type: url
SIGNING_KEY=  # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info # optional
"""

VALID_ENV = {
    "APP_NAME": "prod",
    "PORT": "9000",
    "DEBUG": "yes",
    "SITE_URL": "https://example.org",
    "SIGNING_KEY": "hunter2",
    "DB_PASSWORD": "hunter2",
}


class ParseTests(unittest.TestCase):
    def test_parses_keys_in_order_with_types(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SIGNING_KEY", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["SITE_URL"].type, "url")
        self.assertEqual(specs["SIGNING_KEY"].type, "secret")
        self.assertEqual(specs["PORT"].line, 3)

    def test_quoted_and_unquoted_values(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].example, "8080")
        self.assertEqual(specs["DEBUG"].example, "false")
        self.assertEqual(specs["SITE_URL"].example, "https://example.com/#home")
        self.assertEqual(specs["SIGNING_KEY"].example, "")

    def test_double_quote_escapes_and_hash_inside_quotes(self) -> None:
        specs = parse_env_example('GREETING="say \\"hi\\" # not a comment"\nRAW=\'a\\nb\'\n')
        self.assertEqual(specs["GREETING"].example, 'say "hi" # not a comment')
        self.assertEqual(specs["RAW"].example, "a\\nb")

    def test_hash_without_space_is_part_of_unquoted_value(self) -> None:
        specs = parse_env_example("COLOR=#fff\nTAG=a#b # type: int\n")
        self.assertEqual(specs["COLOR"].example, "#fff")
        self.assertEqual(specs["TAG"].example, "a#b")
        self.assertEqual(specs["TAG"].type, "int")

    def test_optional_marker(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)
        specs = parse_env_example("WORKERS=4 # type: int, optional\n")
        self.assertEqual(specs["WORKERS"].type, "int")
        self.assertFalse(specs["WORKERS"].required)

    def test_comments_and_blank_lines_ignored(self) -> None:
        self.assertEqual(parse_env_example("# only comments\n\n   # indented\n"), {})

    def test_malformed_line_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_env_example("A=1\nnot a pair\n")
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_env_example("1BAD=x\n")

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type 'float'"):
            parse_env_example("RATIO=0.5 # type: float\n")

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_does_not_leak_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_env_example('API_TOKEN="hunter2\n')
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_text_after_quoted_value_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unexpected text"):
            parse_env_example('A="x" y\n')

    def test_spec_repr_hides_example(self) -> None:
        specs = parse_env_example("DB_PASSWORD=hunter2\n")
        self.assertNotIn("hunter2", repr(specs["DB_PASSWORD"]))

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))


class TypeTests(unittest.TestCase):
    def test_int(self) -> None:
        self.assertTrue(matches_type("42", "int"))
        self.assertTrue(matches_type("-7", "int"))
        self.assertFalse(matches_type("4.2", "int"))
        self.assertFalse(matches_type("", "int"))

    def test_bool(self) -> None:
        for value in ("true", "False", "1", "0", "yes", "NO", "on", "off"):
            self.assertTrue(matches_type(value, "bool"), value)
        self.assertFalse(matches_type("maybe", "bool"))

    def test_url(self) -> None:
        self.assertTrue(matches_type("https://example.com/path", "url"))
        self.assertTrue(matches_type("postgres://db:5432/app", "url"))
        self.assertFalse(matches_type("example.com", "url"))
        self.assertFalse(matches_type("http://[bad", "url"))

    def test_secret_and_str(self) -> None:
        self.assertTrue(matches_type("hunter2", "secret"))
        self.assertFalse(matches_type("", "secret"))
        self.assertTrue(matches_type("", "str"))


class CheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = parse_env_example(EXAMPLE)

    def test_valid_config_has_no_diagnostics(self) -> None:
        self.assertEqual(check_env_contract(self.contract, VALID_ENV), [])
        self.assertEqual(format_report([]), "OK")

    def test_missing_required_key(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        self.assertEqual(
            check_env_contract(self.contract, env),
            [Diagnostic("PORT", "missing", "PORT is required but not set")],
        )

    def test_missing_optional_key_is_allowed(self) -> None:
        self.assertNotIn(
            "LOG_LEVEL", [d.key for d in check_env_contract(self.contract, VALID_ENV)]
        )

    def test_extra_undocumented_key(self) -> None:
        env = dict(VALID_ENV, UNKNOWN="1")
        self.assertEqual(
            check_env_contract(self.contract, env),
            [Diagnostic("UNKNOWN", "extra", "UNKNOWN is set but not documented")],
        )

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="eighty", DEBUG="maybe", SITE_URL="nowhere")
        diagnostics = check_env_contract(self.contract, env)
        self.assertEqual(
            [(d.key, d.kind) for d in diagnostics],
            [("DEBUG", "type_mismatch"), ("PORT", "type_mismatch"), ("SITE_URL", "type_mismatch")],
        )
        self.assertEqual(diagnostics[1].message, "PORT expected int, got 'eighty'")

    def test_output_is_sorted_and_deterministic(self) -> None:
        env = {"ZZZ": "1", "AAA": "2", "PORT": "x"}
        first = check_env_contract(self.contract, env)
        second = check_env_contract(self.contract, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        self.assertEqual([d.key for d in first], sorted(d.key for d in first))


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "CLIENT_SECRET", "AUTH_HEADER"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "APP_NAME", "SITE_URL"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_secret_annotated_value_is_masked(self) -> None:
        self.assertEqual(mask_value("SIGNING_SEED", "hunter2", "secret"), MASK)
        self.assertEqual(mask_value("SIGNING_SEED", "hunter2"), "'hunter2'")
        contract = parse_env_example("SIGNING_SEED= # type: secret\n")
        diagnostics = check_env_contract(contract, {"SIGNING_SEED": ""})
        self.assertEqual(diagnostics[0].message, f"SIGNING_SEED expected secret, got {MASK}")

    def test_sensitive_named_value_is_masked_on_type_mismatch(self) -> None:
        raw = "hunter2"
        contract = parse_env_example("API_TOKEN_TTL=60 # type: int\nSESSION_URL= # type: url\n")
        env = {"API_TOKEN_TTL": raw, "SESSION_URL": raw + "-url"}
        diagnostics = check_env_contract(contract, env)
        report = format_report(diagnostics)
        self.assertEqual(len(diagnostics), 2)
        self.assertNotIn(raw, report)
        self.assertNotIn(raw, repr(diagnostics))
        self.assertIn(MASK, report)

    def test_extra_sensitive_key_value_never_appears(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        diagnostics = check_env_contract({}, {"AWS_ACCESS_KEY_ID": raw})
        self.assertEqual([d.kind for d in diagnostics], ["extra"])
        self.assertNotIn(raw, format_report(diagnostics))
        self.assertNotIn(raw, repr(diagnostics))

    def test_full_report_never_contains_secret_values(self) -> None:
        contract = parse_env_example(EXAMPLE)
        env = dict(VALID_ENV, PORT="nope", EXTRA_SECRET="hunter2")
        report = format_report(check_env_contract(contract, env))
        self.assertNotIn("hunter2", report)
        self.assertIn("PORT expected int, got 'nope'", report)
        self.assertIn("extra: EXTRA_SECRET is set but not documented", report)


if __name__ == "__main__":
    unittest.main()
