import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d26o7c_042 import (
    MASK,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    mask_value,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME=demo
    export PORT=8080  # type: int
    DEBUG="false"  # type: bool, optional
    DATABASE_URL='postgres://localhost/app'  # type: url
    SESSION_SIGNING=changeme  # type: secret

    API_TOKEN=  # issued by the provider
    """
)

VALID_ENV = {
    "APP_NAME": "prod",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SESSION_SIGNING": "hunter2",
    "API_TOKEN": "tok-" + "abc123",
}


class ParseTests(unittest.TestCase):
    def test_parses_keys_in_order_with_types_and_required_flags(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "SESSION_SIGNING", "API_TOKEN"],
        )
        self.assertIsNone(specs["APP_NAME"].type)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["SESSION_SIGNING"].type, "secret")
        self.assertFalse(specs["DEBUG"].required)
        self.assertTrue(specs["PORT"].required)
        self.assertEqual(specs["PORT"].line, 3)

    def test_quoted_and_unquoted_values(self) -> None:
        specs = parse_env_example(
            textwrap.dedent(
                """\
                A="hello # not a comment"  # type: secret
                B='raw \\n'
                C="line\\nbreak \\"q\\""
                D=plain value # trailing
                E=#hash
                F=a#b
                """
            )
        )
        self.assertEqual(specs["A"].example, "hello # not a comment")
        self.assertEqual(specs["A"].type, "secret")
        self.assertEqual(specs["B"].example, "raw \\n")
        self.assertEqual(specs["C"].example, 'line\nbreak "q"')
        self.assertEqual(specs["D"].example, "plain value")
        self.assertEqual(specs["E"].example, "")
        self.assertEqual(specs["F"].example, "a#b")

    def test_comments_and_blank_lines_ignored(self) -> None:
        specs = parse_env_example("# KEY=1\n\n   # indented comment\nKEY=2\n")
        self.assertEqual(list(specs), ["KEY"])
        self.assertEqual(specs["KEY"].example, "2")

    def test_malformed_lines_raise_without_leaking_values(self) -> None:
        cases = {
            "no equals sign": "JUSTTEXT\n",
            "bad key": "1BAD=x\n",
            "unterminated": 'A="hunter2\n',
            "text after quote": 'A="hunter2" junk\n',
            "unsupported type": "A=1  # type: float\n",
            "duplicate": "A=1\nA=2\n",
        }
        for label, text in cases.items():
            with self.subTest(label), self.assertRaises(ValueError) as ctx:
                parse_env_example(text)
            self.assertNotIn("hunter2", str(ctx.exception))
            self.assertIn("line", str(ctx.exception))

    def test_load_env_example_reads_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))

    def test_spec_repr_hides_example_value(self) -> None:
        spec = parse_env_example("DB_PASSWORD=hunter2  # type: secret\n")["DB_PASSWORD"]
        self.assertNotIn("hunter2", repr(spec))


class CheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_passes(self) -> None:
        report = check_env_contract(self.specs, VALID_ENV)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.render(), "OK: 6 documented key(s) satisfied")

    def test_optional_key_may_be_absent_or_empty(self) -> None:
        env = dict(VALID_ENV)
        del env["DEBUG"]
        self.assertTrue(check_env_contract(self.specs, env).ok)
        env["DEBUG"] = ""
        self.assertTrue(check_env_contract(self.specs, env).ok)

    def test_missing_required_keys(self) -> None:
        env = dict(VALID_ENV)
        del env["PORT"]
        env["APP_NAME"] = ""
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(i.kind, i.key, i.message) for i in report.issues],
            [
                ("missing", "APP_NAME", "required key is empty"),
                ("missing", "PORT", "required key is not set"),
            ],
        )
        self.assertFalse(report.ok)

    def test_extra_undocumented_keys(self) -> None:
        env = dict(VALID_ENV, ZETA="1", ALPHA_PASSWORD="hunter2")
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(i.kind, i.key) for i in report.issues],
            [("extra", "ALPHA_PASSWORD"), ("extra", "ZETA")],
        )
        self.assertNotIn("hunter2", report.render())

    def test_type_mismatches(self) -> None:
        env = dict(VALID_ENV, PORT="80a", DEBUG="maybe", DATABASE_URL="localhost")
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [i.render() for i in report.issues],
            [
                "type_mismatch: DATABASE_URL: expected url, got 'localhost'",
                "type_mismatch: DEBUG: expected bool, got 'maybe'",
                "type_mismatch: PORT: expected int, got '80a'",
            ],
        )

    def test_type_values_accepted(self) -> None:
        specs = parse_env_example("N=1  # type: int\nB=1  # type: bool\nU=x  # type: url\n")
        for env in (
            {"N": "-42", "B": "TRUE", "U": "https://example.com/path"},
            {"N": "+7", "B": "off", "U": "redis://cache:6379/0"},
        ):
            with self.subTest(env=env):
                self.assertTrue(check_env_contract(specs, env).ok)

    def test_report_is_deterministic_and_sorted(self) -> None:
        env = {"ZZZ": "1", "PORT": "x", "AAA": "1"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        keys = [(i.key, i.kind) for i in first.issues]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(first.render().endswith(f"FAILED: {len(first.issues)} issue(s)"))


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "SENTRY_DSN"):
            with self.subTest(name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "KEYBOARD_LAYOUT", "MONKEY", "TOKENIZER_PATH"):
            with self.subTest(name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("hunter2", True), MASK)
        self.assertEqual(mask_value("8080", False), "'8080'")

    def test_sensitive_named_value_masked_in_type_mismatch(self) -> None:
        raw = "sk-" + "live" + "0" * 8
        specs = parse_env_example("SMTP_PASSWORD=  # type: int\n")
        report = check_env_contract(specs, {"SMTP_PASSWORD": raw})
        self.assertEqual(
            report.render().splitlines()[0],
            f"type_mismatch: SMTP_PASSWORD: expected int, got {MASK}",
        )
        self.assertNotIn(raw, report.render())
        self.assertNotIn(raw, repr(report))

    def test_secret_annotated_value_masked(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("SIGNING=  # type: secret\nPORT=1  # type: int\n")
        self.assertTrue(specs["SIGNING"].is_sensitive)
        report = check_env_contract(specs, {"SIGNING": raw, "PORT": "nope", "EXTRA": raw})
        output = report.render() + repr(report)
        self.assertNotIn(raw, output)
        self.assertIn("got 'nope'", output)

    def test_no_raw_secret_in_any_diagnostic(self) -> None:
        raw = "hunter2-" + "x" * 6
        specs = parse_env_example(EXAMPLE)
        env = {
            "PORT": raw,
            "SESSION_SIGNING": raw,
            "API_TOKEN": raw,
            "UNDOCUMENTED_SECRET": raw,
        }
        specs = dict(specs, PORT=parse_env_example("PORT=1  # type: secret\n")["PORT"])
        report = check_env_contract(specs, env)
        self.assertFalse(report.ok)
        for issue in report.issues:
            self.assertNotIn(raw, issue.render())
            self.assertNotIn(raw, repr(issue))
        self.assertNotIn(raw, report.render())


if __name__ == "__main__":
    unittest.main()
