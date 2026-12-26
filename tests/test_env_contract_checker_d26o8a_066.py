import textwrap
import unittest
from unittest import mock

from repo_ready.env_contract_checker_d26o8a_066 import (
    MASK,
    EnvContractFinding,
    EnvExampleParseError,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    APP_NAME=demo
    PORT=8000              # type: int
    DEBUG=false            # type: bool, optional
    export DATABASE_URL="postgres://localhost/app"  # type: url
    API_TOKEN=             # type: secret
    DB_PASSWORD='changeme' # type: int
    GREETING="hello # not a comment"
    """
)

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/app",
    "API_TOKEN": "hunter2",
    "DB_PASSWORD": "1234",
    "GREETING": "hi",
}


class ParseEnvExampleTest(unittest.TestCase):
    def test_parses_keys_in_order_with_types(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "DB_PASSWORD", "GREETING"],
        )
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["API_TOKEN"].type, "secret")
        self.assertEqual(specs["PORT"].lineno, 3)

    def test_values_quotes_and_inline_comments(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].default, "8000")
        self.assertEqual(specs["DATABASE_URL"].default, "postgres://localhost/app")
        self.assertEqual(specs["DB_PASSWORD"].default, "changeme")
        self.assertEqual(specs["GREETING"].default, "hello # not a comment")
        self.assertEqual(specs["API_TOKEN"].default, "")

    def test_bare_hash_without_whitespace_is_part_of_value(self) -> None:
        specs = parse_env_example("TAG=a#b # type: str\nEMPTY=#comment\n")
        self.assertEqual(specs["TAG"].default, "a#b")
        self.assertEqual(specs["EMPTY"].default, "")

    def test_double_quote_escapes(self) -> None:
        specs = parse_env_example('MSG="a\\"b\\nc"\nRAW=\'a\\nb\'\n')
        self.assertEqual(specs["MSG"].default, 'a"b\nc')
        self.assertEqual(specs["RAW"].default, "a\\nb")

    def test_optional_annotation(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertFalse(specs["DEBUG"].required)
        self.assertTrue(specs["PORT"].required)
        self.assertFalse(parse_env_example("X=1 # optional\n")["X"].required)

    def test_comments_and_blank_lines_ignored(self) -> None:
        self.assertEqual(parse_env_example("\n# only=comment\n   # indented\n\n"), {})

    def test_spec_repr_hides_default(self) -> None:
        specs = parse_env_example("API_TOKEN=hunter2 # type: secret\n")
        self.assertNotIn("hunter2", repr(specs["API_TOKEN"]))

    def test_malformed_lines_raise_with_line_number(self) -> None:
        cases = {
            "A=1\nnot an assignment\n": 2,
            "1BAD=x\n": 1,
            "A=1\nA=2\n": 2,
            'A="unterminated\n': 1,
            'A="x" trailing\n': 1,
            "A=1 # type: float\n": 1,
        }
        for text, lineno in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(EnvExampleParseError) as ctx:
                    parse_env_example(text)
                self.assertEqual(ctx.exception.lineno, lineno)
                self.assertIsInstance(ctx.exception, ValueError)


class CheckEnvContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_is_ok(self) -> None:
        report = check_env_contract(self.specs, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract: ok")

    def test_optional_key_may_be_missing(self) -> None:
        candidate = dict(VALID)
        del candidate["DEBUG"]
        self.assertTrue(check_env_contract(self.specs, candidate).ok)

    def test_missing_required_keys(self) -> None:
        candidate = dict(VALID)
        del candidate["PORT"]
        candidate["APP_NAME"] = ""
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            report.findings,
            (
                EnvContractFinding("APP_NAME", "missing", "APP_NAME is required but not set"),
                EnvContractFinding("PORT", "missing", "PORT is required but not set"),
            ),
        )
        self.assertFalse(report.ok)

    def test_extra_undocumented_keys(self) -> None:
        candidate = dict(VALID, ZZZ="1", AAA="2")
        report = check_env_contract(self.specs, candidate)
        self.assertEqual([(f.key, f.kind) for f in report.findings], [("AAA", "extra"), ("ZZZ", "extra")])
        self.assertTrue(check_env_contract(self.specs, candidate, allow_extra=True).ok)

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost")
        report = check_env_contract(self.specs, candidate)
        self.assertEqual(
            [str(f) for f in report.findings],
            [
                "type_mismatch: DATABASE_URL expected url, got 'localhost'",
                "type_mismatch: DEBUG expected bool, got 'maybe'",
                "type_mismatch: PORT expected int, got 'eighty'",
            ],
        )

    def test_accepted_type_values(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for n, b in (("-3", "YES"), ("+7", "off"), ("0", "0")):
            with self.subTest(n=n, b=b):
                report = check_env_contract(specs, {"N": n, "B": b, "U": "redis://cache:6379/0"})
                self.assertTrue(report.ok)

    def test_findings_are_deterministic(self) -> None:
        candidate = {"ZZZ": "1", "PORT": "x", "AAA": "2"}
        first = check_env_contract(self.specs, candidate)
        second = check_env_contract(self.specs, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(first.findings, tuple(sorted(first.findings)))

    def test_defaults_to_os_environ(self) -> None:
        specs = parse_env_example("PORT=1 # type: int\n")
        with mock.patch.dict("os.environ", {"PORT": "nope"}, clear=True):
            report = check_env_contract(specs)
        self.assertEqual([f.kind for f in report.findings], ["type_mismatch"])

    def test_non_string_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, dict(VALID, PORT=8080))

    def test_render_lists_findings(self) -> None:
        report = check_env_contract(self.specs, dict(VALID, PORT="x", EXTRA="1"))
        self.assertEqual(
            report.render(),
            "env contract: 2 problem(s)\n"
            "- extra: EXTRA is not documented in .env.example\n"
            "- type_mismatch: PORT expected int, got 'x'",
        )


class SecretMaskingTest(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "GITHUB_TOKEN", "CLIENT_SECRET", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY", "KEYBOARD_LAYOUT", "APP_NAME"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_named_value_masked_in_type_mismatch(self) -> None:
        specs = parse_env_example(EXAMPLE)
        raw = "pa" + "ss-" + "word-9"
        report = check_env_contract(specs, dict(VALID, DB_PASSWORD=raw))
        self.assertEqual(
            [str(f) for f in report.findings],
            [f"type_mismatch: DB_PASSWORD expected int, got {MASK}"],
        )
        self.assertNotIn(raw, report.render())
        self.assertNotIn(raw, repr(report))

    def test_secret_annotation_marks_any_name_sensitive(self) -> None:
        self.assertTrue(EnvVarSpec("UPSTREAM", "secret").sensitive)
        self.assertTrue(EnvVarSpec("DB_PASSWORD", "int").sensitive)
        self.assertFalse(EnvVarSpec("UPSTREAM", "url").sensitive)

    def test_non_sensitive_value_is_shown(self) -> None:
        specs = {"UPSTREAM": EnvVarSpec("UPSTREAM", "url")}
        report = check_env_contract(specs, {"UPSTREAM": "hunter2"})
        self.assertIn("'hunter2'", report.render())

    def test_extra_key_values_never_rendered(self) -> None:
        raw = "hun" + "ter2"
        report = check_env_contract({}, {"MY_TOKEN": raw, "PLAIN": raw})
        self.assertEqual(len(report.findings), 2)
        self.assertNotIn(raw, report.render())
        self.assertNotIn(raw, repr(report))

    def test_no_raw_value_in_any_output(self) -> None:
        raw = "s3cr3t-" + "value"
        specs = parse_env_example(
            "SESSION_SECRET=x # type: int\nWEBHOOK=x # type: secret\nAUTH_URL=x # type: url\n"
        )
        candidate = {"SESSION_SECRET": raw, "WEBHOOK": raw, "AUTH_URL": raw, "OTHER_KEY": raw}
        report = check_env_contract(specs, candidate)
        output = report.render() + repr(report) + "".join(str(f) for f in report.findings)
        self.assertNotIn(raw, output)
        self.assertIn(f"SESSION_SECRET expected int, got {MASK}", output)


if __name__ == "__main__":
    unittest.main()
