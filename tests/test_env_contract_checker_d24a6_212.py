import json
import unittest

from repo_ready.env_contract_checker_d24a6_212 import (
    EXTRA_KEY,
    KINDS,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvContractReport,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service settings
PORT=8080 # type: int
DEBUG=false # type: bool

export API_URL="https://api.example.com/v1#top" # type: url
SESSION=changeme # type: secret
DB_PASSWORD='example pass'
APP_NAME=demo
WORKERS=2 # type: int, optional
"""

VALID = {
    "PORT": "9000",
    "DEBUG": "True",
    "API_URL": "http://localhost:3000",
    "SESSION": "s3ss10n-raw",
    "DB_PASSWORD": "hunter2-raw",
    "APP_NAME": "",
}


def pairs(report: EnvContractReport) -> list[tuple[str, str]]:
    return [(finding.kind, finding.key) for finding in report.findings]


def all_output(report: EnvContractReport) -> str:
    return "\n".join([report.render(), repr(report), str(report), json.dumps(report.to_dict())])


class TestParse(unittest.TestCase):
    def test_full_example(self) -> None:
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            [(e.name, e.value, e.type, e.required, e.line) for e in entries],
            [
                ("PORT", "8080", "int", True, 2),
                ("DEBUG", "false", "bool", True, 3),
                ("API_URL", "https://api.example.com/v1#top", "url", True, 5),
                ("SESSION", "changeme", "secret", True, 6),
                ("DB_PASSWORD", "example pass", "string", True, 7),
                ("APP_NAME", "demo", "string", True, 8),
                ("WORKERS", "2", "int", False, 9),
            ],
        )

    def test_values_and_comments(self) -> None:
        cases = {
            "A=": ("", "string"),
            "A= # type: int": ("", "int"),
            "A=# type: int": ("", "int"),
            "A = b c  # note": ("b c", "string"),
            "A=http://h/#top": ("http://h/#top", "string"),
            "A=x # Type: URL": ("x", "url"),
            "A=x # the signing value, type: secret": ("x", "secret"),
            "A=x # content type for replies": ("x", "string"),
            'A="x # type: int"': ("x # type: int", "string"),
            "A='x # y' # type: secret": ("x # y", "secret"),
            r'A="q\"\\\n\$\d"': ('q"\\\n$\\d', "string"),
            r"A='q\n'": (r"q\n", "string"),
            "A=it's": ("it's", "string"),
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                (entry,) = parse_env_example(line)
                self.assertEqual((entry.value, entry.type), expected)

    def test_optional_marker(self) -> None:
        cases = {
            "A=1 # optional": False,
            "A=1 # type: int optional": False,
            "A=1 # optional, type: int": False,
            "A=1 # this is not optional": True,
            "A=1": True,
        }
        for line, required in cases.items():
            with self.subTest(line=line):
                self.assertIs(parse_env_example(line)[0].required, required)

    def test_empty_comment_only_bom_and_crlf(self) -> None:
        self.assertEqual(parse_env_example(""), ())
        self.assertEqual(parse_env_example("# type: int\n  # A=1\n"), ())
        entries = parse_env_example("\ufeffA=1 # type: int\r\nB=2\r\n")
        self.assertEqual([(e.name, e.value, e.type, e.line) for e in entries], [("A", "1", "int", 1), ("B", "2", "string", 2)])

    def test_errors_name_the_line_without_quoting_it(self) -> None:
        for line in (
            "raw-leak",
            "1A=raw-leak",
            'A="raw-leak',
            "A='raw-leak' trailing",
            "A=x # type: raw-leak",
            "A=x # type: int|bool raw-leak",
            "OK=raw-leak",
        ):
            with self.subTest(line=line):
                with self.assertRaises(EnvExampleError) as caught:
                    parse_env_example(f"OK=1\n{line}\n")
                self.assertEqual(caught.exception.line, 2)
                self.assertIn("line 2", str(caught.exception))
                self.assertNotIn("raw-leak", str(caught.exception))

    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestValidate(unittest.TestCase):
    def test_valid_config(self) -> None:
        for candidate in (VALID, {**VALID, "WORKERS": "4"}):
            report = check_env_contract(EXAMPLE, candidate)
            self.assertTrue(report.ok)
            self.assertEqual(report.findings, ())
            self.assertEqual(report.to_dict(), {"ok": True, "findings": []})
            self.assertEqual(report.render(), "environment matches .env.example")

    def test_missing_required_keys(self) -> None:
        report = check_env_contract(EXAMPLE, {k: v for k, v in VALID.items() if k not in ("PORT", "APP_NAME")})
        self.assertFalse(report.ok)
        self.assertEqual(pairs(report), [(MISSING_KEY, "APP_NAME"), (MISSING_KEY, "PORT")])
        self.assertEqual(report.findings[1].line, 2)
        self.assertEqual(report.findings[1].message, "'PORT' is required but not set")

    def test_extra_keys(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "ZED": "zed-raw", "port": "1"})
        self.assertEqual(pairs(report), [(EXTRA_KEY, "ZED"), (EXTRA_KEY, "port")])
        self.assertEqual(report.findings[0].line, 0)
        self.assertEqual(report.findings[0].message, "'ZED' is set but not documented in .env.example")
        self.assertNotIn("zed-raw", all_output(report))

    def test_type_mismatch_message(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "PORT": "http"})
        self.assertEqual(pairs(report), [(TYPE_MISMATCH, "PORT")])
        self.assertEqual(report.render(), "type_mismatch: 'PORT' must be of type int, got 'http'")

    def test_optional_key_is_still_type_checked(self) -> None:
        self.assertEqual(pairs(check_env_contract(EXAMPLE, {**VALID, "WORKERS": "many"})), [(TYPE_MISMATCH, "WORKERS")])

    def test_type_rules(self) -> None:
        cases = {
            "int": (("0", "-5", "+7"), ("", "1.5", "0x10", " 1", "1_000", "\u0661", "1\n")),
            "bool": (("true", "FALSE", "1", "0", "yes", "No", "on", "off"), ("", "2", "maybe")),
            "url": (
                ("https://example.com", "redis://localhost:6379/0", "postgres://u:p@db/app"),
                ("", "example.com", "/path", "http://", "http://[bad", "http://h:port", "http://a b", "mailto:x"),
            ),
            "secret": (("anything",), ("",)),
        }
        for var_type, (good, bad) in cases.items():
            for value in good:
                with self.subTest(type=var_type, value=value):
                    self.assertTrue(check_env_contract(f"X= # type: {var_type}", {"X": value}).ok)
            for value in bad:
                with self.subTest(type=var_type, value=value):
                    report = check_env_contract(f"X= # type: {var_type}", {"X": value})
                    self.assertEqual(pairs(report), [(TYPE_MISMATCH, "X")])

    def test_order_does_not_depend_on_input_order(self) -> None:
        candidate = {"Z": "1", "PORT": "x", "B": "2", "DEBUG": "x"}
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(first.render(), second.render())
        self.assertEqual(
            pairs(first),
            [
                (MISSING_KEY, "API_URL"),
                (MISSING_KEY, "APP_NAME"),
                (MISSING_KEY, "DB_PASSWORD"),
                (MISSING_KEY, "SESSION"),
                (EXTRA_KEY, "B"),
                (EXTRA_KEY, "Z"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )
        self.assertEqual(KINDS, (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH))

    def test_bad_candidate_raises_without_leaking(self) -> None:
        for candidate in ([("A", "1")], {1: "raw-leak"}, {"TOKEN": ["raw-leak"]}, {"TOKEN": None}):
            with self.subTest(candidate=candidate):
                with self.assertRaises(TypeError) as caught:
                    check_env_contract("", candidate)  # type: ignore[arg-type]
                self.assertNotIn("raw-leak", str(caught.exception))


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in (
            "DB_PASSWORD",
            "API_KEY",
            "apiKey",
            "GITHUB_TOKEN",
            "PGPASS",
            "KEY2",
            "CLIENT_SECRET",
            "auth",
            "SENTRY_DSN",
            "DB_PW",
            "AWS_CRED",
            "OAUTH",
            "AUTHORIZATION",
            "BEARER",
            "COOKIES",
        ):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "API_URL", "AUTHOR", "KEYBOARD", "SPINNER", ""):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_named_mismatch_is_masked(self) -> None:
        for var_type in ("int", "bool", "url"):
            with self.subTest(type=var_type):
                report = check_env_contract(f"API_TOKEN= # type: {var_type}", {"API_TOKEN": "raw-leak"})
                self.assertEqual(report.findings[0].message, f"'API_TOKEN' must be of type {var_type}, got {MASK}")
                self.assertNotIn("raw-leak", all_output(report))

    def test_secret_annotated_mismatch_is_masked(self) -> None:
        report = check_env_contract("SESSION=x # type: secret", {"SESSION": ""})
        self.assertEqual(report.findings[0].message, f"'SESSION' must be of type secret, got {MASK}")

    def test_no_secret_in_any_output(self) -> None:
        candidate = {**VALID, "PORT": "bad", "EXTRA_SECRET": "extra-raw"}
        output = all_output(check_env_contract(EXAMPLE, candidate))
        for raw in ("s3ss10n-raw", "hunter2-raw", "extra-raw", "changeme", "example pass"):
            self.assertNotIn(raw, output)
        self.assertIn("'bad'", output)

    def test_secret_copied_into_another_key_is_masked(self) -> None:
        for raw in ("s3ss10n-raw", "x hunter2-raw", "extra-raw", "changeme"):
            with self.subTest(raw=raw):
                report = check_env_contract(EXAMPLE, {**VALID, "EXTRA_SECRET": "extra-raw", "PORT": raw})
                self.assertIn(f"'PORT' must be of type int, got {MASK}", report.render())
                self.assertNotIn(raw, all_output(report))

    def test_embedded_credentials_are_masked(self) -> None:
        for raw in ("postgres://user:pw-raw@", "user:pw-raw@host"):
            with self.subTest(raw=raw):
                report = check_env_contract("DATABASE_URL= # type: url", {"DATABASE_URL": raw})
                self.assertEqual(pairs(report), [(TYPE_MISMATCH, "DATABASE_URL")])
                self.assertNotIn("pw-raw", all_output(report))

    def test_entry_repr_omits_the_value(self) -> None:
        output = repr(parse_env_example("SESSION=raw-leak # type: secret\nAPI_KEY=raw-leak"))
        self.assertIn("SESSION", output)
        self.assertNotIn("raw-leak", output)


if __name__ == "__main__":
    unittest.main()
