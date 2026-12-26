import json
import unittest
from dataclasses import FrozenInstanceError

from repo_ready import env_contract_checker_d26o8a_018 as checker
from repo_ready.env_contract_checker_d26o8a_018 import (
    KINDS,
    MASK,
    TYPES,
    EnvContractFinding,
    EnvContractReport,
    EnvExampleError,
    EnvKeySpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
APP_NAME="Repo Ready"  # shown in the UI
export PORT=8000 # type: int
DEBUG=false # type: bool, optional

HOMEPAGE='https://example.com/#top' # type: url
SIGNING=change-me # type: secret
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "on",
    "HOMEPAGE": "https://example.org",
    "SIGNING": "s3cr3t-signing-value",
}

RAW = "hunter2-raw-value"


def pairs(report: EnvContractReport) -> list[tuple[str, str]]:
    return [(finding.kind, finding.key) for finding in report.findings]


def all_output(report: EnvContractReport) -> str:
    """Every way a report can be printed, joined."""
    return "\n".join([report.render(), json.dumps(report.to_dict()), repr(report), str(report)])


def only_spec(line: str) -> EnvKeySpec:
    (spec,) = parse_env_example(line)
    return spec


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_constants(self) -> None:
        self.assertEqual(TYPES, ("int", "bool", "url", "secret"))
        self.assertEqual(KINDS, ("missing_key", "extra_key", "type_mismatch"))

    def test_records_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            only_spec("A=1").key = "B"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            check_env_contract("", {}).findings = ()  # type: ignore[misc]


class TestParsing(unittest.TestCase):
    def test_full_template(self) -> None:
        self.assertEqual(
            parse_env_example(EXAMPLE),
            (
                EnvKeySpec("APP_NAME", "str", True, 2, "Repo Ready"),
                EnvKeySpec("PORT", "int", True, 3, "8000"),
                EnvKeySpec("DEBUG", "bool", False, 4, "false"),
                EnvKeySpec("HOMEPAGE", "url", True, 6, "https://example.com/#top"),
                EnvKeySpec("SIGNING", "secret", True, 7, "change-me"),
            ),
        )

    def test_no_keys(self) -> None:
        for text in ["", "\n\n", "# only a comment\n   # type: int\n"]:
            with self.subTest(text=text):
                self.assertEqual(parse_env_example(text), ())

    def test_values(self) -> None:
        for line, expected in [
            ("A=", ""),
            ("A= # note", ""),
            ("A=# note", ""),
            ("A=x#y", "x#y"),
            ("A = two words  # note", "two words"),
            ("A=b=c", "b=c"),
            ("A=''", ""),
            ("A=\"x # y\"", "x # y"),
            ("A='x \" y'# note", 'x " y'),
            (r"A='raw\n'", r"raw\n"),
            (r'A="a\nb\t\"q\" \\ \$ \z"', 'a\nb\t"q" \\ $ \\z'),
            ("A=caf\u00e9 \u2603", "caf\u00e9 \u2603"),
            ("A=x\u2028y", "x\u2028y"),
        ]:
            with self.subTest(line=line):
                self.assertEqual(only_spec(line).example, expected)

    def test_annotations(self) -> None:
        for line, expected in [
            ("A=1", ("str", True)),
            ("A=1 # the content type: json", ("str", True)),
            ("A=1 # this is optional reading", ("str", True)),
            ("A=1 # optional", ("str", False)),
            ("A=1 #type:int", ("int", True)),
            ("A=# type: secret", ("secret", True)),
            ("A='1'  # Type: INT the listening port", ("int", True)),
            ("A=1 # listening port # type: int", ("int", True)),
            ("A=1 # optional, type: bool", ("bool", False)),
            ("A='x # type: int'", ("str", True)),
        ]:
            with self.subTest(line=line):
                spec = only_spec(line)
                self.assertEqual((spec.type, spec.required), expected)

    def test_bom_and_line_endings(self) -> None:
        specs = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\nB=2\rC=3\n")
        self.assertEqual([(s.key, s.line, s.example) for s in specs], [("A", 1, "1"), ("B", 2, "2"), ("C", 3, "3")])

    def test_errors_name_the_line_but_not_its_content(self) -> None:
        for line, reason in [
            (RAW, "not a KEY=VALUE"),
            (f"1BAD={RAW}", "not a KEY=VALUE"),
            (f"={RAW}", "not a KEY=VALUE"),
            (f'A="{RAW}', "unterminated quote"),
            (f"A='{RAW}' trailing", "after the closing quote"),
            (f'A="{RAW}\\"', "unterminated quote"),
            (f"OK={RAW}", "duplicate key 'OK', first defined on line 1"),
            (f"A={RAW} # type: float", "expected one of int, bool, url, secret"),
            (f"A={RAW} # type: int|bool", "unknown type annotation"),
            (f"A={RAW} # type:", "unknown type annotation"),
            (f"A={RAW} # type: int # type: secret", "more than one type annotation"),
            (f"A={RAW}# type: secret", "separated from the value"),
        ]:
            with self.subTest(line=line):
                with self.assertRaises(EnvExampleError) as caught:
                    parse_env_example(f"OK=1\n{line}\n")
                self.assertEqual(caught.exception.line, 2)
                self.assertTrue(str(caught.exception).startswith("line 2: "))
                self.assertIn(reason, str(caught.exception))
                self.assertNotIn(RAW, str(caught.exception))

    def test_error_is_a_value_error(self) -> None:
        with self.assertRaises(ValueError):
            check_env_contract("nonsense", {})

    def test_text_must_be_a_string(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be a string, got bytes"):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestContract(unittest.TestCase):
    def test_valid_environment(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual(report.render(), "env contract: PASS (0 findings)")
        self.assertEqual(report.to_dict(), {"ok": True, "findings": []})

    def test_empty_contract_and_environment(self) -> None:
        self.assertTrue(check_env_contract("", {}).ok)

    def test_missing_required_key(self) -> None:
        report = check_env_contract("A=1\nPORT=80 # type: int\n", {"A": ""})
        self.assertEqual(
            report.findings,
            (EnvContractFinding("missing_key", "PORT", 2, "'PORT' is required (line 2) but not set"),),
        )
        self.assertFalse(report.ok)

    def test_optional_key_may_be_absent_or_empty_but_not_invalid(self) -> None:
        example = "DEBUG=0 # type: bool, optional"
        self.assertTrue(check_env_contract(example, {}).ok)
        self.assertTrue(check_env_contract(example, {"DEBUG": ""}).ok)
        self.assertEqual(pairs(check_env_contract(example, {"DEBUG": "maybe"})), [("type_mismatch", "DEBUG")])

    def test_extra_key_is_reported_without_its_value(self) -> None:
        report = check_env_contract("", {"HARMLESS": RAW})
        self.assertEqual(
            report.findings,
            (EnvContractFinding("extra_key", "HARMLESS", 0, "'HARMLESS' is set but not documented in .env.example"),),
        )
        self.assertNotIn(RAW, all_output(report))

    def test_keys_are_case_sensitive(self) -> None:
        self.assertEqual(pairs(check_env_contract("A=1", {"a": "1"})), [("missing_key", "A"), ("extra_key", "a")])

    def test_key_cannot_forge_report_lines(self) -> None:
        self.assertEqual(len(check_env_contract("", {"X\n[fake] line": "1"}).render().split("\n")), 2)

    def test_type_mismatch_shows_plain_value(self) -> None:
        report = check_env_contract("PORT=80 # type: int", {"PORT": "eighty"})
        self.assertEqual(
            report.render(),
            "env contract: FAIL (1 findings)\n[type_mismatch] 'PORT' (line 1) expected int, got 'eighty'",
        )

    def test_order_independent_and_sorted(self) -> None:
        lines = ["B=1", "N=1 # type: int", "A=1", "F=1 # type: bool"]
        environment = {"Z": "1", "N": "x", "Y": "1", "F": "x"}
        report = check_env_contract("\n".join(lines), environment)
        self.assertEqual(
            pairs(report),
            [
                ("missing_key", "A"),
                ("missing_key", "B"),
                ("extra_key", "Y"),
                ("extra_key", "Z"),
                ("type_mismatch", "F"),
                ("type_mismatch", "N"),
            ],
        )
        shuffled = check_env_contract("\n".join(reversed(lines)), dict(reversed(environment.items())))
        self.assertEqual(pairs(shuffled), pairs(report))
        self.assertEqual(check_env_contract("\n".join(lines), dict(reversed(environment.items()))), report)

    def test_environment_must_map_strings_to_strings(self) -> None:
        for environment, message in [
            ([("A", "1")], "must be a mapping, got list"),
            (None, "must be a mapping, got NoneType"),
            ({1: "x"}, "keys must be strings, got int"),
            ({"PORT": 8000}, "value of 'PORT' must be a string, got int"),
            ({"TOKEN": RAW.encode()}, "value of 'TOKEN' must be a string, got bytes"),
        ]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(TypeError, message) as caught:
                    check_env_contract("", environment)  # type: ignore[arg-type]
                self.assertNotIn(RAW, str(caught.exception))


class TestTypes(unittest.TestCase):
    def matches(self, type_name: str, value: str) -> bool:
        return check_env_contract(f"V= # type: {type_name}", {"V": value}).ok

    def test_valid_values(self) -> None:
        for type_name, value in [
            ("int", "0"),
            ("int", "-42"),
            ("int", "+7"),
            ("int", "9" * 5000),
            ("bool", "true"),
            ("bool", "No"),
            ("bool", "1"),
            ("url", "https://example.com:8443/x?y=1#z"),
            ("url", "postgres://user:pw@db/app"),
            ("url", "http://[::1]:80/"),
            ("url", "mongodb://h1:27017,h2:27017/app"),
            ("url", "sqlite:///data.db"),
            ("url", "sqlite+aiosqlite:///data.db"),
            ("secret", "x"),
        ]:
            with self.subTest(type_name=type_name, value=value[:40]):
                self.assertTrue(self.matches(type_name, value))

    def test_invalid_values(self) -> None:
        for type_name, value in [
            ("int", ""),
            ("int", "4.2"),
            ("int", " 1"),
            ("int", "1\n"),
            ("int", "1_000"),
            ("int", "\u0661"),
            ("bool", ""),
            ("bool", "2"),
            ("bool", "maybe"),
            ("url", ""),
            ("url", "localhost:80"),
            ("url", "mailto:a@example.com"),
            ("url", "://example.com"),
            ("url", "http://"),
            ("url", "http:///path"),
            ("url", "http://:80"),
            ("url", "http://exa mple.com"),
            ("url", "http://example.com:port"),
            ("url", "http://example.com:99999"),
            ("url", "http://[::1"),
            ("url", "file:///"),
            ("secret", ""),
            ("secret", "  "),
        ]:
            with self.subTest(type_name=type_name, value=value):
                self.assertFalse(self.matches(type_name, value))


class TestMasking(unittest.TestCase):
    def assert_masked(self, example: str, environment: dict[str, str], raw: str = RAW) -> None:
        report = check_env_contract(example, environment)
        self.assertFalse(report.ok)
        self.assertNotIn(raw, all_output(report))
        self.assertIn(f"got {MASK}", report.render())

    def test_sensitive_names(self) -> None:
        for name in [
            "DB_PASSWORD",
            "PGPASS2",
            "SMTP_PASS",
            "DB_PWD",
            "API_KEY",
            "STRIPE_KEYS",
            "SSHKEY",
            "apiKey",
            "APIKey",
            "accessToken",
            "GITHUB_TOKEN",
            "client-secret",
            "AWS_CREDENTIALS",
            "BASIC_AUTH",
            "SENTRY_DSN",
            "DB_CONNECTION_STRING",
        ]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_ordinary_names(self) -> None:
        for name in ["", "PORT", "DEBUG", "AUTHOR", "KEYBOARD", "PASSENGERS", "DATABASE_URL", "42"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_name_with_type_mismatch(self) -> None:
        for type_name in ("int", "bool", "url"):
            with self.subTest(type_name=type_name):
                self.assert_masked(f"API_KEY= # type: {type_name}", {"API_KEY": RAW})

    def test_secret_annotation_without_sensitive_name(self) -> None:
        self.assert_masked("SIGNING= # type: secret", {"SIGNING": " \t "}, raw=repr(" \t "))

    def test_secret_reused_under_plain_key(self) -> None:
        example = "PORT=1 # type: int\nSIGNING= # type: secret\nAPI_KEY=\n"
        for source in ({"SIGNING": RAW, "API_KEY": "k"}, {"SIGNING": "s", "API_KEY": f"{RAW}\n"}):
            with self.subTest(source=source):
                self.assert_masked(example, {"PORT": f"<{RAW}>", **source})

    def test_undocumented_secret_reused_under_plain_key(self) -> None:
        self.assert_masked("PORT=1 # type: int", {"PORT": RAW, "OLD_TOKEN": RAW})

    def test_empty_secret_does_not_mask_plain_values(self) -> None:
        report = check_env_contract("PORT=1 # type: int\nTOKEN=", {"PORT": "x", "TOKEN": ""})
        self.assertIn("got 'x'", report.render())

    def test_url_credentials_under_plain_key(self) -> None:
        self.assert_masked("DATABASE_URL= # type: url", {"DATABASE_URL": f"postgres://app:{RAW}@db:bad/app"})

    def test_mask_does_not_reveal_length(self) -> None:
        example = "TOKEN= # type: int"
        self.assertEqual(check_env_contract(example, {"TOKEN": "x"}), check_env_contract(example, {"TOKEN": "x" * 9999}))

    def test_spec_repr_hides_example_value(self) -> None:
        spec = only_spec(f"SIGNING={RAW} # type: secret")
        self.assertEqual(spec.example, RAW)
        self.assertNotIn(RAW, repr(spec))


if __name__ == "__main__":
    unittest.main()
