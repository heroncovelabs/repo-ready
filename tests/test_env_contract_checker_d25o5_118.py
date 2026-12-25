import json
import unittest
from dataclasses import FrozenInstanceError

from repo_ready import env_contract_checker_d25o5_118 as checker
from repo_ready.env_contract_checker_d25o5_118 import (
    ANNOTATION_TYPES,
    EXTRA_KEY,
    KINDS,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvContractFinding,
    EnvContractReport,
    EnvExampleParseError,
    EnvVarSpec,
    check_env_contract,
    describe_value,
    is_sensitive_name,
    parse_env_example,
    validate_environment,
)

EXAMPLE = """\
# Service configuration

PORT=8000                      # type: int
export DEBUG="false"           # type: bool, optional
BASE_URL='https://example.com' # type: url
API_KEY=                       # type: secret # issued by the platform team
APP_NAME="Repo Ready"          # shown in the UI
"""

VALID = {
    "PORT": "9000",
    "DEBUG": "true",
    "BASE_URL": "https://svc.example.com:8443/api",
    "API_KEY": "sk-live-abc123",
    "APP_NAME": "Demo",
}


def pairs(report: EnvContractReport) -> list[tuple[str, str]]:
    return [(finding.kind, finding.name) for finding in report.findings]


def all_output(report: EnvContractReport) -> str:
    return "\n".join([report.render(), json.dumps(report.to_dict(), ensure_ascii=False), repr(report), str(report)])


def single(line: str) -> EnvVarSpec:
    (spec,) = parse_env_example(line)
    return spec


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_constants(self) -> None:
        self.assertEqual(ANNOTATION_TYPES, ("int", "bool", "url", "secret"))
        self.assertEqual(KINDS, (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH))


class TestParsing(unittest.TestCase):
    def test_full_template(self) -> None:
        self.assertEqual(
            parse_env_example(EXAMPLE),
            (
                EnvVarSpec("PORT", "int", True, "8000", 3),
                EnvVarSpec("DEBUG", "bool", False, "false", 4),
                EnvVarSpec("BASE_URL", "url", True, "https://example.com", 5),
                EnvVarSpec("API_KEY", "secret", True, "", 6),
                EnvVarSpec("APP_NAME", "string", True, "Repo Ready", 7),
            ),
        )

    def test_empty_and_comment_only_templates(self) -> None:
        for text in ("", "\n\n", "# only a comment\n   # type: int\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_env_example(text), ())

    def test_values(self) -> None:
        cases = {
            "A=": "",
            "A=plain": "plain",
            "A = spaced out  ": "spaced out",
            "A=x=y": "x=y",
            "A=no#comment": "no#comment",
            "A=value # comment": "value",
            "A=value\t# comment": "value",
            "A=# comment": "",
            "A=it's": "it's",
            "A=''": "",
            'A=""': "",
            "A='x # y'": "x # y",
            'A="x # y" # z': "x # y",
            'A="x"# z': "x",
            "A=' padded '": " padded ",
            r"A='raw \n'": r"raw \n",
            r'A="a\n\r\t\"\\\$b"': 'a\n\r\t"\\$b',
            r'A="keep \d"': r"keep \d",
            r'A="\\n"': r"\n",
            "A=héllo ✓": "héllo ✓",
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                self.assertEqual(single(line).example, expected)

    def test_annotations(self) -> None:
        cases = {
            "A=1 # type: int": ("int", True),
            "A=1 #type:int": ("int", True),
            "A=1 # TYPE : Bool": ("bool", True),
            "A=# type: url": ("url", True),
            "A='x' # type: secret": ("secret", True),
            "A=1 # type: int, optional": ("int", False),
            "A=1 # type: int optional": ("int", False),
            "A=1 # type: int # optional": ("int", False),
            "A=1 # listening port # type: int": ("int", True),
            "A=1 # type: int the listening port": ("int", True),
            "A=1 # Optional": ("string", False),
            "A=1 # optional features are listed here": ("string", True),
            "A=1 # blood type: unknown": ("string", True),
            "A='# type: int'": ("string", True),
            "A=1": ("string", True),
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                spec = single(line)
                self.assertEqual((spec.type, spec.required), expected)

    def test_bom_and_line_endings(self) -> None:
        specs = parse_env_example("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\nB=2\rC=3\nD='x\u2028y'")
        self.assertEqual([(spec.name, spec.line) for spec in specs], [("A", 1), ("B", 2), ("C", 3), ("D", 4)])
        self.assertEqual(specs[3].example, "x\u2028y")

    def test_large_quoted_value(self) -> None:
        value = "x" * 200_000
        self.assertEqual(single(f'A="{value}"').example, value)


class TestParseErrors(unittest.TestCase):
    def test_malformed_lines(self) -> None:
        cases = {
            "hunter2": "expected a KEY=VALUE assignment",
            "=hunter2": "expected a KEY=VALUE assignment",
            "1A=hunter2": "expected a KEY=VALUE assignment",
            "MY-KEY=hunter2": "expected a KEY=VALUE assignment",
            "A='hunter2": "unterminated quoted value",
            'A="hunter2': "unterminated quoted value",
            r'A="hunter2\"': "unterminated quoted value",
            "A='x' hunter2": "unexpected text after quoted value",
            "A=x # type: hunter2": "A has an unknown type annotation; expected one of int, bool, url, secret",
            "A=x # type:": "A has an unknown type annotation; expected one of int, bool, url, secret",
            "A=x # type: int # type: bool": "A has more than one type annotation",
            "OK=hunter2": "OK is already defined on line 1",
        }
        for line, reason in cases.items():
            with self.subTest(line=line):
                with self.assertRaises(EnvExampleParseError) as caught:
                    parse_env_example(f"OK=1\n{line}\n")
                self.assertEqual(caught.exception.line, 2)
                self.assertEqual(caught.exception.reason, reason)
                self.assertEqual(str(caught.exception), f"line 2: {reason}")
                self.assertNotIn("hunter2", str(caught.exception))

    def test_parse_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(EnvExampleParseError, ValueError))

    def test_non_string_template(self) -> None:
        for text in (None, b"A=1", 3):
            with self.subTest(text=text), self.assertRaisesRegex(TypeError, "template text must be a string"):
                parse_env_example(text)  # type: ignore[arg-type]


class TestValidConfigs(unittest.TestCase):
    def test_matching_environment(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report, EnvContractReport(5, ()))
        self.assertEqual(report.render(), "PASS: 5 documented, 0 finding(s)")
        self.assertEqual(report.to_dict(), {"ok": True, "documented": 5, "findings": []})

    def test_empty_contract_and_environment(self) -> None:
        self.assertEqual(check_env_contract("", {}), EnvContractReport(0, ()))

    def test_optional_variable_may_be_absent_or_empty(self) -> None:
        self.assertTrue(check_env_contract("DEBUG= # type: bool, optional", {}).ok)
        self.assertTrue(check_env_contract("DEBUG= # type: bool, optional", {"DEBUG": ""}).ok)

    def test_required_string_may_be_empty(self) -> None:
        self.assertTrue(check_env_contract("PREFIX=x", {"PREFIX": ""}).ok)

    def test_example_value_is_not_type_checked(self) -> None:
        self.assertTrue(check_env_contract("PORT=<port> # type: int", {"PORT": "1"}).ok)


class TestMissingAndExtra(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        report = check_env_contract("\nPORT=8000 # type: int", {})
        self.assertFalse(report.ok)
        self.assertEqual(
            report.findings,
            (EnvContractFinding(MISSING_KEY, "PORT", 2, "", "PORT is required (line 2) but not set"),),
        )

    def test_extra_key(self) -> None:
        report = check_env_contract("", {"NEW_FLAG": "raw-value"})
        self.assertEqual(
            report.findings,
            (EnvContractFinding(EXTRA_KEY, "NEW_FLAG", 0, "", "NEW_FLAG is set but not documented in .env.example"),),
        )
        self.assertNotIn("raw-value", all_output(report))

    def test_names_are_case_sensitive(self) -> None:
        report = check_env_contract("PORT=1", {"port": "1"})
        self.assertEqual(pairs(report), [(MISSING_KEY, "PORT"), (EXTRA_KEY, "port")])

    def test_ignored_extras(self) -> None:
        report = check_env_contract("A=1", {"A": "1", "PATH": "/bin", "B": "2"}, ignored_extras=["PATH", "UNUSED"])
        self.assertEqual(pairs(report), [(EXTRA_KEY, "B")])

    def test_ignored_extras_do_not_hide_documented_problems(self) -> None:
        report = check_env_contract("PORT=1 # type: int", {"PORT": "x"}, ignored_extras=["PORT"])
        self.assertEqual(pairs(report), [(TYPE_MISMATCH, "PORT")])

    def test_unusual_extra_name_is_escaped(self) -> None:
        report = check_env_contract("", {"BAD\nNAME é": "1"})
        self.assertEqual(report.findings[0].message, r"'BAD\nNAME \xe9' is set but not documented in .env.example")
        self.assertEqual(len(report.render().splitlines()), 2)


class TestTypes(unittest.TestCase):
    def check_values(self, var_type: str, values: tuple[str, ...], valid: bool) -> None:
        for value in values:
            with self.subTest(type=var_type, value=value):
                report = check_env_contract(f"A= # type: {var_type}", {"A": value})
                self.assertEqual(pairs(report), [] if valid else [(TYPE_MISMATCH, "A")])

    def test_int(self) -> None:
        self.check_values("int", ("0", "-5", "+7", "007", "9" * 10_000), True)
        self.check_values("int", ("", "1.0", "1e3", "abc", " 1", "1\n", "1_000", "٣", "-", "0x10"), False)

    def test_bool(self) -> None:
        self.check_values("bool", ("true", "FALSE", "1", "0", "Yes", "no", "on", "off"), True)
        self.check_values("bool", ("", "2", "maybe", "t", "true "), False)

    def test_url(self) -> None:
        valid = (
            "https://example.com",
            "http://localhost:8080/a?b=c#d",
            "http://[::1]:80/",
            "postgres://user:pw@db:5432/app",
            "sqlite:///app.db",
            "postgresql:///app",
        )
        invalid = (
            "",
            "example.com",
            "/path",
            "https://",
            "https:///path",
            "sqlite:///",
            "mailto:a@example.com",
            "http://exa mple.com",
            "http://example.com\n",
            "http://example.com:port",
            "http://example.com:99999",
            "http://[::1",
            "http://:80/",
            "redis://:6379/0",
        )
        self.check_values("url", valid, True)
        self.check_values("url", invalid, False)

    def test_secret(self) -> None:
        self.check_values("secret", ("x", " ", "пароль"), True)
        self.check_values("secret", ("",), False)

    def test_mismatch_message(self) -> None:
        cases = {
            ("int", "abc"): "A must be an integer (line 1), got a value of length 3",
            ("bool", "maybe"): "A must be a boolean (line 1), got a value of length 5",
            ("url", ""): "A must be a URL (line 1), got an empty value",
            ("secret", ""): "A must be a non-empty secret (line 1), got ***",
        }
        for (var_type, value), message in cases.items():
            with self.subTest(type=var_type):
                report = check_env_contract(f"A= # type: {var_type}", {"A": value})
                self.assertEqual(report.findings[0].message, message)


class TestMasking(unittest.TestCase):
    SECRET = "hunter2-raw-value"

    def test_sensitive_name_with_type_error_is_masked(self) -> None:
        report = check_env_contract("LOGIN_PIN=0000 # type: int", {"LOGIN_PIN": self.SECRET})
        self.assertEqual(report.findings[0].actual, MASK)
        self.assertEqual(report.findings[0].message, "LOGIN_PIN must be an integer (line 1), got ***")
        self.assertNotIn(self.SECRET, all_output(report))

    def test_mask_does_not_depend_on_the_value(self) -> None:
        example = "AUTH_TOKEN= # type: int"
        self.assertEqual(
            check_env_contract(example, {"AUTH_TOKEN": "a"}), check_env_contract(example, {"AUTH_TOKEN": "b" * 99})
        )

    def test_no_raw_value_in_any_output(self) -> None:
        example = (
            f"DB_PASSWORD={self.SECRET}-1 # type: int\n"
            f"SERVICE={self.SECRET}-2 # type: secret\n"
            f"DATABASE_URL={self.SECRET}-3 # type: url\n"
            f"GONE={self.SECRET}-4 # type: secret\n"
        )
        environment = {
            "DB_PASSWORD": f"{self.SECRET}-5",
            "SERVICE": "",
            "DATABASE_URL": f"postgres://admin:{self.SECRET}@db:bad",
            "EXTRA_SECRET": f"{self.SECRET}-6",
            "PLAIN_EXTRA": f"{self.SECRET}-7",
        }
        report = check_env_contract(example, environment)
        self.assertEqual(
            pairs(report),
            [
                (MISSING_KEY, "GONE"),
                (EXTRA_KEY, "EXTRA_SECRET"),
                (EXTRA_KEY, "PLAIN_EXTRA"),
                (TYPE_MISMATCH, "DATABASE_URL"),
                (TYPE_MISMATCH, "DB_PASSWORD"),
                (TYPE_MISMATCH, "SERVICE"),
            ],
        )
        self.assertNotIn(self.SECRET, all_output(report))
        self.assertNotIn(self.SECRET, repr(parse_env_example(example)))

    def test_spec_sensitivity(self) -> None:
        self.assertTrue(EnvVarSpec("PLAIN", "secret").sensitive)
        self.assertTrue(EnvVarSpec("API_KEY").sensitive)
        self.assertFalse(EnvVarSpec("PORT", "int").sensitive)

    def test_sensitive_names(self) -> None:
        sensitive = (
            "API_KEY", "apiKey", "APIKEY", "KEY2", "DB_PASSWORD", "dbpassword", "DB_PASS", "GITHUB_TOKEN",
            "CLIENT_SECRET", "AWS_CREDENTIALS", "PRIVATE_PEM", "SENTRY_DSN", "OAuth", "BASIC_AUTH",
        )  # fmt: skip
        plain = ("", "PORT", "MONKEY", "KEYBOARD", "COMPASS", "AUTHOR", "PATH", "DEBUG")
        for name in sensitive:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in plain:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_describe_value(self) -> None:
        self.assertEqual(describe_value(self.SECRET, sensitive=True), MASK)
        self.assertEqual(describe_value("", sensitive=True), MASK)
        self.assertEqual(describe_value("", sensitive=False), "an empty value")
        self.assertEqual(describe_value("héé", sensitive=False), "a value of length 3")


class TestReport(unittest.TestCase):
    ENVIRONMENT = {"Z": "1", "B": "x", "C": "1", "A": "y"}
    TEMPLATE = "D=\nB= # type: int\nA= # type: int\nE="

    def test_order_is_deterministic(self) -> None:
        report = check_env_contract(self.TEMPLATE, self.ENVIRONMENT)
        self.assertEqual(
            pairs(report),
            [
                (MISSING_KEY, "D"),
                (MISSING_KEY, "E"),
                (EXTRA_KEY, "C"),
                (EXTRA_KEY, "Z"),
                (TYPE_MISMATCH, "A"),
                (TYPE_MISMATCH, "B"),
            ],
        )
        self.assertEqual(report, check_env_contract(self.TEMPLATE, dict(reversed(self.ENVIRONMENT.items()))))

    def test_render_and_to_dict(self) -> None:
        report = check_env_contract("PORT= # type: int", {"PORT": "x", "NEW": "1"})
        self.assertEqual(
            report.render(),
            "FAIL: 1 documented, 2 finding(s)\n"
            "[extra_key] NEW is set but not documented in .env.example\n"
            "[type_mismatch] PORT must be an integer (line 1), got a value of length 1",
        )
        data = json.loads(json.dumps(report.to_dict()))
        self.assertFalse(data["ok"])
        self.assertEqual(
            data["findings"][1],
            {
                "kind": "type_mismatch",
                "name": "PORT",
                "line": 1,
                "actual": "a value of length 1",
                "message": "PORT must be an integer (line 1), got a value of length 1",
            },
        )

    def test_records_are_frozen(self) -> None:
        report = check_env_contract("A=1", {})
        with self.assertRaises(FrozenInstanceError):
            report.findings[0].name = "B"  # type: ignore[misc]

    def test_input_is_not_modified(self) -> None:
        environment = dict(self.ENVIRONMENT)
        check_env_contract(self.TEMPLATE, environment)
        self.assertEqual(environment, self.ENVIRONMENT)


class TestInvalidArguments(unittest.TestCase):
    def test_environment_must_be_a_mapping(self) -> None:
        for environment in (None, "A=1", [("A", "1")]):
            with self.subTest(environment=environment):
                with self.assertRaisesRegex(TypeError, "environment must be a mapping"):
                    check_env_contract("", environment)  # type: ignore[arg-type]

    def test_environment_key_must_be_a_string(self) -> None:
        with self.assertRaisesRegex(TypeError, "environment keys must be strings, got int"):
            check_env_contract("", {1: "x"})  # type: ignore[dict-item]

    def test_environment_value_must_be_a_string_and_is_not_echoed(self) -> None:
        for value in (12345678, None, ["12345678"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError) as caught:
                    check_env_contract("API_KEY=", {"API_KEY": value})  # type: ignore[dict-item]
                self.assertEqual(
                    str(caught.exception), f"value of API_KEY must be a string, got {type(value).__name__}"
                )

    def test_ignored_extras_must_not_be_a_string(self) -> None:
        with self.assertRaisesRegex(TypeError, "ignored_extras must be an iterable of names"):
            check_env_contract("", {}, ignored_extras="PATH")

    def test_specs_must_be_spec_records(self) -> None:
        with self.assertRaisesRegex(TypeError, "specs must be EnvVarSpec records, got str"):
            validate_environment(["PORT"], {})  # type: ignore[list-item]

    def test_duplicate_specs(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate spec: PORT"):
            validate_environment([EnvVarSpec("PORT"), EnvVarSpec("PORT", "int")], {})

    def test_invalid_spec(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid variable name"):
            EnvVarSpec("NOT VALID")
        with self.assertRaisesRegex(ValueError, "unknown type for PORT"):
            EnvVarSpec("PORT", "float")


if __name__ == "__main__":
    unittest.main()
