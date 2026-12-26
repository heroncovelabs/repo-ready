import json
import unittest

from repo_ready.env_contract_checker_d26o7a_130 import (
    EXTRA_KEY,
    KINDS,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvExampleError,
    EnvReport,
    EnvSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
    validate_env,
)

EXAMPLE = """\
# Service settings

APP_NAME="demo app"
PORT=8080  # type: int
DEBUG=false # type: bool
export BASE_URL='https://example.test/#top' # type: url
SIGNING=change-me # type: secret
SENTRY_URL= # type: url, optional
"""

VALID = {
    "APP_NAME": "shop",
    "PORT": "9000",
    "DEBUG": "true",
    "BASE_URL": "https://shop.test",
    "SIGNING": "s3cr3t-value",
}


def summary(report: EnvReport) -> list[tuple[str, str]]:
    return [(finding.kind, finding.variable) for finding in report.findings]


def all_output(report: EnvReport) -> str:
    return "\n".join([report.render(), repr(report), str(report), json.dumps(report.to_dict())])


class TestParse(unittest.TestCase):
    def parse_one(self, line: str) -> EnvSpec:
        specs = parse_env_example(line)
        self.assertEqual(len(specs), 1)
        return specs[0]

    def test_full_example(self) -> None:
        self.assertEqual(
            parse_env_example(EXAMPLE),
            (
                EnvSpec("APP_NAME", "str", True, 3, "demo app"),
                EnvSpec("PORT", "int", True, 4, "8080"),
                EnvSpec("DEBUG", "bool", True, 5, "false"),
                EnvSpec("BASE_URL", "url", True, 6, "https://example.test/#top"),
                EnvSpec("SIGNING", "secret", True, 7, "change-me"),
                EnvSpec("SENTRY_URL", "url", False, 8, ""),
            ),
        )

    def test_empty_and_comment_only(self) -> None:
        self.assertEqual(parse_env_example(""), ())
        self.assertEqual(parse_env_example("# A=1\n\n   # type: int\n"), ())

    def test_values(self) -> None:
        cases = {
            "A=": "",
            "A = spaced ": "spaced",
            "A=a=b": "a=b",
            "A=#fff": "#fff",
            "A=x#y": "x#y",
            "A=x # note": "x",
            "A=# note": "",
            "A='x # y' # note": "x # y",
            "A='raw\\n'": "raw\\n",
            'A="x # y"': "x # y",
            'A="say \\"hi\\"\\n"': 'say "hi"\n',
            'A="it\'s"': "it's",
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                spec = self.parse_one(line)
                self.assertEqual(spec.example, expected)
                self.assertEqual(spec.type, "str")

    def test_annotations(self) -> None:
        cases = {
            "A=1 # type: int": ("int", True),
            "A=1 #type:int": ("int", True),
            "A=1 # TYPE: Int": ("int", True),
            'A="1"# type: bool': ("bool", True),
            "A=# type: secret": ("secret", True),
            "A=#type:secret": ("secret", True),
            "A=x# type: secret": ("secret", True),
            "A=x # a note # type: url": ("url", True),
            "A=1 # type: int listening port": ("int", True),
            "A=1 # type: int optional": ("int", False),
            "A=1 # type: int, optional": ("int", False),
            "A=1 # type: int (optional)": ("int", False),
            "A=1 # optional, type: int": ("int", False),
            "A=1 # optional": ("str", False),
            "A=1 # not optional": ("str", True),
            "A='# type: int'": ("str", True),
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                spec = self.parse_one(line)
                self.assertEqual((spec.type, spec.required), expected)

    def test_bom_and_crlf(self) -> None:
        specs = parse_env_example("\ufeffA=1 # type: int\r\nB=2\r\n")
        self.assertEqual([(s.name, s.type, s.line, s.example) for s in specs], [("A", "int", 1, "1"), ("B", "str", 2, "2")])

    def test_errors_give_line_without_quoting_it(self) -> None:
        for line in (
            "hunter2",
            "1A=hunter2",
            'A="hunter2',
            "A='hunter2' hunter2",
            "A=1 # type: hunter2",
            "A=1 # type:",
            "A=1 # type: int|bool",
            "FIRST=hunter2",
        ):
            with self.subTest(line=line):
                with self.assertRaises(EnvExampleError) as caught:
                    parse_env_example(f"FIRST=1\n{line}\n")
                self.assertEqual(caught.exception.line, 2)
                self.assertIn("line 2", str(caught.exception))
                self.assertNotIn("hunter2", str(caught.exception))

    def test_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestValidate(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract: ok")
        self.assertEqual(report.to_dict(), {"ok": True, "findings": []})

    def test_missing_required_keys(self) -> None:
        candidate = {**VALID, "DEBUG": None}
        del candidate["PORT"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(report.ok)
        self.assertEqual(summary(report), [(MISSING_KEY, "DEBUG"), (MISSING_KEY, "PORT")])
        self.assertEqual(report.findings[1].line, 4)
        self.assertEqual(report.findings[1].message, "PORT is required (type int) but not set")

    def test_optional_may_be_empty_but_is_checked_when_set(self) -> None:
        self.assertTrue(check_env_contract(EXAMPLE, {**VALID, "SENTRY_URL": ""}).ok)
        report = check_env_contract(EXAMPLE, {**VALID, "SENTRY_URL": "nope"})
        self.assertEqual(summary(report), [(TYPE_MISMATCH, "SENTRY_URL")])

    def test_extra_keys(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "ZED": "raw-zed", "port": "raw-port"})
        self.assertEqual(summary(report), [(EXTRA_KEY, "ZED"), (EXTRA_KEY, "port")])
        self.assertIn("not documented", report.findings[0].message)
        self.assertNotIn("raw-", all_output(report))

    def test_type_rules(self) -> None:
        cases = {
            "int": (["0", "-5", "+7", 42], ["", "1.5", "abc", " 1", "1\n", "\u0663", True]),
            "bool": (["true", "FALSE", "1", "0", "yes", "No", "on", "off", True, 1], ["", "maybe", "2"]),
            "url": (
                ["https://a.test", "postgres://db:5432/app", "http://[::1]:80/"],
                ["", "a.test", "https://", "http://a b", "http://a:port", "http://[bad", "/path"],
            ),
            "secret": (["x"], [""]),
        }
        for var_type, (good, bad) in cases.items():
            for value in good:
                with self.subTest(type=var_type, good=value):
                    self.assertTrue(check_env_contract(f"A= # type: {var_type}", {"A": value}).ok)
            for value in bad:
                with self.subTest(type=var_type, bad=value):
                    report = check_env_contract(f"A= # type: {var_type}", {"A": value})
                    self.assertEqual(summary(report), [(TYPE_MISMATCH, "A")])

    def test_untyped_accepts_any_text(self) -> None:
        self.assertTrue(check_env_contract("A=1", {"A": ""}).ok)

    def test_mismatch_shows_non_sensitive_value(self) -> None:
        finding = check_env_contract(EXAMPLE, {**VALID, "PORT": "eighty"}).findings[0]
        self.assertEqual(finding.expected, "int")
        self.assertEqual(finding.value, "'eighty'")
        self.assertEqual(finding.message, "PORT is not a valid int: 'eighty'")

    def test_order_is_deterministic(self) -> None:
        candidate = {"Z_EXTRA": "1", "A_EXTRA": "1", "PORT": "x", "DEBUG": "x", "APP_NAME": "n"}
        first = check_env_contract(EXAMPLE, candidate)
        reordered = dict(reversed(list(candidate.items())))
        second = validate_env(reversed(parse_env_example(EXAMPLE)), reordered)
        self.assertEqual(first, second)
        self.assertEqual(first.render(), second.render())
        self.assertEqual(
            summary(first),
            [
                (MISSING_KEY, "BASE_URL"),
                (MISSING_KEY, "SIGNING"),
                (EXTRA_KEY, "A_EXTRA"),
                (EXTRA_KEY, "Z_EXTRA"),
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
            ],
        )
        self.assertEqual(KINDS, (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH))

    def test_bad_candidate_types(self) -> None:
        for candidate in ([("A", "1")], {1: "x"}, {"A": b"hunter2"}, {"A": ["hunter2"]}):
            with self.subTest(candidate=candidate):
                with self.assertRaises(TypeError) as caught:
                    check_env_contract("A=1", candidate)  # type: ignore[arg-type]
                self.assertNotIn("hunter2", str(caught.exception))


class TestMasking(unittest.TestCase):
    RAW = "hunter2-raw"

    def assert_masked(self, report: EnvReport, variable: str) -> None:
        finding = next(f for f in report.findings if f.variable == variable)
        self.assertEqual(finding.value, MASK)
        self.assertIn(MASK, finding.message)
        self.assertNotIn(self.RAW, all_output(report))

    def test_sensitive_names(self) -> None:
        for name in (
            "PASSWORD", "PGPASSWORD", "DB_PASS", "DBPASS", "db_pwd", "API_KEY", "APIKEY", "apiKey", "AUTH_TOKEN",
            "CLIENT_SECRET", "PRIVATE_KEY", "AWS_CREDENTIALS", "SENTRY_DSN", "BASIC_AUTH", "JWT", "SESSION_COOKIE",
            "SIGNING_KEY2", "DB_PASS1", "OAUTH2", "PASSCODE", "AUTHORIZATION",
        ):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "BASE_URL", "APP_NAME", "AUTHOR", "KEYBOARD", "COMPASS_MODE", "PATH"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_named_type_mismatch(self) -> None:
        for var_type in ("int", "bool", "url"):
            with self.subTest(type=var_type):
                report = check_env_contract(f"API_KEY=1 # type: {var_type}", {"API_KEY": self.RAW})
                self.assertEqual(summary(report), [(TYPE_MISMATCH, "API_KEY")])
                self.assert_masked(report, "API_KEY")

    def test_sensitive_extra_key(self) -> None:
        report = check_env_contract("A=1", {"A": "1", "DB_PASSWORD": self.RAW})
        self.assert_masked(report, "DB_PASSWORD")

    def test_secret_reused_in_plain_variable(self) -> None:
        example = "SIGNING=x-example # type: secret\nPORT=1 # type: int\n"
        for signing, port in ((self.RAW, f"pre-{self.RAW}"), ("other", "x-example")):
            with self.subTest(port=port):
                report = check_env_contract(example, {"SIGNING": signing, "PORT": port})
                self.assertEqual(summary(report), [(TYPE_MISMATCH, "PORT")])
                self.assert_masked(report, "PORT")
                self.assertNotIn("x-example", all_output(report))

    def test_url_credentials(self) -> None:
        report = check_env_contract("DB_URL= # type: url", {"DB_URL": f"user:{self.RAW}@host"})
        self.assert_masked(report, "DB_URL")

    def test_example_values_never_appear(self) -> None:
        example = f"SIGNING={self.RAW} # type: secret\n"
        self.assertNotIn(self.RAW, repr(parse_env_example(example)))
        self.assertNotIn(self.RAW, all_output(check_env_contract(example, {})))

    def test_mask_does_not_reveal_length(self) -> None:
        reports = [check_env_contract("A_KEY= # type: int", {"A_KEY": value}) for value in ("x", "x" * 50)]
        self.assertEqual(reports[0], reports[1])


if __name__ == "__main__":
    unittest.main()
