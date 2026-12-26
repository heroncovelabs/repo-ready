import unittest

from repo_ready.env_contract_checker_d26o7b_006 import (
    KINDS,
    MASK,
    EnvContractReport,
    EnvKeySpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service settings

PORT=8080 # type: int
DEBUG=false # type: bool
BASE_URL="https://example.test/#top" # type: url
SIGNER='change me' # type: secret
export APP_NAME=demo
WORKERS= # type: int, optional
"""

VALID = {
    "PORT": "9000",
    "DEBUG": "True",
    "BASE_URL": "https://prod.test:8443/x",
    "SIGNER": "hunter2-raw",
    "APP_NAME": "shop",
}


def spec(line: str) -> EnvKeySpec:
    example = parse_env_example(line)
    assert example.findings == ()
    (only,) = example.specs
    return only


def summary(report: EnvContractReport) -> list[tuple[str, str]]:
    return [(finding.kind, finding.variable) for finding in report.findings]


class TestParsing(unittest.TestCase):
    def test_full_example(self) -> None:
        example = parse_env_example(EXAMPLE)
        self.assertEqual(example.findings, ())
        self.assertEqual(
            [(s.name, s.line, s.example, s.type, s.required, s.secret) for s in example.specs],
            [
                ("PORT", 3, "8080", "int", True, False),
                ("DEBUG", 4, "false", "bool", True, False),
                ("BASE_URL", 5, "https://example.test/#top", "url", True, False),
                ("SIGNER", 6, "change me", "secret", True, True),
                ("APP_NAME", 7, "demo", None, True, False),
                ("WORKERS", 8, "", "int", False, False),
            ],
        )

    def test_values_and_comments(self) -> None:
        cases = {
            "A=": "",
            "A = spaced value ": "spaced value",
            "A=a#b": "a#b",
            "A=a # note": "a",
            "A=# note": "",
            "A=x=y": "x=y",
            'A="a # b"': "a # b",
            'A="a"# note': "a",
            r'A="say \"hi\"\n\\"': 'say "hi"\n\\',
            r"A='raw\n'": r"raw\n",
            "\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\n": "1",
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                self.assertEqual(spec(line).example, expected)

    def test_annotations(self) -> None:
        cases = {
            "A=1 # type: int": ("int", True),
            "A=1 #type:INT": ("int", True),
            "A=1 # the count # type: int": ("int", True),
            "A=1 # type: int the count": ("int", True),
            "A=1 # type: int optional": ("int", False),
            "A=1 # optional # type: int": ("int", False),
            "A=1 # optional": (None, False),
            "A=1 # optional feature count": (None, True),
            "A=1 # content type: json": (None, True),
            "A='1 # type: int'": (None, True),
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                parsed = spec(line)
                self.assertEqual((parsed.type, parsed.required), expected)

    def test_malformed_lines_are_reported_without_content(self) -> None:
        example = parse_env_example("leaky text\nA=\"leaky\nB='leaky' leaky\n1X=leaky\n")
        self.assertEqual(example.specs, ())
        self.assertEqual([(f.variable, f.line) for f in example.findings], [("", 1), ("", 4), ("A", 2), ("B", 3)])
        self.assertNotIn("leaky", repr(example))

    def test_unknown_or_empty_type_is_reported_and_treated_as_secret(self) -> None:
        for line in ("A=1 # type: float", "A=1 # type:"):
            with self.subTest(line=line):
                example = parse_env_example(line)
                self.assertEqual([f.kind for f in example.findings], ["invalid_annotation"])
                self.assertIsNone(example.specs[0].type)
                self.assertTrue(example.specs[0].secret)

    def test_duplicate_keeps_first_definition_but_stays_secret(self) -> None:
        example = parse_env_example("A=1 # type: int\nA=x # type: secret\n")
        self.assertEqual([(f.kind, f.line) for f in example.findings], [("duplicate_key", 2)])
        (only,) = example.specs
        self.assertEqual((only.example, only.type, only.secret), ("1", "int", True))

    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestValidation(unittest.TestCase):
    def test_valid_environment(self) -> None:
        for extra in ({}, {"WORKERS": ""}, {"WORKERS": "4"}):
            with self.subTest(extra=extra):
                report = check_env_contract(EXAMPLE, {**VALID, **extra})
                self.assertEqual(report.findings, ())
                self.assertTrue(report.ok)
                self.assertEqual(report.render(), "env contract: ok")

    def test_missing_required_keys(self) -> None:
        report = check_env_contract(EXAMPLE, {"DEBUG": "0", "SIGNER": "x", "BASE_URL": "http://h"})
        self.assertFalse(report.ok)
        self.assertEqual(summary(report), [("missing_key", "APP_NAME"), ("missing_key", "PORT")])
        self.assertEqual(report.findings[1].message, "'PORT' is required by line 3 but not set")

    def test_extra_keys(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "ZED": "z-raw", "EXTRA": "e-raw", "port": "1"})
        self.assertEqual(summary(report), [("extra_key", "EXTRA"), ("extra_key", "ZED"), ("extra_key", "port")])
        self.assertEqual(report.findings[0].message, "'EXTRA' is set to *** but not documented")
        self.assertNotIn("-raw", repr(report) + report.render())

    def test_type_rules(self) -> None:
        cases = {
            "int": (["0", "-3", "+42"], ["", "1.5", "abc", "1_000", " 1", "\u0661"]),
            "bool": (["true", "FALSE", "1", "0", "yes", "no", "On", "off"], ["", "2", "maybe"]),
            "url": (
                ["http://localhost:80", "postgres://db.test/app"],
                ["", "example.test", "http://", "http://a b", "http://[bad", "http://h:port", "mailto:a"],
            ),
            "secret": (["x"], [""]),
        }
        for var_type, (good, bad) in cases.items():
            for value in good + bad:
                with self.subTest(type=var_type, value=value):
                    report = check_env_contract(f"A= # type: {var_type}", {"A": value})
                    expected = [("type_mismatch", "A")] if value in bad else []
                    self.assertEqual(summary(report), expected)

    def test_unannotated_key_accepts_any_string(self) -> None:
        self.assertTrue(check_env_contract("A=1", {"A": ""}).ok)

    def test_optional_key_is_still_type_checked(self) -> None:
        report = check_env_contract("A= # type: int, optional", {"A": "x"})
        self.assertEqual(summary(report), [("type_mismatch", "A")])

    def test_plain_mismatch_shows_value(self) -> None:
        (finding,) = check_env_contract(EXAMPLE, {**VALID, "PORT": "http"}).findings
        self.assertEqual((finding.line, finding.value), (3, "'http'"))
        self.assertEqual(finding.message, "'PORT' must be an integer, got 'http'")

    def test_badly_quoted_key_is_not_reported_as_extra(self) -> None:
        report = check_env_contract('A="x', {"A": "1"})
        self.assertEqual(summary(report), [("malformed_line", "A")])

    def test_bad_environment_raises_without_value(self) -> None:
        for bad in ([("A", "1")], {1: "x"}, {"A": 1234567}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError) as caught:
                    check_env_contract("A=1", bad)  # type: ignore[arg-type]
                self.assertNotIn("1234567", str(caught.exception))

    def test_report_is_sorted_and_independent_of_input_order(self) -> None:
        text = "oops\nQ=1 # type: float\nN=1 # type: int\nN=2\nGONE=1\n"
        environment = {"Q": "1", "N": "x", "B": "1", "A": "1"}
        report = check_env_contract(text, environment)
        self.assertEqual([f.kind for f in report.findings], [*KINDS[:4], "extra_key", "extra_key", "type_mismatch"])
        self.assertEqual(report, check_env_contract(text, dict(reversed(environment.items()))))
        rendered = report.render().split("\n")
        self.assertEqual(rendered[0], "env contract: 7 finding(s)")
        self.assertEqual(rendered[-1], "- type_mismatch: 'N' must be an integer, got 'x'")


class TestMasking(unittest.TestCase):
    RAW = "raw-hunter2"

    def assert_masked(self, text: str, environment: dict[str, str], variable: str) -> None:
        report = check_env_contract(text, environment)
        (finding,) = [f for f in report.findings if f.variable == variable]
        self.assertEqual(finding.value, MASK)
        self.assertIn(MASK, finding.message)
        self.assertNotIn(self.RAW, repr(report) + report.render())

    def test_sensitive_names(self) -> None:
        for name in ("DB_PASSWORD", "api_key", "apiKey", "GITHUB_TOKEN", "CLIENT_SECRET", "SENTRY_DSN", "DB_PW"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
                self.assert_masked(f"{name}=1 # type: int", {name: self.RAW}, name)
                self.assert_masked("", {name: self.RAW}, name)
        for name in ("PORT", "DEBUG", "BASE_URL", "PING_INTERVAL"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotation_on_a_duplicate(self) -> None:
        report = check_env_contract("A=1 # type: int\nA=1 # type: secret", {"A": self.RAW})
        self.assertEqual(summary(report), [("duplicate_key", "A"), ("type_mismatch", "A")])
        self.assertEqual(report.findings[1].value, MASK)
        self.assertNotIn(self.RAW, repr(report) + report.render())

    def test_secret_annotation_is_honoured_wherever_it_appears(self) -> None:
        for text in (
            "A=1# type: secret\nB=1 # type: int",
            "A=1 # type: int # type: secret\nB=1 # type: int",
            'A=1 # type: int\nA="x # type: secret\nB=1 # type: int',
        ):
            with self.subTest(text=text):
                self.assertTrue(parse_env_example(text).specs[0].secret)
                # B repeats the value of A, so it is only masked if A is secret.
                self.assert_masked(text, {"A": self.RAW, "B": self.RAW}, "B")

    def test_secret_value_reused_in_a_plain_key(self) -> None:
        text = "SIGNER=x # type: secret\nPORT=1 # type: int"
        self.assert_masked(text, {"SIGNER": self.RAW, "PORT": f"port-{self.RAW}"}, "PORT")

    def test_url_credentials(self) -> None:
        for value in (f"db://user:{self.RAW}@host:bad", f"db://user:{self.RAW}/x@host:bad"):
            with self.subTest(value=value):
                self.assert_masked("DB=x # type: url", {"DB": value}, "DB")

    def test_example_values_are_not_in_repr(self) -> None:
        self.assertNotIn(self.RAW, repr(parse_env_example(f"SIGNER={self.RAW} # type: secret")))


if __name__ == "__main__":
    unittest.main()
