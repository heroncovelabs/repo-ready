import json
import textwrap
import unittest

from repo_ready.env_contract_checker_d24a6_224 import (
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

EXAMPLE = textwrap.dedent("""\
    # Service settings
    PORT=8080  # type: int
    DEBUG=false  # type: bool

    API_URL="https://example.com/#top"  # type: url
    SIGNING='change me'  # type: secret
    APP_NAME=demo
    """)

VALID = {
    "PORT": "9000",
    "DEBUG": "TRUE",
    "API_URL": "https://api.example.com:8443/v1",
    "SIGNING": "raw-signing-value",
    "APP_NAME": "",
}

RAW = "hunter2-raw-value"


def value_of(line: str) -> str:
    return parse_env_example(line)[0].value


def type_of(line: str) -> str | None:
    return parse_env_example(line)[0].type


def outputs(report: EnvContractReport) -> str:
    """Every textual form of a report."""
    return "\n".join([repr(report), str(report), report.render(), json.dumps(report.to_dict())])


class TestParse(unittest.TestCase):
    def test_entries_keep_file_order_values_types_and_lines(self) -> None:
        self.assertEqual(
            [(entry.name, entry.value, entry.type, entry.line) for entry in parse_env_example(EXAMPLE)],
            [
                ("PORT", "8080", "int", 2),
                ("DEBUG", "false", "bool", 3),
                ("API_URL", "https://example.com/#top", "url", 5),
                ("SIGNING", "change me", "secret", 6),
                ("APP_NAME", "demo", None, 7),
            ],
        )

    def test_empty_and_comment_only_templates(self) -> None:
        self.assertEqual(parse_env_example(""), ())
        self.assertEqual(parse_env_example("# note\n\n   # type: int\n#KEY=1\n"), ())

    def test_values(self) -> None:
        cases = {
            "A=": "",
            "A = spaced out ": "spaced out",
            "export A=1": "1",
            "A=x#y": "x#y",
            "A=x # note": "x",
            "A= # note": "",
            "A=# note": "",
            "A=b=c": "b=c",
            'A=""': "",
            'A="x # y" # note': "x # y",
            "A='x # y'# note": "x # y",
            'A="it\'s"': "it's",
            r'A="a\"b\\c\nd\q"': 'a"b\\c\nd\\q',
            r"A='a\nb'": r"a\nb",
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                self.assertEqual(value_of(line), expected)

    def test_annotations(self) -> None:
        cases = {
            "A=1 # type: int": "int",
            "A=1 #type:int": "int",
            "A=1 # Type: BOOL": "bool",
            "A= # type: secret": "secret",
            "A=# type: secret": "secret",
            "A='x' # type: url": "url",
            "A=1 # type: int - the port": "int",
            "A=1 # type: int, the port": "int",
            "A=1 # the port # type: int": "int",
            "A=1 # content type: json": None,
            'A="# type: int"': None,
            "A=1": None,
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                self.assertEqual(type_of(line), expected)

    def test_bom_and_line_endings(self) -> None:
        entries = parse_env_example("\ufeffA=1\r\nB=2\rC=3")
        self.assertEqual([(e.name, e.value, e.line) for e in entries], [("A", "1", 1), ("B", "2", 2), ("C", "3", 3)])

    def test_errors_name_the_line_without_its_content(self) -> None:
        cases = {
            RAW: "not a KEY=VALUE",
            f"1A={RAW}": "not a KEY=VALUE",
            f'A="{RAW}': "not a KEY=VALUE",
            f"A='x' {RAW}": "not a KEY=VALUE",
            f"A=1 # type: {RAW}": "unknown type annotation",
            "A=1 # type:": "unknown type annotation",
            "A=1 # type: int|bool": "unknown type annotation",
            "A=1 # type: int # type: bool": "more than one type annotation",
            f"OK={RAW}": "repeats OK, first defined on line 1",
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                with self.assertRaises(EnvExampleError) as caught:
                    parse_env_example(f"OK=1\n{line}\n")
                self.assertIn("line 2", str(caught.exception))
                self.assertIn(expected, str(caught.exception))
                self.assertNotIn(RAW, str(caught.exception))

    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]

    def test_repr_omits_the_example_value(self) -> None:
        self.assertNotIn(RAW, repr(parse_env_example(f"API_KEY={RAW}")))


class TestCheck(unittest.TestCase):
    def test_valid_candidate(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "environment contract satisfied")
        self.assertEqual(report.to_dict(), {"ok": True, "findings": []})

    def test_missing_key(self) -> None:
        candidate = {name: value for name, value in VALID.items() if name != "PORT"}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(report.ok)
        self.assertEqual(
            [finding.to_dict() for finding in report.findings],
            [
                {
                    "kind": MISSING_KEY,
                    "variable": "PORT",
                    "line": 2,
                    "expected": "",
                    "value": "",
                    "message": "'PORT' is required by .env.example line 2 but not set",
                }
            ],
        )

    def test_extra_key_never_shows_its_value(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "UNKNOWN": RAW})
        self.assertEqual([(f.kind, f.variable, f.line) for f in report.findings], [(EXTRA_KEY, "UNKNOWN", 0)])
        self.assertEqual(report.render(), "extra_key: 'UNKNOWN' is set but not documented in .env.example")
        self.assertNotIn(RAW, outputs(report))

    def test_names_are_case_sensitive(self) -> None:
        report = check_env_contract("PORT=1", {"port": "1"})
        self.assertEqual([(f.kind, f.variable) for f in report.findings], [(MISSING_KEY, "PORT"), (EXTRA_KEY, "port")])

    def test_type_mismatch_shows_plain_values(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "PORT": "eighty"})
        (finding,) = report.findings
        self.assertEqual((finding.kind, finding.expected, finding.value), (TYPE_MISMATCH, "int", "eighty"))
        self.assertEqual(finding.message, "'PORT' must be of type int, got 'eighty'")

    def test_type_rules(self) -> None:
        cases = {
            "int": (["0", "-5", "+7", "0042"], ["", "1.5", "1_000", " 1", "1\n", "0x10", "\u0661"]),
            "bool": (["true", "False", "1", "0", "YES", "no", "on", "off"], ["", "2", "maybe", "true "]),
            "url": (
                ["https://example.com", "redis://localhost:6379/0", "http://[::1]:80/"],
                ["", "example.com", "http://", "://host", "http://a b", "http://[::1", "http://host:port", "mailto:x"],
            ),
            "secret": (["x"], [""]),
        }
        for name, (valid, invalid) in cases.items():
            for value in valid + invalid:
                with self.subTest(type=name, value=value):
                    report = check_env_contract(f"A=  # type: {name}", {"A": value})
                    self.assertEqual(report.ok, value in valid)

    def test_order_is_independent_of_input_order(self) -> None:
        lines = ["B=1 # type: int", "A=1 # type: int", "Z=1", "Y=1"]
        candidate = {"B": "x", "A": "x", "N": "", "M": ""}
        report = check_env_contract("\n".join(lines), candidate)
        self.assertEqual(
            [(f.kind, f.variable) for f in report.findings],
            [
                (MISSING_KEY, "Y"),
                (MISSING_KEY, "Z"),
                (EXTRA_KEY, "M"),
                (EXTRA_KEY, "N"),
                (TYPE_MISMATCH, "A"),
                (TYPE_MISMATCH, "B"),
            ],
        )
        self.assertEqual(KINDS, (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH))
        reordered = check_env_contract("\n".join(lines), dict(reversed(list(candidate.items()))))
        self.assertEqual(outputs(reordered), outputs(report))

    def test_bad_candidates_raise_without_leaking(self) -> None:
        for candidate in ([RAW], {1: RAW}, {"API_KEY": [RAW]}, {"API_KEY": None}):
            with self.subTest(candidate=candidate):
                with self.assertRaises(TypeError) as caught:
                    check_env_contract("", candidate)  # type: ignore[arg-type]
                self.assertNotIn(RAW, str(caught.exception))


class TestMasking(unittest.TestCase):
    def assert_masked(self, example: str, candidate: dict[str, str], variable: str) -> None:
        report = check_env_contract(example, candidate)
        finding = next(f for f in report.findings if f.kind == TYPE_MISMATCH and f.variable == variable)
        self.assertEqual(finding.value, MASK)
        self.assertIn(repr(MASK), finding.message)
        self.assertNotIn(RAW, outputs(report))

    def test_sensitive_name_with_type_mismatch(self) -> None:
        for name in ("API_KEY", "DB_PASSWORD", "AUTH_TOKEN", "apiKey"):
            for expected in ("int", "bool", "url"):
                with self.subTest(name=name, expected=expected):
                    self.assert_masked(f"{name}=1 # type: {expected}", {name: RAW}, name)

    def test_empty_secret_is_masked_like_any_other(self) -> None:
        self.assert_masked("SIGNING= # type: secret", {"SIGNING": ""}, "SIGNING")

    def test_secret_values_stay_out_of_unrelated_findings(self) -> None:
        example = f"SIGNING={RAW} # type: secret\nPORT=1 # type: int\nGONE=1"
        report = check_env_contract(example, {"SIGNING": RAW + "2", "PORT": "x", "EXTRA_TOKEN": RAW + "3"})
        self.assertEqual([f.variable for f in report.findings], ["GONE", "EXTRA_TOKEN", "PORT"])
        self.assertNotIn(RAW, outputs(report))

    def test_secret_copied_into_a_plain_key_is_masked(self) -> None:
        plain = "PORT=1 # type: int"
        self.assert_masked(f"SIGNING= # type: secret\n{plain}", {"SIGNING": RAW, "PORT": f"x{RAW}"}, "PORT")
        self.assert_masked(plain, {"EXTRA_TOKEN": RAW, "PORT": RAW}, "PORT")
        self.assert_masked(f"SIGNING={RAW} # type: secret\n{plain}", {"PORT": RAW}, "PORT")

    def test_url_credentials_are_masked(self) -> None:
        for value in (f"https://user:{RAW}@host:bad", f"user:{RAW}@host", f"https:/user:{RAW}@host"):
            with self.subTest(value=value):
                self.assert_masked("API_URL= # type: url", {"API_URL": value}, "API_URL")

    def test_sensitive_names(self) -> None:
        sensitive = (
            "SECRET", "DB_PASSWORD", "PGPASSWORD", "DB_PASS", "GITHUB_TOKEN", "API_KEY", "APIKEY", "API_KEY_2",
            "AWS_ACCESS_KEY_ID", "apiKey", "dbPass", "aws-credentials", "PRIVATE_PEM", "BASIC_AUTH", "SENTRY_DSN",
            "GITHUB_OAUTH", "SESSION_JWT", "ADMIN_PASSCODE", "AUTHORIZATION", "ACCESSKEYID", "WEBHOOK_SIGNATURE",
        )
        for name in sensitive:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "API_URL", "APP_NAME", "AUTHOR", "KEYBOARD", "PATH", "PING_HOST"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
