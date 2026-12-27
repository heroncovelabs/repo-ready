import json
import unittest

from repo_ready.env_contract_checker_d27o9a_193 import (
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
export BASE_URL="https://example.com/#home" # type: url
SIGNING='change me' # type: secret
APP_NAME=demo # shown in the header
WORKERS= # type: int, optional
"""

VALID = {
    "PORT": "9000",
    "DEBUG": "yes",
    "BASE_URL": "https://prod.example.com/app",
    "SIGNING": "s3cr3t-value",
    "APP_NAME": "",
}


def spec(line: str) -> EnvKeySpec:
    example = parse_env_example(line)
    assert not example.findings, example.findings
    (only,) = example.specs
    return only


def found(report: EnvContractReport) -> list[tuple[str, str, int]]:
    return [(finding.kind, finding.variable, finding.line) for finding in report.findings]


def all_output(report: EnvContractReport) -> str:
    return "\n".join([report.render(), repr(report), json.dumps(report.to_dict())])


class TestParsing(unittest.TestCase):
    def test_full_template(self) -> None:
        example = parse_env_example(EXAMPLE)
        self.assertEqual(example.findings, ())
        self.assertEqual(
            [(s.name, s.type, s.required, s.sensitive, s.line, s.example) for s in example.specs],
            [
                ("PORT", "int", True, False, 3, "8080"),
                ("DEBUG", "bool", True, False, 4, "false"),
                ("BASE_URL", "url", True, False, 5, "https://example.com/#home"),
                ("SIGNING", "secret", True, True, 6, "change me"),
                ("APP_NAME", "string", True, False, 7, "demo"),
                ("WORKERS", "int", False, False, 8, ""),
            ],
        )

    def test_empty_template(self) -> None:
        for text in ("", "\n\n", "# only a comment\n  # indented"):
            with self.subTest(text=text):
                example = parse_env_example(text)
                self.assertEqual((example.specs, example.findings), ((), ()))

    def test_values(self) -> None:
        cases = {
            "A=": "",
            "A = spaced ": "spaced",
            "A=x#y": "x#y",
            "A=x #y": "x",
            "A=# type: int": "",
            'A="x # y" # note': "x # y",
            "A='x # y'": "x # y",
            r'A="say \"hi\"\n"': 'say "hi"\n',
            r"A='raw\n'": r"raw\n",
            r'A="keep \d"': r"keep \d",
            'A=""': "",
            "A=b=c": "b=c",
        }
        for line, value in cases.items():
            with self.subTest(line=line):
                self.assertEqual(spec(line).example, value)

    def test_type_annotations(self) -> None:
        cases = {
            "A=1 # type: int": "int",
            "A=1 #type:bool": "bool",
            "A=1 # TYPE: URL": "url",
            "A='1'# type: secret": "secret",
            "A=1 # the credential, type: secret": "secret",
            "A=1 # credential type: secret": "secret",
            "A=1 # type: int # type: secret": "secret",
            "A=1 # content-type: url": "string",
            "A='# type: int'": "string",
            "A=1": "string",
        }
        for line, var_type in cases.items():
            with self.subTest(line=line):
                self.assertEqual(spec(line).type, var_type)

    def test_optional_marker(self) -> None:
        for comment in ("optional", "type: int optional", "type: int, optional", "optional; type: int", "type: int (optional)"):
            with self.subTest(comment=comment):
                self.assertFalse(spec(f"A=1 # {comment}").required)
        for comment in ("type: int", "optional feature switch", "not optional"):
            with self.subTest(comment=comment):
                self.assertTrue(spec(f"A=1 # {comment}").required)

    def test_multiline_quoted_value(self) -> None:
        example = parse_env_example('CERT="line one\nMII=\nend" # type: secret\nPORT=1\n')
        self.assertEqual(example.findings, ())
        self.assertEqual([(s.name, s.line) for s in example.specs], [("CERT", 1), ("PORT", 4)])
        self.assertEqual(example.specs[0].example, "line one\nMII=\nend")

    def test_bom_and_crlf(self) -> None:
        example = parse_env_example("\ufeffA=1 # type: int\r\nB='x'\r\n")
        self.assertEqual([(s.name, s.type, s.example) for s in example.specs], [("A", "int", "1"), ("B", "string", "x")])

    def test_malformed_lines_are_reported_without_content(self) -> None:
        text = "hunter2\n1BAD=hunter2\nA=\"hunter2\nB='hunter2' junk\nOK=1\n"
        example = parse_env_example(text)
        self.assertEqual([(f.kind, f.line) for f in example.findings], [("malformed_line", n) for n in (1, 2, 3, 4)])
        self.assertEqual([s.name for s in example.specs], ["OK"])
        self.assertNotIn("hunter2", repr(example))

    def test_unknown_type_is_reported_without_content(self) -> None:
        example = parse_env_example("A=1 # type: hunter2\n")
        self.assertEqual([(f.kind, f.variable, f.line) for f in example.findings], [("unknown_type", "A", 1)])
        self.assertEqual(example.specs[0].type, "string")
        self.assertNotIn("hunter2", repr(example))

    def test_duplicate_key_first_wins_but_stays_secret(self) -> None:
        example = parse_env_example("A=1 # type: int\nA=2 # type: secret\n")
        self.assertEqual([(f.kind, f.variable, f.line) for f in example.findings], [("duplicate_key", "A", 2)])
        (only,) = example.specs
        self.assertEqual((only.type, only.example, only.sensitive), ("int", "1", True))

    def test_non_string_template_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestValidation(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "environment matches .env.example")
        self.assertEqual(report.to_dict(), {"ok": True, "findings": []})

    def test_missing_required_keys(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "PORT": None, "WORKERS": None})
        self.assertFalse(report.ok)
        self.assertEqual(found(report), [("missing_key", "PORT", 3)])
        self.assertEqual(report.render(), "missing_key: PORT is required but not set")
        everything = check_env_contract(EXAMPLE, {})
        self.assertEqual(
            [f.variable for f in everything.findings], ["APP_NAME", "BASE_URL", "DEBUG", "PORT", "SIGNING"]
        )

    def test_extra_keys(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "ZED": "visible", "port": "1"})
        self.assertEqual(found(report), [("extra_key", "ZED", 0), ("extra_key", "port", 0)])
        self.assertEqual(report.findings[0].message, "'ZED' is set but not documented in .env.example")
        self.assertNotIn("visible", all_output(report))

    def test_type_mismatch_shows_ordinary_value(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "PORT": "http"})
        self.assertEqual(found(report), [("type_mismatch", "PORT", 3)])
        self.assertEqual(report.findings[0].message, "PORT must be a valid int, got 'http'")

    def test_type_rules(self) -> None:
        cases = {
            "int": (["0", "-5", "+7", 12], ["", "1.5", "1_000", " 1", "\u0661", True]),
            "bool": (["true", "FALSE", "1", "0", "on", "No", False], ["", "2", "maybe"]),
            "url": (
                ["https://a.test", "postgres://u:p@db:5432/x", "mongodb://a:1,b:2/x"],
                ["", "a.test", "https://", "https://a b", "http://[::1", "http://a:port", "/path"],
            ),
            "secret": (["x"], ["", "  "]),
        }
        for var_type, (good, bad) in cases.items():
            template = f"A=x # type: {var_type}"
            for value in good:
                with self.subTest(type=var_type, good=value):
                    self.assertTrue(check_env_contract(template, {"A": value}).ok)
            for value in bad:
                with self.subTest(type=var_type, bad=value):
                    self.assertEqual(found(check_env_contract(template, {"A": value})), [("type_mismatch", "A", 1)])

    def test_optional_key(self) -> None:
        self.assertTrue(check_env_contract(EXAMPLE, {**VALID, "WORKERS": ""}).ok)
        report = check_env_contract(EXAMPLE, {**VALID, "WORKERS": "many"})
        self.assertEqual(found(report), [("type_mismatch", "WORKERS", 8)])

    def test_findings_are_ordered_and_deterministic(self) -> None:
        text = "B=1 # type: int\nA=1 # type: int\nM=1\nM=2\nT=1 # type: float\nbroken\n"
        candidate = {"Z": "1", "B": "x", "Y": "1", "A": "x"}
        report = check_env_contract(text, candidate)
        self.assertEqual(
            found(report),
            [
                ("malformed_line", "", 6),
                ("unknown_type", "T", 5),
                ("duplicate_key", "M", 4),
                ("missing_key", "M", 3),
                ("missing_key", "T", 5),
                ("extra_key", "Y", 0),
                ("extra_key", "Z", 0),
                ("type_mismatch", "A", 2),
                ("type_mismatch", "B", 1),
            ],
        )
        self.assertEqual(list(dict.fromkeys(f.kind for f in report.findings)), list(KINDS))
        self.assertEqual(report, check_env_contract(text, dict(reversed(list(candidate.items())))))

    def test_bad_candidates_raise_without_values(self) -> None:
        for candidate in (None, [("A", "1")], {1: "x"}):
            with self.subTest(candidate=candidate), self.assertRaises(TypeError):
                check_env_contract("A=1", candidate)  # type: ignore[arg-type]
        with self.assertRaises(TypeError) as caught:
            check_env_contract("A=1", {"A": ["hunter2"]})
        self.assertNotIn("hunter2", str(caught.exception))


class TestMasking(unittest.TestCase):
    RAW = "hunter2-raw"

    def assert_masked(self, template: str, candidate: dict[str, object]) -> None:
        report = check_env_contract(template, candidate)
        self.assertIn("type_mismatch", [f.kind for f in report.findings])
        self.assertIn(MASK, report.render())
        self.assertNotIn(self.RAW, all_output(report))

    def test_sensitive_names(self) -> None:
        for name in (
            "API_KEY", "apiKey", "DB_PASSWORD", "DBPASS", "GITHUB_TOKEN", "CLIENT_SECRET",
            "AWS_CREDENTIALS", "PRIVATE_PEM", "SENTRY_DSN", "AUTH", "KEY2", "DB_PWD",
            "OAUTH", "HTTPAuth", "SSHKEYS", "DB_PW", "BEARER", "LOGIN_PASSCODE",
        ):  # fmt: skip
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
                self.assert_masked(f"{name}=1 # type: int", {name: self.RAW})
        for name in ("PORT", "AUTHOR", "KEYBOARD", "BASE_URL", "DEBUG"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotation_on_duplicate_masks(self) -> None:
        self.assert_masked("A=1 # type: int\nA=1 # type: secret", {"A": self.RAW})

    def test_secret_from_ignored_duplicate_is_masked_elsewhere(self) -> None:
        template = f"PORT=1 # type: int\nA=1\nA={self.RAW} # type: secret"
        self.assert_masked(template, {"PORT": self.RAW, "A": "other"})
        self.assertNotIn(self.RAW, repr(parse_env_example(template)))

    def test_blank_secret_is_masked(self) -> None:
        report = check_env_contract("A=x # type: secret", {"A": "   "})
        self.assertEqual(report.findings[0].message, "A must be a valid secret, got ***")

    def test_secret_reused_in_ordinary_value_is_masked(self) -> None:
        template = "PORT=1 # type: int\nA=x # type: secret"
        self.assert_masked(template, {"PORT": f"x{self.RAW}y", "A": self.RAW})
        self.assert_masked("PORT=1 # type: int", {"PORT": self.RAW, "EXTRA_TOKEN": self.RAW})
        self.assert_masked(f"PORT=1 # type: int\nA={self.RAW} # type: secret", {"PORT": self.RAW})

    def test_embedded_credentials_are_masked(self) -> None:
        for value in (f"postgres//u:{self.RAW}@db", f"//{self.RAW}@db", f"db?token={self.RAW}"):
            with self.subTest(value=value):
                self.assert_masked("DB=x # type: url", {"DB": value})

    def test_no_secret_in_any_finding_kind(self) -> None:
        template = (
            f"API_KEY={self.RAW}\n"
            f"API_KEY={self.RAW}\n"
            f"MISSING_TOKEN={self.RAW} # type: secret\n"
            f"PIN={self.RAW} # type: {self.RAW}\n"
            f"{self.RAW}\n"
            "DB_PASSWORD=1 # type: int\n"
        )
        candidate = {"API_KEY": self.RAW, "PIN": self.RAW, "DB_PASSWORD": self.RAW, "OTHER_SECRET": self.RAW}
        report = check_env_contract(template, candidate)
        self.assertEqual([f.kind for f in report.findings], list(KINDS))
        self.assertNotIn(self.RAW, all_output(report))
        self.assertNotIn(self.RAW, repr(parse_env_example(template)))


if __name__ == "__main__":
    unittest.main()
