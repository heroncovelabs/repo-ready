import unittest

from repo_ready.env_contract_checker_d24e1_336 import (
    KINDS,
    MASK,
    EnvContractReport,
    EnvExampleEntry,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service settings

APP_NAME="demo app"
PORT=8080 # type: int
DEBUG=false # type: bool
BASE_URL='https://example.com' # type: url
SIGNING= # type: secret
WORKERS=4 # type: int, optional
"""

VALID = {
    "APP_NAME": "prod",
    "PORT": "9000",
    "DEBUG": "true",
    "BASE_URL": "https://prod.example.com/api",
    "SIGNING": "s3cr3t-raw",
}


def summary(report: EnvContractReport) -> list[tuple[str, str]]:
    return [(finding.kind, finding.variable) for finding in report.findings]


def parse_one(line: str) -> EnvExampleEntry:
    (entry,) = parse_env_example(line)
    return entry


class TestParse(unittest.TestCase):
    def test_full_example(self) -> None:
        self.assertEqual(
            [(e.name, e.value, e.type, e.required, e.line) for e in parse_env_example(EXAMPLE)],
            [
                ("APP_NAME", "demo app", "string", True, 3),
                ("PORT", "8080", "int", True, 4),
                ("DEBUG", "false", "bool", True, 5),
                ("BASE_URL", "https://example.com", "url", True, 6),
                ("SIGNING", "", "secret", True, 7),
                ("WORKERS", "4", "int", False, 8),
            ],
        )

    def test_values(self) -> None:
        cases = {
            "A=": "",
            "A=plain": "plain",
            "export A = spaced value ": "spaced value",
            "A=x#y": "x#y",
            "A=#fff": "#fff",
            "A=# note": "",
            "A=x # note": "x",
            'A="x # y" # note': "x # y",
            "A='x # y'# note": "x # y",
            'A=""': "",
            r'A="say \"hi\"\n\\n"': 'say "hi"\n\\n',
            r"A='raw\n'": r"raw\n",
            "A=a=b": "a=b",
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                self.assertEqual(parse_one(line).value, expected)

    def test_annotations(self) -> None:
        cases = {
            "A=1 # type: int": ("int", True),
            "A=1 #type:BOOL": ("bool", True),
            "A='1' # type: url": ("url", True),
            "A=1 # listening port, type: int": ("int", True),
            "A=1 # note # type: secret": ("secret", True),
            "A=1 # type: int optional": ("int", False),
            "A=1 # optional": ("string", False),
            "A=1 # not optional": ("string", True),
            "A=1 # content type: json": ("string", True),
            "A='# type: int'": ("string", True),
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                entry = parse_one(line)
                self.assertEqual((entry.type, entry.required), expected)

    def test_bom_and_crlf(self) -> None:
        entries = parse_env_example("\ufeffA=1\r\n# note\r\nB=2\r\n")
        self.assertEqual([(e.name, e.value, e.line) for e in entries], [("A", "1", 1), ("B", "2", 3)])

    def test_errors_name_the_line_without_quoting_it(self) -> None:
        for line in (
            "hunter2",
            "1A=hunter2",
            'A="hunter2',
            "A='hunter2' tail",
            "A=x # type: hunter2",
            "A=x # type: int|bool",
            "A=x # type:",
            "A=x # optional, type: hunter2",
            "A=x # note # type: hunter2",
            "OK=hunter2",
        ):
            with self.subTest(line=line):
                with self.assertRaises(EnvExampleError) as caught:
                    parse_env_example(f"OK=1\n{line}\n")
                self.assertEqual(caught.exception.line, 2)
                self.assertIn("line 2", str(caught.exception))
                self.assertNotIn("hunter2", str(caught.exception))

    def test_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestCheck(unittest.TestCase):
    def test_valid_configs(self) -> None:
        for candidate in (VALID, {**VALID, "WORKERS": "2"}, {**VALID, "WORKERS": ""}, {**VALID, "APP_NAME": ""}):
            with self.subTest(candidate=candidate):
                report = check_env_contract(EXAMPLE, candidate)
                self.assertTrue(report.ok)
                self.assertEqual(report.findings, ())
                self.assertEqual(report.render(), "ok")

    def test_missing_required_keys(self) -> None:
        candidate = {**VALID, "DEBUG": None}
        del candidate["PORT"]
        report = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(report.ok)
        self.assertEqual(summary(report), [("missing_key", "DEBUG"), ("missing_key", "PORT")])

    def test_extra_keys(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "ZED": "1", "OTHER": "2"})
        self.assertEqual(summary(report), [("extra_key", "OTHER"), ("extra_key", "ZED")])

    def test_type_rules(self) -> None:
        cases = {
            "int": (["0", "-5", "+7", 12], ["", "1.5", "x", " 1", "\u0661", True]),
            "bool": (["TRUE", "no", "on", "0", False], ["", "maybe", "2"]),
            "url": (
                ["http://localhost:80", "postgres://u:p@db/app"],
                ["", "example.com", "https://", "http://h:bad", "http://a b", "http://[::1"],
            ),
            "secret": (["x"], [""]),
        }
        for declared, (good, bad) in cases.items():
            for value in good:
                with self.subTest(declared=declared, value=value):
                    self.assertTrue(check_env_contract(f"A= # type: {declared}", {"A": value}).ok)
            for value in bad:
                with self.subTest(declared=declared, value=value):
                    report = check_env_contract(f"A= # type: {declared}", {"A": value})
                    self.assertEqual(summary(report), [("type_mismatch", "A")])

    def test_mismatch_message_shows_harmless_value(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "PORT": "abc"})
        self.assertEqual(report.render(), "type_mismatch: 'PORT' must be of type int, got 'abc'")

    def test_order_is_deterministic(self) -> None:
        candidate = {"Z": "1", "PORT": "x", "DEBUG": "x", "B": "1", "BASE_URL": "https://h"}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            summary(report),
            [
                ("missing_key", "APP_NAME"),
                ("missing_key", "SIGNING"),
                ("extra_key", "B"),
                ("extra_key", "Z"),
                ("type_mismatch", "DEBUG"),
                ("type_mismatch", "PORT"),
            ],
        )
        self.assertEqual(tuple(dict.fromkeys(kind for kind, _ in summary(report))), KINDS)
        self.assertEqual(report, check_env_contract(EXAMPLE, dict(reversed(list(candidate.items())))))

    def test_bad_candidates_raise_without_values(self) -> None:
        for candidate in ([("A", "1")], {1: "x"}, {"A": ["hunter2"]}):
            with self.subTest(candidate=candidate):
                with self.assertRaises(TypeError) as caught:
                    check_env_contract("A=1", candidate)  # type: ignore[arg-type]
                self.assertNotIn("hunter2", str(caught.exception))


class TestMasking(unittest.TestCase):
    def assert_masked(self, example: str, candidate: dict[str, object], *, shown: bool = True) -> None:
        report = check_env_contract(example, candidate)
        self.assertFalse(report.ok)
        for output in (report.render(), repr(report), str(report.findings)):
            self.assertNotIn("hunter2", output)
        self.assertEqual(MASK in report.render(), shown)

    def test_sensitive_name_with_other_type(self) -> None:
        for name in ("API_KEY", "DB_PASSWORD", "authToken"):
            with self.subTest(name=name):
                self.assert_masked(f"{name}=1 # type: int", {name: "hunter2"})

    def test_secret_value_reused_in_ordinary_key(self) -> None:
        example = "SIGNING= # type: secret\nPORT=1 # type: int"
        self.assert_masked(example, {"SIGNING": "hunter2", "PORT": "x-hunter2"})
        self.assert_masked("PORT=1 # type: int", {"PORT": "hunter2", "API_TOKEN": "hunter2"})
        self.assert_masked("SIGNING=hunter2 # type: secret\nPORT=1 # type: int", {"PORT": "hunter2"})

    def test_embedded_credentials(self) -> None:
        for value in ("http://user:hunter2@host:bad", "user:hunter2@host", "host/?api_key=hunter2"):
            with self.subTest(value=value):
                self.assert_masked("HOME_PAGE= # type: url", {"HOME_PAGE": value})

    def test_extra_values_are_never_shown(self) -> None:
        self.assert_masked("", {"API_KEY": "hunter2", "OTHER": "hunter2"}, shown=False)

    def test_empty_secret_is_masked(self) -> None:
        report = check_env_contract("SIGNING= # type: secret", {"SIGNING": ""})
        self.assertEqual(report.findings[0].message, "'SIGNING' must be of type secret, got ***")

    def test_entry_repr_omits_example_value(self) -> None:
        self.assertNotIn("hunter2", repr(parse_env_example("SIGNING=hunter2 # type: secret")))

    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "APIKEY2", "apiKey", "PGPASSWORD", "DB_PASS", "MYSQL_PWD", "CLIENT_SECRET", "SENTRY_DSN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "BASE_URL", "AUTHOR", "PATH", "KEYBOARD"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))


if __name__ == "__main__":
    unittest.main()
