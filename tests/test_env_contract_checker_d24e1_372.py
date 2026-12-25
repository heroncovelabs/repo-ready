import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d24e1_372 import (
    EXTRA_KEY,
    KINDS,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvContractReport,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Service settings

export PORT=8080            # type: int
DEBUG=false                 # type: bool
API_BASE="https://a.test"   # upstream service, type: url
STRIPE='sk_example'         # type: secret
GREETING="hello # world"
TRACE=                      # type: bool, optional
"""

VALID = {
    "PORT": "9000",
    "DEBUG": "true",
    "API_BASE": "https://api.example.com/v1",
    "STRIPE": "sk_live_abc",
    "GREETING": "hi",
}


def found(report: EnvContractReport) -> list[tuple[str, str]]:
    return [(item.kind, item.variable) for item in report.diagnostics]


def example_of(text: str) -> str:
    (variable,) = parse_env_example(text)
    return variable.example


class TestParse(unittest.TestCase):
    def test_full_example(self) -> None:
        self.assertEqual(
            [(v.name, v.type, v.required, v.line, v.example) for v in parse_env_example(EXAMPLE)],
            [
                ("PORT", "int", True, 3, "8080"),
                ("DEBUG", "bool", True, 4, "false"),
                ("API_BASE", "url", True, 5, "https://a.test"),
                ("STRIPE", "secret", True, 6, "sk_example"),
                ("GREETING", "string", True, 7, "hello # world"),
                ("TRACE", "bool", False, 8, ""),
            ],
        )

    def test_values(self) -> None:
        cases = {
            "A=": "",
            "A = spaced out  ": "spaced out",
            "A=x#y": "x#y",
            "A=#fff": "#fff",
            "A=x # note": "x",
            "A= # note": "",
            "A=# note": "",
            "A=''": "",
            "A='it\\n'": "it\\n",
            'A="say \\"hi\\"\\n" # note': 'say "hi"\n',
            'A="a\\\\n"': "a\\n",
            'A="x"#note': "x",
            "A=b=c": "b=c",
            "\ufeffA=1\r\n": "1",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(example_of(text), expected)

    def test_annotation_inside_quotes_is_part_of_the_value(self) -> None:
        (variable,) = parse_env_example('A="x # type: int"')
        self.assertEqual((variable.type, variable.example), ("string", "x # type: int"))

    def test_annotation_forms(self) -> None:
        cases = {
            "A=1 # type: int": ("int", True),
            "A=1 #type:int": ("int", True),
            "A=1 # Type: INT": ("int", True),
            "A=1 # port to bind # type: int": ("int", True),
            "A=1 # type: int optional": ("int", False),
            "A=1 # type: int # optional": ("int", False),
            "A=1 # optional": ("string", False),
            "A=1 # not an optional setting": ("string", True),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                (variable,) = parse_env_example(text)
                self.assertEqual((variable.type, variable.required), expected)

    def test_malformed_templates_raise_without_echoing_content(self) -> None:
        for bad in (
            "hunter2",
            "1A=hunter2",
            "A='hunter2",
            'A="hunter2\\"',
            "A='x' hunter2",
            "A=hunter2 # type: float",
            "A=hunter2 # type:",
            "A=hunter2 # type: int, type: url",
            "OK=hunter2",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(EnvExampleError) as caught:
                    parse_env_example(f"OK=1\n{bad}\n")
                self.assertEqual(caught.exception.line, 2)
                self.assertIn("line 2", str(caught.exception))
                self.assertNotIn("hunter2", str(caught.exception))

    def test_load_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))

    def test_non_string_text_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestCheck(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "environment matches contract")

    def test_empty_contract_and_candidate(self) -> None:
        self.assertTrue(check_env_contract("", {}).ok)

    def test_missing_keys_exclude_optional(self) -> None:
        report = check_env_contract(EXAMPLE, {"PORT": None})
        self.assertFalse(report.ok)
        self.assertEqual(
            found(report),
            [(MISSING_KEY, name) for name in ("API_BASE", "DEBUG", "GREETING", "PORT", "STRIPE")],
        )
        self.assertEqual(report.diagnostics[3].message, "PORT is required (documented on line 3) but not set")

    def test_extra_key_never_shows_its_value(self) -> None:
        report = check_env_contract(EXAMPLE, {**VALID, "SURPRISE": "raw-extra"})
        self.assertEqual(found(report), [(EXTRA_KEY, "SURPRISE")])
        self.assertEqual(report.format(), "extra_key: 'SURPRISE' is set but not documented in .env.example")

    def test_names_are_case_sensitive(self) -> None:
        self.assertEqual(found(check_env_contract("A=1", {"a": "1"})), [(MISSING_KEY, "A"), (EXTRA_KEY, "a")])

    def test_type_validation(self) -> None:
        cases = {
            "int": (
                ["0", "-5", "+7", 42],
                ["", "1.5", "abc", " 1", "1\n", "1_000", "\u0663", True],
            ),
            "bool": (["true", "FALSE", "1", "0", "Yes", "no", "on", "off", True, 1], ["", "maybe", "2"]),
            "url": (
                ["https://x.test", "postgres://db:5432/app"],
                ["", "x.test", "/path", "https://", "https://x y", "http://[bad", "http://x:port"],
            ),
            "secret": (["anything"], [""]),
        }
        for var_type, (good, bad) in cases.items():
            for value in good:
                with self.subTest(type=var_type, good=value):
                    self.assertTrue(check_env_contract(f"A=x # type: {var_type}", {"A": value}).ok)
            for value in bad:
                with self.subTest(type=var_type, bad=value):
                    report = check_env_contract(f"A=x # type: {var_type}", {"A": value})
                    self.assertEqual(found(report), [(TYPE_MISMATCH, "A")])

    def test_unannotated_accepts_any_string(self) -> None:
        for value in ("", "x", 1.5):
            with self.subTest(value=value):
                self.assertTrue(check_env_contract("A=1", {"A": value}).ok)

    def test_optional_values(self) -> None:
        text = "A= # type: int, optional"
        self.assertTrue(check_env_contract(text, {}).ok)
        self.assertTrue(check_env_contract(text, {"A": ""}).ok)
        self.assertEqual(found(check_env_contract(text, {"A": "x"})), [(TYPE_MISMATCH, "A")])

    def test_order_is_independent_of_input_order(self) -> None:
        lines = ["B=1 # type: int", "A=1 # type: int", "D=1", "C=1"]
        candidate = {"Z": "1", "Y": "1", "B": "x", "A": "x"}
        first = check_env_contract("\n".join(lines), candidate)
        second = check_env_contract("\n".join(lines), dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            found(first),
            [
                (MISSING_KEY, "C"),
                (MISSING_KEY, "D"),
                (EXTRA_KEY, "Y"),
                (EXTRA_KEY, "Z"),
                (TYPE_MISMATCH, "A"),
                (TYPE_MISMATCH, "B"),
            ],
        )
        self.assertEqual(KINDS, (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH))

    def test_bad_candidates_raise_without_echoing_values(self) -> None:
        for bad in (["A"], {1: "hunter2"}, {"A": ["hunter2"]}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError) as caught:
                    check_env_contract("A=1", bad)  # type: ignore[arg-type]
                self.assertNotIn("hunter2", str(caught.exception))


class TestMasking(unittest.TestCase):
    def assert_masked(self, text: str, candidate: dict[str, str], raw: str) -> None:
        report = check_env_contract(text, candidate)
        self.assertIn(TYPE_MISMATCH, [item.kind for item in report.diagnostics])
        self.assertIn(MASK, report.format())
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_ordinary_value_is_shown(self) -> None:
        report = check_env_contract("PORT=1 # type: int", {"PORT": "abc"})
        self.assertEqual(report.format(), "type_mismatch: PORT must be of type int, got 'abc'")

    def test_sensitive_names_are_masked(self) -> None:
        for name in ("API_KEY", "DB_PASSWORD", "db_pass", "AUTH_TOKEN", "CLIENT_SECRET", "SENTRY_DSN", "LOGIN_PIN"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
                self.assert_masked(f"{name}=1 # type: int", {name: "hunter2"}, "hunter2")

    def test_ordinary_names_are_not_sensitive(self) -> None:
        for name in ("PORT", "DEBUG", "API_BASE", "SHIPPING_MODE", "PATH"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotation_is_sensitive_whatever_the_name(self) -> None:
        (variable,) = parse_env_example("STRIPE=hunter2 # type: secret")
        self.assertTrue(variable.sensitive)
        self.assertNotIn("hunter2", repr(variable))

    def test_empty_secret_is_reported_masked(self) -> None:
        report = check_env_contract("STRIPE=x # type: secret", {"STRIPE": ""})
        self.assertEqual(report.format(), "type_mismatch: STRIPE must be of type secret, got ***")

    def test_secret_repeated_in_an_ordinary_variable_is_masked(self) -> None:
        text = "PORT=1 # type: int\nSTRIPE=example-secret # type: secret"
        self.assert_masked(text, {"PORT": "x-hunter2", "STRIPE": "hunter2"}, "hunter2")
        self.assert_masked(text, {"PORT": "example-secret", "STRIPE": "x"}, "example-secret")
        self.assert_masked(text, {"PORT": "hunter2", "STRIPE": "x", "EXTRA_TOKEN": "hunter2"}, "hunter2")

    def test_url_credentials_are_masked(self) -> None:
        text = "DATABASE_URL=x # type: url"
        self.assert_masked(text, {"DATABASE_URL": "postgres://u:hunter2@db:bad"}, "hunter2")

    def test_no_secret_in_missing_or_extra_diagnostics(self) -> None:
        report = check_env_contract("STRIPE=hunter2 # type: secret", {"OTHER_TOKEN": "hunter3"})
        self.assertEqual(found(report), [(MISSING_KEY, "STRIPE"), (EXTRA_KEY, "OTHER_TOKEN")])
        for output in (report.format(), repr(report)):
            self.assertNotIn("hunter", output)


if __name__ == "__main__":
    unittest.main()
