import json
import unittest

from repo_ready.env_contract_checker_m23_a00 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration

PORT=8080  # type: int
export DEBUG=false # type: bool
SERVICE_URL="https://example.com/#home" # type: url
SIGNING='change me # not a comment' # type: secret
APP_NAME="Repo \\"Ready\\""
"""

VALID = {
    "PORT": "-1",
    "DEBUG": "YES",
    "SERVICE_URL": "http://localhost:8000/x",
    "SIGNING": "s3cr3t-value",
    "APP_NAME": "",
}


class TestParse(unittest.TestCase):
    def test_types_values_and_lines(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            [(s.name, s.type, s.line, s.value) for s in specs.values()],
            [
                ("PORT", "int", 3, "8080"),
                ("DEBUG", "bool", 4, "false"),
                ("SERVICE_URL", "url", 5, "https://example.com/#home"),
                ("SIGNING", "secret", 6, "change me # not a comment"),
                ("APP_NAME", "str", 7, 'Repo "Ready"'),
            ],
        )

    def test_unquoted_hash_and_empty_value(self) -> None:
        specs = parse_env_example("\ufeffA=x#y\nB= # type: int\nC=")
        self.assertEqual((specs["A"].value, specs["B"].value, specs["C"].value), ("x#y", "", ""))
        self.assertEqual(specs["B"].type, "int")

    def test_duplicate_last_wins_but_secret_sticks(self) -> None:
        specs = parse_env_example("A=1 # type: secret\nA=2 # type: int")
        self.assertEqual((specs["A"].type, specs["A"].value), ("secret", "2"))

    def test_errors_do_not_quote_content(self) -> None:
        for line in ("hunter2", 'A="hunter2', "A='x' hunter2", "A=1 # type: hunter2"):
            with self.subTest(line=line):
                with self.assertRaises(EnvExampleError) as caught:
                    parse_env_example("# ok\n" + line)
                self.assertEqual(caught.exception.line, 2)
                self.assertNotIn("hunter2", str(caught.exception))

    def test_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]

    def test_repr_hides_values(self) -> None:
        self.assertNotIn("hunter2", repr(parse_env_example("TOKEN=hunter2")))


class TestCheck(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "ok")

    def test_missing_and_extra_are_sorted(self) -> None:
        report = check_env_contract("B=\nA=", {"Z": "1", "Y": "2"})
        self.assertFalse(report.ok)
        self.assertEqual(
            [(f.kind, f.name) for f in report.findings],
            [(MISSING_KEY, "A"), (MISSING_KEY, "B"), (EXTRA_KEY, "Y"), (EXTRA_KEY, "Z")],
        )
        self.assertEqual(report.format().splitlines()[0], "missing_key: required variable 'A' is missing")

    def test_type_errors(self) -> None:
        cases = {
            "int": ("", "1.5", " 1", "1_000", "abc"),
            "bool": ("", "maybe", "2"),
            "url": ("", "localhost", "http://", "http://host:port", "http://a b", "http://[x"),
        }
        for var_type, values in cases.items():
            for value in values:
                with self.subTest(var_type=var_type, value=value):
                    report = check_env_contract(f"V= # type: {var_type}", {"V": value})
                    (finding,) = report.findings
                    self.assertEqual(
                        (finding.kind, finding.expected, finding.value),
                        (TYPE_MISMATCH, var_type, value),
                    )

    def test_file_url_is_valid(self) -> None:
        self.assertTrue(check_env_contract("V= # type: url", {"V": "file:///tmp/a"}).ok)

    def test_invalid_environ(self) -> None:
        for environ in (["A"], {1: "x"}, {"A": 1}):
            with self.subTest(environ=environ), self.assertRaises(TypeError):
                check_env_contract("A=", environ)  # type: ignore[arg-type]


class TestMasking(unittest.TestCase):
    def assert_masked(self, example: str, environ: dict[str, str], raw: str) -> None:
        report = check_env_contract(example, environ)
        self.assertIn(MASK, report.format())
        for output in (report.format(), repr(report), json.dumps(report.to_dict())):
            self.assertNotIn(raw, output)

    def test_sensitive_name(self) -> None:
        self.assert_masked("API_TOKEN= # type: int", {"API_TOKEN": "hunter2"}, "hunter2")

    def test_secret_value_reused_elsewhere(self) -> None:
        self.assert_masked(
            "SIGNING= # type: secret\nPORT= # type: int",
            {"SIGNING": "hunter2", "PORT": "x-hunter2"},
            "hunter2",
        )

    def test_template_secret_and_undocumented_secret(self) -> None:
        self.assert_masked("SIGNING=hunter2 # type: secret\nP= # type: int", {"P": "hunter2"}, "hunter2")
        self.assert_masked("P= # type: int", {"P": "hunter2", "DB_PASSWORD": "hunter2"}, "hunter2")

    def test_url_credentials(self) -> None:
        self.assert_masked("U= # type: url", {"U": "http://me:hunter2@host:bad"}, "hunter2")

    def test_joined_and_numbered_names_are_masked(self) -> None:
        for name in ("PRIVATEKEY", "ACCESSKEY", "SSHKey", "DBPWD", "API_KEY2", "DB_PASS1"):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
                self.assert_masked(f"{name}= # type: int", {name: "hunter2"}, "hunter2")
                self.assert_masked("P= # type: int", {"P": "x-hunter2", name: "hunter2"}, "hunter2")

    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "apiKey", "DB_PASS", "GITHUB_TOKEN", "CLIENT_SECRET", "SENTRY_DSN"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "MONKEY", "AUTHOR", "COMPASS_DIR"):
            self.assertFalse(is_sensitive_name(name), name)


if __name__ == "__main__":
    unittest.main()
