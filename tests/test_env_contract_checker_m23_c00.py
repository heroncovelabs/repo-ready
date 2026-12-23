import json
import unittest

from repo_ready.env_contract_checker_m23_c00 import (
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

PORT=8000  # type: int
export DEBUG=false # type: bool
SITE="https://example.com/#top" # type: url
SESSION='change me' # type: secret
NAME="Repo # Ready"
"""

VALID = {
    "PORT": "8080",
    "DEBUG": "TRUE",
    "SITE": "https://example.org",
    "SESSION": "anything",
    "NAME": "",
}


class TestParse(unittest.TestCase):
    def test_comments_quotes_and_annotations(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(list(specs), ["PORT", "DEBUG", "SITE", "SESSION", "NAME"])
        self.assertEqual(
            [(spec.value, spec.type, spec.line) for spec in specs.values()],
            [
                ("8000", "int", 3),
                ("false", "bool", 4),
                ("https://example.com/#top", "url", 5),
                ("change me", "secret", 6),
                ("Repo # Ready", None, 7),
            ],
        )
        self.assertTrue(specs["SESSION"].secret)
        self.assertFalse(specs["PORT"].secret)

    def test_hash_and_empty_values(self) -> None:
        specs = parse_env_example('A=#abc\nB= # type: int\nC=a#b\nD="x \\"y\\""\n')
        self.assertEqual([spec.value for spec in specs.values()], ["#abc", "", "a#b", 'x "y"'])
        self.assertEqual(specs["B"].type, "int")

    def test_first_definition_wins_and_secret_is_kept(self) -> None:
        spec = parse_env_example("A=1 # type: int\nA=2 # type: secret\n")["A"]
        self.assertEqual((spec.value, spec.type, spec.secret), ("1", "int", True))

    def test_repr_hides_value(self) -> None:
        spec = parse_env_example("A=hunter2 # type: secret")["A"]
        self.assertNotIn("hunter2", repr(spec))

    def test_errors_name_line_without_content(self) -> None:
        for line in ("hunter2", 'A="hunter2', "A='x' hunter2", "A=x # type: hunter2"):
            with self.subTest(line=line):
                with self.assertRaises(EnvExampleError) as caught:
                    parse_env_example("# ok\n" + line)
                self.assertEqual(caught.exception.line, 2)
                self.assertNotIn("hunter2", str(caught.exception))

    def test_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestCheck(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.format(), "ok")

    def test_missing_and_extra_keys_are_ordered(self) -> None:
        report = check_env_contract("B=\nA=\n", {"Z": "1", "Y": "2"})
        self.assertEqual(
            [(f.kind, f.key, f.line) for f in report.findings],
            [(MISSING_KEY, "A", 2), (MISSING_KEY, "B", 1), (EXTRA_KEY, "Y", 0), (EXTRA_KEY, "Z", 0)],
        )
        self.assertFalse(report.ok)

    def test_type_errors(self) -> None:
        environ = {**VALID, "PORT": "8.5", "DEBUG": "maybe", "SITE": "example.org"}
        report = check_env_contract(EXAMPLE, environ)
        self.assertEqual(
            [(f.kind, f.key, f.expected_type, f.value) for f in report.findings],
            [
                (TYPE_MISMATCH, "DEBUG", "bool", "maybe"),
                (TYPE_MISMATCH, "PORT", "int", "8.5"),
                (TYPE_MISMATCH, "SITE", "url", "example.org"),
            ],
        )
        self.assertEqual(report.findings[1].message, "'PORT' expected type int, got '8.5'")

    def test_empty_and_malformed_values_mismatch(self) -> None:
        for kind, value in (("int", ""), ("bool", ""), ("url", "http://["), ("url", "http://a b")):
            with self.subTest(kind=kind, value=value):
                report = check_env_contract(f"A= # type: {kind}", {"A": value})
                self.assertEqual([f.kind for f in report.findings], [TYPE_MISMATCH])

    def test_bad_inputs(self) -> None:
        for environ in (["A"], {1: "x"}, {"A": 1}):
            with self.subTest(environ=environ):
                with self.assertRaises(TypeError):
                    check_env_contract("A=", environ)  # type: ignore[arg-type]


class TestMasking(unittest.TestCase):
    def assert_hidden(self, example: str, environ: dict[str, str], secret: str) -> None:
        report = check_env_contract(example, environ)
        self.assertFalse(report.ok)
        for output in (report.format(), repr(report), json.dumps(report.to_dict())):
            self.assertNotIn(secret, output)

    def test_sensitive_name_is_masked(self) -> None:
        report = check_env_contract("API_TOKEN= # type: int", {"API_TOKEN": "hunter2"})
        self.assertEqual(report.findings[0].value, MASK)
        self.assertEqual(report.findings[0].message, f"'API_TOKEN' expected type int, got {MASK}")
        self.assert_hidden("API_TOKEN= # type: int", {"API_TOKEN": "hunter2"}, "hunter2")

    def test_secret_copied_into_plain_key(self) -> None:
        self.assert_hidden(
            "A= # type: secret\nPORT= # type: int",
            {"A": "hunter2", "PORT": "x-hunter2"},
            "hunter2",
        )

    def test_example_and_extra_secrets_are_masked(self) -> None:
        self.assert_hidden("PASSWORD=hunter2\nN= # type: int", {"N": "hunter2"}, "hunter2")
        self.assert_hidden("N= # type: int", {"N": "hunter2", "DB_PASSWORD": "hunter2"}, "hunter2")

    def test_url_credentials_are_masked(self) -> None:
        self.assert_hidden("N= # type: int", {"N": "db://user:hunter2@host"}, "hunter2")

    def test_sensitive_names(self) -> None:
        for name in ("SECRET", "db_password", "GITHUB_TOKEN", "API_KEY", "apiKey", "SENTRY_DSN"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "MONKEY", "AUTHOR", "SITE"):
            self.assertFalse(is_sensitive_name(name), name)


if __name__ == "__main__":
    unittest.main()
