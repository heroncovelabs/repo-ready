import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d25o1_122 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvContract,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
PORT=8000  # type: int
export DEBUG=false # type: bool
SERVICE_URL="https://example.com/#frag"  # type: url
SIGNING='abc # not a comment'  # type: secret
APP_NAME=Repo Ready # shown in the UI
"""

VALID = {
    "PORT": "-1",
    "DEBUG": "YES",
    "SERVICE_URL": "http://localhost:8080/x",
    "SIGNING": "anything",
    "APP_NAME": "",
}


class TestParsing(unittest.TestCase):
    def test_types_values_and_order(self) -> None:
        contract = parse_env_example(EXAMPLE)
        self.assertEqual(
            [(v.name, v.type, v.example, v.line) for v in contract.variables],
            [
                ("APP_NAME", None, "Repo Ready", 6),
                ("DEBUG", "bool", "false", 3),
                ("PORT", "int", "8000", 2),
                ("SERVICE_URL", "url", "https://example.com/#frag", 4),
                ("SIGNING", "secret", "abc # not a comment", 5),
            ],
        )

    def test_hash_and_escapes(self) -> None:
        contract = parse_env_example('A=x#y\nB= # type: int\nC="a\\"b\\n"\nD=#z\n')
        self.assertEqual([v.example for v in contract.variables], ["x#y", "", 'a"b\n', "#z"])
        self.assertEqual(contract.variables[1].type, "int")

    def test_bom_empty_and_duplicates(self) -> None:
        self.assertEqual(parse_env_example(""), EnvContract(()))
        contract = parse_env_example("\ufeffA=1 # type: secret\nA=2 # type: int\n")
        (spec,) = contract.variables
        self.assertEqual((spec.type, spec.example, spec.sensitive), ("int", "2", True))

    def test_errors_never_quote_content(self) -> None:
        for text in (
            "A=1\nhunter2\n",
            'A=1\nB="hunter2\n',
            'A=1\nB="x" hunter2\n',
            "A=1\nB=x # type: hunter2\n",
        ):
            with self.subTest(text=text):
                with self.assertRaises(EnvExampleError) as caught:
                    parse_env_example(text)
                self.assertTrue(str(caught.exception).startswith("line 2: "))
                self.assertNotIn("hunter2", str(caught.exception))

    def test_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]

    def test_load_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, ".env.example")
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(load_env_example(path), parse_env_example(EXAMPLE))
            path.write_bytes(b"A=\xff\n")
            with self.assertRaises(EnvExampleError):
                load_env_example(path)
            with self.assertRaises(FileNotFoundError):
                load_env_example(Path(directory, "absent"))


class TestChecking(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.format(), "ok: environment matches the contract")

    def test_missing_extra_and_mismatch_order(self) -> None:
        report = check_env_contract("Z=\nB= # type: int\nA=\n", {"Y": "1", "X": "2", "B": "no"})
        self.assertEqual(
            [(d.kind, d.key) for d in report.diagnostics],
            [(MISSING_KEY, "A"), (MISSING_KEY, "Z"), (EXTRA_KEY, "X"), (EXTRA_KEY, "Y"), (TYPE_MISMATCH, "B")],
        )
        self.assertEqual(
            report.format(),
            "missing required key: A\nmissing required key: Z\n"
            "extra undocumented key: X\nextra undocumented key: Y\n"
            "type mismatch for B: expected int, got 'no'",
        )
        self.assertFalse(report.ok)

    def test_type_errors(self) -> None:
        cases = {
            "int": ["", "1.5", " 1", "abc"],
            "bool": ["", "maybe", "2"],
            "url": ["", "example.com", "http://", "http://[bad", "http://h:port", "http://a b"],
        }
        for declared, values in cases.items():
            for value in values:
                with self.subTest(declared=declared, value=value):
                    report = check_env_contract(f"V= # type: {declared}", {"V": value})
                    (diagnostic,) = report.diagnostics
                    self.assertEqual((diagnostic.kind, diagnostic.expected_type), (TYPE_MISMATCH, declared))
                    self.assertEqual(diagnostic.value, value)

    def test_argument_errors(self) -> None:
        for contract, environ in ((1, {}), ("", []), ("", {1: "a"}), ("", {"A": 1})):
            with self.subTest(contract=contract, environ=environ):
                with self.assertRaises(TypeError):
                    check_env_contract(contract, environ)  # type: ignore[arg-type]


class TestMasking(unittest.TestCase):
    def assert_masked(self, template: str, environ: dict[str, str], raw: str) -> None:
        report = check_env_contract(template, environ)
        mismatches = [d for d in report.diagnostics if d.kind == TYPE_MISMATCH]
        self.assertEqual([d.value for d in mismatches], [MASK])
        self.assertIn(f"got {MASK}", report.format())
        self.assertNotIn(raw, report.format())
        self.assertNotIn(raw, repr(report))

    def test_sensitive_name(self) -> None:
        self.assert_masked("API_TOKEN= # type: int", {"API_TOKEN": "s3cr3t"}, "s3cr3t")

    def test_secret_annotation_is_sticky(self) -> None:
        self.assert_masked("V= # type: secret\nV= # type: int", {"V": "s3cr3t"}, "s3cr3t")

    def test_secret_copied_into_plain_key(self) -> None:
        self.assert_masked(
            "DB_PASSWORD=\nPORT= # type: int", {"DB_PASSWORD": "s3cr3t", "PORT": "x-s3cr3t"}, "s3cr3t"
        )

    def test_url_credentials(self) -> None:
        self.assert_masked("U= # type: int", {"U": "db://user:s3cr3t@host"}, "s3cr3t")

    def test_extra_and_example_values_hidden(self) -> None:
        report = check_env_contract("A=1", {"A": "1", "OTHER_SECRET": "s3cr3t"})
        self.assertEqual([d.value for d in report.diagnostics], [None])
        self.assertNotIn("s3cr3t", repr(report))
        self.assertNotIn("s3cr3t", repr(parse_env_example("API_KEY=s3cr3t")))

    def test_sensitive_names(self) -> None:
        for name in ("API_KEY", "password", "AUTH_TOKEN", "CLIENT_SECRET", "SSH_PRIVATE", "DB_PWD", "SENTRY_DSN"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "DEBUG", "MONKEY", "APP_NAME"):
            self.assertFalse(is_sensitive_name(name), name)


if __name__ == "__main__":
    unittest.main()
