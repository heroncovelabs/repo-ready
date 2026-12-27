import unittest
from dataclasses import FrozenInstanceError

from repo_ready import env_contract_checker_d27n2_080 as checker
from repo_ready.env_contract_checker_d27n2_080 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export DATABASE_URL=postgres://localhost:5432/app  # type: url
PORT=8000  # type: int, optional
DEBUG='false'  # type: bool

APP_NAME="Repo # Ready"  # shown in the UI
SIGNING_SALT=changeme  # type: secret
API_TOKEN=
"""

VALID = {
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "PORT": "8080",
    "DEBUG": "true",
    "APP_NAME": "Repo Ready",
    "SIGNING_SALT": "hunter2",
    "API_TOKEN": "hunter3",
}


def kinds(report: checker.EnvContractReport) -> list[tuple[str, str]]:
    return [(d.kind, d.key) for d in report.diagnostics]


def all_output(report: checker.EnvContractReport) -> str:
    return "\n".join([report.render(), repr(report)])


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_specs_are_frozen(self) -> None:
        spec = parse_env_example("PORT=1")[0]
        with self.assertRaises(FrozenInstanceError):
            spec.key = "OTHER"  # type: ignore[misc]


class TestParse(unittest.TestCase):
    def test_parses_keys_types_and_values(self) -> None:
        specs = {spec.key: spec for spec in parse_env_example(EXAMPLE)}
        self.assertEqual(
            list(specs),
            ["DATABASE_URL", "PORT", "DEBUG", "APP_NAME", "SIGNING_SALT", "API_TOKEN"],
        )
        self.assertEqual(specs["DATABASE_URL"].type, "url")
        self.assertEqual(specs["DATABASE_URL"].example, "postgres://localhost:5432/app")
        self.assertEqual(specs["DATABASE_URL"].line, 2)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertFalse(specs["PORT"].required)
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["DEBUG"].example, "false")
        self.assertEqual(specs["APP_NAME"].type, "str")
        self.assertEqual(specs["APP_NAME"].example, "Repo # Ready")
        self.assertTrue(specs["APP_NAME"].required)
        self.assertEqual(specs["SIGNING_SALT"].type, "secret")
        self.assertEqual(specs["API_TOKEN"].example, "")

    def test_double_quote_escapes(self) -> None:
        spec = parse_env_example('GREETING="say \\"hi\\"\\nbye"')[0]
        self.assertEqual(spec.example, 'say "hi"\nbye')

    def test_unquoted_hash_without_space_is_value(self) -> None:
        self.assertEqual(parse_env_example("COLOR=#fff#x # note")[0].example, "#fff#x")

    def test_type_name_is_case_insensitive(self) -> None:
        self.assertEqual(parse_env_example("N=1 # type: INT")[0].type, "int")

    def test_annotation_amid_comment_text(self) -> None:
        spec = parse_env_example("N=1 # listen port; type: int (optional)")[0]
        self.assertEqual((spec.type, spec.required), ("int", False))

    def test_errors_do_not_echo_line(self) -> None:
        cases = [
            "not a pair hunter2",
            'X="hunter2',
            "X='hunter2",
            'X="a" hunter2',
            "X=1\nX=2",
            "X=1 # type: float",
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as ctx:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(None)  # type: ignore[arg-type]

    def test_example_value_hidden_from_repr(self) -> None:
        spec = parse_env_example("SIGNING_SALT=hunter2 # type: secret")[0]
        self.assertNotIn("hunter2", repr(spec))
        self.assertTrue(spec.sensitive)


class TestCheck(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.diagnostics, ())
        self.assertEqual(report.render(), "env contract: ok")

    def test_optional_key_may_be_absent(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k != "PORT"}
        self.assertTrue(check_env_contract(EXAMPLE, candidate).ok)

    def test_accepts_parsed_specs(self) -> None:
        self.assertTrue(check_env_contract(parse_env_example(EXAMPLE), VALID).ok)

    def test_missing_required_keys(self) -> None:
        candidate = {k: v for k, v in VALID.items() if k not in ("DEBUG", "API_TOKEN")}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(report.ok)
        self.assertEqual(kinds(report), [(MISSING_KEY, "API_TOKEN"), (MISSING_KEY, "DEBUG")])

    def test_extra_keys(self) -> None:
        candidate = dict(VALID, ZETA="1", HOME="/root")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(kinds(report), [(EXTRA_KEY, "HOME"), (EXTRA_KEY, "ZETA")])
        allowed = check_env_contract(EXAMPLE, candidate, allow_extra=["HOME", "ZETA"])
        self.assertTrue(allowed.ok)

    def test_extra_sensitive_key_value_not_shown(self) -> None:
        report = check_env_contract(EXAMPLE, dict(VALID, STRAY_PASSWORD="hunter9"))
        self.assertEqual(kinds(report), [(EXTRA_KEY, "STRAY_PASSWORD")])
        self.assertNotIn("hunter9", all_output(report))

    def test_type_mismatches(self) -> None:
        candidate = dict(VALID, PORT="eighty", DEBUG="maybe", DATABASE_URL="localhost")
        report = check_env_contract(EXAMPLE, candidate)
        self.assertEqual(
            kinds(report),
            [(TYPE_MISMATCH, "DATABASE_URL"), (TYPE_MISMATCH, "DEBUG"), (TYPE_MISMATCH, "PORT")],
        )
        port = report.diagnostics[2]
        self.assertEqual(port.value, "eighty")
        self.assertEqual(port.message, "PORT: expected int, got 'eighty'")

    def test_type_acceptance(self) -> None:
        specs = parse_env_example("N=0 # type: int\nB=0 # type: bool\nU=x # type: url")
        for n, b, u in [("-3", "YES", "https://example.com/x"), ("+7", "off", "redis://h:6379")]:
            with self.subTest(n=n, b=b, u=u):
                self.assertTrue(check_env_contract(specs, {"N": n, "B": b, "U": u}).ok)
        for n, b, u in [("", "", ""), ("1.5", "2", "https://"), ("1e3", "y", "/path")]:
            with self.subTest(n=n, b=b, u=u):
                report = check_env_contract(specs, {"N": n, "B": b, "U": u})
                self.assertEqual(len(report.diagnostics), 3)

    def test_combined_report_is_sorted_and_deterministic(self) -> None:
        candidate = dict(VALID, PORT="x", EXTRA="1")
        del candidate["APP_NAME"]
        first = check_env_contract(EXAMPLE, candidate)
        second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            kinds(first),
            [(MISSING_KEY, "APP_NAME"), (TYPE_MISMATCH, "PORT"), (EXTRA_KEY, "EXTRA")],
        )
        self.assertEqual(
            first.render(),
            "env contract: 3 problem(s)\n"
            "- [missing_key] APP_NAME: required key is missing\n"
            "- [type_mismatch] PORT: expected int, got 'x'\n"
            "- [extra_key] EXTRA: key is not documented in .env.example",
        )

    def test_rejects_bad_candidate(self) -> None:
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, [("PORT", "1")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError) as ctx:
            check_env_contract(EXAMPLE, {"PORT": 1})  # type: ignore[dict-item]
        self.assertNotIn("1", str(ctx.exception))


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["API_KEY", "db_password", "GITHUB_TOKEN", "AUTH", "AWS_SECRET_ACCESS_KEY"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "KEYBOARD_LAYOUT", "MONKEY", "DATABASE_URL"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_secret_annotated_blank_value_masked(self) -> None:
        specs = parse_env_example("COLOR=x # type: secret")
        self.assertTrue(specs[0].sensitive)
        report = check_env_contract(specs, {"COLOR": " \t "})
        self.assertEqual(kinds(report), [(TYPE_MISMATCH, "COLOR")])
        self.assertEqual(report.diagnostics[0].value, MASK)
        self.assertEqual(report.diagnostics[0].message, f"COLOR: expected secret, got {MASK}")
        self.assertNotIn("\t", all_output(report))

    def test_sensitive_name_mismatch_masked(self) -> None:
        raw = "AKIA" + "ABCD" * 4
        specs = parse_env_example("DB_PASSWORD_TTL=60 # type: int\nAPI_KEY=x # type: url")
        report = check_env_contract(specs, {"DB_PASSWORD_TTL": raw, "API_KEY": raw})
        self.assertEqual(len(report.diagnostics), 2)
        for diagnostic in report.diagnostics:
            self.assertEqual(diagnostic.value, MASK)
            self.assertIn(MASK, diagnostic.message)
        self.assertNotIn(raw, all_output(report))

    def test_secret_values_never_in_output(self) -> None:
        spec = EnvVarSpec("COLOR", type="secret")
        self.assertTrue(spec.sensitive)
        report = check_env_contract([spec], {"COLOR": "hunter2", "SESSION_SECRET": "hunter2"})
        self.assertEqual(kinds(report), [(EXTRA_KEY, "SESSION_SECRET")])
        self.assertNotIn("hunter2", all_output(report))


if __name__ == "__main__":
    unittest.main()
