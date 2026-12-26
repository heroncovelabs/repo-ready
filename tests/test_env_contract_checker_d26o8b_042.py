import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_d26o8b_042 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvExampleError,
    EnvVarSpec,
    check_env_contract,
    format_report,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
PORT=8080  # type: int
DEBUG="false" # type: bool
export SITE_URL='https://example.org' # type: url
SIGNING_SECRET= # type: secret
DB_PASSWORD=changeme
LOG_LEVEL=info # type: str, optional

"""


def valid_env():
    return {
        "APP_NAME": "demo",
        "PORT": "9000",
        "DEBUG": "yes",
        "SITE_URL": "https://example.com/app",
        "SIGNING_SECRET": "hunter2",
        "DB_PASSWORD": "hunter3",
    }


class ParseTests(unittest.TestCase):
    def test_parses_types_defaults_and_order(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            list(specs),
            ["APP_NAME", "PORT", "DEBUG", "SITE_URL", "SIGNING_SECRET", "DB_PASSWORD", "LOG_LEVEL"],
        )
        self.assertEqual(specs["APP_NAME"], EnvVarSpec("APP_NAME", "demo", "str", True, 2))
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "8080")
        self.assertEqual(specs["DEBUG"].default, "false")
        self.assertEqual(specs["DEBUG"].type, "bool")
        self.assertEqual(specs["SITE_URL"].default, "https://example.org")
        self.assertEqual(specs["SITE_URL"].type, "url")
        self.assertEqual(specs["SIGNING_SECRET"].default, "")
        self.assertEqual(specs["SIGNING_SECRET"].type, "secret")
        self.assertFalse(specs["LOG_LEVEL"].required)
        self.assertTrue(specs["PORT"].required)

    def test_quoted_values_keep_hashes_and_decode_escapes(self) -> None:
        specs = parse_env_example(
            'A="x # not a comment" # type: str\n'
            "B='raw \\n # kept'\n"
            'C="say \\"hi\\"\\n"\n'
            "D=abc#def\n"
            "E=#only-comment\n"
        )
        self.assertEqual(specs["A"].default, "x # not a comment")
        self.assertEqual(specs["B"].default, "raw \\n # kept")
        self.assertEqual(specs["C"].default, 'say "hi"\n')
        self.assertEqual(specs["D"].default, "abc#def")
        self.assertEqual(specs["E"].default, "")

    def test_comment_without_type_defaults_to_str(self) -> None:
        specs = parse_env_example("NAME=value # just a note\n")
        self.assertEqual(specs["NAME"].type, "str")
        self.assertEqual(specs["NAME"].default, "value")

    def test_errors_name_the_line(self) -> None:
        cases = {
            "A=1\nnot an entry\n": 2,
            "A=1 # type: float\n": 1,
            'A="open\n': 1,
            "A='open\n": 1,
            'A="x" trailing\n': 1,
            "A=1\nA=2\n": 2,
        }
        for text, line in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(EnvExampleError) as ctx:
                    parse_env_example(text)
                self.assertEqual(ctx.exception.line, line)
                self.assertIsInstance(ctx.exception, ValueError)

    def test_parse_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(parse_env_example_file(path), parse_env_example(EXAMPLE))


class CheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid_config_passes(self) -> None:
        report = check_env_contract(self.specs, valid_env())
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(format_report(report), "env contract: OK")

    def test_optional_key_may_be_present_or_absent(self) -> None:
        env = valid_env()
        env["LOG_LEVEL"] = "debug"
        self.assertTrue(check_env_contract(self.specs, env).ok)

    def test_missing_required_keys(self) -> None:
        env = valid_env()
        del env["PORT"]
        del env["APP_NAME"]
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(MISSING, "APP_NAME"), (MISSING, "PORT")],
        )

    def test_extra_undocumented_keys(self) -> None:
        env = valid_env()
        env["ZZZ_UNUSED"] = "1"
        env["AAA_STRAY"] = "2"
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [(EXTRA, "AAA_STRAY"), (EXTRA, "ZZZ_UNUSED")],
        )

    def test_type_mismatches(self) -> None:
        env = valid_env()
        env.update(PORT="eighty", DEBUG="maybe", SITE_URL="not a url", SIGNING_SECRET="")
        report = check_env_contract(self.specs, env)
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                (TYPE_MISMATCH, "DEBUG"),
                (TYPE_MISMATCH, "PORT"),
                (TYPE_MISMATCH, "SIGNING_SECRET"),
                (TYPE_MISMATCH, "SITE_URL"),
            ],
        )
        messages = {f.key: f.message for f in report.findings}
        self.assertIn("'eighty'", messages["PORT"])
        self.assertIn("expected an integer", messages["PORT"])
        self.assertIn("'maybe'", messages["DEBUG"])
        self.assertIn("expected a URL", messages["SITE_URL"])

    def test_valid_type_variants(self) -> None:
        specs = parse_env_example("N=1 # type: int\nB=1 # type: bool\nU=x # type: url\n")
        for n, b, u in [("-5", "TRUE", "postgres://db:5432/x"), ("+0", "off", "http://h")]:
            with self.subTest(n=n, b=b, u=u):
                self.assertTrue(check_env_contract(specs, {"N": n, "B": b, "U": u}).ok)

    def test_findings_are_deterministic_and_sorted(self) -> None:
        env = {"PORT": "x", "EXTRA_ONE": "1"}
        first = check_env_contract(self.specs, env)
        second = check_env_contract(self.specs, dict(reversed(list(env.items()))))
        self.assertEqual(first, second)
        keys = [f.key for f in first.findings]
        self.assertEqual(keys, sorted(keys))

    def test_non_string_value_rejected(self) -> None:
        env = valid_env()
        env["PORT"] = 9000
        with self.assertRaises(TypeError):
            check_env_contract(self.specs, env)

    def test_format_report_lists_findings(self) -> None:
        env = valid_env()
        del env["APP_NAME"]
        env["PORT"] = "x"
        text = format_report(check_env_contract(self.specs, env))
        self.assertEqual(
            text.splitlines(),
            [
                "env contract: 2 problem(s)",
                "- [missing] required key 'APP_NAME' is missing",
                "- [type_mismatch] 'PORT' (int): expected an integer, got 'x'",
            ],
        )


class MaskingTests(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        for name in ["DB_PASSWORD", "API_KEY", "github_token", "AWS_SECRET_ACCESS_KEY", "AUTH"]:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ["PORT", "MONKEY", "KEYBOARD_LAYOUT", "APP_NAME"]:
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_mask_value(self) -> None:
        secret_spec = EnvVarSpec("OPAQUE", "", "secret")
        self.assertEqual(mask_value("OPAQUE", "hunter2", secret_spec), repr(MASK))
        self.assertEqual(mask_value("DB_PASSWORD", "hunter2"), repr(MASK))
        self.assertEqual(mask_value("PORT", "80"), "'80'")

    def test_secret_annotated_value_never_appears(self) -> None:
        raw = "hunter2"
        specs = parse_env_example("OPAQUE= # type: secret\nAPI_TOKEN=1 # type: int\n")
        report = check_env_contract(specs, {"OPAQUE": raw, "API_TOKEN": raw})
        text = format_report(report)
        self.assertEqual([(f.kind, f.key) for f in report.findings], [(TYPE_MISMATCH, "API_TOKEN")])
        self.assertNotIn(raw, text)
        self.assertNotIn(raw, repr(report))
        self.assertIn(MASK, text)

    def test_sensitive_named_typed_values_are_masked(self) -> None:
        raw = "hunter2"
        specs = parse_env_example(
            "DB_PASSWORD=x # type: int\n"
            "SESSION_TIMEOUT=30 # type: int\n"
            "WEBHOOK_SECRET=x # type: url\n"
            "PRIVATE_FLAG=x # type: bool\n"
        )
        env = {
            "DB_PASSWORD": raw,
            "SESSION_TIMEOUT": raw,
            "WEBHOOK_SECRET": raw,
            "PRIVATE_FLAG": raw,
            "EXTRA_API_KEY": raw,
        }
        report = check_env_contract(specs, env)
        self.assertEqual(len(report.findings), 5)
        text = format_report(report)
        self.assertNotIn(raw, text)
        self.assertNotIn(raw, repr(report))
        self.assertEqual(text.count(MASK), 4)

    def test_empty_secret_value_reports_without_leaking(self) -> None:
        specs = parse_env_example("SIGNING_SECRET= # type: secret\n")
        report = check_env_contract(specs, {"SIGNING_SECRET": ""})
        self.assertEqual(report.findings[0].kind, TYPE_MISMATCH)
        self.assertIn(MASK, report.findings[0].message)


if __name__ == "__main__":
    unittest.main()
