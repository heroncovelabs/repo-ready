import json
import unittest

from repo_ready.env_contract_checker_d26o7c_181 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvContractReport,
    EnvKeySpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

TEMPLATE = """\
# Service settings
APP_NAME="demo app"  # shown in logs

PORT=8080  # type: int
DEBUG=false # type: bool
export BASE_URL='https://example.test' # type: url
SIGNING=  # type: secret
DB_PASSWORD=changeme
WORKERS=2  # type: int, optional
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "True",
    "BASE_URL": "https://svc.test:8443/path",
    "SIGNING": "sign-raw-value",
    "DB_PASSWORD": "db-raw-value",
}


def summary(report: EnvContractReport) -> list[tuple[str, str]]:
    return [(finding.kind, finding.key) for finding in report.findings]


def all_output(report: EnvContractReport) -> str:
    return "\n".join([report.render(), repr(report), json.dumps(report.to_dict())])


class TestParse(unittest.TestCase):
    def test_full_template(self) -> None:
        self.assertEqual(
            parse_env_example(TEMPLATE),
            (
                EnvKeySpec("APP_NAME", 2, "string", True, "demo app"),
                EnvKeySpec("PORT", 4, "int", True, "8080"),
                EnvKeySpec("DEBUG", 5, "bool", True, "false"),
                EnvKeySpec("BASE_URL", 6, "url", True, "https://example.test"),
                EnvKeySpec("SIGNING", 7, "secret", True, ""),
                EnvKeySpec("DB_PASSWORD", 8, "string", True, "changeme"),
                EnvKeySpec("WORKERS", 9, "int", False, "2"),
            ),
        )

    def test_empty_and_comment_only_templates(self) -> None:
        self.assertEqual(parse_env_example(""), ())
        self.assertEqual(parse_env_example("# A=1\n\n   # B=2\n"), ())

    def test_values(self) -> None:
        cases = {
            "K=a#b": "a#b",
            "K=a b # note": "a b",
            "K=": "",
            "K=# note": "",
            "K = spaced ": "spaced",
            "K=a=b": "a=b",
            'K="a # type: int"': "a # type: int",
            "K='a # b'# note": "a # b",
            r'K="say \"hi\"\n"': 'say "hi"\n',
            r"K='raw\n'": r"raw\n",
            r'K="\\n"': r"\n",
            "\ufeffK=bom\r": "bom",
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                (spec,) = parse_env_example(line)
                self.assertEqual((spec.name, spec.example, spec.type), ("K", expected, "string"))

    def test_annotations(self) -> None:
        cases = {
            "K=1 # type: int": ("int", True),
            "K=1 #type:INT": ("int", True),
            "K='1' # type: bool - a flag": ("bool", True),
            "K=1 # listening port, type: int": ("int", True),
            "K=x # note # type: secret": ("secret", True),
            "K=# type: secret": ("secret", True),
            "K=1 # type: int optional": ("int", False),
            "K=1 # optional, type: int": ("int", False),
            "K=1 # optional": ("string", False),
            "K=1 # type: url for the optional proxy": ("url", True),
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                (spec,) = parse_env_example(line)
                self.assertEqual((spec.type, spec.required), expected)

    def test_errors_name_the_line_but_not_its_content(self) -> None:
        cases = {
            "leaky": "line 2 is not a valid",
            "1K=leaky": "line 2 is not a valid",
            'K="leaky': "line 2 is not a valid",
            "K='leaky": "line 2 is not a valid",
            'K="leaky" tail': "line 2 is not a valid",
            "A=leaky": "line 2 redefines the key from line 1",
            "K=x # type: leaky": "line 2 has an unknown type",
            "K=leaky # type: url # type: secret": "line 2 has more than one type",
        }
        for line, message in cases.items():
            with self.subTest(line=line):
                with self.assertRaisesRegex(ValueError, message) as caught:
                    parse_env_example(f"A=1\n{line}\n")
                self.assertNotIn("leaky", str(caught.exception))

    def test_non_string_template(self) -> None:
        with self.assertRaises(TypeError):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestCheck(unittest.TestCase):
    def test_valid_config(self) -> None:
        report = check_env_contract(TEMPLATE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "environment matches .env.example")
        self.assertEqual(report.to_dict(), {"ok": True, "findings": []})

    def test_missing_required_keys(self) -> None:
        report = check_env_contract(TEMPLATE, {k: v for k, v in VALID.items() if k not in ("PORT", "DEBUG")})
        self.assertFalse(report.ok)
        self.assertEqual(summary(report), [(MISSING_KEY, "DEBUG"), (MISSING_KEY, "PORT")])
        self.assertEqual(report.findings[1].message, "required key 'PORT' (line 4) is not set")

    def test_optional_key_may_be_absent_or_empty_but_is_typed(self) -> None:
        self.assertTrue(check_env_contract(TEMPLATE, {**VALID, "WORKERS": ""}).ok)
        report = check_env_contract(TEMPLATE, {**VALID, "WORKERS": "many"})
        self.assertEqual(summary(report), [(TYPE_MISMATCH, "WORKERS")])

    def test_extra_keys_are_reported_without_their_value(self) -> None:
        report = check_env_contract(TEMPLATE, {**VALID, "ZED": "zed-raw", "EXTRA": "extra-raw"})
        self.assertEqual(summary(report), [(EXTRA_KEY, "EXTRA"), (EXTRA_KEY, "ZED")])
        self.assertEqual(report.findings[0].line, 0)
        self.assertEqual(report.findings[0].message, "key 'EXTRA' is not documented in .env.example")
        self.assertNotIn("-raw", all_output(report))

    def test_type_checks(self) -> None:
        cases: dict[str, tuple[list[object], list[object]]] = {
            "int": (["0", "-5", "+7", 42], ["", "1.5", "abc", "1_000", " 1", "\u0663", True]),
            "bool": (["true", "FALSE", "1", "0", "yes", "no", "On", "off", True], ["", "maybe", "2"]),
            "url": (
                ["https://a.test", "postgres://u:p@db:5432/x", "http://[::1]:80/"],
                ["", "a.test", "/path", "http://", "http://a b", "http://a:port", "http://[bad"],
            ),
            "secret": (["anything"], [""]),
        }
        for expected, (good, bad) in cases.items():
            for value in good + bad:
                with self.subTest(type=expected, value=value):
                    report = check_env_contract(f"K=  # type: {expected}", {"K": value})
                    self.assertEqual(summary(report), [] if value in good else [(TYPE_MISMATCH, "K")])

    def test_type_mismatch_message(self) -> None:
        report = check_env_contract(TEMPLATE, {**VALID, "PORT": "http"})
        self.assertEqual(report.render(), "type_mismatch: key 'PORT' (line 4) expects int, got 'http'")

    def test_unannotated_key_accepts_any_string(self) -> None:
        self.assertTrue(check_env_contract("K=1", {"K": ""}).ok)

    def test_order_is_independent_of_input_order(self) -> None:
        template = "B=1 # type: int\nA=1 # type: int\nM=\nC=\n"
        candidate = {"Z": "1", "B": "x", "Y": "1", "A": "x"}
        report = check_env_contract(template, candidate)
        self.assertEqual(
            summary(report),
            [
                (MISSING_KEY, "C"),
                (MISSING_KEY, "M"),
                (EXTRA_KEY, "Y"),
                (EXTRA_KEY, "Z"),
                (TYPE_MISMATCH, "A"),
                (TYPE_MISMATCH, "B"),
            ],
        )
        self.assertEqual(check_env_contract(template, dict(reversed(candidate.items()))), report)

    def test_bad_candidates_raise_without_values(self) -> None:
        for candidate in (None, [("K", "v")], {1: "v"}):
            with self.subTest(candidate=candidate), self.assertRaises(TypeError):
                check_env_contract("K=", candidate)  # type: ignore[arg-type]
        with self.assertRaises(TypeError) as caught:
            check_env_contract("API_KEY=", {"API_KEY": ["leaky"]})
        self.assertNotIn("leaky", str(caught.exception))


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self) -> None:
        sensitive = [
            "API_KEY", "apiKey", "KEY2", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "DB_PASSWORD",
            "PGPASS", "MYSQL_PWD", "dbPassOld", "OAUTH", "SENTRY_DSN", "CREDENTIALS", "PIN",
        ]
        for name in sensitive:
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "DEBUG", "BASE_URL", "KEYBOARD", "PASSENGERS", "AUTHOR", "SPINNER"):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_sensitive_named_mismatch_is_masked(self) -> None:
        for kind in ("int", "bool", "url"):
            with self.subTest(kind=kind):
                report = check_env_contract(f"API_KEY=1 # type: {kind}", {"API_KEY": "raw-value"})
                self.assertEqual(summary(report), [(TYPE_MISMATCH, "API_KEY")])
                self.assertIn(MASK, report.findings[0].message)
                self.assertNotIn("raw-value", all_output(report))

    def test_secret_annotation_is_masked(self) -> None:
        report = check_env_contract("SIGNING= # type: secret", {"SIGNING": ""})
        self.assertTrue(report.findings[0].message.endswith(f"expects secret, got {MASK}"))

    def test_mask_does_not_reveal_length(self) -> None:
        template = "API_KEY=1 # type: int"
        self.assertEqual(
            check_env_contract(template, {"API_KEY": "x"}),
            check_env_contract(template, {"API_KEY": "x" * 50}),
        )

    def test_secret_copied_into_another_key_is_masked(self) -> None:
        template = "SIGNING= # type: secret\nPORT=1 # type: int\n"
        for candidate in (
            {"SIGNING": "raw-value", "PORT": "x-raw-value-y"},
            {"SIGNING": "other", "PORT": "raw-value", "EXTRA_TOKEN": "raw-value"},
        ):
            with self.subTest(candidate=candidate):
                report = check_env_contract(template, candidate)
                self.assertIn((TYPE_MISMATCH, "PORT"), summary(report))
                self.assertNotIn("raw-value", all_output(report))

    def test_template_secret_copied_into_another_key_is_masked(self) -> None:
        template = "SIGNING=raw-value # type: secret\nPORT=1 # type: int\n"
        for candidate in ({"PORT": "raw-value"}, {"SIGNING": "other", "PORT": "raw-value"}):
            with self.subTest(candidate=candidate):
                report = check_env_contract(template, candidate)
                self.assertIn((TYPE_MISMATCH, "PORT"), summary(report))
                self.assertNotIn("raw-value", all_output(report))

    def test_url_credentials_are_masked(self) -> None:
        report = check_env_contract("DB_URL= # type: url", {"DB_URL": "postgres//user:raw-value@db"})
        self.assertEqual(summary(report), [(TYPE_MISMATCH, "DB_URL")])
        self.assertNotIn("raw-value", all_output(report))

    def test_no_secret_leaks_from_a_failing_report(self) -> None:
        candidate = {**VALID, "PORT": "bad", "EXTRA_TOKEN": "extra-raw-value"}
        del candidate["DEBUG"]
        report = check_env_contract(TEMPLATE, candidate)
        self.assertEqual(len(report.findings), 3)
        self.assertNotIn("raw-value", all_output(report))

    def test_spec_repr_hides_the_example_value(self) -> None:
        self.assertNotIn("changeme", repr(parse_env_example(TEMPLATE)))


if __name__ == "__main__":
    unittest.main()
