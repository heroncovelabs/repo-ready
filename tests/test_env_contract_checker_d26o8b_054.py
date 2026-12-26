import json
import textwrap
import unittest
from dataclasses import FrozenInstanceError

from repo_ready import env_contract_checker_d26o8b_054 as checker
from repo_ready.env_contract_checker_d26o8b_054 import (
    KINDS,
    MASK,
    TYPES,
    EnvContractReport,
    EnvExampleError,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = textwrap.dedent("""\
    # Service settings

    PORT=8080 # type: int
    DEBUG=false # type: bool
    BASE_URL="https://example.test/#home" # type: url
    SIGNING=change-me # type: secret
    DB_PASSWORD='change me'
    GREETING=hello
    WORKERS=4 # type: int, optional
    """)

VALID = {
    "PORT": "9000",
    "DEBUG": "TRUE",
    "BASE_URL": "https://prod.test:8443/app",
    "SIGNING": "s1gn1ng-raw",
    "DB_PASSWORD": "hunter2-raw",
    "GREETING": "",
}


def only(text: str) -> EnvVarSpec:
    """Parse a template that documents exactly one variable."""
    (spec,) = parse_env_example(text)
    return spec


def pairs(report: EnvContractReport) -> list[tuple[str, str]]:
    """Return the ``(kind, variable)`` pair of every finding."""
    return [(finding.kind, finding.variable) for finding in report.findings]


def all_output(report: EnvContractReport) -> str:
    """Return every textual form of a report."""
    return "\n".join([repr(report), str(report), report.render(), json.dumps(report.to_dict())])


class TestModuleSurface(unittest.TestCase):
    def test_exports_exist(self) -> None:
        for name in checker.__all__:
            self.assertTrue(hasattr(checker, name), name)

    def test_constants(self) -> None:
        self.assertEqual(TYPES, ("int", "bool", "url", "secret"))
        self.assertEqual(KINDS, ("missing_key", "extra_key", "type_mismatch"))


class TestParsing(unittest.TestCase):
    def test_full_template(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(
            [(s.name, s.type, s.required, s.sensitive, s.line, s.example) for s in specs],
            [
                ("PORT", "int", True, False, 3, "8080"),
                ("DEBUG", "bool", True, False, 4, "false"),
                ("BASE_URL", "url", True, False, 5, "https://example.test/#home"),
                ("SIGNING", "secret", True, True, 6, "change-me"),
                ("DB_PASSWORD", "string", True, True, 7, "change me"),
                ("GREETING", "string", True, False, 8, "hello"),
                ("WORKERS", "int", False, False, 9, "4"),
            ],
        )

    def test_empty_and_comment_only_templates(self) -> None:
        for text in ("", "\n\n", "  # note\n#type: int\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_env_example(text), ())

    def test_values(self) -> None:
        cases = {
            "A=": "",
            "A= # note": "",
            "A=# note": "",
            "A=x#y": "x#y",
            "A=x\t# note": "x",
            "A = spaced out ": "spaced out",
            "export A=x": "x",
            "A=b=c": "b=c",
            "A=''": "",
            'A="x # y"#note': "x # y",
            r"A='x\n$y'": r"x\n$y",
            r'A="a\nb\r\t\"c\"\\\$\q"': 'a\nb\r\t"c"\\$\\q',
            "A=naïve-✓": "naïve-✓",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(only(text).example, expected)

    def test_bom_and_all_newline_styles(self) -> None:
        specs = parse_env_example("\ufeffA=1\r\nB=2\rC=3\nD=4")
        self.assertEqual([(s.name, s.example, s.line) for s in specs], [("A", "1", 1), ("B", "2", 2), ("C", "3", 3), ("D", "4", 4)])

    def test_annotations(self) -> None:
        cases = {
            "A=1 # type: int": ("int", True),
            "A=1 #type:INT": ("int", True),
            "A='1' # Type : bool": ("bool", True),
            'A="u" # type: url (public address)': ("url", True),
            "A= # type: secret": ("secret", True),
            "A=1 # login value # type: secret": ("secret", True),
            "A=1 # listening port, type: int; optional": ("int", False),
            "A=1 # optional": ("string", False),
            "A=1 # an optional extra": ("string", True),
            "A=1 # content type: json": ("string", True),
            "A='# type: int'": ("string", True),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                spec = only(text)
                self.assertEqual((spec.type, spec.required), expected)

    def test_malformed_lines_raise_without_quoting_content(self) -> None:
        cases = (
            "leaky-raw",
            "=leaky-raw",
            "1A=leaky-raw",
            "MY KEY=leaky-raw",
            "A='leaky-raw",
            'A="leaky-raw',
            'A="leaky-raw\\"',
            "A='leaky-raw' trailing",
            "A=1 # type: leaky-raw",
            "A=1 # type:",
            "A=1 # type: int|bool",
            "A=leaky-raw # type: int # type: secret",
        )
        for line in cases:
            with self.subTest(line=line):
                with self.assertRaises(EnvExampleError) as caught:
                    parse_env_example(f"OK=1\n{line}\n")
                self.assertEqual(caught.exception.line, 2)
                self.assertTrue(str(caught.exception).startswith("line 2: "))
                self.assertNotIn("leaky-raw", str(caught.exception))

    def test_duplicate_key_raises(self) -> None:
        with self.assertRaisesRegex(EnvExampleError, "line 3: A is already defined on line 1"):
            parse_env_example("A=1\nB=2\nA=3\n")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(EnvExampleError, ValueError))

    def test_non_string_text_raises(self) -> None:
        for bad in (None, b"A=1", 3):
            with self.subTest(bad=bad), self.assertRaisesRegex(TypeError, "must be a string"):
                parse_env_example(bad)  # type: ignore[arg-type]


class TestSensitiveNames(unittest.TestCase):
    def test_sensitive(self) -> None:
        for name in (
            "API_KEY", "apiKey", "APIKEY", "api-key", "DB_PASS", "DBPASS", "PGPASSWORD", "db_passwd",
            "GITHUB_TOKEN", "CLIENTSECRET", "SENTRY_DSN", "BASIC_AUTH", "privateKey", "AWS_CREDENTIALS",
        ):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))

    def test_not_sensitive(self) -> None:
        for name in ("PORT", "MONKEY", "KEYBOARD", "AUTHOR", "SPINNER", "BASE_URL", ""):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_non_string_raises(self) -> None:
        with self.assertRaisesRegex(TypeError, "name must be a string"):
            is_sensitive_name(None)  # type: ignore[arg-type]


class TestContract(unittest.TestCase):
    def test_valid_candidate(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "environment contract: ok")
        self.assertEqual(report.to_dict(), {"ok": True, "findings": []})

    def test_empty_contract_and_candidate(self) -> None:
        self.assertTrue(check_env_contract("", {}).ok)

    def test_missing_keys(self) -> None:
        report = check_env_contract(EXAMPLE, {})
        self.assertFalse(report.ok)
        self.assertEqual(
            pairs(report),
            [("missing_key", n) for n in ("BASE_URL", "DB_PASSWORD", "DEBUG", "GREETING", "PORT", "SIGNING")],
        )
        self.assertEqual((report.findings[4].line, report.findings[4].value), (3, ""))
        self.assertEqual(report.findings[4].message, "'PORT' is required by line 3 but not set")

    def test_names_are_case_sensitive(self) -> None:
        report = check_env_contract("PORT=1", {"port": "1"})
        self.assertEqual(pairs(report), [("missing_key", "PORT"), ("extra_key", "port")])

    def test_extra_keys(self) -> None:
        report = check_env_contract("", {"B": "xyz", "A\nB": "1"})
        self.assertEqual(pairs(report), [("extra_key", "A\nB"), ("extra_key", "B")])
        self.assertEqual(report.findings[1].line, 0)
        self.assertEqual(report.findings[1].message, "'B' is set to <3 character(s)> but not documented")
        self.assertEqual(len(report.render().splitlines()), 3)

    def test_ignore_extra(self) -> None:
        report = check_env_contract("PORT=1 # type: int", {"PATH": "/bin", "HOME": "/", "PORT": "x"}, ignore_extra=["PATH", "PORT"])
        self.assertEqual(pairs(report), [("extra_key", "HOME"), ("type_mismatch", "PORT")])

    def test_type_values(self) -> None:
        cases = {
            "int": (["0", "-1", "+7", "9" * 5000], ["", "1.5", "abc", "1_000", " 1", "1\n", "٣"]),
            "bool": (["true", "False", "1", "0", "YES", "no", "on", "off"], ["", "2", "maybe", "true "]),
            "url": (
                ["https://a.test", "postgres://u:p@db:5432/x", "http://[::1]:80/"],
                ["", "a.test", "/path", "https://", "mailto:a@b.test", "http://a b", "http://a.test\n",
                 "http://a.test:port", "http://a.test:99999", "http://[::1"],
            ),
            "secret": (["x", " "], [""]),
        }
        for var_type, (valid, invalid) in cases.items():
            for value in valid:
                with self.subTest(type=var_type, valid=value[:20]):
                    self.assertTrue(check_env_contract(f"A= # type: {var_type}", {"A": value}).ok)
            for value in invalid:
                with self.subTest(type=var_type, invalid=value):
                    report = check_env_contract(f"A= # type: {var_type}", {"A": value})
                    self.assertEqual(pairs(report), [("type_mismatch", "A")])

    def test_type_mismatch_details(self) -> None:
        (finding,) = check_env_contract("\nPORT=1 # type: int", {"PORT": "http"}).findings
        self.assertEqual((finding.line, finding.value), (2, "<4 character(s)>"))
        self.assertEqual(finding.message, "'PORT' must be a valid int (line 2), got <4 character(s)>")

    def test_optional_variable(self) -> None:
        example = "N=1 # type: int, optional"
        self.assertTrue(check_env_contract(example, {}).ok)
        self.assertTrue(check_env_contract(example, {"N": ""}).ok)
        self.assertEqual(pairs(check_env_contract(example, {"N": "x"})), [("type_mismatch", "N")])

    def test_output_is_ordered_and_independent_of_input_order(self) -> None:
        example = "Z=1 # type: int\nM=\nA=1 # type: int"
        candidate = {"Z": "x", "Y": "1", "A": "x", "B": "1"}
        report = check_env_contract(example, candidate)
        self.assertEqual(
            pairs(report),
            [("missing_key", "M"), ("extra_key", "B"), ("extra_key", "Y"), ("type_mismatch", "A"), ("type_mismatch", "Z")],
        )
        reordered = check_env_contract(example, dict(reversed(list(candidate.items()))))
        self.assertEqual(all_output(reordered), all_output(report))

    def test_render_and_to_dict(self) -> None:
        report = check_env_contract("A=1", {})
        self.assertEqual(
            report.render(),
            "environment contract: 1 problem(s)\n[missing_key] 'A' is required by line 1 but not set",
        )
        self.assertEqual(
            report.to_dict(),
            {
                "ok": False,
                "findings": [
                    {
                        "kind": "missing_key",
                        "variable": "A",
                        "line": 1,
                        "value": "",
                        "message": "'A' is required by line 1 but not set",
                    }
                ],
            },
        )

    def test_report_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            check_env_contract("", {}).findings = ()  # type: ignore[misc]


class TestMasking(unittest.TestCase):
    def test_sensitive_names_are_masked_in_every_output(self) -> None:
        example = "API_TOKEN=example-raw # type: int\nAUTH=example-raw # type: url\n"
        candidate = {"API_TOKEN": "raw-one", "AUTH": "raw-two", "dbPassword": "raw-three"}
        report = check_env_contract(example, candidate)
        self.assertEqual(
            pairs(report),
            [("extra_key", "dbPassword"), ("type_mismatch", "API_TOKEN"), ("type_mismatch", "AUTH")],
        )
        self.assertEqual([finding.value for finding in report.findings], [MASK] * 3)
        output = all_output(report)
        self.assertIn(MASK, output)
        for raw in ("example-raw", *candidate.values()):
            self.assertNotIn(raw, output)

    def test_secret_annotation_masks_an_innocent_name(self) -> None:
        (finding,) = check_env_contract("SIGNING= # type: secret", {"SIGNING": ""}).findings
        self.assertEqual(finding.value, MASK)
        self.assertIn(MASK, finding.message)

    def test_mask_does_not_reveal_length(self) -> None:
        reports = [check_env_contract("", {"API_KEY": value}) for value in ("", "x", "x" * 100)]
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(reports[1], reports[2])

    def test_other_values_are_never_shown_raw(self) -> None:
        candidate = {"DATABASE_URL": "postgres://u:raw-pass@db:bad", "NOTE": "raw-note"}
        output = all_output(check_env_contract("DATABASE_URL= # type: url", candidate))
        self.assertNotIn("raw-pass", output)
        self.assertNotIn("raw-note", output)

    def test_spec_repr_hides_the_example_value(self) -> None:
        self.assertNotIn("example-raw", repr(parse_env_example("API_KEY=example-raw")))


class TestArgumentValidation(unittest.TestCase):
    def test_candidate_must_be_a_mapping(self) -> None:
        for bad in (None, [("A", "1")], "A=1"):
            with self.subTest(bad=bad), self.assertRaisesRegex(TypeError, "candidate must be a mapping"):
                check_env_contract("", bad)  # type: ignore[arg-type]

    def test_candidate_keys(self) -> None:
        with self.assertRaisesRegex(TypeError, "keys must be strings, got int"):
            check_env_contract("", {1: "x"})  # type: ignore[dict-item]
        with self.assertRaisesRegex(ValueError, "keys must not be empty"):
            check_env_contract("", {"": "x"})

    def test_candidate_value_error_does_not_leak(self) -> None:
        with self.assertRaisesRegex(TypeError, "'API_KEY' must be a string, got bytes") as caught:
            check_env_contract("", {"API_KEY": b"raw-bytes"})  # type: ignore[dict-item]
        self.assertNotIn("raw-bytes", str(caught.exception))

    def test_ignore_extra_type(self) -> None:
        for bad in ("PATH", b"PATH", None, 3):
            with self.subTest(bad=bad), self.assertRaisesRegex(TypeError, "iterable of names"):
                check_env_contract("", {}, ignore_extra=bad)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "names must be strings, got int"):
            check_env_contract("", {}, ignore_extra=[1])  # type: ignore[list-item]

    def test_template_errors_propagate(self) -> None:
        with self.assertRaises(EnvExampleError):
            check_env_contract("not an assignment", {})
        with self.assertRaises(TypeError):
            check_env_contract(None, {})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
