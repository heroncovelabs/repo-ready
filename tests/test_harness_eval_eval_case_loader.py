import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.harness_eval_eval_case_loader import (
    DEFAULT_TIMEOUT_SECONDS,
    SuiteValidationError,
    load_suite,
    parse_suite,
)


def case(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "schema_version": 1,
        "case_id": "case-1",
        "prompt": "Fix the failing test.",
        "repo_visibility": "public repo",
        "verify_command": ["python", "-m", "pytest", "-q"],
    }
    record.update(overrides)
    return record


def jsonl(*records: object) -> str:
    return "\n".join(json.dumps(record) for record in records) + "\n"


class SuiteTestCase(unittest.TestCase):
    def errors(self, text: str) -> tuple[str, ...]:
        with self.assertRaises(SuiteValidationError) as caught:
            parse_suite(text, source="suite.jsonl")
        return caught.exception.errors


class TestValidSuites(SuiteTestCase):
    def test_defaults(self) -> None:
        (loaded,) = parse_suite(jsonl(case())).cases
        self.assertEqual(loaded.case_id, "case-1")
        self.assertEqual(loaded.verify_command, ("python", "-m", "pytest", "-q"))
        self.assertEqual(loaded.allowed_paths, ())
        self.assertEqual(loaded.immutable_paths, ())
        self.assertEqual(loaded.timeout_seconds, DEFAULT_TIMEOUT_SECONDS)
        self.assertEqual(loaded.tags, ())

    def test_all_fields(self) -> None:
        record = case(
            repo_visibility="private repo",
            allowed_paths=["src/b.py", "src/a.py"],
            immutable_paths=["pyproject.toml"],
            timeout_seconds=3600,
            tags=["z", "a"],
        )
        (loaded,) = parse_suite(jsonl(record)).cases
        self.assertEqual(loaded.repo_visibility, "private repo")
        self.assertEqual(loaded.allowed_paths, ("src/a.py", "src/b.py"))
        self.assertEqual(loaded.immutable_paths, ("pyproject.toml",))
        self.assertEqual(loaded.timeout_seconds, 3600)
        self.assertEqual(loaded.tags, ("a", "z"))

    def test_blank_lines_crlf_and_unicode_line_separator(self) -> None:
        line = json.dumps(case(prompt="one\u2028two"), ensure_ascii=False)
        (loaded,) = parse_suite(f"\r\n  \r\n{line}\r\n\n").cases
        self.assertEqual(loaded.prompt, "one\u2028two")

    def test_order_and_digest_are_independent_of_layout(self) -> None:
        first = case(case_id="a", tags=["x", "y"])
        second = case(case_id="b")
        reordered = dict(reversed(list(case(case_id="a", tags=["y", "x"]).items())))
        one = parse_suite(jsonl(first, second))
        two = parse_suite("\n" + jsonl(second, reordered))
        self.assertEqual([c.case_id for c in two.cases], ["a", "b"])
        self.assertEqual(one, two)
        self.assertEqual(one.digest, two.digest)
        self.assertRegex(one.digest, r"\A[0-9a-f]{64}\Z")

    def test_digest_tracks_content(self) -> None:
        self.assertNotEqual(
            parse_suite(jsonl(case())).digest,
            parse_suite(jsonl(case(prompt="Other task."))).digest,
        )


class TestSchema(SuiteTestCase):
    def test_each_required_field(self) -> None:
        for name in case():
            with self.subTest(name=name):
                record = case()
                del record[name]
                self.assertEqual(
                    self.errors(jsonl(record)), (f"suite.jsonl:1: missing field {name!r}",)
                )

    def test_unknown_field(self) -> None:
        self.assertEqual(
            self.errors(jsonl(case(extra=1))), ("suite.jsonl:1: unknown field 'extra'",)
        )

    def test_invalid_values(self) -> None:
        invalid = {
            "schema_version": [2, "1", True, 1.0],
            "case_id": ["", "-a", "a b", "a\n", "a" * 129, 7, None],
            "prompt": ["", "  ", "a\0b", "\ud800", ["x"]],
            "repo_visibility": ["public", "Public Repo", None, []],
            "verify_command": ["pytest", [], [""], ["  "], ["pytest", 1], ["a\0"]],
            "allowed_paths": [
                "src",
                [""],
                ["/etc"],
                ["../x"],
                ["a/../b"],
                ["./a"],
                ["a//b"],
                ["a/"],
                ["a\\b"],
                ["C:/x"],
                ["a", "a"],
                [1],
                [{}],
            ],
            "immutable_paths": [None, ["/x"]],
            "timeout_seconds": [0, -1, 3601, 1.5, True, "60"],
            "tags": ["a", [""], ["a", "a"], [None], [[]]],
        }
        for name, values in invalid.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    (error,) = self.errors(jsonl(case(**{name: value})))
                    self.assertTrue(
                        error.startswith(f"suite.jsonl:1: field {name!r} must be "), error
                    )

    def test_path_cannot_be_allowed_and_immutable(self) -> None:
        record = case(allowed_paths=["a.py"], immutable_paths=["a.py"])
        self.assertEqual(
            self.errors(jsonl(record)),
            ("suite.jsonl:1: paths both allowed and immutable: 'a.py'",),
        )


class TestRejection(SuiteTestCase):
    def test_malformed_lines(self) -> None:
        examples = {
            "{not json": "invalid JSON: ",
            "[1]": "record must be a JSON object",
            '{"case_id": "a", "case_id": "b"}': "invalid JSON: duplicate key 'case_id'",
            '{"timeout_seconds": NaN}': "invalid JSON: non-standard constant NaN",
            "[" * 100_000: "invalid JSON: ",
        }
        for line, message in examples.items():
            with self.subTest(line=line[:40]):
                (error,) = self.errors(line)
                self.assertTrue(error.startswith(f"suite.jsonl:1: {message}"), error)

    def test_empty_suite(self) -> None:
        for text in ("", "\n \n"):
            with self.subTest(text=text):
                self.assertEqual(self.errors(text), ("suite.jsonl: suite contains no cases",))

    def test_duplicate_case_id_ignores_letter_case(self) -> None:
        self.assertEqual(
            self.errors(jsonl(case(case_id="A"), case(case_id="a"))),
            ("suite.jsonl:2: duplicate case_id 'a' (first on line 1)",),
        )

    def test_all_errors_collected_with_line_numbers(self) -> None:
        text = jsonl(case()) + "\nnope\n" + jsonl(case(prompt=""))
        errors = self.errors(text)
        self.assertEqual(
            [error.split(": ")[0] for error in errors],
            ["suite.jsonl:3", "suite.jsonl:4", "suite.jsonl:4"],
        )
        with self.assertRaisesRegex(ValueError, "suite.jsonl:3: invalid JSON"):
            parse_suite(text, source="suite.jsonl")


class TestLoadSuite(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def assert_rejected(self, path: Path, expected: str) -> None:
        with self.assertRaises(SuiteValidationError) as caught:
            load_suite(path)
        self.assertEqual(caught.exception.errors, (expected,))

    def test_loads_file_from_path_or_string(self) -> None:
        path = self.root / "suite.jsonl"
        path.write_text(jsonl(case()), encoding="utf-8")
        self.assertEqual(load_suite(path), load_suite(str(path)))
        self.assertEqual(load_suite(path), parse_suite(jsonl(case())))

    def test_missing_file(self) -> None:
        self.assert_rejected(self.root / "no.jsonl", "no.jsonl: cannot read manifest")

    def test_invalid_utf8(self) -> None:
        path = self.root / "bad.jsonl"
        path.write_bytes(b"\xff\n")
        self.assert_rejected(path, "bad.jsonl: not valid UTF-8")


if __name__ == "__main__":
    unittest.main()
