import json
import tempfile
import tomllib
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from repo_ready.config import load_config
from repo_ready.policy_config import (
    JSON_FILE,
    TOML_FILE,
    PolicyConfig,
    PolicyConfigError,
    load_policy,
    load_policy_file,
    parse_policy,
)

FULL_TOML = """\
min_score = 75
required_checks = ["tests", "lint"]
ignore_paths = ["vendor/", "./docs/build"]

[category_thresholds]
security = 90
docs = 50.5
"""

FULL_POLICY = PolicyConfig(
    min_score=75.0,
    category_thresholds=(("docs", 50.5), ("security", 90.0)),
    required_checks=("lint", "tests"),
    ignore_paths=("docs/build", "vendor"),
)


class PolicyTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, name: str, text: str) -> Path:
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def assert_errors(self, data, *expected: str) -> PolicyConfigError:
        with self.assertRaises(PolicyConfigError) as caught:
            parse_policy(data)
        for message in expected:
            self.assertIn(message, caught.exception.errors)
        return caught.exception


class TestLoadPolicy(PolicyTestCase):
    def test_absent_files_return_default(self) -> None:
        self.assertEqual(load_policy(self.root), PolicyConfig())

    def test_default_policy_values(self) -> None:
        policy = PolicyConfig()
        self.assertEqual(policy.min_score, 0.0)
        self.assertEqual(policy.category_thresholds, ())
        self.assertEqual(policy.required_checks, ())
        self.assertEqual(policy.ignore_paths, ())

    def test_loads_json_file(self) -> None:
        self.write(
            JSON_FILE,
            json.dumps(
                {
                    "min_score": 75,
                    "category_thresholds": {"security": 90, "docs": 50.5},
                    "required_checks": ["tests", "lint"],
                    "ignore_paths": ["vendor/", "./docs/build"],
                }
            ),
        )
        self.assertEqual(load_policy(self.root), FULL_POLICY)

    def test_loads_toml_file(self) -> None:
        self.write(TOML_FILE, FULL_TOML)
        self.assertEqual(load_policy(self.root), FULL_POLICY)

    def test_json_and_toml_produce_identical_policy(self) -> None:
        toml_path = self.write("policy.toml", FULL_TOML)
        json_path = self.write("policy.json", json.dumps(tomllib.loads(FULL_TOML)))
        self.assertEqual(load_policy_file(toml_path), load_policy_file(json_path))

    def test_both_files_present_is_ambiguous(self) -> None:
        self.write(JSON_FILE, "{}")
        self.write(TOML_FILE, "")
        with self.assertRaises(PolicyConfigError) as caught:
            load_policy(self.root)
        self.assertIn("found both", str(caught.exception))

    def test_empty_documents_give_default(self) -> None:
        self.assertEqual(load_policy_file(self.write("a.json", "{}")), PolicyConfig())
        self.assertEqual(load_policy_file(self.write("b.toml", "")), PolicyConfig())

    def test_invalid_json_syntax(self) -> None:
        path = self.write(JSON_FILE, "{not json")
        with self.assertRaises(PolicyConfigError) as caught:
            load_policy_file(path)
        self.assertEqual(caught.exception.errors, ("could not parse JSON: JSONDecodeError",))
        self.assertEqual(caught.exception.source, JSON_FILE)

    def test_invalid_toml_syntax(self) -> None:
        path = self.write(TOML_FILE, "min_score = = 1")
        with self.assertRaises(PolicyConfigError) as caught:
            load_policy_file(path)
        self.assertEqual(caught.exception.errors, ("could not parse TOML: TOMLDecodeError",))

    def test_non_utf8_file(self) -> None:
        path = self.root / JSON_FILE
        path.write_bytes(b"\xff\xfe{")
        with self.assertRaises(PolicyConfigError) as caught:
            load_policy_file(path)
        self.assertEqual(caught.exception.errors, ("could not read file: UnicodeDecodeError",))

    def test_missing_file(self) -> None:
        with self.assertRaises(PolicyConfigError) as caught:
            load_policy_file(self.root / JSON_FILE)
        self.assertEqual(caught.exception.errors, ("could not read file: FileNotFoundError",))

    def test_unsupported_suffix(self) -> None:
        path = self.write("policy.yaml", "min_score: 1")
        with self.assertRaises(PolicyConfigError) as caught:
            load_policy_file(path)
        self.assertEqual(caught.exception.errors, ("file must end in .json or .toml",))

    def test_suffix_is_case_insensitive(self) -> None:
        path = self.write("POLICY.TOML", "min_score = 10")
        self.assertEqual(load_policy_file(path), PolicyConfig(min_score=10.0))

    def test_json_root_must_be_object(self) -> None:
        path = self.write(JSON_FILE, "[]")
        with self.assertRaises(PolicyConfigError) as caught:
            load_policy_file(path)
        self.assertEqual(caught.exception.errors, ("root must be an object, not array",))

    def test_shared_config_keys_are_accepted_by_both_loaders(self) -> None:
        self.write(
            JSON_FILE,
            json.dumps({"fail_on": "fail", "ignore_finding_ids": ["x"], "ignore_paths": ["a"]}),
        )
        self.assertEqual(load_policy(self.root), PolicyConfig(ignore_paths=("a",)))
        _, findings = load_config(self.root)
        self.assertEqual(findings, ())


class TestParsePolicy(PolicyTestCase):
    def test_integer_thresholds_become_floats(self) -> None:
        policy = parse_policy({"min_score": 80, "category_thresholds": {"ci": 0}})
        self.assertIsInstance(policy.min_score, float)
        self.assertEqual(policy.category_thresholds, (("ci", 0.0),))

    def test_threshold_bounds_are_inclusive(self) -> None:
        self.assertEqual(parse_policy({"min_score": 0}).min_score, 0.0)
        self.assertEqual(parse_policy({"min_score": 100}).min_score, 100.0)

    def test_threshold_out_of_range(self) -> None:
        self.assert_errors({"min_score": -1}, "'min_score' must be between 0 and 100, not -1")
        self.assert_errors(
            {"min_score": 100.5}, "'min_score' must be between 0 and 100, not 100.5"
        )

    def test_threshold_not_finite(self) -> None:
        for value in ("nan", "inf"):
            with self.subTest(value=value):
                self.assert_errors(
                    {"min_score": float(value)},
                    f"'min_score' must be between 0 and 100, not {value}",
                )

    def test_threshold_wrong_type(self) -> None:
        self.assert_errors({"min_score": "80"}, "'min_score' must be a number, not string")
        self.assert_errors({"min_score": True}, "'min_score' must be a number, not boolean")
        self.assert_errors({"min_score": None}, "'min_score' must be a number, not null")

    def test_category_thresholds_must_be_object(self) -> None:
        self.assert_errors(
            {"category_thresholds": [1]}, "'category_thresholds' must be an object, not array"
        )

    def test_category_threshold_errors(self) -> None:
        self.assert_errors(
            {"category_thresholds": {"docs": 101, " ": 5, "ci": "x"}},
            "'category_thresholds' 'docs' must be between 0 and 100, not 101",
            "'category_thresholds' names must be non-empty strings",
            "'category_thresholds' 'ci' must be a number, not string",
        )

    def test_threshold_for_falls_back_to_min_score(self) -> None:
        policy = parse_policy({"min_score": 60, "category_thresholds": {"security": 95}})
        self.assertEqual(policy.threshold_for("security"), 95.0)
        self.assertEqual(policy.threshold_for("docs"), 60.0)

    def test_required_checks_sorted(self) -> None:
        policy = parse_policy({"required_checks": ["b", "a", "c"]})
        self.assertEqual(policy.required_checks, ("a", "b", "c"))

    def test_required_checks_duplicates_rejected(self) -> None:
        self.assert_errors(
            {"required_checks": ["a", "b", "a"]}, "'required_checks' entry 'a' is duplicated"
        )

    def test_required_checks_invalid_entries(self) -> None:
        self.assert_errors(
            {"required_checks": "tests"}, "'required_checks' must be a list of strings, not string"
        )
        self.assert_errors(
            {"required_checks": ["", 3, "  "]},
            "'required_checks' entries must be non-empty strings, not ''",
            "'required_checks' entries must be non-empty strings, not number",
            "'required_checks' entries must be non-empty strings, not '  '",
        )

    def test_ignore_paths_normalized_and_deduplicated(self) -> None:
        policy = parse_policy({"ignore_paths": ["b/c/", "a", "./a", "b\\c"]})
        self.assertEqual(policy.ignore_paths, ("a", "b/c"))

    def test_ignore_paths_rejects_escaping_and_absolute(self) -> None:
        self.assert_errors(
            {"ignore_paths": ["../x", "/etc", "C:\\x", ".", "./"]},
            "'ignore_paths' entry '../x' must be a path inside the repository",
            "'ignore_paths' entry '/etc' must be a path inside the repository",
            "'ignore_paths' entry 'C:\\\\x' must be a path inside the repository",
            "'ignore_paths' entry '.' must be a path inside the repository",
            "'ignore_paths' entry './' must be a path inside the repository",
        )

    def test_ignore_paths_wrong_type(self) -> None:
        self.assert_errors(
            {"ignore_paths": {"a": 1}}, "'ignore_paths' must be a list of strings, not object"
        )

    def test_is_ignored_covers_descendants_only(self) -> None:
        policy = parse_policy({"ignore_paths": ["vendor"]})
        self.assertTrue(policy.is_ignored("vendor"))
        self.assertTrue(policy.is_ignored("vendor/lib/x.py"))
        self.assertTrue(policy.is_ignored("./vendor/x.py"))
        self.assertFalse(policy.is_ignored("vendored/x.py"))
        self.assertFalse(policy.is_ignored("src/vendor/x.py"))

    def test_unknown_keys_rejected(self) -> None:
        self.assert_errors(
            {"min_scor": 1, "extra": 2}, "unknown key 'extra'", "unknown key 'min_scor'"
        )

    def test_all_errors_collected_and_sorted(self) -> None:
        error = self.assert_errors(
            {"zzz": 1, "min_score": -5, "required_checks": [1], "ignore_paths": ["../a"]}
        )
        self.assertEqual(len(error.errors), 4)
        self.assertEqual(list(error.errors), sorted(error.errors))
        self.assertEqual(str(error), "invalid policy: " + "; ".join(error.errors))

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_policy(None)

    def test_root_type_errors(self) -> None:
        for data, name in ((None, "null"), ("x", "string"), (3, "number"), ([], "array")):
            with self.subTest(data=data):
                self.assert_errors(data, f"root must be an object, not {name}")

    def test_parse_is_deterministic(self) -> None:
        data = {"required_checks": ["z", "a"], "category_thresholds": {"b": 1, "a": 2}}
        self.assertEqual(parse_policy(data), parse_policy(dict(reversed(list(data.items())))))

    def test_policy_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            PolicyConfig().min_score = 1.0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
