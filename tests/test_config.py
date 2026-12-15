import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

import repo_ready
from repo_ready.config import CONFIG_FILE, INVALID, RepoReadyConfig, filter_findings, load_config
from repo_ready.models import FAIL, WARN, Finding

DEFAULT = RepoReadyConfig(ignore_paths=(), ignore_finding_ids=(), fail_on="warn")


class ConfigTestCase(unittest.TestCase):
    def load_text(self, text: str | None):
        with tempfile.TemporaryDirectory() as root:
            if text is not None:
                Path(root, CONFIG_FILE).write_text(text, encoding="utf-8")
            return load_config(Path(root))

    def load(self, data):
        return self.load_text(json.dumps(data))

    def assert_invalid(self, config, findings) -> None:
        self.assertEqual(config, DEFAULT)
        self.assertTrue(findings)
        for finding in findings:
            self.assertEqual(finding.id, INVALID)
            self.assertEqual(finding.severity, FAIL)
            self.assertEqual(finding.evidence, (CONFIG_FILE,))


class TestLoadConfig(ConfigTestCase):
    def test_package_exports(self) -> None:
        self.assertIs(repo_ready.RepoReadyConfig, RepoReadyConfig)
        self.assertIs(repo_ready.load_config, load_config)
        self.assertIs(repo_ready.filter_findings, filter_findings)

    def test_absent_file_returns_default(self) -> None:
        self.assertEqual(self.load_text(None), (DEFAULT, ()))

    def test_accepts_string_root(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(load_config(root), (DEFAULT, ()))

    def test_empty_object_returns_default(self) -> None:
        self.assertEqual(self.load({}), (DEFAULT, ()))

    def test_config_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            DEFAULT.fail_on = "fail"  # type: ignore[misc]

    def test_valid_config_is_canonical(self) -> None:
        config, findings = self.load(
            {
                "ignore_paths": ["vendor/", "docs\\guide.md", "build", "build"],
                "ignore_finding_ids": ["test.network_reference", "dependency.lock_ok"],
                "fail_on": "fail",
            }
        )
        self.assertEqual(findings, ())
        self.assertEqual(
            config,
            RepoReadyConfig(
                ignore_paths=("build", "docs/guide.md", "vendor"),
                ignore_finding_ids=("dependency.lock_ok", "test.network_reference"),
                fail_on="fail",
            ),
        )

    def test_malformed_json(self) -> None:
        config, findings = self.load_text("{not json")
        self.assert_invalid(config, findings)
        self.assertEqual(len(findings), 1)
        self.assertIn("JSON", findings[0].message)

    def test_invalid_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            Path(root, CONFIG_FILE).write_bytes(b"\xff\xfe{")
            self.assert_invalid(*load_config(Path(root)))

    def test_non_object_root(self) -> None:
        for data in ([], "warn", 1, None):
            with self.subTest(data=data):
                config, findings = self.load(data)
                self.assert_invalid(config, findings)
                self.assertIn("JSON object", findings[0].message)

    def test_unknown_keys(self) -> None:
        config, findings = self.load({"zeta": 1, "alpha": 2, "fail_on": "fail"})
        self.assert_invalid(config, findings)
        self.assertEqual(
            [f.message for f in findings],
            [
                f"invalid {CONFIG_FILE}: unknown key 'alpha'",
                f"invalid {CONFIG_FILE}: unknown key 'zeta'",
            ],
        )

    def test_wrong_types(self) -> None:
        cases = (
            {"ignore_paths": "vendor"},
            {"ignore_paths": [1]},
            {"ignore_paths": [""]},
            {"ignore_finding_ids": {"a": 1}},
            {"ignore_finding_ids": [None]},
            {"ignore_finding_ids": [""]},
            {"fail_on": True},
            {"fail_on": ["fail"]},
        )
        for data in cases:
            with self.subTest(data=data):
                config, findings = self.load(data)
                self.assert_invalid(config, findings)
                self.assertEqual(len(findings), 1)
                self.assertIn(next(iter(data)), findings[0].message)

    def test_invalid_fail_on_value(self) -> None:
        for value in ("error", "WARN", ""):
            with self.subTest(value=value):
                config, findings = self.load({"fail_on": value})
                self.assert_invalid(config, findings)
                self.assertIn("fail_on", findings[0].message)

    def test_absolute_and_escaping_paths(self) -> None:
        for path in ("/etc/passwd", "C:\\repo\\x", "../outside", "a/../../b"):
            with self.subTest(path=path):
                config, findings = self.load({"ignore_paths": ["ok", path]})
                self.assert_invalid(config, findings)
                self.assertEqual(len(findings), 1)
                self.assertIn("repository-relative", findings[0].message)

    def test_findings_are_deterministic_and_sorted(self) -> None:
        data = {"zeta": 1, "fail_on": "nope", "ignore_paths": ["/abs"], "ignore_finding_ids": 3}
        first, second = self.load(data), self.load(data)
        self.assertEqual(first, second)
        _, findings = first
        self.assert_invalid(*first)
        self.assertEqual(len(findings), 4)
        self.assertEqual(list(findings), sorted(findings, key=Finding.sort_key))

    def test_messages_contain_no_host_paths(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            Path(root, CONFIG_FILE).write_text("[", encoding="utf-8")
            _, findings = load_config(Path(root))
        self.assertNotIn(root, findings[0].message)


class TestFilterFindings(unittest.TestCase):
    FINDINGS = (
        Finding("a.id", WARN, "a", ("vendor/lib.py",)),
        Finding("b.id", WARN, "b", ("vendor/lib.py", "src/app.py")),
        Finding("c.id", FAIL, "c", ()),
        Finding("d.id", WARN, "d", ("vendored.py",)),
        Finding("e.id", WARN, "e", ("docs/readme.md",)),
    )

    def ids(self, findings) -> list[str]:
        return [finding.id for finding in findings]

    def test_default_config_keeps_everything(self) -> None:
        self.assertEqual(filter_findings(self.FINDINGS, DEFAULT), self.FINDINGS)

    def test_drops_ignored_ids(self) -> None:
        config = RepoReadyConfig(ignore_finding_ids=("c.id", "e.id"))
        self.assertEqual(self.ids(filter_findings(self.FINDINGS, config)), ["a.id", "b.id", "d.id"])

    def test_drops_findings_whose_evidence_is_all_ignored(self) -> None:
        config = RepoReadyConfig(ignore_paths=("vendor",))
        self.assertEqual(
            self.ids(filter_findings(self.FINDINGS, config)), ["b.id", "c.id", "d.id", "e.id"]
        )

    def test_exact_file_path_and_combined_rules(self) -> None:
        config = RepoReadyConfig(
            ignore_paths=("docs/readme.md", "src", "vendor"), ignore_finding_ids=("c.id",)
        )
        self.assertEqual(self.ids(filter_findings(self.FINDINGS, config)), ["d.id"])

    def test_is_pure_and_accepts_iterables(self) -> None:
        findings = list(self.FINDINGS)
        config = RepoReadyConfig(ignore_finding_ids=("a.id",))
        result = filter_findings(iter(findings), config)
        self.assertIsInstance(result, tuple)
        self.assertEqual(findings, list(self.FINDINGS))
        self.assertEqual(len(result), 4)


if __name__ == "__main__":
    unittest.main()
