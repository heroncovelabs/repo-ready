import dataclasses
import json
import unittest

from repo_ready.ci_cache_effectiveness_auditor import (
    DEFAULT_THRESHOLDS,
    MAX_CACHE_PATHS,
    RULES,
    SEVERITIES,
    CacheAuditReport,
    CacheFinding,
    auditCiCacheEffectiveness,
    audit_ci_cache_effectiveness,
    letter_grade,
)


def workflow(steps: str, *, name: str = "ci") -> str:
    """Build a one-job workflow whose ``steps:`` block is ``steps``."""
    header = f"name: {name}\n" if name else ""
    return header + f"jobs:\n  build:\n    runs-on: ubuntu-latest\n    steps:\n{steps}"


def _input_lines(name: str, value: str) -> list[str]:
    """Render one ``with:`` input; a multi-line value becomes a block scalar."""
    items = value.splitlines()
    if len(items) <= 1:
        return [f"          {name}: {value}"]
    return [f"          {name}: |", *(f"            {item}" for item in items)]


def restore(step_name: str, key: str | None, path: str | None = "~/.cache/pip", extra: str = "") -> str:
    lines = [f"      - name: {step_name}", "        uses: actions/cache/restore@v4", "        with:"]
    if path is not None:
        lines.extend(_input_lines("path", path))
    if key is not None:
        lines.extend(_input_lines("key", key))
    if extra:
        lines.extend(f"          {line}" for line in extra.splitlines())
    return "\n".join(lines) + "\n"


def save(
    step_name: str,
    key: str | None,
    path: str | None = "~/.cache/pip",
    action: str = "actions/cache/save",
    extra: str = "",
) -> str:
    lines = [f"      - name: {step_name}", f"        uses: {action}", "        with:"]
    if path is not None:
        lines.extend(_input_lines("path", path))
    if key is not None:
        lines.extend(_input_lines("key", key))
    if extra:
        lines.extend(f"          {line}" for line in extra.splitlines())
    return "\n".join(lines) + "\n"


def audit(content: str, name: str = "ci.yml", **kwargs) -> CacheAuditReport:
    return audit_ci_cache_effectiveness({"name": name, "content": content}, **kwargs)


def rules_of(report: CacheAuditReport) -> list[str]:
    return [finding.rule for finding in report.findings]


def by_rule(report: CacheAuditReport, rule: str) -> list[CacheFinding]:
    return [finding for finding in report.findings if finding.rule == rule]


class TestConstantsAndExports(unittest.TestCase):
    def test_rules_are_unique_and_in_report_order(self) -> None:
        self.assertEqual(len(RULES), len(set(RULES)))
        self.assertEqual(
            RULES,
            (
                "missing_cache_key",
                "restore_without_save",
                "overly_broad_cache_paths",
                "excessive_cache_paths",
                "missing_cache_restore",
            ),
        )

    def test_severities_and_thresholds_cover_every_rule(self) -> None:
        self.assertEqual(SEVERITIES, ("error", "warning"))
        self.assertEqual(set(DEFAULT_THRESHOLDS), set(RULES))
        self.assertTrue(all(value > 0 for value in DEFAULT_THRESHOLDS.values()))

    def test_camel_case_alias_is_exported(self) -> None:
        self.assertIs(auditCiCacheEffectiveness, audit_ci_cache_effectiveness)
        self.assertIn("auditCiCacheEffectiveness", __import__(
            "repo_ready.ci_cache_effectiveness_auditor", fromlist=["__all__"]
        ).__all__)

    def test_max_cache_paths_is_positive(self) -> None:
        self.assertIsInstance(MAX_CACHE_PATHS, int)
        self.assertGreater(MAX_CACHE_PATHS, 0)

    def test_letter_grades(self) -> None:
        self.assertEqual(letter_grade(100), "A")
        self.assertEqual(letter_grade(90), "A")
        self.assertEqual(letter_grade(89.9), "B")
        self.assertEqual(letter_grade(80), "B")
        self.assertEqual(letter_grade(70), "C")
        self.assertEqual(letter_grade(60), "D")
        self.assertEqual(letter_grade(59.9), "F")
        self.assertEqual(letter_grade(0), "F")


class TestCacheFinding(unittest.TestCase):
    def test_fields_and_to_dict(self) -> None:
        finding = CacheFinding("ci.yml", "build", "Save cache", 14, "missing_cache_key", "error", "no key")
        self.assertTrue(dataclasses.is_dataclass(finding))
        self.assertEqual(
            finding.to_dict(),
            {
                "workflow": "ci.yml",
                "job": "build",
                "step": "Save cache",
                "line": 14,
                "rule": "missing_cache_key",
                "severity": "error",
                "message": "no key",
            },
        )

    def test_finding_is_frozen(self) -> None:
        finding = CacheFinding("ci.yml", "build", "step", 1, "missing_cache_key", "error", "no key")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.rule = "excessive_cache_paths"  # type: ignore[misc]

    def test_to_dict_is_json_serializable(self) -> None:
        finding = CacheFinding("ci.yml", "build", "step", 1, "missing_cache_key", "error", "no key")
        self.assertEqual(json.loads(json.dumps(finding.to_dict())), finding.to_dict())


class TestCleanWorkflows(unittest.TestCase):
    def test_empty_content_has_no_findings(self) -> None:
        report = audit("")
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual(report.score, 100.0)
        self.assertEqual(report.grade, "A")

    def test_restore_save_pair_with_install_is_clean(self) -> None:
        content = workflow(
            "      - uses: actions/checkout@v4\n"
            + restore("Restore pip cache", "pip-${{ hashFiles('requirements.lock') }}")
            + "      - name: Install\n        run: pip install -r requirements.lock\n"
            + save("Save pip cache", "pip-${{ hashFiles('requirements.lock') }}")
            + "      - name: Test\n        run: python -m pytest -q\n"
        )
        report = audit(content)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual(report.score, 100.0)
        self.assertEqual(report.grade, "A")

    def test_setup_action_cache_input_counts_as_restore(self) -> None:
        content = workflow(
            "      - uses: actions/setup-node@v4\n"
            "        with:\n"
            "          node-version: 20\n"
            "          cache: npm\n"
            "      - run: npm ci\n"
            "      - run: npm test\n"
        )
        report = audit(content)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.score, 100.0)

    def test_workflow_without_install_steps_is_clean(self) -> None:
        content = workflow("      - uses: actions/checkout@v4\n      - run: echo done\n")
        report = audit(content)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)

    def test_narrow_cache_directories_are_allowed(self) -> None:
        for path in (
            "~/.npm",
            "~/.cache/pip",
            "~/.cache/go-build",
            ".cargo/registry",
            "/home/runner/.npm",
            "src/generated",
        ):
            with self.subTest(path=path):
                content = workflow(save("Save", "k", path=path))
                report = audit(content)
                self.assertEqual(report.findings, ())

    def test_four_paths_are_not_excessive(self) -> None:
        paths = "\n".join(f"            dir{index}" for index in range(MAX_CACHE_PATHS))
        content = workflow(
            "      - name: Save\n        uses: actions/cache/save@v4\n        with:\n"
            f"          path: |\n{paths}\n          key: k\n"
        )
        self.assertEqual(audit(content).findings, ())

    def test_commented_out_cache_steps_are_ignored(self) -> None:
        content = workflow(
            "      - uses: actions/checkout@v4\n"
            "      # - uses: actions/cache@v4\n"
            "      #   with:\n"
            "      #     path: .\n"
            "      - run: echo done\n"
        )
        self.assertEqual(audit(content).findings, ())

    def test_block_scalar_body_is_not_read_as_steps(self) -> None:
        content = workflow(
            "      - name: Script\n        run: |\n"
            "          echo hi\n"
            "          - uses: actions/cache@v4\n"
            "          path: .\n"
        )
        self.assertEqual(audit(content).findings, ())


class TestMissingCacheKey(unittest.TestCase):
    def test_save_without_key_is_an_error(self) -> None:
        content = workflow(
            "      - name: Save\n        uses: actions/cache@v4\n        with:\n          path: ~/.npm\n"
        )
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_key"])
        finding = report.findings[0]
        self.assertEqual(finding.severity, "error")
        self.assertEqual(finding.job, "build")
        self.assertEqual(finding.step, "Save")
        self.assertIn("no key", finding.message)
        self.assertEqual(finding.line, 6)

    def test_save_without_key_or_path_reports_only_the_key(self) -> None:
        content = workflow("      - uses: actions/cache/save@v4\n")
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_key"])
        self.assertIn("no key", report.findings[0].message)

    def test_restore_without_key_is_an_error(self) -> None:
        content = workflow(restore("Restore", key=None, path="~/.npm"))
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_key"])
        self.assertIn("no key", report.findings[0].message)
        self.assertEqual(report.findings[0].step, "Restore")

    def test_restore_without_path_is_an_error(self) -> None:
        content = workflow(restore("Restore", key="k", path=None))
        report = audit(content)
        self.assertIn("missing_cache_key", rules_of(report))
        self.assertIn("no path", by_rule(report, "missing_cache_key")[0].message)

    def test_restore_without_key_or_path_lists_both(self) -> None:
        content = workflow(restore("Restore", key=None, path=None))
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_key"])
        self.assertIn("no key and no path", report.findings[0].message)

    def test_expression_key_counts_as_present(self) -> None:
        content = workflow(
            save("Save", "${{ hashFiles('**/package-lock.json') }}", path="~/.npm")
        )
        self.assertEqual(audit(content).findings, ())

    def test_empty_key_value_is_missing(self) -> None:
        content = workflow(
            "      - name: Save\n        uses: actions/cache/save@v4\n        with:\n"
            "          path: ~/.npm\n          key: \"\"\n"
        )
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_key"])

    def test_restore_step_state_reported_on_step_line(self) -> None:
        content = workflow(restore("Restore", key=None, path="~/.npm"))
        finding = audit(content).findings[0]
        self.assertEqual(finding.line, 6)


class TestRestoreWithoutSave(unittest.TestCase):
    def test_restore_without_any_save_is_reported_on_job_line(self) -> None:
        content = workflow(restore("Restore", "k"))
        report = audit(content)
        self.assertEqual(rules_of(report), ["restore_without_save"])
        finding = report.findings[0]
        self.assertEqual(finding.severity, "warning")
        self.assertEqual(finding.step, "")
        self.assertEqual(finding.line, 3)
        self.assertIn("'k'", finding.message)
        self.assertIn("'Restore'", finding.message)

    def test_matching_save_in_same_job_is_clean(self) -> None:
        content = workflow(restore("Restore", "k") + save("Save", "k"))
        self.assertEqual(audit(content).findings, ())

    def test_mismatched_save_is_reported_on_first_save_line(self) -> None:
        content = workflow(restore("Restore", "wanted") + save("Save", "written"))
        report = audit(content)
        self.assertEqual(rules_of(report), ["restore_without_save"])
        finding = report.findings[0]
        self.assertEqual(finding.line, 11)
        self.assertEqual(finding.step, "Save")
        self.assertIn("'wanted'", finding.message)

    def test_save_in_another_job_does_not_count(self) -> None:
        content = (
            "name: ci\njobs:\n"
            "  restore:\n    runs-on: ubuntu-latest\n    steps:\n"
            + restore("Restore", "k")
            + "  save:\n    runs-on: ubuntu-latest\n    steps:\n"
            + save("Save", "k")
        )
        report = audit(content)
        self.assertEqual(rules_of(report), ["restore_without_save"])
        self.assertEqual(report.findings[0].job, "restore")
        self.assertEqual(report.findings[0].line, 3)

    def test_restore_key_may_be_a_save_prefix(self) -> None:
        content = workflow(restore("Restore", "linux-npm-") + save("Save", "linux-npm-abc123"))
        self.assertEqual(audit(content).findings, ())

    def test_restore_key_may_match_a_save_restore_keys_prefix(self) -> None:
        content = workflow(
            restore("Restore", "linux-npm-")
            + save("Save", "linux-npm-abc123", extra="restore-keys: linux-npm-")
        )
        self.assertEqual(audit(content).findings, ())

    def test_save_restore_keys_fallback_matches_restore(self) -> None:
        content = workflow(
            restore("Restore", "linux-npm-")
            + save("Save", "linux-npm-abc123", extra="restore-keys: |\n  linux-npm-\n  linux-npm-fallback-")
        )
        self.assertEqual(audit(content).findings, ())

    def test_save_without_key_does_not_match_any_restore(self) -> None:
        content = workflow(
            restore("Restore", "k")
            + "      - name: Save\n        uses: actions/cache/save@v4\n        with:\n          path: ~/.npm\n"
        )
        report = audit(content)
        self.assertEqual(sorted(rules_of(report)), ["missing_cache_key", "restore_without_save"])

    def test_same_missing_key_is_reported_once_per_job(self) -> None:
        content = workflow(restore("Restore one", "k") + restore("Restore two", "k"))
        report = audit(content)
        self.assertEqual(rules_of(report), ["restore_without_save"])

    def test_distinct_missing_keys_are_each_reported(self) -> None:
        content = workflow(restore("Restore one", "one") + restore("Restore two", "two"))
        report = audit(content)
        self.assertEqual(rules_of(report), ["restore_without_save", "restore_without_save"])
        messages = [finding.message for finding in report.findings]
        self.assertTrue(any("'one'" in message for message in messages))
        self.assertTrue(any("'two'" in message for message in messages))

    def test_restore_with_missing_key_does_not_also_report_restore_without_save(self) -> None:
        content = workflow(restore("Restore", key=None, path="~/.npm"))
        report = audit(content)
        self.assertNotIn("restore_without_save", rules_of(report))

    def test_action_restore_input_marks_plain_action_as_restore(self) -> None:
        content = workflow(
            "      - name: Restore\n        uses: actions/cache@v4\n        with:\n"
            "          path: ~/.npm\n          key: k\n          action: restore\n"
        )
        report = audit(content)
        self.assertEqual(rules_of(report), ["restore_without_save"])
        self.assertIn("'Restore'", report.findings[0].message)

    def test_plain_action_without_action_input_is_a_save(self) -> None:
        content = workflow(
            "      - name: Save\n        uses: actions/cache@v4\n        with:\n"
            "          path: ~/.npm\n          key: k\n"
            "      - name: Install\n        run: npm ci\n"
        )
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_restore"])

    def test_versioned_action_references_are_recognised(self) -> None:
        content = workflow(
            "      - name: Restore\n        uses: actions/cache/restore@v4.2.0\n        with:\n"
            "          path: ~/.npm\n          key: k\n"
        )
        self.assertEqual(rules_of(audit(content)), ["restore_without_save"])

    def test_restore_after_save_is_still_checked(self) -> None:
        content = workflow(save("Save", "written") + restore("Restore", "wanted"))
        report = audit(content)
        self.assertEqual(rules_of(report), ["restore_without_save"])
        self.assertEqual(report.findings[0].line, 6)


class TestOverlyBroadCachePaths(unittest.TestCase):
    BROAD = (
        ".",
        "./",
        "${{ github.workspace }}",
        "~",
        "~/",
        "${{ env.HOME }}",
        "/",
        "/home/runner",
        "/home/runner/work",
        "/home/runner/work/repo",
        "/Users/runner",
        "/root",
        "/github/workspace",
        "//",
        "C:/",
        "node_modules",
        "**/node_modules",
        "test/node_modules",
        "./dist",
        "dist",
        "build",
        "target",
        ".venv",
        "venv",
        "__pycache__",
    )

    def test_broad_paths_are_errors(self) -> None:
        for path in self.BROAD:
            with self.subTest(path=path):
                content = workflow(save("Save", "k", path=path))
                report = audit(content)
                self.assertEqual(rules_of(report), ["overly_broad_cache_paths"])
                finding = report.findings[0]
                self.assertEqual(finding.severity, "error")
                self.assertEqual(finding.step, "Save")
                self.assertIn(path, finding.message)

    def test_broad_path_reported_on_path_input_line(self) -> None:
        content = workflow(
            "      - name: Save\n        uses: actions/cache/save@v4\n        with:\n"
            "          key: k\n          path: .\n"
        )
        finding = audit(content).findings[0]
        self.assertEqual(finding.line, 10)

    def test_one_finding_lists_every_broad_path(self) -> None:
        content = workflow(save("Save", "k", path=".\nnode_modules"))
        report = audit(content)
        self.assertEqual(rules_of(report), ["overly_broad_cache_paths"])
        message = report.findings[0].message
        self.assertIn(". (a whole workspace or home directory)", message)
        self.assertIn("node_modules (a whole build-output or dependency directory)", message)

    def test_narrow_and_unknown_directories_are_allowed(self) -> None:
        for path in (
            "~/.npm",
            "~/.cache",
            "~/.cache/pip",
            "~/.cargo/registry",
            "packages",
            "src",
            "${{ github.workspace }}/.npm",
            "/tmp/build-cache",
            ".github",
        ):
            with self.subTest(path=path):
                content = workflow(save("Save", "k", path=path))
                self.assertEqual(audit(content).findings, ())

    def test_restore_steps_are_checked_too(self) -> None:
        content = workflow(restore("Restore", "k", path="."))
        report = audit(content)
        self.assertIn("overly_broad_cache_paths", rules_of(report))


class TestExcessiveCachePaths(unittest.TestCase):
    def test_too_many_paths_is_a_warning(self) -> None:
        paths = "\n".join(f"            dir{index}" for index in range(MAX_CACHE_PATHS + 1))
        content = workflow(
            "      - name: Save\n        uses: actions/cache/save@v4\n        with:\n"
            f"          path: |\n{paths}\n          key: k\n"
        )
        report = audit(content)
        self.assertEqual(rules_of(report), ["excessive_cache_paths"])
        finding = report.findings[0]
        self.assertEqual(finding.severity, "warning")
        self.assertIn(f"{MAX_CACHE_PATHS + 1} paths", finding.message)

    def test_duplicate_paths_are_a_warning(self) -> None:
        content = workflow(save("Save", "k", path="~/.npm\n~/.npm"))
        report = audit(content)
        self.assertEqual(rules_of(report), ["excessive_cache_paths"])
        self.assertIn("~/.npm", report.findings[0].message)

    def test_leading_dot_slash_is_normalised_before_comparing(self) -> None:
        content = workflow(save("Save", "k", path="./cache/cache\ncache/cache"))
        report = audit(content)
        self.assertEqual(rules_of(report), ["excessive_cache_paths"])
        self.assertIn("cache/cache", report.findings[0].message)

    def test_distinct_paths_are_not_duplicates(self) -> None:
        content = workflow(save("Save", "k", path="~/.npm\n~/.cache/pip"))
        self.assertEqual(audit(content).findings, ())

    def test_excessive_paths_is_attached_to_path_input(self) -> None:
        content = workflow(
            "      - name: Save\n        uses: actions/cache/save@v4\n        with:\n"
            "          key: k\n          path: |\n"
            "            a\n            b\n            c\n            d\n            e\n"
        )
        finding = audit(content).findings[0]
        self.assertEqual(finding.line, 10)

    def test_too_many_and_duplicate_are_two_findings(self) -> None:
        content = workflow(save("Save", "k", path="a\na\nb\nc\nd\ne"))
        report = audit(content)
        self.assertEqual(rules_of(report), ["excessive_cache_paths", "excessive_cache_paths"])


class TestMissingCacheRestore(unittest.TestCase):
    INSTALLS = (
        "npm ci",
        "npm install",
        "yarn install",
        "pnpm install",
        "pip install -r requirements.txt",
        "python -m pip install -r requirements.lock",
        "poetry install",
        "cargo build",
        "cargo test",
        "go build ./...",
        "go test ./...",
        "bundle install",
        "dotnet restore",
    )

    def test_install_without_restore_is_a_warning(self) -> None:
        for command in self.INSTALLS:
            with self.subTest(command=command):
                content = workflow(f"      - name: Install\n        run: {command}\n")
                report = audit(content)
                self.assertEqual(rules_of(report), ["missing_cache_restore"])
                finding = report.findings[0]
                self.assertEqual(finding.severity, "warning")
                self.assertEqual(finding.step, "Install")
                self.assertEqual(finding.job, "build")

    def test_install_after_restore_is_clean(self) -> None:
        content = workflow(
            restore("Restore", "k")
            + "      - name: Install\n        run: npm ci\n"
            + save("Save", "k")
        )
        self.assertEqual(audit(content).findings, ())

    def test_restore_after_install_does_not_count(self) -> None:
        content = workflow(
            "      - name: Install\n        run: npm ci\n" + restore("Restore", "k") + save("Save", "k")
        )
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_restore"])
        self.assertEqual(report.findings[0].line, 6)

    def test_setup_cache_input_before_install_is_clean(self) -> None:
        content = workflow(
            "      - uses: actions/setup-python@v5\n        with:\n          cache: pip\n"
            "      - run: pip install -r requirements.txt\n"
        )
        self.assertEqual(audit(content).findings, ())

    def test_setup_cache_input_without_value_does_not_count(self) -> None:
        content = workflow(
            "      - uses: actions/setup-python@v5\n        with:\n          cache: \"\"\n"
            "      - run: pip install -r requirements.txt\n"
        )
        self.assertEqual(rules_of(audit(content)), ["missing_cache_restore"])

    def test_workflow_without_any_restore_reported_once(self) -> None:
        content = (
            "name: no-cache\njobs:\n"
            "  a:\n    steps:\n      - run: npm ci\n"
            "  b:\n    steps:\n      - name: Install\n        run: pip install -r requirements.txt\n"
        )
        report = audit(content, name="no-cache.yml")
        self.assertEqual(rules_of(report), ["missing_cache_restore"])
        finding = report.findings[0]
        self.assertEqual(finding.workflow, "no-cache.yml")
        self.assertEqual(finding.job, "a")
        self.assertEqual(finding.step, "run")
        self.assertEqual(finding.line, 1)
        self.assertIn("workflow 'no-cache.yml'", finding.message)

    def test_workflow_with_restore_elsewhere_reports_each_unrestored_job(self) -> None:
        content = (
            "name: ci\njobs:\n"
            "  cached:\n    steps:\n" + restore("Restore", "k") + "      - run: npm ci\n"
            + save("Save", "k")
            + "  uncached:\n    steps:\n      - run: pip install -r requirements.txt\n"
            "  also-uncached:\n    steps:\n      - run: go test ./...\n"
        )
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_restore", "missing_cache_restore"])
        self.assertEqual([finding.job for finding in report.findings], ["uncached", "also-uncached"])
        self.assertEqual(report.findings[0].line, 18)

    def test_unrestored_job_reported_at_its_first_install_step(self) -> None:
        content = (
            "name: ci\njobs:\n"
            "  cached:\n    steps:\n"
            + restore("Restore", "k")
            + "      - run: npm ci\n"
            + save("Save", "k")
            + "  building:\n    steps:\n"
            "      - run: echo warmup\n"
            "      - name: Fetch\n        run: go mod download\n"
            "      - name: Build\n        run: go build ./...\n"
        )
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_restore"])
        self.assertEqual(report.findings[0].job, "building")
        self.assertEqual(report.findings[0].step, "Fetch")
        self.assertEqual(report.findings[0].line, 19)

    def test_multiline_run_is_searched_for_installs(self) -> None:
        content = workflow(
            "      - name: Install\n        run: |\n          echo setup\n          npm ci\n"
        )
        self.assertEqual(rules_of(audit(content)), ["missing_cache_restore"])

    def test_job_without_install_steps_is_not_reported(self) -> None:
        content = workflow("      - uses: actions/checkout@v4\n      - run: echo ok\n")
        self.assertEqual(audit(content).findings, ())


class TestMultipleWorkflows(unittest.TestCase):
    def test_findings_sorted_by_workflow_then_line_then_rule(self) -> None:
        bad = workflow("      - run: npm ci\n")
        worse = workflow("      - name: Save\n        uses: actions/cache@v4\n        with:\n          path: .\n")
        report = audit_ci_cache_effectiveness(
            [{"name": "z.yml", "content": bad}, {"name": "a.yml", "content": worse}]
        )
        self.assertEqual([finding.workflow for finding in report.findings], ["a.yml", "a.yml", "z.yml"])
        self.assertEqual(
            [(finding.rule, finding.line) for finding in report.findings],
            [("missing_cache_key", 6), ("overly_broad_cache_paths", 9), ("missing_cache_restore", 1)],
        )

    def test_scores_are_per_workflow_and_meaned(self) -> None:
        bad = workflow(
            "      - name: Save\n        uses: actions/cache@v4\n        with:\n"
            "          path: ~/.npm\n          key: k\n"
            "      - run: npm ci\n"
        )
        report = audit_ci_cache_effectiveness(
            [{"name": "bad.yml", "content": bad}, {"name": "good.yml", "content": ""}]
        )
        self.assertEqual(report.workflow_scores, (("bad.yml", 85.0), ("good.yml", 100.0)))
        self.assertEqual(report.score, 92.5)
        self.assertEqual(report.grade, "A")
        self.assertEqual(report.workflows_checked, 2)

    def test_workflow_scores_sorted_by_name(self) -> None:
        report = audit_ci_cache_effectiveness(
            [{"name": "z.yml", "content": ""}, {"name": "a.yml", "content": ""}, {"name": "m.yml", "content": ""}]
        )
        self.assertEqual([name for name, _ in report.workflow_scores], ["a.yml", "m.yml", "z.yml"])

    def test_duplicate_workflow_names_merge_scores(self) -> None:
        bad = workflow("      - run: npm ci\n", name="same")
        report = audit_ci_cache_effectiveness(
            [{"name": "same", "content": bad}, {"name": "same", "content": bad}]
        )
        self.assertEqual(len(report.findings), 2)
        self.assertEqual(report.workflow_scores, (("same", 70.0),))
        self.assertEqual(report.workflows_checked, 2)
        self.assertEqual(len(report.for_workflow("same")), 2)

    def test_empty_workflow_list(self) -> None:
        report = audit_ci_cache_effectiveness([])
        self.assertTrue(report.ok)
        self.assertEqual(report.score, 100.0)
        self.assertEqual(report.grade, "A")
        self.assertEqual(report.workflow_scores, ())
        self.assertEqual(report.workflows_checked, 0)

    def test_bare_string_workflows_are_named_by_position(self) -> None:
        report = audit_ci_cache_effectiveness(["jobs: {}\n", "jobs: {}\n"])
        self.assertEqual([name for name, _ in report.workflow_scores], ["workflow-1", "workflow-2"])
        self.assertEqual(report.workflows_checked, 2)

    def test_single_string_and_single_mapping(self) -> None:
        content = workflow("      - run: npm ci\n", name="only.yml")
        self.assertEqual(audit_ci_cache_effectiveness(content).findings[0].workflow, "workflow-1")
        report = audit_ci_cache_effectiveness({"name": "only.yml", "content": content})
        self.assertEqual(report.findings[0].workflow, "only.yml")
        self.assertEqual(report.workflows_checked, 1)

    def test_generator_input_is_accepted(self) -> None:
        content = workflow("      - run: npm ci\n", name="gen.yml")
        report = audit_ci_cache_effectiveness(({"name": f"gen{i}.yml", "content": content} for i in range(2)))
        self.assertEqual(report.workflows_checked, 2)

    def test_findings_are_deterministic_across_repeated_calls(self) -> None:
        bad = workflow("      - name: Save\n        uses: actions/cache@v4\n        with:\n          path: .\n")
        workflows = [{"name": "b.yml", "content": bad}, {"name": "a.yml", "content": bad}]
        first = audit_ci_cache_effectiveness(workflows).to_dict()
        second = audit_ci_cache_effectiveness(list(reversed(workflows))).to_dict()
        self.assertEqual(first["findings"], second["findings"])
        self.assertEqual(first["workflow_scores"], second["workflow_scores"])

    def test_to_dict_shape_and_json_round_trip(self) -> None:
        content = workflow("      - run: npm ci\n")
        report = audit(content)
        payload = report.to_dict()
        self.assertEqual(
            sorted(payload),
            [
                "findings",
                "grade",
                "ok",
                "score",
                "severity_totals",
                "totals",
                "workflow_scores",
                "workflows_checked",
            ],
        )
        self.assertEqual(json.loads(json.dumps(payload, sort_keys=True)), payload)
        self.assertEqual(payload["totals"]["missing_cache_restore"], 1)
        self.assertEqual(payload["severity_totals"], {"error": 0, "warning": 1})
        self.assertFalse(payload["ok"])


class TestScoresAndThresholds(unittest.TestCase):
    def test_one_finding_subtracts_its_threshold(self) -> None:
        for rule, content in (
            ("missing_cache_key", workflow("      - uses: actions/cache@v4\n        with:\n          path: ~/.npm\n")),
            ("overly_broad_cache_paths", workflow(save("Save", "k", path="."))),
            ("excessive_cache_paths", workflow(save("Save", "k", path="a\nb\nc\nd\ne"))),
            ("missing_cache_restore", workflow("      - run: npm ci\n")),
        ):
            with self.subTest(rule=rule):
                report = audit(content)
                self.assertEqual(report.score, 100.0 - DEFAULT_THRESHOLDS[rule])

    def test_restore_without_save_subtracts_its_threshold(self) -> None:
        report = audit(workflow(restore("Restore", "k")))
        self.assertEqual(report.score, 100.0 - DEFAULT_THRESHOLDS["restore_without_save"])

    def test_score_never_goes_below_zero(self) -> None:
        bad = workflow(
            "      - name: Save\n        uses: actions/cache@v4\n        with:\n          path: .\n"
            "      - run: npm ci\n"
        )
        report = audit(bad, thresholds={"overly_broad_cache_paths": 300})
        self.assertEqual(report.score, 0.0)
        self.assertEqual(report.grade, "F")

    def test_custom_thresholds_override_defaults(self) -> None:
        content = workflow("      - run: npm ci\n")
        report = audit(content, thresholds={"missing_cache_restore": 50})
        self.assertEqual(report.score, 50.0)
        self.assertEqual(audit(content).score, 85.0)

    def test_zero_threshold_keeps_full_score(self) -> None:
        content = workflow("      - uses: actions/cache@v4\n        with:\n          path: ~/.npm\n")
        report = audit(content, thresholds={"missing_cache_key": 0})
        self.assertEqual(report.score, 100.0)
        self.assertFalse(report.ok)

    def test_unknown_threshold_rule_raises(self) -> None:
        with self.assertRaises(ValueError):
            audit("", thresholds={"no_such_rule": 10})

    def test_negative_threshold_raises(self) -> None:
        with self.assertRaises(ValueError):
            audit("", thresholds={"missing_cache_key": -1})

    def test_non_integer_threshold_raises(self) -> None:
        for value in ("10", 1.5, True, None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    audit("", thresholds={"missing_cache_key": value})

    def test_non_mapping_thresholds_raises(self) -> None:
        with self.assertRaises(TypeError):
            audit("", thresholds=[("missing_cache_key", 1)])  # type: ignore[arg-type]


class TestInputValidation(unittest.TestCase):
    def test_non_iterable_workflows_raise(self) -> None:
        for value in (None, 3, 1.5, b"name: x", bytearray(b"x")):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    audit_ci_cache_effectiveness(value)

    def test_malformed_workflow_items_raise(self) -> None:
        for item in (1, None, ["x"], {"name": "x"}, {"name": "", "content": "x"},
                     {"name": "x", "content": 3}, {"name": 4, "content": "x"}):
            with self.subTest(item=item):
                with self.assertRaises(TypeError):
                    audit_ci_cache_effectiveness([item])

    def test_workflow_mapping_without_name_gets_positional_name(self) -> None:
        content = workflow("      - run: npm ci\n")
        report = audit_ci_cache_effectiveness({"content": content})
        self.assertEqual(report.findings[0].workflow, "workflow-1")

    def test_workflow_name_is_stripped(self) -> None:
        content = workflow("      - run: npm ci\n")
        report = audit_ci_cache_effectiveness([{"name": "  ci.yml  ", "content": content}])
        self.assertEqual(report.findings[0].workflow, "ci.yml")

    def test_common_mapping_key_aliases_are_accepted(self) -> None:
        content = workflow("      - run: npm ci\n")
        for item in (
            {"path": "x.yml", "yaml": content},
            {"file": "x.yml", "source": content},
            {"name": "x.yml", "text": content},
        ):
            with self.subTest(item=sorted(item)):
                report = audit_ci_cache_effectiveness(item)
                self.assertEqual(report.findings[0].workflow, "x.yml")
                self.assertEqual(report.workflows_checked, 1)

    def test_mapping_of_names_to_yaml_is_accepted(self) -> None:
        content = workflow("      - run: npm ci\n")
        report = audit_ci_cache_effectiveness({"b.yml": content, "a.yml": content})
        self.assertEqual(report.workflows_checked, 2)
        self.assertEqual([finding.workflow for finding in report.findings], ["a.yml", "b.yml"])
        self.assertEqual([name for name, _ in report.workflow_scores], ["a.yml", "b.yml"])

    def test_mapping_of_names_to_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            audit_ci_cache_effectiveness({"a.yml": 3})
        with self.assertRaises(TypeError):
            audit_ci_cache_effectiveness({"": "jobs: {}\n"})

    def test_single_workflow_mapping_missing_content_raises(self) -> None:
        with self.assertRaises(TypeError):
            audit_ci_cache_effectiveness({"name": "x.yml"})

    def test_mapping_without_any_name_key_gets_positional_name(self) -> None:
        content = workflow("      - run: npm ci\n")
        report = audit_ci_cache_effectiveness([{"yaml": content}])
        self.assertEqual(report.findings[0].workflow, "workflow-1")


class TestWorkflowParsingEdges(unittest.TestCase):
    def test_quoted_keys_and_values(self) -> None:
        content = (
            'name: "ci"\njobs:\n  "build job":\n    steps:\n'
            '      - name: "Restore"\n        uses: "actions/cache/restore@v4"\n        with:\n'
            '          path: "~/.npm"\n          key: "npm-k"\n'
        )
        report = audit(content)
        self.assertEqual(rules_of(report), ["restore_without_save"])
        self.assertEqual(report.findings[0].job, "build job")
        self.assertIn("'Restore'", report.findings[0].message)

    def test_block_scalar_path_is_split_into_lines(self) -> None:
        content = workflow(
            "      - name: Save\n        uses: actions/cache/save@v4\n        with:\n"
            "          path: |\n            ~/.npm\n            ~/.cache/pip\n"
            "          key: k\n"
        )
        self.assertEqual(audit(content).findings, ())
        broad = workflow(
            "      - name: Save\n        uses: actions/cache/save@v4\n        with:\n"
            "          path: |\n            ~/.npm\n            .\n"
            "          key: k\n"
        )
        self.assertEqual(rules_of(audit(broad)), ["overly_broad_cache_paths"])

    def test_flow_sequence_path_is_split(self) -> None:
        content = workflow(
            "      - name: Save\n        uses: actions/cache/save@v4\n        with:\n"
            "          path: [a, b, c, d, e]\n          key: k\n"
        )
        self.assertEqual(rules_of(audit(content)), ["excessive_cache_paths"])

    def test_flow_mapping_with_inputs(self) -> None:
        content = workflow(
            "      - name: Save\n        uses: actions/cache/save@v4\n"
            "        with: {path: ., key: k}\n"
        )
        report = audit(content)
        self.assertIn("overly_broad_cache_paths", rules_of(report))

    def test_comments_after_values_are_dropped(self) -> None:
        content = workflow(
            "      - name: Save  # save it\n        uses: actions/cache/save@v4\n        with:\n"
            "          path: ~/.npm  # npm cache\n          key: k  # key\n"
        )
        self.assertEqual(audit(content).findings, ())

    def test_hash_inside_quotes_is_not_a_comment(self) -> None:
        content = workflow(save("Save", '"k#1"', path="~/.npm"))
        self.assertEqual(audit(content).findings, ())

    def test_document_markers_and_blank_lines_are_skipped(self) -> None:
        content = "---\n" + workflow("\n      - run: npm ci\n\n") + "...\n"
        self.assertEqual(rules_of(audit(content)), ["missing_cache_restore"])

    def test_job_without_steps_is_skipped(self) -> None:
        content = "name: ci\njobs:\n  call:\n    uses: org/repo/.github/workflows/x.yml@main\n"
        self.assertEqual(audit(content).findings, ())

    def test_workflow_without_jobs_or_name(self) -> None:
        report = audit("on: push\n")
        self.assertEqual(report.findings, ())
        self.assertEqual(report.score, 100.0)

    def test_steps_using_off_indent_dash_style(self) -> None:
        content = (
            "name: ci\njobs:\n  build:\n    steps:\n"
            "    - name: Save\n      uses: actions/cache/save@v4\n      with:\n"
            "        path: ~/.npm\n        key: k\n"
            "    - name: Install\n      run: npm ci\n"
        )
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_restore"])
        self.assertEqual(report.findings[0].step, "Install")

    def test_step_without_name_is_labelled_by_action(self) -> None:
        content = workflow("      - uses: actions/cache@v4\n        with:\n          path: ~/.npm\n")
        self.assertEqual(audit(content).findings[0].step, "actions/cache@v4")

    def test_step_without_name_or_action_is_labelled_run(self) -> None:
        content = workflow("      - run: npm ci\n")
        self.assertEqual(audit(content).findings[0].step, "run")

    def test_unrelated_jobs_and_steps_are_ignored(self) -> None:
        content = workflow(
            "      - uses: actions/checkout@v4\n"
            "      - name: Lint\n        run: ruff check .\n"
            "      - name: Echo\n        run: echo 'nothing to see'\n"
        )
        self.assertEqual(audit(content).findings, ())

    def test_multiple_uses_steps_and_no_interference(self) -> None:
        content = workflow(
            restore("Restore npm", "npm-k", path="~/.npm")
            + "      - name: Install\n        run: npm ci\n"
            + save("Save npm", "npm-k", path="~/.npm")
            + "      - name: Save pip\n        uses: actions/cache/save@v4\n        with:\n"
            "          path: ~/.cache/pip\n          key: pip-k\n"
        )
        self.assertEqual(audit(content).findings, ())


class TestReportObject(unittest.TestCase):
    def setUp(self) -> None:
        self.content = workflow(
            "      - name: Save\n        uses: actions/cache@v4\n        with:\n          path: ~/.npm\n"
            "      - run: npm ci\n"
        )
        self.report = audit(self.content)

    def test_report_is_a_frozen_dataclass(self) -> None:
        self.assertTrue(dataclasses.is_dataclass(self.report))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.report.workflows_checked = 9  # type: ignore[misc]

    def test_ok_false_when_any_finding_exists(self) -> None:
        self.assertFalse(self.report.ok)
        self.assertTrue(audit("").ok)

    def test_totals_include_every_rule_in_order(self) -> None:
        self.assertEqual(list(self.report.totals), list(RULES))
        self.assertEqual(self.report.totals["missing_cache_key"], 1)
        self.assertEqual(self.report.totals["missing_cache_restore"], 1)
        self.assertEqual(self.report.totals["restore_without_save"], 0)

    def test_severity_totals_match_findings(self) -> None:
        self.assertEqual(self.report.severity_totals, {"error": 1, "warning": 1})

    def test_for_workflow_filters_by_name(self) -> None:
        self.assertEqual(len(self.report.for_workflow("ci.yml")), 2)
        self.assertEqual(self.report.for_workflow("other.yml"), ())
        report = audit_ci_cache_effectiveness(
            [{"name": "a.yml", "content": self.content}, {"name": "b.yml", "content": self.content}]
        )
        self.assertEqual(len(report.for_workflow("a.yml")), 2)
        self.assertTrue(all(f.workflow == "b.yml" for f in report.for_workflow("b.yml")))

    def test_report_score_matches_workflow_scores(self) -> None:
        self.assertEqual(self.report.workflow_scores, (("ci.yml", self.report.score),))

    def test_report_score_is_rounded_to_one_decimal(self) -> None:
        content = workflow("      - run: npm ci\n")
        report = audit_ci_cache_effectiveness(
            [
                {"name": "a.yml", "content": content},
                {"name": "b.yml", "content": ""},
                {"name": "c.yml", "content": ""},
            ]
        )
        # (85 + 100 + 100) / 3 = 95.0
        self.assertEqual(report.score, 95.0)
        report = audit_ci_cache_effectiveness(
            [
                {"name": "a.yml", "content": content},
                {"name": "b.yml", "content": ""},
                {"name": "c.yml", "content": content},
            ]
        )
        # (85 + 100 + 85) / 3 = 90.0
        self.assertEqual(report.score, 90.0)

    def test_grade_follows_score(self) -> None:
        self.assertEqual(audit_ci_cache_effectiveness([]).grade, "A")
        self.assertEqual(audit(workflow("      - run: npm ci\n")).grade, "B")


class TestDeterminism(unittest.TestCase):
    def test_job_order_does_not_change_finding_content(self) -> None:
        first = (
            "name: ci\njobs:\n"
            "  a:\n    steps:\n      - run: npm ci\n"
            "  b:\n    steps:\n      - uses: actions/cache@v4\n        with:\n          path: .\n"
        )
        second = (
            "name: ci\njobs:\n"
            "  b:\n    steps:\n      - uses: actions/cache@v4\n        with:\n          path: .\n"
            "  a:\n    steps:\n      - run: npm ci\n"
        )
        left = audit(first).findings
        right = audit(second).findings
        self.assertEqual(sorted(f.rule for f in left), sorted(f.rule for f in right))
        self.assertEqual(sorted(f.job for f in left), sorted(f.job for f in right))

    def test_workflow_iterable_order_does_not_change_report(self) -> None:
        content = workflow("      - name: Save\n        uses: actions/cache@v4\n        with:\n          path: .\n")
        pair = [{"name": "b.yml", "content": content}, {"name": "a.yml", "content": content}]
        self.assertEqual(
            audit_ci_cache_effectiveness(pair).to_dict(),
            audit_ci_cache_effectiveness(pair[::-1]).to_dict(),
        )

    def test_repeated_calls_are_equal(self) -> None:
        content = workflow("      - run: npm ci\n")
        self.assertEqual(audit(content), audit(content))

    def test_findings_sorted_by_rule_order_on_same_line(self) -> None:
        # One line cannot carry two rules; check the sort key shape instead.
        content = workflow(
            "      - name: Save\n        uses: actions/cache@v4\n        with:\n          path: .\n"
        )
        report = audit(content)
        rules = [f.rule for f in report.findings]
        self.assertEqual(rules, ["missing_cache_key", "overly_broad_cache_paths"])
        self.assertTrue(all(a.line <= b.line for a, b in zip(report.findings, report.findings[1:])))

    def test_to_dict_is_equal_for_equal_inputs(self) -> None:
        content = workflow("      - run: npm ci\n")
        self.assertEqual(audit(content).to_dict(), audit(content).to_dict())


class TestMoreEdgeCases(unittest.TestCase):
    def test_restore_step_with_only_restore_keys_reports_missing_key(self) -> None:
        content = workflow(
            "      - name: Restore\n        uses: actions/cache/restore@v4\n        with:\n"
            "          path: ~/.npm\n          restore-keys: npm-\n"
        )
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_key"])
        self.assertIn("no key", report.findings[0].message)

    def test_save_with_only_restore_keys_reports_missing_key(self) -> None:
        content = workflow(save("Save", None, path="~/.npm", extra="restore-keys: npm-"))
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_key"])

    def test_cache_step_without_with_block(self) -> None:
        content = workflow("      - uses: actions/cache@v4\n")
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_key"])
        self.assertEqual(report.findings[0].step, "actions/cache@v4")

    def test_setup_action_with_cache_and_save_pair_is_clean(self) -> None:
        content = workflow(
            "      - uses: actions/setup-python@v5\n        with:\n          cache: pip\n"
            "      - run: pip install -r requirements.txt\n"
            + save("Save pip", "pip-k", path="~/.cache/pip")
        )
        self.assertEqual(audit(content).findings, ())

    def test_setup_action_without_cache_does_not_count_as_restore(self) -> None:
        content = workflow(
            "      - uses: actions/setup-python@v5\n        with:\n          python-version: '3.12'\n"
            "      - run: pip install -r requirements.txt\n"
        )
        self.assertEqual(rules_of(audit(content)), ["missing_cache_restore"])

    def test_non_cache_action_with_cache_input_is_ignored(self) -> None:
        content = workflow(
            "      - uses: some/other-action@v1\n        with:\n          cache: yes\n"
            "      - run: npm ci\n"
        )
        self.assertEqual(rules_of(audit(content)), ["missing_cache_restore"])

    def test_actions_cache_subpath_of_other_action_is_not_cache(self) -> None:
        content = workflow(
            "      - uses: actions/cache-extra@v1\n        with:\n          path: .\n"
        )
        self.assertEqual(audit(content).findings, ())

    def test_uppercase_action_name_is_recognised(self) -> None:
        content = workflow(
            "      - uses: Actions/Cache/Save@v4\n        with:\n          path: ~/.npm\n          key: k\n"
        )
        self.assertEqual(audit(content).findings, ())

    def test_windows_style_paths(self) -> None:
        content = workflow(save("Save", "k", path="C:\\Users\\runner\\AppData\\Local\\npm-cache"))
        self.assertEqual(audit(content).findings, ())

    def test_trailing_slash_path_is_normalised(self) -> None:
        content = workflow(save("Save", "k", path="~/.npm/"))
        self.assertEqual(audit(content).findings, ())

    def test_job_without_cache_steps_but_with_install_is_still_reported(self) -> None:
        content = workflow("      - run: pip install -e .\n")
        self.assertEqual(rules_of(audit(content)), ["missing_cache_restore"])

    def test_yaml_document_markers_and_leading_blank_lines(self) -> None:
        content = "\n\n---\n" + workflow("      - run: npm ci\n") + "\n...\n"
        self.assertEqual(rules_of(audit(content)), ["missing_cache_restore"])

    def test_step_with_if_and_env_conditions_is_still_checked(self) -> None:
        content = workflow(
            "      - uses: actions/cache@v4\n        if: always()\n        env:\n          FOO: bar\n"
            "        with:\n          path: .\n"
        )
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_key", "overly_broad_cache_paths"])

    def test_restore_with_expression_key_uses_it_verbatim_for_matching(self) -> None:
        key = "${{ hashFiles('requirements.lock') }}"
        content = workflow(restore("Restore", key) + save("Save", key))
        self.assertEqual(audit(content).findings, ())

    def test_two_jobs_with_same_missing_key_each_reported(self) -> None:
        content = (
            "name: ci\njobs:\n"
            "  a:\n    steps:\n" + restore("Restore a", "k") + "\n"
            "  b:\n    steps:\n" + restore("Restore b", "k")
        )
        report = audit(content)
        self.assertEqual([f.job for f in report.findings], ["a", "b"])

    def test_restore_and_save_with_different_keys_in_same_job(self) -> None:
        content = workflow(restore("Restore", "a") + save("Save", "b"))
        report = audit(content)
        self.assertEqual(rules_of(report), ["restore_without_save"])
        self.assertIn("'a'", report.findings[0].message)

    def test_restore_with_restore_keys_only_matching_save(self) -> None:
        # The restore's key must itself be present, restore-keys on the restore
        # are not considered when deciding whether a save exists.
        content = workflow(
            restore("Restore", "other", extra="restore-keys: k") + save("Save", "k")
        )
        report = audit(content)
        self.assertEqual(rules_of(report), ["restore_without_save"])

    def test_workflow_steps_only_string_without_jobs_is_clean(self) -> None:
        self.assertEqual(audit("steps:\n  - run: npm ci\n").findings, ())

    def test_multiple_install_commands_in_one_job_report_once(self) -> None:
        content = workflow("      - run: npm ci\n      - run: npm install\n      - run: pip install -e .\n")
        report = audit(content)
        self.assertEqual(rules_of(report), ["missing_cache_restore"])


if __name__ == "__main__":
    unittest.main()
