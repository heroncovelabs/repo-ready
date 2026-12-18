import tempfile
import unittest
from pathlib import Path

from repo_ready.workflow_matrix import check_ci_workflows

SHA = "b4ffde65f46336ab88eb53be808477a3936bae11"

GOOD = f"""\
name: ci
on:
  push:
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-latest
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@{SHA}
      - uses: actions/cache@{SHA}
        with:
          path: ~/.cache
      - run: |
          echo "uses: foo/bar@main"
"""


class _Tree:
    def __init__(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def write(self, name: str, content: str) -> None:
        wf = self.root / ".github" / "workflows"
        wf.mkdir(parents=True, exist_ok=True)
        (wf / name).write_text(content, encoding="utf-8")

    def close(self) -> None:
        self._tmp.cleanup()


class TestCheckCiWorkflows(unittest.TestCase):
    def setUp(self) -> None:
        self.tree = _Tree()
        self.addCleanup(self.tree.close)

    def _check(self) -> dict:
        return check_ci_workflows(self.tree.root)

    def _file(self, result: dict, name: str = "ci.yml") -> dict:
        matches = [f for f in result["files"] if f["file"].endswith(name)]
        self.assertEqual(len(matches), 1)
        return matches[0]

    def test_clean_workflow_has_no_warnings(self) -> None:
        self.tree.write("ci.yml", GOOD)
        result = self._check()
        f = self._file(result)
        self.assertEqual(result["warnings"], [])
        self.assertTrue(f["has_permissions"])
        self.assertTrue(f["has_cache"])
        self.assertEqual(f["unpinned_actions"], [])
        self.assertEqual(
            f["pinned_actions"],
            [f"actions/checkout@{SHA}", f"actions/cache@{SHA}"],
        )
        self.assertEqual(f["jobs"], [{"name": "test", "has_timeout": True, "reusable": False}])

    def test_missing_directory_is_empty(self) -> None:
        result = self._check()
        self.assertEqual(result["files"], [])
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["summary"]["files"], 0)

    def test_non_yaml_files_ignored(self) -> None:
        self.tree.write("notes.txt", "uses: a/b@main\n")
        self.assertEqual(self._check()["files"], [])

    def test_yaml_extension_accepted(self) -> None:
        self.tree.write("lint.yaml", GOOD)
        result = self._check()
        self.assertEqual(len(result["files"]), 1)
        self.assertTrue(result["files"][0]["file"].endswith("lint.yaml"))

    def test_main_ref_warns(self) -> None:
        self.tree.write(
            "ci.yml",
            GOOD.replace(f"actions/cache@{SHA}", "actions/cache@main"),
        )
        result = self._check()
        f = self._file(result)
        self.assertEqual(f["unpinned_actions"], ["actions/cache@main"])
        self.assertEqual(len(result["warnings"]), 1)
        self.assertIn("floating @main", result["warnings"][0])

    def test_master_ref_warns(self) -> None:
        self.tree.write("ci.yml", GOOD.replace(f"@{SHA}", "@master", 1))
        result = self._check()
        self.assertTrue(any("floating @master" in w for w in result["warnings"]))

    def test_tag_ref_unpinned_without_floating_warning(self) -> None:
        self.tree.write("ci.yml", GOOD.replace(f"@{SHA}", "@v4", 1))
        result = self._check()
        f = self._file(result)
        self.assertEqual(f["unpinned_actions"], ["actions/checkout@v4"])
        self.assertFalse(any("floating" in w for w in result["warnings"]))

    def test_quoted_uses_is_parsed(self) -> None:
        self.tree.write(
            "ci.yml",
            GOOD.replace(f"uses: actions/checkout@{SHA}", f'uses: "actions/checkout@{SHA}"'),
        )
        f = self._file(self._check())
        self.assertIn(f"actions/checkout@{SHA}", f["pinned_actions"])

    def test_local_and_docker_refs_ignored(self) -> None:
        content = GOOD.replace(
            "      - run: |",
            "      - uses: ./.github/actions/local\n"
            f"      - uses: docker://alpine@sha256:{'a' * 64}\n"
            "      - run: |",
        )
        self.tree.write("ci.yml", content)
        f = self._file(self._check())
        self.assertEqual(f["unpinned_actions"], [])

    def test_uppercase_sha_is_unpinned(self) -> None:
        self.tree.write("ci.yml", GOOD.replace(SHA, SHA.upper()))
        f = self._file(self._check())
        self.assertEqual(len(f["unpinned_actions"]), 2)

    def test_missing_permissions_warns(self) -> None:
        content = GOOD.replace("permissions:\n  contents: read\n", "")
        self.tree.write("ci.yml", content)
        result = self._check()
        f = self._file(result)
        self.assertFalse(f["has_permissions"])
        self.assertTrue(any("no top-level permissions" in w for w in result["warnings"]))

    def test_nested_permissions_not_top_level(self) -> None:
        content = GOOD.replace(
            "permissions:\n  contents: read\n", ""
        ).replace("    runs-on: ubuntu-latest", "    permissions:\n      contents: read\n    runs-on: ubuntu-latest")
        self.tree.write("ci.yml", content)
        self.assertFalse(self._file(self._check())["has_permissions"])

    def test_missing_timeout_warns(self) -> None:
        self.tree.write("ci.yml", GOOD.replace("    timeout-minutes: 10\n", ""))
        result = self._check()
        f = self._file(result)
        self.assertEqual(f["jobs"][0]["has_timeout"], False)
        self.assertTrue(any("'test' has no timeout-minutes" in w for w in result["warnings"]))

    def test_reusable_job_exempt_from_timeout(self) -> None:
        content = (
            "on: push\n"
            "permissions: {}\n"
            "jobs:\n"
            "  call:\n"
            "    uses: org/repo/.github/workflows/x.yml@" + SHA + "\n"
        )
        self.tree.write("ci.yml", content)
        result = self._check()
        f = self._file(result)
        self.assertEqual(f["jobs"], [{"name": "call", "has_timeout": False, "reusable": True}])
        self.assertEqual(result["warnings"], [])
        self.assertEqual(f["pinned_actions"], [f"org/repo/.github/workflows/x.yml@{SHA}"])

    def test_multiple_jobs_counted(self) -> None:
        content = (
            "permissions:\n  contents: read\n"
            "jobs:\n"
            "  a:\n"
            "    timeout-minutes: 5\n"
            "    steps:\n"
            "      - run: echo a\n"
            "  b:\n"
            "    runs-on: x\n"
            "    steps:\n"
            "      - run: echo b\n"
        )
        self.tree.write("ci.yml", content)
        result = self._check()
        f = self._file(result)
        self.assertEqual([j["name"] for j in f["jobs"]], ["a", "b"])
        self.assertEqual([j["has_timeout"] for j in f["jobs"]], [True, False])
        self.assertEqual(result["summary"]["jobs_total"], 2)
        self.assertEqual(result["summary"]["jobs_with_timeout"], 1)

    def test_cache_input_detected(self) -> None:
        content = (
            "permissions: read-all\n"
            "jobs:\n"
            "  t:\n"
            "    timeout-minutes: 3\n"
            "    steps:\n"
            f"      - uses: actions/setup-python@{SHA}\n"
            "        with:\n"
            "          cache: pip\n"
        )
        self.tree.write("ci.yml", content)
        result = self._check()
        self.assertTrue(self._file(result)["has_cache"])
        self.assertEqual(result["summary"]["files_with_cache"], 1)

    def test_no_cache_when_absent(self) -> None:
        self.tree.write("ci.yml", GOOD.replace(f"      - uses: actions/cache@{SHA}\n        with:\n          path: ~/.cache\n", ""))
        self.assertFalse(self._file(self._check())["has_cache"])

    def test_comments_ignored(self) -> None:
        content = "# uses: actions/checkout@main\n" + GOOD
        self.tree.write("ci.yml", content)
        result = self._check()
        self.assertEqual(self._file(result)["unpinned_actions"], [])
        self.assertEqual(result["warnings"], [])

    def test_summary_counts(self) -> None:
        self.tree.write("ci.yml", GOOD)
        self.tree.write("other.yml", GOOD.replace(f"@{SHA}", "@main", 1))
        result = self._check()
        s = result["summary"]
        self.assertEqual(s["files"], 2)
        self.assertEqual(s["actions_pinned"], 3)
        self.assertEqual(s["actions_unpinned"], 1)
        self.assertEqual(s["files_with_permissions"], 2)
        self.assertEqual(s["jobs_total"], 2)
        self.assertEqual(s["jobs_with_timeout"], 2)

    def test_deterministic_output(self) -> None:
        self.tree.write("b.yml", GOOD.replace(f"@{SHA}", "@main", 1))
        self.tree.write("a.yml", GOOD.replace("    timeout-minutes: 10\n", ""))
        first = self._check()
        second = self._check()
        self.assertEqual(first, second)
        self.assertEqual([f["file"] for f in first["files"]],
                         [".github/workflows/a.yml", ".github/workflows/b.yml"])
        self.assertEqual(first["warnings"], sorted(first["warnings"]))


if __name__ == "__main__":
    unittest.main()
