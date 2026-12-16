import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.cli import build_parser, main
from repo_ready.config import CONFIG_FILE

PYPROJECT = '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = []\n'
TEST_FILE = "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_ok(self):\n        pass\n"
# No lock file: a single WARN finding (dependency.lock_missing) on pyproject.toml.
WARN_REPO = {"pyproject.toml": PYPROJECT, "tests/test_ok.py": TEST_FILE}
# An unpinned lock file: a single FAIL finding (dependency.lock_unpinned).
FAIL_REPO = {**WARN_REPO, "requirements.lock": "requests\n"}


def run_cli(*argv: str) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(list(argv))
    return code, stdout.getvalue(), stderr.getvalue()


class FailOnTestCase(unittest.TestCase):
    def make_repo(self, files: dict[str, str], config: object = None) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name, text in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        if config is not None:
            text = config if isinstance(config, str) else json.dumps(config)
            (root / CONFIG_FILE).write_text(text, encoding="utf-8")
        return root

    def check(self, root: Path, *flags: str) -> tuple[int, str, str]:
        return run_cli("check", str(root), "--format", "json", *flags)

    def status(self, out: str) -> str:
        return json.loads(out)["status"]


class TestFailOnParser(unittest.TestCase):
    def test_defaults_to_none(self) -> None:
        self.assertIsNone(build_parser().parse_args(["check"]).fail_on)

    def test_accepts_warn_and_fail(self) -> None:
        for value in ("warn", "fail"):
            with self.subTest(value=value):
                args = build_parser().parse_args(["check", "--fail-on", value])
                self.assertEqual(args.fail_on, value)


class TestFailOnFlag(FailOnTestCase):
    def test_fail_on_fail_lets_warn_pass(self) -> None:
        root = self.make_repo(WARN_REPO)
        code, out, _ = self.check(root, "--fail-on", "fail")
        self.assertEqual(code, 0)
        self.assertEqual(self.status(out), "WARN")

    def test_fail_on_fail_still_fails_on_fail(self) -> None:
        root = self.make_repo(FAIL_REPO)
        code, out, _ = self.check(root, "--fail-on", "fail")
        self.assertEqual(code, 1)
        self.assertEqual(self.status(out), "FAIL")

    def test_fail_on_warn_fails_on_warn(self) -> None:
        root = self.make_repo(WARN_REPO)
        code, out, _ = self.check(root, "--fail-on", "warn")
        self.assertEqual(code, 1)
        self.assertEqual(self.status(out), "WARN")

    def test_omitted_flag_uses_default_warn(self) -> None:
        root = self.make_repo(WARN_REPO)
        code, _, _ = self.check(root)
        self.assertEqual(code, 1)

    def test_omitted_flag_uses_config_fail_on(self) -> None:
        root = self.make_repo(WARN_REPO, {"fail_on": "fail"})
        code, _, _ = self.check(root)
        self.assertEqual(code, 0)

    def test_cli_fail_on_warn_overrides_config_fail(self) -> None:
        root = self.make_repo(WARN_REPO, {"fail_on": "fail"})
        code, _, _ = self.check(root, "--fail-on", "warn")
        self.assertEqual(code, 1)

    def test_cli_fail_on_fail_overrides_config_warn(self) -> None:
        root = self.make_repo(WARN_REPO, {"fail_on": "warn"})
        code, _, _ = self.check(root, "--fail-on", "fail")
        self.assertEqual(code, 0)

    def test_invalid_fail_on_exits_two(self) -> None:
        root = self.make_repo(WARN_REPO)
        code, out, err = self.check(root, "--fail-on", "never")
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("usage:", err)


if __name__ == "__main__":
    unittest.main()
