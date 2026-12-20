import dataclasses
import unittest

from repo_ready.ci_regression_repro_packager import (
    ReproPackage,
    ReproStep,
    build_repro_package,
    render_repro_markdown,
)

SHA1 = "0123456789abcdef0123456789abcdef01234567"
SHA256 = "0123456789abcdef" * 4


class BuildReproPackageTests(unittest.TestCase):
    def test_builds_sorted_deterministic_package(self) -> None:
        package = build_repro_package(
            "login fails",
            SHA1,
            ["tests/test_b.py::test_two", "tests/test_a.py::test_one"],
        )
        expected_command = "pytest tests/test_a.py::test_one tests/test_b.py::test_two"
        self.assertEqual(
            package,
            ReproPackage(
                regression="login fails",
                base_commit=SHA1,
                steps=(
                    ReproStep(f"git checkout {SHA1}", 0),
                    ReproStep("python -m pip install -e .", 0),
                    ReproStep(expected_command, 1),
                ),
                test_command=expected_command,
            ),
        )

    def test_input_order_and_duplicates_do_not_matter(self) -> None:
        first = build_repro_package("r", SHA1, ["b", "a", "b"])
        second = build_repro_package("r", SHA1, ("a", "b"))
        self.assertEqual(first, second)
        self.assertEqual(first.test_command, "pytest a b")

    def test_accepts_sha256_commit(self) -> None:
        package = build_repro_package("r", SHA256, ["t"])
        self.assertEqual(package.base_commit, SHA256)
        self.assertEqual(package.steps[0].command, f"git checkout {SHA256}")

    def test_quotes_test_ids_with_shell_characters(self) -> None:
        package = build_repro_package("r", SHA1, ["test_x[a b]"])
        self.assertEqual(package.test_command, "pytest 'test_x[a b]'")

    def test_package_is_immutable(self) -> None:
        package = build_repro_package("r", SHA1, ["t"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            package.test_command = "other"  # type: ignore[misc]


class RunnerSelectionTests(unittest.TestCase):
    def test_default_runner_is_pytest(self) -> None:
        self.assertEqual(build_repro_package("r", SHA1, ["t"]).test_command, "pytest t")

    def test_custom_runner_is_used_in_test_step(self) -> None:
        package = build_repro_package(
            "r", SHA1, ["pkg.tests.test_b", "pkg.tests.test_a"], runner="python -m unittest"
        )
        expected = "python -m unittest pkg.tests.test_a pkg.tests.test_b"
        self.assertEqual(package.test_command, expected)
        self.assertEqual(package.steps[-1], ReproStep(expected, 1))


class RenderReproMarkdownTests(unittest.TestCase):
    def test_renders_numbered_bash_blocks(self) -> None:
        package = build_repro_package("login fails", SHA1, ["t2", "t1"])
        self.assertEqual(
            render_repro_markdown(package),
            "# Regression reproduction: login fails\n"
            "\n"
            f"Base commit: `{SHA1}`\n"
            "\n"
            "## Steps\n"
            "\n"
            "1. Expected exit code: 0\n"
            "\n"
            "```bash\n"
            f"git checkout {SHA1}\n"
            "```\n"
            "\n"
            "2. Expected exit code: 0\n"
            "\n"
            "```bash\n"
            "python -m pip install -e .\n"
            "```\n"
            "\n"
            "3. Expected exit code: 1\n"
            "\n"
            "```bash\n"
            "pytest t1 t2\n"
            "```\n",
        )

    def test_rendering_is_deterministic(self) -> None:
        first = render_repro_markdown(build_repro_package("r", SHA1, ["b", "a"]))
        second = render_repro_markdown(build_repro_package("r", SHA1, ["a", "b"]))
        self.assertEqual(first, second)


class ErrorCaseTests(unittest.TestCase):
    def test_rejects_invalid_commits(self) -> None:
        for commit in ("", "abc123", SHA1.upper(), SHA1[:-1], SHA1 + "0", "g" * 40, SHA1 + "\n"):
            with self.subTest(commit=commit), self.assertRaises(ValueError):
                build_repro_package("r", commit, ["t"])

    def test_rejects_empty_failing_tests(self) -> None:
        with self.assertRaises(ValueError):
            build_repro_package("r", SHA1, [])

    def test_rejects_blank_test_ids_and_bare_string(self) -> None:
        for tests in (["t", "  "], "tests/test_a.py"):
            with self.subTest(tests=tests), self.assertRaises(ValueError):
                build_repro_package("r", SHA1, tests)

    def test_rejects_blank_regression_and_runner(self) -> None:
        with self.assertRaises(ValueError):
            build_repro_package("  ", SHA1, ["t"])
        with self.assertRaises(ValueError):
            build_repro_package("r", SHA1, ["t"], runner=" ")


if __name__ == "__main__":
    unittest.main()
