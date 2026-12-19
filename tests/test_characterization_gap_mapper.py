import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.characterization_gap_mapper import (
    DEFAULT_HIGH_FAN_IN,
    map_characterization_gaps,
)

RESULT_KEYS = {
    "total_modules",
    "covered_modules",
    "gaps",
    "priority_counts",
    "migration_blockers",
    "coverage_ratio",
    "test_files",
    "parse_errors",
}


class GapMapperTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "repo"
        (self.root / "src").mkdir(parents=True)

    def write(self, rel: str, text: str = "") -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def map(self, **kwargs: object) -> dict:
        return map_characterization_gaps(self.root, **kwargs)

    def gap_names(self, result: dict) -> list[str]:
        return [gap["module"] for gap in result["gaps"]]


class TestHappyPath(GapMapperTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("src/app/__init__.py")
        self.write("src/app/__main__.py", "from app import cli\n")
        self.write("src/app/core.py")
        self.write("src/app/util.py", "from . import core\n")
        self.write("src/app/cli.py", "from app import core, util\n")
        self.write("src/app/api.py", "from .core import thing\nimport app.util\n")
        self.write("src/app/extra.py", "from app import core\n")

    def test_reports_untested_modules_by_fan_in(self) -> None:
        self.write("tests/test_cli.py", "import unittest\n")

        result = self.map()

        self.assertEqual(set(result), RESULT_KEYS)
        self.assertEqual(result["total_modules"], 5)
        self.assertEqual(result["covered_modules"], {"app.cli": ["tests/test_cli.py"]})
        self.assertEqual(self.gap_names(result), ["app.core", "app.util", "app.api", "app.extra"])
        core = result["gaps"][0]
        self.assertEqual(
            core,
            {
                "module": "app.core",
                "path": "src/app/core.py",
                "fan_in": 4,
                "fan_out": 0,
                "importers": ["app.api", "app.cli", "app.extra", "app.util"],
                "priority": "high",
            },
        )
        self.assertEqual(result["gaps"][1]["priority"], "medium")
        self.assertEqual(result["gaps"][2]["priority"], "low")
        self.assertEqual(result["priority_counts"], {"high": 1, "medium": 1, "low": 2})
        self.assertEqual(result["migration_blockers"], ["app.core"])
        self.assertEqual(result["coverage_ratio"], 0.2)
        self.assertEqual(result["test_files"], ["tests/test_cli.py"])
        self.assertEqual(result["parse_errors"], [])

    def test_ties_break_on_fan_out_then_name(self) -> None:
        result = self.map()

        # api and extra are both unimported; api imports more modules.
        self.assertEqual(self.gap_names(result)[-2:], ["app.api", "app.extra"])

    def test_import_in_test_covers_module(self) -> None:
        self.write(
            "tests/test_behaviour.py",
            "from app import core\n\ndef test_x():\n    import app.util as u\n",
        )
        self.write("tests/integration/test_api.py", "from app.api import thing\n")

        result = self.map()

        self.assertEqual(
            result["covered_modules"],
            {
                "app.api": ["tests/integration/test_api.py"],
                "app.core": ["tests/test_behaviour.py"],
                "app.util": ["tests/test_behaviour.py"],
            },
        )
        self.assertEqual(self.gap_names(result), ["app.cli", "app.extra"])
        self.assertEqual(result["migration_blockers"], [])

    def test_suffix_named_test_file_covers_module(self) -> None:
        self.write("tests/core_test.py")

        result = self.map()

        self.assertEqual(result["covered_modules"], {"app.core": ["tests/core_test.py"]})

    def test_module_covered_by_several_tests(self) -> None:
        self.write("tests/test_core.py")
        self.write("tests/test_other.py", "import app.core\n")

        result = self.map()

        self.assertEqual(
            result["covered_modules"]["app.core"], ["tests/test_core.py", "tests/test_other.py"]
        )

    def test_high_fan_in_threshold_is_configurable(self) -> None:
        result = self.map(high_fan_in=1)

        self.assertEqual(result["migration_blockers"], ["app.core", "app.util", "app.cli"])
        self.assertEqual(result["priority_counts"], {"high": 3, "medium": 0, "low": 2})
        self.assertEqual(DEFAULT_HIGH_FAN_IN, 3)

    def test_output_is_deterministic_and_json_serialisable(self) -> None:
        self.write("tests/test_util.py", "import app.core\n")

        first = self.map()
        second = self.map()

        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first)), first)


class TestEdgeCases(GapMapperTestCase):
    def test_empty_source_tree(self) -> None:
        result = self.map()

        self.assertEqual(result["total_modules"], 0)
        self.assertEqual(result["gaps"], [])
        self.assertEqual(result["coverage_ratio"], 1.0)
        self.assertEqual(result["priority_counts"], {"high": 0, "medium": 0, "low": 0})

    def test_missing_tests_dir_makes_everything_a_gap(self) -> None:
        self.write("src/mod.py")

        result = self.map()

        self.assertEqual(self.gap_names(result), ["mod"])
        self.assertEqual(result["test_files"], [])
        self.assertEqual(result["coverage_ratio"], 0.0)

    def test_packages_and_main_are_not_candidates(self) -> None:
        self.write("src/pkg/__init__.py")
        self.write("src/pkg/__main__.py")

        result = self.map()

        self.assertEqual(result["total_modules"], 0)
        self.assertEqual(result["gaps"], [])

    def test_non_test_files_are_ignored(self) -> None:
        self.write("src/helpers.py")
        self.write("tests/conftest.py", "import helpers\n")
        self.write("tests/helpers.py")
        self.write("tests/notes.txt", "test_helpers\n")

        result = self.map()

        self.assertEqual(result["test_files"], [])
        self.assertEqual(self.gap_names(result), ["helpers"])

    def test_relative_imports_in_tests_are_ignored(self) -> None:
        self.write("src/helpers.py")
        self.write("tests/test_suite.py", "from . import helpers\n")

        result = self.map()

        self.assertEqual(self.gap_names(result), ["helpers"])

    def test_external_imports_do_not_cover(self) -> None:
        self.write("src/os_tools.py")
        self.write("tests/test_misc.py", "import os\nfrom json import loads\n")

        result = self.map()

        self.assertEqual(self.gap_names(result), ["os_tools"])

    def test_name_match_covers_same_leaf_in_every_package(self) -> None:
        self.write("src/a/config.py")
        self.write("src/b/config.py")
        self.write("tests/test_config.py")

        result = self.map()

        self.assertEqual(sorted(result["covered_modules"]), ["a.config", "b.config"])

    def test_unparseable_files_are_reported(self) -> None:
        self.write("src/broken.py", "def (:\n")
        self.write("src/good.py")
        self.write("tests/test_good.py", "def (:\n")

        result = self.map()

        self.assertEqual(result["parse_errors"], ["src/broken.py", "tests/test_good.py"])
        self.assertEqual(result["covered_modules"], {"good": ["tests/test_good.py"]})
        self.assertEqual(result["total_modules"], 1)

    def test_skips_cache_and_hidden_test_dirs(self) -> None:
        self.write("src/mod.py")
        self.write("tests/__pycache__/test_mod.py")
        self.write("tests/.hidden/test_mod.py")

        result = self.map()

        self.assertEqual(result["test_files"], [])
        self.assertEqual(self.gap_names(result), ["mod"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinked_test_files_are_not_followed(self) -> None:
        self.write("src/mod.py")
        target = self.write("elsewhere/test_mod.py")
        (self.root / "tests").mkdir()
        try:
            os.symlink(target, self.root / "tests" / "test_mod.py")
        except OSError:
            self.skipTest("cannot create symlink")

        result = self.map()

        self.assertEqual(result["test_files"], [])

    def test_custom_directories(self) -> None:
        self.write("lib/mod.py")
        self.write("spec/test_mod.py")

        result = self.map(package_dir="lib", tests_dir="spec")

        self.assertEqual(result["covered_modules"], {"mod": ["spec/test_mod.py"]})

    def test_rejects_invalid_tests_dir(self) -> None:
        for bad in ("../tests", "/tmp/tests", "a/../../b"):
            with self.subTest(tests_dir=bad), self.assertRaises(ValueError):
                self.map(tests_dir=bad)

    def test_rejects_invalid_threshold(self) -> None:
        for bad in (0, -1, True, 1.5, "3"):
            with self.subTest(high_fan_in=bad), self.assertRaises(ValueError):
                self.map(high_fan_in=bad)

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            map_characterization_gaps(self.root / "nope")


if __name__ == "__main__":
    unittest.main()
