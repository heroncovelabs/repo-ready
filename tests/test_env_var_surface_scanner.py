import tempfile
import unittest
from pathlib import Path

from repo_ready.env_var_surface_scanner import (
    ACCESSORS,
    EnvVarRead,
    EnvVarSurface,
    ParseFailure,
    collect_python_sources,
    render_env_var_surface,
    scan_env_var_surface,
)


def _scan(source: str, path: str = "app.py") -> EnvVarSurface:
    return scan_env_var_surface({path: source})


class TestDetectedReads(unittest.TestCase):
    def test_all_accessors_are_detected(self) -> None:
        source = (
            "import os\n"
            "a = os.environ['SUB']\n"
            "b = os.getenv('GETENV')\n"
            "c = os.environ.get('GET')\n"
            "d = os.environ.setdefault('SETDEFAULT', 'x')\n"
            "e = os.environ.pop('POP', None)\n"
            "f = 'CONTAINS' in os.environ\n"
        )
        surface = _scan(source)
        self.assertEqual(
            [(read.key, read.accessor, read.line) for read in surface.reads],
            [
                ("SUB", "subscript", 2),
                ("GETENV", "getenv", 3),
                ("GET", "get", 4),
                ("SETDEFAULT", "setdefault", 5),
                ("POP", "pop", 6),
                ("CONTAINS", "contains", 7),
            ],
        )
        self.assertEqual({read.accessor for read in surface.reads}, set(ACCESSORS))

    def test_columns_are_one_based(self) -> None:
        surface = _scan("import os\nx = os.getenv('A')\n")
        self.assertEqual(surface.reads, (EnvVarRead("app.py", 2, 5, "A", "getenv", False),))

    def test_has_default_positional_and_keyword(self) -> None:
        source = (
            "import os\n"
            "os.getenv('A', '1')\n"
            "os.getenv('B', default='1')\n"
            "os.environ.get('C')\n"
            "os.environ.get('D', None)\n"
            "os.environ['E']\n"
        )
        defaults = {read.key: read.has_default for read in _scan(source).reads}
        self.assertEqual(defaults, {"A": True, "B": True, "C": False, "D": True, "E": False})

    def test_default_values_are_never_recorded(self) -> None:
        stand_in = "hunter2"
        surface = _scan(f"import os\nos.getenv('DB_PASSWORD', '{stand_in}')\n")
        self.assertEqual(surface.keys, ("DB_PASSWORD",))
        self.assertNotIn(stand_in, repr(surface))
        self.assertNotIn(stand_in, render_env_var_surface(surface))

    def test_key_keyword_argument(self) -> None:
        surface = _scan("import os\nos.getenv(key='KW')\n")
        self.assertEqual(surface.keys, ("KW",))

    def test_not_in_membership(self) -> None:
        surface = _scan("import os\nif 'X' not in os.environ:\n    pass\n")
        self.assertEqual([(r.key, r.accessor) for r in surface.reads], [("X", "contains")])

    def test_chained_comparison_uses_correct_left_operand(self) -> None:
        surface = _scan("import os\nok = 'A' in os.environ in {}\n")
        self.assertEqual([(r.key, r.accessor) for r in surface.reads], [("A", "contains")])

    def test_writes_and_deletes_are_not_reads(self) -> None:
        source = "import os\nos.environ['W'] = '1'\ndel os.environ['D']\n"
        self.assertEqual(_scan(source).reads, ())

    def test_nested_functions_and_classes_are_scanned(self) -> None:
        source = (
            "import os\n"
            "class Settings:\n"
            "    port = os.getenv('PORT')\n"
            "    def host(self):\n"
            "        return (lambda: os.environ['HOST'])()\n"
        )
        self.assertEqual(_scan(source).keys, ("HOST", "PORT"))


class TestImportResolution(unittest.TestCase):
    def test_module_alias(self) -> None:
        self.assertEqual(_scan("import os as o\no.getenv('A')\n").keys, ("A",))

    def test_from_import_names_and_aliases(self) -> None:
        source = (
            "from os import environ, getenv as ge\n"
            "environ['A']\n"
            "ge('B')\n"
            "environ.get('C')\n"
        )
        self.assertEqual(_scan(source).keys, ("A", "B", "C"))

    def test_submodule_import_binds_os(self) -> None:
        self.assertEqual(_scan("import os.path\nos.environ['A']\n").keys, ("A",))

    def test_unimported_names_do_not_match(self) -> None:
        source = "environ = {}\nenviron['A']\ngetenv('B')\nos.getenv('C')\n"
        self.assertEqual(_scan(source).reads, ())

    def test_other_modules_do_not_match(self) -> None:
        source = (
            "import posixpath as os\n"
            "from config import environ\n"
            "from .os import getenv\n"
            "environ['A']\n"
            "getenv('B')\n"
        )
        self.assertEqual(_scan(source).reads, ())

    def test_aliased_submodule_is_not_os(self) -> None:
        self.assertEqual(_scan("import os.path as p\np.environ['A']\n").reads, ())


class TestDynamicReads(unittest.TestCase):
    def test_non_literal_keys_are_dynamic(self) -> None:
        source = (
            "import os\n"
            "name = 'A'\n"
            "os.getenv(name)\n"
            "os.environ[f'{name}_X']\n"
            "os.environ.get(*args)\n"
            "os.getenv(**kwargs)\n"
            "os.environ[1]\n"
        )
        surface = _scan(source)
        self.assertEqual(surface.keys, ())
        self.assertEqual([read.line for read in surface.dynamic_reads], [3, 4, 5, 6, 7])

    def test_call_without_arguments_is_ignored(self) -> None:
        self.assertEqual(_scan("import os\nos.getenv()\n").reads, ())


class TestSurfaceAggregation(unittest.TestCase):
    def test_reads_are_sorted_across_files_and_keys_deduplicated(self) -> None:
        sources = {
            "pkg/b.py": "import os\nos.getenv('SHARED')\n",
            "pkg/a.py": "import os\nos.getenv('ZETA')\nos.environ['SHARED']\n",
        }
        surface = scan_env_var_surface(sources)
        self.assertEqual(
            [(read.path, read.line) for read in surface.reads],
            [("pkg/a.py", 2), ("pkg/a.py", 3), ("pkg/b.py", 2)],
        )
        self.assertEqual(surface.keys, ("SHARED", "ZETA"))
        self.assertEqual([r.path for r in surface.reads_of("SHARED")], ["pkg/a.py", "pkg/b.py"])

    def test_output_is_independent_of_input_order(self) -> None:
        items = [
            ("c.py", "import os\nos.getenv('C')\n"),
            ("a.py", "import os\nos.getenv('A')\n"),
            ("b.py", "def broken(:\n"),
        ]
        forward = scan_env_var_surface(dict(items))
        backward = scan_env_var_surface(dict(reversed(items)))
        self.assertEqual(forward, backward)
        self.assertEqual(render_env_var_surface(forward), render_env_var_surface(backward))

    def test_backslash_paths_are_normalized(self) -> None:
        surface = scan_env_var_surface({"pkg\\mod.py": "import os\nos.getenv('A')\n"})
        self.assertEqual(surface.reads[0].path, "pkg/mod.py")

    def test_bytes_sources_are_accepted(self) -> None:
        surface = scan_env_var_surface({"a.py": b"import os\nos.getenv('A')\n"})
        self.assertEqual(surface.keys, ("A",))

    def test_empty_mapping(self) -> None:
        self.assertEqual(scan_env_var_surface({}), EnvVarSurface((), ()))

    def test_file_without_os_import_yields_nothing(self) -> None:
        self.assertEqual(_scan("x = 1\n").reads, ())


class TestInvalidInput(unittest.TestCase):
    def test_syntax_error_is_reported_not_raised(self) -> None:
        surface = scan_env_var_surface(
            {"bad.py": "import os\ndef f(:\n", "ok.py": "import os\nos.getenv('A')\n"}
        )
        self.assertEqual(surface.keys, ("A",))
        self.assertEqual(len(surface.parse_failures), 1)
        failure = surface.parse_failures[0]
        self.assertIsInstance(failure, ParseFailure)
        self.assertEqual((failure.path, failure.line), ("bad.py", 2))
        self.assertTrue(failure.message)

    def test_null_byte_source_is_reported(self) -> None:
        surface = scan_env_var_surface({"nul.py": "x = 1\0\n"})
        self.assertEqual([f.path for f in surface.parse_failures], ["nul.py"])

    def test_non_mapping_sources_raise_type_error(self) -> None:
        for bad in (None, "import os", [("a.py", "x")]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    scan_env_var_surface(bad)  # type: ignore[arg-type]

    def test_non_string_path_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            scan_env_var_surface({1: "x"})  # type: ignore[dict-item]

    def test_non_text_source_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            scan_env_var_surface({"a.py": 42})  # type: ignore[dict-item]

    def test_empty_path_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            scan_env_var_surface({"  ": "x = 1\n"})

    def test_colliding_paths_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            scan_env_var_surface({"a/b.py": "", "a\\b.py": ""})


class TestCollectPythonSources(unittest.TestCase):
    def test_collects_python_files_and_skips_hidden_and_cache_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir()
            (root / "pkg" / "mod.py").write_text("import os\nos.getenv('A')\n")
            (root / "top.py").write_text("import os\nos.environ['B']\n")
            (root / "notes.txt").write_text("os.getenv('IGNORED')\n")
            (root / ".venv").mkdir()
            (root / ".venv" / "lib.py").write_text("import os\nos.getenv('HIDDEN')\n")
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "x.py").write_text("import os\nos.getenv('CACHE')\n")

            sources = collect_python_sources(root)
            self.assertEqual(list(sources), ["pkg/mod.py", "top.py"])
            self.assertEqual(scan_env_var_surface(sources).keys, ("A", "B"))
            self.assertEqual(collect_python_sources(str(root)), sources)

    def test_missing_directory_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                collect_python_sources(Path(tmp) / "missing")

    def test_non_path_root_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            collect_python_sources(123)  # type: ignore[arg-type]


class TestRender(unittest.TestCase):
    def test_public_repo_report(self) -> None:
        surface = scan_env_var_surface(
            {
                "a.py": "import os\nos.getenv('PORT', '8080')\nos.environ[name]\n",
                "b.py": "import os\nos.environ['PORT']\n",
                "c.py": "def f(:\n",
            }
        )
        expected = (
            "# Environment variable surface (public repo)\n"
            "\n"
            "- Keys: 1\n"
            "- Reads: 3\n"
            "- Dynamic reads: 1\n"
            "- Unparsed files: 1\n"
            "\n"
            "| Key | Reads | With default | Locations |\n"
            "| --- | --- | --- | --- |\n"
            "| `PORT` | 2 | 1 | `a.py:2`, `b.py:2` |\n"
            "\n"
            "## Dynamic reads\n"
            "\n"
            "- `a.py:3` (subscript)\n"
            "\n"
            "## Unparsed files\n"
            "\n"
            f"- `c.py:1`: {surface.parse_failures[0].message}\n"
            "\n"
            "The Ormas team\n"
        )
        self.assertEqual(render_env_var_surface(surface), expected)
        self.assertNotIn("8080", render_env_var_surface(surface))

    def test_private_repo_report_without_keys(self) -> None:
        report = render_env_var_surface(EnvVarSurface((), ()), visibility="private")
        self.assertTrue(report.startswith("# Environment variable surface (private repo)\n"))
        self.assertIn("No literal environment variable keys were found.", report)
        self.assertNotIn("## Dynamic reads", report)
        self.assertTrue(report.endswith("The Ormas team\n"))

    def test_invalid_visibility_raises_value_error(self) -> None:
        for bad in ("internal", "", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    render_env_var_surface(EnvVarSurface((), ()), visibility=bad)  # type: ignore[arg-type]

    def test_invalid_surface_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            render_env_var_surface({"reads": ()})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
