import textwrap
import unittest

from repo_ready.repo_ops_dead_symbol_finder import (
    DeadSymbol,
    find_dead_in_source,
    find_dead_private_helpers,
)


def _src(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


def _names(source: str) -> list[str]:
    return [symbol.name for symbol in find_dead_in_source("mod", _src(source))]


class TestDetection(unittest.TestCase):
    def test_unreferenced_private_helper_is_reported(self) -> None:
        source = """
        def public():
            return 1

        def _unused():
            return 2
        """
        self.assertEqual(
            find_dead_in_source("pkg.util", _src(source)),
            [DeadSymbol(module="pkg.util", name="_unused", line=4)],
        )

    def test_called_helper_is_live(self) -> None:
        source = """
        def _helper():
            return 1

        def public():
            return _helper()
        """
        self.assertEqual(_names(source), [])

    def test_public_functions_are_never_reported(self) -> None:
        self.assertEqual(_names("def unused():\n    pass\n"), [])

    def test_dunder_functions_are_not_helpers(self) -> None:
        self.assertEqual(_names("def __getattr__(name):\n    raise AttributeError\n"), [])

    def test_async_helper_is_reported(self) -> None:
        self.assertEqual(_names("async def _fetch():\n    pass\n"), ["_fetch"])

    def test_reference_as_callback_or_alias_counts(self) -> None:
        source = """
        def _key(item):
            return item

        def _alias_target():
            pass

        handler = _alias_target
        ordered = sorted([], key=_key)
        """
        self.assertEqual(_names(source), [])

    def test_reference_from_class_body_and_default_counts(self) -> None:
        source = """
        def _default():
            return 0

        def _in_method():
            return 1

        def public(value=_default):
            return value

        class Thing:
            def run(self):
                return _in_method()
        """
        self.assertEqual(_names(source), [])

    def test_self_recursion_does_not_keep_helper_alive(self) -> None:
        source = """
        def _countdown(n):
            return _countdown(n - 1) if n else 0
        """
        self.assertEqual(_names(source), ["_countdown"])

    def test_mutual_references_keep_both_alive(self) -> None:
        source = """
        def _ping(n):
            return _pong(n)

        def _pong(n):
            return _ping(n)
        """
        self.assertEqual(_names(source), [])

    def test_name_in_dunder_all_counts_as_reference(self) -> None:
        source = """
        __all__ = ["_exported"]
        __all__ += ("_appended",)

        def _exported():
            pass

        def _appended():
            pass
        """
        self.assertEqual(_names(source), [])

    def test_decorated_helper_is_never_reported(self) -> None:
        source = """
        import functools

        @functools.lru_cache
        def _cached():
            pass
        """
        self.assertEqual(_names(source), [])

    def test_store_only_use_is_not_a_reference(self) -> None:
        source = """
        def _shadowed():
            pass

        def public():
            _shadowed = 1
            return 2
        """
        self.assertEqual(_names(source), ["_shadowed"])

    def test_attribute_with_same_name_is_not_a_reference(self) -> None:
        source = """
        def _close():
            pass

        def public(handle):
            handle._close()
        """
        self.assertEqual(_names(source), ["_close"])

    def test_methods_and_nested_functions_are_ignored(self) -> None:
        source = """
        class Thing:
            def _method(self):
                pass

        def public():
            def _inner():
                pass
            return 1
        """
        self.assertEqual(_names(source), [])

    def test_helpers_in_module_level_blocks_are_found(self) -> None:
        source = """
        import sys

        if sys.platform == "win32":
            def _windows():
                pass
        else:
            def _posix():
                pass

        try:
            import json
        except ImportError:
            def _fallback():
                pass
        """
        self.assertEqual(_names(source), ["_windows", "_posix", "_fallback"])

    def test_redefinition_reported_once_at_first_line(self) -> None:
        source = """
        def _twice():
            pass

        def _twice():
            return _twice
        """
        self.assertEqual(
            find_dead_in_source("mod", _src(source)),
            [DeadSymbol(module="mod", name="_twice", line=1)],
        )

    def test_bare_underscore_is_not_a_helper(self) -> None:
        self.assertEqual(_names("def _():\n    pass\n"), [])

    def test_empty_source_has_no_dead_helpers(self) -> None:
        self.assertEqual(_names(""), [])


class TestMultipleModules(unittest.TestCase):
    def test_references_do_not_cross_modules(self) -> None:
        modules = {
            "private repo/b.py": "from a import _shared\n_shared()\n",
            "public repo/a.py": "def _shared():\n    pass\n",
        }
        self.assertEqual(
            find_dead_private_helpers(modules),
            [DeadSymbol(module="public repo/a.py", name="_shared", line=1)],
        )

    def test_output_is_sorted_and_deterministic(self) -> None:
        modules = {
            "z.py": "def _b():\n    pass\ndef _a():\n    pass\n",
            "a.py": "def _only():\n    pass\n",
        }
        expected = [
            DeadSymbol(module="a.py", name="_only", line=1),
            DeadSymbol(module="z.py", name="_b", line=1),
            DeadSymbol(module="z.py", name="_a", line=3),
        ]
        self.assertEqual(find_dead_private_helpers(modules), expected)
        reordered = dict(reversed(list(modules.items())))
        self.assertEqual(find_dead_private_helpers(reordered), expected)

    def test_module_names_are_stripped(self) -> None:
        result = find_dead_private_helpers({"  mod.py  ": "def _x():\n    pass\n"})
        self.assertEqual(result[0].module, "mod.py")

    def test_empty_mapping_returns_empty_list(self) -> None:
        self.assertEqual(find_dead_private_helpers({}), [])

    def test_to_dict(self) -> None:
        symbol = DeadSymbol(module="Graded.check", name="_x", line=3)
        self.assertEqual(
            symbol.to_dict(), {"module": "Graded.check", "name": "_x", "line": 3}
        )


class TestInvalidInput(unittest.TestCase):
    def test_modules_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            find_dead_private_helpers([("a.py", "")])  # type: ignore[arg-type]

    def test_module_name_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            find_dead_private_helpers({1: ""})  # type: ignore[dict-item]

    def test_blank_module_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            find_dead_private_helpers({"   ": ""})

    def test_duplicate_module_name_after_strip_rejected(self) -> None:
        with self.assertRaises(ValueError):
            find_dead_private_helpers({"a.py": "", " a.py": ""})

    def test_source_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            find_dead_private_helpers({"a.py": b"def _x(): pass"})  # type: ignore[dict-item]

    def test_syntax_error_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "broken.py"):
            find_dead_private_helpers({"broken.py": "def _x(:\n"})

    def test_null_byte_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            find_dead_in_source("nul.py", "x = 1\0\n")


if __name__ == "__main__":
    unittest.main()
