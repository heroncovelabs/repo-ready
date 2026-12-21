import unittest

from repo_ready.public_api_surface_diff import diff_public_api


def kinds(old, new):
    return [(f.kind, f.symbol) for f in diff_public_api(old, new).findings]


class TestPublicApiSurfaceDiff(unittest.TestCase):
    def test_identical_ok(self):
        src = "def f(a, b=1):\n    pass\n"
        self.assertTrue(diff_public_api(src, src).ok)

    def test_removed_function_and_class(self):
        old = "def f(): pass\nclass C: pass\ndef g(): pass\n"
        new = "def g(): pass\n"
        self.assertEqual(kinds(old, new), [("removed_class", "C"), ("removed_function", "f")])

    def test_private_removal_ignored(self):
        self.assertTrue(diff_public_api("def _h(): pass\n", "").ok)

    def test_added_function_ok(self):
        self.assertTrue(diff_public_api("", "def f(): pass\n").ok)

    def test_default_removed(self):
        self.assertEqual(kinds("def f(a=1): pass\n", "def f(a): pass\n"), [("default_removed", "f")])

    def test_default_changed(self):
        self.assertEqual(kinds("def f(a=1): pass\n", "def f(a=2): pass\n"), [("default_changed", "f")])

    def test_default_added_ok(self):
        self.assertTrue(diff_public_api("def f(a): pass\n", "def f(a=1): pass\n").ok)

    def test_kwonly_default_removed(self):
        self.assertEqual(kinds("def f(*, a=None): pass\n", "def f(*, a): pass\n"), [("default_removed", "f")])

    def test_parameter_removed_and_required_added(self):
        self.assertEqual(
            kinds("def f(a, b): pass\n", "def f(a, c): pass\n"),
            [("parameter_added_required", "f"), ("parameter_removed", "f")],
        )

    def test_optional_param_added_ok(self):
        self.assertTrue(diff_public_api("def f(a): pass\n", "def f(a, b=0): pass\n").ok)

    def test_kwonly_removed_with_kwargs_ok(self):
        self.assertTrue(diff_public_api("def f(*, a=1): pass\n", "def f(**kw): pass\n").ok)

    def test_method_changes(self):
        old = "class C:\n    def m(self, a=1): pass\n    def n(self): pass\n    def _p(self): pass\n"
        new = "class C:\n    def m(self, a): pass\n"
        self.assertEqual(kinds(old, new), [("default_removed", "C.m"), ("removed_method", "C.n")])

    def test_async_function(self):
        self.assertEqual(kinds("async def f(a=1): pass\n", "async def f(a): pass\n"), [("default_removed", "f")])

    def test_all_export_removed(self):
        old = "__all__ = ['f', 'g']\ndef f(): pass\ndef g(): pass\n"
        new = "__all__ = ['f']\ndef f(): pass\ndef g(): pass\n"
        self.assertEqual(kinds(old, new), [("all_export_removed", "g")])

    def test_all_undefined(self):
        new = "__all__ = ['f', 'ghost']\ndef f(): pass\n"
        self.assertEqual(kinds("def f(): pass\n", new), [("all_export_undefined", "ghost")])

    def test_all_dynamic(self):
        old = "__all__ = ['f']\ndef f(): pass\n"
        new = "__all__ = sorted(['f'])\ndef f(): pass\n"
        self.assertEqual(kinds(old, new), [("all_dynamic", "__all__")])

    def test_all_augassign(self):
        old = "__all__ = ['f']\n__all__ += ['g']\ndef f(): pass\ndef g(): pass\n"
        new = "__all__ = ['f']\ndef f(): pass\ndef g(): pass\n"
        self.assertEqual(kinds(old, new), [("all_export_removed", "g")])

    def test_all_dropped_entirely(self):
        old = "__all__ = ['f']\ndef f(): pass\n"
        self.assertEqual(kinds(old, "def f(): pass\n"), [("all_export_removed", "__all__")])

    def test_imported_name_reexport_defined(self):
        new = "from os import path\n__all__ = ['path']\n"
        self.assertTrue(diff_public_api(new, new).ok)

    def test_function_became_class(self):
        self.assertEqual(kinds("def f(): pass\n", "class f: pass\n"), [("removed_function", "f")])

    def test_syntax_error_raises(self):
        with self.assertRaises(SyntaxError):
            diff_public_api("def (:\n", "")

    def test_deterministic_and_to_dict(self):
        old = "def b(): pass\ndef a(): pass\n"
        r1 = diff_public_api(old, "")
        r2 = diff_public_api(old, "")
        self.assertEqual(r1, r2)
        self.assertEqual([f.symbol for f in r1.findings], ["a", "b"])
        self.assertFalse(r1.to_dict()["ok"])


if __name__ == "__main__":
    unittest.main()
