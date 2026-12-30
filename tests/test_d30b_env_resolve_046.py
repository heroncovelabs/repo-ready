import dataclasses
import unittest
from collections import OrderedDict

from repo_ready.d30b_env_resolve_046 import (
    CycleError,
    EnvResolveError,
    MissingKeyError,
    MissingReference,
    Resolution,
    TemplateSyntaxError,
    merge_layers,
    resolve_env,
)


def values(*layers: dict) -> dict:
    return dict(resolve_env(list(layers)).values)


class TestMergeLayers(unittest.TestCase):
    def test_later_layers_override_and_keys_are_sorted(self) -> None:
        merged = merge_layers([{"B": "1", "A": "1"}, {"C": "2", "B": "2"}])
        self.assertEqual(merged, {"A": "1", "B": "2", "C": "2"})
        self.assertEqual(list(merged), ["A", "B", "C"])

    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_layers([]), {})
        self.assertEqual(merge_layers([{}, {}]), {})
        self.assertEqual(merge_layers(()), {})

    def test_accepts_any_mapping(self) -> None:
        self.assertEqual(merge_layers([OrderedDict(X="1")]), {"X": "1"})

    def test_boundary_names(self) -> None:
        merged = merge_layers([{"_": "", "a": "", "Z9_": "", "_" * 200: ""}])
        self.assertEqual(sorted(merged), sorted(["_", "a", "Z9_", "_" * 200]))

    def test_rejects_non_sequence_layers(self) -> None:
        for bad in ({"A": "1"}, "A=1", b"A=1", None, 3, {"A", "B"}):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError) as ctx:
                merge_layers(bad)  # type: ignore[arg-type]
            self.assertEqual(str(ctx.exception), "layers must be a sequence of mappings")

    def test_rejects_non_mapping_layer(self) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            merge_layers([{"A": "1"}, [("B", "2")]])  # type: ignore[list-item]
        self.assertEqual(str(ctx.exception), "layer 1 must be a mapping")

    def test_rejects_invalid_names(self) -> None:
        for bad in ("", "1A", "A-B", "A B", "A\n", " A", "A=", "É", "A.B", 1, None):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError) as ctx:
                merge_layers([{bad: "x"}])  # type: ignore[dict-item]
            self.assertIn("layer 0 has an invalid variable name", str(ctx.exception))

    def test_rejects_non_string_values(self) -> None:
        for bad in (None, 1, True, b"x", ["x"]):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError) as ctx:
                merge_layers([{}, {"A": bad}])  # type: ignore[dict-item]
            self.assertEqual(str(ctx.exception), "layer 1: value of A must be a string")

    def test_rejects_nul_without_echoing_value(self) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            merge_layers([{"A": "hunter2\x00"}])
        self.assertEqual(str(ctx.exception), "layer 0: value of A contains a NUL character")


class TestResolveHappyPath(unittest.TestCase):
    def test_plain_values_pass_through(self) -> None:
        self.assertEqual(values({"A": "1", "B": "hello world"}), {"A": "1", "B": "hello world"})

    def test_reference_and_chain(self) -> None:
        result = values({"HOST": "db", "PORT": "5432", "URL": "${ADDR}/app", "ADDR": "${HOST}:${PORT}"})
        self.assertEqual(result["ADDR"], "db:5432")
        self.assertEqual(result["URL"], "db:5432/app")

    def test_references_across_layers(self) -> None:
        result = values({"URL": "http://${HOST}", "HOST": "base"}, {"HOST": "override"})
        self.assertEqual(result, {"HOST": "override", "URL": "http://override"})

    def test_later_layer_replaces_template(self) -> None:
        self.assertEqual(values({"A": "${MISSING}"}, {"A": "fixed"}), {"A": "fixed"})

    def test_default_used_when_undefined(self) -> None:
        self.assertEqual(values({"A": "${X:-fallback}"}), {"A": "fallback"})

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(values({"X": "", "A": "${X:-fallback}"})["A"], "fallback")

    def test_default_ignored_when_defined(self) -> None:
        self.assertEqual(values({"X": "set", "A": "${X:-fallback}"})["A"], "set")

    def test_empty_default(self) -> None:
        self.assertEqual(values({"A": "<${X:-}>"}), {"A": "<>"})

    def test_empty_value_without_default(self) -> None:
        self.assertEqual(values({"X": "", "A": "<${X}>"})["A"], "<>")

    def test_nested_defaults(self) -> None:
        result = values({"B": "bee", "A": "${X:-${Y:-${B}}}", "C": "${X:-${Y:-z}}"})
        self.assertEqual((result["A"], result["C"]), ("bee", "z"))

    def test_default_with_literal_text_and_closing_brace(self) -> None:
        result = values({"A": "${X:-a:-b ${B}!}}", "B": "b"})
        self.assertEqual(result["A"], "a:-b b!}")

    def test_dollar_escape(self) -> None:
        result = values({"A": "$$HOME costs $$5", "B": "$${A}", "C": "${X:-$$}"})
        self.assertEqual(result, {"A": "$HOME costs $5", "B": "${A}", "C": "$"})

    def test_escaped_output_is_not_re_expanded(self) -> None:
        self.assertEqual(values({"A": "$${B}", "B": "x", "C": "${A}"})["C"], "${B}")

    def test_unbalanced_braces_outside_references_are_literal(self) -> None:
        self.assertEqual(values({"A": "{}} {"}), {"A": "{}} {"})

    def test_empty_layers(self) -> None:
        self.assertEqual(resolve_env([]), Resolution({}, (), ()))
        self.assertTrue(resolve_env([{}]).ok)

    def test_values_sorted_and_read_only(self) -> None:
        resolution = resolve_env([{"b": "1", "a": "${b}", "C": "x"}])
        self.assertEqual(list(resolution.values), ["C", "a", "b"])
        with self.assertRaises(TypeError):
            resolution.values["a"] = "2"  # type: ignore[index]

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            resolve_env([]).missing = ()  # type: ignore[misc]

    def test_deterministic_across_insertion_order(self) -> None:
        layer = {"A": "${B}${Q}", "B": "${C}", "C": "c", "D": "${P}", "E": "${Q:-e}"}
        first = resolve_env([layer])
        second = resolve_env([dict(reversed(list(layer.items())))])
        self.assertEqual(first, second)
        self.assertEqual(list(first.values), list(second.values))

    def test_long_chain(self) -> None:
        layer = {f"V{i:03d}": f"${{V{i + 1:03d}}}" for i in range(200)}
        layer["V200"] = "end"
        self.assertEqual(resolve_env([layer]).values["V000"], "end")


class TestMissingReferences(unittest.TestCase):
    def test_missing_reported_and_excluded(self) -> None:
        resolution = resolve_env([{"A": "${NOPE}", "B": "ok"}])
        self.assertFalse(resolution.ok)
        self.assertEqual(dict(resolution.values), {"B": "ok"})
        self.assertEqual(resolution.missing, (MissingReference("A", "NOPE"),))
        self.assertEqual(resolution.unresolved, ("A",))

    def test_missing_propagates_to_dependents(self) -> None:
        resolution = resolve_env([{"A": "${B}", "B": "${C}", "C": "${GONE}", "D": "${A:-x}"}])
        self.assertEqual(resolution.missing, (MissingReference("C", "GONE"),))
        self.assertEqual(resolution.unresolved, ("A", "B", "C", "D"))
        self.assertEqual(dict(resolution.values), {})

    def test_all_missing_collected_and_sorted(self) -> None:
        resolution = resolve_env([{"Z": "${M2}${M1}", "A": "${M3}", "Q": "${X:-${M4}}${M1}"}])
        self.assertEqual(
            resolution.missing,
            (
                MissingReference("A", "M3"),
                MissingReference("Q", "M1"),
                MissingReference("Q", "M4"),
                MissingReference("Z", "M1"),
                MissingReference("Z", "M2"),
            ),
        )

    def test_repeated_missing_reference_reported_once(self) -> None:
        resolution = resolve_env([{"A": "${M}${M}"}])
        self.assertEqual(resolution.missing, (MissingReference("A", "M"),))

    def test_names_are_case_sensitive(self) -> None:
        resolution = resolve_env([{"home": "x", "A": "${HOME}"}])
        self.assertEqual(resolution.missing, (MissingReference("A", "HOME"),))

    def test_strict_raises_with_all_missing(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env([{"B": "${Y}", "A": "${X}"}], strict=True)
        self.assertEqual(str(ctx.exception), "missing references: A -> X, B -> Y")
        self.assertEqual(
            ctx.exception.missing, (MissingReference("A", "X"), MissingReference("B", "Y"))
        )
        self.assertIsInstance(ctx.exception, ValueError)

    def test_strict_passes_when_complete(self) -> None:
        self.assertEqual(dict(resolve_env([{"A": "${B:-1}"}], strict=True).values), {"A": "1"})

    def test_strict_must_be_bool(self) -> None:
        for bad in ("yes", 1, None):
            with self.subTest(strict=bad), self.assertRaises(EnvResolveError):
                resolve_env([{"A": "x"}], strict=bad)


class TestDepthLimits(unittest.TestCase):
    def test_deep_reference_chain_raises_clean_error(self) -> None:
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(5000)}
        layer["V5000"] = "x"
        with self.assertRaisesRegex(EnvResolveError, "too deeply"):
            resolve_env([layer])

    def test_deeply_nested_defaults_raise_clean_error(self) -> None:
        template = "${A:-" * 5000 + "x" + "}" * 5000
        with self.assertRaisesRegex(EnvResolveError, "too deeply"):
            resolve_env([{"B": template}])


class TestCycles(unittest.TestCase):
    def assert_cycle(self, layer: dict, expected: tuple) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env([layer])
        self.assertEqual(ctx.exception.cycle, expected)
        self.assertEqual(str(ctx.exception), "reference cycle: " + " -> ".join(expected))
        self.assertIsInstance(ctx.exception, EnvResolveError)

    def test_self_reference(self) -> None:
        self.assert_cycle({"A": "x${A}"}, ("A", "A"))

    def test_two_node_cycle(self) -> None:
        self.assert_cycle({"B": "${A}", "A": "${B}"}, ("A", "B", "A"))

    def test_cycle_reported_from_entry_point(self) -> None:
        self.assert_cycle({"A": "${B}", "B": "${C}", "C": "${D}", "D": "${B}"}, ("B", "C", "D", "B"))

    def test_cycle_through_default(self) -> None:
        self.assert_cycle({"A": "${X:-${B}}", "B": "${A}"}, ("A", "B", "A"))

    def test_cycle_through_empty_value_default(self) -> None:
        self.assert_cycle({"E": "", "A": "${E:-${A}}"}, ("A", "A"))

    def test_unused_default_does_not_cycle(self) -> None:
        self.assertEqual(values({"X": "set", "A": "${X:-${A}}"})["A"], "set")

    def test_diamond_is_not_a_cycle(self) -> None:
        result = values({"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"})
        self.assertEqual(result["A"], "dd")


class TestTemplateSyntax(unittest.TestCase):
    def assert_syntax(self, template: str, offset: int, reason: str) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_env([{"OK": "fine", "BAD": template}])
        self.assertEqual((ctx.exception.key, ctx.exception.offset), ("BAD", offset))
        self.assertEqual(ctx.exception.reason, reason)
        self.assertEqual(str(ctx.exception), f"BAD: {reason} at offset {offset}")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_bare_dollar(self) -> None:
        bare = "'$' must be followed by '{' or '$'"
        self.assert_syntax("$HOME", 0, bare)
        self.assert_syntax("cost: 5$", 7, bare)
        self.assert_syntax("$$$", 2, bare)
        self.assert_syntax("${X:-$Y}", 5, bare)

    def test_unterminated(self) -> None:
        reason = "unterminated '${'"
        self.assert_syntax("${A", 3, reason)
        self.assert_syntax("${A:-x", 6, reason)
        self.assert_syntax("${A:-${B}", 9, reason)
        self.assert_syntax("${A:-", 5, reason)

    def test_bad_names(self) -> None:
        reason = "expected a variable name"
        self.assert_syntax("${}", 2, reason)
        self.assert_syntax("${", 2, reason)
        self.assert_syntax("${1A}", 2, reason)
        self.assert_syntax("${ A}", 2, reason)
        self.assert_syntax("${X:-${}}", 7, reason)

    def test_bad_operator(self) -> None:
        reason = "expected '}' or ':-'"
        self.assert_syntax("${A-x}", 3, reason)
        self.assert_syntax("${A:x}", 3, reason)
        self.assert_syntax("${A:=x}", 3, reason)
        self.assert_syntax("${A }", 3, reason)
        self.assert_syntax("${A\n}", 3, reason)

    def test_syntax_error_does_not_echo_value(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_env([{"TOKEN": "hunter2$"}])
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_syntax_checked_even_when_unreferenced_and_overridden_layers_ignored(self) -> None:
        self.assertEqual(values({"A": "$bad"}, {"A": "good"}), {"A": "good"})
        with self.assertRaises(TemplateSyntaxError):
            resolve_env([{"A": "x", "UNUSED": "${"}])


if __name__ == "__main__":
    unittest.main()
