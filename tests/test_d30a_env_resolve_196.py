import unittest

from repo_ready.d30a_env_resolve_196 import (
    CYCLE,
    MAX_CHAIN,
    MAX_NESTING,
    MISSING,
    EnvResolveError,
    ResolveIssue,
    ResolveResult,
    merge_layers,
    resolve_env,
)


class MergeLayersTest(unittest.TestCase):
    def test_empty_inputs(self):
        self.assertEqual(merge_layers([]), {})
        self.assertEqual(merge_layers([{}, {}]), {})

    def test_later_layers_win_and_order_is_sorted(self):
        merged = merge_layers([{"B": "1", "A": "1"}, {"B": "2", "C": "3"}])
        self.assertEqual(merged, {"A": "1", "B": "2", "C": "3"})
        self.assertEqual(list(merged), ["A", "B", "C"])

    def test_accepts_tuple_of_layers(self):
        self.assertEqual(merge_layers(({"_X1": ""},)), {"_X1": ""})

    def test_rejects_non_sequence_layers(self):
        for layers in ({"A": "1"}, "A=1", b"A=1", None, 3, {"A", "B"}):
            with self.subTest(layers=layers), self.assertRaises(EnvResolveError):
                merge_layers(layers)

    def test_rejects_non_mapping_layer(self):
        for layer in (None, [("A", "1")], "A=1"):
            with self.subTest(layer=layer), self.assertRaisesRegex(EnvResolveError, "layer 1"):
                merge_layers([{}, layer])

    def test_rejects_invalid_names(self):
        for name in ("", "1A", "A-B", "A B", "A\n", " A", "A.B", "É", 1, None):
            with self.subTest(name=name), self.assertRaisesRegex(EnvResolveError, "invalid variable name"):
                merge_layers([{name: "x"}])

    def test_rejects_invalid_values(self):
        for value in (None, 1, b"x", ["x"]):
            with self.subTest(value=value), self.assertRaisesRegex(EnvResolveError, "must be a string"):
                merge_layers([{"A": value}])
        with self.assertRaisesRegex(EnvResolveError, "NUL"):
            merge_layers([{"A": "a\x00b"}])


class ResolveHappyPathTest(unittest.TestCase):
    def test_empty_layers(self):
        result = resolve_env([])
        self.assertEqual(result, ResolveResult())
        self.assertTrue(result.ok)
        self.assertEqual(result.require(), {})

    def test_plain_and_empty_values(self):
        result = resolve_env([{"A": "plain", "B": ""}])
        self.assertEqual(dict(result.values), {"A": "plain", "B": ""})

    def test_references_across_layers(self):
        base = {"HOST": "localhost", "URL": "http://${HOST}:${PORT}/"}
        override = {"PORT": "8080", "HOST": "example.test"}
        result = resolve_env([base, override])
        self.assertEqual(result.values["URL"], "http://example.test:8080/")
        self.assertEqual(list(result.values), ["HOST", "PORT", "URL"])

    def test_chained_references(self):
        result = resolve_env([{"A": "${B}-a", "B": "${C}-b", "C": "c"}])
        self.assertEqual(result.require(), {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_for_undefined_and_empty(self):
        result = resolve_env([{"EMPTY": "", "A": "${UNSET:-one}", "B": "${EMPTY:-two}", "C": "${UNSET:-}"}])
        self.assertEqual(result.values["A"], "one")
        self.assertEqual(result.values["B"], "two")
        self.assertEqual(result.values["C"], "")
        self.assertTrue(result.ok)

    def test_default_ignored_when_value_set(self):
        result = resolve_env([{"SET": "x", "A": "${SET:-unused}"}])
        self.assertEqual(result.values["A"], "x")

    def test_nested_default_references(self):
        result = resolve_env([{"Z": "z", "A": "${X:-${Y:-${Z}}}", "B": "${X:-a}}"}])
        self.assertEqual(result.values["A"], "z")
        self.assertEqual(result.values["B"], "a}")

    def test_default_is_lazy(self):
        result = resolve_env([{"SET": "x", "A": "${SET:-${MISSING_NAME}}", "B": "${SET:-${B}}"}])
        self.assertTrue(result.ok)
        self.assertEqual(result.values["A"], "x")
        self.assertEqual(result.values["B"], "x")

    def test_dollar_escape_and_literal_braces(self):
        result = resolve_env([{"A": "$$HOME costs $$5 {x} }", "B": "$${A}"}])
        self.assertEqual(result.values["A"], "$HOME costs $5 {x} }")
        self.assertEqual(result.values["B"], "${A}")

    def test_default_text_keeps_colons_and_dashes(self):
        result = resolve_env([{"A": "${X:-a:-b-c}"}])
        self.assertEqual(result.values["A"], "a:-b-c")

    def test_deterministic_regardless_of_insertion_order(self):
        forward = {"A": "${B}", "B": "${C}", "C": "${A}", "D": "${E}", "F": "f"}
        backward = dict(reversed(list(forward.items())))
        self.assertEqual(resolve_env([forward]), resolve_env([backward]))


class ResolveDiagnosticsTest(unittest.TestCase):
    def test_missing_reference(self):
        result = resolve_env([{"A": "${B}", "B": "${C}", "D": "ok"}])
        self.assertFalse(result.ok)
        self.assertEqual(dict(result.values), {"D": "ok"})
        self.assertEqual(
            result.issues,
            (
                ResolveIssue("A", MISSING, ("A", "B", "C")),
                ResolveIssue("B", MISSING, ("B", "C")),
            ),
        )
        self.assertEqual(result.issues[0].message, "A: missing variable 'C' (A -> B -> C)")

    def test_missing_inside_used_default(self):
        result = resolve_env([{"A": "${X:-${Y}}"}])
        self.assertEqual(result.issues, (ResolveIssue("A", MISSING, ("A", "Y")),))

    def test_self_cycle(self):
        result = resolve_env([{"A": "x${A}"}])
        self.assertEqual(result.issues, (ResolveIssue("A", CYCLE, ("A", "A")),))
        self.assertEqual(result.issues[0].message, "A: reference cycle (A -> A)")

    def test_cycle_rotated_per_member_and_dependents(self):
        result = resolve_env([{"A": "${B}", "B": "${C}", "C": "${A}", "X": "${B}", "OK": "1"}])
        self.assertEqual(dict(result.values), {"OK": "1"})
        self.assertEqual(
            result.issues,
            (
                ResolveIssue("A", CYCLE, ("A", "B", "C", "A")),
                ResolveIssue("B", CYCLE, ("B", "C", "A", "B")),
                ResolveIssue("C", CYCLE, ("C", "A", "B", "C")),
                ResolveIssue("X", CYCLE, ("X", "B", "C", "A", "B")),
            ),
        )

    def test_empty_cycle_member_does_not_trigger_default(self):
        result = resolve_env([{"A": "${B:-d}", "B": "${A}"}])
        self.assertEqual([issue.kind for issue in result.issues], [CYCLE, CYCLE])

    def test_require_raises_with_all_issues(self):
        result = resolve_env([{"A": "${A}", "B": "${NOPE}"}])
        with self.assertRaises(EnvResolveError) as caught:
            result.require()
        self.assertEqual(
            str(caught.exception),
            "A: reference cycle (A -> A); B: missing variable 'NOPE' (B -> NOPE)",
        )


class ResolveMalformedTemplateTest(unittest.TestCase):
    def test_malformed_templates_raise_with_key(self):
        cases = {
            "$": "bare",
            "a$b": "bare",
            "trailing $": "bare",
            "${}": "invalid variable name",
            "${1A}": "invalid variable name",
            "${ A}": "invalid variable name",
            "${A": "unterminated",
            "${A:-x": "unterminated",
            "${A:-${B}": "unterminated",
            "${A-x}": "expected",
            "${A:x}": "expected",
            "${A:=x}": "expected",
            "${A }": "expected",
            "${A\n}": "expected",
            "${A:-$x}": "bare",
        }
        for template, reason in cases.items():
            with self.subTest(template=template), self.assertRaisesRegex(EnvResolveError, f"^K: .*{reason}"):
                resolve_env([{"K": template}])

    def test_malformed_template_in_unused_key_still_raises(self):
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A": "fine", "B": "${"}, {"A": "${A:-x}"}])

    def test_overridden_malformed_template_is_ignored(self):
        result = resolve_env([{"A": "${"}, {"A": "ok"}])
        self.assertEqual(result.require(), {"A": "ok"})

    def test_nesting_limit_boundary(self):
        def nested(depth):
            return "${X:-" * depth + "v" + "}" * depth

        result = resolve_env([{"A": nested(MAX_NESTING)}])
        self.assertEqual(result.values["A"], "v")
        with self.assertRaisesRegex(EnvResolveError, "nested deeper"):
            resolve_env([{"A": nested(MAX_NESTING + 1)}])

    def test_chain_limit_boundary(self):
        def chain(length):
            layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(length - 1)}
            layer[f"V{length - 1}"] = "end"
            return layer

        result = resolve_env([chain(MAX_CHAIN)])
        self.assertEqual(result.values["V0"], "end")
        with self.assertRaisesRegex(EnvResolveError, "reference chain longer"):
            resolve_env([chain(MAX_CHAIN + 1)])


if __name__ == "__main__":
    unittest.main()
