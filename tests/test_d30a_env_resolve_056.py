import unittest
from collections.abc import Mapping

from repo_ready.d30a_env_resolve_056 import (
    MAX_DEPTH,
    EnvCycleError,
    EnvReference,
    EnvResolveError,
    EnvSyntaxError,
    MissingKeyError,
    ResolvedEnv,
    parse_template,
    resolve_env,
)


class TestParseTemplate(unittest.TestCase):
    def test_plain_text_is_one_literal(self) -> None:
        self.assertEqual(parse_template("hello"), ("hello",))

    def test_empty_template_has_no_parts(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_bare_reference(self) -> None:
        self.assertEqual(parse_template("${HOST}"), (EnvReference("HOST"),))

    def test_reference_with_default(self) -> None:
        self.assertEqual(
            parse_template("${PORT:-8080}"),
            (EnvReference("PORT", default=("8080",)),),
        )

    def test_empty_default_is_distinct_from_no_default(self) -> None:
        self.assertEqual(parse_template("${A:-}"), (EnvReference("A", default=()),))
        self.assertIsNone(parse_template("${A}")[0].default)

    def test_literal_text_around_references(self) -> None:
        self.assertEqual(
            parse_template("http://${HOST:-localhost}:${PORT}/x"),
            (
                "http://",
                EnvReference("HOST", default=("localhost",)),
                ":",
                EnvReference("PORT"),
                "/x",
            ),
        )

    def test_lone_dollar_and_brace_are_literal(self) -> None:
        self.assertEqual(parse_template("$5 and $HOME and } done"), ("$5 and $HOME and } done",))

    def test_nested_reference_in_default(self) -> None:
        self.assertEqual(
            parse_template("${A:-x${B:-y}z}"),
            (
                EnvReference(
                    "A",
                    default=("x", EnvReference("B", default=("y",)), "z"),
                ),
            ),
        )

    def test_closing_brace_after_default_is_literal_outside(self) -> None:
        self.assertEqual(
            parse_template("${A:-x}}"),
            (EnvReference("A", default=("x",)), "}"),
        )

    def test_rejects_non_str(self) -> None:
        for bad in (None, b"${A}", 1, ["${A}"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_template(bad)  # type: ignore[arg-type]

    def test_rejects_invalid_name(self) -> None:
        for text in ("${1A}", "${}", "${A-B}", "${A.B}", "${ A}"):
            with self.subTest(text=text):
                with self.assertRaises(EnvSyntaxError):
                    parse_template(text)

    def test_rejects_unclosed_reference(self) -> None:
        for text in ("${A", "${A:-x", "${A:-${B}", "${"):
            with self.subTest(text=text):
                with self.assertRaises(EnvSyntaxError):
                    parse_template(text)

    def test_rejects_unknown_operator(self) -> None:
        with self.assertRaises(EnvSyntaxError) as ctx:
            parse_template("${A:+x}")
        self.assertEqual(ctx.exception.index, 3)

    def test_syntax_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_template("${")


class TestResolveEnvHappyPath(unittest.TestCase):
    def test_empty_layer_gives_empty_result(self) -> None:
        self.assertEqual(resolve_env({}), ResolvedEnv(values=()))

    def test_none_base_equals_no_base(self) -> None:
        self.assertEqual(resolve_env({"A": "1"}, None), resolve_env({"A": "1"}))

    def test_literal_value_passes_through(self) -> None:
        self.assertEqual(resolve_env({"A": "plain"}).as_dict(), {"A": "plain"})

    def test_empty_string_value_is_allowed(self) -> None:
        self.assertEqual(resolve_env({"A": ""}).as_dict(), {"A": ""})

    def test_reference_to_base_value(self) -> None:
        result = resolve_env({"URL": "http://${HOST}"}, {"HOST": "example"})
        self.assertEqual(result.as_dict(), {"URL": "http://example"})

    def test_reference_to_layer_value(self) -> None:
        result = resolve_env({"A": "${B}-x", "B": "bee"})
        self.assertEqual(result.as_dict(), {"A": "bee-x", "B": "bee"})

    def test_layer_overrides_base(self) -> None:
        result = resolve_env({"A": "layer"}, {"A": "base"})
        self.assertEqual(result.as_dict(), {"A": "layer"})

    def test_base_only_keys_are_not_in_result(self) -> None:
        result = resolve_env({"A": "1"}, {"B": "2"})
        self.assertEqual(result.values, (("A", "1"),))

    def test_base_values_are_not_templated(self) -> None:
        result = resolve_env({"A": "${B}"}, {"B": "${C}"})
        self.assertEqual(result.as_dict(), {"A": "${C}"})

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(resolve_env({"A": "${B:-fallback}"}).as_dict(), {"A": "fallback"})

    def test_default_used_when_empty(self) -> None:
        result = resolve_env({"A": "${B:-fallback}"}, {"B": ""})
        self.assertEqual(result.as_dict(), {"A": "fallback"})

    def test_default_not_used_when_set(self) -> None:
        result = resolve_env({"A": "${B:-fallback}"}, {"B": "real"})
        self.assertEqual(result.as_dict(), {"A": "real"})

    def test_empty_default_resolves_to_empty(self) -> None:
        self.assertEqual(resolve_env({"A": "[${B:-}]"}).as_dict(), {"A": "[]"})

    def test_nested_default_is_resolved(self) -> None:
        result = resolve_env({"A": "${B:-${C:-deep}}"}, {"C": "c"})
        self.assertEqual(result.as_dict(), {"A": "c"})
        self.assertEqual(resolve_env({"A": "${B:-${C:-deep}}"}).as_dict(), {"A": "deep"})

    def test_default_can_reference_layer_key(self) -> None:
        result = resolve_env({"A": "${B:-${C}}", "C": "from-layer"})
        self.assertEqual(result.as_dict(), {"A": "from-layer", "C": "from-layer"})

    def test_repeated_reference_is_resolved_consistently(self) -> None:
        result = resolve_env({"A": "${B}${B}", "B": "x"})
        self.assertEqual(result.as_dict()["A"], "xx")

    def test_output_is_sorted_by_key(self) -> None:
        result = resolve_env({"Z": "1", "a": "2", "M": "3", "_b": "4"})
        self.assertEqual([k for k, _ in result.values], ["M", "Z", "_b", "a"])

    def test_output_is_deterministic_regardless_of_insertion_order(self) -> None:
        first = resolve_env({"B": "2", "A": "1"})
        second = resolve_env({"A": "1", "B": "2"})
        self.assertEqual(first, second)

    def test_as_dict_returns_new_dict(self) -> None:
        result = resolve_env({"A": "1"})
        result.as_dict()["A"] = "changed"
        self.assertEqual(result.as_dict(), {"A": "1"})

    def test_reference_chain_across_many_keys(self) -> None:
        layer = {f"K{i}": f"${{K{i + 1}:-tail}}" for i in range(10)}
        self.assertEqual(resolve_env(layer).as_dict()["K0"], "tail")

    def test_chain_at_depth_limit_resolves(self) -> None:
        # MAX_DEPTH keys each referencing the next, the last one a literal.
        layer = {f"K{i}": f"${{K{i + 1}}}" for i in range(MAX_DEPTH - 1)}
        layer[f"K{MAX_DEPTH - 1}"] = "end"
        self.assertEqual(resolve_env(layer).as_dict()["K0"], "end")


class TestResolveEnvErrors(unittest.TestCase):
    def test_missing_key_without_default(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env({"A": "${NOPE}"})
        self.assertEqual(ctx.exception.key, "NOPE")
        self.assertEqual(ctx.exception.path, ("A",))
        self.assertIn("'NOPE'", str(ctx.exception))
        self.assertIn("A", str(ctx.exception))

    def test_missing_key_path_is_outermost_first(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env({"A": "${B}", "B": "${C}", "C": "${NOPE}"})
        self.assertEqual(ctx.exception.path, ("A", "B", "C"))
        self.assertIn("A -> B -> C -> NOPE", str(ctx.exception))

    def test_missing_key_message_at_top_level_is_marked(self) -> None:
        err = MissingKeyError("X", ())
        self.assertIn("(top level) -> X", str(err))

    def test_unused_broken_record_is_still_reported(self) -> None:
        with self.assertRaises(MissingKeyError):
            resolve_env({"A": "fine", "B": "${NOPE}"})

    def test_missing_key_error_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({"A": "${NOPE}"})

    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${A}"})
        self.assertEqual(ctx.exception.path, ("A", "A"))

    def test_two_key_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.path, ("A", "B", "A"))
        self.assertIn("A -> B -> A", str(ctx.exception))

    def test_cycle_path_excludes_prefix(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"TOP": "${X}", "X": "${Y}", "Y": "${X}"})
        self.assertEqual(ctx.exception.path, ("X", "Y", "X"))

    def test_cycle_through_default_branch(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env({"A": "${B:-${A}}", "B": ""})

    def test_cycle_error_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({"A": "${A:-x}"})

    def test_chain_over_depth_limit_raises(self) -> None:
        layer = {f"K{i}": f"${{K{i + 1}}}" for i in range(MAX_DEPTH + 5)}
        layer[f"K{MAX_DEPTH + 5}"] = "end"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env(layer)
        self.assertNotIsInstance(ctx.exception, EnvCycleError)
        self.assertIn("deeper than", str(ctx.exception))

    def test_malformed_template_in_layer(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_env({"A": "${B"})

    def test_malformed_template_in_unused_record(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_env({"A": "ok", "B": "${1X}"})


class TestResolveEnvValidation(unittest.TestCase):
    def test_templates_must_be_mapping(self) -> None:
        for bad in (None, [("A", "1")], "A=1", 3):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_env(bad)  # type: ignore[arg-type]

    def test_base_must_be_mapping_or_none(self) -> None:
        for bad in ([], "", 0, False, ("A", "1")):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_env({}, bad)  # type: ignore[arg-type]

    def test_empty_base_mapping_is_not_treated_as_none(self) -> None:
        # Only None means "not given"; {} is a valid empty base.
        self.assertEqual(resolve_env({"A": "1"}, {}).as_dict(), {"A": "1"})

    def test_template_key_must_be_str(self) -> None:
        for bad in (1, None, b"A", ("A",)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_env({bad: "1"})  # type: ignore[dict-item]

    def test_template_key_must_be_valid_name(self) -> None:
        for bad in ("", "1A", "A-B", "A B", "A.B"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    resolve_env({bad: "1"})

    def test_template_value_must_be_str(self) -> None:
        for bad in (None, 1, 1.5, True, ["x"], b"x", {"a": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_env({"A": bad})  # type: ignore[dict-item]

    def test_base_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({}, {1: "x"})  # type: ignore[dict-item]

    def test_base_key_must_be_valid_name(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env({}, {"BAD-KEY": "x"})

    def test_base_value_must_be_str(self) -> None:
        for bad in (None, 0, False, ["x"], 2**100):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_env({}, {"A": bad})  # type: ignore[dict-item]

    def test_base_value_checked_even_when_unused(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"}, {"UNUSED": None})  # type: ignore[dict-item]

    def test_unhashable_key_is_type_error_not_hash_error(self) -> None:
        # Keys are type-checked before any set/hash operation on them.
        class ListKeyed(Mapping):
            def __init__(self, data: list) -> None:
                self._data = data

            def __getitem__(self, key: object) -> str:
                raise KeyError(key)

            def __iter__(self):
                return iter(self._data)

            def __len__(self) -> int:
                return len(self._data)

            def items(self):
                return [(k, "1") for k in self._data]

        with self.assertRaises(TypeError):
            resolve_env(ListKeyed([["x"]]))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"}, ListKeyed([["x"]]))  # type: ignore[arg-type]

    def test_name_with_newline_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env({"A\n": "1"})

    def test_all_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(EnvResolveError, ValueError))
        self.assertTrue(issubclass(EnvSyntaxError, EnvResolveError))
        self.assertTrue(issubclass(EnvCycleError, EnvResolveError))
        self.assertTrue(issubclass(MissingKeyError, EnvResolveError))


class TestResolvedEnvModel(unittest.TestCase):
    def test_is_frozen(self) -> None:
        result = resolve_env({"A": "1"})
        with self.assertRaises(AttributeError):
            result.values = ()  # type: ignore[misc]

    def test_equality_by_value(self) -> None:
        self.assertEqual(resolve_env({"A": "1"}), ResolvedEnv(values=(("A", "1"),)))

    def test_reference_is_frozen_and_comparable(self) -> None:
        ref = EnvReference("A", default=("x",))
        self.assertEqual(ref, EnvReference("A", default=("x",)))
        self.assertNotEqual(ref, EnvReference("A"))
        with self.assertRaises(AttributeError):
            ref.name = "B"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
