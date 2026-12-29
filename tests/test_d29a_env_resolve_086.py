from collections import OrderedDict

import pytest

from repo_ready.d29a_env_resolve_086 import (
    DEFAULT_MAX_DEPTH,
    EnvCycleError,
    EnvMissingKeyError,
    EnvResolveError,
    EnvSyntaxError,
    find_references,
    resolve_env_template,
    resolve_layered,
)


# ---------------------------------------------------------------- happy paths


def test_plain_text_is_returned_unchanged():
    assert resolve_env_template("hello world", {}) == "hello world"


def test_simple_reference_is_expanded():
    assert resolve_env_template("host=${HOST}", {"HOST": "db"}) == "host=db"


def test_default_used_when_key_missing():
    assert resolve_env_template("${PORT:-5432}", {}) == "5432"


def test_default_used_when_value_empty():
    assert resolve_env_template("${PORT:-5432}", {"PORT": ""}) == "5432"


def test_set_value_wins_over_default():
    assert resolve_env_template("${PORT:-5432}", {"PORT": "6000"}) == "6000"


def test_multiple_references_in_one_template():
    env = {"A": "1", "B": "2"}
    assert resolve_env_template("${A}-${B}-${C:-3}", env) == "1-2-3"


def test_adjacent_references_and_literal_dollar():
    assert resolve_env_template("$$${A}$x${B:-y}", {"A": "a"}) == "$$a$xy"


def test_default_may_contain_reference():
    assert resolve_env_template("${A:-${B:-fallback}}", {}) == "fallback"
    assert resolve_env_template("${A:-${B:-fallback}}", {"B": "b"}) == "b"


def test_default_may_contain_literal_text_and_braces_free_text():
    assert resolve_env_template("${A:-http://x:8080/p}", {}) == "http://x:8080/p"


def test_layered_value_is_expanded_with_same_env():
    env = {"BASE": "example.org", "URL": "https://${BASE}/api"}
    assert resolve_env_template("${URL}", env) == "https://example.org/api"


def test_layered_value_default_inside_value():
    env = {"URL": "https://${HOST:-localhost}"}
    assert resolve_env_template("${URL}", env) == "https://localhost"


def test_empty_value_without_default_is_kept():
    assert resolve_env_template("[${A}]", {"A": ""}) == "[]"


def test_bare_closing_brace_is_literal_outside_reference():
    assert resolve_env_template("a}b", {}) == "a}b"


def test_resolve_layered_earlier_layer_wins():
    layers = ({"A": "first"}, {"A": "second", "B": "b"})
    assert resolve_layered("${A}${B}", layers) == "firstb"


def test_resolve_layered_empty_value_in_earlier_layer_still_wins_for_plain_ref():
    layers = ({"A": ""}, {"A": "second"})
    assert resolve_layered("[${A}]", layers) == "[]"


def test_resolve_layered_empty_value_in_earlier_layer_uses_default():
    layers = ({"A": ""}, {"A": "second"})
    assert resolve_layered("[${A:-d}]", layers) == "[d]"


def test_resolve_layered_accepts_tuple_of_mappings_and_ordered_dict():
    layers = (OrderedDict([("A", "x")]),)
    assert resolve_layered("${A}", layers) == "x"


def test_max_depth_allows_exact_budget():
    env = {"A": "${B}", "B": "ok"}
    assert resolve_env_template("${A}", env, max_depth=2) == "ok"


def test_default_max_depth_constant():
    assert DEFAULT_MAX_DEPTH == 32


def test_find_references_sorted_unique_including_defaults():
    refs = find_references("${Z} ${A:-${M}} ${A} ${B:-x}")
    assert refs == ("A", "B", "M", "Z")


def test_find_references_empty_and_plain_text():
    assert find_references("") == ()
    assert find_references("no refs here $ {x}") == ()


def test_find_references_does_not_inspect_environment_values():
    # Only the template is parsed; nothing is looked up.
    assert find_references("${A}") == ("A",)


def test_results_are_deterministic_across_calls():
    env = {"A": "1", "B": "${A}"}
    results = {resolve_env_template("${B}${C:-z}", env) for _ in range(5)}
    assert results == {"1z"}


def test_error_classes_are_value_errors():
    assert issubclass(EnvResolveError, ValueError)
    assert issubclass(EnvSyntaxError, EnvResolveError)
    assert issubclass(EnvCycleError, EnvResolveError)
    assert issubclass(EnvMissingKeyError, EnvResolveError)


# ------------------------------------------------------------- empty / boundary


def test_empty_template_gives_empty_string():
    assert resolve_env_template("", {}) == ""


def test_empty_env_with_no_references():
    assert resolve_env_template("text", {}) == "text"


def test_empty_layers_tuple_resolves_defaults_only():
    assert resolve_layered("${A:-d}", ()) == "d"


def test_empty_layers_tuple_with_plain_reference_is_missing():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_layered("${A}", ())
    assert info.value.keys == ("A",)


def test_empty_default_is_allowed():
    assert resolve_env_template("[${A:-}]", {}) == "[]"


def test_single_character_name_is_valid():
    assert resolve_env_template("${_}", {"_": "u"}) == "u"


def test_max_depth_one_allows_flat_value():
    assert resolve_env_template("${A}", {"A": "plain"}, max_depth=1) == "plain"


def test_max_depth_one_rejects_nested_value():
    with pytest.raises(EnvResolveError, match="max_depth"):
        resolve_env_template("${A}", {"A": "${B}", "B": "x"}, max_depth=1)


def test_long_chain_respects_max_depth():
    env = {f"K{i}": f"${{K{i + 1}}}" for i in range(50)}
    env["K50"] = "end"
    with pytest.raises(EnvResolveError, match="max_depth"):
        resolve_env_template("${K0}", env, max_depth=10)
    assert resolve_env_template("${K0}", env, max_depth=60) == "end"


# -------------------------------------------------------------------- cycles


def test_self_reference_cycle():
    with pytest.raises(EnvCycleError) as info:
        resolve_env_template("${A}", {"A": "${A}"})
    assert info.value.chain == ("A", "A")


def test_indirect_cycle_reports_chain():
    env = {"A": "${B}", "B": "${C}", "C": "${A}"}
    with pytest.raises(EnvCycleError) as info:
        resolve_env_template("${A}", env)
    assert info.value.chain == ("A", "B", "C", "A")
    assert "A -> B -> C -> A" in str(info.value)


def test_cycle_through_default_is_detected():
    with pytest.raises(EnvCycleError) as info:
        resolve_env_template("${A:-${A}}", {})
    assert info.value.chain == ("A", "A")


def test_cycle_through_default_chain():
    env = {"B": "${A:-x}", "A": ""}
    # A is empty so its default "x" is used; no cycle.
    assert resolve_env_template("${B}", env) == "x"
    with pytest.raises(EnvCycleError):
        resolve_env_template("${B}", {"B": "${A:-${B}}"})


def test_repeated_non_cyclic_reference_is_not_a_cycle():
    env = {"A": "a", "B": "${A}${A}"}
    assert resolve_env_template("${B}${A}", env) == "aaa"


def test_cycle_is_reported_before_missing_keys():
    with pytest.raises(EnvCycleError):
        resolve_env_template("${X}${A}", {"A": "${A}"})


# ------------------------------------------------------------- missing keys


def test_missing_key_raises_with_name():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_env_template("${DB_URL}", {})
    assert info.value.keys == ("DB_URL",)
    assert "DB_URL" in str(info.value)


def test_missing_keys_are_collected_sorted_and_unique():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_env_template("${Z} ${A} ${Z} ${M:-ok}", {})
    assert info.value.keys == ("A", "Z")


def test_missing_key_inside_default_is_reported():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_env_template("${A:-${B}}", {})
    assert info.value.keys == ("B",)


def test_missing_key_in_layered_value_is_reported():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_layered("${A}", ({"A": "${B}"},))
    assert info.value.keys == ("B",)


def test_missing_key_attribute_is_tuple():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_env_template("${A}", {})
    assert isinstance(info.value.keys, tuple)


# --------------------------------------------------------------- syntax errors


@pytest.mark.parametrize(
    "template",
    [
        "${",
        "${A",
        "${A:-",
        "${A:-x",
        "${A:-${B}",
        "${}",
        "${1A}",
        "${A-x}",
        "${A:=x}",
        "${A:+x}",
        "${ A}",
        "${A.B}",
    ],
)
def test_malformed_references_raise_syntax_error(template):
    with pytest.raises(EnvSyntaxError):
        resolve_env_template(template, {"A": "a"})


def test_syntax_error_reports_offset():
    with pytest.raises(EnvSyntaxError) as info:
        resolve_env_template("ok ${", {})
    assert info.value.position == 3


def test_malformed_layered_value_is_syntax_error():
    with pytest.raises(EnvSyntaxError):
        resolve_env_template("${A}", {"A": "${B"})


def test_excessive_default_nesting_is_syntax_error_not_recursion_error():
    template = "${A:-" * 200 + "x" + "}" * 200
    with pytest.raises(EnvSyntaxError):
        resolve_env_template(template, {}, max_depth=5)


# ---------------------------------------------------------- argument checks


def test_template_must_be_str():
    with pytest.raises(TypeError):
        resolve_env_template(b"${A}", {"A": "a"})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_env_template(None, {})  # type: ignore[arg-type]


def test_find_references_rejects_non_str():
    with pytest.raises(TypeError):
        find_references(["${A}"])  # type: ignore[arg-type]


def test_env_must_be_mapping():
    with pytest.raises(TypeError):
        resolve_env_template("x", None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_env_template("x", [("A", "a")])  # type: ignore[arg-type]


def test_env_key_must_be_str():
    with pytest.raises(ValueError):
        resolve_env_template("x", {1: "a"})  # type: ignore[dict-item]


def test_env_key_must_be_valid_name():
    with pytest.raises(ValueError):
        resolve_env_template("x", {"BAD-KEY": "a"})
    with pytest.raises(ValueError):
        resolve_env_template("x", {"": "a"})


def test_env_value_must_be_str():
    with pytest.raises(TypeError):
        resolve_env_template("x", {"A": 1})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        resolve_env_template("x", {"A": ["a"]})  # type: ignore[dict-item]


def test_unused_invalid_record_still_rejected():
    # Validation covers every record, not only those the template touches.
    with pytest.raises(TypeError):
        resolve_env_template("plain", {"OTHER": None})  # type: ignore[dict-item]


def test_layers_must_be_list_or_tuple():
    with pytest.raises(TypeError):
        resolve_layered("x", {"A": "a"})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_layered("x", "AB")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_layered("x", iter([{"A": "a"}]))  # type: ignore[arg-type]


def test_layer_must_be_mapping():
    with pytest.raises(TypeError):
        resolve_layered("x", ({"A": "a"}, ["A"]))  # type: ignore[list-item]


def test_layer_with_invalid_value_rejected_even_if_unused():
    with pytest.raises(TypeError):
        resolve_layered("plain", ({"A": "a"}, {"B": 2}))  # type: ignore[dict-item]


def test_layer_with_invalid_key_rejected():
    with pytest.raises(ValueError):
        resolve_layered("plain", ({"not valid": "a"},))


@pytest.mark.parametrize("bad", [0, -1])
def test_max_depth_must_be_at_least_one(bad):
    with pytest.raises(ValueError):
        resolve_env_template("x", {}, max_depth=bad)


@pytest.mark.parametrize("bad", [1.5, "3", None])
def test_max_depth_must_be_int(bad):
    with pytest.raises(TypeError):
        resolve_env_template("x", {}, max_depth=bad)  # type: ignore[arg-type]


def test_max_depth_rejects_bool():
    with pytest.raises(TypeError):
        resolve_env_template("x", {}, max_depth=True)  # type: ignore[arg-type]


def test_max_depth_huge_int_does_not_overflow():
    assert resolve_env_template("${A}", {"A": "ok"}, max_depth=10**30) == "ok"


def test_list_layer_value_is_rejected_not_hashed():
    with pytest.raises(TypeError):
        resolve_layered("${A}", ({"A": ["x"]},))  # type: ignore[dict-item]
