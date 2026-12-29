import dataclasses
from collections import OrderedDict

import pytest

from repo_ready.d29a_env_resolve_166 import (
    DEFAULT_MAX_DEPTH,
    EnvCycleError,
    EnvMissingKeyError,
    EnvResolveError,
    EnvTemplateError,
    Literal,
    Reference,
    parse_template,
    resolve_env_template,
    resolve_env_templates,
)


# --- parse_template -------------------------------------------------------


def test_parse_plain_text_is_single_literal():
    assert parse_template("hello") == (Literal("hello"),)


def test_parse_empty_template_has_no_segments():
    assert parse_template("") == ()


def test_parse_reference_without_default():
    assert parse_template("${A}") == (Reference("A", None),)


def test_parse_reference_with_default():
    assert parse_template("${A:-x}") == (Reference("A", (Literal("x"),)),)


def test_parse_empty_default_is_empty_tuple_not_none():
    assert parse_template("${A:-}") == (Reference("A", ()),)


def test_parse_nested_default_reference():
    assert parse_template("${A:-${B}}") == (
        Reference("A", (Reference("B", None),)),
    )


def test_parse_lone_dollar_is_literal():
    assert parse_template("cost $5 and $") == (Literal("cost $5 and $"),)


def test_parse_stray_close_brace_outside_reference_is_literal():
    assert parse_template("a}b") == (Literal("a}b"),)


def test_parse_close_brace_inside_default_ends_default():
    assert parse_template("${A:-x}y") == (
        Reference("A", (Literal("x"),)),
        Literal("y"),
    )


def test_parse_dollar_inside_default_is_literal():
    assert parse_template("${A:-$5}") == (Reference("A", (Literal("$5"),)),)


def test_parse_segments_are_frozen():
    segment = parse_template("${A}")[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        segment.name = "B"  # type: ignore[misc]


def test_parse_is_deterministic():
    text = "a${X:-1}b${Y}c"
    assert parse_template(text) == parse_template(text)


# --- resolve_env_template: happy paths -----------------------------------


def test_resolve_plain_text_unchanged():
    assert resolve_env_template("plain", {}) == "plain"


def test_resolve_empty_template_is_empty_string():
    assert resolve_env_template("", {}) == ""


def test_resolve_defined_variable():
    assert resolve_env_template("x=${A}", {"A": "1"}) == "x=1"


def test_resolve_default_used_when_undefined():
    assert resolve_env_template("${A:-fallback}", {}) == "fallback"


def test_resolve_default_used_when_empty():
    assert resolve_env_template("${A:-fallback}", {"A": ""}) == "fallback"


def test_resolve_defined_value_beats_default():
    assert resolve_env_template("${A:-fallback}", {"A": "real"}) == "real"


def test_resolve_nested_default_chain():
    assert resolve_env_template("${A:-${B:-${C:-last}}}", {"C": "c"}) == "c"
    assert resolve_env_template("${A:-${B:-${C:-last}}}", {}) == "last"


def test_resolve_multiple_references_in_one_template():
    assert resolve_env_template("${H}:${P:-80}", {"H": "localhost"}) == "localhost:80"


def test_resolve_template_value_is_itself_resolved():
    env = {"BASE": "/srv", "DATA": "${BASE}/data"}
    assert resolve_env_template("${DATA}", env) == "/srv/data"


def test_resolve_value_containing_dollar_is_not_reinterpreted():
    # Values are resolved as templates only if they are the mapping's template;
    # a literal "$" in a resolved value stays literal.
    assert resolve_env_template("${A}", {"A": "$5"}) == "$5"


def test_layers_fill_in_names_missing_from_env():
    result = resolve_env_template("${A}-${B}", {"A": "1"}, layers=[{"B": "2"}])
    assert result == "1-2"


def test_env_takes_precedence_over_layers():
    result = resolve_env_template("${A}", {"A": "env"}, layers=[{"A": "layer"}])
    assert result == "env"


def test_earlier_layer_takes_precedence_over_later_layer():
    result = resolve_env_template(
        "${A}", {}, layers=[{"A": "first"}, {"A": "second"}]
    )
    assert result == "first"


def test_layer_template_resolves_against_env():
    result = resolve_env_template("${A}", {"X": "x"}, layers=[{"A": "[${X}]"}])
    assert result == "[x]"


def test_layers_accept_tuple_and_empty_sequence():
    assert resolve_env_template("x", {}, layers=()) == "x"
    assert resolve_env_template("${A}", {}, layers=({"A": "a"},)) == "a"


def test_layers_accept_ordered_mapping():
    layer = OrderedDict([("A", "a")])
    assert resolve_env_template("${A}", {}, layers=[layer]) == "a"


def test_max_depth_boundary_allows_exact_depth():
    # A -> B -> C is a chain of three names: depth 3.
    env = {"A": "${B}", "B": "${C}", "C": "c"}
    assert resolve_env_template("${A}", env, max_depth=3) == "c"


def test_max_depth_boundary_rejects_one_past():
    env = {"A": "${B}", "B": "${C}", "C": "c"}
    with pytest.raises(EnvResolveError, match="deeper than 2"):
        resolve_env_template("${A}", env, max_depth=2)


def test_default_max_depth_is_documented_value():
    assert DEFAULT_MAX_DEPTH == 64


# --- resolve_env_template: errors ----------------------------------------


def test_missing_key_without_default_raises():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_env_template("${NOPE}", {})
    assert info.value.key == "NOPE"
    assert info.value.chain == ()
    assert "NOPE" in str(info.value)


def test_missing_key_reports_reference_chain():
    env = {"A": "${B}-x"}
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_env_template("${A}", env)
    assert info.value.key == "B"
    assert info.value.chain == ("A",)
    assert "A" in str(info.value)


def test_missing_key_inside_default_still_raises():
    with pytest.raises(EnvMissingKeyError):
        resolve_env_template("${A:-${B}}", {})


def test_self_reference_is_cycle():
    with pytest.raises(EnvCycleError) as info:
        resolve_env_template("${A}", {"A": "${A}"})
    assert info.value.cycle == ("A", "A")


def test_two_name_cycle_reports_path():
    env = {"A": "${B}", "B": "${A}"}
    with pytest.raises(EnvCycleError) as info:
        resolve_env_template("${A}", env)
    assert info.value.cycle == ("A", "B", "A")


def test_cycle_is_detected_even_with_default():
    with pytest.raises(EnvCycleError):
        resolve_env_template("${A:-z}", {"A": "${A:-z}"})


def test_cycle_through_layers_is_detected():
    with pytest.raises(EnvCycleError):
        resolve_env_template("${A}", {}, layers=[{"A": "${B}"}, {"B": "${A}"}])


def test_error_classes_are_value_errors():
    assert issubclass(EnvResolveError, ValueError)
    assert issubclass(EnvTemplateError, EnvResolveError)
    assert issubclass(EnvCycleError, EnvResolveError)
    assert issubclass(EnvMissingKeyError, EnvResolveError)


@pytest.mark.parametrize(
    "template",
    [
        "${",
        "${A",
        "${A:-x",
        "${1A}",
        "${A-x}",
        "${A:x}",
        "${}",
        "${A:-${B}",
        "${-A}",
    ],
)
def test_malformed_template_raises_template_error(template):
    with pytest.raises(EnvTemplateError):
        parse_template(template)


def test_malformed_template_raised_by_resolve():
    with pytest.raises(EnvTemplateError):
        resolve_env_template("${A", {})


def test_nesting_limit_rejects_deep_defaults():
    template = "".join("${A:-" for _ in range(40)) + "x" + "}" * 40
    with pytest.raises(EnvTemplateError, match="nested deeper"):
        parse_template(template)


def test_nesting_at_limit_is_accepted():
    template = "".join("${A:-" for _ in range(32)) + "x" + "}" * 32
    assert parse_template(template)


# --- validation of arguments and records ---------------------------------


def test_template_must_be_str_not_bytes():
    with pytest.raises(TypeError):
        resolve_env_template(b"${A}", {})  # type: ignore[arg-type]


def test_template_must_be_str_not_none():
    with pytest.raises(TypeError):
        resolve_env_template(None, {})  # type: ignore[arg-type]


def test_parse_template_rejects_non_str():
    with pytest.raises(TypeError):
        parse_template(["${A}"])  # type: ignore[arg-type]


def test_env_must_be_mapping():
    with pytest.raises(TypeError, match="env"):
        resolve_env_template("x", [("A", "1")])  # type: ignore[arg-type]


def test_env_none_is_rejected_not_treated_as_empty():
    with pytest.raises(TypeError):
        resolve_env_template("x", None)  # type: ignore[arg-type]


def test_env_empty_list_is_rejected_not_treated_as_empty():
    with pytest.raises(TypeError):
        resolve_env_template("x", [])  # type: ignore[arg-type]


def test_env_key_must_be_str():
    with pytest.raises(TypeError):
        resolve_env_template("x", {1: "a"})  # type: ignore[dict-item]


def test_env_value_must_be_str():
    with pytest.raises(TypeError):
        resolve_env_template("x", {"A": 1})  # type: ignore[dict-item]


def test_env_value_none_is_rejected():
    with pytest.raises(TypeError):
        resolve_env_template("x", {"A": None})  # type: ignore[dict-item]


def test_env_value_list_is_rejected_without_hashing():
    with pytest.raises(TypeError):
        resolve_env_template("x", {"A": ["a"]})  # type: ignore[dict-item]


def test_env_invalid_name_rejected_even_if_unused():
    with pytest.raises(EnvTemplateError):
        resolve_env_template("x", {"bad-name": "1"})


def test_env_malformed_value_rejected_even_if_unused():
    with pytest.raises(EnvTemplateError):
        resolve_env_template("x", {"UNUSED": "${oops"})


def test_layers_must_be_sequence_not_str():
    with pytest.raises(TypeError):
        resolve_env_template("x", {}, layers="abc")  # type: ignore[arg-type]


def test_layers_must_be_sequence_not_mapping():
    with pytest.raises(TypeError):
        resolve_env_template("x", {}, layers={"A": "1"})  # type: ignore[arg-type]


def test_layers_must_be_sequence_not_none():
    with pytest.raises(TypeError):
        resolve_env_template("x", {}, layers=None)  # type: ignore[arg-type]


def test_layer_element_must_be_mapping():
    with pytest.raises(TypeError, match=r"layers\[1\]"):
        resolve_env_template("x", {}, layers=[{}, ["A", "1"]])  # type: ignore[list-item]


def test_layer_record_validated_even_if_unused():
    with pytest.raises(TypeError):
        resolve_env_template("x", {}, layers=[{"Z": 5}])  # type: ignore[dict-item]


def test_max_depth_must_be_int_not_bool():
    with pytest.raises(TypeError):
        resolve_env_template("x", {}, max_depth=True)  # type: ignore[arg-type]


def test_max_depth_must_be_int_not_float():
    with pytest.raises(TypeError):
        resolve_env_template("x", {}, max_depth=2.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("depth", [0, -1])
def test_max_depth_must_be_positive(depth):
    with pytest.raises(EnvResolveError):
        resolve_env_template("x", {}, max_depth=depth)


def test_huge_max_depth_is_accepted_without_overflow():
    assert resolve_env_template("${A}", {"A": "ok"}, max_depth=10**30) == "ok"


# --- resolve_env_templates ------------------------------------------------


def test_resolve_templates_empty_mapping_returns_empty_dict():
    assert resolve_env_templates({}) == {}


def test_resolve_templates_returns_sorted_keys():
    result = resolve_env_templates({"Z": "z", "A": "a", "M": "m"})
    assert list(result) == ["A", "M", "Z"]
    assert result == {"A": "a", "M": "m", "Z": "z"}


def test_resolve_templates_entries_reference_each_other():
    templates = {"URL": "http://${HOST}:${PORT:-80}", "HOST": "${NAME:-local}", "NAME": ""}
    result = resolve_env_templates(templates)
    assert result == {
        "HOST": "local",
        "NAME": "",
        "URL": "http://local:80",
    }


def test_resolve_templates_uses_layers():
    result = resolve_env_templates({"A": "${B}"}, layers=[{"B": "from-layer"}])
    assert result == {"A": "from-layer"}


def test_resolve_templates_layer_values_are_resolved_and_included_when_needed():
    result = resolve_env_templates({"A": "${B}"}, layers=[{"B": "${C:-c}"}])
    assert result == {"A": "c"}


def test_resolve_templates_output_is_deterministic():
    templates = {"B": "${A:-1}", "A": "x", "C": "${B}${A}"}
    first = resolve_env_templates(templates)
    second = resolve_env_templates(dict(reversed(list(templates.items()))))
    assert first == second
    assert list(first) == ["A", "B", "C"]


def test_resolve_templates_reports_first_failing_key_in_sorted_order():
    templates = {"Z": "${MISSING_Z}", "B": "${MISSING_B}"}
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_env_templates(templates)
    assert info.value.key == "MISSING_B"


def test_resolve_templates_cycle_reported_with_path():
    with pytest.raises(EnvCycleError) as info:
        resolve_env_templates({"A": "${B}", "B": "${A}"})
    assert info.value.cycle == ("A", "B", "A")


def test_resolve_templates_key_must_be_valid_name():
    with pytest.raises(EnvTemplateError):
        resolve_env_templates({"not valid": "x"})


def test_resolve_templates_key_must_be_str():
    with pytest.raises(TypeError):
        resolve_env_templates({("A",): "x"})  # type: ignore[dict-item]


def test_resolve_templates_value_must_be_str():
    with pytest.raises(TypeError):
        resolve_env_templates({"A": 1})  # type: ignore[dict-item]


def test_resolve_templates_rejects_none_mapping():
    with pytest.raises(TypeError):
        resolve_env_templates(None)  # type: ignore[arg-type]


def test_resolve_templates_rejects_list_mapping():
    with pytest.raises(TypeError):
        resolve_env_templates([("A", "1")])  # type: ignore[arg-type]


def test_resolve_templates_malformed_value_rejected():
    with pytest.raises(EnvTemplateError):
        resolve_env_templates({"A": "${B"})


def test_resolve_templates_layers_validated_before_resolution():
    with pytest.raises(TypeError):
        resolve_env_templates({}, layers=("not-a-mapping",))  # type: ignore[arg-type]


def test_resolve_templates_max_depth_applies():
    templates = {"A": "${B}", "B": "${C}", "C": "c"}
    with pytest.raises(EnvResolveError):
        resolve_env_templates(templates, max_depth=2)
    assert resolve_env_templates(templates, max_depth=3)["A"] == "c"


def test_resolve_templates_does_not_mutate_inputs():
    templates = {"A": "${B:-x}"}
    layer = {"B": "b"}
    resolve_env_templates(templates, layers=[layer])
    assert templates == {"A": "${B:-x}"}
    assert layer == {"B": "b"}
