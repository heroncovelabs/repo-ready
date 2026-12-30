import dataclasses
from collections import OrderedDict

import pytest

from repo_ready.d30b_env_resolve_126 import (
    EnvCycleError,
    EnvMissingKeyError,
    EnvResolution,
    EnvResolveError,
    Reference,
    find_references,
    resolve_env,
    resolve_template,
)


# ---- resolve_template: happy paths -------------------------------------

def test_plain_text_without_references_is_unchanged():
    assert resolve_template("hello world", []) == "hello world"


def test_empty_template_gives_empty_string():
    assert resolve_template("", [{"A": "x"}]) == ""


def test_simple_reference_is_substituted():
    assert resolve_template("${A}", [{"A": "1"}]) == "1"


def test_reference_surrounded_by_text():
    assert resolve_template("http://${HOST}:${PORT}/x", [{"HOST": "h", "PORT": "80"}]) == "http://h:80/x"


def test_default_used_when_unset():
    assert resolve_template("${A:-fallback}", []) == "fallback"


def test_default_ignored_when_set():
    assert resolve_template("${A:-fallback}", [{"A": "real"}]) == "real"


def test_default_used_when_set_to_empty_string():
    assert resolve_template("${A:-fallback}", [{"A": ""}]) == "fallback"


def test_empty_default_is_allowed():
    assert resolve_template("[${A:-}]", []) == "[]"


def test_default_may_contain_text_with_colons_and_dashes():
    assert resolve_template("${A:-a:b-c}", []) == "a:b-c"


def test_default_may_reference_another_variable():
    assert resolve_template("${A:-${B}}", [{"B": "bee"}]) == "bee"


def test_nested_default_chain():
    assert resolve_template("${A:-${B:-${C:-deep}}}", []) == "deep"


def test_default_containing_literal_dollar_is_kept():
    assert resolve_template("${A:-$5}", []) == "$5"


def test_bare_dollar_is_literal():
    assert resolve_template("cost $ 5 and $X", []) == "cost $ 5 and $X"


def test_same_variable_twice():
    assert resolve_template("${A}${A}", [{"A": "z"}]) == "zz"


def test_later_layer_overrides_earlier():
    assert resolve_template("${A}", [{"A": "old"}, {"A": "new"}]) == "new"


def test_earlier_layer_used_when_later_lacks_name():
    assert resolve_template("${A}-${B}", [{"A": "a", "B": "old"}, {"B": "new"}]) == "a-new"


def test_later_empty_layer_value_falls_back_to_default():
    assert resolve_template("${A:-d}", [{"A": "x"}, {"A": ""}]) == "d"


def test_nested_reference_resolves_through_layers():
    layers = [{"BASE": "/srv", "DIR": "${BASE}/app"}, {"BASE": "/opt"}]
    assert resolve_template("${DIR}", layers) == "/opt/app"


def test_tuple_of_layers_accepted():
    assert resolve_template("${A}", ({"A": "t"},)) == "t"


def test_mapping_types_other_than_dict_accepted():
    assert resolve_template("${A}", [OrderedDict([("A", "od")])]) == "od"


def test_default_is_lazy_unset_cycle_in_unused_default_is_not_an_error():
    # B is set, so the default ${A} is never expanded and no cycle exists.
    assert resolve_template("${A:-${B}}", [{"A": "set", "B": "b"}]) == "set"


def test_default_with_unused_missing_key_is_not_an_error():
    assert resolve_template("${A:-${MISSING}}", [{"A": "ok"}]) == "ok"


def test_references_to_names_that_look_like_defaults_are_literal_text():
    assert resolve_template("a:-b", []) == "a:-b"


def test_name_with_digits_and_underscores():
    assert resolve_template("${_X_1}", [{"_X_1": "v"}]) == "v"


# ---- resolve_template: missing keys and cycles -------------------------

def test_missing_key_without_default_raises():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_template("${NOPE}", [])
    assert info.value.missing == ("NOPE",)
    assert "NOPE" in str(info.value)


def test_missing_key_error_is_env_resolve_error_and_value_error():
    with pytest.raises(EnvResolveError):
        resolve_template("${NOPE}", [])
    with pytest.raises(ValueError):
        resolve_template("${NOPE}", [])


def test_all_missing_keys_reported_sorted_and_unique():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_template("${Z} ${A} ${Z} ${M}", [])
    assert info.value.missing == ("A", "M", "Z")


def test_missing_key_nested_in_expanded_variable_reported():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_template("${A}", [{"A": "${B}"}])
    assert info.value.missing == ("B",)


def test_missing_key_in_default_reported_when_default_used():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_template("${A:-${B}}", [])
    assert info.value.missing == ("B",)


def test_failed_nested_reference_does_not_fall_back_to_outer_default():
    # A is set but refers to a missing B; the outer default must not hide it.
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_template("${A:-x}", [{"A": "${B}"}])
    assert info.value.missing == ("B",)


def test_self_reference_is_a_cycle():
    with pytest.raises(EnvCycleError) as info:
        resolve_template("${A}", [{"A": "${A}"}])
    assert info.value.cycle == ("A", "A")


def test_two_step_cycle_reports_loop():
    with pytest.raises(EnvCycleError) as info:
        resolve_template("${A}", [{"A": "${B}", "B": "${A}"}])
    assert info.value.cycle == ("A", "B", "A")


def test_cycle_through_default_is_detected():
    with pytest.raises(EnvCycleError) as info:
        resolve_template("${A}", [{"A": "${B:-x}", "B": "${A}"}])
    assert info.value.cycle == ("A", "B", "A")


def test_self_default_with_unset_name_is_missing_not_cycle():
    # A is not defined anywhere, so nothing loops; the inner ${A} is missing.
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_template("${A:-${A}}", [])
    assert info.value.missing == ("A",)


def test_self_default_with_defined_name_is_not_expanded():
    assert resolve_template("${A:-${A}}", [{"A": "x"}]) == "x"


def test_stored_template_referring_to_its_own_default_is_cycle():
    with pytest.raises(EnvCycleError) as info:
        resolve_template("${A}", [{"A": "${A:-q}"}])
    assert info.value.cycle == ("A", "A")


def test_cycle_error_is_env_resolve_error():
    with pytest.raises(EnvResolveError):
        resolve_template("${A}", [{"A": "${A}"}])


def test_depth_limit_raises_resolve_error():
    layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(200)}]
    layers[0]["V200"] = "end"
    with pytest.raises(EnvResolveError, match="deeper than"):
        resolve_template("${V0}", layers)


def test_chain_within_depth_limit_resolves():
    layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(50)}]
    layers[0]["V50"] = "end"
    assert resolve_template("${V0}", layers) == "end"


# ---- malformed templates ------------------------------------------------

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
        "${A:x}",
        "${A B}",
        "${A:-${}}",
        "${-A}",
    ],
)
def test_malformed_template_raises_resolve_error(template):
    with pytest.raises(EnvResolveError):
        resolve_template(template, [{"A": "a"}])


def test_malformed_template_rejected_even_when_value_unused():
    with pytest.raises(EnvResolveError):
        resolve_template("${A:-${B:-", [{"A": "a"}])


def test_newline_after_name_is_not_a_valid_name_end():
    with pytest.raises(EnvResolveError):
        resolve_template("${A\n}", [{"A": "a"}])


# ---- layer and argument validation -------------------------------------

def test_template_must_be_str():
    with pytest.raises(TypeError):
        resolve_template(None, [])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_template(b"${A}", [])  # type: ignore[arg-type]


def test_layers_none_is_rejected_not_treated_as_empty():
    with pytest.raises(TypeError):
        resolve_template("x", None)  # type: ignore[arg-type]


@pytest.mark.parametrize("layers", ["abc", {"A": "a"}, 0, False, 1])
def test_layers_must_be_list_or_tuple(layers):
    with pytest.raises(TypeError):
        resolve_template("x", layers)  # type: ignore[arg-type]


def test_empty_layers_list_is_accepted():
    assert resolve_template("x", []) == "x"


@pytest.mark.parametrize("bad_layer", [None, "A=1", ["A", "1"], 3, ("A", "1")])
def test_each_layer_must_be_a_mapping(bad_layer):
    with pytest.raises(TypeError):
        resolve_template("x", [{"A": "a"}, bad_layer])  # type: ignore[list-item]


def test_layer_list_holding_a_list_does_not_crash_with_type_error_elsewhere():
    with pytest.raises(TypeError):
        resolve_template("x", [[["nested"]]])  # type: ignore[list-item]


@pytest.mark.parametrize("bad_key", [1, None, b"A", ("A",)])
def test_non_str_key_rejected(bad_key):
    with pytest.raises(TypeError):
        resolve_template("x", [{bad_key: "v"}])  # type: ignore[dict-item]


@pytest.mark.parametrize("bad_key", ["", "1A", "A-B", "A B", "A\n", "a.b"])
def test_invalid_key_name_rejected(bad_key):
    with pytest.raises(EnvResolveError):
        resolve_template("x", [{bad_key: "v"}])


@pytest.mark.parametrize("bad_value", [None, 1, 1.5, True, ["v"], {"v": 1}, b"v"])
def test_non_str_value_rejected(bad_value):
    with pytest.raises(TypeError):
        resolve_template("x", [{"A": bad_value}])  # type: ignore[dict-item]


def test_non_str_value_rejected_by_resolve_env_too():
    with pytest.raises(TypeError):
        resolve_env([{"A": ["unhashable", "list"]}])  # type: ignore[dict-item]


def test_invalid_key_rejected_by_resolve_env():
    with pytest.raises(EnvResolveError):
        resolve_env([{"bad-key": "v"}])


def test_non_str_key_rejected_by_resolve_env_without_hashing_it():
    with pytest.raises(TypeError):
        resolve_env([{("x", ["y"]): "v"}])  # type: ignore[dict-item]


# ---- resolve_env ----------------------------------------------------------

def test_resolve_env_empty_input_gives_empty_resolution():
    assert resolve_env([]) == EnvResolution(())
    assert resolve_env([{}]) == EnvResolution(())


def test_resolve_env_sorted_by_name():
    result = resolve_env([{"ZED": "z", "ALPHA": "a", "MID": "m"}])
    assert result.values == (("ALPHA", "a"), ("MID", "m"), ("ZED", "z"))


def test_resolve_env_expands_references_between_keys():
    result = resolve_env([{"BASE": "/srv", "APP": "${BASE}/app", "LOG": "${APP:-x}/log"}])
    assert result.as_dict() == {"APP": "/srv/app", "BASE": "/srv", "LOG": "/srv/app/log"}


def test_resolve_env_layers_override():
    result = resolve_env([{"A": "1", "B": "${A}"}, {"A": "2"}])
    assert result.as_dict() == {"A": "2", "B": "2"}


def test_resolve_env_default_for_empty_value():
    assert resolve_env([{"A": ""}, {"B": "${A:-dflt}"}]).as_dict() == {"A": "", "B": "dflt"}


def test_resolve_env_reports_all_missing_keys():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_env([{"X": "${Q}", "Y": "${P}", "Z": "${Q}"}])
    assert info.value.missing == ("P", "Q")


def test_resolve_env_reports_cycle():
    with pytest.raises(EnvCycleError) as info:
        resolve_env([{"B": "${A}", "A": "${B}"}])
    assert info.value.cycle == ("A", "B", "A")


def test_resolve_env_is_deterministic_across_layer_order_of_keys():
    first = resolve_env([{"B": "2", "A": "1"}])
    second = resolve_env([{"A": "1", "B": "2"}])
    assert first == second


def test_resolve_env_result_is_frozen():
    result = resolve_env([{"A": "1"}])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.values = ()  # type: ignore[misc]


def test_resolve_env_rejects_non_sequence_layers():
    with pytest.raises(TypeError):
        resolve_env({"A": "1"})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_env(None)  # type: ignore[arg-type]


def test_resolve_env_rejects_non_mapping_layer():
    with pytest.raises(TypeError):
        resolve_env([None])  # type: ignore[list-item]


# ---- find_references -----------------------------------------------------

def test_find_references_plain():
    assert find_references("a ${X} b ${Y}") == (Reference("X"), Reference("Y"))


def test_find_references_with_default():
    assert find_references("${X:-d}") == (Reference("X", "d"),)


def test_find_references_includes_nested_in_default_in_order():
    assert find_references("${A:-${B:-z}}") == (Reference("A", "${B:-z}"), Reference("B", "z"))


def test_find_references_empty_template():
    assert find_references("") == ()


def test_find_references_no_references():
    assert find_references("literal $ text") == ()


def test_find_references_rejects_non_str():
    with pytest.raises(TypeError):
        find_references(None)  # type: ignore[arg-type]


def test_find_references_rejects_malformed():
    with pytest.raises(EnvResolveError):
        find_references("${A")


def test_reference_is_frozen_and_validated():
    ref = Reference("A")
    assert ref.default is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        ref.name = "B"  # type: ignore[misc]


@pytest.mark.parametrize("name", ["", "1A", "A-B", "a b"])
def test_reference_rejects_invalid_name(name):
    with pytest.raises(EnvResolveError):
        Reference(name)


def test_reference_rejects_non_str_name():
    with pytest.raises(TypeError):
        Reference(1)  # type: ignore[arg-type]


def test_reference_rejects_non_str_default():
    with pytest.raises(TypeError):
        Reference("A", 1)  # type: ignore[arg-type]
