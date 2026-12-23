import dataclasses

import pytest

from repo_ready.config_linter_l23_b04 import (
    RULE_MISSING_REQUIRED,
    RULE_PRODUCTION_DEBUG,
    RULE_SECRET,
    RULE_UNUSED_OVERRIDE,
    LintInputError,
    lint_config,
)
from repo_ready.config_resolver_l23_b04 import (
    ConfigCycleError,
    ConfigError,
    ConfigValidationError,
    FieldSpec,
    InterpolationError,
    Layer,
    UnknownLayerError,
    UnresolvedVariableError,
    interpolate,
    require_valid,
    resolve,
    validate_config,
)


def base_layers():
    return [
        Layer(
            "base",
            {"db": {"host": "localhost", "port": 5432}, "debug": False, "name": "app"},
        ),
        Layer("prod", {"db": {"host": "db.prod"}}, extends=("base",)),
    ]


def summary(findings):
    return [(f.path, f.rule, f.severity, f.layer) for f in findings]


# ---------------------------------------------------------------- inheritance


def test_child_layer_overrides_parent_and_keeps_other_leaves():
    result = resolve(base_layers(), "prod")
    assert result.get("db.host") == "db.prod"
    assert result.get("db.port") == 5432
    assert result.get("name") == "app"
    assert result.layers == ("base", "prod")


def test_provenance_records_layer_for_each_leaf():
    result = resolve(base_layers(), "prod")
    assert dict(result.provenance) == {
        "db.host": "prod",
        "db.port": "base",
        "debug": "base",
        "name": "base",
    }
    assert result.layer_of("db.host") == "prod"
    assert result.layer_of("missing.key") is None


def test_provenance_keys_are_sorted():
    result = resolve(base_layers(), "prod")
    assert list(result.provenance) == sorted(result.provenance)


def test_diamond_parent_is_applied_once_in_listed_order():
    layers = [
        Layer("base", {"x": 0}),
        Layer("left", {"x": 1, "l": True}, extends=("base",)),
        Layer("right", {"x": 2, "r": True}, extends=("base",)),
        Layer("top", {}, extends=("left", "right")),
    ]
    result = resolve(layers, "top")
    assert result.layers == ("base", "left", "right", "top")
    assert result.get("x") == 2
    assert result.layer_of("x") == "right"
    assert result.layer_of("l") == "left"


def test_scalar_replaced_by_mapping_drops_old_provenance():
    layers = [Layer("base", {"x": 1}), Layer("prod", {"x": {"y": 2}}, extends=("base",))]
    result = resolve(layers, "prod")
    assert result.get("x") == {"y": 2}
    assert dict(result.provenance) == {"x.y": "prod"}


def test_mapping_replaced_by_scalar_drops_nested_provenance():
    layers = [Layer("base", {"x": {"y": 1}}), Layer("prod", {"x": 2}, extends=("base",))]
    result = resolve(layers, "prod")
    assert dict(result.provenance) == {"x": "prod"}


def test_lists_are_replaced_not_concatenated():
    layers = [Layer("base", {"hosts": ["a", "b"]}), Layer("prod", {"hosts": ["c"]}, extends=("base",))]
    assert resolve(layers, "prod").get("hosts") == ["c"]


def test_input_values_are_not_mutated():
    values = {"db": {"host": "x"}}
    layers = [Layer("base", values), Layer("prod", {"db": {"port": 1}}, extends=("base",))]
    resolve(layers, "prod")
    assert values == {"db": {"host": "x"}}


def test_overrides_are_applied_last_with_override_provenance():
    result = resolve(base_layers(), "prod", overrides={"db": {"port": 6000}})
    assert result.get("db.port") == 6000
    assert result.layer_of("db.port") == "override"
    assert result.override_paths == ("db.port",)
    assert result.layers == ("base", "prod", "override")
    assert "db.port" in result.inherited_paths


def test_empty_overrides_leave_result_unchanged():
    result = resolve(base_layers(), "prod", overrides={})
    assert result.layers == ("base", "prod")
    assert result.override_paths == ()


def test_resolved_config_is_frozen():
    result = resolve(base_layers(), "prod")
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.target = "other"  # type: ignore[misc]


def test_get_missing_path_raises_key_error():
    with pytest.raises(KeyError):
        resolve(base_layers(), "prod").get("db.nope")


# ---------------------------------------------------------------- cycles and graph errors


def test_two_layer_cycle_is_detected_with_path():
    layers = [Layer("a", {}, extends=("b",)), Layer("b", {}, extends=("a",))]
    with pytest.raises(ConfigCycleError, match="a -> b -> a"):
        resolve(layers, "a")


def test_self_cycle_is_detected():
    with pytest.raises(ConfigCycleError, match="a -> a"):
        resolve([Layer("a", {}, extends=("a",))], "a")


def test_cycle_not_reachable_from_target_is_ignored():
    layers = [
        Layer("ok", {"v": 1}),
        Layer("x", {}, extends=("y",)),
        Layer("y", {}, extends=("x",)),
    ]
    assert resolve(layers, "ok").get("v") == 1


def test_unknown_parent_raises():
    with pytest.raises(UnknownLayerError, match="ghost"):
        resolve([Layer("a", {}, extends=("ghost",))], "a")


def test_unknown_target_raises():
    with pytest.raises(UnknownLayerError):
        resolve([Layer("a", {})], "b")


def test_duplicate_layer_names_rejected():
    with pytest.raises(ConfigError, match="duplicate"):
        resolve([Layer("a", {}), Layer("a", {})], "a")


def test_reserved_override_layer_name_rejected():
    with pytest.raises(ConfigError, match="reserved"):
        resolve([Layer("override", {})], "override")


def test_empty_target_rejected():
    with pytest.raises(ConfigError):
        resolve([Layer("a", {})], "")


def test_dotted_override_key_rejected():
    with pytest.raises(ConfigError):
        resolve([Layer("a", {"x": 1})], "a", overrides={"db.port": 1})


def test_layer_constructor_validates_input():
    with pytest.raises(ConfigError):
        Layer("", {})
    with pytest.raises(ConfigError):
        Layer("a", {}, extends=("",))
    with pytest.raises(ConfigError):
        Layer("a", ["not", "mapping"])  # type: ignore[arg-type]


# ---------------------------------------------------------------- interpolation


def test_variables_are_interpolated_in_nested_strings():
    layers = [Layer("base", {"api": {"url": "https://${HOST}:${PORT}/v1"}})]
    result = resolve(layers, "base", variables={"HOST": "example.org", "PORT": "8443"})
    assert result.get("api.url") == "https://example.org:8443/v1"


def test_interpolation_inside_list_items():
    layers = [Layer("base", {"hosts": ["${HOST}", "static"]})]
    result = resolve(layers, "base", variables={"HOST": "h1"})
    assert result.get("hosts") == ["h1", "static"]


def test_unresolved_variable_fails_closed():
    layers = [Layer("base", {"url": "http://${MISSING}"})]
    with pytest.raises(UnresolvedVariableError, match="MISSING"):
        resolve(layers, "base", variables={})


def test_unresolved_variable_error_is_an_interpolation_error():
    with pytest.raises(InterpolationError):
        interpolate("${NOPE}", {})


def test_unterminated_reference_is_malformed():
    with pytest.raises(InterpolationError):
        interpolate("abc ${HOST", {"HOST": "x"})


def test_invalid_variable_name_is_malformed():
    with pytest.raises(InterpolationError):
        interpolate("${1BAD}", {"1BAD": "x"})
    with pytest.raises(InterpolationError):
        interpolate("${}", {})


def test_text_without_references_is_unchanged():
    assert interpolate("plain $HOME text", {}) == "plain $HOME text"


def test_variables_must_have_string_values():
    with pytest.raises(ConfigError):
        resolve([Layer("a", {})], "a", variables={"PORT": 8080})  # type: ignore[dict-item]


# ---------------------------------------------------------------- schema validation


def schema():
    return {
        "db.port": FieldSpec("int", required=True, minimum=1, maximum=65535),
        "db.host": FieldSpec("str", required=True),
        "mode": FieldSpec("enum", choices=("fast", "safe")),
        "ratio": FieldSpec("float", minimum=0.0, maximum=1.0),
        "debug": FieldSpec("bool"),
        "absent": FieldSpec("str", required=True),
    }


def test_valid_configuration_has_no_issues():
    layers = [
        Layer(
            "base",
            {"db": {"port": 5432, "host": "h"}, "mode": "fast", "ratio": 0.5, "debug": False, "absent": "x"},
        )
    ]
    result = resolve(layers, "base")
    assert validate_config(result, schema()) == ()
    assert require_valid(result, schema()) is result


def test_missing_required_key_is_reported_without_layer():
    layers = [Layer("base", {"db": {"port": 5432}})]
    issues = validate_config(resolve(layers, "base"), schema())
    required = [i for i in issues if i.rule == "required"]
    assert [i.path for i in required] == ["absent", "db.host"]
    assert all(i.layer is None for i in required)


def test_type_mismatch_and_bool_is_not_int():
    layers = [Layer("base", {"db": {"port": True, "host": "h"}, "debug": "yes", "absent": "x"})]
    issues = validate_config(resolve(layers, "base"), schema())
    by_path = {i.path: i for i in issues}
    assert by_path["db.port"].rule == "type"
    assert by_path["db.port"].layer == "base"
    assert by_path["debug"].rule == "type"


def test_enum_choice_is_enforced():
    layers = [Layer("base", {"db": {"port": 1, "host": "h"}, "mode": "turbo", "absent": "x"})]
    issues = validate_config(resolve(layers, "base"), schema())
    assert [(i.path, i.rule) for i in issues] == [("mode", "choice")]


def test_range_boundaries_are_inclusive():
    ok = [Layer("base", {"db": {"port": 65535, "host": "h"}, "ratio": 0.0, "absent": "x"})]
    assert validate_config(resolve(ok, "base"), schema()) == ()
    low = [Layer("base", {"db": {"port": 0, "host": "h"}, "absent": "x"})]
    issues = validate_config(resolve(low, "base"), schema())
    assert [(i.path, i.rule) for i in issues] == [("db.port", "range")]


def test_float_range_violation_reported():
    layers = [Layer("base", {"db": {"port": 1, "host": "h"}, "ratio": 1.5, "absent": "x"})]
    issues = validate_config(resolve(layers, "base"), schema())
    assert [(i.path, i.rule) for i in issues] == [("ratio", "range")]


def test_issues_are_sorted_by_path():
    layers = [Layer("base", {"mode": "turbo", "debug": 1})]
    issues = validate_config(resolve(layers, "base"), schema())
    paths = [i.path for i in issues]
    assert paths == sorted(paths)


def test_require_valid_raises_with_all_issues():
    layers = [Layer("base", {"mode": "turbo"})]
    with pytest.raises(ConfigValidationError) as info:
        require_valid(resolve(layers, "base"), schema())
    assert "absent" in str(info.value)
    assert len(info.value.issues) >= 2


def test_invalid_field_spec_rejected():
    with pytest.raises(ConfigError):
        FieldSpec("date")
    with pytest.raises(ConfigError):
        FieldSpec("enum")
    with pytest.raises(ConfigError):
        FieldSpec("str", minimum=1)
    with pytest.raises(ConfigError):
        FieldSpec("int", minimum=5, maximum=1)


def test_invalid_schema_path_rejected():
    result = resolve([Layer("a", {})], "a")
    with pytest.raises(ConfigError):
        validate_config(result, {"a..b": FieldSpec("str")})


# ---------------------------------------------------------------- linter


def prod_result():
    layers = [
        Layer(
            "base",
            {"debug": True, "db": {"password": "hunter2", "host": "h"}, "api_key": "${API}"},
        ),
        Layer("prod", {}, extends=("base",)),
    ]
    return resolve(layers, "prod", variables={"API": "k"})


def test_lint_reports_all_rules_in_sorted_order():
    findings = lint_config(prod_result(), environment="prod", required_keys=["db.host", "cache.url"])
    assert summary(findings) == [
        ("cache.url", RULE_MISSING_REQUIRED, "error", None),
        ("db.password", RULE_SECRET, "error", "base"),
        ("debug", RULE_PRODUCTION_DEBUG, "error", "base"),
    ]


def test_missing_required_message_and_no_duplicate_for_present_key():
    findings = lint_config(prod_result(), environment="prod", required_keys=["db.host", "cache.url"])
    missing = [f for f in findings if f.rule == RULE_MISSING_REQUIRED]
    assert [f.path for f in missing] == ["cache.url"]
    assert missing[0].message == "required key is missing"


def test_required_mapping_key_counts_as_present():
    findings = lint_config(prod_result(), environment="prod", required_keys=["db"])
    assert not [f for f in findings if f.rule == RULE_MISSING_REQUIRED]


def test_secret_reference_is_not_plaintext():
    findings = lint_config(prod_result(), environment="staging")
    assert RULE_SECRET not in {f.rule for f in findings if f.path == "api_key"}


def test_secret_rule_flags_plaintext_token_and_ignores_empty_values():
    layers = [
        Layer(
            "base",
            {"auth": {"token": "abc123", "private_key": "  "}, "client_secret": ""},
        )
    ]
    findings = lint_config(resolve(layers, "base"), environment="dev")
    assert summary(findings) == [("auth.token", RULE_SECRET, "error", "base")]


def test_production_debug_not_flagged_outside_production():
    layers = [Layer("base", {"debug": True})]
    assert lint_config(resolve(layers, "base"), environment="staging") == ()


def test_production_debug_requires_true_boolean():
    layers = [Layer("base", {"debug": "true", "db": {"debug": True}})]
    findings = lint_config(resolve(layers, "base"), environment="Production")
    assert summary(findings) == [("db.debug", RULE_PRODUCTION_DEBUG, "error", "base")]


def test_unused_override_key_is_warning_with_override_layer():
    layers = [Layer("base", {"db": {"port": 5432}})]
    result = resolve(layers, "base", overrides={"db": {"port": 6000, "pool": 5}})
    findings = lint_config(result, environment="dev")
    assert summary(findings) == [("db.pool", RULE_UNUSED_OVERRIDE, "warning", "override")]


def test_used_override_key_is_not_flagged():
    layers = [Layer("base", {"db": {"port": 5432}})]
    result = resolve(layers, "base", overrides={"db": {"port": 6000}})
    assert lint_config(result, environment="dev") == ()


def test_clean_configuration_has_no_findings():
    layers = [Layer("base", {"db": {"host": "h"}, "debug": False})]
    assert lint_config(resolve(layers, "base"), environment="prod", required_keys=["db.host"]) == ()


def test_lint_is_deterministic():
    first = lint_config(prod_result(), environment="prod", required_keys=["z.k", "a.k"])
    second = lint_config(prod_result(), environment="prod", required_keys=["a.k", "z.k"])
    assert first == second
    assert [f.path for f in first] == sorted(f.path for f in first)


def test_lint_rejects_malformed_inputs():
    result = prod_result()
    with pytest.raises(LintInputError):
        lint_config(result, environment="  ")
    with pytest.raises(LintInputError):
        lint_config(result, environment="prod", required_keys=["a..b"])
    with pytest.raises(LintInputError):
        lint_config({"debug": True}, environment="prod")  # type: ignore[arg-type]
