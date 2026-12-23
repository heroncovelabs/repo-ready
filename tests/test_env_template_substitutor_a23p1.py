from types import MappingProxyType

import pytest

from repo_ready.env_template_substitutor_a23p1 import (
    MissingVariableError,
    TemplateError,
    TemplateSyntaxError,
    substitute,
)


# --- happy paths -----------------------------------------------------------


def test_plain_text_is_unchanged() -> None:
    assert substitute("no placeholders here", {}) == "no placeholders here"


def test_empty_template() -> None:
    assert substitute("", {"A": "1"}) == ""


def test_simple_variable() -> None:
    assert substitute("host=${HOST}", {"HOST": "db.local"}) == "host=db.local"


def test_multiple_and_repeated_variables() -> None:
    mapping = {"USER": "app", "HOST": "db", "PORT": "5432"}
    template = "${USER}@${HOST}:${PORT}/${USER}"
    assert substitute(template, mapping) == "app@db:5432/app"


def test_adjacent_placeholders() -> None:
    assert substitute("${A}${B}", {"A": "x", "B": "y"}) == "xy"


def test_default_used_when_unset() -> None:
    assert substitute("${PORT:-8080}", {}) == "8080"


def test_default_used_when_empty() -> None:
    assert substitute("${PORT:-8080}", {"PORT": ""}) == "8080"


def test_value_wins_over_default() -> None:
    assert substitute("${PORT:-8080}", {"PORT": "9000"}) == "9000"


def test_empty_default() -> None:
    assert substitute("[${OPT:-}]", {}) == "[]"


def test_default_is_literal_and_not_expanded() -> None:
    assert substitute("${A:-$B and :-x}", {"B": "nope"}) == "$B and :-x"


def test_default_may_contain_dollar_brace_prefix() -> None:
    # The first "}" closes the placeholder; the remainder is literal text.
    assert substitute("${A:-${B}}", {"B": "b"}) == "${B}"


def test_empty_value_without_default_is_allowed() -> None:
    assert substitute("x=${EMPTY};", {"EMPTY": ""}) == "x=;"


def test_values_are_not_rescanned() -> None:
    assert substitute("${A}", {"A": "${B}", "B": "secret"}) == "${B}"


def test_double_dollar_escape() -> None:
    assert substitute("cost $$5 and $${HOME}", {}) == "cost $5 and ${HOME}"


def test_lone_dollar_passes_through() -> None:
    assert substitute("$HOME costs $ 5 $", {}) == "$HOME costs $ 5 $"


def test_unicode_and_multiline() -> None:
    template = "línea1 ${NAME}\nlínea2 ${OTHER:-ünïcode}\n"
    assert substitute(template, {"NAME": "José"}) == "línea1 José\nlínea2 ünïcode\n"


def test_underscore_and_digit_names() -> None:
    mapping = {"_X": "a", "VAR_2": "b", "lower": "c"}
    assert substitute("${_X}${VAR_2}${lower}", mapping) == "abc"


def test_accepts_any_mapping_and_does_not_mutate() -> None:
    source = {"A": "1"}
    proxy = MappingProxyType(source)
    assert substitute("${A}", proxy) == "1"
    assert source == {"A": "1"}


def test_unused_mapping_entries_are_ignored() -> None:
    assert substitute("${A}", {"A": "1", "B": "2"}) == "1"


def test_deterministic_output() -> None:
    mapping = {"A": "1", "B": "2"}
    results = {substitute("${A}-${B:-z}-${C:-c}", mapping) for _ in range(5)}
    assert results == {"1-2-c"}


def test_does_not_read_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUBST_ONLY_IN_ENV", "leaked")
    with pytest.raises(MissingVariableError):
        substitute("${SUBST_ONLY_IN_ENV}", {})
    assert substitute("${SUBST_ONLY_IN_ENV:-safe}", {}) == "safe"


# --- missing variables (fail closed) ---------------------------------------


def test_missing_variable_raises() -> None:
    with pytest.raises(MissingVariableError) as excinfo:
        substitute("${MISSING}", {})
    assert excinfo.value.names == ("MISSING",)
    assert str(excinfo.value) == "missing variables: MISSING"


def test_all_missing_variables_reported_sorted_and_deduplicated() -> None:
    template = "${ZED} ${ALPHA} ${ZED} ${OK} ${MID:-d} ${BETA}"
    with pytest.raises(MissingVariableError) as excinfo:
        substitute(template, {"OK": "1"})
    assert excinfo.value.names == ("ALPHA", "BETA", "ZED")


def test_lookup_is_case_sensitive() -> None:
    with pytest.raises(MissingVariableError) as excinfo:
        substitute("${host}", {"HOST": "x"})
    assert excinfo.value.names == ("host",)


def test_error_hierarchy() -> None:
    assert issubclass(MissingVariableError, TemplateError)
    assert issubclass(TemplateSyntaxError, TemplateError)
    assert issubclass(TemplateError, ValueError)


# --- syntax errors ---------------------------------------------------------


def test_unterminated_placeholder() -> None:
    with pytest.raises(TemplateSyntaxError) as excinfo:
        substitute("abc ${NAME", {"NAME": "x"})
    assert excinfo.value.position == 4
    assert "unterminated placeholder" in str(excinfo.value)


@pytest.mark.parametrize(
    "template",
    [
        "${}",
        "${:-default}",
        "${1ABC}",
        "${A-B}",
        "${A B}",
        "${ A}",
        "${A:default}",
        "${A=x}",
        "${É}",
    ],
)
def test_invalid_placeholder_names(template: str) -> None:
    with pytest.raises(TemplateSyntaxError, match="invalid variable name"):
        substitute(template, {"A": "1", "1ABC": "x"})


def test_syntax_error_takes_precedence_over_missing() -> None:
    with pytest.raises(TemplateSyntaxError) as excinfo:
        substitute("${MISSING} ${bad-name}", {})
    assert excinfo.value.position == 11


# --- invalid input types ---------------------------------------------------


@pytest.mark.parametrize("template", [None, 42, b"${A}", ["${A}"]])
def test_non_string_template_rejected(template: object) -> None:
    with pytest.raises(TypeError, match="template must be str"):
        substitute(template, {})  # type: ignore[arg-type]


@pytest.mark.parametrize("mapping", [None, [("A", "1")], "A=1"])
def test_non_mapping_rejected(mapping: object) -> None:
    with pytest.raises(TypeError, match="mapping must be a Mapping"):
        substitute("${A}", mapping)  # type: ignore[arg-type]


def test_non_string_key_rejected() -> None:
    with pytest.raises(TypeError, match="mapping keys must be str"):
        substitute("x", {1: "a"})  # type: ignore[dict-item]


@pytest.mark.parametrize("value", [None, 1, 1.5, True, b"bytes"])
def test_non_string_value_rejected(value: object) -> None:
    with pytest.raises(TypeError, match="mapping value for 'A' must be str"):
        substitute("${A}", {"A": value})  # type: ignore[dict-item]
