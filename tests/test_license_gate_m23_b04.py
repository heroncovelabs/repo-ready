"""Tests for the SPDX license expression evaluator and policy gate."""

from __future__ import annotations

import pytest

from repo_ready.license_gate_m23_b04 import (
    MAX_EXPRESSION_LENGTH,
    MAX_NESTING_DEPTH,
    Component,
    Compound,
    LicenseExpressionError,
    LicenseLeaf,
    LicensePolicy,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only"],
    review=["GPL-2.0-only", "LGPL-3.0-only"],
)


def test_and_binds_tighter_than_or() -> None:
    mit, isc, zlib = LicenseLeaf("MIT"), LicenseLeaf("ISC"), LicenseLeaf("Zlib")
    assert parse_expression("MIT OR ISC AND Zlib") == Compound(
        "OR", (mit, Compound("AND", (isc, zlib)))
    )
    assert parse_expression("(MIT OR ISC) AND Zlib") == Compound(
        "AND", (Compound("OR", (mit, isc)), zlib)
    )


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("MIT OR AGPL-3.0-only AND Apache-2.0", "allow"),
        ("(MIT OR AGPL-3.0-only) AND LGPL-3.0-only", "review"),
        ("AGPL-3.0-only AND MIT OR LGPL-3.0-only", "review"),
        ("AGPL-3.0-only AND (MIT OR LGPL-3.0-only)", "deny"),
        ("((MIT AND (AGPL-3.0-only OR Apache-2.0)))", "allow"),
        ("mit and apache-2.0", "allow"),
        ("Unknown-1.0", "deny"),
        ("Unknown-1.0 or MIT", "allow"),
    ],
)
def test_evaluate_expression(expression: str, expected: str) -> None:
    assert evaluate_expression(expression, POLICY) == expected


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("GPL-2.0-only WITH Classpath-exception-2.0", "allow"),
        ("gpl-2.0-only with classpath-exception-2.0", "allow"),
        ("GPL-2.0-only", "review"),
        ("GPL-2.0-only WITH Other-exception", "review"),
        ("AGPL-3.0-only WITH Classpath-exception-2.0", "deny"),
        ("MIT WITH Other-exception", "deny"),
        ("GPL-2.0-only WITH Classpath-exception-2.0 AND AGPL-3.0-only", "deny"),
    ],
)
def test_with_exceptions(expression: str, expected: str) -> None:
    assert evaluate_expression(expression, POLICY) == expected


def test_or_later_matching() -> None:
    assert evaluate_expression("MIT+", POLICY) == "allow"
    assert evaluate_expression("AGPL-3.0-only+", POLICY) == "deny"
    assert evaluate_expression("MIT", LicensePolicy(allow=["MIT+"])) == "deny"
    assert evaluate_expression("MIT+", LicensePolicy(allow=["MIT+"])) == "allow"
    assert evaluate_expression("MIT+", LicensePolicy(allow=["MIT+"], deny=["MIT"])) == "deny"


def test_list_precedence_and_empty_policy() -> None:
    assert evaluate_expression("MIT", LicensePolicy(allow=["MIT"], review=["MIT"])) == "review"
    assert evaluate_expression("MIT", LicensePolicy(review=["MIT"], deny=["MIT"])) == "deny"
    assert evaluate_expression("MIT", LicensePolicy()) == "deny"


@pytest.mark.parametrize(
    "expression",
    [
        "LicenseRef-a",
        "DocumentRef-d:LicenseRef-a",
        "MIT WITH AdditionRef-x",
        "MIT WITH DocumentRef-d:AdditionRef-x",
        "GPL-2.0+ WITH Bison-exception-2.2",
        "\tMIT\r\nOR ISC ",
    ],
)
def test_full_syntax_parses(expression: str) -> None:
    parse_expression(expression)


def test_str_keeps_needed_parentheses() -> None:
    text = "(MIT OR ISC) AND GPL-2.0+ WITH Bison-exception-2.2"
    assert str(parse_expression(text)) == text


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "   ",
        "()",
        "MIT OR",
        "AND MIT",
        "MIT ISC",
        "MIT XOR ISC",
        "MIT && ISC",
        "MIT Or ISC",
        "MIT, ISC",
        "(MIT",
        "MIT)",
        "(MIT ISC)",
        "(MIT)AND(ISC)",
        "MIT AND(ISC)",
        "MIT WITH",
        "MIT WITH (x)",
        "MIT WITH x+",
        "MIT WITH LicenseRef-a",
        "(MIT OR ISC) WITH x",
        "MIT WITH x WITH y",
        "MIT +",
        "MIT++",
        "+",
        "LicenseRef-",
        "LicenseRef-a+",
        "DocumentRef-d",
        "AdditionRef-x",
        "NONE",
        "NOASSERTION",
        "MIT\u00a0OR ISC",
        "M_IT",
    ],
)
def test_malformed_expressions_fail_closed(expression: str) -> None:
    with pytest.raises(LicenseExpressionError):
        parse_expression(expression)
    with pytest.raises(LicenseExpressionError):
        evaluate_expression(expression, POLICY)


@pytest.mark.parametrize("char", ["\u212a", "\u017f", "\u0130", "\u0131"])
@pytest.mark.parametrize(
    "template",
    [
        "{}",
        "LicenseRef-{}",
        "DocumentRef-{}:LicenseRef-a",
        "DocumentRef-d:LicenseRef-{}",
        "MIT WITH {}",
        "MIT WITH AdditionRef-{}",
        "MIT WITH DocumentRef-{}:AdditionRef-a",
        "MIT WITH DocumentRef-d:AdditionRef-{}",
    ],
)
def test_non_ascii_identifiers_are_rejected(template: str, char: str) -> None:
    with pytest.raises(LicenseExpressionError):
        parse_expression(template.format(char))


@pytest.mark.parametrize(
    "expression",
    [
        "L\u0130censeRef-a",
        "L\u0131censeRef-a",
        "Licen\u017feRef-a",
        "MIT WITH Add\u0130tionRef-a",
    ],
)
def test_non_ascii_ref_prefixes_are_rejected(expression: str) -> None:
    with pytest.raises(LicenseExpressionError):
        parse_expression(expression)


def test_non_ascii_lookalike_cannot_match_allowlist() -> None:
    policy = LicensePolicy(allow=["LicenseRef-k"])
    assert evaluate_expression("LicenseRef-K", policy) == "allow"
    with pytest.raises(LicenseExpressionError):
        evaluate_expression("LicenseRef-\u212a", policy)
    with pytest.raises(LicenseExpressionError):
        LicensePolicy(allow=["LicenseRef-\u212a"])


def test_length_limit() -> None:
    parse_expression("MIT".ljust(MAX_EXPRESSION_LENGTH))
    with pytest.raises(LicenseExpressionError, match="longer"):
        parse_expression("MIT".ljust(MAX_EXPRESSION_LENGTH + 1))


def test_nesting_limit() -> None:
    depth = MAX_NESTING_DEPTH
    assert parse_expression("(" * depth + "MIT" + ")" * depth) == LicenseLeaf("MIT")
    with pytest.raises(LicenseExpressionError, match="nested"):
        parse_expression("(" * (depth + 1) + "MIT" + ")" * (depth + 1))


@pytest.mark.parametrize("value", [None, 1, b"MIT"])
def test_wrong_argument_types(value: object) -> None:
    with pytest.raises(TypeError):
        parse_expression(value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_expression(value, POLICY)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_expression("MIT", value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_components([], value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_components(value, POLICY)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_components([value], POLICY)  # type: ignore[list-item]


@pytest.mark.parametrize("field", ["allow", "deny", "review"])
def test_policy_validation(field: str) -> None:
    for value, error in (
        ("MIT", TypeError),
        (None, TypeError),
        ([1], TypeError),
        ([""], LicenseExpressionError),
        (["MIT OR"], LicenseExpressionError),
        (["MIT OR ISC"], ValueError),
    ):
        with pytest.raises(error):
            LicensePolicy(**{field: value})


@pytest.mark.parametrize(
    ("name", "license_text", "error"),
    [
        (1, "MIT", TypeError),
        ("a", None, TypeError),
        ("", "MIT", ValueError),
        ("  ", "MIT", ValueError),
        ("a\nb", "MIT", ValueError),
        ("a", "", LicenseExpressionError),
        ("a", "  ", LicenseExpressionError),
    ],
)
def test_component_validation(name: object, license_text: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        Component(name, license_text)  # type: ignore[arg-type]


def test_node_validation() -> None:
    mit = LicenseLeaf("MIT")
    for args, error in (
        ((1,), TypeError),
        (("MIT", 1), TypeError),
        (("MIT", False, 1), TypeError),
        (("",), LicenseExpressionError),
        (("MIT", False, ""), LicenseExpressionError),
    ):
        with pytest.raises(error):
            LicenseLeaf(*args)  # type: ignore[arg-type]
    for args, error in (
        ((1, (mit, mit)), TypeError),
        (("AND", [mit, mit]), TypeError),
        (("AND", (mit, "MIT")), TypeError),
        (("XOR", (mit, mit)), ValueError),
        (("AND", (mit,)), ValueError),
    ):
        with pytest.raises(error):
            Compound(*args)  # type: ignore[arg-type]


def test_gate_passes() -> None:
    report = evaluate_components([Component("a", "MIT"), Component("b", "Apache-2.0")], POLICY)
    assert report.passed is True
    assert report.decision == "allow"
    assert [item.decision for item in report.components] == ["allow", "allow"]


def test_gate_fails_with_per_component_decisions() -> None:
    report = evaluate_components(
        (
            Component("z", "AGPL-3.0-only"),
            Component("a", "MIT"),
            Component("m", "LGPL-3.0-only"),
        ),
        POLICY,
    )
    assert report.passed is False
    assert report.decision == "deny"
    assert [(c.name, c.decision) for c in report.components] == [
        ("z", "deny"),
        ("a", "allow"),
        ("m", "review"),
    ]
    assert report.to_dict()["components"][1] == {  # type: ignore[index]
        "name": "a",
        "license": "MIT",
        "decision": "allow",
        "reasons": ["MIT: allow (on allow list)"],
    }


def test_review_does_not_pass_and_empty_inventory_does() -> None:
    review = evaluate_components([Component("m", "LGPL-3.0-only")], POLICY)
    assert (review.decision, review.passed) == ("review", False)
    empty = evaluate_components([], POLICY)
    assert empty.to_dict() == {"components": [], "decision": "allow", "passed": True}


def test_gate_names_component_with_bad_license() -> None:
    with pytest.raises(LicenseExpressionError, match="bad: "):
        evaluate_components([Component("ok", "MIT"), Component("bad", "MIT OR")], POLICY)
