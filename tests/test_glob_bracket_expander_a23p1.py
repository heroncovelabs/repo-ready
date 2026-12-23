import pytest

from repo_ready.glob_bracket_expander_a23p1 import (
    DEFAULT_MAX_EXPANSIONS,
    BraceExpansionError,
    BraceLimitError,
    BraceSyntaxError,
    count_expansions,
    expand_braces,
)


class TestCommaLists:
    def test_simple_list_keeps_order(self) -> None:
        assert expand_braces("{c,a,b}") == ["c", "a", "b"]

    def test_prefix_and_suffix(self) -> None:
        assert expand_braces("src/{a,b}.py") == ["src/a.py", "src/b.py"]

    def test_empty_items_are_kept(self) -> None:
        assert expand_braces("file{,.bak}") == ["file", "file.bak"]

    def test_duplicates_are_kept(self) -> None:
        assert expand_braces("{x,x}") == ["x", "x"]

    def test_glob_characters_pass_through(self) -> None:
        assert expand_braces("*.{py,[ch]}") == ["*.py", "*.[ch]"]


class TestIntegerRanges:
    def test_ascending(self) -> None:
        assert expand_braces("{1..5}") == ["1", "2", "3", "4", "5"]

    def test_descending(self) -> None:
        assert expand_braces("{3..1}") == ["3", "2", "1"]

    def test_single_value(self) -> None:
        assert expand_braces("v{7..7}") == ["v7"]

    def test_negative_bounds(self) -> None:
        assert expand_braces("{-2..1}") == ["-2", "-1", "0", "1"]

    def test_step(self) -> None:
        assert expand_braces("{0..10..5}") == ["0", "5", "10"]

    def test_step_not_landing_on_stop(self) -> None:
        assert expand_braces("{1..6..2}") == ["1", "3", "5"]

    def test_negative_step_uses_magnitude(self) -> None:
        assert expand_braces("{5..1..-2}") == ["5", "3", "1"]

    def test_zero_padding(self) -> None:
        assert expand_braces("{08..11}") == ["08", "09", "10", "11"]

    def test_zero_padding_with_negative(self) -> None:
        assert expand_braces("{-01..01}") == ["-01", "000", "001"]

    def test_plain_zero_is_not_padding(self) -> None:
        assert expand_braces("{0..10..10}") == ["0", "10"]


class TestLetterRanges:
    def test_lowercase(self) -> None:
        assert expand_braces("{a..e}") == ["a", "b", "c", "d", "e"]

    def test_uppercase_descending_with_step(self) -> None:
        assert expand_braces("{Z..V..2}") == ["Z", "X", "V"]

    def test_mixed_case_rejected(self) -> None:
        with pytest.raises(BraceSyntaxError, match="mixes cases"):
            expand_braces("{a..Z}")


class TestMultipleGroups:
    def test_leftmost_group_varies_slowest(self) -> None:
        assert expand_braces("{a,b}{1..2}") == ["a1", "a2", "b1", "b2"]

    def test_three_groups_with_literals(self) -> None:
        assert expand_braces("{x,y}-{1..2}-{p,q}") == [
            "x-1-p",
            "x-1-q",
            "x-2-p",
            "x-2-q",
            "y-1-p",
            "y-1-q",
            "y-2-p",
            "y-2-q",
        ]

    def test_output_is_deterministic(self) -> None:
        pattern = "dir/{b,a}/{3..1}/{z..x}"
        assert expand_braces(pattern) == expand_braces(pattern)


class TestNoGroups:
    def test_plain_string(self) -> None:
        assert expand_braces("README.md") == ["README.md"]

    def test_empty_string(self) -> None:
        assert expand_braces("") == [""]

    def test_returns_new_list(self) -> None:
        first = expand_braces("{a,b}")
        first.append("c")
        assert expand_braces("{a,b}") == ["a", "b"]


class TestSyntaxErrors:
    @pytest.mark.parametrize(
        "pattern, message",
        [
            ("{a,b", "unmatched '{'"),
            ("a,b}", "unmatched '}'"),
            ("}{a,b}", "unmatched '}'"),
            ("{a,{b,c}}", "nested braces"),
            ("{}", "neither a comma list nor a range"),
            ("{abc}", "neither a comma list nor a range"),
            ("{1..}", "neither a comma list nor a range"),
            ("{1..a}", "neither a comma list nor a range"),
            ("{aa..b}", "neither a comma list nor a range"),
            ("{1.5..3}", "neither a comma list nor a range"),
            ("{1..5..}", "neither a comma list nor a range"),
            ("{1..5..0}", "step must not be zero"),
            ("{a..e..0}", "step must not be zero"),
        ],
    )
    def test_malformed_pattern(self, pattern: str, message: str) -> None:
        with pytest.raises(BraceSyntaxError, match=message):
            expand_braces(pattern)

    def test_error_hierarchy(self) -> None:
        assert issubclass(BraceSyntaxError, BraceExpansionError)
        assert issubclass(BraceLimitError, BraceExpansionError)
        assert issubclass(BraceExpansionError, ValueError)

    def test_error_reports_index(self) -> None:
        with pytest.raises(BraceSyntaxError, match="index 4"):
            expand_braces("abc/{x}")


class TestLimits:
    def test_exactly_at_limit(self) -> None:
        assert len(expand_braces("{1..10}", max_expansions=10)) == 10

    def test_over_limit_raises(self) -> None:
        with pytest.raises(BraceLimitError, match="expands to 11 strings, limit is 10"):
            expand_braces("{0..10}", max_expansions=10)

    def test_product_counts_toward_limit(self) -> None:
        with pytest.raises(BraceLimitError, match="expands to 6"):
            expand_braces("{a,b,c}{1..2}", max_expansions=5)

    def test_huge_range_rejected_without_materialising(self) -> None:
        with pytest.raises(BraceLimitError):
            expand_braces("{1..1000000000000}")

    def test_default_limit(self) -> None:
        at_limit = expand_braces(f"{{1..{DEFAULT_MAX_EXPANSIONS}}}")
        assert len(at_limit) == DEFAULT_MAX_EXPANSIONS
        with pytest.raises(BraceLimitError):
            expand_braces(f"{{0..{DEFAULT_MAX_EXPANSIONS}}}")

    @pytest.mark.parametrize("limit", [0, -1])
    def test_non_positive_limit(self, limit: int) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            expand_braces("a", max_expansions=limit)

    @pytest.mark.parametrize("limit", [True, 2.0, "5", None])
    def test_non_int_limit(self, limit: object) -> None:
        with pytest.raises(TypeError, match="max_expansions must be an int"):
            expand_braces("a", max_expansions=limit)  # type: ignore[arg-type]


class TestCountExpansions:
    def test_counts_product(self) -> None:
        assert count_expansions("{a,b,c}/{1..10..3}/{x..z}") == 3 * 4 * 3

    def test_plain_string_counts_one(self) -> None:
        assert count_expansions("plain") == 1

    def test_huge_count_is_cheap(self) -> None:
        assert count_expansions("{1..1000000}{1..1000000}") == 10**12

    def test_matches_expansion_length(self) -> None:
        pattern = "{08..12}-{a,,b}"
        assert count_expansions(pattern) == len(expand_braces(pattern))

    def test_rejects_malformed(self) -> None:
        with pytest.raises(BraceSyntaxError):
            count_expansions("{a")


class TestPatternType:
    @pytest.mark.parametrize("pattern", [None, b"{a,b}", 3, ["{a,b}"]])
    def test_non_string_pattern(self, pattern: object) -> None:
        with pytest.raises(TypeError, match="pattern must be a str"):
            expand_braces(pattern)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="pattern must be a str"):
            count_expansions(pattern)  # type: ignore[arg-type]
