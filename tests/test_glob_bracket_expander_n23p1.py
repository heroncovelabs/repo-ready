import pytest

from repo_ready.glob_bracket_expander_n23p1 import (
    DEFAULT_MAX_EXPANSIONS,
    BraceExpansionError,
    BraceExpansionLimitError,
    count_expansions,
    expand_braces,
)


class TestCommaLists:
    def test_simple_list(self) -> None:
        assert expand_braces("{a,b,c}") == ["a", "b", "c"]

    def test_prefix_and_suffix(self) -> None:
        assert expand_braces("src/{app,lib}.py") == ["src/app.py", "src/lib.py"]

    def test_written_order_is_preserved(self) -> None:
        assert expand_braces("{c,a,b}") == ["c", "a", "b"]

    def test_duplicates_are_kept(self) -> None:
        assert expand_braces("{a,a}") == ["a", "a"]

    def test_empty_items(self) -> None:
        assert expand_braces("x{,-dev}") == ["x", "x-dev"]
        assert expand_braces("{,}") == ["", ""]

    def test_glob_characters_pass_through(self) -> None:
        assert expand_braces("**/*.{py,pyi}") == ["**/*.py", "**/*.pyi"]


class TestRanges:
    def test_ascending(self) -> None:
        assert expand_braces("{1..5}") == ["1", "2", "3", "4", "5"]

    def test_descending(self) -> None:
        assert expand_braces("{3..1}") == ["3", "2", "1"]

    def test_single_value(self) -> None:
        assert expand_braces("v{7..7}") == ["v7"]

    def test_negative_endpoints(self) -> None:
        assert expand_braces("{-2..1}") == ["-2", "-1", "0", "1"]

    def test_step(self) -> None:
        assert expand_braces("{0..10..5}") == ["0", "5", "10"]
        assert expand_braces("{1..6..2}") == ["1", "3", "5"]

    def test_step_descending(self) -> None:
        assert expand_braces("{10..1..3}") == ["10", "7", "4", "1"]

    def test_zero_padding(self) -> None:
        assert expand_braces("f{08..11}") == ["f08", "f09", "f10", "f11"]

    def test_zero_padding_with_negative(self) -> None:
        assert expand_braces("{-02..01}") == ["-02", "-01", "000", "001"]

    def test_plain_zero_is_not_padding(self) -> None:
        assert expand_braces("{0..2}") == ["0", "1", "2"]


class TestCombinations:
    def test_cartesian_product_leftmost_slowest(self) -> None:
        assert expand_braces("{a,b}{1..2}") == ["a1", "a2", "b1", "b2"]

    def test_literals_between_groups(self) -> None:
        assert expand_braces("{x,y}-{1..2}.txt") == ["x-1.txt", "x-2.txt", "y-1.txt", "y-2.txt"]

    def test_no_braces(self) -> None:
        assert expand_braces("plain/path.py") == ["plain/path.py"]

    def test_empty_pattern(self) -> None:
        assert expand_braces("") == [""]

    def test_deterministic_across_calls(self) -> None:
        pattern = "{z,a,m}/{3..1}/{b,a}"
        assert expand_braces(pattern) == expand_braces(pattern)

    def test_returns_new_list(self) -> None:
        first = expand_braces("{a,b}")
        first.append("c")
        assert expand_braces("{a,b}") == ["a", "b"]


class TestLimits:
    def test_default_limit(self) -> None:
        assert len(expand_braces(f"{{1..{DEFAULT_MAX_EXPANSIONS}}}")) == DEFAULT_MAX_EXPANSIONS
        with pytest.raises(BraceExpansionLimitError):
            expand_braces(f"{{1..{DEFAULT_MAX_EXPANSIONS + 1}}}")

    def test_exact_limit_allowed(self) -> None:
        assert expand_braces("{a,b}{1..3}", max_expansions=6) == ["a1", "a2", "a3", "b1", "b2", "b3"]

    def test_limit_exceeded(self) -> None:
        with pytest.raises(BraceExpansionLimitError) as excinfo:
            expand_braces("{a,b}{1..3}", max_expansions=5)
        assert excinfo.value.limit == 5
        assert excinfo.value.count == 6
        assert "exceeding the limit of 5" in str(excinfo.value)

    def test_huge_range_rejected_without_materializing(self) -> None:
        with pytest.raises(BraceExpansionLimitError):
            expand_braces("{1..1000000000000}{1..1000000000000}")

    def test_limit_error_is_brace_expansion_error(self) -> None:
        with pytest.raises(BraceExpansionError):
            expand_braces("{1..3}", max_expansions=2)

    def test_limit_of_one(self) -> None:
        assert expand_braces("abc", max_expansions=1) == ["abc"]

    @pytest.mark.parametrize("limit", [0, -1])
    def test_non_positive_limit(self, limit: int) -> None:
        with pytest.raises(BraceExpansionError, match="at least 1"):
            expand_braces("a", max_expansions=limit)

    @pytest.mark.parametrize("limit", [True, 2.0, "10", None])
    def test_non_integer_limit(self, limit: object) -> None:
        with pytest.raises(BraceExpansionError, match="must be an integer"):
            expand_braces("a", max_expansions=limit)  # type: ignore[arg-type]


class TestCountExpansions:
    def test_counts_without_expanding(self) -> None:
        assert count_expansions("{1..1000000}{a,b}") == 2_000_000

    def test_no_braces(self) -> None:
        assert count_expansions("abc") == 1

    def test_matches_expansion_length(self) -> None:
        pattern = "{a,b,c}/{0..10..2}"
        assert count_expansions(pattern) == len(expand_braces(pattern))

    def test_invalid_pattern(self) -> None:
        with pytest.raises(BraceExpansionError):
            count_expansions("{a")


class TestInvalidPatterns:
    @pytest.mark.parametrize(
        ("pattern", "message"),
        [
            ("{a,b", "unmatched '{'"),
            ("a,b}", "unmatched '}'"),
            ("{a,b}}", "unmatched '}'"),
            ("{a,{b,c}}", "nested braces"),
            ("{}", "empty brace group"),
            ("x{}y", "empty brace group"),
            ("{a}", "neither a comma list nor an integer range"),
            ("{a..e}", "neither a comma list nor an integer range"),
            ("{1..}", "neither a comma list nor an integer range"),
            ("{1.5..3}", "neither a comma list nor an integer range"),
            ("{1..5..}", "neither a comma list nor an integer range"),
            ("{1..5..0}", "step must be a positive integer"),
            ("{1..5..-1}", "step must be a positive integer"),
        ],
    )
    def test_malformed(self, pattern: str, message: str) -> None:
        with pytest.raises(BraceExpansionError, match=message):
            expand_braces(pattern)

    def test_error_reports_position(self) -> None:
        with pytest.raises(BraceExpansionError, match="position 3"):
            expand_braces("abc{")

    @pytest.mark.parametrize("pattern", [None, 42, b"{a,b}", ["{a,b}"]])
    def test_non_string_pattern(self, pattern: object) -> None:
        with pytest.raises(BraceExpansionError, match="pattern must be a string"):
            expand_braces(pattern)  # type: ignore[arg-type]

    def test_is_value_error(self) -> None:
        with pytest.raises(ValueError):
            expand_braces("{")
