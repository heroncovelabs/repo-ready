"""Tests for :mod:`repo_ready.http_cache_control_parser`."""

from __future__ import annotations

import pytest

from repo_ready.http_cache_control_parser import (
    KNOWN_DIRECTIVES,
    CacheControl,
    CacheControlError,
    parse_cache_control,
    parse_cache_control_list,
)


class TestHappyPaths:
    def test_empty_header_yields_defaults(self) -> None:
        assert parse_cache_control("") == CacheControl()

    def test_whitespace_only_header_yields_defaults(self) -> None:
        assert parse_cache_control("   \t ") == CacheControl()

    def test_none_header_yields_defaults(self) -> None:
        assert parse_cache_control(None) == CacheControl()

    def test_defaults_are_all_unset(self) -> None:
        result = parse_cache_control("")
        assert result.max_age is None
        assert result.s_maxage is None
        assert result.no_store is False
        assert result.private is False
        assert result.public is False

    def test_single_max_age(self) -> None:
        assert parse_cache_control("max-age=60") == CacheControl(max_age=60)

    def test_single_s_maxage(self) -> None:
        assert parse_cache_control("s-maxage=30") == CacheControl(s_maxage=30)

    def test_zero_seconds_is_valid(self) -> None:
        assert parse_cache_control("max-age=0") == CacheControl(max_age=0)

    def test_flags(self) -> None:
        assert parse_cache_control("no-store") == CacheControl(no_store=True)
        assert parse_cache_control("private") == CacheControl(private=True)
        assert parse_cache_control("public") == CacheControl(public=True)

    def test_combined_directives(self) -> None:
        result = parse_cache_control("public, max-age=60, s-maxage=30")
        assert result == CacheControl(max_age=60, s_maxage=30, public=True)

    def test_all_directives_together(self) -> None:
        result = parse_cache_control("no-store, private, public, max-age=1, s-maxage=2")
        assert result == CacheControl(
            max_age=1, s_maxage=2, no_store=True, private=True, public=True
        )

    def test_whitespace_around_directives_is_ignored(self) -> None:
        result = parse_cache_control("  public ,   max-age = 120  ,\tno-store ")
        assert result == CacheControl(max_age=120, no_store=True, public=True)

    def test_names_are_case_insensitive(self) -> None:
        result = parse_cache_control("PUBLIC, Max-Age=10, S-MAXAGE=5, No-Store")
        assert result == CacheControl(
            max_age=10, s_maxage=5, no_store=True, public=True
        )

    def test_large_but_valid_delta_seconds(self) -> None:
        assert parse_cache_control("max-age=2147483647") == CacheControl(
            max_age=2147483647
        )

    def test_leading_zeros_are_accepted(self) -> None:
        assert parse_cache_control("max-age=007") == CacheControl(max_age=7)

    def test_result_is_order_independent(self) -> None:
        first = parse_cache_control("max-age=60, public, s-maxage=30")
        second = parse_cache_control("s-maxage=30, public, max-age=60")
        assert first == second

    def test_result_is_immutable(self) -> None:
        result = parse_cache_control("max-age=60")
        with pytest.raises(AttributeError):
            result.max_age = 1  # type: ignore[misc]

    def test_as_dict(self) -> None:
        result = parse_cache_control("public, max-age=60")
        assert result.as_dict() == {
            "max-age": 60,
            "s-maxage": None,
            "no-store": False,
            "private": False,
            "public": True,
        }

    def test_known_directives_constant(self) -> None:
        assert KNOWN_DIRECTIVES == (
            "max-age",
            "s-maxage",
            "no-store",
            "private",
            "public",
        )


class TestErrorPaths:
    @pytest.mark.parametrize(
        "header",
        [
            "max-age",
            "max-age=",
            "max-age=abc",
            "max-age=-1",
            "max-age=1.5",
            "max-age=+5",
            "max-age=1 2",
            "max-age=2147483648",
            "s-maxage",
            "s-maxage=",
            "s-maxage=ten",
            "s-maxage=-10",
        ],
    )
    def test_malformed_delta_seconds(self, header: str) -> None:
        with pytest.raises(CacheControlError):
            parse_cache_control(header)

    @pytest.mark.parametrize(
        "header",
        ["no-store=1", "private=1", "public=true", "no-store="],
    )
    def test_flag_directives_reject_arguments(self, header: str) -> None:
        with pytest.raises(CacheControlError):
            parse_cache_control(header)

    @pytest.mark.parametrize(
        "header",
        ["max-age=60,", ",max-age=60", "max-age=60,,public", " , "],
    )
    def test_empty_directive_segments(self, header: str) -> None:
        with pytest.raises(CacheControlError):
            parse_cache_control(header)

    @pytest.mark.parametrize(
        "header",
        ["must-revalidate", "no-cache", "immutable", "max-stale=5", "=60"],
    )
    def test_unsupported_directives(self, header: str) -> None:
        with pytest.raises(CacheControlError):
            parse_cache_control(header)

    @pytest.mark.parametrize(
        "header",
        ["max-age=60, max-age=30", "public, PUBLIC", "no-store, no-store"],
    )
    def test_duplicate_directives(self, header: str) -> None:
        with pytest.raises(CacheControlError):
            parse_cache_control(header)

    def test_non_string_header(self) -> None:
        with pytest.raises(CacheControlError):
            parse_cache_control(60)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        assert issubclass(CacheControlError, ValueError)

    def test_error_message_names_the_directive(self) -> None:
        with pytest.raises(CacheControlError, match="max-age"):
            parse_cache_control("max-age=abc")

    def test_error_message_names_unsupported_directive(self) -> None:
        with pytest.raises(CacheControlError, match="must-revalidate"):
            parse_cache_control("must-revalidate")

    def test_unicode_digits_are_rejected(self) -> None:
        with pytest.raises(CacheControlError):
            parse_cache_control("max-age=\u0661\u0662")


class TestHeaderList:
    def test_empty_list_yields_defaults(self) -> None:
        assert parse_cache_control_list([]) == CacheControl()

    def test_none_entries_are_skipped(self) -> None:
        assert parse_cache_control_list([None, "", "  "]) == CacheControl()

    def test_values_are_combined(self) -> None:
        result = parse_cache_control_list(["public", "max-age=60"])
        assert result == CacheControl(max_age=60, public=True)

    def test_duplicates_across_values_are_rejected(self) -> None:
        with pytest.raises(CacheControlError):
            parse_cache_control_list(["max-age=60", "max-age=30"])

    def test_malformed_value_in_list(self) -> None:
        with pytest.raises(CacheControlError):
            parse_cache_control_list(["public", "max-age=oops"])

    def test_bare_string_is_rejected(self) -> None:
        with pytest.raises(CacheControlError):
            parse_cache_control_list("public")  # type: ignore[arg-type]

    def test_non_string_entry_is_rejected(self) -> None:
        with pytest.raises(CacheControlError):
            parse_cache_control_list(["public", 1])  # type: ignore[list-item]

    def test_list_result_matches_single_header(self) -> None:
        assert parse_cache_control_list(["public", "max-age=60"]) == (
            parse_cache_control("public, max-age=60")
        )
