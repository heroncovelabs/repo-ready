import pytest

from repo_ready.url_query_canonicalizer_n23p1 import (
    VALUE_SAFE,
    canonicalize_query,
    canonicalize_url,
    normalize_percent_encoding,
)


class TestNormalizePercentEncoding:
    def test_decodes_unreserved_escapes(self) -> None:
        assert normalize_percent_encoding("%41%7a%2D%2e%5F%7E%30") == "Az-._~0"

    def test_uppercases_reserved_escapes(self) -> None:
        assert normalize_percent_encoding("a%2fb%3d%26") == "a%2Fb%3D%26"

    def test_encodes_space_and_non_ascii(self) -> None:
        assert normalize_percent_encoding("a bé") == "a%20b%C3%A9"

    def test_keeps_literal_sub_delims(self) -> None:
        assert normalize_percent_encoding("!$'()*+,;:@/?") == "!$'()*+,;:@/?"

    def test_equals_sign_depends_on_safe_set(self) -> None:
        assert normalize_percent_encoding("a=b") == "a%3Db"
        assert normalize_percent_encoding("a=b", VALUE_SAFE) == "a=b"

    def test_encodes_hash_and_ampersand(self) -> None:
        assert normalize_percent_encoding("a#b&c") == "a%23b%26c"

    def test_empty_component(self) -> None:
        assert normalize_percent_encoding("") == ""

    @pytest.mark.parametrize("component", ["%", "%4", "a%zz", "%g0", "100%"])
    def test_rejects_malformed_escapes(self, component: str) -> None:
        with pytest.raises(ValueError, match="malformed percent-escape"):
            normalize_percent_encoding(component)


class TestCanonicalizeQuery:
    def test_sorts_parameters_by_key(self) -> None:
        assert canonicalize_query("b=2&a=1&c=3") == "a=1&b=2&c=3"

    def test_duplicate_keys_sorted_by_value(self) -> None:
        assert canonicalize_query("a=2&a=10&a=1") == "a=1&a=10&a=2"

    def test_normalizes_before_sorting(self) -> None:
        # "%62" decodes to "b", so it must sort as "b", not as "%".
        assert canonicalize_query("%62=2&a=1") == "a=1&b=2"

    def test_drops_empty_segments(self) -> None:
        assert canonicalize_query("&&a=1&&b=2&") == "a=1&b=2"

    def test_keeps_flag_and_empty_value_distinct(self) -> None:
        assert canonicalize_query("a=&a") == "a&a="

    def test_value_keeps_additional_equals(self) -> None:
        assert canonicalize_query("token=a=b=") == "token=a=b="

    def test_plus_is_preserved(self) -> None:
        assert canonicalize_query("q=a+b&q=a%20b") == "q=a%20b&q=a+b"

    def test_empty_query(self) -> None:
        assert canonicalize_query("") == ""
        assert canonicalize_query("&") == ""

    def test_idempotent(self) -> None:
        once = canonicalize_query("z=%7e&y=café&x=a%2fb&x")
        assert once == "x&x=a%2Fb&y=caf%C3%A9&z=~"
        assert canonicalize_query(once) == once

    def test_deterministic_regardless_of_input_order(self) -> None:
        assert canonicalize_query("c=3&a=1&b=2") == canonicalize_query("b=2&c=3&a=1")

    def test_rejects_malformed_escape(self) -> None:
        with pytest.raises(ValueError):
            canonicalize_query("a=%2")

    def test_rejects_control_characters(self) -> None:
        with pytest.raises(ValueError, match="control character"):
            canonicalize_query("a=1\n")

    @pytest.mark.parametrize("bad", [None, 1, b"a=1", ["a=1"]])
    def test_rejects_non_string(self, bad: object) -> None:
        with pytest.raises(TypeError, match="query must be a str"):
            canonicalize_query(bad)  # type: ignore[arg-type]


class TestCanonicalizeUrl:
    def test_canonicalizes_query_of_full_url(self) -> None:
        url = "https://example.com/path?b=2&a=%7euser"
        assert canonicalize_url(url) == "https://example.com/path?a=~user&b=2"

    def test_strips_empty_fragment(self) -> None:
        assert canonicalize_url("https://example.com/?b=1&a=2#") == "https://example.com/?a=2&b=1"

    def test_keeps_non_empty_fragment(self) -> None:
        assert canonicalize_url("https://example.com/?b=1&a=2#Top") == (
            "https://example.com/?a=2&b=1#Top"
        )

    def test_drops_bare_question_mark(self) -> None:
        assert canonicalize_url("https://example.com/p?#") == "https://example.com/p"

    def test_url_without_query(self) -> None:
        assert canonicalize_url("https://example.com/p") == "https://example.com/p"

    def test_leaves_path_and_authority_untouched(self) -> None:
        url = "http://User@Example.COM:8080/A%2fB?x=1"
        assert canonicalize_url(url) == url

    def test_relative_reference(self) -> None:
        assert canonicalize_url("/search?q=x&lang=en#") == "/search?lang=en&q=x"

    def test_empty_url(self) -> None:
        assert canonicalize_url("") == ""

    def test_rejects_malformed_escape_in_query(self) -> None:
        with pytest.raises(ValueError, match="malformed percent-escape"):
            canonicalize_url("https://example.com/?a=%G1")

    def test_rejects_invalid_ipv6_authority(self) -> None:
        with pytest.raises(ValueError):
            canonicalize_url("http://[::1/?a=1")

    def test_rejects_control_characters(self) -> None:
        with pytest.raises(ValueError, match="control character"):
            canonicalize_url("https://example.com/\t?a=1")

    def test_rejects_non_string(self) -> None:
        with pytest.raises(TypeError, match="url must be a str"):
            canonicalize_url(b"https://example.com")  # type: ignore[arg-type]
