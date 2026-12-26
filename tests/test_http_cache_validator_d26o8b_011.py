import unittest

from repo_ready.http_cache_validator_d26o8b_011 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    CacheDirectives,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_basic_directives(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=120, must-revalidate, immutable")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.immutable)
        self.assertEqual(cc.malformed, ())

    def test_case_insensitive_names(self) -> None:
        cc = parse_cache_control("MAX-AGE=5, No-Store, PRIVATE, Public, No-Cache")
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.no_cache)

    def test_stale_while_revalidate_parsed(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_no_cache_with_quoted_field_names(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age=3')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.malformed, ())

    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheDirectives())
        self.assertEqual(parse_cache_control(""), CacheDirectives())
        self.assertEqual(parse_cache_control("  , ,"), CacheDirectives())

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("foo=bar, max-age=1, stale-if-error=5")
        self.assertEqual(cc.max_age, 1)
        self.assertEqual(cc.malformed, ())

    def test_malformed_negative_and_non_integer_seconds(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(len(cc.malformed), 3)

    def test_malformed_empty_and_missing_value(self) -> None:
        cc = parse_cache_control("max-age=, s-maxage, max-age=\"\"")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(len(cc.malformed), 3)

    def test_conflicting_duplicate_seconds_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(len(cc.malformed), 1)

    def test_matching_duplicate_seconds_are_fine(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_quoted_seconds_value(self) -> None:
        cc = parse_cache_control('max-age="42"')
        self.assertEqual(cc.max_age, 42)


class TestParseHelpers(unittest.TestCase):
    def test_parse_delta_seconds_valid(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 15 "), 15)
        self.assertEqual(parse_delta_seconds(7), 7)

    def test_parse_delta_seconds_invalid(self) -> None:
        for bad in ["-1", "+3", "1.0", "", "abc", "1e3", None, True, -4, 2.5]:
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_parse_age_header_invalid_is_zero(self) -> None:
        self.assertEqual(parse_age_header("-30"), 0)
        self.assertEqual(parse_age_header("soon"), 0)
        self.assertEqual(parse_age_header(None), 0)
        self.assertEqual(parse_age_header("12"), 12)


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_prefers_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)

    def test_private_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_zero_overrides_max_age(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control(None)
        self.assertEqual(freshness_lifetime(cc, date=100, expires=160), 60)
        self.assertEqual(freshness_lifetime(cc, date=200, expires=160), 0)

    def test_no_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control(None)), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_added(self) -> None:
        self.assertEqual(current_age(response_time=100, now=130), 30)

    def test_age_header_used(self) -> None:
        self.assertEqual(current_age("50", response_time=100, now=110), 60)

    def test_invalid_age_header_ignored(self) -> None:
        self.assertEqual(current_age("-5", response_time=100, now=110), 10)
        self.assertEqual(current_age("junk", response_time=100, now=110), 10)

    def test_apparent_age_from_date(self) -> None:
        self.assertEqual(
            current_age(date=90, response_time=100, now=100), 10
        )

    def test_clock_skew_never_negative(self) -> None:
        self.assertEqual(current_age(date=200, response_time=100, now=50), 0)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_is_stored(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=60", age=10), ACTION_STORE_FRESH
        )

    def test_s_maxage_override_for_shared_cache(self) -> None:
        header = "max-age=5, s-maxage=100"
        self.assertEqual(decide_cache_action(header, age=50), ACTION_STORE_FRESH)
        self.assertEqual(
            decide_cache_action(header, age=50, shared=False), ACTION_REVALIDATE
        )

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide_cache_action(header, age=1), ACTION_BYPASS)
        self.assertEqual(
            decide_cache_action(header, age=1, shared=False), ACTION_STORE_FRESH
        )

    def test_no_store_precedence_over_freshness(self) -> None:
        self.assertEqual(
            decide_cache_action("no-store, max-age=600", age=0), ACTION_BYPASS
        )
        self.assertEqual(
            decide_cache_action("max-age=600", "no-store", age=0), ACTION_BYPASS
        )
        self.assertEqual(
            decide_cache_action("no-store, no-cache", age=0), ACTION_BYPASS
        )
        self.assertEqual(
            decide_cache_action("no-store", "max-age=600", shared=False, age=0),
            ACTION_BYPASS,
        )

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(
            decide_cache_action("no-cache, max-age=600", age=0), ACTION_REVALIDATE
        )
        self.assertEqual(
            decide_cache_action("max-age=600", "no-cache", age=0), ACTION_REVALIDATE
        )

    def test_stale_without_swr_revalidates(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=10", age=10), ACTION_REVALIDATE
        )

    def test_stale_while_revalidate_serves_stale_within_window(self) -> None:
        header = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, age=11), ACTION_SERVE_STALE)
        self.assertEqual(decide_cache_action(header, age=40), ACTION_SERVE_STALE)
        self.assertEqual(decide_cache_action(header, age=41), ACTION_REVALIDATE)

    def test_request_max_age_limits_freshness(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=600", "max-age=5", age=6),
            ACTION_REVALIDATE,
        )
        self.assertEqual(
            decide_cache_action("max-age=600", "max-age=5", age=4),
            ACTION_STORE_FRESH,
        )

    def test_malformed_headers_do_not_crash(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=-1", age=0), ACTION_REVALIDATE
        )
        self.assertEqual(
            decide_cache_action("max-age=abc, s-maxage=1.5", age=0),
            ACTION_REVALIDATE,
        )
        self.assertEqual(decide_cache_action(None, age=0), ACTION_REVALIDATE)

    def test_expires_drives_decision_without_max_age(self) -> None:
        self.assertEqual(
            decide_cache_action(None, age=10, date=0, expires=60),
            ACTION_STORE_FRESH,
        )


if __name__ == "__main__":
    unittest.main()
