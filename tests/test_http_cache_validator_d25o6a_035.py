import unittest

from repo_ready.http_cache_validator_d25o6a_035 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

T = 1_700_000_000.0  # response and request time; Date header matches it
DATE = "Tue, 14 Nov 2023 22:13:20 GMT"


def run(
    response: dict,
    *,
    shared: bool = True,
    request: dict | None = None,
    age_seconds: float = 0,
):
    headers = {"Date": DATE}
    headers.update(response)
    return decide(
        request or {},
        headers,
        shared=shared,
        request_time=T,
        response_time=T,
        now=T + age_seconds,
    )


class TestParsing(unittest.TestCase):
    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-Age=60, No-Cache, S-MAXAGE=30, IMMUTABLE, Private")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)

    def test_all_named_directives_are_parsed(self) -> None:
        cc = parse_cache_control(
            "max-age=1, s-maxage=2, no-cache, no-store, stale-while-revalidate=3, "
            "immutable, public, must-revalidate"
        )
        self.assertEqual((cc.max_age, cc.s_maxage, cc.stale_while_revalidate), (1, 2, 3))
        self.assertTrue(cc.no_cache and cc.no_store and cc.immutable)
        self.assertTrue(cc.public and cc.must_revalidate)
        self.assertFalse(cc.private)

    def test_multiple_header_values_are_combined(self) -> None:
        cc = parse_cache_control(["max-age=10", "no-store"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_store)

    def test_absent_header_gives_empty_directives(self) -> None:
        cc = parse_cache_control(None)
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.malformed)

    def test_quoted_delta_seconds_are_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="120"').max_age, 120)
        self.assertEqual(parse_delta_seconds(' "7" '), 7)

    def test_quoted_string_with_comma_does_not_split(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age=5')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 5)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.has_malformed("max-age"))

    def test_non_integer_max_age_is_malformed(self) -> None:
        for value in ("1.5", "ten", "1e3", "0x10", "+5", "", '""'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertTrue(cc.has_malformed("max-age"))

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertTrue(cc.has_malformed("max-age"))

    def test_unicode_digits_are_malformed(self) -> None:
        self.assertIsNone(parse_delta_seconds("\u0661\u0662"))

    def test_conflicting_repeated_age_values_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.has_malformed("max-age"))

    def test_repeated_identical_age_values_are_fine(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertFalse(cc.malformed)

    def test_huge_value_clamps_to_two_to_the_31(self) -> None:
        self.assertEqual(MAX_DELTA_SECONDS, 2**31)
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31)
        self.assertEqual(parse_cache_control("max-age=2147483648").max_age, 2**31)
        self.assertEqual(parse_cache_control("max-age=2147483647").max_age, 2**31 - 1)

    def test_malformed_max_age_gives_stale_response(self) -> None:
        d = run({"Cache-Control": "max-age=-5"})
        self.assertEqual(d.freshness_lifetime, 0)
        self.assertEqual(d.action, REVALIDATE)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        d = run({"Cache-Control": "max-age=60"}, request={"Cache-Control": "max-age=x"})
        self.assertEqual(d.action, REVALIDATE)
        self.assertEqual(d.reason, "malformed request max-age")

    def test_malformed_age_header_counts_as_stale(self) -> None:
        d = run({"Cache-Control": "max-age=60", "Age": "-3"})
        self.assertEqual(d.current_age, 2**31)
        self.assertEqual(d.action, REVALIDATE)

    def test_unparseable_date_does_not_crash(self) -> None:
        d = decide(
            {},
            {"Date": "not a date", "Cache-Control": "max-age=60"},
            shared=True,
            request_time=T,
            response_time=T,
            now=T,
        )
        self.assertEqual(d.action, STORE_FRESH)

    def test_malformed_value_never_raises(self) -> None:
        for header in ("", ",,,", "=", "max-age==5", '"', "s-maxage=\"", "max-age=\u00e9"):
            with self.subTest(header=header):
                parse_cache_control(header)
                run({"Cache-Control": header})


class TestSMaxAgeOverride(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=30")
        self.assertEqual(freshness_lifetime(cc, shared=True), 30)
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_s_maxage_zero_overrides_positive_max_age(self) -> None:
        d = run({"Cache-Control": "max-age=600, s-maxage=0"}, shared=True)
        self.assertEqual(d.freshness_lifetime, 0)
        self.assertEqual(d.action, REVALIDATE)

    def test_private_cache_ignores_s_maxage(self) -> None:
        d = run({"Cache-Control": "max-age=600, s-maxage=0"}, shared=False)
        self.assertEqual(d.freshness_lifetime, 600)
        self.assertEqual(d.action, STORE_FRESH)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        d = run({"Cache-Control": "max-age=600, s-maxage=-1"}, shared=True)
        self.assertEqual(d.action, REVALIDATE)

    def test_malformed_s_maxage_is_ignored_by_private_cache(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)
        d = run({"Cache-Control": "max-age=600, s-maxage=abc"}, shared=False)
        self.assertEqual(d.action, STORE_FRESH)

    def test_quoted_s_maxage_is_honoured(self) -> None:
        d = run({"Cache-Control": 'max-age=600, s-maxage="20"'}, shared=True, age_seconds=30)
        self.assertEqual(d.freshness_lifetime, 20)
        self.assertEqual(d.action, REVALIDATE)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_bypasses_even_when_fresh(self) -> None:
        d = run({"Cache-Control": "no-store, max-age=600"})
        self.assertEqual(d.action, BYPASS)
        self.assertEqual(d.reason, "response no-store")

    def test_request_no_store_bypasses_even_when_response_is_fresh(self) -> None:
        d = run({"Cache-Control": "max-age=600"}, request={"Cache-Control": "NO-STORE"})
        self.assertEqual(d.action, BYPASS)

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        d = run(
            {"Cache-Control": "no-store, max-age=10, stale-while-revalidate=100"},
            age_seconds=20,
        )
        self.assertEqual(d.action, BYPASS)

    def test_no_store_beats_no_cache(self) -> None:
        d = run({"Cache-Control": "no-store, no-cache"})
        self.assertEqual(d.action, BYPASS)

    def test_no_store_in_private_cache_also_bypasses(self) -> None:
        d = run({"Cache-Control": "no-store, max-age=600"}, shared=False)
        self.assertEqual(d.action, BYPASS)


class TestStaleWhileRevalidate(unittest.TestCase):
    RESPONSE = {"Cache-Control": "max-age=10, stale-while-revalidate=30"}

    def test_fresh_inside_lifetime(self) -> None:
        self.assertEqual(run(self.RESPONSE, age_seconds=5).action, STORE_FRESH)

    def test_stale_inside_window_serves_stale(self) -> None:
        d = run(self.RESPONSE, age_seconds=20)
        self.assertEqual(d.action, SERVE_STALE)
        self.assertEqual(d.current_age, 20)

    def test_stale_at_window_end_revalidates(self) -> None:
        self.assertEqual(run(self.RESPONSE, age_seconds=40).action, REVALIDATE)

    def test_stale_beyond_window_revalidates(self) -> None:
        self.assertEqual(run(self.RESPONSE, age_seconds=500).action, REVALIDATE)

    def test_must_revalidate_disables_serving_stale(self) -> None:
        d = run(
            {"Cache-Control": "max-age=10, stale-while-revalidate=30, must-revalidate"},
            age_seconds=20,
        )
        self.assertEqual(d.action, REVALIDATE)

    def test_malformed_stale_while_revalidate_disables_serving_stale(self) -> None:
        d = run({"Cache-Control": "max-age=10, stale-while-revalidate=-2"}, age_seconds=12)
        self.assertEqual(d.action, REVALIDATE)

    def test_no_stale_window_without_directive(self) -> None:
        d = run({"Cache-Control": "max-age=10"}, age_seconds=12)
        self.assertEqual(d.action, REVALIDATE)

    def test_stale_while_revalidate_applies_to_private_cache(self) -> None:
        d = run(self.RESPONSE, shared=False, age_seconds=20)
        self.assertEqual(d.action, SERVE_STALE)


class TestSharedVersusPrivate(unittest.TestCase):
    def test_private_response_bypasses_shared_cache(self) -> None:
        d = run({"Cache-Control": "private, max-age=600"}, shared=True)
        self.assertEqual(d.action, BYPASS)
        self.assertEqual(d.reason, "private response in shared cache")

    def test_private_response_stored_by_private_cache(self) -> None:
        d = run({"Cache-Control": "private, max-age=600"}, shared=False)
        self.assertEqual(d.action, STORE_FRESH)

    def test_public_response_stored_by_shared_cache(self) -> None:
        d = run({"Cache-Control": "public, max-age=600"}, shared=True)
        self.assertEqual(d.action, STORE_FRESH)


class TestDecisions(unittest.TestCase):
    def test_no_cache_response_revalidates_even_when_fresh(self) -> None:
        d = run({"Cache-Control": "no-cache, max-age=600"})
        self.assertEqual(d.action, REVALIDATE)

    def test_request_no_cache_revalidates(self) -> None:
        d = run({"Cache-Control": "max-age=600"}, request={"Cache-Control": "no-cache"})
        self.assertEqual(d.action, REVALIDATE)

    def test_immutable_fresh_response_is_stored(self) -> None:
        d = run({"Cache-Control": "max-age=600, immutable"}, age_seconds=5)
        self.assertEqual(d.action, STORE_FRESH)
        self.assertEqual(d.reason, "fresh immutable response")

    def test_request_max_age_stricter_than_response_age_revalidates(self) -> None:
        d = run({"Cache-Control": "max-age=600"}, request={"Cache-Control": "max-age=5"}, age_seconds=10)
        self.assertEqual(d.action, REVALIDATE)

    def test_age_header_adds_to_current_age(self) -> None:
        d = run({"Cache-Control": "max-age=60", "Age": "50"})
        self.assertEqual(d.current_age, 50)
        self.assertEqual(d.action, STORE_FRESH)
        d = run({"Cache-Control": "max-age=60", "Age": "61"})
        self.assertEqual(d.action, REVALIDATE)

    def test_apparent_age_from_date_header(self) -> None:
        d = decide(
            {},
            {"Date": DATE, "Cache-Control": "max-age=60"},
            shared=True,
            request_time=T + 100,
            response_time=T + 100,
            now=T + 100,
        )
        self.assertEqual(d.current_age, 100)
        self.assertEqual(d.action, REVALIDATE)

    def test_no_explicit_lifetime_always_revalidates(self) -> None:
        d = run({"Cache-Control": "public"})
        self.assertEqual(d.freshness_lifetime, 0)
        self.assertEqual(d.action, REVALIDATE)

    def test_header_names_are_case_insensitive(self) -> None:
        d = decide(
            {"cache-control": "NO-STORE"},
            {"DATE": DATE, "CACHE-CONTROL": "max-age=60"},
            shared=True,
            request_time=T,
            response_time=T,
            now=T,
        )
        self.assertEqual(d.action, BYPASS)


if __name__ == "__main__":
    unittest.main()
