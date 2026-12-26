import unittest

from repo_ready.http_cache_validator_d26o7c_086 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)

EMPTY = CacheControl()


class TestParseCacheControl(unittest.TestCase):
    def test_none_and_empty_yield_no_directives(self) -> None:
        self.assertEqual(parse_cache_control(None), EMPTY)
        self.assertEqual(parse_cache_control(""), EMPTY)
        self.assertEqual(parse_cache_control(" , ,"), EMPTY)

    def test_all_known_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, stale-while-revalidate=30, no-cache, "
            "no-store, must-revalidate, immutable, private"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)
        self.assertEqual(cc.malformed, ())

    def test_public_directive(self) -> None:
        self.assertTrue(parse_cache_control("public").public)

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=5, S-MaxAge=9, NO-Store, Public, IMMUTABLE")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 9)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)

    def test_quoted_delta_seconds_are_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="42"').max_age, 42)

    def test_no_cache_and_private_with_field_list(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie", private="Authorization"')
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, extension"), EMPTY)

    def test_first_valid_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=1, max-age=9").max_age, 1)

    def test_zero_is_valid(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(123)  # type: ignore[arg-type]


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed_and_ignored(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age=-1",))

    def test_non_integer_values_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=1.5, s-maxage=abc, stale-while-revalidate=2x")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(len(cc.malformed), 3)

    def test_missing_or_empty_argument_is_malformed(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=, max-age=\"\"")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(len(cc.malformed), 3)

    def test_malformed_duplicate_does_not_override_valid_value(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=-5")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ("max-age=-5",))

    def test_parse_age_accepts_non_negative_integers(self) -> None:
        self.assertEqual(parse_age("0"), 0)
        self.assertEqual(parse_age(" 300 "), 300)
        self.assertIsNone(parse_age(None))

    def test_parse_age_rejects_negative_and_non_integer(self) -> None:
        for bad in ("-1", "1.5", "", "   ", "ten", "+3", "1e3"):
            with self.subTest(bad=bad):
                self.assertIsNone(parse_age(bad))

    def test_parse_age_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_age(5)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_max_age_used_when_no_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)

    def test_s_maxage_ignored_for_private_cache(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_s_maxage_alone_for_private_cache_gives_zero(self) -> None:
        cc = parse_cache_control("s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(EMPTY, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_fresh_response_age_is_resident_time(self) -> None:
        age = current_age(response_time=1000, request_time=1000, now=1030, date=1000)
        self.assertEqual(age, 30)

    def test_age_header_counts_toward_age(self) -> None:
        age = current_age(
            response_time=1000, request_time=1000, now=1000, date=1000, age_header=25
        )
        self.assertEqual(age, 25)

    def test_apparent_age_wins_when_date_is_old(self) -> None:
        age = current_age(
            response_time=1000, request_time=1000, now=1000, date=900, age_header=10
        )
        self.assertEqual(age, 100)

    def test_response_delay_is_added_to_age_value(self) -> None:
        age = current_age(
            response_time=1010, request_time=1000, now=1010, date=1010, age_header=5
        )
        self.assertEqual(age, 15)

    def test_missing_date_defaults_to_response_time(self) -> None:
        self.assertEqual(
            current_age(response_time=500, request_time=500, now=520), 20
        )

    def test_clock_skew_never_gives_negative_age(self) -> None:
        self.assertEqual(
            current_age(response_time=1000, request_time=1000, now=900, date=1100), 0
        )


class TestDecideCacheAction(unittest.TestCase):
    def decide(self, response: str, *, shared: bool = True, age: float = 0,
               request: str = "") -> str:
        return decide_cache_action(
            parse_cache_control(request),
            parse_cache_control(response),
            shared=shared,
            current_age=age,
        )

    def test_fresh_response_is_stored(self) -> None:
        self.assertEqual(self.decide("max-age=60", age=10), STORE_FRESH)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(self.decide("max-age=60", age=60), REVALIDATE)

    def test_no_lifetime_revalidates(self) -> None:
        self.assertEqual(self.decide("", age=0), REVALIDATE)

    def test_s_maxage_override_for_shared_cache(self) -> None:
        # Fresh for a private cache, but stale for a shared cache.
        response = "max-age=100, s-maxage=10"
        self.assertEqual(self.decide(response, shared=False, age=50), STORE_FRESH)
        self.assertEqual(self.decide(response, shared=True, age=50), REVALIDATE)

    def test_no_store_precedence_over_freshness(self) -> None:
        self.assertEqual(self.decide("max-age=600, no-store", age=0), BYPASS)

    def test_no_store_in_request_bypasses(self) -> None:
        self.assertEqual(self.decide("max-age=600", request="no-store"), BYPASS)

    def test_no_store_precedence_over_stale_while_revalidate(self) -> None:
        response = "max-age=1, stale-while-revalidate=100, no-store"
        self.assertEqual(self.decide(response, age=5), BYPASS)

    def test_shared_cache_bypasses_private_response(self) -> None:
        self.assertEqual(self.decide("max-age=60, private", shared=True), BYPASS)

    def test_private_cache_stores_private_response(self) -> None:
        self.assertEqual(self.decide("max-age=60, private", shared=False), STORE_FRESH)

    def test_no_cache_forces_revalidation_even_when_fresh(self) -> None:
        self.assertEqual(self.decide("max-age=60, no-cache", age=1), REVALIDATE)
        self.assertEqual(self.decide("max-age=60", request="no-cache", age=1), REVALIDATE)

    def test_stale_while_revalidate_serves_stale_within_window(self) -> None:
        response = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(self.decide(response, age=10), SERVE_STALE)
        self.assertEqual(self.decide(response, age=40), SERVE_STALE)

    def test_stale_while_revalidate_window_expires(self) -> None:
        response = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(self.decide(response, age=41), REVALIDATE)

    def test_must_revalidate_disables_stale_serving(self) -> None:
        response = "max-age=10, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(self.decide(response, age=20), REVALIDATE)

    def test_zero_stale_while_revalidate_does_not_serve_stale(self) -> None:
        response = "max-age=10, stale-while-revalidate=0"
        self.assertEqual(self.decide(response, age=10), REVALIDATE)

    def test_request_max_age_caps_acceptable_age(self) -> None:
        self.assertEqual(self.decide("max-age=600", request="max-age=5", age=10), REVALIDATE)
        self.assertEqual(self.decide("max-age=600", request="max-age=5", age=3), STORE_FRESH)

    def test_request_max_age_blocks_stale_while_revalidate(self) -> None:
        response = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(self.decide(response, request="max-age=12", age=15), REVALIDATE)

    def test_malformed_max_age_is_treated_as_no_lifetime(self) -> None:
        self.assertEqual(self.decide("max-age=-1", age=0), REVALIDATE)

    def test_actions_are_deterministic(self) -> None:
        results = {self.decide("max-age=10, stale-while-revalidate=5", age=12) for _ in range(5)}
        self.assertEqual(results, {SERVE_STALE})


if __name__ == "__main__":
    unittest.main()
