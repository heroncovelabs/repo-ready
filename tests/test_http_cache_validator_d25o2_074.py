import unittest

from repo_ready.http_cache_validator_d25o2_074 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_unknown_directives(self) -> None:
        cc = parse_cache_control('max-age="300", no-cache="Set-Cookie, Foo", x-ext=1')
        self.assertEqual(cc.max_age, 300)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=20").max_age, 10)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_value_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age, public").malformed, ("max-age",))
        self.assertEqual(parse_cache_control("max-age=").malformed, ("max-age",))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('max-age="', "==,=", "max-age=1e3", '"\\', "max-age = +7"):
            self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds('"7"'), 7)
        for value in (None, "", "-1", "1.0", "0x10", "ten"):
            self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide("max-age=-1", age=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertIn("malformed response directive: max-age", decision.reasons)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide("max-age=60", age=10, request_header="max-age=oops")
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertIn("malformed request directive: max-age", decision.reasons)

    def test_malformed_stale_while_revalidate_gives_no_window(self) -> None:
        self.assertEqual(decide("max-age=10, stale-while-revalidate=-3", age=11).action, REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_s_maxage_is_stale_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_explicit_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        # apparent_age = 5, corrected_age_value = 10 + 2, resident_time = 30
        age = current_age(date_value=95, request_time=98, response_time=100, now=130, age_value=10)
        self.assertEqual(age, 42)

    def test_clock_skew_does_not_go_negative(self) -> None:
        age = current_age(date_value=200, request_time=100, response_time=100, now=100)
        self.assertEqual(age, 0)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            current_age(date_value=0, request_time=0, response_time=0, now=0, age_value=-1)
        with self.assertRaises(ValueError):
            current_age(date_value=0, request_time=5, response_time=0, now=10)
        with self.assertRaises(TypeError):
            current_age(date_value=0, request_time=0, response_time=0, now=0, age_value=1.5)  # type: ignore[arg-type]


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide("max-age=60", age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_s_maxage_override_changes_action_for_shared_cache(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(header, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, age=120, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, public, immutable, stale-while-revalidate=60"
        self.assertEqual(decide(header, age=0).action, BYPASS)
        self.assertEqual(decide(header, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("max-age=600", age=0, request_header="NO-STORE").action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", age=0).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", age=0, request_header="no-cache").action, REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(decide("max-age=600", age=30, request_header="max-age=10").action, REVALIDATE)
        self.assertEqual(decide("max-age=600", age=5, request_header="max-age=10").action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(decide(header, age=10, request_header="no-cache").action, STORE_FRESH)
        self.assertEqual(decide(header, age=600, request_header="no-cache").action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=59).action, STORE_FRESH)
        self.assertEqual(decide(header, age=60).action, SERVE_STALE)
        self.assertEqual(decide(header, age=89).action, SERVE_STALE)
        self.assertEqual(decide(header, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_uses_s_maxage_for_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(header, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(header, age=110, shared=False).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        header = "Max-Age=60, Stale-While-Revalidate=30"
        self.assertEqual(decide(header, age=70), decide(header, age=70))

    def test_invalid_age_raises(self) -> None:
        with self.assertRaises(ValueError):
            decide("max-age=60", age=-1)
        with self.assertRaises(TypeError):
            decide("max-age=60", age="5")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
