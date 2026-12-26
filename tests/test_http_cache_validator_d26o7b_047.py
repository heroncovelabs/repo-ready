import unittest

from repo_ready.http_cache_validator_d26o7b_047 import (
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
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC, Must-Revalidate"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                must_revalidate=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_field_lines_and_unknown_directives(self) -> None:
        cc = parse_cache_control(["public", "max-age=10, x-custom=1"])
        self.assertEqual(cc, CacheControl(max_age=10, public=True))

    def test_quoted_arguments(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="5"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.errors, ())

    def test_first_occurrence_wins_and_large_values_clamp(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20, s-maxage=99999999999")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_rejects_negative_and_non_integer_values(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "١٢"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertTrue(cc.has_error("max-age"))

    def test_missing_value_is_an_error(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.has_error("s-maxage"))
        self.assertTrue(cc.has_error("stale-while-revalidate"))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=-5", shared=False), 0)
        decision = decide("max-age=abc", age=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_for_shared_cache_only(self) -> None:
        header = "s-maxage=1.5, max-age=60"
        self.assertEqual(freshness_lifetime(header, shared=True), 0)
        self.assertEqual(freshness_lifetime(header, shared=False), 60)

    def test_malformed_stale_while_revalidate_disables_serving_stale(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=-3", age=11)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_other_directives_keep_valid_ones(self) -> None:
        cc = parse_cache_control("max-age=oops, public, s-maxage=30")
        self.assertTrue(cc.public)
        self.assertEqual(cc.s_maxage, 30)
        self.assertEqual(len(cc.errors), 1)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=300", shared=True), 300)
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=0", shared=True), 0)

    def test_private_cache_ignores_s_maxage(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=300", shared=False), 60)
        self.assertEqual(freshness_lifetime("s-maxage=300", shared=False), 0)

    def test_no_directive_means_zero(self) -> None:
        self.assertEqual(freshness_lifetime(None, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(now=150, request_time=100, response_time=100), 50)

    def test_uses_age_header_and_response_delay(self) -> None:
        age = current_age(
            now=110, request_time=98, response_time=100, date_value=100, age_value="30"
        )
        self.assertEqual(age, 30 + 2 + 10)

    def test_uses_apparent_age_from_date(self) -> None:
        age = current_age(now=100, request_time=100, response_time=100, date_value=40)
        self.assertEqual(age, 60)

    def test_malformed_age_header_is_ignored(self) -> None:
        for value in ("-10", "abc", "2.5", -10):
            with self.subTest(value=value):
                self.assertEqual(
                    current_age(now=105, request_time=100, response_time=100, age_value=value),
                    5,
                )


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))
        self.assertTrue(decision.is_fresh)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(header, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for header in (
            "no-store, max-age=600",
            "max-age=600, immutable, no-store",
            "no-store, no-cache, stale-while-revalidate=60",
        ):
            with self.subTest(header=header):
                self.assertEqual(decide(header, age=0).action, BYPASS)
                self.assertEqual(decide(header, age=0, shared=True).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        self.assertEqual(decide("max-age=600", age=0, request="No-Store").action, BYPASS)

    def test_private_response_bypasses_only_shared_cache(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", age=0).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600", age=0).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", age=0, request="no-cache").action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=600", age=30, request="max-age=10").action, REVALIDATE)
        self.assertEqual(decide("max-age=600", age=5, request="max-age=10").action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_reload(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(decide(header, age=5, request="max-age=0").action, STORE_FRESH)
        self.assertEqual(decide(header, age=5, request="no-cache").action, STORE_FRESH)
        self.assertEqual(decide(header, age=700).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=59).action, STORE_FRESH)
        self.assertEqual(decide(header, age=60).action, SERVE_STALE)
        self.assertEqual(decide(header, age=90).action, SERVE_STALE)
        self.assertEqual(decide(header, age=91).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        self.assertEqual(
            decide("max-age=60, must-revalidate, stale-while-revalidate=30", age=70).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=60, proxy-revalidate, stale-while-revalidate=30", age=70).action,
            SERVE_STALE,
        )
        self.assertEqual(
            decide(
                "max-age=60, proxy-revalidate, stale-while-revalidate=30", age=70, shared=True
            ).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("s-maxage=60, stale-while-revalidate=30", age=70, shared=True).action,
            REVALIDATE,
        )

    def test_accepts_parsed_cache_control(self) -> None:
        cc = parse_cache_control("max-age=5")
        self.assertEqual(decide(cc, age=1), decide("max-age=5", age=1))

    def test_decision_is_deterministic(self) -> None:
        args = ("public, max-age=60, stale-while-revalidate=30",)
        first = decide(*args, age=75, shared=True)
        self.assertEqual(first, decide(*args, age=75, shared=True))
        self.assertEqual(first.reason, "within stale-while-revalidate window")


if __name__ == "__main__":
    unittest.main()
