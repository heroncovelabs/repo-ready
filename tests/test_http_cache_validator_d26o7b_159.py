import unittest

from repo_ready.http_cache_validator_d26o7b_159 import (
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
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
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
                immutable=True,
                private=True,
                public=True,
                must_revalidate=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_value_and_unknown_directive(self) -> None:
        cc = parse_cache_control('max-age="300", x-custom=1, community="UCI"')
        self.assertEqual(cc, CacheControl(max_age=300))

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_large_value_is_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc, public"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_value_is_rejected(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertEqual(cc.invalid, ("max-age", "s-maxage"))

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        cc = parse_cache_control("max-age=ten")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(decide(cc, age=0, shared=False).action, REVALIDATE)

    def test_malformed_s_maxage_does_not_fall_back_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for bad in ("-3", "1e3", "abc", -3, True, 1.5):
            with self.subTest(age=bad):
                self.assertEqual(
                    current_age(request_time=0, response_time=0, now=10, age_value=bad),
                    10,
                )


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(decide(cc, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=120, shared=False).action, REVALIDATE)

    def test_no_directives_means_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=100, response_time=102, now=150, date_value=95, age_value="10"
        )
        # corrected_initial_age = max(102 - 95, 10 + 2) = 12; resident = 48
        self.assertEqual(age, 60)

    def test_apparent_age_dominates_and_clock_skew_is_clamped(self) -> None:
        self.assertEqual(
            current_age(request_time=0, response_time=0, now=5, date_value=-30), 35
        )
        self.assertEqual(
            current_age(request_time=0, response_time=0, now=5, date_value=40), 5
        )


class TestDecide(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control("no-store, max-age=600, stale-while-revalidate=60")
        decision = decide(cc, age=0, shared=False)
        self.assertEqual(decision.action, BYPASS)
        self.assertEqual(decision.reason, "no-store")

    def test_request_no_store_takes_precedence_over_no_cache(self) -> None:
        response = parse_cache_control("max-age=600, no-cache")
        request = parse_cache_control("no-store")
        self.assertEqual(decide(response, request, age=0, shared=True).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(cc, age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        fresh = parse_cache_control("max-age=600")
        self.assertEqual(
            decide(parse_cache_control("no-cache, max-age=600"), age=0, shared=False).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide(fresh, parse_cache_control("No-Cache"), age=0, shared=False).action,
            REVALIDATE,
        )

    def test_fresh_and_stale_boundaries(self) -> None:
        cc = parse_cache_control("max-age=60")
        decision = decide(cc, age=59, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 59))
        self.assertEqual(decide(cc, age=60, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=90, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=91, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100, stale-while-revalidate=20")
        self.assertEqual(decide(cc, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=110, shared=False).action, REVALIDATE)

    def test_must_revalidate_disables_serve_stale(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(cc, age=70, shared=False).action, REVALIDATE)

    def test_request_max_age_and_immutable(self) -> None:
        request = parse_cache_control("max-age=0")
        mutable = parse_cache_control("max-age=600")
        immutable = parse_cache_control("max-age=600, immutable")
        self.assertEqual(decide(mutable, request, age=5, shared=False).action, REVALIDATE)
        self.assertEqual(decide(immutable, request, age=5, shared=False).action, STORE_FRESH)

    def test_decisions_are_deterministic(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(
            decide(cc, age=75, shared=True), decide(cc, age=75, shared=True)
        )


if __name__ == "__main__":
    unittest.main()
