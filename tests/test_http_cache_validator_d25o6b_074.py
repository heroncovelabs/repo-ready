import unittest

from repo_ready.http_cache_validator_d25o6b_074 import (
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

NO_REQUEST = CacheControl()


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, Stale-While-Revalidate=30, "
            "IMMUTABLE, No-Cache, NO-STORE, Private"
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

    def test_quoted_arguments_and_unknown_directives(self) -> None:
        cc = parse_cache_control(
            'private="Set-Cookie, X-Token", max-age="10", x-custom=1'
        )
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedDirectives(unittest.TestCase):
    def test_malformed_values_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_missing_or_empty_argument_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").malformed, ("max-age",))
        self.assertEqual(parse_cache_control("max-age=").malformed, ("max-age",))
        self.assertEqual(
            parse_cache_control("max-age=10 junk").malformed, ("max-age",)
        )

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        for bad in (None, "", "-5", "+5", "1e3", "3.0", '"', "ten"):
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        response = parse_cache_control("max-age=-10")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        decision = decide(NO_REQUEST, response, 0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_makes_shared_cache_stale(self) -> None:
        response = parse_cache_control("max-age=600, s-maxage=oops")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 600)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        request = parse_cache_control("max-age=-1")
        response = parse_cache_control("max-age=600")
        decision = decide(request, response, 10, shared=False)
        self.assertEqual(decision.action, REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        shared = decide(NO_REQUEST, response, 120, shared=True)
        private = decide(NO_REQUEST, response, 120, shared=False)
        self.assertEqual(shared.action, STORE_FRESH)
        self.assertEqual(shared.freshness_lifetime, 300)
        self.assertEqual(private.action, REVALIDATE)
        self.assertEqual(private.freshness_lifetime, 60)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(response_time=1000, now=1030), 30)

    def test_age_header_and_response_delay(self) -> None:
        age = current_age(
            request_time=998,
            response_time=1000,
            date=995,
            age_header="10",
            now=1020,
        )
        # corrected_initial_age = max(5, 10 + 2) = 12; resident = 20
        self.assertEqual(age, 32)

    def test_apparent_age_wins_when_larger(self) -> None:
        age = current_age(response_time=1000, date=900, age_header="5", now=1000)
        self.assertEqual(age, 100)

    def test_invalid_age_header_is_ignored(self) -> None:
        for header in ("-5", "abc", "1.5", ""):
            self.assertEqual(
                current_age(response_time=1000, age_header=header, now=1010),
                10,
                header,
            )

    def test_list_age_header_uses_first_member(self) -> None:
        age = current_age(response_time=1000, age_header="7, 100", now=1000)
        self.assertEqual(age, 7)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        response = parse_cache_control("max-age=100")
        decision = decide(NO_REQUEST, response, 50, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 100)
        self.assertEqual(decision.current_age, 50)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        response = parse_cache_control("max-age=100")
        decision = decide(NO_REQUEST, response, 100, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_response_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, max-age=600, immutable, stale-while-revalidate=60, no-cache"
        )
        for shared in (True, False):
            decision = decide(NO_REQUEST, response, 0, shared=shared)
            self.assertEqual(decision.action, BYPASS)

    def test_request_no_store_takes_precedence(self) -> None:
        request = parse_cache_control("no-store")
        response = parse_cache_control("max-age=600, immutable")
        self.assertEqual(decide(request, response, 0, shared=False).action, BYPASS)

    def test_private_response_in_shared_cache(self) -> None:
        response = parse_cache_control("private, max-age=600")
        self.assertEqual(decide(NO_REQUEST, response, 0, shared=True).action, BYPASS)
        self.assertEqual(
            decide(NO_REQUEST, response, 0, shared=False).action, STORE_FRESH
        )

    def test_public_response_in_shared_cache(self) -> None:
        response = parse_cache_control("public, max-age=600")
        self.assertEqual(
            decide(NO_REQUEST, response, 0, shared=True).action, STORE_FRESH
        )

    def test_response_no_cache_forces_revalidation(self) -> None:
        response = parse_cache_control("no-cache, max-age=600, immutable")
        self.assertEqual(
            decide(NO_REQUEST, response, 0, shared=False).action, REVALIDATE
        )

    def test_request_no_cache_and_max_age(self) -> None:
        response = parse_cache_control("max-age=600")
        no_cache = parse_cache_control("no-cache")
        max_age = parse_cache_control("max-age=10")
        self.assertEqual(decide(no_cache, response, 5, shared=False).action, REVALIDATE)
        self.assertEqual(decide(max_age, response, 20, shared=False).action, REVALIDATE)
        self.assertEqual(decide(max_age, response, 5, shared=False).action, STORE_FRESH)

    def test_immutable_skips_client_revalidation_while_fresh(self) -> None:
        response = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(request, response, 5, shared=False).action, STORE_FRESH)
        self.assertEqual(
            decide(request, response, 700, shared=False).action, REVALIDATE
        )

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(
            decide(NO_REQUEST, response, 70, shared=False).action, SERVE_STALE
        )
        self.assertEqual(
            decide(NO_REQUEST, response, 90, shared=False).action, SERVE_STALE
        )
        self.assertEqual(
            decide(NO_REQUEST, response, 91, shared=False).action, REVALIDATE
        )

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        response = parse_cache_control(
            "max-age=10, s-maxage=100, stale-while-revalidate=20"
        )
        self.assertEqual(
            decide(NO_REQUEST, response, 110, shared=True).action, SERVE_STALE
        )
        self.assertEqual(
            decide(NO_REQUEST, response, 110, shared=False).action, REVALIDATE
        )

    def test_stale_while_revalidate_respects_request_no_cache(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(request, response, 70, shared=False).action, REVALIDATE)

    def test_malformed_stale_while_revalidate_does_not_serve_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=-5")
        self.assertEqual(
            decide(NO_REQUEST, response, 61, shared=False).action, REVALIDATE
        )

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide(NO_REQUEST, response, 70, shared=True)
        self.assertEqual(first, decide(NO_REQUEST, response, 70, shared=True))
        self.assertEqual(first.reason, "within stale-while-revalidate window")


if __name__ == "__main__":
    unittest.main()
