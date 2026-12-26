import unittest

from repo_ready.http_cache_validator_d26o8b_159 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_all_directives_case_insensitive(self) -> None:
        parsed = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public, Must-Revalidate"
        )
        self.assertEqual(
            parsed,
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

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_argument_and_quoted_commas(self) -> None:
        parsed = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(parsed.private)
        self.assertEqual(parsed.max_age, 10)
        self.assertEqual(parsed.malformed, ())

    def test_first_occurrence_wins_and_unknown_ignored(self) -> None:
        parsed = parse_cache_control("max-age=5, max-age=50, community=UCI")
        self.assertEqual(parsed.max_age, 5)

    def test_large_value_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedDirectives(unittest.TestCase):
    def test_invalid_delta_seconds(self) -> None:
        for value in ["-1", "1.5", "abc", "", "١٢", None, '"', "1 0"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_directives_recorded_not_raised(self) -> None:
        parsed = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate, max-age=x")
        self.assertIsNone(parsed.max_age)
        self.assertIsNone(parsed.s_maxage)
        self.assertIsNone(parsed.stale_while_revalidate)
        self.assertEqual(parsed.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_is_stale(self) -> None:
        decision = decide_cache_action("max-age=abc", shared=False, age=0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_only_affects_shared_cache(self) -> None:
        header = "max-age=60, s-maxage=-1"
        self.assertEqual(decide_cache_action(header, shared=False, age=10).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(header, shared=True, age=10).action, REVALIDATE)

    def test_malformed_stale_while_revalidate_ignored(self) -> None:
        decision = decide_cache_action("max-age=10, stale-while-revalidate=soon", shared=False, age=12)
        self.assertEqual(decision.action, REVALIDATE)

    def test_invalid_age_header_ignored(self) -> None:
        age = current_age(request_time=100, response_time=100, now=110, age_header="-30")
        self.assertEqual(age, 10)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        # apparent_age = 3, corrected_age_value = 10 + 2, resident_time = 20.
        age = current_age(request_time=98, response_time=100, now=120, date=97, age_header="10")
        self.assertEqual(age, 32)

    def test_apparent_age_dominates_and_clock_skew_clamped(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=100, date=60), 40)
        self.assertEqual(current_age(request_time=100, response_time=100, now=105, date=200), 5)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache_only(self) -> None:
        parsed = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(parsed, shared=True), 600)
        self.assertEqual(freshness_lifetime(parsed, shared=False), 60)

    def test_expires_fallback(self) -> None:
        parsed = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(parsed, shared=True, date=1000, expires=1300), 300)
        self.assertEqual(freshness_lifetime(parsed, shared=True, date=1000, expires=900), 0)
        self.assertEqual(freshness_lifetime(parsed, shared=True), 0)


class TestDecideCacheAction(unittest.TestCase):
    def test_s_maxage_override_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        shared = decide_cache_action(header, shared=True, age=120)
        private = decide_cache_action(header, shared=False, age=120)
        self.assertEqual((shared.action, shared.freshness_lifetime), (STORE_FRESH, 600))
        self.assertEqual((private.action, private.freshness_lifetime), (REVALIDATE, 60))

    def test_no_store_takes_precedence(self) -> None:
        headers = [
            "max-age=600, no-store, immutable, public",
            "no-cache, NO-STORE, stale-while-revalidate=60",
        ]
        for header in headers:
            for shared in (True, False):
                with self.subTest(header=header, shared=shared):
                    decision = decide_cache_action(header, shared=shared, age=0)
                    self.assertEqual(decision.action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide_cache_action("max-age=600", "no-store", shared=False, age=0)
        self.assertEqual(decision.action, BYPASS)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(header, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(header, shared=True, age=90).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(header, shared=False, age=91).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_must_revalidate_and_s_maxage(self) -> None:
        swr = "stale-while-revalidate=30"
        decision = decide_cache_action(f"max-age=60, must-revalidate, {swr}", shared=False, age=70)
        self.assertEqual(decision.action, REVALIDATE)
        decision = decide_cache_action(f"s-maxage=60, {swr}", shared=True, age=70)
        self.assertEqual(decision.action, REVALIDATE)
        decision = decide_cache_action(f"max-age=60, s-maxage=10, {swr}", shared=False, age=70)
        self.assertEqual(decision.action, SERVE_STALE)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide_cache_action("private, max-age=60", shared=True, age=0).action, BYPASS)
        self.assertEqual(decide_cache_action("private, max-age=60", shared=False, age=0).action, STORE_FRESH)

    def test_authorized_request_needs_public_in_shared_cache(self) -> None:
        def action(header: str) -> str:
            return decide_cache_action(header, shared=True, age=0, authorization=True).action

        self.assertEqual(action("max-age=60"), BYPASS)
        self.assertEqual(action("public, max-age=60"), STORE_FRESH)
        self.assertEqual(action("s-maxage=60"), STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide_cache_action("no-cache, max-age=600", shared=False, age=0).action, REVALIDATE)
        self.assertEqual(decide_cache_action("max-age=600", "No-Cache", shared=False, age=0).action, REVALIDATE)

    def test_request_max_age_and_immutable(self) -> None:
        self.assertEqual(decide_cache_action("max-age=600", "max-age=0", shared=False, age=5).action, REVALIDATE)
        decision = decide_cache_action("max-age=600, immutable", "max-age=0", shared=False, age=5)
        self.assertEqual(decision.action, STORE_FRESH)
        decision = decide_cache_action("max-age=600, immutable", "no-cache", shared=False, age=5)
        self.assertEqual(decision.action, REVALIDATE)

    def test_decision_reports_age_and_lifetime(self) -> None:
        decision = decide_cache_action("max-age=60", shared=False, age=75)
        self.assertEqual(decision.current_age, 75)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.reason, "stale")


if __name__ == "__main__":
    unittest.main()
