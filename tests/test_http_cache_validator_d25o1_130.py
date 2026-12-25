import unittest

from repo_ready.http_cache_validator_d25o1_130 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    StoredResponse,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)


def stored(cache_control, **kwargs):
    kwargs.setdefault("request_time", 1000)
    kwargs.setdefault("response_time", 1000)
    return StoredResponse(cache_control=cache_control, **kwargs)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        parsed = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
        )
        self.assertEqual(
            parsed,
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
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments(self) -> None:
        parsed = parse_cache_control('private="Set-Cookie, Authorization", max-age="30"')
        self.assertTrue(parsed.private)
        self.assertEqual(parsed.max_age, 30)
        self.assertEqual(parsed.malformed, ())

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, must-understand"), CacheControl())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_large_value_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_rejected(self) -> None:
        parsed = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(parsed.max_age)
        self.assertIsNone(parsed.s_maxage)
        self.assertIsNone(parsed.stale_while_revalidate)
        self.assertEqual(parsed.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_value_and_bad_name_rejected(self) -> None:
        parsed = parse_cache_control('max-age, max-age=, no store, "public"')
        self.assertIsNone(parsed.max_age)
        self.assertFalse(parsed.public)
        self.assertEqual(parsed.malformed, ("max-age", "max-age", "no store", '"public"'))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide_cache_action(stored("max-age=-1"), now=1000, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=1e3")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_malformed_request_max_age_ignored(self) -> None:
        decision = decide_cache_action(
            stored("max-age=60"), now=1030, shared=False, request_cache_control="max-age=-1"
        )
        self.assertEqual(decision.action, "store_fresh")

    def test_malformed_age_header_ignored(self) -> None:
        self.assertEqual(current_age(stored("max-age=60", age="-3"), now=1010), 10)
        self.assertEqual(current_age(stored("max-age=60", age="soon"), now=1010), 10)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        entry = stored("max-age=60, s-maxage=300")
        self.assertEqual(decide_cache_action(entry, now=1100, shared=True).action, "store_fresh")
        self.assertEqual(decide_cache_action(entry, now=1100, shared=False).action, "revalidate")

    def test_expires_fallback(self) -> None:
        response = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(response, shared=True, date=1000, expires=1120), 120)
        self.assertEqual(freshness_lifetime(response, shared=True, date=1000, expires=900), 0)
        self.assertEqual(freshness_lifetime(response, shared=True), 0)

    def test_current_age_follows_rfc_calculation(self) -> None:
        entry = stored("max-age=60", request_time=995, response_time=1000, date=990, age="3, 7")
        # apparent_age = 10, corrected_age_value = 3 + 5, resident_time = 20.
        self.assertEqual(current_age(entry, now=1020), 30)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response_served(self) -> None:
        decision = decide_cache_action(stored("max-age=60"), now=1030, shared=True)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_response_revalidated(self) -> None:
        self.assertEqual(decide_cache_action(stored("max-age=60"), now=1060, shared=True).action, "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        entry = stored("no-store, max-age=600, immutable, public, stale-while-revalidate=60")
        self.assertEqual(decide_cache_action(entry, now=1000, shared=True).action, "bypass")
        self.assertEqual(decide_cache_action(entry, now=1000, shared=False).action, "bypass")
        fresh = stored("max-age=600, no-cache")
        decision = decide_cache_action(fresh, now=1000, shared=False, request_cache_control="NO-STORE")
        self.assertEqual(decision.action, "bypass")

    def test_private_bypasses_shared_cache_only(self) -> None:
        entry = stored("private, max-age=60")
        self.assertEqual(decide_cache_action(entry, now=1010, shared=True).action, "bypass")
        self.assertEqual(decide_cache_action(entry, now=1010, shared=False).action, "store_fresh")

    def test_response_no_cache_revalidates(self) -> None:
        self.assertEqual(
            decide_cache_action(stored("no-cache, max-age=60"), now=1000, shared=False).action, "revalidate"
        )

    def test_stale_while_revalidate_window(self) -> None:
        entry = stored("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide_cache_action(entry, now=1050, shared=True).action, "store_fresh")
        self.assertEqual(decide_cache_action(entry, now=1070, shared=True).action, "serve_stale")
        self.assertEqual(decide_cache_action(entry, now=1090, shared=True).action, "serve_stale")
        self.assertEqual(decide_cache_action(entry, now=1091, shared=True).action, "revalidate")

    def test_stale_while_revalidate_not_used_when_request_no_cache(self) -> None:
        entry = stored("max-age=60, stale-while-revalidate=30")
        decision = decide_cache_action(entry, now=1070, shared=True, request_cache_control="no-cache")
        self.assertEqual(decision.action, "revalidate")

    def test_request_directives_force_revalidation(self) -> None:
        entry = stored("max-age=60")
        no_cache = decide_cache_action(entry, now=1010, shared=False, request_cache_control="No-Cache")
        self.assertEqual(no_cache.action, "revalidate")
        too_old = decide_cache_action(entry, now=1010, shared=False, request_cache_control="max-age=5")
        self.assertEqual(too_old.action, "revalidate")
        young_enough = decide_cache_action(entry, now=1010, shared=False, request_cache_control="max-age=10")
        self.assertEqual(young_enough.action, "store_fresh")

    def test_immutable_fresh_response_ignores_reload(self) -> None:
        entry = stored("max-age=600, immutable")
        decision = decide_cache_action(entry, now=1010, shared=False, request_cache_control="no-cache, max-age=0")
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decide_cache_action(entry, now=1600, shared=False).action, "revalidate")

    def test_decisions_are_deterministic(self) -> None:
        entry = stored("max-age=60, stale-while-revalidate=30", age="5")
        first = decide_cache_action(entry, now=1070, shared=True)
        self.assertEqual(first, decide_cache_action(entry, now=1070, shared=True))
        self.assertEqual(first.reason, "within stale-while-revalidate")


if __name__ == "__main__":
    unittest.main()
