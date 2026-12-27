import unittest

from repo_ready.http_cache_validator_d26o8b_199 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    evaluate,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)

T0 = 1_700_000_000


def run(response, *, now=T0, shared=False, **kwargs):
    return evaluate(
        response,
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=now,
        **kwargs,
    )


class ParseCacheControlTest(unittest.TestCase):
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
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_field_lists(self) -> None:
        cc = parse_cache_control('max-age="90", private="Set-Cookie, X-Foo", no-cache="Y"')
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.errors, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=20").max_age, 10)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("must-understand, foo=bar"), CacheControl())


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_delta_values_are_recorded(self) -> None:
        for raw in ("-1", "1.5", "abc", "", "1e3", "٣"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(f"max-age={raw}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))
                self.assertEqual(len(cc.errors), 1)

    def test_directive_without_value_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-5")
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_forces_revalidation(self) -> None:
        decision = run("max-age=-10")
        self.assertEqual(decision.action, REVALIDATE)
        self.assertIsNone(decision.freshness_lifetime)

    def test_malformed_max_age_does_not_fall_back_to_expires(self) -> None:
        decision = run("max-age=abc", date=T0, expires=T0 + 600)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_stale_while_revalidate_disables_stale_serving(self) -> None:
        decision = run("max-age=10, stale-while-revalidate=x", now=T0 + 15)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_is_ignored(self) -> None:
        self.assertIsNone(parse_age("-3"))
        self.assertIsNone(parse_age("4.2"))
        self.assertEqual(run("max-age=60", age_header="oops").current_age, 0)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(run(header, now=T0 + 120, shared=True).action, STORE_FRESH)
        self.assertEqual(run(header, now=T0 + 120, shared=False).action, REVALIDATE)

    def test_malformed_s_maxage_invalidates_shared_lifetime(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertIsNone(freshness_lifetime(cc, shared=True))
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, date=T0, expires=T0 + 50), 50)
        self.assertEqual(freshness_lifetime(cc, shared=True, date=T0, expires=T0 - 50), 0)
        self.assertIsNone(freshness_lifetime(cc, shared=True))


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=T0, response_time=T0 + 2, now=T0 + 12, date=T0 - 5, age=3
        )
        # apparent_age=7, corrected_age_value=3+2=5, resident_time=10
        self.assertEqual(age, 17)

    def test_age_header_feeds_decision(self) -> None:
        decision = run("max-age=60", age_header="70")
        self.assertEqual(decision.current_age, 70)
        self.assertEqual(decision.action, REVALIDATE)


class DecisionTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = run("max-age=60", now=T0 + 30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, public, immutable, stale-while-revalidate=60"
        self.assertEqual(run(header, shared=True).action, BYPASS)
        self.assertEqual(run("max-age=600", request_header="No-Store").action, BYPASS)
        self.assertEqual(run("no-cache, no-store").action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(run("private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(run("private, max-age=60", shared=False).action, STORE_FRESH)

    def test_authorized_request_needs_public_in_shared_cache(self) -> None:
        self.assertEqual(run("max-age=60", shared=True, has_authorization=True).action, BYPASS)
        self.assertEqual(
            run("public, max-age=60", shared=True, has_authorization=True).action, STORE_FRESH
        )
        self.assertEqual(run("s-maxage=60", shared=True, has_authorization=True).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(run("no-cache, max-age=600").action, REVALIDATE)
        self.assertEqual(run("max-age=600", request_header="no-cache").action, REVALIDATE)

    def test_request_max_age_limits_reuse(self) -> None:
        self.assertEqual(
            run("max-age=600", now=T0 + 20, request_header="max-age=10").action, REVALIDATE
        )

    def test_immutable_skips_request_revalidation_while_fresh(self) -> None:
        self.assertEqual(
            run("max-age=600, immutable", request_header="no-cache").action, STORE_FRESH
        )
        self.assertEqual(
            run("max-age=10, immutable", now=T0 + 20, request_header="max-age=0").action,
            REVALIDATE,
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(run(header, now=T0 + 59).action, STORE_FRESH)
        self.assertEqual(run(header, now=T0 + 60).action, SERVE_STALE)
        self.assertEqual(run(header, now=T0 + 89).action, SERVE_STALE)
        self.assertEqual(run(header, now=T0 + 90).action, REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        decision = run("no-cache, max-age=60, stale-while-revalidate=30", now=T0 + 70)
        self.assertEqual(decision.action, REVALIDATE)

    def test_no_freshness_information_revalidates(self) -> None:
        self.assertEqual(run("public").action, REVALIDATE)
        self.assertEqual(run(None).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        header = "Max-Age=60, stale-while-revalidate=30"
        first = run(header, now=T0 + 75, shared=True)
        self.assertEqual(first, run(header, now=T0 + 75, shared=True))
        self.assertEqual(first.reason, "within stale-while-revalidate window")


if __name__ == "__main__":
    unittest.main()
