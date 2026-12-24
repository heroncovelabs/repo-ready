import unittest

from repo_ready.http_cache_validator_m23_b05 import (
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

NOW = 1_700_000_000


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC, Must-Revalidate"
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

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_field_name_arguments(self) -> None:
        cc = parse_cache_control('max-age="10", private="Set-Cookie, X-Id", no-cache="a"')
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins_and_unknown_ignored(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=500, x-custom=1")
        self.assertEqual(cc.max_age, 5)

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ["-1", "1.5", "abc", "", "1e3", " ", "+5"]:
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_missing_argument_is_invalid(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-3")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_does_not_crash(self) -> None:
        for header in ['"unterminated, max-age=1', "=,=,==", "max-age==5", ",,,;"]:
            with self.subTest(header=header):
                parse_cache_control(header)
                decide(header, header, shared=True, now=NOW, age_header=header)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide(None, "max-age=-60", shared=False, now=NOW)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_max_age_ignores_expires(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=NOW, expires=NOW + 100), 0)

    def test_malformed_age_header_is_ignored(self) -> None:
        decision = decide(None, "max-age=60", shared=False, now=NOW, age_header="-5")
        self.assertEqual(decision.current_age, 0)
        self.assertEqual(decision.action, "store_fresh")

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("4 2"))


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_invalid_s_maxage_makes_shared_cache_stale(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=x")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, date=NOW, expires=NOW + 300), 300)
        self.assertEqual(freshness_lifetime(cc, shared=True, date=NOW, expires=NOW - 300), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_current_age_calculation(self) -> None:
        age = current_age(
            now=NOW + 100,
            request_time=NOW - 2,
            response_time=NOW,
            date=NOW - 10,
            age=5,
        )
        # corrected_initial_age = max(10, 5 + 2) = 10; resident_time = 100.
        self.assertEqual(age, 110)

    def test_current_age_uses_age_header_when_larger(self) -> None:
        age = current_age(now=NOW, request_time=NOW - 1, response_time=NOW, date=NOW, age=30)
        self.assertEqual(age, 31)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(None, "max-age=60", shared=False, now=NOW + 30, response_time=NOW)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_response_revalidates(self) -> None:
        decision = decide(None, "max-age=60", shared=False, now=NOW + 60, response_time=NOW)
        self.assertEqual(decision.action, "revalidate")

    def test_s_maxage_override_in_decision(self) -> None:
        kwargs = dict(now=NOW + 120, response_time=NOW)
        header = "max-age=60, s-maxage=300"
        self.assertEqual(decide(None, header, shared=True, **kwargs).action, "store_fresh")
        self.assertEqual(decide(None, header, shared=False, **kwargs).action, "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        for response in [
            "no-store, max-age=600, public",
            "max-age=600, immutable, NO-STORE",
            "no-cache, no-store, stale-while-revalidate=60",
        ]:
            with self.subTest(response=response):
                for shared in (True, False):
                    decision = decide(None, response, shared=shared, now=NOW)
                    self.assertEqual(decision.action, "bypass")
        self.assertEqual(decide("no-store", "max-age=600", shared=False, now=NOW).action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", shared=True, now=NOW).action, "bypass")
        self.assertEqual(
            decide(None, "private, max-age=60", shared=False, now=NOW).action, "store_fresh"
        )

    def test_authorized_request_needs_public_in_shared_cache(self) -> None:
        kwargs = dict(shared=True, now=NOW, authorized=True)
        self.assertEqual(decide(None, "max-age=60", **kwargs).action, "bypass")
        self.assertEqual(decide(None, "public, max-age=60", **kwargs).action, "store_fresh")
        self.assertEqual(
            decide(None, "max-age=60", shared=False, now=NOW, authorized=True).action,
            "store_fresh",
        )

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide(None, "no-cache, max-age=600", shared=False, now=NOW).action, "revalidate")
        self.assertEqual(decide("no-cache", "max-age=600", shared=False, now=NOW).action, "revalidate")

    def test_request_max_age(self) -> None:
        kwargs = dict(shared=False, now=NOW + 30, response_time=NOW)
        self.assertEqual(decide("max-age=10", "max-age=600", **kwargs).action, "revalidate")
        self.assertEqual(decide("max-age=60", "max-age=600", **kwargs).action, "store_fresh")
        self.assertEqual(decide("max-age=-1", "max-age=600", **kwargs).action, "store_fresh")

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(decide("no-cache", response, shared=False, now=NOW).action, "store_fresh")
        stale = decide("no-cache", response, shared=False, now=NOW + 600, response_time=NOW)
        self.assertEqual(stale.action, "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        within = decide(None, response, shared=False, now=NOW + 90, response_time=NOW)
        beyond = decide(None, response, shared=False, now=NOW + 91, response_time=NOW)
        self.assertEqual(within.action, "serve_stale")
        self.assertEqual(beyond.action, "revalidate")

    def test_must_revalidate_disables_stale_while_revalidate(self) -> None:
        response = "max-age=60, stale-while-revalidate=30, must-revalidate"
        decision = decide(None, response, shared=False, now=NOW + 70, response_time=NOW)
        self.assertEqual(decision.action, "revalidate")

    def test_s_maxage_implies_proxy_revalidate_for_shared_cache(self) -> None:
        response = "max-age=60, s-maxage=60, stale-while-revalidate=30"
        kwargs = dict(now=NOW + 70, response_time=NOW)
        self.assertEqual(decide(None, response, shared=True, **kwargs).action, "revalidate")
        self.assertEqual(decide(None, response, shared=False, **kwargs).action, "serve_stale")

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=0", "max-age=60, stale-while-revalidate=30")
        kwargs = dict(shared=True, now=NOW + 75, response_time=NOW, age_header="3")
        self.assertEqual(decide(*args, **kwargs), decide(*args, **kwargs))


if __name__ == "__main__":
    unittest.main()
