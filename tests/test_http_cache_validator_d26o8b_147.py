import unittest

from repo_ready.http_cache_validator_d26o8b_147 import (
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


def decide_for(request: str, response: str, *, shared: bool, age: int):
    req = parse_cache_control(request)
    resp = parse_cache_control(response)
    lifetime = freshness_lifetime(resp, shared=shared)
    return decide(req, resp, shared=shared, lifetime=lifetime, age=age)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ())

    def test_empty_and_none_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="30"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 30)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_multiple_field_lines(self) -> None:
        cc = parse_cache_control(["max-age=5", "no-cache"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_cache)

    def test_unknown_directives_are_extensions(self) -> None:
        cc = parse_cache_control("max-age=1, community=UCI, foo")
        self.assertEqual(cc.extensions, (("community", "UCI"), ("foo", None)))

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(
            parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS
        )


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for value in ("-5", "1.5", "abc", "", "1e3", " 10x"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_missing_value_is_rejected(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-1")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_input_does_not_crash(self) -> None:
        for header in ('max-age="unterminated', "===,,=", 42, [None, 3]):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        resp = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(resp, shared=False), 0)
        self.assertEqual(decide_for("", "max-age=-1", shared=False, age=0).action, REVALIDATE)

    def test_malformed_s_maxage_only_affects_shared_caches(self) -> None:
        resp = parse_cache_control("max-age=60, s-maxage=oops")
        self.assertEqual(freshness_lifetime(resp, shared=True), 0)
        self.assertEqual(freshness_lifetime(resp, shared=False), 60)

    def test_malformed_request_max_age_revalidates(self) -> None:
        self.assertEqual(
            decide_for("max-age=-3", "max-age=60", shared=False, age=1).action, REVALIDATE
        )

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(7), 7)
        self.assertIsNone(parse_delta_seconds(-7))
        self.assertIsNone(parse_delta_seconds(True))
        self.assertIsNone(parse_delta_seconds(3.0))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        resp = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(resp, shared=True), 600)
        self.assertEqual(freshness_lifetime(resp, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide_for("", header, shared=True, age=300).action, STORE_FRESH)
        self.assertEqual(decide_for("", header, shared=False, age=300).action, REVALIDATE)

    def test_max_age_overrides_expires(self) -> None:
        resp = parse_cache_control("max-age=10")
        self.assertEqual(freshness_lifetime(resp, shared=False, date=0, expires=500), 10)

    def test_expires_minus_date(self) -> None:
        resp = CacheControl()
        self.assertEqual(freshness_lifetime(resp, shared=True, date=100, expires=400), 300)
        self.assertEqual(freshness_lifetime(resp, shared=True, date=400, expires=100), 0)
        self.assertEqual(freshness_lifetime(resp, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1050, date=995, age_header="10"
        )
        # corrected_initial_age = max(1002 - 995, 10 + 2) = 12; resident = 48
        self.assertEqual(age, 60)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(request_time=1000, response_time=1001, now=1001, date=900)
        self.assertEqual(age, 101)

    def test_invalid_age_header_is_ignored(self) -> None:
        for header in ("-5", "abc", "1.5", None):
            with self.subTest(header=header):
                age = current_age(
                    request_time=10, response_time=10, now=40, age_header=header
                )
                self.assertEqual(age, 30)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(request_time=10, response_time=5, now=1, date=100)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide_for("", "max-age=60", shared=False, age=59)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 59)

    def test_expired_response_revalidates(self) -> None:
        self.assertEqual(decide_for("", "max-age=60", shared=False, age=60).action, REVALIDATE)

    def test_no_store_takes_precedence_over_everything(self) -> None:
        header = "no-store, max-age=600, s-maxage=600, immutable, public, no-cache"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide_for("", header, shared=shared, age=0).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        self.assertEqual(
            decide_for("No-Store", "max-age=600, immutable", shared=False, age=0).action,
            BYPASS,
        )

    def test_private_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide_for("", header, shared=True, age=0).action, BYPASS)
        self.assertEqual(decide_for("", header, shared=False, age=0).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(
            decide_for("", "no-cache, max-age=600", shared=False, age=0).action, REVALIDATE
        )
        self.assertEqual(
            decide_for("no-cache", "max-age=600", shared=False, age=0).action, REVALIDATE
        )

    def test_request_max_age_limits_accepted_age(self) -> None:
        self.assertEqual(
            decide_for("max-age=10", "max-age=600", shared=False, age=11).action, REVALIDATE
        )
        self.assertEqual(
            decide_for("max-age=10", "max-age=600", shared=False, age=10).action, STORE_FRESH
        )

    def test_immutable_fresh_response_ignores_reload(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(decide_for("no-cache", header, shared=False, age=5).action, STORE_FRESH)
        self.assertEqual(decide_for("no-cache", header, shared=False, age=600).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_for("", header, shared=False, age=30).action, STORE_FRESH)
        self.assertEqual(decide_for("", header, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide_for("", header, shared=False, age=89).action, SERVE_STALE)
        self.assertEqual(decide_for("", header, shared=False, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide_for("", header, shared=True, age=110).action, SERVE_STALE)
        self.assertEqual(decide_for("", header, shared=False, age=110).action, REVALIDATE)

    def test_must_revalidate_disables_stale_serving(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide_for("", header, shared=False, age=70).action, REVALIDATE)

    def test_proxy_revalidate_applies_to_shared_cache_only(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(decide_for("", header, shared=True, age=70).action, REVALIDATE)
        self.assertEqual(decide_for("", header, shared=False, age=70).action, SERVE_STALE)

    def test_decisions_are_deterministic(self) -> None:
        first = decide_for("", "max-age=60, stale-while-revalidate=30", shared=True, age=75)
        second = decide_for("", "max-age=60, stale-while-revalidate=30", shared=True, age=75)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
