import unittest

from repo_ready.http_cache_validator_d27o9b_099 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    evaluate,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

T0 = 1_700_000_000


def run(request: str | None, response: str | None, elapsed: int, **kwargs: object):
    return evaluate(
        request,
        response,
        request_time=T0,
        response_time=T0,
        now=T0 + elapsed,
        date=T0,
        **kwargs,
    )


class TestParse(unittest.TestCase):
    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC, Must-Revalidate"
        )
        self.assertEqual((cc.max_age, cc.s_maxage, cc.stale_while_revalidate), (60, 120, 30))
        self.assertTrue(cc.no_cache and cc.no_store and cc.immutable)
        self.assertTrue(cc.private and cc.public and cc.must_revalidate)
        self.assertEqual(cc.errors, ())

    def test_empty_and_none(self) -> None:
        for header in (None, "", " , ,"):
            cc = parse_cache_control(header)
            self.assertIsNone(cc.max_age)
            self.assertFalse(cc.no_store)

    def test_quoted_values_and_commas_in_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_value_is_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformed(unittest.TestCase):
    def test_parse_delta_seconds_rejects_bad_values(self) -> None:
        for value in (None, "", "-1", "1.5", "abc", " 5", "+5", "٣"):
            self.assertIsNone(parse_delta_seconds(value), value)
        self.assertEqual(parse_delta_seconds("0"), 0)

    def test_malformed_directives_recorded_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=1.5, stale-while-revalidate")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, {"max-age", "s-maxage", "stale-while-revalidate"})
        self.assertEqual(len(cc.errors), 3)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = run(None, "max-age=abc", 1)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertTrue(decision.errors[0].startswith("response max-age"))

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        self.assertEqual(run(None, "s-maxage=-5, max-age=60", 1).action, STORE_FRESH)
        self.assertEqual(run(None, "s-maxage=-5, max-age=60", 1, shared=True).action, REVALIDATE)

    def test_malformed_age_header_ignored(self) -> None:
        decision = run(None, "max-age=60", 10, age_header="-3")
        self.assertEqual(decision.current_age, 10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertIn("age", decision.errors[0])

    def test_malformed_request_max_age_revalidates(self) -> None:
        self.assertEqual(run("max-age=x", "max-age=60", 1).action, REVALIDATE)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(run(None, "max-age=10, s-maxage=100", 50, shared=True).action, STORE_FRESH)
        self.assertEqual(run(None, "max-age=10, s-maxage=100", 50).action, REVALIDATE)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=T0, expires=T0 + 30), 30)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=T0, expires=T0 - 30), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_current_age(self) -> None:
        age = current_age(
            request_time=T0, response_time=T0 + 2, now=T0 + 12, date=T0 - 5, age_value=3
        )
        # corrected initial age = max(apparent 7, 3 + delay 2) = 7; resident 10.
        self.assertEqual(age, 17)
        self.assertEqual(run(None, "max-age=60", 5, age_header="20").current_age, 25)


class TestDecisions(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = run(None, "max-age=60", 59)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 59))

    def test_no_store_takes_precedence(self) -> None:
        response = "no-store, max-age=600, public, immutable, stale-while-revalidate=60"
        self.assertEqual(run(None, response, 1).action, BYPASS)
        self.assertEqual(run(None, response, 1, shared=True).action, BYPASS)
        self.assertEqual(run("no-store", "max-age=600", 1).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(run(None, "private, max-age=60", 1, shared=True).action, BYPASS)
        self.assertEqual(run(None, "private, max-age=60", 1).action, STORE_FRESH)

    def test_authorization_in_shared_cache_needs_public(self) -> None:
        authorized = {"shared": True, "has_authorization": True}
        self.assertEqual(run(None, "max-age=60", 1, **authorized).action, BYPASS)
        self.assertEqual(run(None, "public, max-age=60", 1, **authorized).action, STORE_FRESH)

    def test_no_cache_revalidates(self) -> None:
        self.assertEqual(run(None, "no-cache, max-age=60", 1).action, REVALIDATE)
        self.assertEqual(run("no-cache", "max-age=60", 1).action, REVALIDATE)
        self.assertEqual(run("max-age=0", "max-age=60", 1).action, REVALIDATE)

    def test_immutable_skips_request_revalidation_while_fresh(self) -> None:
        self.assertEqual(run("no-cache", "max-age=60, immutable", 1).action, STORE_FRESH)
        self.assertEqual(run("no-cache", "max-age=60, immutable", 61).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(run(None, response, 59).action, STORE_FRESH)
        self.assertEqual(run(None, response, 60).action, SERVE_STALE)
        self.assertEqual(run(None, response, 89).action, SERVE_STALE)
        self.assertEqual(run(None, response, 90).action, REVALIDATE)

    def test_stale_while_revalidate_blocked(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(run(None, response + ", must-revalidate", 70).action, REVALIDATE)
        self.assertEqual(run("no-cache", response, 70).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        first = run(None, "max-age=60, stale-while-revalidate=30", 75, shared=True)
        self.assertEqual(first, run(None, "max-age=60, stale-while-revalidate=30", 75, shared=True))


if __name__ == "__main__":
    unittest.main()
