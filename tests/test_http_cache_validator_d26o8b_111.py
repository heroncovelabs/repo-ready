import unittest

from repo_ready.http_cache_validator_d26o8b_111 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    evaluate,
    freshness_lifetime,
    parse_cache_control,
)

# A response received instantly at t=1000 and evaluated `elapsed` seconds later.
T0 = 1000


def _evaluate(response_header, elapsed=0, **kwargs):
    return evaluate(
        response_header,
        request_time=T0,
        response_time=T0,
        now=T0 + elapsed,
        **kwargs,
    )


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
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

    def test_quoted_values_and_qualified_flags(self) -> None:
        cc = parse_cache_control('max-age="90", no-cache="Set-Cookie, X-Foo", private')
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertEqual(cc.errors, ())

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("must-understand, x-ext=1"), CacheControl())

    def test_first_duplicate_wins(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.errors, ("max-age: duplicate directive ignored",))

    def test_huge_delta_seconds_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_malformed_delta_seconds_rejected(self) -> None:
        for value in ("-5", "1.5", "abc", "", "1e3", "+3"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, public")
                self.assertIsNone(cc.max_age)
                self.assertTrue(cc.public)
                self.assertEqual(cc.invalid, frozenset({"max-age"}))
                self.assertEqual(len(cc.errors), 1)

    def test_missing_argument_rejected(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-1")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, frozenset({"s-maxage", "stale-while-revalidate"}))


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=100, expires=160), 60)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=100, expires=50), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_current_age_rfc_calculation(self) -> None:
        # apparent_age = 105 - 95 = 10; corrected_age = 20 + (105 - 100) = 25
        age = current_age(request_time=100, response_time=105, now=135, date=95, age="20")
        self.assertEqual(age, 25 + 30)

    def test_current_age_ignores_malformed_age_header(self) -> None:
        age = current_age(request_time=100, response_time=100, now=110, age="-7")
        self.assertEqual(age, 10)


class TestEvaluate(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = _evaluate("max-age=60", elapsed=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(_evaluate("max-age=60", elapsed=60).action, REVALIDATE)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(_evaluate(header, elapsed=50, shared=True).action, STORE_FRESH)
        self.assertEqual(_evaluate(header, elapsed=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for header in ("max-age=600, immutable, no-store", "NO-STORE, no-cache, public"):
            with self.subTest(header=header):
                self.assertEqual(_evaluate(header, elapsed=1).action, BYPASS)
        decision = _evaluate("max-age=600", elapsed=1, request_header="no-store")
        self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(_evaluate("private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(_evaluate("private, max-age=60", shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(_evaluate("no-cache, max-age=60").action, REVALIDATE)
        decision = _evaluate("max-age=60", request_header="No-Cache")
        self.assertEqual(decision.action, REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        decision = _evaluate("max-age=60, immutable", request_header="no-cache")
        self.assertEqual(decision.action, STORE_FRESH)

    def test_request_max_age_limits_reuse(self) -> None:
        decision = _evaluate("max-age=600", elapsed=100, request_header="max-age=50")
        self.assertEqual(decision.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(_evaluate(header, elapsed=59).action, STORE_FRESH)
        self.assertEqual(_evaluate(header, elapsed=60).action, SERVE_STALE)
        self.assertEqual(_evaluate(header, elapsed=89).action, SERVE_STALE)
        self.assertEqual(_evaluate(header, elapsed=90).action, REVALIDATE)

    def test_s_maxage_disables_serve_stale_in_shared_cache(self) -> None:
        header = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(_evaluate(header, elapsed=70, shared=True).action, REVALIDATE)
        self.assertEqual(_evaluate(header, elapsed=10, shared=False).action, SERVE_STALE)

    def test_malformed_headers_do_not_crash(self) -> None:
        for header in ("max-age=-1", "max-age=abc", "max-age=1.5", 'max-age="', "=,=,"):
            with self.subTest(header=header):
                decision = _evaluate(header, elapsed=0, age="bogus")
                self.assertEqual(decision.action, REVALIDATE)
                self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_max_age_ignores_expires(self) -> None:
        decision = _evaluate("max-age=-30", date=T0, expires=T0 + 600)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.reason, "invalid freshness information")

    def test_malformed_s_maxage_only_matters_to_shared_cache(self) -> None:
        header = "max-age=60, s-maxage=-1"
        self.assertEqual(_evaluate(header, shared=False).action, STORE_FRESH)
        self.assertEqual(_evaluate(header, shared=True).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30",)
        self.assertEqual(_evaluate(*args, elapsed=70), _evaluate(*args, elapsed=70))


if __name__ == "__main__":
    unittest.main()
