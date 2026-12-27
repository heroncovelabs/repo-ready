import unittest

from repo_ready.http_cache_validator_d27o10c_149 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_action,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
)


class TestParse(unittest.TestCase):
    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(123), CacheControl())  # type: ignore[arg-type]

    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, "
            "IMMUTABLE, Private, Must-Revalidate"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.must_revalidate)
        self.assertFalse(cc.public)
        self.assertEqual(cc.malformed, ())

    def test_public_and_quoted_values(self) -> None:
        cc = parse_cache_control('public, max-age="10"')
        self.assertTrue(cc.public)
        self.assertEqual(cc.max_age, 10)

    def test_qualified_no_cache_and_private(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie", private="Authorization"')
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertEqual(cc.malformed, ())

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("foo, max-age=5, bar=baz")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, ())

    def test_malformed_negative_age_rejected(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=-5")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.malformed, ("max-age=-1", "s-maxage=-5"))

    def test_malformed_non_integer_age_rejected(self) -> None:
        cc = parse_cache_control("max-age=abc, stale-while-revalidate=1.5, max-age=")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(len(cc.malformed), 3)

    def test_age_without_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_flag_with_value_is_malformed(self) -> None:
        cc = parse_cache_control("no-store=yes, immutable=1")
        self.assertFalse(cc.no_store)
        self.assertFalse(cc.immutable)
        self.assertEqual(len(cc.malformed), 2)

    def test_non_ascii_digits_rejected(self) -> None:
        cc = parse_cache_control("max-age=\u0663")
        self.assertIsNone(cc.max_age)
        self.assertEqual(len(cc.malformed), 1)

    def test_conflicting_duplicate_ages_rejected(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age=20",))

    def test_identical_duplicate_ages_accepted(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_parse_age_header(self) -> None:
        self.assertEqual(parse_age_header("42"), 42)
        self.assertEqual(parse_age_header(' "7" '), 7)
        self.assertEqual(parse_age_header("0"), 0)
        self.assertIsNone(parse_age_header("-3"))
        self.assertIsNone(parse_age_header("x"))
        self.assertIsNone(parse_age_header(""))
        self.assertIsNone(parse_age_header(None))


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_lifetime_defaults(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)
        self.assertEqual(
            freshness_lifetime(parse_cache_control("s-maxage=30"), shared=False), 0
        )
        self.assertEqual(
            freshness_lifetime(parse_cache_control("s-maxage=30"), shared=True), 30
        )

    def test_current_age(self) -> None:
        self.assertEqual(current_age(now=100, date_value=90), 10)
        self.assertEqual(current_age(now=100, date_value=90, age_value=5), 15)
        self.assertEqual(current_age(now=100, date_value=90, age_value=None), 10)
        # Clock skew never yields negative resident time.
        self.assertEqual(current_age(now=100, date_value=200), 0)
        self.assertEqual(current_age(now=100, date_value=90, age_value=-4), 10)


class TestDecide(unittest.TestCase):
    def cc(self, value: str) -> CacheControl:
        return parse_cache_control(value)

    def test_fresh_stored(self) -> None:
        action = decide_action(self.cc(""), self.cc("max-age=60"), shared=False, age=10)
        self.assertEqual(action, STORE_FRESH)

    def test_stale_revalidates(self) -> None:
        action = decide_action(self.cc(""), self.cc("max-age=60"), shared=False, age=60)
        self.assertEqual(action, REVALIDATE)

    def test_no_directives_revalidates(self) -> None:
        action = decide_action(self.cc(""), self.cc(""), shared=True, age=0)
        self.assertEqual(action, REVALIDATE)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        resp = self.cc("max-age=10, s-maxage=100")
        self.assertEqual(decide_action(self.cc(""), resp, shared=True, age=50), STORE_FRESH)
        self.assertEqual(decide_action(self.cc(""), resp, shared=False, age=50), REVALIDATE)

    def test_s_maxage_implies_must_revalidate_in_shared_cache(self) -> None:
        resp = self.cc("s-maxage=10, stale-while-revalidate=100")
        self.assertEqual(decide_action(self.cc(""), resp, shared=True, age=15), REVALIDATE)
        self.assertEqual(decide_action(self.cc(""), resp, shared=False, age=15), SERVE_STALE)

    def test_no_store_precedence(self) -> None:
        self.assertEqual(
            decide_action(self.cc(""), self.cc("no-store, max-age=60"), shared=False, age=0),
            BYPASS,
        )
        self.assertEqual(
            decide_action(self.cc("no-store"), self.cc("max-age=60"), shared=True, age=0),
            BYPASS,
        )
        self.assertEqual(
            decide_action(
                self.cc("no-store"), self.cc("max-age=60, stale-while-revalidate=99"),
                shared=False, age=61,
            ),
            BYPASS,
        )

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        resp = self.cc("private, max-age=60")
        self.assertEqual(decide_action(self.cc(""), resp, shared=True, age=0), BYPASS)
        self.assertEqual(decide_action(self.cc(""), resp, shared=False, age=0), STORE_FRESH)

    def test_public_is_stored_by_shared_cache(self) -> None:
        resp = self.cc("public, max-age=60")
        self.assertEqual(decide_action(self.cc(""), resp, shared=True, age=0), STORE_FRESH)

    def test_no_cache_response_always_revalidates(self) -> None:
        resp = self.cc("no-cache, max-age=60")
        self.assertEqual(decide_action(self.cc(""), resp, shared=False, age=0), REVALIDATE)

    def test_request_no_cache_revalidates(self) -> None:
        action = decide_action(self.cc("no-cache"), self.cc("max-age=60"), shared=False, age=0)
        self.assertEqual(action, REVALIDATE)

    def test_immutable_survives_request_no_cache_while_fresh(self) -> None:
        req = self.cc("no-cache")
        resp = self.cc("max-age=60, immutable")
        self.assertEqual(decide_action(req, resp, shared=False, age=5), STORE_FRESH)
        self.assertEqual(decide_action(req, resp, shared=False, age=61), REVALIDATE)

    def test_stale_while_revalidate_serves_stale_within_window(self) -> None:
        resp = self.cc("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decide_action(self.cc(""), resp, shared=False, age=10), SERVE_STALE)
        self.assertEqual(decide_action(self.cc(""), resp, shared=False, age=40), SERVE_STALE)
        self.assertEqual(decide_action(self.cc(""), resp, shared=False, age=41), REVALIDATE)

    def test_must_revalidate_blocks_stale_while_revalidate(self) -> None:
        resp = self.cc("max-age=10, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide_action(self.cc(""), resp, shared=False, age=15), REVALIDATE)

    def test_request_max_age_limits_freshness_and_stale(self) -> None:
        resp = self.cc("max-age=100, stale-while-revalidate=100")
        self.assertEqual(
            decide_action(self.cc("max-age=5"), resp, shared=False, age=6), REVALIDATE
        )
        self.assertEqual(
            decide_action(self.cc("max-age=5"), resp, shared=False, age=5), STORE_FRESH
        )

    def test_malformed_headers_do_not_crash_and_fall_back(self) -> None:
        resp = self.cc("max-age=-1")
        self.assertEqual(decide_action(self.cc("max-age=x"), resp, shared=False, age=0), REVALIDATE)


if __name__ == "__main__":
    unittest.main()
