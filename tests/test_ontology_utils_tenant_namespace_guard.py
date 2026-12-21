import unittest

from repo_ready.ontology_utils_tenant_namespace_guard import (
    DEFAULT_SHARED_PREFIXES,
    IsolationError,
    NamespaceRegistry,
    OntologyQuery,
    TenantNamespace,
    TenantNamespaceError,
    Violation,
    check_query,
    enforce_query,
    extract_query_terms,
)

ALPHA_BASE = "https://alpha.example/onto/"
BETA_BASE = "https://beta.example/onto#"


def _alpha() -> TenantNamespace:
    return TenantNamespace(
        "public-repo-alpha",
        "alpha_schema",
        {"al": ALPHA_BASE, "alv": "https://alpha.example/vocab/"},
    )


def _beta() -> TenantNamespace:
    return TenantNamespace("private-repo-beta", "beta_schema", {"be": BETA_BASE})


def _registry() -> NamespaceRegistry:
    return NamespaceRegistry([_alpha(), _beta()])


def _query(text: str, schema: str = "alpha_schema") -> OntologyQuery:
    return OntologyQuery("public-repo-alpha", schema, text)


CLEAN_QUERY = f"""PREFIX al: <{ALPHA_BASE}>
PREFIX rdf: <{DEFAULT_SHARED_PREFIXES["rdf"]}>
SELECT ?s WHERE {{
  ?s rdf:type al:Graded .
  ?s al:label "note: not a:prefix" .
  ?s al:link <{ALPHA_BASE}item/1> .
}}
"""


class TestTenantNamespace(unittest.TestCase):
    def test_prefixes_are_frozen_and_sorted(self) -> None:
        tenant = _alpha()
        self.assertEqual(list(tenant.prefixes), ["al", "alv"])
        self.assertEqual(tenant.bases, (ALPHA_BASE, "https://alpha.example/vocab/"))
        with self.assertRaises(TypeError):
            tenant.prefixes["x"] = ALPHA_BASE  # type: ignore[index]

    def test_invalid_tenant_id(self) -> None:
        for bad in ("", "Upper", "1abc", "has space", "x" * 64, None):
            with self.subTest(bad=bad), self.assertRaises(TenantNamespaceError):
                TenantNamespace(bad, "s", {"p": ALPHA_BASE})  # type: ignore[arg-type]

    def test_invalid_schema(self) -> None:
        for bad in ("", "a-b", "1abc", "a.b", 7):
            with self.subTest(bad=bad), self.assertRaises(TenantNamespaceError):
                TenantNamespace("t", bad, {"p": ALPHA_BASE})  # type: ignore[arg-type]

    def test_invalid_prefixes(self) -> None:
        cases = (
            {},
            {"": ALPHA_BASE},
            {"1p": ALPHA_BASE},
            {"p": ""},
            {"p": "relative/path/"},
            {"p": "https://alpha.example/no-terminator"},
            {"p": "https://alpha.example/a b/"},
            {"p": 42},
        )
        for prefixes in cases:
            with self.subTest(prefixes=prefixes), self.assertRaises(TenantNamespaceError):
                TenantNamespace("t", "s", prefixes)  # type: ignore[arg-type]
        with self.assertRaises(TenantNamespaceError):
            TenantNamespace("t", "s", [("p", ALPHA_BASE)])  # type: ignore[arg-type]


class TestNamespaceRegistry(unittest.TestCase):
    def test_registers_disjoint_tenants(self) -> None:
        registry = _registry()
        self.assertEqual(registry.tenant_ids, ("private-repo-beta", "public-repo-alpha"))
        self.assertEqual(registry.get("private-repo-beta").schema, "beta_schema")
        self.assertEqual(registry.owner_of(BETA_BASE + "X"), "private-repo-beta")
        self.assertIsNone(registry.owner_of("https://elsewhere.example/X"))

    def test_rejects_duplicate_tenant_id(self) -> None:
        with self.assertRaisesRegex(TenantNamespaceError, "already registered"):
            NamespaceRegistry([_alpha(), _alpha()])

    def test_rejects_shared_schema_case_insensitively(self) -> None:
        other = TenantNamespace("gamma", "ALPHA_SCHEMA", {"g": "https://gamma.example/"})
        with self.assertRaisesRegex(TenantNamespaceError, "already owned"):
            NamespaceRegistry([_alpha(), other])

    def test_rejects_overlapping_bases(self) -> None:
        nested = TenantNamespace("gamma", "gamma_schema", {"g": ALPHA_BASE + "sub/"})
        with self.assertRaisesRegex(TenantNamespaceError, "overlaps tenant"):
            NamespaceRegistry([_alpha(), nested])

    def test_rejects_base_overlapping_shared_vocabulary(self) -> None:
        sneaky = TenantNamespace("gamma", "gamma_schema", {"g": "http://www.w3.org/"})
        with self.assertRaisesRegex(TenantNamespaceError, "shared vocabulary"):
            NamespaceRegistry([sneaky])

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(TenantNamespaceError):
            NamespaceRegistry(shared_prefixes={"x": "not-an-iri"})
        with self.assertRaises(TenantNamespaceError):
            NamespaceRegistry().register("tenant")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TenantNamespaceError, "unknown tenant"):
            _registry().get("missing")
        with self.assertRaisesRegex(TenantNamespaceError, "unknown tenant"):
            _registry().get(["unhashable"])  # type: ignore[arg-type]


class TestExtractQueryTerms(unittest.TestCase):
    def test_extracts_terms_and_ignores_literals(self) -> None:
        terms = extract_query_terms(CLEAN_QUERY)
        self.assertEqual(
            terms.prefixes,
            (("al", ALPHA_BASE), ("rdf", DEFAULT_SHARED_PREFIXES["rdf"])),
        )
        self.assertEqual(terms.iris, (ALPHA_BASE + "item/1",))
        self.assertEqual(
            terms.prefixed_names,
            (("al", "Graded"), ("al", "label"), ("al", "link"), ("rdf", "type")),
        )

    def test_default_prefix_and_variables(self) -> None:
        terms = extract_query_terms("PREFIX : <https://x.example/>\nSELECT ?a WHERE { ?a :p $b }")
        self.assertEqual(terms.prefixes, (("", "https://x.example/"),))
        self.assertEqual(terms.prefixed_names, (("", "p"),))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TenantNamespaceError):
            extract_query_terms(None)  # type: ignore[arg-type]


class TestCheckQuery(unittest.TestCase):
    def test_clean_query_passes(self) -> None:
        registry = _registry()
        self.assertEqual(check_query(registry, _query(CLEAN_QUERY)), ())
        enforce_query(registry, _query(CLEAN_QUERY))

    def test_alias_prefix_to_own_base_is_allowed(self) -> None:
        text = f"PREFIX mine: <{ALPHA_BASE}>\nSELECT * WHERE {{ ?s mine:p ?o }}"
        self.assertEqual(check_query(_registry(), _query(text)), ())

    def test_schema_mismatch(self) -> None:
        violations = check_query(_registry(), _query(CLEAN_QUERY, schema="beta_schema"))
        self.assertEqual([v.code for v in violations], ["schema_mismatch"])
        self.assertEqual(violations[0].subject, "beta_schema")

    def test_cross_tenant_prefix_and_iri(self) -> None:
        text = (
            f"PREFIX be: <{BETA_BASE}>\n"
            f"SELECT * WHERE {{ GRAPH <{BETA_BASE}g> {{ ?s be:secret ?o }} }}"
        )
        violations = check_query(_registry(), _query(text))
        self.assertEqual(
            violations,
            (
                Violation(
                    "cross_tenant_iri", "<https://beta.example/onto#g>",
                    "https://beta.example/onto#g belongs to tenant 'private-repo-beta'",
                ),
                Violation(
                    "cross_tenant_iri", "PREFIX be:",
                    "https://beta.example/onto# belongs to tenant 'private-repo-beta'",
                ),
            ),
        )

    def test_prefix_rebinding(self) -> None:
        for name, iri in (("al", BETA_BASE), ("rdf", ALPHA_BASE)):
            text = f"PREFIX {name}: <{iri}>\nSELECT * WHERE {{ ?s {name}:p ?o }}"
            with self.subTest(name=name):
                codes = [v.code for v in check_query(_registry(), _query(text))]
                self.assertEqual(codes, ["prefix_rebinding"])

    def test_foreign_iri_and_undeclared_prefix(self) -> None:
        text = "SELECT * WHERE { ?s <https://elsewhere.example/p> ?o . ?s ext:q ?o }"
        violations = check_query(_registry(), _query(text))
        self.assertEqual([v.code for v in violations], ["foreign_iri", "undeclared_prefix"])
        self.assertEqual(violations[1].subject, "ext:q")

    def test_duplicate_prefix_declaration(self) -> None:
        text = (
            f"PREFIX mine: <{ALPHA_BASE}>\n"
            "PREFIX mine: <https://alpha.example/vocab/>\n"
            "SELECT * WHERE { ?s mine:p ?o }"
        )
        codes = [v.code for v in check_query(_registry(), _query(text))]
        self.assertEqual(codes, ["duplicate_prefix"])

    def test_results_are_deterministic(self) -> None:
        text = (
            "PREFIX z: <https://z.example/>\nPREFIX a: <https://a.example/>\n"
            "SELECT * WHERE { ?s <https://b.example/x> ?o . ?s q:r ?o }"
        )
        first = check_query(_registry(), _query(text, schema="other"))
        second = check_query(_registry(), _query(text, schema="other"))
        self.assertEqual(first, second)
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(len(first), 5)

    def test_unknown_tenant_and_bad_arguments(self) -> None:
        registry = _registry()
        with self.assertRaisesRegex(TenantNamespaceError, "unknown tenant"):
            check_query(registry, OntologyQuery("ghost", "alpha_schema", CLEAN_QUERY))
        with self.assertRaises(TenantNamespaceError):
            check_query("registry", _query(CLEAN_QUERY))  # type: ignore[arg-type]
        with self.assertRaises(TenantNamespaceError):
            check_query(registry, CLEAN_QUERY)  # type: ignore[arg-type]

    def test_invalid_query_construction(self) -> None:
        with self.assertRaises(TenantNamespaceError):
            OntologyQuery("public-repo-alpha", "alpha_schema", "   ")
        with self.assertRaises(TenantNamespaceError):
            OntologyQuery("public-repo-alpha", None, CLEAN_QUERY)  # type: ignore[arg-type]

    def test_enforce_raises_with_report(self) -> None:
        with self.assertRaises(IsolationError) as caught:
            enforce_query(_registry(), _query(CLEAN_QUERY, schema="beta_schema"))
        error = caught.exception
        self.assertEqual(error.tenant_id, "public-repo-alpha")
        self.assertEqual(len(error.violations), 1)
        self.assertIn("1 isolation violation(s) for tenant 'public-repo-alpha'", str(error))
        self.assertIn("[schema_mismatch] beta_schema", str(error))


if __name__ == "__main__":
    unittest.main()
