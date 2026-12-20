import copy
import json
import unittest

from repo_ready.openapi_breaking_change_differ import (
    CHANGE_KINDS,
    OpenApiChange,
    diffOpenApiBreakingChanges,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


BASE = _spec(
    {
        "/users": {
            "get": {"parameters": [{"name": "limit", "in": "query"}]},
            "post": {},
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {},
            "delete": {},
        },
        "/health": {"get": {}},
    }
)


def _kinds(changes):
    return [(c.kind, c.path, c.method, c.location, c.parameter) for c in changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        self.assertEqual(diffOpenApiBreakingChanges(BASE, copy.deepcopy(BASE)), [])

    def test_empty_and_missing_paths(self) -> None:
        self.assertEqual(diffOpenApiBreakingChanges({}, {}), [])
        self.assertEqual(diffOpenApiBreakingChanges(_spec({}), {"openapi": "3.0.3"}), [])

    def test_additions_are_not_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/orders"] = {"get": {}}
        after["paths"]["/health"]["head"] = {}
        after["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        self.assertEqual(diffOpenApiBreakingChanges(BASE, after), [])

    def test_parameter_becoming_optional_or_removed_is_not_breaking(self) -> None:
        before = _spec({"/a": {"get": {"parameters": [
            {"name": "x", "in": "query", "required": True},
            {"name": "y", "in": "header", "required": True},
        ]}}})
        after = _spec({"/a": {"get": {"parameters": [{"name": "x", "in": "query"}]}}})
        self.assertEqual(diffOpenApiBreakingChanges(before, after), [])


class TestBreakingChanges(unittest.TestCase):
    def test_removed_path(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]
        changes = diffOpenApiBreakingChanges(BASE, after)
        self.assertEqual(changes, [
            OpenApiChange("path_removed", "/users/{id}", None, None, None,
                          "path /users/{id} was removed"),
        ])

    def test_removed_operation(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]
        changes = diffOpenApiBreakingChanges(BASE, after)
        self.assertEqual(_kinds(changes), [("operation_removed", "/users", "post", None, None)])
        self.assertEqual(changes[0].message, "operation POST /users was removed")

    def test_new_required_parameter(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/health"]["get"]["parameters"] = [
            {"name": "X-Token", "in": "header", "required": True}
        ]
        changes = diffOpenApiBreakingChanges(BASE, after)
        self.assertEqual(
            _kinds(changes),
            [("required_parameter_added", "/health", "get", "header", "X-Token")],
        )
        self.assertEqual(
            changes[0].message, "operation GET /health now requires header parameter 'X-Token'"
        )

    def test_optional_parameter_becoming_required(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _kinds(diffOpenApiBreakingChanges(BASE, after)),
            [("required_parameter_added", "/users", "get", "query", "limit")],
        )

    def test_same_name_in_other_location_is_a_new_parameter(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "limit", "in": "header", "required": True}
        )
        self.assertEqual(
            _kinds(diffOpenApiBreakingChanges(BASE, after)),
            [("required_parameter_added", "/users", "get", "header", "limit")],
        )

    def test_required_must_be_literal_true(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"][0]["required"] = "yes"
        self.assertEqual(diffOpenApiBreakingChanges(BASE, after), [])

    def test_path_parameters_are_always_required(self) -> None:
        before = _spec({"/a/{id}": {"get": {}}})
        after = _spec({"/a/{id}": {"get": {"parameters": [{"name": "id", "in": "path"}]}}})
        self.assertEqual(
            _kinds(diffOpenApiBreakingChanges(before, after)),
            [("required_parameter_added", "/a/{id}", "get", "path", "id")],
        )

    def test_renamed_path_template_is_a_removed_path(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users/{user_id}"] = after["paths"].pop("/users/{id}")
        self.assertEqual(
            _kinds(diffOpenApiBreakingChanges(BASE, after)),
            [("path_removed", "/users/{id}", None, None, None)],
        )

    def test_removed_path_does_not_report_its_operations(self) -> None:
        changes = diffOpenApiBreakingChanges(BASE, _spec({}))
        self.assertEqual([c.kind for c in changes], ["path_removed"] * 3)
        self.assertEqual([c.path for c in changes], ["/health", "/users", "/users/{id}"])


class TestParameterInheritance(unittest.TestCase):
    def test_path_level_required_parameter_applies_to_every_operation(self) -> None:
        before = _spec({"/a": {"get": {}, "put": {}}})
        after = _spec({"/a": {
            "parameters": [{"name": "tenant", "in": "query", "required": True}],
            "get": {},
            "put": {},
        }})
        self.assertEqual(
            _kinds(diffOpenApiBreakingChanges(before, after)),
            [
                ("required_parameter_added", "/a", "get", "query", "tenant"),
                ("required_parameter_added", "/a", "put", "query", "tenant"),
            ],
        )

    def test_operation_overrides_path_level_parameter(self) -> None:
        before = _spec({"/a": {"get": {}}})
        after = _spec({"/a": {
            "parameters": [{"name": "tenant", "in": "query", "required": True}],
            "get": {"parameters": [{"name": "tenant", "in": "query", "required": False}]},
        }})
        self.assertEqual(diffOpenApiBreakingChanges(before, after), [])

    def test_moving_parameter_to_path_level_is_not_breaking(self) -> None:
        before = _spec({"/a": {"get": {"parameters": [
            {"name": "t", "in": "query", "required": True}
        ]}}})
        after = _spec({"/a": {
            "parameters": [{"name": "t", "in": "query", "required": True}],
            "get": {},
        }})
        self.assertEqual(diffOpenApiBreakingChanges(before, after), [])

    def test_non_operation_keys_are_ignored(self) -> None:
        before = _spec({"/a": {"get": {}, "summary": "s", "x-internal": {}}})
        after = _spec({"/a": {"get": {}}})
        self.assertEqual(diffOpenApiBreakingChanges(before, after), [])


class TestReferences(unittest.TestCase):
    def test_components_parameter_ref(self) -> None:
        components = {"parameters": {"Page": {"name": "page", "in": "query", "required": True}}}
        before = _spec({"/a": {"get": {}}}, components=components)
        after = _spec(
            {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Page"}]}}},
            components=components,
        )
        self.assertEqual(
            _kinds(diffOpenApiBreakingChanges(before, after)),
            [("required_parameter_added", "/a", "get", "query", "page")],
        )

    def test_swagger2_ref_chain_and_escaped_pointer(self) -> None:
        document = {
            "swagger": "2.0",
            "parameters": {
                "a/b": {"$ref": "#/parameters/Real"},
                "Real": {"name": "k", "in": "query", "required": True},
            },
            "paths": {"/a": {"get": {"parameters": [{"$ref": "#/parameters/a~1b"}]}}},
        }
        before = {"swagger": "2.0", "paths": {"/a": {"get": {}}}}
        self.assertEqual(
            _kinds(diffOpenApiBreakingChanges(before, document)),
            [("required_parameter_added", "/a", "get", "query", "k")],
        )

    def test_unresolved_external_and_circular_refs_raise(self) -> None:
        before = _spec({"/a": {"get": {}}})
        for ref, extra in (
            ("#/components/parameters/Missing", {}),
            ("other.json#/Page", {}),
            ("#/components/parameters/A",
             {"components": {"parameters": {"A": {"$ref": "#/components/parameters/A"}}}}),
        ):
            after = _spec({"/a": {"get": {"parameters": [{"$ref": ref}]}}}, **extra)
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                diffOpenApiBreakingChanges(before, after)


class TestInputsAndOrdering(unittest.TestCase):
    def test_accepts_json_text_and_bytes(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        expected = diffOpenApiBreakingChanges(BASE, after)
        self.assertEqual(
            diffOpenApiBreakingChanges(json.dumps(BASE), json.dumps(after).encode()), expected
        )

    def test_does_not_mutate_inputs(self) -> None:
        before = copy.deepcopy(BASE)
        diffOpenApiBreakingChanges(before, _spec({}))
        self.assertEqual(before, BASE)

    def test_order_is_deterministic(self) -> None:
        before = _spec({
            "/b": {"post": {}, "get": {}},
            "/a": {"get": {}, "delete": {}},
            "/c": {"get": {}},
        })
        after = _spec({
            "/a": {"get": {"parameters": [
                {"name": "z", "in": "query", "required": True},
                {"name": "a", "in": "query", "required": True},
                {"name": "h", "in": "header", "required": True},
            ]}},
            "/b": {"get": {}},
        })
        expected = [
            ("required_parameter_added", "/a", "get", "header", "h"),
            ("required_parameter_added", "/a", "get", "query", "a"),
            ("required_parameter_added", "/a", "get", "query", "z"),
            ("operation_removed", "/a", "delete", None, None),
            ("operation_removed", "/b", "post", None, None),
            ("path_removed", "/c", None, None, None),
        ]
        self.assertEqual(_kinds(diffOpenApiBreakingChanges(before, after)), expected)
        reordered = _spec(dict(reversed(list(before["paths"].items()))))
        self.assertEqual(_kinds(diffOpenApiBreakingChanges(reordered, after)), expected)

    def test_change_kinds_and_to_dict(self) -> None:
        self.assertEqual(
            CHANGE_KINDS, ("path_removed", "operation_removed", "required_parameter_added")
        )
        change = OpenApiChange("operation_removed", "/a", "get", None, None, "m")
        self.assertEqual(change.to_dict(), {
            "kind": "operation_removed", "path": "/a", "method": "get",
            "parameter": None, "location": None, "message": "m",
        })

    def test_invalid_documents(self) -> None:
        with self.assertRaises(ValueError):
            diffOpenApiBreakingChanges("{not json", {})
        with self.assertRaises(TypeError):
            diffOpenApiBreakingChanges([], {})
        with self.assertRaises(TypeError):
            diffOpenApiBreakingChanges({}, None)
        for bad in (
            {"paths": []},
            {"paths": {"/a": "nope"}},
            {"paths": {"/a": {"get": []}}},
            {"paths": {"/a": {"get": {"parameters": {}}}}},
            {"paths": {"/a": {"get": {"parameters": ["x"]}}}},
            {"paths": {"/a": {"get": {"parameters": [{"name": "x"}]}}}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                diffOpenApiBreakingChanges({"paths": {"/a": {"get": {}}}}, bad)


if __name__ == "__main__":
    unittest.main()
