import copy
import unittest

from repo_ready.openapi_diff_d27n2_127 import CHANGE_KINDS, ApiChange, diff_openapi


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {"200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}})},
            },
            "post": {
                "requestBody": _json(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["admin", "member"]},
                            "address": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                            },
                        },
                    }
                ),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {}}},
        },
        "/health": {"get": {"responses": {"200": {}}}},
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"email": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _kinds(diff):
    return [(c.kind, c.path, c.method, c.location, c.field) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi("{}", BASE)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_endpoint_and_operation(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("endpoint_removed", "/health", "", "", ""),
                ("operation_removed", "/users/{id}", "delete", "", ""),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("response_removed", "/users", "post", "response 400", ""),
                ("response_added", "/users", "post", "response 409", ""),
            ],
        )
        self.assertEqual([c.breaking for c in diff.changes], [True, False])

    def test_removed_nested_response_property_through_ref(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["avatar"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("response_property_removed", "/users", "get", "response 200 application/json", "[].profile.avatar"),
                ("response_property_removed", "/users", "post", "response 201 application/json", "profile.avatar"),
                ("response_property_removed", "/users/{id}", "get", "response 200 application/json", "profile.avatar"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff), [("required_parameter_added", "/users", "get", "header parameter tenant", "")]
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff), [("parameter_became_required", "/users", "get", "query parameter limit", "")]
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff), [("optional_parameter_added", "/users", "get", "query parameter q", "")]
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_path_level_parameter_applies_to_every_operation(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "X-Org", "in": "header", "required": True}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.method) for c in diff.changes],
            [("required_parameter_added", "get"), ("required_parameter_added", "delete")],
        )

    def test_parameter_enum_narrowed(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50, 100]}
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50]}
        self.assertEqual(
            _kinds(diff_openapi(base, candidate)),
            [("enum_narrowed", "/users", "get", "query parameter limit", "")],
        )


class TestRequestSchema(unittest.TestCase):
    def _body(self, document):
        return document["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._body(candidate)["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("optional_request_field_added", "/users", "post", "request application/json", "nickname")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        body = self._body(candidate)
        body["properties"]["email"] = {"type": "string"}
        body["required"].append("email")
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [("required_request_field_added", "/users", "post", "request application/json", "email")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_field_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = self._body(candidate)["properties"]["address"]
        address["required"] = ["city"]
        address["properties"]["zip"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("request_field_became_required", "/users", "post", "request application/json", "address.city"),
                ("optional_request_field_added", "/users", "post", "request application/json", "address.zip"),
            ],
        )

    def test_enum_narrowed_and_widened(self) -> None:
        narrowed = copy.deepcopy(BASE)
        self._body(narrowed)["properties"]["role"]["enum"] = ["member"]
        self.assertEqual(
            _kinds(diff_openapi(BASE, narrowed)),
            [("enum_narrowed", "/users", "post", "request application/json", "role")],
        )
        widened = copy.deepcopy(BASE)
        self._body(widened)["properties"]["role"]["enum"].append("guest")
        diff = diff_openapi(BASE, widened)
        self.assertEqual(
            _kinds(diff), [("enum_widened", "/users", "post", "request application/json", "role")]
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_adding_enum_to_unconstrained_field_narrows_it(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._body(candidate)["properties"]["name"]["enum"] = ["a"]
        self.assertEqual(
            [c.kind for c in diff_openapi(BASE, candidate).changes], ["enum_narrowed"]
        )


class TestAdditions(unittest.TestCase):
    def test_new_endpoint_operation_and_response_property(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/teams"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        candidate["components"]["schemas"]["User"]["properties"]["created"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.path, c.method) for c in diff.changes],
            [
                ("operation_added", "/health", "head"),
                ("endpoint_added", "/teams", ""),
                ("response_property_added", "/users", "get"),
                ("response_property_added", "/users", "post"),
                ("response_property_added", "/users/{id}", "get"),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)


class TestDeterminism(unittest.TestCase):
    def test_order_independent_of_insertion_order(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "a", "in": "query", "required": True})
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "b", "in": "query"})
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        reordered["paths"]["/users"]["get"]["parameters"].reverse()
        first, second = diff_openapi(BASE, candidate), diff_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertEqual(first.changes, tuple(sorted(first.changes, key=lambda c: (c.path, c.location))))

    def test_to_dict_and_kind_table(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        payload = diff_openapi(BASE, candidate).to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["message"], "/health: endpoint removed")
        self.assertIsInstance(diff_openapi(BASE, candidate).changes[0], ApiChange)
        self.assertTrue(CHANGE_KINDS["response_property_removed"])
        self.assertFalse(CHANGE_KINDS["optional_request_field_added"])


class TestRefs(unittest.TestCase):
    def test_recursive_schema_terminates(self) -> None:
        def document():
            return {
                "paths": {"/n": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
                "components": {
                    "schemas": {
                        "Node": {
                            "type": "object",
                            "properties": {"next": {"$ref": "#/components/schemas/Node"}, "v": {}},
                        }
                    }
                },
            }

        candidate = document()
        del candidate["components"]["schemas"]["Node"]["properties"]["v"]
        self.assertEqual(
            [c.field for c in diff_openapi(document(), candidate).changes], ["v"]
        )

    def test_external_ref_rejected(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["get"]["responses"]["200"] = {"$ref": "other.yaml#/R"}
        with self.assertRaises(ValueError):
            diff_openapi(BASE, candidate)


if __name__ == "__main__":
    unittest.main()
