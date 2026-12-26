import copy
import unittest

from repo_ready.openapi_diff_d26o8b_089 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": _json(
                        {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "name": {"type": "string"},
                                },
                            },
                        }
                    )
                },
            },
            "post": {
                "requestBody": _json(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                            "address": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string"},
                                    "zip": {"type": "string"},
                                },
                            },
                        },
                    }
                ),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/health": {"get": {"responses": {"200": {}}}},
    },
    components={
        "schemas": {
            "User": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "email": {"type": "string"}},
            }
        }
    },
)


def _summary(result):
    return [(c.severity, c.kind, c.path, c.method, c.location) for c in result.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_empty_documents(self) -> None:
        self.assertEqual(diff_openapi({}, {"paths": {}}).changes, ())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(result), [(BREAKING, "path_removed", "/health", None, "")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "operation_removed", "/users", "post", "")],
        )

    def test_removed_response_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "response_removed", "/users", "post", "response 400")],
        )

    def test_removed_response_property_through_ref(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                (
                    BREAKING, "response_property_removed", "/users", "post",
                    "response 201 application/json email",
                )
            ],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "required_parameter_added", "/users", "get", "header parameter tenant")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "required_parameter_added", "/users", "get", "query parameter limit")],
        )

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [(NON_BREAKING, "optional_parameter_added", "/users", "get", "query parameter q")],
        )
        self.assertFalse(result.has_breaking_changes)


class TestRequestFields(unittest.TestCase):
    def _body(self, document):
        return document["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._body(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [
                (
                    NON_BREAKING, "optional_request_field_added", "/users", "post",
                    "request application/json nickname",
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        body = self._body(candidate)
        body["properties"]["email"] = {"type": "string"}
        body["required"].append("email")
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                (
                    BREAKING, "required_request_field_added", "/users", "post",
                    "request application/json email",
                )
            ],
        )

    def test_narrowed_enum_is_breaking_widened_is_not(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._body(candidate)["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.severity, c.kind, c.message) for c in result.changes],
            [
                (
                    BREAKING, "enum_narrowed",
                    "request application/json role no longer allows ['guest']",
                ),
                (NON_BREAKING, "enum_widened", "request application/json role now allows ['owner']"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_fields(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["zip"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                (
                    NON_BREAKING, "optional_request_field_added", "/users", "post",
                    "request application/json address.country",
                ),
                (
                    BREAKING, "required_request_field_added", "/users", "post",
                    "request application/json address.zip",
                ),
            ],
        )

    def test_array_item_properties(self) -> None:
        candidate = copy.deepcopy(BASE)
        items = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["items"]
        del items["properties"]["name"]
        items["properties"]["age"] = {"type": "integer"}
        items["properties"]["id"] = {"type": "integer"}
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                (
                    NON_BREAKING, "response_property_added", "/users", "get",
                    "response 200 application/json [].age",
                ),
                (
                    BREAKING, "type_changed", "/users", "get",
                    "response 200 application/json [].id",
                ),
                (
                    BREAKING, "response_property_removed", "/users", "get",
                    "response 200 application/json [].name",
                ),
            ],
        )

    def test_recursive_schema_terminates(self) -> None:
        node = {
            "type": "object",
            "properties": {"child": {"$ref": "#/components/schemas/Node"}},
        }
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        self.assertEqual(
            _summary(diff_openapi(base, candidate)),
            [
                (
                    NON_BREAKING, "response_property_added", "/tree", "get",
                    "response 200 application/json label",
                ),
            ],
        )


class TestOrderingAndVerdict(unittest.TestCase):
    def test_changes_sorted_and_deterministic(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        candidate["paths"]["/admin"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users"]["delete"] = {"responses": {"204": {}}}
        candidate["paths"]["/users"]["get"]["responses"]["404"] = {}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [
                (NON_BREAKING, "path_added", "/admin", None, ""),
                (BREAKING, "path_removed", "/health", None, ""),
                (NON_BREAKING, "response_added", "/users", "get", "response 404"),
                (NON_BREAKING, "operation_added", "/users", "delete", ""),
            ],
        )
        self.assertEqual(result, diff_openapi(BASE, candidate))
        self.assertEqual([c.kind for c in result.breaking_changes], ["path_removed"])
        self.assertTrue(all(isinstance(c, ApiChange) for c in result.changes))

    def test_rejects_non_mapping_document(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


if __name__ == "__main__":
    unittest.main()
