import copy
import unittest

from repo_ready.openapi_diff_d27n2_088 import CHANGE_KINDS, ApiChange, compare_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


def _user():
    return {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "name": {"type": "string"},
            "address": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
            },
        },
    }


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query"},
                    {"name": "status", "in": "query", "schema": {"enum": ["active", "banned"]}},
                ],
                "responses": {"200": _json({"type": "array", "items": _user()}), "400": {}},
            },
            "post": {
                "requestBody": _json(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"enum": ["admin", "member"]},
                            "address": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                            },
                        },
                    }
                ),
                "responses": {"201": _json(_user())},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json(_user())}},
            "delete": {"responses": {"204": {}}},
        },
        "/health": {"get": {"responses": {"200": {}}}},
    }
)


def _rows(diff):
    return [(c.kind, c.path, c.method, c.target) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_missing_paths(self) -> None:
        self.assertEqual(compare_openapi({}, {"paths": {}}).changes, ())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_and_operation(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _rows(diff),
            [
                ("path_removed", "/health", None, None),
                ("operation_removed", "/users/{id}", "delete", None),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["get"]["responses"]["400"]
        self.assertEqual(
            _rows(compare_openapi(BASE, candidate)),
            [("response_removed", "/users", "get", "responses.400")],
        )

    def test_removed_response_property(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["properties"]["name"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _rows(diff), [("response_property_removed", "/users/{id}", "get", "responses.200.name")]
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_request_field_is_not_reported(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]
        del schema["schema"]["properties"]["role"]
        self.assertEqual(compare_openapi(BASE, candidate).changes, ())


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _rows(diff), [("required_parameter_added", "/users", "get", "parameters.header.X-Tenant")]
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _rows(compare_openapi(BASE, candidate)),
            [("parameter_became_required", "/users", "get", "parameters.query.limit")],
        )

    def test_new_path_level_path_parameter_is_required(self) -> None:
        base = _spec({"/a": {"get": {}}})
        candidate = _spec({"/a": {"parameters": [{"name": "v", "in": "path"}], "get": {}}})
        self.assertEqual(
            _rows(compare_openapi(base, candidate)),
            [("required_parameter_added", "/a", "get", "parameters.path.v")],
        )

    def test_referenced_parameter(self) -> None:
        components = {"parameters": {"Page": {"name": "page", "in": "query", "required": True}}}
        base = _spec({"/a": {"get": {}}}, components=components)
        candidate = _spec(
            {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Page"}]}}},
            components=components,
        )
        self.assertEqual(
            _rows(compare_openapi(base, candidate)),
            [("required_parameter_added", "/a", "get", "parameters.query.page")],
        )

    def test_narrowed_parameter_enum(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][1]["schema"]["enum"] = ["active"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _rows(diff), [("enum_narrowed", "/users", "get", "parameters.query.status")]
        )
        self.assertIn("'banned'", diff.changes[0].message)


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_changes_are_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        paths = candidate["paths"]
        paths["/status"] = {"get": {}}
        paths["/health"]["head"] = {}
        paths["/users"]["get"]["parameters"].append({"name": "sort", "in": "query"})
        paths["/users"]["get"]["responses"]["404"] = {}
        body = paths["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        body["properties"]["nickname"] = {"type": "string"}
        body["properties"]["role"]["enum"].append("guest")
        paths["/users/{id}"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "properties"
        ]["email"] = {"type": "string"}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _rows(diff),
            [
                ("operation_added", "/health", "head", None),
                ("path_added", "/status", None, None),
                ("optional_parameter_added", "/users", "get", "parameters.query.sort"),
                ("response_added", "/users", "get", "responses.404"),
                ("optional_request_field_added", "/users", "post", "requestBody.nickname"),
                ("enum_widened", "/users", "post", "requestBody.role"),
                ("response_property_added", "/users/{id}", "get", "responses.200.email"),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(diff.breaking_changes, ())

    def test_new_required_request_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        body = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]
        body["schema"]["properties"]["email"] = {"type": "string"}
        body["schema"]["required"] = ["name", "email", "role"]
        self.assertEqual(
            _rows(compare_openapi(BASE, candidate)),
            [
                ("required_request_field_added", "/users", "post", "requestBody.email"),
                ("request_field_became_required", "/users", "post", "requestBody.role"),
            ],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_and_response_fields(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country"]
        items = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["items"]
        del items["properties"]["address"]["properties"]["zip"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _rows(diff),
            [
                ("response_property_removed", "/users", "get", "responses.200[].address.zip"),
                ("required_request_field_added", "/users", "post", "requestBody.address.country"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_enum_narrowed_through_ref(self) -> None:
        def document(roles):
            return _spec(
                {"/a": {"post": {"requestBody": _json({"$ref": "#/components/schemas/Body"})}}},
                components={
                    "schemas": {
                        "Body": {"properties": {"user": {"$ref": "#/components/schemas/User"}}},
                        "User": {"properties": {"role": {"enum": roles}}},
                    }
                },
            )

        self.assertEqual(
            _rows(compare_openapi(document(["a", "b"]), document(["a"]))),
            [("enum_narrowed", "/a", "post", "requestBody.user.role")],
        )

    def test_recursive_schema_terminates(self) -> None:
        def document(extra):
            node = {"properties": {"child": {"$ref": "#/components/schemas/Node"}, **extra}}
            return _spec(
                {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
                components={"schemas": {"Node": node}},
            )

        diff = compare_openapi(document({"label": {}}), document({}))
        self.assertEqual(
            _rows(diff), [("response_property_removed", "/tree", "get", "responses.200.label")]
        )


class TestOutput(unittest.TestCase):
    def test_order_is_deterministic(self) -> None:
        candidate = {"paths": {}}
        first = compare_openapi(BASE, candidate)
        reordered = _spec(dict(reversed(list(BASE["paths"].items()))))
        self.assertEqual(first, compare_openapi(reordered, candidate))
        self.assertEqual(
            [c.path for c in first.changes], ["/health", "/users", "/users/{id}"]
        )

    def test_to_dict(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        self.assertEqual(
            compare_openapi(BASE, candidate).to_dict(),
            {
                "has_breaking_changes": True,
                "changes": [
                    {
                        "kind": "path_removed",
                        "breaking": True,
                        "path": "/health",
                        "method": None,
                        "target": None,
                        "message": "path /health was removed",
                    }
                ],
            },
        )

    def test_change_breaking_flag_matches_kind(self) -> None:
        change = ApiChange("enum_widened", CHANGE_KINDS["enum_widened"], "/a", "get", "x", "m")
        self.assertFalse(change.breaking)
        self.assertTrue(CHANGE_KINDS["enum_narrowed"])


class TestErrors(unittest.TestCase):
    def test_non_mapping_document(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], BASE)

    def test_malformed_paths(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, BASE)

    def test_unresolved_ref(self) -> None:
        base = _spec({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        candidate = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Q"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, candidate)


if __name__ == "__main__":
    unittest.main()
