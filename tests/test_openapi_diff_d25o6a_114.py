import copy
import unittest

from repo_ready.openapi_diff_d25o6a_114 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    NON_BREAKING_KINDS,
    compare_openapi,
)


def spec(paths, **components):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components:
        doc["components"] = components
    return doc


def body(schema, required=None):
    entry = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        entry["required"] = required
    return entry


def response(schema=None):
    entry = {"description": "ok"}
    if schema is not None:
        entry["content"] = {"application/json": {"schema": schema}}
    return entry


def kinds(report):
    """(kind, breaking) pairs for every change, in report order."""
    return [(c.kind, c.breaking) for c in report.changes]


def only(report):
    """The single change of a report, asserting there is exactly one."""
    assert len(report.changes) == 1, report.changes
    return report.changes[0]


BASE_USERS = spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": response(
                        {
                            "type": "object",
                            "required": ["id"],
                            "properties": {
                                "id": {"type": "string"},
                                "name": {"type": "string"},
                                "role": {"type": "string", "enum": ["admin", "user", "guest"]},
                            },
                        }
                    )
                },
            },
            "post": {
                "requestBody": body(
                    {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["admin", "user", "guest"]},
                        },
                    },
                    required=True,
                ),
                "responses": {"201": response({"type": "object", "properties": {"id": {"type": "string"}}})},
            },
        },
        "/health": {"get": {"responses": {"200": response()}}},
    }
)


def with_op(base, path, method, **fields):
    doc = copy.deepcopy(base)
    doc["paths"][path].setdefault(method, {}).update(fields)
    return doc


class TestRemovalsAreBreaking(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        del candidate["paths"]["/health"]
        report = compare_openapi(BASE_USERS, candidate)
        change = only(report)
        self.assertEqual(change.kind, "path_removed")
        self.assertEqual(change.path, "/health")
        self.assertIsNone(change.method)
        self.assertTrue(change.breaking)
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        del candidate["paths"]["/users"]["post"]
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.path, change.method), ("operation_removed", "/users", "post"))
        self.assertTrue(change.breaking)

    def test_removed_status_code_is_breaking(self):
        candidate = with_op(BASE_USERS, "/users", "post", responses={})
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.status), ("status_code_removed", "201"))
        self.assertTrue(change.breaking)

    def test_removed_response_property_is_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        schema = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        del schema["properties"]["name"]
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual(change.kind, "response_property_removed")
        self.assertEqual((change.method, change.status, change.name), ("get", "200", "name"))
        self.assertTrue(change.breaking)

    def test_removed_request_field_is_non_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        del schema["properties"]["name"]
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual(change.kind, "request_field_removed")
        self.assertFalse(change.breaking)

    def test_removed_parameter_is_non_breaking(self):
        candidate = with_op(BASE_USERS, "/users", "get", parameters=[])
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.location, change.name), ("parameter_removed", "query", "limit"))
        self.assertFalse(change.breaking)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = with_op(
            BASE_USERS,
            "/users",
            "get",
            parameters=[
                {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                {"name": "page", "in": "query", "required": True, "schema": {"type": "integer"}},
            ],
        )
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.name), ("parameter_required_added", "page"))
        self.assertTrue(change.breaking)

    def test_optional_parameter_became_required_is_breaking(self):
        candidate = with_op(
            BASE_USERS,
            "/users",
            "get",
            parameters=[{"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}}],
        )
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.location, change.name), ("parameter_required_added", "query", "limit"))
        self.assertTrue(change.breaking)

    def test_new_optional_parameter_is_non_breaking(self):
        candidate = with_op(
            BASE_USERS,
            "/users",
            "get",
            parameters=[
                {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                {"name": "sort", "in": "query", "schema": {"type": "string"}},
            ],
        )
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.name), ("parameter_added", "sort"))
        self.assertFalse(change.breaking)

    def test_required_parameter_became_optional_is_non_breaking(self):
        base = with_op(BASE_USERS, "/users", "get", parameters=[{"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}}])
        candidate = with_op(BASE_USERS, "/users", "get", parameters=[{"name": "limit", "in": "query", "required": False, "schema": {"type": "integer"}}])
        change = only(compare_openapi(base, candidate))
        self.assertEqual(change.kind, "parameter_became_optional")
        self.assertFalse(change.breaking)

    def test_path_level_parameter_is_required_for_every_operation(self):
        base = spec({"/users/{id}": {"parameters": [], "get": {"responses": {}}}})
        candidate = spec(
            {"/users/{id}": {"parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}], "get": {"responses": {}}}}
        )
        change = only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.location, change.name), ("parameter_required_added", "path", "id"))
        self.assertTrue(change.breaking)

    def test_operation_parameter_overrides_path_level_parameter(self):
        base = spec(
            {
                "/x": {
                    "parameters": [{"name": "q", "in": "query", "schema": {"type": "string"}}],
                    "get": {"parameters": [{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}]},
                }
            }
        )
        self.assertFalse(compare_openapi(base, base).changes)
        # Dropping the operation-level override leaves the optional path-level parameter in force.
        candidate = copy.deepcopy(base)
        del candidate["paths"]["/x"]["get"]["parameters"]
        change = only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("parameter_became_optional", "q", False))

    def test_parameter_ref_is_resolved(self):
        base = spec(
            {"/x": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}]}}},
            parameters={"Limit": {"name": "limit", "in": "query", "schema": {"type": "integer"}}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["parameters"]["Limit"]["required"] = True
        change = only(compare_openapi(base, candidate))
        self.assertEqual(change.kind, "parameter_required_added")


class TestAdditiveChangesAreNonBreaking(unittest.TestCase):
    def test_added_path_is_non_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        candidate["paths"]["/new"] = {"get": {"responses": {}}}
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.path, change.breaking), ("path_added", "/new", False))

    def test_added_method_is_non_breaking(self):
        candidate = with_op(BASE_USERS, "/health", "delete", responses={})
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.method, change.breaking), ("operation_added", "delete", False))

    def test_added_status_code_is_non_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        candidate["paths"]["/users"]["post"]["responses"]["409"] = response()
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.status, change.breaking), ("status_code_added", "409", False))

    def test_added_response_property_is_non_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        schema = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("response_property_added", "email", False))

    def test_added_optional_request_field_is_non_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("request_field_added", "nickname", False))

    def test_added_required_response_property_is_non_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        schema = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_property_added", False))

    def test_request_field_became_optional_is_non_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"] = ["name"]
        base = copy.deepcopy(BASE_USERS)
        base["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"] = ["name", "role"]
        change = only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("request_field_became_optional", "role", False))

    def test_request_body_became_optional_is_non_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = False
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_became_optional", False))

    def test_response_property_became_required_is_non_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        schema = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        schema["required"].append("name")
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("response_property_became_required", "name", False))


class TestRequiredAdditionsAreBreaking(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"] = ["email"]
        report = compare_openapi(BASE_USERS, candidate)
        self.assertIn(("request_field_required_added", True), kinds(report))
        self.assertTrue(report.has_breaking_changes)

    def test_optional_request_field_became_required_is_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"] = ["name", "role"]
        base = copy.deepcopy(BASE_USERS)
        base["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"] = ["name"]
        change = only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("request_field_required_added", "role", True))

    def test_request_body_became_required_is_breaking(self):
        base = copy.deepcopy(BASE_USERS)
        base["paths"]["/users"]["post"]["requestBody"]["required"] = False
        candidate = copy.deepcopy(BASE_USERS)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        change = only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_required_added", True))

    def test_response_property_became_optional_is_breaking(self):
        candidate = copy.deepcopy(BASE_USERS)
        candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["required"] = []
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("response_property_became_optional", "id", True))


class TestEnums(unittest.TestCase):
    def _role_candidate(self, values, where="request"):
        candidate = copy.deepcopy(BASE_USERS)
        if where == "request":
            candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["role"]["enum"] = values
        else:
            candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["role"]["enum"] = values
        return candidate

    def test_request_enum_gained_value_is_non_breaking(self):
        change = only(compare_openapi(BASE_USERS, self._role_candidate(["admin", "user", "guest", "owner"])))
        self.assertEqual((change.kind, change.name, change.breaking), ("request_field_enum_widened", "role", False))

    def test_request_enum_lost_value_is_breaking(self):
        change = only(compare_openapi(BASE_USERS, self._role_candidate(["admin", "user"])))
        self.assertEqual((change.kind, change.name, change.breaking), ("request_field_enum_narrowed", "role", True))
        self.assertIn("guest", change.detail)

    def test_request_enum_added_where_none_is_breaking(self):
        base = copy.deepcopy(BASE_USERS)
        del base["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["role"]["enum"]
        change = only(compare_openapi(base, self._role_candidate(["admin"])))
        self.assertEqual((change.kind, change.breaking), ("request_field_enum_narrowed", True))

    def test_request_enum_removed_is_non_breaking(self):
        base = self._role_candidate(["admin", "user"])
        candidate = copy.deepcopy(base)
        del candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["role"]["enum"]
        change = only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_field_enum_widened", False))

    def test_response_enum_lost_value_is_breaking(self):
        change = only(compare_openapi(BASE_USERS, self._role_candidate(["admin", "user"], where="response")))
        self.assertEqual((change.kind, change.status, change.breaking), ("response_property_enum_narrowed", "200", True))

    def test_response_enum_added_where_none_is_breaking(self):
        base = copy.deepcopy(BASE_USERS)
        del base["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["role"]["enum"]
        change = only(compare_openapi(base, self._role_candidate(["admin"], where="response")))
        self.assertEqual((change.kind, change.breaking), ("response_property_enum_narrowed", True))

    def test_response_enum_gained_value_is_non_breaking(self):
        change = only(compare_openapi(BASE_USERS, self._role_candidate(["admin", "user", "guest", "owner"], where="response")))
        self.assertEqual((change.kind, change.breaking), ("response_property_enum_widened", False))

    def test_parameter_enum_added_where_none_is_breaking(self):
        candidate = with_op(
            BASE_USERS,
            "/users",
            "get",
            parameters=[{"name": "limit", "in": "query", "schema": {"type": "integer", "enum": [10, 20]}}],
        )
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.location, change.name, change.breaking), ("parameter_enum_narrowed", "query", "limit", True))

    def test_parameter_enum_gained_value_is_non_breaking(self):
        base = with_op(BASE_USERS, "/users", "get", parameters=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["a"]}}])
        candidate = with_op(BASE_USERS, "/users", "get", parameters=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["a", "b"]}}])
        change = only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("parameter_enum_widened", False))

    def test_parameter_type_changed_is_breaking(self):
        candidate = with_op(BASE_USERS, "/users", "get", parameters=[{"name": "limit", "in": "query", "schema": {"type": "string"}}])
        change = only(compare_openapi(BASE_USERS, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("parameter_type_changed", "limit", True))


class TestNestedSchemas(unittest.TestCase):
    def _nested(self, inner):
        return spec(
            {
                "/orders": {
                    "post": {
                        "requestBody": body({"type": "object", "properties": {"address": inner}}),
                        "responses": {"200": response({"type": "object", "properties": {"total": {"type": "number"}}})},
                    }
                }
            }
        )

    def test_optional_nested_request_field_is_non_breaking(self):
        base = self._nested({"type": "object", "properties": {"zip": {"type": "string"}}})
        candidate = self._nested({"type": "object", "properties": {"zip": {"type": "string"}, "line2": {"type": "string"}}})
        change = only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("request_field_added", "address.line2", False))

    def test_required_nested_request_field_is_breaking(self):
        base = self._nested({"type": "object", "properties": {"zip": {"type": "string"}}})
        candidate = self._nested({"type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]})
        change = only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("request_field_required_added", "address.zip", True))

    def test_nested_type_change_is_breaking(self):
        base = self._nested({"type": "object", "properties": {"zip": {"type": "string"}}})
        candidate = self._nested({"type": "object", "properties": {"zip": {"type": "integer"}}})
        change = only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("request_field_type_changed", "address.zip", True))

    def test_nested_enum_narrowed_is_breaking(self):
        base = self._nested({"type": "object", "properties": {"country": {"type": "string", "enum": ["DE", "FR"]}}})
        candidate = self._nested({"type": "object", "properties": {"country": {"type": "string", "enum": ["DE"]}}})
        change = only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("request_field_enum_narrowed", "address.country", True))

    def test_removed_nested_fields_are_reported_under_their_parent(self):
        base = self._nested({"type": "object", "properties": {"zip": {"type": "string"}, "city": {"type": "string"}}})
        candidate = self._nested({"type": "string"})
        report = compare_openapi(base, candidate)
        removed = [c.name for c in report.changes if c.kind == "request_field_removed"]
        self.assertEqual(removed, ["address.city", "address.zip"])
        self.assertIn(("request_field_type_changed", True), kinds(report))

    def test_array_item_fields_are_compared(self):
        def array_spec(item):
            return spec({"/x": {"post": {"requestBody": body({"type": "array", "items": item}), "responses": {}}}})

        item = {"type": "object", "properties": {"sku": {"type": "string"}}}
        base = array_spec(item)
        candidate = array_spec({**item, "required": ["sku"]})
        change = only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("request_field_required_added", "[].sku", True))

    def test_ref_schemas_are_resolved(self):
        schemas = {"Address": {"type": "object", "properties": {"zip": {"type": "string"}}}}
        base = spec(
            {"/o": {"post": {"requestBody": body({"type": "object", "properties": {"address": {"$ref": "#/components/schemas/Address"}}}), "responses": {}}}},
            schemas=schemas,
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Address"]["required"] = ["zip"]
        change = only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("request_field_required_added", "address.zip", True))

    def test_recursive_schema_terminates(self):
        schemas = {"Node": {"type": "object", "properties": {"value": {"type": "string"}, "child": {"$ref": "#/components/schemas/Node"}}}}
        base = spec({"/n": {"get": {"responses": {"200": response({"$ref": "#/components/schemas/Node"})}}}}, schemas=schemas)
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["value"]["type"] = "integer"
        change = only(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("response_property_type_changed", "value", True))

    def test_unsupported_ref_raises(self):
        base = spec({"/n": {"get": {"responses": {"200": response({"$ref": "other.yaml#/Node"})}}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)


class TestReportContract(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = compare_openapi(BASE_USERS, copy.deepcopy(BASE_USERS))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_only_additive_changes_pass_the_gate(self):
        candidate = copy.deepcopy(BASE_USERS)
        candidate["paths"]["/new"] = {"get": {"responses": {"200": response()}}}
        report = compare_openapi(BASE_USERS, candidate)
        self.assertTrue(report.changes)
        self.assertIs(report.has_breaking_changes, False)
        self.assertEqual(report.breaking_changes, ())

    def test_breaking_change_fails_the_gate(self):
        candidate = copy.deepcopy(BASE_USERS)
        del candidate["paths"]["/health"]
        report = compare_openapi(BASE_USERS, candidate)
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual([c.kind for c in report.breaking_changes], ["path_removed"])

    def test_changes_are_sorted_and_independent_of_key_order(self):
        candidate = copy.deepcopy(BASE_USERS)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users"]["post"]
        candidate["paths"]["/aaa"] = {"get": {"responses": {}}}
        reordered = dict(reversed(list(candidate.items())))
        report = compare_openapi(BASE_USERS, candidate)
        self.assertEqual(report.changes, compare_openapi(BASE_USERS, reordered).changes)
        keys = [c.sort_key() for c in report.changes]
        self.assertEqual(keys, sorted(keys))

    def test_kind_tables_cover_every_kind_once(self):
        self.assertFalse(BREAKING_KINDS & NON_BREAKING_KINDS)
        self.assertEqual(CHANGE_KINDS, tuple(sorted(BREAKING_KINDS | NON_BREAKING_KINDS)))

    def test_non_mapping_document_is_rejected(self):
        with self.assertRaises(TypeError):
            compare_openapi([], BASE_USERS)


if __name__ == "__main__":
    unittest.main()
