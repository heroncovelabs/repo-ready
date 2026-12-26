import copy
import unittest

from repo_ready.openapi_diff_d26o7a_114 import ChangeRecord, OpenApiDiff, compare_openapi


def _doc(paths, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components is not None:
        doc["components"] = {"schemas": components}
    return doc


def _body_op(schema, required=None, responses=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    op = {"requestBody": body, "responses": responses or {"200": {"description": "ok"}}}
    return op


def _resp_op(schema, status="200"):
    return {
        "responses": {
            status: {"description": "ok", "content": {"application/json": {"schema": schema}}}
        }
    }


def _param_op(params):
    return {"parameters": params, "responses": {"200": {"description": "ok"}}}


def _one(result, kind):
    """Return the single change of ``kind``; fail if there is not exactly one."""
    found = [c for c in result.changes if c.kind == kind]
    if len(found) != 1:
        raise AssertionError(f"expected one {kind}, got {[c.kind for c in result.changes]}")
    return found[0]


def _run(base, cand):
    return compare_openapi(_doc(base), _doc(cand))


class TestEndpoints(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        base = {"/a": {"get": _resp_op({"type": "string"})}}
        result = _run(base, copy.deepcopy(base))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        base = {"/a": {"get": {}}, "/b": {"get": {}}}
        result = _run(base, {"/a": {"get": {}}})
        change = _one(result, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/b")
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_is_not_breaking(self) -> None:
        result = _run({"/a": {"get": {}}}, {"/a": {"get": {}}, "/b": {"get": {}}})
        self.assertFalse(_one(result, "path_added").breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        base = {"/a": {"get": {}, "delete": {}}}
        result = _run(base, {"/a": {"get": {}}})
        change = _one(result, "operation_removed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.path, change.method), ("/a", "delete"))

    def test_added_method_is_not_breaking(self) -> None:
        base = {"/a": {"get": {}}}
        result = _run(base, {"/a": {"get": {}, "post": {}}})
        change = _one(result, "operation_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.method, "post")

    def test_changes_are_sorted_and_list_all_kinds(self) -> None:
        base = {"/b": {"get": {}}, "/a": {"get": {}}}
        cand = {"/c": {"get": {}}, "/a": {"post": {}}}
        result = _run(base, cand)
        self.assertIsInstance(result, OpenApiDiff)
        self.assertTrue(all(isinstance(c, ChangeRecord) for c in result.changes))
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in result.changes],
            [
                ("/a", "get", "operation_removed"),
                ("/a", "post", "operation_added"),
                ("/b", "", "path_removed"),
                ("/c", "", "path_added"),
            ],
        )


class TestResponses(unittest.TestCase):
    def test_removed_status_code_is_breaking(self) -> None:
        base = {"/a": {"get": {"responses": {"200": {"description": "ok"},
                                             "404": {"description": "nf"}}}}}
        cand = {"/a": {"get": {"responses": {"200": {"description": "ok"}}}}}
        change = _one(_run(base, cand), "response_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "response:404")

    def test_added_status_code_is_not_breaking(self) -> None:
        base = {"/a": {"get": {"responses": {"200": {"description": "ok"}}}}}
        cand = {"/a": {"get": {"responses": {"200": {"description": "ok"},
                                             "404": {"description": "nf"}}}}}
        change = _one(_run(base, cand), "response_added")
        self.assertFalse(change.breaking)
        self.assertFalse(_run(base, cand).has_breaking_changes)

    def test_removed_response_property_is_breaking(self) -> None:
        base = {"/a": {"get": _resp_op({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})}}
        cand = {"/a": {"get": _resp_op({"type": "object", "properties": {"id": {"type": "string"}}})}}
        change = _one(_run(base, cand), "response_property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "name")
        self.assertEqual(change.location, "response:200:application/json")

    def test_added_response_property_is_not_breaking(self) -> None:
        base = {"/a": {"get": _resp_op({"type": "object", "properties": {"id": {"type": "string"}}})}}
        cand = {"/a": {"get": _resp_op({"type": "object", "properties": {
            "id": {"type": "string"}, "created": {"type": "string"}}})}}
        change = _one(_run(base, cand), "response_property_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.field, "created")

    def test_response_property_became_optional_is_breaking(self) -> None:
        base = {"/a": {"get": _resp_op({"type": "object", "properties": {"id": {"type": "string"}},
                                "required": ["id"]})}}
        cand = {"/a": {"get": _resp_op({"type": "object", "properties": {"id": {"type": "string"}}})}}
        self.assertTrue(_one(_run(base, cand), "response_property_became_optional").breaking)

    def test_response_property_became_required_is_not_breaking(self) -> None:
        base = {"/a": {"get": _resp_op({"type": "object", "properties": {"id": {"type": "string"}}})}}
        cand = {"/a": {"get": _resp_op({"type": "object", "properties": {"id": {"type": "string"}},
                                "required": ["id"]})}}
        self.assertFalse(_one(_run(base, cand), "response_property_became_required").breaking)

    def test_response_enum_narrowed_is_breaking(self) -> None:
        base = {"/a": {"get": _resp_op({"type": "string", "enum": ["a", "b", "c"]})}}
        cand = {"/a": {"get": _resp_op({"type": "string", "enum": ["a", "b"]})}}
        change = _one(_run(base, cand), "enum_value_removed")
        self.assertTrue(change.breaking)
        self.assertIn("'c'", change.message)

    def test_response_enum_gained_value_is_not_breaking(self) -> None:
        base = {"/a": {"get": _resp_op({"type": "string", "enum": ["a"]})}}
        cand = {"/a": {"get": _resp_op({"type": "string", "enum": ["a", "b"]})}}
        self.assertFalse(_one(_run(base, cand), "enum_value_added").breaking)

    def test_response_media_type_removed_is_breaking(self) -> None:
        base = {"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "string"}},
            "text/plain": {"schema": {"type": "string"}}}}}}}}
        cand = {"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "string"}}}}}}}}
        self.assertTrue(_one(_run(base, cand), "response_media_type_removed").breaking)


class TestParameters(unittest.TestCase):
    def test_newly_required_parameter_is_breaking(self) -> None:
        base = {"/a": {"get": _param_op([{"name": "q", "in": "query"}])}}
        cand = {"/a": {"get": _param_op([{"name": "q", "in": "query"},
                                         {"name": "page", "in": "query", "required": True,
                                          "schema": {"type": "integer"}}])}}
        change = _one(_run(base, cand), "parameter_added_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "parameter:query:page")

    def test_added_optional_parameter_is_not_breaking(self) -> None:
        base = {"/a": {"get": _param_op([])}}
        cand = {"/a": {"get": _param_op([{"name": "page", "in": "query"}])}}
        self.assertFalse(_one(_run(base, cand), "parameter_added").breaking)

    def test_parameter_became_required_is_breaking(self) -> None:
        base = {"/a": {"get": _param_op([{"name": "q", "in": "query", "required": False}])}}
        cand = {"/a": {"get": _param_op([{"name": "q", "in": "query", "required": True}])}}
        self.assertTrue(_one(_run(base, cand), "parameter_became_required").breaking)

    def test_parameter_became_optional_is_not_breaking(self) -> None:
        base = {"/a": {"get": _param_op([{"name": "q", "in": "query", "required": True}])}}
        cand = {"/a": {"get": _param_op([{"name": "q", "in": "query", "required": False}])}}
        self.assertFalse(_one(_run(base, cand), "parameter_became_optional").breaking)

    def test_removed_parameter_is_breaking(self) -> None:
        base = {"/a": {"get": _param_op([{"name": "q", "in": "query"}])}}
        cand = {"/a": {"get": _param_op([])}}
        self.assertTrue(_one(_run(base, cand), "parameter_removed").breaking)

    def test_enum_added_to_parameter_without_enum_is_breaking(self) -> None:
        base = {"/a": {"get": _param_op([{"name": "sort", "in": "query",
                                          "schema": {"type": "string"}}])}}
        cand = {"/a": {"get": _param_op([{"name": "sort", "in": "query",
                                          "schema": {"type": "string",
                                                     "enum": ["asc", "desc"]}}])}}
        self.assertTrue(_one(_run(base, cand), "enum_added").breaking)

    def test_parameter_enum_gained_value_is_not_breaking(self) -> None:
        base = {"/a": {"get": _param_op([{"name": "sort", "in": "query",
                                          "schema": {"type": "string", "enum": ["asc"]}}])}}
        cand = {"/a": {"get": _param_op([{"name": "sort", "in": "query",
                                          "schema": {"type": "string",
                                                     "enum": ["asc", "desc"]}}])}}
        self.assertFalse(_one(_run(base, cand), "enum_value_added").breaking)

    def test_parameter_enum_removed_altogether_is_not_breaking(self) -> None:
        base = {"/a": {"get": _param_op([{"name": "sort", "in": "query",
                                          "schema": {"type": "string", "enum": ["asc"]}}])}}
        cand = {"/a": {"get": _param_op([{"name": "sort", "in": "query",
                                          "schema": {"type": "string"}}])}}
        self.assertFalse(_one(_run(base, cand), "enum_removed").breaking)

    def test_parameter_type_change_is_breaking(self) -> None:
        base = {"/a": {"get": _param_op([{"name": "n", "in": "query",
                                          "schema": {"type": "integer"}}])}}
        cand = {"/a": {"get": _param_op([{"name": "n", "in": "query",
                                          "schema": {"type": "string"}}])}}
        self.assertTrue(_one(_run(base, cand), "type_changed").breaking)

    def test_path_level_parameters_apply_and_path_params_default_required(self) -> None:
        base = {"/u/{id}": {
            "parameters": [{"name": "id", "in": "path"}],
            "get": {"responses": {"200": {"description": "ok"}}},
        }}
        cand = {"/u/{id}": {
            "parameters": [],
            "get": {"responses": {"200": {"description": "ok"}}},
        }}
        self.assertTrue(_one(_run(base, cand), "parameter_removed").breaking)


class TestRequestBody(unittest.TestCase):
    def test_request_body_became_required_is_breaking(self) -> None:
        base = {"/a": {"post": _body_op({"type": "object"}, required=False)}}
        cand = {"/a": {"post": _body_op({"type": "object"}, required=True)}}
        self.assertTrue(_one(_run(base, cand), "request_body_became_required").breaking)

    def test_request_body_became_optional_is_not_breaking(self) -> None:
        base = {"/a": {"post": _body_op({"type": "object"}, required=True)}}
        cand = {"/a": {"post": _body_op({"type": "object"}, required=False)}}
        self.assertFalse(_one(_run(base, cand), "request_body_became_optional").breaking)

    def test_added_required_request_body_is_breaking(self) -> None:
        base = {"/a": {"post": {"responses": {"200": {"description": "ok"}}}}}
        cand = {"/a": {"post": _body_op({"type": "object"}, required=True)}}
        self.assertTrue(_one(_run(base, cand), "request_body_added_required").breaking)

    def test_added_optional_request_body_is_not_breaking(self) -> None:
        base = {"/a": {"post": {"responses": {"200": {"description": "ok"}}}}}
        cand = {"/a": {"post": _body_op({"type": "object"})}}
        self.assertFalse(_one(_run(base, cand), "request_body_added").breaking)

    def test_removed_request_body_is_not_breaking(self) -> None:
        base = {"/a": {"post": _body_op({"type": "object"})}}
        cand = {"/a": {"post": {"responses": {"200": {"description": "ok"}}}}}
        self.assertFalse(_one(_run(base, cand), "request_body_removed").breaking)

    def test_removed_request_media_type_is_breaking(self) -> None:
        base = {"/a": {"post": {"requestBody": {"content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}}}},
            "responses": {"200": {"description": "ok"}}}}}
        cand = {"/a": {"post": {"requestBody": {"content": {
            "application/json": {"schema": {"type": "object"}}}},
            "responses": {"200": {"description": "ok"}}}}}
        change = _one(_run(base, cand), "request_media_type_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "request_body:application/xml")


class TestRequestFields(unittest.TestCase):
    def _post(self, props, required=()):
        schema = {"type": "object", "properties": props}
        if required:
            schema["required"] = list(required)
        return {"/a": {"post": _body_op(schema, required=True)}}

    def test_newly_required_request_field_is_breaking(self) -> None:
        base = self._post({"name": {"type": "string"}, "email": {"type": "string"}})
        cand = self._post({"name": {"type": "string"}, "email": {"type": "string"}},
                          required=["email"])
        change = _one(_run(base, cand), "request_field_became_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "email")

    def test_new_required_request_field_is_breaking(self) -> None:
        base = self._post({"name": {"type": "string"}})
        cand = self._post({"name": {"type": "string"}, "age": {"type": "integer"}},
                          required=["age"])
        self.assertTrue(_one(_run(base, cand), "request_field_added_required").breaking)

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        base = self._post({"name": {"type": "string"}})
        cand = self._post({"name": {"type": "string"}, "nick": {"type": "string"}})
        change = _one(_run(base, cand), "request_field_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.field, "nick")
        self.assertFalse(_run(base, cand).has_breaking_changes)

    def test_request_field_became_optional_is_not_breaking(self) -> None:
        base = self._post({"name": {"type": "string"}}, required=["name"])
        cand = self._post({"name": {"type": "string"}})
        self.assertFalse(_one(_run(base, cand), "request_field_became_optional").breaking)

    def test_removed_request_field_is_not_breaking(self) -> None:
        base = self._post({"name": {"type": "string"}, "nick": {"type": "string"}})
        cand = self._post({"name": {"type": "string"}})
        self.assertFalse(_one(_run(base, cand), "request_field_removed").breaking)

    def test_request_enum_gained_value_is_not_breaking(self) -> None:
        base = self._post({"role": {"type": "string", "enum": ["admin"]}})
        cand = self._post({"role": {"type": "string", "enum": ["admin", "user"]}})
        change = _one(_run(base, cand), "enum_value_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.field, "role")

    def test_request_enum_removed_value_is_breaking(self) -> None:
        base = self._post({"role": {"type": "string", "enum": ["admin", "user"]}})
        cand = self._post({"role": {"type": "string", "enum": ["admin"]}})
        change = _one(_run(base, cand), "enum_value_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "role")

    def test_request_enum_removed_altogether_is_not_breaking(self) -> None:
        base = self._post({"role": {"type": "string", "enum": ["admin"]}})
        cand = self._post({"role": {"type": "string"}})
        self.assertFalse(_one(_run(base, cand), "enum_removed").breaking)

    def test_enum_added_to_request_field_without_enum_is_breaking(self) -> None:
        base = self._post({"role": {"type": "string"}})
        cand = self._post({"role": {"type": "string", "enum": ["admin"]}})
        self.assertTrue(_one(_run(base, cand), "enum_added").breaking)

    def test_request_field_type_change_is_breaking(self) -> None:
        base = self._post({"age": {"type": "integer"}})
        cand = self._post({"age": {"type": "string"}})
        change = _one(_run(base, cand), "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "age")

    def test_type_added_and_removed(self) -> None:
        base = self._post({"meta": {}})
        cand = self._post({"meta": {"type": "object"}})
        self.assertTrue(_one(_run(base, cand), "type_added").breaking)
        self.assertFalse(_one(_run(cand, base), "type_removed").breaking)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_optional_field_is_not_breaking(self) -> None:
        base = {"/a": {"post": _body_op({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"city": {"type": "string"}}}}})}}
        cand = {"/a": {"post": _body_op({"type": "object", "properties": {
            "address": {"type": "object", "properties": {
                "city": {"type": "string"}, "zip": {"type": "string"}}}}})}}
        change = _one(_run(base, cand), "request_field_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.field, "address.zip")

    def test_nested_required_field_is_breaking(self) -> None:
        base = {"/a": {"post": _body_op({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"city": {"type": "string"}}}}})}}
        cand = {"/a": {"post": _body_op({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"city": {"type": "string"}},
                        "required": ["city"]}}})}}
        change = _one(_run(base, cand), "request_field_became_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "address.city")

    def test_array_items_enum_narrowed_is_breaking_with_items_path(self) -> None:
        base = {"/a": {"get": _resp_op({"type": "array", "items": {
            "type": "string", "enum": ["x", "y"]}})}}
        cand = {"/a": {"get": _resp_op({"type": "array", "items": {
            "type": "string", "enum": ["x"]}})}}
        change = _one(_run(base, cand), "enum_value_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "[]")

    def test_removed_nested_response_property_is_breaking(self) -> None:
        base = {"/a": {"get": _resp_op({"type": "object", "properties": {"user": {
            "type": "object", "properties": {"id": {"type": "string"},
                                             "email": {"type": "string"}}}}})}}
        cand = {"/a": {"get": _resp_op({"type": "object", "properties": {"user": {
            "type": "object", "properties": {"id": {"type": "string"}}}}})}}
        change = _one(_run(base, cand), "response_property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "user.email")

    def test_ref_is_resolved_in_each_document(self) -> None:
        base = _doc(
            {"/a": {"post": _body_op({"$ref": "#/components/schemas/User"}, required=True)}},
            components={"User": {"type": "object", "properties": {"id": {"type": "string"}}}},
        )
        cand = _doc(
            {"/a": {"post": _body_op({"$ref": "#/components/schemas/User"}, required=True)}},
            components={"User": {"type": "object", "properties": {
                "id": {"type": "string"}, "name": {"type": "string"}}}},
        )
        change = _one(compare_openapi(base, cand), "request_field_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.field, "name")

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _doc({"/a": {"post": _body_op({"$ref": "#/components/schemas/Node"}, required=True)}},
                    components={"Node": node})
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["value"] = {"type": "string"}
        result = compare_openapi(base, cand)
        self.assertEqual([c.kind for c in result.changes], ["request_field_added"])


class TestGateAndDeterminism(unittest.TestCase):
    def test_result_is_independent_of_key_order(self) -> None:
        base = {"/a": {"get": _param_op([{"name": "x", "in": "query"}]), "post": {}},
                "/b": {"get": {}}}
        cand = {"/b": {"get": {}}, "/a": {"post": {}, "get": _param_op([
            {"name": "x", "in": "query", "required": True}])}, "/c": {"get": {}}}
        forward = _run(base, cand)
        reverse = _run(dict(reversed(list(base.items()))), dict(reversed(list(cand.items()))))
        self.assertEqual(forward, reverse)
        self.assertEqual(forward.changes, tuple(sorted(forward.changes)))

    def test_gate_is_false_when_only_non_breaking(self) -> None:
        result = _run({"/a": {"get": {}}}, {"/a": {"get": {}, "post": {}}, "/b": {"get": {}}})
        self.assertTrue(result.changes)
        self.assertIs(result.has_breaking_changes, False)
        self.assertEqual(result.breaking_changes, ())

    def test_gate_is_true_with_any_breaking_change(self) -> None:
        result = _run({"/a": {"get": {}}, "/b": {"get": {}}}, {"/a": {"get": {}}})
        self.assertIs(result.has_breaking_changes, True)
        self.assertEqual([c.path for c in result.breaking_changes], ["/b"])


class TestValidation(unittest.TestCase):
    def test_rejects_non_openapi_3(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi({"openapi": "2.0", "paths": {}}, _doc({}))

    def test_rejects_non_mapping_document(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], _doc({}))

    def test_rejects_unresolvable_ref(self) -> None:
        base = _doc({"/a": {"get": _resp_op({"$ref": "#/components/schemas/Missing"})}})
        with self.assertRaises(ValueError):
            compare_openapi(base, copy.deepcopy(base))


if __name__ == "__main__":
    unittest.main()
