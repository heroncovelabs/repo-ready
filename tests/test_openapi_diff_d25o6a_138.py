import unittest

from repo_ready.openapi_diff_d25o6a_138 import ChangeRecord, OpenApiDiff, compare_openapi


def doc(paths=None, components=None):
    out = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        out["components"] = components
    return out


def op(parameters=None, request=None, responses=None):
    out = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if parameters is not None:
        out["parameters"] = parameters
    if request is not None:
        out["requestBody"] = request
    return out


def body(schema, required=None):
    out = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        out["required"] = required
    return out


def response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def kinds(result: OpenApiDiff):
    return [(c.kind, c.breaking) for c in result.changes]


def only(result: OpenApiDiff) -> ChangeRecord:
    assert len(result.changes) == 1, result.changes
    return result.changes[0]


GET_USERS = {"/users": {"get": op()}}


class TestEndpoints(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        r = compare_openapi(doc({"/users": {"get": op()}, "/x": {"get": op()}}), doc(GET_USERS))
        self.assertEqual(kinds(r), [("path_removed", True)])
        self.assertTrue(r.has_breaking_changes)

    def test_removed_operation_is_breaking(self) -> None:
        r = compare_openapi(doc({"/users": {"get": op(), "post": op()}}), doc(GET_USERS))
        c = only(r)
        self.assertEqual((c.kind, c.breaking, c.method), ("operation_removed", True, "post"))

    def test_added_path_is_non_breaking(self) -> None:
        r = compare_openapi(doc(GET_USERS), doc({"/users": {"get": op()}, "/x": {"get": op()}}))
        self.assertEqual(kinds(r), [("path_added", False)])
        self.assertFalse(r.has_breaking_changes)

    def test_added_operation_is_non_breaking(self) -> None:
        r = compare_openapi(doc(GET_USERS), doc({"/users": {"get": op(), "put": op()}}))
        self.assertEqual(kinds(r), [("operation_added", False)])

    def test_removed_response_status_is_breaking(self) -> None:
        base = doc({"/u": {"get": op(responses={"200": {"description": "ok"}, "404": {"description": "no"}})}})
        cand = doc({"/u": {"get": op(responses={"200": {"description": "ok"}})}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("response_status_removed", True)])

    def test_added_response_status_is_non_breaking(self) -> None:
        base = doc({"/u": {"get": op(responses={"200": {"description": "ok"}})}})
        cand = doc({"/u": {"get": op(responses={"200": {"description": "ok"}, "404": {"description": "no"}})}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("response_status_added", False)])


class TestParameters(unittest.TestCase):
    def path(self, *params):
        return doc({"/u": {"get": op(parameters=list(params))}})

    def test_new_required_parameter_is_breaking(self) -> None:
        r = compare_openapi(self.path(), self.path({"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}))
        self.assertEqual(kinds(r), [("required_parameter_added", True)])

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        p = {"name": "q", "in": "query", "schema": {"type": "string"}}
        r = compare_openapi(self.path(p), self.path({**p, "required": True}))
        self.assertEqual(kinds(r), [("parameter_became_required", True)])

    def test_required_parameter_becoming_optional_is_non_breaking(self) -> None:
        p = {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}
        r = compare_openapi(self.path(p), self.path({**p, "required": False}))
        self.assertEqual(kinds(r), [("parameter_became_optional", False)])

    def test_optional_parameter_added_is_non_breaking(self) -> None:
        r = compare_openapi(self.path(), self.path({"name": "q", "in": "query", "schema": {"type": "string"}}))
        self.assertEqual(kinds(r), [("parameter_added", False)])

    def test_removed_parameter_is_breaking(self) -> None:
        p = {"name": "q", "in": "query", "schema": {"type": "string"}}
        r = compare_openapi(self.path(p), self.path())
        self.assertEqual(kinds(r), [("parameter_removed", True)])

    def test_parameter_type_change_is_breaking(self) -> None:
        base = self.path({"name": "n", "in": "query", "schema": {"type": "string"}})
        cand = self.path({"name": "n", "in": "query", "schema": {"type": "integer"}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("type_changed", True)])

    def test_enum_added_to_parameter_without_enum_is_breaking(self) -> None:
        base = self.path({"name": "s", "in": "query", "schema": {"type": "string"}})
        cand = self.path({"name": "s", "in": "query", "schema": {"type": "string", "enum": ["a"]}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("enum_added", True)])

    def test_path_level_parameter_is_inherited(self) -> None:
        base = doc({"/u/{id}": {"parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}],
                               "get": op()}})
        cand = doc({"/u/{id}": {"parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}],
                               "get": op()}})
        self.assertEqual(compare_openapi(base, cand).changes, ())

    def test_parameter_ref_is_resolved(self) -> None:
        comps = {"parameters": {"Limit": {"name": "limit", "in": "query", "schema": {"type": "integer"}}}}
        base = doc({"/u": {"get": op(parameters=[{"$ref": "#/components/parameters/Limit"}])}}, comps)
        cand = doc({"/u": {"get": op(parameters=[{"$ref": "#/components/parameters/Limit"}])}}, comps)
        self.assertEqual(compare_openapi(base, cand).changes, ())


class TestRequestBodies(unittest.TestCase):
    def path(self, schema, required=None):
        return doc({"/u": {"post": op(request=body(schema, required))}})

    def test_newly_required_request_field_is_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self.path({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        c = only(compare_openapi(base, cand))
        self.assertEqual((c.kind, c.breaking, c.subject), ("field_became_required", True, "name"))

    def test_required_request_field_added_is_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {}})
        cand = self.path({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("required_field_added", True)])

    def test_request_field_becoming_optional_is_non_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        cand = self.path({"type": "object", "properties": {"name": {"type": "string"}}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("field_became_optional", False)])

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self.path({"type": "object", "properties": {"name": {"type": "string"},
                                                           "nick": {"type": "string"}}})
        r = compare_openapi(base, cand)
        self.assertEqual(kinds(r), [("field_added", False)])
        self.assertFalse(r.has_breaking_changes)

    def test_removed_request_field_is_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"name": {"type": "string"}, "x": {"type": "string"}}})
        cand = self.path({"type": "object", "properties": {"name": {"type": "string"}}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("field_removed", True)])

    def test_request_enum_value_added_is_non_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"c": {"type": "string", "enum": ["a", "b"]}}})
        cand = self.path({"type": "object", "properties": {"c": {"type": "string", "enum": ["a", "b", "c"]}}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("enum_value_added", False)])

    def test_request_enum_narrowed_is_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"c": {"type": "string", "enum": ["a", "b"]}}})
        cand = self.path({"type": "object", "properties": {"c": {"type": "string", "enum": ["a"]}}})
        c = only(compare_openapi(base, cand))
        self.assertEqual((c.kind, c.breaking, c.subject), ("enum_narrowed", True, "c"))

    def test_enum_added_to_request_field_without_enum_is_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"c": {"type": "string"}}})
        cand = self.path({"type": "object", "properties": {"c": {"type": "string", "enum": ["a"]}}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("enum_added", True)])

    def test_enum_removed_is_non_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"c": {"type": "string", "enum": ["a"]}}})
        cand = self.path({"type": "object", "properties": {"c": {"type": "string"}}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("enum_removed", False)])

    def test_request_field_type_change_is_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"n": {"type": "string"}}})
        cand = self.path({"type": "object", "properties": {"n": {"type": "integer"}}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("type_changed", True)])

    def test_required_request_body_added_is_breaking(self) -> None:
        base = doc({"/u": {"post": op()}})
        cand = doc({"/u": {"post": op(request=body({"type": "object"}, required=True))}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("request_body_added", True)])

    def test_optional_request_body_added_is_non_breaking(self) -> None:
        base = doc({"/u": {"post": op()}})
        cand = doc({"/u": {"post": op(request=body({"type": "object"}))}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("request_body_added", False)])

    def test_request_body_removed_is_non_breaking(self) -> None:
        base = doc({"/u": {"post": op(request=body({"type": "object"}))}})
        cand = doc({"/u": {"post": op()}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("request_body_removed", False)])

    def test_request_body_became_required_is_breaking(self) -> None:
        base = self.path({"type": "object"})
        cand = self.path({"type": "object"}, required=True)
        self.assertEqual(kinds(compare_openapi(base, cand)), [("request_body_became_required", True)])

    def test_request_media_type_removed_is_breaking(self) -> None:
        base = doc({"/u": {"post": op(request={"content": {
            "application/json": {"schema": {"type": "object"}},
            "text/plain": {"schema": {"type": "string"}}}})}})
        cand = doc({"/u": {"post": op(request=body({"type": "object"}))}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("media_type_removed", True)])


class TestResponses(unittest.TestCase):
    def path(self, schema):
        return doc({"/u": {"get": op(responses={"200": response(schema)})}})

    def test_removed_response_property_is_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})
        cand = self.path({"type": "object", "properties": {"id": {"type": "string"}}})
        c = only(compare_openapi(base, cand))
        self.assertEqual((c.kind, c.breaking, c.subject), ("property_removed", True, "name"))

    def test_added_response_property_is_non_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = self.path({"type": "object", "properties": {"id": {"type": "string"}, "extra": {"type": "string"}}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("property_added", False)])

    def test_added_required_response_property_is_non_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {}})
        cand = self.path({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("property_added", False)])

    def test_response_property_became_required_is_non_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = self.path({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("property_became_required", False)])

    def test_response_property_became_optional_is_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        cand = self.path({"type": "object", "properties": {"id": {"type": "string"}}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("property_became_optional", True)])

    def test_response_enum_narrowed_is_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"s": {"type": "string", "enum": ["a", "b"]}}})
        cand = self.path({"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("enum_narrowed", True)])

    def test_response_enum_value_added_is_non_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})
        cand = self.path({"type": "object", "properties": {"s": {"type": "string", "enum": ["a", "b"]}}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("enum_value_added", False)])

    def test_enum_added_to_response_property_without_enum_is_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"s": {"type": "string"}}})
        cand = self.path({"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("enum_added", True)])

    def test_response_type_change_is_breaking(self) -> None:
        base = self.path({"type": "object", "properties": {"n": {"type": "integer"}}})
        cand = self.path({"type": "object", "properties": {"n": {"type": "string"}}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("type_changed", True)])

    def test_response_media_type_removed_is_breaking(self) -> None:
        base = doc({"/u": {"get": op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
            "text/csv": {"schema": {"type": "string"}}}}})}})
        cand = self.path({"type": "object"})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("media_type_removed", True)])

    def test_response_media_type_added_is_non_breaking(self) -> None:
        base = self.path({"type": "object"})
        cand = doc({"/u": {"get": op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
            "text/csv": {"schema": {"type": "string"}}}}})}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("media_type_added", False)])


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_field_removed_is_breaking_with_dotted_subject(self) -> None:
        def make(props):
            return doc({"/u": {"get": op(responses={"200": response({
                "type": "object", "properties": {"address": {"type": "object", "properties": props}}})})}})
        base = make({"zip": {"type": "string"}, "city": {"type": "string"}})
        cand = make({"zip": {"type": "string"}})
        c = only(compare_openapi(base, cand))
        self.assertEqual((c.kind, c.breaking, c.subject), ("property_removed", True, "address.city"))

    def test_nested_enum_narrowed_inside_array_items(self) -> None:
        def make(enum):
            return doc({"/u": {"post": op(request=body({
                "type": "array",
                "items": {"type": "object", "properties": {"role": {"type": "string", "enum": enum}}},
            }))}})
        c = only(compare_openapi(make(["admin", "user"]), make(["admin"])))
        self.assertEqual((c.kind, c.breaking, c.subject), ("enum_narrowed", True, "[].role"))

    def test_nested_required_field_added_under_object(self) -> None:
        def make(required):
            inner = {"type": "object", "properties": {"zip": {"type": "string"}, "city": {"type": "string"}}}
            if required:
                inner["required"] = ["city"]
            return doc({"/u": {"post": op(request=body({"type": "object", "properties": {"address": inner}}))}})
        c = only(compare_openapi(make(False), make(True)))
        self.assertEqual((c.kind, c.breaking, c.subject), ("field_became_required", True, "address.city"))

    def test_recursive_schema_terminates(self) -> None:
        comps = {"schemas": {"Node": {"type": "object", "properties": {
            "name": {"type": "string"}, "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}}}}}
        spec = doc({"/n": {"get": op(responses={"200": response({"$ref": "#/components/schemas/Node"})})}}, comps)
        self.assertEqual(compare_openapi(spec, spec).changes, ())

    def test_recursive_schema_nested_change_is_reported(self) -> None:
        def make(enum):
            comps = {"schemas": {"Node": {"type": "object", "properties": {
                "kind": {"type": "string", "enum": enum},
                "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}}}}}
            return doc({"/n": {"get": op(responses={"200": response({"$ref": "#/components/schemas/Node"})})}}, comps)
        c = only(compare_openapi(make(["a", "b"]), make(["a"])))
        self.assertEqual((c.kind, c.subject), ("enum_narrowed", "kind"))


class TestOutput(unittest.TestCase):
    def test_no_changes_means_no_breaking(self) -> None:
        r = compare_openapi(doc(GET_USERS), doc(GET_USERS))
        self.assertEqual(r.changes, ())
        self.assertFalse(r.has_breaking_changes)

    def test_changes_are_sorted_regardless_of_input_order(self) -> None:
        base = doc({"/b": {"get": op()}, "/a": {"get": op(), "post": op()}})
        cand = doc({"/c": {"get": op()}})
        first = compare_openapi(base, cand)
        base_reordered = doc({"/a": {"post": op(), "get": op()}, "/b": {"get": op()}})
        second = compare_openapi(base_reordered, cand)
        self.assertEqual(first, second)
        self.assertEqual([c.path for c in first.changes], sorted(c.path for c in first.changes))
        self.assertEqual(
            [(c.kind, c.path) for c in first.changes],
            [("path_removed", "/a"), ("path_removed", "/b"), ("path_added", "/c")],
        )

    def test_record_to_dict(self) -> None:
        r = compare_openapi(doc(GET_USERS), doc({}))
        self.assertEqual(r.changes[0].to_dict()["kind"], "path_removed")
        self.assertTrue(r.has_breaking_changes)
        self.assertEqual(len(r.breaking_changes), 1)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], doc())  # type: ignore[arg-type]

    def test_rejects_unresolvable_ref(self) -> None:
        bad = doc({"/u": {"get": op(responses={"200": {"$ref": "#/components/responses/Nope"}})}})
        good = doc({"/u": {"get": op()}})
        with self.assertRaises(ValueError):
            compare_openapi(bad, good)


if __name__ == "__main__":
    unittest.main()
