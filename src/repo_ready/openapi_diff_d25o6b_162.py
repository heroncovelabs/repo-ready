"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a subset of a base and a
candidate OpenAPI document, both given as mappings (for example the result of
:func:`json.loads`):

* **Endpoints** -- every ``(path, method)`` pair.  A removed endpoint is
  breaking; an added one is not.  A removed path reports each of its methods.
* **Parameters** -- identified by ``in`` and ``name``, path-level parameters
  overridden by the operation's own.  A new required parameter, or an optional
  one that became required, is breaking; a new optional parameter or a removed
  parameter is not.
* **Request body schemas** -- per media type.  A new required field, or an
  existing field that became required, is breaking; a new optional field or a
  removed field is not.
* **Responses** -- per status code.  A removed status code is breaking; an
  added one is not.  Within a response schema a removed property is breaking;
  an added property is not.

In both request and response schemas a changed ``type`` and a narrowed
``enum`` (values removed) are breaking, and a widened ``enum`` is not.  Schemas
are compared recursively through ``properties`` and array ``items``.  Local
``$ref`` pointers such as ``#/components/schemas/User`` are resolved.

Change records are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "Change", "DiffResult", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``location`` names the changed element within the operation, for example
    ``parameters[query:limit]`` or ``requestBody[application/json].address.city``;
    it is empty for endpoint-level changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class DiffResult:
    """All changes between two documents, sorted, and the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(
        self, path: str, method: str, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(Change(path, method, location, kind, breaking, message))

    def run(self) -> DiffResult:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            base_ops = _operations(self.base, base_paths.get(path))
            candidate_ops = _operations(self.candidate, candidate_paths.get(path))
            for method in sorted(base_ops.keys() | candidate_ops.keys()):
                route = f"{method.upper()} {path}"
                if method not in candidate_ops:
                    self.add(path, method, "", "endpoint_removed", True, f"{route} was removed")
                elif method not in base_ops:
                    self.add(path, method, "", "endpoint_added", False, f"{route} was added")
                else:
                    self.diff_operation(path, method, base_ops[method], candidate_ops[method])
        return DiffResult(tuple(sorted(self.changes)))

    def diff_operation(
        self, path: str, method: str, base_op: dict[str, object], candidate_op: dict[str, object]
    ) -> None:
        self.diff_parameters(path, method, base_op["parameters"], candidate_op["parameters"])

        base_body = _content(self.base, base_op["requestBody"])
        candidate_body = _content(self.candidate, candidate_op["requestBody"])
        for media_type in sorted(base_body.keys() & candidate_body.keys()):
            self.diff_schema(
                path, method, f"requestBody[{media_type}]", "request",
                base_body[media_type], candidate_body[media_type], frozenset(),
            )

        base_responses = _mapping(base_op["responses"])
        candidate_responses = _mapping(candidate_op["responses"])
        for status in sorted(base_responses.keys() | candidate_responses.keys(), key=str):
            location = f"responses[{status}]"
            if status not in candidate_responses:
                self.add(
                    path, method, location, "response_removed", True,
                    f"response {status} was removed",
                )
                continue
            if status not in base_responses:
                self.add(
                    path, method, location, "response_added", False,
                    f"response {status} was added",
                )
                continue
            base_content = _content(self.base, base_responses[status])
            candidate_content = _content(self.candidate, candidate_responses[status])
            for media_type in sorted(base_content.keys() & candidate_content.keys()):
                self.diff_schema(
                    path, method, f"{location}[{media_type}]", "response",
                    base_content[media_type], candidate_content[media_type], frozenset(),
                )

    def diff_parameters(
        self,
        path: str,
        method: str,
        base_params: dict[tuple[str, str], bool],
        candidate_params: dict[tuple[str, str], bool],
    ) -> None:
        for key in sorted(base_params.keys() | candidate_params.keys()):
            location_in, name = key
            location = f"parameters[{location_in}:{name}]"
            label = f"{location_in} parameter {name!r}"
            if key not in candidate_params:
                self.add(path, method, location, "parameter_removed", False, f"{label} was removed")
            elif key not in base_params:
                if candidate_params[key]:
                    self.add(
                        path, method, location, "required_parameter_added", True,
                        f"required {label} was added",
                    )
                else:
                    self.add(
                        path, method, location, "optional_parameter_added", False,
                        f"optional {label} was added",
                    )
            elif candidate_params[key] and not base_params[key]:
                self.add(
                    path, method, location, "parameter_became_required", True,
                    f"{label} became required",
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        base_schema: object,
        candidate_schema: object,
        seen: frozenset[tuple[int, int]],
    ) -> None:
        base_schema = _mapping(_resolve(self.base, base_schema))
        candidate_schema = _mapping(_resolve(self.candidate, candidate_schema))
        pair = (id(base_schema), id(candidate_schema))
        if pair in seen:
            return
        seen = seen | {pair}

        base_type, candidate_type = base_schema.get("type"), candidate_schema.get("type")
        if base_type is not None and candidate_type is not None and base_type != candidate_type:
            self.add(
                path, method, location, "type_changed", True,
                f"{location} type changed from {base_type!r} to {candidate_type!r}",
            )
            return

        self.diff_enum(path, method, location, base_schema, candidate_schema)

        base_props = _mapping(base_schema.get("properties"))
        candidate_props = _mapping(candidate_schema.get("properties"))
        base_required = set(base_schema.get("required") or ())
        candidate_required = set(candidate_schema.get("required") or ())
        for name in sorted(base_props.keys() | candidate_props.keys()):
            field = f"{location}.{name}"
            if name not in candidate_props:
                if direction == "response":
                    self.add(
                        path, method, field, "response_property_removed", True,
                        f"response property {field} was removed",
                    )
                else:
                    self.add(
                        path, method, field, "request_field_removed", False,
                        f"request field {field} was removed",
                    )
            elif name not in base_props:
                if direction == "response":
                    self.add(
                        path, method, field, "response_property_added", False,
                        f"response property {field} was added",
                    )
                elif name in candidate_required:
                    self.add(
                        path, method, field, "required_field_added", True,
                        f"required request field {field} was added",
                    )
                else:
                    self.add(
                        path, method, field, "optional_field_added", False,
                        f"optional request field {field} was added",
                    )
            else:
                if (
                    direction == "request"
                    and name in candidate_required
                    and name not in base_required
                ):
                    self.add(
                        path, method, field, "field_became_required", True,
                        f"request field {field} became required",
                    )
                self.diff_schema(
                    path, method, field, direction,
                    base_props[name], candidate_props[name], seen,
                )

        if "items" in base_schema and "items" in candidate_schema:
            self.diff_schema(
                path, method, f"{location}[]", direction,
                base_schema["items"], candidate_schema["items"], seen,
            )

    def diff_enum(
        self, path: str, method: str, location: str, base_schema: Mapping, candidate_schema: Mapping
    ) -> None:
        if "enum" not in base_schema or "enum" not in candidate_schema:
            return
        base_values, candidate_values = base_schema["enum"], candidate_schema["enum"]
        removed = [value for value in base_values if value not in candidate_values]
        added = [value for value in candidate_values if value not in base_values]
        if removed:
            self.add(
                path, method, location, "enum_narrowed", True,
                f"{location} enum no longer allows {_describe(removed)}",
            )
        if added:
            self.add(
                path, method, location, "enum_widened", False,
                f"{location} enum now also allows {_describe(added)}",
            )


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _describe(values: list[object]) -> str:
    return ", ".join(sorted(repr(value) for value in values))


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node


def _content(document: Mapping, container: object) -> dict[str, object]:
    """Map each media type of a request body or response to its schema."""
    content = _mapping(_mapping(_resolve(document, container)).get("content"))
    return {
        media_type: _mapping(media).get("schema", {}) for media_type, media in content.items()
    }


def _parameters(document: Mapping, declared: object) -> dict[tuple[str, str], bool]:
    """Map each parameter's ``(in, name)`` to whether it is required."""
    result: dict[tuple[str, str], bool] = {}
    for entry in declared if isinstance(declared, list) else ():
        parameter = _mapping(_resolve(document, entry))
        name, location = parameter.get("name"), parameter.get("in")
        if isinstance(name, str) and isinstance(location, str):
            result[(location, name)] = location == "path" or parameter.get("required") is True
        else:
            raise ValueError(f"parameter needs string 'name' and 'in': {dict(parameter)!r}")
    return result


def _operations(document: Mapping, item: object) -> dict[str, dict[str, object]]:
    """Map each method of a path item to its parameters, request body and responses."""
    item = _mapping(item)
    shared = _parameters(document, item.get("parameters"))
    operations: dict[str, dict[str, object]] = {}
    for method in HTTP_METHODS:
        operation = item.get(method)
        if isinstance(operation, Mapping):
            operations[method] = {
                "parameters": {**shared, **_parameters(document, operation.get("parameters"))},
                "requestBody": operation.get("requestBody"),
                "responses": operation.get("responses"),
            }
    return operations


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI documents ``base`` and ``candidate``.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate
        verdict.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a parameter lacks ``name`` or ``in``, or a ``$ref``
            is not local, circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
