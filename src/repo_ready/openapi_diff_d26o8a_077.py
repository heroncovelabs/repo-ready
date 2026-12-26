"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, request body schemas and responses -- of a
``base`` and a ``candidate`` document and returns a :class:`DiffResult`.

Breaking changes:

* a removed path, operation, response status code or media type;
* a parameter, request body or request property that is newly required,
  either added as required or turned from optional to required;
* a narrowed enum (values removed, or an enum added where none was);
* a removed response property;
* a changed schema ``type``.

Non-breaking changes: added paths, operations, status codes and media types,
added optional parameters and request properties, added response properties,
widened enums, removed parameters and request properties, and requirements
that were relaxed.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved,
and recursive schemas are visited once per pair of references.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "DiffResult",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class Change:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the changed element within the operation,
    e.g. ``requestBody.application/json.address.zip`` or
    ``parameters.query.limit``; it is ``""`` for path and operation changes.
    Field order makes instances sort by path, method, location, then kind.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str


@dataclass(frozen=True)
class DiffResult:
    """The sorted changes from a base document to a candidate document."""

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.severity == BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when any change is breaking."""
        return bool(self.breaking_changes)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _ref(node: object) -> str | None:
    return node.get("$ref") if isinstance(node, Mapping) else None


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(
        self, path: str, method: str, location: str, kind: str, severity: str, message: str
    ) -> None:
        self.changes.append(Change(path, method, location, kind, severity, message))

    def run(self) -> DiffResult:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add(path, "", "", "endpoint_removed", BREAKING, f"path {path} was removed")
            elif path not in old_paths:
                self.add(path, "", "", "endpoint_added", NON_BREAKING, f"path {path} was added")
            else:
                self._diff_path_item(path, _mapping(old_paths[path]), _mapping(new_paths[path]))
        return DiffResult(tuple(sorted(self.changes)))

    def _diff_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            if method not in old_item and method not in new_item:
                continue
            route = f"{method.upper()} {path}"
            if method not in new_item:
                self.add(path, method, "", "operation_removed", BREAKING, f"{route} was removed")
            elif method not in old_item:
                self.add(path, method, "", "operation_added", NON_BREAKING, f"{route} was added")
            else:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self._diff_parameters(
                    path,
                    method,
                    self._parameters(self.base, old_item, old_op),
                    self._parameters(self.candidate, new_item, new_op),
                )
                self._diff_request_body(path, method, old_op, new_op)
                self._diff_responses(path, method, old_op, new_op)

    def _resolve(self, document: Mapping, node: object) -> Mapping:
        """Follow local ``$ref`` pointers from ``node`` to the object they name."""
        seen: set[str] = set()
        while (ref := _ref(node)) is not None:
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
        return _mapping(node)

    def _parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(location, name)`` to each effective parameter of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else ():
                parameter = self._resolve(document, entry)
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    result[(location, name)] = parameter
        return result

    def _diff_parameters(
        self,
        path: str,
        method: str,
        old_params: dict[tuple[str, str], Mapping],
        new_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old_params.keys() | new_params.keys()):
            location, name = key
            where = f"parameters.{location}.{name}"
            label = f"{location} parameter {name!r}"
            if key not in new_params:
                self.add(
                    path, method, where, "parameter_removed", NON_BREAKING, f"{label} was removed"
                )
                continue
            new_required = _is_required(new_params[key])
            if key not in old_params:
                if new_required:
                    self.add(
                        path, method, where, "required_parameter_added", BREAKING,
                        f"required {label} was added",
                    )
                else:
                    self.add(
                        path, method, where, "optional_parameter_added", NON_BREAKING,
                        f"optional {label} was added",
                    )
                continue
            old_required = _is_required(old_params[key])
            if new_required and not old_required:
                self.add(
                    path, method, where, "parameter_became_required", BREAKING,
                    f"{label} is now required",
                )
            elif old_required and not new_required:
                self.add(
                    path, method, where, "parameter_became_optional", NON_BREAKING,
                    f"{label} is now optional",
                )
            self._diff_schema(
                path, method, where, _REQUEST,
                old_params[key].get("schema"), new_params[key].get("schema"), frozenset(),
            )

    def _diff_request_body(
        self, path: str, method: str, old_op: Mapping, new_op: Mapping
    ) -> None:
        has_old, has_new = "requestBody" in old_op, "requestBody" in new_op
        if not has_old and not has_new:
            return
        old_body = self._resolve(self.base, old_op.get("requestBody"))
        new_body = self._resolve(self.candidate, new_op.get("requestBody"))
        new_required = new_body.get("required") is True
        if not has_new:
            self.add(
                path, method, "requestBody", "request_body_removed", NON_BREAKING,
                "request body was removed",
            )
            return
        if not has_old:
            self.add(
                path, method, "requestBody", "request_body_added",
                BREAKING if new_required else NON_BREAKING,
                f"{'required' if new_required else 'optional'} request body was added",
            )
            return
        if new_required and old_body.get("required") is not True:
            self.add(
                path, method, "requestBody", "request_body_became_required", BREAKING,
                "request body is now required",
            )
        self._diff_content(path, method, "requestBody", _REQUEST, old_body, new_body)

    def _diff_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = {str(k): v for k, v in _mapping(old_op.get("responses")).items()}
        new_responses = {str(k): v for k, v in _mapping(new_op.get("responses")).items()}
        for status in sorted(old_responses.keys() | new_responses.keys()):
            where = f"responses.{status}"
            if status not in new_responses:
                self.add(
                    path, method, where, "response_removed", BREAKING,
                    f"response {status} was removed",
                )
            elif status not in old_responses:
                self.add(
                    path, method, where, "response_added", NON_BREAKING,
                    f"response {status} was added",
                )
            else:
                self._diff_content(
                    path, method, where, _RESPONSE,
                    self._resolve(self.base, old_responses[status]),
                    self._resolve(self.candidate, new_responses[status]),
                )

    def _diff_content(
        self, path: str, method: str, where: str, direction: str, old: Mapping, new: Mapping
    ) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media in sorted(old_content.keys() | new_content.keys()):
            location = f"{where}.{media}"
            if media not in new_content:
                self.add(
                    path, method, location, f"{direction}_media_type_removed", BREAKING,
                    f"{direction} media type {media} was removed",
                )
            elif media not in old_content:
                self.add(
                    path, method, location, f"{direction}_media_type_added", NON_BREAKING,
                    f"{direction} media type {media} was added",
                )
            else:
                self._diff_schema(
                    path, method, location, direction,
                    _mapping(old_content[media]).get("schema"),
                    _mapping(new_content[media]).get("schema"),
                    frozenset(),
                )

    def _diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        old_node: object,
        new_node: object,
        visited: frozenset[tuple[object, object]],
    ) -> None:
        refs = (_ref(old_node), _ref(new_node))
        if refs != (None, None):
            if refs in visited:
                return
            visited = visited | {refs}
        old = self._resolve(self.base, old_node)
        new = self._resolve(self.candidate, new_node)

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                path, method, location, "type_changed", BREAKING,
                f"{location} type changed from {old_type!r} to {new_type!r}",
            )
            return

        self._diff_enum(path, method, location, old.get("enum"), new.get("enum"))
        self._diff_properties(path, method, location, direction, old, new, visited)

        if "items" in old and "items" in new:
            self._diff_schema(
                path, method, f"{location}[]", direction, old["items"], new["items"], visited
            )

    def _diff_enum(
        self, path: str, method: str, location: str, old_enum: object, new_enum: object
    ) -> None:
        if not isinstance(new_enum, list):
            if isinstance(old_enum, list):
                self.add(
                    path, method, location, "enum_widened", NON_BREAKING,
                    f"{location} is no longer restricted to an enum",
                )
            return
        if not isinstance(old_enum, list):
            self.add(
                path, method, location, "enum_narrowed", BREAKING,
                f"{location} is now restricted to {new_enum!r}",
            )
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            self.add(
                path, method, location, "enum_narrowed", BREAKING,
                f"{location} enum values removed: {removed!r}",
            )
        if added:
            self.add(
                path, method, location, "enum_widened", NON_BREAKING,
                f"{location} enum values added: {added!r}",
            )

    def _diff_properties(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        old: Mapping,
        new: Mapping,
        visited: frozenset[tuple[object, object]],
    ) -> None:
        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{location}.{name}"
            if name not in new_props:
                self.add(
                    path, method, field, f"{direction}_property_removed",
                    BREAKING if direction == _RESPONSE else NON_BREAKING,
                    f"{direction} property {field} was removed",
                )
            elif name not in old_props:
                if direction == _REQUEST and name in new_required:
                    self.add(
                        path, method, field, "request_required_property_added", BREAKING,
                        f"required request property {field} was added",
                    )
                else:
                    self.add(
                        path, method, field, f"{direction}_property_added", NON_BREAKING,
                        f"{direction} property {field} was added",
                    )
            else:
                if direction == _REQUEST and name in new_required and name not in old_required:
                    self.add(
                        path, method, field, "request_property_became_required", BREAKING,
                        f"request property {field} is now required",
                    )
                self._diff_schema(
                    path, method, field, direction, old_props[name], new_props[name], visited
                )


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from :func:`json.loads`).
        candidate: The proposed document.

    Returns:
        A :class:`DiffResult` whose changes are sorted by path, method,
        location and kind; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
