"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a subset of the spec,
the ``paths``, their HTTP methods, operation parameters, JSON-style request
body schemas and response status codes and schemas, and returns an
:class:`OpenApiDiff` holding one :class:`ChangeRecord` per change.

Breaking changes (:data:`BREAKING`):

``endpoint_removed``
    A path + method pair that ``base`` declares and ``candidate`` does not.
``required_parameter_added`` / ``parameter_became_required``
    A parameter the client must now send.
``required_request_field_added`` / ``request_field_became_required``
    A request body property the client must now send.
``response_property_removed``
    A response body property the client may rely on.
``response_status_removed``
    A response status code no longer documented.
``enum_narrowed`` (requests) / ``enum_widened`` (responses)
    An enum that rejects values clients send, or yields values clients
    have never seen.  The opposite directions are non-breaking.

Non-breaking changes (:data:`NON_BREAKING`) are the additive counterparts:
``endpoint_added``, ``optional_parameter_added``, ``request_field_added``
(optional), ``request_field_removed``, ``response_property_added`` and
``response_status_added``, plus the safe enum directions above.

Schemas are compared recursively through ``properties`` and array
``items``; local ``$ref`` pointers are resolved and recursive schemas are
visited once.  Sections that are missing or not objects are treated as
empty.  Records are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ChangeRecord",
    "OpenApiDiff",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method.  ``location`` names the changed
    element within the operation, for example ``parameter.query.limit``,
    ``request.body.application/json.address.zip`` or ``response.200``;
    ``[]`` marks array items.  It is empty for endpoint changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes from one document to another."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Whether any change is breaking, i.e. the gate should fail."""
        return any(change.severity == BREAKING for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _ref_of(node: object) -> str | None:
    ref = node.get("$ref") if isinstance(node, Mapping) else None
    return ref if isinstance(ref, str) else None


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while (ref := _ref_of(node)) is not None:
        if not ref.startswith("#/"):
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


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _required_names(schema: Mapping) -> set[str]:
    required = schema.get("required")
    return set(required) if isinstance(required, list) else set()


class _Comparator:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(
        self, severity: str, kind: str, endpoint: tuple[str, str], location: str, message: str
    ) -> None:
        path, method = endpoint
        self.changes.append(ChangeRecord(path, method, location, kind, severity, message))

    def compare(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            old_item = _mapping(_resolve(self.base, old_paths.get(path)))
            new_item = _mapping(_resolve(self.candidate, new_paths.get(path)))
            old_methods = {m for m in HTTP_METHODS if isinstance(old_item.get(m), Mapping)}
            new_methods = {m for m in HTTP_METHODS if isinstance(new_item.get(m), Mapping)}
            for method in sorted(old_methods | new_methods):
                endpoint = (path, method)
                route = f"{method.upper()} {path}"
                if method not in new_methods:
                    self.add(BREAKING, "endpoint_removed", endpoint, "", f"{route} was removed")
                elif method not in old_methods:
                    self.add(NON_BREAKING, "endpoint_added", endpoint, "", f"{route} was added")
                else:
                    self._compare_parameters(
                        endpoint,
                        self._parameters(self.base, old_item, old_item[method]),
                        self._parameters(self.candidate, new_item, new_item[method]),
                    )
                    self._compare_request(endpoint, old_item[method], new_item[method])
                    self._compare_responses(endpoint, old_item[method], new_item[method])

    @staticmethod
    def _parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(location, name)`` to each effective parameter of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else ():
                parameter = _mapping(_resolve(document, entry))
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    result[(location, name)] = parameter
        return result

    def _compare_parameters(
        self,
        endpoint: tuple[str, str],
        old_parameters: dict[tuple[str, str], Mapping],
        new_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(new_parameters):
            location, name = key
            where = f"parameter.{location}.{name}"
            new_parameter = new_parameters[key]
            old_parameter = old_parameters.get(key)
            if old_parameter is None:
                if _is_required(new_parameter):
                    self.add(BREAKING, "required_parameter_added", endpoint, where,
                             f"new required {location} parameter {name!r}")
                else:
                    self.add(NON_BREAKING, "optional_parameter_added", endpoint, where,
                             f"new optional {location} parameter {name!r}")
                continue
            if _is_required(new_parameter) and not _is_required(old_parameter):
                self.add(BREAKING, "parameter_became_required", endpoint, where,
                         f"{location} parameter {name!r} became required")
            self._compare_schema(
                endpoint, where, old_parameter.get("schema"), new_parameter.get("schema"),
                request=True,
            )

    def _compare_request(
        self, endpoint: tuple[str, str], old_operation: Mapping, new_operation: Mapping
    ) -> None:
        old_body = _mapping(_resolve(self.base, old_operation.get("requestBody")))
        new_body = _mapping(_resolve(self.candidate, new_operation.get("requestBody")))
        self._compare_content(endpoint, "request.body", old_body, new_body, request=True)

    def _compare_responses(
        self, endpoint: tuple[str, str], old_operation: Mapping, new_operation: Mapping
    ) -> None:
        # YAML loaders may produce integer status keys; compare them as text.
        old_responses = {str(k): v for k, v in _mapping(old_operation.get("responses")).items()}
        new_responses = {str(k): v for k, v in _mapping(new_operation.get("responses")).items()}
        for status in sorted(old_responses.keys() | new_responses.keys()):
            where = f"response.{status}"
            if status not in new_responses:
                self.add(BREAKING, "response_status_removed", endpoint, where,
                         f"response status {status} was removed")
            elif status not in old_responses:
                self.add(NON_BREAKING, "response_status_added", endpoint, where,
                         f"response status {status} was added")
            else:
                self._compare_content(
                    endpoint,
                    where,
                    _mapping(_resolve(self.base, old_responses[status])),
                    _mapping(_resolve(self.candidate, new_responses[status])),
                    request=False,
                )

    def _compare_content(
        self, endpoint: tuple[str, str], where: str, old: Mapping, new: Mapping, request: bool
    ) -> None:
        """Compare the schemas of media types present in both ``content`` maps."""
        old_content = _mapping(old.get("content"))
        new_content = _mapping(new.get("content"))
        for media_type in sorted(old_content.keys() & new_content.keys()):
            self._compare_schema(
                endpoint,
                f"{where}.{media_type}",
                _mapping(old_content[media_type]).get("schema"),
                _mapping(new_content[media_type]).get("schema"),
                request=request,
            )

    def _compare_schema(
        self,
        endpoint: tuple[str, str],
        where: str,
        old: object,
        new: object,
        request: bool,
        seen: frozenset[tuple[str | None, str | None]] = frozenset(),
    ) -> None:
        refs = (_ref_of(old), _ref_of(new))
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        old = _resolve(self.base, old)
        new = _resolve(self.candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return

        self._compare_enum(endpoint, where, old.get("enum"), new.get("enum"), request)

        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = _required_names(old)
        new_required = _required_names(new)
        for name in sorted(old_properties.keys() | new_properties.keys()):
            field = f"{where}.{name}"
            if name not in new_properties:
                if request:
                    self.add(NON_BREAKING, "request_field_removed", endpoint, field,
                             f"request field {name!r} was removed")
                else:
                    self.add(BREAKING, "response_property_removed", endpoint, field,
                             f"response property {name!r} was removed")
            elif name not in old_properties:
                if not request:
                    self.add(NON_BREAKING, "response_property_added", endpoint, field,
                             f"response property {name!r} was added")
                elif name in new_required:
                    self.add(BREAKING, "required_request_field_added", endpoint, field,
                             f"new required request field {name!r}")
                else:
                    self.add(NON_BREAKING, "request_field_added", endpoint, field,
                             f"new optional request field {name!r}")
            else:
                if request and name in new_required and name not in old_required:
                    self.add(BREAKING, "request_field_became_required", endpoint, field,
                             f"request field {name!r} became required")
                self._compare_schema(
                    endpoint, field, old_properties[name], new_properties[name], request, seen
                )

        if "items" in old and "items" in new:
            self._compare_schema(endpoint, f"{where}[]", old["items"], new["items"], request, seen)

    def _compare_enum(
        self, endpoint: tuple[str, str], where: str, old: object, new: object, request: bool
    ) -> None:
        if not isinstance(old, list) or not isinstance(new, list):
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.add(BREAKING if request else NON_BREAKING, "enum_narrowed", endpoint, where,
                     f"enum no longer allows {', '.join(map(repr, removed))}")
        if added:
            self.add(NON_BREAKING if request else BREAKING, "enum_widened", endpoint, where,
                     f"enum now allows {', '.join(map(repr, added))}")


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        The sorted change records; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolvable.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparator = _Comparator(base, candidate)
    comparator.compare()
    return OpenApiDiff(tuple(sorted(comparator.changes)))
