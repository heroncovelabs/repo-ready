"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks the subset of a document
that forms its contract with clients:

* ``paths`` and their HTTP methods;
* operation parameters (path-level overridden by operation-level, keyed by
  ``in`` and ``name``) and whether each is required;
* request body schemas, per media type declared by both documents;
* response status codes and their schemas, per media type declared by both.

Schemas are compared recursively through object ``properties`` and array
``items``, following local ``$ref`` pointers.  A change is breaking when a
client written against ``base`` can fail against ``candidate``:

Breaking
    ``path_removed``, ``operation_removed``, ``required_parameter_added``,
    ``parameter_became_required``, ``required_request_field_added``,
    ``request_field_became_required``, ``request_enum_narrowed``,
    ``response_status_removed``, ``response_property_removed``,
    ``response_property_became_optional``, ``response_enum_widened``.
Non-breaking
    ``path_added``, ``operation_added``, ``optional_parameter_added``,
    ``parameter_removed``, ``optional_request_field_added``,
    ``request_field_removed``, ``request_enum_widened``,
    ``response_status_added``, ``response_property_added``,
    ``response_enum_narrowed``.

Enums are judged by direction: a request (or parameter) enum that drops
values rejects input clients used to send, while a response enum that gains
values returns data clients do not expect.

Change records are sorted by path, method, location and kind, so the result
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
    "DiffResult",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, empty for path-level changes.
    ``location`` names the changed element within the operation, such as
    ``parameters.query.limit``, ``requestBody.application/json.address.zip``
    or ``responses.200.application/json.items[].id``; it is empty for path
    and operation changes.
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
class DiffResult:
    """The sorted change records between two documents."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when any change is breaking."""
        return any(change.severity == BREAKING for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _ref(node: object) -> str | None:
    if isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        return node["$ref"]
    return None


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while (ref := _ref(node)) is not None:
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


def _parameters(
    document: Mapping, item: Mapping, operation: Mapping
) -> dict[tuple[str, str], tuple[bool, object]]:
    """Map each effective parameter's ``(in, name)`` to ``(required, schema)``."""
    result: dict[tuple[str, str], tuple[bool, object]] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in declared or ():
            parameter = _mapping(_resolve(document, entry))
            location, name = parameter.get("in"), parameter.get("name")
            if isinstance(location, str) and isinstance(name, str):
                required = location == "path" or parameter.get("required") is True
                result[(location, name)] = (required, parameter.get("schema"))
    return result


def _content(document: Mapping, holder: object) -> dict[str, object]:
    """Map each media type of a request body or response to its schema."""
    content = _mapping(_mapping(_resolve(document, holder)).get("content"))
    return {media: _mapping(entry).get("schema") for media, entry in content.items()}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(
        self, severity: str, kind: str, path: str, method: str, location: str, message: str
    ) -> None:
        self.changes.append(ChangeRecord(path, method, location, kind, severity, message))

    def diff(self) -> DiffResult:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add(BREAKING, "path_removed", path, "", "", f"path {path} was removed")
            elif path not in old_paths:
                self.add(NON_BREAKING, "path_added", path, "", "", f"path {path} was added")
            else:
                self._diff_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))
        return DiffResult(tuple(sorted(self.changes)))

    def _diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self.add(
                    BREAKING, "operation_removed", path, method, "",
                    f"operation {route} was removed",
                )
            elif old_op is None:
                self.add(
                    NON_BREAKING, "operation_added", path, method, "",
                    f"operation {route} was added",
                )
            else:
                old_op, new_op = _mapping(old_op), _mapping(new_op)
                self._diff_parameters(
                    path, method,
                    _parameters(self.base, old_item, old_op),
                    _parameters(self.candidate, new_item, new_op),
                )
                self._diff_contents(
                    path, method, "requestBody",
                    old_op.get("requestBody"), new_op.get("requestBody"), request=True,
                )
                self._diff_responses(
                    path, method, _mapping(old_op.get("responses")),
                    _mapping(new_op.get("responses")),
                )

    def _diff_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], tuple[bool, object]],
        new: dict[tuple[str, str], tuple[bool, object]],
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in new:
                self.add(
                    NON_BREAKING, "parameter_removed", path, method, location,
                    f"{label} was removed",
                )
                continue
            new_required, new_schema = new[key]
            if key not in old:
                if new_required:
                    self.add(
                        BREAKING, "required_parameter_added", path, method, location,
                        f"required {label} was added",
                    )
                else:
                    self.add(
                        NON_BREAKING, "optional_parameter_added", path, method, location,
                        f"optional {label} was added",
                    )
                continue
            old_required, old_schema = old[key]
            if new_required and not old_required:
                self.add(
                    BREAKING, "parameter_became_required", path, method, location,
                    f"{label} is now required",
                )
            self._diff_schema(path, method, location, old_schema, new_schema, request=True)

    def _diff_responses(
        self, path: str, method: str, old: Mapping, new: Mapping
    ) -> None:
        old_by_status = {str(status): body for status, body in old.items()}
        new_by_status = {str(status): body for status, body in new.items()}
        for status in sorted(old_by_status.keys() | new_by_status.keys()):
            location = f"responses.{status}"
            if status not in new_by_status:
                self.add(
                    BREAKING, "response_status_removed", path, method, location,
                    f"response status {status} was removed",
                )
            elif status not in old_by_status:
                self.add(
                    NON_BREAKING, "response_status_added", path, method, location,
                    f"response status {status} was added",
                )
            else:
                self._diff_contents(
                    path, method, location,
                    old_by_status[status], new_by_status[status], request=False,
                )

    def _diff_contents(
        self, path: str, method: str, location: str, old: object, new: object, request: bool
    ) -> None:
        old_content = _content(self.base, old)
        new_content = _content(self.candidate, new)
        for media in sorted(old_content.keys() & new_content.keys()):
            self._diff_schema(
                path, method, f"{location}.{media}",
                old_content[media], new_content[media], request,
            )

    def _diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        old: object,
        new: object,
        request: bool,
        seen: frozenset[tuple[str | None, str | None]] = frozenset(),
    ) -> None:
        refs = (_ref(old), _ref(new))
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        old = _mapping(_resolve(self.base, old))
        new = _mapping(_resolve(self.candidate, new))
        self._diff_enum(path, method, location, old.get("enum"), new.get("enum"), request)

        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{location}.{name}"
            if name not in new_props:
                if request:
                    self.add(
                        NON_BREAKING, "request_field_removed", path, method, field,
                        f"request field {field} was removed",
                    )
                else:
                    self.add(
                        BREAKING, "response_property_removed", path, method, field,
                        f"response property {field} was removed",
                    )
            elif name not in old_props:
                if not request:
                    self.add(
                        NON_BREAKING, "response_property_added", path, method, field,
                        f"response property {field} was added",
                    )
                elif name in new_required:
                    self.add(
                        BREAKING, "required_request_field_added", path, method, field,
                        f"required request field {field} was added",
                    )
                else:
                    self.add(
                        NON_BREAKING, "optional_request_field_added", path, method, field,
                        f"optional request field {field} was added",
                    )
            else:
                if request and name in new_required and name not in old_required:
                    self.add(
                        BREAKING, "request_field_became_required", path, method, field,
                        f"request field {field} is now required",
                    )
                elif not request and name in old_required and name not in new_required:
                    self.add(
                        BREAKING, "response_property_became_optional", path, method, field,
                        f"response property {field} is no longer guaranteed",
                    )
                self._diff_schema(
                    path, method, field, old_props[name], new_props[name], request, seen
                )

        if "items" in old and "items" in new:
            self._diff_schema(
                path, method, f"{location}[]", old["items"], new["items"], request, seen
            )

    def _diff_enum(
        self, path: str, method: str, location: str, old: object, new: object, request: bool
    ) -> None:
        if not isinstance(old, list) or not isinstance(new, list):
            return
        side = "request" if request else "response"
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.add(
                BREAKING if request else NON_BREAKING, f"{side}_enum_narrowed",
                path, method, location,
                f"{side} enum at {location} no longer allows {removed!r}",
            )
        if added:
            self.add(
                NON_BREAKING if request else BREAKING, f"{side}_enum_widened",
                path, method, location,
                f"{side} enum at {location} now allows {added!r}",
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``base`` with its proposed replacement ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads` returns.
        candidate: The proposed document, in the same form.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).diff()
