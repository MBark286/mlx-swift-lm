// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration
#if canImport(FoundationModels, _version: 2)

import Foundation
import MLX

/// Adds item limits to the arrays of a JSON schema before it becomes a grammar.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
enum SchemaBounds {
    private static let logger = MLXLogger(label: "SchemaBounds")

    /// Returns `schema` with `maxItems: limit` on every array that has no
    /// `maxItems`, unless its `minItems` is above `limit`.
    ///
    /// The visit follows `properties`, `items`, `prefixItems`, `anyOf`,
    /// `oneOf`, `allOf`, `$defs`, `definitions` and an object
    /// `additionalProperties`. The result is written with
    /// `SchemaConverter.orderedJSONString(_:)`, so property order is kept.
    static func addingMaxItems(toJSONSchema schema: String, limit: Int) throws -> String {
        precondition(limit >= 1, "limit must be at least 1")
        let parsed = try JSONSerialization.jsonObject(with: Data(schema.utf8))
        return try SchemaConverter.orderedJSONString(bounding(parsed, limit: limit))
    }

    /// The schema the grammar compiles: bounded when `limit` is set, and the
    /// original when the bound cannot be added.
    static func constraintSource(for schema: String, unboundedArrayItemLimit limit: Int?) -> String
    {
        guard let limit else { return schema }
        do {
            return try addingMaxItems(toJSONSchema: schema, limit: limit)
        } catch {
            logger.debug("Kept the schema without item limits: \(error)")
            return schema
        }
    }

    private static func bounding(_ value: Any, limit: Int) -> Any {
        guard var object = value as? [String: Any] else { return value }

        for key in ["properties", "$defs", "definitions"] {
            if let map = object[key] as? [String: Any] {
                object[key] = map.mapValues { bounding($0, limit: limit) }
            }
        }
        for key in ["prefixItems", "anyOf", "oneOf", "allOf"] {
            if let list = object[key] as? [Any] {
                object[key] = list.map { bounding($0, limit: limit) }
            }
        }
        if let list = object["items"] as? [Any] {
            object["items"] = list.map { bounding($0, limit: limit) }
        } else if let items = object["items"] {
            object["items"] = bounding(items, limit: limit)
        }
        if let additional = object["additionalProperties"] as? [String: Any] {
            object["additionalProperties"] = bounding(additional, limit: limit)
        }

        if isArray(object), object["maxItems"] == nil,
            !((object["minItems"] as? NSNumber).map { $0.intValue > limit } ?? false)
        {
            object["maxItems"] = limit
        }
        return object
    }

    private static func isArray(_ object: [String: Any]) -> Bool {
        switch object["type"] {
        case let type as String: type == "array"
        case let types as [Any]: types.contains { $0 as? String == "array" }
        default: false
        }
    }
}

#endif
#endif
