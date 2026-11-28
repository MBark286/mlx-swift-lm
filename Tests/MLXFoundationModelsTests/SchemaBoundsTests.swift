// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import Testing

@testable import MLXFoundationModels

// The zoo type Z3 of the budget guard spike, with the types it uses.

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct ZooAddress {
    var street: String
    var city: String
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct ZooPerson {
    var name: String
    var age: Int
    var address: ZooAddress
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct ZooList {
    var people: [ZooPerson]
}

@Suite("Schema bounds")
struct SchemaBoundsTests {

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    static func bounded(_ schema: String, limit: Int) throws -> String {
        try SchemaBounds.addingMaxItems(toJSONSchema: schema, limit: limit)
    }

    /// Writing a parsed schema again gives the same text, so the bound keeps
    /// property order.
    @Test func generableSchemaRoundTrips() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let text = try SchemaConverter.encodeToJSON(ZooList.generationSchema)
        let parsed = try JSONSerialization.jsonObject(with: Data(text.utf8))
        #expect(try SchemaConverter.orderedJSONString(parsed) == text)
    }

    @Test func nestedArrays() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let schema =
            #"{"type":"object","properties":{"m":{"type":"array","items":{"type":"array","items":{"type":"integer"}}}}}"#
        #expect(
            try Self.bounded(schema, limit: 4)
                == #"{"properties":{"m":{"items":{"items":{"type":"integer"},"maxItems":4,"type":"array"},"maxItems":4,"type":"array"}},"type":"object"}"#
        )
    }

    @Test func existingMaxItemsIsKept() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        #expect(
            try Self.bounded(#"{"type":"array","maxItems":50}"#, limit: 3)
                == #"{"maxItems":50,"type":"array"}"#)
    }
}

#endif
